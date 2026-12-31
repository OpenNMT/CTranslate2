"""Canonical AWQ conversion and Metal inference; no checkpoint downloads."""

import copy

import numpy as np
import pytest
import test_utils

import ctranslate2

from ctranslate2.specs.awq import pack_gemm


@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_gemm_golden_channel_order_and_zero_points(group_size):
    codes = (np.arange(8)[:, None] + np.arange(group_size)[None, :]) % 16
    values = (codes - np.arange(8)[:, None]).astype(np.float32)
    weight, scales, zeros = pack_gemm(values, group_size)
    assert weight.dtype == zeros.dtype == np.int32
    assert scales.dtype == np.float16
    assert int(weight.view(np.uint32)[0, 0]) == 0x75316420
    assert int(zeros.view(np.uint32)[0, 0]) == 0x75316420
    np.testing.assert_array_equal(scales, 1)
    # Decode with scalar indexing independent of the production packer.
    for n in range(8):
        shift = 4 * (n % 8 // 2 + n % 2 * 4)
        q = (weight.view(np.uint32)[:, n // 8] >> shift) & 15
        z = (zeros.view(np.uint32)[0, n // 8] >> shift) & 15
        np.testing.assert_array_equal(
            (q.astype(np.int32) - z) * scales[0, n], values[n]
        )


@pytest.mark.parametrize("group_size", [0, 7, 33, 256, 64.0, "64", None])
def test_awq_rejects_invalid_group_size(group_size):
    with pytest.raises(ValueError):
        pack_gemm(np.ones((8, 128)), group_size)


@pytest.mark.parametrize(
    "value", [np.nan, np.inf, -np.inf, 1e30, 65504, -65504, 100000, -100000]
)
def test_awq_rejects_nonfinite_or_unrepresentable_weights(value):
    with pytest.raises(ValueError):
        pack_gemm(np.full((8, 64), value, np.float32))


def test_awq_large_representable_dequantized_weights():
    values = np.full((8, 64), 65472, np.float32)
    values[1::2] *= -1
    weight, scales, zeros = pack_gemm(values)
    for channel in range(8):
        shift = 4 * (channel // 2 + channel % 2 * 4)
        code = (weight.view(np.uint32)[:, 0] >> shift) & 15
        zero = (zeros.view(np.uint32)[0, 0] >> shift) & 15
        with np.errstate(over="raise"):
            decoded = (
                (code.astype(np.float32) - zero) * np.float32(scales[0, channel])
            ).astype(np.float16)
        np.testing.assert_array_equal(decoded, values[channel])


def _gemv_layout(spec, group_size):
    """Independently reorder a converted GEMM fixture into the existing GEMV format."""
    from ctranslate2.specs.model_spec import NumpyVariable

    def convert(layer, name, value):
        if not name.endswith("/weight") or getattr(value, "dtype", None) != "int32":
            return
        w, scale, zero = (
            value.numpy().view(np.uint32),
            layer.weight_scale.numpy(),
            layer.weight_zero.numpy().view(np.uint32),
        )
        k, n = w.shape[0], w.shape[1] * 8
        groups = k // group_size
        stride = (
            ((groups + 7) // 8 + (128 // group_size) - 1)
            // (128 // group_size)
            * (128 // group_size)
        )
        packed = np.zeros((n, k // 8), dtype=np.uint32)
        zeros = np.zeros((n, stride), dtype=np.uint32)
        scales = np.full((n, stride * 8), np.nan, dtype=np.float16)
        for c in range(n):
            shift = 4 * (c % 8 // 2 + c % 2 * 4)
            for d in range(k):
                code = (int(w[d, c // 8]) >> shift) & 15
                packed[c, d // 8] |= np.uint32(code << (4 * (d % 8)))
            for g in range(groups):
                z = (int(zero[g, c // 8]) >> shift) & 15
                zeros[c, g // 8] |= np.uint32(z << (4 * (g % 8)))
                scales[c, g] = scale[g, c]
        layer.weight = NumpyVariable(packed.view(np.int32))
        layer.weight_zero = NumpyVariable(zeros.view(np.int32))
        layer.weight_scale = NumpyVariable(scales)

    spec._visit(convert)
    spec.config.add_attribute("quantization_type", 2)


@test_utils.require_mps
@pytest.mark.parametrize("layout", ["gemm", "gemv"])
@pytest.mark.parametrize("group_size", [32, 64, 128])
def test_awq_qwen_full_logits_cached_decode_and_beams(tmp_path, layout, group_size):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers", minversion="4.51.3")
    from ctranslate2.converters.transformers import Qwen3Loader

    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = tf.Qwen3Config(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    source = tf.Qwen3ForCausalLM(config).eval()
    spec = Qwen3Loader().get_model_spec(copy.deepcopy(source))
    spec.register_vocabulary([f"t{i}" for i in range(128)])
    spec.config.bos_token, spec.config.eos_token, spec.config.unk_token = (
        "t0",
        "t1",
        "t2",
    )
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.config.add_attribute("quantization_group_size", group_size)
    spec.validate()
    spec.optimize(quantization="int4_float16")
    assert spec.config.quantization_type == 1
    assert not any("int4" in name for name in spec.variables())
    if layout == "gemv":
        _gemv_layout(spec, group_size)
    spec.save(tmp_path)
    # Independent fake quantization. Use the actual stored half scales before
    # rounding codes; all four decoder projections have portable AWQ tile shapes.
    with torch.no_grad():
        for name, value in source.named_parameters():
            if value.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name:
                blocks = value.reshape(value.shape[0], -1, group_size)
                minimum = blocks.amin(-1, keepdim=True).clamp(max=0)
                maximum = blocks.amax(-1, keepdim=True).clamp(min=0)
                scale = ((maximum - minimum) / 15).half().float()
                scale[scale == 0] = 1
                zero = (-minimum / scale).round().clamp(0, 15)
                quant = (blocks / scale + zero).round().clamp(0, 15)
                value.copy_(((quant - zero) * scale).reshape_as(value))
    source.half()
    generator = ctranslate2.Generator(
        str(tmp_path), device="mps", compute_type="float16"
    )

    def host(value):
        return np.array(value.to_device(ctranslate2.Device.cpu), copy=True).astype(
            np.float32
        )

    with torch.inference_mode():
        for length in (7, 33):
            ids = [3 + i * 7 % 120 for i in range(length)]
            expected = (
                source(torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
            )
            for _ in range(2):
                actual = host(generator.forward_batch([ids]))[0]
                np.testing.assert_allclose(actual, expected, atol=0.004, rtol=0)
            options = dict(
                max_length=4,
                min_length=4,
                end_token=[],
                include_prompt_in_result=False,
                return_logits_vocab=True,
            )
            result = generator.generate_batch([[f"t{i}" for i in ids]], **options)[0]
            sequence = list(ids)
            for token, logits in zip(result.sequences_ids[0], result.logits[0]):
                reference = (
                    source(torch.tensor([sequence]), use_cache=False)
                    .logits[0, -1]
                    .float()
                    .numpy()
                )
                np.testing.assert_allclose(
                    host(logits).reshape(-1), reference, atol=0.004, rtol=0
                )
                assert token == int(reference.argmax())
                sequence.append(token)
        prompts = [["t3", "t7"] * 5, ["t9", "t6", "t4"]]
        options = dict(
            beam_size=3,
            num_hypotheses=3,
            max_length=4,
            min_length=4,
            end_token=[],
            include_prompt_in_result=False,
        )
        batched = generator.generate_batch(prompts, **options)
        singles = [generator.generate_batch([p], **options)[0] for p in prompts]
        assert [r.sequences_ids for r in batched] == [r.sequences_ids for r in singles]


def test_awq_optimization_preserves_words_with_aliased_zero_points():
    from ctranslate2.specs.common_spec import LinearSpec
    from ctranslate2.specs.model_spec import LayerSpec, NumpyVariable

    class Fixture(LayerSpec):
        def __init__(self):
            self.a = LinearSpec()
            self.b = LinearSpec()

    spec = Fixture()
    base = np.arange(64 * 8, dtype=np.int32).reshape(64, 8) * 104729
    for offset, layer in enumerate((spec.a, spec.b)):
        layer.weight = NumpyVariable(base + offset)
        layer.weight_scale = NumpyVariable(np.ones((1, 64), np.float16))
        layer.weight_zero = NumpyVariable(np.zeros((1, 8), np.int32))
    spec.validate()
    spec.optimize("float16")
    variables = spec.variables()
    assert isinstance(spec.b.weight_zero, str)
    for offset, name in enumerate(("a/weight", "b/weight")):
        value = variables[name]
        assert value.dtype == "int32"
        np.testing.assert_array_equal(value.numpy(), base + offset)
