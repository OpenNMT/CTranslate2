"""Qwen3.5/3.8 dense (gated DeltaNet + gated attention) against Transformers on a tiny model."""

import copy
import json
import os

import numpy as np
import pytest

transformers = pytest.importorskip("transformers", minversion="5.22")
torch = pytest.importorskip("torch")

if not hasattr(transformers, "Qwen3_5TextConfig"):
    pytest.skip("This Transformers version has no Qwen3.5", allow_module_level=True)

import ctranslate2  # noqa: E402

from ctranslate2.converters.transformers import Qwen3_5Loader  # noqa: E402

VOCAB = 64
TOKENS = ["<pad>", "</s>", "<bos>", "<unk>"] + ["t%d" % i for i in range(4, VOCAB)]


def _config(**kwargs):
    params = dict(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        max_position_embeddings=256,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "mrope_section": [2, 1, 1],
        },
        tie_word_embeddings=False,
    )
    params.update(kwargs)
    return transformers.Qwen3_5TextConfig(**params)


def _randomize(model, seed):
    # Make the DeltaNet gates and norms non-trivial so that every code path matters.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")) or "norm" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)
            else:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator) * 0.15
                )


def _build(tmp_path, quantization="float32", **config_kwargs):
    torch.manual_seed(7)
    config = _config(**config_kwargs)
    config._attn_implementation = "eager"
    model = transformers.Qwen3_5ForCausalLM(config).eval()
    _randomize(model, 11)
    spec = Qwen3_5Loader().get_model_spec(copy.deepcopy(model))
    spec.register_vocabulary(TOKENS)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization=quantization)
    spec.save(str(tmp_path))
    return model, tmp_path


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    model, path = _build(tmp_path_factory.mktemp("qwen3_5"))
    return model, ctranslate2.Generator(str(path), device="cpu", intra_threads=2)


def _hf_logits(model, ids):
    with torch.no_grad():
        return model(torch.tensor([ids])).logits[0].float().numpy()


def _hf_greedy(model, ids, steps):
    ids = list(ids)
    for _ in range(steps):
        ids.append(int(_hf_logits(model, ids)[-1].argmax()))
    return ids[-steps:]


def _prompt(n, offset=0):
    rng = np.random.RandomState(100 + n + offset)
    return [2] + [int(i) for i in rng.randint(4, VOCAB, size=n - 1)]


def test_output_gate_config(tmp_path):
    _build(tmp_path)
    with (tmp_path / "config.json").open() as config:
        assert json.load(config)["output_gate"] is True


def test_spec_layout():
    config = _config()
    spec = Qwen3_5Loader().get_model_spec(
        transformers.Qwen3_5ForCausalLM(config).eval()
    )
    layers = spec.decoder.layer
    assert [not isinstance(layer.linear_attention, str) for layer in layers] == [
        True
    ] * 3 + [False]
    assert not hasattr(layers[0], "self_attention")
    assert layers[3].self_attention.output_gate is True
    assert layers[3].self_attention.rotary_dim == 8
    # [qkv | z | b | a] and [q | k | v | gate] fused projections.
    assert tuple(layers[0].linear_attention.in_proj.weight.shape) == (
        2 * 16 + 32 + 32 + 4 + 4,
        32,
    )
    assert tuple(layers[3].self_attention.linear[0].weight.shape) == (
        64 + 32 + 32 + 64,
        32,
    )


@pytest.mark.parametrize("length", [1, 2, 7, 33, 100])
def test_full_sequence_logits(tiny, length):
    model, generator = tiny
    ids = _prompt(length)
    actual = np.asarray(generator.forward_batch([[TOKENS[i] for i in ids]]))[0]
    np.testing.assert_allclose(actual, _hf_logits(model, ids), atol=2e-4, rtol=2e-4)


def test_padded_batch_logits(tiny):
    # Right padding must not leak into the real positions of shorter sequences.
    model, generator = tiny
    batch = [_prompt(n, offset=k) for k, n in enumerate((3, 12, 7))]
    actual = generator.forward_batch([[TOKENS[i] for i in ids] for ids in batch])
    actual = np.asarray(actual)
    for row, ids in zip(actual, batch):
        np.testing.assert_allclose(
            row[: len(ids)], _hf_logits(model, ids), atol=2e-4, rtol=2e-4
        )


@pytest.mark.parametrize("length", [1, 4, 40])
def test_greedy_generation_matches(tiny, length):
    # Cached decode (conv history + delta state + KV cache) equals the full forward.
    model, generator = tiny
    ids = _prompt(length)
    result = generator.generate_batch(
        [[TOKENS[i] for i in ids]],
        max_length=12,
        min_length=12,
        sampling_topk=1,
        include_prompt_in_result=False,
    )
    assert result[0].sequences_ids[0] == _hf_greedy(model, ids, 12)


def test_mixed_length_batch_generation(tiny):
    model, generator = tiny
    batch = [_prompt(n, offset=k) for k, n in enumerate((2, 9, 5))]
    results = generator.generate_batch(
        [[TOKENS[i] for i in ids] for ids in batch],
        max_length=8,
        min_length=8,
        sampling_topk=1,
        include_prompt_in_result=False,
    )
    for ids, result in zip(batch, results):
        assert result.sequences_ids[0] == _hf_greedy(model, ids, 8)


def test_beam_search_keeps_state_per_beam(tiny):
    # With beams the recurrent state must be reordered with the hypotheses: rescoring
    # each returned hypothesis with a full forward pass must give the reported score.
    model, generator = tiny
    ids = _prompt(6)
    result = generator.generate_batch(
        [[TOKENS[i] for i in ids]],
        beam_size=3,
        num_hypotheses=3,
        max_length=7,
        length_penalty=0,
        return_scores=True,
        return_end_token=True,
        include_prompt_in_result=False,
    )[0]
    for sequence, score in zip(result.sequences_ids, result.scores):
        full = ids + sequence
        logits = torch.tensor(_hf_logits(model, full)).log_softmax(-1)
        expected = sum(
            float(logits[len(ids) - 1 + i, token]) for i, token in enumerate(sequence)
        )
        assert score == pytest.approx(expected, abs=2e-3)


def test_static_prompt_cache_matches(tiny):
    model, generator = tiny
    ids = _prompt(10)
    tokens = [TOKENS[i] for i in ids]
    kwargs = dict(
        max_length=6, min_length=6, sampling_topk=1, include_prompt_in_result=False
    )
    plain = generator.generate_batch([tokens], **kwargs)[0].sequences_ids[0]
    for _ in range(2):  # Second call reads the cached state.
        cached = generator.generate_batch(
            [tokens[6:]], static_prompt=tokens[:6], cache_static_prompt=True, **kwargs
        )[0].sequences_ids[0]
        assert cached == plain


def test_hybrid_decoder_without_attention_first_layer(tmp_path):
    # Layer 0 uses regular attention, then linear layers: exercises the decoder bookkeeping.
    model, path = _build(
        tmp_path,
        layer_types=[
            "full_attention",
            "linear_attention",
            "linear_attention",
            "linear_attention",
        ],
    )
    generator = ctranslate2.Generator(str(path), device="cpu", intra_threads=2)
    ids = _prompt(9)
    actual = np.asarray(generator.forward_batch([[TOKENS[i] for i in ids]]))[0]
    np.testing.assert_allclose(actual, _hf_logits(model, ids), atol=2e-4, rtol=2e-4)


def test_int8_conversion_tracks_float(tmp_path):
    model, path = _build(tmp_path, quantization="int8")
    generator = ctranslate2.Generator(str(path), device="cpu", intra_threads=2)
    ids = _prompt(20)
    actual = np.asarray(generator.forward_batch([[TOKENS[i] for i in ids]]))[0]
    expected = _hf_logits(model, ids)
    assert np.isfinite(actual).all()
    # Random tiny weights amplify int8 noise differently per GEMM backend: check agreement of the
    # logit vectors rather than a tight absolute error.
    assert np.corrcoef(actual.ravel(), expected.ravel())[0, 1] > 0.97


def test_unsupported_layer_type_is_rejected():
    config = _config(
        layer_types=[
            "linear_attention",
            "full_attention",
            "full_attention",
            "full_attention",
        ]
    )
    config.layer_types[0] = "unknown"
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    model.config.layer_types[0] = "unknown"
    with pytest.raises(NotImplementedError):
        Qwen3_5Loader().get_model_spec(model)


_QUANTIZATIONS = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "int16",
)
_COMPUTE_TYPES = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float32",
    "int8_float16",
)
_COMPUTE_TYPES += ("int8_bfloat16", "int16")


def _devices():
    devices = ["cpu"]
    if ctranslate2.get_cuda_device_count() > 0:
        devices.append("cuda")
    return devices


# Minimum correlation with the Transformers fp32 logits, by the lowest precision involved.
_MIN_CORRELATION = {
    "float32": 0.99999,
    "float16": 0.99,
    "bfloat16": 0.98,
    "int16": 0.999,
}
_MIN_CORRELATION.update({"int8": 0.97})


def _precision(quantization, compute_type):
    names = [quantization, compute_type]
    for level in ("int8", "bfloat16", "float16", "int16"):
        if any(name.startswith(level) or name.endswith(level) for name in names):
            return level
    return "float32"


def _supported_cells():
    cells = []
    for device in _devices():
        supported = ctranslate2.get_supported_compute_types(device)
        for quantization in _QUANTIZATIONS:
            for compute_type in sorted(supported):
                cells.append((device, quantization, compute_type))
    return cells


@pytest.mark.parametrize(
    "device,quantization,compute_type",
    _supported_cells(),
    ids=lambda value: str(value),
)
def test_dtype_matrix(tmp_path, device, quantization, compute_type):
    """Every stored type x every compute type this machine supports, against Transformers."""
    model, path = _build(tmp_path, quantization=quantization)
    generator = ctranslate2.Generator(
        str(path), device=device, compute_type=compute_type, intra_threads=2
    )
    ids = _prompt(24)
    actual = np.asarray(generator.forward_batch([[TOKENS[i] for i in ids]]))[0].astype(
        "float32"
    )
    expected = _hf_logits(model, ids)
    assert np.isfinite(actual).all()
    correlation = np.corrcoef(actual.ravel(), expected.ravel())[0, 1]
    assert correlation > _MIN_CORRELATION[_precision(quantization, compute_type)]
    result = generator.generate_batch(
        [[TOKENS[i] for i in ids[:5]]],
        max_length=8,
        min_length=8,
        sampling_topk=1,
        include_prompt_in_result=False,
    )
    assert len(result[0].sequences_ids[0]) == 8


@pytest.mark.parametrize("device", _devices())
def test_unsupported_compute_types_fail_cleanly(tmp_path, device):
    """Types this machine cannot run must raise ValueError, never crash or silently change."""
    _, path = _build(tmp_path)
    supported = ctranslate2.get_supported_compute_types(device)
    for compute_type in set(_COMPUTE_TYPES) - supported:
        with pytest.raises(ValueError):
            ctranslate2.Generator(str(path), device=device, compute_type=compute_type)


@pytest.mark.skipif(
    not os.environ.get("CT2_QWEN38_DENSE"),
    reason="set CT2_QWEN38_DENSE to a Qwen3.5/3.8 dense checkpoint",
)
@pytest.mark.parametrize("length", [32, 512])
def test_real_checkpoint(tmp_path, length):
    """Opt-in: logits and 32-token greedy continuation against Transformers on a real model."""
    path = os.environ["CT2_QWEN38_DENSE"]
    converter = ctranslate2.converters.TransformersConverter(path, load_as_float16=True)
    converter.convert(str(tmp_path), quantization="float16", force=True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32
    ).eval()
    ids = tokenizer("The quick brown fox jumps over the lazy dog. " * 100)["input_ids"][
        :length
    ]
    generator = ctranslate2.Generator(str(tmp_path), device="cpu")
    tokens = tokenizer.convert_ids_to_tokens(ids)
    actual = np.asarray(generator.forward_batch([tokens]))[0]
    expected = _hf_logits(model, ids)
    assert actual[-1].argmax() == expected[-1].argmax()
    assert np.abs(actual - expected).max() < 0.5
    result = generator.generate_batch(
        [tokens], max_length=32, sampling_topk=1, include_prompt_in_result=False
    )
    agree = np.mean(
        np.array(result[0].sequences_ids[0]) == np.array(_hf_greedy(model, ids, 32))
    )
    assert agree >= 0.9
