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
            gate_or_norm = name.endswith(("A_log", "dt_bias")) or "norm" in name
            std = 0.5 if gate_or_norm else 0.15
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)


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


def _generator(path, **kwargs):
    return ctranslate2.Generator(str(path), intra_threads=2, **kwargs)


def _devices():
    devices = ["cpu"]
    if ctranslate2.get_cuda_device_count():
        devices.append("cuda")
    if getattr(ctranslate2, "get_mps_device_count", lambda: 0)():
        devices.append("mps")
    return devices


@pytest.fixture(scope="module", params=_devices())
def tiny(tmp_path_factory, request):
    model, path = _build(tmp_path_factory.mktemp("qwen3_5"))
    return model, _generator(path, device=request.param, compute_type="float32")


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


def _tokens(ids):
    return [TOKENS[i] for i in ids]


def _forward(generator, ids):
    logits = generator.forward_batch([_tokens(ids)])
    logits = logits.to_device(ctranslate2.Device.cpu).to(ctranslate2.DataType.float32)
    return np.asarray(logits)[0]


def _generate(generator, batch, length, **kwargs):
    results = generator.generate_batch(
        [_tokens(ids) for ids in batch],
        max_length=length,
        min_length=length,
        sampling_topk=1,
        include_prompt_in_result=False,
        **kwargs,
    )
    return [result.sequences_ids[0] for result in results]


def _assert_logits_close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_load_preserves_fp32_delta_weights(tmp_path, dtype):
    model = transformers.Qwen3_5ForCausalLM(_config())
    _randomize(model, 11)
    model.save_pretrained(tmp_path)
    cls = Qwen3_5Loader().get_model_class(model.config, type(model))
    loaded = cls.from_pretrained(tmp_path, dtype=dtype)
    original = model.model.layers[0].linear_attn
    actual = loaded.model.layers[0].linear_attn
    assert actual.in_proj_qkv.weight.dtype == dtype
    torch.testing.assert_close(actual.norm.weight, original.norm.weight, rtol=0, atol=0)
    torch.testing.assert_close(actual.A_log, original.A_log, rtol=0, atol=0)


def test_output_gate_config(tmp_path):
    _build(tmp_path)
    with (tmp_path / "config.json").open() as config:
        assert json.load(config)["output_gate"] is True


def test_zero_centered_rmsnorm():
    model = transformers.Qwen3_5ForCausalLM(_config()).bfloat16()
    # Adding 1 before BF16 conversion would round this adjustment away.
    with torch.no_grad():
        model.model.norm.weight.fill_(0.001)
    decoder = Qwen3_5Loader().get_model_spec(model).decoder
    assert decoder.layer_norm.layer_norm_use_residual is True
    torch.testing.assert_close(decoder.layer_norm.gamma, model.model.norm.weight)
    assert decoder.layer[0].linear_attention.norm.layer_norm_use_residual is not True


def test_spec_layout():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    layers = Qwen3_5Loader().get_model_spec(model).decoder.layer
    is_linear = [not isinstance(layer.linear_attention, str) for layer in layers]
    assert is_linear == [True, True, True, False]
    assert not hasattr(layers[0], "self_attention")
    assert layers[3].self_attention.output_gate is True
    assert layers[3].self_attention.rotary_dim == 8
    # [qkv | z | b | a] and [q | k | v | gate] fused projections.
    linear_in_proj = layers[0].linear_attention.in_proj
    assert tuple(linear_in_proj.weight.shape) == (2 * 16 + 32 + 32 + 4 + 4, 32)
    full_in_proj = layers[3].self_attention.linear[0]
    assert tuple(full_in_proj.weight.shape) == (64 + 32 + 32 + 64, 32)


@pytest.mark.parametrize("length", [1, 2, 7, 33, 100])
def test_full_sequence_logits(tiny, length):
    model, generator = tiny
    ids = _prompt(length)
    _assert_logits_close(_forward(generator, ids), _hf_logits(model, ids))


def test_padded_batch_logits(tiny):
    # Right padding must not leak into the real positions of shorter sequences.
    model, generator = tiny
    batch = [_prompt(n, offset=k) for k, n in enumerate((3, 12, 7))]
    logits = generator.forward_batch([_tokens(ids) for ids in batch])
    actual = np.asarray(logits.to_device(ctranslate2.Device.cpu))
    for row, ids in zip(actual, batch):
        _assert_logits_close(row[: len(ids)], _hf_logits(model, ids))


@pytest.mark.parametrize("length", [1, 4, 40])
def test_greedy_generation_matches(tiny, length):
    # Cached decode (conv history + delta state + KV cache) equals the full forward.
    model, generator = tiny
    ids = _prompt(length)
    assert _generate(generator, [ids], 12) == [_hf_greedy(model, ids, 12)]


def test_mixed_length_batch_generation(tiny):
    model, generator = tiny
    batch = [_prompt(n, offset=k) for k, n in enumerate((2, 9, 5))]
    expected = [_hf_greedy(model, ids, 8) for ids in batch]
    assert _generate(generator, batch, 8) == expected


def test_beam_search_keeps_state_per_beam(tiny):
    # With beams the recurrent state must be reordered with the hypotheses: rescoring
    # each returned hypothesis with a full forward pass must give the reported score.
    model, generator = tiny
    ids = _prompt(6)
    result = generator.generate_batch(
        [_tokens(ids)],
        beam_size=3,
        num_hypotheses=3,
        max_length=7,
        length_penalty=0,
        return_scores=True,
        return_end_token=True,
        include_prompt_in_result=False,
    )[0]
    for sequence, score in zip(result.sequences_ids, result.scores):
        logits = torch.tensor(_hf_logits(model, ids + sequence)).log_softmax(-1)
        expected = sum(
            float(logits[len(ids) - 1 + i, token]) for i, token in enumerate(sequence)
        )
        assert score == pytest.approx(expected, abs=2e-3)


def test_static_prompt_cache_matches(tiny):
    _, generator = tiny
    ids = _prompt(10)
    plain = _generate(generator, [ids], 6)
    for _ in range(2):  # Second call reads the cached state.
        cached = _generate(
            generator,
            [ids[6:]],
            6,
            static_prompt=_tokens(ids[:6]),
            cache_static_prompt=True,
        )
        assert cached == plain


def test_hybrid_decoder_without_attention_first_layer(tmp_path):
    # Layer 0 uses regular attention, then linear layers: exercises the decoder bookkeeping.
    layer_types = ["full_attention"] + ["linear_attention"] * 3
    model, path = _build(tmp_path, layer_types=layer_types)
    ids = _prompt(9)
    _assert_logits_close(_forward(_generator(path), ids), _hf_logits(model, ids))


def test_unsupported_layer_type_is_rejected():
    model = transformers.Qwen3_5ForCausalLM(_config()).eval()
    model.config.layer_types[0] = "unknown"
    with pytest.raises(NotImplementedError):
        Qwen3_5Loader().get_model_spec(model)


# Used both as stored quantizations and as requested compute types.
_DTYPES = (
    "float32",
    "float16",
    "bfloat16",
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "int16",
)

# Minimum correlation with the Transformers fp32 logits, by the lowest precision involved
# (checked in this order, float32 otherwise).
_MIN_CORRELATION = {"int8": 0.97, "bfloat16": 0.98, "float16": 0.99, "int16": 0.999}


def _min_correlation(*dtypes):
    for level, correlation in _MIN_CORRELATION.items():
        if any(level in dtype for dtype in dtypes):
            return correlation
    return 0.99999


@pytest.mark.parametrize(
    "device,quantization,compute_type",
    [
        (device, quantization, compute_type)
        for device in _devices()
        for quantization in _DTYPES
        for compute_type in sorted(ctranslate2.get_supported_compute_types(device))
    ],
)
def test_dtype_matrix(tmp_path, device, quantization, compute_type):
    """Every stored type x every compute type this machine supports, against Transformers."""
    model, path = _build(tmp_path, quantization=quantization)
    generator = _generator(path, device=device, compute_type=compute_type)
    ids = _prompt(24)
    actual = _forward(generator, ids)
    assert np.isfinite(actual).all()
    correlation = np.corrcoef(actual.ravel(), _hf_logits(model, ids).ravel())[0, 1]
    assert correlation > _min_correlation(quantization, compute_type)
    assert len(_generate(generator, [ids[:5]], 8)[0]) == 8


@pytest.mark.parametrize("device", _devices())
def test_unsupported_compute_types_fail_cleanly(tmp_path, device):
    """Types this machine cannot run must raise ValueError, never crash or silently change."""
    _, path = _build(tmp_path)
    supported = ctranslate2.get_supported_compute_types(device)
    for compute_type in set(_DTYPES) - supported:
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
    text = "The quick brown fox jumps over the lazy dog. " * 100
    ids = tokenizer(text)["input_ids"][:length]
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
