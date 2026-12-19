"""Gemma converter and attention regressions; no checkpoint downloads required."""

import copy
import inspect

import numpy as np
import pytest
import test_utils

import ctranslate2


def _make_gemma_case(
    family, tmp_path_factory, attention_gain=1, decoder_window=None, **overrides
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.57")
    from ctranslate2.converters.transformers import Gemma2Loader, Gemma3Loader

    torch.manual_seed(42)
    options = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        query_pre_attn_scalar=16,  # Must differ from head_dim to catch the old bug.
        final_logit_softcapping=0.3,  # Make the cap observable with random weights.
        # Keep the original converter fixtures independent of attention softcapping.
        attn_logit_softcapping=None,
        sliding_window=32,  # Keep the scored/generated sequences inside the window.
        max_position_embeddings=128,
    )
    if family == 3:
        options["layer_types"] = ["sliding_attention", "full_attention"]
        # Use non-default bases so ignored settings cannot pass unnoticed.
        # Transformers 5 uses per-attention-type RoPE parameters; 4.x stores
        # the global scaling and the two base frequencies in separate fields.
        if (
            "rope_parameters"
            in inspect.signature(transformers.Gemma3TextConfig).parameters
        ):
            options["rope_parameters"] = {
                "full_attention": {
                    "rope_type": "linear",
                    "factor": 8.0,
                    "rope_theta": 65_536.0,
                },
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 2_048.0,
                },
            }
        else:
            options.update(
                rope_scaling={"rope_type": "linear", "factor": 8.0},
                rope_theta=65_536.0,
                rope_local_base_freq=2_048.0,
            )
    options.update(overrides)
    config_class = (
        transformers.Gemma2Config if family == 2 else transformers.Gemma3TextConfig
    )
    model_class = (
        transformers.Gemma2ForCausalLM
        if family == 2
        else transformers.Gemma3ForCausalLM
    )
    config = config_class(**options)
    config._attn_implementation = "eager"
    model = model_class(config).eval()
    if attention_gain != 1:
        with torch.no_grad():
            for layer in model.model.layers:
                layer.self_attn.q_proj.weight.mul_(attention_gain)
                layer.self_attn.k_proj.weight.mul_(attention_gain)
    loader = Gemma2Loader() if family == 2 else Gemma3Loader()
    spec = loader.get_model_spec(copy.deepcopy(model))
    if decoder_window is not None:
        # Deliberately serialize a combination no supported converter emits.
        object.__setattr__(spec.decoder, "sliding_window", np.int32(decoder_window))
    tokens = ["<pad>", "</s>", "<bos>", "<unk>"] + ["t%d" % i for i in range(4, 64)]
    spec.register_vocabulary(tokens)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    path = tmp_path_factory.mktemp("gemma%d" % family)
    spec.validate()
    spec.optimize(quantization="float32")
    spec.save(str(path))
    return family, model, loader, tokens, str(path)


@pytest.fixture(scope="module", params=[2, 3], ids=["gemma2", "gemma3"])
def gemma_case(request, tmp_path_factory):
    # Cross the Gemma 3 local window during prefill and cached decoding.
    options = {"sliding_window": 4} if request.param == 3 else {}
    return _make_gemma_case(request.param, tmp_path_factory, **options)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param({"num_key_value_heads": 1}, id="mqa"),
        pytest.param({"num_key_value_heads": 2}, id="gqa"),
        pytest.param({"num_key_value_heads": 4}, id="mha"),
        pytest.param(
            {"layer_types": ["full_attention", "full_attention"]}, id="softcap-only"
        ),
        pytest.param(
            {"attn_logit_softcapping": None, "attention_gain": 1}, id="window-only"
        ),
    ],
)
def gemma2_attention_case(request, tmp_path_factory):
    options = dict(
        num_key_value_heads=2,
        attn_logit_softcapping=0.05,
        attention_gain=4,
        sliding_window=4,
    )
    options.update(request.param)
    return _make_gemma_case(2, tmp_path_factory, **options)


def test_gemma2_exports_softcap_and_layer_windows(gemma2_attention_case):
    from ctranslate2.specs.model_spec import OPTIONAL

    _, model, loader, _, _ = gemma2_attention_case
    for kinds in (
        None,
        ["sliding_attention", "full_attention"],
        ["full_attention", "sliding_attention"],
    ):
        source = copy.deepcopy(model)
        source.config.layer_types = kinds
        spec = loader.get_model_spec(source)
        for i, layer in enumerate(spec.decoder.layer):
            local = kinds[i] == "sliding_attention" if kinds else i % 2 == 0
            cap = source.config.attn_logit_softcapping
            assert layer.self_attention.attn_logit_softcapping == (
                pytest.approx(cap) if cap else OPTIONAL
            )
            assert layer.self_attention.sliding_window == (4 if local else 0)
            assert layer.self_attention.absolute_window == local


_attention_float_types = [
    ("cpu", "float32"),
    pytest.param("mps", "float32", marks=test_utils.require_mps),
    pytest.param("mps", "float16", marks=test_utils.require_mps),
    pytest.param("cuda", "float32", marks=test_utils.require_cuda),
    pytest.param("cuda", "float16", marks=test_utils.require_cuda),
]


def _reference_greedy(model, prefix, steps=8):
    import torch

    ids, logits_history = [], []
    with torch.no_grad():
        for _ in range(steps):
            logits = model(torch.tensor([prefix + ids])).logits[0, -1].float()
            logits_history.append(logits.numpy().copy())
            logits[1] = -float("inf")
            ids.append(int(logits.argmax()))
    return ids, np.stack(logits_history)


def _reference_logits(model, prefix, generated):
    import torch

    with torch.no_grad():
        return (
            model(torch.tensor([prefix + generated]))
            .logits[0, len(prefix) - 1 : -1]
            .float()
            .numpy()
        )


def _generation_logits(result, steps=8):
    # NumPy has no native bfloat16 array interface.
    return np.stack(
        [
            np.asarray(
                step.to_device(ctranslate2.Device.cpu).to(ctranslate2.DataType.float32)
            )
            for step in result.logits[0][-steps:]
        ]
    )


@pytest.mark.parametrize(
    "device,compute_type",
    _attention_float_types
    + [
        ("cpu", "int8_float32"),
        pytest.param("mps", "bfloat16", marks=test_utils.require_mps),
        pytest.param("cuda", "bfloat16", marks=test_utils.require_cuda),
        pytest.param("cuda", "int8_float16", marks=test_utils.require_cuda),
    ],
)
def test_gemma2_softcap_and_window_scores_and_cached_decode(
    gemma2_attention_case, device, compute_type
):
    import torch

    if compute_type in (
        "bfloat16",
        "int8_float32",
        "int8_float16",
    ) and compute_type not in (ctranslate2.get_supported_compute_types(device)):
        # NVIDIA BF16 requires SM80+; use the same runtime check on HIP/Metal.
        pytest.skip("Device does not support %s inference" % compute_type)
    _, model, _, tokens, path = gemma2_attention_case
    generator = ctranslate2.Generator(
        path, device=device, compute_type=compute_type, intra_threads=2
    )
    assert generator.compute_type == compute_type
    quantized = compute_type.startswith("int8")
    check_logits = not quantized or compute_type == "int8_float32"
    tolerance = {
        "float32": 1e-5,
        "float16": 3e-3,
        "bfloat16": 3e-2,
        # Loose: AVX2 INT8 kernels (e.g. oneDNN on AMD CPUs without AVX-512)
        # reach ~0.17 max error on this tiny random model.
        "int8_float32": 0.25,
    }.get(compute_type)
    # Odd prompt lengths before/after the window, in a mixed-length batch.
    prompts = [[2] + [4 + (i * 7) % 60 for i in range(n - 1)] for n in (3, 5, 13)]
    if not quantized:
        scored = generator.score_batch([[tokens[i] for i in ids] for ids in prompts])
        for ids, result in zip(prompts, scored):
            with torch.no_grad():
                logits = model(torch.tensor([ids])).logits[0, :-1].float()
                expected = logits.log_softmax(-1)[torch.arange(len(ids) - 1), ids[1:]]
            np.testing.assert_allclose(
                result.log_probs, expected.numpy(), rtol=0, atol=tolerance
            )

    non_eos = [i for i in range(len(tokens)) if i != 1]
    # CPU INT8 backends can rank near-tied tokens differently in this random
    # model. Check the logits and reference gap rather than exact FP32 IDs.
    # Float paths additionally check eight incremental decoding steps.
    steps = 1 if quantized else 8
    results = generator.generate_batch(
        [[tokens[i] for i in ids] for ids in prompts],
        max_length=steps,
        min_length=steps,
        sampling_topk=1,
        include_prompt_in_result=False,
        return_logits_vocab=check_logits,
    )
    for prefix, result in zip(prompts, results):
        actual_ids = result.sequences_ids[0]
        if compute_type in ("bfloat16", "int8_float32"):
            # Compare on the actual history and verify native greedy selection.
            expected_logits = _reference_logits(model, prefix, actual_ids)
            actual = _generation_logits(result, steps)
            assert actual_ids == np.argmax(actual, axis=-1).tolist()
            np.testing.assert_array_less(
                expected_logits[:, non_eos].max(axis=-1)
                - expected_logits[np.arange(steps), actual_ids],
                2 * tolerance,
            )
        else:
            expected_ids, expected_logits = _reference_greedy(model, prefix, steps)
            assert actual_ids == expected_ids
        # Mixed-length batches also retain forced-prefix logits in the history.
        if check_logits:
            np.testing.assert_allclose(
                _generation_logits(result, steps)[:, non_eos],
                expected_logits[:, non_eos],
                rtol=0,
                atol=tolerance,
            )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("mps", marks=test_utils.require_mps),
        pytest.param("cuda", marks=test_utils.require_cuda),
    ],
)
def test_gemma2_window_beam_search_matches_transformers(gemma2_attention_case, device):
    import torch

    _, model, _, tokens, path = gemma2_attention_case
    generator = ctranslate2.Generator(
        path, device=device, compute_type="float32", intra_threads=2
    )
    prompts = [[2] + [4 + (i * 7) % 60 for i in range(n - 1)] for n in (5, 13)]
    results = generator.generate_batch(
        [[tokens[i] for i in ids] for ids in prompts],
        beam_size=3,
        num_hypotheses=3,
        length_penalty=0,
        max_length=8,
        # Keep all vocabulary items available in both beam implementations.
        # EOS/min-length filtering has different normalization conventions.
        end_token=[],
        include_prompt_in_result=False,
    )
    for prefix, result in zip(prompts, results):
        with torch.no_grad():
            expected = model.generate(
                torch.tensor([prefix]),
                num_beams=3,
                num_return_sequences=3,
                length_penalty=0,
                max_new_tokens=8,
                do_sample=False,
                eos_token_id=None,
                pad_token_id=0,
            )
        assert result.sequences_ids == expected[:, len(prefix) :].tolist()


@pytest.mark.parametrize("device,compute_type", _attention_float_types)
def test_gemma2_prefill_with_nonempty_and_reused_cache(
    gemma2_attention_case, device, compute_type
):
    _, model, _, tokens, path = gemma2_attention_case
    generator = ctranslate2.Generator(
        path, device=device, compute_type=compute_type, intra_threads=2
    )
    static_prefix = [2, 4, 11]
    chunks = [[18, 25, 32], [18, 25, 32, 39, 46, 53, 60, 7, 14, 21]]
    expected = [_reference_greedy(model, static_prefix + chunk) for chunk in chunks]
    non_eos = [i for i in range(len(tokens)) if i != 1]
    tolerance = 3e-3 if compute_type == "float16" else 1e-5
    # The second prefill has >1 query at offset 3. Check an uncached static
    # prefix, a cache miss/save, and reuse of that saved prefix on the third call.
    for cache_static_prompt in (False, True, True):
        results = generator.generate_batch(
            [[tokens[i] for i in chunk] for chunk in chunks],
            static_prompt=[tokens[i] for i in static_prefix],
            cache_static_prompt=cache_static_prompt,
            include_prompt_in_result=False,
            max_length=8,
            min_length=8,
            return_logits_vocab=True,
        )
        for result, (expected_ids, expected_logits) in zip(results, expected):
            assert result.sequences_ids[0] == expected_ids
            np.testing.assert_allclose(
                _generation_logits(result)[:, non_eos],
                expected_logits[:, non_eos],
                rtol=0,
                atol=tolerance,
            )


@pytest.mark.parametrize(
    "layer_types",
    [[], ["full_attention"], ["full_attention"] * 3, ["unknown", "full_attention"]],
    ids=["empty", "short", "long", "unknown"],
)
def test_gemma2_rejects_invalid_layer_schedule(gemma2_attention_case, layer_types):
    _, model, loader, _, _ = gemma2_attention_case
    source = copy.deepcopy(model)
    source.config.layer_types = layer_types
    with pytest.raises(ValueError, match="attention layer schedule"):
        loader.get_model_spec(source)


def test_gemma2_rejects_trimming_absolute_window_cache(tmp_path_factory):
    _, _, _, _, path = _make_gemma_case(
        2, tmp_path_factory, sliding_window=4, decoder_window=4
    )
    with pytest.raises(
        ValueError, match="cannot be combined with absolute layer windows"
    ):
        ctranslate2.Generator(path, device="cpu", compute_type="float32")


@test_utils.require_mps
def test_gemma2_warns_once_when_flash_attention_falls_back(tmp_path_factory, capfd):
    _, _, _, _, path = _make_gemma_case(
        2, tmp_path_factory, attn_logit_softcapping=0.05, sliding_window=4
    )
    generator = ctranslate2.Generator(
        path, device="mps", compute_type="float16", flash_attention=True
    )
    captured = capfd.readouterr()
    assert (captured.out + captured.err).count("decoder layer(s) require generic") == 1
    assert generator.generate_batch([["<bos>", "t4"]], max_length=2)


def test_gemma_exports_attention_and_logit_settings(gemma_case):
    from ctranslate2.specs.attention_spec import RotaryScalingType
    from ctranslate2.specs.model_spec import OPTIONAL

    family, model, loader, _, _ = gemma_case
    spec = loader.get_model_spec(copy.deepcopy(model))
    assert spec.decoder.final_logit_softcapping == pytest.approx(0.3)
    for layer in spec.decoder.layer:
        assert layer.self_attention.queries_scale == pytest.approx(16**-0.5)
    if family == 3:
        local, full = [layer.self_attention for layer in spec.decoder.layer]
        assert local.rotary_base == 2_048
        assert getattr(spec.decoder, "sliding_window", OPTIONAL) is OPTIONAL
        assert local.sliding_window == model.config.sliding_window
        assert local.absolute_window
        assert full.absolute_window is OPTIONAL
        assert full.rotary_base == 65_536
        assert full.sliding_window == 0
        assert full.rotary_scaling_type == RotaryScalingType.Linear
        assert full.rotary_scaling_factor == 8


@pytest.mark.parametrize(
    "device,compute_type",
    [
        ("cpu", "float32"),
        pytest.param("cuda", "float32", marks=test_utils.require_cuda),
        pytest.param("mps", "float32", marks=test_utils.require_mps),
        pytest.param("mps", "float16", marks=test_utils.require_mps),
    ],
)
def test_gemma_scores_and_cached_decode_match_transformers(
    gemma_case, device, compute_type
):
    import torch

    _, model, _, tokens, path = gemma_case
    ids = [2, 5, 9, 12, 17, 22, 31, 8]
    with torch.no_grad():
        logits = model(torch.tensor([ids])).logits[0, :-1].float()
        expected = logits.log_softmax(-1)[torch.arange(len(ids) - 1), ids[1:]].numpy()

    generator = ctranslate2.Generator(
        path, device=device, compute_type=compute_type, intra_threads=2
    )
    scored = generator.score_batch([[tokens[i] for i in ids]])[0]
    assert scored.tokens == [tokens[i] for i in ids[1:]]
    tolerance = 3e-3 if compute_type == "float16" else 1e-5
    np.testing.assert_allclose(scored.log_probs, expected, rtol=0, atol=tolerance)

    # Compare CT2's incremental KV-cache path with full-prefix HF forwards.
    # Disable EOS in both references for eight deterministic decode steps.
    prefix = ids[:4]
    expected_ids = []
    expected_logits = []
    non_eos_ids = [i for i in range(len(tokens)) if i != 1]
    with torch.no_grad():
        for _ in range(8):
            logits = model(torch.tensor([prefix + expected_ids])).logits[0, -1].float()
            expected_logits.append(logits[non_eos_ids].numpy())
            logits[1] = -float("inf")
            expected_ids.append(int(logits.argmax()))
    result = generator.generate_batch(
        [[tokens[i] for i in prefix]],
        max_length=8,
        min_length=8,
        sampling_topk=1,
        include_prompt_in_result=False,
        return_logits_vocab=True,
    )[0]
    assert result.sequences_ids[0] == expected_ids
    # Token IDs alone can stay unchanged when cached RoPE positions are wrong.
    actual_logits = np.stack(
        [
            np.asarray(step.to_device(ctranslate2.Device.cpu))
            for step in result.logits[0]
        ]
    )
    np.testing.assert_allclose(
        actual_logits[:, non_eos_ids],
        expected_logits,
        rtol=0,
        atol=tolerance,
    )


def test_t5gemma_exports_attention_softcap():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.57")
    if not hasattr(transformers, "T5GemmaModuleConfig"):
        pytest.skip("T5Gemma is not available in this Transformers version")
    from ctranslate2.converters.transformers import T5GemmaLoader

    module = dict(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        sliding_window=32,
        layer_types=["full_attention"] * 2,
        attn_logit_softcapping=7.0,
        max_position_embeddings=128,
    )
    config = transformers.T5GemmaConfig(
        encoder=transformers.T5GemmaModuleConfig(**module),
        decoder=transformers.T5GemmaModuleConfig(
            cross_attention_hidden_size=32, **module
        ),
    )
    torch.manual_seed(0)
    model = transformers.T5GemmaForConditionalGeneration(config).eval()

    spec = T5GemmaLoader().get_model_spec(model)
    layers = list(spec.encoder.layer) + list(spec.decoder.layer)
    assert len(layers) == 4
    for layer in layers:
        assert layer.self_attention.attn_logit_softcapping == pytest.approx(7.0)
    for layer in spec.decoder.layer:
        assert layer.attention.attn_logit_softcapping == pytest.approx(7.0)
