"""Gemma converter and attention regressions; no checkpoint downloads required."""

import copy
import inspect

import numpy as np
import pytest
import test_utils

import ctranslate2


def _make_gemma_case(family, tmp_path_factory, attention_gain=1, **overrides):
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
    return _make_gemma_case(request.param, tmp_path_factory)


@pytest.fixture(scope="module", params=[1, 2, 4], ids=["mqa", "gqa", "mha"])
def gemma2_attention_case(request, tmp_path_factory):
    return _make_gemma_case(
        2,
        tmp_path_factory,
        num_key_value_heads=request.param,
        attn_logit_softcapping=0.05,
        attention_gain=4,
        sliding_window=4,
    )


def test_gemma2_exports_softcap_and_layer_windows(gemma2_attention_case):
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
            assert layer.self_attention.attn_logit_softcapping == pytest.approx(0.05)
            assert layer.self_attention.sliding_window == (4 if local else 0)
            assert layer.self_attention.absolute_window == local


@pytest.mark.parametrize(
    "device,compute_type",
    [
        ("cpu", "float32"),
        pytest.param("mps", "float32", marks=test_utils.require_mps),
        pytest.param("mps", "float16", marks=test_utils.require_mps),
        pytest.param("cuda", "float32", marks=test_utils.require_cuda),
        pytest.param("cuda", "float16", marks=test_utils.require_cuda),
    ],
)
def test_gemma2_softcap_and_window_scores_and_cached_decode(
    gemma2_attention_case, device, compute_type
):
    import torch

    _, model, _, tokens, path = gemma2_attention_case
    generator = ctranslate2.Generator(
        path, device=device, compute_type=compute_type, intra_threads=2
    )
    tolerance = 3e-3 if compute_type == "float16" else 1e-5
    # Odd prompt lengths before/after the window, in a mixed-length batch.
    prompts = [[2] + [4 + (i * 7) % 60 for i in range(n - 1)] for n in (3, 5, 13)]
    scored = generator.score_batch([[tokens[i] for i in ids] for ids in prompts])
    for ids, result in zip(prompts, scored):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, :-1].float()
            expected = logits.log_softmax(-1)[torch.arange(len(ids) - 1), ids[1:]]
        np.testing.assert_allclose(
            result.log_probs, expected.numpy(), rtol=0, atol=tolerance
        )

    non_eos = [i for i in range(len(tokens)) if i != 1]
    results = generator.generate_batch(
        [[tokens[i] for i in ids] for ids in prompts],
        max_length=8,
        min_length=8,
        sampling_topk=1,
        include_prompt_in_result=False,
        return_logits_vocab=True,
    )
    for prefix, result in zip(prompts, results):
        expected_ids, expected_logits = [], []
        with torch.no_grad():
            for _ in range(8):
                logits = (
                    model(torch.tensor([prefix + expected_ids])).logits[0, -1].float()
                )
                expected_logits.append(logits[non_eos].numpy())
                logits[1] = -float("inf")
                expected_ids.append(int(logits.argmax()))
        assert result.sequences_ids[0] == expected_ids
        # Mixed-length batches also retain forced-prefix logits in the history.
        actual = np.stack(
            [
                np.asarray(step.to_device(ctranslate2.Device.cpu))
                for step in result.logits[0][-8:]
            ]
        )
        np.testing.assert_allclose(
            actual[:, non_eos], expected_logits, rtol=0, atol=tolerance
        )


def test_gemma_exports_attention_and_logit_settings(gemma_case):
    from ctranslate2.specs.attention_spec import RotaryScalingType

    family, model, loader, _, _ = gemma_case
    spec = loader.get_model_spec(copy.deepcopy(model))
    assert spec.decoder.final_logit_softcapping == pytest.approx(0.3)
    for layer in spec.decoder.layer:
        assert layer.self_attention.queries_scale == pytest.approx(16**-0.5)
    if family == 3:
        local, full = [layer.self_attention for layer in spec.decoder.layer]
        assert local.rotary_base == 2_048
        assert local.sliding_window == 32
        assert full.rotary_base == 65_536
        assert full.sliding_window == 0
        assert full.rotary_scaling_type == RotaryScalingType.Linear
        assert full.rotary_scaling_factor == 8


@pytest.mark.parametrize(
    "device,compute_type",
    [
        ("cpu", "float32"),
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
