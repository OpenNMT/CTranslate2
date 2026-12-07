"""Gemma converter regressions for #2164; no checkpoint downloads required."""

import copy
import inspect

import numpy as np
import pytest
import test_utils

import ctranslate2


@pytest.fixture(scope="module", params=[2, 3], ids=["gemma2", "gemma3"])
def gemma_case(request, tmp_path_factory):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="4.57")
    from ctranslate2.converters.transformers import Gemma2Loader, Gemma3Loader

    family = request.param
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
        # Attention softcapping is not implemented in CT2. Isolate #2164's fixes;
        # these tests do not establish full pretrained Gemma 2 fidelity.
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
