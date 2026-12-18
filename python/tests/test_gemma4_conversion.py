import copy

import numpy as np
import pytest

transformers = pytest.importorskip("transformers", minversion="5.0")
pytest.importorskip("torch")

if not hasattr(transformers, "Gemma4TextConfig"):
    pytest.skip("This Transformers version has no Gemma 4", allow_module_level=True)

from ctranslate2.converters.transformers import Gemma4Loader  # noqa: E402


def test_gemma4_converts_heterogeneous_head_dim():
    # Same structure as the dense gemma-4-12B/31B checkpoints, with tiny sizes.
    # head_dim != global_head_dim makes the config heterogeneous, and newer
    # Transformers raise on config.head_dim for such configs.
    config = transformers.Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=4,
        layer_types=["sliding_attention", "full_attention"],
    )
    model = transformers.Gemma4ForCausalLM(config).eval()
    Gemma4Loader().get_model_spec(copy.deepcopy(model))


def test_gemma4_sliding_window_prefill_and_generation(tmp_path):
    import torch
    import ctranslate2

    torch.manual_seed(42)
    config = transformers.Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        global_head_dim=16,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        num_kv_shared_layers=0,
        hidden_size_per_layer_input=0,
        sliding_window=4,
        max_position_embeddings=128,
        layer_types=["sliding_attention", "full_attention"],
    )
    config._attn_implementation = "eager"
    model = transformers.Gemma4ForCausalLM(config).eval()
    spec = Gemma4Loader().get_model_spec(copy.deepcopy(model))
    assert spec.decoder.layer[0].self_attention.absolute_window is True
    assert spec.decoder.layer[1].self_attention.sliding_window == 0

    tokens = ["<pad>", "</s>", "<bos>", "<unk>"] + [
        "t%d" % i for i in range(4, 64)
    ]
    spec.register_vocabulary(tokens)
    spec.config.bos_token = "<bos>"
    spec.config.eos_token = "</s>"
    spec.config.unk_token = "<unk>"
    spec.config.layer_norm_epsilon = config.rms_norm_eps
    spec.validate()
    spec.optimize(quantization="float32")
    spec.save(str(tmp_path))
    generator = ctranslate2.Generator(str(tmp_path), device="cpu", intra_threads=2)

    for prompt in ([2, 4, 5], [2] + list(range(4, 17))):
        prompt_tokens = [tokens[i] for i in prompt]
        with torch.no_grad():
            expected = model(torch.tensor([prompt])).logits[0].float().numpy()
        actual = np.asarray(generator.forward_batch([prompt_tokens]))[0]
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

        result = generator.generate_batch(
            [prompt_tokens],
            max_length=5,
            min_length=5,
            sampling_topk=1,
            include_prompt_in_result=False,
            return_logits_vocab=True,
        )[0]
        generated = result.sequences_ids[0]
        actual_steps = np.stack([np.asarray(step) for step in result.logits[0][-5:]])
        with torch.no_grad():
            expected_steps = (
                model(torch.tensor([prompt + generated]))
                .logits[0, len(prompt) - 1 : -1]
                .float()
                .numpy()
            )
        # min_length suppresses EOS in the returned generation logits.
        np.testing.assert_allclose(
            np.delete(actual_steps, 1, axis=1),
            np.delete(expected_steps, 1, axis=1),
            atol=1e-5,
            rtol=1e-5,
        )
