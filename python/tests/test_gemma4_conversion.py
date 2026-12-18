import copy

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
