import pytest
import test_utils

import ctranslate2

_MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


@test_utils.skip_on_windows
def test_eole_decoder_only_conversion(tmp_dir, monkeypatch):
    """Converts a small Llama-style model through Eole and generates text."""
    pytest.importorskip("eole")
    transformers = pytest.importorskip("transformers")

    from eole.bin.main import main as eole_main

    from ctranslate2.converters.eole_ct2 import EoleConverter

    eole_dir = str(tmp_dir.join("eole_model"))
    argv = [
        "eole",
        "convert",
        "HF",
        "--model_dir",
        _MODEL_NAME,
        "--output",
        eole_dir,
        "--dtype",
        "fp32",
        "--tokenizer",
        "hf",
    ]
    monkeypatch.setattr("sys.argv", argv)
    eole_main()

    output_dir = str(tmp_dir.join("ctranslate2_model"))
    EoleConverter(eole_dir).convert(output_dir)

    # The model must be converted as a decoder-only model.
    generator = ctranslate2.Generator(output_dir)
    tokenizer = transformers.AutoTokenizer.from_pretrained(_MODEL_NAME)
    tokens = tokenizer.convert_ids_to_tokens(tokenizer("def fibonacci(n):").input_ids)
    result = generator.generate_batch(
        [tokens], max_length=16, beam_size=1, include_prompt_in_result=False
    )[0]
    text = tokenizer.decode(tokenizer.convert_tokens_to_ids(result.sequences[0]))
    assert text.startswith("\n    if n == 0:\n        return 0")
