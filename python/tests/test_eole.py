import subprocess
import sys

import pytest

import ctranslate2

_MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"


@pytest.mark.skipif(sys.platform == "win32", reason="Not supported on Windows")
def test_eole_decoder_only_conversion(tmp_dir):
    """Converts a small Llama-style model through Eole and generates text."""
    pytest.importorskip("eole")
    transformers = pytest.importorskip("transformers")

    eole_dir = str(tmp_dir.join("eole_model"))
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from eole.bin.main import main; sys.exit(main())",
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
        ],
        check=True,
    )

    from ctranslate2.converters.eole_ct2 import EoleConverter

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
