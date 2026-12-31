"""Opt-in real decoder regressions using existing local checkpoints."""

import json
import os
import subprocess
import sys

from pathlib import Path

import pytest
import test_utils


def _local_models():
    model = os.environ.get("CT2_MPS_LLM_MODEL")
    source = os.environ.get("CT2_MPS_LLM_SOURCE")
    if not model or not source:
        pytest.skip(
            "Set CT2_MPS_LLM_MODEL and CT2_MPS_LLM_SOURCE to local pinned models"
        )
    return model, source


def _run(*arguments):
    # Use fresh processes to bound memory and exercise the default execution
    # path without inherited experimental overrides.
    environment = {k: v for k, v in os.environ.items() if not k.startswith("CT2_MPS_")}
    result = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), *map(str, arguments)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@test_utils.require_mps
@pytest.mark.parametrize("length", [33, 2048, 2051])
@pytest.mark.parametrize("flash_attention", [False, True])
def test_real_decoder_repeated_prefill_logits_are_finite(length, flash_attention):
    _run("prefill", *_local_models(), "mps", int(flash_attention), length)


@test_utils.require_mps
@pytest.mark.parametrize("capture_logits", [False, True])
def test_flash_mixed_length_batch_greedy_cpu_parity(capture_logits):
    model, source = _local_models()
    outputs = {
        device: _run("batch", model, source, device, int(capture_logits), 0)
        for device in ("cpu", "mps")
    }
    assert outputs["mps"] == outputs["cpu"]


def _prompts(tokenizer, lengths):
    context = tokenizer.encode(
        "The observatory recorded the temperature and wind every morning. "
        "The researchers compared these measurements across several seasons. ",
        add_special_tokens=False,
    )
    question = tokenizer.encode(
        "\nExplain how repeated measurements help identify reliable trends.\n",
        add_special_tokens=False,
    )
    prompts = []
    for length in lengths:
        suffix = question[-min(length, len(question)) :]
        needed = length - len(suffix)
        ids = (context * ((needed + len(context) - 1) // len(context)))[:needed]
        prompts.append(ids + suffix)
    return prompts


def _worker(mode, model, source, device, option, length):
    import numpy as np

    from transformers import AutoTokenizer

    import ctranslate2

    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    flash = bool(int(option)) if mode == "prefill" else device == "mps"
    generator = ctranslate2.Generator(
        model,
        device=device,
        compute_type="float32" if device == "cpu" else "float16",
        flash_attention=flash,
        inter_threads=1,
        intra_threads=4,
    )
    prompts = _prompts(tokenizer, [int(length)] if mode == "prefill" else [33, 65])
    options = dict(
        include_prompt_in_result=False,
        beam_size=1,
        sampling_topk=1,
        max_length=4 if mode == "prefill" else 8,
        min_length=4 if mode == "prefill" else 8,
        end_token=[],
        return_logits_vocab=mode == "prefill" or bool(int(option)),
        return_scores=mode == "batch" and bool(int(option)),
    )
    expected = None
    # Repeat after rotary/cache growth, including the 2048-token boundary.
    for _ in range(3 if mode == "prefill" else 1):
        results = generator.generate_batch(
            [tokenizer.convert_ids_to_tokens(ids) for ids in prompts], **options
        )
        sequences = [result.sequences_ids[0] for result in results]
        if expected is not None:
            assert sequences == expected
        expected = sequences
        if options["return_logits_vocab"]:
            for result in results:
                for step in result.logits[0]:
                    logits = np.array(step.to_device(ctranslate2.Device.cpu), copy=True)
                    assert np.isfinite(logits).all()
    print(json.dumps(expected))


if __name__ == "__main__":
    _worker(*sys.argv[1:])
