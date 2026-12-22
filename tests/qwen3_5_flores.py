"""Score both Qwen3.5 models on the fixed English-Catalan FLORES-200 slice."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
}


def read_lines(directory, language, digest):
    lines = (
        (directory / f"flores200.{language}")
        .read_text(encoding="utf-8")
        .splitlines()[:400]
    )
    if (
        len(lines) != 400
        or hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest() != digest
    ):
        raise ValueError(f"Unexpected FLORES-200 data for {language}")
    return lines


def evaluate(args, name, revision, sources, references):
    tokenizer = AutoTokenizer.from_pretrained(
        name, revision=revision, padding_side="left"
    )
    prompts = [
        tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Translate the following English text to Catalan. "
                    "Return only the translation.\n" + text,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for text in sources
    ]
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if digest != "ed3c2b51f0adf6b3b6332a8369b11b265a2a9497eb4ce97330d2d2b0ad0e58c3":
        raise ValueError(f"{name} prompt tokens differ from the recorded baseline")
    if args.hf_reference:
        model = (
            AutoModelForCausalLM.from_pretrained(
                name, revision=revision, dtype=torch.float32
            )
            .eval()
            .to(args.device)
        )
    else:
        import ctranslate2

        with tempfile.TemporaryDirectory() as path:
            ctranslate2.converters.TransformersConverter(
                name, revision=revision
            ).convert(path, quantization="float32", force=True)
            model = ctranslate2.Generator(
                path, device=args.device, compute_type="float32"
            )
    order = sorted(range(400), key=lambda i: len(ids[i]))
    translations = [None] * 400
    for start in range(0, 400, 8):
        indices = order[start : start + 8]
        batch = [ids[i] for i in indices]
        if args.hf_reference:
            inputs = tokenizer.pad(
                {"input_ids": batch}, padding=True, return_tensors="pt"
            ).to(args.device)
            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    do_sample=False,
                    num_beams=1,
                    max_new_tokens=128,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )
            generated = output[:, inputs.input_ids.shape[1] :].tolist()
        else:
            results = model.generate_batch(
                [tokenizer.convert_ids_to_tokens(row) for row in batch],
                beam_size=1,
                sampling_topk=1,
                include_prompt_in_result=False,
                max_length=128,
            )
            generated = [result.sequences_ids[0] for result in results]
        for i, row in zip(indices, generated):
            translations[i] = tokenizer.decode(row, skip_special_tokens=True).strip()
        print(name, start + 8, translations[indices[0]][:80], flush=True)
    metric = sacrebleu.metrics.BLEU(tokenize="13a")
    score = metric.corpus_score(translations, [references])
    print(name, score, metric.get_signature(), flush=True)
    engine = "hf" if args.hf_reference else "ct2"
    (args.output / f"{name.split('/')[-1]}-{engine}-{args.device}.json").write_text(
        json.dumps(translations, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--hf-reference",
        action="store_true",
        help="Regenerate the one-time Transformers baseline",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = read_lines(
        args.data,
        "eng",
        "6dce5772953455add6274a650e703b9fad361b32edbbc21e018c3a01199cae2e",
    )
    references = read_lines(
        args.data,
        "cat",
        "050c38659d8074e41faf71af03fb2d4ea7fdce05dfbe518681b10d924bd96922",
    )
    for name, revision in MODELS.items():
        evaluate(args, name, revision, sources, references)
