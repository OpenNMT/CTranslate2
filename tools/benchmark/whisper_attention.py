"""Measure real Whisper inference with a local model and repository audio fixtures.

Run each build in a separate process with its library on DYLD_LIBRARY_PATH.
Model loading and feature extraction are excluded from warm timings.
"""

import argparse
import hashlib
import json
import os
import platform
import time

from pathlib import Path

import numpy as np

from faster_whisper.feature_extractor import FeatureExtractor
from tokenizers import Tokenizer

import ctranslate2


def timed(function):
    start = time.perf_counter()
    result = function()
    return result, time.perf_counter() - start


def summarize(results):
    scores = [result.scores for result in results]
    assert np.isfinite(scores).all(), scores
    tokens = [result.sequences_ids for result in results]
    return {"tokens": tokens, "scores": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 5])
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--paired-encoder-opt-in",
        action="store_true",
        help="Compare off/on in one process; requires the benchmark-only encoder patch",
    )
    args = parser.parse_args()

    extractor = FeatureExtractor()
    audio = [np.load(args.audio_dir / name) for name in ("jfk.npy", "mr_quilter.npy")]
    features = []
    for i in range(max(args.batches)):
        sample = np.pad(audio[i % len(audio)], (i * 127, 0))
        sample = np.pad(sample, (0, max(0, 480000 - len(sample))))[:480000]
        features.append(extractor(sample)[:, :3000])
    features = np.ascontiguousarray(features, dtype=np.float32)
    assert features.shape == (max(args.batches), 80, 3000)
    tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
    prompt = [
        tokenizer.token_to_id(token)
        for token in ("<|startoftranscript|>", "<|notimestamps|>")
    ]
    assert None not in prompt
    model, load_seconds = timed(
        lambda: ctranslate2.models.Whisper(
            str(args.model),
            device="mps",
            compute_type=args.compute_type,
            intra_threads=2,
            inter_threads=1,
            flash_attention=False,
        )
    )
    record = {
        "label": args.label,
        "model": str(args.model.resolve()),
        "compute_type": model.compute_type,
        "feature_sha256": hashlib.sha256(features.tobytes()).hexdigest(),
        "load_seconds": load_seconds,
        "platform": platform.platform(),
        "ctranslate2": ctranslate2.__version__,
        "module": ctranslate2.__file__,
        "max_length": args.max_length,
        "cases": [],
    }
    for batch in args.batches:
        source = ctranslate2.StorageView.from_array(features[:batch])
        for beam in args.beams:
            options = dict(
                beam_size=beam,
                max_length=args.max_length,
                return_scores=True,
                sampling_topk=1,
                sampling_temperature=1.0,
            )
            prompts = [prompt] * batch
            warm, first_seconds = timed(
                lambda: model.generate(source, prompts, **options)
            )
            # encode() explicitly synchronizes its device stream before returning.
            encoded, encoder_seconds = timed(lambda: model.encode(source))
            decoded, decoder_seconds = timed(
                lambda: model.generate(encoded, prompts, **options)
            )
            full, total_seconds = timed(
                lambda: model.generate(source, prompts, **options)
            )
            warm, decoded, full = map(summarize, (warm, decoded, full))
            assert warm["tokens"] == decoded["tokens"] == full["tokens"]
            values = np.asarray(encoded.to_device(ctranslate2.Device.cpu))
            assert np.isfinite(values).all()
            encoder_path = args.output.with_name(
                f"{args.output.stem}-b{batch}-encoder.npy"
            )
            np.save(encoder_path, values)
            case = {
                "batch": batch,
                "beam": beam,
                "first_request_seconds": first_seconds,
                "encoder_seconds": encoder_seconds,
                "decoder_seconds": decoder_seconds,
                "total_seconds": total_seconds,
                "returned_tokens": sum(
                    len(seq) for item in full["tokens"] for seq in item
                ),
                "encoder_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
                **full,
            }
            if args.paired_encoder_opt_in:
                paired = []
                flag = "CT2_BENCH_MPS_TILED_ENCODER"
                initial = os.environ.get(flag)
                for round_index in range(5):
                    for enabled in (
                        [False, True] if round_index % 2 == 0 else [True, False]
                    ):
                        if enabled:
                            os.environ[flag] = "1"
                        else:
                            os.environ.pop(flag, None)
                        encoded, encoder_seconds = timed(lambda: model.encode(source))
                        result, total_seconds = timed(
                            lambda: model.generate(source, prompts, **options)
                        )
                        assert summarize(result) == full
                        tensor = np.asarray(encoded.to_device(ctranslate2.Device.cpu))
                        assert (
                            hashlib.sha256(tensor.tobytes()).hexdigest()
                            == case["encoder_sha256"]
                        )
                        paired.append(
                            dict(
                                round=round_index,
                                enabled=enabled,
                                encoder_seconds=encoder_seconds,
                                total_seconds=total_seconds,
                            )
                        )
                if initial is None:
                    os.environ.pop(flag, None)
                else:
                    os.environ[flag] = initial
                case["paired_encoder_opt_in"] = paired
            record["cases"].append(case)
            print(
                json.dumps(
                    {k: v for k, v in case.items() if k not in ("tokens", "scores")}
                ),
                flush=True,
            )
    args.output.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
