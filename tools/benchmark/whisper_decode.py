"""Measure Whisper requests with identical features, prompts and output lengths."""

import argparse
import hashlib
import json
import os
import statistics
import time

from pathlib import Path

import numpy as np

import ctranslate2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--features", help="Optional float32 [batch, mel, frames] .npy")
    parser.add_argument("--prompt-ids", type=int, nargs="+", required=True)
    parser.add_argument("--suppress-tokens", type=int, nargs="+", default=[-1])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--flash-attention", action="store_true")
    parser.add_argument("--mode", choices=["decoder", "full"], default="decoder")
    args = parser.parse_args()
    if min(args.batch_size, args.beam_size, args.max_length, args.repeats) <= 0:
        parser.error("batch, beam, length and repeats must be positive")
    if args.warmups < 0:
        parser.error("warmups must be nonnegative")

    model = ctranslate2.models.Whisper(
        args.model,
        device="mps",
        compute_type="float16",
        intra_threads=args.threads,
        inter_threads=1,
        flash_attention=args.flash_attention,
    )
    features = (
        np.load(args.features)
        if args.features
        else np.random.default_rng(2163).normal(
            0, 0.1, (args.batch_size, model.n_mels, 3000)
        )
    )
    features = np.ascontiguousarray(features[: args.batch_size], dtype=np.float32)
    if features.ndim != 3 or features.shape[:2] != (args.batch_size, model.n_mels):
        parser.error("features must match the requested batch and model mel dimensions")
    inputs = ctranslate2.StorageView.from_array(features)
    encode_seconds = None
    if args.mode == "decoder":
        start = time.perf_counter()
        inputs = model.encode(inputs, to_cpu=False)
        encode_seconds = time.perf_counter() - start

    records = []
    for index in range(args.warmups + args.repeats):
        start = time.perf_counter()
        results = model.generate(
            inputs,
            [args.prompt_ids] * args.batch_size,
            beam_size=args.beam_size,
            max_length=args.max_length,
            suppress_tokens=args.suppress_tokens,
            return_scores=True,
        )
        seconds = time.perf_counter() - start
        sequences = [result.sequences_ids[0] for result in results]
        record = dict(
            warmup=index < args.warmups,
            seconds=seconds,
            token_counts=[len(sequence) for sequence in sequences],
            sequences=sequences,
            scores=[result.scores[0] for result in results],
        )
        records.append(record)
        print(json.dumps(record), flush=True)
    if any(record["sequences"] != records[0]["sequences"] for record in records):
        raise RuntimeError("Repeated requests produced different token sequences")
    output = dict(
        settings=vars(args),
        extension=ctranslate2.__file__,
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        environment={
            key: value
            for key, value in os.environ.items()
            if key.startswith(("CT2_MPS_", "DYLD_"))
        },
        encode_seconds=encode_seconds,
        median_seconds=statistics.median(
            record["seconds"] for record in records if not record["warmup"]
        ),
        records=records,
    )
    Path(args.output).write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
