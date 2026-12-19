# Metal attention dispatch and Whisper results on M1

The raw tiled kernel is slower than generic attention for long M1 shapes. The
operator now retains generic attention for those shapes, even when explicitly
opted in. Tiled dispatch is limited to FP16, 16–32 queries and keys, depth 32 or
64, and 4–12 batch-times-head matrices. FP32, tiny matrices, larger contexts and
wide heads fall back. Model defaults are unchanged.

The operator also validates exact BHT mask shape, non-null aligned buffers and
input/output overlap before resizing output. Non-owning input views into output
cannot be invalidated by reallocation before validation.

## Operator results

Release arm64, Apple M1 with 7 GPU cores and 8 GB memory. Three rotating-order
rounds follow five warm-ups per path. The standard sweep uses 20 calls per round;
the short-shape confirmation uses 200. Queued mode waits after a batch of calls;
synchronized mode waits after each call. Times include host dispatch and GPU
completion. All outputs pass numerical parity before timing.

For the FP16 Whisper encoder shape (12 heads, 1500 queries/keys, depth 64), queued
medians are **9.9816 ms generic, 15.4155 ms raw tiled, and 10.0279 ms through the
selected path**. The selected path is generic. For 4 heads, 32 tokens and depth
64, selected FP16 measures **2.61× queued and 1.21× synchronized**. All 36 retained
short-shape comparisons win in the confirmation sweep (minimum median 1.21×).
These are operator measurements.

[operator.csv](operator.csv) includes every shape, dtype, mask and mode, all
three timing samples, medians, selected path and maximum absolute error. Raw
kernels remain benchmarkable independently of the production dispatch policy.
This benchmark retains the paths' outputs and the generic attention matrix;
it does not measure peak-memory savings.

## Real Whisper inference

Model: `Systran/faster-whisper-small.en`, FP16, revision
`d1d751a5f8271d482d14ca55d9e2deeebbae577f`. The repository JFK and Mr Quilter
recordings are padded to 30-second windows, alternated across the batch, with a
small deterministic leading offset per item. All variants use identical feature
arrays, tokenizer, no-timestamps prompt, beam settings and 128-token cap.
Sampling uses TopK 1. Two CPU threads and one worker are used.

Upstream `0c06e21d` is compared with this PR using the same Python extension and
build flags. Three rounds rotate process order. Each configuration has an
untimed warm-up. Model loading, feature extraction and result validation are
excluded from warm timings. Encoder, decoder using precomputed GPU memory, and
full encoder-plus-decoder latency are measured separately and need not sum.
First-request measurements are retained in the CSV.

The encoder-opt-in library is an isolated benchmark build using
[encoder-opt-in.patch](encoder-opt-in.patch). It explicitly requests tiled
attention for encoder self-attention through the shared helper. The patch is
not applied to production model code. This tests the fallback when opted in,
as well as normal model defaults.

Median full model latency, seconds:

| Batch | Beam | Upstream | PR defaults | PR encoder opted in | Returned tokens |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 0.7814 | 0.7830 | 0.7844 | 26 |
| 1 | 5 | 0.9628 | 0.9626 | 0.9863 | 26 |
| 4 | 1 | 2.8484 | 2.8412 | 2.8558 | 96 |
| 4 | 5 | 3.5632 | 3.5955 | 3.6649 | 96 |

The PR default medians range from −0.25% to +0.91% versus upstream. The separate
opt-in processes vary more (up to +2.85%), so a second experiment alternates
off/on in the same warmed process, five pairs per configuration:

| Batch | Beam | Encoder off/on, seconds | Full model off/on, seconds | Full model change |
| --- | --- | --- | --- | --- |
| 1 | 1 | 0.3876 / 0.3876 | 0.7742 / 0.7733 | −0.12% |
| 1 | 5 | 0.3878 / 0.3874 | 0.9478 / 0.9555 | +0.82% |
| 4 | 1 | 1.6626 / 1.6539 | 2.8512 / 2.8725 | +0.75% |
| 4 | 5 | 2.1880 / 2.2254 | 3.6163 / 3.6703 | +1.50% |

These small M1 wall-time differences do not establish a Whisper speedup.
A separate profiled opt-in run launches 72 generic batched GEMMs and **zero
tiled-attention kernels**, with zero CPU fallbacks. Profile timings are excluded
from the tables.

All 36 process/configuration cases and 40 paired trials preserve encoder tensors,
generated token IDs and sequence scores exactly. Every encoder output and score
is finite. [whisper.csv](whisper.csv) contains raw encoder, decoder, full-model
and first-request times, token counts and output hashes. The paired timings are
in [whisper-paired.csv](whisper-paired.csv).

## Reproduction

Build upstream and this PR as Release arm64 with MPS, Accelerate and Ruy enabled,
MKL disabled and OpenMP runtime NONE. Use a compatible Python extension for both
libraries, the same local model and sequential runs. Set `DYLD_LIBRARY_PATH` to
the library for each process. No compilation or other tests ran concurrently
with the reported timing rounds.

```sh
CT2_MPS_BENCH_SAMPLES=20 build/tests/benchmark_mps bidirectional-attention
CT2_MPS_BENCH_SAMPLES=200 build/tests/benchmark_mps bidirectional-attention-short
python tools/benchmark/whisper_attention.py --model "$MODEL" --audio-dir tests/data/audio --output whisper.json --label candidate
```

Run three rounds with rotating build order. For the explicit encoder opt-in and
paired experiment, apply `encoder-opt-in.patch` in a disposable benchmark worktree
and build its library separately. Run the same script with
`CT2_BENCH_MPS_TILED_ENCODER=1` and `--paired-encoder-opt-in`. Production code does
not read this benchmark-only environment variable.

Native CPU/Metal: **678 passed, 33 explicit skips**. Python storage/translation:
**73 passed, 5 skips**. Both shared-helper tests pass with tiled dispatch disabled.
Other Apple GPUs, larger Whisper checkpoints and corpus-level transcription
quality remain unqualified. CUDA implementation sources are unchanged by this
revision; CUDA runtime execution is not available on this Mac.

[metadata.json](metadata.json) records hardware, build flags, model/library/source
hashes and validation counts.
