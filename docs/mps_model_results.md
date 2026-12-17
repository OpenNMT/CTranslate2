# MPS model results and implementation scope

These measurements use an Apple M1 MacBook Air with seven GPU cores, 8 GB
unified memory, macOS 27.0.1 and native arm64 Release builds. They are recorded
development measurements, not a benchmark of every supported checkpoint or of
the final integration commit. Source revisions and measured library
hashes are retained in the linked reports. Correctness checks run separately
from timing; large-model checks with constrained command submission do not
provide throughput figures.

## What this extension adds

- Native Metal attention: FP32 online softmax, tiled prefill, split-K/vector
  decode, compact GQA/MQA storage, causal and absolute sliding-window masks.
  Supported kernels avoid materializing the complete attention matrix.
- Weight-only `int4_float16`: group-64 conversion and persistent packed weights,
  with dequantization fused into dense and expert GEMV/GEMM. Full matrices are
  never dequantized for each token.
- Compatible Mixtral, Qwen3 MoE and Qwen2 MoE decoders: FP32 router projection,
  GPU TopK, grouping, indirect expert execution and weighted gathering, including
  empty/uneven expert loads, shared experts, INT4 experts and explicit windows.
- Compact cache growth, in-place append and GPU beam gathering. FP16 is the
  recommended storage format. INT8/INT5/INT4 cache options remain experimental
  and fail the real-model quality gates described below.
- Gemma2/Gemma3/Phi3 converter and numerical corrections, including attention
  scaling, layer schedules, softcaps, RMSNorm epsilon and LongRoPE state.
  Gemma2 uses FP32 activations with FP16/INT4 weights to limit decoding drift.
- Model/operator regressions, independent CPU source references, exact-token
  llama.cpp replay and corpus perplexity tools. The existing temperature,
  TopK, TopP, greedy and seeded sampling paths are exercised by decoder tests.

The extension builds on the already merged MPS backend. Its existing RMSNorm,
RoPE, stream batching and general elementwise kernels are not new features of
this PR. The T5Gemma2 numerical fixes and Metal Whisper timestamp rules are now
upstream and retained through the upstream merge.

## Model coverage

Errors below compare against independent source models. INT4 references quantize
source weights independently; matching an INT4 reference is different from
matching the original FP16 model's quality. Reported RMS errors are the largest
case-level values in each stated comparison.

| Model | Tested configuration | Correctness result | Performance evidence |
|---|---|---|---|
| `Qwen/Qwen3-0.6B` | FP16 weights/cache; native compact attention | All 32 output IDs match llama.cpp at each 32/128/512/2048-token shape and repetition | Matched table below; CT2 remains slower |
| Same dense Qwen3 | Group-64 INT4 weights, FP16 cache | All eight greedy IDs match independent CPU at 7/33 tokens; cached max error 0.063873, RMS 0.011473 | Full WikiText-2 quality table below; no matched llama.cpp Q4 speed claim |
| `DavidAU/Qwen3-MOE-4x0.6B-2.4B-Writing-Thunder-V1.2` | FP16 weights/cache | Full/cached max error 0.17673, RMS 0.01034 at 7/33 tokens; cached max 0.11044, RMS 0.01024 at 32/128/512/2048/2051; checked greedy IDs match | Historical FP16 and INT4 baselines and controlled decode A/B below |
| Same Qwen3 MoE | INT4 weights, FP16 cache | Full/cached max error 0.08717, RMS 0.01197 at 7/33 tokens; checked greedy IDs match independently quantized source | INT4 table is not a comparison with llama.cpp Q4 |
| `google/gemma-2-2b` | INT4 weights, explicit FP16 cache, FP32 activations | 4,097-token prompt crosses the 4,096 window; both greedy IDs match; cached max error 0.020956, RMS 0.004344 | Correctness only; softcapped attention still uses the generic GPU path |
| `google/gemma-3-1b-it` | FP16 weights/cache | 33/513/1025-token prompts; all 12 greedy IDs match; full/cached max error 0.096236, RMS 0.015781 | No isolated throughput benchmark recorded |
| `microsoft/Phi-3-mini-128k-instruct` | INT4 weights, FP16 cache | 33/4097-token prompts; all eight greedy IDs match; full/cached max error 0.109780, RMS 0.019547 | No isolated throughput benchmark recorded; 128K inference is not qualified |
| `jordimas/t5gemma-2-270m-270m` | Stored FP16 weights, FP32 MPS activations/KV | 32/32 source argmax positions; max error 0.009190, RMS 0.001808; 12 complete-generation requests match CPU tokens | Inherited from the separate numerical follow-up; no new throughput claim |
| GPT-2 | Small source-model regressions, FP32/FP16/BF16 | Large finite GELU inputs produce finite logits and valid greedy/beam outputs | Regression coverage, not a new real-checkpoint speed result |
| Mixtral / Qwen2 MoE | Small independent source models, FP16 and INT4 | Router semantics, full/cached logits, beam ordering, shared experts and explicit windows pass tested cases | No real Mixtral/Qwen2 MoE throughput benchmark recorded |
| Whisper / Marian | Local FP16 checkpoints | Exact saved Whisper tokens and Marian hypotheses retained | Exploratory self-attention A/B below; not corpus WER/BLEU qualification |

Pinned additional model revisions: Gemma2
`c5ebcd40d208330abc697524c919956e692655cf`, Gemma3
`dcc83ea841ab6100d6b47a070329e1ba4cf78752`, Phi3
`f3c06aed622e14ca0abf5115094e4fc9a9948f36`, T5Gemma2
`dfb6d0d619d8e6d42f279a6197abb90dec0137c1`.

## Dense Qwen3: matched FP16 baseline

Source revision `c1899de289a04d12100db370d81485cdf75e47ca`. Both engines use
FP16 weights and K/V, identical prompt IDs, 32 output tokens, one worker/slot,
four CPU threads, greedy TopK 1, TopP 1, temperature 1 and seed 42. Processes
run separately. Values are three warm-request medians after one first request
per shape. No optimization speedup is inferred from this baseline.

| Prompt tokens | CT2 TTFT, s | llama.cpp TTFT, s | CT2 decode, tok/s | llama.cpp decode, tok/s |
|---:|---:|---:|---:|---:|
| 32 | 0.0805 | 0.0346 | 32.30 | 44.06 |
| 128 | 0.1611 | 0.0837 | 32.57 | 44.31 |
| 512 | 0.5875 | 0.3132 | 28.23 | 42.07 |
| 2048 | 3.3616 | 1.5747 | 27.61 | 36.87 |

CT2 reaches 67–75% of llama.cpp's decode throughput; TTFT is 1.88–2.33 times
longer. All compared 32-token outputs match exactly. The
[qualification report](mps_qualification.md#fresh-matched-dense-model-baseline)
retains first-request timing, engine settings and provenance. TTFT includes
Python callbacks for CT2 and localhost HTTP/SSE for llama.cpp; it is not isolated
prefill timing.

## Real Qwen3 MoE: historical baseline and decode improvement

Source revision `f85830ed241787c392660f3e064050ccacac9602`. Despite its name,
this checkpoint contains approximately 1.39 billion weights: 28 layers, width
1024, four experts, TopK 2, 16 query heads, eight KV heads and head depth 128.
The historical baseline uses identical prompt IDs and sampling, 32 outputs,
one first request and two warm repeats per shape. FP16 and INT4 use FP16 cache.

| Prompt tokens | CT2 FP16 TTFT, s | CT2 FP16 decode, tok/s | llama.cpp FP16 TTFT, s | llama.cpp FP16 decode, tok/s | CT2 INT4 TTFT, s | CT2 INT4 decode, tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.145 | 25.49 | 0.070 | 29.69 | 0.318 | 31.84 |
| 128 | 0.270 | 24.70 | 0.144 | 31.38 | 0.542 | 30.30 |
| 512 | 0.813 | 22.63 | 0.499 | 30.46 | 1.642 | 27.54 |
| 2048 | 4.224 | 19.41 | 2.307 | 27.05 | 7.007 | 22.78 |

All FP16 output IDs match the saved llama.cpp baseline. INT4 improves decode
throughput relative to this FP16 configuration but has slower prefill/TTFT;
its quality and format differ, so it is not a matching-quantization llama.cpp
comparison. These are historical measurements of the earlier 4.9.0 port, not
a new timing run on the draft branch.

A separate same-model A/B uses FP16 weights/cache, 16 outputs, one first
request and two warm repeats in fresh processes. Only the generic/vector decode
selection changes:

| Prompt tokens | Generic decode, tok/s | Vector decode, tok/s | Measured change |
|---:|---:|---:|---:|
| 512 | 21.99 | 22.48 | Same kernel; run variation |
| 2048 | 18.08 | 20.77 | +14.9% |
| 4096 | 14.18 | 16.84 | +18.8% |

All nine cold/warm sequences per variant match. At 4,096 tokens, TTFT stays
about 11.5 seconds: this is a decode gain, not a demonstrated prefill gain.
The 4,608-token allocated FP16 cache is approximately 504 MiB for this model.
The 16K-key/depth-128 attention microbenchmark measures 1.93 ms vector versus
3.41 ms generic over 200 samples; that ratio is not an end-to-end speedup.
See [original protocol and hashes](mps_decoder_inference.md#long-context-ab-measurement).

## Whisper and Marian self-attention

### Whisper beam-cache reordering

The December 12 check compares valid-prefix beam gathering with commit
`42c90f7d`, including the previously merged Whisper encoder optimization.
The model is `Systran/faster-whisper-small.en`, revision
`d1d751a5f8271d482d14ca55d9e2deeebbae577f`, with FP16 weights/cache,
`flash_attention=True`, two CPU threads and one worker on the M1 described above.
The JFK and Quilter test clips are padded to 30 seconds. Batch four alternates
the clips with small leading offsets and returns 26/22/26/22 tokens; batch one
returns 26 tokens. Prompts, sampling settings and maximum lengths are identical.

| Workload | Previous, s | Valid-prefix gather, s | Lower latency |
|---|---:|---:|---:|
| Beam 5 decoder, batch 1 | 0.6427 | 0.5064 | 21.2% |
| Beam 5 decoder, batch 4 | 1.8993 | 1.3396 | 29.5% |
| Beam 5 complete request, batch 1 | 1.0082 | 0.8545 | 15.2% |
| Beam 5 complete request, batch 4 | 3.3081 | 2.7991 | 15.4% |

Decoder figures pool six warm samples per build from sequential old/new/new/old
processes, each with two warmups. Complete requests have three warm samples per
build after two warmups. Batch-four decoder timings are noisier: the two old
process medians range from 1.826 to 2.257 seconds, versus 1.331 to 1.376 seconds
for the new path. Greedy controls vary by +1.9% and -0.9% at batches one and
four, respectively. These controls do not establish a greedy speedup.

All sequences and scores match across builds, including cold requests and
repeats. A separate seeded-noise check with exactly 64 generated tokens gives
1.4857 versus 1.1396 seconds for beam-five decoding, with identical IDs and
scores. This artificial input measures fixed work; quality checks use the
speech fixtures. No corpus WER result is claimed.

Validation passes 648 native CPU/Metal tests (28 skips), 375 CPU-only tests
(16 skips), and 194 focused Python tests with Transformers 5.24.0. The same
Python selection on 4.57.6 passes 149 tests and skips 45 T5Gemma2 cases. The
new download-free Whisper cases run in MPS CI. CUDA and Windows execution
remain CI checks.

A separate profiled process covers model loading, one encode and two decoder
requests. Cumulative requested allocation bytes fall from 7,022,116,888 to
2,319,253,528; command-buffer commits fall from 6,131 to 4,987. Both builds
record 13,949 compute dispatches, 57 synchronizations and zero CPU fallbacks.
These allocation counters measure cumulative requests, not peak unified memory.

The new gather copies only live KV positions, retains the 512-position growth
policy, uses 16-byte copies where aligned, and reuses one scratch buffer across
layers. The exact large-v3 cache-shape microbenchmark (beam 5, 20 heads, depth
64) measures 0.3048 versus 0.0196 ms at 64 live positions. At all 512 positions
it measures 0.3118 versus 0.2139 ms. These kernel figures do not predict the
whole-model speedup; large-v3 itself was not benchmarked on this M1.

The diagnosis and capacity experiment came from
[Eric Eaglstun's review](https://github.com/OpenNMT/CTranslate2/pull/2163#issuecomment-7402134871).
The code change credits him as a co-author. Measurements and library hashes are
in [the recorded results](../tools/benchmark/results/whisper-live-kv-m1.json).
Use [whisper_decode.py](../tools/benchmark/whisper_decode.py) to compare builds
in separate processes with saved identical features. `--mode decoder` encodes
once and measures generation from synchronized GPU encoder output;
`--mode full` measures complete requests. `--max-length 128` with EOT suppressed
generates 64 tokens under Whisper's generation limit. The native
`benchmark_mps kv-gather` command reproduces the cache-shape comparison.

Prepare the real-audio features from the repository root with the recorded
faster-whisper version:

```python
from pathlib import Path
import numpy as np
from faster_whisper.feature_extractor import FeatureExtractor

clips = [np.load(Path("tests/data/audio") / name)
         for name in ("jfk.npy", "mr_quilter.npy")]
extract = FeatureExtractor()
features = []
for i in range(4):
    audio = np.pad(clips[i % 2], (i * 127, 0))
    audio = np.pad(audio, (0, 480000 - len(audio)))
    features.append(extract(audio)[:, :3000])
np.save("whisper-features.npy", np.ascontiguousarray(features, dtype=np.float32))
```

For each build, run the following in a fresh process with `DYLD_LIBRARY_PATH`
pointing to that build's library directory and a matching Python extension:

```bash
python tools/benchmark/whisper_decode.py --model "$MODEL" --features whisper-features.npy \
  --prompt-ids 50257 50362 --threads 2 --flash-attention --batch-size 1 --beam-size 5 \
  --max-length 256 --mode decoder --warmups 2 --repeats 3 --output whisper-decoder.json
```

Use batch size four for the batched workload and `--mode full` for complete
requests. For the fixed-work noise check, omit `--features`, use batch one,
`--max-length 128 --suppress-tokens 50256 --warmups 3 --repeats 5`. The prompt
and EOT IDs above belong to this exact small.en checkpoint. Other Whisper
checkpoints need their own IDs.

### Earlier self-attention measurements

Earlier exploratory A/B runs used local checkpoints, one first request and
three warm repeats, four CPU threads and one worker. Whisper uses FP16,
Pashto audio, beam 5, temperature 0, no VAD and no previous-text conditioning.
Warm median transcription time is 6.8817 seconds with the new flash hook
disabled versus 6.5291 seconds for self-attention only, a 5.1% latency decrease.
All token hashes match. Enabling shared-KV cross-attention instead measured
8.4672 seconds, so that path remains opt-in. These early comparisons did not
change encoder prefill.

Marian uses FP16, at most 32 output tokens and these input/beam/batch settings:

| Input tokens | Beam | Batch | Hook disabled, s | Self-attention hook, s |
|---:|---:|---:|---:|---:|
| 32 | 1 | 1 | 0.1045 | 0.0966 |
| 32 | 1 | 4 | 0.2945 | 0.2806 |
| 128 | 1 | 1 | 0.1434 | 0.1329 |
| 128 | 1 | 4 | 0.2329 | 0.2111 |
| 32 | 4 | 1 | 0.2080 | 0.2013 |
| 32 | 4 | 4 | 0.4931 | 0.4714 |
| 128 | 4 | 1 | 0.2980 | 0.2937 |
| 128 | 4 | 4 | 0.7914 | 0.7787 |

Hypotheses match in all eight configurations. These small exploratory runs do
not establish general speedups or public WER/BLEU results. Later qualification
retains all 32 Marian requests and four Whisper token hashes; those later
concurrent runs are correctness evidence only.

## Quality and remaining work

The complete pinned WikiText-2 test stream has 299,077 scored targets, context
512 and stride 511. Qwen3-0.6B perplexity is **28.6077 with FP16 weights** versus
**37.2736 with group-64 INT4 weights**, both using FP16 cache: a **30.29% increase**.
Passing independently quantized-reference logits does not remove this quality
gap. See [corpus protocol](mps_qualification.md#weight-quantization-quality).

Real Qwen3 INT8/INT5/INT4 **cache** quality gates fail independently of weight
quantization. Those modes are not recommended. Gemma2 softcapped attention is
still materialized on the GPU; sliding-window caches do not evict old history.
The December 15 refresh passes real FP16 MoE first and warm requests at
32/128/512/2048 prompt tokens: all 12 sequences match the pre-refresh build.
Logit capture preserves the 128-token sequence and produces finite logits.
At its difference from an older snapshot, the current token agrees with an
independent CPU FP32 source reference. See the
[refresh qualification](mps_qualification.md#december-15-upstream-refresh)
for the scope and logit errors; these are regression checks, not new timings.
Whole-model BF16, broader checkpoints, matching llama.cpp Q4 comparisons,
isolated prefill/routing profiles and total peak unified memory remain to be
qualified. Unsupported attention configurations retain guarded generic paths
or explicit errors as documented in [decoder inference](mps_decoder_inference.md).

## Reproduction and evidence

[Benchmark tools](../tools/benchmark/llm/README.md) describe source export,
conversion, independent references, exact-token replay and perplexity.
[Recorded inputs](../tools/benchmark/llm/results/README.md) include the public
Qwen prompt token IDs and compact measurement summaries. Historical results
must retain their own output lengths, repetitions, quantization and source
hashes; do not combine them into one claimed final-build benchmark.
