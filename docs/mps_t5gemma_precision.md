# T5Gemma2 mixed precision on MPS

T5Gemma2 can exceed FP16's finite range in the residual stream. MPS FP16
execution keeps model matrices in FP16 and activations, normalization, residuals
and KV state in FP32. Native Metal projections accumulate and return FP32
without expanding full weight matrices. Newly converted FP16 artifacts retain
FP32 normalization scales. The runtime policy applies only to MPS T5Gemma2
FP16 computation.

Activation and KV elements therefore use four bytes instead of two. The
measurements below compare this policy with valid FP32 MPS inference; the
previous FP16 activation path fails real-model generation with an invalid token
ID and is not used as a speed baseline. These measurements do not establish
that every activation or KV element requires FP32.

## Real-model qualification

Checkpoint: `jordimas/t5gemma-2-270m-270m`, revision
`dfb6d0d619d8e6d42f279a6197abb90dec0137c1`. Both stored precisions were freshly
converted with the upstream converter, including #2174. Qualification combines
the precision branch with the corrected masking in #2175 at `ae6f3ccf` in a
separate verification checkout. The converter correction for encoder embedding
scaling is outside this change and excluded from the tested artifacts.

Eight padded source sequences (110–348 tokens), greedy and beam-2 decoding,
and two repetitions give 32 complete generation sequences. All FP16 MPS
sequences match CPU FP32 exactly. Across four prefix positions per source and
the complete 262,144-token vocabulary, the maximum logit error is 0.006085 and
worst-row RMS error is 0.001339; all 32 argmax positions match. Repeated logits
are identical. This establishes CPU/MPS parity on the converted artifacts,
not resolution of existing converter/source-model differences.

## Latency

Apple M1 MacBook Air, seven GPU cores, 8 GB memory, macOS 27.0.1, Release
build with Accelerate and Ruy. One model worker and two CPU threads. Each
cell has two fresh processes, one first request and three warm requests per
process, with alternating precision order. Warm figures are medians of six
samples. All requests produce 32 tokens per input; model loading is excluded.
TTFT uses a streaming callback, and decode throughput counts the following 31
outputs. It is not an isolated encoder/prefill measurement.

| Source tokens | FP32 TTFT, s | FP16 weights TTFT, s | FP32 decode, tokens/s | FP16 weights decode, tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.0784 | 0.0564 | 22.05 | 41.22 |
| 128 | 0.1005 | 0.1140 | 20.88 | 35.98 |
| 512 | 0.2551 | 0.3953 | 17.01 | 23.50 |

The padded two-input batch (185/348 source tokens, beam 2) takes 4.2469
seconds with FP32 weights and 4.7198 seconds with FP16 weights.
Greedy decode improves, while 128/512-token TTFT and the padded beam-2 request
regress in these measurements. This is a correctness policy, not a general
prefill or beam-search speed improvement. All timed and memory-run token
sequences match across the two precisions and repetitions.

## Memory

Memory runs are separate from latency runs and include model loading plus
two generation requests. The table reports the macOS kernel-maintained
lifetime peak process physical footprint. This covers process-charged memory
and does not measure system-wide unified memory or uncharged driver resources.

| Source tokens / beam | FP32 weights, MiB | FP16 weights, MiB |
| --- | ---: | ---: |
| 32, beam 1 | 2163.5 | 1096.5 |
| 128, beam 1 | 2151.7 | 1091.9 |
| 512, beam 1 | 2142.6 | 1087.0 |
| 185/348, beam 2 | 2136.1 | 1085.3 |

Peak process footprint is lower than the FP32-weight reference because weights
remain FP16. It does not demonstrate lower memory use than conventional FP16
activations/KV. These lifetime peaks include loading and do not isolate
activation/KV memory. Separate 2 ms Metal
allocation samples and RSS are available in the raw records; they overlap
with process footprint and must not be added to it.

## Regression coverage

- Refreshed precision branch alone: 601 native CPU/Metal tests passed, 31 skipped.
- Seventeen focused converter/precision Python cases passed on each of Transformers 5.9.0 and 5.24.0.
- Precision plus current masking: 608 native tests passed, 31 skipped; 41 focused Python cases passed.
- Projection regressions cover double-precision references, bias, residuals, odd tails, and model-sized depths.

[Reproduction tools, prompt tokens, raw samples, output tokens and hashes](https://github.com/TBO22/CTranslate2/tree/c39b5ad7b0b27963f7a1530edb2ab29a419338e8)
are published separately to keep diagnostic data out of the implementation diff.
