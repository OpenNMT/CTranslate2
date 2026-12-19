# Tiled bidirectional attention on Metal

This operator implements `softmax(scale * Q * K^T) * V` with tiled matrix
multiplication and an FP32 online softmax. It does not allocate the full
query-by-key attention matrix. The implementation is independent of any model.

## Calling the operator

`ops::FusedAttention(/*allow_tiled=*/true)` allows the operator to select the tiled
path. It does not force a kernel that benchmarks slower. Inputs must be
contiguous MPS tensors with the following shapes:

| Tensor | Shape | Type |
| --- | --- | --- |
| Queries | batch, heads, queries, depth | FP16 |
| Keys and values | batch, heads, keys, depth | Same as queries |
| Optional prefix lengths | batch, heads, queries | INT32 |
| Output | Same as queries | Same type and device as queries |

Prefix lengths are counts of visible keys, clamped to `[0, keys]`. Each query
can have a different prefix. Omitting lengths gives full bidirectional attention;
expanded causal prefixes also work. A fully masked query produces zero. Scores,
softmax statistics and output accumulators are FP32 even with FP16 inputs.

The operator selects tiled attention only for the qualified FP16 region:
16–32 queries, 16–32 keys, depth 32 or 64, and 4–12 batch-times-head matrices.
All other shapes and FP32 inputs return `false` so the shared helper retains
generic attention. This excludes Whisper's 1500-token encoder, longer contexts,
depth-128 attention, and tiny cases where generic dispatch was faster.

The underlying FP32/FP16 kernel requires an Apple GPU family 7 or newer device exposing a
32-lane, 128-thread simdgroup matrix pipeline. Query length must be 2–4096,
key length 1–4096, and head depth 1–128. Head and sequence tails are supported.
The scale must be finite. Exact query/output aliasing is supported; partial
overlap or output overlap with keys, values or lengths is rejected before
resizing output. Prefix lengths must have the exact BHT shape and a non-null,
element-aligned buffer. A flat tensor with the same number of elements is rejected.

The operator returns `false` for unsupported configurations. Callers must then
use their generic attention implementation. The shared `dot_product_attention`
helper accepts a final `allow_tiled_attention` argument and handles that
fallback, including attention-score requests, relative positions, bias,
softcapping and windows. The option defaults to `false`. Existing model dispatch
and the previous `CT2_MPS_USE_FUSED_ATTENTION` path retain their defaults.

`CT2_MPS_DISABLE_TILED_ATTENTION=1`, set before the first call, disables tiled
dispatch for fallback qualification. BF16, unsupported hardware and unmatched
query/KV head counts use generic attention. CPU retains its existing fallback
behavior. Subsequent opt-in CUDA support and its qualification status are
documented in [CUDA bidirectional attention](cuda_bidirectional_attention.md).

## Validation and measurement

Build with `BUILD_TESTS=ON` and `WITH_MPS=ON`, then run:

```sh
build/tests/ctranslate2_test tests/data \
  --gtest_filter='MPSTiledAttentionTest.*:*TiledAttentionDispatchTest.*'
CT2_MPS_DISABLE_TILED_ATTENTION=1 build/tests/ctranslate2_test tests/data \
  --gtest_filter='*TiledAttentionDispatchTest.*'
CT2_MPS_BENCH_SAMPLES=20 build/tests/benchmark_mps bidirectional-attention
CT2_MPS_BENCH_SAMPLES=200 build/tests/benchmark_mps bidirectional-attention-short
```

The tests compare against a double-precision scalar reference using the actual
rounded inputs. They cover full and per-row prefix attention, empty rows and
tiles, multiple batches and heads, odd dimensions, large scores, long contexts,
query/output aliasing, invalid metadata and generic fallback conditions.
One identity-value case exposes the softmax probabilities themselves for the
reference comparison. Attention-score requests must populate their result even
when the tiled option is set; softcap, causal-window, bidirectional-window and
interleaved-query fallback paths are checked individually.
Specialized execution tests explicitly skip on unsupported GPUs. Large-context
and FP32 numerical tests call the underlying kernel directly, independently of
the operator's performance gate. Operator tests cover short-shape selection,
rejected views before output reallocation, malformed masks, and Whisper fallback.

The benchmark compares raw tiled execution and the operator's selected path
with MPS `MatMul + SoftMax + MatMul` on
identical inputs. It checks numerical parity first and performs five warm-up
calls before each measurement. Three rounds rotate path order. Queued mode
synchronizes after a batch of calls; synchronized mode waits after every call.
Reported milliseconds include host dispatch and GPU completion. All outputs
and the generic score tensor coexist during measurement, so these runs do not
measure peak-memory savings. `selected_path` identifies the operator's decision;
`selected_ms` and `selected_speedup` include generic fallback dispatch overhead.
`tiled_ms` measures the raw kernel even when the operator rejects that shape.
Operator timings are not model-level speedups.

The [dispatch and Whisper report](../benchmarks/metal_bidirectional_attention/m1-20261219-dispatch/README.md)
contains current selected-path timings, the expanded short-shape sweep and real
Whisper encoder/decoder measurements against upstream. Whisper uses generic
attention even when the encoder explicitly opts in; no Whisper speedup is claimed.

### Historical raw-kernel measurements

Measured on 2026-12-18 using an Apple M1 MacBook Air, 7 GPU cores, 8 GB unified
memory, macOS 27.0.1, and a Release arm64 build with Accelerate and Ruy. The base
is upstream `83bc9231`. No build or test ran concurrently with the benchmark.
The table contains unmasked attention and medians of three alternating-order
rounds of 20 calls per path, after the warm-ups described above.

| Type | Batch × heads | Queries × keys | Depth | Generic queued ms | Tiled queued ms | Queued speedup | Synchronized speedup |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FP16 | 1 × 4 | 32 × 32 | 64 | 0.1903 | 0.0754 | 2.52× | 1.49× |
| FP16 | 1 × 4 | 128 × 128 | 64 | 0.1484 | 0.1498 | 0.99× | 1.18× |
| FP16 | 1 × 4 | 512 × 512 | 64 | 0.6145 | 0.7160 | 0.86× | 1.05× |
| FP16 | 2 × 4 | 512 × 512 | 64 | 1.1818 | 1.3727 | 0.86× | 0.93× |
| FP16 | 1 × 12 | 1500 × 1500 | 64 | 9.7327 | 15.2418 | 0.64× | 0.66× |
| FP16 | 1 × 4 | 2048 × 2048 | 64 | 5.3422 | 9.8742 | 0.54× | 0.56× |
| FP16 | 1 × 16 | 1024 × 1024 | 128 | 8.7800 | 23.2612 | 0.38× | 0.39× |
| FP16 | 1 × 4 | 33 × 512 | 65 | 0.3982 | 0.5178 | 0.77× | 0.93× |
| FP32 | 1 × 4 | 32 × 32 | 64 | 0.0441 | 0.0299 | 1.47× | 1.17× |
| FP32 | 1 × 4 | 128 × 128 | 64 | 0.1920 | 0.2242 | 0.86× | 1.00× |
| FP32 | 1 × 4 | 512 × 512 | 64 | 0.5270 | 0.6621 | 0.80× | 0.94× |
| FP32 | 2 × 4 | 512 × 512 | 64 | 1.0983 | 1.2921 | 0.85× | 1.00× |
| FP32 | 1 × 12 | 1500 × 1500 | 64 | 10.7538 | 14.2170 | 0.76× | 0.77× |
| FP32 | 1 × 4 | 2048 × 2048 | 64 | 6.5475 | 9.3440 | 0.70× | 0.70× |
| FP32 | 1 × 16 | 1024 × 1024 | 128 | 8.5935 | 21.2234 | 0.40× | 0.42× |
| FP32 | 1 × 4 | 33 × 512 | 65 | 0.1638 | 0.3782 | 0.43× | 0.68× |

Speedup is generic time divided by tiled time; values below one mean the raw
kernel is slower. These are the experiments that motivated the operator's
performance gate; rejected shapes no longer select this slower kernel.
Short queued rounds last only a few milliseconds and show substantial timing
variation; synchronized measurements are steadier. Prefix masking helps some
shapes: the queued 2 × 4-head, 512-token case measures 1.23× for FP16 and 1.19×
for FP32, while most longer cases still lose. The command emits every masked
and unmasked round so results can be checked on another device.
The 128-depth kernels particularly need further work. Other Apple GPU generations
and peak memory remain to be qualified. Model defaults remain unchanged.

Both unmasked and prefix-masked benchmark outputs passed parity checks. Across
all benchmark shapes, maximum absolute differences from generic attention were
`1.220703e-4` for FP16 and `2.607703e-8` for FP32. These are operator output
differences, separate from the scalar-reference tolerances in the regression
tests. See [CUDA bidirectional attention](cuda_bidirectional_attention.md) for
the subsequent CUDA implementation gated behind `WITH_FLASH_ATTN`.

After the dispatch and safety fixes, the local native CPU/Metal suite passed
678 tests with 33 skips. Storage/translation Python regressions passed 73 with
5 skips. The shared-helper tests also passed with tiled attention explicitly
disabled, including the qualified short shape. Additional Apple GPUs remain
untested; CUDA results are reported separately in the linked CUDA guide.
