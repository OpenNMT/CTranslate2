# Opt-in tiled bidirectional attention on CUDA

`ops::FusedAttention(/*allow_tiled=*/true)` implements
`softmax(scale * Q * K^T) * V` for standard BHTD CUDA tensors using the bundled
FlashAttention forward kernel. It is independent of any model. The final
`allow_tiled_attention` argument of `layers::dot_product_attention` enables this
path and retains generic fallback. Its default remains `false`; no model's
dispatch default is changed. The Metal implementation is preserved.

## Build and input contract

Build with `WITH_CUDA=ON` and `WITH_FLASH_ATTN=ON`, using the project's normal
CUDA build configuration. The new CUDA translation unit is included only with
that option. With `WITH_FLASH_ATTN=OFF`, the CUDA operator returns `false` and
the shared helper uses generic attention.

For example, with a CUDA toolkit and the repository's recursive submodules
available (replace `86` for another target GPU):

```sh
cmake -S . -B build-on -DWITH_CUDA=ON -DWITH_FLASH_ATTN=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DWITH_MKL=OFF -DWITH_RUY=ON \
  -DOPENMP_RUNTIME=COMP -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-on --parallel 4
cmake -S . -B build-off -DWITH_CUDA=ON -DWITH_FLASH_ATTN=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DWITH_MKL=OFF -DWITH_RUY=ON \
  -DOPENMP_RUNTIME=COMP -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-off --parallel 4
```

| Input | Shape | CUDA fused support |
| --- | --- | --- |
| Q | batch, heads, queries, depth | FP16 or BF16 |
| K and V | batch, heads, keys, depth | Same dtype/device as Q |
| Optional prefix lengths | batch, heads, queries | Contiguous INT32 on the same device |
| Output | Same as Q | Same dtype/device as Q |

The device and the loaded kernel must both support SM80 or newer. Checking
the kernel's PTX target also prevents an empty SM75 kernel body, JIT-compiled
on a newer GPU, from being selected. Availability is cached per thread, device,
dtype, head-depth specialization and mask variant.

Queries and keys must be nonempty. Depths 1–128 are supported. Sequence tails
and unequal query/key lengths are allowed. Batch times heads is limited to
65535. Because some offsets in the bundled kernel still use `int`, the product
`batch * heads * round_up(queries, 64) * round_up(keys, 64)` must fit in a signed
32-bit integer. No matrix of that size is allocated by the fused path.

Each query independently reads its own prefix count from the device. Counts
are clamped to `[0, keys]`; missing lengths mean full bidirectional attention.
A fully masked row produces zero, including when its first several key tiles
are entirely masked. Generic CUDA SoftMax now clamps counts too, so fallback
does not index outside a row for negative or oversized lengths. There is no
CPU length readback or explicit stream/device synchronization in the operator.

The fused path requires a positive finite scale whose base-2 scale is finite.
Zero/negative scales, FP32, interleaved queries, mismatched heads, invalid
metadata and unsupported hardware/images return `false` before changing the
output. Existing generic behavior handles supported fallback inputs.
Attention-score requests, relative-position representations, bias, ALiBi,
softcapping and windows continue through the existing shared-helper fallbacks.

Q/K/V use their actual FP16/BF16 values. Dot products, online-softmax maxima
and sums, and output accumulators are FP32. As in the bundled FlashAttention
implementation, probabilities are converted to the input dtype for the
tensor-core value product. Inputs must be finite with representable FP32
scores; this is not an arbitrary-precision softmax.

Exact Q/output aliasing is supported through a temporary result and an ordered
device copy. Partial overlap with Q, and output overlap with K, V or lengths,
are rejected. Validation checks the prospective output extent before resizing.
Inputs aligned to their element size but not the kernel's 16-byte load
alignment, and head depths not divisible by eight, use a device packing kernel
and a padded temporary output. These copies and allocations are included in
operator timing; they can outweigh fusion on small or odd shapes.

## Regression tests

```sh
build-on/tests/ctranslate2_test tests/data \
  --gtest_filter='CUDATiledAttentionTest.*:CUDAAttentionFallbackTest.*:CUDA/TiledAttentionDispatchTest.*'
build-off/tests/ctranslate2_test tests/data \
  --gtest_filter='CUDAAttentionFallbackTest.*:CUDA/TiledAttentionDispatchTest.*'
```

`build-on` and `build-off` are otherwise identical builds with
`WITH_FLASH_ATTN=ON` and `OFF`, respectively. Device execution tests skip when
no GPU is visible. Fused execution tests also require SM80+ hardware and an
SM80+ compiled image; an unexpected rejection on a supported build fails them.

The CUDA tests compare against a double-precision, max-subtracted scalar
reference using the exact rounded inputs. Coverage includes FP16/BF16, varying
prefixes for every query, negative/oversized counts, empty rows and head groups,
multiple batches/heads, depths 1/7/32/64/65/127/128, query/key tails, unequal
lengths, large scores, identity values exposing probabilities, 8193-key and
4097-query contexts, aliases, unaligned views, malformed metadata, option-off
fallback and work on a non-default backend stream. Existing shared-helper
tests are also instantiated for CUDA and cover scores, softcap, causal windows,
bidirectional windows and interleaved-query fallback.

For an intentionally SM75-only PTX build, qualify rejection and generic
fallback separately:

```sh
CT2_TEST_CUDA_UNSUPPORTED_ATTENTION_IMAGE=1 \
  build-sm75/tests/ctranslate2_test tests/data \
  --gtest_filter='CUDAAttentionFallbackTest.*'
```

This variable affects tests only. It tells the fallback test to require a
`false` result from the operator; it does not change production dispatch.

## Benchmark

```sh
build-on/tests/benchmark_cuda_attention 50 3 | tee cuda-attention-results.txt
```

Run on an otherwise idle GPU. The program compares the fused operator against
CUDA `MatMul + SoftMax + MatMul` using identical Q/K/V and prefix tensors. It
tests FP16 and BF16 with FP32 GEMM accumulation and TF32 disabled. Values have a
nonzero mean so an unwritten/zero output cannot pass long-context parity simply
through cancellation. Both paths are checked for finite outputs and maximum
absolute error. Four query positions per head are additionally checked against
the FP64 reference before timing. Errors are reported against both references.
The benchmark's maximum-absolute-error gates are `3e-3` for FP16 and `2e-2`
for BF16; these thresholds are not measured errors.

| Batch × heads | Queries × keys | Depth |
| --- | --- | --- |
| 1 × 4 | 2 × 2, 32 × 32, 128 × 128, 512 × 512 | 64 |
| 2 × 4 | 512 × 512 | 64 |
| 1 × 12 (Whisper) | 1500 × 1500 | 64 |
| 1 × 16 | 1024 × 1024 | 128 |
| 1 × 4 | 33 × 512 | 65 |

Every shape runs with full attention and prefixes that vary across queries,
heads and batches, including empty rows. Five warm-ups precede each timed path.
Each round alternates which path runs first. Queued mode waits after a batch;
synchronized mode waits after every call. Wall-clock and CUDA-event means per
call are both reported. Events are recorded on the **same backend stream**
used by attention and cuBLAS, on a dedicated worker thread whose stream is not
the main/default stream. Synchronization waits on that stream's stop event.
Synchronized wall latency includes event-recording/wait overhead.

Report medians across rounds, retain the raw output and show ratios below one
as regressions. Timings include host dispatch and workspace allocation through
the configured allocator. Both paths' output buffers and the generic score
matrix coexist, so the benchmark does not measure peak-memory savings or
full-model speedups. The header prints the GPU, compiled toolkit, loaded CUDA
runtime/driver API, cuBLAS, host compiler, stream, options and sample counts.
An unavailable fused configuration fails qualification instead of reporting a
speedup for generic fallback.

## Validation status, 2026-12-19

The branch starts from Metal commit `d0aca543` and includes fetched upstream
master `83bc9231`; upstream was already an ancestor of that Metal commit.
CUDA work is in subsequent, separate commits.

Local Linux x86-64 Release builds used NVCC 12.4.131, GCC 12.4.0,
`CMAKE_CUDA_ARCHITECTURES=86-real`, CUDA runtime package 12.8.90 and cuBLAS
package 12.8.4.1. Both CUDA option-on and option-off configurations, their test
executables and the benchmark compile. With `CUDA_VISIBLE_DEVICES=-1`, each
native suite passed **403 tests with 279 skips**. A CPU-only build passed
**403 with 16 skips**. CUDA execution cases were skipped in these runs.
SM75-only PTX compilation of the new translation unit also passed; all eight
attention variants contain empty bodies for that target and production
dispatch checks `ptxVersion >= 80` before selecting them.

The available GPU is an NVIDIA GeForce RTX 3090, 24 GB, driver 595.112.07. It
was occupied by other work, so **CUDA numerical tests, runtime validation of
the SM75-PTX rejection, and all queued/synchronized benchmarks are pending**.
There are no measured CUDA numerical errors, wins or regressions to report
for this revision. The benchmark and test commands above are ready for an idle
GPU window. Metal hardware was unavailable; its kernel/dispatch sources and
model defaults have no changes relative to the Metal base.

Remaining qualification includes GPU memory checking, additional NVIDIA
architectures and CUDA versions, multi-GPU use, tuning the 64×64 tile sizes,
small/odd-shape copy overhead, full-model behavior and peak memory. Prefixes
mask scores in every key tile; they currently do not prune fully masked tiles.
HIP is not supported by this CUDA specialization.

AI assistance disclosure: Codex assisted with the CUDA implementation,
regression tests, benchmark, build/CPU validation and documentation. GPU
qualification has not been performed for this revision.
