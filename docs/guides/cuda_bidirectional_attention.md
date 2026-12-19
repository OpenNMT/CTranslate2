# Opt-in tiled bidirectional attention on CUDA

`ops::FusedAttention(/*allow_tiled=*/true)` implements
`softmax(scale * Q * K^T) * V` for standard BHTD CUDA tensors using the bundled
FlashAttention forward kernel and a direct kernel for small D65 queries.
It is independent of any model. The final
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

Queries and keys must be nonempty. Depths 1–128 are supported, using 64-, 96- or
128-wide FlashAttention specializations or the direct D65 kernel. Sequence
tails and unequal query/key lengths are allowed. Batch times heads is limited to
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

Q/K/V use their actual FP16/BF16 values. Dot products, softmax maxima and sums,
and output accumulators are FP32. The bundled FlashAttention implementation
converts probabilities to the input dtype for its tensor-core value product.
The direct D65 kernel retains FP32 probabilities. Inputs and their FP32
intermediates must remain finite; this is not an arbitrary-precision softmax.

Exact Q/output aliasing is supported. The FlashAttention path uses a temporary
result and an ordered device copy. The direct D65 kernel caches its two query
rows before writing output, so it can update Q directly. Partial overlap with
Q, and output overlap with K, V or lengths,
are rejected. Validation checks the prospective output extent before resizing.
On the FlashAttention path, inputs aligned to their element size but not the
kernel's 16-byte load alignment, and head depths not divisible by eight, use a
device packing kernel and a padded temporary output. These copies and
allocations are included in operator timing.

For depth 65, at most 64 queries and at most 1024 keys, the direct kernel reads
the original strides, including unaligned views. A block shares K/V loads
between two queries while reading and clamping each query's own prefix. Its
max-subtracted softmax uses about 44 KiB of shared memory per block. It
normalizes FP32 weights before accumulating V, avoiding unnormalized-sum
overflow for large finite BF16 values. It needs no input packing, global
workspace, output copy, CPU readback or host synchronization. Other shapes
continue through the FlashAttention specialization or generic fallback.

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
multiple batches/heads, exact zero outputs for empty rows, large finite BF16
values in the direct D65 path, its query/key dispatch boundaries, depths
1/7/32/64/65/95/96/97/127/128, query/key tails, unequal lengths, large scores,
identity values exposing probabilities, 8193-key and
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
the FP64 reference before timing. Errors against generic attention and the
sampled FP64 reference are reported; both paths are checked against the sampled
reference.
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

GPU qualification used an NVIDIA GeForce RTX 3090 (24 GB, SM86), driver
595.112.07, on Linux x86-64. Release builds used NVCC 12.4.131, GCC 12.4.0,
`CMAKE_CUDA_ARCHITECTURES=86-real`, loaded CUDA runtime 12.4.127 (API 12040),
and cuBLAS package 12.8.4.1 (API 120804). The driver API reported 13020.
Both CUDA option-on and option-off configurations, their test executables and
the benchmark build successfully.

| Configuration | Passed | Skipped |
| --- | --- | --- |
| CUDA, FlashAttention ON | 676 | 9 |
| CUDA, FlashAttention OFF | 668 | 17 |
| CPU only | 403 | 16 |

All eleven targeted CUDA attention tests passed with FlashAttention enabled.
Compute Sanitizer 2024.1.1.0 (CUDA package 12.4.127) reported zero errors for
memcheck, initcheck and synccheck, and zero errors or warnings for racecheck. An
additional memcheck run with `--track-stream-ordered-races all` also passed.

SM75-only PTX compilation of the new translation unit passed; all 16 attention
variants contain empty bodies for that target. To qualify runtime rejection,
that object was relinked with the normal SM86 generic kernels. On the RTX 3090,
both fallback tests passed, including FP16/BF16 depths 64, 65 and 128 with
33 and 65 queries, covering both the direct and FlashAttention kernels. The
operator rejected the JIT-loaded unsupported image and the shared helper
retained generic attention. This checks image rejection on SM86; it does not
qualify execution on a physical SM75 GPU.

## Measured performance

The [complete RTX 3090 report](../benchmarks/cuda_bidirectional_attention/rtx3090-20261219-d65-fix/README.md)
contains all shapes and masks, numerical errors, CUDA-event timings and
metadata, with links to both raw runs and test/sanitizer evidence on the fork. The measured source revision is
`af1beccf`. Each run used 500 calls per round and seven rounds per path/mode.
Speedups below are medians of paired generic/fused wall-time ratios from the
primary run; a second complete run confirmed the trends. Clocks were unlocked,
desktop graphics processes remained, and no power or clock settings changed.

| Type | Batch/heads/queries/keys/depth | Prefixes | Queued speedup | Synchronized speedup |
| --- | --- | --- | --- | --- |
| FP16 | 1/4/32/32/64 | Full | 1.58× | 1.31× |
| BF16 | 1/4/32/32/64 | Full | 1.60× | 1.31× |
| FP16 | 1/12/1500/1500/64, Whisper | Full | 7.12× | 6.90× |
| BF16 | 1/12/1500/1500/64, Whisper | Full | 7.31× | 7.00× |
| FP16 | 1/16/1024/1024/128 | Full | 2.04× | 2.02× |
| BF16 | 1/16/1024/1024/128 | Full | 2.10× | 2.07× |
| FP16 | 1/4/33/512/65 | Full | 1.38× | 1.32× |
| BF16 | 1/4/33/512/65 | Full | 1.62× | 1.48× |
| FP16 | 1/4/33/512/65 | Per query | 1.46× | 1.37× |
| BF16 | 1/4/33/512/65 | Per query | 1.72× | 1.55× |

The D65 regression is fixed for the reported Q33/K512 shape. FP16 queued
wall time fell from 28.21 µs in the initial qualification to 10.70 µs;
generic attention took 14.66 µs in the new run. BF16 fell from 27.82 µs to
10.72 µs, versus 17.35 µs generic. The second run confirmed wins in both
timing modes, with full attention and independently varying prefixes.
The implementation executes fused attention directly.

The [initial qualification](https://github.com/TBO22/CTranslate2/blob/04351456ec02c9a67410cb0e347ec174e0314e01/docs/benchmarks/cuda_bidirectional_attention/rtx3090-20261219/README.md)
is retained as the before-fix record. All benchmark cases were rerun; every
case had a median wall-time speedup above 1 in both new runs. These results
apply to the tested shapes, not every possible D65 configuration.

Across all benchmark shapes and both runs, maximum absolute differences from
generic attention were **2.44141e-4 (FP16)** and **1.95313e-3 (BF16)**.
Sampled maximum absolute errors against FP64 were **1.55956e-4 (FP16)** and
**1.04359e-3 (BF16)**. All outputs checked were finite. These are operator
measurements against CUDA MatMul + SoftMax + MatMul; they do not establish
PyTorch, whole-model or peak-memory speedups.

Remaining qualification includes additional NVIDIA architectures and CUDA
versions, multi-GPU use, small/odd-shape copy overhead, full-model behavior
and peak memory. On the FlashAttention path, prefixes mask scores in every
key tile without pruning fully masked tiles. The direct D65 path bounds its
work by the maximum of its two independent, clamped prefixes. HIP is not
supported by this CUDA specialization.
Metal hardware was unavailable during CUDA qualification. Its kernel and
dispatch sources have no changes relative to the Metal base; the combined
branch has since passed the native CPU/Metal and Python regressions on an M1.
See [Metal bidirectional attention](metal_bidirectional_attention.md) for those
results and the measured Metal performance limitations.

AI assistance disclosure: Codex assisted with the CUDA implementation,
regression tests, benchmark, GPU/CPU validation and documentation. The GPU
results above were measured on the stated RTX 3090; broader qualification
remains as listed.
