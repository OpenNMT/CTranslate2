# Environment variables

Some environment variables can be configured to customize the execution. When using Python, these variables should be set before importing the `ctranslate2` module, e.g.:

```python
import os
os.environ["CT2_VERBOSE"] = "1"

import ctranslate2
```

```{note}
Boolean environment variables can be enabled with `"1"` or `"true"`.
```

## `CT2_CPU_ALLOCATOR_CACHE_MB`

Set the maximum amount of freed CPU buffer memory to retain for reuse, in MiB.
The default is `512` MiB. Set it to `0` to disable caching; we recommend a value
up to `1024`. This setting applies only to CPU allocations.

glibc can retain temporary host memory after GPU model loading even when this
cache is disabled. See {ref}`memory:host memory after gpu model loading on linux`.

## `CT2_CUDA_ALLOCATOR`

Allocating memory on the GPU with `cudaMalloc` is costly and is best avoided in high-performance code. For this reason CTranslate2 integrates caching allocators which enable a fast reuse of previously allocated buffers. The following allocators are integrated:

* `cuda_malloc_async` (default for NVIDIA CUDA >= 11.2)<br/>Uses the [asynchronous allocator with memory pools](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) introduced in CUDA 11.2.
* `cub_caching` (default for CUDA < 11.2 and HIP/ROCm)<br/>Uses the caching allocator from the [CUB project](https://github.com/NVIDIA/cub).

## `CT2_CUDA_ALLOW_BF16`

Allow using BF16 computation on GPU even if the device does not have efficient BF16 support.

## `CT2_CUDA_ALLOW_FP16`

Allow using FP16 computation on GPU even if the device does not have efficient FP16 support.

## `CT2_CUDA_TRUE_FP16_GEMM`

Allow using true FP16 computation in GEMM operations. When disabled, the computation or accumulation may use FP32 instead.

This flag is enabled by default, but some models may automatically disable it when they are known to work better with the increased precision.

## `CT2_CUDA_CACHING_ALLOCATOR_CONFIG`

The `cub_caching` allocator can be configured to tradeoff memory usage and speed. By default, CTranslate2 uses the following values which have been selected experimentally:

* `bin_growth = 4`
* `min_bin = 3`
* `max_bin = 12`
* `max_cached_bytes = 209715200` (200MB)

You can override these parameters with comma-separated values in the same order as the list above:

```bash
export CT2_CUDA_CACHING_ALLOCATOR_CONFIG=8,3,7,6291455
```

See the description of each parameter in the [allocator implementation](https://github.com/NVIDIA/cub/blob/main/cub/util_allocator.cuh).

## `CT2_USE_FUSED_TIMESTAMP_RULES`

Control the use of optimized Whisper timestamp rules on every backend. Enabled
by default when unset. Only `1`, `true` and `TRUE` enable the optimized path.
Any other value, including `0`, `false` or `yes`, selects the common
implementation based on token masking and log-softmax, for troubleshooting or
numerical comparisons.
This setting is read once per timestamp-enabled generation request.

```{attention}
**Apple Metal (experimental).** The `CT2_MPS_*` variables below configure the experimental Apple Metal (MPS) backend. It is included in Apple Silicon Python wheels and can be enabled in source builds with `-DWITH_MPS=ON`. It remains an explicit runtime opt-in with `device="mps"`; `device="auto"` continues to select CPU. The variables and their defaults may change.
```

## `CT2_MPS_MAX_COMPUTE_OPS`

Set the maximum number of compute operations encoded before the current MPS
command buffer is committed without waiting. The default is `16`.

## `CT2_MPS_MAX_BLIT_OPS`

Set the maximum number of copy/blit operations encoded before the current MPS
command buffer is committed without waiting. The default is `64`.

## `CT2_MPS_MAX_INFLIGHT_COMMAND_BUFFERS`

Set the maximum number of unfinished MPS command buffers. The default is `8`,
which keeps useful CPU/GPU overlap while bounding Metal temporary resources on
unified-memory systems. Increasing this value can help large-memory devices,
but should be validated with cold, end-to-end inference rather than GEMM-only
benchmarks.

## `CT2_MPS_DISABLE_TILED_ATTENTION`

Set to `1` to disable the opt-in tiled bidirectional attention kernels and use
generic attention instead. The default is `0` (tiled attention is not disabled,
but still requires an explicit opt-in and supported hardware, dtype and shape).
Use this switch to compare attention performance or investigate numerical or
driver issues. It does not enable tiled attention for any model.

## `CT2_MPS_PROFILE`

Print aggregated MPS execution counters at process exit, including command
buffers, dispatches, synchronization points, GEMM paths, TopK calls, copies,
allocations, and buffer lookups. Profiling is disabled by default.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_MPS_LOG_GEMM`

Log each MPS GEMM shape, transpose and stride configuration, and selected
execution path. This option is intended for debugging and benchmarking.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_MPS_LOG_SYNC`

Log each MPS synchronization together with its reason and host-visible byte
count.

This is an unstable debugging interface and its output may change without
notice.

## `CT2_FORCE_CPU_ISA`

Force CTranslate2 to select a specific instruction set architecture (ISA). Possible values are:

* `GENERIC`
* `AVX`
* `AVX2`
* `AVX512`

```{attention}
This does not impact backend libraries (such as Intel MKL) which usually have their own environment variables to configure ISA dispatching.
```

## `CT2_DRAMA3_CPU_MMAP`

Set to `1` to memory-map Drama3's byte-encoded expert weights from a local
checkpoint on Linux or macOS with `device="cpu"`. Default: `0`.
Requires `compute_type="default"` or `"float32"`. FP8 projections decode on demand;
standard quantized weights may allocate converted copies.

Mapped pages are reclaimable, but other weights and inference state still use
RAM. This does not set a memory limit. Performance depends on disk speed and
filesystem cache. Keep the checkpoint unchanged while loaded.

## `CT2_DRAMA3_GPU_EXPERT_CACHE_GB`

Limit Drama3's GPU expert weights and quantization scales in decimal GB
(e.g. `CT2_DRAMA3_GPU_EXPERT_CACHE_GB=8`). Unset, empty, or `0` means unlimited;
invalid values raise an error. Requires Linux, a local checkpoint, and
`device="cuda"` (CUDA or ROCm).

The budget is split equally across backbone layers, each with LRU eviction.
Each layer must fit its selected routed experts and shared expert; smaller
budgets raise an error. Cache size depends on compute type. Byte-encoded CPU experts are
memory-mapped; floating-point CPU weights remain resident.

This limits the expert cache, not total VRAM or RAM. Other weights, inference
state, temporary allocations, and allocator overhead require additional memory.

## `CT2_OMNIVOICE_CUDA_GRAPH`

Control CUDA graph replay for OmniVoice on NVIDIA GPUs. Enabled by default, and
only used with the `cuda_malloc_async` allocator. Set to `0` to disable it.

## `CT2_OMNIVOICE_FUSED_ATTENTION`

Control fused attention for OmniVoice on NVIDIA GPUs. Enabled by default in
builds with FlashAttention, for supported hardware and compute types. Set to `0`
to use generic attention.

## `CT2_PACKED_GEMM`

Enable or disable the packed GEMM API for Intel MKL. Packed GEMM is enabled by default when using the MKL backend and improves decoding performance by pre-packing weight matrices at model load time. Set to `0` to disable it. See [Intel's article](https://software.intel.com/content/www/us/en/develop/articles/introducing-the-new-packed-apis-for-gemm.html) to learn more about packed GEMM.

## `CT2_USE_MKL`

Force CTranslate2 to use (or not) Intel MKL. By default, the runtime automatically decides whether to use Intel MKL or not based on the CPU vendor.

## `CT2_VERBOSE`

Configure the default logs verbosity:

* -3 = off
* -2 = critical
* -1 = error
* 0 = warning (default)
* 1 = info
* 2 = debug
* 3 = trace

```{tip}
The log level can also be controlled by API. See for example the Python function [`ctranslate2.set_log_level`](python/ctranslate2.set_log_level.rst).
```
