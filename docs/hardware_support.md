# Hardware support

```{attention}
The information below is only valid for the prebuilt binaries. If you compiled the project from the sources, the supported hardware will depend on the selected backend and compilation flags.
```

## CPU

* x86-64 processors supporting at least SSE 4.1
* AArch64/ARM64 processors

On x86-64, prebuilt binaries are configured to automatically select the best backend and instruction set architecture for the platform (AVX, AVX2, or AVX512). In particular, they are compiled with both [Intel MKL](https://software.intel.com/en-us/mkl) and [oneDNN](https://github.com/oneapi-src/oneDNN) so that Intel MKL is only used on Intel processors where it performs best, whereas oneDNN is used on other x86-64 processors such as AMD.

```{tip}
See the [environment variables](environment_variables.md) `CT2_USE_MKL` and `CT2_FORCE_CPU_ISA` to control this behavior.
```

## GPU

On CUDA, ROCm, and MPS, T5Gemma2 with `float16` weights uses `float32` for activations,
normalization, residuals, and the KV cache to prevent overflow. The reported
compute type is `float32`. Matrix weights stay in `float16`, while activations
and KV cache entries use four bytes each. This mode is incompatible with
FlashAttention.

### NVIDIA

* NVIDIA GPUs with a Compute Capability greater or equal to 3.5

The driver requirement depends on the CUDA version. See the [CUDA Compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/index.html) for more information.

```{note}
**NVIDIA Jetson (aarch64):** Jetson devices are supported when building from source with `-DWITH_CUDA=ON`. The prebuilt aarch64 wheels on PyPI are CPU-only. See {ref}`installation:nvidia jetson (aarch64 + cuda)` for build instructions.
```

### AMD (ROCm)

* AMD RDNA 2 and RDNA 3 GPUs (RX 6000 and RX 7000 series)

Prebuilt Python wheels for ROCm are available on the [releases page](https://github.com/OpenNMT/CTranslate2/releases/). To build from source on Windows, see the {doc}`building_rocm_windows` guide.

```{note}
The ROCm backend is exposed through the same `device="cuda"` API as NVIDIA GPUs. CTranslate2 uses a unified device abstraction for both backends.
```

### Apple Metal Performance Shaders

The experimental MPS backend supports Apple Silicon Macs running macOS 11 or
newer. It is included in the prebuilt Apple Silicon Python wheels and can also
be built from source with `-DWITH_MPS=ON`. Select `device="mps"` explicitly in
the C++ or Python API; `device="auto"` continues to select CPU.

The backend supports FP32, FP16, BF16, and experimental signed INT8
computation. FP16 is the recommended compute type and is selected by
`compute_type="auto"`. Requests for `int8` and `int8_float16` also resolve to
FP16 because native INT8 is slower on current Apple GPUs and can change
decoding decisions. Explicit `int8_float32` and `int8_bfloat16` requests retain
the experimental native INT8 path. See [Quantization](quantization.md) for the
exact type conversions and [Installation](installation.md) for a build example.

T5Gemma2 with FP16 computation keeps its residual stream, normalization,
activations and KV state in FP32. Native Metal projections read FP16 model
matrices directly and accumulate into FP32; a full FP32 matrix copy is not
allocated. This prevents overflow and accumulated rounding errors from its large
post-normalization scales, at the cost of larger activation and cache buffers.
Reconvert earlier T5Gemma2 models to preserve normalization offsets and the
original decoder embedding scale. Other devices retain their existing compute
paths.

The MPS backend cannot be enabled together with CUDA or HIP in the same build.
AWQ INT4, INT16 GEMM, distributed collectives, and packed/shifted-u8 INT8 GEMM
are not currently implemented on MPS. Native compact FlashAttention supports
decoder prefill and incremental decoding. Native `int4_float16` conversion packs
decoder linear weights with FP16 activations; it is a separate format from AWQ.
Qwen/Mixtral MoE, shared experts, and explicit window schedules are supported
within the limits in [MPS decoder inference](mps_decoder_inference.md).
