# ROCm routed-expert microbenchmark

Run from the CTranslate2 checkout at 5889d4f8 with a ROCm build in build/amd. The build script extracts routing, SwiGLU and combine kernels by line number from this revision. It targets the Radeon 8060S (gfx1151) and the local Clang 21 installation.

```sh
d=/path/to/benchmark
bash "$d/build.sh"
CT2_CUDA_TRUE_FP16_GEMM=0 "$d/bench" 9 > raw.log 2> runtime.log
grep -E '^(experts,|[0-9]+,)' raw.log > results.csv
```

Each row reports the median of nine synchronized wall-clock samples after two warmups per path. The test rotates measurement order, reuses the weights and generates synthetic inputs and uniform random distinct expert IDs with equal top-k weights. Dimensions are aligned to 64. Inputs and weights use FP16. The primary run uses FP32 accumulation. The script assumes one chunk and measures one layer.

- wmma_ms includes GPU histogram, offsets, grouping, two AMD WMMA projections with fused SwiGLU, and weighted combination. The HIP adaptation uses four computing waves, a 16 by 64 output tile and 256 threads. It mirrors the CUDA tiling but uses AMD instructions and lane layouts.
- ct2_ms includes GPU grouping, token index conversion, CT2 Gather, reading offsets on the host, CT2 Expert calls for nonempty groups, and GPU combination. This bypasses the unsupported ROCm model constructor.
- The two projection columns exclude grouping and combination. CT2 starts with packed input and known offsets. WMMA indexes rows directly.
- route_sync_ms measures grouping, index conversion, Gather, offset transfer and synchronization together. Independent medians are not additive.
- maxabs and relL2 compare combined outputs. They measure disagreement between implementations, not error against a high precision reference.

The router, top-k selection, shared expert, attention, decode and model loading are excluded. No NVIDIA kernel was timed. ROCm emitted signal timestamp warnings, so timings use the host steady clock and explicit stream synchronization. Runtime logging overhead can affect short operations.

## Saved runs

- shared32.csv uses CT2_CUDA_TRUE_FP16_GEMM=0, matching the WMMA kernel's FP32 accumulation.
- shared16.csv uses CT2_CUDA_TRUE_FP16_GEMM=1, the local CT2 default. The WMMA path still accumulates in FP32.

Each file has its own measured baseline. Compare columns within the same file. Differences of a few percent can fall within run-to-run variation.
