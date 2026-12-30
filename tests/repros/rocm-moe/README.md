# ROCm routed-expert and router microbenchmarks

Run from the project root with a ROCm build in `build/amd`, Clang 21 and a Radeon 8060S (gfx1151). The baseline requires commit `5889d4f8` in local Git history. The script extracts its routing kernels by line number. It compiles the current CUDA expert operator in an isolated HIP executable, adapting the warp shuffle for AMD. The installed library still rejects ROCm MoE models.

```sh
d=tests/repros/rocm-moe
bash "$d/build.sh"
CT2_CUDA_TRUE_FP16_GEMM=0 "$d/bench" 9 > raw.log 2> runtime.log
grep -E '^(experts,|[0-9]+,)' raw.log > prefill.csv
echo 'experts,h,rows,maxabs,warp_us,gemm_us' > router.csv
sed -n 's/^router,//p' raw.log >> router.csv
```

Each result is the median of nine samples after two warmups. Measurement order rotates. Timings use a host steady clock and stream synchronization because ROCm reported signal timestamp warnings. Runtime logging and concurrent CPU workloads can affect the timings. No NVIDIA kernel was timed.

## Routed prefill

The benchmark measures one layer with synthetic FP16 inputs and weights. Each token gets distinct random expert IDs with equal weights. This excludes the router, top-k, shared expert, attention and model loading.

- `wmma_ms` includes GPU grouping, two AMD WMMA projections with fused SwiGLU and weighted combination. The baseline adapts the original CUDA tiling to AMD instructions and lane layouts.
- `ct2_ms` invokes the current routed operator, including chunking, GPU grouping, host reads of expert offsets, Gather, CT2 expert calls and combination. FP16 projection GEMMs accumulate in FP32.
- The projection-only columns measure unchunked projections separately. CT2 starts with packed input and known offsets. WMMA indexes rows directly.
- `route_sync_ms` measures the prototype's separate grouping, token conversion, Gather and offset transfer. Independent medians are not additive.
- `maxabs` and `relL2` measure disagreement between the two combined outputs.

## Router

Each sample averages 100 calls. The production router uses a warp kernel for up to eight rows and reads FP16 inputs directly. The comparison path converts them to FP32 before GEMM. Both use FP32 router weights. The timings include conversion and exclude top-k and expert execution.

## Historical runs

`shared32.csv` and `shared16.csv` are earlier prototype measurements with FP32 and FP16 GEMM accumulation respectively. That prototype used one chunk. Compare columns within the same run.
