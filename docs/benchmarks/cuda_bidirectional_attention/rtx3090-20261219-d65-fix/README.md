# RTX 3090 bidirectional attention D65 fix, 2026-12-19

The [initial qualification](https://github.com/TBO22/CTranslate2/blob/04351456ec02c9a67410cb0e347ec174e0314e01/docs/benchmarks/cuda_bidirectional_attention/rtx3090-20261219/README.md) records the regression before this fix.

Source: `af1beccf4b272b7b9c05d59fbf4a224a55db3d4f`. See [metadata.json](metadata.json) for software, build options and test counts, [validation.txt](https://github.com/TBO22/CTranslate2/blob/04351456ec02c9a67410cb0e347ec174e0314e01/docs/benchmarks/cuda_bidirectional_attention/rtx3090-20261219-d65-fix/validation.txt) for test/sanitizer evidence, and [summary.csv](summary.csv) for medians and round ranges from both runs. Raw stdout (archived on the fork): [primary](https://github.com/TBO22/CTranslate2/blob/04351456ec02c9a67410cb0e347ec174e0314e01/docs/benchmarks/cuda_bidirectional_attention/rtx3090-20261219-d65-fix/benchmark-primary.txt), [confirmation](https://github.com/TBO22/CTranslate2/blob/04351456ec02c9a67410cb0e347ec174e0314e01/docs/benchmarks/cuda_bidirectional_attention/rtx3090-20261219-d65-fix/benchmark-confirmation.txt).

Each entry is the median of seven round means, 500 calls per round. Speedups are medians of paired, within-round generic/fused wall-time ratios; they may differ from the ratio of median times. Queued mode waits after each batch; synchronized mode waits after each call. Both paths record events on the same non-default backend stream. CUDA-event timings and ratios are retained in the CSV/raw output. No clocks or power settings were changed; desktop graphics activity remained.

| Type | B/H/Q/K/D | Prefixes | Queued generic / fused (µs) | Speedup | Synchronized generic / fused (µs) | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| float16 | 1/4/2/2/64 | full | 8.51 / 5.17 | 1.64× | 15.56 / 11.75 | 1.33× |
| float16 | 1/4/2/2/64 | per query | 8.67 / 5.24 | 1.65× | 14.44 / 11.57 | 1.32× |
| float16 | 1/4/32/32/64 | full | 7.38 / 4.66 | 1.58× | 14.33 / 10.93 | 1.31× |
| float16 | 1/4/32/32/64 | per query | 7.61 / 4.79 | 1.59× | 14.46 / 11.15 | 1.30× |
| float16 | 1/4/128/128/64 | full | 8.80 / 6.29 | 1.40× | 15.67 / 12.64 | 1.24× |
| float16 | 1/4/128/128/64 | per query | 9.11 / 6.58 | 1.38× | 15.87 / 13.01 | 1.22× |
| float16 | 1/4/512/512/64 | full | 25.71 / 14.89 | 1.72× | 33.16 / 22.02 | 1.50× |
| float16 | 1/4/512/512/64 | per query | 26.04 / 16.39 | 1.59× | 33.51 / 22.98 | 1.44× |
| float16 | 2/4/512/512/64 | full | 41.85 / 16.90 | 2.48× | 47.97 / 23.05 | 2.11× |
| float16 | 2/4/512/512/64 | per query | 41.46 / 17.57 | 2.37× | 48.76 / 24.27 | 2.02× |
| float16 | 1/12/1500/1500/64 | full | 948.86 / 132.35 | 7.12× | 955.39 / 138.34 | 6.90× |
| float16 | 1/12/1500/1500/64 | per query | 886.57 / 136.93 | 6.48× | 891.03 / 142.55 | 6.24× |
| float16 | 1/16/1024/1024/128 | full | 366.26 / 183.85 | 2.04× | 371.44 / 188.69 | 2.02× |
| float16 | 1/16/1024/1024/128 | per query | 362.67 / 181.28 | 2.03× | 369.03 / 186.80 | 2.01× |
| float16 | 1/4/33/512/65 | full | 14.66 / 10.70 | 1.38× | 21.66 / 16.44 | 1.32× |
| float16 | 1/4/33/512/65 | per query | 14.90 / 10.20 | 1.46× | 21.96 / 15.98 | 1.37× |
| bfloat16 | 1/4/2/2/64 | full | 7.60 / 4.63 | 1.64× | 14.53 / 11.07 | 1.32× |
| bfloat16 | 1/4/2/2/64 | per query | 7.75 / 4.65 | 1.67× | 14.72 / 11.19 | 1.31× |
| bfloat16 | 1/4/32/32/64 | full | 7.63 / 4.77 | 1.60× | 14.61 / 11.15 | 1.31× |
| bfloat16 | 1/4/32/32/64 | per query | 7.77 / 4.87 | 1.60× | 14.69 / 11.26 | 1.30× |
| bfloat16 | 1/4/128/128/64 | full | 9.24 / 6.40 | 1.44× | 16.31 / 12.86 | 1.26× |
| bfloat16 | 1/4/128/128/64 | per query | 9.56 / 6.68 | 1.43× | 16.56 / 13.15 | 1.26× |
| bfloat16 | 1/4/512/512/64 | full | 27.80 / 15.16 | 1.83× | 34.52 / 21.75 | 1.59× |
| bfloat16 | 1/4/512/512/64 | per query | 27.95 / 16.29 | 1.72× | 34.89 / 22.85 | 1.53× |
| bfloat16 | 2/4/512/512/64 | full | 43.05 / 16.89 | 2.55× | 49.29 / 23.06 | 2.14× |
| bfloat16 | 2/4/512/512/64 | per query | 42.77 / 17.75 | 2.43× | 48.89 / 23.85 | 2.06× |
| bfloat16 | 1/12/1500/1500/64 | full | 961.82 / 131.96 | 7.31× | 968.06 / 138.26 | 7.00× |
| bfloat16 | 1/12/1500/1500/64 | per query | 900.24 / 136.52 | 6.59× | 905.78 / 142.75 | 6.34× |
| bfloat16 | 1/16/1024/1024/128 | full | 377.16 / 182.59 | 2.10× | 382.34 / 187.13 | 2.07× |
| bfloat16 | 1/16/1024/1024/128 | per query | 373.91 / 180.07 | 2.11× | 379.69 / 186.33 | 2.05× |
| bfloat16 | 1/4/33/512/65 | full | 17.35 / 10.72 | 1.62× | 24.45 / 16.41 | 1.48× |
| bfloat16 | 1/4/33/512/65 | per query | 17.65 / 10.24 | 1.72× | 24.71 / 15.88 | 1.55× |

Ratios below 1 are regressions. The direct D65 kernel eliminates the Q33/K512/D65 regression with both dtypes, masks and timing modes. It executes fused attention directly; no generic fallback is timed. Results apply to this operator comparison; no PyTorch, whole-model, memory-saving or cross-GPU speedup is claimed. The generic score matrix and both outputs coexist.

The stable-reference spot checks use the exact rounded input values, four query positions per head, max-subtracted softmax and FP64 accumulation. Unit tests check all rows for their smaller and unequal/long-context cases. Error tolerances are 3e-3 (FP16) and 2e-2 (BF16), not measured errors.

- float16: maximum absolute error versus generic 0.000244141; sampled versus FP64 0.000155956; generic sampled versus FP64 0.000193983.
- bfloat16: maximum absolute error versus generic 0.00195312; sampled versus FP64 0.00104359; generic sampled versus FP64 0.00153595.
