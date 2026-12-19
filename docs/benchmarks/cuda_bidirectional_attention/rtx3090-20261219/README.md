# RTX 3090 bidirectional attention measurements, 2026-12-19

The [D65 fix report](../rtx3090-20261219-d65-fix/README.md) supersedes these
measurements for the current implementation. This report preserves the
original regression as a before-fix record.

Source: `dafc267261549ae29eadc1a1935a07c04285a941`. See [metadata.json](metadata.json) for software, build options and test counts, [validation.txt](validation.txt) for test/sanitizer evidence, and [summary.csv](summary.csv) for medians and round ranges from both runs. Raw stdout: [primary](benchmark-primary.txt), [confirmation](benchmark-confirmation.txt).

Each entry is the median of seven round means, 500 calls per round. Speedups are medians of paired, within-round generic/fused wall-time ratios;
they may differ from the ratio of the two median times. Queued mode waits after each batch; synchronized mode waits after each call. Both paths record events on the same non-default backend stream. CUDA-event timings and ratios are retained in the CSV/raw output. No clocks or power settings were changed; desktop graphics activity remained.

| Type | B/H/Q/K/D | Prefixes | Queued generic / fused (µs) | Speedup | Synchronized generic / fused (µs) | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| float16 | 1/4/2/2/64 | full | 8.51 / 5.19 | 1.64× | 15.68 / 11.75 | 1.33× |
| float16 | 1/4/2/2/64 | per query | 8.68 / 5.24 | 1.66× | 14.43 / 11.77 | 1.32× |
| float16 | 1/4/32/32/64 | full | 7.43 / 4.67 | 1.59× | 14.22 / 11.07 | 1.28× |
| float16 | 1/4/32/32/64 | per query | 7.67 / 4.80 | 1.59× | 14.44 / 11.22 | 1.28× |
| float16 | 1/4/128/128/64 | full | 8.86 / 6.35 | 1.40× | 15.84 / 12.87 | 1.24× |
| float16 | 1/4/128/128/64 | per query | 9.16 / 6.74 | 1.36× | 16.17 / 13.26 | 1.22× |
| float16 | 1/4/512/512/64 | full | 26.57 / 14.96 | 1.74× | 34.10 / 22.84 | 1.50× |
| float16 | 1/4/512/512/64 | per query | 26.57 / 16.65 | 1.60× | 34.54 / 23.60 | 1.46× |
| float16 | 2/4/512/512/64 | full | 43.28 / 16.59 | 2.60× | 49.05 / 23.71 | 2.08× |
| float16 | 2/4/512/512/64 | per query | 42.62 / 18.00 | 2.37× | 48.64 / 24.25 | 2.02× |
| float16 | 1/12/1500/1500/64 | full | 962.44 / 134.06 | 7.17× | 961.74 / 140.08 | 6.88× |
| float16 | 1/12/1500/1500/64 | per query | 897.44 / 138.87 | 6.46× | 897.95 / 144.36 | 6.23× |
| float16 | 1/16/1024/1024/128 | full | 371.06 / 186.09 | 2.06× | 375.38 / 188.93 | 2.02× |
| float16 | 1/16/1024/1024/128 | per query | 373.62 / 183.80 | 2.03× | 375.10 / 189.00 | 2.00× |
| float16 | 1/4/33/512/65 | full | 15.13 / 28.21 | 0.54× | 21.98 / 35.45 | 0.62× |
| float16 | 1/4/33/512/65 | per query | 14.95 / 28.56 | 0.52× | 22.14 / 36.80 | 0.60× |
| bfloat16 | 1/4/2/2/64 | full | 7.61 / 4.63 | 1.64× | 14.54 / 10.87 | 1.34× |
| bfloat16 | 1/4/2/2/64 | per query | 7.69 / 4.64 | 1.66× | 14.68 / 11.00 | 1.33× |
| bfloat16 | 1/4/32/32/64 | full | 7.56 / 4.73 | 1.60× | 14.54 / 10.97 | 1.33× |
| bfloat16 | 1/4/32/32/64 | per query | 7.79 / 4.87 | 1.60× | 14.79 / 11.15 | 1.33× |
| bfloat16 | 1/4/128/128/64 | full | 9.24 / 6.41 | 1.44× | 16.27 / 12.69 | 1.28× |
| bfloat16 | 1/4/128/128/64 | per query | 9.60 / 6.70 | 1.43× | 16.57 / 13.05 | 1.27× |
| bfloat16 | 1/4/512/512/64 | full | 27.52 / 15.55 | 1.80× | 34.87 / 21.56 | 1.62× |
| bfloat16 | 1/4/512/512/64 | per query | 28.38 / 16.48 | 1.71× | 35.46 / 23.02 | 1.54× |
| bfloat16 | 2/4/512/512/64 | full | 43.94 / 16.77 | 2.59× | 49.93 / 23.24 | 2.13× |
| bfloat16 | 2/4/512/512/64 | per query | 43.82 / 18.10 | 2.47× | 50.04 / 24.14 | 2.07× |
| bfloat16 | 1/12/1500/1500/64 | full | 979.49 / 134.42 | 7.29× | 981.31 / 138.98 | 7.01× |
| bfloat16 | 1/12/1500/1500/64 | per query | 920.14 / 138.89 | 6.59× | 916.78 / 145.03 | 6.33× |
| bfloat16 | 1/16/1024/1024/128 | full | 386.56 / 184.57 | 2.11× | 389.08 / 189.71 | 2.06× |
| bfloat16 | 1/16/1024/1024/128 | per query | 384.30 / 183.80 | 2.12× | 385.95 / 187.99 | 2.09× |
| bfloat16 | 1/4/33/512/65 | full | 17.66 / 27.82 | 0.63× | 24.29 / 34.98 | 0.70× |
| bfloat16 | 1/4/33/512/65 | per query | 17.73 / 28.55 | 0.62× | 24.70 / 36.73 | 0.67× |

Ratios below 1 are regressions. The odd-depth Q33/K512/D65 case remains slower despite the D96 specialization. Results apply to this operator comparison; no PyTorch, whole-model, memory-saving or cross-GPU speedup is claimed. The generic score matrix and both outputs coexist.

The stable-reference spot checks use the exact rounded input values, four query positions per head, max-subtracted softmax and FP64 accumulation. Unit tests check all rows for their smaller and unequal/long-context cases. Error tolerances are 3e-3 (FP16) and 2e-2 (BF16), not measured errors.

- float16: maximum absolute error versus generic 0.000244141; sampled versus FP64 0.000155956; generic sampled versus FP64 0.000193983.
- bfloat16: maximum absolute error versus generic 0.00195312; sampled versus FP64 0.00104359; generic sampled versus FP64 0.00153595.
