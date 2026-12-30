# CUDA MoE test plan

Use CUDA 12.8 and the [Linux x86-64 production wheel build settings](../../../python/tools/prepare_build_environment_linux.sh). Enable `BUILD_TESTS` and build for the GPU being tested. Record the commit, GPU, driver, CUDA toolkit, and compute type. Run FP32 and FP16 on the Tesla T4. Run BF16 on a GPU that supports it.

## Correctness

From the repository root, set `BUILD_DIR` to the CUDA build directory and run the native MoE and Drama3 regression tests and the Python decoder and model-spec tests. Run Python against the CTranslate2 library from the CUDA build, with CUDA-enabled PyTorch for the GPU model-spec cases.

```sh
"$BUILD_DIR/tests/ctranslate2_test" tests/data --gtest_filter='*Moe*:*MoE*:Drama3*.*'
python -m pytest -q -rs python/tests/test_moe_decoder.py python/tests/test_spec.py
```

Verify that CTranslate2 sees a CUDA device before running the suite. Report CUDA skips and their reasons. Check router and expert parity, including the transition from decode to prefill, as well as Mixtral, Qwen2 MoE, and Qwen3 MoE logits and cached generation.

## Prefill and decode measurements

Use a fixed synthetic Qwen2 MoE checkpoint with four layers, hidden size 512, 16 routed experts, and two selected experts per token. Use fixed token IDs and batch size 1. Start with a 256-token prompt and set `beam_size=1`, `min_length=64`, `max_length=64`, `end_token=[]`, and `include_prompt_in_result=False`. Record the actual input and output token counts in each result. Warm up three times per workload and report the median of 12 measured runs. Load the model before timing and reserve the GPU for the benchmark.

```sh
for dtype in float32 float16; do
  python tests/repros/cuda-moe/benchmark.py "$dtype" prefill
  python tests/repros/cuda-moe/benchmark.py "$dtype" decode
done
```

Run the same commands with `bfloat16` on a supported GPU.

| Measurement | Tokens counted | Timing |
| --- | --- | --- |
| Prefill throughput | All 256 input tokens | Time `forward_batch` through completion of the CUDA work. Divide the prompt token count by that time. Record whether timing includes a logits transfer to the host. |
| Time to first token | First output token, produced from the prompt | Time from the start of `generate_batch` to the first token callback. |
| Cached decode throughput and time per output token | Outputs 2 through 64, for 63 cached decode tokens | Time from the first to the last token callback in the same generation call. Divide 63 by elapsed seconds for tokens/s, and divide elapsed milliseconds by 63 for ms/token. |

Use a monotonic host clock and timestamp the token callbacks without printing from them. Return `False` from each callback so generation continues. Use a fresh KV cache for each generation run. Keep standalone prefill timing separate from time to first token, which includes first-token sampling and callback overhead. If reporting whole-request throughput, label it as end-to-end and give the prompt length alongside the generated token count.

Report sampled peak GPU memory for the standalone prefill workload and the full generation request. Report a decode-only memory peak only when samples are tagged to the first-to-last-token interval. Include the sampling interval and idle device memory.

## HTML report

Produce a standalone HTML report for each run and retain the native, Python, and benchmark logs alongside the run artifacts. Include the build configuration, test counts and skip reasons, and one row per compute type with prompt and output token counts, prefill throughput, time to first token, cached decode throughput, time per cached output token, and sampled peak GPU memory for prefill and generation. Mark any unsupported precision or unmeasured metric explicitly. See the [CUDA 12.8 T4 report](cuda12.8-moe-report.html) for the recorded run.
