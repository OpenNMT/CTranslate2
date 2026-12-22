# Qwen 3.5 / 3.8 dense: correctness and performance test plan

**Reference: Hugging Face Transformers is the only reference, for correctness and for performance.**

Scope: `qwen3_5` text models (gated DeltaNet layers `GatedDeltaNetAttention` + gated full attention),
converter `Qwen3_5Loader`, op `GatedDeltaGates`, attention output gate. Reference implementation:
Transformers `Qwen3_5ForCausalLM`, 5.22 or later (latest results use 5.23.0).

Status legend: **done** = automated and passing, **todo** = specified here, not yet written,
**blocked** = needs hardware or a checkpoint we do not have in CI,
**re-run** = automated, but not yet run against the current code.

---

## 1. Exit criteria

The feature is "done" when all of these hold.

| # | Criterion | Measure |
|---|---|---|
| C1 | Logits match Transformers (fp32) | max abs error ≤ 2e-4 on tiny models; ≤ 5e-3 on real models in fp32 |
| C2 | Cached decode equals full forward | identical greedy tokens, 64+ steps, all batch/beam modes |
| C3 | No state leakage or corruption | beam, batch pruning, replicas, repeated calls, prompt cache |
| C4 | Every stored × compute dtype this machine supports is bounded | budgets in 2.5, for every cell of the matrix in 2.4 |
| C5 | No regression for existing models | Qwen3/Llama/Gemma logits bit-identical; benchmark within 5 % |
| C6 | Throughput vs Transformers on the same machine and dtype | decode tok/s ≥ 1.0× HF (CPU) and ≥ 1.0× HF eager (GPU); TTFT reported against HF |
| C7 | Resource use is documented | memory per sequence, TTFT vs length, beam overhead |

---

## 2. Correctness

### 2.1 Automated today (tiny random model, no download) — done, see section 8

`python/tests/test_qwen3_5.py`. Model: 4 layers (3 DeltaNet + 1 full), hidden 32, GQA 4/2, head_dim 16,
partial RoPE 0.5, 2 key / 4 value heads, conv kernel 4. All weights, `A_log`, `dt_bias`, norms are
randomized so no path is trivial.

| Area | Test | Pass criterion |
|---|---|---|
| Spec/converter | `test_spec_layout` | layer kinds, fused `[qkv\|z\|b\|a]` and `[q\|k\|v\|gate]` shapes, rotary_dim |
| | `test_unsupported_layer_type_is_rejected` | clear `NotImplementedError` |
| Numerics | `test_full_sequence_logits` (T = 1, 2, 7, 33, 100) | ≤ 2e-4 abs/rel vs HF |
| Padding | `test_padded_batch_logits` | right padding does not change real positions |
| Cache | `test_greedy_generation_matches` (prompt 1, 4, 40) | 12 greedy tokens equal HF |
| Batching | `test_mixed_length_batch_generation` | 3 prompts of different length equal HF |
| Beam | `test_beam_search_keeps_state_per_beam` | each hypothesis score equals its rescored log-prob (2e-3) |
| Prefix cache | `test_static_prompt_cache_matches` | cold and warm runs equal the plain run |
| Layout | `test_hybrid_decoder_without_attention_first_layer` | full-attention layer first |
| Quantization | `test_dtype_matrix` (int8 cells) | finite, logit correlation > 0.97 |
| Real model | `test_transformers.py::test_transformers_generation[Qwen/Qwen3.5-0.8B]` | 50-token greedy text equals the recorded text (= HF `generate`) |
| C++ op | `*GatedDeltaGates*` | matches double-precision softplus/sigmoid incl. ±1e4; bad shapes/dtypes rejected |
| Regression | `test_spec.py`, Gemma 4 / T5Gemma conversion, `ctranslate2_test` | unchanged |

### 2.2 Gaps to close — todo

**Recurrence and state (the main correctness risk)**

| ID | Test | Pass criterion |
|---|---|---|
| K1 | Chunked prefill: split a prompt at 1, 3, 4, 5, T-1 (around the conv kernel boundary of 4) and run the pieces through the cache | logits and final state equal one single pass (≤ 1e-5) |
| K2 | One-token-at-a-time decode of a 64-token prompt vs `forward_batch` | equal at every step (≤ 2e-4) |
| K3 | Prompts shorter than the conv kernel (T = 1, 2, 3) followed by decode | conv history zero-fill is correct |
| K4 | Early EOS in a batch of 8 with different lengths and `beam_size` 1 and 4, so finished rows are pruned mid-generation | survivors' output unchanged vs running them alone |
| K5 | Reuse one `Generator` for many requests in a loop (different lengths, then the same prompt twice) | identical output each time; no state carried over |
| K6 | `inter_threads` > 1 and `intra_threads` > 1, concurrent `generate_batch` from threads | outputs equal serial run; no TSan reports |
| K7 | `score_batch` and `forward_batch` vs `generate_batch` log-probs on the same tokens | equal (≤ 1e-4) |
| K8 | Beam search with the static prompt cache and `num_hypotheses` > 1 | hypotheses equal beam search without the cache |
| K9 | `sampling_topk` with a fixed seed, batch of identical prompts | each row follows an independent state (rows differ, rerun is deterministic) |

**Op- and layer-level references (C++)**

| ID | Test | Pass criterion |
|---|---|---|
| L1 | `GatedDeltaNetAttention` vs a plain scalar reference loop (gate, conv, l2-norm, delta rule, gated norm, projection), batch 1 and 3, T = 1 and 7, non-zero initial state | ≤ 1e-5 |
| L2 | The `GatedDeltaNet` op against Transformers' `torch_recurrent_gated_delta_rule` on random data (script, fixtures stored as `.npy`) | ≤ 1e-5 |
| L3 | Gates with extreme inputs inside the layer (`dt_bias` ±50, `A_log` ±8, large activations) | outputs finite, no NaN/Inf in state after 1k steps |
| L4 | Output-gate attention: gate off is **bit-identical** to current Qwen3 output; gate on matches a reference | exact / ≤ 1e-6 |
| L5 | GQA with `num_heads_kv == num_heads` and the gate flag set | throws the documented error |

**Numerics at length and precision**

| ID | Test | Pass criterion |
|---|---|---|
| N1 | Real checkpoint (0.8B, then 2B/4B), fp32 weights, prompts of 32 / 512 / 4096 / 8192 tokens | argmax of every position agrees ≥ 99.5 %; max logit error ≤ 5e-3; the error does not grow with length (plot error vs position; slope ≈ 0) |
| N2 | Same with `float16` and `bfloat16` weights (GPU, or CPU fallback) | see 2.5 |
| N3 | Perplexity on a 200 kB text sample (wikitext-2 test head), CT2 vs HF | relative difference ≤ 0.1 % fp32, ≤ 1 % fp16/bf16, ≤ 3 % int8 |
| N4 | Greedy agreement, 64 tokens × 20 prompts | ≥ 95 % fp32 token-for-token; ≥ 85 % fp16; ≥ 75 % int8 |
| N5 | `A_log`/`dt_bias` stored in fp16 vs fp32 | measure the logit delta; decide whether to keep them FP32 in the converter |
| N6 | Very long prompt (32k, if memory allows) | no NaN, state norm bounded (`‖S‖` printed per layer, no exponential growth) |

**Converter**

| ID | Test | Pass criterion |
|---|---|---|
| V1 | Every HF text weight is consumed exactly once; vision/MTP weights skipped explicitly; nothing silently dropped | test iterates `state_dict` keys vs spec variables |
| V2 | `tie_word_embeddings` true and false | logits equal HF |
| V3 | `Qwen3_5Config` (multimodal wrapper) and `Qwen3_5TextConfig` both convert | both load; the wrapper's language-model weights are used |
| V4 | Unsupported: AWQ/pre-quantized, non-default RoPE, unknown `layer_types` | clear errors (partly done) |
| V5 | Peak RSS while converting 0.8B and 2B | ≤ 2.5× the checkpoint size; (27B: ≤ 1.5×, blocked) |
| V6 | Converted `model.bin` size per quantization | within 1 % of the expected parameter count × bytes |

**Platform and tooling**

| ID | Test | Pass criterion |
|---|---|---|
| P1 | CPU backends: OpenBLAS, MKL, oneDNN, ARM (Ruy/OpenBLAS) | K1–K9, N1 pass on each (CI already builds them; add `test_qwen3_5.py` to the wheel tests — done) |
| P2 | ASan and TSan builds run `ctranslate2_test` | clean |
| P3 | **CUDA** (blocked: no GPU here): the whole of 2.1–2.2 with `device="cuda"`; `GatedDeltaGates` vs CPU on 1e6 random values; fp16/bf16 weights with FP32 state; 4096-token decode | CPU/GPU logits ≤ 1e-3; no illegal memory access (`compute-sanitizer`) |
| P4 | Metal (`-DWITH_MPS=ON`) | Run MPS operator parity, tiny logits, generation, cache and dtype tests. Run both FLORES models with `--device mps` and compare with the fixed HF scores. |
| P5 | HIP/ROCm | Run GPU tests on a ROCm host and check unsupported operations fail cleanly. |

### 2.4 Dtype matrix per machine and device

Goal: on every machine and device, test **every stored type × every compute type CT2 supports**, against
Hugging Face fp32.

* Stored types (conversion `quantization`): `float32, float16, bfloat16, int8, int8_float32,
  int8_float16, int8_bfloat16, int16`.
* Compute types: the machine's `ctranslate2.get_supported_compute_types(device)`; this differs per
  backend and is the source of truth (the OpenBLAS-only CPU build here supports only `float32`,
  so int8 runs there use the float32 fallback; true int8 GEMMs are exercised only on MKL, oneDNN,
  Ruy and GPU builds).
* Devices per machine: `cpu` (x86 OpenBLAS / MKL / oneDNN, ARM), `cuda`, ROCm, `mps` when present.

| ID | Test | Pass criterion |
|---|---|---|
| D1 | `test_dtype_matrix[device, quantization, compute_type]` (**done**): tiny model, logits correlation vs HF + 8-token greedy generation per cell | finite; correlation above the floor for the lowest precision in the cell (fp32 0.99999, int16 0.999, fp16 0.99, bf16 0.98, int8 0.97) |
| D2 | `test_unsupported_compute_types_fail_cleanly` (**done**): every compute type the device lacks | `ValueError`, never a crash or a silent type change |
| D3 | Same matrix on the real 0.8B checkpoint (todo): N1/N3/N4 per cell | within the budgets in 2.5 |
| D4 | Per-cell throughput and memory (todo, section 3): same grid, one row per cell | recorded in the result table, vs HF in the same dtype |
| D5 | Report script (todo): prints the matrix as a table (device × stored × compute: pass/fail/unsupported, correlation, tok/s) so each machine's result can be attached to the PR | one file per machine |

Run D1/D2 on every CI platform; run D3–D5 per release on each reference machine and keep the table.

### 2.5 Precision budgets (reference for N2–N4)

| Compute type | Top-1 agreement vs fp32 HF | Mean KL (nats) | Max logit error |
|---|---|---|---|
| float32 | ≥ 99.5 % | ≤ 1e-5 | ≤ 5e-3 |
| bfloat16 / float16 | ≥ 97 % | ≤ 5e-3 | ≤ 0.5 |
| int8 / int8_float16 | ≥ 93 % | ≤ 3e-2 | ≤ 1.0 |

The DeltaNet state and the recurrence always run in FP32; only projections follow the compute type.

---

## 3. Performance

### 3.1 What to measure

| Metric | Conditions | Why |
|---|---|---|
| Decode throughput (tok/s) | batch 1, 8, 32; context 128, 4k, 16k; greedy and beam 4 | main user-visible number; hybrid should beat attention models as context grows (O(1) state vs growing KV cache) |
| Time to first token (TTFT) | prompt 128 / 512 / 2k / 8k / 32k, batch 1 | the delta rule is serial per token, so this is the known weak spot |
| Memory | weights; per-sequence state (DeltaNet FP32 state 3.0 MiB × 48 layers ≈ 144 MiB for 27B, plus 16-layer KV cache); peak RSS; GPU peak | capacity planning |
| Beam reorder cost | beam 1, 2, 4, 8 | see 3.4 |
| Load time | cold (disk) and warm | `model.bin` size and `layer_exists` scans |
| Layer breakdown | per op: in_proj GEMM, split, conv, l2-norm, gates, delta op, gated norm, out_proj; and the full-attention layer | find the bottleneck, drive optimization |

### 3.2 Reference

1. **Transformers is the performance reference**, run on the same machine, same prompts, same dtype
   (fp32 CPU eager; fp16/bf16 GPU eager; GPU with `flash-linear-attention` kernels when installed, as the
   "best case" row). Report CT2 / HF ratios for decode tok/s and TTFT, and memory.
2. **Regression guard, not a reference:** existing models on this branch vs `master` (Qwen3-0.6B, a
   Llama-class model, Gemma, Whisper tiny): ≤ 5 % slowdown. The shared paths touched are
   `TransformerDecoderLayer`, `TransformerDecoder::decode` and `MultiHeadAttention::operator()`.

### 3.3 Method

* HF and CT2 run back to back on the same machine, with the same thread count and dtype.
* Quiet machine; record CPU model, core count, governor, load average, commit, compile flags, backend. (Our first
  informal run had a load average above 20 and used oversubscribed BLAS threads, so its numbers are not usable.)
* Pin threads: `OMP_NUM_THREADS = intra_threads`, `OPENBLAS_NUM_THREADS=1`; sweep `intra_threads` = 1, 4, 8, 16.
* 3 warm-up runs, then ≥ 10 timed runs; report median and p95; reject runs where the p95/median ratio exceeds 1.2.
* Fixed prompts and `max_length`; greedy; `min_length = max_length` so every run generates the same number of tokens.
* Profile with `-DENABLE_PROFILING=ON` and `CT2_PROFILE` output for the layer breakdown; use `tests/benchmark_ops.cc`
  for microbenchmarks of `GatedDeltaNet`, `GatedDeltaGates`, `CausalDepthwiseConv1D` at the real 27B shapes
  (Hk = 16, Hv = 48, dk = dv = 128, conv channels 10240, kernel 4).
* Roofline check for decode: expected time ≈ weight bytes / memory bandwidth. Report achieved fraction.

### 3.4 Suspected bottlenecks to confirm or rule out

| Hypothesis | How to test | Possible fix |
|---|---|---|
| Delta op is serial in T and runs per (batch, head) on CPU: poor prefill scaling | TTFT vs T; time in `GatedDeltaNet` / total | chunked (WY) delta rule, CUDA first |
| **Beam reorder copies the full recurrent state each step** (≈ 144 MiB per sequence for 27B, so ≈ 580 MiB per step at beam 4) | decode ms/token at beam 1 vs 4 vs the model's FLOP cost; `update_state` timing | gather by index without copy, or double-buffer |
| Extra copies: `Split` of the in_proj output (2 splits per layer), fp16→fp32 casts and back | profile; count `Split`/`to()` time | write q/k/v/z/b/a directly, fused cast |
| Per-step allocations in the layer (many temporaries) | allocator stats, perf counters | reuse buffers |
| GPU: one thread per state column with a serial T loop; small grids at batch 1 | Nsight, achieved occupancy | split over key dimension, use warp-level reductions |
| Disabling padding removal for hybrid models costs throughput on GPU fp16 batches with mixed lengths | batch of 32 mixed-length prompts, CT2 vs HF | remove padding only around the attention layers |
| FP32 gates and norms on a fp16 model add casts every layer | profile with fp16 weights | fused kernel |

### 3.5 Targets

| Metric | Target (first release) | Stretch |
|---|---|---|
| Decode, batch 1, 4k context | ≥ 1.0× HF tok/s (same dtype) | ≥ 2× HF |
| Decode, batch 1, 32k context | ≥ 1.0× HF tok/s | ≥ 2× HF |
| Beam 4 vs beam 1 slowdown | ≤ 2× per step | ≤ 1.5× |
| TTFT 8k tokens | record the CT2 / HF ratio; no target until chunked prefill exists | ≥ 1.0× HF |
| Memory per sequence (27B) | state ≤ 150 MiB + KV cache for 16 layers | — |
| Existing models | no regression > 5 % vs `master` | — |

---

## 4. Models to validate on (by Hugging Face downloads, 2026-12-21)

Real checkpoints worth validating on, ranked by popularity of the official `Qwen/` repositories. These
are the multimodal checkpoints (`image-text-to-text`); the converter reads the text model.

| Family | Model | Downloads | Use |
|---|---|---|---|
| Qwen3.5 | `Qwen/Qwen3.5-4B` | 3.47 M | main mid-size target, fits CPU/GPU |
| Qwen3.5 | `Qwen/Qwen3.5-9B` | 3.46 M | GPU target |
| Qwen3.5 | `Qwen/Qwen3.5-2B` | 2.13 M | fast CI-class check (nightly) |
| Qwen3.5 | `Qwen/Qwen3.5-0.8B` | 1.71 M | **already in `test_transformers.py`** |
| Qwen3.5 | `Qwen/Qwen3.5-27B` | 1.40 M | large, GPU only |
| Qwen3.8 | `Qwen/Qwen3.8-27B` (and `-FP8`, 3.36 M) | 3.38 M | the target of this work; `-FP8` is a pre-quantized variant, expected to be rejected by the converter |
| Qwen3.8 | `Qwen/Qwen3.8-Flash-Next` | 0.23 M | MoE, out of scope |

Most-downloaded Qwen3.5/3.8 repositories overall are community GGUF quantizations
(`unsloth/Qwen3.8-Flash-Next-GGUF` 9.5 M, `unsloth/Qwen3.8-27B-GGUF` 8.9 M, `unsloth/Qwen3.5-9B-GGUF`
3.9 M), which CT2 does not read. Qwen3.5-35B-A3B, Qwen3.6-35B-A3B and Flash-Next are MoE and out of scope.
Recommended order: 0.8B (CI) → 2B (nightly) → 4B, 9B (per release) → 27B (GPU).

---

## 5. Execution

### Required English-to-Catalan evaluation on every test plan run

Run both Qwen3.5 checkpoints end to end and report corpus BLEU for each alongside
the fixed Transformers reference below. Use the branch's Python bindings and native
library. Install SacreBLEU 2.6.0 and use `flores200.eng` and `flores200.cat` from
[ct2-eval/release](https://github.com/jordimas/ct2-eval/tree/e8d2cdc4faf898587faa24408a608025553a4525/release).

```sh
python tests/qwen3_5_flores.py ../ct2-eval/release --device cpu --output /tmp/qwen-flores
```

The runner converts both checkpoints to FP32, translates the first 400 aligned
FLORES-200 devtest sentences, restores source order and saves one JSON array per
model. It checks the source, reference and prompt token hashes. Each user message
uses the following two lines with the original English sentence in place of `{text}`.

```text
Translate the following English text to Catalan. Return only the translation.
{text}
```

Use the pinned tokenizer's chat template with thinking disabled, greedy decoding,
length-sorted batches of 8 and a limit of 128 new tokens. Strip surrounding whitespace
and score against the Catalan references with mixed case, 13a tokenization and
exponential smoothing. The reference was generated once with Transformers 5.22.2
and PyTorch 2.15.0 on Apple M4 Pro. Routine runs reuse these scores. Only use
`--hf-reference --device mps` to deliberately regenerate the reference.

| Model | Fixed HF MPS FP32 BLEU | CT2 CPU FP32 BLEU (`2bfdbb7b`) | CT2 MPS FP32 BLEU | Exact matches to HF per device |
|---|---:|---:|---:|---:|
| Qwen3.5-0.8B | 19.3081 | 19.3081 | 19.3081 | 400/400 |
| Qwen3.5-2B | 29.5259 | 29.5259 | 29.5259 | 400/400 |

On 2026-12-22, both CT2 backends matched all saved HF translations on an Apple
M4 Pro. The CPU build used Accelerate and Ruy. On Qwen3.5-0.8B, MPS FP32 logits
also matched HF CPU FP32 within 6.01e-5 at 32 tokens and 7.35e-5 at 512 tokens,
with identical top tokens at every position.

### Other checks by tier

| Tier | When | What | Budget |
|---|---|---|---|
| CI (every PR) | wheel tests on x86/ARM/Windows | 2.1 (tiny model) incl. D1/D2 dtype matrix (per platform) and new K1–K9, L1–L5, V1–V4; C++ tests | < 2 min added |
| CI (every PR) | style | black, isort, flake8 | — |
| Nightly / on demand | one CPU runner | 0.8B generation test, N1/N3/N4 on 0.8B, V5/V6, ASan/TSan | ~ 15 min |
| Manual, per release | quiet workstation | all of section 3 on 0.8B, 4B and 27B, each against HF; D3–D5 per machine; update the table below | half a day |
| Manual, per release | GPU machine | P3 and GPU performance (this is the only way to close the CUDA gap) | half a day |

### Result table to fill in (per commit)

| Date | Commit | Machine/backend | Model, dtype | TTFT 512 / 8k | Decode tok/s b1 / b8 / beam4 | HF same dtype (CT2/HF ratio) | Peak mem | Notes |
|---|---|---|---|---|---|---|---|---|
| | | | | | | | | |

---

## 6. Open questions

* Which GPU is available for P3 and the 27B runs (27B int8 ≈ 27 GB of weights)?
* Is `flash-linear-attention` installable on the reference machine for the GPU baseline?
* Keep `A_log`/`dt_bias` in FP32 regardless of quantization (N5)? It costs 48 × 2 × 48 floats — negligible.
* Are the targets in 3.5 acceptable, or should chunked prefill be required before merging?

---

## 7. Metal results (2026-12-22, Apple M4 Pro)

Qwen3.5-0.8B FP32, batch 1, greedy, four CPU threads, three warm-ups and ten
measurements. Prompt IDs are the first 128 or 512 tokens of “The quick brown fox
jumps over the lazy dog. ” repeated 100 times. Each cell gives median / p95 in ms.
Decode time per token is the difference between generating 17 tokens and one
token divided by 16, with a 128-token prompt. Tokenization and loading are excluded.

| MPS implementation | First token, 128 | First token, 512 | Decode per token |
|---|---:|---:|---:|
| CT2 native kernels before split and thread group tuning | 111.72 / 112.57 | 376.44 / 379.81 | 22.87 / 23.07 |
| CT2 fused four-way split and 32-thread DeltaNet groups | 87.24 / 87.48 | 280.71 / 281.66 | 22.72 / 22.84 |
| Transformers 5.22.2 eager, PyTorch 2.15.0 | 62.93 / 65.32 | 203.73 / 208.22 | 17.04 / 17.17 |

CT2 achieved 44.0 tokens/s against 58.7 tokens/s for HF. The FP32 decode
throughput target in C6 remains open. HF used its PyTorch implementations of
causal convolution and DeltaNet. See the FLORES table for translation quality.

## 8. ROCm results (2026-12-22, commit 8d91b830)

Machine: AMD Ryzen AI Max+ PRO 395 with Radeon 8060S, ROCm (HIP) build, Transformers 5.23.0. The machine
was heavily loaded, so no timings are recorded and section 3 was **not** run.

### Test suites

| Suite | Result |
|---|---|
| `ctranslate2_test` (GPU build) | 666 passed, 11 skipped |
| `test_qwen3_5.py`, tiny model, CPU and GPU | 98 passed |
| `test_qwen3_5.py -k real_checkpoint` (0.8B, 32 and 512 tokens, CPU) | 2 passed |
| `test_transformers.py -k Qwen` (Qwen3-0.6B, Qwen3.5-0.8B) | 2 passed |
| `test_drama3_*.py` | 60 passed |

Gemma 4 / T5Gemma conversion (regression row in 2.1) was not re-run.

### Qwen3.5-0.8B end to end, against Transformers fp32 on CPU

Converted weights, prompts of 32 and 512 tokens, 64 greedy tokens. Pairs are n=32 / n=512.

| Stored / compute | Device | Max logit error | Top-1 agreement | Same greedy tokens (of 64) |
|---|---|---|---|---|
| float16 / float32 | cpu | 0.0038 / 0.0051 | 100 % / 100 % | 64 / 64 |
| float16 / float32 | GPU | 0.0038 / 0.0051 | 100 % / 100 % | 64 / 64 |
| float16 / float16 | GPU | 0.30 / 0.41 | 100 % / 99.8 % | 64 / 64 |
| int8 / float32 | cpu | 0.71 / 0.71 | 96.9 % / 99.8 % | 64 / 64 |
| int8 / int8_float32 | cpu | 2.51 / 2.78 | 93.8 % / 99.6 % | 64 / 64 |
| int8 / int8_float16 | GPU | 2.8 / 2.8 | 100 % / 99.8 % | 14 / 64 |

Against the budgets in 2.5:

* **int8_float32 and int8_float16 exceed the int8 max logit error budget** (2.5 to 2.8, budget 1.0).
  Top-1 agreement is within budget. With int8_float16 and the 32-token prompt, only the first 14
  greedy tokens match.
* float32 compute at 512 tokens is marginally over 5e-3 (0.0051). These weights are stored in
  float16, so this is not the fp32-weights condition of N1.

### Not run

* Qwen3.5-2B and larger: the checkpoints are not downloaded.
* NVIDIA CUDA.
* Performance (section 3).

### Known issue in the test environment

With the ROCm build of PyTorch imported before `ctranslate2`, loading a model that logs a warning
segfaults: `librocroller.so` exports `spdlog` symbols that collide with CTranslate2's. Set
`CT2_VERBOSE=-1` to run the tests. Without PyTorch the same model loads and generates.
