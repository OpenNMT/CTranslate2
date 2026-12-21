# Qwen 3.5 / 3.8 dense: test plan

Scope: `qwen3_5` text models (gated DeltaNet + gated full attention), CPU float32/float16/int8.
Reference: Transformers `Qwen3_5ForCausalLM` (pinned 5.15.0). Run with
`PYTHONPATH=python python -m pytest python/tests/test_qwen3_5.py` and the C++ `ctranslate2_test`.

## Automated (tiny random model, no downloads, `python/tests/test_qwen3_5.py`)

Tiny model: 4 layers (3 linear + 1 full), hidden 32, GQA 4/2, head_dim 16, partial RoPE 0.5, DeltaNet
2 key / 4 value heads, kernel 4. All weights, `A_log`, `dt_bias` and norms are randomized so no
path is trivial.

| Area | Test | Pass criterion |
|---|---|---|
| Spec/converter | `test_spec_layout` | layer kinds, fused `[qkv\|z\|b\|a]` and `[q\|k\|v\|gate]` shapes, rotary_dim |
| | `test_unsupported_layer_type_is_rejected` | clear `NotImplementedError` |
| Numerics | `test_full_sequence_logits` (T = 1, 2, 7, 33, 100) | max abs/rel error ≤ 2e-4 vs HF |
| Padding | `test_padded_batch_logits` | right padding does not change real positions |
| Cache | `test_greedy_generation_matches` (prompt 1, 4, 40) | 12 greedy tokens identical to HF (cached decode == full forward) |
| Batching | `test_mixed_length_batch_generation` | 3 prompts of different length, identical to HF |
| Beam | `test_beam_search_keeps_state_per_beam` | each of 3 hypotheses' score equals its rescored log-prob (2e-3): state follows the beam |
| Prefix cache | `test_static_prompt_cache_matches` | cold and warm static-prompt runs equal the plain run |
| Layout | `test_hybrid_decoder_without_attention_first_layer` | full-attention layer first, bookkeeping not tied to layer 0 |
| Quantization | `test_int8_conversion_tracks_float` | finite, error < 15 % of logit range |
| C++ op | `OpTest.GatedDeltaGates*` | matches double-precision softplus/sigmoid incl. ±1e4 inputs; invalid shapes/dtypes rejected |
| Regression | `test_spec.py`, Gemma 4 / T5Gemma conversion, existing `ctranslate2_test` | unchanged |

## Opt-in

* Real checkpoint (`CT2_QWEN38_DENSE=<hf dir>`): `test_real_checkpoint` — logits at 32 and 512
  tokens (argmax equal, max error < 0.5 in fp16), 32-token greedy agreement ≥ 90 %.
* CUDA (**not run so far**): run `ctranslate2_test` and `test_qwen3_5.py` with `device="cuda"`;
  verify `GatedDeltaGates` against CPU, fp16 weights with FP32 state, 1-token decode at T = 4096 for
  state drift.

## Known gaps / follow-ups

* No CUDA run; the CUDA gate kernel is untested.
* Delta rule is per-token (no chunked prefill): long-prompt TTFT is linear in length.
* FP16 `A_log`/`dt_bias` are stored in the model dtype (cast to FP32 at load).
* Vision tower, MTP head and MoE variants are out of scope.
