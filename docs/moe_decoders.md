# Mixture-of-experts decoders

The Transformers converter supports SwiGLU decoder experts in Mixtral, Qwen3 MoE
and Qwen2 MoE, including mixed dense/expert layers and Qwen2 shared experts.
Convert a compatible checkpoint with the ordinary `ct2-transformers-converter`
command. CPU execution uses FP32 activations; Metal execution supports floating
point experts, with FP16 recommended. This focused change does not add native
CUDA/HIP MoE decoder execution or tensor parallelism.

The router projects in FP32. TopK orders decreasing logits with ascending expert
index for ties. Mixtral and Qwen3 normalize over selected experts; Qwen2 can retain
the full-softmax probabilities. A shared expert contributes its SwiGLU output
multiplied by the sigmoid of the learned shared gate. Biased expert projections
and routers, group-limited routing, and incompatible expert dimensions are
rejected explicitly.

On Metal, expert selection, stable token grouping, indirect dispatch and weighted
aggregation stay on the GPU. Counts are not copied to the CPU. Small requests
use GEMV and a fused grouping plan; larger requests use grouped tiled GEMM with
FP32 accumulation. Uneven loads and empty experts preserve every selected
assignment and the original token order. Unsupported matrix tiling uses the
retained SIMD-reduction path.

Explicit full/sliding layer schedules are preserved with absolute-position
masks. Windowed decoding retains historical KV storage; eviction is not
implemented. Ambiguous older Qwen2 schedules are rejected when their eager and
FlashAttention interpretations differ. This branch uses the existing attention
implementation and does not require the separate Metal FlashAttention change.

Quantized experts use the existing portable AWQ GEMM/GEMV layouts, including
zero points and per-group FP16 scales. Shared experts use the same native grouped
path when quantized; floating shared experts retain the established Dense path.
Packed arrays remain immutable model-owned data. Only active register/threadgroup
tiles are dequantized, with no complete-weight expansion per token. Group sizes
32, 64 and 128 are covered by regression tests. Unsupported stored expert types
fail explicitly. Prequantized separate expert modules can be converted; fused
prequantized expert tensors remain unsupported. Quantized non-expert projections
on Metal require the separate native INT4 change.

No throughput or model-quality claim is implied by adding a converter.

Download-free native tests check router logits, TopK indices and probabilities,
nonfinite inputs, grouping, uneven/empty expert loads and expert aggregation.
`python/tests/test_moe_decoder.py` compares independent Transformers logits,
greedy decoding, cached decoding and mixed-length beam batches. FP32 source
arithmetic measures the FP16 error; dedicated near-cutoff fixtures match FP16
activations and the FP32 router boundary on Metal. Larger checkpoints and
unsupported precision/device combinations require their own qualification.

AWQ format fixtures use token-dependent routers with stable TopK margins.
Separate native and model tests retain near-cutoff routers and compare identical
representable inputs. This separates layout/routing correctness from the
unavoidable sensitivity of discrete expert selection to activation rounding.
Model-owned FP32 router copies are synchronized once at construction before
worker handoff; no per-token synchronization is added by that initialization.
