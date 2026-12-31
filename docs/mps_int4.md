# INT4 inference on Metal

Metal reads CTranslate2's existing AWQ GEMM and GEMV tensors: int32 packed
weights and zero points, FP16 group scales, and the existing quantization
metadata. Converted models keep the same file layout used by other GPU
backends. Each backend retains its own shape and compute-type restrictions;
CUDA/ROCm execution has not been validated on this development machine.

Use a converted AWQ checkpoint with `device="mps"` and FP16 computation. The
native kernels read packed weights directly. GEMV dequantizes into registers;
GEMM dequantizes only its current tile before FP32 accumulation. Complete
matrices are never expanded per token. Existing floating-point layers retain
the ordinary Dense implementation. Empty batches and incompatible layouts are
checked before dispatch, and devices without SIMD-group matrix support use the
reduction implementation.

For canonical GEMM weights, FP16 kernels coalesce adjacent packed words across
SIMD lanes and reuse each word's eight codes. Decode hoists scales and zero
points out of the group reduction. Prefill uses 32- or 64-row tiles, FP16 matrix
operands and FP32 accumulators; dequantized weights still round to FP16 before
the product. GEMV-layout weights, FP32 activations and unsupported groups keep
the generic implementation. Set `CT2_MPS_DISABLE_FAST_AWQ=1` before starting the
process to compare that path. `benchmark_mps awq` measures the Qwen3-0.6B QKV,
attention-output and MLP shapes against FP16; `CT2_MPS_BENCH_SAMPLES` selects the
sample count. Kernel measurements do not replace end-to-end model benchmarks.

`--quantization int4_float16` converts an unquantized decoder-only Transformer
into the same AWQ GEMM layout. This is asymmetric groupwise round-to-nearest
quantization, **without activation-aware AWQ calibration**. The default group
size is 64. The specification API also accepts 32 or 128 through
`spec.config.add_attribute("quantization_group_size", size)` before optimization;
prequantized AWQ checkpoints retain their existing group size and zero points.
Converting their floating-point tensors to FP16 preserves packed weights,
including weights whose zero points are shared through aliases.
Unsupported CUDA AWQ tile shapes remain FP16, as do embeddings, output heads,
routers and scalar shared gates. Prequantized sources cannot be quantized again.
No model binary version or Metal-specific serialized variables are added.

Quantization changes model outputs. Measure corpus quality on the intended
checkpoint before deployment; primitive agreement and small-model greedy parity
do not establish an acceptable perplexity change. This change makes no matched
llama.cpp Q4 performance claim. CPU AWQ execution remains unsupported.

Download-free native tests compare both canonical layouts, configurable group
sizes, nonzero zero points, GEMV/GEMM transition shapes, output tails and FP16/FP32
activations against independent host calculations. Python tests verify golden
packed words, conversion rejection cases and full Qwen logits, cached decoding
and mixed-length beam batches against independent Transformers arithmetic.
