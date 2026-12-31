The experimental MPS backend supports dense decoder-only Transformers. Select `device="mps"`
explicitly; automatic device selection continues to use CPU. Build with
`-DWITH_MPS=ON` or use an Apple Silicon wheel. FP16 is the recommended model
compute type. See [hardware support](hardware_support.md) for general limits.

```python
import ctranslate2

generator = ctranslate2.Generator(
    "/path/to/converted-model",
    device="mps",
    compute_type="float16",
    flash_attention=True,
)
results = generator.generate_batch([prompt_tokens], max_length=32)
```

## Attention and KV cache

`flash_attention=True` selects compact `[batch, capacity, kv_heads, depth]`
caches, retaining GQA/MQA KV heads without replication. Capacity grows in
512-token blocks. Decode appends in place; growth copies only valid rows and
beam reordering gathers only valid positions, preserving reserved capacity.
The gather uses 16-byte copies where aligned and shares one scratch allocation
across layer caches. CPU, CUDA and noncompact caches retain the ordinary gather.
Cache storage defaults to FP16 for FP16 models,
Gemma2 uses a higher-precision activation
path; its explicit FP16 cache option is described below. Quantized cache formats are optional and
experimental; see below.

Supported prefills with at least 64 query rows use 32-query by 32-key tiled
attention. QK, online softmax and attention-value accumulation use FP32.
Running maxima rescale previous accumulators between tiles, avoiding a full
query-by-key allocation. Incremental decoding uses 256-key split-K blocks and
a numerically stable FP32 merge. Supported masks include causal positions,
per-row lengths, explicit sliding windows, and all-masked rows. Kernel tests
cover FP16/BF16 storage, GQA/MQA, depths through 256, odd tails, cache padding,
large scores, and long contexts.

Devices without Apple7 SIMD-group matrix support use a SIMD-reduction online
softmax kernel with the same masks and FP32 accumulation. This includes CI's
virtual Metal device. `CT2_MPS_FORCE_PORTABLE_PREFILL=1` selects this path for
regression testing on supported hardware; it is not a performance setting.

Bidirectional FP16 prefill with depth 64 and no length mask, such as Whisper
encoder self-attention with `flash_attention=True`, uses a separate tile kernel
that keeps queries, scores and probabilities in registers and stages FP16 key
and value blocks once per threadgroup. `CT2_MPS_DISABLE_ENCODER_PREFILL=1`
returns this case to the generic prefill kernel.

Short prefills and unsupported kernel shapes retain materialized GPU attention.
Requests for attention weights use the existing implementation. Configurations
incompatible with compact attention, such as ALiBi, relative position bias or
tensor parallelism, must use `flash_attention=False`; unsupported combinations
raise an error rather than silently changing model semantics.

The shared standard-layout incremental attention hook also serves Whisper and
Marian self-attention. Its FP32 accumulation can change FP16 beam choices.
Set `CT2_MPS_DISABLE_FLASH_DECODE=1` before starting the process to retain
generic incremental attention for this shared path.
The cache-reordering optimization applies to compact
Metal caches, including Whisper with `flash_attention=True`; it does not change
the encoder. Shared-KV
cross-attention is opt-in with `CT2_MPS_USE_FLASH_CROSS_ATTENTION=1`: the tested
Whisper workload was slower with this path, so it is not enabled by default.
Whole-model BF16 qualification remains outstanding.

## Gemma and Phi conversion

Reconvert Gemma2, Gemma3 text and Phi3 checkpoints to retain their attention
scales, layer window schedules and RMSNorm epsilon. Gemma2 additionally requires
both its attention and vocabulary logit softcaps. Its attention currently uses
the generic GPU implementation even when `flash_attention=True`: the compact
kernels do not implement softcapping. Explicit quantized KV cache requests are
rejected for these layers. This fallback retains replicated KV heads and
materialized scores, so long-context memory use differs from compact attention.

Gemma2 uses FP32 activations, normalization and residual additions on MPS even
with FP16 model weights. Metal GEMV/GEMM read the original compact
weights and produce FP32 results; complete matrices are never expanded per
token. This limits accumulated cached-decoding error. `kv_cache_type="float16"`
retains FP16 cache storage and promotes cache reads for the generic FP32
attention calculation. `"auto"` follows the FP32 activation format. This path
uses more activation memory and has not been qualified as a throughput win.

Phi3 LongRoPE factors remain FP32 when model weights are quantized. Selection
uses the live sequence length rather than the allocated rotary-table capacity;
generation supplies the complete initial prompt length before splitting prefill.
Static-prefix cache reuse is disabled for this context-dependent position scheme.
As in the Transformers implementation, changing factors during generation does
not recompute keys already in the cache. Full-sequence comparisons must account
for a request crossing the original context boundary.

`python/tests/test_mps_gemma_phi.py` checks these converters against independent
source models, including FP16, sliding windows, cached decoding, reused
rotary tables, static prompts and mixed-length batches. Passing these small
fixtures does not qualify every real checkpoint or quantization configuration.

## KV cache storage options

`Generator(..., kv_cache_type="float16")` explicitly keeps the FP16 cache.
`"fp16"` is an alias; `"auto"` preserves the activation format and existing
CPU/CUDA behavior. `generator.kv_cache_type` reports the resolved format.
Independent generator instances can select different formats without changing
global environment variables or model files.

Experimental `"int8"`, `"int5"` and `"int4"` options require an MPS decoder-only
Transformer, FP16 activations, `flash_attention=True`, and head depth at most
256. Unsupported combinations fail explicitly. Cache precision is independent of weight precision. FP16 remains the recommended default.

| Cache format | Bytes per 128-dimensional K or V row | Logical KV memory per token for the model below |
|---|---:|---:|
| FP16 | 256 | 112 KiB |
| INT8 | 144 | 63 KiB |
| INT5 | 96 | 42 KiB |
| INT4 | 80 | 35 KiB |

Each group of 32 values contains one FP32 scale and packed symmetric codes.
Signed code ranges are -127..127, -15..15 and -7..7, respectively. The packer
uses normalized nearest-even rounding with an FMA remainder correction at ties.
Dequantized values round to FP16 before attention accumulation. Tail groups
contain zero padding; very small heads may have little or no memory saving.
The table is logical storage, excluding capacity rounding and temporary buffers,
not a measurement of total unified memory.

Only new rows are quantized. Growth copies prior packed bytes, and scales travel
with the codes during GPU beam gathering. Native prefill/decode fuse cache reads
and dequantization; supported token decoding does not unpack the complete cache.
Short prefill, attention-weight requests and generic fallbacks can unpack valid
rows on the GPU. Appending and reordering introduce no host transfers.

These formats are lossy. Independent primitive and tiny dense/MoE decoder tests
pass, including FP16 weights, cache growth, masks, tails and reordering.
A real MoE qualification checkpoint did **not** pass the unchanged real-model
logit/cache qualification gates for these formats. INT4 cache also materially
increases short-prompt perplexity. Neither primitive parity nor a faster cache
kernel establishes acceptable model quality. Validate the chosen format against
an independent source and representative prompts before considering deployment.
The download-free model tests use an independent fake-quantized Transformers
cache reference.

## Long-context decode specialization

Compact FP16 decoding with one query, aligned buffers and head depth 128 uses
vectorized Q/K/V loads for contexts of at least 1024 tokens. Four adjacent values
share each load; SIMD groups partition value accumulation, then merge FP32
partials. Separate INT8/INT5/INT4 kernels specialize code extraction and reuse a
scale across four values. Other depths, layouts and alignments retain the
generic kernels. The shared Whisper/Marian layout remains unchanged.

Sliding-window decoding skips fully masked key blocks and sizes its temporary
workspace to the active blocks. Historical cache storage is still retained;
this is scheduling and workspace reduction, not cache eviction. Stable FP32
maxima/denominators and the existing split-K merge are preserved. Tests cover
16,385 keys, GQA/MQA, all-masked rows and poisoned padding.

`CT2_MPS_DISABLE_VECTOR_CACHE=1` selects the retained generic kernel for isolated
comparison. An earlier scalar parallel-reduction prototype measured slower and
was removed. End-to-end gains must be measured separately from kernel timing.

## Validation

The native Metal tests compare attention against independent host references,
including stable softmax, causal and window masks, GQA/MQA, tails, cache growth
and beam reordering. Decoder tests compare logits, cached decoding and greedy
outputs against independent Transformers models without downloading checkpoints.

For offline model-level checks, set `CT2_MPS_LLM_MODEL` and
`CT2_MPS_LLM_SOURCE` to an existing converted model and its pinned source snapshot,
then run `CT2_TEST_MPS=1 python -m pytest python/tests/test_mps_llm_real.py`.
Keep correctness, timing and corpus-quality measurements separate. Passing
tiny fixtures does not qualify every checkpoint, precision or context length.

## Beam cache reordering benchmark

`CacheBeamReorderTest` exercises duplicated and reordered parent beams, poisoned
unused capacity, and subsequent appends at cache-growth boundaries. The optional
`benchmark_mps kv-beam-reorder` command compares generic gathering with live-prefix
gathering for Whisper-shaped FP16 caches. Set `CT2_MPS_BENCH_SAMPLES` to change the
sample count. Results include allocation, submission and GPU completion; they
are kernel measurements, not end-to-end model throughput. There are no timing
assertions in CI.
