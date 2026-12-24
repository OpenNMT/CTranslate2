#pragma once

#ifdef __APPLE__

#include "ctranslate2/types.h"
#include <stdexcept>

namespace ctranslate2 {
  class StorageView;

  namespace mps {
    void snake(const float* x, const float* alpha, float* y,
               dim_t size, dim_t channels, dim_t time);
    void convtranspose_pack(const float* x, float* y, dim_t channels, dim_t time,
                             dim_t start, dim_t count);
    void convtranspose_col2im(const float* columns, const float* bias, float* y,
                              dim_t channels, dim_t length, dim_t kernel, dim_t stride,
                              dim_t padding, dim_t dilation, dim_t start, dim_t count);

    void omnivoice_unmask(const float* logits, const int32_t* metadata, int32_t* ids,
                          dim_t batch, dim_t books, dim_t time, dim_t vocab,
                          int32_t mask_id, float guidance, float penalty, float temperature,
                          uint32_t step, int32_t* invalid_logits);

    void audio_embedding(DataType dtype, const int32_t* ids, const int32_t* mask,
                          const void* text, const void* audio, void* output,
                          dim_t batch, dim_t books, dim_t time, dim_t text_vocab,
                          dim_t audio_vocab, dim_t depth);

    void causal_depthwise_conv1d(const StorageView& input, const StorageView& weight,
                                 const StorageView* bias, StorageView& history,
                                 StorageView& output, bool apply_silu);

    void gated_delta_gates(StorageView& a, StorageView& b, const StorageView& neg_exp_a_log,
                           const StorageView& dt_bias);

    void gated_delta_net(const StorageView& query, const StorageView& key,
                         const StorageView& value, const StorageView& log_decay,
                         const StorageView& beta, StorageView& state, StorageView& output);

    enum class UnaryOp {
      EXP,
      LOG,
      COS,
      SIN,
      TANH,
      RELU,
      GELU,
      GELU_TANH,
      GELU_SIGMOID,
      SIGMOID,
      SWISH,
    };

    enum class BinaryOp {
      ADD,
      SUB,
      MUL,
      MAX,
      MIN,
    };

    void gemm(DataType dtype,
              bool transpose_a,
              bool transpose_b,
              dim_t m,
              dim_t n,
              dim_t k,
              float alpha,
              const void* a,
              dim_t lda,
              const void* b,
              dim_t ldb,
              float beta,
              void* c,
              dim_t ldc);

    // Returns true when the optimized FP16 Dense kernel handled the complete
    // GEMM epilogue. The activation value uses UnaryOp or -1 for none.
    bool gemm_with_epilogue(DataType dtype,
                            bool transpose_a,
                            bool transpose_b,
                            dim_t m,
                            dim_t n,
                            dim_t k,
                            float alpha,
                            const void* a,
                            dim_t lda,
                            const void* b,
                            dim_t ldb,
                            float beta,
                            void* c,
                            dim_t ldc,
                            const void* bias,
                            const void* residual,
                            int activation);

    void gemm_batch_strided(DataType dtype,
                            bool transpose_a,
                            bool transpose_b,
                            dim_t m,
                            dim_t n,
                            dim_t k,
                            float alpha,
                            const void* a,
                            dim_t lda,
                            dim_t stridea,
                            const void* b,
                            dim_t ldb,
                            dim_t strideb,
                            float beta,
                            void* c,
                            dim_t ldc,
                            dim_t stridec,
                            dim_t batch_size);

    void gemm_int8(bool transpose_a,
                   bool transpose_b,
                   dim_t m,
                   dim_t n,
                   dim_t k,
                   float alpha,
                   const int8_t* a,
                   dim_t lda,
                   const int8_t* b,
                   dim_t ldb,
                   float beta,
                   int32_t* c,
                   dim_t ldc);

    void gemm_int8_batch_strided(bool transpose_a,
                                 bool transpose_b,
                                 dim_t m,
                                 dim_t n,
                                 dim_t k,
                                 float alpha,
                                 const int8_t* a,
                                 dim_t lda,
                                 dim_t stridea,
                                 const int8_t* b,
                                 dim_t ldb,
                                 dim_t strideb,
                                 float beta,
                                 int32_t* c,
                                 dim_t ldc,
                                 dim_t stridec,
                                 dim_t batch_size);

    // Weight-only INT8 Dense for FP16 activations. Weights stay compressed in
    // device memory and are converted in registers, avoiding dynamic
    // activation quantization and the INT32 output tensor.
    bool gemm_weight_only_int8_with_epilogue(const void* a,
                                             const int8_t* b,
                                             const float* b_scales,
                                             dim_t b_scale_size,
                                             const void* bias,
                                             const void* residual,
                                             void* output,
                                             dim_t m,
                                             dim_t n,
                                             dim_t k,
                                             int activation);

    void dense_f16_fp32(const float* input, const float16_t* weight,
                         const float16_t* bias, const float* residual, float* output,
                         dim_t rows, dim_t columns, dim_t depth);

    void gemv(DataType dtype,
              bool transpose_a,
              bool transpose_b,
              dim_t m,
              dim_t k,
              float alpha,
              const void* a,
              dim_t lda,
              dim_t stridea,
              const void* b,
              dim_t ldb,
              dim_t strideb,
              float beta,
              void* c,
              dim_t ldc,
              dim_t stridec,
              dim_t batch_size);

    void gemv_row(DataType dtype,
                  bool transpose_a,
                  bool transpose_b,
                  dim_t n,
                  dim_t k,
                  float alpha,
                  const void* a,
                  dim_t lda,
                  dim_t stridea,
                  const void* b,
                  dim_t ldb,
                  dim_t strideb,
                  float beta,
                  void* c,
                  dim_t ldc,
                  dim_t stridec,
                  dim_t batch_size,
                  const void* bias = nullptr,
                  const void* residual = nullptr,
                  int activation = -1);

    bool supports_gemm_type(DataType dtype);
    void gemm_f16_f32_output(const float16_t* input, const float16_t* weight,
                              const float16_t* bias, float* output,
                              dim_t rows, dim_t columns, dim_t depth);

    // Drops cached output-major weight metadata before the backing allocation
    // is released. The argument is the opaque MTLBuffer returned by utils.
    void invalidate_packed_weight_cache(void* metal_buffer);

    void fill(DataType dtype, const void* value, void* y, dim_t size);
    void indexed_fill(DataType dtype,
                      const void* value,
                      void* y,
                      const int32_t* indices,
                      dim_t size);
    void penalize_previous_tokens(DataType dtype,
                                  void* scores,
                                  const void* previous_scores,
                                  const int32_t* previous_ids,
                                  float penalty,
                                  dim_t batch_size,
                                  dim_t length,
                                  dim_t vocabulary_size);
    void mask_attention_window(DataType dtype, void* scores, const int32_t* lengths, dim_t rows,
                                dim_t queries, dim_t keys, dim_t offset, dim_t window);

    void timestamp_rules(DataType dtype, void* logits, const int32_t* rules,
                          dim_t batch_size, dim_t vocabulary_size,
                          dim_t timestamp_begin, dim_t timestamp_end, float mask_value);

    void prepare_length_mask(const int32_t* lengths,
                             dim_t batch_size,
                             dim_t num_heads,
                             dim_t num_queries,
                             bool mask_future,
                             bool multi_query,
                             int32_t* mask);
    void unary(DataType dtype, UnaryOp op, const void* x, void* y, dim_t size);
    void binary(DataType dtype, BinaryOp op, const void* a, const void* b, void* c, dim_t size);
    void scalar(DataType dtype, BinaryOp op, float a, const void* x, void* y, dim_t size);

    void quantize(DataType dtype,
                  const void* input,
                  int8_t* output,
                  float* scales,
                  dim_t batch_size,
                  dim_t depth,
                  bool round_before_cast);

    void dequantize(DataType dtype,
                    const int8_t* input,
                    const float* scales,
                    void* output,
                    dim_t batch_size,
                    dim_t depth);

    void dequantize_gemm_output(DataType dtype,
                                const int32_t* input,
                                const float* a_scales,
                                dim_t a_scale_size,
                                const float* b_scales,
                                dim_t b_scale_size,
                                bool transpose_a,
                                bool transpose_b,
                                const void* bias,
                                void* output,
                                dim_t batch_size,
                                dim_t depth,
                                int activation);

    void gather(DataType dtype,
                const void* data,
                const int32_t* indices,
                void* output,
                dim_t copy_size,
                dim_t batch_stride,
                dim_t num_indices,
                dim_t num_indices_per_batch);

    // Concatenates two contiguous tensors along one logical axis in a single
    // dispatch. a_block_size and b_block_size include the dimensions at and
    // after that axis; outer_size is the product of dimensions before it.
    void concat2(DataType dtype,
                 const void* a,
                 dim_t a_block_size,
                 const void* b,
                 dim_t b_block_size,
                 void* output,
                 dim_t outer_size);

    void split2(DataType dtype,
                const void* input,
                void* a,
                dim_t a_block_size,
                void* b,
                dim_t b_block_size,
                dim_t outer_size);

    void split4(const StorageView& input, StorageView& a, StorageView& b,
                StorageView& c, StorageView& d, dim_t outer_size);

    void split3(DataType dtype,
                const void* input,
                void* a,
                dim_t a_block_size,
                void* b,
                dim_t b_block_size,
                void* c,
                dim_t c_block_size,
                dim_t outer_size);

    void tile(DataType dtype,
              const void* input,
              void* output,
              dim_t outer_size,
              dim_t inner_size,
              dim_t num_tiles);

    void bias_add(DataType dtype,
                  const void* bias,
                  const void* value,
                  const void* residual,
                  void* output,
                  dim_t bias_size,
                  dim_t value_size,
                  dim_t block,
                  int activation);

    void batch_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t a_size,
                         dim_t b_size);

    void depth_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t a_size,
                         dim_t b_size);

    void block_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t block,
                         dim_t a_size,
                         dim_t b_size);

    void transpose_2d(DataType dtype, const void* a, dim_t rows, dim_t cols, void* b);
    void transpose_3d(DataType dtype, const void* a, const dim_t* dims, const dim_t* perm, void* b);
    void transpose_4d(DataType dtype, const void* a, const dim_t* dims, const dim_t* perm, void* b);

    void softmax(DataType dtype,
                 const void* input,
                 const int32_t* lengths,
                 void* output,
                 dim_t batch_size,
                 dim_t depth,
                 bool log);

    void mask_merged_attention(DataType dtype, void* scores,
                               const int32_t* self_lengths,
                               const int32_t* memory_lengths, dim_t rows,
                               dim_t self_size, dim_t memory_size,
                               dim_t query_size, dim_t offset, dim_t window,
                               dim_t right_window);

    // Computes softmax(scale * Q * K^T) * V for contiguous FP16 attention
    // matrices. Returns false when the shape is outside the specialized
    // decoder path so callers can use the generic operators.
    // Capability only: dispatch also checks shapes, aliases and the disable flag.
    bool supports_tiled_attention(DataType dtype, dim_t depth);

    // Contiguous BHTD FP32/FP16 attention with optional BHT prefix lengths.
    // Uses FP32 online softmax without materializing the attention matrix.
    bool tiled_attention(DataType dtype, const void* queries, const void* keys,
                         const void* values, const int32_t* lengths, void* output,
                         dim_t matrix_batch, dim_t queries_length, dim_t keys_length,
                         dim_t depth, float scale);

    bool fused_attention(DataType dtype,
                         const void* queries,
                         const void* keys,
                         const void* values,
                         const int32_t* lengths,
                         void* output,
                         dim_t batch_size,
                         dim_t query_length,
                         dim_t key_length,
                         dim_t depth,
                         float scale,
                         dim_t interleaved_num_heads = 0);

    // Reorder live positions only, retaining the [B,capacity,Hkv,D] layout.
    void gather_compact_kv(const StorageView& input, const StorageView& indices,
                           dim_t valid, StorageView& output);
    // Swap the reordered cache into input, retaining its old buffer in scratch.
    void gather_compact_kv_inplace(StorageView& input, const StorageView& indices,
                                   dim_t valid, StorageView& scratch);

    // Compact cache layout [B,capacity,Hkv,D]. Copy old valid rows only on
    // growth; ordinary decoding writes the new rows in place.
    void append_compact_kv(const void* keys, const void* values,
                           const void* old_keys, const void* old_values,
                           void* cached_keys, void* cached_values,
                           dim_t batch, dim_t queries, dim_t heads, dim_t depth,
                           dim_t offset, dim_t old_capacity, dim_t capacity,
                           bool copy_past);

    inline dim_t packed_kv_row_bytes(dim_t depth, unsigned bits) {
      if (depth <= 0 || depth > 256 || (bits != 4 && bits != 5 && bits != 8))
        throw std::invalid_argument("invalid quantized KV cache format");
      return ((depth + 31) / 32) * (4 + 4 * bits);
    }
    void append_quantized_kv(const void* keys, const void* values,
                             const void* old_keys, const void* old_values,
                             void* cached_keys, void* cached_values,
                             dim_t batch, dim_t queries, dim_t heads,
                             dim_t depth, dim_t offset, dim_t old_capacity,
                             dim_t capacity, bool copy_past, unsigned bits);
    void unpack_quantized_kv(const void* input, void* output, dim_t batch,
                             dim_t tokens, dim_t heads, dim_t depth,
                             dim_t capacity, unsigned bits);

    // Split-K decode/small-query online-softmax attention. Workspace, when needed,
    // contains B*Hq*Q*ceil(K/256)*(D+2) floats, never a Q-by-K matrix.
    bool flash_decode(DataType dtype, const void* queries, const void* keys,
                      const void* values, const int32_t* lengths, void* output,
                      float* workspace, size_t workspace_floats, dim_t batch,
                      dim_t heads, dim_t kv_heads, dim_t keys_length,
                      dim_t capacity, dim_t depth, float scale, dim_t offset,
                      dim_t window = 0, bool causal = true,
                      dim_t query_length = 1, bool kv_interleaved = true,
                      bool queries_interleaved = true, unsigned cache_bits = 0);

    void mask_flash_scores(DataType dtype, void* scores, const int32_t* lengths,
                           int32_t* bounds, dim_t rows, dim_t heads, dim_t queries, dim_t keys,
                           dim_t offset, dim_t window, bool causal, bool interleaved_lengths = false);

    // FP32 router TopK, sorted by decreasing score and then increasing expert
    // index, followed by softmax over the selected experts. Entirely on GPU.
    void moe_topk(const float* logits, int32_t* indices, float* weights,
                  dim_t rows, dim_t experts, dim_t k, bool normalize_selected = true);

    bool moe_use_gemv(dim_t rows);
    bool flash_prefill(DataType dtype, const void* queries, const void* keys,
                       const void* values, const int32_t* lengths, void* output,
                       dim_t batch, dim_t heads, dim_t kv_heads,
                       dim_t queries_length, dim_t keys_length, dim_t capacity,
                       dim_t depth, float scale, dim_t offset, dim_t window,
                       bool causal, bool interleaved_lengths,
                       unsigned cache_bits = 0);
    void gemm_int4_f32(const float* input, const int8_t* weight, const float* scales,
                       const float16_t* bias, float* output,
                       dim_t rows, dim_t columns, dim_t depth);
    void gemm_int4(const float16_t* input, const int8_t* weight, const float* scales,
                   const float16_t* bias, float16_t* output,
                   dim_t rows, dim_t columns, dim_t depth);
    void moe_add_shared(DataType dtype, const void* shared, const void* gates,
                        void* output, dim_t rows, dim_t hidden);
    void moe_router(DataType dtype, const void* input, const float* router,
                    float* logits, dim_t rows, dim_t experts, dim_t hidden);
    void moe_dispatch_plan(const int32_t* ids, int32_t* offsets, int32_t* permutation,
                           int32_t* inverse, int32_t* indirect, dim_t rows, dim_t experts,
                           dim_t topk, dim_t hidden, dim_t intermediate, bool decode,
                           bool wide = false, bool force_generic = false);
    void moe_expert_project(DataType dtype, const void* input, const void* gate,
                            const void* up, void* output, const int32_t* offsets,
                            const int32_t* permutation, const int32_t* indirect,
                            dim_t rows, dim_t experts, dim_t expert, dim_t topk,
                            dim_t n, dim_t k, bool gated, bool decode, bool wide = false,
                            const float* gate_scale = nullptr, const float* up_scale = nullptr);
    void moe_aggregate(DataType dtype, const void* expert_output, const int32_t* inverse,
                       const int32_t* ids, const float* weights, void* output,
                       dim_t rows, dim_t experts, dim_t topk, dim_t hidden);

    void mean(DataType dtype,
              const void* input,
              void* output,
              dim_t outer_size,
              dim_t axis_size,
              dim_t inner_size,
              bool get_sum);

    void layer_norm(DataType dtype,
                    const void* input,
                    const void* gamma,
                    const void* beta,
                    void* output,
                    dim_t outer_size,
                    dim_t axis_size,
                    dim_t inner_size,
                    float epsilon);

    // Applies the FP16 dense post-norm epilogue in one dispatch. The input is
    // first rounded after bias and residual addition, matching the established
    // BiasAdd -> LayerNorm path. Returns false for unsupported layouts.
    bool fused_bias_residual_layer_norm(DataType dtype,
                                        const void* input,
                                        const void* bias,
                                        const void* residual,
                                        const void* gamma,
                                        const void* beta,
                                        void* output,
                                        dim_t rows,
                                        dim_t depth,
                                        float epsilon);

    // Fuses per-beam log-softmax, previous beam-score addition, and the
    // cross-beam TopK used by deterministic beam search. Returns false when
    // the shape or dtype is outside the specialized path.
    bool fused_beam_search_topk(DataType dtype,
                                const void* logits,
                                const void* beam_scores,
                                void* values,
                                int32_t* indices,
                                dim_t batch_size,
                                dim_t beam_size,
                                dim_t vocabulary_size,
                                dim_t k);

    void rms_norm(DataType dtype,
                  const void* input,
                  const void* gamma,
                  void* output,
                  dim_t batch_size,
                  dim_t depth,
                  float epsilon,
                  bool use_residual,
                  bool round_before_scale = false);

    void rotary(DataType dtype,
                const void* input,
                const void* sin,
                const void* cos,
                void* output,
                dim_t batch_size,
                dim_t max_time,
                dim_t ndims,
                dim_t depth,
                bool interleave,
                bool round_products = false,
                dim_t interleaved_heads = 1);

    void im2col_conv1d(DataType dtype,
                       const void* input,
                       void* output,
                       dim_t batch_size,
                       dim_t groups,
                       dim_t input_length,
                       dim_t kernel_size,
                       dim_t stride,
                       dim_t padding,
                       dim_t dilation,
                       dim_t output_length,
                       dim_t k,
                       dim_t in_batch_stride,
                       dim_t in_group_stride);

    void median_filter(DataType dtype,
                       const void* input,
                       void* output,
                       dim_t rows,
                       dim_t depth,
                       dim_t width);

    void pad1d(const float* input,
               float* output,
               dim_t rows,
               dim_t length,
               dim_t left,
               dim_t right);

    void top_p_mask(DataType dtype,
                    const void* input,
                    const void* probabilities,
                    void* output,
                    dim_t batch_size,
                    dim_t depth,
                    float probability,
                    float mask_value);

    dim_t max_top_p_classes();

    void multinomial(DataType dtype,
                     const void* probabilities,
                     int32_t* output,
                     dim_t batch_size,
                     dim_t depth,
                     dim_t sample_size);

    void gumbel_noise(DataType dtype,
                      const void* input,
                      void* output,
                      dim_t size);

    void alibi_add(DataType dtype,
                   const void* input,
                   const void* alibi,
                   void* output,
                   dim_t batch_size,
                   dim_t num_heads,
                   dim_t query_length,
                   dim_t key_length,
                   dim_t cached_key_length,
                   dim_t alibi_offset);

    bool supports_topk(DataType dtype, dim_t k);

    void topk(DataType dtype,
              const void* input,
              void* values,
              int32_t* indices,
              dim_t batch_size,
              dim_t depth,
              dim_t k);

  }
}

#endif
