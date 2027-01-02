#include "ctranslate2/layers/attention.h"
#include "layers/attention_utils.h"
#include "ctranslate2/ops/split.h"
#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/rms_norm.h"
#include "ctranslate2/utils.h"


#include <algorithm>
#include <cmath>
#include <numeric>
#include <cstdint>
#include <stdexcept>

#include "dispatch.h"
#include "cpu/parallel.h"
#include "env.h"

#ifdef CT2_WITH_CUDA
#  include "cuda/utils.h"
#endif

namespace ctranslate2 {
  namespace layers {

    StorageView make_relative_positions(dim_t queries_length,
                                        dim_t keys_length,
                                        dim_t max_position) {
      StorageView positions({queries_length, keys_length}, DataType::INT32);
      auto* positions_data = positions.data<int32_t>();

      const dim_t offset = keys_length - queries_length;

      for (dim_t i = 0; i < queries_length; ++i) {
        auto* row = positions_data + i * keys_length;
        for (dim_t j = 0; j < keys_length; ++j) {
          row[j] = std::min(std::max(j - (i + offset), -max_position), max_position) + max_position;
        }
      }

      return positions;
    }

    StorageView make_asymmetric_relative_positions(dim_t queries_length,
                                                  dim_t keys_length,
                                                  dim_t left_max_position,
                                                  dim_t right_max_position) {
      StorageView positions({queries_length, keys_length}, DataType::INT32);
      auto* positions_data = positions.data<int32_t>();

      for (dim_t i = 0; i < queries_length; ++i) {
        auto* row = positions_data + i * keys_length;
        for (dim_t j = 0; j < keys_length; ++j) {
          row[j] = std::max(std::min(j - i, right_max_position), -left_max_position) + left_max_position;
        }
      }

      return positions;
    }

    static StorageView get_relative_position_bucket(bool bidirectional,
                                                    dim_t query_length,
                                                    dim_t key_length,
                                                    dim_t num_buckets,
                                                    dim_t max_distance,
                                                    dim_t query_offset = 0) {
      StorageView relative_buckets({query_length, key_length}, DataType::INT32);
      int32_t* relative_buckets_data = relative_buckets.data<int32_t>();

      if (bidirectional)
        num_buckets /= 2;

      const dim_t max_exact = num_buckets / 2;
      const float log_max_distance_over_max_exact = std::log(float(max_distance) / float(max_exact));

      cpu::parallel_for(0, query_length * key_length, 8, [&](const dim_t begin, const dim_t end) {
        for (dim_t flat_index = begin; flat_index < end; ++flat_index) {
          const dim_t i = flat_index / key_length;
          const dim_t j = flat_index % key_length;

          int32_t relative_position = j - (i + query_offset);
          int32_t relative_bucket = 0;

          if (bidirectional) {
            if (relative_position > 0)
              relative_bucket += num_buckets;
            else
              relative_position = std::abs(relative_position);
          } else {
            relative_position = -std::min(relative_position, 0);
          }

          const bool is_small = relative_position < max_exact;

          if (!is_small) {
            relative_position = std::min(
              int32_t(float(max_exact)
                      + std::log(float(relative_position) / float(max_exact))
                      / log_max_distance_over_max_exact
                      * float(num_buckets - max_exact)),
              int32_t(num_buckets - 1));
          }

          relative_bucket += relative_position;
          relative_buckets_data[flat_index] = relative_bucket;
        }
      });

      return relative_buckets;
    }

    static StorageView compute_relative_bias(const StorageView& relative_attention_bias,
                                             dim_t query_length,
                                             dim_t key_length,
                                             dim_t max_distance,
                                             bool is_decoder,
                                             dim_t query_offset = 0) {
      const Device device = relative_attention_bias.device();
      const DataType dtype = relative_attention_bias.dtype();
      const dim_t num_buckets = relative_attention_bias.dim(0);

      StorageView relative_attention_bucket = get_relative_position_bucket(!is_decoder,
                                                                           query_length,
                                                                           key_length,
                                                                           num_buckets,
                                                                           max_distance,
                                                                           query_offset);

      StorageView values(dtype, device);
      ops::Gather()(relative_attention_bias, relative_attention_bucket.to(device), values);

      StorageView values_t(dtype, device);
      ops::Transpose({2, 0, 1})(values, values_t);

      return values_t;
    }

    static void matmul_with_relative_representations(const ops::MatMul& matmul_op,
                                                     const StorageView& a,
                                                     const StorageView& b,
                                                     StorageView& c) {
      const Device device = a.device();
      const DataType dtype = a.dtype();
      const dim_t batch = a.dim(0);
      const dim_t head = a.dim(1);
      const dim_t time = a.dim(2);

      StorageView a_t(dtype, device);
      ops::Transpose({2, 0, 1, 3})(a, a_t);
      a_t.reshape({time, batch * head, -1});

      StorageView c_t(dtype, device);
      matmul_op(a_t, b, c_t);
      c_t.reshape({time, batch, head, -1});
      ops::Transpose({1, 2, 0, 3})(c_t, c);
    }

    static void add_relative_representations(const StorageView& queries,
                                             const StorageView& relative_positions,
                                             const StorageView& relative_values,
                                             const ops::MatMul& matmul_op,
                                             StorageView& dot) {
      const Device device = queries.device();
      const DataType dtype = queries.dtype();

      StorageView relative_representations(dtype, device);
      ops::Gather()(relative_values, relative_positions, relative_representations);

      StorageView dot_relative(dtype, device);
      matmul_with_relative_representations(matmul_op,
                                           queries,
                                           relative_representations,
                                           dot_relative);
      ops::Add()(dot_relative, dot, dot);
    }

    static const ops::Transpose transpose_op({0, 2, 1, 3});

    static inline void save_attention(StorageView& attention, StorageView weights, dim_t beam_size) {
      if (beam_size == 1)
        attention = std::move(weights);
      else {
        if (attention.dtype() != weights.dtype())
          attention = StorageView(weights.dtype(), weights.device());
        transpose_op(weights, attention);
        attention.reshape({-1, weights.dim(1), 1, weights.dim(-1)});
      }
    }

    static const StorageView& as_dtype(const StorageView& input,
                                       DataType dtype,
                                       StorageView& converted) {
      if (input.dtype() == dtype)
        return input;
      converted = input.to(dtype);
      return converted;
    }

    // Appends x to the time dimension (the second to last) of a cache that holds length steps. The
    // dimension of the cache includes free space, so that most calls only copy x.
    static void append_to_cpu_cache(StorageView& cache, const StorageView& x, const dim_t length) {
      const dim_t depth = x.dim(-1);
      const dim_t new_steps = x.dim(-2);
      const dim_t new_length = length + new_steps;
      dim_t capacity = cache.dim(-2);
      if (length > capacity)
        throw std::invalid_argument("The attention cache holds " + std::to_string(capacity)
                                    + " steps but " + std::to_string(length) + " are expected");

      const dim_t num_blocks = x.size() / (new_steps * depth);
      const auto copy_steps = [&](const StorageView& src, dim_t src_stride, dim_t dst_offset, dim_t steps) {
        const auto* src_data = src.data<float>();
        auto* dst_data = cache.data<float>() + dst_offset * depth;
        const dim_t grain_size = cpu::get_minimum_batch_copies_per_thread<float>(steps * depth);
        cpu::parallel_for(0, num_blocks, grain_size, [&](dim_t begin, dim_t end) {
          for (dim_t i = begin; i < end; ++i)
            primitives<Device::CPU>::copy(src_data + i * src_stride * depth,
                                          dst_data + i * capacity * depth,
                                          steps * depth);
        });
      };

      if (new_length > capacity) {
        const dim_t previous_capacity = capacity;
        capacity = new_length + std::max(new_length / 8, dim_t(8));
        const StorageView previous = std::move(cache);
        Shape shape = x.shape();
        shape[shape.size() - 2] = capacity;
        cache = StorageView(std::move(shape), x.dtype(), x.device());
        copy_steps(previous, previous_capacity, 0, length);
      }

      copy_steps(x, new_steps, length, new_steps);
    }

    // Multiplies a by the first length steps of the keys (transposed) or values on the CPU. With
    // grouped-query attention, each matrix in b is used by several consecutive matrices in a.
    static void matmul_cpu_cache(const StorageView& a,
                                 const StorageView& b,
                                 const dim_t length,
                                 const bool transpose_b,
                                 const float alpha,
                                 StorageView& c) {
      PROFILE("MatMul");
      const dim_t m = a.dim(-2);
      const dim_t k = a.dim(-1);
      const dim_t depth = b.dim(-1);
      const dim_t n = transpose_b ? length : depth;
      const dim_t stride_b = b.dim(-2) * depth;
      const dim_t num_groups = b.size() / stride_b;
      const dim_t group_size = a.size() / (m * k * num_groups);

      Shape output_shape = a.shape();
      output_shape.back() = n;
      c.resize(std::move(output_shape));

      const auto* a_data = a.data<float>();
      const auto* b_data = b.data<float>();
      auto* c_data = c.data<float>();

      // The matrices in a that share a matrix in b are multiplied as one matrix, unless this would
      // leave some threads without work.
      const dim_t num_threads = cpu::get_num_threads();
      const dim_t num_parts = std::min(group_size, (num_threads + num_groups - 1) / num_groups);
      if (num_parts == 1) {
        const dim_t rows = group_size * m;
        primitives<Device::CPU>::gemm_batch_strided(false, transpose_b,
                                                    rows, n, k,
                                                    alpha,
                                                    a_data, k, rows * k,
                                                    b_data, depth, stride_b,
                                                    0.f,
                                                    c_data, n, rows * n,
                                                    num_groups);
        return;
      }

      cpu::parallel_for(0, num_groups * num_parts, 1, [&](dim_t begin, dim_t end) {
        for (dim_t i = begin; i < end; ++i) {
          const dim_t group = i / num_parts;
          const dim_t part = i % num_parts;
          const dim_t first = group * group_size + group_size * part / num_parts;
          const dim_t last = group * group_size + group_size * (part + 1) / num_parts;
          primitives<Device::CPU>::gemm(/*a_is_packed=*/false, /*b_is_packed=*/false,
                                        false, transpose_b,
                                        (last - first) * m, n, k,
                                        alpha,
                                        a_data + first * m * k, k,
                                        b_data + group * stride_b, depth,
                                        0.f,
                                        c_data + first * m * n, n);
        }
      });
    }

    void dot_product_attention(const StorageView& queries,
                               const StorageView& keys,
                               const StorageView& values,
                               const StorageView* values_lengths,
                               const StorageView* relative_position_keys,
                               const StorageView* relative_asymmetric_position_keys,
                               const StorageView* relative_position_values,
                               const StorageView* relative_attention_bias,
                               dim_t relative_left_max_position,
                               dim_t relative_right_max_position,
                               dim_t maximum_relative_position,
                               StorageView& output,
                               StorageView* attention,
                               bool return_normalized_attention,
                               float queries_scale,
                               bool is_decoder,
                               bool with_cache,
                               dim_t beam_size,
                               Alibi* alibi,
                               StorageView* position_bias,
                               bool interleaved_queries,
                               dim_t window, dim_t offset,
                               float attn_logit_softcapping,
                               dim_t bidirectional_window,
                               bool allow_tiled_attention,
                               dim_t key_length) {
      PROFILE("dot_product_attention");

      // Cached keys and values can include free space after the first key_length steps.
      if (key_length < 0)
        key_length = keys.dim(-2);
      const bool use_cpu_cache = (keys.device() == Device::CPU
                                  && (key_length != keys.dim(-2)
                                      || (keys.rank() == 4 && keys.dim(1) != queries.dim(1))));

      if (!window && !attn_logit_softcapping && !bidirectional_window
          && !relative_position_keys
          && !relative_asymmetric_position_keys
          && !relative_position_values
          && !relative_attention_bias
          && !alibi
          && !attention
          && ops::FusedAttention(allow_tiled_attention)(queries,
                                   keys,
                                   values,
                                   values_lengths,
                                   queries_scale,
                                   interleaved_queries,
                                   output))
        return;

      // The interleaved layout is only selected for the fused MPS path. Keep a
      // correct generic fallback if a future model shape falls outside the
      // specialized kernel's limits.
      if (interleaved_queries) {
        StorageView standard_queries(queries.dtype(), queries.device());
        StorageView standard_output(queries.dtype(), queries.device());
        transpose_op(queries, standard_queries);
        dot_product_attention(standard_queries,
                              keys,
                              values,
                              values_lengths,
                              relative_position_keys,
                              relative_asymmetric_position_keys,
                              relative_position_values,
                              relative_attention_bias,
                              relative_left_max_position,
                              relative_right_max_position,
                              maximum_relative_position,
                              standard_output,
                              attention,
                              return_normalized_attention,
                              queries_scale,
                              is_decoder,
                              with_cache,
                              beam_size,
                              alibi,
                              position_bias,
                              false, window, offset, attn_logit_softcapping,
                              bidirectional_window, allow_tiled_attention, key_length);
        transpose_op(standard_output, output);
        return;
      }

      std::unique_ptr<const StorageView> relative_positions;
      if (relative_position_keys || relative_position_values || relative_asymmetric_position_keys) {
        const dim_t query_length = queries.dim(2);
        if (relative_asymmetric_position_keys)
          relative_positions = std::make_unique<StorageView>(
            make_asymmetric_relative_positions(query_length,
                                    key_length,
                                    relative_left_max_position,
                                    relative_right_max_position).to(queries.device()));
        else relative_positions = std::make_unique<StorageView>(
               make_relative_positions(query_length,
                                       key_length,
                                       maximum_relative_position).to(queries.device()));
      }

      // Keep alignment scores in FP32 until after softmax: low-precision rounding can
      // turn large, distinct scores into equal probabilities.
      const bool fp32_scores = attention && queries.device() == Device::CUDA
        && (queries.dtype() == DataType::FLOAT16 || queries.dtype() == DataType::BFLOAT16);
      StorageView float_scores(DataType::FLOAT32, queries.device());
      StorageView& scores = fp32_scores ? float_scores : output;
      {
#ifdef CT2_WITH_CUDA
        // Accumulate attention scores in FP32: the unscaled dot product can
        // overflow FP16 even when the scaled score is representable.
        const cuda::UseTrueFp16GemmInScope use_true_fp16_gemm(false);
#endif
        const ops::MatMul keys_matmul(/*trans_a=*/false, /*trans_b=*/true, queries_scale);
        StorageView converted_queries, converted_keys, converted_rel_keys, converted_asym_keys;
        const StorageView& score_queries = as_dtype(queries, scores.dtype(), converted_queries);
        if (use_cpu_cache)
          matmul_cpu_cache(score_queries, keys, key_length, /*transpose_b=*/true, queries_scale, scores);
        else
          keys_matmul(score_queries, as_dtype(keys, scores.dtype(), converted_keys), scores);
        if (relative_position_keys)
          add_relative_representations(score_queries,
                                       *relative_positions,
                                       as_dtype(*relative_position_keys, scores.dtype(), converted_rel_keys),
                                       keys_matmul,
                                       scores);

        if (relative_asymmetric_position_keys)
          add_relative_representations(score_queries,
                                       *relative_positions,
                                       as_dtype(*relative_asymmetric_position_keys, scores.dtype(), converted_asym_keys),
                                       keys_matmul,
                                       scores);
      }
      if (attn_logit_softcapping) {
        // Cap before masking: tanh(-inf) would make masked keys visible again.
        ops::Mul()(scores, StorageView(1.f / attn_logit_softcapping).to(scores.dtype()), scores);
        ops::Tanh()(scores, scores);
        ops::Mul()(scores, StorageView(attn_logit_softcapping).to(scores.dtype()), scores);
      }
      if (relative_attention_bias) {
        StorageView local_position_bias(scores.dtype(), scores.device());

        if (!position_bias)
          position_bias = &local_position_bias;

        if (position_bias->empty()) {
          const dim_t query_length = queries.dim(2);
          *position_bias = compute_relative_bias(*relative_attention_bias,
                                                 query_length,
                                                 key_length,
                                                 maximum_relative_position,
                                                 is_decoder,
                                                 with_cache ? key_length - 1 : 0);
        }
        StorageView* position_bias_per_gpu = position_bias;
        StorageView position_bias_tmp(position_bias->dtype(), position_bias->device());
        if (ScopedMPISetter::getCurRank() != 0) {
          const dim_t num_head_per_gpu = SAFE_DIVIDE(position_bias->dim(0), ScopedMPISetter::getNRanks());
          ops::Slide slide_ops(0, num_head_per_gpu * ScopedMPISetter::getCurRank(),
                               num_head_per_gpu, true);
          slide_ops(*position_bias, position_bias_tmp);
          position_bias_per_gpu = &position_bias_tmp;
        }

        StorageView converted_bias;
        const StorageView& score_bias = as_dtype(*position_bias_per_gpu, scores.dtype(), converted_bias);
        DEVICE_AND_TYPE_DISPATCH(scores.device(), scores.dtype(),
                                 primitives<D>::add_batch_broadcast(score_bias.data<T>(),
                                                                    scores.data<T>(),
                                                                    score_bias.size(),
                                                                    scores.size()));
      }

      if (bidirectional_window) {
        DEVICE_AND_FLOAT_DISPATCH(
            "BidirectionalAttentionMask", scores.device(), scores.dtype(),
            (primitives<D>::mask_merged_attention(
                scores.data<T>(),
                values_lengths ? values_lengths->data<int32_t>() : nullptr,
                nullptr, scores.size() / scores.dim(-1), scores.dim(-1), 0,
                queries.dim(2), 0, (bidirectional_window + 1) / 2,
                bidirectional_window / 2 + 1)));
      }

      if (alibi)
        alibi->apply(scores, queries_scale);

      if (window) {
        DEVICE_AND_FLOAT_DISPATCH(
          "AttentionWindow", scores.device(), scores.dtype(),
          (primitives<D>::mask_attention_window(scores.data<T>(),
             values_lengths ? values_lengths->data<int32_t>() : nullptr,
             scores.size() / scores.dim(-1), queries.dim(2), scores.dim(-1), offset, window)));
      }

      StorageView attn(scores.dtype(), scores.device());
      if (attention && !return_normalized_attention) {
        ops::SoftMax()(scores, values_lengths, attn);
        if (fp32_scores)
          scores = scores.to(values.dtype());
        save_attention(*attention, std::move(scores), beam_size);
      } else {
        attn = std::move(scores);
        ops::SoftMax()(attn, values_lengths, attn);
      }

      if (fp32_scores)
        attn = attn.to(values.dtype());

      const ops::MatMul values_matmul;
      if (use_cpu_cache)
        matmul_cpu_cache(attn, values, key_length, /*transpose_b=*/false, 1, output);
      else
        values_matmul(attn, values, output);
      if (relative_position_values)
        add_relative_representations(attn,
                                     *relative_positions,
                                     *relative_position_values,
                                     values_matmul,
                                     output);

      if (attention && return_normalized_attention)
        save_attention(*attention, std::move(attn), beam_size);
    }



    static void replicate_heads(StorageView& x, dim_t repeats) {
      x.expand_dims(2);
      ops::Tile(2, repeats)(x);
      x.reshape({x.dim(0), x.dim(1) * x.dim(2), x.dim(3), x.dim(4)});
    }

    static bool prefer_tiled_attention(const models::Model& model, DataType dtype, dim_t head_dim) {
#if defined(CT2_WITH_CUDA) && defined(CT2_WITH_FLASH_ATTN)
      if (model.device() == Device::CUDA
          && model.config.is_object() && model.config.value("model_type", "") == "omnivoice"
          && (dtype == DataType::FLOAT16 || dtype == DataType::BFLOAT16)
          && head_dim == 128 && cuda::get_device_properties(model.device_index()).major >= 8)
        return read_bool_from_env("CT2_OMNIVOICE_FUSED_ATTENTION", true);
#endif
      return model.device() == Device::MPS
        && dtype == DataType::FLOAT16
        && model.config.is_object() && model.config.value("model_type", "") == "omnivoice";
    }

    MultiHeadAttention::MultiHeadAttention(const models::Model& model,
                                           const std::string& scope,
                                           dim_t num_heads,
                                           bool self_attention,
                                           bool pre_norm,
                                           bool is_decoder,
                                           Alibi* alibi)
      : AttentionLayer(model, scope, num_heads, self_attention, pre_norm, is_decoder, alibi, false)
      , _relative_attention_bias(model.get_variable_if_exists(scope + "/relative_attention_bias"))
      , _relative_position_keys(model.get_variable_if_exists(scope + "/relative_position_keys"))
      , _relative_asymmetric_position_keys(model.get_variable_if_exists(scope + "/relative_asymmetric_position_keys"))
      , _relative_position_values(model.get_variable_if_exists(scope + "/relative_position_values"))
      , _absolute_window(model.get_flag_with_default(scope + "/absolute_window", false))
      , _attn_logit_softcapping(model.get_attribute_with_default<float>(
                                 scope + "/attn_logit_softcapping", 0.f))
      , _prefer_tiled_attention(prefer_tiled_attention(model, _linear[0].output_type(), _d_head))
      , _output_gate(model.get_flag_with_default(scope + "/output_gate", false))
      , _merge_time_and_head_dims(_multi_query
                                  && !_prefer_tiled_attention
                                  && !_absolute_window
                                  && !_relative_attention_bias
                                  && !_relative_position_keys
                                  && !_relative_position_values)
      ,_cache_time_dim(_merge_time_and_head_dims ? 1 : 2)
      , _q_norm(build_optional_layer<LayerNorm>(model, scope + "/q_norm"))
      , _k_norm(build_optional_layer<LayerNorm>(model, scope + "/k_norm"))
      , _v_norm(build_optional_layer<LayerNorm>(model, scope + "/v_norm"))
      , _memory_kv((model.get_variable_if_exists(scope + "/memory_kv/weight")
                    || model.get_variable_if_exists(scope + "/memory_kv/weight_packed"))
                     ? std::make_unique<const Dense>(model, scope + "/memory_kv")
                     : nullptr)
      , _bidirectional_window(
          !is_decoder && self_attention
              && (model.get_variable_if_exists("decoder/layer_0/self_attention/memory_kv/weight")
                  || model.get_variable_if_exists("decoder/layer_0/self_attention/memory_kv/weight_packed"))
            ? _sliding_window
            : 0)
    {
      if (!std::isfinite(_attn_logit_softcapping) || _attn_logit_softcapping < 0
          || (_absolute_window && _sliding_window < 0))
        throw std::invalid_argument("Invalid attention softcap or sliding window");
      if (_output_gate && (!_self_attention || _num_heads_kv >= _num_heads))
        throw std::invalid_argument("Attention output gate requires grouped-query self-attention");
      if (_relative_position_keys)
        _maximum_relative_position = (_relative_position_keys->dim(0) - 1) / 2;
      else if (_relative_asymmetric_position_keys) {
        _relative_left_max_position = model.get_attribute<int32_t>(
          scope + "/relative_left_max_position");
        _relative_right_max_position = model.get_attribute<int32_t>(
          scope + "/relative_right_max_position");
      }
      else if (_relative_attention_bias)
        _maximum_relative_position = model.get_attribute<int32_t>(
          scope + "/relative_attention_max_distance");
      else
        _maximum_relative_position = 0;
    }

    DataType MultiHeadAttention::output_type() const {
      return _linear.back().output_type();
    }

    dim_t MultiHeadAttention::output_size() const {
      return _d_model;
    }

    void MultiHeadAttention::apply_k_norm(StorageView& keys_proj) const {
      if (_k_norm) {
        StorageView keys_normed(keys_proj.dtype(), keys_proj.device());
        (*_k_norm)(keys_proj, keys_normed);
        keys_proj = std::move(keys_normed);
      }
    }

    void MultiHeadAttention::apply_qk_norm(StorageView& queries_proj, StorageView& keys_proj) const {
      if (_q_norm) {
        StorageView queries_normed(queries_proj.dtype(), queries_proj.device());
        (*_q_norm)(queries_proj, queries_normed);
        queries_proj = std::move(queries_normed);
      }

      apply_k_norm(keys_proj);
    }

    void MultiHeadAttention::apply_v_norm(StorageView& values_proj) const {
      if (_v_norm) {
        StorageView values_normed(values_proj.dtype(), values_proj.device());
        (*_v_norm)(values_proj, values_normed);
        values_proj = std::move(values_normed);
      }
    }

    void MultiHeadAttention::process_cross_attention(
        const StorageView& queries,
        const StorageView& values,
        StorageView& fused_proj,
        StorageView& queries_proj,
        StorageView& keys_proj,
        StorageView& values_proj,
        StorageView* cached_keys,
        StorageView* cached_values,
        const Padder* queries_padder,
        const Padder* values_padder,
        dim_t& beam_size,
        bool use_interleaved_beam_layout,
        bool* interleaved_beam_layout) const {

      queries_proj = std::move(fused_proj);

      if (cached_keys == nullptr || cached_keys->empty()) {
        _linear[1](values, fused_proj);

        if (_num_heads_kv == 1) { // MQA (Multi-Query Attention)
          if (values_padder)
            values_padder->add_padding(fused_proj);
          ops::Split(2, {_d_head, _d_head})(fused_proj, keys_proj, values_proj);

          apply_k_norm(keys_proj);
          apply_v_norm(values_proj);
          keys_proj.expand_dims(1);
          values_proj.expand_dims(1);
          replicate_heads(keys_proj, _num_heads);
          replicate_heads(values_proj, _num_heads);

        } else if (_num_heads_kv < _num_heads) { // GQA (Grouped-Query Attention)
          if (values_padder)
            values_padder->add_padding(fused_proj);

          const ops::Split split_op(2, {_num_heads_kv * _d_head, _num_heads_kv * _d_head});
          split_op(fused_proj, keys_proj, values_proj);

          split_heads(keys_proj, _num_heads_kv);
          split_heads(values_proj, _num_heads_kv);

          apply_k_norm(keys_proj);
          apply_v_norm(values_proj);

          replicate_heads(keys_proj, _num_heads / _num_heads_kv);
          replicate_heads(values_proj, _num_heads / _num_heads_kv);
        } else { //Standard Multi-Head Attention (MHA)
          split_heads(fused_proj, 2 * _num_heads, values_padder);
          ops::Split(1)(fused_proj, keys_proj, values_proj);

          apply_k_norm(keys_proj);
          apply_v_norm(values_proj);
        }

        if (cached_keys != nullptr) {
          *cached_keys = std::move(keys_proj);
          *cached_values = std::move(values_proj);
        }
      }

      if (_q_norm) {
        StorageView queries_normed(queries_proj.dtype(), queries_proj.device());
        (*_q_norm)(queries_proj, queries_normed);
        queries_proj = std::move(queries_normed);
      }

      if (queries_proj.dim(1) == 1 && cached_keys)
        beam_size = queries_proj.dim(0) / cached_keys->dim(0);

      if (use_interleaved_beam_layout && beam_size > 1) {
        // Keep the projection's natural [batch, beam, heads, depth] order.
        // The fused attention kernel understands this layout, and its output
        // can be flattened directly back to [batch * beam, 1, model_depth].
        queries_proj.reshape({queries_proj.dim(0) / beam_size,
                              beam_size,
                              _num_heads,
                              _d_head});
        if (interleaved_beam_layout)
          *interleaved_beam_layout = true;
      } else {
        split_heads(queries_proj, _num_heads, queries_padder, beam_size);
      }
    }

    void MultiHeadAttention::operator()(const StorageView& queries,
                                        const StorageView& values,
                                        const StorageView* values_lengths,
                                        StorageView& output,
                                        StorageView* cached_keys,
                                        StorageView* cached_values,
                                        StorageView* attention,
                                        const Padder* queries_padder,
                                        const Padder* values_padder,
                                        bool return_normalized_attention,
                                        StorageView* position_bias,
                                        dim_t offset) const {
      PROFILE("MultiHeadAttention");
      const Device device = queries.device();
      const DataType dtype = queries.dtype();
      StorageView fused_proj(dtype, device);
      StorageView queries_proj(dtype, device);
      StorageView keys_proj(dtype, device);
      StorageView values_proj(dtype, device);
      StorageView gate(dtype, device);

      const StorageView* q = &queries;
      if (_layer_norm && _pre_norm) {
        (*_layer_norm)(queries, queries_proj);
        q = &queries_proj;
      }

      _linear[0](*q, fused_proj);

      dim_t beam_size = 1;
      dim_t key_length = -1;
      bool interleaved_beam_layout = false;

      bool prefilling = (_sliding_window > 0 && values_lengths);

      if (!_self_attention) {

        const bool use_interleaved_beam_layout =
          ops::FusedAttention().supports_interleaved_queries(device, dtype)
                                      && !attention
                                      && !queries_padder
                                      && !_relative_position_keys
                                      && !_relative_asymmetric_position_keys
                                      && !_relative_position_values
                                      && !_relative_attention_bias
                                      && !_alibi;

        process_cross_attention(queries, values, fused_proj, queries_proj, keys_proj,
                                values_proj, cached_keys, cached_values,
                                queries_padder, values_padder, beam_size,
                                use_interleaved_beam_layout,
                                &interleaved_beam_layout);
      } else {

        if (_num_heads_kv < _num_heads) {// MQA or GQA: queries stay in merged time/head format
          if (queries_padder)
            queries_padder->add_padding(fused_proj);

          if (_output_gate) {
            std::vector<StorageView*> outputs{&queries_proj, &keys_proj, &values_proj, &gate};
            ops::Split(2, {_num_heads * _d_head, _num_heads_kv * _d_head,
                           _num_heads_kv * _d_head, _num_heads * _d_head})(fused_proj, outputs);
          } else {
            const ops::Split split_op(2, {_num_heads * _d_head, _num_heads_kv * _d_head, _num_heads_kv * _d_head});
            split_op(fused_proj, queries_proj, keys_proj, values_proj);
          }

          if (_merge_time_and_head_dims) {
            queries_proj.reshape({queries_proj.dim(0), -1, _d_head});
            // k_norm/v_norm operate per-head (gamma size = _d_head), so temporarily
            // split keys/values into heads, apply norms, then restore merged layout.
            if (_k_norm || _q_norm || _v_norm) {
              split_heads(keys_proj, _num_heads_kv);
              split_heads(values_proj, _num_heads_kv);
              apply_qk_norm(queries_proj, keys_proj);
              apply_v_norm(values_proj);
              // Restore flat [batch, time, num_kv_heads*head_dim] layout.
              combine_heads(keys_proj, _num_heads_kv);
              combine_heads(values_proj, _num_heads_kv);
            }
          } else {
            split_heads(queries_proj, _num_heads);
            split_heads(keys_proj, _num_heads_kv);
            split_heads(values_proj, _num_heads_kv);

            apply_qk_norm(queries_proj, keys_proj);
            apply_v_norm(values_proj);

            // On the CPU, several query heads use the same keys and values.
            if (device != Device::CPU) {
              replicate_heads(keys_proj, _num_heads / _num_heads_kv);
              replicate_heads(values_proj, _num_heads / _num_heads_kv);
            }
          }

        } else {
          split_heads(fused_proj, 3 * _num_heads, queries_padder);
          ops::Split(1)(fused_proj, queries_proj, keys_proj, values_proj);

          apply_qk_norm(queries_proj, keys_proj);
          apply_v_norm(values_proj);
        }

        if (_rotary_embeddings) {
          if (_merge_time_and_head_dims) {
            queries_proj.reshape({queries_proj.dim(0), -1, _d_model});
            split_heads(queries_proj, _num_heads);
          }

          _rotary_embeddings->apply(queries_proj, offset);
          _rotary_embeddings->apply(keys_proj, offset);

          if (_merge_time_and_head_dims) {
            combine_heads(queries_proj, _num_heads);
            queries_proj.reshape({queries_proj.dim(0), -1, _d_head});
          }
        }

        if (cached_keys != nullptr) {
          if (cached_keys->empty()) {
            *cached_keys = std::move(keys_proj);
            *cached_values = std::move(values_proj);
          } else if (device == Device::CPU && offset > 0 && (_absolute_window || _sliding_window == 0)) {
            key_length = offset + keys_proj.dim(_cache_time_dim);
            append_to_cpu_cache(*cached_keys, keys_proj, offset);
            append_to_cpu_cache(*cached_values, values_proj, offset);
          } else {
            const ops::Concat concat_op(_cache_time_dim);
            StorageView& tmp = fused_proj;  // Reuse storage.
            tmp = std::move(*cached_keys);
            concat_op({&tmp, &keys_proj}, *cached_keys);
            tmp = std::move(*cached_values);
            concat_op({&tmp, &values_proj}, *cached_values);

            if (!_absolute_window && !prefilling && _sliding_window > 0 && cached_keys->shape()[2] > _sliding_window) {
              // only for generation
              const ops::Slide slide_op(2, 1, cached_keys->shape()[2] - 1);
              slide_op(*cached_keys, tmp);
              *cached_keys = std::move(tmp);
              slide_op(*cached_values, tmp);
              *cached_values = std::move(tmp);
            }
          }
        }
      }

      if (cached_keys) {
        keys_proj.shallow_copy(*cached_keys);
        values_proj.shallow_copy(*cached_values);
      }

      StorageView& context = fused_proj;  // Reuse storage.
      dot_product_attention(queries_proj,
                            keys_proj,
                            values_proj,
                            values_lengths,
                            _relative_position_keys,
                            _relative_asymmetric_position_keys,
                            _relative_position_values,
                            _relative_attention_bias,
                            _relative_left_max_position,
                            _relative_right_max_position,
                            _maximum_relative_position,
                            context,
                            attention,
                            return_normalized_attention,
                            _queries_scale,
                            _is_decoder,
                            bool(cached_keys),
                            beam_size,
                            _alibi,
                            position_bias,
                            interleaved_beam_layout,
                            _absolute_window ? _sliding_window : 0,
                            offset, _attn_logit_softcapping,
                            _bidirectional_window, _prefer_tiled_attention,
                            key_length);

      if (!_absolute_window && prefilling && cached_keys && cached_keys->shape()[2] > _sliding_window) {
        // set only last sliding_window tokens to cached_keys and cached_values after computing attention
        const ops::Slide slide_op(2, cached_keys->shape()[2] - _sliding_window, _sliding_window);
        StorageView tmp(dtype, device);
        slide_op(*cached_keys, tmp);
        *cached_keys = std::move(tmp);
        slide_op(*cached_values, tmp);
        *cached_values = std::move(tmp);
      }

      if (_merge_time_and_head_dims) {
        context.reshape(queries.shape());
        if (queries_padder)
          queries_padder->remove_padding(context);
      } else if (interleaved_beam_layout) {
        context.reshape(queries.shape());
      } else {
        combine_heads(context, _num_heads, queries_padder, beam_size);
      }
      if (_output_gate) {
        if (queries_padder)
          queries_padder->remove_padding(gate);
        ops::Sigmoid()(gate, gate);
        ops::Mul()(context, gate, context);
      }
      const bool fuse_post_norm = _layer_norm && !_pre_norm && !_tensor_parallel;
      if (fuse_post_norm)
        _linear.back().forward_with_post_layer_norm(context, queries, *_layer_norm, output);
      else
        _linear.back()(context, output, _layer_norm ? &queries : nullptr);

      if (_tensor_parallel) {
        Shape shape = output.shape();
        StorageView tmp(std::move(shape), output.dtype(), output.device());
        ops::ReduceAll ops_reduce_all(ops::ReduceAll::RED_OP::SUM);
        ops_reduce_all(output, tmp);
        output = std::move(tmp);
      }
      if (_layer_norm && !_pre_norm && !fuse_post_norm)
        (*_layer_norm)(output, output);
    }

    // Expand a 4-D tensor [batch, heads, time, d_head] along the batch dimension
    // by `repeats`, producing [batch*repeats, heads, time, d_head].
    static void replicate_batches(StorageView& x, dim_t repeats) {
      x.expand_dims(1);                         // [batch, 1, heads, time, d_head]
      ops::Tile(1, repeats)(x);                 // [batch, repeats, heads, time, d_head]
      x.reshape({x.dim(0) * x.dim(1), x.dim(2), x.dim(3), x.dim(4)});
    }

    // Merge self keys/values with encoder memory without first materializing
    // the encoder's beam expansion. The output layout matches Tile + Concat.
    static void merge_beamed_memory_cpu(const StorageView& self,
                                        const StorageView& memory,
                                        dim_t beam_size,
                                        StorageView& output) {
      const dim_t heads = self.dim(1);
      const dim_t self_stride = self.dim(2) * self.dim(3);
      const dim_t memory_stride = memory.dim(2) * memory.dim(3);
      const dim_t output_stride = self_stride + memory_stride;
      Shape shape(self.shape());
      shape[2] += memory.dim(2);
      output.resize(std::move(shape));
      const auto* self_data = self.data<float>();
      const auto* memory_data = memory.data<float>();
      auto* output_data = output.data<float>();
      cpu::parallel_for(
        0, self.dim(0) * heads,
        cpu::get_minimum_batch_copies_per_thread<float>(output_stride),
        [&](dim_t begin, dim_t end) {
          for (dim_t row = begin; row < end; ++row) {
            const dim_t memory_row = (row / (beam_size * heads)) * heads + row % heads;
            auto* dst = output_data + row * output_stride;
            primitives<Device::CPU>::copy(self_data + row * self_stride, dst, self_stride);
            primitives<Device::CPU>::copy(memory_data + memory_row * memory_stride,
                                          dst + self_stride, memory_stride);
          }
        });
    }

    void MultiHeadAttention::forward_merged(const StorageView& queries,
                                            const StorageView* memory,
                                            const StorageView* memory_lengths_mask,
                                            const StorageView* self_lengths_mask,
                                            StorageView& output,
                                            StorageView* cached_self_keys,
                                            StorageView* cached_self_values,
                                            StorageView* cached_memory_keys,
                                            StorageView* cached_memory_values,
                                            const Padder* queries_padder,
                                            const Padder* memory_padder,
                                            dim_t offset) const {
      PROFILE("MultiHeadAttentionMerged");
      const Device device = queries.device();

      const DataType dtype = queries.dtype();

      StorageView fused_proj(dtype, device);
      StorageView queries_proj(dtype, device);
      StorageView keys_proj(dtype, device);
      StorageView values_proj(dtype, device);

      const StorageView* q = &queries;
      if (_layer_norm && _pre_norm) {
        (*_layer_norm)(queries, queries_proj);
        q = &queries_proj;
      }

      _linear[0](*q, fused_proj);

      if (_num_heads_kv < _num_heads) {
        if (queries_padder)
          queries_padder->add_padding(fused_proj);
        const ops::Split split_op(2, {_num_heads * _d_head,
                                      _num_heads_kv * _d_head,
                                      _num_heads_kv * _d_head});
        split_op(fused_proj, queries_proj, keys_proj, values_proj);
        split_heads(queries_proj, _num_heads);
        split_heads(keys_proj, _num_heads_kv);
        split_heads(values_proj, _num_heads_kv);
        apply_qk_norm(queries_proj, keys_proj);
        apply_v_norm(values_proj);
        replicate_heads(keys_proj, _num_heads / _num_heads_kv);
        replicate_heads(values_proj, _num_heads / _num_heads_kv);
      } else {
        split_heads(fused_proj, 3 * _num_heads, queries_padder);
        ops::Split(1)(fused_proj, queries_proj, keys_proj, values_proj);
        apply_qk_norm(queries_proj, keys_proj);
        apply_v_norm(values_proj);
      }

      if (_rotary_embeddings) {
        _rotary_embeddings->apply(queries_proj, offset);
        _rotary_embeddings->apply(keys_proj, offset);
      }

      // Update self-attention KV cache.
      if (cached_self_keys) {
        if (cached_self_keys->empty()) {
          *cached_self_keys = std::move(keys_proj);
          *cached_self_values = std::move(values_proj);
        } else {
          const ops::Concat concat_op(2);
          StorageView tmp(dtype, device);
          tmp = std::move(*cached_self_keys);
          concat_op({&tmp, &keys_proj}, *cached_self_keys);
          tmp = std::move(*cached_self_values);
          concat_op({&tmp, &values_proj}, *cached_self_values);
        }
        keys_proj.shallow_copy(*cached_self_keys);
        values_proj.shallow_copy(*cached_self_values);
      }

      const bool memory_already_cached = cached_memory_keys && !cached_memory_keys->empty();

      // Project encoder memory through memory_kv (no RoPE; k_norm only).
      // Memory K/V is stored at batch granularity (without beam expansion).
      StorageView memory_keys(dtype, device);
      StorageView memory_values(dtype, device);
      if (memory_already_cached) {
        memory_keys.shallow_copy(*cached_memory_keys);
        memory_values.shallow_copy(*cached_memory_values);
      } else {
        StorageView mem_kv(dtype, device);
        (*_memory_kv)(*memory, mem_kv);
        if (_num_heads_kv < _num_heads) {
          if (memory_padder)
            memory_padder->add_padding(mem_kv);
          const ops::Split split_op(2, {_num_heads_kv * _d_head, _num_heads_kv * _d_head});
          split_op(mem_kv, memory_keys, memory_values);
          split_heads(memory_keys, _num_heads_kv);
          split_heads(memory_values, _num_heads_kv);
          apply_k_norm(memory_keys);
          replicate_heads(memory_keys, _num_heads / _num_heads_kv);
          replicate_heads(memory_values, _num_heads / _num_heads_kv);
        } else {
          split_heads(mem_kv, 2 * _num_heads, memory_padder);
          ops::Split(1)(mem_kv, memory_keys, memory_values);
          apply_k_norm(memory_keys);
        }
        if (cached_memory_keys) {
          *cached_memory_keys = memory_keys;
          *cached_memory_values = memory_values;
        }
      }

      // Live memory may contain packed token rows. The projected keys have
      // their padding restored and always retain the encoder batch dimension.
      const dim_t beam_size = queries_proj.dim(0) / memory_keys.dim(0);

      StorageView merged_keys(dtype, device);
      StorageView merged_values(dtype, device);
      if (device == Device::CPU && dtype == DataType::FLOAT32 && beam_size > 1) {
        merge_beamed_memory_cpu(keys_proj, memory_keys, beam_size, merged_keys);
        merge_beamed_memory_cpu(values_proj, memory_values, beam_size, merged_values);
      } else {
        if (beam_size > 1) {
          replicate_batches(memory_keys, beam_size);
          replicate_batches(memory_values, beam_size);
        }
        const ops::Concat time_concat(2);
        time_concat({&keys_proj, &memory_keys}, merged_keys);
        time_concat({&values_proj, &memory_values}, merged_values);
      }

      // Decoder causal/window bounds and encoder padding are separate ranges;
      // summing their lengths would expose future decoder keys or source pads.
      const dim_t rows = queries_proj.dim(0) * _num_heads * queries_proj.dim(2);
      if ((self_lengths_mask && self_lengths_mask->size() != rows) ||
          (memory_lengths_mask && memory_lengths_mask->size() != rows))
        throw std::invalid_argument(
            "Merged attention length mask does not match query rows");
      StorageView context(dtype, device);
      const ops::MatMul keys_matmul(false, true, _queries_scale);
      keys_matmul(queries_proj, merged_keys, context);
      DEVICE_AND_FLOAT_DISPATCH(
          "MergedAttentionMask", device, dtype,
          (primitives<D>::mask_merged_attention(
              context.data<T>(),
              self_lengths_mask ? self_lengths_mask->data<int32_t>() : nullptr,
              memory_lengths_mask ? memory_lengths_mask->data<int32_t>()
                                  : nullptr,
              rows, keys_proj.dim(2), memory_keys.dim(2), queries_proj.dim(2),
              offset, _sliding_window)));
      StorageView attn(dtype, device);
      ops::SoftMax()(context, attn);
      const ops::MatMul values_matmul;
      values_matmul(attn, merged_values, context);

      combine_heads(context, _num_heads, queries_padder, /*beam_size=*/1);
      const bool fuse_post_norm = _layer_norm && !_pre_norm;
      if (fuse_post_norm)
        _linear.back().forward_with_post_layer_norm(context, queries, *_layer_norm, output);
      else
        _linear.back()(context, output, _layer_norm ? &queries : nullptr);

      if (_layer_norm && !_pre_norm && !fuse_post_norm)
        (*_layer_norm)(output, output);
    }

    void MultiHeadAttention::split_heads(StorageView& x,
                     dim_t num_heads,
                     const Padder* padder,
                     dim_t beam_size) {
      if (padder)
        padder->add_padding(x);

      if (beam_size > 1)
        x.reshape({x.dim(0) / beam_size, beam_size, x.dim(2)});

      // x has shape [batch_size, time, depth]
      const dim_t batch_size = x.dim(0);
      const dim_t time = x.dim(1);
      const dim_t head_dim = x.dim(2) / num_heads;

      if (time == 1) {
        x.reshape({batch_size, num_heads, 1, head_dim});
      } else {
        x.reshape({batch_size, time, num_heads, head_dim});
        StorageView y(x.device(), x.dtype());
        transpose_op(x, y);
        x = std::move(y);
      }
    }

    void MultiHeadAttention::combine_heads(StorageView& x,
                                         dim_t num_heads,
                                         const Padder* padder,
                                         dim_t beam_size) {
      // x has shape [batch_size, num_heads, time, head_dim]
      const dim_t batch_size = x.dim(0);
      const dim_t time = x.dim(2);
      const dim_t depth = x.dim(3) * num_heads;

      if (time > 1) {
        StorageView y(x.device(), x.dtype());
        transpose_op(x, y);
        x = std::move(y);
      }

      x.reshape({batch_size, time, depth});

      if (beam_size > 1)
        x.reshape({batch_size * beam_size, 1, depth});

      if (padder)
        padder->remove_padding(x);
    }

  }
}
