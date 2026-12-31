#include "ctranslate2/layers/attention.h"
#include "ctranslate2/ops/split.h"

#include <algorithm>
#include <cmath>
#include <numeric>

#include "dispatch.h"
#include "cpu/parallel.h"
#include "env.h"
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
#  include "ops/qk_rms_rotary_gpu.h"
#  include "cuda/rounded_norm.h"
#endif

namespace ctranslate2 {
  namespace layers {
    static StorageView build_alibi(dim_t num_heads,
                                   dim_t key_max_length,
                                   bool use_positive_positions,
                                   const float scale) {
      const float closest_power_of_2_f = std::pow(2.f, std::floor(std::log2f(num_heads)));
      const dim_t closest_power_of_2 = closest_power_of_2_f;

      const float base = std::pow(2.f, -std::pow(2.f, -(std::log2f(closest_power_of_2_f) - 3.f)));

      std::vector<float> slopes;
      slopes.reserve(closest_power_of_2);
      for (dim_t power = 1; power <= closest_power_of_2; ++power)
        slopes.emplace_back(std::pow(base, float(power)));

      if (closest_power_of_2 != num_heads) {
        const float extra_base = (
          std::pow(2.f, -std::pow(2.f, -(std::log2f(2 * closest_power_of_2_f) - 3.f))));
        const dim_t num_remaining_heads = std::min(
          closest_power_of_2, num_heads - closest_power_of_2);

        for (dim_t power = 1; power <= 2 * num_remaining_heads; power += 2)
          slopes.emplace_back(std::pow(extra_base, float(power)));
      }

      std::vector<float> positions(key_max_length);
      std::iota(positions.begin(),
                positions.end(),
                use_positive_positions ? 0 : -key_max_length + 1);

      StorageView alibi({1, num_heads, 1, key_max_length});

      for (dim_t h = 0; h < num_heads; ++h) {
        primitives<Device::CPU>::mul(slopes[h] * scale,
                                     positions.data(),
                                     alibi.index<float>({0, h, 0, 0}),
                                     key_max_length);
      }

      return alibi;
    }

    static dim_t check_num_heads(const dim_t num_heads) {
      if (num_heads <= 0)
        throw std::invalid_argument("Invalid number of attention heads "
                                    + std::to_string(num_heads));
      return num_heads;
    }

    static std::vector<Dense> make_linear_layers(const models::Model& model,
                                                 const std::string& scope,
                                                 bool self_attention) {
      const dim_t num_linear_layers = self_attention ? 2 : 3;
      std::vector<Dense> layers;
      layers.reserve(num_linear_layers);
      for (dim_t i = 0; i < num_linear_layers; ++i)
        if (i == (num_linear_layers - 1)) {
          layers.emplace_back(model, scope + "/linear_" + std::to_string(i), nullptr, true);
        } else
          layers.emplace_back(model, scope + "/linear_" + std::to_string(i));
      return layers;
    }

    static std::unique_ptr<RotaryEmbeddings> make_rotary_embeddings(const models::Model& model,
                                                                    const std::string& scope,
                                                                    bool transpose) {
      const dim_t rotary_dim = model.get_attribute_with_default<int32_t>(scope + "/rotary_dim", -1);
      if (rotary_dim < 0)
        return nullptr;

      const bool interleave = model.get_flag_with_default(scope + "/rotary_interleave", true);
      const float base = model.get_attribute_with_default<float>(scope + "/rotary_base", 10000.f);

      const auto scaling_type = model.get_enum_value<RotaryScalingType>(
        scope + "/rotary_scaling_type", -1);
      const auto scaling_factor = model.get_attribute_with_default<float>(
        scope + "/rotary_scaling_factor", 1.f);
      const auto rotary_long_factor = model.get_variable_if_exists(scope +
                                                                        "/rotary_scaling_long_factor");
      const auto rotary_short_factor = model.get_variable_if_exists(scope +
                                                                   "/rotary_scaling_short_factor");
      if (scaling_type == RotaryScalingType::Su && (!rotary_long_factor || !rotary_short_factor))
        throw std::invalid_argument("The rotary scaling factors are missing in " + scope);

      const auto original_max_position_embeddings   = model.get_attribute_with_default<int32_t>(
        scope + "/original_max_position_embeddings", 0);

      const auto max_position_embeddings   = model.get_attribute_with_default<int32_t>(
        scope + "/max_position_embeddings", 0);

      const auto rotary_high_freq_factor = model.get_attribute_with_default<float>(scope +
                                                                        "/rotary_high_freq_factor", 4.0);
      const auto rotary_low_freq_factor = model.get_attribute_with_default<float>(scope +
                                                                        "/rotary_low_freq_factor", 1.0);
      return std::make_unique<RotaryEmbeddings>(rotary_dim,
                                                interleave,
                                                scaling_type,
                                                scaling_factor,
                                                base,
                                                /*num_initial_positions*/2048,
                                                rotary_long_factor,
                                                rotary_short_factor,
                                                rotary_low_freq_factor,
                                                rotary_high_freq_factor,
                                                original_max_position_embeddings,
                                                max_position_embeddings,
                                                transpose,
                                                model.config.contains("rotary_round_products")
                                                  && model.config.at("rotary_round_products").get<bool>());
    }


    AttentionLayer::AttentionLayer(const models::Model& model,
                                           const std::string& scope,
                                           dim_t num_heads,
                                           bool self_attention,
                                           bool pre_norm,
                                           bool is_decoder,
                                           Alibi* alibi,
                                           bool is_flash_attn)
      : _tensor_parallel(model.tensor_parallel())
      , _num_heads(check_num_heads(
                     _tensor_parallel ? SAFE_DIVIDE(num_heads, ScopedMPISetter::getNRanks()) : num_heads))
      , _self_attention(self_attention)
      , _is_decoder(is_decoder)
      , _linear(make_linear_layers(model, scope, self_attention))
      , _d_model(_tensor_parallel ? SAFE_DIVIDE(_linear.back().output_size(),  ScopedMPISetter::getNRanks()) : _linear.back().output_size())
      , _d_head(model.get_attribute_with_default<int32_t >(scope + "/head_dim", _d_model / _num_heads))
      , _pre_norm(pre_norm)
      , _layer_norm(build_optional_layer<LayerNorm>(model, scope + "/layer_norm"))
      , _rotary_embeddings(make_rotary_embeddings(model, scope, !is_flash_attn))
      , _alibi(alibi)
      , _queries_scale(model.get_attribute_with_default<float>(
                         scope + "/queries_scale",
                         1.f / std::sqrt(static_cast<float>(_d_head))))
      , _multi_query(model.get_flag_with_default(scope + "/multi_query", false))
      , _num_heads_kv(check_num_heads(_multi_query
                      ? 1
                      : (_tensor_parallel ? model.get_attribute_with_default<int32_t>(scope + "/num_heads_kv",
                                            _num_heads * ScopedMPISetter::getNRanks()) / ScopedMPISetter::getNRanks()
                      : model.get_attribute_with_default<int32_t>(scope + "/num_heads_kv", _num_heads))))
      , _sliding_window(model.get_attribute_with_default<int32_t>(scope + "/sliding_window", 0))
    {
    }

    DataType AttentionLayer::output_type() const {
      return _linear.back().output_type();
    }

    dim_t AttentionLayer::output_size() const {
      return _d_model;
    }

    StorageView AttentionLayer::prepare_length_mask(const StorageView& lengths,
                                                        const dim_t num_heads,
                                                        const dim_t num_queries,
                                                        const bool mask_future,
                                                        const bool multi_query) {
      const Device device = lengths.device();
      const dim_t batch_size = lengths.size();
      StorageView mask(lengths.dtype(), device);

      if (multi_query)
        mask.resize({batch_size, num_queries, num_heads});
      else
        mask.resize({batch_size, num_heads, num_queries});

      DEVICE_DISPATCH(device, (primitives<D>::prepare_length_mask(lengths.data<int32_t>(),
                                                                  batch_size,
                                                                  num_heads,
                                                                  num_queries,
                                                                  mask_future,
                                                                  multi_query,
                                                                  mask.data<int32_t>())));
      return mask;
    }


    RotaryEmbeddings::RotaryEmbeddings(const dim_t dim,
                                       const bool interleave,
                                       const RotaryScalingType scaling_type,
                                       const float scaling_factor,
                                       const float base,
                                       const dim_t num_initial_positions,
                                       const StorageView* long_scaling_factor,
                                       const StorageView* short_scaling_factor,
                                       const float low_freq_factor,
                                       const float high_freq_factor,
                                       const dim_t original_max_position_embeddings,
                                       const dim_t max_position_embeddings,
                                       const bool transpose,
                                       const bool round_products)
      : _dim(dim)
      , _interleave(interleave)
      , _scaling_type(scaling_type)
      , _scaling_factor(scaling_factor)
      , _base(base)
      , _num_initial_positions(num_initial_positions)
      , _rotary_scaling_long_factor(long_scaling_factor ?
                                    std::make_unique<StorageView>(*long_scaling_factor) : nullptr)
      , _rotary_scaling_short_factor(short_scaling_factor ?
                                    std::make_unique<StorageView>(*short_scaling_factor) : nullptr)
      , _rotary_low_freq_factor(low_freq_factor)
      , _rotary_high_freq_factor(high_freq_factor)
      , _original_max_position_embeddings(original_max_position_embeddings)
      , _max_position_embeddings(max_position_embeddings)
      , _rotary_op(dim, interleave, round_products)
      , _transpose(transpose)
    {
      if (_rotary_scaling_long_factor && _rotary_scaling_long_factor->device() != Device::CPU)
        _rotary_scaling_long_factor = std::make_unique<StorageView>(_rotary_scaling_long_factor->to(Device::CPU));
      if (_rotary_scaling_short_factor && _rotary_scaling_short_factor->device() != Device::CPU)
        _rotary_scaling_short_factor = std::make_unique<StorageView>(_rotary_scaling_short_factor->to(Device::CPU));
    }

    void RotaryEmbeddings::apply(StorageView& x, const dim_t offset, bool fa2) {
      const Device device = x.device();
      const DataType dtype = x.dtype();
      const dim_t max_time = _transpose ? x.dim(-2) : x.dim(-3);
      const dim_t dim = _dim == 0 ? x.dim(-1) : _dim;

      if (dim > x.dim(-1) || dim % 2 != 0)
        throw std::invalid_argument("Invalid rotary dimension " + std::to_string(dim)
                                    + ": it should be even and at most " + std::to_string(x.dim(-1)));

      if (!_sin || _sin.device() != device || _sin.device_index() != x.device_index()
          || _sin.dtype() != dtype || offset + max_time > _sin.dim(0) || _sin.dim(1) != dim) {
        _sin_half.reset();
        _cos_half.reset();
        const dim_t cur_num_positions = _sin ? _sin.dim(0) : 0;
        const dim_t new_num_positions = std::max(offset + max_time, cur_num_positions + _num_initial_positions);
        initialize(new_num_positions, dim, device, dtype);
        if (fa2) {
          if (!_sin_half)
          {
            _sin_half = std::make_unique<StorageView>(dtype, device);
            _cos_half = std::make_unique<StorageView>(dtype, device);
          }
          const ops::Slide slide_op(1, 0, dim / 2);
          slide_op(_cos, *_cos_half);
          slide_op(_sin, *_sin_half);
          if (offset != 0)
            return;
        }
      }
      if (offset != 0 && fa2)
        return;

      StorageView sin(dtype, device);
      StorageView cos(dtype, device);
      TYPE_DISPATCH(dtype,
                    {
                      sin.view(_sin.index<T>({offset, 0}), {max_time, dim});
                      cos.view(_cos.index<T>({offset, 0}), {max_time, dim});
                    });

      StorageView y(dtype, device);
      _rotary_op(x, sin, cos, y, _transpose);
      x = std::move(y);
    }

    bool RotaryEmbeddings::try_apply_qk_rms_norm(StorageView& queries, StorageView& keys,
                                                const LayerNorm& query_norm,
                                                const LayerNorm& key_norm,
                                                dim_t offset) {
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
      if (queries.rank() != 4 || keys.rank() != 4
          || queries.dim(3) != 128 || keys.dim(3) != 128
          || queries.dim(0) != keys.dim(0) || queries.dim(2) != keys.dim(2)
          || queries.dim(2) <= 0 || queries.size() / 128 < 512 || keys.size() / 128 < 512
          || keys.device() != queries.device() || keys.device_index() != queries.device_index()
          || keys.dtype() != queries.dtype())
        return false;
      StorageView sin(queries.dtype(), queries.device()), cos(queries.dtype(), queries.device());
      if (!prepare_qk_rms_tables(queries, queries.dim(2), query_norm, key_norm, offset, sin, cos))
        return false;
      ops::qk_rms_rotary_gpu(queries, keys, *query_norm.rms_gamma(), *key_norm.rms_gamma(), sin, cos,
                            query_norm.epsilon(), key_norm.epsilon());
      return true;
#else
      return false;
#endif
    }

    bool RotaryEmbeddings::try_apply_qkv_rms_norm(const StorageView& packed,
                                                 dim_t query_heads, dim_t key_heads,
                                                 const LayerNorm& query_norm, const LayerNorm& key_norm,
                                                 StorageView& queries, StorageView& keys, StorageView& values,
                                                 dim_t offset, const Padder* padder) {
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
      const StorageView* indices = padder && padder->padding_indices() ? &padder->padding_indices() : nullptr;
      if (packed.rank() != (indices ? 2 : 3))
        return false;
      const dim_t batch = indices ? padder->batch_size() : packed.dim(0);
      const dim_t time = indices ? padder->max_time() : packed.dim(1);
      if (!read_bool_from_env("CT2_CUDA_FUSED_QKV_PREPARE", true)
          || query_heads <= 0 || key_heads <= 0 || query_heads % key_heads != 0
          || batch <= 0 || time <= 0
          || packed.dim(-1) != (query_heads + 2 * key_heads) * 128
          || batch * time * key_heads < 512)
        return false;
      StorageView sin(packed.dtype(), packed.device()), cos(packed.dtype(), packed.device());
      if (!prepare_qk_rms_tables(packed, time, query_norm, key_norm, offset, sin, cos))
        return false;
      ops::qkv_rms_rotary_gpu(packed, query_heads, key_heads,
                             *query_norm.rms_gamma(), *key_norm.rms_gamma(), sin, cos,
                             query_norm.epsilon(), key_norm.epsilon(), queries, keys, values, indices, batch, time);
      return true;
#else
      return false;
#endif
    }

    bool RotaryEmbeddings::prepare_qk_rms_tables(const StorageView& input, dim_t time,
                                                const LayerNorm& query_norm, const LayerNorm& key_norm,
                                                dim_t offset, StorageView& sin, StorageView& cos) {
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
      const auto* qscale = query_norm.rms_gamma();
      const auto* kscale = key_norm.rms_gamma();
      if (!cuda::use_fast_rounded_norm()
          || !read_bool_from_env("CT2_CUDA_FUSED_QK_RMS_ROPE", true)
          || input.device() != Device::CUDA
          || (input.dtype() != DataType::FLOAT16 && input.dtype() != DataType::BFLOAT16)
          || !_transpose || _interleave || !_rotary_op.rounds_products()
          || (_dim != 0 && _dim != 128) || offset < 0
          || !qscale || !kscale || !query_norm.round_before_scale() || !key_norm.round_before_scale()
          || query_norm.uses_unit_offset_scale() || key_norm.uses_unit_offset_scale())
        return false;
      for (const auto* x : {qscale, kscale})
        if (x->device() != input.device() || x->device_index() != input.device_index()
            || x->dtype() != input.dtype())
          return false;
      if (qscale->size() != 128 || kscale->size() != 128)
        return false;

      if (!_sin || _sin.device() != input.device() || _sin.device_index() != input.device_index()
          || _sin.dtype() != input.dtype() || offset + time > _sin.dim(0) || _sin.dim(1) != 128) {
        _sin_half.reset();
        _cos_half.reset();
        const dim_t current = _sin ? _sin.dim(0) : 0;
        initialize(std::max(offset + time, current + _num_initial_positions),
                   128, input.device(), input.dtype());
      }
      TYPE_DISPATCH(input.dtype(), {
        sin.view(_sin.index<T>({offset, 0}), {time, 128});
        cos.view(_cos.index<T>({offset, 0}), {time, 128});
      });
      return true;
#else
      return false;
#endif
    }

    void RotaryEmbeddings::initialize(const dim_t num_positions,
                                      const dim_t dim,
                                      const Device device,
                                      const DataType dtype) {
      StorageView inv_freq({1, dim / 2});
      if (_scaling_type == RotaryScalingType::Su) {
        StorageView* scaling_factor;
        for (dim_t i = 0; i < inv_freq.size(); ++i) {
          if (num_positions > _original_max_position_embeddings)
            scaling_factor = _rotary_scaling_long_factor.get();
          else
            scaling_factor = _rotary_scaling_short_factor.get();
          inv_freq.at<float>(i) = 1.f / (scaling_factor->at<float>(i) *
                                         (std::pow(_base, float(i * 2) / float(dim))));
        }
      }
      else {
        for (dim_t i = 0; i < inv_freq.size(); ++i)
          inv_freq.at<float>(i) = 1.f / std::pow(_base, float(i * 2) / float(dim));
        if (_scaling_type == RotaryScalingType::Llama3) {
          StorageView new_freqs = inv_freq.sync_copy();

          const auto factor = _scaling_factor;
          const float low_freq_factor = _rotary_low_freq_factor;
          const float high_freq_factor = _rotary_high_freq_factor;
          const auto old_context_len = static_cast< float >(_original_max_position_embeddings);

          float low_freq_wavelen = old_context_len / low_freq_factor;
          float high_freq_wavelen = old_context_len / high_freq_factor;
          for (dim_t i = 0; i < inv_freq.size(); ++i) {
            float wavelen = 2.0f * M_PI / inv_freq.at<float>(i);
            if (wavelen < high_freq_wavelen) {
              // do nothing as we copied from inv_freq already.
            } else if (wavelen > low_freq_wavelen) {
              new_freqs.at<float>(i) /= factor;
            } else {
              float smooth = (old_context_len / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
              auto freq = inv_freq.at<float>(i);
              new_freqs.at<float>(i) = ((1 - smooth) * freq / factor + smooth * freq);
            }
          }
          inv_freq = std::move(new_freqs);
        }
      }
      if (inv_freq.device() != device)
        inv_freq = inv_freq.to(device);

      StorageView t({num_positions, 1});
      for (dim_t i = 0; i < t.size(); ++i)
        t.at<float>(i) = _scaling_type != RotaryScalingType::Linear ? i : float(i) / _scaling_factor;
      if (t.device() != device)
        t = t.to(device);

      StorageView freqs(device);
      ops::MatMul()(t, inv_freq, freqs);

      if (_interleave)
        freqs.expand_dims(-1);

      StorageView emb(device);
      ops::Concat(-1)({&freqs, &freqs}, emb);

      if (_interleave) {
        emb.reshape({num_positions, dim});
      }

      StorageView sin(device);
      ops::Sin()(emb, sin);

      StorageView cos(device);
      ops::Cos()(emb, cos);

      // Apply the longrope attention scaling while the tables are still in
      // float32: ops::Mul() requires both operands to share the dtype of the
      // first one, so scaling after the conversion to a float16/bfloat16
      // dtype would be rejected by the dtype check. The reference
      // implementations also scale in float32 before casting.
      if (_original_max_position_embeddings != 0 && _max_position_embeddings != 0 && _scaling_type != RotaryScalingType::Llama3) {
        StorageView scaling_factor;
        float scale = _max_position_embeddings / _original_max_position_embeddings;
        if (scale <= 1)
          scaling_factor = StorageView(1.0f);
        else
          scaling_factor = StorageView(static_cast<float>(sqrt(1 + std::log(scale) / std::log(_original_max_position_embeddings))));

        ops::Mul()(sin, scaling_factor, sin);
        ops::Mul()(cos, scaling_factor, cos);
      }

      if (sin.dtype() == dtype)
        _sin = std::move(sin);
      else
        _sin = sin.to(dtype);

      if (cos.dtype() == dtype)
        _cos = std::move(cos);
      else
        _cos = cos.to(dtype);
    }


    Alibi::Alibi(const bool use_positive_positions, const bool scale_alibi, const dim_t num_initial_positions)
      : _use_positive_positions(use_positive_positions)
      , _num_initial_positions(num_initial_positions)
      , _scale_alibi(scale_alibi)
      , _alibi_op(use_positive_positions)
    {
    }

    void Alibi::apply(StorageView& x, const float scale) {
      const dim_t cur_length = _alibi ? _alibi.dim(-1) : 0;
      const dim_t key_length = x.dim(-1);

      if (key_length > cur_length) {
        const dim_t num_heads = x.dim(1);
        const dim_t new_length = cur_length + _num_initial_positions;
        _alibi = build_alibi(num_heads, new_length, _use_positive_positions, _scale_alibi ? scale : 1);
      }

      // Attention score dtype can change between calls even when the cached length is unchanged.
      _alibi.move_to(x.device(), x.dtype());
      _alibi_op(x, _alibi, x);
    }

  }
}
