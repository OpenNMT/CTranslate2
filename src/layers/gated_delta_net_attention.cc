#include "ctranslate2/layers/gated_delta_net_attention.h"

#include <cmath>

namespace ctranslate2 {
  namespace layers {

    static StorageView float_param(const models::Model& model, const std::string& name) {
      return model.get_variable(name).to(DataType::FLOAT32);
    }

    static StorageView negative_exp(const StorageView& a_log) {
      std::vector<float> values(a_log.size());
      const auto host = a_log.to(Device::CPU);
      for (dim_t i = 0; i < a_log.size(); ++i)
        values[i] = -std::exp(host.data<float>()[i]);
      return StorageView(a_log.shape(), values, a_log.device());
    }

    static float norm_epsilon(const models::Model& model) {
      const auto it = model.config.find("layer_norm_epsilon");
      return it == model.config.end() || it->is_null() ? 1e-6f : it->get<float>();
    }

    GatedDeltaNetAttention::GatedDeltaNetAttention(const models::Model& model, const std::string& scope)
      : _layer_norm(model, scope + "/layer_norm")
      , _in_proj(model, scope + "/in_proj")
      , _out_proj(model, scope + "/out_proj", nullptr, true)
      , _key_heads(model.get_attribute<int32_t>(scope + "/num_key_heads"))
      , _value_heads(model.get_attribute<int32_t>(scope + "/num_value_heads"))
      , _key_dim(model.get_attribute<int32_t>(scope + "/key_head_dim"))
      , _value_dim(model.get_attribute<int32_t>(scope + "/value_head_dim"))
      , _kernel(model.get_variable(scope + "/conv_kernel").dim(1))
      , _conv_channels(2 * _key_heads * _key_dim + _value_heads * _value_dim)
      , _epsilon(norm_epsilon(model))
      , _conv_kernel(float_param(model, scope + "/conv_kernel"))
      , _neg_exp_a_log(negative_exp(float_param(model, scope + "/a_log")))
      , _dt_bias(float_param(model, scope + "/dt_bias"))
      , _norm_gamma(float_param(model, scope + "/norm/gamma"))
      , _l2_gamma(Shape{_key_dim}, 1.f / std::sqrt(static_cast<float>(_key_dim)), model.device()) {
      if (_key_heads <= 0 || _key_dim <= 0 || _value_heads % _key_heads != 0
          || _in_proj.output_size() != _conv_channels + _value_heads * _value_dim + 2 * _value_heads
          || _conv_kernel.dim(0) != _conv_channels || _norm_gamma.size() != _value_dim
          || _dt_bias.size() != _value_heads || _neg_exp_a_log.size() != _value_heads)
        throw std::invalid_argument("Inconsistent linear attention dimensions in " + scope);
    }

    void GatedDeltaNetAttention::operator()(const StorageView& input,
                                     StorageView* conv_history,
                                     StorageView* state,
                                     StorageView& output) const {
      PROFILE("GatedDeltaNetAttention");
      const Device device = input.device();
      const dim_t batch = input.dim(0);
      const dim_t steps = input.dim(1);
      const dim_t value_width = _value_heads * _value_dim;
      const dim_t key_width = _key_heads * _key_dim;

      StorageView local_history, local_state;
      if (!conv_history)
        conv_history = &local_history;
      if (!state)
        state = &local_state;
      const Shape history_shape{batch, _conv_channels, _kernel - 1};
      const Shape state_shape{batch, _value_heads, _key_dim, _value_dim};
      if (conv_history->dtype() != DataType::FLOAT32 || conv_history->shape() != history_shape)
        *conv_history = StorageView(history_shape, 0.f, device);
      if (state->dtype() != DataType::FLOAT32 || state->shape() != state_shape)
        *state = StorageView(state_shape, 0.f, device);

      StorageView hidden(input.dtype(), device);
      StorageView proj(input.dtype(), device);
      _layer_norm(input, hidden);
      _in_proj(hidden, proj);
      if (proj.dtype() != DataType::FLOAT32)
        proj = proj.to(DataType::FLOAT32);

      StorageView qkv(DataType::FLOAT32, device), z(DataType::FLOAT32, device);
      StorageView b(DataType::FLOAT32, device), a(DataType::FLOAT32, device);
      std::vector<StorageView*> parts{&qkv, &z, &b, &a};
      ops::Split(2, {_conv_channels, value_width, _value_heads, _value_heads})(proj, parts);

      StorageView mixed(DataType::FLOAT32, device);
      ops::CausalDepthwiseConv1D()(qkv, _conv_kernel, nullptr, *conv_history, mixed);

      StorageView q(DataType::FLOAT32, device), k(DataType::FLOAT32, device);
      StorageView v(DataType::FLOAT32, device);
      ops::Split(2, {key_width, key_width, value_width})(mixed, q, k, v);
      q.reshape({batch, steps, _key_heads, _key_dim});
      k.reshape(q.shape());
      v.reshape({batch, steps, _value_heads, _value_dim});
      // l2norm(x) == RMSNorm(x, gamma=1/sqrt(d), eps/d); the op applies the 1/sqrt(d) query scale.
      constexpr float l2_norm_epsilon = 1e-6f;
      const ops::RMSNorm l2norm(l2_norm_epsilon / _key_dim);
      l2norm(_l2_gamma, q, q);
      l2norm(_l2_gamma, k, k);

      a.reshape({batch, steps, _value_heads});
      b.reshape(a.shape());
      ops::GatedDeltaGates()(a, b, _neg_exp_a_log, _dt_bias);

      StorageView core(DataType::FLOAT32, device);
      ops::GatedDeltaNet()(q, k, v, a, b, *state, core);
      const ops::RMSNorm gated_norm(_epsilon);
      gated_norm(_norm_gamma, core, core);
      ops::Swish()(z, z);
      z.reshape(core.shape());
      ops::Mul()(core, z, core);
      core.reshape({batch, steps, value_width});
      if (input.dtype() != DataType::FLOAT32)
        core = core.to(input.dtype());
      _out_proj(core, output, &input);
    }

  }
}
