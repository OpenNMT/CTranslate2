#pragma once

#include "ctranslate2/layers/common.h"

namespace ctranslate2 {
  namespace layers {

    // Qwen3.5-style gated DeltaNet token mixer: pre-norm, fused input projection, causal depthwise
    // convolution, L2-normalized q/k, gated delta rule, gated RMSNorm and output projection with
    // residual. The recurrent state and conv history are float32 and owned by the caller.
    class GatedDeltaNetAttention : public Layer {
    public:
      GatedDeltaNetAttention(const models::Model& model, const std::string& scope);

      DataType output_type() const override {
        return _out_proj.output_type();
      }

      dim_t output_size() const override {
        return _out_proj.output_size();
      }

      // input is [batch, time, hidden]. Null or mismatched caches start from zero, so the layer
      // also works statelessly (full-sequence scoring).
      void operator()(const StorageView& input,
                      StorageView* conv_history,
                      StorageView* state,
                      StorageView& output) const;

    private:
      const LayerNorm _layer_norm;
      const Dense _in_proj;  // Output layout: [qkv | z | b | a].
      const Dense _out_proj;
      const dim_t _key_heads, _value_heads, _key_dim, _value_dim, _kernel;
      const dim_t _conv_channels;
      const float _epsilon;
      const StorageView _conv_kernel;
      const StorageView _neg_exp_a_log;
      const StorageView _dt_bias;
      const StorageView _norm_gamma;
      const StorageView _l2_gamma;
    };

  }
}
