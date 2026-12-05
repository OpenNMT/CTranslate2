#pragma once

#include "ctranslate2/models/model.h"

namespace ctranslate2 {
  namespace models {

    // T5Gemma2 has large post-norm scales that overflow the FP16 residual stream.
    // On MPS with FP16 compute, keep its activation graph in FP32 while native
    // Metal projections read the original FP16 model matrices.
    inline bool use_float32_activations(const Model& model, Device device) {
      return device == Device::MPS
        && model.effective_compute_type() == ComputeType::FLOAT16
        && model.get_variable_if_exists("decoder/layer_0/post_feedforward_layer_norm/gamma")
        && (model.get_variable_if_exists("decoder/layer_0/self_attention/memory_kv/weight")
            || model.get_variable_if_exists("decoder/layer_0/self_attention/memory_kv/weight_packed"));
    }

  }
}
