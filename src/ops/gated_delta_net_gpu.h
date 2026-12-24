#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace ops {

    // The GPU recurrence behind GatedDeltaNet, also used by Drama 3. The strides are the distance
    // between time steps of q/k and of v, so they can also be views into one fused buffer. state is
    // [batch, heads, key_dim, value_dim] and output must already be sized.
    void gated_delta_gpu(const float* q, const float* k, const float* v, const float* log_decay,
                         const float* beta, StorageView& state, StorageView& output, dim_t steps,
                         dim_t key_heads, dim_t key_stride, dim_t value_stride);

  }
}
