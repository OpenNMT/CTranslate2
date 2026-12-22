#pragma once

#include "ctranslate2/ops/op.h"

namespace ctranslate2 {
  namespace ops {

    // Applies recurrent gated-delta attention, updating state in place.
    class GatedDeltaNet : public Op {
    public:
      void operator()(const StorageView& query, const StorageView& key, const StorageView& value,
                      const StorageView& log_decay, const StorageView& beta, StorageView& state,
                      StorageView& output) const;

    private:
      template <Device D, typename T>
      void compute(const StorageView& query, const StorageView& key, const StorageView& value,
                   const StorageView& log_decay, const StorageView& beta, StorageView& state,
                   StorageView& output) const;

      void validate_input(const StorageView& query, const StorageView& key,
                          const StorageView& value, const StorageView& log_decay,
                          const StorageView& beta, const StorageView& state,
                          const StorageView& output) const;
    };


#ifdef CT2_WITH_CUDA
    // The GPU recurrence behind GatedDeltaNet. The strides are the distance between time steps of
    // q/k and of v, so they can also be views into one fused buffer. state is
    // [batch, heads, key_dim, value_dim] and output must already be sized.
    void gated_delta_gpu(const float* q, const float* k, const float* v, const float* log_decay,
                         const float* beta, StorageView& state, StorageView& output, dim_t steps,
                         dim_t key_heads, dim_t key_stride, dim_t value_stride);
#endif

    // Prepares GatedDeltaNet gates in place (float32): a <- neg_exp_a_log * softplus(a + dt_bias)
    // and b <- sigmoid(b). a and b are [..., heads]; the parameters are [heads].
    class GatedDeltaGates : public Op {
    public:
      void operator()(StorageView& a, StorageView& b, const StorageView& neg_exp_a_log,
                      const StorageView& dt_bias) const;

    private:
      template <Device D>
      void compute(StorageView& a, StorageView& b, const StorageView& neg_exp_a_log,
                   const StorageView& dt_bias) const;
    };

  }
}
