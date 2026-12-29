#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    class RMSNorm : public Op {
    public:
      // Some source graphs cast normalized activations before multiplying gamma.
      // Keep this opt-in so existing converted models retain their numerics.
      RMSNorm(const float epsilon = 1e-6, const bool use_residual = false,
              const bool round_before_scale = false);

      void operator()(const StorageView& gamma,
                      const StorageView& input,
                      StorageView& output) const;

    private:
      template <Device D, typename T>
      void compute(const StorageView& gamma,
                   const StorageView& input,
                   StorageView& output) const;

      const float _epsilon;
      const bool _use_residual;
      const bool _round_before_scale;
    };

  }
}
