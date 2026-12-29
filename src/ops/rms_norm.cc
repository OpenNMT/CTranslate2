#include "ctranslate2/ops/rms_norm.h"

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    RMSNorm::RMSNorm(const float epsilon, const bool use_residual, const bool round_before_scale)
      : _epsilon(epsilon)
      , _use_residual(use_residual)
      , _round_before_scale(round_before_scale)
    {
    }

    void RMSNorm::operator()(const StorageView& gamma,
                             const StorageView& input,
                             StorageView& output) const {
      PROFILE("RMSNorm");

      if (gamma.size() != input.dim(-1))
        throw std::invalid_argument("RMSNorm: gamma must have size "
                                    + std::to_string(input.dim(-1)));

      output.resize_as(input);

      DEVICE_AND_FLOAT_DISPATCH("RMSNorm", input.device(), input.dtype(),
                                (compute<D, T>(gamma, input, output)));
    }

  }
}
