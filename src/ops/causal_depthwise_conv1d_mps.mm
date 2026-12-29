#include "ctranslate2/ops/causal_depthwise_conv1d.h"
#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {

    template<>
    void CausalDepthwiseConv1D::compute<Device::MPS, float>(const StorageView& input,
                                                            const StorageView& weight,
                                                            const StorageView* bias,
                                                            StorageView& history,
                                                            StorageView& output) const {
      output.resize_as(input);
      if (!input.empty())
        mps::causal_depthwise_conv1d(input, weight, bias, history, output, _apply_silu);
    }

  }
}
