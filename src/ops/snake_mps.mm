#include "ctranslate2/ops/snake.h"
#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {
    template <>
    void Snake::compute<Device::MPS, float>(const StorageView& x, const StorageView& alpha,
                                           StorageView& y) const {
      y.resize_as(x);
      if (!x.empty())
        mps::snake(x.data<float>(), alpha.data<float>(), y.data<float>(),
                    x.size(), x.dim(1), x.dim(2));
    }
  }
}
