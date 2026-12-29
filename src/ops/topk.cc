#include "ctranslate2/ops/topk.h"

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    TopK::TopK(dim_t k, dim_t axis)
      : _k(k) {
      if (axis != -1)
        throw std::invalid_argument("unsupported topk axis " + std::to_string(axis));
    }

    void TopK::operator()(const StorageView& x, StorageView& values, StorageView& indices) const {
      PROFILE("TopK");
      const dim_t depth = x.dim(-1);
      if (depth == 0)
        throw std::invalid_argument("TopK requires a non-empty last dimension");
      if (_k <= 0 || _k > depth)
        throw std::invalid_argument("TopK: k (" + std::to_string(_k)
                                    + ") must be between 1 and the size of the last dimension ("
                                    + std::to_string(depth) + ")");
      const dim_t batch_size = x.size() / depth;
      values.resize({batch_size, _k});
      indices.resize({batch_size, _k});

      DEVICE_AND_FLOAT_DISPATCH("TopK", x.device(), x.dtype(),
                                (compute<D, T, int32_t>(x, values, indices)));
    }

  }
}
