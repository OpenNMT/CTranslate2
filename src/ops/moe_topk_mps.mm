#include "ctranslate2/ops/moe_topk.h"
#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {
    template <>
    void MoeTopK::compute<Device::MPS, float>(const StorageView& logits,
                                              StorageView& indices,
                                              StorageView& weights) const {
      const bool normalize_selected = _signed_k > 0;
      const dim_t k = normalize_selected ? _signed_k : -_signed_k;
      indices.resize({logits.dim(0), k});
      weights.resize(indices.shape());
      mps::moe_topk(logits.data<float>(), indices.data<int32_t>(),
                    weights.data<float>(), logits.dim(0), logits.dim(1), k, normalize_selected);
    }
  } // namespace ops
} // namespace ctranslate2
