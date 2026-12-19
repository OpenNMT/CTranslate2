#include "ctranslate2/ops/omnivoice_unmask.h"

#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {
    template <>
    void OmniVoiceUnmask::compute<Device::MPS>(const StorageView& logits,
                                             const StorageView& metadata,
                                             StorageView& ids, StorageView& invalid_logits) const {
      mps::omnivoice_unmask(logits.data<float>(), metadata.data<int32_t>(), ids.data<int32_t>(),
                            ids.dim(0) / 2, ids.dim(1), ids.dim(2), logits.dim(3),
                            _mask_id, _guidance, _layer_penalty, _position_temperature,
                            _seed, _step, invalid_logits.data<int32_t>());
    }
  }
}
