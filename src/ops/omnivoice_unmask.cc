#include "ctranslate2/ops/omnivoice_unmask.h"

#include <cmath>
#include <stdexcept>

#include "device_dispatch.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    OmniVoiceUnmask::OmniVoiceUnmask(int32_t mask_id, float guidance, float layer_penalty,
                                   float position_temperature, uint32_t seed, uint32_t step)
      : _mask_id(mask_id), _guidance(guidance), _layer_penalty(layer_penalty)
      , _position_temperature(position_temperature), _seed(seed), _step(step) {
      if (!std::isfinite(guidance) || !std::isfinite(layer_penalty)
          || !std::isfinite(position_temperature) || position_temperature < 0)
        throw std::invalid_argument("Invalid OmniVoice sampling parameters");
    }

    void OmniVoiceUnmask::operator()(const StorageView& logits, const StorageView& metadata,
                                    StorageView& ids, StorageView& invalid_logits) const {
      if (logits.dtype() != DataType::FLOAT32 || ids.dtype() != DataType::INT32
          || metadata.dtype() != DataType::INT32 || ids.rank() != 3
          || ids.dim(0) <= 0 || ids.dim(0) % 2 || ids.dim(1) <= 0 || ids.dim(2) <= 0
          || logits.rank() != 4 || logits.dim(0) != ids.dim(0)
          || logits.dim(1) != ids.dim(1) || logits.dim(2) != ids.dim(2)
          || logits.dim(3) <= 1 || _mask_id < 0 || _mask_id >= logits.dim(3)
          || metadata.shape() != Shape{ids.dim(0) / 2, 3})
        throw std::invalid_argument("OmniVoiceUnmask incompatible shapes or types");
      if (invalid_logits.dtype() != DataType::INT32 || invalid_logits.size() != 1
          || invalid_logits.device() != ids.device()
          || invalid_logits.device_index() != ids.device_index()
          || input_aliases_output(ids, invalid_logits)
          || input_aliases_output(logits, invalid_logits)
          || input_aliases_output(metadata, invalid_logits))
        throw std::invalid_argument("OmniVoiceUnmask requires a disjoint INT32 status flag");
      for (const auto* tensor : {&logits, &metadata}) {
        if (tensor->device() != ids.device() || tensor->device_index() != ids.device_index()
            || input_aliases_output(*tensor, ids))
          throw std::invalid_argument("OmniVoiceUnmask expects disjoint tensors on one device");
      }
      DEVICE_DISPATCH(ids.device(), (compute<D>(logits, metadata, ids, invalid_logits)));
    }

  }
}
