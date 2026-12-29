#include "ctranslate2/ops/omnivoice_unmask.h"

#include <cmath>
#include <limits>
#include <stdexcept>

#include "device_dispatch.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    OmniVoiceUnmask::OmniVoiceUnmask(int32_t mask_id, float guidance, float layer_penalty,
                                   float position_temperature, uint32_t step)
      : _mask_id(mask_id), _guidance(guidance), _layer_penalty(layer_penalty)
      , _position_temperature(position_temperature), _step(step) {
      if (!std::isfinite(guidance) || !std::isfinite(layer_penalty)
          || !std::isfinite(position_temperature) || position_temperature < 0)
        throw std::invalid_argument("Invalid OmniVoice sampling parameters");
    }

    void OmniVoiceUnmask::operator()(const StorageView& logits, const StorageView& metadata,
                                    StorageView& ids, StorageView& invalid_logits) const {
      if (logits.dtype() != DataType::FLOAT32 || ids.dtype() != DataType::INT32
          || metadata.dtype() != DataType::INT32 || ids.rank() != 3
          || ids.dim(0) <= 0 || ids.dim(0) % 2 || ids.dim(1) <= 0 || ids.dim(2) <= 0
          || ids.dim(1) > std::numeric_limits<int32_t>::max() / ids.dim(2)
          || logits.rank() != 4 || logits.dim(0) != ids.dim(0)
          || logits.dim(1) != ids.dim(1) || logits.dim(2) != ids.dim(2)
          || logits.dim(3) <= 1 || _mask_id < 0 || _mask_id >= logits.dim(3)
          || metadata.shape() != Shape{ids.dim(0) / 2, 4}
          || !logits.buffer() || !ids.buffer() || !metadata.buffer())
        throw std::invalid_argument("OmniVoiceUnmask incompatible shapes or types");
      if (invalid_logits.dtype() != DataType::INT32 || invalid_logits.size() != 1
          || !invalid_logits.buffer()
          || invalid_logits.device() != ids.device()
          || invalid_logits.device_index() != ids.device_index()
          || input_aliases_output(ids, invalid_logits)
          || input_aliases_output(logits, invalid_logits)
          || input_aliases_output(metadata, invalid_logits))
        throw std::invalid_argument("OmniVoiceUnmask requires a disjoint INT32 status flag");
      for (const auto* tensor : {&logits, &metadata}) {
        const bool host_metadata = tensor == &metadata && tensor->device() == Device::CPU;
        if ((!host_metadata && (tensor->device() != ids.device()
                                || tensor->device_index() != ids.device_index()))
            || input_aliases_output(*tensor, ids))
          throw std::invalid_argument("OmniVoiceUnmask expects disjoint tensors on one device or host metadata");
      }
      // Generation already builds metadata on the host. Validate it before the
      // upload to avoid a device-to-host synchronization on every sampling step.
      StorageView host_metadata(DataType::INT32);
      const StorageView* checked_metadata = &metadata;
      if (metadata.device() != Device::CPU) {
        host_metadata = metadata.to(Device::CPU);
        synchronize_stream(metadata.device());
        checked_metadata = &host_metadata;
      }
      const auto* rows = checked_metadata->data<int32_t>();
      for (dim_t b = 0; b < ids.dim(0) / 2; ++b) {
        const dim_t start = rows[b * 4], length = rows[b * 4 + 1], k = rows[b * 4 + 2];
        if (start < 0 || length <= 0 || start > ids.dim(2)
            || length > ids.dim(2) - start || k < 0 || k > ids.dim(1) * length)
          throw std::invalid_argument("OmniVoiceUnmask metadata values are out of range");
      }
      StorageView device_metadata(DataType::INT32, ids.device());
      const StorageView* dispatch_metadata = &metadata;
      if (metadata.device() != ids.device()) {
        device_metadata = metadata.to(ids.device());
        dispatch_metadata = &device_metadata;
      }
      DEVICE_DISPATCH(ids.device(), (compute<D>(logits, *dispatch_metadata, ids, invalid_logits)));
    }

  }
}
