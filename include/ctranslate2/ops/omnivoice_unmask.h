#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    // One non-autoregressive generation step. Metadata rows contain the
    // conditional target start, target length, number of positions to fill, and request seed (uint32 bits).
    // Conditional and unconditional sequences occupy the first/second batch halves.
    // Metadata may be on the host or the input device. Host metadata avoids a
    // readback for validation. Requires start >= 0, length > 0,
    // start + length <= time, and 0 <= k <= books * length.
    class OmniVoiceUnmask : public Op {
    public:
      OmniVoiceUnmask(int32_t mask_id, float guidance, float layer_penalty,
                     float position_temperature, uint32_t step);
      void operator()(const StorageView& logits, const StorageView& metadata,
                      StorageView& ids, StorageView& invalid_logits) const;

    private:
      template <Device D>
      void compute(const StorageView& logits, const StorageView& metadata,
                   StorageView& ids, StorageView& invalid_logits) const;
      int32_t _mask_id;
      float _guidance, _layer_penalty, _position_temperature;
      uint32_t _step;
    };

  }
}
