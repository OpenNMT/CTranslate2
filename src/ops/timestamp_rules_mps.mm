#include "ctranslate2/ops/timestamp_rules.h"

#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D, typename T>
    void TimestampRules::compute(StorageView& logits, const StorageView& rules) const {
      mps::timestamp_rules(logits.dtype(), logits.data<T>(), rules.data<int32_t>(),
                           logits.dim(0), logits.dim(1), _timestamp_begin_id,
                           _timestamp_end_id, _mask_value);
    }

#define DECLARE_IMPL(T) \
    template void TimestampRules::compute<Device::MPS, T>(StorageView&, const StorageView&) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

#undef DECLARE_IMPL

  }
}
