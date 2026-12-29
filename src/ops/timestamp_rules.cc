#include "ctranslate2/ops/timestamp_rules.h"

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    TimestampRules::TimestampRules(const dim_t timestamp_begin_id,
                                   const dim_t timestamp_end_id,
                                   const float mask_value)
      : _timestamp_begin_id(timestamp_begin_id)
      , _timestamp_end_id(timestamp_end_id)
      , _mask_value(mask_value)
    {
    }

    void TimestampRules::operator()(StorageView& logits, const StorageView& rules) const {
      PROFILE("TimestampRules");
      DEVICE_AND_FLOAT_DISPATCH("TimestampRules", logits.device(), logits.dtype(),
                                (compute<D, T>(logits, rules)));
    }

  }
}
