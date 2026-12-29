#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    // Applies Whisper's timestamp rules to the logits, in place and for all batches at once.
    // Each row of `rules` holds max_ranges [begin, end) ranges of token ids to mask, then a flag:
    // when set, the text tokens are also masked if the total probability of the timestamp tokens
    // is higher than the probability of any text token.
    class TimestampRules : public Op {
    public:
      static constexpr dim_t max_ranges = 3;
      static constexpr dim_t rule_size = 2 * max_ranges + 1;

      TimestampRules(const dim_t timestamp_begin_id,
                     const dim_t timestamp_end_id,
                     const float mask_value);

      void operator()(StorageView& logits, const StorageView& rules) const;

    private:
      const dim_t _timestamp_begin_id;
      const dim_t _timestamp_end_id;
      const float _mask_value;

      template <Device D, typename T>
      void compute(StorageView& logits, const StorageView& rules) const;
    };

  }
}
