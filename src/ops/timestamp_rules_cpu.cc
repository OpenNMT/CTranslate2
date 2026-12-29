#include "ctranslate2/ops/timestamp_rules.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "cpu/parallel.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D, typename T>
    void TimestampRules::compute(StorageView& logits, const StorageView& rules) const {
      const dim_t batch_size = logits.dim(0);
      const dim_t vocabulary_size = logits.dim(1);
      const T mask = static_cast<T>(_mask_value);

      cpu::parallel_for(0, batch_size, 1, [&](dim_t begin, dim_t end) {
        for (dim_t b = begin; b < end; ++b) {
          T* x = logits.data<T>() + b * vocabulary_size;
          const int32_t* rule = rules.data<int32_t>() + b * rule_size;

          for (dim_t r = 0; r < max_ranges; ++r) {
            const dim_t range_begin = std::max<dim_t>(rule[2 * r], 0);
            const dim_t range_end = std::min<dim_t>(rule[2 * r + 1], vocabulary_size);
            for (dim_t i = range_begin; i < range_end; ++i)
              x[i] = mask;
          }

          if (!rule[2 * max_ranges])
            continue;

          // Comparing log probs is comparing logits: both sides share the softmax normalizer.
          float max_text = std::numeric_limits<float>::lowest();
          for (dim_t i = 0; i < _timestamp_begin_id; ++i)
            max_text = std::max(max_text, float(x[i]));

          float max_timestamp = std::numeric_limits<float>::lowest();
          for (dim_t i = _timestamp_begin_id; i <= _timestamp_end_id; ++i)
            max_timestamp = std::max(max_timestamp, float(x[i]));
          float sum_timestamp = 0;
          for (dim_t i = _timestamp_begin_id; i <= _timestamp_end_id; ++i)
            sum_timestamp += std::exp(float(x[i]) - max_timestamp);

          if (max_timestamp + std::log(sum_timestamp) > max_text) {
            for (dim_t i = 0; i < _timestamp_begin_id; ++i)
              x[i] = mask;
          }
        }
      });
    }

#define DECLARE_IMPL(T)                                                 \
    template void TimestampRules::compute<Device::CPU, T>(StorageView&, \
                                                          const StorageView&) const;

    DECLARE_IMPL(float)

  }
}
