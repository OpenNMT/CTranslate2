#include "ctranslate2/ops/omnivoice_unmask.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <vector>

#include "cpu/parallel.h"
#include "omnivoice_sampling.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D>
    void OmniVoiceUnmask::compute(const StorageView& logits, const StorageView& metadata,
                                  StorageView& ids, StorageView& invalid_logits) const {
      const dim_t batch = ids.dim(0) / 2, books = ids.dim(1), time = ids.dim(2);
      const dim_t vocab = logits.dim(3);
      auto* tokens = ids.data<int32_t>();
      const auto* data = logits.data<float>();
      const auto* meta = metadata.data<int32_t>();
      std::atomic<bool> invalid{false};
      cpu::parallel_for(0, batch, 1, [&](dim_t begin, dim_t end) {
        for (dim_t b = begin; b < end; ++b) {
          const dim_t start = meta[b * 4], length = meta[b * 4 + 1];
          const dim_t count = books * length, k = meta[b * 4 + 2];
          std::vector<int32_t> predictions(count), order(count);
          std::vector<float> scores(count);
          std::iota(order.begin(), order.end(), 0);
          for (dim_t p = 0; p < count; ++p) {
            const dim_t c = p / length, t = p % length;
            const dim_t cond = (b * books + c) * time + start + t;
            const dim_t uncond = ((b + batch) * books + c) * time + t;
            omnivoice_predict(data + cond * vocab, data + uncond * vocab,
                              vocab, _mask_id, _guidance, predictions[p], scores[p]);
            if (predictions[p] == _mask_id) invalid.store(true, std::memory_order_relaxed);
            scores[p] -= c * _layer_penalty;
            if (_position_temperature > 0)
              scores[p] = scores[p] / _position_temperature
                + omnivoice_gumbel(uint32_t(meta[b * 4 + 3]), _step, uint32_t(c * length + t));
            if (tokens[cond] != _mask_id)
              scores[p] = -INFINITY;
          }
          std::partial_sort(order.begin(), order.begin() + k, order.end(),
            [&](int32_t a, int32_t b) { return scores[a] > scores[b]
              || (scores[a] == scores[b] && a < b); });
          for (dim_t j = 0; j < k; ++j) {
            const dim_t p = order[j], c = p / length, t = p % length;
            tokens[(b * books + c) * time + start + t] = predictions[p];
            tokens[((b + batch) * books + c) * time + t] = predictions[p];
          }
        }
      });
      if (invalid.load(std::memory_order_relaxed)) invalid_logits.data<int32_t>()[0] = 1;
    }

    template void OmniVoiceUnmask::compute<Device::CPU>(
      const StorageView&, const StorageView&, StorageView&, StorageView&) const;

  }
}
