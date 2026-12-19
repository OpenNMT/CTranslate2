#include "ctranslate2/ops/audio_embedding.h"

#include "cpu/parallel.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D, typename T>
    void AudioEmbedding::compute(const StorageView& ids, const StorageView* audio_mask,
                                 const StorageView* text_weight,
                                 const StorageView& audio_weight,
                                 StorageView& output) const {
      const auto* input = ids.data<int32_t>();
      const auto* mask = audio_mask ? audio_mask->data<int32_t>() : nullptr;
      const auto* text = text_weight ? text_weight->data<T>() : nullptr;
      const auto* audio = audio_weight.data<T>();
      auto* out = output.data<T>();
      const dim_t books = ids.dim(1), time = ids.dim(2), depth = output.dim(2);
      const dim_t vocab = audio_weight.dim(0) / books;
      cpu::parallel_for(0, ids.dim(0) * time, 1, [&](dim_t begin, dim_t end) {
        for (dim_t row = begin; row < end; ++row) {
          const dim_t b = row / time, t = row % time;
          for (dim_t d = 0; d < depth; ++d) {
            float value = 0;
            if (mask && !mask[row])
              value = text[input[b * books * time + t] * depth + d];
            else
              for (dim_t c = 0; c < books; ++c)
                value += float(audio[(c * vocab + input[(b * books + c) * time + t]) * depth + d]);
            out[row * depth + d] = T(value);
          }
        }
      });
    }

    template void AudioEmbedding::compute<Device::CPU, float>(
      const StorageView&, const StorageView*, const StorageView*, const StorageView&, StorageView&) const;

  }
}
