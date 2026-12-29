#include "ctranslate2/ops/audio_embedding.h"

#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D, typename T>
    void AudioEmbedding::compute(const StorageView& ids, const StorageView* mask,
                                 const StorageView* text, const StorageView& audio,
                                 StorageView& output) const {
      mps::audio_embedding(output.dtype(), ids.data<int32_t>(), mask ? mask->data<int32_t>() : nullptr,
        text ? text->data<T>() : nullptr, audio.data<T>(), output.data<T>(), ids.dim(0), ids.dim(1),
        ids.dim(2), text ? text->dim(0) : 0, audio.dim(0) / ids.dim(1), audio.dim(1));
    }

#define DECLARE(T) template void AudioEmbedding::compute<Device::MPS, T>( \
      const StorageView&, const StorageView*, const StorageView*, const StorageView&, StorageView&) const;
    DECLARE(float)
    DECLARE(float16_t)
    DECLARE(bfloat16_t)
#undef DECLARE

  }
}
