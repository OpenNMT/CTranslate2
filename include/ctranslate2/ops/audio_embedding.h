#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    // Hybrid text/RVQ embeddings. IDs are [batch, codebooks, time], and the
    // INT32 audio mask is [batch, time]. Text positions use codebook zero.
    class AudioEmbedding : public Op {
    public:
      void operator()(const StorageView& ids, const StorageView& audio_mask,
                      const StorageView& text_weight, const StorageView& audio_weight,
                      StorageView& output) const;

      // Sum RVQ codebooks directly, without text weights or an audio mask.
      void operator()(const StorageView& ids, const StorageView& audio_weight,
                      StorageView& output) const;

    private:
      void compute_checked(const StorageView& ids, const StorageView* audio_mask,
                           const StorageView* text_weight, const StorageView& audio_weight,
                           StorageView& output) const;
      template <Device D, typename T>
      void compute(const StorageView& ids, const StorageView* audio_mask,
                   const StorageView* text_weight, const StorageView& audio_weight,
                   StorageView& output) const;
    };

  }
}
