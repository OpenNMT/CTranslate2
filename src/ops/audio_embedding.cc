#include "ctranslate2/ops/audio_embedding.h"

#include <stdexcept>

#include "dispatch.h"
#include "storage_view_overlap.h"
#include "type_dispatch.h"

namespace ctranslate2 {
  namespace ops {

    void AudioEmbedding::operator()(const StorageView& ids, const StorageView& audio_mask,
                                    const StorageView& text_weight,
                                    const StorageView& audio_weight,
                                    StorageView& output) const {
      compute_checked(ids, &audio_mask, &text_weight, audio_weight, output);
    }

    void AudioEmbedding::operator()(const StorageView& ids, const StorageView& audio_weight,
                                    StorageView& output) const {
      compute_checked(ids, nullptr, nullptr, audio_weight, output);
    }

    void AudioEmbedding::compute_checked(const StorageView& ids, const StorageView* audio_mask,
                                         const StorageView* text_weight,
                                         const StorageView& audio_weight, StorageView& output) const {
      PROFILE("AudioEmbedding");
      if (ids.dtype() != DataType::INT32 || ids.rank() != 3 || ids.dim(1) <= 0
          || audio_weight.rank() != 2 || audio_weight.dim(1) <= 0
          || audio_weight.dim(0) <= 0 || audio_weight.dim(0) % ids.dim(1)
          || (audio_mask && (audio_mask->dtype() != DataType::INT32
              || audio_mask->shape() != Shape{ids.dim(0), ids.dim(2)}))
          || (text_weight && (text_weight->rank() != 2 || text_weight->dim(0) <= 0
              || text_weight->dim(1) != audio_weight.dim(1))))
        throw std::invalid_argument("AudioEmbedding incompatible shapes or ID types");
      for (const auto* tensor : {&ids, audio_mask, text_weight, &audio_weight}) {
        if (tensor && (tensor->device() != output.device()
            || tensor->device_index() != output.device_index()
            || input_aliases_output(*tensor, output)))
          throw std::invalid_argument("AudioEmbedding requires disjoint output on the same device");
      }
      if (!is_float_type(output.dtype()) || audio_weight.dtype() != output.dtype()
          || (text_weight && text_weight->dtype() != output.dtype()))
        throw std::invalid_argument("AudioEmbedding requires matching floating-point weights");
      output.resize({ids.dim(0), ids.dim(2), audio_weight.dim(1)});
      if (output.empty())
        return;
      DEVICE_AND_FLOAT_DISPATCH("AudioEmbedding", output.device(), output.dtype(),
        (compute<D, T>(ids, audio_mask, text_weight, audio_weight, output)));
    }

  }
}
