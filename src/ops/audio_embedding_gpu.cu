#include "ctranslate2/ops/audio_embedding.h"

#include "cuda/helpers.h"
#include "cuda/utils.h"

namespace ctranslate2 {
  namespace ops {
    namespace {
      template <typename T>
      __global__ void audio_embedding_kernel(const int32_t* ids, const int32_t* mask,
                                             const T* text, const T* audio, T* output,
                                             dim_t size, dim_t books, dim_t time,
                                             dim_t depth, dim_t vocab) {
        for (dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size;
             i += dim_t(blockDim.x) * gridDim.x) {
          const dim_t row = i / depth, d = i % depth;
          const dim_t b = row / time, t = row % time;
          float value = 0;
          if (mask && !mask[row])
            value = float(text[ids[b * books * time + t] * depth + d]);
          else
            for (dim_t c = 0; c < books; ++c)
              value += float(audio[(c * vocab + ids[(b * books + c) * time + t]) * depth + d]);
          output[i] = T(value);
        }
      }
    }

    template <Device D, typename T>
    void AudioEmbedding::compute(const StorageView& ids, const StorageView* audio_mask,
                                 const StorageView* text_weight, const StorageView& audio_weight,
                                 StorageView& output) const {
      const auto blocks = std::min(dim_t(65535), (output.size() + 255) / 256);
      audio_embedding_kernel<<<blocks, 256, 0, cuda::get_cuda_stream()>>>(
        ids.data<int32_t>(), audio_mask ? audio_mask->data<int32_t>() : nullptr,
        text_weight ? cuda::device_cast(text_weight->data<T>()) : nullptr,
        cuda::device_cast(audio_weight.data<T>()),
        cuda::device_cast(output.data<T>()), output.size(), ids.dim(1), ids.dim(2),
        output.dim(2), audio_weight.dim(0) / ids.dim(1));
      CUDA_CHECK(cudaGetLastError());
    }

#define DECLARE(T) template void AudioEmbedding::compute<Device::CUDA, T>( \
      const StorageView&, const StorageView*, const StorageView*, const StorageView&, StorageView&) const;
    DECLARE(float)
    DECLARE(float16_t)
    DECLARE(bfloat16_t)
#undef DECLARE

  }
}
