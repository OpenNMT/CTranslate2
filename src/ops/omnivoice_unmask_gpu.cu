#include "ctranslate2/ops/omnivoice_unmask.h"

#include <thrust/sort.h>

#include "cuda/helpers.h"
#include "cuda/utils.h"
#include "omnivoice_sampling.h"

namespace ctranslate2 {
  namespace ops {
    namespace {
      __global__ void predict_kernel(const float* logits, const int32_t* meta,
                                     const int32_t* ids, float* scores, int32_t* predictions,
                                     int32_t* order, int32_t* invalid_logits, dim_t batch, dim_t books, dim_t time,
                                     dim_t vocab, int32_t mask_id, float guidance,
                                     float penalty, float temperature, uint32_t seed, uint32_t step) {
        const dim_t depth = books * time;
        for (dim_t row = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; row < batch * depth;
             row += dim_t(blockDim.x) * gridDim.x) {
          const dim_t b = row / depth, p = row % depth, length = meta[b * 3 + 1];
          scores[row] = -INFINITY;
          predictions[row] = 0;
          order[row] = int32_t(p);
          if (p >= books * length) continue;
          const dim_t c = p / length, t = p % length, start = meta[b * 3];
          const dim_t cond = (b * books + c) * time + start + t;
          const dim_t uncond = ((b + batch) * books + c) * time + t;
          float score;
          int32_t prediction;
          omnivoice_predict(logits + cond * vocab, logits + uncond * vocab,
                            vocab, mask_id, guidance, prediction, score);
          if (prediction == mask_id) atomicExch(invalid_logits, 1);
          predictions[row] = prediction;
          score -= c * penalty;
          if (temperature > 0)
            score = score / temperature + omnivoice_gumbel(seed, step,
                                                          uint32_t(b * depth + c * time + t));
          if (ids[cond] == mask_id) scores[row] = score;
        }
      }

      struct PositionOrder {
        const float* scores;
        __host__ __device__ bool operator()(int32_t a, int32_t b) const {
          return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
        }
      };

      __global__ void update_kernel(const int32_t* meta, const int32_t* order,
                                    const int32_t* predictions, int32_t* ids,
                                    dim_t batch, dim_t books, dim_t time) {
        const dim_t depth = books * time;
        for (dim_t row = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; row < batch * depth;
             row += dim_t(blockDim.x) * gridDim.x) {
          const dim_t b = row / depth, j = row % depth;
          if (j >= meta[b * 3 + 2]) continue;
          const dim_t p = order[row], length = meta[b * 3 + 1];
          const dim_t c = p / length, t = p % length;
          const int32_t value = predictions[b * depth + p];
          ids[(b * books + c) * time + meta[b * 3] + t] = value;
          ids[((b + batch) * books + c) * time + t] = value;
        }
      }
    }

    template <>
    void OmniVoiceUnmask::compute<Device::CUDA>(const StorageView& logits,
                                               const StorageView& metadata,
                                               StorageView& ids, StorageView& invalid_logits) const {
      const dim_t batch = ids.dim(0) / 2, books = ids.dim(1), time = ids.dim(2);
      const dim_t depth = books * time, size = batch * depth;
      StorageView scores({batch, depth}, DataType::FLOAT32, Device::CUDA);
      StorageView predictions({batch, depth}, DataType::INT32, Device::CUDA);
      StorageView order({batch, depth}, DataType::INT32, Device::CUDA);
      const auto blocks = std::min(dim_t(65535), (size + 255) / 256);
      predict_kernel<<<blocks, 256, 0, cuda::get_cuda_stream()>>>(
        logits.data<float>(), metadata.data<int32_t>(), ids.data<int32_t>(),
        scores.data<float>(), predictions.data<int32_t>(), order.data<int32_t>(),
        invalid_logits.data<int32_t>(),
        batch, books, time, logits.dim(3), _mask_id, _guidance, _layer_penalty,
        _position_temperature, _seed, _step);
      CUDA_CHECK(cudaGetLastError());
      for (dim_t b = 0; b < batch; ++b)
        THRUST_CALL(thrust::sort, order.data<int32_t>() + b * depth,
                    order.data<int32_t>() + (b + 1) * depth,
                    PositionOrder{scores.data<float>() + b * depth});
      update_kernel<<<blocks, 256, 0, cuda::get_cuda_stream()>>>(
        metadata.data<int32_t>(), order.data<int32_t>(), predictions.data<int32_t>(),
        ids.data<int32_t>(), batch, books, time);
      CUDA_CHECK(cudaGetLastError());
    }

  }
}
