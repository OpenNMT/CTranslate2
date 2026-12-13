#include "ctranslate2/ops/omnivoice_unmask.h"

#include <thrust/sort.h>

#include "cuda/helpers.h"
#include "cuda/utils.h"
#include "omnivoice_sampling.h"

namespace ctranslate2 {
  namespace ops {
    namespace {
#ifndef CT2_USE_HIP
      // One warp cooperates on a codebook position, reading adjacent classes.
      __global__ void predict_warp_kernel(const float* logits, const int32_t* meta,
                                          const int32_t* ids, float* scores,
                                          int32_t* predictions, int32_t* order,
                                          int32_t* invalid_logits, dim_t batch,
                                          dim_t books, dim_t time, dim_t vocab,
                                          int32_t mask_id, float guidance, float penalty,
                                          float temperature, uint32_t seed, uint32_t step) {
        constexpr unsigned int lanes = 0xffffffffu;
        const int lane = threadIdx.x % 32;
        const dim_t depth = books * time;
        for (dim_t row = (dim_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
             row < batch * depth; row += dim_t(blockDim.x / 32) * gridDim.x) {
          const dim_t b = row / depth, p = row % depth, length = meta[b * 3 + 1];
          if (lane == 0) {
            scores[row] = -INFINITY;
            predictions[row] = 0;
            order[row] = int32_t(p);
          }
          if (p >= books * length)
            continue;
          const dim_t c = p / length, t = p % length;
          const dim_t cond = (b * books + c) * time + meta[b * 3] + t;
          const dim_t uncond = ((b + batch) * books + c) * time + t;
          const auto* conditional = logits + cond * vocab;
          const auto* unconditional = logits + uncond * vocab;
          float maximum = -INFINITY, best = -INFINITY;
          int32_t prediction = 0x7fffffff;
          bool invalid = false;
          for (dim_t v = lane; v < vocab; v += 32) {
            const float value = guidance == 0 ? conditional[v]
              : conditional[v] + guidance * (conditional[v] - unconditional[v]);
            invalid |= !isfinite(value);
            maximum = fmaxf(maximum, value);
            if (v != mask_id && (value > best || (value == best && v < prediction))) {
              best = value;
              prediction = int32_t(v);
            }
          }
          if (__any_sync(lanes, invalid)) {
            if (lane == 0)
              atomicExch(invalid_logits, 1);
            continue;
          }
          for (int offset = 16; offset > 0; offset /= 2) {
            maximum = fmaxf(maximum, __shfl_down_sync(lanes, maximum, offset));
            const float other_best = __shfl_down_sync(lanes, best, offset);
            const int32_t other_index = __shfl_down_sync(lanes, prediction, offset);
            if (other_best > best || (other_best == best && other_index < prediction)) {
              best = other_best;
              prediction = other_index;
            }
          }
          maximum = __shfl_sync(lanes, maximum, 0);
          float sum = 0;
          for (dim_t v = lane; v < vocab; v += 32) {
            const float value = guidance == 0 ? conditional[v]
              : conditional[v] + guidance * (conditional[v] - unconditional[v]);
            sum += expf(value - maximum);
          }
          for (int offset = 16; offset > 0; offset /= 2)
            sum += __shfl_down_sync(lanes, sum, offset);
          if (lane == 0) {
            predictions[row] = prediction;
            float score = best - maximum - logf(sum) - c * penalty;
            if (temperature > 0)
              score = score / temperature + omnivoice_gumbel(
                seed, step, uint32_t(b * depth + c * time + t));
            if (ids[cond] == mask_id)
              scores[row] = score;
          }
        }
      }
#endif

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
#ifndef CT2_USE_HIP
      const auto prediction_blocks = std::min(dim_t(65535), (size + 7) / 8);
      predict_warp_kernel<<<prediction_blocks, 256, 0, cuda::get_cuda_stream()>>>(
#else
      predict_kernel<<<blocks, 256, 0, cuda::get_cuda_stream()>>>(
#endif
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
