#include "ctranslate2/ops/rms_norm.h"

#ifdef CT2_USE_HIP
#include <hipcub/hipcub.hpp>
#include <hipcub/block/block_reduce.hpp>
#define cub hipcub
#else
#include <cub/block/block_reduce.cuh>
#endif

#include "cuda/helpers.h"
#include "cuda/utils.h"
#include "cuda/rounded_norm.h"

namespace ctranslate2 {
  namespace ops {

    constexpr dim_t num_threads = 512;

    // Give each row a warp and process four rows per block. Small rows do not
    // need the shared memory and block-wide synchronization of BlockReduce.
    template <typename T>
    __global__ void rms_norm_warp_kernel(const T* input,
                                         const T* gamma,
                                         T* output,
                                         dim_t rows,
                                         cuda::index_t depth,
                                         float epsilon,
                                         bool use_residual,
                                         bool round_before_scale) {
      const dim_t row = dim_t(blockIdx.x) * 4 + threadIdx.x / 32;
      if (row >= rows)
        return;
      const cuda::index_t lane = threadIdx.x % 32;
      input += row * depth;
      output += row * depth;

      float sum_squares = 0;
      for (cuda::index_t i = lane; i < depth; i += 32)
        sum_squares += float(input[i]) * float(input[i]);
#ifdef CT2_USE_HIP
      // width = 32 keeps each row in its own 32-lane group on 64-wide wavefronts.
      for (int offset = 16; offset > 0; offset /= 2)
        sum_squares += __shfl_down(sum_squares, offset, 32);
      const float inverse_rms = rsqrtf(__shfl(sum_squares, 0, 32) / depth + epsilon);
#else
      for (int offset = 16; offset > 0; offset /= 2)
        sum_squares += __shfl_down_sync(0xffffffffu, sum_squares, offset);
      const float inverse_rms = rsqrtf(__shfl_sync(0xffffffffu, sum_squares, 0) / depth + epsilon);
#endif

      for (cuda::index_t i = lane; i < depth; i += 32) {
        float value = float(input[i]) * inverse_rms;
        if (round_before_scale)
          value = float(T(value));
        if (use_residual)
          output[i] = value * (1 + float(gamma[i]));
        else
          output[i] = value * float(gamma[i]);
      }
    }

    template <int NumThreads = num_threads, typename T>
    __global__ void rms_norm_kernel(const T* input,
                                    const T* gamma,
                                    T* output,
                                    cuda::index_t depth,
                                    float epsilon,
                                    bool use_residual,
                                    bool round_before_scale) {
      typedef cub::BlockReduce<float, NumThreads> BlockReduce;
      __shared__ typename BlockReduce::TempStorage temp_storage;
      __shared__ float s_inv_rms;

      input += blockIdx.x * depth;
      output += blockIdx.x * depth;

      float sum_squares = 0;
      for (cuda::index_t i = threadIdx.x; i < depth; i += blockDim.x)
        sum_squares += float(input[i]) * float(input[i]);
      sum_squares = BlockReduce(temp_storage).Sum(sum_squares);

      if (threadIdx.x == 0)
        s_inv_rms = rsqrtf(sum_squares / depth + epsilon);

      __syncthreads();

      for (cuda::index_t i = threadIdx.x; i < depth; i += blockDim.x) {
        float value = float(input[i]) * s_inv_rms;
        if (round_before_scale)
          value = float(T(value));
        output[i] = value * (use_residual ? 1 + float(gamma[i]) : float(gamma[i]));
      }
    }

    template <Device D, typename T>
    void RMSNorm::compute(const StorageView& gamma,
                          const StorageView& input,
                          StorageView& output) const {
      const dim_t depth = input.dim(-1);
      const dim_t batch_size = input.size() / depth;
      // Fewer rows cannot amortize the extra per-warp work at larger depths.
      const bool fast_rounded = !_round_before_scale || cuda::use_fast_rounded_norm();
      bool use_warp = depth <= 256 && batch_size >= 512 && fast_rounded;
#ifdef CT2_USE_HIP
      // Preserve the currently qualified ROCm dispatch while extending CUDA's
      // rounded Qwen3 path. Both kernels retain width-32 HIP shuffles.
      use_warp = use_warp && !_round_before_scale;
#endif
      if (use_warp) {
        rms_norm_warp_kernel<<<(batch_size + 3) / 4, 128, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(input.data<T>()),
          cuda::device_cast(gamma.data<T>()),
          cuda::device_cast(output.data<T>()),
          batch_size, depth, _epsilon, _use_residual, _round_before_scale);
        return;
      }
#ifndef CT2_USE_HIP
      // Qwen3's 1024-wide rounded rows give each of 128 threads eight values.
      // Four warps avoid the sixteen-warp reduction/barrier of the fallback.
      if (_round_before_scale && fast_rounded && depth == 1024) {
        rms_norm_kernel<128><<<batch_size, 128, 0, cuda::get_cuda_stream()>>>(
            cuda::device_cast(input.data<T>()), cuda::device_cast(gamma.data<T>()),
            cuda::device_cast(output.data<T>()), depth, _epsilon, _use_residual,
            _round_before_scale);
        return;
      }
#endif
      rms_norm_kernel<<<batch_size, num_threads, 0, cuda::get_cuda_stream()>>>(
        cuda::device_cast(input.data<T>()),
        cuda::device_cast(gamma.data<T>()),
        cuda::device_cast(output.data<T>()),
        depth,
        _epsilon,
        _use_residual,
        _round_before_scale);
    }

#define DECLARE_IMPL(T)                                                 \
    template void RMSNorm::compute<Device::CUDA, T>(const StorageView&, \
                                                    const StorageView&, \
                                                    StorageView&) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}
