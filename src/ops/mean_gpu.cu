#include "ctranslate2/ops/mean.h"

#ifdef CT2_USE_HIP
#include <hipcub/hipcub.hpp>
#include <hipcub/block/block_reduce.hpp>
#define cub hipcub
#else
#include <cub/block/block_reduce.cuh>
#endif

#include "type_dispatch.h"
#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {

    constexpr dim_t num_threads = 256;

#ifndef CT2_USE_HIP
    __global__ void sum_eight_half_slices(const half* input, half* output, dim_t slice_size) {
      const dim_t index = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= slice_size)
        return;

      // Read adjacent outputs together and preserve the block reduction's FP32 sum order.
      float pairs[4];
      #pragma unroll
      for (int i = 0; i < 4; ++i)
        pairs[i] = __half2float(input[2 * i * slice_size + index])
          + __half2float(input[(2 * i + 1) * slice_size + index]);
      output[index] = __float2half((pairs[0] + pairs[1]) + (pairs[2] + pairs[3]));
    }
#endif

    template <typename T, typename AccumT>
    __global__ void mean_kernel(const T* input,
                                const cuda::index_t outer_size,
                                const cuda::index_t axis_size,
                                const cuda::index_t inner_size,
                                const bool get_sum,
                                T* output) {
      typedef cub::BlockReduce<AccumT, num_threads> BlockReduce;
      __shared__ typename BlockReduce::TempStorage temp_storage;

      const cuda::index_t i = blockIdx.x / inner_size;
      const cuda::index_t j = blockIdx.x % inner_size;

      AccumT thread_sum = 0;
      for (cuda::index_t k = threadIdx.x; k < axis_size; k += blockDim.x) {
        thread_sum += AccumT(input[i * axis_size * inner_size + k * inner_size + j]);
      }

      AccumT sum = BlockReduce(temp_storage).Sum(thread_sum);

      if (threadIdx.x == 0) {
        if (!get_sum)
          sum /= AccumT(axis_size);
        output[blockIdx.x] = T(sum);
      }
    }

    template <Device D, typename T>
    void Mean::compute(const StorageView& input,
                       const dim_t outer_size,
                       const dim_t axis_size,
                       const dim_t inner_size,
                       const bool get_sum,
                       StorageView& output) const {
#ifndef CT2_USE_HIP
      // AWQ split-K produces eight contiguous slices along the leading axis.
      if constexpr (std::is_same_v<T, float16_t>) {
        if (get_sum && outer_size == 1 && axis_size == 8 && inner_size > 0) {
          const dim_t blocks = (inner_size + num_threads - 1) / num_threads;
          sum_eight_half_slices<<<blocks, num_threads, 0, cuda::get_cuda_stream()>>>(
            cuda::device_cast(input.data<T>()), cuda::device_cast(output.data<T>()), inner_size);
          return;
        }
      }
#endif
      const dim_t blocks = std::min(outer_size * inner_size, cuda::max_blocks);
      mean_kernel<cuda::device_type<T>, float><<<blocks, num_threads, 0, cuda::get_cuda_stream()>>>(
        cuda::device_cast(input.data<T>()),
        outer_size,
        axis_size,
        inner_size,
        get_sum,
        cuda::device_cast(output.data<T>()));
    }

#define DECLARE_IMPL(T)                                         \
    template void                                               \
    Mean::compute<Device::CUDA, T>(const StorageView& input,    \
                                   const dim_t outer_size,      \
                                   const dim_t axis_size,       \
                                   const dim_t inner_size,      \
                                   const bool get_sum,          \
                                   StorageView& output) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}
