#include "ctranslate2/ops/conv1d.h"
#include "ctranslate2/ops/gemm.h"

#include <algorithm>

#include "cuda/helpers.h"
#include "type_dispatch.h"
#include "env.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    // CUDA kernel for im2col transformation (transposed version)
    template<typename T>
    __global__ void im2col_transposed_kernel(
        const T* __restrict__ input,
        T* __restrict__ output,
        const dim_t start,
        const dim_t input_length,
        const int kernel_size,
        const dim_t stride,
        const dim_t padding,
        const dim_t dilation,
        const dim_t output_length,
        const int k,
        const dim_t in_group_stride,
        const dim_t batch_groups) {

      const int idx = blockIdx.x * blockDim.x + threadIdx.x;
      if (idx >= k)
        return;

      // Decompose the linear index
      const int c_offset = idx / kernel_size;
      const int k_offset = idx - c_offset * kernel_size;
      // Batch and group are contiguous in both input and workspace.
      for (dim_t bg = blockIdx.z; bg < batch_groups; bg += gridDim.z) {
        const T* x = input + bg * in_group_stride + c_offset * input_length;
        T* y = output + bg * output_length * k;

        for (dim_t ti_idx = blockIdx.y; ti_idx < output_length; ti_idx += gridDim.y) {
          const dim_t ti = (start + ti_idx) * stride - padding;
          const dim_t window_i = dilation * k_offset + ti;
          y[ti_idx * k + idx] = window_i >= 0 && window_i < input_length
            ? x[window_i] : T(0.f);
        }
      }
    }

    // Generic template implementation
#ifndef CT2_USE_HIP
    // Coalesce time-contiguous input reads and channel-contiguous workspace
    // writes with a shared-memory transpose. The extra column avoids conflicts.
    template <typename T>
    __global__ void im2col_tiled(const T* input, T* output, dim_t start,
                                 dim_t input_length, dim_t kernel_size,
                                 dim_t stride, dim_t padding, dim_t dilation,
                                 dim_t output_length, dim_t k,
                                 dim_t in_group_stride, dim_t batch_groups) {
      __shared__ T tile[32][33];
      for (dim_t bg = blockIdx.z; bg < batch_groups; bg += gridDim.z)
        for (dim_t base = dim_t(blockIdx.y) * 32; base < output_length; base += dim_t(gridDim.y) * 32) {
          const dim_t time = base + threadIdx.x;
#pragma unroll
          for (int offset = 0; offset < 32; offset += 8) {
            const dim_t col = dim_t(blockIdx.x) * 32 + threadIdx.y + offset;
            if (col < k && time < output_length) {
              const dim_t source = (start + time) * stride - padding + (col % kernel_size) * dilation;
              tile[threadIdx.y + offset][threadIdx.x] = source >= 0 && source < input_length
                ? input[bg * in_group_stride + (col / kernel_size) * input_length + source] : T(0.f);
            }
          }
          __syncthreads();
          const dim_t col = dim_t(blockIdx.x) * 32 + threadIdx.x;
#pragma unroll
          for (int offset = 0; offset < 32; offset += 8) {
            const dim_t time = base + threadIdx.y + offset;
            if (col < k && time < output_length)
              output[(bg * output_length + time) * k + col] = tile[threadIdx.x][threadIdx.y + offset];
          }
          __syncthreads();
        }
    }
#endif

    template <Device D, typename T>
    void Conv1D::compute(
        const StorageView& input,
        const StorageView& weight,
        const StorageView* bias,
        StorageView& output,
        const StorageView*) const {

      if (output.empty())
        return;

      const dim_t batch_size = input.dim(0);
      const dim_t in_channels = input.dim(1);
      const dim_t input_length = input.dim(2);
      const dim_t out_channels = weight.dim(0);
      const dim_t kernel_size = weight.dim(2);
      const dim_t output_length = output.dim(2);
      const dim_t in_channels_per_group = in_channels / _groups;
      const dim_t out_channels_per_group = out_channels / _groups;
      const dim_t k = in_channels_per_group * kernel_size;

#ifndef CT2_USE_HIP
      if (kernel_size == 1 && _stride == 1 && _padding == 0
          && !input_aliases_output(input, output) && !input_aliases_output(weight, output)
          && read_bool_from_env("CT2_CUDA_TILED_IM2COL", true)) {
        // NCL input is already the right-hand matrix for a pointwise Conv1D.
        for (dim_t group = 0; group < _groups; ++group)
          primitives<Device::CUDA>::gemm_batch_strided(
            false, false, out_channels_per_group, input_length, in_channels_per_group,
            1.f, weight.data<T>() + group * out_channels_per_group * in_channels_per_group,
            in_channels_per_group, 0,
            input.data<T>() + group * in_channels_per_group * input_length,
            input_length, in_channels * input_length,
            0.f, output.data<T>() + group * out_channels_per_group * output_length,
            output_length, out_channels * output_length, batch_size);
        apply_bias_and_activation(output, bias, _activation_type, nullptr, -2);
        return;
      }
#endif

      // Keep the GEMM dimensions unchanged when a complete item fits.
      // Only split time if a single item exceeds the workspace budget.
      constexpr dim_t workspace_bytes = 256 * 1024 * 1024;
      const dim_t rows = workspace_bytes / sizeof(T) / std::max<dim_t>(1, _groups * k);
      const dim_t tile_size = std::clamp<dim_t>(rows, 1, output_length);
      const dim_t batch_step = std::min(batch_size, std::max<dim_t>(1, rows / tile_size));
      StorageView buffer({batch_step, _groups, tile_size, k}, DataTypeToEnum<T>::value, D);
      const T* x = input.data<T>();
      const T* w = weight.data<T>();
      T* o = output.data<T>();
      T* p = buffer.data<T>();

      const dim_t in_batch_stride = in_channels * input_length;
      const dim_t in_group_stride = in_batch_stride / _groups;
      const int threads = 256;
      const dim_t stridew = out_channels_per_group * k;
      const dim_t strideo = out_channels_per_group * output_length;
      for (dim_t b = 0; b < batch_size; b += batch_step) {
        const dim_t count = std::min(batch_step, batch_size - b);
        const dim3 grid((k + threads - 1) / threads,
                        std::min<dim_t>(tile_size, 65535),
                        std::min<dim_t>(count * _groups, 65535));
        for (dim_t start = 0; start < output_length; start += tile_size) {
          const dim_t length = std::min(tile_size, output_length - start);
#ifndef CT2_USE_HIP
          if (read_bool_from_env("CT2_CUDA_TILED_IM2COL", true)) {
            const dim3 tile_grid((k + 31) / 32, std::min((length + 31) / 32, dim_t(65535)),
                                  std::min(count * _groups, dim_t(65535)));
            im2col_tiled<<<tile_grid, dim3(32, 8), 0, cuda::get_cuda_stream()>>>(
              cuda::device_cast(x + b * in_batch_stride), cuda::device_cast(p),
              start, input_length, kernel_size, _stride, _padding, _dilation,
              length, k, in_group_stride, count * _groups);
          } else
#endif
            im2col_transposed_kernel<<<grid, threads, 0, cuda::get_cuda_stream()>>>(
            cuda::device_cast(x + b * in_batch_stride), cuda::device_cast(p),
            start, input_length, kernel_size, _stride, _padding, _dilation,
            length, k, in_group_stride, count * _groups);

          const dim_t stridep = k * length;
          for (dim_t g = 0; g < _groups; ++g) {
            primitives<Device::CUDA>::gemm_batch_strided(
              false, true, out_channels_per_group, length, k,
              1.f, w + g * stridew, k, 0,
              p + g * stridep, k, _groups * stridep,
              0.f, o + (b * _groups + g) * strideo + start, output_length, _groups * strideo,
              count);
          }
        }
      }

      apply_bias_and_activation(output, bias, _activation_type, /*residual=*/nullptr, /*axis=*/-2);
    }

    // Template instantiations
    #define DECLARE_IMPL(T)                                                 \
    template void                                                           \
    Conv1D::compute<Device::CUDA, T>(const StorageView& input,              \
                                     const StorageView& weight,             \
                                     const StorageView* bias,               \
                                     StorageView& output,                   \
                                     const StorageView* qscale) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}
