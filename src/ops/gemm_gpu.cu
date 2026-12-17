#include "gemm_gpu.h"
#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {

    // Each 32-lane group reuses a weight row across several input rows.
    template <int Rows>
    __global__ void half_weight_gemm(const float* input, const __half* weight,
                                    const __half* bias, const float* residual, float* output,
                                    dim_t m, dim_t n, dim_t k) {
      const dim_t col = dim_t(blockIdx.x) * 4 + threadIdx.x / 32;
      if (col >= n)
        return;

      const int lane = threadIdx.x % 32;
      for (dim_t row = blockIdx.y * Rows; row < m; row += gridDim.y * Rows) {
        float sums[Rows] = {};
        for (dim_t i = lane; i < k; i += 32) {
          const float w = __half2float(weight[col * k + i]);
#pragma unroll
          for (int j = 0; j < Rows; ++j)
            if (row + j < m)
              sums[j] += input[(row + j) * k + i] * w;
        }

#pragma unroll
        for (int j = 0; j < Rows; ++j) {
          if (row + j >= m)
            break;
          for (int offset = 16; offset > 0; offset /= 2) {
#ifdef CT2_USE_HIP
            sums[j] += __shfl_down(sums[j], offset, 32);
#else
            sums[j] += __shfl_down_sync(0xffffffffu, sums[j], offset);
#endif
          }
          if (lane == 0) {
            const dim_t index = (row + j) * n + col;
            float value = sums[j];
            if (bias)
              value += __half2float(bias[col]);
            if (residual)
              value += residual[index];
            output[index] = value;
          }
        }
      }
    }

    void dense_f16_fp32(const float* input, const float16_t* weight,
                        const float16_t* bias, const float* residual, float* output,
                        dim_t m, dim_t n, dim_t k) {
      const auto stream = cuda::get_cuda_stream();
      const auto* w = cuda::device_cast(weight);
      const auto* b = cuda::device_cast(bias);
      const dim_t blocks = (n + 3) / 4;
      if (m == 1)
        half_weight_gemm<1><<<blocks, 128, 0, stream>>>(input, w, b, residual, output, m, n, k);
      else {
        const dim3 grid(blocks, std::min<dim_t>((m + 7) / 8, 65535));
        half_weight_gemm<8><<<grid, 128, 0, stream>>>(input, w, b, residual, output, m, n, k);
      }
      CUDA_CHECK(cudaGetLastError());
    }

  }
}
