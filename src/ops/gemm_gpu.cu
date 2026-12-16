#include "gemm_gpu.h"

#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {

    // Each group of 32 lanes reads a contiguous row of the transposed weight
    // matrix. Reuse each weight across several tokens during prefill.
    template <int Rows>
    __global__ void half_weight_gemm(const float* input,
                                     const __half* weight,
                                     const __half* bias,
                                     const float* residual,
                                     float* output,
                                     dim_t m,
                                     dim_t n,
                                     dim_t k) {
      const dim_t col = dim_t(blockIdx.x) * 4 + threadIdx.x / 32;
      if (col >= n)
        return;

      const int lane = threadIdx.x % 32;
      const dim_t row = dim_t(blockIdx.y) * Rows;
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

    static void dense_f16_fp32(const float* input, const float16_t* weight,
                               const float16_t* bias, const float* residual, float* output,
                               dim_t m, dim_t n, dim_t k) {
      const auto stream = cuda::get_cuda_stream();
      const auto* w = cuda::device_cast(weight);
      const auto* b = cuda::device_cast(bias);
      if (m == 1)
        half_weight_gemm<1><<<(n + 3) / 4, 128, 0, stream>>>(
          input, w, b, residual, output, m, n, k);
      else {
        // The second grid dimension is limited to 65535 blocks.
        constexpr dim_t max_rows = 8 * 65535;
        for (dim_t row = 0; row < m; row += max_rows) {
          const dim_t rows = std::min(m - row, max_rows);
          const dim3 grid((n + 3) / 4, (rows + 7) / 8);
          half_weight_gemm<8><<<grid, 128, 0, stream>>>(
            input + row * k, w, b, residual ? residual + row * n : nullptr,
            output + row * n, rows, n, k);
        }
      }
      CUDA_CHECK(cudaGetLastError());
    }

    template<>
    bool Gemm::try_compute_with_epilogue<Device::CUDA>(
      const StorageView& a,
      const StorageView& b,
      StorageView& c,
      const StorageView* a_shift_compensation,
      const StorageView* bias,
      const StorageView* residual) const {
      return try_half_weight_gemm(a, b, c, a_shift_compensation, bias, residual,
                                  dense_f16_fp32);
    }

  }
}
