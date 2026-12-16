#include "ctranslate2/ops/gemm.h"

#include "cuda/helpers.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    // Each group of 32 lanes reads a contiguous row of the transposed weight
    // matrix. Reuse each weight across several tokens during prefill.
    template <int Rows>
    __global__ void half_weight_gemm(const float* input,
                                     const __half* weight,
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
        if (lane == 0)
          output[(row + j) * n + col] = sums[j];
      }
    }

    template<>
    bool Gemm::try_compute_with_epilogue<Device::CUDA>(
      const StorageView& a,
      const StorageView& b,
      StorageView& c,
      const StorageView* a_shift_compensation,
      const StorageView* bias,
      const StorageView* residual) const {
      if (a.dtype() != DataType::FLOAT32 || b.dtype() != DataType::FLOAT16
          || _trans_a || !_trans_b || _alpha != 1 || _beta != 0
          || _a_is_packed || _b_is_packed || a_shift_compensation)
        return false;

      const dim_t k = a.dim(-1);
      if (b.rank() != 2 || b.dim(1) != k || k == 0)
        throw std::invalid_argument("Gemm: incompatible half weight dimensions");
      const dim_t m = a.size() / k;
      const dim_t n = b.dim(0);
      Shape shape(a.shape());
      shape.back() = n;
      // In-place projections must finish reading all inputs before replacing c.
      const bool in_place = input_aliases_output(a, c) || input_aliases_output(b, c)
        || (bias && input_aliases_output(*bias, c))
        || (residual && input_aliases_output(*residual, c));
      StorageView temporary(DataType::FLOAT32, Device::CUDA);
      StorageView& result = in_place ? temporary : c;
      result.resize(std::move(shape));
      if (m && n) {
        const auto stream = cuda::get_cuda_stream();
        const auto* weight = cuda::device_cast(b.data<float16_t>());
        if (m == 1)
          half_weight_gemm<1><<<(n + 3) / 4, 128, 0, stream>>>(
            a.data<float>(), weight, result.data<float>(), m, n, k);
        else {
          // The second grid dimension is limited to 65535 blocks.
          constexpr dim_t max_rows = 8 * 65535;
          for (dim_t row = 0; row < m; row += max_rows) {
            const dim_t rows = std::min(m - row, max_rows);
            const dim3 grid((n + 3) / 4, (rows + 7) / 8);
            half_weight_gemm<8><<<grid, 128, 0, stream>>>(
              a.data<float>() + row * k, weight, result.data<float>() + row * n, rows, n, k);
          }
        }
        CUDA_CHECK(cudaGetLastError());
      }

      StorageView float_bias;
      if (bias && bias->dtype() == DataType::FLOAT16) {
        float_bias = bias->to_float32();
        bias = &float_bias;
      }
      apply_bias_and_activation(result, bias, _activation_type, residual);
      if (in_place)
        c = std::move(temporary);
      return true;
    }

  }
}
