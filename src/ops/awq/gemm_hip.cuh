#pragma once

namespace ctranslate2 {
  namespace ops {
    template <int N>
    __device__ __forceinline__ void awq_mma(const half* A_shared,
                                            const half* B_shared,
                                            float* C_warp) {
      const int g = threadIdx.x / 4;
      const int t = threadIdx.x % 4;
      const int n_base = threadIdx.y * (N / 2) + 2 * t;
      for (int k = 0; k < 32; ++k) {
        const float a0 = __half2float(A_shared[g * 40 + k]);
        const float a1 = __half2float(A_shared[(g + 8) * 40 + k]);
        const half* b = B_shared + k * (N + 8) + n_base;
        for (int chunk = 0; chunk < N / 32; ++chunk) {
          for (int h = 0; h < 2; ++h) {
            const float b0 = __half2float(b[chunk * 16 + h * 8]);
            const float b1 = __half2float(b[chunk * 16 + h * 8 + 1]);
            float* c = C_warp + chunk * 8 + h * 4;
            c[0] += a0 * b0;
            c[1] += a0 * b1;
            c[2] += a1 * b0;
            c[3] += a1 * b1;
          }
        }
      }
    }
  }
}
