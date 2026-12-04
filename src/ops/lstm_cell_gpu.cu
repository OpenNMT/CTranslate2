#include "ctranslate2/ops/lstm_cell.h"
#include "ctranslate2/primitives.h"
#include "cuda/helpers.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {
    namespace {

      __device__ __forceinline__ float sigmoid(float v) {
        return 1.f / (1.f + expf(-v));
      }

      // One thread per (batch, hidden) element. gates is [batch, 4 * hidden] (i, f, g, o) and
      // holds x @ w_ih^T + h_prev @ w_hh^T. h and c are only written here, after the GEMMs
      // have consumed h_prev, so they may alias h_prev and c_prev.
      __global__ void lstm_cell(const float* gates, const float* b_ih, const float* b_hh,
                                const float* c_prev, float* h, float* c,
                                dim_t size, dim_t hidden) {
        for (dim_t idx = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < size;
             idx += dim_t(blockDim.x) * gridDim.x) {
          const dim_t b = idx / hidden;
          const dim_t j = idx % hidden;
          const float* g = gates + b * 4 * hidden + j;
          const float* bi = b_ih + j;
          const float* bh = b_hh + j;
          const float i = sigmoid(g[0] + bi[0] + bh[0]);
          const float f = sigmoid(g[hidden] + bi[hidden] + bh[hidden]);
          const float gg = tanhf(g[2 * hidden] + bi[2 * hidden] + bh[2 * hidden]);
          const float o = sigmoid(g[3 * hidden] + bi[3 * hidden] + bh[3 * hidden]);
          const float c_new = f * c_prev[idx] + i * gg;
          c[idx] = c_new;
          h[idx] = o * tanhf(c_new);
        }
      }

      constexpr int kFusedThreads = 128;
      constexpr int kFusedMaxBatch = 2;  // GEMM wins beyond this (measured on gfx1151).

      // Small-batch path: the whole cell in one kernel, no GEMM and no scratch. One block per
      // hidden unit. The block's threads split the reduction over the input and hidden
      // dimensions of the 4 gate rows of that unit, so weight reads are coalesced.
      // Not alias-safe for h/h_prev: other blocks still read h_prev while this one writes h.
      __global__ void lstm_cell_fused(const float* x, const float* h_prev, const float* c_prev,
                                      const float* w_ih, const float* w_hh,
                                      const float* b_ih, const float* b_hh,
                                      float* h, float* c,
                                      dim_t batch, dim_t input_size, dim_t hidden) {
        const dim_t j = blockIdx.x;
        const int nb = int(batch);

        float acc[4][kFusedMaxBatch] = {};
        for (int pass = 0; pass < 2; ++pass) {
          const float* in = pass == 0 ? x : h_prev;
          const float* w = pass == 0 ? w_ih : w_hh;
          const dim_t k_size = pass == 0 ? input_size : hidden;
          for (dim_t k = threadIdx.x; k < k_size; k += blockDim.x) {
            for (int g = 0; g < 4; ++g) {
              const float wv = w[(g * hidden + j) * k_size + k];
              for (int b = 0; b < nb; ++b)
                acc[g][b] += wv * in[b * k_size + k];
            }
          }
        }

        __shared__ float red[4 * kFusedMaxBatch][kFusedThreads];
        for (int g = 0; g < 4; ++g)
          for (int b = 0; b < kFusedMaxBatch; ++b)
            red[g * kFusedMaxBatch + b][threadIdx.x] = acc[g][b];
        __syncthreads();
        for (int s = kFusedThreads / 2; s > 0; s >>= 1) {
          if (threadIdx.x < s)
            for (int r = 0; r < 4 * kFusedMaxBatch; ++r)
              red[r][threadIdx.x] += red[r][threadIdx.x + s];
          __syncthreads();
        }

        if (threadIdx.x < nb) {
          const int b = threadIdx.x;
          auto gate = [&](int g) {
            return red[g * kFusedMaxBatch + b][0] + b_ih[g * hidden + j] + b_hh[g * hidden + j];
          };
          const dim_t idx = b * hidden + j;
          const float c_new = sigmoid(gate(1)) * c_prev[idx] + sigmoid(gate(0)) * tanhf(gate(2));
          c[idx] = c_new;
          h[idx] = sigmoid(gate(3)) * tanhf(c_new);
        }
      }

    }

    template <Device D, typename T>
    void LSTMCell::compute(const StorageView& x,
                           const StorageView& h_prev,
                           const StorageView& c_prev,
                           const StorageView& w_ih,
                           const StorageView& w_hh,
                           const StorageView& b_ih,
                           const StorageView& b_hh,
                           StorageView& h,
                           StorageView& c) const {
      const dim_t batch = x.dim(0);
      const dim_t input_size = x.dim(1);
      const dim_t hidden = h_prev.dim(1);
      const dim_t n = 4 * hidden;

      // Resizing may reallocate h/c, so detect aliasing with the inputs first.
      const bool aliased = input_aliases_output(h_prev, h) || input_aliases_output(c_prev, c);
      h.resize({batch, hidden});
      c.resize({batch, hidden});
      if (batch == 0 || hidden == 0)
        return;

      if (batch <= kFusedMaxBatch && !aliased) {
        lstm_cell_fused<<<hidden, kFusedThreads, 0, cuda::get_cuda_stream()>>>(
            x.data<T>(), h_prev.data<T>(), c_prev.data<T>(), w_ih.data<T>(), w_hh.data<T>(),
            b_ih.data<T>(), b_hh.data<T>(), h.data<T>(), c.data<T>(), batch, input_size, hidden);
        CUDA_CHECK(cudaGetLastError());
        return;
      }

      // gates = x @ w_ih^T + h_prev @ w_hh^T
      StorageView gates({batch, n}, DataType::FLOAT32, x.device());
      primitives<D>::gemm(false, false, false, true, batch, n, input_size,
                          1.f, x.data<T>(), input_size, w_ih.data<T>(), input_size,
                          0.f, gates.data<T>(), n);
      primitives<D>::gemm(false, false, false, true, batch, n, hidden,
                          1.f, h_prev.data<T>(), hidden, w_hh.data<T>(), hidden,
                          1.f, gates.data<T>(), n);

      const dim_t threads = 256;
      const dim_t blocks = std::min((batch * hidden + threads - 1) / threads, dim_t(65535));
      lstm_cell<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
          gates.data<T>(), b_ih.data<T>(), b_hh.data<T>(), c_prev.data<T>(),
          h.data<T>(), c.data<T>(), batch * hidden, hidden);
      CUDA_CHECK(cudaGetLastError());
    }

    template void LSTMCell::compute<Device::CUDA, float>(const StorageView&,
                                                        const StorageView&,
                                                        const StorageView&,
                                                        const StorageView&,
                                                        const StorageView&,
                                                        const StorageView&,
                                                        const StorageView&,
                                                        StorageView&,
                                                        StorageView&) const;

  }
}
