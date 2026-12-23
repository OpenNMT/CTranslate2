#include "ctranslate2/ops/gated_delta_net.h"
#include "cuda/helpers.h"
#include "ops/gated_delta_net_gpu.h"

namespace ctranslate2 {
  namespace ops {
    namespace {

      // Column-wise recurrent update on precomputed gates.
      // KeyDim > 0 holds state in a per-thread array for 64/128-wide keys.
      template <int KeyDim>
      __global__ void delta(const float* q, const float* k, const float* v, const float* g,
                            const float* beta, float* state, float* out, dim_t columns,
                            dim_t steps, dim_t key_heads, dim_t heads, dim_t kd, dim_t vd,
                            dim_t key_stride, dim_t value_stride) {
        for (dim_t column = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; column < columns;
             column += dim_t(blockDim.x) * gridDim.x) {
          const dim_t bh = column / vd, j = column % vd, n = bh / heads, h = bh % heads;
          float* destination = state + bh * kd * vd + j;
          float memory[KeyDim ? KeyDim : 1];
          if (KeyDim)
            for (int i = 0; i < KeyDim; ++i)
              memory[i] = destination[i * vd];
          const float scale = 1.f / sqrtf(float(kd));
          const dim_t key_dim = KeyDim ? KeyDim : kd;
          for (dim_t t = 0; t < steps; ++t) {
            const dim_t time = n * steps + t, row = time * heads + h;
            const dim_t key = time * key_stride + h / (heads / key_heads) * kd;
            const auto* qt = q + key;
            const auto* kt = k + key;
            const float decay = expf(g[row]);
            float prediction = 0.f;
            for (dim_t i = 0; i < key_dim; ++i) {
              float& cell = KeyDim ? memory[i] : destination[i * vd];
              cell *= decay;
              prediction += kt[i] * cell;
            }
            const float residual = beta[row] * (v[time * value_stride + h * vd + j] - prediction);
            float value = 0.f;
            for (dim_t i = 0; i < key_dim; ++i) {
              float& cell = KeyDim ? memory[i] : destination[i * vd];
              cell += kt[i] * residual;
              value += qt[i] * scale * cell;
            }
            out[row * vd + j] = value;
          }
          if (KeyDim)
            for (int i = 0; i < KeyDim; ++i)
              destination[i * vd] = memory[i];
        }
      }

      __global__ void gates(float* a, float* b, const float* neg_exp_a_log, const float* dt_bias,
                            dim_t n, dim_t heads) {
        for (dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
             i += dim_t(blockDim.x) * gridDim.x) {
          const dim_t h = i % heads;
          const float x = a[i] + dt_bias[h];
          a[i] = neg_exp_a_log[h] * (x > 20.f ? x : log1pf(expf(x)));
          b[i] = 1.f / (1.f + expf(-b[i]));
        }
      }

    }

    template <Device D>
    void GatedDeltaGates::compute(StorageView& a, StorageView& b, const StorageView& neg_exp_a_log,
                                  const StorageView& dt_bias) const {
      if (a.empty())
        return;
      const dim_t threads = 256;
      const dim_t blocks = std::min((a.size() + threads - 1) / threads, dim_t(65535));
      gates<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
          a.data<float>(), b.data<float>(), neg_exp_a_log.data<float>(), dt_bias.data<float>(),
          a.size(), dt_bias.size());
      CUDA_CHECK(cudaGetLastError());
    }

    template void GatedDeltaGates::compute<Device::CUDA>(
        StorageView&, StorageView&, const StorageView&, const StorageView&) const;

    void gated_delta_gpu(const float* q, const float* k, const float* v, const float* log_decay,
                         const float* beta, StorageView& state, StorageView& output, dim_t steps,
                         dim_t key_heads, dim_t key_stride, dim_t value_stride) {
      const dim_t heads = state.dim(1), kd = state.dim(2), vd = state.dim(3);
      const dim_t columns = state.dim(0) * heads * vd;
      const int threads = kd == 64 || kd == 128 ? 32 : 128;
      const dim_t blocks = std::min((columns + threads - 1) / threads, dim_t(65535));
#define LAUNCH_DELTA(KD)                                                           \
      delta<KD><<<blocks, threads, 0, cuda::get_cuda_stream()>>>(                    \
          q, k, v, log_decay, beta, state.data<float>(), output.data<float>(), columns, \
          steps, key_heads, heads, kd, vd, key_stride, value_stride)
      if (kd == 128) {
        LAUNCH_DELTA(128);
      } else if (kd == 64) {
        LAUNCH_DELTA(64);
      } else {
        LAUNCH_DELTA(0);
      }
#undef LAUNCH_DELTA
      CUDA_CHECK(cudaGetLastError());
    }

    template <Device D, typename T>
    void GatedDeltaNet::compute(const StorageView& query, const StorageView& key,
                               const StorageView& value, const StorageView& log_decay,
                               const StorageView& beta, StorageView& state,
                               StorageView& output) const {
      output.resize_as(value);
      if (value.empty())
        return;
      gated_delta_gpu(query.data<T>(), key.data<T>(), value.data<T>(), log_decay.data<T>(),
                      beta.data<T>(), state, output, query.dim(1), query.dim(2),
                      query.dim(2) * query.dim(3), value.dim(2) * value.dim(3));
    }

    template void GatedDeltaNet::compute<Device::CUDA, float>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&,
        const StorageView&, StorageView&, StorageView&) const;

  }
}
