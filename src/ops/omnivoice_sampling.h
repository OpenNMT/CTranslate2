#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define OMNI_INLINE __host__ __device__ inline
#else
#define OMNI_INLINE inline
#endif

namespace ctranslate2 {
  namespace ops {
    // A counter-based hash makes noise independent of worker scheduling. The
    // sequence is CT2-specific; it does not claim PyTorch RNG seed equivalence.
    OMNI_INLINE float omnivoice_gumbel(uint32_t seed, uint32_t step, uint32_t position) {
      uint32_t x = seed ^ (step * 0x9e3779b9u) ^ (position * 0x85ebca6bu);
      x ^= x >> 16;
      x *= 0x7feb352du;
      x ^= x >> 15;
      x *= 0x846ca68bu;
      x ^= x >> 16;
      const float u = (float(x >> 8) + 0.5f) * (1.f / 16777216.f);
      return -logf(-logf(u + 1e-10f) + 1e-10f);
    }

    OMNI_INLINE void omnivoice_predict(const float* conditional, const float* unconditional,
                                      int64_t vocab, int32_t mask_id, float guidance,
                                      int32_t& prediction, float& confidence) {
      float maximum = -INFINITY;
      float best = -INFINITY;
      prediction = 0;
      for (int64_t v = 0; v < vocab; ++v) {
        const float value = guidance == 0 ? conditional[v]
          : conditional[v] + guidance * (conditional[v] - unconditional[v]);
        if (!(value <= 3.402823466e38f && value >= -3.402823466e38f)) {
          prediction = mask_id;
          confidence = 0;
          return;
        }
        maximum = fmaxf(maximum, value);
        if (v != mask_id && value > best) {
          best = value;
          prediction = int32_t(v);
        }
      }
      float sum = 0;
      for (int64_t v = 0; v < vocab; ++v) {
        const float value = guidance == 0 ? conditional[v]
          : conditional[v] + guidance * (conditional[v] - unconditional[v]);
        sum += expf(value - maximum);
      }
      // Guidance on logits is algebraically equivalent to guidance on log
      // probabilities followed by log_softmax. Normalize before excluding MASK.
      confidence = best - maximum - logf(sum);
    }
  }
}
#undef OMNI_INLINE
