#include "ctranslate2/ops/timestamp_rules.h"

#ifdef CT2_USE_HIP
#include <hipcub/block/block_reduce.hpp>
#define cub hipcub
#else
#include <cub/block/block_reduce.cuh>
#endif

#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {

    constexpr dim_t num_threads = 512;

    // The largest text logit, and the timestamp logits as a running max and sum of exp.
    struct TimestampStats {
      float max_text;
      float max_timestamp;
      float sum_timestamp;
    };

    __device__ __forceinline__ float merge_sum(float max_a, float sum_a, float max_b, float sum_b,
                                               float max) {
      // A masked -inf side adds nothing (and exp(-inf - -inf) would be NaN).
      return ((max_a == max ? sum_a : sum_a * __expf(max_a - max))
              + (max_b == max ? sum_b : sum_b * __expf(max_b - max)));
    }

    struct MergeTimestampStats {
      __device__ __forceinline__ TimestampStats operator()(const TimestampStats& a,
                                                           const TimestampStats& b) const {
        const float max = fmaxf(a.max_timestamp, b.max_timestamp);
        return {fmaxf(a.max_text, b.max_text),
                max,
                merge_sum(a.max_timestamp, a.sum_timestamp, b.max_timestamp, b.sum_timestamp, max)};
      }
    };

    template <typename T>
    __global__ void timestamp_rules_kernel(T* logits,
                                           const int32_t* rules,
                                           const cuda::index_t vocabulary_size,
                                           const cuda::index_t timestamp_begin_id,
                                           const cuda::index_t timestamp_end_id,
                                           const float mask_value) {
      typedef cub::BlockReduce<TimestampStats, num_threads> BlockReduce;
      __shared__ typename BlockReduce::TempStorage temp_storage;
      __shared__ bool sample_timestamp;

      logits += blockIdx.x * vocabulary_size;
      rules += blockIdx.x * TimestampRules::rule_size;

      const T mask = T(mask_value);
      const bool check = rules[2 * TimestampRules::max_ranges];
      TimestampStats stats = {-INFINITY, -INFINITY, 0.f};

      for (cuda::index_t i = threadIdx.x; i < vocabulary_size; i += blockDim.x) {
        bool masked = false;
        for (cuda::index_t r = 0; r < TimestampRules::max_ranges; ++r)
          masked |= (dim_t(i) >= rules[2 * r] && dim_t(i) < rules[2 * r + 1]);

        const T value = masked ? mask : logits[i];
        if (masked)
          logits[i] = value;

        if (check) {
          const float x = float(value);
          if (i < timestamp_begin_id) {
            stats.max_text = fmaxf(stats.max_text, x);
          } else if (i <= timestamp_end_id) {
            const float max = fmaxf(stats.max_timestamp, x);
            stats.sum_timestamp = merge_sum(stats.max_timestamp, stats.sum_timestamp, x, 1.f, max);
            stats.max_timestamp = max;
          }
        }
      }

      // The flag is the same for the whole block, so all threads leave or reduce together.
      if (!check)
        return;

      // Comparing log probs is comparing logits: both sides share the softmax normalizer.
      stats = BlockReduce(temp_storage).Reduce(stats, MergeTimestampStats());
      if (threadIdx.x == 0)
        sample_timestamp = stats.max_timestamp + logf(stats.sum_timestamp) > stats.max_text;
      __syncthreads();

      if (sample_timestamp) {
        for (cuda::index_t i = threadIdx.x; i < timestamp_begin_id; i += blockDim.x)
          logits[i] = mask;
      }
    }

    template <Device D, typename T>
    void TimestampRules::compute(StorageView& logits, const StorageView& rules) const {
      const dim_t batch_size = logits.dim(0);
      const dim_t vocabulary_size = logits.dim(1);

      timestamp_rules_kernel<<<batch_size, num_threads, 0, cuda::get_cuda_stream()>>>(
        cuda::device_cast(logits.data<T>()),
        rules.data<int32_t>(),
        vocabulary_size,
        _timestamp_begin_id,
        _timestamp_end_id,
        _mask_value);
    }

#define DECLARE_IMPL(T)                                                 \
    template void TimestampRules::compute<Device::CUDA, T>(StorageView&, \
                                                           const StorageView&) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}
