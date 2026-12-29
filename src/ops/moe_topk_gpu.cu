#include "ctranslate2/ops/moe_topk.h"
#include "cuda/helpers.h"

#ifdef CT2_USE_HIP
#  include <hipcub/block/block_reduce.hpp>
#  define cub hipcub
#else
#  include <cub/block/block_reduce.cuh>
#endif

namespace ctranslate2 {
  namespace ops {
    namespace {

      struct RoutingCandidate {
        float value;
        int32_t index;
      };

      struct RoutingMaximum {
        __device__ RoutingCandidate operator()(RoutingCandidate a, RoutingCandidate b) const {
          if (isnan(a.value))
            return !isnan(b.value) || b.index < a.index ? b : a;
          return !isnan(b.value)
            && (b.value > a.value || (b.value == a.value && b.index < a.index)) ? b : a;
        }
      };

      constexpr int routing_threads = 256;

      __device__ double routing_probability(double value, double maximum) {
        return isnan(value) || maximum == -INFINITY ? 0.
          : maximum == INFINITY ? double(value == maximum) : exp(value - maximum);
      }

      __global__ void route(const float* logits, int32_t* indices, float* weights, dim_t experts,
                            dim_t k, bool normalize_selected) {
        // Parallel selection preserves the lowest-index tie ordering. Normalization
        // retains the original sequential double-precision arithmetic.
        using Reduction = cub::BlockReduce<RoutingCandidate, routing_threads>;
        __shared__ typename Reduction::TempStorage temporary;
        const dim_t row = blockIdx.x;
        const float* values = logits + row * experts;
        int32_t* ids = indices + row * k;
        for (dim_t i = 0; i < k; ++i) {
          const int32_t previous_index = i ? ids[i - 1] : INT32_MAX;
          const RoutingCandidate previous{i ? values[previous_index] : NAN, previous_index};
          RoutingCandidate best{NAN, INT32_MAX};
          for (dim_t e = threadIdx.x; e < experts; e += blockDim.x) {
            const RoutingCandidate candidate{values[e], int32_t(e)};
            // Previously selected candidates are a prefix of the total ordering.
            if (i && (candidate.index == previous.index
                      || RoutingMaximum()(previous, candidate).index != previous.index))
              continue;
            best = RoutingMaximum()(best, candidate);
          }
          best = Reduction(temporary).Reduce(best, RoutingMaximum());
          if (threadIdx.x == 0)
            ids[i] = best.index;
          // Publish the selected ID and allow reuse of reduction shared memory.
          __syncthreads();
        }
        const double maximum = values[ids[0]];
        double sum = 0;
        if (!normalize_selected) {
          using Sum = cub::BlockReduce<double, routing_threads>;
          __shared__ typename Sum::TempStorage sum_storage;
          for (dim_t i = threadIdx.x; i < experts; i += blockDim.x)
            sum += routing_probability(values[i], maximum);
          sum = Sum(sum_storage).Sum(sum);
        } else if (threadIdx.x == 0) {
          for (dim_t i = 0; i < k; ++i)
            sum += routing_probability(values[ids[i]], maximum);
        }
        if (threadIdx.x)
          return;
        for (dim_t i = 0; i < k; ++i)
          weights[row * k + i] = sum ? float(routing_probability(values[ids[i]], maximum) / sum) : 0.f;
      }

    }

    template <Device D, typename T>
    void MoeTopK::compute(const StorageView& logits, StorageView& indices,
                          StorageView& weights) const {
      const bool normalize_selected = _signed_k > 0;
      const dim_t k = normalize_selected ? _signed_k : -_signed_k;
      indices.resize({logits.dim(0), k});
      weights.resize({logits.dim(0), k});
      if (logits.empty())
        return;
      route<<<logits.dim(0), routing_threads, 0, cuda::get_cuda_stream()>>>(
          logits.data<T>(), indices.data<int32_t>(), weights.data<T>(), logits.dim(1), k,
          normalize_selected);
      CUDA_CHECK(cudaGetLastError());
    }

    template void MoeTopK::compute<Device::CUDA, float>(const StorageView&,
                                                        StorageView&,
                                                        StorageView&) const;

  }
}
