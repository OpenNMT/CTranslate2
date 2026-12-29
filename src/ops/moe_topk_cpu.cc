#include "ctranslate2/ops/moe_topk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include "cpu/parallel.h"

namespace ctranslate2 {
  namespace ops {

    template <Device D, typename T>
    void MoeTopK::compute(const StorageView& router_logits, StorageView& expert_indices,
                          StorageView& routing_weights) const {
      const auto* logits = router_logits.data<T>();
      const dim_t rows = router_logits.dim(0);
      const dim_t experts = router_logits.dim(1);
      const bool normalize_selected = _signed_k > 0;
      const dim_t k = normalize_selected ? _signed_k : -_signed_k;
      expert_indices.resize({rows, k});
      routing_weights.resize({rows, k});
      auto* indices = expert_indices.data<int32_t>();
      auto* weights = routing_weights.data<T>();
      cpu::parallel_for(0, rows, 1, [&](dim_t begin, dim_t end) {
        std::vector<int32_t> order(experts);
        std::vector<double> probabilities(k);
        for (dim_t row = begin; row < end; ++row) {
          const auto* values = logits + row * experts;
          std::iota(order.begin(), order.end(), int32_t(0));
          std::partial_sort(order.begin(), order.begin() + k, order.end(),
                            [&](int32_t a, int32_t b) {
                              if (std::isnan(values[a]))
                                return std::isnan(values[b]) && a < b;
                              return std::isnan(values[b]) || values[a] > values[b]
                                || (values[a] == values[b] && a < b);
                            });
          const double maximum = values[order[0]];
          double sum = 0;
          for (dim_t i = 0; i < k; ++i) {
            const double value = values[order[i]];
            probabilities[i] = std::isnan(value) || maximum == -INFINITY ? 0.
              : maximum == INFINITY ? double(value == maximum) : std::exp(value - maximum);
            sum += probabilities[i];
          }
          if (!normalize_selected) {
            sum = 0;
            for (dim_t e = 0; e < experts; ++e) {
              const double value = values[e];
              sum += std::isnan(value) || maximum == -INFINITY ? 0.
                : maximum == INFINITY ? double(value == maximum) : std::exp(value - maximum);
            }
          }
          for (dim_t i = 0; i < k; ++i) {
            indices[row * k + i] = order[i];
            weights[row * k + i] = static_cast<T>(sum ? probabilities[i] / sum : 0.);
          }
        }
      });
    }

    template void MoeTopK::compute<Device::CPU, float>(const StorageView&,
                                                       StorageView&,
                                                       StorageView&) const;

  }
}
