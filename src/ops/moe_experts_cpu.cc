#include "ctranslate2/ops/moe_experts.h"

#include "ctranslate2/ops/gather.h"
#include "ctranslate2/ops/gemm.h"

namespace ctranslate2 {
  namespace ops {

    template <>
    void MoeExperts::compute<Device::CPU>(const StorageView& input, const StorageView& ids,
                                          const StorageView& weights, StorageView& output) const {
      if (input.dtype() != DataType::FLOAT32)
        throw std::invalid_argument("CPU decoder MoE requires float32 activations");
      const dim_t rows = input.dim(0), hidden = input.dim(1), topk = ids.dim(1);
      output.zero();
      for (size_t e = 0; e < _experts.size(); ++e) {
        std::vector<int32_t> tokens, slots;
        for (dim_t r = 0; r < rows; ++r)
          for (dim_t j = 0; j < topk; ++j)
            if (ids.data<int32_t>()[r * topk + j] == int32_t(e)) {
              tokens.push_back(r);
              slots.push_back(j);
            }
        if (tokens.empty())
          continue;
        StorageView indices({dim_t(tokens.size())}, tokens);
        StorageView grouped, result;
        Gather()(input, indices, grouped);
        _experts[e](grouped, result);
        for (size_t i = 0; i < tokens.size(); ++i)
          for (dim_t d = 0; d < hidden; ++d)
            output.data<float>()[tokens[i] * hidden + d] +=
              weights.data<float>()[tokens[i] * topk + slots[i]]
              * result.data<float>()[i * hidden + d];
      }
    }

    template <>
    void MoeExperts::compute_shared<Device::CPU>(const StorageView& input, StorageView& output) const {
      _experts.front()(input, output);
    }

    template <>
    void MoeRouter::compute<Device::CPU>(const StorageView& input, const StorageView& router,
                                         StorageView& logits) const {
      if (input.dtype() != DataType::FLOAT32)
        throw std::invalid_argument("CPU MoE router requires float32 activations");
      Gemm(1, 0, false, true)(input, router, logits);
    }

    template <>
    void MoeAddShared::compute<Device::CPU>(const StorageView& shared, const StorageView& gate,
                                            StorageView& output) const {
      if (shared.dtype() != DataType::FLOAT32)
        throw std::invalid_argument("CPU shared MoE requires float32 activations");
      const dim_t hidden = shared.dim(-1);
      for (dim_t i = 0; i < shared.size(); ++i)
        output.data<float>()[i] += shared.data<float>()[i] * gate.data<float>()[i / hidden];
    }
  }
}
