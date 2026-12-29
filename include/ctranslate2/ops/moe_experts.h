#pragma once

#include <array>
#include <vector>

#include "ctranslate2/ops/op.h"

namespace ctranslate2 {
  namespace ops {

    // CT2 scales or canonical AWQ scales/zeros, shared by all backends.
    struct MoeExpertQuantization {
      std::array<const StorageView*, 3> scales{}, zeros{};
      dim_t group_size = 0;
      bool gemv_layout = false;
    };

    class MoeExperts : public Op {
    public:
      struct Expert {
        std::array<const StorageView*, 3> weights{};
        std::array<bool, 3> packed{};
        MoeExpertQuantization quantization;
        std::array<const StorageView*, 3> shift_compensation{};
        bool global_int16_scale = false;
        bool round_before_cast = true;

        // SwiGLU with floating-point or CT2 integer weights; also used by the shared expert.
        void operator()(const StorageView& input, StorageView& output) const;
        dim_t validate(DataType dtype, dim_t hidden) const;
      };

      explicit MoeExperts(std::vector<Expert> experts);
      void operator()(const StorageView& input, const StorageView& expert_indices,
                      const StorageView& routing_weights, StorageView& output) const;
      // All tokens use the sole expert, without routing or aggregation.
      void operator()(const StorageView& input, StorageView& output) const;

    private:
      template <Device D>
      void compute(const StorageView& input, const StorageView& expert_indices,
                   const StorageView& routing_weights, StorageView& output) const;
      template <Device D>
      void compute_shared(const StorageView& input, StorageView& output) const;

      std::vector<Expert> _experts;
      std::vector<std::array<const StorageView*, 3>> _weights;
      std::vector<MoeExpertQuantization> _quantization;
      StorageView _cuda_expert_ptrs;
      dim_t _hidden = 0;
      DataType _dtype = DataType::FLOAT32;
    };

    class MoeRouter : public Op {
    public:
      void operator()(const StorageView& input, const StorageView& router,
                      StorageView& logits) const;
    private:
      template <Device D>
      void compute(const StorageView& input, const StorageView& router,
                   StorageView& logits) const;
    };

    class MoeAddShared : public Op {
    public:
      void operator()(const StorageView& shared, const StorageView& gate,
                      StorageView& output) const;
    private:
      template <Device D>
      void compute(const StorageView& shared, const StorageView& gate,
                   StorageView& output) const;
    };

  }
}
