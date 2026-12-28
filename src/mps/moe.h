#pragma once
#include "ctranslate2/storage_view.h"
#include <array>
#include <vector>
namespace ctranslate2 {
  namespace mps {
    struct ExpertQuantization {
      std::array<const StorageView *, 3> scales{}, zeros{};
      dim_t group_size = 0;
      bool gemv_layout = false;
    };

    void moe_forward(const StorageView &input, const StorageView &ids, const StorageView &weights,
                     const std::vector<std::array<const StorageView *, 3>> &experts,
                     StorageView &output, bool force_gemv = false, bool force_small_tiles = false,
                     const std::vector<ExpertQuantization> *quantization = nullptr,
                     bool force_generic_plan = false);
  } // namespace mps
} // namespace ctranslate2
