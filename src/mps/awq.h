#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace mps {
    // CT2's existing AWQ GEMM/GEMV arrays are read directly. Only the active tile
    // is dequantized; no expanded full-weight buffer or per-token repacking.
    void awq_gemm(const StorageView &input, const StorageView &weight, const StorageView &scales,
                  const StorageView &zeros, StorageView &output, dim_t group_size,
                  bool gemv_layout);
  } // namespace mps
} // namespace ctranslate2
