#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace ops {

    // Packed [gate, up] projections -> Swish(gate) * up. Preserve the rounding
    // after Swish used by the separate floating-point operations.
    void swiglu_gpu(const StorageView& packed, StorageView& output);

  }
}
