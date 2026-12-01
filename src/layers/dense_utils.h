#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace layers {
    namespace detail {

      // Expose all tokens as one batch for tensor-parallel input gathering.
      inline StorageView make_tensor_parallel_input(const StorageView& input) {
        StorageView view(input.dtype(), input.device());
        view.shallow_copy(const_cast<StorageView&>(input));
        const dim_t depth = input.dim(-1);
        view.reshape({1, input.size() / depth, depth});
        return view;
      }

    }
  }
}
