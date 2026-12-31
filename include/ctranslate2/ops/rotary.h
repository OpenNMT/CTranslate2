#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    class Rotary : public Op {
    public:
      // Preserve low-precision product rounding for unfused source graphs.
      Rotary(const dim_t ndims, const bool interleave, const bool round_products = false);

      void operator()(const StorageView& input,
                      const StorageView& sin,
                      const StorageView& cos,
                      StorageView& output,
                      bool is_transpose=true) const;

      bool rounds_products() const { return _round_products; }

    private:
      const dim_t _ndims;
      const bool _interleave;
      const bool _round_products;

      template <Device D, typename T>
      void compute(const StorageView& input,
                   const StorageView& sin,
                   const StorageView& cos,
                   StorageView& output,
                   bool is_transpose) const;
    };

  }
}
