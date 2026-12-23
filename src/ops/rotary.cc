#include "ctranslate2/ops/rotary.h"

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    Rotary::Rotary(const dim_t ndims, const bool interleave, const bool round_products)
      : _ndims(ndims)
      , _interleave(interleave)
      , _round_products(round_products)
    {
    }

    void Rotary::operator()(const StorageView& input,
                            const StorageView& sin,
                            const StorageView& cos,
                            StorageView& output,
                            bool is_transposed) const {
      PROFILE("Rotary");

      const dim_t depth = input.dim(-1);
      const dim_t ndims = _ndims == 0 ? depth : _ndims;
      if (ndims < 0 || ndims > depth || ndims % 2 != 0)
        throw std::invalid_argument("Rotary: cannot rotate " + std::to_string(ndims)
                                    + " dimensions of an input of depth " + std::to_string(depth));

      output.resize_as(input);

      DEVICE_AND_FLOAT_DISPATCH("Rotary", input.device(), input.dtype(),
                                (compute<D, T>(input, sin, cos, output, is_transposed)));
    }

  }
}
