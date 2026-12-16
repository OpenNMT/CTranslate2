#pragma once

#include "ctranslate2/ops/gemm.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    template <typename Kernel>
    bool Gemm::try_half_weight_gemm(const StorageView& a,
                                    const StorageView& b,
                                    StorageView& c,
                                    const StorageView* a_shift_compensation,
                                    const StorageView* bias,
                                    const StorageView* residual,
                                    Kernel kernel) const {
      if (a.dtype() != DataType::FLOAT32 || b.dtype() != DataType::FLOAT16
          || c.dtype() != DataType::FLOAT32 || _trans_a || !_trans_b
          || _a_is_packed || _b_is_packed || _alpha != 1 || _beta != 0
          || a_shift_compensation
          || (bias && bias->dtype() != DataType::FLOAT16 && bias->dtype() != DataType::FLOAT32)
          || (residual && residual->dtype() != DataType::FLOAT32))
        return false;

      if (a.rank() < 2 || b.rank() != 2 || a.dim(-1) <= 0 || b.dim(1) != a.dim(-1))
        throw std::invalid_argument("Invalid mixed-precision GEMM dimensions");
      const dim_t k = a.dim(-1), n = b.dim(0), m = a.size() / k;
      const Device device = a.device();
      if (b.device() != device || c.device() != device
          || (bias && (bias->device() != device || bias->size() != n))
          || (residual && (residual->device() != device || residual->size() != m * n)))
        throw std::invalid_argument("Incompatible mixed-precision GEMM operands");

      // In-place projections must finish reading all inputs before replacing c.
      const bool in_place = input_aliases_output(a, c) || input_aliases_output(b, c)
        || (bias && input_aliases_output(*bias, c))
        || (residual && input_aliases_output(*residual, c));
      StorageView temporary(DataType::FLOAT32, device);
      StorageView& result = in_place ? temporary : c;
      Shape shape(a.shape());
      shape.back() = n;
      result.resize(std::move(shape));

      // Both kernels fuse half bias and residual. With float bias, apply both
      // afterwards to preserve the order of additions.
      const bool float_bias = bias && bias->dtype() == DataType::FLOAT32;
      if (m && n) {
        kernel(a.data<float>(), b.data<float16_t>(),
               bias && !float_bias ? bias->data<float16_t>() : nullptr,
               residual && !float_bias ? residual->data<float>() : nullptr,
               result.data<float>(), m, n, k);
        apply_bias_and_activation(result, float_bias ? bias : nullptr, _activation_type,
                                  float_bias ? residual : nullptr);
      }
      if (in_place)
        c = std::move(temporary);
      return true;
    }

  }
}
