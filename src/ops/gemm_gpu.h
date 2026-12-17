#pragma once

#include "ctranslate2/types.h"

namespace ctranslate2 {
  namespace ops {

    void dense_f16_fp32(const float* input, const float16_t* weight,
                        const float16_t* bias, const float* residual, float* output,
                        dim_t m, dim_t n, dim_t k);

  }
}
