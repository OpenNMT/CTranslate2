#pragma once

#include <cmath>

namespace ctranslate2 {
  namespace ops {

#if defined(__CUDACC__) || defined(__HIPCC__)
    __host__ __device__
#endif
    inline double routing_probability(double value, double maximum) {
      return std::isnan(value) || maximum == -INFINITY ? 0.
        : maximum == INFINITY ? double(value == maximum) : std::exp(value - maximum);
    }

  }
}
