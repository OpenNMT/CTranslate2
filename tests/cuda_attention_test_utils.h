#pragma once

#include "ctranslate2/storage_view.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace cuda_attention_test {
  // Inputs are CPU FP32 copies of the actual rounded device inputs. Accumulate
  // dot products and the max-subtracted softmax in double precision.
  inline ctranslate2::StorageView reference_attention(
      const ctranslate2::StorageView& q, const ctranslate2::StorageView& k,
      const ctranslate2::StorageView& v, const ctranslate2::StorageView* lengths,
      float scale, std::vector<ctranslate2::dim_t> rows = {}) {
    using namespace ctranslate2;
    const dim_t queries = q.dim(2), keys = k.dim(2), depth = q.dim(3);
    if (rows.empty()) {
      rows.resize(queries);
      std::iota(rows.begin(), rows.end(), dim_t(0));
    }
    StorageView expected({q.dim(0), q.dim(1), dim_t(rows.size()), depth}, 0.f);
    for (dim_t head = 0; head < q.dim(0) * q.dim(1); ++head) {
      for (size_t r = 0; r < rows.size(); ++r) {
        const dim_t row = rows[r];
        const dim_t limit = lengths
          ? std::max<dim_t>(0, std::min<dim_t>(keys, lengths->at<int32_t>(head * queries + row))) : keys;
        std::vector<double> scores(limit);
        double maximum = -std::numeric_limits<double>::infinity();
        for (dim_t key = 0; key < limit; ++key) {
          double score = 0;
          for (dim_t d = 0; d < depth; ++d)
            score += double(q.at<float>((head * queries + row) * depth + d))
              * k.at<float>((head * keys + key) * depth + d);
          scores[key] = score * scale;
          maximum = std::max(maximum, scores[key]);
        }
        double sum = 0;
        for (auto& score : scores) {
          score = std::exp(score - maximum);
          sum += score;
        }
        for (dim_t d = 0; d < depth; ++d) {
          double value = 0;
          for (dim_t key = 0; key < limit; ++key)
            value += scores[key] / sum * v.at<float>((head * keys + key) * depth + d);
          expected.at<float>((head * dim_t(rows.size()) + r) * depth + d) = float(value);
        }
      }
    }
    return expected;
  }
}
