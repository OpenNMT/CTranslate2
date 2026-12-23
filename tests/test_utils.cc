#include "test_utils.h"

#include <algorithm>
#include <limits>

extern std::string g_data_dir;

const std::string& get_data_dir() {
  return g_data_dir;
}

std::string default_model_dir() {
  return g_data_dir + "/models/v2/aren-transliteration";
}

void fill_attention_inputs(StorageView& q, StorageView& k, StorageView& v,
                           std::array<float, 3> frequencies,
                           std::array<float, 3> scales,
                           std::array<float, 3> offsets) {
  for (dim_t i = 0; i < q.size(); ++i)
    q.at<float>(i) = offsets[0] + std::sin(float(i) * frequencies[0]) * scales[0];
  for (dim_t i = 0; i < k.size(); ++i)
    k.at<float>(i) = offsets[1] + std::cos(float(i) * frequencies[1]) * scales[1];
  for (dim_t i = 0; i < v.size(); ++i)
    v.at<float>(i) = offsets[2] + std::sin(float(i) * frequencies[2]) * scales[2];
}

StorageView reference_attention(const StorageView& q, const StorageView& k,
                                const StorageView& v, const StorageView* lengths,
                                float scale) {
  // Inputs are FP32 copies of the actual rounded device inputs. Accumulate
  // dot products and max-subtracted softmax in double precision.
  StorageView expected(q.shape(), 0.f);
  const dim_t queries = q.dim(2), keys = k.dim(2), depth = q.dim(3);
  for (dim_t head = 0; head < q.dim(0) * q.dim(1); ++head)
    for (dim_t row = 0; row < queries; ++row) {
      const dim_t limit = lengths
        ? std::max<dim_t>(0, std::min<dim_t>(keys, lengths->at<int32_t>(head * queries + row)))
        : keys;
      std::vector<double> scores(limit);
      double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
      for (dim_t key = 0; key < limit; ++key) {
        double score = 0;
        for (dim_t d = 0; d < depth; ++d)
          score += double(q.at<float>((head * queries + row) * depth + d))
            * k.at<float>((head * keys + key) * depth + d);
        scores[key] = score * scale;
        maximum = std::max(maximum, scores[key]);
      }
      for (double& score : scores) {
        score = std::exp(score - maximum);
        sum += score;
      }
      for (dim_t d = 0; d < depth; ++d) {
        double value = 0;
        for (dim_t key = 0; key < limit; ++key)
          value += scores[key] / sum * v.at<float>((head * keys + key) * depth + d);
        expected.at<float>((head * queries + row) * depth + d) = float(value);
      }
    }
  return expected;
}
