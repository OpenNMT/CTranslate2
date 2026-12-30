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

float moe_reference_round(float value, DataType dtype) {
  if (dtype == DataType::FLOAT16)
    return float(float16_t(value));
  if (dtype == DataType::BFLOAT16)
    return float(bfloat16_t(value));
  return value;
}

StorageView reference_moe_experts(const StorageView& x, const StorageView& ids,
                                  const StorageView& probabilities,
                                  const std::vector<std::array<StorageView, 3>>& host) {
  const auto dtype = x.dtype();
  const dim_t rows = x.dim(0), hidden = x.dim(1), topk = ids.dim(1);
  const dim_t experts = host.size(), intermediate = host.front()[0].dim(0);
  const auto xv = x.to_float32().to_vector<float>();
  std::vector<float> reference(rows * hidden, 0);
  for (dim_t e = 0; e < experts; ++e) {
    const auto gate = host[e][0].to_float32().to_vector<float>();
    const auto up = host[e][1].to_float32().to_vector<float>();
    const auto down = host[e][2].to_float32().to_vector<float>();
    for (dim_t r = 0; r < rows; ++r)
      for (dim_t slot = 0; slot < topk; ++slot) {
        if (ids.data<int32_t>()[r * topk + slot] != e)
          continue;
        std::vector<float> inner(intermediate);
        for (dim_t f = 0; f < intermediate; ++f) {
          double g = 0, u = 0;
          for (dim_t d = 0; d < hidden; ++d) {
            g += double(xv[r * hidden + d]) * gate[f * hidden + d];
            u += double(xv[r * hidden + d]) * up[f * hidden + d];
          }
          const float rounded_gate = moe_reference_round(float(g), dtype);
          const float activated =
              moe_reference_round(rounded_gate / (1.f + std::exp(-rounded_gate)), dtype);
          inner[f] =
              moe_reference_round(activated * moe_reference_round(float(u), dtype), dtype);
        }
        const float probability =
            moe_reference_round(probabilities.data<float>()[r * topk + slot], dtype);
        for (dim_t d = 0; d < hidden; ++d) {
          double sum = 0;
          for (dim_t f = 0; f < intermediate; ++f)
            sum += double(inner[f]) * down[d * intermediate + f];
          const float contribution = moe_reference_round(
              moe_reference_round(float(sum), dtype) * probability, dtype);
          reference[r * hidden + d] =
              moe_reference_round(reference[r * hidden + d] + contribution, dtype);
        }
      }
  }
  return StorageView({rows, hidden}, reference);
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
