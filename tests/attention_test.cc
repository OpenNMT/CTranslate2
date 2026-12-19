#include "test_utils.h"
#include "ctranslate2/devices.h"
#include "ctranslate2/layers/attention.h"
#include "ctranslate2/ops/fused_attention.h"
#include "layers/attention_utils.h"

#include <algorithm>
#include <cmath>

class WindowAttentionTest : public ::testing::TestWithParam<Device> {
  void SetUp() override {
    SKIP_IF_NO_DEVICE(GetParam());
  }
};

TEST_P(WindowAttentionTest, SoftcapPrecedesWindowAndCausalMask) {
  const Device device = GetParam();
  const std::vector<float> q{3, 7, 11}, k{10, -3, 2, -9, 5}, v{1, 3, 5, 7, 9};
  StorageView queries({1, 1, 3, 1}, q, device), keys({1, 1, 5, 1}, k, device),
    values({1, 1, 5, 1}, v, device), lengths({3}, std::vector<int32_t>{3, 4, 5}, device);
  std::vector<float> expected(3), weights(15, 0);
  for (size_t row = 0; row < q.size(); ++row) {
    double sum = 0;
    for (size_t key = row + 1; key < row + 3; ++key) {
      const double p = std::exp(0.5 * std::tanh(double(q[row]) * k[key] / 0.5));
      weights[row * 5 + key] = p;
      sum += p;
    }
    for (size_t key = row + 1; key < row + 3; ++key) {
      weights[row * 5 + key] /= sum;
      expected[row] += weights[row * 5 + key] * v[key];
    }
  }
  for (bool return_attention : {false, true}) {
    StorageView output(DataType::FLOAT32, device), attention(DataType::FLOAT32, device);
    layers::dot_product_attention(queries, keys, values, &lengths,
      nullptr, nullptr, nullptr, nullptr, 0, 0, 0, output,
      return_attention ? &attention : nullptr, true, 1.f, true, true, 1,
      nullptr, nullptr, false, 2, 2, 0.5f);
    expect_storage_eq(output, StorageView({1, 1, 3, 1}, expected), 1e-5f);
    if (return_attention)
      expect_storage_eq(attention, StorageView({1, 1, 3, 5}, weights), 1e-5f);
  }
}

INSTANTIATE_TEST_SUITE_P(CPU, WindowAttentionTest, ::testing::Values(Device::CPU));
#ifdef CT2_WITH_CUDA
INSTANTIATE_TEST_SUITE_P(CUDA, WindowAttentionTest, ::testing::Values(Device::CUDA));
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, WindowAttentionTest, ::testing::Values(Device::MPS));
#endif

#ifdef CT2_WITH_CUDA
#  include "cuda/utils.h"

TEST(AttentionTest, Float16ScoreAccumulation) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  const ctranslate2::cuda::UseTrueFp16GemmInScope use_true_fp16_gemm(true);
  // The unscaled dot product (160000) overflows FP16; the scaled score (20000) fits.
  for (const dim_t heads : {1, 2}) {
    StorageView queries = StorageView({1, heads, 1, 64}, 50.f).to(Device::CUDA).to_float16();
    StorageView values = StorageView({1, heads, 2, 64}, 2.f).to(Device::CUDA).to_float16();
    StorageView relative_keys = StorageView({3, 64}, 50.f).to(Device::CUDA).to_float16();
    for (const bool use_relative_keys : {false, true}) {
      StorageView keys = StorageView({1, heads, 2, 64}, use_relative_keys ? 0.f : 50.f)
        .to(Device::CUDA).to_float16();
      StorageView output(DataType::FLOAT16, Device::CUDA);
      StorageView attention(DataType::FLOAT16, Device::CUDA);
      layers::dot_product_attention(queries, keys, values, nullptr,
                                    use_relative_keys ? &relative_keys : nullptr,
                                    nullptr, nullptr, nullptr,
                                    0, 0, 1, output, &attention, true, 0.125f);
      EXPECT_TRUE(ctranslate2::cuda::use_true_fp16_gemm());
      expect_storage_eq(output.to_float32(), StorageView({1, heads, 1, 64}, 2.f));
      expect_storage_eq(attention.to_float32(), StorageView({1, heads, 1, 2}, 0.5f));
    }
  }
}

TEST(AttentionTest, LowPrecisionAlignmentWithCachedAlibi) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  for (const DataType dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(dtype_name(dtype));
    StorageView queries = StorageView({1, 1, 1, 64}, 1.f).to(Device::CUDA).to(dtype);
    StorageView keys = StorageView({1, 1, 2, 64}, 1.f).to(Device::CUDA).to(dtype);
    StorageView values = StorageView({1, 1, 2, 64}, 2.f).to(Device::CUDA).to(dtype);
    layers::Alibi alibi;
    for (const bool return_attention : {false, true, false, true}) {
      StorageView output(dtype, Device::CUDA);
      StorageView attention(dtype, Device::CUDA);
      layers::dot_product_attention(queries, keys, values, nullptr,
                                    nullptr, nullptr, nullptr, nullptr,
                                    0, 0, 0, output,
                                    return_attention ? &attention : nullptr,
                                    true, 0.125f, true, true, 1, &alibi);
      expect_storage_eq(output.to_float32(), StorageView({1, 1, 1, 64}, 2.f), 0.02f);
    }
  }
}

#endif

#ifdef CT2_WITH_CUDA
TEST(AttentionTest, BidirectionalPrefixDispatchAndFallback) {
  if (get_device_count(Device::CUDA) == 0)
    GTEST_SKIP() << "Requires a CUDA device";
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    constexpr dim_t batch = 3, heads = 2, query_time = 65, key_time = 69, depth = 128;
    const auto q = StorageView({batch, heads, query_time, depth}, 0.125f).to(dtype).to(Device::CUDA);
    const auto k = StorageView({batch, heads, key_time, depth}, 0.25f).to(dtype).to(Device::CUDA);
    StorageView v({batch, heads, key_time, depth});
    for (dim_t i = 0; i < v.size(); ++i)
      v.data<float>()[i] = 0.5f + float((i / depth) % key_time) / 64;
    v = v.to(dtype).to(Device::CUDA);
    StorageView lengths({batch, heads, query_time}, int32_t(0));
    StorageView expected(q.shape(), 0.f);
    for (dim_t b = 0; b < batch; ++b) {
      const dim_t length = b == 0 ? 0 : (b == 1 ? 1 : key_time - 1);
      for (dim_t i = 0; i < heads * query_time; ++i) {
        lengths.data<int32_t>()[b * heads * query_time + i] = length;
        for (dim_t d = 0; d < depth; ++d)
          expected.data<float>()[(b * heads * query_time + i) * depth + d]
            = length ? 0.5f + float(length - 1) / 128 : 0.f;
      }
    }
    const auto mask = lengths.to(Device::CUDA);
    StorageView output(dtype, Device::CUDA);
    const bool fused = ops::FusedAttention(true, true)(q, k, v, &mask, 0.125f, false, output);
#ifndef CT2_WITH_OMNIVOICE_FUSED_ATTENTION
    EXPECT_FALSE(fused);
#endif
    if (fused)
      expect_storage_eq(output.to_float32(), expected, 0.02f);
    layers::dot_product_attention(q, k, v, &mask, nullptr, nullptr, nullptr, nullptr,
                                  0, 0, 0, output, nullptr, true, 0.125f, false, false,
                                  1, nullptr, nullptr, false, 0, 0, 0, 0, true);
    expect_storage_eq(output.to_float32(), expected, 0.02f);
  }
}
#endif

TEST(AttentionTest, AlignmentScorePrecision) {
  std::vector<FloatType> types{{Device::CPU, DataType::FLOAT32, 0.001f}};
#ifdef CT2_WITH_CUDA
  if (get_device_count(Device::CUDA)) {
    types.push_back({Device::CUDA, DataType::FLOAT16, 0.001f});
    types.push_back({Device::CUDA, DataType::BFLOAT16, 0.002f});
  }
#endif
  for (const auto& type : types) {
    const Device device = type.device;
    const DataType dtype = type.dtype;
    SCOPED_TRACE(dtype_name(dtype));
    for (const dim_t heads : {1, 2}) {
      for (const dim_t beam : {1, 2}) {
        // Scores 32768 and 32764 round to the same FP16/BF16 number before softmax.
        StorageView queries({1, heads, beam, 64}, 64.f);
        std::vector<float> keys_data(heads * 3 * 64, 64.f);
        std::vector<float> values_data(heads * 3 * 64, 0.f);
        for (dim_t h = 0; h < heads; ++h) {
          keys_data[h * 3 * 64 + 64] = 63.5f;
          std::fill_n(values_data.begin() + h * 3 * 64, 64, 1.f);
        }
        StorageView keys({1, heads, 3, 64}, keys_data);
        StorageView values({1, heads, 3, 64}, values_data);
        StorageView lengths({heads * beam}, std::vector<int32_t>(heads * beam, 2));
        queries = queries.to(device).to(dtype);
        keys = keys.to(device).to(dtype);
        values = values.to(device).to(dtype);
        lengths = lengths.to(device);
        for (const bool normalized : {false, true}) {
          StorageView output(dtype, device), attention(dtype, device);
          layers::dot_product_attention(queries, keys, values, &lengths,
                                        nullptr, nullptr, nullptr, nullptr,
                                        0, 0, 0, output, &attention, normalized,
                                        0.125f, true, true, beam);
          const float winner = 1.f / (1.f + std::exp(-4.f));
          expect_storage_eq(output.to_float32(),
                            StorageView({1, heads, beam, 64}, winner), type.error);
          std::vector<float> expected;
          for (dim_t row = 0; row < heads * beam; ++row) {
            const std::vector<float> scores = normalized
              ? std::vector<float>{winner, 1.f - winner, 0.f}
              : std::vector<float>{32768.f, 32764.f, 32768.f};
            expected.insert(expected.end(), scores.begin(), scores.end());
          }
          expect_storage_eq(attention.to_float32(),
                            StorageView({beam, heads, 1, 3}, expected).to(dtype).to_float32(), type.error);
          EXPECT_EQ(output.dtype(), dtype);
          EXPECT_EQ(attention.dtype(), dtype);
        }
      }
    }
  }
}

class MockModel : public models::Model {
public:
  MockModel(dim_t num_heads, dim_t num_heads_kv) {
    const dim_t d_model = 64;
    const dim_t d_head = d_model / num_heads;
    
    std::vector<float> linear_0_data(num_heads * d_head * d_model, 0.01f);
    std::vector<float> linear_1_data(2 * num_heads_kv * d_head * d_model, 0.01f);
    
    register_variable("attn/linear_0/weight",
                      StorageView({num_heads * d_head, d_model}, linear_0_data));
    register_variable("attn/linear_1/weight",
                      StorageView({2 * num_heads_kv * d_head, d_model}, linear_1_data));
    register_variable("attn/linear_2/weight",
                      StorageView({d_model, num_heads * d_head}, DataType::FLOAT32));
    register_variable("attn/q_norm/gamma",
                      StorageView({d_model}, std::vector<float>(d_model, 1.0f)));
    register_variable("attn/k_norm/gamma",
                      StorageView({d_head}, std::vector<float>(d_head, 1.0f)));
    
    register_variable("attn/num_heads_kv",
                      StorageView(static_cast<int32_t>(num_heads_kv)));

    set_compute_type(ComputeType::FLOAT32, Device::CPU, 0, false);
  }
protected:
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

class TestableAttention : public layers::MultiHeadAttention {
public:
  using MultiHeadAttention::MultiHeadAttention;
  using MultiHeadAttention::process_cross_attention;
};

class CrossAttentionTest : public ::testing::Test {
protected:
  static constexpr dim_t NUM_HEADS = 4;
  static constexpr dim_t D_MODEL = 64;
  static constexpr dim_t D_HEAD = D_MODEL / NUM_HEADS;
  static constexpr dim_t BATCH = 2;
  static constexpr dim_t Q_LEN = 6;
  static constexpr dim_t V_LEN = 8;

  float get_4d(const StorageView& view, dim_t b, dim_t h, dim_t t, dim_t d) {
    const auto& shape = view.shape();
    return view.data<float>()[b * shape[1] * shape[2] * shape[3] +
                              h * shape[2] * shape[3] + t * shape[3] + d];
  }

};

// MQA: All heads share same K/V
TEST_F(CrossAttentionTest, MultiQueryAttention) {
  MockModel model(NUM_HEADS, /*num_heads_kv=*/1);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);
  // Use non-uniform values to verify normalization is applied
  std::vector<float> value_data(BATCH * V_LEN * D_MODEL);
  for (size_t i = 0; i < value_data.size(); ++i)
    value_data[i] = static_cast<float>(i % 10 + 1);
  std::vector<float> fused_data(BATCH * Q_LEN * NUM_HEADS * D_HEAD);
  for (size_t i = 0; i < fused_data.size(); ++i)
    fused_data[i] = static_cast<float>(i % 10 + 1);
  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, value_data);
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, fused_data);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;
  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);
  // MQA: K/V are replicated to 4D format [batch, num_heads, time, d_head]
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  ASSERT_EQ(cached_values.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  // Verify K/V values are consistent across batch and time dimensions
  // (In MQA, there's only one set of K/V, so we just verify the tensor is valid)
  float k0 = get_4d(cached_keys, 0, 0, 0, 0);
  float v0 = get_4d(cached_values, 0, 0, 0, 0);
  EXPECT_NE(k0, 0.0f) << "K values should be non-zero after projection";
  EXPECT_NE(v0, 0.0f) << "V values should be non-zero after projection";
  // Verify q_norm and k_norm are applied (RMSNorm normalizes to ~1.0 magnitude)
  float q_val = q_proj.data<float>()[0];
  float k_val = cached_keys.data<float>()[0];
  EXPECT_GT(std::abs(q_val), 0.1f) << "q_norm should produce non-zero output";
  EXPECT_LT(std::abs(q_val), 2.0f) << "q_norm should normalize values";
  EXPECT_GT(std::abs(k_val), 0.1f) << "k_norm should produce non-zero output";
  EXPECT_LT(std::abs(k_val), 2.0f) << "k_norm should normalize values";
}

// GQA: Heads within same group share K/V
TEST_F(CrossAttentionTest, GroupedQueryAttention) {
  constexpr dim_t NUM_KV_HEADS = 2;
  constexpr dim_t HEADS_PER_GROUP = NUM_HEADS / NUM_KV_HEADS;

  MockModel model(NUM_HEADS, NUM_KV_HEADS);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);

  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, std::vector<float>(BATCH * V_LEN * D_MODEL, 1.0f));
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, DataType::FLOAT32);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;

  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);

  // GQA: After head replication, shape is [batch, num_heads, time, d_head]
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));

  // Heads in same group share K/V
  for (dim_t group = 0; group < NUM_KV_HEADS; ++group) {
    dim_t first = group * HEADS_PER_GROUP;
    float k_group = get_4d(cached_keys, 0, first, 0, 0);
    float v_group = get_4d(cached_values, 0, first, 0, 0);
    for (dim_t h = first + 1; h < first + HEADS_PER_GROUP; ++h) {
      EXPECT_EQ(get_4d(cached_keys, 0, h, 0, 0), k_group);
      EXPECT_EQ(get_4d(cached_values, 0, h, 0, 0), v_group);
    }
  }
}

// Merged self+cross attention (T5Gemma2 style): self-attention layer also
// projects encoder memory through a separate `memory_kv` linear and concatenates
// the result onto the self-attention K/V before softmax.
class MergedAttentionTest : public ::testing::TestWithParam<Device> {
  void SetUp() override {
    SKIP_IF_NO_DEVICE(GetParam());
  }
};

TEST_P(MergedAttentionTest, PaddedBatchWithBeams) {
  const Device device = GetParam();
  constexpr dim_t NUM_HEADS = 4, NUM_KV = 1, D_HEAD = 16;
  constexpr dim_t D_MODEL = NUM_HEADS * D_HEAD;
  constexpr dim_t QKV_ROWS = (NUM_HEADS + 2 * NUM_KV) * D_HEAD;
  constexpr dim_t KV_ROWS = 2 * NUM_KV * D_HEAD;

  class MergedMockModel : public models::Model {
  public:
    MergedMockModel(Device device) {
      register_variable("attn/linear_0/weight",
                        StorageView({QKV_ROWS, D_MODEL}, std::vector<float>(QKV_ROWS * D_MODEL, 0.01f)));
      register_variable("attn/linear_1/weight",
                        StorageView({D_MODEL, NUM_HEADS * D_HEAD},
                                    std::vector<float>(D_MODEL * NUM_HEADS * D_HEAD, 0.01f)));
      register_variable("attn/memory_kv/weight",
                        StorageView({KV_ROWS, D_MODEL}, std::vector<float>(KV_ROWS * D_MODEL, 0.01f)));
      register_variable("attn/q_norm/gamma", StorageView({D_HEAD}, std::vector<float>(D_HEAD, 1.0f)));
      register_variable("attn/k_norm/gamma", StorageView({D_HEAD}, std::vector<float>(D_HEAD, 1.0f)));
      register_variable("attn/num_heads_kv", StorageView(static_cast<int32_t>(NUM_KV)));
      set_compute_type(ComputeType::FLOAT32, device, 0, false);
      set_device(device);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  MergedMockModel model(device);
  layers::MultiHeadAttention attention(model, "attn", NUM_HEADS, /*self_attention=*/true);
  ASSERT_TRUE(attention.has_merged_encoder_attention());

  constexpr dim_t B = 2, BEAM = 2, Q_LEN = 1, MEM_LEN = 5;
  StorageView queries({B * BEAM, Q_LEN, D_MODEL}, 1.f, device);
  std::vector<float> memory_data(B * MEM_LEN * D_MODEL, 1.f);
  std::fill(memory_data.begin() + MEM_LEN * D_MODEL, memory_data.end(), 2.f);
  StorageView memory({B, MEM_LEN, D_MODEL}, memory_data, device);
  const StorageView lengths({B}, std::vector<int32_t>{3, 5}, device);
  const Padder padder(lengths, MEM_LEN);
  StorageView packed_memory(memory);
  padder.remove_padding(packed_memory);
  ASSERT_EQ(packed_memory.dim(0), 8);

  StorageView output(device), reference(device);
  StorageView self_k(device), self_v(device), mem_k(device), mem_v(device);
  StorageView ref_self_k(device), ref_self_v(device), ref_mem_k(device), ref_mem_v(device);
  for (dim_t step = 0; step < 2; ++step) {
    // Padded values duplicate the last live token, matching Padder::add_padding.
    attention.forward_merged(queries, step == 0 ? &memory : nullptr,
                             nullptr, nullptr, reference,
                             &ref_self_k, &ref_self_v, &ref_mem_k, &ref_mem_v,
                             nullptr, nullptr, step);
    attention.forward_merged(queries, step == 0 ? &packed_memory : nullptr,
                             nullptr, nullptr, output,
                             &self_k, &self_v, &mem_k, &mem_v,
                             nullptr, &padder, step);

    expect_storage_eq(output, reference, 1e-5);
    EXPECT_EQ(output.shape(), (Shape{B * BEAM, Q_LEN, D_MODEL}));
    EXPECT_EQ(mem_k.shape(), (Shape{B, NUM_HEADS, MEM_LEN, D_HEAD}));
    EXPECT_EQ(self_k.shape(), (Shape{B * BEAM, NUM_HEADS, step + 1, D_HEAD}));
  }
}

TEST_P(MergedAttentionTest, PaddedCausalPrefixWithWindow) {
  const Device device = GetParam();
  constexpr dim_t HEADS = 2, WIDTH = 6, BATCH = 2, BEAM = 3, QUERIES = 3, MEMORY = 5;
  class UniformMergedModel : public models::Model {
  public:
    UniformMergedModel(Device device) {
      std::vector<float> qkv(3 * WIDTH * WIDTH, 0.f);
      std::vector<float> memory_kv(2 * WIDTH * WIDTH, 0.f);
      std::vector<float> out(WIDTH * WIDTH, 0.f);
      for (dim_t i = 0; i < WIDTH; ++i) {
        qkv[2 * WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        memory_kv[WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        out[i * WIDTH + i] = 1.f;
      }
      register_variable("attn/linear_0/weight", StorageView({3 * WIDTH, WIDTH}, qkv));
      register_variable("attn/linear_1/weight", StorageView({WIDTH, WIDTH}, out));
      register_variable("attn/memory_kv/weight", StorageView({2 * WIDTH, WIDTH}, memory_kv));
      register_variable("attn/sliding_window", StorageView(int32_t(2)));
      set_compute_type(ComputeType::FLOAT32, device, 0, false);
      set_device(device);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };
  UniformMergedModel model(device);
  layers::MultiHeadAttention attention(model, "attn", HEADS, /*self_attention=*/true);
  std::vector<float> query_data(BATCH * BEAM * QUERIES * WIDTH);
  std::vector<float> memory_data(BATCH * MEMORY * WIDTH);
  std::vector<float> expected_data;
  for (dim_t b = 0; b < BATCH; ++b) {
    for (dim_t m = 0; m < MEMORY; ++m)
      for (dim_t d = 0; d < WIDTH; ++d)
        memory_data[(b * MEMORY + m) * WIDTH + d] =
          (b == 0 ? (m < 2 ? float(2 * (m + 1)) : 1000.f) : float(10 * (m + 1)))
          + 10 * d;
    for (dim_t beam = 0; beam < BEAM; ++beam)
      for (dim_t q = 0; q < QUERIES; ++q) {
        float sum = b == 0 ? 6.f : 150.f;
        const dim_t memory_count = b == 0 ? 2 : MEMORY;
        dim_t count = memory_count;
        for (dim_t key = std::max<dim_t>(0, q - 1); key <= q; ++key) {
          sum += key + 1;
          ++count;
        }
        for (dim_t d = 0; d < WIDTH; ++d) {
          query_data[((b * BEAM + beam) * QUERIES + q) * WIDTH + d] = float(q + 1 + d);
          expected_data.push_back((sum + d * (10 * memory_count + count - memory_count)) / count);
        }
      }
  }
  StorageView queries({BATCH * BEAM, QUERIES, WIDTH}, query_data, device);
  StorageView memory({BATCH, MEMORY, WIDTH}, memory_data, device);
  StorageView query_lengths({BATCH * BEAM}, int32_t(QUERIES), device);
  StorageView memory_lengths({BATCH}, std::vector<int32_t>{2, 5}, device);
  auto self_mask = layers::MultiHeadAttention::prepare_length_mask(
    query_lengths, HEADS, QUERIES, /*mask_future=*/true);
  auto memory_mask = layers::MultiHeadAttention::prepare_length_mask(
    memory_lengths, HEADS, BEAM * QUERIES);
  StorageView output(device);
  attention.forward_merged(queries, &memory, &memory_mask, &self_mask, output,
                           nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0);
  expect_storage_eq(output, StorageView({BATCH * BEAM, QUERIES, WIDTH}, expected_data, device), 1e-5);
}

INSTANTIATE_TEST_SUITE_P(CPU, MergedAttentionTest, ::testing::Values(Device::CPU));
#ifdef CT2_WITH_CUDA
INSTANTIATE_TEST_SUITE_P(CUDA, MergedAttentionTest,
                        ::testing::Values(Device::CUDA));
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, MergedAttentionTest, ::testing::Values(Device::MPS));
#endif

TEST(AttentionTest, EncoderWindowRecognizesPackedMemoryProjection) {
  constexpr dim_t WIDTH = 4;
  class WindowModel : public models::Model {
  public:
    WindowModel(bool packed) {
      // Zero Q/K gives uniform attention over the sliding window; V/output
      // are identity projections. Only the decoder marker's name changes.
      std::vector<float> qkv(3 * WIDTH * WIDTH, 0.f), out(WIDTH * WIDTH, 0.f);
      for (dim_t i = 0; i < WIDTH; ++i) {
        qkv[2 * WIDTH * WIDTH + i * WIDTH + i] = 1.f;
        out[i * WIDTH + i] = 1.f;
      }
      register_variable("attn/linear_0/weight", StorageView({3 * WIDTH, WIDTH}, qkv));
      register_variable("attn/linear_1/weight", StorageView({WIDTH, WIDTH}, out));
      register_variable("attn/sliding_window", StorageView(int32_t(3)));
      register_variable(std::string("decoder/layer_0/self_attention/memory_kv/")
                          + (packed ? "weight_packed" : "weight"),
                        StorageView(0.f));
      set_compute_type(ComputeType::FLOAT32, Device::CPU, 0, false);
    }
  protected:
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  std::vector<float> input_data, expected_data;
  for (const float value : {1.f, 2.f, 4.f, 8.f, 16.f})
    input_data.insert(input_data.end(), WIDTH, value);
  for (const float value : {1.5f, 7.f / 3, 14.f / 3, 28.f / 3, 12.f})
    expected_data.insert(expected_data.end(), WIDTH, value);
  const StorageView input({1, 5, WIDTH}, input_data);
  const StorageView expected({1, 5, WIDTH}, expected_data);
  for (const bool packed : {false, true}) {
    SCOPED_TRACE(packed);
    WindowModel model(packed);
    layers::MultiHeadAttention attention(model, "attn", 1, /*self_attention=*/true);
    StorageView output;
    attention(input, input, nullptr, output);
    expect_storage_eq(output, expected, 1e-5);
  }
}

// MHA: Each head has independent K/V
TEST_F(CrossAttentionTest, StandardMultiHeadAttention) {
  MockModel model(NUM_HEADS, NUM_HEADS);
  TestableAttention attention(model, "attn", NUM_HEADS, false, false, true);

  StorageView queries({BATCH, Q_LEN, D_MODEL}, DataType::FLOAT32);
  StorageView values({BATCH, V_LEN, D_MODEL}, std::vector<float>(BATCH * V_LEN * D_MODEL, 1.0f));
  StorageView fused_proj({BATCH, Q_LEN, NUM_HEADS * D_HEAD}, DataType::FLOAT32);
  StorageView q_proj(DataType::FLOAT32), k_proj(DataType::FLOAT32), v_proj(DataType::FLOAT32);
  StorageView cached_keys(DataType::FLOAT32), cached_values(DataType::FLOAT32);
  dim_t beam = 1;

  attention.process_cross_attention(queries, values, fused_proj, q_proj, k_proj, v_proj,
                                    &cached_keys, &cached_values, nullptr, nullptr, beam);

  // Shape: [batch, num_heads, time, d_head] - each head has own K/V
  ASSERT_EQ(cached_keys.shape(), (Shape{BATCH, NUM_HEADS, V_LEN, D_HEAD}));
  ASSERT_EQ(cached_values.shape(), cached_keys.shape());
}
