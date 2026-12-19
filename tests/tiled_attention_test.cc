#include "test_utils.h"
#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/transpose.h"
#include "layers/attention_utils.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#ifdef CT2_WITH_MPS
#  include "mps/kernels.h"

namespace {

// Exercise all kernel tiles independently of the operator's performance gate.
bool run_tiled_kernel(const StorageView& q, const StorageView& k, const StorageView& v,
                      const StorageView* lengths, float scale, StorageView& output) {
  output.resize_as(q);
  return mps::tiled_attention(q.dtype(), q.buffer(), k.buffer(), v.buffer(),
                              lengths ? lengths->data<int32_t>() : nullptr,
                              output.buffer(), q.dim(0) * q.dim(1), q.dim(2),
                              k.dim(2), q.dim(3), scale);
}

StorageView reference_attention(const StorageView& q, const StorageView& k,
                                const StorageView& v, const StorageView* lengths,
                                float scale) {
  StorageView expected(q.shape());
  const dim_t queries = q.dim(2), keys = k.dim(2), depth = q.dim(3);
  for (dim_t b = 0; b < q.dim(0) * q.dim(1); ++b)
    for (dim_t row = 0; row < queries; ++row) {
      const dim_t limit = lengths
        ? std::max<dim_t>(0, std::min<dim_t>(keys, lengths->at<int32_t>(b * queries + row)))
        : keys;
      std::vector<double> weights(limit);
      double maximum = -std::numeric_limits<double>::infinity(), sum = 0;
      for (dim_t key = 0; key < limit; ++key) {
        double score = 0;
        for (dim_t d = 0; d < depth; ++d)
          score += double(q.at<float>((b * queries + row) * depth + d))
            * k.at<float>((b * keys + key) * depth + d);
        weights[key] = score * scale;
        maximum = std::max(maximum, weights[key]);
      }
      for (double& weight : weights) {
        weight = std::exp(weight - maximum);
        sum += weight;
      }
      for (dim_t d = 0; d < depth; ++d) {
        double value = 0;
        for (dim_t key = 0; key < limit; ++key)
          value += weights[key] / sum * v.at<float>((b * keys + key) * depth + d);
        expected.at<float>((b * queries + row) * depth + d) = float(value);
      }
    }
  return expected;
}

}  // namespace

TEST(MPSTiledAttentionTest, MatchesDoubleReferenceAcrossTilesMasksAndHeadTails) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  if (!mps::supports_tiled_attention(DataType::FLOAT32, 128))
    GTEST_SKIP() << "Requires Apple GPU family 7 and a 32-lane, 128-thread matrix pipeline";
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (dim_t depth : {7, 64, 65, 128})
      for (dim_t queries : {2, 33, 65}) {
        SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << depth << ' ' << queries);
        const dim_t keys = queries == 65 ? 178 : 37;
        StorageView q({2, 2, queries, depth}), k({2, 2, keys, depth}), v(k.shape());
        for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f) * .3f;
        for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .024f) * 1.5f;
        for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .009f) * .2f;
        // Identity values expose the softmax probabilities directly in one case.
        if (depth == 64 && queries == 33)
          for (dim_t b = 0; b < 4; ++b)
            for (dim_t key = 0; key < keys; ++key)
              for (dim_t d = 0; d < depth; ++d)
                v.at<float>((b * keys + key) * depth + d) = key == d ? 1.f : 0.f;
        // Large scores exercise the online maximum/rescaling across key tiles.
        for (dim_t d = 0; d < depth; ++d) q.at<float>(depth + d) = 300.f;
        q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
        StorageView lengths({2, 2, queries}, DataType::INT32);
        for (dim_t b = 0; b < 4; ++b)
          for (dim_t row = 0; row < queries; ++row)
            lengths.at<int32_t>(b * queries + row) = b == 3 ? -1
              : (row % 7 == 0 ? 0 : (b == 0 ? keys + 5 : std::min(keys, row + 1)));
        const auto qgpu = q.to(dtype).to(Device::MPS), kgpu = k.to(dtype).to(Device::MPS),
          vgpu = v.to(dtype).to(Device::MPS), lgpu = lengths.to(Device::MPS);
        const float scale = 1.f / std::sqrt(float(depth));
        for (bool masked : {false, true}) {
          SCOPED_TRACE(masked);
          const auto expected = reference_attention(q, k, v, masked ? &lengths : nullptr, scale);
          StorageView output(dtype, Device::MPS);
          ASSERT_TRUE(run_tiled_kernel(qgpu, kgpu, vgpu, masked ? &lgpu : nullptr,
                                        scale, output));
          expect_storage_eq(output.to_float32(), expected,
                            dtype == DataType::FLOAT16 ? 3e-4f : 1e-4f);
          // Each tile owns its query rows, so exact Q/output aliasing is safe.
          auto in_place = qgpu;
          ASSERT_TRUE(run_tiled_kernel(in_place, kgpu, vgpu, masked ? &lgpu : nullptr,
                                        scale, in_place));
          expect_storage_eq(in_place.to_float32(), output.to_float32(), 0);
        }
      }
}

TEST(MPSTiledAttentionTest, LongContextMatchesDoubleReference) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  if (!mps::supports_tiled_attention(DataType::FLOAT32, 7))
    GTEST_SKIP() << "Tiled matrix pipeline unavailable";
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    StorageView q({1, 1, 2051, 7}), k({1, 1, 4096, 7}), v(k.shape());
    for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .13f);
    for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .17f);
    for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .21f);
    q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
    const auto expected = reference_attention(q, k, v, nullptr, .37f);
    StorageView output(dtype, Device::MPS);
    ASSERT_TRUE(run_tiled_kernel(q.to(dtype).to(Device::MPS), k.to(dtype).to(Device::MPS),
                                  v.to(dtype).to(Device::MPS), nullptr, .37f, output));
    expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? 3e-5f : 2e-6f);
  }
}

TEST(MPSTiledAttentionTest, RejectsUnsupportedShapesMetadataAndAliases) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  StorageView q({1, 1, 33, 64}, .1f, Device::MPS), output(q.shape(), 0.f, Device::MPS);
  for (dim_t depth : {0, 129})
    EXPECT_FALSE(mps::supports_tiled_attention(DataType::FLOAT32, depth));
  EXPECT_FALSE(mps::supports_tiled_attention(DataType::BFLOAT16, 64));
  for (dim_t queries : {1, 4097})
    EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
      nullptr, output.buffer(), 1, queries, 33, 64, 1.f));
  for (dim_t keys : {0, 4097})
    EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
      nullptr, output.buffer(), 1, 33, keys, 64, 1.f));
  for (float scale : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()})
    EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
      nullptr, output.buffer(), 1, 33, 33, 64, scale));
  EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
    nullptr, q.buffer(), 1, 33, 33, 64, 1.f));
  StorageView k(q.shape(), .2f, Device::MPS), v(q.shape(), .3f, Device::MPS);
  EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), k.buffer(), v.buffer(),
    reinterpret_cast<const int32_t*>(q.buffer()), q.buffer(), 1, 33, 33, 64, 1.f));
  EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), k.buffer(), v.buffer(),
    nullptr, static_cast<char*>(q.buffer()) + sizeof(float), 1, 33, 33, 64, 1.f));
}

TEST(MPSTiledAttentionTest, RejectsMalformedMasksBeforeChangingOutput) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  StorageView q({1, 4, 32, 64}, float16_t(.1f), Device::MPS), k(q), v(q);
  StorageView output({1}, float16_t(.7f), Device::MPS);
  StorageView wrong_shape({128}, int32_t(32), Device::MPS);
  StorageView null_mask({1, 4, 32}, static_cast<int32_t*>(nullptr), Device::MPS);
  StorageView wrong_dtype({1, 4, 32}, 32.f, Device::MPS);
  StorageView cpu_mask({1, 4, 32}, int32_t(32));
  StorageView short_mask({1, 4, 31}, int32_t(32), Device::MPS);
  const auto* original = output.buffer();
  for (const auto* mask : {&wrong_shape, &null_mask, &wrong_dtype, &cpu_mask, &short_mask}) {
    EXPECT_FALSE(ops::FusedAttention(true)(q, k, v, mask, .125f, false, output));
    EXPECT_EQ(output.buffer(), original);
    EXPECT_EQ(output.shape(), (Shape{1}));
    expect_storage_eq(output, StorageView({1}, float16_t(.7f)));
  }
  auto full_precision = q.to_float32();
  EXPECT_FALSE(ops::FusedAttention(true)(q, full_precision, v, nullptr, .125f, false, output));
  EXPECT_FALSE(ops::FusedAttention(true)(q, k, v, nullptr, .125f, true, output));
}

TEST(MPSTiledAttentionTest, RejectsInputViewsBeforeOutputReallocation) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  StorageView q({1, 4, 32, 64}, float16_t(.1f), Device::MPS);
  StorageView k({1, 4, 16, 64}, float16_t(.2f), Device::MPS), v(k);
  const ops::FusedAttention attention(true);
  for (int input : {0, 1, 2}) {
    SCOPED_TRACE(input);
    StorageView output(k.shape(), float16_t(.3f), Device::MPS);
    const auto* original = output.buffer();
    StorageView alias(k.shape(), output.data<float16_t>(), Device::MPS);
    StorageView mask({1, 4, 32}, reinterpret_cast<int32_t*>(output.buffer()), Device::MPS);
    EXPECT_FALSE(attention(q, input == 0 ? alias : k, input == 1 ? alias : v,
                           input == 2 ? &mask : nullptr, .125f, false, output));
    EXPECT_EQ(output.buffer(), original);
    EXPECT_EQ(output.shape(), k.shape());
    expect_storage_eq(output, StorageView(k.shape(), float16_t(.3f)));
  }
  StorageView partial({1}, q.data<float16_t>() + 1, Device::MPS);
  EXPECT_FALSE(attention(q, k, v, nullptr, .125f, false, partial));
}

TEST(MPSTiledAttentionTest, ShortOperatorMatchesReferenceAndAllowsExactQueryAlias) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  if (!mps::supports_tiled_attention(DataType::FLOAT32, 64))
    GTEST_SKIP() << "Tiled matrix pipeline unavailable";
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16}) {
    StorageView q({1, 4, 32, 64}), k(q.shape()), v(q.shape());
    for (dim_t i = 0; i < q.size(); ++i) {
      q.at<float>(i) = std::sin(float(i) * .17f);
      k.at<float>(i) = std::cos(float(i) * .13f);
      v.at<float>(i) = std::sin(float(i) * .23f);
    }
    q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
    StorageView lengths({1, 4, 32}, DataType::INT32);
    for (dim_t i = 0; i < lengths.size(); ++i)
      lengths.at<int32_t>(i) = int32_t(i % 37) - 2;
    auto qgpu = q.to(dtype).to(Device::MPS);
    const auto kgpu = k.to(dtype).to(Device::MPS), vgpu = v.to(dtype).to(Device::MPS);
    const auto mask = lengths.to(Device::MPS);
    if (dtype == DataType::FLOAT32) {
      StorageView output(dtype, Device::MPS);
      EXPECT_FALSE(ops::FusedAttention(true)(qgpu, kgpu, vgpu, &mask, .125f, false, output));
      continue;
    }
    for (bool masked : {false, true}) {
      const auto expected = reference_attention(q, k, v, masked ? &lengths : nullptr, .125f);
      StorageView output(dtype, Device::MPS);
      ASSERT_TRUE(ops::FusedAttention(true)(qgpu, kgpu, vgpu, masked ? &mask : nullptr,
                                           .125f, false, output));
      auto in_place = qgpu;
      ASSERT_TRUE(ops::FusedAttention(true)(in_place, kgpu, vgpu, masked ? &mask : nullptr,
                                           .125f, false, in_place));
      expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? 5e-4f : 1e-5f);
      expect_storage_eq(in_place.to_float32(), output.to_float32(), 0);
    }
  }
}

TEST(MPSTiledAttentionTest, SlowerShapesRetainGenericAttentionWhenOptedIn) {
  SKIP_IF_NO_DEVICE(Device::MPS);
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (const Shape& shape : {Shape{1, 4, 128, 64}, Shape{1, 4, 512, 64},
                              Shape{1, 12, 1500, 64}, Shape{1, 4, 2048, 64},
                              Shape{1, 16, 1024, 128}, Shape{1, 4, 32, 65}}) {
      SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << shape[2] << ' ' << shape[3]);
      auto q = StorageView(shape, .1f).to(dtype).to(Device::MPS);
      auto k = q, v = q;
      auto output = StorageView({1}, .7f).to(dtype).to(Device::MPS);
      const auto* original = output.buffer();
      EXPECT_FALSE(ops::FusedAttention(true)(q, k, v, nullptr, .125f, false, output));
      EXPECT_EQ(output.buffer(), original);
      EXPECT_EQ(output.shape(), (Shape{1}));
      // Exercise the actual shared fallback on the Whisper encoder shape.
      if (shape[2] == 1500) {
        layers::dot_product_attention(q, k, v, nullptr, nullptr, nullptr, nullptr, nullptr,
          0, 0, 0, output, nullptr, true, .125f, false, false, 1,
          nullptr, nullptr, false, 0, 0, 0, 0, true);
        expect_storage_eq(output.to_float32(), q.to_float32(), dtype == DataType::FLOAT16 ? 2e-4f : 1e-5f);
      }
    }
}
#endif

class TiledAttentionDispatchTest : public ::testing::TestWithParam<Device> {
  void SetUp() override { SKIP_IF_NO_DEVICE(GetParam()); }
};

TEST_P(TiledAttentionDispatchTest, SharedHelperRetainsGenericFallbacks) {
  const Device device = GetParam();
  std::vector<DataType> types{DataType::FLOAT32};
  if (device == Device::MPS) types = {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16};
  if (device == Device::CUDA) {
    if (mayiuse_float16(device)) types.push_back(DataType::FLOAT16);
    if (mayiuse_bfloat16(device)) types.push_back(DataType::BFLOAT16);
  }
  for (DataType dtype : types)
    for (const Shape& shape : {Shape{1, 4, 32, 64}, Shape{1, 2, 33, 7}, Shape{1, 2, 33, 129}}) {
      const dim_t depth = shape[3];
      StorageView q(shape), k(q.shape()), v(q.shape());
      for (dim_t i = 0; i < q.size(); ++i) {
        q.at<float>(i) = std::sin(float(i) * .17f);
        k.at<float>(i) = std::cos(float(i) * .13f);
        v.at<float>(i) = std::sin(float(i) * .23f);
      }
      q = q.to(dtype).to(device); k = k.to(dtype).to(device); v = v.to(dtype).to(device);
      StorageView output(dtype, device), expected(dtype, device), scores(dtype, device);
      StorageView interleaved(dtype, device);
      ops::Transpose({0, 2, 1, 3})(q, interleaved);
      if (device == Device::CPU)
        EXPECT_FALSE(ops::FusedAttention(true)(q, k, v, nullptr, .125f, false, output));
      const char* disabled = std::getenv("CT2_MPS_DISABLE_TILED_ATTENTION");
      if (device == Device::MPS && disabled && disabled[0] && disabled[0] != '0')
        EXPECT_FALSE(ops::FusedAttention(true)(q, k, v, nullptr, .125f, false, output));
      for (int feature : {0, 1, 2, 3, 4, 5}) {
        SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << depth << ' ' << feature);
        const auto run = [&](bool tiled, StorageView& result) {
          layers::dot_product_attention(feature == 5 ? interleaved : q,
            k, v, nullptr, nullptr, nullptr, nullptr, nullptr,
            0, 0, 0, result, feature == 1 ? &scores : nullptr, true, .125f,
            false, false, 1, nullptr, nullptr, feature == 5,
            feature == 3 ? 7 : 0, 0, feature == 2 ? .5f : 0,
            feature == 4 ? 5 : 0, tiled);
        };
        run(false, expected);
        const auto expected_scores = scores;
        if (feature == 1)
          scores = StorageView(scores.shape(), std::numeric_limits<float>::quiet_NaN(), device).to(dtype);
        run(true, output);
        expect_storage_eq(output.to_float32(), expected.to_float32(),
                          dtype == DataType::FLOAT32 ? 1e-5f : .003f);
        if (feature == 1)
          expect_storage_eq(scores.to_float32(), expected_scores.to_float32(), 0);
      }
    }
}

INSTANTIATE_TEST_SUITE_P(CPU, TiledAttentionDispatchTest, ::testing::Values(Device::CPU));
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
INSTANTIATE_TEST_SUITE_P(CUDA, TiledAttentionDispatchTest, ::testing::Values(Device::CUDA));
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, TiledAttentionDispatchTest, ::testing::Values(Device::MPS));
#endif
