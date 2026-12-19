#include "test_utils.h"
#include "cuda_attention_test_utils.h"
#include "ctranslate2/ops/fused_attention.h"
#include "layers/attention_utils.h"

#include <cmath>
#include <cstdlib>
#include <future>
#include <limits>

#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
#include "cuda/utils.h"

namespace {
  class CUDATiledAttentionTest : public ::testing::Test {
    void SetUp() override {
      SKIP_IF_NO_DEVICE(Device::CUDA);
#ifndef CT2_WITH_FLASH_ATTN
      GTEST_SKIP() << "Requires WITH_FLASH_ATTN=ON";
#else
      if (std::getenv("CT2_TEST_CUDA_UNSUPPORTED_ATTENTION_IMAGE"))
        GTEST_SKIP() << "Qualifying an intentionally unsupported compiled image";
      if (ctranslate2::cuda::get_device_properties().major < 8)
        GTEST_SKIP() << "Requires an SM80 or newer device and compiled kernel";
#endif
    }
  };

  class CUDAAttentionFallbackTest : public ::testing::Test {
    void SetUp() override { SKIP_IF_NO_DEVICE(Device::CUDA); }
  };
}

TEST_F(CUDATiledAttentionTest, PerQueryPrefixesTailsAndAliasesMatchDoubleReference) {
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16})
    for (const dim_t depth : {1, 7, 32, 64, 65, 95, 96, 97, 127, 128})
      for (const dim_t queries : {1, 33, 65}) {
        SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << depth << ' ' << queries);
        const dim_t keys = queries == 65 ? 139 : 37;
        StorageView q({2, 3, queries, depth}), k({2, 3, keys, depth}), v(k.shape());
        for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f) * .3f;
        for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .024f) * 1.5f;
        for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .009f) * .2f;
        if (queries > 1)
          for (dim_t d = 0; d < depth; ++d) q.at<float>(depth + d) = 300.f;
        q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
        StorageView lengths({2, 3, queries}, DataType::INT32);
        const std::vector<int32_t> limits{std::numeric_limits<int32_t>::min(), -1, 0, 1,
          int32_t(keys / 2), int32_t(keys - 1), int32_t(keys), std::numeric_limits<int32_t>::max()};
        for (dim_t head = 0; head < 6; ++head)
          for (dim_t row = 0; row < queries; ++row)
            lengths.at<int32_t>(head * queries + row) = head == 5 ? 0 : limits[(head + row) % limits.size()];
        const auto dq = q.to(dtype).to(Device::CUDA), dk = k.to(dtype).to(Device::CUDA),
          dv = v.to(dtype).to(Device::CUDA), dl = lengths.to(Device::CUDA);
        const float scale = 1.f / std::sqrt(float(depth));
        for (const bool masked : {false, true}) {
          SCOPED_TRACE(masked);
          const auto expected = cuda_attention_test::reference_attention(q, k, v, masked ? &lengths : nullptr, scale);
          StorageView output(dtype, Device::CUDA);
          ASSERT_TRUE(ops::FusedAttention(true)(dq, dk, dv, masked ? &dl : nullptr, scale, false, output));
          expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? .003f : .02f);
          if (masked) {
            const auto host = output.to_float32().to(Device::CPU);
            for (dim_t row = 0; row < lengths.size(); ++row)
              if (lengths.at<int32_t>(row) <= 0) {
                for (dim_t d = 0; d < depth; ++d) EXPECT_EQ(host.at<float>(row * depth + d), 0.f);
              }
          }
          auto in_place = dq;
          ASSERT_TRUE(ops::FusedAttention(true)(in_place, dk, dv, masked ? &dl : nullptr, scale, false, in_place));
          expect_storage_eq(in_place.to_float32(), output.to_float32(), 0);
          // A different StorageView can still be an exact Q/output alias.
          auto shared = dq;
          if (dtype == DataType::FLOAT16) {
            StorageView alias(shared.shape(), shared.data<float16_t>(), Device::CUDA);
            ASSERT_TRUE(ops::FusedAttention(true)(shared, dk, dv, masked ? &dl : nullptr, scale, false, alias));
            expect_storage_eq(alias.to_float32(), output.to_float32(), 0);
          } else {
            StorageView alias(shared.shape(), shared.data<bfloat16_t>(), Device::CUDA);
            ASSERT_TRUE(ops::FusedAttention(true)(shared, dk, dv, masked ? &dl : nullptr, scale, false, alias));
            expect_storage_eq(alias.to_float32(), output.to_float32(), 0);
          }
        }
      }
}

TEST_F(CUDATiledAttentionTest, SoftmaxProbabilitiesAndLargeFiniteScores) {
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    for (const bool large : {false, true})
      for (const auto& shape : std::vector<Shape>{{2, 2, 69, 64}, {2, 2, 33, 65}}) {
        const dim_t queries = shape[2], keys = 61, depth = shape[3];
        StorageView q({2, 2, queries, depth}), k({2, 2, keys, depth}), v(k.shape(), 0.f);
        StorageView lengths({2, 2, queries}, DataType::INT32);
        for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = large ? 300.f : std::sin(float(i) * .031f);
        for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = large ? 300.f : std::cos(float(i) * .017f);
        for (dim_t head = 0; head < 4; ++head) {
          for (dim_t key = 0; key < keys; ++key) v.at<float>((head * keys + key) * depth + key) = 1.f;
          for (dim_t row = 0; row < queries; ++row)
            lengths.at<int32_t>(head * queries + row) = row % 4 == 0 ? 0 : (row % 4 == 1 ? 1 : keys);
        }
        q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32();
        const auto expected = cuda_attention_test::reference_attention(q, k, v, &lengths, .125f);
        const auto dl = lengths.to(Device::CUDA);
        StorageView output(dtype, Device::CUDA);
        ASSERT_TRUE(ops::FusedAttention(true)(q.to(dtype).to(Device::CUDA), k.to(dtype).to(Device::CUDA),
          v.to(dtype).to(Device::CUDA), &dl, .125f, false, output));
        expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? .001f : .01f);
      }
  }
}

TEST_F(CUDATiledAttentionTest, LongAndUnequalSequencesMatchDoubleReference) {
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16})
    for (const auto& shape : std::vector<Shape>{{1, 2, 65, 7}, {1, 2, 4097, 65}}) {
      const dim_t keys = shape[2] == 65 ? 8193 : 17;
      StorageView q(shape), k({shape[0], shape[1], keys, shape[3]}), v(k.shape());
      StorageView lengths({shape[0], shape[1], shape[2]}, DataType::INT32);
      for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .13f);
      for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .17f);
      for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .21f);
      for (dim_t i = 0; i < lengths.size(); ++i) lengths.at<int32_t>(i) = i % 11 == 0 ? 0 : keys - i % keys;
      q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
      const auto expected = cuda_attention_test::reference_attention(q, k, v, &lengths, .37f);
      const auto dl = lengths.to(Device::CUDA);
      StorageView output(dtype, Device::CUDA);
      ASSERT_TRUE(ops::FusedAttention(true)(q.to(dtype).to(Device::CUDA), k.to(dtype).to(Device::CUDA),
        v.to(dtype).to(Device::CUDA), &dl, .37f, false, output));
      expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? .002f : .02f);
    }
}

TEST_F(CUDATiledAttentionTest, MultipleTilesKeepIndependentRowsAndHandleTails) {
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16})
    for (const dim_t depth : {64, 128}) {
      SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << depth);
      constexpr dim_t queries = 257, keys = 259;
      StorageView q({1, 2, queries, depth}), k({1, 2, keys, depth}), v(k.shape());
      StorageView lengths({1, 2, queries}, DataType::INT32);
      for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .013f);
      for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .019f);
      for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = .2f + std::sin(float(i) * .027f);
      for (dim_t i = 0; i < lengths.size(); ++i)
        lengths.at<int32_t>(i) = i % 9 == 0 ? 0 : (i * 17) % (keys + 1);
      q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
      const auto dq = q.to(dtype).to(Device::CUDA), dk = k.to(dtype).to(Device::CUDA),
        dv = v.to(dtype).to(Device::CUDA), dl = lengths.to(Device::CUDA);
      const float scale = 1.f / std::sqrt(float(depth));
      for (const bool masked : {false, true}) {
        const auto expected = cuda_attention_test::reference_attention(q, k, v, masked ? &lengths : nullptr, scale);
        StorageView output(dtype, Device::CUDA);
        ASSERT_TRUE(ops::FusedAttention(true)(dq, dk, dv, masked ? &dl : nullptr, scale, false, output));
        expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? .003f : .02f);
        auto in_place = dq;
        ASSERT_TRUE(ops::FusedAttention(true)(in_place, dk, dv, masked ? &dl : nullptr, scale, false, in_place));
        expect_storage_eq(in_place.to_float32(), output.to_float32(), 0);
      }
    }
}

TEST_F(CUDATiledAttentionTest, SmallQueriesAndOddStridesMatchDoubleReference) {
  // Include both sides of the small-query/key dispatch boundaries, and key
  // counts below and above one eight-lane group's first key assignment.
  const std::vector<Shape> shapes{{2, 3, 33, 513, 65}, {1, 2, 64, 1024, 65},
    {2, 2, 1, 7, 65}, {1, 2, 33, 9, 95}, {1, 2, 65, 513, 65},
    {1, 2, 33, 1025, 65}, {1, 2, 33, 1, 65}};
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16})
    for (const auto& shape : shapes) {
      const dim_t batch = shape[0], heads = shape[1], queries = shape[2], keys = shape[3], depth = shape[4];
      SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << queries << ' ' << keys << ' ' << depth);
      StorageView q({batch, heads, queries, depth}), k({batch, heads, keys, depth}), v(k.shape());
      StorageView lengths({batch, heads, queries}, DataType::INT32);
      for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f);
      for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .031f) * .8f;
      for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = .25f + std::sin(float(i) * .025f);
      const std::vector<int32_t> limits{std::numeric_limits<int32_t>::min(), -1, 0, 1, 7, 8, 9,
        int32_t(keys / 2), int32_t(keys), std::numeric_limits<int32_t>::max()};
      for (dim_t i = 0; i < lengths.size(); ++i) lengths.at<int32_t>(i) = limits[i % limits.size()];
      q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
      const auto dq = q.to(dtype).to(Device::CUDA), dk = k.to(dtype).to(Device::CUDA),
        dv = v.to(dtype).to(Device::CUDA), dl = lengths.to(Device::CUDA);
      const float scale = 1.f / std::sqrt(float(depth));
      for (const bool masked : {false, true}) {
        const auto expected = cuda_attention_test::reference_attention(q, k, v, masked ? &lengths : nullptr, scale);
        StorageView output(dtype, Device::CUDA);
        ASSERT_TRUE(ops::FusedAttention(true)(dq, dk, dv, masked ? &dl : nullptr, scale, false, output));
        expect_storage_eq(output.to_float32(), expected, dtype == DataType::FLOAT16 ? .001f : .01f);
        auto in_place = dq;
        ASSERT_TRUE(ops::FusedAttention(true)(in_place, dk, dv, masked ? &dl : nullptr, scale, false, in_place));
        expect_storage_eq(in_place.to_float32(), output.to_float32(), 0);
      }
    }
}

TEST_F(CUDATiledAttentionTest, UnalignedInputsAndOutputRemainCorrect) {
  for (const dim_t depth : {64, 65, 96}) {
    const Shape shape{1, 2, 33, depth};
    const dim_t size = compute_size(shape);
    const auto run = [&](auto initial) {
      using T = decltype(initial);
      StorageView qbase({size + 1}, initial, Device::CUDA),
        kbase({size + 1}, T(.2f), Device::CUDA),
        vbase({size + 1}, T(.5f), Device::CUDA),
        obase({size + 1}, T(0.f), Device::CUDA);
      StorageView q(shape, qbase.data<T>() + 1, Device::CUDA),
        k(shape, kbase.data<T>() + 1, Device::CUDA),
        v(shape, vbase.data<T>() + 1, Device::CUDA),
        output(shape, obase.data<T>() + 1, Device::CUDA);
      ASSERT_TRUE(ops::FusedAttention(true)(q, k, v, nullptr, .125f, false, output));
      expect_storage_eq(output.to_float32(), StorageView(shape, .5f), .001f);
      EXPECT_EQ(obase.to_float32().to(Device::CPU).at<float>(0), 0.f);
    };
    run(float16_t(.1f));
    run(bfloat16_t(.1f));
  }
}

TEST_F(CUDATiledAttentionTest, SmallQuerySoftmaxKeepsLargeFiniteValuesFinite) {
  const Shape shape{1, 2, 33, 65};
  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    const float value = dtype == DataType::FLOAT16 ? 60000.f : 3e38f;
    const auto host_value = StorageView({1}, value).to(dtype).to_float32();
    const float rounded_value = host_value.at<float>(0);
    const auto q = StorageView(shape, 0.f).to(dtype).to(Device::CUDA),
      k = StorageView({1, 2, 513, 65}, 0.f).to(dtype).to(Device::CUDA),
      v = StorageView(k.shape(), value).to(dtype).to(Device::CUDA);
    StorageView lengths({1, 2, 33}, int32_t(513));
    for (dim_t i = 0; i < lengths.size(); ++i) if (i % 3 == 0) lengths.at<int32_t>(i) = 0;
    const auto dl = lengths.to(Device::CUDA);
    for (const bool masked : {false, true}) {
      StorageView output(dtype, Device::CUDA);
      ASSERT_TRUE(ops::FusedAttention(true)(q, k, v, masked ? &dl : nullptr, .125f, false, output));
      const auto host = output.to_float32().to(Device::CPU);
      for (dim_t i = 0; i < host.size(); ++i) {
        EXPECT_TRUE(std::isfinite(host.at<float>(i)));
        EXPECT_EQ(host.at<float>(i), masked && lengths.at<int32_t>(i / 65) == 0 ? 0.f : rounded_value);
      }
    }
  }
}

TEST_F(CUDATiledAttentionTest, UsesTheCallingThreadsNonDefaultStream) {
  // Claim the first/default stream in this thread, then exercise the worker's
  // distinct backend stream. Inputs, attention and readback must stay ordered.
  ctranslate2::cuda::get_cuda_stream();
  const int device = get_device_index(Device::CUDA);
  auto work = std::async(std::launch::async, [device] {
    const ScopedDeviceSetter setter(Device::CUDA, device);
    EXPECT_NE(ctranslate2::cuda::get_cuda_stream(), nullptr);
    for (const dim_t queries : {33, 65}) {
      const Shape shape{1, 2, queries, 65};
      StorageView q(shape, float16_t(.1f), Device::CUDA),
        k(shape, float16_t(.2f), Device::CUDA), v(shape, float16_t(.5f), Device::CUDA),
        output(DataType::FLOAT16, Device::CUDA);
      StorageView lengths({1, 2, queries}, int32_t(queries));
      for (dim_t i = 0; i < lengths.size(); ++i) if (i % 3 == 0) lengths.at<int32_t>(i) = 0;
      const auto dl = lengths.to(Device::CUDA);
      EXPECT_TRUE(ops::FusedAttention(true)(q, k, v, &dl, .125f, false, output));
      const auto host = output.to_float32().to(Device::CPU);
      for (dim_t i = 0; i < host.size(); ++i)
        EXPECT_NEAR(host.at<float>(i), lengths.at<int32_t>(i / 65) == 0 ? 0.f : .5f, .001f);
    }
  });
  work.get();
}

TEST_F(CUDAAttentionFallbackTest, RejectsUnsupportedMetadataTypesAndOverlapWithoutChangingOutput) {
  const Shape shape{1, 2, 33, 64};
  StorageView q(shape, float16_t(.1f), Device::CUDA), k(shape, float16_t(.2f), Device::CUDA),
    v(shape, float16_t(.3f), Device::CUDA), output({1}, float16_t(17.f), Device::CUDA);
  const ops::FusedAttention tiled(true);
  EXPECT_FALSE(ops::FusedAttention()(q, k, v, nullptr, .125f, false, output));
  EXPECT_FALSE(tiled(q, k, v, nullptr, .125f, true, output));
  for (float scale : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()})
    EXPECT_FALSE(tiled(q, k, v, nullptr, scale, false, output));
  const auto f32 = q.to_float32();
  EXPECT_FALSE(tiled(f32, f32, f32, nullptr, .125f, false, output));
  EXPECT_FALSE(tiled(q, k.to_float32(), v, nullptr, .125f, false, output));
  StorageView cpu_lengths({1, 2, 33}, int32_t(33)),
    short_lengths({1, 2, 32}, int32_t(33), Device::CUDA),
    flat_lengths({66}, int32_t(33), Device::CUDA),
    wrong_lengths({1, 2, 33}, float16_t(33), Device::CUDA);
  for (const auto* lengths : {&cpu_lengths, &short_lengths, &flat_lengths, &wrong_lengths})
    EXPECT_FALSE(tiled(q, k, v, lengths, .125f, false, output));
  for (const Shape& unsupported : std::vector<Shape>{{1, 2, 0, 64}, {1, 2, 33, 129},
                                                    {1, 2, 33}, {1, 1, 33, 64}}) {
    StorageView bad(unsupported, DataType::FLOAT16, Device::CUDA);
    EXPECT_FALSE(tiled(bad, k, v, nullptr, .125f, false, output));
  }
  const StorageView no_keys({1, 2, 0, 64}, DataType::FLOAT16, Device::CUDA);
  EXPECT_FALSE(tiled(q, no_keys, no_keys, nullptr, .125f, false, output));
  const StorageView large({1, 1, 65536, 1}, float16_t(.1f), Device::CUDA);
  EXPECT_FALSE(tiled(large, large, large, nullptr, .125f, false, output));
  expect_storage_eq(output.to_float32(), StorageView({1}, 17.f), 0);
  StorageView null_output(shape, static_cast<float16_t*>(nullptr), Device::CUDA);
  EXPECT_FALSE(tiled(q, k, v, nullptr, .125f, false, null_output));
  EXPECT_FALSE(tiled(q, k, v, nullptr, .125f, false, k));
  EXPECT_FALSE(tiled(q, k, v, nullptr, .125f, false, v));
  StorageView owner({q.size() + 1}, float16_t(0), Device::CUDA);
  StorageView input(shape, owner.data<float16_t>(), Device::CUDA),
    partial(shape, owner.data<float16_t>() + 1, Device::CUDA);
  EXPECT_FALSE(tiled(input, k, v, nullptr, .125f, false, partial));
  StorageView byte_misaligned(shape,
    reinterpret_cast<float16_t*>(static_cast<char*>(owner.buffer()) + 1), Device::CUDA);
  EXPECT_FALSE(tiled(byte_misaligned, k, v, nullptr, .125f, false, output));
  // An output view overlapping an INT32 lengths buffer is also rejected.
  StorageView length_owner({q.size()}, int32_t(33), Device::CUDA);
  StorageView lengths({1, 2, 33}, length_owner.data<int32_t>(), Device::CUDA);
  StorageView mask_alias(shape, reinterpret_cast<float16_t*>(length_owner.buffer()), Device::CUDA);
  EXPECT_FALSE(tiled(q, k, v, &lengths, .125f, false, mask_alias));
}

TEST_F(CUDAAttentionFallbackTest, BuildOptionAndUnsupportedImageRetainGenericAttention) {
  for (const auto dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
    for (const dim_t depth : {64, 65, 128})
      for (const dim_t queries : {33, 65}) {
        SCOPED_TRACE(::testing::Message() << dtype_name(dtype) << ' ' << depth);
        if ((dtype == DataType::FLOAT16 && !mayiuse_float16(Device::CUDA))
            || (dtype == DataType::BFLOAT16 && !mayiuse_bfloat16(Device::CUDA)))
          continue;
        StorageView q = StorageView({2, 2, queries, depth}, .1f).to(dtype).to(Device::CUDA),
          k = StorageView({2, 2, 37, depth}, .2f).to(dtype).to(Device::CUDA),
          v = StorageView({2, 2, 37, depth}, .5f).to(dtype).to(Device::CUDA);
        StorageView lengths({2, 2, queries}, int32_t(37));
        const std::vector<int32_t> limits{0, -1, std::numeric_limits<int32_t>::min(), 1,
          17, 37, 41, std::numeric_limits<int32_t>::max()};
        for (dim_t i = 0; i < lengths.size(); ++i) lengths.at<int32_t>(i) = limits[i % limits.size()];
        const auto dl = lengths.to(Device::CUDA);
        StorageView fused(dtype, Device::CUDA), generic(dtype, Device::CUDA), output(dtype, Device::CUDA);
        const bool selected = ops::FusedAttention(true)(q, k, v, &dl, .125f, false, fused);
#ifndef CT2_WITH_FLASH_ATTN
        EXPECT_FALSE(selected);
#endif
        if (dtype == DataType::FLOAT32 || ctranslate2::cuda::get_device_properties().major < 8
            || std::getenv("CT2_TEST_CUDA_UNSUPPORTED_ATTENTION_IMAGE")) {
          EXPECT_FALSE(selected);
        }
        for (float scale : {.125f, 0.f, -.125f}) {
          layers::dot_product_attention(q, k, v, &dl, nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
                                        generic, nullptr, true, scale);
          layers::dot_product_attention(q, k, v, &dl, nullptr, nullptr, nullptr, nullptr, 0, 0, 0,
                                        output, nullptr, true, scale, false, false, 1,
                                        nullptr, nullptr, false, 0, 0, 0, 0, true);
          expect_storage_eq(output.to_float32(), generic.to_float32(), dtype == DataType::FLOAT32 ? 1e-6f : .01f);
          const auto host = output.to_float32().to(Device::CPU);
          for (dim_t row = 0; row < lengths.size(); ++row)
            for (dim_t d = 0; d < depth; ++d)
              EXPECT_NEAR(host.at<float>(row * depth + d), lengths.at<int32_t>(row) <= 0 ? 0.f : .5f, .01f);
        }
      }
}
#endif
