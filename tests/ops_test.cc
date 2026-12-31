#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <set>
#include "test_utils.h"
#include "ctranslate2/layers/attention.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/omnivoice_unmask.h"
#include "ctranslate2/ops/audio_embedding.h"
#include "ctranslate2/primitives.h"
#include "ctranslate2/random.h"
#ifdef CT2_WITH_CUDA
#  include "ops/swiglu_gpu.h"
#  include "ops/qk_rms_rotary_gpu.h"
#endif
#ifdef CT2_WITH_MPS
#  include <atomic>
#  include <chrono>
#  include <future>
#  include <thread>
#  include "ctranslate2/allocator.h"
#  include "ctranslate2/devices.h"
#  include "mps/kernels.h"
#  include "mps/utils.h"
#endif

#if defined(CT2_WITH_MPS) || defined(CT2_WITH_CUDA)
TEST(GPUPrimitiveTest, HalfWeightGemmRetainsFloatActivationsAndResults) {
  SKIP_IF_NO_DEVICE(gpu_device);
  for (dim_t rows : {1, 7, 8, 9, 33})
    for (dim_t depth : {13, 640, 2048})
      for (bool bias : {false, true})
        for (bool residual : {false, true}) {
          SCOPED_TRACE(::testing::Message() << rows << ' ' << depth << ' '
                                            << bias << ' ' << residual);
          constexpr dim_t columns = 65;
          StorageView input({rows, depth}), weight({columns, depth}, DataType::FLOAT16),
            b({columns}, DataType::FLOAT16), r({rows, columns}), expected({rows, columns});
          for (dim_t i = 0; i < input.size(); ++i)
            input.data<float>()[i] = .21739f * std::sin(float(i) * .17f);
          for (dim_t i = 0; i < weight.size(); ++i)
            weight.data<float16_t>()[i] = float16_t(.031f * std::cos(float(i) * .13f));
          for (dim_t i = 0; i < columns; ++i)
            b.data<float16_t>()[i] = float16_t(float(i) * .003f);
          for (dim_t i = 0; i < r.size(); ++i)
            r.data<float>()[i] = std::sin(float(i) * .23f);
          for (dim_t m = 0; m < rows; ++m)
            for (dim_t n = 0; n < columns; ++n) {
              double sum = 0;
              for (dim_t k = 0; k < depth; ++k)
                sum += double(input.data<float>()[m*depth+k])
                  * float(weight.data<float16_t>()[n*depth+k]);
              if (bias) sum += float(b.data<float16_t>()[n]);
              if (residual) sum += r.data<float>()[m*columns+n];
              expected.data<float>()[m*columns+n] = sum;
            }
          auto x = input.to(gpu_device), w = weight.to(gpu_device),
            gb = b.to(gpu_device), gr = r.to(gpu_device);
          StorageView output({rows, columns}, std::numeric_limits<float>::quiet_NaN(),
                              gpu_device);
          ops::Gemm(1, 0, false, true)(x, w, output, nullptr,
                                       bias ? &gb : nullptr,
                                       residual ? &gr : nullptr);
          expect_storage_eq(output, expected, 1e-5f);
        }
  StorageView input({1, 1}, 1.0001f, gpu_device),
    weight({1, 1}, std::vector<float16_t>{float16_t(1)}, gpu_device),
    output({1, 1}, DataType::FLOAT32, gpu_device);
  ops::Gemm(1, 0, false, true)(input, weight, output);
  expect_storage_eq(output, StorageView({1, 1}, 1.0001f), 1e-7f);
}

TEST(GPUPrimitiveTest, HalfWeightGemmFloatBiasResidualActivationAndInPlace) {
  SKIP_IF_NO_DEVICE(gpu_device);
  const StorageView input({1, 3}, std::vector<float>{1.0001f, -2.f, 3.f});
  const StorageView weight = StorageView({2, 3}, std::vector<float>{1, 0, 1, 0, 1, 0}).to_float16();
  const StorageView bias({2}, std::vector<float>{.25f, -.5f});
  const StorageView residual({1, 2}, std::vector<float>{.125f, -.25f});
  const ops::ActivationType relu = ops::ActivationType::ReLU;
  const ops::Gemm gemm(1, 0, false, true, false, false, &relu);
  StorageView expected;
  gemm(input, weight.to_float32(), expected, nullptr, &bias, &residual);
  auto output = input.to(gpu_device);
  auto w = weight.to(gpu_device), b = bias.to(gpu_device), r = residual.to(gpu_device);
  gemm(output, w, output, nullptr, &b, &r);
  expect_storage_eq(output, expected, 1e-6f);
}
#endif

TEST(OpTest, TopKEmptyAxis) {
  const StorageView x({1, 0}, DataType::FLOAT32);
  StorageView values;
  StorageView indices(DataType::INT32);
  for (const dim_t k : {0, 1})
    EXPECT_THROW(ops::TopK{k}(x, values, indices), std::invalid_argument);
}

TEST(OpTest, TopKGreaterThanAxisSize) {
  const StorageView x({1, 2}, std::vector<float>{1, 2});
  StorageView values;
  StorageView indices(DataType::INT32);
  EXPECT_THROW(ops::TopK(3)(x, values, indices), std::invalid_argument);
}

TEST(OpTest, MedianFilterInvalidWidth) {
  for (const dim_t width : {-1, 0, 2, 4})
    EXPECT_THROW(ops::MedianFilter{width}, std::invalid_argument);
}

TEST(OpTest, GatherIndexOutOfRange) {
  for (const int32_t index : {-1, 2, 100000000}) {
    StorageView data({2, 2}, std::vector<float>{1, 2, 3, 4});
    const StorageView indices({1}, std::vector<int32_t>{index});
    StorageView output;
    EXPECT_THROW(ops::Gather()(data, indices, output), std::invalid_argument);
    EXPECT_THROW(ops::Gather()(data, indices), std::invalid_argument);  // In place.
  }
}

TEST(OpTest, Transpose1D) {
  StorageView x({4}, std::vector<float>{1, 2, 3, 4});
  StorageView y;
  ops::Transpose()(x, y);
  expect_storage_eq(y, x);
}

TEST(OpTest, NormParameterSizeMismatch) {
  const StorageView x({2, 4}, std::vector<float>(8, 1));
  const StorageView full({4}, std::vector<float>(4, 1));
  const StorageView small({2}, std::vector<float>(2, 1));
  StorageView y;
  EXPECT_THROW(ops::LayerNorm()(small, full, x, y), std::invalid_argument);
  EXPECT_THROW(ops::LayerNorm()(full, small, x, y), std::invalid_argument);
  EXPECT_THROW(ops::RMSNorm()(small, x, y), std::invalid_argument);
}

TEST(OpTest, DequantizeShortScale) {
  const StorageView c({2, 4}, std::vector<int32_t>(8, 1));
  const StorageView rows({2}, std::vector<float>(2, 1));
  const StorageView depth({4}, std::vector<float>(4, 1));
  StorageView y;
  EXPECT_THROW(ops::Dequantize()(c, rows, rows, false, true, y), std::invalid_argument);
  EXPECT_THROW(ops::Dequantize()(c, rows, rows, true, false, y), std::invalid_argument);
  ops::Dequantize()(c, rows, depth, false, true, y);
  ops::Dequantize()(c, depth, rows, true, false, y);
  expect_storage_eq(y, StorageView({2, 4}, std::vector<float>(8, 1)));
}

TEST(OpTest, DequantizeShortBias) {
  const StorageView c({2, 4}, std::vector<int32_t>(8, 1));
  const StorageView rows({2}, 1.f);
  const StorageView depth({4}, 1.f);
  const StorageView short_bias({1}, 2.f);
  StorageView y;
  EXPECT_THROW(ops::Dequantize()(c, rows, depth, false, true, y, &short_bias),
               std::invalid_argument);
  const StorageView scalar(1.f);
  EXPECT_THROW(ops::Dequantize()(c, scalar, scalar, false, true, y, &short_bias),
               std::invalid_argument);

  for (const dim_t size : {4, 8}) {
    const StorageView bias({size}, 2.f);
    ops::Dequantize()(c, rows, depth, false, true, y, &bias);
    expect_storage_eq(y, StorageView({2, 4}, 3.f));
  }
  ops::Dequantize()(c, rows, depth, false, true, y);
  expect_storage_eq(y, StorageView({2, 4}, 1.f));
  const StorageView full_bias({4}, 2.f);
  ops::Dequantize()(c, scalar, scalar, false, true, y, &full_bias);
  expect_storage_eq(y, StorageView({2, 4}, 3.f));
}

TEST(OpTest, Conv1DShortScale) {
  const StorageView input({4, 2, 4}, std::vector<float>(32, 1));  // Batch of 4: runs in parallel.
  const StorageView weight({4, 2, 1}, std::vector<int8_t>(8, 1));
  const StorageView scale({2}, std::vector<float>(2, 1));
  StorageView output;
  // Must be catchable: the scales are used inside a parallel loop.
  EXPECT_ANY_THROW(ops::Conv1D(1, 0)(input, weight, output, &scale));
}

TEST(OpTest, Squeeze) {
  StorageView x({2, 1, 3}, DataType::FLOAT32);
  StorageView y;
  ops::Squeeze({1})(x, y);
  assert_vector_eq(y.shape(), {2, 3});
  EXPECT_EQ(y.data<float>(), x.data<float>());
  y.release();
  EXPECT_THROW(ops::Squeeze({0})(x, y), std::invalid_argument);
}

TEST(OpTest, Unsqueeze) {
  StorageView x({2, 3}, DataType::FLOAT32);
  StorageView y;
  ops::Unsqueeze({1})(x, y);
  assert_vector_eq(y.shape(), {2, 1, 3});
  EXPECT_EQ(y.data<float>(), x.data<float>());
  StorageView z;
  ops::Unsqueeze({0})(y, z);
  assert_vector_eq(z.shape(), {1, 2, 1, 3});
  EXPECT_EQ(z.data<float>(), y.data<float>());
}

TEST(OpTest, SplitNoCopyInvalidArgument) {
  ASSERT_RAISES(ops::Split(1, /*no_copy=*/true), std::invalid_argument);
}

TEST(OpDeviceTest, SplitInvalidSize) {
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
  StorageView a, b;
  ASSERT_RAISES(ops::Split(0, {3, 2})(x, a, b), std::invalid_argument);
}

TEST(OpDeviceTest, SplitInvalidNumSplits) {
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
  StorageView a, b, c;
  ASSERT_RAISES(ops::Split(0, {3, 1})(x, a, b, c), std::invalid_argument);
}

TEST(OpDeviceTest, SplitInvalidNumOutputs) {
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
  StorageView a, b, c;
  ASSERT_RAISES(ops::Split(0)(x, a, b, c), std::invalid_argument);
}

TEST(OpTest, RotaryOfWrongSize) {
  const StorageView input({1, 1, 2, 4}, 1.f);
  StorageView output;
  for (const dim_t ndims : {0, 2, 4}) {
    const StorageView table({2, ndims == 0 ? 4 : ndims}, 1.f);
    EXPECT_NO_THROW(ops::Rotary(ndims, false)(input, table, table, output));
  }
  for (const dim_t ndims : {3, 6, 100, -2}) {
    const StorageView table({2, 100}, 1.f);
    EXPECT_THROW(ops::Rotary(ndims, false)(input, table, table, output), std::invalid_argument);
  }
}

TEST(OpTest, TransposeOfWrongRank) {
  const StorageView input({2, 3}, 1.f);
  StorageView output;
  EXPECT_THROW(ops::Transpose({2, 0, 1})(input, output), std::invalid_argument);
}

TEST(OpDeviceTest, GatherInPlaceStrictlyIncreasing) {
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
  void* data_ptr = data.buffer();
  StorageView ids({2}, std::vector<int32_t>{1, 2});
  StorageView expected({2, 2}, std::vector<float>{2, 2, 3, 3});
  ops::Gather(0)(data, ids);
  expect_storage_eq(data, expected);
  EXPECT_EQ(data.buffer(), data_ptr);
}

TEST(OpDeviceTest, GatherInPlaceIncreasing) {
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
  void* data_ptr = data.buffer();
  StorageView ids({3}, std::vector<int32_t>{0, 0, 1});
  StorageView expected({3, 2}, std::vector<float>{1, 1, 1, 1, 2, 2});
  ops::Gather(0)(data, ids);
  expect_storage_eq(data, expected);
  EXPECT_NE(data.buffer(), data_ptr);
}

TEST(OpDeviceTest, GatherInPlaceDecreasing) {
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
  void* data_ptr = data.buffer();
  StorageView ids({2}, std::vector<int32_t>{1, 0});
  StorageView expected({2, 2}, std::vector<float>{2, 2, 1, 1});
  ops::Gather(0)(data, ids);
  expect_storage_eq(data, expected);
  EXPECT_NE(data.buffer(), data_ptr);
}

TEST(OpDeviceTest, GatherInPlaceLarger) {
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4});
  void* data_ptr = data.buffer();
  StorageView ids({5}, std::vector<int32_t>{0, 1, 2, 3, 3});
  StorageView expected({5, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4, 4, 4});
  ops::Gather(0)(data, ids);
  expect_storage_eq(data, expected);
  EXPECT_NE(data.buffer(), data_ptr);
}

TEST(OpTest, GemmInt16) {
  if (!mayiuse_int16(Device::CPU))
    return;
  StorageView a({64, 64}, static_cast<int16_t>(1));
  StorageView b(a);
  StorageView y({64, 64}, static_cast<int32_t>(2));
  StorageView expected({64, 64}, static_cast<int32_t>(130));
  ops::Gemm op(2.0, 1.0, false, true);
  op(a, b, y);
  expect_storage_eq(y, expected);
};

TEST(OpTest, QuantizeINT16) {
  StorageView scale;
  StorageView input({4}, std::vector<float>{0.1f, -0.5f, 2.0f, 0.0f});
  StorageView expected({4}, std::vector<int16_t>{100, -500, 2000, 0});
  StorageView output(expected.dtype());
  StorageView reverse(input.dtype());
  ops::Quantize()(input, output, scale);
  expect_storage_eq(output, expected);
  ops::Dequantize()(output, scale, reverse);
  expect_storage_eq(reverse, input);
}

class OpDeviceTest : public ::testing::TestWithParam<Device> {
  void SetUp() override {
    SKIP_IF_NO_DEVICE(GetParam());
  }
};

TEST_P(OpDeviceTest, MoeExpertsReuseFloatingExpertAndSharedAggregation) {
  const auto device = GetParam();
  if (device == Device::CUDA)
    GTEST_SKIP() << "MoE experts currently support CPU and MPS";
  StorageView gate({4, 3}, .07f, device), up({4, 3}, .11f, device),
    down({3, 4}, .13f, device), input({5, 3}, .2f, device);
  ops::MoeExperts::Expert expert;
  expert.weights = {&gate, &up, &down};
  ops::MoeExperts operation({expert});
  StorageView ids({5, 1}, int32_t(0), device), probabilities({5, 1}, 1.f, device);
  StorageView shared(DataType::FLOAT32, device), routed(DataType::FLOAT32, device);
  expert(input, shared);
  operation(input, ids, probabilities, routed);
  expect_storage_eq(routed, shared, 1e-6f);
  operation(input, routed);
  expect_storage_eq(routed, shared, 1e-6f);
  StorageView shared_gate({5, 1}, .5f, device);
  ops::MoeAddShared()(shared, shared_gate, routed);
  const float preactivation = 3 * .2f * .07f;
  const float value = 1.5f * 4 * .13f * (3 * .2f * .11f)
    * preactivation / (1 + std::exp(-preactivation));
  expect_storage_eq(routed, StorageView({5, 3}, value), 1e-6f);
}

TEST_P(OpDeviceTest, MoeExpertsRejectInvalidMetadataShapesAndAliasing) {
  const auto device = GetParam();
  if (device == Device::CUDA)
    GTEST_SKIP() << "MoE experts currently support CPU and MPS";
  StorageView gate({4, 3}, .07f, device), up({4, 3}, .11f, device),
    down({3, 4}, .13f, device), input({5, 3}, .2f, device);
  ops::MoeExperts::Expert expert;
  expert.weights = {&gate, &up, &down};
  auto wrong = expert;
  wrong.weights[2] = &up;
  EXPECT_THROW(ops::MoeExperts({wrong}), std::invalid_argument);
  ops::MoeExperts operation({expert});
  StorageView ids({5, 1}, int32_t(0), device), probabilities({5, 1}, 1.f, device),
    output(DataType::FLOAT32, device), bad_input({5, 2}, .2f, device);
  EXPECT_THROW(operation(bad_input, ids, probabilities, output), std::invalid_argument);
  EXPECT_THROW(operation(input, ids, probabilities, input), std::invalid_argument);
  EXPECT_THROW(operation(input, input), std::invalid_argument);
  EXPECT_THROW(operation(bad_input, output), std::invalid_argument);
  EXPECT_THROW(ops::MoeExperts({expert, expert})(input, output), std::invalid_argument);
  StorageView shared_gate({5, 1}, .5f, device);
  EXPECT_THROW(ops::MoeAddShared()(input, shared_gate, input), std::invalid_argument);
  StorageView router({2, 3}, .1f, device), logits(DataType::FLOAT32, device);
  ops::MoeRouter()(input, router, logits);
  expect_storage_eq(logits, StorageView({5, 2}, .06f), 1e-6f);
  EXPECT_THROW(ops::MoeRouter()(bad_input, router, logits), std::invalid_argument);
}

class OpDeviceFPTest : public ::testing::TestWithParam<FloatType> {
  void SetUp() override {
    SKIP_IF_NO_DEVICE(GetParam().device);
  }
};


TEST_P(OpDeviceFPTest, MedianFilter) {
  Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x({2, 8}, std::vector<float>{
      0.2556743323802948, 0.8028775453567505, 0.3514494299888611, 0.3542254865169525,
      0.5881291031837463, 0.1458204835653305, 0.6845740675926208, 0.543143630027771,
      0.9039326310157776, 0.38000917434692383, 0.9094009399414062, 0.4063926637172699,
      0.7943458557128906, 0.289182186126709, 0.9932224750518799, 0.01137143187224865},
      device);
  StorageView expected({2, 8}, std::vector<float>{
      0.3514494299888611, 0.3542254865169525, 0.3542254865169525, 0.3542254865169525,
      0.3542254865169525, 0.543143630027771, 0.5881291031837463, 0.543143630027771,
      0.9039326310157776, 0.4063926637172699, 0.7943458557128906, 0.4063926637172699,
      0.7943458557128906, 0.4063926637172699, 0.7943458557128906, 0.289182186126709},
      device);
  StorageView y(dtype, device);
  ops::MedianFilter(5)(x.to(dtype), y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, MedianFilterShortAxis) {
  // An axis shorter than the filter rank (including a zero-size axis, as
  // produced by Whisper align() when num_frames < 2) must pass the input
  // through instead of crashing on an integer division by zero.
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  {
    StorageView x({2, 0}, std::vector<float>{}, device);
    StorageView y(dtype, device);
    ops::MedianFilter(5)(x.to(dtype), y);
    EXPECT_EQ(y.size(), 0);
  }
  {
    StorageView x({2, 2}, std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f}, device);
    StorageView y(dtype, device);
    ops::MedianFilter(5)(x.to(dtype), y);
    expect_storage_eq(y.to_float32(), x, error);
  }
}

TEST_P(OpDeviceTest, Add) {
  Device device = GetParam();
  StorageView a({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b({4}, std::vector<float>{2, 3, 4, 5}, device);
  StorageView expected({4}, std::vector<float>{3, 5, 7, 9}, device);
  StorageView c(a.device());
  ops::Add()(a, b, c);
  expect_storage_eq(c, expected);
}

TEST_P(OpDeviceTest, AddScalar) {
  Device device = GetParam();
  StorageView a({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b(static_cast<float>(3));
  StorageView expected({4}, std::vector<float>{4, 5, 6, 7}, device);
  StorageView c(a.device());
  ops::Add()(a, b, c);
  expect_storage_eq(c, expected);
}

TEST_P(OpDeviceTest, Mul) {
  Device device = GetParam();
  StorageView a({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b({4}, std::vector<float>{2, 3, 4, 5}, device);
  StorageView expected({4}, std::vector<float>{2, 6, 12, 20}, device);
  StorageView c(a.device());
  ops::Mul()(a, b, c);
  expect_storage_eq(c, expected);
}

TEST_P(OpDeviceTest, MulScalar) {
  Device device = GetParam();
  StorageView a({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b(static_cast<float>(3));
  StorageView expected({4}, std::vector<float>{3, 6, 9, 12}, device);
  StorageView c(a.device());
  ops::Mul()(a, b, c);
  expect_storage_eq(c, expected);
}

TEST_P(OpDeviceTest, Sub) {
  Device device = GetParam();
  StorageView a({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b({4}, std::vector<float>{2, 3, 4, 5}, device);
  StorageView expected({4}, std::vector<float>{-1, -1, -1, -1}, device);
  StorageView c(a.device());
  ops::Sub()(a, b, c);
  expect_storage_eq(c, expected);
}

static void expect_binary_broadcast(const ops::BinaryOp& op,
                                    const StorageView& small, const StorageView& full,
                                    const StorageView& small_first, const StorageView& full_first) {
  StorageView output(full.dtype(), full.device());
  op(small, full, output);
  expect_storage_eq(output, small_first);
  op(full, small, output);
  expect_storage_eq(output, full_first);

  StorageView inplace(full);
  op(small, inplace, inplace);
  expect_storage_eq(inplace, small_first);
  inplace = full;
  op(inplace, small, inplace);
  expect_storage_eq(inplace, full_first);

  inplace = small;
  op(inplace, full, inplace);
  expect_storage_eq(inplace, small_first);
  inplace = small;
  op(full, inplace, inplace);
  expect_storage_eq(inplace, full_first);
}

TEST_P(OpDeviceFPTest, BinaryBroadcast) {
  const auto device = GetParam().device;
  const auto dtype = GetParam().dtype;
  const auto full = StorageView({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device).to(dtype);
  const auto batch = StorageView({1, 3}, std::vector<float>{10, 20, 30}, device).to(dtype);
  const auto depth = StorageView({2, 1}, std::vector<float>{10, 20}, device).to(dtype);
  const auto expected = [&](std::vector<float> values) {
    return StorageView(full.shape(), values, device).to(dtype);
  };

  const auto add_batch = expected({11, 22, 33, 14, 25, 36});
  const auto mul_batch = expected({10, 40, 90, 40, 100, 180});
  const auto sub_batch = expected({9, 18, 27, 6, 15, 24});
  const auto reverse_sub_batch = expected({-9, -18, -27, -6, -15, -24});
  expect_binary_broadcast(ops::Add(), batch, full, add_batch, add_batch);
  expect_binary_broadcast(ops::Mul(), batch, full, mul_batch, mul_batch);
  expect_binary_broadcast(ops::Sub(), batch, full, sub_batch, reverse_sub_batch);

  const auto add_depth = expected({11, 12, 13, 24, 25, 26});
  const auto mul_depth = expected({10, 20, 30, 80, 100, 120});
  const auto sub_depth = expected({9, 8, 7, 16, 15, 14});
  const auto reverse_sub_depth = expected({-9, -8, -7, -16, -15, -14});
  expect_binary_broadcast(ops::Add(), depth, full, add_depth, add_depth);
  expect_binary_broadcast(ops::Mul(), depth, full, mul_depth, mul_depth);
  expect_binary_broadcast(ops::Sub(), depth, full, sub_depth, reverse_sub_depth);
}

static void test_fractional_broadcast(Device device, DataType dtype) {
  const auto full_cpu = StorageView({2, 3}, std::vector<float>{-1.173f, 0.37f, -0.121f,
                                                              2.713f, -0.811f, 0.619f}).to(dtype);
  const auto full = full_cpu.to(device);
  const auto full_values = full_cpu.to_float32().to_vector<float>();

  const auto verify = [&](const Shape& shape, const std::vector<float>& values,
                          const std::vector<size_t>& indices) {
    const auto small_cpu = StorageView(shape, values).to(dtype);
    const auto small = small_cpu.to(device);
    const auto small_values = small_cpu.to_float32().to_vector<float>();
    std::vector<float> sum, product, difference, reverse_difference;
    for (size_t i = 0; i < full_values.size(); ++i) {
      const float a = small_values[indices[i]];
      const float b = full_values[i];
      sum.push_back(a + b);
      product.push_back(a * b);
      difference.push_back(a - b);
      reverse_difference.push_back(b - a);
    }
    const auto expected = [&](const std::vector<float>& result) {
      return StorageView(full.shape(), result).to(dtype).to(device);
    };
    expect_binary_broadcast(ops::Add(), small, full, expected(sum), expected(sum));
    expect_binary_broadcast(ops::Mul(), small, full, expected(product), expected(product));
    expect_binary_broadcast(ops::Sub(), small, full, expected(difference), expected(reverse_difference));
  };

  // Compute the reference from the already rounded input values so FP16 and
  // BF16 results are checked against the actual operands, not FP32 originals.
  verify({3}, {0.183f, -0.347f, 1.419f}, {0, 1, 2, 0, 1, 2});
  verify({2, 1}, {-0.229f, 0.913f}, {0, 0, 0, 1, 1, 1});
  verify({1}, {-0.317f}, {0, 0, 0, 0, 0, 0});
  verify({1, 1}, {-0.317f}, {0, 0, 0, 0, 0, 0});
}

TEST_P(OpDeviceFPTest, BinaryBroadcastFractional) {
  test_fractional_broadcast(GetParam().device, GetParam().dtype);
}

TEST(OpTest, BinaryBroadcastCPUHalf) {
  test_fractional_broadcast(Device::CPU, DataType::FLOAT16);
  test_fractional_broadcast(Device::CPU, DataType::BFLOAT16);
}

TEST_P(OpDeviceTest, BinaryBroadcastLeadingSingleton) {
  const auto device = GetParam();
  const StorageView small({3}, std::vector<float>{2, 3, 4}, device);
  const StorageView full({1, 3}, std::vector<float>{5, 7, 9}, device);
  const StorageView sum(full.shape(), std::vector<float>{7, 10, 13}, device);
  const StorageView product(full.shape(), std::vector<float>{10, 21, 36}, device);
  const StorageView difference(full.shape(), std::vector<float>{-3, -4, -5}, device);
  const StorageView reverse_difference(full.shape(), std::vector<float>{3, 4, 5}, device);
  expect_binary_broadcast(ops::Add(), small, full, sum, sum);
  expect_binary_broadcast(ops::Mul(), small, full, product, product);
  expect_binary_broadcast(ops::Sub(), small, full, difference, reverse_difference);
}

TEST(OpTest, BinaryBroadcastDepthSubVectorTail) {
  const Shape shape{2, 257};
  const std::vector<float> row_values{-4, 7};
  std::vector<float> full_values, differences, reverse_differences;
  for (const float row_value : row_values) {
    for (dim_t col = 0; col < shape.back(); ++col) {
      const float value = col * 0.5f;
      full_values.push_back(value);
      differences.push_back(row_value - value);
      reverse_differences.push_back(value - row_value);
    }
  }
  expect_binary_broadcast(ops::Sub(), StorageView({2, 1}, row_values),
                          StorageView(shape, full_values), StorageView(shape, differences),
                          StorageView(shape, reverse_differences));
}

TEST_P(OpDeviceTest, BinaryBroadcastSingletonVector) {
  const auto device = GetParam();
  const StorageView full({257}, 0.75f, device);
  const StorageView single({1}, -0.5f, device);
  const StorageView sum(full.shape(), 0.25f, device);
  const StorageView product(full.shape(), -0.375f, device);
  const StorageView difference(full.shape(), -1.25f, device);
  const StorageView reverse_difference(full.shape(), 1.25f, device);
  expect_binary_broadcast(ops::Add(), single, full, sum, sum);
  expect_binary_broadcast(ops::Mul(), single, full, product, product);
  expect_binary_broadcast(ops::Sub(), single, full, difference, reverse_difference);
}

TEST_P(OpDeviceTest, BinaryBroadcastStorageViews) {
  const auto device = GetParam();
  StorageView full({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device);
  // The broadcast operand is a view into the output allocation.
  StorageView first_row({3}, full.data<float>(), device);
  ops::Add()(first_row, full, full);
  expect_storage_eq(full, StorageView({2, 3}, std::vector<float>{2, 4, 6, 5, 7, 9}, device));

  StorageView flat({6}, std::vector<float>{1, 1, 1, 1, 1, 1}, device);
  ops::Sub()(full, flat, full);
  expect_storage_eq(full, StorageView({2, 3}, std::vector<float>{1, 3, 5, 4, 6, 8}, device));

  StorageView scalar(2.f);
  ops::Sub()(full, scalar, full);
  expect_storage_eq(full, StorageView({2, 3}, std::vector<float>{-1, 1, 3, 2, 4, 6}, device));

  StorageView backing({7}, std::vector<float>{1, 2, 3, 4, 5, 6, 7}, device);
  StorageView source({2, 3}, backing.data<float>(), device);
  StorageView shifted({2, 3}, backing.data<float>() + 1, device);
  const StorageView bias({3}, std::vector<float>{10, 20, 30}, device);
  ops::Sub()(source, bias, shifted);
  expect_storage_eq(backing, StorageView({7}, std::vector<float>{1, -9, -18, -27, -6, -15, -24}, device));
}

TEST_P(OpDeviceTest, BinaryBroadcastRankThree) {
  const auto device = GetParam();
  const StorageView full({2, 2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, device);
  const StorageView batch({1, 2, 3}, std::vector<float>{10, 20, 30, 40, 50, 60}, device);
  const StorageView depth({2, 2, 1}, std::vector<float>{10, 20, 30, 40}, device);
  const StorageView suffix({3}, std::vector<float>{10, 20, 30}, device);
  StorageView output(DataType::FLOAT32, device);
  ops::Add()(batch, full, output);
  expect_storage_eq(output, StorageView(full.shape(),
                                       std::vector<float>{11, 22, 33, 44, 55, 66, 17, 28, 39, 50, 61, 72}, device));
  ops::Sub()(full, depth, output);
  expect_storage_eq(output, StorageView(full.shape(),
                                       std::vector<float>{-9, -8, -7, -16, -15, -14, -23, -22, -21, -30, -29, -28}, device));
  ops::Mul()(full, suffix, output);
  expect_storage_eq(output, StorageView(full.shape(),
                                       std::vector<float>{10, 40, 90, 40, 100, 180, 70, 160, 270, 100, 220, 360}, device));
}

TEST_P(OpDeviceTest, BinaryBroadcastIntegers) {
  const auto device = GetParam();
  const StorageView full({2, 3}, std::vector<int32_t>{1, 2, 3, 4, 5, 6}, device);
  const StorageView batch({3}, std::vector<int32_t>{10, 20, 30}, device);
  const StorageView depth({2, 1}, std::vector<int32_t>{10, 20}, device);
  StorageView output(DataType::INT32, device);
  ops::Add()(full, batch, output);
  expect_storage_eq(output, StorageView({2, 3}, std::vector<int32_t>{11, 22, 33, 14, 25, 36}, device));
  ops::Mul()(full, depth, output);
  expect_storage_eq(output, StorageView({2, 3}, std::vector<int32_t>{10, 20, 30, 80, 100, 120}, device));
  ops::Sub()(full, batch, output);
  expect_storage_eq(output, StorageView({2, 3}, std::vector<int32_t>{-9, -18, -27, -6, -15, -24}, device));
  ops::Sub()(depth, full, output);
  expect_storage_eq(output, StorageView({2, 3}, std::vector<int32_t>{9, 8, 7, 16, 15, 14}, device));
}

template <typename T>
static void test_narrow_integer_broadcast(Device device) {
  const StorageView full({2, 3}, std::vector<T>{-3, 2, -1, 4, -5, 6}, device);
  const StorageView batch({3}, std::vector<T>{-2, 3, -1}, device);
  const StorageView depth({2, 1}, std::vector<T>{-2, 3}, device);
  const StorageView singleton({1}, std::vector<T>{-2}, device);
  const auto expected = [&](std::vector<T> values) { return StorageView(full.shape(), values, device); };

  expect_binary_broadcast(ops::Add(), batch, full, expected({-5, 5, -2, 2, -2, 5}),
                          expected({-5, 5, -2, 2, -2, 5}));
  expect_binary_broadcast(ops::Mul(), batch, full, expected({6, 6, 1, -8, -15, -6}),
                          expected({6, 6, 1, -8, -15, -6}));
  expect_binary_broadcast(ops::Sub(), batch, full, expected({1, 1, 0, -6, 8, -7}),
                          expected({-1, -1, 0, 6, -8, 7}));
  expect_binary_broadcast(ops::Add(), depth, full, expected({-5, 0, -3, 7, -2, 9}),
                          expected({-5, 0, -3, 7, -2, 9}));
  expect_binary_broadcast(ops::Mul(), depth, full, expected({6, -4, 2, 12, -15, 18}),
                          expected({6, -4, 2, 12, -15, 18}));
  expect_binary_broadcast(ops::Sub(), depth, full, expected({1, -4, -1, -1, 8, -3}),
                          expected({-1, 4, 1, 1, -8, 3}));
  expect_binary_broadcast(ops::Add(), singleton, full, expected({-5, 0, -3, 2, -7, 4}),
                          expected({-5, 0, -3, 2, -7, 4}));
  expect_binary_broadcast(ops::Mul(), singleton, full, expected({6, -4, 2, -8, 10, -12}),
                          expected({6, -4, 2, -8, 10, -12}));
}

template <typename T>
static void test_minimum_integer_subtraction(Device device) {
  const T minimum = std::numeric_limits<T>::min();
  const StorageView single({1, 1}, std::vector<T>{minimum}, device);
  const StorageView full({2, 2}, std::vector<T>{minimum, T(minimum + 1), T(minimum + 2), T(minimum + 3)}, device);
  expect_binary_broadcast(ops::Sub(), single, full,
                          StorageView({2, 2}, std::vector<T>{0, -1, -2, -3}, device),
                          StorageView({2, 2}, std::vector<T>{0, 1, 2, 3}, device));
}

TEST_P(OpDeviceTest, BinaryBroadcastNarrowIntegers) {
  const auto device = GetParam();
  test_narrow_integer_broadcast<int8_t>(device);
  test_narrow_integer_broadcast<int16_t>(device);
  test_minimum_integer_subtraction<int8_t>(device);
  test_minimum_integer_subtraction<int16_t>(device);
  test_minimum_integer_subtraction<int32_t>(device);
}

TEST_P(OpDeviceTest, BinaryBroadcastEmptyAndIncompatible) {
  const auto device = GetParam();
  const StorageView empty_batch({0, 3}, DataType::FLOAT32, device);
  const StorageView batch({1, 3}, 1.f, device);
  const StorageView empty_depth({2, 0}, DataType::FLOAT32, device);
  const StorageView depth({2, 1}, 1.f, device);
  const StorageView empty_rows_small({0, 1}, DataType::FLOAT32, device);
  const StorageView full({2, 3}, 1.f, device);
  const StorageView invalid({2, 2}, 1.f, device);
  const StorageView middle({2, 1, 3}, 1.f, device);
  const StorageView volume({2, 2, 3}, 1.f, device);
  const ops::Add add;
  const ops::Mul mul;
  const ops::Sub sub;
  for (const ops::BinaryOp* op : {static_cast<const ops::BinaryOp*>(&add),
                                  static_cast<const ops::BinaryOp*>(&mul),
                                  static_cast<const ops::BinaryOp*>(&sub)}) {
    StorageView output(DataType::FLOAT32, device);
    (*op)(batch, empty_batch, output);
    EXPECT_EQ(output.shape(), empty_batch.shape());
    (*op)(empty_depth, depth, output);
    EXPECT_EQ(output.shape(), empty_depth.shape());
    (*op)(empty_rows_small, empty_batch, output);
    EXPECT_EQ(output.shape(), empty_batch.shape());
    EXPECT_THROW((*op)(full, invalid, output), std::invalid_argument);
    EXPECT_THROW((*op)(middle, volume, output), std::invalid_argument);
  }
}

TEST_P(OpDeviceTest, TileFirstDim) {
  Device device = GetParam();
  StorageView input({2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView expected_output({4, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView output(device);
  ops::Tile(0, 2)(input, output);
  expect_storage_eq(output, expected_output);
}

TEST_P(OpDeviceTest, TileLastDim) {
  Device device = GetParam();
  StorageView input({2, 2}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView expected_output({2, 4}, std::vector<float>{1, 2, 1, 2, 3, 4, 3, 4}, device);
  StorageView output(device);
  ops::Tile(1, 2)(input, output);
  expect_storage_eq(output, expected_output);
}

TEST_P(OpDeviceTest, TileMiddleDim) {
  Device device = GetParam();
  StorageView input({2, 1, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device);
  StorageView expected_output({2, 3, 3}, std::vector<float>{1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6, 4, 5, 6}, device);
  StorageView output(device);
  ops::Tile(1, 3)(input, output);
  expect_storage_eq(output, expected_output);
}

TEST_P(OpDeviceTest, TileInPlaceIdentity) {
  Device device = GetParam();
  StorageView input({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device);
  void* original_buffer = input.buffer();

  ops::Tile(1, 1)(input);

  EXPECT_EQ(input.buffer(), original_buffer);
  assert_vector_eq(input.shape(), {2, 3});
  expect_storage_eq(
    input,
    StorageView({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device));
}

TEST_P(OpDeviceTest, ConcatEmpty) {
  Device device = GetParam();
  StorageView a({2, 1, 2}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b({2, 0, 2}, DataType::FLOAT32, device);
  StorageView x(device);
  ops::Concat(1)({&a, &b}, x);
  expect_storage_eq(x, a);
}

TEST_P(OpDeviceTest, ConcatSplitBatch) {
  Device device = GetParam();
  StorageView a({2, 2}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView b({1, 2}, std::vector<float>{5, 6}, device);
  StorageView c({3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6}, device);
  StorageView x(device);
  ops::Concat(0)({&a, &b}, x);
  expect_storage_eq(x, c);
  StorageView y(device);
  StorageView z(device);
  std::vector<StorageView*> out{&y, &z};
  ops::Split(0, {2, 1})(c, out);
  expect_storage_eq(y, a);
  expect_storage_eq(z, b);
}

TEST_P(OpDeviceTest, ConcatSplitTime) {
  Device device = GetParam();
  StorageView a({2, 2, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4}, device);
  StorageView b({2, 1, 2}, std::vector<float>{5, 5, 6, 6}, device);
  StorageView c({2, 3, 2}, std::vector<float>{1, 1, 2, 2, 5, 5, 3, 3, 4, 4, 6, 6}, device);
  StorageView x(device);
  ops::Concat(1)({&a, &b}, x);
  expect_storage_eq(x, c);
  StorageView y(device);
  StorageView z(device);
  std::vector<StorageView*> out{&y, &z};
  ops::Split(1, {2, 1})(c, out);
  expect_storage_eq(y, a);
  expect_storage_eq(z, b);
}

TEST_P(OpDeviceTest, ConcatSplitDepth) {
  Device device = GetParam();
  StorageView a({2, 1}, std::vector<float>{1, 4}, device);
  StorageView b({2, 2}, std::vector<float>{2, 3, 5, 6}, device);
  StorageView c({2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6}, device);
  StorageView x(device);
  ops::Concat(-1)({&a, &b}, x);
  expect_storage_eq(x, c);
  StorageView y(device);
  StorageView z(device);
  std::vector<StorageView*> out{&y, &z};
  ops::Split(-1, {1, 2})(c, out);
  expect_storage_eq(y, a);
  expect_storage_eq(z, b);
}

TEST_P(OpDeviceTest, ConcatSplitDepth3) {
  Device device = GetParam();
  StorageView a({2, 2}, std::vector<float>{1, 2, 6, 7}, device);
  StorageView b({2, 1}, std::vector<float>{3, 8}, device);
  StorageView c({2, 2}, std::vector<float>{4, 5, 9, 10}, device);
  StorageView d({2, 5}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10}, device);
  StorageView x(device);
  ops::Concat(-1)({&a, &b, &c}, x);
  expect_storage_eq(x, d);
  StorageView w(device);
  StorageView y(device);
  StorageView z(device);
  std::vector<StorageView*> out{&w, &y, &z};
  ops::Split(-1, {2, 1, 2})(d, out);
  expect_storage_eq(w, a);
  expect_storage_eq(y, b);
  expect_storage_eq(z, c);
}

TEST_P(OpDeviceTest, SplitFourUnequalBlocks) {
  const Device device = GetParam();
  StorageView input({2, 7}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}, device);
  StorageView a(device), b(device), c(device), d(device);
  std::vector<StorageView*> out{&a, &b, &c, &d};
  ops::Split(-1, {3, 2, 1, 1})(input, out);
  expect_storage_eq(a, StorageView({2, 3}, std::vector<float>{1, 2, 3, 8, 9, 10}));
  expect_storage_eq(b, StorageView({2, 2}, std::vector<float>{4, 5, 11, 12}));
  expect_storage_eq(c, StorageView({2, 1}, std::vector<float>{6, 13}));
  expect_storage_eq(d, StorageView({2, 1}, std::vector<float>{7, 14}));
}

TEST_P(OpDeviceTest, ConcatSplitDepthEqualParts) {
  Device device = GetParam();
  StorageView a({2, 2}, std::vector<float>{1, 2, 5, 6}, device);
  StorageView b({2, 2}, std::vector<float>{3, 4, 7, 8}, device);
  StorageView c({2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView x(device);
  ops::Concat(-1)({&a, &b}, x);
  expect_storage_eq(x, c);
  StorageView y(device);
  StorageView z(device);
  std::vector<StorageView*> out{&y, &z};
  ops::Split(-1)(c, out);
  expect_storage_eq(y, a);
  expect_storage_eq(z, b);
}

TEST_P(OpDeviceTest, SplitNoCopy) {
  Device device = GetParam();
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView y(device);
  StorageView z(device);
  ops::Split(0, {3, 1}, /*no_copy=*/true)(x, y, z);
  assert_vector_eq(y.shape(), Shape{3, 2});
  assert_vector_eq(z.shape(), Shape{1, 2});
  EXPECT_EQ(y.data<float>(), x.data<float>());
  EXPECT_EQ(z.data<float>(), x.data<float>() + 3 * 2);
}

TEST_P(OpDeviceTest, SplitNoCopyEqualParts) {
  Device device = GetParam();
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView y(device);
  StorageView z(device);
  ops::Split(0, /*no_copy=*/true)(x, y, z);
  assert_vector_eq(y.shape(), Shape{2, 2});
  assert_vector_eq(z.shape(), Shape{2, 2});
  EXPECT_EQ(y.data<float>(), x.data<float>());
  EXPECT_EQ(z.data<float>(), x.data<float>() + 4);
}

#ifdef CT2_WITH_CUDA
TEST(GPUPrimitiveTest, SumEightHalfSlices) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  constexpr dim_t width = 257;  // Exercise a partial final block.
  StorageView input({8, width}, DataType::FLOAT16);
  StorageView expected({1, width}, DataType::FLOAT16);
  for (dim_t i = 0; i < width; ++i) {
    // Adding 1 to 4096 in FP16 would lose the unit before cancellation.
    const int values[] = {4096, 1, -4096, 2, 3, 4, 5, int(i)};
    for (dim_t j = 0; j < 8; ++j)
      input.data<float16_t>()[j * width + i] = float16_t(values[j]);
    expected.data<float16_t>()[i] = float16_t(15 + i);
  }
  StorageView output(DataType::FLOAT16, Device::CUDA);
  ops::Sum(0)(input.to(Device::CUDA), output);
  expect_storage_eq(output, expected);
}
#endif

TEST_P(OpDeviceTest, Mean) {
  const Device device = GetParam();
  const StorageView input({2, 3, 2}, std::vector<float>{
      1, 2, 3, 4, 5, 6,
      7, 8, 9, 10, 11, 12
    }, device);
  StorageView output(device);

  {
    ops::Mean(0)(input, output);
    const StorageView expected({3, 2}, std::vector<float>{4, 5, 6, 7, 8, 9}, device);
    expect_storage_eq(output, expected);
  }

  {
    ops::Mean(1)(input, output);
    const StorageView expected({2, 2}, std::vector<float>{3, 4, 9, 10}, device);
    expect_storage_eq(output, expected);
  }

  {
    ops::Mean(-1)(input, output);
    const StorageView expected({2, 3}, std::vector<float>{1.5, 3.5, 5.5, 7.5, 9.5, 11.5}, device);
    expect_storage_eq(output, expected);
  }
}

TEST_P(OpDeviceTest, GatherData1D) {
  Device device = GetParam();
  StorageView data({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView ids({2}, std::vector<int32_t>{1, 3}, device);
  StorageView expected({2}, std::vector<float>{2, 4}, device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherData1DIndex2D) {
  Device device = GetParam();
  StorageView data({4}, std::vector<float>{1, 2, 3, 4}, device);
  StorageView ids({2, 3}, std::vector<int32_t>{1, 3, 1, 1, 2, 0}, device);
  StorageView expected({2, 3}, std::vector<float>{2, 4, 2, 2, 3, 1}, device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherData2D) {
  Device device = GetParam();
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4}, device);
  StorageView ids({2}, std::vector<int32_t>{1, 3}, device);
  StorageView expected({2, 2}, std::vector<float>{2, 2, 4, 4}, device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherData3D) {
  Device device = GetParam();
  StorageView data({2, 3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, device);
  StorageView ids({2}, std::vector<int32_t>{1, 1}, device);
  StorageView expected({2, 3, 2}, std::vector<float>{7, 8, 9, 10, 11, 12, 7, 8, 9, 10, 11, 12}, device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherVectorAlignedRows) {
  Device device = GetParam();
  std::vector<float> values(32);
  std::iota(values.begin(), values.end(), 0.f);
  StorageView data({4, 8}, values, device);
  StorageView ids({3}, std::vector<int32_t>{3, 1, 2}, device);
  StorageView expected(
    {3, 8},
    std::vector<float>{24, 25, 26, 27, 28, 29, 30, 31,
                       8, 9, 10, 11, 12, 13, 14, 15,
                       16, 17, 18, 19, 20, 21, 22, 23},
    device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherData2DIndex2D) {
  Device device = GetParam();
  StorageView data({4, 2}, std::vector<float>{1, 1, 2, 2, 3, 3, 4, 4}, device);
  StorageView ids({2, 3}, std::vector<int32_t>{1, 3, 3, 2, 1, 0}, device);
  StorageView expected({2, 3, 2}, std::vector<float>{2, 2, 4, 4, 4, 4, 3, 3, 2, 2, 1, 1}, device);
  StorageView output(device);
  ops::Gather(0)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherInDepthWith1DInput) {
  Device device = GetParam();
  StorageView data({2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView ids({2}, std::vector<int32_t>{1, 3}, device);
  StorageView expected({2}, std::vector<float>{2, 8}, device);
  StorageView output(device);
  ops::Gather(-1, 1)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherInDepthWith2DInput) {
  Device device = GetParam();
  StorageView data({2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView ids({2, 2}, std::vector<int32_t>{1, 2, 0, 3}, device);
  StorageView expected({2, 2}, std::vector<float>{2, 3, 5, 8}, device);
  StorageView output(device);
  ops::Gather(-1, 1)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, GatherInTime) {
  Device device = GetParam();
  StorageView data({2, 3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, device);
  StorageView ids({2, 2}, std::vector<int32_t>{1, 1, 2, 0}, device);
  StorageView expected({2, 2, 2}, std::vector<float>{3, 4, 3, 4, 11, 12, 7, 8}, device);
  StorageView output(device);
  ops::Gather(1, 1)(data, ids, output);
  expect_storage_eq(output, expected);
}

TEST_P(OpDeviceTest, Transpose2D) {
  Device device = GetParam();
  StorageView x({4, 2}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView expected({2, 4}, std::vector<float>{1, 3, 5, 7, 2, 4, 6, 8}, device);
  StorageView y(device);
  ops::Transpose()(x, y);
  expect_storage_eq(y, expected);
  y.release();
  ops::Transpose({1, 0})(x, y);
  expect_storage_eq(y, expected);
  y.release();
  ops::Transpose({0, 1})(x, y);
  expect_storage_eq(y, x);
}

TEST_P(OpDeviceTest, Transpose2DInt16) {
  Device device = GetParam();
  StorageView x({4, 2}, std::vector<int16_t>{1, 2, 3, 4, 5, 6, 7, 8}, device);
  StorageView expected({2, 4}, std::vector<int16_t>{1, 3, 5, 7, 2, 4, 6, 8}, device);
  StorageView y(x.dtype(), x.device());
  ops::Transpose()(x, y);
  expect_storage_eq(y, expected);
}

TEST_P(OpDeviceTest, Transpose3D) {
  Device device = GetParam();
  StorageView x({3, 2, 3},
                std::vector<float>{1, 2, 3, 1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 9, 1, 2, 3}, device);
  StorageView expected({2, 3, 3},
                       std::vector<float>{1, 4, 7, 2, 5, 8, 3, 6, 9, 1, 1, 1, 2, 2, 2, 3, 3, 3}, device);
  StorageView y(x.dtype(), x.device());
  ops::Transpose({1, 2, 0})(x, y);
  expect_storage_eq(y, expected);
}

TEST_P(OpDeviceTest, Transpose3DReverse) {
  Device device = GetParam();
  StorageView x({3, 2, 3},
                std::vector<float>{1, 2, 3, 1, 2, 3, 4, 5, 6, 1, 2, 3, 7, 8, 9, 1, 2, 3}, device);
  StorageView expected({3, 2, 3},
                       std::vector<float>{1, 4, 7, 1, 1, 1, 2, 5, 8, 2, 2, 2, 3, 6, 9, 3, 3, 3}, device);
  StorageView y(x.dtype(), x.device());
  ops::Transpose()(x, y);
  expect_storage_eq(y, expected);
}

TEST_P(OpDeviceTest, Transpose4DSwapMiddleDimensions) {
  Device device = GetParam();
  const Shape input_shape{2, 3, 4, 8};
  std::vector<float> input_values(2 * 3 * 4 * 8);
  std::iota(input_values.begin(), input_values.end(), 0.f);
  std::vector<float> expected_values(input_values.size());
  for (dim_t i0 = 0; i0 < input_shape[0]; ++i0) {
    for (dim_t i1 = 0; i1 < input_shape[1]; ++i1) {
      for (dim_t i2 = 0; i2 < input_shape[2]; ++i2) {
        for (dim_t i3 = 0; i3 < input_shape[3]; ++i3) {
          const dim_t input_index = ((i0 * input_shape[1] + i1) * input_shape[2] + i2)
                                    * input_shape[3] + i3;
          const dim_t output_index = ((i0 * input_shape[2] + i2) * input_shape[1] + i1)
                                     * input_shape[3] + i3;
          expected_values[output_index] = input_values[input_index];
        }
      }
    }
  }
  StorageView input(input_shape, input_values, device);
  StorageView expected({2, 4, 3, 8}, expected_values, device);
  StorageView output(device);
  ops::Transpose({0, 2, 1, 3})(input, output);
  expect_storage_eq(output, expected);
}

static const StorageView gemm_a({4, 5}, std::vector<float>{
    1.229355, 0.613804, 0.400132, -1.239135, -1.782431,
    0.952620, -0.849226, 1.196964, -0.167603, 0.188656,
    0.701979, 0.952979, 0.849013, 1.627527, 0.742893,
    0.052268, 1.588265, -0.497923, 0.071221, -0.320372});

static const StorageView gemm_b({5, 2}, std::vector<float>{
    -2.159117, -0.547031, 0.287564, -1.467412, 0.007335,
    1.249786, -0.143760, -0.952920, 0.821347, 1.406196});

static const StorageView gemm_y({4, 2}, std::vector<float>{
    0.399763, 0.328475, 0.448811, 0.777195,
    -0.327203, 0.279757, -0.434141, -0.743254});

#ifdef CT2_WITH_CUDA
TEST(CUDAOpTest, HalfWeightGemmLargeBatch) {
  SKIP_IF_NO_DEVICE(gpu_device);
  constexpr dim_t rows = 65535 * 8 + 1;
  StorageView input({rows, 1}, 70000.f, Device::CUDA);
  StorageView weight({1, 1}, std::vector<float16_t>{float16_t(2)}, Device::CUDA);
  StorageView output(DataType::FLOAT32, Device::CUDA);
  ops::Gemm(1, 0, false, true)(input, weight, output);
  expect_storage_eq(output, StorageView({rows, 1}, 140000.f));
}
#endif

TEST_P(OpDeviceFPTest, Gemm) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView expected({4, 2}, std::vector<float>{
      -3.360972, -2.070295, -1.664387, 3.423195,
      -1.186388, -0.947825, -0.367293, -4.243156}, device);
  const ops::Transpose transpose_op;

  // a @ b + y
  {
    ops::Gemm op(1.0, 1.0, false, false);
    StorageView a = gemm_a.to(device).to(dtype);
    StorageView b = gemm_b.to(device).to(dtype);
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // a^T @ b + y
  {
    ops::Gemm op(1.0, 1.0, true, false);
    StorageView a(dtype, device);
    transpose_op(gemm_a.to(device).to(dtype), a);
    StorageView b = gemm_b.to(device).to(dtype);
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // a @ b^T + y
  {
    ops::Gemm op(1.0, 1.0, false, true);
    StorageView a = gemm_a.to(device).to(dtype);
    StorageView b(dtype, device);
    transpose_op(gemm_b.to(device).to(dtype), b);
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // a^T @ b^T + y
  {
    ops::Gemm op(1.0, 1.0, true, true);
    StorageView a(dtype, device);
    transpose_op(gemm_a.to(device).to(dtype), a);
    StorageView b(dtype, device);
    transpose_op(gemm_b.to(device).to(dtype), b);
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y);
    expect_storage_eq(y.to_float32(), expected, error);
  }
};

TEST_P(OpDeviceFPTest, GemmBias) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView bias({2}, std::vector<float>{0.5f, -0.1f}, device);
  bias = bias.to(dtype);
  StorageView expected({4, 2}, std::vector<float>{
      -2.860972, -2.170295, -1.164387, 3.323195,
      -0.686388, -1.047825, 0.132707, -4.343156});
  ops::Gemm op(1.0, 1.0, false, false);
  const StorageView a = gemm_a.to(device).to(dtype);
  const StorageView b = gemm_b.to(device).to(dtype);
  StorageView y = gemm_y.to(device).to(dtype);
  // a @ b + bias + y
  op(a, b, y, nullptr, &bias);
  expect_storage_eq(y.to_float32(), expected, error);
};

TEST_P(OpDeviceFPTest, GemmResidual) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView residual({4, 2}, std::vector<float>{
    0.274953, -0.023021, 0.669752, 1.203405,
    1.116680, -1.247854, 0.920804, 0.063622}, device);
  residual = residual.to(dtype);
  ops::Gemm op(1.0, 1.0, false, false);
  const StorageView a = gemm_a.to(device).to(dtype);
  const StorageView b = gemm_b.to(device).to(dtype);

  // a @ b + bias + y + residual
  {
    StorageView bias({2}, std::vector<float>{-0.2f, 0.6f}, device);
    bias = bias.to(dtype);
    StorageView expected({4, 2}, std::vector<float>{
        -3.286019, -1.493316, -1.194635, 5.226600,
        -0.269708, -1.595679, 0.353511, -3.579534});
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y, nullptr, &bias, &residual);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // a @ b + y + residual
  {
    StorageView expected({4, 2}, std::vector<float>{
        -3.086019, -2.093316, -0.994635, 4.626600,
        -0.069708, -2.195679, 0.553511, -4.179534});
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y, nullptr, nullptr, &residual);
    expect_storage_eq(y.to_float32(), expected, error);
  }
};

TEST_P(OpDeviceFPTest, GemmGELU) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView bias({2}, std::vector<float>{-0.3f, 0.2f}, device);
  bias = bias.to(dtype);
  StorageView residual({4, 2}, std::vector<float>{
    2.484578, 1.774646, 1.115868, -0.369928,
    1.179388, -0.002726, -2.600337, 0.369746}, device);
  residual = residual.to(dtype);
  const ops::ActivationType activation_type = ops::ActivationType::GELU;
  ops::Gemm op(1.0, 0.0, false, false, false, false, &activation_type);
  const StorageView a = gemm_a.to(device).to(dtype);
  const StorageView b = gemm_b.to(device).to(dtype);

  // GELU(a @ b + bias + residual)
  {
    StorageView expected({4, 2}, std::vector<float>{
        -0.090621, -0.142394, -0.126177, 2.459627,
        0.010264, -0.156022, -0.006523, -0.004964});
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y, nullptr, &bias, &residual);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // GELU(a @ b + bias)
  {
    StorageView expected({4, 2}, std::vector<float>{
        -0.000099, -0.030667, -0.019080, 2.839700,
        -0.142800, -0.156268, -0.095085, -0.001596});
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y, nullptr, &bias);
    expect_storage_eq(y.to_float32(), expected, error);
  }

  // GELU(a @ b)
  {
    StorageView expected({4, 2}, std::vector<float>{
        -0.000319, -0.019730, -0.036541, 2.635224,
        -0.167644, -0.134791, 0.035205, -0.000814});
    StorageView y = gemm_y.to(device).to(dtype);
    op(a, b, y);
    expect_storage_eq(y.to_float32(), expected, error);
  }
};

TEST_P(OpDeviceTest, GemmInt8) {
  Device device = GetParam();
  if (!mayiuse_int8(device))
    return;
  StorageView a({3, 8}, std::vector<int8_t>{
      -31, 14, -39, 36, 17, 4, -10, 15,
      -58, 8, 0, -26, -18, -42, -3, -21,
      -27, -63, -51, -4, -37, -63,  2, -4}, device);
  StorageView b({8, 4}, std::vector<int8_t>{
      42, -59, -28, 50,
      56, -17, 14, -57,
      -15, 37, 37, 63,
      -29, 41, -41, 9,
      -47, 38, -20, 27,
      54, 16, -11, -31,
      32, -17, -10, -58,
      45, -17, 58, -44}, device);
  StorageView c(DataType::INT32, device);
  StorageView expected({3, 4}, std::vector<int32_t>{
      -1205, 2249, -1269, -4226,
      -3697, 1272, 2436, -1676,
      -5560, -1767, -668, 6}, device);
  ops::Gemm op(1.0, 0.0, false, false);
  op(a, b, c);
  expect_storage_eq(c, expected);
};

TEST_P(OpDeviceFPTest, TopK) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const int k = 3;
  StorageView input({2, 6}, std::vector<float>{0.1, -0.5, 2.0, 0.0, 0.2, 0.6, 1.0, 1.1, 0.2, 0.3, -0.2, 0.0}, device);
  StorageView expected_values({2, 3}, std::vector<float>{2.0, 0.6, 0.2, 1.1, 1.0, 0.3}, device);
  StorageView expected_indices({2, 3}, std::vector<int32_t>{2, 5, 4, 1, 0, 3}, device);
  StorageView values(dtype, device);
  StorageView indices(expected_indices.dtype(), device);
  ops::TopK op(k);
  op(input.to(dtype), values, indices);
  expect_storage_eq(values.to_float32(), expected_values, error);
  expect_storage_eq(indices, expected_indices);
}

TEST_P(OpDeviceFPTest, TopKWithExhaustedCandidates) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const dim_t rows = 4;
  const dim_t depth = 1025;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const float lowest = dtype == DataType::FLOAT16 ? -65504.f
    : dtype == DataType::BFLOAT16 ? -std::ldexp(255.f, 120)
    : std::numeric_limits<float>::lowest();

  // Cover each specialized launcher and the generic k=3 branch. Exhaustion
  // must also be safe for non-first rows and candidates outside block lane 0.
  for (const int k : {1, 2, 3, 4, 6, 8, 10, 16, 32, 64}) {
    for (const float masked : {neg_inf, lowest}) {
      SCOPED_TRACE(::testing::Message() << "k=" << k << ", masked=" << masked);
      std::vector<float> data(rows * depth, masked);
      data[depth + 17] = 4.f;
      data[2 * depth + 137] = 4.f;
      data[2 * depth + 513] = 2.f;
      for (int i = 0; i < k; ++i)
        data[3 * depth + 100 + 3 * i] = float(k - i);

      const StorageView expected_input({rows, depth}, data);
      StorageView input = expected_input.to(dtype).to(device);
      StorageView values(dtype, device);
      StorageView indices(DataType::INT32, device);

      const ops::TopK topk(k);
      // Reuse the input: stage 1 temporarily mutates it and must restore it.
      for (int repeat = 0; repeat < 2; ++repeat) {
        topk(input, values, indices);
        const StorageView result_values = values.to_float32().to(Device::CPU);
        const StorageView result_indices = indices.to(Device::CPU);
        assert_vector_eq(result_values.shape(), {rows, dim_t(k)});
        assert_vector_eq(result_indices.shape(), {rows, dim_t(k)});
        expect_storage_eq(input.to_float32().to(Device::CPU), expected_input);

        for (dim_t row = 0; row < rows; ++row) {
          SCOPED_TRACE(::testing::Message() << "row=" << row << ", repeat=" << repeat);
          const int valid = row == 0 ? 0 : row == 1 ? 1 : row == 2 ? 2 : k;
          for (int i = 0; i < k; ++i) {
            const dim_t offset = row * k + i;
            const int32_t index = result_indices.at<int32_t>(offset);
            EXPECT_GE(index, 0);
            EXPECT_LT(index, depth);
            if (i < valid) {
              const int32_t expected_index = row == 1 ? 17
                : row == 2 ? (i == 0 ? 137 : 513) : 100 + 3 * i;
              EXPECT_EQ(index, expected_index);
              EXPECT_FLOAT_EQ(result_values.at<float>(offset),
                              data[row * depth + expected_index]);
            } else {
              // Preserve the existing CUDA sentinel value behavior without
              // prescribing a tied/sentinel index as a public TopK contract.
              EXPECT_FLOAT_EQ(result_values.at<float>(offset),
                              device == Device::CUDA ? lowest : masked);
            }
          }
        }
      }
    }
  }
}

TEST_P(OpDeviceTest, TopKVariableDepth) {
  Device device = GetParam();
  const int k = 3;
  ops::TopK op(k);
  StorageView input({2, 6}, std::vector<float>{0.1, -0.5, 2.0, 0.0, 0.2, 0.6, 1.0, 1.1, 0.2, 0.3, -0.2, 0.0}, device);
  StorageView expected_values({2, 3}, std::vector<float>{2.0, 0.6, 0.2, 1.1, 1.0, 0.3}, device);
  StorageView expected_indices({2, 3}, std::vector<int32_t>{2, 5, 4, 1, 0, 3}, device);
  StorageView values(expected_values.dtype(), device);
  StorageView indices(expected_indices.dtype(), device);
  op(input, values, indices);
  expect_storage_eq(values, expected_values);
  expect_storage_eq(indices, expected_indices);
  StorageView input2({2, 4}, std::vector<float>{0.1, 2.0, 0.2, 0.6, 1.0, 1.1, 0.2, 0.3}, device);
  StorageView expected_values2({2, 3}, std::vector<float>{2.0, 0.6, 0.2, 1.1, 1.0, 0.3}, device);
  StorageView expected_indices2({2, 3}, std::vector<int32_t>{1, 3, 2, 1, 0, 3}, device);
  op(input2, values, indices);
  expect_storage_eq(values, expected_values2);
  expect_storage_eq(indices, expected_indices2);
}

TEST_P(OpDeviceTest, TopKChangeK) {
  const Device device = GetParam();
  const StorageView input({2, 6},
                          std::vector<float>{
                            0.1, -0.5, 2.0, 0.0, 0.2, 0.6,
                            1.0, 1.1, 0.2, 0.3, -0.2, 0.0
                          },
                          device);

  const StorageView expected_values_k2({2, 2}, std::vector<float>{2.0, 0.6, 1.1, 1.0}, device);
  const StorageView expected_indices_k2({2, 2}, std::vector<int32_t>{2, 5, 1, 0}, device);
  StorageView values_k2(expected_values_k2.dtype(), device);
  StorageView indices_k2(expected_indices_k2.dtype(), device);
  ops::TopK(2)(input, values_k2, indices_k2);
  expect_storage_eq(values_k2, expected_values_k2);
  expect_storage_eq(indices_k2, expected_indices_k2);

  const StorageView expected_values_k3({2, 3}, std::vector<float>{2.0, 0.6, 0.2, 1.1, 1.0, 0.3}, device);
  const StorageView expected_indices_k3({2, 3}, std::vector<int32_t>{2, 5, 4, 1, 0, 3}, device);
  StorageView values_k3(expected_values_k3.dtype(), device);
  StorageView indices_k3(expected_indices_k3.dtype(), device);
  ops::TopK(3)(input, values_k3, indices_k3);
  expect_storage_eq(values_k3, expected_values_k3);
  expect_storage_eq(indices_k3, expected_indices_k3);
}

TEST_P(OpDeviceFPTest, TopPMask) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  constexpr float inf = std::numeric_limits<float>::infinity();

  StorageView x = StorageView({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0}, device).to(dtype);
  StorageView expected = StorageView({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -inf, 0.0,
      4.6, 3.3, -inf, -inf, 1.0}, device);
  StorageView y(dtype, device);

  ops::TopPMask(0.97)(x, y);

  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, TimestampRules) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  constexpr float inf = std::numeric_limits<float>::infinity();

  // Text tokens 0-4, timestamp tokens 5-7. Each rule: 3 [begin, end) ranges, then the check.
  StorageView logits = StorageView({5, 8}, std::vector<float>{
      0, 1, 2, 3, 4, 5, 6, 7,
      0, 0, 0, 0, 1, 0.5, 0.5, 0.5,
      0, 0, 0, 0, 1.2, 1, 1, 1,
      0, 0, 0, 0, 1.2, 1, 1, 1,
      0, 1, 2, 3, 4, 5, 6, 7}, device).to(dtype);
  const StorageView rules({5, 7}, std::vector<int32_t>{
      1, 3, 0, 0, 0, 0, 0,   // masked range, no check
      0, 0, 0, 0, 0, 0, 1,   // timestamps (0.5 + log 3) beat text (1): text masked
      6, 8, 0, 0, 0, 0, 1,   // masked first, the timestamps left (1) lose to text (1.2)
      0, 0, 0, 0, 0, 0, 1,   // unmasked, the timestamps (1 + log 3) win
      -5, 2, 6, 1000, 2000, 3000, 0},  // ranges past the vocabulary: clamped to it
    device);
  const StorageView expected({5, 8}, std::vector<float>{
      0, -inf, -inf, 3, 4, 5, 6, 7,
      -inf, -inf, -inf, -inf, -inf, 0.5, 0.5, 0.5,
      0, 0, 0, 0, 1.2, 1, -inf, -inf,
      -inf, -inf, -inf, -inf, -inf, 1, 1, 1,
      -inf, -inf, 2, 3, 4, 5, -inf, -inf}, device);

  ops::TimestampRules(5, 7, -inf)(logits, rules);

  expect_storage_eq(logits.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, TimestampRulesLargeAndExtreme) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  constexpr float inf = std::numeric_limits<float>::infinity();
  constexpr dim_t rows = 11;
  for (const dim_t depth : {17, 257, 51865}) {
    const dim_t timestamp_end = depth - 3;  // Leave two unrelated trailing tokens.
    const dim_t timestamp_begin = std::max<dim_t>(5, timestamp_end - 1500);
    std::vector<float> data(rows * depth, 0.f);
    std::vector<int32_t> ranges(rows * ops::TimestampRules::rule_size, 0);
    for (dim_t row = 0; row < rows; ++row) {
      float* x = data.data() + row * depth;
      int32_t* rule = ranges.data() + row * ops::TimestampRules::rule_size;
      rule[6] = row != 0 && row != 10;
      for (dim_t i = 0; i < depth; ++i)
        x[i] = i < timestamp_begin ? 0.f : -0.5f;
      if (row == 1)
        std::fill(x + timestamp_begin, x + timestamp_end + 1, -1000.f);
      if (row == 3 || row == 8) {
        rule[0] = timestamp_begin + (row == 8 ? 1 : 0);
        rule[1] = timestamp_end + 1;
        x[timestamp_begin] = 0.f;  // Row 8 is an exact strict-comparison tie.
      }
      if (row == 4) {
        x[4] = 30.f;
        rule[0] = 4;
        rule[1] = 5;
      }
      if (row == 5)
        std::fill(x, x + depth, -inf);
      if (row == 6 || row == 7)
        for (dim_t i = 0; i < depth; ++i)
          x[i] += row == 6 ? 1000.f : -1000.f;
      // Values beyond timestamp_end must not contribute to either reduction.
      x[depth - 2] = x[depth - 1] = 30000.f;
      if (row == 0 || row == 9 || row == 10) {
        rule[0] = 0;
        rule[1] = 2;
        rule[2] = 1;
        rule[3] = 3;  // Overlapping ranges.
        rule[4] = depth;
        rule[5] = depth - 1;  // Reversed range is empty.
      }
    }
    const StorageView rounded = StorageView({rows, depth}, data).to(dtype).to_float32();
    const StorageView host_rules({rows, ops::TimestampRules::rule_size}, ranges);
    for (float mask : {-inf, std::numeric_limits<float>::lowest(), -10000.f}) {
      SCOPED_TRACE(::testing::Message() << depth << " mask=" << mask);
      const float rounded_mask = StorageView(mask).to(dtype).to_float32().as_scalar<float>();
      StorageView expected(rounded);
      ops::TimestampRules(timestamp_begin, timestamp_end, rounded_mask)(expected, host_rules);
      for (int repeat = 0; repeat < 3; ++repeat) {
        StorageView actual = rounded.to(dtype).to(device);
        ops::TimestampRules(timestamp_begin, timestamp_end, mask)(actual, host_rules.to(device));
        expect_storage_eq(actual.to_float32(), expected);
      }
    }
  }
}

TEST_P(OpDeviceFPTest, SoftMax) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x = StorageView({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0}, device).to(dtype);
  StorageView expected({2, 5}, std::vector<float>{
      0.032035, 0.785904, 0.129909, 0.013025, 0.039128,
      0.760941, 0.207381, 0.009342, 0.001544, 0.020792}, device);
  StorageView y(dtype, device);
  ops::SoftMax()(x, y);
  expect_storage_eq(y.to_float32(), expected, error);
  ops::SoftMax()(x);
  expect_storage_eq(x.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, LogSoftMax) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x = StorageView({2, 10}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0, 0.2, -3.0, -1.2, 1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0, -4.6, -3.3, -0.2, 1.6, -1.0}, device).to(dtype);
  StorageView expected({2, 10}, std::vector<float>{
      -3.638294, -0.438294, -2.238294, -4.538294, -3.438294, -3.238294, -6.438294, -4.638294, -2.338294, -3.438294,
      -0.319434, -1.619434, -4.719434, -6.519434, -3.919434, -9.519434, -8.219434, -5.119434, -3.319434, -5.919434}, device);
  StorageView y(dtype, device);
  ops::LogSoftMax()(x, y);
  expect_storage_eq(y.to_float32(), expected, error);
  ops::LogSoftMax()(x);
  expect_storage_eq(x.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, MaskedSoftMax) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0}, device);
  StorageView lengths({2}, std::vector<int32_t>{3, 4}, device);
  StorageView expected({2, 5}, std::vector<float>{
      0.033797, 0.829145, 0.137056,        0, 0,
      0.777098, 0.211783, 0.009540, 0.001577, 0}, device);
  StorageView y(dtype, device);
  ops::SoftMax()(x.to(dtype), lengths, y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, MaskedSoftMaxTriangular) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x({2, 2, 3, 3}, std::vector<float>{
      0.08784354, 0.67030656, 0.8866086,
      0.08053982, 0.9826797, 0.7965635,
      0.48865926, 0.8635745, 0.21703207,
      0.0742166, 0.0623771, 0.7590432,
      0.43742728, 0.12613738, 0.53697634,
      0.05396891, 0.04152167, 0.66332567,
      0.6386628, 0.23325896, 0.6977577,
      0.06948507, 0.10246396, 0.6232395,
      0.7822603, 0.3168552, 0.11804962,
      0.1133163, 0.29983068, 0.43074536,
      0.7321733, 0.48709297, 0.35727918,
      0.8421174, 0.9135181, 0.77135813
    }, device);
  StorageView lengths({2}, std::vector<int32_t>{3, 2}, device);
  StorageView mask = layers::MultiHeadAttention::prepare_length_mask(lengths, 2, 3, true);
  StorageView expected({2, 2, 3, 3}, std::vector<float>{
      1, 0, 0,
      0.28861094, 0.71138906, 0,
      0.310848, 0.45224282, 0.23690917,
      1, 0, 0,
      0.57720006, 0.42279992, 0,
      0.26130962, 0.25807717, 0.48061317,
      1, 0, 0,
      0.49175602, 0.508244, 0,
      0.61429566, 0.3857044, 0,
      1, 0, 0,
      0.56096524, 0.43903476, 0,
      0.48215744, 0.5178426, 0
    }, device);
  StorageView y(dtype, device);
  ops::SoftMax()(x.to(dtype), mask, y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, LayerNorm) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView gamma({5}, std::vector<float>{0.2, 2.1, 1.1, -0.6, 0.7}, device);
  StorageView beta({5}, std::vector<float>{-6.6, -5.7, 0.01, 2.0, 0}, device);
  StorageView x({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0}, device);
  StorageView expected({2, 5}, std::vector<float>{
      -6.710264, -2.107929, 0.492053, 2.712477, -0.286970,
      -6.319339, -3.988876, -0.637330, 2.841982, -0.158437}, device);
  StorageView y(dtype, device);
  ops::LayerNorm()(beta.to(dtype), gamma.to(dtype), x.to(dtype), y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, LayerNormAxis) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x({2, 3, 2}, std::vector<float>{
      0.08830845355987549, 0.7807812690734863,
      0.34740084409713745, 0.8272842764854431,
      0.3155772089958191, 0.21066278219223022,
      0.02693861722946167, 0.6299145221710205,
      0.05086874961853027, 0.6894713640213013,
      0.7736693620681763, 0.4071813225746155}, device);
  StorageView expected({2, 3, 2}, std::vector<float>{
      -1.4052178859710693, 0.6225495338439941,
      0.8405286073684692, 0.7884179353713989,
      0.5646895170211792, -1.410967469215393,
      -0.7413559556007385, 0.4476976990699768,
      -0.6722954511642456, 0.9379060864448547,
      1.4136513471603394, -1.3856042623519897}, device);
  StorageView y(dtype, device);
  ops::LayerNorm(1, 0)(x.to(dtype), y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, RMSNorm) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView gamma({5}, std::vector<float>{0.2, 2.1, 1.1, -0.6, 0.7}, device);
  StorageView x({2, 5}, std::vector<float>{
      -0.2, 3.0, 1.2, -1.1, 0.0,
      4.6, 3.3, 0.2, -1.6, 1.0}, device);
  StorageView expected({2, 5}, std::vector<float>{
      -0.026160, 4.120200, 0.863280, 0.431640, 0.000000,
      0.344543, 2.595305, 0.082391, 0.359523, 0.262152}, device);
  StorageView y(dtype, device);
  ops::RMSNorm()(gamma.to(dtype), x.to(dtype), y);
  expect_storage_eq(y.to_float32(), expected, error);
}

#ifdef CT2_WITH_CUDA
TEST_P(OpDeviceFPTest, CUDAQKRMSRotaryRoundingAndTails) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  if (device != Device::CUDA || dtype == DataType::FLOAT32)
    GTEST_SKIP();
  for (const Shape& shape : {Shape{2, 16, 33, 128}, Shape{1, 3, 513, 128}}) {
    const dim_t time = shape[2];
    Shape kshape{shape[0], shape[1] == 16 ? 8 : 1, time, 128};
    std::vector<float> qvalues(shape[0] * shape[1] * time * 128);
    std::vector<float> kvalues(kshape[0] * kshape[1] * time * 128);
    std::vector<float> scale(128), sin_values(time * 128), cos_values(time * 128);
    for (size_t i = 0; i < qvalues.size(); ++i)
      qvalues[i] = float(int((i * 31) % 139) - 69) / 8.f;
    for (size_t i = 0; i < kvalues.size(); ++i)
      kvalues[i] = float(int((i * 17) % 137) - 68) / 16.f;
    for (size_t i = 0; i < scale.size(); ++i)
      scale[i] = .2f + float(i % 17) / 8.f;
    for (size_t i = 0; i < sin_values.size(); ++i) {
      sin_values[i] = std::sin(float(i) * .071f);
      cos_values[i] = std::cos(float(i) * .071f);
    }
    auto q = StorageView(shape, qvalues).to(dtype).to(device);
    auto k = StorageView(kshape, kvalues).to(dtype).to(device);
    const auto gamma = StorageView({128}, scale).to(dtype).to(device);
    const auto sin = StorageView({time, 128}, sin_values).to(dtype).to(device);
    const auto cos = StorageView({time, 128}, cos_values).to(dtype).to(device);
    StorageView nq(dtype, device), nk(dtype, device), rq(dtype, device), rk(dtype, device);
    ops::RMSNorm(1e-6f, false, true)(gamma, q, nq);
    ops::RMSNorm(.1f, false, true)(gamma, k, nk);
    ops::Rotary(128, false, true)(nq, sin, cos, rq, true);
    ops::Rotary(128, false, true)(nk, sin, cos, rk, true);
    ops::qk_rms_rotary_gpu(q, k, gamma, gamma, sin, cos, 1e-6f, .1f);
    expect_storage_eq(q.to_float32(), rq.to_float32(), 0);
    expect_storage_eq(k.to_float32(), rk.to_float32(), 0);
    const dim_t qheads = shape[1], kheads = kshape[1], repeats = qheads / kheads;
    const dim_t channels = (qheads + 2 * kheads) * 128;
    std::vector<float> packed_values(shape[0] * time * channels);
    std::vector<float> expected_values(shape[0] * qheads * time * 128);
    auto expected_k = rk.to_float32().to(Device::CPU);
    std::vector<float> repeated_keys(expected_values.size());
    for (dim_t batch = 0; batch < shape[0]; ++batch)
      for (dim_t t = 0; t < time; ++t) {
        float* token = packed_values.data() + (batch * time + t) * channels;
        for (dim_t h = 0; h < qheads; ++h)
          for (dim_t d = 0; d < 128; ++d)
            token[h * 128 + d] = qvalues[((batch * qheads + h) * time + t) * 128 + d];
        for (dim_t h = 0; h < kheads; ++h)
          for (dim_t d = 0; d < 128; ++d) {
            const dim_t i = ((batch * kheads + h) * time + t) * 128 + d;
            token[(qheads + h) * 128 + d] = kvalues[i];
            const float value = float(int(i % 37) - 18) / 8.f;
            token[(qheads + kheads + h) * 128 + d] = value;
            for (dim_t r = 0; r < repeats; ++r) {
              const dim_t j = ((batch * qheads + h * repeats + r) * time + t) * 128 + d;
              expected_values[j] = value;
              repeated_keys[j] = expected_k.at<float>(i);
            }
          }
      }
    const auto packed = StorageView({shape[0], time, channels}, packed_values).to(dtype).to(device);
    StorageView pq(dtype, device), pk(dtype, device), pv(dtype, device);
    ops::qkv_rms_rotary_gpu(packed, qheads, kheads, gamma, gamma, sin, cos,
                            1e-6f, .1f, pq, pk, pv);
    expect_storage_eq(pq.to_float32(), rq.to_float32(), 0);
    expect_storage_eq(pk.to_float32(), StorageView(shape, repeated_keys), 0);
    expect_storage_eq(pv.to_float32(), StorageView(shape, expected_values), 0);
    // Removing rows before the projections must give the same result as the
    // ordinary Padder expansion, including repeated filler rows at the tail.
    std::vector<int32_t> lengths(shape[0], int32_t(time));
    lengths.back() -= 7;
    Padder padder(StorageView({shape[0]}, lengths), time, 1, device);
    StorageView compact(packed);
    padder.remove_padding(compact);
    StorageView expanded(compact);
    padder.add_padding(expanded);
    StorageView eq(dtype, device), ek(dtype, device), ev(dtype, device);
    ops::qkv_rms_rotary_gpu(expanded, qheads, kheads, gamma, gamma, sin, cos,
                            1e-6f, .1f, eq, ek, ev);
    ops::qkv_rms_rotary_gpu(compact, qheads, kheads, gamma, gamma, sin, cos,
                            1e-6f, .1f, pq, pk, pv, &padder.padding_indices(), shape[0], time);
    expect_storage_eq(pq.to_float32(), eq.to_float32(), 0);
    expect_storage_eq(pk.to_float32(), ek.to_float32(), 0);
    expect_storage_eq(pv.to_float32(), ev.to_float32(), 0);
    EXPECT_THROW(ops::qkv_rms_rotary_gpu(packed, qheads, kheads, gamma, gamma, sin, cos,
                                        1e-6f, .1f, pq, pq, pv), std::invalid_argument);
    EXPECT_THROW(ops::qkv_rms_rotary_gpu(packed, qheads, 0, gamma, gamma, sin, cos,
                                        1e-6f, .1f, pq, pk, pv), std::invalid_argument);
    EXPECT_THROW(ops::qk_rms_rotary_gpu(q, q, gamma, gamma, sin, cos, 1e-6f, .1f),
                 std::invalid_argument);
    EXPECT_THROW(ops::qk_rms_rotary_gpu(q, k, gamma, gamma, sin, cos, -1.f, .1f),
                 std::invalid_argument);
  }
}

TEST_P(OpDeviceFPTest, CUDASwiGLURoundingAndTails) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  if (device != Device::CUDA)
    GTEST_SKIP();
  for (const Shape& shape : {Shape{0, 14}, Shape{1, 2}, Shape{5, 14},
                           Shape{17, 62}, Shape{31, 6144}, Shape{65537, 2}}) {
    SCOPED_TRACE(::testing::Message() << "shape=" << shape[0] << ',' << shape[1]);
    std::vector<float> values(shape[0] * shape[1]);
    for (size_t i = 0; i < values.size(); ++i)
      values[i] = float(int((i * 31) % 139) - 69) / 8.f;
    auto input = StorageView(shape, values).to(device).to(dtype);
    StorageView output(dtype, device);
    ops::swiglu_gpu(input, output);
    EXPECT_EQ(output.shape(), (Shape{shape[0], shape[1] / 2}));
    if (!input.empty()) {
      StorageView gate(dtype, device), up(dtype, device), activated(dtype, device), expected(dtype, device);
      ops::Split(-1, std::vector<dim_t>{shape[1] / 2, shape[1] / 2})(input, gate, up);
      ops::Swish()(gate, activated);
      ops::Mul()(activated, up, expected);
      expect_storage_eq(output.to_float32(), expected.to_float32(), 0);
      StorageView alias(dtype, device);
      alias.shallow_copy(input);
      EXPECT_THROW(ops::swiglu_gpu(input, alias), std::invalid_argument);
    }
  }
  const auto odd = StorageView({2, 7}, std::vector<float>(14, 1.f)).to(device).to(dtype);
  StorageView output(dtype, device);
  EXPECT_THROW(ops::swiglu_gpu(odd, output), std::invalid_argument);
}
#endif

TEST_P(OpDeviceFPTest, RMSNormRoundBeforeScale) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  // Match Qwen3's cast of the normalized value before the learned scale.
  // Odd widths also exercise the reduction tail.
  // Dyadic inputs keep the reference square-sum exact across reduction orders.
  const std::vector<float> pattern{-0.25, 3.0, 1.25, -1.125, 0.0, 4.5, 3.25, 0.25, -1.5, 1.0};
  const std::vector<float> scales{0.2, 2.1, 1.1, -0.6, 0.7};
  // The larger shape qualifies for CUDA's warp kernel, which must not bypass
  // the requested rounding before multiplying the learned scale.
  for (const Shape& shape : {Shape{2, 5}, Shape{513, 127}, Shape{513, 128},
                           Shape{513, 129}, Shape{513, 255}, Shape{513, 256},
                           Shape{1, 1024}, Shape{146, 1024}, Shape{513, 1024}}) {
    const dim_t rows = shape[0], depth = shape[1];
    SCOPED_TRACE(::testing::Message() << "rows=" << rows << " depth=" << depth);
    std::vector<float> data(rows * depth), scale(depth);
    for (size_t i = 0; i < data.size(); ++i)
      data[i] = pattern[i % pattern.size()];
    for (size_t i = 0; i < scale.size(); ++i)
      scale[i] = scales[i % scales.size()];
    const auto x = StorageView(shape, data).to(dtype);
    const auto gamma = StorageView({depth}, scale).to(dtype);
    const auto x32 = x.to_float32();
    const auto gamma32 = gamma.to_float32();
    StorageView normalized(x.shape(), DataType::FLOAT32);
    for (dim_t row = 0; row < rows; ++row) {
      float sum = 0;
      for (dim_t col = 0; col < depth; ++col) {
        const float value = x32.at<float>(row * depth + col);
        sum += value * value;
      }
      const float inv = 1.f / std::sqrt(sum / depth + 1e-6f);
      for (dim_t col = 0; col < depth; ++col)
        normalized.at<float>(row * depth + col) = x32.at<float>(row * depth + col) * inv;
    }
    const auto rounded = normalized.to(dtype).to_float32();
    for (const bool residual : {false, true}) {
      StorageView expected(x.shape(), DataType::FLOAT32);
      for (dim_t i = 0; i < x.size(); ++i)
        expected.at<float>(i) = rounded.at<float>(i)
          * (gamma32.at<float>(i % depth) + (residual ? 1.f : 0.f));
      StorageView output(dtype, device);
      ops::RMSNorm(1e-6f, residual, /*round_before_scale=*/true)(
        gamma.to(device), x.to(device), output);
      expect_storage_eq(output.to_float32(), expected.to(dtype).to_float32(), 1e-6);
      auto in_place = x.to(device);
      ops::RMSNorm(1e-6f, residual, /*round_before_scale=*/true)(
        gamma.to(device), in_place, in_place);
      expect_storage_eq(in_place.to_float32(), expected.to(dtype).to_float32(), 1e-6);
    }
  }
}

TEST_P(OpDeviceFPTest, RotaryRoundProducts) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const dim_t width = 10;
  const dim_t rotated_width = 6;
  std::vector<float> values(2 * 3 * width);
  std::vector<float> sin_values(3 * rotated_width), cos_values(sin_values.size());
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = std::sin(float(i + 1) * 1.37f) * 3.1f;
  for (size_t i = 0; i < sin_values.size(); ++i) {
    sin_values[i] = std::sin(float(i) * 0.71f);
    cos_values[i] = std::cos(float(i) * 0.71f);
  }
  const auto input = StorageView({1, 2, 3, width}, values).to(dtype);
  const auto sin = StorageView({3, rotated_width}, sin_values).to(dtype);
  const auto cos = StorageView({3, rotated_width}, cos_values).to(dtype);
  const auto x32 = input.to_float32(), s32 = sin.to_float32(), c32 = cos.to_float32();
  for (const bool interleave : {false, true}) {
    StorageView a(input.shape(), DataType::FLOAT32), b(input.shape(), DataType::FLOAT32);
    for (dim_t i = 0; i < input.size(); ++i) {
      const dim_t col = i % width;
      const dim_t time = (i / width) % 3;
      if (col >= rotated_width) {
        a.at<float>(i) = x32.at<float>(i);
        b.at<float>(i) = 0;
        continue;
      }
      const bool negative = interleave ? col % 2 == 0 : col < rotated_width / 2;
      const dim_t distance = interleave ? 1 : rotated_width / 2;
      const dim_t partner = i + (negative ? distance : -distance);
      a.at<float>(i) = x32.at<float>(i) * c32.at<float>(time * rotated_width + col);
      b.at<float>(i) = (negative ? -x32.at<float>(partner) : x32.at<float>(partner))
        * s32.at<float>(time * rotated_width + col);
    }
    const auto ar = a.to(dtype).to_float32(), br = b.to(dtype).to_float32();
    StorageView expected(input.shape(), DataType::FLOAT32);
    for (dim_t i = 0; i < input.size(); ++i)
      expected.at<float>(i) = ar.at<float>(i) + br.at<float>(i);
    StorageView output(dtype, device);
    ops::Rotary(rotated_width, interleave, /*round_products=*/true)(
      input.to(device), sin.to(device), cos.to(device), output);
    expect_storage_eq(output.to_float32(), expected.to(dtype).to_float32(), 1e-6);
  }
}

TEST_P(OpDeviceFPTest, RMSNormWidthsAndInPlace) {
  const auto device = GetParam().device;
  const auto dtype = GetParam().dtype;
  for (const dim_t depth : {1, 7, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257, 1024, 4096}) {
    for (const dim_t rows : {1, 3, 5, 33, 511, 512, 513}) {
      for (const bool residual : {false, true}) {
        for (const float epsilon : {1e-6f, 0.1f}) {
          SCOPED_TRACE(::testing::Message() << "depth=" << depth << " rows=" << rows
                       << " residual=" << residual << " epsilon=" << epsilon);
          std::vector<float> data(rows * depth), scale(depth);
          for (dim_t i = 0; i < rows * depth; ++i)
            data[i] = float((i * 17) % 53 - 26) / 16;
          for (dim_t i = 0; i < depth; ++i)
            scale[i] = float(i % 11 - 5) / 8;
          // Include a zero row to exercise epsilon and avoid hiding NaNs.
          std::fill_n(data.begin(), depth, 0.f);
          auto x = StorageView({rows, depth}, data).to(dtype).to(device);
          auto gamma = StorageView({depth}, scale).to(dtype).to(device);
          std::vector<float> expected(data.size());
          for (dim_t row = 0; row < rows; ++row) {
            double sum = 0;
            for (dim_t col = 0; col < depth; ++col)
              sum += double(data[row * depth + col]) * data[row * depth + col];
            const double inverse_rms = 1 / std::sqrt(sum / depth + epsilon);
            for (dim_t col = 0; col < depth; ++col)
              expected[row * depth + col] = data[row * depth + col] * inverse_rms
                * (scale[col] + (residual ? 1 : 0));
          }
          const StorageView reference({rows, depth}, expected);
          const ops::RMSNorm op(epsilon, residual);
          StorageView output(dtype, device);
          op(gamma, x, output);
          expect_storage_eq(output.to_float32().to(Device::CPU), reference, GetParam().error);
          op(gamma, x, x);
          expect_storage_eq(x.to_float32().to(Device::CPU), reference, GetParam().error);
        }
      }
    }
  }
}

TEST_P(OpDeviceFPTest, DequantizeGemmOutputBiasReLU) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = std::max(GetParam().error, float(1e-3));
  const StorageView input({2, 3},
                          std::vector<int32_t>{20, -8, 16, -40, 24, 0},
                          device);
  const StorageView a_scale({2}, std::vector<float>{2, 4}, device);
  const StorageView b_scale({3}, std::vector<float>{5, 2, 8}, device);
  const StorageView bias = StorageView({3}, std::vector<float>{0.5f, -1, 2}, device)
                             .to(dtype);
  const StorageView expected({2, 3},
                             std::vector<float>{2.5f, 0, 3, 0, 2, 2});
  StorageView output(dtype, device);
  const ops::ActivationType activation = ops::ActivationType::ReLU;
  const ops::Dequantize dequantize(&activation);
  dequantize(input,
             a_scale,
             b_scale,
             /*transpose_a=*/false,
             /*transpose_b=*/true,
             output,
             &bias);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceTest, QuantizeINT8) {
  Device device = GetParam();
  StorageView a({2, 4}, std::vector<float>{-10, -3, 5, 2, 5, 21, -3, 0}, device);
  StorageView scale(DataType::FLOAT32, device);
  StorageView qa(DataType::INT8, device);
  StorageView expected_scale({2}, std::vector<float>{12.7, 6.047619}, device);

  // With rounding before cast.
  {
    StorageView expected_qa(a.shape(), std::vector<int8_t>{-127, -38, 64, 25, 30, 127, -18, 0});
    ops::Quantize(ops::Quantize::ScaleType::GLOBAL, false, true)(a, qa, scale);
    expect_storage_eq(scale, expected_scale);
    expect_storage_eq(qa, expected_qa);
  }

  // With rounding before cast and shift to uint8.
  // Shift to uint8_t is not defined on CUDA or MPS.
  if (device != Device::CUDA && device != Device::MPS) {
    StorageView expected_qa(a.shape(), std::vector<int8_t>{1, 90, -64, -103, -98, -1, 110, -128});
    ops::Quantize(ops::Quantize::ScaleType::GLOBAL, true, true)(a, qa, scale);
    expect_storage_eq(scale, expected_scale);
    expect_storage_eq(qa, expected_qa);
  }

  // Without rounding before cast (legacy behavior).
  {
    StorageView expected_qa(a.shape(), std::vector<int8_t>{-127, -38, 63, 25, 30, 127, -18, 0});
    ops::Quantize(ops::Quantize::ScaleType::GLOBAL, false, false)(a, qa, scale);
    expect_storage_eq(scale, expected_scale);
    expect_storage_eq(qa, expected_qa);
  }
}

TEST_P(OpDeviceTest, QuantizeINT8ZeroRow) {
  Device device = GetParam();
  StorageView a({2, 4}, std::vector<float>{-10, -3, 5, 2, 0, 0, 0, 0}, device);
  StorageView scale(DataType::FLOAT32, device);
  StorageView qa(DataType::INT8, device);
  StorageView expected_scale({2}, std::vector<float>{12.7, 1}, device);

  // With rounding before cast.
  {
    StorageView expected_qa(a.shape(), std::vector<int8_t>{-127, -38, 64, 25, 0, 0, 0, 0});
    ops::Quantize(ops::Quantize::ScaleType::GLOBAL, false, true)(a, qa, scale);
    expect_storage_eq(scale, expected_scale);
    expect_storage_eq(qa, expected_qa);
  }

  // Without rounding before cast (legacy behavior).
  {
    StorageView expected_qa(a.shape(), std::vector<int8_t>{-127, -38, 63, 25, 0, 0, 0, 0});
    ops::Quantize(ops::Quantize::ScaleType::GLOBAL, false, false)(a, qa, scale);
    expect_storage_eq(scale, expected_scale);
    expect_storage_eq(qa, expected_qa);
  }
}

TEST_P(OpDeviceFPTest, QuantizeDequantizeINT8RoundTrip) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const StorageView input = StorageView(
      {2, 5},
      std::vector<float>{-10, -3, 5, 2, 0.25f, 5, 21, -3, 0, -7},
      device).to(dtype);
  StorageView quantized(DataType::INT8, device);
  StorageView scale(DataType::FLOAT32, device);
  StorageView output(dtype, device);

  ops::Quantize()(input, quantized, scale);
  ops::Dequantize()(quantized, scale, output);

  expect_storage_eq(output.to_float32(), input.to_float32(), 0.1f);
}

TEST_P(OpDeviceFPTest, Multinomial) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  StorageView input({2, 4}, std::vector<float>{0.2, 0.1, 0.6, 0.1, 0.7, 0.2, 0.0, 0.1}, device);
  StorageView output(DataType::INT32, device);
  StorageView counts(input.shape(), int32_t(0));

  constexpr dim_t num_draws = 5000;
  for (dim_t i = 0; i < num_draws; ++i) {
    ops::Multinomial(1)(input.to(dtype), output);
    for (dim_t b = 0; b < output.dim(0); ++b)
      counts.at<int32_t>({b, output.scalar_at<int32_t>({b, 0})}) += 1;
  }

  std::vector<int32_t> counts_vec = counts.to_vector<int32_t>();
  std::vector<float> frequencies(counts_vec.begin(), counts_vec.end());
  for (auto& frequency : frequencies)
    frequency /= num_draws;

  expect_storage_eq(StorageView(input.shape(), frequencies), input, 0.05);
}

TEST_P(OpDeviceTest, MultinomialDeterministicWithSetRandomSeed) {
  const Device device = GetParam();
  const StorageView input({32, 16}, 1.f / 16.f, device);
  StorageView out1(DataType::INT32, device);
  StorageView out1_next(DataType::INT32, device);
  StorageView out2(DataType::INT32, device);
  StorageView out3(DataType::INT32, device);

  set_random_seed(42);
  ops::Multinomial(1)(input, out1);
  ops::Multinomial(1)(input, out1_next);

  set_random_seed(42);
  ops::Multinomial(1)(input, out2);

  set_random_seed(43);
  ops::Multinomial(1)(input, out3);

  const auto v1 = out1.to_vector<int32_t>();
  const auto v1_next = out1_next.to_vector<int32_t>();
  const auto v2 = out2.to_vector<int32_t>();
  const auto v3 = out3.to_vector<int32_t>();

  EXPECT_EQ(v1, v2);
  EXPECT_NE(v1, v1_next);
  EXPECT_NE(v1, v3);
}

TEST_P(OpDeviceTest, GumbelMaxDeterministicWithSetRandomSeed) {
  const Device device = GetParam();
  const StorageView input({16, 16}, 0.f, device);
  StorageView out1(DataType::INT32, device);
  StorageView out1_next(DataType::INT32, device);
  StorageView out2(DataType::INT32, device);
  StorageView out3(DataType::INT32, device);

  set_random_seed(42);
  ops::GumbelMax(4)(input, out1);
  ops::GumbelMax(4)(input, out1_next);

  set_random_seed(42);
  ops::GumbelMax(4)(input, out2);

  set_random_seed(43);
  ops::GumbelMax(4)(input, out3);

  const auto v1 = out1.to_vector<int32_t>();
  const auto v1_next = out1_next.to_vector<int32_t>();
  const auto v2 = out2.to_vector<int32_t>();
  const auto v3 = out3.to_vector<int32_t>();

  EXPECT_EQ(v1, v2);
  EXPECT_NE(v1, v1_next);
  EXPECT_NE(v1, v3);
}

TEST_P(OpDeviceFPTest, ReLU) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2, 5}, std::vector<float>{-1, 1, 2, -2, 2, 4, -3, 0, -1, -3}, device);
  StorageView expected({2, 5}, std::vector<float>{0, 1, 2, 0, 2, 4, 0, 0, 0, 0}, device);
  StorageView output(dtype, device);
  ops::ReLU()(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, GELU) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2}, std::vector<float>{0.2, -1.3}, device);
  StorageView expected({2}, std::vector<float>{0.11585195362567902, -0.1258406937122345}, device);
  StorageView output(dtype, device);
  ops::GELU()(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, GELUTanh) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2}, std::vector<float>{0.2, -1.3}, device);
  StorageView expected({2}, std::vector<float>{0.11585142463445663, -0.1260710209608078}, device);
  StorageView output(dtype, device);
  const ops::GELU gelu_op(ops::GELU::Approximation::Tanh);
  gelu_op(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, GELUTanhLargeFiniteInputs) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const std::vector<float> values{-65504, -100, -20, -10, -5,  -1,   0,
                                  1,      5,    10,  20,  100, 65504};
  std::vector<float> expected;
  for (double x : values)
    expected.push_back(
        0.5 * x *
        (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))));
  const auto reference =
      StorageView({dim_t(values.size())}, expected).to(dtype).to_float32();
  StorageView input =
      StorageView({dim_t(values.size())}, values, device).to(dtype);
  StorageView output(dtype, device);
  const ops::GELU gelu(ops::GELU::Approximation::Tanh);
  gelu(input, output);
  const auto check = [&](const StorageView& actual) {
    const auto result = actual.to_float32().to_vector<float>();
    for (size_t i = 0; i < values.size(); ++i) {
      ASSERT_TRUE(std::isfinite(result[i])) << "input=" << values[i];
      EXPECT_NEAR(result[i], reference.at<float>(i),
                  GetParam().error + 2e-7f * std::abs(values[i]))
          << "input=" << values[i];
    }
  };
  check(output);
  // GPT-2 also reaches tanh-GELU through fused bias and GEMM epilogues.
  const ops::ActivationType activation = ops::ActivationType::GELUTanh;
  const dim_t width = values.size();
  const StorageView bias = StorageView({width}, 0.f, device).to(dtype);
  const ops::BiasAdd bias_add(&activation);
  bias_add(input, bias, output);
  check(output);
  std::vector<float> identity(width * width, 0.f);
  for (dim_t i = 0; i < width; ++i)
    identity[i * width + i] = 1.f;
  const StorageView weight = StorageView({width, width}, identity, device).to(dtype);
  input.reshape({1, width});
  ops::Gemm(1.f, 0.f, false, false, false, false, &activation)(input, weight, output);
  check(output);
  gelu(input, input);
  check(input);
}

TEST_P(OpDeviceFPTest, GELUSigmoid) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2}, std::vector<float>{0.2, -1.3}, device);
  StorageView expected({2}, std::vector<float>{0.11685754358768463, -0.128212109208107}, device);
  StorageView output(dtype, device);
  const ops::GELU gelu_op(ops::GELU::Approximation::Sigmoid);
  gelu_op(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Sigmoid) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2}, std::vector<float>{0.2, -1.3}, device);
  StorageView expected({2}, std::vector<float>{0.54983395, 0.21416503}, device);
  StorageView output(dtype, device);
  ops::Sigmoid()(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Swish) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView input({2}, std::vector<float>{0.2, -1.3}, device);
  StorageView expected({2}, std::vector<float>{0.10996679, -0.27841452}, device);
  StorageView output(dtype, device);
  ops::Swish()(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Tanh) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  StorageView x({1, 5}, std::vector<float>{-2, -1.5, 0, 1.5, 2}, device);
  StorageView y(dtype, device);
  StorageView expected({1, 5},
                       std::vector<float>{-0.96402758, -0.90514825, 0., 0.90514825, 0.96402758},
                       device);
  ops::Tanh()(x.to(dtype), y);
  expect_storage_eq(y.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, TanhLargeFiniteInputs) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const std::vector<float> values{-65504, -100, -20, -10, -5,  -1,   0,
                                  1,      5,    10,  20,  100, 65504};
  std::vector<float> expected;
  for (float x : values)
    expected.push_back(std::tanh(x));
  const auto reference =
      StorageView({dim_t(values.size())}, expected).to(dtype).to_float32();
  StorageView input =
      StorageView({dim_t(values.size())}, values, device).to(dtype);
  StorageView output(dtype, device);
  ops::Tanh()(input, output);
  expect_storage_eq(output.to_float32(), reference, GetParam().error);
  ops::Tanh()(input, input);
  expect_storage_eq(input.to_float32(), reference, GetParam().error);
}

TEST_P(OpDeviceFPTest, Log) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  std::vector<float > input_vec({0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4});
  std::vector<float > expected_vec;
  expected_vec.reserve(input_vec.size());
  std::transform(input_vec.begin(), input_vec.end(), std::back_inserter(expected_vec),
          [](const float& i){return std::log(i);});
  StorageView input({2, 4}, input_vec, device);
  StorageView expected({2, 4}, expected_vec, device);
  StorageView output(dtype, device);
  ops::Log()(input.to(dtype), output);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, LogLimits) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;

  StorageView values({2}, std::vector<float>{0.f, -1.f}, device);
  values = values.to(dtype);
  ops::Log()(values, values);
  values = values.to_float32();

  EXPECT_EQ(values.scalar_at<float>({0}), -std::numeric_limits<float>::infinity());
  EXPECT_TRUE(std::isnan(values.scalar_at<float>({1})));
}

template <typename T, typename Ops, typename Func>
void TestMinMax(Device device, const Ops& ops, const Func& func){
  {
    std::vector<T > input_vec1({0, 1, 1.5, 2, 2.5, 3, 3.5, 4});
    std::vector<T > input_vec2({0, -1, 1.5, -2, 2.5, -3, -3.5, 4});
    std::vector<T > output_vec;
    output_vec.reserve(input_vec1.size());
    std::transform(input_vec1.begin(), input_vec1.end(), input_vec2.begin(),std::back_inserter(output_vec),
            [&func](const T& left, const T& right){return func(left, right);});
    StorageView input1({2, 4}, input_vec1, device);
    StorageView input2({2, 4}, input_vec2, device);
    StorageView expected({2, 4}, output_vec, device);
    StorageView output(device);
    ops(input1, input2, output);
    expect_storage_eq(output, expected);
  }
  {
    std::vector<T > input_vec({0, 1, 1.5, 2, 2.5, 3, 3.5, 4});
    T compare_val = 3;
    std::vector<T > output_vec;
    output_vec.reserve(input_vec.size());
    std::transform(input_vec.begin(), input_vec.end(), std::back_inserter(output_vec),
            [&compare_val, &func](const T& left){return func(left, compare_val);});
    StorageView input({2, 4}, input_vec, device);
    StorageView expected({2, 4}, output_vec, device);
    StorageView output(device);
    ops(input, StorageView(compare_val), output);
    expect_storage_eq(output, expected);
  }
}

TEST_P(OpDeviceTest, Min) {
  Device device = GetParam();
  auto ops = ops::Min();
  TestMinMax<float>(device, ops, [](float left, float right){
    return left > right? right : left;
  });
}

TEST_P(OpDeviceTest, Max) {
  Device device = GetParam();
  auto ops = ops::Max();
  TestMinMax<float>(device, ops, [](float left, float right){
    return left > right? left : right;
  });
}

static const StorageView conv_input({2, 2, 3}, std::vector<float>{
    0.5728129, 0.8784890, 0.2029965, 0.3689166, 0.6570600, 0.9202735,
    0.7081605, 0.3570334, 0.9339380, 0.8162224, 0.0597404, 0.4628246});

static const StorageView conv_weight({4, 2, 2}, std::vector<float>{
    0.4969918, 0.3711241, 0.1489926, -0.3010672,
    -0.2055028, 0.2540314, 0.3566069, -0.1201057,
    -0.0737700, -0.0630847, -0.2370351, -0.0451550,
    0.0186623, 0.3600836, -0.2889268, -0.4857445});

static const StorageView conv_bias({4}, std::vector<float>{
    0.4631361, -0.1047785, 0.1047658, -0.3157263});

TEST_P(OpDeviceFPTest, Conv1D) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 2}, std::vector<float>{
      0.9309945, 0.7959076, 0.0533122, -0.1099610,
      -0.1100256, -0.1701476, -0.4144599, -0.8630960,
      1.0512151, 0.8567453, 0.1242856, 0.0248157,
      -0.1661695, -0.0155492, -0.4387956, -0.2148425});
  StorageView output(dtype, device);
  ops::Conv1D()(conv_input.to(device).to(dtype),
                conv_weight.to(device).to(dtype),
                conv_bias.to(device).to(dtype),
                output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DPointwiseBatchedGroups) {
  const auto device = GetParam().device;
  const auto dtype = GetParam().dtype;
  for (dim_t batch : {1, 2})
    for (dim_t time : {1, 7, 64, 151})
      for (dim_t groups : {1, 2, 6})
        for (bool with_bias : {false, true})
          for (bool with_activation : {false, true}) {
            const dim_t out_channels = groups == 6 ? 6 : 10;
            SCOPED_TRACE(::testing::Message() << "batch=" << batch << " time=" << time
                         << " groups=" << groups << " bias=" << with_bias
                         << " activation=" << with_activation);
            StorageView x({batch, 6, time}), w({out_channels, 6 / groups, 1}),
              bias(Shape{out_channels});
            for (dim_t i = 0; i < x.size(); ++i) x.at<float>(i) = std::sin(float(i) * .13f);
            for (dim_t i = 0; i < w.size(); ++i) w.at<float>(i) = std::cos(float(i) * .27f) * .2f;
            for (dim_t i = 0; i < bias.size(); ++i) bias.at<float>(i) = float(i) * .01f;
            x = x.to(dtype).to_float32(); w = w.to(dtype).to_float32();
            bias = bias.to(dtype).to_float32();
            StorageView expected({batch, out_channels, time});
            for (dim_t b = 0; b < batch; ++b)
              for (dim_t o = 0; o < out_channels; ++o)
                for (dim_t t = 0; t < time; ++t) {
                  double value = 0;
                  for (dim_t c = 0; c < 6 / groups; ++c)
                    value += double(x.at<float>((b * 6 + (o / (out_channels / groups)) * (6 / groups) + c) * time + t))
                      * w.at<float>(o * (6 / groups) + c);
                  expected.at<float>((b * out_channels + o) * time + t) = float(value);
                }
            expected = expected.to(dtype).to_float32();
            if (with_bias)
              for (dim_t i = 0; i < expected.size(); ++i)
                expected.at<float>(i) += bias.at<float>((i / time) % out_channels);
            if (with_activation)
              for (dim_t i = 0; i < expected.size(); ++i)
                expected.at<float>(i) = std::max(0.f, expected.at<float>(i));
            StorageView output(dtype, device);
            const ops::ActivationType activation = ops::ActivationType::ReLU;
            const ops::Conv1D convolution(1, 0, 9, groups, with_activation ? &activation : nullptr);
            if (with_bias)
              convolution(x.to(dtype).to(device), w.to(dtype).to(device), bias.to(dtype).to(device), output);
            else
              convolution(x.to(dtype).to(device), w.to(dtype).to(device), output);
            expect_storage_eq(output.to_float32(), expected.to(dtype).to_float32(),
                              std::max(GetParam().error, 1e-5f));
          }
}

TEST_P(OpDeviceFPTest, Conv1DLongOutput) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const StorageView weight({2, 1, 3}, std::vector<float>{1, 2, -1, -1, 1, 2});
  const StorageView bias({2}, std::vector<float>{1, -2});
  const ops::Conv1D op(1, 0, 1, 2);

  // Exercise the CUDA grid-Y boundary and more than two grid strides.
  for (const dim_t length : {65534, 65535, 65536, 131071}) {
    SCOPED_TRACE(length);
    StorageView input({2, 2, length + 2});
    for (dim_t i = 0; i < input.size(); ++i)
      input.data<float>()[i] = float(i % 13 - 6);

    for (const bool with_bias : {false, true}) {
      SCOPED_TRACE(with_bias);
      StorageView expected({2, 2, length});
      for (dim_t b = 0; b < 2; ++b) {
        for (dim_t c = 0; c < 2; ++c) {
          for (dim_t t = 0; t < length; ++t) {
            float value = with_bias ? bias.data<float>()[c] : 0;
            for (dim_t k = 0; k < 3; ++k)
              value += input.data<float>()[(b * 2 + c) * (length + 2) + t + k]
                       * weight.data<float>()[c * 3 + k];
            expected.data<float>()[(b * 2 + c) * length + t] = value;
          }
        }
      }
      StorageView output(dtype, device);
      if (with_bias)
        op(input.to(device).to(dtype), weight.to(device).to(dtype),
           bias.to(device).to(dtype), output);
      else
        op(input.to(device).to(dtype), weight.to(device).to(dtype), output);
      expect_storage_eq(output.to_float32(), expected, GetParam().error);
    }
  }
}

#ifdef CT2_WITH_CUDA
TEST(GPUPrimitiveTest, Conv1DWideOffsets) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  // Only the center tap is in range. Truncating dilation to 32 bits would
  // make the neighboring taps visible without requiring a huge allocation.
  const dim_t dilation = (dim_t(1) << 32) + 1;
  const StorageView input({1, 1, 3}, std::vector<float>{1, 2, 3});
  const StorageView weight({1, 1, 3}, 1.f);
  StorageView output(DataType::FLOAT32, Device::CUDA);
  ops::Conv1D(1, dilation, dilation)(input.to(Device::CUDA), weight.to(Device::CUDA), output);
  expect_storage_eq(output, input);
}

TEST(GPUPrimitiveTest, Conv1DLargeBatch) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  // One more batch item than the CUDA grid Z limit.
  StorageView input({65536, 1, 1}, 1.f);
  input.data<float>()[65535] = 2.f;
  const StorageView weight({1, 1, 1}, 1.f);
  StorageView output(DataType::FLOAT32, Device::CUDA);
  ops::Conv1D()(input.to(Device::CUDA), weight.to(Device::CUDA), output);
  expect_storage_eq(output, input);
}

TEST(GPUPrimitiveTest, Conv1DTiledWorkspace) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  // At 256 MiB the first case fits two of three items. The second
  // splits one item across time, including a partial final tile.
  constexpr dim_t length = 65537;
  for (const dim_t taps : {173, 1025}) {
    SCOPED_TRACE(taps);
    const dim_t batch = taps == 173 ? 3 : 1;
    const dim_t groups = taps == 173 ? 2 : 1;
    StorageView input({batch, groups, 2 * length - 1});
    StorageView weight({groups, 1, taps}, 0.f);
    StorageView expected({batch, groups, length});
    for (dim_t i = 0; i < input.size(); ++i)
      input.data<float>()[i] = float(i % 17 - 8);
    for (dim_t g = 0; g < groups; ++g)
      weight.data<float>()[g * taps + taps / 2] = float(g + 1);
    for (dim_t i = 0; i < batch * groups; ++i)
      for (dim_t t = 0; t < length; ++t)
        expected.data<float>()[i * length + t] =
          input.data<float>()[i * input.dim(2) + 2 * t] * (i % groups + 1);
    StorageView output(DataType::FLOAT32, Device::CUDA);
    ops::Conv1D(2, taps / 2, 1, groups)(input.to(Device::CUDA), weight.to(Device::CUDA), output);
    expect_storage_eq(output, expected);
  }
}
#endif

TEST_P(OpDeviceFPTest, Conv1DNoBias) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 2}, std::vector<float>{
      0.4678584, 0.3327716, 0.1580907, -0.005182412,
      -0.2147914, -0.2749133, -0.09873369, -0.5473697,
      0.5880789, 0.3936091, 0.2290641, 0.1295942,
      -0.2709353, -0.120315, -0.1230693, 0.1008837});
  StorageView output(dtype, device);
  ops::Conv1D()(conv_input.to(device).to(dtype),
                conv_weight.to(device).to(dtype),
                output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DPadding) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 4}, std::vector<float>{
      0.5646521, 0.9309945, 0.7959076, 0.7011377,
      -0.0035750, 0.0533122, -0.1099610, 0.1816810,
      0.0519716, -0.1100256, -0.1701476, -0.1283464,
      -0.2886650, -0.4144599, -0.8630960, -0.5778296,
      0.4802138, 1.0512151, 0.8567453, 0.9962531,
      -0.0229165, 0.1242856, 0.0248157, -0.1316590,
      0.0232352, -0.1661695, -0.0155492, -0.0738365,
      -0.4572049, -0.4387956, -0.2148425, -0.4320193});
  StorageView output(dtype, device);
  ops::Conv1D(1, 1)(conv_input.to(device).to(dtype),
                    conv_weight.to(device).to(dtype),
                    conv_bias.to(device).to(dtype),
                    output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DStride) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 1}, std::vector<float>{
      0.9309945, 0.0533122, -0.1100256, -0.4144599,
      1.0512151, 0.1242856, -0.1661695, -0.4387956});
  StorageView output(dtype, device);
  ops::Conv1D(2)(conv_input.to(device).to(dtype),
                 conv_weight.to(device).to(dtype),
                 conv_bias.to(device).to(dtype),
                 output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DPaddingAndStride) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 2}, std::vector<float>{
      0.5646521, 0.7959076, -0.0035750, -0.1099610,
      0.0519716, -0.1701476, -0.2886650, -0.8630960,
      0.4802138, 0.8567453, -0.0229165, 0.0248157,
      0.0232352, -0.0155492, -0.4572049, -0.2148425});
  StorageView output(dtype, device);
  ops::Conv1D(2, 1)(conv_input.to(device).to(dtype),
                    conv_weight.to(device).to(dtype),
                    conv_bias.to(device).to(dtype),
                    output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST(OpTest, Conv1DDilationCPU) {
  const StorageView input({1, 1, 7}, std::vector<float>{1, 2, 3, 4, 5, 6, 7});
  const StorageView weight({1, 1, 3}, std::vector<float>{1, 2, 3});
  const StorageView bias({1}, std::vector<float>{1});
  StorageView output;

  ops::Conv1D(1, 0, 2)(input, weight, output);
  expect_storage_eq(output, StorageView({1, 1, 3}, std::vector<float>{22, 28, 34}));

  ops::Conv1D(1, 0, 3)(input, weight, output);
  expect_storage_eq(output, StorageView({1, 1, 1}, std::vector<float>{30}));

  ops::Conv1D(2, 2, 2)(input, weight, bias, output);
  expect_storage_eq(output, StorageView({1, 1, 4}, std::vector<float>{12, 23, 35, 20}));
}

TEST_P(OpDeviceFPTest, Conv1DDilation) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 1}, std::vector<float>{
      0.601058, -0.149898, -0.079298, -0.785548,
      1.143963, 0.222425, -0.220765, -0.426858});
  StorageView output(dtype, device);
  ops::Conv1D(1, 0, 2, 1)(
      conv_input.to(device).to(dtype),
      conv_weight.to(device).to(dtype),
      conv_bias.to(device).to(dtype),
      output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DGELU) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;
  const StorageView expected({2, 4, 2}, std::vector<float>{
      0.7672063, 0.62634534, 0.02778943, -0.05016639,
      -0.05019306, -0.0735798, -0.14061329, -0.16747718,
      0.89712805, 0.6890007, 0.06828941, 0.01265349,
      -0.0721195, -0.00767813, -0.14498018, -0.08914787});
  StorageView output(dtype, device);
  const ops::ActivationType activation_type = ops::ActivationType::GELU;
  ops::Conv1D(1, 0, 1, 1, &activation_type)(
      conv_input.to(device).to(dtype),
      conv_weight.to(device).to(dtype),
      conv_bias.to(device).to(dtype),
      output);
  EXPECT_EQ(output.dtype(), dtype);
  expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DGroupNoBias) {
    const Device device = GetParam().device;
    const DataType dtype = GetParam().dtype;
    const float error = GetParam().error;
    const StorageView expected({2, 2, 2}, std::vector<float>{
            -0.475623, -0.601933, 0.165541, 0.050849, -0.566024,
            -0.592437, 0.121356, 0.232157});
    const StorageView conv_input({2, 4, 4}, std::vector<float>{
            0.547210, 0.634821, 0.571043, 0.443073, 0.220554, 0.478427,
            0.836031, 0.476906, 0.288942, 0.393840, 0.077658, 0.236493,
            0.759209, 0.826134, 0.728944, 0.130438, 0.355182, 0.884368,
            0.494477, 0.004999, 0.306053, 0.764639, 0.903179, 0.440537,
            0.040332, 0.533495, 0.428653, 0.311188, 0.951956, 0.785873,
            0.443364, 0.065968});
    const StorageView conv_weight({2, 2, 3}, std::vector<float>{
            -0.326986, -0.378711, -0.120962, 0.125665, -0.312741, 0.161123,
            0.226274, 0.340959, -0.127573, 0.094374, -0.164143, 0.054516});
    StorageView output(dtype, device);
    ops::Conv1D(1, 0, 1, 2)(conv_input.to(device).to(dtype),
                            conv_weight.to(device).to(dtype),
                            output);
    EXPECT_EQ(output.dtype(), dtype);
    expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DGroupNoBiasQuantized) {
#ifdef CT2_WITH_DNNL
    GTEST_SKIP() << "Quantized convolution is not implemented for DNNL.";
#endif
    const Device device = GetParam().device;
#ifdef CT2_WITH_MPS
    if (device != Device::CPU && device != Device::MPS)
#else
    if (device != Device::CPU)
#endif
        GTEST_SKIP() << "Grouped quantized convolution is not implemented for GPU.";
    if (!mayiuse_int8(device))
        GTEST_SKIP() << "Grouped quantized convolution requires an INT8 GEMM backend.";
    const DataType dtype = GetParam().dtype;
    const float error = std::max(GetParam().error, float(3e-3));
    const StorageView expected({2, 2, 2}, std::vector<float>{
            -0.475623, -0.601933, 0.165541, 0.050849, -0.566024,
            -0.592437, 0.121356, 0.232157});
    const StorageView conv_input({2, 4, 4}, std::vector<float>{
            0.547210, 0.634821, 0.571043, 0.443073, 0.220554, 0.478427,
            0.836031, 0.476906, 0.288942, 0.393840, 0.077658, 0.236493,
            0.759209, 0.826134, 0.728944, 0.130438, 0.355182, 0.884368,
            0.494477, 0.004999, 0.306053, 0.764639, 0.903179, 0.440537,
            0.040332, 0.533495, 0.428653, 0.311188, 0.951956, 0.785873,
            0.443364, 0.065968});
    // These weights correspond to the ones in Conv1DGroupNoBias
    // Hence expected output is same (with quantization error)
    // Therefore we use error = 3e-3
    const StorageView conv_weight({2, 2, 3}, std::vector<int8_t>{
            -110, -127,  -41,   42, -105,   54, 84,  127,  -48,   35,  -61,   20});
    const StorageView conv_qscale({2}, std::vector<float> {335.34806224, 372.47880244});
    StorageView output(dtype, device);
    ops::Conv1D(1, 0, 1, 2)(conv_input.to(device).to(dtype),
                            conv_weight.to(device),
                            output,
                            &conv_qscale);
    EXPECT_EQ(output.dtype(), dtype);
    expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, Conv1DGroup) {
    const Device device = GetParam().device;
    const DataType dtype = GetParam().dtype;
    const float error = GetParam().error;
    const StorageView expected({2, 2, 2}, std::vector<float>{
            0.142335, 0.103515, 0.735452, 0.755268, 0.109328, 0.007098, 0.791004, 0.537695});
    const StorageView conv_input({2, 4, 4}, std::vector<float>{
            0.769843, 0.147572, 0.195656, 0.823936, 0.363211, 0.584773, 0.315626, 0.929829,
            0.724258, 0.853388, 0.756254, 0.791604, 0.463644, 0.285105, 0.952018, 0.660709,
            0.557387, 0.147298, 0.473786, 0.566577, 0.255724, 0.488177, 0.534283, 0.678067,
            0.760340, 0.024571, 0.559195, 0.978376, 0.473044, 0.351244, 0.824801, 0.077629});
    const StorageView conv_weight({2, 2, 3}, std::vector<float>{
            0.345985f, -0.071498f, 0.200554f, 0.185144f, -0.015271f, 0.014293f,
            0.006771f, -0.078667f, -0.065937f, 0.382823f, 0.276695f, 0.352038f});
    const StorageView conv_bias({2}, std::vector<float>{-0.215535f, 0.256019f});
    StorageView output(dtype, device);
    ops::Conv1D(1, 0, 1, 2)(conv_input.to(device).to(dtype),
                            conv_weight.to(device).to(dtype),
                            conv_bias.to(device).to(dtype),
                            output);
    EXPECT_EQ(output.dtype(), dtype);
    expect_storage_eq(output.to_float32(), expected, error);
}

static const StorageView bias_value({2, 2, 2}, std::vector<float>{
    -0.356441, 0.914919, -1.626291, 1.481655,
    -1.301039, 0.617229, -0.864480, 1.266894});
static const StorageView bias_bias({2}, std::vector<float>{
    -0.099073, 0.898503});

TEST_P(OpDeviceFPTest, BiasAddGELU) {
    const Device device = GetParam().device;
    const DataType dtype = GetParam().dtype;
    const float error = GetParam().error;
    const StorageView expected({2, 2, 2}, std::vector<float>{
            -0.147755, 1.750164, -0.072864, 2.359563,
            -0.113045, 1.417522, -0.161525, 2.132529});
    StorageView output(dtype, device);
    const ops::ActivationType activation_type = ops::ActivationType::GELU;
    ops::BiasAdd bias_add_op(&activation_type);
    bias_add_op(bias_value.to(device).to(dtype), bias_bias.to(device).to(dtype), output);
    EXPECT_EQ(output.dtype(), dtype);
    expect_storage_eq(output.to_float32(), expected, error);
}

TEST_P(OpDeviceFPTest, BiasAddAxisGELU) {
    const Device device = GetParam().device;
    const DataType dtype = GetParam().dtype;
    const float error = GetParam().error;
    const StorageView expected({2, 2, 2}, std::vector<float>{
            -0.147755, 0.646726, -0.169845, 2.359563,
            -0.113045, 0.361582, 0.017473, 2.132529});
    StorageView output(dtype, device);
    const ops::ActivationType activation_type = ops::ActivationType::GELU;
    ops::BiasAdd bias_add_op(&activation_type, -2);
    bias_add_op(bias_value.to(device).to(dtype), bias_bias.to(device).to(dtype), output);
    EXPECT_EQ(output.dtype(), dtype);
    expect_storage_eq(output.to_float32(), expected, error);
}

#ifdef CT2_WITH_MPS
TEST(MPSBackendTest, DeviceSynchronizeWaitsForAnotherThreadsWork) {
  StorageView output({4}, std::vector<float>{0, 0, 0, 0}, Device::MPS);
  std::promise<void> queued;
  std::promise<void> release_worker;
  auto queued_future = queued.get_future();
  auto release_future = release_worker.get_future();
  auto worker = std::async(std::launch::async, [&]() {
    output.fill(42.f);
    queued.set_value();
    // Keep the worker alive: its thread-local stream destructor would otherwise
    // synchronize the pending operation and hide a device synchronization bug.
    release_future.wait_for(std::chrono::seconds(10));
    synchronize_stream(Device::MPS);
  });

  if (queued_future.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
    release_worker.set_value();
    worker.get();
    FAIL() << "MPS worker did not queue its operation";
    return;
  }
  synchronize_device(Device::MPS, 0);
  const float value_after_device_sync = output.data<float>()[0];
  release_worker.set_value();
  worker.get();

  EXPECT_EQ(value_after_device_sync, 42.f);
  EXPECT_EQ(output.data<float>()[0], 42.f);
}

TEST(MPSBackendTest, DeviceSynchronizeIsSafeDuringConcurrentEncoding) {
  std::atomic<bool> stop{false};
  std::atomic<size_t> operations{0};
  std::atomic<size_t> synchronizations{0};
  std::promise<void> worker_ready;
  auto worker_ready_future = worker_ready.get_future();

  auto worker = std::async(std::launch::async, [&]() {
    bool signaled_ready = false;
    try {
      StorageView a({256, 256}, 1.f, Device::MPS);
      StorageView b({256, 256}, 2.f, Device::MPS);
      StorageView c(Device::MPS);
      const ops::MatMul matmul;
      worker_ready.set_value();
      signaled_ready = true;
      while (!stop.load(std::memory_order_relaxed)) {
        matmul(a, b, c);
        operations.fetch_add(1, std::memory_order_relaxed);
      }
      synchronize_stream(Device::MPS);
    } catch (...) {
      stop.store(true, std::memory_order_relaxed);
      if (!signaled_ready)
        worker_ready.set_value();
      throw;
    }
  });

  if (worker_ready_future.wait_for(std::chrono::seconds(10))
      != std::future_status::ready) {
    stop.store(true, std::memory_order_relaxed);
    EXPECT_NO_THROW(worker.get());
    FAIL() << "MPS worker did not start encoding";
    return;
  }

  auto synchronizer = std::async(std::launch::async, [&]() {
    try {
      while (!stop.load(std::memory_order_relaxed)) {
        synchronize_device(Device::MPS, 0);
        synchronizations.fetch_add(1, std::memory_order_relaxed);
      }
    } catch (...) {
      stop.store(true, std::memory_order_relaxed);
      throw;
    }
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  stop.store(true, std::memory_order_relaxed);
  EXPECT_NO_THROW(worker.get());
  EXPECT_NO_THROW(synchronizer.get());
  EXPECT_GT(operations.load(std::memory_order_relaxed), 0u);
  EXPECT_GT(synchronizations.load(std::memory_order_relaxed), 0u);
}

// Every inter_threads worker of a translator runs the same GEMM shapes, so
// several threads ask for the same MPSMatrixMultiplication at the same time.
// An MPSKernel must not be encoded by two threads at once, so each thread
// needs its own instance. With one instance shared by all threads this crashed
// in MPSSetNDArraysOnComputeEncoder (SIGSEGV) within a few hundred iterations.
static void expect_concurrent_mps_matmul_matches_cpu(DataType dtype,
                                                     bool batched,
                                                     float abs_diff) {
  constexpr size_t num_threads = 4;
  constexpr size_t iterations = 300;
  constexpr dim_t m = 64;
  constexpr dim_t n = 2048;
  constexpr dim_t k = 512;
  const dim_t batch_size = batched ? 2 : 1;

  struct Result {
    StorageView actual;
    StorageView expected;
  };

  std::atomic<size_t> ready{0};
  std::atomic<bool> start{false};

  auto run = [&](size_t index) {
    // Every thread has its own inputs, so a result produced through another
    // thread's state does not match this thread's reference.
    std::vector<float> a_values(static_cast<size_t>(batch_size * m * k));
    std::vector<float> b_values(static_cast<size_t>(batch_size * n * k));
    const float phase = static_cast<float>(index);
    for (size_t i = 0; i < a_values.size(); ++i)
      a_values[i] = std::sin(0.0137f * static_cast<float>(i % 9973) + phase);
    for (size_t i = 0; i < b_values.size(); ++i)
      b_values[i] = std::cos(0.0071f * static_cast<float>(i % 7919) + 0.5f * phase) * 0.05f;

    const Shape a_shape = batched ? Shape{batch_size, m, k} : Shape{m, k};
    const Shape b_shape = batched ? Shape{batch_size, n, k} : Shape{n, k};
    // Round the inputs to the tested type first, so the reference only differs
    // from the device result by accumulation and output rounding.
    const StorageView a_reference = StorageView(a_shape, a_values).to(dtype).to_float32();
    const StorageView b_reference = StorageView(b_shape, b_values).to(dtype).to_float32();

    const ops::Gemm gemm(/*alpha=*/1, /*beta=*/0, false, true);
    const ops::MatMul matmul(false, true);
    StorageView expected(DataType::FLOAT32);
    if (batched)
      matmul(a_reference, b_reference, expected);
    else
      gemm(a_reference, b_reference, expected);

    const StorageView a = a_reference.to(dtype).to(Device::MPS);
    const StorageView b = b_reference.to(dtype).to(Device::MPS);
    StorageView c(dtype, Device::MPS);

    ready.fetch_add(1);
    while (!start.load())
      std::this_thread::yield();

    for (size_t iteration = 0; iteration < iterations; ++iteration) {
      if (batched)
        matmul(a, b, c);
      else
        gemm(a, b, c);
    }
    return Result{c.to_float32().to(Device::CPU), std::move(expected)};
  };

  std::vector<std::future<Result>> workers;
  for (size_t index = 0; index < num_threads; ++index)
    workers.emplace_back(std::async(std::launch::async, run, index));

  // Release all workers together once they have their inputs on the device.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while (ready.load() < num_threads && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  start.store(true);

  for (size_t index = 0; index < num_threads; ++index) {
    try {
      const Result result = workers[index].get();
      SCOPED_TRACE("thread " + std::to_string(index));
      expect_storage_eq(result.actual, result.expected, abs_diff);
    } catch (const std::exception& error) {
      ADD_FAILURE() << "thread " << index << " failed: " << error.what();
    }
  }
}

TEST(MPSBackendTest, ConcurrentGemmFloat16WithTheSameShape) {
  expect_concurrent_mps_matmul_matches_cpu(DataType::FLOAT16, /*batched=*/false, 3e-2f);
}

TEST(MPSBackendTest, ConcurrentGemmFloat32WithTheSameShape) {
  expect_concurrent_mps_matmul_matches_cpu(DataType::FLOAT32, /*batched=*/false, 1e-3f);
}

TEST(MPSBackendTest, ConcurrentBatchedMatMulFloat16WithTheSameShape) {
  expect_concurrent_mps_matmul_matches_cpu(DataType::FLOAT16, /*batched=*/true, 3e-2f);
}

TEST(MPSBackendTest, ActiveTemporaryFreesAreProcessedAfterCompletion) {
  constexpr size_t iterations = 256;
  constexpr dim_t elements = 16;
  auto& allocator = get_allocator<Device::MPS>();
  std::vector<void*> released;
  released.reserve(iterations);

  for (size_t iteration = 0; iteration < iterations; ++iteration) {
    auto* buffer = static_cast<float*>(
      allocator.allocate(static_cast<size_t>(elements) * sizeof(float), 0));
    primitives<Device::MPS>::fill(buffer, static_cast<float>(iteration), elements);
    released.emplace_back(buffer);
    allocator.free(buffer, 0);
  }

  synchronize_stream(Device::MPS);
  for (const void* address : released) {
    size_t offset = 0;
    EXPECT_EQ(mps::get_buffer(address, sizeof(float), &offset), nullptr);
  }
}

TEST(MPSBackendTest, ScopedBufferReleasePreservesDependenciesAndPreventsReuse) {
  auto& allocator = get_allocator<Device::MPS>();
  constexpr dim_t size = 65;
  StorageView output({size}, DataType::FLOAT32, Device::MPS);
  std::vector<void*> released;
  {
    const mps::ScopedBufferRelease scope;
    for (size_t i = 0; i < 48; ++i) {
      auto* ptr = static_cast<float*>(allocator.allocate(size * sizeof(float), 0));
      EXPECT_EQ(std::count(released.begin(), released.end(), ptr), 0);
      primitives<Device::MPS>::fill(ptr, float(i), size);
      allocator.free(ptr, 0);
      released.push_back(ptr);
      size_t offset = 0;
      EXPECT_NE(mps::get_buffer(ptr, size * sizeof(float), &offset), nullptr);
      primitives<Device::MPS>::add(2.f, ptr, output.data<float>(), size);
    }
  }
  expect_storage_eq(output.to(Device::CPU), StorageView({size}, 49.f));
  for (void* ptr : released) {
    size_t offset = 0;
    EXPECT_EQ(mps::get_buffer(ptr, sizeof(float), &offset), nullptr);
  }
}

TEST(MPSBackendTest, ScopedBufferReleaseIsNestedThreadLocalAndExceptionSafe) {
  auto& allocator = get_allocator<Device::MPS>();
  void* outer_ptr = nullptr;
  void* inner_ptr = nullptr;
  try {
    const mps::ScopedBufferRelease outer;
    outer_ptr = allocator.allocate(256, 0);
    allocator.free(outer_ptr, 0);
    {
      const mps::ScopedBufferRelease inner;
      inner_ptr = allocator.allocate(256, 0);
      allocator.free(inner_ptr, 0);
    }
    size_t offset = 0;
    EXPECT_NE(mps::get_buffer(inner_ptr, 4, &offset), nullptr);
    auto other_thread = std::async(std::launch::async, [] {
      auto& other_allocator = get_allocator<Device::MPS>();
      void* ptr = other_allocator.allocate(256, 0);
      other_allocator.free(ptr, 0);
      size_t offset = 0;
      return mps::get_buffer(ptr, 4, &offset) == nullptr;
    });
    EXPECT_TRUE(other_thread.get());
    throw std::runtime_error("scope unwind");
  } catch (const std::runtime_error&) {
  }
  for (void* ptr : {outer_ptr, inner_ptr}) {
    size_t offset = 0;
    EXPECT_EQ(mps::get_buffer(ptr, 4, &offset), nullptr);
  }
}

TEST(MPSBackendTest, BatchesDependentComputeDispatches) {
  StorageView x({4}, std::vector<float>{1, 2, 3, 4}, Device::MPS);
  StorageView y({4}, DataType::FLOAT32, Device::MPS);
  StorageView z({4}, DataType::FLOAT32, Device::MPS);
  primitives<Device::MPS>::add(1.f, x.data<float>(), y.data<float>(), x.size());
  primitives<Device::MPS>::mul(2.f, y.data<float>(), z.data<float>(), x.size());
  primitives<Device::MPS>::add(x.data<float>(), z.data<float>(), y.data<float>(), x.size());
  expect_storage_eq(y.to(Device::CPU),
                    StorageView({4}, std::vector<float>{5, 8, 11, 14}));
}

TEST(MPSBackendTest, WeightOnlyInt8DenseFloat16MatchesReference) {
  constexpr dim_t m = 17;
  constexpr dim_t n = 33;
  constexpr dim_t k = 37;
  std::vector<float> input_values(m * k);
  std::vector<int8_t> weight_values(n * k);
  std::vector<float> scale_values(n);
  std::vector<float> bias_values(n);
  std::vector<float> residual_values(m * n);
  for (dim_t i = 0; i < m * k; ++i)
    input_values[i] = std::sin(static_cast<float>(i) * 0.071f) * 1.3f;
  for (dim_t i = 0; i < n * k; ++i)
    weight_values[i] = static_cast<int8_t>((i * 41 + 13) % 251 - 125);
  for (dim_t i = 0; i < n; ++i) {
    scale_values[i] = 48.0f + static_cast<float>(i % 13);
    bias_values[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.1f;
  }
  for (dim_t i = 0; i < m * n; ++i)
    residual_values[i] = std::sin(static_cast<float>(i) * 0.047f) * 0.2f;

  std::vector<float> expected_values(m * n);
  for (dim_t row = 0; row < m; ++row) {
    for (dim_t column = 0; column < n; ++column) {
      float sum = 0;
      for (dim_t p = 0; p < k; ++p)
        sum += static_cast<float>(float16_t(input_values[row * k + p]))
               * static_cast<float>(weight_values[column * k + p]);
      float value = sum / scale_values[column]
                    + static_cast<float>(float16_t(bias_values[column]));
      value = std::max(value, 0.0f);
      value = static_cast<float>(float16_t(value));
      value += static_cast<float>(float16_t(residual_values[row * n + column]));
      expected_values[row * n + column] = static_cast<float>(float16_t(value));
    }
  }

  const StorageView input = StorageView({m, k}, input_values).to_float16().to(Device::MPS);
  const StorageView weight = StorageView({n, k}, weight_values).to(Device::MPS);
  const StorageView scales = StorageView({n}, scale_values).to(Device::MPS);
  const StorageView bias = StorageView({n}, bias_values).to_float16().to(Device::MPS);
  const StorageView residual = StorageView({m, n}, residual_values).to_float16().to(Device::MPS);
  StorageView output({m, n}, DataType::FLOAT16, Device::MPS);
  ASSERT_TRUE(mps::gemm_weight_only_int8_with_epilogue(
    input.data<float16_t>(),
    weight.data<int8_t>(),
    scales.data<float>(),
    scales.size(),
    bias.data<float16_t>(),
    residual.data<float16_t>(),
    output.data<float16_t>(),
    m,
    n,
    k,
    static_cast<int>(mps::UnaryOp::RELU)));
  expect_storage_eq(output.to_float32(), StorageView({m, n}, expected_values), 2e-2f);
}

TEST(MPSBackendTest, LayerNormParallelReductionIsStable) {
  constexpr dim_t rows = 7;
  constexpr dim_t width = 512;
  std::vector<float> input_values(rows * width);
  std::vector<float> gamma_values(width);
  std::vector<float> beta_values(width);
  for (dim_t i = 0; i < rows * width; ++i)
    input_values[i] = std::sin(static_cast<float>(i) * 0.031f) * 2.0f
                      + std::cos(static_cast<float>(i) * 0.013f);
  for (dim_t i = 0; i < width; ++i) {
    gamma_values[i] = 0.5f + std::sin(static_cast<float>(i) * 0.017f);
    beta_values[i] = std::cos(static_cast<float>(i) * 0.023f) * 0.2f;
  }

  const StorageView input_cpu({rows, width}, input_values);
  const StorageView gamma_cpu({width}, gamma_values);
  const StorageView beta_cpu({width}, beta_values);
  StorageView expected;
  ops::LayerNorm()(beta_cpu, gamma_cpu, input_cpu, expected);

  const StorageView input_mps = input_cpu.to(Device::MPS);
  const StorageView gamma_mps = gamma_cpu.to(Device::MPS);
  const StorageView beta_mps = beta_cpu.to(Device::MPS);
  for (size_t iteration = 0; iteration < 20; ++iteration) {
    StorageView output(DataType::FLOAT32, Device::MPS);
    ops::LayerNorm()(beta_mps, gamma_mps, input_mps, output);
    expect_storage_eq(output.to_float32(), expected, 2e-4f);
  }
}

TEST(MPSBackendTest, WhisperSizedFloat16LayerNormFeedsDependentDispatch) {
  constexpr dim_t rows = 1500;
  constexpr dim_t width = 1024;
  std::vector<float> input_values(rows * width);
  std::vector<float> gamma_values(width);
  std::vector<float> beta_values(width);
  for (dim_t i = 0; i < rows * width; ++i)
    input_values[i] = std::sin(static_cast<float>(i) * 0.0013f) * 1.5f
                      + std::cos(static_cast<float>(i) * 0.0007f) * 0.5f;
  for (dim_t i = 0; i < width; ++i) {
    gamma_values[i] = 0.75f + std::sin(static_cast<float>(i) * 0.011f) * 0.2f;
    beta_values[i] = std::cos(static_cast<float>(i) * 0.017f) * 0.1f;
  }

  const StorageView input_cpu({rows, width}, input_values);
  const StorageView gamma_cpu({width}, gamma_values);
  const StorageView beta_cpu({width}, beta_values);
  StorageView expected;
  ops::LayerNorm()(beta_cpu, gamma_cpu, input_cpu, expected);
  primitives<Device::CPU>::add(0.125f,
                               expected.data<float>(),
                               expected.data<float>(),
                               expected.size());

  const StorageView input_mps = input_cpu.to_float16().to(Device::MPS);
  const StorageView gamma_mps = gamma_cpu.to_float16().to(Device::MPS);
  const StorageView beta_mps = beta_cpu.to_float16().to(Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  ops::LayerNorm()(beta_mps, gamma_mps, input_mps, output);
  primitives<Device::MPS>::add(float16_t(0.125f),
                               output.data<float16_t>(),
                               output.data<float16_t>(),
                               output.size());

  expect_storage_eq(output.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, FusedBiasResidualLayerNormMatchesMaterializedFloat16) {
  constexpr dim_t rows = 7;
  constexpr dim_t width = 513;
  std::vector<float> input_values(rows * width);
  std::vector<float> residual_values(rows * width);
  std::vector<float> bias_values(width);
  std::vector<float> gamma_values(width);
  std::vector<float> beta_values(width);
  for (dim_t i = 0; i < rows * width; ++i) {
    input_values[i] = std::sin(static_cast<float>(i) * 0.013f) * 1.25f;
    residual_values[i] = std::cos(static_cast<float>(i) * 0.021f) * 0.4f;
  }
  for (dim_t i = 0; i < width; ++i) {
    bias_values[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.15f;
    gamma_values[i] = 0.8f + std::cos(static_cast<float>(i) * 0.011f) * 0.1f;
    beta_values[i] = std::sin(static_cast<float>(i) * 0.023f) * 0.1f;
  }

  const StorageView input = StorageView({rows, width}, input_values).to_float16().to(Device::MPS);
  const StorageView residual = StorageView({rows, width}, residual_values).to_float16().to(Device::MPS);
  const StorageView bias = StorageView({width}, bias_values).to_float16().to(Device::MPS);
  const StorageView gamma = StorageView({width}, gamma_values).to_float16().to(Device::MPS);
  const StorageView beta = StorageView({width}, beta_values).to_float16().to(Device::MPS);

  StorageView materialized(DataType::FLOAT16, Device::MPS);
  ops::BiasAdd()(input, bias, materialized, &residual);
  ops::LayerNorm()(beta, gamma, materialized, materialized);

  StorageView fused({rows, width}, DataType::FLOAT16, Device::MPS);
  ASSERT_TRUE(mps::fused_bias_residual_layer_norm(
    DataType::FLOAT16,
    input.data<float16_t>(),
    bias.data<float16_t>(),
    residual.data<float16_t>(),
    gamma.data<float16_t>(),
    beta.data<float16_t>(),
    fused.data<float16_t>(),
    rows,
    width,
    1e-5f));

  expect_storage_eq(fused.to_float32(), materialized.to_float32(), 1e-3f);
}

TEST(MPSBackendTest, DecodeGemmFloat16OddShapeAlphaBeta) {
  constexpr dim_t k = 37;
  constexpr dim_t n = 33;
  std::vector<float> a_values(k);
  std::vector<float> b_values(n * k);
  std::vector<float> c_values(n);
  for (dim_t i = 0; i < k; ++i)
    a_values[i] = std::sin(static_cast<float>(i) * 0.17f);
  for (dim_t i = 0; i < n * k; ++i)
    b_values[i] = std::cos(static_cast<float>(i) * 0.11f) * 0.25f;
  for (dim_t i = 0; i < n; ++i)
    c_values[i] = static_cast<float>(i - 8) * 0.03f;

  const StorageView a_cpu({1, k}, a_values);
  const StorageView b_cpu({n, k}, b_values);
  StorageView expected({1, n}, c_values);
  ops::Gemm(/*alpha=*/0.75f, /*beta=*/0.25f, false, true)(a_cpu, b_cpu, expected);

  const StorageView a_mps = a_cpu.to_float16().to(Device::MPS);
  const StorageView b_mps = b_cpu.to_float16().to(Device::MPS);
  StorageView output = StorageView({1, n}, c_values).to_float16().to(Device::MPS);
  ops::Gemm(/*alpha=*/0.75f, /*beta=*/0.25f, false, true)(a_mps, b_mps, output);

  expect_storage_eq(output.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, Beam5GemmFloat16AlphaBetaAndTail) {
  constexpr dim_t m = 5;
  constexpr dim_t k = 68;
  constexpr dim_t n = 37;
  std::vector<float> a_values(m * k);
  std::vector<float> b_values(n * k);
  std::vector<float> c_values(m * n);
  for (dim_t i = 0; i < m * k; ++i)
    a_values[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.3f;
  for (dim_t i = 0; i < n * k; ++i)
    b_values[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.2f;
  for (dim_t i = 0; i < m * n; ++i)
    c_values[i] = static_cast<float>(i % 17 - 8) * 0.025f;

  const StorageView a_cpu({m, k}, a_values);
  const StorageView b_cpu({n, k}, b_values);
  StorageView expected({m, n}, c_values);
  ops::Gemm(/*alpha=*/0.75f, /*beta=*/0.25f, false, true)(a_cpu, b_cpu, expected);

  const StorageView a_mps = a_cpu.to_float16().to(Device::MPS);
  const StorageView b_mps = b_cpu.to_float16().to(Device::MPS);
  StorageView actual = StorageView({m, n}, c_values).to_float16().to(Device::MPS);
  ops::Gemm(/*alpha=*/0.75f, /*beta=*/0.25f, false, true)(a_mps, b_mps, actual);

  expect_storage_eq(actual.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, Beam5GemmFloat16FusedEpilogue) {
  constexpr dim_t m = 5;
  constexpr dim_t k = 64;
  constexpr dim_t n = 35;
  std::vector<float> a_values(m * k);
  std::vector<float> b_values(n * k);
  std::vector<float> bias_values(n);
  std::vector<float> residual_values(m * n);
  for (dim_t i = 0; i < m * k; ++i)
    a_values[i] = std::sin(static_cast<float>(i) * 0.09f) * 0.2f;
  for (dim_t i = 0; i < n * k; ++i)
    b_values[i] = std::cos(static_cast<float>(i) * 0.05f) * 0.15f;
  for (dim_t i = 0; i < n; ++i)
    bias_values[i] = static_cast<float>(i - 11) * 0.004f;
  for (dim_t i = 0; i < m * n; ++i)
    residual_values[i] = std::sin(static_cast<float>(i) * 0.03f) * 0.1f;

  const StorageView a_cpu({m, k}, a_values);
  const StorageView b_cpu({n, k}, b_values);
  const StorageView bias_cpu({n}, bias_values);
  const StorageView residual_cpu({m, n}, residual_values);
  const ops::ActivationType activation = ops::ActivationType::GELU;
  StorageView expected;
  ops::Gemm(1, 0, false, true, false, false, &activation)(
    a_cpu, b_cpu, expected, &residual_cpu, &bias_cpu);

  const StorageView a_mps = a_cpu.to_float16().to(Device::MPS);
  const StorageView b_mps = b_cpu.to_float16().to(Device::MPS);
  const StorageView bias_mps = bias_cpu.to_float16().to(Device::MPS);
  const StorageView residual_mps = residual_cpu.to_float16().to(Device::MPS);
  StorageView actual(DataType::FLOAT16, Device::MPS);
  ops::Gemm(1, 0, false, true, false, false, &activation)(
    a_mps, b_mps, actual, &residual_mps, &bias_mps);

  expect_storage_eq(actual.to_float32(), expected, 4e-2f);
}

TEST(MPSBackendTest, DecodeGemmFloat16NonTransposedWeight) {
  constexpr dim_t k = 19;
  constexpr dim_t n = 23;
  std::vector<float> a_values(k);
  std::vector<float> b_values(k * n);
  for (dim_t i = 0; i < k; ++i)
    a_values[i] = static_cast<float>(i - 5) * 0.02f;
  for (dim_t i = 0; i < k * n; ++i)
    b_values[i] = std::sin(static_cast<float>(i) * 0.07f);

  const StorageView a_cpu({1, k}, a_values);
  const StorageView b_cpu({k, n}, b_values);
  StorageView expected;
  ops::Gemm(1, 0, false, false)(a_cpu, b_cpu, expected);

  StorageView output(DataType::FLOAT16, Device::MPS);
  ops::Gemm(1, 0, false, false)(a_cpu.to_float16().to(Device::MPS),
                                b_cpu.to_float16().to(Device::MPS),
                                output);
  expect_storage_eq(output.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, DecodeGemmFloat16FeedsDependentDispatches) {
  constexpr dim_t k = 64;
  constexpr dim_t n = 96;
  std::vector<float> a_values(k);
  std::vector<float> b_values(n * k);
  for (dim_t i = 0; i < k; ++i)
    a_values[i] = std::sin(static_cast<float>(i) * 0.13f) * 0.2f;
  for (dim_t i = 0; i < n * k; ++i)
    b_values[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.15f;

  const StorageView a_cpu({1, k}, a_values);
  const StorageView b_cpu({n, k}, b_values);
  StorageView expected;
  ops::Gemm(1, 0, false, true)(a_cpu, b_cpu, expected);
  primitives<Device::CPU>::add(0.125f,
                               expected.data<float>(),
                               expected.data<float>(),
                               expected.size());
  primitives<Device::CPU>::mul(0.75f,
                               expected.data<float>(),
                               expected.data<float>(),
                               expected.size());
  primitives<Device::CPU>::add(-0.05f,
                               expected.data<float>(),
                               expected.data<float>(),
                               expected.size());

  const StorageView a_mps = a_cpu.to_float16().to(Device::MPS);
  const StorageView b_mps = b_cpu.to_float16().to(Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  ops::Gemm(1, 0, false, true)(a_mps, b_mps, output);
  primitives<Device::MPS>::add(float16_t(0.125f),
                               output.data<float16_t>(),
                               output.data<float16_t>(),
                               output.size());
  primitives<Device::MPS>::mul(float16_t(0.75f),
                               output.data<float16_t>(),
                               output.data<float16_t>(),
                               output.size());
  primitives<Device::MPS>::add(float16_t(-0.05f),
                               output.data<float16_t>(),
                               output.data<float16_t>(),
                               output.size());

  expect_storage_eq(output.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, ColdDecodeGemmChainMatchesCPU) {
  constexpr dim_t input_size = 512;
  constexpr dim_t hidden_size = 2048;
  constexpr dim_t output_size = 512;
  std::vector<float> input_values(input_size);
  std::vector<float> first_weight_values(hidden_size * input_size);
  std::vector<float> first_bias_values(hidden_size);
  std::vector<float> second_weight_values(output_size * hidden_size);
  std::vector<float> second_bias_values(output_size);
  for (dim_t i = 0; i < input_size; ++i)
    input_values[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.1f;
  for (dim_t i = 0; i < hidden_size * input_size; ++i)
    first_weight_values[i] = std::cos(static_cast<float>(i) * 0.003f) * 0.02f;
  for (dim_t i = 0; i < hidden_size; ++i)
    first_bias_values[i] = std::sin(static_cast<float>(i) * 0.017f) * 0.01f;
  for (dim_t i = 0; i < output_size * hidden_size; ++i)
    second_weight_values[i] = std::sin(static_cast<float>(i) * 0.002f) * 0.015f;
  for (dim_t i = 0; i < output_size; ++i)
    second_bias_values[i] = std::cos(static_cast<float>(i) * 0.019f) * 0.01f;

  const StorageView input_cpu({1, input_size}, input_values);
  const StorageView first_weight_cpu({hidden_size, input_size}, first_weight_values);
  const StorageView first_bias_cpu({hidden_size}, first_bias_values);
  const StorageView second_weight_cpu({output_size, hidden_size}, second_weight_values);
  const StorageView second_bias_cpu({output_size}, second_bias_values);
  const ops::ActivationType activation = ops::ActivationType::GELU;

  StorageView hidden_cpu;
  StorageView expected;
  ops::Gemm(1, 0, false, true, false, false, &activation)(
    input_cpu, first_weight_cpu, hidden_cpu, nullptr, &first_bias_cpu);
  ops::Gemm(1, 0, false, true)(
    hidden_cpu, second_weight_cpu, expected, nullptr, &second_bias_cpu);

  const StorageView input_mps = input_cpu.to_float16().to(Device::MPS);
  const StorageView first_weight_mps = first_weight_cpu.to_float16().to(Device::MPS);
  const StorageView first_bias_mps = first_bias_cpu.to_float16().to(Device::MPS);
  const StorageView second_weight_mps = second_weight_cpu.to_float16().to(Device::MPS);
  const StorageView second_bias_mps = second_bias_cpu.to_float16().to(Device::MPS);
  StorageView hidden_mps(DataType::FLOAT16, Device::MPS);
  StorageView output_mps(DataType::FLOAT16, Device::MPS);
  ops::Gemm(1, 0, false, true, false, false, &activation)(
    input_mps, first_weight_mps, hidden_mps, nullptr, &first_bias_mps);
  ops::Gemm(1, 0, false, true)(
    hidden_mps, second_weight_mps, output_mps, nullptr, &second_bias_mps);

  expect_storage_eq(output_mps.to_float32(), expected, 6e-2f);
}

TEST(MPSBackendTest, DeferredTemporaryFeedsDependentGemm) {
  constexpr dim_t rows = 8;
  constexpr dim_t input_size = 64;
  constexpr dim_t hidden_size = 128;
  constexpr dim_t output_size = 32;
  std::vector<float> input_values(rows * input_size);
  std::vector<float> first_weight_values(hidden_size * input_size);
  std::vector<float> second_weight_values(output_size * hidden_size);
  for (dim_t i = 0; i < rows * input_size; ++i)
    input_values[i] = std::sin(static_cast<float>(i) * 0.013f) * 0.1f;
  for (dim_t i = 0; i < hidden_size * input_size; ++i)
    first_weight_values[i] = std::cos(static_cast<float>(i) * 0.003f) * 0.02f;
  for (dim_t i = 0; i < output_size * hidden_size; ++i)
    second_weight_values[i] = std::sin(static_cast<float>(i) * 0.002f) * 0.015f;

  const StorageView input_cpu({rows, input_size}, input_values);
  const StorageView first_weight_cpu({hidden_size, input_size}, first_weight_values);
  const StorageView second_weight_cpu({output_size, hidden_size}, second_weight_values);
  StorageView hidden_cpu;
  StorageView expected;
  ops::Gemm(1, 0, false, true)(input_cpu, first_weight_cpu, hidden_cpu);
  ops::Gemm(1, 0, false, true)(hidden_cpu, second_weight_cpu, expected);

  const StorageView input_mps = input_cpu.to_float16().to(Device::MPS);
  const StorageView first_weight_mps = first_weight_cpu.to_float16().to(Device::MPS);
  const StorageView second_weight_mps = second_weight_cpu.to_float16().to(Device::MPS);
  StorageView actual(DataType::FLOAT16, Device::MPS);
  {
    StorageView temporary(DataType::FLOAT16, Device::MPS);
    ops::Gemm(1, 0, false, true)(input_mps, first_weight_mps, temporary);
    ops::Gemm(1, 0, false, true)(temporary, second_weight_mps, actual);
  }

  expect_storage_eq(actual.to_float32(), expected, 3e-2f);
}

TEST(MPSBackendTest, TopKFloat16TieUsesFirstIndex) {
  const StorageView input = StorageView({1, 7},
                                        std::vector<float>{1, 4, 2, 4, 3, 0, -1})
                              .to_float16()
                              .to(Device::MPS);
  StorageView values(DataType::FLOAT16, Device::MPS);
  StorageView indices(DataType::INT32, Device::MPS);
  ops::TopK(1)(input, values, indices);
  expect_storage_eq(indices, StorageView({1, 1}, std::vector<int32_t>{1}));
}

TEST(MPSBackendTest, FusedBeamSearchTopKMatchesMaterializedFloat16) {
  constexpr dim_t batch_size = 2;
  constexpr dim_t beam_size = 4;
  constexpr dim_t vocabulary_size = 513;
  constexpr dim_t k = 8;
  std::vector<float> logits_values(batch_size * beam_size * vocabulary_size);
  std::vector<float> beam_score_values(batch_size * beam_size);
  for (dim_t i = 0; i < static_cast<dim_t>(logits_values.size()); ++i)
    logits_values[i] = std::sin(static_cast<float>(i) * 0.017f) * 3.0f
                       + std::cos(static_cast<float>(i) * 0.007f);
  for (dim_t i = 0; i < static_cast<dim_t>(beam_score_values.size()); ++i)
    beam_score_values[i] = static_cast<float>(i % beam_size) * -0.37f;
  // Exercise deterministic tie ordering across beams.
  logits_values[17] = logits_values[vocabulary_size + 19] = 8.0f;

  StorageView logits = StorageView({batch_size * beam_size, vocabulary_size}, logits_values)
                         .to_float16()
                         .to(Device::MPS);
  const StorageView beam_scores = StorageView({batch_size * beam_size}, beam_score_values)
                                    .to_float16()
                                    .to(Device::MPS);
  StorageView materialized(logits);
  ops::LogSoftMax()(materialized);
  primitives<Device::MPS>::add_depth_broadcast(
    beam_scores.data<float16_t>(),
    materialized.data<float16_t>(),
    beam_scores.size(),
    materialized.size());
  materialized.reshape({batch_size, beam_size * vocabulary_size});
  StorageView expected_values(DataType::FLOAT16, Device::MPS);
  StorageView expected_indices(DataType::INT32, Device::MPS);
  const ops::TopK topk(k);
  topk(materialized, expected_values, expected_indices);

  StorageView actual_values({batch_size, k}, DataType::FLOAT16, Device::MPS);
  StorageView actual_indices({batch_size, k}, DataType::INT32, Device::MPS);
  ASSERT_TRUE(mps::fused_beam_search_topk(
    DataType::FLOAT16,
    logits.data<float16_t>(),
    beam_scores.data<float16_t>(),
    actual_values.data<float16_t>(),
    actual_indices.data<int32_t>(),
    batch_size,
    beam_size,
    vocabulary_size,
    k));

  expect_storage_eq(actual_indices, expected_indices);
  expect_storage_eq(actual_values.to_float32(), expected_values.to_float32(), 1e-3f);
}

TEST(MPSBackendTest, FusedBeamSearchTopKSupportsBeam5) {
  constexpr dim_t batch_size = 2;
  constexpr dim_t beam_size = 5;
  constexpr dim_t vocabulary_size = 509;
  constexpr dim_t k = 10;
  std::vector<float> logits_values(batch_size * beam_size * vocabulary_size, -20.0f);
  std::vector<float> beam_score_values(batch_size * beam_size);
  for (dim_t row = 0; row < batch_size * beam_size; ++row) {
    for (dim_t rank = 0; rank < 16; ++rank) {
      const dim_t column = (row * 37 + rank * 19) % vocabulary_size;
      logits_values[row * vocabulary_size + column]
        = 8.0f - static_cast<float>(rank) * 0.4f
          - static_cast<float>(row) * 0.031f;
    }
    beam_score_values[row] = static_cast<float>(row % beam_size) * -0.37f;
  }

  StorageView logits = StorageView({batch_size * beam_size, vocabulary_size}, logits_values)
                         .to_float16()
                         .to(Device::MPS);
  const StorageView beam_scores = StorageView({batch_size * beam_size}, beam_score_values)
                                    .to_float16()
                                    .to(Device::MPS);
  StorageView materialized(logits);
  ops::LogSoftMax()(materialized);
  primitives<Device::MPS>::add_depth_broadcast(
    beam_scores.data<float16_t>(),
    materialized.data<float16_t>(),
    beam_scores.size(),
    materialized.size());
  materialized.reshape({batch_size, beam_size * vocabulary_size});
  StorageView expected_values(DataType::FLOAT16, Device::MPS);
  StorageView expected_indices(DataType::INT32, Device::MPS);
  const ops::TopK topk(k);
  topk(materialized, expected_values, expected_indices);

  StorageView actual_values({batch_size, k}, DataType::FLOAT16, Device::MPS);
  StorageView actual_indices({batch_size, k}, DataType::INT32, Device::MPS);
  ASSERT_TRUE(mps::fused_beam_search_topk(
    DataType::FLOAT16,
    logits.data<float16_t>(),
    beam_scores.data<float16_t>(),
    actual_values.data<float16_t>(),
    actual_indices.data<int32_t>(),
    batch_size,
    beam_size,
    vocabulary_size,
    k));

  expect_storage_eq(actual_indices, expected_indices);
  expect_storage_eq(actual_values.to_float32(), expected_values.to_float32(), 1e-3f);
}

TEST(MPSBackendTest, FusedBeamSearchTopKWithExhaustedCandidates) {
  // Rows with fewer than k finite candidates must keep the masked value in the
  // exhausted slots (never a 0 pad) and a valid index, like the materialized
  // log-softmax + add + TopK sequence. A vocabulary smaller than the
  // threadgroup also leaves threads without any column.
  struct Case { dim_t beam_size; dim_t k; };
  constexpr dim_t batch_size = 2;
  const float neg_inf = -std::numeric_limits<float>::infinity();
  for (const dim_t vocabulary_size : {513, 100, 20}) {
    for (const Case c : {Case{4, 8}, Case{5, 10}, Case{8, 16}}) {
      for (const float masked : {neg_inf, -65504.f}) {
        SCOPED_TRACE(::testing::Message() << "vocabulary=" << vocabulary_size
                                          << ", beam=" << c.beam_size << ", k=" << c.k
                                          << ", masked=" << masked);
        std::vector<float> logits_values(batch_size * c.beam_size * vocabulary_size, masked);
        std::vector<float> beam_score_values(batch_size * c.beam_size);
        // Every row keeps a single finite token, so a batch has beam_size < k
        // finite candidates.
        for (dim_t row = 0; row < batch_size * c.beam_size; ++row) {
          logits_values[row * vocabulary_size + (7 + row) % vocabulary_size] = 2.0f - 0.1f * row;
          beam_score_values[row] = static_cast<float>(row % c.beam_size) * -0.37f;
        }

        StorageView logits = StorageView({batch_size * c.beam_size, vocabulary_size}, logits_values)
                               .to_float16()
                               .to(Device::MPS);
        const StorageView beam_scores = StorageView({batch_size * c.beam_size}, beam_score_values)
                                          .to_float16()
                                          .to(Device::MPS);
        StorageView materialized(logits);
        ops::LogSoftMax()(materialized);
        primitives<Device::MPS>::add_depth_broadcast(
          beam_scores.data<float16_t>(),
          materialized.data<float16_t>(),
          beam_scores.size(),
          materialized.size());
        materialized.reshape({batch_size, c.beam_size * vocabulary_size});
        StorageView expected_values(DataType::FLOAT16, Device::MPS);
        StorageView expected_indices(DataType::INT32, Device::MPS);
        const ops::TopK topk(c.k);
        topk(materialized, expected_values, expected_indices);

        StorageView actual_values({batch_size, c.k}, DataType::FLOAT16, Device::MPS);
        StorageView actual_indices({batch_size, c.k}, DataType::INT32, Device::MPS);
        ASSERT_TRUE(mps::fused_beam_search_topk(
          DataType::FLOAT16,
          logits.data<float16_t>(),
          beam_scores.data<float16_t>(),
          actual_values.data<float16_t>(),
          actual_indices.data<int32_t>(),
          batch_size,
          c.beam_size,
          vocabulary_size,
          c.k));

        const StorageView expected_v = expected_values.to_float32().to(Device::CPU);
        const StorageView actual_v = actual_values.to_float32().to(Device::CPU);
        const StorageView expected_i = expected_indices.to(Device::CPU);
        const StorageView actual_i = actual_indices.to(Device::CPU);
        for (dim_t offset = 0; offset < batch_size * c.k; ++offset) {
          SCOPED_TRACE(::testing::Message() << "batch=" << offset / c.k << ", rank=" << offset % c.k);
          const float expected = expected_v.at<float>(offset);
          if (std::isinf(expected))
            EXPECT_EQ(actual_v.at<float>(offset), expected);
          else
            EXPECT_NEAR(actual_v.at<float>(offset), expected, 1e-3f);
          // Do not prescribe the index of an exhausted slot, only that it is valid.
          if (expected > -65504.f)
            EXPECT_EQ(actual_i.at<int32_t>(offset), expected_i.at<int32_t>(offset));
          EXPECT_GE(actual_i.at<int32_t>(offset), 0);
          EXPECT_LT(actual_i.at<int32_t>(offset), c.beam_size * vocabulary_size);
        }
      }
    }
  }
}

TEST(MPSBackendTest, OneDimensionalDispatchRejectsOversizedGrid) {
  // Validate the wide-grid boundary without allocating multi-gigabyte tensors.
  const dim_t oversized = dim_t(UINT32_MAX) + 1;
  EXPECT_THROW(mps::rotary(DataType::FLOAT32, nullptr, nullptr, nullptr, nullptr,
                           1, oversized / 2, 2, 2, false), std::invalid_argument);
  EXPECT_THROW(mps::im2col_conv1d(DataType::FLOAT32, nullptr, nullptr,
                                  1, 1, oversized, 1, 1, 0, 1, oversized, 1,
                                  oversized, oversized), std::invalid_argument);
  const dim_t dims[] = {1, 2, oversized / 2, 1}, perm[] = {0, 2, 1, 3};
  EXPECT_THROW(mps::transpose_4d(DataType::FLOAT32, nullptr, dims, perm, nullptr),
               std::invalid_argument);
  // Individual GEMM dimensions/strides fit uint, but the batch span does not.
  // It must leave the tiled path before the wide dispatch rejects the grid.
  EXPECT_THROW(mps::gemm_batch_strided(DataType::BFLOAT16, false, false,
                                      2, 2, 1, 1.f, nullptr, 1, 2,
                                      nullptr, 2, 2, 0.f, nullptr, 2, 4,
                                      oversized / 4), std::invalid_argument);
}

TEST(MPSBackendTest, MatrixGemmOddRowStridesAndBatchGaps) {
  struct BatchGap { dim_t a, b, c; };
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (bool transpose_a : {false, true})
      for (bool transpose_b : {false, true})
        for (dim_t batch : {1, 3})
          for (dim_t m : {5, 33})
            for (dim_t n : {7, 35}) {
              constexpr dim_t k = 17;
              const dim_t ar = transpose_a ? k : m, ac = transpose_a ? m : k;
              const dim_t br = transpose_b ? n : k, bc = transpose_b ? k : n;
              const dim_t lda = ac + 2, ldb = bc + 2, ldc = n + 2;
              // Tight batches, element gaps, and whole-row gaps in every
              // matrix together or in just one operand/output.
              for (const BatchGap gap : {BatchGap{0, 0, 0}, {1, 1, 1},
                                         {lda, ldb, ldc}, {lda, 0, 0},
                                         {0, ldb, 0}, {0, 0, ldc}}) {
                const dim_t sa = ar * lda + gap.a;
                const dim_t sb = br * ldb + gap.b;
                const dim_t sc = m * ldc + gap.c;
                SCOPED_TRACE(::testing::Message() << "dtype=" << dtype_name(dtype)
                             << " trans_a=" << transpose_a << " trans_b=" << transpose_b
                             << " batch=" << batch << " m=" << m << " n=" << n
                             << " gaps=" << gap.a << ',' << gap.b << ',' << gap.c);
                StorageView a({batch * sa + 1}), b({batch * sb + 1}), c({batch * sc + 1});
                for (dim_t i = 0; i < a.size(); ++i) a.at<float>(i) = std::sin(float(i) * .09f);
                for (dim_t i = 0; i < b.size(); ++i) b.at<float>(i) = std::cos(float(i) * .07f);
                for (dim_t i = 0; i < c.size(); ++i) c.at<float>(i) = -.25f;
                a = a.to(dtype); b = b.to(dtype); c = c.to(dtype);
                const auto ah = a.to_float32(), bh = b.to_float32();
                a = a.to(Device::MPS); b = b.to(Device::MPS); c = c.to(Device::MPS);
                auto run = [&](auto* pointer) {
                  using T = typename std::remove_pointer<decltype(pointer)>::type;
                  primitives<Device::MPS>::gemm_batch_strided<T, T>(
                    transpose_a, transpose_b, m, n, k, .75f,
                    a.data<T>() + 1, lda, sa, b.data<T>() + 1, ldb, sb,
                    .5f, c.data<T>() + 1, ldc, sc, batch);
                };
                if (dtype == DataType::FLOAT32) run(static_cast<float*>(nullptr));
                else run(static_cast<float16_t*>(nullptr));
                const auto result = c.to_float32().to(Device::CPU);
                for (dim_t z = 0; z < batch; ++z) {
                  for (dim_t i = 0; i < m; ++i)
                    for (dim_t j = 0; j < ldc; ++j) {
                      double expected = -.25;
                      if (j < n) {
                        expected = -.125;
                        for (dim_t p = 0; p < k; ++p)
                          expected += .75 * ah.at<float>(1 + z * sa + (transpose_a ? p * lda + i : i * lda + p))
                            * bh.at<float>(1 + z * sb + (transpose_b ? j * ldb + p : p * ldb + j));
                      }
                      EXPECT_NEAR(result.at<float>(1 + z * sc + i * ldc + j), expected,
                                  dtype == DataType::FLOAT32 ? 3e-6 : 3e-3 + 2e-3 * std::abs(expected));
                    }
                  for (dim_t i = m * ldc; i < sc; ++i)
                    EXPECT_EQ(result.at<float>(1 + z * sc + i), -.25f);
                }
                EXPECT_EQ(result.at<float>(0), -.25f);
              }
            }
}

TEST(MPSBackendTest, TransposeMiddleDimensionsHandlesAlignmentAndTails) {
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
    for (dim_t depth : {7, 8, 132})
      for (dim_t offset : {0, 1}) {
        const dim_t dims[] = {2, 3, 5, depth}, perm[] = {0, 2, 1, 3};
        const dim_t size = 2 * 3 * 5 * depth;
        StorageView host({size + 2});
        for (dim_t i = 0; i < host.size(); ++i)
          host.at<float>(i) = float(i % 97 - 48) / 16;
        const auto input = host.to(dtype).to(Device::MPS);
        StorageView output({size + 2}, -123.f);
        output = output.to(dtype).to(Device::MPS);
        const size_t bytes = offset * input.item_size();
        mps::transpose_4d(dtype, static_cast<const char*>(input.buffer()) + bytes,
                          dims, perm, static_cast<char*>(output.buffer()) + bytes);
        const auto result = output.to_float32().to(Device::CPU);
        for (dim_t b = 0; b < 2; ++b)
          for (dim_t i = 0; i < 3; ++i)
            for (dim_t j = 0; j < 5; ++j)
              for (dim_t d = 0; d < depth; ++d)
                EXPECT_EQ(result.at<float>(offset + ((b * 5 + j) * 3 + i) * depth + d),
                          host.at<float>(offset + ((b * 3 + i) * 5 + j) * depth + d));
        if (offset)
          EXPECT_EQ(result.at<float>(0), -123.f);
        EXPECT_EQ(result.at<float>(offset + size), -123.f);
      }
}

TEST(MPSBackendTest, RotaryNarrowIndicesMatchScalarWithPartialDepth) {
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
    for (dim_t ndims : {6, 10})
      for (bool interleave : {false, true}) {
        StorageView input({2, 7, 10}), sin({7, ndims}), cos(sin.shape());
        for (dim_t i = 0; i < input.size(); ++i)
          input.at<float>(i) = float(i % 31 - 15) / 16;
        for (dim_t i = 0; i < sin.size(); ++i) {
          sin.at<float>(i) = std::sin(float(i) * .1f);
          cos.at<float>(i) = std::cos(float(i) * .1f);
        }
        input = input.to(dtype).to_float32();
        sin = sin.to(dtype).to_float32(); cos = cos.to(dtype).to_float32();
        StorageView expected(input.shape());
        for (dim_t b = 0; b < 2; ++b)
          for (dim_t t = 0; t < 7; ++t)
            for (dim_t d = 0; d < 10; ++d) {
              const dim_t at = (b * 7 + t) * 10 + d;
              float value = input.at<float>(at);
              if (d < ndims) {
                const bool first = interleave ? d % 2 == 0 : d < ndims / 2;
                const dim_t pair = d + (first ? 1 : -1) * (interleave ? 1 : ndims / 2);
                value = value * cos.at<float>(t * ndims + d)
                  + (first ? -1.f : 1.f) * input.at<float>((b * 7 + t) * 10 + pair)
                    * sin.at<float>(t * ndims + d);
              }
              expected.at<float>(at) = value;
            }
        const auto x = input.to(dtype).to(Device::MPS), s = sin.to(dtype).to(Device::MPS),
          c = cos.to(dtype).to(Device::MPS);
        StorageView output(input.shape(), dtype, Device::MPS);
        mps::rotary(dtype, x.buffer(), s.buffer(), c.buffer(), output.buffer(),
                    2, 7, ndims, 10, interleave);
        expect_storage_eq(output.to_float32(), expected,
                          dtype == DataType::FLOAT32 ? 3e-7f
                          : dtype == DataType::FLOAT16 ? 2e-3f : 1e-2f);
      }
}

TEST(MPSBackendTest, Im2ColNarrowIndicesPreserveGroupsAndPaddedStrides) {
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
    for (dim_t stride : {1, 2})
      for (dim_t dilation : {1, 3}) {
        constexpr dim_t length = 7, groups = 2, channels = 3, kernel = 3;
        const dim_t padding = dilation, k = channels * kernel;
        const dim_t time = (length + 2 * padding - dilation * (kernel - 1) - 1) / stride + 1;
        const dim_t group_stride = channels * length + 3, batch_stride = groups * group_stride + 5;
        StorageView host({2 * batch_stride});
        for (dim_t i = 0; i < host.size(); ++i)
          host.at<float>(i) = float(i % 31 - 15) / 16;
        const auto input = host.to(dtype).to(Device::MPS);
        StorageView output({2 * groups * time * k}, dtype, Device::MPS);
        mps::im2col_conv1d(dtype, input.buffer(), output.buffer(), 2, groups,
                           length, kernel, stride, padding, dilation, time, k,
                           batch_stride, group_stride);
        const auto actual = output.to_float32().to(Device::CPU);
        for (dim_t b = 0; b < 2; ++b)
          for (dim_t g = 0; g < groups; ++g)
            for (dim_t t = 0; t < time; ++t)
              for (dim_t c = 0; c < channels; ++c)
                for (dim_t w = 0; w < kernel; ++w) {
                  const dim_t pos = t * stride - padding + w * dilation;
                  const float expected = pos < 0 || pos >= length ? 0
                    : host.at<float>(b * batch_stride + g * group_stride + c * length + pos);
                  EXPECT_EQ(actual.at<float>(((b * groups + g) * time + t) * k + c * kernel + w),
                            expected);
                }
      }
}

TEST(MPSBackendTest, BatchedDecodeGemmBroadcastAndInteriorOffsets) {
  constexpr dim_t batch_size = 2;
  constexpr dim_t k = 17;
  constexpr dim_t n = 11;
  std::vector<float> a_values(k + 1, 0);
  std::vector<float> b_values(batch_size * n * k + 2, 0);
  for (dim_t p = 0; p < k; ++p)
    a_values[1 + p] = static_cast<float>(p - 4) * 0.04f;
  for (dim_t i = 0; i < batch_size * n * k; ++i)
    b_values[2 + i] = std::cos(static_cast<float>(i) * 0.09f);

  const StorageView a = StorageView({k + 1}, a_values).to_float16().to(Device::MPS);
  const StorageView b = StorageView({batch_size * n * k + 2}, b_values)
                          .to_float16()
                          .to(Device::MPS);
  StorageView c({batch_size * n + 1}, float16_t(0), Device::MPS);

  primitives<Device::MPS>::gemm_batch_strided<float16_t, float16_t>(
    false, true,
    1, n, k,
    1,
    a.data<float16_t>() + 1, k, 0,
    b.data<float16_t>() + 2, k, n * k,
    0,
    c.data<float16_t>() + 1, n, n,
    batch_size);

  const std::vector<float> output = c.to_float32().to_vector<float>();
  for (dim_t batch = 0; batch < batch_size; ++batch) {
    for (dim_t column = 0; column < n; ++column) {
      float expected = 0;
      for (dim_t p = 0; p < k; ++p)
        expected += a_values[1 + p] * b_values[2 + batch * n * k + column * k + p];
      EXPECT_NEAR(output[1 + batch * n + column], expected, 3e-2f);
    }
  }
}

TEST(MPSBackendTest, TiledAttentionMatchesScalarSoftmaxAcrossTailsAndMasks) {
  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (dim_t depth : {7, 64, 128})
      if (!mps::supports_tiled_attention(dtype, depth))
        GTEST_SKIP() << "Tiled attention requires Apple GPU family 7 and a 32-lane, "
                       "128-thread simdgroup-matrix pipeline";

  for (DataType dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (dim_t depth : {7, 64, 128})
      for (dim_t queries : {33, 65}) {
        const dim_t keys = queries == 33 ? 37 : 178;
        StorageView q({2, 1, queries, depth}), k({2, 1, keys, depth}), v(k.shape());
        for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f) * .3f;
        for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .024f) * 1.5f;
        for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .009f) * .2f;
        for (dim_t d = 0; d < depth; ++d) q.at<float>(depth + d) = 300.f;
        q = q.to(dtype).to_float32(); k = k.to(dtype).to_float32(); v = v.to(dtype).to_float32();
        StorageView lengths({2, 1, queries}, DataType::INT32), expected(q.shape());
        const float scale = 1.f / std::sqrt(float(depth));
        for (dim_t b = 0; b < 2; ++b)
          for (dim_t row = 0; row < queries; ++row) {
            const dim_t limit = row % 7 == 0 ? 0 : (b == 0 ? keys : std::min(keys, row + 1));
            lengths.at<int32_t>(b * queries + row) = int32_t(limit);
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
            for (double& value : weights) { value = std::exp(value - maximum); sum += value; }
            for (dim_t d = 0; d < depth; ++d) {
              double value = 0;
              for (dim_t key = 0; key < limit; ++key)
                value += weights[key] / sum * v.at<float>((b * keys + key) * depth + d);
              expected.at<float>((b * queries + row) * depth + d) = float(value);
            }
          }
        StorageView output(dtype, Device::MPS);
        const auto qgpu = q.to(dtype).to(Device::MPS), kgpu = k.to(dtype).to(Device::MPS),
          vgpu = v.to(dtype).to(Device::MPS), lgpu = lengths.to(Device::MPS);
        // Qualify the kernel independently of the operator's performance gate.
        output.resize_as(qgpu);
        ASSERT_TRUE(mps::tiled_attention(dtype, qgpu.buffer(), kgpu.buffer(), vgpu.buffer(),
          lgpu.data<int32_t>(), output.buffer(), 2, queries, keys, depth, scale));
        const auto actual = output.to_float32().to(Device::CPU);
        for (dim_t i = 0; i < expected.size(); ++i) {
          // The deliberately large row has ~thousands-valued scores: FP32
          // dot-product rounding is amplified versus the double oracle there.
          const float tolerance = dtype == DataType::FLOAT16 ? 3e-4f
            : ((i / depth) % queries == 1 ? 1e-4f : 2e-6f);
          EXPECT_NEAR(actual.at<float>(i), expected.at<float>(i), tolerance);
        }
        EXPECT_FALSE(mps::tiled_attention(dtype, qgpu.buffer(), kgpu.buffer(), vgpu.buffer(),
          nullptr, const_cast<void*>(kgpu.buffer()), 2, queries, keys, depth, scale));
      }
}

TEST(MPSBackendTest, TiledAttentionDispatchAndBufferSafety) {
  StorageView q({1, 4, 32, 64}, float16_t(.1f), Device::MPS), k(q), v(q);
  StorageView output({1}, float16_t(.7f), Device::MPS);
  StorageView wrong_shape({128}, int32_t(32), Device::MPS);
  StorageView null_mask({1, 4, 32}, static_cast<int32_t*>(nullptr), Device::MPS);
  StorageView cpu_mask({1, 4, 32}, int32_t(32));
  const ops::FusedAttention attention(true);
  const auto* original = output.buffer();
  for (const auto* mask : {&wrong_shape, &null_mask, &cpu_mask}) {
    EXPECT_FALSE(attention(q, k, v, mask, .125f, false, output));
    EXPECT_EQ(output.buffer(), original);
    EXPECT_EQ(output.shape(), Shape({1}));
  }
  for (int input : {0, 1, 2}) {
    StorageView alias(q.shape(), output.data<float16_t>(), Device::MPS);
    StorageView mask({1, 4, 32}, reinterpret_cast<int32_t*>(output.buffer()), Device::MPS);
    EXPECT_FALSE(attention(q, input == 0 ? alias : k, input == 1 ? alias : v,
                           input == 2 ? &mask : nullptr, .125f, false, output));
    EXPECT_EQ(output.buffer(), original);
    EXPECT_EQ(output.shape(), Shape({1}));
  }
  auto fp32 = q.to_float32();
  StorageView fp32_output(DataType::FLOAT32, Device::MPS);
  EXPECT_FALSE(attention(fp32, fp32, fp32, nullptr, .125f, false, fp32_output));
  StorageView long_q({1, 4, 1500, 64}, float16_t(.1f), Device::MPS);
  EXPECT_FALSE(attention(long_q, long_q, long_q, nullptr, .125f, false, output));
  if (!mps::supports_tiled_attention(DataType::FLOAT16, 64))
    GTEST_SKIP() << "Tiled matrix pipeline unavailable";
  ASSERT_TRUE(attention(q, k, v, nullptr, .125f, false, output));
  expect_storage_eq(output.to_float32(), v.to_float32(), 1e-3f);
  auto in_place = q;
  ASSERT_TRUE(attention(in_place, k, v, nullptr, .125f, false, in_place));
  expect_storage_eq(in_place, output, 0);
}

TEST(MPSBackendTest, TiledAttentionRejectsUnsupportedParameters) {
  StorageView q({1, 1, 2, 130}, .1f, Device::MPS), output(Device::MPS);
  EXPECT_FALSE(ops::FusedAttention(true)(q, q, q, nullptr, 1.f, false, output));
  for (dim_t depth : {0, 129}) {
    EXPECT_FALSE(mps::supports_tiled_attention(DataType::FLOAT32, depth));
    EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
      nullptr, output.buffer(), 1, 2, 2, depth, 1.f));
  }
  EXPECT_FALSE(mps::supports_tiled_attention(DataType::BFLOAT16, 64));
  EXPECT_FALSE(mps::tiled_attention(DataType::BFLOAT16, q.buffer(), q.buffer(), q.buffer(),
    nullptr, output.buffer(), 1, 2, 2, 64, 1.f));
  EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
    nullptr, output.buffer(), 1, 4097, 2, 64, 1.f));
  EXPECT_FALSE(mps::tiled_attention(DataType::FLOAT32, q.buffer(), q.buffer(), q.buffer(),
    nullptr, output.buffer(), 1, 2, 2, 64, std::numeric_limits<float>::infinity()));
}

TEST(MPSBackendTest, FusedAttentionFloat16MatchesMaterializedPath) {
  constexpr dim_t batch_size = 2;
  constexpr dim_t query_length = 4;
  constexpr dim_t key_length = 7;
  constexpr dim_t depth = 12;

  std::vector<float> query_values(batch_size * query_length * depth);
  std::vector<float> key_values(batch_size * key_length * depth);
  std::vector<float> value_values(batch_size * key_length * depth);
  for (size_t i = 0; i < query_values.size(); ++i)
    query_values[i] = std::sin(static_cast<float>(i) * 0.07f);
  for (size_t i = 0; i < key_values.size(); ++i) {
    key_values[i] = std::cos(static_cast<float>(i) * 0.05f);
    value_values[i] = std::sin(static_cast<float>(i) * 0.11f);
  }

  const StorageView queries = StorageView({batch_size, query_length, depth}, query_values)
                                .to_float16()
                                .to(Device::MPS);
  const StorageView keys = StorageView({batch_size, key_length, depth}, key_values)
                             .to_float16()
                             .to(Device::MPS);
  const StorageView values = StorageView({batch_size, key_length, depth}, value_values)
                               .to_float16()
                               .to(Device::MPS);
  const StorageView lengths({batch_size * query_length},
                            std::vector<int32_t>{7, 6, 5, 4, 3, 7, 2, 1},
                            Device::MPS);

  constexpr float scale = 0.25f;
  StorageView scores(DataType::FLOAT16, Device::MPS);
  ops::MatMul(false, true, scale)(queries, keys, scores);
  StorageView probabilities(DataType::FLOAT16, Device::MPS);
  ops::SoftMax()(scores, lengths, probabilities);
  StorageView expected(DataType::FLOAT16, Device::MPS);
  ops::MatMul()(probabilities, values, expected);

  StorageView actual({batch_size, query_length, depth},
                     DataType::FLOAT16,
                     Device::MPS);
  ASSERT_TRUE(mps::fused_attention(DataType::FLOAT16,
                                   queries.data<float16_t>(),
                                   keys.data<float16_t>(),
                                   values.data<float16_t>(),
                                   lengths.data<int32_t>(),
                                   actual.data<float16_t>(),
                                   batch_size,
                                   query_length,
                                   key_length,
                                   depth,
                                   scale));

  expect_storage_eq(actual.to_float32(), expected.to_float32(), 2e-2f);
}

TEST(MPSBackendTest, SupportsBF16AndINT8Gemm) {
  const StorageView fp32({1, 4}, std::vector<float>{1, 2, 3, 4});
  const StorageView bf16 = fp32.to(DataType::BFLOAT16).to(Device::MPS);
  StorageView bf16_output(DataType::BFLOAT16, Device::MPS);
  ops::Gemm(1, 0, false, true)(bf16, bf16, bf16_output);
  expect_storage_eq(bf16_output.to_float32(), StorageView({1, 1}, std::vector<float>{30}), 0.1f);

  const StorageView int8_input({1, 4}, std::vector<int8_t>{1, 2, 3, 4}, Device::MPS);
  StorageView int8_output(DataType::INT32, Device::MPS);
  ops::Gemm(1, 0, false, true)(int8_input, int8_input, int8_output);
  expect_storage_eq(int8_output.to(Device::CPU),
                    StorageView({1, 1}, std::vector<int32_t>{30}));
}

TEST(MPSBackendTest, AutoComputeTypePrefersFloat16) {
  EXPECT_EQ(resolve_compute_type(ComputeType::AUTO,
                                 ComputeType::FLOAT32,
                                 Device::MPS,
                                 0),
            ComputeType::FLOAT16);
}

TEST(MPSBackendTest, Int8ComputeTypesPreferFloat16Execution) {
  EXPECT_EQ(resolve_compute_type(ComputeType::INT8,
                                 ComputeType::FLOAT32,
                                 Device::MPS,
                                 0),
            ComputeType::FLOAT16);
  EXPECT_EQ(resolve_compute_type(ComputeType::INT8_FLOAT16,
                                 ComputeType::INT8_FLOAT16,
                                 Device::MPS,
                                 0),
            ComputeType::FLOAT16);
}

TEST(MPSBackendTest, GumbelMaxBF16ProducesValidUniqueIndices) {
  const StorageView input = StorageView({2, 7}, 0.f)
                              .to(DataType::BFLOAT16)
                              .to(Device::MPS);
  StorageView indices(DataType::INT32, Device::MPS);
  ops::GumbelMax(3)(input, indices);

  EXPECT_EQ(indices.shape(), Shape({2, 3}));
  const std::vector<int32_t> result = indices.to_vector<int32_t>();
  for (dim_t row = 0; row < 2; ++row) {
    std::set<int32_t> unique;
    for (dim_t sample = 0; sample < 3; ++sample) {
      const int32_t index = result[row * 3 + sample];
      EXPECT_GE(index, 0);
      EXPECT_LT(index, 7);
      unique.insert(index);
    }
    EXPECT_EQ(unique.size(), 3);
  }
}
#endif

namespace {

void expect_snake_reference(const StorageView& x, const StorageView& alpha,
                            const StorageView& y) {
  ASSERT_EQ(y.shape(), x.shape());
  for (dim_t i = 0; i < x.size(); ++i) {
    const double a = alpha.data<float>()[(i / x.dim(2)) % x.dim(1)];
    const double value = x.data<float>()[i];
    const double expected = value + std::pow(std::sin(a * value), 2) / (a + 1e-9);
    EXPECT_NEAR(y.data<float>()[i], expected, 2e-6) << "index=" << i;
  }
}
}

TEST_P(OpDeviceTest, AudioOnlyEmbeddingMatchesHybridAudioSum) {
  const auto device = GetParam();
  StorageView ids({2, 3, 7}, DataType::INT32), weights({15, 35});
  for (dim_t i = 0; i < ids.size(); ++i) ids.at<int32_t>(i) = int32_t(i % 5);
  for (dim_t i = 0; i < weights.size(); ++i) weights.at<float>(i) = std::sin(float(i) * .17f);
  StorageView mask({2, 7}, int32_t(1), device), text({1, 35}, 0.f, device);
  StorageView expected(DataType::FLOAT32, device), actual(DataType::FLOAT32, device);
  const auto input = ids.to(device), audio = weights.to(device);
  ops::AudioEmbedding()(input, mask, text, audio, expected);
  ops::AudioEmbedding()(input, audio, actual);
  expect_storage_eq(actual, expected, 0);
  EXPECT_EQ(actual.shape(), (Shape{2, 7, 35}));
}

TEST_P(OpDeviceTest, OmniVoiceNoiseUsesRequestSeedAndLogicalTargetPosition) {
  const auto device = GetParam();
  constexpr dim_t books = 3, length = 11, start = 4, vocab = 8;
  for (int32_t seed : {17, -1}) {
    const auto run = [&](dim_t batch, dim_t time, dim_t item) {
      StorageView logits({2 * batch, books, time, vocab}, 0.f);
      StorageView metadata({batch, 4}, int32_t(0));
      for (dim_t b = 0; b < batch; ++b) {
        metadata.at<int32_t>(4*b) = start;
        metadata.at<int32_t>(4*b+1) = length;
        metadata.at<int32_t>(4*b+2) = b == item ? 7 : 0;
        metadata.at<int32_t>(4*b+3) = seed;
      }
      for (dim_t c = 0; c < books; ++c)
        for (dim_t t = 0; t < length; ++t) {
          const dim_t prediction = (c*length+t) % (vocab-1);
          logits.at<float>(((item*books+c)*time+start+t)*vocab+prediction) = 1.f;
          logits.at<float>((((item+batch)*books+c)*time+t)*vocab+prediction) = 1.f;
        }
      StorageView ids({2*batch, books, time}, int32_t(vocab-1), device);
      StorageView status({1}, int32_t(0), device);
      ops::OmniVoiceUnmask(vocab-1, 2.f, 0.f, 5.f, 3)(
        logits.to(device), metadata.to(device), ids, status);
      expect_storage_eq(status, StorageView({1}, int32_t(0)));
      const auto host = ids.to(Device::CPU);
      std::vector<int32_t> result;
      for (dim_t c = 0; c < books; ++c)
        for (dim_t t = 0; t < length; ++t) {
          const auto token = host.at<int32_t>((item*books+c)*time+start+t);
          EXPECT_EQ(token, host.at<int32_t>(((item+batch)*books+c)*time+t));
          result.push_back(token);
        }
      return result;
    };
    const auto expected = run(1, start+length, 0);
    EXPECT_EQ(run(1, start+length+10, 0), expected);
    EXPECT_EQ(run(3, start+length+10, 2), expected);
  }
}

TEST_P(OpDeviceTest, OmniVoiceUnmaskMatchesCpuAcrossSortSizesAndTies) {
  const auto device = GetParam();
  for (dim_t time : {1, 11, 178, 1501})
    for (bool ties : {false, true}) {
      const dim_t books = time == 1 ? 1 : 3;
      StorageView logits({4, books, time, 37}, ties ? 0.f : -4.f);
      if (!ties)
        for (dim_t row = 0; row < 4 * books * time; ++row)
          logits.at<float>(row * 37 + (row * 7) % 36) = 3.f + float(row % 29) * .03f;
      StorageView metadata({2, 4}, std::vector<int32_t>{0, int32_t(time), 1, 17,
        0, int32_t(time), int32_t(books * time), 23});
      StorageView expected({4, books, time}, int32_t(36)), expected_status({1}, int32_t(0));
      const ops::OmniVoiceUnmask op(36, 2.f, ties ? 0.f : 5.f, ties ? 0.f : 5.f, 3);
      op(logits, metadata, expected, expected_status);
      StorageView ids({4, books, time}, int32_t(36), device), status({1}, int32_t(0), device);
      op(logits.to(device), metadata.to(device), ids, status);
      expect_storage_eq(ids, expected);
      expect_storage_eq(status, expected_status);
    }
}

TEST_P(OpDeviceTest, OmniVoiceUnmaskRejectsInvalidMetadataBeforeUpdatingTokens) {
  const auto device = GetParam();
  const StorageView logits({4, 2, 3, 5}, 0.f, device);
  const StorageView expected({4, 2, 3}, int32_t(4));
  StorageView ids = expected.to(device), status({1}, int32_t(0), device);
  const ops::OmniVoiceUnmask op(4, 0.f, 0.f, 0.f, 0);
  const std::vector<std::vector<int32_t>> invalid_rows{
    {-1, 1, 0}, {0, 0, 0}, {0, -1, 0}, {4, 1, 0}, {2, 2, 0},
    {0, 1, -1}, {0, 1, 3}, {std::numeric_limits<int32_t>::max(), 1, 0},
    {1, std::numeric_limits<int32_t>::max(), 0},
    {0, 1, std::numeric_limits<int32_t>::max()}
  };
  const auto metadata_devices = device == Device::CPU
    ? std::vector<Device>{Device::CPU} : std::vector<Device>{Device::CPU, device};
  for (const auto metadata_device : metadata_devices)
    for (const auto& row : invalid_rows) {
      // A valid first row must remain untouched when a later row is invalid.
      const StorageView metadata({2, 4}, std::vector<int32_t>{0, 3, 6, 17,
                                                            row[0], row[1], row[2], -1});
      EXPECT_THROW(op(logits, metadata.to(metadata_device), ids, status), std::invalid_argument);
      expect_storage_eq(ids, expected);
      expect_storage_eq(status, StorageView({1}, int32_t(0)));
    }
}

TEST_P(OpDeviceTest, OmniVoiceUnmaskAcceptsBoundaryMetadataOnHostOrDevice) {
  const auto device = GetParam();
  const StorageView logits({4, 2, 3, 5}, 0.f, device);
  const StorageView host_metadata({2, 4}, std::vector<int32_t>{0, 3, 0, -1, 2, 1, 2, 17});
  StorageView expected({4, 2, 3}, int32_t(4));
  for (dim_t c = 0; c < 2; ++c) {
    expected.at<int32_t>({1, c, 2}) = 0;
    expected.at<int32_t>({3, c, 0}) = 0;
  }
  const ops::OmniVoiceUnmask op(4, 0.f, 0.f, 0.f, 0);
  for (const auto metadata_device : {Device::CPU, device}) {
    StorageView ids({4, 2, 3}, int32_t(4), device), status({1}, int32_t(0), device);
    op(logits, host_metadata.to(metadata_device), ids, status);
    expect_storage_eq(ids, expected);
    expect_storage_eq(status, StorageView({1}, int32_t(0)));
  }
}

TEST_P(OpDeviceTest, OmniVoiceUnmaskReportsNonFiniteLogits) {
  const auto device = GetParam();
  for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                        std::numeric_limits<float>::infinity()}) {
    StorageView logits({2, 1, 3, 5}, 0.f);
    logits.data<float>()[1 * 5 + 2] = invalid;
    StorageView metadata({1, 4}, std::vector<int32_t>{1, 2, 2, 17}, device);
    StorageView ids({2, 1, 3}, int32_t(4), device);
    StorageView status({1}, int32_t(0), device);
    ops::OmniVoiceUnmask(4, 2.f, 5.f, 5.f, 0)(logits.to(device), metadata, ids, status);
    expect_storage_eq(status, StorageView({1}, int32_t(1)));
  }
  // Unconditional logits are unused when guidance is disabled.
  StorageView logits({2, 1, 3, 5}, 0.f);
  logits.data<float>()[3 * 5 + 2] = std::numeric_limits<float>::quiet_NaN();
  StorageView metadata({1, 4}, std::vector<int32_t>{1, 2, 2, 17}, device);
  StorageView ids({2, 1, 3}, int32_t(4), device), status({1}, int32_t(0), device);
  ops::OmniVoiceUnmask(4, 0.f, 5.f, 0.f, 0)(logits.to(device), metadata, ids, status);
  expect_storage_eq(status, StorageView({1}, int32_t(0)));
}

TEST(OpTest, SnakeAnalyticalAndChannelBroadcast) {
  const float pi = std::acos(-1.f);
  StorageView x({2, 2, 2}, std::vector<float>{0, pi / 2, 0, pi / 4, -pi / 2, pi, -pi / 4, pi / 2});
  StorageView alpha({2}, std::vector<float>{1, 2});
  StorageView y;
  ops::Snake()(x, alpha, y);
  const std::vector<float> expected{0,  pi / 2 + 1,    0,     pi / 4 + .5f, -pi / 2 + 1,
                                    pi, -pi / 4 + .5f, pi / 2};
  ASSERT_EQ(y.shape(), x.shape());
  for (dim_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(y.data<float>()[i], expected[i], 1e-6);
}

TEST(OpTest, SnakeIndependentDoublePrecisionEquation) {
  StorageView x({2, 3, 11}, DataType::FLOAT32);
  for (dim_t i = 0; i < x.size(); ++i)
    x.data<float>()[i] = float(i - 30) / 9;
  StorageView alpha({1, 3, 1}, std::vector<float>{.25f, -1.5f, 3.f});
  StorageView y;
  ops::Snake()(x, alpha, y);
  expect_snake_reference(x, alpha, y);
}

TEST(OpTest, SnakeZeroAndTinyAlpha) {
  StorageView x({1, 2, 2}, std::vector<float>{-2, 3, 1, -1});
  StorageView alpha({2}, std::vector<float>{0, 1e-9f});
  StorageView y;
  ops::Snake()(x, alpha, y);
  expect_storage_eq(y, x);
}

TEST(OpTest, SnakeParallelChannelBoundaries) {
  StorageView x({2, 3, 10001}, DataType::FLOAT32);
  StorageView alpha({3}, std::vector<float>{.125f, 1.f, 2.5f});
  for (dim_t i = 0; i < x.size(); ++i)
    x.data<float>()[i] = float(i % 73 - 36) / 13;
  StorageView y;
  ops::Snake()(x, alpha, y);
  expect_snake_reference(x, alpha, y);
}

static void expect_pad1d(Device device, const StorageView& x, dim_t left, dim_t right,
                         const StorageView& expected) {
  StorageView y(DataType::FLOAT32, device);
  ops::Pad1D(left, right)(x.to(device), y);
  expect_storage_eq(y, expected);
}

TEST_P(OpDeviceTest, Pad1DReflect) {
  const Device device = GetParam();
  StorageView x({2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
  StorageView expected({2, 7}, std::vector<float>{3, 2, 1, 2, 3, 4, 3,
                                                  7, 6, 5, 6, 7, 8, 7});
  expect_pad1d(device, x, 2, 1, expected);
}

TEST_P(OpDeviceTest, Pad1DReflectChannels) {
  const Device device = GetParam();
  StorageView x({1, 2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
  StorageView expected({1, 2, 7}, std::vector<float>{3, 2, 1, 2, 3, 2, 1,
                                                     6, 5, 4, 5, 6, 5, 4});
  expect_pad1d(device, x, 2, 2, expected);
}

TEST_P(OpDeviceTest, Pad1DReflectSileroShape) {
  const Device device = GetParam();
  StorageView x({1, 576}, DataType::FLOAT32);
  for (dim_t i = 0; i < x.size(); ++i)
    x.data<float>()[i] = float(i);
  StorageView y(DataType::FLOAT32, device);
  ops::Pad1D(128, 128)(x.to(device), y);
  ASSERT_EQ(y.shape(), (Shape{1, 832}));
  const StorageView host = y.to(Device::CPU);
  const float* out = host.data<float>();
  EXPECT_EQ(out[0], 128.f);
  EXPECT_EQ(out[127], 1.f);
  EXPECT_EQ(out[128], 0.f);
  EXPECT_EQ(out[703], 575.f);
  EXPECT_EQ(out[704], 574.f);
  EXPECT_EQ(out[831], 447.f);
}

TEST(OpTest, SnakeEmptyTime) {
  StorageView x({1, 2, 0}, DataType::FLOAT32);
  StorageView alpha({2}, std::vector<float>{1, 2});
  StorageView y;
  ops::Snake()(x, alpha, y);
  EXPECT_EQ(y.shape(), x.shape());
  EXPECT_TRUE(y.empty());
}

TEST(OpTest, SnakeInvalidShapeAndDtype) {
  StorageView x({1, 2, 3}, 1.f);
  StorageView alpha({3}, 1.f);
  StorageView y;
  EXPECT_THROW(ops::Snake()(x, alpha, y), std::invalid_argument);
  StorageView wrong_rank({2, 3}, 1.f);
  EXPECT_THROW(ops::Snake()(wrong_rank, alpha, y), std::invalid_argument);
  StorageView valid_alpha({2}, 1.f);
  StorageView integers({1, 2, 3}, int32_t(1));
  EXPECT_THROW(ops::Snake()(integers, valid_alpha, y), std::invalid_argument);
}

TEST(OpTest, SnakeRejectsAliasingIncludingClearedOutput) {
  StorageView x({1, 1, 3}, 1.f);
  StorageView alpha({1}, 1.f);
  EXPECT_THROW(ops::Snake()(x, alpha, x), std::invalid_argument);
  EXPECT_THROW(ops::Snake()(x, alpha, alpha), std::invalid_argument);
  StorageView y({8}, 0.f);
  StorageView view({1, 1, 3}, y.data<float>() + 2);
  y.clear();
  EXPECT_THROW(ops::Snake()(view, alpha, y), std::invalid_argument);
}

TEST_P(OpDeviceTest, Pad1DReflectMatchesCpu) {
  const Device device = GetParam();
  // Many rows, so that the work is split across threads/blocks.
  StorageView x({4, 3, 576}, DataType::FLOAT32);
  for (dim_t i = 0; i < x.size(); ++i)
    x.data<float>()[i] = float(i % 97 - 48) / 7;
  StorageView expected, actual(DataType::FLOAT32, device);
  ops::Pad1D(128, 100)(x, expected);
  ASSERT_EQ(expected.shape(), (Shape{4, 3, 804}));
  ops::Pad1D(128, 100)(x.to(device), actual);
  expect_storage_eq(actual, expected);
}

TEST_P(OpDeviceTest, LSTMCell) {
  const Device device = GetParam();
  if (device == Device::MPS)
    GTEST_SKIP() << "LSTMCell is not implemented for MPS.";
  // batch=1, input_size=2, hidden_size=2. Expected values computed with the
  // reference formulas (gate order i, f, g, o).
  StorageView x({1, 2}, std::vector<float>{1.f, -0.5f});
  StorageView h_prev({1, 2}, std::vector<float>{0.2f, -0.1f});
  StorageView c_prev({1, 2}, std::vector<float>{0.3f, 0.4f});
  StorageView w_ih({8, 2}, std::vector<float>{0.1f, 0.05f, 0.2f, 0.15f, 0.3f, 0.25f, 0.4f, 0.35f,
                                              0.5f, 0.45f, 0.6f, 0.55f, 0.7f, 0.65f, 0.8f, 0.75f});
  StorageView w_hh({8, 2}, std::vector<float>{-0.06f, -0.03f, -0.04f, -0.01f, -0.02f, 0.01f, 0.f, 0.03f,
                                              0.02f, 0.05f, 0.04f, 0.07f, 0.06f, 0.09f, 0.08f, 0.11f});
  StorageView b_ih({8}, std::vector<float>{0.f, 0.01f, 0.02f, 0.03f, 0.04f, 0.05f, 0.06f, 0.07f});
  StorageView b_hh({8}, std::vector<float>{0.f, -0.02f, -0.04f, -0.06f, -0.08f, -0.1f, -0.12f, -0.14f});
  StorageView h(DataType::FLOAT32, device), c(DataType::FLOAT32, device);
  ops::LSTMCell()(x.to(device), h_prev.to(device), c_prev.to(device), w_ih.to(device),
                  w_hh.to(device), b_ih.to(device), b_hh.to(device), h, c);

  StorageView expected_h({1, 2}, std::vector<float>{0.15792993f, 0.20386474f});
  StorageView expected_c({1, 2}, std::vector<float>{0.27992989f, 0.36100203f});
  expect_storage_eq(h, expected_h, 1e-5f);
  expect_storage_eq(c, expected_c, 1e-5f);
}

TEST(OpTest, LSTMCellRejectsInvalidShapesBeforeResize) {
  StorageView x({1, 3}, 0.f), state({1, 2}, 0.f);
  StorageView wi({8, 3}, 0.f), wh({8, 2}, 0.f), bias({8}, 0.f);
  StorageView h({1}, 1.f), c({1}, 2.f);
  const ops::LSTMCell cell;
  StorageView flat({3}, 0.f), short_state({1, 1}, 0.f), short_bias({7}, 0.f);
  StorageView short_wi({7, 3}, 0.f), short_wh({7, 2}, 0.f);
  EXPECT_THROW(cell(flat, state, state, wi, wh, bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, flat, state, wi, wh, bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, state, short_state, wi, wh, bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, state, state, short_wi, wh, bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, state, state, wi, short_wh, bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, state, state, wi, wh, short_bias, bias, h, c), std::invalid_argument);
  EXPECT_THROW(cell(x, state, state, wi, wh, bias, short_bias, h, c), std::invalid_argument);
  EXPECT_EQ(h.shape(), Shape{1});
  EXPECT_EQ(c.shape(), Shape{1});
}

TEST(OpTest, LSTMCellRejectsUnsafeOverlap) {
  StorageView x({1, 2}, 0.f), hp({1, 2}, 0.f), cp({1, 2}, 0.f);
  StorageView w({8, 2}, 0.f), bias({8}, 0.f), h, c;
  auto reject = [&](StorageView& out_h, StorageView& out_c) {
    EXPECT_THROW(ops::LSTMCell()(x, hp, cp, w, w, bias, bias, out_h, out_c),
                 std::invalid_argument);
  };
  reject(h, h);
  reject(x, c);
  reject(h, w);
  reject(bias, c);
  reject(cp, c);
  reject(h, hp);

  StorageView storage({3}, 0.f), shifted;
  h.view(storage.data<float>(), {1, 2});
  shifted.view(storage.data<float>() + 1, {1, 2});
  reject(h, shifted);
  hp.view(storage.data<float>(), {1, 2});
  reject(shifted, c);
}

TEST_P(OpDeviceTest, LSTMCellMatchesReference) {
  const Device device = GetParam();
  if (device == Device::MPS)
    GTEST_SKIP() << "LSTMCell is not implemented for MPS.";
  auto fill = [](StorageView& v, int seed) {
    for (dim_t i = 0; i < v.size(); ++i)
      v.data<float>()[i] = float((i * 7 + seed * 13) % 41 - 20) / 100;
  };
  // Batches 1-2 use the fused GPU kernel, 3 and 40 the GEMM path.
  for (dim_t batch : {1, 2, 3, 40}) {
    const dim_t input = 33, hidden = 70;
    StorageView x({batch, input}), h_prev({batch, hidden}), c_prev({batch, hidden});
    StorageView w_ih({4 * hidden, input}), w_hh({4 * hidden, hidden});
    StorageView b_ih(Shape{4 * hidden}), b_hh(Shape{4 * hidden});
    fill(x, 1); fill(h_prev, 2); fill(c_prev, 3);
    fill(w_ih, 4); fill(w_hh, 5); fill(b_ih, 6); fill(b_hh, 7);

    // Straightforward double-precision reference (gate order i, f, g, o).
    StorageView expected_h({batch, hidden}), expected_c({batch, hidden});
    auto sigmoid = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (dim_t b = 0; b < batch; ++b) {
      for (dim_t j = 0; j < hidden; ++j) {
        double gate[4];
        for (int g = 0; g < 4; ++g) {
          const dim_t row = g * hidden + j;
          double acc = double(b_ih.data<float>()[row]) + b_hh.data<float>()[row];
          for (dim_t k = 0; k < input; ++k)
            acc += double(x.data<float>()[b * input + k]) * w_ih.data<float>()[row * input + k];
          for (dim_t k = 0; k < hidden; ++k)
            acc += double(h_prev.data<float>()[b * hidden + k]) * w_hh.data<float>()[row * hidden + k];
          gate[g] = acc;
        }
        const double c_new = sigmoid(gate[1]) * c_prev.data<float>()[b * hidden + j]
          + sigmoid(gate[0]) * std::tanh(gate[2]);
        expected_c.data<float>()[b * hidden + j] = float(c_new);
        expected_h.data<float>()[b * hidden + j] = float(sigmoid(gate[3]) * std::tanh(c_new));
      }
    }

    StorageView h(DataType::FLOAT32, device), c(DataType::FLOAT32, device);
    ops::LSTMCell()(x.to(device), h_prev.to(device), c_prev.to(device),
                    w_ih.to(device), w_hh.to(device), b_ih.to(device), b_hh.to(device), h, c);
    expect_storage_eq(h, expected_h, 1e-5f);
    expect_storage_eq(c, expected_c, 1e-5f);

    // In-place: outputs alias h_prev and c_prev.
    auto dh = h_prev.to(device), dc = c_prev.to(device);
    ops::LSTMCell()(x.to(device), dh, dc,
                    w_ih.to(device), w_hh.to(device), b_ih.to(device), b_hh.to(device), dh, dc);
    expect_storage_eq(dh, expected_h, 1e-5f);
    expect_storage_eq(dc, expected_c, 1e-5f);
  }
}

TEST(OpTest, Pad1DRejectsNonFloat32) {
  StorageView x({2, 4}, std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8});
  StorageView y;
  EXPECT_THROW(ops::Pad1D(1, 1)(x, y), std::invalid_argument);
}

TEST_P(OpDeviceTest, SnakeMatchesCpuAcrossBatchesAlphaLayoutsAndEmptyTime) {
  const Device device = GetParam();
  for (dim_t time : {0, 11, 10001}) {
    for (const Shape& shape : {Shape{3}, Shape{1, 3, 1}}) {
      StorageView x({2, 3, time});
      for (dim_t i = 0; i < x.size(); ++i)
        x.data<float>()[i] = float(i % 73 - 36) / 13;
      StorageView alpha(shape, std::vector<float>{0.f, 1e-9f, -1.5f});
      StorageView expected, actual(DataType::FLOAT32, device);
      ops::Snake()(x, alpha, expected);
      auto dx = x.to(device), da = alpha.to(device);
      ops::Snake()(dx, da, actual);
      expect_storage_eq(actual, expected, 2e-6f);
    }
  }
}

TEST_P(OpDeviceTest, SnakeMatchesCpuBeyondCappedGrid) {
  const Device device = GetParam();
  // More elements than 65535 blocks of 256 threads, with a partial final block.
  StorageView x({1, 2, 65535 * 128 + 17}, 0.1f);
  StorageView alpha({2}, std::vector<float>{1.f, -1.5f});
  StorageView expected, actual(DataType::FLOAT32, device);
  ops::Snake()(x, alpha, expected);
  auto dx = x.to(device), da = alpha.to(device);
  ops::Snake()(dx, da, actual);
  expect_storage_eq(actual, expected, 2e-6f);
}

TEST_P(OpDeviceTest, SnakeValidationLeavesOutputUntouched) {
  const Device device = GetParam();
  StorageView host_x({1, 1, 1}, 1.f), host_alpha({1}, 1.f);
  auto x = host_x.to(device), alpha = host_alpha.to(device);
  StorageView y({1}, 42.f, device);
  if (device == Device::CUDA)
    EXPECT_THROW(ops::Snake()(x, host_alpha, y), std::invalid_argument);
  EXPECT_THROW(ops::Snake()(x, alpha, x), std::invalid_argument);
  StorageView retained({8}, 0.f, device);
  StorageView alias({1, 1, 1}, retained.data<float>() + 2, device);
  retained.clear();
  EXPECT_THROW(ops::Snake()(alias, alpha, retained), std::invalid_argument);
  expect_storage_eq(y, StorageView({1}, 42.f));
}

TEST_P(OpDeviceTest, MoeTopKParallelRoutingMatchesCpuAcrossWidthsAndTies) {
  const Device device = GetParam();
  for (dim_t width : {1, 17, 256, 513}) {
    for (dim_t k : {dim_t(1), std::min(dim_t(8), width), width}) {
      SCOPED_TRACE("width=" + std::to_string(width) + ", k=" + std::to_string(k));
      StorageView logits({3, width});
      for (dim_t e = 0; e < width; ++e) {
        logits.data<float>()[e] = 0.f;
        logits.data<float>()[width + e] = float((e * 37) % 19 - 9);
        logits.data<float>()[2 * width + e] = 10000.f + float(e % 13);
      }
      StorageView expected_ids(DataType::INT32), expected_weights;
      ops::MoeTopK{k}(logits, expected_ids, expected_weights);
      auto uploaded = logits.to(device);
      StorageView ids(DataType::INT32, device), weights(DataType::FLOAT32, device);
      ops::MoeTopK{k}(uploaded, ids, weights);
      expect_storage_eq(ids, expected_ids);
      expect_storage_eq(weights, expected_weights, 1e-7f);
    }
  }
}

TEST(OpTest, MoeTopKAnalyticSelectedSoftmax) {
  StorageView logits({2, 4}, std::vector<float>{0, 1, 2, 3, 1, 3, 2, 0});
  StorageView indices(DataType::INT32), weights;
  ops::MoeTopK(2)(logits, indices, weights);
  const std::vector<int32_t> expected{3, 2, 1, 2};
  EXPECT_EQ(indices.shape(), (Shape{2, 2}));
  EXPECT_EQ(weights.shape(), indices.shape());
  for (dim_t i = 0; i < 4; ++i) {
    EXPECT_EQ(indices.data<int32_t>()[i], expected[i]);
    EXPECT_NEAR(weights.data<float>()[i], i % 2 ? 1 / (1 + std::exp(1.)) : 1 / (1 + std::exp(-1.)),
                1e-7);
  }
}

static void check_moe_topk_nonfinite(Device device) {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  StorageView host({6, 4}, std::vector<float>{
      -1, -2, -inf, -3, inf, -1, inf, -inf, nan, -inf, -1, nan,
      -inf, -inf, -inf, -inf, nan, nan, nan, nan, nan, -inf, nan, -inf});
  const int32_t order[][4] = {{0, 1, 3, 2}, {0, 2, 1, 3}, {2, 1, 0, 3},
                              {0, 1, 2, 3}, {0, 1, 2, 3}, {1, 3, 0, 2}};
  const auto logits = host.to(device);
  for (dim_t k : {1, 2, 4}) {
    SCOPED_TRACE(k);
    StorageView ids(DataType::INT32, device), weights(device);
    ops::MoeTopK{k}(logits, ids, weights);
    const auto host_ids = ids.to(Device::CPU), host_weights = weights.to(Device::CPU);
    StorageView cpu_ids(DataType::INT32), cpu_weights;
    ops::MoeTopK{k}(host, cpu_ids, cpu_weights);
    expect_storage_eq(host_ids, cpu_ids);
    expect_storage_eq(host_weights, cpu_weights);
    for (dim_t row = 0; row < 6; ++row) {
      for (dim_t i = 0; i < k; ++i) {
        EXPECT_EQ(host_ids.data<int32_t>()[row * k + i], order[row][i]);
        const double expected = row == 0
          ? (i < 3 ? std::exp(-double(i)) : 0.)
            / (1. + (k >= 2 ? std::exp(-1.) : 0.) + (k == 4 ? std::exp(-2.) : 0.))
          : row == 1 ? (i < 2 ? 1. / std::min<dim_t>(k, 2) : 0.)
          : row == 2 && i == 0 ? 1. : 0.;
        EXPECT_NEAR(host_weights.data<float>()[row * k + i], expected, 1e-7);
      }
    }
  }
}

TEST(OpTest, MoeTopKNonfiniteLogits) {
  check_moe_topk_nonfinite(Device::CPU);
}

TEST_P(OpDeviceTest, MoeTopKNonfiniteLogits) {
  const Device device = GetParam();
  check_moe_topk_nonfinite(device);
}

TEST(OpTest, MoeTopKDeterministicTiesAndSingleExpert) {
  StorageView logits({1, 5}, std::vector<float>{2, 3, 3, 3, 1});
  StorageView indices(DataType::INT32), weights;
  ops::MoeTopK(2)(logits, indices, weights);
  EXPECT_EQ(indices.data<int32_t>()[0], 1);
  EXPECT_EQ(indices.data<int32_t>()[1], 2);
  EXPECT_EQ(weights.data<float>()[0], .5f);
  EXPECT_EQ(weights.data<float>()[1], .5f);
  ops::MoeTopK(1)(logits, indices, weights);
  EXPECT_EQ(indices.data<int32_t>()[0], 1);
  EXPECT_EQ(weights.data<float>()[0], 1.f);
}

TEST(OpTest, MoeTopKLargeFiniteLogits) {
  const float largest = std::numeric_limits<float>::max();
  StorageView logits({2, 3},
                     std::vector<float>{largest, largest, -largest, -10000, -10001, -10002});
  StorageView indices(DataType::INT32), weights;
  ops::MoeTopK(3)(logits, indices, weights);
  EXPECT_EQ(weights.data<float>()[0], .5f);
  EXPECT_EQ(weights.data<float>()[1], .5f);
  EXPECT_EQ(weights.data<float>()[2], 0.f);
  EXPECT_NEAR(weights.data<float>()[3], 1. / (1 + std::exp(-1.) + std::exp(-2.)), 1e-7);
}

TEST(OpTest, MoeTopKIndependentFullSoftmaxAndRowPermutation) {
  StorageView logits({13, 17}, DataType::FLOAT32);
  for (dim_t i = 0; i < logits.size(); ++i)
    logits.data<float>()[i] = float((i * 19) % 61 - 30) / 7;
  StorageView indices(DataType::INT32), weights;
  ops::MoeTopK(8)(logits, indices, weights);
  for (dim_t row = 0; row < 13; ++row) {
    std::vector<double> full(17);
    double total = 0;
    for (dim_t e = 0; e < 17; ++e)
      total += full[e] = std::exp(double(logits.data<float>()[row * 17 + e]));
    for (auto& p : full)
      p /= total;
    auto sorted = full;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    double selected_total = 0;
    for (dim_t i = 0; i < 8; ++i)
      selected_total += sorted[i];
    std::set<int32_t> seen;
    double row_sum = 0;
    for (dim_t i = 0; i < 8; ++i) {
      const auto e = indices.data<int32_t>()[row * 8 + i];
      ASSERT_GE(e, 0);
      ASSERT_LT(e, 17);
      EXPECT_TRUE(seen.insert(e).second);
      EXPECT_NEAR(full[e], sorted[i], 1e-12);
      EXPECT_NEAR(weights.data<float>()[row * 8 + i], full[e] / selected_total, 1e-7);
      row_sum += weights.data<float>()[row * 8 + i];
    }
    EXPECT_NEAR(row_sum, 1, 1e-7);
  }
}

TEST(OpTest, MoeTopKEmptyRows) {
  StorageView logits({0, 3}, DataType::FLOAT32);
  StorageView indices(DataType::INT32), weights;
  ops::MoeTopK(2)(logits, indices, weights);
  EXPECT_EQ(indices.shape(), (Shape{0, 2}));
  EXPECT_EQ(weights.shape(), indices.shape());
}

TEST(OpTest, MoeTopKValidation) {
  EXPECT_THROW(ops::MoeTopK(0), std::invalid_argument);
  EXPECT_THROW(ops::MoeTopK(-1), std::invalid_argument);
  StorageView logits({1, 3}, 1.f);
  StorageView indices(DataType::INT32), weights;
  EXPECT_THROW(ops::MoeTopK(4)(logits, indices, weights), std::invalid_argument);
  StorageView rank1({3}, 1.f);
  EXPECT_THROW(ops::MoeTopK(2)(rank1, indices, weights), std::invalid_argument);
  StorageView wrong_indices;
  EXPECT_THROW(ops::MoeTopK(2)(logits, wrong_indices, weights), std::invalid_argument);
}

TEST(OpTest, MoeTopKRetainedCapacityAliasing) {
  StorageView weights({12}, 0.f);
  StorageView logits({1, 3}, weights.data<float>() + 5);
  weights.clear();
  StorageView indices(DataType::INT32);
  EXPECT_THROW(ops::MoeTopK(2)(logits, indices, weights), std::invalid_argument);
  StorageView independent_logits({1, 3}, 1.f);
  StorageView overlapping_indices({2}, reinterpret_cast<int32_t*>(weights.data<float>() + 2));
  EXPECT_THROW(ops::MoeTopK(2)(independent_logits, overlapping_indices, weights),
               std::invalid_argument);
}

TEST_P(OpDeviceTest, MoeTopKValidationAndEmptyRows) {
  const Device device = GetParam();
  StorageView host({1, 3}, 1.f);
  auto logits = host.to(device);
  StorageView ids(DataType::INT32, device), weights(DataType::FLOAT32, device);
  EXPECT_THROW(ops::MoeTopK(4)(logits, ids, weights), std::invalid_argument);
  if (device != Device::CPU)
    EXPECT_THROW(ops::MoeTopK(2)(host, ids, weights), std::invalid_argument);
  EXPECT_THROW(ops::MoeTopK(2)(logits, ids, logits), std::invalid_argument);
  StorageView empty({0, 3}, DataType::FLOAT32, device);
  ops::MoeTopK(2)(empty, ids, weights);
  EXPECT_EQ(ids.shape(), (Shape{0, 2}));
  EXPECT_EQ(weights.shape(), ids.shape());

}

TEST(OpTest, DequantizeFP8EveryFiniteEncodingAndSignedBytes) {
  StorageView input({1, 254}, DataType::INT8), scale({1, 2}, 2.f), output;
  auto* bytes = reinterpret_cast<uint8_t*>(input.data<int8_t>());
  dim_t column = 0;
  for (unsigned code = 0; code < 256; ++code)
    if ((code & 127) != 127)
      bytes[column++] = code;
  ops::DequantizeFP8()(input, scale, output);
  column = 0;
  for (unsigned code = 0; code < 256; ++code) {
    if ((code & 127) == 127)
      continue;
    const unsigned exponent = (code & 127) / 8, mantissa = code % 8;
    const double magnitude = exponent == 0
                                 ? double(mantissa) / 512
                                 : (1. + double(mantissa) / 8) * std::pow(2., int(exponent) - 7);
    const float expected = float((code & 128 ? -magnitude : magnitude) * 2);
    EXPECT_EQ(output.data<float>()[column], expected);
    EXPECT_EQ(std::signbit(output.data<float>()[column]), std::signbit(expected));
    ++column;
  }
}

TEST(OpTest, DequantizeFP8EdgeBlocksAndFloat32ScaleMultiplication) {
  StorageView input({129, 130}, int8_t(0x38)); // E4M3FN 1.0.
  StorageView scale({2, 2}, std::vector<float>{.1f, .3f, 1.7f, 9.1f}), output;
  ops::DequantizeFP8()(input, scale, output);
  EXPECT_EQ(output.shape(), input.shape());
  for (dim_t r = 0; r < 129; ++r)
    for (dim_t c = 0; c < 130; ++c)
      EXPECT_EQ(output.data<float>()[r * 130 + c], scale.data<float>()[(r / 128) * 2 + c / 128]);
}

TEST(OpTest, DequantizeFP8RejectsMalformedShapesTypesAndAliasing) {
  StorageView input({1, 1}, int8_t(0x38)), scale({1, 1}, 1.f), output;
  for (const Shape& shape : {Shape{1}, Shape{0, 1}, Shape{1, 1, 1}}) {
    StorageView bad(shape, DataType::INT8);
    EXPECT_THROW(ops::DequantizeFP8()(bad, scale, output), std::invalid_argument);
  }
  StorageView bad_scale({2, 1}, 1.f), bad_rank({1}, 1.f), bad_type({1, 1}, int8_t(1));
  EXPECT_THROW(ops::DequantizeFP8()(input, bad_scale, output), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(input, bad_rank, output), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(scale, scale, output), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(input, bad_type, output), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(input, scale, bad_type), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(input, scale, scale), std::invalid_argument);
  StorageView byte_alias({1, 1}, reinterpret_cast<float*>(input.data<int8_t>()));
  EXPECT_THROW(ops::DequantizeFP8()(input, scale, byte_alias), std::invalid_argument);
  StorageView alias({1, 1}, scale.data<float>());
  EXPECT_THROW(ops::DequantizeFP8()(input, scale, alias), std::invalid_argument);
}

TEST_P(OpDeviceTest, DequantizeFP8MatchesCpuAndValidatesMetadata) {
  const Device device = GetParam();
  if (device == Device::MPS)
    GTEST_SKIP() << "DequantizeFP8 is not implemented for MPS.";
  StorageView input({129, 130}, DataType::INT8),
      scale({2, 2}, std::vector<float>{.1f, .3f, 1.7f, 9.1f});
  for (dim_t i = 0; i < input.size(); ++i) {
    const uint8_t code = i % 256;
    input.data<int8_t>()[i] = int8_t((code & 127) == 127 ? 0 : code);
  }
  StorageView expected, actual(DataType::FLOAT32, device);
  ops::DequantizeFP8()(input, scale, expected);
  auto device_input = input.to(device), device_scale = scale.to(device);
  ops::DequantizeFP8()(device_input, device_scale, actual);
  expect_storage_eq(actual, expected);
  if (device == Device::CUDA)
    EXPECT_THROW(ops::DequantizeFP8()(device_input, scale, actual), std::invalid_argument);
  EXPECT_THROW(ops::DequantizeFP8()(device_input, device_scale, device_scale), std::invalid_argument);
}

TEST_P(OpDeviceTest, DequantizeFP8DecodesNaNCodes) {
  const Device device = GetParam();
  if (device == Device::MPS)
    GTEST_SKIP() << "DequantizeFP8 is not implemented for MPS.";
  StorageView input({1, 2}, std::vector<int8_t>{int8_t(0x7f), int8_t(0xff)}, device);
  StorageView scale({1, 1}, 1.f, device), output(device);
  ops::DequantizeFP8()(input, scale, output);
  const auto host = output.to(Device::CPU);
  EXPECT_TRUE(std::isnan(host.data<float>()[0]));
  EXPECT_TRUE(std::isnan(host.data<float>()[1]));
}

TEST(OpTest, CausalDepthwiseConv1DAnalyticalNonzeroHistory) {
  StorageView x({1, 3, 1}, std::vector<float>{3, 4, 5});
  StorageView weight({1, 3}, std::vector<float>{1, 10, 100});
  StorageView history({1, 1, 2}, std::vector<float>{1, 2});
  StorageView y;
  ops::CausalDepthwiseConv1D(false)(x, weight, nullptr, history, y);
  expect_storage_eq(y, StorageView({1, 3, 1}, std::vector<float>{321, 432, 543}));
  expect_storage_eq(history, StorageView({1, 1, 2}, std::vector<float>{4, 5}));
}

TEST(OpTest, CausalDepthwiseConv1DBatchChannelBiasAndSilu) {
  StorageView x({2, 2, 2}, std::vector<float>{1, 2, 3, 4, -1, -2, -3, -4});
  StorageView weight({2, 2}, std::vector<float>{2, 3, -1, .5f});
  StorageView bias({2}, std::vector<float>{1, -2});
  StorageView history({2, 2, 1}, std::vector<float>{4, 5, -4, -5});
  StorageView y;
  ops::CausalDepthwiseConv1D()(x, weight, &bias, history, y);
  const std::vector<double> preactivation{12, -6, 12, -2, -10, 2, -10, -2};
  for (dim_t i = 0; i < y.size(); ++i)
    EXPECT_NEAR(y.data<float>()[i], preactivation[i] / (1 + std::exp(-preactivation[i])), 1e-6);
  expect_storage_eq(history, StorageView({2, 2, 1}, std::vector<float>{3, 4, -3, -4}));
}

TEST(OpTest, CausalDepthwiseConv1DKernelOneAndEmptyTime) {
  StorageView x({1, 2, 2}, std::vector<float>{1, 2, 3, 4});
  StorageView weight({2, 1}, std::vector<float>{2, 3});
  StorageView state({1, 2, 0}, DataType::FLOAT32), y;
  ops::CausalDepthwiseConv1D(false)(x, weight, nullptr, state, y);
  expect_storage_eq(y, StorageView({1, 2, 2}, std::vector<float>{2, 6, 6, 12}));
  StorageView empty({1, 0, 2}, DataType::FLOAT32);
  StorageView wider_weight({2, 3}, 1.f), wider_state({1, 2, 2}, 7.f);
  ops::CausalDepthwiseConv1D()(empty, wider_weight, nullptr, wider_state, y);
  EXPECT_EQ(y.shape(), empty.shape());
  expect_storage_eq(wider_state, StorageView({1, 2, 2}, 7.f));
}

TEST(OpTest, CausalDepthwiseConv1DGuards) {
  StorageView x({1, 2, 2}, 1.f), weight({2, 3}, 1.f), state({1, 2, 2}, 0.f), y;
  StorageView bad_weight({3, 2}, 1.f), bad_state({1, 2, 3}, 0.f), bad_bias({1}, 0.f);
  ops::CausalDepthwiseConv1D op;
  EXPECT_THROW(op(x, bad_weight, nullptr, state, y), std::invalid_argument);
  EXPECT_THROW(op(x, weight, nullptr, bad_state, y), std::invalid_argument);
  EXPECT_THROW(op(x, weight, &bad_bias, state, y), std::invalid_argument);
  StorageView integers({1, 2, 2}, int32_t(1));
  EXPECT_THROW(op(integers, weight, nullptr, state, y), std::invalid_argument);
  expect_storage_eq(state, StorageView({1, 2, 2}, 0.f));
}

TEST(OpTest, CausalDepthwiseConv1DAliasingRetainedAllocations) {
  StorageView x({1, 2, 2}, 1.f), weight({2, 3}, 1.f), state({1, 2, 2}, 0.f), y;
  ops::CausalDepthwiseConv1D op;
  EXPECT_THROW(op(x, weight, nullptr, state, x), std::invalid_argument);
  EXPECT_THROW(op(x, weight, nullptr, state, state), std::invalid_argument);
  StorageView input_alias({1, 2, 2}, state.data<float>());
  EXPECT_THROW(op(input_alias, weight, nullptr, state, y), std::invalid_argument);
  StorageView buffer({12}, 0.f);
  StorageView input_view({1, 2, 2}, buffer.data<float>() + 4);
  buffer.clear();
  EXPECT_THROW(op(input_view, weight, nullptr, state, buffer), std::invalid_argument);
}

TEST(OpTest, ConvTranspose1DScattersOverlappingKernelWithoutReversal) {
  StorageView x({1, 1, 3}, std::vector<float>{1, 2, 3});
  StorageView w({1, 1, 3}, std::vector<float>{1, 10, 100});
  StorageView y;
  ops::ConvTranspose1D()(x, w, y);
  expect_storage_eq(y, StorageView({1, 1, 5}, std::vector<float>{1, 12, 123, 230, 300}));
}

TEST(OpTest, ConvTranspose1DSumsInputChannelsAndAddsBiasOnceForEachBatch) {
  StorageView x({2, 2, 1}, std::vector<float>{2, 3, 4, 5});
  StorageView w({2, 2, 1}, std::vector<float>{1, 10, 100, 1000});
  StorageView b({2}, std::vector<float>{-1, 2});
  StorageView y;
  ops::ConvTranspose1D()(x, w, b, y);
  expect_storage_eq(y, StorageView({2, 2, 1}, std::vector<float>{301, 3022, 503, 5042}));
}

TEST(OpTest, ConvTranspose1DGroupsDoNotMixChannels) {
  StorageView x({1, 2, 2}, std::vector<float>{1, 2, 3, 4});
  StorageView w({2, 2, 1}, std::vector<float>{1, 10, 100, 1000});
  StorageView y;
  ops::ConvTranspose1D(1, 0, 0, 1, 2)(x, w, y);
  expect_storage_eq(y,
                    StorageView({1, 4, 2}, std::vector<float>{1, 2, 10, 20, 300, 400, 3000, 4000}));
}

TEST(OpTest, ConvTranspose1DDilationPaddingAndOutputPadding) {
  StorageView x({1, 1, 2}, std::vector<float>{2, 3});
  StorageView w({1, 1, 2}, std::vector<float>{5, 7});
  StorageView b({1}, 1.f), y;
  ops::ConvTranspose1D(2, 1, 1, 2)(x, w, b, y);
  // Uncropped contributions at positions 0,2,4 are 10,29,21.
  expect_storage_eq(y, StorageView({1, 1, 4}, std::vector<float>{1, 30, 1, 22}));
}

TEST(OpTest, ConvTranspose1DOutputPaddingCanBeSmallerThanDilationOnly) {
  StorageView x({1, 1, 1}, 2.f), w({1, 1, 2}, 3.f), y;
  ops::ConvTranspose1D(1, 0, 1, 2)(x, w, y);
  expect_storage_eq(y, StorageView({1, 1, 4}, std::vector<float>{6, 0, 6, 0}));
}

TEST(OpTest, ConvTranspose1DRejectsInvalidParameters) {
  EXPECT_THROW(ops::ConvTranspose1D(0), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, -1), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 0, -1), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 0, 1), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 0, 0, 0), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 0, 0, 1, 0), std::invalid_argument);
}

TEST(OpTest, ConvTranspose1DRejectsInvalidShapesTypesAndLengths) {
  StorageView x({1, 2, 2}, 1.f), w({2, 1, 2}, 1.f), y;
  StorageView rank2({2, 2}, 1.f), channels({1, 1, 2}, 1.f);
  StorageView bias({2}, 1.f), bad_type(x.shape(), DataType::INT32);
  StorageView bad_output(DataType::INT32), empty({1, 2, 0});
  ops::ConvTranspose1D op;
  EXPECT_THROW(op(rank2, w, y), std::invalid_argument);
  EXPECT_THROW(op(x, rank2, y), std::invalid_argument);
  EXPECT_THROW(op(x, channels, y), std::invalid_argument);
  EXPECT_THROW(op(x, w, bias, y), std::invalid_argument);
  EXPECT_THROW(op(bad_type, w, y), std::invalid_argument);
  EXPECT_THROW(op(x, w, bad_output), std::invalid_argument);
  EXPECT_THROW(op(empty, w, y), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 0, 0, 1, 3)(x, w, y), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D(1, 10)(x, w, y), std::invalid_argument);
  EXPECT_THROW(ops::ConvTranspose1D{std::numeric_limits<dim_t>::max()}(x, w, y),
               std::invalid_argument);
}

TEST(OpTest, ConvTranspose1DRejectsDirectAndPartialOutputAliasing) {
  StorageView x({1, 1, 3}, 1.f), w({1, 1, 2}, 1.f), b({1}, 0.f);
  ops::ConvTranspose1D op;
  EXPECT_THROW(op(x, w, x), std::invalid_argument);
  EXPECT_THROW(op(x, w, w), std::invalid_argument);
  EXPECT_THROW(op(x, w, b, b), std::invalid_argument);
  StorageView partial({1}, x.data<float>() + 1);
  EXPECT_THROW(op(x, w, partial), std::invalid_argument);
}

TEST(OpTest, ConvTranspose1DRejectsAliasingInRetainedOutputCapacity) {
  StorageView y({8}, 1.f);
  StorageView x({1, 1, 2}, y.data<float>() + 4), w({1, 1, 2}, 1.f);
  y.resize({0});
  EXPECT_THROW(ops::ConvTranspose1D()(x, w, y), std::invalid_argument);
}

namespace {

  void compare_transpose_with_scalar(Device device, dim_t batch, dim_t cin, dim_t cout_group, dim_t time,
                                     dim_t kernel, dim_t stride, dim_t padding,
                                     dim_t output_padding, dim_t dilation, dim_t groups,
                                     bool use_bias = true) {
    StorageView x({batch, cin, time}), w({cin, cout_group, kernel});
    const dim_t cout = cout_group * groups;
    StorageView bias(Shape{cout});
    for (dim_t i = 0; i < x.size(); ++i)
      x.data<float>()[i] = (i % 17 - 8) * .03125f;
    for (dim_t i = 0; i < w.size(); ++i)
      w.data<float>()[i] = (i % 13 - 6) * .015625f;
    for (dim_t i = 0; i < cout; ++i)
      bias.data<float>()[i] = i * .00390625f;
    const dim_t length =
        (time - 1) * stride - 2 * padding + (kernel - 1) * dilation + output_padding + 1;
    StorageView expected({batch, cout, length});
    for (dim_t n = 0; n < batch; ++n)
      for (dim_t oc = 0; oc < cout; ++oc) {
        auto* row = expected.data<float>() + (n * cout + oc) * length;
        std::fill_n(row, length, use_bias ? bias.data<float>()[oc] : 0.f);
        const dim_t group = oc / cout_group;
        for (dim_t ic = group * (cin / groups); ic < (group + 1) * (cin / groups); ++ic)
          for (dim_t t = 0; t < time; ++t)
            for (dim_t k = 0; k < kernel; ++k) {
              const dim_t pos = t * stride - padding + k * dilation;
              if (pos >= 0 && pos < length)
                row[pos] += x.data<float>()[(n * cin + ic) * time + t]
                            * w.data<float>()[(ic * cout_group + oc % cout_group) * kernel + k];
            }
      }
    StorageView actual(device);
    ops::ConvTranspose1D op(stride, padding, output_padding, dilation, groups);
    if (use_bias)
      op(x.to(device), w.to(device), bias.to(device), actual);
    else
      op(x.to(device), w.to(device), actual);
    expect_storage_eq(actual, expected, 1e-6f);
  }
}

TEST_P(OpDeviceTest, ConvTranspose1DGemmSizedInputsMatchScalarAcrossGroupsAndBoundaryParameters) {
  const Device device = GetParam();
  for (dim_t groups : {1, 2})
    for (dim_t dilation : {1, 2})
      for (dim_t output_padding : {0, 1})
        compare_transpose_with_scalar(device, 2, 16, 5, 7, 3, 2, 1, output_padding, dilation, groups);
}

TEST_P(OpDeviceTest, ConvTranspose1DGemmTimeTilesPreserveOverlapsAndBiasAcrossTileBoundary) {
  const Device device = GetParam();
  // Contributions alone exceed the 16 MiB workspace bound, forcing multiple
  // input tiles whose overlapping output regions must accumulate, not reset.
  compare_transpose_with_scalar(device, 1, 8, 256, 4096, 5, 2, 1, 1, 2, 1);
}

TEST(OpTest, GatedDeltaNetDecaysStateBeforeComputingResidual) {
  StorageView q({1, 1, 1, 2}, std::vector<float>{2, 1});
  StorageView k({1, 1, 1, 2}, std::vector<float>{1, 2});
  StorageView v({1, 1, 1, 2}, std::vector<float>{11, 6});
  StorageView g({1, 1, 1}, std::log(0.5f));
  StorageView beta({1, 1, 1}, 0.25f);
  StorageView state({1, 1, 2, 2}, std::vector<float>{2, 4, 6, 8});
  StorageView output;
  ops::GatedDeltaNet()(q, k, v, g, beta, state, output);
  expect_storage_eq(state, StorageView({1, 1, 2, 2}, std::vector<float>{2, 1, 5, 2}), 1e-6f);
  expect_storage_eq(
      output, StorageView({1, 1, 1, 2}, std::vector<float>{9 / std::sqrt(2.f), 4 / std::sqrt(2.f)}),
      1e-6f);
}

TEST(OpTest, GatedDeltaNetConsecutiveValueHeadsShareKeysAndQueries) {
  StorageView q({1, 1, 2, 1}, std::vector<float>{2, 3});
  StorageView k({1, 1, 2, 1}, std::vector<float>{1, 2});
  StorageView v({1, 1, 4, 1}, std::vector<float>{1, 2, 3, 4});
  StorageView g({1, 1, 4}, 0.f);
  StorageView beta({1, 1, 4}, 0.5f);
  StorageView state({1, 4, 1, 1}, 0.f);
  StorageView output;
  ops::GatedDeltaNet()(q, k, v, g, beta, state, output);
  expect_storage_eq(output, StorageView({1, 1, 4, 1}, std::vector<float>{1, 2, 9, 12}));
  expect_storage_eq(state, StorageView({1, 4, 1, 1}, std::vector<float>{0.5f, 1, 3, 4}));
}

TEST(OpTest, GatedDeltaNetPrefillMatchesSingleStepsWithNonzeroState) {
  const dim_t batch = 2, steps = 5, key_heads = 2, heads = 4, kd = 3, vd = 2;
  StorageView q({batch, steps, key_heads, kd});
  StorageView k(q.shape());
  StorageView v({batch, steps, heads, vd});
  StorageView g({batch, steps, heads});
  StorageView beta(g.shape());
  StorageView initial({batch, heads, kd, vd});
  for (dim_t i = 0; i < q.size(); ++i) {
    q.data<float>()[i] = float(i % 11 - 5) / 7;
    k.data<float>()[i] = float(i % 7 - 3) / 9;
  }
  for (dim_t i = 0; i < v.size(); ++i)
    v.data<float>()[i] = float(i % 13 - 6) / 5;
  for (dim_t i = 0; i < g.size(); ++i) {
    g.data<float>()[i] = -float(i % 5 + 1) / 10;
    beta.data<float>()[i] = float(i % 4 + 1) / 5;
  }
  for (dim_t i = 0; i < initial.size(); ++i)
    initial.data<float>()[i] = float(i % 9 - 4) / 8;
  StorageView prefill_state(initial), step_state(initial), prefill;
  ops::GatedDeltaNet()(q, k, v, g, beta, prefill_state, prefill);
  // Slice each batch explicitly: a time slice across batches is not contiguous.
  for (dim_t b = 0; b < batch; ++b) {
    StorageView state({1, heads, kd, vd}, step_state.data<float>() + b * heads * kd * vd);
    for (dim_t t = 0; t < steps; ++t) {
      const auto row = b * steps + t;
      StorageView qt({1, 1, key_heads, kd}, q.data<float>() + row * key_heads * kd);
      StorageView kt({1, 1, key_heads, kd}, k.data<float>() + row * key_heads * kd);
      StorageView vt({1, 1, heads, vd}, v.data<float>() + row * heads * vd);
      StorageView gt({1, 1, heads}, g.data<float>() + row * heads);
      StorageView bt({1, 1, heads}, beta.data<float>() + row * heads);
      StorageView output;
      ops::GatedDeltaNet()(qt, kt, vt, gt, bt, state, output);
      expect_array_eq(output.data<float>(), prefill.data<float>() + row * heads * vd, heads * vd,
                      1e-6f);
    }
  }
  expect_storage_eq(step_state, prefill_state, 1e-6f);
}

TEST_P(OpDeviceTest, GatedDeltaGatesMatchesReferenceAndStaysFiniteForExtremeInputs) {
  const Device device = GetParam();
  const std::vector<float> a_values{-100.f, -3.f, 0.f, 0.5f, 19.f, 25.f, 200.f, 1e4f};
  const std::vector<float> b_values{-100.f, -3.f, 0.f, 0.5f, 3.f, 25.f, 100.f, -1e4f};
  const std::vector<float> neg_exp{-1.f, -2.5f};
  const std::vector<float> dt{0.25f, -0.5f};
  StorageView a({2, 2, 2}, a_values, device);
  StorageView b({2, 2, 2}, b_values, device);
  ops::GatedDeltaGates()(a, b, StorageView({2}, neg_exp, device), StorageView({2}, dt, device));
  a = a.to(Device::CPU);
  b = b.to(Device::CPU);
  for (dim_t i = 0; i < a.size(); ++i) {
    const dim_t h = i % 2;
    const double x = double(a_values[i]) + dt[h];
    const double softplus = x > 30 ? x : std::log1p(std::exp(x));
    ASSERT_TRUE(std::isfinite(a.data<float>()[i])) << i;
    EXPECT_NEAR(a.data<float>()[i], neg_exp[h] * softplus, 1e-5 * std::max(1.0, std::abs(softplus))) << i;
    EXPECT_NEAR(b.data<float>()[i], 1.0 / (1.0 + std::exp(-double(b_values[i]))), 1e-6) << i;
  }
}

TEST(OpTest, GatedDeltaGatesRejectsInvalidInputs) {
  const ops::GatedDeltaGates op;
  StorageView params({2}, 0.f), a({1, 3}, 0.f), b({1, 3}, 0.f);
  EXPECT_THROW(op(a, b, params, params), std::invalid_argument);  // 3 values, 2 heads.
  StorageView a2({1, 4}, 0.f), b2({2, 2}, 0.f);
  EXPECT_THROW(op(a2, b2, params, params), std::invalid_argument);  // Shape mismatch.
  StorageView half_b({1, 4}, DataType::FLOAT16);
  EXPECT_THROW(op(a2, half_b, params, params), std::invalid_argument);  // Not float32.
  StorageView bad_params({3}, 0.f);
  EXPECT_THROW(op(a2, b2 = StorageView({1, 4}, 0.f), bad_params, params), std::invalid_argument);
}

TEST(OpTest, GatedDeltaNetRejectsInvalidShapesAndTypes) {
  StorageView q({1, 1, 2, 2}, 1.f), k(q);
  StorageView v({1, 1, 4, 3}, 1.f);
  StorageView g({1, 1, 4}, 0.f), beta(g);
  StorageView state({1, 4, 2, 3}, 0.f), output;
  ops::GatedDeltaNet op;
  StorageView bad_key({1, 1, 2, 3}, 1.f);
  EXPECT_THROW(op(q, bad_key, v, g, beta, state, output), std::invalid_argument);
  StorageView bad_value({1, 1, 3, 3}, 1.f);
  EXPECT_THROW(op(q, k, bad_value, g, beta, state, output), std::invalid_argument);
  StorageView bad_gate({1, 4}, 1.f);
  EXPECT_THROW(op(q, k, v, bad_gate, beta, state, output), std::invalid_argument);
  EXPECT_THROW(op(q, k, v, g, bad_gate, state, output), std::invalid_argument);
  StorageView bad_state({1, 4, 3, 2}, 0.f);
  EXPECT_THROW(op(q, k, v, g, beta, bad_state, output), std::invalid_argument);
  StorageView bad_type(q.shape(), DataType::INT32);
  EXPECT_THROW(op(bad_type, k, v, g, beta, state, output), std::invalid_argument);
  StorageView bad_output(DataType::INT32);
  EXPECT_THROW(op(q, k, v, g, beta, state, bad_output), std::invalid_argument);
}

TEST(OpTest, GatedDeltaNetRejectsAliasingIncludingPartialOverlap) {
  StorageView q({1, 1, 1, 2}, 1.f), k(q), v(q);
  StorageView g({1, 1, 1}, 0.f), beta({1, 1, 1}, 0.5f);
  StorageView state({1, 1, 2, 2}, 0.f), output;
  ops::GatedDeltaNet op;
  EXPECT_THROW(op(q, k, v, g, beta, state, state), std::invalid_argument);
  EXPECT_THROW(op(q, k, v, g, beta, state, q), std::invalid_argument);
  StorageView overlapping_query({1, 1, 1, 2}, state.data<float>() + 1);
  EXPECT_THROW(op(overlapping_query, k, v, g, beta, state, output), std::invalid_argument);
  StorageView overlapping_output({1}, state.data<float>() + 3);
  EXPECT_THROW(op(q, k, v, g, beta, state, overlapping_output), std::invalid_argument);
  StorageView input_output_alias({1}, v.data<float>() + 1);
  EXPECT_THROW(op(q, k, v, g, beta, state, input_output_alias), std::invalid_argument);
}

TEST(OpTest, GatedDeltaNetRejectsAliasesIntoClearedOutputWithoutMutation) {
  StorageView q({1, 1, 1, 2}, 1.f), k(q), v(q);
  StorageView g({1, 1, 1}, 0.f), beta({1, 1, 1}, 0.5f);
  StorageView state({1, 1, 2, 2}, 2.f);
  StorageView output({16}, 3.f);
  auto* allocation = output.data<float>();
  StorageView aliased_query({1, 1, 1, 2}, allocation + 1);
  output.clear();
  const StorageView original_state(state);
  ops::GatedDeltaNet op;
  EXPECT_THROW(op(aliased_query, k, v, g, beta, state, output), std::invalid_argument);
  expect_storage_eq(state, original_state);
  EXPECT_EQ(output.size(), 0);
  for (int i = 0; i < 16; ++i)
    EXPECT_FLOAT_EQ(allocation[i], 3.f);

  StorageView aliased_state({1, 1, 2, 2}, allocation + 5);
  EXPECT_THROW(op(q, k, v, g, beta, aliased_state, output), std::invalid_argument);
  EXPECT_EQ(output.size(), 0);
  for (int i = 0; i < 16; ++i)
    EXPECT_FLOAT_EQ(allocation[i], 3.f);
}

TEST(OpTest, GatedDeltaNetEmptyTimePreservesState) {
  StorageView q({2, 0, 1, 2}), k(q);
  StorageView v({2, 0, 2, 3});
  StorageView g({2, 0, 2}), beta(g);
  StorageView state({2, 2, 2, 3}, 0.75f);
  const StorageView original(state);
  StorageView output({8}, 9.f);
  ops::GatedDeltaNet()(q, k, v, g, beta, state, output);
  expect_storage_eq(state, original);
  assert_vector_eq(output.shape(), {2, 0, 2, 3});
  EXPECT_EQ(output.size(), 0);
}

TEST(OpTest, GatedDeltaNetMatchesIndependentDenseTransitionReference) {
  // Express the update as A*S + B, with A = exp(g)*(I-beta*k*k^T)
  // and B = beta*k*v^T. Use double matrix arithmetic, independently of
  // the production residual/rank-one update implementation.
  StorageView q({1, 3, 1, 2}, std::vector<float>{0.4f, -0.7f, 1.2f, 0.3f, -0.8f, 0.6f});
  StorageView k({1, 3, 1, 2}, std::vector<float>{1.3f, -0.2f, 0.4f, 1.1f, -0.6f, 0.9f});
  StorageView v({1, 3, 2, 3}, std::vector<float>{1, -2, 3, 4, 0.5f, -1, -0.5f, 2, 1, -3, 0.2f, 0.7f,
                                                 2, 0, -1, 1, -0.4f, 3});
  StorageView g({1, 3, 2}, std::vector<float>{-0.2f, -0.7f, -0.9f, -0.1f, -0.4f, -0.3f});
  StorageView beta({1, 3, 2}, std::vector<float>{0.2f, 0.8f, 0.6f, 0.4f, 0.9f, 0.1f});
  StorageView state({1, 2, 2, 3},
                    std::vector<float>{1, 2, -1, 0.5f, -0.2f, 3, -2, 0.3f, 1, 4, -1, 0.7f});
  std::vector<double> expected_state(state.data<float>(), state.data<float>() + state.size());
  std::vector<float> expected_output(18);
  for (int t = 0; t < 3; ++t) {
    for (int h = 0; h < 2; ++h) {
      const double gate = beta.data<float>()[t * 2 + h];
      const double decay = std::exp(double(g.data<float>()[t * 2 + h]));
      double transition[2][2];
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
          transition[i][j] = decay
                             * ((i == j ? 1. : 0.)
                                - gate * k.data<float>()[t * 2 + i] * k.data<float>()[t * 2 + j]);
      const auto previous = expected_state;
      for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 3; ++j) {
          double result = gate * k.data<float>()[t * 2 + i] * v.data<float>()[(t * 2 + h) * 3 + j];
          for (int l = 0; l < 2; ++l)
            result += transition[i][l] * previous[(h * 2 + l) * 3 + j];
          expected_state[(h * 2 + i) * 3 + j] = result;
        }
      }
      for (int j = 0; j < 3; ++j) {
        double result = 0;
        for (int i = 0; i < 2; ++i)
          result += q.data<float>()[t * 2 + i] * expected_state[(h * 2 + i) * 3 + j];
        expected_output[(t * 2 + h) * 3 + j] = result / std::sqrt(2.);
      }
    }
  }
  StorageView output;
  ops::GatedDeltaNet()(q, k, v, g, beta, state, output);
  expect_array_eq(output.data<float>(), expected_output.data(), 18, 2e-6f);
  for (dim_t i = 0; i < state.size(); ++i)
    EXPECT_NEAR(state.data<float>()[i], expected_state[i], 2e-6);
}

namespace {

void fill_pattern(StorageView& tensor, float scale = .03125f) {
  for (dim_t i = 0; i < tensor.size(); ++i)
    tensor.data<float>()[i] = float(i % 17 - 8) * scale;
}
}

TEST(OpTest, CausalDepthwiseConv1DTiledMatchesScalar) {
  for (dim_t channels : {1024, 1100})
    for (dim_t kernel : {1, 2, 4})
      for (dim_t steps : {1, 64, 100})
        for (bool silu : {false, true})
          for (bool use_bias : {false, true}) {
            SCOPED_TRACE(::testing::Message() << channels << ", " << kernel << ", " << steps
                         << ", silu=" << silu << ", bias=" << use_bias);
            const dim_t past = kernel - 1;
            StorageView x({2, steps, channels}), w({channels, kernel}), bias(Shape{channels});
            StorageView initial({2, channels, past}), expected(x.shape()), expected_state(initial);
            for (auto* tensor : {&x, &w, &bias, &initial})
              fill_pattern(*tensor);
            // Read a logical concatenation of initial history and input; never mutate it.
            const auto sample = [&](dim_t n, dim_t c, dim_t t) {
              return t < past ? initial.data<float>()[(n * channels + c) * past + t]
                              : x.data<float>()[(n * steps + t - past) * channels + c];
            };
            for (dim_t n = 0; n < 2; ++n)
              for (dim_t c = 0; c < channels; ++c) {
                for (dim_t t = 0; t < steps; ++t) {
                  double value = use_bias ? bias.data<float>()[c] : 0;
                  for (dim_t k = 0; k < kernel; ++k)
                    value += double(sample(n, c, t + k)) * w.data<float>()[c * kernel + k];
                  expected.data<float>()[(n * steps + t) * channels + c] =
                    silu ? value / (1 + std::exp(-value)) : value;
                }
                for (dim_t i = 0; i < past; ++i)
                  expected_state.data<float>()[(n * channels + c) * past + i] = sample(n, c, steps + i);
              }
            StorageView state(initial), actual;
            ops::CausalDepthwiseConv1D{silu}(x, w, use_bias ? &bias : nullptr, state, actual);
            expect_storage_eq(actual, expected, 2e-6f);
            expect_storage_eq(state, expected_state);
          }
}

TEST_P(OpDeviceTest, CausalDepthwiseConv1DMatchesCpuAndPreservesHistory) {
  const Device device = GetParam();
  for (dim_t channels : {5, 1100}) {
    for (dim_t kernel : {1, 4, 7}) {
      for (dim_t steps : {0, 1, 9, 65}) {
        for (bool silu : {false, true}) {
          SCOPED_TRACE("channels=" + std::to_string(channels) + ", kernel=" + std::to_string(kernel)
                       + ", steps=" + std::to_string(steps)
                       + ", silu=" + std::to_string(silu));
          StorageView x({2, steps, channels}), w({channels, kernel}), bias(Shape{channels}),
              initial({2, channels, kernel - 1});
          for (auto* tensor : {&x, &w, &bias, &initial})
            fill_pattern(*tensor);
          ops::CausalDepthwiseConv1D op(silu);
          StorageView expected, expected_state(initial);
          const auto* cpu_bias = silu ? &bias : nullptr;
          op(x, w, cpu_bias, expected_state, expected);
          auto dx = x.to(device), dw = w.to(device), db = bias.to(device), state = initial.to(device);
          StorageView actual(DataType::FLOAT32, device);
          op(dx, dw, silu ? &db : nullptr, state, actual);
          expect_storage_eq(actual, expected, 2e-6f);
          expect_storage_eq(state, expected_state);
        }
      }
    }
  }
}

TEST_P(OpDeviceTest, CausalDepthwiseConv1DArbitraryChunksMatchPrefill) {
  const Device device = GetParam();
  for (dim_t channels : {3, 1100}) {
    SCOPED_TRACE(channels);
    StorageView input({2, 129, channels}), weight({channels, 4}), initial({2, channels, 3});
    for (auto* tensor : {&input, &weight, &initial})
      fill_pattern(*tensor);
    ops::CausalDepthwiseConv1D op;
    StorageView expected, expected_state(initial);
    op(input, weight, nullptr, expected_state, expected);
    auto state = initial.to(device), dw = weight.to(device);
    dim_t offset = 0;
    for (dim_t count : {0, 1, 63, 64, 1}) {
      StorageView chunk({2, count, channels}), expected_chunk(chunk.shape());
      for (dim_t n = 0; n < 2; ++n) {
        if (count) {
          std::copy_n(input.data<float>() + (n * 129 + offset) * channels, count * channels,
                      chunk.data<float>() + n * count * channels);
          std::copy_n(expected.data<float>() + (n * 129 + offset) * channels, count * channels,
                      expected_chunk.data<float>() + n * count * channels);
        }
      }
      auto dx = chunk.to(device);
      StorageView actual(DataType::FLOAT32, device);
      op(dx, dw, nullptr, state, actual);
      expect_storage_eq(actual, expected_chunk, 2e-6f);
      offset += count;
    }
    expect_storage_eq(state, expected_state);
  }
}

TEST_P(OpDeviceTest, CausalDepthwiseConv1DValidationDoesNotMutateHistoryOrOutput) {
  const Device device = GetParam();
  StorageView x({1, 2, 2}, 1.f), w({2, 3}, .5f), bias({2}, .25f), initial({1, 2, 2}, 2.f);
  auto dx = x.to(device), dw = w.to(device), db = bias.to(device), state = initial.to(device);
  StorageView actual({1}, 42.f, device);
  ops::CausalDepthwiseConv1D op;
  EXPECT_THROW(op(dx, dw, &db, state, state), std::invalid_argument);
  EXPECT_THROW(op(dx, dw, &db, state, dx), std::invalid_argument);
  StorageView retained({16}, 3.f, device);
  StorageView alias({1, 2, 2}, retained.data<float>() + 2, device);
  retained.clear();
  EXPECT_THROW(op(alias, dw, &db, state, retained), std::invalid_argument);
  StorageView wrong_weight({2, 2}, 1.f, device), wrong_bias({3}, 1.f, device);
  StorageView wrong_type(x.shape(), DataType::INT32, device);
  EXPECT_THROW(op(dx, wrong_weight, &db, state, actual), std::invalid_argument);
  EXPECT_THROW(op(dx, dw, &wrong_bias, state, actual), std::invalid_argument);
  EXPECT_THROW(op(wrong_type, dw, &db, state, actual), std::invalid_argument);
  expect_storage_eq(state, initial);
  expect_storage_eq(actual, StorageView({1}, 42.f));
  if (device == Device::CUDA) {
    EXPECT_THROW(op(x, dw, &db, state, actual), std::invalid_argument);
  }
}

TEST_P(OpDeviceTest, GatedDeltaNetMatchesCpuAcrossBatchesHeadsAndKeySpecializations) {
  const Device device = GetParam();
  for (dim_t kd : {3, 64, 128}) {
    for (dim_t vd : {2, 257, 1025}) {
      for (dim_t steps : {0, 1, 5}) {
        SCOPED_TRACE("kd=" + std::to_string(kd) + ", vd=" + std::to_string(vd)
                     + ", steps=" + std::to_string(steps));
        StorageView q({2, steps, 2, kd}), k(q.shape()), v({2, steps, 4, vd});
        StorageView g({2, steps, 4}, -.2f), beta({2, steps, 4}, .3f), initial({2, 4, kd, vd});
        for (auto* tensor : {&q, &k, &v, &initial})
          fill_pattern(*tensor, .0078125f);
        StorageView expected, expected_state(initial);
        ops::GatedDeltaNet op;
        op(q, k, v, g, beta, expected_state, expected);
        auto dq = q.to(device), dk = k.to(device), dv = v.to(device);
        auto dg = g.to(device), db = beta.to(device), state = initial.to(device);
        StorageView actual(DataType::FLOAT32, device);
        op(dq, dk, dv, dg, db, state, actual);
        expect_storage_eq(actual, expected, 2e-5f);
        expect_storage_eq(state, expected_state, 2e-5f);
      }
    }
  }
}

TEST_P(OpDeviceTest, GatedDeltaNetSingleStepsMatchPrefill) {
  const Device device = GetParam();
  const dim_t steps = 5, kd = 64, vd = 3;
  StorageView q({2, steps, 2, kd}), k(q.shape()), v({2, steps, 4, vd});
  StorageView g({2, steps, 4}, -.3f), beta({2, steps, 4}, .25f), initial({2, 4, kd, vd});
  for (auto* tensor : {&q, &k, &v, &initial})
    fill_pattern(*tensor, .015625f);
  StorageView expected, expected_state(initial);
  ops::GatedDeltaNet op;
  op(q, k, v, g, beta, expected_state, expected);
  auto dq = q.to(device), dk = k.to(device), dv = v.to(device);
  auto dg = g.to(device), db = beta.to(device), state = initial.to(device);
  for (dim_t n = 0; n < 2; ++n) {
    StorageView s({1, 4, kd, vd}, state.data<float>() + n * 4 * kd * vd, device);
    for (dim_t t = 0; t < steps; ++t) {
      const dim_t row = n * steps + t;
      StorageView qt({1, 1, 2, kd}, dq.data<float>() + row * 2 * kd, device);
      StorageView kt({1, 1, 2, kd}, dk.data<float>() + row * 2 * kd, device);
      StorageView vt({1, 1, 4, vd}, dv.data<float>() + row * 4 * vd, device);
      StorageView gt({1, 1, 4}, dg.data<float>() + row * 4, device);
      StorageView bt({1, 1, 4}, db.data<float>() + row * 4, device);
      StorageView actual(DataType::FLOAT32, device);
      op(qt, kt, vt, gt, bt, s, actual);
      StorageView reference({1, 1, 4, vd}, expected.data<float>() + row * 4 * vd);
      expect_storage_eq(actual, reference, 2e-5f);
    }
  }
  expect_storage_eq(state, expected_state, 2e-5f);
}

TEST_P(OpDeviceTest, GatedDeltaNetValidationPreservesState) {
  const Device device = GetParam();
  StorageView q({1, 1, 1, 2}, 1.f, device), k(q), v(q);
  StorageView g({1, 1, 1}, 0.f, device), beta({1, 1, 1}, .5f, device);
  StorageView state({1, 1, 2, 2}, 2.f, device), actual({1}, 42.f, device);
  ops::GatedDeltaNet op;
  StorageView bad_key({1, 1, 1, 3}, 1.f, device), bad_gate({1}, 0.f, device);
  EXPECT_THROW(op(q, bad_key, v, g, beta, state, actual), std::invalid_argument);
  EXPECT_THROW(op(q, k, v, bad_gate, beta, state, actual), std::invalid_argument);
  EXPECT_THROW(op(q, k, v, g, beta, state, q), std::invalid_argument);
  EXPECT_THROW(op(q, k, v, g, beta, state, state), std::invalid_argument);
  StorageView alias({1, 1, 1, 2}, state.data<float>() + 1, device);
  EXPECT_THROW(op(alias, k, v, g, beta, state, actual), std::invalid_argument);
  StorageView wrong_type(q.shape(), DataType::INT32, device);
  EXPECT_THROW(op(wrong_type, k, v, g, beta, state, actual), std::invalid_argument);
  if (device == Device::CUDA) {
    auto host = q.to(Device::CPU);
    EXPECT_THROW(op(host, k, v, g, beta, state, actual), std::invalid_argument);
  }
  expect_storage_eq(state, StorageView({1, 1, 2, 2}, 2.f));
  expect_storage_eq(actual, StorageView({1}, 42.f));
}

TEST_P(OpDeviceTest, ConvTranspose1DMatchesScalarAcrossParameters) {
  const Device device = GetParam();
  for (dim_t groups : {1, 2})
    for (dim_t dilation : {1, 2})
      for (dim_t output_padding : {0, 1})
        for (bool use_bias : {false, true})
          compare_transpose_with_scalar(device, 2, 4, 3, 7, 3, 2, 1,
                                        output_padding, dilation, groups, use_bias);
}

TEST_P(OpDeviceTest, ConvTranspose1DBoundaryCases) {
  const Device device = GetParam();
  StorageView x({1, 2, 1}, std::vector<float>{2, 3}, device);
  StorageView w({2, 2, 1}, std::vector<float>{1, 10, 100, 1000}, device);
  StorageView bias({2}, std::vector<float>{-1, 2}, device);
  StorageView actual(DataType::FLOAT32, device);
  ops::ConvTranspose1D()(x, w, bias, actual);
  expect_storage_eq(actual, StorageView({1, 2, 1}, std::vector<float>{301, 3022}));
  StorageView single({1, 1, 1}, 2.f, device), filter({1, 1, 2}, 3.f, device);
  ops::ConvTranspose1D(1, 0, 1, 2)(single, filter, actual);
  expect_storage_eq(actual, StorageView({1, 1, 4}, std::vector<float>{6, 0, 6, 0}));
  // Fish's right-side crop belongs to its layer, not the public transpose op.
  StorageView fish_input({1, 1, 2}, 1.f, device), fish_filter({1, 1, 6}, 1.f, device);
  ops::ConvTranspose1D(3)(fish_input, fish_filter, actual);
  expect_storage_eq(actual, StorageView({1, 1, 9}, std::vector<float>{1, 1, 1, 2, 2, 2, 1, 1, 1}));
}

TEST_P(OpDeviceTest, ConvTranspose1DValidationPreservesOutput) {
  const Device device = GetParam();
  StorageView x({1, 2, 2}, 1.f, device), w({2, 1, 2}, 1.f, device);
  StorageView bias({1}, .5f, device), actual({1}, 42.f, device);
  ops::ConvTranspose1D op;
  StorageView bad_weight({1, 1, 2}, 1.f, device), bad_bias({2}, 0.f, device);
  StorageView wrong_type(x.shape(), DataType::INT32, device);
  EXPECT_THROW(op(x, bad_weight, actual), std::invalid_argument);
  EXPECT_THROW(op(x, w, bad_bias, actual), std::invalid_argument);
  EXPECT_THROW(op(wrong_type, w, actual), std::invalid_argument);
  EXPECT_THROW(op(x, w, x), std::invalid_argument);
  EXPECT_THROW(op(x, w, bias, bias), std::invalid_argument);
  StorageView retained({16}, 3.f, device);
  StorageView alias({1, 2, 2}, retained.data<float>() + 2, device);
  retained.clear();
  EXPECT_THROW(op(alias, w, retained), std::invalid_argument);
  if (device == Device::CUDA) {
    auto host = x.to(Device::CPU);
    EXPECT_THROW(op(host, w, actual), std::invalid_argument);
  }
  expect_storage_eq(actual, StorageView({1}, 42.f));
}

#ifdef CT2_WITH_CUDA
TEST(OpTest, SoftMaxCUDARowOffsetPast32Bits) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  // rows * cols is just past 2^32, as for the attention scores of a long prompt
  // (batch * heads * query_len * key_len). The row offset must not wrap.
  const dim_t rows = (dim_t(1) << 20) + 1;
  const dim_t cols = 4096;
  StorageView x(DataType::FLOAT16, Device::CUDA);
  try {
    x = StorageView({rows, cols}, DataType::FLOAT16, Device::CUDA);  // about 8.6 GB
  } catch (const std::exception&) {
    GTEST_SKIP() << "Not enough GPU memory for a softmax input past 2^32 elements.";
  }
  x.zero();
  ops::SoftMax()(x);
  StorageView last_row(DataType::FLOAT16, Device::CUDA);
  ops::Slide(0, rows - 1, 1)(x, last_row);
  const auto values = last_row.to_float32().to(Device::CPU).to_vector<float>();
  EXPECT_EQ(values, std::vector<float>(cols, 1.f / cols));
}

TEST(OpTest, AlibiAddCUDARowOffsetPast32Bits) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
  // Same shape as above, laid out as {batch, heads, query_len, key_len}.
  const dim_t rows = (dim_t(1) << 20) + 1;
  const dim_t cols = 4096;
  StorageView x(DataType::FLOAT16, Device::CUDA);
  try {
    x = StorageView({1, 1, rows, cols}, DataType::FLOAT16, Device::CUDA);  // about 8.6 GB
  } catch (const std::exception&) {
    GTEST_SKIP() << "Not enough GPU memory for an ALiBi input past 2^32 elements.";
  }
  x.zero();
  const StorageView alibi = StorageView({1, 1, 1, cols}, 1.f).to_float16().to(Device::CUDA);
  ops::AlibiAdd()(x, alibi, x);
  StorageView last_row(DataType::FLOAT16, Device::CUDA);
  ops::Slide(2, rows - 1, 1)(x, last_row);
  const auto values = last_row.to_float32().to(Device::CPU).to_vector<float>();
  EXPECT_EQ(values, std::vector<float>(cols, 1.f));
}
#endif

INSTANTIATE_TEST_SUITE_P(CPU, OpDeviceTest, ::testing::Values(Device::CPU));
INSTANTIATE_TEST_SUITE_P(CPU, OpDeviceFPTest,
                         ::testing::Values(FloatType{Device::CPU, DataType::FLOAT32, 1e-5}),
                         fp_test_name);
#if defined(CT2_WITH_CUDA) || defined(CT2_USE_HIP)
INSTANTIATE_TEST_SUITE_P(CUDA, OpDeviceTest, ::testing::Values(Device::CUDA));
INSTANTIATE_TEST_SUITE_P(CUDA, OpDeviceFPTest,
                         ::testing::Values(FloatType{Device::CUDA, DataType::FLOAT32, 1e-5},
                                           FloatType{Device::CUDA, DataType::FLOAT16, 1e-2},
                                           FloatType{Device::CUDA, DataType::BFLOAT16, 4e-2}),
                         fp_test_name);
#endif
#ifdef CT2_WITH_MPS
INSTANTIATE_TEST_SUITE_P(MPS, OpDeviceTest, ::testing::Values(Device::MPS));
INSTANTIATE_TEST_SUITE_P(MPS, OpDeviceFPTest,
                         ::testing::Values(FloatType{Device::MPS, DataType::FLOAT32, 1e-5},
                                           FloatType{Device::MPS, DataType::FLOAT16, 1e-2},
                                           FloatType{Device::MPS, DataType::BFLOAT16, 4e-2}),
                         fp_test_name);
#endif
