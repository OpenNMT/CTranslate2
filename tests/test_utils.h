#pragma once

#include <gtest/gtest.h>
#include <array>

#include "ctranslate2/devices.h"
#include "ctranslate2/storage_view.h"

#include "type_dispatch.h"

using namespace ctranslate2;

const std::string& get_data_dir();
std::string default_model_dir();

float moe_reference_round(float value, DataType dtype);
// Independent CPU reference with intermediate results rounded to the input dtype.
StorageView reference_moe_experts(const StorageView& x, const StorageView& ids,
                                  const StorageView& probabilities,
                                  const std::vector<std::array<StorageView, 3>>& host);

// Deterministic CPU FP32 inputs; callers round to the tested dtype before
// constructing their independent double-precision reference.
void fill_attention_inputs(StorageView& queries, StorageView& keys, StorageView& values,
                           std::array<float, 3> frequencies = {.017f, .024f, .009f},
                           std::array<float, 3> scales = {.3f, 1.5f, .2f},
                           std::array<float, 3> offsets = {0, 0, 0});
StorageView reference_attention(const StorageView& queries, const StorageView& keys,
                                const StorageView& values, const StorageView* lengths,
                                float scale);

#define ASSERT_RAISES(STMT, EXCEPT)                     \
  do {                                                  \
    try {                                               \
      STMT;                                             \
      FAIL() << "Expected "#EXCEPT" exception";         \
    } catch (EXCEPT&) {                                 \
    } catch (...) {                                     \
      FAIL() << "Expected "#EXCEPT" exception";         \
    }                                                   \
  } while (false)

template <typename T>
void expect_array_eq(const T* x, const T* y, size_t n, T abs_diff = 0) {
  for (size_t i = 0; i < n; ++i) {
    if (abs_diff == 0) {
      EXPECT_EQ(x[i], y[i]) << "Value mismatch at index " << i;
    } else {
      EXPECT_NEAR(x[i], y[i], abs_diff) << "Absolute difference greater than "
                                        << abs_diff << " at index " << i;
    }
  }
}

template<>
inline void expect_array_eq(const float* x, const float* y, size_t n, float abs_diff) {
  for (size_t i = 0; i < n; ++i) {
    if (abs_diff == 0 || !std::isfinite(y[i])) {
      EXPECT_FLOAT_EQ(x[i], y[i]) << "Value mismatch at index " << i;
    } else {
      EXPECT_NEAR(x[i], y[i], abs_diff) << "Absolute difference greater than "
                                        << abs_diff << " at index " << i;
    }
  }
}

template <typename T>
void expect_vector_eq(const std::vector<T>& got, const std::vector<T>& expected, T abs_diff) {
  ASSERT_EQ(got.size(), expected.size());
  expect_array_eq(got.data(), expected.data(), got.size(), abs_diff);
}

template <typename T>
void assert_vector_eq(const std::vector<T>& got, const std::vector<T>& expected) {
  ASSERT_EQ(got.size(), expected.size());
  for (size_t i = 0; i < got.size(); ++i) {
    ASSERT_EQ(got[i], expected[i]) << "Value mismatch for dimension " << i;
  }
}

inline void expect_storage_eq(const StorageView& got,
                              const StorageView& expected,
                              float abs_diff = 0) {
  StorageView got_cpu = got.to(Device::CPU);
  StorageView expected_cpu = expected.to(Device::CPU);
  ASSERT_EQ(got.dtype(), expected.dtype());
  assert_vector_eq(got.shape(), expected.shape());
  TYPE_DISPATCH(got.dtype(), expect_array_eq(got_cpu.data<T>(), expected_cpu.data<T>(), got.size(), static_cast<T>(abs_diff)));
}

#ifdef CT2_WITH_MPS
constexpr Device gpu_device = Device::MPS;
#elif defined(CT2_WITH_CUDA)
constexpr Device gpu_device = Device::CUDA;
#endif

#define SKIP_IF_NO_DEVICE(device) \
  do { \
    if (!ctranslate2::get_device_count(device)) \
      GTEST_SKIP() << "No " << ctranslate2::device_to_str(device) << " device"; \
  } while (0)

struct FloatType {
  Device device;
  DataType dtype;
  float error = 0;
};

inline std::string fp_test_name(::testing::TestParamInfo<FloatType> param_info) {
  return dtype_name(param_info.param.dtype);
}
