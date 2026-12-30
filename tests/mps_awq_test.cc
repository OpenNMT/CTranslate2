#include "mps/awq.h"
#include "test_utils.h"

#include <cmath>
#include <utility>

TEST(MPSBackendTest, AwqCanonicalLayoutsGroupsZerosAndTiledTails) {
  for (bool gemv_layout : {false, true})
    for (dim_t group_size : {32, 64, 128})
      for (auto dtype : {DataType::FLOAT16, DataType::FLOAT32})
        for (const auto& shape : {std::pair<dim_t, dim_t>{1, 3}, {7, 3}, {8, 3},
                                 {9, 3}, {15, 3}, {16, 3}, {31, 3}, {32, 3},
                                 {33, 3}, {63, 3}, {64, 3}, {65, 3}, {257, 3}, {1, 17}, {33, 17}}) {
          const dim_t rows = shape.first, groups = shape.second;
          const dim_t k = group_size * groups, n = gemv_layout ? 19 : 80;
          SCOPED_TRACE(::testing::Message()
                       << gemv_layout << ' ' << group_size << ' ' << int(dtype) << ' ' << rows
                       << " groups=" << groups);
          const dim_t scale_stride = gemv_layout ? std::max<dim_t>(16, (groups + 7) / 8 * 8) : n;
          const dim_t zero_stride = gemv_layout ? scale_stride / 8 : n / 8;
          StorageView weight(gemv_layout ? Shape{n, k / 8} : Shape{k, n / 8}, int32_t(0));
          StorageView zeros(gemv_layout ? Shape{n, zero_stride} : Shape{groups, zero_stride},
                            int32_t(0));
          StorageView scales(gemv_layout ? Shape{n, scale_stride} : Shape{groups, n}, float16_t(0));
          const auto code = [](dim_t c, dim_t d) { return int((c * 3 + d * 5) % 16); };
          const auto zero = [](dim_t c, dim_t g) { return int((c + g * 3) % 16); };
          const auto scale = [](dim_t c, dim_t g) {
            return float16_t((1 + g % 5 + c % 3) * .0078125f);
          };
          const auto shift = [gemv_layout](dim_t v) {
            return 4 * (gemv_layout ? v % 8 : v % 8 / 2 + v % 2 * 4);
          };
          for (dim_t c = 0; c < n; ++c) {
            for (dim_t d = 0; d < k; ++d) {
              auto index = gemv_layout ? c * (k / 8) + d / 8 : d * (n / 8) + c / 8;
              reinterpret_cast<uint32_t *>(weight.buffer())[index] |= uint32_t(code(c, d))
                                                                      << shift(gemv_layout ? d : c);
            }
            for (dim_t g = 0; g < groups; ++g) {
              auto index = gemv_layout ? c * zero_stride + g / 8 : g * zero_stride + c / 8;
              reinterpret_cast<uint32_t *>(zeros.buffer())[index] |=
                  uint32_t(zero(c, g)) << (gemv_layout ? 4 * (g % 8) : shift(c));
              scales.data<float16_t>()[gemv_layout ? c * scale_stride + g : g * n + c] =
                  scale(c, g);
            }
          }
          StorageView input({1, rows, k});
          for (dim_t i = 0; i < input.size(); ++i)
            input.data<float>()[i] = .125f * std::sin(float(i) * .13f);
          auto host = input.to(dtype).to_float32();
          StorageView expected({1, rows, n});
          for (dim_t r = 0; r < rows; ++r)
            for (dim_t c = 0; c < n; ++c) {
              double sum = 0;
              for (dim_t d = 0; d < k; ++d) {
                const float w = float(float16_t((code(c, d) - zero(c, d / group_size)) *
                                                float(scale(c, d / group_size))));
                sum += double(host.data<float>()[r * k + d]) * w;
              }
              expected.data<float>()[r * n + c] =
                  dtype == DataType::FLOAT16 ? float(float16_t(sum)) : float(sum);
            }
          auto x = input.to(dtype).to(Device::MPS), w = weight.to(Device::MPS),
               s = scales.to(Device::MPS), z = zeros.to(Device::MPS);
          StorageView output(dtype, Device::MPS);
          for (int repeat = 0; repeat < 2; ++repeat) {
            mps::awq_gemm(x, w, s, z, output, group_size, gemv_layout);
            expect_storage_eq(output.to_float32(), expected,
                              dtype == DataType::FLOAT16 ? .001f : .00002f);
          }
        }
}

TEST(MPSBackendTest, AwqRejectsInvalidShapesDtypesAndAliasing) {
  StorageView x({1, 64}, float16_t(.1f), Device::MPS), w({64, 8}, int32_t(0), Device::MPS),
      scales({1, 64}, float16_t(.1f), Device::MPS), zeros({1, 8}, int32_t(0), Device::MPS),
      output(DataType::FLOAT16, Device::MPS);
  EXPECT_THROW(mps::awq_gemm(x, w, scales, zeros, output, 0, false), std::invalid_argument);
  EXPECT_THROW(mps::awq_gemm(x, w, scales, zeros, output, 33, false), std::invalid_argument);
  auto wrong = scales.to_float32();
  EXPECT_THROW(mps::awq_gemm(x, w, wrong, zeros, output, 64, false), std::invalid_argument);
  EXPECT_THROW(mps::awq_gemm(x, w, scales, zeros, x, 64, false), std::invalid_argument);
  StorageView backing({128}, float16_t(.1f), Device::MPS), a(DataType::FLOAT16, Device::MPS),
      overlapping(DataType::FLOAT16, Device::MPS);
  a.view(backing.data<float16_t>(), {1, 64});
  overlapping.view(backing.data<float16_t>() + 1, {1, 64});
  EXPECT_THROW(mps::awq_gemm(a, w, scales, zeros, overlapping, 64, false), std::invalid_argument);
  StorageView empty({1, 0, 64}, DataType::FLOAT16, Device::MPS);
  mps::awq_gemm(empty, w, scales, zeros, output, 64, false);
  EXPECT_EQ(output.shape(), (Shape{1, 0, 64}));
}

TEST(MPSBackendTest, AwqPreservesSubnormalInputsWithLargeFiniteWeights) {
  constexpr dim_t k = 64;
  for (bool gemv_layout : {false, true})
    for (auto dtype : {DataType::FLOAT16, DataType::FLOAT32})
      for (dim_t rows : {dim_t(1), dim_t(17)}) {
        const dim_t n = gemv_layout ? 19 : 80;
        StorageView weight(gemv_layout ? Shape{n, k / 8} : Shape{k, n / 8},
                            int32_t(0x11111111), Device::MPS);
        StorageView scales(gemv_layout ? Shape{n, 1} : Shape{1, n},
                            float16_t(1024), Device::MPS);
        StorageView zeros(gemv_layout ? Shape{n, 1} : Shape{1, n / 8}, int32_t(0), Device::MPS);
        auto input = StorageView({rows, k}, std::ldexp(1.f, -20)).to(dtype).to(Device::MPS);
        StorageView output(dtype, Device::MPS);
        mps::awq_gemm(input, weight, scales, zeros, output, 64, gemv_layout);
        // Every product is 2^-10 and the exact sum is 2^-4. Flushing the
        // subnormal FP16 input to zero would produce a large relative error.
        expect_storage_eq(output.to_float32(), StorageView({rows, n}, .0625f), 0.f);
      }
}
