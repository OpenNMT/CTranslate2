#include "ctranslate2/ops/moe_topk.h"
#include "ctranslate2/ops/ops.h"
#include "mps/kernels.h"
#include "mps/moe.h"
#include "test_utils.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

TEST(MPSBackendTest, MoeRoutingPrefillShapesUnevenLoadsAndRowOrder) {
  for (dim_t rows : {1, 32, 128, 512, 2048})
    for (dim_t experts : {4, 8, 128}) {
      StorageView input({rows, experts});
      for (dim_t r = 0; r < rows; ++r)
        for (dim_t e = 0; e < experts; ++e)
          input.data<float>()[r * experts + e] =
              r % 10 && e < 2 ? 100.f - float(e) : std::sin(float(r * 7 + e * 13) * .17f);
      for (dim_t k : {dim_t(1), dim_t(2), std::min<dim_t>(8, experts)}) {
        SCOPED_TRACE(::testing::Message() << rows << ' ' << experts << ' ' << k);
        StorageView expected_ids(DataType::INT32), expected_weights;
        ops::MoeTopK route(k);
        route(input, expected_ids, expected_weights);
        auto gpu = input.to(Device::MPS);
        StorageView ids(DataType::INT32, Device::MPS), weights(DataType::FLOAT32, Device::MPS);
        route(gpu, ids, weights);
        expect_storage_eq(ids, expected_ids);
        expect_storage_eq(weights, expected_weights, 1e-7f);
        // Reverse token order on GPU and route again with reused allocations.
        // Expert selection and weights must follow tokens exactly.
        std::vector<int32_t> order(rows);
        std::iota(order.rbegin(), order.rend(), 0);
        StorageView permutation({rows}, order, Device::MPS),
            reversed(DataType::FLOAT32, Device::MPS);
        ops::Gather()(gpu, permutation, reversed);
        route(reversed, ids, weights);
        auto host_ids = ids.to(Device::CPU), host_weights = weights.to(Device::CPU);
        std::vector<dim_t> counts(experts, 0);
        for (dim_t r = 0; r < rows; ++r) {
          double sum = 0;
          for (dim_t j = 0; j < k; ++j) {
            const auto expert = host_ids.data<int32_t>()[r * k + j];
            ASSERT_GE(expert, 0);
            ASSERT_LT(expert, experts);
            ++counts[expert];
            EXPECT_EQ(expert, expected_ids.data<int32_t>()[(rows - r - 1) * k + j]);
            EXPECT_NEAR(host_weights.data<float>()[r * k + j],
                        expected_weights.data<float>()[(rows - r - 1) * k + j], 1e-7f);
            sum += host_weights.data<float>()[r * k + j];
            for (dim_t other = 0; other < j; ++other)
              EXPECT_NE(expert, host_ids.data<int32_t>()[r * k + other]);
          }
          EXPECT_NEAR(sum, 1., 1e-6);
        }
        EXPECT_EQ(std::accumulate(counts.begin(), counts.end(), dim_t(0)), rows * k);
      }
    }
}

namespace {
  float moe_reference_round(float value, DataType dtype) {
    if (dtype == DataType::FLOAT16)
      return float(float16_t(value));
    if (dtype == DataType::BFLOAT16)
      return float(bfloat16_t(value));
    return value;
  }
} // namespace

TEST(MPSBackendTest, MoeRouterProjectionMatchesIndependentReference) {
  for (auto dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
    for (auto shape : {Shape{7, 17, 13}, Shape{7, 4, 32}, Shape{33, 4, 1024}}) {
      const dim_t rows = shape[0], experts = shape[1], hidden = shape[2];
      SCOPED_TRACE(::testing::Message() << int(dtype) << ' ' << hidden);
      std::vector<float> inputs(rows * hidden), weights(experts * hidden);
      for (size_t i = 0; i < inputs.size(); ++i)
        inputs[i] = moe_reference_round(.3f * std::sin(float(i) * .17f), dtype);
      for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = .4f * std::cos(float(i) * .23f);
      StorageView expected({rows, experts});
      for (dim_t r = 0; r < rows; ++r)
        for (dim_t e = 0; e < experts; ++e) {
          double sum = 0;
          for (dim_t k = 0; k < hidden; ++k)
            sum += double(inputs[r * hidden + k]) * weights[e * hidden + k];
          expected.data<float>()[r * experts + e] = sum;
        }
      auto x = StorageView({rows, hidden}, inputs).to(dtype).to(Device::MPS);
      StorageView router({experts, hidden}, weights, Device::MPS),
          actual({rows, experts}, DataType::FLOAT32, Device::MPS);
      mps::moe_router(dtype, x.buffer(), router.data<float>(), actual.data<float>(), rows, experts,
                      hidden);
      expect_storage_eq(actual, expected, 2e-6f);
    }
}

TEST(MPSBackendTest, MoeRouterNearCutoffUsesActualInputPrecision) {
  // Rounding the hidden state, rather than a faulty TopK, can change the
  // selected expert. Keep router scores in FP32 even for FP16 activations.
  const std::vector<float> coefficients = {.1f, 0.f, -.950008f, 1.f, .05f, 0.f, -.1f, 0.f};
  StorageView router({4, 2}, coefficients, Device::MPS);
  for (auto dtype : {DataType::FLOAT32, DataType::FLOAT16})
    for (dim_t rows : {7, 32, 33, 64, 65}) {
      SCOPED_TRACE(::testing::Message() << int(dtype) << ' ' << rows);
      std::vector<float> values(rows * 2);
      for (dim_t row = 0; row < rows; ++row) {
        values[row * 2] = 1.f;
        values[row * 2 + 1] = 1.0001f;
      }
      auto host = StorageView({rows, 2}, values).to(dtype).to_float32();
      StorageView expected({rows, 4});
      for (dim_t row = 0; row < rows; ++row)
        for (dim_t expert = 0; expert < 4; ++expert)
          expected.data<float>()[row * 4 + expert] =
              double(host.data<float>()[row * 2]) * coefficients[expert * 2] +
              double(host.data<float>()[row * 2 + 1]) * coefficients[expert * 2 + 1];
      auto input = host.to(dtype).to(Device::MPS);
      StorageView scores({rows, 4}, DataType::FLOAT32, Device::MPS),
          ids(DataType::INT32, Device::MPS), weights(DataType::FLOAT32, Device::MPS),
          expected_ids(DataType::INT32), expected_weights;
      mps::moe_router(dtype, input.buffer(), router.data<float>(), scores.data<float>(), rows, 4,
                      2);
      ops::MoeTopK{2}(scores, ids, weights);
      ops::MoeTopK{2}(expected, expected_ids, expected_weights);
      expect_storage_eq(scores, expected, 1e-7f);
      expect_storage_eq(ids, expected_ids);
      expect_storage_eq(weights, expected_weights, 1e-7f);
      EXPECT_EQ(expected_ids.data<int32_t>()[1], dtype == DataType::FLOAT32 ? 1 : 2);
      if (dtype == DataType::FLOAT16) {
        StorageView rounded_ids(DataType::INT32), rounded_weights;
        ops::MoeTopK{2}(expected.to_float16().to_float32(), rounded_ids, rounded_weights);
        // Casting scores to half erases the margin and wrongly prefers ID 1.
        EXPECT_EQ(rounded_ids.data<int32_t>()[1], 1);
      }
    }
}

TEST(MPSBackendTest, MoeCompleteExpertExecutionMatchesIndependentReference) {
  constexpr dim_t experts = 4;
  for (const auto &shape : {Shape{13, 17}, Shape{32, 48}, Shape{64, 72}}) {
    const dim_t hidden = shape[0], intermediate = shape[1];
    for (auto dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16})
      for (dim_t rows : {1, 2, 7, 8, 9, 33, 65})
        for (dim_t topk : {1, 2, 4}) {
          // The aligned shape exercises the FP16 vector reduction. Retain the
          // existing FP32/BF16 reference geometries and absolute error bounds.
          if (hidden == 64 && (dtype != DataType::FLOAT16 || rows > 8))
            continue;
          SCOPED_TRACE(::testing::Message()
                       << int(dtype) << ' ' << rows << ' ' << topk << ' ' << hidden);
          auto make_signal = [&](Shape shape, float scale, float phase) {
            // Normalize fan-in in the new geometry; retain the original
            // fixtures and absolute error budgets unchanged.
            if (hidden == 32)
              scale *= std::sqrt(13.f / float(shape.back()));
            dim_t n =
                std::accumulate(shape.begin(), shape.end(), dim_t(1), std::multiplies<dim_t>());
            std::vector<float> data(n);
            for (dim_t i = 0; i < n; ++i)
              data[i] = scale * std::sin(float(i) * .17f + phase);
            return StorageView(shape, data).to(dtype);
          };
          auto x = make_signal({rows, hidden}, .5f, .2f);
          std::vector<std::array<StorageView, 3>> host, gpu;
          host.reserve(experts);
          gpu.reserve(experts);
          for (dim_t e = 0; e < experts; ++e) {
            host.push_back({make_signal({intermediate, hidden}, .2f, e * .3f),
                            make_signal({intermediate, hidden}, .3f, e * .7f),
                            make_signal({hidden, intermediate}, .4f, e * .5f)});
            if (topk < experts && e >= 2)
              for (auto &matrix : host.back())
                matrix = StorageView(matrix.shape(),
                                     std::vector<float>(matrix.size(),
                                                        std::numeric_limits<float>::quiet_NaN()))
                             .to(dtype);
            gpu.push_back({host.back()[0].to(Device::MPS), host.back()[1].to(Device::MPS),
                           host.back()[2].to(Device::MPS)});
          }
          std::vector<std::array<const StorageView *, 3>> weights;
          for (const auto &matrices : gpu)
            weights.push_back({&matrices[0], &matrices[1], &matrices[2]});
          StorageView logits({rows, experts});
          for (dim_t r = 0; r < rows; ++r)
            for (dim_t e = 0; e < experts; ++e)
              logits.data<float>()[r * experts + e] =
                  e < 2 ? float((r + e) % 3) : -100.f - float(e);
          StorageView ids(DataType::INT32), probabilities;
          ops::MoeTopK{topk}(logits, ids, probabilities);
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
          auto xgpu = x.to(Device::MPS), igpu = ids.to(Device::MPS),
               pgpu = probabilities.to(Device::MPS);
          for (bool force_gemv : {false, true}) {
            StorageView actual(dtype, Device::MPS);
            mps::moe_forward(xgpu, igpu, pgpu, weights, actual, force_gemv);
            expect_storage_eq(actual.to_float32(), StorageView({rows, hidden}, reference),
                              dtype == DataType::FLOAT32   ? 2e-6f
                              : dtype == DataType::FLOAT16 ? .002f
                                                           : .02f);
            if (rows <= 8) {
              StorageView grouped(dtype, Device::MPS);
              mps::moe_forward(xgpu, igpu, pgpu, weights, grouped, force_gemv, false, nullptr,
                               true);
              // Changing dispatch and workspace order must preserve every
              // dtype rounding boundary, including the expert-order reduction.
              expect_storage_eq(actual, grouped);
            }
          }
        }
  }
}

TEST(MPSBackendTest, MoeDispatchPlanPreservesEveryAssignmentAndEmptyExperts) {
  constexpr dim_t experts = 4, topk = 2;
  for (dim_t rows : {1, 7, 33, 64, 65, 128, 129}) {
    SCOPED_TRACE(rows);
    std::vector<int32_t> selected(rows * topk);
    for (dim_t r = 0; r < rows; ++r) {
      selected[r * topk] = r % 3;
      selected[r * topk + 1] = (r + 1) % 3;
    }
    StorageView ids({rows, topk}, selected, Device::MPS),
        offsets({experts + 1}, DataType::INT32, Device::MPS),
        permutation({rows * topk}, DataType::INT32, Device::MPS),
        inverse(permutation.shape(), DataType::INT32, Device::MPS),
        indirect({experts, 6}, DataType::INT32, Device::MPS);
    for (bool decode : {false, true}) {
      mps::moe_dispatch_plan(ids.data<int32_t>(), offsets.data<int32_t>(),
                             permutation.data<int32_t>(), inverse.data<int32_t>(),
                             indirect.data<int32_t>(), rows, experts, topk, 13, 17, decode);
      const auto off = offsets.to_vector<int32_t>(), perm = permutation.to_vector<int32_t>(),
                 inv = inverse.to_vector<int32_t>(), grids = indirect.to_vector<int32_t>();
      EXPECT_EQ(off.front(), 0);
      EXPECT_EQ(off.back(), rows * topk);
      EXPECT_EQ(off[3], off[4]);
      std::vector<int32_t> seen(rows * topk, 0);
      for (dim_t e = 0; e < experts; ++e) {
        const dim_t count = off[e + 1] - off[e];
        for (dim_t stage = 0; stage < 2; ++stage) {
          const dim_t columns = stage ? 13 : 17, tile = decode ? 8 : 32;
          EXPECT_EQ(grids[e * 6 + stage * 3], count ? (columns + tile - 1) / tile : 1);
          EXPECT_EQ(grids[e * 6 + stage * 3 + 1], count ? (decode ? count : (count + 15) / 16) : 1);
          EXPECT_EQ(grids[e * 6 + stage * 3 + 2], 1);
        }
        for (dim_t i = off[e]; i < off[e + 1]; ++i) {
          ASSERT_GE(perm[i], 0);
          ASSERT_LT(perm[i], rows * topk);
          ++seen[perm[i]];
          EXPECT_EQ(selected[perm[i]], e);
          EXPECT_EQ(inv[perm[i]], i);
          if (i > off[e])
            EXPECT_LT(perm[i - 1], perm[i]);
        }
      }
      for (auto count : seen)
        EXPECT_EQ(count, 1);
    }
  }
}

TEST(MPSBackendTest, UnnormalizedMoeRoutingMatchesIndependentFullSoftmax) {
  const float inf = std::numeric_limits<float>::infinity();
  StorageView host({4, 5},
                   std::vector<float>{0,   1,   2,   3, 4,    0,    0,    0,    0,    0,
                                      inf, inf, inf, 0, -inf, -inf, -inf, -inf, -inf, -inf});
  for (auto device : {Device::CPU, Device::MPS})
    for (dim_t k : {1, 2, 5}) {
      auto input = host.to(device);
      StorageView ids(DataType::INT32, device), weights(DataType::FLOAT32, device);
      ops::MoeTopK(k, false)(input, ids, weights);
      auto result = weights.to(Device::CPU);
      auto indices = ids.to(Device::CPU);
      double denom = 0;
      for (int e = 0; e < 5; ++e)
        denom += std::exp(double(e) - 4);
      for (dim_t j = 0; j < k; ++j) {
        EXPECT_NEAR(result.data<float>()[j], std::exp(-double(j)) / denom, 1e-7);
        EXPECT_NEAR(result.data<float>()[k + j], .2, 1e-7);
        EXPECT_NEAR(result.data<float>()[2 * k + j], j < 3 ? 1. / 3 : 0, 1e-7);
        EXPECT_EQ(result.data<float>()[3 * k + j], 0);
        EXPECT_EQ(indices.data<int32_t>()[j], 4 - j);
      }
    }
}

namespace {
  struct AwqExpertFixture {
    StorageView packed, scales, zeros, unpacked;
    AwqExpertFixture(dim_t n, dim_t k, dim_t group, bool gemv)
        : packed(gemv ? Shape{n, k / 8} : Shape{k, n / 8}, int32_t(0)),
          scales(gemv ? Shape{n, ((k / group + 7) / 8) * 8} : Shape{k / group, n}, float16_t(0)),
          zeros(gemv ? Shape{n, (k / group + 7) / 8} : Shape{k / group, n / 8}, int32_t(0)),
          unpacked({n, k}, DataType::FLOAT16) {
      for (dim_t c = 0; c < n; ++c) {
        for (dim_t g = 0; g < k / group; ++g) {
          const auto scale = float16_t(float((c + g) % 3 + 1) / 1024.f);
          const uint32_t zero = (c + g * 3) % 16;
          scales.data<float16_t>()[gemv ? c * scales.dim(1) + g : g * n + c] = scale;
          const auto shift = gemv ? (g % 8) * 4 : ((c % 8) / 2 + (c % 2) * 4) * 4;
          reinterpret_cast<uint32_t *>(
              zeros.buffer())[gemv ? c * zeros.dim(1) + g / 8 : g * (n / 8) + c / 8] |= zero
                                                                                        << shift;
          for (dim_t d = g * group; d < (g + 1) * group; ++d) {
            const uint32_t code = (c * 7 + d * 3) % 16;
            const auto bits = gemv ? (d % 8) * 4 : ((c % 8) / 2 + (c % 2) * 4) * 4;
            reinterpret_cast<uint32_t *>(
                packed.buffer())[gemv ? c * (k / 8) + d / 8 : d * (n / 8) + c / 8] |= code << bits;
            unpacked.data<float16_t>()[c * k + d] =
                float16_t((int(code) - int(zero)) * float(scale));
          }
        }
      }
    }
  };
} // namespace

TEST(MPSBackendTest, AwqSharedExpertBypassesRoutingAndSupportsFloatingProjections) {
  constexpr dim_t hidden = 128, intermediate = 256, group = 64;
  for (bool gemv : {false, true}) {
    AwqExpertFixture gate(intermediate, hidden, group, gemv),
      up(intermediate, hidden, group, gemv), down(hidden, intermediate, group, gemv);
    std::array<StorageView, 3> packed{gate.packed.to(Device::MPS), up.packed.to(Device::MPS),
                                    down.packed.to(Device::MPS)},
      floating{gate.unpacked.to(Device::MPS), up.unpacked.to(Device::MPS), down.unpacked.to(Device::MPS)},
      scales{gate.scales.to(Device::MPS), up.scales.to(Device::MPS), down.scales.to(Device::MPS)},
      zeros{gate.zeros.to(Device::MPS), up.zeros.to(Device::MPS), down.zeros.to(Device::MPS)};
    ops::MoeExperts::Expert reference;
    reference.weights = {&floating[0], &floating[1], &floating[2]};
    for (int mask = 0; mask < 8; ++mask) {
      auto expert = reference;
      expert.quantization.group_size = group;
      expert.quantization.gemv_layout = gemv;
      for (size_t i = 0; i < 3; ++i)
        if (mask & (1 << i)) {
          expert.weights[i] = &packed[i];
          expert.quantization.scales[i] = &scales[i];
          expert.quantization.zeros[i] = &zeros[i];
        }
      ops::MoeExperts operation({expert});
      for (dim_t rows : {1, 9, 33, 65}) {
        SCOPED_TRACE(::testing::Message() << gemv << ' ' << mask << ' ' << rows);
        StorageView host({rows, hidden});
        for (dim_t i = 0; i < host.size(); ++i)
          host.data<float>()[i] = .2f * std::sin(float(i) * .17f);
        auto input = host.to_float16().to(Device::MPS);
        StorageView expected(DataType::FLOAT16, Device::MPS), shared(DataType::FLOAT16, Device::MPS),
          routed(DataType::FLOAT16, Device::MPS), ids({rows, 1}, int32_t(0), Device::MPS),
          probabilities({rows, 1}, 1.f, Device::MPS);
        reference(input, expected);
        for (int repeat = 0; repeat < 2; ++repeat) {
          operation(input, shared);
          operation(input, ids, probabilities, routed);
          expect_storage_eq(shared.to_float32(), expected.to_float32(), .002f);
          expect_storage_eq(shared, routed);
        }
      }
    }
  }
}

TEST(MPSBackendTest, BatchedExpertProjectionBarriersPreserveUneven128ExpertLoads) {
  constexpr dim_t count = 128, hidden = 13, intermediate = 17;
  for (auto dtype : {DataType::FLOAT32, DataType::FLOAT16, DataType::BFLOAT16}) {
    std::vector<std::array<StorageView, 3>> storage;
    storage.reserve(count);
    std::vector<std::array<const StorageView*, 3>> experts;
    for (dim_t e = 0; e < count; ++e) {
      const float gate = e <= 1 || e >= 126 ? .01f * (1 + e % 5)
        : std::numeric_limits<float>::quiet_NaN();
      storage.push_back({StorageView({intermediate, hidden}, gate).to(dtype).to(Device::MPS),
                         StorageView({intermediate, hidden}, .02f).to(dtype).to(Device::MPS),
                         StorageView({hidden, intermediate}, .03f).to(dtype).to(Device::MPS)});
      experts.push_back({&storage.back()[0], &storage.back()[1], &storage.back()[2]});
    }
    for (dim_t rows : {1, 9, 65, 129}) {
      SCOPED_TRACE(::testing::Message() << int(dtype) << ' ' << rows);
      if (rows == 129)
        for (dim_t e = 0; e < count; ++e)
          storage[e][0] = StorageView({intermediate, hidden}, .01f * (1 + e % 5))
            .to(dtype).to(Device::MPS);
      StorageView x({rows, hidden}, .2f), ids({rows, 2}, DataType::INT32),
        expected({rows, hidden});
      for (dim_t r = 0; r < rows; ++r) {
        float result = 0;
        for (dim_t slot = 0; slot < 2; ++slot) {
          const dim_t expert = rows == 129 ? (r * (slot ? 7 : 1) + slot) % count
            : r % 2 ? (slot ? 126 : 0) : (slot ? 127 : 1);
          ids.data<int32_t>()[r * 2 + slot] = expert;
          const auto round = [&](float value) { return moe_reference_round(value, dtype); };
          const float g = round(hidden * round(.2f) * round(.01f * (1 + expert % 5))),
            u = round(hidden * round(.2f) * round(.02f));
          const float activation = round(round(g / (1 + std::exp(-g))) * u);
          result = round(result + round(round(intermediate * activation * round(.03f)) * .5f));
        }
        for (dim_t d = 0; d < hidden; ++d)
          expected.data<float>()[r * hidden + d] = result;
      }
      auto input = x.to(dtype).to(Device::MPS), selected = ids.to(Device::MPS);
      StorageView probabilities({rows, 2}, .5f, Device::MPS), output(dtype, Device::MPS);
      for (int repeat = 0; repeat < 3; ++repeat) {
        mps::moe_forward(input, selected, probabilities, experts, output);
        expect_storage_eq(output.to_float32(), expected, dtype == DataType::BFLOAT16 ? 1e-4f : 1e-6f);
      }
    }
  }
}

TEST(MPSBackendTest, AwqExpertsMatchFloatingReferenceAcrossLayoutsAndDispatches) {
  constexpr dim_t count = 4, hidden = 128, intermediate = 256;
  for (bool gemv : {false, true})
    for (dim_t group : {32, 64, 128}) {
      std::vector<std::array<StorageView, 3>> packed, scales, zeros, unpacked;
      for (dim_t e = 0; e < count; ++e) {
        AwqExpertFixture gate(intermediate, hidden, group, gemv),
            up(intermediate, hidden, group, gemv), down(hidden, intermediate, group, gemv);
        packed.push_back(
            {gate.packed.to(Device::MPS), up.packed.to(Device::MPS), down.packed.to(Device::MPS)});
        scales.push_back(
            {gate.scales.to(Device::MPS), up.scales.to(Device::MPS), down.scales.to(Device::MPS)});
        zeros.push_back(
            {gate.zeros.to(Device::MPS), up.zeros.to(Device::MPS), down.zeros.to(Device::MPS)});
        unpacked.push_back({gate.unpacked.to(Device::MPS), up.unpacked.to(Device::MPS),
                            down.unpacked.to(Device::MPS)});
      }
      std::vector<std::array<const StorageView *, 3>> weights, reference_weights;
      std::vector<mps::ExpertQuantization> quantization;
      for (dim_t e = 0; e < count; ++e) {
        weights.push_back({&packed[e][0], &packed[e][1], &packed[e][2]});
        reference_weights.push_back({&unpacked[e][0], &unpacked[e][1], &unpacked[e][2]});
        mps::ExpertQuantization q;
        q.scales = {&scales[e][0], &scales[e][1], &scales[e][2]};
        q.zeros = {&zeros[e][0], &zeros[e][1], &zeros[e][2]};
        q.group_size = group;
        q.gemv_layout = gemv;
        quantization.push_back(q);
      }
      for (dim_t rows : {1, 9, 33, 65}) {
        SCOPED_TRACE(::testing::Message() << gemv << ' ' << group << ' ' << rows);
        StorageView x({rows, hidden});
        for (dim_t i = 0; i < x.size(); ++i)
          x.data<float>()[i] = .2f * std::sin(float(i) * .17f);
        std::vector<int32_t> selected(rows * 2);
        for (dim_t r = 0; r < rows; ++r) {
          selected[r * 2] = 0;
          selected[r * 2 + 1] = r % 7 ? 1 : 2;
        }
        auto input = x.to_float16().to(Device::MPS);
        StorageView ids({rows, 2}, selected, Device::MPS),
            probabilities({rows, 2}, .5f, Device::MPS), reference(DataType::FLOAT16, Device::MPS),
            result(DataType::FLOAT16, Device::MPS);
        mps::moe_forward(input, ids, probabilities, reference_weights, reference);
        for (bool force_gemv : {false, true})
          for (bool small_tiles : {false, true}) {
            mps::moe_forward(input, ids, probabilities, weights, result, force_gemv, small_tiles,
                             &quantization);
            expect_storage_eq(result.to_float32(), reference.to_float32(), .002f);
          }
        auto invalid = quantization;
        invalid[0].group_size = 0;
        EXPECT_THROW(
            mps::moe_forward(input, ids, probabilities, weights, result, false, false, &invalid),
            std::invalid_argument);
      }
    }
}
