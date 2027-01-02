#include <cmath>
#include <cstddef>
#include <vector>

#include "gtest/gtest.h"

#include "cpu/cpu_info.h"
#include "cpu/cpu_isa.h"
#include "cpu/kernels.h"

namespace {

  struct KernelOutputs {
    std::vector<float> add, exp, gelu_tanh, softmax;
    float sum = 0.f;

    explicit KernelOutputs(std::size_t n = 0)
      : add(n), exp(n), gelu_tanh(n), softmax(n) {}
  };

  template <ctranslate2::cpu::CpuIsa ISA>
  KernelOutputs run_kernels(const std::vector<float>& a, const std::vector<float>& b) {
    const auto n = static_cast<ctranslate2::dim_t>(a.size());
    KernelOutputs out(a.size());
    ctranslate2::cpu::add<ISA>(a.data(), b.data(), out.add.data(), n);
    ctranslate2::cpu::exp<ISA>(a.data(), out.exp.data(), n);
    ctranslate2::cpu::gelu_tanh<ISA>(a.data(), out.gelu_tanh.data(), n);
    ctranslate2::cpu::softmax<ISA>(a.data(), nullptr, out.softmax.data(), 1, n, false);
    out.sum = ctranslate2::cpu::reduce_sum<ISA>(a.data(), n);
    return out;
  }

  KernelOutputs compute_reference(const std::vector<float>& a, const std::vector<float>& b) {
    KernelOutputs ref(a.size());
    float max_a = a[0];
    for (float x : a)
      max_a = x > max_a ? x : max_a;
    float exp_sum = 0.f;
    for (std::size_t i = 0; i < a.size(); ++i) {
      const float x = a[i];
      ref.add[i] = x + b[i];
      ref.exp[i] = std::exp(x);
      ref.gelu_tanh[i] =
        0.5f * x * (1.f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
      ref.softmax[i] = std::exp(x - max_a);
      exp_sum += ref.softmax[i];
      ref.sum += x;
    }
    for (float& v : ref.softmax)
      v /= exp_sum;
    return ref;
  }

  void expect_parity(const KernelOutputs& got, const KernelOutputs& ref) {
    ASSERT_EQ(got.add.size(), ref.add.size());
    for (std::size_t i = 0; i < ref.add.size(); ++i) {
      EXPECT_NEAR(got.add[i], ref.add[i], 1e-6f) << "add mismatch at " << i;
      EXPECT_NEAR(got.exp[i], ref.exp[i], 1e-4f) << "exp mismatch at " << i;
      EXPECT_NEAR(got.gelu_tanh[i], ref.gelu_tanh[i], 1e-5f) << "gelu_tanh mismatch at " << i;
      EXPECT_NEAR(got.softmax[i], ref.softmax[i], 1e-5f) << "softmax mismatch at " << i;
    }
    EXPECT_NEAR(got.sum, ref.sum, 1e-5f);
  }

  TEST(CpuDispatchTest, CompiledIsaKernels) {
    using namespace ctranslate2;
    // Non-multiple of 4, 8, and 16 to cover both SIMD loops and scalar tails.
    constexpr std::size_t size = 19;
    std::vector<float> a(size), b(size);
    for (std::size_t i = 0; i < size; ++i) {
      a[i] = -2.0f + 0.22f * static_cast<float>(i);
      b[i] = 1.5f - 0.17f * static_cast<float>(i);
    }

    KernelOutputs dispatched;
    CPU_ISA_DISPATCH((dispatched = run_kernels<ISA>(a, b)));

#ifdef CT2_WITH_CPU_DISPATCH
    const auto generic = run_kernels<cpu::CpuIsa::GENERIC>(a, b);
    expect_parity(generic, compute_reference(a, b));
    expect_parity(dispatched, generic);
#  if defined(CT2_X86_BUILD)
    if (cpu::cpu_supports_avx())
      expect_parity(run_kernels<cpu::CpuIsa::AVX>(a, b), generic);
    if (cpu::cpu_supports_avx2())
      expect_parity(run_kernels<cpu::CpuIsa::AVX2>(a, b), generic);
    if (cpu::cpu_supports_avx512())
      expect_parity(run_kernels<cpu::CpuIsa::AVX512>(a, b), generic);
#  elif defined(CT2_ARM64_BUILD)
    if (cpu::cpu_supports_neon())
      expect_parity(run_kernels<cpu::CpuIsa::NEON>(a, b), generic);
#  endif
#else
    expect_parity(dispatched, compute_reference(a, b));
#endif
  }

}
