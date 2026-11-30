#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "cpu/cpu_isa.h"
#include "ctranslate2/ops/layer_norm.h"
#include "ctranslate2/primitives.h"

int main() {
  using namespace ctranslate2;

  std::cout << "CPU ISA: " << cpu::isa_to_str(cpu::get_cpu_isa()) << std::endl;

  // Exercise the scalar and SIMD add paths, including a partial vector.
  std::array<float, 33> values;
  values.fill(1.f);
  primitives<Device::CPU>::add(2.f, values.data(), values.size());
  for (const float value : values) {
    if (value != 3.f)
      return 1;
  }

  const StorageView input({1, 2}, std::vector<float>{1.f, 3.f});
  const StorageView gamma({2}, std::vector<float>{1.f, 1.f});
  const StorageView beta({2}, std::vector<float>{0.f, 0.f});
  StorageView output;
  ops::LayerNorm(-1, 0.f)(beta, gamma, input, output);
  const auto* result = output.data<float>();
  if (!(std::abs(result[0] + 1.f) < 1e-6f && std::abs(result[1] - 1.f) < 1e-6f))
    return 1;

  // AVX and AVX2 use the same vector type, but only AVX2 uses FMA here.
  values.fill(1.f);
  primitives<Device::CPU>::gelu_tanh(values.data(), values.data(), values.size());
  for (const float value : values) {
    if (!(std::abs(value - 0.841192f) < 1e-4f))
      return 1;
  }
  return 0;
}
