#pragma once

#include <chrono>
#include <iostream>
#include <vector>

#include "ctranslate2/devices.h"

// Extra arguments select a device and per-call synchronization. Return the
// average wall time so related operations can report a paired speedup.
template <typename Function>
double benchmark_call(const char* name, Function&& function, size_t samples,
                      ctranslate2::Device device = ctranslate2::Device::CPU,
                      bool synchronize_each = false) {
  if (!samples)
    throw std::invalid_argument("Benchmark samples must be positive");
  const auto sync = [&] { ctranslate2::synchronize_stream(device); };
  std::cerr << "benchmarking " << name << std::endl;
  for (size_t i = 0; i < 10; ++i)
    function();
  sync();
  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < samples; ++i) {
    function();
    if (synchronize_each)
      sync();
  }
  sync();
  const double milliseconds = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - start).count() / samples;
  std::cerr << "avg   " << milliseconds << " ms" << std::endl;
  return milliseconds;
}

#define BENCHMARK(fun_call, ...) \
  benchmark_call(#fun_call, [&] { fun_call; }, __VA_ARGS__)

inline
std::vector<float> rand_vector(int size) {
  std::vector<float> vec(size);
  for (size_t i = 0; i < vec.size(); ++i)
    vec[i] = rand();
  return vec;
}

template <typename T>
double abs_diff(const std::vector<T>& a, const std::vector<T>& b) {
  double diff = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    diff += static_cast<double>(abs(a[i] - b[i]));
  }
  return diff;
}
