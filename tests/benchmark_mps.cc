#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "ctranslate2/devices.h"
#include "ctranslate2/ops/ops.h"
#include "mps/kernels.h"

using namespace ctranslate2;

namespace {

size_t samples_from_env(size_t default_value) {
  const char* value = std::getenv("CT2_MPS_BENCH_SAMPLES");
  if (!value || value[0] == '\0')
    return default_value;
  return std::max<size_t>(1, std::strtoull(value, nullptr, 10));
}

template <typename Function>
double benchmark(Function&& function, size_t samples) {
  for (size_t i = 0; i < 5; ++i)
    function();
  synchronize_device(Device::MPS, 0);

  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < samples; ++i)
    function();
  synchronize_device(Device::MPS, 0);
  const auto end = std::chrono::steady_clock::now();
  const auto microseconds =
    std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
  return static_cast<double>(microseconds) / static_cast<double>(samples) / 1000.0;
}

void print_result(const std::string& name, double milliseconds, size_t samples) {
  std::cout << std::left << std::setw(24) << name
            << " avg_ms=" << std::fixed << std::setprecision(6) << milliseconds
            << " samples=" << samples << '\n';
}

void benchmark_decode_gemm() {
  const size_t samples = samples_from_env(200);
  StorageView input({1, 512}, float16_t(0.01f), Device::MPS);
  StorageView weight({2048, 512}, float16_t(0.01f), Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  const ops::Gemm gemm(1, 0, false, true);
  print_result("fp16_decode_gemm",
               benchmark([&]() { gemm(input, weight, output); }, samples),
               samples);
}

void benchmark_vocab_gemm() {
  const size_t samples = samples_from_env(50);
  StorageView input({1, 512}, float16_t(0.01f), Device::MPS);
  StorageView weight({64176, 512}, float16_t(0.01f), Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  const ops::Gemm gemm(1, 0, false, true);
  print_result("fp16_vocab_gemm",
               benchmark([&]() { gemm(input, weight, output); }, samples),
               samples);
}

void benchmark_whisper_decode_gemms() {
  const size_t samples = samples_from_env(100);
  constexpr dim_t k = 1024;
  for (const dim_t n : {dim_t(1024), dim_t(3072), dim_t(4096), dim_t(51865)}) {
    StorageView input({1, k}, float16_t(0.01f), Device::MPS);
    StorageView weight({n, k}, float16_t(0.01f), Device::MPS);
    StorageView output(DataType::FLOAT16, Device::MPS);
    const ops::Gemm gemm(1, 0, false, true);
    print_result("whisper_gemv_1x" + std::to_string(n),
                 benchmark([&]() { gemm(input, weight, output); }, samples),
                 samples);
  }
}

void benchmark_prefill_gemm() {
  const size_t samples = samples_from_env(30);
  StorageView input({128, 512}, float16_t(0.01f), Device::MPS);
  StorageView weight({2048, 512}, float16_t(0.01f), Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  const ops::Gemm gemm(1, 0, false, true);
  print_result("fp16_prefill_gemm",
               benchmark([&]() { gemm(input, weight, output); }, samples),
               samples);
}

void benchmark_flash_decode() {
  const size_t samples = samples_from_env(100);
  constexpr dim_t heads = 16, kv_heads = 8, depth = 128;
  for (dim_t keys :
       {dim_t(512), dim_t(2048), dim_t(4096), dim_t(8192), dim_t(16384)}) {
    StorageView q({1, heads, 1, depth}, float16_t(.01f), Device::MPS);
    StorageView k({1, heads, keys, depth}, float16_t(.02f), Device::MPS);
    StorageView v(k.shape(), float16_t(.03f), Device::MPS);
    StorageView scores(DataType::FLOAT16, Device::MPS), output(DataType::FLOAT16, Device::MPS);
    const float scale = 1.f / std::sqrt(float(depth));
    print_result("generic_attention_" + std::to_string(keys), benchmark([&]() {
      ops::MatMul(false, true, scale)(q, k, scores);
      ops::SoftMax()(scores, scores);
      ops::MatMul()(scores, v, output);
    }, samples), samples);
    StorageView compact_k({1, keys, kv_heads, depth}, float16_t(.02f), Device::MPS);
    StorageView compact_v(compact_k.shape(), float16_t(.03f), Device::MPS);
    StorageView partials({1, heads, (keys+255)/256, depth+2}, DataType::FLOAT32, Device::MPS);
    output.resize_as(q);
    print_result("native_flash_decode_" + std::to_string(keys), benchmark([&]() {
      if (!mps::flash_decode(DataType::FLOAT16, q.buffer(), compact_k.buffer(), compact_v.buffer(),
                             nullptr, output.buffer(), partials.data<float>(), partials.size(),
                             1, heads, kv_heads, keys, keys, depth, scale, keys-1))
        throw std::runtime_error("Flash decode shape not supported on this device");
    }, samples), samples);
    for (unsigned bits : {8u, 5u, 4u}) {
      StorageView packed_k(
          {1, keys, kv_heads, mps::packed_kv_row_bytes(depth, bits)},
          DataType::INT8, Device::MPS);
      StorageView packed_v(packed_k.shape(), DataType::INT8, Device::MPS);
      mps::append_quantized_kv(compact_k.buffer(), compact_v.buffer(), nullptr,
                               nullptr, packed_k.buffer(), packed_v.buffer(), 1,
                               keys, kv_heads, depth, 0, 0, keys, true, bits);
      print_result(
          "flash_int" + std::to_string(bits) + "_" + std::to_string(keys),
          benchmark(
              [&]() {
                if (!mps::flash_decode(
                        DataType::FLOAT16, q.buffer(), packed_k.buffer(),
                        packed_v.buffer(), nullptr, output.buffer(),
                        partials.data<float>(), partials.size(), 1, heads,
                        kv_heads, keys, keys, depth, scale, keys - 1, 0, true,
                        1, true, true, bits))
                  throw std::runtime_error(
                      "Quantized cache decode unsupported");
              },
              samples),
          samples);
    }
  }
}

void benchmark_marian_batch_gemms() {
  const size_t samples = samples_from_env(50);
  const std::vector<dim_t> output_sizes = {512, 1536, 2048, 58104};
  for (const dim_t m : {dim_t(4), dim_t(128)}) {
    for (const dim_t n : output_sizes) {
      StorageView input({m, 512}, float16_t(0.01f), Device::MPS);
      StorageView weight({n, 512}, float16_t(0.01f), Device::MPS);
      StorageView output(DataType::FLOAT16, Device::MPS);
      const ops::Gemm gemm(1, 0, false, true);
      print_result("fp16_gemm_" + std::to_string(m) + "x" + std::to_string(n),
                   benchmark([&]() { gemm(input, weight, output); }, samples),
                   samples);
    }
  }

  const ops::ActivationType swish = ops::ActivationType::Swish;
  for (const dim_t n : {dim_t(512), dim_t(1536), dim_t(2048)}) {
    StorageView input({128, 512}, float16_t(0.01f), Device::MPS);
    StorageView weight({n, 512}, float16_t(0.01f), Device::MPS);
    StorageView bias({n}, float16_t(0.01f), Device::MPS);
    StorageView output(DataType::FLOAT16, Device::MPS);
    const ops::Gemm gemm(1, 0, false, true, false, false,
                         n == 2048 ? &swish : nullptr);
    print_result("fp16_epilogue_128x" + std::to_string(n),
                 benchmark([&]() { gemm(input, weight, output, nullptr, &bias); }, samples),
                 samples);
  }
}

void benchmark_topk() {
  const size_t samples = samples_from_env(300);
  StorageView input({1, 51865}, float16_t(0.01f), Device::MPS);
  StorageView values(DataType::FLOAT16, Device::MPS);
  StorageView indices(DataType::INT32, Device::MPS);
  const ops::TopK topk(1);
  print_result("fp16_argmax",
               benchmark([&]() { topk(input, values, indices); }, samples),
               samples);
}

void benchmark_timestamp_rules() {
  const size_t samples = samples_from_env(100);
  constexpr dim_t vocabulary_size = 51865, timestamp_begin = 50364;
  for (const dim_t rows : {1, 5, 8, 40}) {
    StorageView input({rows, vocabulary_size}, float16_t(0.f), Device::MPS);
    StorageView logits(DataType::FLOAT16, Device::MPS);
    std::vector<int32_t> ranges(rows * ops::TimestampRules::rule_size, 0);
    for (dim_t row = 0; row < rows; ++row) {
      ranges[row * ops::TimestampRules::rule_size] = timestamp_begin - 1;
      ranges[row * ops::TimestampRules::rule_size + 1] = timestamp_begin;
      ranges[row * ops::TimestampRules::rule_size + 6] = 1;
    }
    const StorageView rules({rows, ops::TimestampRules::rule_size}, ranges, Device::MPS);
    const ops::TimestampRules op(timestamp_begin, vocabulary_size - 1,
                                std::numeric_limits<float>::lowest());
    print_result("fp16_timestamp_rules_" + std::to_string(rows),
                 benchmark([&]() { logits.copy_from(input); op(logits, rules); }, samples),
                 samples);
  }
}

void benchmark_beam_topk() {
  const size_t samples = samples_from_env(50);
  constexpr dim_t batch_size = 32;
  constexpr dim_t beam_size = 4;
  constexpr dim_t vocabulary_size = 58104;
  constexpr dim_t candidates = 8;
  StorageView input({batch_size, beam_size * vocabulary_size},
                    float16_t(0.01f),
                    Device::MPS);
  StorageView values(DataType::FLOAT16, Device::MPS);
  StorageView indices(DataType::INT32, Device::MPS);
  const ops::TopK topk(candidates);
  print_result("fp16_beam_topk_b32",
               benchmark([&]() { topk(input, values, indices); }, samples),
               samples);
}

void benchmark_beam_logsoftmax() {
  const size_t samples = samples_from_env(50);
  constexpr dim_t rows = 128;
  constexpr dim_t vocabulary_size = 58104;
  StorageView input({rows, vocabulary_size}, float16_t(0.01f), Device::MPS);
  print_result("fp16_logsoftmax_128x58k",
               benchmark([&]() { ops::LogSoftMax()(input); }, samples),
               samples);
}

void benchmark_batched_vocab_gemm() {
  const size_t samples = samples_from_env(20);
  StorageView input({128, 512}, float16_t(0.01f), Device::MPS);
  StorageView weight({58104, 512}, float16_t(0.01f), Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  const ops::Gemm gemm(1, 0, false, true);
  print_result("fp16_vocab_gemm_m128",
               benchmark([&]() { gemm(input, weight, output); }, samples),
               samples);
}

// Compare the generic K/V gather with production live-prefix reordering,
// including temporary allocation and scratch reuse across the two caches.
// Tight live storage remains a reference layout, not a runtime layout change.
void benchmark_cache_reorder() {
  const size_t samples = samples_from_env(50);
  constexpr size_t trials = 7;
  constexpr dim_t beams = 5, heads = 20, depth = 64;
  StorageView parents({beams}, std::vector<int32_t>{4, 0, 4, 1, 3}, Device::MPS);
  for (dim_t live : {16, 64, 128}) {
    for (dim_t capacity : {live, dim_t(512), dim_t(1024), dim_t(2048)}) {
      for (bool compact : {false, true}) {
        StorageView keys({beams, capacity, heads, depth}, float16_t(.1f), Device::MPS);
        StorageView values(keys.shape(), float16_t(.2f), Device::MPS);
        std::vector<double> times;
        for (size_t trial = 0; trial < trials; ++trial)
          times.push_back(benchmark([&]() {
            if (compact) {
              StorageView scratch;
              mps::gather_compact_kv_inplace(keys, parents, live, scratch);
              mps::gather_compact_kv_inplace(values, parents, live, scratch);
            } else {
              ops::Gather()(keys, parents);
              ops::Gather()(values, parents);
            }
          }, samples));
        std::sort(times.begin(), times.end());
        std::cout << "kv_beam_reorder live=" << live << " capacity=" << capacity
                  << " path=" << (compact ? "live" : "generic")
                  << " beams=" << beams << " heads=" << heads << " depth=" << depth
                  << " live_payload_bytes=" << 2 * beams * live * heads * depth * sizeof(float16_t)
                  << " gathered_payload_bytes="
                  << 2 * beams * (compact ? live : capacity) * heads * depth * sizeof(float16_t)
                  << " median_ms=" << std::fixed << std::setprecision(6) << times[trials / 2]
                  << " min_ms=" << times.front() << " max_ms=" << times.back()
                  << " trials=" << trials << " samples_per_trial=" << samples << '\n';
      }
    }
  }
}

void benchmark_concat() {
  const size_t samples = samples_from_env(500);
  std::vector<StorageView> storage;
  std::vector<const StorageView*> inputs;
  storage.reserve(8);
  inputs.reserve(8);
  for (size_t i = 0; i < 8; ++i) {
    storage.emplace_back(Shape{4, 128}, float16_t(i), Device::MPS);
    inputs.push_back(&storage.back());
  }
  StorageView output(DataType::FLOAT16, Device::MPS);
  const ops::Concat concat(0);
  print_result("fp16_concat_8way",
               benchmark([&]() { concat(inputs, output); }, samples),
               samples);
}

void benchmark_kv_gather() {
  const size_t samples = samples_from_env(200);
  // Whisper large-v3 self-attention cache, batch 1, beam 5.
  StorageView input({5, 512, 20, 64}, float16_t(.125f), Device::MPS);
  StorageView indices({5}, std::vector<int32_t>{4, 1, 1, 0, 3}, Device::MPS);
  StorageView output(input.shape(), DataType::FLOAT16, Device::MPS);
  for (const dim_t valid : {32, 64, 128, 384, 512}) {
    const auto suffix = "_n" + std::to_string(valid);
    print_result("kv_gather_full" + suffix,
                 benchmark([&]() { ops::Gather()(input, indices, output); }, samples),
                 samples);
    print_result("kv_gather_live" + suffix,
                 benchmark([&]() { mps::gather_compact_kv(input, indices, valid, output); },
                           samples),
                 samples);
  }
}

void benchmark_matrix_and_indexing() {
  const size_t samples = samples_from_env(20);
  for (DataType dtype : {DataType::FLOAT16, DataType::FLOAT32}) {
    const std::string prefix = dtype_name(dtype) + "_";
    StorageView x = StorageView({65, 512}, .01f).to(dtype).to(Device::MPS);
    StorageView w = StorageView({1025, 512}, .01f).to(dtype).to(Device::MPS);
    StorageView y(dtype, Device::MPS);
    print_result(prefix + "odd_gemm", benchmark([&]() {
      ops::Gemm(1, 0, false, true)(x, w, y);
    }, samples), samples);

    x = StorageView({12, 1500, 64}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "whisper_qk", benchmark([&]() {
      ops::MatMul(false, true)(x, x, y);
    }, samples), samples);

    w = x;
    x = StorageView({12, 5, 64}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "whisper_qk_beam5", benchmark([&]() {
      ops::MatMul(false, true)(x, w, y);
    }, samples), samples);
    x = StorageView({12, 5, 1500}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "whisper_pv_beam5", benchmark([&]() {
      ops::MatMul()(x, w, y);
    }, samples), samples);

    x = StorageView({2, 256, 151}, .01f).to(dtype).to(Device::MPS);
    w = StorageView({256, 256, 1}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "pointwise_conv", benchmark([&]() {
      ops::Conv1D()(x, w, y);
    }, samples), samples);

    x = StorageView({2, 80, 3000}, .01f).to(dtype).to(Device::MPS);
    w = StorageView({384, 80, 3}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "whisper_conv", benchmark([&]() {
      ops::Conv1D(1, 1)(x, w, y);
    }, samples), samples);

    x = StorageView({2, 32, 512, 128}, .01f).to(dtype).to(Device::MPS);
    print_result(prefix + "transpose_0213", benchmark([&]() {
      ops::Transpose({0, 2, 1, 3})(x, y);
    }, samples), samples);

    StorageView s = StorageView({512, 128}, .1f).to(dtype).to(Device::MPS);
    StorageView c = StorageView({512, 128}, .9f).to(dtype).to(Device::MPS);
    print_result(prefix + "rotary", benchmark([&]() {
      ops::Rotary(128, false)(x, s, c, y);
    }, samples), samples);
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  const std::string requested = argc > 1 ? argv[1] : "all";
  if (requested == "all" || requested == "decode")
    benchmark_decode_gemm();
  if (requested == "all" || requested == "vocab")
    benchmark_vocab_gemm();
  if (requested == "all" || requested == "whisper-decode")
    benchmark_whisper_decode_gemms();
  if (requested == "all" || requested == "prefill")
    benchmark_prefill_gemm();
  if (requested == "all" || requested == "flash-decode")
    benchmark_flash_decode();
  if (requested == "all" || requested == "marian-batch")
    benchmark_marian_batch_gemms();
  if (requested == "all" || requested == "topk")
    benchmark_topk();
  if (requested == "all" || requested == "timestamps")
    benchmark_timestamp_rules();
  if (requested == "all" || requested == "beam") {
    benchmark_batched_vocab_gemm();
    benchmark_beam_logsoftmax();
    benchmark_beam_topk();
  }
  if (requested == "kv-beam-reorder")
    benchmark_cache_reorder();
  if (requested == "all" || requested == "concat")
    benchmark_concat();
  if (requested == "all" || requested == "kv-gather")
    benchmark_kv_gather();
  if (requested == "matrix-indexing")
    benchmark_matrix_and_indexing();
  return 0;
}
