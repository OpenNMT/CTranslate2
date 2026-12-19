#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

#include "ctranslate2/devices.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/ops/fused_attention.h"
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
double benchmark(Function&& function, size_t samples, bool sync_each = false) {
  for (size_t i = 0; i < 5; ++i)
    function();
  synchronize_device(Device::MPS, 0);

  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < samples; ++i) {
    function();
    if (sync_each)
      synchronize_device(Device::MPS, 0);
  }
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

void benchmark_bidirectional_attention(bool short_only = false) {
  const size_t samples = samples_from_env(20);
  struct Shape { dim_t batch, heads, queries, keys, depth; };
  std::vector<Shape> shapes{{1, 4, 32, 32, 64}, {1, 4, 128, 128, 64},
    {1, 4, 512, 512, 64}, {2, 4, 512, 512, 64}, {1, 12, 1500, 1500, 64},
    {1, 4, 2048, 2048, 64}, {1, 16, 1024, 1024, 128}, {1, 4, 33, 512, 65}};
  if (short_only) {
    shapes.clear();
    for (dim_t heads : {1, 4, 12})
      for (dim_t queries : {2, 16, 32})
        for (dim_t depth : {7, 32, 64})
          shapes.push_back({1, heads, queries, queries, depth});
    shapes.push_back({2, 4, 32, 16, 64});
    shapes.push_back({1, 4, 32, 33, 64});
  }
  for (DataType dtype : {DataType::FLOAT16, DataType::FLOAT32})
    for (const auto& s : shapes) {
      StorageView q({s.batch, s.heads, s.queries, s.depth}),
        k({s.batch, s.heads, s.keys, s.depth}), v(k.shape());
      for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f) * .5f;
      for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .024f);
      for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .009f) * .2f;
      q = q.to(dtype).to(Device::MPS); k = k.to(dtype).to(Device::MPS); v = v.to(dtype).to(Device::MPS);
      StorageView lengths({s.batch, s.heads, s.queries}, DataType::INT32);
      for (dim_t b = 0; b < s.batch * s.heads; ++b)
        for (dim_t row = 0; row < s.queries; ++row)
          lengths.at<int32_t>(b * s.queries + row) = s.keys - (b % 3) * (s.keys / 4);
      lengths = lengths.to(Device::MPS);
      StorageView scores(dtype, Device::MPS), generic(dtype, Device::MPS), tiled(dtype, Device::MPS),
        selected(dtype, Device::MPS);
      const float scale = 1.f / std::sqrt(float(s.depth));
      for (bool masked : {false, true}) {
        const auto* mask = masked ? &lengths : nullptr;
        const auto run_generic = [&] {
          ops::MatMul(false, true, scale)(q, k, scores);
          ops::SoftMax()(scores, mask, scores);
          ops::MatMul()(scores, v, generic);
        };
        const auto run_tiled = [&] {
          tiled.resize_as(q);
          if (!mps::tiled_attention(dtype, q.buffer(), k.buffer(), v.buffer(),
                                    mask ? mask->data<int32_t>() : nullptr, tiled.buffer(),
                                    s.batch * s.heads, s.queries, s.keys, s.depth, scale))
            throw std::runtime_error("Tiled attention unavailable on this device/shape");
        };
        bool selected_tiled = false;
        const auto run_selected = [&] {
          selected_tiled = ops::FusedAttention(true)(q, k, v, mask, scale, false, selected);
          if (!selected_tiled) {
            ops::MatMul(false, true, scale)(q, k, scores);
            ops::SoftMax()(scores, mask, scores);
            ops::MatMul()(scores, v, selected);
          }
        };
        run_generic(); run_tiled(); run_selected();
        const auto a = generic.to_float32().to_vector<float>(), b = tiled.to_float32().to_vector<float>(),
          c = selected.to_float32().to_vector<float>();
        float error = 0;
        for (size_t i = 0; i < a.size(); ++i) {
          if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || !std::isfinite(c[i]))
            throw std::runtime_error("Nonfinite attention output");
          error = std::max(error, std::max(std::abs(a[i] - b[i]), std::abs(a[i] - c[i])));
        }
        if (error > (dtype == DataType::FLOAT32 ? 1e-4f : 2e-3f))
          throw std::runtime_error("Attention parity check failed");
        for (bool sync_each : {false, true})
          for (int round = 0; round < 3; ++round) {
            double generic_ms, tiled_ms, selected_ms;
            if (round == 0) {
              generic_ms = benchmark(run_generic, samples, sync_each);
              tiled_ms = benchmark(run_tiled, samples, sync_each);
              selected_ms = benchmark(run_selected, samples, sync_each);
            } else if (round == 1) {
              tiled_ms = benchmark(run_tiled, samples, sync_each);
              selected_ms = benchmark(run_selected, samples, sync_each);
              generic_ms = benchmark(run_generic, samples, sync_each);
            } else {
              selected_ms = benchmark(run_selected, samples, sync_each);
              generic_ms = benchmark(run_generic, samples, sync_each);
              tiled_ms = benchmark(run_tiled, samples, sync_each);
            }
            std::cout << "attention dtype=" << dtype_name(dtype) << " batch=" << s.batch
              << " heads=" << s.heads << " queries=" << s.queries << " keys=" << s.keys
              << " depth=" << s.depth << " masked=" << masked << " round=" << round
              << " mode=" << (sync_each ? "synchronized" : "queued")
              << std::fixed << std::setprecision(6) << " generic_ms=" << generic_ms
              << " tiled_ms=" << tiled_ms << " speedup=" << generic_ms / tiled_ms
              << " selected_path=" << (selected_tiled ? "tiled" : "generic")
              << " selected_ms=" << selected_ms << " selected_speedup=" << generic_ms / selected_ms
              << std::scientific << " max_abs_error=" << error << " samples=" << samples << '\n';
          }
      }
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
  if (requested == "all" || requested == "concat")
    benchmark_concat();
  if (requested == "matrix-indexing")
    benchmark_matrix_and_indexing();
  if (requested == "bidirectional-attention")
    benchmark_bidirectional_attention();
  if (requested == "bidirectional-attention-short")
    benchmark_bidirectional_attention(true);
  return 0;
}
