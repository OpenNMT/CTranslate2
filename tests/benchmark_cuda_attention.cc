#include "ctranslate2/devices.h"
#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/matmul.h"
#include "ctranslate2/ops/softmax.h"
#include "cuda/utils.h"
#include "cuda_attention_test_utils.h"

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace ctranslate2;

namespace {
  struct Timing { double wall_ms, event_ms; };

  class Events {
  public:
    Events() {
      CUDA_CHECK(cudaEventCreate(&start));
      CUDA_CHECK(cudaEventCreate(&stop));
    }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    cudaEvent_t start{}, stop{};
  };

  template <typename Function>
  Timing measure(Function&& run, int samples, bool synchronized, cudaStream_t stream) {
    for (int i = 0; i < 5; ++i) run();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    Events events;
    double gpu_ms = 0;
    const auto start = std::chrono::steady_clock::now();
    if (!synchronized) CUDA_CHECK(cudaEventRecord(events.start, stream));
    for (int i = 0; i < samples; ++i) {
      if (synchronized) CUDA_CHECK(cudaEventRecord(events.start, stream));
      run();
      if (synchronized) {
        CUDA_CHECK(cudaEventRecord(events.stop, stream));
        CUDA_CHECK(cudaEventSynchronize(events.stop));
        float elapsed;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed, events.start, events.stop));
        gpu_ms += elapsed;
      }
    }
    if (!synchronized) {
      CUDA_CHECK(cudaEventRecord(events.stop, stream));
      CUDA_CHECK(cudaEventSynchronize(events.stop));
      float elapsed;
      CUDA_CHECK(cudaEventElapsedTime(&elapsed, events.start, events.stop));
      gpu_ms = elapsed;
    }
    const auto stop = std::chrono::steady_clock::now();
    const double wall_ms = std::chrono::duration<double, std::milli>(stop - start).count();
    return {wall_ms / samples, gpu_ms / samples};
  }

  void benchmark(int samples, int rounds) {
    const ScopedDeviceSetter setter(Device::CUDA, 0);
    const auto stream = ctranslate2::cuda::get_cuda_stream();
    if (!stream) throw std::runtime_error("Benchmark requires the worker's non-default backend stream");
    const ctranslate2::cuda::UseTrueFp16GemmInScope fp32_accumulation(false);
    int runtime, driver, cublas;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    CUBLAS_CHECK(cublasGetVersion(ctranslate2::cuda::get_cublas_handle(), &cublas));
    const auto& device = ctranslate2::cuda::get_device_properties();
    std::cout << "gpu=\"" << device.name << "\" sm=" << device.major << device.minor
      << " toolkit=" << CUDART_VERSION << " runtime=" << runtime << " driver_api=" << driver
      << " cublas=" << cublas
#ifdef _MSC_VER
      << " compiler=MSVC-" << _MSC_VER
#else
      << " compiler=\"" << __VERSION__ << "\""
#endif
      << " stream=" << stream
      << " tf32=disabled fp16_accumulation=fp32 samples=" << samples << " rounds=" << rounds
#ifdef CT2_WITH_FLASH_ATTN
      << " with_flash_attn=ON\n";
#else
      << " with_flash_attn=OFF\n";
#endif
    struct Dimensions { dim_t batch, heads, queries, keys, depth; };
    const std::vector<Dimensions> shapes{{1, 4, 2, 2, 64}, {1, 4, 32, 32, 64},
      {1, 4, 128, 128, 64}, {1, 4, 512, 512, 64}, {2, 4, 512, 512, 64},
      {1, 12, 1500, 1500, 64}, {1, 16, 1024, 1024, 128}, {1, 4, 33, 512, 65}};
    for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
      if ((dtype == DataType::FLOAT16 && !mayiuse_float16(Device::CUDA))
          || (dtype == DataType::BFLOAT16 && !mayiuse_bfloat16(Device::CUDA)))
        continue;
      for (const auto& s : shapes) {
        StorageView hq({s.batch, s.heads, s.queries, s.depth}),
          hk({s.batch, s.heads, s.keys, s.depth}), hv(hk.shape());
        for (dim_t i = 0; i < hq.size(); ++i) hq.at<float>(i) = std::sin(float(i) * .017f) * .5f;
        for (dim_t i = 0; i < hk.size(); ++i) hk.at<float>(i) = std::cos(float(i) * .024f);
        for (dim_t i = 0; i < hv.size(); ++i) hv.at<float>(i) = .2f + std::sin(float(i) * .009f) * .2f;
        hq = hq.to(dtype).to_float32(); hk = hk.to(dtype).to_float32(); hv = hv.to(dtype).to_float32();
        const auto q = hq.to(dtype).to(Device::CUDA), k = hk.to(dtype).to(Device::CUDA),
          v = hv.to(dtype).to(Device::CUDA);
        StorageView hl({s.batch, s.heads, s.queries}, DataType::INT32);
        for (dim_t head = 0; head < s.batch * s.heads; ++head)
          for (dim_t row = 0; row < s.queries; ++row)
            hl.at<int32_t>(head * s.queries + row) = row % 17 == 0 ? 0 : 1 + (head * 19 + row * 13) % s.keys;
        const auto lengths = hl.to(Device::CUDA);
        const float scale = 1.f / std::sqrt(float(s.depth));
        for (const bool masked : {false, true}) {
          const auto* mask = masked ? &lengths : nullptr;
          StorageView scores(dtype, Device::CUDA), generic(dtype, Device::CUDA), fused(dtype, Device::CUDA);
          const auto run_generic = [&] {
            ops::MatMul(false, true, scale)(q, k, scores);
            ops::SoftMax()(scores, mask, scores);
            ops::MatMul()(scores, v, generic);
          };
          const auto run_fused = [&] {
            if (!ops::FusedAttention(true)(q, k, v, mask, scale, false, fused))
              throw std::runtime_error("Fused CUDA attention unavailable for benchmark shape");
          };
          run_generic();
          if (!ops::FusedAttention(true)(q, k, v, mask, scale, false, fused)) {
            std::cout << "unsupported dtype=" << dtype_name(dtype) << " heads=" << s.heads
              << " queries=" << s.queries << " keys=" << s.keys << " depth=" << s.depth
              << " masked=" << masked << " generic_fallback=available\n";
            throw std::runtime_error("No fused timing is possible for this configuration");
          }
          const auto a = generic.to_float32().to(Device::CPU), b = fused.to_float32().to(Device::CPU);
          double squared = 0;
          float max_error = 0;
          for (dim_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(a.at<float>(i)) || !std::isfinite(b.at<float>(i)))
              throw std::runtime_error("Non-finite benchmark output");
            const float error = std::abs(a.at<float>(i) - b.at<float>(i));
            max_error = std::max(max_error, error); squared += double(error) * error;
          }
          std::vector<dim_t> rows{0, 1, s.queries / 2, s.queries - 1};
          std::sort(rows.begin(), rows.end()); rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
          const auto reference = cuda_attention_test::reference_attention(hq, hk, hv, masked ? &hl : nullptr, scale, rows);
          float reference_error = 0, generic_reference_error = 0;
          for (dim_t head = 0; head < s.batch * s.heads; ++head)
            for (size_t r = 0; r < rows.size(); ++r)
              for (dim_t d = 0; d < s.depth; ++d) {
                reference_error = std::max(reference_error, std::abs(
                  b.at<float>((head * s.queries + rows[r]) * s.depth + d)
                  - reference.at<float>((head * dim_t(rows.size()) + r) * s.depth + d)));
                generic_reference_error = std::max(generic_reference_error, std::abs(
                  a.at<float>((head * s.queries + rows[r]) * s.depth + d)
                  - reference.at<float>((head * dim_t(rows.size()) + r) * s.depth + d)));
              }
          const float tolerance = dtype == DataType::FLOAT16 ? .003f : .02f;
          if (max_error > tolerance || reference_error > tolerance || generic_reference_error > tolerance)
            throw std::runtime_error("Benchmark numerical parity failed");
          for (const bool synchronized : {false, true}) {
            for (int round = 0; round < rounds; ++round) {
              Timing baseline{}, tiled{};
              if (round % 2 == 0) {
                baseline = measure(run_generic, samples, synchronized, stream);
                tiled = measure(run_fused, samples, synchronized, stream);
              } else {
                tiled = measure(run_fused, samples, synchronized, stream);
                baseline = measure(run_generic, samples, synchronized, stream);
              }
              std::cout << "attention dtype=" << dtype_name(dtype) << " batch=" << s.batch
                << " heads=" << s.heads << " queries=" << s.queries << " keys=" << s.keys
                << " depth=" << s.depth << " masked=" << masked << " round=" << round
                << " mode=" << (synchronized ? "synchronized" : "queued")
                << std::fixed << std::setprecision(6)
                << " generic_wall_ms=" << baseline.wall_ms << " fused_wall_ms=" << tiled.wall_ms
                << " wall_speedup=" << baseline.wall_ms / tiled.wall_ms
                << " generic_event_ms=" << baseline.event_ms << " fused_event_ms=" << tiled.event_ms
                << " event_speedup=" << baseline.event_ms / tiled.event_ms
                << std::scientific << " max_abs_vs_generic=" << max_error
                << " rms_vs_generic=" << std::sqrt(squared / a.size())
                << " sampled_max_abs_vs_fp64=" << reference_error
                << " sampled_generic_max_abs_vs_fp64=" << generic_reference_error << std::endl;
            }
          }
        }
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--help") {
    std::cout << "Usage: benchmark_cuda_attention [samples=50] [rounds=3]\n"
      << "Reports wall and CUDA-event timings on the backend worker stream.\n";
    return 0;
  }
  try {
#ifdef _WIN32
    _putenv_s("NVIDIA_TF32_OVERRIDE", "0");
#else
    setenv("NVIDIA_TF32_OVERRIDE", "0", 1);
#endif
    const int samples = argc > 1 ? std::stoi(argv[1]) : 50;
    const int rounds = argc > 2 ? std::stoi(argv[2]) : 3;
    if (samples <= 0 || rounds <= 0) throw std::invalid_argument("Samples and rounds must be positive");
    if (!get_device_count(Device::CUDA)) throw std::runtime_error("No CUDA device available");
    ctranslate2::cuda::get_cuda_stream();
    std::exception_ptr failure;
    std::thread worker([&] {
      try { benchmark(samples, rounds); } catch (...) { failure = std::current_exception(); }
    });
    worker.join();
    if (failure) std::rethrow_exception(failure);
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
