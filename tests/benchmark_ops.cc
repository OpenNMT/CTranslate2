#include "benchmark_utils.h"

#include <cmath>
#include <iomanip>
#include <numeric>

#include "ctranslate2/ops/fused_attention.h"

#include "ctranslate2/ops/ops.h"

using namespace ctranslate2;

// Run each CPU thread count in a separate process: the non-OpenMP thread pool
// is sized on first use.
void benchmark_binary_broadcast(Device device, DataType dtype, size_t threads, size_t samples) {
  if (!threads || !samples)
    throw std::invalid_argument("Binary broadcast threads and samples must be positive");
  if (!is_float_type(dtype))
    throw std::invalid_argument("Binary broadcast benchmark requires a floating-point dtype");
  set_num_threads(threads);

  const ops::Add add;
  const ops::Mul mul;
  const ops::Sub sub;
  const std::vector<std::pair<const char*, const ops::BinaryOp*>> operators{
    {"add", &add}, {"mul", &mul}, {"sub", &sub}};

  const auto print_shape = [](const Shape& shape) {
    std::cout << '[';
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i != 0)
        std::cout << ',';
      std::cout << shape[i];
    }
    std::cout << ']';
  };
  const auto run = [&](const char* mode, const StorageView& full, const StorageView& small) {
    StorageView output(dtype, device);
    for (const auto& entry : operators) {
      const auto& op = *entry.second;
      for (const bool small_first : {false, true}) {
        if (small.is_scalar() && small_first)
          continue;
        const StorageView& a = small_first ? small : full;
        const StorageView& b = small_first ? full : small;
        const double ms = benchmark_call(entry.first, [&] { op(a, b, output); }, samples, device);
        std::cout << "binary_broadcast op=" << entry.first << " device=" << device_to_str(device)
                  << " dtype=" << dtype_name(dtype) << " threads=" << threads << " mode=" << mode
                  << " small_first=" << small_first << " full=";
        print_shape(full.shape());
        std::cout << " small=";
        print_shape(small.shape());
        std::cout << std::fixed << std::setprecision(9) << " avg_ms=" << ms
                  << " samples=" << samples << '\n';
      }
    }
  };

  const auto scalar = StorageView(-1.f).to(dtype);
  for (const Shape& shape : std::vector<Shape>{{65536}, {256, 256}}) {
    const auto full = StorageView(shape, 2.f, device).to(dtype);
    const auto single = StorageView(Shape(shape.size(), 1), -1.f, device).to(dtype);
    run("scalar", full, scalar);
    run("singleton", full, single);
  }

  for (const Shape& shape : std::vector<Shape>{{2, 32}, {64, 65}, {256, 256},
                                               {1024, 1024}, {2, 32769}}) {
    const auto full = StorageView(shape, 2.f, device).to(dtype);
    const auto batch = StorageView({shape[1]}, -1.f, device).to(dtype);
    const auto depth = StorageView({shape[0], 1}, -1.f, device).to(dtype);
    run("batch", full, batch);
    run("depth", full, depth);
  }
}

void benchmark_gather(Device device) {
  StorageView data({512, 512}, DataType::FLOAT32, device);
  std::vector<int32_t> input_v(250);
  std::iota(input_v.begin(), input_v.end(), 0);
  StorageView input({static_cast<dim_t>(input_v.size())}, input_v, device);
  StorageView output(device);
  const ops::Gather gather_op;
  BENCHMARK(gather_op(data, input, output), 100000, device);
}

void benchmark_transpose(Device device) {
  StorageView x({64, 48, 8, 64}, DataType::FLOAT32, device);
  StorageView y(device);
  const ops::Transpose transpose_op({0, 2, 1, 3});
  BENCHMARK(transpose_op(x, y), 1000, device);
}

void benchmark_split(Device device) {
  StorageView x({64, 512*3}, DataType::FLOAT32, device);
  StorageView a(device);
  StorageView b(device);
  StorageView c(device);
  const ops::Split split_op(-1);
  BENCHMARK(split_op(x, a, b, c), 10000, device);
}

void benchmark_layer_norm(Device device) {
  std::vector<float> gamma_ = rand_vector(512);
  std::vector<float> beta_ = rand_vector(512);
  std::vector<float> x_ = rand_vector(100 * 512);

  StorageView gamma({512}, gamma_, device);
  StorageView beta({512}, beta_, device);
  StorageView x({100, 512}, x_, device);
  StorageView y(x.device());
  const ops::LayerNorm layer_norm_op{};
  BENCHMARK(layer_norm_op(beta, gamma, x, y), 10000, device);
}

void benchmark_softmax(Device device) {
  std::vector<float> x_ = rand_vector(100 * 512);
  StorageView x({100, 512}, x_, device);
  StorageView y(x.device());
  const ops::SoftMax softmax_op{};
  BENCHMARK(softmax_op(x, y), 10000, device);
}

void benchmark_rms_norm(Device device, DataType dtype) {
  for (const dim_t depth : {32, 64, 128, 256, 257, 1024, 4096}) {
    for (const dim_t rows : {1, 128, 512, 2048}) {
      StorageView x = StorageView({rows, depth}, 0.5f).to(dtype).to(device);
      StorageView gamma = StorageView({depth}, 1.f).to(dtype).to(device);
      StorageView y(dtype, device);
      const ops::RMSNorm op;
      std::cerr << "shape rows=" << rows << " depth=" << depth << std::endl;
      BENCHMARK(op(gamma, x, y), 10000, device);
    }
  }
}

void benchmark_masked_softmax(Device device) {
  const dim_t batch_size = 32;
  const dim_t num_heads = 8;
  const dim_t max_source = 24;
  const dim_t max_target = 36;
  const dim_t rows = batch_size * num_heads * max_source;
  StorageView lengths(
      {rows},
      std::vector<int32_t>(rows, max_target - 5),
      device);
  StorageView x({batch_size, num_heads, max_source, max_target},
      rand_vector(batch_size * num_heads * max_source * max_target),
      device);
  StorageView y(x.device());
  const ops::SoftMax softmax_op{};
  BENCHMARK(softmax_op(x, lengths, y), 10000, device);
}

void benchmark_topk(Device device) {
  const size_t k = 4;
  const size_t batch_size = 8;
  const size_t vocab_size = 32000;
  std::vector<float> x = rand_vector(batch_size * k * vocab_size);
  StorageView input({batch_size, k * vocab_size}, x, device);
  StorageView values(input.dtype(), device);
  StorageView indices(DataType::INT32,  device);
  const ops::TopK op(k);
  BENCHMARK(op(input, values, indices), 2000, device);
}

void benchmark_gemm(Device device, DataType dtype) {
  DataType output_dtype = dtype != DataType::FLOAT32 ? DataType::INT32 : dtype;
  StorageView a({32 * 32, 512}, dtype, device);
  StorageView b({2048, 512}, dtype, device);
  StorageView c(output_dtype, device);
  const ops::Gemm gemm_op(1, 0, false, true);
  BENCHMARK(gemm_op(a, b, c), 1000, device);
}

void benchmark_quantize(Device device, DataType dtype) {
  StorageView x({32, 512}, rand_vector(32 * 512), device);
  StorageView y(dtype, device);
  StorageView scale(DataType::FLOAT32, device);
  const ops::Quantize quantize_op;
  BENCHMARK(quantize_op(x, y, scale), 10000, device);
}

void benchmark_dequantize(Device device) {
  StorageView x({64, 8192}, DataType::INT32, device);
  StorageView input_scale({32}, DataType::FLOAT32, device);
  StorageView weight_scale({8192}, DataType::FLOAT32, device);
  StorageView bias({8192}, DataType::FLOAT32, device);
  StorageView y(device);
  const ops::ActivationType activation_type = ops::ActivationType::ReLU;
  const ops::Dequantize dequantize_op(&activation_type);
  BENCHMARK(dequantize_op(x, input_scale, weight_scale, false, true, y, &bias), 10000, device);
}

void benchmark_conv1d(Device device) {
  StorageView x({1, 768, 3000}, DataType::FLOAT32, device);
  StorageView weight({768, 768, 3}, DataType::FLOAT32, device);
  StorageView bias({768}, DataType::FLOAT32, device);
  StorageView y(device);
  const ops::Conv1D conv_op{2, 1};
  BENCHMARK(conv_op(x, weight, bias, y), 100, device);
}

void benchmark_median_filter(Device device) {
  const dim_t width = 5;
  std::vector<float> x_ = rand_vector(100 * 512);
  StorageView x({100, 512}, x_, device);
  StorageView y(device);
  const ops::MedianFilter median_filter_op(width);
  BENCHMARK(median_filter_op(x, y), 10000, device);
}

void benchmark_snake(Device device) {
  StorageView x({1, 128, 1024}, 0.1f, device);
  StorageView alpha({128}, 1.f, device);
  StorageView y(device);
  const ops::Snake snake_op;
  BENCHMARK(snake_op(x, alpha, y), 1000, device);
}

void benchmark_moe_topk(Device device) {
  StorageView logits({32, 128}, rand_vector(32 * 128), device);
  StorageView indices(DataType::INT32, device);
  StorageView weights(device);
  const ops::MoeTopK moe_topk_op(8);
  BENCHMARK(moe_topk_op(logits, indices, weights), 1000, device);
}

void benchmark_dequantize_fp8(Device device) {
  StorageView x({1024, 1024}, int8_t(0x38), device);
  StorageView scale({8, 8}, 1.f, device);
  StorageView y(device);
  const ops::DequantizeFP8 dequantize_op;
  BENCHMARK(dequantize_op(x, scale, y), 100, device);
}

void benchmark_causal_depthwise_conv1d(Device device) {
  StorageView x({1, 1, 2048}, 0.1f, device);
  StorageView weight({2048, 4}, 0.1f, device);
  StorageView bias({2048}, 0.f, device);
  StorageView history({1, 2048, 3}, 0.f, device);
  StorageView y(device);
  const ops::CausalDepthwiseConv1D conv_op;
  BENCHMARK(conv_op(x, weight, &bias, history, y), 1000, device);
}

void benchmark_conv_transpose1d(Device device) {
  StorageView x({1, 128, 128}, 0.1f, device);
  StorageView weight({128, 64, 4}, 0.01f, device);
  StorageView bias({64}, 0.f, device);
  StorageView y(device);
  const ops::ConvTranspose1D conv_op(2);
  BENCHMARK(conv_op(x, weight, bias, y), 100, device);
}

void benchmark_gated_delta_net(Device device) {
  StorageView query({1, 1, 4, 128}, 0.01f, device);
  StorageView key({1, 1, 4, 128}, 0.01f, device);
  StorageView value({1, 1, 8, 128}, 0.1f, device);
  StorageView log_decay({1, 1, 8}, -0.1f, device);
  StorageView beta({1, 1, 8}, 0.5f, device);
  StorageView state({1, 8, 128, 128}, 0.f, device);
  StorageView y(device);
  const ops::GatedDeltaNet gated_delta_net_op;
  BENCHMARK(gated_delta_net_op(query, key, value, log_decay, beta, state, y), 1000, device);
}

// Silero VAD v5/v6 (16 kHz): 512-sample chunk + 64-sample context, reflect-padded
// by 64 on the right before the STFT.
void benchmark_pad1d(Device device) {
  StorageView x({1, 1, 576}, rand_vector(576), device);
  StorageView y(device);
  const ops::Pad1D pad_op(0, 64);
  BENCHMARK(pad_op(x, y), 100000, device);
}

void benchmark_lstm_cell(Device device) {
  const dim_t batches[] = {1, 8};
  const dim_t hiddens[] = {128, 512, 1024};
  for (dim_t batch : batches) {
    for (dim_t hidden : hiddens) {
      const dim_t input = hidden;
      StorageView x({batch, input}, 0.1f, device);
      StorageView h_prev({batch, hidden}, 0.1f, device);
      StorageView c_prev({batch, hidden}, 0.1f, device);
      StorageView w_ih({4 * hidden, input}, 0.01f, device);
      StorageView w_hh({4 * hidden, hidden}, 0.01f, device);
      StorageView b_ih({4 * hidden}, 0.f, device);
      StorageView b_hh({4 * hidden}, 0.f, device);
      StorageView h(device);
      StorageView c(device);
      const ops::LSTMCell lstm_op;
      std::cerr << "shape batch=" << batch << " hidden=" << hidden << std::endl;
      BENCHMARK(lstm_op(x, h_prev, c_prev, w_ih, w_hh, b_ih, b_hh, h, c), 2000, device);
    }
  }
}

// Compare the opt-in dispatch (including generic fallback) with the same
// materialized baseline on every backend. Numerical parity belongs in tests.
void benchmark_attention(Device device, DataType dtype, size_t samples = 100, size_t rounds = 3) {
  if (!samples || !rounds)
    throw std::invalid_argument("Attention samples and rounds must be positive");
  if ((dtype != DataType::FLOAT32 && dtype != DataType::FLOAT16 && dtype != DataType::BFLOAT16)
      || (dtype == DataType::FLOAT16 && !mayiuse_float16(device))
      || (dtype == DataType::BFLOAT16 && !mayiuse_bfloat16(device)))
    throw std::invalid_argument("Unsupported attention benchmark dtype on this device");
  // B, H, Q, K, D: short tiles, prefill, Whisper and odd-depth cross attention.
  const std::vector<Shape> shapes{{1, 4, 16, 16, 32}, {1, 4, 32, 32, 64},
    {1, 4, 128, 128, 64}, {1, 4, 512, 512, 64}, {2, 4, 512, 512, 64},
    {1, 12, 1500, 1500, 64}, {1, 4, 2048, 2048, 64},
    {1, 16, 1024, 1024, 128}, {1, 4, 33, 512, 65}};
  for (const auto& s : shapes) {
    StorageView q({s[0], s[1], s[2], s[4]}), k({s[0], s[1], s[3], s[4]}), v(k.shape());
    for (dim_t i = 0; i < q.size(); ++i) q.at<float>(i) = std::sin(float(i) * .017f) * .5f;
    for (dim_t i = 0; i < k.size(); ++i) k.at<float>(i) = std::cos(float(i) * .024f);
    for (dim_t i = 0; i < v.size(); ++i) v.at<float>(i) = std::sin(float(i) * .009f) * .2f;
    q = q.to(dtype).to(device); k = k.to(dtype).to(device); v = v.to(dtype).to(device);
    StorageView lengths({s[0], s[1], s[2]}, DataType::INT32);
    for (dim_t row = 0; row < lengths.size(); ++row)
      lengths.at<int32_t>(row) = row % 17 == 0 ? 0 : 1 + (row * 13) % s[3];
    lengths = lengths.to(device);
    StorageView scores(dtype, device), generic(dtype, device), selected(dtype, device);
    const float scale = 1.f / std::sqrt(float(s[4]));
    for (bool masked : {false, true}) {
      const auto* mask = masked ? &lengths : nullptr;
      const auto run_generic = [&](StorageView& output) {
        ops::MatMul(false, true, scale)(q, k, scores);
        ops::SoftMax()(scores, mask, scores);
        ops::MatMul()(scores, v, output);
      };
      bool fused = false;
      const auto run_selected = [&] {
        fused = ops::FusedAttention(true)(q, k, v, mask, scale, false, selected);
        if (!fused)
          run_generic(selected);
      };
      for (bool sync_each : {false, true})
        for (size_t round = 0; round < rounds; ++round) {
          double generic_ms, selected_ms;
          if (round % 2 == 0) {
            generic_ms = BENCHMARK(run_generic(generic), samples, device, sync_each);
            selected_ms = BENCHMARK(run_selected(), samples, device, sync_each);
          } else {
            selected_ms = BENCHMARK(run_selected(), samples, device, sync_each);
            generic_ms = BENCHMARK(run_generic(generic), samples, device, sync_each);
          }
          std::cout << "attention device=" << device_to_str(device) << " dtype=" << dtype_name(dtype)
            << " batch=" << s[0] << " heads=" << s[1] << " queries=" << s[2]
            << " keys=" << s[3] << " depth=" << s[4] << " masked=" << masked
            << " round=" << round << " mode=" << (sync_each ? "synchronized" : "queued")
            << std::fixed << std::setprecision(6) << " generic_ms=" << generic_ms
            << " selected_ms=" << selected_ms << " speedup=" << generic_ms / selected_ms
            << " selected_path=" << (fused ? "fused" : "generic") << " samples=" << samples << '\n';
        }
    }
  }
}

int main(int argc, char* argv[]) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " op device [dtype] [attention_samples] [attention_rounds]" << std::endl;
    std::cerr << "       " << argv[0] << " binary_broadcast device [float32|float16|bfloat16] [threads] [samples]" << std::endl;
    return 1;
  }

  std::string op = argv[1];
  const Device device = str_to_device(argv[2]);
  std::string dtype_str = argc > 3 ? argv[3] : "float32";
  DataType dtype = DataType::FLOAT32;
  if (dtype_str == "int16")
    dtype = DataType::INT16;
  else if (dtype_str == "int8")
    dtype = DataType::INT8;
  else if (dtype_str == "float16")
    dtype = DataType::FLOAT16;
  else if (dtype_str == "bfloat16")
    dtype = DataType::BFLOAT16;

  if (op == "attention")
    benchmark_attention(device, dtype, argc > 4 ? std::stoul(argv[4]) : 100,
                         argc > 5 ? std::stoul(argv[5]) : 3);
  else if (op == "binary_broadcast")
    benchmark_binary_broadcast(device, dtype, argc > 4 ? std::stoul(argv[4]) : 1,
                               argc > 5 ? std::stoul(argv[5]) : 1000);
  else if (op == "gather")
    benchmark_gather(device);
  else if (op == "transpose")
    benchmark_transpose(device);
  else if (op == "split")
    benchmark_split(device);
  else if (op == "layer_norm")
    benchmark_layer_norm(device);
  else if (op == "rms_norm")
    benchmark_rms_norm(device, dtype);
  else if (op == "softmax")
    benchmark_softmax(device);
  else if (op == "masked_softmax")
    benchmark_masked_softmax(device);
  else if (op == "topk")
    benchmark_topk(device);
  else if (op == "gemm")
    benchmark_gemm(device, dtype);
  else if (op == "quantize")
    benchmark_quantize(device, dtype);
  else if (op == "dequantize")
    benchmark_dequantize(device);
  else if (op == "conv1d")
    benchmark_conv1d(device);
  else if (op == "median_filter")
    benchmark_median_filter(device);

  else if (op == "snake")
    benchmark_snake(device);
  else if (op == "moe_topk")
    benchmark_moe_topk(device);
  else if (op == "dequantize_fp8")
    benchmark_dequantize_fp8(device);
  else if (op == "causal_depthwise_conv1d")
    benchmark_causal_depthwise_conv1d(device);
  else if (op == "conv_transpose1d")
    benchmark_conv_transpose1d(device);
  else if (op == "gated_delta_net")
    benchmark_gated_delta_net(device);
  else if (op == "pad1d")
    benchmark_pad1d(device);
  else if (op == "lstm_cell")
    benchmark_lstm_cell(device);

  return 0;
}
