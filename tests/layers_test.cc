#include "test_utils.h"
#include "ctranslate2/layers/layers.h"
#include "ctranslate2/layers/moe.h"
#include "ctranslate2/padder.h"
#include "cpu/backend.h"

#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
#  include "cuda/utils.h"
#endif

TEST(LayerTest, IntegerMoeExpertsPreserveDenseArithmetic) {
  class ExpertModel : public models::Model {
  public:
    ExpertModel(ComputeType type, bool global)
      : _global(global) {
      register_variable("moe/router/weight", StorageView({1, 8}, .1f));
      register_variable("moe/num_experts_per_token", StorageView(int32_t(1)));
      const char* names[] = {"linear_0", "linear_0_noact", "linear_1"};
      for (size_t i = 0; i < 3; ++i) {
        StorageView weight(i == 2 ? Shape{8, 16} : Shape{16, 8});
        for (dim_t j = 0; j < weight.size(); ++j)
          weight.data<float>()[j] = .17f * std::sin(float(j + i * 17) * .31f);
        register_variable(std::string("moe/experts_0/") + names[i] + "/weight", std::move(weight));
      }
      set_compute_type(type, Device::CPU, 0);
      for (const auto* projection : names) {
        const std::string name = std::string("moe/experts_0/") + projection + "/weight";
        const auto& weight = get_variable(name);
        if (weight.dtype() == DataType::INT8 && cpu::prefer_u8s8s32_gemm())
          register_variable(name + "_compensation",
                            ops::Gemm::compensate_u8_input(weight, true, weight.dim(1), weight.dim(0), 1));
        if (cpu::pack_gemm_weights(type)) {
          register_variable(name + "_packed",
                            ops::Gemm::pack_b_input(weight, true, weight.dim(1), weight.dim(0), 1));
          remove_variable(name);
        }
      }
    }
    bool use_global_int16_scale() const override { return _global; }
    bool is_quantizable(const std::string& name) const override {
      return name.find("/experts_0/") != std::string::npos
        && models::Model::is_quantizable(name);
    }
    bool is_linear_weight(const std::string& name) const override { return is_quantizable(name); }
    std::unique_ptr<Model> clone() const override { return nullptr; }
  private:
    bool _global;
  };
  for (auto type : {ComputeType::INT8_FLOAT32, ComputeType::INT16}) {
    if (type == ComputeType::INT16 ? !mayiuse_int16(Device::CPU) : !mayiuse_int8(Device::CPU))
      continue;
    for (bool global : {false, true}) {
      SCOPED_TRACE(::testing::Message() << compute_type_to_str(type) << ' ' << global);
      ExpertModel model(type, global);
      const ops::ActivationType swish = ops::ActivationType::Swish;
      layers::Dense gate(model, "moe/experts_0/linear_0", &swish),
        up(model, "moe/experts_0/linear_0_noact"), down(model, "moe/experts_0/linear_1");
      layers::MixtureOfExperts moe(model, "moe");
      StorageView input({1, 3, 8});
      for (dim_t i = 0; i < input.size(); ++i)
        input.data<float>()[i] = std::cos(float(i) * .37f);
      StorageView g, u, expected, actual;
      gate(input, g);
      up(input, u);
      ops::Mul()(g, u, g);
      down(g, expected);
      moe(input, actual);
      expect_storage_eq(actual, expected, 1e-6f);
    }
  }
}

TEST(LayerTest, AwqGemvRejectsUnsupportedGroupSize) {
  EXPECT_THROW(ops::GemvAwq(32), std::invalid_argument);
}

#ifdef CT2_WITH_CUDA
TEST(LayerTest, AwqGemmPackedWeights) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
#ifndef CT2_USE_HIP
  const auto& props = ctranslate2::cuda::get_device_properties();
  if (props.major * 10 + props.minor < 75)
    GTEST_SKIP() << "AWQ requires compute capability 7.5";
#endif
  class AwqModel : public models::Model {
  public:
    explicit AwqModel(dim_t channels) {
      set_quant_method(models::QUANTIZATION_TYPE::AWQ_GEMM);
      // Each packed word decodes to 0..7 before subtracting the zero point.
      register_variable("dense/weight", StorageView({256, channels / 8}, 0x75316420));
      register_variable("dense/weight_zero", StorageView({4, channels / 8}, 0x11111111));
      StorageView scales({4, channels}, float16_t(1));
      for (dim_t i = 0; i < channels; ++i)
        scales.data<float16_t>()[3 * channels + i] = float16_t(0.5);
      register_variable("dense/weight_scale", std::move(scales));
      set_compute_type(ComputeType::FLOAT16, Device::CUDA, 0, false);
      set_device(Device::CUDA);
    }
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  for (dim_t channels : {64, 128}) {
    AwqModel model(channels);
    layers::Dense dense(model, "dense");
    // Cross the 1024-element threshold from split-K to dequantization plus GEMM.
    for (dim_t rows : {3, 4}) {
      StorageView input({rows, 256}, float16_t(1), Device::CUDA);
      StorageView output(DataType::FLOAT16, Device::CUDA);
      dense(input, output);
      StorageView expected({rows, channels}, DataType::FLOAT16);
      for (dim_t i = 0; i < expected.size(); ++i)
        expected.data<float16_t>()[i] = float16_t((3 * 64 + 32) * (i % 8 - 1));
      expect_storage_eq(output, expected);
    }
  }
}

TEST(LayerTest, AwqGemvPaddedGroups) {
  SKIP_IF_NO_DEVICE(Device::CUDA);
#ifndef CT2_USE_HIP
  const auto& props = ctranslate2::cuda::get_device_properties();
  if (props.major * 10 + props.minor < 75)
    GTEST_SKIP() << "AWQ requires compute capability 7.5";
#endif
  class AwqModel : public models::Model {
  public:
    explicit AwqModel(dim_t group_size) {
      set_quant_method(models::QUANTIZATION_TYPE::AWQ_GEMV);
      config["quantization_group_size"] = group_size;
      const dim_t stride = 1024 / group_size;
      StorageView scales({64, stride}, float16_t(1));
      for (dim_t i = 0; i < 64; ++i)
        scales.data<float16_t>()[i * stride + 896 / group_size - 1] = float16_t(1 + i % 2);
      register_variable("dense/weight", StorageView({64, 896 / 8}, 0x22222222));
      register_variable("dense/weight_zero", StorageView({64, stride / 8}, 0x11111111));
      register_variable("dense/weight_scale", std::move(scales));
      set_compute_type(ComputeType::FLOAT16, Device::CUDA, 0, false);
      set_device(Device::CUDA);
    }
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  for (dim_t group_size : {64, 128}) {
    AwqModel model(group_size);
    layers::Dense dense(model, "dense");
    // Exercise both GEMV and split-K with nonzero padding and alternating output channels.
    for (dim_t rows : {1, 9}) {
      StorageView input({rows, 896}, float16_t(1), Device::CUDA);
      StorageView output(DataType::FLOAT16, Device::CUDA);
      dense(input, output);
      StorageView expected({rows, 64}, DataType::FLOAT16);
      for (dim_t i = 0; i < expected.size(); ++i)
        expected.data<float16_t>()[i] = float16_t(896 + group_size * (i % 2));
      expect_storage_eq(output, expected);
    }
  }
}
#endif

class LayerDeviceFPTest : public ::testing::TestWithParam<FloatType> {
  void SetUp() override {
    SKIP_IF_NO_DEVICE(GetParam().device);
  }
};

TEST(LayerTest, MakeRelativePositions1D) {
  const StorageView positions = layers::make_relative_positions(1, 4, 2);
  const StorageView expected({1, 4}, std::vector<int32_t>{0, 0, 1, 2});
  expect_storage_eq(positions, expected);
}

TEST(LayerTest, MakeRelativePositions2D) {
  const StorageView positions = layers::make_relative_positions(4, 4, 2);
  const StorageView expected({4, 4}, std::vector<int32_t>{
      2, 3, 4, 4,
      1, 2, 3, 4,
      0, 1, 2, 3,
      0, 0, 1, 2});
  expect_storage_eq(positions, expected);
}

TEST(LayerTest, MakeAsymmetricRelativePositions2D) {
  const StorageView positions = layers::make_asymmetric_relative_positions(4, 4, 3, 2);
  const StorageView expected({4, 4}, std::vector<int32_t>{
      3, 4, 5, 5,
      2, 3, 4, 5,
      1, 2, 3, 4,
      0, 1, 2, 3});
  expect_storage_eq(positions, expected);
}

TEST_P(LayerDeviceFPTest, Alibi) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = std::max(GetParam().error, float(1e-4));

  const StorageView zero({3, 4, 2, 5}, 0.f, device);

  {
    const StorageView expected({3, 4, 2, 5}, std::vector<float>{
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0,
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0,
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -1.0, -0.75, -0.5, -0.25, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.25, -0.1875, -0.125, -0.0625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.0625, -0.046875, -0.03125, -0.015625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0,
        -0.015625, -0.01171875, -0.0078125, -0.00390625, 0.0});

    layers::Alibi alibi;
    StorageView x = zero.to(dtype);
    alibi.apply(x);
    expect_storage_eq(x.to_float32(), expected, error);
  }

  {
    const StorageView expected({3, 4, 2, 5}, std::vector<float>{
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156,
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156,
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.2500, 0.5000, 0.7500, 1.0000,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0625, 0.1250, 0.1875, 0.2500,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0156, 0.0312, 0.0469, 0.0625,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156,
        0.0000, 0.0039, 0.0078, 0.0117, 0.0156});

    layers::Alibi alibi(/*use_positive_positions=*/true);
    StorageView x = zero.to(dtype);
    alibi.apply(x);
    expect_storage_eq(x.to_float32(), expected, error);
  }
}

TEST_P(LayerDeviceFPTest, RotaryEmbedding) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;

  const StorageView input({2, 4, 2, 6}, std::vector<float>{
      0.8822692632675171, 0.9150039553642273, 0.38286375999450684, 0.9593056440353394,
      0.3904482126235962, 0.600895345211029, 0.10531491041183472, 0.26949483156204224,
      0.3588126301765442, 0.19936376810073853, 0.5471915602684021, 0.006160438060760498,
      0.2565724849700928, 0.7936413288116455, 0.9407714605331421, 0.13318592309951782,
      0.9345980882644653, 0.5935796499252319, 0.951554536819458, 0.07526588439941406,
      0.8860136866569519, 0.5832095742225647, 0.3376477360725403, 0.8089749813079834,
      0.8694044351577759, 0.5677152872085571, 0.7410940527915955, 0.42940449714660645,
      0.8854429125785828, 0.5739044547080994, 0.5779253840446472, 0.9039816856384277,
      0.5546598434448242, 0.34231340885162354, 0.634341835975647, 0.36441028118133545,
      0.2665800452232361, 0.6274491548538208, 0.26963168382644653, 0.4413635730743408,
      0.2969208359718323, 0.831685483455658, 0.710428774356842, 0.9464110732078552,
      0.7890297770500183, 0.281413733959198, 0.788632333278656, 0.5894631147384644,
      0.7539175152778625, 0.19524747133255005, 0.005045771598815918, 0.30681973695755005,
      0.11648857593536377, 0.9102694392204285, 0.9811253547668457, 0.08736187219619751,
      0.00406193733215332, 0.10881811380386353, 0.16365545988082886, 0.7025200724601746,
      0.6440156698226929, 0.7071067690849304, 0.6581305861473083, 0.4913020133972168,
      0.8913041353225708, 0.1447432041168213, 0.6790379285812378, 0.9154621958732605,
      0.24178731441497803, 0.1591441035270691, 0.7652890682220459, 0.2978977560997009,
      0.5314818620681763, 0.1587299108505249, 0.6541759967803955, 0.32780885696411133,
      0.6532081365585327, 0.3958292603492737, 0.8034619092941284, 0.38134968280792236,
      0.786022961139679, 0.11151599884033203, 0.2476751208305359, 0.652438223361969,
      0.9146959185600281, 0.20364904403686523, 0.20180100202560425, 0.20178300142288208,
      0.9497213959693909, 0.6666255593299866, 0.6057037711143494, 0.3725206255912781,
      0.7980347275733948, 0.8399046063423157, 0.13741332292556763, 0.2330659031867981
    }, device);

  const StorageView expected({2, 4, 2, 6}, std::vector<float>{
      -1.1991642713546753, 0.421469122171402, 0.29228904843330383, 0.9906659722328186,
      0.3878554105758667, 0.6025721430778503, -0.1422920823097229, -0.25193583965301514,
      0.3276682496070862, 0.24723657965660095, 0.5471403002738953, 0.009696949273347855,
      -0.8284278512001038, -0.09697063267230988, 0.9243745803833008, 0.2198205441236496,
      0.9320317506790161, 0.5976011753082275, -0.9526534080505371, 0.05977071821689606,
      0.7964892983436584, 0.7005414962768555, 0.33241209387779236, 0.8111404180526733,
      -0.8780219554901123, 0.5542942881584167, 0.6980978846549988, 0.4962538480758667,
      0.8829618096351624, 0.5777143239974976, -0.6997116804122925, -0.8133782148361206,
      0.5017786622047424, 0.41598576307296753, 0.6319733262062073, 0.36850258708000183,
      -0.6814743280410767, -0.01871044933795929, 0.227556973695755, 0.464457631111145,
      0.2933344542980194, 0.8329571485519409, -0.836876630783081, -0.8366841077804565,
      0.7423328161239624, 0.3882056474685669, 0.7848060131072998, 0.5945479869842529,
      -0.49127840995788574, 0.6042836308479309, -0.023417681455612183, 0.3059663772583008,
      0.11256527900695801, 0.9107629060745239, -0.9836352467536926, 0.05196882039308548,
      -0.01108112558722496, 0.10832861065864563, 0.15911148488521576, 0.7035631537437439,
      -0.910975456237793, 0.29134154319763184, 0.6097538471221924, 0.5501943230628967,
      0.8906721472740173, 0.1485823690891266, -0.8014324903488159, -0.8104748725891113,
      0.2173580825328827, 0.1911633163690567, 0.7633476853370667, 0.3028377890586853,
      -0.36550718545913696, 0.4172201156616211, 0.6209718585014343, 0.38703852891921997,
      0.6514964699745178, 0.3986401855945587, -0.849237322807312, -0.2641487717628479,
      0.7629365921020508, 0.21953508257865906, 0.24345307052135468, 0.6540254354476929,
      -0.565825343132019, 0.7469826936721802, 0.18222710490226746, 0.21962082386016846,
      0.9468401670455933, 0.6707115769386292, -0.6522123217582703, -0.2833157181739807,
      0.6737331748008728, 0.9425405859947205, 0.13590410351753235, 0.2339491844177246
    }, device);

  const auto permute = [](const StorageView& in) {
    StorageView x = in;
    x.reshape({8, 2, 3, 2});

    StorageView y(x.device());
    ops::Transpose({0, 1, 3, 2})(x, y);

    y.reshape({2, 4, 2, 6});
    return y;
  };

  {
    layers::RotaryEmbeddings rotary_embeddings;
    StorageView x = input.to(dtype);
    rotary_embeddings.apply(x, 2);
    expect_storage_eq(x.to_float32(), expected, error);
  }

  {
    layers::RotaryEmbeddings rotary_embeddings(0, false);
    StorageView x = permute(input).to(dtype);
    rotary_embeddings.apply(x, 2);
    expect_storage_eq(x.to_float32(), permute(expected), error);
  }
}

TEST(LayerTest, RotaryEmbeddingOfWrongSize) {
  StorageView x({1, 1, 2, 4}, 1.f);
  for (const bool interleave : {true, false}) {
    for (const dim_t dim : {0, 2, 4})
      EXPECT_NO_THROW(layers::RotaryEmbeddings(dim, interleave).apply(x)) << dim;
    for (const dim_t dim : {1, 3, 6, 1 << 30})
      EXPECT_THROW(layers::RotaryEmbeddings(dim, interleave).apply(x), std::invalid_argument) << dim;
  }
}

TEST(LayerTest, RotaryEmbeddingOfAnotherDepth) {
  // The queries and the keys share the tables.
  StorageView queries({1, 1, 2, 4}, 1.f);
  StorageView keys({1, 1, 2, 8}, 1.f);
  StorageView expected(keys);
  layers::RotaryEmbeddings rotary_embeddings;
  rotary_embeddings.apply(queries);
  rotary_embeddings.apply(keys);
  layers::RotaryEmbeddings().apply(expected);
  expect_storage_eq(keys, expected);
}

TEST_P(LayerDeviceFPTest, RotaryEmbeddingAttentionScaling) {
  const Device device = GetParam().device;
  const DataType dtype = GetParam().dtype;
  const float error = GetParam().error;

  // Linear scaling with factor 1 keeps the default inv_freq, so the only
  // difference from an unscaled rotary is the attention_scaling multiplier
  // applied to the sin/cos tables. Rotary is linear in (cos, sin), so scaling
  // both tables by s scales the output by s, elementwise.
  const StorageView input({1, 2, 2, 6}, std::vector<float>{
      0.8822692632675171, 0.9150039553642273, 0.38286375999450684, 0.9593056440353394,
      0.3904482126235962, 0.600895345211029, 0.10531491041183472, 0.26949483156204224,
      -0.75f, 0.6f, 0.125f, -0.25f, 0.8f, -0.55f, 0.375f, -0.9f,
      0.99f, -0.0625f, 0.45f, -0.7f, 0.05f, -0.35f, 0.65f, -0.15f,
  }, device);

  const auto run = [&](layers::RotaryEmbeddings& rotary) {
    StorageView x = input.to(dtype);
    rotary.apply(x, /*offset=*/2);
    return x;
  };

  const auto to_cpu_f32 = [](const StorageView& x) {
    return x.to(Device::CPU).to_float32();
  };

  layers::RotaryEmbeddings baseline(6, true);
  const StorageView baseline_output = to_cpu_f32(run(baseline));

  // scale = 16/4 = 4 > 1: scaling = sqrt(1 + log(4)/log(4)) = sqrt(2).
  layers::RotaryEmbeddings grown(
      /*dim=*/6, /*interleave=*/true, layers::RotaryScalingType::Linear,
      /*scaling_factor=*/1.f, /*base=*/10000.f, /*num_initial_positions=*/2048,
      /*long_scaling_factor=*/nullptr, /*short_scaling_factor=*/nullptr,
      /*low_freq_factor=*/1.f, /*high_freq_factor=*/4.f,
      /*original_max_position_embeddings=*/4, /*max_position_embeddings=*/16,
      /*transpose=*/true);
  const StorageView grown_output = to_cpu_f32(run(grown));

  // scale = 4/16 < 1: the multiplier is 1.0 and the output matches the
  // baseline. This branch used to segfault on CUDA for fp16/bf16 (and fp32):
  // the scalar was allocated on the GPU but read by the host.
  layers::RotaryEmbeddings shrunk(
      /*dim=*/6, /*interleave=*/true, layers::RotaryScalingType::Linear,
      /*scaling_factor=*/1.f, /*base=*/10000.f, /*num_initial_positions=*/2048,
      /*long_scaling_factor=*/nullptr, /*short_scaling_factor=*/nullptr,
      /*low_freq_factor=*/1.f, /*high_freq_factor=*/4.f,
      /*original_max_position_embeddings=*/16, /*max_position_embeddings=*/4,
      /*transpose=*/true);
  const StorageView shrunk_output = to_cpu_f32(run(shrunk));

  const float scaling = std::sqrt(1 + std::log(4.f) / std::log(4.f));

  StorageView expected(baseline_output.shape(), DataType::FLOAT32, Device::CPU);
  for (dim_t i = 0; i < expected.size(); ++i)
    expected.at<float>(i) = scaling * baseline_output.at<float>(i);
  expect_storage_eq(grown_output, expected, error);
  expect_storage_eq(shrunk_output, baseline_output, error);
}

TEST(LayerTest, Padder) {
  const StorageView lengths({3}, std::vector<int32_t>{2, 3, 1});
  const Padder padder(lengths, /*max_time=*/4);

  StorageView x({3, 4}, std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  const StorageView wo_padding({6}, std::vector<int32_t>{0, 1, 4, 5, 6, 8});
  const StorageView w_padding({3, 4}, std::vector<int32_t>{0, 1, 1, 1, 4, 5, 6, 6, 8, 8, 8, 8});

  padder.remove_padding(x);
  ASSERT_EQ(x.rank(), 1);
  expect_storage_eq(x, wo_padding);
  padder.add_padding(x);
  ASSERT_EQ(x.rank(), 2);
  expect_storage_eq(x, w_padding);
}

TEST(LayerTest, PadderEmptyFirstSequence) {
  const StorageView lengths({2}, std::vector<int32_t>{0, 2});
  const Padder padder(lengths, /*max_time=*/2);

  StorageView x({2}, std::vector<int32_t>{7, 8});
  padder.add_padding(x);
  expect_storage_eq(x, StorageView({2, 2}, std::vector<int32_t>{7, 7, 7, 8}));
}

TEST(LayerTest, PadderAllEmptySequences) {
  const StorageView lengths({2}, std::vector<int32_t>{0, 0});
  EXPECT_THROW(Padder(lengths, /*max_time=*/2), std::invalid_argument);
}

TEST(LayerTest, PadderEmptyLengths) {
  const StorageView lengths({0}, DataType::INT32);
  for (const dim_t max_time : {-1, 0, 2})
    EXPECT_THROW(Padder(lengths, max_time), std::invalid_argument);
}

TEST(LayerTest, PadderToMultiple) {
  const StorageView lengths({3}, std::vector<int32_t>{2, 3, 1});
  const Padder padder(lengths, /*max_time=*/4, /*pad_batch_to_multiple=*/8);

  StorageView x({3, 4}, std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  const StorageView wo_padding({8}, std::vector<int32_t>{0, 1, 4, 5, 6, 8, 8, 8});
  const StorageView w_padding({3, 4}, std::vector<int32_t>{0, 1, 1, 1, 4, 5, 6, 6, 8, 8, 8, 8});

  padder.remove_padding(x);
  expect_storage_eq(x, wo_padding);
  padder.add_padding(x);
  expect_storage_eq(x, w_padding);
}

TEST(LayerTest, PadderIgnore) {
  const StorageView lengths({3}, std::vector<int32_t>{4, 4, 4});
  const Padder padder(lengths);

  StorageView x({3, 4}, std::vector<int32_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
  const StorageView original(x);

  padder.remove_padding(x);
  expect_storage_eq(x, original);
  padder.add_padding(x);
  expect_storage_eq(x, original);
}

TEST(LayerTest, PositionEncoderNoSharedState) {
  // Test case for issue: http://forum.opennmt.net/t/ctranslate2-c-api-returns-strange-results-when-initializing-2-models/3208
  layers::SinusoidalPositionEncoder position_encoder_1(4);
  layers::SinusoidalPositionEncoder position_encoder_2(6);

  {
    StorageView input(
      {1, 1, 4}, std::vector<float>{0.1, -2.3, 0.5, 1.2});
    StorageView expected(
      {1, 1, 4}, std::vector<float>{0.941471, -2.2999, 1.0403, 2.2});
    position_encoder_1(input);
    expect_storage_eq(input, expected, 1e-5);
  }

  {
    StorageView input(
      {1, 1, 6}, std::vector<float>{-0.2, -1.3, 0.1, -0.6, 2.0, 1.1});
    StorageView expected(
      {1, 1, 6}, std::vector<float>{0.641471, -1.29, 0.1001, -0.0596977, 2.99995, 2.1});
    position_encoder_2(input);
    expect_storage_eq(input, expected, 1e-5);
  }
}


INSTANTIATE_TEST_SUITE_P(CPU, LayerDeviceFPTest,
                         ::testing::Values(FloatType{Device::CPU, DataType::FLOAT32, 1e-5}),
                         fp_test_name);
#if defined(CT2_WITH_CUDA) || defined(CT2_USE_HIP)
INSTANTIATE_TEST_SUITE_P(CUDA, LayerDeviceFPTest,
                         ::testing::Values(FloatType{Device::CUDA, DataType::FLOAT32, 1e-5},
                                           FloatType{Device::CUDA, DataType::FLOAT16, 1e-2},
                                           FloatType{Device::CUDA, DataType::BFLOAT16, 1e-2}),
                         fp_test_name);
#endif
#if defined(CT2_WITH_MPS) || defined(CT2_WITH_CUDA)
class Float32ActivationsModel : public models::Model {
public:
  // Every layer adds 20000 to one dimension of the residuals and subtracts it from another.
  Float32ActivationsModel(Device device, bool requires_float32_activations) {
    config["requires_float32_activations"] = requires_float32_activations;
    const auto zeros = [](Shape shape) { return StorageView(std::move(shape), 0.f); };
    register_variable("encoder/num_heads", StorageView(int32_t(1)));
    register_variable("encoder/scale_embeddings", StorageView(int8_t(0)));
    register_variable("encoder/activation",
                      StorageView(static_cast<int32_t>(ops::ActivationType::ReLU)));
    register_variable("encoder/embeddings/weight", StorageView({2, 4}, std::vector<float>{
        1, 2, 3, 4, 40, 30, 20, 10}));
    const auto add_norm = [this](const std::string& name) {
      register_variable(name + "/gamma", StorageView({4}, 1.f));
      register_variable(name + "/beta", StorageView({4}, 0.f));
    };
    add_norm("encoder/layer_norm");
    for (int i = 0; i < 4; ++i) {
      const std::string layer = "encoder/layer_" + std::to_string(i);
      add_norm(layer + "/self_attention/layer_norm");
      add_norm(layer + "/ffn/layer_norm");
      register_variable(layer + "/self_attention/linear_0/weight", zeros({12, 4}));
      register_variable(layer + "/self_attention/linear_1/weight", zeros({4, 4}));
      register_variable(layer + "/ffn/linear_0/weight", zeros({8, 4}));
      register_variable(layer + "/ffn/linear_1/weight", zeros({4, 8}));
      register_variable(layer + "/ffn/linear_1/bias",
                        StorageView({4}, std::vector<float>{20000, -20000, 0, 0}));
    }
    set_compute_type(device == gpu_device ? ComputeType::FLOAT16 : ComputeType::FLOAT32,
                     device, 0);
    set_device(device);
  }
protected:
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

TEST(GPULayerTest, ConfigFlagKeepsActivationsInFloat32) {
  SKIP_IF_NO_DEVICE(gpu_device);
  const auto encode = [](const models::Model& model) {
    layers::TransformerEncoder encoder(model, "encoder");
    const StorageView ids({1, 3}, std::vector<int32_t>{0, 1, 0}, model.device());
    StorageView output(encoder.output_type(), model.device());
    // The residuals reach 80000 and -80000, over the FP16 maximum of 65504.
    encoder({ids}, nullptr, output);
    return output;
  };

  const Float32ActivationsModel model(gpu_device, true);
  EXPECT_EQ(model.effective_compute_type(), ComputeType::FLOAT32);
  EXPECT_EQ(model.get_variable("encoder/embeddings/weight").dtype(), DataType::FLOAT16);
  EXPECT_EQ(model.get_variable("encoder/layer_0/ffn/linear_0/weight").dtype(), DataType::FLOAT16);
  const StorageView output = encode(model);
  EXPECT_EQ(output.dtype(), DataType::FLOAT32);
  expect_storage_eq(output, encode(Float32ActivationsModel(Device::CPU, true)), 1e-4);

  const Float32ActivationsModel unmarked_model(gpu_device, false);
  EXPECT_EQ(unmarked_model.effective_compute_type(), ComputeType::FLOAT16);
}

class T5GemmaPrecisionModel : public models::Model {
public:
  T5GemmaPrecisionModel(DataType saved_dtype, Device device, bool merged) {
    config["requires_float32_activations"] = merged;
    register_variable("decoder/layer_0/self_attention/merged_encoder_attention",
                      StorageView(int8_t(merged)));
    register_variable("embeddings/weight", StorageView({4, 4}, std::vector<float>{
        0, 1, 2, 3, 1, 2, 3, 4, 2, 3, 4, 5, 3, 4, 5, 6}).to(saved_dtype));
    register_variable("norm/gamma", StorageView({4}, 1.5f).to(saved_dtype));
    register_variable("decoder/layer_0/post_feedforward_layer_norm/gamma",
                      StorageView({4}, 1.f).to(saved_dtype));
    register_variable(merged ? "decoder/layer_0/self_attention/memory_kv/weight"
                              : "decoder/layer_0/self_attention/linear_0/weight",
                      StorageView({4, 4}, .5f).to(saved_dtype));
    set_compute_type(device == gpu_device ? ComputeType::FLOAT16 : ComputeType::FLOAT32,
                     device, 0);
    set_device(device);
  }
protected:
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

TEST(GPULayerTest, T5GemmaPromotesNormsAtLoadOnlyForGPUHalfCompute) {
  SKIP_IF_NO_DEVICE(gpu_device);
  for (DataType saved_dtype : {DataType::FLOAT16, DataType::FLOAT32})
    for (Device device : {Device::CPU, gpu_device})
      for (bool merged : {false, true}) {
        SCOPED_TRACE(::testing::Message() << int(saved_dtype) << ' '
                                          << int(device) << ' ' << merged);
        T5GemmaPrecisionModel model(saved_dtype, device, merged);
        const DataType norm_dtype = device == Device::CPU || merged
          ? DataType::FLOAT32 : DataType::FLOAT16;
        layers::LayerNorm norm(model, "norm");
        EXPECT_EQ(model.effective_compute_type(), device == gpu_device && !merged
                  ? ComputeType::FLOAT16 : ComputeType::FLOAT32);
        EXPECT_EQ(model.get_variable("norm/gamma").dtype(), norm_dtype);
        EXPECT_EQ(norm.output_type(), norm_dtype);
        expect_storage_eq(model.get_variable("norm/gamma").to_float32(),
                          StorageView({4}, 1.5f));
        const auto& weight = model.get_variable(merged
          ? "decoder/layer_0/self_attention/memory_kv/weight"
          : "decoder/layer_0/self_attention/linear_0/weight");
        const auto weight_dtype = device == gpu_device ? DataType::FLOAT16 : DataType::FLOAT32;
        EXPECT_EQ(weight.dtype(), weight_dtype);
        EXPECT_EQ(model.get_variable("embeddings/weight").dtype(), weight_dtype);
      }
}

TEST(GPULayerTest, T5GemmaPaddingRemovalRetainsMixedPrecisionResults) {
  SKIP_IF_NO_DEVICE(gpu_device);
  T5GemmaPrecisionModel model(DataType::FLOAT16, gpu_device, true);
  ASSERT_TRUE(Padder::allow_padding_removal(gpu_device, model.effective_compute_type()));
  layers::Embeddings embeddings(model, "embeddings");
  layers::Dense dense(model, "decoder/layer_0/self_attention/memory_kv");
  StorageView ids({2, 5}, std::vector<int32_t>{0, 1, 2, 0, 0, 1, 2, 3, 0, 1}, gpu_device);
  StorageView padded(DataType::FLOAT32, gpu_device), expected(DataType::FLOAT32, gpu_device);
  embeddings(ids, padded);
  dense(padded, expected);
  Padder padder(StorageView({2}, std::vector<int32_t>{3, 5}, gpu_device), 5);
  padder.remove_padding(padded);
  EXPECT_EQ(padded.shape(), (Shape{8, 4}));
  StorageView actual(DataType::FLOAT32, gpu_device);
  dense(padded, actual);
  padder.add_padding(actual);
  const auto x = actual.to_vector<float>(), y = expected.to_vector<float>();
  for (dim_t row : {0, 1})
    for (dim_t time = 0; time < (row == 0 ? 3 : 5); ++time)
      for (dim_t col = 0; col < 4; ++col)
        EXPECT_FLOAT_EQ(x[(row*5+time)*4+col], y[(row*5+time)*4+col]);
}

class PreservedEmbeddingModel : public models::Model {
public:
  PreservedEmbeddingModel(Device device, DataType saved_dtype, ComputeType compute_type) {
    register_variable("embeddings/weight", StorageView({2, 2},
                      std::vector<float>{1, 2, 3, 4}).to(saved_dtype));
    set_compute_type(compute_type, device, 0);
    set_device(device);
  }
protected:
  bool is_quantizable(const std::string&) const override { return false; }
  bool is_convertible(const StorageView&, const std::string&) const override { return false; }
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

TEST(GPULayerTest, PreservedEmbeddingStorageDoesNotEnableT5GemmaPromotion) {
  SKIP_IF_NO_DEVICE(gpu_device);
  for (Device device : {Device::CPU, gpu_device})
    for (DataType saved_dtype : {DataType::FLOAT16, DataType::FLOAT32})
      for (ComputeType compute_type : {ComputeType::FLOAT16, ComputeType::FLOAT32}) {
        if (device == Device::CPU && compute_type == ComputeType::FLOAT16)
          continue;
        PreservedEmbeddingModel model(device, saved_dtype, compute_type);
        layers::Embeddings embeddings(model, "embeddings");
        StorageView ids({2}, std::vector<int32_t>{1, 0}, device);
        StorageView output(saved_dtype, device);
        for (int repeat = 0; repeat < 2; ++repeat) {
          embeddings(ids, output);
          EXPECT_EQ(output.dtype(), saved_dtype);
          expect_storage_eq(output.to_float32(), StorageView({2, 2}, std::vector<float>{3, 4, 1, 2}));
        }
      }
}

#endif

#ifdef CT2_WITH_MPS
class QuantizedDenseModel : public models::Model {
public:
  QuantizedDenseModel() {
    // Negative weights on a positive input: the ReLU has to take all of it to zero.
    register_variable("dense/weight", StorageView({2, 4}, std::vector<int8_t>(8, -1)));
    register_variable("dense/weight_scale", StorageView({2}, std::vector<float>(2, 1.f)));
    set_compute_type(ComputeType::INT8_FLOAT16, Device::MPS, 0, false);
    set_device(Device::MPS);
  }
protected:
  std::unique_ptr<Model> clone() const override { return nullptr; }
};

// A Dense with quantized weights gives its Gemm no activation, because the portable
// path applies it in Dequantize. The fused INT8 path has to receive the layer's.
TEST(MPSLayerTest, QuantizedDenseAppliesItsActivation) {
  QuantizedDenseModel model;
  const ops::ActivationType relu = ops::ActivationType::ReLU;
  layers::Dense dense(model, "dense", &relu);
  StorageView input = StorageView({1, 4}, 1.f).to_float16().to(Device::MPS);
  StorageView output(DataType::FLOAT16, Device::MPS);
  dense(input, output);
  expect_storage_eq(output.to_float32(), StorageView({1, 2}, 0.f, Device::MPS));
}

INSTANTIATE_TEST_SUITE_P(MPS, LayerDeviceFPTest,
                         ::testing::Values(FloatType{Device::MPS, DataType::FLOAT32, 1e-5},
                                           FloatType{Device::MPS, DataType::FLOAT16, 1e-2},
                                           FloatType{Device::MPS, DataType::BFLOAT16, 1e-2}),
                         fp_test_name);
#endif
