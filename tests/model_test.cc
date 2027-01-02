#include <cstring>
#include <fstream>
#include <iterator>

#include <ctranslate2/layers/transformer.h>
#include <ctranslate2/models/sequence_to_sequence.h>
#include <ctranslate2/models/model_reader.h>
#include <ctranslate2/models/language_model.h>
#include <ctranslate2/models/transformer.h>
#include <ctranslate2/ops/moe_experts.h>
#include <ctranslate2/ops/moe_topk.h>

#include <ctranslate2/decoding.h>

#include "test_utils.h"

TEST(ModelTest, MoeRouterWeightsPreserveNearCutoffSelectionDuringLoading) {
  class RouterModel : public models::TransformerDecoderModel {
  public:
    RouterModel(Device device, ComputeType type) {
      register_variable("decoder/layer_0/ffn/router/weight",
                        StorageView({2, 2}, std::vector<float>{1.0001f, 0, 1.0002f, 0}));
      register_variable("decoder/layer_0/ffn/experts_0/linear_0/weight", StorageView({4, 2}, .1f));
      set_compute_type(type, device, 0);
    }
  };
  std::vector<std::pair<Device, ComputeType>> types{{Device::CPU, ComputeType::FLOAT32}};
  if (mayiuse_int8(Device::CPU))
    types.emplace_back(Device::CPU, ComputeType::INT8_FLOAT32);
#ifdef CT2_WITH_MPS
  if (mayiuse_float16(Device::MPS))
    types.emplace_back(Device::MPS, ComputeType::FLOAT16);
#endif
  for (const auto& type : types) {
    RouterModel model(type.first, type.second);
    const auto& router = model.get_variable("decoder/layer_0/ffn/router/weight");
    ASSERT_EQ(router.dtype(), DataType::FLOAT32);
    expect_storage_eq(router, StorageView({2, 2}, std::vector<float>{1.0001f, 0, 1.0002f, 0}));
    StorageView input({1, 2}, std::vector<float>{1, 0}), logits, probabilities,
      selected(DataType::INT32);
    ops::MoeRouter()(input, router, logits);
    ops::MoeTopK{1}(logits, selected, probabilities);
    EXPECT_EQ(selected.data<int32_t>()[0], 1);
  }
}

namespace {
  class TokenTypeShapeModel : public models::LanguageModel {
  protected:
    std::unique_ptr<models::Model> clone() const override { return nullptr; }
  };

  class TokenTypeShapeEncoder : public layers::Encoder {
  public:
    size_t num_input_features() const override { return 2; }
    DataType output_type() const override { return DataType::FLOAT32; }
    dim_t output_size() const override { return 4; }
    void check_input_ids(const std::vector<StorageView>&) const override {}
    std::vector<int32_t> token_types;
  protected:
    void operator()(const std::vector<StorageView>& ids,
                    const StorageView*,
                    StorageView& output) override {
      token_types = ids[1].to_vector<int32_t>();
      Shape shape = ids[0].shape();
      shape.push_back(output_size());
      output = StorageView(shape, 1.f);
    }
  };
}

TEST(ModelTest, EncoderTokenTypeShapes) {
  auto model = std::make_shared<TokenTypeShapeModel>();
  auto encoder = std::make_unique<TokenTypeShapeEncoder>();
  auto* encoder_ptr = encoder.get();
  models::EncoderReplica replica(model, std::move(encoder));
  const StorageView ids({2, 3}, int32_t(0));
  const StorageView lengths({2}, int32_t(3));

  for (const auto& types : std::vector<std::vector<std::vector<size_t>>>{
         {{0}}, {{0, 0, 0, 0}, {0, 0, 0, 0}}, {{0, 0}, {0, 0}, {0, 0}}})
    EXPECT_THROW(replica.forward(ids, lengths, types), std::invalid_argument);

  const auto explicit_types = replica.forward(ids, lengths, {{0, 1, 0}, {1, 0, 1}});
  EXPECT_EQ(explicit_types.last_hidden_state.shape(), (Shape{2, 3, 4}));
  EXPECT_EQ(encoder_ptr->token_types, (std::vector<int32_t>{0, 1, 0, 1, 0, 1}));
  const auto default_types = replica.forward(ids, lengths);
  EXPECT_EQ(default_types.last_hidden_state.shape(), (Shape{2, 3, 4}));
  EXPECT_EQ(encoder_ptr->token_types, std::vector<int32_t>(6, 0));
}

TEST(ModelTest, Int8ComputeTypeIgnoresVariableOrder) {
  struct TestModel : models::Model {
    TestModel(DataType a, DataType b) {
      register_variable("linear/weight", StorageView({2, 2}, DataType::INT8));
      register_variable("linear/bias", StorageView({2}, a));
      register_variable("conv/bias", StorageView({2}, b));
      set_compute_type(ComputeType::DEFAULT, Device::CPU, 0, false);
    }
    std::unique_ptr<Model> clone() const override { return nullptr; }
  };

  const auto fp32 = DataType::FLOAT32;
  const auto fp16 = DataType::FLOAT16;
  const auto bf16 = DataType::BFLOAT16;
  EXPECT_EQ(TestModel(fp16, fp32).saved_compute_type(), ComputeType::INT8_FLOAT16);
  EXPECT_EQ(TestModel(fp32, fp16).saved_compute_type(), ComputeType::INT8_FLOAT16);
  EXPECT_EQ(TestModel(bf16, fp32).saved_compute_type(), ComputeType::INT8_BFLOAT16);
  EXPECT_EQ(TestModel(fp16, bf16).saved_compute_type(), ComputeType::INT8_FLOAT32);
}

TEST(ModelTest, ContainsModel) {
  ASSERT_TRUE(models::contains_model(default_model_dir()));
}

TEST(ModelTest, RejectsSerializedVariableZeroDimension) {
  const std::string model_bin(
    "\x06\x00\x00\x00\x0c\x00WhisperSpec\0\x03\x00\x00\x00"
    "\x01\x00\x00\x00\x07\x00weight\0\x02\x01\x00\x00\x00"
    "\x00\x00\x00\x00\x01\x00\x00\x00\x00", 49);

  models::ModelMemoryReader reader("test_model");
  reader.register_file("model.bin", model_bin);
  try {
    models::Model::load(reader);
    FAIL() << "Expected runtime_error";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("invalid shape"), std::string::npos);
  }
}

// Returns the default test model with additional attributes in its model.bin.
static models::ModelMemoryReader
model_with_attributes(const std::vector<std::pair<std::string, int16_t>>& attributes) {
  models::ModelMemoryReader reader("test_model");
  for (const std::string filename : {"model.bin", "source_vocabulary.txt", "target_vocabulary.txt"}) {
    std::ifstream file(default_model_dir() + "/" + filename, std::ios_base::binary);
    std::string content((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    if (filename == "model.bin") {
      // The variables start after the binary version, the name of the specification,
      // its revision, and the number of variables.
      uint16_t spec_length = 0;
      std::memcpy(&spec_length, content.data() + 4, sizeof (spec_length));
      const size_t count_offset = 4 + 2 + spec_length + 4;
      uint32_t count = 0;
      std::memcpy(&count, content.data() + count_offset, sizeof (count));
      count += attributes.size();
      std::memcpy(&content[count_offset], &count, sizeof (count));

      for (const auto& [name, value] : attributes) {
        const uint16_t name_length = name.size() + 1;
        const uint32_t num_items = 1;
        std::string variable(reinterpret_cast<const char*>(&name_length), sizeof (name_length));
        variable.append(name.c_str(), name_length);
        variable.push_back(0);  // Rank.
        variable.push_back(sizeof (value));
        variable.append(reinterpret_cast<const char*>(&num_items), sizeof (num_items));
        variable.append(reinterpret_cast<const char*>(&value), sizeof (value));
        content.insert(count_offset + sizeof (count), variable);
      }
    }

    reader.register_file(filename, content);
  }
  return reader;
}

TEST(ModelTest, RejectsInvalidAlignmentAttributes) {
  const auto num_layers = [] {
    const auto model = models::Model::load(default_model_dir());
    int16_t n = 0;
    while (model->layer_exists("decoder/layer_" + std::to_string(n)))
      ++n;
    return n;
  }();

  const auto load = [](const std::string& name, int16_t value) {
    auto reader = model_with_attributes({{name, value}});
    models::Model::load(reader)->as_sequence_to_sequence();
  };

  for (const int layer : {0, num_layers - 1, -1, -num_layers})
    EXPECT_NO_THROW(load("decoder/alignment_layer", layer)) << layer;
  for (const int layer : {int(num_layers), num_layers + 1, 1000, 32767, -num_layers - 1, -32768})
    EXPECT_THROW(load("decoder/alignment_layer", layer), std::invalid_argument) << layer;

  for (const int heads : {0, 1, 8, 9, 32767})
    EXPECT_NO_THROW(load("decoder/alignment_heads", heads)) << heads;
  for (const int heads : {-1, -32768})
    EXPECT_THROW(load("decoder/alignment_heads", heads), std::invalid_argument) << heads;
}

TEST(ModelTest, AlignmentHeadsLargerThanTheDecoder) {
  const auto get_attention = [](int16_t heads) {
    auto reader = model_with_attributes({{"decoder/alignment_heads", heads}});
    const auto model = models::Model::load(reader)->as_sequence_to_sequence();
    TranslationOptions options;
    options.return_attention = true;
    return model->translate({{"آ", "ت", "ز", "م", "و", "ن"}}, {}, options).at(0).attention;
  };

  EXPECT_EQ(get_attention(9), get_attention(8));
}

TEST(ModelTest, RejectsInvalidNumberOfHeads) {
  for (const std::string name : {"encoder/num_heads",
                                 "decoder/num_heads",
                                 "decoder/layer_0/self_attention/num_heads_kv"}) {
    const auto load = [&name](int16_t value) {
      auto reader = model_with_attributes({{name, value}});
      models::Model::load(reader)->as_sequence_to_sequence();
    };

    for (const int heads : {1, 4, 8})
      EXPECT_NO_THROW(load(heads)) << name << ' ' << heads;
    for (const int heads : {0, -1})
      EXPECT_THROW(load(heads), std::invalid_argument) << name << ' ' << heads;
  }
}

TEST(ModelTest, RejectsMissingRotaryScalingFactors) {
  const auto load = [](layers::RotaryScalingType scaling_type) {
    const std::string scope = "decoder/layer_0/self_attention";
    auto reader = model_with_attributes({{scope + "/rotary_dim", 0},
                                         {scope + "/rotary_scaling_type", int16_t(scaling_type)}});
    models::Model::load(reader)->as_sequence_to_sequence();
  };

  EXPECT_NO_THROW(load(layers::RotaryScalingType::Linear));
  EXPECT_THROW(load(layers::RotaryScalingType::Su), std::invalid_argument);
}

TEST(ModelTest, RejectsInvalidAlignmentHeads) {
  auto model = models::Model::load(default_model_dir())->as_sequence_to_sequence();
  auto& encoder_decoder = dynamic_cast<models::EncoderDecoderReplica&>(*model);
  auto& decoder = dynamic_cast<layers::TransformerDecoder&>(encoder_decoder.decoder());
  const dim_t num_layers = decoder.initial_state().size() / 4;
  const dim_t num_heads = 8;

  using Heads = std::vector<std::pair<dim_t, dim_t>>;
  EXPECT_NO_THROW(decoder.set_alignment_heads(Heads{{0, 0}, {num_layers - 1, num_heads - 1}}));
  for (const auto& [layer, head] : Heads{{num_layers, 0}, {-1, 0}, {1000000, 0},
                                         {0, num_heads}, {0, -1}, {0, 1000000}})
    EXPECT_THROW(decoder.set_alignment_heads(Heads{{0, 0}, {layer, head}}), std::invalid_argument)
      << layer << ' ' << head;
}

TEST(ModelTest, UpdateDecoderOutputLayer) {
  auto model = models::Model::load(default_model_dir())->as_sequence_to_sequence();
  auto& decoder = dynamic_cast<models::EncoderDecoderReplica&>(*model).decoder();

  decoder.update_output_layer();
  EXPECT_FALSE(decoder.output_layer_is_updated());
  EXPECT_EQ(decoder.output_size(), 43);

  // Pad to a multiple of 5.
  decoder.update_output_layer(5);
  EXPECT_TRUE(decoder.output_layer_is_updated());
  EXPECT_EQ(decoder.output_size(), 45);

  // Reset output layer.
  decoder.update_output_layer();
  EXPECT_FALSE(decoder.output_layer_is_updated());
  EXPECT_EQ(decoder.output_size(), 43);

  // Restrict to {0, 1, 2, 5} and pad to a multiple of 5.
  decoder.update_output_layer(5, {0, 1, 2, 5});
  EXPECT_TRUE(decoder.output_layer_is_updated());
  EXPECT_EQ(decoder.output_size(), 5);

  EXPECT_TRUE(decoder.is_in_output(0));
  EXPECT_TRUE(decoder.is_in_output(1));
  EXPECT_TRUE(decoder.is_in_output(2));
  EXPECT_FALSE(decoder.is_in_output(4));
  EXPECT_TRUE(decoder.is_in_output(5));

  EXPECT_EQ(decoder.to_original_word_id(0), 0);
  EXPECT_EQ(decoder.to_original_word_id(1), 1);
  EXPECT_EQ(decoder.to_original_word_id(2), 2);
  EXPECT_EQ(decoder.to_original_word_id(3), 5);
  EXPECT_EQ(decoder.to_original_word_id(4), 0);

  // Remove restriction.
  decoder.update_output_layer();
  EXPECT_FALSE(decoder.output_layer_is_updated());
  EXPECT_EQ(decoder.output_size(), 43);
}

TEST(ModelTest, LayerExists) {
  const auto model = models::Model::load(default_model_dir());
  EXPECT_TRUE(model->layer_exists("encoder/layer_0"));
  EXPECT_TRUE(model->layer_exists("encoder/layer_0/"));
  EXPECT_FALSE(model->layer_exists("encoder/layer"));
}

TEST(ModelTest, EncoderDecoderNoLength) {
  auto model = models::Model::load(default_model_dir())->as_sequence_to_sequence();
  auto& encoder_decoder = dynamic_cast<models::EncoderDecoderReplica&>(*model);
  auto& encoder = encoder_decoder.encoder();
  auto& decoder = encoder_decoder.decoder();

  StorageView input_ids({1, 6}, std::vector<int32_t>{31, 10, 19, 13, 5, 7});
  size_t decoder_start_id = 1;
  size_t decoder_end_id = 2;

  std::vector<size_t> output_w_length;
  std::vector<size_t> output_wo_length;

  {
    StorageView lengths({1}, std::vector<int32_t>{6});
    StorageView encoder_output;
    encoder(input_ids, lengths, encoder_output);

    layers::DecoderState state = decoder.initial_state();
    state.emplace("memory", encoder_output);
    state.emplace("memory_lengths", lengths);

    auto results = decode(decoder, state, {{decoder_start_id}}, {decoder_end_id});
    output_w_length = results[0].hypotheses[0];
  }

  {
    StorageView encoder_output;
    encoder(input_ids, encoder_output);

    layers::DecoderState state = decoder.initial_state();
    state.emplace("memory", encoder_output);

    auto results = decode(decoder, state, {{decoder_start_id}}, {decoder_end_id});
    output_wo_length = results[0].hypotheses[0];
  }

  EXPECT_EQ(output_wo_length, output_w_length);
}

TEST(ModelTest, DecoderIterativeSequence) {
  auto model = models::Model::load(default_model_dir())->as_sequence_to_sequence();
  auto& encoder_decoder = dynamic_cast<models::EncoderDecoderReplica&>(*model);
  auto& encoder = encoder_decoder.encoder();
  auto& decoder = encoder_decoder.decoder();

  StorageView source_ids({1, 6}, std::vector<int32_t>{31, 10, 19, 13, 5, 7});
  StorageView target_ids({1, 5}, std::vector<int32_t>{1, 3, 11, 23, 13});

  StorageView encoder_output;
  encoder(source_ids, encoder_output);

  // Forward step by step.
  layers::DecoderState state_by_step = decoder.initial_state();
  state_by_step.emplace("memory", encoder_output);
  StorageView logits_by_step;
  for (dim_t step = 0; step < target_ids.dim(1); ++step) {
    StorageView step_logits;
    StorageView step_input({1}, target_ids.at<int32_t>(step));
    decoder(step, step_input, state_by_step, &step_logits);
    step_logits.expand_dims(1);
    if (step == 0)
      logits_by_step = std::move(step_logits);
    else {
      StorageView logits_concat;
      ops::Concat(1)({&logits_by_step, &step_logits}, logits_concat);
      logits_by_step = std::move(logits_concat);
    }
  }

  // Forward sequence by sequence.
  layers::DecoderState state_sequence = decoder.initial_state();
  state_sequence.emplace("memory", encoder_output);

  StorageView seq1(target_ids.dtype());
  StorageView seq2(target_ids.dtype());
  ops::Split(-1, {3, 2})(target_ids, seq1, seq2);

  StorageView logits1;
  StorageView logits2;
  decoder(0, seq1, state_sequence, &logits1);
  decoder(seq1.dim(-1), seq2, state_sequence, &logits2);

  StorageView logits_sequence;
  ops::Concat(1)({&logits1, &logits2}, logits_sequence);

  expect_storage_eq(logits_sequence, logits_by_step, 1e-5);

  for (const auto& pair : state_by_step) {
    const auto& key = pair.first;
    if (key.rfind("self_", 0) == 0) {
      // The self-attention caches can include free space after the decoded steps.
      const ops::Slide decoded_steps(2, 0, target_ids.dim(1));
      StorageView cache_sequence;
      StorageView cache_by_step;
      decoded_steps(state_sequence[key], cache_sequence);
      decoded_steps(state_by_step[key], cache_by_step);
      expect_storage_eq(cache_sequence, cache_by_step, 1e-5);
    } else {
      expect_storage_eq(state_sequence[key], state_by_step[key], 1e-5);
    }
  }
}
