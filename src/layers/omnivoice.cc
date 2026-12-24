#include "ctranslate2/layers/omnivoice.h"

#include "ctranslate2/ops/audio_embedding.h"
#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/ops/snake.h"

#include <limits>

namespace ctranslate2 {
  namespace layers {
    OmniVoiceAudioDecoder::OmniVoiceAudioDecoder(const models::Model& model, std::string scope)
      : _model(model)
      , _books(model.get_attribute<int32_t>(scope + "/books"))
      , _vocab(model.get_attribute<int32_t>(scope + "/vocab"))
      , _embeddings(model.get_variable(scope + "/embeddings/weight")) {
      const auto parameter = [&](const std::string& name) -> const StorageView* {
        const auto& value = model.get_variable(name);
        if (value.dtype() != DataType::FLOAT32 || value.device() != model.device()
            || value.device_index() != model.device_index())
          throw std::invalid_argument("OmniVoice decoder weights require FP32 on the model device: " + name);
        return &value;
      };
      parameter(scope + "/embeddings/weight");
      if (_books <= 0 || _vocab <= 0 || _embeddings.rank() != 2
          || _embeddings.dim(0) != _books * _vocab || _embeddings.dim(1) <= 0)
        throw std::invalid_argument("Invalid OmniVoice audio decoder embedding dimensions");
      const auto convolution = [&](const std::string& name, dim_t channels,
                                    dim_t kernel, bool transpose = false) {
        Convolution result{parameter(name + "/weight"), parameter(name + "/bias")};
        const auto& w = *result.weight;
        if (w.rank() != 3 || w.dim(0) <= 0 || w.dim(1) <= 0 || w.dim(2) != kernel
            || (transpose ? w.dim(0) : w.dim(1)) != channels
            || result.bias->shape() != Shape{transpose ? w.dim(1) : w.dim(0)})
          throw std::invalid_argument("Invalid OmniVoice decoder convolution: " + name);
        return result;
      };
      const auto alpha = [&](const std::string& name, dim_t channels) {
        const auto* value = parameter(name + "/alpha");
        if (value->shape() != Shape{channels} && value->shape() != Shape{1, channels, 1})
          throw std::invalid_argument("Invalid OmniVoice decoder Snake shape: " + name);
        return value;
      };
      _projection = convolution(scope + "/projection", _embeddings.dim(1), 1);
      _initial = convolution(scope + "/conv1", _projection.weight->dim(0), 7);
      dim_t channels = _initial.weight->dim(0);
      for (size_t i = 0; model.layer_exists(scope + "/block_" + std::to_string(i)); ++i) {
        const auto prefix = scope + "/block_" + std::to_string(i);
        Block block;
        block.stride = model.get_attribute<int32_t>(prefix + "/stride");
        if (block.stride <= 0 || block.stride > std::numeric_limits<dim_t>::max() / 2)
          throw std::invalid_argument("Invalid OmniVoice audio decoder stride");
        block.snake = alpha(prefix + "/snake", channels);
        block.conv = convolution(prefix + "/conv", channels, 2 * block.stride, true);
        channels = block.conv.weight->dim(1);
        for (size_t j = 0; j < block.units.size(); ++j) {
          const auto unit = prefix + "/unit_" + std::to_string(j);
          block.units[j] = {alpha(unit + "/snake1", channels), alpha(unit + "/snake2", channels),
                            convolution(unit + "/conv1", channels, 7),
                            convolution(unit + "/conv2", channels, 1)};
          if (block.units[j].conv1.weight->dim(0) != channels
              || block.units[j].conv2.weight->dim(0) != channels)
            throw std::invalid_argument("Invalid OmniVoice decoder residual channels");
        }
        _blocks.push_back(block);
      }
      if (_blocks.empty())
        throw std::invalid_argument("OmniVoice audio decoder requires upsampling blocks");
      _final_snake = alpha(scope + "/snake", channels);
      _final = convolution(scope + "/conv2", channels, 7);
      if (_final.weight->dim(0) != 1)
        throw std::invalid_argument("OmniVoice audio decoder requires mono output");
    }

    void OmniVoiceAudioDecoder::conv(const Convolution& weights, const StorageView& input,
                                     StorageView& output, dim_t padding, dim_t dilation) {
      ops::Conv1D(1, padding, dilation)(input, *weights.weight, *weights.bias, output);
    }

    StorageView OmniVoiceAudioDecoder::operator()(const StorageView& codes) const {
      if (codes.device() != Device::CPU || codes.dtype() != DataType::INT32
          || codes.rank() != 3 || codes.dim(0) <= 0 || codes.dim(1) != _books || codes.dim(2) <= 0)
        throw std::invalid_argument("OmniVoice audio codes must be CPU INT32 [B,C,T]");
      for (dim_t i = 0; i < codes.size(); ++i)
        if (codes.data<int32_t>()[i] < 0 || codes.data<int32_t>()[i] >= _vocab)
          throw std::invalid_argument("OmniVoice codec token is out of range");
      const auto setter = _model.get_scoped_device_setter();
      const auto device = _model.device();
      StorageView hidden(DataType::FLOAT32, device), transposed(DataType::FLOAT32, device);
      ops::AudioEmbedding()(codes.to(device), _embeddings, hidden);
      ops::Transpose({0, 2, 1})(hidden, transposed);
      conv(_projection, transposed, hidden);
      conv(_initial, hidden, transposed, 3);
      hidden = std::move(transposed);
      for (const auto& block : _blocks) {
        ops::Snake()(hidden, *block.snake, transposed);
        ops::ConvTranspose1D(block.stride, (block.stride + 1) / 2, block.stride % 2)(
          transposed, *block.conv.weight, *block.conv.bias, hidden);
        for (size_t j = 0; j < block.units.size(); ++j) {
          const auto& unit = block.units[j];
          const dim_t dilation = j == 0 ? 1 : (j == 1 ? 3 : 9);
          ops::Snake()(hidden, *unit.snake1, transposed);
          StorageView inner(DataType::FLOAT32, device);
          conv(unit.conv1, transposed, inner, 3 * dilation, dilation);
          ops::Snake()(inner, *unit.snake2, transposed);
          conv(unit.conv2, transposed, inner);
          ops::Add()(hidden, inner, hidden);
        }
      }
      ops::Snake()(hidden, *_final_snake, transposed);
      conv(_final, transposed, hidden, 3);
      // HiggsAudio removes DAC's final tanh. Preserve raw PCM amplitudes.
      auto output = hidden.to(Device::CPU);
      synchronize_stream(device);
      return output;
    }
  }
}
