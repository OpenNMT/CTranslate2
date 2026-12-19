#include "ctranslate2/layers/omnivoice.h"

#include "ctranslate2/ops/audio_embedding.h"
#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/ops/snake.h"

namespace ctranslate2 {
  namespace layers {
    OmniVoiceAudioDecoder::OmniVoiceAudioDecoder(const models::Model& model, std::string scope)
      : _model(model), _scope(std::move(scope))
      , _books(model.get_attribute<int32_t>(_scope + "/books"))
      , _vocab(model.get_attribute<int32_t>(_scope + "/vocab")) {
      for (size_t i = 0; model.layer_exists(_scope + "/block_" + std::to_string(i)); ++i) {
        const auto stride = model.get_attribute<int32_t>(_scope + "/block_" + std::to_string(i) + "/stride");
        if (stride <= 0) throw std::invalid_argument("Invalid OmniVoice audio decoder stride");
        _strides.push_back(stride);
      }
      const auto& weight = model.get_variable(_scope + "/embeddings/weight");
      if (_books <= 0 || _vocab <= 0 || _strides.empty() || weight.rank() != 2
          || weight.dim(0) != _books * _vocab || weight.dtype() != DataType::FLOAT32)
        throw std::invalid_argument("Invalid OmniVoice audio decoder dimensions or dtype");
    }

    void OmniVoiceAudioDecoder::conv(const std::string& scope, const StorageView& input,
                                     StorageView& output, dim_t padding, dim_t dilation) const {
      ops::Conv1D(1, padding, dilation)(input, _model.get_variable(scope + "/weight"),
                                        _model.get_variable(scope + "/bias"), output);
    }

    void OmniVoiceAudioDecoder::snake(const std::string& scope, const StorageView& input,
                                      StorageView& output) const {
      ops::Snake()(input, _model.get_variable(scope + "/alpha"), output);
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
      StorageView mask({codes.dim(0), codes.dim(2)}, int32_t(1), device);
      StorageView hidden(DataType::FLOAT32, device), transposed(DataType::FLOAT32, device);
      ops::AudioEmbedding()(codes.to(device), mask,
        _model.get_variable(_scope + "/dummy_text/weight"),
        _model.get_variable(_scope + "/embeddings/weight"), hidden);
      ops::Transpose({0, 2, 1})(hidden, transposed);
      conv(_scope + "/projection", transposed, hidden);
      conv(_scope + "/conv1", hidden, transposed, 3);
      hidden = std::move(transposed);
      for (size_t i = 0; i < _strides.size(); ++i) {
        const auto scope = _scope + "/block_" + std::to_string(i);
        const dim_t stride = _strides[i];
        snake(scope + "/snake", hidden, transposed);
        ops::ConvTranspose1D(stride, (stride + 1) / 2, stride % 2)(
          transposed, _model.get_variable(scope + "/conv/weight"),
          _model.get_variable(scope + "/conv/bias"), hidden);
        for (size_t j = 0; j < 3; ++j) {
          const auto unit = scope + "/unit_" + std::to_string(j);
          const dim_t dilation = j == 0 ? 1 : (j == 1 ? 3 : 9);
          snake(unit + "/snake1", hidden, transposed);
          StorageView inner(DataType::FLOAT32, device);
          conv(unit + "/conv1", transposed, inner, 3 * dilation, dilation);
          snake(unit + "/snake2", inner, transposed);
          conv(unit + "/conv2", transposed, inner);
          ops::Add()(hidden, inner, hidden);
        }
      }
      snake(_scope + "/snake", hidden, transposed);
      conv(_scope + "/conv2", transposed, hidden, 3);
      // HiggsAudio removes DAC's final tanh. Preserve raw PCM amplitudes.
      auto output = hidden.to(Device::CPU);
      synchronize_stream(device);
      return output;
    }
  }
}
