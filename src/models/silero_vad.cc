#include "ctranslate2/models/silero_vad.h"

#include <algorithm>
#include <cmath>

#include "ctranslate2/ops/ops.h"

namespace ctranslate2 {
  namespace models {

    static constexpr dim_t chunk_size = 512;   // new samples per step (32 ms at 16 kHz)
    static constexpr dim_t context_size = 64;  // samples carried over from the previous chunk
    static constexpr dim_t pad_size = 128;     // reflect padding on each side
    static constexpr dim_t stft_channels = 258;  // 129 real + 129 imaginary
    static constexpr dim_t stft_bins = stft_channels / 2;
    static constexpr dim_t stft_frames = 4;    // 5 frames, the first one is dropped
    static constexpr dim_t hidden_size = 128;

    static const ops::ActivationType relu = ops::ActivationType::ReLU;

    std::unique_ptr<SileroVADReplica> SileroVADReplica::create_from_model(const Model& model) {
      if (!dynamic_cast<const SileroVADModel*>(&model))
        throw std::invalid_argument("The model is not a Silero VAD model");
      if (model.device() != Device::CPU)
        throw std::invalid_argument("Silero VAD is only supported on CPU");
      const auto concrete_model = std::static_pointer_cast<const SileroVADModel>(model.shared_from_this());
      return std::make_unique<SileroVADReplica>(concrete_model);
    }

    SileroVADReplica::SileroVADReplica(const std::shared_ptr<const SileroVADModel>& model)
      : ModelReplica(model)
      , _model(model)
      , _stft(*model, "stft", /*stride=*/pad_size)
      , _decoder(*model, "decoder")
      , _w_ih(model->get_variable("lstm/weight_ih"))
      , _w_hh(model->get_variable("lstm/weight_hh"))
      , _b_ih(model->get_variable("lstm/bias_ih"))
      , _b_hh(model->get_variable("lstm/bias_hh")) {
      // The forward pass indexes raw buffers, so reject model files with unexpected weights.
      const std::pair<const char*, Shape> expected_weights[] = {
        {"stft/weight", {stft_channels, 1, 2 * pad_size}},
        {"encoder_0/weight", {128, stft_bins, 3}}, {"encoder_0/bias", {128}},
        {"encoder_1/weight", {64, 128, 3}}, {"encoder_1/bias", {64}},
        {"encoder_2/weight", {64, 64, 3}}, {"encoder_2/bias", {64}},
        {"encoder_3/weight", {hidden_size, 64, 3}}, {"encoder_3/bias", {hidden_size}},
        {"lstm/weight_ih", {4 * hidden_size, hidden_size}},
        {"lstm/weight_hh", {4 * hidden_size, hidden_size}},
        {"lstm/bias_ih", {4 * hidden_size}}, {"lstm/bias_hh", {4 * hidden_size}},
        {"decoder/weight", {1, hidden_size, 1}}, {"decoder/bias", {1}},
      };
      for (const auto& [name, shape] : expected_weights) {
        const StorageView& weight = model->get_variable(name);
        if (weight.dtype() != DataType::FLOAT32 || weight.shape() != shape)
          throw std::runtime_error(std::string("Invalid Silero VAD model: unexpected shape or type for ")
                                   + name);
      }

      const dim_t strides[] = {1, 2, 2, 1};
      for (int i = 0; i < 4; ++i)
        _encoder.emplace_back(*model, "encoder_" + std::to_string(i), strides[i], /*padding=*/1,
                              /*dilation=*/1, /*groups=*/1, &relu);
    }

    StorageView SileroVADReplica::predict(const StorageView& audio) const {
      if (audio.rank() != 1 || audio.dtype() != DataType::FLOAT32 || audio.device() != Device::CPU)
        throw std::invalid_argument("Silero VAD expects a float32 CPU array of shape [num_samples]");

      const dim_t num_samples = audio.size();
      const dim_t steps = (num_samples + chunk_size - 1) / chunk_size;
      if (steps == 0)
        return StorageView({0}, DataType::FLOAT32);

      // One window per chunk: the last 64 samples of the previous chunk, then 512 new
      // samples (zero padded at the end). The first context is zeros.
      const dim_t window_size = context_size + chunk_size;
      StorageView windows({steps, window_size}, 0.f);
      const float* x = audio.data<float>();
      float* w = windows.data<float>();
      for (dim_t t = 0; t < steps; ++t) {
        const dim_t start = t * chunk_size;
        float* row = w + t * window_size;
        if (t > 0)
          std::copy_n(x + start - context_size, context_size, row);
        std::copy_n(x + start, std::min(chunk_size, num_samples - start), row + context_size);
      }

      // Windowed DFT as a strided convolution over the reflect-padded window.
      StorageView padded, stft;
      ops::Pad1D(pad_size, pad_size)(windows, padded);
      padded.reshape({steps, 1, window_size + 2 * pad_size});
      _stft(padded, stft);

      // Magnitude of the last 4 frames: sqrt(real^2 + imag^2).
      const dim_t stft_len = stft.dim(2);
      StorageView features({steps, stft_bins, stft_frames});
      const float* s = stft.data<float>();
      float* m = features.data<float>();
      for (dim_t t = 0; t < steps; ++t)
        for (dim_t c = 0; c < stft_bins; ++c)
          for (dim_t f = 0; f < stft_frames; ++f) {
            const float re = s[(t * stft_channels + c) * stft_len + f + 1];
            const float im = s[(t * stft_channels + stft_bins + c) * stft_len + f + 1];
            m[(t * stft_bins + c) * stft_frames + f] = std::sqrt(re * re + im * im);
          }

      StorageView buffer;
      for (const auto& conv : _encoder) {
        conv(features, buffer);
        std::swap(features, buffer);
      }
      features.reshape({steps, hidden_size});

      // The LSTM runs over the chunks in order, batch of 1.
      StorageView h({1, hidden_size}, 0.f);
      StorageView c({1, hidden_size}, 0.f);
      StorageView hidden({steps, hidden_size});
      const ops::LSTMCell lstm;
      for (dim_t t = 0; t < steps; ++t) {
        StorageView input({1, hidden_size}, features.data<float>() + t * hidden_size);
        lstm(input, h, c, _w_ih, _w_hh, _b_ih, _b_hh, h, c);
        std::copy_n(h.data<float>(), hidden_size, hidden.data<float>() + t * hidden_size);
      }

      ops::ReLU()(hidden, hidden);
      hidden.reshape({steps, hidden_size, 1});
      _decoder(hidden, buffer);
      ops::Sigmoid()(buffer, buffer);
      buffer.reshape({steps});
      return buffer;
    }

    std::future<StorageView> SileroVAD::predict(const StorageView& audio) {
      return post<StorageView>(
        [audio = audio.sync_copy()](SileroVADReplica& replica) {
          return replica.predict(audio);
        });
    }

  }
}
