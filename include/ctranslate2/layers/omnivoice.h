#pragma once

#include "ctranslate2/models/model.h"

namespace ctranslate2 {
  namespace layers {
    class OmniVoiceAudioDecoder {
    public:
      OmniVoiceAudioDecoder(const models::Model& model, std::string scope);
      StorageView operator()(const StorageView& codes) const;

    private:
      void conv(const std::string& scope, const StorageView& input, StorageView& output,
                dim_t padding = 0, dim_t dilation = 1) const;
      void snake(const std::string& scope, const StorageView& input, StorageView& output) const;
      const models::Model& _model;
      const std::string _scope;
      dim_t _books, _vocab;
      std::vector<dim_t> _strides;
    };
  }
}
