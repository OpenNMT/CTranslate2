#pragma once

#include "ctranslate2/models/model.h"
#include <array>

namespace ctranslate2 {
  namespace layers {
    class OmniVoiceAudioDecoder {
    public:
      OmniVoiceAudioDecoder(const models::Model& model, std::string scope);
      StorageView operator()(const StorageView& codes) const;

    private:
      struct Convolution { const StorageView *weight, *bias; };
      struct Residual {
        const StorageView *snake1, *snake2;
        Convolution conv1, conv2;
      };
      struct Block {
        dim_t stride;
        const StorageView* snake;
        Convolution conv;
        std::array<Residual, 3> units;
      };
      static void conv(const Convolution& weights, const StorageView& input, StorageView& output,
                       dim_t padding = 0, dim_t dilation = 1);
      const models::Model& _model;
      dim_t _books, _vocab;
      const StorageView& _embeddings;
      Convolution _projection, _initial, _final;
      const StorageView* _final_snake;
      std::vector<Block> _blocks;
    };
  }
}
