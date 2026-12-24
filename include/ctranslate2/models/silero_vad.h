#pragma once

#include "ctranslate2/layers/common.h"
#include "ctranslate2/models/model.h"
#include "ctranslate2/replica_pool.h"

namespace ctranslate2 {
  namespace models {

    // Silero VAD v6 (16 kHz, 512-sample chunks, float32, CPU only).
    class SileroVADModel : public Model {
    public:
      size_t current_spec_revision() const override {
        return 1;
      }
      bool is_quantizable(const std::string&) const override {
        return false;
      }
      bool is_linear_weight(const std::string&) const override {
        return false;
      }
      std::unique_ptr<Model> clone() const override {
        return std::make_unique<SileroVADModel>(*this);
      }
    };

    class SileroVADReplica : public ModelReplica {
    public:
      static std::unique_ptr<SileroVADReplica> create_from_model(const Model& model);

      SileroVADReplica(const std::shared_ptr<const SileroVADModel>& model);

      // audio: float32 [num_samples] at 16 kHz -> speech probability per 512-sample chunk.
      StorageView predict(const StorageView& audio) const;

    private:
      const std::shared_ptr<const SileroVADModel> _model;
      layers::Conv1D _stft;
      std::vector<layers::Conv1D> _encoder;
      layers::Conv1D _decoder;
      const StorageView& _w_ih;
      const StorageView& _w_hh;
      const StorageView& _b_ih;
      const StorageView& _b_hh;
    };

    class SileroVAD : public ReplicaPool<SileroVADReplica> {
    public:
      using ReplicaPool::ReplicaPool;

      std::future<StorageView> predict(const StorageView& audio);
    };

  }
}
