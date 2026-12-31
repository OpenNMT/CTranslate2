#pragma once

#include "ctranslate2/layers/transformer.h"
#include "ctranslate2/layers/omnivoice.h"
#include "ctranslate2/models/model.h"
#include "ctranslate2/ops/audio_embedding.h"
#include "ctranslate2/replica_pool.h"

namespace ctranslate2 {
  namespace models {

    struct OmniVoiceCudaGraph;

    struct OmniVoiceGenerationOptions {
      size_t num_steps = 32;
      float guidance_scale = 2.f;
      float time_shift = 0.1f;
      float layer_penalty = 5.f;
      float position_temperature = 5.f;
      uint32_t seed = 0;
      // Empty applies seed independently to every request.
      std::vector<uint32_t> seeds;
    };

    class OmniVoiceModel : public Model {
    public:
      size_t current_spec_revision() const override { return 1; }
      bool is_quantizable(const std::string& name) const override;
      bool is_linear_weight(const std::string& name) const override;
      bool is_convertible(const StorageView& variable, const std::string& name) const override;
      std::unique_ptr<Model> clone() const override;
    };

    class OmniVoiceReplica : public ModelReplica {
    public:
      static std::unique_ptr<OmniVoiceReplica> create_from_model(const Model& model);
      explicit OmniVoiceReplica(const std::shared_ptr<const OmniVoiceModel>& model);
      ~OmniVoiceReplica() override;

      // CPU INT32 IDs [B,C,T], audio mask [B,T], and lengths [B]. Returns
      // logits [B,C,T,V] on the requested device. No autoregressive KV state.
      StorageView forward(const StorageView& ids, const StorageView& audio_mask,
                          const StorageView& lengths, bool to_cpu);
      std::vector<StorageView> generate_tokens(const StorageView& ids,
                          const StorageView& audio_mask, const StorageView& lengths,
                          const std::vector<dim_t>& target_lengths,
                          const OmniVoiceGenerationOptions& options);
      StorageView decode(const StorageView& codes) const;

    private:
      void validate_inputs(const StorageView& ids, const StorageView& audio_mask,
                           const StorageView& lengths) const;
      StorageView forward_device(const StorageView& ids, const StorageView& audio_mask,
                                 const StorageView& lengths, const Padder* padder = nullptr);
      const std::shared_ptr<const OmniVoiceModel> _model;
      const dim_t _books;
      const dim_t _vocab;
      const dim_t _heads;
      const StorageView& _text_embeddings;
      const StorageView& _audio_embeddings;
      const std::vector<std::unique_ptr<const layers::TransformerEncoderLayer>> _layers;
      const layers::LayerNorm _norm;
      const layers::Dense _audio_head;
      const std::unique_ptr<layers::OmniVoiceAudioDecoder> _audio_decoder;
      std::unique_ptr<OmniVoiceCudaGraph> _cuda_graph;
    };

    class OmniVoice : public ReplicaPool<OmniVoiceReplica> {
    public:
      using ReplicaPool::ReplicaPool;
      std::future<StorageView> forward(const StorageView& ids, const StorageView& audio_mask,
                                       const StorageView& lengths, bool to_cpu = true);
      std::future<std::vector<StorageView>> generate_tokens(const StorageView& ids,
                          const StorageView& audio_mask, const StorageView& lengths,
                          const std::vector<dim_t>& target_lengths,
                          const OmniVoiceGenerationOptions& options = {});
      std::future<StorageView> decode(const StorageView& codes);
    };

  }
}
