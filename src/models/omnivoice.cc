#include "ctranslate2/models/omnivoice.h"

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "ctranslate2/ops/omnivoice_unmask.h"
#include "env.h"
#ifdef CT2_WITH_CUDA
#  include "cuda/utils.h"
#  include "cuda/rounded_norm.h"
#endif
#ifdef CT2_WITH_MPS
#  include "mps/utils.h"
#endif

namespace ctranslate2 {
  namespace models {

    struct OmniVoiceCudaGraph {
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP) && CUDART_VERSION >= 11040
      StorageView ids, mask, lengths, logits;
      std::vector<int32_t> host_lengths;
      std::unique_ptr<Padder> padder;
      cudaGraphExec_t executable = nullptr;
      int device_index = 0;

      ~OmniVoiceCudaGraph() {
        const ScopedDeviceSetter setter(Device::CUDA, device_index);
        if (executable)
          cudaGraphExecDestroy(executable);
      }
#endif
    };

    OmniVoiceReplica::~OmniVoiceReplica() = default;

    static bool unquantized_half_compute(const Model& model) {
      return model.effective_compute_type() == ComputeType::FLOAT16
        || model.effective_compute_type() == ComputeType::BFLOAT16;
    }

    static std::unique_ptr<Padder> make_cuda_padder(const Model& model,
                                                   const layers::AttentionLayer& attention,
                                                   const StorageView& lengths, dim_t time) {
#if defined(CT2_WITH_CUDA) && defined(CT2_WITH_FLASH_ATTN) && !defined(CT2_USE_HIP)
      if (model.device() == Device::CUDA && unquantized_half_compute(model) && attention.head_size() == 128
          && (attention.output_type() == DataType::FLOAT16 || attention.output_type() == DataType::BFLOAT16)
          && cuda::get_device_properties(model.device_index()).major >= 8
          && read_bool_from_env("CT2_OMNIVOICE_FUSED_ATTENTION", true)
          && read_bool_from_env("CT2_CUDA_PACKED_SEQUENCE", true))
        return std::make_unique<Padder>(lengths, time, 1, Device::CUDA);
#endif
      return nullptr;
    }

    bool OmniVoiceModel::is_quantizable(const std::string& name) const {
      return Model::is_quantizable(name) && name.find("embeddings") == std::string::npos
        && name.compare(0, 14, "audio_decoder/") != 0;
    }

    bool OmniVoiceModel::is_linear_weight(const std::string& name) const {
      return is_quantizable(name);
    }

    bool OmniVoiceModel::is_convertible(const StorageView& variable, const std::string& name) const {
      return name.compare(0, 14, "audio_decoder/") != 0 && Model::is_convertible(variable, name);
    }

    std::unique_ptr<Model> OmniVoiceModel::clone() const {
      return std::make_unique<OmniVoiceModel>(*this);
    }

    std::unique_ptr<OmniVoiceReplica> OmniVoiceReplica::create_from_model(const Model& model) {
      const auto* concrete = dynamic_cast<const OmniVoiceModel*>(&model);
      if (!concrete)
        throw std::invalid_argument("The model is not an OmniVoice model");
      if (model.tensor_parallel())
        throw std::invalid_argument("OmniVoice tensor parallelism is not supported");
      if (model.use_flash_attention())
        throw std::invalid_argument("OmniVoice selects its bidirectional attention path automatically");
      const auto setter = model.get_scoped_device_setter();
      return std::make_unique<OmniVoiceReplica>(
        std::static_pointer_cast<const OmniVoiceModel>(model.shared_from_this()));
    }

    OmniVoiceReplica::OmniVoiceReplica(const std::shared_ptr<const OmniVoiceModel>& model)
      : ModelReplica(model)
      , _model(model)
      , _books(model->get_attribute<int32_t>("num_audio_codebook"))
      , _vocab(model->get_attribute<int32_t>("audio_vocab_size"))
      , _heads(model->get_attribute<int32_t>("backbone/num_heads"))
      , _text_embeddings(model->get_variable("backbone/embeddings_0/weight"))
      , _audio_embeddings(model->get_variable("audio_embeddings/weight"))
      , _layers(layers::build_layers_list<const layers::TransformerEncoderLayer>(
          *model, "backbone/layer", _heads, true, ops::ActivationType::Swish))
      , _norm(*model, "backbone/layer_norm")
      , _audio_head(*model, "audio_head")
      , _audio_decoder(layers::build_optional_layer<layers::OmniVoiceAudioDecoder>(*model, "audio_decoder")) {
      if (_books <= 0 || _vocab <= 0 || _heads <= 0 || _layers.empty()
          || _text_embeddings.rank() != 2 || _audio_embeddings.rank() != 2
          || _audio_embeddings.dim(0) != _books * _vocab
          || _audio_embeddings.dim(1) != _text_embeddings.dim(1)
          || _audio_head.output_size() != _books * _vocab)
        throw std::invalid_argument("Invalid OmniVoice embedding or output dimensions");
    }

    StorageView OmniVoiceReplica::decode(const StorageView& codes) const {
      if (!_audio_decoder)
        throw std::invalid_argument("This OmniVoice conversion does not include an audio decoder");
      return (*_audio_decoder)(codes);
    }

    void OmniVoiceReplica::validate_inputs(const StorageView& ids, const StorageView& mask,
                                            const StorageView& lengths) const {
      if (ids.device() != Device::CPU || mask.device() != Device::CPU
          || lengths.device() != Device::CPU || ids.dtype() != DataType::INT32
          || mask.dtype() != DataType::INT32 || lengths.dtype() != DataType::INT32
          || ids.rank() != 3 || ids.dim(0) <= 0 || ids.dim(1) != _books || ids.dim(2) <= 0
          || mask.shape() != Shape{ids.dim(0), ids.dim(2)}
          || lengths.shape() != Shape{ids.dim(0)})
        throw std::invalid_argument("OmniVoice expects CPU INT32 IDs [B,C,T], mask [B,T], lengths [B]");
      const dim_t batch = ids.dim(0), time = ids.dim(2);
      const auto* values = ids.data<int32_t>();
      const auto* audio = mask.data<int32_t>();
      for (dim_t b = 0; b < batch; ++b) {
        if (lengths.data<int32_t>()[b] <= 0 || lengths.data<int32_t>()[b] > time)
          throw std::invalid_argument("OmniVoice sequence length is out of range");
        for (dim_t t = 0; t < time; ++t) {
          if (audio[b * time + t] != 0 && audio[b * time + t] != 1)
            throw std::invalid_argument("OmniVoice audio mask must contain zero or one");
          const dim_t count = audio[b * time + t] ? _books : 1;
          const dim_t limit = audio[b * time + t] ? _vocab : _text_embeddings.dim(0);
          for (dim_t c = 0; c < count; ++c) {
            const auto id = values[(b * _books + c) * time + t];
            if (id < 0 || id >= limit)
              throw std::invalid_argument("OmniVoice token ID is out of range");
          }
        }
      }
    }

    StorageView OmniVoiceReplica::forward(const StorageView& ids, const StorageView& mask,
                                          const StorageView& lengths, bool to_cpu) {
      validate_inputs(ids, mask, lengths);
      const auto setter = _model->get_scoped_device_setter();
      const auto device = _model->device();
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP) && CUDART_VERSION >= 11040
      // A longer forward can grow the lazy RoPE buffers. Destroy the graph
      // before those buffers are replaced, since its kernels retain pointers
      // to the buffers used during capture.
      if (_cuda_graph && ids.dim(2) > _cuda_graph->ids.dim(2))
        _cuda_graph.reset();
#endif
      auto padder = make_cuda_padder(*_model, _layers.front()->get_self_attention(), lengths, ids.dim(2));
      auto output = forward_device(ids.to(device), mask.to(device), lengths.to(device), padder.get());
      if (to_cpu)
        output = output.to(Device::CPU);
      synchronize_stream(device);
      return output;
    }

    std::vector<StorageView> OmniVoiceReplica::generate_tokens(
        const StorageView& input_ids, const StorageView& audio_mask, const StorageView& lengths,
        const std::vector<dim_t>& target_lengths, const OmniVoiceGenerationOptions& options) {
      validate_inputs(input_ids, audio_mask, lengths);
      const dim_t batch = input_ids.dim(0), time = input_ids.dim(2);
      if (target_lengths.size() != size_t(batch)
          || (!options.seeds.empty() && options.seeds.size() != size_t(batch))
          || !options.num_steps || options.num_steps > 10000
          || !std::isfinite(options.time_shift) || options.time_shift <= 0
          || !std::isfinite(options.guidance_scale) || !std::isfinite(options.layer_penalty)
          || !std::isfinite(options.position_temperature) || options.position_temperature < 0
          || _books * time > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("Invalid OmniVoice generation options");
      const int32_t mask_id = _model->get_attribute<int32_t>("audio_mask_id");
      StorageView ids({2 * batch, _books, time}, mask_id);
      StorageView mask({2 * batch, time}, int32_t(0));
      StorageView all_lengths({2 * batch}, int32_t(0));
      StorageView metadata({batch, 4}, int32_t(0));
      for (dim_t b = 0; b < batch; ++b) {
        const dim_t length = lengths.data<int32_t>()[b], target = target_lengths[b];
        if (target <= 0 || target > length)
          throw std::invalid_argument("OmniVoice target length is out of range");
        const dim_t start = length - target;
        metadata.data<int32_t>()[b * 4] = int32_t(start);
        metadata.data<int32_t>()[b * 4 + 1] = int32_t(target);
        const uint32_t seed = options.seeds.empty() ? options.seed : options.seeds[b];
        std::memcpy(metadata.data<int32_t>() + b * 4 + 3, &seed, sizeof(seed));
        all_lengths.data<int32_t>()[b] = int32_t(length);
        all_lengths.data<int32_t>()[batch + b] = int32_t(target);
        std::copy_n(audio_mask.data<int32_t>() + b * time, length,
                    mask.data<int32_t>() + b * time);
        std::fill_n(mask.data<int32_t>() + (batch + b) * time, target, 1);
        for (dim_t c = 0; c < _books; ++c) {
          const auto* source = input_ids.data<int32_t>() + (b * _books + c) * time;
          std::copy_n(source, length, ids.data<int32_t>() + (b * _books + c) * time);
          for (dim_t t = start; t < length; ++t) {
            if (!audio_mask.data<int32_t>()[b * time + t] || source[t] != mask_id)
              throw std::invalid_argument("OmniVoice targets must be masked audio positions");
          }
        }
      }
      // Metadata and schedule are host-side control data. All transformer state,
      // predictions, ranking, and token updates stay on the model device.
      const auto setter = _model->get_scoped_device_setter();
      const auto device = _model->device();
      auto device_ids = ids.to(device);
      auto device_mask = mask.to(device);
      auto device_lengths = all_lengths.to(device);
      std::unique_ptr<Padder> padder;
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP) && CUDART_VERSION >= 11040
      const bool use_graph = device == Device::CUDA
        && read_bool_from_env("CT2_OMNIVOICE_CUDA_GRAPH", true)
        && cuda::uses_async_allocator();
      if (use_graph) {
        const auto host_lengths = all_lengths.to_vector<int32_t>();
        if (!_cuda_graph || !_cuda_graph->executable || _cuda_graph->ids.shape() != device_ids.shape()
            || _cuda_graph->host_lengths != host_lengths) {
          _cuda_graph = std::make_unique<OmniVoiceCudaGraph>();
          auto& graph = *_cuda_graph;
          graph.device_index = _model->device_index();
          graph.ids = device_ids;
          graph.mask = device_mask;
          graph.lengths = device_lengths;
          graph.host_lengths = host_lengths;
          graph.padder = make_cuda_padder(*_model, _layers.front()->get_self_attention(), all_lengths, time);
          // Initialize lazy RoPE and cuBLAS state before capture. The graph's
          // output is allocated outside capture and survives every replay.
          graph.logits = forward_device(graph.ids, graph.mask, graph.lengths, graph.padder.get()).to_float32();
          const auto stream = cuda::get_cuda_stream();
          cudaGraph_t captured = nullptr;
          try {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            {
              const auto output = forward_device(graph.ids, graph.mask, graph.lengths, graph.padder.get()).to_float32();
              graph.logits.copy_from(output);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            CUDA_CHECK(cudaGraphInstantiate(&graph.executable, captured, nullptr, nullptr, 0));
          } catch (...) {
            cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
            cudaStreamIsCapturing(stream, &capture_status);
            if (capture_status != cudaStreamCaptureStatusNone)
              cudaStreamEndCapture(stream, &captured);
            if (captured)
              cudaGraphDestroy(captured);
            _cuda_graph.reset();
            throw;
          }
          cudaGraphDestroy(captured);
        } else {
          _cuda_graph->ids.copy_from(device_ids);
          _cuda_graph->mask.copy_from(device_mask);
          _cuda_graph->lengths.copy_from(device_lengths);
        }
        device_ids.shallow_copy(_cuda_graph->ids);
      } else
#endif
        padder = make_cuda_padder(*_model, _layers.front()->get_self_attention(), all_lengths, time);
      StorageView invalid_logits({1}, int32_t(0), device);
      std::vector<dim_t> remaining;
      for (const auto target : target_lengths) remaining.push_back(_books * target);
      auto timestep = [&](size_t step) {
        const float t = float(step) / float(options.num_steps);
        return options.time_shift * t / (1.f + (options.time_shift - 1.f) * t);
      };
      for (size_t step = 0; step < options.num_steps; ++step) {
        bool active = false;
        for (dim_t b = 0; b < batch; ++b) {
          dim_t count = remaining[b];
          if (step + 1 < options.num_steps) {
            const dim_t requested = dim_t(std::ceil(float(_books * target_lengths[b])
                                                   * (timestep(step + 1) - timestep(step))));
            count = std::min(requested, remaining[b]);
          }
          metadata.data<int32_t>()[b * 4 + 2] = int32_t(count);
          remaining[b] -= count;
          active |= count > 0;
        }
        if (!active) continue;
        StorageView logits;
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP) && CUDART_VERSION >= 11040
        if (use_graph) {
          CUDA_CHECK(cudaGraphLaunch(_cuda_graph->executable, cuda::get_cuda_stream()));
          logits.shallow_copy(_cuda_graph->logits);
        } else
#endif
          logits = forward_device(device_ids, device_mask, device_lengths, padder.get()).to_float32();
        ops::OmniVoiceUnmask(mask_id, options.guidance_scale, options.layer_penalty,
                            options.position_temperature, uint32_t(step))(
                              logits, metadata, device_ids, invalid_logits);
      }
      const auto host_status = invalid_logits.to(Device::CPU);
      ids = device_ids.to(Device::CPU);
      synchronize_stream(device);
      if (host_status.data<int32_t>()[0])
        throw std::runtime_error("OmniVoice generation produced non-finite logits");
      std::vector<StorageView> result;
      for (dim_t b = 0; b < batch; ++b) {
        const dim_t target = target_lengths[b];
        result.emplace_back(Shape{_books, target}, DataType::INT32);
        for (dim_t c = 0; c < _books; ++c)
          std::copy_n(ids.data<int32_t>() + (b * _books + c) * time
                        + metadata.data<int32_t>()[b * 4], target,
                      result.back().data<int32_t>() + c * target);
        for (dim_t i = 0; i < result.back().size(); ++i) {
          const auto value = result.back().data<int32_t>()[i];
          if (value < 0 || value >= _vocab || value == mask_id)
            throw std::runtime_error("OmniVoice generation returned incomplete audio codes");
        }
      }
      return result;
    }

    StorageView OmniVoiceReplica::forward_device(const StorageView& ids,
                                                 const StorageView& mask,
                                                 const StorageView& lengths, const Padder* padder) {
      const auto device = _model->device();
      const auto dtype = _layers.front()->output_type();
#ifdef CT2_WITH_CUDA
      // OmniVoice follows PyTorch's FP32 accumulation for FP16 projections.
      const cuda::UseTrueFp16GemmInScope accumulate_fp32(false);
      // Dynamic quantization amplifies small reduction-order changes. Keep
      // quantized/F32 transformer arithmetic and layouts at the original path.
      const cuda::UseFastRoundedNormInScope rounded_norm(
        cuda::use_fast_rounded_norm() && unquantized_half_compute(*_model));
#endif
      StorageView input(dtype, device), output(dtype, device);
      ops::AudioEmbedding()(ids, mask, _text_embeddings, _audio_embeddings, input);
      if (padder)
        padder->remove_padding(input);
      auto length_mask = layers::AttentionLayer::prepare_length_mask(
        lengths, _heads, ids.dim(2), false, _layers.front()->get_self_attention().multi_query());
      for (const auto& layer : _layers) {
#ifdef CT2_WITH_MPS
        // One layer bounds retained scratch memory; allocations cannot be
        // recycled while its operations are still being encoded.
        const mps::ScopedBufferRelease releases(device == Device::MPS);
#endif
        (*layer)(input, &length_mask, output, padder);
        input = std::move(output);
      }
      _norm(input, input);
      _audio_head(input, output);
      if (padder)
        padder->add_padding(output);
      output.reshape({ids.dim(0), ids.dim(2), _books, _vocab});
      ops::Transpose({0, 2, 1, 3})(output, input);
      return input;
    }

    std::future<StorageView> OmniVoice::forward(const StorageView& ids,
                                               const StorageView& mask,
                                               const StorageView& lengths,
                                               bool to_cpu) {
      return post<StorageView>([ids = ids.sync_copy(), mask = mask.sync_copy(),
                               lengths = lengths.sync_copy(), to_cpu](OmniVoiceReplica& replica) {
        return replica.forward(ids, mask, lengths, to_cpu);
      });
    }

    std::future<std::vector<StorageView>> OmniVoice::generate_tokens(
        const StorageView& ids, const StorageView& mask, const StorageView& lengths,
        const std::vector<dim_t>& target_lengths, const OmniVoiceGenerationOptions& options) {
      return post<std::vector<StorageView>>([ids = ids.sync_copy(), mask = mask.sync_copy(),
            lengths = lengths.sync_copy(), target_lengths, options](OmniVoiceReplica& replica) {
        return replica.generate_tokens(ids, mask, lengths, target_lengths, options);
      });
    }

    std::future<StorageView> OmniVoice::decode(const StorageView& codes) {
      return post<StorageView>([codes = codes.sync_copy()](OmniVoiceReplica& replica) {
        return replica.decode(codes);
      });
    }

  }
}
