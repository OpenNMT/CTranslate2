#include "module.h"

#include <ctranslate2/models/omnivoice.h>

#include "replica_pool.h"

namespace ctranslate2 {
  namespace python {

    class OmniVoiceWrapper : public ReplicaPoolHelper<models::OmniVoice> {
    public:
      using ReplicaPoolHelper::ReplicaPoolHelper;

      StorageView forward(const StorageView& ids, const StorageView& mask,
                          const StorageView& lengths, bool to_cpu) {
        std::shared_lock lock(_mutex);
        assert_model_is_ready();
        return _pool->forward(ids, mask, lengths, to_cpu).get();
      }

      StorageView decode(const StorageView& codes) {
        std::shared_lock lock(_mutex);
        assert_model_is_ready();
        return _pool->decode(codes).get();
      }

      std::vector<StorageView> generate_tokens(const StorageView& ids, const StorageView& mask,
                  const StorageView& lengths, const std::vector<dim_t>& target_lengths,
                  size_t num_steps, float guidance_scale, float time_shift,
                  float layer_penalty, float position_temperature, uint32_t seed,
                  const std::vector<uint32_t>& seeds) {
        std::shared_lock lock(_mutex);
        assert_model_is_ready();
        models::OmniVoiceGenerationOptions options;
        options.num_steps = num_steps;
        options.guidance_scale = guidance_scale;
        options.time_shift = time_shift;
        options.layer_penalty = layer_penalty;
        options.position_temperature = position_temperature;
        options.seed = seed;
        options.seeds = seeds;
        return _pool->generate_tokens(ids, mask, lengths, target_lengths, options).get();
      }
    };

    void register_omnivoice(py::module& m) {
      py::class_<OmniVoiceWrapper>(m, "OmniVoice",
        "Native OmniVoice bidirectional audio-token model.")
        .def(py::init<const std::string&, const std::string&,
                     const std::variant<int, std::vector<int>>&,
                     const StringOrMap&, size_t, size_t, long, bool, bool, py::object>(),
             py::arg("model_path"), py::arg("device")="cpu", py::kw_only(),
             py::arg("device_index")=0, py::arg("compute_type")="default",
             py::arg("inter_threads")=1, py::arg("intra_threads")=0,
             py::arg("max_queued_batches")=0, py::arg("flash_attention")=false,
             py::arg("tensor_parallel")=false, py::arg("files")=py::none())
        .def_property_readonly("device", &OmniVoiceWrapper::device)
        .def_property_readonly("compute_type", &OmniVoiceWrapper::compute_type)
        .def_property_readonly("num_workers", &OmniVoiceWrapper::num_replicas)
        .def("decode", &OmniVoiceWrapper::decode, py::arg("audio_codes"),
             py::call_guard<py::gil_scoped_release>(),
             "CPU INT32 codes [B,C,T] -> CPU FP32 waveform [B,1,T*hop].")
        .def("generate_tokens", &OmniVoiceWrapper::generate_tokens,
             py::arg("input_ids"), py::arg("audio_mask"), py::arg("lengths"),
             py::arg("target_lengths"), py::kw_only(), py::arg("num_steps")=32,
             py::arg("guidance_scale")=2.f, py::arg("time_shift")=0.1f,
             py::arg("layer_penalty")=5.f, py::arg("position_temperature")=5.f,
             py::arg("seed")=0, py::arg("seeds")=std::vector<uint32_t>{},
             py::call_guard<py::gil_scoped_release>(),
             "Iteratively unmask audio tokens. Returns one CPU INT32 [C,T] tensor per input.")
        .def("forward", &OmniVoiceWrapper::forward,
             py::arg("input_ids"), py::arg("audio_mask"), py::arg("lengths"),
             py::arg("to_cpu")=true, py::call_guard<py::gil_scoped_release>(),
             "CPU INT32 IDs [B,C,T], audio mask [B,T] and lengths [B] -> logits [B,C,T,V].");
    }

  }
}
