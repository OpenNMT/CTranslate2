#include "module.h"

#include <pybind11/numpy.h>

#include <ctranslate2/models/silero_vad.h>

#include "replica_pool.h"

namespace ctranslate2 {
  namespace python {

    class SileroVADWrapper : public ReplicaPoolHelper<models::SileroVAD> {
    public:
      SileroVADWrapper(const std::string& model_path,
                       const std::string& device,
                       const std::variant<int, std::vector<int>>& device_index,
                       const StringOrMap& compute_type,
                       size_t inter_threads,
                       size_t intra_threads,
                       long max_queued_batches,
                       py::object files)
        : ReplicaPoolHelper(model_path, device, device_index, compute_type,
                            inter_threads, intra_threads, max_queued_batches,
                            /*flash_attention=*/false, /*tensor_parallel=*/false, files) {
      }

      py::array_t<float> predict(py::array_t<float, py::array::c_style | py::array::forcecast> audio) {
        if (audio.ndim() != 1)
          throw py::value_error("audio must be a 1-D array");
        const StorageView input({static_cast<dim_t>(audio.shape(0))}, const_cast<float*>(audio.data()));
        StorageView output;
        {
          py::gil_scoped_release release;
          std::shared_lock lock(_mutex);
          assert_model_is_ready();
          output = _pool->predict(input).get();
        }
        py::array_t<float> probs(output.size());
        std::copy_n(output.data<float>(), output.size(), probs.mutable_data());
        return probs;
      }
    };

    void register_silero_vad(py::module& m) {
      py::class_<SileroVADWrapper>(
        m, "SileroVAD",
        "Silero VAD v6 voice activity detection model (CPU, float32, 16 kHz).")

        .def(py::init<const std::string&, const std::string&, const std::variant<int, std::vector<int>>&, const StringOrMap&, size_t, size_t, long, py::object>(),
             py::arg("model_path"),
             py::arg("device")="cpu",
             py::kw_only(),
             py::arg("device_index")=0,
             py::arg("compute_type")="default",
             py::arg("inter_threads")=1,
             py::arg("intra_threads")=0,
             py::arg("max_queued_batches")=0,
             py::arg("files")=py::none(),
             "Loads a converted Silero VAD model from a CTranslate2 model directory.")

        .def("predict", &SileroVADWrapper::predict,
             py::arg("audio"),
             R"pbdoc(
                 Returns the speech probability of each 512-sample chunk of a waveform.

                 Arguments:
                   audio: Mono 16 kHz float array with shape ``[num_samples]``. The last
                     chunk is zero padded.

                 Returns:
                   A float32 array with shape ``[ceil(num_samples / 512)]``.
             )pbdoc")

        // Same call signature as faster_whisper.vad.SileroVADModel.__call__.
        .def("__call__",
             [](SileroVADWrapper& self,
                py::array_t<float, py::array::c_style | py::array::forcecast> audio,
                int num_samples,
                int context_size_samples) {
               if (num_samples != 512 || context_size_samples != 64)
                 throw py::value_error("Silero VAD v6 requires num_samples=512 and context_size_samples=64");
               return self.predict(audio);
             },
             py::arg("audio"),
             py::arg("num_samples")=512,
             py::arg("context_size_samples")=64,
             "Alias of predict(), compatible with faster_whisper.vad.SileroVADModel.")
        ;
    }

  }
}
