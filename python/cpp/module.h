#pragma once

#include <pybind11/pybind11.h>
#include <pybind11/chrono.h>

namespace py = pybind11;

namespace ctranslate2 {
  namespace python {

    void register_profiling(py::module& m);
    void register_encoder(py::module& m);
    void register_drama3(py::module& m);
    void register_omnivoice(py::module& m);
    void register_generation_result(py::module& m);
    void register_generator(py::module& m);
    void register_logging(py::module& m);
    void register_scoring_result(py::module& m);
    void register_storage_view(py::module& m);
    void register_translation_result(py::module& m);
    void register_translation_stats(py::module& m);
    void register_translator(py::module& m);
    void register_whisper(py::module& m);
    void register_wav2vec2(py::module& m);
    void register_wav2vec2bert(py::module& m);
    void register_silero_vad(py::module& m);
    void register_mpi(py::module& m);

  }
}
