#include "ctranslate2/layers/moe.h"
#include "ctranslate2/ops/moe_topk.h"
#include "ops/storage_view_overlap.h"

#include <climits>

namespace ctranslate2 {
  namespace layers {
    static ops::MoeExperts::Expert make_expert(const models::Model& model,
                                              const std::string& scope, DataType dtype,
                                              dim_t hidden, dim_t& intermediate) {
      ops::MoeExperts::Expert expert;
      expert.global_int16_scale = model.use_global_int16_scale();
      expert.round_before_cast = model.round_before_cast_in_quantization();
      const char* projections[] = {"/linear_0", "/linear_0_noact", "/linear_1"};
      for (size_t i = 0; i < 3; ++i) {
        const std::string name = scope + projections[i];
        if (model.get_variable_if_exists(name + "/bias"))
          throw std::invalid_argument("Biased MoE experts are not supported");
        const auto* packed = model.get_variable_if_exists(name + "/weight_packed");
        expert.weights[i] = packed ? packed : &model.get_variable(name + "/weight");
        expert.packed[i] = packed != nullptr;
        const auto* zero = model.get_variable_if_exists(name + "/weight_zero");
        if (!zero) {
          if (expert.weights[i]->dtype() == DataType::INT8
              || expert.weights[i]->dtype() == DataType::INT16) {
            expert.quantization.scales[i] = &model.get_variable(name + "/weight_scale");
            expert.shift_compensation[i] = model.get_variable_if_exists(name + "/weight_compensation");
          }
          continue;
        }
        const auto method = model.quant_method();
        if (method != models::QUANTIZATION_TYPE::AWQ_GEMM
            && method != models::QUANTIZATION_TYPE::AWQ_GEMV)
          throw std::invalid_argument("MoE packed experts require canonical AWQ metadata");
        auto& quantization = expert.quantization;
        quantization.scales[i] = &model.get_variable(name + "/weight_scale");
        quantization.zeros[i] = zero;
        quantization.group_size = model.config.contains("quantization_group_size")
          ? model.config.at("quantization_group_size").get<dim_t>() : 0;
        quantization.gemv_layout = method == models::QUANTIZATION_TYPE::AWQ_GEMV;
      }
      intermediate = expert.validate(dtype, hidden);
      return expert;
    }

    MixtureOfExperts::MixtureOfExperts(const models::Model& model, const std::string& scope)
      : _dtype(get_default_float_type(model.effective_compute_type()))
      , _hidden(model.get_variable(scope + "/router/weight").dim(1))
      , _topk(model.get_attribute<int32_t>(scope + "/num_experts_per_token"))
      , _normalize_topk(model.get_flag_with_default(scope + "/normalize_topk", true))
      , _router(model.get_variable(scope + "/router/weight").to(DataType::FLOAT32)) {
      if (model.tensor_parallel())
        throw std::invalid_argument("Decoder MoE does not support tensor parallelism");
      if (_router.rank() != 2 || _hidden <= 0 || _topk <= 0 || _topk > _router.dim(0))
        throw std::invalid_argument("Invalid decoder MoE router shape or TopK");
      if (model.get_variable_if_exists(scope + "/router/bias"))
        throw std::invalid_argument("Decoder MoE does not support biased routers");
      if (model.layer_exists(scope + "/shared_expert")) {
        dim_t shared_width = 0;
        _shared_expert = std::make_unique<Expert>(
          make_expert(model, scope + "/shared_expert", _dtype, _hidden, shared_width));
        _shared_gate = std::make_unique<Dense>(model, scope + "/shared_expert_gate", &_sigmoid);
        if (_shared_gate->output_size() != 1)
          throw std::invalid_argument("Invalid shared MoE gate dimensions");
        const auto& quantization = _shared_expert->quantization;
        if (quantization.zeros[0] || quantization.zeros[2])
          _shared_experts = std::make_unique<ops::MoeExperts>(std::vector<Expert>{*_shared_expert});
      } else if (model.layer_exists(scope + "/shared_expert_gate"))
        throw std::invalid_argument("MoE shared gate requires a shared expert");

      std::vector<Expert> experts;
      dim_t intermediate = 0;
      for (dim_t e = 0; e < _router.dim(0); ++e) {
        dim_t width = 0;
        experts.emplace_back(make_expert(model, scope + "/experts_" + std::to_string(e),
                                         _dtype, _hidden, width));
        if (intermediate && intermediate != width)
          throw std::invalid_argument("Decoder MoE expert widths differ");
        intermediate = width;
      }
      if (model.layer_exists(scope + "/experts_" + std::to_string(experts.size())))
        throw std::invalid_argument("MoE router/expert count mismatch");
      _experts = std::make_unique<ops::MoeExperts>(std::move(experts));
      // The owned FP32 router crosses from model construction to worker streams.
      synchronize_stream(model.device());
    }

    MixtureOfExperts::~MixtureOfExperts() = default;

    void MixtureOfExperts::operator()(const StorageView& input, StorageView& output) const {
      PROFILE("MixtureOfExperts");
      if (input.dtype() != _dtype || input.device() != _router.device() || input.rank() < 2 ||
          input.dim(-1) != _hidden || output.dtype() != _dtype || output.device() != input.device())
        throw std::invalid_argument("Invalid decoder MoE input/output");
      if (&input == &output || ops::storage_views_overlap(input, input.size() * input.item_size(),
                                                         output, output.reserved_memory()))
        throw std::invalid_argument("Decoder MoE output must not alias input");
      const dim_t rows = input.size() / _hidden;
      if (rows > INT32_MAX)
        throw std::invalid_argument("Decoder MoE token count exceeds INT32 indices");
      output.resize_as(input);
      if (!rows)
        return;
      StorageView x(input.dtype(), input.device());
      x.view(const_cast<void*>(input.buffer()), {rows, _hidden});
      StorageView logits(DataType::FLOAT32, input.device()), ids(DataType::INT32, input.device()),
        weights(DataType::FLOAT32, input.device());
      ops::MoeRouter()(x, _router, logits);
      ops::MoeTopK{_topk, _normalize_topk}(logits, ids, weights);
      (*_experts)(x, ids, weights, output);
      output.reshape(input.shape());
      add_shared(input, output);
    }

    void MixtureOfExperts::add_shared(const StorageView& input, StorageView& output) const {
      if (!_shared_expert)
        return;
      StorageView shared(_dtype, input.device()), weight(_dtype, input.device());
      if (_shared_experts) {
        const dim_t rows = input.size() / _hidden;
        StorageView flat(input.dtype(), input.device());
        flat.view(const_cast<void*>(input.buffer()), {rows, _hidden});
        StorageView ids({rows, 1}, int32_t(0), input.device()),
          probabilities({rows, 1}, 1.f, input.device());
        (*_shared_experts)(flat, ids, probabilities, shared);
        shared.reshape(input.shape());
      } else {
        (*_shared_expert)(input, shared);
      }
      (*_shared_gate)(input, weight);
      ops::MoeAddShared()(shared, weight, output);
    }
  }
}
