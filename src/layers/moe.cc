#include "ctranslate2/layers/moe.h"
#include "ctranslate2/ops/moe_topk.h"
#include "ctranslate2/types.h"
#include "mps/moe.h"
#include "ops/storage_view_overlap.h"
#include <climits>
#ifdef CT2_WITH_MPS
#include "mps/kernels.h"
#endif

namespace ctranslate2 {
  namespace layers {
    struct MixtureOfExperts::Expert {
      Dense gate, up, down;
      Expert(const models::Model &model, const std::string &scope,
             const ops::ActivationType *activation)
          : gate(model, scope + "/linear_0", activation), up(model, scope + "/linear_0_noact"),
            down(model, scope + "/linear_1") {}
    };
#ifdef CT2_WITH_MPS
    // Validate canonical storage once at construction. Kernels receive only
    // immutable model-owned pointers and never inspect expert counts on the CPU.
    static dim_t collect_metal_expert(const models::Model &model, const std::string &scope,
                                      DataType dtype, dim_t hidden,
                                      std::array<const StorageView *, 3> &matrices,
                                      mps::ExpertQuantization &quantization) {
      const char *projections[] = {"/linear_0", "/linear_0_noact", "/linear_1"};
      std::array<Shape, 3> logical;
      for (size_t i = 0; i < 3; ++i) {
        const std::string name = scope + projections[i];
        const auto &weight = model.get_variable(name + "/weight");
        matrices[i] = &weight;
        const auto *zero = model.get_variable_if_exists(name + "/weight_zero");
        if (weight.rank() != 2 || model.get_variable_if_exists(name + "/bias"))
          throw std::invalid_argument("Invalid or biased MPS MoE expert matrix");
        if (!zero) {
          if (weight.dtype() != dtype)
            throw std::invalid_argument("Unsupported MPS MoE expert weight type");
          logical[i] = weight.shape();
          continue;
        }
        const auto method = model.quant_method();
        if (method != models::QUANTIZATION_TYPE::AWQ_GEMM &&
            method != models::QUANTIZATION_TYPE::AWQ_GEMV)
          throw std::invalid_argument("MoE packed experts require canonical AWQ metadata");
        const auto &scale = model.get_variable(name + "/weight_scale");
        const bool gemv = method == models::QUANTIZATION_TYPE::AWQ_GEMV;
        const dim_t n = gemv ? weight.dim(0) : weight.dim(1) * 8;
        const dim_t k = gemv ? weight.dim(1) * 8 : weight.dim(0);
        const dim_t group_size = model.config.contains("quantization_group_size")
                                     ? model.config.at("quantization_group_size").get<dim_t>()
                                     : 0;
        if (dtype != DataType::FLOAT16 || weight.dtype() != DataType::INT32 ||
            zero->dtype() != DataType::INT32 || scale.dtype() != DataType::FLOAT16 ||
            zero->rank() != 2 || scale.rank() != 2 || n <= 0 || k <= 0 || group_size <= 0 ||
            k % group_size)
          throw std::invalid_argument("Invalid AWQ expert dtypes/dimensions/group size");
        const dim_t groups = k / group_size;
        if (gemv ? (scale.dim(0) != n || scale.dim(1) < groups || zero->dim(0) != n ||
                    zero->dim(1) < (groups + 7) / 8)
                 : (scale.shape() != Shape{groups, n} || zero->shape() != Shape{groups, n / 8}))
          throw std::invalid_argument("Invalid canonical AWQ expert scales/zeros");
        quantization.scales[i] = &scale;
        quantization.zeros[i] = zero;
        quantization.group_size = group_size;
        quantization.gemv_layout = gemv;
        logical[i] = {n, k};
      }
      const dim_t intermediate = logical[0][0];
      if (intermediate <= 0 || logical[0] != Shape{intermediate, hidden} ||
          logical[1] != logical[0] || logical[2] != Shape{hidden, intermediate} ||
          bool(quantization.scales[0]) != bool(quantization.scales[1]) ||
          (quantization.scales[0] &&
           (quantization.scales[0]->shape() != quantization.scales[1]->shape() ||
            quantization.zeros[0]->shape() != quantization.zeros[1]->shape())))
        throw std::invalid_argument("Incompatible MPS MoE expert projections");
      return intermediate;
    }
#endif

    MixtureOfExperts::MixtureOfExperts(const models::Model &model, const std::string &scope)
        : _dtype(get_default_float_type(model.effective_compute_type())),
          _hidden(model.get_variable(scope + "/router/weight").dim(1)),
          _topk(model.get_attribute<int32_t>(scope + "/num_experts_per_token")),
          _normalize_topk(model.get_flag_with_default(scope + "/normalize_topk", true)),
          _router(model.get_variable(scope + "/router/weight").to(DataType::FLOAT32)) {
      if (model.device() != Device::CPU && model.device() != Device::MPS)
        throw std::invalid_argument("Decoder MoE currently supports CPU and MPS devices");
      if (model.tensor_parallel())
        throw std::invalid_argument("Decoder MoE does not support tensor parallelism");
      if (_router.rank() != 2 || _hidden <= 0 || _topk <= 0 || _topk > _router.dim(0))
        throw std::invalid_argument("Invalid decoder MoE router shape or TopK");
      if (model.get_variable_if_exists(scope + "/router/bias"))
        throw std::invalid_argument("Decoder MoE does not support biased routers");
      if (model.device() == Device::CPU &&
          (_dtype != DataType::FLOAT32 || model.quant_method() != models::QUANTIZATION_TYPE::CT2))
        throw std::invalid_argument("CPU decoder MoE requires CT2 weights and float32 activations");
      if (model.layer_exists(scope + "/shared_expert")) {
        const auto shared_scope = scope + "/shared_expert";
        _shared_expert = std::make_unique<Expert>(model, shared_scope, &_activation);
        _shared_gate = std::make_unique<Dense>(model, scope + "/shared_expert_gate", &_sigmoid);
        if (_shared_gate->output_size() != 1)
          throw std::invalid_argument("Invalid shared MoE gate dimensions");
#ifdef CT2_WITH_MPS
        if (model.device() == Device::MPS) {
          std::array<const StorageView *, 3> matrices{};
          mps::ExpertQuantization quantization;
          collect_metal_expert(model, shared_scope, _dtype, _hidden, matrices, quantization);
          if (quantization.scales[0] || quantization.scales[2]) {
            _metal_shared_weights.push_back(matrices);
            _metal_shared_quantization.push_back(quantization);
          }
        } else
#endif
            if (_shared_expert->down.output_size() != _hidden ||
                _shared_expert->gate.output_size() != _shared_expert->up.output_size())
          throw std::invalid_argument("Invalid shared MoE expert dimensions");
      } else if (model.layer_exists(scope + "/shared_expert_gate"))
        throw std::invalid_argument("MoE shared gate requires a shared expert");
      dim_t intermediate = 0;
      for (dim_t e = 0; e < _router.dim(0); ++e) {
        const auto expert_scope = scope + "/experts_" + std::to_string(e);
        auto expert = std::make_unique<Expert>(model, expert_scope, &_activation);
        dim_t width = 0;
#ifdef CT2_WITH_MPS
        if (model.device() == Device::MPS) {
          std::array<const StorageView *, 3> matrices{};
          mps::ExpertQuantization quantization;
          width =
              collect_metal_expert(model, expert_scope, _dtype, _hidden, matrices, quantization);
          _metal_weights.push_back(matrices);
          _metal_quantization.push_back(quantization);
        } else
#endif
        {
          width = expert->gate.output_size();
          if (expert->down.output_size() != _hidden || width != expert->up.output_size())
            throw std::invalid_argument("Decoder MoE experts have incompatible dimensions");
          const char *projections[] = {"/linear_0", "/linear_0_noact", "/linear_1"};
          for (size_t i = 0; i < 3; ++i) {
            const auto name = expert_scope + projections[i];
            const auto *raw = model.get_variable_if_exists(name + "/weight");
            const Shape expected = i == 2 ? Shape{_hidden, width} : Shape{width, _hidden};
            if ((raw && raw->shape() != expected) || model.get_variable_if_exists(name + "/bias"))
              throw std::invalid_argument("Invalid or biased CPU MoE expert projection");
          }
        }
        if (intermediate && intermediate != width)
          throw std::invalid_argument("Decoder MoE expert widths differ");
        intermediate = width;
        _experts.emplace_back(std::move(expert));
      }
      if (model.layer_exists(scope + "/experts_" + std::to_string(_experts.size())))
        throw std::invalid_argument("MoE router/expert count mismatch");
      // These owned copies cross from the construction stream to worker streams.
      if (model.device() == Device::MPS)
        synchronize_stream(Device::MPS);
    }
    MixtureOfExperts::~MixtureOfExperts() = default;

    void MixtureOfExperts::operator()(const StorageView &input, StorageView &output) const {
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
      x.view(const_cast<void *>(input.buffer()), {rows, _hidden});
      StorageView logits(DataType::FLOAT32, input.device()), ids(DataType::INT32, input.device()),
          weights(DataType::FLOAT32, input.device());
#ifdef CT2_WITH_MPS
      if (input.device() == Device::MPS) {
        logits.resize({rows, _router.dim(0)});
        mps::moe_router(input.dtype(), input.buffer(), _router.data<float>(), logits.data<float>(),
                        rows, _router.dim(0), _hidden);
      } else
#endif
        ops::Gemm(1, 0, false, true)(x, _router, logits);
      ops::MoeTopK{_topk, _normalize_topk}(logits, ids, weights);
#ifdef CT2_WITH_MPS
      if (input.device() == Device::MPS) {
        mps::moe_forward(x, ids, weights, _metal_weights, output, false, false,
                         &_metal_quantization);
        output.reshape(input.shape());
        add_shared(input, output);
        return;
      }
#endif
      output.zero();
      for (size_t e = 0; e < _experts.size(); ++e) {
        std::vector<int32_t> tokens, slots;
        for (dim_t r = 0; r < rows; ++r)
          for (dim_t j = 0; j < _topk; ++j)
            if (ids.data<int32_t>()[r * _topk + j] == int32_t(e)) {
              tokens.push_back(r);
              slots.push_back(j);
            }
        if (tokens.empty())
          continue;
        StorageView indices({dim_t(tokens.size())}, tokens), grouped, gate, up, result;
        ops::Gather()(x, indices, grouped);
        const auto &expert = *_experts[e];
        expert.gate(grouped, gate);
        expert.up(grouped, up);
        ops::Mul()(gate, up, gate);
        expert.down(gate, result);
        for (size_t i = 0; i < tokens.size(); ++i)
          for (dim_t d = 0; d < _hidden; ++d)
            output.data<float>()[tokens[i] * _hidden + d] +=
                weights.data<float>()[tokens[i] * _topk + slots[i]] *
                result.data<float>()[i * _hidden + d];
      }
      add_shared(input, output);
    }

    void MixtureOfExperts::add_shared(const StorageView &input, StorageView &output) const {
      if (!_shared_expert)
        return;
      StorageView gate(_dtype, input.device()), up(_dtype, input.device()),
          shared(_dtype, input.device()), weight(_dtype, input.device());
#ifdef CT2_WITH_MPS
      if (!_metal_shared_weights.empty()) {
        const dim_t rows = input.size() / _hidden;
        StorageView flat(input.dtype(), input.device());
        flat.view(const_cast<void *>(input.buffer()), {rows, _hidden});
        StorageView ids({rows, 1}, int32_t(0), input.device()),
            probabilities({rows, 1}, 1.f, input.device());
        mps::moe_forward(flat, ids, probabilities, _metal_shared_weights, shared, false, false,
                         &_metal_shared_quantization);
        shared.reshape(input.shape());
      } else
#endif
      {
        _shared_expert->gate(input, gate);
        _shared_expert->up(input, up);
        ops::Mul()(gate, up, gate);
        _shared_expert->down(gate, shared);
      }
      (*_shared_gate)(input, weight);
#ifdef CT2_WITH_MPS
      if (input.device() == Device::MPS) {
        mps::moe_add_shared(_dtype, shared.buffer(), weight.buffer(), output.buffer(),
                            input.size() / _hidden, _hidden);
        return;
      }
#endif
      for (dim_t i = 0; i < output.size(); ++i)
        output.data<float>()[i] += shared.data<float>()[i] * weight.data<float>()[i / _hidden];
    }
  } // namespace layers
} // namespace ctranslate2
