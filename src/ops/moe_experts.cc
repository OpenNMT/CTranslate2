#include "ctranslate2/ops/moe_experts.h"

#include <climits>
#include <cstring>
#include <utility>

#include "ctranslate2/ops/dequantize.h"
#include "ctranslate2/ops/gemm.h"
#include "ctranslate2/ops/mul.h"
#include "ctranslate2/ops/quantize.h"
#include "device_dispatch.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    template <>
    void MoeExperts::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                           const StorageView&, StorageView&) const;
    template <>
    void MoeExperts::compute_shared<Device::CUDA>(const StorageView&, StorageView&) const;
    template <>
    void MoeRouter::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                          StorageView&) const;
    template <>
    void MoeAddShared::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                             StorageView&) const;

    dim_t MoeExperts::Expert::validate(DataType dtype, dim_t hidden) const {
      std::array<Shape, 3> logical;
      for (size_t i = 0; i < 3; ++i) {
        if (!weights[i] || weights[i]->rank() != 2)
          throw std::invalid_argument("Invalid MoE expert matrix");
        const auto& weight = *weights[i];
#ifdef CT2_USE_HIP
        if (weight.device() == Device::CUDA)
          throw std::invalid_argument("Decoder MoE experts are unavailable on ROCm");
#endif
        const auto* zero = quantization.zeros[i];
        const auto* scale = quantization.scales[i];
        if (!zero) {
          const bool integer = weight.dtype() == DataType::INT8 || weight.dtype() == DataType::INT16;
          if (integer) {
            if (weight.device() == Device::CUDA)
              throw std::invalid_argument("CUDA decoder MoE requires FP32, FP16, or BF16 expert weights");
            if (dtype != DataType::FLOAT32 || weight.device() != Device::CPU
                || !scale || scale->dtype() != DataType::FLOAT32
                || (!scale->is_scalar() && scale->size() != weight.dim(0))
                || (shift_compensation[i]
                    && (weight.dtype() != DataType::INT8
                        || shift_compensation[i]->dtype() != DataType::INT32
                        || shift_compensation[i]->size() != weight.dim(0))))
              throw std::invalid_argument("Invalid CT2 integer MoE expert metadata");
          } else if (scale || shift_compensation[i] || weight.dtype() != dtype) {
            throw std::invalid_argument("Invalid floating MoE expert weight type");
          }
          logical[i] = weight.shape();
          continue;
        }
        const bool gemv = quantization.gemv_layout;
        const dim_t n = gemv ? weight.dim(0) : weight.dim(1) * 8;
        const dim_t k = gemv ? weight.dim(1) * 8 : weight.dim(0);
        const dim_t group = quantization.group_size;
        if (!scale || packed[i] || dtype != DataType::FLOAT16
            || weight.dtype() != DataType::INT32 || zero->dtype() != DataType::INT32
            || scale->dtype() != DataType::FLOAT16 || zero->rank() != 2 || scale->rank() != 2
            || n <= 0 || k <= 0 || group <= 0 || k % group)
          throw std::invalid_argument("Invalid AWQ expert dtypes/dimensions/group size");
        const dim_t groups = k / group;
        if (gemv ? (scale->dim(0) != n || scale->dim(1) < groups || zero->dim(0) != n
                    || zero->dim(1) < (groups + 7) / 8)
                 : (scale->shape() != Shape{groups, n} || zero->shape() != Shape{groups, n / 8}))
          throw std::invalid_argument("Invalid canonical AWQ expert scales/zeros");
        logical[i] = {n, k};
      }
      const dim_t intermediate = logical[0][0];
      if (hidden <= 0 || intermediate <= 0 || logical[0] != Shape{intermediate, hidden}
          || logical[1] != logical[0] || logical[2] != Shape{hidden, intermediate}
          || (quantization.zeros[0] && quantization.zeros[1]
              && (quantization.scales[0]->shape() != quantization.scales[1]->shape()
                  || quantization.zeros[0]->shape() != quantization.zeros[1]->shape())))
        throw std::invalid_argument("Incompatible MoE expert projections");
      return intermediate;
    }

    void MoeExperts::Expert::operator()(const StorageView& input, StorageView& output) const {
      if (quantization.zeros[0] || quantization.zeros[1] || quantization.zeros[2])
        throw std::invalid_argument("Packed experts require the MoeExperts operation");
      for (const auto* weight : weights)
        if (!weight)
          throw std::invalid_argument("Missing MoE expert projection");
      static const ActivationType swish = ActivationType::Swish;
      const auto project = [&](size_t index, const StorageView& x, StorageView& y,
                               const ActivationType* activation = nullptr) {
        const auto& weight = *weights[index];
        const bool integer = weight.dtype() == DataType::INT8 || weight.dtype() == DataType::INT16;
        Gemm gemm(1, 0, false, true, false, packed[index], integer ? nullptr : activation);
        if (!integer) {
          gemm(x, weight, y);
          return;
        }
        StorageView qinput(weight.dtype(), x.device()), scale(DataType::FLOAT32, x.device()),
          qoutput(DataType::INT32, x.device());
        Quantize(global_int16_scale ? Quantize::ScaleType::GLOBAL : Quantize::ScaleType::PER_LAYER,
                 bool(shift_compensation[index]), round_before_cast)(x, qinput, scale);
        gemm(qinput, weight, qoutput, shift_compensation[index]);
        Dequantize{activation}(qoutput, scale, *quantization.scales[index], false, true, y);
      };
      StorageView gate(input.dtype(), input.device()), up(input.dtype(), input.device());
      project(0, input, gate, &swish);
      project(1, input, up);
      Mul()(gate, up, gate);
      project(2, gate, output);
    }

    MoeExperts::MoeExperts(std::vector<Expert> experts)
      : _experts(std::move(experts)) {
      if (_experts.empty() || !_experts.front().weights[0])
        throw std::invalid_argument("MoE requires at least one expert");
      const auto& first = _experts.front();
      if (first.weights[0]->rank() != 2)
        throw std::invalid_argument("Invalid MoE expert matrix");
      const bool quantized = first.quantization.zeros[0] != nullptr;
      const bool integer = first.weights[0]->dtype() == DataType::INT8
        || first.weights[0]->dtype() == DataType::INT16;
      _dtype = quantized ? DataType::FLOAT16 : integer ? DataType::FLOAT32 : first.weights[0]->dtype();
      _hidden = quantized ? (first.quantization.gemv_layout
                              ? first.weights[0]->dim(1) * 8 : first.weights[0]->dim(0))
                          : first.weights[0]->dim(1);
      const dim_t intermediate = first.validate(_dtype, _hidden);
      const auto device = first.weights[0]->device();
#if defined(CT2_WITH_CUDA) && !defined(CT2_USE_HIP)
      const bool use_cuda = device == Device::CUDA;
#else
      const bool use_cuda = false;
#endif
      if (!use_cuda && device != Device::CPU && device != Device::MPS)
        throw std::invalid_argument("Unsupported decoder MoE device");
      for (const auto& expert : _experts) {
        if (expert.validate(_dtype, _hidden) != intermediate)
          throw std::invalid_argument("Decoder MoE expert widths differ");
        for (size_t i = 0; i < 3; ++i) {
          if (!expert.weights[i] || expert.weights[i]->device() != device
              || expert.weights[i]->device_index() != first.weights[0]->device_index())
            throw std::invalid_argument("MoE expert weights must be on the same device");
          if (use_cuda && (expert.packed[i] || expert.quantization.zeros[i]
                           || (_dtype != DataType::FLOAT32 && _dtype != DataType::FLOAT16
                               && _dtype != DataType::BFLOAT16)))
            throw std::invalid_argument("CUDA decoder MoE requires FP32, FP16, or BF16 expert weights");
          for (const auto* parameter : {expert.quantization.scales[i],
                                        expert.quantization.zeros[i], expert.shift_compensation[i]})
            if (parameter && (parameter->device() != device
                              || parameter->device_index() != first.weights[0]->device_index()))
              throw std::invalid_argument("MoE quantization tensors must be on the expert device");
          if (device == Device::CPU
              && expert.weights[i]->dtype() != DataType::FLOAT32
              && expert.weights[i]->dtype() != DataType::INT8
              && expert.weights[i]->dtype() != DataType::INT16)
            throw std::invalid_argument("CPU decoder MoE requires float32 or CT2 integer weights");
        }
        _weights.push_back(expert.weights);
        _quantization.push_back(expert.quantization);
      }
      if (use_cuda) {
        // Workers read this immutable table on their own streams.
        std::vector<const void*> pointers;
        pointers.reserve(3 * _experts.size());
        for (const auto& expert : _experts)
          for (const auto* weight : expert.weights)
            pointers.push_back(weight->buffer());
        StorageView host({dim_t(pointers.size() * sizeof(const void*))}, DataType::INT8);
        std::memcpy(host.buffer(), pointers.data(), host.size());
        const ScopedDeviceSetter setter(device, first.weights[0]->device_index());
        _cuda_expert_ptrs = StorageView(DataType::INT8, device);
        _cuda_expert_ptrs.copy_from(host, /*synchronous=*/true);
      }
    }

    void MoeExperts::operator()(const StorageView& input, const StorageView& ids,
                                const StorageView& weights, StorageView& output) const {
      PROFILE("MoeExperts");
      if (input.rank() != 2 || ids.rank() != 2 || weights.shape() != ids.shape()
          || ids.dim(0) != input.dim(0) || ids.dim(1) <= 0
          || ids.dim(1) > dim_t(_experts.size()) || ids.dtype() != DataType::INT32
          || weights.dtype() != DataType::FLOAT32 || input.dim(0) > INT32_MAX
          || input.dim(1) != _hidden || input.dtype() != _dtype
          || output.dtype() != input.dtype()
          || input.device() != _weights.front()[0]->device()
          || input.device_index() != _weights.front()[0]->device_index()
          || input.device() != ids.device() || input.device() != weights.device()
          || input.device() != output.device() || input.device_index() != ids.device_index()
          || input.device_index() != weights.device_index()
          || input.device_index() != output.device_index())
        throw std::invalid_argument("Invalid MoE expert input, routing or output");
      for (const auto* operand : {&input, &ids, &weights}) {
        if (input_aliases_output(*operand, output))
          throw std::invalid_argument("MoE expert output must not alias inputs");
      }
      output.resize_as(input);
      if (input.empty())
        return;
      const ScopedDeviceSetter setter(input.device(), input.device_index());
      DEVICE_DISPATCH(input.device(), compute<D>(input, ids, weights, output));
    }

    void MoeExperts::operator()(const StorageView& input, StorageView& output) const {
      PROFILE("MoeSharedExpert");
      if (_experts.size() != 1 || input.rank() != 2 || input.dim(1) != _hidden
          || input.dim(0) > INT32_MAX || input.dtype() != _dtype
          || output.dtype() != _dtype || input.device() != _weights[0][0]->device()
          || input.device_index() != _weights[0][0]->device_index()
          || output.device() != input.device() || output.device_index() != input.device_index()
          || input_aliases_output(input, output))
        throw std::invalid_argument("Invalid shared MoE expert input or output");
      output.resize_as(input);
      if (input.empty())
        return;
      const ScopedDeviceSetter setter(input.device(), input.device_index());
      DEVICE_DISPATCH(input.device(), compute_shared<D>(input, output));
    }

    void MoeRouter::operator()(const StorageView& input, const StorageView& router,
                               StorageView& logits) const {
      PROFILE("MoeRouter");
      if (input.rank() != 2 || router.rank() != 2 || input.dim(1) <= 0
          || input.dim(1) != router.dim(1)
          || router.dim(0) <= 0 || router.dtype() != DataType::FLOAT32
          || logits.dtype() != DataType::FLOAT32 || input.device() != router.device()
          || input.device() != logits.device()
          || input.device_index() != router.device_index()
          || input.device_index() != logits.device_index()
          || input_aliases_output(input, logits) || input_aliases_output(router, logits))
        throw std::invalid_argument("Invalid MoE router input or output");
      logits.resize({input.dim(0), router.dim(0)});
      if (input.empty())
        return;
      const ScopedDeviceSetter setter(input.device(), input.device_index());
      DEVICE_DISPATCH(input.device(), compute<D>(input, router, logits));
    }

    void MoeAddShared::operator()(const StorageView& shared, const StorageView& gate,
                                  StorageView& output) const {
      PROFILE("MoeAddShared");
      if (shared.rank() < 2 || shared.shape() != output.shape()
          || shared.dim(-1) <= 0 || gate.size() != shared.size() / shared.dim(-1)
          || shared.dtype() != gate.dtype() || shared.dtype() != output.dtype()
          || shared.device() != gate.device() || shared.device() != output.device()
          || shared.device_index() != gate.device_index()
          || shared.device_index() != output.device_index()
          || input_aliases_output(shared, output) || input_aliases_output(gate, output))
        throw std::invalid_argument("Invalid shared MoE expert input or output");
      if (shared.empty())
        return;
      const ScopedDeviceSetter setter(shared.device(), shared.device_index());
      DEVICE_DISPATCH(shared.device(), compute<D>(shared, gate, output));
    }

#if !defined(CT2_WITH_CUDA) || defined(CT2_USE_HIP)
    template <>
    void MoeExperts::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                           const StorageView&, StorageView&) const {
      throw std::invalid_argument("Unsupported decoder MoE device");
    }
    template <>
    void MoeExperts::compute_shared<Device::CUDA>(const StorageView&, StorageView&) const {
      throw std::invalid_argument("Unsupported decoder MoE device");
    }
    template <>
    void MoeRouter::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                          StorageView&) const {
      throw std::invalid_argument("Unsupported decoder MoE device");
    }
    template <>
    void MoeAddShared::compute<Device::CUDA>(const StorageView&, const StorageView&,
                                             StorageView&) const {
      throw std::invalid_argument("Unsupported decoder MoE device");
    }
#endif
  }
}
