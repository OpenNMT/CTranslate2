#include "ctranslate2/ops/gemm.h"

#include "ctranslate2/ops/bias_add.h"

#include "dispatch.h"
#include "storage_view_overlap.h"

#ifdef CT2_WITH_MPS
#  include "mps/kernels.h"
#elif defined(CT2_WITH_CUDA)
#  include "gemm_gpu.h"
#endif

namespace ctranslate2 {
  namespace ops {

    // activation_type(x + bias + residual)
    void apply_bias_and_activation(StorageView& x,
                                   const StorageView* bias,
                                   const ActivationType* activation_type,
                                   const StorageView* residual,
                                   const dim_t axis) {
      if (bias) {
        const BiasAdd bias_add_op(activation_type, axis);
        bias_add_op(x, *bias, x, residual);
      } else {
        if (residual)
          Add()(*residual, x, x);
        if (activation_type)
          get_activation_op(*activation_type)(x, x);
      }
    }


    Gemm::Gemm(float alpha,
               float beta,
               bool trans_a,
               bool trans_b,
               bool a_is_packed,
               bool b_is_packed,
               const ActivationType* activation_type)
      : _activation_type(activation_type)
      , _alpha(alpha)
      , _beta(beta)
      , _trans_a(trans_a)
      , _trans_b(trans_b)
      , _a_is_packed(a_is_packed)
      , _b_is_packed(b_is_packed)
    {
    }

    template<>
    bool Gemm::try_weight_only_int8<Device::CPU>(const StorageView&,
                                                  const StorageView&,
                                                  const StorageView&,
                                                  StorageView&,
                                                  const ActivationType*,
                                                  const StorageView*,
                                                  const StorageView*) const {
      return false;
    }

    template<>
    bool Gemm::try_weight_only_int8<Device::CUDA>(const StorageView&,
                                                   const StorageView&,
                                                   const StorageView&,
                                                   StorageView&,
                                                   const ActivationType*,
                                                   const StorageView*,
                                                   const StorageView*) const {
      return false;
    }

    bool Gemm::try_weight_only_int8(const StorageView& input,
                                    const StorageView& weight,
                                    const StorageView& scale,
                                    StorageView& output,
                                    const ActivationType* activation,
                                    const StorageView* bias,
                                    const StorageView* residual) const {
      bool supported = false;
      DEVICE_DISPATCH(input.device(),
                      supported = try_weight_only_int8<D>(input,
                                                          weight,
                                                          scale,
                                                          output,
                                                          activation,
                                                          bias,
                                                          residual));
      return supported;
    }

    void Gemm::operator()(const StorageView& a,
                          const StorageView& b,
                          StorageView& c,
                          const StorageView* a_shift_compensation,
                          const StorageView* bias,
                          const StorageView* residual) const {
      PROFILE("Gemm");

#ifdef CT2_WITH_MPS
      using mps::dense_f16_fp32;
      if (a.device() == Device::MPS
          && try_compute_with_epilogue<Device::MPS>(a, b, c, a_shift_compensation, bias, residual))
        return;
#endif

#if defined(CT2_WITH_CUDA) || defined(CT2_WITH_MPS)
      // GPU Dense projections with FP32 activations and FP16 weights.
      if (a.device() != Device::CPU && a.dtype() == DataType::FLOAT32
          && b.dtype() == DataType::FLOAT16 && c.dtype() == DataType::FLOAT32
          && !_trans_a && _trans_b && !_a_is_packed && !_b_is_packed
          && _alpha == 1 && _beta == 0 && !a_shift_compensation) {
        if (a.rank() < 2 || b.rank() != 2 || a.dim(-1) <= 0 || b.dim(1) != a.dim(-1))
          throw std::invalid_argument("Invalid mixed-precision GEMM dimensions");
        const dim_t k = a.dim(-1), n = b.dim(0), m = a.size() / k;
        const auto device = a.device();
        if (b.device() != device || c.device() != device
            || (bias && (bias->device() != device || bias->size() != n))
            || (residual && (residual->device() != device || residual->size() != m * n)))
          throw std::invalid_argument("Incompatible mixed-precision GEMM operands");

        // Finish reading aliased inputs before replacing the output.
        const bool in_place = input_aliases_output(a, c) || input_aliases_output(b, c)
          || (bias && input_aliases_output(*bias, c))
          || (residual && input_aliases_output(*residual, c));
        StorageView temporary(DataType::FLOAT32, device);
        StorageView& output = in_place ? temporary : c;
        Shape shape(a.shape());
        shape.back() = n;
        output.resize(std::move(shape));
        if (m && n) {
          // Apply float bias and residual together to preserve addition order.
          const bool float_bias = bias && bias->dtype() == DataType::FLOAT32;
          dense_f16_fp32(a.data<float>(), b.data<float16_t>(),
                         bias && !float_bias ? bias->data<float16_t>() : nullptr,
                         residual && !float_bias ? residual->data<float>() : nullptr,
                         output.data<float>(), m, n, k);
          apply_bias_and_activation(output, float_bias ? bias : nullptr, _activation_type,
                                    float_bias ? residual : nullptr);
        }
        if (in_place)
          c = std::move(temporary);
        return;
      }
#endif

      switch (a.dtype()) {
      case DataType::INT8:
        DEVICE_DISPATCH(a.device(), (compute<D, int8_t, int32_t>(a, b, c, a_shift_compensation)));
        break;

      case DataType::INT16:
        if (a.device() != Device::CPU)
          throw std::invalid_argument("INT16 GEMM is only supported on CPU");
        compute<Device::CPU, int16_t, int32_t>(a, b, c, a_shift_compensation);
        break;

      case DataType::FLOAT32:
      case DataType::FLOAT16:
      case DataType::BFLOAT16: {
        DEVICE_AND_FLOAT_DISPATCH("Gemm", a.device(), a.dtype(),
                                  (compute<D, T, T>(a, b, c, a_shift_compensation)));
        break;
      }

      default:
        throw std::invalid_argument("Gemm: unsupported input type " + dtype_name(a.dtype()));
      }

      apply_bias_and_activation(c, bias, _activation_type, residual);
    }

    template <Device D, typename In, typename Out>
    void Gemm::compute(const StorageView& a,
                       const StorageView& b,
                       StorageView& c,
                       const StorageView* a_shift_compensation) const {
      const dim_t k = a.dim(_trans_a ? -2 : -1);
      const dim_t n = b.dim(_trans_b ? -2 : -1);
      const dim_t m = a.size() / k;  // Collapse leading dimensions.
      const dim_t lda = _trans_a ? m : k;
      const dim_t ldb = _trans_b ? k : n;
      const dim_t ldc = n;

      {
        Shape output_shape(a.shape());
        output_shape[output_shape.size() - 2] = a.dim(_trans_a ? -1 : -2); // m
        output_shape[output_shape.size() - 1] = n;
        c.resize(std::move(output_shape));
      }

      primitives<D>::gemm(_a_is_packed, _b_is_packed,
                          _trans_a, _trans_b,
                          m, n, k,
                          _alpha,
                          a.data<In>(), lda,
                          b.data<In>(), ldb,
                          _beta,
                          c.data<Out>(), ldc,
                          a_shift_compensation ? a_shift_compensation->data<Out>() : nullptr);
    }

    template <typename T>
    static void pack_b(const StorageView& b,
                       const bool transpose,
                       const dim_t k,
                       const dim_t n,
                       const float alpha,
                       StorageView& packed) {
      const T* src = b.data<T>();
      const dim_t pack_bytes = primitives<Device::CPU>::gemm_pack_b(src,
                                                                    transpose,
                                                                    k, n,
                                                                    alpha);

      if (pack_bytes == 0)  // Packed Gemm is not supported.
        throw std::runtime_error("Packed GEMM APIs are not supported by this GEMM backend");

      const dim_t pack_size = pack_bytes / sizeof (T);
      const dim_t b_size = b.size();

      // We want the packed storage to have the same shape as the original weight
      // so that operators can query its shape, but also have enough space to store
      // the packed data.
      packed.reserve(std::max(b_size, pack_size));
      packed.resize_as(b);

      primitives<Device::CPU>::gemm_pack_b(src,
                                           transpose,
                                           k, n,
                                           alpha,
                                           packed.data<T>());
    }

    StorageView Gemm::pack_b_input(const StorageView& b,
                                   const bool transpose,
                                   const dim_t k,
                                   const dim_t n,
                                   const float alpha) {
      if (b.device() != Device::CPU)
        throw std::invalid_argument("Packed GEMM APIs are only defined on CPU");

      DataType dtype = b.dtype();
      StorageView packed(dtype);

      switch (dtype) {
      case DataType::FLOAT32:
        pack_b<float>(b, transpose, k, n, alpha, packed);
        break;
      case DataType::INT16:
        pack_b<int16_t>(b, transpose, k, n, alpha, packed);
        break;
      case DataType::INT8:
        pack_b<int8_t>(b, transpose, k, n, alpha, packed);
        break;
      default:
        throw std::invalid_argument("Cannot pack GEMM input of type " + dtype_name(dtype));
        break;
      }

      return packed;
    }

    StorageView Gemm::compensate_u8_input(const StorageView& b,
                                          const bool transpose,
                                          const dim_t k,
                                          const dim_t n,
                                          const float alpha) {
      if (b.device() != Device::CPU && b.dtype() != DataType::INT8)
        throw std::invalid_argument("Unsigned input compensation is only defined for "
                                    "INT8 GEMM on CPU");

      StorageView compensation({n}, DataType::INT32);
      primitives<Device::CPU>::compute_u8_compensation(b.data<int8_t>(),
                                                       transpose,
                                                       k, n,
                                                       alpha,
                                                       compensation.data<int32_t>());
      return compensation;
    }

  }
}
