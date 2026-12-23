#include "ctranslate2/ops/dequantize.h"

#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    Dequantize::Dequantize(const ActivationType* activation_type)
      : _activation_type(activation_type)
    {
    }

    void Dequantize::operator()(const StorageView& input,
                                const StorageView& scale,
                                StorageView& output) const {
      PROFILE("Dequantize");
      output.resize_as(input);

      switch (input.dtype()) {
      case DataType::INT16: {
        if (input.device() != Device::CPU)
          throw std::invalid_argument("INT16 dequantization is only supported on CPU");
        if (!scale.is_scalar())
          throw std::invalid_argument("INT16 quantization scale should be a scalar value");
        dequantize<Device::CPU, int16_t, float>(input, scale, output);
        break;
      }

      case DataType::INT8: {
        if (input.empty())
          return;
        const dim_t batch_size = input.size() / input.dim(-1);
        if (scale.size() != batch_size)
          throw std::invalid_argument("INT8 dequantization expects per-batch scales");

        DEVICE_AND_FLOAT_DISPATCH("Dequantize", output.device(), output.dtype(),
                                  (dequantize<D, int8_t, T>(input, scale, output)));

        break;
      }

      default:
        throw std::invalid_argument("Dequantize: invalid quantized type " + dtype_name(input.dtype())
                                    + ", expected int8 or int16");
      }
    }

    void Dequantize::operator()(const StorageView& c,
                                const StorageView& a_scale,
                                const StorageView& b_scale,
                                const bool transpose_a,
                                const bool transpose_b,
                                StorageView& y,
                                const StorageView* bias) const {
      PROFILE("DequantizeGemmOutput");
      if (bias && bias->size() < c.dim(-1))
        throw std::invalid_argument("Dequantize: bias is smaller than the output depth");
      // The scales can come from the model file: check that they cover the output.
      if (!a_scale.is_scalar() || !b_scale.is_scalar()) {
        const dim_t depth = c.dim(-1);
        const dim_t rows = depth > 0 ? c.size() / depth : 0;
        const auto check = [&](const StorageView& scale, const bool transposed) {
          const dim_t size = transposed ? depth : rows;
          // The MPS kernels also broadcast a single value.
          if (scale.size() < size && !(y.device() == Device::MPS && scale.size() == 1))
            throw std::invalid_argument("Dequantize: scale of size " + std::to_string(scale.size())
                                        + " is smaller than " + std::to_string(size));
        };
        check(a_scale, transpose_a);
        check(b_scale, transpose_b);
      }
      y.resize_as(c);

      DEVICE_AND_FLOAT_DISPATCH(
        "DequantizeGemmOutput", y.device(), y.dtype(),
        (dequantize_gemm_output<D, T>(c, a_scale, b_scale, transpose_a, transpose_b, bias, y)));
    }

  }
}
