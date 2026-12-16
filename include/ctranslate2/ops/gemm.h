#pragma once

#include "activation.h"
#include "op.h"

namespace ctranslate2 {
  namespace ops {

    void apply_bias_and_activation(StorageView& x,
                                   const StorageView* bias,
                                   const ActivationType* activation_type,
                                   const StorageView* residual = nullptr,
                                   const dim_t axis = -1);

    class Gemm : public Op {
    public:
      Gemm(float alpha = 1,
           float beta = 1,
           bool trans_a = false,
           bool trans_b = false,
           bool a_is_packed = false,
           bool b_is_packed = false,
           const ActivationType* activation_type = nullptr);

      void operator()(const StorageView& a,
                      const StorageView& b,
                      StorageView& c,
                      const StorageView* a_shift_compensation = nullptr,
                      const StorageView* bias = nullptr,
                      const StorageView* residual = nullptr) const;

      // Attempts a backend-specific weight-only INT8 GEMM. Returns false when
      // the backend or shape is unsupported so callers can use the portable
      // quantize -> GEMM -> dequantize implementation. The activation is passed
      // in because this operator's own is unset in a quantized Dense, where the
      // portable path applies it in Dequantize.
      bool try_weight_only_int8(const StorageView& input,
                                const StorageView& weight,
                                const StorageView& scale,
                                StorageView& output,
                                const ActivationType* activation,
                                const StorageView* bias = nullptr,
                                const StorageView* residual = nullptr) const;

      // Return the packed representation of b, if implemented by the GEMM backend.
      static StorageView pack_b_input(const StorageView& b,
                                      const bool transpose,
                                      const dim_t k,
                                      const dim_t n,
                                      const float alpha);

      // Return the compensation term when s8s8s32 is implemented with u8s8s32.
      static StorageView compensate_u8_input(const StorageView& b,
                                             const bool transpose,
                                             const dim_t k,
                                             const dim_t n,
                                             const float alpha);
    protected:
      const ActivationType* _activation_type;

    private:
      float _alpha;
      float _beta;
      bool _trans_a;
      bool _trans_b;
      bool _a_is_packed;
      bool _b_is_packed;

      template <Device D, typename In, typename Out>
      void compute(const StorageView& a,
                   const StorageView& b,
                   StorageView& c,
                   const StorageView* a_shift_compensation) const;

      template <Device D>
      bool try_compute_with_epilogue(const StorageView& a,
                                     const StorageView& b,
                                     StorageView& c,
                                     const StorageView* a_shift_compensation,
                                     const StorageView* bias,
                                     const StorageView* residual) const;

      template <typename Kernel>
      bool try_half_weight_gemm(const StorageView& a,
                                const StorageView& b,
                                StorageView& c,
                                const StorageView* a_shift_compensation,
                                const StorageView* bias,
                                const StorageView* residual,
                                Kernel kernel) const;

      template <Device D>
      bool try_weight_only_int8(const StorageView& input,
                                const StorageView& weight,
                                const StorageView& scale,
                                StorageView& output,
                                const ActivationType* activation,
                                const StorageView* bias,
                                const StorageView* residual) const;
    };

  }
}
