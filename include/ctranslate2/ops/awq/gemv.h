#pragma once

#include "../activation.h"
#include "../gemm.h"

namespace ctranslate2 {
  namespace ops {
    class GemvAwq : public Gemm {
    public:
      explicit GemvAwq(dim_t group_size, const ActivationType* activation_type = nullptr)
        : Gemm(1, 0, false, false, false, false, activation_type)
        , _group_size(group_size) {
        if (group_size != 64 && group_size != 128)
          throw std::invalid_argument("AWQ GEMV requires group size 64 or 128");
      }

      void operator()(const StorageView& a,
                      const StorageView& b,
                      const StorageView& scale,
                      const StorageView& zero,
                      StorageView& c,
                      const StorageView* bias = nullptr,
                      const StorageView* residual = nullptr) const;

    private:
      const dim_t _group_size;

      template <Device D, typename In, typename Out>
      void compute_gemv(const StorageView& a,
                   const StorageView& b,
                   const StorageView& scale,
                   const StorageView& zero,
                   StorageView& c) const;
      template <Device D, typename In, typename Out>
      void compute_gemv2(const StorageView& a,
                        const StorageView& b,
                        const StorageView& scale,
                        const StorageView& zero,
                        StorageView& c) const;
    };
  }
}