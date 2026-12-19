#include "ctranslate2/ops/flash_attention.h"

#include "fly_mha.h"
#include "cuda/utils.h"

namespace ctranslate2 {
  namespace ops {
    template<>
    void FlashAttention::compute<Device::CUDA>(StorageView& queries,
                                               StorageView& keys,
                                               StorageView& values,
                                               StorageView& output,
                                               StorageView* cached_keys,
                                               StorageView* cached_values,
                                               StorageView* attention,
                                               bool,
                                               StorageView* rotary_cos,
                                               StorageView* rotary_sin,
                                               bool,
                                               StorageView* alibi,
                                               dim_t offset) const {
      TENSOR_CHECK((!_is_causal && _sliding_window <= 0 && offset == 0
                    && !cached_keys && !cached_values && !attention
                    && !rotary_cos && !rotary_sin && !alibi),
                   "FlyDSL attention requires unmasked encoder self-attention");
      TENSOR_CHECK((queries.dtype() == DataType::FLOAT16 && keys.dtype() == queries.dtype()
                    && values.dtype() == queries.dtype() && queries.rank() == 4
                    && queries.shape() == keys.shape() && queries.shape() == values.shape()
                    && queries.dim(3) == 64),
                   "FlyDSL attention requires FP16 Q/K/V with matching BSHD shapes and head dimension 64");
      TENSOR_CHECK((_queries_scale == 0.125f), "FlyDSL attention requires a query scale of 1/8");
      TENSOR_CHECK((queries.dim(0) <= 65535 && queries.dim(1) <= 1500 && queries.dim(2) <= 256),
                   "FlyDSL attention supports batch <= 65535, sequence length <= 1500, and heads <= 256");

      output.resize(queries.shape());
      if (queries.empty())
        return;

      const auto status = flydsl_mha_f16_d64(queries.buffer(), keys.buffer(), values.buffer(),
                                             output.buffer(), queries.dim(0), queries.dim(1),
                                             queries.dim(2), cuda::get_cuda_stream());
      if (status == hipErrorNoBinaryForGpu || status == hipErrorNotSupported)
        throw std::invalid_argument("The linked FlyDSL library has no Whisper attention kernel for this GPU");
      CUDA_CHECK(status);
    }
  }
}
