#include "ctranslate2/ops/flash_attention.h"

#include <limits>

#include "aiter_whisper_jit.h"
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
                   "AITER FlashAttention requires unmasked encoder self-attention");
      TENSOR_CHECK((queries.dtype() == DataType::FLOAT16 && keys.dtype() == queries.dtype()
                    && values.dtype() == queries.dtype() && queries.rank() == 4
                    && queries.shape() == keys.shape() && queries.shape() == values.shape()
                    && queries.dim(3) == 64 && queries.size() <= std::numeric_limits<int>::max()),
                   "AITER FlashAttention requires FP16 Q/K/V with matching BSHD shapes and head dimension 64");

      output.resize(queries.shape());
      if (queries.empty())
        return;

      const auto status = aiter_whisper_jit_fwd(queries.buffer(), keys.buffer(), values.buffer(),
                                                output.buffer(), queries.dim(0), queries.dim(1),
                                                queries.dim(2), _queries_scale, cuda::get_cuda_stream());
      if (status == hipErrorNotSupported)
        throw std::invalid_argument("AITER does not provide a Whisper encoder attention kernel for "
                                    "this GPU or input shape");
      CUDA_CHECK(status);
    }
  }
}
