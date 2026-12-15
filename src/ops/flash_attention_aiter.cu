#include "ctranslate2/ops/flash_attention.h"

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>

#include "cuda/utils.h"
#include "whisper_attention.h"

namespace ctranslate2 {
  namespace ops {
    static hipFunction_t get_aiter_kernel(const aiter_aot::KernelImage& image) {
      // HIP modules are device-specific. Keep the code loaded for the lifetime of
      // the process because a previously launched kernel can still be in flight.
      static std::mutex mutex;
      static std::map<std::pair<int, int>, hipFunction_t> functions;
      const auto key = std::make_pair(get_device_index(Device::CUDA), image.heads);
      const std::lock_guard<std::mutex> lock(mutex);
      const auto it = functions.find(key);
      if (it != functions.end())
        return it->second;

      hipModule_t module;
      CUDA_CHECK(hipModuleLoadData(&module, image.code));
      hipFunction_t function;
      const auto status = hipModuleGetFunction(&function, module, image.name);
      if (status != hipSuccess) {
        (void)hipModuleUnload(module);
        CUDA_CHECK(status);
      }
      return functions.emplace(key, function).first->second;
    }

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

      const int heads = queries.dim(2);
      const auto* image = std::find_if(std::begin(aiter_aot::kernels), std::end(aiter_aot::kernels),
                                      [heads](const auto& kernel) { return kernel.heads == heads; });
      TENSOR_CHECK((image != std::end(aiter_aot::kernels)),
                   "AITER FlashAttention has no kernel for this Whisper encoder head count");

      auto* q = queries.buffer();
      auto* k = keys.buffer();
      auto* v = values.buffer();
      auto* out = output.buffer();
      int sequence = queries.dim(1);
      int batch = queries.dim(0);
      float scale = _queries_scale;
      void* global_scratch = nullptr;
      void* profile_scratch = nullptr;
      void* args[] = {&q, &k, &v, &out, &sequence, &batch, &scale,
                      &global_scratch, &profile_scratch};
      const unsigned blocks = batch * heads * ((sequence + aiter_aot::block_m - 1) / aiter_aot::block_m);
      CUDA_CHECK(hipModuleLaunchKernel(get_aiter_kernel(*image), blocks, 1, 1,
                                       aiter_aot::threads, 1, 1, image->shared,
                                       cuda::get_cuda_stream(), args, nullptr));
    }
  }
}
