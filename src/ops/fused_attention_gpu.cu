#ifdef CT2_WITH_OMNIVOICE_FUSED_ATTENTION

#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/ops/flash-attention/flash_fwd_launch_template.h"

#include <cmath>

namespace ctranslate2 {
  namespace ops {
    namespace {
      __global__ void extract_prefix_lengths(const int32_t* mask, int32_t* lengths,
                                             dim_t batch, dim_t stride) {
        const dim_t b = blockIdx.x * blockDim.x + threadIdx.x;
        if (b < batch)
          lengths[b] = mask[b * stride];
      }

      template <typename T>
      auto bidirectional_kernel() {
        using Traits = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, T>;
        return &flash_fwd_kernel<Traits, false, false, false, false, true, false>;
      }

      template <typename T>
      bool supports_bidirectional_kernel() {
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        static thread_local int cached_device = -1;
        static thread_local bool supported = false;
        if (device != cached_device) {
          cudaFuncAttributes attributes{};
          const auto status = cudaFuncGetAttributes(&attributes, bidirectional_kernel<T>());
          if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
            cudaGetLastError();
            supported = false;
          } else {
            CUDA_CHECK(status);
            // SM75 PTX can JIT on an SM80+ device, but the kernel body was
            // compiled out by __CUDA_ARCH__. binaryVersion alone is not enough.
            supported = attributes.ptxVersion >= 80 && attributes.binaryVersion >= 80;
          }
          cached_device = device;
        }
        return supported;
      }

      template <typename T>
      void launch_bidirectional(Flash_fwd_params& params) {
        using Traits = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, T>;
        auto kernel = bidirectional_kernel<T>();
        constexpr size_t shared_bytes = Traits::kSmemSize;
        if (shared_bytes >= 48 * 1024)
          CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
        const dim3 grid((params.seqlen_q + 63) / 64, params.b, params.h);
        kernel<<<grid, Traits::kNThreads, shared_bytes, cuda::get_cuda_stream()>>>(params);
        CUDA_CHECK(cudaGetLastError());
      }
    }

    template<>
    bool FusedAttention::compute<Device::CUDA>(const StorageView& queries,
                                               const StorageView& keys,
                                               const StorageView& values,
                                               const StorageView* values_lengths,
                                               float queries_scale,
                                               bool interleaved_queries,
                                               StorageView& output) const {
      if (!_allow_tiled || !_bidirectional_prefix || interleaved_queries
          || queries.rank() != 4 || keys.rank() != 4 || values.shape() != keys.shape()
          || queries.dim(0) != keys.dim(0) || queries.dim(1) != keys.dim(1)
          || queries.dim(3) != 128 || keys.dim(3) != 128
          || (queries.dtype() != DataType::FLOAT16 && queries.dtype() != DataType::BFLOAT16)
          || keys.dtype() != queries.dtype() || values.dtype() != queries.dtype()
          || keys.device() != queries.device() || values.device() != queries.device()
          || output.dtype() != queries.dtype() || output.device() != queries.device()
          || !std::isfinite(queries_scale) || cuda::get_device_properties().major < 8)
        return false;
      const dim_t batch = queries.dim(0), heads = queries.dim(1);
      const dim_t query_time = queries.dim(2), key_time = keys.dim(2);
      if (batch <= 0 || heads <= 0 || query_time <= 0 || key_time <= 0
          || (values_lengths && (values_lengths->dtype() != DataType::INT32
              || values_lengths->device() != queries.device()
              || values_lengths->size() != batch * heads * query_time)))
        return false;
      if (queries.dtype() == DataType::BFLOAT16
            ? !supports_bidirectional_kernel<cutlass::bfloat16_t>()
            : !supports_bidirectional_kernel<cutlass::half_t>())
        return false;
      output.resize_as(queries);
      StorageView lengths({batch}, DataType::INT32, Device::CUDA);
      if (values_lengths)
        extract_prefix_lengths<<<(batch + 127) / 128, 128, 0, cuda::get_cuda_stream()>>>(
          values_lengths->data<int32_t>(), lengths.data<int32_t>(), batch, heads * query_time);
      StorageView logsumexp({batch, heads, query_time}, DataType::FLOAT32, Device::CUDA);
      Flash_fwd_params params{};
      params.q_ptr = const_cast<void*>(queries.buffer());
      params.k_ptr = const_cast<void*>(keys.buffer());
      params.v_ptr = const_cast<void*>(values.buffer());
      params.o_ptr = output.buffer();
      params.q_batch_stride = queries.stride(0);
      params.k_batch_stride = keys.stride(0);
      params.v_batch_stride = values.stride(0);
      params.o_batch_stride = output.stride(0);
      params.q_head_stride = queries.stride(1);
      params.k_head_stride = keys.stride(1);
      params.v_head_stride = values.stride(1);
      params.o_head_stride = output.stride(1);
      params.q_row_stride = queries.stride(2);
      params.k_row_stride = keys.stride(2);
      params.v_row_stride = values.stride(2);
      params.o_row_stride = output.stride(2);
      params.b = batch;
      params.h = heads;
      params.h_k = heads;
      params.h_h_k_ratio = 1;
      params.seqlen_q = query_time;
      params.seqlen_k = key_time;
      params.seqlen_q_rounded = (query_time + 127) / 128 * 128;
      params.seqlen_k_rounded = (key_time + 127) / 128 * 128;
      params.d = params.d_rounded = 128;
      params.scale_softmax = queries_scale;
      params.scale_softmax_log2 = queries_scale * 1.4426950408889634f;
      params.seqused_k = values_lengths ? lengths.data<int32_t>() : nullptr;
      params.softmax_lse_ptr = logsumexp.buffer();
      params.p_dropout = params.rp_dropout = 1.f;
      params.p_dropout_in_uint8_t = 255;
      params.scale_softmax_rp_dropout = queries_scale;
      params.window_size_left = params.window_size_right = -1;
      params.is_bf16 = queries.dtype() == DataType::BFLOAT16;
      if (params.is_bf16)
        launch_bidirectional<cutlass::bfloat16_t>(params);
      else
        launch_bidirectional<cutlass::half_t>(params);
      return true;
    }
  }
}

#endif
