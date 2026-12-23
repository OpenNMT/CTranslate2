#include "ctranslate2/ops/fused_attention.h"
#include "ctranslate2/devices.h"
#include "ctranslate2/ops/flash-attention/flash.h"
#include "ctranslate2/ops/flash-attention/flash_fwd_kernel.h"

#include "cuda/utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace ctranslate2 {
  namespace ops {
    namespace {

      template <bool Masked>
      struct PrefixScoreMask {
        static constexpr bool kHasMask = Masked;
        const int32_t* lengths;
        int queries, keys;

        template <typename Tensor>
        __device__ __forceinline__ void apply(Tensor& fragment, int key_offset,
                                              int row_offset, int warp_row_stride) const {
          if constexpr (Masked) {
            using namespace cute;
            // Use the same per-lane accumulator coordinates as flash::Mask.
            auto scores = make_tensor(fragment.data(), flash::convert_layout_acc_rowcol(fragment.layout()));
            const int col_offset = key_offset + (threadIdx.x % 4) * 2;
#pragma unroll
            for (int mi = 0; mi < size<0, 1>(scores); ++mi) {
#pragma unroll
              for (int i = 0; i < size<0, 0>(scores); ++i) {
                const int row = row_offset + mi * warp_row_stride + i * 8;
                const int length = row < queries ? lengths[row] : 0;
                const int limit = length <= 0 ? 0 : (length < keys ? length : keys);
#pragma unroll
                for (int nj = 0; nj < size<1, 1>(scores); ++nj) {
#pragma unroll
                  for (int j = 0; j < size<1, 0>(scores); ++j) {
                    if (col_offset + nj * 8 + j >= limit)
                      scores(make_coord(i, mi), make_coord(j, nj)) = -INFINITY;
                  }
                }
              }
            }
          }
        }
      };

      template <typename T, int Depth, bool Masked>
      using Traits = Flash_fwd_kernel_traits<Depth, 64, 64, 4, false, false, T>;

      template <typename T, int Depth, bool Masked>
#if __CUDA_ARCH__ >= 800
      __global__ void bidirectional_attention_kernel(__grid_constant__ const Flash_fwd_params params,
                                                     const int32_t* lengths) {
        const auto offset = (int64_t(blockIdx.y) * params.h + blockIdx.z) * params.seqlen_q;
        const PrefixScoreMask<Masked> mask{Masked ? lengths + offset : nullptr,
                                            params.seqlen_q, params.seqlen_k};
        flash::compute_attn_1rowblock<Traits<T, Depth, Masked>, false, false, false,
                                     false, false, false>(params, blockIdx.y, blockIdx.z, blockIdx.x, mask);
      }
#else
      __global__ void bidirectional_attention_kernel(const Flash_fwd_params params,
                                                     const int32_t* lengths) {}
#endif

      constexpr int row_threads = 512, row_lanes = 8, row_groups = row_threads / row_lanes;
      constexpr int row_depth = 65, row_columns = 72, row_keys = 1024, row_tile = 2;
      constexpr size_t row_shared_bytes = row_tile * (row_keys + row_groups * row_columns
                                                     + row_threads / 32 + 1) * sizeof(float);

      // Reuse each K/V load across two queries while reading odd strides
      // directly. Scores and a stable FP32 softmax stay in shared memory.
      template <typename T, bool Masked>
      __global__ void bidirectional_row_attention_kernel(const T* q, const T* k, const T* v,
                                                         const int32_t* lengths, T* output,
                                                         int queries, int keys, float scale) {
#if __CUDA_ARCH__ >= 800
        constexpr int depth = row_depth;
        constexpr int fragments = row_columns / row_lanes;
        const int lane = threadIdx.x % row_lanes, group = threadIdx.x / row_lanes;
        const unsigned group_mask = 0xffu << ((threadIdx.x % 32) / row_lanes * row_lanes);
        const int first_query = blockIdx.x * row_tile;
        const int64_t first_row = int64_t(blockIdx.y) * queries + first_query;
        const int64_t kv_offset = int64_t(blockIdx.y) * keys * depth;
        int limits[row_tile], limit = 0;
#pragma unroll
        for (int r = 0; r < row_tile; ++r) {
          int length = first_query + r < queries ? keys : 0;
          if constexpr (Masked) {
            if (length) length = lengths[first_row + r];
          }
          limits[r] = length <= 0 ? 0 : (length < keys ? length : keys);
          limit = max(limit, limits[r]);
        }
        if (!limit) {
#pragma unroll
          for (int r = 0; r < row_tile; ++r)
            if (first_query + r < queries)
              for (int d = threadIdx.x; d < depth; d += blockDim.x) output[(first_row + r) * depth + d] = T(0.f);
          return;
        }
        extern __shared__ float buffer[];
        float* scores = buffer;
        float* partials = scores + row_tile * row_keys;
        float* reduction = partials + row_tile * row_groups * row_columns;
        float* maxima = reduction + row_tile * (row_threads / 32);
        float query[row_tile][fragments];
#pragma unroll
        for (int r = 0; r < row_tile; ++r)
#pragma unroll
          for (int i = 0; i < fragments; ++i) {
            const int d = lane + i * row_lanes;
            query[r][i] = first_query + r < queries && d < depth ? float(q[(first_row + r) * depth + d]) : 0.f;
          }
        for (int key = group; key < limit; key += row_groups) {
          float score[row_tile] = {};
#pragma unroll
          for (int i = 0; i < fragments; ++i) {
            const int d = lane + i * row_lanes;
            if (d < depth) {
              const float value = float(k[kv_offset + int64_t(key) * depth + d]);
#pragma unroll
              for (int r = 0; r < row_tile; ++r) score[r] += query[r][i] * value;
            }
          }
#pragma unroll
          for (int r = 0; r < row_tile; ++r) {
#pragma unroll
            for (int offset = row_lanes / 2; offset; offset /= 2)
              score[r] += __shfl_xor_sync(group_mask, score[r], offset, row_lanes);
            if (!lane) scores[r * row_keys + key] = key < limits[r] ? score[r] * scale : -INFINITY;
          }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < row_tile; ++r) {
          float maximum = -INFINITY;
          for (int key = threadIdx.x; key < limit; key += row_threads)
            maximum = fmaxf(maximum, scores[r * row_keys + key]);
#pragma unroll
          for (int offset = 16; offset; offset /= 2)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));
          if (threadIdx.x % 32 == 0) reduction[r * (row_threads / 32) + threadIdx.x / 32] = maximum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
#pragma unroll
          for (int r = 0; r < row_tile; ++r) {
            float maximum = -INFINITY;
#pragma unroll
            for (int w = 0; w < row_threads / 32; ++w)
              maximum = fmaxf(maximum, reduction[r * (row_threads / 32) + w]);
            maxima[r] = limits[r] ? maximum : 0.f;
          }
        }
        __syncthreads();
#pragma unroll
        for (int r = 0; r < row_tile; ++r) {
          float sum = 0.f;
          for (int key = threadIdx.x; key < limit; key += row_threads) {
            const float weight = __expf(scores[r * row_keys + key] - maxima[r]);
            scores[r * row_keys + key] = weight;
            sum += weight;
          }
#pragma unroll
          for (int offset = 16; offset; offset /= 2)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
          if (threadIdx.x % 32 == 0) reduction[r * (row_threads / 32) + threadIdx.x / 32] = sum;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
#pragma unroll
          for (int r = 0; r < row_tile; ++r) {
            float sum = 0.f;
#pragma unroll
            for (int w = 0; w < row_threads / 32; ++w) sum += reduction[r * (row_threads / 32) + w];
            maxima[r] = sum ? 1.f / sum : 0.f;
          }
        }
        __syncthreads();
        float accumulator[row_tile][fragments] = {};
        for (int key = group; key < limit; key += row_groups) {
          float weights[row_tile];
#pragma unroll
          for (int r = 0; r < row_tile; ++r) weights[r] = scores[r * row_keys + key] * maxima[r];
#pragma unroll
          for (int i = 0; i < fragments; ++i) {
            const int d = lane + i * row_lanes;
            if (d < depth) {
              const float value = float(v[kv_offset + int64_t(key) * depth + d]);
#pragma unroll
              for (int r = 0; r < row_tile; ++r) accumulator[r][i] += weights[r] * value;
            }
          }
        }
#pragma unroll
        for (int r = 0; r < row_tile; ++r)
#pragma unroll
          for (int i = 0; i < fragments; ++i)
            partials[(r * row_groups + group) * row_columns + lane + i * row_lanes] = accumulator[r][i];
        __syncthreads();
        if (threadIdx.x < depth) {
          const int d = threadIdx.x;
#pragma unroll
          for (int r = 0; r < row_tile; ++r) {
            if (first_query + r < queries) {
              float value = 0.f;
#pragma unroll
              for (int g = 0; g < row_groups; ++g) value += partials[(r * row_groups + g) * row_columns + d];
              output[(first_row + r) * depth + d] = T(value);
            }
          }
        }
#endif
      }

      // Copy the 16-bit representation unchanged, padding odd depths for the
      // FlashAttention kernel's vectorized loads. No dtype conversion is needed.
      __global__ void pad_qkv(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                              uint16_t* pq, uint16_t* pk, uint16_t* pv,
                              int64_t qrows, int64_t kvrows, int depth, int padded) {
        const int64_t total = (qrows + 2 * kvrows) * padded;
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < total; i += int64_t(gridDim.x) * blockDim.x) {
          int64_t index = i;
          const uint16_t* input = q;
          uint16_t* output = pq;
          if (index >= qrows * padded) {
            index -= qrows * padded;
            input = k; output = pk;
            if (index >= kvrows * padded) {
              index -= kvrows * padded;
              input = v; output = pv;
            }
          }
          const int col = index % padded;
          output[index] = col < depth ? input[(index / padded) * depth + col] : uint16_t(0);
        }
      }

      __global__ void unpad_output(const uint16_t* input, uint16_t* output,
                                   int64_t size, int depth, int padded) {
        for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
             i < size; i += int64_t(gridDim.x) * blockDim.x)
          output[i] = input[(i / depth) * padded + i % depth];
      }

      bool overlaps(const void* a, uint64_t a_bytes, const StorageView& b) {
        if (!a || !b.buffer() || !a_bytes || b.empty()) return false;
        const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b.buffer());
        const uint64_t b_bytes = uint64_t(b.size()) * b.item_size();
        return x <= y ? y - x < a_bytes : x - y < b_bytes;
      }

      bool aligned(const StorageView& x) {
        return reinterpret_cast<uintptr_t>(x.buffer()) % 16 == 0;
      }

      bool element_aligned(const StorageView& x) {
        return reinterpret_cast<uintptr_t>(x.buffer()) % x.item_size() == 0;
      }

      template <typename T, int Depth, bool Masked, bool Row = false>
      bool kernel_available() {
        int device;
        CUDA_CHECK(cudaGetDevice(&device));
        static thread_local int cached_device = -1;
        static thread_local bool supported = false;
        if (device != cached_device) {
          auto kernel = [] {
            if constexpr (Row) return &bidirectional_row_attention_kernel<T, Masked>;
            else return &bidirectional_attention_kernel<T, Depth, Masked>;
          }();
          cudaFuncAttributes attributes{};
          const auto status = cudaFuncGetAttributes(&attributes, kernel);
          if (status == cudaErrorInvalidDeviceFunction || status == cudaErrorNoKernelImageForDevice) {
            cudaGetLastError();
            supported = false;
          } else {
            CUDA_CHECK(status);
            const auto& properties = cuda::get_device_properties(device);
            constexpr size_t shared_bytes = Row ? row_shared_bytes : Traits<T, Depth, Masked>::kSmemSize;
            // Older PTX may JIT on a newer GPU despite having compiled out the
            // SM80 kernel body. The PTX target, not just the GPU, must be SM80+.
            supported = attributes.ptxVersion >= 80 && attributes.binaryVersion >= 80
              && properties.major >= 8 && shared_bytes <= properties.sharedMemPerBlockOptin;
            if (supported && shared_bytes >= 48 * 1024)
              CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
          }
          cached_device = device;
        }
        return supported;
      }

      template <typename T, bool Masked>
      bool run_row_attention(const StorageView& q, const StorageView& k, const StorageView& v,
                              const StorageView* lengths, float scale, StorageView& output) {
        if (!kernel_available<T, 96, Masked, true>()) return false;
        output.resize_as(q);
        const dim3 grid((q.dim(2) + row_tile - 1) / row_tile, q.dim(0) * q.dim(1));
        bidirectional_row_attention_kernel<T, Masked><<<grid, row_threads, row_shared_bytes, cuda::get_cuda_stream()>>>(
          static_cast<const T*>(q.buffer()), static_cast<const T*>(k.buffer()), static_cast<const T*>(v.buffer()),
          Masked ? lengths->data<int32_t>() : nullptr, static_cast<T*>(output.buffer()),
          q.dim(2), k.dim(2), scale);
        CUDA_CHECK(cudaGetLastError());
        return true;
      }

      template <typename T, int Depth, bool Masked>
      bool run_attention(const StorageView& queries, const StorageView& keys, const StorageView& values,
                          const StorageView* lengths, float scale, StorageView& output) {
        if (!kernel_available<T, Depth, Masked>()) return false;
        const auto stream = cuda::get_cuda_stream();
        const int depth = queries.dim(3), padded = (depth + 7) / 8 * 8;
        const bool pack = depth != padded || !aligned(queries) || !aligned(keys) || !aligned(values);
        const int64_t qrows = queries.size() / depth, kvrows = keys.size() / depth;
        StorageView pq(queries.dtype(), Device::CUDA), pk(queries.dtype(), Device::CUDA),
          pv(queries.dtype(), Device::CUDA), temporary(queries.dtype(), Device::CUDA);
        const StorageView *q = &queries, *k = &keys, *v = &values;
        if (pack) {
          auto qshape = queries.shape(), kvshape = keys.shape();
          qshape[3] = kvshape[3] = padded;
          pq.resize(qshape); pk.resize(kvshape); pv.resize(kvshape);
          const int blocks = std::min<int64_t>(65535, ((qrows + 2 * kvrows) * padded + 255) / 256);
          pad_qkv<<<blocks, 256, 0, stream>>>(
            static_cast<const uint16_t*>(queries.buffer()), static_cast<const uint16_t*>(keys.buffer()),
            static_cast<const uint16_t*>(values.buffer()), static_cast<uint16_t*>(pq.buffer()),
            static_cast<uint16_t*>(pk.buffer()), static_cast<uint16_t*>(pv.buffer()),
            qrows, kvrows, depth, padded);
          CUDA_CHECK(cudaGetLastError());
          q = &pq; k = &pk; v = &pv;
        }
        const bool alias_q = output.buffer() == queries.buffer();
        output.resize_as(queries);
        StorageView* result = &output;
        if (pack || alias_q || !aligned(output)) {
          temporary.resize(q->shape());
          result = &temporary;
        }
        StorageView logsumexp({queries.dim(0), queries.dim(1), queries.dim(2)}, DataType::FLOAT32, Device::CUDA);
        Flash_fwd_params params{};
        params.q_ptr = const_cast<void*>(q->buffer());
        params.k_ptr = const_cast<void*>(k->buffer());
        params.v_ptr = const_cast<void*>(v->buffer());
        params.o_ptr = result->buffer();
        params.q_batch_stride = q->stride(0);
        params.q_head_stride = q->stride(1);
        params.q_row_stride = q->stride(2);
        params.k_batch_stride = k->stride(0);
        params.k_head_stride = k->stride(1);
        params.k_row_stride = k->stride(2);
        params.v_batch_stride = v->stride(0);
        params.v_head_stride = v->stride(1);
        params.v_row_stride = v->stride(2);
        params.o_batch_stride = result->stride(0);
        params.o_head_stride = result->stride(1);
        params.o_row_stride = result->stride(2);
        params.b = q->dim(0);
        params.h = params.h_k = q->dim(1);
        params.h_h_k_ratio = 1;
        params.seqlen_q = q->dim(2);
        params.seqlen_k = k->dim(2);
        params.seqlen_q_rounded = (params.seqlen_q + 63) / 64 * 64;
        params.seqlen_k_rounded = (params.seqlen_k + 63) / 64 * 64;
        params.d = q->dim(3);
        params.d_rounded = Depth;
        params.scale_softmax = scale;
        params.scale_softmax_log2 = scale * 1.4426950408889634f;
        params.softmax_lse_ptr = logsumexp.buffer();
        params.p_dropout = params.rp_dropout = 1.f;
        params.p_dropout_in_uint8_t = 255;
        params.scale_softmax_rp_dropout = scale;
        params.window_size_left = params.window_size_right = -1;
        params.is_bf16 = queries.dtype() == DataType::BFLOAT16;
        const dim3 grid((params.seqlen_q + 63) / 64, params.b, params.h);
        bidirectional_attention_kernel<T, Depth, Masked><<<grid, 128, Traits<T, Depth, Masked>::kSmemSize, stream>>>(
          params, Masked ? lengths->data<int32_t>() : nullptr);
        CUDA_CHECK(cudaGetLastError());
        if (pack) {
          const int blocks = std::min<int64_t>(65535, (queries.size() + 255) / 256);
          unpad_output<<<blocks, 256, 0, stream>>>(static_cast<const uint16_t*>(result->buffer()),
            static_cast<uint16_t*>(output.buffer()), queries.size(), depth, padded);
          CUDA_CHECK(cudaGetLastError());
        } else if (result != &output) {
          output.copy_from(*result);
        }
        return true;
      }

      template <typename T>
      bool dispatch(const StorageView& q, const StorageView& k, const StorageView& v,
                     const StorageView* lengths, float scale, StorageView& output) {
        if (q.dim(3) == row_depth && q.dim(2) <= 64 && k.dim(2) <= row_keys)
          return lengths ? run_row_attention<T, true>(q, k, v, lengths, scale, output)
                         : run_row_attention<T, false>(q, k, v, lengths, scale, output);
        if (q.dim(3) <= 64)
          return lengths ? run_attention<T, 64, true>(q, k, v, lengths, scale, output)
                         : run_attention<T, 64, false>(q, k, v, lengths, scale, output);
        if (q.dim(3) <= 96)
          return lengths ? run_attention<T, 96, true>(q, k, v, lengths, scale, output)
                         : run_attention<T, 96, false>(q, k, v, lengths, scale, output);
        return lengths ? run_attention<T, 128, true>(q, k, v, lengths, scale, output)
                       : run_attention<T, 128, false>(q, k, v, lengths, scale, output);
      }
    }

    template<>
    bool FusedAttention::compute<Device::CUDA>(const StorageView& queries, const StorageView& keys,
                                               const StorageView& values, const StorageView* lengths,
                                               float scale, bool interleaved, StorageView& output) const {
      if (!_allow_tiled || interleaved || queries.rank() != 4 || keys.rank() != 4
          || values.shape() != keys.shape() || queries.dim(0) != keys.dim(0)
          || queries.dim(1) != keys.dim(1) || queries.dim(3) != keys.dim(3)
          || queries.dim(0) <= 0 || queries.dim(1) <= 0 || queries.dim(2) <= 0 || keys.dim(2) <= 0
          || queries.dim(0) > 65535 / queries.dim(1)
          || queries.dim(2) > std::numeric_limits<int>::max() - 128
          || keys.dim(2) > std::numeric_limits<int>::max() - 128
          || queries.dim(3) <= 0 || queries.dim(3) > 128
          || !queries.buffer() || !keys.buffer() || !values.buffer()
          || (!output.buffer() && !output.empty())
          || (queries.dtype() != DataType::FLOAT16 && queries.dtype() != DataType::BFLOAT16)
          || keys.dtype() != queries.dtype() || values.dtype() != queries.dtype()
          || !element_aligned(queries) || !element_aligned(keys) || !element_aligned(values)
          || !element_aligned(output)
          || output.dtype() != queries.dtype() || keys.device() != Device::CUDA
          || values.device() != Device::CUDA || output.device() != Device::CUDA
          || keys.device_index() != queries.device_index() || values.device_index() != queries.device_index()
          || output.device_index() != queries.device_index()
          || get_device_index(Device::CUDA) != queries.device_index()
          || !std::isfinite(scale) || scale <= 0 || !std::isfinite(scale * 1.4426950408889634f))
        return false;
      if (lengths && (lengths->dtype() != DataType::INT32 || lengths->device() != Device::CUDA
          || !lengths->buffer()
          || !element_aligned(*lengths)
          || lengths->device_index() != queries.device_index()
          || lengths->shape() != Shape{queries.dim(0), queries.dim(1), queries.dim(2)}))
        return false;
      // The bundled forward kernel still forms some intermediate score/LSE
      // offsets with int arithmetic, even though no score matrix is allocated.
      const int64_t rounded_queries = (queries.dim(2) + 63) / 64 * 64;
      const int64_t rounded_keys = (keys.dim(2) + 63) / 64 * 64;
      if (queries.dim(0) * queries.dim(1) * rounded_queries
          > std::numeric_limits<int>::max() / rounded_keys)
        return false;
      const uint64_t bytes = uint64_t(queries.size()) * queries.item_size();
      if (&output == &keys || &output == &values || overlaps(output.buffer(), bytes, keys)
          || overlaps(output.buffer(), bytes, values) || (lengths && overlaps(output.buffer(), bytes, *lengths)))
        return false;
      if (overlaps(output.buffer(), bytes, queries)
          && (output.buffer() != queries.buffer() || output.size() != queries.size()))
        return false;
      return queries.dtype() == DataType::BFLOAT16
        ? dispatch<cutlass::bfloat16_t>(queries, keys, values, lengths, scale, output)
        : dispatch<cutlass::half_t>(queries, keys, values, lengths, scale, output);
    }
  }
}
