#include "ctranslate2/ops/moe_experts.h"

#include "ctranslate2/ops/gather.h"
#include "ctranslate2/ops/gemm.h"
#include "cuda/helpers.h"
#include "dispatch.h"
#include "env.h"

#include <type_traits>

namespace ctranslate2 {
  namespace ops {
    namespace {

      constexpr int threads = 256;
      constexpr int warps = threads / 32;
      constexpr dim_t decode_rows = 8;
      constexpr dim_t workspace_bytes = 64 * 1024 * 1024;

      dim_t blocks_for(dim_t count, dim_t items_per_block = threads) {
        const dim_t blocks = (count - 1) / items_per_block + 1;
        if (blocks > cuda::max_blocks)
          throw std::invalid_argument("Unsupported CUDA MoE workspace dimensions");
        return blocks;
      }

      template <typename T>
      __device__ T swiglu(float gate, float up) {
        gate = float(T(gate));
        return T(float(T(gate / (1.f + expf(-gate)))) * float(T(up)));
      }

      __device__ float warp_sum(float value) {
        for (int offset = 16; offset; offset /= 2) {
#ifdef CT2_USE_HIP
          value += __shfl_down(value, offset, 32);
#else
          value += __shfl_down_sync(0xffffffffu, value, offset);
#endif
        }
        return value;
      }

      template <typename T>
      __global__ void project_router(const T* input, const float* weight, float* output,
                                     dim_t rows, dim_t experts, dim_t hidden) {
        const dim_t i = dim_t(blockIdx.x) * warps + threadIdx.x / 32;
        if (i >= rows * experts)
          return;
        const T* x = input + (i / experts) * hidden;
        const float* w = weight + (i % experts) * hidden;
        const int lane = threadIdx.x % 32;
        float sum = 0.f;
        for (dim_t j = lane; j < hidden; j += 32)
          sum = fmaf(float(x[j]), w[j], sum);
        sum = warp_sum(sum);
        if (lane == 0)
          output[i] = sum;
      }

#ifdef CT2_USE_HIP
      using Half8 = _Float16 __attribute__((ext_vector_type(8)));

      // StorageView can wrap unaligned external memory.
      __device__ Half8 load_half8(const __half* ptr) {
        Half8 values;
        __builtin_memcpy(&values, ptr, sizeof(values));
        return values;
      }
#endif

      // Each warp computes one output feature for one routed token.
      template <typename T, bool Gated, bool Vectorized = false>
      __global__ void project_decode(const T* input, const void* const* experts,
                                     const int32_t* ids, T* output, dim_t count,
                                     dim_t assignments, dim_t topk, dim_t n, dim_t k) {
        const dim_t tiles = (n + warps - 1) / warps;
        const dim_t assignment = blockIdx.x / tiles;
        const dim_t column = blockIdx.x % tiles * warps + threadIdx.x / 32;
        if (assignment >= assignments || column >= n)
          return;
        const int expert = ids[assignment];
        if (expert < 0 || expert >= count)
          return;
        const T* gate = static_cast<const T*>(experts[3 * dim_t(expert) + (Gated ? 0 : 2)]);
        const T* up = Gated ? static_cast<const T*>(experts[3 * dim_t(expert) + 1]) : nullptr;
        const dim_t row = Gated ? assignment / topk : assignment;
        const int lane = threadIdx.x % 32;
        float g = 0.f, u = 0.f;
#ifdef CT2_USE_HIP
        if constexpr (Vectorized) {
          // Read 128 bits per lane and keep the accumulation in FP32.
          for (dim_t j = lane * 8; j < k; j += 32 * 8) {
            const Half8 x = load_half8(input + row * k + j);
            const Half8 w = load_half8(gate + column * k + j);
            Half8 v{};
            if constexpr (Gated)
              v = load_half8(up + column * k + j);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              g = fmaf(float(x[i]), float(w[i]), g);
              if constexpr (Gated)
                u = fmaf(float(x[i]), float(v[i]), u);
            }
          }
        } else
#endif
        {
          for (dim_t inner = lane; inner < k; inner += 32) {
            const float x = float(input[row * k + inner]);
            g = fmaf(x, float(gate[column * k + inner]), g);
            if (Gated)
              u = fmaf(x, float(up[column * k + inner]), u);
          }
        }
        g = warp_sum(g);
        if (Gated)
          u = warp_sum(u);
        if (lane == 0)
          output[assignment * n + column] = Gated ? swiglu<T>(g, u) : T(g);
      }

      __global__ void count_routes(const int32_t* ids, int32_t* counts,
                                   dim_t assignments, dim_t experts) {
        const dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < assignments && ids[i] >= 0 && ids[i] < experts)
          atomicAdd(counts + ids[i], 1);
      }

      __global__ void start_offsets(int32_t* cursors, dim_t experts) {
        int32_t offset = 0;
        for (dim_t e = 0; e < experts; ++e) {
          const int32_t count = cursors[e];
          cursors[e] = offset;
          offset += count;
        }
      }

      __global__ void group_routes(const int32_t* ids, int32_t* cursors, int32_t* tokens,
                                   int32_t* inverse, dim_t assignments, dim_t experts, dim_t topk) {
        const dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= assignments || ids[i] < 0 || ids[i] >= experts)
          return;
        const int32_t slot = atomicAdd(cursors + ids[i], 1);
        tokens[slot] = int32_t(i / topk);
        inverse[i] = slot;
      }

      template <typename T>
      __global__ void combine(const T* projected, const int32_t* ids, const float* weights,
                               const int32_t* inverse, T* output, dim_t size, dim_t hidden,
                               dim_t topk, dim_t experts) {
        const dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= size)
          return;
        const dim_t start = i / hidden * topk;
        const dim_t column = i % hidden;
        float result = 0.f;
        for (dim_t j = 0; j < topk; ++j) {
          const dim_t assignment = start + j;
          const int expert = ids[assignment];
          if (expert >= 0 && expert < experts) {
            const dim_t slot = inverse ? inverse[assignment] : assignment;
            result += weights[assignment] * float(projected[slot * hidden + column]);
          }
        }
        output[i] = T(result);
      }

      template <typename T>
      void prefill(const StorageView& input, const int32_t* routes, dim_t topk,
                   const std::vector<MoeExperts::Expert>& experts, StorageView& inverse,
                   StorageView& projected) {
        const dim_t count = experts.size(), hidden = input.dim(1);
        const dim_t assignments = input.dim(0) * topk;
        const auto blocks = blocks_for(assignments);
        const auto stream = cuda::get_cuda_stream();
        StorageView cursors({count}, int32_t(0), Device::CUDA);
        StorageView tokens({assignments}, DataType::INT32, Device::CUDA);
        inverse.resize({assignments});
        count_routes<<<blocks, threads, 0, stream>>>(routes, cursors.data<int32_t>(), assignments, count);
        CUDA_CHECK(cudaGetLastError());
        start_offsets<<<1, 1, 0, stream>>>(cursors.data<int32_t>(), count);
        CUDA_CHECK(cudaGetLastError());
        group_routes<<<blocks, threads, 0, stream>>>(
          routes, cursors.data<int32_t>(), tokens.data<int32_t>(), inverse.data<int32_t>(),
          assignments, count, topk);
        CUDA_CHECK(cudaGetLastError());

        // Grouping advances each cursor to its exclusive end. Only these offsets
        // are needed on the host to size the per-expert GEMMs.
        const auto ends = cursors.to(Device::CPU);
        synchronize_stream(Device::CUDA);
        tokens.resize({ends.data<int32_t>()[count - 1]});
        StorageView packed(input.dtype(), Device::CUDA);
        Gather()(input, tokens, packed);
        const cuda::UseTrueFp16GemmInScope accumulate_fp32(false);
        dim_t start = 0;
        for (dim_t e = 0; e < count; ++e) {
          const dim_t end = ends.data<int32_t>()[e];
          if (start == end)
            continue;
          const Shape shape{end - start, hidden};
          StorageView x(shape, packed.data<T>() + start * hidden, Device::CUDA);
          StorageView y(shape, projected.data<T>() + start * hidden, Device::CUDA);
          experts[e](x, y);
          start = end;
        }
      }

      template <typename T>
      void forward(const StorageView& input, const StorageView& ids, const StorageView& weights,
                   const StorageView& descriptors, const std::vector<MoeExperts::Expert>& experts,
                   StorageView& output) {
        const dim_t hidden = input.dim(1), topk = ids.dim(1), count = experts.size();
        const dim_t width = experts.front().weights[0]->dim(0);
        // Bound packed input, projected output and both intermediate projections
        // even if every assignment goes to one expert.
        const dim_t bytes_per_row = topk * (2 * (hidden + width) * dim_t(sizeof(T))
                                           + 2 * dim_t(sizeof(int32_t)));
        const dim_t chunk = std::min(input.dim(0), std::max<dim_t>(1, workspace_bytes / bytes_per_row));
        if (chunk * topk > cuda::max_blocks || count >= cuda::max_blocks)
          throw std::invalid_argument("Unsupported CUDA MoE workspace dimensions");

        using DeviceT = cuda::device_type<T>;
        const auto stream = cuda::get_cuda_stream();
        StorageView projected({chunk * topk, hidden}, input.dtype(), Device::CUDA);
        auto* result = cuda::device_cast(projected.data<T>());
        for (dim_t begin = 0; begin < input.dim(0); begin += chunk) {
          const dim_t rows = std::min(chunk, input.dim(0) - begin);
          const dim_t assignments = rows * topk;
          const auto* routes = ids.data<int32_t>() + begin * topk;
          const auto* x = input.data<T>() + begin * hidden;
          StorageView inverse(DataType::INT32, Device::CUDA);
          if (rows <= decode_rows) {
            StorageView activated({assignments, width}, input.dtype(), Device::CUDA);
            auto* mid = cuda::device_cast(activated.data<T>());
            const auto* table = static_cast<const void* const*>(descriptors.buffer());
            const auto launch = [&](auto vectorized) {
              constexpr bool use_vector = decltype(vectorized)::value;
              const dim_t gate_blocks = blocks_for(assignments * ((width + warps - 1) / warps), 1);
              const dim_t down_blocks = blocks_for(assignments * ((hidden + warps - 1) / warps), 1);
              project_decode<DeviceT, true, use_vector><<<gate_blocks, threads, 0, stream>>>(
                cuda::device_cast(x), table, routes, mid, count, assignments, topk, width, hidden);
              CUDA_CHECK(cudaGetLastError());
              project_decode<DeviceT, false, use_vector><<<down_blocks, threads, 0, stream>>>(
                mid, table, routes, result, count, assignments, topk, hidden, width);
              CUDA_CHECK(cudaGetLastError());
            };
#ifdef CT2_USE_HIP
            if constexpr (std::is_same_v<T, float16_t>) {
              static const bool enabled = read_bool_from_env("CT2_ROCM_MOE_VECTOR_GEMV");
              if (enabled && hidden % 8 == 0 && width % 8 == 0)
                launch(std::true_type{});
              else
                launch(std::false_type{});
            } else
#endif
              launch(std::false_type{});
          } else {
            StorageView slice({rows, hidden}, const_cast<T*>(x), Device::CUDA);
            prefill<T>(slice, routes, topk, experts, inverse, projected);
          }
          combine<<<blocks_for(rows * hidden), threads, 0, stream>>>(
            result, routes, weights.data<float>() + begin * topk, inverse.data<int32_t>(),
            cuda::device_cast(output.data<T>()) + begin * hidden, rows * hidden, hidden, topk, count);
          CUDA_CHECK(cudaGetLastError());
        }
      }

      template <typename T>
      __global__ void add_shared(const T* shared, const T* gate, T* output,
                                  dim_t size, dim_t hidden) {
        const dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < size) {
          const T contribution = T(float(shared[i]) * float(gate[i / hidden]));
          output[i] = T(float(output[i]) + float(contribution));
        }
      }

    }

    template <>
    void MoeExperts::compute<Device::CUDA>(const StorageView& input, const StorageView& ids,
                                           const StorageView& weights, StorageView& output) const {
      DEVICE_AND_FLOAT_DISPATCH("MoeExperts", Device::CUDA, input.dtype(),
        ((void)D, forward<T>(input, ids, weights, _cuda_expert_ptrs, _experts, output)));
    }

    template <>
    void MoeExperts::compute_shared<Device::CUDA>(const StorageView& input, StorageView& output) const {
      _experts.front()(input, output);
    }

    template <>
    void MoeRouter::compute<Device::CUDA>(const StorageView& input, const StorageView& router,
                                          StorageView& logits) const {
      if (!is_float_type(input.dtype()))
        throw std::invalid_argument("CUDA MoE requires floating-point activations");
      if (input.dim(0) <= decode_rows) {
        DEVICE_AND_FLOAT_DISPATCH("MoeRouter", Device::CUDA, input.dtype(),
          ((void)D, project_router<<<blocks_for(logits.size(), warps), threads, 0, cuda::get_cuda_stream()>>>(
            cuda::device_cast(input.data<T>()), router.data<float>(), logits.data<float>(),
            input.dim(0), router.dim(0), input.dim(1))));
        CUDA_CHECK(cudaGetLastError());
        return;
      }
      Gemm gemm(1, 0, false, true);
      if (input.dtype() == DataType::FLOAT32)
        gemm(input, router, logits);
      else
        gemm(input.to_float32(), router, logits);
    }

    template <>
    void MoeAddShared::compute<Device::CUDA>(const StorageView& shared, const StorageView& gate,
                                             StorageView& output) const {
      DEVICE_AND_FLOAT_DISPATCH("MoeAddShared", Device::CUDA, shared.dtype(),
        ((void)D, add_shared<<<blocks_for(shared.size()), threads, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(shared.data<T>()), cuda::device_cast(gate.data<T>()),
          cuda::device_cast(output.data<T>()), shared.size(), shared.dim(-1))));
      CUDA_CHECK(cudaGetLastError());
    }
  }
}
