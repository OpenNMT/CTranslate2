#include "ctranslate2/ops/moe_experts.h"

#ifndef CT2_USE_HIP

#include <mma.h>
#include <type_traits>

#include "ctranslate2/ops/gemm.h"
#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {
    namespace {

      constexpr int threads = 256;
      constexpr int tile = 16;
      constexpr int warps = threads / 32;
      constexpr dim_t decode_rows = 8;
      constexpr dim_t workspace_bytes = 64 * 1024 * 1024;

      template <typename T>
      constexpr int prefill_columns = std::is_same_v<T, float> ? tile : 4 * tile;

      template <typename F>
      void dispatch_float(DataType dtype, const F& compute) {
        switch (dtype) {
        case DataType::FLOAT32:
          return compute(float{});
        case DataType::FLOAT16:
          return compute(float16_t{});
        case DataType::BFLOAT16:
          return compute(bfloat16_t{});
        default:
          throw std::invalid_argument("CUDA MoE requires floating-point activations");
        }
      }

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
        for (int offset = 16; offset; offset /= 2)
          value += __shfl_down_sync(0xffffffffu, value, offset);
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

      // Each warp computes one output feature for one routed token.
      template <typename T, bool Gated>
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
        for (dim_t inner = lane; inner < k; inner += 32) {
          const float x = float(input[row * k + inner]);
          g = fmaf(x, float(gate[column * k + inner]), g);
          if (Gated)
            u = fmaf(x, float(up[column * k + inner]), u);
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

      // The prefix arrays index both contiguous assignment groups and the
      // 16-row tiles used to multiply those groups by their expert matrices.
      __global__ void plan_tiles(int32_t* cursors, int32_t* offsets,
                                  int32_t* tiles, dim_t experts) {
        offsets[0] = 0;
        tiles[0] = 0;
        for (dim_t e = 0; e < experts; ++e) {
          const dim_t count = cursors[e];
          offsets[e + 1] = offsets[e] + count;
          tiles[e + 1] = tiles[e] + (count + tile - 1) / tile;
          cursors[e] = offsets[e];
        }
      }

      __global__ void group_routes(const int32_t* ids, int32_t* cursors, int32_t* permutation,
                                    int32_t* inverse, dim_t assignments, dim_t experts) {
        const dim_t i = dim_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= assignments || ids[i] < 0 || ids[i] >= experts)
          return;
        const int32_t slot = atomicAdd(cursors + ids[i], 1);
        permutation[slot] = int32_t(i);
        inverse[i] = slot;
      }

      template <typename T, bool Gated>
      __device__ void tensor_core_tile(const T* input, const T* gate, const T* up,
                                       const int32_t* permutation, T* output, dim_t row_start,
                                       dim_t row_end, dim_t column_start, dim_t topk,
                                       dim_t n, dim_t k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        using namespace nvcuda;
        constexpr int columns = prefill_columns<T>;
        // Column-major weight tiles align contiguous K values for each expert feature.
        __shared__ __align__(32) T x_tile[tile * tile];
        __shared__ __align__(32) T gate_tile[columns * tile];
        __shared__ __align__(32) T up_tile[Gated ? columns * tile : 1];
        __shared__ __align__(32) float gate_result[tile * columns];
        __shared__ __align__(32) float up_result[Gated ? tile * columns : 1];

        const int tid = threadIdx.y * tile + threadIdx.x;
        const int warp = tid / 32;
        const dim_t row = row_start + threadIdx.y;
        const dim_t source = Gated && row < row_end ? permutation[row] / topk : row;
        wmma::fragment<wmma::accumulator, tile, tile, tile, float> g, u;
        wmma::fill_fragment(g, 0.f);
        if (Gated)
          wmma::fill_fragment(u, 0.f);
        for (dim_t start = 0; start < k; start += tile) {
          const dim_t inner = start + threadIdx.x;
          x_tile[tid] = row < row_end && inner < k ? input[source * k + inner] : T(0.f);
#pragma unroll
          for (int i = tid; i < columns * tile; i += threads) {
            const dim_t col = column_start + i / tile;
            const bool valid = col < n && inner < k;
            gate_tile[i] = valid ? gate[col * k + inner] : T(0.f);
            if (Gated)
              up_tile[i] = valid ? up[col * k + inner] : T(0.f);
          }
          __syncthreads();
          if (warp < columns / tile) {
            wmma::fragment<wmma::matrix_a, tile, tile, tile, T, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, tile, tile, tile, T, wmma::col_major> b;
            wmma::load_matrix_sync(a, x_tile, tile);
            wmma::load_matrix_sync(b, gate_tile + warp * tile * tile, tile);
            wmma::mma_sync(g, a, b, g);
            if (Gated) {
              wmma::load_matrix_sync(b, up_tile + warp * tile * tile, tile);
              wmma::mma_sync(u, a, b, u);
            }
          }
          __syncthreads();
        }
        if (warp < columns / tile) {
          wmma::store_matrix_sync(gate_result + warp * tile, g, columns, wmma::mem_row_major);
          if (Gated)
            wmma::store_matrix_sync(up_result + warp * tile, u, columns, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < tile * columns; i += threads) {
          const dim_t r = row_start + i / columns;
          const dim_t c = column_start + i % columns;
          if (r < row_end && c < n)
            output[r * n + c] = Gated ? swiglu<T>(gate_result[i], up_result[i]) : T(gate_result[i]);
        }
#endif
      }

      template <typename T, bool Gated>
      __global__ void project_prefill(const T* input, const void* const* experts,
                                       const int32_t* permutation, const int32_t* offsets,
                                       const int32_t* tiles, T* output, dim_t count,
                                       dim_t topk, dim_t n, dim_t k) {
        constexpr int columns = prefill_columns<T>;
        const dim_t column_tiles = (n + columns - 1) / columns;
        const dim_t row_tile = blockIdx.x / column_tiles;
        if (row_tile >= tiles[count])
          return;

        // Upper bound finds the expert even when consecutive experts are empty.
        dim_t first = 0, last = count;
        while (first + 1 < last) {
          const dim_t middle = first + (last - first) / 2;
          if (row_tile < tiles[middle])
            last = middle;
          else
            first = middle;
        }

        const dim_t row_start = offsets[first] + (row_tile - tiles[first]) * tile;
        const dim_t column_start = blockIdx.x % column_tiles * columns;
        const dim_t row_end = offsets[first + 1];
        const T* gate = static_cast<const T*>(experts[3 * first + (Gated ? 0 : 2)]);
        const T* up = Gated ? static_cast<const T*>(experts[3 * first + 1]) : nullptr;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#  if __CUDA_ARCH__ >= 800
        constexpr bool tensor_cores = !std::is_same_v<T, float>;
#  else
        constexpr bool tensor_cores = std::is_same_v<T, __half>;
#  endif
        if constexpr (tensor_cores) {
          tensor_core_tile<T, Gated>(input, gate, up, permutation, output,
                                     row_start, row_end, column_start, topk, n, k);
          return;
        }
#endif

        const dim_t row = row_start + threadIdx.y;
        const bool valid_row = row < row_end;
        const dim_t source_row = Gated && valid_row ? permutation[row] / topk : row;
        __shared__ float x_tile[tile][tile + 1];
        __shared__ float gate_tile[tile][tile + 1];
        __shared__ float up_tile[Gated ? tile : 1][tile + 1];
        for (int subtile = 0; subtile < columns; subtile += tile) {
          float g = 0.f, u = 0.f;
          for (dim_t start = 0; start < k; start += tile) {
            const dim_t inner = start + threadIdx.x;
            const dim_t weight_column = column_start + subtile + threadIdx.y;
            const bool valid_weight = inner < k && weight_column < n;
            x_tile[threadIdx.y][threadIdx.x] =
              valid_row && inner < k ? float(input[source_row * k + inner]) : 0.f;
            gate_tile[threadIdx.x][threadIdx.y] =
              valid_weight ? float(gate[weight_column * k + inner]) : 0.f;
            if (Gated)
              up_tile[threadIdx.x][threadIdx.y] =
                valid_weight ? float(up[weight_column * k + inner]) : 0.f;
            __syncthreads();
#pragma unroll
            for (int i = 0; i < tile; ++i) {
              const float x = x_tile[threadIdx.y][i];
              g = fmaf(x, gate_tile[i][threadIdx.x], g);
              if (Gated)
                u = fmaf(x, up_tile[i][threadIdx.x], u);
            }
            __syncthreads();
          }
          const dim_t column = column_start + subtile + threadIdx.x;
          if (valid_row && column < n)
            output[row * n + column] = Gated ? swiglu<T>(g, u) : T(g);
        }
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
      void forward_chunk(const StorageView& input, const StorageView& ids, const StorageView& weights,
                         const StorageView& descriptors, dim_t count, StorageView& activated,
                         StorageView& projected, StorageView& plan, StorageView& output) {
        const dim_t rows = input.dim(0), hidden = input.dim(1), topk = ids.dim(1);
        const dim_t width = activated.dim(1);
        const dim_t assignments = ids.size();
        const auto stream = cuda::get_cuda_stream();
        const auto* experts = static_cast<const void* const*>(descriptors.buffer());
        const auto* routes = ids.data<int32_t>();
        const auto* x = cuda::device_cast(input.data<T>());
        const auto out_blocks = blocks_for(output.size());
        using DeviceT = cuda::device_type<T>;
        auto* mid = cuda::device_cast(activated.data<T>());
        auto* result = cuda::device_cast(projected.data<T>());
        int32_t* inverse = nullptr;

        if (rows <= decode_rows) {
          const dim_t gate_blocks = blocks_for(assignments * ((width + warps - 1) / warps), 1);
          const dim_t down_blocks = blocks_for(assignments * ((hidden + warps - 1) / warps), 1);
          project_decode<DeviceT, true><<<gate_blocks, threads, 0, stream>>>(
            x, experts, routes, mid, count, assignments, topk, width, hidden);
          CUDA_CHECK(cudaGetLastError());
          project_decode<DeviceT, false><<<down_blocks, threads, 0, stream>>>(
            mid, experts, routes, result, count, assignments, topk, hidden, width);
          CUDA_CHECK(cudaGetLastError());
        } else {
          // Each nonempty expert may contribute one partial tile. The launch
          // upper bound avoids a device-to-host read of the actual tile count.
          const dim_t row_tiles = assignments / tile + std::min(assignments, count);
          constexpr int columns = prefill_columns<DeviceT>;
          const dim_t gate_blocks = blocks_for(row_tiles * ((width + columns - 1) / columns), 1);
          const dim_t down_blocks = blocks_for(row_tiles * ((hidden + columns - 1) / columns), 1);
          auto* cursors = plan.data<int32_t>();
          auto* offsets = cursors + count;
          auto* tiles = offsets + count + 1;
          auto* permutation = tiles + count + 1;
          inverse = permutation + assignments;

          const auto route_blocks = blocks_for(assignments);
          CUDA_CHECK(cudaMemsetAsync(cursors, 0, count * sizeof(int32_t), stream));
          count_routes<<<route_blocks, threads, 0, stream>>>(
            routes, cursors, assignments, count);
          CUDA_CHECK(cudaGetLastError());
          plan_tiles<<<1, 1, 0, stream>>>(cursors, offsets, tiles, count);
          CUDA_CHECK(cudaGetLastError());
          group_routes<<<route_blocks, threads, 0, stream>>>(
            routes, cursors, permutation, inverse, assignments, count);
          CUDA_CHECK(cudaGetLastError());
          project_prefill<DeviceT, true><<<gate_blocks, dim3(tile, tile), 0, stream>>>(
            x, experts, permutation, offsets, tiles, mid, count, topk, width, hidden);
          CUDA_CHECK(cudaGetLastError());
          project_prefill<DeviceT, false><<<down_blocks, dim3(tile, tile), 0, stream>>>(
            mid, experts, permutation, offsets, tiles, result, count, topk, hidden, width);
          CUDA_CHECK(cudaGetLastError());
        }
        combine<<<out_blocks, threads, 0, stream>>>(
          result, routes, weights.data<float>(), inverse,
          cuda::device_cast(output.data<T>()), output.size(), hidden, topk, count);
        CUDA_CHECK(cudaGetLastError());
      }

      StorageView view_rows(const StorageView& storage, dim_t begin, dim_t count) {
        const dim_t columns = storage.dim(1);
        StorageView view(storage.dtype(), storage.device());
        auto* data = static_cast<const char*>(storage.buffer());
        view.view(static_cast<void*>(const_cast<char*>(data + begin * columns * storage.item_size())),
                  {count, columns});
        return view;
      }

      template <typename T>
      void forward(const StorageView& input, const StorageView& ids, const StorageView& weights,
                   const StorageView& descriptors, dim_t count, dim_t width, StorageView& output) {
        // Large prompts only need two projection buffers and two routing maps
        // for one chunk at a time. Keep the working set bounded on the stream.
        const dim_t bytes_per_row = ids.dim(1)
          * ((input.dim(1) + width) * dim_t(sizeof(T)) + 2 * dim_t(sizeof(int32_t)));
        const dim_t chunk = std::min(input.dim(0), std::max<dim_t>(1, workspace_bytes / bytes_per_row));
        const dim_t assignments = chunk * ids.dim(1);
        if (assignments > cuda::max_blocks || count >= cuda::max_blocks)
          throw std::invalid_argument("Unsupported CUDA MoE workspace dimensions");
        StorageView activated({assignments, width}, input.dtype(), Device::CUDA);
        StorageView projected({assignments, input.dim(1)}, input.dtype(), Device::CUDA);
        StorageView plan(DataType::INT32, Device::CUDA);
        if (chunk > decode_rows)
          plan.resize({3 * count + 2 + 2 * assignments});
        if (input.dim(0) == chunk) {
          forward_chunk<T>(input, ids, weights, descriptors, count, activated, projected, plan, output);
          return;
        }
        for (dim_t begin = 0; begin < input.dim(0); begin += chunk) {
          const dim_t rows = std::min(chunk, input.dim(0) - begin);
          auto output_rows = view_rows(output, begin, rows);
          forward_chunk<T>(view_rows(input, begin, rows), view_rows(ids, begin, rows),
                           view_rows(weights, begin, rows), descriptors, count,
                           activated, projected, plan, output_rows);
        }
      }

      template <typename T>
      void route_decode(const StorageView& input, const StorageView& router, StorageView& logits) {
        project_router<<<blocks_for(logits.size(), warps), threads, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(input.data<T>()), router.data<float>(), logits.data<float>(),
          input.dim(0), router.dim(0), input.dim(1));
        CUDA_CHECK(cudaGetLastError());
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

      template <typename T>
      void add_shared(const StorageView& shared, const StorageView& gate, StorageView& output) {
        add_shared<<<blocks_for(shared.size()), threads, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(shared.data<T>()), cuda::device_cast(gate.data<T>()),
          cuda::device_cast(output.data<T>()), shared.size(), shared.dim(-1));
        CUDA_CHECK(cudaGetLastError());
      }

    }

    template <>
    void MoeExperts::compute<Device::CUDA>(const StorageView& input, const StorageView& ids,
                                           const StorageView& weights, StorageView& output) const {
      const dim_t width = _weights.front()[0]->dim(0);
      dispatch_float(input.dtype(), [&](auto type) {
        forward<decltype(type)>(input, ids, weights, _cuda_expert_ptrs, _experts.size(), width, output);
      });
    }

    template <>
    void MoeExperts::compute_shared<Device::CUDA>(const StorageView& input, StorageView& output) const {
      _experts.front()(input, output);
    }

    template <>
    void MoeRouter::compute<Device::CUDA>(const StorageView& input, const StorageView& router,
                                          StorageView& logits) const {
      if (input.dim(0) <= decode_rows) {
        dispatch_float(input.dtype(), [&](auto type) {
          route_decode<decltype(type)>(input, router, logits);
        });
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
      dispatch_float(shared.dtype(), [&](auto type) {
        add_shared<decltype(type)>(shared, gate, output);
      });
    }
  }
}
#endif
