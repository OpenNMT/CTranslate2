#include "qk_rms_rotary_gpu.h"

#include "cuda/helpers.h"
#include "storage_view_overlap.h"

#include <cmath>
#include <stdexcept>

namespace ctranslate2 {
  namespace ops {
    namespace {

      template <typename T, bool Packed = false>
      __global__ void qk_rms_rotary(T* queries, T* keys,
                                    const T* query_scale, const T* key_scale,
                                    const T* sin, const T* cos,
                                    dim_t query_rows, dim_t key_rows, dim_t time,
                                    float query_epsilon, float key_epsilon,
                                    const T* packed = nullptr, T* values = nullptr,
                                    dim_t query_heads = 0, dim_t key_heads = 0,
                                    const int32_t* padding_indices = nullptr) {
        const dim_t combined_row = dim_t(blockIdx.x) * 4 + threadIdx.x / 32;
        if (combined_row >= query_rows + key_rows)
          return;
        const bool is_key = combined_row >= query_rows;
        const dim_t row = is_key ? combined_row - query_rows : combined_row;
        const T* x = (is_key ? keys : queries) + row * 128;
        dim_t output_row = row;
        const T* v = nullptr;
        if (Packed) {
          const dim_t heads = is_key ? key_heads : query_heads;
          const dim_t batch = row / (heads * time);
          const dim_t head = (row / time) % heads;
          const dim_t position = row % time;
          const dim_t padded_token = batch * time + position;
          const dim_t token_index = padding_indices ? padding_indices[padded_token] : padded_token;
          const T* token = packed + token_index * (query_heads + 2 * key_heads) * 128;
          x = token + (is_key ? query_heads + head : head) * 128;
          if (is_key) {
            output_row = (batch * query_heads + head * (query_heads / key_heads)) * time + position;
            v = token + (query_heads + key_heads + head) * 128;
          }
        }
        const T* scale = is_key ? key_scale : query_scale;
        const float epsilon = is_key ? key_epsilon : query_epsilon;
        const int lane = threadIdx.x % 32;
        float value[4], squares = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          value[i] = float(x[lane + i * 32]);
          squares += value[i] * value[i];
        }
        for (int offset = 16; offset > 0; offset /= 2) {
#ifdef CT2_USE_HIP
          squares += __shfl_down(squares, offset, 32);
#else
          squares += __shfl_down_sync(0xffffffffu, squares, offset);
#endif
        }
#ifdef CT2_USE_HIP
        const float inverse = rsqrtf(__shfl(squares, 0, 32) / 128.f + epsilon);
#else
        const float inverse = rsqrtf(__shfl_sync(0xffffffffu, squares, 0) / 128.f + epsilon);
#endif
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const T normalized = T(value[i] * inverse);
          value[i] = float(T(float(normalized) * float(scale[lane + i * 32])));
        }
        sin += (row % time) * 128;
        cos += (row % time) * 128;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int col = lane + i * 32;
          const T a = T(value[i] * float(cos[col]));
          const T b = T(-value[i + 2] * float(sin[col]));
          const T c = T(value[i + 2] * float(cos[col + 64]));
          const T d = T(value[i] * float(sin[col + 64]));
          T* output = (is_key ? keys : queries) + output_row * 128;
          const int repeats = Packed && is_key ? query_heads / key_heads : 1;
          for (int repeat = 0; repeat < repeats; ++repeat) {
            const dim_t shift = repeat * time * 128;
            output[shift + col] = T(float(a) + float(b));
            output[shift + col + 64] = T(float(c) + float(d));
            if (Packed && is_key) {
              T* value_output = values + output_row * 128 + shift;
              value_output[col] = v[col];
              value_output[col + 64] = v[col + 64];
            }
          }
        }
      }

      template <typename T>
      void launch_packed(const StorageView& packed, dim_t query_heads, dim_t key_heads,
                          const StorageView& query_scale, const StorageView& key_scale,
                          const StorageView& sin, const StorageView& cos,
                          float query_epsilon, float key_epsilon,
                          StorageView& queries, StorageView& keys, StorageView& values,
                          const StorageView* indices, dim_t batch, dim_t time) {
        const dim_t qrows = queries.size() / 128;
        const dim_t krows = batch * time * key_heads;
        qk_rms_rotary<cuda::device_type<T>, true><<<(qrows + krows + 3) / 4, 128, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(queries.data<T>()), cuda::device_cast(keys.data<T>()),
          cuda::device_cast(query_scale.data<T>()), cuda::device_cast(key_scale.data<T>()),
          cuda::device_cast(sin.data<T>()), cuda::device_cast(cos.data<T>()),
          qrows, krows, time, query_epsilon, key_epsilon,
          cuda::device_cast(packed.data<T>()), cuda::device_cast(values.data<T>()), query_heads, key_heads,
          indices ? indices->data<int32_t>() : nullptr);
        CUDA_CHECK(cudaGetLastError());
      }

      template <typename T>
      void launch(StorageView& queries, StorageView& keys,
                   const StorageView& query_scale, const StorageView& key_scale,
                   const StorageView& sin, const StorageView& cos,
                   float query_epsilon, float key_epsilon) {
        const dim_t qrows = queries.size() / 128, krows = keys.size() / 128;
        qk_rms_rotary<<<(qrows + krows + 3) / 4, 128, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(queries.data<T>()), cuda::device_cast(keys.data<T>()),
          cuda::device_cast(query_scale.data<T>()), cuda::device_cast(key_scale.data<T>()),
          cuda::device_cast(sin.data<T>()), cuda::device_cast(cos.data<T>()),
          qrows, krows, queries.dim(2), query_epsilon, key_epsilon);
        CUDA_CHECK(cudaGetLastError());
      }

    }

    void qkv_rms_rotary_gpu(const StorageView& packed, dim_t query_heads, dim_t key_heads,
                            const StorageView& query_scale, const StorageView& key_scale,
                            const StorageView& sin, const StorageView& cos,
                            float query_epsilon, float key_epsilon,
                            StorageView& queries, StorageView& keys, StorageView& values,
                            const StorageView* padding_indices, dim_t batch, dim_t time) {
      if (!padding_indices) {
        if (packed.rank() != 3)
          throw std::invalid_argument("Packed QKV RMSNorm/RoPE expects rank 3 without padding indices");
        batch = packed.dim(0);
        time = packed.dim(1);
      } else if (packed.rank() != 2 || padding_indices->dtype() != DataType::INT32
                 || padding_indices->rank() != 1 || padding_indices->size() != batch * time
                 || padding_indices->device() != packed.device()
                 || padding_indices->device_index() != packed.device_index())
        throw std::invalid_argument("Invalid packed QKV padding indices");
      if (query_heads <= 0 || key_heads <= 0 || query_heads % key_heads != 0
          || batch <= 0 || time <= 0 || packed.empty()
          || packed.dim(-1) != (query_heads + 2 * key_heads) * 128
          || query_scale.size() != 128 || key_scale.size() != 128
          || sin.shape() != Shape{time, 128} || cos.shape() != sin.shape()
          || !std::isfinite(query_epsilon) || query_epsilon < 0
          || !std::isfinite(key_epsilon) || key_epsilon < 0)
        throw std::invalid_argument("Invalid packed QKV RMSNorm/RoPE dimensions or epsilon");
      for (const auto* x : std::initializer_list<const StorageView*>{&packed, &queries, &keys, &values,
                                                                   &query_scale, &key_scale, &sin, &cos})
        if (x->device() != Device::CUDA || x->device_index() != packed.device_index()
            || x->dtype() != packed.dtype())
          throw std::invalid_argument("Packed QKV RMSNorm/RoPE requires matching CUDA tensors");
      for (const auto* output : {&queries, &keys, &values})
        if (padding_indices && input_aliases_output(*padding_indices, *output))
          throw std::invalid_argument("Packed QKV padding indices overlap output");
      for (const auto* output : {&queries, &keys, &values})
        for (const auto* input : {&packed, &query_scale, &key_scale, &sin, &cos})
          if (input_aliases_output(*input, *output))
            throw std::invalid_argument("Packed QKV RMSNorm/RoPE input/output overlap");
      if (&queries == &keys || &queries == &values || &keys == &values
          || storage_views_overlap(queries, keys) || storage_views_overlap(queries, values)
          || storage_views_overlap(keys, values))
        throw std::invalid_argument("Packed QKV RMSNorm/RoPE outputs overlap");
      if (packed.dtype() != DataType::FLOAT16 && packed.dtype() != DataType::BFLOAT16)
        throw std::invalid_argument("Packed QKV RMSNorm/RoPE requires FP16 or BF16");
      const ScopedDeviceSetter setter(packed.device(), packed.device_index());
      const Shape shape{batch, query_heads, time, 128};
      queries.resize(shape);
      keys.resize(shape);
      values.resize(shape);
      if (packed.dtype() == DataType::FLOAT16)
        launch_packed<float16_t>(packed, query_heads, key_heads, query_scale, key_scale, sin, cos,
                                 query_epsilon, key_epsilon, queries, keys, values, padding_indices, batch, time);
      else
        launch_packed<bfloat16_t>(packed, query_heads, key_heads, query_scale, key_scale, sin, cos,
                                  query_epsilon, key_epsilon, queries, keys, values, padding_indices, batch, time);
    }

    void qk_rms_rotary_gpu(StorageView& queries, StorageView& keys,
                           const StorageView& query_scale, const StorageView& key_scale,
                           const StorageView& sin, const StorageView& cos,
                           float query_epsilon, float key_epsilon) {
      for (const auto* x : std::initializer_list<const StorageView*>{&queries, &keys, &query_scale, &key_scale, &sin, &cos}) {
        if (x->device() != Device::CUDA || x->device_index() != queries.device_index()
            || x->dtype() != queries.dtype())
          throw std::invalid_argument("Fused QK RMSNorm/RoPE requires matching CUDA tensors");
      }
      if (queries.rank() != 4 || keys.rank() != 4 || queries.dim(0) <= 0
          || queries.dim(1) <= 0 || keys.dim(1) <= 0 || queries.dim(2) <= 0
          || queries.dim(0) != keys.dim(0) || queries.dim(2) != keys.dim(2)
          || queries.dim(3) != 128 || keys.dim(3) != 128
          || query_scale.size() != 128 || key_scale.size() != 128
          || sin.shape() != Shape{queries.dim(2), 128} || cos.shape() != sin.shape()
          || !std::isfinite(query_epsilon) || query_epsilon < 0
          || !std::isfinite(key_epsilon) || key_epsilon < 0)
        throw std::invalid_argument("Invalid fused QK RMSNorm/RoPE dimensions or epsilon");
      for (const auto* x : std::initializer_list<const StorageView*>{&keys, &query_scale, &key_scale, &sin, &cos})
        if (storage_views_overlap(queries, queries.size() * queries.item_size(), *x, x->size() * x->item_size()))
          throw std::invalid_argument("Fused QK RMSNorm/RoPE operands overlap");
      for (const auto* x : {&query_scale, &key_scale, &sin, &cos})
        if (storage_views_overlap(keys, keys.size() * keys.item_size(), *x, x->size() * x->item_size()))
          throw std::invalid_argument("Fused QK RMSNorm/RoPE operands overlap");
      const ScopedDeviceSetter setter(queries.device(), queries.device_index());
      switch (queries.dtype()) {
        case DataType::FLOAT16:
          launch<float16_t>(queries, keys, query_scale, key_scale, sin, cos, query_epsilon, key_epsilon);
          break;
        case DataType::BFLOAT16:
          launch<bfloat16_t>(queries, keys, query_scale, key_scale, sin, cos, query_epsilon, key_epsilon);
          break;
        default:
          throw std::invalid_argument("Fused QK RMSNorm/RoPE requires FP16 or BF16");
      }
    }

  }
}
