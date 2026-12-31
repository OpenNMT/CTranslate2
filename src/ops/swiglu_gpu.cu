#include "swiglu_gpu.h"

#include "cuda/helpers.h"
#include "storage_view_overlap.h"
#include "env.h"

#include <stdexcept>

namespace ctranslate2 {
  namespace ops {
    namespace {

      template <typename T>
      struct alignas(16) EightValues { T values[8]; };

      // A vector load per lane avoids launching a block for every 256 scalar
      // elements of a wide feed-forward row. Rounding matches the scalar path.
      template <typename T>
      __global__ void swiglu_vectorized(const T* input, T* output, dim_t rows, dim_t width) {
        for (dim_t row = blockIdx.x; row < rows; row += gridDim.x) {
          const auto* gate = reinterpret_cast<const EightValues<T>*>(input + row * 2 * width);
          const auto* up = gate + width / 8;
          auto* result = reinterpret_cast<EightValues<T>*>(output + row * width);
          for (dim_t col = threadIdx.x; col < width / 8; col += blockDim.x) {
            const auto g = gate[col], u = up[col];
            EightValues<T> value;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const T activated = T(cuda::swish_func<T>()(float(g.values[i])));
              value.values[i] = T(float(activated) * float(u.values[i]));
            }
            result[col] = value;
          }
        }
      }

      template <typename T>
      __global__ void swiglu(const T* input, T* output, dim_t rows, dim_t width) {
        for (dim_t row = blockIdx.y; row < rows; row += gridDim.y) {
          const T* gate = input + row * 2 * width;
          const T* up = gate + width;
          for (dim_t col = dim_t(blockIdx.x) * blockDim.x + threadIdx.x; col < width;
               col += dim_t(blockDim.x) * gridDim.x) {
            const T activated = T(cuda::swish_func<T>()(float(gate[col])));
            output[row * width + col] = T(float(activated) * float(up[col]));
          }
        }
      }

      template <typename T>
      void launch(const StorageView& input, StorageView& output) {
        const dim_t width = output.dim(-1), rows = output.size() / width;
        if (sizeof(T) == 2 && width % 8 == 0
            && reinterpret_cast<std::uintptr_t>(input.buffer()) % 16 == 0
            && reinterpret_cast<std::uintptr_t>(output.buffer()) % 16 == 0
            && read_bool_from_env("CT2_CUDA_VECTORIZED_SWIGLU", true)) {
          const dim_t threads = std::min(((width / 8 + 31) / 32) * 32, dim_t(512));
          swiglu_vectorized<<<std::min(rows, dim_t(65535)), threads, 0, cuda::get_cuda_stream()>>>(
            cuda::device_cast(input.data<T>()), cuda::device_cast(output.data<T>()), rows, width);
          CUDA_CHECK(cudaGetLastError());
          return;
        }
        const dim3 blocks(std::min((width + 255) / 256, dim_t(65535)),
                          std::min(rows, dim_t(65535)));
        swiglu<<<blocks, 256, 0, cuda::get_cuda_stream()>>>(
          cuda::device_cast(input.data<T>()), cuda::device_cast(output.data<T>()), rows, width);
        CUDA_CHECK(cudaGetLastError());
      }

    }

    void swiglu_gpu(const StorageView& packed, StorageView& output) {
      if (packed.device() != Device::CUDA || output.device() != Device::CUDA
          || packed.device_index() != output.device_index() || packed.dtype() != output.dtype()
          || (packed.dtype() != DataType::FLOAT32 && packed.dtype() != DataType::FLOAT16
              && packed.dtype() != DataType::BFLOAT16))
        throw std::invalid_argument("CUDA SwiGLU requires matching floating tensors on one device");
      if (packed.rank() < 1 || packed.dim(-1) <= 0 || packed.dim(-1) % 2)
        throw std::invalid_argument("CUDA SwiGLU expects an even, positive packed width");
      if (input_aliases_output(packed, output))
        throw std::invalid_argument("CUDA SwiGLU output must not alias the packed input");
      const ScopedDeviceSetter setter(packed.device(), packed.device_index());
      Shape shape(packed.shape());
      shape.back() /= 2;
      output.resize(shape);
      if (output.empty())
        return;
      switch (packed.dtype()) {
        case DataType::FLOAT32: launch<float>(packed, output); break;
        case DataType::FLOAT16: launch<float16_t>(packed, output); break;
        case DataType::BFLOAT16: launch<bfloat16_t>(packed, output); break;
        default: break;  // Validated above.
      }
    }

  }
}
