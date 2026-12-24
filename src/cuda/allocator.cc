#include "ctranslate2/allocator.h"

#include <atomic>
#include <memory>
#include <mutex>

#include "ctranslate2/utils.h"
#include "cuda/utils.h"
#include "env.h"

#ifdef CT2_USE_HIP
#include <hip/hip_runtime.h>
#include <hipcub/util_allocator.hpp>
#define cub hipcub
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaFree hipFree
#define cudaMalloc hipMalloc
#define cudaFreeAsync hipFreeAsync
#define cudaMallocAsync hipMallocAsync
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrMemoryPoolsSupported hipDeviceAttributeMemoryPoolsSupported
// Async allocactor has crashing issues on Windows
// https://github.com/OpenNMT/CTranslate2/issues/1072#issuecomment-3418768140
#define CT2_USE_ASYNC_ALLOC !_WIN32
#else
#include <cuda.h>
#include <cub/util_allocator.cuh>
#define CT2_USE_ASYNC_ALLOC CUDA_VERSION >= 11020
#endif
#include <spdlog/spdlog.h>

namespace ctranslate2 {
  namespace cuda {

    // See https://nvlabs.github.io/cub/structcub_1_1_caching_device_allocator.html.
    class CubCachingAllocator : public Allocator {
    public:
      CubCachingAllocator() {
        unsigned int bin_growth = 4;
        unsigned int min_bin = 3;
        unsigned int max_bin = 12;
        size_t max_cached_bytes = 200 * (1 << 20);  // 200MB

        const char* config_env = std::getenv("CT2_CUDA_CACHING_ALLOCATOR_CONFIG");
        if (config_env) {
          const std::vector<std::string> values = split_string(config_env, ',');
          if (values.size() != 4)
            throw std::invalid_argument("CT2_CUDA_CACHING_ALLOCATOR_CONFIG environment variable "
                                        "should have format: "
                                        "bin_growth,min_bin,max_bin,max_cached_bytes");
          bin_growth = std::stoul(values[0]);
          min_bin = std::stoul(values[1]);
          max_bin = std::stoul(values[2]);
          max_cached_bytes = std::stoull(values[3]);
        }

        _allocator = std::make_unique<cub::CachingDeviceAllocator>(bin_growth,
                                                                   min_bin,
                                                                   max_bin,
                                                                   max_cached_bytes);
      }

      void* allocate(size_t size, int device_index) override {
        void* ptr = nullptr;
        CUDA_CHECK(_allocator->DeviceAllocate(device_index, &ptr, size, cuda::get_cuda_stream()));
        _ref_count.fetch_add(1, std::memory_order_relaxed);
        return ptr;
      }

      void free(void* ptr, int device_index) override {
        _allocator->DeviceFree(device_index, ptr);
        release();
      }

      void clear_cache() override {
        _allocator->FreeAllCached();
      }

      // One reference belongs to the allocating thread and one to each live
      // allocation. Buffers can be released after the allocating thread exits.
      void release() {
        if (_ref_count.fetch_sub(1, std::memory_order_acq_rel) == 1)
          delete this;
      }

      void release_thread() {
        // Late frees must not record cache events on the thread's destroyed stream.
        _allocator->SetMaxCachedBytes(0);
        release();
      }

    private:
      std::atomic<size_t> _ref_count{1};
      std::unique_ptr<cub::CachingDeviceAllocator> _allocator;
    };

    // Direct cudaMalloc/cudaFree allocator — no caching, no event tracking.
    //
    // Exists primarily as an opt-in escape hatch for the deadlock on
    // ROCm 7.2.1 / Windows reported in issue #2038: there, the hipcub
    // CachingDeviceAllocator's per-block hipEventRecord / hipFree calls
    // can hang inside the runtime during `del model` cleanup.  Falling
    // back to a stateless allocator (no cached blocks, no ready events,
    // no per-block streams) sidesteps every code path that the upstream
    // bug touches.  Costs a fresh hipMalloc per allocation — fine for
    // workloads that mostly run inference and rarely allocate.
    //
    // Enabled with `CT2_CUDA_ALLOCATOR=simple` (or `none`).
    class SimpleAllocator : public Allocator {
    public:
      void* allocate(size_t size, int device_index) override {
        int prev_device_index = -1;
        if (device_index >= 0) {
          CUDA_CHECK(cudaGetDevice(&prev_device_index));
          CUDA_CHECK(cudaSetDevice(device_index));
        }
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, size));
        if (prev_device_index >= 0)
          CUDA_CHECK(cudaSetDevice(prev_device_index));
        return ptr;
      }

      void free(void* ptr, int device_index) override {
        int prev_device_index = -1;
        if (device_index >= 0) {
          CUDA_CHECK(cudaGetDevice(&prev_device_index));
          CUDA_CHECK(cudaSetDevice(device_index));
        }
        CUDA_CHECK(cudaFree(ptr));
        if (prev_device_index >= 0)
          CUDA_CHECK(cudaSetDevice(prev_device_index));
      }
    };

    class CudaAsyncAllocator : public Allocator {
    public:
      void* allocate(size_t size, int device_index) override {
#if CT2_USE_ASYNC_ALLOC
        int prev_device_index = -1;
        if (device_index >= 0) {
          CUDA_CHECK(cudaGetDevice(&prev_device_index));
          CUDA_CHECK(cudaSetDevice(device_index));
        }

        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocAsync(&ptr, size, get_cuda_stream()));

        if (prev_device_index >= 0) {
          CUDA_CHECK(cudaSetDevice(prev_device_index));
        }

        return ptr;
#else
        (void)size;
        (void)device_index;
        throw std::runtime_error("The asynchronous CUDA allocator requires CUDA >= 11.2");
#endif
      }

      void free(void* ptr, int device_index) override {
#if CT2_USE_ASYNC_ALLOC
        int prev_device_index = -1;
        if (device_index >= 0) {
          CUDA_CHECK(cudaGetDevice(&prev_device_index));
          CUDA_CHECK(cudaSetDevice(device_index));
        }

        CUDA_CHECK(cudaFreeAsync(ptr, get_cuda_stream()));

        if (prev_device_index >= 0) {
          CUDA_CHECK(cudaSetDevice(prev_device_index));
        }
#else
        (void)ptr;
        (void)device_index;
        throw std::runtime_error("The asynchronous CUDA allocator requires CUDA >= 11.2");
#endif
      }
    };

    static bool support_cuda_malloc_async() {
#if !CT2_USE_ASYNC_ALLOC
      return false;
#else
      for (int i = 0; i < get_gpu_count(); ++i) {
        int supported = 0;
        cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, i);
        if (!supported)
          return false;
      }
      return true;
#endif
    }

    enum class CudaAllocator {
      CubCaching,
      MallocAsync,
      Simple,
    };

    static CudaAllocator resolve_cuda_allocator() {
      const bool cuda_malloc_async_is_supported = support_cuda_malloc_async();
      const auto allocator_name = read_string_from_env("CT2_CUDA_ALLOCATOR",
                                                       // Avoid HIP asynchronous allocator exit crashes.
#ifndef CT2_USE_HIP
                                                       cuda_malloc_async_is_supported
                                                       ? "cuda_malloc_async"
                                                       :
#endif
                                                       "cub_caching");

      CudaAllocator allocator = CudaAllocator::MallocAsync;

      if (allocator_name == "cub_caching") {
        allocator = CudaAllocator::CubCaching;
      } else if (allocator_name == "cuda_malloc_async") {
        if (!cuda_malloc_async_is_supported)
          throw std::runtime_error("The asynchronous CUDA allocator requires CUDA >= 11.2");
        allocator = CudaAllocator::MallocAsync;
      } else if (allocator_name == "simple" || allocator_name == "none") {
        // Stateless cudaMalloc/cudaFree — opt-in workaround for issue
        // #2038 (HIP allocator free path deadlocks on ROCm 7.2.1 / Windows).
        allocator = CudaAllocator::Simple;
      } else {
        throw std::invalid_argument("Invalid CUDA allocator " + allocator_name);
      }

      static std::once_flag log_once_flag;
      std::call_once(log_once_flag, [&allocator_name]() {
        spdlog::info("Using CUDA allocator: {}", allocator_name);
      });

      return allocator;
    }

    static CudaAllocator get_cuda_allocator() {
      static const CudaAllocator allocator = resolve_cuda_allocator();
      return allocator;
    }

    bool uses_async_allocator() {
      return get_cuda_allocator() == CudaAllocator::MallocAsync;
    }

  }

  template<>
  Allocator& get_allocator<Device::CUDA>() {
    if (cuda::get_cuda_allocator() == cuda::CudaAllocator::CubCaching) {
      // Initialize the stream first so it outlives the thread's allocator reference.
      cuda::get_cuda_stream();
      // Use 1 allocator per thread for performance.
      static thread_local std::unique_ptr<cuda::CubCachingAllocator,
                                         void (*)(cuda::CubCachingAllocator*)> allocator(
        new cuda::CubCachingAllocator(),
        [](cuda::CubCachingAllocator* allocator) { allocator->release_thread(); });
      return *allocator;
    }

    if (cuda_allocator == cuda::CudaAllocator::Simple) {
      static cuda::SimpleAllocator allocator;
      return allocator;
    }

    static cuda::CudaAsyncAllocator allocator;
    return allocator;
  }

}
