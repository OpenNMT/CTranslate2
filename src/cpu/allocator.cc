#include "ctranslate2/allocator.h"
#include "cpu/allocator.h"

#ifdef _WIN32
#  include <malloc.h>
#else
#  include <cstdlib>
#endif

#include <new>

#include "env.h"

#ifdef CT2_WITH_MKL
#  include <mkl.h>
#  include "cpu/backend.h"
#endif

namespace ctranslate2 {
  namespace cpu {

    static thread_local unsigned cache_on_free_disable_depth = 0;

    ScopedDisableCacheOnFree::ScopedDisableCacheOnFree() {
      ++cache_on_free_disable_depth;
    }

    ScopedDisableCacheOnFree::~ScopedDisableCacheOnFree() {
      --cache_on_free_disable_depth;
    }

    class AlignedAllocator : public Allocator {
    public:
      AlignedAllocator(size_t alignment)
        : _alignment(alignment)
      {
      }

      void* allocate(size_t size, int) override {
        void* ptr = nullptr;
#ifdef _WIN32
        ptr = _aligned_malloc(size, _alignment);
#else
        if (posix_memalign(&ptr, _alignment, size) != 0)
          ptr = nullptr;
#endif
        if (!ptr)
          throw std::bad_alloc();
        return ptr;
      }

      void free(void* ptr, int) override {
#ifdef _WIN32
        _aligned_free(ptr);
#else
        std::free(ptr);
#endif
      }

    private:
      size_t _alignment;
    };

#ifdef CT2_WITH_MKL
    class MklAllocator : public Allocator {
    public:
      MklAllocator(size_t alignment)
        : _alignment(alignment)
      {
      }

      void* allocate(size_t size, int) override {
        void* ptr = mkl_malloc(size, _alignment);
        if (!ptr)
          throw std::bad_alloc();
        return ptr;
      }

      void free(void* ptr, int) override {
        mkl_free(ptr);
      }

      void clear_cache() override {
        mkl_free_buffers();
      }

    private:
      size_t _alignment;
    };
#endif

    CachingAllocator::CachingAllocator(Allocator& base, size_t max_cached_bytes)
      : _base(base)
      , _max_cached_bytes(max_cached_bytes)
    {
    }

    void* CachingAllocator::allocate(size_t size, int device_index) {
      size += header_size;
      if (size >= min_cached_size) {
        // Round up to 4 sizes per power of 2 so that growing tensors can reuse blocks.
        size_t step = 1;
        while (step * 8 <= size)
          step *= 2;
        size = (size + step - 1) / step * step;
      }

      void* block = nullptr;
      if (size >= min_cached_size) {
        std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _free_blocks.find(size);
        if (it != _free_blocks.end() && !it->second.empty()) {
          block = it->second.back();
          it->second.pop_back();
          _cached_bytes -= size;
        }
      }
      if (!block) {
        try {
          block = _base.allocate(size, device_index);
        } catch (const std::bad_alloc&) {
          clear_cache();
          block = _base.allocate(size, device_index);
        }
      }

      *static_cast<size_t*>(block) = size;
      return static_cast<char*>(block) + header_size;
    }

    void CachingAllocator::free(void* ptr, int device_index) {
      void* block = static_cast<char*>(ptr) - header_size;
      const size_t size = *static_cast<size_t*>(block);
      if (size >= min_cached_size && cache_on_free_disable_depth == 0) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_cached_bytes + size <= _max_cached_bytes) {
          try {
            _free_blocks[size].push_back(block);
            _cached_bytes += size;
            return;
          } catch (const std::bad_alloc&) {
            // If the free list cannot grow, release the block to the base allocator below.
          }
        }
      }
      _base.free(block, device_index);
    }

    void CachingAllocator::clear_cache() {
      clear_cached_blocks();
      _base.clear_cache();
    }

    void CachingAllocator::clear_cached_blocks() {
      std::lock_guard<std::mutex> lock(_mutex);
      for (auto& pair : _free_blocks)
        for (void* block : pair.second)
          _base.free(block, -1);
      _free_blocks.clear();
      _cached_bytes = 0;
    }

  }

  template<>
  Allocator& get_allocator<Device::CPU>() {
    constexpr size_t alignment = 64;
#ifdef CT2_WITH_MKL
    static cpu::MklAllocator mkl_base_allocator(alignment);
#endif
    static cpu::AlignedAllocator aligned_base_allocator(alignment);

#ifdef CT2_WITH_MKL
    Allocator& base_allocator = cpu::mayiuse_mkl()
      ? static_cast<Allocator&>(mkl_base_allocator)
      : static_cast<Allocator&>(aligned_base_allocator);
#else
    Allocator& base_allocator = aligned_base_allocator;
#endif

    static const int cache_mb = read_int_from_env("CT2_CPU_ALLOCATOR_CACHE_MB", 512);
    if (cache_mb <= 0)
      return base_allocator;
    static cpu::CachingAllocator allocator(base_allocator, static_cast<size_t>(cache_mb) << 20);
    return allocator;
  }

  void clear_cpu_allocator_cache() {
    auto& allocator = get_allocator<Device::CPU>();
    if (auto* cache = dynamic_cast<cpu::CachingAllocator*>(&allocator))
      cache->clear_cached_blocks();
  }

  namespace cpu {

    bool allocator_uses_mkl() {
#ifdef CT2_WITH_MKL
      auto& allocator = get_allocator<Device::CPU>();
      // The caching allocator wraps the allocator selected at runtime.
      if (auto* caching_allocator = dynamic_cast<CachingAllocator*>(&allocator))
        return dynamic_cast<MklAllocator*>(&caching_allocator->base_allocator()) != nullptr;
      return dynamic_cast<MklAllocator*>(&allocator) != nullptr;
#else
      return false;
#endif
    }

  }

}
