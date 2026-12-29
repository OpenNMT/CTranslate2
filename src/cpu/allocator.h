#pragma once

#include <mutex>
#include <unordered_map>
#include <vector>

#include "ctranslate2/allocator.h"

namespace ctranslate2 {
  namespace cpu {

    // Return buffers freed on this thread directly to the backing allocator.
    class ScopedDisableCacheOnFree {
    public:
      ScopedDisableCacheOnFree();
      ~ScopedDisableCacheOnFree();

      ScopedDisableCacheOnFree(const ScopedDisableCacheOnFree&) = delete;
      ScopedDisableCacheOnFree& operator=(const ScopedDisableCacheOnFree&) = delete;
    };

    // Keeps freed large blocks for reuse: returning them to the system on every free and
    // faulting the pages back in on the next allocation is expensive for the many
    // temporary tensors of a decoding step. The block size is stored in a header.
    class CachingAllocator : public Allocator {
    public:
      CachingAllocator(Allocator& base, size_t max_cached_bytes);

      void* allocate(size_t size, int device_index) override;
      void free(void* ptr, int device_index) override;
      void clear_cache() override;
      void clear_cached_blocks();

      Allocator& base_allocator() {
        return _base;
      }

    private:
      static constexpr size_t header_size = 64;  // Keeps the user pointer aligned.
      static constexpr size_t min_cached_size = 16 * 1024;

      Allocator& _base;
      const size_t _max_cached_bytes;
      std::mutex _mutex;
      std::unordered_map<size_t, std::vector<void*>> _free_blocks;
      size_t _cached_bytes = 0;
    };

  }
}
