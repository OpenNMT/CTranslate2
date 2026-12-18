#include <new>

#include "gtest/gtest.h"

#include "cpu/allocator.h"

namespace {

  class TestAllocator : public ctranslate2::Allocator {
  public:
    void* allocate(size_t size, int) override {
      ++allocation_calls;
      if (failures_remaining > 0) {
        --failures_remaining;
        throw std::bad_alloc();
      }
      return ::operator new(size);
    }

    void free(void* ptr, int) override {
      ++free_calls;
      ::operator delete(ptr);
    }

    void clear_cache() override {
      ++clear_calls;
    }

    int clear_calls = 0;
    int allocation_calls = 0;
    int free_calls = 0;
    int failures_remaining = 0;
  };

  TEST(CpuCachingAllocatorTest, ReusesBlocksWithinCap) {
    TestAllocator base;
    ctranslate2::cpu::CachingAllocator cache(base, 48 * 1024);
    void* first = cache.allocate(32 * 1024, -1);
    void* second = cache.allocate(32 * 1024, -1);

    cache.free(first, -1);
    cache.free(second, -1);
    EXPECT_EQ(base.free_calls, 1);

    void* reused = cache.allocate(32 * 1024, -1);
    EXPECT_EQ(reused, first);
    EXPECT_EQ(base.allocation_calls, 2);
    cache.free(reused, -1);
    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 2);
  }

  TEST(CpuCachingAllocatorTest, ClearCacheReleasesOnlyIdleBlocks) {
    TestAllocator base;
    ctranslate2::cpu::CachingAllocator cache(base, 256 * 1024);
    void* live = cache.allocate(32 * 1024, -1);
    void* idle = cache.allocate(32 * 1024, -1);
    cache.free(idle, -1);
    ASSERT_EQ(base.free_calls, 0);

    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 1);
    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 1);

    // The cleared block must be allocated again, not taken from the cache.
    void* fresh = cache.allocate(32 * 1024, -1);
    EXPECT_EQ(base.allocation_calls, 3);
    cache.free(fresh, -1);
    cache.free(live, -1);
    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 3);
  }

  TEST(CpuCachingAllocatorTest, ClearingCachedBlocksDoesNotFlushBackingAllocator) {
    TestAllocator base;
    ctranslate2::cpu::CachingAllocator cache(base, 256 * 1024);
    cache.free(cache.allocate(32 * 1024, -1), -1);

    cache.clear_cached_blocks();
    EXPECT_EQ(base.free_calls, 1);
    EXPECT_EQ(base.clear_calls, 0);

    // The generic clear operation still flushes the backing allocator.
    cache.clear_cache();
    EXPECT_EQ(base.clear_calls, 1);
  }

  TEST(CpuCachingAllocatorTest, ClearsIdleBlocksAndRetriesOnce) {
    TestAllocator base;
    ctranslate2::cpu::CachingAllocator cache(base, 1024 * 1024);
    void* live = cache.allocate(32 * 1024, -1);
    cache.free(cache.allocate(64 * 1024, -1), -1);

    base.failures_remaining = 1;
    void* recovered = cache.allocate(128 * 1024, -1);
    EXPECT_EQ(base.allocation_calls, 4);
    EXPECT_EQ(base.free_calls, 1);
    cache.free(recovered, -1);

    base.failures_remaining = 2;
    EXPECT_THROW(cache.allocate(256 * 1024, -1), std::bad_alloc);
    EXPECT_EQ(base.allocation_calls, 6);
    EXPECT_EQ(base.free_calls, 2);
    cache.free(live, -1);
    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 3);
  }

}
