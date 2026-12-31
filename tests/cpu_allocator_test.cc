#include <cstdlib>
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

  TEST(CpuCachingAllocatorTest, ClearingCachedBlocksPreservesLiveAllocations) {
    TestAllocator base;
    ctranslate2::cpu::CachingAllocator cache(base, 256 * 1024);
    auto* live = static_cast<char*>(cache.allocate(32 * 1024, -1));
    *live = 'x';
    cache.free(cache.allocate(32 * 1024, -1), -1);
    ASSERT_EQ(base.free_calls, 0);

    cache.clear_cached_blocks();
    EXPECT_EQ(base.free_calls, 1);
    EXPECT_EQ(base.clear_calls, 0);
    EXPECT_EQ(*live, 'x');
    cache.clear_cached_blocks();
    EXPECT_EQ(base.free_calls, 1);

    void* fresh = cache.allocate(32 * 1024, -1);
    EXPECT_EQ(base.allocation_calls, 3);
    cache.free(fresh, -1);
    cache.free(live, -1);
    cache.clear_cache();
    EXPECT_EQ(base.free_calls, 3);
    EXPECT_EQ(base.clear_calls, 1);
  }

  TEST(CpuCachingAllocatorTest, DefaultProcessWideCacheIsEnabled) {
    const char* cache_mb = std::getenv("CT2_CPU_ALLOCATOR_CACHE_MB");
    if (cache_mb && *cache_mb)
      GTEST_SKIP() << "CPU allocator cache size is explicitly configured";

    auto& allocator = ctranslate2::get_allocator<ctranslate2::Device::CPU>();
    EXPECT_NE(dynamic_cast<ctranslate2::cpu::CachingAllocator*>(&allocator), nullptr);
  }

  TEST(CpuCachingAllocatorTest, ExplicitProcessWideClearPreservesLiveAllocations) {
    auto& allocator = ctranslate2::get_allocator<ctranslate2::Device::CPU>();
    auto* live = static_cast<char*>(allocator.allocate(32 * 1024, -1));
    *live = 'x';
    allocator.free(allocator.allocate(32 * 1024, -1), -1);
    ctranslate2::clear_cpu_allocator_cache();
    ctranslate2::clear_cpu_allocator_cache();
    EXPECT_EQ(*live, 'x');
    allocator.free(live, -1);
    ctranslate2::clear_cpu_allocator_cache();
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
