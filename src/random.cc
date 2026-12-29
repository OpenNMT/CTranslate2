#include "ctranslate2/random.h"

#include <atomic>

namespace ctranslate2 {

  constexpr unsigned int default_seed = static_cast<unsigned int>(-1);
  static std::atomic<unsigned int> g_seed(default_seed);
  static std::atomic<uint64_t> g_seed_generation(0);

  void set_random_seed(const unsigned int seed) {
    g_seed.store(seed, std::memory_order_relaxed);
    g_seed_generation.fetch_add(1, std::memory_order_release);
  }

  unsigned int get_random_seed() {
    const unsigned int seed = g_seed.load(std::memory_order_acquire);
    return seed == default_seed ? std::random_device{}() : seed;
  }

  uint64_t get_random_seed_generation() {
    return g_seed_generation.load(std::memory_order_acquire);
  }

  std::mt19937& get_random_generator() {
    static thread_local uint64_t local_generation = 0;
    static thread_local bool initialized = false;
    static thread_local std::mt19937 generator;

    const uint64_t current_generation = get_random_seed_generation();
    if (!initialized || local_generation != current_generation) {
      generator.seed(get_random_seed());
      local_generation = current_generation;
      initialized = true;
    }
    return generator;
  }

}
