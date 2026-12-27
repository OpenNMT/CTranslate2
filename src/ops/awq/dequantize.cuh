#pragma once
#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {
    __device__ __forceinline__ int make_divisible(int c, int divisor){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
      assert(false);
#else
      return (c + divisor - 1) / divisor;
#endif
    }

    // Packed half2 helpers: PTX on NVIDIA, HIP intrinsics on AMD.
    template <uint32_t mask, uint32_t bits>
    __device__ __forceinline__ uint32_t awq_and_or(uint32_t a) {
#ifdef CT2_USE_HIP
      return (a & mask) | bits;
#else
      uint32_t result;
      asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
        : "=r"(result)
        : "r"(a), "n"(mask), "n"(bits), "n"((0xf0 & 0xcc) | 0xaa));
      return result;
#endif
    }

#ifdef CT2_USE_HIP
    __device__ __forceinline__ __half2 awq_as_half2(uint32_t bits) {
      return *reinterpret_cast<const __half2*>(&bits);
    }
#endif

    __device__ __forceinline__ uint32_t awq_sub_f16x2(uint32_t a, uint32_t b) {
#ifdef CT2_USE_HIP
      const __half2 result = __hsub2(awq_as_half2(a), awq_as_half2(b));
      return *reinterpret_cast<const uint32_t*>(&result);
#else
      uint32_t result;
      asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(result) : "r"(a), "r"(b));
      return result;
#endif
    }

    __device__ __forceinline__ uint32_t awq_fma_f16x2(uint32_t a, uint32_t b, uint32_t c) {
#ifdef CT2_USE_HIP
      const __half2 result = __hfma2(awq_as_half2(a), awq_as_half2(b), awq_as_half2(c));
      return *reinterpret_cast<const uint32_t*>(&result);
#else
      uint32_t result;
      asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(result) : "r"(a), "r"(b), "r"(c));
      return result;
#endif
    }

    __inline__ __device__ uint4 dequantize_s4_to_fp16x2(uint32_t const& source)
    {
      uint4 result;

      uint32_t*      h   = reinterpret_cast<uint32_t*>(&result);
      uint32_t const i4s = reinterpret_cast<uint32_t const&>(source);

      // First, we extract the i4s and construct an intermediate fp16 number.
      static constexpr uint32_t BOTTOM_MASK           = 0x000f000f;
      static constexpr uint32_t TOP_MASK              = 0x00f000f0;
      static constexpr uint32_t I4s_TO_F16s_MAGIC_NUM = 0x64006400;

      // Note that the entire sequence only requires 1 shift instruction. This is thanks to the register packing
      // format and the fact that we force our integers to be unsigned, and account for this in the fp16 subtractions.
      // In addition, I exploit the fact that sub and fma have the same throughput in order to convert elt_23 and
      // elt_67 to fp16 without having to shift them to the bottom bits before hand.

      // Shift right by 8 to now consider elt_45 and elt_67. Issue first to hide RAW dependency if we issue
      // immediately before required.
      const uint32_t top_i4s = i4s >> 8;
      // Extract elt_01 - (i4s & 0x000f000f) | 0x64006400
      h[0] = awq_and_or<BOTTOM_MASK, I4s_TO_F16s_MAGIC_NUM>(i4s);
      // Extract elt_23 (i4s & 0x00f000f0) | 0x64006400
      h[1] = awq_and_or<TOP_MASK, I4s_TO_F16s_MAGIC_NUM>(i4s);
      // Extract elt_45 (top_i4s & 0x000f000f) | 0x64006400
      h[2] = awq_and_or<BOTTOM_MASK, I4s_TO_F16s_MAGIC_NUM>(top_i4s);
      // Extract elt_67 (top_i4s & 0x00f000f0) | 0x64006400
      h[3] = awq_and_or<TOP_MASK, I4s_TO_F16s_MAGIC_NUM>(top_i4s);

      // I use inline PTX below because I am not sure if the compiler will emit float2half instructions if I use the
      // half2 ctor. In this case, I chose performance reliability over code readability.

      // This is the half2 {1032, 1032} represented as an integer.
      // static constexpr uint32_t FP16_TOP_MAGIC_NUM = 0x64086408;
      // Haotian: subtract {1024, 1024} instead, we do not need to map to [-8, 7]
      static constexpr uint32_t FP16_TOP_MAGIC_NUM = 0x64006400;
      // This is the half2 {1 / 16, 1 / 16} represented as an integer.
      static constexpr uint32_t ONE_SIXTEENTH = 0x2c002c00;
      // This is the half2 {-72, -72} represented as an integer.
      // static constexpr uint32_t NEG_72 = 0xd480d480;
      // Haotian: Let's use {-64, -64}.
      static constexpr uint32_t NEG_64 = 0xd400d400;

      // Finally, we construct the output numbers.
      // Convert elt_01
      h[0] = awq_sub_f16x2(h[0], FP16_TOP_MAGIC_NUM);
      // Convert elt_23
      h[1] = awq_fma_f16x2(h[1], ONE_SIXTEENTH, NEG_64);
      // Convert elt_45
      h[2] = awq_sub_f16x2(h[2], FP16_TOP_MAGIC_NUM);
      // Convert elt_67
      h[3] = awq_fma_f16x2(h[3], ONE_SIXTEENTH, NEG_64);

      return result;
    }
  }
}