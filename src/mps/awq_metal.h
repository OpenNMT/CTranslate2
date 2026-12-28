#include "mps/awq_weight_metal.h"
R"METAL(
struct AwqArgs { uint m,n,k,group_size,scale_stride,zero_stride,gemv_layout; };

// Canonical GEMM words contain eight adjacent output channels. Four lanes
// share an output packet while reducing different K positions; adjacent lanes
// read adjacent words. Hoist zero points and scales out of the group reduction.
kernel void gemv_awq_gemm_coalesced_f16(
    device const half* input [[buffer(0)]], device const uint* weight [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* output [[buffer(3)]],
    constant AwqArgs& a [[buffer(4)]], device const half* scales [[buffer(5)]],
    device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[4 * 64];
  const uint packet = group.x * 8 + lane % 8;
  const uint col = packet * 8, slice = simd * 4 + lane / 8;
  float sums[8] = {};
  for (uint g = 0; g < a.k / a.group_size; ++g) {
    const uint zero = col < a.n ? zeros[ulong(g) * a.zero_stride + packet] : 0;
    float scale[8];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j)
      scale[j] = col < a.n ? float(scales[ulong(g) * a.scale_stride + col + j]) : 0;
    for (uint kk = slice; kk < a.group_size; kk += 16) {
      const uint k = g * a.group_size + kk;
      const uint word = col < a.n ? weight[ulong(k) * (a.n / 8) + packet] : 0;
      const float x = float(input[ulong(group.y) * a.k + k]);
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) {
        const uint shift = ((j / 2) + (j % 2) * 4) * 4;
        const int q = int((word >> shift) & 15) - int((zero >> shift) & 15);
        const float w = float(half(float(q) * scale[j]));
        sums[j] = fma(x, w, sums[j]);
      }
    }
  }
  #pragma clang loop unroll(full)
  for (uint j = 0; j < 8; ++j) {
    float value = sums[j];
    value += simd_shuffle_down(value, 16);
    value += simd_shuffle_down(value, 8);
    if (lane < 8) partials[simd * 64 + lane * 8 + j] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd == 0 && lane < 8 && col < a.n) {
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) {
      const uint at = lane * 8 + j;
      const float value = (partials[at] + partials[64 + at])
        + (partials[128 + at] + partials[192 + at]);
      output[ulong(group.y) * a.n + col + j] = half(value);
    }
  }
}

// Decode each packed word once per tile and reuse it across 32 or 64 queries.
// FP16 matrix operands
// retain FP32 accumulators and the established FP16 dequantization boundary.
template<uint BM>
inline void awq_gemm_coalesced(
    device const half* input, device const uint* weight, device half* output,
    constant AwqArgs& a, device const half* scales, device const uint* zeros,
    uint2 group, uint tid, uint lane, uint simd,
    threadgroup half* xs, threadgroup half* ws) {
  constexpr uint LD = 40, RN = BM / 16;
  const uint row0 = group.y * BM, col0 = group.x * 64;
  const uint sr = (simd >> 1) * (BM / 2), sc = (simd & 1) * 32;
  const uint quad = lane >> 2, fr = (quad & 4) + ((lane >> 1) & 3);
  const uint fc = (quad & 2) * 2 + (lane & 1) * 2;
  simdgroup_matrix<float, 8, 8> accum[RN][4];
  #pragma clang loop unroll(full)
  for (uint i = 0; i < RN; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      accum[i][j].thread_elements()[0] = accum[i][j].thread_elements()[1] = 0;
  for (uint start = 0; start < a.k; start += 32) {
    for (uint i = tid; i < BM * 32; i += 128) {
      const uint r = row0 + i / 32, k = start + i % 32;
      xs[(i / 32) * LD + i % 32] = r < a.m ? input[ulong(r) * a.k + k] : half(0);
    }
    for (uint i = tid; i < 32 * 8; i += 128) {
      const uint k = start + i / 8, c = col0 + (i % 8) * 8;
      const uint packet = c / 8, g = k / a.group_size;
      const uint word = c < a.n ? weight[ulong(k) * (a.n / 8) + packet] : 0;
      const uint zero = c < a.n ? zeros[ulong(g) * a.zero_stride + packet] : 0;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 8; ++j) {
        const uint shift = ((j / 2) + (j % 2) * 4) * 4;
        const int q = int((word >> shift) & 15) - int((zero >> shift) & 15);
        const float scale = c < a.n ? float(scales[ulong(g) * a.scale_stride + c + j]) : 0;
        ws[((i % 8) * 8 + j) * LD + i / 8] = half(float(q) * scale);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint ki = 0; ki < 4; ++ki) {
      simdgroup_matrix<half, 8, 8> af[RN], bf[4];
      #pragma clang loop unroll(full)
      for (uint i = 0; i < RN; ++i) {
        af[i].thread_elements()[0] = xs[(sr + i * 8 + fr) * LD + ki * 8 + fc];
        af[i].thread_elements()[1] = xs[(sr + i * 8 + fr) * LD + ki * 8 + fc + 1];
      }
      #pragma clang loop unroll(full)
      for (uint j = 0; j < 4; ++j) {
        bf[j].thread_elements()[0] = ws[(sc + j * 8 + fc) * LD + ki * 8 + fr];
        bf[j].thread_elements()[1] = ws[(sc + j * 8 + fc + 1) * LD + ki * 8 + fr];
      }
      #pragma clang loop unroll(full)
      for (uint i = 0; i < RN; ++i)
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
          simdgroup_multiply_accumulate(accum[i][j], af[i], bf[j], accum[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  #pragma clang loop unroll(full)
  for (uint i = 0; i < RN; ++i)
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      #pragma clang loop unroll(full)
      for (uint el = 0; el < 2; ++el) {
        const uint row = row0 + sr + i * 8 + fr, col = col0 + sc + j * 8 + fc + el;
        if (row < a.m && col < a.n)
          output[ulong(row) * a.n + col] = half(accum[i][j].thread_elements()[el]);
      }
}

#define AWQ_COALESCED_PREFILL(BM) \
kernel void gemm_awq_gemm_coalesced_f16_##BM( \
    device const half* input [[buffer(0)]], device const uint* weight [[buffer(1)]], \
    device const half* bias [[buffer(2)]], device half* output [[buffer(3)]], \
    constant AwqArgs& a [[buffer(4)]], device const half* scales [[buffer(5)]], \
    device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]]) { \
  threadgroup half xs[BM * 40], ws[64 * 40]; \
  awq_gemm_coalesced<BM>(input, weight, output, a, scales, zeros, \
                         group, tid, lane, simd, xs, ws); \
}
AWQ_COALESCED_PREFILL(32)
AWQ_COALESCED_PREFILL(64)
#undef AWQ_COALESCED_PREFILL

kernel void gemv_awq_f16(device const half* input [[buffer(0)]],
    device const uint* weight [[buffer(1)]], device const half* bias [[buffer(2)]],
    device half* output [[buffer(3)]], constant AwqArgs& a [[buffer(4)]],
    device const half* scales [[buffer(5)]], device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint row=group.y, col=(group.x*4+simd)*4;
  float sums[4]={0,0,0,0};
  for(uint k=lane;k<a.k;k+=32) {
    const float x=float(input[ulong(row)*a.k+k]);
    for(uint j=0;j<4;++j) if(col+j<a.n)
      sums[j]=fma(x,float(awq_weight(weight,scales,zeros,col+j,k,a.n,a.k,a.group_size,a.scale_stride,a.zero_stride,a.gemv_layout)),sums[j]);
  }
  for(uint j=0;j<4;++j) {
    const float sum=simd_sum(sums[j]);
    if(lane==0&&col+j<a.n) output[ulong(row)*a.n+col+j]=half(sum);
  }
}
kernel void gemm_awq_f16(
    device const half* input [[buffer(0)]], device const uint* weight [[buffer(1)]],
    device const half* bias [[buffer(2)]], device half* output [[buffer(3)]],
    constant AwqArgs& a [[buffer(4)]], device const half* scales [[buffer(5)]], device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD=24;
  threadgroup half xs[16*LD],ws[32*LD];
  const uint row0=group.y*16,col0=group.x*32,sr=(simd>>1)*8,sc=(simd&1)*16;
  const uint quad=lane>>2,fr=(quad&4)+((lane>>1)&3),fc=(quad&2)*2+(lane&1)*2;
  simdgroup_matrix<float,8,8> accum[2];
  for(uint j=0;j<2;++j) accum[j].thread_elements()[0]=accum[j].thread_elements()[1]=0;
  for(uint start=0;start<a.k;start+=16) {
    for(uint i=tid;i<16*16;i+=128) {
      const uint r=row0+i/16,k=start+i%16;
      xs[i/16*LD+i%16]=r<a.m&&k<a.k?input[ulong(r)*a.k+k]:half(0);
    }
    for(uint i=tid;i<32*16;i+=128) {
      const uint c=col0+i/16,k=start+i%16;
      ws[i/16*LD+i%16]=c<a.n&&k<a.k?awq_weight(weight,scales,zeros,c,k,a.n,a.k,a.group_size,a.scale_stride,a.zero_stride,a.gemv_layout):half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint ki=0;ki<2;++ki) {
      simdgroup_matrix<float,8,8> af;
      af.thread_elements()[0]=float(xs[(sr+fr)*LD+ki*8+fc]);
      af.thread_elements()[1]=float(xs[(sr+fr)*LD+ki*8+fc+1]);
      for(uint j=0;j<2;++j) {
        simdgroup_matrix<float,8,8> bf;
        const uint c=sc+j*8+fc,r=ki*8+fr;
        bf.thread_elements()[0]=float(ws[c*LD+r]);
        bf.thread_elements()[1]=float(ws[(c+1)*LD+r]);
        simdgroup_multiply_accumulate(accum[j],af,bf,accum[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint row=row0+sr+fr;
  for(uint j=0;j<2;++j) for(uint el=0;el<2;++el) {
    const uint col=col0+sc+j*8+fc+el;
    if(row<a.m&&col<a.n) output[ulong(row)*a.n+col]=half(accum[j].thread_elements()[el]);
  }
}
kernel void gemv_awq_f32(device const float* input [[buffer(0)]],
    device const uint* weight [[buffer(1)]], device const half* bias [[buffer(2)]],
    device float* output [[buffer(3)]], constant AwqArgs& a [[buffer(4)]],
    device const half* scales [[buffer(5)]], device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  const uint row=group.y, col=(group.x*4+simd)*4;
  float sums[4]={0,0,0,0};
  for(uint k=lane;k<a.k;k+=32) {
    const float x=float(input[ulong(row)*a.k+k]);
    for(uint j=0;j<4;++j) if(col+j<a.n)
      sums[j]=fma(x,float(awq_weight(weight,scales,zeros,col+j,k,a.n,a.k,a.group_size,a.scale_stride,a.zero_stride,a.gemv_layout)),sums[j]);
  }
  for(uint j=0;j<4;++j) {
    const float sum=simd_sum(sums[j]);
    if(lane==0&&col+j<a.n) output[ulong(row)*a.n+col+j]=sum;
  }
}
kernel void gemm_awq_f32(
    device const float* input [[buffer(0)]], device const uint* weight [[buffer(1)]],
    device const half* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant AwqArgs& a [[buffer(4)]], device const half* scales [[buffer(5)]], device const uint* zeros [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  constexpr uint LD=24;
  threadgroup float xs[16*LD];
  threadgroup half ws[32*LD];
  const uint row0=group.y*16,col0=group.x*32,sr=(simd>>1)*8,sc=(simd&1)*16;
  const uint quad=lane>>2,fr=(quad&4)+((lane>>1)&3),fc=(quad&2)*2+(lane&1)*2;
  simdgroup_matrix<float,8,8> accum[2];
  for(uint j=0;j<2;++j) accum[j].thread_elements()[0]=accum[j].thread_elements()[1]=0;
  for(uint start=0;start<a.k;start+=16) {
    for(uint i=tid;i<16*16;i+=128) {
      const uint r=row0+i/16,k=start+i%16;
      xs[i/16*LD+i%16]=r<a.m&&k<a.k?input[ulong(r)*a.k+k]:half(0);
    }
    for(uint i=tid;i<32*16;i+=128) {
      const uint c=col0+i/16,k=start+i%16;
      ws[i/16*LD+i%16]=c<a.n&&k<a.k?awq_weight(weight,scales,zeros,c,k,a.n,a.k,a.group_size,a.scale_stride,a.zero_stride,a.gemv_layout):half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint ki=0;ki<2;++ki) {
      simdgroup_matrix<float,8,8> af;
      af.thread_elements()[0]=float(xs[(sr+fr)*LD+ki*8+fc]);
      af.thread_elements()[1]=float(xs[(sr+fr)*LD+ki*8+fc+1]);
      for(uint j=0;j<2;++j) {
        simdgroup_matrix<float,8,8> bf;
        const uint c=sc+j*8+fc,r=ki*8+fr;
        bf.thread_elements()[0]=float(ws[c*LD+r]);
        bf.thread_elements()[1]=float(ws[(c+1)*LD+r]);
        simdgroup_multiply_accumulate(accum[j],af,bf,accum[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint row=row0+sr+fr;
  for(uint j=0;j<2;++j) for(uint el=0;el<2;++el) {
    const uint col=col0+sc+j*8+fc+el;
    if(row<a.m&&col<a.n) output[ulong(row)*a.n+col]=accum[j].thread_elements()[el];
  }
}
)METAL"
