// Compact BTHD tiled prefill. All score/softmax/output accumulators are FP32.
R"METAL(
struct FlashPrefillArgs {
  uint queries, keys, capacity, heads, kv_heads, depth;
  uint offset, window, causal, has_lengths, interleaved_lengths, bf16, cache_bits;
  float scale;
};
// Four independent online-softmax rows per threadgroup. This path uses SIMD
// reductions but no SIMD-group matrix operations, including on virtual Metal.
template<bool QUANTIZED>
inline void flash_prefill_portable_impl(
    device const ushort* queries, device const ushort* keys,
    device const ushort* values, device const int* lengths,
    device ushort* output, constant FlashPrefillArgs& a,
    uint2 group, uint lane, uint simd) {
  const uint query = group.x * 4 + simd;
  if (query >= a.queries) return; // Uniform within this SIMD group.
  const uint batch = group.y / a.heads, head = group.y % a.heads;
  const uint kvhead = head / (a.heads / a.kv_heads);
  const uint position = a.offset + query;
  const ulong qbase = ((ulong(batch)*a.queries+query)*a.heads+head)*a.depth;
  uint last = a.keys;
  if (a.has_lengths) {
    const ulong index = a.interleaved_lengths
      ? (ulong(batch)*a.queries+query)*a.heads+head
      : (ulong(batch)*a.heads+head)*a.queries+query;
    last = uint(clamp(lengths[index], 0, int(a.keys)));
  }
  if (a.causal) last = min(last, position+1);
  const uint first = a.window && position+1 > a.window ? position+1-a.window : 0;
  float maximum = -INFINITY, denominator = 0;
  float accum[8] = {0,0,0,0,0,0,0,0};
  for (uint base = first / 32 * 32; base < last; base += 32) {
    const uint token = base + lane;
    const bool valid = token >= first && token < last;
    float score = 0;
    if (valid)
      for (uint d = 0; d < a.depth; ++d)
        score = fma(attention_value(queries[qbase+d], a.bf16),
                    kv_cache_value<QUANTIZED>(keys,
                      (ulong(batch)*a.capacity+token)*a.kv_heads+kvhead,
                      d,a.depth,a.cache_bits,a.bf16),score);
    score = valid ? score*a.scale : -INFINITY;
    const float next_maximum = max(maximum, simd_max(score));
    const float correction = denominator > 0 ? exp(maximum-next_maximum) : 0;
    const float probability = valid ? exp(score-next_maximum) : 0;
    denominator = denominator*correction + simd_sum(probability);
    for (uint i = 0; i < 8; ++i) accum[i] *= correction;
    for (uint j = 0; j < 32; ++j) {
      const float p = simd_broadcast(probability, j);
      if (base+j >= first && base+j < last)
        for (uint i = 0; i < 8; ++i) {
          const uint d = lane+i*32;
          if (d < a.depth)
            accum[i] = fma(p, kv_cache_value<QUANTIZED>(values,
              (ulong(batch)*a.capacity+base+j)*a.kv_heads+kvhead,
              d,a.depth,a.cache_bits,a.bf16),accum[i]);
        }
    }
    maximum = next_maximum;
  }
  for (uint i = 0; i < 8; ++i) {
    const uint d = lane+i*32;
    if (d < a.depth) {
      const float value = denominator > 0 ? accum[i]/denominator : 0;
      if (a.bf16) store_value_bf16(output,qbase+d,value);
      else output[qbase+d] = as_type<ushort>(half(value));
    }
  }
}
#define PORTABLE_PREFILL(NAME, QUANTIZED) \
kernel void NAME(device const ushort* q [[buffer(0)]], \
                 device const ushort* k [[buffer(1)]], \
                 device const ushort* v [[buffer(2)]], \
                 device const int* lengths [[buffer(3)]], \
                 device ushort* output [[buffer(4)]], \
                 constant FlashPrefillArgs& a [[buffer(5)]], \
                 uint2 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint simd [[simdgroup_index_in_threadgroup]]) { \
  flash_prefill_portable_impl<QUANTIZED>(q,k,v,lengths,output,a,group,lane,simd); \
}
PORTABLE_PREFILL(flash_prefill_portable, false)
PORTABLE_PREFILL(flash_prefill_portable_quantized, true)
#undef PORTABLE_PREFILL

template<uint D, bool QUANTIZED = false>
inline void flash_prefill_tile(
    device const ushort* queries, device const ushort* keys, device const ushort* values,
    device const int* lengths, device ushort* output, constant FlashPrefillArgs& a,
    uint2 group, uint tid, uint lane, uint simd,
    threadgroup float* qt, threadgroup float* kt, threadgroup float* probabilities,
    threadgroup float* maxima, threadgroup float* denominators, threadgroup float* corrections,
    threadgroup uint* limits, threadgroup uint* starts) {
  constexpr uint BQ = 32, BK = 32, LD = 20;
  const uint batch = group.y/a.heads, head = group.y%a.heads;
  const uint kvhead = head/(a.heads/a.kv_heads), query_start = group.x*BQ;
  const uint quad = lane>>2, fr = (quad&4)+((lane>>1)&3), fc = (quad&2)*2+(lane&1)*2;
  if (tid < BQ) {
    const uint q = query_start+tid, position = a.offset+q;
    uint last = a.keys;
    if (q >= a.queries) last = 0;
    else if (a.has_lengths) {
      const ulong index = a.interleaved_lengths
        ? (ulong(batch)*a.queries+q)*a.heads+head : (ulong(batch)*a.heads+head)*a.queries+q;
      last = uint(clamp(lengths[index], 0, int(a.keys)));
    }
    if (a.causal) last = min(last, position+1);
    limits[tid] = last;
    starts[tid] = q < a.queries ? (a.window && position+1 > a.window ? position+1-a.window : 0) : 0xffffffffu;
    maxima[tid] = -INFINITY; denominators[tid] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint last = simd_max(limits[lane]);
  const uint first = simd_min(starts[lane]);
  simdgroup_matrix<float,8,8> accum[D/8];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < D/8; ++j)
    accum[j].thread_elements()[0] = accum[j].thread_elements()[1] = 0;
  for (uint base = first/BK*BK; base < last; base += BK) {
    simdgroup_matrix<float,8,8> scores[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      scores[j].thread_elements()[0] = scores[j].thread_elements()[1] = 0;
    for (uint start = 0; start < a.depth; start += 16) {
      for (uint i = tid; i < BQ*16; i += 128) {
        const uint row = i/16, d = start+i%16;
        const uint q = query_start+row, key = base+row;
        qt[row*LD+i%16] = q < a.queries && d < a.depth
          ? attention_value(queries[((ulong(batch)*a.queries+q)*a.heads+head)*a.depth+d], a.bf16) : 0;
        kt[row*LD+i%16] = key >= first && key < last && d < a.depth
          ? kv_cache_value<QUANTIZED>(keys,(ulong(batch)*a.capacity+key)*a.kv_heads+kvhead,d,a.depth,a.cache_bits,a.bf16) : 0;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      #pragma clang loop unroll(full)
      for (uint ki = 0; ki < 2; ++ki) {
        simdgroup_matrix<float,8,8> af;
        af.thread_elements()[0] = qt[(simd*8+fr)*LD+ki*8+fc];
        af.thread_elements()[1] = qt[(simd*8+fr)*LD+ki*8+fc+1];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
          simdgroup_matrix<float,8,8> bf;
          bf.thread_elements()[0] = kt[(j*8+fc)*LD+ki*8+fr];
          bf.thread_elements()[1] = kt[(j*8+fc+1)*LD+ki*8+fr];
          simdgroup_multiply_accumulate(scores[j], af, bf, scores[j]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint r = simd*8+fr;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
      #pragma clang loop unroll(full)
      for (uint el = 0; el < 2; ++el) {
        const uint c = j*8+fc+el, key = base+c;
        probabilities[r*BK+c] = key >= starts[r] && key < limits[r]
          ? scores[j].thread_elements()[el]*a.scale : -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Four adjacent lanes own a row; max and sum stay in that subgroup.
    const uint row = tid/4, sub = tid%4;
    float m = -INFINITY;
    for (uint c = sub; c < BK; c += 4) m = max(m, probabilities[row*BK+c]);
    m = max(m, simd_shuffle_xor(m, 1)); m = max(m, simd_shuffle_xor(m, 2));
    const float next = max(maxima[row], m);
    const float correction = maxima[row] == -INFINITY ? 0 : exp(maxima[row]-next);
    float sum = 0;
    for (uint c = sub; c < BK; c += 4) {
      const float score = probabilities[row*BK+c];
      const float p = score == -INFINITY ? 0 : exp(score-next);
      probabilities[row*BK+c] = p; sum += p;
    }
    sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sub == 0) {
      maxima[row] = next;
      denominators[row] = denominators[row]*correction+sum;
      corrections[row] = correction;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint j = 0; j < D/8; ++j) {
      accum[j].thread_elements()[0] *= corrections[r];
      accum[j].thread_elements()[1] *= corrections[r];
    }
    #pragma clang loop unroll(full)
    for (uint ki = 0; ki < 4; ++ki) {
      simdgroup_matrix<float,8,8> af;
      af.thread_elements()[0] = probabilities[r*BK+ki*8+fc];
      af.thread_elements()[1] = probabilities[r*BK+ki*8+fc+1];
      const uint key = base+ki*8+fr;
      #pragma clang loop unroll(full)
      for (uint j = 0; j < D/8; ++j) {
        simdgroup_matrix<float,8,8> bf;
        const uint col = j*8+fc;
        const ulong cache_row = (ulong(batch)*a.capacity+key)*a.kv_heads+kvhead;
        bf.thread_elements()[0] = key >= first && key < last && col < a.depth
          ? kv_cache_value<QUANTIZED>(values,cache_row,col,a.depth,a.cache_bits,a.bf16) : 0;
        bf.thread_elements()[1] = key >= first && key < last && col+1 < a.depth
          ? kv_cache_value<QUANTIZED>(values,cache_row,col+1,a.depth,a.cache_bits,a.bf16) : 0;
        simdgroup_multiply_accumulate(accum[j], af, bf, accum[j]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint row = simd*8+fr, query = query_start+row;
  if (query >= a.queries) return;
  const float denominator = denominators[row];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < D/8; ++j) {
    #pragma clang loop unroll(full)
    for (uint el = 0; el < 2; ++el) {
      const uint col = j*8+fc+el;
      if (col < a.depth) {
        const ulong at = ((ulong(batch)*a.queries+query)*a.heads+head)*a.depth+col;
        const float value = denominator > 0 ? accum[j].thread_elements()[el]/denominator : 0;
        if (a.bf16) store_value_bf16(output, at, value);
        else output[at] = as_type<ushort>(half(value));
      }
    }
  }
}
#define FLASH_PREFILL_ENTRY(NAME, DEPTH, QUANTIZED) \
kernel void NAME( \
    device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]], \
    device const ushort* v [[buffer(2)]], device const int* lengths [[buffer(3)]], \
    device ushort* out [[buffer(4)]], constant FlashPrefillArgs& a [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) { \
  threadgroup float qt[32*20], kt[32*20], p[32*32]; \
  threadgroup float maxima[32], denominators[32], corrections[32]; \
  threadgroup uint limits[32], starts[32]; \
  flash_prefill_tile<DEPTH,QUANTIZED>(q,k,v,lengths,out,a,group,tid,lane,simd, \
                           qt,kt,p,maxima,denominators,corrections,limits,starts); \
}
FLASH_PREFILL_ENTRY(flash_prefill_64,64,false)
FLASH_PREFILL_ENTRY(flash_prefill_quantized_64,64,true)
FLASH_PREFILL_ENTRY(flash_prefill_128,128,false)
FLASH_PREFILL_ENTRY(flash_prefill_quantized_128,128,true)
FLASH_PREFILL_ENTRY(flash_prefill_256,256,false)
FLASH_PREFILL_ENTRY(flash_prefill_quantized_256,256,true)
// FP16, depth 64, non-causal prefill without lengths, window or cache
// quantization (Whisper encoder self-attention). Each SIMD group keeps its 8 query rows in
// registers, pre-scaled once; K and V blocks of 32 keys are staged as half in
// threadgroup memory with vector loads and shared by the four SIMD groups.
// Scores, softmax statistics and probabilities stay in registers, so a block
// needs two barriers. Accumulators are FP32 as in flash_prefill_tile.
inline void flash_prefill_encoder_64_impl(
    device const ushort* q16, device const ushort* k16, device const ushort* v16,
    device ushort* out16, constant FlashPrefillArgs& a,
    uint2 group, uint tid, uint lane, uint simd,
    threadgroup half* ks, threadgroup half* vs) {
  constexpr uint D = 64, BQ = 32, BK = 32, LD = D+8, THREADS = 128;
  device const half* Q = (device const half*)q16;
  device const half* K = (device const half*)k16;
  device const half* V = (device const half*)v16;
  device half* O = (device half*)out16;
  const uint batch = group.y/a.heads, head = group.y%a.heads;
  const uint kvhead = head/(a.heads/a.kv_heads);
  const uint quad = lane>>2, fr = (quad&4)+((lane>>1)&3), fc = (quad&2)*2+(lane&1)*2;
  const uint row = group.x*BQ+simd*8+fr;
  const bool row_ok = row < a.queries;
  const float qscale = a.scale*1.4426950408889634f; // exp(x) = exp2(x*log2(e))
  const ulong qbase = ((ulong(batch)*a.queries+row)*a.heads+head)*D;
  simdgroup_matrix<float,8,8> qf[D/8], acc[D/8];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < D/8; ++j) {
    const half2 x = row_ok ? *(device const half2*)(Q+qbase+j*8+fc) : half2(0);
    qf[j].thread_elements()[0] = float(x.x)*qscale;
    qf[j].thread_elements()[1] = float(x.y)*qscale;
    acc[j].thread_elements()[0] = acc[j].thread_elements()[1] = 0;
  }
  float m = -INFINITY, l = 0;
  const ulong kvstride = ulong(a.kv_heads)*D;
  const ulong kvbase = (ulong(batch)*a.capacity*a.kv_heads+kvhead)*D;
  for (uint base = 0; base < a.keys; base += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < BK*(D/4); i += THREADS) {
      const uint r = i/(D/4), c = i%(D/4)*4, key = base+r;
      half4 kx = half4(0), vx = half4(0);
      if (key < a.keys) {
        kx = *(device const half4*)(K+kvbase+key*kvstride+c);
        vx = *(device const half4*)(V+kvbase+key*kvstride+c);
      }
      *(threadgroup half4*)(ks+r*LD+c) = kx;
      *(threadgroup half4*)(vs+r*LD+c) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float,8,8> s[BK/8];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < BK/8; ++j) {
      s[j].thread_elements()[0] = s[j].thread_elements()[1] = 0;
      #pragma clang loop unroll(full)
      for (uint d = 0; d < D/8; ++d) {
        simdgroup_matrix<float,8,8> kt; // rows: depth, columns: keys
        kt.thread_elements()[0] = float(ks[(j*8+fc)*LD+d*8+fr]);
        kt.thread_elements()[1] = float(ks[(j*8+fc+1)*LD+d*8+fr]);
        simdgroup_multiply_accumulate(s[j], qf[d], kt, s[j]);
      }
    }
    // Lanes holding the same row differ in bits 0 and 3.
    float bm = -INFINITY;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < BK/8; ++j)
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 2; ++e) {
        const float x = base+j*8+fc+e < a.keys ? s[j].thread_elements()[e] : -INFINITY;
        s[j].thread_elements()[e] = x;
        bm = max(bm, x);
      }
    bm = max(bm, simd_shuffle_xor(bm, 1));
    bm = max(bm, simd_shuffle_xor(bm, 8));
    const float mn = max(m, bm); // finite: every block has a valid key
    const float correction = exp2(m-mn);
    float rs = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < BK/8; ++j)
      #pragma clang loop unroll(full)
      for (uint e = 0; e < 2; ++e) {
        const float p = exp2(s[j].thread_elements()[e]-mn);
        s[j].thread_elements()[e] = p;
        rs += p;
      }
    rs += simd_shuffle_xor(rs, 1);
    rs += simd_shuffle_xor(rs, 8);
    l = l*correction+rs;
    m = mn;
    #pragma clang loop unroll(full)
    for (uint n = 0; n < D/8; ++n) {
      acc[n].thread_elements()[0] *= correction;
      acc[n].thread_elements()[1] *= correction;
    }
    #pragma clang loop unroll(full)
    for (uint j = 0; j < BK/8; ++j)
      #pragma clang loop unroll(full)
      for (uint n = 0; n < D/8; ++n) {
        simdgroup_matrix<float,8,8> vm; // rows: keys, columns: depth
        const half2 x = *(threadgroup const half2*)(vs+(j*8+fr)*LD+n*8+fc);
        vm.thread_elements()[0] = float(x.x);
        vm.thread_elements()[1] = float(x.y);
        simdgroup_multiply_accumulate(acc[n], s[j], vm, acc[n]);
      }
  }
  if (!row_ok) return;
  const float inv = 1/l;
  #pragma clang loop unroll(full)
  for (uint n = 0; n < D/8; ++n)
    *(device half2*)(O+qbase+n*8+fc) =
        half2(acc[n].thread_elements()[0]*inv, acc[n].thread_elements()[1]*inv);
}
kernel void flash_prefill_encoder_64(
    device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
    device const ushort* v [[buffer(2)]], device const int* lengths [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant FlashPrefillArgs& a [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup half ks[32*72], vs[32*72];
  flash_prefill_encoder_64_impl(q,k,v,out,a,group,tid,lane,simd,ks,vs);
}
)METAL"
