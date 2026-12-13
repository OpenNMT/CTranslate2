// Tiled BHTD attention. Score, online softmax and output accumulators are FP32.
R"METAL(
struct TiledAttentionArgs {
  uint queries, keys, depth, has_lengths;
  float scale;
};
template<uint D, typename T>
inline void tiled_attention_tile(
    device const T* queries, device const T* keys, device const T* values,
    device const int* lengths, device T* output, constant TiledAttentionArgs& a,
    uint2 group, uint tid, uint lane, uint simd,
    threadgroup float* qt, threadgroup float* kt, threadgroup float* probabilities,
    threadgroup float* maxima, threadgroup float* denominators, threadgroup float* corrections,
    threadgroup uint* limits) {
  constexpr uint BQ = 32, BK = 32, LD = 20;
  const uint batch = group.y, query_start = group.x*BQ;
  const uint quad = lane>>2, fr = (quad&4)+((lane>>1)&3), fc = (quad&2)*2+(lane&1)*2;
  if (tid < BQ) {
    const uint q = query_start+tid;
    uint last = a.keys;
    if (q >= a.queries) last = 0;
    else if (a.has_lengths) {
      const ulong index = ulong(batch)*a.queries+q;
      last = uint(clamp(lengths[index], 0, int(a.keys)));
    }
    limits[tid] = last;
    maxima[tid] = -INFINITY; denominators[tid] = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint last = simd_max(limits[lane]);
  simdgroup_matrix<float,8,8> accum[D/8];
  #pragma clang loop unroll(full)
  for (uint j = 0; j < D/8; ++j)
    accum[j].thread_elements()[0] = accum[j].thread_elements()[1] = 0;
  for (uint base = 0; base < last; base += BK) {
    simdgroup_matrix<float,8,8> scores[4];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j)
      scores[j].thread_elements()[0] = scores[j].thread_elements()[1] = 0;
    for (uint start = 0; start < a.depth; start += 16) {
      for (uint i = tid; i < BQ*16; i += 128) {
        const uint row = i/16, d = start+i%16;
        const uint q = query_start+row, key = base+row;
        qt[row*LD+i%16] = q < a.queries && d < a.depth
          ? float(queries[(ulong(batch)*a.queries+q)*a.depth+d]) : 0;
        kt[row*LD+i%16] = key < last && d < a.depth
          ? float(keys[(ulong(batch)*a.keys+key)*a.depth+d]) : 0;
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
        probabilities[r*BK+c] = key < limits[r]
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
        const ulong at = (ulong(batch)*a.keys+key)*a.depth+col;
        bf.thread_elements()[0] = key < last && col < a.depth
          ? float(values[at]) : 0;
        bf.thread_elements()[1] = key < last && col+1 < a.depth
          ? float(values[at+1]) : 0;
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
        const ulong at = (ulong(batch)*a.queries+query)*a.depth+col;
        const float value = denominator > 0 ? accum[j].thread_elements()[el]/denominator : 0;
        output[at] = T(value);
      }
    }
  }
}
#define TILED_ATTENTION_ENTRY(NAME, DEPTH, TYPE) \
kernel void NAME( \
    device const TYPE* q [[buffer(0)]], device const TYPE* k [[buffer(1)]], \
    device const TYPE* v [[buffer(2)]], device const int* lengths [[buffer(3)]], \
    device TYPE* out [[buffer(4)]], constant TiledAttentionArgs& a [[buffer(5)]], \
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) { \
  threadgroup float qt[32*20], kt[32*20], p[32*32]; \
  threadgroup float maxima[32], denominators[32], corrections[32]; \
  threadgroup uint limits[32]; \
  tiled_attention_tile<DEPTH, TYPE>(q,k,v,lengths,out,a,group,tid,lane,simd, \
                           qt,kt,p,maxima,denominators,corrections,limits); \
}
TILED_ATTENTION_ENTRY(tiled_attention_f32_64, 64, float)
TILED_ATTENTION_ENTRY(tiled_attention_f32_128, 128, float)
TILED_ATTENTION_ENTRY(tiled_attention_f16_64, 64, half)
TILED_ATTENTION_ENTRY(tiled_attention_f16_128, 128, half)
)METAL"
