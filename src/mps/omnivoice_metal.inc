R"METAL(
struct AudioEmbeddingArgs {
  ulong size, books, time, depth, vocab;
};

#define AUDIO_EMBEDDING_KERNEL(NAME, TYPE, LOAD, STORE)                                 \
kernel void NAME(device const int* ids [[buffer(0)]],                                 \
                 device const int* mask [[buffer(1)]],                                \
                 device const TYPE* text [[buffer(2)]],                               \
                 device const TYPE* audio [[buffer(3)]],                              \
                 device TYPE* output [[buffer(4)]],                                   \
                 constant AudioEmbeddingArgs& args [[buffer(5)]],                      \
                 uint gid [[thread_position_in_grid]]) {                              \
  const ulong i = ulong(gid);                                                         \
  if (i >= args.size) return;                                                         \
  const ulong row = i / args.depth, d = i % args.depth;                                \
  const ulong b = row / args.time, t = row % args.time;                                \
  float value = 0.f;                                                                  \
  if (!mask[row])                                                                     \
    value = LOAD(text, ulong(ids[b * args.books * args.time + t]) * args.depth + d);   \
  else                                                                               \
    for (ulong c = 0; c < args.books; ++c)                                             \
      value += LOAD(audio, (c * args.vocab                                            \
        + ulong(ids[(b * args.books + c) * args.time + t])) * args.depth + d);          \
  STORE(output, i, value);                                                            \
}

AUDIO_EMBEDDING_KERNEL(audio_embedding_f32, float, load_value<float>, store_value<float>)
AUDIO_EMBEDDING_KERNEL(audio_embedding_f16, half, load_value<half>, store_value<half>)
AUDIO_EMBEDDING_KERNEL(audio_embedding_bf16, ushort, load_value_bf16, store_value_bf16)

struct OmniCodecArgs { ulong size, channels, time, kernel_size, stride, padding, dilation, start, count, has_bias; };

template<typename Index>
inline void omni_snake_impl(device const float* x, device const float* alpha,
                            device float* y, constant OmniCodecArgs& a, uint gid) {
  const Index i = gid;
  if (i >= a.size) return;
  const float coefficient = alpha[(i / Index(a.time)) % Index(a.channels)];
  const float s = sin(coefficient * x[i]);
  y[i] = x[i] + (s * s) / (coefficient + 1e-9f);
}

template<typename Index>
inline void omni_conv_pack_impl(device const float* x, device float* y,
                                constant OmniCodecArgs& a, uint gid) {
  const Index i = gid;
  if (i < a.size) y[i] = x[ulong(i / Index(a.count)) * a.time + a.start + i % Index(a.count)];
}

template<typename Index>
inline void omni_col2im_impl(device const float* columns, device const float* bias,
                             device float* y, constant OmniCodecArgs& a, uint gid) {
  const Index i = gid;
  if (i >= a.size) return;
  const Index c = i / Index(a.time), pos = i % Index(a.time);
  float sum = a.start ? y[i] : (a.has_bias ? bias[c] : 0.f);
  for (ulong k = 0; k < a.kernel_size; ++k) {
    const long source = long(pos) + long(a.padding) - long(k * a.dilation);
    if (source < 0 || Index(source) % Index(a.stride)) continue;
    const long t = long(Index(source) / Index(a.stride)) - long(a.start);
    if (t >= 0 && ulong(t) < a.count) sum += columns[(c * a.kernel_size + k) * a.count + ulong(t)];
  }
  y[i] = sum;
}

#define OMNI_CODEC_ENTRY(SUFFIX, INDEX) \
kernel void omni_snake##SUFFIX(device const float* x [[buffer(0)]], \
    device const float* alpha [[buffer(1)]], device float* y [[buffer(2)]], \
    constant OmniCodecArgs& a [[buffer(3)]], uint gid [[thread_position_in_grid]]) { \
  omni_snake_impl<INDEX>(x, alpha, y, a, gid); \
} \
kernel void omni_conv_pack##SUFFIX(device const float* x [[buffer(0)]], \
    device float* y [[buffer(1)]], constant OmniCodecArgs& a [[buffer(2)]], \
    uint gid [[thread_position_in_grid]]) { omni_conv_pack_impl<INDEX>(x,y,a,gid); } \
kernel void omni_col2im##SUFFIX(device const float* x [[buffer(0)]], \
    device const float* bias [[buffer(1)]], device float* y [[buffer(2)]], \
    constant OmniCodecArgs& a [[buffer(3)]], uint gid [[thread_position_in_grid]]) { \
  omni_col2im_impl<INDEX>(x,bias,y,a,gid); \
}
OMNI_CODEC_ENTRY(, ulong)
OMNI_CODEC_ENTRY(_u32, uint)

struct OmniUnmaskArgs {
  ulong batch, books, time, vocab, depth;
  int mask_id;
  float guidance, penalty, temperature;
  uint seed, step, sort_width, sort_stride;
};

float omni_gumbel(uint seed, uint step, uint position) {
  uint x = seed ^ (step * 0x9e3779b9u) ^ (position * 0x85ebca6bu);
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  const float u = (float(x >> 8) + 0.5f) * (1.f / 16777216.f);
  return -log(-log(u + 1e-10f) + 1e-10f);
}

kernel void omni_predict(device const float* logits [[buffer(0)]],
                         device const int* meta [[buffer(1)]],
                         device const int* ids [[buffer(2)]],
                         device float* scores [[buffer(3)]],
                         device int* predictions [[buffer(4)]],
                         device int* order [[buffer(5)]],
                         device atomic_int* invalid_logits [[buffer(6)]],
                         constant OmniUnmaskArgs& a [[buffer(7)]],
                         uint gid [[thread_position_in_grid]]) {
  const ulong row = gid;
  if (row >= a.batch * a.depth) return;
  const ulong b = row / a.depth, p = row % a.depth, length = meta[b * 3 + 1];
  scores[row] = -INFINITY;
  predictions[row] = 0;
  order[row] = int(p);
  if (p >= a.books * length) return;
  const ulong c = p / length, t = p % length;
  const ulong cond = (b * a.books + c) * a.time + ulong(meta[b * 3]) + t;
  const ulong uncond = ((b + a.batch) * a.books + c) * a.time + t;
  float maximum = -INFINITY, best = -INFINITY;
  int prediction = 0;
  for (ulong v = 0; v < a.vocab; ++v) {
    const float cv = logits[cond * a.vocab + v], uv = logits[uncond * a.vocab + v];
    const float value = a.guidance == 0 ? cv : cv + a.guidance * (cv - uv);
    if (!isfinite(value)) {
      predictions[row] = a.mask_id;
      atomic_store_explicit(invalid_logits, 1, memory_order_relaxed);
      return;
    }
    maximum = max(maximum, value);
    if (v != ulong(a.mask_id) && value > best) { best = value; prediction = int(v); }
  }
  float sum = 0.f;
  for (ulong v = 0; v < a.vocab; ++v) {
    const float cv = logits[cond * a.vocab + v], uv = logits[uncond * a.vocab + v];
    sum += exp((a.guidance == 0 ? cv : cv + a.guidance * (cv - uv)) - maximum);
  }
  predictions[row] = prediction;
  float score = best - maximum - log(sum) - float(c) * a.penalty;
  if (a.temperature > 0.f)
    score = score / a.temperature
      + omni_gumbel(a.seed, a.step, uint(b * a.books * a.time + c * a.time + t));
  if (ids[cond] == a.mask_id) scores[row] = score;
}

kernel void omni_predict_simd(device const float* logits [[buffer(0)]],
                         device const int* meta [[buffer(1)]],
                         device const int* ids [[buffer(2)]],
                         device float* scores [[buffer(3)]],
                         device int* predictions [[buffer(4)]],
                         device int* order [[buffer(5)]],
                         device atomic_int* invalid_logits [[buffer(6)]],
                         constant OmniUnmaskArgs& a [[buffer(7)]],
                         uint gid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
  const ulong row = ulong(gid) / 32;
  if (row >= a.batch * a.depth) return;
  const ulong b = row / a.depth, p = row % a.depth, length = meta[b * 3 + 1];
  if (lane == 0) {
    scores[row] = -INFINITY; predictions[row] = 0; order[row] = int(p);
  }
  if (p >= a.books * length) return;
  const ulong c = p / length, t = p % length;
  const ulong cond = (b * a.books + c) * a.time + ulong(meta[b * 3]) + t;
  const ulong uncond = ((b + a.batch) * a.books + c) * a.time + t;
  float maximum = -INFINITY, best = -INFINITY;
  int prediction = INT_MAX;
  bool invalid = false;
  for (ulong v = lane; v < a.vocab; v += 32) {
    const float cv = logits[cond * a.vocab + v], uv = logits[uncond * a.vocab + v];
    const float value = a.guidance == 0 ? cv : cv + a.guidance * (cv - uv);
    invalid |= !isfinite(value);
    maximum = max(maximum, value);
    if (v != ulong(a.mask_id) && value > best) { best = value; prediction = int(v); }
  }
  if (simd_any(invalid)) {
    if (lane == 0) {
      predictions[row] = a.mask_id;
      atomic_store_explicit(invalid_logits, 1, memory_order_relaxed);
    }
    return;
  }
  maximum = simd_max(maximum);
  const float global_best = simd_max(best);
  prediction = simd_min(best == global_best ? prediction : INT_MAX);
  best = global_best;
  float sum = 0.f;
  for (ulong v = lane; v < a.vocab; v += 32) {
    const float cv = logits[cond * a.vocab + v], uv = logits[uncond * a.vocab + v];
    sum += exp((a.guidance == 0 ? cv : cv + a.guidance * (cv - uv)) - maximum);
  }
  sum = simd_sum(sum);
  if (lane != 0) return;
  predictions[row] = prediction;
  float score = best - maximum - log(sum) - float(c) * a.penalty;
  if (a.temperature > 0.f)
    score = score / a.temperature
      + omni_gumbel(a.seed, a.step, uint(b * a.books * a.time + c * a.time + t));
  if (ids[cond] == a.mask_id) scores[row] = score;
}

kernel void omni_sort(device float* scores [[buffer(0)]],
                      device int* order [[buffer(1)]],
                      constant OmniUnmaskArgs& a [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  const ulong row = gid;
  if (row >= a.batch * a.depth) return;
  const ulong p = row % a.depth, other = p ^ a.sort_stride;
  if (other <= p) return;
  const ulong j = row - p + other;
  const float x = scores[row], y = scores[j];
  const int ix = order[row], iy = order[j];
  const bool greater = x > y || (x == y && ix < iy);
  const bool descending = (p & a.sort_width) == 0;
  if (greater != descending) {
    scores[row] = y; scores[j] = x;
    order[row] = iy; order[j] = ix;
  }
}

// One item fits in threadgroup memory for normal TTS durations. Keep the
// global-memory implementation for larger requests or smaller device limits.
kernel void omni_sort_shared(device const float* input_scores [[buffer(0)]],
                             device int* output_order [[buffer(1)]],
                             constant OmniUnmaskArgs& a [[buffer(2)]],
                             threadgroup float* scores [[threadgroup(0)]],
                             threadgroup int* order [[threadgroup(1)]],
                             uint group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint nt [[threads_per_threadgroup]]) {
  const ulong offset = ulong(group) * a.depth;
  for (ulong p = tid; p < a.depth; p += nt) {
    scores[p] = input_scores[offset+p]; order[p] = output_order[offset+p];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (ulong width = 2; width <= a.depth; width *= 2)
    for (ulong stride = width/2; stride; stride /= 2) {
      for (ulong p = tid; p < a.depth; p += nt) {
        const ulong j = p ^ stride;
        if (j > p) {
          const float x = scores[p], y = scores[j];
          const int ix = order[p], iy = order[j];
          const bool greater = x > y || (x == y && ix < iy);
          if (greater != ((p & width) == 0)) {
            scores[p] = y; scores[j] = x; order[p] = iy; order[j] = ix;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  for (ulong p = tid; p < a.depth; p += nt) output_order[offset+p] = order[p];
}

kernel void omni_update(device const int* meta [[buffer(0)]],
                        device const int* order [[buffer(1)]],
                        device const int* predictions [[buffer(2)]],
                        device int* ids [[buffer(3)]],
                        constant OmniUnmaskArgs& a [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
  const ulong row = gid;
  if (row >= a.batch * a.depth) return;
  const ulong b = row / a.depth, rank = row % a.depth;
  if (rank >= ulong(meta[b * 3 + 2])) return;
  const ulong p = order[row], length = meta[b * 3 + 1];
  const ulong c = p / length, t = p % length;
  const int value = predictions[b * a.depth + p];
  ids[(b * a.books + c) * a.time + ulong(meta[b * 3]) + t] = value;
  ids[((b + a.batch) * a.books + c) * a.time + t] = value;
}
)METAL"
