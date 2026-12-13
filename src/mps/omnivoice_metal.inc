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

kernel void omni_snake(device const float* x [[buffer(0)]],
                       device const float* alpha [[buffer(1)]],
                       device float* y [[buffer(2)]],
                       constant OmniCodecArgs& a [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  const ulong i = gid;
  if (i >= a.size) return;
  const float coefficient = alpha[(i / a.time) % a.channels];
  const float s = sin(coefficient * x[i]);
  y[i] = x[i] + (s * s) / (coefficient + 1e-9f);
}

kernel void omni_conv_pack(device const float* x [[buffer(0)]],
                           device float* y [[buffer(1)]],
                           constant OmniCodecArgs& a [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
  const ulong i = gid;
  if (i < a.size) y[i] = x[(i / a.count) * a.time + a.start + i % a.count];
}

kernel void omni_col2im(device const float* columns [[buffer(0)]],
                        device const float* bias [[buffer(1)]],
                        device float* y [[buffer(2)]],
                        constant OmniCodecArgs& a [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  const ulong i = gid;
  if (i >= a.size) return;
  const ulong c = i / a.time, pos = i % a.time;
  float sum = a.start ? y[i] : (a.has_bias ? bias[c] : 0.f);
  for (ulong k = 0; k < a.kernel_size; ++k) {
    const long source = long(pos + a.padding) - long(k * a.dilation);
    if (source < 0 || ulong(source) % a.stride) continue;
    const long t = source / long(a.stride) - long(a.start);
    if (t >= 0 && ulong(t) < a.count) sum += columns[(c * a.kernel_size + k) * a.count + ulong(t)];
  }
  y[i] = sum;
}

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
