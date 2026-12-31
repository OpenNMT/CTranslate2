#ifdef __APPLE__
#ifdef CT2_WITH_MPS

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "mps/kernels.h"
#include "ops/storage_view_overlap.h"
#include "mps/moe.h"
#include "ctranslate2/profiler.h"
#include "mps/utils.h"
#include "ctranslate2/random.h"
#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace mps {
    namespace {

      static constexpr const char* kMetalSource = R"METAL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Each thread owns one channel and its history, oldest sample first.
kernel void causal_depthwise_conv1d(device const float* x [[buffer(0)]],
                                   device const float* weights [[buffer(1)]],
                                   device const float* bias [[buffer(2)]],
                                   device float* history [[buffer(3)]],
                                   device float* output [[buffer(4)]],
                                   constant ulong* args [[buffer(5)]],
                                   uint id [[thread_position_in_grid]]) {
  const ulong steps = args[0], channels = args[1], width = args[2], past = width - 1;
  const ulong c = id % channels, start = (id / channels) * steps * channels + c;
  const float offset = args[3] ? bias[c] : 0.f;
  const bool silu = args[4] != 0;
  weights += c * width;
  history += id * past;
  if (width == 4) {
    float a = history[0], b = history[1], d = history[2];
    for (ulong t = 0; t < steps; ++t) {
      const ulong i = start + t * channels;
      const float v = offset + a * weights[0] + b * weights[1] + d * weights[2] + x[i] * weights[3];
      output[i] = silu ? v / (1.f + exp(-v)) : v;
      a = b;
      b = d;
      d = x[i];
    }
    history[0] = a;
    history[1] = b;
    history[2] = d;
    return;
  }
  // Read the concatenation of history and input without materializing it.
  for (ulong t = 0; t < steps; ++t) {
    float v = offset;
    for (ulong j = 0; j < width; ++j) {
      const ulong i = t + j;
      v += weights[j] * (i < past ? history[i] : x[start + (i - past) * channels]);
    }
    output[start + t * channels] = silu ? v / (1.f + exp(-v)) : v;
  }
  for (ulong j = 0; j < past; ++j) {
    const ulong i = steps + j;
    history[j] = i < past ? history[i] : x[start + (i - past) * channels];
  }
}

kernel void gated_delta_gates(device float* a [[buffer(0)]],
                              device float* b [[buffer(1)]],
                              device const float* neg_exp_a_log [[buffer(2)]],
                              device const float* dt_bias [[buffer(3)]],
                              constant ulong& heads [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
  const ulong h = i % heads;
  const float x = a[i] + dt_bias[h];
  // Metal lacks log1p. Use its first two terms when adding 1 loses precision.
  const float z = exp(-abs(x));
  const float softplus = max(x, 0.f) + (z < 0.0004f ? z * (1.f - 0.5f * z) : log(1.f + z));
  a[i] = neg_exp_a_log[h] * softplus;
  b[i] = 1.f / (1.f + exp(-b[i]));
}

// As on CUDA, one thread owns a state column across all time steps. Keep
// common key widths private so prefill only reads and writes state once.
template <uint KeyDim>
kernel void gated_delta_net(device const float* q [[buffer(0)]],
                            device const float* k [[buffer(1)]],
                            device const float* v [[buffer(2)]],
                            device const float* log_decay [[buffer(3)]],
                            device const float* beta [[buffer(4)]],
                            device float* state [[buffer(5)]],
                            device float* output [[buffer(6)]],
                            constant ulong* args [[buffer(7)]],
                            uint id [[thread_position_in_grid]]) {
  const ulong steps = args[0], heads = args[1], group = heads / args[2];
  const ulong kd = KeyDim ? KeyDim : args[3], vd = args[4];
  const ulong bh = id / vd, col = id % vd;
  state += bh * kd * vd + col;
  float memory[KeyDim ? KeyDim : 1];
  if (KeyDim)
    for (ulong i = 0; i < kd; ++i)
      memory[i] = state[i * vd];
  const float scale = rsqrt(float(kd));
  for (ulong t = 0; t < steps; ++t) {
    const ulong row = (bh / heads * steps + t) * heads + bh % heads;
    const ulong key = row / group * kd;
    const float decay = exp(log_decay[row]);
    float prediction = 0.f;
    for (ulong i = 0; i < kd; ++i) {
      const float cell = (KeyDim ? memory[i] : state[i * vd]) * decay;
      if (KeyDim)
        memory[i] = cell;
      prediction += k[key + i] * cell;
    }
    const float residual = beta[row] * (v[row * vd + col] - prediction);
    float value = 0.f;
    for (ulong i = 0; i < kd; ++i) {
      const float cell = (KeyDim ? memory[i] : state[i * vd] * decay) + k[key + i] * residual;
      if (KeyDim)
        memory[i] = cell;
      else
        state[i * vd] = cell;
      value += q[key + i] * scale * cell;
    }
    output[row * vd + col] = value;
  }
  if (KeyDim)
    for (ulong i = 0; i < kd; ++i)
      state[i * vd] = memory[i];
}

#define INSTANTIATE_DELTA(D) \
  template [[host_name("gated_delta_net_" #D)]] kernel void gated_delta_net<D>( \
    device const float*, device const float*, device const float*, device const float*, \
    device const float*, device float*, device float*, constant ulong*, uint);
INSTANTIATE_DELTA(0)
INSTANTIATE_DELTA(64)
INSTANTIATE_DELTA(128)
#undef INSTANTIATE_DELTA

struct ElementwiseArgs {
  ulong size;
  uint op;
  float scalar;
};

struct FillArgs {
  ulong size;
  float float_value;
  int int_value;
};

struct BroadcastArgs {
  ulong a_size;
  ulong b_size;
  ulong block;
  uint op;
  uint mode;
};

struct Transpose2DArgs {
  ulong rows;
  ulong cols;
};

struct TransposeNDArgs {
  ulong d0;
  ulong d1;
  ulong d2;
  ulong d3;
  ulong p0;
  ulong p1;
  ulong p2;
  ulong p3;
};

struct Transpose0213Args {
  uint d1;
  uint d2;
  uint d3_vectors;
};

struct SoftmaxArgs {
  ulong batch_size;
  ulong depth;
  uint has_lengths;
  uint log_output;
};

struct TimestampRulesArgs {
  ulong depth;
  ulong timestamp_begin;
  ulong timestamp_end;
  float mask_value;
};

struct MergedMaskArgs {
  ulong rows;
  ulong self_size;
  ulong memory_size;
  ulong query_size;
  ulong offset;
  ulong window;
  ulong right_window;
  uint has_self_lengths;
  uint has_memory_lengths;
};

struct FusedAttentionArgs {
  uint batch_size;
  uint query_length;
  uint key_length;
  uint depth_vectors;
  uint has_lengths;
  uint interleaved_num_heads;
  float scale;
};

struct MeanArgs {
  ulong outer_size;
  ulong axis_size;
  ulong inner_size;
  uint get_sum;
};


struct NormArgs {
  ulong outer_size;
  ulong axis_size;
  ulong inner_size;
  float epsilon;
  uint has_gamma;
  uint has_beta;
  uint use_residual;
  uint round_before_scale;
};

struct RotaryArgs {
  ulong size;
  ulong max_time;
  ulong ndims;
  ulong depth;
  uint interleave;
  uint round_products;
  uint interleaved_heads;
};

struct Im2Col1DArgs {
  ulong total;
  ulong batch_size;
  ulong groups;
  ulong input_length;
  ulong kernel_size;
  ulong stride;
  ulong padding;
  ulong dilation;
  ulong output_length;
  ulong k;
  ulong in_batch_stride;
  ulong in_group_stride;
};

struct GemvArgs {
  ulong m;
  ulong n;
  ulong k;
  ulong lda;
  ulong ldb;
  ulong ldc;
  ulong stridea;
  ulong strideb;
  ulong stridec;
  ulong batch_size;
  uint transpose_a;
  uint transpose_b;
  float alpha;
  float beta;
  uint has_bias;
  uint has_residual;
  int activation;
};

struct GenericGemmArgs {
  ulong m;
  ulong n;
  ulong k;
  ulong lda;
  ulong ldb;
  ulong ldc;
  ulong stridea;
  ulong strideb;
  ulong stridec;
  ulong batch_size;
  uint transpose_a;
  uint transpose_b;
  float alpha;
  float beta;
};

struct TiledGemmArgs {
  uint m;
  uint n;
  uint k;
  uint lda;
  uint ldb;
  uint ldc;
  uint stridea;
  uint strideb;
  uint stridec;
  uint batch_size;
  uint transpose_a;
  uint transpose_b;
  float alpha;
  float beta;
};

struct SimdgroupGemmArgs {
  uint m;
  uint n;
  uint k;
  uint lda;
  uint ldb;
  uint ldc;
  float alpha;
  float beta;
  uint has_bias;
  uint has_residual;
  int activation;
};

struct SmallTopKArgs {
  uint batch_size;
  uint depth;
  uint k;
};

struct BeamSearchTopKArgs {
  uint batch_size;
  uint beam_size;
  uint vocabulary_size;
  uint k;
};

struct IndexedFillArgs {
  uint size;
  float float_value;
  int int_value;
};

struct RepetitionPenaltyArgs {
  uint total;
  uint length;
  uint vocabulary_size;
  float penalty;
};

struct LengthMaskArgs {
  uint batch_size;
  uint num_heads;
  uint num_queries;
  uint mask_future;
  uint multi_query;
};

struct GatherArgs {
  ulong copy_size;
  ulong batch_stride;
  ulong num_indices;
  ulong num_indices_per_batch;
};

struct GatherBlockArgs {
  uint copy_vectors;
  uint batch_stride_vectors;
  uint num_indices;
  uint num_indices_per_batch;
};

struct Concat2Args {
  ulong outer_size;
  ulong a_block_size;
  ulong b_block_size;
};

struct Split2Args {
  ulong outer_size;
  ulong a_block_size;
  ulong b_block_size;
};

struct Split3Args {
  ulong outer_size;
  ulong a_block_size;
  ulong b_block_size;
  ulong c_block_size;
};

struct TileArgs {
  ulong outer_size;
  ulong inner_size;
  ulong num_tiles;
};

struct BiasAddArgs {
  ulong bias_size;
  ulong value_size;
  ulong block;
  uint block_broadcast;
  uint has_residual;
  int activation;
};

struct QuantizeArgs {
  ulong batch_size;
  ulong depth;
  uint round_before_cast;
};

struct DequantizeArgs {
  ulong total;
  ulong depth;
};

struct DequantizeGemmArgs {
  ulong batch_size;
  ulong depth;
  ulong a_scale_size;
  ulong b_scale_size;
  uint transpose_a;
  uint transpose_b;
  uint has_bias;
  int activation;
};

struct Int8DenseArgs {
  uint m;
  uint n;
  uint k;
  uint a_scale_size;
  uint b_scale_size;
  uint has_bias;
  uint has_residual;
  int activation;
};

struct MedianFilterArgs {
  ulong total;
  ulong depth;
  ulong width;
};

struct Pad1DArgs {
  ulong total;
  ulong n;
  ulong left;
  ulong out_len;
};

struct TopPMaskArgs {
  uint batch_size;
  uint depth;
  uint padded_depth;
  float probability;
  float mask_value;
};

struct RandomArgs {
  ulong total;
  ulong depth;
  ulong sample_size;
  ulong seed;
  ulong counter;
};

struct AlibiArgs {
  ulong total;
  ulong num_heads;
  ulong query_length;
  ulong key_length;
  ulong cached_key_length;
  ulong alibi_offset;
};

static inline ushort f32_to_bf16(float x) {
  uint bits = as_type<uint>(x);
  uint rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
  return ushort((bits + rounding_bias) >> 16);
}

static inline float bf16_to_f32(ushort x) {
  return as_type<float>(uint(x) << 16);
}

static inline float erf_approx(float x) {
  const float sign = x < 0.0f ? -1.0f : 1.0f;
  const float ax = fabs(x);
  const float t = 1.0f / (1.0f + 0.3275911f * ax);
  const float p = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                    - 0.284496736f) * t + 0.254829592f) * t;
  return sign * (1.0f - p * exp(-ax * ax));
}

static inline float apply_unary(float x, uint op) {
  switch (op) {
    case 0: return exp(x);
    case 1: return log(x);
    case 2: return cos(x);
    case 3: return sin(x);
    // fast::tanh can return NaN for large finite inputs under fast math.
    // This helper also serves fused GEMM/bias activation epilogues.
    case 4: return precise::tanh(x);
    case 5: return max(x, 0.0f);
    case 6: return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475f));
    case 7: return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    case 8: return x / (1.0f + exp(-1.702f * x));
    case 9: return 1.0f / (1.0f + exp(-x));
    case 10: return x / (1.0f + exp(-x));
    default: return x;
  }
}

static inline float apply_binary(float a, float b, uint op) {
  switch (op) {
    case 0: return a + b;
    case 1: return a - b;
    case 2: return a * b;
    case 3: return max(a, b);
    case 4: return min(a, b);
    default: return a;
  }
}

kernel void fill_f32(device float* y [[buffer(0)]],
                     constant FillArgs& args [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = args.float_value;
}

kernel void fill_f16(device half* y [[buffer(0)]],
                     constant FillArgs& args [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = half(args.float_value);
}

kernel void fill_bf16(device ushort* y [[buffer(0)]],
                      constant FillArgs& args [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = f32_to_bf16(args.float_value);
}

kernel void fill_i8(device char* y [[buffer(0)]],
                    constant FillArgs& args [[buffer(1)]],
                    uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = char(args.int_value);
}

kernel void fill_i16(device short* y [[buffer(0)]],
                     constant FillArgs& args [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = short(args.int_value);
}

kernel void fill_i32(device int* y [[buffer(0)]],
                     constant FillArgs& args [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = args.int_value;
}

#define INDEXED_FILL_KERNEL(NAME, TYPE, VALUE)                                        \
kernel void NAME(device TYPE* y [[buffer(0)]],                                        \
                 device const int* indices [[buffer(1)]],                             \
                 constant IndexedFillArgs& args [[buffer(2)]],                        \
                 uint gid [[thread_position_in_grid]]) {                              \
  if (gid < args.size) y[indices[gid]] = VALUE;                                       \
}

INDEXED_FILL_KERNEL(indexed_fill_f32, float, args.float_value)
INDEXED_FILL_KERNEL(indexed_fill_f16, half, half(args.float_value))
INDEXED_FILL_KERNEL(indexed_fill_bf16, ushort, f32_to_bf16(args.float_value))
INDEXED_FILL_KERNEL(indexed_fill_i8, char, char(args.int_value))
INDEXED_FILL_KERNEL(indexed_fill_i16, short, short(args.int_value))
INDEXED_FILL_KERNEL(indexed_fill_i32, int, args.int_value)

#define REPETITION_PENALTY_KERNEL(NAME, TYPE, LOAD, STORE)                            \
kernel void NAME(device TYPE* scores [[buffer(0)]],                                   \
                 device const TYPE* previous_scores [[buffer(1)]],                   \
                 device const int* previous_ids [[buffer(2)]],                       \
                 constant RepetitionPenaltyArgs& args [[buffer(3)]],                 \
                 uint gid [[thread_position_in_grid]]) {                             \
  if (gid >= args.total) return;                                                      \
  const uint batch = gid / args.length;                                               \
  const int token = previous_ids[gid];                                                \
  if (token < 0 || uint(token) >= args.vocabulary_size) return;                       \
  const ulong write_index = ulong(batch) * ulong(args.vocabulary_size)               \
                            + ulong(token);                                           \
  const float score = LOAD(previous_scores[gid]);                                    \
  scores[write_index] = STORE(score < 0.0f ? score * args.penalty                    \
                                           : score / args.penalty);                  \
}

REPETITION_PENALTY_KERNEL(repetition_penalty_f32, float, float, float)
REPETITION_PENALTY_KERNEL(repetition_penalty_f16, half, float, half)
REPETITION_PENALTY_KERNEL(repetition_penalty_bf16, ushort, bf16_to_f32, f32_to_bf16)

struct AttentionWindowArgs { ulong rows, queries, keys, offset, window, has_lengths; };
#define ATTENTION_WINDOW_KERNEL(NAME, TYPE, MASKED) \
kernel void NAME(device TYPE* scores [[buffer(0)]], \
                 device const int* lengths [[buffer(1)]], \
                 constant AttentionWindowArgs& a [[buffer(2)]], \
                 uint row [[threadgroup_position_in_grid]], \
                 uint tid [[thread_index_in_threadgroup]], \
                 uint nt [[threads_per_threadgroup]]) { \
  if (row >= a.rows) return; \
  ulong position = a.offset + row % a.queries + 1; \
  if (a.has_lengths) position = min(position, ulong(max(0, lengths[row]))); \
  const ulong first = min(a.keys, position > a.window ? position - a.window : 0); \
  for (ulong key = tid; key < first; key += nt) scores[ulong(row)*a.keys+key] = MASKED; \
}
ATTENTION_WINDOW_KERNEL(attention_window_f32, float, -INFINITY)
ATTENTION_WINDOW_KERNEL(attention_window_f16, half, half(-INFINITY))
ATTENTION_WINDOW_KERNEL(attention_window_bf16, ushort, f32_to_bf16(-INFINITY))

kernel void prepare_length_mask(device const int* lengths [[buffer(0)]],
                                device int* mask [[buffer(1)]],
                                constant LengthMaskArgs& args [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
  const uint per_batch = args.num_heads * args.num_queries;
  const uint total = args.batch_size * per_batch;
  if (gid >= total) return;
  const uint batch = gid / per_batch;
  const uint local = gid - batch * per_batch;
  const int length = lengths[batch];
  if (args.mask_future) {
    const uint query = args.multi_query ? local / args.num_heads
                                        : local % args.num_queries;
    mask[gid] = min(length, int(query + 1));
  } else {
    mask[gid] = length;
  }
}

#define MERGED_MASK_KERNEL(NAME, TYPE, NEG_INF) \
kernel void NAME(device TYPE* scores [[buffer(0)]], \
                 device const int* self_lengths [[buffer(1)]], \
                 device const int* memory_lengths [[buffer(2)]], \
                 constant MergedMaskArgs& args [[buffer(3)]], \
                 uint gid [[thread_position_in_grid]]) { \
  const ulong width = args.self_size + args.memory_size; \
  if (ulong(gid) >= args.rows * width) return; \
  const ulong row = ulong(gid) / width, col = ulong(gid) % width; \
  const ulong pos = args.offset + row % args.query_size + 1; \
  const long length = args.has_self_lengths ? self_lengths[row] : long(args.self_size); \
  const bool padded_query = args.right_window && long(row % args.query_size) >= length; \
  const ulong first = !padded_query && args.window && pos > args.window ? pos - args.window : 0; \
  const long self_end = args.right_window ? min(length, long(pos - 1 + args.right_window)) : length; \
  const long memory_end = args.has_memory_lengths ? memory_lengths[row] : long(args.memory_size); \
  if (col < args.self_size ? (col < first || long(col) >= self_end) \
                          : long(col - args.self_size) >= memory_end) \
    scores[gid] = NEG_INF; \
}

MERGED_MASK_KERNEL(merged_mask_f32, float, -INFINITY)
MERGED_MASK_KERNEL(merged_mask_f16, half, half(-INFINITY))
MERGED_MASK_KERNEL(merged_mask_bf16, ushort, ushort(0xff80))

kernel void unary_f32(device const float* x [[buffer(0)]],
                      device float* y [[buffer(1)]],
                      constant ElementwiseArgs& args [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = apply_unary(x[gid], args.op);
}

kernel void unary_f16(device const half* x [[buffer(0)]],
                      device half* y [[buffer(1)]],
                      constant ElementwiseArgs& args [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = half(apply_unary(float(x[gid]), args.op));
}

kernel void unary_bf16(device const ushort* x [[buffer(0)]],
                       device ushort* y [[buffer(1)]],
                       constant ElementwiseArgs& args [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = f32_to_bf16(apply_unary(bf16_to_f32(x[gid]), args.op));
}

kernel void binary_f32(device const float* a [[buffer(0)]],
                       device const float* b [[buffer(1)]],
                       device float* c [[buffer(2)]],
                       constant ElementwiseArgs& args [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  c[gid] = apply_binary(a[gid], b[gid], args.op);
}

kernel void binary_f16(device const half* a [[buffer(0)]],
                       device const half* b [[buffer(1)]],
                       device half* c [[buffer(2)]],
                       constant ElementwiseArgs& args [[buffer(3)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  c[gid] = half(apply_binary(float(a[gid]), float(b[gid]), args.op));
}

kernel void binary_bf16(device const ushort* a [[buffer(0)]],
                        device const ushort* b [[buffer(1)]],
                        device ushort* c [[buffer(2)]],
                        constant ElementwiseArgs& args [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  c[gid] = f32_to_bf16(apply_binary(bf16_to_f32(a[gid]), bf16_to_f32(b[gid]), args.op));
}

kernel void scalar_f32(device const float* x [[buffer(0)]],
                       device float* y [[buffer(1)]],
                       constant ElementwiseArgs& args [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = apply_binary(args.scalar, x[gid], args.op);
}

kernel void scalar_f16(device const half* x [[buffer(0)]],
                       device half* y [[buffer(1)]],
                       constant ElementwiseArgs& args [[buffer(2)]],
                       uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = half(apply_binary(args.scalar, float(x[gid]), args.op));
}

kernel void scalar_bf16(device const ushort* x [[buffer(0)]],
                        device ushort* y [[buffer(1)]],
                        constant ElementwiseArgs& args [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
  if ((ulong)gid >= args.size) return;
  y[gid] = f32_to_bf16(apply_binary(args.scalar, bf16_to_f32(x[gid]), args.op));
}

template <typename T>
static inline float load_value(device const T* x, ulong i) { return float(x[i]); }

static inline float load_value_bf16(device const ushort* x, ulong i) { return bf16_to_f32(x[i]); }

template <typename T>
static inline void store_value(device T* y, ulong i, float v) { y[i] = T(v); }

static inline void store_value_bf16(device ushort* y, ulong i, float v) { y[i] = f32_to_bf16(v); }

#define GEMV_KERNEL(NAME, TYPE, LOAD, STORE)                                            \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                    \
                 device const TYPE* b [[buffer(1)]],                                    \
                 device TYPE* c [[buffer(2)]],                                          \
                 constant GemvArgs& args [[buffer(3)]],                                 \
                 threadgroup float* scratch [[threadgroup(0)]],                         \
                 uint row_id [[threadgroup_position_in_grid]],                          \
                 uint tid [[thread_index_in_threadgroup]],                              \
                 uint nt [[threads_per_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]],                               \
                 uint simd_id [[simdgroup_index_in_threadgroup]],                       \
                 uint simd_groups [[simdgroups_per_threadgroup]]) {                     \
  ulong out_id = (ulong)row_id;                                                          \
  ulong rows = args.batch_size * args.m;                                                 \
  if (out_id >= rows) return;                                                            \
  ulong batch = out_id / args.m;                                                         \
  ulong row = out_id - batch * args.m;                                                   \
  ulong a_base = args.stridea == 0 ? 0 : batch * args.stridea;                           \
  ulong b_base = args.strideb == 0 ? 0 : batch * args.strideb;                           \
  ulong c_base = args.stridec == 0 ? 0 : batch * args.stridec;                           \
  float sum = 0.0f;                                                                      \
  for (ulong p = (ulong)tid; p < args.k; p += (ulong)nt) {                               \
    ulong ai = args.transpose_a ? (p * args.lda + row) : (row * args.lda + p);           \
    ulong bi = args.transpose_b ? p : (p * args.ldb);                                    \
    sum += LOAD(a, a_base + ai) * LOAD(b, b_base + bi);                                  \
  }                                                                                      \
  float partial = simd_sum(sum);                                                         \
  if (lane == 0) scratch[simd_id] = partial;                                             \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
  if (simd_id == 0) {                                                                    \
    float total = tid < simd_groups ? scratch[tid] : 0.0f;                               \
    total = simd_sum(total);                                                             \
    if (lane != 0) return;                                                               \
    ulong ci = c_base + row * args.ldc;                                                  \
    float old_value = args.beta == 0.0f ? 0.0f : LOAD(c, ci);                            \
    STORE(c, ci, args.alpha * total + args.beta * old_value);                            \
  }                                                                                      \
}

GEMV_KERNEL(gemv_f32, float, load_value<float>, store_value<float>)
GEMV_KERNEL(gemv_f16, half, load_value<half>, store_value<half>)
GEMV_KERNEL(gemv_bf16, ushort, load_value_bf16, store_value_bf16)

#define GEMV_ROW_KERNEL(NAME, TYPE, LOAD, STORE)                                        \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                    \
                 device const TYPE* b [[buffer(1)]],                                    \
                 device TYPE* c [[buffer(2)]],                                          \
                 constant GemvArgs& args [[buffer(3)]],                                 \
                 threadgroup float* scratch [[threadgroup(0)]],                         \
                 uint output_id [[threadgroup_position_in_grid]],                       \
                 uint tid [[thread_index_in_threadgroup]],                              \
                 uint nt [[threads_per_threadgroup]],                                   \
                 uint lane [[thread_index_in_simdgroup]],                               \
                 uint simd_id [[simdgroup_index_in_threadgroup]],                       \
                 uint simd_groups [[simdgroups_per_threadgroup]]) {                     \
  ulong out_id = (ulong)output_id;                                                       \
  ulong outputs = args.batch_size * args.n;                                              \
  if (out_id >= outputs) return;                                                         \
  ulong batch = out_id / args.n;                                                         \
  ulong column = out_id - batch * args.n;                                                \
  ulong a_base = args.stridea == 0 ? 0 : batch * args.stridea;                           \
  ulong b_base = args.strideb == 0 ? 0 : batch * args.strideb;                           \
  ulong c_base = args.stridec == 0 ? 0 : batch * args.stridec;                           \
  float sum = 0.0f;                                                                      \
  for (ulong p = (ulong)tid; p < args.k; p += (ulong)nt) {                               \
    ulong ai = args.transpose_a ? p * args.lda : p;                                      \
    ulong bi = args.transpose_b ? column * args.ldb + p : p * args.ldb + column;         \
    sum += LOAD(a, a_base + ai) * LOAD(b, b_base + bi);                                  \
  }                                                                                      \
  float partial = simd_sum(sum);                                                         \
  if (lane == 0) scratch[simd_id] = partial;                                             \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
  if (simd_id == 0) {                                                                    \
    float total = tid < simd_groups ? scratch[tid] : 0.0f;                               \
    total = simd_sum(total);                                                             \
    if (lane != 0) return;                                                               \
    ulong ci = c_base + column;                                                          \
    float old_value = args.beta == 0.0f ? 0.0f : LOAD(c, ci);                            \
    STORE(c, ci, args.alpha * total + args.beta * old_value);                            \
  }                                                                                      \
}

GEMV_ROW_KERNEL(gemv_row_f32, float, load_value<float>, store_value<float>)
GEMV_ROW_KERNEL(gemv_row_f16, half, load_value<half>, store_value<half>)
GEMV_ROW_KERNEL(gemv_row_bf16, ushort, load_value_bf16, store_value_bf16)

// Output-major FP16 matvec load and dispatch geometry adapted from Apple MLX's
// gemv kernel. Copyright (c) 2023-2024 Apple Inc., Apache License 2.0.
// One SIMD group computes 4 output rows while loading each input-vector block
// only once. This is especially important for the hundreds of small decoder
// projections issued for every generated token.
kernel void gemv_row_output_major_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant GemvArgs& args [[buffer(3)]],
    device const half* bias [[buffer(4)]],
    device const half* residual [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint batch = group.y;
  const uint first_output = (group.x * simd_groups + simd_id) * 4u;
  const ulong a_base = args.stridea == 0 ? 0 : ulong(batch) * args.stridea;
  const ulong b_base = args.strideb == 0 ? 0 : ulong(batch) * args.strideb;
  const ulong c_base = args.stridec == 0 ? 0 : ulong(batch) * args.stridec;

  float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (args.transpose_a == 0 && (args.k & 3ul) == 0) {
    device const half4* av = reinterpret_cast<device const half4*>(a + a_base);
    const uint vectors = uint(args.k >> 2);
    for (uint p = lane; p < vectors; p += 32u) {
      const float4 input = float4(av[p]);
      for (uint output_delta = 0; output_delta < 4; ++output_delta) {
        const uint output = first_output + output_delta;
        if (output < args.n) {
          const ulong weight_row = b_base + ulong(output) * args.ldb;
          device const half4* weights =
              reinterpret_cast<device const half4*>(b + weight_row);
          sums[output_delta] += dot(input, float4(weights[p]));
        }
      }
    }
  } else {
    for (ulong p = lane; p < args.k; p += 32ul) {
      const ulong ai = args.transpose_a ? p * args.lda : p;
      const float input = float(a[a_base + ai]);
      for (uint output_delta = 0; output_delta < 4; ++output_delta) {
        const uint output = first_output + output_delta;
        if (output < args.n) {
          const ulong weight_row = b_base + ulong(output) * args.ldb;
          sums[output_delta] += input * float(b[weight_row + p]);
        }
      }
    }
  }

  for (uint output_delta = 0; output_delta < 4; ++output_delta) {
    const uint output = first_output + output_delta;
    if (output >= args.n)
      continue;
    const float sum = simd_sum(sums[output_delta]);
    if (lane == 0u) {
      const ulong ci = c_base + output;
      const float previous = args.beta == 0.0f ? 0.0f : float(c[ci]);
      // Match the unfused path's FP16 GEMV store before applying its epilogue.
      // This preserves the model's existing numerical behavior while avoiding
      // a second dispatch and an intermediate output read/write.
      float result = float(half(args.alpha * sum + args.beta * previous));
      if (args.has_bias)
        result += float(bias[output]);
      if (args.has_residual)
        result += float(residual[ci]);
      if (args.activation >= 0)
        result = apply_unary(result, uint(args.activation));
      c[ci] = half(result);
    }
  }
}

#define GENERIC_GEMM_KERNEL(NAME, TYPE, LOAD, STORE)                                  \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                  \
                 device const TYPE* b [[buffer(1)]],                                  \
                 device TYPE* c [[buffer(2)]],                                        \
                 constant GenericGemmArgs& args [[buffer(3)]],                        \
                 uint gid [[thread_position_in_grid]]) {                              \
  ulong index = (ulong)gid;                                                            \
  ulong matrix_size = args.m * args.n;                                                 \
  ulong total = args.batch_size * matrix_size;                                         \
  if (index >= total) return;                                                          \
  ulong batch = index / matrix_size;                                                   \
  ulong matrix_index = index - batch * matrix_size;                                    \
  ulong row = matrix_index / args.n;                                                   \
  ulong column = matrix_index - row * args.n;                                          \
  ulong a_base = args.stridea == 0 ? 0 : batch * args.stridea;                         \
  ulong b_base = args.strideb == 0 ? 0 : batch * args.strideb;                         \
  ulong c_base = args.stridec == 0 ? 0 : batch * args.stridec;                         \
  float sum = 0.0f;                                                                    \
  for (ulong p = 0; p < args.k; ++p) {                                                 \
    ulong ai = args.transpose_a ? p * args.lda + row : row * args.lda + p;             \
    ulong bi = args.transpose_b ? column * args.ldb + p : p * args.ldb + column;       \
    sum += LOAD(a, a_base + ai) * LOAD(b, b_base + bi);                                \
  }                                                                                    \
  ulong ci = c_base + row * args.ldc + column;                                         \
  float old_value = args.beta == 0.0f ? 0.0f : LOAD(c, ci);                            \
  STORE(c, ci, args.alpha * sum + args.beta * old_value);                              \
}

GENERIC_GEMM_KERNEL(generic_gemm_f32, float, load_value<float>, store_value<float>)
GENERIC_GEMM_KERNEL(generic_gemm_f16, half, load_value<half>, store_value<half>)
GENERIC_GEMM_KERNEL(generic_gemm_bf16, ushort, load_value_bf16, store_value_bf16)

#define TILED_GEMM_KERNEL(NAME, TYPE, LOAD, STORE)                                   \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                 \
                 device const TYPE* b [[buffer(1)]],                                 \
                 device TYPE* c [[buffer(2)]],                                       \
                 constant TiledGemmArgs& args [[buffer(3)]],                         \
                 threadgroup float* tiles [[threadgroup(0)]],                        \
                 uint3 group [[threadgroup_position_in_grid]],                       \
                 uint3 tid [[thread_position_in_threadgroup]]) {                     \
  const uint row = group.y * 16u + tid.y;                                             \
  const uint column = group.x * 16u + tid.x;                                          \
  const uint batch = group.z;                                                         \
  const uint a_base = args.stridea == 0 ? 0 : batch * args.stridea;                  \
  const uint b_base = args.strideb == 0 ? 0 : batch * args.strideb;                  \
  const uint c_base = args.stridec == 0 ? 0 : batch * args.stridec;                  \
  threadgroup float* tile_a = tiles;                                                  \
  threadgroup float* tile_b = tiles + 256;                                            \
  float sum = 0.0f;                                                                   \
  for (uint base_k = 0; base_k < args.k; base_k += 16u) {                             \
    const uint ak = base_k + tid.x;                                                   \
    const uint bk = base_k + tid.y;                                                   \
    float av = 0.0f;                                                                  \
    float bv = 0.0f;                                                                  \
    if (row < args.m && ak < args.k) {                                                \
      const uint ai = args.transpose_a ? ak * args.lda + row                         \
                                       : row * args.lda + ak;                         \
      av = LOAD(a, a_base + ai);                                                      \
    }                                                                                 \
    if (column < args.n && bk < args.k) {                                             \
      const uint bi = args.transpose_b ? column * args.ldb + bk                      \
                                       : bk * args.ldb + column;                      \
      bv = LOAD(b, b_base + bi);                                                      \
    }                                                                                 \
    tile_a[tid.y * 16u + tid.x] = av;                                                 \
    tile_b[tid.y * 16u + tid.x] = bv;                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    for (uint p = 0; p < 16u; ++p)                                                   \
      sum += tile_a[tid.y * 16u + p] * tile_b[p * 16u + tid.x];                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
  }                                                                                   \
  if (row < args.m && column < args.n) {                                              \
    const uint ci = c_base + row * args.ldc + column;                                 \
    const float previous = args.beta == 0.0f ? 0.0f : LOAD(c, ci);                   \
    STORE(c, ci, args.alpha * sum + args.beta * previous);                            \
  }                                                                                   \
}

TILED_GEMM_KERNEL(tiled_gemm_f32, float, load_value<float>, store_value<float>)
TILED_GEMM_KERNEL(tiled_gemm_f16, half, load_value<half>, store_value<half>)
TILED_GEMM_KERNEL(tiled_gemm_bf16, ushort, load_value_bf16, store_value_bf16)

// The SIMD-group matrix layout and 64x64x16 tile are adapted from Apple
// MLX's Steel GEMM implementation. Copyright (c) 2024 Apple Inc., licensed
// under Apache-2.0. This specialized kernel covers CTranslate2 Dense weights,
// which are stored output-major as B[N, K] and multiplied as A[M, K] * B^T.
// Four SIMD groups cooperatively load one A/B tile, then each group computes
// one 32x32 output quadrant using 8x8 SIMD-group matrix instructions.
kernel void simdgroup_gemm_nt_f16_64x64(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant SimdgroupGemmArgs& args [[buffer(3)]],
    device const half* bias [[buffer(4)]],
    device const half* residual [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 64;
  constexpr uint BN = 64;
  constexpr uint BK = 16;
  // Eight-half padding prevents the SIMD matrix loads from repeatedly
  // colliding on the same threadgroup-memory banks.
  constexpr uint TG_LD = 24;
  threadgroup half as[BM * TG_LD];
  // B stays output-major in threadgroup memory. This makes both device loads
  // and the physical CTranslate2 [N,K] weight layout contiguous.
  threadgroup half bs[BN * TG_LD];
  struct alignas(16) Half8Bytes { uchar bytes[16]; };

  simdgroup_matrix<float, 8, 8> accum[4][4];
  #pragma clang loop unroll(full)
  for (uint mi = 0; mi < 4; ++mi) {
    #pragma clang loop unroll(full)
    for (uint nj = 0; nj < 4; ++nj) {
      accum[mi][nj].thread_elements()[0] = 0.0f;
      accum[mi][nj].thread_elements()[1] = 0.0f;
    }
  }

  const uint linear_tid = simd_id * 32u + lane;
  const uint tile_row = group.y * BM;
  const uint tile_col = group.x * BN;
  const uint simd_row = (simd_id >> 1) * 32u;
  const uint simd_col = (simd_id & 1u) * 32u;

  const uint quad = lane >> 2;
  const uint frag_row = (quad & 4u) + ((lane >> 1) & 3u);
  const uint frag_col = (quad & 2u) * 2u + (lane & 1u) * 2u;

  for (uint base_k = 0; base_k < args.k; base_k += BK) {
    for (uint index = linear_tid; index < BM * 2u; index += 128u) {
      const uint row = index >> 1;
      const uint kk = (index & 1u) * 8u;
      const uint global_row = tile_row + row;
      const uint global_k = base_k + kk;
      threadgroup half* dst = as + row * TG_LD + kk;
      if (global_row < args.m && global_k + 8u <= args.k) {
        *(threadgroup Half8Bytes*)dst =
            *(device const Half8Bytes*)(a + global_row * args.lda + global_k);
      } else {
        #pragma clang loop unroll(full)
        for (uint element = 0; element < 8; ++element)
          dst[element] = global_row < args.m && global_k + element < args.k
                           ? a[global_row * args.lda + global_k + element]
                           : half(0.0h);
      }
    }
    for (uint index = linear_tid; index < BN * 2u; index += 128u) {
      const uint column = index >> 1;
      const uint kk = (index & 1u) * 8u;
      const uint global_k = base_k + kk;
      const uint global_column = tile_col + column;
      threadgroup half* dst = bs + column * TG_LD + kk;
      if (global_column < args.n && global_k + 8u <= args.k) {
        *(threadgroup Half8Bytes*)dst =
            *(device const Half8Bytes*)(b + global_column * args.ldb + global_k);
      } else {
        #pragma clang loop unroll(full)
        for (uint element = 0; element < 8; ++element)
          dst[element] = global_column < args.n && global_k + element < args.k
                           ? b[global_column * args.ldb + global_k + element]
                           : half(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ki = 0; ki < 2; ++ki) {
      simdgroup_matrix<float, 8, 8> a_frag[4];
      simdgroup_matrix<float, 8, 8> b_frag[4];
      #pragma clang loop unroll(full)
      for (uint mi = 0; mi < 4; ++mi) {
        const uint a_row = simd_row + mi * 8u + frag_row;
        const uint a_col = ki * 8u + frag_col;
        a_frag[mi].thread_elements()[0] = float(as[a_row * TG_LD + a_col]);
        a_frag[mi].thread_elements()[1] = float(as[a_row * TG_LD + a_col + 1u]);
      }
      #pragma clang loop unroll(full)
      for (uint nj = 0; nj < 4; ++nj) {
        const uint b_row = ki * 8u + frag_row;
        const uint b_col = simd_col + nj * 8u + frag_col;
        b_frag[nj].thread_elements()[0] = float(bs[b_col * TG_LD + b_row]);
        b_frag[nj].thread_elements()[1] = float(bs[(b_col + 1u) * TG_LD + b_row]);
      }
      #pragma clang loop unroll(full)
      for (uint mi = 0; mi < 4; ++mi) {
        #pragma clang loop unroll(full)
        for (uint nj = 0; nj < 4; ++nj) {
          simdgroup_multiply_accumulate(
              accum[mi][nj], a_frag[mi], b_frag[nj], accum[mi][nj]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (uint mi = 0; mi < 4; ++mi) {
    const uint row = tile_row + simd_row + mi * 8u + frag_row;
    if (row >= args.m)
      continue;
    #pragma clang loop unroll(full)
    for (uint nj = 0; nj < 4; ++nj) {
      const uint column0 = tile_col + simd_col + nj * 8u + frag_col;
      #pragma clang loop unroll(full)
      for (uint element = 0; element < 2; ++element) {
        const uint column = column0 + element;
        if (column >= args.n)
          continue;
        const uint output_index = row * args.ldc + column;
        const float previous = args.beta == 0.0f ? 0.0f : float(c[output_index]);
        // Preserve the established Dense numerical boundary: round the GEMM
        // result to FP16 before applying the separately-defined epilogue.
        float value = float(half(args.alpha * accum[mi][nj].thread_elements()[element]
                                 + args.beta * previous));
        if (args.has_bias)
          value += float(bias[column]);
        if (args.has_residual)
          value += float(residual[output_index]);
        if (args.activation >= 0)
          value = apply_unary(value, uint(args.activation));
        c[output_index] = half(value);
      }
    }
  }
}

// Small-M weight-only INT8 GEMM. The 16x64x16 tile is shaped for beam and
// small request batches: all four SIMD groups cover different output columns,
// while SIMD-group matrix instructions provide the floating-point throughput.
// INT8 weights are expanded only for the current K tile in threadgroup memory,
// so the persistent model allocation remains compressed.
kernel void simdgroup_gemm_nt_i8_f16_16x64(
    device const half* a [[buffer(0)]],
    device const char* b [[buffer(1)]],
    device const float* b_scales [[buffer(2)]],
    device const half* bias [[buffer(3)]],
    device const half* residual [[buffer(4)]],
    device half* output [[buffer(5)]],
    constant Int8DenseArgs& args [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  constexpr uint BM = 16;
  constexpr uint BN = 64;
  constexpr uint BK = 16;
  constexpr uint TG_LD = 24;
  threadgroup half as[BM * TG_LD];
  threadgroup half bs[BN * TG_LD];

  simdgroup_matrix<float, 8, 8> accum[2][2];
  #pragma clang loop unroll(full)
  for (uint mi = 0; mi < 2; ++mi) {
    #pragma clang loop unroll(full)
    for (uint nj = 0; nj < 2; ++nj) {
      accum[mi][nj].thread_elements()[0] = 0.0f;
      accum[mi][nj].thread_elements()[1] = 0.0f;
    }
  }

  const uint linear_tid = simd_id * 32u + lane;
  const uint tile_row = group.y * BM;
  const uint tile_col = group.x * BN;
  const uint simd_col = simd_id * 16u;
  const uint quad = lane >> 2;
  const uint frag_row = (quad & 4u) + ((lane >> 1) & 3u);
  const uint frag_col = (quad & 2u) * 2u + (lane & 1u) * 2u;

  for (uint base_k = 0; base_k < args.k; base_k += BK) {
    for (uint index = linear_tid; index < BM * BK; index += 128u) {
      const uint row = index / BK;
      const uint kk = index - row * BK;
      const uint global_row = tile_row + row;
      const uint global_k = base_k + kk;
      as[row * TG_LD + kk] = global_row < args.m && global_k < args.k
                                ? a[global_row * args.k + global_k]
                                : half(0.0h);
    }
    for (uint index = linear_tid; index < BN * BK; index += 128u) {
      const uint column = index / BK;
      const uint kk = index - column * BK;
      const uint global_column = tile_col + column;
      const uint global_k = base_k + kk;
      bs[column * TG_LD + kk] = global_column < args.n && global_k < args.k
                                  ? half(b[global_column * args.k + global_k])
                                  : half(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint ki = 0; ki < 2; ++ki) {
      simdgroup_matrix<half, 8, 8> a_frag[2];
      simdgroup_matrix<half, 8, 8> b_frag[2];
      #pragma clang loop unroll(full)
      for (uint mi = 0; mi < 2; ++mi) {
        const uint a_row = mi * 8u + frag_row;
        const uint a_col = ki * 8u + frag_col;
        a_frag[mi].thread_elements()[0] = as[a_row * TG_LD + a_col];
        a_frag[mi].thread_elements()[1] = as[a_row * TG_LD + a_col + 1u];
      }
      #pragma clang loop unroll(full)
      for (uint nj = 0; nj < 2; ++nj) {
        const uint b_row = ki * 8u + frag_row;
        const uint b_col = simd_col + nj * 8u + frag_col;
        b_frag[nj].thread_elements()[0] = bs[b_col * TG_LD + b_row];
        b_frag[nj].thread_elements()[1] = bs[(b_col + 1u) * TG_LD + b_row];
      }
      #pragma clang loop unroll(full)
      for (uint mi = 0; mi < 2; ++mi) {
        #pragma clang loop unroll(full)
        for (uint nj = 0; nj < 2; ++nj)
          simdgroup_multiply_accumulate(
            accum[mi][nj], a_frag[mi], b_frag[nj], accum[mi][nj]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma clang loop unroll(full)
  for (uint mi = 0; mi < 2; ++mi) {
    const uint row = tile_row + mi * 8u + frag_row;
    if (row >= args.m)
      continue;
    #pragma clang loop unroll(full)
    for (uint nj = 0; nj < 2; ++nj) {
      const uint column0 = tile_col + simd_col + nj * 8u + frag_col;
      #pragma clang loop unroll(full)
      for (uint element = 0; element < 2; ++element) {
        const uint column = column0 + element;
        if (column >= args.n)
          continue;
        const uint bi = args.b_scale_size == 1u ? 0u : column;
        float value = accum[mi][nj].thread_elements()[element] / b_scales[bi];
        if (args.has_bias)
          value += float(bias[column]);
        if (args.activation >= 0)
          value = apply_unary(value, uint(args.activation));
        value = float(half(value));
        const uint index = row * args.n + column;
        if (args.has_residual)
          value += float(residual[index]);
        output[index] = half(value);
      }
    }
  }
}

// Whisper beam 5 executes most decoder projections as [5,K] x [N,K]^T.
// MPSMatrix has a large efficiency cliff at this odd row count. Each SIMD
// group below computes two output columns for all five rows, reusing every
// weight vector across the beam and keeping the established FP16 epilogue
// boundary. This also keeps consecutive projections on the compute encoder.
kernel void small_m5_gemm_nt_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* c [[buffer(2)]],
    constant SimdgroupGemmArgs& args [[buffer(3)]],
    device const half* bias [[buffer(4)]],
    device const half* residual [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  constexpr uint MaxM = 5;
  constexpr uint OutputsPerSimdgroup = 2;
  const uint first_output = (group.x * simd_groups + simd_id)
                            * OutputsPerSimdgroup;
  float sums[MaxM][OutputsPerSimdgroup];
  #pragma clang loop unroll(full)
  for (uint row = 0; row < MaxM; ++row) {
    #pragma clang loop unroll(full)
    for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta)
      sums[row][output_delta] = 0.0f;
  }

  if ((args.k & 3u) == 0u && (args.lda & 3u) == 0u && (args.ldb & 3u) == 0u) {
    const uint vectors = args.k >> 2;
    for (uint p = lane; p < vectors; p += 32u) {
      float4 weights[OutputsPerSimdgroup];
      #pragma clang loop unroll(full)
      for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
        const uint output = first_output + output_delta;
        weights[output_delta] = output < args.n
          ? float4(reinterpret_cast<device const half4*>(
              b + output * args.ldb)[p])
          : float4(0.0f);
      }
      #pragma clang loop unroll(full)
      for (uint row = 0; row < MaxM; ++row) {
        const float4 input = row < args.m
          ? float4(reinterpret_cast<device const half4*>(
              a + row * args.lda)[p])
          : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta)
          sums[row][output_delta] += dot(input, weights[output_delta]);
      }
    }
  } else {
    for (uint p = lane; p < args.k; p += 32u) {
      #pragma clang loop unroll(full)
      for (uint row = 0; row < MaxM; ++row) {
        const float input = row < args.m ? float(a[row * args.lda + p]) : 0.0f;
        #pragma clang loop unroll(full)
        for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
          const uint output = first_output + output_delta;
          if (output < args.n)
            sums[row][output_delta] += input * float(b[output * args.ldb + p]);
        }
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint row = 0; row < MaxM; ++row) {
    if (row >= args.m)
      continue;
    #pragma clang loop unroll(full)
    for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
      const uint output = first_output + output_delta;
      if (output >= args.n)
        continue;
      const float sum = simd_sum(sums[row][output_delta]);
      if (lane == 0u) {
        const uint output_index = row * args.ldc + output;
        const float previous = args.beta == 0.0f ? 0.0f : float(c[output_index]);
        float value = float(half(args.alpha * sum + args.beta * previous));
        if (args.has_bias)
          value += float(bias[output]);
        if (args.has_residual)
          value += float(residual[output_index]);
        if (args.activation >= 0)
          value = apply_unary(value, uint(args.activation));
        c[output_index] = half(value);
      }
    }
  }
}

kernel void generic_gemm_i8_i32(device const char* a [[buffer(0)]],
                                device const char* b [[buffer(1)]],
                                device int* c [[buffer(2)]],
                                constant GenericGemmArgs& args [[buffer(3)]],
                                uint gid [[thread_position_in_grid]]) {
  const ulong index = (ulong)gid;
  const ulong matrix_size = args.m * args.n;
  const ulong total = args.batch_size * matrix_size;
  if (index >= total) return;
  const ulong batch = index / matrix_size;
  const ulong matrix_index = index - batch * matrix_size;
  const ulong row = matrix_index / args.n;
  const ulong column = matrix_index - row * args.n;
  const ulong a_base = args.stridea == 0 ? 0 : batch * args.stridea;
  const ulong b_base = args.strideb == 0 ? 0 : batch * args.strideb;
  const ulong c_base = args.stridec == 0 ? 0 : batch * args.stridec;
  int sum = 0;
  for (ulong p = 0; p < args.k; ++p) {
    const ulong ai = args.transpose_a ? p * args.lda + row : row * args.lda + p;
    const ulong bi = args.transpose_b ? column * args.ldb + p : p * args.ldb + column;
    sum += int(a[a_base + ai]) * int(b[b_base + bi]);
  }
  const ulong ci = c_base + row * args.ldc + column;
  const float previous = args.beta == 0.0f ? 0.0f : float(c[ci]);
  c[ci] = int(rint(args.alpha * float(sum) + args.beta * previous));
}

kernel void tiled_gemm_i8_i32(device const char* a [[buffer(0)]],
                              device const char* b [[buffer(1)]],
                              device int* c [[buffer(2)]],
                              constant TiledGemmArgs& args [[buffer(3)]],
                              threadgroup int* tiles [[threadgroup(0)]],
                              uint3 group [[threadgroup_position_in_grid]],
                              uint3 tid [[thread_position_in_threadgroup]]) {
  const uint row = group.y * 16u + tid.y;
  const uint column = group.x * 16u + tid.x;
  const uint batch = group.z;
  const uint a_base = args.stridea == 0 ? 0 : batch * args.stridea;
  const uint b_base = args.strideb == 0 ? 0 : batch * args.strideb;
  const uint c_base = args.stridec == 0 ? 0 : batch * args.stridec;
  threadgroup int* tile_a = tiles;
  threadgroup int* tile_b = tiles + 256;
  int sum = 0;
  for (uint base_k = 0; base_k < args.k; base_k += 16u) {
    const uint ak = base_k + tid.x;
    const uint bk = base_k + tid.y;
    int av = 0;
    int bv = 0;
    if (row < args.m && ak < args.k) {
      const uint ai = args.transpose_a ? ak * args.lda + row : row * args.lda + ak;
      av = int(a[a_base + ai]);
    }
    if (column < args.n && bk < args.k) {
      const uint bi = args.transpose_b ? column * args.ldb + bk : bk * args.ldb + column;
      bv = int(b[b_base + bi]);
    }
    tile_a[tid.y * 16u + tid.x] = av;
    tile_b[tid.y * 16u + tid.x] = bv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = 0; p < 16u; ++p)
      sum += tile_a[tid.y * 16u + p] * tile_b[p * 16u + tid.x];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < args.m && column < args.n) {
    const uint ci = c_base + row * args.ldc + column;
    const float previous = args.beta == 0.0f ? 0.0f : float(c[ci]);
    c[ci] = int(rint(args.alpha * float(sum) + args.beta * previous));
  }
}

static inline bool topk_better(float av, uint ai, float bv, uint bi) {
  return av > bv || (av == bv && ai < bi);
}

#define TOP_P_MASK_KERNEL(NAME, TYPE, LOAD, STORE)                                     \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device const TYPE* probabilities [[buffer(1)]],                       \
                 device TYPE* output [[buffer(2)]],                                    \
                 constant TopPMaskArgs& args [[buffer(3)]],                            \
                 threadgroup float* values [[threadgroup(0)]],                         \
                 threadgroup uint* indices [[threadgroup(1)]],                         \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  if (row >= args.batch_size) return;                                                   \
  const ulong offset = (ulong)row * args.depth;                                         \
  for (uint i = tid; i < args.padded_depth; i += nt) {                                  \
    values[i] = i < args.depth ? LOAD(probabilities, offset + i) : -INFINITY;           \
    indices[i] = i;                                                                     \
  }                                                                                     \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                      \
  for (uint width = 2; width <= args.padded_depth; width <<= 1) {                       \
    for (uint stride = width >> 1; stride > 0; stride >>= 1) {                          \
      for (uint i = tid; i < args.padded_depth; i += nt) {                              \
        const uint other = i ^ stride;                                                  \
        if (other > i) {                                                                \
          const bool descending = (i & width) == 0;                                     \
          const bool left_better = topk_better(values[i], indices[i],                   \
                                                values[other], indices[other]);          \
          const bool right_better = topk_better(values[other], indices[other],          \
                                                 values[i], indices[i]);                 \
          if ((descending && right_better) || (!descending && left_better)) {           \
            const float temp_value = values[i];                                         \
            const uint temp_index = indices[i];                                         \
            values[i] = values[other];                                                  \
            indices[i] = indices[other];                                                \
            values[other] = temp_value;                                                 \
            indices[other] = temp_index;                                                \
          }                                                                             \
        }                                                                               \
      }                                                                                 \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    }                                                                                   \
  }                                                                                     \
  if (tid == 0) {                                                                       \
    float cumulative = 0.0f;                                                           \
    for (uint i = 0; i < args.depth; ++i) {                                            \
      const uint original = indices[i];                                                 \
      const float value = cumulative < args.probability                                \
                          ? LOAD(input, offset + original)                              \
                          : args.mask_value;                                            \
      STORE(output, offset + original, value);                                          \
      cumulative += values[i];                                                         \
    }                                                                                   \
  }                                                                                     \
}

TOP_P_MASK_KERNEL(top_p_mask_f32, float, load_value<float>, store_value<float>)
TOP_P_MASK_KERNEL(top_p_mask_f16, half, load_value<half>, store_value<half>)
TOP_P_MASK_KERNEL(top_p_mask_bf16, ushort, load_value_bf16, store_value_bf16)

// TopK for k <= 16. A row with fewer than k finite candidates (a beam search
// masks tokens to -inf or the lowest value) still returns every masked
// candidate with its real value and index: the initial -INFINITY/UINT_MAX
// slots lose to a masked candidate on index, so the exhausted ranks are filled
// by the masked input instead of by padding.
#define SMALL_TOPK_KERNEL(NAME, TYPE, LOAD, STORE, MAX_K)                             \
kernel void NAME(device const TYPE* input [[buffer(0)]],                              \
                 device TYPE* values [[buffer(1)]],                                   \
                 device int* indices [[buffer(2)]],                                   \
                 constant SmallTopKArgs& args [[buffer(3)]],                          \
                 threadgroup float* shared_values [[threadgroup(0)]],                 \
                 threadgroup uint* shared_indices [[threadgroup(1)]],                 \
                 uint row [[threadgroup_position_in_grid]],                           \
                 uint tid [[thread_index_in_threadgroup]],                            \
                 uint nt [[threads_per_threadgroup]]) {                               \
  if (row >= args.batch_size) return;                                                  \
  float local_values[MAX_K];                                                          \
  uint local_indices[MAX_K];                                                          \
  for (uint rank = 0; rank < MAX_K; ++rank) {                                         \
    local_values[rank] = -INFINITY;                                                   \
    local_indices[rank] = UINT_MAX;                                                   \
  }                                                                                   \
  const uint row_offset = row * args.depth;                                           \
  for (uint column = tid; column < args.depth; column += nt) {                        \
    const float candidate = LOAD(input, row_offset + column);                         \
    uint insert = args.k;                                                             \
    for (uint rank = 0; rank < args.k; ++rank) {                                      \
      if (topk_better(candidate, column, local_values[rank], local_indices[rank])) {   \
        insert = rank;                                                                \
        break;                                                                        \
      }                                                                               \
    }                                                                                 \
    if (insert < args.k) {                                                            \
      for (uint rank = args.k - 1; rank > insert; --rank) {                          \
        local_values[rank] = local_values[rank - 1];                                  \
        local_indices[rank] = local_indices[rank - 1];                                \
      }                                                                               \
      local_values[insert] = candidate;                                               \
      local_indices[insert] = column;                                                 \
    }                                                                                 \
  }                                                                                   \
  for (uint rank = 0; rank < args.k; ++rank) {                                        \
    shared_values[tid] = local_values[0];                                             \
    shared_indices[tid] = local_indices[0];                                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                          \
      if (tid < stride && topk_better(shared_values[tid + stride],                    \
                                      shared_indices[tid + stride],                   \
                                      shared_values[tid],                             \
                                      shared_indices[tid])) {                         \
        shared_values[tid] = shared_values[tid + stride];                             \
        shared_indices[tid] = shared_indices[tid + stride];                           \
      }                                                                               \
      threadgroup_barrier(mem_flags::mem_threadgroup);                                \
    }                                                                                 \
    if (tid == 0) {                                                                   \
      STORE(values, row * args.k + rank, shared_values[0]);                           \
      indices[row * args.k + rank] = int(shared_indices[0]);                         \
    }                                                                                 \
    const uint selected = shared_indices[0];                                          \
    if (local_indices[0] == selected) {                                               \
      for (uint next = 1; next < args.k; ++next) {                                   \
        local_values[next - 1] = local_values[next];                                 \
        local_indices[next - 1] = local_indices[next];                               \
      }                                                                               \
      local_values[args.k - 1] = -INFINITY;                                           \
      local_indices[args.k - 1] = UINT_MAX;                                           \
    }                                                                                 \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
  }                                                                                   \
}

SMALL_TOPK_KERNEL(small_topk_f32, float, load_value<float>, store_value<float>, 8)
SMALL_TOPK_KERNEL(small_topk_f16, half, load_value<half>, store_value<half>, 8)
SMALL_TOPK_KERNEL(small_topk_bf16, ushort, load_value_bf16, store_value_bf16, 8)
SMALL_TOPK_KERNEL(small_topk_16_f32, float, load_value<float>, store_value<float>, 16)
SMALL_TOPK_KERNEL(small_topk_16_f16, half, load_value<half>, store_value<half>, 16)
SMALL_TOPK_KERNEL(small_topk_16_bf16, ushort, load_value_bf16, store_value_bf16, 16)

// Fused deterministic beam-search selection. One threadgroup owns a model
// batch row and processes all beams. The FP16 rounding after log-softmax and
// score addition intentionally matches the materialized operator sequence.
// Keep separate 8- and 16-candidate entry points so the common beam-4 path
// does not pay the register cost required by beam 5 (which requests k=10).
template <uint MaxK>
static inline void fused_beam_search_topk_impl(
                 device const half* logits,
                 device const half* beam_scores,
                 device half* values,
                 device int* indices,
                 constant BeamSearchTopKArgs& args,
                 threadgroup float* shared_values,
                 threadgroup uint* shared_indices,
                 threadgroup float* beam_candidates,
                 threadgroup uint* beam_candidate_indices,
                 uint batch,
                 uint tid,
                 uint nt) {
  if (batch >= args.batch_size) return;
  for (uint beam = 0; beam < args.beam_size; ++beam) {
    const uint row = batch * args.beam_size + beam;
    const uint row_offset = row * args.vocabulary_size;
    float local_maximum = -INFINITY;
    for (uint column = tid; column < args.vocabulary_size; column += nt)
      local_maximum = max(local_maximum, float(logits[row_offset + column]));
    shared_values[tid] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
      if (tid < stride)
        shared_values[tid] = max(shared_values[tid], shared_values[tid + stride]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float maximum = shared_values[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_values[MaxK];
    uint local_indices[MaxK];
    for (uint rank = 0; rank < MaxK; ++rank) {
      local_values[rank] = -INFINITY;
      local_indices[rank] = UINT_MAX;
    }
    float local_sum = 0.0f;
    for (uint column = tid; column < args.vocabulary_size; column += nt) {
      const float candidate = float(logits[row_offset + column]);
      local_sum += exp(candidate - maximum);
      uint insert = args.k;
      for (uint rank = 0; rank < args.k; ++rank) {
        if (topk_better(candidate, column, local_values[rank], local_indices[rank])) {
          insert = rank;
          break;
        }
      }
      if (insert < args.k) {
        for (uint rank = args.k - 1; rank > insert; --rank) {
          local_values[rank] = local_values[rank - 1];
          local_indices[rank] = local_indices[rank - 1];
        }
        local_values[insert] = candidate;
        local_indices[insert] = column;
      }
    }
    shared_values[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) shared_values[tid] += shared_values[tid + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float log_sum = log(shared_values[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rank = 0; rank < args.k; ++rank) {
      const half normalized = half(local_values[0] - maximum - log_sum);
      const half scored = half(float(normalized) + float(beam_scores[row]));
      shared_values[tid] = float(scored);
      shared_indices[tid] = beam * args.vocabulary_size + local_indices[0];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
        if (tid < stride
            && topk_better(shared_values[tid + stride], shared_indices[tid + stride],
                           shared_values[tid], shared_indices[tid])) {
          shared_values[tid] = shared_values[tid + stride];
          shared_indices[tid] = shared_indices[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (tid == 0) {
        beam_candidates[beam * args.k + rank] = shared_values[0];
        beam_candidate_indices[beam * args.k + rank] = shared_indices[0];
      }
      const uint selected_column = shared_indices[0] - beam * args.vocabulary_size;
      if (local_indices[0] == selected_column) {
        for (uint next = 1; next < args.k; ++next) {
          local_values[next - 1] = local_values[next];
          local_indices[next - 1] = local_indices[next];
        }
        local_values[args.k - 1] = -INFINITY;
        local_indices[args.k - 1] = UINT_MAX;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid == 0) {
    float best_values[MaxK];
    uint best_indices[MaxK];
    for (uint rank = 0; rank < MaxK; ++rank) {
      best_values[rank] = -INFINITY;
      best_indices[rank] = UINT_MAX;
    }
    const uint candidate_count = args.beam_size * args.k;
    for (uint candidate_id = 0; candidate_id < candidate_count; ++candidate_id) {
      const float candidate = beam_candidates[candidate_id];
      const uint candidate_index = beam_candidate_indices[candidate_id];
      uint insert = args.k;
      for (uint rank = 0; rank < args.k; ++rank) {
        if (topk_better(candidate, candidate_index,
                        best_values[rank], best_indices[rank])) {
          insert = rank;
          break;
        }
      }
      if (insert < args.k) {
        for (uint rank = args.k - 1; rank > insert; --rank) {
          best_values[rank] = best_values[rank - 1];
          best_indices[rank] = best_indices[rank - 1];
        }
        best_values[insert] = candidate;
        best_indices[insert] = candidate_index;
      }
    }
    for (uint rank = 0; rank < args.k; ++rank) {
      values[batch * args.k + rank] = half(best_values[rank]);
      indices[batch * args.k + rank] = int(best_indices[rank]);
    }
  }
}

// The wider candidate path avoids one full threadgroup reduction per rank.
// Each SIMD group selects its local TopK with shuffle reductions, then thread
// zero merges the small list of SIMD-group candidates. This is substantially
// cheaper for beam 5 (5 beams x 10 candidates) than 50 barrier-heavy
// threadgroup reductions per decoding step.
template <uint MaxK>
static inline void fused_beam_search_topk_simd_impl(
                 device const half* logits,
                 device const half* beam_scores,
                 device half* values,
                 device int* indices,
                 constant BeamSearchTopKArgs& args,
                 threadgroup float* shared_values,
                 threadgroup uint* shared_indices,
                 threadgroup float* beam_candidates,
                 threadgroup uint* beam_candidate_indices,
                 uint batch,
                 uint tid,
                 uint nt,
                 uint lane,
                 uint simd_id) {
  if (batch >= args.batch_size) return;
  const uint simd_width = 32;
  const uint num_simdgroups = nt / simd_width;

  for (uint beam = 0; beam < args.beam_size; ++beam) {
    const uint row = batch * args.beam_size + beam;
    const uint row_offset = row * args.vocabulary_size;
    float local_maximum = -INFINITY;
    for (uint column = tid; column < args.vocabulary_size; column += nt)
      local_maximum = max(local_maximum, float(logits[row_offset + column]));
    shared_values[tid] = local_maximum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
      if (tid < stride)
        shared_values[tid] = max(shared_values[tid], shared_values[tid + stride]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float maximum = shared_values[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_values[MaxK];
    uint local_indices[MaxK];
    for (uint rank = 0; rank < MaxK; ++rank) {
      local_values[rank] = -INFINITY;
      local_indices[rank] = UINT_MAX;
    }
    float local_sum = 0.0f;
    for (uint column = tid; column < args.vocabulary_size; column += nt) {
      const float candidate = float(logits[row_offset + column]);
      local_sum += exp(candidate - maximum);
      uint insert = args.k;
      for (uint rank = 0; rank < args.k; ++rank) {
        if (topk_better(candidate, column, local_values[rank], local_indices[rank])) {
          insert = rank;
          break;
        }
      }
      if (insert < args.k) {
        for (uint rank = args.k - 1; rank > insert; --rank) {
          local_values[rank] = local_values[rank - 1];
          local_indices[rank] = local_indices[rank - 1];
        }
        local_values[insert] = candidate;
        local_indices[insert] = column;
      }
    }
    shared_values[tid] = local_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
      if (tid < stride) shared_values[tid] += shared_values[tid + stride];
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float log_sum = log(shared_values[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rank = 0; rank < args.k; ++rank) {
      const half normalized = half(local_values[0] - maximum - log_sum);
      const half scored = half(float(normalized) + float(beam_scores[row]));
      float candidate_value = float(scored);
      uint candidate_index = local_indices[0];
      for (uint offset = simd_width >> 1; offset > 0; offset >>= 1) {
        const float other_value = simd_shuffle_down(candidate_value, offset);
        const uint other_index = simd_shuffle_down(candidate_index, offset);
        if (lane + offset < simd_width
            && topk_better(other_value, other_index,
                           candidate_value, candidate_index)) {
          candidate_value = other_value;
          candidate_index = other_index;
        }
      }
      candidate_value = simd_broadcast_first(candidate_value);
      candidate_index = simd_broadcast_first(candidate_index);
      if (lane == 0) {
        const uint candidate_offset = simd_id * args.k + rank;
        shared_values[candidate_offset] = candidate_value;
        shared_indices[candidate_offset] = candidate_index;
      }
      if (local_indices[0] == candidate_index) {
        for (uint next = 1; next < args.k; ++next) {
          local_values[next - 1] = local_values[next];
          local_indices[next - 1] = local_indices[next];
        }
        local_values[args.k - 1] = -INFINITY;
        local_indices[args.k - 1] = UINT_MAX;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      float best_values[MaxK];
      uint best_indices[MaxK];
      for (uint rank = 0; rank < MaxK; ++rank) {
        best_values[rank] = -INFINITY;
        best_indices[rank] = UINT_MAX;
      }
      const uint candidate_count = num_simdgroups * args.k;
      for (uint candidate_id = 0; candidate_id < candidate_count; ++candidate_id) {
        const float candidate = shared_values[candidate_id];
        const uint candidate_index = shared_indices[candidate_id];
        uint insert = args.k;
        for (uint rank = 0; rank < args.k; ++rank) {
          if (topk_better(candidate, candidate_index,
                          best_values[rank], best_indices[rank])) {
            insert = rank;
            break;
          }
        }
        if (insert < args.k) {
          for (uint rank = args.k - 1; rank > insert; --rank) {
            best_values[rank] = best_values[rank - 1];
            best_indices[rank] = best_indices[rank - 1];
          }
          best_values[insert] = candidate;
          best_indices[insert] = candidate_index;
        }
      }
      for (uint rank = 0; rank < args.k; ++rank) {
        beam_candidates[beam * args.k + rank] = best_values[rank];
        beam_candidate_indices[beam * args.k + rank]
          = beam * args.vocabulary_size + best_indices[rank];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0) {
    float best_values[MaxK];
    uint best_indices[MaxK];
    for (uint rank = 0; rank < MaxK; ++rank) {
      best_values[rank] = -INFINITY;
      best_indices[rank] = UINT_MAX;
    }
    const uint candidate_count = args.beam_size * args.k;
    for (uint candidate_id = 0; candidate_id < candidate_count; ++candidate_id) {
      const float candidate = beam_candidates[candidate_id];
      const uint candidate_index = beam_candidate_indices[candidate_id];
      uint insert = args.k;
      for (uint rank = 0; rank < args.k; ++rank) {
        if (topk_better(candidate, candidate_index,
                        best_values[rank], best_indices[rank])) {
          insert = rank;
          break;
        }
      }
      if (insert < args.k) {
        for (uint rank = args.k - 1; rank > insert; --rank) {
          best_values[rank] = best_values[rank - 1];
          best_indices[rank] = best_indices[rank - 1];
        }
        best_values[insert] = candidate;
        best_indices[insert] = candidate_index;
      }
    }
    for (uint rank = 0; rank < args.k; ++rank) {
      values[batch * args.k + rank] = half(best_values[rank]);
      indices[batch * args.k + rank] = int(best_indices[rank]);
    }
  }
}

#define FUSED_BEAM_SEARCH_TOPK_KERNEL(NAME, MAX_K)                                    \
kernel void NAME(device const half* logits [[buffer(0)]],                             \
                 device const half* beam_scores [[buffer(1)]],                       \
                 device half* values [[buffer(2)]],                                  \
                 device int* indices [[buffer(3)]],                                  \
                 constant BeamSearchTopKArgs& args [[buffer(4)]],                    \
                 threadgroup float* shared_values [[threadgroup(0)]],                \
                 threadgroup uint* shared_indices [[threadgroup(1)]],                \
                 threadgroup float* beam_candidates [[threadgroup(2)]],              \
                 threadgroup uint* beam_candidate_indices [[threadgroup(3)]],        \
                 uint batch [[threadgroup_position_in_grid]],                        \
                 uint tid [[thread_index_in_threadgroup]],                           \
                 uint nt [[threads_per_threadgroup]]) {                              \
  fused_beam_search_topk_impl<MAX_K>(logits, beam_scores, values, indices, args,      \
                                      shared_values, shared_indices, beam_candidates, \
                                      beam_candidate_indices, batch, tid, nt);        \
}

FUSED_BEAM_SEARCH_TOPK_KERNEL(fused_beam_search_topk_f16, 8)

#define FUSED_BEAM_SEARCH_TOPK_SIMD_KERNEL(NAME, MAX_K)                               \
kernel void NAME(device const half* logits [[buffer(0)]],                             \
                 device const half* beam_scores [[buffer(1)]],                       \
                 device half* values [[buffer(2)]],                                  \
                 device int* indices [[buffer(3)]],                                  \
                 constant BeamSearchTopKArgs& args [[buffer(4)]],                    \
                 threadgroup float* shared_values [[threadgroup(0)]],                \
                 threadgroup uint* shared_indices [[threadgroup(1)]],                \
                 threadgroup float* beam_candidates [[threadgroup(2)]],              \
                 threadgroup uint* beam_candidate_indices [[threadgroup(3)]],        \
                 uint batch [[threadgroup_position_in_grid]],                        \
                 uint tid [[thread_index_in_threadgroup]],                           \
                 uint nt [[threads_per_threadgroup]],                                \
                 uint lane [[thread_index_in_simdgroup]],                            \
                 uint simd_id [[simdgroup_index_in_threadgroup]]) {                  \
  fused_beam_search_topk_simd_impl<MAX_K>(                                            \
    logits, beam_scores, values, indices, args, shared_values, shared_indices,        \
    beam_candidates, beam_candidate_indices, batch, tid, nt, lane, simd_id);          \
}

FUSED_BEAM_SEARCH_TOPK_SIMD_KERNEL(fused_beam_search_topk_10_f16, 10)
FUSED_BEAM_SEARCH_TOPK_SIMD_KERNEL(fused_beam_search_topk_16_f16, 16)

#define GATHER_KERNEL(NAME, TYPE)                                                     \
kernel void NAME(device const TYPE* input [[buffer(0)]],                              \
                 device const int* indices [[buffer(1)]],                             \
                 device TYPE* output [[buffer(2)]],                                   \
                 constant GatherArgs& args [[buffer(3)]],                             \
                 uint gid [[thread_position_in_grid]]) {                              \
  ulong out = (ulong)gid;                                                              \
  ulong total = args.num_indices * args.copy_size;                                     \
  if (out >= total) return;                                                            \
  ulong index_id = out / args.copy_size;                                               \
  ulong within = out - index_id * args.copy_size;                                      \
  ulong batch = index_id / args.num_indices_per_batch;                                 \
  ulong source = batch * args.batch_stride + ulong(indices[index_id]) * args.copy_size;\
  output[out] = input[source + within];                                                 \
}

GATHER_KERNEL(gather_f32, float)
GATHER_KERNEL(gather_f16, half)
GATHER_KERNEL(gather_bf16, ushort)
GATHER_KERNEL(gather_i8, char)
GATHER_KERNEL(gather_i16, short)
GATHER_KERNEL(gather_i32, int)

// Gather rows as contiguous vector blocks. The generic one-thread-per-element
// kernel divides by copy_size for every value, which is particularly costly
// when beam cache rows contain tens of thousands of FP16 elements.
#define GATHER_BLOCK_VEC4_KERNEL(NAME, TYPE4)                                        \
kernel void NAME(device const TYPE4* input [[buffer(0)]],                            \
                 device const int* indices [[buffer(1)]],                            \
                 device TYPE4* output [[buffer(2)]],                                 \
                 constant GatherBlockArgs& args [[buffer(3)]],                       \
                 uint index_id [[threadgroup_position_in_grid]],                     \
                 uint tid [[thread_index_in_threadgroup]],                           \
                 uint nt [[threads_per_threadgroup]]) {                              \
  if (index_id >= args.num_indices) return;                                          \
  const uint batch = index_id / args.num_indices_per_batch;                          \
  const uint source = batch * args.batch_stride_vectors                             \
                      + uint(indices[index_id]) * args.copy_vectors;                 \
  const uint destination = index_id * args.copy_vectors;                             \
  for (uint v = tid; v < args.copy_vectors; v += nt)                                \
    output[destination + v] = input[source + v];                                     \
}

GATHER_BLOCK_VEC4_KERNEL(gather_block_vec4_f16, half4)

#define CONCAT2_KERNEL(NAME, TYPE)                                                    \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                 \
                 device const TYPE* b [[buffer(1)]],                                 \
                 device TYPE* output [[buffer(2)]],                                  \
                 constant Concat2Args& args [[buffer(3)]],                           \
                 uint gid [[thread_position_in_grid]]) {                             \
  const ulong out = ulong(gid);                                                      \
  const ulong output_block = args.a_block_size + args.b_block_size;                  \
  const ulong total = args.outer_size * output_block;                                \
  if (out >= total) return;                                                          \
  const ulong outer = out / output_block;                                            \
  const ulong within = out - outer * output_block;                                   \
  output[out] = within < args.a_block_size                                           \
                  ? a[outer * args.a_block_size + within]                            \
                  : b[outer * args.b_block_size + within - args.a_block_size];       \
}

CONCAT2_KERNEL(concat2_f32, float)
CONCAT2_KERNEL(concat2_f16, half)
CONCAT2_KERNEL(concat2_bf16, ushort)
CONCAT2_KERNEL(concat2_i8, char)
CONCAT2_KERNEL(concat2_i16, short)
CONCAT2_KERNEL(concat2_i32, int)

#define SPLIT2_KERNEL(NAME, TYPE)                                                    \
kernel void NAME(device const TYPE* input [[buffer(0)]],                             \
                 device TYPE* a [[buffer(1)]],                                       \
                 device TYPE* b [[buffer(2)]],                                       \
                 constant Split2Args& args [[buffer(3)]],                            \
                 uint gid [[thread_position_in_grid]]) {                             \
  const ulong input_block = args.a_block_size + args.b_block_size;                   \
  const ulong total = args.outer_size * input_block;                                 \
  const ulong index = ulong(gid);                                                    \
  if (index >= total) return;                                                        \
  const ulong outer = index / input_block;                                           \
  const ulong within = index - outer * input_block;                                  \
  if (within < args.a_block_size)                                                    \
    a[outer * args.a_block_size + within] = input[index];                            \
  else                                                                               \
    b[outer * args.b_block_size + within - args.a_block_size] = input[index];        \
}

SPLIT2_KERNEL(split2_f32, float)
SPLIT2_KERNEL(split2_f16, half)
SPLIT2_KERNEL(split2_bf16, ushort)
SPLIT2_KERNEL(split2_i8, char)
SPLIT2_KERNEL(split2_i16, short)
SPLIT2_KERNEL(split2_i32, int)

// Split the fused QKV/Z/B/A and Q/K/V/gate projections in one dispatch.
#define SPLIT4_KERNEL(NAME, TYPE)                                                    \
kernel void NAME(device const TYPE* input [[buffer(0)]],                             \
                 device TYPE* a [[buffer(1)]],                                       \
                 device TYPE* b [[buffer(2)]],                                       \
                 device TYPE* c [[buffer(3)]],                                       \
                 device TYPE* d [[buffer(4)]],                                       \
                 constant ulong* sizes [[buffer(5)]],                                \
                 uint gid [[thread_position_in_grid]]) {                             \
  const ulong ab = sizes[0] + sizes[1], abc = ab + sizes[2];                         \
  const ulong width = abc + sizes[3], row = gid / width, col = gid % width;          \
  if (col < sizes[0]) a[row * sizes[0] + col] = input[gid];                          \
  else if (col < ab) b[row * sizes[1] + col - sizes[0]] = input[gid];                \
  else if (col < abc) c[row * sizes[2] + col - ab] = input[gid];                     \
  else d[row * sizes[3] + col - abc] = input[gid];                                   \
}

SPLIT4_KERNEL(split4_f32, float)
SPLIT4_KERNEL(split4_f16, half)
SPLIT4_KERNEL(split4_bf16, ushort)
SPLIT4_KERNEL(split4_i8, char)
SPLIT4_KERNEL(split4_i16, short)
SPLIT4_KERNEL(split4_i32, int)

#define SPLIT3_KERNEL(NAME, TYPE)                                                    \
kernel void NAME(device const TYPE* input [[buffer(0)]],                             \
                 device TYPE* a [[buffer(1)]],                                       \
                 device TYPE* b [[buffer(2)]],                                       \
                 device TYPE* c [[buffer(3)]],                                       \
                 constant Split3Args& args [[buffer(4)]],                            \
                 uint gid [[thread_position_in_grid]]) {                             \
  const ulong ab_block = args.a_block_size + args.b_block_size;                      \
  const ulong input_block = ab_block + args.c_block_size;                            \
  const ulong total = args.outer_size * input_block;                                 \
  const ulong index = ulong(gid);                                                    \
  if (index >= total) return;                                                        \
  const ulong outer = index / input_block;                                           \
  const ulong within = index - outer * input_block;                                  \
  if (within < args.a_block_size) {                                                  \
    a[outer * args.a_block_size + within] = input[index];                            \
  } else if (within < ab_block) {                                                    \
    b[outer * args.b_block_size + within - args.a_block_size] = input[index];        \
  } else {                                                                           \
    c[outer * args.c_block_size + within - ab_block] = input[index];                 \
  }                                                                                  \
}

SPLIT3_KERNEL(split3_f32, float)
SPLIT3_KERNEL(split3_f16, half)
SPLIT3_KERNEL(split3_bf16, ushort)
SPLIT3_KERNEL(split3_i8, char)
SPLIT3_KERNEL(split3_i16, short)
SPLIT3_KERNEL(split3_i32, int)

#define TILE_KERNEL(NAME, TYPE)                                                       \
kernel void NAME(device const TYPE* input [[buffer(0)]],                              \
                 device TYPE* output [[buffer(1)]],                                   \
                 constant TileArgs& args [[buffer(2)]],                               \
                 uint gid [[thread_position_in_grid]]) {                              \
  ulong out = (ulong)gid;                                                              \
  ulong group = args.num_tiles * args.inner_size;                                      \
  ulong total = args.outer_size * group;                                               \
  if (out >= total) return;                                                            \
  ulong outer = out / group;                                                           \
  ulong within = out % args.inner_size;                                                \
  output[out] = input[outer * args.inner_size + within];                               \
}

TILE_KERNEL(tile_f32, float)
TILE_KERNEL(tile_f16, half)
TILE_KERNEL(tile_bf16, ushort)
TILE_KERNEL(tile_i8, char)
TILE_KERNEL(tile_i16, short)
TILE_KERNEL(tile_i32, int)

#define BIAS_ADD_KERNEL(NAME, TYPE, LOAD, STORE)                                      \
kernel void NAME(device const TYPE* bias [[buffer(0)]],                               \
                 device const TYPE* value [[buffer(1)]],                              \
                 device const TYPE* residual [[buffer(2)]],                           \
                 device TYPE* output [[buffer(3)]],                                   \
                 constant BiasAddArgs& args [[buffer(4)]],                            \
                 uint gid [[thread_position_in_grid]]) {                              \
  ulong i = (ulong)gid;                                                                \
  if (i >= args.value_size) return;                                                    \
  ulong bias_index = args.block_broadcast                                              \
    ? (i / args.block) % args.bias_size                                                 \
    : i % args.bias_size;                                                               \
  float result = LOAD(value, i) + LOAD(bias, bias_index);                              \
  if (args.has_residual) result += LOAD(residual, i);                                  \
  if (args.activation >= 0) result = apply_unary(result, uint(args.activation));       \
  STORE(output, i, result);                                                            \
}

BIAS_ADD_KERNEL(bias_add_f32, float, load_value<float>, store_value<float>)
BIAS_ADD_KERNEL(bias_add_f16, half, load_value<half>, store_value<half>)
BIAS_ADD_KERNEL(bias_add_bf16, ushort, load_value_bf16, store_value_bf16)

#define BROADCAST_KERNEL(NAME, TYPE, LOAD, STORE, REVERSE_SUBTRACT)                    \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                   \
                 device const TYPE* b [[buffer(1)]],                                   \
                 device TYPE* c [[buffer(2)]],                                         \
                 constant BroadcastArgs& args [[buffer(3)]],                           \
                 uint gid [[thread_position_in_grid]]) {                               \
  ulong i = (ulong)gid;                                                                 \
  if (i >= args.b_size) return;                                                         \
  ulong ai = 0;                                                                         \
  if (args.mode == 0) {                                                                 \
    ai = i % args.a_size;                                                               \
  } else if (args.mode == 1) {                                                          \
    ulong depth = args.a_size == 0 ? 0 : args.b_size / args.a_size;                     \
    ai = depth == 0 ? 0 : i / depth;                                                    \
  } else {                                                                              \
    ai = (i / args.block) % args.a_size;                                                 \
  }                                                                                     \
  if (REVERSE_SUBTRACT)                                                                \
    STORE(c, i, LOAD(b, i) - LOAD(a, ai));                                              \
  else                                                                                 \
    STORE(c, i, apply_binary(LOAD(a, ai), LOAD(b, i), args.op));                         \
}

BROADCAST_KERNEL(broadcast_f32, float, load_value<float>, store_value<float>, false)
BROADCAST_KERNEL(broadcast_f16, half, load_value<half>, store_value<half>, false)
BROADCAST_KERNEL(broadcast_bf16, ushort, load_value_bf16, store_value_bf16, false)
BROADCAST_KERNEL(broadcast_reverse_sub_f32, float, load_value<float>, store_value<float>, true)
BROADCAST_KERNEL(broadcast_reverse_sub_f16, half, load_value<half>, store_value<half>, true)
BROADCAST_KERNEL(broadcast_reverse_sub_bf16, ushort, load_value_bf16, store_value_bf16, true)

#define QUANTIZE_KERNEL(NAME, TYPE, LOAD)                                                \
kernel void NAME(device const TYPE* input [[buffer(0)]],                                \
                 device char* output [[buffer(1)]],                                     \
                 device float* scales [[buffer(2)]],                                    \
                 constant QuantizeArgs& args [[buffer(3)]],                             \
                 threadgroup float* scratch [[threadgroup(0)]],                         \
                 uint row [[threadgroup_position_in_grid]],                             \
                 uint tid [[thread_index_in_threadgroup]],                              \
                 uint nt [[threads_per_threadgroup]]) {                                 \
  if ((ulong)row >= args.batch_size) return;                                            \
  const ulong offset = (ulong)row * args.depth;                                         \
  float maximum = 0.0f;                                                                 \
  for (ulong i = (ulong)tid; i < args.depth; i += (ulong)nt)                            \
    maximum = max(maximum, fabs(LOAD(input, offset + i)));                              \
  scratch[tid] = maximum;                                                               \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                      \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                               \
    if (tid < stride) scratch[tid] = max(scratch[tid], scratch[tid + stride]);           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                    \
  }                                                                                     \
  if (tid == 0) {                                                                       \
    const float scale = scratch[0] == 0.0f ? 1.0f : 127.0f / scratch[0];                \
    scratch[0] = scale;                                                                 \
    scales[row] = scale;                                                                \
  }                                                                                     \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                      \
  const float scale = scratch[0];                                                       \
  for (ulong i = (ulong)tid; i < args.depth; i += (ulong)nt) {                          \
    float value = LOAD(input, offset + i) * scale;                                      \
    if (args.round_before_cast) value = rint(value);                                    \
    value = clamp(value, -127.0f, 127.0f);                                              \
    output[offset + i] = char(value);                                                   \
  }                                                                                     \
}

QUANTIZE_KERNEL(quantize_f32, float, load_value<float>)
QUANTIZE_KERNEL(quantize_f16, half, load_value<half>)
QUANTIZE_KERNEL(quantize_bf16, ushort, load_value_bf16)

#define DEQUANTIZE_KERNEL(NAME, TYPE, STORE)                                            \
kernel void NAME(device const char* input [[buffer(0)]],                               \
                 device const float* scales [[buffer(1)]],                             \
                 device TYPE* output [[buffer(2)]],                                    \
                 constant DequantizeArgs& args [[buffer(3)]],                          \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong i = (ulong)gid;                                                          \
  if (i >= args.total) return;                                                         \
  const ulong row = i / args.depth;                                                    \
  STORE(output, i, float(input[i]) / scales[row]);                                     \
}

DEQUANTIZE_KERNEL(dequantize_f32, float, store_value<float>)
DEQUANTIZE_KERNEL(dequantize_f16, half, store_value<half>)
DEQUANTIZE_KERNEL(dequantize_bf16, ushort, store_value_bf16)

#define DEQUANTIZE_GEMM_KERNEL(NAME, TYPE, LOAD, STORE)                                 \
kernel void NAME(device const int* input [[buffer(0)]],                                \
                 device const float* a_scales [[buffer(1)]],                           \
                 device const float* b_scales [[buffer(2)]],                           \
                 device const TYPE* bias [[buffer(3)]],                                \
                 device TYPE* output [[buffer(4)]],                                    \
                 constant DequantizeGemmArgs& args [[buffer(5)]],                      \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong i = (ulong)gid;                                                          \
  const ulong total = args.batch_size * args.depth;                                    \
  if (i >= total) return;                                                              \
  const ulong row = i / args.depth;                                                    \
  const ulong column = i - row * args.depth;                                           \
  const ulong ai = args.a_scale_size == 1 ? 0 : (args.transpose_a ? column : row);     \
  const ulong bi = args.b_scale_size == 1 ? 0 : (args.transpose_b ? column : row);     \
  float value = float(input[i]) / (a_scales[ai] * b_scales[bi]);                       \
  if (args.has_bias) value += LOAD(bias, column);                                      \
  if (args.activation >= 0) value = apply_unary(value, uint(args.activation));         \
  STORE(output, i, value);                                                             \
}

DEQUANTIZE_GEMM_KERNEL(dequantize_gemm_f32, float, load_value<float>, store_value<float>)
DEQUANTIZE_GEMM_KERNEL(dequantize_gemm_f16, half, load_value<half>, store_value<half>)
DEQUANTIZE_GEMM_KERNEL(dequantize_gemm_bf16, ushort, load_value_bf16, store_value_bf16)

// Apple GPU arithmetic throughput is optimized for FP16/FP32 rather than
// scalar integer dot products. For explicit int8_float16 execution, keep the
// model weights compressed but multiply them directly by FP16 activations.
// Weight loads are reused across all rows in the beam/request batch. Separate
// 4/8/16-row variants avoid carrying inactive accumulators when the active
// batch shrinks near the end of beam search.
template <uint RowsPerBlock, uint OutputsPerSimdgroup>
static inline void weight_only_int8_dense_f16_impl(
    device const half* a,
    device const char* b,
    device const float* b_scales,
    device const half* bias,
    device const half* residual,
    device half* output,
    constant Int8DenseArgs& args,
    uint3 group,
    uint lane,
    uint simd_id,
    uint simd_groups) {
  const uint first_row = group.y * RowsPerBlock;
  const uint first_column = (group.x * simd_groups + simd_id)
                            * OutputsPerSimdgroup;

  float sums[RowsPerBlock][OutputsPerSimdgroup];
  #pragma clang loop unroll(full)
  for (uint row_delta = 0; row_delta < RowsPerBlock; ++row_delta) {
    #pragma clang loop unroll(full)
    for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta)
      sums[row_delta][output_delta] = 0.0f;
  }

  if ((args.k & 3u) == 0u) {
    const uint vectors = args.k >> 2;
    for (uint p = lane; p < vectors; p += 32u) {
      float4 weights[OutputsPerSimdgroup];
      #pragma clang loop unroll(full)
      for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
        const uint column = first_column + output_delta;
        weights[output_delta] = column < args.n
          ? float4(int4(reinterpret_cast<device const char4*>(
              b + column * args.k)[p]))
          : float4(0.0f);
      }
      #pragma clang loop unroll(full)
      for (uint row_delta = 0; row_delta < RowsPerBlock; ++row_delta) {
        const uint row = first_row + row_delta;
        if (row < args.m) {
          device const half4* input = reinterpret_cast<device const half4*>(
            a + row * args.k);
          const float4 input_value = float4(input[p]);
          #pragma clang loop unroll(full)
          for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta)
            sums[row_delta][output_delta] += dot(input_value, weights[output_delta]);
        }
      }
    }
  } else {
    for (uint p = lane; p < args.k; p += 32u) {
      float weights[OutputsPerSimdgroup];
      #pragma clang loop unroll(full)
      for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
        const uint column = first_column + output_delta;
        weights[output_delta] = column < args.n
          ? float(b[column * args.k + p])
          : 0.0f;
      }
      #pragma clang loop unroll(full)
      for (uint row_delta = 0; row_delta < RowsPerBlock; ++row_delta) {
        const uint row = first_row + row_delta;
        if (row < args.m) {
          const float input_value = float(a[row * args.k + p]);
          #pragma clang loop unroll(full)
          for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta)
            sums[row_delta][output_delta] += input_value * weights[output_delta];
        }
      }
    }
  }

  #pragma clang loop unroll(full)
  for (uint row_delta = 0; row_delta < RowsPerBlock; ++row_delta) {
    const uint row = first_row + row_delta;
    if (row >= args.m)
      continue;
    #pragma clang loop unroll(full)
    for (uint output_delta = 0; output_delta < OutputsPerSimdgroup; ++output_delta) {
      const uint column = first_column + output_delta;
      if (column >= args.n)
        continue;
      const float sum = simd_sum(sums[row_delta][output_delta]);
      if (lane == 0u) {
        const uint bi = args.b_scale_size == 1u ? 0u : column;
        float value = sum / b_scales[bi];
        if (args.has_bias)
          value += float(bias[column]);
        if (args.activation >= 0)
          value = apply_unary(value, uint(args.activation));
        value = float(half(value));
        const uint index = row * args.n + column;
        if (args.has_residual)
          value += float(residual[index]);
        output[index] = half(value);
      }
    }
  }
}

#define WEIGHT_ONLY_INT8_DENSE_KERNEL(NAME, ROWS, OUTPUTS)                            \
kernel void NAME(device const half* a [[buffer(0)]],                                  \
                 device const char* b [[buffer(1)]],                                  \
                 device const float* b_scales [[buffer(2)]],                          \
                 device const half* bias [[buffer(3)]],                               \
                 device const half* residual [[buffer(4)]],                           \
                 device half* output [[buffer(5)]],                                   \
                 constant Int8DenseArgs& args [[buffer(6)]],                          \
                 uint3 group [[threadgroup_position_in_grid]],                        \
                 uint lane [[thread_index_in_simdgroup]],                             \
                 uint simd_id [[simdgroup_index_in_threadgroup]],                     \
                 uint simd_groups [[simdgroups_per_threadgroup]]) {                   \
  weight_only_int8_dense_f16_impl<ROWS, OUTPUTS>(                                     \
    a, b, b_scales, bias, residual, output, args, group, lane, simd_id, simd_groups); \
}

WEIGHT_ONLY_INT8_DENSE_KERNEL(weight_only_int8_dense_m4_f16, 4, 2)
WEIGHT_ONLY_INT8_DENSE_KERNEL(weight_only_int8_dense_m8_f16, 8, 2)
WEIGHT_ONLY_INT8_DENSE_KERNEL(weight_only_int8_dense_m16_f16, 16, 1)

#define MEDIAN_FILTER_KERNEL(NAME, TYPE, LOAD, STORE)                                  \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device TYPE* output [[buffer(1)]],                                    \
                 constant MedianFilterArgs& args [[buffer(2)]],                        \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong index = (ulong)gid;                                                      \
  if (index >= args.total) return;                                                     \
  const long rank = long(args.width / 2);                                              \
  const long column = long(index % args.depth);                                        \
  const ulong row_offset = (index / args.depth) * args.depth;                          \
  float window[129];                                                                   \
  for (long k = -rank; k <= rank; ++k) {                                               \
    long read = abs(column + k);                                                       \
    if (read >= long(args.depth)) read = 2 * long(args.depth) - read - 2;              \
    window[k + rank] = LOAD(input, row_offset + ulong(read));                          \
  }                                                                                    \
  for (ulong i = 1; i < args.width; ++i) {                                             \
    const float key = window[i];                                                       \
    long j = long(i) - 1;                                                             \
    while (j >= 0 && window[j] > key) {                                                \
      window[j + 1] = window[j];                                                       \
      --j;                                                                            \
    }                                                                                  \
    window[j + 1] = key;                                                              \
  }                                                                                    \
  STORE(output, index, window[rank]);                                                  \
}

MEDIAN_FILTER_KERNEL(median_filter_f32, float, load_value<float>, store_value<float>)
MEDIAN_FILTER_KERNEL(median_filter_f16, half, load_value<half>, store_value<half>)
MEDIAN_FILTER_KERNEL(median_filter_bf16, ushort, load_value_bf16, store_value_bf16)

kernel void pad1d_f32(device const float* input [[buffer(0)]],
                      device float* output [[buffer(1)]],
                      constant Pad1DArgs& args [[buffer(2)]],
                      uint gid [[thread_position_in_grid]]) {
  const ulong index = (ulong)gid;
  if (index >= args.total) return;
  const ulong row = index / args.out_len;
  const long p = long(index % args.out_len);
  const long n = long(args.n);
  long x = p - long(args.left);
  if (x < 0) {
    x = -x;                  // mirror around index 0
  } else if (x >= n) {
    x = 2 * (n - 1) - x;     // mirror around index n - 1
  }
  output[index] = input[row * args.n + ulong(x)];
}

#define ALIBI_ADD_KERNEL(NAME, TYPE, LOAD, STORE)                                      \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device const TYPE* alibi [[buffer(1)]],                               \
                 device TYPE* output [[buffer(2)]],                                    \
                 constant AlibiArgs& args [[buffer(3)]],                               \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong i = (ulong)gid;                                                          \
  if (i >= args.total) return;                                                         \
  const ulong key = i % args.key_length;                                               \
  const ulong query_row = i / args.key_length;                                         \
  const ulong head = (query_row / args.query_length) % args.num_heads;                 \
  const ulong alibi_i = head * args.cached_key_length + args.alibi_offset + key;        \
  STORE(output, i, LOAD(input, i) + LOAD(alibi, alibi_i));                             \
}

ALIBI_ADD_KERNEL(alibi_add_f32, float, load_value<float>, store_value<float>)
ALIBI_ADD_KERNEL(alibi_add_f16, half, load_value<half>, store_value<half>)
ALIBI_ADD_KERNEL(alibi_add_bf16, ushort, load_value_bf16, store_value_bf16)

static inline uint random_hash(uint x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

static inline float random_uniform(ulong seed, ulong counter, ulong index) {
  const uint mixed = random_hash(uint(seed) ^ uint(seed >> 32) ^
                                 uint(counter + index) ^ uint((counter + index) >> 32));
  return (float(mixed >> 8) + 1.0f) * (1.0f / 16777217.0f);
}

#define MULTINOMIAL_KERNEL(NAME, TYPE, LOAD)                                           \
kernel void NAME(device const TYPE* probabilities [[buffer(0)]],                      \
                 device int* output [[buffer(1)]],                                     \
                 constant RandomArgs& args [[buffer(2)]],                              \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong sample = (ulong)gid;                                                     \
  if (sample >= args.total) return;                                                    \
  const ulong row = sample / args.sample_size;                                         \
  const ulong offset = row * args.depth;                                               \
  float total = 0.0f;                                                                  \
  for (ulong i = 0; i < args.depth; ++i) total += max(LOAD(probabilities, offset + i), 0.0f); \
  const float target = random_uniform(args.seed, args.counter, sample) * total;         \
  float cumulative = 0.0f;                                                             \
  int selected = int(args.depth - 1);                                                  \
  for (ulong i = 0; i < args.depth; ++i) {                                             \
    cumulative += max(LOAD(probabilities, offset + i), 0.0f);                          \
    if (cumulative >= target) { selected = int(i); break; }                            \
  }                                                                                    \
  output[sample] = selected;                                                           \
}

MULTINOMIAL_KERNEL(multinomial_f32, float, load_value<float>)
MULTINOMIAL_KERNEL(multinomial_f16, half, load_value<half>)
MULTINOMIAL_KERNEL(multinomial_bf16, ushort, load_value_bf16)

#define GUMBEL_NOISE_KERNEL(NAME, TYPE, LOAD, STORE)                                   \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device TYPE* output [[buffer(1)]],                                    \
                 constant RandomArgs& args [[buffer(2)]],                              \
                 uint gid [[thread_position_in_grid]]) {                               \
  const ulong i = (ulong)gid;                                                          \
  if (i >= args.total) return;                                                         \
  const float noise = -log(random_uniform(args.seed, args.counter, i));                \
  STORE(output, i, LOAD(input, i) + noise);                                            \
}

GUMBEL_NOISE_KERNEL(gumbel_noise_f32, float, load_value<float>, store_value<float>)
GUMBEL_NOISE_KERNEL(gumbel_noise_f16, half, load_value<half>, store_value<half>)
GUMBEL_NOISE_KERNEL(gumbel_noise_bf16, ushort, load_value_bf16, store_value_bf16)

#define TRANSPOSE_2D_KERNEL(NAME, TYPE)                                                \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                   \
                 device TYPE* b [[buffer(1)]],                                         \
                 constant Transpose2DArgs& args [[buffer(2)]],                         \
                 uint gid [[thread_position_in_grid]]) {                               \
  ulong i = (ulong)gid;                                                                 \
  ulong size = args.rows * args.cols;                                                   \
  if (i >= size) return;                                                                \
  ulong r = i / args.cols;                                                              \
  ulong c = i - r * args.cols;                                                         \
  b[c * args.rows + r] = a[i];                                                         \
}

TRANSPOSE_2D_KERNEL(transpose_2d_f32, float)
TRANSPOSE_2D_KERNEL(transpose_2d_f16, half)
TRANSPOSE_2D_KERNEL(transpose_2d_bf16, ushort)

#define TRANSPOSE_3D_KERNEL(NAME, TYPE)                                                \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                   \
                 device TYPE* b [[buffer(1)]],                                         \
                 constant TransposeNDArgs& args [[buffer(2)]],                         \
                 uint gid [[thread_position_in_grid]]) {                               \
  ulong bd0 = args.p0 == 0 ? args.d0 : (args.p0 == 1 ? args.d1 : args.d2);             \
  ulong bd1 = args.p1 == 0 ? args.d0 : (args.p1 == 1 ? args.d1 : args.d2);             \
  ulong bd2 = args.p2 == 0 ? args.d0 : (args.p2 == 1 ? args.d1 : args.d2);             \
  ulong size = bd0 * bd1 * bd2;                                                        \
  ulong idx = (ulong)gid;                                                               \
  if (idx >= size) return;                                                              \
  ulong i0 = idx / (bd1 * bd2);                                                        \
  ulong rem = idx - i0 * bd1 * bd2;                                                    \
  ulong i1 = rem / bd2;                                                                \
  ulong i2 = rem - i1 * bd2;                                                           \
  ulong src[3] = {0, 0, 0};                                                            \
  src[args.p0] = i0;                                                                    \
  src[args.p1] = i1;                                                                    \
  src[args.p2] = i2;                                                                    \
  ulong aidx = src[0] * args.d1 * args.d2 + src[1] * args.d2 + src[2];                 \
  b[idx] = a[aidx];                                                                     \
}

TRANSPOSE_3D_KERNEL(transpose_3d_f32, float)
TRANSPOSE_3D_KERNEL(transpose_3d_f16, half)
TRANSPOSE_3D_KERNEL(transpose_3d_bf16, ushort)

#define TRANSPOSE_4D_KERNEL(NAME, TYPE)                                                \
kernel void NAME(device const TYPE* a [[buffer(0)]],                                   \
                 device TYPE* b [[buffer(1)]],                                         \
                 constant TransposeNDArgs& args [[buffer(2)]],                         \
                 uint gid [[thread_position_in_grid]]) {                               \
  ulong dims[4] = {args.d0, args.d1, args.d2, args.d3};                                \
  ulong perm[4] = {args.p0, args.p1, args.p2, args.p3};                                \
  ulong bd0 = dims[perm[0]];                                                           \
  ulong bd1 = dims[perm[1]];                                                           \
  ulong bd2 = dims[perm[2]];                                                           \
  ulong bd3 = dims[perm[3]];                                                           \
  ulong size = bd0 * bd1 * bd2 * bd3;                                                  \
  ulong idx = (ulong)gid;                                                               \
  if (idx >= size) return;                                                              \
  ulong i0 = idx / (bd1 * bd2 * bd3);                                                  \
  ulong rem0 = idx - i0 * bd1 * bd2 * bd3;                                             \
  ulong i1 = rem0 / (bd2 * bd3);                                                       \
  ulong rem1 = rem0 - i1 * bd2 * bd3;                                                  \
  ulong i2 = rem1 / bd3;                                                               \
  ulong i3 = rem1 - i2 * bd3;                                                          \
  ulong src[4] = {0, 0, 0, 0};                                                         \
  src[perm[0]] = i0;                                                                    \
  src[perm[1]] = i1;                                                                    \
  src[perm[2]] = i2;                                                                    \
  src[perm[3]] = i3;                                                                    \
  ulong aidx = src[0] * args.d1 * args.d2 * args.d3 + src[1] * args.d2 * args.d3 +     \
               src[2] * args.d3 + src[3];                                             \
  b[idx] = a[aidx];                                                                     \
}

TRANSPOSE_4D_KERNEL(transpose_4d_f32, float)
TRANSPOSE_4D_KERNEL(transpose_4d_f16, half)
TRANSPOSE_4D_KERNEL(transpose_4d_bf16, ushort)

// Transformer attention overwhelmingly uses [B, T, H, D] <-> [B, H, T, D].
// Dispatch one threadgroup per contiguous D block so group coordinates replace
// the generic kernel's multiple 64-bit divisions for every scalar value.
#define TRANSPOSE_0213_VEC4_KERNEL(NAME, TYPE4)                                      \
kernel void NAME(device const TYPE4* a [[buffer(0)]],                                \
                 device TYPE4* b [[buffer(1)]],                                      \
                 constant Transpose0213Args& args [[buffer(2)]],                     \
                 uint block [[threadgroup_position_in_grid]],                        \
                 uint tid [[thread_index_in_threadgroup]],                           \
                 uint nt [[threads_per_threadgroup]]) {                              \
  const uint blocks_per_batch = args.d2 * args.d1;                                   \
  const uint batch = block / blocks_per_batch;                                       \
  const uint local = block - batch * blocks_per_batch;                               \
  const uint i2 = local / args.d1;                                                   \
  const uint i1 = local - i2 * args.d1;                                              \
  const uint source_block = (batch * args.d1 + i1) * args.d2 + i2;                   \
  for (ulong v = tid; v < args.d3_vectors; v += nt)                                 \
    b[block * args.d3_vectors + v] = a[source_block * args.d3_vectors + v];          \
}

TRANSPOSE_0213_VEC4_KERNEL(transpose_0213_vec4_f16, half4)
TRANSPOSE_0213_VEC4_KERNEL(transpose_0213_vec4_f32, float4)

#define SOFTMAX_KERNEL(NAME, TYPE, LOAD, STORE)                                        \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device const int* lengths [[buffer(1)]],                              \
                 device TYPE* y [[buffer(2)]],                                         \
                 constant SoftmaxArgs& args [[buffer(3)]],                             \
                 threadgroup float* scratch [[threadgroup(0)]],                        \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  if ((ulong)row >= args.batch_size) return;                                           \
  ulong depth = args.depth;                                                            \
  ulong offset = (ulong)row * depth;                                                   \
  ulong valid = depth;                                                                 \
  if (args.has_lengths) {                                                              \
    int l = lengths[row];                                                              \
    valid = l < 0 ? 0 : min((ulong)l, depth);                                          \
    for (ulong i = (ulong)tid; i < depth; i += (ulong)nt) {                            \
      if (i >= valid) STORE(y, offset + i, 0.0f);                                      \
    }                                                                                  \
  }                                                                                    \
  if (valid == 0) return;                                                              \
  float m = -INFINITY;                                                                 \
  for (ulong i = (ulong)tid; i < valid; i += (ulong)nt) {                              \
    m = max(m, LOAD(x, offset + i));                                                   \
  }                                                                                    \
  scratch[tid] = m;                                                                    \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] = max(scratch[tid], scratch[tid + stride]);         \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  m = scratch[0];                                                                      \
  /* All threads must capture the maximum before scratch is reused for sums. */         \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  float s = 0.0f;                                                                      \
  for (ulong i = (ulong)tid; i < valid; i += (ulong)nt) {                              \
    s += exp(LOAD(x, offset + i) - m);                                                  \
  }                                                                                    \
  scratch[tid] = s;                                                                    \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] += scratch[tid + stride];                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  float log_sum = log(scratch[0]);                                                     \
  for (ulong i = (ulong)tid; i < valid; i += (ulong)nt) {                              \
    float v = LOAD(x, offset + i) - m;                                                 \
    STORE(y, offset + i, args.log_output ? (v - log_sum) : exp(v - log_sum));          \
  }                                                                                    \
}

SOFTMAX_KERNEL(softmax_f32, float, load_value<float>, store_value<float>)
SOFTMAX_KERNEL(softmax_f16, half, load_value<half>, store_value<half>)
SOFTMAX_KERNEL(softmax_bf16, ushort, load_value_bf16, store_value_bf16)

// One threadgroup owns a row. Mask before reducing, and only revisit the
// timestamp range for the stable FP32 logsumexp (no vocabulary-sized scratch).
#define TIMESTAMP_RULES_KERNEL(NAME, TYPE, LOAD, STORE)                              \
kernel void NAME(device TYPE* logits [[buffer(0)]],                                \
                 device const int* rules [[buffer(1)]],                            \
                 constant TimestampRulesArgs& args [[buffer(2)]],                  \
                 threadgroup float* scratch [[threadgroup(0)]],                    \
                 uint row [[threadgroup_position_in_grid]],                        \
                 uint tid [[thread_index_in_threadgroup]],                         \
                 uint nt [[threads_per_threadgroup]],                              \
                 uint lane [[thread_index_in_simdgroup]],                          \
                 uint simd_id [[simdgroup_index_in_threadgroup]],                   \
                 uint simd_groups [[simdgroups_per_threadgroup]]) {                \
  const ulong offset = ulong(row) * args.depth;                                     \
  rules += ulong(row) * 7;                                                         \
  const bool check = rules[6] != 0;                                                \
  float max_text = -INFINITY, max_timestamp = -INFINITY;                            \
  for (ulong i = tid; i < args.depth; i += nt) {                                   \
    bool masked = false;                                                          \
    for (uint r = 0; r < 3; ++r)                                                  \
      masked |= long(i) >= rules[2 * r] && long(i) < rules[2 * r + 1];             \
    if (masked) STORE(logits, offset + i, args.mask_value);                        \
    if (check) {                                                                  \
      const float value = LOAD(logits, offset + i);                               \
      if (i < args.timestamp_begin) max_text = max(max_text, value);              \
      else if (i <= args.timestamp_end)                                          \
        max_timestamp = max(max_timestamp, value);                               \
    }                                                                             \
  }                                                                               \
  if (!check) return;                                                             \
  const float text_partial = simd_max(max_text);                                  \
  const float timestamp_partial = simd_max(max_timestamp);                        \
  if (lane == 0) {                                                                \
    scratch[simd_id] = text_partial;                                              \
    scratch[simd_groups + simd_id] = timestamp_partial;                           \
  }                                                                               \
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);         \
  if (simd_id == 0) {                                                             \
    const float text = simd_max(lane < simd_groups ? scratch[lane] : -INFINITY);   \
    const float timestamp = simd_max(                                             \
      lane < simd_groups ? scratch[simd_groups + lane] : -INFINITY);               \
    if (lane == 0) {                                                              \
      scratch[2 * simd_groups] = text;                                            \
      scratch[2 * simd_groups + 1] = timestamp;                                   \
    }                                                                             \
  }                                                                               \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
  max_timestamp = scratch[2 * simd_groups + 1];                                    \
  float sum = 0;                                                                   \
  if (isfinite(max_timestamp))                                                    \
    for (ulong i = args.timestamp_begin + tid; i <= args.timestamp_end; i += nt)   \
      sum += exp(LOAD(logits, offset + i) - max_timestamp);                        \
  const float sum_partial = simd_sum(sum);                                         \
  if (lane == 0) scratch[simd_id] = sum_partial;                                   \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
  if (simd_id == 0) {                                                             \
    const float total = simd_sum(lane < simd_groups ? scratch[lane] : 0.f);        \
    const float log_mass = isfinite(max_timestamp)                                \
      ? max_timestamp + log(total) : max_timestamp;                               \
    if (lane == 0)                                                                \
      scratch[2 * simd_groups + 2] = log_mass > scratch[2 * simd_groups];           \
  }                                                                               \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                 \
  if (scratch[2 * simd_groups + 2])                                                \
    for (ulong i = tid; i < args.timestamp_begin; i += nt)                         \
      STORE(logits, offset + i, args.mask_value);                                 \
}

TIMESTAMP_RULES_KERNEL(timestamp_rules_f32, float, load_value<float>, store_value<float>)
TIMESTAMP_RULES_KERNEL(timestamp_rules_f16, half, load_value<half>, store_value<half>)
TIMESTAMP_RULES_KERNEL(timestamp_rules_bf16, ushort, load_value_bf16, store_value_bf16)

// Fuses the two decoder attention GEMMs and the intervening softmax. The
// input layout is [matrix_batch, query/key_length, depth], where
// matrix_batch is the product of the model batch and attention heads. One
// threadgroup computes one query row. Scores and probabilities are rounded
// to FP16 at the same boundaries as the generic GEMM -> softmax -> GEMM path.
kernel void fused_attention_f16(
    device const half4* queries [[buffer(0)]],
    device const half4* keys [[buffer(1)]],
    device const half4* values [[buffer(2)]],
    device const int* lengths [[buffer(3)]],
    device half4* output [[buffer(4)]],
    constant FusedAttentionArgs& args [[buffer(5)]],
    threadgroup float* scores [[threadgroup(0)]],
    threadgroup float* scratch [[threadgroup(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint nt [[threads_per_threadgroup]]) {
  const uint total_rows = args.batch_size * args.query_length;
  if (row >= total_rows)
    return;

  const uint matrix = row / args.query_length;
  const uint query_row = row - matrix * args.query_length;
  uint q_offset;
  if (args.interleaved_num_heads != 0u) {
    const uint model_batch = matrix / args.interleaved_num_heads;
    const uint head = matrix - model_batch * args.interleaved_num_heads;
    q_offset = ((model_batch * args.query_length + query_row)
                * args.interleaved_num_heads + head) * args.depth_vectors;
  } else {
    q_offset = (matrix * args.query_length + query_row) * args.depth_vectors;
  }
  const uint kv_offset = matrix * args.key_length * args.depth_vectors;
  uint valid = args.key_length;
  if (args.has_lengths) {
    const int requested = lengths[row];
    valid = requested <= 0 ? 0u : min(uint(requested), args.key_length);
  }

  if (valid == 0u) {
    for (uint d = tid; d < args.depth_vectors; d += nt)
      output[q_offset + d] = half4(0.0h);
    return;
  }

  float local_maximum = -INFINITY;
  for (uint key_row = tid; key_row < valid; key_row += nt) {
    const uint key_offset = kv_offset + key_row * args.depth_vectors;
    float dot_product = 0.0f;
    for (uint d = 0; d < args.depth_vectors; ++d)
      dot_product += dot(float4(queries[q_offset + d]),
                         float4(keys[key_offset + d]));
    // Preserve the materialized first GEMM's FP16 rounding.
    const float score = float(half(dot_product * args.scale));
    scores[key_row] = score;
    local_maximum = max(local_maximum, score);
  }

  scratch[tid] = local_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
    if (tid < stride)
      scratch[tid] = max(scratch[tid], scratch[tid + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float maximum = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float local_sum = 0.0f;
  for (uint key_row = tid; key_row < valid; key_row += nt)
    local_sum += exp(scores[key_row] - maximum);
  scratch[tid] = local_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
    if (tid < stride)
      scratch[tid] += scratch[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float log_sum = log(scratch[0]);
  for (uint key_row = tid; key_row < valid; key_row += nt) {
    // Preserve the materialized softmax's FP16 rounding.
    scores[key_row] = float(half(exp(scores[key_row] - maximum - log_sum)));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint d = tid; d < args.depth_vectors; d += nt) {
    float4 result(0.0f);
    for (uint key_row = 0; key_row < valid; ++key_row) {
      const uint value_offset = kv_offset + key_row * args.depth_vectors + d;
      result += scores[key_row] * float4(values[value_offset]);
    }
    output[q_offset + d] = half4(result);
  }
}

inline float attention_value(ushort value, bool bf16) {
  return bf16 ? as_type<float>(uint(value) << 16) : float(as_type<half>(value));
}

#define MEAN_KERNEL(NAME, TYPE, LOAD, STORE)                                           \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device TYPE* y [[buffer(1)]],                                         \
                 constant MeanArgs& args [[buffer(2)]],                                \
                 uint gid [[thread_position_in_grid]]) {                               \
  ulong out_size = args.outer_size * args.inner_size;                                  \
  ulong idx = (ulong)gid;                                                              \
  if (idx >= out_size) return;                                                         \
  ulong outer = idx / args.inner_size;                                                 \
  ulong inner = idx - outer * args.inner_size;                                         \
  float sum = 0.0f;                                                                    \
  ulong base = outer * args.axis_size * args.inner_size + inner;                       \
  for (ulong k = 0; k < args.axis_size; ++k) {                                         \
    sum += LOAD(x, base + k * args.inner_size);                                        \
  }                                                                                    \
  STORE(y, idx, args.get_sum ? sum : sum / float(args.axis_size));                     \
}

MEAN_KERNEL(mean_f32, float, load_value<float>, store_value<float>)
MEAN_KERNEL(mean_f16, half, load_value<half>, store_value<half>)
MEAN_KERNEL(mean_bf16, ushort, load_value_bf16, store_value_bf16)

#define MEAN_ROWS_KERNEL(NAME, TYPE, LOAD, STORE)                                      \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device TYPE* y [[buffer(1)]],                                         \
                 constant MeanArgs& args [[buffer(2)]],                                \
                 threadgroup float* scratch [[threadgroup(0)]],                        \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  if ((ulong)row >= args.outer_size) return;                                           \
  ulong base = (ulong)row * args.axis_size;                                            \
  float sum = 0.0f;                                                                    \
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt)                       \
    sum += LOAD(x, base + k);                                                          \
  scratch[tid] = sum;                                                                  \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] += scratch[tid + stride];                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  if (tid == 0)                                                                        \
    STORE(y, row, args.get_sum ? scratch[0] : scratch[0] / float(args.axis_size));     \
}

MEAN_ROWS_KERNEL(mean_rows_f32, float, load_value<float>, store_value<float>)
MEAN_ROWS_KERNEL(mean_rows_f16, half, load_value<half>, store_value<half>)
MEAN_ROWS_KERNEL(mean_rows_bf16, ushort, load_value_bf16, store_value_bf16)

#define ARGMAX_KERNEL(NAME, TYPE, LOAD, STORE)                                         \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device TYPE* values [[buffer(1)]],                                    \
                 device int* indices [[buffer(2)]],                                    \
                 constant SoftmaxArgs& args [[buffer(3)]],                             \
                 threadgroup float* scratch_values [[threadgroup(0)]],                 \
                 threadgroup uint* scratch_indices [[threadgroup(1)]],                 \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  if ((ulong)row >= args.batch_size) return;                                           \
  ulong offset = (ulong)row * args.depth;                                              \
  float best_value = -INFINITY;                                                        \
  uint best_index = 0;                                                                 \
  for (ulong i = (ulong)tid; i < args.depth; i += (ulong)nt) {                         \
    float value = LOAD(x, offset + i);                                                 \
    if (value > best_value || (value == best_value && uint(i) < best_index)) {         \
      best_value = value;                                                              \
      best_index = uint(i);                                                            \
    }                                                                                  \
  }                                                                                    \
  scratch_values[tid] = best_value;                                                    \
  scratch_indices[tid] = best_index;                                                   \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) {                                                                \
      float other_value = scratch_values[tid + stride];                                \
      uint other_index = scratch_indices[tid + stride];                                \
      if (other_value > scratch_values[tid] ||                                         \
          (other_value == scratch_values[tid] && other_index < scratch_indices[tid])) {\
        scratch_values[tid] = other_value;                                             \
        scratch_indices[tid] = other_index;                                            \
      }                                                                                \
    }                                                                                  \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  if (tid == 0) {                                                                      \
    STORE(values, row, scratch_values[0]);                                             \
    indices[row] = int(scratch_indices[0]);                                            \
  }                                                                                    \
}

ARGMAX_KERNEL(argmax_f32, float, load_value<float>, store_value<float>)
ARGMAX_KERNEL(argmax_f16, half, load_value<half>, store_value<half>)
ARGMAX_KERNEL(argmax_bf16, ushort, load_value_bf16, store_value_bf16)

#define LAYER_NORM_KERNEL(NAME, TYPE, LOAD, STORE)                                     \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device const TYPE* gamma [[buffer(1)]],                               \
                 device const TYPE* beta [[buffer(2)]],                                \
                 device TYPE* y [[buffer(3)]],                                         \
                 constant NormArgs& args [[buffer(4)]],                                \
                 threadgroup float* scratch [[threadgroup(0)]],                        \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  ulong total = args.outer_size * args.inner_size;                                     \
  if ((ulong)row >= total) return;                                                     \
  ulong outer = (ulong)row / args.inner_size;                                          \
  ulong inner = (ulong)row - outer * args.inner_size;                                  \
  ulong base = outer * args.axis_size * args.inner_size + inner;                       \
  float sum = 0.0f;                                                                    \
  float sumsq = 0.0f;                                                                  \
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {                     \
    float v = LOAD(x, base + k * args.inner_size);                                     \
    sum += v;                                                                          \
    sumsq += v * v;                                                                    \
  }                                                                                    \
  scratch[tid] = sum;                                                                  \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] += scratch[tid + stride];                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  float total_sum = scratch[0];                                                        \
  /* Prevent thread 0 from replacing scratch[0] before peers read total_sum. */         \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  scratch[tid] = sumsq;                                                                \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] += scratch[tid + stride];                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  float mean = total_sum / float(args.axis_size);                                      \
  float variance = max(scratch[0] / float(args.axis_size) - mean * mean, 0.0f);        \
  float rstd = rsqrt(variance + args.epsilon);                                         \
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {                     \
    ulong index = base + k * args.inner_size;                                          \
    float v = (LOAD(x, index) - mean) * rstd;                                          \
    if (args.has_gamma) v *= LOAD(gamma, k);                                           \
    if (args.has_beta) v += LOAD(beta, k);                                             \
    STORE(y, index, v);                                                                \
  }                                                                                    \
}

LAYER_NORM_KERNEL(layer_norm_f32, float, load_value<float>, store_value<float>)
LAYER_NORM_KERNEL(layer_norm_f16, half, load_value<half>, store_value<half>)
LAYER_NORM_KERNEL(layer_norm_bf16, ushort, load_value_bf16, store_value_bf16)

// The post-norm Transformer path normally dispatches BiasAdd and LayerNorm
// separately. Preserve the intermediate FP16 rounding performed by BiasAdd so
// this fusion changes submission and memory traffic, not model numerics.
kernel void fused_bias_residual_layer_norm_f16(
                 device const half* x [[buffer(0)]],
                 device const half* bias [[buffer(1)]],
                 device const half* residual [[buffer(2)]],
                 device const half* gamma [[buffer(3)]],
                 device const half* beta [[buffer(4)]],
                 device half* y [[buffer(5)]],
                 constant NormArgs& args [[buffer(6)]],
                 threadgroup float* scratch [[threadgroup(0)]],
                 uint row [[threadgroup_position_in_grid]],
                 uint tid [[thread_index_in_threadgroup]],
                 uint nt [[threads_per_threadgroup]]) {
  if ((ulong)row >= args.outer_size) return;
  const ulong base = (ulong)row * args.axis_size;
  float sum = 0.0f;
  float sumsq = 0.0f;
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {
    const ulong index = base + k;
    const half rounded = half(float(x[index]) + float(bias[k]) + float(residual[index]));
    const float value = float(rounded);
    sum += value;
    sumsq += value * value;
  }
  scratch[tid] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float total_sum = scratch[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  scratch[tid] = sumsq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {
    if (tid < stride) scratch[tid] += scratch[tid + stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const float mean = total_sum / float(args.axis_size);
  const float variance = max(scratch[0] / float(args.axis_size) - mean * mean, 0.0f);
  const float rstd = rsqrt(variance + args.epsilon);
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {
    const ulong index = base + k;
    const half rounded = half(float(x[index]) + float(bias[k]) + float(residual[index]));
    const float value = (float(rounded) - mean) * rstd;
    y[index] = half(value * float(gamma[k]) + float(beta[k]));
  }
}

template <typename T> float round_to_storage(float value) { return float(T(value)); }
template <> float round_to_storage<ushort>(float value) { return bf16_to_f32(f32_to_bf16(value)); }

#define RMS_NORM_KERNEL(NAME, TYPE, LOAD, STORE)                                       \
kernel void NAME(device const TYPE* x [[buffer(0)]],                                   \
                 device const TYPE* gamma [[buffer(1)]],                               \
                 device TYPE* y [[buffer(2)]],                                         \
                 constant NormArgs& args [[buffer(3)]],                                \
                 threadgroup float* scratch [[threadgroup(0)]],                        \
                 uint row [[threadgroup_position_in_grid]],                            \
                 uint tid [[thread_index_in_threadgroup]],                             \
                 uint nt [[threads_per_threadgroup]]) {                                \
  if ((ulong)row >= args.outer_size) return;                                           \
  ulong offset = (ulong)row * args.axis_size;                                          \
  float sumsq = 0.0f;                                                                  \
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {                     \
    float v = LOAD(x, offset + k);                                                     \
    sumsq += v * v;                                                                    \
  }                                                                                    \
  scratch[tid] = sumsq;                                                                \
  threadgroup_barrier(mem_flags::mem_threadgroup);                                     \
  for (uint stride = nt >> 1; stride > 0; stride >>= 1) {                              \
    if (tid < stride) scratch[tid] += scratch[tid + stride];                           \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
  }                                                                                    \
  float inv_rms = rsqrt(scratch[0] / float(args.axis_size) + args.epsilon);            \
  for (ulong k = (ulong)tid; k < args.axis_size; k += (ulong)nt) {                     \
    float g = LOAD(gamma, k);                                                          \
    if (args.use_residual) g += 1.0f;                                                  \
    float value = LOAD(x, offset + k) * inv_rms;                                       \
    if (args.round_before_scale) value = round_to_storage<TYPE>(value);                 \
    STORE(y, offset + k, value * g);                                                   \
  }                                                                                    \
}

RMS_NORM_KERNEL(rms_norm_f32, float, load_value<float>, store_value<float>)
RMS_NORM_KERNEL(rms_norm_f16, half, load_value<half>, store_value<half>)
RMS_NORM_KERNEL(rms_norm_bf16, ushort, load_value_bf16, store_value_bf16)

#define ROTARY_KERNEL(NAME, TYPE, LOAD, STORE, INDEX)                                 \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device const TYPE* sinv [[buffer(1)]],                                \
                 device const TYPE* cosv [[buffer(2)]],                                \
                 device TYPE* output [[buffer(3)]],                                    \
                 constant RotaryArgs& args [[buffer(4)]],                              \
                 uint gid [[thread_position_in_grid]]) {                               \
  INDEX idx = INDEX(gid);                                                             \
  if (idx >= args.size) return;                                                        \
  INDEX i = idx % INDEX(args.depth);                                                  \
  INDEX t = (idx / INDEX(args.depth) / INDEX(args.interleaved_heads)) % INDEX(args.max_time); \
  if (i >= args.ndims) {                                                               \
    output[idx] = input[idx];                                                          \
    return;                                                                            \
  }                                                                                    \
  ulong pair = 0;                                                                      \
  float rotated = 0.0f;                                                                \
  if (args.interleave) {                                                               \
    bool even = (i & 1ul) == 0ul;                                                      \
    pair = even ? i + 1ul : i - 1ul;                                                   \
    rotated = (even ? -LOAD(input, idx + 1ul) : LOAD(input, idx - 1ul));               \
  } else {                                                                             \
    ulong middle = args.ndims / 2ul;                                                   \
    bool first = i < middle;                                                           \
    pair = first ? i + middle : i - middle;                                            \
    rotated = (first ? -LOAD(input, idx + middle) : LOAD(input, idx - middle));        \
  }                                                                                    \
  (void)pair;                                                                          \
  float s = LOAD(sinv, t * args.ndims + i);                                            \
  float c = LOAD(cosv, t * args.ndims + i);                                            \
  float a = LOAD(input, idx) * c, b = rotated * s;                                     \
  if (args.round_products) {                                                          \
    a = round_to_storage<TYPE>(a);                                                     \
    b = round_to_storage<TYPE>(b);                                                     \
  }                                                                                   \
  STORE(output, idx, a + b);                                                           \
}

ROTARY_KERNEL(rotary_f32, float, load_value<float>, store_value<float>, ulong)
ROTARY_KERNEL(rotary_f16, half, load_value<half>, store_value<half>, ulong)
ROTARY_KERNEL(rotary_bf16, ushort, load_value_bf16, store_value_bf16, ulong)

ROTARY_KERNEL(rotary_f32_u32, float, load_value<float>, store_value<float>, uint)
ROTARY_KERNEL(rotary_f16_u32, half, load_value<half>, store_value<half>, uint)
ROTARY_KERNEL(rotary_bf16_u32, ushort, load_value_bf16, store_value_bf16, uint)

#define IM2COL_KERNEL(NAME, TYPE, INDEX)                                               \
kernel void NAME(device const TYPE* input [[buffer(0)]],                               \
                 device TYPE* output [[buffer(1)]],                                    \
                 constant Im2Col1DArgs& args [[buffer(2)]],                            \
                 uint gid [[thread_position_in_grid]]) {                               \
  INDEX idx = INDEX(gid);                                                              \
  if (idx >= args.total) return;                                                       \
  const INDEX width = INDEX(args.k), length = INDEX(args.output_length);              \
  const INDEX groups = INDEX(args.groups), kernel_width = INDEX(args.kernel_size);    \
  INDEX c = idx % width;                                                              \
  INDEX t = (idx / width) % length;                                                    \
  INDEX g = (idx / (width * length)) % groups;                                        \
  INDEX b = idx / (groups * length * width);                                          \
  INDEX c_offset = c / kernel_width;                                                  \
  INDEX k_offset = c - c_offset * kernel_width;                                       \
  long in_t = long(t) * long(args.stride) - long(args.padding) +                       \
              long(args.dilation) * long(k_offset);                                    \
  TYPE v = TYPE(0);                                                                    \
  if (in_t >= 0 && in_t < long(args.input_length)) {                                   \
    ulong input_idx = b * args.in_batch_stride + g * args.in_group_stride +            \
                      c_offset * args.input_length + ulong(in_t);                      \
    v = input[input_idx];                                                              \
  }                                                                                    \
  output[idx] = v;                                                                     \
}

IM2COL_KERNEL(im2col_conv1d_f32, float, ulong)
IM2COL_KERNEL(im2col_conv1d_f16, half, ulong)
IM2COL_KERNEL(im2col_conv1d_bf16, ushort, ulong)
IM2COL_KERNEL(im2col_conv1d_f32_u32, float, uint)
IM2COL_KERNEL(im2col_conv1d_f16_u32, half, uint)
IM2COL_KERNEL(im2col_conv1d_bf16_u32, ushort, uint)

)METAL"
// Shader fragments have declaration dependencies; preserve this order.
// clang-format off
#include "mps/kv_cache_metal.h"
#include "mps/flash_attention_metal.h"
#include "mps/flash_decode_metal.h"
#include "mps/flash_prefill_metal.h"
#include "mps/mixed_gemm_metal.h"
#include "mps/moe_metal.h"
#include "mps/moe_expert_metal.h"
#include "mps/moe_prefill_metal.h"
#include "mps/precise_dense_metal.h"
#include "omnivoice_metal.inc"
#include "tiled_attention_metal.inc"
;
      // clang-format on

      struct ElementwiseArgs {
        uint64_t size;
        uint32_t op;
        float scalar;
      };

      struct FillArgs {
        uint64_t size;
        float float_value;
        int32_t int_value;
      };

      struct BroadcastArgs {
        uint64_t a_size;
        uint64_t b_size;
        uint64_t block;
        uint32_t op;
        uint32_t mode;
      };

      struct Transpose2DArgs {
        uint64_t rows;
        uint64_t cols;
      };

      struct TransposeNDArgs {
        uint64_t d0;
        uint64_t d1;
        uint64_t d2;
        uint64_t d3;
        uint64_t p0;
        uint64_t p1;
        uint64_t p2;
        uint64_t p3;
      };

      struct Transpose0213Args {
        uint32_t d1;
        uint32_t d2;
        uint32_t d3_vectors;
      };

      struct SoftmaxArgs {
        uint64_t batch_size;
        uint64_t depth;
        uint32_t has_lengths;
        uint32_t log_output;
      };

      struct TimestampRulesArgs {
        uint64_t depth;
        uint64_t timestamp_begin;
        uint64_t timestamp_end;
        float mask_value;
      };

      struct MergedMaskArgs {
        uint64_t rows;
        uint64_t self_size;
        uint64_t memory_size;
        uint64_t query_size;
        uint64_t offset;
        uint64_t window;
        uint64_t right_window;
        uint32_t has_self_lengths;
        uint32_t has_memory_lengths;
      };

      struct FusedAttentionArgs {
        uint32_t batch_size;
        uint32_t query_length;
        uint32_t key_length;
        uint32_t depth_vectors;
        uint32_t has_lengths;
        uint32_t interleaved_num_heads;
        float scale;
      };

      struct MeanArgs {
        uint64_t outer_size;
        uint64_t axis_size;
        uint64_t inner_size;
        uint32_t get_sum;
      };


      struct NormArgs {
        uint64_t outer_size;
        uint64_t axis_size;
        uint64_t inner_size;
        float epsilon;
        uint32_t has_gamma;
        uint32_t has_beta;
        uint32_t use_residual;
        uint32_t round_before_scale = 0;
      };

      struct RotaryArgs {
        uint64_t size;
        uint64_t max_time;
        uint64_t ndims;
        uint64_t depth;
        uint32_t interleave;
        uint32_t round_products;
        uint32_t interleaved_heads;
      };

      struct Im2Col1DArgs {
        uint64_t total;
        uint64_t batch_size;
        uint64_t groups;
        uint64_t input_length;
        uint64_t kernel_size;
        uint64_t stride;
        uint64_t padding;
        uint64_t dilation;
        uint64_t output_length;
        uint64_t k;
        uint64_t in_batch_stride;
        uint64_t in_group_stride;
      };

      struct GemvArgs {
        uint64_t m;
        uint64_t n;
        uint64_t k;
        uint64_t lda;
        uint64_t ldb;
        uint64_t ldc;
        uint64_t stridea;
        uint64_t strideb;
        uint64_t stridec;
        uint64_t batch_size;
        uint32_t transpose_a;
        uint32_t transpose_b;
        float alpha;
        float beta;
        uint32_t has_bias;
        uint32_t has_residual;
        int32_t activation;
      };

      struct GenericGemmArgs {
        uint64_t m;
        uint64_t n;
        uint64_t k;
        uint64_t lda;
        uint64_t ldb;
        uint64_t ldc;
        uint64_t stridea;
        uint64_t strideb;
        uint64_t stridec;
        uint64_t batch_size;
        uint32_t transpose_a;
        uint32_t transpose_b;
        float alpha;
        float beta;
      };

      struct TiledGemmArgs {
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t lda;
        uint32_t ldb;
        uint32_t ldc;
        uint32_t stridea;
        uint32_t strideb;
        uint32_t stridec;
        uint32_t batch_size;
        uint32_t transpose_a;
        uint32_t transpose_b;
        float alpha;
        float beta;
      };

      struct SimdgroupGemmArgs {
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t lda;
        uint32_t ldb;
        uint32_t ldc;
        float alpha;
        float beta;
        uint32_t has_bias;
        uint32_t has_residual;
        int32_t activation;
      };

      struct SmallTopKArgs {
        uint32_t batch_size;
        uint32_t depth;
        uint32_t k;
      };

      struct BeamSearchTopKArgs {
        uint32_t batch_size;
        uint32_t beam_size;
        uint32_t vocabulary_size;
        uint32_t k;
      };

      struct IndexedFillArgs {
        uint32_t size;
        float float_value;
        int32_t int_value;
      };

      struct RepetitionPenaltyArgs {
        uint32_t total;
        uint32_t length;
        uint32_t vocabulary_size;
        float penalty;
      };

      struct LengthMaskArgs {
        uint32_t batch_size;
        uint32_t num_heads;
        uint32_t num_queries;
        uint32_t mask_future;
        uint32_t multi_query;
      };

      struct GatherArgs {
        uint64_t copy_size;
        uint64_t batch_stride;
        uint64_t num_indices;
        uint64_t num_indices_per_batch;
      };

      struct GatherBlockArgs {
        uint32_t copy_vectors;
        uint32_t batch_stride_vectors;
        uint32_t num_indices;
        uint32_t num_indices_per_batch;
      };

      struct Concat2Args {
        uint64_t outer_size;
        uint64_t a_block_size;
        uint64_t b_block_size;
      };

      struct Split2Args {
        uint64_t outer_size;
        uint64_t a_block_size;
        uint64_t b_block_size;
      };

      struct Split3Args {
        uint64_t outer_size;
        uint64_t a_block_size;
        uint64_t b_block_size;
        uint64_t c_block_size;
      };

      struct TileArgs {
        uint64_t outer_size;
        uint64_t inner_size;
        uint64_t num_tiles;
      };

      struct BiasAddArgs {
        uint64_t bias_size;
        uint64_t value_size;
        uint64_t block;
        uint32_t block_broadcast;
        uint32_t has_residual;
        int32_t activation;
      };

      struct QuantizeArgs {
        uint64_t batch_size;
        uint64_t depth;
        uint32_t round_before_cast;
      };

      struct DequantizeArgs {
        uint64_t total;
        uint64_t depth;
      };

      struct DequantizeGemmArgs {
        uint64_t batch_size;
        uint64_t depth;
        uint64_t a_scale_size;
        uint64_t b_scale_size;
        uint32_t transpose_a;
        uint32_t transpose_b;
        uint32_t has_bias;
        int32_t activation;
      };

      struct Int8DenseArgs {
        uint32_t m;
        uint32_t n;
        uint32_t k;
        uint32_t a_scale_size;
        uint32_t b_scale_size;
        uint32_t has_bias;
        uint32_t has_residual;
        int32_t activation;
      };

      struct MedianFilterArgs {
        uint64_t total;
        uint64_t depth;
        uint64_t width;
      };

      struct Pad1DArgs {
        uint64_t total;
        uint64_t n;
        uint64_t left;
        uint64_t out_len;
      };

      struct TopPMaskArgs {
        uint32_t batch_size;
        uint32_t depth;
        uint32_t padded_depth;
        float probability;
        float mask_value;
      };

      struct RandomArgs {
        uint64_t total;
        uint64_t depth;
        uint64_t sample_size;
        uint64_t seed;
        uint64_t counter;
      };

      struct AlibiArgs {
        uint64_t total;
        uint64_t num_heads;
        uint64_t query_length;
        uint64_t key_length;
        uint64_t cached_key_length;
        uint64_t alibi_offset;
      };

      static size_t dtype_size(DataType dtype) {
        switch (dtype) {
        case DataType::FLOAT32:
          return sizeof(float);
        case DataType::FLOAT16:
        case DataType::BFLOAT16:
          return 2;
        case DataType::INT8:
          return sizeof(int8_t);
        case DataType::INT16:
          return sizeof(int16_t);
        case DataType::INT32:
          return sizeof(int32_t);
        default:
          throw std::invalid_argument("unsupported MPS dtype");
        }
      }

      static const char* dtype_suffix(DataType dtype) {
        switch (dtype) {
        case DataType::FLOAT32:
          return "f32";
        case DataType::FLOAT16:
          return "f16";
        case DataType::BFLOAT16:
          return "bf16";
        default:
          throw std::invalid_argument("MPS Metal kernels only support floating point tensors");
        }
      }

      static const char* storage_dtype_suffix(DataType dtype) {
        switch (dtype) {
        case DataType::FLOAT32:
          return "f32";
        case DataType::FLOAT16:
          return "f16";
        case DataType::BFLOAT16:
          return "bf16";
        case DataType::INT8:
          return "i8";
        case DataType::INT16:
          return "i16";
        case DataType::INT32:
          return "i32";
        default:
          throw std::invalid_argument("unsupported MPS storage dtype");
        }
      }

      static uint32_t op_code(BinaryOp op) {
        switch (op) {
        case BinaryOp::ADD:
          return 0;
        case BinaryOp::SUB:
          return 1;
        case BinaryOp::MUL:
          return 2;
        case BinaryOp::MAX:
          return 3;
        case BinaryOp::MIN:
          return 4;
        }
        return 0;
      }

      static uint32_t op_code(UnaryOp op) {
        switch (op) {
        case UnaryOp::EXP:
          return 0;
        case UnaryOp::LOG:
          return 1;
        case UnaryOp::COS:
          return 2;
        case UnaryOp::SIN:
          return 3;
        case UnaryOp::TANH:
          return 4;
        case UnaryOp::RELU:
          return 5;
        case UnaryOp::GELU:
          return 6;
        case UnaryOp::GELU_TANH:
          return 7;
        case UnaryOp::GELU_SIGMOID:
          return 8;
        case UnaryOp::SIGMOID:
          return 9;
        case UnaryOp::SWISH:
          return 10;
        }
        return 0;
      }

      static id<MTLLibrary> library() {
        static id<MTLLibrary> lib = nil;
        static std::once_flag library_once;
        std::call_once(library_once, [&]() {
          @autoreleasepool {
            id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
            if (!device)
              throw std::runtime_error("MPS device not available");

            NSError* error = nil;
            NSString* source = [NSString stringWithUTF8String:kMetalSource];
            MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
            lib = [device newLibraryWithSource:source options:options error:&error];
#if !__has_feature(objc_arc)
            [options release];
#endif
            if (!lib) {
              std::string message = "failed to compile CTranslate2 MPS kernels";
              if (error && [error localizedDescription])
                message += ": " + std::string([[error localizedDescription] UTF8String]);
              throw std::runtime_error(message);
            }
          }
        });
        return lib;
      }

      static id<MTLComputePipelineState> pipeline(const std::string& name) {
        // Libraries and compute pipeline states are immutable and thread safe,
        // so one instance is shared by all threads (unlike MPSKernel objects,
        // see gemm_kernel()).
        static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
        static std::mutex cache_mutex;
        static thread_local std::unordered_map<std::string, id<MTLComputePipelineState>> local_cache;

        auto local_it = local_cache.find(name);
        if (local_it != local_cache.end())
          return local_it->second;

        std::lock_guard<std::mutex> lock(cache_mutex);
        auto it = cache.find(name);
        if (it != cache.end()) {
          local_cache.emplace(name, it->second);
          return it->second;
        }

        id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
        NSString* ns_name = [[NSString alloc] initWithUTF8String:name.c_str()];
        id<MTLFunction> function = [library() newFunctionWithName:ns_name];
#if !__has_feature(objc_arc)
        [ns_name release];
#endif
        if (!function)
          throw std::runtime_error("MPS kernel not found: " + name);

        NSError* error = nil;
        id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:function error:&error];
#if !__has_feature(objc_arc)
        [function release];
#endif
        if (!state) {
          std::string message = "failed to build MPS pipeline " + name;
          if (error && [error localizedDescription])
            message += ": " + std::string([[error localizedDescription] UTF8String]);
          throw std::runtime_error(message);
        }

        cache.emplace(name, state);
        local_cache.emplace(name, state);
        return state;
      }

      static size_t dense_matrix_elements(dim_t rows, dim_t cols, dim_t ld) {
        if (rows <= 0 || cols <= 0)
          return 0;
        return static_cast<size_t>((rows - 1) * ld + cols);
      }

      static size_t dense_matrix_bytes(dim_t rows, dim_t cols, dim_t ld, size_t element_size) {
        return dense_matrix_elements(rows, cols, ld) * element_size;
      }

      static size_t strided_matrix_array_bytes(dim_t rows,
                                               dim_t cols,
                                               dim_t ld,
                                               dim_t stride,
                                               dim_t batch_size,
                                               size_t element_size) {
        if (batch_size <= 0)
          return 0;
        return (static_cast<size_t>(batch_size - 1) * static_cast<size_t>(stride)
                + dense_matrix_elements(rows, cols, ld)) * element_size;
      }

      static size_t strided_array_bytes(size_t required_elements,
                                        dim_t stride,
                                        dim_t batch_size,
                                        size_t element_size) {
        if (batch_size <= 0)
          return 0;
        const size_t batch_offset = stride > 0 && batch_size > 1
                                    ? static_cast<size_t>(batch_size - 1) * static_cast<size_t>(stride)
                                    : 0;
        return (batch_offset + required_elements) * element_size;
      }

      static id<MTLBuffer> mtl_buffer(const void* ptr, size_t bytes, NSUInteger& offset) {
        size_t raw_offset = 0;
        void* raw_buffer = get_buffer_for_use(ptr, bytes, &raw_offset);
        if (!raw_buffer)
          throw std::runtime_error("MPS pointer is not backed by a registered Metal buffer");
        offset = static_cast<NSUInteger>(raw_offset);
        return (__bridge id<MTLBuffer>)raw_buffer;
      }

      static void set_buffer(id<MTLComputeCommandEncoder> encoder,
                             const void* ptr,
                             size_t bytes,
                             NSUInteger index) {
        NSUInteger offset = 0;
        id<MTLBuffer> buffer = mtl_buffer(ptr, bytes, offset);
        [encoder setBuffer:buffer offset:offset atIndex:index];
      }

      struct PackedWeightKey {
        const void* address;
        void* device;
        DataType dtype;
        dim_t n;
        dim_t k;
        dim_t ldb;
        bool transpose_b;

        bool operator==(const PackedWeightKey& other) const {
          return address == other.address && device == other.device
                 && dtype == other.dtype && n == other.n && k == other.k
                 && ldb == other.ldb && transpose_b == other.transpose_b;
        }
      };

      struct PackedWeightKeyHash {
        size_t operator()(const PackedWeightKey& key) const {
          size_t result = std::hash<const void*>()(key.address);
          auto mix = [&result](size_t value) {
            result ^= value + 0x9e3779b97f4a7c15ULL + (result << 6) + (result >> 2);
          };
          mix(std::hash<void*>()(key.device));
          mix(static_cast<size_t>(key.dtype));
          mix(static_cast<size_t>(key.n));
          mix(static_cast<size_t>(key.k));
          mix(static_cast<size_t>(key.ldb));
          mix(static_cast<size_t>(key.transpose_b));
          return result;
        }
      };

      struct PackedWeightInfo {
        id<MTLBuffer> buffer;
        NSUInteger offset;
      };

      using PackedWeightMap =
        std::unordered_map<PackedWeightKey, PackedWeightInfo, PackedWeightKeyHash>;

      static PackedWeightMap& packed_weight_cache() {
        // Intentionally leak this process-lifetime cache. Model weights normally
        // outlive worker threads, and avoiding static destruction order hazards
        // is more important than reclaiming a tiny metadata map at process exit.
        static PackedWeightMap* cache = new PackedWeightMap;
        return *cache;
      }

      static std::mutex& packed_weight_mutex() {
        static std::mutex* mutex = new std::mutex;
        return *mutex;
      }

      static PackedWeightInfo output_major_weight(DataType dtype,
                                                   const void* address,
                                                   dim_t n,
                                                   dim_t k,
                                                   dim_t ldb,
                                                   size_t bytes) {
        const PackedWeightKey key{address, get_device(), dtype, n, k, ldb, true};
        std::lock_guard<std::mutex> lock(packed_weight_mutex());
        auto& cache = packed_weight_cache();
        const auto found = cache.find(key);
        if (found != cache.end())
          return found->second;

        NSUInteger offset = 0;
        id<MTLBuffer> buffer = mtl_buffer(address, bytes, offset);
#if !__has_feature(objc_arc)
        [buffer retain];
#endif
        const PackedWeightInfo info{buffer, offset};
        cache.emplace(key, info);
        return info;
      }

      static void run_1d(const std::string& name,
                         uint64_t size,
                         const std::vector<std::pair<const void*, size_t>>& buffers,
                         const void* args,
                         size_t args_size,
                         NSUInteger args_index,
                         NSUInteger max_threads = 256) {
        if (size == 0)
          return;
        // These kernels receive thread_position_in_grid as uint. Widening
        // their argument arithmetic does not widen that grid coordinate.
        if (size > UINT32_MAX)
          throw std::invalid_argument("MPS 1D dispatch exceeds the 32-bit thread index range");

        id<MTLComputePipelineState> state = pipeline(name);
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];

        for (NSUInteger i = 0; i < buffers.size(); ++i)
          set_buffer(encoder, buffers[i].first, buffers[i].second, i);
        if (args)
          [encoder setBytes:args length:args_size atIndex:args_index];

        const NSUInteger simd_width = std::max<NSUInteger>(1, state.threadExecutionWidth);
        NSUInteger threads = std::min(max_threads, state.maxTotalThreadsPerThreadgroup);
        if (threads >= simd_width)
          threads = std::max<NSUInteger>(simd_width, (threads / simd_width) * simd_width);
        MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(size), 1, 1);
        MTLSize group = MTLSizeMake(threads, 1, 1);
        [encoder dispatchThreads:grid threadsPerThreadgroup:group];
        // Dispatches in a reused compute encoder need an explicit visibility
        // boundary when a later primitive consumes a buffer written here.
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch(name.c_str());
      }

      static void run_rows(const std::string& name,
                           uint64_t rows,
                           NSUInteger threads,
                           const std::vector<std::pair<const void*, size_t>>& buffers,
                           const void* args,
                           size_t args_size,
                           NSUInteger args_index) {
        if (rows == 0)
          return;

        id<MTLComputePipelineState> state = pipeline(name);
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];

        for (NSUInteger i = 0; i < buffers.size(); ++i)
          set_buffer(encoder, buffers[i].first, buffers[i].second, i);
        [encoder setBytes:args length:args_size atIndex:args_index];

        while (threads > state.maxTotalThreadsPerThreadgroup)
          threads >>= 1;
        threads = std::max<NSUInteger>(1, threads);
        [encoder setThreadgroupMemoryLength:((threads * sizeof(float) + 15) / 16) * 16
                                    atIndex:0];
        MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(rows), 1, 1);
        MTLSize group = MTLSizeMake(threads, 1, 1);
        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:group];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch(name.c_str());
      }

      static NSUInteger reduction_threads(dim_t size) {
        NSUInteger threads = 1;
        while (threads < static_cast<NSUInteger>(size) && threads < 256)
          threads <<= 1;
        return threads;
      }

      static MPSDataType mps_matrix_data_type(DataType dtype) {
        switch (dtype) {
        case DataType::FLOAT32:
          return MPSDataTypeFloat32;
        case DataType::FLOAT16:
          return MPSDataTypeFloat16;
        default:
          throw std::invalid_argument("MPSMatrix GEMM only supports float32 and float16");
        }
      }

      static std::string kernel_name(const char* base, DataType dtype) {
        return std::string(base) + "_" + dtype_suffix(dtype);
      }

      static std::string storage_kernel_name(const char* base, DataType dtype) {
        return std::string(base) + "_" + storage_dtype_suffix(dtype);
      }

      struct GemmKey {
        DataType dtype;
        bool transpose_a;
        bool transpose_b;
        dim_t m;
        dim_t n;
        dim_t k;
        dim_t batch_size;
        uint32_t alpha_bits;
        uint32_t beta_bits;

        bool operator==(const GemmKey& other) const {
          return dtype == other.dtype
                 && transpose_a == other.transpose_a
                 && transpose_b == other.transpose_b
                 && m == other.m
                 && n == other.n
                 && k == other.k
                 && batch_size == other.batch_size
                 && alpha_bits == other.alpha_bits
                 && beta_bits == other.beta_bits;
        }
      };

      struct GemmKeyHash {
        size_t operator()(const GemmKey& key) const {
          size_t h = static_cast<size_t>(key.dtype);
          auto mix = [&h](size_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
          };
          mix(static_cast<size_t>(key.transpose_a));
          mix(static_cast<size_t>(key.transpose_b));
          mix(static_cast<size_t>(key.m));
          mix(static_cast<size_t>(key.n));
          mix(static_cast<size_t>(key.k));
          mix(static_cast<size_t>(key.batch_size));
          mix(static_cast<size_t>(key.alpha_bits));
          mix(static_cast<size_t>(key.beta_bits));
          return h;
        }
      };

      static uint32_t float_bits(float value) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
      }

      // The MPSMatrixMultiplication kernels of one thread. The thread owns every
      // kernel in the map and releases it when the thread ends.
      struct GemmKernelCache {
        std::unordered_map<GemmKey, MPSMatrixMultiplication*, GemmKeyHash> kernels;

        GemmKernelCache() = default;
        GemmKernelCache(const GemmKernelCache&) = delete;
        GemmKernelCache& operator=(const GemmKernelCache&) = delete;

        ~GemmKernelCache() {
#if !__has_feature(objc_arc)
          for (auto& entry : kernels)
            [entry.second release];
#endif
        }
      };

      static MPSMatrixMultiplication* gemm_kernel(id<MTLDevice> device,
                                                  DataType dtype,
                                                  bool transpose_a,
                                                  bool transpose_b,
                                                  dim_t m,
                                                  dim_t n,
                                                  dim_t k,
                                                  dim_t batch_size,
                                                  float alpha,
                                                  float beta) {
        // One kernel per thread, not one per process. Apple documents MPSKernel
        // objects as not safe to use from several threads at once (each thread
        // should have its own copy), and encoding one builds and updates state
        // inside it. Workers of the same translator run the same GEMM shapes,
        // and sharing one MPSMatrixMultiplication between them crashed with a
        // SIGSEGV inside MPSSetNDArraysOnComputeEncoder. Nothing in this map is
        // ever visible to another thread.
        static thread_local GemmKernelCache cache;

        const GemmKey key{dtype,
                          transpose_a,
                          transpose_b,
                          m,
                          n,
                          k,
                          batch_size,
                          float_bits(alpha),
                          float_bits(beta)};

        auto it = cache.kernels.find(key);
        if (it != cache.kernels.end())
          return it->second;

        MPSMatrixMultiplication* matmul =
          [[MPSMatrixMultiplication alloc] initWithDevice:device
                                            transposeLeft:transpose_a
                                           transposeRight:transpose_b
                                               resultRows:static_cast<NSUInteger>(m)
                                            resultColumns:static_cast<NSUInteger>(n)
                                          interiorColumns:static_cast<NSUInteger>(k)
                                                    alpha:alpha
                                                     beta:beta];
        if (!matmul)
          throw std::runtime_error("failed to create MPS matrix multiplication kernel");
        [matmul setBatchSize:static_cast<NSUInteger>(batch_size)];
        // The map takes over the reference returned by alloc.
        cache.kernels.emplace(key, matmul);
        return matmul;
      }

      static bool log_gemm_enabled() {
        static const bool enabled = []() {
          const char* value = std::getenv("CT2_MPS_LOG_GEMM");
          return value && value[0] != '\0' && std::string(value) != "0";
        }();
        return enabled;
      }

      static void log_gemm(DataType dtype,
                           bool transpose_a,
                           bool transpose_b,
                           dim_t m,
                           dim_t n,
                           dim_t k,
                           dim_t lda,
                           dim_t ldb,
                           dim_t ldc,
                           dim_t batch_size,
                           dim_t stridea,
                           dim_t strideb,
                           dim_t stridec,
                           const char* path) {
        if (!log_gemm_enabled())
          return;
        std::fprintf(stderr,
                     "CT2 MPS GEMM dtype=%s m=%lld n=%lld k=%lld trans_a=%d "
                     "trans_b=%d lda=%lld ldb=%lld ldc=%lld batch=%lld "
                     "stridea=%lld strideb=%lld stridec=%lld path=%s\n",
                     dtype_name(dtype).c_str(),
                     static_cast<long long>(m),
                     static_cast<long long>(n),
                     static_cast<long long>(k),
                     transpose_a,
                     transpose_b,
                     static_cast<long long>(lda),
                     static_cast<long long>(ldb),
                     static_cast<long long>(ldc),
                     static_cast<long long>(batch_size),
                     static_cast<long long>(stridea),
                     static_cast<long long>(strideb),
                     static_cast<long long>(stridec),
                     path);
      }

    }  // namespace

    void invalidate_packed_weight_cache(void* metal_buffer) {
      if (!metal_buffer)
        return;
      id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)metal_buffer;
      std::lock_guard<std::mutex> lock(packed_weight_mutex());
      auto& cache = packed_weight_cache();
      for (auto it = cache.begin(); it != cache.end();) {
        if (it->second.buffer == buffer) {
#if !__has_feature(objc_arc)
          [it->second.buffer release];
#endif
          it = cache.erase(it);
        } else {
          ++it;
        }
      }
    }

    bool supports_gemm_type(DataType dtype) {
      return dtype == DataType::FLOAT32
             || dtype == DataType::FLOAT16
             || dtype == DataType::BFLOAT16;
    }

    static bool mps_matrix_layout_supported(dim_t rows,
                                            dim_t columns,
                                            dim_t leading_dimension) {
      // MPSMatrixDescriptor requires element-aligned rows. The stride returned
      // by rowBytesForColumns is a performance recommendation, not a minimum
      // alignment: tightly packed odd widths are valid too.
      return rows > 0 && columns > 0 && leading_dimension >= columns;
    }

    static bool fits_u32(dim_t value) {
      return value >= 0 && static_cast<uint64_t>(value) <= UINT32_MAX;
    }

    static bool mps_matrix_shape_preferred(dim_t m, dim_t n,
                                            dim_t lda, dim_t ldb, dim_t ldc,
                                            size_t element_size) {
      // Newly admitted odd row strides help prefill, but MPSMatrix is slower
      // than the generic kernel for narrow beam-search attention matrices.
      // Preserve the previous dispatch for small, already aligned matrices.
      return std::min(m, n) >= 32
        || ((static_cast<size_t>(lda) * element_size) % 16 == 0
            && (static_cast<size_t>(ldb) * element_size) % 16 == 0
            && (static_cast<size_t>(ldc) * element_size) % 16 == 0);
    }

    static bool scaled_mps_output_layout_supported(dim_t m, dim_t n, dim_t k,
                                                   dim_t ldc, size_t element_size,
                                                   float alpha) {
      // Preserve small-model rounding. Admit odd widths only for qualified
      // FP16 Whisper/Qwen attention shapes, with C initialized before encoding.
      const bool qualified_attention = element_size == sizeof(float16_t)
        && ((m >= 1024 && n >= 1024 && k == 64 && alpha == .125f)
            || (m >= 128 && n >= 128 && k == 128));
      return ldc == n
        && ((static_cast<size_t>(n) * element_size) % 16 == 0 || qualified_attention);
    }

    static bool small_m5_gemm_layout_supported(const void* a,
                                                dim_t lda,
                                                const void* b,
                                                dim_t ldb,
                                                dim_t k) {
      const bool uses_vector_loads = k % 4 == 0 && lda % 4 == 0 && ldb % 4 == 0;
      return !uses_vector_loads
             || ((reinterpret_cast<uintptr_t>(a) & 7u) == 0
                 && (reinterpret_cast<uintptr_t>(b) & 7u) == 0);
    }

    static bool simdgroup_gemm_enabled() {
      static const bool enabled = []() {
        const char* value = std::getenv("CT2_MPS_USE_SIMDGROUP_GEMM");
        return value && value[0] != '\0' && value[0] != '0';
      }();
      return enabled;
    }

    static bool simdgroup_gemm_layout_supported(const void* a,
                                                dim_t lda,
                                                const void* b,
                                                dim_t ldb,
                                                dim_t m,
                                                dim_t n,
                                                dim_t k,
                                                dim_t ldc) {
      // The vector copies require 16-byte row alignment and the Metal kernel
      // uses 32-bit element indices. Check spans as well as individual strides.
      if (m < 64 || n <= 0 || k <= 0 || lda < k || ldb < k || ldc < n
          || !fits_u32(m) || !fits_u32(n) || !fits_u32(k)
          || !fits_u32(lda) || !fits_u32(ldb) || !fits_u32(ldc)
          || lda % 8 != 0 || ldb % 8 != 0
          || (reinterpret_cast<uintptr_t>(a) & 15u) != 0
          || (reinterpret_cast<uintptr_t>(b) & 15u) != 0
          || uint64_t(m - 1) * lda + k > UINT32_MAX
          || uint64_t(n - 1) * ldb + k > UINT32_MAX
          || uint64_t(m - 1) * ldc + n > UINT32_MAX)
        return false;
      static const bool supported = []() {
        id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
        return device && [device supportsFamily:MTLGPUFamilyApple7];
      }();
      return supported;
    }

    static bool needs_native_prefill_gemm(dim_t m, dim_t n, dim_t k, float beta) {
      // Repeated real Qwen prefill on M1/macOS 27 produced NaNs inside
      // MPSMatrixMultiplication with finite operands. Bypass that large dense
      // projection path using the existing FP32-accumulating native kernel.
      // Keep small projections and other GEMM configurations on their existing
      // paths; this is a correctness workaround, not a driver root-cause claim.
      return m >= 1024 && n >= 1024 && k >= 1024 && beta == 0.f;
    }

    static void simdgroup_gemm_nt_f16(dim_t m,
                                      dim_t n,
                                      dim_t k,
                                      float alpha,
                                      const void* a,
                                      dim_t lda,
                                      const void* b,
                                      dim_t ldb,
                                      float beta,
                                      void* c,
                                      dim_t ldc,
                                      const void* bias = nullptr,
                                      const void* residual = nullptr,
                                      int activation = -1) {
      const char* kernel = "simdgroup_gemm_nt_f16_64x64";
      const NSUInteger tile_m = 64;
      const NSUInteger threads = 128;
      const SimdgroupGemmArgs args{static_cast<uint32_t>(m),
                                   static_cast<uint32_t>(n),
                                   static_cast<uint32_t>(k),
                                   static_cast<uint32_t>(lda),
                                   static_cast<uint32_t>(ldb),
                                   static_cast<uint32_t>(ldc),
                                   alpha,
                                   beta,
                                   bias ? 1u : 0u,
                                   residual ? 1u : 0u,
                                   activation};
      id<MTLComputePipelineState> state = pipeline(kernel);
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, a, dense_matrix_bytes(m, k, lda, sizeof(uint16_t)), 0);
      set_buffer(encoder, b, dense_matrix_bytes(n, k, ldb, sizeof(uint16_t)), 1);
      set_buffer(encoder, c, dense_matrix_bytes(m, n, ldc, sizeof(uint16_t)), 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      set_buffer(encoder,
                 bias ? bias : c,
                 bias ? static_cast<size_t>(n) * sizeof(uint16_t) : sizeof(uint16_t),
                 4);
      set_buffer(encoder,
                 residual ? residual : c,
                 residual ? dense_matrix_bytes(m, n, ldc, sizeof(uint16_t))
                          : sizeof(uint16_t),
                 5);
      [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(n) + 63) / 64,
                                                (static_cast<NSUInteger>(m) + tile_m - 1) / tile_m,
                                                1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel);
      record_profile_event(ProfileEvent::Gemm);
    }

    static void small_m5_gemm_nt_f16(dim_t m,
                                     dim_t n,
                                     dim_t k,
                                     float alpha,
                                     const void* a,
                                     dim_t lda,
                                     const void* b,
                                     dim_t ldb,
                                     float beta,
                                     void* c,
                                     dim_t ldc,
                                     const void* bias = nullptr,
                                     const void* residual = nullptr,
                                     int activation = -1) {
      const char* kernel = "small_m5_gemm_nt_f16";
      const SimdgroupGemmArgs args{static_cast<uint32_t>(m),
                                   static_cast<uint32_t>(n),
                                   static_cast<uint32_t>(k),
                                   static_cast<uint32_t>(lda),
                                   static_cast<uint32_t>(ldb),
                                   static_cast<uint32_t>(ldc),
                                   alpha,
                                   beta,
                                   bias ? 1u : 0u,
                                   residual ? 1u : 0u,
                                   activation};
      id<MTLComputePipelineState> state = pipeline(kernel);
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, a, dense_matrix_bytes(m, k, lda, sizeof(uint16_t)), 0);
      set_buffer(encoder, b, dense_matrix_bytes(n, k, ldb, sizeof(uint16_t)), 1);
      set_buffer(encoder, c, dense_matrix_bytes(m, n, ldc, sizeof(uint16_t)), 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      set_buffer(encoder,
                 bias ? bias : c,
                 bias ? static_cast<size_t>(n) * sizeof(uint16_t) : sizeof(uint16_t),
                 4);
      set_buffer(encoder,
                 residual ? residual : c,
                 residual ? dense_matrix_bytes(m, n, ldc, sizeof(uint16_t))
                          : sizeof(uint16_t),
                 5);
      NSUInteger simd_groups = n >= 4096 ? 8 : 4;
      while (simd_groups * 32 > state.maxTotalThreadsPerThreadgroup)
        simd_groups >>= 1;
      const NSUInteger outputs_per_group = simd_groups * 2;
      [encoder dispatchThreadgroups:MTLSizeMake(
                 (static_cast<NSUInteger>(n) + outputs_per_group - 1)
                   / outputs_per_group,
                 1,
                 1)
               threadsPerThreadgroup:MTLSizeMake(simd_groups * 32, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel);
      record_profile_event(ProfileEvent::Gemm);
    }

    static void tiled_gemm(DataType dtype,
                           bool transpose_a,
                           bool transpose_b,
                           dim_t m,
                           dim_t n,
                           dim_t k,
                           float alpha,
                           const void* a,
                           dim_t lda,
                           dim_t stridea,
                           const void* b,
                           dim_t ldb,
                           dim_t strideb,
                           float beta,
                           void* c,
                           dim_t ldc,
                           dim_t stridec,
                           dim_t batch_size,
                           size_t a_bytes,
                           size_t b_bytes,
                           size_t c_bytes) {
      const TiledGemmArgs args{static_cast<uint32_t>(m),
                               static_cast<uint32_t>(n),
                               static_cast<uint32_t>(k),
                               static_cast<uint32_t>(lda),
                               static_cast<uint32_t>(ldb),
                               static_cast<uint32_t>(ldc),
                               static_cast<uint32_t>(std::max<dim_t>(stridea, 0)),
                               static_cast<uint32_t>(std::max<dim_t>(strideb, 0)),
                               static_cast<uint32_t>(std::max<dim_t>(stridec, 0)),
                               static_cast<uint32_t>(batch_size),
                               transpose_a ? 1u : 0u,
                               transpose_b ? 1u : 0u,
                               alpha,
                               beta};
      id<MTLComputePipelineState> state = pipeline(storage_kernel_name("tiled_gemm", dtype));
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, a, a_bytes, 0);
      set_buffer(encoder, b, b_bytes, 1);
      set_buffer(encoder, c, c_bytes, 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      [encoder setThreadgroupMemoryLength:512 * sizeof(float) atIndex:0];
      [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(n) + 15) / 16,
                                                (static_cast<NSUInteger>(m) + 15) / 16,
                                                static_cast<NSUInteger>(batch_size))
               threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(storage_kernel_name("tiled_gemm", dtype).c_str());
    }

    static void generic_gemm(DataType dtype,
                             bool transpose_a,
                             bool transpose_b,
                             dim_t m,
                             dim_t n,
                             dim_t k,
                             float alpha,
                             const void* a,
                             dim_t lda,
                             dim_t stridea,
                             const void* b,
                             dim_t ldb,
                             dim_t strideb,
                             float beta,
                             void* c,
                             dim_t ldc,
                             dim_t stridec,
                             dim_t batch_size) {
      const size_t element_size = dtype_size(dtype);
      const dim_t a_rows = transpose_a ? k : m;
      const dim_t a_cols = transpose_a ? m : k;
      const dim_t b_rows = transpose_b ? n : k;
      const dim_t b_cols = transpose_b ? k : n;
      const size_t a_elements = dense_matrix_elements(a_rows, a_cols, lda);
      const size_t b_elements = dense_matrix_elements(b_rows, b_cols, ldb);
      const size_t c_elements = dense_matrix_elements(m, n, ldc);
      const size_t a_bytes = strided_array_bytes(a_elements, stridea, batch_size, element_size);
      const size_t b_bytes = strided_array_bytes(b_elements, strideb, batch_size, element_size);
      const size_t c_bytes = strided_array_bytes(c_elements, stridec, batch_size, element_size);
      if (fits_u32(m) && fits_u32(n) && fits_u32(k)
          && fits_u32(lda) && fits_u32(ldb) && fits_u32(ldc)
          && fits_u32(std::max<dim_t>(stridea, 0))
          && fits_u32(std::max<dim_t>(strideb, 0))
          && fits_u32(std::max<dim_t>(stridec, 0))
          && fits_u32(batch_size)
          // The tiled kernel also forms batch/row offsets in uint.
          && a_bytes / element_size <= UINT32_MAX
          && b_bytes / element_size <= UINT32_MAX
          && c_bytes / element_size <= UINT32_MAX) {
        tiled_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                   a, lda, stridea, b, ldb, strideb, beta,
                   c, ldc, stridec, batch_size, a_bytes, b_bytes, c_bytes);
        record_profile_event(ProfileEvent::Gemm);
        return;
      }
      const GenericGemmArgs args{static_cast<uint64_t>(m),
                                 static_cast<uint64_t>(n),
                                 static_cast<uint64_t>(k),
                                 static_cast<uint64_t>(lda),
                                 static_cast<uint64_t>(ldb),
                                 static_cast<uint64_t>(ldc),
                                 static_cast<uint64_t>(std::max<dim_t>(stridea, 0)),
                                 static_cast<uint64_t>(std::max<dim_t>(strideb, 0)),
                                 static_cast<uint64_t>(std::max<dim_t>(stridec, 0)),
                                 static_cast<uint64_t>(batch_size),
                                 transpose_a ? 1u : 0u,
                                 transpose_b ? 1u : 0u,
                                 alpha,
                                 beta};
      run_1d(storage_kernel_name("generic_gemm", dtype),
             static_cast<uint64_t>(batch_size * m * n),
             {{a, a_bytes}, {b, b_bytes}, {c, c_bytes}},
             &args,
             sizeof(args),
             3);
      record_profile_event(ProfileEvent::Gemm);
    }

    static void int8_gemm_impl(bool transpose_a,
                               bool transpose_b,
                               dim_t m,
                               dim_t n,
                               dim_t k,
                               float alpha,
                               const int8_t* a,
                               dim_t lda,
                               dim_t stridea,
                               const int8_t* b,
                               dim_t ldb,
                               dim_t strideb,
                               float beta,
                               int32_t* c,
                               dim_t ldc,
                               dim_t stridec,
                               dim_t batch_size) {
      if (batch_size <= 0 || m <= 0 || n <= 0)
        return;
      if (stridea < 0 || strideb < 0 || stridec < 0)
        throw std::invalid_argument("MPS INT8 GEMM received a negative batch stride");

      const dim_t a_rows = transpose_a ? k : m;
      const dim_t a_cols = transpose_a ? m : k;
      const dim_t b_rows = transpose_b ? n : k;
      const dim_t b_cols = transpose_b ? k : n;
      const size_t a_elements = dense_matrix_elements(a_rows, a_cols, lda);
      const size_t b_elements = dense_matrix_elements(b_rows, b_cols, ldb);
      const size_t c_elements = dense_matrix_elements(m, n, ldc);
      const size_t a_bytes = strided_array_bytes(a_elements, stridea, batch_size, sizeof(int8_t));
      const size_t b_bytes = strided_array_bytes(b_elements, strideb, batch_size, sizeof(int8_t));
      const size_t c_bytes = strided_array_bytes(c_elements, stridec, batch_size, sizeof(int32_t));

      if (fits_u32(m) && fits_u32(n) && fits_u32(k)
          && fits_u32(lda) && fits_u32(ldb) && fits_u32(ldc)
          && fits_u32(stridea) && fits_u32(strideb) && fits_u32(stridec)
          && fits_u32(batch_size)) {
        const TiledGemmArgs args{static_cast<uint32_t>(m),
                                 static_cast<uint32_t>(n),
                                 static_cast<uint32_t>(k),
                                 static_cast<uint32_t>(lda),
                                 static_cast<uint32_t>(ldb),
                                 static_cast<uint32_t>(ldc),
                                 static_cast<uint32_t>(stridea),
                                 static_cast<uint32_t>(strideb),
                                 static_cast<uint32_t>(stridec),
                                 static_cast<uint32_t>(batch_size),
                                 transpose_a ? 1u : 0u,
                                 transpose_b ? 1u : 0u,
                                 alpha,
                                 beta};
        id<MTLComputePipelineState> state = pipeline("tiled_gemm_i8_i32");
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];
        set_buffer(encoder, a, a_bytes, 0);
        set_buffer(encoder, b, b_bytes, 1);
        set_buffer(encoder, c, c_bytes, 2);
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        [encoder setThreadgroupMemoryLength:512 * sizeof(int32_t) atIndex:0];
        [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(n) + 15) / 16,
                                                  (static_cast<NSUInteger>(m) + 15) / 16,
                                                  static_cast<NSUInteger>(batch_size))
                 threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch("tiled_gemm_i8_i32");
      } else {
        const GenericGemmArgs args{static_cast<uint64_t>(m),
                                   static_cast<uint64_t>(n),
                                   static_cast<uint64_t>(k),
                                   static_cast<uint64_t>(lda),
                                   static_cast<uint64_t>(ldb),
                                   static_cast<uint64_t>(ldc),
                                   static_cast<uint64_t>(stridea),
                                   static_cast<uint64_t>(strideb),
                                   static_cast<uint64_t>(stridec),
                                   static_cast<uint64_t>(batch_size),
                                   transpose_a ? 1u : 0u,
                                   transpose_b ? 1u : 0u,
                                   alpha,
                                   beta};
        run_1d("generic_gemm_i8_i32",
               static_cast<uint64_t>(batch_size * m * n),
               {{a, a_bytes}, {b, b_bytes}, {c, c_bytes}},
               &args,
               sizeof(args),
               3);
      }
      record_profile_event(ProfileEvent::Gemm);
    }

    void gemm_int8(bool transpose_a,
                   bool transpose_b,
                   dim_t m,
                   dim_t n,
                   dim_t k,
                   float alpha,
                   const int8_t* a,
                   dim_t lda,
                   const int8_t* b,
                   dim_t ldb,
                   float beta,
                   int32_t* c,
                   dim_t ldc) {
      StreamGuard stream_guard;
      int8_gemm_impl(transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
    }

    bool gemm_weight_only_int8_with_epilogue(const void* a,
                                             const int8_t* b,
                                             const float* b_scales,
                                             dim_t b_scale_size,
                                             const void* bias,
                                             const void* residual,
                                             void* output,
                                             dim_t m,
                                             dim_t n,
                                             dim_t k,
                                             int activation) {
      StreamGuard stream_guard;
      static const bool enabled = []() {
        const char* value = std::getenv("CT2_MPS_USE_WEIGHT_ONLY_INT8");
        return !value || value[0] == '\0' || std::string(value) != "0";
      }();
      if (!enabled
          || m <= 0 || m > 32 || n <= 0 || k <= 0
          || !fits_u32(m) || !fits_u32(n) || !fits_u32(k)
          || (b_scale_size != 1 && b_scale_size != n))
        return false;
      if ((k & 3) == 0
          && ((reinterpret_cast<uintptr_t>(a) & 7u) != 0
              || (reinterpret_cast<uintptr_t>(b) & 3u) != 0))
        return false;

      const Int8DenseArgs args{static_cast<uint32_t>(m),
                               static_cast<uint32_t>(n),
                               static_cast<uint32_t>(k),
                               0,
                               static_cast<uint32_t>(b_scale_size),
                               bias ? 1u : 0u,
                               residual ? 1u : 0u,
                               activation};
      constexpr NSUInteger threads = 128;
      constexpr NSUInteger simdgroups = threads / 32;
      const char* kernel = nullptr;
      NSUInteger rows_per_block = 0;
      NSUInteger outputs_per_simdgroup = 0;
      static const bool use_simdgroup = []() {
        const char* value = std::getenv("CT2_MPS_USE_INT8_SIMDGROUP");
        return !value || value[0] == '\0' || std::string(value) != "0";
      }();
      if (use_simdgroup) {
        kernel = "simdgroup_gemm_nt_i8_f16_16x64";
        rows_per_block = 16;
        // The four SIMD groups jointly cover one 64-column tile.
        outputs_per_simdgroup = 16;
      } else if (m <= 4) {
        kernel = "weight_only_int8_dense_m4_f16";
        rows_per_block = 4;
        outputs_per_simdgroup = 2;
      } else if (m <= 8) {
        kernel = "weight_only_int8_dense_m8_f16";
        rows_per_block = 8;
        outputs_per_simdgroup = 2;
      } else {
        kernel = "weight_only_int8_dense_m16_f16";
        rows_per_block = 16;
        outputs_per_simdgroup = 1;
      }
      id<MTLComputePipelineState> state = pipeline(kernel);
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, a, static_cast<size_t>(m * k) * sizeof(uint16_t), 0);
      set_buffer(encoder, b, static_cast<size_t>(n * k), 1);
      set_buffer(encoder,
                 b_scales,
                 static_cast<size_t>(b_scale_size) * sizeof(float),
                 2);
      set_buffer(encoder,
                 bias ? bias : output,
                 bias ? static_cast<size_t>(n) * sizeof(uint16_t) : sizeof(uint16_t),
                 3);
      set_buffer(encoder,
                 residual ? residual : output,
                 residual ? static_cast<size_t>(m * n) * sizeof(uint16_t)
                          : sizeof(uint16_t),
                 4);
      set_buffer(encoder,
                 output,
                 static_cast<size_t>(m * n) * sizeof(uint16_t),
                 5);
      [encoder setBytes:&args length:sizeof(args) atIndex:6];
      [encoder dispatchThreadgroups:MTLSizeMake(
          (static_cast<NSUInteger>(n) + simdgroups * outputs_per_simdgroup - 1)
            / (simdgroups * outputs_per_simdgroup),
          (static_cast<NSUInteger>(m) + rows_per_block - 1) / rows_per_block,
          1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      record_compute_dispatch(kernel);
      record_profile_event(ProfileEvent::Gemm);
      log_gemm(DataType::INT8,
               false,
               true,
               m,
               n,
               k,
               k,
               k,
               n,
               1,
               0,
               0,
               0,
               "weight_only_f16");
      if (profile_enabled()) {
        const std::string detail = "int8_weight_only m=" + std::to_string(m)
                                   + " n=" + std::to_string(n)
                                   + " k=" + std::to_string(k);
        record_profile_detail(detail.c_str());
      }
      return true;
    }

    void gemm_int8_batch_strided(bool transpose_a,
                                 bool transpose_b,
                                 dim_t m,
                                 dim_t n,
                                 dim_t k,
                                 float alpha,
                                 const int8_t* a,
                                 dim_t lda,
                                 dim_t stridea,
                                 const int8_t* b,
                                 dim_t ldb,
                                 dim_t strideb,
                                 float beta,
                                 int32_t* c,
                                 dim_t ldc,
                                 dim_t stridec,
                                 dim_t batch_size) {
      StreamGuard stream_guard;
      int8_gemm_impl(transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, stridea, b, ldb, strideb, beta,
                     c, ldc, stridec, batch_size);
    }

    void gemv(DataType dtype,
              bool transpose_a,
              bool transpose_b,
              dim_t m,
              dim_t k,
              float alpha,
              const void* a,
              dim_t lda,
              dim_t stridea,
              const void* b,
              dim_t ldb,
              dim_t strideb,
              float beta,
              void* c,
              dim_t ldc,
              dim_t stridec,
              dim_t batch_size) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || m == 0)
        return;
      if (dtype != DataType::FLOAT32 && dtype != DataType::FLOAT16 && dtype != DataType::BFLOAT16)
        throw std::invalid_argument("unsupported MPS GEMV dtype");

      const size_t element_size = dtype_size(dtype);
      const dim_t a_rows = transpose_a ? k : m;
      const dim_t a_cols = transpose_a ? m : k;
      const size_t a_elements = dense_matrix_elements(a_rows, a_cols, lda);
      const size_t b_elements = transpose_b ? static_cast<size_t>(k) : dense_matrix_elements(k, 1, ldb);
      const size_t c_elements = dense_matrix_elements(m, 1, ldc);

      const GemvArgs args{static_cast<uint64_t>(m),
                          1,
                          static_cast<uint64_t>(k),
                          static_cast<uint64_t>(lda),
                          static_cast<uint64_t>(ldb),
                          static_cast<uint64_t>(ldc),
                          static_cast<uint64_t>(std::max<dim_t>(stridea, 0)),
                          static_cast<uint64_t>(std::max<dim_t>(strideb, 0)),
                          static_cast<uint64_t>(std::max<dim_t>(stridec, 0)),
                          static_cast<uint64_t>(batch_size),
                          transpose_a ? 1u : 0u,
                          transpose_b ? 1u : 0u,
                          alpha,
                          beta,
                          0,
                          0,
                          -1};

      run_rows(storage_kernel_name("gemv", dtype),
               static_cast<uint64_t>(batch_size * m),
               reduction_threads(k),
               {{a, strided_array_bytes(a_elements, stridea, batch_size, element_size)},
                {b, strided_array_bytes(b_elements, strideb, batch_size, element_size)},
                {c, strided_array_bytes(c_elements, stridec, batch_size, element_size)}},
               &args,
               sizeof(args),
               3);
      record_profile_event(ProfileEvent::Gemv);
    }

    void gemv_row(DataType dtype,
                  bool transpose_a,
                  bool transpose_b,
                  dim_t n,
                  dim_t k,
                  float alpha,
                  const void* a,
                  dim_t lda,
                  dim_t stridea,
                  const void* b,
                  dim_t ldb,
                  dim_t strideb,
                  float beta,
                  void* c,
                  dim_t ldc,
                  dim_t stridec,
                  dim_t batch_size,
                  const void* bias,
                  const void* residual,
                  int activation) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || n == 0)
        return;
      if (dtype != DataType::FLOAT32 && dtype != DataType::FLOAT16 && dtype != DataType::BFLOAT16)
        throw std::invalid_argument("unsupported MPS row GEMV dtype");
      if ((bias || residual || activation >= 0)
          && (dtype != DataType::FLOAT16 || !transpose_b))
        throw std::invalid_argument("fused MPS row GEMV requires FP16 output-major weights");

      const size_t element_size = dtype_size(dtype);
      const size_t a_elements = transpose_a
                                ? dense_matrix_elements(k, 1, lda)
                                : static_cast<size_t>(k);
      const dim_t b_rows = transpose_b ? n : k;
      const dim_t b_cols = transpose_b ? k : n;
      const size_t b_elements = dense_matrix_elements(b_rows, b_cols, ldb);
      const size_t c_elements = dense_matrix_elements(1, n, ldc);

      const GemvArgs args{1,
                          static_cast<uint64_t>(n),
                          static_cast<uint64_t>(k),
                          static_cast<uint64_t>(lda),
                          static_cast<uint64_t>(ldb),
                          static_cast<uint64_t>(ldc),
                          static_cast<uint64_t>(std::max<dim_t>(stridea, 0)),
                          static_cast<uint64_t>(std::max<dim_t>(strideb, 0)),
                          static_cast<uint64_t>(std::max<dim_t>(stridec, 0)),
                          static_cast<uint64_t>(batch_size),
                          transpose_a ? 1u : 0u,
                          transpose_b ? 1u : 0u,
                          alpha,
                          beta,
                          bias ? 1u : 0u,
                          residual ? 1u : 0u,
                          activation};

      // Dense linear weights are stored by CTranslate2 as [N, K] and called
      // with transpose_b=true, which is already the packed output-major layout
      // required by the decode kernel.  Keep dynamic attention matrices on the
      // generic path because their non-transposed layout changes every step.
      if (dtype == DataType::FLOAT16 && transpose_b) {
        id<MTLComputePipelineState> state = pipeline("gemv_row_output_major_f16");
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];
        set_buffer(encoder,
                   a,
                   strided_array_bytes(a_elements, stridea, batch_size, element_size),
                   0);
        const size_t b_bytes =
          strided_array_bytes(b_elements, strideb, batch_size, element_size);
        if (batch_size == 1 && strideb == 0) {
          const PackedWeightInfo packed = output_major_weight(dtype, b, n, k, ldb, b_bytes);
          record_metal_buffer_use((__bridge void*)packed.buffer);
          [encoder setBuffer:packed.buffer offset:packed.offset atIndex:1];
        } else {
          set_buffer(encoder, b, b_bytes, 1);
        }
        set_buffer(encoder,
                   c,
                   strided_array_bytes(c_elements, stridec, batch_size, element_size),
                   2);
        [encoder setBytes:&args length:sizeof(args) atIndex:3];
        set_buffer(encoder,
                   bias ? bias : c,
                   bias ? static_cast<size_t>(n) * element_size : element_size,
                   4);
        set_buffer(encoder,
                   residual ? residual : c,
                   residual
                     ? strided_array_bytes(c_elements, stridec, batch_size, element_size)
                     : element_size,
                   5);
        const NSUInteger simd_groups = n >= 4096 ? 8 : 4;
        const NSUInteger outputs_per_group = simd_groups * 4;
        [encoder dispatchThreadgroups:MTLSizeMake((static_cast<NSUInteger>(n)
                                                   + outputs_per_group - 1)
                                                  / outputs_per_group,
                                                  static_cast<NSUInteger>(batch_size),
                                                  1)
                 threadsPerThreadgroup:MTLSizeMake(simd_groups * 32, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch("gemv_row_output_major_f16");
        record_profile_event(ProfileEvent::Gemv);
        return;
      }

      run_rows(storage_kernel_name("gemv_row", dtype),
               static_cast<uint64_t>(batch_size * n),
               reduction_threads(k),
               {{a, strided_array_bytes(a_elements, stridea, batch_size, element_size)},
                {b, strided_array_bytes(b_elements, strideb, batch_size, element_size)},
                {c, strided_array_bytes(c_elements, stridec, batch_size, element_size)}},
               &args,
               sizeof(args),
               3);
      record_profile_event(ProfileEvent::Gemv);
    }

    bool gemm_with_epilogue(DataType dtype,
                            bool transpose_a,
                            bool transpose_b,
                            dim_t m,
                            dim_t n,
                            dim_t k,
                            float alpha,
                            const void* a,
                            dim_t lda,
                            const void* b,
                            dim_t ldb,
                            float beta,
                            void* c,
                            dim_t ldc,
                            const void* bias,
                            const void* residual,
                            int activation) {
      StreamGuard stream_guard;
      if (dtype == DataType::FLOAT16
          && !transpose_a
          && transpose_b
          && m == 5
          && small_m5_gemm_layout_supported(a, lda, b, ldb, k)
          && fits_u32(n) && fits_u32(k)
          && fits_u32(lda) && fits_u32(ldb) && fits_u32(ldc)) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "small_m5_nt_f16_epilogue");
        small_m5_gemm_nt_f16(m, n, k, alpha,
                             a, lda, b, ldb, beta, c, ldc,
                             bias, residual, activation);
        return true;
      }
      if (!simdgroup_gemm_enabled()
          || dtype != DataType::FLOAT16
          || transpose_a
          || !transpose_b
          || !simdgroup_gemm_layout_supported(a, lda, b, ldb, m, n, k, ldc))
        return false;

      log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
               1, 0, 0, 0, "simdgroup_nt_f16_epilogue");
      simdgroup_gemm_nt_f16(m, n, k, alpha,
                            a, lda, b, ldb, beta, c, ldc,
                            bias, residual, activation);
      return true;
    }

    #include "mps/moe_kernels.inc"

    void gemm(DataType dtype,
              bool transpose_a,
              bool transpose_b,
              dim_t m,
              dim_t n,
              dim_t k,
              float alpha,
              const void* a,
              dim_t lda,
              const void* b,
              dim_t ldb,
              float beta,
              void* c,
              dim_t ldc) {
      StreamGuard stream_guard;
      if (!supports_gemm_type(dtype))
        throw std::invalid_argument("unsupported MPS GEMM dtype");
      if (m == 0 || n == 0)
        return;
      if (m == 1) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "row_gemv");
        gemv_row(dtype,
                 transpose_a,
                 transpose_b,
                 n,
                 k,
                 alpha,
                 a,
                 lda,
                 0,
                 b,
                 ldb,
                 0,
                 beta,
                 c,
                 ldc,
                 0,
                 1);
        return;
      }
      if (n == 1) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "column_gemv");
        gemv(dtype,
             transpose_a,
             transpose_b,
             m,
             k,
             alpha,
             a,
             lda,
             0,
             b,
             ldb,
             0,
             beta,
             c,
             ldc,
             0,
             1);
        return;
      }

      if (dtype == DataType::FLOAT16
          && !transpose_a
          && transpose_b
          && m == 5
          && small_m5_gemm_layout_supported(a, lda, b, ldb, k)
          && fits_u32(n) && fits_u32(k)
          && fits_u32(lda) && fits_u32(ldb) && fits_u32(ldc)) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "small_m5_nt_f16");
        small_m5_gemm_nt_f16(m, n, k, alpha,
                             a, lda, b, ldb, beta, c, ldc);
        return;
      }

      // CTranslate2 Dense weights use the output-major [N, K] layout. Large
      // prefill projections need the native path for correctness. The wider
      // medium-M tuning range remains opt-in and is not an automatic epilogue
      // fusion: keep the established separate bias/activation boundaries.
      if (dtype == DataType::FLOAT16
          && !transpose_a
          && transpose_b
          && (needs_native_prefill_gemm(m, n, k, beta) || simdgroup_gemm_enabled())
          && simdgroup_gemm_layout_supported(a, lda, b, ldb, m, n, k, ldc)) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "simdgroup_nt_f16");
        simdgroup_gemm_nt_f16(m, n, k, alpha,
                              a, lda, b, ldb, beta, c, ldc);
        return;
      }

      if (dtype == DataType::FLOAT16 && !transpose_a && transpose_b
          && needs_native_prefill_gemm(m, n, k, beta)) {
        // Unsupported SIMD-group hardware, alignment or index spans must not
        // silently re-enter the affected MPSMatrix route. The scalar tiled
        // Metal implementation supports these layouts without host copies.
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "generic_prefill_fallback");
        generic_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
        return;
      }

      // MPSMatrix does not expose a portable BF16 matrix type on the minimum
      // deployment target. The custom kernel stores BF16 as ushort and
      // accumulates in FP32, so it works consistently on all supported Macs.
      if (dtype == DataType::BFLOAT16) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "bf16_tiled");
        generic_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
        return;
      }

      const size_t element_size = dtype_size(dtype);
      const dim_t a_rows = transpose_a ? k : m;
      const dim_t a_cols = transpose_a ? m : k;
      const dim_t b_rows = transpose_b ? n : k;
      const dim_t b_cols = transpose_b ? k : n;

      // Scaled MPSMatrix operations can read C even with beta zero.
      // Clear admitted contiguous outputs; preserve the established generic
      // path for padded outputs and small unaligned score matrices.
      if ((beta == 0.f && alpha != 1.f
           && !scaled_mps_output_layout_supported(m, n, k, ldc, element_size, alpha))
          || !mps_matrix_shape_preferred(m, n, lda, ldb, ldc, element_size)
          || !mps_matrix_layout_supported(a_rows, a_cols, lda)
          || !mps_matrix_layout_supported(b_rows, b_cols, ldb)
          || !mps_matrix_layout_supported(m, n, ldc)) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 1, 0, 0, 0, "generic_unaligned");
        generic_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, 0, b, ldb, 0, beta, c, ldc, 0, 1);
        return;
      }

      log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
               1, 0, 0, 0, "mps_matrix");

      if (beta == 0.f && alpha != 1.f) {
        const uint32_t zero_bits = 0;  // FP16 and FP32 share the all-zero encoding.
        fill(dtype, &zero_bits, c, m * n);
      }

      id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
      if (!device)
        throw std::runtime_error("MPS device/queue not available");

      NSUInteger offset_a = 0;
      NSUInteger offset_b = 0;
      NSUInteger offset_c = 0;
      id<MTLBuffer> buf_a = mtl_buffer(a, dense_matrix_bytes(a_rows, a_cols, lda, element_size), offset_a);
      id<MTLBuffer> buf_b = mtl_buffer(b, dense_matrix_bytes(b_rows, b_cols, ldb, element_size), offset_b);
      id<MTLBuffer> buf_c = mtl_buffer(c, dense_matrix_bytes(m, n, ldc, element_size), offset_c);

      @autoreleasepool {
        const MPSDataType matrix_type = mps_matrix_data_type(dtype);
        MPSMatrixDescriptor* desc_a =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(a_rows)
                                                columns:static_cast<NSUInteger>(a_cols)
                                               rowBytes:static_cast<NSUInteger>(lda * element_size)
                                               dataType:matrix_type];
        MPSMatrixDescriptor* desc_b =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(b_rows)
                                                columns:static_cast<NSUInteger>(b_cols)
                                               rowBytes:static_cast<NSUInteger>(ldb * element_size)
                                               dataType:matrix_type];
        MPSMatrixDescriptor* desc_c =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(m)
                                                columns:static_cast<NSUInteger>(n)
                                               rowBytes:static_cast<NSUInteger>(ldc * element_size)
                                               dataType:matrix_type];
        // MPS descriptor factories return autoreleased objects. Keep them
        // alive until GPU completion while draining the worker-local pool now.
        record_metal_object_use((__bridge void*)desc_a);
        record_metal_object_use((__bridge void*)desc_b);
        record_metal_object_use((__bridge void*)desc_c);

        MPSMatrix* mat_a = [[MPSMatrix alloc] initWithBuffer:buf_a offset:offset_a descriptor:desc_a];
        MPSMatrix* mat_b = [[MPSMatrix alloc] initWithBuffer:buf_b offset:offset_b descriptor:desc_b];
        MPSMatrix* mat_c = [[MPSMatrix alloc] initWithBuffer:buf_c offset:offset_c descriptor:desc_c];
        record_metal_object_use((__bridge void*)mat_a);
        record_metal_object_use((__bridge void*)mat_b);
        record_metal_object_use((__bridge void*)mat_c);

        MPSMatrixMultiplication* matmul = gemm_kernel(device,
                                                      dtype,
                                                      transpose_a,
                                                      transpose_b,
                                                      m,
                                                      n,
                                                      k,
                                                      1,
                                                      alpha,
                                                      beta);
        // The kernel is owned by this thread's cache and goes away with the
        // thread, possibly before the command buffer it was encoded into has
        // run. Hold it until then, like the matrices above.
        record_metal_object_use((__bridge void*)matmul);

        end_active_encoder();
        id<MTLCommandBuffer> active_command_buffer =
          (__bridge id<MTLCommandBuffer>)command_buffer();
        [matmul encodeToCommandBuffer:active_command_buffer
                           leftMatrix:mat_a
                          rightMatrix:mat_b
                          resultMatrix:mat_c];
        record_compute_dispatch("mps_matrix_gemm");
        record_profile_event(ProfileEvent::Gemm);

#if !__has_feature(objc_arc)
        [mat_a release];
        [mat_b release];
        [mat_c release];
#endif
      }
    }

    void gemm_batch_strided(DataType dtype,
                            bool transpose_a,
                            bool transpose_b,
                            dim_t m,
                            dim_t n,
                            dim_t k,
                            float alpha,
                            const void* a,
                            dim_t lda,
                            dim_t stridea,
                            const void* b,
                            dim_t ldb,
                            dim_t strideb,
                            float beta,
                            void* c,
                            dim_t ldc,
                            dim_t stridec,
                            dim_t batch_size) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || m == 0 || n == 0)
        return;
      if (m == 1) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 batch_size, stridea, strideb, stridec, "batched_row_gemv");
        gemv_row(dtype,
                 transpose_a,
                 transpose_b,
                 n,
                 k,
                 alpha,
                 a,
                 lda,
                 stridea,
                 b,
                 ldb,
                 strideb,
                 beta,
                 c,
                 ldc,
                 stridec,
                 batch_size);
        return;
      }
      if (n == 1) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 batch_size, stridea, strideb, stridec, "batched_column_gemv");
        gemv(dtype,
             transpose_a,
             transpose_b,
             m,
             k,
             alpha,
             a,
             lda,
             stridea,
             b,
             ldb,
             strideb,
             beta,
             c,
             ldc,
             stridec,
             batch_size);
        return;
      }
      if (batch_size == 1) {
        gemm(dtype,
             transpose_a,
             transpose_b,
             m,
             n,
             k,
             alpha,
             a,
             lda,
             b,
             ldb,
             beta,
             c,
             ldc);
        return;
      }
      if (!supports_gemm_type(dtype))
        throw std::invalid_argument("unsupported MPS batched GEMM dtype");

      if (dtype == DataType::BFLOAT16) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 batch_size, stridea, strideb, stridec, "bf16_tiled_batched");
        generic_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, stridea, b, ldb, strideb, beta,
                     c, ldc, stridec, batch_size);
        return;
      }

      const dim_t a_rows = transpose_a ? k : m;
      const dim_t a_cols = transpose_a ? m : k;
      const dim_t b_rows = transpose_b ? n : k;
      const dim_t b_cols = transpose_b ? k : n;
      const size_t a_elements = dense_matrix_elements(a_rows, a_cols, lda);
      const size_t b_elements = dense_matrix_elements(b_rows, b_cols, ldb);
      const size_t c_elements = dense_matrix_elements(m, n, ldc);
      const size_t element_size = dtype_size(dtype);

      if (stridea < 0 || strideb < 0 || stridec <= 0)
        throw std::invalid_argument("MPS batched GEMM received an invalid negative/output stride");
      const bool invalid_dense_stride =
          (stridea > 0 && static_cast<size_t>(stridea) < a_elements)
          || (strideb > 0 && static_cast<size_t>(strideb) < b_elements)
          || static_cast<size_t>(stridec) < c_elements;
      // Preserve the established scaled-output dispatch, as in gemm above.
      const bool unsupported_mps_layout =
        (beta == 0.f && alpha != 1.f
           && !scaled_mps_output_layout_supported(m, n, k, ldc, element_size, alpha))
        || !mps_matrix_shape_preferred(m, n, lda, ldb, ldc, element_size)
        || !mps_matrix_layout_supported(a_rows, a_cols, lda)
        || !mps_matrix_layout_supported(b_rows, b_cols, ldb)
        || !mps_matrix_layout_supported(m, n, ldc)
        // Some MPS implementations ignore matrixBytes padding between matrices.
        // Keep gaps and input broadcasts on the generic path.
        || static_cast<size_t>(stridea) != static_cast<size_t>(a_rows) * lda
        || static_cast<size_t>(strideb) != static_cast<size_t>(b_rows) * ldb
        || static_cast<size_t>(stridec) != static_cast<size_t>(m) * ldc;
      if (invalid_dense_stride || unsupported_mps_layout) {
        log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
                 batch_size, stridea, strideb, stridec, "generic_batched");
        generic_gemm(dtype, transpose_a, transpose_b, m, n, k, alpha,
                     a, lda, stridea, b, ldb, strideb, beta,
                     c, ldc, stridec, batch_size);
        return;
      }

      log_gemm(dtype, transpose_a, transpose_b, m, n, k, lda, ldb, ldc,
               batch_size, stridea, strideb, stridec, "mps_matrix_batched");

      if (beta == 0.f && alpha != 1.f) {
        const uint32_t zero_bits = 0;
        fill(dtype, &zero_bits, c, batch_size * m * n);
      }

      id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
      if (!device)
        throw std::runtime_error("MPS device/queue not available");

      NSUInteger offset_a = 0;
      NSUInteger offset_b = 0;
      NSUInteger offset_c = 0;
      id<MTLBuffer> buf_a =
        mtl_buffer(a, strided_matrix_array_bytes(a_rows, a_cols, lda, stridea, batch_size, element_size), offset_a);
      id<MTLBuffer> buf_b =
        mtl_buffer(b, strided_matrix_array_bytes(b_rows, b_cols, ldb, strideb, batch_size, element_size), offset_b);
      id<MTLBuffer> buf_c =
        mtl_buffer(c, strided_matrix_array_bytes(m, n, ldc, stridec, batch_size, element_size), offset_c);

      @autoreleasepool {
        const MPSDataType matrix_type = mps_matrix_data_type(dtype);
        MPSMatrixDescriptor* desc_a =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(a_rows)
                                                columns:static_cast<NSUInteger>(a_cols)
                                               matrices:static_cast<NSUInteger>(batch_size)
                                               rowBytes:static_cast<NSUInteger>(lda * element_size)
                                            matrixBytes:static_cast<NSUInteger>(stridea * element_size)
                                               dataType:matrix_type];
        MPSMatrixDescriptor* desc_b =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(b_rows)
                                                columns:static_cast<NSUInteger>(b_cols)
                                               matrices:static_cast<NSUInteger>(batch_size)
                                               rowBytes:static_cast<NSUInteger>(ldb * element_size)
                                            matrixBytes:static_cast<NSUInteger>(strideb * element_size)
                                               dataType:matrix_type];
        MPSMatrixDescriptor* desc_c =
          [MPSMatrixDescriptor matrixDescriptorWithRows:static_cast<NSUInteger>(m)
                                                columns:static_cast<NSUInteger>(n)
                                               matrices:static_cast<NSUInteger>(batch_size)
                                               rowBytes:static_cast<NSUInteger>(ldc * element_size)
                                            matrixBytes:static_cast<NSUInteger>(stridec * element_size)
                                               dataType:matrix_type];
        record_metal_object_use((__bridge void*)desc_a);
        record_metal_object_use((__bridge void*)desc_b);
        record_metal_object_use((__bridge void*)desc_c);

        MPSMatrix* mat_a = [[MPSMatrix alloc] initWithBuffer:buf_a offset:offset_a descriptor:desc_a];
        MPSMatrix* mat_b = [[MPSMatrix alloc] initWithBuffer:buf_b offset:offset_b descriptor:desc_b];
        MPSMatrix* mat_c = [[MPSMatrix alloc] initWithBuffer:buf_c offset:offset_c descriptor:desc_c];
        record_metal_object_use((__bridge void*)mat_a);
        record_metal_object_use((__bridge void*)mat_b);
        record_metal_object_use((__bridge void*)mat_c);
        MPSMatrixMultiplication* matmul = gemm_kernel(device,
                                                      dtype,
                                                      transpose_a,
                                                      transpose_b,
                                                      m,
                                                      n,
                                                      k,
                                                      batch_size,
                                                      alpha,
                                                      beta);
        // See gemm(): the kernel must outlive the encoded work, not the thread.
        record_metal_object_use((__bridge void*)matmul);

        end_active_encoder();
        id<MTLCommandBuffer> active_command_buffer =
          (__bridge id<MTLCommandBuffer>)command_buffer();
        [matmul encodeToCommandBuffer:active_command_buffer
                           leftMatrix:mat_a
                          rightMatrix:mat_b
                          resultMatrix:mat_c];
        record_compute_dispatch("mps_matrix_batched_gemm");
        record_profile_event(ProfileEvent::Gemm);

#if !__has_feature(objc_arc)
        [mat_a release];
        [mat_b release];
        [mat_c release];
#endif
      }
    }

    bool supports_topk(DataType dtype, dim_t k) {
      if ((dtype != DataType::FLOAT32
              && dtype != DataType::FLOAT16
              && dtype != DataType::BFLOAT16)
          || k <= 0
          || k > 16)
        return false;
      // Every supported k goes through the custom kernels (argmax for k == 1,
      // small_topk up to 16). MPSMatrixFindTopK is not used: when a row has
      // fewer than k finite candidates it pads the exhausted slots with 0 and a
      // bogus index instead of returning the masked input, and a beam search
      // would read that 0 as the best score. It also needs 16-byte result rows.
      return true;
    }

    static void argmax(DataType dtype,
                       const void* input,
                       void* values,
                       int32_t* indices,
                       dim_t batch_size,
                       dim_t depth) {
      const size_t element_size = dtype_size(dtype);
      const SoftmaxArgs args{static_cast<uint64_t>(batch_size),
                             static_cast<uint64_t>(depth),
                             0,
                             0};
      id<MTLComputePipelineState> state = pipeline(kernel_name("argmax", dtype));
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, input, static_cast<size_t>(batch_size * depth) * element_size, 0);
      set_buffer(encoder, values, static_cast<size_t>(batch_size) * element_size, 1);
      set_buffer(encoder, indices, static_cast<size_t>(batch_size) * sizeof(int32_t), 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      NSUInteger threads = reduction_threads(depth);
      while (threads > state.maxTotalThreadsPerThreadgroup)
        threads >>= 1;
      const NSUInteger scratch_bytes = ((threads * sizeof(float) + 15) / 16) * 16;
      [encoder setThreadgroupMemoryLength:scratch_bytes atIndex:0];
      [encoder setThreadgroupMemoryLength:scratch_bytes atIndex:1];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel_name("argmax", dtype).c_str());
      record_profile_event(ProfileEvent::TopKGpu);
    }

    static void small_topk(DataType dtype,
                           const void* input,
                           void* values,
                           int32_t* indices,
                           dim_t batch_size,
                           dim_t depth,
                           dim_t k) {
      if (batch_size > UINT32_MAX || depth > UINT32_MAX || k > 16)
        throw std::invalid_argument("small MPS TopK dimensions are too large");
      const size_t element_size = dtype_size(dtype);
      const SmallTopKArgs args{static_cast<uint32_t>(batch_size),
                               static_cast<uint32_t>(depth),
                               static_cast<uint32_t>(k)};
      // Keep the common k <= 8 path in an 8-slot kernel. Using 16 private
      // values for every thread increases register pressure and materially
      // slows down beam-4 decoding, which requests k == 8.
      const char* kernel = k <= 8 ? "small_topk" : "small_topk_16";
      id<MTLComputePipelineState> state = pipeline(storage_kernel_name(kernel, dtype));
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, input, static_cast<size_t>(batch_size * depth) * element_size, 0);
      set_buffer(encoder, values, static_cast<size_t>(batch_size * k) * element_size, 1);
      set_buffer(encoder, indices, static_cast<size_t>(batch_size * k) * sizeof(int32_t), 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      NSUInteger threads = 256;
      while (threads > state.maxTotalThreadsPerThreadgroup)
        threads >>= 1;
      const NSUInteger scratch_bytes = ((threads * sizeof(float) + 15) / 16) * 16;
      [encoder setThreadgroupMemoryLength:scratch_bytes atIndex:0];
      [encoder setThreadgroupMemoryLength:scratch_bytes atIndex:1];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel_name(kernel, dtype).c_str());
      record_profile_event(ProfileEvent::TopKGpu);
    }

    void topk(DataType dtype,
              const void* input,
              void* values,
              int32_t* indices,
              dim_t batch_size,
              dim_t depth,
              dim_t k) {
      StreamGuard stream_guard;
      if (!supports_topk(dtype, k))
        throw std::invalid_argument("unsupported MPS TopK configuration");
      if (batch_size == 0 || depth == 0 || k == 0)
        return;
      if (k == 1) {
        argmax(dtype, input, values, indices, batch_size, depth);
        return;
      }
      small_topk(dtype, input, values, indices, batch_size, depth, k);
    }

    bool fused_beam_search_topk(DataType dtype,
                                const void* logits,
                                const void* beam_scores,
                                void* values,
                                int32_t* indices,
                                dim_t batch_size,
                                dim_t beam_size,
                                dim_t vocabulary_size,
                                dim_t k) {
      StreamGuard stream_guard;
      if (dtype != DataType::FLOAT16
          || !logits || !beam_scores || !values || !indices
          || batch_size <= 0 || batch_size > UINT32_MAX
          || beam_size <= 1 || beam_size > 8
          || vocabulary_size <= 0 || vocabulary_size > UINT32_MAX
          || k <= 0 || k > 16)
        return false;

      const BeamSearchTopKArgs args{static_cast<uint32_t>(batch_size),
                                    static_cast<uint32_t>(beam_size),
                                    static_cast<uint32_t>(vocabulary_size),
                                    static_cast<uint32_t>(k)};
      const size_t logits_elements = static_cast<size_t>(batch_size)
                                     * static_cast<size_t>(beam_size)
                                     * static_cast<size_t>(vocabulary_size);
      const size_t score_elements = static_cast<size_t>(batch_size)
                                    * static_cast<size_t>(beam_size);
      const size_t output_elements = static_cast<size_t>(batch_size)
                                     * static_cast<size_t>(k);
      const char* kernel = k <= 8
                             ? "fused_beam_search_topk_f16"
                             : (k <= 10
                                  ? "fused_beam_search_topk_10_f16"
                                  : "fused_beam_search_topk_16_f16");
      id<MTLComputePipelineState> state = pipeline(kernel);
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, logits, logits_elements * sizeof(float16_t), 0);
      set_buffer(encoder, beam_scores, score_elements * sizeof(float16_t), 1);
      set_buffer(encoder, values, output_elements * sizeof(float16_t), 2);
      set_buffer(encoder, indices, output_elements * sizeof(int32_t), 3);
      [encoder setBytes:&args length:sizeof(args) atIndex:4];
      NSUInteger threads = 256;
      while (threads > state.maxTotalThreadsPerThreadgroup)
        threads >>= 1;
      const NSUInteger float_scratch = ((threads * sizeof(float) + 15) / 16) * 16;
      const NSUInteger index_scratch = ((threads * sizeof(uint32_t) + 15) / 16) * 16;
      const NSUInteger candidate_count = static_cast<NSUInteger>(beam_size * k);
      [encoder setThreadgroupMemoryLength:float_scratch atIndex:0];
      [encoder setThreadgroupMemoryLength:index_scratch atIndex:1];
      [encoder setThreadgroupMemoryLength:candidate_count * sizeof(float) atIndex:2];
      [encoder setThreadgroupMemoryLength:candidate_count * sizeof(uint32_t) atIndex:3];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel);
      record_profile_event(ProfileEvent::TopKGpu);
      record_profile_detail(kernel);
      return true;
    }

    static std::pair<const void*, size_t> tensor_buffer(const StorageView& tensor) {
      return {tensor.buffer(), static_cast<size_t>(tensor.size()) * dtype_size(tensor.dtype())};
    }

    void causal_depthwise_conv1d(const StorageView& input, const StorageView& weight,
                                 const StorageView* bias, StorageView& history,
                                 StorageView& output, bool apply_silu) {
      StreamGuard stream_guard;
      const dim_t args[] = {input.dim(1), input.dim(2), weight.dim(1), bias != nullptr, apply_silu};
      // Bind valid buffers even when the shader skips bias or width-one history.
      run_1d("causal_depthwise_conv1d", input.dim(0) * input.dim(2),
             {tensor_buffer(input), tensor_buffer(weight), tensor_buffer(bias ? *bias : weight),
              tensor_buffer(history.empty() ? output : history), tensor_buffer(output)},
             args, sizeof(args), 5);
    }

    void gated_delta_gates(StorageView& a, StorageView& b, const StorageView& neg_exp_a_log,
                           const StorageView& dt_bias) {
      StreamGuard stream_guard;
      const dim_t heads = dt_bias.size();
      run_1d("gated_delta_gates", a.size(),
             {tensor_buffer(a), tensor_buffer(b), tensor_buffer(neg_exp_a_log), tensor_buffer(dt_bias)},
             &heads, sizeof(heads), 4);
    }

    void gated_delta_net(const StorageView& query, const StorageView& key,
                         const StorageView& value, const StorageView& log_decay,
                         const StorageView& beta, StorageView& state, StorageView& output) {
      StreamGuard stream_guard;
      const dim_t kd = query.dim(3);
      const dim_t args[] = {query.dim(1), value.dim(2), query.dim(2), kd, value.dim(3)};
      const char* name = kd == 128 ? "gated_delta_net_128" : kd == 64 ? "gated_delta_net_64"
                                                                     : "gated_delta_net_0";
      run_1d(name, value.dim(0) * value.dim(2) * value.dim(3),
             {tensor_buffer(query), tensor_buffer(key), tensor_buffer(value), tensor_buffer(log_decay),
              tensor_buffer(beta), tensor_buffer(state), tensor_buffer(output)},
             args, sizeof(args), 7, 32);
    }

    void fill(DataType dtype, const void* value, void* y, dim_t size) {
      StreamGuard stream_guard;
      if (size == 0)
        return;

      FillArgs args{static_cast<uint64_t>(size), 0.0f, 0};
      switch (dtype) {
      case DataType::FLOAT32:
        args.float_value = *static_cast<const float*>(value);
        break;
      case DataType::FLOAT16:
        args.float_value = static_cast<float>(*static_cast<const float16_t*>(value));
        break;
      case DataType::BFLOAT16:
        args.float_value = static_cast<float>(*static_cast<const bfloat16_t*>(value));
        break;
      case DataType::INT8:
        args.int_value = static_cast<int32_t>(*static_cast<const int8_t*>(value));
        break;
      case DataType::INT16:
        args.int_value = static_cast<int32_t>(*static_cast<const int16_t*>(value));
        break;
      case DataType::INT32:
        args.int_value = *static_cast<const int32_t*>(value);
        break;
      default:
        throw std::invalid_argument("unsupported MPS fill dtype");
      }

      run_1d(storage_kernel_name("fill", dtype),
             size,
             {{y, static_cast<size_t>(size) * dtype_size(dtype)}},
             &args,
             sizeof(args),
             1);
    }

    void indexed_fill(DataType dtype,
                      const void* value,
                      void* y,
                      const int32_t* indices,
                      dim_t size) {
      StreamGuard stream_guard;
      if (size == 0)
        return;
      if (size > UINT32_MAX)
        throw std::invalid_argument("MPS indexed fill is too large");
      IndexedFillArgs args{static_cast<uint32_t>(size), 0.0f, 0};
      switch (dtype) {
      case DataType::FLOAT32:
        args.float_value = *static_cast<const float*>(value);
        break;
      case DataType::FLOAT16:
        args.float_value = static_cast<float>(*static_cast<const float16_t*>(value));
        break;
      case DataType::BFLOAT16:
        args.float_value = static_cast<float>(*static_cast<const bfloat16_t*>(value));
        break;
      case DataType::INT8:
        args.int_value = *static_cast<const int8_t*>(value);
        break;
      case DataType::INT16:
        args.int_value = *static_cast<const int16_t*>(value);
        break;
      case DataType::INT32:
        args.int_value = *static_cast<const int32_t*>(value);
        break;
      default:
        throw std::invalid_argument("unsupported MPS indexed fill dtype");
      }
      run_1d(storage_kernel_name("indexed_fill", dtype),
             size,
             {{y, dtype_size(dtype)},
              {indices, static_cast<size_t>(size) * sizeof(int32_t)}},
             &args,
             sizeof(args),
             2);
    }

    void penalize_previous_tokens(DataType dtype,
                                  void* scores,
                                  const void* previous_scores,
                                  const int32_t* previous_ids,
                                  float penalty,
                                  dim_t batch_size,
                                  dim_t length,
                                  dim_t vocabulary_size) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || length <= 0 || vocabulary_size <= 0)
        return;
      const uint64_t total = static_cast<uint64_t>(batch_size)
                             * static_cast<uint64_t>(length);
      if (!fits_u32(batch_size) || !fits_u32(length) || !fits_u32(vocabulary_size)
          || total > UINT32_MAX)
        throw std::invalid_argument("MPS repetition penalty dimensions are too large");

      const size_t element_size = dtype_size(dtype);
      const size_t scores_bytes = static_cast<size_t>(batch_size)
                                  * static_cast<size_t>(vocabulary_size)
                                  * element_size;
      const size_t previous_scores_bytes = static_cast<size_t>(total) * element_size;
      const size_t previous_ids_bytes = static_cast<size_t>(total) * sizeof(int32_t);
      const RepetitionPenaltyArgs args{static_cast<uint32_t>(total),
                                       static_cast<uint32_t>(length),
                                       static_cast<uint32_t>(vocabulary_size),
                                       penalty};
      run_1d(kernel_name("repetition_penalty", dtype),
             total,
             {{scores, scores_bytes},
              {previous_scores, previous_scores_bytes},
              {previous_ids, previous_ids_bytes}},
             &args,
             sizeof(args),
             3);
    }

    void mask_attention_window(DataType dtype, void* scores, const int32_t* lengths, dim_t rows,
                                dim_t queries, dim_t keys, dim_t offset, dim_t window) {
      StreamGuard stream_guard;
      if (!fits_u32(rows) || queries <= 0 || keys <= 0 || offset < 0 || window <= 0)
        throw std::invalid_argument("Invalid attention window dimensions");
      struct Args { uint64_t rows, queries, keys, offset, window, has_lengths; };
      const Args args{uint64_t(rows), uint64_t(queries), uint64_t(keys),
                       uint64_t(offset), uint64_t(window), lengths ? 1u : 0u};
      run_rows(kernel_name("attention_window", dtype), rows, 128,
             {{scores, size_t(rows) * keys * dtype_size(dtype)},
              {lengths ? static_cast<const void*>(lengths) : scores,
               lengths ? size_t(rows) * sizeof(int32_t) : dtype_size(dtype)}}, &args, sizeof(args), 2);
    }

    void prepare_length_mask(const int32_t* lengths,
                             dim_t batch_size,
                             dim_t num_heads,
                             dim_t num_queries,
                             bool mask_future,
                             bool multi_query,
                             int32_t* mask) {
      StreamGuard stream_guard;
      if (!fits_u32(batch_size) || !fits_u32(num_heads) || !fits_u32(num_queries))
        throw std::invalid_argument("MPS length mask dimensions are too large");
      const uint64_t total = static_cast<uint64_t>(batch_size)
                             * static_cast<uint64_t>(num_heads)
                             * static_cast<uint64_t>(num_queries);
      const LengthMaskArgs args{static_cast<uint32_t>(batch_size),
                                static_cast<uint32_t>(num_heads),
                                static_cast<uint32_t>(num_queries),
                                mask_future ? 1u : 0u,
                                multi_query ? 1u : 0u};
      run_1d("prepare_length_mask",
             total,
             {{lengths, static_cast<size_t>(batch_size) * sizeof(int32_t)},
              {mask, static_cast<size_t>(total) * sizeof(int32_t)}},
             &args,
             sizeof(args),
             2);
    }

    void mask_merged_attention(DataType dtype, void* scores,
                               const int32_t* self_lengths,
                               const int32_t* memory_lengths, dim_t rows,
                               dim_t self_size, dim_t memory_size,
                               dim_t query_size, dim_t offset, dim_t window,
                               dim_t right_window) {
      StreamGuard stream_guard;
      if (rows == 0 || self_size + memory_size == 0)
        return;
      const MergedMaskArgs args{uint64_t(rows),          uint64_t(self_size),
                                uint64_t(memory_size),   uint64_t(query_size),
                                uint64_t(offset),        uint64_t(window),
                                uint64_t(right_window),  self_lengths ? 1u : 0u,
                                memory_lengths ? 1u : 0u};
      const auto total = rows * (self_size + memory_size);
      const size_t bytes = size_t(total) * dtype_size(dtype);
      run_1d(
          kernel_name("merged_mask", dtype), total,
          {{scores, bytes},
           {self_lengths ? static_cast<const void*>(self_lengths) : scores,
            self_lengths ? size_t(rows) * sizeof(int32_t) : bytes},
           {memory_lengths ? static_cast<const void*>(memory_lengths) : scores,
            memory_lengths ? size_t(rows) * sizeof(int32_t) : bytes}},
          &args, sizeof(args), 3);
    }

    void unary(DataType dtype, UnaryOp op, const void* x, void* y, dim_t size) {
      StreamGuard stream_guard;
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      const ElementwiseArgs args{static_cast<uint64_t>(size), op_code(op), 0};
      run_1d(kernel_name("unary", dtype), size, {{x, bytes}, {y, bytes}}, &args, sizeof(args), 2);
    }

    void binary(DataType dtype, BinaryOp op, const void* a, const void* b, void* c, dim_t size) {
      StreamGuard stream_guard;
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      const ElementwiseArgs args{static_cast<uint64_t>(size), op_code(op), 0};
      run_1d(kernel_name("binary", dtype), size, {{a, bytes}, {b, bytes}, {c, bytes}}, &args, sizeof(args), 3);
    }

    void scalar(DataType dtype, BinaryOp op, float a, const void* x, void* y, dim_t size) {
      StreamGuard stream_guard;
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      const ElementwiseArgs args{static_cast<uint64_t>(size), op_code(op), a};
      run_1d(kernel_name("scalar", dtype), size, {{x, bytes}, {y, bytes}}, &args, sizeof(args), 2);
    }

    void quantize(DataType dtype,
                  const void* input,
                  int8_t* output,
                  float* scales,
                  dim_t batch_size,
                  dim_t depth,
                  bool round_before_cast) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || depth <= 0)
        return;
      const size_t input_bytes = static_cast<size_t>(batch_size * depth) * dtype_size(dtype);
      const QuantizeArgs args{static_cast<uint64_t>(batch_size),
                              static_cast<uint64_t>(depth),
                              round_before_cast ? 1u : 0u};
      run_rows(kernel_name("quantize", dtype),
               batch_size,
               reduction_threads(depth),
               {{input, input_bytes},
                {output, static_cast<size_t>(batch_size * depth)},
                {scales, static_cast<size_t>(batch_size) * sizeof(float)}},
               &args,
               sizeof(args),
               3);
    }

    void dequantize(DataType dtype,
                    const int8_t* input,
                    const float* scales,
                    void* output,
                    dim_t batch_size,
                    dim_t depth) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || depth <= 0)
        return;
      const uint64_t total = static_cast<uint64_t>(batch_size * depth);
      const DequantizeArgs args{total, static_cast<uint64_t>(depth)};
      run_1d(kernel_name("dequantize", dtype),
             total,
             {{input, static_cast<size_t>(total)},
              {scales, static_cast<size_t>(batch_size) * sizeof(float)},
              {output, static_cast<size_t>(total) * dtype_size(dtype)}},
             &args,
             sizeof(args),
             3);
    }

    void dequantize_gemm_output(DataType dtype,
                                const int32_t* input,
                                const float* a_scales,
                                dim_t a_scale_size,
                                const float* b_scales,
                                dim_t b_scale_size,
                                bool transpose_a,
                                bool transpose_b,
                                const void* bias,
                                void* output,
                                dim_t batch_size,
                                dim_t depth,
                                int activation) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || depth <= 0)
        return;
      const uint64_t total = static_cast<uint64_t>(batch_size * depth);
      const size_t element_size = dtype_size(dtype);
      const void* bias_or_dummy = bias ? bias : output;
      const DequantizeGemmArgs args{static_cast<uint64_t>(batch_size),
                                    static_cast<uint64_t>(depth),
                                    static_cast<uint64_t>(a_scale_size),
                                    static_cast<uint64_t>(b_scale_size),
                                    transpose_a ? 1u : 0u,
                                    transpose_b ? 1u : 0u,
                                    bias ? 1u : 0u,
                                    activation};
      run_1d(kernel_name("dequantize_gemm", dtype),
             total,
             {{input, static_cast<size_t>(total) * sizeof(int32_t)},
              {a_scales, static_cast<size_t>(a_scale_size) * sizeof(float)},
              {b_scales, static_cast<size_t>(b_scale_size) * sizeof(float)},
              {bias_or_dummy, bias ? static_cast<size_t>(depth) * element_size : element_size},
              {output, static_cast<size_t>(total) * element_size}},
             &args,
             sizeof(args),
             5);
    }

    void gather(DataType dtype,
                const void* data,
                const int32_t* indices,
                void* output,
                dim_t copy_size,
                dim_t batch_stride,
                dim_t num_indices,
                dim_t num_indices_per_batch) {
      StreamGuard stream_guard;
      if (num_indices == 0 || copy_size == 0)
        return;
      if (num_indices_per_batch <= 0 || num_indices % num_indices_per_batch != 0)
        throw std::invalid_argument("MPS gather received invalid per-batch indices");
      const dim_t batch_size = num_indices / num_indices_per_batch;
      const size_t element_size = dtype_size(dtype);
      const uint64_t output_size = static_cast<uint64_t>(num_indices * copy_size);
      if (profile_enabled()) {
        const std::string detail =
          "gather dtype=" + dtype_name(dtype)
          + " copy=" + std::to_string(copy_size)
          + " batch_stride=" + std::to_string(batch_stride)
          + " indices=" + std::to_string(num_indices)
          + " per_batch=" + std::to_string(num_indices_per_batch);
        record_profile_detail(detail.c_str());
      }
      const size_t vector_bytes = 4 * element_size;
      const bool vector_aligned = copy_size % 4 == 0
                                  && batch_stride % 4 == 0
                                  && reinterpret_cast<uintptr_t>(data) % vector_bytes == 0
                                  && reinterpret_cast<uintptr_t>(output) % vector_bytes == 0;
      const dim_t copy_vectors = copy_size / 4;
      const dim_t batch_stride_vectors = batch_stride / 4;
      if (dtype == DataType::FLOAT16
          && vector_aligned
          && fits_u32(copy_vectors)
          && fits_u32(batch_stride_vectors)
          && fits_u32(num_indices)
          && fits_u32(num_indices_per_batch)) {
        const GatherBlockArgs block_args{
          static_cast<uint32_t>(copy_vectors),
          static_cast<uint32_t>(batch_stride_vectors),
          static_cast<uint32_t>(num_indices),
          static_cast<uint32_t>(num_indices_per_batch)};
        const std::string name = storage_kernel_name("gather_block_vec4", dtype);
        id<MTLComputePipelineState> state = pipeline(name);
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];
        set_buffer(encoder,
                   data,
                   static_cast<size_t>(batch_size * batch_stride) * element_size,
                   0);
        set_buffer(encoder,
                   indices,
                   static_cast<size_t>(num_indices) * sizeof(int32_t),
                   1);
        set_buffer(encoder,
                   output,
                   static_cast<size_t>(output_size) * element_size,
                   2);
        [encoder setBytes:&block_args length:sizeof(block_args) atIndex:3];
        const NSUInteger simd_width = std::max<NSUInteger>(1, state.threadExecutionWidth);
        NSUInteger threads = std::min<NSUInteger>(256, state.maxTotalThreadsPerThreadgroup);
        threads = std::min<NSUInteger>(threads,
                                       std::max<NSUInteger>(simd_width,
                                         ((static_cast<NSUInteger>(copy_vectors)
                                           + simd_width - 1) / simd_width) * simd_width));
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(num_indices), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch(name.c_str());
        return;
      }
      const GatherArgs args{static_cast<uint64_t>(copy_size),
                            static_cast<uint64_t>(batch_stride),
                            static_cast<uint64_t>(num_indices),
                            static_cast<uint64_t>(num_indices_per_batch)};
      run_1d(storage_kernel_name("gather", dtype),
             output_size,
             {{data, static_cast<size_t>(batch_size * batch_stride) * element_size},
              {indices, static_cast<size_t>(num_indices) * sizeof(int32_t)},
              {output, static_cast<size_t>(output_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void concat2(DataType dtype,
                 const void* a,
                 dim_t a_block_size,
                 const void* b,
                 dim_t b_block_size,
                 void* output,
                 dim_t outer_size) {
      StreamGuard stream_guard;
      if (outer_size <= 0 || a_block_size <= 0 || b_block_size <= 0)
        return;
      const size_t element_size = dtype_size(dtype);
      const uint64_t output_block = static_cast<uint64_t>(a_block_size + b_block_size);
      const uint64_t output_size = static_cast<uint64_t>(outer_size) * output_block;
      const Concat2Args args{static_cast<uint64_t>(outer_size),
                             static_cast<uint64_t>(a_block_size),
                             static_cast<uint64_t>(b_block_size)};
      run_1d(storage_kernel_name("concat2", dtype),
             output_size,
             {{a, static_cast<size_t>(outer_size * a_block_size) * element_size},
              {b, static_cast<size_t>(outer_size * b_block_size) * element_size},
              {output, static_cast<size_t>(output_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void split2(DataType dtype,
                const void* input,
                void* a,
                dim_t a_block_size,
                void* b,
                dim_t b_block_size,
                dim_t outer_size) {
      StreamGuard stream_guard;
      if (outer_size <= 0 || a_block_size <= 0 || b_block_size <= 0)
        return;
      const size_t element_size = dtype_size(dtype);
      const uint64_t input_block = static_cast<uint64_t>(a_block_size + b_block_size);
      const uint64_t input_size = static_cast<uint64_t>(outer_size) * input_block;
      const Split2Args args{static_cast<uint64_t>(outer_size),
                            static_cast<uint64_t>(a_block_size),
                            static_cast<uint64_t>(b_block_size)};
      run_1d(storage_kernel_name("split2", dtype),
             input_size,
             {{input, static_cast<size_t>(input_size) * element_size},
              {a, static_cast<size_t>(outer_size * a_block_size) * element_size},
              {b, static_cast<size_t>(outer_size * b_block_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void split4(const StorageView& input, StorageView& a, StorageView& b,
                StorageView& c, StorageView& d, dim_t outer_size) {
      StreamGuard stream_guard;
      const dim_t sizes[] = {a.size() / outer_size, b.size() / outer_size,
                             c.size() / outer_size, d.size() / outer_size};
      run_1d(storage_kernel_name("split4", input.dtype()), input.size(),
             {tensor_buffer(input), tensor_buffer(a), tensor_buffer(b), tensor_buffer(c), tensor_buffer(d)},
             sizes, sizeof(sizes), 5);
    }

    void split3(DataType dtype,
                const void* input,
                void* a,
                dim_t a_block_size,
                void* b,
                dim_t b_block_size,
                void* c,
                dim_t c_block_size,
                dim_t outer_size) {
      StreamGuard stream_guard;
      if (outer_size <= 0 || a_block_size <= 0 || b_block_size <= 0 || c_block_size <= 0)
        return;
      const size_t element_size = dtype_size(dtype);
      const uint64_t input_block =
        static_cast<uint64_t>(a_block_size + b_block_size + c_block_size);
      const uint64_t input_size = static_cast<uint64_t>(outer_size) * input_block;
      const Split3Args args{static_cast<uint64_t>(outer_size),
                            static_cast<uint64_t>(a_block_size),
                            static_cast<uint64_t>(b_block_size),
                            static_cast<uint64_t>(c_block_size)};
      run_1d(storage_kernel_name("split3", dtype),
             input_size,
             {{input, static_cast<size_t>(input_size) * element_size},
              {a, static_cast<size_t>(outer_size * a_block_size) * element_size},
              {b, static_cast<size_t>(outer_size * b_block_size) * element_size},
              {c, static_cast<size_t>(outer_size * c_block_size) * element_size}},
             &args,
             sizeof(args),
             4);
    }

    void tile(DataType dtype,
              const void* input,
              void* output,
              dim_t outer_size,
              dim_t inner_size,
              dim_t num_tiles) {
      StreamGuard stream_guard;
      const uint64_t output_size =
        static_cast<uint64_t>(outer_size * inner_size * num_tiles);
      if (output_size == 0)
        return;
      if (profile_enabled()) {
        const std::string detail =
          "tile dtype=" + dtype_name(dtype)
          + " outer=" + std::to_string(outer_size)
          + " inner=" + std::to_string(inner_size)
          + " repeats=" + std::to_string(num_tiles);
        record_profile_detail(detail.c_str());
      }
      const size_t element_size = dtype_size(dtype);
      const TileArgs args{static_cast<uint64_t>(outer_size),
                          static_cast<uint64_t>(inner_size),
                          static_cast<uint64_t>(num_tiles)};
      run_1d(storage_kernel_name("tile", dtype),
             output_size,
             {{input, static_cast<size_t>(outer_size * inner_size) * element_size},
              {output, static_cast<size_t>(output_size) * element_size}},
             &args,
             sizeof(args),
             2);
    }

    void bias_add(DataType dtype,
                  const void* bias,
                  const void* value,
                  const void* residual,
                  void* output,
                  dim_t bias_size,
                  dim_t value_size,
                  dim_t block,
                  int activation) {
      StreamGuard stream_guard;
      if (value_size == 0)
        return;
      const size_t element_size = dtype_size(dtype);
      const void* residual_or_dummy = residual ? residual : value;
      const BiasAddArgs args{static_cast<uint64_t>(bias_size),
                             static_cast<uint64_t>(value_size),
                             static_cast<uint64_t>(block),
                             block > 0 ? 1u : 0u,
                             residual ? 1u : 0u,
                             activation};
      run_1d(kernel_name("bias_add", dtype),
             value_size,
             {{bias, static_cast<size_t>(bias_size) * element_size},
              {value, static_cast<size_t>(value_size) * element_size},
              {residual_or_dummy, residual ? static_cast<size_t>(value_size) * element_size
                                           : element_size},
              {output, static_cast<size_t>(value_size) * element_size}},
             &args,
             sizeof(args),
             4);
    }

    void batch_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t a_size,
                         dim_t b_size,
                         bool reverse_subtract) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const BroadcastArgs args{static_cast<uint64_t>(a_size),
                               static_cast<uint64_t>(b_size),
                               0,
                               op_code(op),
                               0};
      run_1d(kernel_name(reverse_subtract ? "broadcast_reverse_sub" : "broadcast", dtype),
             b_size,
             {{a, static_cast<size_t>(a_size) * element_size},
              {b, static_cast<size_t>(b_size) * element_size},
              {c, static_cast<size_t>(b_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void depth_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t a_size,
                         dim_t b_size,
                         bool reverse_subtract) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const BroadcastArgs args{static_cast<uint64_t>(a_size),
                               static_cast<uint64_t>(b_size),
                               0,
                               op_code(op),
                               1};
      run_1d(kernel_name(reverse_subtract ? "broadcast_reverse_sub" : "broadcast", dtype),
             b_size,
             {{a, static_cast<size_t>(a_size) * element_size},
              {b, static_cast<size_t>(b_size) * element_size},
              {c, static_cast<size_t>(b_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void block_broadcast(DataType dtype,
                         BinaryOp op,
                         const void* a,
                         const void* b,
                         void* c,
                         dim_t block,
                         dim_t a_size,
                         dim_t b_size) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const BroadcastArgs args{static_cast<uint64_t>(a_size),
                               static_cast<uint64_t>(b_size),
                               static_cast<uint64_t>(block),
                               op_code(op),
                               2};
      run_1d(kernel_name("broadcast", dtype),
             b_size,
             {{a, static_cast<size_t>(a_size) * element_size},
              {b, static_cast<size_t>(b_size) * element_size},
              {c, static_cast<size_t>(b_size) * element_size}},
             &args,
             sizeof(args),
             3);
    }

    void transpose_2d(DataType dtype, const void* a, dim_t rows, dim_t cols, void* b) {
      StreamGuard stream_guard;
      const uint64_t size = static_cast<uint64_t>(rows * cols);
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      const Transpose2DArgs args{static_cast<uint64_t>(rows), static_cast<uint64_t>(cols)};
      run_1d(kernel_name("transpose_2d", dtype), size, {{a, bytes}, {b, bytes}}, &args, sizeof(args), 2);
    }

    void transpose_3d(DataType dtype, const void* a, const dim_t* dims, const dim_t* perm, void* b) {
      StreamGuard stream_guard;
      const uint64_t size = static_cast<uint64_t>(dims[0] * dims[1] * dims[2]);
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      const TransposeNDArgs args{static_cast<uint64_t>(dims[0]),
                                 static_cast<uint64_t>(dims[1]),
                                 static_cast<uint64_t>(dims[2]),
                                 1,
                                 static_cast<uint64_t>(perm[0]),
                                 static_cast<uint64_t>(perm[1]),
                                 static_cast<uint64_t>(perm[2]),
                                 3};
      run_1d(kernel_name("transpose_3d", dtype), size, {{a, bytes}, {b, bytes}}, &args, sizeof(args), 2);
    }

    void transpose_4d(DataType dtype, const void* a, const dim_t* dims, const dim_t* perm, void* b) {
      StreamGuard stream_guard;
      const uint64_t size = static_cast<uint64_t>(dims[0] * dims[1] * dims[2] * dims[3]);
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      if (profile_enabled()) {
        const std::string detail =
          "transpose4 dtype=" + dtype_name(dtype)
          + " dims=" + std::to_string(dims[0]) + "x" + std::to_string(dims[1])
          + "x" + std::to_string(dims[2]) + "x" + std::to_string(dims[3])
          + " perm=" + std::to_string(perm[0]) + std::to_string(perm[1])
          + std::to_string(perm[2]) + std::to_string(perm[3]);
        record_profile_detail(detail.c_str());
      }
      const size_t vector_bytes = 4 * dtype_size(dtype);
      const uint64_t block_count = static_cast<uint64_t>(dims[0])
                                   * static_cast<uint64_t>(dims[1])
                                   * static_cast<uint64_t>(dims[2]);
      const bool swap_middle_dimensions = perm[0] == 0 && perm[1] == 2
                                          && perm[2] == 1 && perm[3] == 3;
      if ((dtype == DataType::FLOAT16 || dtype == DataType::FLOAT32)
          && swap_middle_dimensions
          && dims[0] > 0 && dims[1] > 0 && dims[2] > 0 && dims[3] > 0
          && dims[3] % 4 == 0
          && block_count <= UINT32_MAX
          && size / 4 <= UINT32_MAX
          && fits_u32(dims[1]) && fits_u32(dims[2]) && fits_u32(dims[3] / 4)
          && reinterpret_cast<uintptr_t>(a) % vector_bytes == 0
          && reinterpret_cast<uintptr_t>(b) % vector_bytes == 0) {
        const Transpose0213Args fast_args{static_cast<uint32_t>(dims[1]),
                                          static_cast<uint32_t>(dims[2]),
                                          static_cast<uint32_t>(dims[3] / 4)};
        const std::string name = storage_kernel_name("transpose_0213_vec4", dtype);
        id<MTLComputePipelineState> state = pipeline(name);
        id<MTLComputeCommandEncoder> encoder =
          (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];
        set_buffer(encoder, a, bytes, 0);
        set_buffer(encoder, b, bytes, 1);
        [encoder setBytes:&fast_args length:sizeof(fast_args) atIndex:2];
        const NSUInteger simd_width = std::max<NSUInteger>(1, state.threadExecutionWidth);
        NSUInteger threads = std::min<NSUInteger>(state.maxTotalThreadsPerThreadgroup,
                                                   simd_width);
        [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(block_count), 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch(name.c_str());
        return;
      }
      const TransposeNDArgs args{static_cast<uint64_t>(dims[0]),
                                 static_cast<uint64_t>(dims[1]),
                                 static_cast<uint64_t>(dims[2]),
                                 static_cast<uint64_t>(dims[3]),
                                 static_cast<uint64_t>(perm[0]),
                                 static_cast<uint64_t>(perm[1]),
                                 static_cast<uint64_t>(perm[2]),
                                 static_cast<uint64_t>(perm[3])};
      run_1d(kernel_name("transpose_4d", dtype), size, {{a, bytes}, {b, bytes}}, &args, sizeof(args), 2);
    }

    void timestamp_rules(DataType dtype, void* logits, const int32_t* rules,
                          dim_t batch_size, dim_t vocabulary_size,
                          dim_t timestamp_begin, dim_t timestamp_end, float mask_value) {
      StreamGuard stream_guard;
      const TimestampRulesArgs args{static_cast<uint64_t>(vocabulary_size),
                                    static_cast<uint64_t>(timestamp_begin),
                                    static_cast<uint64_t>(timestamp_end), mask_value};
      run_rows(kernel_name("timestamp_rules", dtype), batch_size, 256,
               {{logits, static_cast<size_t>(batch_size * vocabulary_size) * dtype_size(dtype)},
                {rules, static_cast<size_t>(batch_size * 7) * sizeof(int32_t)}},
               &args, sizeof(args), 2);
    }

    void softmax(DataType dtype,
                 const void* input,
                 const int32_t* lengths,
                 void* output,
                 dim_t batch_size,
                 dim_t depth,
                 bool log) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const size_t bytes = static_cast<size_t>(batch_size * depth) * element_size;
      const SoftmaxArgs args{static_cast<uint64_t>(batch_size),
                             static_cast<uint64_t>(depth),
                             lengths ? 1u : 0u,
                             log ? 1u : 0u};
      const void* lengths_or_dummy = lengths ? static_cast<const void*>(lengths) : input;
      const size_t lengths_bytes = lengths ? static_cast<size_t>(batch_size) * sizeof(int32_t) : element_size;
      run_rows(kernel_name("softmax", dtype),
               batch_size,
               reduction_threads(depth),
               {{input, bytes}, {lengths_or_dummy, lengths_bytes}, {output, bytes}},
               &args,
               sizeof(args),
               3);
    }

    bool fused_attention(DataType dtype,
                         const void* queries,
                         const void* keys,
                         const void* values,
                         const int32_t* lengths,
                         void* output,
                         dim_t batch_size,
                         dim_t query_length,
                         dim_t key_length,
                         dim_t depth,
                         float scale,
                         dim_t interleaved_num_heads) {
      StreamGuard stream_guard;
      if (dtype != DataType::FLOAT16
          || batch_size <= 0
          || query_length <= 0
          || query_length > 8
          || key_length <= 0
          || key_length > 4096
          || depth <= 0
          || depth > 256
          || depth % 4 != 0
          || batch_size > UINT32_MAX
          || query_length > UINT32_MAX
          || key_length > UINT32_MAX
          || depth / 4 > UINT32_MAX)
        return false;
      if (interleaved_num_heads < 0
          || interleaved_num_heads > UINT32_MAX
          || (interleaved_num_heads != 0
              && batch_size % interleaved_num_heads != 0))
        return false;

      // The half4 kernel requires 8-byte alignment at every matrix row.
      if ((reinterpret_cast<uintptr_t>(queries) & 7u) != 0
          || (reinterpret_cast<uintptr_t>(keys) & 7u) != 0
          || (reinterpret_cast<uintptr_t>(values) & 7u) != 0
          || (reinterpret_cast<uintptr_t>(output) & 7u) != 0)
        return false;

      const FusedAttentionArgs args{
        static_cast<uint32_t>(batch_size),
        static_cast<uint32_t>(query_length),
        static_cast<uint32_t>(key_length),
        static_cast<uint32_t>(depth / 4),
        lengths ? 1u : 0u,
        static_cast<uint32_t>(interleaved_num_heads),
        scale,
      };
      const size_t element_size = sizeof(float16_t);
      const size_t queries_bytes = static_cast<size_t>(batch_size * query_length * depth) * element_size;
      const size_t keys_bytes = static_cast<size_t>(batch_size * key_length * depth) * element_size;
      const size_t output_bytes = queries_bytes;
      const void* lengths_or_dummy = lengths ? static_cast<const void*>(lengths) : queries;
      const size_t lengths_bytes = lengths
                                     ? static_cast<size_t>(batch_size * query_length) * sizeof(int32_t)
                                     : element_size;

      id<MTLComputePipelineState> state = pipeline("fused_attention_f16");
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, queries, queries_bytes, 0);
      set_buffer(encoder, keys, keys_bytes, 1);
      set_buffer(encoder, values, keys_bytes, 2);
      set_buffer(encoder, lengths_or_dummy, lengths_bytes, 3);
      set_buffer(encoder, output, output_bytes, 4);
      [encoder setBytes:&args length:sizeof(args) atIndex:5];

      NSUInteger threads = 32;
      const NSUInteger parallel_work = std::max<NSUInteger>(
        static_cast<NSUInteger>(key_length),
        static_cast<NSUInteger>(depth / 4));
      while (threads < parallel_work && threads < 256)
        threads <<= 1;
      while (threads > state.maxTotalThreadsPerThreadgroup)
        threads >>= 1;
      [encoder setThreadgroupMemoryLength:static_cast<NSUInteger>(key_length) * sizeof(float)
                                  atIndex:0];
      [encoder setThreadgroupMemoryLength:threads * sizeof(float) atIndex:1];
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size * query_length), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch("fused_attention_f16");
      record_profile_detail("fused_attention_f16");
      return true;
    }

#include "mps/flash_attention_kernels.inc"
#include "mps/precise_dense_kernels.inc"
#include "mps/kv_cache_kernels.inc"
#include "mps/mixed_gemm_kernels.inc"

    void mean(DataType dtype,
              const void* input,
              void* output,
              dim_t outer_size,
              dim_t axis_size,
              dim_t inner_size,
              bool get_sum) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const uint64_t output_size = static_cast<uint64_t>(outer_size * inner_size);
      const MeanArgs args{static_cast<uint64_t>(outer_size),
                          static_cast<uint64_t>(axis_size),
                          static_cast<uint64_t>(inner_size),
                          get_sum ? 1u : 0u};
      if (inner_size == 1) {
        run_rows(kernel_name("mean_rows", dtype),
                 outer_size,
                 reduction_threads(axis_size),
                 {{input, static_cast<size_t>(outer_size * axis_size) * element_size},
                  {output, static_cast<size_t>(outer_size) * element_size}},
                 &args,
                 sizeof(args),
                 2);
        return;
      }
      run_1d(kernel_name("mean", dtype),
             output_size,
             {{input, static_cast<size_t>(outer_size * axis_size * inner_size) * element_size},
              {output, static_cast<size_t>(output_size) * element_size}},
             &args,
             sizeof(args),
             2);
    }

    void layer_norm(DataType dtype,
                    const void* input,
                    const void* gamma,
                    const void* beta,
                    void* output,
                    dim_t outer_size,
                    dim_t axis_size,
                    dim_t inner_size,
                    float epsilon) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const size_t tensor_bytes = static_cast<size_t>(outer_size * axis_size * inner_size) * element_size;
      const size_t param_bytes = static_cast<size_t>(axis_size) * element_size;
      const void* gamma_or_dummy = gamma ? gamma : input;
      const void* beta_or_dummy = beta ? beta : input;
      const NormArgs args{static_cast<uint64_t>(outer_size),
                          static_cast<uint64_t>(axis_size),
                          static_cast<uint64_t>(inner_size),
                          epsilon,
                          gamma ? 1u : 0u,
                          beta ? 1u : 0u,
                          0u};
      run_rows(kernel_name("layer_norm", dtype),
               outer_size * inner_size,
               reduction_threads(axis_size),
               {{input, tensor_bytes},
                {gamma_or_dummy, gamma ? param_bytes : element_size},
                {beta_or_dummy, beta ? param_bytes : element_size},
                {output, tensor_bytes}},
               &args,
               sizeof(args),
               4);
    }

    bool fused_bias_residual_layer_norm(DataType dtype,
                                        const void* input,
                                        const void* bias,
                                        const void* residual,
                                        const void* gamma,
                                        const void* beta,
                                        void* output,
                                        dim_t rows,
                                        dim_t depth,
                                        float epsilon) {
      StreamGuard stream_guard;
      if (dtype != DataType::FLOAT16
          || !input || !bias || !residual || !gamma || !beta || !output
          || rows <= 0 || depth <= 0)
        return false;

      const size_t element_size = sizeof(float16_t);
      const size_t tensor_bytes = static_cast<size_t>(rows * depth) * element_size;
      const size_t parameter_bytes = static_cast<size_t>(depth) * element_size;
      const NormArgs args{static_cast<uint64_t>(rows),
                          static_cast<uint64_t>(depth),
                          1,
                          epsilon,
                          1u,
                          1u,
                          1u};
      run_rows("fused_bias_residual_layer_norm_f16",
               rows,
               reduction_threads(depth),
               {{input, tensor_bytes},
                {bias, parameter_bytes},
                {residual, tensor_bytes},
                {gamma, parameter_bytes},
                {beta, parameter_bytes},
                {output, tensor_bytes}},
               &args,
               sizeof(args),
               6);
      record_profile_detail("fused_bias_residual_layer_norm_f16");
      return true;
    }

    void rms_norm(DataType dtype,
                  const void* input,
                  const void* gamma,
                  void* output,
                  dim_t batch_size,
                  dim_t depth,
                  float epsilon,
                  bool use_residual,
                  bool round_before_scale) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const size_t tensor_bytes = static_cast<size_t>(batch_size * depth) * element_size;
      const size_t gamma_bytes = static_cast<size_t>(depth) * element_size;
      const NormArgs args{static_cast<uint64_t>(batch_size),
                          static_cast<uint64_t>(depth),
                          1,
                          epsilon,
                          1u,
                          0u,
                          use_residual ? 1u : 0u,
                          round_before_scale ? 1u : 0u};
      run_rows(kernel_name("rms_norm", dtype),
               batch_size,
               reduction_threads(depth),
               {{input, tensor_bytes}, {gamma, gamma_bytes}, {output, tensor_bytes}},
               &args,
               sizeof(args),
               3);
    }

    void rotary(DataType dtype,
                const void* input,
                const void* sin,
                const void* cos,
                void* output,
                dim_t batch_size,
                dim_t max_time,
                dim_t ndims,
                dim_t depth,
                bool interleave,
                bool round_products,
                dim_t interleaved_heads) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const uint64_t size = static_cast<uint64_t>(batch_size * max_time * depth);
      const RotaryArgs args{size,
                            static_cast<uint64_t>(max_time),
                            static_cast<uint64_t>(ndims),
                            static_cast<uint64_t>(depth),
                            interleave ? 1u : 0u,
                            round_products ? 1u : 0u,
                            static_cast<uint32_t>(interleaved_heads)};
      const bool narrow = size <= UINT32_MAX && fits_u32(depth) && fits_u32(max_time)
                          && fits_u32(interleaved_heads);
      run_1d(kernel_name("rotary", dtype) + (narrow ? "_u32" : ""),
             size,
             {{input, static_cast<size_t>(size) * element_size},
              {sin, static_cast<size_t>(max_time * ndims) * element_size},
              {cos, static_cast<size_t>(max_time * ndims) * element_size},
              {output, static_cast<size_t>(size) * element_size}},
             &args,
             sizeof(args),
             4);
    }

    void im2col_conv1d(DataType dtype,
                       const void* input,
                       void* output,
                       dim_t batch_size,
                       dim_t groups,
                       dim_t input_length,
                       dim_t kernel_size,
                       dim_t stride,
                       dim_t padding,
                       dim_t dilation,
                       dim_t output_length,
                       dim_t k,
                       dim_t in_batch_stride,
                       dim_t in_group_stride) {
      StreamGuard stream_guard;
      const size_t element_size = dtype_size(dtype);
      const uint64_t total = static_cast<uint64_t>(batch_size * groups * output_length * k);
      const Im2Col1DArgs args{total,
                              static_cast<uint64_t>(batch_size),
                              static_cast<uint64_t>(groups),
                              static_cast<uint64_t>(input_length),
                              static_cast<uint64_t>(kernel_size),
                              static_cast<uint64_t>(stride),
                              static_cast<uint64_t>(padding),
                              static_cast<uint64_t>(dilation),
                              static_cast<uint64_t>(output_length),
                              static_cast<uint64_t>(k),
                              static_cast<uint64_t>(in_batch_stride),
                              static_cast<uint64_t>(in_group_stride)};
      // Integer division on 64-bit indices is expensive on Apple GPUs. Keep
      // the wide-address fallback, but use 32-bit division when every index
      // decomposition fits (including strides of empty batches).
      const bool narrow = total <= UINT32_MAX && fits_u32(k) && fits_u32(output_length)
        && fits_u32(groups) && fits_u32(kernel_size)
        && uint64_t(k) * uint64_t(output_length) <= UINT32_MAX
        && uint64_t(k) * uint64_t(output_length) * uint64_t(groups) <= UINT32_MAX;
      run_1d(kernel_name("im2col_conv1d", dtype) + (narrow ? "_u32" : ""),
             total,
             {{input, static_cast<size_t>(batch_size * in_batch_stride) * element_size},
              {output, static_cast<size_t>(total) * element_size}},
             &args,
             sizeof(args),
             2);
    }

    void median_filter(DataType dtype,
                       const void* input,
                       void* output,
                       dim_t rows,
                       dim_t depth,
                       dim_t width) {
      StreamGuard stream_guard;
      if (rows <= 0 || depth <= 0)
        return;
      if (width <= 0 || (width & 1) == 0 || width > 129)
        throw std::invalid_argument("MPS MedianFilter requires an odd width no greater than 129");
      const uint64_t total = static_cast<uint64_t>(rows * depth);
      const size_t bytes = static_cast<size_t>(total) * dtype_size(dtype);
      const MedianFilterArgs args{total,
                                  static_cast<uint64_t>(depth),
                                  static_cast<uint64_t>(width)};
      run_1d(kernel_name("median_filter", dtype),
             total,
             {{input, bytes}, {output, bytes}},
             &args,
             sizeof(args),
             2);
    }

    void pad1d(const float* input,
               float* output,
               dim_t rows,
               dim_t length,
               dim_t left,
               dim_t right) {
      StreamGuard stream_guard;
      const dim_t out_len = length + left + right;
      const uint64_t total = static_cast<uint64_t>(rows * out_len);
      const Pad1DArgs args{total,
                           static_cast<uint64_t>(length),
                           static_cast<uint64_t>(left),
                           static_cast<uint64_t>(out_len)};
      run_1d("pad1d_f32",
             total,
             {{input, static_cast<size_t>(rows * length) * sizeof(float)},
              {output, static_cast<size_t>(total) * sizeof(float)}},
             &args,
             sizeof(args),
             2);
    }

    static uint32_t next_power_of_two(uint32_t value) {
      if (value <= 1)
        return 1;
      --value;
      value |= value >> 1;
      value |= value >> 2;
      value |= value >> 4;
      value |= value >> 8;
      value |= value >> 16;
      return value + 1;
    }

    dim_t max_top_p_classes() {
      return 1024;
    }

    void top_p_mask(DataType dtype,
                    const void* input,
                    const void* probabilities,
                    void* output,
                    dim_t batch_size,
                    dim_t depth,
                    float probability,
                    float mask_value) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || depth <= 0)
        return;
      if (depth > max_top_p_classes())
        throw std::invalid_argument("MPS TopPMask supports at most "
                                    + std::to_string(max_top_p_classes())
                                    + " classes");
      const uint32_t padded_depth = next_power_of_two(static_cast<uint32_t>(depth));
      const TopPMaskArgs args{static_cast<uint32_t>(batch_size),
                              static_cast<uint32_t>(depth),
                              padded_depth,
                              probability,
                              mask_value};
      const size_t bytes = static_cast<size_t>(batch_size * depth) * dtype_size(dtype);
      id<MTLComputePipelineState> state = pipeline(kernel_name("top_p_mask", dtype));
      id<MTLComputeCommandEncoder> encoder =
        (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, input, bytes, 0);
      set_buffer(encoder, probabilities, bytes, 1);
      set_buffer(encoder, output, bytes, 2);
      [encoder setBytes:&args length:sizeof(args) atIndex:3];
      [encoder setThreadgroupMemoryLength:static_cast<NSUInteger>(padded_depth) * sizeof(float)
                                  atIndex:0];
      [encoder setThreadgroupMemoryLength:static_cast<NSUInteger>(padded_depth) * sizeof(uint32_t)
                                  atIndex:1];
      NSUInteger threads = std::min<NSUInteger>(256, padded_depth);
      threads = std::min<NSUInteger>(threads, state.maxTotalThreadsPerThreadgroup);
      [encoder dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(batch_size), 1, 1)
               threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(kernel_name("top_p_mask", dtype).c_str());
    }

    static std::pair<uint64_t, uint64_t> next_random_seed_and_counter(uint64_t count) {
      static std::mutex random_mutex;
      static uint64_t counter = 0;
      static uint64_t local_generation = 0;

      std::lock_guard<std::mutex> lock(random_mutex);
      const uint64_t current_generation = get_random_seed_generation();
      if (local_generation != current_generation) {
        counter = 0;
        local_generation = current_generation;
      }
      const uint64_t seed = static_cast<uint64_t>(get_random_seed());
      const uint64_t start = counter;
      counter += count;
      return {seed, start};
    }

    void multinomial(DataType dtype,
                     const void* probabilities,
                     int32_t* output,
                     dim_t batch_size,
                     dim_t depth,
                     dim_t sample_size) {
      StreamGuard stream_guard;
      if (batch_size <= 0 || depth <= 0 || sample_size <= 0)
        return;
      const uint64_t total = static_cast<uint64_t>(batch_size * sample_size);
      const auto [seed, counter] = next_random_seed_and_counter(total);
      const RandomArgs args{total,
                            static_cast<uint64_t>(depth),
                            static_cast<uint64_t>(sample_size),
                            seed,
                            counter};
      run_1d(kernel_name("multinomial", dtype),
             total,
             {{probabilities,
               static_cast<size_t>(batch_size * depth) * dtype_size(dtype)},
              {output, static_cast<size_t>(total) * sizeof(int32_t)}},
             &args,
             sizeof(args),
             2);
    }

    void gumbel_noise(DataType dtype,
                      const void* input,
                      void* output,
                      dim_t size) {
      StreamGuard stream_guard;
      if (size <= 0)
        return;
      const uint64_t total = static_cast<uint64_t>(size);
      const auto [seed, counter] = next_random_seed_and_counter(total);
      const RandomArgs args{total,
                            0,
                            0,
                            seed,
                            counter};
      const size_t bytes = static_cast<size_t>(size) * dtype_size(dtype);
      run_1d(kernel_name("gumbel_noise", dtype),
             total,
             {{input, bytes}, {output, bytes}},
             &args,
             sizeof(args),
             2);
    }

    void alibi_add(DataType dtype,
                   const void* input,
                   const void* alibi,
                   void* output,
                   dim_t batch_size,
                   dim_t num_heads,
                   dim_t query_length,
                   dim_t key_length,
                   dim_t cached_key_length,
                   dim_t alibi_offset) {
      StreamGuard stream_guard;
      const uint64_t total = static_cast<uint64_t>(batch_size)
                             * static_cast<uint64_t>(num_heads)
                             * static_cast<uint64_t>(query_length)
                             * static_cast<uint64_t>(key_length);
      if (total == 0)
        return;
      const size_t element_size = dtype_size(dtype);
      const AlibiArgs args{total,
                           static_cast<uint64_t>(num_heads),
                           static_cast<uint64_t>(query_length),
                           static_cast<uint64_t>(key_length),
                           static_cast<uint64_t>(cached_key_length),
                           static_cast<uint64_t>(alibi_offset)};
      run_1d(kernel_name("alibi_add", dtype),
             total,
             {{input, static_cast<size_t>(total) * element_size},
              {alibi, static_cast<size_t>(num_heads * cached_key_length) * element_size},
              {output, static_cast<size_t>(total) * element_size}},
             &args,
             sizeof(args),
             3);
    }

#include "omnivoice_kernels.inc"
#include "tiled_attention_kernels.inc"
  }
}

#endif
#endif
