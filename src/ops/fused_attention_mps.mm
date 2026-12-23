#include "ctranslate2/ops/fused_attention.h"

#include "mps/kernels.h"
#include "mps/ops_utils.h"
#include "mps/utils.h"

#include <cmath>
#include <cstdint>

namespace ctranslate2 {
  namespace ops {

    static bool fused_attention_enabled() {
      static const bool enabled = mps::env_flag("CT2_MPS_USE_FUSED_ATTENTION");
      return enabled;
    }

    static bool native_decode_enabled() {
      static const bool enabled = !mps::env_flag("CT2_MPS_DISABLE_FLASH_DECODE");
      return enabled;
    }

    template<>
    bool FusedAttention::supports_interleaved_queries<Device::MPS>(DataType dtype) const {
      return (native_decode_enabled() && mps::env_flag("CT2_MPS_USE_FLASH_CROSS_ATTENTION")
              && (dtype == DataType::FLOAT16 || dtype == DataType::BFLOAT16))
        || (fused_attention_enabled() && dtype == DataType::FLOAT16);
    }

    template<>
    bool FusedAttention::compute<Device::MPS>(const StorageView& queries,
                                               const StorageView& keys,
                                               const StorageView& values,
                                               const StorageView* values_lengths,
                                               float queries_scale,
                                               bool interleaved_queries,
                                               StorageView& output) const {
      if (!_allow_tiled && !native_decode_enabled() && !fused_attention_enabled())
        return false;

      if (keys.dtype() != queries.dtype() || values.dtype() != queries.dtype()
          || keys.device() != queries.device() || values.device() != queries.device()
          || output.device() != queries.device() || output.dtype() != queries.dtype()
          || &output == &keys || &output == &values
          || (values_lengths && (values_lengths->device() != queries.device()
                                 || values_lengths->dtype() != DataType::INT32)))
        return false;

      const bool standard_layout = !interleaved_queries
                                   && queries.rank() == 4
                                   && keys.rank() == 4
                                   && values.rank() == 4
                                   && queries.dim(0) == keys.dim(0)
                                   && queries.dim(0) == values.dim(0)
                                   && queries.dim(1) == keys.dim(1)
                                   && queries.dim(1) == values.dim(1)
                                   && keys.dim(2) == values.dim(2)
                                   && queries.dim(3) == keys.dim(3)
                                   && queries.dim(3) == values.dim(3);
      const bool interleaved_layout = interleaved_queries
                                      && queries.rank() == 4
                                      && keys.rank() == 4
                                      && values.rank() == 4
                                      && queries.dim(0) == keys.dim(0)
                                      && queries.dim(0) == values.dim(0)
                                      && queries.dim(2) == keys.dim(1)
                                      && queries.dim(2) == values.dim(1)
                                      && keys.dim(2) == values.dim(2)
                                      && queries.dim(3) == keys.dim(3)
                                      && queries.dim(3) == values.dim(3);
      if (!standard_layout && !interleaved_layout)
        return false;

      const dim_t num_heads = interleaved_layout ? queries.dim(2) : queries.dim(1);
      const dim_t query_length = interleaved_layout ? queries.dim(1) : queries.dim(2);
      const dim_t matrix_batch = queries.dim(0) * num_heads;
      if (values_lengths && values_lengths->size() != matrix_batch * query_length)
        return false;
      if (_allow_tiled) {
        // Measured FP16 single-tile wins through fewer dispatches. Larger shapes,
        // including Whisper's 1500-token encoder, are faster with generic GEMM
        // attention on M1. Keep them generic even when the caller opts in.
        if (!standard_layout || queries.dtype() != DataType::FLOAT16
            || queries.dim(0) <= 0 || num_heads <= 0 || matrix_batch < 4 || matrix_batch > 12
            || query_length < 16 || query_length > 32
            || keys.dim(2) < 16 || keys.dim(2) > 32
            || (queries.dim(3) != 32 && queries.dim(3) != 64)
            || !std::isfinite(queries_scale)
            || !queries.buffer() || !keys.buffer() || !values.buffer()
            || (!output.buffer() && !output.empty()))
          return false;
        const auto aligned = [](const StorageView& x) {
          return reinterpret_cast<uintptr_t>(x.buffer()) % x.item_size() == 0;
        };
        if (!aligned(queries) || !aligned(keys) || !aligned(values) || !aligned(output)
            || (values_lengths && (!values_lengths->buffer() || !aligned(*values_lengths)
                || values_lengths->shape() != Shape{queries.dim(0), num_heads, query_length})))
          return false;

        // Validate views before resize_as: reallocating output could otherwise
        // invalidate a non-owning input view into its current allocation.
        const auto overlaps = [&](const StorageView& input) {
          if (!output.buffer())
            return false;
          const auto a = reinterpret_cast<uintptr_t>(input.buffer());
          const auto b = reinterpret_cast<uintptr_t>(output.buffer());
          const uint64_t input_bytes = uint64_t(input.size()) * input.item_size();
          const uint64_t output_bytes = uint64_t(queries.size()) * queries.item_size();
          return a <= b ? b - a < input_bytes : a - b < output_bytes;
        };
        if (overlaps(keys) || overlaps(values) || (values_lengths && overlaps(*values_lengths))
            || (overlaps(queries)
                && (output.buffer() != queries.buffer() || output.size() != queries.size())))
          return false;
      }
      output.resize_as(queries);
      if (_allow_tiled)
        return mps::tiled_attention(queries.dtype(), queries.buffer(), keys.buffer(), values.buffer(),
                                    values_lengths ? values_lengths->data<int32_t>() : nullptr,
                                    output.buffer(), matrix_batch, query_length, keys.dim(2),
                                    queries.dim(3), queries_scale);
      // Standard BHTD self-attention and shared encoder KV with BQHD beam
      // queries (Whisper/Marian). Keep the existing encoder/prefill path and
      // attention-weight requests; no KV transposes or copies are needed here.
      if (native_decode_enabled()
          && (queries.dtype() == DataType::FLOAT16 || queries.dtype() == DataType::BFLOAT16)
          && (query_length == 1 || (interleaved_layout && query_length <= 16))
          && queries.dim(3) <= 256 && keys.dim(2) > 0) {
        const dim_t splits = (keys.dim(2) + 255) / 256;
        StorageView partials(DataType::FLOAT32, Device::MPS);
        if (splits > 1)
          partials.resize({matrix_batch, query_length, splits, queries.dim(3) + 2});
        if (mps::flash_decode(queries.dtype(), queries.buffer(), keys.buffer(), values.buffer(),
                              values_lengths ? values_lengths->data<int32_t>() : nullptr,
                              output.buffer(), splits > 1 ? partials.data<float>() : nullptr,
                              partials.size(), queries.dim(0), num_heads, num_heads,
                              keys.dim(2), keys.dim(2), queries.dim(3), queries_scale,
                              0, 0, false, query_length, false, interleaved_layout))
          return true;
      }
      if (!fused_attention_enabled() || queries.dtype() != DataType::FLOAT16)
        return false;
      return mps::fused_attention(DataType::FLOAT16,
                                  queries.data<float16_t>(),
                                  keys.data<float16_t>(),
                                  values.data<float16_t>(),
                                  values_lengths ? values_lengths->data<int32_t>() : nullptr,
                                  output.data<float16_t>(),
                                  matrix_batch,
                                  query_length,
                                  keys.dim(2),
                                  queries.dim(3),
                                  queries_scale,
                                  interleaved_layout ? num_heads : 0);
    }

  }
}
