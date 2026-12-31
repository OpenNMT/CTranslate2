#pragma once

#include "ctranslate2/storage_view.h"

namespace ctranslate2 {
  namespace ops {

    // Packed [B,T,(Hq+2*Hkv)*128] -> normalized/rotated Q,K and V in BHTD.
    // K/V heads are repeated to Hq, matching the shared attention contract.
    void qkv_rms_rotary_gpu(const StorageView& packed,
                            dim_t query_heads, dim_t key_heads,
                            const StorageView& query_scale, const StorageView& key_scale,
                            const StorageView& sin, const StorageView& cos,
                            float query_epsilon, float key_epsilon,
                            StorageView& queries, StorageView& keys, StorageView& values,
                            const StorageView* padding_indices = nullptr,
                            dim_t batch = 0, dim_t time = 0);

    // In-place BHTD Q/K preprocessing, full 128-wide NeoX rotary embedding.
    // Both the RMS normalized value and the two rotary products are rounded
    // to the tensor dtype, as in the separate Qwen3 operations.
    void qk_rms_rotary_gpu(StorageView& queries, StorageView& keys,
                           const StorageView& query_scale, const StorageView& key_scale,
                           const StorageView& sin, const StorageView& cos,
                           float query_epsilon, float key_epsilon);

  }
}
