#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    class FusedAttention : public Op {
    public:
      // Opt in to tiled attention for standard BHTD queries and per-row
      // prefix lengths. Unsupported configurations return false as usual.
      explicit FusedAttention(bool allow_tiled = false)
        : _allow_tiled(allow_tiled) {}

      bool operator()(const StorageView& queries,
                      const StorageView& keys,
                      const StorageView& values,
                      const StorageView* values_lengths,
                      float queries_scale,
                      bool interleaved_queries,
                      StorageView& output) const;

      bool supports_interleaved_queries(Device device, DataType dtype) const;

    private:
      const bool _allow_tiled;
      template <Device D>
      bool compute(const StorageView& queries,
                   const StorageView& keys,
                   const StorageView& values,
                   const StorageView* values_lengths,
                   float queries_scale,
                   bool interleaved_queries,
                   StorageView& output) const;

      template <Device D>
      bool supports_interleaved_queries(DataType dtype) const;
    };

  }
}
