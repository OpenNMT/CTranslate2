#pragma once

#include "op.h"

namespace ctranslate2 {
  namespace ops {

    class FusedAttention : public Op {
    public:
      explicit FusedAttention(bool allow_tiled = false, bool bidirectional_prefix = false)
        : _allow_tiled(allow_tiled), _bidirectional_prefix(bidirectional_prefix) {}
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
      // Prefix lengths are identical for every query and head of an item.
      const bool _bidirectional_prefix;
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
