#pragma once

#include <algorithm>

#include "ctranslate2/primitives.h"
#include "dispatch.h"
#include "storage_view_overlap.h"

namespace ctranslate2 {
  namespace ops {

    enum class BroadcastMode { None, Batch, Depth };
    enum class BroadcastOp { Add, Mul, Sub };

    inline bool needs_binary_broadcast(const StorageView& a, const StorageView& b) {
      // Keep the existing flat elementwise and host scalar paths. Empty tensors
      // can have the same element count but different broadcastable shapes.
      return !b.is_scalar()
        && (a.size() != b.size() || (a.size() == 0 && a.shape() != b.shape()));
    }

    // The batch primitive repeats a contiguous suffix, including an implicit
    // leading dimension. The depth primitive repeats each element in the last
    // dimension. Both require one operand to have the output shape.
    inline BroadcastMode get_broadcast_mode(const StorageView& small, const StorageView& full) {
      if (small.rank() == 0 || small.rank() > full.rank())
        return BroadcastMode::None;

      const auto& small_shape = small.shape();
      const auto& full_shape = full.shape();
      const auto suffix = std::find_if(small_shape.begin(), small_shape.end(),
                                       [](dim_t dim) { return dim != 1; });
      if (std::equal(suffix, small_shape.end(),
                     full_shape.end() - (small_shape.end() - suffix)))
        return BroadcastMode::Batch;

      if (small.rank() == full.rank() && small_shape.back() == 1
          && std::equal(small_shape.begin(), small_shape.end() - 1, full_shape.begin()))
        return BroadcastMode::Depth;

      return BroadcastMode::None;
    }

    template <BroadcastOp Op, Device D, typename T>
    void compute_broadcast(BroadcastMode mode, const StorageView& small,
                           const StorageView& full, StorageView& output, bool reverse) {
      const T* a = small.data<T>();
      const T* b = full.data<T>();
      T* c = output.data<T>();
      if constexpr (Op == BroadcastOp::Add) {
        if (mode == BroadcastMode::Batch)
          primitives<D>::add_batch_broadcast(a, b, c, small.size(), full.size());
        else
          primitives<D>::add_depth_broadcast(a, b, c, small.size(), full.size());
      } else if constexpr (Op == BroadcastOp::Mul) {
        if (mode == BroadcastMode::Batch)
          primitives<D>::mul_batch_broadcast(a, b, c, small.size(), full.size());
        else
          primitives<D>::mul_depth_broadcast(a, b, c, small.size(), full.size());
      } else {
        if (mode == BroadcastMode::Batch)
          primitives<D>::sub_batch_broadcast(a, b, c, small.size(), full.size(), reverse);
        else
          primitives<D>::sub_depth_broadcast(a, b, c, small.size(), full.size(), reverse);
      }
    }

    template <BroadcastOp Op>
    bool broadcast_binary_op(const StorageView& a, const StorageView& b, StorageView& c) {
      auto mode = get_broadcast_mode(a, b);
      const bool reverse = mode == BroadcastMode::None;
      if (reverse)
        mode = get_broadcast_mode(b, a);
      if (mode == BroadcastMode::None) {
        if (a.size() == b.size())
          return false;
        throw std::invalid_argument("binary operator inputs have incompatible broadcast shapes");
      }

      const StorageView& small = reverse ? b : a;
      const StorageView& full = reverse ? a : b;
      if (small.dtype() != full.dtype() || c.dtype() != full.dtype()
          || small.device() != full.device() || c.device() != full.device()
          || small.device_index() != full.device_index() || c.device_index() != full.device_index())
        throw std::invalid_argument("binary broadcast requires matching storage types and devices");

      // Empty outputs must not enter primitives that divide by the input size.
      if (full.empty()) {
        c.resize_as(full);
        return true;
      }

      // A repeated operand must remain readable until every output element is
      // computed. Exact in-place use of the full operand is safe.
      const bool overlaps_small = input_aliases_output(small, c);
      const bool overlaps_full = input_aliases_output(full, c)
        && (c.buffer() != full.buffer() || c.reserved_memory() < full.size() * full.item_size());
      StorageView temporary(full.dtype(), full.device());
      StorageView& output = (overlaps_small || overlaps_full) ? temporary : c;
      output.resize_as(full);
      DEVICE_AND_TYPE_DISPATCH(full.device(), full.dtype(),
                               (compute_broadcast<Op, D, T>(mode, small, full, output, reverse)));
      if (&output == &temporary) {
        synchronize_stream(full.device());
        c.copy_from(temporary, true);
      }
      return true;
    }

  }
}
