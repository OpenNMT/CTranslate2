#include "ctranslate2/ops/add.h"

#include "binary_broadcast.h"
#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    void Add::operator()(const StorageView& a, const StorageView& b, StorageView& c) const {
      PROFILE("Add");
      if (needs_binary_broadcast(a, b) && broadcast_binary_op<BroadcastOp::Add>(a, b, c))
        return;
      DEVICE_AND_TYPE_DISPATCH(a.device(), a.dtype(), (compute<D, T>(a, b, c)));
    }

  }
}
