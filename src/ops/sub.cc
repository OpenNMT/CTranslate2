#include "ctranslate2/ops/sub.h"

#include "binary_broadcast.h"
#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    void Sub::operator()(const StorageView& a, const StorageView& b, StorageView& c) const {
      PROFILE("Sub");
      if (needs_binary_broadcast(a, b) && broadcast_binary_op<BroadcastOp::Sub>(a, b, c))
        return;
      DEVICE_AND_TYPE_DISPATCH(a.device(), a.dtype(), (compute<D, T>(a, b, c)));
    }

  }
}
