#include "ctranslate2/ops/mul.h"

#include "binary_broadcast.h"
#include "dispatch.h"

namespace ctranslate2 {
  namespace ops {

    void Mul::operator()(const StorageView& a, const StorageView& b, StorageView& c) const {
      PROFILE("Mul");
      if (needs_binary_broadcast(a, b) && broadcast_binary_op<BroadcastOp::Mul>(a, b, c))
        return;
      DEVICE_AND_TYPE_DISPATCH(a.device(), a.dtype(), (compute<D, T>(a, b, c)));
    }

  }
}
