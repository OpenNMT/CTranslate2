#include "ctranslate2/ops/gated_delta_net.h"
#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {

    template<>
    void GatedDeltaGates::compute<Device::MPS>(StorageView& a, StorageView& b,
                                              const StorageView& neg_exp_a_log,
                                              const StorageView& dt_bias) const {
      if (!a.empty())
        mps::gated_delta_gates(a, b, neg_exp_a_log, dt_bias);
    }

    template<>
    void GatedDeltaNet::compute<Device::MPS, float>(const StorageView& query,
                                                    const StorageView& key,
                                                    const StorageView& value,
                                                    const StorageView& log_decay,
                                                    const StorageView& beta,
                                                    StorageView& state,
                                                    StorageView& output) const {
      output.resize_as(value);
      if (!value.empty())
        mps::gated_delta_net(query, key, value, log_decay, beta, state, output);
    }

  }
}
