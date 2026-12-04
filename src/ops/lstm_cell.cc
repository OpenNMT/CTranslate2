#include "ctranslate2/ops/lstm_cell.h"

#include <stdexcept>

#include "device_dispatch.h"

namespace ctranslate2 {
  namespace ops {

    void LSTMCell::operator()(const StorageView& x,
                              const StorageView& h_prev,
                              const StorageView& c_prev,
                              const StorageView& w_ih,
                              const StorageView& w_hh,
                              const StorageView& b_ih,
                              const StorageView& b_hh,
                              StorageView& h,
                              StorageView& c) const {

      if (x.device() != h_prev.device() || x.device() != c_prev.device()
          || x.device() != w_ih.device() || x.device() != w_hh.device()
          || x.device() != b_ih.device() || x.device() != b_hh.device()
          || x.device() != h.device() || x.device() != c.device())
        throw std::invalid_argument("LSTMCell requires all tensors on the same device");

      if (x.device_index() != h_prev.device_index() || x.device_index() != c_prev.device_index()
          || x.device_index() != w_ih.device_index() || x.device_index() != w_hh.device_index()
          || x.device_index() != b_ih.device_index() || x.device_index() != b_hh.device_index()
          || x.device_index() != h.device_index() || x.device_index() != c.device_index())
        throw std::invalid_argument("LSTMCell requires all tensors to use the same device_index");

      const dim_t batch = x.dim(0);        // first dim of x [batch, input_size]
      const dim_t input_size = x.dim(1);   // second dim of x

      if (batch != h_prev.dim(0) || batch != c_prev.dim(0))
        throw std::invalid_argument("LSTMCell requires h_prev and c_prev to use the same batch size as x");

      if (input_size != w_ih.dim(1))
        throw std::invalid_argument("LSTMCell requires x and w_ih to use the same input size");

      const ScopedDeviceSetter setter(x.device(), x.device_index());
      DEVICE_DISPATCH(x.device(),
                      (compute<D, float>(x, h_prev, c_prev, w_ih, w_hh, b_ih, b_hh, h, c)));
    }

  }
}
