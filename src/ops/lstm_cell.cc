#include "ctranslate2/ops/lstm_cell.h"

#include <limits>
#include <stdexcept>

#include "device_dispatch.h"
#include "storage_view_overlap.h"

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

      const StorageView* tensors[] = {&x, &h_prev, &c_prev, &w_ih, &w_hh, &b_ih, &b_hh, &h, &c};
      for (const auto* tensor : tensors) {
        if (tensor->device() != x.device() || tensor->device_index() != x.device_index()
            || tensor->dtype() != DataType::FLOAT32)
          throw std::invalid_argument("LSTMCell requires float32 tensors on the same device");
      }

      if (x.rank() != 2 || h_prev.rank() != 2 || c_prev.shape() != h_prev.shape()
          || x.dim(0) != h_prev.dim(0))
        throw std::invalid_argument("LSTMCell expects [batch, input_size] and matching "
                                    "[batch, hidden_size] states");

      const dim_t hidden = h_prev.dim(1);
      if (hidden > std::numeric_limits<dim_t>::max() / 4)
        throw std::invalid_argument("LSTMCell gate count overflows dim_t");
      const dim_t gates = 4 * hidden;
      if (w_ih.shape() != Shape{gates, x.dim(1)} || w_hh.shape() != Shape{gates, hidden})
        throw std::invalid_argument("LSTMCell expects weights [4 * hidden_size, input_size] "
                                    "and [4 * hidden_size, hidden_size]");
      if (b_ih.shape() != Shape{gates} || b_hh.shape() != b_ih.shape())
        throw std::invalid_argument("LSTMCell expects biases [4 * hidden_size]");

      if (&h == &c || storage_views_overlap(h, c))
        throw std::invalid_argument("LSTMCell outputs must not overlap");
      for (const auto* input : {&x, &w_ih, &w_hh, &b_ih, &b_hh}) {
        if (input_aliases_output(*input, h) || input_aliases_output(*input, c))
          throw std::invalid_argument("LSTMCell outputs must not overlap input, weights or biases");
      }
      // Only exact in-place updates are safe. Shifted views can overwrite unread state.
      if (input_aliases_output(h_prev, c) || input_aliases_output(c_prev, h)
          || (input_aliases_output(h_prev, h) && h_prev.buffer() != h.buffer())
          || (input_aliases_output(c_prev, c) && c_prev.buffer() != c.buffer()))
        throw std::invalid_argument("LSTMCell only supports in-place h_prev to h and c_prev to c");

      const ScopedDeviceSetter setter(x.device(), x.device_index());
      DEVICE_DISPATCH(x.device(),
                      (compute<D, float>(x, h_prev, c_prev, w_ih, w_hh, b_ih, b_hh, h, c)));
    }

  }
}
