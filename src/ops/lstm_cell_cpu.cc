#include "ctranslate2/ops/lstm_cell.h"

#include <cmath>
#include <vector>

namespace ctranslate2 {
  namespace ops {

    // Parameters:
    //   x: input at this time step [batch, input_size]
    //   h_prev: previous hidden state [batch, hidden_size]
    //   c_prev: previous cell state [batch, hidden_size]
    //   w_ih: input-to-hidden weights [4 * hidden_size, input_size]
    //   w_hh: hidden-to-hidden weights [4 * hidden_size, hidden_size]
    //   b_ih: input-to-hidden bias [4 * hidden_size]
    //   b_hh: hidden-to-hidden bias [4 * hidden_size]
    //   h: output: new hidden state [batch, hidden_size]
    //   c: output: new cell state [batch, hidden_size]
    template <Device D, typename T>
    void LSTMCell::compute(const StorageView& x,
                           const StorageView& h_prev,
                           const StorageView& c_prev,
                           const StorageView& w_ih,
                           const StorageView& w_hh,
                           const StorageView& b_ih,
                           const StorageView& b_hh,
                           StorageView& h,
                           StorageView& c) const {
      const dim_t batch = x.dim(0);
      const dim_t input_size = x.dim(1);
      const dim_t hidden = h_prev.dim(1);
        
      // Read all inputs of a row before writing, so h/c may alias h_prev/c_prev.
      h.resize({batch, hidden});
      c.resize({batch, hidden});

      const T* xp = x.data<T>();
      const T* hp = h_prev.data<T>();
      const T* cp = c_prev.data<T>();
      const T* wi = w_ih.data<T>();
      const T* wh = w_hh.data<T>();
      const T* bi = b_ih.data<T>();
      const T* bh = b_hh.data<T>();
      T* ho = h.data<T>();
      T* co = c.data<T>();

      auto sigmoid = [](T v) { return T(1) / (T(1) + std::exp(-v)); };

      std::vector<T> gates(4 * hidden);
      for (dim_t b = 0; b < batch; ++b) {
        const T* xr = xp + b * input_size;
        const T* hr = hp + b * hidden;
        for (dim_t k = 0; k < 4 * hidden; ++k) {
          T acc = bi[k] + bh[k];
          const T* wir = wi + k * input_size;
          const T* whr = wh + k * hidden;
          for (dim_t j = 0; j < input_size; ++j)
            acc += xr[j] * wir[j];
          for (dim_t j = 0; j < hidden; ++j)
            acc += hr[j] * whr[j];
          gates[k] = acc;
        }
        for (dim_t j = 0; j < hidden; ++j) {
          const T i = sigmoid(gates[j]);
          const T f = sigmoid(gates[hidden + j]);
          const T g = std::tanh(gates[2 * hidden + j]);
          const T o = sigmoid(gates[3 * hidden + j]);
          const T c_new = f * cp[b * hidden + j] + i * g;
          co[b * hidden + j] = c_new;
          ho[b * hidden + j] = o * std::tanh(c_new);
        }
      }
    }

    template void LSTMCell::compute<Device::CPU, float>(const StorageView&,
                                                       const StorageView&,
                                                       const StorageView&,
                                                       const StorageView&,
                                                       const StorageView&,
                                                       const StorageView&,
                                                       const StorageView&,
                                                       StorageView&,
                                                       StorageView&) const;

  }
}
