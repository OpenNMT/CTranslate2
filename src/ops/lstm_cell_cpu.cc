#include "ctranslate2/ops/lstm_cell.h"

#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "ctranslate2/primitives.h"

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
      const dim_t num_gates = 4 * hidden;

      // Read all inputs of a row before writing, so h/c may alias h_prev/c_prev.
      h.resize({batch, hidden});
      c.resize({batch, hidden});

      const T* hp = h_prev.data<T>();
      const T* cp = c_prev.data<T>();
      T* ho = h.data<T>();
      T* co = c.data<T>();

      // gates = b_ih + b_hh + x @ w_ih^T + h_prev @ w_hh^T, with the gate order (i, f, g, o).
      static thread_local std::vector<T> gates_buffer;
      gates_buffer.resize(batch * num_gates);
      T* gates = gates_buffer.data();
      for (dim_t b = 0; b < batch; ++b)
        primitives<D>::add(b_ih.data<T>(), b_hh.data<T>(), gates + b * num_gates, num_gates);

#ifdef _OPENMP
      // Small GEMMs are dominated by thread synchronization: run them on the calling thread.
      const bool serial = batch * num_gates * (input_size + hidden) < (dim_t(1) << 21);
      const int num_threads = omp_get_max_threads();
      if (serial)
        omp_set_num_threads(1);
#endif
      primitives<D>::gemm(false, false, false, true, batch, num_gates, input_size,
                          T(1), x.data<T>(), input_size, w_ih.data<T>(), input_size,
                          T(1), gates, num_gates);
      primitives<D>::gemm(false, false, false, true, batch, num_gates, hidden,
                          T(1), hp, hidden, w_hh.data<T>(), hidden,
                          T(1), gates, num_gates);
#ifdef _OPENMP
      if (serial)
        omp_set_num_threads(num_threads);
#endif

      static thread_local std::vector<T> tmp_buffer;
      tmp_buffer.resize(hidden);
      T* tmp = tmp_buffer.data();
      for (dim_t b = 0; b < batch; ++b) {
        T* i = gates + b * num_gates;
        T* f = i + hidden;
        T* g = f + hidden;
        T* o = g + hidden;
        primitives<D>::sigmoid(i, i, 2 * hidden);  // i and f are contiguous
        primitives<D>::tanh(g, g, hidden);
        primitives<D>::sigmoid(o, o, hidden);
        primitives<D>::mul(f, cp + b * hidden, co + b * hidden, hidden);  // c = f * c_prev
        primitives<D>::mul(i, g, tmp, hidden);
        primitives<D>::add(tmp, co + b * hidden, hidden);                 // c += i * g
        primitives<D>::tanh(co + b * hidden, tmp, hidden);
        primitives<D>::mul(o, tmp, ho + b * hidden, hidden);              // h = o * tanh(c)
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
