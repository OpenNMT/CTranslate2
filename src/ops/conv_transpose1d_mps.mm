#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/gemm.h"
#include "mps/kernels.h"

namespace ctranslate2 {
  namespace ops {
    template <>
    void ConvTranspose1D::compute<Device::MPS, float>(const StorageView& input,
        const StorageView& weight, const StorageView* bias, StorageView& output) const {
      const dim_t batch = input.dim(0), cin = input.dim(1), time = input.dim(2);
      const dim_t cin_group = cin / _groups, cout_group = weight.dim(1), kernel = weight.dim(2);
      const dim_t cout = output.dim(1), length = output.dim(2);
      const dim_t rows = cout_group * kernel;
      constexpr dim_t workspace = 16 * 1024 * 1024 / sizeof(float);
      const dim_t tile_size = std::min(time, std::max(dim_t(1), workspace / (cin_group + rows)));
      StorageView columns(DataType::FLOAT32, Device::MPS), packed(DataType::FLOAT32, Device::MPS);
      const Gemm gemm(1.f, 0.f, true, false);
      for (dim_t n = 0; n < batch; ++n) {
        for (dim_t group = 0; group < _groups; ++group) {
          StorageView w({cin_group, rows},
            const_cast<float*>(weight.data<float>() + group * cin_group * rows), Device::MPS);
          const auto* x = input.data<float>() + (n * cin + group * cin_group) * time;
          for (dim_t start = 0; start < time; start += tile_size) {
            const dim_t count = std::min(tile_size, time - start);
            StorageView tile(DataType::FLOAT32, Device::MPS);
            if (count == time)
              tile.view(const_cast<float*>(x), {cin_group, count});
            else {
              packed.resize({cin_group, count});
              mps::convtranspose_pack(x, packed.data<float>(), cin_group, time, start, count);
              tile.view(packed.data<float>(), packed.shape());
            }
            gemm(w, tile, columns);
            mps::convtranspose_col2im(columns.data<float>(),
              bias ? bias->data<float>() + group * cout_group : nullptr,
              output.data<float>() + (n * cout + group * cout_group) * length,
              cout_group, length, kernel, _stride, _padding, _dilation, start, count);
          }
        }
      }
    }
  }
}
