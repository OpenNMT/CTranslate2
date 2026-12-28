#pragma once
// Shared reader for the existing CT2 AWQ GEMM and GEMV serialized layouts.
R"METAL(
inline half awq_weight(device const uint* packed, device const half* scales,
                        device const uint* zeros, uint row, uint col,
                        uint columns, uint depth, uint group_size, uint scale_stride, uint zero_stride, uint gemv_layout) {
  const uint group = col / group_size;
  uint code, zero;
  float scale;
  if (gemv_layout) {
    code = (packed[ulong(row) * (depth / 8) + col / 8] >> ((col % 8) * 4)) & 15;
    zero = (zeros[ulong(row) * zero_stride + group / 8] >> ((group % 8) * 4)) & 15;
    scale = float(scales[ulong(row) * scale_stride + group]);
  } else {
    // AWQ GEMM packs output channels as [0,2,4,6,1,3,5,7].
    const uint shift = ((row % 8) / 2 + (row % 2) * 4) * 4;
    code = (packed[ulong(col) * (columns / 8) + row / 8] >> shift) & 15;
    zero = (zeros[ulong(group) * zero_stride + row / 8] >> shift) & 15;
    scale = float(scales[ulong(group) * scale_stride + row]);
  }
  return half((int(code) - int(zero)) * scale);
}
)METAL"
