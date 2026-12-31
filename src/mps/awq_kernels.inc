// Included in kernels.mm to share pipeline caching and buffer lifetime tracking.
void awq_gemm(const StorageView &input, const StorageView &weight, const StorageView &scales,
              const StorageView &zeros, StorageView &output, dim_t group_size, bool gemv_layout) {
  StreamGuard guard;
  if (input.device() != Device::MPS || weight.device() != Device::MPS ||
      scales.device() != Device::MPS || zeros.device() != Device::MPS ||
      output.device() != Device::MPS || input.rank() < 2 || input.rank() > 3 ||
      weight.rank() != 2 || scales.rank() != 2 || zeros.rank() != 2 ||
      weight.dtype() != DataType::INT32 || zeros.dtype() != DataType::INT32 ||
      scales.dtype() != DataType::FLOAT16 || output.dtype() != input.dtype() ||
      (input.dtype() != DataType::FLOAT16 && input.dtype() != DataType::FLOAT32))
    throw std::invalid_argument("Invalid MPS AWQ dtypes, devices or ranks");
  const dim_t k = input.dim(-1), rows = k > 0 ? input.size() / k : 0;
  const dim_t n = gemv_layout ? weight.dim(0) : weight.dim(1) * 8;
  if (profile_enabled()) {
    const auto detail = "awq m=" + std::to_string(rows) + " n=" + std::to_string(n)
      + " k=" + std::to_string(k) + " group=" + std::to_string(group_size)
      + " layout=" + (gemv_layout ? "gemv" : "gemm");
    record_profile_detail(detail.c_str());
  }
  if (k <= 0 || n <= 0 || group_size <= 0 || k % group_size || !fits_u32(k) || !fits_u32(n) ||
      !fits_u32(rows) || !fits_u32(group_size) ||
      uint64_t(rows) > SIZE_MAX / uint64_t(n) / input.item_size())
    throw std::invalid_argument("Invalid MPS AWQ dimensions/group size");
  const dim_t groups = k / group_size;
  if (gemv_layout ? (k % 8 || weight.dim(1) != k / 8 || scales.dim(0) != n ||
                     scales.dim(1) < groups || zeros.dim(0) != n || zeros.dim(1) < (groups + 7) / 8)
                  : (weight.dim(0) != k || scales.shape() != Shape{groups, n} ||
                     zeros.shape() != Shape{groups, n / 8}))
    throw std::invalid_argument("Invalid MPS AWQ packed shapes");
  for (const auto *operand : {&input, &weight, &scales, &zeros})
    if (ops::storage_views_overlap(*operand, operand->size() * operand->item_size(), output,
                                   output.reserved_memory()))
      throw std::invalid_argument("MPS AWQ output must not alias its operands");
  Shape shape(input.shape());
  shape.back() = n;
  output.resize(shape);
  if (!rows)
    return;
  id<MTLDevice> device = (__bridge id<MTLDevice>)get_device();
  const bool gemv = rows <= 8 || ![device supportsFamily:MTLGPUFamilyApple7];
  static const bool disable_fast = [] {
    const char* value = std::getenv("CT2_MPS_DISABLE_FAST_AWQ");
    return value && value[0] && value[0] != '0';
  }();
  const bool coalesced = !disable_fast && !gemv_layout && input.dtype() == DataType::FLOAT16
    && (group_size == 32 || group_size == 64 || group_size == 128)
    && (gemv || rows >= 16);
  const char *kernel = coalesced
                           ? (gemv ? "gemv_awq_gemm_coalesced_f16"
                              : rows >= 64 ? "gemm_awq_gemm_coalesced_f16_64"
                                           : "gemm_awq_gemm_coalesced_f16_32")
                           : input.dtype() == DataType::FLOAT32
                           ? (gemv ? "gemv_awq_f32" : "gemm_awq_f32")
                           : (gemv ? "gemv_awq_f16" : "gemm_awq_f16");
  auto state = pipeline(kernel);
  if (state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 128)
    throw std::invalid_argument("MPS AWQ requires 32-lane SIMD groups");
  struct Args {
    uint32_t m, n, k, group_size, scale_stride, zero_stride, gemv_layout;
  };
  const Args args{uint32_t(rows),
                  uint32_t(n),
                  uint32_t(k),
                  uint32_t(group_size),
                  uint32_t(scales.dim(1)),
                  uint32_t(zeros.dim(1)),
                  gemv_layout ? 1u : 0u};
  const void *pointers[] = {input.buffer(),  weight.buffer(), input.buffer(),
                            output.buffer(), scales.buffer(), zeros.buffer()};
  const size_t sizes[] = {size_t(input.size()) * input.item_size(),
                          size_t(weight.size()) * weight.item_size(),
                          size_t(input.item_size()),
                          size_t(output.size()) * output.item_size(),
                          size_t(scales.size()) * scales.item_size(),
                          size_t(zeros.size()) * zeros.item_size()};
  id<MTLBuffer> buffers[6];
  NSUInteger offsets[6] = {};
  for (size_t i = 0; i < 6; ++i)
    buffers[i] = mtl_buffer(pointers[i], sizes[i], offsets[i]);
  auto encoder = (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
  [encoder setComputePipelineState:state];
  for (NSUInteger i = 0; i < 4; ++i)
    [encoder setBuffer:buffers[i] offset:offsets[i] atIndex:i];
  [encoder setBytes:&args length:sizeof(args) atIndex:4];
  [encoder setBuffer:buffers[4] offset:offsets[4] atIndex:5];
  [encoder setBuffer:buffers[5] offset:offsets[5] atIndex:6];
  const dim_t tile_n = coalesced ? 64 : gemv ? 16 : 32;
  const dim_t tile_m = coalesced ? (rows >= 64 ? 64 : 32) : 16;
  [encoder dispatchThreadgroups:MTLSizeMake((n + tile_n - 1) / tile_n,
                                            gemv ? rows : (rows + tile_m - 1) / tile_m, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
  [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
  record_compute_dispatch(kernel);
}
