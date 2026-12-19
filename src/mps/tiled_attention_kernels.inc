    static const char* tiled_attention_kernel_name(DataType dtype, dim_t depth) {
      if (dtype == DataType::FLOAT32)
        return depth <= 64 ? "tiled_attention_f32_64" : "tiled_attention_f32_128";
      return depth <= 64 ? "tiled_attention_f16_64" : "tiled_attention_f16_128";
    }

    static id<MTLComputePipelineState> tiled_attention_pipeline(DataType dtype, dim_t depth) {
      if ((dtype != DataType::FLOAT32 && dtype != DataType::FLOAT16)
          || depth <= 0 || depth > 128)
        return nil;
      auto device = (__bridge id<MTLDevice>)get_device();
      if (![device supportsFamily:MTLGPUFamilyApple7])
        return nil;
      auto state = pipeline(tiled_attention_kernel_name(dtype, depth));
      return state.threadExecutionWidth == 32 && state.maxTotalThreadsPerThreadgroup >= 128
        ? state : nil;
    }

    bool supports_tiled_attention(DataType dtype, dim_t depth) {
      StreamGuard guard;
      return tiled_attention_pipeline(dtype, depth) != nil;
    }

    bool tiled_attention(DataType dtype, const void* queries, const void* keys,
                         const void* values, const int32_t* lengths, void* output,
                         dim_t matrix_batch, dim_t queries_length, dim_t keys_length,
                         dim_t depth, float scale) {
      StreamGuard guard;
      static const bool disabled = [] {
        const char* value = std::getenv("CT2_MPS_DISABLE_TILED_ATTENTION");
        return value && value[0] && value[0] != '0';
      }();
      if (disabled || (dtype != DataType::FLOAT32 && dtype != DataType::FLOAT16)
          || matrix_batch <= 0 || !fits_u32(matrix_batch)
          || queries_length <= 1 || queries_length > 4096
          || keys_length <= 0 || keys_length > 4096 || depth <= 0 || depth > 128
          || !std::isfinite(scale) || !queries || !keys || !values || !output)
        return false;
      const size_t bytes = dtype_size(dtype);
      if (uint64_t(matrix_batch) > SIZE_MAX / uint64_t(queries_length) / depth / bytes
          || uint64_t(matrix_batch) > SIZE_MAX / uint64_t(keys_length) / depth / bytes)
        return false;
      const size_t qbytes = size_t(matrix_batch) * queries_length * depth * bytes;
      const size_t kbytes = size_t(matrix_batch) * keys_length * depth * bytes;
      const auto overlaps = [&](const void* pointer, size_t length) {
        const auto a = reinterpret_cast<uintptr_t>(pointer), b = reinterpret_cast<uintptr_t>(output);
        return a <= b ? b - a < length : a - b < qbytes;
      };
      if (overlaps(keys, kbytes) || overlaps(values, kbytes)
          || (lengths && overlaps(lengths, size_t(matrix_batch) * queries_length * sizeof(int32_t)))
          || (queries != output && overlaps(queries, qbytes)))
        return false;
      auto state = tiled_attention_pipeline(dtype, depth);
      if (!state)
        return false;
      struct Args {
        uint32_t queries, keys, depth, has_lengths;
        float scale;
      };
      // Treat each B*H matrix independently; lengths already have BHT order.
      const Args args{uint32_t(queries_length), uint32_t(keys_length), uint32_t(depth),
                      lengths ? 1u : 0u, scale};
      auto encoder = (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
      [encoder setComputePipelineState:state];
      set_buffer(encoder, queries, qbytes, 0);
      set_buffer(encoder, keys, kbytes, 1);
      set_buffer(encoder, values, kbytes, 2);
      set_buffer(encoder, lengths ? static_cast<const void*>(lengths) : queries,
                 lengths ? size_t(matrix_batch) * queries_length * sizeof(int32_t) : bytes, 3);
      set_buffer(encoder, output, qbytes, 4);
      [encoder setBytes:&args length:sizeof(args) atIndex:5];
      [encoder dispatchThreadgroups:MTLSizeMake((queries_length + 31) / 32, matrix_batch, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      record_compute_dispatch(tiled_attention_kernel_name(dtype, depth));
      return true;
    }
