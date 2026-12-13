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
          || (queries != output && overlaps(queries, qbytes)))
        return false;
      auto device = (__bridge id<MTLDevice>)get_device();
      if (![device supportsFamily:MTLGPUFamilyApple7])
        return false;
      const std::string name = std::string(dtype == DataType::FLOAT32
        ? "tiled_attention_f32_" : "tiled_attention_f16_") + (depth <= 64 ? "64" : "128");
      auto state = pipeline(name.c_str());
      if (state.threadExecutionWidth != 32 || state.maxTotalThreadsPerThreadgroup < 128)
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
      record_compute_dispatch(name.c_str());
      return true;
    }
