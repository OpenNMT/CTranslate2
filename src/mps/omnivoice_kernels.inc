    struct OmniCodecArgs {
      uint64_t size, channels, time, kernel, stride, padding, dilation, start, count, has_bias = 0;
    };

    void snake(const float* x, const float* alpha, float* y, dim_t size, dim_t channels, dim_t time) {
      StreamGuard guard;
      const OmniCodecArgs args{uint64_t(size), uint64_t(channels), uint64_t(time), 0, 0, 0, 0, 0, 0};
      run_1d(size <= UINT32_MAX && fits_u32(channels) && fits_u32(time)
        ? "omni_snake_u32" : "omni_snake", size,
        {{x, size_t(size) * sizeof(float)}, {alpha, size_t(channels) * sizeof(float)},
         {y, size_t(size) * sizeof(float)}}, &args, sizeof(args), 3);
    }

    void convtranspose_pack(const float* x, float* y, dim_t channels, dim_t time,
                             dim_t start, dim_t count) {
      StreamGuard guard;
      const OmniCodecArgs args{uint64_t(channels * count), uint64_t(channels), uint64_t(time),
                              0, 0, 0, 0, uint64_t(start), uint64_t(count)};
      run_1d(args.size <= UINT32_MAX && fits_u32(count)
        ? "omni_conv_pack_u32" : "omni_conv_pack", channels * count,
        {{x, size_t(channels * time) * sizeof(float)}, {y, size_t(channels * count) * sizeof(float)}},
        &args, sizeof(args), 2);
    }

    void convtranspose_col2im(const float* columns, const float* bias, float* y,
                              dim_t channels, dim_t length, dim_t kernel, dim_t stride,
                              dim_t padding, dim_t dilation, dim_t start, dim_t count) {
      StreamGuard guard;
      const OmniCodecArgs args{uint64_t(channels * length), uint64_t(channels), uint64_t(length),
          uint64_t(kernel), uint64_t(stride), uint64_t(padding), uint64_t(dilation),
          uint64_t(start), uint64_t(count), uint64_t(bias != nullptr)};
      run_1d(args.size <= UINT32_MAX && uint64_t(length) + uint64_t(padding) <= UINT32_MAX
        && fits_u32(stride) ? "omni_col2im_u32" : "omni_col2im", channels * length,
        {{columns, size_t(channels * kernel * count) * sizeof(float)},
         {bias ? bias : columns, bias ? size_t(channels) * sizeof(float) : sizeof(float)},
         {y, size_t(channels * length) * sizeof(float)}}, &args, sizeof(args), 3);
    }

    void omnivoice_unmask(const float* logits, const int32_t* metadata, int32_t* ids,
                          dim_t batch, dim_t books, dim_t time, dim_t vocab,
                          int32_t mask_id, float guidance, float penalty, float temperature,
                          uint32_t step, int32_t* invalid_logits) {
      StreamGuard guard;
      uint64_t depth = 1;
      while (depth < uint64_t(books * time)) depth *= 2;
      struct Args {
        uint64_t batch, books, time, vocab, depth;
        int32_t mask_id;
        float guidance, penalty, temperature;
        uint32_t step, sort_width, sort_stride;
      };
      Args args{uint64_t(batch), uint64_t(books), uint64_t(time), uint64_t(vocab), depth,
                mask_id, guidance, penalty, temperature, step, 0, 0};
      StorageView scores({batch, dim_t(depth)}, DataType::FLOAT32, Device::MPS);
      StorageView predictions({batch, dim_t(depth)}, DataType::INT32, Device::MPS);
      StorageView order({batch, dim_t(depth)}, DataType::INT32, Device::MPS);
      const size_t size = size_t(batch) * depth, ibytes = size * sizeof(int32_t);
      static const bool fast = [] {
        const char* value = std::getenv("CT2_MPS_DISABLE_FAST_UNMASK");
        return !(value && value[0] && value[0] != '0')
          && pipeline("omni_predict_simd").threadExecutionWidth == 32;
      }();
      run_1d(fast ? "omni_predict_simd" : "omni_predict", fast ? size * 32 : size,
        {{logits, size_t(2 * batch * books * time * vocab) * sizeof(float)},
         {metadata, size_t(batch * 4) * sizeof(int32_t)},
         {ids, size_t(2 * batch * books * time) * sizeof(int32_t)},
         {scores.data<float>(), size * sizeof(float)},
         {predictions.data<int32_t>(), ibytes}, {order.data<int32_t>(), ibytes},
         {invalid_logits, sizeof(int32_t)}}, &args, sizeof(args), 7);
      // An exact device-resident bitonic sort also supports large unmask counts;
      // the existing small TopK path would copy these cases back to the CPU.
      auto device = (__bridge id<MTLDevice>)get_device();
      const NSUInteger shared_bytes = ((depth * sizeof(float) + 15) / 16) * 16;
      if (fast && depth <= 4096 && shared_bytes * 2 <= device.maxThreadgroupMemoryLength) {
        auto state = pipeline("omni_sort_shared");
        auto encoder = (__bridge id<MTLComputeCommandEncoder>)compute_encoder();
        [encoder setComputePipelineState:state];
        set_buffer(encoder, scores.data<float>(), size * sizeof(float), 0);
        set_buffer(encoder, order.data<int32_t>(), ibytes, 1);
        [encoder setBytes:&args length:sizeof(args) atIndex:2];
        [encoder setThreadgroupMemoryLength:shared_bytes atIndex:0];
        [encoder setThreadgroupMemoryLength:shared_bytes atIndex:1];
        [encoder dispatchThreadgroups:MTLSizeMake(batch, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, state.maxTotalThreadsPerThreadgroup), 1, 1)];
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        record_compute_dispatch("omni_sort_shared");
      } else
      for (uint64_t width = 2; width <= depth; width *= 2) {
        args.sort_width = uint32_t(width);
        for (uint64_t stride = width / 2; stride; stride /= 2) {
          args.sort_stride = uint32_t(stride);
          run_1d("omni_sort", size,
            {{scores.data<float>(), size * sizeof(float)}, {order.data<int32_t>(), ibytes}},
            &args, sizeof(args), 2);
        }
      }
      run_1d("omni_update", size,
        {{metadata, size_t(batch * 4) * sizeof(int32_t)},
         {order.data<int32_t>(), ibytes}, {predictions.data<int32_t>(), ibytes},
         {ids, size_t(2 * batch * books * time) * sizeof(int32_t)}},
        &args, sizeof(args), 4);
    }

    void audio_embedding(DataType dtype, const int32_t* ids, const int32_t* mask,
                          const void* text, const void* audio, void* output,
                          dim_t batch, dim_t books, dim_t time, dim_t text_vocab,
                          dim_t audio_vocab, dim_t depth) {
      StreamGuard guard;
      struct Args { uint64_t size, books, time, depth, vocab, has_text; };
      const uint64_t size = uint64_t(batch) * time * depth;
      const Args args{size, uint64_t(books), uint64_t(time), uint64_t(depth), uint64_t(audio_vocab), mask ? 1u : 0u};
      const auto bytes = dtype_size(dtype);
      run_1d(kernel_name("audio_embedding", dtype), size,
        {{ids, size_t(batch * books * time) * sizeof(int32_t)},
         {mask ? mask : ids, size_t(batch * time) * sizeof(int32_t)},
         {text ? text : audio, text ? size_t(text_vocab * depth) * bytes : bytes},
         {audio, size_t(books * audio_vocab * depth) * bytes},
         {output, size_t(size) * bytes}}, &args, sizeof(args), 5);
    }
