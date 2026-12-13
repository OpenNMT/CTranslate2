#pragma once

#ifdef __APPLE__

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ctranslate2 {
  namespace mps {

    bool has_mps();
    int get_device_count();
    int get_device_index();
    void set_device_index(int index);
    void flush();
    void synchronize(const char* reason = nullptr, size_t bytes = 0);
    // Wait for pending work on every thread-local MPS stream. This is the
    // device-wide counterpart to synchronize(), which only waits for the
    // calling thread's stream.
    void synchronize_all();

    // A failed command buffer is an error of the stream that submitted it:
    // only that stream's next synchronize() or command_buffer() throws it, and
    // it is thrown once. synchronize_all() throws the error of one stream that
    // has one, also once.
    //
    // The variants below wait like synchronize() and synchronize_all() but
    // never throw, for code that cannot report an error: a worker thread going
    // idle and the destructor of a Model. A failure is logged once and stays
    // on its stream, so the next real operation on that stream raises it.
    void synchronize_nothrow() noexcept;
    void synchronize_all_nothrow() noexcept;

    // Serializes a complete kernel encoding sequence with device-wide
    // synchronization. MPS streams are thread-local, so this lock is
    // uncontended during normal inference.
    class StreamGuard {
    public:
      StreamGuard();
      ~StreamGuard();

      StreamGuard(const StreamGuard&) = delete;
      StreamGuard& operator=(const StreamGuard&) = delete;

    private:
      void* _stream;
    };

    void* allocate_buffer(size_t size);
    void free_buffer(void* ptr);

    // Keep released allocations owned until a bounded group of GPU operations
    // has been encoded. This prevents CPU-address reuse without flushing for
    // every intermediate tensor. Normal in-flight ownership rules still apply
    // when the scope ends. Scopes are thread-local and may be nested.
    class ScopedBufferRelease {
    public:
      explicit ScopedBufferRelease(bool enabled = true);
      ~ScopedBufferRelease();
      ScopedBufferRelease(const ScopedBufferRelease&) = delete;
      ScopedBufferRelease& operator=(const ScopedBufferRelease&) = delete;
    private:
      friend void free_buffer(void* ptr);
      bool _enabled;
      ScopedBufferRelease* _previous;
      std::vector<void*> _buffers;
    };

    void* get_command_queue();
    void* get_device();
    void* get_buffer(const void* ptr, size_t size, size_t* offset);
    // Atomically looks up and retains a registered Metal buffer for command
    // encoding. This closes the lookup-to-retain race with asynchronous frees.
    void* get_buffer_for_use(const void* ptr, size_t size, size_t* offset);
    void record_metal_buffer_use(void* metal_buffer);
    void record_metal_object_use(void* metal_object);
    bool buffer_in_use(const void* ptr, size_t size);

    // Objective-C objects are intentionally exposed as opaque pointers so this
    // header remains usable from regular C++ translation units.
    void* command_buffer();
    void* compute_encoder();
    void* blit_encoder();
    void end_compute_encoder();
    void end_blit_encoder();
    void end_active_encoder();
    void record_compute_dispatch(const char* kernel_name = nullptr);
    void record_blit_operation();
    void record_copy_bytes(size_t bytes);

    enum class ProfileEvent : uint8_t {
      Gemm,
      Gemv,
      CpuFallback,
      TopKGpu,
      TopKCpu,
    };

    bool profile_enabled();
    void record_profile_event(ProfileEvent event);
    void record_profile_detail(const char* detail);

  }
}

#endif  // __APPLE__
