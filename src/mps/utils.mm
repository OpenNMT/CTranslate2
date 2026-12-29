#ifdef __APPLE__

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <spdlog/spdlog.h>

#include "mps/utils.h"
#include "mps/kernels.h"
#include "mps/testing.h"
#include "ctranslate2/utils.h"

namespace ctranslate2 {
  namespace mps {

    static id<MTLDevice> g_device = nil;
    static id<MTLCommandQueue> g_queue = nil;
    static int g_device_index = 0;
    static std::mutex g_buffers_mutex;
    static std::atomic<uint64_t> g_kept_error_warnings{0};

    struct BufferInfo {
      id<MTLBuffer> buffer;
      size_t size;
    };

    static std::map<uintptr_t, BufferInfo> g_buffers;
    static std::mutex& inflight_mutex() {
      // Completion handlers can run during process teardown. Leak these small
      // registries intentionally so they always outlive thread-local streams.
      static std::mutex* mutex = new std::mutex;
      return *mutex;
    }

    static std::unordered_map<void*, size_t>& inflight_buffers() {
      static auto* buffers = new std::unordered_map<void*, size_t>;
      return *buffers;
    }

    static std::unordered_map<void*, size_t>& globally_active_buffers() {
      static auto* buffers = new std::unordered_map<void*, size_t>;
      return *buffers;
    }

    static std::unordered_set<void*>& pending_buffer_frees() {
      static auto* buffers = new std::unordered_set<void*>;
      return *buffers;
    }

    static void destroy_buffer(void* ptr);
    static thread_local ScopedBufferRelease* g_buffer_release_scope = nullptr;

    ScopedBufferRelease::ScopedBufferRelease(bool enabled)
      : _enabled(enabled), _previous(g_buffer_release_scope) {
      if (_enabled)
        g_buffer_release_scope = this;
    }

    ScopedBufferRelease::~ScopedBufferRelease() {
      if (!_enabled)
        return;
      g_buffer_release_scope = _previous;
      for (void* buffer : _buffers)
        free_buffer(buffer);
    }

    static std::shared_ptr<std::vector<void*>> mark_inflight(
        std::unordered_set<void*>& active_buffers) {
      auto resources = std::make_shared<std::vector<void*>>(active_buffers.begin(),
                                                            active_buffers.end());
      active_buffers.clear();
      std::lock_guard<std::mutex> lock(inflight_mutex());
      for (void* buffer : *resources) {
        auto& active = globally_active_buffers();
        const auto active_it = active.find(buffer);
        if (active_it != active.end()) {
          if (--active_it->second == 0)
            active.erase(active_it);
        }
        ++inflight_buffers()[buffer];
      }
      return resources;
    }

    static void unmark_inflight(const std::shared_ptr<std::vector<void*>>& resources) {
      std::vector<void*> buffers_to_destroy;
      {
        std::lock_guard<std::mutex> lock(inflight_mutex());
        for (void* buffer : *resources) {
          auto& buffers = inflight_buffers();
          const auto found = buffers.find(buffer);
          if (found != buffers.end() && --found->second == 0) {
            buffers.erase(found);
            if (globally_active_buffers().find(buffer) == globally_active_buffers().end()
                && pending_buffer_frees().erase(buffer) != 0)
              buffers_to_destroy.emplace_back(buffer);
          }
        }
      }
      for (void* buffer : *resources)
        CFRelease(static_cast<CFTypeRef>(buffer));
      for (void* buffer : buffers_to_destroy)
        destroy_buffer(buffer);
    }

    struct ProfileCounters {
      std::atomic<uint64_t> command_buffers_created{0};
      std::atomic<uint64_t> command_buffers_committed{0};
      std::atomic<uint64_t> compute_dispatches{0};
      std::atomic<uint64_t> blit_operations{0};
      std::atomic<uint64_t> synchronizations{0};
      std::atomic<uint64_t> gemms{0};
      std::atomic<uint64_t> gemvs{0};
      std::atomic<uint64_t> cpu_fallbacks{0};
      std::atomic<uint64_t> topk_gpu_calls{0};
      std::atomic<uint64_t> topk_cpu_calls{0};
      std::atomic<uint64_t> buffer_lookups{0};
      std::atomic<uint64_t> buffer_lookup_comparisons{0};
      std::atomic<uint64_t> allocations{0};
      std::atomic<uint64_t> allocated_bytes{0};
      std::atomic<uint64_t> copied_bytes{0};
      std::atomic<uint64_t> gpu_time_ns{0};
    };

    static ProfileCounters g_profile;
    static std::mutex g_kernel_profile_mutex;
    static std::unordered_map<std::string, uint64_t> g_kernel_dispatches;
    static std::unordered_map<std::string, uint64_t> g_profile_details;

    static bool env_enabled(const char* name) {
      const char* value = std::getenv(name);
      return value && value[0] != '\0' && std::string(value) != "0";
    }

    bool profile_enabled() {
      static const bool enabled = env_enabled("CT2_MPS_PROFILE");
      return enabled;
    }

    static uint64_t parse_operation_limit(const char* env, uint64_t default_value) {
      if (!env || env[0] == '\0')
        return default_value;
      errno = 0;
      char* end = nullptr;
      const unsigned long long parsed = std::strtoull(env, &end, 10);
      if (errno != 0 || end == env || *end != '\0')
        return default_value;
      return static_cast<uint64_t>(parsed);
    }

    static uint64_t max_compute_operations() {
      static const uint64_t value = []() {
        // The M1 Marian trace reaches useful overlap at 16 compute dispatches;
        // copy-only sequences are cheaper to encode and use a separate limit.
        return parse_operation_limit(std::getenv("CT2_MPS_MAX_COMPUTE_OPS"), 16);
      }();
      return value;
    }

    static uint64_t max_blit_operations() {
      static const uint64_t value = []() {
        return parse_operation_limit(std::getenv("CT2_MPS_MAX_BLIT_OPS"), 64);
      }();
      return value;
    }

    static NSUInteger max_inflight_command_buffers() {
      static const NSUInteger value = []() {
        // An unbounded queue lets a fast CPU encoder submit thousands of tiny
        // command buffers while the GPU is busy. Each submitted buffer keeps
        // its temporary tensors alive until completion, which is especially
        // dangerous on unified-memory systems. Eight preserves useful overlap
        // while applying backpressure before memory pressure becomes extreme;
        // higher values corrupted cold Whisper encoders on an 8 GB M1.
        const uint64_t configured = parse_operation_limit(
          std::getenv("CT2_MPS_MAX_INFLIGHT_COMMAND_BUFFERS"), 8);
        return static_cast<NSUInteger>(std::max<uint64_t>(1, configured));
      }();
      return value;
    }

    static void print_profile() {
      if (!profile_enabled())
        return;
      std::fprintf(stderr,
                   "CT2 MPS profile: command_buffers_created=%llu "
                   "command_buffers_committed=%llu compute_dispatches=%llu "
                   "blit_operations=%llu synchronizations=%llu gemms=%llu "
                   "gemvs=%llu cpu_fallbacks=%llu topk_gpu_calls=%llu "
                   "topk_cpu_calls=%llu buffer_lookups=%llu "
                   "buffer_lookup_comparisons=%llu allocations=%llu "
                   "allocated_bytes=%llu copied_bytes=%llu gpu_time_ms=%.3f\n",
                   static_cast<unsigned long long>(g_profile.command_buffers_created.load()),
                   static_cast<unsigned long long>(g_profile.command_buffers_committed.load()),
                   static_cast<unsigned long long>(g_profile.compute_dispatches.load()),
                   static_cast<unsigned long long>(g_profile.blit_operations.load()),
                   static_cast<unsigned long long>(g_profile.synchronizations.load()),
                   static_cast<unsigned long long>(g_profile.gemms.load()),
                   static_cast<unsigned long long>(g_profile.gemvs.load()),
                   static_cast<unsigned long long>(g_profile.cpu_fallbacks.load()),
                   static_cast<unsigned long long>(g_profile.topk_gpu_calls.load()),
                   static_cast<unsigned long long>(g_profile.topk_cpu_calls.load()),
                   static_cast<unsigned long long>(g_profile.buffer_lookups.load()),
                   static_cast<unsigned long long>(g_profile.buffer_lookup_comparisons.load()),
                   static_cast<unsigned long long>(g_profile.allocations.load()),
                   static_cast<unsigned long long>(g_profile.allocated_bytes.load()),
                   static_cast<unsigned long long>(g_profile.copied_bytes.load()),
                   static_cast<double>(g_profile.gpu_time_ns.load()) / 1.0e6);
      std::vector<std::pair<std::string, uint64_t>> kernels;
      {
        std::lock_guard<std::mutex> lock(g_kernel_profile_mutex);
        kernels.assign(g_kernel_dispatches.begin(), g_kernel_dispatches.end());
      }
      std::sort(kernels.begin(), kernels.end(), [](const auto& left, const auto& right) {
        return left.second > right.second;
      });
      for (const auto& kernel : kernels)
        std::fprintf(stderr,
                     "CT2 MPS kernel: name=%s dispatches=%llu\n",
                     kernel.first.c_str(),
                     static_cast<unsigned long long>(kernel.second));
      std::vector<std::pair<std::string, uint64_t>> details;
      {
        std::lock_guard<std::mutex> lock(g_kernel_profile_mutex);
        details.assign(g_profile_details.begin(), g_profile_details.end());
      }
      std::sort(details.begin(), details.end(), [](const auto& left, const auto& right) {
        return left.second > right.second;
      });
      for (const auto& detail : details)
        std::fprintf(stderr,
                     "CT2 MPS detail: %s calls=%llu\n",
                     detail.first.c_str(),
                     static_cast<unsigned long long>(detail.second));
    }

    // The failure of the command buffers submitted by one stream. A completion
    // handler runs on a Metal thread, possibly after the thread that owns the
    // stream has exited, so the handlers hold a reference to this object and
    // never to the stream. The error belongs to the stream that submitted the
    // failed command buffer: only that stream's next synchronize() or
    // command_buffer() throws it, and it is thrown once.
    class CommandErrors {
    public:
      // Keeps the first error until it is taken.
      void record(const std::string& message) {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_message.empty())
          _message = message.empty() ? "MPS command buffer failed" : message;
      }

      std::string take() {
        std::lock_guard<std::mutex> lock(_mutex);
        _logged = false;
        std::string message;
        message.swap(_message);
        return message;
      }

      void throw_if_pending() {
        std::string message = take();
        if (!message.empty())
          throw std::runtime_error(message);
      }

      bool pending() const {
        std::lock_guard<std::mutex> lock(_mutex);
        return !_message.empty();
      }

      // Returns the pending error if no warning was logged for it yet, and
      // remembers that one is about to be. Used by callers that keep the error
      // for the stream but must tell somebody about it.
      std::string claim_for_log() {
        std::lock_guard<std::mutex> lock(_mutex);
        if (_message.empty() || _logged)
          return std::string();
        _logged = true;
        return _message;
      }

    private:
      mutable std::mutex _mutex;
      std::string _message;
      bool _logged = false;
    };

    static void record_command_buffer_error(CommandErrors& errors,
                                            std::atomic<bool>* reported,
                                            id<MTLCommandBuffer> command_buffer) {
      if (!command_buffer || [command_buffer status] != MTLCommandBufferStatusError)
        return;
      // The completion handler and the stream that waits for the command
      // buffer both get here. Only the first one records the failure, so it is
      // not raised again after it was thrown.
      if (reported && reported->exchange(true))
        return;

      std::string message = "MPS command buffer failed";
      if ([command_buffer label])
        message += " (" + std::string([[command_buffer label] UTF8String]) + ")";
      if ([command_buffer error] && [[command_buffer error] localizedDescription])
        message += ": " + std::string([[[command_buffer error] localizedDescription] UTF8String]);

      errors.record(message);
    }

    static void log_kept_error(const std::string& message) {
      ++g_kept_error_warnings;
      spdlog::warn("{} (not raised here: the next operation on the stream that "
                   "submitted it will raise it)", message);
    }

    static void ensure_initialized() {
      static std::once_flag once;
      std::call_once(once, []() {
        g_device = MTLCreateSystemDefaultDevice();
        if (g_device) {
          g_queue = [g_device
            newCommandQueueWithMaxCommandBufferCount:max_inflight_command_buffers()];
          if (profile_enabled())
            std::atexit(print_profile);
        }
      });
    }

    class MPSStream;

    static std::mutex& stream_registry_mutex() {
      // Thread-local streams can be destroyed during process teardown. Keep
      // the registry alive until the process exits, just like the in-flight
      // resource registries above.
      static std::mutex* mutex = new std::mutex;
      return *mutex;
    }

    static std::unordered_set<MPSStream*>& stream_registry() {
      static auto* streams = new std::unordered_set<MPSStream*>;
      return *streams;
    }

    class MPSStream {
    public:
      MPSStream() {
        std::lock_guard<std::mutex> lock(stream_registry_mutex());
        stream_registry().insert(this);
      }

      ~MPSStream() {
        // Holding the registry lock keeps this object alive while a concurrent
        // device-wide synchronization walks all thread-local streams. If that
        // synchronization reached this stream first, the second wait below is
        // a no-op.
        std::lock_guard<std::mutex> lock(stream_registry_mutex());
        // A worker thread can finish with pending asynchronous work. Wait here
        // so completion handlers cannot outlive process-wide Metal state during
        // thread or process teardown. This is not on the inference hot path.
        try {
          synchronize();
        } catch (...) {
        }
        if (_last_submitted)
          [_last_submitted release];
        stream_registry().erase(this);
      }

      void lock() {
        _mutex.lock();
      }

      void unlock() {
        _mutex.unlock();
      }

      id<MTLCommandBuffer> command_buffer() {
        _errors->throw_if_pending();
        if (!_command_buffer) {
          ensure_initialized();
          if (!g_queue)
            throw std::runtime_error("MPS command queue not available");
          // CTranslate2 workers are plain C++ threads and do not have Cocoa's
          // run-loop autorelease pool. Retain the command buffer explicitly,
          // then drain only the temporary factory ownership immediately. A
          // pool spanning the whole inference kept thousands of completed
          // command buffers alive until the first host read and could exhaust
          // unified memory during a cold Whisper encoder.
          @autoreleasepool {
            _command_buffer = [[g_queue commandBuffer] retain];
          }
          if (!_command_buffer)
            throw std::runtime_error("MPS command buffer creation failed");
          if (profile_enabled())
            ++g_profile.command_buffers_created;
        }
        return _command_buffer;
      }

      id<MTLComputeCommandEncoder> compute_encoder() {
        if (_blit_encoder)
          end_blit_encoder();
        if (!_compute_encoder) {
          @autoreleasepool {
            _compute_encoder = [[command_buffer() computeCommandEncoder] retain];
          }
          if (!_compute_encoder)
            throw std::runtime_error("MPS compute encoder creation failed");
        }
        return _compute_encoder;
      }

      id<MTLBlitCommandEncoder> blit_encoder() {
        if (_compute_encoder)
          end_compute_encoder();
        if (!_blit_encoder) {
          @autoreleasepool {
            _blit_encoder = [[command_buffer() blitCommandEncoder] retain];
          }
          if (!_blit_encoder)
            throw std::runtime_error("MPS blit encoder creation failed");
        }
        return _blit_encoder;
      }

      void end_compute_encoder() {
        if (_compute_encoder) {
          [_compute_encoder endEncoding];
          [_compute_encoder release];
          _compute_encoder = nil;
        }
      }

      void end_blit_encoder() {
        if (_blit_encoder) {
          [_blit_encoder endEncoding];
          [_blit_encoder release];
          _blit_encoder = nil;
        }
      }

      void end_active_encoder() {
        end_compute_encoder();
        end_blit_encoder();
      }

      void record_operation(bool compute) {
        if (compute)
          ++_compute_operations;
        else
          ++_blit_operations;
        const uint64_t limit = compute ? max_compute_operations() : max_blit_operations();
        const uint64_t count = compute ? _compute_operations : _blit_operations;
        if (limit != 0 && count >= limit)
          flush();
      }

      void record_buffer(void* buffer) {
        if (buffer && _active_buffers.insert(buffer).second) {
          // StorageView temporaries may be destroyed before this command
          // buffer is committed. Metal command encoding alone does not give
          // the registry ownership, so retain each resource until the GPU
          // completion handler has run.
          CFRetain(static_cast<CFTypeRef>(buffer));
          std::lock_guard<std::mutex> lock(inflight_mutex());
          ++globally_active_buffers()[buffer];
        }
      }

      bool has_active_buffer(void* buffer) const {
        std::lock_guard<std::recursive_mutex> lock(_mutex);
        return _active_buffers.find(buffer) != _active_buffers.end();
      }

      void flush() {
        std::lock_guard<std::recursive_mutex> lock(_mutex);
        end_active_encoder();
        if (!_command_buffer)
          return;
        id<MTLCommandBuffer> submitted = _command_buffer;
        _command_buffer = nil;
        _compute_operations = 0;
        _blit_operations = 0;
        auto resources = mark_inflight(_active_buffers);
        if (_last_submitted)
          [_last_submitted release];
        _last_submitted = submitted;
        // The handler gets the error state of this stream, not the stream: the
        // thread can exit before the command buffer completes.
        auto errors = _errors;
        auto reported = std::make_shared<std::atomic<bool>>(false);
        _last_submitted_reported = reported;
        [submitted addCompletedHandler:^(id<MTLCommandBuffer> completed_buffer) {
          @autoreleasepool {
            record_command_buffer_error(*errors, reported.get(), completed_buffer);
            if (profile_enabled()
                && completed_buffer.GPUStartTime > 0
                && completed_buffer.GPUEndTime >= completed_buffer.GPUStartTime) {
              const double duration = completed_buffer.GPUEndTime - completed_buffer.GPUStartTime;
              g_profile.gpu_time_ns.fetch_add(static_cast<uint64_t>(duration * 1.0e9));
            }
            unmark_inflight(resources);
          }
        }];
        [submitted commit];
        if (profile_enabled())
          ++g_profile.command_buffers_committed;
      }

      // Commits and waits for everything this stream submitted, and records
      // the failure of the last command buffer (its completion handler can
      // run later). The recorded error is not thrown here.
      void wait_for_submitted() {
        std::lock_guard<std::recursive_mutex> lock(_mutex);
        end_active_encoder();
        id<MTLCommandBuffer> submitted = _command_buffer;
        std::shared_ptr<std::vector<void*>> resources;
        std::shared_ptr<std::atomic<bool>> reported;
        if (submitted) {
          _command_buffer = nil;
          _compute_operations = 0;
          _blit_operations = 0;
          resources = mark_inflight(_active_buffers);
          if (_last_submitted) {
            [_last_submitted release];
            _last_submitted = nil;
          }
          _last_submitted_reported.reset();
          [submitted commit];
          if (profile_enabled())
            ++g_profile.command_buffers_committed;
        } else {
          submitted = _last_submitted;
          _last_submitted = nil;
          reported = std::move(_last_submitted_reported);
        }
        if (!submitted)
          return;
        if (profile_enabled())
          ++g_profile.synchronizations;
        [submitted waitUntilCompleted];
        if (resources)
          unmark_inflight(resources);
        record_command_buffer_error(*_errors, reported.get(), submitted);
        [submitted release];
      }

      // Waits and throws the error of a failed command buffer of this stream,
      // if there is one that was not thrown yet.
      void synchronize() {
        wait_for_submitted();
        _errors->throw_if_pending();
      }

      // Waits like synchronize() but never throws. A failure is kept on the
      // stream, so that its next real operation raises it. Returns the failure
      // if it is new, for the caller to log once.
      std::string wait_without_throwing() {
        try {
          wait_for_submitted();
        } catch (const std::exception& error) {
          _errors->record(error.what());
        } catch (...) {
          _errors->record("MPS synchronization failed");
        }
        return _errors->claim_for_log();
      }

      const std::shared_ptr<CommandErrors>& errors() const {
        return _errors;
      }

    private:
      // Encoding entry points reuse one another (for example batched GEMM can
      // call GEMM), so nested StreamGuards on the owning thread are expected.
      mutable std::recursive_mutex _mutex;
      id<MTLCommandBuffer> _command_buffer = nil;
      id<MTLCommandBuffer> _last_submitted = nil;
      std::shared_ptr<std::atomic<bool>> _last_submitted_reported;
      std::shared_ptr<CommandErrors> _errors = std::make_shared<CommandErrors>();
      id<MTLComputeCommandEncoder> _compute_encoder = nil;
      id<MTLBlitCommandEncoder> _blit_encoder = nil;
      uint64_t _compute_operations = 0;
      uint64_t _blit_operations = 0;
      std::unordered_set<void*> _active_buffers;
    };

    static MPSStream& current_stream() {
      static thread_local MPSStream stream;
      return stream;
    }

    StreamGuard::StreamGuard()
      : _stream(&current_stream()) {
      static_cast<MPSStream*>(_stream)->lock();
    }

    StreamGuard::~StreamGuard() {
      static_cast<MPSStream*>(_stream)->unlock();
    }

    void synchronize_all() {
      if (!has_mps())
        return;

      std::exception_ptr first_error;
      std::string command_error;
      {
        // Device synchronization is an external execution barrier. Keeping
        // the registry locked prevents a worker stream from being destroyed,
        // or a new stream from beginning work, while the barrier is draining
        // all streams that existed when it started.
        std::lock_guard<std::mutex> lock(stream_registry_mutex());
        for (MPSStream* stream : stream_registry()) {
          try {
            stream->wait_for_submitted();
          } catch (...) {
            if (!first_error)
              first_error = std::current_exception();
          }
        }
        // Report the error of one stream that has one. Taking it clears it, so
        // it is not reported again here or by the stream that owns it; errors
        // of other streams stay with their owners.
        if (!first_error) {
          for (MPSStream* stream : stream_registry()) {
            command_error = stream->errors()->take();
            if (!command_error.empty())
              break;
          }
        }
      }
      if (first_error)
        std::rethrow_exception(first_error);
      if (!command_error.empty())
        throw std::runtime_error(command_error);
    }

    void synchronize_all_nothrow() noexcept {
      try {
        if (!has_mps())
          return;

        std::vector<std::string> failures;
        {
          std::lock_guard<std::mutex> lock(stream_registry_mutex());
          for (MPSStream* stream : stream_registry()) {
            std::string failure = stream->wait_without_throwing();
            if (!failure.empty())
              failures.emplace_back(std::move(failure));
          }
        }
        for (const std::string& failure : failures)
          log_kept_error(failure);
      } catch (...) {
      }
    }

    bool has_mps() {
      ensure_initialized();
      return g_device != nil;
    }

    int get_device_count() {
      if (!has_mps())
        return 0;
      return 1;
    }

    int get_device_index() {
      return g_device_index;
    }

    void set_device_index(int index) {
      if (index != 0)
        THROW_INVALID_ARGUMENT("MPS device index must be 0 (single device only)");
      g_device_index = index;
    }

    void flush() {
      if (!has_mps())
        return;
      current_stream().flush();
    }

    void synchronize(const char* reason, size_t bytes) {
      if (!has_mps())
        return;
      if (env_enabled("CT2_MPS_LOG_SYNC"))
        std::fprintf(stderr,
                     "CT2 MPS synchronize reason=%s bytes=%zu\n",
                     reason ? reason : "explicit",
                     bytes);
      current_stream().synchronize();
    }

    void synchronize_nothrow() noexcept {
      try {
        if (!has_mps())
          return;
        const std::string failure = current_stream().wait_without_throwing();
        if (!failure.empty())
          log_kept_error(failure);
      } catch (...) {
      }
    }

    void* allocate_buffer(size_t size) {
      if (!has_mps())
        throw std::runtime_error("MPS device not available");

      id<MTLBuffer> buf = [g_device newBufferWithLength:size
                                               options:MTLResourceStorageModeShared];
      if (!buf)
        throw std::runtime_error("MPS buffer allocation failed");
      if (profile_enabled()) {
        ++g_profile.allocations;
        g_profile.allocated_bytes.fetch_add(size);
      }
      {
        std::lock_guard<std::mutex> lock(g_buffers_mutex);
        g_buffers[reinterpret_cast<uintptr_t>([buf contents])] = BufferInfo{buf, size};
      }
      return (__bridge void*)buf;
    }

    static void destroy_buffer(void* ptr) {
      id<MTLBuffer> buf = (__bridge id<MTLBuffer>)ptr;
      invalidate_packed_weight_cache(ptr);
      {
        std::lock_guard<std::mutex> lock(g_buffers_mutex);
        g_buffers.erase(reinterpret_cast<uintptr_t>([buf contents]));
      }
#if __has_feature(objc_arc)
      (void)CFBridgingRelease(ptr);
#else
      [buf release];
#endif
      (void)buf;
    }

    void free_buffer(void* ptr) {
      if (!ptr)
        return;

      if (g_buffer_release_scope) {
        // Keep the allocator's ownership reference, not only the GPU's use
        // reference. A new allocation cannot alias these bytes in this scope.
        g_buffer_release_scope->_buffers.push_back(ptr);
        return;
      }

      const bool active_on_current_stream = current_stream().has_active_buffer(ptr);
      bool defer = false;
      {
        std::lock_guard<std::mutex> lock(inflight_mutex());
        // Register the pending free under the same mutex used by stream
        // submission and completion. Previously this function flushed first;
        // a fast command buffer could complete before the pending marker was
        // inserted, leaking the MTLBuffer and its registry entry forever.
        // The global active map also makes cross-thread StorageView destruction
        // safe without forcing a command-buffer commit for every temporary.
        defer = globally_active_buffers().find(ptr) != globally_active_buffers().end()
                || inflight_buffers().find(ptr) != inflight_buffers().end();
        if (defer)
          pending_buffer_frees().insert(ptr);
      }
      // Some CTranslate2 paths recycle shared-memory views at StorageView
      // lifetime boundaries. Retaining the MTLBuffer prevents destruction but
      // does not prevent a CPU-visible alias from being reused. Commit before
      // releasing an active allocation so later work cannot race that reuse.
      if (active_on_current_stream)
        current_stream().flush();
      if (!defer)
        destroy_buffer(ptr);
    }

    void* get_command_queue() {
      if (!has_mps())
        return nullptr;
      return (__bridge void*)g_queue;
    }

    void* get_device() {
      if (!has_mps())
        return nullptr;
      return (__bridge void*)g_device;
    }

    static void* lookup_buffer(const void* ptr,
                               size_t size,
                               size_t* offset,
                               bool record_use) {
      if (!ptr)
        return nullptr;

      const auto address = reinterpret_cast<uintptr_t>(ptr);
      if (size > std::numeric_limits<uintptr_t>::max() - address)
        return nullptr;
      const auto requested_end = address + size;
      if (profile_enabled())
        ++g_profile.buffer_lookups;
      std::lock_guard<std::mutex> lock(g_buffers_mutex);
      auto it = g_buffers.upper_bound(address);
      if (it == g_buffers.begin())
        return nullptr;
      --it;
      if (profile_enabled())
        ++g_profile.buffer_lookup_comparisons;
      const uintptr_t base = it->first;
      if (it->second.size > std::numeric_limits<uintptr_t>::max() - base)
        return nullptr;
      const uintptr_t allocation_end = base + it->second.size;
      if (address >= base && requested_end <= allocation_end) {
        if (offset)
          *offset = static_cast<size_t>(address - base);
        void* buffer = (__bridge void*)it->second.buffer;
        if (record_use)
          current_stream().record_buffer(buffer);
        return buffer;
      }
      return nullptr;
    }

    void* get_buffer(const void* ptr, size_t size, size_t* offset) {
      return lookup_buffer(ptr, size, offset, false);
    }

    void* get_buffer_for_use(const void* ptr, size_t size, size_t* offset) {
      return lookup_buffer(ptr, size, offset, true);
    }

    void record_metal_buffer_use(void* metal_buffer) {
      current_stream().record_buffer(metal_buffer);
    }

    void record_metal_object_use(void* metal_object) {
      current_stream().record_buffer(metal_object);
    }

    bool buffer_in_use(const void* ptr, size_t size) {
      size_t offset = 0;
      void* buffer = get_buffer(ptr, size, &offset);
      if (!buffer)
        return false;
      if (current_stream().has_active_buffer(buffer))
        return true;
      std::lock_guard<std::mutex> lock(inflight_mutex());
      const auto& buffers = inflight_buffers();
      return buffers.find(buffer) != buffers.end();
    }

    void* command_buffer() {
      return (__bridge void*)current_stream().command_buffer();
    }

    void* compute_encoder() {
      return (__bridge void*)current_stream().compute_encoder();
    }

    void* blit_encoder() {
      return (__bridge void*)current_stream().blit_encoder();
    }

    void end_compute_encoder() {
      current_stream().end_compute_encoder();
    }

    void end_blit_encoder() {
      current_stream().end_blit_encoder();
    }

    void end_active_encoder() {
      current_stream().end_active_encoder();
    }

    void record_compute_dispatch(const char* kernel_name) {
      if (profile_enabled()) {
        ++g_profile.compute_dispatches;
        std::lock_guard<std::mutex> lock(g_kernel_profile_mutex);
        ++g_kernel_dispatches[kernel_name ? kernel_name : "unknown"];
      }
      current_stream().record_operation(true);
    }

    void record_blit_operation() {
      if (profile_enabled())
        ++g_profile.blit_operations;
      current_stream().record_operation(false);
    }

    void record_copy_bytes(size_t bytes) {
      if (profile_enabled())
        g_profile.copied_bytes.fetch_add(bytes);
    }

    void record_profile_event(ProfileEvent event) {
      if (!profile_enabled())
        return;
      switch (event) {
      case ProfileEvent::Gemm:
        ++g_profile.gemms;
        break;
      case ProfileEvent::Gemv:
        ++g_profile.gemvs;
        break;
      case ProfileEvent::CpuFallback:
        ++g_profile.cpu_fallbacks;
        break;
      case ProfileEvent::TopKGpu:
        ++g_profile.topk_gpu_calls;
        break;
      case ProfileEvent::TopKCpu:
        ++g_profile.topk_cpu_calls;
        break;
      }
    }

    void record_profile_detail(const char* detail) {
      if (!profile_enabled() || !detail)
        return;
      std::lock_guard<std::mutex> lock(g_kernel_profile_mutex);
      ++g_profile_details[detail];
    }

    namespace testing {

      void StreamErrorProbe::record(const std::string& message) const {
        _errors->record(message);
      }

      bool StreamErrorProbe::pending() const {
        return _errors->pending();
      }

      StreamErrorProbe stream_error_probe() {
        StreamErrorProbe probe;
        probe._errors = current_stream().errors();
        return probe;
      }

      uint64_t kept_error_warnings() {
        return g_kept_error_warnings.load();
      }

    }

  }
}

#endif  // __APPLE__
