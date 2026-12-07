#include "ctranslate2/devices.h"

#ifdef CT2_WITH_CUDA
#  include "cuda/utils.h"
#  include "cuda/random.h"
#endif

#ifdef CT2_WITH_MPS
#  include "mps/utils.h"
#endif
#ifdef CT2_WITH_RUY
#  include "cpu/backend.h"
#endif
#ifdef _WIN32
#  include "cpu/parallel.h"
#endif

#ifdef CT2_WITH_TENSOR_PARALLEL
#  include <unistd.h>
#  include <cstdio>
#endif

#include "device_dispatch.h"

namespace ctranslate2 {

  Device str_to_device(const std::string& device) {
    if (device == "cuda" || device == "CUDA")
#ifdef CT2_WITH_CUDA
      return Device::CUDA;
#else
      throw std::invalid_argument("This CTranslate2 package was not compiled with CUDA support");
#endif
    if (device == "cpu" || device == "CPU")
      return Device::CPU;
    if (device == "mps" || device == "MPS")
#ifdef CT2_WITH_MPS
      return Device::MPS;
#else
      throw std::invalid_argument("This CTranslate2 package was not compiled with MPS support");
#endif
    if (device == "auto" || device == "AUTO") {
#ifdef CT2_WITH_CUDA
      if (cuda::has_gpu())
        return Device::CUDA;
#endif
      // MPS is experimental and remains an explicit opt-in backend.  In
      // particular, compiling with CT2_WITH_MPS must not change the behavior
      // of existing applications that use device="auto".
      return Device::CPU;
    }
    throw std::invalid_argument("unsupported device " + device);
  }

  std::string device_to_str(Device device) {
    switch (device) {
    case Device::CUDA:
      return "cuda";
    case Device::CPU:
      return "cpu";
    case Device::MPS:
      return "mps";
    }
    return "";
  }

  std::string device_to_str(Device device, int index) {
    return device_to_str(device) + ":" + std::to_string(index);
  }

  int get_device_count(Device device) {
    switch (device) {
    case Device::CUDA:
#ifdef CT2_WITH_CUDA
      return cuda::get_gpu_count();
#else
      return 0;
#endif
    case Device::CPU:
      return 1;
    case Device::MPS:
#ifdef CT2_WITH_MPS
      return mps::get_device_count();
#else
      return 0;
#endif
    }
    return 0;
  }

  template <Device D>
  int get_device_index();
  template <Device D>
  void set_device_index(int index);

  template<>
  int get_device_index<Device::CPU>() {
    return 0;
  }

  template<>
  void set_device_index<Device::CPU>(int index) {
    if (index != 0)
      throw std::invalid_argument("Invalid CPU device index: " + std::to_string(index));
  }

#ifdef CT2_WITH_CUDA
  template<>
  int get_device_index<Device::CUDA>() {
    int index = 0;
    CUDA_CHECK(cudaGetDevice(&index));
    return index;
  }

  template<>
  void set_device_index<Device::CUDA>(int index) {
    CUDA_CHECK(cudaSetDevice(index));
  }
#endif

#ifdef CT2_WITH_MPS
  template<>
  int get_device_index<Device::MPS>() {
    return mps::get_device_index();
  }

  template<>
  void set_device_index<Device::MPS>(int index) {
    mps::set_device_index(index);
  }
#endif

  int get_device_index(Device device) {
    int index = 0;
    DEVICE_DISPATCH(device, index = get_device_index<D>());
    return index;
  }

  void set_device_index(Device device, int index) {
    DEVICE_DISPATCH(device, set_device_index<D>(index));
  }

  void synchronize_device(Device device, int index) {
#ifdef CT2_WITH_CUDA
    if (device == Device::CUDA) {
      const ScopedDeviceSetter scoped_device_setter(device, index);
      cudaDeviceSynchronize();
    }
#endif
#ifdef CT2_WITH_MPS
    if (device == Device::MPS) {
      const ScopedDeviceSetter scoped_device_setter(device, index);
      // Called from ~Model, which cannot throw: a failed command buffer is
      // logged and stays on the stream that submitted it.
      mps::synchronize_all_nothrow();
    }
#endif
#if !defined(CT2_WITH_CUDA) && !defined(CT2_WITH_MPS)
    (void)device;
    (void)index;
#endif
  }

  void synchronize_stream(Device device) {
#ifdef CT2_WITH_CUDA
    if (device == Device::CUDA) {
      cudaStreamSynchronize(cuda::get_cuda_stream());
    }
#endif
#ifdef CT2_WITH_MPS
    if (device == Device::MPS)
      mps::synchronize();
#endif
#if !defined(CT2_WITH_CUDA) && !defined(CT2_WITH_MPS)
    (void)device;
#endif
  }

  void synchronize_stream_nothrow(Device device) {
#ifdef CT2_WITH_MPS
    if (device == Device::MPS) {
      mps::synchronize_nothrow();
      return;
    }
#endif
    synchronize_stream(device);
  }

  void destroy_context(Device device) {
#ifdef CT2_WITH_CUDA
    if (device == Device::CUDA)
      cuda::free_curand_states();
#endif

#if defined(CT2_WITH_RUY) && defined(_WIN32)
    if (device == Device::CPU) {
      // Windows only. Release this worker thread's ruy::Context here (a normal
      // execution context) rather than at thread exit, where joining ruy's
      // internal threads deadlocks ThreadPool shutdown (ctranslate2-rs#64).
      // Other platforms rely on thread_local RAII — see cpu/backend.cc.
      cpu::clear_ruy_context();
    }
#endif
#if defined(_WIN32) && !defined(_OPENMP)
    // Same deadlock, for the thread pool used without OpenMP.
    cpu::clear_thread_pool();
#endif

    (void)device;
  }

  int my_rank = 0;
  int local_rank = 0;
  int n_ranks = 1;

  ScopedMPISetter::ScopedMPISetter() {
#ifdef CT2_WITH_TENSOR_PARALLEL
    // initializing MPI
    MPI_CHECK(MPI_Init(nullptr, nullptr));
    MPI_CHECK(MPI_Comm_rank(STUB_MPI_COMM_WORLD, &my_rank));
    MPI_CHECK(MPI_Comm_size(STUB_MPI_COMM_WORLD, &n_ranks));

    uint64_t hostHashs[n_ranks];
    char hostname[1024];
    getHostName(hostname, 1024);
    hostHashs[my_rank] = getHostHash(hostname);
    MPI_CHECK(MPI_Allgather(MPI_IN_PLACE, 0, STUB_MPI_DATATYPE_NULL,
                           hostHashs, sizeof(uint64_t), STUB_MPI_BYTE, STUB_MPI_COMM_WORLD));
    for (int p = 0; p < n_ranks; p++) {
      if (p == my_rank) {
        break;
      }
      if (hostHashs[p] == hostHashs[my_rank]) {
        local_rank++;
      }
    }
    atexit(finalize);
#endif
  }

  ScopedMPISetter::~ScopedMPISetter() = default;

#ifdef CT2_WITH_TENSOR_PARALLEL
  uint64_t ScopedMPISetter::getHostHash(const char *string) {
    // Based on DJB2, result = result * 33 + char
    uint64_t result = 5381;
    for (int c = 0; string[c] != '\0'; c++) {
      result = ((result << 5) + result) + string[c];
    }
    return result;
    }

  void ScopedMPISetter::getHostName(char *hostname, int maxlen) {
    gethostname(hostname, maxlen);
    for (int i = 0; i < maxlen; i++) {
      if (hostname[i] == '.') {
        hostname[i] = '\0';
        return;
      }
    }
  }

  ncclComm_t ScopedMPISetter::getNcclComm() {
    struct Comm {
      ncclComm_t handle = nullptr;
      int device = 0;

      ~Comm() noexcept {
        if (!handle)
          return;
        try {
          CUDA_CHECK(cudaSetDevice(device));
          CUDA_CHECK(cudaDeviceSynchronize());
          NCCL_CHECK(ncclCommFinalize(handle));
          NCCL_CHECK(ncclCommDestroy(handle));
        } catch (const std::exception& e) {
          std::fprintf(stderr, "CTranslate2: NCCL cleanup failed: %s\n", e.what());
        }
      }
    };
    // Thread-local destructors run before process-exit CUDA/MPI cleanup.
    static thread_local Comm comm;
    static thread_local ncclUniqueId id;

    if (!comm.handle) {
      int nRanks = ScopedMPISetter::getNRanks();
      int myRank = ScopedMPISetter::getCurRank();
      if (myRank == 0) {
          ncclGetUniqueId(&id);
      }
      MPI_CHECK(MPI_Bcast((void *) &id, sizeof(id), STUB_MPI_BYTE, 0, STUB_MPI_COMM_WORLD));
      CUDA_CHECK(cudaGetDevice(&comm.device));
      NCCL_CHECK(ncclCommInitRank(&comm.handle, nRanks, id, myRank));
    }
    return comm.handle;
  }
#endif

  void ScopedMPISetter::finalize() {
#ifdef CT2_WITH_TENSOR_PARALLEL
    MPI_CHECK(MPI_Finalize());
#endif
  }

  int ScopedMPISetter::getNRanks() {
    return n_ranks;
  }

  int ScopedMPISetter::getCurRank() {
    return my_rank;
  }

  int ScopedMPISetter::getLocalRank() {
    return local_rank;
  }
}
