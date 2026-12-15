#include <gtest/gtest.h>

#include "ctranslate2/devices.h"

#ifdef CT2_WITH_TENSOR_PARALLEL
#include <cstdlib>
#include "ctranslate2/ops/nccl_ops.h"
#endif

using namespace ctranslate2;

TEST(DevicesTest, ExplicitCPU) {
  EXPECT_EQ(str_to_device("cpu"), Device::CPU);
  EXPECT_EQ(str_to_device("CPU"), Device::CPU);
}

#ifdef CT2_WITH_TENSOR_PARALLEL
TEST(DevicesTest, TensorParallelShutdown) {
  if (!std::getenv("CT2_TEST_TENSOR_PARALLEL_SHUTDOWN"))
    GTEST_SKIP() << "Requires the two-rank MPI launcher";
  ScopedMPISetter mpi;
  set_device_index(Device::CUDA, ScopedMPISetter::getLocalRank());
  StorageView value({1}, 1.f, Device::CUDA);
  ops::ReduceAll()(value, value);
  EXPECT_EQ(value.to(Device::CPU).to_vector<float>().at(0), 2.f);
  // The MPI launcher must also observe a clean exit after NCCL/CUDA teardown.
}
#endif

#ifdef CT2_WITH_MPS
TEST(DevicesTest, MPSIsExplicitOptIn) {
  EXPECT_EQ(str_to_device("auto"), Device::CPU);
  EXPECT_EQ(str_to_device("AUTO"), Device::CPU);
  EXPECT_EQ(str_to_device("mps"), Device::MPS);
  EXPECT_EQ(str_to_device("MPS"), Device::MPS);
}
#endif
