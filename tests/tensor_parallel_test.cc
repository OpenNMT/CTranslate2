#include <gtest/gtest.h>

#include "ctranslate2/layers/common.h"
#include "ctranslate2/models/model.h"

using namespace ctranslate2;

namespace {
  class DenseTestModel : public models::Model {
  public:
    DenseTestModel() {
      register_variable("dense/weight", StorageView({8, 32}, int8_t(1)));
      register_variable("dense/weight_scale", StorageView({8}, 1.f));
      set_compute_type(ComputeType::INT8_FLOAT16, Device::CUDA,
                       ScopedMPISetter::getLocalRank(), /*update_weight=*/false);
      set_device(Device::CUDA, ScopedMPISetter::getLocalRank());
    }

    std::unique_ptr<models::Model> clone() const override {
      return std::make_unique<DenseTestModel>(*this);
    }
  };
}

TEST(TensorParallelTest, QuantizedDensePackedInput) {
  ASSERT_EQ(ScopedMPISetter::getNRanks(), 2);
  const ScopedDeviceSetter device(Device::CUDA, ScopedMPISetter::getLocalRank());
  DenseTestModel model;
  layers::Dense dense(model, "dense", nullptr, /*is_layer_out=*/true);
  std::vector<float> values(6 * 32);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = (float(i % 17) - 8) * (ScopedMPISetter::getCurRank() + 1);

  StorageView reference(DataType::FLOAT16, Device::CUDA);
  const auto batched = StorageView({2, 3, 32}, values).to(DataType::FLOAT16).to(Device::CUDA);
  ASSERT_NO_THROW(dense(batched, reference));
  ASSERT_EQ(reference.shape(), (Shape{2, 3, 8}));
  reference.reshape({6, 8});
  const auto expected = reference.to(Device::CPU).to_float32();

  for (const Shape shape : {Shape{6, 32}, Shape{1, 6, 32}}) {
    auto input = StorageView({6, 32}, values).to(DataType::FLOAT16).to(Device::CUDA);
    input.reshape(shape);
    StorageView output(DataType::FLOAT16, Device::CUDA);
    ASSERT_NO_THROW(dense(input, output));
    EXPECT_EQ(input.shape(), shape);
    Shape output_shape = shape;
    output_shape.back() = 8;
    ASSERT_EQ(output.shape(), output_shape);
    const auto actual = output.to(Device::CPU).to_float32();
    for (dim_t i = 0; i < actual.size(); ++i)
      EXPECT_FLOAT_EQ(actual.data<float>()[i], expected.data<float>()[i]);
  }
}

// Run separately from the ordinary unit tests: mpirun -np 2 ./tensor_parallel_test
int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  const ScopedMPISetter mpi;
  return RUN_ALL_TESTS();
}
