enable_testing()

option(BUILD_GMOCK "" OFF)
option(INSTALL_GTEST "" OFF)
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../third_party/googletest ${CMAKE_CURRENT_BINARY_DIR}/googletest)

add_executable(ctranslate2_test
  allocator_test.cc
  attention_test.cc
  tiled_attention_test.cc
  cuda_tiled_attention_test.cc
  batching_test.cc
  decoding_test.cc
  devices_test.cc
  gated_delta_layer_test.cc
  moe_layer_test.cc
  drama3_serialization_test.cc
  drama_device_weights_test.cc
  drama3_model_test.cc
  drama3_mixed_precision_test.cc
  drama_attention_test.cc
  drama_block_test.cc
  drama_backbone_test.cc
  drama3_backbone_parity_test.cc
  drama3_attention_parity_test.cc
  drama_tower_test.cc
  fish_dac_test.cc
  fish_dac_parity_test.cc
  fish_dac_full_parity_test.cc
  fish_dac_codebooks_test.cc
  fish_dac_transformer_test.cc
  fish_dac_upsample_test.cc
  conv1d_dilation_test.cc
  cpu_allocator_test.cc
  layers_test.cc
  model_test.cc
  storage_view_test.cc
  ops_test.cc
  primitives_test.cc
  translator_test.cc
  test_utils.cc
  test.cc)
target_include_directories(ctranslate2_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../src
  )
if(WITH_CUDA)
  target_include_directories(ctranslate2_test BEFORE PRIVATE ${THRUST_INCLUDE_DIRS})
endif()
if(MSVC)
  target_compile_options(ctranslate2_test PRIVATE /utf-8)
  if(WITH_CUDA)
    # CUDA toolkit headers require the standard-conforming MSVC preprocessor.
    target_compile_options(ctranslate2_test PRIVATE /Zc:preprocessor)
  endif()
endif()

target_link_libraries(ctranslate2_test PRIVATE
  ${PROJECT_NAME}
  gtest_main
  )
if(WITH_RUY)
  # Tests include cpu/backend.h, which exposes the Ruy context declaration.
  target_link_libraries(ctranslate2_test PRIVATE ruy)
endif()

add_executable(benchmark_ops
  benchmark_ops.cc
  )
target_link_libraries(benchmark_ops PRIVATE
  ${PROJECT_NAME}
  )
if(NOT MSVC)
  target_compile_options(benchmark_ops PRIVATE -Wno-unused-result)
endif()

if(WITH_MPS)
  target_sources(ctranslate2_test PRIVATE mps_error_test.cc)

  add_executable(benchmark_mps
    benchmark_mps.cc
    )
  target_include_directories(benchmark_mps PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(benchmark_mps
    ${PROJECT_NAME}
    )
endif()

if(WITH_CUDA)
  target_link_libraries(benchmark_ops PRIVATE CUDA::cudart)
  find_package(Threads REQUIRED)
  add_executable(benchmark_cuda_attention benchmark_cuda_attention.cc)
  target_include_directories(benchmark_cuda_attention BEFORE PRIVATE ${THRUST_INCLUDE_DIRS})
  target_include_directories(benchmark_cuda_attention PRIVATE ${PROJECT_SOURCE_DIR}/src)
  target_link_libraries(benchmark_cuda_attention PRIVATE ${PROJECT_NAME} CUDA::cudart CUDA::cublas Threads::Threads)

elseif(WITH_HIP)
  enable_language(HIP)
  # attention_test includes cuda/utils.h, whose ROCm headers require HIP mode.
  set_source_files_properties(attention_test.cc PROPERTIES LANGUAGE HIP)
  list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH})
  link_directories(${ROCM_PATH}/lib)

  find_package(hiprand REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(rocprim REQUIRED)
  find_package(rocthrust REQUIRED)
  find_package(hipcub REQUIRED)

  add_compile_definitions(__HIP_PLATFORM_AMD__)
  add_compile_definitions(__HIP_PLATFORM_HCC__)
  target_include_directories(benchmark_ops PRIVATE ${CMAKE_SOURCE_DIR} ${CMAKE_SOURCE_DIR}/include ${ROCM_PATH}/include /include)
  target_link_libraries(benchmark_ops PRIVATE hiprand roc::hipblas roc::rocprim roc::rocthrust hip::hipcub)

endif()
