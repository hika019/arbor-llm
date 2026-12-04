cmake_minimum_required(VERSION 3.25)
project(arbor_engine VERSION 0.1 LANGUAGES CXX)
find_package(CUDAToolkit REQUIRED)
# Compile the self-contained kernels without nvcc's executable/device-link
# probe. Runtime-only CUDA wheels provide shared cudart, not cudadevrt/static
# cudart, neither of which these kernels use.
set(ARBOR_CUDA_ARCH 89 CACHE STRING "CUDA SM architecture")
set(kernel_object "${CMAKE_CURRENT_BINARY_DIR}/kernels${CMAKE_CXX_OUTPUT_EXTENSION}")
add_custom_command(OUTPUT "${kernel_object}"
    COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -std=c++20 -O3
            --compiler-options=-fPIC -arch=sm_${ARBOR_CUDA_ARCH}
            -I${CMAKE_CURRENT_SOURCE_DIR}/include
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels.cu" -o "${kernel_object}"
    DEPENDS src/kernels.cu include/arbor/engine.hpp VERBATIM)
set_source_files_properties("${kernel_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)
add_library(arbor_engine STATIC "${kernel_object}" src/runtime.cpp)
target_include_directories(arbor_engine PUBLIC include)
target_compile_features(arbor_engine PUBLIC cxx_std_23)
set_target_properties(arbor_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(arbor_engine PUBLIC CUDA::cudart)
add_executable(arbor_engine_smoke tests/smoke.cpp)
target_link_libraries(arbor_engine_smoke PRIVATE arbor_engine)
enable_testing()
add_test(NAME native_clocks COMMAND arbor_engine_smoke)
