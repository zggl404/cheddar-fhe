cmake_minimum_required(VERSION 3.24 FATAL_ERROR)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60 61 70 75 80 86 89 90)
endif()
project(cheddar LANGUAGES CUDA CXX)

# Using C++17 standard
set (CMAKE_CXX_STANDARD 17)
set (CMAKE_CUDA_STANDARD 17)
set (CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Automatically detect the CUDA architecture
#if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
#  message(STATUS "CMAKE_CUDA_ARCHITECTURES not defined, setting to native")
#  set (CMAKE_CUDA_ARCHITECTURES native CACHE STRING "Auto-detect CUDA architecture")
#endif()

# dependencies
find_package(CUDAToolkit 11.8 REQUIRED)

include(FetchContent)
option(BUILD_TESTS OFF)
set(CHEDDAR_RMM_INCLUDE_DIR "" CACHE PATH "Existing RMM 22.12 include directory; avoids dependency downloads")
if(CHEDDAR_RMM_INCLUDE_DIR)
  find_package(Threads REQUIRED)
  find_package(spdlog REQUIRED)
  add_library(rmm INTERFACE)
  target_include_directories(rmm INTERFACE "${CHEDDAR_RMM_INCLUDE_DIR}")
  target_link_libraries(rmm INTERFACE CUDA::cudart spdlog::spdlog_header_only Threads::Threads dl)
  set(rmm_SOURCE_DIR "${CHEDDAR_RMM_INCLUDE_DIR}")
else()
  FetchContent_Declare(
    rmm
    GIT_REPOSITORY https://github.com/rapidsai/rmm
    GIT_TAG        branch-22.12
    GIT_SHALLOW
  )
  FetchContent_MakeAvailable(rmm)
endif()
message(STATUS "RMM source dir: ${rmm_SOURCE_DIR}")

# options
option(ENABLE_EXTENSION "Enable extension sources" ON)
option(BUILD_UNITTEST "Build unit tests" ON)
option(USE_GMP "Use GMP instead of libtommath" OFF)
option(BUILD_RESNET_EXAMPLE "Build compiler-independent CIFAR ResNet runner" OFF)
option(BUILD_CNN_EXAMPLE "Build handwritten CNN runner and GPU primitive checks" OFF)
option(CHEDDAR_PLAINTEXT_REFERENCE "Compute plaintext network references and compare FHE outputs in inference runners" ON)
option(CHEDDAR_NVTX_TRACE "Build optional GPU activity annotations (CHEDDAR_GPU_TRACE=1)" OFF)
option(CHEDDAR_CUDA_EVENT_TRACE "Build optional stream event timing (CHEDDAR_CUDA_EVENT_TRACE=1)" OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# source files
set(CKKS_GPU_SOURCES
  # src/core/BigInt.cpp
  src/core/Container.cpp
  src/core/Context.cpp
  src/core/Execution.cpp
  src/core/DeviceVector.cpp
  src/core/Encode.cpp
  src/core/Encode.cu
  src/core/EvkMap.cpp
  src/core/EvkRequest.cpp
  src/core/MemoryPool.cpp
  src/core/MultiLevelCiphertext.cpp
  src/core/NPInfo.cpp
  src/core/ElementWise.cu
  src/core/ModSwitch.cu
  src/core/NTT.cu
  src/core/Parameter.cu
  src/UserInterface.cu
  src/KeyStore.cu
)
if(USE_GMP)
  list(APPEND CKKS_GPU_SOURCES src/core/BigInt_gmp.cpp)
else()
  list(APPEND CKKS_GPU_SOURCES src/core/BigInt_tommath.cpp)
endif()

if(ENABLE_EXTENSION)
  add_compile_definitions(ENABLE_EXTENSION)
  list(APPEND CKKS_GPU_SOURCES
    src/extension/BootContext.cpp
    src/extension/BootParameter.cpp
    src/extension/EvalMod.cpp
    src/extension/EvalPoly.cpp
    src/extension/EvalSpecialFFT.cpp
    src/extension/Hoist.cu
    src/extension/LinearTransform.cpp
    src/extension/StripedMatrix.cpp
    src/extension/ResNetOps.cpp
    src/extension/CnnOps.cpp
    src/extension/CnnDecomposed.cpp
  )
endif()

message(STATUS "CKKS_GPU_SOURCES: ${CKKS_GPU_SOURCES}")

# build library
add_library(cheddar SHARED ${CKKS_GPU_SOURCES})
if(CHEDDAR_CUDA_EVENT_TRACE)
  target_compile_definitions(cheddar PUBLIC CHEDDAR_CUDA_EVENT_TRACE)
endif()
if(CHEDDAR_NVTX_TRACE)
  find_path(CHEDDAR_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
  target_compile_definitions(cheddar PUBLIC CHEDDAR_NVTX_TRACE)
  target_include_directories(cheddar PUBLIC "${CHEDDAR_NVTX_INCLUDE_DIR}")
  target_link_libraries(cheddar PRIVATE ${CMAKE_DL_LIBS})
endif()

if(USE_GMP)
  find_library(GMP gmp REQUIRED)
  set(MATH_LIB gmp)
  target_compile_definitions(cheddar PUBLIC USE_GMP)
else()
  find_library(LIBTOMMATH tommath libtommath REQUIRED)
  set(MATH_LIB ${LIBTOMMATH})
endif()

target_link_libraries(cheddar
  PUBLIC CUDA::cudart rmm ${MATH_LIB}
)

target_include_directories(cheddar
  PUBLIC include
)

target_compile_options(cheddar PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:DEBUG>>:-O0>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RELWITHDEBINFO>>:-lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CONFIG:RELEASE>>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:DEBUG>>:-O0>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RELWITHDEBINFO>>:-lineinfo>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:RELEASE>>:-O3>
)

# subdirectories
if(BUILD_RESNET_EXAMPLE OR BUILD_CNN_EXAMPLE)
  if(NOT ENABLE_EXTENSION)
    message(FATAL_ERROR "ResNet requires ENABLE_EXTENSION=ON")
  endif()
  add_subdirectory(example)
endif()

if (BUILD_UNITTEST)
  message(STATUS "Building unit tests")
  add_subdirectory(unittest)
endif()
