cmake_minimum_required(VERSION 3.22)

# Locate nvcc when it is not on PATH (common with /usr/local/cuda installs).
if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  find_program(ALL_RETRIEVAL_NVCC NAMES nvcc
    HINTS ENV CUDA_HOME /usr/local/cuda /usr/local/cuda-12.8
    PATH_SUFFIXES bin)
  if(ALL_RETRIEVAL_NVCC)
    set(CMAKE_CUDA_COMPILER "${ALL_RETRIEVAL_NVCC}")
  endif()
endif()

project(all_retrieval LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Target GPU architectures. 86 = RTX 3090 (sm_86). Override with
#   CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89" pip install -e . --no-build-isolation
# or edit the value below.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)

# ---- PyTorch ----
execute_process(
  COMMAND "${Python_EXECUTABLE}" -I -c "import os, torch; print(os.path.dirname(torch.__file__))"
  OUTPUT_VARIABLE TORCH_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE TORCH_IMPORT_RESULT)
if(NOT TORCH_IMPORT_RESULT EQUAL 0 OR NOT TORCH_DIR)
  message(FATAL_ERROR "PyTorch not found for interpreter ${Python_EXECUTABLE}")
endif()

execute_process(
  COMMAND "${Python_EXECUTABLE}" -I -c "import torch; print(int(torch.compiled_with_cxx11_abi()))"
  OUTPUT_VARIABLE TORCH_CXX11_ABI
  OUTPUT_STRIP_TRAILING_WHITESPACE)

list(APPEND CMAKE_PREFIX_PATH "${TORCH_DIR}/share/cmake/Torch")
find_package(Torch REQUIRED)

message(STATUS "PyTorch dir:       ${TORCH_DIR}")
message(STATUS "PyTorch CXX11 ABI: ${TORCH_CXX11_ABI}")

# ---- pybind11 ----
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
  OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_QUIET)
if(PYBIND11_CMAKE_DIR)
  list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
endif()
find_package(pybind11 CONFIG REQUIRED)

# ---- Extension module ----
pybind11_add_module(_C MODULE
  csrc/bindings.cpp
  csrc/ops.cpp
  csrc/ops.cu
)

target_include_directories(_C PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
  ${TORCH_INCLUDE_DIRS}
)

target_link_libraries(_C PRIVATE
  ${TORCH_LIBRARIES}
  "${TORCH_DIR}/lib/libtorch_python.so"
)

target_compile_definitions(_C PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})

target_compile_options(_C PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:
    --expt-relaxed-constexpr
    -D__CUDA_NO_HALF_OPERATORS__
    -D__CUDA_NO_HALF_CONVERSIONS__
    -D__CUDA_NO_BFLOAT16_CONVERSIONS__
    -D__CUDA_NO_HALF2_OPERATORS__
  >
)

# scikit-build-core maps this into <site-packages>/all_retrieval/_C*.so
install(TARGETS _C LIBRARY DESTINATION all_retrieval RUNTIME DESTINATION all_retrieval)
