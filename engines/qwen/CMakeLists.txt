# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Opt-in modular CMake build (3-TU split) for NeuTR Strata Qwen 3.8 / Qwen 4 CUDA backend.
# Defaults to QWEN_MODULAR_BUILD=ON (parallel 3-TU build: qwen_device_tu.cu, qwen_loader_io.cu,
# qwen_runtime.cu). Invoke out-of-tree, e.g.:
#   cmake -S engines/qwen -B build/qwen -G Ninja \
#     -DCMAKE_CUDA_ARCHITECTURES="sm_120a" -DQWEN_MODULAR_BUILD=ON
#   cmake --build build/qwen
#
# Desktop-only allowlist: 86 (RTX 3090), 89 (RTX 4090), 120a (RTX 5090), 121a (DGX Spark GB10).
# Non-desktop/datacenter architectures (e.g. 90a, 100a, 103a) are refused at configure time.

cmake_minimum_required(VERSION 3.24)

# Validate desktop-only CUDA architecture list before enabling CUDA compiler checks.
set(_qwen_default_archs "121a")
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR "${CMAKE_CUDA_ARCHITECTURES}" STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "${_qwen_default_archs}" CACHE STRING
      "Desktop-only CUDA architectures (subset of 86;89;120a;121a)" FORCE)
endif()

set(_qwen_allowed_archs "86" "89" "120a" "121a")
set(_qwen_refused_dc_archs "90" "90a" "100" "100a" "103" "103a")
set(_qwen_raw_archs "${CMAKE_CUDA_ARCHITECTURES}")
if("${_qwen_raw_archs}" STREQUAL "all")
  set(_qwen_raw_archs "86;89;120a;121a")
endif()

set(_qwen_validated_archs "")
set(_qwen_has_blackwell_fp4 OFF)
foreach(_raw_a IN LISTS _qwen_raw_archs)
  string(STRIP "${_raw_a}" _a)
  if("${_a}" STREQUAL "")
    continue()
  endif()
  string(REGEX REPLACE "^(sm_|compute_)" "" _suffix "${_a}")
  if(_suffix IN_LIST _qwen_refused_dc_archs)
    message(FATAL_ERROR
      "[qwen/CMakeLists] Refusing datacenter architecture '${_raw_a}'. "
      "This desktop-only repository allows only: 86;89;120a;121a.")
  elseif("${_suffix}" STREQUAL "120" OR "${_suffix}" STREQUAL "121")
    message(FATAL_ERROR
      "[qwen/CMakeLists] Bare '${_raw_a}' disables arch-accelerated PTX (mxf4nvf4). "
      "Use '${_suffix}a' instead.")
  elseif("${_suffix}" STREQUAL "86a" OR "${_suffix}" STREQUAL "89a")
    string(REGEX REPLACE "a$" "" _bare "${_suffix}")
    message(FATAL_ERROR
      "[qwen/CMakeLists] '${_raw_a}' is not a valid target; use bare '${_bare}' instead.")
  elseif(NOT _suffix IN_LIST _qwen_allowed_archs)
    message(FATAL_ERROR
      "[qwen/CMakeLists] Unsupported CUDA architecture '${_raw_a}'. "
      "Allowed desktop targets: 86;89;120a;121a.")
  endif()
  list(APPEND _qwen_validated_archs "${_suffix}")
  if("${_suffix}" STREQUAL "120a" OR "${_suffix}" STREQUAL "121a")
    set(_qwen_has_blackwell_fp4 ON)
  endif()
endforeach()

list(REMOVE_DUPLICATES _qwen_validated_archs)
if(NOT _qwen_validated_archs)
  message(FATAL_ERROR "[qwen/CMakeLists] Empty validated CUDA architecture list.")
endif()

# Normalize CMAKE_CUDA_ARCHITECTURES (with sm_/compute_ stripped) before enabling CUDA
# compiler checks so invocations like -DCMAKE_CUDA_ARCHITECTURES=sm_120a work cleanly.
set(CMAKE_CUDA_ARCHITECTURES "${_qwen_validated_archs}" CACHE STRING
    "Normalized desktop-only CUDA architectures (subset of 86;89;120a;121a)" FORCE)

project(strata_qwen38_cuda LANGUAGES CXX CUDA)

option(QWEN_MODULAR_BUILD
  "Build libstrata_qwen38_cuda.so from parallel TUs (qwen_device_tu.cu, qwen_loader_io.cu, qwen_runtime.cu) instead of unity shim"
  ON)
option(QWEN_ENABLE_CCACHE
  "Use ccache as CXX/CUDA compiler launcher when discovered on PATH"
  ON)
option(QWEN_WITH_HIP_SOURCES
  "Include STRATA_HIP_AMD hip/ sources (always OFF for NVIDIA CUDA builds)"
  OFF)

if(QWEN_WITH_HIP_SOURCES)
  message(FATAL_ERROR
    "[qwen/CMakeLists] QWEN_WITH_HIP_SOURCES is not supported in this CUDA CMake skeleton; "
    "use engines/qwen/build_hip.sh for gfx1151 ROCm/HIP builds.")
endif()

if(QWEN_ENABLE_CCACHE)
  find_program(CCACHE_PROGRAM ccache)
  if(CCACHE_PROGRAM)
    message(STATUS "[qwen/CMakeLists] Enabling ccache: ${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
  else()
    message(STATUS "[qwen/CMakeLists] ccache not found; continuing without launcher cache")
  endif()
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

set(QWEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
set(COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../common")
set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")

# Build explicit -gencode flags wrapped cleanly for generator expressions so
# CMake never strips the 'a' suffix from 120a/121a or mis-quotes flag lists.
set(_qwen_cuda_opts "$<$<COMPILE_LANGUAGE:CUDA>:-O3>" "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fPIC,-pthread>")
foreach(_arch IN LISTS _qwen_validated_archs)
  list(APPEND _qwen_cuda_opts "$<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_${_arch},code=sm_${_arch}>")
endforeach()

# Never pass -DSTRATA_HAS_BLACKWELL_FP4=0 (feature macros are defined ONLY when enabled).
set(_qwen_fp4_defs "")
if(_qwen_has_blackwell_fp4)
  list(APPEND _qwen_fp4_defs STRATA_HAS_BLACKWELL_FP4=1)
endif()

if(QWEN_MODULAR_BUILD)
  # Parallel 3-TU modular build:
  #   - qwen_device_tu.cu : single device-module owner (aggregates the 6 GPU domain files;
  #                         hip/ excluded on NVIDIA) so engines/common/ headers that
  #                         currently define non-inline __global__/__device__/__constant__
  #                         symbols (ggml_quant_kernels.cuh, neutr_splines.cuh c_spline_meta,
  #                         neutr_dist_comm.cuh) are instantiated ONCE with zero -rdc=true
  #                         inlining/register-spill regressions.
  #   - qwen_loader_io.cu : standalone pure-host TU (io_uring PLE reader + caches).
  #   - qwen_runtime.cu   : standalone pure-host C ABI TU (121 extern "C" exports).
  set(QWEN_MODULAR_TUS
    "${QWEN_DIR}/qwen_device_tu.cu"
    "${QWEN_DIR}/qwen_loader_io.cu"
    "${QWEN_DIR}/qwen_runtime.cu"
    "${COMMON_DIR}/neutr_lossless_kv_codec_gpu.cu"
  )
  set(_qwen_missing_tus "")
  foreach(_tu IN LISTS QWEN_MODULAR_TUS)
    if(NOT EXISTS "${_tu}")
      list(APPEND _qwen_missing_tus "${_tu}")
    endif()
  endforeach()
  if(_qwen_missing_tus)
    message(FATAL_ERROR
      "[qwen/CMakeLists] QWEN_MODULAR_BUILD=ON missing required TU(s):\n  ${_qwen_missing_tus}\n"
      "Use -DQWEN_MODULAR_BUILD=OFF for the unity compatibility shim.")
  endif()

  add_library(strata_qwen38_cuda SHARED ${QWEN_MODULAR_TUS})
  set_target_properties(strata_qwen38_cuda PROPERTIES
    OUTPUT_NAME "strata_qwen38_cuda"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES OFF
    POSITION_INDEPENDENT_CODE ON
  )
  set_source_files_properties("${QWEN_DIR}/qwen_device_tu.cu" PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcicc>;$<$<COMPILE_LANGUAGE:CUDA>:--Xopt=-inline-total-budget=50000000>"
  )
else()
  # Legacy unity-shim mode (compiles thin strata_qwen38_flash.cu aggregator + KV codec TU).
  add_library(strata_qwen38_cuda SHARED
    "${QWEN_DIR}/strata_qwen38_flash.cu"
    "${COMMON_DIR}/neutr_lossless_kv_codec_gpu.cu"
  )
  set_target_properties(strata_qwen38_cuda PROPERTIES
    OUTPUT_NAME "strata_qwen38_cuda"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED ON
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_ARCHITECTURES OFF
    POSITION_INDEPENDENT_CODE ON
  )
  set_source_files_properties("${QWEN_DIR}/strata_qwen38_flash.cu" PROPERTIES
    COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-Xcicc>;$<$<COMPILE_LANGUAGE:CUDA>:--Xopt=-inline-total-budget=50000000>"
  )
endif()

# Enforce strict IEEE-754 rounding on the standalone KV codec TU so user-supplied
# --use_fast_math cannot break bit-exact FP32/BF16 Schur complement parity.
set_source_files_properties("${COMMON_DIR}/neutr_lossless_kv_codec_gpu.cu" PROPERTIES
  COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:--ftz=false;--prec-div=true;--prec-sqrt=true;--fmad=true>"
)

target_include_directories(strata_qwen38_cuda PRIVATE "${QWEN_DIR}" "${COMMON_DIR}")
target_compile_definitions(strata_qwen38_cuda PRIVATE ${_qwen_fp4_defs} NEUTR_KV_CODEC_HAS_CUDA_TU=1)
target_compile_options(strata_qwen38_cuda PRIVATE ${_qwen_cuda_opts})
target_link_libraries(strata_qwen38_cuda PRIVATE
  CUDA::cudart
  "-Wl,--no-as-needed"
  CUDA::cublas
  CUDA::cublasLt
  "-Wl,--as-needed"
  Threads::Threads
  ${CMAKE_DL_LIBS}
)
set_target_properties(strata_qwen38_cuda PROPERTIES
  BUILD_RPATH "${CUDAToolkit_LIBRARY_DIR}"
  INSTALL_RPATH "${CUDAToolkit_LIBRARY_DIR}"
)

# Optional split-plan verification target (does not require CUDA build).
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND AND EXISTS "${REPO_ROOT}/tools/check_flash_split_plan.py")
  add_custom_target(check_flash_split_plan
    COMMAND "${Python3_EXECUTABLE}" "${REPO_ROOT}/tools/check_flash_split_plan.py"
    WORKING_DIRECTORY "${REPO_ROOT}"
    COMMENT "Verifying Qwen 3-TU / 14-file split plan in docs/ARCHITECTURE.md"
  )
endif()

message(STATUS "[qwen/CMakeLists] archs=${_qwen_validated_archs} blackwell_fp4=${_qwen_has_blackwell_fp4} modular=${QWEN_MODULAR_BUILD}")
