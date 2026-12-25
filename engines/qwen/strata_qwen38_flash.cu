// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Thin unity-build compatibility shim for NeuTR Strata Qwen 3.8 / Qwen 4.
//
// The former 42,757-line monolith has been decomposed into:
//   - qwen_flash_internal.cuh        (pure shared internal header; zero non-inline defs)
//   - qwen_loader_io.cu              (standalone pure-host io_uring/cache TU)
//   - qwen_runtime.cu                (standalone pure-host C ABI TU; 121 extern "C" exports)
//   - qwen_device_tu.cu              (single device-module owner TU; single c_spline_meta)
//   - qwen_loader.cu / qwen_dense_hc.cu / qwen_moe.cu / qwen_attn_gdn.cu /
//     qwen_lmhead.cu / qwen_devloop.cu / hip/qwen_rdna35_router.cuh
//   - qwen_engine_state.cuh / qwen_runtime_impl.cuh
//
// NVIDIA CUDA builds (engines/qwen/build_cuda.sh and CMake -DQWEN_MODULAR_BUILD=ON)
// compile qwen_device_tu.cu, qwen_loader_io.cu, and qwen_runtime.cu separately in parallel.
// AMD ROCm/HIP builds (engines/qwen/build_hip.sh) compile this single unity shim because
// engines/common/strata_gpu_compat.cuh currently defines 2 non-inline HIP __global__ kernels.

#define QWEN_FLASH_UNITY_BUILD 1
#include "qwen_device_tu.cu"
#include "qwen_loader_io.cu"
#include "qwen_runtime.cu"
