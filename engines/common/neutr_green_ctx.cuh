// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_green_ctx.cuh — Shared CUDA 13 Green Context SM Partitioner
// =============================================================================
// Dynamically loads CUDA Driver API Green Context symbols via
// `dlopen("libcuda.so.1")` + `dlsym` (`cuDeviceGet`, `cuDeviceGetDevResource`,
// `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`,
// `cuGreenCtxCreate`, `cuGreenCtxGetDevResource`, `cuGreenCtxStreamCreate`,
// `cuGreenCtxDestroy`) to provision a disjoint SM partition and lowest-priority
// non-blocking `codec_stream` for background lossless KV codec execution.
//
// Safely falls back to a lowest-priority non-blocking stream with
// `green_ctx_active = false` on ROCm/HIP (`STRATA_IS_HIP_AMD_ENABLED`),
// pre-CUDA-12.4/13 drivers, small GPUs, or any driver API failure.
//
// Teardown enforces strict CUDA Green Context ordering:
//   1. `cudaStreamDestroy(codec_stream)`
//   2. `cuGreenCtxDestroy(codec_ctx)`
//   3. `dlclose(dl_lib)`
// =============================================================================
#pragma once

#include "strata_arch_macros.h"

#include <cstdint>
#include <cstdio>

#if STRATA_IS_HIP_AMD_ENABLED
#  include <hip/hip_runtime.h>
#elif defined(__CUDACC__) || defined(STRATA_CUDA_ONLY) || (defined(__has_include) && __has_include(<cuda_runtime.h>))
#  define NEUTR_GREEN_CTX_HAS_CUDA_RT 1
#  include <cuda_runtime.h>
#  if !defined(_WIN32)
#    include <dlfcn.h>
#  endif
#  if defined(__has_include)
#    if __has_include(<cuda.h>)
#      include <cuda.h>
#      if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#        define NEUTR_GREEN_CTX_HAS_DRIVER_HDR 1
#      endif
#    endif
#  endif
#else
#  define NEUTR_GREEN_CTX_HAS_CUDA_RT 0
#endif

namespace neutr_green_ctx {

struct SmTopologyInfo {
  int32_t total_sms             = 0;
  int32_t min_sm_partition_size = 0;
  int32_t coscheduled_alignment = 0;
  bool    driver_has_green_ctx  = false;
};

struct CodecGreenCtx {
  bool           initialized         = false;
  bool           green_ctx_active    = false;
  bool           owns_stream         = false;
  bool           used_ignore_cosched = false;
  int32_t        device_id           = 0;
  int32_t        total_sms           = 0;
  int32_t        codec_sms           = 0;
  int32_t        primary_sms         = 0;
  SmTopologyInfo topo{};

#if STRATA_IS_HIP_AMD_ENABLED
  hipStream_t    codec_stream        = nullptr;
#elif defined(NEUTR_GREEN_CTX_HAS_CUDA_RT) && (NEUTR_GREEN_CTX_HAS_CUDA_RT != 0)
  cudaStream_t   codec_stream        = nullptr;
#else
  void*          codec_stream        = nullptr;
#endif

#if defined(NEUTR_GREEN_CTX_HAS_DRIVER_HDR) && !STRATA_IS_HIP_AMD_ENABLED && !defined(_WIN32)
  void*      dl_lib                               = nullptr;
  CUgreenCtx codec_ctx                            = nullptr;
  CUresult (*fn_ctx_destroy)(CUgreenCtx)          = nullptr;
#endif

  CodecGreenCtx() = default;
  CodecGreenCtx(const CodecGreenCtx&) = delete;
  CodecGreenCtx& operator=(const CodecGreenCtx&) = delete;
  CodecGreenCtx(CodecGreenCtx&&) = delete;
  CodecGreenCtx& operator=(CodecGreenCtx&&) = delete;

  ~CodecGreenCtx() { destroy(); }

  static SmTopologyInfo probe_topology(int dev_id = 0) {
    SmTopologyInfo info{};
#if STRATA_IS_HIP_AMD_ENABLED
    int sm_cnt = 0;
    if (hipDeviceGetAttribute(&sm_cnt, hipDeviceAttributeMultiprocessorCount, dev_id) == hipSuccess) {
      info.total_sms = static_cast<int32_t>(sm_cnt);
    }
#elif defined(NEUTR_GREEN_CTX_HAS_CUDA_RT) && (NEUTR_GREEN_CTX_HAS_CUDA_RT != 0)
    int sm_cnt = 0;
    if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess) {
      info.total_sms = static_cast<int32_t>(sm_cnt);
    }
#  if defined(NEUTR_GREEN_CTX_HAS_DRIVER_HDR) && !defined(_WIN32)
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
      prev_dev = -1;
      (void)cudaGetLastError();
    }
    if (prev_dev != dev_id) {
      (void)cudaSetDevice(dev_id);
    }
    (void)cudaFree(0);  // ensure primary context is initialized
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      lib = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
    }
    if (lib) {
      using fn_dev_get_t     = CUresult (*)(CUdevice*, int);
      using fn_get_res_t     = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
      using fn_split_sm_t    = CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*,
                                            CUdevResource*, unsigned int, unsigned int);
      using fn_gen_desc_t    = CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
      using fn_ctx_create_t  = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
      using fn_ctx_get_res_t = CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
      using fn_str_create_t  = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
      using fn_ctx_destroy_t = CUresult (*)(CUgreenCtx);

      auto fn_dev_get     = reinterpret_cast<fn_dev_get_t>(dlsym(lib, "cuDeviceGet"));
      auto fn_get_res     = reinterpret_cast<fn_get_res_t>(dlsym(lib, "cuDeviceGetDevResource"));
      auto fn_split_sm    = reinterpret_cast<fn_split_sm_t>(dlsym(lib, "cuDevSmResourceSplitByCount"));
      auto fn_gen_desc    = reinterpret_cast<fn_gen_desc_t>(dlsym(lib, "cuDevResourceGenerateDesc"));
      auto fn_ctx_create  = reinterpret_cast<fn_ctx_create_t>(dlsym(lib, "cuGreenCtxCreate"));
      auto fn_ctx_get_res = reinterpret_cast<fn_ctx_get_res_t>(dlsym(lib, "cuGreenCtxGetDevResource"));
      auto fn_str_create  = reinterpret_cast<fn_str_create_t>(dlsym(lib, "cuGreenCtxStreamCreate"));
      auto fn_ctx_destroy = reinterpret_cast<fn_ctx_destroy_t>(dlsym(lib, "cuGreenCtxDestroy"));

      if (fn_dev_get && fn_get_res && fn_split_sm && fn_gen_desc &&
          fn_ctx_create && fn_ctx_get_res && fn_str_create && fn_ctx_destroy) {
        CUdevice cu_dev = 0;
        CUdevResource full_sm{};
        if (fn_dev_get(&cu_dev, dev_id) == CUDA_SUCCESS &&
            fn_get_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
            full_sm.type == CU_DEV_RESOURCE_TYPE_SM) {
          info.driver_has_green_ctx  = true;
          info.total_sms             = static_cast<int32_t>(full_sm.sm.smCount);
          info.min_sm_partition_size = static_cast<int32_t>(full_sm.sm.minSmPartitionSize);
          info.coscheduled_alignment = static_cast<int32_t>(full_sm.sm.smCoscheduledAlignment);
        }
      }
      dlclose(lib);
    }
    if (prev_dev >= 0 && prev_dev != dev_id) {
      (void)cudaSetDevice(prev_dev);
    }
#  endif
#else
    (void)dev_id;
#endif
    return info;
  }

  // Provision a disjoint SM partition + lowest-priority non-blocking codec_stream
  // when `enable_green_ctx` is true and supported by the GPU/driver; otherwise
  // fall back cleanly to a lowest-priority non-blocking runtime stream.
  // Returns true whenever a usable `codec_stream` was created.
  bool init_codec_partition(int dev_id,
                            int req_codec_sms = 4,
                            bool enable_green_ctx = true,
                            bool ignore_cosched = false) {
    destroy();
    device_id = dev_id;
    topo      = probe_topology(dev_id);
    total_sms = topo.total_sms;

#if STRATA_IS_HIP_AMD_ENABLED
    (void)req_codec_sms;
    (void)enable_green_ctx;
    (void)ignore_cosched;
    if (hipSetDevice(dev_id) != hipSuccess) return false;
    int low_prio = 0;
    int high_prio = 0;
    hipError_t rc = hipDeviceGetStreamPriorityRange(&low_prio, &high_prio);
    if (rc == hipSuccess) {
      rc = hipStreamCreateWithPriority(&codec_stream, hipStreamNonBlocking, low_prio);
    }
    if (rc != hipSuccess) {
      rc = hipStreamCreateWithFlags(&codec_stream, hipStreamNonBlocking);
    }
    if (rc != hipSuccess || !codec_stream) {
      codec_stream = nullptr;
      return false;
    }
    owns_stream      = true;
    green_ctx_active = false;
    codec_sms        = 0;
    primary_sms      = total_sms;
    initialized      = true;
    return true;

#elif defined(NEUTR_GREEN_CTX_HAS_CUDA_RT) && (NEUTR_GREEN_CTX_HAS_CUDA_RT != 0)
    if (cudaSetDevice(dev_id) != cudaSuccess) return false;
    (void)cudaFree(0);  // ensure primary context is active

    int low_prio = 0;
    int high_prio = 0;
    const bool has_prio_range =
        (cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio) == cudaSuccess);

#  if defined(NEUTR_GREEN_CTX_HAS_DRIVER_HDR) && !defined(_WIN32)
    // Require at least 8 SMs before carving out a disjoint codec SM partition
    // so small GPUs never suffer primary-stream starvation.
    if (enable_green_ctx && topo.driver_has_green_ctx && topo.total_sms >= 8) {
      dl_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
      if (!dl_lib) {
        dl_lib = dlopen("libcuda.so", RTLD_NOW | RTLD_LOCAL);
      }
      if (dl_lib) {
        using fn_dev_get_t     = CUresult (*)(CUdevice*, int);
        using fn_get_res_t     = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
        using fn_split_sm_t    = CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*,
                                              CUdevResource*, unsigned int, unsigned int);
        using fn_gen_desc_t    = CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
        using fn_ctx_create_t  = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
        using fn_ctx_get_res_t = CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
        using fn_str_create_t  = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
        using fn_ctx_destroy_t = CUresult (*)(CUgreenCtx);

        auto fn_dev_get     = reinterpret_cast<fn_dev_get_t>(dlsym(dl_lib, "cuDeviceGet"));
        auto fn_get_res     = reinterpret_cast<fn_get_res_t>(dlsym(dl_lib, "cuDeviceGetDevResource"));
        auto fn_split_sm    = reinterpret_cast<fn_split_sm_t>(dlsym(dl_lib, "cuDevSmResourceSplitByCount"));
        auto fn_gen_desc    = reinterpret_cast<fn_gen_desc_t>(dlsym(dl_lib, "cuDevResourceGenerateDesc"));
        auto fn_ctx_create  = reinterpret_cast<fn_ctx_create_t>(dlsym(dl_lib, "cuGreenCtxCreate"));
        auto fn_ctx_get_res = reinterpret_cast<fn_ctx_get_res_t>(dlsym(dl_lib, "cuGreenCtxGetDevResource"));
        auto fn_str_create  = reinterpret_cast<fn_str_create_t>(dlsym(dl_lib, "cuGreenCtxStreamCreate"));
        fn_ctx_destroy      = reinterpret_cast<fn_ctx_destroy_t>(dlsym(dl_lib, "cuGreenCtxDestroy"));

        if (fn_dev_get && fn_get_res && fn_split_sm && fn_gen_desc &&
            fn_ctx_create && fn_ctx_get_res && fn_str_create && fn_ctx_destroy) {
          CUdevice cu_dev = 0;
          CUdevResource full_sm{};
          if (fn_dev_get(&cu_dev, dev_id) == CUDA_SUCCESS &&
              fn_get_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
              full_sm.type == CU_DEV_RESOURCE_TYPE_SM &&
              full_sm.sm.smCount >= 8u) {
            const unsigned int total = full_sm.sm.smCount;
            int clamped_req = req_codec_sms;
            if (clamped_req <= 0) {
              clamped_req = static_cast<int>(total / 8u);
              if (clamped_req < 2) clamped_req = 2;
              if (clamped_req > 8) clamped_req = 8;
            }
            if (clamped_req < 2) clamped_req = 2;
            const unsigned int max_codec = total / 2u;
            unsigned int want_codec = static_cast<unsigned int>(clamped_req);
            if (want_codec > max_codec) want_codec = max_codec;

            auto try_split = [&](unsigned int split_flags, CUdevResource& out_codec,
                                 CUdevResource& out_rem) -> bool {
              CUdevResource c_res{}, r_res{};
              unsigned int nb = 1u;
              if (fn_split_sm(&c_res, &nb, &full_sm, &r_res, split_flags, want_codec) == CUDA_SUCCESS &&
                  nb >= 1u &&
                  c_res.type == CU_DEV_RESOURCE_TYPE_SM && c_res.sm.smCount > 0u &&
                  r_res.type == CU_DEV_RESOURCE_TYPE_SM && r_res.sm.smCount >= 2u &&
                  c_res.sm.smCount < total) {
                out_codec = c_res;
                out_rem   = r_res;
                return true;
              }
              return false;
            };

            CUdevResource codec_res{}, rem_res{};
            unsigned int flags0 = ignore_cosched ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0u;
            bool split_ok = try_split(flags0, codec_res, rem_res);
            used_ignore_cosched = ignore_cosched;

            // If default coscheduled alignment cannot produce a tight small codec
            // partition (e.g. 4 SMs on a 48-SM GPU), retry with IGNORE_SM_COSCHEDULING.
            if (!ignore_cosched &&
                (!split_ok ||
                 (codec_res.sm.smCount > want_codec * 2u &&
                  want_codec < full_sm.sm.minSmPartitionSize))) {
              CUdevResource cf{}, rf{};
              if (try_split(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING, cf, rf)) {
                codec_res = cf;
                rem_res   = rf;
                split_ok  = true;
                used_ignore_cosched = true;
              }
            }

            if (split_ok) {
              CUdevResourceDesc desc_codec = nullptr;
              if (fn_gen_desc(&desc_codec, &codec_res, 1u) == CUDA_SUCCESS &&
                  fn_ctx_create(&codec_ctx, desc_codec, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
                CUstream s_codec = nullptr;
                const int stream_prio = has_prio_range ? low_prio : 0;
                if (fn_str_create(&s_codec, codec_ctx, CU_STREAM_NON_BLOCKING, stream_prio) == CUDA_SUCCESS &&
                    s_codec != nullptr) {
                  codec_stream = reinterpret_cast<cudaStream_t>(s_codec);
                  codec_sms    = static_cast<int32_t>(codec_res.sm.smCount);

                  CUdevResource q_codec{};
                  if (fn_ctx_get_res(codec_ctx, &q_codec, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
                      q_codec.type == CU_DEV_RESOURCE_TYPE_SM && q_codec.sm.smCount > 0u) {
                    codec_sms = static_cast<int32_t>(q_codec.sm.smCount);
                  }
                  total_sms        = static_cast<int32_t>(total);
                  primary_sms      = (total_sms > codec_sms) ? (total_sms - codec_sms) : 0;
                  owns_stream      = true;
                  green_ctx_active = true;
                  initialized      = true;
                  return true;
                }
                // Strict teardown order if stream creation failed.
                if (s_codec != nullptr) {
                  (void)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s_codec));
                }
                (void)fn_ctx_destroy(codec_ctx);
                codec_ctx = nullptr;
              }
            }
          }
        }
        dlclose(dl_lib);
        dl_lib         = nullptr;
        fn_ctx_destroy = nullptr;
      }
    }
#  else
    (void)req_codec_sms;
    (void)enable_green_ctx;
    (void)ignore_cosched;
#  endif

    // Safe fallback: lowest-priority non-blocking CUDA runtime stream.
    cudaError_t rc = cudaErrorUnknown;
    if (has_prio_range) {
      rc = cudaStreamCreateWithPriority(&codec_stream, cudaStreamNonBlocking, low_prio);
    }
    if (rc != cudaSuccess) {
      rc = cudaStreamCreateWithFlags(&codec_stream, cudaStreamNonBlocking);
    }
    if (rc != cudaSuccess || codec_stream == nullptr) {
      codec_stream = nullptr;
      return false;
    }
    owns_stream         = true;
    green_ctx_active    = false;
    codec_sms           = 0;
    primary_sms         = total_sms;
    used_ignore_cosched = false;
    initialized         = true;
    return true;

#else
    (void)req_codec_sms;
    (void)enable_green_ctx;
    (void)ignore_cosched;
    return false;
#endif
  }

  void destroy() {
    // Strict CUDA Green Context teardown order:
    //   1) Destroy codec_stream BEFORE cuGreenCtxDestroy(codec_ctx).
    if (owns_stream && codec_stream != nullptr) {
#if STRATA_IS_HIP_AMD_ENABLED
      (void)hipStreamDestroy(codec_stream);
#elif defined(NEUTR_GREEN_CTX_HAS_CUDA_RT) && (NEUTR_GREEN_CTX_HAS_CUDA_RT != 0)
      (void)cudaStreamDestroy(codec_stream);
#endif
      codec_stream = nullptr;
      owns_stream  = false;
    }

#if defined(NEUTR_GREEN_CTX_HAS_DRIVER_HDR) && !STRATA_IS_HIP_AMD_ENABLED && !defined(_WIN32)
    if (codec_ctx != nullptr) {
      if (fn_ctx_destroy != nullptr) {
        (void)fn_ctx_destroy(codec_ctx);
      }
      codec_ctx = nullptr;
    }
    if (dl_lib != nullptr) {
      dlclose(dl_lib);
      dl_lib = nullptr;
    }
    fn_ctx_destroy = nullptr;
#endif

    initialized         = false;
    green_ctx_active    = false;
    codec_sms           = 0;
    primary_sms         = 0;
    used_ignore_cosched = false;
  }
};

}  // namespace neutr_green_ctx
