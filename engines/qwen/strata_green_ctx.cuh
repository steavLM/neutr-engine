#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// [Galaxy G1.3] CUDA 13.0 Green Contexts Hardware SM Partitioner for GB10
//
// Dynamically loads CUDA 13.0 Driver API (`cuDeviceGetDevResource`,
// `cuDevSmResourceSplitByCount`, `cuDevResourceGenerateDesc`, `cuGreenCtxCreate`,
// `cuGreenCtxStreamCreate`, `cuGreenCtxGetDevResource`, `cuGreenCtxDestroy`) via
// `dlopen("libcuda.so.1")` + `dlsym` (graceful fallback on older drivers!).
//
// Strictly lossless (0.0 KL — pure hardware SM spatial partitioning!).
// Opt-in gated via `STRATA_GREEN_CTX=1` (default OFF until live ablation!).
//   - Optional tuning env vars:
//       STRATA_GREEN_CTX_AUX_SMS=8          (requested auxiliary SMs, default 8 on 48-SM GB10)
//       STRATA_GREEN_CTX_IGNORE_COSCHED=0|1 (allow finer SM granularity via IGNORE_SM_COSCHEDULING)
//
// Partitions GB10's 48 SMs into e.g. 40-44 SMs (Target Verify primary stream) +
// 4-8 SMs (DFlash2 draft / KV-inject auxiliary stream) so the auxiliary kernel
// launches with ZERO head-of-line starvation while heavy MoE/GEMM kernels saturate
// the primary partition!
// =============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if !defined(_WIN32)
#include <dlfcn.h>
#endif

#if defined(__has_include)
#if __has_include(<cuda.h>)
#include <cuda.h>
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
#define STRATA_GALAXY_HAS_GREEN_CTX_HDR 1
#endif
#endif
#endif

namespace strata {
namespace green_ctx {

struct SmTopologyInfo {
  int32_t total_sms             = 0;
  int32_t min_sm_partition_size = 0;
  int32_t coscheduled_alignment = 0;
  bool    driver_has_green_ctx  = false;
};

struct GreenCtxPartitioner {
  bool           active          = false;
  bool           owns_streams    = false;
  int32_t        device_id       = 0;
  SmTopologyInfo topo{};
  int32_t        primary_sms     = 0;
  int32_t        aux_sms         = 0;
  bool           used_ignore_cosched = false;
  cudaStream_t   primary_stream  = nullptr;
  cudaStream_t   aux_stream      = nullptr;

#if defined(STRATA_GALAXY_HAS_GREEN_CTX_HDR) && !defined(_WIN32)
  void*      dl_lib      = nullptr;
  CUgreenCtx ctx_primary = nullptr;
  CUgreenCtx ctx_aux     = nullptr;
  CUresult (*fn_ctx_destroy)(CUgreenCtx)   = nullptr;
  CUresult (*fn_stream_destroy)(CUstream)  = nullptr;
#endif

  // Probe hardware SM partitioning granularity without creating contexts
  static SmTopologyInfo probe_topology(int dev_id = 0) {
    SmTopologyInfo info{};
    int sm_cnt = 0;
    if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess) {
      info.total_sms = sm_cnt;
    }
#if defined(STRATA_GALAXY_HAS_GREEN_CTX_HDR) && !defined(_WIN32)
    (void)cudaFree(0);  // ensure primary context is initialized
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return info;

    using fn_dev_get_t     = CUresult (*)(CUdevice*, int);
    using fn_get_res_t     = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
    using fn_split_sm_t    = CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
    using fn_gen_desc_t    = CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
    using fn_ctx_create_t  = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
    using fn_str_create_t  = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
    using fn_ctx_destroy_t = CUresult (*)(CUgreenCtx);

    auto fn_dev_get     = reinterpret_cast<fn_dev_get_t>(dlsym(lib, "cuDeviceGet"));
    auto fn_get_res     = reinterpret_cast<fn_get_res_t>(dlsym(lib, "cuDeviceGetDevResource"));
    auto fn_split_sm    = reinterpret_cast<fn_split_sm_t>(dlsym(lib, "cuDevSmResourceSplitByCount"));
    auto fn_gen_desc    = reinterpret_cast<fn_gen_desc_t>(dlsym(lib, "cuDevResourceGenerateDesc"));
    auto fn_ctx_create  = reinterpret_cast<fn_ctx_create_t>(dlsym(lib, "cuGreenCtxCreate"));
    auto fn_str_create  = reinterpret_cast<fn_str_create_t>(dlsym(lib, "cuGreenCtxStreamCreate"));
    auto fn_ctx_destroy = reinterpret_cast<fn_ctx_destroy_t>(dlsym(lib, "cuGreenCtxDestroy"));

    if (fn_dev_get && fn_get_res && fn_split_sm && fn_gen_desc &&
        fn_ctx_create && fn_str_create && fn_ctx_destroy) {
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
#endif
    return info;
  }

  // Env-gated initializer (STRATA_GREEN_CTX=1 opt-in, default OFF until live ablation!).
  // On success, writes partitioned streams to `*out_primary` and `*out_aux` and returns true.
  // On disabled/unsupported, leaves caller streams untouched and returns false cleanly.
  bool try_init_from_env(cudaStream_t* out_primary, cudaStream_t* out_aux, int dev_id = -1) {
    const char* ev = std::getenv("STRATA_GREEN_CTX");
    if (!ev || std::atoi(ev) == 0) return false;

    if (dev_id < 0) {
      if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    }
    int req_aux = 8;  // default 40+8 split on 48-SM GB10
    if (const char* ea = std::getenv("STRATA_GREEN_CTX_AUX_SMS"); ea && ea[0]) {
      req_aux = std::atoi(ea);
    }
    bool ignore_cosched = false;
    if (const char* ei = std::getenv("STRATA_GREEN_CTX_IGNORE_COSCHED"); ei && std::atoi(ei) != 0) {
      ignore_cosched = true;
    }
    if (!init(dev_id, req_aux, ignore_cosched, /*create_fallback_on_fail=*/false)) {
      return false;
    }
    if (out_primary) *out_primary = primary_stream;
    if (out_aux)     *out_aux     = aux_stream;
    return true;
  }

  // Programmatic initializer (used directly by unit tests or explicit engine wiring).
  // If Green Context creation fails and `create_fallback_on_fail` is true, creates
  // standard non-blocking streams so callers always get valid streams.
  bool init(int dev_id,
            int req_aux_sms = 8,
            bool ignore_cosched = false,
            bool create_fallback_on_fail = false) {
    destroy();
    device_id = dev_id;
    topo = probe_topology(dev_id);

#if defined(STRATA_GALAXY_HAS_GREEN_CTX_HDR) && !defined(_WIN32)
    (void)cudaSetDevice(dev_id);
    (void)cudaFree(0);  // ensure primary context is active

    dl_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (dl_lib) {
      using fn_dev_get_t      = CUresult (*)(CUdevice*, int);
      using fn_get_res_t      = CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
      using fn_split_sm_t     = CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
      using fn_gen_desc_t     = CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
      using fn_ctx_create_t   = CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
      using fn_ctx_get_res_t  = CUresult (*)(CUgreenCtx, CUdevResource*, CUdevResourceType);
      using fn_str_create_t   = CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
      using fn_ctx_destroy_t  = CUresult (*)(CUgreenCtx);
      using fn_str_destroy_t  = CUresult (*)(CUstream);

      auto fn_dev_get     = reinterpret_cast<fn_dev_get_t>(dlsym(dl_lib, "cuDeviceGet"));
      auto fn_get_res     = reinterpret_cast<fn_get_res_t>(dlsym(dl_lib, "cuDeviceGetDevResource"));
      auto fn_split_sm    = reinterpret_cast<fn_split_sm_t>(dlsym(dl_lib, "cuDevSmResourceSplitByCount"));
      auto fn_gen_desc    = reinterpret_cast<fn_gen_desc_t>(dlsym(dl_lib, "cuDevResourceGenerateDesc"));
      auto fn_ctx_create  = reinterpret_cast<fn_ctx_create_t>(dlsym(dl_lib, "cuGreenCtxCreate"));
      auto fn_ctx_get_res = reinterpret_cast<fn_ctx_get_res_t>(dlsym(dl_lib, "cuGreenCtxGetDevResource"));
      auto fn_str_create  = reinterpret_cast<fn_str_create_t>(dlsym(dl_lib, "cuGreenCtxStreamCreate"));
      fn_ctx_destroy      = reinterpret_cast<fn_ctx_destroy_t>(dlsym(dl_lib, "cuGreenCtxDestroy"));
      fn_stream_destroy   = reinterpret_cast<fn_str_destroy_t>(dlsym(dl_lib, "cuStreamDestroy"));

      if (fn_dev_get && fn_get_res && fn_split_sm && fn_gen_desc &&
          fn_ctx_create && fn_str_create && fn_ctx_destroy) {
        CUdevice cu_dev = 0;
        CUdevResource full_sm{};
        if (fn_dev_get(&cu_dev, dev_id) == CUDA_SUCCESS &&
            fn_get_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
            full_sm.type == CU_DEV_RESOURCE_TYPE_SM &&
            full_sm.sm.smCount >= 4u) {
          const unsigned int total = full_sm.sm.smCount;
          if (req_aux_sms < 2) req_aux_sms = 2;
          if (static_cast<unsigned int>(req_aux_sms) >= total - 2u) {
            req_aux_sms = static_cast<int>(total / 4u);
          }
          const unsigned int want_aux = static_cast<unsigned int>(req_aux_sms);
          const unsigned int want_pri = total - want_aux;

          auto try_split = [&](unsigned int split_flags, CUdevResource& out_pri, CUdevResource& out_aux) -> bool {
            // Strategy 1: Give primary the aligned first-class group (`result`), aux gets `remaining`!
            // Guarantees full GPC co-scheduling/cluster alignment for heavy Target Verify kernels.
            {
              CUdevResource pri_r{}, rem_r{};
              unsigned int nb = 1u;
              if (fn_split_sm(&pri_r, &nb, &full_sm, &rem_r, split_flags, want_pri) == CUDA_SUCCESS &&
                  nb >= 1u &&
                  pri_r.type == CU_DEV_RESOURCE_TYPE_SM && pri_r.sm.smCount > 0u &&
                  rem_r.type == CU_DEV_RESOURCE_TYPE_SM && rem_r.sm.smCount > 0u) {
                out_pri = pri_r;
                out_aux = rem_r;
                return true;
              }
            }
            // Strategy 2: Split aux first (`result`), primary gets `remaining` (handles cases where
            // rounding `want_pri` up consumed all SMs).
            {
              CUdevResource aux_r{}, rem_r{};
              unsigned int nb = 1u;
              if (fn_split_sm(&aux_r, &nb, &full_sm, &rem_r, split_flags, want_aux) == CUDA_SUCCESS &&
                  nb >= 1u &&
                  aux_r.type == CU_DEV_RESOURCE_TYPE_SM && aux_r.sm.smCount > 0u &&
                  rem_r.type == CU_DEV_RESOURCE_TYPE_SM && rem_r.sm.smCount > 0u) {
                out_pri = rem_r;
                out_aux = aux_r;
                return true;
              }
            }
            return false;
          };

          CUdevResource pri_res{}, aux_res{};
          bool split_ok = false;
          unsigned int flags0 = ignore_cosched ? CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING : 0u;
          split_ok = try_split(flags0, pri_res, aux_res);
          used_ignore_cosched = ignore_cosched;

          // If default coscheduled alignment couldn't produce the requested fine split (e.g. 4 SMs on GB10),
          // automatically retry with IGNORE_SM_COSCHEDULING so minCount rounds cleanly!
          if ((!split_ok || (aux_res.sm.smCount > want_aux * 2u && want_aux < full_sm.sm.minSmPartitionSize)) &&
              !ignore_cosched) {
            CUdevResource pri_f{}, aux_f{};
            if (try_split(CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING, pri_f, aux_f)) {
              pri_res = pri_f;
              aux_res = aux_f;
              split_ok = true;
              used_ignore_cosched = true;
            }
          }

          if (split_ok) {
            CUdevResourceDesc desc_pri = nullptr;
            CUdevResourceDesc desc_aux = nullptr;
            if (fn_gen_desc(&desc_pri, &pri_res, 1u) == CUDA_SUCCESS &&
                fn_gen_desc(&desc_aux, &aux_res, 1u) == CUDA_SUCCESS &&
                fn_ctx_create(&ctx_primary, desc_pri, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                fn_ctx_create(&ctx_aux,     desc_aux, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS) {
              CUstream s_pri = nullptr;
              CUstream s_aux = nullptr;
              if (fn_str_create(&s_pri, ctx_primary, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                  fn_str_create(&s_aux, ctx_aux,     CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) {
                primary_stream = reinterpret_cast<cudaStream_t>(s_pri);
                aux_stream     = reinterpret_cast<cudaStream_t>(s_aux);
                primary_sms    = static_cast<int32_t>(pri_res.sm.smCount);
                aux_sms        = static_cast<int32_t>(aux_res.sm.smCount);

                // Query actual provisioned SM counts back from the created Green Contexts
                if (fn_ctx_get_res) {
                  CUdevResource q_pri{}, q_aux{};
                  if (fn_ctx_get_res(ctx_primary, &q_pri, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
                    primary_sms = static_cast<int32_t>(q_pri.sm.smCount);
                  }
                  if (fn_ctx_get_res(ctx_aux, &q_aux, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
                    aux_sms = static_cast<int32_t>(q_aux.sm.smCount);
                  }
                }
                active       = true;
                owns_streams = true;
                fprintf(stderr,
                        "[GALAXY-G1.3-GREEN-CTX] Partitioned %d-SM GPU: primary=%d SMs, aux=%d SMs "
                        "(minPart=%d, align=%d, ignoreCosched=%d)\n",
                        topo.total_sms, primary_sms, aux_sms,
                        topo.min_sm_partition_size, topo.coscheduled_alignment,
                        used_ignore_cosched ? 1 : 0);
                return true;
              }
              if (s_pri) (void)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s_pri));
              if (s_aux) (void)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(s_aux));
            }
          }
        }
      }
    }
    destroy();
#endif

    if (create_fallback_on_fail) {
      if (cudaStreamCreateWithFlags(&primary_stream, cudaStreamNonBlocking) == cudaSuccess &&
          cudaStreamCreateWithFlags(&aux_stream,     cudaStreamNonBlocking) == cudaSuccess) {
        owns_streams = true;
        primary_sms  = topo.total_sms;
        aux_sms      = topo.total_sms;
      }
    }
    return false;
  }

  void destroy() {
    // CRITICAL CUDA 13.0 ordering rule: destroy all green-ctx streams BEFORE cuGreenCtxDestroy!
    if (owns_streams) {
      if (aux_stream)     { (void)cudaStreamDestroy(aux_stream);     aux_stream = nullptr; }
      if (primary_stream) { (void)cudaStreamDestroy(primary_stream); primary_stream = nullptr; }
      owns_streams = false;
    }
#if defined(STRATA_GALAXY_HAS_GREEN_CTX_HDR) && !defined(_WIN32)
    if (fn_ctx_destroy) {
      if (ctx_aux)     { (void)fn_ctx_destroy(ctx_aux);     ctx_aux = nullptr; }
      if (ctx_primary) { (void)fn_ctx_destroy(ctx_primary); ctx_primary = nullptr; }
    }
    if (dl_lib) { dlclose(dl_lib); dl_lib = nullptr; }
    fn_ctx_destroy    = nullptr;
    fn_stream_destroy = nullptr;
#endif
    active              = false;
    primary_sms         = 0;
    aux_sms             = 0;
    used_ignore_cosched = false;
  }

  ~GreenCtxPartitioner() { destroy(); }
};

}  // namespace green_ctx
}  // namespace strata
