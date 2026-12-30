// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_locality_domain_compat.cuh — CUDA 12.4/13.0 Green Contexts +
// CUDA 13.5 Locality Domain SM-Partitioning Compatibility Layer
// =============================================================================
// Dynamically resolves CUDA Driver API symbols via `dlopen("libcuda.so.1")` +
// `dlsym` with zero compile-time dependency on CUDA 13.5 (or `<cuda.h>`)
// headers:
//   - CUDA 12.4 / 13.0 Green Context Driver API:
//       cuDeviceGetDevResource, cuDevSmResourceSplitByCount,
//       cuDevResourceGenerateDesc, cuGreenCtxCreate, cuGreenCtxStreamCreate,
//       cuGreenCtxGetDevResource, cuGreenCtxDestroy
//   - CUDA 13.5 Locality Domain Driver API (gated strictly on runtime
//       `cuDriverGetVersion >= 13050` AND `dlsym("cuDevSmResourceSplit")`):
//       cuDevSmResourceSplit (discovery mode + supplemental SMs flag +
//       localityDomainId binding), CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT,
//       CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_MULTIPROCESSOR_COUNT
//
// Provides:
//   - `LocalityDomainTopology`: probes GPU SM count, partition granularity,
//     coscheduled alignment, Green Context availability, and CUDA 13.5
//     locality-domain topology.
//   - `ProcessSmQuotaPartitioner`: env-gated (`STRATA_SM_QUOTA_COUNT`,
//     `STRATA_SM_QUOTA_PCT`, `STRATA_LOCALITY_DOMAIN_ID`) helper that creates
//     a hardware-isolated Green Context stream pinned to an exact SM quota so
//     sibling servers on DGX Spark GB10 / RTX 5090 (e.g. interactive :8086 vs
//     lossless :8085) can reserve hardware SMs cleanly with zero head-of-line
//     interference.
//
// Pure host-safe & HIP-safe: under `!defined(__CUDACC__) ||
// STRATA_IS_HIP_AMD_ENABLED`, compiles cleanly with stubbed topology returning
// `driver_has_green_ctx = false`.
// =============================================================================
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata_arch_macros.h"
#include "strata_env.h"

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
#  include <cuda_runtime.h>
#  if !defined(_WIN32)
#    include <dlfcn.h>
#    define STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME 1
#  else
#    define STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME 0
#  endif
#else
#  define STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME 0
#endif

namespace strata {
namespace locality_domain {

namespace detail {

// Binary-safe CUDA Driver API ABI definitions (zero `<cuda.h>` / CUDA 13.5
// header dependency). Verified against CUDA 13.0/13.5 LP64 Driver ABI.
static constexpr int          kCudaSuccess                                   = 0;
static constexpr uint32_t     kCuDevResourceTypeInvalid                      = 0u;
static constexpr uint32_t     kCuDevResourceTypeSm                           = 1u;
static constexpr unsigned int kCuDevSmResourceSplitIgnoreCosched             = 0x1u;
static constexpr unsigned int kCuDevSmResourceSplitMaxCluster                = 0x2u;
static constexpr unsigned int kCuDevSmResourceGroupBackfill                  = 0x1u;
static constexpr unsigned int kCuDevSmResourceGroupLocalityDomainId          = 0x1u << 1;
static constexpr unsigned int kCuDevSmResourceGroupLocalityDomainSupplSms    = 0x1u << 2;
static constexpr unsigned int kCuDevSmResourceGroupLocalityDomainIdAny       = ~0u;
static constexpr unsigned int kCuGreenCtxDefaultStream                       = 0x1u;
static constexpr unsigned int kCuStreamNonBlocking                           = 0x1u;
static constexpr int          kCuDeviceAttrLocalityDomainCount               = 149;
static constexpr int          kCuDeviceAttrLocalityDomainMultiprocessorCount = 157;
static constexpr int          kMinDriverVersionLocalityDomains               = 13050;

using CuResult_t          = int;
using CuDevice_t          = int;
using CuGreenCtx_t        = void*;
using CuDevResourceDesc_t = void*;
using CuStream_t          = void*;

struct StrataCuDevSmResource {
  unsigned int smCount;
  unsigned int minSmPartitionSize;
  unsigned int smCoscheduledAlignment;
};

struct alignas(8) StrataCuDevResource {
  uint32_t      type;
  unsigned char _internal_padding[92];
  union {
    StrataCuDevSmResource sm;
    unsigned char         _oversize[48];
  };
};

struct StrataCuDevSmResourceGroupParams {
  unsigned int smCount;
  unsigned int coscheduledSmCount;
  unsigned int preferredCoscheduledSmCount;
  unsigned int flags;
  unsigned int localityDomainId;
  unsigned int reserved[11];
};

static_assert(sizeof(StrataCuDevSmResource) == 12u,
              "StrataCuDevSmResource ABI size mismatch");
static_assert(sizeof(StrataCuDevResource) == 144u,
              "StrataCuDevResource ABI size must be 144 bytes");
static_assert(alignof(StrataCuDevResource) == 8u,
              "StrataCuDevResource ABI alignment must be 8 bytes");
static_assert(offsetof(StrataCuDevResource, sm) == 96u,
              "StrataCuDevResource::sm ABI offset must be 96 bytes");
static_assert(sizeof(StrataCuDevSmResourceGroupParams) == 64u,
              "StrataCuDevSmResourceGroupParams ABI size must be 64 bytes");

using fn_driver_ver_t     = CuResult_t (*)(int*);
using fn_dev_get_t        = CuResult_t (*)(CuDevice_t*, int);
using fn_dev_attr_t       = CuResult_t (*)(int*, int, CuDevice_t);
using fn_get_res_t        = CuResult_t (*)(CuDevice_t, StrataCuDevResource*, uint32_t);
using fn_split_by_cnt_t   = CuResult_t (*)(StrataCuDevResource*,
                                           unsigned int*,
                                           const StrataCuDevResource*,
                                           StrataCuDevResource*,
                                           unsigned int,
                                           unsigned int);
using fn_split_ex_t       = CuResult_t (*)(StrataCuDevResource*,
                                           unsigned int,
                                           const StrataCuDevResource*,
                                           StrataCuDevResource*,
                                           unsigned int,
                                           StrataCuDevSmResourceGroupParams*);
using fn_gen_desc_t       = CuResult_t (*)(CuDevResourceDesc_t*,
                                           StrataCuDevResource*,
                                           unsigned int);
using fn_ctx_create_t     = CuResult_t (*)(CuGreenCtx_t*,
                                           CuDevResourceDesc_t,
                                           CuDevice_t,
                                           unsigned int);
using fn_ctx_get_res_t    = CuResult_t (*)(CuGreenCtx_t,
                                           StrataCuDevResource*,
                                           uint32_t);
using fn_str_create_t     = CuResult_t (*)(CuStream_t*,
                                           CuGreenCtx_t,
                                           unsigned int,
                                           int);
using fn_ctx_destroy_t    = CuResult_t (*)(CuGreenCtx_t);

struct DriverApiTable {
  fn_driver_ver_t   driver_ver     = nullptr;
  fn_dev_get_t      dev_get        = nullptr;
  fn_dev_attr_t     dev_attr       = nullptr;
  fn_get_res_t      get_res        = nullptr;
  fn_split_by_cnt_t split_by_count = nullptr;
  fn_split_ex_t     split_ex       = nullptr;
  fn_gen_desc_t     gen_desc       = nullptr;
  fn_ctx_create_t   ctx_create     = nullptr;
  fn_ctx_get_res_t  ctx_get_res    = nullptr;
  fn_str_create_t   str_create     = nullptr;
  fn_ctx_destroy_t  ctx_destroy    = nullptr;

  bool has_core_green_ctx() const noexcept {
    return dev_get && get_res && split_by_count && gen_desc &&
           ctx_create && str_create && ctx_destroy;
  }

  static DriverApiTable load(void* lib) noexcept {
    DriverApiTable api{};
#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    if (!lib) return api;
    api.driver_ver     = reinterpret_cast<fn_driver_ver_t>(dlsym(lib, "cuDriverGetVersion"));
    api.dev_get        = reinterpret_cast<fn_dev_get_t>(dlsym(lib, "cuDeviceGet"));
    api.dev_attr       = reinterpret_cast<fn_dev_attr_t>(dlsym(lib, "cuDeviceGetAttribute"));
    api.get_res        = reinterpret_cast<fn_get_res_t>(dlsym(lib, "cuDeviceGetDevResource"));
    api.split_by_count = reinterpret_cast<fn_split_by_cnt_t>(dlsym(lib, "cuDevSmResourceSplitByCount"));
    api.split_ex       = reinterpret_cast<fn_split_ex_t>(dlsym(lib, "cuDevSmResourceSplit"));
    api.gen_desc       = reinterpret_cast<fn_gen_desc_t>(dlsym(lib, "cuDevResourceGenerateDesc"));
    api.ctx_create     = reinterpret_cast<fn_ctx_create_t>(dlsym(lib, "cuGreenCtxCreate"));
    api.ctx_get_res    = reinterpret_cast<fn_ctx_get_res_t>(dlsym(lib, "cuGreenCtxGetDevResource"));
    api.str_create     = reinterpret_cast<fn_str_create_t>(dlsym(lib, "cuGreenCtxStreamCreate"));
    api.ctx_destroy    = reinterpret_cast<fn_ctx_destroy_t>(dlsym(lib, "cuGreenCtxDestroy"));
#else
    (void)lib;
#endif
    return api;
  }
};

#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
struct ScopedDeviceGuard {
  int  prev_dev = -1;
  bool switched = false;

  explicit ScopedDeviceGuard(int target_dev) noexcept {
    if (target_dev >= 0 && cudaGetDevice(&prev_dev) == cudaSuccess) {
      if (prev_dev != target_dev && cudaSetDevice(target_dev) == cudaSuccess) {
        switched = true;
      }
    } else {
      (void)cudaGetLastError();
      prev_dev = -1;
    }
  }

  ~ScopedDeviceGuard() noexcept {
    if (switched && prev_dev >= 0) {
      (void)cudaSetDevice(prev_dev);
    }
  }
};
#endif

}  // namespace detail

#if defined(__CUDACC__) && !STRATA_IS_HIP_AMD_ENABLED
using StreamHandle_t = cudaStream_t;
#else
using StreamHandle_t = void*;
#endif

// -----------------------------------------------------------------------------
// LocalityDomainTopology — Hardware SM & Locality-Domain Topology Probe
// -----------------------------------------------------------------------------
struct LocalityDomainTopology {
  static constexpr int32_t kMaxLocalityDomains = 16;

  int32_t total_sms                               = 0;
  int32_t min_sm_partition_size                   = 0;
  int32_t coscheduled_alignment                   = 0;
  int32_t driver_version                          = 0;
  bool    driver_has_green_ctx                    = false;
  bool    driver_has_locality_domains             = false;
  int32_t num_locality_domains                    = 0;
  int32_t domain_sm_counts[kMaxLocalityDomains]   = {};

  static LocalityDomainTopology probe(int dev_id = 0) noexcept {
    LocalityDomainTopology info{};
#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    detail::ScopedDeviceGuard dev_guard(dev_id);
    int sm_cnt = 0;
    if (cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev_id) == cudaSuccess) {
      info.total_sms = sm_cnt;
    }
    (void)cudaFree(0);  // ensure primary context on dev_id is initialized
    void* lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return info;

    const detail::DriverApiTable api = detail::DriverApiTable::load(lib);
    if (api.driver_ver) {
      int drv_ver = 0;
      if (api.driver_ver(&drv_ver) == detail::kCudaSuccess) {
        info.driver_version = drv_ver;
      }
    }

    if (api.has_core_green_ctx()) {
      detail::CuDevice_t cu_dev = 0;
      detail::StrataCuDevResource full_sm{};
      if (api.dev_get(&cu_dev, dev_id) == detail::kCudaSuccess &&
          api.get_res(cu_dev, &full_sm, detail::kCuDevResourceTypeSm) == detail::kCudaSuccess &&
          full_sm.type == detail::kCuDevResourceTypeSm) {
        info.driver_has_green_ctx  = true;
        info.total_sms             = static_cast<int32_t>(full_sm.sm.smCount);
        info.min_sm_partition_size = static_cast<int32_t>(full_sm.sm.minSmPartitionSize);
        info.coscheduled_alignment = static_cast<int32_t>(full_sm.sm.smCoscheduledAlignment);

        // Strictly gate CUDA 13.5 Locality Domain Driver API calls on BOTH
        // runtime driver version >= 13050 AND symbol availability so CUDA 13.0
        // drivers can never encounter unimplemented attributes or ABI drift.
        if (info.driver_version >= detail::kMinDriverVersionLocalityDomains &&
            api.split_ex != nullptr) {
          info.driver_has_locality_domains = true;
          int dom_count = 0;
          int base_dom_sms = 0;
          if (api.dev_attr) {
            if (api.dev_attr(&dom_count, detail::kCuDeviceAttrLocalityDomainCount, cu_dev) !=
                detail::kCudaSuccess) {
              dom_count = 0;
            }
            if (api.dev_attr(&base_dom_sms,
                             detail::kCuDeviceAttrLocalityDomainMultiprocessorCount,
                             cu_dev) != detail::kCudaSuccess) {
              base_dom_sms = 0;
            }
          }
          if (dom_count > kMaxLocalityDomains) dom_count = kMaxLocalityDomains;

          auto discover_domain_sms = [&](unsigned int dom_id, unsigned int extra_flags) -> int32_t {
            detail::StrataCuDevSmResourceGroupParams gp{};
            gp.smCount = 0u;  // CUDA 13.5 discovery mode
            gp.coscheduledSmCount = static_cast<unsigned int>(
                info.coscheduled_alignment > 0 ? info.coscheduled_alignment : 1);
            gp.flags = detail::kCuDevSmResourceGroupLocalityDomainId |
                       detail::kCuDevSmResourceGroupBackfill | extra_flags;
            gp.localityDomainId = dom_id;
            if (api.split_ex(nullptr, 1u, &full_sm, nullptr, 0u, &gp) == detail::kCudaSuccess &&
                gp.smCount > 0u) {
              return static_cast<int32_t>(gp.smCount);
            }
            return 0;
          };

          if (dom_count > 0) {
            info.num_locality_domains = dom_count;
            for (int d = 0; d < dom_count; ++d) {
              int32_t discovered = discover_domain_sms(
                  static_cast<unsigned int>(d),
                  detail::kCuDevSmResourceGroupLocalityDomainSupplSms);
              if (discovered <= 0) {
                discovered = discover_domain_sms(static_cast<unsigned int>(d), 0u);
              }
              if (discovered <= 0) {
                discovered = (base_dom_sms > 0) ? base_dom_sms : (info.total_sms / dom_count);
              }
              info.domain_sm_counts[d] = discovered;
            }
          } else {
            // Fallback discovery probe when attribute reports 0 on 13.5+ driver
            int32_t discovered = discover_domain_sms(
                0u, detail::kCuDevSmResourceGroupLocalityDomainSupplSms);
            if (discovered <= 0) {
              discovered = discover_domain_sms(0u, 0u);
            }
            if (discovered > 0) {
              info.num_locality_domains = 1;
              info.domain_sm_counts[0]  = discovered;
            }
          }
        }
      }
    }
    dlclose(lib);
#else
    (void)dev_id;
#endif
    return info;
  }
};

// -----------------------------------------------------------------------------
// SmQuotaEnvConfig — Strict Env-Var Parser for Process SM Quota Partitioning
// -----------------------------------------------------------------------------
// Recognized env vars:
//   - STRATA_SM_QUOTA_COUNT            : explicit SM count (e.g. 12, 16, 32, 36)
//   - STRATA_SM_QUOTA_PCT              : percentage of total SMs in (0, 100]
//   - STRATA_LOCALITY_DOMAIN_ID        : target CUDA 13.5 locality domain (>= 0)
//   - STRATA_SM_QUOTA_IGNORE_COSCHED   : 0|1 allow fine SM split granularity
//   - STRATA_SM_QUOTA_SUPPLEMENTAL_SMS : 0|1 allow CUDA 13.5 supplemental SMs
struct SmQuotaEnvConfig {
  bool    requested        = false;
  int32_t quota_sm_count   = 0;
  float   quota_pct        = 0.0f;
  int32_t locality_domain  = -1;
  bool    ignore_cosched   = false;
  bool    use_supplemental = true;

  static SmQuotaEnvConfig from_env() noexcept {
    SmQuotaEnvConfig cfg{};
    const int32_t cnt = strata_env_int("STRATA_SM_QUOTA_COUNT", 0, 0, 4096);
    const float   pct = strata_env_float("STRATA_SM_QUOTA_PCT", 0.0f, 0.0f, 100.0f);
    const int32_t dom = strata_env_int(
        "STRATA_LOCALITY_DOMAIN_ID", -1, -1, LocalityDomainTopology::kMaxLocalityDomains - 1);
    cfg.quota_sm_count   = cnt;
    cfg.quota_pct        = pct;
    cfg.locality_domain  = dom;
    cfg.ignore_cosched   = strata_env_bool("STRATA_SM_QUOTA_IGNORE_COSCHED", false);
    cfg.use_supplemental = strata_env_bool("STRATA_SM_QUOTA_SUPPLEMENTAL_SMS", true);
    cfg.requested        = (cnt > 0) || (pct > 0.0f) || (dom >= 0);
    return cfg;
  }

  // Resolve desired SM quota given GPU total_sms (and optional probed topology).
  // Explicit STRATA_SM_QUOTA_COUNT takes precedence over STRATA_SM_QUOTA_PCT.
  // Returns 0 if no SM quota was requested or total_sms <= 0.
  int32_t resolve_target_sms(int32_t total_sms,
                             const LocalityDomainTopology* topo = nullptr) const noexcept {
    if (!requested || total_sms <= 0) return 0;
    int32_t target = 0;
    if (quota_sm_count > 0) {
      target = quota_sm_count;
    } else if (quota_pct > 0.0f) {
      const double scaled =
          (static_cast<double>(total_sms) * static_cast<double>(quota_pct)) / 100.0;
      target = static_cast<int32_t>(std::lround(scaled));
      if (target < 1) target = 1;
    } else if (locality_domain >= 0 && topo != nullptr &&
               topo->driver_has_locality_domains &&
               locality_domain < topo->num_locality_domains &&
               topo->domain_sm_counts[locality_domain] > 0) {
      target = topo->domain_sm_counts[locality_domain];
    } else {
      return 0;
    }
    if (target > total_sms) target = total_sms;
    return target;
  }
};

// -----------------------------------------------------------------------------
// ProcessSmQuotaPartitioner — Hardware-Isolated Green Context Stream Reserve
// -----------------------------------------------------------------------------
struct ProcessSmQuotaPartitioner {
  bool                   active                   = false;
  bool                   owns_stream              = false;
  bool                   used_locality_domain_api = false;
  bool                   used_ignore_cosched      = false;
  int32_t                device_id                = 0;
  int32_t                requested_sms            = 0;
  int32_t                provisioned_sms          = 0;
  int32_t                remainder_sms            = 0;
  int32_t                locality_domain_id       = -1;
  LocalityDomainTopology topo{};
  StreamHandle_t         stream                   = nullptr;

#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
  void*                    dl_lib         = nullptr;
  detail::CuGreenCtx_t     green_ctx      = nullptr;
  detail::fn_str_create_t  fn_str_create  = nullptr;
  detail::fn_ctx_destroy_t fn_ctx_destroy = nullptr;
#endif

  ProcessSmQuotaPartitioner() = default;
  ProcessSmQuotaPartitioner(const ProcessSmQuotaPartitioner&)            = delete;
  ProcessSmQuotaPartitioner& operator=(const ProcessSmQuotaPartitioner&) = delete;

  // Env-gated initializer. Leaves `*out_stream` untouched and returns false
  // cleanly if no SM quota env vars are set or driver lacks Green Contexts.
  bool try_init_from_env(StreamHandle_t* out_stream, int dev_id = -1) noexcept {
    const SmQuotaEnvConfig cfg = SmQuotaEnvConfig::from_env();
    if (!cfg.requested) return false;
#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    if (dev_id < 0) {
      if (cudaGetDevice(&dev_id) != cudaSuccess) return false;
    }
    const LocalityDomainTopology probed = LocalityDomainTopology::probe(dev_id);
    const int32_t target_sms = cfg.resolve_target_sms(probed.total_sms, &probed);
    if (target_sms <= 0) return false;
    if (!init(dev_id,
              target_sms,
              cfg.locality_domain,
              cfg.ignore_cosched,
              cfg.use_supplemental,
              /*create_fallback_on_fail=*/false)) {
      return false;
    }
    if (out_stream) *out_stream = stream;
    return true;
#else
    (void)out_stream;
    (void)dev_id;
    return false;
#endif
  }

  // Programmatic initializer. Creates a hardware-isolated Green Context stream
  // pinned to `target_sms` SMs (optionally localized to `req_locality_domain_id`
  // on CUDA 13.5+ drivers). On failure, destroys partial resources and
  // optionally creates a standard non-blocking fallback stream.
  bool init(int     dev_id,
            int32_t target_sms,
            int32_t req_locality_domain_id  = -1,
            bool    ignore_cosched          = false,
            bool    use_supplemental_sms    = true,
            bool    create_fallback_on_fail = false) noexcept {
    destroy();
    device_id          = dev_id;
    requested_sms      = target_sms;
    locality_domain_id = req_locality_domain_id;
    topo               = LocalityDomainTopology::probe(dev_id);

#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    detail::ScopedDeviceGuard dev_guard(dev_id);
    if (target_sms > 0 && topo.driver_has_green_ctx && topo.total_sms >= 2) {
      (void)cudaFree(0);  // ensure primary context on dev_id is active

      dl_lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
      if (dl_lib) {
        const detail::DriverApiTable api = detail::DriverApiTable::load(dl_lib);
        fn_str_create  = api.str_create;
        fn_ctx_destroy = api.ctx_destroy;

        if (api.has_core_green_ctx()) {
          detail::CuDevice_t cu_dev = 0;
          detail::StrataCuDevResource full_sm{};
          if (api.dev_get(&cu_dev, dev_id) == detail::kCudaSuccess &&
              api.get_res(cu_dev, &full_sm, detail::kCuDevResourceTypeSm) == detail::kCudaSuccess &&
              full_sm.type == detail::kCuDevResourceTypeSm &&
              full_sm.sm.smCount >= 2u) {
            const unsigned int total = full_sm.sm.smCount;
            unsigned int want = static_cast<unsigned int>(target_sms);
            if (want > total) want = total;
            if (want < 1u) want = 1u;

            detail::StrataCuDevResource part_res{};
            detail::StrataCuDevResource rem_res{};
            bool split_ok = false;

            // Path A: CUDA 13.5+ Locality Domain explicit SM split
            if (topo.driver_has_locality_domains && api.split_ex != nullptr) {
              auto try_locality_split = [&](unsigned int extra_flags) -> bool {
                detail::StrataCuDevSmResourceGroupParams gp{};
                gp.smCount = want;
                gp.coscheduledSmCount = ignore_cosched
                    ? 1u
                    : static_cast<unsigned int>(
                          full_sm.sm.smCoscheduledAlignment > 0u
                              ? full_sm.sm.smCoscheduledAlignment
                              : 1u);
                gp.flags = detail::kCuDevSmResourceGroupBackfill | extra_flags;
                if (req_locality_domain_id >= 0) {
                  gp.flags |= detail::kCuDevSmResourceGroupLocalityDomainId;
                  gp.localityDomainId = static_cast<unsigned int>(req_locality_domain_id);
                }
                detail::StrataCuDevResource pr{};
                detail::StrataCuDevResource rr{};
                if (api.split_ex(&pr, 1u, &full_sm, &rr, 0u, &gp) == detail::kCudaSuccess &&
                    pr.type == detail::kCuDevResourceTypeSm && pr.sm.smCount > 0u) {
                  part_res = pr;
                  rem_res  = rr;
                  return true;
                }
                return false;
              };

              if (req_locality_domain_id >= 0 && use_supplemental_sms) {
                split_ok = try_locality_split(
                    detail::kCuDevSmResourceGroupLocalityDomainSupplSms);
              }
              if (!split_ok) {
                split_ok = try_locality_split(0u);
              }
              if (split_ok) {
                used_locality_domain_api = true;
                used_ignore_cosched      = ignore_cosched;
              }
            }

            // Path B: CUDA 12.4 / 13.0 Green Context split via cuDevSmResourceSplitByCount
            if (!split_ok) {
              auto try_count_split = [&](unsigned int split_flags,
                                         detail::StrataCuDevResource& out_p,
                                         detail::StrataCuDevResource& out_r) -> bool {
                detail::StrataCuDevResource pr{};
                detail::StrataCuDevResource rr{};
                unsigned int nb = 1u;
                if (api.split_by_count(&pr, &nb, &full_sm, &rr, split_flags, want) ==
                        detail::kCudaSuccess &&
                    nb >= 1u &&
                    pr.type == detail::kCuDevResourceTypeSm &&
                    pr.sm.smCount > 0u) {
                  out_p = pr;
                  out_r = rr;
                  return true;
                }
                return false;
              };

              const unsigned int flags0 =
                  ignore_cosched ? detail::kCuDevSmResourceSplitIgnoreCosched : 0u;
              split_ok = try_count_split(flags0, part_res, rem_res);
              used_ignore_cosched = ignore_cosched;

              // If default coscheduled alignment rounded excessively or failed
              // for a fine SM quota, automatically retry with IGNORE_SM_COSCHEDULING.
              if ((!split_ok ||
                   (part_res.sm.smCount > want &&
                    want < full_sm.sm.minSmPartitionSize)) &&
                  !ignore_cosched) {
                detail::StrataCuDevResource pf{};
                detail::StrataCuDevResource rf{};
                if (try_count_split(detail::kCuDevSmResourceSplitIgnoreCosched, pf, rf)) {
                  part_res            = pf;
                  rem_res             = rf;
                  split_ok            = true;
                  used_ignore_cosched = true;
                }
              }
            }

            if (split_ok) {
              detail::CuDevResourceDesc_t desc = nullptr;
              if (api.gen_desc(&desc, &part_res, 1u) == detail::kCudaSuccess &&
                  api.ctx_create(&green_ctx,
                                 desc,
                                 cu_dev,
                                 detail::kCuGreenCtxDefaultStream) == detail::kCudaSuccess) {
                detail::CuStream_t cu_str = nullptr;
                if (api.str_create(&cu_str,
                                   green_ctx,
                                   detail::kCuStreamNonBlocking,
                                   0) == detail::kCudaSuccess &&
                    cu_str != nullptr) {
                  stream          = reinterpret_cast<cudaStream_t>(cu_str);
                  provisioned_sms = static_cast<int32_t>(part_res.sm.smCount);
                  remainder_sms   = (rem_res.type == detail::kCuDevResourceTypeSm)
                                        ? static_cast<int32_t>(rem_res.sm.smCount)
                                        : 0;
                  if (api.ctx_get_res) {
                    detail::StrataCuDevResource q{};
                    if (api.ctx_get_res(green_ctx, &q, detail::kCuDevResourceTypeSm) ==
                            detail::kCudaSuccess &&
                        q.type == detail::kCuDevResourceTypeSm) {
                      provisioned_sms = static_cast<int32_t>(q.sm.smCount);
                    }
                  }
                  active      = true;
                  owns_stream = true;
                  std::fprintf(
                      stderr,
                      "[neutr-sm-quota] Isolated Green Context on dev %d: "
                      "requested=%d SMs, provisioned=%d/%d SMs (rem=%d, "
                      "drv=%d, localityApi=%d, domain=%d, minPart=%d, align=%d, "
                      "ignoreCosched=%d)\n",
                      dev_id,
                      requested_sms,
                      provisioned_sms,
                      topo.total_sms,
                      remainder_sms,
                      topo.driver_version,
                      used_locality_domain_api ? 1 : 0,
                      locality_domain_id,
                      topo.min_sm_partition_size,
                      topo.coscheduled_alignment,
                      used_ignore_cosched ? 1 : 0);
                  return true;
                }
              }
            }
          }
        }
      }
      destroy();
    }

    if (create_fallback_on_fail) {
      if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
        owns_stream     = true;
        provisioned_sms = topo.total_sms;
        remainder_sms   = 0;
      }
    }
#else
    (void)ignore_cosched;
    (void)use_supplemental_sms;
    (void)create_fallback_on_fail;
#endif
    return false;
  }

  // Create an auxiliary stream inside the isolated Green Context when active,
  // or fall back to a standard non-blocking CUDA stream when inactive.
  bool create_aux_stream(StreamHandle_t* out_stream, unsigned int flags = 0u) const noexcept {
    if (out_stream == nullptr) return false;
    *out_stream = nullptr;
#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    if (active && green_ctx != nullptr && fn_str_create != nullptr) {
      detail::ScopedDeviceGuard dev_guard(device_id);
      const unsigned int cu_flags = (flags != 0u) ? flags : detail::kCuStreamNonBlocking;
      detail::CuStream_t cu_str = nullptr;
      if (fn_str_create(&cu_str, green_ctx, cu_flags, 0) == detail::kCudaSuccess &&
          cu_str != nullptr) {
        *out_stream = reinterpret_cast<cudaStream_t>(cu_str);
        return true;
      }
    }
    const unsigned int rt_flags = (flags != 0u) ? flags : cudaStreamNonBlocking;
    cudaStream_t fallback = nullptr;
    if (cudaStreamCreateWithFlags(&fallback, rt_flags) == cudaSuccess && fallback != nullptr) {
      *out_stream = fallback;
      return true;
    }
    return false;
#else
    (void)flags;
    return false;
#endif
  }

  // Return effective SM budget for engine occupancy heuristics (provisioned SM
  // quota when active, otherwise full device_total_sms).
  int32_t effective_sms(int32_t device_total_sms) const noexcept {
    if (active && provisioned_sms > 0) {
      if (device_total_sms > 0 && provisioned_sms > device_total_sms) {
        return device_total_sms;
      }
      return provisioned_sms;
    }
    return device_total_sms;
  }

  void destroy() noexcept {
    // CUDA 12.4/13.x ordering rule: destroy green-ctx stream BEFORE
    // cuGreenCtxDestroy and BEFORE dlclose.
#if STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
    if (owns_stream && stream != nullptr) {
      (void)cudaStreamDestroy(stream);
      stream      = nullptr;
      owns_stream = false;
    }
    if (fn_ctx_destroy && green_ctx != nullptr) {
      (void)fn_ctx_destroy(green_ctx);
      green_ctx = nullptr;
    }
    if (dl_lib != nullptr) {
      dlclose(dl_lib);
      dl_lib = nullptr;
    }
    fn_str_create  = nullptr;
    fn_ctx_destroy = nullptr;
#else
    stream      = nullptr;
    owns_stream = false;
#endif
    active                   = false;
    used_locality_domain_api = false;
    used_ignore_cosched      = false;
    provisioned_sms          = 0;
    remainder_sms            = 0;
  }

  ~ProcessSmQuotaPartitioner() noexcept { destroy(); }
};

}  // namespace locality_domain
}  // namespace strata
