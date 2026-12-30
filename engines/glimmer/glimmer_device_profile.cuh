// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_device_profile.cuh — Multi-GPU / Multi-Arch Dynamic SM & L2 Profile
//                              for Meta Muse Glimmer 1.5 NeuTR-Strata Engine
//
// Caches per-device hardware topology (multiProcessorCount, l2CacheSize,
// persistingL2CacheMaxSize, accessPolicyMaxWindowSize, compute capability) so
// every persistent CTA, split-K attention, W2-202K, and ZE verifier kernel
// scales cleanly across:
//   - NVIDIA GeForce RTX 3090 (sm_86:   82 SMs,   6 MiB L2,   936 GB/s GDDR6X)
//   - NVIDIA GeForce RTX 4090 (sm_89:  128 SMs,  72 MiB L2, 1,008 GB/s GDDR6X)
//   - NVIDIA DGX Spark GB10   (sm_121a:  48 SMs,  24 MiB L2,   273 GB/s UMA)
//   - NVIDIA GeForce RTX 5090 (sm_120a: 170 SMs,  96 MiB L2, 1,792 GB/s GDDR7)
//
// Strict 0.000000 KL Invariant:
//   Dynamic grid sizing changes ONLY CTA/SM concurrency and L2 cache hints,
//   never altering FP32/FP16/NVFP4 dot-product accumulation order or softmax
//   semantics. On 48-SM GB10, every dispatcher reproduces the exact winning
//   Wave 4 CTA schedule bit-for-bit.
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_DEVICE_PROFILE_CUH
#define STRATA_GLIMMER_DEVICE_PROFILE_CUH

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace glimmer_hw {

static constexpr int32_t kMaxCachedDevices = 16;

struct GlimmerDeviceProfile {
  int32_t device_id                    = 0;
  int32_t num_sms                      = 48;     // True physical hardware SM count (immutable; used for chip-tier checks!)
  int32_t effective_num_sms            = 0;      // Non-sticky Green Context / SM-quota override (0 = full physical num_sms)
  int32_t major                        = 12;
  int32_t minor                        = 1;
  int32_t integrated                   = 0;
  int32_t sm_arch_tag                  = 121;
  size_t  l2_cache_bytes               = 24ULL << 20;
  size_t  persisting_l2_max_bytes      = 0;
  size_t  access_policy_max_window     = 0;
  size_t  smem_per_sm_bytes            = 100ULL << 10;
  size_t  max_optin_smem_bytes         = 101376;
  bool    has_sm12x_fp4_mma            = true;   // true on sm_120a / sm_121a; false on sm_86 / sm_89
  bool    has_sm12x_cublaslt_nvfp4     = false;  // true on sm_120a (RTX 5090) only; false on GB10 sm_121a
  bool    has_pdl_tma                  = true;   // true on cc >= 9.0 (Blackwell sm_120a/sm_121a PDL, TMA, mbarrier)
  bool    l2_persist_enabled           = false;
  int32_t env_ctas_override            = 0;

  // Active SM budget for persistent grid sizing (respects Green Context SM quota
  // override when set, while keeping physical `num_sms` intact for chip-tier checks!).
  inline int32_t effective_sms() const noexcept {
    return (effective_num_sms > 0 && effective_num_sms < num_sms) ? effective_num_sms : num_sms;
  }

  // Generic persistent CTA count capped at max_work (if > 0)
  inline int32_t persistent_ctas(int32_t sm_mult = 1, int32_t max_work = 0) const noexcept {
    const int32_t sms = effective_sms();
    int32_t ctas = (env_ctas_override > 0)
                       ? env_ctas_override
                       : std::max<int32_t>(1, sms * std::max<int32_t>(1, sm_mult));
    if (max_work > 0 && ctas > max_work) ctas = max_work;
    return std::max<int32_t>(1, ctas);
  }

  // W4A16 TMA-2D Linear & LM-Head (`k_varB_tma_w4a16_mb` / `_m1`):
  //   - GB10 (<=64 SMs): preserve empirically winning 1x SM (48 CTAs) byte-floor schedule
  //   - RTX 5090 (>64 SMs): 2 CTAs/SM for M<=32 (SMEM <= 48 KiB -> full PDL co-residency!),
  //     1 CTA/SM for M=33..64 (SMEM = 58-82 KiB), clamped to available work items!
  inline int32_t tma_w4a16_ctas(int32_t n_work_items, int32_t M) const noexcept {
    if (env_ctas_override > 0) {
      return std::max<int32_t>(1, (n_work_items > 0) ? std::min<int32_t>(env_ctas_override, n_work_items)
                                                     : env_ctas_override);
    }
    const int32_t mult = (num_sms > 64 && M <= 32) ? 2 : 1;
    const int32_t target = effective_sms() * mult;
    return std::max<int32_t>(1, (n_work_items > 0) ? std::min<int32_t>(target, n_work_items) : target);
  }

  // W4A4 TMA / VarA-v8 Linear (Down [6656,19968] & general W4A4):
  //   - GB10 (<=64 SMs): exact Wave 4 schedule (M=1 -> 48, M<=16 K>8192 -> 48, K<=8192 -> 96, M<=64 -> 48)
  //   - RTX 5090 (>64 SMs): 3 CTAs/SM for M<=16 on >=196 KiB SMEM sm_12x (saturates Down's 416 tiles!
  //     env NEUTR_TMA_W4A4_3CTA default 1; 0 falls back to 2x SM = 340),
  //     2 CTAs/SM for M<=32, 1 CTA/SM for M=33..64.
  inline int32_t tma_w4a4_ctas(int32_t n_row_tiles, int32_t M, bool k_large) const noexcept {
    if (env_ctas_override > 0) {
      return std::max<int32_t>(1, (n_row_tiles > 0) ? std::min<int32_t>(env_ctas_override, n_row_tiles)
                                                    : env_ctas_override);
    }
    int32_t mult = 1;
    if (num_sms <= 64) {
      mult = (M >= 2 && M <= 16 && !k_large) ? 2 : 1;
    } else if (M <= 16 && has_sm12x_fp4_mma && smem_per_sm_bytes >= (196ULL << 10)) {
      static const int32_t env_3cta = []() -> int32_t {
        const char* ev = std::getenv("NEUTR_TMA_W4A4_3CTA");
        if (ev == nullptr || ev[0] == '\0') return 1;
        return (std::atoi(ev) != 0) ? 1 : 0;
      }();
      mult = env_3cta ? 3 : 2;
    } else {
      mult = (M <= 32) ? 2 : 1;
    }
    const int32_t target = effective_sms() * mult;
    return std::max<int32_t>(1, (n_row_tiles > 0) ? std::min<int32_t>(target, n_row_tiles) : target);
  }

  // Fused GateUp+SwiGLU TMA (`k_varC_tma_gate_up_swiglu_*`):
  //   - GB10 (sm_121a, 48 SMs): M==1 -> NEUTR_TMA_GATEUP_M1_MULT (default 2 -> 96 CTAs,
  //     1248 / 96 = 13.000 exact; STAGES=4 SMEM = 40.06 KiB P6 / 41.06 KiB P8 -> 2x <= 82.2 KiB);
  //     M>=2 -> 48 CTAs (1248 / 48 = 26.000 exact)
  //   - RTX 5090 (>64 SMs, sm_12x >=196 KiB SMEM): env NEUTR_TMA_GATEUP_MULT (default 4 -> 680 CTAs)
  //     for M<=16 (`NT=2`, __launch_bounds__(160, 4), 79-88 regs -> 4 CTAs/SM in 1 wave);
  //     M=17..32 (`NT=4`, __launch_bounds__(160, 2), 134-137 regs) defaults to 2x SM (340 CTAs,
  //     1 persistent wave) unless NEUTR_TMA_GATEUP_MULT is explicitly set.
  inline int32_t tma_gateup_ctas(int32_t n_inter_tiles, int32_t M) const noexcept {
    if (env_ctas_override > 0) {
      return std::max<int32_t>(1, (n_inter_tiles > 0) ? std::min<int32_t>(env_ctas_override, n_inter_tiles)
                                                      : env_ctas_override);
    }
    int32_t mult = 1;
    if (num_sms > 64 && M <= 32) {
      if (has_sm12x_fp4_mma && smem_per_sm_bytes >= (196ULL << 10)) {
        static const int32_t env_gu_mult = []() -> int32_t {
          const char* ev = std::getenv("NEUTR_TMA_GATEUP_MULT");
          if (ev == nullptr || ev[0] == '\0') return 0;
          const int v = std::atoi(ev);
          return std::max<int32_t>(1, std::min<int32_t>(v, 8));
        }();
        mult = (env_gu_mult > 0) ? env_gu_mult : ((M <= 16) ? 4 : 2);
      } else {
        mult = 2;
      }
    } else if (sm_arch_tag == 121 && num_sms >= 48 && num_sms <= 64 && M == 1) {
      static const int32_t env_gu_m1_mult = []() -> int32_t {
        const char* ev = std::getenv("NEUTR_TMA_GATEUP_M1_MULT");
        if (ev == nullptr || ev[0] == '\0') return 2;
        const int v = std::atoi(ev);
        return std::max<int32_t>(1, std::min<int32_t>(v, 4));
      }();
      mult = env_gu_m1_mult;
    }
    const int32_t target = effective_sms() * mult;
    return std::max<int32_t>(1, (n_inter_tiles > 0) ? std::min<int32_t>(target, n_inter_tiles) : target);
  }

  // DFlash-2 Fused W2-202K Top-64 CTA count (3 CTAs/SM up to cap=512: 144 on GB10, 510 on RTX 5090!)
  inline int32_t w2_fused_ctas(int32_t n_tiles, int32_t cap = 512) const noexcept {
    const int32_t target = std::min<int32_t>(effective_sms() * 3, cap);
    return std::max<int32_t>(1, (n_tiles > 0) ? std::min<int32_t>(target, n_tiles) : target);
  }

  // Attention M=1 split-K count (2 KV heads x splits CTAs):
  //   - GB10 (48 SMs): <=256->4, <=1024->12, <=4096->24, >4096->48 (identical to Wave 4!)
  //   - RTX 5090 (170 SMs): <=256->14, <=1024->42, <=4096->64, >4096->64 (128 CTAs!)
  inline int32_t attn_m1_splits(int32_t eff_ctx, int32_t max_splits) const noexcept {
    const int32_t sms = effective_sms();
    int32_t ns = 1;
    if (eff_ctx <= 256)       ns = std::max<int32_t>(1, sms / 12);
    else if (eff_ctx <= 1024) ns = std::max<int32_t>(1, sms / 4);
    else if (eff_ctx <= 4096) ns = std::max<int32_t>(1, sms / 2);
    else                      ns = std::max<int32_t>(1, sms);
    return std::min<int32_t>(ns, max_splits);
  }

  // Attention M=2..16 target CTA count (1x/2x/3x effective_sms -> 48/96/144 on GB10, 170/340/510 on 5090!)
  inline int32_t attn_mb_target_ctas(int32_t eff_ctx) const noexcept {
    const int32_t sms = effective_sms();
    if (eff_ctx <= 512)  return sms;
    if (eff_ctx <= 4096) return sms * 2;
    return sms * 3;
  }

  // Multi-CTA Gumbel-Max / ZE / MZE / CascadeDF2 verifier splits:
  //   - GB10 (48 SMs):  Tree-16 B=1 -> 3 (48 CTAs), Tree-32 B=1 -> 2 (64 CTAs)
  //   - 5090 (170 SMs): Tree-16 B=1 -> 11 (176 CTAs), Tree-32 B=1 -> 6 (192 CTAs)
  inline int32_t verify_gumbel_splits(
      int32_t batch_size, int32_t nodes_per_seq, int32_t max_splits) const noexcept {
    const int32_t base = std::max<int32_t>(1, batch_size * nodes_per_seq);
    const int32_t want = (effective_sms() + base - 1) / base;
    return std::max<int32_t>(1, std::min<int32_t>(want, max_splits));
  }

  // Recommended L2 persisting cache carveout:
  //   - Disabled by default on <= 32 MiB L2 (GB10 24 MiB L2) unless GLIMMER_L2_PERSIST=1
  //   - 48 MiB on RTX 5090 (96 MiB L2), 25 MiB on RTX 4090 (72 MiB L2)
  //   - Env override: NEUTR_L2_PERSIST_MB=<MB> (0 disables; positive caps at persisting_l2_max_bytes)
  inline size_t recommended_l2_persist_bytes() const noexcept {
    if (!l2_persist_enabled || persisting_l2_max_bytes == 0) return 0;
    static const int32_t env_mb = []() -> int32_t {
      const char* ev = std::getenv("NEUTR_L2_PERSIST_MB");
      if (ev == nullptr || ev[0] == '\0') return -1;
      const int v = std::atoi(ev);
      if (v < 0) return -1;
      return std::min<int>(v, 4096);
    }();
    if (env_mb == 0) return 0;
    size_t target = l2_cache_bytes / 2;
    if (env_mb > 0) {
      target = static_cast<size_t>(env_mb) << 20;
    } else if (l2_cache_bytes >= (100ULL << 20)) {
      target = 40ULL << 20;
    } else if (l2_cache_bytes >= (64ULL << 20)) {
      target = std::min<size_t>(target, 48ULL << 20);
    } else if (l2_cache_bytes >= (40ULL << 20)) {
      target = std::min<size_t>(target, 25ULL << 20);
    } else {
      target = std::min<size_t>(target, 12ULL << 20);
    }
    return std::min<size_t>(persisting_l2_max_bytes, target);
  }

  // Safely pin a contiguous hot buffer (e.g. Slot-0 Global NoPE KV / activation slab)
  // in persisting L2 so 12.82 GiB of L2::evict_first base weights never evict it.
  // Strictly 0.000000 KL (pure cache hint). No-op on devices without persisting L2.
  inline size_t apply_l2_persistence_window(
      cudaStream_t stream, void* base_ptr, size_t num_bytes, float hit_ratio = 1.0f) const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    if (cs != cudaStreamCaptureStatusNone) return 0;

    const size_t persist_bytes = recommended_l2_persist_bytes();
    if (persist_bytes == 0 || base_ptr == nullptr || num_bytes == 0) return 0;
    const size_t max_win = (access_policy_max_window > 0) ? access_policy_max_window : persist_bytes;
    const size_t win_bytes = std::min<size_t>({num_bytes, persist_bytes, max_win});
    if (win_bytes == 0) return 0;

    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, persist_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = base_ptr;
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = std::max<float>(0.0f, std::min<float>(hit_ratio, 1.0f));
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) != cudaSuccess) {
      (void)cudaGetLastError();
      return 0;
    }
    return win_bytes;
  }

  inline void reset_l2_persistence_window(cudaStream_t stream) const noexcept {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    if (cs != cudaStreamCaptureStatusNone) return;

    if (!l2_persist_enabled || persisting_l2_max_bytes == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    (void)cudaGetLastError();
  }
};

inline GlimmerDeviceProfile& glimmer_device_profile_mutable(int32_t dev_id = -1) noexcept {
  static std::mutex           s_mu;
  static GlimmerDeviceProfile s_cache[kMaxCachedDevices]{};
  static std::atomic<bool>    s_ready[kMaxCachedDevices]{};

  int32_t d = dev_id;
  if (d < 0) {
    int cur = 0;
    if (cudaGetDevice(&cur) == cudaSuccess) d = cur;
    else d = 0;
  }
  if (d < 0 || d >= kMaxCachedDevices) d = 0;

  if (s_ready[d].load(std::memory_order_acquire)) {
    return s_cache[d];
  }

  std::lock_guard<std::mutex> lk(s_mu);
  if (s_ready[d].load(std::memory_order_relaxed)) {
    return s_cache[d];
  }

  GlimmerDeviceProfile p{};
  p.device_id = d;
  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
    p.num_sms                  = std::max<int32_t>(1, prop.multiProcessorCount);
    p.major                    = prop.major;
    p.minor                    = prop.minor;
    p.integrated               = prop.integrated;
    p.sm_arch_tag              = prop.major * 10 + prop.minor;
    p.l2_cache_bytes           = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : (24ULL << 20);
    p.persisting_l2_max_bytes  = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    p.access_policy_max_window = static_cast<size_t>(prop.accessPolicyMaxWindowSize);
    p.smem_per_sm_bytes        = static_cast<size_t>(prop.sharedMemPerMultiprocessor);
    int optin_smem = 0;
    if (cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) == cudaSuccess && optin_smem > 0) {
      p.max_optin_smem_bytes   = static_cast<size_t>(optin_smem);
    } else {
      (void)cudaGetLastError();
      p.max_optin_smem_bytes   = (p.smem_per_sm_bytes >= (200ULL << 10)) ? 232448ULL : 101376ULL;
    }
    // Warp-level mma.sync.aligned.m16n8k64.kind::mxf4nvf4 is sm_120a / sm_121a (cc 12.x) ONLY.
    p.has_sm12x_fp4_mma        = (prop.major == 12);
    p.has_sm12x_cublaslt_nvfp4 = (prop.major == 12 && prop.minor == 0);
    // Blackwell (cc >= 9.0) PDL (griddepcontrol / ProgrammaticStreamSerialization), TMA (cp.async.bulk), mbarrier
    p.has_pdl_tma              = (prop.major >= 9);
  } else {
    (void)cudaGetLastError();
  }

  if (const char* ev = std::getenv("GLIMMER_CTAS_OVERRIDE")) {
    const int v = std::atoi(ev);
    if (v > 0) p.env_ctas_override = v;
  }

  const char* ev_l2 = std::getenv("GLIMMER_L2_PERSIST");
  if (ev_l2 != nullptr) {
    p.l2_persist_enabled = (std::atoi(ev_l2) != 0);
  } else {
    // Enable automatically on large-L2 discrete GPUs (RTX 5090 96 MiB L2)
    p.l2_persist_enabled = (p.persisting_l2_max_bytes > 0) && (p.l2_cache_bytes >= (40ULL << 20));
  }

  s_cache[d] = p;
  s_ready[d].store(true, std::memory_order_release);
  return s_cache[d];
}

inline const GlimmerDeviceProfile& glimmer_device_profile(int32_t dev_id = -1) noexcept {
  return glimmer_device_profile_mutable(dev_id);
}

// P1-7 / NEW-P2-4: Non-sticky Green Context / Locality Domain SM quota override.
// Preserves physical hardware `p.num_sms` (so chip-tier checks like `num_sms > 64` remain
// exact on 170-SM GPUs even under a small quota!) while steering persistent grid sizers via
// `p.effective_sms()`. Pass `eff_sms <= 0` on handle teardown to restore full physical SMs.
inline void set_sm_quota_override(int32_t dev_id, int32_t eff_sms) noexcept {
  GlimmerDeviceProfile& p = glimmer_device_profile_mutable(dev_id);
  if (eff_sms <= 0 || eff_sms >= p.num_sms) {
    p.effective_num_sms = 0;
  } else {
    p.effective_num_sms = eff_sms;
  }
}

}  // namespace glimmer_hw

#endif  // STRATA_GLIMMER_DEVICE_PROFILE_CUH
