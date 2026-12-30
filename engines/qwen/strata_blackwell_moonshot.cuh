// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// NeuTR Strata sm_121a Blackwell L2 Pinning & Fused HC Kernels
//
// 100% Strictly Lossless (0.0 KL, unsafe_excess == 0.0, exact greedy parity)
// default-ON primitives for NVIDIA GB10 (cc 12.1, 48 SMs, 24 MiB L2, 18 MiB
// persisting L2, 241 GB/s STREAM, CUDA 13.0):
//
//  1) StrataL2PinManager (STRATA_NO_L2_PIN=1 kill-switch):
//     - Reserves full min(18 MiB, persistingL2CacheMaxSize) persisting L2.
//     - Pins B=1 contiguous GDN recurrent state S (hitRatio=1.0, Persisting,
//       missProp=Normal) BEFORE CUDA-Graph / SpecDevLoop launch (never inside
//       capture!) paired with explicit PTX L2::evict_first on cold MoE weights.
//     - Extends prefill L2 activation pinning (moe_nv_in.q) to NVFP4 MoE.
//
//  2) High-BW sm_121a HyperConnection (HC_DOWN + HC_UP) Kernels
//     (STRATA_NO_M9_HC=1 kill-switch):
//     - k_m9_hc_down_inject_silu_q8p_v8<BM, K_BLKS>:
//       * BM=1 (K_BLKS=256): 2-row register-pipelined 256-bit v8.b32
//         L2::evict_first + 32 KiB XOR-swizzled SMEM x + w_inj first + PDL
//         (~0.961 ms @ 193.3 GB/s across 81 layers on GB10!).
//       * BM=2,3 (K_BLKS=128/64): Tiled XOR-swizzled SMEM x + coalesced
//         L2::evict_first + w_inj first + PDL.
//     - k_m9_hc_up_gate_collapse_q8p_cp2<BM, MAX_RB, MAX_LO4>:
//       * Tight 17.4 KiB SMEM (RB<=272) + exact 128-CTA contiguous grid +
//         cp.async.cg L2::evict_first + weight tile-0 prefetch before PDL wait
//         (~0.913 ms @ 197.6 GB/s; combined M=1 HC = 1.806 ms @ 202.8 GB/s!).
//     - k_m9_hc_down_f16in_sk_t / k_m9_hc_down_sk_reduce_silu /
//       k_m9_hc_up_f16in_d16_t (+ BF16 / BF16-P5 counterparts):
//       * Wave-0 w_inj placement (blockIdx.x == 0), true cp_async_wait<1>()
//         overlap, L2::evict_first on HC weights, skip redundant d_mixed FP32
//         write when !need_mixed_f32, full PDL chain (Norm->Down->Reduce->Up).
//
//  3) Opt-in Native Blackwell m16n8k64.kind::mxf4nvf4 OTF-Quant Prefill Kernel
//     (STRATA_FP4_ACT_PREFILL=1, OFF by default because on-the-fly FP16->NVFP4
//     activation quantization has measured max|dL|=0.0201 / 2.51% rel err).
// =============================================================================

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata {

static inline bool strata_no_hc_turbo() {
  // Kill-switch for Q8_P HC turbo kernels (STRATA_NO_HC_TURBO=1 reverts to baseline M9_HC path).
  static const bool v = []() {
    const char* ev = getenv("STRATA_NO_HC_TURBO");
    return (ev && atoi(ev) != 0);
  }();
  return v;
}

static inline int strata_hc_down_1pass_tc_rcta() {
  // Controls k_m9_hc_down_q8p_1pass_tc<BM> mode via gridDim.x without modifying callers:
  //   STRATA_HC_DOWN_1PASS_TC=0 (default)   -> fast coalesced REG R=1 (256 + inj CTAs; 4t/blk uint2+uint4)
  //   STRATA_HC_DOWN_1PASS_TC=v8|sc0|-1     -> legacy 1t/blk v8.b32 R=1 w/ x_h prefetch (256+1 + inj CTAs)
  //   STRATA_HC_DOWN_1PASS_TC=r2|reg2|-2    -> fast coalesced REG R=2 (128+1 + inj CTAs, 1 wave on 170 SMs)
  //   STRATA_HC_DOWN_1PASS_TC=r4|reg4|-4    -> fast coalesced REG R=4 (64+1 + inj CTAs, 4x less x_h L2)
  //   STRATA_HC_DOWN_1PASS_TC=r8|reg8|-8    -> fast coalesced REG R=8 (32+1 + inj CTAs, 8x less x_h L2)
  //   STRATA_HC_DOWN_1PASS_TC=1|2           -> opt-in Tensor Core R_CTA=2 (128 + inj CTAs)
  //   STRATA_HC_DOWN_1PASS_TC=4             -> opt-in Tensor Core R_CTA=4 (64 + inj CTAs)
  //   STRATA_HC_DOWN_1PASS_TC=8             -> opt-in Tensor Core R_CTA=8 (32 + inj CTAs)
  // Positive return value means exact (down_rows / r_cta) CTAs; negative means (down_rows / -r_cta) + 1
  // sentinel CTA so REG/v8 paths dispatch without overlapping TC grid sizes.
  static const int v = []() -> int {
    const char* ev = getenv("STRATA_HC_DOWN_1PASS_TC");
    if (!ev || !ev[0]) return 1;
    if (ev[0] == 'n' || ev[0] == 'N') return 1;
    if (ev[0] == 'v' || ev[0] == 'V' || ev[0] == 's' || ev[0] == 'S') return -1;
    if (ev[0] == 'r' || ev[0] == 'R') {
      const char* p = ev + 1;
      if ((p[0] == 'e' || p[0] == 'E') && (p[1] == 'g' || p[1] == 'G')) p += 2;
      const int r = atoi(p);
      if (r == 2) return -2;
      if (r == 4) return -4;
      if (r == 8) return -8;
      return 1;
    }
    const int n = atoi(ev);
    if (n == -1) return -1;
    if (n == -2) return -2;
    if (n == -4) return -4;
    if (n == -8) return -8;
    if (n <= 0) return 1;
    if (n == 4) return 4;
    if (n == 8) return 8;
    return 2;
  }();
  return v;
}

static inline bool strata_hc_down_splitk_enabled() {
  // Enables standalone 0-spill Split-K16 FP32-L1 Q8_P HC_DOWN kernel (default ON; STRATA_HC_DOWN_SPLITK=0 disables).
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_DOWN_SPLITK");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

static inline bool strata_hc_down_splitk_pdl_enabled() {
  // V16.1: Default ON on Blackwell (strata_pdl_hw_supported(), sm_120a+/sm_121a+)
  // independent of global STRATA_PDL, and automatically OFF on Ampere/Ada (sm_86/sm_89).
  // Override via STRATA_HC_DOWN_SPLITK_PDL=0|1; global kill-switch STRATA_NO_PDL=1 disables it.
  static const bool v = []() {
#ifndef STRATA_HIP_AMD
    if (const char* no_ev = getenv("STRATA_NO_PDL"); no_ev && atoi(no_ev) != 0) return false;
    const char* ev = getenv("STRATA_HC_DOWN_SPLITK_PDL");
    if (ev && ev[0]) return atoi(ev) != 0;
    return strata_pdl_hw_supported();
#else
    return false;
#endif
  }();
  return v;
}

static inline int strata_hc_down_splitk_sk() {
  // Split-K factor for k_m9_hc_down_q8p_splitk_f32l1: 16 (default) or 8 (256/264 CTAs).
  // Single-build A/B via STRATA_HC_DOWN_SK=8|16 (accepts STRATA_HC_DOWN_SPLITK_SK as alias).
  static const int v = []() {
    const char* ev = getenv("STRATA_HC_DOWN_SK");
    if (!ev || !ev[0]) ev = getenv("STRATA_HC_DOWN_SPLITK_SK");
    return (ev && ev[0] && atoi(ev) == 8) ? 8 : 16;
  }();
  return v;
}

static inline bool strata_hc_down_r32_b512_enabled() {
  // V15: R_CTA=32, SK=16 HC_DOWN (grid=(9, 16)=144 CTAs <= 170 SMs on RTX 5090).
  // Eliminates wave-4 spill, 4x x_h L2 amplification, d_cnt 32->8, and w_inj straggler tail.
  // Default ON on Blackwell (cc >= 120, >= 144 SMs) when SK==16; override STRATA_HC_DOWN_R32_B512=0|1.
  // [NEW-P2-4] Read strata_qwen_effective_num_sms() dynamically across SM-quota / handle changes.
  static const int env_ov = []() {
    const char* ev = getenv("STRATA_HC_DOWN_R32_B512");
    return (ev && ev[0]) ? ((atoi(ev) != 0) ? 1 : 0) : -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
#ifndef STRATA_HIP_AMD
  return strata_cuda_cc_major_minor() >= 120 && strata_qwen_effective_num_sms() >= 144;
#else
  return false;
#endif
}

static inline bool strata_hc_up_d16_enabled() {
  // V15: Widen k_m9_hc_up_q8p_soa_tc (BM >= 2) to 16 dims/CTA (128 CTAs for H=2048 vs 512 CTAs)
  // to eliminate 4x s_lo_h L2 amplification and 4x xn_ptr/mixed_h sector overfetch/RMW.
  // Default ON; override STRATA_HC_UP_D16=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_UP_D16");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

static inline bool strata_hc_fuse_down_up_enabled() {
  // V15: Single-grid fused R_CTA=32 hc_down (+ inj) + D16 hc_up (grid=144 CTAs <= 170 SMs,
  // CUDA-Graph-safe occupancy-checked atomic barrier, no cudaLaunchCooperativeKernel).
  // Default ON when eligible; override STRATA_HC_FUSE_DOWN_UP=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_FUSE_DOWN_UP");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

static inline bool strata_hc_fuse_wup_after_bar() {
  // V15.4: A/B toggle for Phase-2 w_up/sc/xn prefetch placement in k_m9_hc_fused_down_up_q8p.
  // 0 (default): prefetch before bar_rg wait; 1: prefetch after bar_rg wait + __syncthreads().
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_FUSE_WUP_POS");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return v;
}

static inline bool strata_hc_v17_2k_enabled() {
  // V17.1: 2-Kernel PDL Register-Native MMA HC Q8_P (0 B weight SMEM, 1088 B/tile MMA layout).
  // Default ON on Blackwell (sm_120a/sm_121a) and sm_86+ high-SM GPUs (cc >= 86 && sms >= 80: RTX 3090/4090/5090);
  // override STRATA_HC_V17_2K=0|1. Note: USE_PDL is gated by strata_hc_down_splitk_pdl_enabled() (false on cc < 90).
  // [NEW-P2-4] Evaluate strata_qwen_effective_num_sms() dynamically across SM-quota / handle changes.
#ifndef STRATA_HIP_AMD
  if (strata_no_hc_turbo()) return false;
  static const int env_ov = []() {
    const char* ev = getenv("STRATA_HC_V17_2K");
    return (ev && ev[0]) ? ((atoi(ev) != 0) ? 1 : 0) : -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
  const int cc = strata_cuda_cc_major_minor();
  return (cc >= 90) || (cc >= 86 && strata_qwen_effective_num_sms() >= 80);
#else
  return false;
#endif
}

static inline bool strata_hc_v17_fuse_comb_enabled() {
  // V17.1: Fuse Phase-0 Combine+RMSNorm (mode 1 attn->ffn, mode 2 moe+shexp->next_attn) directly
  // into SK=16 k_v17_hc_down_q8p_mma_reg (256/272 CTAs, occupancy-gated, strict 0-ULP Phase 0).
  // Default ON when V17_2K is enabled; override STRATA_HC_V17_FUSE_COMB=0|1 (STRATA_HC_FUSE_COMB=0 also disables).
#ifndef STRATA_HIP_AMD
  static const bool v = []() {
    if (!strata_hc_v17_2k_enabled()) return false;
    if (const char* fc = getenv("STRATA_HC_FUSE_COMB"); fc && fc[0] && atoi(fc) == 0) return false;
    const char* ev = getenv("STRATA_HC_V17_FUSE_COMB");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
#else
  return false;
#endif
}

static inline bool strata_hc_v16_fuse_comb_enabled() {
  // V15.5: Opt-in Phase-0 Combine+RMSNorm fusion inside k_m9_hc_fused_down_up_q8p (FUSE_COMB=1|2).
  // Default false for safe A/B; override STRATA_HC_FUSE_COMB=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_FUSE_COMB");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return v;
}

static inline bool strata_hc_fuse_comb_enabled() {
  // True when either V17.1 FUSE_COMB (default ON with V17_2K) or V16 opt-in STRATA_HC_FUSE_COMB=1 is active.
  return strata_hc_v16_fuse_comb_enabled() || strata_hc_v17_fuse_comb_enabled();
}

static inline bool strata_hc_fuse_b256_enabled() {
  // V15.6/V16.0 Upgrade C: Opt-in R_CTA=16, 8 dims/CTA, b=256 fused HC_DOWN+HC_UP kernel (PDL-capable).
  // Default false for safe A/B; override STRATA_HC_FUSE_B256=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_FUSE_B256");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return v;
}

static inline size_t strata_hc_v17_mma_bytes(int32_t rows, int32_t cols) {
  return static_cast<size_t>(rows / 16) * static_cast<size_t>(cols / 64) * 1088ULL;
}

// Launch helper honoring STRATA_HC_DOWN_SPLITK_PDL=1 independently of global STRATA_PDL.
template <typename... KernelArgs, typename... CallArgs>
static inline void strata_hc_launch_pdl(
    void (*kernel)(KernelArgs...),
    dim3 grid, dim3 block, size_t dyn_smem, cudaStream_t stream,
    CallArgs&&... args) {
  static_assert(sizeof...(KernelArgs) == sizeof...(CallArgs),
                "strata_hc_launch_pdl requires all explicit kernel arguments");
  if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
#if !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12000
  if (strata_pdl_hw_supported()) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = dyn_smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t ex_err = cudaLaunchKernelEx(
        &cfg, kernel, static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
    if (ex_err == cudaSuccess) return;
    static bool s_logged_hc_pdl_err = false;
    if (!s_logged_hc_pdl_err) {
      s_logged_hc_pdl_err = true;
      fprintf(stderr, "[STRATA-HC-PDL] cudaLaunchKernelEx failed (%s); falling back to <<<>>>\n",
              cudaGetErrorString(ex_err));
    }
  }
#endif
  kernel<<<grid, block, dyn_smem, stream>>>(static_cast<KernelArgs>(std::forward<CallArgs>(args))...);
}

static inline bool strata_hc_fuse_moe_red_enabled() {
  // V15.6: Fold k_moe_weighted_reduce_f4 into FUSE_COMB=2 Phase 0 (default ON when FUSE_COMB=1).
  // Override STRATA_HC_FUSE_MOE_RED=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_FUSE_MOE_RED");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

struct StrataHcFuseCombArgs {
  int32_t      mode = 0;               // 0=none, 1=attn->ffn hc_combine_rmsnorm, 2=ffn->next_attn moe_shexp
  float*       res_hc = nullptr;
  const float* block_out = nullptr;
  bool         block_out_is_fp16 = false;
  const float* moe_w = nullptr;        // optional weight for mode==2, k==1 (nullptr => 1.0f)
  const float* shexp_out = nullptr;    // mode==2 only
  bool         shexp_out_is_fp16 = false;
  const float* shexp_gate_s = nullptr; // mode==2 only
  const float* inject = nullptr;
  const float* next_gamma = nullptr;
  __half*      y_xn_h = nullptr;       // destination d_xn cast to __half* (H==2048, hc==4)
  float        eps = 0.0f;
  const float* moe_down_tmp = nullptr; // mode==2 folded k_moe_weighted_reduce_f4 input [M, moe_k, H]
  const float* moe_sel_w = nullptr;    // mode==2 folded k_moe_weighted_reduce_f4 weights [M, moe_k]
  int32_t      moe_k = 1;              // >1 folds ascending k=0..moe_k-1 fmaf into Phase 0
  int32_t      moe_inter_h = 0;        // optional H metadata (2048 when folded)
};

static inline bool strata_no_m9_hc() {
  // Empirical GB10 (48 SMs, 24 MiB L2) ablation: M9_HC regressed M=8 prose/code acceptance (-13% AccRate)
  // -> keep default OFF on <80 SMs (GB10). Auto-enable on high-SM GPUs (sms >= 80: RTX 3090/4090/5090).
  // Override: STRATA_M9_HC=0|1 or STRATA_NO_M9_HC=1.
  // [NEW-P2-4] Evaluate strata_qwen_effective_num_sms() dynamically across SM-quota / handle changes.
  static const int env_ov = []() {
    if (const char* no_ev = getenv("STRATA_NO_M9_HC"); no_ev && atoi(no_ev) != 0) return 1;
    if (const char* on_ev = getenv("STRATA_M9_HC"); on_ev && on_ev[0]) return (atoi(on_ev) == 0) ? 1 : 0;
    return -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
#ifndef STRATA_HIP_AMD
  return !(strata_qwen_effective_num_sms() >= 80);
#else
  return true;
#endif
}

static inline bool strata_use_m9_hc_bm1() {
  // Auto-enable M9_HC (v8.b32 + cp2 + L2::evict_first) strictly for BM==1 on large-L2 high-SM GPUs
  // (sms >= 80 && l2CacheSize >= 48 MiB); leaves GB10 (48 SMs, 24 MiB L2) and M > 1 untouched.
  // Override: STRATA_M9_HC=0|1 or STRATA_NO_M9_HC=1.
  // [NEW-P2-4] Evaluate strata_qwen_effective_num_sms() dynamically across SM-quota / handle changes.
  static const int env_ov = []() {
    if (const char* no_ev = getenv("STRATA_NO_M9_HC"); no_ev && atoi(no_ev) != 0) return 0;
    if (const char* on_ev = getenv("STRATA_M9_HC"); on_ev && on_ev[0]) return (atoi(on_ev) != 0) ? 1 : 0;
    return -1;
  }();
  if (env_ov >= 0) return env_ov != 0;
#ifndef STRATA_HIP_AMD
  return strata_qwen_effective_num_sms() >= 80 && strata_cuda_l2_cache_bytes() >= (48 << 20);
#else
  return false;
#endif
}

static inline bool strata_no_l2_pin() {
  // Empirical GB10 (24 MiB L2) ablation: reserving 18 MiB out of 24 MiB L2 for GDN S starved dense/KV/DFlash2 (-15.3% E2E).
  // Large-L2 GPUs (>=48 MiB: RTX 5090 96 MiB) auto-enable persisting L2 capped at <=25% of L2
  // (<=18 MiB on RTX 5090). Override: STRATA_L2_PIN=0|1 or STRATA_NO_L2_PIN=1.
  static const bool v = []() {
    if (const char* no_ev = getenv("STRATA_NO_L2_PIN"); no_ev && atoi(no_ev) != 0) return true;
    if (const char* on_ev = getenv("STRATA_L2_PIN"); on_ev && on_ev[0]) return atoi(on_ev) == 0;
#ifndef STRATA_HIP_AMD
    return strata_cuda_l2_cache_bytes() < (48 << 20);
#else
    return true;
#endif
  }();
  return v;
}

// =============================================================================
// 1. Hardware Persisting L2 Pin Manager (GB10 18 MiB Persisting L2)
// =============================================================================
struct StrataL2PinManager {
  bool   active       = false;
  size_t budget_bytes = 0;
  size_t max_win_bytes = 0;
  void*  default_base  = nullptr;
  size_t default_bytes = 0;

  // Per-stream last-applied window cache (avoids redundant driver ioctls)
  cudaStream_t       last_stream = nullptr;
  const void*        last_base   = nullptr;
  size_t             last_bytes  = 0;
  cudaAccessProperty last_miss   = cudaAccessPropertyNormal;

  size_t init(int dev, void* def_base, size_t def_bytes,
              cudaStream_t primary_stream, cudaStream_t aux_stream = nullptr) {
    active = false;
    budget_bytes = 0;
    max_win_bytes = 0;
    default_base = def_base;
    default_bytes = def_bytes;
    last_stream = nullptr;
    last_base = nullptr;
    last_bytes = 0;
    last_miss = cudaAccessPropertyNormal;

#ifndef STRATA_HIP_AMD
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.persistingL2CacheMaxSize <= 0) {
      return 0;
    }
    const size_t hw_persist = static_cast<size_t>(prop.persistingL2CacheMaxSize);
    max_win_bytes = (prop.accessPolicyMaxWindowSize > 0)
        ? static_cast<size_t>(prop.accessPolicyMaxWindowSize) : hw_persist;
    const size_t def_pin = std::min<size_t>(def_bytes, hw_persist);
    default_bytes = def_pin;

    if (strata_no_l2_pin()) {
      // Do not lock persisting L2 on small-L2 GPUs (<48 MiB, e.g. RTX 3090 6 MiB) or when disabled.
      const size_t legacy_lim = 0;
      budget_bytes = legacy_lim;
      (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, legacy_lim);
      return legacy_lim;
    }

    // Reserve persisting L2 up to 18 MiB (GB10 exposes exactly 18,874,368 B).
    // On large-L2 GPUs (>=48 MiB), cap at <=25% of l2CacheSize (<=18 MiB on RTX 5090 96 MiB)
    // so dense/KV/DFlash2 keep >=75% of L2.
    const size_t l2_bytes = (prop.l2CacheSize > 0) ? static_cast<size_t>(prop.l2CacheSize) : 0;
    const size_t l2_cap = (l2_bytes >= (48ULL << 20))
        ? std::min<size_t>(18ULL << 20, l2_bytes >> 2)
        : (18ULL << 20);
    const size_t target_lim = (l2_bytes >= (48ULL << 20))
        ? std::min<size_t>(l2_cap, hw_persist)
        : std::min<size_t>(std::max<size_t>(def_pin, l2_cap), hw_persist);
    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, target_lim) == cudaSuccess) {
      budget_bytes = target_lim;
      default_bytes = std::min<size_t>(default_bytes, target_lim);
      active = true;
      if (primary_stream) pin_default(primary_stream);
      if (aux_stream && def_base && def_pin > 0) {
        cudaStreamAttrValue sattr{};
        sattr.accessPolicyWindow.base_ptr = def_base;
        sattr.accessPolicyWindow.num_bytes = def_pin;
        sattr.accessPolicyWindow.hitRatio = 1.0f;
        sattr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        sattr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        (void)cudaStreamSetAttribute(aux_stream, cudaStreamAttributeAccessPolicyWindow, &sattr);
      }
    }
    return budget_bytes;
#else
    (void)dev; (void)primary_stream; (void)aux_stream;
    return 0;
#endif
  }

  inline void pin_window(
      cudaStream_t stream, const void* base, size_t bytes,
      cudaAccessProperty miss_prop = cudaAccessPropertyNormal) {
#ifndef STRATA_HIP_AMD
    if (!active || strata_no_l2_pin() || !stream || !base || bytes == 0 || budget_bytes == 0) return;
    // CRITICAL: Never invoke cudaStreamSetAttribute during CUDA Graph stream capture!
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      return;
    }
    const size_t win_bytes = std::min<size_t>(bytes, std::min<size_t>(budget_bytes, max_win_bytes));
    if (win_bytes == 0) return;
    if (stream == last_stream && base == last_base && win_bytes == last_bytes && miss_prop == last_miss) {
      return;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(base);
    attr.accessPolicyWindow.num_bytes = win_bytes;
    attr.accessPolicyWindow.hitRatio  = 1.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = miss_prop;
    if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr) == cudaSuccess) {
      last_stream = stream;
      last_base   = base;
      last_bytes  = win_bytes;
      last_miss   = miss_prop;
    }
#else
    (void)stream; (void)base; (void)bytes; (void)miss_prop;
#endif
  }

  // Pin B=1 contiguous GDN recurrent state S (first min(18 MiB, gdn_bytes) at hitRatio=1.0).
  // Empirical GB10 microbench: hitProp=Persisting + missProp=Normal + explicit PTX L2::evict_first
  // on cold MoE weights beats missProp=Streaming because hot activations/norms stay in remaining L2!
  inline void pin_gdn_state(cudaStream_t stream, const void* gdn_base, size_t gdn_bytes) {
    pin_window(stream, gdn_base, gdn_bytes, cudaAccessPropertyNormal);
  }

  // Pin prefill MoE NVFP4 input activations while streaming 256 cold experts through L2.
  inline void pin_moe_prefill_x(cudaStream_t stream, const void* x_q, size_t bytes) {
    pin_window(stream, x_q, bytes, cudaAccessPropertyStreaming);
  }

  // Restore default spline-table persisting window (used for multi-slot B>=2 or after prefill MoE).
  inline void pin_default(cudaStream_t stream) {
    if (default_base && default_bytes > 0) {
      pin_window(stream, default_base, default_bytes, cudaAccessPropertyNormal);
    } else {
      reset(stream);
    }
  }

  inline void reset(cudaStream_t stream) {
#ifndef STRATA_HIP_AMD
    if (!active || !stream) return;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
      return;
    }
    if (stream == last_stream && last_bytes == 0) return;
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.num_bytes = 0;
    (void)cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    last_stream = stream;
    last_base   = nullptr;
    last_bytes  = 0;
    last_miss   = cudaAccessPropertyNormal;
#else
    (void)stream;
#endif
  }
};

// =============================================================================
// 2. High-BW sm_121a / sm_120a HyperConnection (HC_DOWN + HC_UP) Kernels (0.0 KL)
// =============================================================================
#ifndef STRATA_HIP_AMD

// Exact IEEE-754 int8x4 -> float4 via 0x4B000080 (2^23 + 128 = 8,388,736.0f) bias:
// 100% bit-exact for every int8 in [-128..127] on pure FP32 pipes (no I2F bottleneck!).
__device__ __forceinline__ float4 hc_i8x4_to_f4(uint32_t w) {
  constexpr float kBias = 8388736.0f;
  const uint32_t b0 = (w & 0xFFu) ^ 0x4B000080u;
  const uint32_t b1 = ((w >> 8) & 0xFFu) ^ 0x4B000080u;
  const uint32_t b2 = ((w >> 16) & 0xFFu) ^ 0x4B000080u;
  const uint32_t b3 = (w >> 24) ^ 0x4B000080u;
  return make_float4(
      __uint_as_float(b0) - kBias,
      __uint_as_float(b1) - kBias,
      __uint_as_float(b2) - kBias,
      __uint_as_float(b3) - kBias);
}

__device__ __forceinline__ uint32_t hc_atomic_add_acq_rel_u32(uint32_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t old;
  asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
               : "=r"(old) : "l"(addr) : "memory");
  return old;
#else
  return atomicAdd(addr, 1u);
#endif
}

__device__ __forceinline__ float hc_ld_cg_f32(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ float4 hc_ld_cg_f4(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
#else
  return *reinterpret_cast<const float4*>(p);
#endif
}

// Keep asm volatile (prevents hoisting above acquire.gpu / __syncthreads()) while dropping
// the "memory" clobber so cicc can pipeline independent SMEM stores and FP16 math across reads.
__device__ __forceinline__ uint4 hc_ld_cg_u4(const void* p) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint2 hc_ld_cg_u2(const void* p) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint2 v;
  asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];"
               : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
#else
  return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ uint32_t hc_ld_cg_u32(const void* p) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *reinterpret_cast<const uint32_t*>(p);
#endif
}

__device__ __forceinline__ __half hc_ld_cg_half(const __half* p) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint16_t v;
  asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return *reinterpret_cast<const __half*>(&v);
#else
  return *p;
#endif
}

__device__ __forceinline__ float hc_ld_cg_f32_nv(const float* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  float v;
  asm("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

__device__ __forceinline__ uint32_t hc_ld_acq_gpu_u32(const uint32_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
  return v;
#else
  return *reinterpret_cast<const volatile uint32_t*>(addr);
#endif
}

__device__ __forceinline__ void hc_st_rel_gpu_u32(uint32_t* addr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
#else
  *reinterpret_cast<volatile uint32_t*>(addr) = v;
  __threadfence();
#endif
}

__device__ __forceinline__ void hc_st_relaxed_gpu_u32(uint32_t* addr, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
#else
  *reinterpret_cast<volatile uint32_t*>(addr) = v;
#endif
}

__device__ __forceinline__ uint64_t hc_ld_acq_gpu_u64(const uint64_t* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned long long v;
  asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(addr) : "memory");
  return static_cast<uint64_t>(v);
#else
  return *reinterpret_cast<const volatile uint64_t*>(addr);
#endif
}

__device__ __forceinline__ void hc_st_rel_gpu_u64(uint64_t* addr, uint64_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  const unsigned long long vl = static_cast<unsigned long long>(v);
  asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(addr), "l"(vl) : "memory");
#else
  __threadfence();
  *reinterpret_cast<volatile uint64_t*>(addr) = v;
#endif
}

__device__ __forceinline__ void hc_nanosleep_short() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("nanosleep.u32 20;" ::: "memory");
#endif
}

// Exact lossless int8x2 -> half2 via 0x6400 (1024.0) IEEE-FP16 bias:
// (q ^ 0x80) in [0..255] -> [1024.0..1279.0] - 1152.0 = q in [-128..127].
// Leaves FP16 block scales unapplied so callers multiply in FP32 outside mma (0.000000 KL).
__device__ __forceinline__ uint32_t hc_i8x2_to_h2_exact_u32(uint16_t q2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  const uint32_t raw = __byte_perm(static_cast<uint32_t>(q2), 0x00000064u, 0x4140u) ^ 0x00800080u;
#else
  const uint32_t lo = (static_cast<uint32_t>(q2 & 0xFFu) ^ 0x80u) | 0x6400u;
  const uint32_t hi = (static_cast<uint32_t>(q2 >> 8)    ^ 0x80u) | 0x6400u;
  const uint32_t raw = lo | (hi << 16);
#endif
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t hc_i8x2_lo_to_h2_exact_u32(uint32_t q4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  const uint32_t raw = __byte_perm(q4, 0x00000064u, 0x4140u) ^ 0x00800080u;
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  return hc_i8x2_to_h2_exact_u32(static_cast<uint16_t>(q4 & 0xFFFFu));
#endif
}

__device__ __forceinline__ uint32_t hc_i8x2_hi_to_h2_exact_u32(uint32_t q4) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 530
  const uint32_t raw = __byte_perm(q4, 0x00000064u, 0x4342u) ^ 0x00800080u;
  const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&raw), __floats2half2_rn(1152.0f, 1152.0f));
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  return hc_i8x2_to_h2_exact_u32(static_cast<uint16_t>(q4 >> 16));
#endif
}

// Fast FP8 E4M3FN x2 -> FP16 x2 conversion:
// 1-cycle native PTX cvt.rn.f16x2.e4m3x2 on sm_89+/sm_120a; branchless sm_80/sm_86 fallback below sm_89.
__device__ __forceinline__ uint32_t hc_e4m3x2_to_h2_u32(uint16_t pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t h2_bits = 0u;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_bits) : "h"(pair));
  return h2_bits;
#else
  const __half2 h2 = fp8x2_e4m3_to_h2_sm80(pair);
  return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

// Bit-exact 0-ULP parallel pair sigmoid via tbl.direct (__ldg, 0 B SMEM, exact eval_sigmoid fallback).
// Matches eval_sigmoid() and eval_fast_sigmoid_smem() bit-for-bit (fmaf(x - k0, slope, v0)) and
// preserves identical guard telemetry without loading ~17.5 KiB/CTA of hints+segs into SMEM.
__device__ __forceinline__ void hc_eval_sigmoid_pair_exact(
    int is_neutr, const FastSplineTables& tbl,
    bool v0, float x0, bool v1, float x1,
    float& y0, float& y1, float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    if (v0) y0 = ref_sigmoid(x0);
    if (v1) y1 = ref_sigmoid(x1);
    return;
  }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const FastSplineMeta& meta = c_spline_meta[TBL_SIGMOID];
  if (__builtin_expect(tbl.direct != nullptr && meta.is_log == 0 && meta.pad1 != 0, 1)) {
    const float4* __restrict__ dir = reinterpret_cast<const float4*>(tbl.direct + meta.hint_off);
    const bool in0 = v0 && (x0 > meta.k_min && x0 < meta.k_max);
    const bool in1 = v1 && (x1 > meta.k_min && x1 < meta.k_max);
    float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (in0) {
      const int b0 = min(max(__float2int_rz((x0 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1);
      d0 = __ldg(dir + b0);
    }
    if (in1) {
      const int b1 = min(max(__float2int_rz((x1 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1);
      d1 = __ldg(dir + b1);
    }
    const bool hit0 = in0 && (x0 >= d0.x && x0 < d0.w);
    const bool hit1 = in1 && (x1 >= d1.x && x1 < d1.w);
    if (__builtin_expect(hit0, 1)) y0 = fmaf(x0 - d0.x, d0.z, d0.y);
    if (__builtin_expect(hit1, 1)) y1 = fmaf(x1 - d1.x, d1.z, d1.y);
    const bool miss0 = v0 && !hit0;
    const bool miss1 = v1 && !hit1;
    if (__builtin_expect(miss0 || miss1, 0)) {
      const FastSmemSplineRegs sr = load_fast_smem_spline_regs(TBL_SIGMOID);
      if (miss0) y0 = eval1_sigmoid_bl_l1_nofb(1, x0, sr, tbl, ex_acc, tl_acc);
      if (miss1) y1 = eval1_sigmoid_bl_l1_nofb(1, x1, sr, tbl, ex_acc, tl_acc);
    }
    return;
  }
#endif
  if (v0) y0 = eval_sigmoid(1, tbl, x0, ex_acc, tl_acc);
  if (v1) y1 = eval_sigmoid(1, tbl, x1, ex_acc, tl_acc);
}

// Bit-exact 0-ULP parallel 4-way sigmoid via tbl.direct (__ldg, 0 B SMEM, exact eval_sigmoid fallback).
// Issues all 4 bucket loads before evaluating hits/misses for 4-way ILP on BM=16.
__device__ __forceinline__ void hc_eval_sigmoid_4_exact(
    int is_neutr, const FastSplineTables& tbl,
    bool v0, float x0, bool v1, float x1,
    bool v2, float x2, bool v3, float x3,
    float& y0, float& y1, float& y2, float& y3,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    if (v0) y0 = ref_sigmoid(x0);
    if (v1) y1 = ref_sigmoid(x1);
    if (v2) y2 = ref_sigmoid(x2);
    if (v3) y3 = ref_sigmoid(x3);
    return;
  }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const FastSplineMeta& meta = c_spline_meta[TBL_SIGMOID];
  if (__builtin_expect(tbl.direct != nullptr && meta.is_log == 0 && meta.pad1 != 0, 1)) {
    const float4* __restrict__ dir = reinterpret_cast<const float4*>(tbl.direct + meta.hint_off);
    const bool in0 = v0 && (x0 > meta.k_min && x0 < meta.k_max);
    const bool in1 = v1 && (x1 > meta.k_min && x1 < meta.k_max);
    const bool in2 = v2 && (x2 > meta.k_min && x2 < meta.k_max);
    const bool in3 = v3 && (x3 > meta.k_min && x3 < meta.k_max);
    float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (in0) d0 = __ldg(dir + min(max(__float2int_rz((x0 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in1) d1 = __ldg(dir + min(max(__float2int_rz((x1 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in2) d2 = __ldg(dir + min(max(__float2int_rz((x2 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in3) d3 = __ldg(dir + min(max(__float2int_rz((x3 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    const bool hit0 = in0 && (x0 >= d0.x && x0 < d0.w);
    const bool hit1 = in1 && (x1 >= d1.x && x1 < d1.w);
    const bool hit2 = in2 && (x2 >= d2.x && x2 < d2.w);
    const bool hit3 = in3 && (x3 >= d3.x && x3 < d3.w);
    if (__builtin_expect(hit0, 1)) y0 = fmaf(x0 - d0.x, d0.z, d0.y);
    if (__builtin_expect(hit1, 1)) y1 = fmaf(x1 - d1.x, d1.z, d1.y);
    if (__builtin_expect(hit2, 1)) y2 = fmaf(x2 - d2.x, d2.z, d2.y);
    if (__builtin_expect(hit3, 1)) y3 = fmaf(x3 - d3.x, d3.z, d3.y);
    const bool miss0 = v0 && !hit0;
    const bool miss1 = v1 && !hit1;
    const bool miss2 = v2 && !hit2;
    const bool miss3 = v3 && !hit3;
    if (__builtin_expect(miss0 || miss1 || miss2 || miss3, 0)) {
      const FastSmemSplineRegs sr = load_fast_smem_spline_regs(TBL_SIGMOID);
      if (miss0) y0 = eval1_sigmoid_bl_l1_nofb(1, x0, sr, tbl, ex_acc, tl_acc);
      if (miss1) y1 = eval1_sigmoid_bl_l1_nofb(1, x1, sr, tbl, ex_acc, tl_acc);
      if (miss2) y2 = eval1_sigmoid_bl_l1_nofb(1, x2, sr, tbl, ex_acc, tl_acc);
      if (miss3) y3 = eval1_sigmoid_bl_l1_nofb(1, x3, sr, tbl, ex_acc, tl_acc);
    }
    return;
  }
#endif
  if (v0) y0 = eval_sigmoid(1, tbl, x0, ex_acc, tl_acc);
  if (v1) y1 = eval_sigmoid(1, tbl, x1, ex_acc, tl_acc);
  if (v2) y2 = eval_sigmoid(1, tbl, x2, ex_acc, tl_acc);
  if (v3) y3 = eval_sigmoid(1, tbl, x3, ex_acc, tl_acc);
}

// Bit-exact 0-ULP parallel 4-way SiLU via tbl.direct (__ldg, 0 B SMEM, exact eval_silu fallback).
__device__ __forceinline__ void hc_eval_silu_4_exact(
    int is_neutr, const FastSplineTables& tbl,
    float x0, float x1, float x2, float x3,
    float& y0, float& y1, float& y2, float& y3,
    float* ex_acc, float* tl_acc) {
  if (!is_neutr) {
    y0 = ref_silu(x0);
    y1 = ref_silu(x1);
    y2 = ref_silu(x2);
    y3 = ref_silu(x3);
    return;
  }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  const FastSplineMeta& meta = c_spline_meta[TBL_SILU];
  if (__builtin_expect(tbl.direct != nullptr && meta.is_log == 0 && meta.pad1 != 0, 1)) {
    const float4* __restrict__ dir = reinterpret_cast<const float4*>(tbl.direct + meta.hint_off);
    const bool in0 = (x0 > meta.k_min && x0 < meta.k_max);
    const bool in1 = (x1 > meta.k_min && x1 < meta.k_max);
    const bool in2 = (x2 > meta.k_min && x2 < meta.k_max);
    const bool in3 = (x3 > meta.k_min && x3 < meta.k_max);
    float4 d0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 d3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (in0) d0 = __ldg(dir + min(max(__float2int_rz((x0 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in1) d1 = __ldg(dir + min(max(__float2int_rz((x1 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in2) d2 = __ldg(dir + min(max(__float2int_rz((x2 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (in3) d3 = __ldg(dir + min(max(__float2int_rz((x3 - meta.k_min) * meta.inv_bw), 0), kFastHintBuckets - 1));
    if (__builtin_expect(in0 && x0 >= d0.x && x0 < d0.w, 1)) y0 = x0 * fmaf(x0 - d0.x, d0.z, d0.y);
    else                                                     y0 = eval_silu(1, tbl, x0, ex_acc, tl_acc);
    if (__builtin_expect(in1 && x1 >= d1.x && x1 < d1.w, 1)) y1 = x1 * fmaf(x1 - d1.x, d1.z, d1.y);
    else                                                     y1 = eval_silu(1, tbl, x1, ex_acc, tl_acc);
    if (__builtin_expect(in2 && x2 >= d2.x && x2 < d2.w, 1)) y2 = x2 * fmaf(x2 - d2.x, d2.z, d2.y);
    else                                                     y2 = eval_silu(1, tbl, x2, ex_acc, tl_acc);
    if (__builtin_expect(in3 && x3 >= d3.x && x3 < d3.w, 1)) y3 = x3 * fmaf(x3 - d3.x, d3.z, d3.y);
    else                                                     y3 = eval_silu(1, tbl, x3, ex_acc, tl_acc);
    return;
  }
#endif
  y0 = eval_silu(1, tbl, x0, ex_acc, tl_acc);
  y1 = eval_silu(1, tbl, x1, ex_acc, tl_acc);
  y2 = eval_silu(1, tbl, x2, ex_acc, tl_acc);
  y3 = eval_silu(1, tbl, x3, ex_acc, tl_acc);
}

__device__ __forceinline__ uint32_t hc_ldg_u32_safe(const uint8_t* p, bool a4) {
  if (a4) return ldg_u32(p);
  return static_cast<uint32_t>(__ldg(p + 0))
       | (static_cast<uint32_t>(__ldg(p + 1)) << 8)
       | (static_cast<uint32_t>(__ldg(p + 2)) << 16)
       | (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

__device__ __forceinline__ float2 hc_ldg_f32x2_safe(const uint8_t* p, bool a8) {
  if (a8) return __ldg(reinterpret_cast<const float2*>(p));
  const float* fp = reinterpret_cast<const float*>(p);
  return make_float2(__ldg(fp + 0), __ldg(fp + 1));
}

// 2A. M=1..3 Q8_P Fused HC_DOWN + HC_INJECT + Certified SiLU:
//   - BM=1, K_BLKS=256: 2-row register-pipelined 256-bit v8.b32 L2::evict_first +
//     32 KiB XOR-swizzled SMEM x + tile-0 DRAM weight prefetch BEFORE PDL wait!
//   - BM=2 (K_BLKS=128, 32 KiB) & BM=3 (K_BLKS=64, 24 KiB): Tiled SMEM x
//     amortized across all rows owned by the CTA + coalesced L2::evict_first + PDL!
//   - w_inj rows scheduled FIRST across CTAs 0..inj_rows-1 (zero wave-tail stragglers).
template <int BM, int K_BLKS>
__global__ __launch_bounds__(256, 3)
void k_m9_hc_down_inject_silu_q8p_v8(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    int32_t m_off, int32_t m_cnt,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ float4 s_x[BM][K_BLKS][8];
  __shared__ float s_wred[BM][8];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int eff_inj = (w_inj_ptr != nullptr && y_inj != nullptr && inj_rows > 0) ? inj_rows : 0;
  const int tot_rows = eff_inj + down_rows;
  const int nb32 = cols >> 5;
  const int cols4 = cols >> 2;
  const int sc_off = q8p_scale_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32 + static_cast<size_t>(m_off) * cols);

  if (static_cast<int>(blockIdx.x) >= tot_rows) return;

  auto f4dot_i8 = [](uint32_t w, float4 a, float s) -> float {
    s = fmaf(static_cast<float>(static_cast<int8_t>(w)),       a.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 8)),  a.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 16)), a.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 24)), a.w, s);
    return s;
  };

  float ex = 0.0f, tl = 0.0f;

  if constexpr (BM == 1 && K_BLKS == 256) {
    // Fast single-K-tile path (cols <= 8192): prefetch tile-0 weights (BOTH w_down and BF16 w_inj!) BEFORE PDL wait!
    const uint64_t ef_pol = strata_l2_evict_first_policy();
    const int tile0 = static_cast<int>(blockIdx.x);
    const bool inj_a16 = (eff_inj > 0) &&
        (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);
    uint4 qa0 = make_uint4(0u, 0u, 0u, 0u), qb0 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc0 = 0u;
    if (tile0 >= eff_inj && tid < nb32) {
      const uint8_t* rp0 = w_down_ptr + static_cast<size_t>(tile0 - eff_inj) * down_rb;
      ld_global_evict_first_256b(rp0 + (tid << 5), qa0, qb0);
      sc0 = ldg_cs_u16(reinterpret_cast<const uint16_t*>(rp0 + sc_off) + tid);
    } else if (tile0 < eff_inj && inj_qtype == GGML_BF16 && inj_a16 && tid < (cols >> 3)) {
      const uint8_t* irp0 = w_inj_ptr + static_cast<size_t>(tile0) * inj_rb;
      qa0 = ld_global_evict_first_u4(irp0 + (tid << 4), ef_pol);
      if (tid + 256 < (cols >> 3)) {
        qb0 = ld_global_evict_first_u4(irp0 + ((tid + 256) << 4), ef_pol);
      }
    }

    strata_pdl_wait();

    // Load full x_f32 [cols] ONCE into XOR-swizzled 32 KiB SMEM while tile-0 weights stream in!
    if (cols4 == 2048) {
      float4 xr[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) xr[k] = __ldg(x4 + (k << 8) + tid);
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int j = (k << 8) + tid;
        const int blk = j >> 3;
        const int c8  = j & 7;
        s_x[0][blk][c8 ^ (blk & 7)] = xr[k];
      }
    } else {
      for (int j = tid; j < cols4; j += 256) {
        const int blk = j >> 3;
        const int c8  = j & 7;
        s_x[0][blk][c8 ^ (blk & 7)] = __ldg(x4 + j);
      }
    }
    __syncthreads();

    const int sw = tid & 7;
    for (int tile = tile0; tile < tot_rows; tile += static_cast<int>(gridDim.x)) {
      const int nxt = tile + static_cast<int>(gridDim.x);
      // 2-row register pipeline: prefetch next down row while computing current row!
      uint4 qa_n = make_uint4(0u, 0u, 0u, 0u), qb_n = make_uint4(0u, 0u, 0u, 0u);
      uint16_t sc_n = 0u;
      if (nxt < tot_rows && nxt >= eff_inj && tid < nb32) {
        const uint8_t* rpn = w_down_ptr + static_cast<size_t>(nxt - eff_inj) * down_rb;
        ld_global_evict_first_256b(rpn + (tid << 5), qa_n, qb_n);
        sc_n = ldg_cs_u16(reinterpret_cast<const uint16_t*>(rpn + sc_off) + tid);
      }

      float acc = 0.0f;
      if (tile >= eff_inj) {
        if (tid < nb32) {
          float s = 0.0f;
          s = f4dot_i8(qa0.x, s_x[0][tid][0 ^ sw], s);
          s = f4dot_i8(qa0.y, s_x[0][tid][1 ^ sw], s);
          s = f4dot_i8(qa0.z, s_x[0][tid][2 ^ sw], s);
          s = f4dot_i8(qa0.w, s_x[0][tid][3 ^ sw], s);
          s = f4dot_i8(qb0.x, s_x[0][tid][4 ^ sw], s);
          s = f4dot_i8(qb0.y, s_x[0][tid][5 ^ sw], s);
          s = f4dot_i8(qb0.z, s_x[0][tid][6 ^ sw], s);
          s = f4dot_i8(qb0.w, s_x[0][tid][7 ^ sw], s);
          acc = s * fp16_bits_to_fp32(sc0);
        }
      } else {
        const uint8_t* rp = w_inj_ptr + static_cast<size_t>(tile) * inj_rb;
        if (inj_qtype == GGML_BF16) {
          const int n_u4 = cols >> 3;
          auto dot_bf16_u4 = [&](int j, uint4 v) {
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int blk = j >> 2;
            const int c2  = (j & 3) << 1;
            const int bsw = blk & 7;
            const float4 a0 = s_x[0][blk][(c2 + 0) ^ bsw];
            const float4 a1 = s_x[0][blk][(c2 + 1) ^ bsw];
            acc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w,
                  fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, acc))))))));
          };
          if (tile == tile0 && inj_a16) {
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
            if (tid + 512 < n_u4) q2 = ld_global_evict_first_u4(rp + ((tid + 512) << 4), ef_pol);
            if (tid + 768 < n_u4) q3 = ld_global_evict_first_u4(rp + ((tid + 768) << 4), ef_pol);
            if (tid < n_u4)       dot_bf16_u4(tid, qa0);
            if (tid + 256 < n_u4) dot_bf16_u4(tid + 256, qb0);
            if (tid + 512 < n_u4) dot_bf16_u4(tid + 512, q2);
            if (tid + 768 < n_u4) dot_bf16_u4(tid + 768, q3);
            for (int j = tid + 1024; j < n_u4; j += 256) {
              dot_bf16_u4(j, ld_global_evict_first_u4(rp + (j << 4), ef_pol));
            }
          } else if (inj_a16) {
            for (int j = tid; j < n_u4; j += 256) {
              dot_bf16_u4(j, ld_global_evict_first_u4(rp + (j << 4), ef_pol));
            }
          } else {
            const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(rp);
            for (int j = tid; j < cols; j += 256) {
              const float wf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wp16 + j));
              const int blk = j >> 5;
              const int c8  = (j >> 2) & 7;
              const float4 av = s_x[0][blk][c8 ^ (blk & 7)];
              const float xv = ((j & 2) == 0) ? (((j & 1) == 0) ? av.x : av.y) : (((j & 1) == 0) ? av.z : av.w);
              acc = fmaf(wf, xv, acc);
            }
          }
        } else if (inj_a16) {
          for (int j = tid; j < cols4; j += 256) {
            const uint4 u = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
            const float4 wv = *reinterpret_cast<const float4*>(&u);
            const int blk = j >> 3;
            const int c8  = j & 7;
            const float4 av = s_x[0][blk][c8 ^ (blk & 7)];
            acc = fmaf(wv.x, av.x, fmaf(wv.y, av.y, fmaf(wv.z, av.z, fmaf(wv.w, av.w, acc))));
          }
        } else {
          const float* wp = reinterpret_cast<const float*>(rp);
          for (int j = tid; j < cols; j += 256) {
            const float wf = __ldg(wp + j);
            const int blk = j >> 5;
            const int c8  = (j >> 2) & 7;
            const float4 av = s_x[0][blk][c8 ^ (blk & 7)];
            const float xv = ((j & 2) == 0) ? (((j & 1) == 0) ? av.x : av.y) : (((j & 1) == 0) ? av.z : av.w);
            acc = fmaf(wf, xv, acc);
          }
        }
      }

      const float wv = warp_reduce_sum(acc);
      if (lane == 0) s_wred[0][wid] = wv;
      __syncthreads();
      if (nxt >= tot_rows) strata_pdl_launch_dependents();
      if (tid == 0 && m_cnt > 0) {
        const float tot = ((s_wred[0][0] + s_wred[0][1]) + (s_wred[0][2] + s_wred[0][3]) +
                           (s_wred[0][4] + s_wred[0][5]) + (s_wred[0][6] + s_wred[0][7])) * inv_hc;
        if (tile >= eff_inj) {
          const int dr = tile - eff_inj;
          y_lo[static_cast<size_t>(m_off) * down_rows + dr] = eval_silu(is_neutr, tbl, tot, &ex, &tl);
        } else {
          y_inj[static_cast<size_t>(m_off) * inj_rows + tile] = tot;
        }
      }
      qa0 = qa_n;
      qb0 = qb_n;
      sc0 = sc_n;
      if (nxt < tot_rows) __syncthreads();
    }
    if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
    return;
  }

  // Multi-K-tile path (BM=2..3 or cols > 8192): up to R_MAX=4 rows/CTA, x_f32 loaded ONCE per K-tile!
  // Store per-row accumulators in 4 explicit register arrays (zero dynamically indexed local arrays -> 0 B stack!).
  constexpr int R_MAX = 4;
  int n_tiles = 0;
  for (int t = static_cast<int>(blockIdx.x); t < tot_rows && n_tiles < R_MAX; t += static_cast<int>(gridDim.x)) {
    ++n_tiles;
  }
  if (n_tiles == 0) return;

  float acc0[BM], acc1[BM], acc2[BM], acc3[BM];
  #pragma unroll
  for (int m = 0; m < BM; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
    acc2[m] = 0.0f;
    acc3[m] = 0.0f;
  }

  strata_pdl_wait();

  for (int kb0 = 0; kb0 < nb32; kb0 += K_BLKS) {
    const int cur_blks = min(K_BLKS, nb32 - kb0);
    const int n_f4 = cur_blks << 3;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < m_cnt) {
        const float4* xm = x4 + static_cast<size_t>(m) * cols4 + (kb0 << 3);
        for (int j = tid; j < n_f4; j += 256) {
          const int blk = j >> 3;
          const int c8  = j & 7;
          s_x[m][blk][c8 ^ (blk & 7)] = __ldg(xm + j);
        }
      }
    }
    __syncthreads();

    #pragma unroll 1
    for (int ri = 0; ri < n_tiles; ++ri) {
      const int tile = static_cast<int>(blockIdx.x) + ri * static_cast<int>(gridDim.x);
      float cur_acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        cur_acc[m] = (ri == 0) ? acc0[m] : ((ri == 1) ? acc1[m] : ((ri == 2) ? acc2[m] : acc3[m]));
      }
      if (tile >= eff_inj) {
        const uint8_t* rp = w_down_ptr + static_cast<size_t>(tile - eff_inj) * down_rb;
        const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);
        if constexpr (K_BLKS == 128) {
          const int blk  = tid >> 1;
          const int half = tid & 1;
          if (blk < cur_blks) {
            const uint4 q = ld_global_evict_first_u4(rp + ((kb0 + blk) << 5) + (half << 4), strata_l2_evict_first_policy());
            const float d = fp16_bits_to_fp32(ldg_cs_u16(sc_p + kb0 + blk));
            const int sw  = blk & 7;
            const int b4  = half << 2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < m_cnt) {
                float s = 0.0f;
                s = f4dot_i8(q.x, s_x[m][blk][(b4 + 0) ^ sw], s);
                s = f4dot_i8(q.y, s_x[m][blk][(b4 + 1) ^ sw], s);
                s = f4dot_i8(q.z, s_x[m][blk][(b4 + 2) ^ sw], s);
                s = f4dot_i8(q.w, s_x[m][blk][(b4 + 3) ^ sw], s);
                cur_acc[m] = fmaf(s, d, cur_acc[m]);
              }
            }
          }
        } else {
          // K_BLKS == 64: 4 threads per 32B block (8B uint2 each -> 100% coalesced!)
          const int blk = tid >> 2;
          const int q4  = tid & 3;
          if (blk < cur_blks) {
            const uint2 q = ld_global_evict_first_u2(rp + ((kb0 + blk) << 5) + (q4 << 3), strata_l2_evict_first_policy());
            const float d = fp16_bits_to_fp32(ldg_cs_u16(sc_p + kb0 + blk));
            const int sw  = blk & 7;
            const int b2  = q4 << 1;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < m_cnt) {
                float s = 0.0f;
                s = f4dot_i8(q.x, s_x[m][blk][(b2 + 0) ^ sw], s);
                s = f4dot_i8(q.y, s_x[m][blk][(b2 + 1) ^ sw], s);
                cur_acc[m] = fmaf(s, d, cur_acc[m]);
              }
            }
          }
        }
      } else {
        if (inj_qtype == GGML_BF16) {
          const uint8_t* rp = w_inj_ptr + static_cast<size_t>(tile) * inj_rb + static_cast<size_t>(kb0 << 5) * 2;
          const int n_u4 = cur_blks << 2;
          const uint64_t inj_pol = strata_l2_evict_first_policy();
          for (int j = tid; j < n_u4; j += 256) {
            const uint4 v = ld_global_evict_first_u4(rp + (j << 4), inj_pol);
            const int blk = j >> 2;
            const int c2  = (j & 3) << 1;
            const int bsw = blk & 7;
            {
              const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
              const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                  const float4 a1 = s_x[m][blk][(c2 + 1) ^ bsw];
                  cur_acc[m] = fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, cur_acc[m]))));
                }
              }
            }
            {
              const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
              const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                if (m < m_cnt) {
                  const float4 a0 = s_x[m][blk][(c2 + 0) ^ bsw];
                  cur_acc[m] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w, cur_acc[m]))));
                }
              }
            }
          }
        } else {
          const uint8_t* rp = w_inj_ptr + static_cast<size_t>(tile) * inj_rb + static_cast<size_t>(kb0 << 5) * 4;
          const uint64_t inj_pol = strata_l2_evict_first_policy();
          for (int j = tid; j < n_f4; j += 256) {
            const uint4 u = ld_global_evict_first_u4(rp + (j << 4), inj_pol);
            const float4 wv = *reinterpret_cast<const float4*>(&u);
            const int blk = j >> 3;
            const int c8  = j & 7;
            const int bsw = blk & 7;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < m_cnt) {
                const float4 av = s_x[m][blk][c8 ^ bsw];
                cur_acc[m] = fmaf(wv.x, av.x, fmaf(wv.y, av.y, fmaf(wv.z, av.z, fmaf(wv.w, av.w, cur_acc[m]))));
              }
            }
          }
        }
      }
      if (ri == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc0[m] = cur_acc[m];
      } else if (ri == 1) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc1[m] = cur_acc[m];
      } else if (ri == 2) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc2[m] = cur_acc[m];
      } else {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc3[m] = cur_acc[m];
      }
    }
    if (kb0 + K_BLKS < nb32) __syncthreads();
  }

  #pragma unroll 1
  for (int ri = 0; ri < n_tiles; ++ri) {
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float a_val = (ri == 0) ? acc0[m] : ((ri == 1) ? acc1[m] : ((ri == 2) ? acc2[m] : acc3[m]));
      const float v = warp_reduce_sum(a_val);
      if (lane == 0) s_wred[m][wid] = v;
    }
    __syncthreads();
    if (ri + 1 == n_tiles) strata_pdl_launch_dependents();
    if (tid < m_cnt) {
      const float tot = ((s_wred[tid][0] + s_wred[tid][1]) + (s_wred[tid][2] + s_wred[tid][3]) +
                         (s_wred[tid][4] + s_wred[tid][5]) + (s_wred[tid][6] + s_wred[tid][7])) * inv_hc;
      const int tile = static_cast<int>(blockIdx.x) + ri * static_cast<int>(gridDim.x);
      if (tile >= eff_inj) {
        const int dr = tile - eff_inj;
        y_lo[static_cast<size_t>(m_off + tid) * down_rows + dr] = eval_silu(is_neutr, tbl, tot, &ex, &tl);
      } else {
        y_inj[static_cast<size_t>(m_off + tid) * inj_rows + tile] = tot;
      }
    }
    if (ri + 1 < n_tiles) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// 2B. M=1..3 Tight-SMEM Contiguous-Range Q8_P HC_UP + Sigmoid + Collapse (L2::evict_first + PDL)
// MAX_RB=272, MAX_LO4=64 -> 17.4 KiB SMEM (5 CTAs/SM on 100 KiB GB10; 128 CTAs = exact 2 tiles/CTA!)
template <int BM, int MAX_RB = 272, int MAX_LO4 = 64>
__global__ __launch_bounds__(128, 4)
void k_m9_hc_up_gate_collapse_q8p_cp2(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const float* __restrict__ hc_lo_f32, int32_t m_off, int32_t m_cnt,
    const float* __restrict__ xn,
    float* __restrict__ mixed,
    int32_t hidden, int32_t hc,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ uint8_t s_w[2][4][8 * MAX_RB];
  __shared__ float4 s_lo[BM * MAX_LO4];
  __shared__ float s_contrib[BM][4][8];

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;   // 0..3 = stream
  const int lane  = tid & 31;
  const int d_loc = lane >> 2;  // 0..7
  const int l4    = lane & 3;   // 0..3

  const int n_tiles = hidden >> 3;
  const int beg = (n_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (n_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const int n16 = cols >> 4;
  const int sc_off = q8p_scale_off(cols);
  const int u4_per_stream = (8 * row_bytes) >> 4;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const bool up_a16 = (((reinterpret_cast<uintptr_t>(w_up_ptr) | static_cast<uintptr_t>(row_bytes) |
                         static_cast<uintptr_t>(sc_off)) & 15u) == 0u);
  const bool lo_a16 = (((reinterpret_cast<uintptr_t>(hc_lo_f32) | (static_cast<uintptr_t>(cols) << 2)) & 15u) == 0u);
  float ex = 0.0f, tl = 0.0f;

  auto unpack4 = [](uint32_t w) -> float4 {
    return make_float4(
        static_cast<float>(static_cast<int8_t>(w)),
        static_cast<float>(static_cast<int8_t>(w >> 8)),
        static_cast<float>(static_cast<int8_t>(w >> 16)),
        static_cast<float>(static_cast<int8_t>(w >> 24)));
  };
  auto f4dot = [](float4 w, float4 a, float s) -> float {
    return fmaf(w.x, a.x, fmaf(w.y, a.y, fmaf(w.z, a.z, fmaf(w.w, a.w, s))));
  };

  // Single-tile BM=1 fast path: bypass cp.async + s_w SMEM roundtrip completely (100% bit-exact!).
  if constexpr (BM == 1 && MAX_LO4 >= 64) {
    if (beg + 1 == end && cols == 256 && row_bytes == 272 && hc == 4 && up_a16 && lo_a16) {
      const int i0 = beg << 3;
      const int dim_idx = i0 + d_loc;
      const uint8_t* rp_g = w_up_ptr + static_cast<size_t>(wid * hidden + dim_idx) * 272;
      const uint4* w16_g = reinterpret_cast<const uint4*>(rp_g);
      const uint16_t* sc_g = reinterpret_cast<const uint16_t*>(rp_g + 256);
      uint4 q0 = ld_global_evict_first_u4(w16_g + l4 + 0,  ef_pol);
      uint4 q1 = ld_global_evict_first_u4(w16_g + l4 + 4,  ef_pol);
      uint4 q2 = ld_global_evict_first_u4(w16_g + l4 + 8,  ef_pol);
      uint4 q3 = ld_global_evict_first_u4(w16_g + l4 + 12, ef_pol);
      uint16_t s0 = ldg_cs_u16(sc_g + (l4 >> 1));
      uint16_t s1 = ldg_cs_u16(sc_g + ((l4 + 4) >> 1));
      uint16_t s2 = ldg_cs_u16(sc_g + ((l4 + 8) >> 1));
      uint16_t s3 = ldg_cs_u16(sc_g + ((l4 + 12) >> 1));

      strata_pdl_wait();
      const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * 256);
      if (m_cnt > 0 && tid < 64) s_lo[tid] = __ldg(g_lo4 + tid);
      __syncthreads();

      float p = 0.0f;
      if (m_cnt > 0) {
        auto acc_blk = [&](uint4 q, uint16_t sc, int c16) {
          const float d = fp16_bits_to_fp32(sc);
          const int c4 = c16 << 2;
          float s = 0.0f;
          s = f4dot(unpack4(q.x), s_lo[c4 + 0], s);
          s = f4dot(unpack4(q.y), s_lo[c4 + 1], s);
          s = f4dot(unpack4(q.z), s_lo[c4 + 2], s);
          s = f4dot(unpack4(q.w), s_lo[c4 + 3], s);
          p = fmaf(s, d, p);
        };
        acc_blk(q0, s0, l4 + 0);
        acc_blk(q1, s1, l4 + 4);
        acc_blk(q2, s2, l4 + 8);
        acc_blk(q3, s3, l4 + 12);
      }
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      if (l4 == 0 && m_cnt > 0) {
        const float sig = eval_sigmoid(is_neutr, tbl, p, &ex, &tl);
        s_contrib[0][wid][d_loc] = __ldg(xn + static_cast<size_t>(m_off) * (hc * hidden) + wid * hidden + dim_idx) * sig;
      }
      __syncthreads();
      strata_pdl_launch_dependents();
      if (tid < 8 && m_cnt > 0) {
        const float tot = (s_contrib[0][0][tid] + s_contrib[0][2][tid]) +
                          (s_contrib[0][1][tid] + s_contrib[0][3][tid]);
        mixed[static_cast<size_t>(m_off) * hidden + i0 + tid] = tot * inv_hc;
      }
      if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
      return;
    }
  }

  auto issue_tile = [&](int tile, int st) {
    const int i0 = tile << 3;
    const uint8_t* src = w_up_ptr + static_cast<size_t>(wid * hidden + i0) * row_bytes;
    uint8_t* dst = s_w[st][wid];
    if (up_a16) {
      for (int j = lane; j < u4_per_stream; j += 32) {
        cp_async_cg_evict_first_16(dst + (j << 4), src + (j << 4), ef_pol);
      }
      cp_async_commit_v9();
    } else {
      const int n_b = 8 * row_bytes;
      for (int j = lane; j < n_b; j += 32) dst[j] = __ldg(src + j);
    }
  };

  // [M9-1A] Prefetch weight tile 0 BEFORE waiting on HC_DOWN's hc_lo_f32 via Blackwell PDL!
  issue_tile(beg, 0);
  strata_pdl_wait();

  const int cols4 = cols >> 2;
  const int tot4  = m_cnt * cols4;
  if (lo_a16) {
    const float4* g_lo4 = reinterpret_cast<const float4*>(hc_lo_f32 + static_cast<size_t>(m_off) * cols);
    for (int i = tid; i < tot4; i += 128) s_lo[i] = __ldg(g_lo4 + i);
  } else {
    float* s_lo_f = reinterpret_cast<float*>(s_lo);
    const float* g_lo_f = hc_lo_f32 + static_cast<size_t>(m_off) * cols;
    const int tot_f = m_cnt * cols;
    for (int i = tid; i < tot_f; i += 128) s_lo_f[i] = __ldg(g_lo_f + i);
  }

  int st = 0;
  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    if (up_a16) {
      if (nxt < end) {
        issue_tile(nxt, st ^ 1);
        cp_async_wait_v9<1>();
      } else {
        cp_async_wait_v9<0>();
      }
    }
    __syncthreads();
    if (!up_a16 && nxt < end) issue_tile(nxt, st ^ 1);

    const uint8_t* rp = s_w[st][wid] + d_loc * row_bytes;
    const uint4* w16 = reinterpret_cast<const uint4*>(rp);
    const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off);

    float p[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) p[m] = 0.0f;

    for (int c16 = l4; c16 < n16; c16 += 4) {
      const uint4 q0 = w16[c16];
      const float d  = fp16_bits_to_fp32(sc_p[c16 >> 1]);
      const float4 wf0 = unpack4(q0.x), wf1 = unpack4(q0.y), wf2 = unpack4(q0.z), wf3 = unpack4(q0.w);
      const int c4 = c16 << 2;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          float s = 0.0f;
          s = f4dot(wf0, s_lo[m * cols4 + c4 + 0], s);
          s = f4dot(wf1, s_lo[m * cols4 + c4 + 1], s);
          s = f4dot(wf2, s_lo[m * cols4 + c4 + 2], s);
          s = f4dot(wf3, s_lo[m * cols4 + c4 + 3], s);
          p[m] = fmaf(s, d, p[m]);
        }
      }
    }

    const int i0 = tile << 3;
    const int dim_idx = i0 + d_loc;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 2);
      p[m] += __shfl_xor_sync(0xFFFFFFFFu, p[m], 1);
      if (l4 == 0 && m < m_cnt) {
        const float sig = eval_sigmoid(is_neutr, tbl, p[m], &ex, &tl);
        s_contrib[m][wid][d_loc] = __ldg(xn + static_cast<size_t>(m_off + m) * (hc * hidden) + wid * hidden + dim_idx) * sig;
      }
    }
    __syncthreads();
    if (tile + 1 == end) strata_pdl_launch_dependents();
    if (tid < 8) {
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < m_cnt) {
          const float tot = (s_contrib[m][0][tid] + s_contrib[m][2][tid]) +
                            (s_contrib[m][1][tid] + s_contrib[m][3][tid]);
          mixed[static_cast<size_t>(m_off + m) * hidden + i0 + tid] = tot * inv_hc;
        }
      }
    }
    st ^= 1;
    if (nxt < end) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// 2C. M=4..128 Split-K FP16-input Q8_P HC_DOWN (Wave-0 w_inj + L2::evict_first + true cp2 overlap + PDL)
template <int NT, int SK>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_f16in_sk_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk, float inv_hc) {
  constexpr int M_TILE = NT * 8;
  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj_sk != nullptr);
  const bool is_inj  = (has_inj && static_cast<int>(blockIdx.x) == 0);
  const int  dn_bx   = has_inj ? (static_cast<int>(blockIdx.x) - 1) : static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ uint8_t  s_aq[2][16][256];
  alignas(16) __shared__ uint16_t s_as[16][16];
  alignas(16) __shared__ union {
    __half s_b[M_TILE][264];
    float  s_red[8][16][M_TILE];
  } smem;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int sk_id = static_cast<int>(blockIdx.z);
  const int nb32_per_sk = (((nb32 + SK - 1) / SK) + 15) & ~15;
  const int k_beg = min(sk_id * nb32_per_sk, nb32);
  const int k_end = min(k_beg + nb32_per_sk, nb32);

  const int r_base = is_inj ? 0 : (dn_bx * 16);
  const int max_r  = is_inj ? inj_rows : down_rows;
  if (!is_inj && r_base >= down_rows) return;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < max_r);
  const bool v8    = (r8 < max_r);
  const uint8_t* inj_rp0 = (is_inj && v0) ? (w_inj_ptr + static_cast<size_t>(r0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && v8) ? (w_inj_ptr + static_cast<size_t>(r8) * inj_rb) : nullptr;
  const bool dn_a16  = (!is_inj) && (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(down_rb) |
                                       static_cast<uintptr_t>(sc_off)) & 15u) == 0u) && ((cols & 31) == 0);
  const bool x_a16   = (((reinterpret_cast<uintptr_t>(x_h) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);
  const bool inj_a8  = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 7u) == 0u);
  const bool inj_a4  = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 3u) == 0u);

  const int l_row  = tid >> 4;
  const int l_col  = tid & 15;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;
  const uint8_t* dn_load_rp = (!is_inj) ? (w_down_ptr + static_cast<size_t>(min(r_base + l_row, down_rows - 1)) * down_rb) : nullptr;
  const uint8_t* dn_sc_rp   = (!is_inj && sc_row < 16) ? (w_down_ptr + static_cast<size_t>(min(r_base + sc_row, down_rows - 1)) * down_rb + sc_off) : nullptr;

  auto prefetch_aq = [&](int stage, int k0) {
    if (!is_inj) {
      const int n_blk = min(8, k_end - k0);
      if (dn_a16) {
        if (l_col < (n_blk << 1)) {
          cp_async_cg_evict_first_16(
              &s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4],
              dn_load_rp + (k0 << 5) + (l_col << 4), ef_pol);
        }
        cp_async_commit();
      } else {
        if (l_col < (n_blk << 1)) {
          uint8_t* dst = &s_aq[stage][l_row][(l_col ^ (l_row & 7)) << 4];
          const uint8_t* src = dn_load_rp + (k0 << 5) + (l_col << 4);
          #pragma unroll
          for (int b = 0; b < 16; ++b) dst[b] = __ldg(src + b);
        }
      }
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  auto load_inj_h2 = [inj_qtype, inj_a4, inj_a8](const uint8_t* p, int el) -> uint32_t {
    float f0, f1;
    if (inj_qtype == GGML_BF16) {
      const uint32_t u = hc_ldg_u32_safe(p + static_cast<size_t>(el) * 2, inj_a4);
      const float2 ff = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
      f0 = ff.x; f1 = ff.y;
    } else {
      const float2 ff = hc_ldg_f32x2_safe(p + static_cast<size_t>(el) * 4, inj_a8);
      f0 = ff.x; f1 = ff.y;
    }
    const __half2 h = __floats2half2_rn(fminf(fmaxf(f0, -65000.0f), 65000.0f), fminf(fmaxf(f1, -65000.0f), 65000.0f));
    return *reinterpret_cast<const uint32_t*>(&h);
  };

  if (k_beg < k_end) {
    // Prefetch first weight tile (w_down OR w_inj!) BEFORE waiting on RMSNorm's x_h via Blackwell PDL!
    prefetch_aq(0, k_beg);
    uint32_t inj_pre0 = 0u, inj_pre8 = 0u;
    if (is_inj && (k_beg + wid) < k_end) {
      const int el0 = ((k_beg + wid) << 5) + (t4 << 1);
      if (v0) inj_pre0 = load_inj_h2(inj_rp0, el0);
      if (v8) inj_pre8 = load_inj_h2(inj_rp8, el0);
    }
    for (int k0 = k_beg; k0 < k_end; k0 += 8) {
      const int stage = ((k0 - k_beg) >> 3) & 1;
      const int next  = stage ^ 1;
      const int n_blk = min(8, k_end - k0);
      const bool has_next = (k0 + 8 < k_end);
      if (has_next && dn_a16) prefetch_aq(next, k0 + 8);
      if (!is_inj) {
        if ((k0 & 15) == 0 && sc_row < 16) {
          const int n_sc_u4 = (min(16, k_end - k0) + 7) >> 3;
          if (sc_col < n_sc_u4) {
            if (dn_a16) {
              reinterpret_cast<uint4*>(s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                  ld_global_evict_first_u4(reinterpret_cast<const uint4*>(dn_sc_rp + (k0 << 1)) + sc_col, ef_pol);
            } else {
              uint16_t* dst = &s_as[sc_row][(sc_col ^ ((sc_row >> 2) & 1)) << 3];
              const uint16_t* src = reinterpret_cast<const uint16_t*>(dn_sc_rp + (k0 << 1)) + (sc_col << 3);
              const int rem_sc = min(8, max(0, (k_end - k0) - (sc_col << 3)));
              #pragma unroll
              for (int si = 0; si < 8; ++si) dst[si] = (si < rem_sc) ? __ldg(src + si) : uint16_t(0u);
            }
          }
        }
      }
      if (k0 == k_beg) strata_pdl_wait();
      const int b_lim_u4 = n_blk << 2;
      #pragma unroll
      for (int idx = tid; idx < M_TILE * 32; idx += 256) {
        const int ti   = idx >> 5;
        const int b_tj = idx & 31;
        if (x_a16) {
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (ti < rem && b_tj < b_lim_u4) {
            v = __ldg(reinterpret_cast<const uint4*>(
                x_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 3)));
          }
          reinterpret_cast<uint4*>(&smem.s_b[ti][b_tj << 3])[0] = v;
        } else {
          #pragma unroll
          for (int e = 0; e < 8; ++e) {
            const int col = (k0 << 5) + (b_tj << 3) + e;
            smem.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
                ? __ldg(x_h + static_cast<size_t>(m0 + ti) * cols + col) : __float2half_rn(0.0f);
          }
        }
      }
      if (!is_inj && dn_a16) {
        if (has_next) cp_async_wait<1>();
        else          cp_async_wait<0>();
      }
      __syncthreads();
      if (has_next && !is_inj && !dn_a16) prefetch_aq(next, k0 + 8);

      const int b_idx = k0 + wid;
      if (b_idx < k_end) {
        if (!is_inj) {
          const int sc_u4 = (k0 >> 3) & 1;
          const int sc_idx = ((sc_u4 ^ ((grp >> 2) & 1)) << 3) + wid;
          const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp][sc_idx]))     : __floats2half2_rn(0.0f, 0.0f);
          const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&s_as[grp + 8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int sw_base = ((((wid << 1) | h) ^ grp) << 4) + (t4 << 1);
            const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base]),         hs0) : 0u;
            const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base]),     hs8) : 0u;
            const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp][sw_base + 8]),     hs0) : 0u;
            const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&s_aq[stage][grp + 8][sw_base + 8]), hs8) : 0u;
            const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok_b = (t << 3) + grp;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                               a0, a1, a2, a3, b0, b1);
            }
          }
        } else {
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int elem0 = (b_idx << 5) + (h << 4) + (t4 << 1);
            const uint32_t a0 = (k0 == k_beg && h == 0) ? inj_pre0 : (v0 ? load_inj_h2(inj_rp0, elem0)     : 0u);
            const uint32_t a1 = (k0 == k_beg && h == 0) ? inj_pre8 : (v8 ? load_inj_h2(inj_rp8, elem0)     : 0u);
            const uint32_t a2 = v0 ? load_inj_h2(inj_rp0, elem0 + 8) : 0u;
            const uint32_t a3 = v8 ? load_inj_h2(inj_rp8, elem0 + 8) : 0u;
            const int sb_off = (wid << 5) + (h << 4) + (t4 << 1);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
              const int tok_b = (t << 3) + grp;
              const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
              const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
              mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                               a0, a1, a2, a3, b0, b1);
            }
          }
        }
      }
      if (has_next) __syncthreads();
    }
  } else {
    strata_pdl_wait();
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const int tot_out = 16 * M_TILE;
  const size_t lo_plane  = static_cast<size_t>(M) * down_rows;
  const size_t inj_plane = static_cast<size_t>(M) * inj_rows;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < max_r && tok < rem) {
      const float sum = (((smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok]) +
                          (smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok])) +
                         ((smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok]) +
                          (smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok]))) * inv_hc;
      if (!is_inj) y_lo_sk[static_cast<size_t>(sk_id) * lo_plane + static_cast<size_t>(m0 + tok) * down_rows + gr] = sum;
      else         y_inj_sk[static_cast<size_t>(sk_id) * inj_plane + static_cast<size_t>(m0 + tok) * inj_rows + gr] = sum;
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_m9_hc_down_sk_reduce_silu(
    const float* __restrict__ y_lo_sk, __half* __restrict__ y_lo_h, int32_t n_lo,
    const float* __restrict__ y_inj_sk, float* __restrict__ y_inj, int32_t n_inj,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  strata_pdl_wait();
  float act_lo = 0.0f;
  const bool do_lo = (idx < n_lo);
  if (do_lo) {
    float s = y_lo_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_lo_sk[static_cast<size_t>(k) * n_lo + idx];
    act_lo = eval_silu(is_neutr, tbl, s, &ex, &tl);
  }
  float act_inj = 0.0f;
  const bool do_inj = (y_inj_sk && y_inj && idx < n_inj);
  if (do_inj) {
    float s = y_inj_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_inj_sk[static_cast<size_t>(k) * n_inj + idx];
    act_inj = s;
  }
  if (do_lo)  y_lo_h[idx] = __float2half_rn(fminf(fmaxf(act_lo, -65000.0f), 65000.0f));
  if (do_inj) y_inj[idx]  = act_inj;
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// 2D. M=4..128 Q8_P HC_UP (L2::evict_first + true cp2 overlap + PDL + skip-F32 mixed_f32 when null)
template <int NT>
__global__ __launch_bounds__(128, (NT >= 5) ? 3 : ((NT <= 2) ? 6 : 4))
void k_m9_hc_up_f16in_d16_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const __half* __restrict__ hc_lo_h, const __half* __restrict__ xn_h,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  constexpr int M_TILE = NT * 8;
  const int i0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    struct {
      uint8_t  s_aq[2][64][64];
      uint16_t s_as[64][16];
      __half   s_b[M_TILE][72];
    } main;
    struct {
      float s_red[4][M_TILE][17];
    } ep;
  } sm;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int s_id   = wid;
  const int ra0    = wid * 16 + grp;
  const int ra8    = ra0 + 8;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int nb32   = cols >> 5;
  const int sc_off = q8p_scale_off(cols);
  const bool up_a16 = (((reinterpret_cast<uintptr_t>(w_up_ptr) | static_cast<uintptr_t>(row_bytes) |
                         static_cast<uintptr_t>(sc_off)) & 15u) == 0u) && ((cols & 31) == 0);
  const bool lo_a16 = (((reinterpret_cast<uintptr_t>(hc_lo_h) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);

  const int l_row  = tid >> 2;
  const int l_col  = tid & 3;
  const int sc_row = tid >> 1;
  const int sc_col = tid & 1;

  const int sc_s  = sc_row >> 4;
  const int sc_d  = sc_row & 15;
  const int sc_gr = (sc_s < hc) ? (sc_s * hidden + min(i0 + sc_d, hidden - 1)) : 0;
  const uint8_t* sc_rp = w_up_ptr + static_cast<size_t>(sc_gr) * row_bytes + sc_off;

  auto prefetch_aq = [&](int stage, int k0) {
    const int n_blk = min(2, nb32 - k0);
    if (up_a16) {
      if (l_col < (n_blk << 1)) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          const int r_loc = (p << 5) + l_row;
          const int s_p = r_loc >> 4;
          const int d_p = r_loc & 15;
          const int gr = (s_p < hc) ? (s_p * hidden + min(i0 + d_p, hidden - 1)) : 0;
          const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
          cp_async_cg_evict_first_16(
              &sm.main.s_aq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4],
              rp + (k0 << 5) + (l_col << 4), ef_pol);
        }
      }
      cp_async_commit();
    } else if (l_col < (n_blk << 1)) {
      #pragma unroll
      for (int p = 0; p < 2; ++p) {
        const int r_loc = (p << 5) + l_row;
        const int s_p = r_loc >> 4;
        const int d_p = r_loc & 15;
        const int gr = (s_p < hc) ? (s_p * hidden + min(i0 + d_p, hidden - 1)) : 0;
        const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes + (k0 << 5) + (l_col << 4);
        uint8_t* dst = &sm.main.s_aq[stage][r_loc][(l_col ^ (r_loc & 3)) << 4];
        #pragma unroll
        for (int b = 0; b < 16; ++b) dst[b] = __ldg(rp + b);
      }
    }
  };

  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + grp < hidden);
  const bool v8 = vs && (i0 + grp + 8 < hidden);

  if (nb32 > 0) prefetch_aq(0, 0);

  for (int k0 = 0; k0 < nb32; k0 += 2) {
    const int stage = (k0 >> 1) & 1;
    const int next  = stage ^ 1;
    const int n_blk = min(2, nb32 - k0);
    const bool has_next = (k0 + 2 < nb32);
    if (has_next && up_a16) prefetch_aq(next, k0 + 2);
    if ((k0 & 15) == 0) {
      const int n_sc_u4 = (min(16, nb32 - k0) + 7) >> 3;
      if (sc_col < n_sc_u4) {
        if (up_a16) {
          reinterpret_cast<uint4*>(sm.main.s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
              ld_global_evict_first_u4(reinterpret_cast<const uint4*>(sc_rp + (k0 << 1)) + sc_col, ef_pol);
        } else {
          uint16_t* dst = &sm.main.s_as[sc_row][(sc_col ^ ((sc_row >> 2) & 1)) << 3];
          const uint16_t* src = reinterpret_cast<const uint16_t*>(sc_rp + (k0 << 1)) + (sc_col << 3);
          const int rem_sc = min(8, max(0, (nb32 - k0) - (sc_col << 3)));
          #pragma unroll
          for (int si = 0; si < 8; ++si) dst[si] = (si < rem_sc) ? __ldg(src + si) : uint16_t(0u);
        }
      }
    }
    if (k0 == 0) strata_pdl_wait();
    const int b_lim_u4 = n_blk << 2;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 128) {
      const int ti   = idx >> 3;
      const int b_tj = idx & 7;
      if (lo_a16) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              hc_lo_h + static_cast<size_t>(m0 + ti) * cols + (k0 << 5) + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm.main.s_b[ti][b_tj << 3])[0] = v;
      } else {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int col = (k0 << 5) + (b_tj << 3) + e;
          sm.main.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
              ? __ldg(hc_lo_h + static_cast<size_t>(m0 + ti) * cols + col) : __float2half_rn(0.0f);
        }
      }
    }
    if (up_a16) {
      if (has_next) cp_async_wait<1>();
      else          cp_async_wait<0>();
    }
    __syncthreads();
    if (has_next && !up_a16) prefetch_aq(next, k0 + 2);

    if (vs) {
      for (int b = 0; b < n_blk; ++b) {
        const int blk16 = (k0 & 15) + b;
        const int sc_idx = (((blk16 >> 3) ^ ((grp >> 2) & 1)) << 3) + (blk16 & 7);
        const __half2 hs0 = v0 ? __half2half2(*reinterpret_cast<const __half*>(&sm.main.s_as[ra0][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        const __half2 hs8 = v8 ? __half2half2(*reinterpret_cast<const __half*>(&sm.main.s_as[ra8][sc_idx])) : __floats2half2_rn(0.0f, 0.0f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int sw_base = ((((b << 1) | h) ^ (grp & 3)) << 4) + (t4 << 1);
          const uint32_t a0 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra0][sw_base]),     hs0) : 0u;
          const uint32_t a1 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra8][sw_base]),     hs8) : 0u;
          const uint32_t a2 = v0 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra0][sw_base + 8]), hs0) : 0u;
          const uint32_t a3 = v8 ? i8x2_to_h2_scaled_u32(*reinterpret_cast<const uint16_t*>(&sm.main.s_aq[stage][ra8][sw_base + 8]), hs8) : 0u;
          const int sb_off = (b << 5) + (h << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_f16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                             a0, a1, a2, a3, b0, b1);
          }
        }
      }
    }
    if (has_next) __syncthreads();
  }

  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        float g0 = 0.0f, g1 = 0.0f;
        hc_eval_sigmoid_pair_exact(is_neutr, tbl,
                                   tok0 < rem, acc[4 * t + 0],
                                   tok1 < rem, acc[4 * t + 1],
                                   g0, g1, &ex, &tl);
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp] = g0;
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp] = g1;
      }
      if (v8) {
        float g2 = 0.0f, g3 = 0.0f;
        hc_eval_sigmoid_pair_exact(is_neutr, tbl,
                                   tok0 < rem, acc[4 * t + 2],
                                   tok1 < rem, acc[4 * t + 3],
                                   g2, g3, &ex, &tl);
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp + 8] = g2;
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp + 8] = g3;
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 16;
  for (int idx = tid; idx < tot_out; idx += 128) {
    const int tok   = idx >> 4;
    const int d_loc = idx & 15;
    if (tok < rem && i0 + d_loc < hidden) {
      const __half* xn_tok = xn_h + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __half2float(__ldg(xn_tok)) * sm.ep.s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__half2float(__ldg(xn_tok + hidden)),     sm.ep.s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__half2float(__ldg(xn_tok + 2 * hidden)), sm.ep.s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__half2float(__ldg(xn_tok + 3 * hidden)), sm.ep.s_red[3][tok][d_loc], sum);
      const float val = sum * inv_hc;
      if (mixed_f32) mixed_f32[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = val;
      if (mixed_h)   mixed_h[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc]   = __float2half_rn(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// 2E. M=4..128 BF16 / Planar-BF16 P5 HC_DOWN + REDUCE + HC_UP (Wave-0 w_inj + L2::evict_first + true cp2 + PDL)
template <int NT, int SK, bool P5 = false, bool X_F32 = false>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_bf16_sk_t(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __nv_bfloat16* __restrict__ x_bf16, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk, float inv_hc,
    const float* __restrict__ x_f32 = nullptr,
    uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  constexpr int M_TILE = NT * 8;
  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj_sk != nullptr);
  const bool is_inj  = (has_inj && static_cast<int>(blockIdx.x) == 0);
  const int  dn_bx   = has_inj ? (static_cast<int>(blockIdx.x) - 1) : static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ __nv_bfloat16 s_a[2][16][128];
  alignas(16) __shared__ union {
    __nv_bfloat16 s_b[M_TILE][136];
    float         s_red[8][16][M_TILE];
  } smem;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int sk_id = static_cast<int>(blockIdx.z);
  const int n_kt  = (cols + 127) >> 7;
  const int kt_sk = (n_kt + SK - 1) / SK;
  const int k_beg = min(sk_id * kt_sk, n_kt) << 7;
  const int k_end = min(min((sk_id + 1) * kt_sk, n_kt) << 7, cols);

  const int r_base = is_inj ? 0 : (dn_bx * 16);
  const int max_r  = is_inj ? inj_rows : down_rows;
  if (!is_inj && r_base >= down_rows) return;
  const int r0     = r_base + grp;
  const int r8     = r0 + 8;
  const bool v0    = (r0 < max_r);
  const bool v8    = (r8 < max_r);
  const bool use_cp_a = (!is_inj) || (inj_qtype == GGML_BF16);

  const int l_row = tid >> 4;
  const int l_col = tid & 15;
  const uint8_t* a_load_rp = nullptr;
  const uint8_t* e5_load_rp = nullptr;
  uint32_t be0 = 0u, be8 = 0u;
  if (!is_inj) {
    const int lr_clamped = min(r_base + l_row, down_rows - 1);
    if constexpr (P5) {
      a_load_rp  = w_down_ptr + static_cast<size_t>(lr_clamped) * cols;
      e5_load_rp = w_down_ptr + bf16_p5_e5_plane_off(down_rows, cols)
                 + static_cast<size_t>(lr_clamped) * bf16_p5_e5_row_bytes(cols);
      const uint8_t* be_ptr = w_down_ptr + bf16_p5_row_be_off(down_rows, cols);
      be0 = v0 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r0)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
      be8 = v8 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + r8)) : static_cast<uint32_t>(p5_base_exp)) : 0u;
    } else {
      a_load_rp = w_down_ptr + static_cast<size_t>(lr_clamped) * down_rb;
    }
  } else if (inj_qtype == GGML_BF16) {
    a_load_rp = w_inj_ptr + static_cast<size_t>(min(l_row, inj_rows - 1)) * inj_rb;
  }
  const uint8_t* inj_rp0 = (is_inj && !use_cp_a && v0) ? (w_inj_ptr + static_cast<size_t>(r0) * inj_rb) : nullptr;
  const uint8_t* inj_rp8 = (is_inj && !use_cp_a && v8) ? (w_inj_ptr + static_cast<size_t>(r8) * inj_rb) : nullptr;

  const bool a_cp_a16 = use_cp_a && (
      (!is_inj)
          ? (P5 ? (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(cols)) & 15u) == 0u)
                : (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(down_rb)) & 15u) == 0u))
          : (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u));
  const bool p5_e5_a16 = (P5 && !is_inj) &&
      (((reinterpret_cast<uintptr_t>(e5_load_rp) | static_cast<uintptr_t>(bf16_p5_e5_row_bytes(cols))) & 15u) == 0u) &&
      ((cols & 127) == 0);
  const bool inj_f32_a8 = (is_inj && !use_cp_a) &&
      (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 7u) == 0u);
  const bool xf_a16 = X_F32
      ? (((reinterpret_cast<uintptr_t>(x_f32) | (static_cast<uintptr_t>(cols) << 2)) & 15u) == 0u)
      : (((reinterpret_cast<uintptr_t>(x_bf16) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);

  auto prefetch_a = [&](int stage, int k0) {
    if (use_cp_a) {
      const int n_el = min(128, k_end - k0);
      if constexpr (P5) {
        if (!is_inj) {
          uint8_t* row_s = reinterpret_cast<uint8_t*>(&s_a[stage][l_row][0]);
          const int e5_lim = (n_el * 5) >> 3;
          if (a_cp_a16 && p5_e5_a16 && n_el == 128) {
            if (l_col < 8) {
              cp_async_cg_evict_first_16(row_s + (l_col << 4), a_load_rp + k0 + (l_col << 4), ef_pol);
            } else if (l_col < 13) {
              cp_async_cg_evict_first_16(row_s + 128 + ((l_col - 8) << 4),
                                         e5_load_rp + static_cast<size_t>(k0 >> 3) * 5 + ((l_col - 8) << 4), ef_pol);
            }
            cp_async_commit();
          } else {
            if (l_col < 8) {
              const int off = l_col << 4;
              #pragma unroll
              for (int b = 0; b < 16; ++b) row_s[off + b] = (off + b < n_el) ? __ldg(a_load_rp + k0 + off + b) : uint8_t(0u);
            } else if (l_col < 13) {
              const int off = (l_col - 8) << 4;
              const uint8_t* es = e5_load_rp + static_cast<size_t>(k0 >> 3) * 5 + off;
              #pragma unroll
              for (int b = 0; b < 16; ++b) row_s[128 + off + b] = (off + b < e5_lim) ? __ldg(es + b) : uint8_t(0u);
            }
          }
          return;
        }
      }
      if (a_cp_a16) {
        if ((l_col << 3) < n_el) {
          cp_async_cg_evict_first_16(&s_a[stage][l_row][(l_col ^ (l_row & 7)) << 3],
                                     a_load_rp + static_cast<size_t>(k0) * 2 + (l_col << 4), ef_pol);
        }
        cp_async_commit();
      } else if ((l_col << 3) < n_el) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(&s_a[stage][l_row][(l_col ^ (l_row & 7)) << 3]);
        const uint8_t* src = a_load_rp + static_cast<size_t>(k0) * 2 + (l_col << 4);
        #pragma unroll
        for (int b = 0; b < 16; ++b) dst[b] = __ldg(src + b);
      }
    }
  };

  const bool uses_hw_cp = use_cp_a && (P5 && !is_inj ? (a_cp_a16 && p5_e5_a16 && ((k_end - k_beg) & 127) == 0 && ((cols & 127) == 0)) : a_cp_a16);
  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (k_beg < k_end) {
    prefetch_a(0, k_beg);
    for (int k0 = k_beg; k0 < k_end; k0 += 128) {
      const int stage = ((k0 - k_beg) >> 7) & 1;
      const int next  = stage ^ 1;
      const int n_el  = min(128, k_end - k0);
      const bool has_next = (k0 + 128 < k_end);
      if (has_next && uses_hw_cp) prefetch_a(next, k0 + 128);
      if (k0 == k_beg) strata_pdl_wait();
      if constexpr (X_F32) {
        const int b_lim_f4 = n_el >> 2;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 32; idx += 256) {
          const int ti   = idx >> 5;
          const int b_tj = idx & 31;
          uint2 b4 = make_uint2(0u, 0u);
          if (ti < rem && b_tj < b_lim_f4) {
            float4 fv;
            if (xf_a16) {
              fv = __ldg(reinterpret_cast<const float4*>(
                  x_f32 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 2)));
            } else {
              const float* xp = x_f32 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 2);
              fv = make_float4(__ldg(xp + 0), __ldg(xp + 1), __ldg(xp + 2), __ldg(xp + 3));
            }
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(fv.x, fv.y);
            const __nv_bfloat162 b23 = __floats2bfloat162_rn(fv.z, fv.w);
            b4 = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
          }
          reinterpret_cast<uint2*>(&smem.s_b[ti][b_tj << 2])[0] = b4;
        }
      } else {
        const int b_lim_u4 = n_el >> 3;
        #pragma unroll
        for (int idx = tid; idx < M_TILE * 16; idx += 256) {
          const int ti   = idx >> 4;
          const int b_tj = idx & 15;
          if (xf_a16) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (ti < rem && b_tj < b_lim_u4) {
              v = __ldg(reinterpret_cast<const uint4*>(
                  x_bf16 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 3)));
            }
            reinterpret_cast<uint4*>(&smem.s_b[ti][b_tj << 3])[0] = v;
          } else {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
              const int col = k0 + (b_tj << 3) + e;
              smem.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
                  ? __ldg(x_bf16 + static_cast<size_t>(m0 + ti) * cols + col) : __float2bfloat16_rn(0.0f);
            }
          }
        }
      }
      if (uses_hw_cp) {
        if (has_next) cp_async_wait<1>();
        else          cp_async_wait<0>();
      }
      __syncthreads();
      if (has_next && use_cp_a && !uses_hw_cp) prefetch_a(next, k0 + 128);

      const int k_w = k0 + (wid << 4);
      if (k_w < k_end) {
        uint32_t a0, a1, a2, a3;
        if (use_cp_a) {
          if constexpr (P5) {
            if (!is_inj) {
              const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp][0]);
              const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&s_a[stage][grp + 8][0]);
              const int g8_0 = wid << 1;
              const int g8_1 = g8_0 + 1;
              a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 128 + g8_0 * 5, t4, be0) : 0u;
              a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 128 + g8_0 * 5, t4, be8) : 0u;
              a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 128 + g8_1 * 5, t4, be0) : 0u;
              a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 128 + g8_1 * 5, t4, be8) : 0u;
            } else {
              const int c0 = (((wid << 1) | 0) ^ grp) << 3;
              const int c1 = (((wid << 1) | 1) ^ grp) << 3;
              a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c0 + (t4 << 1)])     : 0u;
              a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c0 + (t4 << 1)]) : 0u;
              a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c1 + (t4 << 1)])     : 0u;
              a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c1 + (t4 << 1)]) : 0u;
            }
          } else {
            const int c0 = (((wid << 1) | 0) ^ grp) << 3;
            const int c1 = (((wid << 1) | 1) ^ grp) << 3;
            a0 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c0 + (t4 << 1)])     : 0u;
            a1 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c0 + (t4 << 1)]) : 0u;
            a2 = v0 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp][c1 + (t4 << 1)])     : 0u;
            a3 = v8 ? *reinterpret_cast<const uint32_t*>(&s_a[stage][grp + 8][c1 + (t4 << 1)]) : 0u;
          }
        } else {
          auto load_f32_bf2 = [inj_f32_a8](const uint8_t* p, int el) -> uint32_t {
            const float2 ff = hc_ldg_f32x2_safe(p + static_cast<size_t>(el) * 4, inj_f32_a8);
            const __nv_bfloat162 b = __floats2bfloat162_rn(ff.x, ff.y);
            return *reinterpret_cast<const uint32_t*>(&b);
          };
          const int elem0 = k_w + (t4 << 1);
          a0 = v0 ? load_f32_bf2(inj_rp0, elem0)     : 0u;
          a1 = v8 ? load_f32_bf2(inj_rp8, elem0)     : 0u;
          a2 = v0 ? load_f32_bf2(inj_rp0, elem0 + 8) : 0u;
          a3 = v8 ? load_f32_bf2(inj_rp8, elem0 + 8) : 0u;
        }
        const int sb_off = (wid << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
      if (has_next) __syncthreads();
    }
  } else {
    strata_pdl_wait();
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    const int tok0 = (t << 3) + (t4 << 1);
    const int tok1 = tok0 + 1;
    smem.s_red[wid][grp][tok0]     = acc[4 * t + 0];
    smem.s_red[wid][grp][tok1]     = acc[4 * t + 1];
    smem.s_red[wid][grp + 8][tok0] = acc[4 * t + 2];
    smem.s_red[wid][grp + 8][tok1] = acc[4 * t + 3];
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const int tot_out = 16 * M_TILE;
  const size_t lo_plane  = static_cast<size_t>(M) * down_rows;
  const size_t inj_plane = static_cast<size_t>(M) * inj_rows;
  for (int idx = tid; idx < tot_out; idx += 256) {
    const int r_loc = idx / M_TILE;
    const int tok   = idx - r_loc * M_TILE;
    const int gr    = r_base + r_loc;
    if (gr < max_r && tok < rem) {
      const float sum = (smem.s_red[0][r_loc][tok] + smem.s_red[1][r_loc][tok] +
                         smem.s_red[2][r_loc][tok] + smem.s_red[3][r_loc][tok] +
                         smem.s_red[4][r_loc][tok] + smem.s_red[5][r_loc][tok] +
                         smem.s_red[6][r_loc][tok] + smem.s_red[7][r_loc][tok]) * inv_hc;
      if (!is_inj) y_lo_sk[static_cast<size_t>(sk_id) * lo_plane + static_cast<size_t>(m0 + tok) * down_rows + gr] = sum;
      else         y_inj_sk[static_cast<size_t>(sk_id) * inj_plane + static_cast<size_t>(m0 + tok) * inj_rows + gr] = sum;
    }
  }
}

template <int SK>
__global__ __launch_bounds__(256)
void k_m9_hc_down_sk_reduce_silu_bf16(
    const float* __restrict__ y_lo_sk, __nv_bfloat16* __restrict__ y_lo_bf16, int32_t n_lo,
    const float* __restrict__ y_inj_sk, float* __restrict__ y_inj, int32_t n_inj,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int idx = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  strata_pdl_wait();
  float act_lo = 0.0f;
  const bool do_lo = (idx < n_lo);
  if (do_lo) {
    float s = y_lo_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_lo_sk[static_cast<size_t>(k) * n_lo + idx];
    act_lo = eval_silu(is_neutr, tbl, s, &ex, &tl);
  }
  float act_inj = 0.0f;
  const bool do_inj = (y_inj_sk && y_inj && idx < n_inj);
  if (do_inj) {
    float s = y_inj_sk[idx];
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += y_inj_sk[static_cast<size_t>(k) * n_inj + idx];
    act_inj = s;
  }
  if (do_lo)  y_lo_bf16[idx] = __float2bfloat16_rn(act_lo);
  if (do_inj) y_inj[idx]     = act_inj;
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

template <int NT, bool P5 = false>
__global__ __launch_bounds__(128, (NT >= 5) ? 3 : 4)
void k_m9_hc_up_bf16_d16_t(
    const uint8_t* __restrict__ w_up_ptr, int32_t row_bytes, int32_t cols,
    const __nv_bfloat16* __restrict__ hc_lo_bf16, const float* __restrict__ xn_f32,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t hidden, int32_t hc, int32_t M,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t w_up_rows = 0, uint8_t p5_per_row = 0u, uint8_t p5_base_exp = 0u) {
  constexpr int M_TILE = NT * 8;
  const int i0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_TILE;
  if (i0 >= hidden || m0 >= M) return;
  const int rem = min(M_TILE, M - m0);

  alignas(16) __shared__ union {
    struct {
      __nv_bfloat16 s_a[2][64][64];
      __nv_bfloat16 s_b[M_TILE][72];
    } main;
    struct {
      float s_red[4][M_TILE][17];
    } ep;
  } sm;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int grp  = lane >> 2;
  const int t4   = lane & 3;
  const int s_id = wid;
  const int ra0  = wid * 16 + grp;
  const int ra8  = ra0 + 8;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int l_row = tid >> 3;
  const int l_col = tid & 7;

  const bool vs = (s_id < hc);
  const bool v0 = vs && (i0 + grp < hidden);
  const bool v8 = vs && (i0 + grp + 8 < hidden);

  const int32_t tot_rows = (w_up_rows > 0) ? w_up_rows : (hc * hidden);
  const int32_t e5_rb    = bf16_p5_e5_row_bytes(cols);
  const uint8_t* e5_base = w_up_ptr + bf16_p5_e5_plane_off(tot_rows, cols);
  uint32_t be0 = 0u, be8 = 0u;
  if constexpr (P5) {
    const uint8_t* be_ptr = w_up_ptr + bf16_p5_row_be_off(tot_rows, cols);
    be0 = v0 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + s_id * hidden + i0 + grp))
                           : static_cast<uint32_t>(p5_base_exp)) : 0u;
    be8 = v8 ? (p5_per_row ? static_cast<uint32_t>(__ldg(be_ptr + s_id * hidden + i0 + grp + 8))
                           : static_cast<uint32_t>(p5_base_exp)) : 0u;
  }

  const bool up_a16 = P5
      ? (((reinterpret_cast<uintptr_t>(w_up_ptr) | static_cast<uintptr_t>(cols)) & 15u) == 0u)
      : (((reinterpret_cast<uintptr_t>(w_up_ptr) | static_cast<uintptr_t>(row_bytes)) & 15u) == 0u);
  const bool e5_a8 = P5 &&
      (((reinterpret_cast<uintptr_t>(e5_base) | static_cast<uintptr_t>(e5_rb)) & 7u) == 0u) && ((cols & 63) == 0);
  const bool lo_a16 = (((reinterpret_cast<uintptr_t>(hc_lo_bf16) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);

  auto prefetch_a_hw = [&](int stage, int k0) {
    if constexpr (P5) {
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 4) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        uint8_t* row_s = reinterpret_cast<uint8_t*>(&sm.main.s_a[stage][r_loc][0]);
        if (l_col < 4) {
          cp_async_cg_evict_first_16(row_s + (l_col << 4),
                                     w_up_ptr + static_cast<size_t>(gr) * cols + k0 + (l_col << 4), ef_pol);
        }
        if (l_col < 5) {
          const uint8_t* e5_p = e5_base + static_cast<size_t>(gr) * e5_rb + static_cast<size_t>(k0 >> 3) * 5 + (l_col << 3);
          if (e5_a8) {
            reinterpret_cast<uint2*>(row_s + 64)[l_col] = ld_global_evict_first_u2(e5_p, ef_pol);
          } else {
            const int off = l_col << 3;
            #pragma unroll 1
            for (int b = 0; b < 8; ++b) row_s[64 + off + b] = __ldg(e5_p + b);
          }
        }
      }
      cp_async_commit();
    } else {
      const int n_el = min(64, cols - k0);
      if ((l_col << 3) < n_el) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
          const int r_loc = (p << 4) + l_row;
          const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
          const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes;
          cp_async_cg_evict_first_16(&sm.main.s_a[stage][r_loc][(l_col ^ (r_loc & 7)) << 3],
                                     rp + static_cast<size_t>(k0) * 2 + (l_col << 4), ef_pol);
        }
      }
      cp_async_commit();
    }
  };

  auto prefetch_a_fb = [&](int stage, int k0) {
    const int n_el = min(64, cols - k0);
    if constexpr (P5) {
      const int e5_lim = (n_el * 5) >> 3;
      #pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 4) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        uint8_t* row_s = reinterpret_cast<uint8_t*>(&sm.main.s_a[stage][r_loc][0]);
        if (l_col < 4 && (l_col << 4) < n_el) {
          const int off = l_col << 4;
          const uint8_t* src = w_up_ptr + static_cast<size_t>(gr) * cols + k0 + off;
          #pragma unroll 1
          for (int b = 0; b < 16; ++b) row_s[off + b] = (off + b < n_el) ? __ldg(src + b) : uint8_t(0u);
        }
        if (l_col < 5 && (l_col << 3) < e5_lim) {
          const uint8_t* e5_p = e5_base + static_cast<size_t>(gr) * e5_rb + static_cast<size_t>(k0 >> 3) * 5 + (l_col << 3);
          const int off = l_col << 3;
          #pragma unroll 1
          for (int b = 0; b < 8; ++b) row_s[64 + off + b] = (off + b < e5_lim) ? __ldg(e5_p + b) : uint8_t(0u);
        }
      }
    } else if ((l_col << 3) < n_el) {
      #pragma unroll 1
      for (int p = 0; p < 4; ++p) {
        const int r_loc = (p << 4) + l_row;
        const int gr = (p < hc) ? (p * hidden + min(i0 + l_row, hidden - 1)) : 0;
        const uint8_t* rp = w_up_ptr + static_cast<size_t>(gr) * row_bytes + static_cast<size_t>(k0) * 2 + (l_col << 4);
        uint8_t* dst = reinterpret_cast<uint8_t*>(&sm.main.s_a[stage][r_loc][(l_col ^ (r_loc & 7)) << 3]);
        #pragma unroll 1
        for (int b = 0; b < 16; ++b) dst[b] = __ldg(rp + b);
      }
    }
  };

  const bool uses_hw_cp = P5 ? (up_a16 && ((cols & 63) == 0)) : up_a16;
  float acc[NT * 4];
  #pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.0f;

  if (cols > 0) {
    if (uses_hw_cp) prefetch_a_hw(0, 0);
    else            prefetch_a_fb(0, 0);
  }

  #pragma unroll 1
  for (int k0 = 0; k0 < cols; k0 += 64) {
    const int stage = (k0 >> 6) & 1;
    const int next  = stage ^ 1;
    const int n_el  = min(64, cols - k0);
    const bool has_next = (k0 + 64 < cols);
    if (has_next && uses_hw_cp) prefetch_a_hw(next, k0 + 64);
    if (k0 == 0) strata_pdl_wait();
    const int b_lim_u4 = n_el >> 3;
    #pragma unroll
    for (int idx = tid; idx < M_TILE * 8; idx += 128) {
      const int ti   = idx >> 3;
      const int b_tj = idx & 7;
      if (lo_a16) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ti < rem && b_tj < b_lim_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
              hc_lo_bf16 + static_cast<size_t>(m0 + ti) * cols + k0 + (b_tj << 3)));
        }
        reinterpret_cast<uint4*>(&sm.main.s_b[ti][b_tj << 3])[0] = v;
      } else {
        #pragma unroll 1
        for (int e = 0; e < 8; ++e) {
          const int col = k0 + (b_tj << 3) + e;
          sm.main.s_b[ti][(b_tj << 3) + e] = (ti < rem && b_tj < b_lim_u4 && col < cols)
              ? __ldg(hc_lo_bf16 + static_cast<size_t>(m0 + ti) * cols + col) : __float2bfloat16_rn(0.0f);
        }
      }
    }
    if (uses_hw_cp) {
      if (has_next) cp_async_wait<1>();
      else          cp_async_wait<0>();
    }
    __syncthreads();
    if (has_next && !uses_hw_cp) prefetch_a_fb(next, k0 + 64);

    if (vs) {
      const int n_k16 = n_el >> 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
      if constexpr (P5) {
        #pragma unroll 1
        for (int s = 0; s < n_k16; ++s) {
          const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra0][0]);
          const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra8][0]);
          const int g8_0 = s << 1;
          const int g8_1 = g8_0 + 1;
          const uint32_t a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 64 + g8_0 * 5, t4, be0) : 0u;
          const uint32_t a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 64 + g8_0 * 5, t4, be8) : 0u;
          const uint32_t a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 64 + g8_1 * 5, t4, be0) : 0u;
          const uint32_t a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 64 + g8_1 * 5, t4, be8) : 0u;
          const int sb_off = (s << 4) + (t4 << 1);
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok_b = (t << 3) + grp;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off + 8]);
            mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                              a0, a1, a2, a3, b0, b1);
          }
        }
      } else
#endif
      for (int s = 0; s < n_k16; ++s) {
        uint32_t a0, a1, a2, a3;
        if constexpr (P5) {
          const uint8_t* r0_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra0][0]);
          const uint8_t* r8_s = reinterpret_cast<const uint8_t*>(&sm.main.s_a[stage][ra8][0]);
          const int g8_0 = s << 1;
          const int g8_1 = g8_0 + 1;
          a0 = v0 ? bf16_p5_load2_smem(r0_s + (g8_0 << 3), r0_s + 64 + g8_0 * 5, t4, be0) : 0u;
          a1 = v8 ? bf16_p5_load2_smem(r8_s + (g8_0 << 3), r8_s + 64 + g8_0 * 5, t4, be8) : 0u;
          a2 = v0 ? bf16_p5_load2_smem(r0_s + (g8_1 << 3), r0_s + 64 + g8_1 * 5, t4, be0) : 0u;
          a3 = v8 ? bf16_p5_load2_smem(r8_s + (g8_1 << 3), r8_s + 64 + g8_1 * 5, t4, be8) : 0u;
        } else {
          const int c0 = (((s << 1) | 0) ^ grp) << 3;
          const int c1 = (((s << 1) | 1) ^ grp) << 3;
          a0 = v0 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra0][c0 + (t4 << 1)]) : 0u;
          a1 = v8 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra8][c0 + (t4 << 1)]) : 0u;
          a2 = v0 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra0][c1 + (t4 << 1)]) : 0u;
          a3 = v8 ? *reinterpret_cast<const uint32_t*>(&sm.main.s_a[stage][ra8][c1 + (t4 << 1)]) : 0u;
        }
        const int sb_off = (s << 4) + (t4 << 1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int tok_b = (t << 3) + grp;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.main.s_b[tok_b][sb_off + 8]);
          mma_m16n8k16_bf16(acc[4 * t + 0], acc[4 * t + 1], acc[4 * t + 2], acc[4 * t + 3],
                            a0, a1, a2, a3, b0, b1);
        }
      }
    }
    if (has_next) __syncthreads();
  }

  __syncthreads();
  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(hc) * hidden;
  if (vs) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (v0) {
        float g0 = 0.0f, g1 = 0.0f;
        hc_eval_sigmoid_pair_exact(is_neutr, tbl,
                                   tok0 < rem, acc[4 * t + 0],
                                   tok1 < rem, acc[4 * t + 1],
                                   g0, g1, &ex, &tl);
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp] = g0;
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp] = g1;
      }
      if (v8) {
        float g2 = 0.0f, g3 = 0.0f;
        hc_eval_sigmoid_pair_exact(is_neutr, tbl,
                                   tok0 < rem, acc[4 * t + 2],
                                   tok1 < rem, acc[4 * t + 3],
                                   g2, g3, &ex, &tl);
        if (tok0 < rem) sm.ep.s_red[s_id][tok0][grp + 8] = g2;
        if (tok1 < rem) sm.ep.s_red[s_id][tok1][grp + 8] = g3;
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  const float inv_hc = 1.0f / static_cast<float>(hc);
  const int tot_out = M_TILE * 16;
  for (int idx = tid; idx < tot_out; idx += 128) {
    const int tok   = idx >> 4;
    const int d_loc = idx & 15;
    if (tok < rem && i0 + d_loc < hidden) {
      const float* xn_tok = xn_f32 + static_cast<size_t>(m0 + tok) * hc_dim + i0 + d_loc;
      float sum = __ldg(xn_tok) * sm.ep.s_red[0][tok][d_loc];
      if (hc > 1) sum = fmaf(__ldg(xn_tok + hidden),     sm.ep.s_red[1][tok][d_loc], sum);
      if (hc > 2) sum = fmaf(__ldg(xn_tok + 2 * hidden), sm.ep.s_red[2][tok][d_loc], sum);
      if (hc > 3) sum = fmaf(__ldg(xn_tok + 3 * hidden), sm.ep.s_red[3][tok][d_loc], sum);
      const float val = sum * inv_hc;
      if (mixed_f32) mixed_f32[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc] = val;
      if (mixed_h)   mixed_h[static_cast<size_t>(m0 + tok) * hidden + i0 + d_loc]   = __float2half_rn(fminf(fmaxf(val, -65000.0f), 65000.0f));
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// 2F. Q8_P Turbo Suite (STRATA_NO_HC_TURBO=1 kill-switch; exact 170-SM wave-fitting for RTX 5090!):
//   - k_m9_hc_down_q8p_m1_turbo: M=1, exact 170 CTAs (inj gets 1 heavy row + PDL prefetch; down CTAs run
//     2-row v8.b32 register pipeline reusing s_x in SMEM -> 1.5x less L2 traffic, 0 wave-tail, bit-exact!).
//   - k_m9_hc_down_q8p_sk_turbo<BM, SK, R_CTA, MAX_BLKS>: M=2..8, fused last-CTA SK-reduce + SiLU + y_inj
//     (eliminates k_m9_hc_down_sk_reduce_silu = -80 full-grid drains/round!), 1 warp/row, pure FP32-pipe
//     hc_i8x4_to_f4 reused up to 8x, bank-conflict-free float4 s_x, exact 170 CTAs at R_CTA=16, SK=10!
//   - k_m9_hc_up_q8p_u4_turbo<BM, X_F16>: M=1..8, cols=256, rb=272, hc=4; zero s_w SMEM, zero cp.async,
//     16-thr/row coalesced ld_global_evict_first_u4 + 2-row register pipeline + double-buffered s_sig,
//     510 CTAs (3 CTAs/SM on 170 SMs, 99.6% balanced!).
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_q8p_m1_turbo(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const float* __restrict__ x_f32,
    float* __restrict__ y_lo, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ float4 s_x[256][8];
  __shared__ float s_wred[8];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int eff_inj = (w_inj_ptr != nullptr && y_inj != nullptr && inj_rows > 0) ? inj_rows : 0;
  const int bx   = static_cast<int>(blockIdx.x);
  const int gsz  = static_cast<int>(gridDim.x);
  const int nb32 = cols >> 5;
  const int cols4 = cols >> 2;
  const int sc_off = q8p_scale_off(cols);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool is_inj = (bx < eff_inj);
  const int dn_bx = bx - eff_inj;
  const int dn_grid = gsz - eff_inj;
  if (!is_inj && (dn_grid <= 0 || dn_bx >= down_rows)) return;
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);
  const bool dn_a32  = (!is_inj) && (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(down_rb) |
                                       static_cast<uintptr_t>(sc_off)) & 31u) == 0u);

  auto f4dot_i8 = [](uint32_t w, float4 a, float s) -> float {
    s = fmaf(static_cast<float>(static_cast<int8_t>(w)),       a.x, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 8)),  a.y, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 16)), a.z, s);
    s = fmaf(static_cast<float>(static_cast<int8_t>(w >> 24)), a.w, s);
    return s;
  };

  uint4 qa0 = make_uint4(0u, 0u, 0u, 0u), qb0 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t sc0 = 0u;
  if (!is_inj && dn_a32 && tid < nb32) {
    const uint8_t* rp0 = w_down_ptr + static_cast<size_t>(dn_bx) * down_rb;
    ld_global_evict_first_256b(rp0 + (tid << 5), qa0, qb0);
    sc0 = ldg_cs_u16(reinterpret_cast<const uint16_t*>(rp0 + sc_off) + tid);
  } else if (is_inj && inj_qtype == GGML_BF16 && inj_a16 && tid < (cols >> 3)) {
    const uint8_t* irp0 = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    qa0 = ld_global_evict_first_u4(irp0 + (tid << 4), ef_pol);
    if (tid + 256 < (cols >> 3)) qb0 = ld_global_evict_first_u4(irp0 + ((tid + 256) << 4), ef_pol);
  }

  strata_pdl_wait();

  if (cols4 == 2048) {
    float4 xr[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) xr[k] = __ldg(x4 + (k << 8) + tid);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = (k << 8) + tid;
      const int blk = j >> 3;
      s_x[blk][(j & 7) ^ (blk & 7)] = xr[k];
    }
  } else {
    for (int j = tid; j < cols4; j += 256) {
      const int blk = j >> 3;
      s_x[blk][(j & 7) ^ (blk & 7)] = __ldg(x4 + j);
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  if (is_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    float acc = 0.0f;
    if (inj_qtype == GGML_BF16 && inj_a16) {
      const int n_u4 = cols >> 3;
      auto dot_bf16_u4 = [&](int j, uint4 v) {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int blk = j >> 2;
        const int c2  = (j & 3) << 1;
        const int bsw = blk & 7;
        const float4 a0 = s_x[blk][(c2 + 0) ^ bsw];
        const float4 a1 = s_x[blk][(c2 + 1) ^ bsw];
        acc = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w,
              fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, acc))))))));
      };
      uint4 q2 = make_uint4(0u, 0u, 0u, 0u), q3 = make_uint4(0u, 0u, 0u, 0u);
      if (tid + 512 < n_u4) q2 = ld_global_evict_first_u4(rp + ((tid + 512) << 4), ef_pol);
      if (tid + 768 < n_u4) q3 = ld_global_evict_first_u4(rp + ((tid + 768) << 4), ef_pol);
      if (tid < n_u4)       dot_bf16_u4(tid, qa0);
      if (tid + 256 < n_u4) dot_bf16_u4(tid + 256, qb0);
      if (tid + 512 < n_u4) dot_bf16_u4(tid + 512, q2);
      if (tid + 768 < n_u4) dot_bf16_u4(tid + 768, q3);
      for (int j = tid + 1024; j < n_u4; j += 256) {
        dot_bf16_u4(j, ld_global_evict_first_u4(rp + (j << 4), ef_pol));
      }
    } else if (inj_qtype == GGML_BF16) {
      const uint16_t* wp16 = reinterpret_cast<const uint16_t*>(rp);
      for (int j = tid; j < cols; j += 256) {
        const float wf = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wp16 + j));
        const int blk = j >> 5;
        const float4 av = s_x[blk][((j >> 2) & 7) ^ (blk & 7)];
        const float xv = ((j & 2) == 0) ? (((j & 1) == 0) ? av.x : av.y) : (((j & 1) == 0) ? av.z : av.w);
        acc = fmaf(wf, xv, acc);
      }
    } else if (inj_a16) {
      for (int j = tid; j < cols4; j += 256) {
        const uint4 u = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
        const float4 wv = *reinterpret_cast<const float4*>(&u);
        const int blk = j >> 3;
        const float4 av = s_x[blk][(j & 7) ^ (blk & 7)];
        acc = fmaf(wv.x, av.x, fmaf(wv.y, av.y, fmaf(wv.z, av.z, fmaf(wv.w, av.w, acc))));
      }
    } else {
      const float* wp = reinterpret_cast<const float*>(rp);
      for (int j = tid; j < cols; j += 256) {
        const float wf = __ldg(wp + j);
        const int blk = j >> 5;
        const float4 av = s_x[blk][((j >> 2) & 7) ^ (blk & 7)];
        const float xv = ((j & 2) == 0) ? (((j & 1) == 0) ? av.x : av.y) : (((j & 1) == 0) ? av.z : av.w);
        acc = fmaf(wf, xv, acc);
      }
    }
    const float wv = warp_reduce_sum(acc);
    if (lane == 0) s_wred[wid] = wv;
    __syncthreads();
    strata_pdl_launch_dependents();
    if (tid == 0) {
      y_inj[bx] = ((s_wred[0] + s_wred[1]) + (s_wred[2] + s_wred[3]) +
                   (s_wred[4] + s_wred[5]) + (s_wred[6] + s_wred[7])) * inv_hc;
    }
    return;
  }

  const int sw = tid & 7;
  for (int dr = dn_bx; dr < down_rows; dr += dn_grid) {
    const int nxt = dr + dn_grid;
    uint4 qa_n = make_uint4(0u, 0u, 0u, 0u), qb_n = make_uint4(0u, 0u, 0u, 0u);
    uint16_t sc_n = 0u;
    if (nxt < down_rows && dn_a32 && tid < nb32) {
      const uint8_t* rpn = w_down_ptr + static_cast<size_t>(nxt) * down_rb;
      ld_global_evict_first_256b(rpn + (tid << 5), qa_n, qb_n);
      sc_n = ldg_cs_u16(reinterpret_cast<const uint16_t*>(rpn + sc_off) + tid);
    }
    float acc = 0.0f;
    if (tid < nb32) {
      if (!dn_a32) {
        const uint8_t* rp = w_down_ptr + static_cast<size_t>(dr) * down_rb + (tid << 5);
        sc0 = ldg_cs_u16(reinterpret_cast<const uint16_t*>(w_down_ptr + static_cast<size_t>(dr) * down_rb + sc_off) + tid);
        uint32_t w8[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) w8[i] = hc_ldg_u32_safe(rp + (i << 2), false);
        qa0 = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        qb0 = make_uint4(w8[4], w8[5], w8[6], w8[7]);
      }
      float s = 0.0f;
      s = f4dot_i8(qa0.x, s_x[tid][0 ^ sw], s);
      s = f4dot_i8(qa0.y, s_x[tid][1 ^ sw], s);
      s = f4dot_i8(qa0.z, s_x[tid][2 ^ sw], s);
      s = f4dot_i8(qa0.w, s_x[tid][3 ^ sw], s);
      s = f4dot_i8(qb0.x, s_x[tid][4 ^ sw], s);
      s = f4dot_i8(qb0.y, s_x[tid][5 ^ sw], s);
      s = f4dot_i8(qb0.z, s_x[tid][6 ^ sw], s);
      s = f4dot_i8(qb0.w, s_x[tid][7 ^ sw], s);
      acc = s * fp16_bits_to_fp32(sc0);
    }
    const float wv = warp_reduce_sum(acc);
    if (lane == 0) s_wred[wid] = wv;
    __syncthreads();
    if (nxt >= down_rows) strata_pdl_launch_dependents();
    if (tid == 0) {
      const float tot = ((s_wred[0] + s_wred[1]) + (s_wred[2] + s_wred[3]) +
                         (s_wred[4] + s_wred[5]) + (s_wred[6] + s_wred[7])) * inv_hc;
      y_lo[dr] = eval_silu(is_neutr, tbl, tot, &ex, &tl);
    }
    qa0 = qa_n;
    qb0 = qb_n;
    sc0 = sc_n;
    if (nxt < down_rows) __syncthreads();
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Grid: dim3(n_dn_blks + (has_inj ? 1 : 0), SK), Block: 256 (8 warps).
// Constraint: ((nb32 + SK - 1) / SK) <= MAX_BLKS, cols % 32 == 0, down_rows % R_CTA == 0 (or padded),
//             y_lo_sk has >= SK * M * down_rows floats, y_inj_sk has >= SK * M * inj_rows floats,
//             d_coop_cnt points to a zero-init uint32_t (self-resetting to 0u by last CTA -> CUDA-Graph safe!).
template <int BM, int SK, int R_CTA = 16, int MAX_BLKS = 28>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_q8p_sk_turbo(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt) {
  static_assert(R_CTA % 8 == 0 && MAX_BLKS <= 32, "R_CTA must be multiple of 8 and MAX_BLKS <= 32");
  alignas(16) __shared__ float4 s_x[4][BM][MAX_BLKS * 2];  // 28 KiB max at BM=8, MAX_BLKS=28 (0 bank conflicts!)
  __shared__ float s_inj_red[2][4][BM];                    // 256 B max
  __shared__ int32_t s_is_last;

  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr && y_inj_sk != nullptr);
  const bool is_inj  = (has_inj && static_cast<int>(blockIdx.x) == 0);
  const int  dn_bx   = has_inj ? (static_cast<int>(blockIdx.x) - 1) : static_cast<int>(blockIdx.x);
  const int  sk_id   = static_cast<int>(blockIdx.y);
  const int  tid     = threadIdx.x;
  const int  wid     = tid >> 5;
  const int  lane    = tid & 31;
  const int  nb32    = cols >> 5;
  const int  sc_off  = q8p_scale_off(cols);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const int k_beg = (nb32 * sk_id) / SK;
  const int k_end = (nb32 * (sk_id + 1)) / SK;
  const int n_blk = min(MAX_BLKS, max(0, k_end - k_beg));
  const int n_c8  = n_blk << 2;  // uint4 count for BF16 / half8 count for x_h (<= 128)
  const int rem   = min(BM, M);
  const int n_dn_blks = (down_rows + R_CTA - 1) / R_CTA;
  const int expected  = (n_dn_blks + (has_inj ? 1 : 0)) * SK - 1;

  const bool dn_a16  = (!is_inj) && (((reinterpret_cast<uintptr_t>(w_down_ptr) | static_cast<uintptr_t>(down_rb) |
                                       static_cast<uintptr_t>(sc_off)) & 15u) == 0u);
  const bool x_a16   = (((reinterpret_cast<uintptr_t>(x_h) | (static_cast<uintptr_t>(cols) << 1)) & 15u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  // Prefetch tile-0 weights (down row 0 OR inj chunk 0) BEFORE waiting on RMSNorm's x_h via PDL!
  const int r_base = dn_bx * R_CTA;
  const int b_loc0 = lane >> 1;  // 0..15
  const int h2     = lane & 1;   // 0..1
  uint4 q_pre = make_uint4(0u, 0u, 0u, 0u);
  uint16_t d_pre = 0u;
  if (!is_inj && n_blk > 0) {
    const int r0 = r_base + wid;
    if (r0 < down_rows && b_loc0 < n_blk && dn_a16) {
      const uint8_t* rp = w_down_ptr + static_cast<size_t>(r0) * down_rb;
      q_pre = ld_global_evict_first_u4(rp + ((k_beg + b_loc0) << 5) + (h2 << 4), ef_pol);
      d_pre = ldg_cs_u16(reinterpret_cast<const uint16_t*>(rp + sc_off) + k_beg + b_loc0);
    }
  } else if (is_inj && inj_qtype == GGML_BF16 && inj_a16 && n_c8 > 0) {
    const int lr0  = wid & 3;
    const int half = wid >> 2;
    const int j0   = (half << 5) + lane;
    if (lr0 < inj_rows && j0 < n_c8) {
      const uint8_t* rp = w_inj_ptr + static_cast<size_t>(lr0) * inj_rb + static_cast<size_t>(k_beg << 6);
      q_pre = ld_global_evict_first_u4(rp + (j0 << 4), ef_pol);
    }
  }

  strata_pdl_wait();

  // Load entire K-slice of x_h [M, n_blk*32] ONCE into bank-conflict-free float4 s_x!
  const int c8 = tid & 127;
  const int m_init = tid >> 7;
  #pragma unroll
  for (int m = m_init; m < BM; m += 2) {
    if (c8 < n_c8) {
      const int bl = c8 >> 2;
      const int hh = (c8 >> 1) & 1;
      const int k2 = c8 & 1;
      float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (m < rem) {
        if (x_a16) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(
              x_h + static_cast<size_t>(m) * cols + (k_beg << 5) + (c8 << 3)));
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
          const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
          const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
          f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
          f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
        } else {
          const __half* xp = x_h + static_cast<size_t>(m) * cols + (k_beg << 5) + (c8 << 3);
          f0 = make_float4(__half2float(__ldg(xp + 0)), __half2float(__ldg(xp + 1)),
                           __half2float(__ldg(xp + 2)), __half2float(__ldg(xp + 3)));
          f1 = make_float4(__half2float(__ldg(xp + 4)), __half2float(__ldg(xp + 5)),
                           __half2float(__ldg(xp + 6)), __half2float(__ldg(xp + 7)));
        }
      }
      const int x_idx = (bl << 1) | hh;
      s_x[(k2 << 1) | 0][m][x_idx] = f0;
      s_x[(k2 << 1) | 1][m][x_idx] = f1;
    }
  }
  __syncthreads();

  const int n_lo = M * down_rows;
  const int n_inj = has_inj ? (M * inj_rows) : 0;

  if (!is_inj) {
    constexpr int ROWS_PER_WARP = R_CTA / 8;
    #pragma unroll 1
    for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
      const int gr = r_base + (ri << 3) + wid;
      const bool gv = (gr < down_rows);
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      if (gv && n_blk > 0) {
        const uint8_t* rp = w_down_ptr + static_cast<size_t>(gr) * down_rb;
        const uint16_t* sc_p = reinterpret_cast<const uint16_t*>(rp + sc_off) + k_beg;
        for (int b_base = 0; b_base < n_blk; b_base += 16) {
          const int bl = b_base + b_loc0;
          if (bl < n_blk) {
            uint4 qv;
            uint16_t db;
            if (ri == 0 && b_base == 0 && dn_a16) {
              qv = q_pre;
              db = d_pre;
            } else if (dn_a16) {
              qv = ld_global_evict_first_u4(rp + ((k_beg + bl) << 5) + (h2 << 4), ef_pol);
              db = ldg_cs_u16(sc_p + bl);
            } else {
              const uint8_t* bp = rp + ((k_beg + bl) << 5) + (h2 << 4);
              qv = make_uint4(hc_ldg_u32_safe(bp + 0, false), hc_ldg_u32_safe(bp + 4, false),
                             hc_ldg_u32_safe(bp + 8, false), hc_ldg_u32_safe(bp + 12, false));
              db = ldg_cs_u16(sc_p + bl);
            }
            const float d_sc = fp16_bits_to_fp32(db);
            const float4 wf0 = hc_i8x4_to_f4(qv.x);
            const float4 wf1 = hc_i8x4_to_f4(qv.y);
            const float4 wf2 = hc_i8x4_to_f4(qv.z);
            const float4 wf3 = hc_i8x4_to_f4(qv.w);
            const int x_idx = (bl << 1) | h2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 a0 = s_x[0][m][x_idx];
              const float4 a1 = s_x[1][m][x_idx];
              const float4 a2 = s_x[2][m][x_idx];
              const float4 a3 = s_x[3][m][x_idx];
              float s = fmaf(wf0.x, a0.x, wf0.y * a0.y);
              s = fmaf(wf0.z, a0.z, fmaf(wf0.w, a0.w, s));
              s = fmaf(wf1.x, a1.x, fmaf(wf1.y, a1.y, fmaf(wf1.z, a1.z, fmaf(wf1.w, a1.w, s))));
              s = fmaf(wf2.x, a2.x, fmaf(wf2.y, a2.y, fmaf(wf2.z, a2.z, fmaf(wf2.w, a2.w, s))));
              s = fmaf(wf3.x, a3.x, fmaf(wf3.y, a3.y, fmaf(wf3.z, a3.z, fmaf(wf3.w, a3.w, s))));
              acc[m] = fmaf(s, d_sc, acc[m]);
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (gv && lane == 0 && m < rem) {
          y_lo_sk[static_cast<size_t>(sk_id) * n_lo + static_cast<size_t>(m) * down_rows + gr] = sum * inv_hc;
        }
      }
    }
  } else {
    const int half = wid >> 2;  // 0..1
    const int lr_s = wid & 3;   // 0..3
    const int n_f4 = n_blk << 3;
    for (int lr_base = 0; lr_base < inj_rows; lr_base += 4) {
      const int lr = lr_base + lr_s;
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
      if (lr < inj_rows && n_blk > 0) {
        const uint8_t* rp = w_inj_ptr + static_cast<size_t>(lr) * inj_rb;
        if (inj_qtype == GGML_BF16) {
          const uint8_t* rps = rp + static_cast<size_t>(k_beg << 6);
          for (int j = (half << 5) + lane; j < n_c8; j += 64) {
            uint4 v;
            if (lr_base == 0 && j == (half << 5) + lane && inj_a16) {
              v = q_pre;
            } else if (inj_a16) {
              v = ld_global_evict_first_u4(rps + (j << 4), ef_pol);
            } else {
              const uint8_t* bp = rps + (j << 4);
              v = make_uint4(hc_ldg_u32_safe(bp + 0, false), hc_ldg_u32_safe(bp + 4, false),
                             hc_ldg_u32_safe(bp + 8, false), hc_ldg_u32_safe(bp + 12, false));
            }
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int x_idx = j >> 1;
            const int k0s   = (j & 1) << 1;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 a0 = s_x[k0s][m][x_idx];
              const float4 a1 = s_x[k0s | 1][m][x_idx];
              acc[m] = fmaf(f0.x, a0.x, fmaf(f0.y, a0.y, fmaf(f1.x, a0.z, fmaf(f1.y, a0.w,
                       fmaf(f2.x, a1.x, fmaf(f2.y, a1.y, fmaf(f3.x, a1.z, fmaf(f3.y, a1.w, acc[m]))))))));
            }
          }
        } else {
          const uint8_t* rps = rp + static_cast<size_t>(k_beg << 7);
          for (int j = (half << 5) + lane; j < n_f4; j += 64) {
            float4 wv;
            if (inj_a16) {
              const uint4 u = ld_global_evict_first_u4(rps + (j << 4), ef_pol);
              wv = *reinterpret_cast<const float4*>(&u);
            } else {
              const float* fp = reinterpret_cast<const float*>(rps + (j << 4));
              wv = make_float4(__ldg(fp + 0), __ldg(fp + 1), __ldg(fp + 2), __ldg(fp + 3));
            }
            const int x_idx = j >> 2;
            const int k4    = j & 3;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 av = s_x[k4][m][x_idx];
              acc[m] = fmaf(wv.x, av.x, fmaf(wv.y, av.y, fmaf(wv.z, av.z, fmaf(wv.w, av.w, acc[m]))));
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) s_inj_red[half][lr_s][m] = sum;
      }
      __syncthreads();
      if (half == 0 && lr < inj_rows && lane < rem) {
        const float tot = (s_inj_red[0][lr_s][lane] + s_inj_red[1][lr_s][lane]) * inv_hc;
        y_inj_sk[static_cast<size_t>(sk_id) * n_inj + static_cast<size_t>(lane) * inj_rows + lr] = tot;
      }
      if (lr_base + 4 < inj_rows) __syncthreads();
    }
  }

  __syncthreads();
  if (tid == 0) {
    const int is_last = (hc_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(expected)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  float ex = 0.0f, tl = 0.0f;
  for (int idx = tid; idx < n_lo; idx += 256) {
    float s = hc_ld_cg_f32(y_lo_sk + idx);
    #pragma unroll
    for (int k = 1; k < SK; ++k) s += hc_ld_cg_f32(y_lo_sk + static_cast<size_t>(k) * n_lo + idx);
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
    y_lo_h[idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
  }
  if (has_inj) {
    for (int idx = tid; idx < n_inj; idx += 256) {
      float s = hc_ld_cg_f32(y_inj_sk + idx);
      #pragma unroll
      for (int k = 1; k < SK; ++k) s += hc_ld_cg_f32(y_inj_sk + static_cast<size_t>(k) * n_inj + idx);
      y_inj[idx] = s;
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Unified M=1..8 Q8_P HC_UP Turbo (cols=256, row_bytes=272, hc=4, hidden % 2 == 0, ptr 16B-aligned).
// Zero s_w SMEM, zero cp.async, 16-thr/row coalesced 256B u4 loads + 2-row register pipeline!
// Recommended grid: dim3(min(hidden >> 1, 3 * num_sms)) = 510 CTAs on RTX 5090 (170 SMs), block: 128.
template <int BM, bool X_F16>
__global__ __launch_bounds__(128, 4)
void k_m9_hc_up_q8p_u4_turbo(
    const uint8_t* __restrict__ w_up_ptr, int32_t hidden, int32_t M,
    const void* __restrict__ hc_lo_ptr, const void* __restrict__ xn_ptr,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  alignas(16) __shared__ float4 s_lo_q[4][BM][16];  // 1 KiB (BM=1) .. 8 KiB (BM=8), 0 bank conflicts!
  __shared__ float s_sig[2][BM][4][2];              // 16 B (BM=1) .. 512 B (BM=8), double-buffered!

  const int n_tiles = hidden >> 1;  // 2 dims/tile -> 1,024 tiles for hidden=2048!
  const int beg = (n_tiles * static_cast<int>(blockIdx.x)) / static_cast<int>(gridDim.x);
  const int end = (n_tiles * (static_cast<int>(blockIdx.x) + 1)) / static_cast<int>(gridDim.x);
  if (beg >= end) return;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..3 = stream s_id
  const int lane   = tid & 31;
  const int r_pair = lane >> 4;  // 0..1 = dim within tile
  const int t16    = lane & 15;  // 0..15 (16 x 16B = 256B exact!)
  const int b_sc   = t16 >> 1;   // 0..7 Q8_P block
  const int src_l  = r_pair << 4;
  const int rem    = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool up_a16 = ((reinterpret_cast<uintptr_t>(w_up_ptr) & 15u) == 0u);
  const bool lo_a16 = ((reinterpret_cast<uintptr_t>(hc_lo_ptr) & 15u) == 0u);

  auto extract_scale = [&](uint4 sc_u4) -> float {
    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, sc_u4.x, src_l);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, sc_u4.y, src_l);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, sc_u4.z, src_l);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, sc_u4.w, src_l);
    const uint32_t wv = (b_sc < 4) ? ((b_sc < 2) ? sx : sy) : ((b_sc < 6) ? sz : sw);
    return fp16_bits_to_fp32(static_cast<uint16_t>((wv >> ((b_sc & 1) << 4)) & 0xFFFFu));
  };

  auto load_row = [&](int tile, uint4& qv, uint4& scv) {
    const int dim = (tile << 1) + r_pair;
    const uint8_t* rp = w_up_ptr + static_cast<size_t>(wid * hidden + dim) * 272;
    if (up_a16) {
      qv = ld_global_evict_first_u4(rp + (t16 << 4), ef_pol);
      if (t16 == 0) scv = ld_global_evict_first_u4(rp + 256, ef_pol);
    } else {
      const uint8_t* qp = rp + (t16 << 4);
      qv = make_uint4(hc_ldg_u32_safe(qp + 0, false), hc_ldg_u32_safe(qp + 4, false),
                      hc_ldg_u32_safe(qp + 8, false), hc_ldg_u32_safe(qp + 12, false));
      if (t16 == 0) {
        scv = make_uint4(hc_ldg_u32_safe(rp + 256, false), hc_ldg_u32_safe(rp + 260, false),
                         hc_ldg_u32_safe(rp + 264, false), hc_ldg_u32_safe(rp + 268, false));
      }
    }
  };

  // Prefetch tile 0 BEFORE waiting on HC_DOWN via Blackwell PDL!
  uint4 q_cur = make_uint4(0u, 0u, 0u, 0u);
  uint4 sc_cur = make_uint4(0u, 0u, 0u, 0u);
  load_row(beg, q_cur, sc_cur);

  strata_pdl_wait();

  if constexpr (X_F16) {
    const __half* lo_h = reinterpret_cast<const __half*>(hc_lo_ptr);
    for (int idx = tid; idx < BM * 32; idx += 128) {
      const int m  = idx >> 5;
      const int c8 = idx & 31;
      const int lt = c8 >> 1;
      const int k2 = c8 & 1;
      float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (m < rem) {
        if (lo_a16) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(lo_h + static_cast<size_t>(m) * 256) + c8);
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
          const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
          const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
          f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
          f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
        } else {
          const __half* lp = lo_h + static_cast<size_t>(m) * 256 + (c8 << 3);
          f0 = make_float4(__half2float(__ldg(lp + 0)), __half2float(__ldg(lp + 1)),
                           __half2float(__ldg(lp + 2)), __half2float(__ldg(lp + 3)));
          f1 = make_float4(__half2float(__ldg(lp + 4)), __half2float(__ldg(lp + 5)),
                           __half2float(__ldg(lp + 6)), __half2float(__ldg(lp + 7)));
        }
      }
      s_lo_q[(k2 << 1) | 0][m][lt] = f0;
      s_lo_q[(k2 << 1) | 1][m][lt] = f1;
    }
  } else {
    const float* lo_f = reinterpret_cast<const float*>(hc_lo_ptr);
    for (int idx = tid; idx < BM * 64; idx += 128) {
      const int m  = idx >> 6;
      const int c4 = idx & 63;
      const int lt = c4 >> 2;
      const int k4 = c4 & 3;
      float4 fv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (m < rem) {
        if (lo_a16) {
          fv = __ldg(reinterpret_cast<const float4*>(lo_f + static_cast<size_t>(m) * 256) + c4);
        } else {
          const float* lp = lo_f + static_cast<size_t>(m) * 256 + (c4 << 2);
          fv = make_float4(__ldg(lp + 0), __ldg(lp + 1), __ldg(lp + 2), __ldg(lp + 3));
        }
      }
      s_lo_q[k4][m][lt] = fv;
    }
  }
  __syncthreads();

  float ex = 0.0f, tl = 0.0f;
  const size_t hc_dim = static_cast<size_t>(4) * hidden;
  int st = 0;

  for (int tile = beg; tile < end; ++tile) {
    const int nxt = tile + 1;
    uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint4 sc_nxt = make_uint4(0u, 0u, 0u, 0u);
    if (nxt < end) load_row(nxt, q_nxt, sc_nxt);

    const float d_sc = extract_scale(sc_cur);
    const float4 wf0 = hc_i8x4_to_f4(q_cur.x);
    const float4 wf1 = hc_i8x4_to_f4(q_cur.y);
    const float4 wf2 = hc_i8x4_to_f4(q_cur.z);
    const float4 wf3 = hc_i8x4_to_f4(q_cur.w);

    float dot[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float4 a0 = s_lo_q[0][m][t16];
      const float4 a1 = s_lo_q[1][m][t16];
      const float4 a2 = s_lo_q[2][m][t16];
      const float4 a3 = s_lo_q[3][m][t16];
      float s = fmaf(wf0.x, a0.x, wf0.y * a0.y);
      s = fmaf(wf0.z, a0.z, fmaf(wf0.w, a0.w, s));
      s = fmaf(wf1.x, a1.x, fmaf(wf1.y, a1.y, fmaf(wf1.z, a1.z, fmaf(wf1.w, a1.w, s))));
      s = fmaf(wf2.x, a2.x, fmaf(wf2.y, a2.y, fmaf(wf2.z, a2.z, fmaf(wf2.w, a2.w, s))));
      s = fmaf(wf3.x, a3.x, fmaf(wf3.y, a3.y, fmaf(wf3.z, a3.z, fmaf(wf3.w, a3.w, s))));
      dot[m] = s * d_sc;
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      dot[m] += __shfl_xor_sync(0xFFFFFFFFu, dot[m], 8);
      dot[m] += __shfl_xor_sync(0xFFFFFFFFu, dot[m], 4);
      dot[m] += __shfl_xor_sync(0xFFFFFFFFu, dot[m], 2);
      dot[m] += __shfl_xor_sync(0xFFFFFFFFu, dot[m], 1);
      if (t16 == 0 && m < rem) {
        s_sig[st][m][wid][r_pair] = eval_sigmoid(is_neutr, tbl, dot[m], &ex, &tl);
      }
    }
    __syncthreads();
    if (nxt == end) strata_pdl_launch_dependents();

    const int i0 = tile << 1;
    if (tid < BM * 2) {
      const int tok = tid >> 1;
      const int dp  = tid & 1;
      if (tok < rem) {
        const int col = i0 + dp;
        float sum;
        if constexpr (X_F16) {
          const __half* xp = reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + col;
          sum = __half2float(__ldg(xp)) * s_sig[st][tok][0][dp];
          sum = fmaf(__half2float(__ldg(xp + hidden)),     s_sig[st][tok][1][dp], sum);
          sum = fmaf(__half2float(__ldg(xp + 2 * hidden)), s_sig[st][tok][2][dp], sum);
          sum = fmaf(__half2float(__ldg(xp + 3 * hidden)), s_sig[st][tok][3][dp], sum);
        } else {
          const float* xp = reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + col;
          sum = __ldg(xp) * s_sig[st][tok][0][dp];
          sum = fmaf(__ldg(xp + hidden),     s_sig[st][tok][1][dp], sum);
          sum = fmaf(__ldg(xp + 2 * hidden), s_sig[st][tok][2][dp], sum);
          sum = fmaf(__ldg(xp + 3 * hidden), s_sig[st][tok][3][dp], sum);
        }
        const float val = sum * 0.25f;
        const size_t oidx = static_cast<size_t>(tok) * hidden + col;
        if (mixed_f32) mixed_f32[oidx] = val;
        if (mixed_h)   mixed_h[oidx]   = __float2half_rn(fminf(fmaxf(val, -65000.0f), 65000.0f));
      }
    }
    q_cur = q_nxt;
    sc_cur = sc_nxt;
    st ^= 1;
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// =============================================================================
// 2G. v5 Q8_P SoA + Tensor-Core HyperConnection Suite (STRATA_NO_HC_TURBO=1)
//
// Exact launch contracts (0.000000 KL; FP16 block scales applied in FP32 outside mma):
//
// 1) k_m9_hc_down_q8p_sk8_tc<BM>   (BM in {4, 8}, M in [2..BM], cols==8192, down_rb==8704, down_rows==256)
//    - Grid:  dim3(has_inj ? 33 : 32, 8)   [256 CTAs + 8 inj CTAs; R_CTA=8, SK=8]
//    - Block: dim3(256)                    [8 warps/CTA, 1 row/warp, 1 coalesced v8.b32/lane]
//    - Dyn SMEM: 0 (static 18,116 B at BM=4, 27,396 B at BM=8 -> 3+ CTAs/SM on sm_120a)
//    - Scratch: y_lo_sk >= 8 * M * 256 floats (16B-aligned),
//               y_inj_sk >= 8 * M * inj_rows floats when has_inj (16B-aligned),
//               d_coop_cnt = engine d_coop_cnt + 105 (zero-init uint32_t, self-resetting to 0u)
//    - Example:
//        strata_launch_pdl(
//            k_m9_hc_down_q8p_sk8_tc<BM>, dim3(has_inj ? 33 : 32, 8), dim3(256), 0, stream,
//            w_down.ptr, w_down.rows, w_down.row_bytes,
//            inj_ptr, inj_qt, inj_rows, inj_rb,
//            w_down.cols, xn_h, M, y_lo_sk, y_inj_sk,
//            hc_lo_h, has_inj ? inj_dst : static_cast<float*>(nullptr), inv_hc,
//            cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 105);
//
// 2) k_m9_hc_down_q8p_1pass_tc<BM>   (BM in {4, 8, 16}, M in [1..BM], cols==8192, down_rb==8704, down_rows==256)
//    - Single-pass, zero-coop, zero-scratch-roundtrip replacement for sk8_tc:
//      * Grid:  m9_hc_down_q8p_1pass_tc_grid(down_rows, w_inj_eff ? inj_rows : 0)
//        Controlled by STRATA_HC_DOWN_1PASS_TC:
//          0 (default) -> fast coalesced direct-register R=1 (256+inj CTAs, 4t/blk uint2+uint4)
//          v8|sc0|-1 -> legacy 1t/blk v8.b32 R=1 with x_h prefetch (257+inj CTAs, 1 idle sentinel)
//          r2|reg2|-2 -> fast coalesced direct-register R=2 (129+inj CTAs, 128 active, 1 wave on 170 SMs)
//          r4|reg4|-4 -> fast coalesced direct-register R=4 (65+inj CTAs, 64 active, 4x less x_h L2)
//          r8|reg8|-8 -> fast coalesced direct-register R=8 (33+inj CTAs, 32 active, 8x less x_h L2)
//          1|2 -> opt-in Tensor Core mma.m16n8k16 R_CTA=2 (128+inj CTAs)
//          4 -> opt-in TC R_CTA=4 (64+inj CTAs)
//          8 -> opt-in TC R_CTA=8 (32+inj CTAs)
//      * Block: dim3(256)  [8 warps/CTA]
//      * Dyn SMEM: 0
//        - s_x (XOR-swizzled uint4, bank-free): 8 KB (BM=4), 16 KB (BM=8, K_TILE=1024), 16 KB (BM=16, K_TILE=512)
//        - union(s_aq+s_as, s_red): 8,832 B (BM<=8), 4,480 B (BM=16)
//        - Total static SMEM: 17,024 B (BM=4), 25,216 B (BM=8), 20,864 B (BM=16)
//      * Math: exact hc_i8x2_to_h2_exact_u32 + mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//              with FP16 block scales applied in FP32 outside mma (0.000000 KL matching sk8_tc),
//              warp/CTA tree sum, hc_eval_silu_4_exact in parallel epilogue -> direct y_lo_h / y_inj write!
//      * Zero d_coop_cnt atomics, zero global scratch roundtrip.
//      * inj_qtype in {GGML_BF16, GGML_F32}; w_inj_ptr/y_inj optional (pass nullptr/0 to skip).
//      * Example:
//          strata_launch_pdl(
//              k_m9_hc_down_q8p_1pass_tc<BM>,
//              m9_hc_down_q8p_1pass_tc_grid(w_down.rows, has_inj ? inj_rows : 0),
//              dim3(256), 0, stream,
//              w_down.ptr, w_down.rows, w_down.row_bytes,
//              inj_ptr, inj_qt, inj_rows, inj_rb,
//              w_down.cols, xn_h, M,
//              hc_lo_h, has_inj ? inj_dst : static_cast<float*>(nullptr), inv_hc,
//              cfg.is_neutr, d_tbl, d_excess, d_tail);
//
// 2b) k_m9_hc_down_q8p_splitk_f32l1<BM>  (BM in {4, 8, 16}, M in [1..BM], cols==8192, down_rb==8704, down_rows==256)
//    - Standalone 0-spill Split-K16 FP32-L1 kernel (R_CTA=8, K_SPLITS=16, B_THR=256, THR_K=32, THR_R=8, R_PASS=1).
//    - Grid:  m9_hc_down_q8p_splitk_grid(eff_inj > 0) -> dim3(has_inj ? 33 : 32, 16) [512 active + optional inj at bx=32,by=0]
//    - Block: dim3(256)  [8 warps/CTA, 1 row/warp, 1 coalesced uint4/lane, 1 uint16_t scale/2 lanes]
//    - Scratch: y_tmp >= BM * 256 zero-init floats (16 KiB at BM=16; self-reset to 0.0f by s_last!),
//               d_cnt >= 32 zero-init uint32_t counters (e.g. d_coop_cnt + 160; self-reset to 0u by s_last!).
//               100% CUDA-Graph safe with zero external memset. (NOTE: d_coop_cnt + 128..159 is reserved!)
//    - Static SMEM: 4 B (s_last) + 64 B (cta_record_telemetry<8>) = 68 B; Dyn SMEM: 0 B.
//    - Toggle: STRATA_HC_DOWN_SPLITK=0|1 (default 1 via strata_hc_down_splitk_enabled()).
//
// 3) k_m9_hc_up_q8p_soa_tc<BM, X_F16>   (BM in 1..16, e.g. {1, 4, 8, 16}, 1 <= M <= BM, hc==4, cols==256)
//    - SoA layout (0 extra bytes vs AoS [4*H, 272]):
//        w_up_q  : [4 * hidden, 256] int8_t   (32B-aligned recommended)
//        w_up_sc : [4 * hidden,   8] uint16_t (16B-aligned recommended; e.g. w_up_q + 4*H*256)
//    - Grid:  m9_hc_up_q8p_soa_tc_grid(hidden)  [(H + 3) >> 2 = 512 CTAs for H=2048]
//    - Block: dim3(128)                    [4 warps/CTA, 1 warp/stream, 1 coalesced v8.b32/lane]
//    - Dyn SMEM: 0 (static 1,216 B at BM=1; 6,976 B at BM=4; 9,344 B at BM=8; 14,080 B at BM=16)
//    - Restored fast 191612b s_aq+mma Tensor-Core path (regs=60, 0 B spills, 0 B spline SMEM).
//    - Example:
//        strata_launch_pdl(
//            k_m9_hc_up_q8p_soa_tc<BM, X_F16>, dim3((H + 3) >> 2), dim3(128), 0, stream,
//            w_up_q, w_up_sc, H, M, hc_lo_ptr, xn_ptr, up_mixed_f32, mixed_h_out,
//            cfg.is_neutr, d_tbl, d_excess, d_tail);
// =============================================================================

__host__ static inline dim3 m9_hc_down_q8p_sk8_tc_grid(bool has_inj) {
  return dim3(has_inj ? 33u : 32u, 8u, 1u);
}

__host__ static inline dim3 m9_hc_down_q8p_splitk_grid(bool has_inj) {
  const int sk = strata_hc_down_splitk_sk();
  if (sk == 16 && strata_hc_down_r32_b512_enabled()) {
    return dim3(has_inj ? 9u : 8u, 16u, 1u);
  }
  return dim3(has_inj ? 33u : 32u, static_cast<uint32_t>(sk), 1u);
}

__host__ static inline dim3 m9_hc_down_q8p_1pass_tc_grid(int32_t down_rows, int32_t eff_inj_rows) {
  const int32_t inj = (eff_inj_rows > 0) ? eff_inj_rows : 0;
  const int r_cta = (down_rows == 256) ? strata_hc_down_1pass_tc_rcta() : 1;
  const int32_t dn_ctas = (r_cta > 0) ? (down_rows / r_cta) : ((down_rows / (-r_cta)) + 1);
  return dim3(static_cast<uint32_t>(dn_ctas + inj), 1u, 1u);
}

__host__ static inline dim3 m9_hc_up_q8p_soa_tc_grid(int32_t hidden) {
  const int32_t n_tiles = (hidden + 3) >> 2;
  return dim3((n_tiles > 0) ? static_cast<uint32_t>(n_tiles) : 0u, 1u, 1u);
}

__host__ static inline dim3 m9_hc_up_q8p_soa_tc_d16_grid(int32_t hidden) {
  const int32_t n_tiles = (strata_hc_up_d16_enabled() && hidden >= 16)
      ? ((hidden + 15) >> 4)
      : ((hidden + 3) >> 2);
  return dim3((n_tiles > 0) ? static_cast<uint32_t>(n_tiles) : 0u, 1u, 1u);
}

__host__ static inline size_t m9_hc_up_q8p_soa_sc_off(int32_t hidden) {
  return static_cast<size_t>(4) * static_cast<size_t>(hidden) * 256u;
}

template <int BM>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_q8p_sk8_tc(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_lo_sk, float* __restrict__ y_inj_sk,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    uint32_t* __restrict__ d_coop_cnt) {
  static_assert(BM == 4 || BM == 8, "k_m9_hc_down_q8p_sk8_tc supports BM in {4, 8}");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM || d_coop_cnt == nullptr) {
    return;
  }

  // s_x: 8,256 B (BM=4) or 16,512 B (BM=8); stride 1032 halves (2064 B = 4 mod 32 banks -> bank-free!).
  alignas(16) __shared__ __half s_x[BM][1032];
  // w: 8,832 B (s_aq stride 1040 B = 4 mod 32 banks -> bank-free LDS.U16!).
  alignas(16) __shared__ struct {
    alignas(16) uint8_t  s_aq[8][1040];
    alignas(16) uint16_t s_as[8][32];
  } sm_w;
  // Separate reduction SMEM eliminates 1 full-CTA __syncthreads() barrier before s_red write.
  alignas(16) __shared__ union {
    float s_red[8][BM][8];
    float s_inj_red[2][4][BM];
  } sm;
  alignas(4) __shared__ int32_t s_is_last;

  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr && y_inj_sk != nullptr);
  const bool is_inj  = (has_inj && static_cast<int>(blockIdx.x) == 0);
  const int  dn_bx   = has_inj ? (static_cast<int>(blockIdx.x) - 1) : static_cast<int>(blockIdx.x);
  const int  sk_id   = static_cast<int>(blockIdx.y);
  const int  tid     = threadIdx.x;
  const int  wid     = tid >> 5;
  const int  lane    = tid & 31;
  const int  k_blk_beg = sk_id << 5;    // 32 Q8_P blocks/SK slice (zero remainder tail!)
  const int  k_col_beg = sk_id << 10;   // 1024 elements/SK slice
  const int  r_base    = dn_bx << 3;    // R_CTA = 8 rows/CTA
  const int  rem       = min(BM, M);
  const int  expected  = (32 + (has_inj ? 1 : 0)) * 8 - 1;
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const bool dn_a32  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 31u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  // Issue full coalesced v8.b32 weight burst (32 B/lane = 1024 B/warp) + scales AHEAD of strata_pdl_wait()!
  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
  uint16_t sc_w = 0u;
  uint4 inj_pre = make_uint4(0u, 0u, 0u, 0u);
  if (!is_inj) {
    const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(r_base + wid) * 8704;
    const uint8_t* bp   = rp_w + ((k_blk_beg + lane) << 5);
    if (dn_a32) {
      ld_global_evict_first_256b(bp, qa, qb);
    } else {
      qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                      hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                      hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
    }
    const uint8_t* sp = rp_w + 8192 + ((k_blk_beg + lane) << 1);
    sc_w = dn_a2 ? ldg_cs_u16(sp)
                 : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp)) | (static_cast<uint32_t>(__ldg(sp + 1)) << 8));
  } else if (inj_a16) {
    const int half = wid >> 2;
    const int lr_s = wid & 3;
    const int j0   = (half << 5) + lane;
    if (lr_s < inj_rows) {
      if (inj_qtype == GGML_BF16) {
        inj_pre = ld_global_evict_first_u4(
            w_inj_ptr + static_cast<size_t>(lr_s) * inj_rb + static_cast<size_t>(k_col_beg << 1) + (j0 << 4), ef_pol);
      } else if (inj_qtype == GGML_F32) {
        inj_pre = ld_global_evict_first_u4(
            w_inj_ptr + static_cast<size_t>(lr_s) * inj_rb + static_cast<size_t>(k_col_beg << 2) + (j0 << 4), ef_pol);
      }
    }
  }

  strata_pdl_wait();

  // Load SK=8 K-slice of x_h [M, 1024] into bank-conflict-free SMEM while DRAM weights arrive.
  const int c8 = tid & 127;       // 0..127 uint4s (1024 halves)
  const int m_init = tid >> 7;    // 0..1
  #pragma unroll
  for (int m = m_init; m < BM; m += 2) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      if (x_a16) {
        v = __ldg(reinterpret_cast<const uint4*>(
            x_h + static_cast<size_t>(m) * 8192 + k_col_beg) + c8);
      } else {
        const __half* xp = x_h + static_cast<size_t>(m) * 8192 + k_col_beg + (c8 << 3);
        const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
        const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
        const __half2 h45 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
        const __half2 h67 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&s_x[m][c8 << 3]) = v;
  }

  if (!is_inj) {
    *reinterpret_cast<uint4*>(&sm_w.s_aq[wid][lane << 5])      = qa;
    *reinterpret_cast<uint4*>(&sm_w.s_aq[wid][(lane << 5) | 16]) = qb;
    sm_w.s_as[wid][lane] = sc_w;
  }
  __syncthreads();

  const int n_lo  = M * 256;
  const int n_inj = has_inj ? (M * inj_rows) : 0;

  if (!is_inj) {
    const int grp = lane >> 2;  // 0..7 = CTA row 0..7 (and B token 0..7)
    const int t4  = lane & 3;   // 0..3 -> tokens (2*t4, 2*t4+1)
    const int x_tok = (grp < BM) ? grp : 0;
    float acc0 = 0.0f, acc1 = 0.0f;

    // 4 blocks/warp = 128 elems/warp; unscaled int8->FP16 in mma, FP16 scale applied in FP32 outside mma!
    #pragma unroll
    for (int bi = 0; bi < 4; ++bi) {
      const int b = (wid << 2) + bi;
      const float d_sc = fp16_bits_to_fp32(sm_w.s_as[grp][b]);
      float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (b << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm_w.s_aq[grp][off]));
        const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm_w.s_aq[grp][off + 8]));
        const uint32_t b0 = (grp < BM) ? *reinterpret_cast<const uint32_t*>(&s_x[x_tok][off])     : 0u;
        const uint32_t b1 = (grp < BM) ? *reinterpret_cast<const uint32_t*>(&s_x[x_tok][off + 8]) : 0u;
        mma_m16n8k16_f16(bd0, bd1, bd2, bd3, a0, 0u, a2, 0u, b0, b1);
      }
      acc0 = fmaf(bd0, d_sc, acc0);
      acc1 = fmaf(bd1, d_sc, acc1);
    }

    const int tok0 = t4 << 1;
    const int tok1 = tok0 + 1;
    if (tok0 < rem) sm.s_red[wid][tok0][grp] = acc0;
    if (tok1 < rem) sm.s_red[wid][tok1][grp] = acc1;
    __syncthreads();

    const bool sk_a16 = ((reinterpret_cast<uintptr_t>(y_lo_sk) & 15u) == 0u);
    if (sk_a16) {
      if (tid < rem * 2) {
        const int tok = tid >> 1;
        const int r4  = (tid & 1) << 2;
        auto sum_r = [&](int rl) -> float {
          return (((sm.s_red[0][tok][rl] + sm.s_red[1][tok][rl]) +
                   (sm.s_red[2][tok][rl] + sm.s_red[3][tok][rl])) +
                  ((sm.s_red[4][tok][rl] + sm.s_red[5][tok][rl]) +
                   (sm.s_red[6][tok][rl] + sm.s_red[7][tok][rl]))) * inv_hc;
        };
        *reinterpret_cast<float4*>(
            y_lo_sk + static_cast<size_t>(sk_id) * n_lo + static_cast<size_t>(tok) * 256 + r_base + r4) =
            make_float4(sum_r(r4 + 0), sum_r(r4 + 1), sum_r(r4 + 2), sum_r(r4 + 3));
      }
    } else if (tid < rem * 8) {
      const int tok = tid >> 3;
      const int rl  = tid & 7;
      const float sum = (((sm.s_red[0][tok][rl] + sm.s_red[1][tok][rl]) +
                          (sm.s_red[2][tok][rl] + sm.s_red[3][tok][rl])) +
                         ((sm.s_red[4][tok][rl] + sm.s_red[5][tok][rl]) +
                          (sm.s_red[6][tok][rl] + sm.s_red[7][tok][rl]))) * inv_hc;
      y_lo_sk[static_cast<size_t>(sk_id) * n_lo + static_cast<size_t>(tok) * 256 + r_base + rl] = sum;
    }
  } else {
    const int half = wid >> 2;  // 0..1
    const int lr_s = wid & 3;   // 0..3
    for (int lr_base = 0; lr_base < inj_rows; lr_base += 4) {
      const int lr = lr_base + lr_s;
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
      if (lr < inj_rows) {
        const uint8_t* rp = w_inj_ptr + static_cast<size_t>(lr) * inj_rb;
        if (inj_qtype == GGML_BF16) {
          const uint8_t* rps = rp + static_cast<size_t>(k_col_beg << 1);
          for (int j = (half << 5) + lane; j < 128; j += 64) {
            uint4 v;
            if (lr_base == 0 && j == (half << 5) + lane && inj_a16) {
              v = inj_pre;
            } else if (inj_a16) {
              v = ld_global_evict_first_u4(rps + (j << 4), ef_pol);
            } else {
              const uint8_t* bp = rps + (j << 4);
              v = make_uint4(hc_ldg_u32_safe(bp + 0, false), hc_ldg_u32_safe(bp + 4, false),
                             hc_ldg_u32_safe(bp + 8, false), hc_ldg_u32_safe(bp + 12, false));
            }
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
            const int el0 = j << 3;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][el0]);
              const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
              const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
              const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
              const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
              acc[m] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                       fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[m]))))))));
            }
          }
        } else {
          const uint8_t* rps = rp + static_cast<size_t>(k_col_beg << 2);
          for (int j = (half << 5) + lane; j < 256; j += 64) {
            uint4 u;
            if (lr_base == 0 && j == (half << 5) + lane && inj_a16) {
              u = inj_pre;
            } else if (inj_a16) {
              u = ld_global_evict_first_u4(rps + (j << 4), ef_pol);
            } else {
              const uint8_t* bp = rps + (j << 4);
              u = make_uint4(hc_ldg_u32_safe(bp + 0, false), hc_ldg_u32_safe(bp + 4, false),
                             hc_ldg_u32_safe(bp + 8, false), hc_ldg_u32_safe(bp + 12, false));
            }
            const float4 wv = *reinterpret_cast<const float4*>(&u);
            const int el0 = j << 2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[m][el0]);
              const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
              const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
              acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]))));
            }
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) sm.s_inj_red[half][lr_s][m] = sum;
      }
      __syncthreads();
      if (half == 0 && lr < inj_rows && lane < rem) {
        y_inj_sk[static_cast<size_t>(sk_id) * n_inj + static_cast<size_t>(lane) * inj_rows + lr] =
            (sm.s_inj_red[0][lr_s][lane] + sm.s_inj_red[1][lr_s][lane]) * inv_hc;
      }
      if (lr_base + 4 < inj_rows) __syncthreads();
    }
  }

  // Self-resetting last-CTA barrier (d_coop_cnt slot + 105 passed by caller -> CUDA-Graph safe).
  __syncthreads();
  if (tid == 0) {
    const int is_last = (hc_atomic_add_acq_rel_u32(d_coop_cnt) == static_cast<uint32_t>(expected)) ? 1 : 0;
    s_is_last = is_last;
    if (is_last) atomicExch(d_coop_cnt, 0u);
  }
  __syncthreads();
  if (!s_is_last) return;

  // Deterministic SK=8 vectorized float4 reduction across all 8 warps (256 threads).
  float ex = 0.0f, tl = 0.0f;
  const bool red_lo_v4 = ((reinterpret_cast<uintptr_t>(y_lo_sk) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(y_lo_h) & 7u) == 0u);
  if (red_lo_v4) {
    const int n_lo4 = n_lo >> 2;
    for (int idx4 = tid; idx4 < n_lo4; idx4 += 256) {
      const int off = idx4 << 2;
      float4 skv[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) {
        skv[k] = hc_ld_cg_f4(y_lo_sk + static_cast<size_t>(k) * n_lo + off);
      }
      const float sx = ((skv[0].x + skv[1].x) + (skv[2].x + skv[3].x)) +
                       ((skv[4].x + skv[5].x) + (skv[6].x + skv[7].x));
      const float sy = ((skv[0].y + skv[1].y) + (skv[2].y + skv[3].y)) +
                       ((skv[4].y + skv[5].y) + (skv[6].y + skv[7].y));
      const float sz = ((skv[0].z + skv[1].z) + (skv[2].z + skv[3].z)) +
                       ((skv[4].z + skv[5].z) + (skv[6].z + skv[7].z));
      const float sw = ((skv[0].w + skv[1].w) + (skv[2].w + skv[3].w)) +
                       ((skv[4].w + skv[5].w) + (skv[6].w + skv[7].w));
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      hc_eval_silu_4_exact(is_neutr, tbl, sx, sy, sz, sw, a0, a1, a2, a3, &ex, &tl);
      a0 = fminf(fmaxf(a0, -65000.0f), 65000.0f);
      a1 = fminf(fmaxf(a1, -65000.0f), 65000.0f);
      a2 = fminf(fmaxf(a2, -65000.0f), 65000.0f);
      a3 = fminf(fmaxf(a3, -65000.0f), 65000.0f);
      const __half2 h01 = __floats2half2_rn(a0, a1);
      const __half2 h23 = __floats2half2_rn(a2, a3);
      *reinterpret_cast<uint2*>(y_lo_h + off) = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01),
          *reinterpret_cast<const uint32_t*>(&h23));
    }
  } else {
    for (int idx = tid; idx < n_lo; idx += 256) {
      float skv[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) skv[k] = hc_ld_cg_f32(y_lo_sk + static_cast<size_t>(k) * n_lo + idx);
      const float s = ((skv[0] + skv[1]) + (skv[2] + skv[3])) +
                      ((skv[4] + skv[5]) + (skv[6] + skv[7]));
      const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
      y_lo_h[idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
    }
  }
  if (has_inj) {
    const bool red_inj_v4 = ((n_inj & 3) == 0) &&
                            ((reinterpret_cast<uintptr_t>(y_inj_sk) & 15u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(y_inj) & 15u) == 0u);
    if (red_inj_v4) {
      const int n_inj4 = n_inj >> 2;
      for (int idx4 = tid; idx4 < n_inj4; idx4 += 256) {
        const int off = idx4 << 2;
        float4 skv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
          skv[k] = hc_ld_cg_f4(y_inj_sk + static_cast<size_t>(k) * n_inj + off);
        }
        *reinterpret_cast<float4*>(y_inj + off) = make_float4(
            ((skv[0].x + skv[1].x) + (skv[2].x + skv[3].x)) + ((skv[4].x + skv[5].x) + (skv[6].x + skv[7].x)),
            ((skv[0].y + skv[1].y) + (skv[2].y + skv[3].y)) + ((skv[4].y + skv[5].y) + (skv[6].y + skv[7].y)),
            ((skv[0].z + skv[1].z) + (skv[2].z + skv[3].z)) + ((skv[4].z + skv[5].z) + (skv[6].z + skv[7].z)),
            ((skv[0].w + skv[1].w) + (skv[2].w + skv[3].w)) + ((skv[4].w + skv[5].w) + (skv[6].w + skv[7].w)));
      }
    } else {
      for (int idx = tid; idx < n_inj; idx += 256) {
        float skv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) skv[k] = hc_ld_cg_f32(y_inj_sk + static_cast<size_t>(k) * n_inj + idx);
        y_inj[idx] = ((skv[0] + skv[1]) + (skv[2] + skv[3])) +
                     ((skv[4] + skv[5]) + (skv[6] + skv[7]));
      }
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// Single-pass, zero-coop, zero-scratch-roundtrip Q8_P HC_DOWN + optional HC_INJECT + SiLU.
// Dispatches by dn_ctas = gridDim.x - eff_inj (set by STRATA_HC_DOWN_1PASS_TC via grid helper):
//   - dn_ctas == 256 (default, R=1): fast coalesced 4-thread/block direct-register (uint2 w_down + uint4 x_h),
//     all 4 steps prefetched ahead of strata_pdl_wait(), zero s_x/s_aq roundtrip.
//   - dn_ctas == 257 (v8/sc0, 256 active + 1 sentinel): legacy 1t/blk v8.b32 R=1 w/ x_h prefetch ahead of wf.
//   - dn_ctas == 129 / 65 / 33 (REG R=2/4/8, 128/64/32 active + 1 sentinel): coalesced 4t/blk direct-register,
//     sharing each coalesced x_h uint4 load across R rows in registers (2x/4x/8x less x_h L2 traffic).
//   - dn_ctas == 128 / 64 / 32 (opt-in TC R_CTA=2/4/8): mma.sync.aligned.m16n8k16.f16 fallback.
template <int BM>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_down_q8p_1pass_tc(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_m9_hc_down_q8p_1pass_tc supports BM in {4, 8, 16}");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM) {
    return;
  }

  constexpr int NT         = (BM + 7) >> 3;
  constexpr int K_TILE     = (BM <= 8) ? 1024 : 512;
  constexpr int K_BLKS     = K_TILE >> 5;           // 32 (BM<=8) or 16 (BM=16)
  constexpr int B_PER_WARP = K_BLKS >> 3;           //  4 (BM<=8) or  2 (BM=16)
  constexpr int U4_PER_TOK = K_TILE >> 3;           // 128 (K_TILE=1024) or 64 (K_TILE=512)
  constexpr int TOK_STEP   = 256 / U4_PER_TOK;      //   2 (K_TILE=1024) or  4 (K_TILE=512)
  constexpr int N_TILES_2  = 8192 / K_TILE;         //   8 (BM<=8) or 16 (BM=16)
  constexpr int N_SUB_4    = 2048 / K_TILE;         //   2 (BM<=8) or  4 (BM=16)
  constexpr int N_SUB_8    = 1024 / K_TILE;         //   1 (BM<=8) or  2 (BM=16)

  // s_x: 8 KB (BM=4), 16 KB (BM=8), 16 KB (BM=16); uint4 XOR-swizzled (used only in opt-in TC=2/4/8).
  alignas(16) __shared__ __half s_x[BM][K_TILE];
  // Union weight staging and reduction scratch (strictly non-overlapping lifetimes via __syncthreads).
  alignas(16) __shared__ union {
    struct {
      alignas(16) uint8_t  s_aq[8][K_TILE + 16];    // BM<=8: 8,320 B; BM=16: 4,224 B (TC=2/4/8 only)
      alignas(16) uint16_t s_as[8][K_BLKS];         // BM<=8:   512 B; BM=16:   256 B
    } w;
    float s_red[8][BM][8];                          // BM=4: 1,024 B; BM=8: 2,048 B; BM=16: 4,096 B
  } sm;

  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const int  dn_ctas = static_cast<int>(gridDim.x) - eff_inj;
  const int  bx      = static_cast<int>(blockIdx.x);
  const bool is_inj  = (bx < eff_inj);
  const int  dn_bx   = bx - eff_inj;
  if (!is_inj && (dn_bx < 0 || dn_bx >= dn_ctas)) return;
  if (!is_inj &&
      dn_ctas != 256 && dn_ctas != 257 &&
      dn_ctas != 128 && dn_ctas != 129 &&
      dn_ctas != 64  && dn_ctas != 65  &&
      dn_ctas != 32  && dn_ctas != 33) return;
  if (!is_inj &&
      ((dn_ctas == 257 && dn_bx >= 256) ||
       (dn_ctas == 129 && dn_bx >= 128) ||
       (dn_ctas == 65  && dn_bx >= 64)  ||
       (dn_ctas == 33  && dn_bx >= 32))) return;
  if (is_inj && inj_qtype != GGML_BF16 && inj_qtype != GGML_F32) return;

  const bool is_reg  = (!is_inj) && (dn_ctas == 256 || dn_ctas == 129 || dn_ctas == 65 || dn_ctas == 33);
  const bool is_v8   = (!is_inj) && (dn_ctas == 257);

  const int  tid     = threadIdx.x;
  const int  wid     = tid >> 5;
  const int  lane    = tid & 31;
  const int  rem     = min(BM, M);

  const bool dn_a32  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 31u) == 0u);
  const bool dn_a8   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 7u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u);
  const bool x_a8    = ((reinterpret_cast<uintptr_t>(x_h) & 7u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  auto load_q8p_blk = [&](int row, int blk, uint4& out_a, uint4& out_b, uint16_t& out_sc) {
    const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(row) * 8704u;
    const uint8_t* bp   = rp_w + (blk << 5);
    if (dn_a32) {
      ld_global_evict_first_256b(bp, out_a, out_b);
    } else {
      out_a = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      out_b = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                         hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
    }
    const uint8_t* sp = rp_w + 8192u + (blk << 1);
    out_sc = dn_a2 ? ldg_cs_u16(sp)
                   : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp)) | (static_cast<uint32_t>(__ldg(sp + 1)) << 8));
  };

  // Coalesced 4-thread/block Q8_P load (8 B w_down stride 8 B -> 100% coalesced LDG.E.64.L2::256B,
  // matching 16 B x_h stride 16 B -> 100% coalesced LDG.E.128 with zero sector waste!).
  auto load_q8p_u2 = [&](int row, int step, uint2& out_w, uint16_t& out_sc) {
    const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(row) * 8704u;
    const int col_s = (step << 11) + (tid << 3);
    const int blk_s = (step << 6) + (tid >> 2);
    const uint8_t* bp = rp_w + col_s;
    if (dn_a8) {
      out_w = ld_global_evict_first_u2(bp, strata_l2_evict_first_policy());
    } else {
      out_w = make_uint2(hc_ldg_u32_safe(bp + 0, false), hc_ldg_u32_safe(bp + 4, false));
    }
    const uint8_t* sp = rp_w + 8192u + (blk_s << 1);
    out_sc = dn_a2 ? ldg_cs_u16(sp)
                   : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp)) | (static_cast<uint32_t>(__ldg(sp + 1)) << 8));
  };

  // Issue coalesced weight burst(s) + scales AHEAD of strata_pdl_wait().
  // REG modes issue 8.7 KB/CTA (R=1) or 17.4 KB/CTA (R=2/4/8) upfront; inj BF16 issues all 16 KB upfront.
  uint2    w_pre[8];
  uint16_t sc_pre[8];
  uint4 qa0 = make_uint4(0u, 0u, 0u, 0u), qb0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 qa1 = make_uint4(0u, 0u, 0u, 0u), qb1 = make_uint4(0u, 0u, 0u, 0u);
  uint16_t sc0 = 0u, sc1 = 0u;
  uint4 inj_p0 = make_uint4(0u, 0u, 0u, 0u), inj_p1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 inj_p2 = make_uint4(0u, 0u, 0u, 0u), inj_p3 = make_uint4(0u, 0u, 0u, 0u);
  if (is_reg) {
    if (dn_ctas == 256) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) load_q8p_u2(dn_bx, s, w_pre[s], sc_pre[s]);
    } else if (dn_ctas == 129) {
      const int r_base = dn_bx << 1;
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        load_q8p_u2(r_base + 0, s, w_pre[s],     sc_pre[s]);
        load_q8p_u2(r_base + 1, s, w_pre[4 + s], sc_pre[4 + s]);
      }
    } else if (dn_ctas == 65) {
      const int r_base = dn_bx << 2;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        load_q8p_u2(r_base + r, 0, w_pre[r],     sc_pre[r]);
        load_q8p_u2(r_base + r, 1, w_pre[4 + r], sc_pre[4 + r]);
      }
    } else {
      const int r_base = dn_bx << 3;
      #pragma unroll
      for (int r = 0; r < 8; ++r) {
        load_q8p_u2(r_base + r, 0, w_pre[r], sc_pre[r]);
      }
    }
  } else if (!is_inj) {
    if (dn_ctas == 128) {
      const int r_base = dn_bx << 1;
      load_q8p_blk(r_base + 0, tid, qa0, qb0, sc0);
      load_q8p_blk(r_base + 1, tid, qa1, qb1, sc1);
    } else if (dn_ctas == 64) {
      const int r_base = dn_bx << 2;
      const int lr = wid >> 1;
      const int kh = wid & 1;
      load_q8p_blk(r_base + lr, (kh << 5) + lane, qa0, qb0, sc0);
    } else if (dn_ctas == 32) {
      const int r_base = dn_bx << 3;
      load_q8p_blk(r_base + wid, lane, qa0, qb0, sc0);
    } else {
      load_q8p_blk(dn_bx, tid, qa0, qb0, sc0);
    }
  } else if (inj_a16) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    const uint64_t inj_pol = strata_l2_evict_first_policy();
    if (inj_qtype == GGML_BF16) {
      inj_p0 = ld_global_evict_first_u4(rp + ((tid + 0) << 4), inj_pol);
      inj_p1 = ld_global_evict_first_u4(rp + ((tid + 256) << 4), inj_pol);
      inj_p2 = ld_global_evict_first_u4(rp + ((tid + 512) << 4), inj_pol);
      inj_p3 = ld_global_evict_first_u4(rp + ((tid + 768) << 4), inj_pol);
    } else {
      inj_p0 = ld_global_evict_first_u4(rp + ((tid + 0) << 4), inj_pol);
      inj_p1 = ld_global_evict_first_u4(rp + ((tid + 256) << 4), inj_pol);
    }
  }

  strata_pdl_wait();

  auto ld_x_u4 = [&](const __half* xp) -> uint4 {
    if (x_a16) return __ldg(reinterpret_cast<const uint4*>(xp));
    const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
    const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
    const __half2 h45 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
    const __half2 h67 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23),
                      *reinterpret_cast<const uint32_t*>(&h45),
                      *reinterpret_cast<const uint32_t*>(&h67));
  };

  auto dot_u4 = [](uint4 x, float4 w0, float4 w1, float s) -> float {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&x.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&x.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&x.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&x.w));
    return fmaf(w0.x, p0.x, fmaf(w0.y, p0.y, fmaf(w0.z, p1.x, fmaf(w0.w, p1.y,
           fmaf(w1.x, p2.x, fmaf(w1.y, p2.y, fmaf(w1.z, p3.x, fmaf(w1.w, p3.y, s))))))));
  };

  auto dot_u4_f2 = [](float2 p0, float2 p1, float2 p2, float2 p3, float4 w0, float4 w1) -> float {
    return fmaf(w0.x, p0.x, fmaf(w0.y, p0.y, fmaf(w0.z, p1.x, fmaf(w0.w, p1.y,
           fmaf(w1.x, p2.x, fmaf(w1.y, p2.y, fmaf(w1.z, p3.x, w1.w * p3.y)))))));
  };

  auto emit_reg_rows = [&](int r_base, int r_cta) {
    __syncthreads();
    strata_pdl_launch_dependents();
    if (wid < r_cta) {
      float ex = 0.0f, tl = 0.0f;
      const int g_cnt = (rem + 3) >> 2;
      const size_t r = static_cast<size_t>(r_base + wid);
      if (lane < g_cnt) {
        const int m0 = lane << 2;
        auto sum8 = [&](int m) -> float {
          if (m >= rem) return 0.0f;
          return (((sm.s_red[0][m][wid] + sm.s_red[1][m][wid]) +
                   (sm.s_red[2][m][wid] + sm.s_red[3][m][wid])) +
                  ((sm.s_red[4][m][wid] + sm.s_red[5][m][wid]) +
                   (sm.s_red[6][m][wid] + sm.s_red[7][m][wid]))) * inv_hc;
        };
        const float s0 = sum8(m0 + 0);
        const float s1 = sum8(m0 + 1);
        const float s2 = sum8(m0 + 2);
        const float s3 = sum8(m0 + 3);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        hc_eval_silu_4_exact(is_neutr, tbl, s0, s1, s2, s3, a0, a1, a2, a3, &ex, &tl);
        if (m0 + 0 < rem) y_lo_h[static_cast<size_t>(m0 + 0) * 256u + r] = __float2half_rn(fminf(fmaxf(a0, -65000.0f), 65000.0f));
        if (m0 + 1 < rem) y_lo_h[static_cast<size_t>(m0 + 1) * 256u + r] = __float2half_rn(fminf(fmaxf(a1, -65000.0f), 65000.0f));
        if (m0 + 2 < rem) y_lo_h[static_cast<size_t>(m0 + 2) * 256u + r] = __float2half_rn(fminf(fmaxf(a2, -65000.0f), 65000.0f));
        if (m0 + 3 < rem) y_lo_h[static_cast<size_t>(m0 + 3) * 256u + r] = __float2half_rn(fminf(fmaxf(a3, -65000.0f), 65000.0f));
      }
      if (is_neutr) {
        float tex = ex, ttl = tl;
        tex += __shfl_down_sync(0xFFFFFFFFu, tex, 2);
        ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 2);
        tex += __shfl_down_sync(0xFFFFFFFFu, tex, 1);
        ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 1);
        if (lane == 0) {
          if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_HC_SILU, tex);
          if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_HC_SILU, ttl);
        }
      }
    }
  };

  if (is_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (inj_qtype == GGML_BF16) {
      #pragma unroll 1
      for (int s = 0; s < 4; ++s) {
        const int j = tid + (s << 8);  // 0..1023 uint4s = 8192 bf16
        uint4 v;
        if (inj_a16) {
          v = (s == 0) ? inj_p0 : ((s == 1) ? inj_p1 : ((s == 2) ? inj_p2 : inj_p3));
        } else {
          const uint8_t* bp = rp + (j << 4);
          v = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const int el0 = j << 3;
        uint4 xv0 = make_uint4(0u, 0u, 0u, 0u), xv1 = make_uint4(0u, 0u, 0u, 0u);
        if (0 < rem) xv0 = ld_x_u4(x_h + el0);
        if (1 < rem) xv1 = ld_x_u4(x_h + 8192u + el0);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const uint4 xv = (m == 0) ? xv0 : ((m == 1) ? xv1 : ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + el0));
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
          const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
          acc[m] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                   fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[m]))))))));
        }
      }
    } else {
      uint4 cur0 = inj_p0, cur1 = inj_p1;
      #pragma unroll 1
      for (int s = 0; s < 8; ++s) {
        const int j = tid + (s << 8);  // 0..2047 uint4s = 8192 f32
        uint4 u;
        if (inj_a16) {
          u = cur0;
          cur0 = cur1;
          if (s + 2 < 8) {
            cur1 = ld_global_evict_first_u4(rp + ((tid + ((s + 2) << 8)) << 4), strata_l2_evict_first_policy());
          }
        } else {
          const uint8_t* bp = rp + (j << 4);
          u = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const float4 wv = *reinterpret_cast<const float4*>(&u);
        const int el0 = j << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const __half* xp = x_h + static_cast<size_t>(m) * 8192u + el0;
          uint2 xv;
          if (x_a8) {
            xv = __ldg(reinterpret_cast<const uint2*>(xp));
          } else {
            const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
            const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
            xv = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
          }
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]))));
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m >= rem) break;
      const float sum = warp_reduce_sum(acc[m]);
      if (lane == 0) sm.s_red[wid][m][0] = sum;
    }
    __syncthreads();
    strata_pdl_launch_dependents();

    if (wid == 0 && lane < rem) {
      const float sum = (((sm.s_red[0][lane][0] + sm.s_red[1][lane][0]) +
                          (sm.s_red[2][lane][0] + sm.s_red[3][lane][0])) +
                         ((sm.s_red[4][lane][0] + sm.s_red[5][lane][0]) +
                          (sm.s_red[6][lane][0] + sm.s_red[7][lane][0]))) * inv_hc;
      y_inj[static_cast<size_t>(lane) * inj_rows + bx] = sum;
    }
    return;
  }

  if (is_reg) {
    // Fast coalesced 4-thread/block direct-register path (0 s_x/s_aq SMEM staging, 0 sector waste):
    // each thread owns 8 contiguous elems (uint2 w_down + uint4 x_h) per step s=0..3, reusing
    // every coalesced x_h uint4 load across all R rows in registers.
    auto pick_w4 = [&](int idx) -> uint2 {
      return (idx == 0) ? w_pre[0] : ((idx == 1) ? w_pre[1] : ((idx == 2) ? w_pre[2] : w_pre[3]));
    };
    auto pick_sc4 = [&](int idx) -> uint16_t {
      return (idx == 0) ? sc_pre[0] : ((idx == 1) ? sc_pre[1] : ((idx == 2) ? sc_pre[2] : sc_pre[3]));
    };
    auto pick_w4_hi = [&](int idx) -> uint2 {
      return (idx == 0) ? w_pre[4] : ((idx == 1) ? w_pre[5] : ((idx == 2) ? w_pre[6] : w_pre[7]));
    };
    auto pick_sc4_hi = [&](int idx) -> uint16_t {
      return (idx == 0) ? sc_pre[4] : ((idx == 1) ? sc_pre[5] : ((idx == 2) ? sc_pre[6] : sc_pre[7]));
    };
    auto pick_w8 = [&](int idx) -> uint2 {
      return (idx < 4) ? pick_w4(idx) : pick_w4_hi(idx - 4);
    };
    auto pick_sc8 = [&](int idx) -> uint16_t {
      return (idx < 4) ? pick_sc4(idx) : pick_sc4_hi(idx - 4);
    };

    auto run_r1 = [&]() {
      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
      #pragma unroll 1
      for (int s = 0; s < 4; ++s) {
        const int col_s = (s << 11) + (tid << 3);
        // Issue x_h L2 loads ahead of unpacking w_pre[s] to overlap x_h latency with DRAM w_down.
        uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 x2 = make_uint4(0u, 0u, 0u, 0u), x3 = make_uint4(0u, 0u, 0u, 0u);
        if (0 < rem) x0 = ld_x_u4(x_h + col_s);
        if (1 < rem) x1 = ld_x_u4(x_h + 8192u + col_s);
        if (2 < rem) x2 = ld_x_u4(x_h + 16384u + col_s);
        if (3 < rem) x3 = ld_x_u4(x_h + 24576u + col_s);
        const uint2 ws = pick_w4(s);
        const float4 wf0 = hc_i8x4_to_f4(ws.x);
        const float4 wf1 = hc_i8x4_to_f4(ws.y);
        const float d_sc = fp16_bits_to_fp32(pick_sc4(s));
        if (0 < rem) acc[0] = fmaf(dot_u4(x0, wf0, wf1, 0.0f), d_sc, acc[0]);
        if (1 < rem) acc[1] = fmaf(dot_u4(x1, wf0, wf1, 0.0f), d_sc, acc[1]);
        if (2 < rem) acc[2] = fmaf(dot_u4(x2, wf0, wf1, 0.0f), d_sc, acc[2]);
        if (3 < rem) acc[3] = fmaf(dot_u4(x3, wf0, wf1, 0.0f), d_sc, acc[3]);
        #pragma unroll
        for (int m = 4; m < BM; ++m) {
          if (m >= rem) break;
          const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col_s);
          acc[m] = fmaf(dot_u4(xv, wf0, wf1, 0.0f), d_sc, acc[m]);
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m >= rem) break;
        const float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) sm.s_red[wid][m][0] = sum;
      }
      emit_reg_rows(dn_bx, 1);
    };

    auto run_r2 = [&]() {
      const int r_base = dn_bx << 1;
      float acc0[BM], acc1[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
      #pragma unroll 1
      for (int s = 0; s < 4; ++s) {
        const int col_s = (s << 11) + (tid << 3);
        const uint2 w0 = pick_w4(s);
        const uint2 w1 = pick_w4_hi(s);
        const float sc0_f = fp16_bits_to_fp32(pick_sc4(s));
        const float sc1_f = fp16_bits_to_fp32(pick_sc4_hi(s));
        if constexpr (BM <= 8) {
          uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
          if (0 < rem) x0 = ld_x_u4(x_h + col_s);
          if (1 < rem) x1 = ld_x_u4(x_h + 8192u + col_s);
          const float4 wf0 = hc_i8x4_to_f4(w0.x);
          const float4 wf1 = hc_i8x4_to_f4(w0.y);
          const float4 wg0 = hc_i8x4_to_f4(w1.x);
          const float4 wg1 = hc_i8x4_to_f4(w1.y);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m >= rem) break;
            const uint4 xv = (m == 0) ? x0 : ((m == 1) ? x1 : ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col_s));
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
            const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
            const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
            acc0[m] = fmaf(dot_u4_f2(p0, p1, p2, p3, wf0, wf1), sc0_f, acc0[m]);
            acc1[m] = fmaf(dot_u4_f2(p0, p1, p2, p3, wg0, wg1), sc1_f, acc1[m]);
          }
        } else {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m >= rem) break;
            const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col_s);
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
            const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
            const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
            acc0[m] = fmaf(dot_u4_f2(p0, p1, p2, p3, hc_i8x4_to_f4(w0.x), hc_i8x4_to_f4(w0.y)), sc0_f, acc0[m]);
            acc1[m] = fmaf(dot_u4_f2(p0, p1, p2, p3, hc_i8x4_to_f4(w1.x), hc_i8x4_to_f4(w1.y)), sc1_f, acc1[m]);
          }
        }
      }
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m >= rem) break;
        const float sum0 = warp_reduce_sum(acc0[m]);
        const float sum1 = warp_reduce_sum(acc1[m]);
        if (lane == 0) {
          sm.s_red[wid][m][0] = sum0;
          sm.s_red[wid][m][1] = sum1;
        }
      }
      emit_reg_rows(r_base, 2);
    };

    auto run_r4 = [&]() {
      const int r_base = dn_bx << 2;
      if constexpr (BM <= 8) {
        // Explicit per-row scalar arrays + non-unrolled r/m loops keep 1 row of wf0/wf1 + 1 token xv live (<=105 regs).
        float acc0[BM], acc1[BM], acc2[BM], acc3[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
        }
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int col_s = (s << 11) + (tid << 3);
          #pragma unroll 1
          for (int r = 0; r < 4; ++r) {
            const uint2 wr = pick_w4(r);
            const float sc_r = fp16_bits_to_fp32(pick_sc4(r));
            const float4 wf0 = hc_i8x4_to_f4(wr.x);
            const float4 wf1 = hc_i8x4_to_f4(wr.y);
            float ra0 = (r == 0) ? acc0[0] : ((r == 1) ? acc1[0] : ((r == 2) ? acc2[0] : acc3[0]));
            float ra1 = (r == 0) ? acc0[1] : ((r == 1) ? acc1[1] : ((r == 2) ? acc2[1] : acc3[1]));
            float ra2 = (r == 0) ? acc0[2] : ((r == 1) ? acc1[2] : ((r == 2) ? acc2[2] : acc3[2]));
            float ra3 = (r == 0) ? acc0[3] : ((r == 1) ? acc1[3] : ((r == 2) ? acc2[3] : acc3[3]));
            float ra4 = 0.0f, ra5 = 0.0f, ra6 = 0.0f, ra7 = 0.0f;
            (void)ra4; (void)ra5; (void)ra6; (void)ra7;
            if constexpr (BM > 4) {
              ra4 = (r == 0) ? acc0[4] : ((r == 1) ? acc1[4] : ((r == 2) ? acc2[4] : acc3[4]));
              ra5 = (r == 0) ? acc0[5] : ((r == 1) ? acc1[5] : ((r == 2) ? acc2[5] : acc3[5]));
              ra6 = (r == 0) ? acc0[6] : ((r == 1) ? acc1[6] : ((r == 2) ? acc2[6] : acc3[6]));
              ra7 = (r == 0) ? acc0[7] : ((r == 1) ? acc1[7] : ((r == 2) ? acc2[7] : acc3[7]));
            }
            #pragma unroll 1
            for (int m = 0; m < rem; ++m) {
              const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col_s);
              const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
              const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
              const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
              const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
              const float prod = dot_u4_f2(p0, p1, p2, p3, wf0, wf1);
              if (m == 0)      ra0 = fmaf(prod, sc_r, ra0);
              else if (m == 1) ra1 = fmaf(prod, sc_r, ra1);
              else if (m == 2) ra2 = fmaf(prod, sc_r, ra2);
              else if (m == 3) ra3 = fmaf(prod, sc_r, ra3);
              else if constexpr (BM > 4) {
                if (m == 4)      ra4 = fmaf(prod, sc_r, ra4);
                else if (m == 5) ra5 = fmaf(prod, sc_r, ra5);
                else if (m == 6) ra6 = fmaf(prod, sc_r, ra6);
                else             ra7 = fmaf(prod, sc_r, ra7);
              }
            }
            if (r == 0) {
              acc0[0] = ra0; acc0[1] = ra1; acc0[2] = ra2; acc0[3] = ra3;
              if constexpr (BM > 4) { acc0[4] = ra4; acc0[5] = ra5; acc0[6] = ra6; acc0[7] = ra7; }
            } else if (r == 1) {
              acc1[0] = ra0; acc1[1] = ra1; acc1[2] = ra2; acc1[3] = ra3;
              if constexpr (BM > 4) { acc1[4] = ra4; acc1[5] = ra5; acc1[6] = ra6; acc1[7] = ra7; }
            } else if (r == 2) {
              acc2[0] = ra0; acc2[1] = ra1; acc2[2] = ra2; acc2[3] = ra3;
              if constexpr (BM > 4) { acc2[4] = ra4; acc2[5] = ra5; acc2[6] = ra6; acc2[7] = ra7; }
            } else {
              acc3[0] = ra0; acc3[1] = ra1; acc3[2] = ra2; acc3[3] = ra3;
              if constexpr (BM > 4) { acc3[4] = ra4; acc3[5] = ra5; acc3[6] = ra6; acc3[7] = ra7; }
            }
          }
          if (s + 1 < 4) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              w_pre[r]  = w_pre[4 + r];
              sc_pre[r] = sc_pre[4 + r];
              if (s + 2 < 4) load_q8p_u2(r_base + r, s + 2, w_pre[4 + r], sc_pre[4 + r]);
            }
          }
        }
        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m >= rem) break;
            const float v = (r == 0) ? acc0[m] : ((r == 1) ? acc1[m] : ((r == 2) ? acc2[m] : acc3[m]));
            const float sum = warp_reduce_sum(v);
            if (lane == 0) sm.s_red[wid][m][r] = sum;
          }
        }
      } else {
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int col_s = (s << 11) + (tid << 3);
          #pragma unroll 1
          for (int mb = 0; mb < rem; mb += 2) {
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
            if (mb + 0 < rem) x0 = ld_x_u4(x_h + static_cast<size_t>(mb + 0) * 8192u + col_s);
            if (mb + 1 < rem) x1 = ld_x_u4(x_h + static_cast<size_t>(mb + 1) * 8192u + col_s);
            const float2 p00 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            const float2 p02 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            const float2 p03 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            const float2 p10 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            const float2 p11 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            const float2 p12 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            const float2 p13 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
            #pragma unroll 1
            for (int r = 0; r < 4; ++r) {
              const uint2 wr = pick_w4(r);
              const float sc_r = fp16_bits_to_fp32(pick_sc4(r));
              const float4 wf0 = hc_i8x4_to_f4(wr.x);
              const float4 wf1 = hc_i8x4_to_f4(wr.y);
              if (mb + 0 < rem) {
                const float sum0 = warp_reduce_sum(dot_u4_f2(p00, p01, p02, p03, wf0, wf1) * sc_r);
                if (lane == 0) sm.s_red[wid][mb + 0][r] = (s == 0) ? sum0 : (sm.s_red[wid][mb + 0][r] + sum0);
              }
              if (mb + 1 < rem) {
                const float sum1 = warp_reduce_sum(dot_u4_f2(p10, p11, p12, p13, wf0, wf1) * sc_r);
                if (lane == 0) sm.s_red[wid][mb + 1][r] = (s == 0) ? sum1 : (sm.s_red[wid][mb + 1][r] + sum1);
              }
            }
          }
          if (s + 1 < 4) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
              w_pre[r]  = w_pre[4 + r];
              sc_pre[r] = sc_pre[4 + r];
              if (s + 2 < 4) load_q8p_u2(r_base + r, s + 2, w_pre[4 + r], sc_pre[4 + r]);
            }
          }
        }
      }
      emit_reg_rows(r_base, 4);
    };

    auto run_r8 = [&]() {
      const int r_base = dn_bx << 3;
      if constexpr (BM <= 4) {
        // Explicit per-row scalar arrays + non-unrolled r/m loops prevent 8x wf0/wf1 LICM explosion (<=102 regs).
        float acc0[BM], acc1[BM], acc2[BM], acc3[BM];
        float acc4[BM], acc5[BM], acc6[BM], acc7[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; acc3[m] = 0.0f;
          acc4[m] = 0.0f; acc5[m] = 0.0f; acc6[m] = 0.0f; acc7[m] = 0.0f;
        }
        auto get_acc8 = [&](int r, int m) -> float {
          return (r < 4)
              ? ((r == 0) ? acc0[m] : ((r == 1) ? acc1[m] : ((r == 2) ? acc2[m] : acc3[m])))
              : ((r == 4) ? acc4[m] : ((r == 5) ? acc5[m] : ((r == 6) ? acc6[m] : acc7[m])));
        };
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int col_s = (s << 11) + (tid << 3);
          #pragma unroll 1
          for (int r = 0; r < 8; ++r) {
            const uint2 wr = pick_w8(r);
            const float sc_r = fp16_bits_to_fp32(pick_sc8(r));
            const float4 wf0 = hc_i8x4_to_f4(wr.x);
            const float4 wf1 = hc_i8x4_to_f4(wr.y);
            float ra0 = get_acc8(r, 0), ra1 = get_acc8(r, 1), ra2 = get_acc8(r, 2), ra3 = get_acc8(r, 3);
            #pragma unroll 1
            for (int m = 0; m < rem; ++m) {
              const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col_s);
              const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
              const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
              const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
              const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
              const float prod = dot_u4_f2(p0, p1, p2, p3, wf0, wf1);
              if (m == 0)      ra0 = fmaf(prod, sc_r, ra0);
              else if (m == 1) ra1 = fmaf(prod, sc_r, ra1);
              else if (m == 2) ra2 = fmaf(prod, sc_r, ra2);
              else             ra3 = fmaf(prod, sc_r, ra3);
            }
            if (r == 0)      { acc0[0] = ra0; acc0[1] = ra1; acc0[2] = ra2; acc0[3] = ra3; }
            else if (r == 1) { acc1[0] = ra0; acc1[1] = ra1; acc1[2] = ra2; acc1[3] = ra3; }
            else if (r == 2) { acc2[0] = ra0; acc2[1] = ra1; acc2[2] = ra2; acc2[3] = ra3; }
            else if (r == 3) { acc3[0] = ra0; acc3[1] = ra1; acc3[2] = ra2; acc3[3] = ra3; }
            else if (r == 4) { acc4[0] = ra0; acc4[1] = ra1; acc4[2] = ra2; acc4[3] = ra3; }
            else if (r == 5) { acc5[0] = ra0; acc5[1] = ra1; acc5[2] = ra2; acc5[3] = ra3; }
            else if (r == 6) { acc6[0] = ra0; acc6[1] = ra1; acc6[2] = ra2; acc6[3] = ra3; }
            else             { acc7[0] = ra0; acc7[1] = ra1; acc7[2] = ra2; acc7[3] = ra3; }
          }
          if (s + 1 < 4) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
              load_q8p_u2(r_base + r, s + 1, w_pre[r], sc_pre[r]);
            }
          }
        }
        #pragma unroll 1
        for (int r = 0; r < 8; ++r) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m >= rem) break;
            const float sum = warp_reduce_sum(get_acc8(r, m));
            if (lane == 0) sm.s_red[wid][m][r] = sum;
          }
        }
      } else {
        #pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int col_s = (s << 11) + (tid << 3);
          #pragma unroll 1
          for (int mb = 0; mb < rem; mb += 2) {
            uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
            if (mb + 0 < rem) x0 = ld_x_u4(x_h + static_cast<size_t>(mb + 0) * 8192u + col_s);
            if (mb + 1 < rem) x1 = ld_x_u4(x_h + static_cast<size_t>(mb + 1) * 8192u + col_s);
            const float2 p00 = __half22float2(*reinterpret_cast<const __half2*>(&x0.x));
            const float2 p01 = __half22float2(*reinterpret_cast<const __half2*>(&x0.y));
            const float2 p02 = __half22float2(*reinterpret_cast<const __half2*>(&x0.z));
            const float2 p03 = __half22float2(*reinterpret_cast<const __half2*>(&x0.w));
            const float2 p10 = __half22float2(*reinterpret_cast<const __half2*>(&x1.x));
            const float2 p11 = __half22float2(*reinterpret_cast<const __half2*>(&x1.y));
            const float2 p12 = __half22float2(*reinterpret_cast<const __half2*>(&x1.z));
            const float2 p13 = __half22float2(*reinterpret_cast<const __half2*>(&x1.w));
            #pragma unroll 1
            for (int r = 0; r < 8; ++r) {
              const uint2 wr = pick_w8(r);
              const float sc_r = fp16_bits_to_fp32(pick_sc8(r));
              const float4 wf0 = hc_i8x4_to_f4(wr.x);
              const float4 wf1 = hc_i8x4_to_f4(wr.y);
              if (mb + 0 < rem) {
                const float sum0 = warp_reduce_sum(dot_u4_f2(p00, p01, p02, p03, wf0, wf1) * sc_r);
                if (lane == 0) sm.s_red[wid][mb + 0][r] = (s == 0) ? sum0 : (sm.s_red[wid][mb + 0][r] + sum0);
              }
              if (mb + 1 < rem) {
                const float sum1 = warp_reduce_sum(dot_u4_f2(p10, p11, p12, p13, wf0, wf1) * sc_r);
                if (lane == 0) sm.s_red[wid][mb + 1][r] = (s == 0) ? sum1 : (sm.s_red[wid][mb + 1][r] + sum1);
              }
            }
          }
          if (s + 1 < 4) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
              load_q8p_u2(r_base + r, s + 1, w_pre[r], sc_pre[r]);
            }
          }
        }
      }
      emit_reg_rows(r_base, 8);
    };

    if (dn_ctas == 256)      run_r1();
    else if (dn_ctas == 129) run_r2();
    else if (dn_ctas == 65)  run_r4();
    else                     run_r8();
    return;
  }

  if (!is_v8) {
    // Real Tensor Core path: mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
    // with lossless int8->FP16 conversion and FP16 block scale applied in FP32 outside mma (0.000000 KL).
    const int grp    = lane >> 2;
    const int t4     = lane & 3;
    const int c8     = tid & (U4_PER_TOK - 1);
    const int m_init = tid / U4_PER_TOK;

    auto load_sx_tile = [&](int k_col_beg) {
      #pragma unroll
      for (int m = m_init; m < BM; m += TOK_STEP) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < rem) {
          v = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3));
        }
        const int sw_c8 = c8 ^ (m & 7);
        *reinterpret_cast<uint4*>(&s_x[m][sw_c8 << 3]) = v;
      }
    };

    auto compute_tile = [&](float (&acc0)[NT], float (&acc1)[NT], int r_cta) {
      const bool row_v = (grp < r_cta);
      #pragma unroll
      for (int bi = 0; bi < B_PER_WARP; ++bi) {
        const int b = (wid * B_PER_WARP) + bi;
        const float d_sc = row_v ? fp16_bits_to_fp32(sm.w.s_as[grp][b]) : 0.0f;
        float bd0[NT], bd1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int a_off = (b << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.w.s_aq[grp][a_off]))     : 0u;
          const uint32_t a2 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.w.s_aq[grp][a_off + 8])) : 0u;
          const int u4_0 = (b << 2) + (h << 1);
          const int sw0  = u4_0 ^ grp;
          const int sw1  = sw0 ^ 1;
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int bt = (t << 3) + grp;
            const bool bt_v = (bt < BM);
            const int bt_s = bt_v ? bt : 0;
            const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][(sw0 << 3) + (t4 << 1)]) : 0u;
            const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][(sw1 << 3) + (t4 << 1)]) : 0u;
            float d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(bd0[t], bd1[t], d2, d3, a0, 0u, a2, 0u, b0, b1);
          }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          acc0[t] = fmaf(bd0[t], d_sc, acc0[t]);
          acc1[t] = fmaf(bd1[t], d_sc, acc1[t]);
        }
      }
    };

    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    int r_base = 0;
    int r_cta  = 2;
    if (dn_ctas == 128) {
      r_base = dn_bx << 1;
      r_cta  = 2;
      #pragma unroll 1
      for (int kt = 0; kt < N_TILES_2; ++kt) {
        const int lb = tid - kt * K_BLKS;
        if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
          *reinterpret_cast<uint4*>(&sm.w.s_aq[0][lb << 5])        = qa0;
          *reinterpret_cast<uint4*>(&sm.w.s_aq[0][(lb << 5) | 16]) = qb0;
          *reinterpret_cast<uint4*>(&sm.w.s_aq[1][lb << 5])        = qa1;
          *reinterpret_cast<uint4*>(&sm.w.s_aq[1][(lb << 5) | 16]) = qb1;
          sm.w.s_as[0][lb] = sc0;
          sm.w.s_as[1][lb] = sc1;
        }
        load_sx_tile(kt * K_TILE);
        __syncthreads();
        compute_tile(acc0, acc1, 2);
        if (kt + 1 < N_TILES_2) __syncthreads();
      }
    } else if (dn_ctas == 64) {
      r_base = dn_bx << 2;
      r_cta  = 4;
      const int lr = wid >> 1;
      const int kh = wid & 1;
      #pragma unroll 1
      for (int wb = 0; wb < 4; ++wb) {
        const bool has_nx = (wb + 1 < 4);
        if (has_nx) load_q8p_blk(r_base + lr, ((wb + 1) << 6) + (kh << 5) + lane, qa1, qb1, sc1);
        #pragma unroll 1
        for (int sub = 0; sub < N_SUB_4; ++sub) {
          const int lb = ((kh << 5) + lane) - sub * K_BLKS;
          if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
            *reinterpret_cast<uint4*>(&sm.w.s_aq[lr][lb << 5])        = qa0;
            *reinterpret_cast<uint4*>(&sm.w.s_aq[lr][(lb << 5) | 16]) = qb0;
            sm.w.s_as[lr][lb] = sc0;
          }
          load_sx_tile((wb << 11) + sub * K_TILE);
          __syncthreads();
          compute_tile(acc0, acc1, 4);
          if (has_nx || sub + 1 < N_SUB_4) __syncthreads();
        }
        if (has_nx) { qa0 = qa1; qb0 = qb1; sc0 = sc1; }
      }
    } else {
      r_base = dn_bx << 3;
      r_cta  = 8;
      #pragma unroll 1
      for (int wb = 0; wb < 8; ++wb) {
        const bool has_nx = (wb + 1 < 8);
        if (has_nx) load_q8p_blk(r_base + wid, ((wb + 1) << 5) + lane, qa1, qb1, sc1);
        #pragma unroll 1
        for (int sub = 0; sub < N_SUB_8; ++sub) {
          const int lb = lane - sub * K_BLKS;
          if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
            *reinterpret_cast<uint4*>(&sm.w.s_aq[wid][lb << 5])        = qa0;
            *reinterpret_cast<uint4*>(&sm.w.s_aq[wid][(lb << 5) | 16]) = qb0;
            sm.w.s_as[wid][lb] = sc0;
          }
          load_sx_tile((wb << 10) + sub * K_TILE);
          __syncthreads();
          compute_tile(acc0, acc1, 8);
          if (has_nx || sub + 1 < N_SUB_8) __syncthreads();
        }
        if (has_nx) { qa0 = qa1; qb0 = qb1; sc0 = sc1; }
      }
    }

    // Ensure final tile sm.w reads complete before reusing sm.s_red union.
    __syncthreads();
    if (grp < r_cta) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < rem) sm.s_red[wid][tok0][grp] = acc0[t];
        if (tok1 < rem) sm.s_red[wid][tok1][grp] = acc1[t];
      }
    }
    __syncthreads();
    strata_pdl_launch_dependents();

    if (wid < r_cta) {
      float ex = 0.0f, tl = 0.0f;
      const int g_cnt = (rem + 3) >> 2;
      const size_t r = static_cast<size_t>(r_base + wid);
      if (lane < g_cnt) {
        const int m0 = lane << 2;
        auto sum8 = [&](int m) -> float {
          if (m >= rem) return 0.0f;
          return (((sm.s_red[0][m][wid] + sm.s_red[1][m][wid]) +
                   (sm.s_red[2][m][wid] + sm.s_red[3][m][wid])) +
                  ((sm.s_red[4][m][wid] + sm.s_red[5][m][wid]) +
                   (sm.s_red[6][m][wid] + sm.s_red[7][m][wid]))) * inv_hc;
        };
        const float s0 = sum8(m0 + 0);
        const float s1 = sum8(m0 + 1);
        const float s2 = sum8(m0 + 2);
        const float s3 = sum8(m0 + 3);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        hc_eval_silu_4_exact(is_neutr, tbl, s0, s1, s2, s3, a0, a1, a2, a3, &ex, &tl);
        if (m0 + 0 < rem) y_lo_h[static_cast<size_t>(m0 + 0) * 256u + r] = __float2half_rn(fminf(fmaxf(a0, -65000.0f), 65000.0f));
        if (m0 + 1 < rem) y_lo_h[static_cast<size_t>(m0 + 1) * 256u + r] = __float2half_rn(fminf(fmaxf(a1, -65000.0f), 65000.0f));
        if (m0 + 2 < rem) y_lo_h[static_cast<size_t>(m0 + 2) * 256u + r] = __float2half_rn(fminf(fmaxf(a2, -65000.0f), 65000.0f));
        if (m0 + 3 < rem) y_lo_h[static_cast<size_t>(m0 + 3) * 256u + r] = __float2half_rn(fminf(fmaxf(a3, -65000.0f), 65000.0f));
      }
      if (is_neutr) {
        float tex = ex, ttl = tl;
        tex += __shfl_down_sync(0xFFFFFFFFu, tex, 2);
        ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 2);
        tex += __shfl_down_sync(0xFFFFFFFFu, tex, 1);
        ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 1);
        if (lane == 0) {
          if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_HC_SILU, tex);
          if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_HC_SILU, ttl);
        }
      }
    }
    return;
  }

  // Legacy v8 scalar 1-row/CTA fallback (STRATA_HC_DOWN_1PASS_TC=v8|sc0|-1, dn_ctas==257).
  // Issues x_h chunk-0 L2 loads ahead of unpacking qa0/qb0 so x_h overlaps DRAM w_down arrival.
  // Use 4 explicit scalar uint4 registers (no dynamic x0_pre[m] stack allocation) and unpack qa0/qb0 on the fly.
  const int col0 = tid << 5;
  uint4 x0_p0 = make_uint4(0u, 0u, 0u, 0u), x0_p1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 x0_p2 = make_uint4(0u, 0u, 0u, 0u), x0_p3 = make_uint4(0u, 0u, 0u, 0u);
  if (0 < rem) x0_p0 = ld_x_u4(x_h + 0u     + col0);
  if (1 < rem) x0_p1 = ld_x_u4(x_h + 8192u  + col0);
  if (2 < rem) x0_p2 = ld_x_u4(x_h + 16384u + col0);
  if (3 < rem) x0_p3 = ld_x_u4(x_h + 24576u + col0);
  const float d_sc = fp16_bits_to_fp32(sc0);

  auto eval_tok = [&](int m) -> float {
    const __half* xp = x_h + static_cast<size_t>(m) * 8192u + col0;
    const uint4 x0 = (m == 0) ? x0_p0 : ((m == 1) ? x0_p1 : ((m == 2) ? x0_p2 : ((m == 3) ? x0_p3 : ld_x_u4(xp + 0))));
    const uint4 x1 = ld_x_u4(xp + 8);
    const uint4 x2 = ld_x_u4(xp + 16);
    const uint4 x3 = ld_x_u4(xp + 24);
    float bacc = 0.0f;
    bacc = dot_u4(x0, hc_i8x4_to_f4(qa0.x), hc_i8x4_to_f4(qa0.y), bacc);
    bacc = dot_u4(x1, hc_i8x4_to_f4(qa0.z), hc_i8x4_to_f4(qa0.w), bacc);
    bacc = dot_u4(x2, hc_i8x4_to_f4(qb0.x), hc_i8x4_to_f4(qb0.y), bacc);
    bacc = dot_u4(x3, hc_i8x4_to_f4(qb0.z), hc_i8x4_to_f4(qb0.w), bacc);
    return bacc * d_sc;
  };

  if constexpr (BM <= 8) {
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m >= rem) break;
      acc[m] = eval_tok(m);
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m >= rem) break;
      const float sum = warp_reduce_sum(acc[m]);
      if (lane == 0) sm.s_red[wid][m][0] = sum;
    }
  } else {
    for (int m = 0; m < rem; ++m) {
      const float sum = warp_reduce_sum(eval_tok(m));
      if (lane == 0) sm.s_red[wid][m][0] = sum;
    }
  }

  __syncthreads();
  strata_pdl_launch_dependents();

  if (wid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const int g_cnt = (rem + 3) >> 2;
    if (lane < g_cnt) {
      const int m0 = lane << 2;
      auto sum8 = [&](int m) -> float {
        if (m >= rem) return 0.0f;
        return (((sm.s_red[0][m][0] + sm.s_red[1][m][0]) +
                 (sm.s_red[2][m][0] + sm.s_red[3][m][0])) +
                ((sm.s_red[4][m][0] + sm.s_red[5][m][0]) +
                 (sm.s_red[6][m][0] + sm.s_red[7][m][0]))) * inv_hc;
      };
      const float s0 = sum8(m0 + 0);
      const float s1 = sum8(m0 + 1);
      const float s2 = sum8(m0 + 2);
      const float s3 = sum8(m0 + 3);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      hc_eval_silu_4_exact(is_neutr, tbl, s0, s1, s2, s3, a0, a1, a2, a3, &ex, &tl);
      const size_t r = static_cast<size_t>(dn_bx);
      if (m0 + 0 < rem) y_lo_h[static_cast<size_t>(m0 + 0) * 256u + r] = __float2half_rn(fminf(fmaxf(a0, -65000.0f), 65000.0f));
      if (m0 + 1 < rem) y_lo_h[static_cast<size_t>(m0 + 1) * 256u + r] = __float2half_rn(fminf(fmaxf(a1, -65000.0f), 65000.0f));
      if (m0 + 2 < rem) y_lo_h[static_cast<size_t>(m0 + 2) * 256u + r] = __float2half_rn(fminf(fmaxf(a2, -65000.0f), 65000.0f));
      if (m0 + 3 < rem) y_lo_h[static_cast<size_t>(m0 + 3) * 256u + r] = __float2half_rn(fminf(fmaxf(a3, -65000.0f), 65000.0f));
    }
    if (is_neutr) {
      float tex = ex;
      float ttl = tl;
      tex += __shfl_down_sync(0xFFFFFFFFu, tex, 2);
      ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 2);
      tex += __shfl_down_sync(0xFFFFFFFFu, tex, 1);
      ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 1);
      if (lane == 0) {
        if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_HC_SILU, tex);
        if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_HC_SILU, ttl);
      }
    }
  }
}

// Standalone, zero-bloat, 0 B-spill Split-K16 FP32-L1 Q8_P HC_DOWN + optional 16-way HC_INJECT + SiLU.
// v14: sm_80+ lossless int8->FP16 mma.sync.aligned.m16n8k16.f32.f16.f16.f32 (d_sc applied in FP32
// outside mma, 0.000000 KL, single weight unpack, zero SHFL warp reductions), y_tmp re-indexed to
// [m][sk][row] (1 contiguous 32B sector/warp, zero 16-SM false sharing), SMEM <= 21.1 KiB (4 CTAs/SM,
// 1 wave on 170 SMs), 128B-padded d_cnt[rg<<5], warp_record_telemetry, USE_PDL=false default.
template <int BM, bool SEPARATE_RED = (BM <= 8)>
struct SplitkHcDownSmem {
  alignas(16) __half   s_x[BM][520];    // BM=4: 4,160 B; BM=8: 8,320 B (1040 B stride = 4 mod 32 banks!)
  alignas(16) uint8_t  s_aq[8][528];    // 4,224 B (528 B stride = 4 mod 32 banks!)
  alignas(16) uint16_t s_as[8][16];     //   256 B
  alignas(16) float    s_red[8][BM][8]; // BM=4: 1,024 B; BM=8: 2,048 B (separate -> skips 1 CTA barrier!)
  __device__ __forceinline__ uint8_t  (&aq())[8][528]    { return s_aq; }
  __device__ __forceinline__ uint16_t (&as())[8][16]     { return s_as; }
  __device__ __forceinline__ float    (&red())[8][BM][8] { return s_red; }
};

template <int BM>
struct SplitkHcDownSmem<BM, false> {
  alignas(16) __half   s_x[BM][520];    // BM=16: 16,640 B (1040 B stride = 4 mod 32 banks!)
  alignas(16) union {
    struct {
      alignas(16) uint8_t  s_aq[8][528]; // 4,224 B
      alignas(16) uint16_t s_as[8][16];  //   256 B
    } w;
    alignas(16) float s_red[8][BM][8];   // BM=16: 4,096 B (overlays u.w -> 21,120 B + 16 B s_last <= 24 KiB!)
  } u;
  __device__ __forceinline__ uint8_t  (&aq())[8][528]    { return u.w.s_aq; }
  __device__ __forceinline__ uint16_t (&as())[8][16]     { return u.w.s_as; }
  __device__ __forceinline__ float    (&red())[8][BM][8] { return u.s_red; }
};

template <int BM, int M_STEP, bool X_COHERENT = false>
__device__ __forceinline__ void hc_down_inj_smem_sk16(
    const uint8_t* __restrict__ w_inj_ptr, int32_t inj_qtype, int32_t eff_inj, int32_t inj_rb,
    const __half* __restrict__ x_h, __half (&s_x)[BM][520], int32_t rem, int sk,
    int tid, int wid, int lane, bool x_a16, bool inj_a16, uint4 inj_p0, uint64_t ef_pol,
    float* __restrict__ y_inj_sk) {
  const int k_col_beg = sk << 9;
  const int c8        = tid & 63;
  const int m_init    = tid >> 6;
  #pragma unroll
  for (int m = m_init; m < BM; m += M_STEP) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      const __half* xp = x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3);
      if (x_a16) {
        if constexpr (X_COHERENT) v = hc_ld_cg_u4(xp);
        else                      v = __ldg(reinterpret_cast<const uint4*>(xp));
      } else {
        const __half2 h01 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 0), hc_ld_cg_half(xp + 1))
                                       : __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
        const __half2 h23 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 2), hc_ld_cg_half(xp + 3))
                                       : __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
        const __half2 h45 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 4), hc_ld_cg_half(xp + 5))
                                       : __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
        const __half2 h67 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 6), hc_ld_cg_half(xp + 7))
                                       : __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&s_x[m][c8 << 3]) = v;
  }
  __syncthreads();
  if (wid < eff_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk << 6) + lane) : ((sk << 7) + lane);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    if (inj_qtype == GGML_BF16) {
      const int j_beg = sk << 6;
      const int j_end = j_beg + 64;
      for (int j = j_beg + lane; j < j_end; j += 32) {
        uint4 v;
        if (j == inj_j0 && inj_a16) {
          v = inj_p0;
        } else if (inj_a16) {
          v = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
        } else {
          const uint8_t* bp = rp + (j << 4);
          v = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int el0_l = (j - j_beg) << 3;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const uint4 xv = *reinterpret_cast<const uint4*>(&s_x[m][el0_l]);
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
          const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
          acc[m] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                   fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[m]))))))));
        }
      }
    } else {
      const int j_beg = sk << 7;
      const int j_end = j_beg + 128;
      for (int j = j_beg + lane; j < j_end; j += 32) {
        uint4 u;
        if (j == inj_j0 && inj_a16) {
          u = inj_p0;
        } else if (inj_a16) {
          u = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
        } else {
          const uint8_t* bp = rp + (j << 4);
          u = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const float4 wv = *reinterpret_cast<const float4*>(&u);
        const int el0_l = (j - j_beg) << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const uint2 xv = *reinterpret_cast<const uint2*>(&s_x[m][el0_l]);
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]))));
        }
      }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m >= rem) break;
      const float sum = warp_reduce_sum(acc[m]);
      if (lane == 0) {
        y_inj_sk[((static_cast<size_t>(m) * 8u + static_cast<size_t>(wid)) << 4) + sk] = sum;
      }
    }
  }
}

__device__ __forceinline__ void hc_down_inj_reduce_sk16(
    int32_t rem, int32_t eff_inj, int tid,
    const float* __restrict__ y_inj_sk, float* __restrict__ y_inj, float inv_hc) {
  const int n_inj_out = rem * eff_inj;
  if (tid < n_inj_out) {
    const int m = tid / eff_inj;
    const int r = tid - m * eff_inj;
    const float* sp = y_inj_sk + ((static_cast<size_t>(m) * 8u + static_cast<size_t>(r)) << 4);
    const float4 s0 = hc_ld_cg_f4(sp + 0);
    const float4 s1 = hc_ld_cg_f4(sp + 4);
    const float4 s2 = hc_ld_cg_f4(sp + 8);
    const float4 s3 = hc_ld_cg_f4(sp + 12);
    const float t0 = ((s0.x + s0.y) + (s0.z + s0.w)) + ((s1.x + s1.y) + (s1.z + s1.w));
    const float t1 = ((s2.x + s2.y) + (s2.z + s2.w)) + ((s3.x + s3.y) + (s3.z + s3.w));
    y_inj[static_cast<size_t>(m) * static_cast<size_t>(eff_inj) + static_cast<size_t>(r)] = (t0 + t1) * inv_hc;
  }
}

template <int BM, bool USE_PDL = false, int SK = 16>
__global__ __launch_bounds__(256, 4)
void k_m9_hc_down_q8p_splitk_f32l1(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_tmp, uint32_t* __restrict__ d_cnt,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_m9_hc_down_q8p_splitk_f32l1 supports BM in {4, 8, 16}");
  static_assert(SK == 8 || SK == 16, "k_m9_hc_down_q8p_splitk_f32l1 supports SK in {8, 16}");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM ||
      y_tmp == nullptr || d_cnt == nullptr) {
    return;
  }

  const bool use_r32  = (SK == 16) && (gridDim.x <= 9u) && (gridDim.y == 16u);
  const bool use_sk8  = (!use_r32) && ((SK == 8) || (SK == 16 && gridDim.y == 8u));
  const int  eff_sk   = use_sk8 ? 8 : 16;
  const int  n_passes = use_sk8 ? 2 : 1;
  const uint32_t last_cnt = static_cast<uint32_t>(eff_sk - 1);

  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const bool has_inj = (eff_inj > 0);
  const int  rg      = static_cast<int>(blockIdx.x);
  const int  sk      = static_cast<int>(blockIdx.y);
  if (sk < 0 || sk >= eff_sk) return;
  bool is_inj = false;
  int  dn_rg  = rg;
  if (use_r32) {
    if (rg < 0 || rg >= static_cast<int>(gridDim.x)) return;
    if (has_inj) {
      if (gridDim.x < 9u) return;
      is_inj = (rg == 0);
      dn_rg  = rg - 1;
    } else {
      if (rg >= 8) return;
      is_inj = false;
      dn_rg  = rg;
    }
  } else {
    if (rg >= 32) {
      if (rg != 32 || !has_inj) return;
    }
    is_inj = (rg == 32);
    dn_rg  = rg;
  }
  if (is_inj && (eff_inj > 8 || (inj_qtype != GGML_BF16 && inj_qtype != GGML_F32))) return;

  alignas(4) __shared__ int s_last;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ SplitkHcDownSmem<BM> sm;
#endif

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..7 -> row_local (R_CTA=8) or inj row
  const int lane = tid & 31;   // 0..31 -> tk (THR_K=32, 16 elems/lane -> K_SLICE=512 per pass)
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const bool dn_a16  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 15u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u);
  const bool x_a8    = ((reinterpret_cast<uintptr_t>(x_h) & 7u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  // Issue coalesced weight prefetch for pass 0 (sk16_0) AHEAD of strata_pdl_wait().
  const int sk16_0 = use_sk8 ? (sk << 1) : sk;
  uint4 w_u4 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sp2 = 0u;
  uint16_t sc_w = 0u;
  uint4 inj_p0 = make_uint4(0u, 0u, 0u, 0u);
  const int r_base = use_r32 ? (dn_rg << 5) : (dn_rg << 3);
  const int col0   = (sk16_0 << 9) + (lane << 4);
  if (!is_inj) {
    const int row = r_base + wid;
    const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(row) * 8704u;
    const uint8_t* bp   = rp_w + col0;
    if (dn_a16) {
      w_u4 = ld_global_evict_first_u4(bp, ef_pol);
      if (lane < 8) {
        sp2 = __ldg(reinterpret_cast<const uint32_t*>(rp_w + 8192u + (((sk16_0 << 4) + (lane << 1)) << 1)));
      }
#if !(defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
      const uint32_t sp2_b = __shfl_sync(0xFFFFFFFFu, sp2, lane >> 2);
      sc_w = static_cast<uint16_t>((sp2_b >> (((lane >> 1) & 1) << 4)) & 0xFFFFu);
#endif
    } else {
      w_u4 = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                        hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      const int blk = (sk16_0 << 4) + (lane >> 1);
      const uint8_t* sp = rp_w + 8192u + (blk << 1);
      sc_w = dn_a2 ? ldg_cs_u16(sp)
                   : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp)) | (static_cast<uint32_t>(__ldg(sp + 1)) << 8));
    }
  } else if (inj_a16 && wid < eff_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk16_0 << 6) + lane) : ((sk16_0 << 7) + lane);
    inj_p0 = ld_global_evict_first_u4(rp + (inj_j0 << 4), ef_pol);
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  auto ld_x_u4 = [&](const __half* xp) -> uint4 {
    if (x_a16) return __ldg(reinterpret_cast<const uint4*>(xp));
    const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
    const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
    const __half2 h45 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
    const __half2 h67 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23),
                      *reinterpret_cast<const uint32_t*>(&h45),
                      *reinterpret_cast<const uint32_t*>(&h67));
  };

  if (is_inj) {
    float* __restrict__ y_inj_sk = y_tmp + 65536u;  // [16 * 8 * 16] non-atomic KS=16 slots (0 extra regs for SK=8)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (use_r32) {
      // V15 single-pass s_x-staged w_inj at rg==0 (zero m_base w_inj reload even at BM=16, 0.000000 KL).
      hc_down_inj_smem_sk16<BM, 4>(
          w_inj_ptr, inj_qtype, eff_inj, inj_rb, x_h, sm.s_x, rem, sk,
          tid, wid, lane, x_a16, inj_a16, inj_p0, ef_pol, y_inj_sk);
    } else
#endif
    if (wid < eff_inj) {
      const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
      const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk16_0 << 6) + lane) : ((sk16_0 << 7) + lane);
      constexpr int INJ_CH = (BM == 4) ? 4 : 8;
      for (int m_base = 0; m_base < BM; m_base += INJ_CH) {
        if (m_base >= rem) break;
        for (int p = 0; p < n_passes; ++p) {
          const int sk16 = use_sk8 ? ((sk << 1) | p) : sk;
          float acc[INJ_CH];
          #pragma unroll
          for (int mi = 0; mi < INJ_CH; ++mi) acc[mi] = 0.0f;
          if (inj_qtype == GGML_BF16) {
            const int j_beg = sk16 << 6;
            const int j_end = j_beg + 64;
            for (int j = j_beg + lane; j < j_end; j += 32) {
              uint4 v;
              if (m_base == 0 && p == 0 && j == inj_j0 && inj_a16) {
                v = inj_p0;
              } else if (inj_a16) {
                v = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
              } else {
                const uint8_t* bp = rp + (j << 4);
                v = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                               hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
              }
              const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
              const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
              const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
              const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
              const int el0 = j << 3;
              #pragma unroll
              for (int mi = 0; mi < INJ_CH; ++mi) {
                const int m = m_base + mi;
                if (m >= rem) break;
                const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + el0);
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                acc[mi] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                          fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[mi]))))))));
              }
            }
          } else {
            const int j_beg = sk16 << 7;
            const int j_end = j_beg + 128;
            for (int j = j_beg + lane; j < j_end; j += 32) {
              uint4 u;
              if (m_base == 0 && p == 0 && j == inj_j0 && inj_a16) {
                u = inj_p0;
              } else if (inj_a16) {
                u = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
              } else {
                const uint8_t* bp = rp + (j << 4);
                u = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                               hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
              }
              const float4 wv = *reinterpret_cast<const float4*>(&u);
              const int el0 = j << 2;
              #pragma unroll
              for (int mi = 0; mi < INJ_CH; ++mi) {
                const int m = m_base + mi;
                if (m >= rem) break;
                const __half* xp = x_h + static_cast<size_t>(m) * 8192u + el0;
                uint2 xv;
                if (x_a8) {
                  xv = __ldg(reinterpret_cast<const uint2*>(xp));
                } else {
                  const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
                  const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
                  xv = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                  *reinterpret_cast<const uint32_t*>(&h23));
                }
                const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                acc[mi] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[mi]))));
              }
            }
          }
          #pragma unroll
          for (int mi = 0; mi < INJ_CH; ++mi) {
            const int m = m_base + mi;
            if (m >= rem) break;
            const float sum = warp_reduce_sum(acc[mi]);
            if (lane == 0) {
              y_inj_sk[((static_cast<size_t>(m) * 8u + static_cast<size_t>(wid)) << 4) + sk16] = sum;
            }
          }
        }
      }
    }
    // __syncthreads() + tid==0 atom.global.acq_rel.gpu.add.u32 provides full .gpu release visibility.
    __syncthreads();
    if (tid == 0) {
      uint32_t* cnt_p = d_cnt + (32u << 5);
      const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == last_cnt) ? 1 : 0;
      s_last = last;
      if (last) atomicExch(cnt_p, 0u);
    }
    __syncthreads();
    if (s_last) {
      hc_down_inj_reduce_sk16(rem, eff_inj, tid, y_inj_sk, y_inj, inv_hc);
      __syncthreads();
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = (BM + 7) >> 3;
  const int n_out = use_r32 ? (rem << 5) : (rem << 3);  // R32: <=512; R8: <=128
  float p0_sum = 0.0f;

  // V15 R_CTA=32, SK=16 (dim3(256) compat path when flash.cu launches k_m9_hc_down_q8p_splitk_f32l1 directly):
  // stages s_x ONCE (4x less x_h L2!), loops 4x 8-row sub-groups reusing SplitkHcDownSmem<BM> (zero SMEM bloat),
  // prefetches next 8-row sub-group weights in registers, reduces d_cnt 32->8, bit-exact 0.000000 KL.
  if (use_r32) {
    const int k_col_beg = sk << 9;
    const int c8        = tid & 63;
    const int m_init    = tid >> 6;
    #pragma unroll
    for (int m = m_init; m < BM; m += 4) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < rem) v = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3));
      *reinterpret_cast<uint4*>(&sm.s_x[m][c8 << 3]) = v;
    }
    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const int n_out8 = rem << 3;
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) {
      const int r_sub = r_base + (g << 3);
      *reinterpret_cast<uint4*>(&sm.aq()[wid][lane << 4]) = w_u4;
      if (dn_a16) {
        if (lane < 8) *reinterpret_cast<uint32_t*>(&sm.as()[wid][lane << 1]) = sp2;
      } else if ((lane & 1) == 0) {
        sm.as()[wid][lane >> 1] = sc_w;
      }
      if (g + 1 < 4) {
        const uint8_t* rp_n = w_down_ptr + static_cast<size_t>(r_sub + 8 + wid) * 8704u;
        const uint8_t* bp_n = rp_n + (sk << 9) + (lane << 4);
        if (dn_a16) {
          w_u4 = ld_global_evict_first_u4(bp_n, ef_pol);
          if (lane < 8) {
            sp2 = __ldg(reinterpret_cast<const uint32_t*>(rp_n + 8192u + (((sk << 4) + (lane << 1)) << 1)));
          }
        } else {
          w_u4 = make_uint4(hc_ldg_u32_safe(bp_n + 0, false),  hc_ldg_u32_safe(bp_n + 4, false),
                            hc_ldg_u32_safe(bp_n + 8, false),  hc_ldg_u32_safe(bp_n + 12, false));
          const int blk_n = (sk << 4) + (lane >> 1);
          const uint8_t* sp_n = rp_n + 8192u + (blk_n << 1);
          sc_w = dn_a2 ? ldg_cs_u16(sp_n)
                       : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp_n)) | (static_cast<uint32_t>(__ldg(sp_n + 1)) << 8));
        }
      }
      __syncthreads();

      float acc0[NT], acc1[NT];
      #pragma unroll
      for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
      #pragma unroll
      for (int bi = 0; bi < 2; ++bi) {
        const int b = (wid << 1) + bi;
        const float d_sc = fp16_bits_to_fp32(sm.as()[grp][b]);
        float bd0[NT], bd1[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = (b << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.aq()[grp][off]));
          const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.aq()[grp][off + 8]));
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            if ((t << 3) < rem) {
              const int bt = (t << 3) + grp;
              const bool bt_v = (bt < BM);
              const int bt_s = bt_v ? bt : 0;
              const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_x[bt_s][off])     : 0u;
              const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_x[bt_s][off + 8]) : 0u;
              float d2 = 0.0f, d3 = 0.0f;
              mma_m16n8k16_f16(bd0[t], bd1[t], d2, d3, a0, 0u, a2, 0u, b0, b1);
            }
          }
        }
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          if ((t << 3) < rem) {
            acc0[t] = fmaf(bd0[t], d_sc, acc0[t]);
            acc1[t] = fmaf(bd1[t], d_sc, acc1[t]);
          }
        }
      }
      if constexpr (BM > 8) __syncthreads();
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          if (tok0 < rem) sm.red()[wid][tok0][grp] = acc0[t];
          if (tok1 < rem) sm.red()[wid][tok1][grp] = acc1[t];
        }
      }
      __syncthreads();
      if (tid < n_out8) {
        const int m  = tid >> 3;
        const int rl = tid & 7;
        const float sum = (((sm.red()[0][m][rl] + sm.red()[1][m][rl]) +
                            (sm.red()[2][m][rl] + sm.red()[3][m][rl])) +
                           ((sm.red()[4][m][rl] + sm.red()[5][m][rl]) +
                            (sm.red()[6][m][rl] + sm.red()[7][m][rl])));
        y_tmp[(static_cast<size_t>(m) << 12) + (static_cast<size_t>(sk) << 8) + static_cast<size_t>(r_sub + rl)] = sum;
      }
      if (g + 1 < 4) __syncthreads();
    }
  } else
  // For SK=8, runs 2 consecutive 512-col passes reusing identical SMEM (0 extra SMEM) and combines
  // p0_sum + p1_sum = c_{2*sk} + c_{2*sk+1} (exact innermost pair of SK=16's reduction tree -> 0 ULP!).
  for (int p = 0; p < n_passes; ++p) {
    const int sk16      = use_sk8 ? ((sk << 1) | p) : sk;
    const int k_col_beg = sk16 << 9;
    const int c8        = tid & 63;   // 0..63 uint4s (512 halves)
    const int m_init    = tid >> 6;   // 0..3

    // Stage 512-col K-slice of x_h once into bank-conflict-free SMEM while DRAM w_u4/sp2 arrive.
    #pragma unroll
    for (int m = m_init; m < BM; m += 4) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < rem) {
        v = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3));
      }
      *reinterpret_cast<uint4*>(&sm.s_x[m][c8 << 3]) = v;
    }

    *reinterpret_cast<uint4*>(&sm.aq()[wid][lane << 4]) = w_u4;
    if (dn_a16) {
      if (lane < 8) *reinterpret_cast<uint32_t*>(&sm.as()[wid][lane << 1]) = sp2;
    } else if ((lane & 1) == 0) {
      sm.as()[wid][lane >> 1] = sc_w;
    }
    // Prefetch pass 1 weights/scales into the now-dead w_u4/sp2/sc_w regs to hide DRAM latency behind pass 0 MMA.
    if (p + 1 < n_passes) {
      const int sk16_n = sk16 + 1;
      const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(r_base + wid) * 8704u;
      const uint8_t* bp_n = rp_w + (sk16_n << 9) + (lane << 4);
      if (dn_a16) {
        w_u4 = ld_global_evict_first_u4(bp_n, ef_pol);
        if (lane < 8) {
          sp2 = __ldg(reinterpret_cast<const uint32_t*>(rp_w + 8192u + (((sk16_n << 4) + (lane << 1)) << 1)));
        }
      } else {
        w_u4 = make_uint4(hc_ldg_u32_safe(bp_n + 0, false),  hc_ldg_u32_safe(bp_n + 4, false),
                          hc_ldg_u32_safe(bp_n + 8, false),  hc_ldg_u32_safe(bp_n + 12, false));
        const int blk_n = (sk16_n << 4) + (lane >> 1);
        const uint8_t* sp_n = rp_w + 8192u + (blk_n << 1);
        sc_w = dn_a2 ? ldg_cs_u16(sp_n)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp_n)) | (static_cast<uint32_t>(__ldg(sp_n + 1)) << 8));
      }
    }
    __syncthreads();

    const int grp = lane >> 2;  // 0..7 = CTA row 0..7 (and B token 0..7 within tile)
    const int t4  = lane & 3;   // 0..3 -> tokens (2*t4, 2*t4+1)
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    // 2 Q8_P blocks/warp = 64 elems/warp; lossless int8->FP16 in mma, FP16 scale applied in FP32 outside mma.
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      const int b = (wid << 1) + bi;
      const float d_sc = fp16_bits_to_fp32(sm.as()[grp][b]);
      float bd0[NT], bd1[NT];
      #pragma unroll
      for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (b << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.aq()[grp][off]));
        const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&sm.aq()[grp][off + 8]));
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          if ((t << 3) < rem) {
            const int bt = (t << 3) + grp;
            const bool bt_v = (bt < BM);
            const int bt_s = bt_v ? bt : 0;
            const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_x[bt_s][off])     : 0u;
            const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_x[bt_s][off + 8]) : 0u;
            float d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(bd0[t], bd1[t], d2, d3, a0, 0u, a2, 0u, b0, b1);
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          acc0[t] = fmaf(bd0[t], d_sc, acc0[t]);
          acc1[t] = fmaf(bd1[t], d_sc, acc1[t]);
        }
      }
    }

    // For BM=16, s_red overlays sm.u.w (keeps SMEM at 21,136 B <= 24 KiB -> 4 CTAs/SM).
    if constexpr (BM > 8) __syncthreads();
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < rem) sm.red()[wid][tok0][grp] = acc0[t];
        if (tok1 < rem) sm.red()[wid][tok1][grp] = acc1[t];
      }
    }
    __syncthreads();

    // Write contiguous 32B sectors y_tmp[m][sk][row] (eliminates false sharing on 64B lines!).
    if (tid < n_out) {
      const int m  = tid >> 3;
      const int rl = tid & 7;
      const float sum = (((sm.red()[0][m][rl] + sm.red()[1][m][rl]) +
                          (sm.red()[2][m][rl] + sm.red()[3][m][rl])) +
                         ((sm.red()[4][m][rl] + sm.red()[5][m][rl]) +
                          (sm.red()[6][m][rl] + sm.red()[7][m][rl])));
      if (p + 1 < n_passes) {
        p0_sum = sum;
      } else {
        const float total = (p == 0) ? sum : (p0_sum + sum);
        y_tmp[(static_cast<size_t>(m) << 12) + (static_cast<size_t>(sk) << 8) + static_cast<size_t>(r_base + rl)] = total;
      }
    }
    if (p + 1 < n_passes) __syncthreads();
  }
#else
  auto dot_u4_f2 = [](uint4 x, float4 w0, float4 w1, float s) -> float {
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&x.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&x.y));
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&x.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&x.w));
    return fmaf(w0.x, p0.x, fmaf(w0.y, p0.y, fmaf(w0.z, p1.x, fmaf(w0.w, p1.y,
           fmaf(w1.x, p2.x, fmaf(w1.y, p2.y, fmaf(w1.z, p3.x, fmaf(w1.w, p3.y, s))))))));
  };

  const int row_base_sc = r_base + wid;
  constexpr int DN_CH = (BM == 4) ? 4 : 8;
  const int n_g = use_r32 ? 4 : 1;

  for (int g = 0; g < n_g; ++g) {
    const int row = row_base_sc + (g << 3);
    if (g > 0) {
      const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(row) * 8704u;
      const uint8_t* bp_n = rp_w + (sk16_0 << 9) + (lane << 4);
      if (dn_a16) {
        w_u4 = ld_global_evict_first_u4(bp_n, ef_pol);
        if (lane < 8) {
          sp2 = __ldg(reinterpret_cast<const uint32_t*>(rp_w + 8192u + (((sk16_0 << 4) + (lane << 1)) << 1)));
        }
        const uint32_t sp2_b = __shfl_sync(0xFFFFFFFFu, sp2, lane >> 2);
        sc_w = static_cast<uint16_t>((sp2_b >> (((lane >> 1) & 1) << 4)) & 0xFFFFu);
      } else {
        w_u4 = make_uint4(hc_ldg_u32_safe(bp_n + 0, false),  hc_ldg_u32_safe(bp_n + 4, false),
                          hc_ldg_u32_safe(bp_n + 8, false),  hc_ldg_u32_safe(bp_n + 12, false));
        const int blk_n = (sk16_0 << 4) + (lane >> 1);
        const uint8_t* sp_n = rp_w + 8192u + (blk_n << 1);
        sc_w = dn_a2 ? ldg_cs_u16(sp_n)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp_n)) | (static_cast<uint32_t>(__ldg(sp_n + 1)) << 8));
      }
    }
    for (int p = 0; p < n_passes; ++p) {
      const int sk16   = use_sk8 ? ((sk << 1) | p) : sk;
      const int col0_p = (sk16 << 9) + (lane << 4);
      const float d_sc = fp16_bits_to_fp32(sc_w);

      for (int m_base = 0; m_base < BM; m_base += DN_CH) {
        if (m_base >= rem) break;
        float acc[DN_CH];
        #pragma unroll
        for (int mi = 0; mi < DN_CH; ++mi) acc[mi] = 0.0f;

        {
          const __half* x_m0 = x_h + static_cast<size_t>(m_base) * 8192u + col0_p;
          const uint4 x_p0 = ld_x_u4(x_m0);
          const uint4 x_p1 = (m_base + 1 < rem) ? ld_x_u4(x_m0 + 8192u) : make_uint4(0u, 0u, 0u, 0u);
          const float4 wf0 = hc_i8x4_to_f4(w_u4.x);
          const float4 wf1 = hc_i8x4_to_f4(w_u4.y);
          acc[0] = dot_u4_f2(x_p0, wf0, wf1, 0.0f);
          if constexpr (DN_CH > 1) {
            if (m_base + 1 < rem) acc[1] = dot_u4_f2(x_p1, wf0, wf1, 0.0f);
          }
          #pragma unroll
          for (int mi = 2; mi < DN_CH; ++mi) {
            const int m = m_base + mi;
            if (m >= rem) break;
            const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col0_p);
            acc[mi] = dot_u4_f2(xv, wf0, wf1, 0.0f);
          }
        }
        {
          const float4 wf2 = hc_i8x4_to_f4(w_u4.z);
          const float4 wf3 = hc_i8x4_to_f4(w_u4.w);
          #pragma unroll
          for (int mi = 0; mi < DN_CH; ++mi) {
            const int m = m_base + mi;
            if (m >= rem) break;
            const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + col0_p + 8);
            acc[mi] = dot_u4_f2(xv, wf2, wf3, acc[mi]);
          }
        }

        #pragma unroll
        for (int mi = 0; mi < DN_CH; ++mi) {
          const int m = m_base + mi;
          if (m >= rem) break;
          const float sum = warp_reduce_sum(acc[mi] * d_sc);
          if (lane == 0) {
            float* slot = y_tmp + (static_cast<size_t>(m) << 12) + (static_cast<size_t>(sk) << 8) + static_cast<size_t>(row);
            *slot = (p == 0) ? sum : (*slot + sum);
          }
        }
      }

      if (p + 1 < n_passes) {
        const int sk16_n = sk16 + 1;
        const uint8_t* rp_w = w_down_ptr + static_cast<size_t>(row) * 8704u;
        const uint8_t* bp_n = rp_w + (sk16_n << 9) + (lane << 4);
        if (dn_a16) {
          w_u4 = ld_global_evict_first_u4(bp_n, ef_pol);
          if (lane < 8) {
            sp2 = __ldg(reinterpret_cast<const uint32_t*>(rp_w + 8192u + (((sk16_n << 4) + (lane << 1)) << 1)));
          }
          const uint32_t sp2_b = __shfl_sync(0xFFFFFFFFu, sp2, lane >> 2);
          sc_w = static_cast<uint16_t>((sp2_b >> (((lane >> 1) & 1) << 4)) & 0xFFFFu);
        } else {
          w_u4 = make_uint4(hc_ldg_u32_safe(bp_n + 0, false),  hc_ldg_u32_safe(bp_n + 4, false),
                            hc_ldg_u32_safe(bp_n + 8, false),  hc_ldg_u32_safe(bp_n + 12, false));
          const int blk_n = (sk16_n << 4) + (lane >> 1);
          const uint8_t* sp_n = rp_w + 8192u + (blk_n << 1);
          sc_w = dn_a2 ? ldg_cs_u16(sp_n)
                       : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(sp_n)) | (static_cast<uint32_t>(__ldg(sp_n + 1)) << 8));
        }
      }
    }
  }
  const int n_out = use_r32 ? (rem << 5) : (rem << 3);
#endif

  // __syncthreads() + tid==0 atom.global.acq_rel.gpu.add.u32 guarantees .gpu release visibility
  // of all non-atomic y_tmp slot stores; 128B-padded d_cnt[dn_rg<<5] eliminates false sharing.
  __syncthreads();
  if (tid == 0) {
    uint32_t* cnt_p = d_cnt + (static_cast<size_t>(dn_rg) << 5);
    const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == last_cnt) ? 1 : 0;
    s_last = last;
    if (last) atomicExch(cnt_p, 0u);
  }
  __syncthreads();
  if (!s_last) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  float ex = 0.0f, tl = 0.0f;
  for (int o = tid; o < n_out; o += 256) {
    const int m  = use_r32 ? (o >> 5) : (o >> 3);
    const int rl = use_r32 ? (o & 31) : (o & 7);
    const size_t r_idx = static_cast<size_t>(r_base + rl);
    const float* sp = y_tmp + (static_cast<size_t>(m) << 12) + r_idx;
    float v0[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v0[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k) << 8));
    float s;
    if (use_sk8) {
      const float t0 = (v0[0] + v0[1]) + (v0[2] + v0[3]);
      const float t1 = (v0[4] + v0[5]) + (v0[6] + v0[7]);
      s = (t0 + t1) * inv_hc;
    } else {
      float v1[8];
      #pragma unroll
      for (int k = 0; k < 8; ++k) v1[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k + 8) << 8));
      const float t0 = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v0[4] + v0[5]) + (v0[6] + v0[7]));
      const float t1 = ((v1[0] + v1[1]) + (v1[2] + v1[3])) + ((v1[4] + v1[5]) + (v1[6] + v1[7]));
      s = (t0 + t1) * inv_hc;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    const float act = eval1_silu_bl_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl);
#else
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
#endif
    y_lo_h[(static_cast<size_t>(m) << 8) + r_idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    strata_pdl_launch_dependents();
  }
  if (is_neutr && (use_r32 || wid < 4)) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

// =============================================================================
// V15 2c) R_CTA=32, SK=16, block=512 HC_DOWN (144 CTAs <= 170 SMs on RTX 5090)
//   - Full 16-row m16n8k16 (a0, a1, a2, a3 all active — ZERO wasted half-MMA!)
//   - 4x less x_h L2 traffic, d_cnt 32->8 (+ slot 32 for inj), single-pass w_inj at rg==0
//   - Exact 0.000000 KL binary sum tree + eval1_silu_bl_l1_nofb
//   - Static SMEM: BM=4: 22,096 B; BM=8: 26,256 B; BM=16: 34,576 B (<= 48 KiB default!)
// =============================================================================
template <int BM>
struct SplitkHcDownR32Smem {
  alignas(16) __half s_x[BM][520];
  alignas(16) union {
    struct {
      alignas(16) uint8_t  s_aq[32][528];    // 16,896 B (528 B stride = 4 mod 32 banks!)
      alignas(16) uint16_t s_as[32][16];     //  1,024 B
    } w;
    alignas(16) float s_red[8][32][BM + 1];  // BM=4: 5,120 B; BM=8: 9,216 B; BM=16: 17,408 B <= 17,920 B!
  } u;
  __device__ __forceinline__ uint8_t  (&aq())[32][528]       { return u.w.s_aq; }
  __device__ __forceinline__ uint16_t (&as())[32][16]        { return u.w.s_as; }
  __device__ __forceinline__ float    (&red())[8][32][BM + 1]{ return u.s_red; }
};
static_assert(sizeof(SplitkHcDownR32Smem<4>::u.w)  >= sizeof(SplitkHcDownR32Smem<4>::u.s_red),  "R32 BM=4 s_red fits");
static_assert(sizeof(SplitkHcDownR32Smem<8>::u.w)  >= sizeof(SplitkHcDownR32Smem<8>::u.s_red),  "R32 BM=8 s_red fits");
static_assert(sizeof(SplitkHcDownR32Smem<16>::u.w) >= sizeof(SplitkHcDownR32Smem<16>::u.s_red), "R32 BM=16 s_red fits");

template <int BM, bool X_COHERENT = false>
__device__ __forceinline__ void hc_down_r32_b512_compute(
    const uint8_t* __restrict__ w_down_ptr, const __half* __restrict__ x_h,
    int rem, int r_base, int sk, int tid, int wid, int lane,
    bool dn_a16, bool x_a16,
    uint4 w_u4_0, uint4 w_u4_1, uint32_t sp2_0, uint32_t sp2_1, uint16_t sc_w_0, uint16_t sc_w_1,
    __half (&s_x)[BM][520], uint8_t (&s_aq)[32][528], uint16_t (&s_as)[32][16], float (&s_red)[8][32][BM + 1],
    float* __restrict__ y_tmp) {
  (void)w_down_ptr;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = (BM + 7) >> 3;
  const int k_col_beg = sk << 9;
  const int c8        = tid & 63;
  const int m_init    = tid >> 6;
  #pragma unroll
  for (int m = m_init; m < BM; m += 8) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      const __half* xp = x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3);
      if (x_a16) {
        if constexpr (X_COHERENT) v = hc_ld_cg_u4(xp);
        else                      v = __ldg(reinterpret_cast<const uint4*>(xp));
      } else {
        const __half2 h01 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 0), hc_ld_cg_half(xp + 1))
                                       : __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
        const __half2 h23 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 2), hc_ld_cg_half(xp + 3))
                                       : __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
        const __half2 h45 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 4), hc_ld_cg_half(xp + 5))
                                       : __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
        const __half2 h67 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 6), hc_ld_cg_half(xp + 7))
                                       : __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&s_x[m][c8 << 3]) = v;
  }
  *reinterpret_cast<uint4*>(&s_aq[wid][lane << 4])      = w_u4_0;
  *reinterpret_cast<uint4*>(&s_aq[wid + 16][lane << 4]) = w_u4_1;
  if (dn_a16) {
    if (lane < 8) {
      *reinterpret_cast<uint32_t*>(&s_as[wid][lane << 1])      = sp2_0;
      *reinterpret_cast<uint32_t*>(&s_as[wid + 16][lane << 1]) = sp2_1;
    }
  } else if ((lane & 1) == 0) {
    s_as[wid][lane >> 1]      = sc_w_0;
    s_as[wid + 16][lane >> 1] = sc_w_1;
  }
  __syncthreads();

  const int rh     = wid >> 3;           // 0..1 (rows 0..15 or 16..31)
  const int kw     = wid & 7;            // 0..7 (exact 2 Q8_P blocks/warp)
  const int grp    = lane >> 2;          // 0..7
  const int t4     = lane & 3;           // 0..3
  const int row_lo = (rh << 4) + grp;    // 0..7 or 16..23
  const int row_hi = row_lo + 8;         // 8..15 or 24..31

  float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f; }

  #pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    const int b = (kw << 1) + bi;
    const float d_sc_lo = fp16_bits_to_fp32(s_as[row_lo][b]);
    const float d_sc_hi = fp16_bits_to_fp32(s_as[row_hi][b]);
    float bd0[NT], bd1[NT], bd2[NT], bd3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; bd2[t] = 0.0f; bd3[t] = 0.0f; }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int off = (b << 5) + (h << 4) + (t4 << 1);
      const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_lo][off]));
      const uint32_t a1 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_hi][off]));
      const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_lo][off + 8]));
      const uint32_t a3 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_hi][off + 8]));
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (t << 3) + grp;
          const bool bt_v = (bt < BM);
          const int bt_s = bt_v ? bt : 0;
          const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][off])     : 0u;
          const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][off + 8]) : 0u;
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        acc0[t] = fmaf(bd0[t], d_sc_lo, acc0[t]);
        acc1[t] = fmaf(bd1[t], d_sc_lo, acc1[t]);
        acc2[t] = fmaf(bd2[t], d_sc_hi, acc2[t]);
        acc3[t] = fmaf(bd3[t], d_sc_hi, acc3[t]);
      }
    }
  }

  // s_red overlays s_aq+s_as (keeps BM=8 at 25.6 KiB, BM=16 at 33.8 KiB <= 48 KiB!).
  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    if ((t << 3) < rem) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) {
        s_red[kw][row_lo][tok0] = acc0[t];
        s_red[kw][row_hi][tok0] = acc2[t];
      }
      if (tok1 < rem) {
        s_red[kw][row_lo][tok1] = acc1[t];
        s_red[kw][row_hi][tok1] = acc3[t];
      }
    }
  }
  __syncthreads();

  const int n_out = rem << 5;  // <= 512 (1 exact pass on b=512, 128 B cacheline/warp, 0 bank conflicts!)
  if (tid < n_out) {
    const int m  = tid >> 5;
    const int rl = tid & 31;
    const float sum = (((s_red[0][rl][m] + s_red[1][rl][m]) +
                        (s_red[2][rl][m] + s_red[3][rl][m])) +
                       ((s_red[4][rl][m] + s_red[5][rl][m]) +
                        (s_red[6][rl][m] + s_red[7][rl][m])));
    y_tmp[(static_cast<size_t>(m) << 12) + (static_cast<size_t>(sk) << 8) + static_cast<size_t>(r_base + rl)] = sum;
  }
#else
  (void)x_h; (void)rem; (void)r_base; (void)sk; (void)tid; (void)wid; (void)lane;
  (void)dn_a16; (void)x_a16; (void)w_u4_0; (void)w_u4_1; (void)sp2_0; (void)sp2_1;
  (void)sc_w_0; (void)sc_w_1; (void)s_x; (void)s_aq; (void)s_as; (void)s_red; (void)y_tmp;
#endif
}

__device__ __forceinline__ void hc_down_r32_reduce_silu(
    int rem, int r_base, int tid, const float* __restrict__ y_tmp, __half* __restrict__ y_lo_h,
    float inv_hc, int32_t is_neutr, const FastSplineTables& tbl, float& ex, float& tl) {
  const int n_out = rem << 5;
  if (tid < n_out) {
    const int m  = tid >> 5;
    const int rl = tid & 31;
    const size_t r_idx = static_cast<size_t>(r_base + rl);
    const float* sp = y_tmp + (static_cast<size_t>(m) << 12) + r_idx;
    float v0[8], v1[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v0[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k) << 8));
    #pragma unroll
    for (int k = 0; k < 8; ++k) v1[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k + 8) << 8));
    const float t0 = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v0[4] + v0[5]) + (v0[6] + v0[7]));
    const float t1 = ((v1[0] + v1[1]) + (v1[2] + v1[3])) + ((v1[4] + v1[5]) + (v1[6] + v1[7]));
    const float s  = (t0 + t1) * inv_hc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    const float act = (tbl.direct != nullptr && c_spline_meta[TBL_SILU].is_log == 0)
        ? eval1_silu_direct_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl)
        : eval1_silu_bl_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl);
#else
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
#endif
    y_lo_h[(static_cast<size_t>(m) << 8) + r_idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
  }
}

template <int BM, bool USE_PDL = false>
__global__ __launch_bounds__(512, 1)
void k_m9_hc_down_q8p_splitk_r32_b512(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_tmp, uint32_t* __restrict__ d_cnt,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_m9_hc_down_q8p_splitk_r32_b512 supports BM in {4, 8, 16}");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM ||
      y_tmp == nullptr || d_cnt == nullptr || y_lo_h == nullptr) {
    return;
  }
  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const bool has_inj = (eff_inj > 0);
  const int  rg      = static_cast<int>(blockIdx.x);
  const int  sk      = static_cast<int>(blockIdx.y);
  if (sk < 0 || sk >= 16 || rg < 0 || rg >= static_cast<int>(gridDim.x)) return;
  const bool is_inj  = has_inj && (rg == 0);
  const int  dn_rg   = has_inj ? (rg - 1) : rg;
  if (has_inj && gridDim.x < 9u) return;
  if (!is_inj && (dn_rg < 0 || dn_rg >= 8)) return;
  if (is_inj && (eff_inj > 8 || (inj_qtype != GGML_BF16 && inj_qtype != GGML_F32))) return;

  alignas(4) __shared__ int s_last;
  __shared__ SplitkHcDownR32Smem<BM> sm;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool dn_a16  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 15u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  uint4 w_u4_0 = make_uint4(0u, 0u, 0u, 0u), w_u4_1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sp2_0 = 0u, sp2_1 = 0u;
  uint16_t sc_w_0 = 0u, sc_w_1 = 0u;
  uint4 inj_p0 = make_uint4(0u, 0u, 0u, 0u);
  const int r_base = dn_rg << 5;
  if (!is_inj) {
    const int col0 = (sk << 9) + (lane << 4);
    const uint8_t* rp0 = w_down_ptr + static_cast<size_t>(r_base + wid) * 8704u;
    const uint8_t* rp1 = rp0 + static_cast<size_t>(16) * 8704u;
    if (dn_a16) {
      w_u4_0 = ld_global_evict_first_u4(rp0 + col0, ef_pol);
      w_u4_1 = ld_global_evict_first_u4(rp1 + col0, ef_pol);
      if (lane < 8) {
        const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane << 1)) << 1);
        sp2_0 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + soff));
        sp2_1 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + soff));
      }
    } else {
      const uint8_t* bp0 = rp0 + col0;
      const uint8_t* bp1 = rp1 + col0;
      w_u4_0 = make_uint4(hc_ldg_u32_safe(bp0 + 0, false), hc_ldg_u32_safe(bp0 + 4, false),
                          hc_ldg_u32_safe(bp0 + 8, false), hc_ldg_u32_safe(bp0 + 12, false));
      w_u4_1 = make_uint4(hc_ldg_u32_safe(bp1 + 0, false), hc_ldg_u32_safe(bp1 + 4, false),
                          hc_ldg_u32_safe(bp1 + 8, false), hc_ldg_u32_safe(bp1 + 12, false));
      const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane >> 1)) << 1);
      sc_w_0 = dn_a2 ? ldg_cs_u16(rp0 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp0 + soff)) | (static_cast<uint32_t>(__ldg(rp0 + soff + 1)) << 8));
      sc_w_1 = dn_a2 ? ldg_cs_u16(rp1 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp1 + soff)) | (static_cast<uint32_t>(__ldg(rp1 + soff + 1)) << 8));
    }
  } else if (inj_a16 && wid < eff_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk << 6) + lane) : ((sk << 7) + lane);
    inj_p0 = ld_global_evict_first_u4(rp + (inj_j0 << 4), ef_pol);
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  if (is_inj) {
    float* __restrict__ y_inj_sk = y_tmp + 65536u;
    hc_down_inj_smem_sk16<BM, 8>(
        w_inj_ptr, inj_qtype, eff_inj, inj_rb, x_h, sm.s_x, rem, sk,
        tid, wid, lane, x_a16, inj_a16, inj_p0, ef_pol, y_inj_sk);
    __syncthreads();
    if (tid == 0) {
      uint32_t* cnt_p = d_cnt + (32u << 5);
      const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
      s_last = last;
      if (last) atomicExch(cnt_p, 0u);
    }
    __syncthreads();
    if (s_last) {
      hc_down_inj_reduce_sk16(rem, eff_inj, tid, y_inj_sk, y_inj, inv_hc);
      __syncthreads();
    }
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }

  hc_down_r32_b512_compute<BM>(
      w_down_ptr, x_h, rem, r_base, sk, tid, wid, lane, dn_a16, x_a16,
      w_u4_0, w_u4_1, sp2_0, sp2_1, sc_w_0, sc_w_1,
      sm.s_x, sm.aq(), sm.as(), sm.red(), y_tmp);

  __syncthreads();
  if (tid == 0) {
    uint32_t* cnt_p = d_cnt + (static_cast<size_t>(dn_rg) << 5);
    const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
    s_last = last;
    if (last) atomicExch(cnt_p, 0u);
  }
  __syncthreads();
  if (!s_last) {
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
    return;
  }
  float ex = 0.0f, tl = 0.0f;
  hc_down_r32_reduce_silu(rem, r_base, tid, y_tmp, y_lo_h, inv_hc, is_neutr, tbl, ex, tl);
  if constexpr (USE_PDL) {
    __syncthreads();
    strata_pdl_launch_dependents();
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
}

template <int BM, bool USE_TC = (BM > 1)>
struct SoaHcUpSmem {
  alignas(16) __half   s_lo_h[BM][264];   // BM=4: 2,112 B; BM=8: 4,224 B; BM=16: 8,448 B (bank-free!)
  alignas(16) uint8_t  s_aq[4][4][272];   // 4,352 B (bank-free LDS.U16!)
  alignas(16) uint16_t s_as[4][4][8];     //   256 B
  alignas(16) float    s_sig[BM][4][4];   // BM=4: 256 B; BM=8: 512 B; BM=16: 1,024 B
};                                        // Total: BM=4: 6,976 B; BM=8: 9,344 B; BM=16: 14,080 B (0 B spline SMEM!)

template <int BM>
struct SoaHcUpSmem<BM, false> {
  alignas(16) float4 s_lo_f4[8][9];           // 1,152 B (bank-free for k=0..7!)
  alignas(16) float  s_sig[BM][4][4];         //    64 B (at BM=1)
};

// Shared bit-exact 0.000000 KL 4-dim HC_UP Tensor Core + L1 tbl.direct sigmoid helper.
// Reused by legacy 4-dim k_m9_hc_up_q8p_soa_tc, D16 k_m9_hc_up_q8p_soa_tc, and
// 16-warp k_m9_hc_fused_down_up_q8p (s_w = stream-warp in 0..3).
template <int MAX_BAR_ID, int NTHR>
__device__ __forceinline__ void hc_bar_sync_imm(int bid) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  static_assert(MAX_BAR_ID >= 1 && MAX_BAR_ID <= 8, "MAX_BAR_ID must be in [1, 8]");
  static_assert(NTHR == 64 || NTHR == 128, "NTHR must be 64 or 128");
  if constexpr (NTHR == 128) {
    if (bid == 1) { asm volatile("bar.sync 1, 128;\n" ::: "memory"); return; }
    if constexpr (MAX_BAR_ID >= 2) { if (bid == 2) { asm volatile("bar.sync 2, 128;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 3) { if (bid == 3) { asm volatile("bar.sync 3, 128;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 4) { if (bid == 4) { asm volatile("bar.sync 4, 128;\n" ::: "memory"); return; } }
  } else {
    if (bid == 1) { asm volatile("bar.sync 1, 64;\n" ::: "memory"); return; }
    if constexpr (MAX_BAR_ID >= 2) { if (bid == 2) { asm volatile("bar.sync 2, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 3) { if (bid == 3) { asm volatile("bar.sync 3, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 4) { if (bid == 4) { asm volatile("bar.sync 4, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 5) { if (bid == 5) { asm volatile("bar.sync 5, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 6) { if (bid == 6) { asm volatile("bar.sync 6, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 7) { if (bid == 7) { asm volatile("bar.sync 7, 64;\n" ::: "memory"); return; } }
    if constexpr (MAX_BAR_ID >= 8) { if (bid == 8) { asm volatile("bar.sync 8, 64;\n" ::: "memory"); return; } }
  }
#else
  (void)bid;
  __syncthreads();
#endif
}

template <int BM, bool USE_BAR_SYNC = true, int MAX_BAR_ID = 8>
__device__ __forceinline__ void hc_up_mma_sig_4d(
    int32_t is_neutr, const FastSplineTables& tbl, int rem, int s_w, int lane,
    const __half (&s_lo_h)[BM][264],
    uint8_t (&s_aq)[4][4][272],
    const uint16_t (&s_as)[4][4][8],
    float (&s_sig)[BM][4][4],
    float& ex, float& tl,
    int bar_id_base = 0) {
  constexpr int NT = (BM + 7) >> 3;
  const int grp = lane >> 2;  // 0..7
  const int t4  = lane & 3;   // 0..3
  const bool row_v = (grp < 4);
  if constexpr (BM == 8) {
    static_assert(sizeof(s_aq) >= 8 * 2 * 32 * sizeof(float2),
                  "s_bd64 overlay must fit inside s_aq");
    const int s_lo = grp >> 2;
    const int d_b  = grp & 3;
    float bd_r[2][4];
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      const int kb = (s_w << 1) + bi;
      float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (kb << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_lo][d_b][off]));
        const uint32_t a1 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_lo | 2][d_b][off]));
        const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_lo][d_b][off + 8]));
        const uint32_t a3 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_lo | 2][d_b][off + 8]));
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_lo_h[grp][off]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_lo_h[grp][off + 8]);
        mma_m16n8k16_f16(bd0, bd1, bd2, bd3, a0, a1, a2, a3, b0, b1);
      }
      bd_r[bi][0] = bd0; bd_r[bi][1] = bd1; bd_r[bi][2] = bd2; bd_r[bi][3] = bd3;
    }
    if constexpr (USE_BAR_SYNC) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      hc_bar_sync_imm<MAX_BAR_ID, 128>(bar_id_base + 1);
#else
      __syncthreads();
#endif
    } else {
      __syncthreads();
    }

    float2* const s_bd = reinterpret_cast<float2*>(&s_aq[0][0][0]);
    #pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      const int kb = (s_w << 1) + bi;
      s_bd[(kb << 6) + lane]      = make_float2(bd_r[bi][0], bd_r[bi][1]);
      s_bd[(kb << 6) + 32 + lane] = make_float2(bd_r[bi][2], bd_r[bi][3]);
    }
    if constexpr (USE_BAR_SYNC) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
      hc_bar_sync_imm<MAX_BAR_ID, 128>(bar_id_base + 1);
#else
      __syncthreads();
#endif
    } else {
      __syncthreads();
    }

    const int s_id         = s_w;
    const int s_hi         = s_id >> 1;
    const int s_id_lo      = s_id & 1;
    const int d_out        = (lane >> 2) & 3;
    const int t_odd        = lane >> 4;
    const int tok          = (t4 << 1) | t_odd;
    const int src_lane     = (s_id_lo << 4) | (lane & 15);
    const float* const bd_f = reinterpret_cast<const float*>(s_bd);
    const int bd_lane_base = (s_hi << 6) + (src_lane << 1) + t_odd;
    float acc = 0.0f;
    #pragma unroll
    for (int kb = 0; kb < 8; ++kb) {
      const float d_sc = fp16_bits_to_fp32(s_as[s_id][d_out][kb]);
      const float bd   = bd_f[(kb << 7) + bd_lane_base];
      acc = fmaf(bd, d_sc, acc);
    }
    const bool v_tok = (tok < rem);
    float g = 0.0f, g_unused = 0.0f;
    hc_eval_sigmoid_pair_exact(is_neutr, tbl, v_tok, acc, false, 0.0f, g, g_unused, &ex, &tl);
    if (v_tok) s_sig[tok][s_id ^ (tok >> 1)][d_out] = g;
  } else if constexpr (NT == 1) {
    const int x_tok = (grp < BM) ? grp : 0;
    float acc0 = 0.0f, acc1 = 0.0f;

    #pragma unroll 2
    for (int kb = 0; kb < 8; ++kb) {
      const float d_sc = row_v ? fp16_bits_to_fp32(s_as[s_w][grp][kb]) : 0.0f;
      float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (kb << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_w][grp][off])) : 0u;
        const uint32_t a2 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_w][grp][off + 8])) : 0u;
        const uint32_t b0 = (grp < BM) ? *reinterpret_cast<const uint32_t*>(&s_lo_h[x_tok][off])     : 0u;
        const uint32_t b1 = (grp < BM) ? *reinterpret_cast<const uint32_t*>(&s_lo_h[x_tok][off + 8]) : 0u;
        mma_m16n8k16_f16(bd0, bd1, bd2, bd3, a0, 0u, a2, 0u, b0, b1);
      }
      acc0 = fmaf(bd0, d_sc, acc0);
      acc1 = fmaf(bd1, d_sc, acc1);
    }

    if (row_v) {
      const int tok0 = t4 << 1;
      const int tok1 = tok0 + 1;
      float g0 = 0.0f, g1 = 0.0f;
      hc_eval_sigmoid_pair_exact(is_neutr, tbl, tok0 < rem, acc0, tok1 < rem, acc1, g0, g1, &ex, &tl);
      if (tok0 < rem) s_sig[tok0][s_w][grp] = g0;
      if (tok1 < rem) s_sig[tok1][s_w][grp] = g1;
    }
  } else if constexpr (BM == 16) {
    static_assert(sizeof(s_aq[0]) * 2 >= 4 * 16 * 4 * sizeof(float2),
                  "s_bd overlay must fit inside 2 streams of s_aq");
    const int s_pair = s_w & 1;
    const int k_half = s_w >> 1;
    const int b_s    = (s_pair << 1) + (grp >> 2);
    const int b_d    = grp & 3;
    const int tok0   = grp;
    const int tok1   = grp + 8;
    float2* const s_bd = reinterpret_cast<float2*>(&s_aq[s_pair << 1][0][0]);

    if (k_half == 0) {
      const int s_c  = (s_pair << 1) + (t4 >> 1);
      const int d_c0 = (t4 & 1) << 1;
      const int d_c1 = d_c0 | 1;
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

      #pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        const float d_sc0 = fp16_bits_to_fp32(s_as[s_c][d_c0][kb]);
        const float d_sc1 = fp16_bits_to_fp32(s_as[s_c][d_c1][kb]);
        float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = (kb << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok0][off]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok1][off]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok0][off + 8]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok1][off + 8]);
          const uint32_t b0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[b_s][b_d][off]));
          const uint32_t b1 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[b_s][b_d][off + 8]));
          mma_m16n8k16_f16(bd0, bd1, bd2, bd3, a0, a1, a2, a3, b0, b1);
        }
        acc0 = fmaf(bd0, d_sc0, acc0);
        acc1 = fmaf(bd1, d_sc1, acc1);
        acc2 = fmaf(bd2, d_sc0, acc2);
        acc3 = fmaf(bd3, d_sc1, acc3);
      }

      if constexpr (USE_BAR_SYNC) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int bid = bar_id_base + 1 + s_pair;
        hc_bar_sync_imm<MAX_BAR_ID, 64>(bid);
        hc_bar_sync_imm<MAX_BAR_ID, 64>(bid);
#else
        __syncthreads();
        __syncthreads();
#endif
      } else {
        __syncthreads();
        __syncthreads();
      }

      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const int kb = 4 + bi;
        const float d_sc0 = fp16_bits_to_fp32(s_as[s_c][d_c0][kb]);
        const float d_sc1 = fp16_bits_to_fp32(s_as[s_c][d_c1][kb]);
        const float2 bd01 = s_bd[(bi << 6) + (tok0 << 2) + t4];
        const float2 bd23 = s_bd[(bi << 6) + (tok1 << 2) + t4];
        acc0 = fmaf(bd01.x, d_sc0, acc0);
        acc1 = fmaf(bd01.y, d_sc1, acc1);
        acc2 = fmaf(bd23.x, d_sc0, acc2);
        acc3 = fmaf(bd23.y, d_sc1, acc3);
      }

      const bool v0 = (tok0 < rem);
      const bool v1 = (tok1 < rem);
      float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
      hc_eval_sigmoid_4_exact(is_neutr, tbl, v0, acc0, v0, acc1, v1, acc2, v1, acc3, g0, g1, g2, g3, &ex, &tl);
      if (v0) *reinterpret_cast<float2*>(&s_sig[tok0][s_c ^ (tok0 & 3)][d_c0]) = make_float2(g0, g1);
      if (v1) *reinterpret_cast<float2*>(&s_sig[tok1][s_c ^ (tok1 & 3)][d_c0]) = make_float2(g2, g3);
    } else {
      float bd_hi0[4], bd_hi1[4], bd_hi2[4], bd_hi3[4];
      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        const int kb = 4 + bi;
        float bd0 = 0.0f, bd1 = 0.0f, bd2 = 0.0f, bd3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int off = (kb << 5) + (h << 4) + (t4 << 1);
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok0][off]);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok1][off]);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok0][off + 8]);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_lo_h[tok1][off + 8]);
          const uint32_t b0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[b_s][b_d][off]));
          const uint32_t b1 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[b_s][b_d][off + 8]));
          mma_m16n8k16_f16(bd0, bd1, bd2, bd3, a0, a1, a2, a3, b0, b1);
        }
        bd_hi0[bi] = bd0; bd_hi1[bi] = bd1; bd_hi2[bi] = bd2; bd_hi3[bi] = bd3;
      }

      if constexpr (USE_BAR_SYNC) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        hc_bar_sync_imm<MAX_BAR_ID, 64>(bar_id_base + 1 + s_pair);
#else
        __syncthreads();
#endif
      } else {
        __syncthreads();
      }

      #pragma unroll
      for (int bi = 0; bi < 4; ++bi) {
        s_bd[(bi << 6) + (tok0 << 2) + t4] = make_float2(bd_hi0[bi], bd_hi1[bi]);
        s_bd[(bi << 6) + (tok1 << 2) + t4] = make_float2(bd_hi2[bi], bd_hi3[bi]);
      }

      if constexpr (USE_BAR_SYNC) {
#if !defined(STRATA_HIP_AMD) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        hc_bar_sync_imm<MAX_BAR_ID, 64>(bar_id_base + 1 + s_pair);
#else
        __syncthreads();
#endif
      } else {
        __syncthreads();
      }
    }
  } else {
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    #pragma unroll 4
    for (int kb = 0; kb < 8; ++kb) {
      const float d_sc = row_v ? fp16_bits_to_fp32(s_as[s_w][grp][kb]) : 0.0f;
      float bd0[NT], bd1[NT];
      #pragma unroll
      for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; }
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int off = (kb << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_w][grp][off])) : 0u;
        const uint32_t a2 = row_v ? hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[s_w][grp][off + 8])) : 0u;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          if ((t << 3) < rem) {
            const int bt = (t << 3) + grp;
            const bool bt_v = (bt < BM);
            const int bt_s = bt_v ? bt : 0;
            const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_lo_h[bt_s][off])     : 0u;
            const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_lo_h[bt_s][off + 8]) : 0u;
            float d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(bd0[t], bd1[t], d2, d3, a0, 0u, a2, 0u, b0, b1);
          }
        }
      }
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          acc0[t] = fmaf(bd0[t], d_sc, acc0[t]);
          acc1[t] = fmaf(bd1[t], d_sc, acc1[t]);
        }
      }
    }

    if (row_v) {
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          float g0 = 0.0f, g1 = 0.0f;
          hc_eval_sigmoid_pair_exact(is_neutr, tbl, tok0 < rem, acc0[t], tok1 < rem, acc1[t], g0, g1, &ex, &tl);
          if (tok0 < rem) s_sig[tok0][s_w][grp] = g0;
          if (tok1 < rem) s_sig[tok1][s_w][grp] = g1;
        }
      }
    }
  }
}

template <int BM, bool X_F16, bool USE_PDL = true, bool WRITE_F32 = true>
__global__ __launch_bounds__(128, (BM == 1 || BM == 8) ? 6 : ((BM < 8) ? 5 : 4))
void k_m9_hc_up_q8p_soa_tc(
    const uint8_t* __restrict__ w_up_q,
    const uint16_t* __restrict__ w_up_sc,
    int32_t hidden, int32_t M,
    const void* __restrict__ hc_lo_ptr,
    const void* __restrict__ xn_ptr,
    float* __restrict__ mixed_f32,
    __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM >= 1 && BM <= 16, "k_m9_hc_up_q8p_soa_tc supports BM in 1..16");
  constexpr int NT = (BM + 7) >> 3;
  // V15 D16 mode: disjoint gridDim.x == (hidden + 15) >> 4 (BM >= 2, hidden >= 16) runs 16 dims/CTA
  // (128 CTAs for H=2048); legacy gridDim.x == (hidden + 3) >> 2 (incl. BM==1 at flash.cu:17930) runs 4 dims/CTA.
  const bool use_d16 = (BM >= 2) && (hidden >= 16) &&
                       (gridDim.x == static_cast<uint32_t>((hidden + 15) >> 4));
  const int i0 = use_d16 ? (static_cast<int>(blockIdx.x) << 4)
                         : (static_cast<int>(blockIdx.x) << 2);
  if (i0 >= hidden || M <= 0) return;

  __shared__ SoaHcUpSmem<BM> sm;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;   // 0..3 = stream s_id
  const int lane   = tid & 31;
  const int r      = lane >> 3;  // 0..3 = dim within 4-dim tile
  const int k      = lane & 7;   // 0..7 = Q8_P block
  const int rem    = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const bool q_a32  = ((reinterpret_cast<uintptr_t>(w_up_q) & 31u) == 0u);
  const bool sc_a16 = ((reinterpret_cast<uintptr_t>(w_up_sc) & 15u) == 0u);
  const bool lo_a16 = ((reinterpret_cast<uintptr_t>(hc_lo_ptr) & 15u) == 0u);

  // 1 coalesced v8.b32 (32 B/lane = 1024 B/warp = 4 exact 256 B rows) + 1 coalesced uint4 scale load (64 B/warp)
  // issued AHEAD of strata_pdl_wait()!
  const int d_clamped = min(i0 + r, hidden - 1);
  const size_t row_base = static_cast<size_t>(wid * hidden + d_clamped);
  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
  if (q_a32) {
    ld_global_evict_first_256b(w_up_q + (row_base << 8) + (k << 5), qa, qb);
  } else {
    const uint8_t* bp = w_up_q + (row_base << 8) + (k << 5);
    qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                    hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
    qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                    hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
  }
  uint4 sc_u4 = make_uint4(0u, 0u, 0u, 0u);
  if (lane < 4) {
    const size_t srow = static_cast<size_t>(wid * hidden + min(i0 + lane, hidden - 1));
    if (sc_a16) {
      sc_u4 = ld_global_evict_first_u4(w_up_sc + (srow << 3), ef_pol);
    } else {
      const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_up_sc + (srow << 3));
      sc_u4 = make_uint4(hc_ldg_u32_safe(sp + 0, false), hc_ldg_u32_safe(sp + 4, false),
                         hc_ldg_u32_safe(sp + 8, false), hc_ldg_u32_safe(sp + 12, false));
    }
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  float ex = 0.0f, tl = 0.0f;
  const bool ep_full4  = (i0 + 4 <= hidden);
  const bool ep_xn_a8  = ((reinterpret_cast<uintptr_t>(xn_ptr) & 7u) == 0u) && ((hidden & 3) == 0);
  const bool ep_xn_a16 = ((reinterpret_cast<uintptr_t>(xn_ptr) & 15u) == 0u) && ((hidden & 3) == 0);
  uint2  xn_u2 = make_uint2(0u, 0u);
  float4 xn_f4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  if constexpr (BM == 1) {
    // M=1 path: skip mma and 13.5 KiB spline table; direct float4 dot with v8.b32 SoA loads!
    if constexpr (X_F16) {
      if (tid < 32) {
        const __half* lo_h = reinterpret_cast<const __half*>(hc_lo_ptr) + (tid << 3);
        float4 f0, f1;
        if (lo_a16) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(lo_h));
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
          const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
          const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
          f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
          f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
        } else {
          f0 = make_float4(__half2float(__ldg(lo_h + 0)), __half2float(__ldg(lo_h + 1)),
                           __half2float(__ldg(lo_h + 2)), __half2float(__ldg(lo_h + 3)));
          f1 = make_float4(__half2float(__ldg(lo_h + 4)), __half2float(__ldg(lo_h + 5)),
                           __half2float(__ldg(lo_h + 6)), __half2float(__ldg(lo_h + 7)));
        }
        const int kb = tid >> 2;
        const int c2 = (tid & 3) << 1;
        sm.s_lo_f4[kb][c2 + 0] = f0;
        sm.s_lo_f4[kb][c2 + 1] = f1;
      }
    } else {
      if (tid < 64) {
        const float* lo_f = reinterpret_cast<const float*>(hc_lo_ptr) + (tid << 2);
        const float4 fv = lo_a16
            ? __ldg(reinterpret_cast<const float4*>(lo_f))
            : make_float4(__ldg(lo_f + 0), __ldg(lo_f + 1), __ldg(lo_f + 2), __ldg(lo_f + 3));
        sm.s_lo_f4[tid >> 3][tid & 7] = fv;
      }
    }
    __syncthreads();

    auto dot4 = [](uint32_t w, float4 a, float s) -> float {
      const float4 wf = hc_i8x4_to_f4(w);
      return fmaf(wf.x, a.x, fmaf(wf.y, a.y, fmaf(wf.z, a.z, fmaf(wf.w, a.w, s))));
    };
    float s = 0.0f;
    s = dot4(qa.x, sm.s_lo_f4[k][0], s);
    s = dot4(qa.y, sm.s_lo_f4[k][1], s);
    s = dot4(qa.z, sm.s_lo_f4[k][2], s);
    s = dot4(qa.w, sm.s_lo_f4[k][3], s);
    s = dot4(qb.x, sm.s_lo_f4[k][4], s);
    s = dot4(qb.y, sm.s_lo_f4[k][5], s);
    s = dot4(qb.z, sm.s_lo_f4[k][6], s);
    s = dot4(qb.w, sm.s_lo_f4[k][7], s);

    const uint32_t sx = __shfl_sync(0xFFFFFFFFu, sc_u4.x, r);
    const uint32_t sy = __shfl_sync(0xFFFFFFFFu, sc_u4.y, r);
    const uint32_t sz = __shfl_sync(0xFFFFFFFFu, sc_u4.z, r);
    const uint32_t sw = __shfl_sync(0xFFFFFFFFu, sc_u4.w, r);
    const uint32_t wv = (k < 4) ? ((k < 2) ? sx : sy) : ((k < 6) ? sz : sw);
    const float d_sc = fp16_bits_to_fp32(static_cast<uint16_t>((wv >> ((k & 1) << 4)) & 0xFFFFu));
    float p = s * d_sc;
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    if (k == 0) {
      sm.s_sig[0][wid][r] = eval_sigmoid(is_neutr, tbl, p, &ex, &tl);
    }
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
  } else {
    // M=2..8 path: mma.sync.aligned.m16n8k16.f16 with lossless int8->FP16 + FP32 scale outside mma,
    // followed by 0-ULP L1-cached tbl.direct hc_eval_sigmoid_pair_exact (0 B spline SMEM!).
    const int c8 = tid & 31;
    const int m_init = tid >> 5;
    #pragma unroll
    for (int m = m_init; m < BM; m += 4) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < rem) {
        if constexpr (X_F16) {
          const __half* lp = reinterpret_cast<const __half*>(hc_lo_ptr) + static_cast<size_t>(m) * 256 + (c8 << 3);
          if (lo_a16) {
            v = __ldg(reinterpret_cast<const uint4*>(lp));
          } else {
            const __half2 h01 = __halves2half2(__ldg(lp + 0), __ldg(lp + 1));
            const __half2 h23 = __halves2half2(__ldg(lp + 2), __ldg(lp + 3));
            const __half2 h45 = __halves2half2(__ldg(lp + 4), __ldg(lp + 5));
            const __half2 h67 = __halves2half2(__ldg(lp + 6), __ldg(lp + 7));
            v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23),
                           *reinterpret_cast<const uint32_t*>(&h45),
                           *reinterpret_cast<const uint32_t*>(&h67));
          }
        } else {
          const float* lp = reinterpret_cast<const float*>(hc_lo_ptr) + static_cast<size_t>(m) * 256 + (c8 << 3);
          float4 f0, f1;
          if (lo_a16) {
            f0 = __ldg(reinterpret_cast<const float4*>(lp));
            f1 = __ldg(reinterpret_cast<const float4*>(lp + 4));
          } else {
            f0 = make_float4(__ldg(lp + 0), __ldg(lp + 1), __ldg(lp + 2), __ldg(lp + 3));
            f1 = make_float4(__ldg(lp + 4), __ldg(lp + 5), __ldg(lp + 6), __ldg(lp + 7));
          }
          const __half2 h01 = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
          const __half2 h23 = __floats2half2_rn(fminf(fmaxf(f0.z, -65000.0f), 65000.0f), fminf(fmaxf(f0.w, -65000.0f), 65000.0f));
          const __half2 h45 = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
          const __half2 h67 = __floats2half2_rn(fminf(fmaxf(f1.z, -65000.0f), 65000.0f), fminf(fmaxf(f1.w, -65000.0f), 65000.0f));
          v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23),
                         *reinterpret_cast<const uint32_t*>(&h45),
                         *reinterpret_cast<const uint32_t*>(&h67));
        }
      }
      *reinterpret_cast<uint4*>(&sm.s_lo_h[m][c8 << 3]) = v;
    }

    if (use_d16) {
      // V15 D16 path: 16 dims/CTA (128 CTAs for H=2048), reuses s_lo_h[BM][264] 4x across dt=0..3
      // (4x less s_lo_h L2!), pipelines dt+1 weight/scale prefetch during dt MMA, loads/stores
      // contiguous 32 B exact L2 sectors on xn_ptr / mixed_h (kills 4x sector overfetch & RMW).
      const bool ep_warp_active  = (BM == 16) ? (wid >= 2) : ((BM == 8) ? (wid == 2) : true);
      constexpr int EP_LANES     = (BM == 8 || BM == 16) ? 32 : ((NT == 1 && BM <= 8) ? 8 : 16);
      constexpr int TOK_SHIFT    = (NT == 1 && BM <= 8) ? 1 : 2;
      constexpr uint32_t EP_MASK = (BM == 8 || BM == 16) ? 0xFFFFFFFFu : ((NT == 1 && BM <= 8) ? 0x000000FFu : 0x0000FFFFu);
      const bool ep_full16 = (i0 + 16 <= hidden);
      const bool ep_xn16_ok = ((reinterpret_cast<uintptr_t>(xn_ptr) & 15u) == 0u) && ((hidden & 7) == 0);
      const bool ep_mh16_ok = (mixed_h != nullptr) && ((reinterpret_cast<uintptr_t>(mixed_h) & 15u) == 0u) && ((hidden & 7) == 0);
      const bool ep_mf_a16  = ((reinterpret_cast<uintptr_t>(mixed_f32) & 15u) == 0u) && ((hidden & 3) == 0);
      const bool ep_mh_a8   = ((reinterpret_cast<uintptr_t>(mixed_h) & 7u) == 0u) && ((hidden & 3) == 0);
      const int ep_tok      = (BM == 8 || BM == 16) ? (((wid - 2) << 3) + (lane >> 2)) : ((wid << TOK_SHIFT) + (lane >> 2));
      const int ep_s        = lane & 3;
      const bool ep_active  = ep_warp_active && (lane < EP_LANES) && (ep_tok < rem);
      const size_t hc_dim   = static_cast<size_t>(4) * hidden;

      uint4 xn_u4_0 = make_uint4(0u, 0u, 0u, 0u);
      uint4 xn_u4_1 = make_uint4(0u, 0u, 0u, 0u);
      uint2 mh[4];
      if constexpr (X_F16) {
        if (ep_active && ep_full16 && ep_xn16_ok) {
          const __half* xp = reinterpret_cast<const __half*>(xn_ptr)
              + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + i0;
          xn_u4_0 = __ldg(reinterpret_cast<const uint4*>(xp));
          xn_u4_1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
        }
      }

      #pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][k << 5])        = qa;
        *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][(k << 5) | 16]) = qb;
        if (lane < 4) *reinterpret_cast<uint4*>(&sm.s_as[wid][lane][0]) = sc_u4;
        if (dt + 1 < 4) {
          const int dn = i0 + ((dt + 1) << 2);
          const int dc = min(dn + r, hidden - 1);
          const size_t rb_n = static_cast<size_t>(wid * hidden + dc);
          if (q_a32) {
            ld_global_evict_first_256b(w_up_q + (rb_n << 8) + (k << 5), qa, qb);
          } else {
            const uint8_t* bp = w_up_q + (rb_n << 8) + (k << 5);
            qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                            hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
            qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                            hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
          }
          if (lane < 4) {
            const size_t sr_n = static_cast<size_t>(wid * hidden + min(dn + lane, hidden - 1));
            if (sc_a16) {
              sc_u4 = ld_global_evict_first_u4(w_up_sc + (sr_n << 3), ef_pol);
            } else {
              const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_up_sc + (sr_n << 3));
              sc_u4 = make_uint4(hc_ldg_u32_safe(sp + 0, false), hc_ldg_u32_safe(sp + 4, false),
                                 hc_ldg_u32_safe(sp + 8, false), hc_ldg_u32_safe(sp + 12, false));
            }
          }
        }
        // Ensures s_aq/s_as(dt) are visible AND ep_warp finished reading s_sig(dt-1).
        __syncthreads();
        hc_up_mma_sig_4d<BM, true, (BM == 8) ? 1 : 2>(is_neutr, tbl, rem, wid, lane, sm.s_lo_h, sm.s_aq, sm.s_as, sm.s_sig, ex, tl);
        __syncthreads();
        if (dt == 3) {
          if constexpr (USE_PDL) strata_pdl_launch_dependents();
        }
        const int d0 = i0 + (dt << 2);
        if (ep_warp_active && lane < EP_LANES && d0 < hidden) {
          const bool full4 = (d0 + 4 <= hidden);
          float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
          if (ep_active) {
            float g0, g1, g2, g3;
            if constexpr (BM == 16) {
              const float4 gv = *reinterpret_cast<const float4*>(&sm.s_sig[ep_tok][ep_s ^ (ep_tok & 3)][0]);
              g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
            } else if constexpr (BM == 8) {
              const float4 gv = *reinterpret_cast<const float4*>(&sm.s_sig[ep_tok][ep_s ^ (ep_tok >> 1)][0]);
              g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
            } else {
              g0 = sm.s_sig[ep_tok][ep_s][0];
              g1 = sm.s_sig[ep_tok][ep_s][1];
              g2 = sm.s_sig[ep_tok][ep_s][2];
              g3 = sm.s_sig[ep_tok][ep_s][3];
            }
            if constexpr (X_F16) {
              if (ep_full16 && ep_xn16_ok) {
                const uint2 u = (dt == 0) ? make_uint2(xn_u4_0.x, xn_u4_0.y)
                              : (dt == 1) ? make_uint2(xn_u4_0.z, xn_u4_0.w)
                              : (dt == 2) ? make_uint2(xn_u4_1.x, xn_u4_1.y)
                                          : make_uint2(xn_u4_1.z, xn_u4_1.w);
                const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
              } else if (full4 && ep_xn_a8) {
                const uint2 u = __ldg(reinterpret_cast<const uint2*>(
                    reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0));
                const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
                const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
              } else {
                const __half* xp = reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0;
                if (d0 + 0 < hidden) v0 = __half2float(__ldg(xp + 0)) * g0;
                if (d0 + 1 < hidden) v1 = __half2float(__ldg(xp + 1)) * g1;
                if (d0 + 2 < hidden) v2 = __half2float(__ldg(xp + 2)) * g2;
                if (d0 + 3 < hidden) v3 = __half2float(__ldg(xp + 3)) * g3;
              }
            } else {
              if (full4 && ep_xn_a16) {
                const float4 f = __ldg(reinterpret_cast<const float4*>(
                    reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0));
                v0 = f.x * g0; v1 = f.y * g1; v2 = f.z * g2; v3 = f.w * g3;
              } else {
                const float* xp = reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0;
                if (d0 + 0 < hidden) v0 = __ldg(xp + 0) * g0;
                if (d0 + 1 < hidden) v1 = __ldg(xp + 1) * g1;
                if (d0 + 2 < hidden) v2 = __ldg(xp + 2) * g2;
                if (d0 + 3 < hidden) v3 = __ldg(xp + 3) * g3;
              }
            }
          }
          v0 += __shfl_xor_sync(EP_MASK, v0, 2); v0 += __shfl_xor_sync(EP_MASK, v0, 1);
          v1 += __shfl_xor_sync(EP_MASK, v1, 2); v1 += __shfl_xor_sync(EP_MASK, v1, 1);
          v2 += __shfl_xor_sync(EP_MASK, v2, 2); v2 += __shfl_xor_sync(EP_MASK, v2, 1);
          v3 += __shfl_xor_sync(EP_MASK, v3, 2); v3 += __shfl_xor_sync(EP_MASK, v3, 1);
          if (ep_active && ep_s == 0) {
            const float o0 = v0 * 0.25f, o1 = v1 * 0.25f, o2 = v2 * 0.25f, o3 = v3 * 0.25f;
            const size_t oidx = static_cast<size_t>(ep_tok) * hidden + d0;
            if constexpr (WRITE_F32) {
              if (mixed_f32) {
                if (full4 && ep_mf_a16) {
                  *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o0, o1, o2, o3);
                } else {
                  if (d0 + 0 < hidden) mixed_f32[oidx + 0] = o0;
                  if (d0 + 1 < hidden) mixed_f32[oidx + 1] = o1;
                  if (d0 + 2 < hidden) mixed_f32[oidx + 2] = o2;
                  if (d0 + 3 < hidden) mixed_f32[oidx + 3] = o3;
                }
              }
            }
            if (mixed_h) {
              const float c0 = fminf(fmaxf(o0, -65000.0f), 65000.0f);
              const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
              const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
              const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
              if (ep_full16 && ep_mh16_ok && X_F16) {
                const __half2 h01 = __floats2half2_rn(c0, c1);
                const __half2 h23 = __floats2half2_rn(c2, c3);
                mh[dt] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                    *reinterpret_cast<const uint32_t*>(&h23));
              } else if (full4 && ep_mh_a8) {
                const __half2 h01 = __floats2half2_rn(c0, c1);
                const __half2 h23 = __floats2half2_rn(c2, c3);
                *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23));
              } else {
                if (d0 + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
                if (d0 + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
                if (d0 + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
                if (d0 + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
              }
            }
          }
        }
      }
      if constexpr (X_F16) {
        if (ep_active && ep_s == 0 && ep_full16 && ep_mh16_ok) {
          uint4* out4 = reinterpret_cast<uint4*>(mixed_h + static_cast<size_t>(ep_tok) * hidden + i0);
          out4[0] = make_uint4(mh[0].x, mh[0].y, mh[1].x, mh[1].y);
          out4[1] = make_uint4(mh[2].x, mh[2].y, mh[3].x, mh[3].y);
        }
      }
      if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
      return;
    }

    *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][k << 5])        = qa;
    *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][(k << 5) | 16]) = qb;
    if (lane < 4) *reinterpret_cast<uint4*>(&sm.s_as[wid][lane][0]) = sc_u4;
    if constexpr (BM == 8 || BM == 16) {
      // v14.1/v14.2: overlap xn_ptr global load on epilogue warp(s) (BM==16: wid>=2; BM==8: wid==2)
      // with MMA + sigmoid + barriers.
      const bool pre_warp = (BM == 16) ? (wid >= 2) : (wid == 2);
      if (pre_warp && ep_full4) {
        const int ep_tok = ((wid - 2) << 3) + (lane >> 2);
        const int ep_s   = lane & 3;
        if (ep_tok < rem) {
          const size_t hc_dim = static_cast<size_t>(4) * hidden;
          if constexpr (X_F16) {
            if (ep_xn_a8) {
              const __half* xp = reinterpret_cast<const __half*>(xn_ptr)
                  + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + i0;
              xn_u2 = __ldg(reinterpret_cast<const uint2*>(xp));
            }
          } else {
            if (ep_xn_a16) {
              const float* xp = reinterpret_cast<const float*>(xn_ptr)
                  + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + i0;
              xn_f4 = __ldg(reinterpret_cast<const float4*>(xp));
            }
          }
        }
      }
    }
    __syncthreads();

    hc_up_mma_sig_4d<BM, true, (BM == 8) ? 1 : 2>(is_neutr, tbl, rem, wid, lane, sm.s_lo_h, sm.s_aq, sm.s_as, sm.s_sig, ex, tl);
    __syncthreads();
    if constexpr (USE_PDL) strata_pdl_launch_dependents();
  }

  // v14.1/v14.2: BM==16 uses full 32-lane epilogue on wid >= 2; BM==8 uses full 32-lane epilogue
  // on wid == 2 (0 idle lanes, conflict-free LDS.128, preloaded xn_ptr); other BMs unchanged.
  const bool ep_warp_active  = (BM == 16) ? (wid >= 2) : ((BM == 8) ? (wid == 2) : true);
  constexpr int EP_LANES     = (BM == 8 || BM == 16) ? 32 : ((NT == 1 && BM <= 8) ? 8 : 16);
  constexpr int TOK_SHIFT    = (NT == 1 && BM <= 8) ? 1 : 2;
  constexpr uint32_t EP_MASK = (BM == 8 || BM == 16) ? 0xFFFFFFFFu : ((NT == 1 && BM <= 8) ? 0x000000FFu : 0x0000FFFFu);
  if (ep_warp_active && lane < EP_LANES) {
    const int tok     = (BM == 8 || BM == 16) ? (((wid - 2) << 3) + (lane >> 2)) : ((wid << TOK_SHIFT) + (lane >> 2));
    const int s       = lane & 3;
    const bool active = (tok < rem);
    const bool full4  = ep_full4;
    const size_t hc_dim = static_cast<size_t>(4) * hidden;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
      float g0, g1, g2, g3;
      if constexpr (BM == 16) {
        const float4 gv = *reinterpret_cast<const float4*>(&sm.s_sig[tok][s ^ (tok & 3)][0]);
        g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
      } else if constexpr (BM == 8) {
        const float4 gv = *reinterpret_cast<const float4*>(&sm.s_sig[tok][s ^ (tok >> 1)][0]);
        g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
      } else {
        g0 = sm.s_sig[tok][s][0];
        g1 = sm.s_sig[tok][s][1];
        g2 = sm.s_sig[tok][s][2];
        g3 = sm.s_sig[tok][s][3];
      }
      if constexpr (X_F16) {
        if (full4 && ep_xn_a8) {
          uint2 u;
          if constexpr (BM == 8 || BM == 16) {
            u = xn_u2;
          } else {
            u = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0));
          }
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
        } else {
          const __half* xp = reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0;
          if (i0 + 0 < hidden) v0 = __half2float(__ldg(xp + 0)) * g0;
          if (i0 + 1 < hidden) v1 = __half2float(__ldg(xp + 1)) * g1;
          if (i0 + 2 < hidden) v2 = __half2float(__ldg(xp + 2)) * g2;
          if (i0 + 3 < hidden) v3 = __half2float(__ldg(xp + 3)) * g3;
        }
      } else {
        if (full4 && ep_xn_a16) {
          float4 f;
          if constexpr (BM == 8 || BM == 16) {
            f = xn_f4;
          } else {
            f = __ldg(reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0));
          }
          v0 = f.x * g0; v1 = f.y * g1; v2 = f.z * g2; v3 = f.w * g3;
        } else {
          const float* xp = reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0;
          if (i0 + 0 < hidden) v0 = __ldg(xp + 0) * g0;
          if (i0 + 1 < hidden) v1 = __ldg(xp + 1) * g1;
          if (i0 + 2 < hidden) v2 = __ldg(xp + 2) * g2;
          if (i0 + 3 < hidden) v3 = __ldg(xp + 3) * g3;
        }
      }
    }
    v0 += __shfl_xor_sync(EP_MASK, v0, 2); v0 += __shfl_xor_sync(EP_MASK, v0, 1);
    v1 += __shfl_xor_sync(EP_MASK, v1, 2); v1 += __shfl_xor_sync(EP_MASK, v1, 1);
    v2 += __shfl_xor_sync(EP_MASK, v2, 2); v2 += __shfl_xor_sync(EP_MASK, v2, 1);
    v3 += __shfl_xor_sync(EP_MASK, v3, 2); v3 += __shfl_xor_sync(EP_MASK, v3, 1);
    if (active && s == 0) {
      const float o0 = v0 * 0.25f, o1 = v1 * 0.25f, o2 = v2 * 0.25f, o3 = v3 * 0.25f;
      const size_t oidx = static_cast<size_t>(tok) * hidden + i0;
      if constexpr (WRITE_F32) {
        if (mixed_f32) {
          const bool mf_a16 = ((reinterpret_cast<uintptr_t>(mixed_f32) & 15u) == 0u) && ((hidden & 3) == 0);
          if (full4 && mf_a16) {
            *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o0, o1, o2, o3);
          } else {
            if (i0 + 0 < hidden) mixed_f32[oidx + 0] = o0;
            if (i0 + 1 < hidden) mixed_f32[oidx + 1] = o1;
            if (i0 + 2 < hidden) mixed_f32[oidx + 2] = o2;
            if (i0 + 3 < hidden) mixed_f32[oidx + 3] = o3;
          }
        }
      }
      if (mixed_h) {
        const float c0 = fminf(fmaxf(o0, -65000.0f), 65000.0f);
        const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
        const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
        const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
        const bool mh_a8 = ((reinterpret_cast<uintptr_t>(mixed_h) & 7u) == 0u) && ((hidden & 3) == 0);
        if (full4 && mh_a8) {
          const __half2 h01 = __floats2half2_rn(c0, c1);
          const __half2 h23 = __floats2half2_rn(c2, c3);
          *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23));
        } else {
          if (i0 + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
          if (i0 + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
          if (i0 + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
          if (i0 + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
        }
      }
    }
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// =============================================================================
// V15 4) Single-Grid Fused R_CTA=32 HC_DOWN (+ w_inj) + D16 HC_UP
//   - grid = 144 CTAs (has_inj) or 128 CTAs (!has_inj) <= 170 SMs on RTX 5090
//   - block = 512 (16 warps, 1 CTA/SM, 128 regs/thr budget)
//   - CUDA-Graph-safe, NO cudaLaunchCooperativeKernel: occupancy-checked
//     per-dn_rg monotonic release flags on d_cnt[(16..23)<<5] (no bar[0] atomic).
//   - V15.4: is_inj skips bar release (y_inj is read by end-of-layer hc_combine, never the
//     immediately next PDL dependent); direct 1-__ldg SiLU; named per-pair bar.sync 1..8, 64;
//     STRATA_HC_FUSE_WUP_POS=0|1 toggles Phase-2 w_up/sc/xn prefetch before/after bar_rg wait.
//   - Phase 1: bx=0..15 run single-pass s_x-staged w_inj (when has_inj);
//              128 down CTAs run full 16-row m16n8k16 R_CTA=32 HC_DOWN.
//   - All 128 HC_UP CTAs optionally prefetch w_up_q/w_up_sc/xn_ptr before waiting on bar_rg,
//     then run ALL 4 4-dim sub-tiles IN PARALLEL across 16 warps (4 quads x 4 streams)
//     and emit contiguous 32 B exact L2 sector xn_ptr loads & mixed_h stores.
//   - Static SMEM: BM=4: 23,660 B; BM=8: 28,844 B; BM=16: 39,212 B (<= 48 KiB!).
//   - Strict 0.000000 KL (reuses hc_down_r32_b512_compute + hc_up_mma_sig_4d).
// =============================================================================
template <int BM>
struct FusedHcDownUpSmem {
  alignas(16) __half s_x[BM][520];
  alignas(16) union {
    struct {
      alignas(16) uint8_t  s_aq[32][528];       // 16,896 B
      alignas(16) uint16_t s_as[32][16];        //  1,024 B
    } dn;
    alignas(16) float s_red[8][32][BM + 1];     // <= 17,408 B
    struct {
      alignas(16) uint8_t  s_aq[4][4][4][272];  // 17,408 B (overlays per-quad s_bd!)
      alignas(16) uint16_t s_as[4][4][4][8];    //  1,024 B
      alignas(16) float    s_sig[4][BM][4][4];  // BM=4: 1,024 B; BM=8: 2,048 B; BM=16: 4,096 B
    } up;
  } u;
  __device__ __forceinline__ __half   (&lo_h())[BM][264]         { return *reinterpret_cast<__half (*)[BM][264]>(&s_x[0][0]); }
  __device__ __forceinline__ uint8_t  (&dn_aq())[32][528]        { return u.dn.s_aq; }
  __device__ __forceinline__ uint16_t (&dn_as())[32][16]         { return u.dn.s_as; }
  __device__ __forceinline__ float    (&dn_red())[8][32][BM + 1] { return u.s_red; }
};

// V15.5: Isolated 128 B cache-line barriers bar0=slot16, bar1=slot17 (comb_bar0=slot18, comb_bar1=slot19);
//        relaxed counter resets; hoisted w_up_q/w_up_sc prefetch above if(s_last); named per-quad bar.sync 128 on BM=8;
//        4-way ILP TBL_SIGMOID on BM=16; PTX-coherent ld.global.cg on y_lo_h (and x_h when FUSE_COMB!=0);
//        opt-in Phase-0 Combine+RMSNorm fusion (FUSE_COMB=1 attn->ffn, FUSE_COMB=2 ffn->next_attn k==1).
template <int BM, bool USE_PDL = false, bool WRITE_F32 = true, bool WUP_AFTER_BAR = false, int FUSE_COMB = 0>
__global__ __launch_bounds__(512, 1)
void k_m9_hc_fused_down_up_q8p(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_tmp, uint32_t* __restrict__ d_cnt,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    const uint8_t* __restrict__ w_up_q, const uint16_t* __restrict__ w_up_sc, int32_t hidden,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    StrataHcFuseCombArgs comb) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_m9_hc_fused_down_up_q8p supports BM in {4, 8, 16}");
  static_assert(FUSE_COMB == 0 || FUSE_COMB == 1 || FUSE_COMB == 2, "FUSE_COMB must be 0, 1, or 2");
  static_assert(FUSE_COMB == 0 || ((BM == 8 || BM == 16) && !WUP_AFTER_BAR),
                "FUSE_COMB!=0 instantiated only for BM in {8, 16} with WUP_AFTER_BAR=false");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM ||
      y_tmp == nullptr || d_cnt == nullptr || y_lo_h == nullptr ||
      w_up_q == nullptr || w_up_sc == nullptr || hidden <= 0 || hidden > 2048) {
    return;
  }
  if constexpr (FUSE_COMB != 0) {
    const bool moe_red_ok = (FUSE_COMB == 2) && (comb.moe_k > 1) &&
                            (comb.moe_down_tmp != nullptr) && (comb.moe_sel_w != nullptr);
    if (hidden != 2048 || comb.mode != FUSE_COMB ||
        comb.res_hc == nullptr || (comb.block_out == nullptr && !moe_red_ok) ||
        comb.inject == nullptr || comb.next_gamma == nullptr || comb.y_xn_h == nullptr ||
        (FUSE_COMB == 2 && (comb.shexp_out == nullptr || comb.shexp_gate_s == nullptr))) {
      return;
    }
  }
  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const bool has_inj = (eff_inj > 0);
  if (has_inj && (eff_inj > 8 || (inj_qtype != GGML_BF16 && inj_qtype != GGML_F32))) return;
  if (has_inj && gridDim.x != 144u) return;
  if (!has_inj && gridDim.x != 128u) return;

  const int bx = static_cast<int>(blockIdx.x);
  const bool is_inj = has_inj && (bx < 16);
  const int up_bx = has_inj ? (bx - 16) : bx;
  const int dn_rg = is_inj ? -1 : (up_bx >> 4);
  const int sk    = is_inj ? bx : (up_bx & 15);
  // Separate 128 B cache lines to eliminate false sharing between bar0 atomics and bar1 polling.
  uint32_t* const bar0 = d_cnt + (16u << 5);
  uint32_t* const bar1 = d_cnt + (17u << 5);
  const __half* const x_src = (FUSE_COMB != 0) ? comb.y_xn_h : x_h;

  alignas(4) __shared__ int s_last;
  alignas(4) __shared__ int s_bar_done;
  alignas(4) __shared__ uint32_t s_bar_epoch;
  __shared__ FusedHcDownUpSmem<BM> sm;
  static_assert(sizeof(sm.s_x) >= 17u * sizeof(float),
                "Phase-0 s_comb[17] overlay must fit inside s_x");
  static_assert(sizeof(sm.s_x) >= static_cast<size_t>(BM) * 264u * sizeof(__half),
                "s_lo_h overlay must fit inside s_x");
  static_assert(sizeof(sm.u.dn) >= sizeof(sm.u.s_red),
                "dn s_red overlay must fit inside dn s_aq+s_as");
  static_assert(sizeof(sm.u.up.s_aq[0]) >= 8u * 2u * 32u * sizeof(float2),
                "BM=8 s_bd64 overlay must fit inside per-quad s_aq");
  static_assert(sizeof(sm.u.up.s_aq[0][0]) * 2u >= 4u * 16u * 4u * sizeof(float2),
                "BM=16 s_bd overlay must fit inside 2 streams of per-quad s_aq");

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool dn_a16  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 15u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  // Prefetch Phase-1 weights ahead of strata_pdl_wait() (also overlaps Phase 0 when FUSE_COMB != 0).
  uint4 w_u4_0 = make_uint4(0u, 0u, 0u, 0u), w_u4_1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sp2_0 = 0u, sp2_1 = 0u;
  uint16_t sc_w_0 = 0u, sc_w_1 = 0u;
  uint4 inj_p0 = make_uint4(0u, 0u, 0u, 0u);
  const int r_base = dn_rg << 5;
  if (!is_inj) {
    const int col0 = (sk << 9) + (lane << 4);
    const uint8_t* rp0 = w_down_ptr + static_cast<size_t>(r_base + wid) * 8704u;
    const uint8_t* rp1 = rp0 + static_cast<size_t>(16) * 8704u;
    if (dn_a16) {
      w_u4_0 = ld_global_evict_first_u4(rp0 + col0, ef_pol);
      w_u4_1 = ld_global_evict_first_u4(rp1 + col0, ef_pol);
      if (lane < 8) {
        const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane << 1)) << 1);
        sp2_0 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + soff));
        sp2_1 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + soff));
      }
    } else {
      const uint8_t* bp0 = rp0 + col0;
      const uint8_t* bp1 = rp1 + col0;
      w_u4_0 = make_uint4(hc_ldg_u32_safe(bp0 + 0, false), hc_ldg_u32_safe(bp0 + 4, false),
                          hc_ldg_u32_safe(bp0 + 8, false), hc_ldg_u32_safe(bp0 + 12, false));
      w_u4_1 = make_uint4(hc_ldg_u32_safe(bp1 + 0, false), hc_ldg_u32_safe(bp1 + 4, false),
                          hc_ldg_u32_safe(bp1 + 8, false), hc_ldg_u32_safe(bp1 + 12, false));
      const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane >> 1)) << 1);
      sc_w_0 = dn_a2 ? ldg_cs_u16(rp0 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp0 + soff)) | (static_cast<uint32_t>(__ldg(rp0 + soff + 1)) << 8));
      sc_w_1 = dn_a2 ? ldg_cs_u16(rp1 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp1 + soff)) | (static_cast<uint32_t>(__ldg(rp1 + soff + 1)) << 8));
    }
  } else if (inj_a16 && wid < eff_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk << 6) + lane) : ((sk << 7) + lane);
    inj_p0 = ld_global_evict_first_u4(rp + (inj_j0 << 4), ef_pol);
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  // Phase 0 (opt-in STRATA_HC_FUSE_COMB=1): exact inline Combine+RMSNorm (H=2048, hc=4, y_fp16_only=true).
  // Matches k_hc_combine_rmsnorm_f4_batch_t<512> (FUSE_COMB==1) / k_moe_shexp_hc_combine_rmsnorm_f4<512> (FUSE_COMB==2, k==1).
  if constexpr (FUSE_COMB != 0) {
    uint32_t* const comb_bar0 = d_cnt + (18u << 5);
    uint32_t* const comb_bar1 = d_cnt + (19u << 5);
    uint32_t comb_ep = 0u;
    if (tid == 0) comb_ep = hc_ld_acq_gpu_u32(comb_bar1);
    if (bx < M * 4) {
      const int s_c = bx & 3;
      const int m_c = bx >> 2;
      const size_t row4 = (static_cast<size_t>(m_c) * 4u + static_cast<size_t>(s_c)) * 512u;
      const float4* gg4 = reinterpret_cast<const float4*>(comb.next_gamma) + static_cast<size_t>(s_c) * 512u;
      const float4 rg = __ldg(gg4 + tid);
      float ws = 0.0f, sg = 0.0f;
      if (lane == 0) {
        float ex_i = 0.0f, tl_i = 0.0f;
        ws = 2.0f * eval_sigmoid(is_neutr, tbl, __ldg(comb.inject + m_c * 4 + s_c), &ex_i, &tl_i);
        if (is_neutr && wid == 0) {
          if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
          if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
        }
        if constexpr (FUSE_COMB == 2) sg = __ldg(comb.shexp_gate_s + m_c);
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, 0);
      if constexpr (FUSE_COMB == 2) sg = __shfl_sync(0xFFFFFFFFu, sg, 0);

      float4* rh4 = reinterpret_cast<float4*>(comb.res_hc) + row4;
      float4 v;
      if constexpr (FUSE_COMB == 1) {
        float4 b;
        if (comb.block_out_is_fp16) {
          const uint2 bu = __ldg(reinterpret_cast<const uint2*>(
              reinterpret_cast<const __half*>(comb.block_out) + static_cast<size_t>(m_c) * 2048u) + tid);
          const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
          const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
          b = make_float4(b01.x, b01.y, b23.x, b23.y);
        } else {
          b = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + tid);
        }
        const float4 r = rh4[tid];
        v.x = fmaf(b.x, ws, r.x);
        v.y = fmaf(b.y, ws, r.y);
        v.z = fmaf(b.z, ws, r.z);
        v.w = fmaf(b.w, ws, r.w);
      } else {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        if (comb.moe_k > 1 && comb.moe_down_tmp != nullptr && comb.moe_sel_w != nullptr) {
          const float* wm = comb.moe_sel_w + static_cast<size_t>(m_c) * comb.moe_k;
          const float4* dm4 = reinterpret_cast<const float4*>(comb.moe_down_tmp) +
                              static_cast<size_t>(m_c) * comb.moe_k * 512u + tid;
          for (int k = 0; k < comb.moe_k; ++k) {
            const float wk = __ldg(wm + k);
            if (wk != 0.0f) {
              const float4 dv = __ldg(dm4 + static_cast<size_t>(k) * 512u);
              t0 = fmaf(wk, dv.x, t0);
              t1 = fmaf(wk, dv.y, t1);
              t2 = fmaf(wk, dv.z, t2);
              t3 = fmaf(wk, dv.w, t3);
            }
          }
        } else {
          float wk = 1.0f;
          if (comb.moe_w != nullptr) {
            if (lane == 0) wk = __ldg(comb.moe_w + m_c);
            wk = __shfl_sync(0xFFFFFFFFu, wk, 0);
          }
          if (wk != 0.0f) {
            const float4 dv = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + tid);
            t0 = fmaf(wk, dv.x, t0);
            t1 = fmaf(wk, dv.y, t1);
            t2 = fmaf(wk, dv.z, t2);
            t3 = fmaf(wk, dv.w, t3);
          }
        }
        float4 sv;
        if (comb.shexp_out_is_fp16) {
          const uint2 su = __ldg(reinterpret_cast<const uint2*>(
              reinterpret_cast<const __half*>(comb.shexp_out) + static_cast<size_t>(m_c) * 2048u) + tid);
          const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
          const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
          sv = make_float4(s01.x, s01.y, s23.x, s23.y);
        } else {
          sv = __ldg(reinterpret_cast<const float4*>(comb.shexp_out) + static_cast<size_t>(m_c) * 512u + tid);
        }
        t0 = fmaf(sv.x, sg, t0);
        t1 = fmaf(sv.y, sg, t1);
        t2 = fmaf(sv.z, sg, t2);
        t3 = fmaf(sv.w, sg, t3);
        const float4 r = rh4[tid];
        v.x = fmaf(t0, ws, r.x);
        v.y = fmaf(t1, ws, r.y);
        v.z = fmaf(t2, ws, r.z);
        v.w = fmaf(t3, ws, r.w);
      }
      rh4[tid] = v;
      float sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, 0.0f))));
      sq = warp_reduce_sum(sq);
      float* const s_comb = reinterpret_cast<float*>(&sm.s_x[0][0]);
      if (lane == 0) s_comb[wid] = sq;
      __syncthreads();
      if (tid == 0) {
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot_sq += s_comb[w];
        const float mean_sq = tot_sq / 2048.0f + comb.eps;
        float ex_r = 0.0f, tl_r = 0.0f;
        s_comb[16] = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
        if (is_neutr) {
          if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
          if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
        }
      }
      __syncthreads();
      const float ir = s_comb[16];
      const float4 o = make_float4(v.x * ir * rg.x, v.y * ir * rg.y, v.z * ir * rg.z, v.w * ir * rg.w);
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      reinterpret_cast<uint2*>(comb.y_xn_h)[row4 + tid] = make_uint2(
          *reinterpret_cast<const uint32_t*>(&h01),
          *reinterpret_cast<const uint32_t*>(&h23));
    }
    if (tid == 0) {
      if (hc_atomic_add_acq_rel_u32(comb_bar0) == static_cast<uint32_t>(gridDim.x - 1u)) {
        hc_st_relaxed_gpu_u32(comb_bar0, 0u);
        hc_st_rel_gpu_u32(comb_bar1, comb_ep + 1u);
      } else {
        int spins = 0;
        while (hc_ld_acq_gpu_u32(comb_bar1) == comb_ep) {
          if (spins < 64) ++spins;
          else            hc_nanosleep_short();
        }
      }
    }
    __syncthreads();
  }

  // Read sense-reversing barrier epoch strictly AFTER strata_pdl_wait() (and Phase 0).
  // Safe vs delayed-SM CTA scheduling: bar1 cannot advance until ALL 8 dn_rg groups (all 128 CTAs) pass Phase 1.
  if (tid == 0) {
    s_bar_epoch = hc_ld_acq_gpu_u32(bar1);
    s_bar_done  = 0;
  }

  if (is_inj) {
    float* __restrict__ y_inj_sk = y_tmp + 65536u;
    hc_down_inj_smem_sk16<BM, 8, (FUSE_COMB != 0)>(
        w_inj_ptr, inj_qtype, eff_inj, inj_rb, x_src, sm.s_x, rem, sk,
        tid, wid, lane, x_a16, inj_a16, inj_p0, ef_pol, y_inj_sk);
    __syncthreads();
    if (tid == 0) {
      uint32_t* cnt_p = d_cnt + (32u << 5);
      const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
      s_last = last;
      if (last) hc_st_relaxed_gpu_u32(cnt_p, 0u);
    }
    __syncthreads();
    if (s_last) {
      hc_down_inj_reduce_sk16(rem, eff_inj, tid, y_inj_sk, y_inj, inv_hc);
      __syncthreads();
    }
    // No bar_rg release: hc_up only reads y_lo_h; y_inj is consumed by end-of-layer hc_combine
    // (never the immediate PDL dependent qkv/router). Returning without launch_dependents also
    // guarantees is_inj exits before any subsequent grid starts under USE_PDL=true.
    return;
  }

  // Phase 1: Full 16-row m16n8k16 R_CTA=32 HC_DOWN
  hc_down_r32_b512_compute<BM, (FUSE_COMB != 0)>(
      w_down_ptr, x_src, rem, r_base, sk, tid, wid, lane, dn_a16, x_a16,
      w_u4_0, w_u4_1, sp2_0, sp2_1, sc_w_0, sc_w_1,
      sm.s_x, sm.dn_aq(), sm.dn_as(), sm.dn_red(), y_tmp);

  __syncthreads();
  if (tid == 0) {
    uint32_t* cnt_p = d_cnt + (static_cast<size_t>(dn_rg) << 5);
    const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
    s_last = last;
    if (last) hc_st_relaxed_gpu_u32(cnt_p, 0u);
  }
  __syncthreads();

  const int n_up_ctas = (hidden + 15) >> 4;
  const int i0_base = up_bx << 4;
  const int dt_w    = wid >> 2;  // 0..3 sub-tile
  const int s_w     = wid & 3;   // 0..3 stream
  const int r_w     = lane >> 3; // 0..3 dim within 4-dim sub-tile
  const int k_w     = lane & 7;  // 0..7 Q8_P block
  const int d_w     = i0_base + (dt_w << 2);
  const bool q_a32  = ((reinterpret_cast<uintptr_t>(w_up_q) & 31u) == 0u);
  const bool sc_a16 = ((reinterpret_cast<uintptr_t>(w_up_sc) & 15u) == 0u);

  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
  uint4 sc_u4 = make_uint4(0u, 0u, 0u, 0u);
  auto load_phase2_wup = [&]() {
    const size_t up_row_base = static_cast<size_t>(s_w * hidden + min(d_w + r_w, hidden - 1));
    if (q_a32) {
      ld_global_evict_first_256b(w_up_q + (up_row_base << 8) + (k_w << 5), qa, qb);
    } else {
      const uint8_t* bp = w_up_q + (up_row_base << 8) + (k_w << 5);
      qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                      hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                      hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
    }
    if (lane < 4) {
      const size_t srow = static_cast<size_t>(s_w * hidden + min(d_w + lane, hidden - 1));
      if (sc_a16) {
        sc_u4 = ld_global_evict_first_u4(w_up_sc + (srow << 3), ef_pol);
      } else {
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_up_sc + (srow << 3));
        sc_u4 = make_uint4(hc_ldg_u32_safe(sp + 0, false), hc_ldg_u32_safe(sp + 4, false),
                           hc_ldg_u32_safe(sp + 8, false), hc_ldg_u32_safe(sp + 12, false));
      }
    }
  };

  // Hoist cold w_up_q/w_up_sc DRAM prefetch above if(s_last) so winner CTAs overlap fetch with reduce_silu + bar0/bar1.
  if constexpr (!WUP_AFTER_BAR) {
    if (up_bx < n_up_ctas) load_phase2_wup();
  }

  float ex_dn = 0.0f, tl_dn = 0.0f;
  if (s_last) {
    hc_down_r32_reduce_silu(rem, r_base, tid, y_tmp, y_lo_h, inv_hc, is_neutr, tbl, ex_dn, tl_dn);
    __syncthreads();
    if (tid == 0) {
      const uint32_t ep = s_bar_epoch;
      if (hc_atomic_add_acq_rel_u32(bar0) == 7u) {
        hc_st_relaxed_gpu_u32(bar0, 0u);
        hc_st_rel_gpu_u32(bar1, ep + 1u);
        s_bar_done = 1;
      }
    }
    if (is_neutr) warp_record_telemetry(ex_dn, tl_dn, d_ex, d_tl, CH_HC_SILU);
  }

  if (up_bx >= n_up_ctas) return;

  const bool lo_a16 = ((reinterpret_cast<uintptr_t>(y_lo_h) & 15u) == 0u);

  constexpr int NT = (BM + 7) >> 3;
  const bool ep_warp_active  = (BM == 16) ? (wid < 2) : ((BM == 8) ? (wid == 0) : (wid < 4));
  constexpr int EP_LANES     = (BM == 8 || BM == 16) ? 32 : ((NT == 1 && BM <= 8) ? 8 : 16);
  constexpr int TOK_SHIFT    = (NT == 1 && BM <= 8) ? 1 : 2;
  constexpr uint32_t EP_MASK = (BM == 8 || BM == 16) ? 0xFFFFFFFFu : ((NT == 1 && BM <= 8) ? 0x000000FFu : 0x0000FFFFu);
  const int ep_tok      = (BM == 8 || BM == 16) ? ((wid << 3) + (lane >> 2)) : ((wid << TOK_SHIFT) + (lane >> 2));
  const int ep_s        = lane & 3;
  const bool ep_active  = ep_warp_active && (lane < EP_LANES) && (ep_tok < rem);
  const bool ep_full16  = (i0_base + 16 <= hidden);
  const bool ep_xn16_ok = ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u) && ((hidden & 7) == 0);
  const bool ep_xn_a8   = ((reinterpret_cast<uintptr_t>(x_src) & 7u) == 0u) && ((hidden & 3) == 0);
  const bool ep_mh16_ok = (mixed_h != nullptr) && ((reinterpret_cast<uintptr_t>(mixed_h) & 15u) == 0u) && ((hidden & 7) == 0);
  const bool ep_mh_a8   = ((reinterpret_cast<uintptr_t>(mixed_h) & 7u) == 0u) && ((hidden & 3) == 0);
  const bool ep_mf_a16  = ((reinterpret_cast<uintptr_t>(mixed_f32) & 15u) == 0u) && ((hidden & 3) == 0);
  const size_t hc_dim   = static_cast<size_t>(4) * hidden;

  // Wait for all 8 y_lo_h chunks to be globally visible via sense-reversing bar1 (64 spins before nanosleep).
  // For FUSE_COMB==0, x_src is ready at kernel entry, so prefetch xn_u4_0/1 ahead of bar1 spin.
  uint4 xn_u4_0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xn_u4_1 = make_uint4(0u, 0u, 0u, 0u);
  if constexpr (FUSE_COMB == 0) {
    if (ep_active && ep_full16 && ep_xn16_ok) {
      const __half* xp = x_src + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + i0_base;
      xn_u4_0 = __ldg(reinterpret_cast<const uint4*>(xp));
      xn_u4_1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
    }
  }
  if (tid == 0 && !s_bar_done) {
    const uint32_t ep = s_bar_epoch;
    int spins = 0;
    while (hc_ld_acq_gpu_u32(bar1) == ep) {
      if (spins < 64) ++spins;
      else            hc_nanosleep_short();
    }
  }
  __syncthreads();

  if constexpr (WUP_AFTER_BAR) load_phase2_wup();

  // For FUSE_COMB!=0, x_src (comb.y_xn_h) becomes visible after bar1 acquire + __syncthreads().
  if constexpr (FUSE_COMB != 0) {
    if (ep_active && ep_full16 && ep_xn16_ok) {
      const __half* xp = x_src + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + i0_base;
      xn_u4_0 = hc_ld_cg_u4(xp);
      xn_u4_1 = hc_ld_cg_u4(xp + 8);
    }
  }

  // Phase 2: All 16 warps stage y_lo_h via PTX-coherent ld.global.cg (never .nc!) and ALL 4 4-dim w_up sub-tiles in parallel!
  const int c8 = tid & 31;
  const int m_init = tid >> 5;
  #pragma unroll
  for (int m = m_init; m < BM; m += 16) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      const __half* lp = y_lo_h + static_cast<size_t>(m) * 256u + (c8 << 3);
      if (lo_a16) {
        v = hc_ld_cg_u4(lp);
      } else {
        const __half2 h01 = __halves2half2(hc_ld_cg_half(lp + 0), hc_ld_cg_half(lp + 1));
        const __half2 h23 = __halves2half2(hc_ld_cg_half(lp + 2), hc_ld_cg_half(lp + 3));
        const __half2 h45 = __halves2half2(hc_ld_cg_half(lp + 4), hc_ld_cg_half(lp + 5));
        const __half2 h67 = __halves2half2(hc_ld_cg_half(lp + 6), hc_ld_cg_half(lp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&sm.lo_h()[m][c8 << 3]) = v;
  }
  *reinterpret_cast<uint4*>(&sm.u.up.s_aq[dt_w][s_w][r_w][k_w << 5])        = qa;
  *reinterpret_cast<uint4*>(&sm.u.up.s_aq[dt_w][s_w][r_w][(k_w << 5) | 16]) = qb;
  if (lane < 4) *reinterpret_cast<uint4*>(&sm.u.up.s_as[dt_w][s_w][lane][0]) = sc_u4;
  __syncthreads();

  float ex_up = 0.0f, tl_up = 0.0f;
  hc_up_mma_sig_4d<BM, true, (BM == 8) ? 4 : 8>(
      is_neutr, tbl, rem, s_w, lane,
      sm.lo_h(), sm.u.up.s_aq[dt_w], sm.u.up.s_as[dt_w], sm.u.up.s_sig[dt_w],
      ex_up, tl_up, /*bar_id_base=*/(BM == 8) ? dt_w : (dt_w << 1));
  __syncthreads();
  if constexpr (USE_PDL) strata_pdl_launch_dependents();

  // Epilogue: ep_warp(s) consume all 4 dt sub-tiles with preloaded 32 B xn_ptr and emit 32 B mixed_h!
  if (ep_warp_active && lane < EP_LANES) {
    uint2 mh[4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
      const int d0 = i0_base + (dt << 2);
      if (d0 >= hidden) break;
      const bool full4 = (d0 + 4 <= hidden);
      float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
      if (ep_active) {
        float g0, g1, g2, g3;
        if constexpr (BM == 16) {
          const float4 gv = *reinterpret_cast<const float4*>(&sm.u.up.s_sig[dt][ep_tok][ep_s ^ (ep_tok & 3)][0]);
          g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
        } else if constexpr (BM == 8) {
          const float4 gv = *reinterpret_cast<const float4*>(&sm.u.up.s_sig[dt][ep_tok][ep_s ^ (ep_tok >> 1)][0]);
          g0 = gv.x; g1 = gv.y; g2 = gv.z; g3 = gv.w;
        } else {
          g0 = sm.u.up.s_sig[dt][ep_tok][ep_s][0];
          g1 = sm.u.up.s_sig[dt][ep_tok][ep_s][1];
          g2 = sm.u.up.s_sig[dt][ep_tok][ep_s][2];
          g3 = sm.u.up.s_sig[dt][ep_tok][ep_s][3];
        }
        if (ep_full16 && ep_xn16_ok) {
          const uint2 u = (dt == 0) ? make_uint2(xn_u4_0.x, xn_u4_0.y)
                        : (dt == 1) ? make_uint2(xn_u4_0.z, xn_u4_0.w)
                        : (dt == 2) ? make_uint2(xn_u4_1.x, xn_u4_1.y)
                                    : make_uint2(xn_u4_1.z, xn_u4_1.w);
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
        } else if (full4 && ep_xn_a8) {
          const __half* xp = x_src + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0;
          const uint2 u = (FUSE_COMB != 0) ? hc_ld_cg_u2(xp) : __ldg(reinterpret_cast<const uint2*>(xp));
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
        } else {
          const __half* xp = x_src + static_cast<size_t>(ep_tok) * hc_dim + static_cast<size_t>(ep_s) * hidden + d0;
          if (d0 + 0 < hidden) v0 = __half2float(FUSE_COMB != 0 ? hc_ld_cg_half(xp + 0) : __ldg(xp + 0)) * g0;
          if (d0 + 1 < hidden) v1 = __half2float(FUSE_COMB != 0 ? hc_ld_cg_half(xp + 1) : __ldg(xp + 1)) * g1;
          if (d0 + 2 < hidden) v2 = __half2float(FUSE_COMB != 0 ? hc_ld_cg_half(xp + 2) : __ldg(xp + 2)) * g2;
          if (d0 + 3 < hidden) v3 = __half2float(FUSE_COMB != 0 ? hc_ld_cg_half(xp + 3) : __ldg(xp + 3)) * g3;
        }
      }
      v0 += __shfl_xor_sync(EP_MASK, v0, 2); v0 += __shfl_xor_sync(EP_MASK, v0, 1);
      v1 += __shfl_xor_sync(EP_MASK, v1, 2); v1 += __shfl_xor_sync(EP_MASK, v1, 1);
      v2 += __shfl_xor_sync(EP_MASK, v2, 2); v2 += __shfl_xor_sync(EP_MASK, v2, 1);
      v3 += __shfl_xor_sync(EP_MASK, v3, 2); v3 += __shfl_xor_sync(EP_MASK, v3, 1);
      if (ep_active && ep_s == 0) {
        const float o0 = v0 * 0.25f, o1 = v1 * 0.25f, o2 = v2 * 0.25f, o3 = v3 * 0.25f;
        const size_t oidx = static_cast<size_t>(ep_tok) * hidden + d0;
        if constexpr (WRITE_F32) {
          if (mixed_f32) {
            if (full4 && ep_mf_a16) {
              *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o0, o1, o2, o3);
            } else {
              if (d0 + 0 < hidden) mixed_f32[oidx + 0] = o0;
              if (d0 + 1 < hidden) mixed_f32[oidx + 1] = o1;
              if (d0 + 2 < hidden) mixed_f32[oidx + 2] = o2;
              if (d0 + 3 < hidden) mixed_f32[oidx + 3] = o3;
            }
          }
        }
        if (mixed_h) {
          const float c0 = fminf(fmaxf(o0, -65000.0f), 65000.0f);
          const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
          const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
          const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
          if (ep_full16 && ep_mh16_ok) {
            const __half2 h01 = __floats2half2_rn(c0, c1);
            const __half2 h23 = __floats2half2_rn(c2, c3);
            mh[dt] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                *reinterpret_cast<const uint32_t*>(&h23));
          } else if (full4 && ep_mh_a8) {
            const __half2 h01 = __floats2half2_rn(c0, c1);
            const __half2 h23 = __floats2half2_rn(c2, c3);
            *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
          } else {
            if (d0 + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
            if (d0 + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
            if (d0 + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
            if (d0 + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
          }
        }
      }
    }
    if (ep_active && ep_s == 0 && ep_full16 && ep_mh16_ok) {
      uint4* out4 = reinterpret_cast<uint4*>(mixed_h + static_cast<size_t>(ep_tok) * hidden + i0_base);
      out4[0] = make_uint4(mh[0].x, mh[0].y, mh[1].x, mh[1].y);
      out4[1] = make_uint4(mh[2].x, mh[2].y, mh[3].x, mh[3].y);
    }
  }
  if (is_neutr) warp_record_telemetry(ex_up, tl_up, d_ex, d_tl, CH_HC_SIG_GATE);
}

#ifndef STRATA_HIP_AMD
// =============================================================================
// V15.6/V16.0 Upgrade C: R_CTA=16, SK=16, 8 dims/CTA, b=256 Fused HC_DOWN (+w_inj) + HC_UP
//   - grid = 272 (has_inj) or 256 (!has_inj), block = 256 (8 warps), __launch_bounds__(256, 2)
//   - USE_PDL template parameter: strata_pdl_wait() after w_down/w_inj prefetch,
//     strata_pdl_launch_dependents() after Phase-2 epilogue stores + __syncthreads().
//   - Widened 128-CTA Phase-0 Combine+RMSNorm (4 CTAs/(m,s), 512 cols/CTA, up to 256 CTAs at M=16):
//     exact 0-ULP 16-warp FP32 sum order via y_tmp[(m<<12)+(s<<10)+(p<<8)], per-stream d_cnt
//     sq_cnt slots {20,21,22,27} (self-reset) & 64-bit monotonic epoch+ir sq_ir slots 28..31.
//   - Per-stream comb_ready[0..3] on d_cnt slots 23..26 (0 -> 4*M); zero 272-CTA exit atomic:
//     reset by bar1 winner (!has_inj: 0 extra atomics) or 2-arrival comb_reset_cnt at slot 32+16
//     between bar1 winner and is_inj s_last (has_inj: 2 atomics, race-free & CUDA-Graph safe).
//   - Hoisted load_phase2_wup() ahead of bar1 wait on ALL 256 CTAs (incl. 15 non-final s_last CTAs).
//   - 8-warp coalesced Phase-2 epilogue (m=wid(+8), s=lane>>3, d=lane&7, exact 0-ULP xor 16/8).
//   - Static SMEM: BM=8: 18,560 B (+12 B scalars); BM=16: 27,904 B (+12 B scalars, carveout=50).
//   - Strict 0.000000 KL (exact b=512 s_red[0..7], s_comb[0..15], ascending moe_k fmaf, hc_up_mma_sig_4d).
//   - Instantiations: BM in {8, 16} x USE_PDL in {false, true} x WRITE_F32 in {false, true} x FUSE_COMB in {0, 1, 2} = 24.
// =============================================================================
template <int BM>
struct FusedHcDownUpR16Smem {
  alignas(16) __half s_x[BM][520];            // BM=8: 8,320 B; BM=16: 16,640 B
  alignas(16) union {
    struct {
      alignas(16) uint8_t  s_aq[16][528];     // 8,448 B
      alignas(16) uint16_t s_as[16][16];      //   512 B  (total dn = 8,960 B)
    } dn;
    alignas(16) float s_red[8][16][BM + 1];   // BM=8: 4,608 B; BM=16: 8,704 B
    struct {
      alignas(16) uint8_t  s_aq[2][4][4][272];// 8,704 B (overlays per-quad s_bd!)
      alignas(16) uint16_t s_as[2][4][4][8];  //   512 B
      alignas(16) float    s_sig[2][BM][4][4];// BM=8: 1,024 B; BM=16: 2,048 B
    } up;                                     // total up: BM=8: 10,240 B; BM=16: 11,264 B
  } u;
  __device__ __forceinline__ __half   (&lo_h())[BM][264]         { return *reinterpret_cast<__half (*)[BM][264]>(&s_x[0][0]); }
  __device__ __forceinline__ uint8_t  (&dn_aq())[16][528]        { return u.dn.s_aq; }
  __device__ __forceinline__ uint16_t (&dn_as())[16][16]         { return u.dn.s_as; }
  __device__ __forceinline__ float    (&dn_red())[8][16][BM + 1] { return u.s_red; }
};

template <int BM, bool X_COHERENT = false>
__device__ __forceinline__ void hc_down_r16_b256_compute(
    const uint8_t* __restrict__ w_down_ptr, const __half* __restrict__ x_h,
    int rem, int r_base, int sk, int tid, int wid, int lane,
    bool dn_a16, bool x_a16,
    uint4 w_u4_0, uint4 w_u4_1, uint32_t sp2_0, uint32_t sp2_1, uint16_t sc_w_0, uint16_t sc_w_1,
    __half (&s_x)[BM][520], uint8_t (&s_aq)[16][528], uint16_t (&s_as)[16][16], float (&s_red)[8][16][BM + 1],
    float* __restrict__ y_tmp) {
  (void)w_down_ptr;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int NT = (BM + 7) >> 3;
  const int k_col_beg = sk << 9;
  const int c8        = tid & 63;
  const int m_init    = tid >> 6;
  #pragma unroll
  for (int m = m_init; m < BM; m += 4) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      const __half* xp = x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3);
      if (x_a16) {
        if constexpr (X_COHERENT) v = hc_ld_cg_u4(xp);
        else                      v = __ldg(reinterpret_cast<const uint4*>(xp));
      } else {
        const __half2 h01 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 0), hc_ld_cg_half(xp + 1))
                                       : __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
        const __half2 h23 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 2), hc_ld_cg_half(xp + 3))
                                       : __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
        const __half2 h45 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 4), hc_ld_cg_half(xp + 5))
                                       : __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
        const __half2 h67 = X_COHERENT ? __halves2half2(hc_ld_cg_half(xp + 6), hc_ld_cg_half(xp + 7))
                                       : __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&s_x[m][c8 << 3]) = v;
  }
  *reinterpret_cast<uint4*>(&s_aq[wid][lane << 4])     = w_u4_0;
  *reinterpret_cast<uint4*>(&s_aq[wid + 8][lane << 4]) = w_u4_1;
  if (dn_a16) {
    if (lane < 8) {
      *reinterpret_cast<uint32_t*>(&s_as[wid][lane << 1])     = sp2_0;
      *reinterpret_cast<uint32_t*>(&s_as[wid + 8][lane << 1]) = sp2_1;
    }
  } else if ((lane & 1) == 0) {
    s_as[wid][lane >> 1]     = sc_w_0;
    s_as[wid + 8][lane >> 1] = sc_w_1;
  }
  __syncthreads();

  const int kw     = wid;       // 0..7 (exact 2 Q8_P blocks/warp)
  const int grp    = lane >> 2; // 0..7
  const int t4     = lane & 3;  // 0..3
  const int row_lo = grp;       // 0..7
  const int row_hi = grp + 8;   // 8..15

  float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f; }

  #pragma unroll
  for (int bi = 0; bi < 2; ++bi) {
    const int b = (kw << 1) + bi;
    const float d_sc_lo = fp16_bits_to_fp32(s_as[row_lo][b]);
    const float d_sc_hi = fp16_bits_to_fp32(s_as[row_hi][b]);
    float bd0[NT], bd1[NT], bd2[NT], bd3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; bd2[t] = 0.0f; bd3[t] = 0.0f; }
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int off = (b << 5) + (h << 4) + (t4 << 1);
      const uint32_t a0 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_lo][off]));
      const uint32_t a1 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_hi][off]));
      const uint32_t a2 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_lo][off + 8]));
      const uint32_t a3 = hc_i8x2_to_h2_exact_u32(*reinterpret_cast<const uint16_t*>(&s_aq[row_hi][off + 8]));
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (t << 3) + grp;
          const bool bt_v = (bt < BM);
          const int bt_s = bt_v ? bt : 0;
          const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][off])     : 0u;
          const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][off + 8]) : 0u;
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        acc0[t] = fmaf(bd0[t], d_sc_lo, acc0[t]);
        acc1[t] = fmaf(bd1[t], d_sc_lo, acc1[t]);
        acc2[t] = fmaf(bd2[t], d_sc_hi, acc2[t]);
        acc3[t] = fmaf(bd3[t], d_sc_hi, acc3[t]);
      }
    }
  }

  __syncthreads();
  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    if ((t << 3) < rem) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) {
        s_red[kw][row_lo][tok0] = acc0[t];
        s_red[kw][row_hi][tok0] = acc2[t];
      }
      if (tok1 < rem) {
        s_red[kw][row_lo][tok1] = acc1[t];
        s_red[kw][row_hi][tok1] = acc3[t];
      }
    }
  }
  __syncthreads();

  const int n_out = rem << 4;  // <= 256 (1 exact pass on b=256!)
  if (tid < n_out) {
    const int m  = tid >> 4;
    const int rl = tid & 15;
    const float sum = (((s_red[0][rl][m] + s_red[1][rl][m]) +
                        (s_red[2][rl][m] + s_red[3][rl][m])) +
                       ((s_red[4][rl][m] + s_red[5][rl][m]) +
                        (s_red[6][rl][m] + s_red[7][rl][m])));
    y_tmp[(static_cast<size_t>(m) << 12) + (static_cast<size_t>(sk) << 8) + static_cast<size_t>(r_base + rl)] = sum;
  }
#else
  (void)x_h; (void)rem; (void)r_base; (void)sk; (void)tid; (void)wid; (void)lane;
  (void)dn_a16; (void)x_a16; (void)w_u4_0; (void)w_u4_1; (void)sp2_0; (void)sp2_1;
  (void)sc_w_0; (void)sc_w_1; (void)s_x; (void)s_aq; (void)s_as; (void)s_red; (void)y_tmp;
#endif
}

__device__ __forceinline__ void hc_down_r16_reduce_silu(
    int rem, int r_base, int tid, const float* __restrict__ y_tmp, __half* __restrict__ y_lo_h,
    float inv_hc, int32_t is_neutr, const FastSplineTables& tbl, float& ex, float& tl) {
  const int n_out = rem << 4;  // <= 256 (1 exact pass on b=256!)
  if (tid < n_out) {
    const int m  = tid >> 4;
    const int rl = tid & 15;
    const size_t r_idx = static_cast<size_t>(r_base + rl);
    const float* sp = y_tmp + (static_cast<size_t>(m) << 12) + r_idx;
    float v0[8], v1[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v0[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k) << 8));
    #pragma unroll
    for (int k = 0; k < 8; ++k) v1[k] = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(k + 8) << 8));
    const float t0 = ((v0[0] + v0[1]) + (v0[2] + v0[3])) + ((v0[4] + v0[5]) + (v0[6] + v0[7]));
    const float t1 = ((v1[0] + v1[1]) + (v1[2] + v1[3])) + ((v1[4] + v1[5]) + (v1[6] + v1[7]));
    const float s  = (t0 + t1) * inv_hc;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    const float act = (tbl.direct != nullptr && c_spline_meta[TBL_SILU].is_log == 0)
        ? eval1_silu_direct_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl)
        : eval1_silu_bl_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl);
#else
    const float act = eval_silu(is_neutr, tbl, s, &ex, &tl);
#endif
    y_lo_h[(static_cast<size_t>(m) << 8) + r_idx] = __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
  }
}

template <int BM, bool USE_PDL = false, bool WRITE_F32 = true, int FUSE_COMB = 0>
__global__ __launch_bounds__(256, 2)
void k_m9_hc_fused_down_up_r16_q8p(
    const uint8_t* __restrict__ w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* __restrict__ w_inj_ptr,  int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_tmp, uint32_t* __restrict__ d_cnt,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    const uint8_t* __restrict__ w_up_q, const uint16_t* __restrict__ w_up_sc, int32_t hidden,
    float* __restrict__ mixed_f32, __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    StrataHcFuseCombArgs comb) {
  static_assert(BM == 8 || BM == 16, "k_m9_hc_fused_down_up_r16_q8p supports BM in {8, 16}");
  static_assert(FUSE_COMB == 0 || FUSE_COMB == 1 || FUSE_COMB == 2, "FUSE_COMB must be 0, 1, or 2");
  if (cols != 8192 || down_rb != 8704 || down_rows != 256 || M <= 0 || M > BM ||
      y_tmp == nullptr || d_cnt == nullptr || y_lo_h == nullptr ||
      w_up_q == nullptr || w_up_sc == nullptr || hidden <= 0 || hidden > 2048) {
    return;
  }
  if constexpr (FUSE_COMB != 0) {
    const bool moe_red_ok = (FUSE_COMB == 2) && (comb.moe_k > 1) &&
                            (comb.moe_down_tmp != nullptr) && (comb.moe_sel_w != nullptr);
    if (hidden != 2048 || comb.mode != FUSE_COMB ||
        comb.res_hc == nullptr || (comb.block_out == nullptr && !moe_red_ok) ||
        comb.inject == nullptr || comb.next_gamma == nullptr || comb.y_xn_h == nullptr ||
        (FUSE_COMB == 2 && (comb.shexp_out == nullptr || comb.shexp_gate_s == nullptr))) {
      return;
    }
  }
  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const bool has_inj = (eff_inj > 0);
  if (has_inj && (eff_inj > 8 || (inj_qtype != GGML_BF16 && inj_qtype != GGML_F32))) return;
  if (has_inj && gridDim.x != 272u) return;
  if (!has_inj && gridDim.x != 256u) return;

  const int bx = static_cast<int>(blockIdx.x);
  const bool is_inj = has_inj && (bx < 16);
  const int up_bx = has_inj ? (bx - 16) : bx;
  const int dn_rg = is_inj ? -1 : (up_bx >> 4); // 0..15
  const int sk    = is_inj ? bx : (up_bx & 15); // 0..15
  // d_cnt layout (33 x 32 u32 = 4224 B):
  //   0..15:  dn_rg Split-K counters (self-reset)
  //   16:     bar0 (self-reset)
  //   17:     bar1 (monotonic epoch)
  //   18..19: reserved for b=512 comb_bar0/comb_bar1 (untouched here)
  //   20..22,27: Phase-0 sq_cnt[s_c][m_c] (4 lines, words 0..15, self-reset)
  //   23..26: comb_ready[0..3] (4 lines, 0 -> 4*M, reset by bar1 winner / 2-arrival is_inj)
  //   28..31: Phase-0 sq_ir[s_c][m_c] (4 lines x 16 u64, monotonic epoch<<32 | ir_bits)
  //   32:     word 0 = is_inj Split-K counter (self-reset), word 16 = 2-arrival comb_reset_cnt
  uint32_t* const bar0           = d_cnt + (16u << 5);
  uint32_t* const bar1           = d_cnt + (17u << 5);
  const __half* const x_src = (FUSE_COMB != 0) ? comb.y_xn_h : x_h;

  alignas(4) __shared__ int s_last;
  alignas(4) __shared__ int s_bar_done;
  alignas(4) __shared__ uint32_t s_bar_epoch;
  __shared__ FusedHcDownUpR16Smem<BM> sm;
  static_assert(sizeof(sm.s_x) >= 17u * sizeof(float),
                "Phase-0 s_comb overlay must fit inside s_x");
  static_assert(sizeof(sm.s_x) >= static_cast<size_t>(BM) * 264u * sizeof(__half),
                "s_lo_h overlay must fit inside s_x");
  static_assert(sizeof(sm.u.dn) >= sizeof(sm.u.s_red),
                "dn s_red overlay must fit inside dn s_aq+s_as");
  static_assert(sizeof(sm.u.up.s_aq[0]) >= 8u * 2u * 32u * sizeof(float2),
                "BM=8 s_bd64 overlay must fit inside per-quad s_aq");
  static_assert(sizeof(sm.u.up.s_aq[0][0]) * 2u >= 4u * 16u * 4u * sizeof(float2),
                "BM=16 s_bd overlay must fit inside 2 streams of per-quad s_aq");

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool dn_a16  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 15u) == 0u);
  const bool dn_a2   = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_ptr) & 1u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  // Prefetch Phase-1 weights ahead of strata_pdl_wait() and Phase-0 comb_ready wait (2 rows/warp for R_CTA=16).
  uint4 w_u4_0 = make_uint4(0u, 0u, 0u, 0u), w_u4_1 = make_uint4(0u, 0u, 0u, 0u);
  uint32_t sp2_0 = 0u, sp2_1 = 0u;
  uint16_t sc_w_0 = 0u, sc_w_1 = 0u;
  uint4 inj_p0 = make_uint4(0u, 0u, 0u, 0u);
  const int r_base = dn_rg << 4;
  if (!is_inj) {
    const int col0 = (sk << 9) + (lane << 4);
    const uint8_t* rp0 = w_down_ptr + static_cast<size_t>(r_base + wid) * 8704u;
    const uint8_t* rp1 = rp0 + static_cast<size_t>(8) * 8704u;
    if (dn_a16) {
      w_u4_0 = ld_global_evict_first_u4(rp0 + col0, ef_pol);
      w_u4_1 = ld_global_evict_first_u4(rp1 + col0, ef_pol);
      if (lane < 8) {
        const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane << 1)) << 1);
        sp2_0 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + soff));
        sp2_1 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + soff));
      }
    } else {
      const uint8_t* bp0 = rp0 + col0;
      const uint8_t* bp1 = rp1 + col0;
      w_u4_0 = make_uint4(hc_ldg_u32_safe(bp0 + 0, false), hc_ldg_u32_safe(bp0 + 4, false),
                          hc_ldg_u32_safe(bp0 + 8, false), hc_ldg_u32_safe(bp0 + 12, false));
      w_u4_1 = make_uint4(hc_ldg_u32_safe(bp1 + 0, false), hc_ldg_u32_safe(bp1 + 4, false),
                          hc_ldg_u32_safe(bp1 + 8, false), hc_ldg_u32_safe(bp1 + 12, false));
      const size_t soff = 8192u + static_cast<size_t>(((sk << 4) + (lane >> 1)) << 1);
      sc_w_0 = dn_a2 ? ldg_cs_u16(rp0 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp0 + soff)) | (static_cast<uint32_t>(__ldg(rp0 + soff + 1)) << 8));
      sc_w_1 = dn_a2 ? ldg_cs_u16(rp1 + soff)
                     : static_cast<uint16_t>(static_cast<uint32_t>(__ldg(rp1 + soff)) | (static_cast<uint32_t>(__ldg(rp1 + soff + 1)) << 8));
    }
  } else if (inj_a16 && wid < eff_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const int inj_j0 = (inj_qtype == GGML_BF16) ? ((sk << 6) + lane) : ((sk << 7) + lane);
    inj_p0 = ld_global_evict_first_u4(rp + (inj_j0 << 4), ef_pol);
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  // Phase 0: Widened 4-CTA/(m,s) Combine+RMSNorm (128 CTAs at M=8, up to 256 CTAs at M=16;
  // 1 pass of 512 cols = 128 float4/CTA; exact 0-ULP 16-warp FP32 sum order across the 4 CTAs).
  if constexpr (FUSE_COMB != 0) {
    const int m_c = dn_rg;    // 0..15 (for !is_inj)
    const int s_c = sk >> 2;  // 0..3
    const int p_c = sk & 3;   // 0..3 (512-col slice within H=2048)
    const bool is_prod = (!is_inj) && (m_c < M);
    if (is_prod) {
      const size_t row4 = (static_cast<size_t>(m_c) * 4u + static_cast<size_t>(s_c)) * 512u;
      const float4* gg4 = reinterpret_cast<const float4*>(comb.next_gamma) + static_cast<size_t>(s_c) * 512u;
      float4* rh4 = reinterpret_cast<float4*>(comb.res_hc) + row4;
      float* const s_comb = reinterpret_cast<float*>(&sm.s_x[0][0]);
      const int j = (p_c << 7) + tid;
      float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 rg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

      if (tid < 128) {
        rg0 = __ldg(gg4 + j);
        float ws = 0.0f;
        float sg = 0.0f, wk_single = 1.0f;
        if constexpr (FUSE_COMB == 1) { (void)sg; (void)wk_single; }
        if (lane == 0) {
          float ex_i = 0.0f, tl_i = 0.0f;
          const float x_inj = __ldg(comb.inject + m_c * 4 + s_c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
          const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
          ws = 2.0f * ((tbl.direct != nullptr && c_spline_meta[TBL_SIGMOID].is_log == 0)
              ? eval1_sigmoid_direct_l1_nofb(is_neutr, x_inj, sig_r, tbl, &ex_i, &tl_i)
              : eval_sigmoid(is_neutr, tbl, x_inj, &ex_i, &tl_i));
#else
          ws = 2.0f * eval_sigmoid(is_neutr, tbl, x_inj, &ex_i, &tl_i);
#endif
          if (is_neutr && wid == 0 && p_c == 0) {
            if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
            if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
          }
          if constexpr (FUSE_COMB == 2) {
            sg = __ldg(comb.shexp_gate_s + m_c);
            if (comb.moe_k <= 1 && comb.moe_w != nullptr) wk_single = __ldg(comb.moe_w + m_c);
          }
        }
        ws = __shfl_sync(0xFFFFFFFFu, ws, 0);
        if constexpr (FUSE_COMB == 2) {
          sg = __shfl_sync(0xFFFFFFFFu, sg, 0);
          wk_single = __shfl_sync(0xFFFFFFFFu, wk_single, 0);
        }

        if constexpr (FUSE_COMB == 1) {
          float4 b;
          if (comb.block_out_is_fp16) {
            const uint2 bu = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(comb.block_out) + static_cast<size_t>(m_c) * 2048u) + j);
            const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
            const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
            b = make_float4(b01.x, b01.y, b23.x, b23.y);
          } else {
            b = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + j);
          }
          const float4 r = rh4[j];
          v0.x = fmaf(b.x, ws, r.x);
          v0.y = fmaf(b.y, ws, r.y);
          v0.z = fmaf(b.z, ws, r.z);
          v0.w = fmaf(b.w, ws, r.w);
        } else {
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          if (comb.moe_k > 1 && comb.moe_down_tmp != nullptr && comb.moe_sel_w != nullptr) {
            const float* wm = comb.moe_sel_w + static_cast<size_t>(m_c) * comb.moe_k;
            const float4* dm4 = reinterpret_cast<const float4*>(comb.moe_down_tmp) +
                                static_cast<size_t>(m_c) * comb.moe_k * 512u + j;
            for (int k = 0; k < comb.moe_k; ++k) {
              const float wk = __ldg(wm + k);
              if (wk != 0.0f) {
                const float4 dv = __ldg(dm4 + static_cast<size_t>(k) * 512u);
                t0 = fmaf(wk, dv.x, t0);
                t1 = fmaf(wk, dv.y, t1);
                t2 = fmaf(wk, dv.z, t2);
                t3 = fmaf(wk, dv.w, t3);
              }
            }
          } else if (wk_single != 0.0f) {
            const float4 dv = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + j);
            t0 = fmaf(wk_single, dv.x, t0);
            t1 = fmaf(wk_single, dv.y, t1);
            t2 = fmaf(wk_single, dv.z, t2);
            t3 = fmaf(wk_single, dv.w, t3);
          }
          float4 sv;
          if (comb.shexp_out_is_fp16) {
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(comb.shexp_out) + static_cast<size_t>(m_c) * 2048u) + j);
            const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
            const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
            sv = make_float4(s01.x, s01.y, s23.x, s23.y);
          } else {
            sv = __ldg(reinterpret_cast<const float4*>(comb.shexp_out) + static_cast<size_t>(m_c) * 512u + j);
          }
          t0 = fmaf(sv.x, sg, t0);
          t1 = fmaf(sv.y, sg, t1);
          t2 = fmaf(sv.z, sg, t2);
          t3 = fmaf(sv.w, sg, t3);
          const float4 r = rh4[j];
          v0.x = fmaf(t0, ws, r.x);
          v0.y = fmaf(t1, ws, r.y);
          v0.z = fmaf(t2, ws, r.z);
          v0.w = fmaf(t3, ws, r.w);
        }
        rh4[j] = v0;
        const float sq0 = warp_reduce_sum(fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f)))));
        if (lane == 0) s_comb[wid] = sq0;
      }
      __syncthreads();

      if (tid == 0) {
        // y_tmp[(m_c<<12)+(s_c<<10)+(p_c<<8)] is strictly untouched by Phase 1 until comb_ready[s_c] reaches 4*M.
        // Max index for m_c=15, s_c=3, p_c=3 is 65283 < 65536 (y_tmp total = 67584 floats).
        float* const sq_base = y_tmp + (static_cast<size_t>(m_c) << 12) + (static_cast<size_t>(s_c) << 10);
        const float4 my_sq4 = make_float4(s_comb[0], s_comb[1], s_comb[2], s_comb[3]);
        *reinterpret_cast<float4*>(sq_base + (static_cast<size_t>(p_c) << 8)) = my_sq4;
        const uint32_t sq_cnt_slot = (s_c < 3) ? (20u + static_cast<uint32_t>(s_c)) : 27u;
        uint32_t* const sq_cnt_p = d_cnt + (sq_cnt_slot << 5) + static_cast<uint32_t>(m_c);
        uint64_t* const sq_ir_p =
            reinterpret_cast<uint64_t*>(d_cnt + ((28u + static_cast<uint32_t>(s_c)) << 5)) + static_cast<uint32_t>(m_c);
        const uint32_t sq_ep = static_cast<uint32_t>(hc_ld_acq_gpu_u64(sq_ir_p) >> 32);
        if (hc_atomic_add_acq_rel_u32(sq_cnt_p) == 3u) {
          hc_st_relaxed_gpu_u32(sq_cnt_p, 0u);
          const float4 q0 = (p_c == 0) ? my_sq4 : hc_ld_cg_f4(sq_base + (0u << 8));
          const float4 q1 = (p_c == 1) ? my_sq4 : hc_ld_cg_f4(sq_base + (1u << 8));
          const float4 q2 = (p_c == 2) ? my_sq4 : hc_ld_cg_f4(sq_base + (2u << 8));
          const float4 q3 = (p_c == 3) ? my_sq4 : hc_ld_cg_f4(sq_base + (3u << 8));
          // Exact 0-ULP sequential FP32 warp sum order matching k_hc_combine_rmsnorm_f4_batch_t<512>.
          float tot_sq = 0.0f;
          tot_sq += q0.x; tot_sq += q0.y; tot_sq += q0.z; tot_sq += q0.w;
          tot_sq += q1.x; tot_sq += q1.y; tot_sq += q1.z; tot_sq += q1.w;
          tot_sq += q2.x; tot_sq += q2.y; tot_sq += q2.z; tot_sq += q2.w;
          tot_sq += q3.x; tot_sq += q3.y; tot_sq += q3.z; tot_sq += q3.w;
          const float mean_sq = tot_sq / 2048.0f + comb.eps;
          float ex_r = 0.0f, tl_r = 0.0f;
          const float ir_val = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
          if (is_neutr) {
            if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
            if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
          }
          const uint64_t packed = (static_cast<uint64_t>(sq_ep + 1u) << 32) |
                                  static_cast<uint64_t>(__float_as_uint(ir_val));
          hc_st_rel_gpu_u64(sq_ir_p, packed);
          s_comb[4] = ir_val;
        } else {
          uint64_t v64;
          int spins = 0;
          while (static_cast<uint32_t>((v64 = hc_ld_acq_gpu_u64(sq_ir_p)) >> 32) == sq_ep) {
            if (spins < 64) ++spins;
            else            hc_nanosleep_short();
          }
          s_comb[4] = __uint_as_float(static_cast<uint32_t>(v64 & 0xFFFFFFFFull));
        }
      }
      __syncthreads();

      if (tid < 128) {
        const float ir = s_comb[4];
        uint2* const y_out = reinterpret_cast<uint2*>(comb.y_xn_h) + row4;
        const float4 o0 = make_float4(v0.x * ir * rg0.x, v0.y * ir * rg0.y, v0.z * ir * rg0.z, v0.w * ir * rg0.w);
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o0.x, -65000.0f), 65000.0f), fminf(fmaxf(o0.y, -65000.0f), 65000.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o0.z, -65000.0f), 65000.0f), fminf(fmaxf(o0.w, -65000.0f), 65000.0f));
        y_out[j] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      }
      __syncthreads();
      if (tid == 0) {
        hc_atomic_add_acq_rel_u32(d_cnt + ((23u + static_cast<uint32_t>(s_c)) << 5));
      }
    }

    // Per-stream consumer wait: sk=0..3->s_c=0, 4..7->1, 8..11->2, 12..15->3 (4*M arrivals/line).
    const int my_sc = sk >> 2;
    const uint32_t need_rdy = static_cast<uint32_t>(M) << 2;
    if (tid == 0) {
      uint32_t* const my_rdy = d_cnt + ((23u + static_cast<uint32_t>(my_sc)) << 5);
      int spins = 0;
      while (hc_ld_acq_gpu_u32(my_rdy) < need_rdy) {
        if (spins < 64) ++spins;
        else            hc_nanosleep_short();
      }
    }
    __syncthreads();
  }

  if (is_inj) {
    float* __restrict__ y_inj_sk = y_tmp + 65536u;
    hc_down_inj_smem_sk16<BM, 4, (FUSE_COMB != 0)>(
        w_inj_ptr, inj_qtype, eff_inj, inj_rb, x_src, sm.s_x, rem, sk,
        tid, wid, lane, x_a16, inj_a16, inj_p0, ef_pol, y_inj_sk);
    __syncthreads();
    if (tid == 0) {
      uint32_t* cnt_p = d_cnt + (32u << 5);
      const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
      s_last = last;
      if (last) {
        hc_st_relaxed_gpu_u32(cnt_p, 0u);
        if constexpr (FUSE_COMB != 0) {
          // 2-arrival reset with bar1 winner guarantees all 16 is_inj + 256 non-inj CTAs passed comb_ready.
          uint32_t* const comb_reset_cnt = d_cnt + (32u << 5) + 16u;
          if (hc_atomic_add_acq_rel_u32(comb_reset_cnt) == 1u) {
            hc_st_relaxed_gpu_u32(comb_reset_cnt, 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (23u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (24u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (25u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (26u << 5), 0u);
          }
        }
      }
    }
    __syncthreads();
    if (s_last) {
      hc_down_inj_reduce_sk16(rem, eff_inj, tid, y_inj_sk, y_inj, inv_hc);
      __syncthreads();
    }
    // Returning without launch_dependents guarantees is_inj exits before any subsequent PDL grid waits.
    return;
  }

  if (tid == 0) {
    s_bar_epoch = hc_ld_acq_gpu_u32(bar1);
    s_bar_done  = 0;
  }

  // Phase 1: Full 16-row m16n8k16 R_CTA=16 HC_DOWN (1x MMA per warp, identical s_red[0..7] tree).
  hc_down_r16_b256_compute<BM, (FUSE_COMB != 0)>(
      w_down_ptr, x_src, rem, r_base, sk, tid, wid, lane, dn_a16, x_a16,
      w_u4_0, w_u4_1, sp2_0, sp2_1, sc_w_0, sc_w_1,
      sm.s_x, sm.dn_aq(), sm.dn_as(), sm.dn_red(), y_tmp);

  __syncthreads();
  if (tid == 0) {
    uint32_t* cnt_p = d_cnt + (static_cast<size_t>(dn_rg) << 5);
    const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
    s_last = last;
    if (last) hc_st_relaxed_gpu_u32(cnt_p, 0u);
  }
  __syncthreads();

  // Reduce + bar0 on the 16 s_last CTAs BEFORE issuing load_phase2_wup() so reduce_silu/bar0
  // never stall behind cold w_up DRAM fetches; then ALL 256 CTAs (incl. the 15 non-final s_last CTAs)
  // issue load_phase2_wup() BEFORE spinning on bar1!
  float ex_dn = 0.0f, tl_dn = 0.0f;
  if (s_last) {
    hc_down_r16_reduce_silu(rem, r_base, tid, y_tmp, y_lo_h, inv_hc, is_neutr, tbl, ex_dn, tl_dn);
    __syncthreads();
    if (tid == 0) {
      const uint32_t ep = s_bar_epoch;
      if (hc_atomic_add_acq_rel_u32(bar0) == 15u) {
        hc_st_relaxed_gpu_u32(bar0, 0u);
        if constexpr (FUSE_COMB != 0) {
          if (!has_inj) {
            // All 256 CTAs have passed comb_ready[0..3]; reset with 0 extra atomics before bar1 release.
            hc_st_relaxed_gpu_u32(d_cnt + (23u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (24u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (25u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (26u << 5), 0u);
          }
        }
        hc_st_rel_gpu_u32(bar1, ep + 1u);
        s_bar_done = 1;
        if constexpr (FUSE_COMB != 0) {
          uint32_t* const comb_reset_cnt = d_cnt + (32u << 5) + 16u;
          if (has_inj && hc_atomic_add_acq_rel_u32(comb_reset_cnt) == 1u) {
            hc_st_relaxed_gpu_u32(comb_reset_cnt, 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (23u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (24u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (25u << 5), 0u);
            hc_st_relaxed_gpu_u32(d_cnt + (26u << 5), 0u);
          }
        }
      }
    }
  }

  const int n_up_ctas = (hidden + 7) >> 3;  // 256 for hidden==2048
  if (up_bx >= n_up_ctas) {
    if (s_last && is_neutr) warp_record_telemetry(ex_dn, tl_dn, d_ex, d_tl, CH_HC_SILU);
    return;
  }

  const int i0_base = up_bx << 3;           // 8 dims/CTA (2 sub-tiles dt=0..1)
  const int dt_w    = wid >> 2;             // 0..1 sub-tile
  const int s_w     = wid & 3;              // 0..3 stream
  const int r_w     = lane >> 3;            // 0..3 dim within 4-dim sub-tile
  const int k_w     = lane & 7;             // 0..7 Q8_P block
  const int d_w     = i0_base + (dt_w << 2);
  const bool q_a32  = ((reinterpret_cast<uintptr_t>(w_up_q) & 31u) == 0u);
  const bool sc_a16 = ((reinterpret_cast<uintptr_t>(w_up_sc) & 15u) == 0u);

  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
  uint4 sc_u4 = make_uint4(0u, 0u, 0u, 0u);
  {
    const size_t up_row_base = static_cast<size_t>(s_w * hidden + min(d_w + r_w, hidden - 1));
    if (q_a32) {
      ld_global_evict_first_256b(w_up_q + (up_row_base << 8) + (k_w << 5), qa, qb);
    } else {
      const uint8_t* bp = w_up_q + (up_row_base << 8) + (k_w << 5);
      qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                      hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                      hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
    }
    if (lane < 4) {
      const size_t srow = static_cast<size_t>(s_w * hidden + min(d_w + lane, hidden - 1));
      if (sc_a16) {
        sc_u4 = ld_global_evict_first_u4(w_up_sc + (srow << 3), ef_pol);
      } else {
        const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_up_sc + (srow << 3));
        sc_u4 = make_uint4(hc_ldg_u32_safe(sp + 0, false), hc_ldg_u32_safe(sp + 4, false),
                           hc_ldg_u32_safe(sp + 8, false), hc_ldg_u32_safe(sp + 12, false));
      }
    }
  }
  if (s_last && is_neutr) warp_record_telemetry(ex_dn, tl_dn, d_ex, d_tl, CH_HC_SILU);

  const bool lo_a16     = ((reinterpret_cast<uintptr_t>(y_lo_h) & 15u) == 0u);
  constexpr int EP_IT   = BM >> 3;          // 1 for BM=8, 2 for BM=16
  const int ep_s        = lane >> 3;        // 0..3 stream
  const int ep_d        = lane & 7;         // 0..7 dim within CTA
  const int ep_dt       = ep_d >> 2;        // 0..1 sub-tile
  const int ep_dr       = ep_d & 3;         // 0..3 dim within sub-tile
  const int ep_d_out    = i0_base + ep_d;
  const size_t hc_dim   = static_cast<size_t>(4) * hidden;

  __half xn_reg[EP_IT];
  #pragma unroll
  for (int it = 0; it < EP_IT; ++it) xn_reg[it] = __ushort_as_half(0u);
  if constexpr (FUSE_COMB == 0) {
    if (ep_d_out < hidden) {
      #pragma unroll
      for (int it = 0; it < EP_IT; ++it) {
        const int m = wid + (it << 3);
        if (m < rem) {
          const __half* xp = x_src + static_cast<size_t>(m) * hc_dim +
                             static_cast<size_t>(ep_s) * hidden + ep_d_out;
          xn_reg[it] = __ldg(xp);
        }
      }
    }
  }

  if (tid == 0 && !s_bar_done) {
    const uint32_t ep = s_bar_epoch;
    int spins = 0;
    while (hc_ld_acq_gpu_u32(bar1) == ep) {
      if (spins < 64) ++spins;
      else            hc_nanosleep_short();
    }
  }
  __syncthreads();

  if constexpr (FUSE_COMB != 0) {
    if (ep_d_out < hidden) {
      #pragma unroll
      for (int it = 0; it < EP_IT; ++it) {
        const int m = wid + (it << 3);
        if (m < rem) {
          const __half* xp = x_src + static_cast<size_t>(m) * hc_dim +
                             static_cast<size_t>(ep_s) * hidden + ep_d_out;
          xn_reg[it] = hc_ld_cg_half(xp);
        }
      }
    }
  }

  // Phase 2: 8 warps stage y_lo_h (stride 8) and 2 4-dim w_up sub-tiles in parallel!
  const int c8 = tid & 31;
  const int m_init = tid >> 5;
  #pragma unroll
  for (int m = m_init; m < BM; m += 8) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (m < rem) {
      const __half* lp = y_lo_h + static_cast<size_t>(m) * 256u + (c8 << 3);
      if (lo_a16) {
        v = hc_ld_cg_u4(lp);
      } else {
        const __half2 h01 = __halves2half2(hc_ld_cg_half(lp + 0), hc_ld_cg_half(lp + 1));
        const __half2 h23 = __halves2half2(hc_ld_cg_half(lp + 2), hc_ld_cg_half(lp + 3));
        const __half2 h45 = __halves2half2(hc_ld_cg_half(lp + 4), hc_ld_cg_half(lp + 5));
        const __half2 h67 = __halves2half2(hc_ld_cg_half(lp + 6), hc_ld_cg_half(lp + 7));
        v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                       *reinterpret_cast<const uint32_t*>(&h23),
                       *reinterpret_cast<const uint32_t*>(&h45),
                       *reinterpret_cast<const uint32_t*>(&h67));
      }
    }
    *reinterpret_cast<uint4*>(&sm.lo_h()[m][c8 << 3]) = v;
  }
  *reinterpret_cast<uint4*>(&sm.u.up.s_aq[dt_w][s_w][r_w][k_w << 5])        = qa;
  *reinterpret_cast<uint4*>(&sm.u.up.s_aq[dt_w][s_w][r_w][(k_w << 5) | 16]) = qb;
  if (lane < 4) *reinterpret_cast<uint4*>(&sm.u.up.s_as[dt_w][s_w][lane][0]) = sc_u4;
  __syncthreads();

  float ex_up = 0.0f, tl_up = 0.0f;
  hc_up_mma_sig_4d<BM, true, (BM == 8) ? 2 : 4>(
      is_neutr, tbl, rem, s_w, lane,
      sm.lo_h(), sm.u.up.s_aq[dt_w], sm.u.up.s_as[dt_w], sm.u.up.s_sig[dt_w],
      ex_up, tl_up, /*bar_id_base=*/(BM == 8) ? dt_w : (dt_w << 1));
  __syncthreads();

  // 8-warp coalesced Phase-2 epilogue: m = wid (+8 for BM=16), s = lane >> 3, d = lane & 7.
  // Reduction order (xor 16 -> s^2, xor 8 -> s^1) is bit-exact 0-ULP ((v0+v2)+(v1+v3))*0.25f.
  #pragma unroll
  for (int it = 0; it < EP_IT; ++it) {
    const int m = wid + (it << 3);
    if (m < rem) {
      float v = 0.0f;
      if (ep_d_out < hidden) {
        const int s_swiz = (BM == 16) ? (ep_s ^ (m & 3)) : (ep_s ^ (m >> 1));
        const float g = sm.u.up.s_sig[ep_dt][m][s_swiz][ep_dr];
        v = __half2float(xn_reg[it]) * g;
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      if (ep_s == 0 && ep_d_out < hidden) {
        const float o = v * 0.25f;
        const size_t oidx = static_cast<size_t>(m) * hidden + ep_d_out;
        if constexpr (WRITE_F32) {
          if (mixed_f32) mixed_f32[oidx] = o;
        }
        if (mixed_h) {
          mixed_h[oidx] = __float2half_rn(fminf(fmaxf(o, -65000.0f), 65000.0f));
        }
      }
    }
  }
  if constexpr (USE_PDL) {
    __syncthreads();
    strata_pdl_launch_dependents();
  }
  if (is_neutr) warp_record_telemetry(ex_up, tl_up, d_ex, d_tl, CH_HC_SIG_GATE);
}

template <int BM, bool USE_PDL, bool WRITE_F32, int FUSE_COMB = 0>
__host__ static inline int strata_hc_fused_down_up_r16_max_ctas() {
  // [NEW-P2-4] Cache maximum per-SM occupancy (blocks/SM) once across carveouts (SM-count independent),
  // then multiply by live strata_qwen_effective_num_sms() on every call!
  static const int s_bps = []() -> int {
    auto fn = k_m9_hc_fused_down_up_r16_q8p<BM, USE_PDL, WRITE_F32, FUSE_COMB>;
    int best_bps = 0;
    const int carves_8[4]  = {-1, 50, 75, 100};
    const int carves_16[3] = {50, 75, 100};
    const int* cs = (BM == 8) ? carves_8 : carves_16;
    const int  nc = (BM == 8) ? 4 : 3;
    int best_carve = -1;
    for (int i = 0; i < nc; ++i) {
      if (cs[i] >= 0) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cs[i]);
      }
      int bps = 0;
      const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, 256, 0);
      if (err == cudaSuccess && bps > best_bps) {
        best_bps = bps;
        best_carve = cs[i];
      }
    }
    if (best_carve >= 0) {
      (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, best_carve);
    }
    return best_bps;
  }();
  const int sms = strata_qwen_effective_num_sms();
  return (s_bps > 0 && sms > 0) ? (s_bps * sms) : 0;
}
#endif  // !STRATA_HIP_AMD

template <int BM, bool USE_PDL, bool WRITE_F32, bool WUP_AFTER_BAR = false, int FUSE_COMB = 0>
__host__ static inline int strata_hc_fused_down_up_max_ctas() {
  // [NEW-P2-4] Cache per-SM occupancy (blocks/SM) once, multiply by live strata_qwen_effective_num_sms().
  static const int s_bps = []() -> int {
    int bps = 0;
    const cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &bps, k_m9_hc_fused_down_up_q8p<BM, USE_PDL, WRITE_F32, WUP_AFTER_BAR, FUSE_COMB>, 512, 0);
    return (err == cudaSuccess && bps > 0) ? bps : 0;
  }();
  const int sms = strata_qwen_effective_num_sms();
  return (s_bps > 0 && sms > 0) ? (s_bps * sms) : 0;
}

__host__ static inline bool strata_hc_v16_fuse_comb_can_launch(int32_t M, int32_t mode) {
  static const bool s_hc_down_1pass = []() {
    const char* e = getenv("STRATA_HC_DOWN_1PASS");
    return !(e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N'));
  }();
  return strata_hc_v16_fuse_comb_enabled() &&
         (mode == 1 || mode == 2) &&
         s_hc_down_1pass &&
         !strata_no_m9_hc() && !strata_no_hc_turbo() &&
         strata_qwen_effective_num_sms() >= 80 &&
         strata_hc_down_splitk_enabled() &&
         (strata_hc_down_splitk_sk() == 16) &&
         strata_hc_down_r32_b512_enabled() &&
         strata_hc_up_d16_enabled() &&
         strata_hc_fuse_down_up_enabled() &&
         !strata_hc_fuse_wup_after_bar() &&
         M >= 5 && M <= 16;
}

__host__ static inline bool strata_hc_v17_fuse_comb_can_launch(int32_t M, int32_t mode) {
  return strata_hc_v17_fuse_comb_enabled() &&
         (mode == 1 || mode == 2) &&
         !strata_no_m9_hc() && !strata_no_hc_turbo() &&
         strata_qwen_effective_num_sms() >= 80 &&
         M >= 2 && M <= 16;
}

__host__ static inline bool strata_hc_fuse_comb_can_launch(int32_t M, int32_t mode) {
  return strata_hc_v17_fuse_comb_can_launch(M, mode) ||
         strata_hc_v16_fuse_comb_can_launch(M, mode);
}

__host__ static inline bool strata_hc_fuse_comb_occ_ok(
    int32_t M, bool has_inj, bool use_pdl, bool write_f32, int32_t mode) {
  if (!strata_hc_v16_fuse_comb_can_launch(M, mode)) return false;
#ifndef STRATA_HIP_AMD
  if (strata_hc_fuse_b256_enabled()) {
    const int need_r16 = has_inj ? 272 : 256;
    auto check_r16_fc = [&](auto bm_tag, auto pdl_tag, auto wf_tag, auto fc_tag) -> bool {
      return strata_hc_fused_down_up_r16_max_ctas<
          decltype(bm_tag)::value, decltype(pdl_tag)::value, decltype(wf_tag)::value, decltype(fc_tag)::value>() >= need_r16;
    };
    auto check_r16_wf = [&](auto bm_tag, auto pdl_tag, auto fc_tag) -> bool {
      return write_f32 ? check_r16_fc(bm_tag, pdl_tag, std::integral_constant<bool, true>{}, fc_tag)
                       : check_r16_fc(bm_tag, pdl_tag, std::integral_constant<bool, false>{}, fc_tag);
    };
    auto check_r16_pdl = [&](auto bm_tag, auto fc_tag) -> bool {
      return use_pdl ? check_r16_wf(bm_tag, std::integral_constant<bool, true>{}, fc_tag)
                     : check_r16_wf(bm_tag, std::integral_constant<bool, false>{}, fc_tag);
    };
    auto check_r16_bm = [&](auto bm_tag) -> bool {
      return (mode == 1) ? check_r16_pdl(bm_tag, std::integral_constant<int, 1>{})
                         : check_r16_pdl(bm_tag, std::integral_constant<int, 2>{});
    };
    const bool r16_ok = (M <= 8) ? check_r16_bm(std::integral_constant<int, 8>{})
                                 : check_r16_bm(std::integral_constant<int, 16>{});
    if (r16_ok) return true;
  }
#endif
  const int need = has_inj ? 144 : 128;
  auto check_fc = [&](auto bm_tag, auto pdl_tag, auto wf_tag, auto fc_tag) -> bool {
    return strata_hc_fused_down_up_max_ctas<
        decltype(bm_tag)::value, decltype(pdl_tag)::value, decltype(wf_tag)::value, false, decltype(fc_tag)::value>() >= need;
  };
  auto check_wf = [&](auto bm_tag, auto pdl_tag, auto fc_tag) -> bool {
    return write_f32 ? check_fc(bm_tag, pdl_tag, std::integral_constant<bool, true>{}, fc_tag)
                     : check_fc(bm_tag, pdl_tag, std::integral_constant<bool, false>{}, fc_tag);
  };
  auto check_pdl = [&](auto bm_tag, auto fc_tag) -> bool {
    return use_pdl ? check_wf(bm_tag, std::integral_constant<bool, true>{}, fc_tag)
                   : check_wf(bm_tag, std::integral_constant<bool, false>{}, fc_tag);
  };
  auto check_bm = [&](auto bm_tag) -> bool {
    return (mode == 1) ? check_pdl(bm_tag, std::integral_constant<int, 1>{})
                       : check_pdl(bm_tag, std::integral_constant<int, 2>{});
  };
  return (M <= 8) ? check_bm(std::integral_constant<int, 8>{})
                  : check_bm(std::integral_constant<int, 16>{});
}

__host__ static inline bool strata_hc_fuse_comb_args_ok(
    const StrataHcFuseCombArgs* fuse_comb, int32_t hidden) {
  return (fuse_comb != nullptr && (fuse_comb->mode == 1 || fuse_comb->mode == 2) &&
          hidden == 2048 && fuse_comb->y_xn_h != nullptr &&
          fuse_comb->res_hc != nullptr &&
          (fuse_comb->block_out != nullptr ||
           (fuse_comb->mode == 2 && fuse_comb->moe_k > 1 && fuse_comb->moe_k <= 32 &&
            fuse_comb->moe_down_tmp != nullptr && fuse_comb->moe_sel_w != nullptr)) &&
          fuse_comb->inject != nullptr && fuse_comb->next_gamma != nullptr &&
          (fuse_comb->mode == 1 || (fuse_comb->shexp_out != nullptr && fuse_comb->shexp_gate_s != nullptr)) &&
          strata_hc_fuse_comb_enabled());
}

template <int BM>
__host__ static inline bool strata_launch_hc_down_up_q8p(
    const uint8_t* w_down_ptr, int32_t down_rows, int32_t down_rb,
    const uint8_t* w_inj_ptr, int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* x_h, int32_t M,
    float* d_hc_down_tmp, uint32_t* d_hc_down_cnt,
    __half* y_lo_h, float* y_inj, float inv_hc,
    const uint8_t* hc_up_soa_ptr, int32_t hidden,
    float* up_mixed_f32, __half* mixed_h_out,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    cudaStream_t stream,
    const StrataHcFuseCombArgs* fuse_comb = nullptr) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "strata_launch_hc_down_up_q8p supports BM in {4, 8, 16}");
  if (!strata_hc_down_splitk_enabled() || d_hc_down_tmp == nullptr || d_hc_down_cnt == nullptr ||
      hc_up_soa_ptr == nullptr || y_lo_h == nullptr || cols != 8192 || down_rb != 8704 ||
      down_rows != 256 || M < 2 || M > BM || hidden <= 0) {
    return false;
  }
  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr);
  if (has_inj && (inj_rows > 8 || (inj_qtype != GGML_BF16 && inj_qtype != GGML_F32))) {
    return false;
  }
  const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(hc_up_soa_ptr + m9_hc_up_q8p_soa_sc_off(hidden));
  float* inj_arg = has_inj ? y_inj : static_cast<float*>(nullptr);
  const bool use_pdl   = strata_hc_down_splitk_pdl_enabled();
  const bool write_f32 = (up_mixed_f32 != nullptr);
  const int  sk        = strata_hc_down_splitk_sk();
  const bool use_r32   = (sk == 16) && strata_hc_down_r32_b512_enabled();
  const bool use_d16   = strata_hc_up_d16_enabled() && (hidden >= 16);
  const bool try_fuse  = use_r32 && use_d16 && (hidden <= 2048) && strata_hc_fuse_down_up_enabled();
  const bool wup_after = strata_hc_fuse_wup_after_bar();
  const uint32_t fuse_grid = has_inj ? 144u : 128u;

  auto dispatch_pdl_wf = [&](auto pdl_tag, auto wf_tag) -> bool {
    constexpr bool PDL_T = decltype(pdl_tag)::value;
    constexpr bool WF_T  = decltype(wf_tag)::value;
    auto try_launch_fused = [&](auto wup_tag) -> bool {
      constexpr bool WUP_T = decltype(wup_tag)::value;
      if (!try_fuse) return false;
#ifndef STRATA_HIP_AMD
      if constexpr ((BM == 8 || BM == 16) && !WUP_T) {
        if (strata_hc_fuse_b256_enabled()) {
          const uint32_t r16_grid = has_inj ? 272u : 256u;
          const bool r16_comb_ok = strata_hc_v16_fuse_comb_enabled() && strata_hc_fuse_comb_args_ok(fuse_comb, hidden);
          if (fuse_comb != nullptr && (fuse_comb->mode == 1 || fuse_comb->mode == 2)) {
            if (r16_comb_ok) {
              auto launch_r16_fc = [&](auto fc_tag) -> bool {
                constexpr int FC_T = decltype(fc_tag)::value;
                if (strata_hc_fused_down_up_r16_max_ctas<BM, PDL_T, WF_T, FC_T>() < static_cast<int>(r16_grid)) {
                  return false;
                }
                if constexpr (PDL_T) {
                  strata_hc_launch_pdl(
                      k_m9_hc_fused_down_up_r16_q8p<BM, true, WF_T, FC_T>, dim3(r16_grid), dim3(256), 0, stream,
                      w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                      cols, static_cast<const __half*>(nullptr), M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                      hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                      is_neutr, tbl, d_ex, d_tl, *fuse_comb);
                } else {
                  k_m9_hc_fused_down_up_r16_q8p<BM, false, WF_T, FC_T><<<dim3(r16_grid), dim3(256), 0, stream>>>(
                      w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                      cols, static_cast<const __half*>(nullptr), M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                      hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                      is_neutr, tbl, d_ex, d_tl, *fuse_comb);
                }
                return true;
              };
              if (fuse_comb->mode == 1 ? launch_r16_fc(std::integral_constant<int, 1>{})
                                       : launch_r16_fc(std::integral_constant<int, 2>{})) {
                return true;
              }
            }
          } else if (strata_hc_fused_down_up_r16_max_ctas<BM, PDL_T, WF_T, 0>() >= static_cast<int>(r16_grid)) {
            const StrataHcFuseCombArgs no_comb{};
            if constexpr (PDL_T) {
              strata_hc_launch_pdl(
                  k_m9_hc_fused_down_up_r16_q8p<BM, true, WF_T, 0>, dim3(r16_grid), dim3(256), 0, stream,
                  w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                  cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                  hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                  is_neutr, tbl, d_ex, d_tl, no_comb);
            } else {
              k_m9_hc_fused_down_up_r16_q8p<BM, false, WF_T, 0><<<dim3(r16_grid), dim3(256), 0, stream>>>(
                  w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                  cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                  hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                  is_neutr, tbl, d_ex, d_tl, no_comb);
            }
            return true;
          }
        }
      }
#endif
      if constexpr ((BM == 8 || BM == 16) && !WUP_T) {
        if (strata_hc_v16_fuse_comb_enabled() && strata_hc_fuse_comb_args_ok(fuse_comb, hidden)) {
          auto launch_fc = [&](auto fc_tag) -> bool {
            constexpr int FC_T = decltype(fc_tag)::value;
            if (strata_hc_fused_down_up_max_ctas<BM, PDL_T, WF_T, false, FC_T>() < static_cast<int>(fuse_grid)) {
              return false;
            }
            if constexpr (PDL_T) {
              strata_hc_launch_pdl(
                  k_m9_hc_fused_down_up_q8p<BM, true, WF_T, false, FC_T>, dim3(fuse_grid), dim3(512), 0, stream,
                  w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                  cols, static_cast<const __half*>(nullptr), M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                  hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                  is_neutr, tbl, d_ex, d_tl, *fuse_comb);
            } else {
              k_m9_hc_fused_down_up_q8p<BM, false, WF_T, false, FC_T><<<dim3(fuse_grid), dim3(512), 0, stream>>>(
                  w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
                  cols, static_cast<const __half*>(nullptr), M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
                  hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
                  is_neutr, tbl, d_ex, d_tl, *fuse_comb);
            }
            return true;
          };
          if (fuse_comb->mode == 1 ? launch_fc(std::integral_constant<int, 1>{})
                                   : launch_fc(std::integral_constant<int, 2>{})) {
            return true;
          }
        }
      }
      if (strata_hc_fused_down_up_max_ctas<BM, PDL_T, WF_T, WUP_T, 0>() < static_cast<int>(fuse_grid)) {
        return false;
      }
      const StrataHcFuseCombArgs no_comb{};
      if constexpr (PDL_T) {
        strata_hc_launch_pdl(
            k_m9_hc_fused_down_up_q8p<BM, true, WF_T, WUP_T, 0>, dim3(fuse_grid), dim3(512), 0, stream,
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
            is_neutr, tbl, d_ex, d_tl, no_comb);
      } else {
        k_m9_hc_fused_down_up_q8p<BM, false, WF_T, WUP_T, 0><<<dim3(fuse_grid), dim3(512), 0, stream>>>(
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            hc_up_soa_ptr, sc_ptr, hidden, WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
            is_neutr, tbl, d_ex, d_tl, no_comb);
      }
      return true;
    };
    if (wup_after ? try_launch_fused(std::integral_constant<bool, true>{})
                  : try_launch_fused(std::integral_constant<bool, false>{})) {
      return true;
    }
    if (use_r32) {
      const dim3 g_dn(has_inj ? 9u : 8u, 16u, 1u);
      if constexpr (PDL_T) {
        strata_hc_launch_pdl(
            k_m9_hc_down_q8p_splitk_r32_b512<BM, true>, g_dn, dim3(512), 0, stream,
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl);
      } else {
        k_m9_hc_down_q8p_splitk_r32_b512<BM, false><<<g_dn, dim3(512), 0, stream>>>(
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl);
      }
    } else {
      const dim3 g_dn(has_inj ? 33u : 32u, static_cast<uint32_t>(sk), 1u);
      if constexpr (PDL_T) {
        strata_hc_launch_pdl(
            k_m9_hc_down_q8p_splitk_f32l1<BM, true>, g_dn, dim3(256), 0, stream,
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl);
      } else {
        k_m9_hc_down_q8p_splitk_f32l1<BM, false><<<g_dn, dim3(256), 0, stream>>>(
            w_down_ptr, down_rows, down_rb, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
            cols, x_h, M, d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl);
      }
    }
    const dim3 g_up = use_d16 ? m9_hc_up_q8p_soa_tc_d16_grid(hidden) : m9_hc_up_q8p_soa_tc_grid(hidden);
    if constexpr (PDL_T) {
      strata_hc_launch_pdl(
          k_m9_hc_up_q8p_soa_tc<BM, true, true, WF_T>, g_up, dim3(128), 0, stream,
          hc_up_soa_ptr, sc_ptr, hidden, M, y_lo_h, x_h,
          WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
          is_neutr, tbl, d_ex, d_tl);
    } else {
      k_m9_hc_up_q8p_soa_tc<BM, true, false, WF_T><<<g_up, dim3(128), 0, stream>>>(
          hc_up_soa_ptr, sc_ptr, hidden, M, y_lo_h, x_h,
          WF_T ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
          is_neutr, tbl, d_ex, d_tl);
    }
    return true;
  };

  if (use_pdl) {
    if (write_f32) return dispatch_pdl_wf(std::integral_constant<bool, true>{},  std::integral_constant<bool, true>{});
    else           return dispatch_pdl_wf(std::integral_constant<bool, true>{},  std::integral_constant<bool, false>{});
  } else {
    if (write_f32) return dispatch_pdl_wf(std::integral_constant<bool, false>{}, std::integral_constant<bool, true>{});
    else           return dispatch_pdl_wf(std::integral_constant<bool, false>{}, std::integral_constant<bool, false>{});
  }
}

// =============================================================================
// 2G-V17.3. 2-Kernel PDL Register-Native MMA HyperConnection Q8_P (0.000000 KL)
//   - Load-time repack: AoS Q8_P [rows, cols] -> MMA-fragment-native tiles of
//     1088 B = 1024 B q_mma (32 lanes x uint4 qa,qb) + 64 B sc_mma (8 x uint2).
//   - Kernel 1 (k_v17_hc_down_q8p_mma_reg<BM, USE_PDL, FUSE_COMB>, BM in {4,8,16}):
//     * grid=256 ALWAYS (w_inj folded into rg==15 reusing staged SMEM s_x:
//       exact 2.00 CTAs/SM on 128-SM 4090, 16 fewer 2-CTA SMs on 170-SM 5090,
//       16 fewer 4-CTA SMs on 82-SM 3090, eliminates 17th 128 KiB x_src read!).
//     * Phase-0 1-CTA/(m,s) Combine+RMSNorm (FUSE_COMB=1 attn->ffn, FUSE_COMB=2
//       moe+shexp->next_attn incl. unrolled K=8 moe_weighted_reduce): placed on
//       Wave-1 1-CTA SMs (bx=96..159, disjoint from rg==15 for M<=15), ZERO
//       sq_cnt/sq_ir cross-CTA spin-wait barrier, exact 0-ULP 16-warp sequential
//       FP32 sum order, 4x less comb_ready atomic contention (M vs 4*M) + early
//       nanosleep backoff; 100% of w_down_mma prefetched before strata_pdl_wait()
//       on all non-producer CTAs (87.5% @ M=8, 94-98% @ M=1..4!).
//     * Single-pass 512-col cp.async (.ca / L2-coherent .cg) s_x[BM][520] staging
//       + disjoint s_red on BM<=8 (cuts Phase-1 syncs 7 -> 4!) + BM=4 warp-split
//       128-thr SK16 reduce + eval1_silu_flat_l1_nofb + early PDL overlap.
//   - Kernel 2 (k_v17_hc_up_q8p_mma_reg<BM, WRITE_F32, USE_PDL>, BM in {4,8,16}):
//     * Wave-balanced grid (STRATA_HC_V17_UP_BAL=1 default: 340 CTAs = 2*170 on
//       5090 cutting peak tiles/SM 4->3 on 168 SMs, 328 = 4*82 on 3090 killing
//       the 4th-wave tail, 256 = 2*128 on 4090), <=2 tiles/CTA so 100% of
//       w_up_mma prefetches BEFORE strata_pdl_wait().
//     * Overlapped cp.async.ca s_lo_h + transposed s_sc[2][16][8] (1x LDS.128 +
//       4x __half22float2) + single-pass uint4/uint2 xn_h loads (2x fewer L2
//       sector requests, prefetched before MMA).
//     * Double-buffered s_bd[2] on BM<=8 (2 total __syncthreads() vs 4, frees
//       qa1/qb1 before epilogue; 100%-active single-pass 2-tile BM=4 epilogue
//       & 2x-ILP BM=8 epilogue) + coalesced uint4/float4 stores + PDL launch.
// =============================================================================

__host__ static inline bool strata_hc_v17_up_bal_enabled() {
  // V17.3: Wave-balanced grid for k_v17_hc_up_q8p_mma_reg (340 on 5090, 328 on 3090, 256 on 4090).
  // Default ON; override STRATA_HC_V17_UP_BAL=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_V17_UP_BAL");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

__host__ static inline bool strata_hc_v17_m1_enabled() {
  // V17.3: Extend V17 2K + FUSE_COMB (BM=4) to M==1 decode rounds.
  // Default ON; override STRATA_HC_V17_M1=0|1.
  static const bool v = []() {
    const char* ev = getenv("STRATA_HC_V17_M1");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return v;
}

__host__ static inline bool strata_hc_v17_fuse_comb_m_ok(int32_t M, int32_t mode) {
  const int32_t m_min = strata_hc_v17_m1_enabled() ? 1 : 2;
  if (M < m_min || M > 16) return false;
  return strata_hc_v17_fuse_comb_can_launch((M < 2) ? 2 : M, mode);
}

__host__ static inline dim3 strata_hc_v17_up_grid(int32_t hidden) {
  const int32_t n_dt4 = (hidden + 3) >> 2;
  const int32_t min_g = (n_dt4 + 1) >> 1;  // <= 2 dt4 tiles/CTA
  if (!strata_hc_v17_up_bal_enabled() || min_g <= 0) {
    return dim3(static_cast<uint32_t>(std::max<int32_t>(1, min_g)), 1u, 1u);
  }
  const int32_t sms = strata_qwen_effective_num_sms();
  if (sms <= 0) return dim3(static_cast<uint32_t>(min_g), 1u, 1u);
  const int32_t mult = (min_g + sms - 1) / sms;
  const int32_t g    = std::min<int32_t>(n_dt4, mult * sms);
  return dim3(static_cast<uint32_t>(std::max<int32_t>(min_g, g)), 1u, 1u);
}

__device__ __forceinline__ void hc_cp_async_cg_16_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(s_addr), "l"(gmem_ptr), "r"(src_bytes));
#else
  if (src_bytes > 0) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
  else               *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

template <int FUSE_COMB>
struct V17HcDownPhase0Smem {
  alignas(16) float4 s_v[4][128];  // 8,192 B (128-bit bank-free Phase-0 v0 staging)
  float s_sq[16];                  //    64 B (exact 16-warp sequential sum order)
  float s_ir;                      //     4 B
};

template <>
struct V17HcDownPhase0Smem<0> {
  uint32_t unused;
};

template <int BM>
struct V17HcDownPhase1Smem {
  alignas(16) __half s_x_buf[BM][520];         // BM=4: 4,160 B; BM=8: 8,320 B (bank-free!)
  alignas(16) float  s_red_buf[4][16][BM + 1]; // BM=4: 1,280 B; BM=8: 2,304 B (disjoint!)
  __device__ __forceinline__ __half (&s_x())[BM][520] { return s_x_buf; }
  __device__ __forceinline__ float  (&s_red())[4][16][BM + 1] { return s_red_buf; }
};

template <>
struct V17HcDownPhase1Smem<16> {
  alignas(16) union {
    __half s_x_buf[16][520];       // 16,640 B (bank-free!)
    float  s_red_buf[4][16][17];   //  4,352 B (aliased to stay <= 5 CTAs/SM in 99 KiB SMEM!)
  } u;
  __device__ __forceinline__ __half (&s_x())[16][520] { return u.s_x_buf; }
  __device__ __forceinline__ float  (&s_red())[4][16][17] { return u.s_red_buf; }
};

template <int BM, int FUSE_COMB>
union V17HcDownSmem {
  V17HcDownPhase0Smem<FUSE_COMB> comb;
  V17HcDownPhase1Smem<BM>        p1;
};

__device__ __forceinline__ uint32_t v17_pack2x2_u8(const uint8_t* p, int off0, int off1) {
  const uint32_t b0 = static_cast<uint32_t>(p[off0 + 0]);
  const uint32_t b1 = static_cast<uint32_t>(p[off0 + 1]);
  const uint32_t b2 = static_cast<uint32_t>(p[off1 + 0]);
  const uint32_t b3 = static_cast<uint32_t>(p[off1 + 1]);
  return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__global__ __launch_bounds__(256)
void k_v17_repack_q8p_down_to_mma(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int32_t rows, int32_t cols) {
  if (src == nullptr || dst == nullptr || rows <= 0 || cols <= 0 ||
      (rows & 15) != 0 || (cols & 63) != 0) {
    return;
  }
  const int n_rg16  = rows >> 4;
  const int n_kpair = cols >> 6;
  const int n_tiles = n_rg16 * n_kpair;
  const size_t row_bytes = static_cast<size_t>(q8p_row_bytes(cols));
  const size_t sc_off    = static_cast<size_t>(q8p_scale_off(cols));
  const int lane = static_cast<int>(threadIdx.x) & 31;

  auto repack_tile = [&](int tile_id, int rg16, int kpair) {
    uint8_t* const tile_dst = dst + static_cast<size_t>(tile_id) * 1088ULL;
    const int blk0 = kpair << 1;
    const int blk1 = blk0 + 1;
    const int grp  = lane >> 2;
    const int t4   = lane & 3;
    const int r0   = (rg16 << 4) + grp;
    const int r1   = r0 + 8;
    const uint8_t* const sr0 = src + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* const sr1 = src + static_cast<size_t>(r1) * row_bytes;
    const int c0 = (blk0 << 5) + (t4 << 1);
    const int c1 = (blk1 << 5) + (t4 << 1);

    uint4 qa, qb;
    qa.x = v17_pack2x2_u8(sr0, c0 +  0, c0 +  8);
    qa.y = v17_pack2x2_u8(sr1, c0 +  0, c0 +  8);
    qa.z = v17_pack2x2_u8(sr0, c0 + 16, c0 + 24);
    qa.w = v17_pack2x2_u8(sr1, c0 + 16, c0 + 24);
    qb.x = v17_pack2x2_u8(sr0, c1 +  0, c1 +  8);
    qb.y = v17_pack2x2_u8(sr1, c1 +  0, c1 +  8);
    qb.z = v17_pack2x2_u8(sr0, c1 + 16, c1 + 24);
    qb.w = v17_pack2x2_u8(sr1, c1 + 16, c1 + 24);
    *reinterpret_cast<uint4*>(tile_dst + (lane << 5) +  0) = qa;
    *reinterpret_cast<uint4*>(tile_dst + (lane << 5) + 16) = qb;

    if (lane < 8) {
      const int gr0 = (rg16 << 4) + lane;
      const int gr1 = gr0 + 8;
      const uint16_t* const sp0 = reinterpret_cast<const uint16_t*>(
          src + static_cast<size_t>(gr0) * row_bytes + sc_off);
      const uint16_t* const sp1 = reinterpret_cast<const uint16_t*>(
          src + static_cast<size_t>(gr1) * row_bytes + sc_off);
      uint2 sc_u2;
      sc_u2.x = static_cast<uint32_t>(sp0[blk0]) | (static_cast<uint32_t>(sp0[blk1]) << 16);
      sc_u2.y = static_cast<uint32_t>(sp1[blk0]) | (static_cast<uint32_t>(sp1[blk1]) << 16);
      *reinterpret_cast<uint2*>(tile_dst + 1024u + (lane << 3)) = sc_u2;
    }
  };

  if (gridDim.y > 1u && blockDim.x == 32u) {
    int rg16 = -1, kpair = -1;
    if (static_cast<int>(gridDim.x) == n_kpair && static_cast<int>(gridDim.y) == n_rg16) {
      kpair = static_cast<int>(blockIdx.x);
      rg16  = static_cast<int>(blockIdx.y);
    } else if (static_cast<int>(gridDim.x) == n_rg16 && static_cast<int>(gridDim.y) == n_kpair) {
      rg16  = static_cast<int>(blockIdx.x);
      kpair = static_cast<int>(blockIdx.y);
    } else {
      return;
    }
    repack_tile(rg16 * n_kpair + kpair, rg16, kpair);
    return;
  }

  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int warps_p_blk = static_cast<int>(blockDim.x) >> 5;
  if (warps_p_blk <= 0) return;
  const int total_warps = static_cast<int>(gridDim.x) * warps_p_blk;
  const int start_tile  = static_cast<int>(blockIdx.x) * warps_p_blk + warp_in_blk;
  for (int tile_id = start_tile; tile_id < n_tiles; tile_id += total_warps) {
    const int rg16  = tile_id / n_kpair;
    const int kpair = tile_id - rg16 * n_kpair;
    repack_tile(tile_id, rg16, kpair);
  }
}

__global__ __launch_bounds__(256)
void k_v17_repack_q8p_up_to_mma(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int32_t rows, int32_t cols) {
  if (src == nullptr || dst == nullptr || rows <= 0 || cols <= 0 ||
      (rows & 15) != 0 || (cols & 63) != 0) {
    return;
  }
  const int H       = rows >> 2;
  const int n_rg16  = rows >> 4;  // H / 4
  const int n_kpair = cols >> 6;  // 4 for cols == 256
  const int n_tiles = n_rg16 * n_kpair;
  const size_t row_bytes = static_cast<size_t>(q8p_row_bytes(cols));
  const size_t sc_off    = static_cast<size_t>(q8p_scale_off(cols));
  const int lane = static_cast<int>(threadIdx.x) & 31;

  auto repack_tile = [&](int tile_id, int dt4, int kpair) {
    uint8_t* const tile_dst = dst + static_cast<size_t>(tile_id) * 1088ULL;
    const int blk0 = kpair << 1;
    const int blk1 = blk0 + 1;
    const int grp  = lane >> 2;   // r_loc0 = grp (0..7), r_loc1 = grp + 8 (8..15)
    const int t4   = lane & 3;
    const int s0   = grp >> 2;    // 0 or 1
    const int d0   = grp & 3;     // 0..3
    const int r0   = s0 * H + (dt4 << 2) + d0;
    const int r1   = (s0 + 2) * H + (dt4 << 2) + d0;
    const uint8_t* const sr0 = src + static_cast<size_t>(r0) * row_bytes;
    const uint8_t* const sr1 = src + static_cast<size_t>(r1) * row_bytes;
    const int c0 = (blk0 << 5) + (t4 << 1);
    const int c1 = (blk1 << 5) + (t4 << 1);

    uint4 qa, qb;
    qa.x = v17_pack2x2_u8(sr0, c0 +  0, c0 +  8);
    qa.y = v17_pack2x2_u8(sr1, c0 +  0, c0 +  8);
    qa.z = v17_pack2x2_u8(sr0, c0 + 16, c0 + 24);
    qa.w = v17_pack2x2_u8(sr1, c0 + 16, c0 + 24);
    qb.x = v17_pack2x2_u8(sr0, c1 +  0, c1 +  8);
    qb.y = v17_pack2x2_u8(sr1, c1 +  0, c1 +  8);
    qb.z = v17_pack2x2_u8(sr0, c1 + 16, c1 + 24);
    qb.w = v17_pack2x2_u8(sr1, c1 + 16, c1 + 24);
    *reinterpret_cast<uint4*>(tile_dst + (lane << 5) +  0) = qa;
    *reinterpret_cast<uint4*>(tile_dst + (lane << 5) + 16) = qb;

    if (lane < 8) {
      const int sg0 = lane >> 2;
      const int dg0 = lane & 3;
      const int gr0 = sg0 * H + (dt4 << 2) + dg0;
      const int gr1 = (sg0 + 2) * H + (dt4 << 2) + dg0;
      const uint16_t* const sp0 = reinterpret_cast<const uint16_t*>(
          src + static_cast<size_t>(gr0) * row_bytes + sc_off);
      const uint16_t* const sp1 = reinterpret_cast<const uint16_t*>(
          src + static_cast<size_t>(gr1) * row_bytes + sc_off);
      uint2 sc_u2;
      sc_u2.x = static_cast<uint32_t>(sp0[blk0]) | (static_cast<uint32_t>(sp0[blk1]) << 16);
      sc_u2.y = static_cast<uint32_t>(sp1[blk0]) | (static_cast<uint32_t>(sp1[blk1]) << 16);
      *reinterpret_cast<uint2*>(tile_dst + 1024u + (lane << 3)) = sc_u2;
    }
  };

  if (gridDim.y > 1u && blockDim.x == 32u) {
    int dt4 = -1, kpair = -1;
    if (static_cast<int>(gridDim.x) == n_kpair && static_cast<int>(gridDim.y) == n_rg16) {
      kpair = static_cast<int>(blockIdx.x);
      dt4   = static_cast<int>(blockIdx.y);
    } else if (static_cast<int>(gridDim.x) == n_rg16 && static_cast<int>(gridDim.y) == n_kpair) {
      dt4   = static_cast<int>(blockIdx.x);
      kpair = static_cast<int>(blockIdx.y);
    } else {
      return;
    }
    repack_tile(dt4 * n_kpair + kpair, dt4, kpair);
    return;
  }

  const int warp_in_blk = static_cast<int>(threadIdx.x) >> 5;
  const int warps_p_blk = static_cast<int>(blockDim.x) >> 5;
  if (warps_p_blk <= 0) return;
  const int total_warps = static_cast<int>(gridDim.x) * warps_p_blk;
  const int start_tile  = static_cast<int>(blockIdx.x) * warps_p_blk + warp_in_blk;
  for (int tile_id = start_tile; tile_id < n_tiles; tile_id += total_warps) {
    const int dt4   = tile_id / n_kpair;
    const int kpair = tile_id - dt4 * n_kpair;
    repack_tile(tile_id, dt4, kpair);
  }
}

template <int BM, bool USE_PDL = true, int FUSE_COMB = 0>
__global__ __launch_bounds__(128, (BM <= 8) ? 6 : 5)
void k_v17_hc_down_q8p_mma_reg(
    const uint8_t* __restrict__ w_down_mma,
    const uint8_t* __restrict__ w_inj_ptr, int32_t inj_rows, int32_t inj_rb,
    const __half* __restrict__ x_h, int32_t M,
    float* __restrict__ y_tmp, uint32_t* __restrict__ d_cnt,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    StrataHcFuseCombArgs comb = StrataHcFuseCombArgs{}) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_v17_hc_down_q8p_mma_reg supports BM in {4, 8, 16}");
  static_assert(FUSE_COMB == 0 || FUSE_COMB == 1 || FUSE_COMB == 2, "FUSE_COMB must be 0, 1, or 2");
  const __half* const x_src = (FUSE_COMB != 0) ? comb.y_xn_h : x_h;
  if (M <= 0 || M > BM || w_down_mma == nullptr || x_src == nullptr ||
      y_tmp == nullptr || d_cnt == nullptr || y_lo_h == nullptr) {
    return;
  }
  if constexpr (FUSE_COMB != 0) {
    const bool moe_red_ok = (FUSE_COMB == 2) && (comb.moe_k > 1) && (comb.moe_k <= 32) &&
                            (comb.moe_down_tmp != nullptr) && (comb.moe_sel_w != nullptr);
    if (comb.mode != FUSE_COMB ||
        comb.res_hc == nullptr || (comb.block_out == nullptr && !moe_red_ok) ||
        comb.inject == nullptr || comb.next_gamma == nullptr || comb.y_xn_h == nullptr ||
        (FUSE_COMB == 2 && (comb.shexp_out == nullptr || comb.shexp_gate_s == nullptr))) {
      return;
    }
  }
  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const bool has_inj = (eff_inj > 0);
  if (has_inj && eff_inj > 4) return;
  if (gridDim.x != 256u) return;

  const int  bx      = static_cast<int>(blockIdx.x);  // 0..255
  const int  rg      = bx & 15;                       // 0..15 (16 rows/group)
  const int  sk      = bx >> 4;                       // 0..15 (512 cols/slice)
  const bool do_inj  = has_inj && (rg == 15);
  const bool is_prod = (FUSE_COMB != 0) && (sk >= 6 && sk <= 9) && (rg < M);

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_src) & 15u) == 0u);
  const bool inj_a16 = do_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  alignas(4) __shared__ int s_last;
  alignas(4) __shared__ int s_last_inj;
  alignas(16) __shared__ V17HcDownSmem<BM, FUSE_COMB> sm;

  // Issue evict-first weight + scale loads BEFORE strata_pdl_wait().
  // All 256 CTAs prefetch half 0; non-producers (100% when FUSE_COMB==0, 87.5% @ M=8, 94-98% @ M=1..4)
  // ALSO prefetch half 1 ahead of strata_pdl_wait(). Producers prefetch half 1 immediately after Phase 0
  // so Phase 0 stays strictly zero-spill across sm_86/sm_89/sm_120a/sm_121a.
  uint4 qa0 = make_uint4(0u, 0u, 0u, 0u), qb0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 qa1 = make_uint4(0u, 0u, 0u, 0u), qb1 = make_uint4(0u, 0u, 0u, 0u);
  uint2 sc0 = make_uint2(0u, 0u), sc1 = make_uint2(0u, 0u);
  if constexpr (FUSE_COMB == 0) { (void)comb; }
  {
    const int kpair0 = (sk << 3) + wid;  // 0..127 (half 0: cols sk*512 .. sk*512+255)
    const uint8_t* const tile_ptr0 =
        w_down_mma + (static_cast<size_t>(rg) * 128u + static_cast<size_t>(kpair0)) * 1088u;
    ld_global_evict_first_256b(tile_ptr0 + (lane << 5), qa0, qb0);
    if (lane < 8) {
      sc0 = ld_global_evict_first_u2(tile_ptr0 + 1024u + (lane << 3), ef_pol);
    }
    if (!is_prod) {
      const int kpair1 = (sk << 3) + 4 + wid;  // half 1: cols sk*512+256 .. sk*512+511
      const uint8_t* const tile_ptr1 =
          w_down_mma + (static_cast<size_t>(rg) * 128u + static_cast<size_t>(kpair1)) * 1088u;
      ld_global_evict_first_256b(tile_ptr1 + (lane << 5), qa1, qb1);
      if (lane < 8) {
        sc1 = ld_global_evict_first_u2(tile_ptr1 + 1024u + (lane << 3), ef_pol);
      }
    }
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  // Phase 0 (STRATA_HC_V17_FUSE_COMB=1): 1-CTA/(m,s) Combine+RMSNorm on Wave-1 1-CTA SMs (bx=96..159).
  // Eliminates sq_cnt/sq_ir cross-CTA spin-wait barrier & sq_buf traffic; exact 0-ULP 16-warp sequential
  // FP32 sum order matching k_hc_combine_rmsnorm_f4_batch_t<512>; 4x less comb_ready contention (M vs 4*M).
  // d_cnt layout (33 x 32 u32 = 4224 B):
  //   0..15:  dn rg Split-K16 counters (self-reset)
  //   23..26: comb_ready[0..3] (4 lines, 0 -> M, reset by comb_reset_cnt winner)
  //   32:     word 0 = folded w_inj Split-K16 counter (self-reset), word 16 = comb_reset_cnt (self-reset)
  // y_tmp layout:
  //   [0..65535]:     SK=16 HC_DOWN partials (BM=4: 16,384; BM=8: 32,768; BM=16: 65,536)
  //   [65536..67583]: SK=16 w_inj partials (2,048 floats)
  if constexpr (FUSE_COMB != 0) {
    if (is_prod) {
      const int m_c = rg;      // 0..M-1
      const int s_c = sk - 6;  // 0..3
      const size_t row4 = (static_cast<size_t>(m_c) * 4u + static_cast<size_t>(s_c)) * 512u;
      float4* const rh4 = reinterpret_cast<float4*>(comb.res_hc) + row4;

      float ws = 0.0f, sg = 0.0f, wk_single = 1.0f;
      if constexpr (FUSE_COMB == 1) { (void)sg; (void)wk_single; }
      if (lane == 0) {
        float ex_i = 0.0f, tl_i = 0.0f;
        const float x_inj = __ldg(comb.inject + m_c * 4 + s_c);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
        ws = 2.0f * ((tbl.direct != nullptr && c_spline_meta[TBL_SIGMOID].is_log == 0)
            ? eval1_sigmoid_direct_l1_nofb(is_neutr, x_inj, sig_r, tbl, &ex_i, &tl_i)
            : eval_sigmoid(is_neutr, tbl, x_inj, &ex_i, &tl_i));
#else
        ws = 2.0f * eval_sigmoid(is_neutr, tbl, x_inj, &ex_i, &tl_i);
#endif
        if (is_neutr && wid == 0) {
          if (ex_i != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex_i);
          if (tl_i != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl_i);
        }
        if constexpr (FUSE_COMB == 2) {
          sg = __ldg(comb.shexp_gate_s + m_c);
          if (comb.moe_k <= 1 && comb.moe_w != nullptr) wk_single = __ldg(comb.moe_w + m_c);
        }
      }
      ws = __shfl_sync(0xFFFFFFFFu, ws, 0);
      float my_w = 0.0f;
      bool use_moe_red = false;
      if constexpr (FUSE_COMB == 2) {
        sg = __shfl_sync(0xFFFFFFFFu, sg, 0);
        wk_single = __shfl_sync(0xFFFFFFFFu, wk_single, 0);
        use_moe_red = (comb.moe_k > 1 && comb.moe_down_tmp != nullptr && comb.moe_sel_w != nullptr);
        if (use_moe_red && lane < comb.moe_k) {
          my_w = __ldg(comb.moe_sel_w + static_cast<size_t>(m_c) * static_cast<size_t>(comb.moe_k) + lane);
        }
      } else {
        (void)my_w; (void)use_moe_red;
      }

      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int j = (p << 7) + tid;
        float4 v0;
        if constexpr (FUSE_COMB == 1) {
          float4 b;
          if (comb.block_out_is_fp16) {
            const uint2 bu = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(comb.block_out) + static_cast<size_t>(m_c) * 2048u) + j);
            const float2 b01 = __half22float2(*reinterpret_cast<const __half2*>(&bu.x));
            const float2 b23 = __half22float2(*reinterpret_cast<const __half2*>(&bu.y));
            b = make_float4(b01.x, b01.y, b23.x, b23.y);
          } else {
            b = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + j);
          }
          const float4 r = rh4[j];
          v0.x = fmaf(b.x, ws, r.x);
          v0.y = fmaf(b.y, ws, r.y);
          v0.z = fmaf(b.z, ws, r.z);
          v0.w = fmaf(b.w, ws, r.w);
        } else {
          float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
          if (use_moe_red) {
            const float4* const dm4 = reinterpret_cast<const float4*>(comb.moe_down_tmp) +
                                      static_cast<size_t>(m_c) * static_cast<size_t>(comb.moe_k) * 512u + j;
            if (comb.moe_k == 8) {
              #pragma unroll
              for (int k = 0; k < 8; ++k) {
                const float wk = __shfl_sync(0xFFFFFFFFu, my_w, k);
                if (wk != 0.0f) {
                  const float4 dv = __ldg(dm4 + static_cast<size_t>(k) * 512u);
                  t0 = fmaf(wk, dv.x, t0);
                  t1 = fmaf(wk, dv.y, t1);
                  t2 = fmaf(wk, dv.z, t2);
                  t3 = fmaf(wk, dv.w, t3);
                }
              }
            } else {
              for (int k = 0; k < comb.moe_k; ++k) {
                const float wk = __shfl_sync(0xFFFFFFFFu, my_w, k);
                if (wk != 0.0f) {
                  const float4 dv = __ldg(dm4 + static_cast<size_t>(k) * 512u);
                  t0 = fmaf(wk, dv.x, t0);
                  t1 = fmaf(wk, dv.y, t1);
                  t2 = fmaf(wk, dv.z, t2);
                  t3 = fmaf(wk, dv.w, t3);
                }
              }
            }
          } else if (wk_single != 0.0f) {
            const float4 dv = __ldg(reinterpret_cast<const float4*>(comb.block_out) + static_cast<size_t>(m_c) * 512u + j);
            t0 = fmaf(wk_single, dv.x, t0);
            t1 = fmaf(wk_single, dv.y, t1);
            t2 = fmaf(wk_single, dv.z, t2);
            t3 = fmaf(wk_single, dv.w, t3);
          }
          float4 sv;
          if (comb.shexp_out_is_fp16) {
            const uint2 su = __ldg(reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(comb.shexp_out) + static_cast<size_t>(m_c) * 2048u) + j);
            const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&su.x));
            const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&su.y));
            sv = make_float4(s01.x, s01.y, s23.x, s23.y);
          } else {
            sv = __ldg(reinterpret_cast<const float4*>(comb.shexp_out) + static_cast<size_t>(m_c) * 512u + j);
          }
          t0 = fmaf(sv.x, sg, t0);
          t1 = fmaf(sv.y, sg, t1);
          t2 = fmaf(sv.z, sg, t2);
          t3 = fmaf(sv.w, sg, t3);
          const float4 r = rh4[j];
          v0.x = fmaf(t0, ws, r.x);
          v0.y = fmaf(t1, ws, r.y);
          v0.z = fmaf(t2, ws, r.z);
          v0.w = fmaf(t3, ws, r.w);
        }
        rh4[j] = v0;
        sm.comb.s_v[p][tid] = v0;
        const float sq_p = warp_reduce_sum(fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w, 0.0f)))));
        if (lane == 0) sm.comb.s_sq[(p << 2) | wid] = sq_p;
      }
      __syncthreads();

      if (tid == 0) {
        // Exact 0-ULP sequential 16-warp FP32 sum order matching k_hc_combine_rmsnorm_f4_batch_t<512>.
        float tot_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) tot_sq += sm.comb.s_sq[w];
        const float mean_sq = tot_sq / 2048.0f + comb.eps;
        float ex_r = 0.0f, tl_r = 0.0f;
        const float ir_val = eval_rsqrt(is_neutr, tbl, mean_sq, &ex_r, &tl_r);
        if (is_neutr) {
          if (ex_r != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex_r);
          if (tl_r != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl_r);
        }
        sm.comb.s_ir = ir_val;
      }
      __syncthreads();

      const float ir = sm.comb.s_ir;
      const float4* const gg4 = reinterpret_cast<const float4*>(comb.next_gamma) + static_cast<size_t>(s_c) * 512u;
      uint2* const y_out = reinterpret_cast<uint2*>(comb.y_xn_h) + row4;
      #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const int j = (p << 7) + tid;
        const float4 v0  = sm.comb.s_v[p][tid];
        const float4 rg0 = __ldg(gg4 + j);
        const float4 o0  = make_float4(v0.x * ir * rg0.x, v0.y * ir * rg0.y, v0.z * ir * rg0.z, v0.w * ir * rg0.w);
        const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o0.x, -65000.0f), 65000.0f), fminf(fmaxf(o0.y, -65000.0f), 65000.0f));
        const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o0.z, -65000.0f), 65000.0f), fminf(fmaxf(o0.w, -65000.0f), 65000.0f));
        y_out[j] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
      }
      __syncthreads();
      if (tid == 0) {
        hc_atomic_add_acq_rel_u32(d_cnt + ((23u + static_cast<uint32_t>(s_c)) << 5));
      }

      // Phase-0 regs are now dead; issue half-1 w_down_mma prefetch before comb_ready wait.
      const int kpair1 = (sk << 3) + 4 + wid;
      const uint8_t* const tile_ptr1 =
          w_down_mma + (static_cast<size_t>(rg) * 128u + static_cast<size_t>(kpair1)) * 1088u;
      ld_global_evict_first_256b(tile_ptr1 + (lane << 5), qa1, qb1);
      if (lane < 8) {
        sc1 = ld_global_evict_first_u2(tile_ptr1 + 1024u + (lane << 3), ef_pol);
      }
    }

    // Per-stream consumer wait: sk=0..3->s=0, 4..7->s=1, 8..11->s=2, 12..15->s=3 (M arrivals/stream).
    const int my_sc = sk >> 2;
    const uint32_t need_rdy = static_cast<uint32_t>(M);
    if (tid == 0) {
      uint32_t* const my_rdy = d_cnt + ((23u + static_cast<uint32_t>(my_sc)) << 5);
      int spins = 0;
      while (hc_ld_acq_gpu_u32(my_rdy) < need_rdy) {
        if (spins < 4) ++spins;
        else           hc_nanosleep_short();
      }
    }
    __syncthreads();
  }

  // Single-pass 512-col s_x[BM][520] staging via 0-reg cp.async (.cg for Phase-0 L2 coherence, .ca otherwise).
  {
    const int k_col_beg = sk << 9;
    const int c8        = tid & 63;   // 0..63 (64 x 8 halfs = 512 cols)
    const int m_init    = tid >> 6;   // 0..1
    if (x_a16) {
      #pragma unroll
      for (int m = m_init; m < BM; m += 2) {
        const bool ok = (m < rem);
        const __half* const xp = ok ? (x_src + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3)) : x_src;
        if constexpr (FUSE_COMB != 0) {
          hc_cp_async_cg_16_z(&sm.p1.s_x()[m][c8 << 3], xp, ok ? 16 : 0);
        } else {
          cp_async_ca_16_z(&sm.p1.s_x()[m][c8 << 3], xp, ok ? 16 : 0);
        }
      }
      cp_async_commit_v9();
      cp_async_wait_v9<0>();
    } else {
      #pragma unroll
      for (int m = m_init; m < BM; m += 2) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < rem) {
          const __half* const xp = x_src + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3);
          if constexpr (FUSE_COMB != 0) {
            const __half2 h01 = __halves2half2(hc_ld_cg_half(xp + 0), hc_ld_cg_half(xp + 1));
            const __half2 h23 = __halves2half2(hc_ld_cg_half(xp + 2), hc_ld_cg_half(xp + 3));
            const __half2 h45 = __halves2half2(hc_ld_cg_half(xp + 4), hc_ld_cg_half(xp + 5));
            const __half2 h67 = __halves2half2(hc_ld_cg_half(xp + 6), hc_ld_cg_half(xp + 7));
            v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23),
                           *reinterpret_cast<const uint32_t*>(&h45),
                           *reinterpret_cast<const uint32_t*>(&h67));
          } else {
            const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
            const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
            const __half2 h45 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
            const __half2 h67 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
            v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23),
                           *reinterpret_cast<const uint32_t*>(&h45),
                           *reinterpret_cast<const uint32_t*>(&h67));
          }
        }
        *reinterpret_cast<uint4*>(&sm.p1.s_x()[m][c8 << 3]) = v;
      }
    }
    __syncthreads();
  }

  constexpr int    NT         = (BM + 7) >> 3;
  constexpr int    Y_SK_SHIFT = (BM <= 4) ? 6 : ((BM <= 8) ? 7 : 8);  // BM*16 floats per (rg, sk) slice
  constexpr int    Y_RG_SHIFT = Y_SK_SHIFT + 4;                       // 16 sk slices per rg
  constexpr size_t kInjOff    = 65536u;

  // Down CTA (SK=16): both 256-col halves back-to-back with 0 mid-sync & 0 B weight SMEM!
  const int grp = lane >> 2;  // 0..7
  const int t4  = lane & 3;   // 0..3

  float acc0[NT], acc1[NT], acc2[NT], acc3[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; acc2[t] = 0.0f; acc3[t] = 0.0f; }

  auto run_q8p_blk = [&](uint4 q_blk, float d_lo, float d_hi, int k_off_blk) {
    float bd0[NT], bd1[NT], bd2[NT], bd3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; bd2[t] = 0.0f; bd3[t] = 0.0f; }
    {
      const uint32_t a0 = hc_i8x2_lo_to_h2_exact_u32(q_blk.x);
      const uint32_t a1 = hc_i8x2_lo_to_h2_exact_u32(q_blk.y);
      const uint32_t a2 = hc_i8x2_hi_to_h2_exact_u32(q_blk.x);
      const uint32_t a3 = hc_i8x2_hi_to_h2_exact_u32(q_blk.y);
      const int off = k_off_blk + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (BM <= 4) ? (grp & 3) : ((t << 3) + grp);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.p1.s_x()[bt][off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.p1.s_x()[bt][off + 8]);
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    {
      const uint32_t a0 = hc_i8x2_lo_to_h2_exact_u32(q_blk.z);
      const uint32_t a1 = hc_i8x2_lo_to_h2_exact_u32(q_blk.w);
      const uint32_t a2 = hc_i8x2_hi_to_h2_exact_u32(q_blk.z);
      const uint32_t a3 = hc_i8x2_hi_to_h2_exact_u32(q_blk.w);
      const int off = k_off_blk + 16 + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (BM <= 4) ? (grp & 3) : ((t << 3) + grp);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sm.p1.s_x()[bt][off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sm.p1.s_x()[bt][off + 8]);
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        acc0[t] = fmaf(bd0[t], d_lo, acc0[t]);
        acc1[t] = fmaf(bd1[t], d_lo, acc1[t]);
        acc2[t] = fmaf(bd2[t], d_hi, acc2[t]);
        acc3[t] = fmaf(bd3[t], d_hi, acc3[t]);
      }
    }
  };

  // Half 0: cols (sk << 9) + 0..255
  {
    const uint32_t sc_lo_p = __shfl_sync(0xFFFFFFFFu, sc0.x, grp);
    const uint32_t sc_hi_p = __shfl_sync(0xFFFFFFFFu, sc0.y, grp);
    run_q8p_blk(qa0,
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_lo_p & 0xFFFFu)),
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_hi_p & 0xFFFFu)),
                (wid << 6) + 0);
    run_q8p_blk(qb0,
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_lo_p >> 16)),
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_hi_p >> 16)),
                (wid << 6) + 32);
  }

  // Folded w_inj prefetch on rg==15 now that qa0/qb0/sc0 (10 regs) are dead -> 0 extra peak regs!
  uint4 qa_inj = make_uint4(0u, 0u, 0u, 0u), qb_inj = make_uint4(0u, 0u, 0u, 0u);
  if (do_inj && wid < eff_inj) {
    const uint8_t* const rp = w_inj_ptr + static_cast<size_t>(wid) * static_cast<size_t>(inj_rb);
    const size_t off0 = static_cast<size_t>((sk << 6) + lane) << 4;
    const size_t off1 = static_cast<size_t>((sk << 6) + 32 + lane) << 4;
    if (inj_a16) {
      qa_inj = ld_global_evict_first_u4(rp + off0, ef_pol);
      qb_inj = ld_global_evict_first_u4(rp + off1, ef_pol);
    } else {
      qa_inj = make_uint4(hc_ldg_u32_safe(rp + off0 + 0, false), hc_ldg_u32_safe(rp + off0 + 4, false),
                          hc_ldg_u32_safe(rp + off0 + 8, false), hc_ldg_u32_safe(rp + off0 + 12, false));
      qb_inj = make_uint4(hc_ldg_u32_safe(rp + off1 + 0, false), hc_ldg_u32_safe(rp + off1 + 4, false),
                          hc_ldg_u32_safe(rp + off1 + 8, false), hc_ldg_u32_safe(rp + off1 + 12, false));
    }
  }

  // Half 1: cols (sk << 9) + 256..511 (s_x already staged -> 0 sync between Half 0 & Half 1!)
  {
    const uint32_t sc_lo_p = __shfl_sync(0xFFFFFFFFu, sc1.x, grp);
    const uint32_t sc_hi_p = __shfl_sync(0xFFFFFFFFu, sc1.y, grp);
    run_q8p_blk(qa1,
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_lo_p & 0xFFFFu)),
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_hi_p & 0xFFFFu)),
                256 + (wid << 6) + 0);
    run_q8p_blk(qb1,
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_lo_p >> 16)),
                fp16_bits_to_fp32(static_cast<uint16_t>(sc_hi_p >> 16)),
                256 + (wid << 6) + 32);
  }

  auto run_folded_inj_store = [&]() {
    float* __restrict__ y_inj_sk = y_tmp + kInjOff;
    if (wid < eff_inj) {
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa_inj.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa_inj.y));
      const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa_inj.z));
      const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qa_inj.w));
      const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb_inj.x));
      const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb_inj.y));
      const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb_inj.z));
      const float2 g3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qb_inj.w));
      const int el0_l = lane << 3;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m >= rem) break;
        const uint4 xv0 = *reinterpret_cast<const uint4*>(&sm.p1.s_x()[m][el0_l]);
        const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv0.x));
        const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv0.y));
        const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv0.z));
        const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv0.w));
        float a = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                  fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, 0.0f))))))));
        const uint4 xv1 = *reinterpret_cast<const uint4*>(&sm.p1.s_x()[m][256 + el0_l]);
        const float2 y0 = __half22float2(*reinterpret_cast<const __half2*>(&xv1.x));
        const float2 y1 = __half22float2(*reinterpret_cast<const __half2*>(&xv1.y));
        const float2 y2 = __half22float2(*reinterpret_cast<const __half2*>(&xv1.z));
        const float2 y3 = __half22float2(*reinterpret_cast<const __half2*>(&xv1.w));
        a = fmaf(g0.x, y0.x, fmaf(g0.y, y0.y, fmaf(g1.x, y1.x, fmaf(g1.y, y1.y,
            fmaf(g2.x, y2.x, fmaf(g2.y, y2.y, fmaf(g3.x, y3.x, fmaf(g3.y, y3.y, a))))))));
        const float sum = warp_reduce_sum(a);
        if (lane == 0) {
          y_inj_sk[((static_cast<size_t>(m) * 8u + static_cast<size_t>(wid)) << 4) + static_cast<size_t>(sk)] = sum;
        }
      }
    }
  };

  // Run folded w_inj store immediately while qa_inj/qb_inj are warm and qa1/qb1/sc1 are dead:
  // frees 8 regs before s_red/y_tmp/s_last+SiLU (0 spills, 6 CTAs/SM) and avoids extra barriers!
  if (do_inj) {
    run_folded_inj_store();
  }
  if constexpr (BM == 16) {
    // On BM=16, s_red aliases s_x to stay <= 5 CTAs/SM -> sync before s_red overwrites s_x.
    __syncthreads();
  }

  #pragma unroll
  for (int t = 0; t < NT; ++t) {
    if ((t << 3) < rem) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) {
        sm.p1.s_red()[wid][grp][tok0]     = acc0[t];
        sm.p1.s_red()[wid][grp + 8][tok0] = acc2[t];
      }
      if (tok1 < rem) {
        sm.p1.s_red()[wid][grp][tok1]     = acc1[t];
        sm.p1.s_red()[wid][grp + 8][tok1] = acc3[t];
      }
    }
  }
  __syncthreads();

  const size_t y_rg_base = static_cast<size_t>(rg) << Y_RG_SHIFT;
  const size_t y_sk_base = y_rg_base + (static_cast<size_t>(sk) << Y_SK_SHIFT);
  if constexpr (BM == 4) {
    if (tid < 64) {
      const int m  = tid >> 4;
      const int rl = tid & 15;
      if (m < rem) {
        const float sum = (sm.p1.s_red()[0][rl][m] + sm.p1.s_red()[1][rl][m]) +
                          (sm.p1.s_red()[2][rl][m] + sm.p1.s_red()[3][rl][m]);
        y_tmp[y_sk_base + (static_cast<size_t>(m) << 4) + static_cast<size_t>(rl)] = sum;
      }
    }
  } else {
    #pragma unroll
    for (int p = 0; p < NT; ++p) {
      const int m  = (p << 3) + (tid >> 4);
      const int rl = tid & 15;
      if (m < rem) {
        const float sum = (sm.p1.s_red()[0][rl][m] + sm.p1.s_red()[1][rl][m]) +
                          (sm.p1.s_red()[2][rl][m] + sm.p1.s_red()[3][rl][m]);
        y_tmp[y_sk_base + (static_cast<size_t>(m) << 4) + static_cast<size_t>(rl)] = sum;
      }
    }
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t* const cnt_p = d_cnt + (static_cast<size_t>(rg) << 5);
    const int last = (hc_atomic_add_acq_rel_u32(cnt_p) == 15u) ? 1 : 0;
    s_last = last;
    if (last) {
      hc_st_relaxed_gpu_u32(cnt_p, 0u);
      if constexpr (FUSE_COMB != 0) {
        uint32_t* const comb_reset_cnt = d_cnt + (32u << 5) + 16u;
        if (hc_atomic_add_acq_rel_u32(comb_reset_cnt) == 15u) {
          hc_st_relaxed_gpu_u32(comb_reset_cnt, 0u);
          hc_st_relaxed_gpu_u32(d_cnt + (23u << 5), 0u);
          hc_st_relaxed_gpu_u32(d_cnt + (24u << 5), 0u);
          hc_st_relaxed_gpu_u32(d_cnt + (25u << 5), 0u);
          hc_st_relaxed_gpu_u32(d_cnt + (26u << 5), 0u);
        }
      }
    }
    if (do_inj) {
      uint32_t* const inj_cnt_p = d_cnt + (32u << 5);
      const int last_inj = (hc_atomic_add_acq_rel_u32(inj_cnt_p) == 15u) ? 1 : 0;
      s_last_inj = last_inj;
      if (last_inj) hc_st_relaxed_gpu_u32(inj_cnt_p, 0u);
    }
  }
  __syncthreads();
  // Signal dependent grid (k_v17_hc_up) early so it prefetches immutable w_up_mma while the 16 s_last
  // CTAs run SK16 reduction + SiLU + y_lo_h stores (k_v17_hc_up waits at strata_pdl_wait() before reading y_lo_h/xn_h).
  if constexpr (USE_PDL) strata_pdl_launch_dependents();

  if (s_last) {
    float ex = 0.0f, tl = 0.0f;
    const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
    const int r_base = rg << 4;
    if constexpr (BM == 4) {
      // 100%-active 128-thr warp-split SK16 reduce: wid=m, lane 0..15=sum8(0), lane 16..31=sum8(8).
      const int m  = wid;
      const int rl = lane & 15;
      const int hk = lane >> 4;
      if (m < rem) {
        const float* const sp = y_tmp + y_rg_base + (static_cast<size_t>(m) << 4) + static_cast<size_t>(rl);
        const int sk0 = hk << 3;
        const float v0 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 0) << Y_SK_SHIFT));
        const float v1 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 1) << Y_SK_SHIFT));
        const float v2 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 2) << Y_SK_SHIFT));
        const float v3 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 3) << Y_SK_SHIFT));
        const float v4 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 4) << Y_SK_SHIFT));
        const float v5 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 5) << Y_SK_SHIFT));
        const float v6 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 6) << Y_SK_SHIFT));
        const float v7 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 7) << Y_SK_SHIFT));
        const float q_half  = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
        const float q_other = __shfl_xor_sync(0xFFFFFFFFu, q_half, 16);
        if (hk == 0) {
          const float s   = (q_half + q_other) * inv_hc;
          const float act = eval1_silu_flat_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl);
          y_lo_h[(static_cast<size_t>(m) << 8) + static_cast<size_t>(r_base + rl)] =
              __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
        }
      }
    } else {
      #pragma unroll
      for (int p = 0; p < NT; ++p) {
        const int m  = (p << 3) + (tid >> 4);
        const int rl = tid & 15;
        if (m < rem) {
          const float* const sp = y_tmp + y_rg_base + (static_cast<size_t>(m) << 4) + static_cast<size_t>(rl);
          auto sum8 = [&](int sk0) -> float {
            const float v0 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 0) << Y_SK_SHIFT));
            const float v1 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 1) << Y_SK_SHIFT));
            const float v2 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 2) << Y_SK_SHIFT));
            const float v3 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 3) << Y_SK_SHIFT));
            const float v4 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 4) << Y_SK_SHIFT));
            const float v5 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 5) << Y_SK_SHIFT));
            const float v6 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 6) << Y_SK_SHIFT));
            const float v7 = hc_ld_cg_f32_nv(sp + (static_cast<size_t>(sk0 + 7) << Y_SK_SHIFT));
            return ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
          };
          const float q0 = sum8(0);
          const float q1 = sum8(8);
          const float s  = (q0 + q1) * inv_hc;
          const float act = eval1_silu_flat_l1_nofb(is_neutr, s, silu_r, tbl, &ex, &tl);
          y_lo_h[(static_cast<size_t>(m) << 8) + static_cast<size_t>(r_base + rl)] =
              __float2half_rn(fminf(fmaxf(act, -65000.0f), 65000.0f));
        }
      }
    }
    if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SILU);
  }

  // Folded w_inj SK16 completion on rg==15 (0 extra barriers; runs in parallel with other rgs' y_lo_h reduce).
  if (do_inj && s_last_inj) {
    hc_down_inj_reduce_sk16(rem, eff_inj, tid, y_tmp + kInjOff, y_inj, inv_hc);
  }
}

template <int BM, bool WRITE_F32 = true, bool USE_PDL = true>
__global__ __launch_bounds__(128, (BM <= 8) ? 6 : 5)
void k_v17_hc_up_q8p_mma_reg(
    const uint8_t* __restrict__ w_up_mma,
    int32_t hidden, int32_t M,
    const __half* __restrict__ y_lo_h,
    const __half* __restrict__ xn_h,
    float* __restrict__ mixed_f32,
    __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_v17_hc_up_q8p_mma_reg supports BM in {4, 8, 16}");
  const int n_dt4   = (hidden + 3) >> 2;
  const int gx      = static_cast<int>(gridDim.x);
  const int bx      = static_cast<int>(blockIdx.x);
  const int n2      = max(0, n_dt4 - gx);
  const bool has_t1_raw = (bx < n2);
  const int dt4_0   = has_t1_raw ? (bx << 1) : (n2 + bx);
  const int dt4_1   = dt4_0 + 1;
  const int i0_base = dt4_0 << 2;
  if (dt4_0 >= n_dt4 || i0_base >= hidden || M <= 0 || M > BM ||
      w_up_mma == nullptr || y_lo_h == nullptr || xn_h == nullptr) {
    return;
  }
  const bool has_t1 = has_t1_raw && (i0_base + 4 < hidden);

  constexpr int NT      = (BM + 7) >> 3;
  constexpr int EP_IT   = NT;                  // 1 for BM<=8, 2 for BM=16
  constexpr int SBD_BUF = (BM <= 8) ? 2 : 1;   // Double-buffered s_bd on BM<=8 -> 2 syncs total!

  alignas(16) __shared__ __half   s_lo_h[BM][264];            // BM=4: 2,112 B; BM=8: 4,224 B; BM=16: 8,448 B
  alignas(16) __shared__ uint16_t s_sc[2][16][8];             //   512 B (transposed -> 1x LDS.128 per thr!)
  alignas(16) __shared__ float    s_bd[SBD_BUF][8][BM][17];   // BM=4: 4,352 B; BM=8: 8,704 B; BM=16: 8,704 B

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;   // 0..3 = kpair
  const int lane = tid & 31;   // 0..31
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();
  const bool lo_a16 = ((reinterpret_cast<uintptr_t>(y_lo_h) & 15u) == 0u);
  const bool xn_a16 = ((reinterpret_cast<uintptr_t>(xn_h)   & 15u) == 0u) && ((hidden & 7) == 0);
  const bool xn_a8  = ((reinterpret_cast<uintptr_t>(xn_h)   & 7u)  == 0u) && ((hidden & 3) == 0);

  // Epilogue thread coordinates (100% active across all 128 threads).
  const int ep_hw     = lane >> 4;           // 0..1 (ep_dt for BM=4; tok bit 0 for BM>=8)
  const int ep_h      = lane & 15;           // 0..15 == r_loc = ep_s * 4 + ep_d
  const int ep_s      = ep_h >> 2;           // 0..3 stream
  const int ep_d      = ep_h & 3;            // 0..3 dim within 4-dim sub-tile
  const int ep_m0     = (wid << 1) | ep_hw;  // 0..7 (for BM>=8)
  const size_t hc_dim = static_cast<size_t>(4) * static_cast<size_t>(hidden);

  // BEFORE strata_pdl_wait(): prefetch 100% of immutable w_up_mma (1 or 2 dt4 tiles + scales).
  // Dynamic xn_h is loaded strictly AFTER strata_pdl_wait() so FUSE_COMB writes in k_v17_hc_down are 100% visible!
  const uint8_t* const tile_ptr0 =
      w_up_mma + (static_cast<size_t>(dt4_0) * 4u + static_cast<size_t>(wid)) * 1088u;
  uint4 qa0, qb0;
  ld_global_evict_first_256b(tile_ptr0 + (lane << 5), qa0, qb0);
  uint2 sc0 = make_uint2(0u, 0u);
  if (lane < 8) {
    sc0 = ld_global_evict_first_u2(tile_ptr0 + 1024u + (lane << 3), ef_pol);
  }
  uint4 qa1 = make_uint4(0u, 0u, 0u, 0u), qb1 = make_uint4(0u, 0u, 0u, 0u);
  uint2 sc1 = make_uint2(0u, 0u);
  if (has_t1) {
    const uint8_t* const tile_ptr1 =
        w_up_mma + (static_cast<size_t>(dt4_1) * 4u + static_cast<size_t>(wid)) * 1088u;
    ld_global_evict_first_256b(tile_ptr1 + (lane << 5), qa1, qb1);
    if (lane < 8) {
      sc1 = ld_global_evict_first_u2(tile_ptr1 + 1024u + (lane << 3), ef_pol);
    }
  }

  if constexpr (USE_PDL) strata_pdl_wait();

  // AFTER strata_pdl_wait(): kick off async s_lo_h copy, overlap transposed s_sc writes + vectorized xn_h prefetch!
  {
    const int c8     = tid & 31;
    const int m_init = tid >> 5;
    if (lo_a16) {
      #pragma unroll
      for (int m = m_init; m < BM; m += 4) {
        const bool ok = (m < rem);
        const __half* const lp = ok ? (y_lo_h + (static_cast<size_t>(m) << 8) + (c8 << 3)) : y_lo_h;
        cp_async_ca_16_z(&s_lo_h[m][c8 << 3], lp, ok ? 16 : 0);
      }
      cp_async_commit_v9();
    } else {
      #pragma unroll
      for (int m = m_init; m < BM; m += 4) {
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (m < rem) {
          const __half* const lp = y_lo_h + (static_cast<size_t>(m) << 8) + (c8 << 3);
          const __half2 h01 = __halves2half2(__ldg(lp + 0), __ldg(lp + 1));
          const __half2 h23 = __halves2half2(__ldg(lp + 2), __ldg(lp + 3));
          const __half2 h45 = __halves2half2(__ldg(lp + 4), __ldg(lp + 5));
          const __half2 h67 = __halves2half2(__ldg(lp + 6), __ldg(lp + 7));
          v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23),
                         *reinterpret_cast<const uint32_t*>(&h45),
                         *reinterpret_cast<const uint32_t*>(&h67));
        }
        *reinterpret_cast<uint4*>(&s_lo_h[m][c8 << 3]) = v;
      }
    }
  }
  if (lane < 8) {
    const int kb0 = wid << 1;
    const int kb1 = kb0 | 1;
    s_sc[0][lane][kb0]     = static_cast<uint16_t>(sc0.x & 0xFFFFu);
    s_sc[0][lane][kb1]     = static_cast<uint16_t>(sc0.x >> 16);
    s_sc[0][lane + 8][kb0] = static_cast<uint16_t>(sc0.y & 0xFFFFu);
    s_sc[0][lane + 8][kb1] = static_cast<uint16_t>(sc0.y >> 16);
    if (has_t1) {
      s_sc[1][lane][kb0]     = static_cast<uint16_t>(sc1.x & 0xFFFFu);
      s_sc[1][lane][kb1]     = static_cast<uint16_t>(sc1.x >> 16);
      s_sc[1][lane + 8][kb0] = static_cast<uint16_t>(sc1.y & 0xFFFFu);
      s_sc[1][lane + 8][kb1] = static_cast<uint16_t>(sc1.y >> 16);
    }
  }

  // Vectorized single-pass xn_h load (uint4 for 2-tile CTAs, uint2 for 1-tile CTAs -> 2x fewer L2 sectors!).
  const bool full8   = has_t1 && (i0_base + 8 <= hidden);
  const bool full4_0 = (i0_base + 4 <= hidden);
  auto load_xn_pair_u4 = [&](int m, int s) -> uint4 {
    const __half* const xp = xn_h + static_cast<size_t>(m) * hc_dim +
                             static_cast<size_t>(s) * static_cast<size_t>(hidden) + static_cast<size_t>(i0_base);
    if (full8 && xn_a16) {
      return __ldg(reinterpret_cast<const uint4*>(xp));
    }
    uint4 out = make_uint4(0u, 0u, 0u, 0u);
    if (full4_0 && xn_a8) {
      const uint2 u0 = __ldg(reinterpret_cast<const uint2*>(xp));
      out.x = u0.x;
      out.y = u0.y;
    } else {
      const __half2 h01 = __halves2half2(
          (i0_base + 0 < hidden) ? __ldg(xp + 0) : __ushort_as_half(0u),
          (i0_base + 1 < hidden) ? __ldg(xp + 1) : __ushort_as_half(0u));
      const __half2 h23 = __halves2half2(
          (i0_base + 2 < hidden) ? __ldg(xp + 2) : __ushort_as_half(0u),
          (i0_base + 3 < hidden) ? __ldg(xp + 3) : __ushort_as_half(0u));
      out.x = *reinterpret_cast<const uint32_t*>(&h01);
      out.y = *reinterpret_cast<const uint32_t*>(&h23);
    }
    if (has_t1) {
      if (full8 && xn_a8) {
        const uint2 u1 = __ldg(reinterpret_cast<const uint2*>(xp + 4));
        out.z = u1.x;
        out.w = u1.y;
      } else {
        const __half2 h45 = __halves2half2(
            (i0_base + 4 < hidden) ? __ldg(xp + 4) : __ushort_as_half(0u),
            (i0_base + 5 < hidden) ? __ldg(xp + 5) : __ushort_as_half(0u));
        const __half2 h67 = __halves2half2(
            (i0_base + 6 < hidden) ? __ldg(xp + 6) : __ushort_as_half(0u),
            (i0_base + 7 < hidden) ? __ldg(xp + 7) : __ushort_as_half(0u));
        out.z = *reinterpret_cast<const uint32_t*>(&h45);
        out.w = *reinterpret_cast<const uint32_t*>(&h67);
      }
    }
    return out;
  };

  __half xn_reg0[EP_IT];
  __half xn_reg1[EP_IT];
  if constexpr (BM == 4) {
    uint4 x16 = make_uint4(0u, 0u, 0u, 0u);
    if (wid < rem && ep_hw == 0 && ep_d == 0) {
      x16 = load_xn_pair_u4(wid, ep_s);
    }
    const int leader = ep_s << 2;
    const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, x16.x, leader);
    const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, x16.y, leader);
    const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, x16.z, leader);
    const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, x16.w, leader);
    const uint32_t pair = (ep_hw == 0) ? ((ep_d & 2) ? p1 : p0) : ((ep_d & 2) ? p3 : p2);
    xn_reg0[0] = __ushort_as_half(static_cast<uint16_t>((ep_d & 1) ? (pair >> 16) : (pair & 0xFFFFu)));
    xn_reg1[0] = __ushort_as_half(0u);
  } else {
    const int leader = lane & ~3;
    #pragma unroll
    for (int it = 0; it < EP_IT; ++it) {
      const int m = ep_m0 + (it << 3);
      uint4 x16 = make_uint4(0u, 0u, 0u, 0u);
      if (ep_d == 0 && m < rem) {
        x16 = load_xn_pair_u4(m, ep_s);
      }
      const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, x16.x, leader);
      const uint32_t p1 = __shfl_sync(0xFFFFFFFFu, x16.y, leader);
      const uint32_t w0 = (ep_d & 2) ? p1 : p0;
      xn_reg0[it] = __ushort_as_half(static_cast<uint16_t>((ep_d & 1) ? (w0 >> 16) : (w0 & 0xFFFFu)));
      if (has_t1) {
        const uint32_t p2 = __shfl_sync(0xFFFFFFFFu, x16.z, leader);
        const uint32_t p3 = __shfl_sync(0xFFFFFFFFu, x16.w, leader);
        const uint32_t w1 = (ep_d & 2) ? p3 : p2;
        xn_reg1[it] = __ushort_as_half(static_cast<uint16_t>((ep_d & 1) ? (w1 >> 16) : (w1 & 0xFFFFu)));
      } else {
        xn_reg1[it] = __ushort_as_half(0u);
      }
    }
  }
  if (lo_a16) cp_async_wait_v9<0>();
  __syncthreads();

  // 4-warp register-native MMA -> s_bd[buf][8][BM][17].
  const int grp = lane >> 2;
  const int t4  = lane & 3;
  auto run_up_blk = [&](uint4 q_blk, int kb, int buf_idx) {
    float bd0[NT], bd1[NT], bd2[NT], bd3[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { bd0[t] = 0.0f; bd1[t] = 0.0f; bd2[t] = 0.0f; bd3[t] = 0.0f; }
    {
      const uint32_t a0 = hc_i8x2_lo_to_h2_exact_u32(q_blk.x);
      const uint32_t a1 = hc_i8x2_lo_to_h2_exact_u32(q_blk.y);
      const uint32_t a2 = hc_i8x2_hi_to_h2_exact_u32(q_blk.x);
      const uint32_t a3 = hc_i8x2_hi_to_h2_exact_u32(q_blk.y);
      const int off = (kb << 5) + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (BM <= 4) ? (grp & 3) : ((t << 3) + grp);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_lo_h[bt][off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_lo_h[bt][off + 8]);
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    {
      const uint32_t a0 = hc_i8x2_lo_to_h2_exact_u32(q_blk.z);
      const uint32_t a1 = hc_i8x2_lo_to_h2_exact_u32(q_blk.w);
      const uint32_t a2 = hc_i8x2_hi_to_h2_exact_u32(q_blk.z);
      const uint32_t a3 = hc_i8x2_hi_to_h2_exact_u32(q_blk.w);
      const int off = (kb << 5) + 16 + (t4 << 1);
      #pragma unroll
      for (int t = 0; t < NT; ++t) {
        if ((t << 3) < rem) {
          const int bt = (BM <= 4) ? (grp & 3) : ((t << 3) + grp);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_lo_h[bt][off]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_lo_h[bt][off + 8]);
          mma_m16n8k16_f16(bd0[t], bd1[t], bd2[t], bd3[t], a0, a1, a2, a3, b0, b1);
        }
      }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        const int tok0 = (t << 3) + (t4 << 1);
        const int tok1 = tok0 + 1;
        if (tok0 < rem) {
          s_bd[buf_idx][kb][tok0][grp]     = bd0[t];
          s_bd[buf_idx][kb][tok0][grp + 8] = bd2[t];
        }
        if (tok1 < rem) {
          s_bd[buf_idx][kb][tok1][grp]     = bd1[t];
          s_bd[buf_idx][kb][tok1][grp + 8] = bd3[t];
        }
      }
    }
  };

  auto dot_bd_sc = [&](int buf_idx, int sc_idx, int m) -> float {
    const uint4 sc_u4 = *reinterpret_cast<const uint4*>(&s_sc[sc_idx][ep_h][0]);
    const float2 d01 = __half22float2(*reinterpret_cast<const __half2*>(&sc_u4.x));
    const float2 d23 = __half22float2(*reinterpret_cast<const __half2*>(&sc_u4.y));
    const float2 d45 = __half22float2(*reinterpret_cast<const __half2*>(&sc_u4.z));
    const float2 d67 = __half22float2(*reinterpret_cast<const __half2*>(&sc_u4.w));
    float acc = 0.0f;
    acc = fmaf(s_bd[buf_idx][0][m][ep_h], d01.x, acc);
    acc = fmaf(s_bd[buf_idx][1][m][ep_h], d01.y, acc);
    acc = fmaf(s_bd[buf_idx][2][m][ep_h], d23.x, acc);
    acc = fmaf(s_bd[buf_idx][3][m][ep_h], d23.y, acc);
    acc = fmaf(s_bd[buf_idx][4][m][ep_h], d45.x, acc);
    acc = fmaf(s_bd[buf_idx][5][m][ep_h], d45.y, acc);
    acc = fmaf(s_bd[buf_idx][6][m][ep_h], d67.x, acc);
    acc = fmaf(s_bd[buf_idx][7][m][ep_h], d67.y, acc);
    return acc;
  };

  float ex = 0.0f, tl = 0.0f;
  const FastSmemSplineRegs sig_r = load_fast_smem_spline_regs(TBL_SIGMOID);
  const bool mh_a16 = (mixed_h != nullptr) && ((reinterpret_cast<uintptr_t>(mixed_h) & 15u) == 0u) && ((hidden & 7) == 0);
  const bool mh_a8  = (mixed_h != nullptr) && ((reinterpret_cast<uintptr_t>(mixed_h) & 7u)  == 0u) && ((hidden & 3) == 0);
  const bool mf_a16 = (WRITE_F32 && mixed_f32 != nullptr) && ((reinterpret_cast<uintptr_t>(mixed_f32) & 15u) == 0u) && ((hidden & 3) == 0);
  if constexpr (!WRITE_F32) { (void)mixed_f32; (void)mf_a16; }

  if constexpr (BM == 4) {
    // Back-to-back Tile 0 + Tile 1 MMA into double-buffered s_bd[0..1] (2 total syncs!).
    run_up_blk(qa0, wid << 1,       0);
    run_up_blk(qb0, (wid << 1) | 1, 0);
    if (has_t1) {
      run_up_blk(qa1, wid << 1,       1);
      run_up_blk(qb1, (wid << 1) | 1, 1);
    }
    __syncthreads();

    // 100%-active single-pass 2-tile BM=4 epilogue: m=wid, ep_dt=ep_hw (0=Tile0, 1=Tile1), ep_h=lane&15.
    const int  m     = wid;
    const bool m_ok  = (m < rem);
    const int  ep_dt = ep_hw;
    const bool dt_ok = (ep_dt == 0) || has_t1;
    const int  d_out = i0_base + (ep_dt << 2) + ep_d;
    float v = 0.0f;
    if (m_ok && dt_ok && d_out < hidden) {
      const float acc = dot_bd_sc(ep_dt, ep_dt, m);
      const float g   = eval1_sigmoid_flat_l1_nofb(is_neutr, acc, sig_r, tbl, &ex, &tl);
      v = __half2float(xn_reg0[0]) * g;
    }
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    const float o  = v * 0.25f;
    const float o1 = __shfl_xor_sync(0xFFFFFFFFu, o, 1);
    const float o2 = __shfl_xor_sync(0xFFFFFFFFu, o, 2);
    const float o3 = __shfl_xor_sync(0xFFFFFFFFu, o, 3);
    if constexpr (WRITE_F32) {
      if (m_ok && dt_ok && ep_h == 0 && mixed_f32 != nullptr) {
        const int d_base = i0_base + (ep_dt << 2);
        const size_t oidx = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(d_base);
        if (d_base + 4 <= hidden && mf_a16) {
          *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o, o1, o2, o3);
        } else {
          if (d_base + 0 < hidden) mixed_f32[oidx + 0] = o;
          if (d_base + 1 < hidden) mixed_f32[oidx + 1] = o1;
          if (d_base + 2 < hidden) mixed_f32[oidx + 2] = o2;
          if (d_base + 3 < hidden) mixed_f32[oidx + 3] = o3;
        }
      }
    }
    if (mixed_h != nullptr) {
      uint32_t my_h01 = 0u, my_h23 = 0u;
      if (m_ok && dt_ok && ep_h == 0) {
        const float c0 = fminf(fmaxf(o,  -65000.0f), 65000.0f);
        const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
        const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
        const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
        const __half2 h01 = __floats2half2_rn(c0, c1);
        const __half2 h23 = __floats2half2_rn(c2, c3);
        my_h01 = *reinterpret_cast<const uint32_t*>(&h01);
        my_h23 = *reinterpret_cast<const uint32_t*>(&h23);
      }
      const uint32_t oth_h01 = __shfl_xor_sync(0xFFFFFFFFu, my_h01, 16);
      const uint32_t oth_h23 = __shfl_xor_sync(0xFFFFFFFFu, my_h23, 16);
      if (m_ok && ep_h == 0) {
        if (full8 && mh_a16) {
          if (ep_dt == 0) {
            const size_t oidx0 = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(i0_base);
            *reinterpret_cast<uint4*>(mixed_h + oidx0) = make_uint4(my_h01, my_h23, oth_h01, oth_h23);
          }
        } else if (dt_ok) {
          const int d_base = i0_base + (ep_dt << 2);
          const size_t oidx = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(d_base);
          if (d_base + 4 <= hidden && mh_a8) {
            *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(my_h01, my_h23);
          } else {
            const float c0 = fminf(fmaxf(o,  -65000.0f), 65000.0f);
            const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
            const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
            const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
            if (d_base + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
            if (d_base + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
            if (d_base + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
            if (d_base + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
          }
        }
      }
    }
  } else if constexpr (BM == 8) {
    // Back-to-back Tile 0 + Tile 1 MMA into double-buffered s_bd[0..1] (2 total syncs, frees qa1/qb1 early!).
    run_up_blk(qa0, wid << 1,       0);
    run_up_blk(qb0, (wid << 1) | 1, 0);
    if (has_t1) {
      run_up_blk(qa1, wid << 1,       1);
      run_up_blk(qb1, (wid << 1) | 1, 1);
    }
    __syncthreads();

    const int  m         = ep_m0;
    const bool m_ok      = (m < rem);
    const int  ep_d_out0 = i0_base + ep_d;
    const int  i0_1      = i0_base + 4;
    const int  ep_d_out1 = i0_1 + ep_d;
    const bool full4_1   = has_t1 && (i0_1 + 4 <= hidden);

    float acc0 = 0.0f, acc1 = 0.0f;
    if (m_ok && ep_d_out0 < hidden) acc0 = dot_bd_sc(0, 0, m);
    if (m_ok && has_t1 && ep_d_out1 < hidden) acc1 = dot_bd_sc(1, 1, m);

    float v0 = 0.0f, v1 = 0.0f;
    if (m_ok && ep_d_out0 < hidden) {
      const float g0 = eval1_sigmoid_flat_l1_nofb(is_neutr, acc0, sig_r, tbl, &ex, &tl);
      v0 = __half2float(xn_reg0[0]) * g0;
    }
    if (m_ok && has_t1 && ep_d_out1 < hidden) {
      const float g1 = eval1_sigmoid_flat_l1_nofb(is_neutr, acc1, sig_r, tbl, &ex, &tl);
      v1 = __half2float(xn_reg1[0]) * g1;
    }

    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 8);
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 4);
    const float o0 = v0 * 0.25f;
    const float o1 = __shfl_xor_sync(0xFFFFFFFFu, o0, 1);
    const float o2 = __shfl_xor_sync(0xFFFFFFFFu, o0, 2);
    const float o3 = __shfl_xor_sync(0xFFFFFFFFu, o0, 3);

    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (has_t1) {
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 8);
      v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 4);
      q0 = v1 * 0.25f;
      q1 = __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
      q2 = __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
      q3 = __shfl_xor_sync(0xFFFFFFFFu, q0, 3);
    }

    if (m_ok && ep_h == 0) {
      const size_t oidx0 = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(i0_base);
      const size_t oidx1 = oidx0 + 4u;
      if constexpr (WRITE_F32) {
        if (mixed_f32 != nullptr) {
          if (full4_0 && mf_a16) {
            *reinterpret_cast<float4*>(mixed_f32 + oidx0) = make_float4(o0, o1, o2, o3);
          } else {
            if (i0_base + 0 < hidden) mixed_f32[oidx0 + 0] = o0;
            if (i0_base + 1 < hidden) mixed_f32[oidx0 + 1] = o1;
            if (i0_base + 2 < hidden) mixed_f32[oidx0 + 2] = o2;
            if (i0_base + 3 < hidden) mixed_f32[oidx0 + 3] = o3;
          }
          if (has_t1) {
            if (full4_1 && mf_a16) {
              *reinterpret_cast<float4*>(mixed_f32 + oidx1) = make_float4(q0, q1, q2, q3);
            } else {
              if (i0_1 + 0 < hidden) mixed_f32[oidx1 + 0] = q0;
              if (i0_1 + 1 < hidden) mixed_f32[oidx1 + 1] = q1;
              if (i0_1 + 2 < hidden) mixed_f32[oidx1 + 2] = q2;
              if (i0_1 + 3 < hidden) mixed_f32[oidx1 + 3] = q3;
            }
          }
        }
      }
      if (mixed_h != nullptr) {
        const float c0 = fminf(fmaxf(o0, -65000.0f), 65000.0f);
        const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
        const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
        const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
        if (full8 && mh_a16) {
          const float d0 = fminf(fmaxf(q0, -65000.0f), 65000.0f);
          const float d1 = fminf(fmaxf(q1, -65000.0f), 65000.0f);
          const float d2 = fminf(fmaxf(q2, -65000.0f), 65000.0f);
          const float d3 = fminf(fmaxf(q3, -65000.0f), 65000.0f);
          const __half2 h01 = __floats2half2_rn(c0, c1);
          const __half2 h23 = __floats2half2_rn(c2, c3);
          const __half2 h45 = __floats2half2_rn(d0, d1);
          const __half2 h67 = __floats2half2_rn(d2, d3);
          *reinterpret_cast<uint4*>(mixed_h + oidx0) = make_uint4(
              *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23),
              *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
        } else {
          if (full4_0 && mh_a8) {
            const __half2 h01 = __floats2half2_rn(c0, c1);
            const __half2 h23 = __floats2half2_rn(c2, c3);
            *reinterpret_cast<uint2*>(mixed_h + oidx0) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
          } else {
            if (i0_base + 0 < hidden) mixed_h[oidx0 + 0] = __float2half_rn(c0);
            if (i0_base + 1 < hidden) mixed_h[oidx0 + 1] = __float2half_rn(c1);
            if (i0_base + 2 < hidden) mixed_h[oidx0 + 2] = __float2half_rn(c2);
            if (i0_base + 3 < hidden) mixed_h[oidx0 + 3] = __float2half_rn(c3);
          }
          if (has_t1) {
            const float d0 = fminf(fmaxf(q0, -65000.0f), 65000.0f);
            const float d1 = fminf(fmaxf(q1, -65000.0f), 65000.0f);
            const float d2 = fminf(fmaxf(q2, -65000.0f), 65000.0f);
            const float d3 = fminf(fmaxf(q3, -65000.0f), 65000.0f);
            if (full4_1 && mh_a8) {
              const __half2 h45 = __floats2half2_rn(d0, d1);
              const __half2 h67 = __floats2half2_rn(d2, d3);
              *reinterpret_cast<uint2*>(mixed_h + oidx1) = make_uint2(
                  *reinterpret_cast<const uint32_t*>(&h45), *reinterpret_cast<const uint32_t*>(&h67));
            } else {
              if (i0_1 + 0 < hidden) mixed_h[oidx1 + 0] = __float2half_rn(d0);
              if (i0_1 + 1 < hidden) mixed_h[oidx1 + 1] = __float2half_rn(d1);
              if (i0_1 + 2 < hidden) mixed_h[oidx1 + 2] = __float2half_rn(d2);
              if (i0_1 + 3 < hidden) mixed_h[oidx1 + 3] = __float2half_rn(d3);
            }
          }
        }
      }
    }
  } else {
    // BM == 16: single-buffered s_bd[0] (stays at 17.25 KiB -> 5 CTAs/SM <= 99 KiB), pre-loaded xn_reg0/1!
    run_up_blk(qa0, wid << 1,       0);
    run_up_blk(qb0, (wid << 1) | 1, 0);
    __syncthreads();

    const int ep_d_out0 = i0_base + ep_d;
    uint2 h_t0[EP_IT];
    #pragma unroll
    for (int it = 0; it < EP_IT; ++it) h_t0[it] = make_uint2(0u, 0u);

    #pragma unroll
    for (int it = 0; it < EP_IT; ++it) {
      const int  m    = ep_m0 + (it << 3);
      const bool m_ok = (m < rem);
      float v = 0.0f;
      if (m_ok && ep_d_out0 < hidden) {
        const float acc = dot_bd_sc(0, 0, m);
        const float g   = eval1_sigmoid_flat_l1_nofb(is_neutr, acc, sig_r, tbl, &ex, &tl);
        v = __half2float(xn_reg0[it]) * g;
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      const float o  = v * 0.25f;
      const float o1 = __shfl_xor_sync(0xFFFFFFFFu, o, 1);
      const float o2 = __shfl_xor_sync(0xFFFFFFFFu, o, 2);
      const float o3 = __shfl_xor_sync(0xFFFFFFFFu, o, 3);
      if (m_ok && ep_h == 0) {
        const size_t oidx = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(i0_base);
        if constexpr (WRITE_F32) {
          if (mixed_f32 != nullptr) {
            if (full4_0 && mf_a16) {
              *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o, o1, o2, o3);
            } else {
              if (i0_base + 0 < hidden) mixed_f32[oidx + 0] = o;
              if (i0_base + 1 < hidden) mixed_f32[oidx + 1] = o1;
              if (i0_base + 2 < hidden) mixed_f32[oidx + 2] = o2;
              if (i0_base + 3 < hidden) mixed_f32[oidx + 3] = o3;
            }
          }
        }
        if (mixed_h != nullptr) {
          const float c0 = fminf(fmaxf(o,  -65000.0f), 65000.0f);
          const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
          const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
          const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
          if (full8 && mh_a16) {
            const __half2 h01 = __floats2half2_rn(c0, c1);
            const __half2 h23 = __floats2half2_rn(c2, c3);
            h_t0[it] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                  *reinterpret_cast<const uint32_t*>(&h23));
          } else if (full4_0 && mh_a8) {
            const __half2 h01 = __floats2half2_rn(c0, c1);
            const __half2 h23 = __floats2half2_rn(c2, c3);
            *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h01),
                *reinterpret_cast<const uint32_t*>(&h23));
          } else {
            if (i0_base + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
            if (i0_base + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
            if (i0_base + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
            if (i0_base + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
          }
        }
      }
    }

    if (has_t1) {
      __syncthreads();
      run_up_blk(qa1, wid << 1,       0);
      run_up_blk(qb1, (wid << 1) | 1, 0);
      __syncthreads();

      const int  i0_1      = i0_base + 4;
      const int  ep_d_out1 = i0_1 + ep_d;
      const bool full4_1   = (i0_1 + 4 <= hidden);

      #pragma unroll
      for (int it = 0; it < EP_IT; ++it) {
        const int  m    = ep_m0 + (it << 3);
        const bool m_ok = (m < rem);
        float v = 0.0f;
        if (m_ok && ep_d_out1 < hidden) {
          const float acc = dot_bd_sc(0, 1, m);
          const float g   = eval1_sigmoid_flat_l1_nofb(is_neutr, acc, sig_r, tbl, &ex, &tl);
          v = __half2float(xn_reg1[it]) * g;
        }
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
        v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
        const float o  = v * 0.25f;
        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, o, 1);
        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, o, 2);
        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, o, 3);
        if (m_ok && ep_h == 0) {
          const size_t oidx0 = static_cast<size_t>(m) * static_cast<size_t>(hidden) + static_cast<size_t>(i0_base);
          const size_t oidx1 = oidx0 + 4u;
          if constexpr (WRITE_F32) {
            if (mixed_f32 != nullptr) {
              if (full4_1 && mf_a16) {
                *reinterpret_cast<float4*>(mixed_f32 + oidx1) = make_float4(o, o1, o2, o3);
              } else {
                if (i0_1 + 0 < hidden) mixed_f32[oidx1 + 0] = o;
                if (i0_1 + 1 < hidden) mixed_f32[oidx1 + 1] = o1;
                if (i0_1 + 2 < hidden) mixed_f32[oidx1 + 2] = o2;
                if (i0_1 + 3 < hidden) mixed_f32[oidx1 + 3] = o3;
              }
            }
          }
          if (mixed_h != nullptr) {
            const float c0 = fminf(fmaxf(o,  -65000.0f), 65000.0f);
            const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
            const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
            const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
            if (full8 && mh_a16) {
              const __half2 h01 = __floats2half2_rn(c0, c1);
              const __half2 h23 = __floats2half2_rn(c2, c3);
              *reinterpret_cast<uint4*>(mixed_h + oidx0) = make_uint4(
                  h_t0[it].x, h_t0[it].y,
                  *reinterpret_cast<const uint32_t*>(&h01),
                  *reinterpret_cast<const uint32_t*>(&h23));
            } else if (full4_1 && mh_a8) {
              const __half2 h01 = __floats2half2_rn(c0, c1);
              const __half2 h23 = __floats2half2_rn(c2, c3);
              *reinterpret_cast<uint2*>(mixed_h + oidx1) = make_uint2(
                  *reinterpret_cast<const uint32_t*>(&h01),
                  *reinterpret_cast<const uint32_t*>(&h23));
            } else {
              if (i0_1 + 0 < hidden) mixed_h[oidx1 + 0] = __float2half_rn(c0);
              if (i0_1 + 1 < hidden) mixed_h[oidx1 + 1] = __float2half_rn(c1);
              if (i0_1 + 2 < hidden) mixed_h[oidx1 + 2] = __float2half_rn(c2);
              if (i0_1 + 3 < hidden) mixed_h[oidx1 + 3] = __float2half_rn(c3);
            }
          }
        }
      }
    }
  }
  if constexpr (USE_PDL) strata_pdl_launch_dependents();
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

template <int BM, bool USE_PDL, int FUSE_COMB>
__host__ static inline int strata_hc_v17_down_max_ctas(cudaStream_t stream = nullptr) {
  // [NEW-P2-4] Cache max per-SM occupancy (blocks/SM) once when !capturing (SM-count independent),
  // then multiply by live strata_qwen_effective_num_sms() on every call!
  static int s_cached_bps = -1;
  const int sms = strata_qwen_effective_num_sms();
  if (s_cached_bps >= 0) {
    return (s_cached_bps > 0 && sms > 0) ? (s_cached_bps * sms) : 0;
  }
  auto fn = k_v17_hc_down_q8p_mma_reg<BM, USE_PDL, FUSE_COMB>;
  int bps = 0;
  cudaError_t err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, 128, 0);
  int best_bps = (err == cudaSuccess && bps > 0) ? bps : 0;
  cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
  const bool capturing =
      (stream != nullptr) &&
      (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess) &&
      (cap_st != cudaStreamCaptureStatusNone);
  if (capturing) {
    // Do not invoke cudaFuncSetAttribute during CUDA Graph capture; leave uncached for next eager call.
    return (best_bps > 0 && sms > 0) ? (best_bps * sms) : 0;
  }
  const int carves[3] = {50, 75, 100};
  int best_carve = -1;
  for (int i = 0; i < 3; ++i) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carves[i]);
    bps = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fn, 128, 0);
    if (err == cudaSuccess && bps > best_bps) {
      best_bps = bps;
      best_carve = carves[i];
    }
  }
  if (best_carve >= 0) {
    (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, best_carve);
  }
  s_cached_bps = best_bps;
  return (best_bps > 0 && sms > 0) ? (best_bps * sms) : 0;
}

__host__ static inline bool strata_hc_v17_fuse_comb_occ_ok(
    int32_t M, bool has_inj, bool use_pdl, int32_t mode, cudaStream_t stream = nullptr) {
  (void)has_inj;
  if (!strata_hc_v17_fuse_comb_m_ok(M, mode)) return false;
  constexpr int need = 256;
  auto check_fc = [&](auto bm_tag, auto pdl_tag, auto fc_tag) -> bool {
    return strata_hc_v17_down_max_ctas<
        decltype(bm_tag)::value, decltype(pdl_tag)::value, decltype(fc_tag)::value>(stream) >= need;
  };
  auto check_pdl = [&](auto bm_tag, auto fc_tag) -> bool {
    return use_pdl ? check_fc(bm_tag, std::integral_constant<bool, true>{}, fc_tag)
                   : check_fc(bm_tag, std::integral_constant<bool, false>{}, fc_tag);
  };
  auto check_bm = [&](auto bm_tag) -> bool {
    return (mode == 1) ? check_pdl(bm_tag, std::integral_constant<int, 1>{})
                       : check_pdl(bm_tag, std::integral_constant<int, 2>{});
  };
  if (M <= 4)      return check_bm(std::integral_constant<int, 4>{});
  else if (M <= 8) return check_bm(std::integral_constant<int, 8>{});
  else             return check_bm(std::integral_constant<int, 16>{});
}

__host__ static inline bool strata_launch_hc_v17_2k(
    const uint8_t* w_down_mma,
    const uint8_t* w_inj_ptr, int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    const __half* x_h, int32_t M,
    float* d_hc_down_tmp, uint32_t* d_hc_down_cnt,
    __half* y_lo_h, float* y_inj, float inv_hc,
    const uint8_t* w_up_mma, int32_t hidden, int32_t hc, int32_t lr,
    float* up_mixed_f32, __half* mixed_h_out,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    cudaStream_t stream,
    const StrataHcFuseCombArgs* fuse_comb = nullptr) {
  const int32_t m_min = strata_hc_v17_m1_enabled() ? 1 : 2;
  if (!strata_hc_v17_2k_enabled() ||
      w_down_mma == nullptr || w_up_mma == nullptr ||
      d_hc_down_tmp == nullptr || d_hc_down_cnt == nullptr || y_lo_h == nullptr ||
      M < m_min || M > 16 || hidden != 2048 || hc != 4 || lr != 256) {
    return false;
  }
  if (((reinterpret_cast<uintptr_t>(w_down_mma) | reinterpret_cast<uintptr_t>(w_up_mma)) & 31u) != 0u) {
    return false;
  }
  const bool has_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr);
  if (has_inj && (inj_qtype != GGML_BF16 || inj_rows > 4 || inj_rb <= 0)) {
    return false;
  }
  const bool use_pdl   = strata_hc_down_splitk_pdl_enabled();
  const bool write_f32 = (up_mixed_f32 != nullptr);
  int32_t fc_mode = 0;
  if (fuse_comb != nullptr && (fuse_comb->mode == 1 || fuse_comb->mode == 2)) {
    if (!strata_hc_v17_fuse_comb_enabled() ||
        !strata_hc_fuse_comb_args_ok(fuse_comb, hidden) ||
        !strata_hc_v17_fuse_comb_occ_ok(M, has_inj, use_pdl, fuse_comb->mode, stream)) {
      return false;
    }
    fc_mode = fuse_comb->mode;
  }
  const __half* const eff_x_h = (fc_mode != 0) ? fuse_comb->y_xn_h : x_h;
  if (eff_x_h == nullptr) return false;

  float* inj_arg = has_inj ? y_inj : static_cast<float*>(nullptr);
  const dim3 g_dn(256u, 1u, 1u);
  const dim3 g_up = strata_hc_v17_up_grid(hidden);
  const StrataHcFuseCombArgs comb_arg = (fc_mode != 0) ? *fuse_comb : StrataHcFuseCombArgs{};

  auto launch_bm = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    auto launch_wf_fc = [&](auto wf_tag, auto fc_tag) {
      constexpr bool WF = decltype(wf_tag)::value;
      constexpr int  FC = decltype(fc_tag)::value;
      if (use_pdl) {
        strata_hc_launch_pdl(
            k_v17_hc_down_q8p_mma_reg<BM, true, FC>, g_dn, dim3(128), 0, stream,
            w_down_mma, w_inj_ptr, inj_rows, inj_rb,
            (FC != 0) ? static_cast<const __half*>(nullptr) : eff_x_h, M,
            d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl, comb_arg);
        strata_hc_launch_pdl(
            k_v17_hc_up_q8p_mma_reg<BM, WF, true>, g_up, dim3(128), 0, stream,
            w_up_mma, hidden, M, y_lo_h, eff_x_h,
            WF ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
            is_neutr, tbl, d_ex, d_tl);
      } else {
        k_v17_hc_down_q8p_mma_reg<BM, false, FC><<<g_dn, dim3(128), 0, stream>>>(
            w_down_mma, w_inj_ptr, inj_rows, inj_rb,
            (FC != 0) ? static_cast<const __half*>(nullptr) : eff_x_h, M,
            d_hc_down_tmp, d_hc_down_cnt, y_lo_h, inj_arg, inv_hc,
            is_neutr, tbl, d_ex, d_tl, comb_arg);
        k_v17_hc_up_q8p_mma_reg<BM, WF, false><<<g_up, dim3(128), 0, stream>>>(
            w_up_mma, hidden, M, y_lo_h, eff_x_h,
            WF ? up_mixed_f32 : static_cast<float*>(nullptr), mixed_h_out,
            is_neutr, tbl, d_ex, d_tl);
      }
    };
    auto launch_wf = [&](auto wf_tag) {
      if (fc_mode == 1)      launch_wf_fc(wf_tag, std::integral_constant<int, 1>{});
      else if (fc_mode == 2) launch_wf_fc(wf_tag, std::integral_constant<int, 2>{});
      else                   launch_wf_fc(wf_tag, std::integral_constant<int, 0>{});
    };
    if (write_f32) launch_wf(std::integral_constant<bool, true>{});
    else           launch_wf(std::integral_constant<bool, false>{});
  };

  if (M <= 4)      launch_bm(std::integral_constant<int, 4>{});
  else if (M <= 8) launch_bm(std::integral_constant<int, 8>{});
  else             launch_bm(std::integral_constant<int, 16>{});
  return true;
}

// =============================================================================
// 2H. Opt-in FP8 (E4M3FN) Tensor-Core HyperConnection Kernels (ready for v9.1)
//
// Byte footprint (1 B/elem payload, 2x smaller than BF16, zero 32-elem scale overhead vs Q8_P):
//   - w_down_fp8 : [down_rows, 8192] uint8_t E4M3FN (2.00 MiB/layer = 160 MiB/80 layers vs 320 MiB BF16)
//   - w_down_sc  : [down_rows] optional per-row float scale (nullptr -> 1.0f; 1 KiB/layer)
//   - w_up_fp8   : [4 * hidden, 256] uint8_t E4M3FN (2.00 MiB/layer = 160 MiB/80 layers vs 320 MiB BF16)
//   - w_up_sc    : [4 * hidden] optional per-row float scale (nullptr -> 1.0f; 32 KiB/layer)
// Uses 1-cycle hardware cvt.rn.f16x2.e4m3x2 on sm_89+/sm_120a (LUT-free bitwise fallback < sm_89)
// and accumulates directly across K in mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
// =============================================================================

template <int R_CTA = 2>
__host__ static inline dim3 m9_hc_down_fp8_tc_grid(int32_t down_rows, int32_t eff_inj_rows) {
  static_assert(R_CTA == 2 || R_CTA == 4 || R_CTA == 8, "m9_hc_down_fp8_tc_grid supports R_CTA in {2, 4, 8}");
  const int32_t inj = (eff_inj_rows > 0) ? eff_inj_rows : 0;
  return dim3(static_cast<uint32_t>((down_rows / R_CTA) + inj), 1u, 1u);
}

__host__ static inline dim3 m9_hc_up_fp8_tc_grid(int32_t hidden) {
  return dim3(static_cast<uint32_t>((hidden + 3) >> 2), 1u, 1u);
}

template <int BM, int R_CTA = 2>
__global__ __launch_bounds__(256, 3)
void k_m9_hc_down_fp8_tc(
    const uint8_t* __restrict__ w_down_fp8,
    const float* __restrict__ w_down_sc,
    int32_t down_rows,
    const uint8_t* __restrict__ w_inj_ptr, int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* __restrict__ x_h, int32_t M,
    __half* __restrict__ y_lo_h, float* __restrict__ y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM == 4 || BM == 8 || BM == 16, "k_m9_hc_down_fp8_tc supports BM in {4, 8, 16}");
  static_assert(R_CTA == 2 || R_CTA == 4 || R_CTA == 8, "k_m9_hc_down_fp8_tc supports R_CTA in {2, 4, 8}");
  if (cols != 8192 || down_rows != 256 || M <= 0 || M > BM) return;

  constexpr int NT         = (BM + 7) >> 3;
  constexpr int K_TILE     = (BM <= 8) ? 1024 : 512;
  constexpr int K_BLKS     = K_TILE >> 5;           // 32 (BM<=8) or 16 (BM=16)
  constexpr int B_PER_WARP = K_BLKS >> 3;           //  4 (BM<=8) or  2 (BM=16)
  constexpr int U4_PER_TOK = K_TILE >> 3;           // 128 or 64
  constexpr int TOK_STEP   = 256 / U4_PER_TOK;      //   2 or  4
  constexpr int N_TILES_2  = 8192 / K_TILE;         //   8 or 16
  constexpr int N_SUB_4    = 2048 / K_TILE;         //   2 or  4
  constexpr int N_SUB_8    = 1024 / K_TILE;         //   1 or  2

  alignas(16) __shared__ __half s_x[BM][K_TILE];    // BM=4: 8 KB; BM=8: 16 KB; BM=16: 16 KB
  alignas(16) __shared__ union {
    uint8_t s_aq[R_CTA][K_TILE + 16];               // 0 B scale SMEM
    float   s_red[8][BM][R_CTA];
  } sm;

  const int  eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const int  bx      = static_cast<int>(blockIdx.x);
  const bool is_inj  = (bx < eff_inj);
  const int  dn_bx   = bx - eff_inj;
  if (!is_inj && (dn_bx < 0 || dn_bx >= (down_rows / R_CTA))) return;
  if (is_inj && inj_qtype != GGML_BF16 && inj_qtype != GGML_F32) return;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int rem  = min(BM, M);
  const uint64_t ef_pol = strata_l2_evict_first_policy();

  const bool dn_a32  = (!is_inj) && ((reinterpret_cast<uintptr_t>(w_down_fp8) & 31u) == 0u);
  const bool x_a16   = ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u);
  const bool x_a8    = ((reinterpret_cast<uintptr_t>(x_h) & 7u) == 0u);
  const bool inj_a16 = is_inj && (((reinterpret_cast<uintptr_t>(w_inj_ptr) | static_cast<uintptr_t>(inj_rb)) & 15u) == 0u);

  auto load_fp8_blk = [&](int row, int blk, uint4& out_a, uint4& out_b) {
    const uint8_t* bp = w_down_fp8 + static_cast<size_t>(row) * 8192u + (blk << 5);
    if (dn_a32) {
      ld_global_evict_first_256b(bp, out_a, out_b);
    } else {
      out_a = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
      out_b = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                         hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
    }
  };

  uint4 qa0 = make_uint4(0u, 0u, 0u, 0u), qb0 = make_uint4(0u, 0u, 0u, 0u);
  uint4 qa1 = make_uint4(0u, 0u, 0u, 0u), qb1 = make_uint4(0u, 0u, 0u, 0u);
  uint4 inj_pre = make_uint4(0u, 0u, 0u, 0u);
  const int r_base = dn_bx * R_CTA;
  if (!is_inj) {
    if constexpr (R_CTA == 2) {
      load_fp8_blk(r_base + 0, tid, qa0, qb0);
      load_fp8_blk(r_base + 1, tid, qa1, qb1);
    } else if constexpr (R_CTA == 4) {
      load_fp8_blk(r_base + (wid >> 1), ((wid & 1) << 5) + lane, qa0, qb0);
    } else {
      load_fp8_blk(r_base + wid, lane, qa0, qb0);
    }
  } else if (inj_a16) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    inj_pre = ld_global_evict_first_u4(rp + (tid << 4), ef_pol);
  }

  strata_pdl_wait();

  auto ld_x_u4 = [&](const __half* xp) -> uint4 {
    if (x_a16) return __ldg(reinterpret_cast<const uint4*>(xp));
    const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
    const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
    const __half2 h45 = __halves2half2(__ldg(xp + 4), __ldg(xp + 5));
    const __half2 h67 = __halves2half2(__ldg(xp + 6), __ldg(xp + 7));
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                      *reinterpret_cast<const uint32_t*>(&h23),
                      *reinterpret_cast<const uint32_t*>(&h45),
                      *reinterpret_cast<const uint32_t*>(&h67));
  };

  if (is_inj) {
    const uint8_t* rp = w_inj_ptr + static_cast<size_t>(bx) * inj_rb;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (inj_qtype == GGML_BF16) {
      #pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int j = tid + (s << 8);
        uint4 v;
        if (s == 0 && inj_a16) {
          v = inj_pre;
        } else if (inj_a16) {
          v = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
        } else {
          const uint8_t* bp = rp + (j << 4);
          v = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
        const int el0 = j << 3;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const uint4 xv = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + el0);
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          const float2 x2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
          const float2 x3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
          acc[m] = fmaf(f0.x, x0.x, fmaf(f0.y, x0.y, fmaf(f1.x, x1.x, fmaf(f1.y, x1.y,
                   fmaf(f2.x, x2.x, fmaf(f2.y, x2.y, fmaf(f3.x, x3.x, fmaf(f3.y, x3.y, acc[m]))))))));
        }
      }
    } else {
      #pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int j = tid + (s << 8);
        uint4 u;
        if (s == 0 && inj_a16) {
          u = inj_pre;
        } else if (inj_a16) {
          u = ld_global_evict_first_u4(rp + (j << 4), ef_pol);
        } else {
          const uint8_t* bp = rp + (j << 4);
          u = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                         hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
        }
        const float4 wv = *reinterpret_cast<const float4*>(&u);
        const int el0 = j << 2;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          if (m >= rem) break;
          const __half* xp = x_h + static_cast<size_t>(m) * 8192u + el0;
          uint2 xv;
          if (x_a8) {
            xv = __ldg(reinterpret_cast<const uint2*>(xp));
          } else {
            const __half2 h01 = __halves2half2(__ldg(xp + 0), __ldg(xp + 1));
            const __half2 h23 = __halves2half2(__ldg(xp + 2), __ldg(xp + 3));
            xv = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                            *reinterpret_cast<const uint32_t*>(&h23));
          }
          const float2 x0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
          const float2 x1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
          acc[m] = fmaf(wv.x, x0.x, fmaf(wv.y, x0.y, fmaf(wv.z, x1.x, fmaf(wv.w, x1.y, acc[m]))));
        }
      }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m >= rem) break;
      const float sum = warp_reduce_sum(acc[m]);
      if (lane == 0) sm.s_red[wid][m][0] = sum;
    }
    __syncthreads();
    strata_pdl_launch_dependents();

    if (wid == 0 && lane < rem) {
      const float sum = (((sm.s_red[0][lane][0] + sm.s_red[1][lane][0]) +
                          (sm.s_red[2][lane][0] + sm.s_red[3][lane][0])) +
                         ((sm.s_red[4][lane][0] + sm.s_red[5][lane][0]) +
                          (sm.s_red[6][lane][0] + sm.s_red[7][lane][0]))) * inv_hc;
      y_inj[static_cast<size_t>(lane) * inj_rows + bx] = sum;
    }
    return;
  }

  const int grp    = lane >> 2;
  const int t4     = lane & 3;
  const int c8     = tid & (U4_PER_TOK - 1);
  const int m_init = tid / U4_PER_TOK;
  const bool row_v = (grp < R_CTA);

  auto load_sx_tile = [&](int k_col_beg) {
    #pragma unroll
    for (int m = m_init; m < BM; m += TOK_STEP) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < rem) {
        v = ld_x_u4(x_h + static_cast<size_t>(m) * 8192u + k_col_beg + (c8 << 3));
      }
      const int sw_c8 = c8 ^ (m & 7);
      *reinterpret_cast<uint4*>(&s_x[m][sw_c8 << 3]) = v;
    }
  };

  float acc0[NT], acc1[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

  auto compute_tile_fp8 = [&]() {
    #pragma unroll
    for (int bi = 0; bi < B_PER_WARP; ++bi) {
      const int b = (wid * B_PER_WARP) + bi;
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int a_off = (b << 5) + (h << 4) + (t4 << 1);
        const uint32_t a0 = row_v ? hc_e4m3x2_to_h2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_aq[grp][a_off]))     : 0u;
        const uint32_t a2 = row_v ? hc_e4m3x2_to_h2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_aq[grp][a_off + 8])) : 0u;
        const int u4_0 = (b << 2) + (h << 1);
        const int sw0  = u4_0 ^ grp;
        const int sw1  = sw0 ^ 1;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
          const int bt = (t << 3) + grp;
          const bool bt_v = (bt < BM);
          const int bt_s = bt_v ? bt : 0;
          const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][(sw0 << 3) + (t4 << 1)]) : 0u;
          const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&s_x[bt_s][(sw1 << 3) + (t4 << 1)]) : 0u;
          float d2 = 0.0f, d3 = 0.0f;
          mma_m16n8k16_f16(acc0[t], acc1[t], d2, d3, a0, 0u, a2, 0u, b0, b1);
        }
      }
    }
  };

  if constexpr (R_CTA == 2) {
    #pragma unroll 1
    for (int kt = 0; kt < N_TILES_2; ++kt) {
      const int lb = tid - kt * K_BLKS;
      if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
        *reinterpret_cast<uint4*>(&sm.s_aq[0][lb << 5])        = qa0;
        *reinterpret_cast<uint4*>(&sm.s_aq[0][(lb << 5) | 16]) = qb0;
        *reinterpret_cast<uint4*>(&sm.s_aq[1][lb << 5])        = qa1;
        *reinterpret_cast<uint4*>(&sm.s_aq[1][(lb << 5) | 16]) = qb1;
      }
      load_sx_tile(kt * K_TILE);
      __syncthreads();
      compute_tile_fp8();
      if (kt + 1 < N_TILES_2) __syncthreads();
    }
  } else if constexpr (R_CTA == 4) {
    const int lr = wid >> 1;
    const int kh = wid & 1;
    #pragma unroll 1
    for (int wb = 0; wb < 4; ++wb) {
      const bool has_nx = (wb + 1 < 4);
      if (has_nx) load_fp8_blk(r_base + lr, ((wb + 1) << 6) + (kh << 5) + lane, qa1, qb1);
      #pragma unroll 1
      for (int sub = 0; sub < N_SUB_4; ++sub) {
        const int lb = ((kh << 5) + lane) - sub * K_BLKS;
        if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
          *reinterpret_cast<uint4*>(&sm.s_aq[lr][lb << 5])        = qa0;
          *reinterpret_cast<uint4*>(&sm.s_aq[lr][(lb << 5) | 16]) = qb0;
        }
        load_sx_tile((wb << 11) + sub * K_TILE);
        __syncthreads();
        compute_tile_fp8();
        if (has_nx || sub + 1 < N_SUB_4) __syncthreads();
      }
      if (has_nx) { qa0 = qa1; qb0 = qb1; }
    }
  } else {
    #pragma unroll 1
    for (int wb = 0; wb < 8; ++wb) {
      const bool has_nx = (wb + 1 < 8);
      if (has_nx) load_fp8_blk(r_base + wid, ((wb + 1) << 5) + lane, qa1, qb1);
      #pragma unroll 1
      for (int sub = 0; sub < N_SUB_8; ++sub) {
        const int lb = lane - sub * K_BLKS;
        if (static_cast<unsigned>(lb) < static_cast<unsigned>(K_BLKS)) {
          *reinterpret_cast<uint4*>(&sm.s_aq[wid][lb << 5])        = qa0;
          *reinterpret_cast<uint4*>(&sm.s_aq[wid][(lb << 5) | 16]) = qb0;
        }
        load_sx_tile((wb << 10) + sub * K_TILE);
        __syncthreads();
        compute_tile_fp8();
        if (has_nx || sub + 1 < N_SUB_8) __syncthreads();
      }
      if (has_nx) { qa0 = qa1; qb0 = qb1; }
    }
  }

  __syncthreads();
  if (row_v) {
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tok0 = (t << 3) + (t4 << 1);
      const int tok1 = tok0 + 1;
      if (tok0 < rem) sm.s_red[wid][tok0][grp] = acc0[t];
      if (tok1 < rem) sm.s_red[wid][tok1][grp] = acc1[t];
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();

  if (wid < R_CTA) {
    float ex = 0.0f, tl = 0.0f;
    const int g_cnt = (rem + 3) >> 2;
    const size_t r = static_cast<size_t>(r_base + wid);
    const float row_sc = (w_down_sc != nullptr) ? __ldg(w_down_sc + r) : 1.0f;
    const float scale_tot = inv_hc * row_sc;
    if (lane < g_cnt) {
      const int m0 = lane << 2;
      auto sum8 = [&](int m) -> float {
        if (m >= rem) return 0.0f;
        return (((sm.s_red[0][m][wid] + sm.s_red[1][m][wid]) +
                 (sm.s_red[2][m][wid] + sm.s_red[3][m][wid])) +
                ((sm.s_red[4][m][wid] + sm.s_red[5][m][wid]) +
                 (sm.s_red[6][m][wid] + sm.s_red[7][m][wid]))) * scale_tot;
      };
      const float s0 = sum8(m0 + 0);
      const float s1 = sum8(m0 + 1);
      const float s2 = sum8(m0 + 2);
      const float s3 = sum8(m0 + 3);
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      hc_eval_silu_4_exact(is_neutr, tbl, s0, s1, s2, s3, a0, a1, a2, a3, &ex, &tl);
      if (m0 + 0 < rem) y_lo_h[static_cast<size_t>(m0 + 0) * 256u + r] = __float2half_rn(fminf(fmaxf(a0, -65000.0f), 65000.0f));
      if (m0 + 1 < rem) y_lo_h[static_cast<size_t>(m0 + 1) * 256u + r] = __float2half_rn(fminf(fmaxf(a1, -65000.0f), 65000.0f));
      if (m0 + 2 < rem) y_lo_h[static_cast<size_t>(m0 + 2) * 256u + r] = __float2half_rn(fminf(fmaxf(a2, -65000.0f), 65000.0f));
      if (m0 + 3 < rem) y_lo_h[static_cast<size_t>(m0 + 3) * 256u + r] = __float2half_rn(fminf(fmaxf(a3, -65000.0f), 65000.0f));
    }
    if (is_neutr) {
      float tex = ex, ttl = tl;
      tex += __shfl_down_sync(0xFFFFFFFFu, tex, 2);
      ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 2);
      tex += __shfl_down_sync(0xFFFFFFFFu, tex, 1);
      ttl += __shfl_down_sync(0xFFFFFFFFu, ttl, 1);
      if (lane == 0) {
        if (tex != 0.0f && d_ex != nullptr) atomicAdd(d_ex + CH_HC_SILU, tex);
        if (ttl != 0.0f && d_tl != nullptr) atomicAdd(d_tl + CH_HC_SILU, ttl);
      }
    }
  }
}

template <int BM, bool USE_TC = (BM > 1)>
struct Fp8HcUpSmem {
  alignas(16) __half  s_lo_h[BM][264];   // BM=4: 2,112 B; BM=8: 4,224 B; BM=16: 8,448 B
  alignas(16) uint8_t s_aq[4][4][272];   // 4,352 B (0 B scale SMEM)
  alignas(16) float   s_sig[BM][4][4];   // BM=4:   256 B; BM=8:   512 B; BM=16: 1,024 B
};                                       // Total: BM=4: 6,720 B; BM=8: 9,088 B; BM=16: 13,824 B

template <int BM>
struct Fp8HcUpSmem<BM, false> {
  alignas(16) float4 s_lo_f4[8][9];      // 1,152 B
  alignas(16) float  s_sig[BM][4][4];    //    64 B
};

template <int BM, bool X_F16>
__global__ __launch_bounds__(128, 6)
void k_m9_hc_up_fp8_tc(
    const uint8_t* __restrict__ w_up_fp8,
    const float* __restrict__ w_up_sc,
    int32_t hidden, int32_t M,
    const void* __restrict__ hc_lo_ptr,
    const void* __restrict__ xn_ptr,
    float* __restrict__ mixed_f32,
    __half* __restrict__ mixed_h,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(BM >= 1 && BM <= 16, "k_m9_hc_up_fp8_tc supports BM in 1..16");
  constexpr int NT = (BM + 7) >> 3;
  const int i0 = static_cast<int>(blockIdx.x) << 2;
  if (i0 >= hidden || M <= 0) return;

  __shared__ Fp8HcUpSmem<BM> sm;

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;   // 0..3 = stream s_id
  const int lane = tid & 31;
  const int r    = lane >> 3;  // 0..3 = dim within 4-dim tile
  const int k    = lane & 7;   // 0..7 = 32-elem E4M3FN chunk
  const int rem  = min(BM, M);

  const bool q_a32  = ((reinterpret_cast<uintptr_t>(w_up_fp8) & 31u) == 0u);
  const bool lo_a16 = ((reinterpret_cast<uintptr_t>(hc_lo_ptr) & 15u) == 0u);

  const int d_clamped = min(i0 + r, hidden - 1);
  const size_t row_base = static_cast<size_t>(wid * hidden + d_clamped);
  uint4 qa = make_uint4(0u, 0u, 0u, 0u), qb = make_uint4(0u, 0u, 0u, 0u);
  if (q_a32) {
    ld_global_evict_first_256b(w_up_fp8 + (row_base << 8) + (k << 5), qa, qb);
  } else {
    const uint8_t* bp = w_up_fp8 + (row_base << 8) + (k << 5);
    qa = make_uint4(hc_ldg_u32_safe(bp + 0, false),  hc_ldg_u32_safe(bp + 4, false),
                    hc_ldg_u32_safe(bp + 8, false),  hc_ldg_u32_safe(bp + 12, false));
    qb = make_uint4(hc_ldg_u32_safe(bp + 16, false), hc_ldg_u32_safe(bp + 20, false),
                    hc_ldg_u32_safe(bp + 24, false), hc_ldg_u32_safe(bp + 28, false));
  }

  strata_pdl_wait();

  float ex = 0.0f, tl = 0.0f;

  if constexpr (BM == 1) {
    if constexpr (X_F16) {
      if (tid < 32) {
        const __half* lo_h = reinterpret_cast<const __half*>(hc_lo_ptr) + (tid << 3);
        float4 f0, f1;
        if (lo_a16) {
          const uint4 v = __ldg(reinterpret_cast<const uint4*>(lo_h));
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
          const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
          const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
          f0 = make_float4(p0.x, p0.y, p1.x, p1.y);
          f1 = make_float4(p2.x, p2.y, p3.x, p3.y);
        } else {
          f0 = make_float4(__half2float(__ldg(lo_h + 0)), __half2float(__ldg(lo_h + 1)),
                           __half2float(__ldg(lo_h + 2)), __half2float(__ldg(lo_h + 3)));
          f1 = make_float4(__half2float(__ldg(lo_h + 4)), __half2float(__ldg(lo_h + 5)),
                           __half2float(__ldg(lo_h + 6)), __half2float(__ldg(lo_h + 7)));
        }
        const int kb = tid >> 2;
        const int c2 = (tid & 3) << 1;
        sm.s_lo_f4[kb][c2 + 0] = f0;
        sm.s_lo_f4[kb][c2 + 1] = f1;
      }
    } else {
      if (tid < 64) {
        const float* lo_f = reinterpret_cast<const float*>(hc_lo_ptr) + (tid << 2);
        const float4 fv = lo_a16
            ? __ldg(reinterpret_cast<const float4*>(lo_f))
            : make_float4(__ldg(lo_f + 0), __ldg(lo_f + 1), __ldg(lo_f + 2), __ldg(lo_f + 3));
        sm.s_lo_f4[tid >> 3][tid & 7] = fv;
      }
    }
    __syncthreads();

    auto dot4_fp8 = [](uint32_t w, float4 a, float s) -> float {
      const uint32_t h01 = hc_e4m3x2_to_h2_u32(static_cast<uint16_t>(w & 0xFFFFu));
      const uint32_t h23 = hc_e4m3x2_to_h2_u32(static_cast<uint16_t>(w >> 16));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
      return fmaf(f01.x, a.x, fmaf(f01.y, a.y, fmaf(f23.x, a.z, fmaf(f23.y, a.w, s))));
    };
    float p = 0.0f;
    p = dot4_fp8(qa.x, sm.s_lo_f4[k][0], p);
    p = dot4_fp8(qa.y, sm.s_lo_f4[k][1], p);
    p = dot4_fp8(qa.z, sm.s_lo_f4[k][2], p);
    p = dot4_fp8(qa.w, sm.s_lo_f4[k][3], p);
    p = dot4_fp8(qb.x, sm.s_lo_f4[k][4], p);
    p = dot4_fp8(qb.y, sm.s_lo_f4[k][5], p);
    p = dot4_fp8(qb.z, sm.s_lo_f4[k][6], p);
    p = dot4_fp8(qb.w, sm.s_lo_f4[k][7], p);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    if (k == 0) {
      const float row_sc = (w_up_sc != nullptr) ? __ldg(w_up_sc + row_base) : 1.0f;
      sm.s_sig[0][wid][r] = eval_sigmoid(is_neutr, tbl, p * row_sc, &ex, &tl);
    }
    __syncthreads();
    strata_pdl_launch_dependents();
  } else {
    const int c8 = tid & 31;
    const int m_init = tid >> 5;
    #pragma unroll
    for (int m = m_init; m < BM; m += 4) {
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (m < rem) {
        if constexpr (X_F16) {
          const __half* lp = reinterpret_cast<const __half*>(hc_lo_ptr) + static_cast<size_t>(m) * 256u + (c8 << 3);
          if (lo_a16) {
            v = __ldg(reinterpret_cast<const uint4*>(lp));
          } else {
            const __half2 h01 = __halves2half2(__ldg(lp + 0), __ldg(lp + 1));
            const __half2 h23 = __halves2half2(__ldg(lp + 2), __ldg(lp + 3));
            const __half2 h45 = __halves2half2(__ldg(lp + 4), __ldg(lp + 5));
            const __half2 h67 = __halves2half2(__ldg(lp + 6), __ldg(lp + 7));
            v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                           *reinterpret_cast<const uint32_t*>(&h23),
                           *reinterpret_cast<const uint32_t*>(&h45),
                           *reinterpret_cast<const uint32_t*>(&h67));
          }
        } else {
          const float* lp = reinterpret_cast<const float*>(hc_lo_ptr) + static_cast<size_t>(m) * 256u + (c8 << 3);
          float4 f0, f1;
          if (lo_a16) {
            f0 = __ldg(reinterpret_cast<const float4*>(lp));
            f1 = __ldg(reinterpret_cast<const float4*>(lp + 4));
          } else {
            f0 = make_float4(__ldg(lp + 0), __ldg(lp + 1), __ldg(lp + 2), __ldg(lp + 3));
            f1 = make_float4(__ldg(lp + 4), __ldg(lp + 5), __ldg(lp + 6), __ldg(lp + 7));
          }
          const __half2 h01 = __floats2half2_rn(fminf(fmaxf(f0.x, -65000.0f), 65000.0f), fminf(fmaxf(f0.y, -65000.0f), 65000.0f));
          const __half2 h23 = __floats2half2_rn(fminf(fmaxf(f0.z, -65000.0f), 65000.0f), fminf(fmaxf(f0.w, -65000.0f), 65000.0f));
          const __half2 h45 = __floats2half2_rn(fminf(fmaxf(f1.x, -65000.0f), 65000.0f), fminf(fmaxf(f1.y, -65000.0f), 65000.0f));
          const __half2 h67 = __floats2half2_rn(fminf(fmaxf(f1.z, -65000.0f), 65000.0f), fminf(fmaxf(f1.w, -65000.0f), 65000.0f));
          v = make_uint4(*reinterpret_cast<const uint32_t*>(&h01),
                         *reinterpret_cast<const uint32_t*>(&h23),
                         *reinterpret_cast<const uint32_t*>(&h45),
                         *reinterpret_cast<const uint32_t*>(&h67));
        }
      }
      *reinterpret_cast<uint4*>(&sm.s_lo_h[m][c8 << 3]) = v;
    }

    *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][k << 5])        = qa;
    *reinterpret_cast<uint4*>(&sm.s_aq[wid][r][(k << 5) | 16]) = qb;
    __syncthreads();

    const int grp = lane >> 2;
    const int t4  = lane & 3;
    const bool row_v = (grp < 4);
    #pragma unroll 1
    for (int t = 0; t < NT; ++t) {
      if ((t << 3) < rem) {
        const int bt = (t << 3) + grp;
        const bool bt_v = (bt < BM);
        const int bt_s = bt_v ? bt : 0;
        float acc0 = 0.0f, acc1 = 0.0f;

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
          #pragma unroll
          for (int h = 0; h < 2; ++h) {
            const int off = (kb << 5) + (h << 4) + (t4 << 1);
            const uint32_t a0 = row_v ? hc_e4m3x2_to_h2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_aq[wid][grp][off]))     : 0u;
            const uint32_t a2 = row_v ? hc_e4m3x2_to_h2_u32(*reinterpret_cast<const uint16_t*>(&sm.s_aq[wid][grp][off + 8])) : 0u;
            const uint32_t b0 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_lo_h[bt_s][off])     : 0u;
            const uint32_t b1 = bt_v ? *reinterpret_cast<const uint32_t*>(&sm.s_lo_h[bt_s][off + 8]) : 0u;
            float d2 = 0.0f, d3 = 0.0f;
            mma_m16n8k16_f16(acc0, acc1, d2, d3, a0, 0u, a2, 0u, b0, b1);
          }
        }

        if (row_v) {
          const float row_sc = (w_up_sc != nullptr)
              ? __ldg(w_up_sc + static_cast<size_t>(wid * hidden + min(i0 + grp, hidden - 1)))
              : 1.0f;
          const int tok0 = (t << 3) + (t4 << 1);
          const int tok1 = tok0 + 1;
          float g0 = 0.0f, g1 = 0.0f;
          hc_eval_sigmoid_pair_exact(is_neutr, tbl, tok0 < rem, acc0 * row_sc, tok1 < rem, acc1 * row_sc, g0, g1, &ex, &tl);
          if (tok0 < rem) sm.s_sig[tok0][wid][grp] = g0;
          if (tok1 < rem) sm.s_sig[tok1][wid][grp] = g1;
        }
      }
    }
    __syncthreads();
    strata_pdl_launch_dependents();
  }

  if (wid < NT) {
    const int tok    = (NT == 1) ? (lane >> 2) : ((wid << 3) + (lane >> 2));
    const int s      = lane & 3;
    const bool active = (tok < rem);
    const bool full4  = (i0 + 4 <= hidden);
    const size_t hc_dim = static_cast<size_t>(4) * hidden;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (active) {
      const float g0 = sm.s_sig[tok][s][0];
      const float g1 = sm.s_sig[tok][s][1];
      const float g2 = sm.s_sig[tok][s][2];
      const float g3 = sm.s_sig[tok][s][3];
      if constexpr (X_F16) {
        const bool xn_a8 = ((reinterpret_cast<uintptr_t>(xn_ptr) & 7u) == 0u) && ((hidden & 3) == 0);
        const __half* xp = reinterpret_cast<const __half*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0;
        if (full4 && xn_a8) {
          const uint2 u = __ldg(reinterpret_cast<const uint2*>(xp));
          const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
          const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
          v0 = p0.x * g0; v1 = p0.y * g1; v2 = p1.x * g2; v3 = p1.y * g3;
        } else {
          if (i0 + 0 < hidden) v0 = __half2float(__ldg(xp + 0)) * g0;
          if (i0 + 1 < hidden) v1 = __half2float(__ldg(xp + 1)) * g1;
          if (i0 + 2 < hidden) v2 = __half2float(__ldg(xp + 2)) * g2;
          if (i0 + 3 < hidden) v3 = __half2float(__ldg(xp + 3)) * g3;
        }
      } else {
        const bool xn_a16 = ((reinterpret_cast<uintptr_t>(xn_ptr) & 15u) == 0u) && ((hidden & 3) == 0);
        const float* xp = reinterpret_cast<const float*>(xn_ptr) + static_cast<size_t>(tok) * hc_dim + static_cast<size_t>(s) * hidden + i0;
        if (full4 && xn_a16) {
          const float4 f = __ldg(reinterpret_cast<const float4*>(xp));
          v0 = f.x * g0; v1 = f.y * g1; v2 = f.z * g2; v3 = f.w * g3;
        } else {
          if (i0 + 0 < hidden) v0 = __ldg(xp + 0) * g0;
          if (i0 + 1 < hidden) v1 = __ldg(xp + 1) * g1;
          if (i0 + 2 < hidden) v2 = __ldg(xp + 2) * g2;
          if (i0 + 3 < hidden) v3 = __ldg(xp + 3) * g3;
        }
      }
    }
    v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2); v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
    v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2); v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
    v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 2); v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, 1);
    v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 2); v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, 1);
    if (active && s == 0) {
      const float o0 = v0 * 0.25f, o1 = v1 * 0.25f, o2 = v2 * 0.25f, o3 = v3 * 0.25f;
      const size_t oidx = static_cast<size_t>(tok) * hidden + i0;
      if (mixed_f32) {
        const bool mf_a16 = ((reinterpret_cast<uintptr_t>(mixed_f32) & 15u) == 0u) && ((hidden & 3) == 0);
        if (full4 && mf_a16) {
          *reinterpret_cast<float4*>(mixed_f32 + oidx) = make_float4(o0, o1, o2, o3);
        } else {
          if (i0 + 0 < hidden) mixed_f32[oidx + 0] = o0;
          if (i0 + 1 < hidden) mixed_f32[oidx + 1] = o1;
          if (i0 + 2 < hidden) mixed_f32[oidx + 2] = o2;
          if (i0 + 3 < hidden) mixed_f32[oidx + 3] = o3;
        }
      }
      if (mixed_h) {
        const float c0 = fminf(fmaxf(o0, -65000.0f), 65000.0f);
        const float c1 = fminf(fmaxf(o1, -65000.0f), 65000.0f);
        const float c2 = fminf(fmaxf(o2, -65000.0f), 65000.0f);
        const float c3 = fminf(fmaxf(o3, -65000.0f), 65000.0f);
        const bool mh_a8 = ((reinterpret_cast<uintptr_t>(mixed_h) & 7u) == 0u) && ((hidden & 3) == 0);
        if (full4 && mh_a8) {
          const __half2 h01 = __floats2half2_rn(c0, c1);
          const __half2 h23 = __floats2half2_rn(c2, c3);
          *reinterpret_cast<uint2*>(mixed_h + oidx) = make_uint2(
              *reinterpret_cast<const uint32_t*>(&h01),
              *reinterpret_cast<const uint32_t*>(&h23));
        } else {
          if (i0 + 0 < hidden) mixed_h[oidx + 0] = __float2half_rn(c0);
          if (i0 + 1 < hidden) mixed_h[oidx + 1] = __float2half_rn(c1);
          if (i0 + 2 < hidden) mixed_h[oidx + 2] = __float2half_rn(c2);
          if (i0 + 3 < hidden) mixed_h[oidx + 3] = __float2half_rn(c3);
        }
      }
    }
  }
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Host launchers ready for v9.1 wiring (no caller changes required yet).
template <int R_CTA = 2>
__host__ static inline void launch_m9_hc_down_fp8_tc(
    cudaStream_t stream,
    const uint8_t* w_down_fp8, const float* w_down_sc, int32_t down_rows,
    const uint8_t* w_inj_ptr, int32_t inj_qtype, int32_t inj_rows, int32_t inj_rb,
    int32_t cols, const __half* x_h, int32_t M,
    __half* y_lo_h, float* y_inj, float inv_hc,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl) {
  static_assert(R_CTA == 2 || R_CTA == 4 || R_CTA == 8, "launch_m9_hc_down_fp8_tc supports R_CTA in {2, 4, 8}");
  if (M <= 0 || M > 16 || w_down_fp8 == nullptr || x_h == nullptr || y_lo_h == nullptr) return;
  const int32_t eff_inj = (w_inj_ptr != nullptr && inj_rows > 0 && y_inj != nullptr) ? inj_rows : 0;
  const dim3 grid = m9_hc_down_fp8_tc_grid<R_CTA>(down_rows, eff_inj);
  if (M <= 4) {
    strata_launch_pdl(k_m9_hc_down_fp8_tc<4, R_CTA>, grid, dim3(256), 0, stream,
        w_down_fp8, w_down_sc, down_rows, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
        cols, x_h, M, y_lo_h, y_inj, inv_hc, is_neutr, tbl, d_ex, d_tl);
  } else if (M <= 8) {
    strata_launch_pdl(k_m9_hc_down_fp8_tc<8, R_CTA>, grid, dim3(256), 0, stream,
        w_down_fp8, w_down_sc, down_rows, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
        cols, x_h, M, y_lo_h, y_inj, inv_hc, is_neutr, tbl, d_ex, d_tl);
  } else {
    strata_launch_pdl(k_m9_hc_down_fp8_tc<16, R_CTA>, grid, dim3(256), 0, stream,
        w_down_fp8, w_down_sc, down_rows, w_inj_ptr, inj_qtype, inj_rows, inj_rb,
        cols, x_h, M, y_lo_h, y_inj, inv_hc, is_neutr, tbl, d_ex, d_tl);
  }
}

template <bool X_F16 = true>
__host__ static inline void launch_m9_hc_up_fp8_tc(
    cudaStream_t stream,
    const uint8_t* w_up_fp8, const float* w_up_sc, int32_t hidden, int32_t M,
    const void* hc_lo_ptr, const void* xn_ptr, float* mixed_f32, __half* mixed_h,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl) {
  if (M <= 0 || M > 16 || w_up_fp8 == nullptr || hc_lo_ptr == nullptr || xn_ptr == nullptr) return;
  const dim3 grid = m9_hc_up_fp8_tc_grid(hidden);
  if (M == 1) {
    strata_launch_pdl(k_m9_hc_up_fp8_tc<1, X_F16>, grid, dim3(128), 0, stream,
        w_up_fp8, w_up_sc, hidden, M, hc_lo_ptr, xn_ptr, mixed_f32, mixed_h, is_neutr, tbl, d_ex, d_tl);
  } else if (M <= 4) {
    strata_launch_pdl(k_m9_hc_up_fp8_tc<4, X_F16>, grid, dim3(128), 0, stream,
        w_up_fp8, w_up_sc, hidden, M, hc_lo_ptr, xn_ptr, mixed_f32, mixed_h, is_neutr, tbl, d_ex, d_tl);
  } else if (M <= 8) {
    strata_launch_pdl(k_m9_hc_up_fp8_tc<8, X_F16>, grid, dim3(128), 0, stream,
        w_up_fp8, w_up_sc, hidden, M, hc_lo_ptr, xn_ptr, mixed_f32, mixed_h, is_neutr, tbl, d_ex, d_tl);
  } else {
    strata_launch_pdl(k_m9_hc_up_fp8_tc<16, X_F16>, grid, dim3(128), 0, stream,
        w_up_fp8, w_up_sc, hidden, M, hc_lo_ptr, xn_ptr, mixed_f32, mixed_h, is_neutr, tbl, d_ex, d_tl);
  }
}

#endif  // !STRATA_HIP_AMD

}  // namespace strata
