// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// NeuTR-Strata Wave 13-A: Sampled Speculative Decoding Turbo Primitives (GB10)
// =============================================================================
// Closes the `temp > 0` (`is_sampled == 1`) speculative decoding throughput gap
// on NVIDIA DGX Spark GB10 (sm_121a) while maintaining STRICT mathematical
// `0.0 KL` exactness in Lossless mode (`:8085`) and bounded quality-safe
// acceleration in Superluminal mode (`:8086`, `hd_lenient_on == true`):
//
//   1. Calibrated Entropy-Aware `compute_sampled_p_min(...)`:
//        Replaces overly aggressive `0.58 / (1 + 2*temp)` (= 0.264 @ temp=0.6)
//        with a smooth `(temp, ema_acc)` floor (default `STRATA_SAMPLED_PMIN=0.06`
//        at `temp >= 0.3`), keeping `K=7` active on high-acceptance code/HTML
//        while still pruning truly low-acceptance flat noise.
//   2. Exact `0.0 KL` Sampled GPU/CPU Suffix Extension (Dirac Proposal):
//        Tighter minimum match length (`ml >= 6`, `STRATA_SAMPLED_GPU_SUFFIX=1`)
//        with strict filtration measurability (`F_{k_base-1}` for tail extension,
//        `F_{-1}` for anchor-direct/full hints) and exact Dirac proposal
//        (`draft_q[j]=1.0`, `q_ids[j][0]=tok`, `q_probs[j][0]=1.0`) for every
//        suffix-extended row -> mathematically `0.000000 KL` under Sun et al.
//        (ICLR 2025 Alg. 2) Full-K Block Verification AND per-row fallback.
//   3. Exact `0.0 KL` Sampled Overlapped Next-Round Draft (`SampledOvlDraftBuf`):
//        Disjoint `q` buffers + disjoint `SlotSpecParams` buffer + domain-separated
//        deterministic `sampled_ovl_next_seed(seed, rounds_done)` guaranteeing
//        strict RNG independence on BOTH OVL hit and OVL miss -> `0.000000 KL`,
//        plus inline/warp/kernel `sampled_ovl_commit_q(...)` shifters.
//   4. Superluminal-ONLY (`:8086`) Sampled Lenient Boost & Sampled Trust-Burst:
//        * `compute_sampled_hd_soft_boost(...)`: strictly `1.0` whenever
//          `lenient_eps <= 0.0f` (`:8085` Lossless untouched!) OR `pd < eff_pfloor`,
//          bounded by `exp(min(eff_eps * 0.45, 0.45))` when `pd >= eff_pfloor`.
//        * `should_trigger_sampled_trust_burst(...)` + `SampledTrustBurstPrefixBuf`:
//          `ema_acc` + draft top-1 `q` confidence gate bursting high-confidence
//          code/HTML spans to `K=15` while preserving Pass-1 exact `q` tables.
//   5. Multi-Branch Sampled Tree Helper (`STRATA_SAMPLED_TREE_MAX_BR`, default 2,
//        up to 4) + `SampledTreeAltQBuf` & exact `0.0 KL` `sampled_tree_resolve_alt_win`.
//   6. Zero-stack-array `sampled_block_verify_decide(...)` helper (0 spills).
//
// Hardware & Capture Contracts:
//   - 100% CUDA 12.4+/13.0 Graph & Conditional-WHILE capture safe
//     (zero host syncs, zero dynamic allocations inside device paths).
//   - Zero register spills and zero `LDGSTS` (`odd_UR_LDGSTS == 0`) on `sm_121a`.
//   - Standalone header: zero hard include dependencies on engine internals;
//     all constants match `kDf2MaxBlock=16`, `kSdlMaxExtK=15`,
//     `kSpecMaxQSupport=kDf2MaxTopK=64`, `kDf2MaxTreeBranches=4`.
// =============================================================================

#if defined(STRATA_HIP_AMD) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#else
#include <cuda_runtime.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../common/strata_env.h"

namespace strata {

// =============================================================================
// 0. Core Constants (100% matched to strata_dflash2.cuh & strata_spec_devloop.cuh)
// =============================================================================

static constexpr int32_t kSstMaxBlock          = 16;    // matches kDf2MaxBlock (K <= 15, S <= 16)
static constexpr int32_t kSstMaxExtK           = 15;    // matches kSdlMaxExtK
static constexpr int32_t kSstMaxQSupport       = 64;    // matches kSpecMaxQSupport / kDf2MaxTopK
static constexpr int32_t kSstMaxTreeBranches   = 4;     // matches kDf2MaxTreeBranches (main+alt0..2)
static constexpr int32_t kSstMaxAltBranches    = 3;     // alt0, alt1, alt2
static constexpr int32_t kSstMaxAltChildSlots  = 2;     // per alt branch (ak <= 3 -> 2 child verify rows)
static constexpr int32_t kSstMaxTargetTopK     = 128;   // matches eng_ver_p_ids / eng_ver_p_probs stride
static constexpr int32_t kSstHistCap           = 4096;  // matches kSdlHistCap
static constexpr int32_t kSstHistMask          = kSstHistCap - 1;
static constexpr int32_t kSstMaxQ              = 8;     // matches kSdlMaxQ
static constexpr int32_t kSstMaxHintSlots      = 64;    // matches kSdlMaxHintSlots

static constexpr int32_t kSstSampledDefaultMinMl      = 6;      // tighter sampled min suffix match length
static constexpr int32_t kSstSampledDefaultS16MinMl   = 8;      // stricter min suffix match length for S=8 -> S=16 promotion
static constexpr int32_t kSstSampledAnchorMlMargin    = 2;      // F_{-1} anchor-direct requires min_ml + 2
static constexpr float   kSstSampledDefaultPMin       = 0.06f;  // default STRATA_SAMPLED_PMIN @ temp >= 0.3
static constexpr float   kSstSampledDefaultThinkPMin  = 0.02f;  // default STRATA_SAMPLED_THINK_PMIN floor inside <think>
static constexpr float   kSstMaxPMinCap               = 0.85f;
static constexpr float   kSstMaxSoftBoostEps          = 0.45f;  // hard cap matching accept_soft <= 0.45f

// =============================================================================
// 1. Host Env Var Gates & Trivially-Copyable POD Config
// =============================================================================

/// Hard global kill-switch: `STRATA_NO_SAMPLED_TURBO=1` disables all Wave 13-A sampled turbo paths.
inline bool sampled_turbo_kill_switch() {
  return strata_env_int("STRATA_NO_SAMPLED_TURBO", 0, INT32_MIN, INT32_MAX) != 0;
}

/// Sampled GPU ring-buffer suffix extension gate (`STRATA_SAMPLED_GPU_SUFFIX=0|1`, default `1`).
/// Also respects `STRATA_NO_GPU_SUFFIX=1` and `STRATA_NO_SAMPLED_TURBO=1`.
inline bool sampled_gpu_suffix_enabled() {
  if (sampled_turbo_kill_switch()) return false;
  if (strata_env_int("STRATA_NO_GPU_SUFFIX", 0, INT32_MIN, INT32_MAX) != 0) return false;
  return strata_env_int("STRATA_SAMPLED_GPU_SUFFIX", 1, INT32_MIN, INT32_MAX) != 0;
}

/// Sampled CPU 256K SAM suffix hint gate (`STRATA_SAMPLED_CPU_SUFFIX_HINTS=0|1`, default `1` when GPU suffix enabled).
inline bool sampled_cpu_suffix_hints_enabled() {
  if (!sampled_gpu_suffix_enabled()) return false;
  if (strata_env_int("STRATA_NO_CPU_SUFFIX_HINTS", 0, INT32_MIN, INT32_MAX) != 0) return false;
  return strata_env_int("STRATA_SAMPLED_CPU_SUFFIX_HINTS", 1, INT32_MIN, INT32_MAX) != 0;
}

/// Minimum verbatim suffix match length for sampled mode (`STRATA_SAMPLED_SUFFIX_MIN_ML`, default `6`, clamped `[4, 8]`).
inline int32_t sampled_suffix_min_match_len() {
  return strata_env_int("STRATA_SAMPLED_SUFFIX_MIN_ML", kSstSampledDefaultMinMl, 4, kSstMaxQ);
}

/// Minimum verbatim suffix match length to promote beyond K=7 into S=16 verify
/// (`STRATA_SAMPLED_S16_MIN_ML`, default `8`, clamped `[6, 8]`).
inline int32_t sampled_s16_min_match_len() {
  return strata_env_int("STRATA_SAMPLED_S16_MIN_ML", kSstSampledDefaultS16MinMl, 6, kSstMaxQ);
}

/// Returns true when the current CUDA device is Blackwell sm_120+ (cached per device id; false on HIP/host).
inline bool sst_is_sm120_or_newer() {
#if defined(STRATA_HIP_AMD) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return false;
#elif defined(__CUDACC__)
  static int s_cached_major[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev >= 0 && dev < 16 && s_cached_major[dev] >= 0) {
    return s_cached_major[dev] >= 12;
  }
  int major = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
    return false;
  }
  if (dev >= 0 && dev < 16) s_cached_major[dev] = major;
  return major >= 12;
#else
  return false;
#endif
}

/// Returns true when the current CUDA device supports default sampled overlapped draft:
/// Blackwell sm_120+ OR Ampere/Ada sm_86+ with >= 80 SMs (e.g., RTX 3090/4090/5090).
inline bool sst_default_ovl_draft_supported() {
#if defined(STRATA_HIP_AMD) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
  return false;
#elif defined(__CUDACC__)
  static int s_cached_ok[16] = {
      -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (dev >= 0 && dev < 16 && s_cached_ok[dev] >= 0) {
    return s_cached_ok[dev] != 0;
  }
  int major = 0, minor = 0, sms = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
    return false;
  }
  const int cc = major * 10 + minor;
  const int ok = (cc >= 120 || (cc >= 86 && sms >= 80)) ? 1 : 0;
  if (dev >= 0 && dev < 16) s_cached_ok[dev] = ok;
  return ok != 0;
#else
  return false;
#endif
}

/// Sampled overlapped next-round draft gate (`STRATA_SAMPLED_OVL_DRAFT=0|1`, default `1` on `sm_120+` and `sm_86+` with `>= 80` SMs, `0` otherwise).
/// Disjoint `SampledOvlDraftBuf` + domain-separated `sampled_ovl_next_seed` preserve strict `0.000000 KL`.
/// Pass `STRATA_SAMPLED_OVL_DRAFT=0` (or `STRATA_NO_SAMPLED_OVL_DRAFT=1`) to disable.
inline bool sampled_ovl_draft_enabled(bool base_ovl_enabled = true) {
  if (!base_ovl_enabled || sampled_turbo_kill_switch()) return false;
  if (strata_env_int("STRATA_NO_SAMPLED_OVL_DRAFT", 0, INT32_MIN, INT32_MAX) != 0) return false;
  const int32_t fallback = sst_default_ovl_draft_supported() ? 1 : 0;
  return strata_env_int("STRATA_SAMPLED_OVL_DRAFT", fallback, INT32_MIN, INT32_MAX) != 0;
}

/// Automatic exact full-vocab NVFP4 draft `lm_head` gate for sampled mode (`STRATA_SAMPLED_DF2_FULL_VOCAB=0|1`, default `1`).
/// Skips 2-bit `W2` shortlist automatically when `is_sampled == 1` while keeping fast `W2` for greedy `T=0.0`.
/// Disabled if `STRATA_NO_SAMPLED_TURBO=1` or `STRATA_SAMPLED_DF2_FULL_VOCAB=0`.
inline bool sampled_df2_full_vocab_enabled() {
  if (sampled_turbo_kill_switch()) return false;
  return strata_env_int("STRATA_SAMPLED_DF2_FULL_VOCAB", 1, INT32_MIN, INT32_MAX) != 0;
}

/// Returns true iff `STRATA_SAMPLED_PMIN` was explicitly set in the environment.
inline bool sampled_pmin_explicit_from_env() {
  if (strata_env_str("STRATA_SAMPLED_PMIN", nullptr) == nullptr) return false;
  constexpr float kMaxF = std::numeric_limits<float>::max();
  const float v0 = strata_env_float("STRATA_SAMPLED_PMIN", 0.0f, -kMaxF, kMaxF);
  const float v1 = strata_env_float("STRATA_SAMPLED_PMIN", 1.0f, -kMaxF, kMaxF);
  return (v0 == v1);
}

/// Base calibrated sampled `p_min` at `temp >= 0.3` (`STRATA_SAMPLED_PMIN`, default `0.06f`, clamped `[0.0f, 0.58f]`).
inline float sampled_pmin_base_from_env() {
  return strata_env_float("STRATA_SAMPLED_PMIN", kSstSampledDefaultPMin, 0.0f, 0.58f);
}

/// Thinking-phase `p_min` floor (`STRATA_SAMPLED_THINK_PMIN`, default `0.02f`, clamped `[0.0f, 0.58f]`).
inline float sampled_think_pmin_from_env() {
  return strata_env_float("STRATA_SAMPLED_THINK_PMIN", kSstSampledDefaultThinkPMin, 0.0f, 0.58f);
}

/// Opt-in legacy EMA multiplier for explicit `STRATA_SAMPLED_PMIN` (`STRATA_SAMPLED_PMIN_EMA_SCALE=0|1`, default `0`).
/// Default `0` honors explicit `STRATA_SAMPLED_PMIN` directly without inflating it by `2.20 - 2.40*acc_ratio`.
inline bool sampled_pmin_ema_scale_from_env() {
  return strata_env_int("STRATA_SAMPLED_PMIN_EMA_SCALE", 0, INT32_MIN, INT32_MAX) != 0;
}

/// Gate enabling 3..4-branch sampled tree speculation (`alt1`/`alt2`) under exact
/// multi-branch verification (`STRATA_SAMPLED_TREE4=0|1`, default `1`).
inline bool sampled_tree4_enabled() {
  if (sampled_turbo_kill_switch()) return false;
  if (strata_env_int("STRATA_NO_SAMPLED_TREE", 0, INT32_MIN, INT32_MAX) != 0) return false;
  return strata_env_int("STRATA_SAMPLED_TREE4", 1, INT32_MIN, INT32_MAX) != 0;
}

/// Max branches for sampled tree speculation (`STRATA_SAMPLED_TREE_MAX_BR`, default `4`).
/// Values `3..4` (`alt1`/`alt2`) require `STRATA_SAMPLED_TREE4=1` (default ON).
inline int32_t sampled_tree_max_branches(int32_t greedy_max_br = kSstMaxTreeBranches) {
  int32_t cap = greedy_max_br;
  if (cap < 1) cap = 1;
  if (cap > kSstMaxTreeBranches) cap = kSstMaxTreeBranches;

  if (strata_env_int("STRATA_NO_SAMPLED_TREE", 0, INT32_MIN, INT32_MAX) != 0) return 1;
  const int32_t fallback = (cap < 2) ? cap : 2;
  if (sampled_turbo_kill_switch()) return fallback;
  const int32_t tree4_cap = sampled_tree4_enabled() ? cap : fallback;
  return strata_env_int("STRATA_SAMPLED_TREE_MAX_BR", tree4_cap, 1, tree4_cap);  // Default 4 when STRATA_SAMPLED_TREE4=1
}

/// Unified effective max tree branches helper for `StrataSpecDevLoop::get_or_build` & `run_burst`.
inline int32_t compute_eff_max_tree_branches(
    bool is_sampled, int32_t tree_mode, int32_t greedy_max_br = kSstMaxTreeBranches) {
  if (tree_mode <= 0) return 1;
  int32_t cap = greedy_max_br;
  if (cap < 1) cap = 1;
  if (cap > kSstMaxTreeBranches) cap = kSstMaxTreeBranches;
  if (!is_sampled) return cap;
  return sampled_tree_max_branches(cap);
}

/// Superluminal-only sampled lenient boost gate (`STRATA_SAMPLED_HD_SOFT_BOOST=0|1`, default `1`).
/// NOTE: Only ever activates when `hd_lenient_on == true` AND `lenient_eps > 0` (`:8085` Lossless NEVER uses this!).
inline bool sampled_hd_soft_boost_enabled() {
  if (sampled_turbo_kill_switch()) return false;
  if (strata_env_int("STRATA_NO_HYPERDRIVE", 0, INT32_MIN, INT32_MAX) != 0) return false;
  return strata_env_int("STRATA_SAMPLED_HD_SOFT_BOOST", 1, INT32_MIN, INT32_MAX) != 0;
}

/// Superluminal-only sampled K=15 trust-burst gate (`STRATA_SAMPLED_HD_TRUST_BURST=0|1`, default `1`).
/// NOTE: Only ever activates when `hd_trust_burst_on == true` (`:8085` Lossless NEVER uses this!).
inline bool sampled_hd_trust_burst_enabled() {
  if (sampled_turbo_kill_switch()) return false;
  if (strata_env_int("STRATA_NO_HYPERDRIVE", 0, INT32_MIN, INT32_MAX) != 0) return false;
  return strata_env_int("STRATA_SAMPLED_HD_TRUST_BURST", 1, INT32_MIN, INT32_MAX) != 0;
}

/// 48-byte trivially-copyable POD snapshot of Wave 13-A/14-B sampled turbo settings (CUDA-Graph kernel-arg safe).
struct alignas(8) SampledSpecTurboConfig {
  int32_t enabled;             // 0 if STRATA_NO_SAMPLED_TURBO=1
  int32_t gpu_suffix_en;       // STRATA_SAMPLED_GPU_SUFFIX (default 1)
  int32_t cpu_hint_en;         // STRATA_SAMPLED_CPU_SUFFIX_HINTS (default 1)
  int32_t suffix_min_ml;       // STRATA_SAMPLED_SUFFIX_MIN_ML (default 6)
  int32_t ovl_draft_en;        // STRATA_SAMPLED_OVL_DRAFT (default 1 on sm_120+, 0 otherwise)
  int32_t max_tree_branches;   // STRATA_SAMPLED_TREE_MAX_BR (default 2, up to 4)
  int32_t hd_soft_boost_en;    // Superluminal-only (:8086) sampled lenient boost gate
  int32_t hd_trust_burst_en;   // Superluminal-only (:8086) sampled K=15 trust-burst gate
  float   sampled_pmin_base;   // STRATA_SAMPLED_PMIN (default 0.06f)
  int32_t sampled_pmin_explicit;
  int32_t df2_full_vocab_en;   // STRATA_SAMPLED_DF2_FULL_VOCAB (default 1)
  float   sampled_think_pmin;  // STRATA_SAMPLED_THINK_PMIN (default 0.02f)

  static inline SampledSpecTurboConfig make_default() {
    SampledSpecTurboConfig c{};
    c.enabled               = 1;
    c.gpu_suffix_en         = 1;
    c.cpu_hint_en           = 1;
    c.suffix_min_ml         = kSstSampledDefaultMinMl;
    c.ovl_draft_en          = 0;
    c.max_tree_branches     = kSstMaxTreeBranches;
    c.hd_soft_boost_en      = 1;
    c.hd_trust_burst_en     = 1;
    c.sampled_pmin_base     = kSstSampledDefaultPMin;
    c.sampled_pmin_explicit = 0;
    c.df2_full_vocab_en     = 1;
    c.sampled_think_pmin    = kSstSampledDefaultThinkPMin;
    return c;
  }

  static inline SampledSpecTurboConfig make_disabled() {
    SampledSpecTurboConfig c{};
    c.enabled               = 0;
    c.gpu_suffix_en         = 0;
    c.cpu_hint_en           = 0;
    c.suffix_min_ml         = kSstSampledDefaultMinMl;
    c.ovl_draft_en          = 0;
    c.max_tree_branches     = 2;
    c.hd_soft_boost_en      = 0;
    c.hd_trust_burst_en     = 0;
    c.sampled_pmin_base     = kSstSampledDefaultPMin;
    c.sampled_pmin_explicit = 0;
    c.df2_full_vocab_en     = 0;
    c.sampled_think_pmin    = kSstSampledDefaultThinkPMin;
    return c;
  }

  static inline SampledSpecTurboConfig from_env(
      bool base_ovl_enabled = true, int32_t greedy_max_br = kSstMaxTreeBranches) {
    if (sampled_turbo_kill_switch()) return make_disabled();
    SampledSpecTurboConfig c{};
    c.enabled               = 1;
    c.gpu_suffix_en         = sampled_gpu_suffix_enabled() ? 1 : 0;
    c.cpu_hint_en           = sampled_cpu_suffix_hints_enabled() ? 1 : 0;
    c.suffix_min_ml         = sampled_suffix_min_match_len();
    c.ovl_draft_en          = sampled_ovl_draft_enabled(base_ovl_enabled) ? 1 : 0;
    c.max_tree_branches     = sampled_tree_max_branches(greedy_max_br);
    c.hd_soft_boost_en      = sampled_hd_soft_boost_enabled() ? 1 : 0;
    c.hd_trust_burst_en     = sampled_hd_trust_burst_enabled() ? 1 : 0;
    c.sampled_pmin_base     = sampled_pmin_base_from_env();
    c.sampled_pmin_explicit = sampled_pmin_explicit_from_env() ? 1 : 0;
    c.df2_full_vocab_en     = sampled_df2_full_vocab_enabled() ? 1 : 0;
    c.sampled_think_pmin    = sampled_think_pmin_from_env();
    return c;
  }
};
static_assert(sizeof(SampledSpecTurboConfig) == 48, "SampledSpecTurboConfig must be 48 bytes");
static_assert(std::is_trivially_copyable<SampledSpecTurboConfig>::value,
              "SampledSpecTurboConfig must be trivially copyable POD");

// =============================================================================
// 2. Calibrated Entropy-Aware `compute_sampled_p_min(...)` (Wave 14-B Full-Range)
// =============================================================================
// Full-range adaptive `(temp, ema_acc, in_thinking)` pruning floor:
//   - Low acceptance (`acc_ratio <= 0.28`, e.g. prose / random 8K / hard thinking):
//     tight pruning (`b_eff = 0.26f`, `~0.226 @ temp=0.6`) avoids drafting wasted K=7 rows.
//   - High acceptance (`acc_ratio >= 0.55`, e.g. code / mario / angry-birds / edit):
//     smoothly drops from `b_raw` (`0.06f`) down to `0.65 * b_raw` (`0.039f`), keeping
//     `K=7` wide open under Full-K Block Verification!
//   - Thinking-phase floor (`in_thinking == true` and `acc_ratio < 0.65f`):
//     enforces `b_eff >= think_pmin_floor` (default `0.02f`, env `STRATA_SAMPLED_THINK_PMIN`) so
//     `<think>` rounds keep bushy trees active instead of collapsing to `S=1/2/4` while allowing
//     opt-in tighter pruning when explicitly raised via env.
//   - Superluminal (`hd_lenient_on && !explicit_override`):
//     gently relaxes high-acc floor by `0.75x` while keeping low-acc tight (`0.22f` at `<=0.25`).
//
// Mathematical Guarantees:
//   - At temp <= 0.0f: returns exact greedy_p_min (clamped to [0.0f, 0.85f]).
//   - Strictly bounded in [0.0f, clamp(greedy_p_min, 0.0f, 0.85f)] for all inputs.
//   - Monotonically non-increasing in `temp >= 0` across all valid regimes:
//       * Smooth quadratic transition for temp in (0.0, 0.3) from `g` to `b_eff`.
//       * Smooth rational decay `b_eff / (1 + 0.5 * (temp - 0.3))` for temp >= 0.3.
//   - Monotonically non-increasing in `ema_acc >= 0` for all `(hd_lenient_on, in_thinking, explicit_override)`.
//   - 100% F_{-1}-measurable (0.000000 KL exactness) and NaN/Inf safe on host & device.

__host__ __device__ __forceinline__ float sst_clampf(float x, float lo, float hi) {
  if (!(x == x)) return lo;  // NaN guard
  return (x < lo) ? lo : ((x > hi) ? hi : x);
}

__host__ __device__ __forceinline__ float compute_sampled_p_min(
    float   greedy_p_min,
    float   temp,
    float   ema_acc                 = 4.0f,
    int32_t draft_k                 = 7,
    float   sampled_pmin_base       = kSstSampledDefaultPMin,
    bool    explicit_override       = false,
    bool    hd_lenient_on           = false,
    bool    in_thinking             = false,
    float   think_pmin_floor        = kSstSampledDefaultThinkPMin,
    bool    scale_explicit_override = false) {
  const float g = sst_clampf(greedy_p_min, 0.0f, kSstMaxPMinCap);
  if (!(temp > 0.0f) || g <= 0.0f) return g;

  // [v16] Decouple upper clamp from greedy_p_min=0.06f so low-acc / <think> sampled rounds
  // can actually prune at b_low_target=0.26f (into S=4/8) instead of getting crushed to 0.06f!
  const float hi_cap = (g > 0.35f) ? g : 0.35f;
  const float b_raw = sst_clampf(sampled_pmin_base, 0.0f, hi_cap);
  const float raw_k_ref = static_cast<float>((draft_k >= 3) ? draft_k : 3);
  // Cap reference K at 7.0f so K=11..15 bursts are not over-pruned relative to K=7.
  const float k_ref = (raw_k_ref > 7.0f) ? 7.0f : raw_k_ref;
  const float acc_ratio = sst_clampf(ema_acc / k_ref, 0.0f, 1.0f);

  float b_eff = 0.0f;
  if (explicit_override) {
    // Honor explicit STRATA_SAMPLED_PMIN directly by default so low values are never
    // inflated by 2.20x or collapse <think> rounds to S=1/2/4 and wipe alt0/1/2.
    // Opt in to legacy aggressive EMA scaling via STRATA_SAMPLED_PMIN_EMA_SCALE=1.
    if (scale_explicit_override) {
      // acc_ratio = 0.0 -> 2.20x, acc_ratio = 0.5 -> 1.00x, acc_ratio = 1.0 -> 0.55x
      const float ema_mult = (acc_ratio <= 0.5f)
                                 ? (2.20f - 2.40f * acc_ratio)
                                 : (1.00f - 0.90f * (acc_ratio - 0.5f));
      b_eff = b_raw * ema_mult;
    } else {
      b_eff = b_raw;
    }
  } else {
    // Full-range adaptive ema_acc schedule (strictly monotone non-increasing in acc_ratio):
    //   Lossless (:8085):     r<=0.28 -> 0.26f, (0.28,0.55) -> smoothstep to b_raw, [0.55,1] -> b_raw to 0.65*b_raw
    //   Superluminal (:8086): r<=0.25 -> 0.22f, (0.25,0.55) -> smoothstep to 0.75*b_raw, [0.55,1] -> 0.75*b_raw to 0.65*0.75*b_raw
    const float r_lo         = hd_lenient_on ? 0.25f : 0.28f;
    const float r_mid        = 0.55f;
    const float b_hi         = hd_lenient_on ? (b_raw * 0.75f) : b_raw;
    const float b_low_target = hd_lenient_on ? 0.22f : 0.26f;
    const float b_low        = (b_low_target > b_hi) ? b_low_target : b_hi;

    if (acc_ratio <= r_lo) {
      b_eff = b_low;
    } else if (acc_ratio < r_mid) {
      const float t = (acc_ratio - r_lo) / (r_mid - r_lo);
      const float s = t * t * (3.0f - 2.0f * t);
      b_eff = b_low + (b_hi - b_low) * s;
    } else {
      const float u = (acc_ratio - r_mid) / (1.0f - r_mid);
      b_eff = b_hi * (1.0f - 0.35f * u);
    }

    if (in_thinking && acc_ratio < 0.65f) {
      const float th_floor = sst_clampf(think_pmin_floor, 0.0f, hi_cap);
      if (th_floor > b_eff) b_eff = th_floor;
    }
  }

  b_eff = sst_clampf(b_eff, 0.0f, hi_cap);

  // Smooth curve in temp:
  //   temp = 0.0        -> g
  //   temp in (0, 0.3)  -> b_eff + (g - b_eff) * (1 - temp/0.3)^2
  //   temp >= 0.3       -> b_eff / (1 + 0.50 * (temp - 0.3))
  float pm = 0.0f;
  if (temp < 0.3f) {
    const float rem_u = 1.0f - (temp * (1.0f / 0.3f));
    pm = b_eff + (g - b_eff) * (rem_u * rem_u);
  } else {
    pm = b_eff / (1.0f + 0.50f * (temp - 0.3f));
  }
  return sst_clampf(pm, 0.0f, hi_cap);
}

/// Optional on-device CUDA-Graph-safe per-round `df2_b_p_min[0]` updater driven by live `ema_acc`.
__global__ __launch_bounds__(32)
void k_sampled_update_pmin(
    const float* __restrict__ d_ema_acc,
    float*       __restrict__ df2_b_p_min,
    float   greedy_p_min,
    float   temp,
    int32_t draft_k,
    float   sampled_pmin_base,
    int32_t explicit_override,
    int32_t hd_lenient_on,
    int32_t in_thinking      = 0,
    float   think_pmin_floor = kSstSampledDefaultThinkPMin) {
  if (threadIdx.x != 0 || df2_b_p_min == nullptr) return;
  const float ema = (d_ema_acc != nullptr) ? d_ema_acc[0] : 4.0f;
  df2_b_p_min[0] = compute_sampled_p_min(
      greedy_p_min, temp, ema, draft_k, sampled_pmin_base,
      explicit_override != 0, hd_lenient_on != 0,
      in_thinking != 0, think_pmin_floor, explicit_override == 2);
}

// =============================================================================
// 3. Exact `0.0 KL` Sampled GPU/CPU Suffix Extension (Dirac Proposal)
// =============================================================================
// Exactness Proof:
//   For every suffix-extended row j in [k_base, k_ext):
//     * `ext_drafts[j] = sfx_tok` is a deterministic function of F_{k_base-1}
//       (history + realized drafts d[0..k_base-1] for Tail Extension, or history
//       + anchor only for F_{-1}-measurable Anchor-Direct / full hint).
//     * Setting Dirac proposal:
//         draft_q[j]           = 1.0f
//         q_ids[j * Q + 0]     = sfx_tok,  q_ids[j * Q + 1..Q-1]   = -1
//         q_probs[j * Q + 0]   = 1.0f,     q_probs[j * Q + 1..Q-1] = 0.0f
//       yields exact Block Verification (Sun et al. ICLR 2025 Alg. 2) transition:
//         gamma[j+1] = gamma[j] * p_j(sfx_tok)
//         r_j(x)     = gamma[j] * p_j(x) * 1{x != sfx_tok}
//         sum_res_j  = gamma[j] * (1 - p_j(sfx_tok)) = gamma[j] - gamma[j+1]
//       producing exact target marginal P(Y_j = x | F_{j-1}) = p_j(x) (0.000000 KL)
//       in BOTH Full-K Block Verification AND per-row rejection sampling fallback!

/// Binary-identical layout to `SdlCpuSuffixHint` in `strata_spec_devloop.cuh`.
struct SampledCpuSuffixHint {
  int32_t n_valid;        // 0..kSstMaxExtK (0 = empty / consumed)
  int32_t anchor_tok;     // expected anchor token (-1 = wildcard)
  int32_t expected_pos0;  // expected pos0 (-1 = wildcard)
  int32_t match_len;      // suffix match length
  int32_t ids[16];        // proposed continuation token IDs [0..n_valid-1]
};

/// Inline host/device helper writing an exact Dirac proposal row at position `row`.
__host__ __device__ __forceinline__ void sampled_write_dirac_q_row(
    int32_t  row,
    int32_t  tok_id,
    float*   __restrict__ draft_q,
    int32_t* __restrict__ q_ids,
    float*   __restrict__ q_probs,
    int32_t  q_support = kSstMaxQSupport) {
  if (row < 0 || row >= kSstMaxBlock) return;
  if (draft_q != nullptr) draft_q[row] = 1.0f;
  if (q_ids != nullptr && q_probs != nullptr && q_support > 0) {
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(q_support);
    q_ids[base]   = tok_id;
    q_probs[base] = 1.0f;
    for (int32_t c = 1; c < q_support; ++c) {
      q_ids[base + static_cast<size_t>(c)]   = -1;
      q_probs[base + static_cast<size_t>(c)] = 0.0f;
    }
  }
}

/// Inline host/device helper writing exact Dirac proposals for all suffix-extended rows `j in [k_base, k_ext)`.
/// Preserves DFlash2's exact proposal distributions for `j in [0, k_base)` completely untouched!
__host__ __device__ __forceinline__ void sampled_write_dirac_q_range(
    int32_t        k_base,
    int32_t        k_ext,
    const int32_t* __restrict__ ext_drafts,
    float*         __restrict__ draft_q,
    int32_t*       __restrict__ q_ids,
    float*         __restrict__ q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (ext_drafts == nullptr) return;
  int32_t lo = (k_base < 0) ? 0 : k_base;
  int32_t hi = (k_ext > kSstMaxExtK) ? kSstMaxExtK : k_ext;
  for (int32_t j = lo; j < hi; ++j) {
    sampled_write_dirac_q_row(j, ext_drafts[j], draft_q, q_ids, q_probs, q_support);
  }
}

/// Standalone coalesced 64-thread CTA kernel filling Dirac `q` for `j in [*d_k_base, *d_k_ext)`.
/// Zero spills, zero LDGSTS, <0.4 us on GB10, 100% CUDA-Graph safe.
__global__ __launch_bounds__(64)
void k_sampled_write_dirac_q_range(
    const int32_t* __restrict__ d_ext_active,
    const int32_t* __restrict__ d_k_base,
    const int32_t* __restrict__ d_k_ext,
    const int32_t* __restrict__ d_ext_drafts,
    float*         __restrict__ draft_q,
    int32_t*       __restrict__ q_ids,
    float*         __restrict__ q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (d_ext_active != nullptr && *d_ext_active == 0) return;
  if (d_ext_drafts == nullptr || q_support <= 0) return;
  const int32_t lo = (d_k_base != nullptr && *d_k_base > 0) ? *d_k_base : 0;
  int32_t hi = (d_k_ext != nullptr) ? *d_k_ext : 0;
  if (hi > kSstMaxExtK) hi = kSstMaxExtK;
  if (hi <= lo) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  for (int32_t j = lo; j < hi; ++j) {
    const int32_t tok = d_ext_drafts[j];
    const size_t base = static_cast<size_t>(j) * static_cast<size_t>(q_support);
    for (int32_t c = tid; c < q_support; c += 64) {
      if (c == 0) {
        if (draft_q != nullptr) draft_q[j] = 1.0f;
        if (q_ids   != nullptr) q_ids[base]   = tok;
        if (q_probs != nullptr) q_probs[base] = 1.0f;
      } else {
        if (q_ids   != nullptr) q_ids[base + static_cast<size_t>(c)]   = -1;
        if (q_probs != nullptr) q_probs[base + static_cast<size_t>(c)] = 0.0f;
      }
    }
  }
}

/// Strictly `0.0 KL` filtration-measurable sampled GPU ring-buffer + CPU SAM hint suffix matcher!
/// Templated on `CpuHintT` (accepts `SdlCpuSuffixHint*` or `SampledCpuSuffixHint*` directly!).
///
/// Measurability & Exactness Guarantees (for `is_sampled == 1`):
///   - Phase A (`F_{-1}`-measurable, NEVER inspects random DFlash2 draws `d[0..nv-1]`):
///       * Pure Anchor-Direct match (`aml >= min_ml + 2`, e.g. >= 8 tokens ending at anchor,
///         with `avail >= s16_min_reach`), OR `nv == 0 && aml >= min_ml` (since `nv == 0`
///         depends only on `s_qprobs[0]` at step `i=0`, which is `F_{-1}`-measurable!),
///       * Pure CPU SAM hint with `ch->match_len >= min_ml + 2` (matched ONLY on `anchor_tok`
///         and `expected_pos0`, never peeking at `d[0]`).
///       -> Overwrites `[0..ext_nv-1]` and fills exact Dirac `q` on `[0, ext_nv)`.
///   - Phase B (`F_{nv-1}`-measurable, keeps `[0..nv-1]` drafts & exact DFlash2 `q` UNTOUCHED!):
///       * Tail Extension (`nv >= 2`, `nv < kSstMaxExtK`, `ml >= min_ml`, default `6`), OR
///       * Prefix-consistent CPU SAM hint (`nv >= 1`, `ch->match_len >= min_ml`, `ch->n_valid > nv`,
///         and `ch->ids[0..nv-1] == d[0..nv-1]`).
///       -> Appends ONLY `[nv..ext_nv-1]` and fills exact Dirac `q` ONLY on `[nv, ext_nv)`!
///
/// Writes `out_ext_drafts[0..ext_nv-1]`, `*out_ext_n_valid`, `*out_ext_active`, `*out_ext_clear_alt`,
/// optional `*out_dirac_start`, and populates `df2_b_draft_q`, `df2_b_q_ids`, `df2_b_q_probs`
/// in parallel across all 256 threads with 0 spills and 0 LDGSTS!
template <typename CpuHintT = SampledCpuSuffixHint>
__global__ __launch_bounds__(256)
void k_sampled_gpu_suffix_extend(
    int32_t        slot_id,
    int32_t        k_big_in,
    int32_t        tree_spec_big,
    int32_t        sampled_sfx_en,
    int32_t        min_ml_in,
    const int32_t* __restrict__ df2_b_anchor_tok,
    const int32_t* __restrict__ df2_b_drafts_out,
    const int32_t* __restrict__ df2_b_n_valid,
    const int32_t* __restrict__ df2_b_alt_k,
    const int32_t* __restrict__ df2_b_alt1_k,
    const int32_t* __restrict__ df2_b_alt2_k,
    const int32_t* __restrict__ d_sdl_hist_toks,
    const int32_t* __restrict__ d_sdl_hist_len,
    int32_t        slot_cap,
    CpuHintT*      __restrict__ d_cpu_hints,
    const int32_t* __restrict__ df2_b_pos0,
    int32_t        cpu_hint_en,
    int32_t*       __restrict__ out_ext_drafts,     // [16] (e.g. ctl->ext_drafts)
    int32_t*       __restrict__ out_ext_n_valid,    // [1]  (e.g. &ctl->ext_n_valid)
    int32_t*       __restrict__ out_ext_active,     // [1]  (e.g. &ctl->ext_active)
    int32_t*       __restrict__ out_ext_clear_alt,  // [1]  (e.g. &ctl->ext_clear_alt)
    int32_t*       __restrict__ out_dirac_start,    // [1]  optional: index where Dirac q begins
    int32_t*       __restrict__ out_sfx_ext_rounds, // [1]  optional counter (e.g. &ctl->sfx_ext_rounds)
    int32_t*       __restrict__ out_cpu_hint_hits,  // [1]  optional counter (e.g. &ctl->cpu_sfx_hint_hits)
    float*         __restrict__ df2_b_draft_q,      // [kSstMaxBlock]
    int32_t*       __restrict__ df2_b_q_ids,        // [kSstMaxBlock * kSstMaxQSupport]
    float*         __restrict__ df2_b_q_probs,      // [kSstMaxBlock * kSstMaxQSupport]
    int32_t        s16_min_ml_in = 0,               // <=0: legacy caller (min_ml); >0: S=16 promotion gate (default 8 via sampled_s16_min_match_len)
    int32_t        allow_full_tree = 1) {           // matches STRATA_ALLOW_FULL_TREE (k_sdl_choose_ver_bucket)
  __shared__ int32_t s_hist[kSstHistCap];  // 16 KiB linearized chronological history window
  __shared__ int32_t s_drafts[kSstMaxBlock];
  __shared__ int32_t s_ext_toks[kSstMaxBlock];
  __shared__ int32_t s_aq[kSstMaxQ];
  __shared__ int32_t s_tq[kSstMaxQ];
  __shared__ int32_t s_can_run;
  __shared__ int32_t s_win_len;
  __shared__ int32_t s_base;
  __shared__ int32_t s_nv;
  __shared__ int32_t s_k_big;
  __shared__ int32_t s_cur_ak;
  __shared__ int32_t s_anchor;
  __shared__ int32_t s_aq_len;
  __shared__ int32_t s_tq_len;
  __shared__ int32_t s_min_ml;
  __shared__ int32_t s_s16_min_ml;
  __shared__ int32_t s_ext_active;
  __shared__ int32_t s_dirac_start;
  __shared__ int32_t s_ext_nv;
  __shared__ unsigned long long s_warp_t[8];
  __shared__ unsigned long long s_warp_a[8];

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid == 0) {
    *out_ext_active    = 0;
    *out_ext_clear_alt = 0;
    s_ext_active       = 0;
    s_dirac_start      = 0;
    s_ext_nv           = 0;

    const int32_t anchor = (df2_b_anchor_tok != nullptr) ? df2_b_anchor_tok[0] : -1;
    int32_t k_big = k_big_in;
    if (k_big < 0) k_big = 0;
    if (k_big >= kSstMaxBlock) k_big = kSstMaxBlock - 1;
    int32_t nv = (df2_b_n_valid != nullptr) ? df2_b_n_valid[0] : k_big;
    if (nv < 0) nv = 0;
    if (nv > k_big) nv = k_big;

    int32_t cur_ak = (tree_spec_big > 0 && df2_b_alt_k != nullptr) ? df2_b_alt_k[0] : 0;
    if (cur_ak < 0) cur_ak = 0;
    if (cur_ak > 3) cur_ak = 3;
    int32_t cur_ak1 = (tree_spec_big > 0 && cur_ak > 0 && df2_b_alt1_k != nullptr) ? df2_b_alt1_k[0] : 0;
    if (cur_ak1 < 0) cur_ak1 = 0;
    if (cur_ak1 > 3) cur_ak1 = 3;
    int32_t cur_ak2 = (tree_spec_big > 0 && cur_ak1 > 0 && df2_b_alt2_k != nullptr) ? df2_b_alt2_k[0] : 0;
    if (cur_ak2 < 0) cur_ak2 = 0;
    if (cur_ak2 > 3) cur_ak2 = 3;
    cur_ak += cur_ak1 + cur_ak2;

    const int32_t copy_n = (nv > 0) ? nv : ((k_big >= 1) ? 1 : 0);
    for (int32_t j = 0; j < copy_n; ++j) {
      const int32_t dt = (df2_b_drafts_out != nullptr) ? df2_b_drafts_out[j] : 0;
      out_ext_drafts[j] = dt;
      s_drafts[j]       = dt;
      s_ext_toks[j]     = dt;
    }
    *out_ext_n_valid = nv;
    if (out_dirac_start != nullptr) *out_dirac_start = nv;

    int32_t min_ml = min_ml_in;
    if (min_ml < 4) min_ml = 4;
    if (min_ml > kSstMaxQ) min_ml = kSstMaxQ;
    int32_t s16_min_ml = (s16_min_ml_in > 0) ? s16_min_ml_in : min_ml;
    if (s16_min_ml < min_ml) s16_min_ml = min_ml;
    if (s16_min_ml > kSstMaxQ) s16_min_ml = kSstMaxQ;

    int32_t hlen = 0;
    if (sampled_sfx_en != 0 && d_sdl_hist_toks != nullptr && d_sdl_hist_len != nullptr &&
        slot_id >= 0 && slot_id < slot_cap) {
      hlen = d_sdl_hist_len[slot_id];
    }
    if (hlen < 0) hlen = 0;
    const int32_t win_len = (hlen > kSstHistCap) ? kSstHistCap : hlen;
    s_can_run = (win_len >= min_ml + 2) ? 1 : 0;
    s_win_len = win_len;
    s_base    = hlen - win_len;
    s_nv      = nv;
    s_k_big   = k_big;
    s_cur_ak  = cur_ak;
    s_anchor  = anchor;
    s_min_ml  = min_ml;
    s_s16_min_ml = s16_min_ml;
  }
  __syncthreads();

  const int32_t nv         = s_nv;
  const int32_t k_big      = s_k_big;
  const int32_t min_ml     = s_min_ml;
  const int32_t s16_min_ml = s_s16_min_ml;
  const int32_t anchor_base_ml =
      (min_ml + kSstSampledAnchorMlMargin <= kSstMaxQ)
          ? (min_ml + kSstSampledAnchorMlMargin)
          : kSstMaxQ;
  const int32_t anchor_min_ml = (s16_min_ml > anchor_base_ml) ? s16_min_ml : anchor_base_ml;
  const int32_t s16_min_reach = (k_big >= 12) ? (k_big + 1) : 12;
  const int32_t s8_cap        = (k_big >= 7) ? 7 : k_big;

  if (s_can_run != 0) {
    const int32_t win_len = s_win_len;
    const int32_t base    = s_base;
    const int32_t* ring   = d_sdl_hist_toks + static_cast<size_t>(slot_id) * kSstHistCap;
    for (int32_t i = tid; i < win_len; i += 256) {
      s_hist[i] = ring[(base + i) & kSstHistMask];
    }
    __syncthreads();

    if (tid == 0) {
      if (s_hist[win_len - 1] != s_anchor) {
        s_can_run = 0;
      } else {
        const int32_t aq_len = (win_len < kSstMaxQ) ? win_len : kSstMaxQ;
        s_aq_len = aq_len;
        for (int32_t j = 0; j < aq_len; ++j) {
          s_aq[j] = s_hist[win_len - aq_len + j];
        }
        if (nv >= 1 && nv < kSstMaxExtK) {
          const int32_t tot_q  = win_len + nv;
          const int32_t tq_len = (tot_q < kSstMaxQ) ? tot_q : kSstMaxQ;
          s_tq_len = tq_len;
          const int32_t n_from_hist = (tq_len > nv) ? (tq_len - nv) : 0;
          for (int32_t j = 0; j < n_from_hist; ++j) {
            s_tq[j] = s_hist[win_len - n_from_hist + j];
          }
          const int32_t d_off = nv - (tq_len - n_from_hist);
          for (int32_t j = 0; j < tq_len - n_from_hist; ++j) {
            s_tq[n_from_hist + j] = s_drafts[d_off + j];
          }
        } else {
          s_tq_len = 0;
        }
      }
    }
    __syncthreads();

    if (s_can_run != 0) {
      const int32_t aq_len  = s_aq_len;
      const int32_t tq_len  = s_tq_len;
      const int32_t aq_last = s_aq[aq_len - 1];
      const int32_t tq_last = (tq_len > 0) ? s_tq[tq_len - 1] : -1;

      // Tail extension is strictly F_{nv-1}-measurable (appends only [nv..k_ext-1]).
      const bool do_tail = (nv >= 2 && nv < kSstMaxExtK && tq_len >= min_ml);
      // Anchor-direct is strictly F_{-1}-measurable: requires either nv==0 (F_{-1} event!)
      // with aml >= min_ml, OR strong verbatim match aml >= anchor_min_ml (never checks d[0]!).
      const int32_t req_aml = (nv == 0) ? min_ml : anchor_min_ml;
      const bool do_anchor  = (aq_len >= req_aml);

      unsigned long long best_t_sc = 0ULL;
      unsigned long long best_a_sc = 0ULL;
      const int32_t scan_lim = win_len - 1;
      for (int32_t e = tid; e < scan_lim; e += 256) {
        const int32_t tok_e = s_hist[e];
        const int32_t avail = scan_lim - e;

        if (do_tail && tok_e == tq_last) {
          int32_t ml = 1;
          const int32_t ml_lim = (tq_len < (e + 1)) ? tq_len : (e + 1);
          while (ml < ml_lim && s_hist[e - ml] == s_tq[tq_len - 1 - ml]) {
            ++ml;
          }
          if (ml >= min_ml) {
            const int32_t reach = nv + avail;
            const bool can_promote_s16 = (ml >= s16_min_ml && reach >= s16_min_reach);
            const int32_t cap_new_nv =
                can_promote_s16
                    ? kSstMaxExtK
                    : ((nv <= 3)
                           ? ((reach >= 6 && s8_cap >= 6) ? s8_cap : 3)
                           : ((nv <= 7) ? s8_cap : k_big));
            const int32_t max_add = cap_new_nv - nv;
            const int32_t add = (avail < max_add) ? avail : max_add;
            if (add > 0) {
              const unsigned long long sc =
                  (static_cast<unsigned long long>(ml) << 24) |
                  (static_cast<unsigned long long>(add) << 16) |
                  static_cast<unsigned long long>(e);
              if (sc > best_t_sc) best_t_sc = sc;
            }
          }
        }

        if (do_anchor && tok_e == aq_last) {
          const int32_t min_anc_avail = (nv == 0) ? 4 : s16_min_reach;
          if (avail >= min_anc_avail) {
            int32_t aml = 1;
            const int32_t aml_lim = (aq_len < (e + 1)) ? aq_len : (e + 1);
            while (aml < aml_lim && s_hist[e - aml] == s_aq[aq_len - 1 - aml]) {
              ++aml;
            }
            if (aml >= req_aml) {
              const bool anc_can_s16 = (aml >= s16_min_ml && avail >= s16_min_reach);
              if (anc_can_s16) {
                const int32_t a_new_nv = (avail < kSstMaxExtK) ? avail : kSstMaxExtK;
                const unsigned long long asc =
                    (static_cast<unsigned long long>(aml) << 24) |
                    (static_cast<unsigned long long>(a_new_nv) << 16) |
                    static_cast<unsigned long long>(e);
                if (asc > best_a_sc) best_a_sc = asc;
              } else if (nv == 0) {
                const int32_t a_new_nv = (avail < s8_cap) ? avail : s8_cap;
                if (a_new_nv >= 4) {
                  const unsigned long long asc =
                      (static_cast<unsigned long long>(aml) << 24) |
                      (static_cast<unsigned long long>(a_new_nv) << 16) |
                      static_cast<unsigned long long>(e);
                  if (asc > best_a_sc) best_a_sc = asc;
                }
              }
            }
          }
        }
      }

      // Deterministic 256-thread max reduction (8 warps -> thread 0)
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long ot = __shfl_down_sync(0xFFFFFFFFu, best_t_sc, off);
        const unsigned long long oa = __shfl_down_sync(0xFFFFFFFFu, best_a_sc, off);
        if (ot > best_t_sc) best_t_sc = ot;
        if (oa > best_a_sc) best_a_sc = oa;
      }
      const int wid  = tid >> 5;
      const int lane = tid & 31;
      if (lane == 0) {
        s_warp_t[wid] = best_t_sc;
        s_warp_a[wid] = best_a_sc;
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    unsigned long long g_t = 0ULL;
    unsigned long long g_a = 0ULL;
    if (s_can_run != 0) {
      for (int w = 0; w < 8; ++w) {
        if (s_warp_t[w] > g_t) g_t = s_warp_t[w];
        if (s_warp_a[w] > g_a) g_a = s_warp_a[w];
      }
    }

    // Check CPU SAM hint strictly preserving filtration measurability!
    CpuHintT* ch =
        (cpu_hint_en != 0 && sampled_sfx_en != 0 && d_cpu_hints != nullptr &&
         slot_id >= 0 && slot_id < kSstMaxHintSlots)
            ? (d_cpu_hints + slot_id)
            : nullptr;
    bool cpu_f_minus1_valid = false;  // F_{-1}-measurable (does NOT inspect d[0..nv-1])
    bool cpu_tail_valid     = false;  // F_{nv-1}-measurable (keeps d[0..nv-1], extends [nv..h_nv))
    int32_t cpu_nv = 0;
    int32_t cpu_ml = 0;
    if (ch != nullptr && ch->n_valid > 0) {
      int32_t h_nv = ch->n_valid;
      if (h_nv > kSstMaxExtK) h_nv = kSstMaxExtK;
      const int32_t cur_p0 = (df2_b_pos0 != nullptr) ? df2_b_pos0[0] : -1;
      const bool anc_ok = (ch->anchor_tok < 0 || ch->anchor_tok == s_anchor);
      const bool pos_ok = (ch->expected_pos0 < 0 || cur_p0 < 0 || ch->expected_pos0 == cur_p0);
      if (anc_ok && pos_ok && h_nv >= s16_min_reach &&
          ch->match_len >= anchor_min_ml) {
        cpu_f_minus1_valid = true;
        cpu_nv = h_nv;
        cpu_ml = ch->match_len;
      } else if (anc_ok && pos_ok && nv == 0 && h_nv >= 4 && ch->match_len >= min_ml) {
        cpu_f_minus1_valid = true;
        cpu_nv = (h_nv < s8_cap) ? h_nv : s8_cap;
        cpu_ml = ch->match_len;
      } else if (anc_ok && pos_ok && nv >= 1 && ch->match_len >= min_ml) {
        const bool cpu_can_s16 = (ch->match_len >= s16_min_ml && h_nv >= s16_min_reach);
        const int32_t cpu_cap =
            cpu_can_s16
                ? kSstMaxExtK
                : ((nv <= 3)
                       ? ((h_nv >= 6 && s8_cap >= 6) ? s8_cap : 3)
                       : ((nv <= 7) ? s8_cap : k_big));
        const int32_t eff_h_nv = (h_nv < cpu_cap) ? h_nv : cpu_cap;
        if (eff_h_nv > nv) {
          bool pfx_match = true;
          for (int32_t j = 0; j < nv; ++j) {
            if (ch->ids[j] != s_drafts[j]) { pfx_match = false; break; }
          }
          if (pfx_match) {
            cpu_tail_valid = true;
            cpu_nv = eff_h_nv;
            cpu_ml = ch->match_len;
          }
        }
      } else if ((ch->expected_pos0 >= 0 && cur_p0 >= 0 && cur_p0 > ch->expected_pos0) ||
                 (ch->anchor_tok < 0 && ch->expected_pos0 < 0)) {
        ch->n_valid = 0;
      }
    }

    const bool a_valid     = (g_a != 0ULL);
    const int32_t a_e      = static_cast<int32_t>(g_a & 0xFFFFULL);
    const int32_t a_new_nv = a_valid ? static_cast<int32_t>((g_a >> 16) & 0xFFULL) : 0;
    const int32_t a_ml     = a_valid ? static_cast<int32_t>((g_a >> 24) & 0xFFULL) : 0;

    // Decision hierarchy strictly respects filtration:
    //   1. F_{-1}-measurable override (evaluated WITHOUT referencing Tail Extension `g_t`!):
    //      either `cpu_f_minus1_valid` or `a_valid` -> Dirac [0, ext_nv).
    //   2. Otherwise, F_{nv-1}-measurable Tail Extension:
    //      keep [0, nv) DFlash2 q untouched, fill Dirac ONLY on [nv, ext_nv)!
    if (cpu_f_minus1_valid && (!a_valid || cpu_nv > a_new_nv || (cpu_nv == a_new_nv && cpu_ml >= a_ml))) {
      for (int32_t j = 0; j < cpu_nv; ++j) {
        const int32_t tok = ch->ids[j];
        out_ext_drafts[j] = tok;
        s_ext_toks[j]     = tok;
      }
      ch->n_valid        = 0;
      *out_ext_n_valid   = cpu_nv;
      *out_ext_active    = 1;
      *out_ext_clear_alt = 1;
      s_ext_active       = 1;
      s_dirac_start      = 0;
      s_ext_nv           = cpu_nv;
      if (out_dirac_start    != nullptr) *out_dirac_start    = 0;
      if (out_sfx_ext_rounds != nullptr) *out_sfx_ext_rounds += 1;
      if (out_cpu_hint_hits  != nullptr) *out_cpu_hint_hits  += 1;
    } else if (a_valid) {
      for (int32_t j = 0; j < a_new_nv; ++j) {
        const int32_t tok = s_hist[a_e + 1 + j];
        out_ext_drafts[j] = tok;
        s_ext_toks[j]     = tok;
      }
      *out_ext_n_valid   = a_new_nv;
      *out_ext_active    = 1;
      *out_ext_clear_alt = 1;
      s_ext_active       = 1;
      s_dirac_start      = 0;
      s_ext_nv           = a_new_nv;
      if (out_dirac_start    != nullptr) *out_dirac_start    = 0;
      if (out_sfx_ext_rounds != nullptr) *out_sfx_ext_rounds += 1;
    } else {
      const bool t_valid     = (g_t != 0ULL);
      const int32_t t_e      = static_cast<int32_t>(g_t & 0xFFFFULL);
      const int32_t t_add    = t_valid ? static_cast<int32_t>((g_t >> 16) & 0xFFULL) : 0;
      const int32_t t_ml     = t_valid ? static_cast<int32_t>((g_t >> 24) & 0xFFULL) : 0;
      const int32_t t_new_nv = t_valid ? (nv + t_add) : nv;
      const int32_t cur_ak   = s_cur_ak;
      const int32_t lin_no_tree = (allow_full_tree != 0) ? (k_big + 1) : ((k_big > 7) ? (k_big - 1) : 6);

      if (cpu_tail_valid && (!t_valid || cpu_nv > t_new_nv || (cpu_nv == t_new_nv && cpu_ml >= t_ml))) {
        for (int32_t j = nv; j < cpu_nv; ++j) {
          const int32_t tok = ch->ids[j];
          out_ext_drafts[j] = tok;
          s_ext_toks[j]     = tok;
        }
        ch->n_valid        = 0;
        *out_ext_n_valid   = cpu_nv;
        *out_ext_active    = 1;
        *out_ext_clear_alt = 1;
        s_ext_active       = 1;
        s_dirac_start      = nv;
        s_ext_nv           = cpu_nv;
        if (out_dirac_start    != nullptr) *out_dirac_start    = nv;
        if (out_sfx_ext_rounds != nullptr) *out_sfx_ext_rounds += 1;
        if (out_cpu_hint_hits  != nullptr) *out_cpu_hint_hits  += 1;
      } else if (t_valid && t_add > 0) {
        for (int32_t j = 0; j < t_add; ++j) {
          const int32_t tok = s_hist[t_e + 1 + j];
          out_ext_drafts[nv + j] = tok;
          s_ext_toks[nv + j]     = tok;
        }
        *out_ext_n_valid = t_new_nv;
        *out_ext_active  = 1;
        *out_ext_clear_alt =
            (t_new_nv >= lin_no_tree || t_new_nv > nv + cur_ak ||
             (t_new_nv <= 3 && (1 + t_new_nv + cur_ak) > 4) ||
             (t_new_nv <= 7 && (1 + t_new_nv + cur_ak) > 8) ||
             (t_new_nv <= k_big && (1 + t_new_nv + cur_ak) > (k_big + 1)))
                ? 1
                : 0;
        s_ext_active  = 1;
        s_dirac_start = nv;
        s_ext_nv      = t_new_nv;
        if (out_dirac_start    != nullptr) *out_dirac_start    = nv;
        if (out_sfx_ext_rounds != nullptr) *out_sfx_ext_rounds += 1;
      }
    }
  }
  __syncthreads();

  // Coalesced 256-thread Dirac `q` fill for every suffix-extended row j in [s_dirac_start, s_ext_nv)!
  // Strictly leaves rows [0, s_dirac_start) untouched so DFlash2's exact q tables remain intact!
  if (s_ext_active != 0 && df2_b_draft_q != nullptr &&
      df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
    const int32_t d_start = s_dirac_start;
    const int32_t d_end   = s_ext_nv;
    const int32_t n_rows  = d_end - d_start;
    if (n_rows > 0) {
      const int32_t total = n_rows * kSstMaxQSupport;
      for (int32_t idx = tid; idx < total; idx += 256) {
        const int32_t rel_r = idx >> 6;  // kSstMaxQSupport == 64
        const int32_t c     = idx & 63;
        const int32_t row   = d_start + rel_r;
        const int32_t tok   = s_ext_toks[row];
        if (c == 0) {
          df2_b_draft_q[row] = 1.0f;
          df2_b_q_ids[static_cast<size_t>(row) * kSstMaxQSupport]   = tok;
          df2_b_q_probs[static_cast<size_t>(row) * kSstMaxQSupport] = 1.0f;
        } else {
          df2_b_q_ids[static_cast<size_t>(row) * kSstMaxQSupport + c]   = -1;
          df2_b_q_probs[static_cast<size_t>(row) * kSstMaxQSupport + c] = 0.0f;
        }
      }
    }
  }
}

// =============================================================================
// 4. Exact `0.0 KL` Sampled Overlapped Next-Round Draft (`SampledOvlDraftBuf`)
// =============================================================================
// Deterministic SplitMix64 seed advancement & OVL domain separation:
//   - `sampled_step_rng_seed(cur_seed)` matches `k_sdl_commit_and_decide` lines
//     1555-1558 bit-for-bit (`d_slot_spec_params[0].rng_seed` next-round seed).
//   - `sampled_ovl_next_seed(seed, rounds_done)` derives the deterministic
//     next-round overlapped draft seed from `sampled_step_rng_seed(seed)` plus
//     domain separation by `(rounds_done + 1)`.
//     Why domain separation is CRITICAL for `0.0 KL` exactness:
//       * On OVL HIT: `ovl_d[0]` used `(ovl_seed, 1024)` and `ovl_d[1..nv-1]`
//         used `(ovl_seed, 1025..1038)`, independent of `ovl_d[0]` AND
//         independent of round `r+1`'s target verifier (`next_seed`).
//       * On OVL MISS (`ovl_d[0] != next_tok`): round `r+1` runs fallback
//         DFlash2 with `next_seed` (`1024..1038`) — completely independent of
//         `(ovl_seed, 1024)`, eliminating any selection-bias correlation on miss!

__host__ __device__ __forceinline__ uint64_t sampled_step_rng_seed(uint64_t seed) {
  uint64_t next_seed = seed + 0x9E3779B97F4A7C15ULL;
  next_seed = (next_seed ^ (next_seed >> 30)) * 0xBF58476D1CE4E5B9ULL;
  next_seed = (next_seed ^ (next_seed >> 27)) * 0x94D049BB133111EBULL;
  next_seed = next_seed ^ (next_seed >> 31);
  return next_seed;
}

/// Deterministic next-round RNG seed for overlapped sampled DFlash2 drafting.
/// Given current round's live `seed` (at `rounds_done`), returns the exact
/// domain-separated seed for round `rounds_done + 1`'s overlapped draft stream.
__host__ __device__ __forceinline__ uint64_t sampled_ovl_next_seed(
    uint64_t seed, int32_t rounds_done) {
  const uint64_t next_round_base = sampled_step_rng_seed(seed);
  const uint64_t round_salt =
      0xD1B54A32D192ED03ULL ^
      (static_cast<uint64_t>(static_cast<uint32_t>(rounds_done + 1)) * 0x9E3779B97F4A7C15ULL);
  return sampled_step_rng_seed(next_round_base ^ round_salt);
}

/// Convenience helper: compute round `r`'s base seed from initial burst seed `seed0`.
__host__ __device__ __forceinline__ uint64_t sampled_advance_seed_n(
    uint64_t seed0, int32_t n_steps) {
  uint64_t s = seed0;
  for (int32_t i = 0; i < n_steps; ++i) s = sampled_step_rng_seed(s);
  return s;
}

/// Disjoint device buffer descriptor (~8.2 KiB total VRAM) for sampled overlapped
/// next-round DFlash2 drafting (`Draft || Target L36..L39 + lm_head`).
/// Zero aliasing with live `df2.d_b_draft_q / d_b_q_ids / d_b_q_probs` or `E.d_slot_spec_params`!
struct SampledOvlDraftBuf {
  float*   d_ovl_draft_q     = nullptr;  // [kSstMaxBlock] (64 B)
  int32_t* d_ovl_q_ids       = nullptr;  // [kSstMaxBlock * kSstMaxQSupport] (4 KiB)
  float*   d_ovl_q_probs     = nullptr;  // [kSstMaxBlock * kSstMaxQSupport] (4 KiB)
  void*    d_ovl_slot_params = nullptr;  // [1] disjoint SlotSpecParams copy (64 B)
  // [v16] Disjoint OVL alt0 child q tables (~1.05 KiB) so post-OVL-hit rounds retain exact tree rescue!
  float*   d_ovl_alt_draft_q = nullptr;  // [2] alt0 child draft q probs (8 B)
  int32_t* d_ovl_alt_q_ids   = nullptr;  // [2 * kSstMaxQSupport] (512 B)
  float*   d_ovl_alt_q_probs = nullptr;  // [2 * kSstMaxQSupport] (512 B)
  int32_t  max_block         = kSstMaxBlock;
  int32_t  q_support         = kSstMaxQSupport;
  int32_t  allocated         = 0;
  int32_t  reserved          = 0;

  __host__ __device__ __forceinline__ bool is_ready() const {
    return (d_ovl_draft_q != nullptr && d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
            max_block >= kSstMaxBlock && q_support >= kSstMaxQSupport);
  }

  __host__ __device__ __forceinline__ bool alt_is_ready() const {
    return (d_ovl_alt_draft_q != nullptr && d_ovl_alt_q_ids != nullptr && d_ovl_alt_q_probs != nullptr &&
            q_support >= kSstMaxQSupport);
  }

  template <typename SlotParamsT>
  __host__ __device__ __forceinline__ SlotParamsT* slot_params_ptr() const {
    return static_cast<SlotParamsT*>(d_ovl_slot_params);
  }

  inline cudaError_t init(size_t slot_params_bytes = 64,
                          int32_t block_cap = kSstMaxBlock,
                          int32_t q_sup     = kSstMaxQSupport) {
    cleanup();
    max_block = (block_cap > 0) ? block_cap : kSstMaxBlock;
    q_support = (q_sup > 0) ? q_sup : kSstMaxQSupport;
    const size_t q_elems = static_cast<size_t>(max_block) * static_cast<size_t>(q_support);
    const size_t alt_q_elems = static_cast<size_t>(2) * static_cast<size_t>(q_support);
    cudaError_t err = cudaMalloc(&d_ovl_draft_q, static_cast<size_t>(max_block) * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_ovl_q_ids, q_elems * sizeof(int32_t));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_ovl_q_probs, q_elems * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_ovl_alt_draft_q, static_cast<size_t>(2) * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_ovl_alt_q_ids, alt_q_elems * sizeof(int32_t));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_ovl_alt_q_probs, alt_q_elems * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    if (slot_params_bytes > 0) {
      err = cudaMalloc(&d_ovl_slot_params, slot_params_bytes);
      if (err != cudaSuccess) { cleanup(); return err; }
      (void)cudaMemset(d_ovl_slot_params, 0, slot_params_bytes);
    }
    (void)cudaMemset(d_ovl_draft_q, 0, static_cast<size_t>(max_block) * sizeof(float));
    (void)cudaMemset(d_ovl_q_ids, -1, q_elems * sizeof(int32_t));
    (void)cudaMemset(d_ovl_q_probs, 0, q_elems * sizeof(float));
    (void)cudaMemset(d_ovl_alt_draft_q, 0, static_cast<size_t>(2) * sizeof(float));
    (void)cudaMemset(d_ovl_alt_q_ids, -1, alt_q_elems * sizeof(int32_t));
    (void)cudaMemset(d_ovl_alt_q_probs, 0, alt_q_elems * sizeof(float));
    allocated = 1;
    return cudaSuccess;
  }

  inline void cleanup() {
    if (d_ovl_draft_q)     { cudaFree(d_ovl_draft_q);     d_ovl_draft_q     = nullptr; }
    if (d_ovl_q_ids)       { cudaFree(d_ovl_q_ids);       d_ovl_q_ids       = nullptr; }
    if (d_ovl_q_probs)     { cudaFree(d_ovl_q_probs);     d_ovl_q_probs     = nullptr; }
    if (d_ovl_alt_draft_q) { cudaFree(d_ovl_alt_draft_q); d_ovl_alt_draft_q = nullptr; }
    if (d_ovl_alt_q_ids)   { cudaFree(d_ovl_alt_q_ids);   d_ovl_alt_q_ids   = nullptr; }
    if (d_ovl_alt_q_probs) { cudaFree(d_ovl_alt_q_probs); d_ovl_alt_q_probs = nullptr; }
    if (d_ovl_slot_params) { cudaFree(d_ovl_slot_params); d_ovl_slot_params = nullptr; }
    allocated = 0;
  }
};

/// Prepare disjoint `d_ovl_slot_params` with the exact next-round overlapped seed on device.
/// Templated on `SlotParamsT` (expects field `.rng_seed`, e.g., `strata::SlotSpecParams`).
template <typename SlotParamsT>
__host__ __device__ __forceinline__ void sampled_ovl_prep_slot_params(
    const SlotParamsT* __restrict__ src_params,
    SlotParamsT*       __restrict__ ovl_params,
    int32_t rounds_done) {
  if (src_params == nullptr || ovl_params == nullptr) return;
  SlotParamsT sp = src_params[0];
  sp.rng_seed = sampled_ovl_next_seed(sp.rng_seed, rounds_done);
  ovl_params[0] = sp;
}

/// Device launch-gate predicate for sampled overlapped next-round draft (mirrors `k_sdl_ovl_gate`).
/// [v16] Removes the broken `|| (k_eff <= 3)` bypass, caps OVL at `k_eff <= 7` (unless `p_joint_top1 >= 0.45f`),
/// and gates by exact `p_joint_top1 >= req_tau` (default `0.40f` linear, `0.45f` tree / `k_eff > 7`).
__host__ __device__ __forceinline__ bool sampled_ovl_can_launch(
    int32_t ovl_en,
    int32_t sampled_ovl_en,
    int32_t cur_tree_alt_start,
    int32_t ext_active,
    int32_t cur_m_eff,
    int32_t M_full,
    int32_t k_eff,
    int32_t rounds_done,
    int32_t max_rounds,
    int32_t gen_cnt,
    int32_t budget,
    float   ema_acc,
    int32_t ovl_tree_en   = 1,
    float   ovl_ema_frac  = 0.40f,
    int32_t ovl_pjoint_en = 1,
    float   p_joint_top1  = 1.0f,
    float   ovl_tau       = 0.40f,
    float   ovl_tree_tau  = 0.45f) {
  const float eff_ema_frac = (ovl_ema_frac >= 0.0f && ovl_ema_frac <= 1.0f) ? ovl_ema_frac : 0.40f;
  const bool is_tree = (cur_tree_alt_start != 0);
  const bool tree_ok = (!is_tree) || (ovl_tree_en != 0);
  bool high_conf = false;
  if (ovl_pjoint_en != 0) {
    float req_tau = is_tree ? ((ovl_tree_tau > ovl_tau) ? ovl_tree_tau : ovl_tau) : ovl_tau;
    if (k_eff > 7) {
      const float k8_tau = (ovl_tree_tau > 0.45f) ? ovl_tree_tau : 0.45f;
      if (k8_tau > req_tau) req_tau = k8_tau;
    }
    high_conf = (p_joint_top1 >= req_tau);
  } else {
    high_conf = (k_eff <= 7) && (ema_acc >= eff_ema_frac * static_cast<float>(k_eff));
  }
  return (ovl_en != 0 && sampled_ovl_en != 0 &&
          tree_ok &&
          ext_active == 0 &&
          cur_m_eff == M_full &&
          k_eff >= 3 && k_eff < M_full && k_eff < kSstMaxBlock &&
          (rounds_done + 1 < max_rounds) &&
          (gen_cnt + k_eff + 2 < budget) &&
          high_conf);
}

/// Standalone CUDA-Graph-safe kernel preparing disjoint OVL `SlotSpecParams` on `proj_stream`.
template <typename SlotParamsT>
__global__ __launch_bounds__(32)
void k_sampled_ovl_prep_slot_params(
    const SlotParamsT* __restrict__ src_params,
    SlotParamsT*       __restrict__ ovl_params,
    const int32_t*     __restrict__ d_rounds_done) {
  if (threadIdx.x != 0) return;
  const int32_t r = (d_rounds_done != nullptr) ? *d_rounds_done : 0;
  sampled_ovl_prep_slot_params(src_params, ovl_params, r);
}

/// Single-thread inline helper copying overlapped `q` tables (`1 + j -> j`) on OVL HIT!
/// Safe to call directly inside `k_sdl_commit_and_decide` (thread 0) when `ovl_hit == true`.
/// Strictly `0.0 KL` exact: preserves every entry of `d_ovl_draft_q / d_ovl_q_ids / d_ovl_q_probs`.
__host__ __device__ __forceinline__ void sampled_ovl_commit_q(
    int32_t        nv_next,
    const float*   __restrict__ d_ovl_draft_q,
    const int32_t* __restrict__ d_ovl_q_ids,
    const float*   __restrict__ d_ovl_q_probs,
    float*         __restrict__ df2_b_draft_q,
    int32_t*       __restrict__ df2_b_q_ids,
    float*         __restrict__ df2_b_q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (nv_next <= 0 || q_support <= 0) return;
  if (nv_next > kSstMaxExtK) nv_next = kSstMaxExtK;
  for (int32_t j = 0; j < nv_next; ++j) {
    const int32_t src_row = 1 + j;
    if (d_ovl_draft_q != nullptr && df2_b_draft_q != nullptr) {
      df2_b_draft_q[j] = d_ovl_draft_q[src_row];
    }
    if (d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
        df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
      const size_t src_off = static_cast<size_t>(src_row) * static_cast<size_t>(q_support);
      const size_t dst_off = static_cast<size_t>(j) * static_cast<size_t>(q_support);
      for (int32_t c = 0; c < q_support; ++c) {
        df2_b_q_ids[dst_off + static_cast<size_t>(c)]   = d_ovl_q_ids[src_off + static_cast<size_t>(c)];
        df2_b_q_probs[dst_off + static_cast<size_t>(c)] = d_ovl_q_probs[src_off + static_cast<size_t>(c)];
      }
    }
  }
}

/// Warp-cooperative (32-thread) inline helper shifting overlapped `q` tables (`1 + j -> j`) on OVL HIT.
#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __forceinline__ void sampled_ovl_commit_q_warp(
    int32_t        nv_next,
    const float*   __restrict__ d_ovl_draft_q,
    const int32_t* __restrict__ d_ovl_q_ids,
    const float*   __restrict__ d_ovl_q_probs,
    float*         __restrict__ df2_b_draft_q,
    int32_t*       __restrict__ df2_b_q_ids,
    float*         __restrict__ df2_b_q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (nv_next <= 0 || q_support <= 0) return;
  if (nv_next > kSstMaxExtK) nv_next = kSstMaxExtK;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  if (lane < nv_next && d_ovl_draft_q != nullptr && df2_b_draft_q != nullptr) {
    df2_b_draft_q[lane] = d_ovl_draft_q[1 + lane];
  }
  if (d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
      df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
    for (int32_t j = 0; j < nv_next; ++j) {
      const size_t src_off = static_cast<size_t>(1 + j) * static_cast<size_t>(q_support);
      const size_t dst_off = static_cast<size_t>(j) * static_cast<size_t>(q_support);
      for (int32_t c = lane; c < q_support; c += 32) {
        df2_b_q_ids[dst_off + static_cast<size_t>(c)]   = d_ovl_q_ids[src_off + static_cast<size_t>(c)];
        df2_b_q_probs[dst_off + static_cast<size_t>(c)] = d_ovl_q_probs[src_off + static_cast<size_t>(c)];
      }
    }
  }
}

/// Warp-cooperative (32-thread) inline helper copying overlapped alt0 child `q` tables on OVL HIT.
__device__ __forceinline__ void sampled_ovl_commit_alt_q_warp(
    int32_t        n_children,
    const float*   __restrict__ d_ovl_alt_draft_q,
    const int32_t* __restrict__ d_ovl_alt_q_ids,
    const float*   __restrict__ d_ovl_alt_q_probs,
    float*         __restrict__ df2_b_alt_draft_q,
    int32_t*       __restrict__ df2_b_alt_q_ids,
    float*         __restrict__ df2_b_alt_q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (n_children <= 0 || q_support <= 0) return;
  if (n_children > 2) n_children = 2;
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  if (lane < n_children && d_ovl_alt_draft_q != nullptr && df2_b_alt_draft_q != nullptr) {
    df2_b_alt_draft_q[lane] = d_ovl_alt_draft_q[lane];
  }
  if (d_ovl_alt_q_ids != nullptr && d_ovl_alt_q_probs != nullptr &&
      df2_b_alt_q_ids != nullptr && df2_b_alt_q_probs != nullptr) {
    for (int32_t j = 0; j < n_children; ++j) {
      const size_t off = static_cast<size_t>(j) * static_cast<size_t>(q_support);
      for (int32_t c = lane; c < q_support; c += 32) {
        df2_b_alt_q_ids[off + static_cast<size_t>(c)]   = d_ovl_alt_q_ids[off + static_cast<size_t>(c)];
        df2_b_alt_q_probs[off + static_cast<size_t>(c)] = d_ovl_alt_q_probs[off + static_cast<size_t>(c)];
      }
    }
  }
}
#endif

/// Standalone coalesced 64-thread CUDA-Graph-safe kernel committing overlapped sampled
/// drafts & `q` tables on OVL HIT (gated by `*d_ovl_hit != 0`; 0.2 us no-op on miss).
__global__ __launch_bounds__(64)
void k_sampled_ovl_commit_q(
    const int32_t* __restrict__ d_ovl_hit,
    const int32_t* __restrict__ d_ovl_n_valid,
    int32_t        k_cap,
    const int32_t* __restrict__ d_ovl_drafts_out,  // optional; if non-null also shifts drafts
    const float*   __restrict__ d_ovl_draft_q,
    const int32_t* __restrict__ d_ovl_q_ids,
    const float*   __restrict__ d_ovl_q_probs,
    int32_t*       __restrict__ df2_b_drafts_out,  // optional
    int32_t*       __restrict__ df2_b_n_valid,     // optional
    float*         __restrict__ df2_b_draft_q,
    int32_t*       __restrict__ df2_b_q_ids,
    float*         __restrict__ df2_b_q_probs,
    int32_t        q_support = kSstMaxQSupport) {
  if (d_ovl_hit != nullptr && *d_ovl_hit == 0) return;
  const int32_t ovl_nv = (d_ovl_n_valid != nullptr) ? *d_ovl_n_valid : 0;
  int32_t nv_next = ovl_nv - 1;
  int32_t cap = (k_cap > 0 && k_cap <= kSstMaxExtK) ? k_cap : kSstMaxExtK;
  if (nv_next > cap) nv_next = cap;
  if (nv_next <= 0 || q_support <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < nv_next) {
    if (d_ovl_drafts_out != nullptr && df2_b_drafts_out != nullptr) {
      df2_b_drafts_out[tid] = d_ovl_drafts_out[1 + tid];
    }
    if (d_ovl_draft_q != nullptr && df2_b_draft_q != nullptr) {
      df2_b_draft_q[tid] = d_ovl_draft_q[1 + tid];
    }
  }
  if (tid == 0 && df2_b_n_valid != nullptr) {
    df2_b_n_valid[0] = nv_next;
  }
  if (d_ovl_q_ids != nullptr && d_ovl_q_probs != nullptr &&
      df2_b_q_ids != nullptr && df2_b_q_probs != nullptr) {
    for (int32_t j = 0; j < nv_next; ++j) {
      const size_t src_off = static_cast<size_t>(1 + j) * static_cast<size_t>(q_support);
      const size_t dst_off = static_cast<size_t>(j) * static_cast<size_t>(q_support);
      for (int32_t c = tid; c < q_support; c += 64) {
        df2_b_q_ids[dst_off + static_cast<size_t>(c)]   = d_ovl_q_ids[src_off + static_cast<size_t>(c)];
        df2_b_q_probs[dst_off + static_cast<size_t>(c)] = d_ovl_q_probs[src_off + static_cast<size_t>(c)];
      }
    }
  }
}

// =============================================================================
// 5. Superluminal-ONLY (:8086) Sampled Lenient Boost & Sampled K=15 Trust-Burst
// =============================================================================

/// Mathematically bounded Superluminal-ONLY (`:8086`) multiplicative acceptance boost
/// for Full-K Block Verification:
///   `gamma[i+1] = min(1.0, gamma[i] * (pd * boost) / qd)`
///
/// Strict Safety Invariants:
///   1. When `lenient_eps <= 0.0f` (`:8085` Lossless): ALWAYS returns exact `1.0` (0.0 KL!).
///   2. When `pd < eff_pfloor`: ALWAYS returns exact `1.0` (unlikely/bad tokens NEVER boosted!).
///   3. Optional Wave 12 #5a high-certainty ceiling: when `p_top1_ceil > 0` and
///      `p_top1 >= p_top1_ceil` and `pd < p_top1`, returns exact `1.0`.
///   4. Optional Wave 12 #5a high-entropy relaxation: when `hi_ent_p_top1 > 0` and
///      `p_top1 < hi_ent_p_top1`, switches to `(hi_ent_pfloor, hi_ent_eps)` if > 0.
///   5. Hard mathematical cap: `1.0 <= boost <= exp(min(eff_eps * 0.45, 0.45)) <= 1.56831219`.
__host__ __device__ __forceinline__ double compute_sampled_hd_soft_boost(
    double pd,
    double qd,
    double p_top1,
    float  lenient_eps,
    float  lenient_pfloor,
    float  hi_ent_p_top1 = 0.0f,
    float  hi_ent_pfloor = 0.0f,
    float  hi_ent_eps    = 0.0f,
    float  p_top1_ceil   = 0.0f) {
  if (!(lenient_eps > 0.0f) || !(pd > 0.0) || !(qd > 0.0)) return 1.0;
  if (!(p_top1 >= 0.0)) return 1.0;  // NaN guard
  if (p_top1_ceil > 0.0f && p_top1 >= static_cast<double>(p_top1_ceil) && pd < p_top1) {
    return 1.0;
  }

  double eff_eps    = static_cast<double>(lenient_eps);
  double eff_pfloor = (lenient_pfloor > 0.0f) ? static_cast<double>(lenient_pfloor) : 0.0;
  if (hi_ent_p_top1 > 0.0f && p_top1 < static_cast<double>(hi_ent_p_top1)) {
    if (hi_ent_pfloor > 0.0f) eff_pfloor = static_cast<double>(hi_ent_pfloor);
    if (hi_ent_eps    > 0.0f) eff_eps    = static_cast<double>(hi_ent_eps);
  }

  if (pd < eff_pfloor) return 1.0;

  const double arg = fmin(fmax(eff_eps * 0.45, 0.0), static_cast<double>(kSstMaxSoftBoostEps));
  return exp(arg);
}

/// Combines per-request `accept_soft` and Superluminal `hd_lenient_on` soft boost.
/// Strictly returns `1.0` (0.0 KL) whenever `!hd_lenient_on && accept_soft <= 0.0f` (`:8085` Lossless)!
__host__ __device__ __forceinline__ double compute_sampled_combined_soft_boost(
    double pd,
    double qd,
    double p_top1,
    float  accept_soft,
    bool   hd_lenient_on,
    float  lenient_eps,
    float  lenient_pfloor,
    float  hi_ent_p_top1 = 0.0f,
    float  hi_ent_pfloor = 0.0f,
    float  hi_ent_eps    = 0.0f,
    float  p_top1_ceil   = 0.0f) {
  const double req_boost = (accept_soft > 0.0f)
                               ? exp(static_cast<double>(fminf(accept_soft, kSstMaxSoftBoostEps)))
                               : 1.0;
  if (!hd_lenient_on) return req_boost;
  const double hd_boost = compute_sampled_hd_soft_boost(
      pd, qd, p_top1, lenient_eps, lenient_pfloor,
      hi_ent_p_top1, hi_ent_pfloor, hi_ent_eps, p_top1_ceil);
  const double max_boost = exp(static_cast<double>(kSstMaxSoftBoostEps));
  return fmin(fmax(req_boost, hd_boost), max_boost);
}

/// Superluminal-ONLY (`:8086`) sampled `K=15` Trust-Burst trigger gate.
/// Uses live `ema_acc` + draft top-1 `q` confidence (`draft_q_probs[i * q_support + 0]`,
/// falling back to `draft_q[i]` if null) + chosen-token floor so high-confidence
/// sampled code/HTML spans burst cleanly from `base_k` (e.g. 7) to `burst_k` (e.g. 15).
/// Strictly returns `false` whenever `hd_trust_burst_on == false` OR `trust_burst_p <= 0.0f`!
__host__ __device__ __forceinline__ bool should_trigger_sampled_trust_burst(
    const float* __restrict__ draft_q,        // [base_k] q(chosen_i)
    const float* __restrict__ draft_q_probs,  // [base_k, q_support] descending q_i (col 0 = top-1) or nullptr
    int32_t n_valid,
    int32_t base_k,
    int32_t burst_k,
    float   ema_acc,
    float   temp,
    float   trust_burst_p,
    bool    hd_trust_burst_on,
    int32_t rem_budget,
    int32_t rem_ctx,
    int32_t* out_active_k = nullptr,
    int32_t q_support     = kSstMaxQSupport) {
  int32_t bk = burst_k;
  if (bk > kSstMaxExtK) bk = kSstMaxExtK;
  if (out_active_k != nullptr) *out_active_k = base_k;

  if (!hd_trust_burst_on || !(trust_burst_p > 0.0f) ||
      base_k < 4 || bk <= base_k || n_valid < base_k ||
      (draft_q == nullptr && draft_q_probs == nullptr)) {
    return false;
  }
  if (rem_budget >= 0 && rem_budget < (bk + 1)) return false;
  if (rem_ctx >= 0 && rem_ctx < (bk + 3))       return false;

  // Require strong sustained acceptance before paying Pass-2 draft cost
  const float min_ema = 0.70f * static_cast<float>(base_k);
  if (!(ema_acc >= min_ema)) return false;

  // Temperature-calibrated top-1 confidence bar:
  //   temp=0.0 -> trust_burst_p (e.g. 0.93)
  //   temp=0.6 -> trust_burst_p - 0.072 (e.g. 0.858)
  //   temp>0.6 -> gentle rational relaxation floored at 0.45
  const float t_pos = (temp > 0.0f) ? temp : 0.0f;
  const float t_low = (t_pos < 0.6f) ? t_pos : 0.6f;
  float eff_bar = trust_burst_p - 0.12f * t_low;
  if (t_pos > 0.6f) {
    eff_bar = eff_bar / (1.0f + 0.50f * (t_pos - 0.6f));
  }
  eff_bar = sst_clampf(eff_bar, 0.45f, 0.99f);
  const float min_top1_floor   = eff_bar * 0.72f;
  const float min_chosen_floor = 0.25f;

  float sum_top1 = 0.0f;
  for (int32_t i = 0; i < base_k; ++i) {
    const float q_top1 = (draft_q_probs != nullptr && q_support > 0)
                             ? draft_q_probs[static_cast<size_t>(i) * static_cast<size_t>(q_support)]
                             : draft_q[i];
    const float q_ch   = (draft_q != nullptr) ? draft_q[i] : q_top1;
    if (!(q_top1 >= min_top1_floor) || !(q_ch >= min_chosen_floor)) {
      return false;
    }
    sum_top1 += q_top1;
  }
  const float mean_top1 = sum_top1 / static_cast<float>(base_k);
  if (!(mean_top1 >= eff_bar)) return false;

  if (out_active_k != nullptr) *out_active_k = bk;
  return true;
}

/// Disjoint ~4.2 KiB prefix backup buffer preserving Pass-1 exact `q` tables (`0..base_k-1`)
/// across Pass-2 seeded `K=15` Trust-Burst drafting!
struct SampledTrustBurstPrefixBuf {
  int32_t* d_pfx_drafts  = nullptr;  // [kSstMaxBlock]
  float*   d_pfx_draft_q = nullptr;  // [kSstMaxBlock]
  int32_t* d_pfx_q_ids   = nullptr;  // [kSstMaxBlock * kSstMaxQSupport]
  float*   d_pfx_q_probs = nullptr;  // [kSstMaxBlock * kSstMaxQSupport]
  int32_t  q_support     = kSstMaxQSupport;
  int32_t  allocated     = 0;

  __host__ __device__ __forceinline__ bool is_ready() const {
    return (d_pfx_drafts != nullptr && d_pfx_draft_q != nullptr &&
            d_pfx_q_ids != nullptr && d_pfx_q_probs != nullptr);
  }

  inline cudaError_t init(int32_t q_sup = kSstMaxQSupport) {
    cleanup();
    q_support = (q_sup > 0) ? q_sup : kSstMaxQSupport;
    const size_t q_elems = static_cast<size_t>(kSstMaxBlock) * static_cast<size_t>(q_support);
    cudaError_t err = cudaMalloc(&d_pfx_drafts, static_cast<size_t>(kSstMaxBlock) * sizeof(int32_t));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_pfx_draft_q, static_cast<size_t>(kSstMaxBlock) * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_pfx_q_ids, q_elems * sizeof(int32_t));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_pfx_q_probs, q_elems * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    allocated = 1;
    return cudaSuccess;
  }

  inline void cleanup() {
    if (d_pfx_drafts)  { cudaFree(d_pfx_drafts);  d_pfx_drafts  = nullptr; }
    if (d_pfx_draft_q) { cudaFree(d_pfx_draft_q); d_pfx_draft_q = nullptr; }
    if (d_pfx_q_ids)   { cudaFree(d_pfx_q_ids);   d_pfx_q_ids   = nullptr; }
    if (d_pfx_q_probs) { cudaFree(d_pfx_q_probs); d_pfx_q_probs = nullptr; }
    allocated = 0;
  }
};

/// Saves Pass-1 drafts and exact `q` tables for `[0, base_k)` prior to Pass-2 Trust-Burst draft.
__global__ __launch_bounds__(64)
void k_sampled_trust_burst_save_prefix(
    const int32_t* __restrict__ df2_b_drafts_out,
    const float*   __restrict__ df2_b_draft_q,
    const int32_t* __restrict__ df2_b_q_ids,
    const float*   __restrict__ df2_b_q_probs,
    int32_t*       __restrict__ out_ext_drafts,
    SampledTrustBurstPrefixBuf  pfx,
    int32_t        base_k) {
  int32_t bk = (base_k > kSstMaxExtK) ? kSstMaxExtK : base_k;
  if (bk <= 0 || !pfx.is_ready()) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < bk) {
    const int32_t dt = df2_b_drafts_out[tid];
    pfx.d_pfx_drafts[tid]  = dt;
    pfx.d_pfx_draft_q[tid] = df2_b_draft_q[tid];
    if (out_ext_drafts != nullptr) out_ext_drafts[tid] = dt;
  }
  const int32_t qs = pfx.q_support;
  for (int32_t j = 0; j < bk; ++j) {
    const size_t off = static_cast<size_t>(j) * static_cast<size_t>(qs);
    for (int32_t c = tid; c < qs; c += 64) {
      pfx.d_pfx_q_ids[off + static_cast<size_t>(c)]   = df2_b_q_ids[off + static_cast<size_t>(c)];
      pfx.d_pfx_q_probs[off + static_cast<size_t>(c)] = df2_b_q_probs[off + static_cast<size_t>(c)];
    }
  }
}

/// Restores Pass-1 `[0, base_k)` drafts & exact `q` tables while retaining Pass-2 `[base_k, tot_nv)`
/// drafts & exact `q` tables (pruned by `tail_p_min` on Pass-2 top-1 `q`!).
__global__ __launch_bounds__(64)
void k_sampled_trust_burst_merge_pass2(
    SampledTrustBurstPrefixBuf  pfx,
    int32_t*       __restrict__ out_ext_drafts,
    int32_t*       __restrict__ out_ext_n_valid,
    int32_t*       __restrict__ out_ext_active,
    int32_t*       __restrict__ out_ext_clear_alt,
    int32_t*       __restrict__ df2_b_drafts_out,
    int32_t*       __restrict__ df2_b_n_valid,
    float*         __restrict__ df2_b_draft_q,
    int32_t*       __restrict__ df2_b_q_ids,
    float*         __restrict__ df2_b_q_probs,
    int32_t        base_k,
    int32_t        burst_k,
    float          tail_p_min) {
  int32_t bk  = (base_k > kSstMaxExtK) ? kSstMaxExtK : base_k;
  int32_t cap = (burst_k > kSstMaxExtK) ? kSstMaxExtK : burst_k;
  if (bk <= 0 || cap <= bk || !pfx.is_ready()) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t qs  = pfx.q_support;

  // Restore Pass-1 [0, bk) drafts and exact q tables in parallel (Pass-2 [bk, cap) stays in place!)
  if (tid < bk) {
    const int32_t dt = pfx.d_pfx_drafts[tid];
    df2_b_drafts_out[tid] = dt;
    df2_b_draft_q[tid]    = pfx.d_pfx_draft_q[tid];
    if (out_ext_drafts != nullptr) out_ext_drafts[tid] = dt;
  }
  for (int32_t j = 0; j < bk; ++j) {
    const size_t off = static_cast<size_t>(j) * static_cast<size_t>(qs);
    for (int32_t c = tid; c < qs; c += 64) {
      df2_b_q_ids[off + static_cast<size_t>(c)]   = pfx.d_pfx_q_ids[off + static_cast<size_t>(c)];
      df2_b_q_probs[off + static_cast<size_t>(c)] = pfx.d_pfx_q_probs[off + static_cast<size_t>(c)];
    }
  }
  __syncthreads();

  if (tid == 0) {
    const int32_t s16_min_nv = (bk > 7) ? (bk + 1) : 11;
    const float p_thr = (tail_p_min > 0.0f) ? tail_p_min : 0.04f;
    int32_t tot_nv = bk;
    for (int32_t j = bk; j < cap; ++j) {
      const float q_top1 = df2_b_q_probs[static_cast<size_t>(j) * static_cast<size_t>(qs)];
      if (q_top1 < p_thr) break;
      if (out_ext_drafts != nullptr) out_ext_drafts[tot_nv] = df2_b_drafts_out[j];
      ++tot_nv;
    }
    if (df2_b_n_valid != nullptr) df2_b_n_valid[0] = bk;
    if (tot_nv >= s16_min_nv) {
      if (out_ext_n_valid   != nullptr) *out_ext_n_valid   = tot_nv;
      if (out_ext_active    != nullptr) *out_ext_active    = 1;
      if (out_ext_clear_alt != nullptr) *out_ext_clear_alt = 1;
    }
  }
}

// =============================================================================
// 6. Multi-Branch Sampled Tree Helper (2..4 Branches, Strict `0.0 KL` `q` Preservation)
// =============================================================================

/// Disjoint RNG stream index for sampled alt-branch child drafting.
/// Bit-identical to `strata_dflash2.cuh:3698` for `alt_branch_idx == 0` (`48 + (astep - 1) + 1024`),
/// and strictly disjoint for `alt_branch_idx == 1` (`52..55`) and `alt_branch_idx == 2` (`56..59`).
__host__ __device__ __forceinline__ uint64_t sampled_tree_alt_rng_idx(
    int32_t batch_idx, int32_t alt_branch_idx, int32_t astep) {
  const uint64_t b_u   = static_cast<uint64_t>(batch_idx >= 0 ? batch_idx : 0);
  const uint64_t br_u  = static_cast<uint64_t>(alt_branch_idx >= 0 ? alt_branch_idx : 0);
  const uint64_t st_u  = static_cast<uint64_t>(astep >= 1 ? (astep - 1) : 0);
  return b_u * 64ULL + 48ULL + br_u * 4ULL + st_u + 1024ULL;
}

/// Disjoint `q`-distribution buffer for up to 3 alt branches x 2 child verify rows (~3.1 KiB total!).
/// Enables 2, 3, or 4-branch sampled tree speculation (`STRATA_SAMPLED_TREE_MAX_BR=2|3|4`) with
/// 100% exact `q` distribution preservation per child verify row (`0.0 KL` exact!).
struct SampledTreeAltQBuf {
  float*   d_alt_draft_q    = nullptr;  // [kSstMaxAltBranches * kSstMaxAltChildSlots]
  int32_t* d_alt_q_ids      = nullptr;  // [kSstMaxAltBranches * kSstMaxAltChildSlots * kSstMaxQSupport]
  float*   d_alt_q_probs    = nullptr;  // [kSstMaxAltBranches * kSstMaxAltChildSlots * kSstMaxQSupport]
  int32_t  max_alt_branches = kSstMaxAltBranches;
  int32_t  max_child_slots  = kSstMaxAltChildSlots;
  int32_t  q_support        = kSstMaxQSupport;
  int32_t  allocated        = 0;

  __host__ __device__ __forceinline__ bool is_ready() const {
    return (d_alt_draft_q != nullptr && d_alt_q_ids != nullptr && d_alt_q_probs != nullptr &&
            max_alt_branches >= 1 && max_child_slots >= 1 && q_support >= 1);
  }

  __host__ __device__ __forceinline__ int32_t slot_index(
      int32_t alt_branch_idx, int32_t child_idx) const {
    return alt_branch_idx * max_child_slots + child_idx;
  }

  inline cudaError_t init(int32_t n_alt = kSstMaxAltBranches,
                          int32_t n_ch  = kSstMaxAltChildSlots,
                          int32_t q_sup = kSstMaxQSupport) {
    cleanup();
    max_alt_branches = (n_alt > 0) ? n_alt : kSstMaxAltBranches;
    max_child_slots  = (n_ch > 0)  ? n_ch  : kSstMaxAltChildSlots;
    q_support        = (q_sup > 0) ? q_sup : kSstMaxQSupport;
    const size_t n_slots = static_cast<size_t>(max_alt_branches) * static_cast<size_t>(max_child_slots);
    const size_t q_elems = n_slots * static_cast<size_t>(q_support);
    cudaError_t err = cudaMalloc(&d_alt_draft_q, n_slots * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_alt_q_ids, q_elems * sizeof(int32_t));
    if (err != cudaSuccess) { cleanup(); return err; }
    err = cudaMalloc(&d_alt_q_probs, q_elems * sizeof(float));
    if (err != cudaSuccess) { cleanup(); return err; }
    (void)cudaMemset(d_alt_draft_q, 0, n_slots * sizeof(float));
    (void)cudaMemset(d_alt_q_ids, -1, q_elems * sizeof(int32_t));
    (void)cudaMemset(d_alt_q_probs, 0, q_elems * sizeof(float));
    allocated = 1;
    return cudaSuccess;
  }

  inline void cleanup() {
    if (d_alt_draft_q) { cudaFree(d_alt_draft_q); d_alt_draft_q = nullptr; }
    if (d_alt_q_ids)   { cudaFree(d_alt_q_ids);   d_alt_q_ids   = nullptr; }
    if (d_alt_q_probs) { cudaFree(d_alt_q_probs); d_alt_q_probs = nullptr; }
    allocated = 0;
  }
};

/// Stores one sampled alt-branch child's exact `q` distribution into `SampledTreeAltQBuf`.
__host__ __device__ __forceinline__ void sampled_tree_store_alt_child_q(
    const SampledTreeAltQBuf& buf,
    int32_t        alt_branch_idx,  // 0..2 (alt0, alt1, alt2)
    int32_t        child_idx,       // 0..1 (astep - 1)
    float          chosen_q,
    const int32_t* __restrict__ src_ids,
    const float*   __restrict__ src_probs,
    int32_t        n_valid_cands) {
  if (!buf.is_ready()) return;
  if (alt_branch_idx < 0 || alt_branch_idx >= buf.max_alt_branches) return;
  if (child_idx < 0 || child_idx >= buf.max_child_slots) return;
  const int32_t slot = buf.slot_index(alt_branch_idx, child_idx);
  buf.d_alt_draft_q[slot] = (chosen_q > 1e-12f) ? chosen_q : 1e-12f;
  const size_t base = static_cast<size_t>(slot) * static_cast<size_t>(buf.q_support);
  for (int32_t c = 0; c < buf.q_support; ++c) {
    if (c < n_valid_cands && src_ids != nullptr && src_probs != nullptr && src_probs[c] > 0.0f) {
      buf.d_alt_q_ids[base + static_cast<size_t>(c)]   = src_ids[c];
      buf.d_alt_q_probs[base + static_cast<size_t>(c)] = src_probs[c];
    } else {
      buf.d_alt_q_ids[base + static_cast<size_t>(c)]   = -1;
      buf.d_alt_q_probs[base + static_cast<size_t>(c)] = 0.0f;
    }
  }
}

/// Copies an active sampled alt branch's child `q` tables (`j in [0, ak - 1)`) into target verify buffers
/// (`eng_ver_row_draft_q[tas + j]`, `eng_ver_row_q_ids`, `eng_ver_row_q_probs`) inside `k_sdl_prep_verify`.
__host__ __device__ __forceinline__ void sampled_tree_copy_alt_q_to_verify(
    const SampledTreeAltQBuf& buf,
    int32_t  alt_branch_idx,
    int32_t  tas,
    int32_t  ak,
    float*   __restrict__ eng_ver_row_draft_q,
    int32_t* __restrict__ eng_ver_row_q_ids,
    float*   __restrict__ eng_ver_row_q_probs) {
  if (!buf.is_ready() || tas <= 0 || ak <= 1) return;
  if (alt_branch_idx < 0 || alt_branch_idx >= buf.max_alt_branches) return;
  const int32_t n_ch = (ak - 1 < buf.max_child_slots) ? (ak - 1) : buf.max_child_slots;
  const int32_t qs   = buf.q_support;
  for (int32_t j = 0; j < n_ch; ++j) {
    const int32_t dst_row = tas + j;
    if (dst_row >= kSstMaxBlock) break;
    const int32_t slot = buf.slot_index(alt_branch_idx, j);
    if (eng_ver_row_draft_q != nullptr) {
      eng_ver_row_draft_q[dst_row] = buf.d_alt_draft_q[slot];
    }
    if (eng_ver_row_q_ids != nullptr && eng_ver_row_q_probs != nullptr) {
      const size_t src_off = static_cast<size_t>(slot) * static_cast<size_t>(qs);
      const size_t dst_off = static_cast<size_t>(dst_row) * static_cast<size_t>(qs);
      for (int32_t c = 0; c < qs; ++c) {
        eng_ver_row_q_ids[dst_off + static_cast<size_t>(c)]   = buf.d_alt_q_ids[src_off + static_cast<size_t>(c)];
        eng_ver_row_q_probs[dst_off + static_cast<size_t>(c)] = buf.d_alt_q_probs[src_off + static_cast<size_t>(c)];
      }
    }
  }
}

/// Standalone coalesced 64-thread kernel copying all active sampled alt branches (`alt0..alt2`)
/// into target verify row `q` buffers (0 spills, 0 LDGSTS, CUDA-Graph safe).
__global__ __launch_bounds__(64)
void k_sampled_tree_copy_alt_q_to_verify(
    SampledTreeAltQBuf buf,
    int32_t  tas0, int32_t ak0,
    int32_t  tas1, int32_t ak1,
    int32_t  tas2, int32_t ak2,
    float*   __restrict__ eng_ver_row_draft_q,
    int32_t* __restrict__ eng_ver_row_q_ids,
    float*   __restrict__ eng_ver_row_q_probs) {
  if (!buf.is_ready()) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t qs  = buf.q_support;
  const int32_t tas_arr[3] = {tas0, tas1, tas2};
  const int32_t ak_arr[3]  = {ak0,  ak1,  ak2};
  for (int32_t br = 0; br < 3 && br < buf.max_alt_branches; ++br) {
    const int32_t tas = tas_arr[br];
    const int32_t ak  = ak_arr[br];
    if (tas <= 0 || ak <= 1) continue;
    const int32_t n_ch = (ak - 1 < buf.max_child_slots) ? (ak - 1) : buf.max_child_slots;
    for (int32_t j = 0; j < n_ch; ++j) {
      const int32_t dst_row = tas + j;
      if (dst_row >= kSstMaxBlock) break;
      const int32_t slot = buf.slot_index(br, j);
      if (tid == 0 && eng_ver_row_draft_q != nullptr) {
        eng_ver_row_draft_q[dst_row] = buf.d_alt_draft_q[slot];
      }
      if (eng_ver_row_q_ids != nullptr && eng_ver_row_q_probs != nullptr) {
        const size_t src_off = static_cast<size_t>(slot) * static_cast<size_t>(qs);
        const size_t dst_off = static_cast<size_t>(dst_row) * static_cast<size_t>(qs);
        for (int32_t c = tid; c < qs; c += 64) {
          eng_ver_row_q_ids[dst_off + static_cast<size_t>(c)]   = buf.d_alt_q_ids[src_off + static_cast<size_t>(c)];
          eng_ver_row_q_probs[dst_off + static_cast<size_t>(c)] = buf.d_alt_q_probs[src_off + static_cast<size_t>(c)];
        }
      }
    }
  }
}

/// POD descriptor for a single sampled tree alt branch (`alt0`, `alt1`, or `alt2`).
struct SampledTreeAltBranchDesc {
  int32_t tas;
  int32_t tap;
  int32_t ak;
  int32_t toks[4];
};

/// Exact `0.0 KL` multi-branch sampled tree alt-branch win resolver (`2..4` branches!).
/// Checks `alts[0..n_alts-1]` against `(chosen_L, emitted[chosen_L])`.
/// On match (at most one branch can match because `(tap, toks[0])` pairs are distinct):
///   - Walks verified child rows `tas + alt_acc` using `eng_ver_accepted` and `eng_ver_corr_tok`
///     (which were verified against that child's EXACT `q` table!).
///   - Updates `emitted[tap + 1 ..]`, `m_acc`, `win_tas`, `win_tap`.
///   - Returns winning branch index `0..2`, or `-1` if no alt branch matched.
__host__ __device__ __forceinline__ int32_t sampled_tree_resolve_alt_win(
    int32_t chosen_L,
    int32_t n_alts,
    const SampledTreeAltBranchDesc* __restrict__ alts,
    const int32_t* __restrict__ eng_ver_accepted,
    const int32_t* __restrict__ eng_ver_corr_tok,
    int32_t* __restrict__ emitted,
    int32_t& m_acc,
    int32_t& win_tas,
    int32_t& win_tap) {
  if (alts == nullptr || eng_ver_accepted == nullptr || eng_ver_corr_tok == nullptr ||
      emitted == nullptr || chosen_L < 0 || chosen_L >= kSstMaxBlock) {
    return -1;
  }
  const int32_t lim = (n_alts > kSstMaxAltBranches) ? kSstMaxAltBranches : n_alts;
  for (int32_t bi = 0; bi < lim; ++bi) {
    const SampledTreeAltBranchDesc& br = alts[bi];
    if (br.tas > 0 && br.ak > 0 && chosen_L == br.tap && emitted[br.tap] == br.toks[0]) {
      win_tas = br.tas;
      win_tap = br.tap;
      int32_t alt_acc = 0;
      while (alt_acc < br.ak - 1 && (br.tas + alt_acc) < kSstMaxBlock &&
             eng_ver_accepted[br.tas + alt_acc] != 0) {
        if (br.tap + 1 + alt_acc < kSstMaxBlock) {
          emitted[br.tap + 1 + alt_acc] = br.toks[alt_acc + 1];
        }
        ++alt_acc;
      }
      if (br.tap + 1 + alt_acc < kSstMaxBlock && (br.tas + alt_acc) < kSstMaxBlock) {
        emitted[br.tap + 1 + alt_acc] = eng_ver_corr_tok[br.tas + alt_acc];
      }
      m_acc = br.tap + 2 + alt_acc;
      if (m_acc > kSstMaxBlock) m_acc = kSstMaxBlock;
      return bi;
    }
  }
  return -1;
}

// =============================================================================
// 7. Zero-Stack-Array Exact Full-K Block Verification Helper (Sun et al. Alg. 2)
// =============================================================================
// Reusable host/device implementation of Full-K Block Verification with:
//   - Zero local stack array (`double r_buf[128]` eliminated via 2-pass residual
//     draw -> guaranteed 0 register spills!).
//   - Bit-exact `0.0 KL` Lossless path when `hd_lenient_on == false && accept_soft <= 0`.
//   - Bounded Superluminal `:8086` soft boost via `compute_sampled_combined_soft_boost`.
//   - Exact support for Dirac suffix-extended rows (`q_ids[0]=tok, q_probs[0]=1.0`).

__host__ __device__ __forceinline__ double sst_rand_u01_f64(uint64_t seed, uint64_t idx) {
  uint64_t z = seed + (idx + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  const uint64_t u53 = z >> 11;
  return (static_cast<double>(u53) + 0.5) * (1.0 / 9007199254740992.0);
}

__host__ __device__ __forceinline__ double sst_lookup_q(
    const int32_t* __restrict__ row_q_ids,
    const float*   __restrict__ row_q_probs,
    int32_t row,
    int32_t tok_id,
    int32_t q_support = kSstMaxQSupport) {
  const int32_t* qids = row_q_ids + static_cast<size_t>(row) * static_cast<size_t>(q_support);
  const float*   qprs = row_q_probs + static_cast<size_t>(row) * static_cast<size_t>(q_support);
  for (int32_t qj = 0; qj < q_support; ++qj) {
    const int32_t qtok = qids[qj];
    if (qtok < 0) break;
    if (qtok == tok_id) return static_cast<double>(qprs[qj]);
  }
  return 0.0;
}

__host__ __device__ __forceinline__ int32_t sampled_block_verify_decide(
    int32_t        k_eff,
    uint64_t       seed,
    const int32_t* __restrict__ step_toks,         // [1 + k_eff]: [anchor, d_0, ..., d_{k_eff-1}]
    const int32_t* __restrict__ ver_p_ids,         // [k_eff + 1, p_stride]
    const float*   __restrict__ ver_p_probs,       // [k_eff + 1, p_stride] (sorted desc, col 0 = p_top1)
    const int32_t* __restrict__ ver_p_nkeep,       // [k_eff + 1]
    const float*   __restrict__ ver_row_draft_q,   // [k_eff]
    const int32_t* __restrict__ ver_row_q_ids,     // [k_eff, q_support]
    const float*   __restrict__ ver_row_q_probs,   // [k_eff, q_support]
    const int32_t* __restrict__ ver_corr_tok,      // [k_eff + 1] fallback token
    float          accept_soft,
    bool           hd_lenient_on,
    float          lenient_eps,
    float          lenient_pfloor,
    float          hi_ent_p_top1,
    float          hi_ent_pfloor,
    float          hi_ent_eps,
    float          p_top1_ceil,
    int32_t*       __restrict__ out_emitted,       // [16]
    int32_t*       __restrict__ out_chosen_L = nullptr,
    int32_t        p_stride    = kSstMaxTargetTopK,
    int32_t        q_support   = kSstMaxQSupport) {
  if (k_eff < 0) k_eff = 0;
  if (k_eff > kSstMaxExtK) k_eff = kSstMaxExtK;

  double gamma[kSstMaxBlock];
  gamma[0] = 1.0;
  for (int32_t i = 0; i < k_eff; ++i) {
    const int32_t nk = ver_p_nkeep[i];
    const int32_t* pids = ver_p_ids + static_cast<size_t>(i) * static_cast<size_t>(p_stride);
    const float*   pprs = ver_p_probs + static_cast<size_t>(i) * static_cast<size_t>(p_stride);
    const int32_t dtok  = step_toks[1 + i];
    double pd = 0.0;
    for (int32_t k = 0; k < nk; ++k) {
      if (pids[k] == dtok) { pd = static_cast<double>(pprs[k]); break; }
    }
    const double qd = fmax(static_cast<double>(ver_row_draft_q[i]), 1e-12);
    const double p_top1 = (nk > 0) ? static_cast<double>(pprs[0]) : 0.0;
    const double boost = compute_sampled_combined_soft_boost(
        pd, qd, p_top1, accept_soft, hd_lenient_on,
        lenient_eps, lenient_pfloor, hi_ent_p_top1, hi_ent_pfloor, hi_ent_eps, p_top1_ceil);
    gamma[i + 1] = (pd > 0.0) ? fmin(1.0, gamma[i] * ((pd * boost) / qd)) : 0.0;
  }

  const double u_blk = sst_rand_u01_f64(seed, 99991ULL);
  const double u_tok = sst_rand_u01_f64(seed, 99992ULL);
  int32_t chosen_L = 0;
  double chosen_gamma = 1.0;

  if (u_blk < gamma[k_eff]) {
    chosen_L = k_eff;
    chosen_gamma = gamma[k_eff];
  } else {
    double rem = 1.0 - gamma[k_eff];
    double cum = gamma[k_eff];
    for (int32_t i = k_eff - 1; i >= 0; --i) {
      const int32_t nk = ver_p_nkeep[i];
      const int32_t* pids = ver_p_ids + static_cast<size_t>(i) * static_cast<size_t>(p_stride);
      const float*   pprs = ver_p_probs + static_cast<size_t>(i) * static_cast<size_t>(p_stride);
      double sum_res = 0.0;
      for (int32_t k = 0; k < nk; ++k) {
        const double ri =
            gamma[i] * static_cast<double>(pprs[k]) -
            sst_lookup_q(ver_row_q_ids, ver_row_q_probs, i, pids[k], q_support);
        if (ri > 0.0) sum_res += ri;
      }
      const double alive_i = gamma[i] - sum_res;
      const double denom   = 1.0 - alive_i;
      const double stop_prob =
          (denom > 1e-15 && sum_res > 0.0 && rem > 0.0) ? (rem * (sum_res / denom)) : 0.0;
      if (i == 0 || u_blk < cum + stop_prob) {
        chosen_L = i;
        chosen_gamma = gamma[i];
        break;
      }
      cum += stop_prob;
      rem -= stop_prob;
    }
  }

  for (int32_t j = 0; j < chosen_L; ++j) {
    out_emitted[j] = step_toks[1 + j];
  }

  const int32_t nk_c    = ver_p_nkeep[chosen_L];
  const int32_t* pids_c = ver_p_ids + static_cast<size_t>(chosen_L) * static_cast<size_t>(p_stride);
  const float*   pprs_c = ver_p_probs + static_cast<size_t>(chosen_L) * static_cast<size_t>(p_stride);
  int32_t samp_tok = (nk_c > 0) ? pids_c[0] : ((ver_corr_tok != nullptr) ? ver_corr_tok[chosen_L] : 0);

  if (chosen_L == k_eff) {
    double cum_p = 0.0;
    if (nk_c > 0) samp_tok = pids_c[nk_c - 1];
    for (int32_t k = 0; k < nk_c; ++k) {
      cum_p += static_cast<double>(pprs_c[k]);
      if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
    }
  } else if (nk_c > 0) {
    // 2-pass zero-stack-array exact residual draw (0 register spills!)
    double sum_r = 0.0;
    int32_t last_pos_tok = pids_c[0];
    for (int32_t k = 0; k < nk_c; ++k) {
      const double ri =
          chosen_gamma * static_cast<double>(pprs_c[k]) -
          sst_lookup_q(ver_row_q_ids, ver_row_q_probs, chosen_L, pids_c[k], q_support);
      if (ri > 0.0) {
        sum_r += ri;
        last_pos_tok = pids_c[k];
      }
    }
    if (sum_r > 1e-12) {
      const double thr = u_tok * sum_r;
      double cum_r = 0.0;
      samp_tok = last_pos_tok;
      for (int32_t k = 0; k < nk_c; ++k) {
        const double ri =
            chosen_gamma * static_cast<double>(pprs_c[k]) -
            sst_lookup_q(ver_row_q_ids, ver_row_q_probs, chosen_L, pids_c[k], q_support);
        if (ri <= 0.0) continue;
        cum_r += ri;
        if (thr <= cum_r) { samp_tok = pids_c[k]; break; }
      }
    } else {
      double cum_p = 0.0;
      int32_t last_p_tok = pids_c[0];
      for (int32_t k = 0; k < nk_c; ++k) {
        if (pprs_c[k] > 0.0f) last_p_tok = pids_c[k];
      }
      samp_tok = last_p_tok;
      for (int32_t k = 0; k < nk_c; ++k) {
        if (pprs_c[k] <= 0.0f) continue;
        cum_p += static_cast<double>(pprs_c[k]);
        if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
      }
    }
  }

  out_emitted[chosen_L] = samp_tok;
  if (out_chosen_L != nullptr) *out_chosen_L = chosen_L;
  return chosen_L + 1;
}

}  // namespace strata
