// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// NeuTR-Strata Wave 11 Hyperdrive:
//   KL-Budget Lenient Speculative Verify (`SpecDec++` / Judge-Spec) &
//   `K=15` Trust-Burst On-Device Speculation Primitives (NVIDIA GB10 sm_121a)
// =============================================================================
// Design contracts:
//   - 100% CUDA 13.0 Graph / Conditional-WHILE capture safe:
//       * Zero host syncs, zero dynamic allocations, 100% device-resident POD state.
//   - Strictly 0.0 KL bit-exact identity when `lenient_eps == 0.0f` OR when
//     hard kill-switch `STRATA_NO_HYPERDRIVE=1` is set.
//   - Zero extra DRAM reads for full-vocab probability calibration:
//       * Single-pass online Milakov-Gimelshein safe-softmax `(max_l, argmax, sum_exp)`
//         over vectorized `float4` `__ldg` loads (`V = 248,320`), matching FP64
//         `log_z` to `< 1e-5` with zero `LDGSTS` (guaranteed `odd_UR_LDGSTS == 0`).
//   - Certified per-token log-odds KL bound + probability floor + streak anchor
//     + Wave 12 (#5a) Entropy-Gated Certainty Ceiling & High-Entropy Relaxation:
//       * Exact argmax (`d == argmax`) ALWAYS accepted (resets streak).
//       * When `lenient_eps <= 0.0f`: 100% strictly lossless bypass (0.0 KL).
//       * High-certainty guard (`lenient_p_top1_ceil > 0` and `p_top1 >= ceil`):
//         enforces exact target argmax (protects factual/JSON/code tokens).
//       * High-entropy band (`lenient_hi_ent_p_top1 > 0` and `p_top1 < thresh`):
//         applies relaxed `lenient_hi_ent_pfloor` & optional `lenient_hi_ent_eps`.
//       * Mid-entropy band: applies base `(lenient_eps, lenient_pfloor)` with `max_streak`.
//   - Supports BOTH:
//       * Single-slot (`B = 1`) `StrataSpecDevLoop` including 2/3/4-branch Sequoia
//         trees (a lenient match on a main node, alt root, or alt child continues
//         down that node's children while preserving exact `max_streak` bounds!).
//       * Batched (`B = 2..32`) `BatchSpecDevLoop` with independent per-slot
//         `streak[64]` state and atomic device telemetry for `/health`.
//   - On-device `K=15` Trust-Burst evaluator (`k_hd_eval_trust_burst` + CUDA 13.0
//     conditional variant `k_hd_eval_trust_burst_cond`) inspecting DFlash2 draft
//     probabilities with zero host sync.
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

#include "../common/strata_env.h"

namespace strata {
namespace hyperdrive {

static constexpr int32_t kHdMaxSlots   = 64;   // matches BatchSpecDevLoop / kMaxBatchSlots
static constexpr int32_t kHdMaxBlock   = 16;   // matches kDf2MaxBlock (K <= 15, S <= 16)
static constexpr int32_t kHdMaxSplitV  = 64;   // fits inside engine's kFusedLmCtas = 192
static constexpr int32_t kHdMinBurstK  = 7;
static constexpr int32_t kHdMaxBurstK  = 15;

// Qwen4 / Qwen3.8 special token IDs & logit mask bit flags (bit-identical to strata_token_select.cuh)
static constexpr int32_t kHdTokEosEndOfText      = 248044;
static constexpr int32_t kHdTokImStart           = 248045;
static constexpr int32_t kHdTokImEnd             = 248046;
static constexpr int32_t kHdTokThinkClose        = 248069;
static constexpr int32_t kHdMaskBitThinkClose    = 1 << 0;
static constexpr int32_t kHdMaskBitEos           = 1 << 1;
static constexpr int32_t kHdMaskBitCloseBias     = 1 << 2;
static constexpr int32_t kHdMaskBitControlToks   = 1 << 3;
static constexpr int32_t kHdMaskBitBanInThink    = 1 << 4;
static constexpr int32_t kHdMaskBitGrammarBitmap = 1 << 5;

// =============================================================================
// 1. Host Config & Preset Resolver (`HyperdriveSpecConfig`)
// =============================================================================

enum HyperdriveSpecPreset : int32_t {
  kPresetLossless     = 0,
  kPresetWarp         = 1,
  kPresetSuperluminal = 2,
  kPresetSingularity  = 3,
  kPresetCustom       = 4,
};

/// 48-byte trivially-copyable POD config (safe inside CUDA graph control structs & kernel args).
struct alignas(8) HyperdriveSpecConfig {
  float   lenient_eps;            // STRATA_SPEC_LENIENT_EPS (default 0.0f = strictly lossless 0.0 KL)
  float   lenient_pfloor;         // STRATA_SPEC_LENIENT_PFLOOR (default 0.15f)
  int32_t lenient_max_streak;     // STRATA_SPEC_LENIENT_STREAK (default 0 = unlimited)
  float   trust_burst_p;          // STRATA_TRUST_BURST_P (default 0.0f = OFF)
  int32_t trust_burst_k;          // STRATA_TRUST_BURST_K (default 15, clamped 7..15)
  int32_t preset_id;              // HyperdriveSpecPreset
  int32_t kill_switched;          // 1 if STRATA_NO_HYPERDRIVE=1 forced strictly lossless
  int32_t reserved;
  // [Wave 12 / #5a] Entropy-Gated Lenient Acceptance (all default 0.0f = exact Wave 11 behavior):
  float   lenient_p_top1_ceil;    // STRATA_SPEC_LENIENT_PTOP1_CEIL (e.g. 0.85f; >= ceil => force exact argmax)
  float   lenient_hi_ent_p_top1;  // STRATA_SPEC_LENIENT_HIENT_PTOP1 (e.g. 0.60f; < thresh => high-entropy band)
  float   lenient_hi_ent_pfloor;  // STRATA_SPEC_LENIENT_HIENT_PFLOOR (e.g. 0.06f; relaxed p_floor in hi-ent band)
  float   lenient_hi_ent_eps;     // STRATA_SPEC_LENIENT_HIENT_EPS (e.g. 1.10f; 0.0f reuses lenient_eps)

  __host__ __device__ __forceinline__ bool is_lenient_active() const {
    return (kill_switched == 0) && (lenient_eps > 0.0f);
  }

  __host__ __device__ __forceinline__ bool is_entropy_gated() const {
    return is_lenient_active() &&
           (lenient_p_top1_ceil > 0.0f || lenient_hi_ent_p_top1 > 0.0f);
  }

  __host__ __device__ __forceinline__ bool is_trust_burst_active() const {
    return (kill_switched == 0) && (trust_burst_p > 0.0f) && (trust_burst_k > kHdMinBurstK);
  }

  __host__ __device__ __forceinline__ bool is_strictly_lossless() const {
    return !is_lenient_active();
  }

  static inline HyperdriveSpecConfig from_env();
};
static_assert(sizeof(HyperdriveSpecConfig) == 48, "HyperdriveSpecConfig must be 48 bytes");
static_assert(std::is_trivially_copyable<HyperdriveSpecConfig>::value,
              "HyperdriveSpecConfig must be trivially copyable POD");

inline const char* hyperdrive_preset_name(int32_t preset_id) {
  switch (preset_id) {
    case kPresetLossless:     return "lossless";
    case kPresetWarp:         return "warp";
    case kPresetSuperluminal: return "superluminal";
    case kPresetSingularity:  return "singularity";
    case kPresetCustom:       return "custom";
    default:                  return "lossless";
  }
}

inline HyperdriveSpecConfig make_lossless_spec_config() {
  HyperdriveSpecConfig c{};
  c.lenient_eps            = 0.0f;
  c.lenient_pfloor         = 0.15f;
  c.lenient_max_streak     = 0;
  c.trust_burst_p          = 0.0f;
  c.trust_burst_k          = kHdMaxBurstK;
  c.preset_id              = kPresetLossless;
  c.kill_switched          = 0;
  c.reserved               = 0;
  c.lenient_p_top1_ceil    = 0.0f;
  c.lenient_hi_ent_p_top1  = 0.0f;
  c.lenient_hi_ent_pfloor  = 0.0f;
  c.lenient_hi_ent_eps     = 0.0f;
  return c;
}

inline bool hd_str_ieq(const char* a, const char* b) {
  if (!a || !b) return false;
  while (*a && *b) {
    const unsigned char ca = static_cast<unsigned char>(*a++);
    const unsigned char cb = static_cast<unsigned char>(*b++);
    if (std::tolower(ca) != std::tolower(cb)) return false;
  }
  return (*a == '\0' && *b == '\0');
}

inline bool hd_kill_switch_active() {
  return strata_env_int("STRATA_NO_HYPERDRIVE", 0, INT32_MIN, INT32_MAX) != 0;
}

inline HyperdriveSpecConfig hd_sanitize_config(HyperdriveSpecConfig c) {
  if (!std::isfinite(c.lenient_eps) || c.lenient_eps < 0.0f) c.lenient_eps = 0.0f;
  if (!std::isfinite(c.lenient_pfloor) || c.lenient_pfloor < 0.0f) c.lenient_pfloor = 0.0f;
  if (c.lenient_pfloor > 1.0f) c.lenient_pfloor = 1.0f;
  if (c.lenient_max_streak < 0) c.lenient_max_streak = 0;
  if (!std::isfinite(c.trust_burst_p) || c.trust_burst_p < 0.0f) c.trust_burst_p = 0.0f;
  if (c.trust_burst_p > 1.0f) c.trust_burst_p = 1.0f;
  if (c.trust_burst_k < kHdMinBurstK) c.trust_burst_k = kHdMinBurstK;
  if (c.trust_burst_k > kHdMaxBurstK) c.trust_burst_k = kHdMaxBurstK;
  if (!std::isfinite(c.lenient_p_top1_ceil) || c.lenient_p_top1_ceil < 0.0f) c.lenient_p_top1_ceil = 0.0f;
  if (c.lenient_p_top1_ceil > 1.0f) c.lenient_p_top1_ceil = 1.0f;
  if (!std::isfinite(c.lenient_hi_ent_p_top1) || c.lenient_hi_ent_p_top1 < 0.0f) c.lenient_hi_ent_p_top1 = 0.0f;
  if (c.lenient_hi_ent_p_top1 > 1.0f) c.lenient_hi_ent_p_top1 = 1.0f;
  if (!std::isfinite(c.lenient_hi_ent_pfloor) || c.lenient_hi_ent_pfloor < 0.0f) c.lenient_hi_ent_pfloor = 0.0f;
  if (c.lenient_hi_ent_pfloor > 1.0f) c.lenient_hi_ent_pfloor = 1.0f;
  if (!std::isfinite(c.lenient_hi_ent_eps) || c.lenient_hi_ent_eps < 0.0f) c.lenient_hi_ent_eps = 0.0f;
  return c;
}

/// Pure preset table (ignores environment variables; useful for unit tests / introspection).
inline HyperdriveSpecConfig resolve_hyperdrive_spec_preset_pure(const char* preset) {
  HyperdriveSpecConfig c = make_lossless_spec_config();
  if (!preset || !preset[0] || hd_str_ieq(preset, "lossless") ||
      hd_str_ieq(preset, "exact") || hd_str_ieq(preset, "off")) {
    c.preset_id = kPresetLossless;
  } else if (hd_str_ieq(preset, "warp")) {
    c.lenient_eps        = 0.35f;
    c.lenient_pfloor     = 0.22f;
    c.lenient_max_streak = 2;
    c.trust_burst_p      = 0.97f;
    c.trust_burst_k      = 15;
    c.preset_id          = kPresetWarp;
  } else if (hd_str_ieq(preset, "superluminal")) {
    c.lenient_eps        = 0.85f;
    c.lenient_pfloor     = 0.12f;
    c.lenient_max_streak = 4;
    c.trust_burst_p      = 0.93f;
    c.trust_burst_k      = 15;
    c.preset_id          = kPresetSuperluminal;
  } else if (hd_str_ieq(preset, "singularity")) {
    c.lenient_eps        = 1.60f;
    c.lenient_pfloor     = 0.05f;
    c.lenient_max_streak = 0;
    c.trust_burst_p      = 0.86f;
    c.trust_burst_k      = 15;
    c.preset_id          = kPresetSingularity;
  }
  return hd_sanitize_config(c);
}

/// Resolves a named preset (`lossless`, `warp`, `superluminal`, `singularity`),
/// applies explicit env-var overrides (`STRATA_SPEC_LENIENT_*`, `STRATA_TRUST_BURST_*`),
/// and enforces the hard kill-switch `STRATA_NO_HYPERDRIVE=1`.
inline HyperdriveSpecConfig resolve_hyperdrive_spec_preset(
    const char* preset, bool apply_env_overrides = true) {
  HyperdriveSpecConfig c = resolve_hyperdrive_spec_preset_pure(preset);
  if (!apply_env_overrides) return c;

  if (hd_kill_switch_active()) {
    c = make_lossless_spec_config();
    c.kill_switched = 1;
    return c;
  }

  bool any_override = false;
  constexpr float kMaxF = std::numeric_limits<float>::max();
  if (strata_env_str("STRATA_SPEC_LENIENT_EPS", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_EPS", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_EPS", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_eps = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_PFLOOR", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_PFLOOR", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_PFLOOR", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_pfloor = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_STREAK", nullptr) != nullptr) {
    const int32_t v0 = strata_env_int("STRATA_SPEC_LENIENT_STREAK", 0, INT32_MIN, INT32_MAX);
    const int32_t v1 = strata_env_int("STRATA_SPEC_LENIENT_STREAK", 1, INT32_MIN, INT32_MAX);
    if (v0 == v1) { c.lenient_max_streak = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_PTOP1_CEIL", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_PTOP1_CEIL", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_PTOP1_CEIL", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_p_top1_ceil = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_HIENT_PTOP1", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_PTOP1", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_PTOP1", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_hi_ent_p_top1 = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_HIENT_PFLOOR", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_PFLOOR", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_PFLOOR", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_hi_ent_pfloor = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_SPEC_LENIENT_HIENT_EPS", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_EPS", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_SPEC_LENIENT_HIENT_EPS", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.lenient_hi_ent_eps = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_TRUST_BURST_P", nullptr) != nullptr) {
    const float v0 = strata_env_float("STRATA_TRUST_BURST_P", 0.0f, -kMaxF, kMaxF);
    const float v1 = strata_env_float("STRATA_TRUST_BURST_P", 1.0f, -kMaxF, kMaxF);
    if (v0 == v1) { c.trust_burst_p = v0; any_override = true; }
  }
  if (strata_env_str("STRATA_TRUST_BURST_K", nullptr) != nullptr) {
    const int32_t v0 = strata_env_int("STRATA_TRUST_BURST_K", 0, INT32_MIN, INT32_MAX);
    const int32_t v1 = strata_env_int("STRATA_TRUST_BURST_K", 1, INT32_MIN, INT32_MAX);
    if (v0 == v1) { c.trust_burst_k = v0; any_override = true; }
  }
  c = hd_sanitize_config(c);
  if (any_override && !hd_kill_switch_active() && c.preset_id == kPresetLossless &&
      (c.lenient_eps > 0.0f || c.trust_burst_p > 0.0f)) {
    c.preset_id = kPresetCustom;
  }
  return c;
}

/// Convenience resolver reading `STRATA_HYPERDRIVE_PRESET` + explicit env overrides + kill-switch.
inline HyperdriveSpecConfig resolve_hyperdrive_spec_config_from_env() {
  const char* preset = strata_env_str("STRATA_HYPERDRIVE_PRESET", nullptr);
  return resolve_hyperdrive_spec_preset(preset, true);
}

inline HyperdriveSpecConfig HyperdriveSpecConfig::from_env() {
  return resolve_hyperdrive_spec_config_from_env();
}

// =============================================================================
// 2. Device-Resident Telemetry & Per-Slot Streak State PODs
// =============================================================================

/// 64-byte cache-line-aligned device telemetry POD for live `/health` reporting.
struct alignas(64) HyperdriveSpecTelemetry {
  uint64_t exact_accepts;
  uint64_t lenient_accepts;
  uint64_t rejects;
  uint64_t trust_bursts;
  double   sum_lenient_nll;
  uint64_t hi_ent_lenient_accepts;  // [Wave 12 / #5a] subset of lenient_accepts with p_top1 < hi_ent_p_top1
  uint64_t certain_exact_blocks;    // [Wave 12 / #5a] subset of rejects blocked by p_top1 >= p_top1_ceil
  uint64_t reserved[1];

  __host__ __device__ __forceinline__ uint64_t total_decisions() const {
    return exact_accepts + lenient_accepts + rejects;
  }

  __host__ __device__ __forceinline__ double mean_lenient_nll() const {
    return (lenient_accepts > 0ULL)
               ? (sum_lenient_nll / static_cast<double>(lenient_accepts))
               : 0.0;
  }

  __host__ __device__ __forceinline__ double mean_nll_per_accepted() const {
    const uint64_t acc = exact_accepts + lenient_accepts;
    return (acc > 0ULL) ? (sum_lenient_nll / static_cast<double>(acc)) : 0.0;
  }
};
static_assert(sizeof(HyperdriveSpecTelemetry) == 64, "HyperdriveSpecTelemetry must be 64 bytes");
static_assert(std::is_trivially_copyable<HyperdriveSpecTelemetry>::value,
              "HyperdriveSpecTelemetry must be trivially copyable POD");
static_assert(sizeof(unsigned long long) == sizeof(uint64_t),
              "atomicAdd unsigned long long must match uint64_t width");

// Decision telemetry flag bits returned by `hd_eval_lenient_accept` / `hd_eval_greedy_or_lenient`.
static constexpr uint32_t kHdDecisionFlagHiEntAccept  = 1u << 0;
static constexpr uint32_t kHdDecisionFlagCertainBlock = 1u << 1;

/// Per-slot device-resident streak & trust-burst state (fixed POD, CUDA-graph safe).
struct alignas(64) HyperdriveStreakState {
  int32_t streak[kHdMaxSlots];             // per-slot consecutive lenient accept count
  int32_t trigger_k15_burst[kHdMaxSlots];  // per-slot K=15 trust-burst trigger flag
  int32_t active_k[kHdMaxSlots];           // per-slot active draft depth (base_k or trust_burst_k)
  int32_t reserved[kHdMaxSlots];           // alignment & future expansion (1024 bytes total)
};
static_assert(std::is_trivially_copyable<HyperdriveStreakState>::value,
              "HyperdriveStreakState must be trivially copyable POD");

/// Optional standalone logit-mask parameter struct with field names matching `strata::SlotSpecParams`.
struct HdSlotMaskParams {
  int32_t think_mask_flags;
  float   think_close_bias;
  int32_t ban_tok_id;
  int32_t grammar_row_base;
};

/// Tree alt-branch descriptor matching `SpecDevLoopCtl` 4-branch Sequoia layout (main + alt0 + alt1 + alt2).
struct HdTreeBranchDesc {
  int32_t tas;      // start row in verify batch (0 => inactive)
  int32_t tap;      // parent step index on main trunk (0..k_eff-1)
  int32_t ak;       // branch length in {0, 1, 2, 3}
  int32_t toks[4];  // branch token sequence [0..ak-1]
};

/// Commit output POD for single-slot & batched verification kernels.
struct HdCommitResult {
  int32_t m_acc;          // total tokens emitted (1..16)
  int32_t alt_won;        // 1 if a Sequoia alt branch won, else 0
  int32_t win_branch;     // -1 (main), or 0/1/2 (alt0/alt1/alt2)
  int32_t win_tas;        // start row of winning alt branch
  int32_t win_tap;        // tap index of winning alt branch
  int32_t n_exact;        // exact draft accepts this round
  int32_t n_lenient;      // lenient draft accepts this round
  int32_t n_reject;       // draft rejections this round
  int32_t emitted[kHdMaxBlock];
};

// =============================================================================
// 3. Device Helpers: Masking, Online Safe-Softmax, Lenient Accept & Telemetry
// =============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(STRATA_HIP_AMD)

__device__ __forceinline__ float hd_apply_logit_mask(
    int32_t tok_id, float lv, int32_t flags, float close_bias,
    int32_t ban_tok_id = -1,
    const uint32_t* row_bitmap = nullptr,
    int32_t vocab_size = 0) {
  if (flags != 0) {
    if ((flags & kHdMaskBitCloseBias) && tok_id == kHdTokThinkClose) {
      lv += close_bias;
    }
    if ((flags & kHdMaskBitThinkClose) && tok_id == kHdTokThinkClose) return -1e30f;
    if ((flags & kHdMaskBitEos) && (tok_id == kHdTokEosEndOfText || tok_id == kHdTokImEnd)) return -1e30f;
    if ((flags & kHdMaskBitControlToks) && (tok_id == kHdTokImStart || tok_id >= 248077)) return -1e30f;
    if ((flags & kHdMaskBitBanInThink) && ban_tok_id >= 0 && tok_id == ban_tok_id) return -1e30f;
    if ((flags & kHdMaskBitGrammarBitmap) && row_bitmap != nullptr && tok_id >= 0 &&
        (vocab_size <= 0 || tok_id < vocab_size)) {
      const uint32_t w = __ldg(row_bitmap + (tok_id >> 5));
      if (((w >> (tok_id & 31)) & 1u) == 0u) return -1e30f;
    }
  }
  return lv;
}

__device__ __forceinline__ void hd_telemetry_record_accept(
    HyperdriveSpecTelemetry* tel, int32_t status, float delta_nll, uint32_t decision_flags = 0u) {
  if (tel == nullptr) return;
  if (status == 1) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&tel->exact_accepts), 1ULL);
  } else if (status == 2) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&tel->lenient_accepts), 1ULL);
    atomicAdd(&tel->sum_lenient_nll, static_cast<double>(delta_nll));
    if ((decision_flags & kHdDecisionFlagHiEntAccept) != 0u) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&tel->hi_ent_lenient_accepts), 1ULL);
    }
  } else {
    atomicAdd(reinterpret_cast<unsigned long long*>(&tel->rejects), 1ULL);
    if ((decision_flags & kHdDecisionFlagCertainBlock) != 0u) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&tel->certain_exact_blocks), 1ULL);
    }
  }
}

__device__ __forceinline__ void hd_telemetry_record_trust_burst(
    HyperdriveSpecTelemetry* tel, uint64_t count = 1ULL) {
  if (tel == nullptr || count == 0ULL) return;
  atomicAdd(reinterpret_cast<unsigned long long*>(&tel->trust_bursts),
            static_cast<unsigned long long>(count));
}

/// Exact Milakov-Gimelshein online safe-softmax associative merge with smallest-ID argmax tie-break.
__device__ __forceinline__ void hd_online_lse_merge(
    float& m_a, int32_t& i_a, float& s_a,
    float m_b, int32_t i_b, float s_b) {
  if (s_b <= 0.0f) return;
  if (s_a <= 0.0f) {
    m_a = m_b;
    i_a = i_b;
    s_a = s_b;
    return;
  }
  if (m_b > m_a) {
    s_a = s_a * __expf(m_a - m_b) + s_b;
    m_a = m_b;
    i_a = i_b;
  } else {
    if (m_b == m_a && i_b < i_a) i_a = i_b;
    s_a = s_a + s_b * __expf(m_b - m_a);
  }
}

/// Partial reduction output for one Split-V slice (or full row when `n_splits == 1`).
struct HdPass1Partial {
  float   max_l;
  int32_t argmax;
  float   sum_exp;
  float   ne_max_l;
  int32_t ne_argmax;
};

/// Single-pass 256-thread block helper computing `(max_logit, argmax_id, sum_exp)`
/// AND `(ne_max_logit, ne_argmax_id)` over `row[v4_beg*4 .. v4_end*4)` (+ optional tail)
/// with ZERO extra DRAM reads and ZERO `LDGSTS` instructions (coalesced `float4` `__ldg` only).
/// Caller MUST invoke with a 256-thread block (`blockDim.x == 256`).
__device__ __forceinline__ void hd_verify_pass1_splitv_logsumexp(
    const float*    __restrict__ row,
    int32_t         V,
    int32_t         v4_beg,
    int32_t         v4_end,
    bool            is_last_split,
    int32_t         mask_flags,
    float           close_bias,
    int32_t         ban_tok_id,
    const uint32_t* __restrict__ row_bmp,
    HdPass1Partial& out_partial) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  float   bv  = -1e30f;
  int32_t bi  = 0;
  float   bs  = 0.0f;
  float   bvn = -1e30f;
  int32_t bin = 0;

  const int v4_tot = V >> 2;
  const float4* row4 = reinterpret_cast<const float4*>(row);

  if (mask_flags == 0) {
    // Fast unmasked vectorized streaming pass:
    //   - 1 float4 (16B) LDG.E.128 per iteration
    //   - 1 max-comparison branch per 4 elements (v0 strictly increasing -> exact smallest-ID tie-break!)
    //   - EOS IDs {248044, 248046} occupy ONLY v0 == 248044 (1 of 62,080 float4s)!
    for (int i4 = v4_beg + tid; i4 < v4_end; i4 += 256) {
      const float4 q = __ldg(row4 + i4);
      const int v0 = i4 << 2;
      float   m4   = q.x;
      int32_t id4  = v0;
      if (q.y > m4) { m4 = q.y; id4 = v0 + 1; }
      if (q.z > m4) { m4 = q.z; id4 = v0 + 2; }
      if (q.w > m4) { m4 = q.w; id4 = v0 + 3; }

      if (m4 > -1e29f) {
        if (bs <= 0.0f) {
          bv = m4;
          bi = id4;
          bs = __expf(q.x - bv) + __expf(q.y - bv) + __expf(q.z - bv) + __expf(q.w - bv);
        } else {
          if (m4 > bv) {
            bs *= __expf(bv - m4);
            bv = m4;
            bi = id4;
          }
          bs += __expf(q.x - bv) + __expf(q.y - bv) + __expf(q.z - bv) + __expf(q.w - bv);
        }
        if (v0 != kHdTokEosEndOfText) {
          if (m4 > bvn) { bvn = m4; bin = id4; }
        } else {
          // Only lanes j=1 (248045) and j=3 (248047) are non-EOS in this float4
          if (q.y > bvn || (q.y == bvn && (v0 + 1) < bin)) { bvn = q.y; bin = v0 + 1; }
          if (q.w > bvn || (q.w == bvn && (v0 + 3) < bin)) { bvn = q.w; bin = v0 + 3; }
        }
      }
    }
    if (is_last_split) {
      for (int v = (v4_tot << 2) + tid; v < V; v += 256) {
        const float lv = __ldg(row + v);
        if (lv > -1e29f) {
          if (bs <= 0.0f) {
            bv = lv; bi = v; bs = 1.0f;
          } else if (lv > bv) {
            bs = bs * __expf(bv - lv) + 1.0f;
            bv = lv; bi = v;
          } else {
            bs += __expf(lv - bv);
          }
          if (v != kHdTokEosEndOfText && v != kHdTokImEnd) {
            if (lv > bvn) { bvn = lv; bin = v; }
          }
        }
      }
    }
  } else {
    // Masked pass (ThinkGuard / EOS / control / ban_in_think / grammar bitmap)
    for (int i4 = v4_beg + tid; i4 < v4_end; i4 += 256) {
      const float4 q = __ldg(row4 + i4);
      const int v0 = i4 << 2;
      const float vals[4] = {q.x, q.y, q.z, q.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int v = v0 + j;
        const float lv = hd_apply_logit_mask(v, vals[j], mask_flags, close_bias, ban_tok_id, row_bmp, V);
        if (lv > -1e29f) {
          if (bs <= 0.0f) {
            bv = lv; bi = v; bs = 1.0f;
          } else if (lv > bv) {
            bs = bs * __expf(bv - lv) + 1.0f;
            bv = lv; bi = v;
          } else {
            bs += __expf(lv - bv);
          }
          if (v != kHdTokEosEndOfText && v != kHdTokImEnd) {
            if (lv > bvn) { bvn = lv; bin = v; }
          }
        }
      }
    }
    if (is_last_split) {
      for (int v = (v4_tot << 2) + tid; v < V; v += 256) {
        const float lv = hd_apply_logit_mask(v, __ldg(row + v), mask_flags, close_bias, ban_tok_id, row_bmp, V);
        if (lv > -1e29f) {
          if (bs <= 0.0f) {
            bv = lv; bi = v; bs = 1.0f;
          } else if (lv > bv) {
            bs = bs * __expf(bv - lv) + 1.0f;
            bv = lv; bi = v;
          } else {
            bs += __expf(lv - bv);
          }
          if (v != kHdTokEosEndOfText && v != kHdTokImEnd) {
            if (lv > bvn) { bvn = lv; bin = v; }
          }
        }
      }
    }
  }

  // Intra-warp Milakov-Gimelshein safe-softmax + non-EOS tree reduction
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov  = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const int32_t oi  = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    const float   os  = __shfl_down_sync(0xFFFFFFFFu, bs, off);
    hd_online_lse_merge(bv, bi, bs, ov, oi, os);

    const float   ovn = __shfl_down_sync(0xFFFFFFFFu, bvn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, bin, off);
    if (ovn > bvn || (ovn == bvn && oin < bin)) { bvn = ovn; bin = oin; }
  }

  // Cross-warp reduction across 8 warps (160 B SMEM total)
  __shared__ float   swv[8];
  __shared__ int32_t swi[8];
  __shared__ float   sws[8];
  __shared__ float   swvn[8];
  __shared__ int32_t swin[8];
  if (lane == 0) {
    swv[wid]  = bv;
    swi[wid]  = bi;
    sws[wid]  = bs;
    swvn[wid] = bvn;
    swin[wid] = bin;
  }
  __syncthreads();

  if (wid == 0) {
    float   rv  = (lane < 8) ? swv[lane]  : -1e30f;
    int32_t ri  = (lane < 8) ? swi[lane]  : 0;
    float   rs  = (lane < 8) ? sws[lane]  : 0.0f;
    float   rvn = (lane < 8) ? swvn[lane] : -1e30f;
    int32_t rin = (lane < 8) ? swin[lane] : 0;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float   ov  = __shfl_down_sync(0xFFFFFFFFu, rv, off);
      const int32_t oi  = __shfl_down_sync(0xFFFFFFFFu, ri, off);
      const float   os  = __shfl_down_sync(0xFFFFFFFFu, rs, off);
      hd_online_lse_merge(rv, ri, rs, ov, oi, os);

      const float   ovn = __shfl_down_sync(0xFFFFFFFFu, rvn, off);
      const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, rin, off);
      if (ovn > rvn || (ovn == rvn && oin < rin)) { rvn = ovn; rin = oin; }
    }
    if (lane == 0) {
      out_partial.max_l     = rv;
      out_partial.argmax    = ri;
      out_partial.sum_exp   = rs;
      out_partial.ne_max_l  = rvn;
      out_partial.ne_argmax = (rvn > -1e29f) ? rin : ri;
    }
  }
}

#endif  // __CUDACC__

/// Entropy-gated KL-budget lenient acceptance decision helper (Wave 12 / #5a).
/// Returns:
///   1 = exact accept (`draft_id == argmax_id`, resets `cur_streak = 0`, `out_delta_nll = 0.0f`)
///   2 = lenient accept (`eps_kl > 0`, within streak cap & entropy-band `(eff_eps, eff_pfloor)`)
///   0 = reject (resets `cur_streak = 0`, `out_delta_nll = 0.0f`; caller emits exact `argmax_id`)
/// Guarantees 100% strictly lossless bypass whenever `eps_kl <= 0.0f`!
__host__ __device__ __forceinline__ int32_t hd_eval_lenient_accept(
    int32_t draft_id,
    int32_t argmax_id,
    float max_logit,
    float draft_logit,
    float log_z,
    float eps_kl,
    float p_floor,
    int32_t max_streak,
    float p_top1_ceil,
    float hi_ent_p_top1,
    float hi_ent_pfloor,
    float hi_ent_eps,
    int32_t& cur_streak,
    float& out_delta_nll,
    uint32_t* out_flags = nullptr) {
  if (out_flags != nullptr) *out_flags = 0u;
  if (draft_id < 0) {
    cur_streak = 0;
    out_delta_nll = 0.0f;
    return 0;
  }
  if (draft_id == argmax_id) {
    cur_streak = 0;
    out_delta_nll = 0.0f;
    return 1;
  }
  if (eps_kl > 0.0f && draft_logit > -1e29f &&
      (max_streak <= 0 || cur_streak < max_streak)) {
    float eff_eps    = eps_kl;
    float eff_pfloor = p_floor;
    uint32_t dflags  = 0u;
    if (p_top1_ceil > 0.0f || hi_ent_p_top1 > 0.0f) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
      const float p_top1 = __expf(max_logit - log_z);
#else
      const float p_top1 = std::exp(max_logit - log_z);
#endif
      // Band A: High-certainty guard enforces exact target argmax (factual/JSON/code safety).
      if (p_top1_ceil > 0.0f && p_top1 >= p_top1_ceil) {
        cur_streak = 0;
        out_delta_nll = 0.0f;
        if (out_flags != nullptr) *out_flags = kHdDecisionFlagCertainBlock;
        return 0;
      }
      // Band C: High-entropy relaxation applies looser (hi_ent_pfloor, hi_ent_eps).
      if (hi_ent_p_top1 > 0.0f && p_top1 < hi_ent_p_top1) {
        if (hi_ent_pfloor > 0.0f) eff_pfloor = hi_ent_pfloor;
        if (hi_ent_eps > 0.0f)    eff_eps    = hi_ent_eps;
        dflags = kHdDecisionFlagHiEntAccept;
      }
    }
    const float delta = fmaxf(0.0f, max_logit - draft_logit);
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const float p_d = __expf(draft_logit - log_z);
#else
    const float p_d = std::exp(draft_logit - log_z);
#endif
    if (delta <= eff_eps && p_d >= eff_pfloor) {
      cur_streak += 1;
      out_delta_nll = delta;
      if (out_flags != nullptr) *out_flags = dflags;
      return 2;
    }
  }
  cur_streak = 0;
  out_delta_nll = 0.0f;
  return 0;
}

/// Config-driven entropy-gated greedy-or-lenient decision wrapper (enforces `kill_switched`).
__host__ __device__ __forceinline__ int32_t hd_eval_greedy_or_lenient(
    int32_t draft_id,
    int32_t argmax_id,
    float max_logit,
    float draft_logit,
    float log_z,
    const HyperdriveSpecConfig& cfg,
    int32_t max_streak_override,
    int32_t& cur_streak,
    float& out_delta_nll,
    uint32_t* out_flags = nullptr) {
  const float eff_eps = (cfg.kill_switched == 0) ? cfg.lenient_eps : 0.0f;
  return hd_eval_lenient_accept(
      draft_id, argmax_id, max_logit, draft_logit, log_z,
      eff_eps, cfg.lenient_pfloor, max_streak_override,
      cfg.lenient_p_top1_ceil, cfg.lenient_hi_ent_p_top1,
      cfg.lenient_hi_ent_pfloor, cfg.lenient_hi_ent_eps,
      cur_streak, out_delta_nll, out_flags);
}

/// Legacy 10-arg KL-budget lenient acceptance helper (100% backward compatible with Wave 11 callers).
__host__ __device__ __forceinline__ int32_t hd_check_lenient_accept(
    int32_t draft_id,
    int32_t argmax_id,
    float max_logit,
    float draft_logit,
    float log_z,
    float eps_kl,
    float p_floor,
    int32_t max_streak,
    int32_t& cur_streak,
    float& out_delta_nll) {
  return hd_eval_lenient_accept(
      draft_id, argmax_id, max_logit, draft_logit, log_z,
      eps_kl, p_floor, max_streak,
      /*p_top1_ceil=*/0.0f, /*hi_ent_p_top1=*/0.0f,
      /*hi_ent_pfloor=*/0.0f, /*hi_ent_eps=*/0.0f,
      cur_streak, out_delta_nll, nullptr);
}

// =============================================================================
// 4. Split-V & Direct Full-Vocab Pass-1 Verification Kernels
// =============================================================================

#if defined(__CUDACC__) || defined(__HIPCC__) || defined(STRATA_HIP_AMD)

/// Adaptive GB10 Split-V partition selector (saturates 48 SMs for small M; direct 1-CTA/row for M > 24).
__host__ __device__ __forceinline__ int32_t hd_pick_split_v(int32_t M_eff, int32_t V) {
  if (M_eff <= 0 || V < 4096) return 1;
#ifdef STRATA_HIP_AMD
  if (M_eff == 1)  return 40;  // 40 CTAs -> 100% of gfx1151's 40 CUs
  if (M_eff == 2)  return 20;  // 40 CTAs
  if (M_eff <= 4)  return 10;  // 40 CTAs
  if (M_eff <= 8)  return 10;  // 80 CTAs (2 waves)
  if (M_eff <= 16) return 5;   // 80 CTAs
  if (M_eff <= 24) return 4;   // 96 CTAs
  return 1;
#else
  if (M_eff == 1)  return 48;  // 48 CTAs -> 100% of GB10's 48 SMs
  if (M_eff == 2)  return 24;  // 48 CTAs
  if (M_eff <= 4)  return 16;  // 64 CTAs
  if (M_eff <= 8)  return 12;  // 96 CTAs
  if (M_eff <= 16) return 8;   // 128 CTAs
  if (M_eff <= 24) return 4;   // 96 CTAs
  return 1;                    // M > 24: direct 1-CTA/row avoids reduce launch & partial DRAM writes
#endif
}

/// Stage 1 (Split-V): Grid `dim3(n_splits, M_eff)`, Block `256`.
/// Templated on `SlotParamsT` so `strata::SlotSpecParams` or `HdSlotMaskParams` can be passed directly.
template <typename SlotParamsT = HdSlotMaskParams>
__global__ __launch_bounds__(256)
void k_hd_verify_pass1_splitv_logsumexp(
    const float*       __restrict__ logits,          // [M_eff, V]
    int32_t            V,
    int32_t            M_eff,
    int32_t            S_uniform,
    int32_t            n_splits,                     // 1..kHdMaxSplitV
    const int32_t*     __restrict__ d_tok_bi,        // [M_eff] or nullptr
    const int32_t*     __restrict__ d_tok_s,         // [M_eff] or nullptr
    const SlotParamsT* __restrict__ slot_params,     // [B] or nullptr
    const uint32_t*    __restrict__ grammar_bitmaps, // [cap, words] or nullptr
    int32_t            grammar_bitmap_words,
    int32_t            grammar_bitmap_cap,
    float*             __restrict__ part_val,        // [M_eff, n_splits]
    int32_t*           __restrict__ part_idx,        // [M_eff, n_splits]
    float*             __restrict__ part_sum_exp,    // [M_eff, n_splits] (reuses engine d_flm_val2!)
    float*             __restrict__ part_ne_val,     // [M_eff, n_splits]
    int32_t*           __restrict__ part_ne_idx) {   // [M_eff, n_splits]
  const int sp_idx = static_cast<int>(blockIdx.x);
  const int m      = static_cast<int>(blockIdx.y);
  if (m >= M_eff || sp_idx >= n_splits) return;

  const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : ((S_uniform > 0) ? (m / S_uniform) : 0);
  if (b < 0) {
    if (threadIdx.x == 0) {
      const size_t o = static_cast<size_t>(m) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp_idx);
      part_val[o]     = -1e30f;
      part_idx[o]     = 0;
      part_sum_exp[o] = 0.0f;
      part_ne_val[o]  = -1e30f;
      part_ne_idx[o]  = -1;
    }
    return;
  }

  int32_t mask_flags = 0;
  float   close_bias = 0.0f;
  int32_t ban_tok_id = -1;
  const uint32_t* row_bmp = nullptr;
  if (slot_params != nullptr) {
    const int s = (d_tok_s != nullptr) ? d_tok_s[m] : ((S_uniform > 0) ? (m % S_uniform) : 0);
    const SlotParamsT sp = slot_params[b];
    mask_flags = sp.think_mask_flags;
    close_bias = sp.think_close_bias;
    ban_tok_id = sp.ban_tok_id;
    if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
      const int32_t br = sp.grammar_row_base + s;
      if (br >= 0 && br < grammar_bitmap_cap) {
        row_bmp = grammar_bitmaps + static_cast<size_t>(br) * static_cast<size_t>(grammar_bitmap_words);
      }
    }
  }

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
  const int v4_tot = V >> 2;
  const int chunk4 = (v4_tot + n_splits - 1) / n_splits;
  const int v4_beg = sp_idx * chunk4;
  const int v4_end = min(v4_tot, v4_beg + chunk4);

  HdPass1Partial part{};
  hd_verify_pass1_splitv_logsumexp(
      row, V, v4_beg, v4_end, (sp_idx == n_splits - 1),
      mask_flags, close_bias, ban_tok_id, row_bmp, part);

  if (threadIdx.x == 0) {
    const size_t o = static_cast<size_t>(m) * static_cast<size_t>(n_splits) + static_cast<size_t>(sp_idx);
    part_val[o]     = part.max_l;
    part_idx[o]     = part.argmax;
    part_sum_exp[o] = part.sum_exp;
    part_ne_val[o]  = part.ne_max_l;
    part_ne_idx[o]  = part.ne_argmax;
  }
}

/// Stage 2 (Split-V Reduce): Grid `M_eff`, Block `32` (1 warp, supports `n_splits <= 64`).
/// Produces exact `(out_max_l, out_argmax, out_log_z, out_noeos, out_draft_l)` and optional
/// `out_corr_tok` / stateless `out_accepted` (exact-or-lenient without streak cap).
template <typename SlotParamsT = HdSlotMaskParams>
__global__ __launch_bounds__(32)
void k_hd_verify_pass1_reduce_logsumexp(
    const float*       __restrict__ part_val,        // [M_eff, n_splits]
    const int32_t*     __restrict__ part_idx,        // [M_eff, n_splits]
    const float*       __restrict__ part_sum_exp,    // [M_eff, n_splits]
    const float*       __restrict__ part_ne_val,     // [M_eff, n_splits]
    const int32_t*     __restrict__ part_ne_idx,     // [M_eff, n_splits]
    int32_t            M_eff,
    int32_t            n_splits,
    const float*       __restrict__ logits,          // [M_eff, V] (only 1 scalar __ldg per row for draft_tok!)
    int32_t            V,
    int32_t            S_uniform,
    const int32_t*     __restrict__ d_tok_bi,        // [M_eff] or nullptr
    const int32_t*     __restrict__ d_tok_s,         // [M_eff] or nullptr
    const SlotParamsT* __restrict__ slot_params,     // [B] or nullptr
    const uint32_t*    __restrict__ grammar_bitmaps, // [cap, words] or nullptr
    int32_t            grammar_bitmap_words,
    int32_t            grammar_bitmap_cap,
    const int32_t*     __restrict__ row_draft_tok,   // [M_eff] or nullptr
    float*             __restrict__ out_max_l,       // [M_eff]
    int32_t*           __restrict__ out_argmax,      // [M_eff]
    float*             __restrict__ out_log_z,       // [M_eff]
    int32_t*           __restrict__ out_noeos,       // [M_eff] or nullptr
    float*             __restrict__ out_draft_l,     // [M_eff] or nullptr
    int32_t*           __restrict__ out_corr_tok = nullptr,   // [M_eff] or nullptr
    int32_t*           __restrict__ out_accepted = nullptr,   // [M_eff] or nullptr
    HyperdriveSpecConfig cfg = {}) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_eff) return;
  const int lane = static_cast<int>(threadIdx.x);

  const size_t base = static_cast<size_t>(m) * static_cast<size_t>(n_splits);
  float   v   = -1e30f;
  int32_t id  = 0;
  float   se  = 0.0f;
  float   vn  = -1e30f;
  int32_t idn = 0;

  for (int sp = lane; sp < n_splits; sp += 32) {
    hd_online_lse_merge(v, id, se, part_val[base + sp], part_idx[base + sp], part_sum_exp[base + sp]);
    const float   pvn = part_ne_val[base + sp];
    const int32_t pin = part_ne_idx[base + sp];
    if (pvn > vn || (pvn == vn && pin < idn)) { vn = pvn; idn = pin; }
  }

  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov  = __shfl_down_sync(0xFFFFFFFFu, v, off);
    const int32_t oi  = __shfl_down_sync(0xFFFFFFFFu, id, off);
    const float   os  = __shfl_down_sync(0xFFFFFFFFu, se, off);
    hd_online_lse_merge(v, id, se, ov, oi, os);

    const float   ovn = __shfl_down_sync(0xFFFFFFFFu, vn, off);
    const int32_t oin = __shfl_down_sync(0xFFFFFFFFu, idn, off);
    if (ovn > vn || (ovn == vn && oin < idn)) { vn = ovn; idn = oin; }
  }

  if (lane == 0) {
    const float log_z = (se > 0.0f) ? (v + logf(se)) : v;
    if (out_max_l)  out_max_l[m]  = v;
    if (out_argmax) out_argmax[m] = id;
    if (out_log_z)  out_log_z[m]  = log_z;
    if (out_noeos)  out_noeos[m]  = (vn > -1e29f) ? idn : id;
    if (out_corr_tok) out_corr_tok[m] = id;

    float dl = -1e30f;
    int32_t dt = -1;
    if (row_draft_tok != nullptr && logits != nullptr) {
      dt = row_draft_tok[m];
      if (dt >= 0 && dt < V) {
        const float raw_dl = __ldg(logits + static_cast<size_t>(m) * static_cast<size_t>(V) + static_cast<size_t>(dt));
        if (slot_params != nullptr) {
          const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : ((S_uniform > 0) ? (m / S_uniform) : 0);
          if (b >= 0) {
            const int s = (d_tok_s != nullptr) ? d_tok_s[m] : ((S_uniform > 0) ? (m % S_uniform) : 0);
            const SlotParamsT sp = slot_params[b];
            const uint32_t* row_bmp = nullptr;
            if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
              const int32_t br = sp.grammar_row_base + s;
              if (br >= 0 && br < grammar_bitmap_cap) {
                row_bmp = grammar_bitmaps + static_cast<size_t>(br) * static_cast<size_t>(grammar_bitmap_words);
              }
            }
            dl = hd_apply_logit_mask(dt, raw_dl, sp.think_mask_flags, sp.think_close_bias, sp.ban_tok_id, row_bmp, V);
          }
        } else {
          dl = raw_dl;
        }
      }
    }
    if (out_draft_l) out_draft_l[m] = dl;
    if (out_accepted) {
      int32_t dummy_streak = 0;
      float   dummy_nll    = 0.0f;
      const int32_t st = hd_eval_greedy_or_lenient(
          dt, id, v, dl, log_z, cfg, /*max_streak_override=*/0, dummy_streak, dummy_nll);
      out_accepted[m] = (st != 0) ? 1 : 0;
    }
  }
}

/// Direct 1-CTA/row single-pass kernel for large M (`M_eff > 24`, e.g., `B = 32, S = 8 -> M = 256`).
/// Zero partial DRAM traffic, zero Stage-2 launch overhead!
template <typename SlotParamsT = HdSlotMaskParams>
__global__ __launch_bounds__(256, 4)
void k_hd_verify_pass1_direct_logsumexp(
    const float*       __restrict__ logits,
    int32_t            V,
    int32_t            M_eff,
    int32_t            S_uniform,
    const int32_t*     __restrict__ d_tok_bi,
    const int32_t*     __restrict__ d_tok_s,
    const SlotParamsT* __restrict__ slot_params,
    const uint32_t*    __restrict__ grammar_bitmaps,
    int32_t            grammar_bitmap_words,
    int32_t            grammar_bitmap_cap,
    const int32_t*     __restrict__ row_draft_tok,
    float*             __restrict__ out_max_l,
    int32_t*           __restrict__ out_argmax,
    float*             __restrict__ out_log_z,
    int32_t*           __restrict__ out_noeos,
    float*             __restrict__ out_draft_l,
    int32_t*           __restrict__ out_corr_tok = nullptr,
    int32_t*           __restrict__ out_accepted = nullptr,
    HyperdriveSpecConfig cfg = {}) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_eff) return;

  const int b = (d_tok_bi != nullptr) ? d_tok_bi[m] : ((S_uniform > 0) ? (m / S_uniform) : 0);
  if (b < 0) {
    if (threadIdx.x == 0) {
      if (out_max_l)    out_max_l[m]    = -1e30f;
      if (out_argmax)   out_argmax[m]   = 0;
      if (out_log_z)    out_log_z[m]    = -1e30f;
      if (out_noeos)    out_noeos[m]    = -1;
      if (out_draft_l)  out_draft_l[m]  = -1e30f;
      if (out_corr_tok) out_corr_tok[m] = 0;
      if (out_accepted) out_accepted[m] = 0;
    }
    return;
  }

  int32_t mask_flags = 0;
  float   close_bias = 0.0f;
  int32_t ban_tok_id = -1;
  const uint32_t* row_bmp = nullptr;
  if (slot_params != nullptr) {
    const int s = (d_tok_s != nullptr) ? d_tok_s[m] : ((S_uniform > 0) ? (m % S_uniform) : 0);
    const SlotParamsT sp = slot_params[b];
    mask_flags = sp.think_mask_flags;
    close_bias = sp.think_close_bias;
    ban_tok_id = sp.ban_tok_id;
    if (grammar_bitmaps != nullptr && sp.grammar_row_base >= 0 && grammar_bitmap_words > 0) {
      const int32_t br = sp.grammar_row_base + s;
      if (br >= 0 && br < grammar_bitmap_cap) {
        row_bmp = grammar_bitmaps + static_cast<size_t>(br) * static_cast<size_t>(grammar_bitmap_words);
      }
    }
  }

  const float* row = logits + static_cast<size_t>(m) * static_cast<size_t>(V);
  HdPass1Partial part{};
  hd_verify_pass1_splitv_logsumexp(
      row, V, 0, (V >> 2), true,
      mask_flags, close_bias, ban_tok_id, row_bmp, part);

  if (threadIdx.x == 0) {
    const float log_z = (part.sum_exp > 0.0f) ? (part.max_l + logf(part.sum_exp)) : part.max_l;
    if (out_max_l)    out_max_l[m]    = part.max_l;
    if (out_argmax)   out_argmax[m]   = part.argmax;
    if (out_log_z)    out_log_z[m]    = log_z;
    if (out_noeos)    out_noeos[m]    = part.ne_argmax;
    if (out_corr_tok) out_corr_tok[m] = part.argmax;

    float dl = -1e30f;
    int32_t dt = -1;
    if (row_draft_tok != nullptr) {
      dt = row_draft_tok[m];
      if (dt >= 0 && dt < V) {
        dl = hd_apply_logit_mask(dt, __ldg(row + dt), mask_flags, close_bias, ban_tok_id, row_bmp, V);
      }
    }
    if (out_draft_l) out_draft_l[m] = dl;
    if (out_accepted) {
      int32_t dummy_streak = 0;
      float   dummy_nll    = 0.0f;
      const int32_t st = hd_eval_greedy_or_lenient(
          dt, part.argmax, part.max_l, dl, log_z, cfg, /*max_streak_override=*/0, dummy_streak, dummy_nll);
      out_accepted[m] = (st != 0) ? 1 : 0;
    }
  }
}

/// Unified host launcher (100% CUDA-Graph capture safe!).
/// Automatically selects Split-V (`M <= 24` when partial scratch is provided) or Direct (`M > 24`).
template <typename SlotParamsT = HdSlotMaskParams>
inline void launch_hd_verify_pass1(
    const float*       logits,
    int32_t            V,
    int32_t            M_eff,
    int32_t            S_uniform,
    const int32_t*     d_tok_bi,
    const int32_t*     d_tok_s,
    const SlotParamsT* slot_params,
    const uint32_t*    grammar_bitmaps,
    int32_t            grammar_bitmap_words,
    int32_t            grammar_bitmap_cap,
    const int32_t*     row_draft_tok,
    float*             part_val,      // [M_eff * n_splits] or nullptr -> forces Direct
    int32_t*           part_idx,
    float*             part_sum_exp,  // [M_eff * n_splits] (reuses engine d_flm_val2)
    float*             part_ne_val,
    int32_t*           part_ne_idx,
    float*             out_max_l,
    int32_t*           out_argmax,
    float*             out_log_z,
    int32_t*           out_noeos,
    float*             out_draft_l,
    int32_t*           out_corr_tok,
    int32_t*           out_accepted,
    const HyperdriveSpecConfig& cfg,
    cudaStream_t       stream,
    int32_t            force_n_splits = 0) {
  if (M_eff <= 0 || V <= 0) return;
  int32_t n_splits = (force_n_splits > 0) ? force_n_splits : hd_pick_split_v(M_eff, V);
  if (n_splits > kHdMaxSplitV) n_splits = kHdMaxSplitV;
  const bool can_split = (n_splits > 1 && part_val && part_idx && part_sum_exp && part_ne_val && part_ne_idx);
  if (can_split) {
    k_hd_verify_pass1_splitv_logsumexp<SlotParamsT>
        <<<dim3(static_cast<unsigned>(n_splits), static_cast<unsigned>(M_eff)), 256, 0, stream>>>(
            logits, V, M_eff, S_uniform, n_splits, d_tok_bi, d_tok_s, slot_params,
            grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            part_val, part_idx, part_sum_exp, part_ne_val, part_ne_idx);
    k_hd_verify_pass1_reduce_logsumexp<SlotParamsT>
        <<<static_cast<unsigned>(M_eff), 32, 0, stream>>>(
            part_val, part_idx, part_sum_exp, part_ne_val, part_ne_idx,
            M_eff, n_splits, logits, V, S_uniform, d_tok_bi, d_tok_s, slot_params,
            grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            row_draft_tok, out_max_l, out_argmax, out_log_z, out_noeos, out_draft_l,
            out_corr_tok, out_accepted, cfg);
  } else {
    k_hd_verify_pass1_direct_logsumexp<SlotParamsT>
        <<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
            logits, V, M_eff, S_uniform, d_tok_bi, d_tok_s, slot_params,
            grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            row_draft_tok, out_max_l, out_argmax, out_log_z, out_noeos, out_draft_l,
            out_corr_tok, out_accepted, cfg);
  }
}

// =============================================================================
// 5. Single-Slot Sequoia Tree (2/3/4-Branch) & Batched (B=2..32) Commit Helpers
// =============================================================================

/// Single-slot sequential verify-and-commit helper supporting BOTH linear chains
/// (`k_eff = 0..15`) AND 2/3/4-branch Sequoia trees (`n_branches in 0..3`).
/// A lenient match on ANY tree node (main trunk, alt root, or alt child) continues
/// down that node's children while strictly respecting `max_streak` across all paths!
/// Exact matches ALWAYS take priority over lenient matches (both on trunk and siblings).
__device__ __forceinline__ void hd_verify_commit_single_tree(
    int32_t        k_eff,
    const int32_t* __restrict__ step_toks,       // [S] step_toks[1+j] = main draft j
    const float*   __restrict__ row_max_l,       // [S]
    const int32_t* __restrict__ row_argmax,      // [S]
    const float*   __restrict__ row_log_z,       // [S]
    const float*   __restrict__ row_draft_l,     // [S]
    const HdTreeBranchDesc* __restrict__ alts,   // [3] or nullptr
    int32_t        n_alts,                       // 0..3
    const float*   __restrict__ logits,          // [S, V] or nullptr (used only for alt root lenient lookup!)
    int32_t        V,
    int32_t        mask_flags,
    float          close_bias,
    int32_t        ban_tok_id,
    const uint32_t* __restrict__ grammar_bitmaps,
    int32_t        grammar_bitmap_words,
    int32_t        grammar_bitmap_cap,
    int32_t        grammar_row_base,
    const HyperdriveSpecConfig& cfg,
    int32_t&       cur_streak,                   // persistent per-slot streak across rounds!
    HyperdriveSpecTelemetry* __restrict__ tel,
    HdCommitResult& out,
    const int32_t* __restrict__ d_full_to_short = nullptr,
    int32_t        v_short = 0) {
  out.m_acc      = 1;
  out.alt_won    = 0;
  out.win_branch = -1;
  out.win_tas    = 0;
  out.win_tap    = 0;
  out.n_exact    = 0;
  out.n_lenient  = 0;
  out.n_reject   = 0;

  const float   eff_eps    = (cfg.kill_switched == 0) ? cfg.lenient_eps : 0.0f;
  const int32_t max_streak = cfg.lenient_max_streak;

  bool all_acc = true;
  int32_t fail_j = k_eff;
  int32_t streak_before_fail = cur_streak;
  uint32_t main_fail_flags = 0u;

  for (int32_t j = 0; j < k_eff; ++j) {
    const int32_t prev_streak = cur_streak;
    const int32_t dt = step_toks[1 + j];
    float dnll = 0.0f;
    uint32_t dflags = 0u;
    const int32_t st = hd_eval_greedy_or_lenient(
        dt, row_argmax[j], row_max_l[j], row_draft_l[j], row_log_z[j],
        cfg, max_streak, cur_streak, dnll, &dflags);
    if (st != 0) {
      out.emitted[j] = dt;
      if (st == 1) out.n_exact += 1;
      else         out.n_lenient += 1;
      hd_telemetry_record_accept(tel, st, dnll, dflags);
    } else {
      all_acc = false;
      fail_j = j;
      streak_before_fail = prev_streak;
      main_fail_flags = dflags;
      break;
    }
  }

  if (all_acc) {
    // Bonus token at row k_eff is always exact argmax (resets streak; not counted as draft reject!)
    out.emitted[k_eff] = row_argmax[k_eff];
    out.m_acc = k_eff + 1;
    cur_streak = 0;
    return;
  }

  // Main trunk rejected at row `fail_j`. Check Sequoia alt branches rooted at `tap == fail_j`!
  int32_t  chosen_bi = -1;
  int32_t  chosen_root_st = 0;  // 1=exact alt root, 2=lenient alt root
  float    chosen_root_dnll = 0.0f;
  uint32_t chosen_root_flags = 0u;
  const int32_t arg_f = row_argmax[fail_j];

  if (alts != nullptr && n_alts > 0) {
    // Priority 1: Exact alt-branch root match (strictly lossless, resets streak!)
    for (int32_t bi = 0; bi < n_alts && bi < 3; ++bi) {
      if (alts[bi].tas > 0 && alts[bi].ak > 0 && alts[bi].tap == fail_j &&
          alts[bi].toks[0] == arg_f) {
        chosen_bi = bi;
        chosen_root_st = 1;
        chosen_root_dnll = 0.0f;
        chosen_root_flags = 0u;
        break;
      }
    }
    // Priority 2: Lenient alt-branch root match (respecting `streak_before_fail` & certainty ceiling!)
    if (chosen_bi < 0 && eff_eps > 0.0f && logits != nullptr &&
        (max_streak <= 0 || streak_before_fail < max_streak) &&
        ((main_fail_flags & kHdDecisionFlagCertainBlock) == 0u)) {
      const float max_f  = row_max_l[fail_j];
      const float logz_f = row_log_z[fail_j];
      const uint32_t* row_bmp = nullptr;
      if (grammar_bitmaps != nullptr && grammar_row_base >= 0 && grammar_bitmap_words > 0) {
        const int32_t br = grammar_row_base + fail_j;
        if (br >= 0 && br < grammar_bitmap_cap) {
          row_bmp = grammar_bitmaps + static_cast<size_t>(br) * static_cast<size_t>(grammar_bitmap_words);
        }
      }
      float best_delta = 1e30f;
      for (int32_t bi = 0; bi < n_alts && bi < 3; ++bi) {
        if (alts[bi].tas <= 0 || alts[bi].ak <= 0 || alts[bi].tap != fail_j) continue;
        const int32_t at0 = alts[bi].toks[0];
        if (at0 < 0 || at0 >= V) continue;
        float raw_al = -1e30f;
        if (d_full_to_short != nullptr && v_short > 0) {
          const int32_t sj = __ldg(d_full_to_short + at0);
          if (sj >= 0 && sj < v_short) {
            raw_al = __ldg(logits + static_cast<size_t>(fail_j) * static_cast<size_t>(v_short) + static_cast<size_t>(sj));
          }
        } else {
          raw_al = __ldg(logits + static_cast<size_t>(fail_j) * static_cast<size_t>(V) + static_cast<size_t>(at0));
        }
        const float al = hd_apply_logit_mask(at0, raw_al, mask_flags, close_bias, ban_tok_id, row_bmp, V);
        int32_t probe_streak = streak_before_fail;
        float probe_dnll = 0.0f;
        uint32_t probe_flags = 0u;
        const int32_t st_a = hd_eval_greedy_or_lenient(
            at0, arg_f, max_f, al, logz_f, cfg, max_streak, probe_streak, probe_dnll, &probe_flags);
        if (st_a == 2 && probe_dnll < best_delta) {
          best_delta = probe_dnll;
          chosen_bi = bi;
          chosen_root_st = 2;
          chosen_root_dnll = probe_dnll;
          chosen_root_flags = probe_flags;
        }
      }
    }
  }

  if (chosen_bi >= 0) {
    // Winning Sequoia alt branch: emit root token and walk its children!
    const HdTreeBranchDesc& wb = alts[chosen_bi];
    out.alt_won    = 1;
    out.win_branch = chosen_bi;
    out.win_tas    = wb.tas;
    out.win_tap    = wb.tap;
    out.emitted[fail_j] = wb.toks[0];
    if (chosen_root_st == 1) {
      cur_streak = 0;
      out.n_exact += 1;
    } else {
      cur_streak = streak_before_fail + 1;
      out.n_lenient += 1;
    }
    hd_telemetry_record_accept(tel, chosen_root_st, chosen_root_dnll, chosen_root_flags);

    // Walk child nodes of winning alt branch: row (wb.tas + alt_acc) verifies wb.toks[alt_acc + 1]
    int32_t alt_acc = 0;
    while (alt_acc < wb.ak - 1) {
      const int32_t row_c = wb.tas + alt_acc;
      const int32_t child_tok = wb.toks[alt_acc + 1];
      float dnll_c = 0.0f;
      uint32_t child_flags = 0u;
      const int32_t st_c = hd_eval_greedy_or_lenient(
          child_tok, row_argmax[row_c], row_max_l[row_c], row_draft_l[row_c], row_log_z[row_c],
          cfg, max_streak, cur_streak, dnll_c, &child_flags);
      if (st_c != 0) {
        out.emitted[fail_j + 1 + alt_acc] = child_tok;
        if (st_c == 1) out.n_exact += 1;
        else           out.n_lenient += 1;
        hd_telemetry_record_accept(tel, st_c, dnll_c, child_flags);
        ++alt_acc;
      } else {
        out.n_reject += 1;
        hd_telemetry_record_accept(tel, 0, 0.0f, child_flags);
        break;
      }
    }
    // Emit correction (on child reject) or exact leaf bonus token at row (wb.tas + alt_acc)
    out.emitted[fail_j + 1 + alt_acc] = row_argmax[wb.tas + alt_acc];
    out.m_acc = fail_j + 2 + alt_acc;
    cur_streak = 0;
  } else {
    // No alt branch matched -> emit exact argmax correction token & record reject
    out.emitted[fail_j] = arg_f;
    out.m_acc = fail_j + 1;
    out.n_reject += 1;
    cur_streak = 0;
    hd_telemetry_record_accept(tel, 0, 0.0f, main_fail_flags);
  }
}

/// Standalone CUDA-Graph-safe kernel wrapping `hd_verify_commit_single_tree` (`B = 1`).
__global__ __launch_bounds__(32)
void k_hd_commit_single_tree(
    int32_t        slot_id,
    int32_t        k_eff,
    const int32_t* __restrict__ step_toks,
    const float*   __restrict__ row_max_l,
    const int32_t* __restrict__ row_argmax,
    const float*   __restrict__ row_log_z,
    const float*   __restrict__ row_draft_l,
    const HdTreeBranchDesc* __restrict__ alts,
    int32_t        n_alts,
    const float*   __restrict__ logits,
    int32_t        V,
    HyperdriveSpecConfig cfg,
    HyperdriveStreakState* __restrict__ streak_state,
    HyperdriveSpecTelemetry* __restrict__ tel,
    HdCommitResult* __restrict__ out_res) {
  if (threadIdx.x != 0) return;
  const int32_t sid = (slot_id >= 0 && slot_id < kHdMaxSlots) ? slot_id : 0;
  int32_t cur_streak = (streak_state != nullptr) ? streak_state->streak[sid] : 0;
  __shared__ HdCommitResult res;
  res = HdCommitResult{};
  hd_verify_commit_single_tree(
      k_eff, step_toks, row_max_l, row_argmax, row_log_z, row_draft_l,
      alts, n_alts, logits, V,
      /*mask_flags=*/0, /*close_bias=*/0.0f, /*ban_tok_id=*/-1,
      nullptr, 0, 0, -1,
      cfg, cur_streak, tel, res);
  if (streak_state != nullptr) streak_state->streak[sid] = cur_streak;
  if (out_res != nullptr) *out_res = res;
}

/// Batched (`B = 1..64`) per-slot sequential verify-and-commit helper (callable inside `k_bsdl_commit_and_decide`).
__device__ __forceinline__ int32_t hd_verify_commit_batch_slot(
    int32_t        k_eff,
    const int32_t* __restrict__ slot_step_toks,  // [S] (offset by b * S)
    const float*   __restrict__ slot_max_l,      // [S]
    const int32_t* __restrict__ slot_argmax,     // [S]
    const float*   __restrict__ slot_log_z,      // [S]
    const float*   __restrict__ slot_draft_l,    // [S]
    const HyperdriveSpecConfig& cfg,
    int32_t&       cur_streak,                   // per-slot streak_state->streak[sid]
    HyperdriveSpecTelemetry* __restrict__ tel,
    int32_t*       __restrict__ out_emitted,     // [16]
    int32_t*       __restrict__ out_n_exact = nullptr,
    int32_t*       __restrict__ out_n_lenient = nullptr) {
  const int32_t max_streak = cfg.lenient_max_streak;

  int32_t m_acc = 1;
  int32_t n_ex = 0;
  int32_t n_ln = 0;
  bool all_acc = true;

  for (int32_t j = 0; j < k_eff; ++j) {
    const int32_t dt = slot_step_toks[1 + j];
    float dnll = 0.0f;
    uint32_t dflags = 0u;
    const int32_t st = hd_eval_greedy_or_lenient(
        dt, slot_argmax[j], slot_max_l[j], slot_draft_l[j], slot_log_z[j],
        cfg, max_streak, cur_streak, dnll, &dflags);
    if (st != 0) {
      if (out_emitted != nullptr) out_emitted[j] = dt;
      if (st == 1) ++n_ex;
      else         ++n_ln;
      hd_telemetry_record_accept(tel, st, dnll, dflags);
    } else {
      if (out_emitted != nullptr) out_emitted[j] = slot_argmax[j];
      m_acc = j + 1;
      all_acc = false;
      hd_telemetry_record_accept(tel, 0, 0.0f, dflags);
      break;
    }
  }
  if (all_acc) {
    if (out_emitted != nullptr) out_emitted[k_eff] = slot_argmax[k_eff];
    m_acc = k_eff + 1;
    cur_streak = 0;
  }
  if (out_n_exact)   *out_n_exact   = n_ex;
  if (out_n_lenient) *out_n_lenient = n_ln;
  return m_acc;
}

/// Standalone batched commit kernel (`B = 1..64`, 1 thread per slot, per-slot `streak[64]`).
__global__ __launch_bounds__(64)
void k_hd_commit_batch(
    int32_t        B,
    int32_t        S,
    const int32_t* __restrict__ slot_ids,        // [B] or nullptr (uses b)
    const int32_t* __restrict__ k_effs,          // [B]
    const int32_t* __restrict__ step_toks,       // [B, S]
    const float*   __restrict__ row_max_l,       // [B, S]
    const int32_t* __restrict__ row_argmax,      // [B, S]
    const float*   __restrict__ row_log_z,       // [B, S]
    const float*   __restrict__ row_draft_l,     // [B, S]
    HyperdriveSpecConfig cfg,
    HyperdriveStreakState* __restrict__ streak_state,
    HyperdriveSpecTelemetry* __restrict__ tel,
    int32_t*       __restrict__ out_m_acc,       // [B]
    int32_t*       __restrict__ out_emitted) {   // [B, kHdMaxBlock]
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= B) return;

  const int32_t sid_raw = (slot_ids != nullptr) ? slot_ids[b] : b;
  const int32_t sid = (sid_raw >= 0 && sid_raw < kHdMaxSlots) ? sid_raw : (b & (kHdMaxSlots - 1));
  const int32_t m0 = b * S;
  const int32_t k_eff = k_effs[b];
  int32_t cur_streak = (streak_state != nullptr) ? streak_state->streak[sid] : 0;

  int32_t* dst = (out_emitted != nullptr) ? (out_emitted + static_cast<size_t>(b) * kHdMaxBlock) : nullptr;
  const int32_t m_acc = hd_verify_commit_batch_slot(
      k_eff,
      step_toks + m0,
      row_max_l + m0,
      row_argmax + m0,
      row_log_z + m0,
      row_draft_l + m0,
      cfg, cur_streak, tel, dst);

  if (streak_state != nullptr) streak_state->streak[sid] = cur_streak;
  if (out_m_acc != nullptr) out_m_acc[b] = m_acc;
}

// =============================================================================
// 6. On-Device `K=15` Trust-Burst Evaluator (100% CUDA-Graph Safe, Zero Sync)
// =============================================================================

__device__ __forceinline__ int32_t hd_eval_trust_burst_slot(
    const float* __restrict__ slot_draft_probs,
    int32_t n_valid,
    int32_t base_k,
    float   ema_acc,
    float   min_ema_acc,
    int32_t last_m_acc,
    int32_t min_last_m_acc,
    int32_t rem_budget,
    int32_t rem_ctx,
    const HyperdriveSpecConfig& cfg,
    int32_t& out_active_k) {
  int32_t burst_k = cfg.trust_burst_k;
  if (burst_k < kHdMinBurstK) burst_k = kHdMinBurstK;
  if (burst_k > kHdMaxBurstK) burst_k = kHdMaxBurstK;

  if (cfg.kill_switched != 0 || cfg.trust_burst_p <= 0.0f ||
      base_k <= 0 || burst_k <= base_k || n_valid < base_k) {
    out_active_k = base_k;
    return 0;
  }
  if (min_ema_acc > 0.0f && !(ema_acc >= min_ema_acc)) {
    out_active_k = base_k;
    return 0;
  }
  if (min_last_m_acc > 0 && last_m_acc < min_last_m_acc) {
    out_active_k = base_k;
    return 0;
  }
  if (rem_budget >= 0 && rem_budget < (burst_k + 1)) {
    out_active_k = base_k;
    return 0;
  }
  if (rem_ctx >= 0 && rem_ctx < (burst_k + 3)) {
    out_active_k = base_k;
    return 0;
  }

  for (int32_t i = 0; i < base_k; ++i) {
    const float p = slot_draft_probs[i];
    if (!(p >= cfg.trust_burst_p)) {
      out_active_k = base_k;
      return 0;
    }
  }
  out_active_k = burst_k;
  return 1;
}

/// Inspects DFlash2 draft probabilities `draft_probs[B, draft_stride]` and sets
/// `trigger_k15_burst[b]` (1 = expand active depth to `trust_burst_k` / fire 2-pass chained K=15 draft).
__global__ __launch_bounds__(64)
void k_hd_eval_trust_burst(
    const float*   __restrict__ draft_probs,         // [B, draft_stride] (e.g. df2.d_b_draft_q)
    int32_t        draft_stride,                     // e.g. kHdMaxBlock (16) or base_k
    const int32_t* __restrict__ d_n_valid,           // [B] or nullptr (assumes base_k)
    const float*   __restrict__ d_ema_acc,           // [B] or nullptr
    const int32_t* __restrict__ d_last_m_acc,        // [B] or nullptr
    const int32_t* __restrict__ d_rem_budget,        // [B] or nullptr
    const int32_t* __restrict__ d_rem_ctx,           // [B] or nullptr
    int32_t        B,
    int32_t        base_k,
    HyperdriveSpecConfig cfg,
    float          min_ema_acc,                      // <= 0 disables EMA gate
    int32_t*       __restrict__ trigger_k15_burst,   // [B] output (0 or 1)
    int32_t*       __restrict__ out_active_k = nullptr, // [B] optional (base_k or trust_burst_k)
    HyperdriveSpecTelemetry* __restrict__ tel = nullptr) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= B) return;

  const int32_t nv      = (d_n_valid    != nullptr) ? d_n_valid[b]    : base_k;
  const float   ema     = (d_ema_acc    != nullptr) ? d_ema_acc[b]    : 1e9f;
  const int32_t lm      = (d_last_m_acc != nullptr) ? d_last_m_acc[b] : base_k;
  const int32_t min_lm  = (d_last_m_acc != nullptr) ? base_k          : 0;
  const int32_t rbud    = (d_rem_budget != nullptr) ? d_rem_budget[b] : -1;
  const int32_t rctx    = (d_rem_ctx    != nullptr) ? d_rem_ctx[b]    : -1;

  int32_t act_k = base_k;
  const int32_t trig = hd_eval_trust_burst_slot(
      draft_probs + static_cast<size_t>(b) * static_cast<size_t>(draft_stride),
      nv, base_k, ema, min_ema_acc, lm, min_lm, rbud, rctx, cfg, act_k);

  if (trigger_k15_burst != nullptr) trigger_k15_burst[b] = trig;
  if (out_active_k != nullptr)      out_active_k[b]      = act_k;
  if (trig != 0 && tel != nullptr)  hd_telemetry_record_trust_burst(tel, 1ULL);
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
/// CUDA 12.4+/13.0 conditional graph variant for `B = 1` `StrataSpecDevLoop`:
/// sets `trigger_k15_burst[0]` AND drives `cudaGraphSetConditional(h_burst, trig)`
/// so a conditional `IF(h_burst)` node fires Pass-2 chained `K=15` drafting with 0 host sync!
__global__ __launch_bounds__(32)
void k_hd_eval_trust_burst_cond(
    const float*   __restrict__ draft_probs,         // [base_k]
    const int32_t* __restrict__ d_n_valid,           // [1] or nullptr
    const float*   __restrict__ d_ema_acc,           // [1] or nullptr
    const int32_t* __restrict__ d_last_m_acc,        // [1] or nullptr
    int32_t        rem_budget,
    int32_t        rem_ctx,
    int32_t        base_k,
    HyperdriveSpecConfig cfg,
    float          min_ema_acc,
    int32_t*       __restrict__ trigger_k15_burst,   // [1]
    int32_t*       __restrict__ out_active_k,        // [1] or nullptr
    HyperdriveSpecTelemetry* __restrict__ tel,
    cudaGraphConditionalHandle h_burst) {
  if (threadIdx.x != 0) return;
  const int32_t nv     = (d_n_valid    != nullptr) ? d_n_valid[0]    : base_k;
  const float   ema    = (d_ema_acc    != nullptr) ? d_ema_acc[0]    : 1e9f;
  const int32_t lm     = (d_last_m_acc != nullptr) ? d_last_m_acc[0] : base_k;
  const int32_t min_lm = (d_last_m_acc != nullptr) ? base_k          : 0;

  int32_t act_k = base_k;
  const int32_t trig = hd_eval_trust_burst_slot(
      draft_probs, nv, base_k, ema, min_ema_acc, lm, min_lm, rem_budget, rem_ctx, cfg, act_k);

  if (trigger_k15_burst != nullptr) trigger_k15_burst[0] = trig;
  if (out_active_k != nullptr)      out_active_k[0]      = act_k;
  if (trig != 0 && tel != nullptr)  hd_telemetry_record_trust_burst(tel, 1ULL);
  cudaGraphSetConditional(h_burst, trig ? 1u : 0u);
}
#endif  // CUDART_VERSION >= 12040

/// Reset per-slot streak & burst flags on device (graph-safe, 0 host sync).
__global__ __launch_bounds__(64)
void k_hd_reset_streak_slots(
    HyperdriveStreakState* __restrict__ state,
    const int32_t* __restrict__ slot_ids,
    int32_t count,
    int32_t default_k) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (state == nullptr || i >= count) return;
  const int32_t sid = (slot_ids != nullptr) ? slot_ids[i] : i;
  if (sid >= 0 && sid < kHdMaxSlots) {
    state->streak[sid]            = 0;
    state->trigger_k15_burst[sid] = 0;
    state->active_k[sid]          = default_k;
  }
}

#endif  // __CUDACC__

// =============================================================================
// 7. Host-Side Device State Helper & `/health` JSON Formatter
// =============================================================================

struct HyperdriveSpecRuntime {
  HyperdriveSpecConfig     cfg{};
  HyperdriveSpecTelemetry* d_tel        = nullptr;
  HyperdriveStreakState*   d_streak     = nullptr;
  float*                   d_ver_log_z  = nullptr;  // [max_ver_m]
  float*                   d_ver_draft_l = nullptr; // [max_ver_m]
  int32_t                  max_ver_m    = 0;

  cudaError_t init(int32_t max_m, const HyperdriveSpecConfig& config) {
    destroy();
    cfg = hd_sanitize_config(config);
    max_ver_m = (max_m > 0) ? max_m : 256;
    cudaError_t err = cudaMalloc(&d_tel, sizeof(HyperdriveSpecTelemetry));
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMalloc(&d_streak, sizeof(HyperdriveStreakState));
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMalloc(&d_ver_log_z, static_cast<size_t>(max_ver_m) * sizeof(float));
    if (err != cudaSuccess) { destroy(); return err; }
    err = cudaMalloc(&d_ver_draft_l, static_cast<size_t>(max_ver_m) * sizeof(float));
    if (err != cudaSuccess) { destroy(); return err; }
    err = reset_all(nullptr);
    if (err != cudaSuccess) { destroy(); return err; }
    return cudaSuccess;
  }

  cudaError_t reset_all(cudaStream_t stream = nullptr) {
    cudaError_t err = cudaSuccess;
    if (d_tel) {
      err = cudaMemsetAsync(d_tel, 0, sizeof(HyperdriveSpecTelemetry), stream);
      if (err != cudaSuccess) return err;
    }
    if (d_streak) {
      err = cudaMemsetAsync(d_streak, 0, sizeof(HyperdriveStreakState), stream);
      if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
  }

  cudaError_t fetch_telemetry(HyperdriveSpecTelemetry* out_tel, cudaStream_t stream = nullptr) const {
    if (!out_tel) return cudaErrorInvalidValue;
    std::memset(out_tel, 0, sizeof(HyperdriveSpecTelemetry));
    if (!d_tel) return cudaSuccess;
    if (stream != nullptr) {
      cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        return cudaErrorStreamCaptureInvalidated;
      }
    }
    cudaError_t err = cudaMemcpyAsync(out_tel, d_tel, sizeof(HyperdriveSpecTelemetry),
                                      cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return err;
    return cudaStreamSynchronize(stream);
  }

  void destroy() {
    if (d_tel)         { cudaFree(d_tel);         d_tel         = nullptr; }
    if (d_streak)      { cudaFree(d_streak);      d_streak      = nullptr; }
    if (d_ver_log_z)   { cudaFree(d_ver_log_z);   d_ver_log_z   = nullptr; }
    if (d_ver_draft_l) { cudaFree(d_ver_draft_l); d_ver_draft_l = nullptr; }
    max_ver_m = 0;
  }
};

/// Formats live `/health` telemetry JSON snippet for the OpenAI/Zig server.
inline int format_hyperdrive_health_json(
    const HyperdriveSpecConfig& cfg,
    const HyperdriveSpecTelemetry& tel,
    char* buf,
    size_t buf_sz) {
  if (!buf || buf_sz == 0) return 0;
  return std::snprintf(
      buf, buf_sz,
      "{\"preset\":\"%s\",\"kill_switched\":%s,\"lenient_eps\":%.4f,"
      "\"lenient_pfloor\":%.4f,\"lenient_max_streak\":%d,"
      "\"lenient_p_top1_ceil\":%.4f,\"lenient_hi_ent_p_top1\":%.4f,"
      "\"lenient_hi_ent_pfloor\":%.4f,\"lenient_hi_ent_eps\":%.4f,"
      "\"trust_burst_p\":%.4f,\"trust_burst_k\":%d,"
      "\"exact_accepts\":%llu,\"lenient_accepts\":%llu,\"rejects\":%llu,"
      "\"hi_ent_lenient_accepts\":%llu,\"certain_exact_blocks\":%llu,"
      "\"trust_bursts\":%llu,\"sum_lenient_nll\":%.6f,\"mean_lenient_nll\":%.6f}",
      hyperdrive_preset_name(cfg.preset_id),
      cfg.kill_switched ? "true" : "false",
      static_cast<double>(cfg.lenient_eps),
      static_cast<double>(cfg.lenient_pfloor),
      cfg.lenient_max_streak,
      static_cast<double>(cfg.lenient_p_top1_ceil),
      static_cast<double>(cfg.lenient_hi_ent_p_top1),
      static_cast<double>(cfg.lenient_hi_ent_pfloor),
      static_cast<double>(cfg.lenient_hi_ent_eps),
      static_cast<double>(cfg.trust_burst_p),
      cfg.trust_burst_k,
      static_cast<unsigned long long>(tel.exact_accepts),
      static_cast<unsigned long long>(tel.lenient_accepts),
      static_cast<unsigned long long>(tel.rejects),
      static_cast<unsigned long long>(tel.hi_ent_lenient_accepts),
      static_cast<unsigned long long>(tel.certain_exact_blocks),
      static_cast<unsigned long long>(tel.trust_bursts),
      tel.sum_lenient_nll,
      tel.mean_lenient_nll());
}

}  // namespace hyperdrive
}  // namespace strata
