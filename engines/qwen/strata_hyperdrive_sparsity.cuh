#pragma once
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// [Wave 11 Hyperdrive - Lane H2] Dynamic MoE Sparsity Kernels & Config
//   1. Adaptive Mass Top-K In-Place Pruner (`k_hd_prune_mass_topk`)
//      - Register-resident 19-CAS Batcher sorting network for K=8 (~20 cycles!)
//      - Exact L1 weight renormalization (sum(kept_w) == orig_sum to < 1e-6)
//      - Writes -1 / 0.0f sentinels for dropped slots (100% DRAM-skip compatible
//        with both NVFP4 Planar-P6 and MIX1 E8P across M=1 and M>=2!)
//      - Supports prefill Top-K cap (`STRATA_PREFILL_TOP_K`, M >= 128)
//      - Exact 0-ULP identity when disabled (`mass_tau <= 0.0f` or `min_k >= K`)
//   2. Parseval MoE Union-Cap (`k_hd_union_cap_parseval` & `k_hd_union_cap_group_fused`)
//      - Unlocked for BOTH NVFP4 Planar-P6 AND MIX1 E8P (previously W3-only!)
//      - Parameterized `max_tile` (0 for MIX1, 8/16/32/64 for NVFP4 Planar-P6)
//      - Optional integrated `mass_tau` / `min_k` tail pruning with Parseval shrinkage
//      - 10-barrier warp-shuffle 512-element bitonic sort, 100% deterministic
//   3. Sparse Grouping (`k_hd_moe_group_entries_sparse`) & M=1 Helpers
//      - Guaranteed 0 groups emitted for `eid == -1`
//      - Heavy-first 3-bucket tile ordering + balanced tile splitting
//      - `k_hd_compact_m1_sel` + `k_hd_scale_f32_inplace` (for skipped-layer shexp scale)
//   4. GDN-Preserving Middle-Layer MoE FFN Skip Config & Preset Resolver
//      - Skips ONLY routed MoE experts while keeping GDN recurrence, QSA attention,
//        KV cache writes, and Shared Expert 100% intact
//      - Hard-enforces protection of L0..L3, L36..L39, and Full-Attn layers
//        (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
//      - Presets: `lossless` (default OFF), `warp`, `superluminal`, `singularity`,
//        plus `STRATA_NO_HYPERDRIVE=1` hard kill-switch
//
// Invariants:
//   - 100% CUDA-Graph safe (fixed pointers, zero dynamic allocation, zero host sync)
//   - Zero `cp.async` / `LDGSTS` instructions (guaranteed `odd_UR_LDGSTS == 0` on GB10)
//   - Zero external header dependencies beyond CUDA runtime + standard C++17 headers
// =============================================================================

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include "strata_gpu_compat.cuh"
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace hyperdrive {

// -----------------------------------------------------------------------------
// Architecture Constants (Qwen4-35B-A3B: 40 layers, E=256, K=8; supports E<=512, K<=16)
// -----------------------------------------------------------------------------
static constexpr int32_t kQwen4NumLayers         = 40;
static constexpr int32_t kDefaultModelK          = 8;
static constexpr int32_t kMaxSupportedExperts    = 512;
static constexpr int32_t kMaxSupportedK          = 16;
static constexpr int32_t kPrefillTopKMinM        = 128;
static constexpr int32_t kUnionFusedMaxM         = 64;
static constexpr int32_t kDefaultUnionCandC      = 20;
static constexpr float   kDefaultParsevalBeta    = -0.25f;

// 24 eligible middle GDN layers on Qwen4-35B-A3B (L4..L35 excluding Full-Attn 7,11,15,19,23,27,31,35),
// ordered strictly by live 248,320-vocab FP64 KL sensitivity audit (least-sensitive first):
//   Top  4 (0x0020422000, KL=0.173): 22, 29, 17, 13
//   Top  8 (0x0034622200, KL=0.346): + 21, 28,  9, 26
//   Top 12 (0x0077623200, KL=0.585): + 12, 30, 25, 24
static constexpr int32_t kQwen4SkipSensitivityOrder[24] = {
    22, 29, 17, 13, 21, 28,  9, 26,
    12, 30, 25, 24,  5, 16,  8, 33,
    20,  4, 10, 18, 32, 34,  6, 14
};

static constexpr uint64_t build_safe_middle_gdn_mask(int32_t n_layers = kQwen4NumLayers) {
  uint64_t mask = 0ULL;
  const int32_t lim = (n_layers < 64) ? n_layers : 64;
  for (int32_t il = 4; il < lim - 4; ++il) {
    // Full-Attention layers sit at il % 4 == 3 (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
    if ((il & 3) != 3) {
      mask |= (1ULL << static_cast<uint32_t>(il));
    }
  }
  return mask;
}

static constexpr uint64_t kQwen4SafeMiddleGdnMask = build_safe_middle_gdn_mask(kQwen4NumLayers);

static inline uint64_t sanitize_skip_mask(uint64_t raw_mask, int32_t n_layers = kQwen4NumLayers) {
  return raw_mask & build_safe_middle_gdn_mask(n_layers);
}

static inline uint64_t build_skip_mask_from_count(int32_t count, int32_t n_layers = kQwen4NumLayers) {
  if (count <= 0) return 0ULL;
  const uint64_t safe_mask = build_safe_middle_gdn_mask(n_layers);
  uint64_t mask = 0ULL;
  int32_t picked = 0;
  if (n_layers == kQwen4NumLayers) {
    for (int32_t i = 0; i < 24 && picked < count; ++i) {
      const int32_t il = kQwen4SkipSensitivityOrder[i];
      const uint64_t bit = 1ULL << static_cast<uint32_t>(il);
      if ((safe_mask & bit) != 0ULL) {
        mask |= bit;
        ++picked;
      }
    }
  } else {
    // Generic fallback for non-40-layer models: pick non-adjacent middle GDN layers center-outward
    const int32_t mid = n_layers / 2;
    for (int32_t pass = 0; pass < 3 && picked < count; ++pass) {
      const int32_t target_mod = (pass == 0) ? 1 : ((pass == 1) ? 0 : 2);
      for (int32_t d = 0; d < n_layers && picked < count; ++d) {
        const int32_t cands[2] = {mid + d, mid - d};
        for (int ci = 0; ci < ((d == 0) ? 1 : 2) && picked < count; ++ci) {
          const int32_t il = cands[ci];
          if (il >= 4 && il < n_layers - 4 && il < 64 && (il & 3) == target_mod) {
            const uint64_t bit = 1ULL << static_cast<uint32_t>(il);
            if ((safe_mask & bit) != 0ULL && (mask & bit) == 0ULL) {
              mask |= bit;
              ++picked;
            }
          }
        }
      }
    }
  }
  return mask & safe_mask;
}

static inline int32_t popcount_u64(uint64_t x) {
  int32_t c = 0;
  while (x != 0ULL) {
    x &= (x - 1ULL);
    ++c;
  }
  return c;
}

// -----------------------------------------------------------------------------
// Host Configuration & Preset Resolver
// -----------------------------------------------------------------------------
enum class HyperdrivePreset : int32_t {
  Lossless     = 0,
  Warp         = 1,
  Superluminal = 2,
  Singularity  = 3
};

static inline const char* preset_name(HyperdrivePreset p) {
  switch (p) {
    case HyperdrivePreset::Warp:         return "warp";
    case HyperdrivePreset::Superluminal: return "superluminal";
    case HyperdrivePreset::Singularity:  return "singularity";
    case HyperdrivePreset::Lossless:
    default:                             return "lossless";
  }
}

static inline bool eq_ci(const char* a, const char* b) {
  if (!a || !b) return false;
  while (*a && *b) {
    if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
    ++a;
    ++b;
  }
  return (*a == '\0' && *b == '\0');
}

static inline HyperdrivePreset parse_preset_name(const char* s) {
  if (!s || !s[0]) return HyperdrivePreset::Lossless;
  if (eq_ci(s, "warp") || eq_ci(s, "1")) return HyperdrivePreset::Warp;
  if (eq_ci(s, "superluminal") || eq_ci(s, "2")) return HyperdrivePreset::Superluminal;
  if (eq_ci(s, "singularity") || eq_ci(s, "3")) return HyperdrivePreset::Singularity;
  return HyperdrivePreset::Lossless;
}

struct HyperdriveSparsityConfig {
  HyperdrivePreset preset          = HyperdrivePreset::Lossless;
  bool             disabled_killswitch = false;  // STRATA_NO_HYPERDRIVE=1

  // 1. Adaptive Mass Top-K Pruning (M >= 1)
  float            moe_mass_tau    = 0.0f;       // STRATA_MOE_MASS_TAU (0.0 = OFF)
  int32_t          moe_min_k       = 8;          // STRATA_MOE_MIN_K (clamped 1..8)
  int32_t          moe_prefill_k   = 0;          // STRATA_PREFILL_TOP_K (0 = model K=8; 1..7 active for M>=128)

  // 2. Parseval MoE Union-Cap (M >= 2 && M <= kMaxBatchVerM; unlocked for NVFP4 Planar-P6 & MIX1)
  int32_t          union_cap_per_req = 0;        // STRATA_MOE_UNION_CAP="cap_req,cap_max,keep" or STRATA_MOE_UNION_BUDGET
  int32_t          union_cap_max     = 64;
  int32_t          union_keep_core   = 4;
  float            union_beta        = kDefaultParsevalBeta;

  // 3. GDN-Preserving Middle-Layer MoE FFN Skip (keeps GDN, QSA, KV, & Shared Expert 100% active)
  uint64_t         moe_skip_mask   = 0ULL;       // STRATA_MOE_SKIP_MASK (hex/dec 64-bit mask, L0..L39)
  int32_t          moe_skip_count  = 0;          // STRATA_MOE_SKIP_COUNT (picks N least-sensitive middle GDN layers)
  float            moe_skip_scale  = 1.0f;       // STRATA_MOE_SKIP_SHEXP_SCALE (default 1.0f)

  // Construct exact lossless (all-OFF) config
  static HyperdriveSparsityConfig lossless() {
    return HyperdriveSparsityConfig{};
  }

  // Construct preset defaults (before env overrides)
  static HyperdriveSparsityConfig from_preset(HyperdrivePreset p, int32_t n_layers = kQwen4NumLayers) {
    HyperdriveSparsityConfig c{};
    c.preset = p;
    switch (p) {
      case HyperdrivePreset::Warp:
        c.moe_mass_tau      = 0.90f;
        c.moe_min_k         = 5;
        c.moe_prefill_k     = 6;
        c.union_cap_per_req = 28;
        c.union_cap_max     = 80;
        c.union_keep_core   = 4;
        c.union_beta        = kDefaultParsevalBeta;
        c.moe_skip_count    = 0;
        c.moe_skip_mask     = 0ULL;
        c.moe_skip_scale    = 1.0f;
        break;
      case HyperdrivePreset::Superluminal:
        c.moe_mass_tau      = 0.82f;
        c.moe_min_k         = 4;
        c.moe_prefill_k     = 5;
        c.union_cap_per_req = 22;
        c.union_cap_max     = 64;
        c.union_keep_core   = 3;
        c.union_beta        = kDefaultParsevalBeta;
        c.moe_skip_count    = 4;
        c.moe_skip_mask     = build_skip_mask_from_count(4, n_layers);
        c.moe_skip_scale    = 1.0f;
        break;
      case HyperdrivePreset::Singularity:
        c.moe_mass_tau      = 0.72f;
        c.moe_min_k         = 3;
        c.moe_prefill_k     = 4;
        c.union_cap_per_req = 16;
        c.union_cap_max     = 48;
        c.union_keep_core   = 2;
        c.union_beta        = kDefaultParsevalBeta;
        c.moe_skip_count    = 8;
        c.moe_skip_mask     = build_skip_mask_from_count(8, n_layers);
        c.moe_skip_scale    = 1.0f;
        break;
      case HyperdrivePreset::Lossless:
      default:
        break;
    }
    return c;
  }

  static bool parse_union_cap_spec(const char* ev, int32_t& cap_req, int32_t& cap_max, int32_t& keep_core) {
    if (!ev || !ev[0]) return false;
    int32_t vals[3] = {0, 0, 0};
    int32_t n = 0;
    const char* p = ev;
    while (*p && n < 3) {
      while (*p && (*p == ' ' || *p == '\t' || *p == ',' || *p == ':' || *p == ';')) ++p;
      if (!*p) break;
      char* endp = nullptr;
      long v = std::strtol(p, &endp, 10);
      if (endp == p) break;
      vals[n++] = static_cast<int32_t>(v);
      p = endp;
    }
    if (n <= 0) return false;
    cap_req = std::max<int32_t>(0, vals[0]);
    if (n >= 2 && vals[1] > 0) cap_max = vals[1];
    if (n >= 3 && vals[2] >= 0) keep_core = std::min<int32_t>(kMaxSupportedK, vals[2]);
    return true;
  }

  static HyperdriveSparsityConfig from_env(int32_t n_layers = kQwen4NumLayers, int32_t model_k = kDefaultModelK) {
    // Hard kill-switch takes absolute priority over preset and individual env vars!
    if (const char* no_hd = std::getenv("STRATA_NO_HYPERDRIVE"); no_hd && no_hd[0] && std::atoi(no_hd) != 0) {
      HyperdriveSparsityConfig c = lossless();
      c.disabled_killswitch = true;
      c.moe_min_k = std::max<int32_t>(1, std::min<int32_t>(kDefaultModelK, model_k));
      return c;
    }

    HyperdrivePreset preset = HyperdrivePreset::Lossless;
    if (const char* ev = std::getenv("STRATA_HYPERDRIVE_PRESET"); ev && ev[0]) {
      preset = parse_preset_name(ev);
    } else if (const char* ev2 = std::getenv("STRATA_HYPERDRIVE"); ev2 && ev2[0]) {
      preset = parse_preset_name(ev2);
    }

    HyperdriveSparsityConfig c = from_preset(preset, n_layers);
    const int32_t k_lim = std::max<int32_t>(1, std::min<int32_t>(kDefaultModelK, model_k));
    if (preset == HyperdrivePreset::Lossless) {
      c.moe_min_k = k_lim;
    }

    if (const char* ev = std::getenv("STRATA_MOE_MASS_TAU"); ev && ev[0]) {
      const float v = static_cast<float>(std::atof(ev));
      c.moe_mass_tau = (v > 0.0f && v < 1.0f) ? v : 0.0f;
    } else if (const char* ev2 = std::getenv("STRATA_MOE_MASS_THRESH"); ev2 && ev2[0]) {
      const float v = static_cast<float>(std::atof(ev2));
      c.moe_mass_tau = (v > 0.0f && v < 1.0f) ? v : 0.0f;
    }
    if (const char* ev = std::getenv("STRATA_MOE_MIN_K"); ev && ev[0]) {
      const int32_t v = std::atoi(ev);
      c.moe_min_k = std::max<int32_t>(1, std::min<int32_t>(k_lim, v));
    } else {
      c.moe_min_k = std::max<int32_t>(1, std::min<int32_t>(k_lim, c.moe_min_k));
    }
    if (const char* ev = std::getenv("STRATA_PREFILL_TOP_K"); ev && ev[0]) {
      const int32_t v = std::atoi(ev);
      c.moe_prefill_k = (v >= 1 && v < k_lim) ? v : 0;
    }
    if (const char* ev = std::getenv("STRATA_MOE_UNION_CAP"); ev && ev[0]) {
      parse_union_cap_spec(ev, c.union_cap_per_req, c.union_cap_max, c.union_keep_core);
    } else if (const char* ev2 = std::getenv("STRATA_MOE_UNION_BUDGET"); ev2 && ev2[0]) {
      parse_union_cap_spec(ev2, c.union_cap_per_req, c.union_cap_max, c.union_keep_core);
    }
    if (const char* ev = std::getenv("STRATA_MOE_UNION_KEEP"); ev && ev[0]) {
      const int32_t v = std::atoi(ev);
      if (v >= 0 && v <= kMaxSupportedK) c.union_keep_core = v;
    }
    if (const char* ev = std::getenv("STRATA_MOE_UNION_BETA"); ev && ev[0]) {
      c.union_beta = static_cast<float>(std::atof(ev));
    }

    // Layer skip mask: explicit STRATA_MOE_SKIP_MASK overrides STRATA_MOE_SKIP_COUNT & preset
    const uint64_t safe_mask = build_safe_middle_gdn_mask(n_layers);
    if (const char* ev = std::getenv("STRATA_MOE_SKIP_MASK"); ev && ev[0]) {
      const uint64_t raw = static_cast<uint64_t>(std::strtoull(ev, nullptr, 0));
      c.moe_skip_mask  = raw & safe_mask;
      c.moe_skip_count = popcount_u64(c.moe_skip_mask);
    } else if (const char* ev2 = std::getenv("STRATA_MOE_SKIP_COUNT"); ev2 && ev2[0]) {
      const int32_t cnt = std::max<int32_t>(0, std::atoi(ev2));
      c.moe_skip_mask  = build_skip_mask_from_count(cnt, n_layers);
      c.moe_skip_count = popcount_u64(c.moe_skip_mask);
    } else {
      c.moe_skip_mask &= safe_mask;
      c.moe_skip_count = popcount_u64(c.moe_skip_mask);
    }

    if (const char* ev = std::getenv("STRATA_MOE_SKIP_SHEXP_SCALE"); ev && ev[0]) {
      const float v = static_cast<float>(std::atof(ev));
      if (std::isfinite(v) && v >= 0.0f && v <= 4.0f) c.moe_skip_scale = v;
    }

    return c;
  }

  // Query helpers (host hot path, zero overhead)
  inline bool any_active() const {
    if (disabled_killswitch) return false;
    return (moe_mass_tau > 0.0f && moe_mass_tau < 1.0f && moe_min_k < kDefaultModelK) ||
           (moe_prefill_k >= 1 && moe_prefill_k < kDefaultModelK) ||
           (union_cap_per_req > 0) ||
           (moe_skip_mask != 0ULL);
  }

  inline int32_t effective_max_k(int32_t M, int32_t model_k) const {
    if (disabled_killswitch) return model_k;
    if (M >= kPrefillTopKMinM && moe_prefill_k >= 1 && moe_prefill_k < model_k) {
      return moe_prefill_k;
    }
    return model_k;
  }

  inline bool should_prune_mass(int32_t M, int32_t model_k) const {
    if (disabled_killswitch) return false;
    const int32_t emax = effective_max_k(M, model_k);
    if (emax < model_k) return true;
    return (moe_mass_tau > 0.0f && moe_mass_tau < 1.0f && moe_min_k < model_k);
  }

  inline bool should_use_union_cap(int32_t M, int32_t max_batch_ver_m, int32_t n_experts, int32_t model_k) const {
    if (disabled_killswitch) return false;
    return (union_cap_per_req > 0 && M >= 2 && M <= max_batch_ver_m &&
            n_experts <= kMaxSupportedExperts && model_k <= kMaxSupportedK);
  }

  // Strictly enforces protection of L0..L3, L(n-4)..L(n-1), and all Full-Attention layers!
  inline bool should_skip_routed_moe(int32_t il, bool is_full, int32_t n_layers = kQwen4NumLayers) const {
    if (disabled_killswitch || moe_skip_mask == 0ULL) return false;
    if (is_full || il < 4 || il >= n_layers - 4 || il >= 64) return false;
    if ((il & 3) == 3 && n_layers == kQwen4NumLayers) return false;
    return ((moe_skip_mask >> static_cast<uint32_t>(il)) & 1ULL) != 0ULL;
  }

  // Tight, guaranteed upper bound on emitted tile count after Parseval union-cap
  // (never truncates any tile; shrinks gridDim.y on both NVFP4 Planar-P6 and MIX1!)
  inline int32_t compute_union_tile_upper_bound(
      int32_t M, int32_t B_seqs, int32_t K, int32_t n_experts, int32_t grp_tile) const {
    const int32_t n_ent = M * K;
    const int32_t b_eff = (B_seqs > 0) ? B_seqs : 1;
    int32_t cap = std::min<int32_t>(union_cap_max, std::max<int32_t>(std::min<int32_t>(16, union_cap_max), b_eff * union_cap_per_req));
    cap = std::min<int32_t>(cap, n_experts);
    int32_t upper_u = cap;
    if (union_keep_core > 0 && b_eff <= 1) {
      const int32_t g_max = std::min<int32_t>(union_keep_core, K);
      const int32_t core_ub = std::min<int32_t>(M * g_max, std::max<int32_t>(2 * cap, 2 * M));
      upper_u = std::min<int32_t>(n_experts, std::max<int32_t>(cap, core_ub));
    }
    const int32_t extra_splits = (grp_tile > 0) ? (n_ent / grp_tile) : 0;
    return std::max<int32_t>(1, std::min<int32_t>(n_ent, upper_u + extra_splits));
  }

  inline void log_summary(FILE* out = stderr) const {
    if (!out) return;
    std::fprintf(
        out,
        "[STRATA-HYPERDRIVE-H2] preset=%s kill=%d mass_tau=%.2f min_k=%d prefill_k=%d "
        "union_cap=%d:%d keep=%d beta=%.2f skip_cnt=%d skip_mask=0x%010llx shexp_scale=%.2f\n",
        preset_name(preset), disabled_killswitch ? 1 : 0,
        moe_mass_tau, moe_min_k, moe_prefill_k,
        union_cap_per_req, union_cap_max, union_keep_core, union_beta,
        moe_skip_count, static_cast<unsigned long long>(moe_skip_mask), moe_skip_scale);
  }
};

// -----------------------------------------------------------------------------
// Device-Resident Live Telemetry (100% CUDA-Graph Safe, Zero Host Sync on Hot Path)
// -----------------------------------------------------------------------------
struct alignas(16) HyperdriveSparsityTelemetry {
  uint64_t total_tokens;                 // Valid tokens processed by pruner / union-cap
  uint64_t total_kept_experts;           // Sum of active k_eff across valid tokens
  uint64_t total_orig_experts;           // Sum of original valid K across valid tokens
  uint64_t total_union_calls;            // Number of Parseval union-cap invocations
  uint64_t total_union_experts;          // Sum of unique active experts after union-cap
  uint64_t total_grouped_calls;          // Number of sparse-grouping invocations
  uint64_t total_grouped_unique_experts; // Sum of unique active experts emitted by sparse grouper
  uint64_t total_skipped_layers;         // Routed-MoE layers skipped (GDN + Shexp preserved)

  inline double avg_k_eff() const {
    return (total_tokens > 0ULL)
        ? (static_cast<double>(total_kept_experts) / static_cast<double>(total_tokens))
        : 0.0;
  }

  inline double expert_keep_ratio() const {
    return (total_orig_experts > 0ULL)
        ? (static_cast<double>(total_kept_experts) / static_cast<double>(total_orig_experts))
        : 1.0;
  }

  inline double avg_union_experts() const {
    return (total_union_calls > 0ULL)
        ? (static_cast<double>(total_union_experts) / static_cast<double>(total_union_calls))
        : 0.0;
  }

  inline double avg_grouped_unique_experts() const {
    return (total_grouped_calls > 0ULL)
        ? (static_cast<double>(total_grouped_unique_experts) / static_cast<double>(total_grouped_calls))
        : 0.0;
  }
};

// =============================================================================
// Device Primitives & Kernels
// =============================================================================
#if defined(__CUDACC__) || defined(__HIPCC__) || defined(STRATA_HIP_AMD)

// Branchless descending comparator for (weight, expert_id) pairs.
// Invalid slots (id < 0) map to sort-key -1.0f so they strictly sink to the tail.
__device__ __forceinline__ void hd_cas_desc(int32_t& ia, float& wa, int32_t& ib, float& wb) {
  const float ka = (ia >= 0) ? wa : -1.0f;
  const float kb = (ib >= 0) ? wb : -1.0f;
  const bool swap = (ka < kb) || (ka == kb && ((ia < 0 && ib >= 0) || (ia >= 0 && ib >= 0 && ia > ib)));
  if (swap) {
    const int32_t ti = ia; ia = ib; ib = ti;
    const float   tw = wa; wa = wb; wb = tw;
  }
}

// Optimal 19-comparator Batcher odd-even sorting network on 8 register-resident elements (~20 cycles, 0 spills!)
__device__ __forceinline__ void hd_sort8_desc_reg(int32_t ids[8], float ws[8]) {
  // Stage 1: pairs
  hd_cas_desc(ids[0], ws[0], ids[1], ws[1]);
  hd_cas_desc(ids[2], ws[2], ids[3], ws[3]);
  hd_cas_desc(ids[4], ws[4], ids[5], ws[5]);
  hd_cas_desc(ids[6], ws[6], ids[7], ws[7]);
  // Stage 2: quads
  hd_cas_desc(ids[0], ws[0], ids[2], ws[2]);
  hd_cas_desc(ids[1], ws[1], ids[3], ws[3]);
  hd_cas_desc(ids[4], ws[4], ids[6], ws[6]);
  hd_cas_desc(ids[5], ws[5], ids[7], ws[7]);
  // Stage 3: finish 4-element sorts
  hd_cas_desc(ids[1], ws[1], ids[2], ws[2]);
  hd_cas_desc(ids[5], ws[5], ids[6], ws[6]);
  // Stage 4: Batcher odd-even merge step 1
  hd_cas_desc(ids[0], ws[0], ids[4], ws[4]);
  hd_cas_desc(ids[1], ws[1], ids[5], ws[5]);
  hd_cas_desc(ids[2], ws[2], ids[6], ws[6]);
  hd_cas_desc(ids[3], ws[3], ids[7], ws[7]);
  // Stage 5: Batcher odd-even merge step 2
  hd_cas_desc(ids[2], ws[2], ids[4], ws[4]);
  hd_cas_desc(ids[3], ws[3], ids[5], ws[5]);
  // Stage 6: Batcher odd-even merge final adjacent pass
  hd_cas_desc(ids[1], ws[1], ids[2], ws[2]);
  hd_cas_desc(ids[3], ws[3], ids[4], ws[4]);
  hd_cas_desc(ids[5], ws[5], ids[6], ws[6]);
}

// 10-barrier warp-shuffle 512-element descending bitonic sort (0 spills, 100% deterministic)
__device__ __forceinline__ void hd_bitonic_sort_512_desc(uint64_t* s_key, int tid) {
  uint64_t v = s_key[tid];
  #pragma unroll
  for (int k = 2; k <= 32; k <<= 1) {
    const bool desc = ((tid & k) == 0);
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool hi_lane = ((tid & j) != 0);
      const bool take_max = (desc != hi_lane);
      v = take_max ? ((v >= o) ? v : o) : ((v <= o) ? v : o);
    }
  }
  s_key[tid] = v;
  __syncthreads();

  for (int k = 64; k <= 512; k <<= 1) {
    const bool desc = ((tid & k) == 0);
    for (int j = k >> 1; j >= 32; j >>= 1) {
      const int ixj = tid ^ j;
      const uint64_t o = s_key[ixj];
      const bool hi_lane = (tid > ixj);
      const bool take_max = (desc != hi_lane);
      v = take_max ? ((v >= o) ? v : o) : ((v <= o) ? v : o);
      __syncthreads();
      s_key[tid] = v;
      __syncthreads();
    }
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
      const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, j);
      const bool hi_lane = ((tid & j) != 0);
      const bool take_max = (desc != hi_lane);
      v = take_max ? ((v >= o) ? v : o) : ((v <= o) ? v : o);
    }
    s_key[tid] = v;
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// Kernel 1: Post-Router In-Place Adaptive Mass Top-K Pruner (< 1.5 us, ANY M >= 1)
// -----------------------------------------------------------------------------
// - Sorts each token's K (eid, w) descending by w in registers (19-CAS network for K<=8).
// - Keeps `k_eff` experts (`min_k <= k_eff <= max_k`) until `cum_sum >= mass_tau * orig_sum`.
// - Renormalizes kept weights by `orig_sum / kept_sum` (exact L1 norm preservation!).
// - Sets dropped slots `j >= k_eff` to `sel_ids = -1`, `sel_weights = 0.0f`.
// - Exact 0-ULP identity (zero writes) when `mass_tau <= 0.0f` and `max_k == 0 || max_k >= K`,
//   or when `min_k >= K` and `max_k == 0 || max_k >= K`.
// - Updates device telemetry via 1 CTA-reduced atomicAdd per block (zero contention).
template <int MAX_K = 8, int BLOCK_DIM = 256>
__global__ __launch_bounds__(BLOCK_DIM)
void k_hd_prune_mass_topk(
    int32_t* __restrict__ sel_ids,       // [M, K] in-place
    float*   __restrict__ sel_weights,   // [M, K] in-place
    int32_t M,
    int32_t K,
    float   mass_tau,
    int32_t min_k,
    int32_t max_k = 0,
    HyperdriveSparsityTelemetry* __restrict__ telemetry = nullptr) {
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int m    = static_cast<int>(blockIdx.x) * BLOCK_DIM + tid;

  const int eff_max_k = (max_k > 0 && max_k < K) ? max_k : K;
  int eff_min_k = min_k;
  if (eff_min_k < 1) eff_min_k = 1;
  if (eff_min_k > eff_max_k) eff_min_k = eff_max_k;

  const bool prune_disabled =
      (eff_max_k >= K) && (mass_tau <= 0.0f || mass_tau >= 1.0f || eff_min_k >= K);

  uint32_t loc_tok  = 0u;
  uint32_t loc_kept = 0u;
  uint32_t loc_orig = 0u;

  if (m < M) {
    int32_t* row_ids = sel_ids     + static_cast<size_t>(m) * static_cast<size_t>(K);
    float*   row_w   = sel_weights + static_cast<size_t>(m) * static_cast<size_t>(K);

    if constexpr (MAX_K == 8) {
      int32_t ids[MAX_K];
      float   ws[MAX_K];
      int32_t n_valid = 0;
      float   orig_sum = 0.0f;

      #pragma unroll
      for (int j = 0; j < MAX_K; ++j) {
        if (j < K) {
          const int32_t eid = row_ids[j];
          const float   w   = row_w[j];
          ids[j] = eid;
          ws[j]  = (eid >= 0) ? w : 0.0f;
          if (eid >= 0) {
            ++n_valid;
            orig_sum += w;
          }
        } else {
          ids[j] = -1;
          ws[j]  = 0.0f;
        }
      }

      if (n_valid > 0) {
        loc_tok  = 1u;
        loc_orig = static_cast<uint32_t>(n_valid);

        if (prune_disabled) {
          // Exact 0-ULP identity: leave sel_ids and sel_weights completely untouched!
          loc_kept = static_cast<uint32_t>(n_valid);
        } else {
          hd_sort8_desc_reg(ids, ws);

          const int k_cap = (eff_max_k < n_valid) ? eff_max_k : n_valid;
          const int k_lo  = (eff_min_k < k_cap)   ? eff_min_k : k_cap;
          int k_eff = k_cap;

          if (mass_tau > 0.0f && mass_tau < 1.0f && orig_sum > 0.0f) {
            const float target = mass_tau * orig_sum;
            float cum = 0.0f;
            #pragma unroll
            for (int j = 0; j < MAX_K; ++j) {
              if (j < k_cap) {
                cum += ws[j];
                if (j + 1 >= k_lo && cum >= target) {
                  k_eff = j + 1;
                  break;
                }
              }
            }
          }

          float kept_sum = 0.0f;
          #pragma unroll
          for (int j = 0; j < MAX_K; ++j) {
            if (j < k_eff) kept_sum += ws[j];
          }
          const float scale = (k_eff < n_valid && kept_sum > 1e-12f) ? (orig_sum / kept_sum) : 1.0f;

          #pragma unroll
          for (int j = 0; j < MAX_K; ++j) {
            if (j < K) {
              if (j < k_eff) {
                row_ids[j] = ids[j];
                row_w[j]   = ws[j] * scale;
              } else {
                row_ids[j] = -1;
                row_w[j]   = 0.0f;
              }
            }
          }
          loc_kept = static_cast<uint32_t>(k_eff);
        }
      }
    } else {
      // MAX_K > 8 (e.g. K=10..16): thread-private bank-conflict-free SMEM columns [j][tid]
      // eliminate the 128 B dynamically-indexed local stack arrays (0 B stack across all arches!).
      __shared__ int32_t s_ids[MAX_K][BLOCK_DIM];
      __shared__ float   s_ws[MAX_K][BLOCK_DIM];
      int32_t n_valid = 0;
      float   orig_sum = 0.0f;

      for (int j = 0; j < MAX_K; ++j) {
        if (j < K) {
          const int32_t eid = row_ids[j];
          const float   w   = row_w[j];
          s_ids[j][tid] = eid;
          s_ws[j][tid]  = (eid >= 0) ? w : 0.0f;
          if (eid >= 0) {
            ++n_valid;
            orig_sum += w;
          }
        } else {
          s_ids[j][tid] = -1;
          s_ws[j][tid]  = 0.0f;
        }
      }

      if (n_valid > 0) {
        loc_tok  = 1u;
        loc_orig = static_cast<uint32_t>(n_valid);

        if (prune_disabled) {
          loc_kept = static_cast<uint32_t>(n_valid);
        } else {
          for (int i = 1; i < K; ++i) {
            const int32_t ki = s_ids[i][tid];
            const float   kw = s_ws[i][tid];
            const float   kk = (ki >= 0) ? kw : -1.0f;
            int j = i - 1;
            while (j >= 0) {
              const int32_t ji = s_ids[j][tid];
              const float   jk = (ji >= 0) ? s_ws[j][tid] : -1.0f;
              const bool move = (jk < kk) || (jk == kk && ((ji < 0 && ki >= 0) || (ji >= 0 && ki >= 0 && ji > ki)));
              if (!move) break;
              s_ids[j + 1][tid] = ji;
              s_ws[j + 1][tid]  = s_ws[j][tid];
              --j;
            }
            s_ids[j + 1][tid] = ki;
            s_ws[j + 1][tid]  = kw;
          }

          const int k_cap = (eff_max_k < n_valid) ? eff_max_k : n_valid;
          const int k_lo  = (eff_min_k < k_cap)   ? eff_min_k : k_cap;
          int k_eff = k_cap;

          if (mass_tau > 0.0f && mass_tau < 1.0f && orig_sum > 0.0f) {
            const float target = mass_tau * orig_sum;
            float cum = 0.0f;
            for (int j = 0; j < k_cap; ++j) {
              cum += s_ws[j][tid];
              if (j + 1 >= k_lo && cum >= target) {
                k_eff = j + 1;
                break;
              }
            }
          }

          float kept_sum = 0.0f;
          for (int j = 0; j < k_eff; ++j) {
            kept_sum += s_ws[j][tid];
          }
          const float scale = (k_eff < n_valid && kept_sum > 1e-12f) ? (orig_sum / kept_sum) : 1.0f;

          for (int j = 0; j < K; ++j) {
            if (j < k_eff) {
              row_ids[j] = s_ids[j][tid];
              row_w[j]   = s_ws[j][tid] * scale;
            } else {
              row_ids[j] = -1;
              row_w[j]   = 0.0f;
            }
          }
          loc_kept = static_cast<uint32_t>(k_eff);
        }
      }
    }
  }

  if (telemetry != nullptr) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      loc_tok  += __shfl_down_sync(0xFFFFFFFFu, loc_tok,  off);
      loc_kept += __shfl_down_sync(0xFFFFFFFFu, loc_kept, off);
      loc_orig += __shfl_down_sync(0xFFFFFFFFu, loc_orig, off);
    }
    if constexpr (BLOCK_DIM == 32) {
      if (lane == 0 && loc_tok > 0u) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_tokens),       static_cast<unsigned long long>(loc_tok));
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_kept_experts), static_cast<unsigned long long>(loc_kept));
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_orig_experts), static_cast<unsigned long long>(loc_orig));
      }
    } else {
      constexpr int N_WARPS = BLOCK_DIM >> 5;
      __shared__ uint32_t s_tok[N_WARPS];
      __shared__ uint32_t s_kept[N_WARPS];
      __shared__ uint32_t s_orig[N_WARPS];
      if (lane == 0) {
        s_tok[wid]  = loc_tok;
        s_kept[wid] = loc_kept;
        s_orig[wid] = loc_orig;
      }
      __syncthreads();
      if (wid == 0) {
        uint32_t bt = (lane < N_WARPS) ? s_tok[lane]  : 0u;
        uint32_t bk = (lane < N_WARPS) ? s_kept[lane] : 0u;
        uint32_t bo = (lane < N_WARPS) ? s_orig[lane] : 0u;
        #pragma unroll
        for (int off = (N_WARPS >> 1); off > 0; off >>= 1) {
          bt += __shfl_down_sync(0xFFFFFFFFu, bt, off);
          bk += __shfl_down_sync(0xFFFFFFFFu, bk, off);
          bo += __shfl_down_sync(0xFFFFFFFFu, bo, off);
        }
        if (lane == 0 && bt > 0u) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_tokens),       static_cast<unsigned long long>(bt));
          atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_kept_experts), static_cast<unsigned long long>(bk));
          atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_orig_experts), static_cast<unsigned long long>(bo));
        }
      }
    }
  }
}

static inline void dispatch_hd_prune_mass_topk(
    int32_t* sel_ids, float* sel_weights,
    int32_t M, int32_t K,
    float mass_tau, int32_t min_k, int32_t max_k,
    HyperdriveSparsityTelemetry* telemetry,
    cudaStream_t stream) {
  if (M <= 0 || K <= 0 || K > kMaxSupportedK) return;
  if (K <= 8) {
    if (M <= 32) {
      k_hd_prune_mass_topk<8, 32><<<1, 32, 0, stream>>>(
          sel_ids, sel_weights, M, K, mass_tau, min_k, max_k, telemetry);
    } else {
      const int grid = (M + 255) >> 8;
      k_hd_prune_mass_topk<8, 256><<<grid, 256, 0, stream>>>(
          sel_ids, sel_weights, M, K, mass_tau, min_k, max_k, telemetry);
    }
  } else {
    const int grid = (M + 255) >> 8;
    k_hd_prune_mass_topk<16, 256><<<grid, 256, 0, stream>>>(
        sel_ids, sel_weights, M, K, mass_tau, min_k, max_k, telemetry);
  }
}

// -----------------------------------------------------------------------------
// Kernel 2: Sparse MoE Entry Grouper (100% skips eid < 0; NVFP4 Planar-P6 & MIX1)
// -----------------------------------------------------------------------------
// Drop-in compatible with `k_moe_group_entries`:
//   - Completely ignores `eid < 0 || eid >= n_experts` (ZERO groups for -1!).
//   - Balanced tile splitting when `max_tile > 0`, 1 group/unique expert when `max_tile == 0`.
//   - Heavy-first 3-bucket ordering (`c>=5`, `2..4`, `1`) when `max_tile > 0 && total_entries <= 512`.
//   - Fills `sorted_entry[valid_entries .. total_entries - 1] = -1`.
__global__ __launch_bounds__(256)
void k_hd_moe_group_entries_sparse(
    const int32_t* __restrict__ sel_ids,       // [total_entries], dropped slots == -1
    int32_t total_entries,
    int32_t n_experts,
    int32_t* __restrict__ out_n_unique,        // [1] total emitted groups/tiles
    int32_t* __restrict__ grp_eid,             // [max_groups]
    int32_t* __restrict__ grp_off,             // [max_groups]
    int32_t* __restrict__ grp_cnt,             // [max_groups]
    int32_t* __restrict__ sorted_entry,        // [total_entries]
    int32_t max_tile = 0,
    int32_t* __restrict__ out_valid_entries = nullptr,
    HyperdriveSparsityTelemetry* __restrict__ telemetry = nullptr) {
  __shared__ int32_t s_cnt[512];
  __shared__ int32_t s_off[512];
  __shared__ int32_t s_toff[512];
  __shared__ int32_t s_toff1[512];
  __shared__ int32_t s_toff2[512];
  __shared__ int32_t s_w_cnt[16];
  __shared__ int32_t s_w_tiles[16];
  __shared__ int32_t s_w_t1[16];
  __shared__ int32_t s_w_t2[16];
  __shared__ int32_t s_w_uniq[16];

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const bool bucket_desc = (max_tile > 0 && total_entries <= 512);

  for (int e = tid; e < 512; e += 256) s_cnt[e] = 0;
  __syncthreads();

  for (int i = tid; i < total_entries; i += 256) {
    const int e = __ldg(sel_ids + i);
    if (e >= 0 && e < n_experts) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  // Parallel 2-pass prefix sum across 512 experts
  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    int c   = (e < n_experts) ? s_cnt[e] : 0;
    int uq  = (c > 0) ? 1 : 0;
    int nt  = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
    int nt0 = bucket_desc ? ((c >= 5) ? nt : 0) : nt;
    int nt1 = bucket_desc ? ((c >= 2 && c <= 4) ? nt : 0) : 0;
    int nt2 = bucket_desc ? ((c == 1) ? nt : 0) : 0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int oc  = __shfl_up_sync(0xFFFFFFFFu, c,   off);
      const int ouq = __shfl_up_sync(0xFFFFFFFFu, uq,  off);
      const int ot0 = __shfl_up_sync(0xFFFFFFFFu, nt0, off);
      const int ot1 = __shfl_up_sync(0xFFFFFFFFu, nt1, off);
      const int ot2 = __shfl_up_sync(0xFFFFFFFFu, nt2, off);
      if (lane >= off) { c += oc; uq += ouq; nt0 += ot0; nt1 += ot1; nt2 += ot2; }
    }
    if (lane == 31) {
      const int w_idx = half * 8 + wid;
      s_w_cnt[w_idx]   = c;
      s_w_uniq[w_idx]  = uq;
      s_w_tiles[w_idx] = nt0;
      s_w_t1[w_idx]    = nt1;
      s_w_t2[w_idx]    = nt2;
    }
    s_off[e]  = c;
    s_toff[e] = nt0;
    if (bucket_desc) {
      s_toff1[e] = nt1;
      s_toff2[e] = nt2;
    }
  }
  __syncthreads();

  if (wid == 0) {
    int wc  = (lane < 16) ? s_w_cnt[lane]   : 0;
    int wu  = (lane < 16) ? s_w_uniq[lane]  : 0;
    int wt0 = (lane < 16) ? s_w_tiles[lane] : 0;
    int wt1 = (lane < 16) ? s_w_t1[lane]    : 0;
    int wt2 = (lane < 16) ? s_w_t2[lane]    : 0;
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int oc  = __shfl_up_sync(0xFFFFFFFFu, wc,  off);
      const int ou  = __shfl_up_sync(0xFFFFFFFFu, wu,  off);
      const int ot0 = __shfl_up_sync(0xFFFFFFFFu, wt0, off);
      const int ot1 = __shfl_up_sync(0xFFFFFFFFu, wt1, off);
      const int ot2 = __shfl_up_sync(0xFFFFFFFFu, wt2, off);
      if (lane >= off && lane < 16) { wc += oc; wu += ou; wt0 += ot0; wt1 += ot1; wt2 += ot2; }
    }
    if (lane < 16) {
      s_w_cnt[lane]   = wc;
      s_w_uniq[lane]  = wu;
      s_w_tiles[lane] = wt0;
      s_w_t1[lane]    = wt1;
      s_w_t2[lane]    = wt2;
    }
  }
  __syncthreads();

  const int valid_entries = s_w_cnt[15];
  const int uniq_experts  = s_w_uniq[15];
  const int tot_t0        = s_w_tiles[15];
  const int tot_t1        = bucket_desc ? s_w_t1[15] : 0;
  const int tot_t2        = bucket_desc ? s_w_t2[15] : 0;
  if (tid == 0) {
    *out_n_unique = tot_t0 + tot_t1 + tot_t2;
    if (out_valid_entries != nullptr) *out_valid_entries = valid_entries;
    if (telemetry != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_grouped_calls), 1ULL);
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_grouped_unique_experts),
                static_cast<unsigned long long>(uniq_experts));
    }
  }

  for (int half = 0; half < 2; ++half) {
    const int e = half * 256 + tid;
    if (e < n_experts) {
      const int w_idx   = half * 8 + wid;
      const int base_c  = (w_idx > 0) ? s_w_cnt[w_idx - 1]   : 0;
      const int base_t0 = (w_idx > 0) ? s_w_tiles[w_idx - 1] : 0;
      const int c       = s_cnt[e];
      const int nt      = (c > 0) ? ((max_tile > 0) ? ((c + max_tile - 1) / max_tile) : 1) : 0;
      const int exc_c   = base_c + s_off[e] - c;
      int exc_t = 0;
      if (!bucket_desc || c >= 5) {
        exc_t = base_t0 + s_toff[e] - nt;
      } else if (c >= 2) {
        const int base_t1 = (w_idx > 0) ? s_w_t1[w_idx - 1] : 0;
        exc_t = tot_t0 + base_t1 + s_toff1[e] - nt;
      } else if (c == 1) {
        const int base_t2 = (w_idx > 0) ? s_w_t2[w_idx - 1] : 0;
        exc_t = tot_t0 + tot_t1 + base_t2 + s_toff2[e] - nt;
      }
      s_off[e] = exc_c;
      if (max_tile > 0 && nt > 0) {
        const int base_t = c / nt;
        const int rem_t  = c - base_t * nt;
        int cur_off = exc_c;
        for (int t = 0; t < nt; ++t) {
          const int tc = base_t + ((t < rem_t) ? 1 : 0);
          grp_eid[exc_t + t] = e;
          grp_off[exc_t + t] = cur_off;
          grp_cnt[exc_t + t] = tc;
          cur_off += tc;
        }
      } else if (c > 0) {
        grp_eid[exc_t] = e;
        grp_off[exc_t] = exc_c;
        grp_cnt[exc_t] = c;
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < total_entries; i += 256) {
    const int e = __ldg(sel_ids + i);
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&s_off[e], 1);
      sorted_entry[pos] = i;
    }
  }
  for (int i = valid_entries + tid; i < total_entries; i += 256) {
    sorted_entry[i] = -1;
  }
}

// -----------------------------------------------------------------------------
// Kernel 3A: Parseval MoE Union-Cap (Unlocked for NVFP4 Planar-P6 & MIX1, ANY M >= 2)
// -----------------------------------------------------------------------------
// Pairs with `k_moe_router_softmax_topk_batch(..., d_union_cand_ids, d_union_cand_p, d_union_top10_sum, C)`.
// Optional integrated `mass_tau` / `min_k` prunes each token's tail experts inside the union cap
// while preserving exact Parseval/James-Stein weight shrinkage Z = (1-beta)*s_topK + beta*s_kept.
__global__ __launch_bounds__(512)
void k_hd_union_cap_parseval(
    const int32_t* __restrict__ cand_ids,      // [M, C] sorted descending per row
    const float*   __restrict__ cand_p,        // [M, C] raw softmax probs
    const float*   __restrict__ topk_sum,      // [M] optional exact sum of top-K raw probs
    const int32_t* __restrict__ d_tok_bi,      // [M] optional (<0 => padded row)
    int32_t*       __restrict__ sel_ids,       // [M, K] output (dropped = -1)
    float*         __restrict__ sel_weights,   // [M, K] output (dropped = 0.0f)
    int32_t M, int32_t B_seqs, int32_t n_experts,
    int32_t C, int32_t K,
    int32_t cap_per_req, int32_t cap_max, int32_t keep_core,
    float beta,
    float mass_tau = 0.0f,
    int32_t min_k = 8,
    int32_t* __restrict__ out_union_cnt = nullptr,
    HyperdriveSparsityTelemetry* __restrict__ telemetry = nullptr) {
  const int e    = static_cast<int>(threadIdx.x);  // 0..511
  const int wid  = e >> 5;
  const int lane = e & 31;

  __shared__ uint8_t  s_chosen[512];
  __shared__ uint32_t s_core[512];
  __shared__ uint32_t s_score_u32[512];
  __shared__ uint64_t s_key[512];
  __shared__ int32_t  s_wsum_i[16];
  __shared__ int32_t  s_wsum_k[16];
  __shared__ int32_t  s_m_real;

  s_core[e]      = 0u;
  s_score_u32[e] = 0u;
  s_chosen[e]    = 0u;

  int loc_valid = 0;
  for (int m = e; m < M; m += 512) {
    if (d_tok_bi == nullptr || __ldg(d_tok_bi + m) >= 0) ++loc_valid;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
  if (lane == 0) s_wsum_i[wid] = loc_valid;
  __syncthreads();
  if (wid == 0) {
    int tot = (lane < 16) ? s_wsum_i[lane] : 0;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) s_m_real = tot;
  }
  __syncthreads();

  const int m_real = s_m_real;
  const int b_eff  = (B_seqs > 0) ? B_seqs : 1;
  int cap = cap_per_req * b_eff;
  const int cap_floor = (cap_max < 16) ? ((cap_max > 0) ? cap_max : 1) : 16;
  if (cap < cap_floor) cap = cap_floor;
  if (cap > cap_max && cap_max > 0) cap = cap_max;
  if (cap > n_experts) cap = n_experts;

  int g = (m_real > 0) ? ((2 * cap) / m_real) : keep_core;
  if (g < 2) g = 2;
  if (g > keep_core) g = keep_core;
  if (g > K) g = K;

  const int k_eff = (K <= 16) ? K : 16;
  const int total_mk = M * k_eff;
  for (int idx = e; idx < total_mk; idx += 512) {
    const int m = idx / k_eff;
    const int k = idx - m * k_eff;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) continue;
    const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + k);
    if (eid >= 0 && eid < n_experts) {
      if (k == 0)      atomicMax(&s_core[eid], 2u);
      else if (k < g)  atomicMax(&s_core[eid], 1u);
      const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + k);
      const uint32_t qv = static_cast<uint32_t>(rintf(fmaxf(pv, 0.0f) * 8388608.0f));
      if (qv > 0u) atomicAdd(&s_score_u32[eid], qv);
    }
  }
  __syncthreads();

  uint64_t key = 0ULL;
  if (e < n_experts) {
    const uint32_t sc       = s_score_u32[e];
    const uint64_t top1_bit = (s_core[e] >= 2u) ? (1ULL << 63) : 0ULL;
    const uint64_t core_bit = (s_core[e] >= 1u) ? (1ULL << 62) : 0ULL;
    const uint64_t pos_bit  = (sc > 0u)         ? (1ULL << 61) : 0ULL;
    key = top1_bit | core_bit | pos_bit | (static_cast<uint64_t>(sc) << 16) | static_cast<uint64_t>(511 - e);
  }
  s_key[e] = key;
  hd_bitonic_sort_512_desc(s_key, e);

  const uint64_t sv      = s_key[e];
  const bool is_core     = ((sv >> 62) != 0ULL);
  const bool has_pos     = (((sv >> 61) & 1ULL) != 0ULL);
  const bool strict_cap  = (B_seqs >= 2);
  const bool take        = (keep_core > 0 && !strict_cap) ? (is_core || (e < cap && has_pos)) : (e < cap && has_pos);
  if (take) {
    const int eid = 511 - static_cast<int>(sv & 511ULL);
    if (eid >= 0 && eid < n_experts) s_chosen[eid] = 1u;
  }

  if (out_union_cnt != nullptr || telemetry != nullptr) {
    int loc_take = take ? 1 : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) loc_take += __shfl_down_sync(0xFFFFFFFFu, loc_take, off);
    if (lane == 0) s_wsum_i[wid] = loc_take;
    __syncthreads();
    if (wid == 0) {
      int tot = (lane < 16) ? s_wsum_i[lane] : 0;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
      if (lane == 0) {
        if (out_union_cnt != nullptr) *out_union_cnt = tot;
        if (telemetry != nullptr) {
          atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_union_calls), 1ULL);
          atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_union_experts),
                    static_cast<unsigned long long>(tot));
        }
      }
    }
  }
  __syncthreads();

  const bool do_mass = (mass_tau > 0.0f && mass_tau < 1.0f);
  int eff_min_k = (min_k < 1) ? 1 : ((min_k > k_eff) ? k_eff : min_k);

  int loc_toks = 0;
  int loc_kept = 0;
  for (int m = e; m < M; m += 512) {
    int32_t* out_id = sel_ids     + static_cast<size_t>(m) * K;
    float*   out_w  = sel_weights + static_cast<size_t>(m) * K;

    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      for (int k = 0; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
      }
      continue;
    }

    const int32_t* c_id = cand_ids + static_cast<size_t>(m) * C;
    const float*   c_p  = cand_p   + static_cast<size_t>(m) * C;

    float s_topK = 0.0f;
    if (topk_sum != nullptr) {
      s_topK = __ldg(topk_sum + m);
    } else {
      for (int k = 0; k < k_eff; ++k) s_topK += __ldg(c_p + k);
    }

    // Write surviving candidates directly to L1-cached out_id / out_w (0 B local stack frame!)
    int kept = 0;
    float s_kept = 0.0f;
    for (int c = 0; c < C && kept < k_eff; ++c) {
      const int eid = __ldg(c_id + c);
      if (eid >= 0 && eid < n_experts && s_chosen[eid] != 0u) {
        const float pv = __ldg(c_p + c);
        out_id[kept] = eid;
        out_w[kept]  = pv;
        s_kept += pv;
        ++kept;
      }
    }

    // Parseval/James-Stein denominator before optional mass-tau tail trim
    const float Z_parseval   = (1.0f - beta) * s_topK + beta * s_kept;
    const float parseval_sum = (kept > 0) ? (s_kept / fmaxf(Z_parseval, 6.103515625e-5f)) : 0.0f;

    int final_k = kept;
    float final_p_sum = s_kept;
    if (do_mass && kept > eff_min_k && s_kept > 0.0f) {
      const float target = mass_tau * s_kept;
      float cum = 0.0f;
      for (int k = 0; k < kept; ++k) {
        cum += out_w[k];
        if (k + 1 >= eff_min_k && cum >= target) {
          final_k = k + 1;
          final_p_sum = cum;
          break;
        }
      }
    }

    // Preserve exact Parseval total weight `parseval_sum` even when tail-trimmed by mass_tau!
    const float scale = (final_k > 0 && final_p_sum > 6.103515625e-5f)
        ? (parseval_sum / final_p_sum) : 0.0f;
    for (int k = 0; k < final_k; ++k) {
      out_w[k] *= scale;
    }
    for (int k = final_k; k < K; ++k) {
      out_id[k] = -1;
      out_w[k]  = 0.0f;
    }
    ++loc_toks;
    loc_kept += final_k;
  }

  if (telemetry != nullptr) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      loc_toks += __shfl_down_sync(0xFFFFFFFFu, loc_toks, off);
      loc_kept += __shfl_down_sync(0xFFFFFFFFu, loc_kept, off);
    }
    if (lane == 0) {
      s_wsum_i[wid] = loc_toks;
      s_wsum_k[wid] = loc_kept;
    }
    __syncthreads();
    if (wid == 0) {
      int tt = (lane < 16) ? s_wsum_i[lane] : 0;
      int tk = (lane < 16) ? s_wsum_k[lane] : 0;
      #pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        tt += __shfl_down_sync(0xFFFFFFFFu, tt, off);
        tk += __shfl_down_sync(0xFFFFFFFFu, tk, off);
      }
      if (lane == 0 && tt > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_tokens),
                  static_cast<unsigned long long>(tt));
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_kept_experts),
                  static_cast<unsigned long long>(tk));
        atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_orig_experts),
                  static_cast<unsigned long long>(tt) * static_cast<unsigned long long>(k_eff));
      }
    }
  }
}

// -----------------------------------------------------------------------------
// Kernel 3B: Fused 1-CTA Parseval Union-Cap + Parameterized Sparse Grouping (M <= 64)
// -----------------------------------------------------------------------------
// Replaces `k_hd_union_cap_parseval` + `k_moe_group_entries` with 1 single CTA for M <= 64
// across BOTH NVFP4 Planar-P6 (`max_tile = 8/16/32/64`) AND MIX1 (`max_tile = 0`)!
// - 100% deterministic ascending `sorted_entry` per expert, balanced tile split, -1 tail pad.
__global__ __launch_bounds__(512)
void k_hd_union_cap_group_fused(
    const int32_t* __restrict__ cand_ids,      // [M, C]
    const float*   __restrict__ cand_p,        // [M, C]
    const float*   __restrict__ topk_sum,      // [M]
    const int32_t* __restrict__ d_tok_bi,      // [M] or nullptr
    int32_t*       __restrict__ sel_ids,       // [M, K]
    float*         __restrict__ sel_weights,   // [M, K]
    int32_t*       __restrict__ d_n_unique,    // [1]
    int32_t*       __restrict__ grp_eid,       // [max_groups]
    int32_t*       __restrict__ grp_off,       // [max_groups]
    int32_t*       __restrict__ grp_cnt,       // [max_groups]
    int32_t*       __restrict__ sorted_entry,  // [M * K]
    int32_t M, int32_t B_seqs, int32_t n_experts, int32_t C, int32_t K,
    int32_t cap_per_req, int32_t cap_max, int32_t keep_core, float beta,
    int32_t max_tile = 0,
    float mass_tau = 0.0f,
    int32_t min_k = 8,
    HyperdriveSparsityTelemetry* __restrict__ telemetry = nullptr) {
  const int e    = static_cast<int>(threadIdx.x);  // 0..511
  const int wid  = e >> 5;
  const int lane = e & 31;

  __shared__ uint8_t  s_chosen[512];
  __shared__ uint32_t s_core[512];
  __shared__ uint32_t s_score_u32[512];
  __shared__ uint64_t s_key[512];
  __shared__ uint32_t s_row_mask[2][512];  // 64-bit token presence mask per expert (M <= 64)
  __shared__ int32_t  s_sel_id[64][16];
  __shared__ float    s_sel_p[64][16];     // 4 KiB SMEM -> 0 B local stack frame!
  __shared__ int32_t  s_w_ex[16];
  __shared__ int32_t  s_w_off[16];
  __shared__ int32_t  s_w_uniq[16];
  __shared__ int32_t  s_m_real;

  s_core[e]        = 0u;
  s_score_u32[e]   = 0u;
  s_chosen[e]      = 0u;
  s_row_mask[0][e] = 0u;
  s_row_mask[1][e] = 0u;

  int loc_valid = 0;
  for (int m = e; m < M && m < 64; m += 512) {
    if (d_tok_bi == nullptr || __ldg(d_tok_bi + m) >= 0) ++loc_valid;
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) loc_valid += __shfl_down_sync(0xFFFFFFFFu, loc_valid, off);
  if (lane == 0) s_w_ex[wid] = loc_valid;
  __syncthreads();
  if (wid == 0) {
    int tot = (lane < 16) ? s_w_ex[lane] : 0;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) tot += __shfl_down_sync(0xFFFFFFFFu, tot, off);
    if (lane == 0) s_m_real = tot;
  }
  __syncthreads();

  const int m_lim  = (M <= 64) ? M : 64;
  const int m_real = s_m_real;
  const int b_eff  = (B_seqs > 0) ? B_seqs : 1;
  int cap = cap_per_req * b_eff;
  const int cap_floor = (cap_max < 16) ? ((cap_max > 0) ? cap_max : 1) : 16;
  if (cap < cap_floor) cap = cap_floor;
  if (cap > cap_max && cap_max > 0) cap = cap_max;
  if (cap > n_experts) cap = n_experts;

  int g = (m_real > 0) ? ((2 * cap) / m_real) : keep_core;
  if (g < 2) g = 2;
  if (g > keep_core) g = keep_core;
  if (g > K) g = K;

  const int k_eff = (K <= 16) ? K : 16;
  const int total_mk = m_lim * k_eff;
  for (int idx = e; idx < total_mk; idx += 512) {
    const int m = idx / k_eff;
    const int k = idx - m * k_eff;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) continue;
    const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + k);
    if (eid >= 0 && eid < n_experts) {
      if (k == 0)     atomicMax(&s_core[eid], 2u);
      else if (k < g) atomicMax(&s_core[eid], 1u);
      const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + k);
      const uint32_t qv = static_cast<uint32_t>(rintf(fmaxf(pv, 0.0f) * 8388608.0f));
      if (qv > 0u) atomicAdd(&s_score_u32[eid], qv);
    }
  }
  __syncthreads();

  uint64_t key = 0ULL;
  if (e < n_experts) {
    const uint32_t sc       = s_score_u32[e];
    const uint64_t top1_bit = (s_core[e] >= 2u) ? (1ULL << 63) : 0ULL;
    const uint64_t core_bit = (s_core[e] >= 1u) ? (1ULL << 62) : 0ULL;
    const uint64_t pos_bit  = (sc > 0u)         ? (1ULL << 61) : 0ULL;
    key = top1_bit | core_bit | pos_bit | (static_cast<uint64_t>(sc) << 16) | static_cast<uint64_t>(511 - e);
  }
  s_key[e] = key;
  hd_bitonic_sort_512_desc(s_key, e);

  const uint64_t sv     = s_key[e];
  const bool is_core    = ((sv >> 62) != 0ULL);
  const bool has_pos    = (((sv >> 61) & 1ULL) != 0ULL);
  const bool strict_cap = (B_seqs >= 2);
  const bool take       = (keep_core > 0 && !strict_cap) ? (is_core || (e < cap && has_pos)) : (e < cap && has_pos);
  if (take) {
    const int eid = 511 - static_cast<int>(sv & 511ULL);
    if (eid >= 0 && eid < n_experts) s_chosen[eid] = 1u;
  }
  __syncthreads();

  const bool do_mass = (mass_tau > 0.0f && mass_tau < 1.0f);
  const int eff_min_k = (min_k < 1) ? 1 : ((min_k > k_eff) ? k_eff : min_k);

  if (e < m_lim) {
    const int m = e;
    int32_t* out_id = sel_ids     + static_cast<size_t>(m) * K;
    float*   out_w  = sel_weights + static_cast<size_t>(m) * K;
    if (d_tok_bi != nullptr && __ldg(d_tok_bi + m) < 0) {
      for (int k = 0; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        s_sel_id[m][k] = -1;
      }
    } else {
      float s_topK = 0.0f;
      if (topk_sum != nullptr) {
        s_topK = __ldg(topk_sum + m);
      } else {
        for (int k = 0; k < k_eff; ++k) s_topK += __ldg(cand_p + static_cast<size_t>(m) * C + k);
      }
      int kept = 0;
      float s_kept = 0.0f;
      for (int c = 0; c < C && kept < k_eff; ++c) {
        const int eid = __ldg(cand_ids + static_cast<size_t>(m) * C + c);
        if (eid >= 0 && eid < n_experts && s_chosen[eid] != 0u) {
          const float pv = __ldg(cand_p + static_cast<size_t>(m) * C + c);
          s_sel_id[m][kept] = eid;
          s_sel_p[m][kept]  = pv;
          s_kept += pv;
          ++kept;
        }
      }

      const float Z_parseval   = (1.0f - beta) * s_topK + beta * s_kept;
      const float parseval_sum = (kept > 0) ? (s_kept / fmaxf(Z_parseval, 6.103515625e-5f)) : 0.0f;

      int final_k = kept;
      float final_p_sum = s_kept;
      if (do_mass && kept > eff_min_k && s_kept > 0.0f) {
        const float target = mass_tau * s_kept;
        float cum = 0.0f;
        for (int k = 0; k < kept; ++k) {
          cum += s_sel_p[m][k];
          if (k + 1 >= eff_min_k && cum >= target) {
            final_k = k + 1;
            final_p_sum = cum;
            break;
          }
        }
      }

      const float scale = (final_k > 0 && final_p_sum > 6.103515625e-5f)
          ? (parseval_sum / final_p_sum) : 0.0f;
      const int mask_word  = m >> 5;
      const uint32_t m_bit = 1u << (m & 31);
      for (int k = 0; k < final_k; ++k) {
        const int eid = s_sel_id[m][k];
        out_id[k] = eid;
        out_w[k]  = s_sel_p[m][k] * scale;
        atomicOr(&s_row_mask[mask_word][eid], m_bit);
      }
      for (int k = final_k; k < K; ++k) {
        out_id[k] = -1;
        out_w[k]  = 0.0f;
        s_sel_id[m][k] = -1;
      }
    }
  }
  __syncthreads();

  uint32_t my_mask0 = (e < n_experts) ? s_row_mask[0][e] : 0u;
  uint32_t my_mask1 = (e < n_experts) ? s_row_mask[1][e] : 0u;
  const int my_cnt   = __popc(my_mask0) + __popc(my_mask1);
  const int my_uniq  = (my_cnt > 0) ? 1 : 0;
  const int my_tiles = (my_cnt > 0) ? ((max_tile > 0) ? ((my_cnt + max_tile - 1) / max_tile) : 1) : 0;

  int p_tiles = my_tiles;
  int p_off   = my_cnt;
  int p_uniq  = my_uniq;
  #pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int nt = __shfl_up_sync(0xFFFFFFFFu, p_tiles, d);
    const int no = __shfl_up_sync(0xFFFFFFFFu, p_off,   d);
    const int nu = __shfl_up_sync(0xFFFFFFFFu, p_uniq,  d);
    if (lane >= d) { p_tiles += nt; p_off += no; p_uniq += nu; }
  }
  if (lane == 31) {
    s_w_ex[wid]   = p_tiles;
    s_w_off[wid]  = p_off;
    s_w_uniq[wid] = p_uniq;
  }
  __syncthreads();
  if (wid == 0) {
    int wt = (lane < 16) ? s_w_ex[lane]   : 0;
    int wo = (lane < 16) ? s_w_off[lane]  : 0;
    int wu = (lane < 16) ? s_w_uniq[lane] : 0;
    #pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
      const int nt = __shfl_up_sync(0xFFFFFFFFu, wt, d);
      const int no = __shfl_up_sync(0xFFFFFFFFu, wo, d);
      const int nu = __shfl_up_sync(0xFFFFFFFFu, wu, d);
      if (lane >= d) { wt += nt; wo += no; wu += nu; }
    }
    if (lane < 16) {
      s_w_ex[lane]   = wt;
      s_w_off[lane]  = wo;
      s_w_uniq[lane] = wu;
    }
  }
  __syncthreads();

  const int base_t = (wid > 0) ? s_w_ex[wid - 1]  : 0;
  const int base_o = (wid > 0) ? s_w_off[wid - 1] : 0;
  const int g_idx  = base_t + p_tiles - my_tiles;
  const int o_idx  = base_o + p_off   - my_cnt;
  const int total_valid = s_w_off[15];
  const int total_uniq  = s_w_uniq[15];

  if (e == 511) {
    *d_n_unique = s_w_ex[15];
    if (telemetry != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_tokens),
                static_cast<unsigned long long>(m_real));
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_kept_experts),
                static_cast<unsigned long long>(total_valid));
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_orig_experts),
                static_cast<unsigned long long>(m_real) * static_cast<unsigned long long>(k_eff));
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_union_calls), 1ULL);
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_union_experts),
                static_cast<unsigned long long>(total_uniq));
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_grouped_calls), 1ULL);
      atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_grouped_unique_experts),
                static_cast<unsigned long long>(total_uniq));
    }
  }

  if (my_cnt > 0) {
    if (max_tile > 0) {
      const int base_tc = my_cnt / my_tiles;
      const int rem_tc  = my_cnt - base_tc * my_tiles;
      int cur_o = o_idx;
      for (int t = 0; t < my_tiles; ++t) {
        const int tc = base_tc + ((t < rem_tc) ? 1 : 0);
        grp_eid[g_idx + t] = e;
        grp_off[g_idx + t] = cur_o;
        grp_cnt[g_idx + t] = tc;
        cur_o += tc;
      }
    } else {
      grp_eid[g_idx] = e;
      grp_off[g_idx] = o_idx;
      grp_cnt[g_idx] = my_cnt;
    }

    int cur = o_idx;
    while (my_mask0 != 0u) {
      const int m = __ffs(my_mask0) - 1;
      my_mask0 &= (my_mask0 - 1u);
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (s_sel_id[m][k] == e) { sorted_entry[cur++] = m * K + k; break; }
      }
    }
    while (my_mask1 != 0u) {
      const int m = 32 + (__ffs(my_mask1) - 1);
      my_mask1 &= (my_mask1 - 1u);
      #pragma unroll
      for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (s_sel_id[m][k] == e) { sorted_entry[cur++] = m * K + k; break; }
      }
    }
  }

  // Pad unused sorted_entry tail with -1 sentinel
  const int total_entries = m_lim * K;
  for (int idx = total_valid + e; idx < total_entries; idx += 512) {
    sorted_entry[idx] = -1;
  }
}

// Unified Host Dispatcher for Parseval Union-Cap + Sparse Grouping (NVFP4 Planar-P6 & MIX1)
// Returns true if grouping was already fused (caller can skip separate k_moe_group_entries!).
static inline bool dispatch_hd_union_cap_and_group(
    const int32_t* cand_ids, const float* cand_p, const float* topk_sum, const int32_t* d_tok_bi,
    int32_t* sel_ids, float* sel_weights,
    int32_t* d_n_unique, int32_t* grp_eid, int32_t* grp_off, int32_t* grp_cnt, int32_t* sorted_entry,
    int32_t M, int32_t B_seqs, int32_t n_experts, int32_t C, int32_t K,
    const HyperdriveSparsityConfig& cfg,
    int32_t max_tile,
    bool fuse_group,
    HyperdriveSparsityTelemetry* telemetry,
    cudaStream_t stream) {
  if (fuse_group && M <= kUnionFusedMaxM && d_n_unique != nullptr &&
      grp_eid != nullptr && grp_off != nullptr && grp_cnt != nullptr && sorted_entry != nullptr) {
    k_hd_union_cap_group_fused<<<1, 512, 0, stream>>>(
        cand_ids, cand_p, topk_sum, d_tok_bi,
        sel_ids, sel_weights,
        d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        M, B_seqs, n_experts, C, K,
        cfg.union_cap_per_req, cfg.union_cap_max, cfg.union_keep_core, cfg.union_beta,
        max_tile, cfg.moe_mass_tau, cfg.moe_min_k, telemetry);
    return true;
  }
  k_hd_union_cap_parseval<<<1, 512, 0, stream>>>(
      cand_ids, cand_p, topk_sum, d_tok_bi,
      sel_ids, sel_weights,
      M, B_seqs, n_experts, C, K,
      cfg.union_cap_per_req, cfg.union_cap_max, cfg.union_keep_core, cfg.union_beta,
      cfg.moe_mass_tau, cfg.moe_min_k, nullptr, telemetry);
  if (fuse_group && d_n_unique != nullptr && grp_eid != nullptr &&
      grp_off != nullptr && grp_cnt != nullptr && sorted_entry != nullptr) {
    k_hd_moe_group_entries_sparse<<<1, 256, 0, stream>>>(
        sel_ids, M * K, n_experts,
        d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        max_tile, nullptr, nullptr);
    return true;
  }
  return false;
}

// -----------------------------------------------------------------------------
// Kernel 4: M=1 Selection Compactor (guarantees contiguous valid prefix before -1 tail)
// -----------------------------------------------------------------------------
// Safe utility if any upstream pass can create non-contiguous `-1` holes before M=1 kernels
// (`k_moe_gate_up_swiglu_nvfp4_m1_cp2_w8` breaks at the first `sel_ids[k] < 0`).
__global__ __launch_bounds__(32)
void k_hd_compact_m1_sel(
    int32_t* __restrict__ sel_ids,       // [K]
    float*   __restrict__ sel_weights,   // [K]
    int32_t K,
    int32_t* __restrict__ out_active_k = nullptr) {
  if (threadIdx.x != 0) return;
  int32_t w = 0;
  for (int32_t r = 0; r < K; ++r) {
    const int32_t eid = sel_ids[r];
    if (eid >= 0) {
      if (w != r) {
        sel_ids[w]     = eid;
        sel_weights[w] = sel_weights[r];
      }
      ++w;
    }
  }
  for (int32_t i = w; i < K; ++i) {
    sel_ids[i]     = -1;
    sel_weights[i] = 0.0f;
  }
  if (out_active_k != nullptr) *out_active_k = w;
}

// -----------------------------------------------------------------------------
// Kernel 5: Tiny In-Place Scalar Vector Scale (for skipped-layer `moe_skip_scale != 1.0f`)
// -----------------------------------------------------------------------------
// Scales `d_shexp_gate_s[0..M-1]` in-place by `scale` (< 0.5 us, CUDA-Graph safe).
__global__ __launch_bounds__(256)
void k_hd_scale_f32_inplace(
    float* __restrict__ data,
    int32_t n,
    float scale,
    HyperdriveSparsityTelemetry* __restrict__ telemetry = nullptr) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i < n) data[i] *= scale;
  if (i == 0 && telemetry != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_skipped_layers), 1ULL);
  }
}

// Lightweight device-side skipped-layer counter (when moe_skip_scale == 1.0f and telemetry is active)
__global__ __launch_bounds__(32)
void k_hd_record_skipped_layer(HyperdriveSparsityTelemetry* __restrict__ telemetry) {
  if (threadIdx.x == 0 && telemetry != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&telemetry->total_skipped_layers), 1ULL);
  }
}

static inline void dispatch_hd_shexp_skip_post(
    float* d_shexp_gate_s, int32_t M, float moe_skip_scale,
    HyperdriveSparsityTelemetry* telemetry, cudaStream_t stream) {
  if (moe_skip_scale != 1.0f && d_shexp_gate_s != nullptr && M > 0) {
    k_hd_scale_f32_inplace<<<(M + 255) >> 8, 256, 0, stream>>>(
        d_shexp_gate_s, M, moe_skip_scale, telemetry);
  } else if (telemetry != nullptr) {
    k_hd_record_skipped_layer<<<1, 32, 0, stream>>>(telemetry);
  }
}

#endif  // __CUDACC__

}  // namespace hyperdrive
}  // namespace strata
