// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_lmhead_0kl_turbo.cuh (inside namespace glimmer_lmhead_0kl).
// =============================================================================
// 0. Model & Contract Constants
// =============================================================================
static constexpr int32_t kGlimmerVocab            = 202048;
static constexpr int32_t kGlimmerHidden           = 6656;
static constexpr float   kGlimmerOutputMultiplier = 0.19611613513818404f;  // 1 / sqrt(6656/256)
static constexpr float   kGlimmerLogitSoftcap     = 20.0f;

static constexpr int32_t kFrSpecDefaultStaticVocab = 32768;
static constexpr int32_t kFrSpecMaxDynPromptTokens = 1024;
static constexpr int32_t kFrSpecMaxTopK            = 16;
static constexpr int32_t kFrSpecMaxM               = 16;

static constexpr int32_t kWarpPdaMaxActiveRows     = 4096;
static constexpr int32_t kWarpPdaMaxM              = 64;          // Expanded 16 -> 64 for Tree-32/48/64 Hyper-Flash!
static constexpr int32_t kWarpPdaFilterTopK        = 64;          // Exact certified Top-64 support for 0-spill filtered sampling
static constexpr int32_t kWarpPdaFilterMaxCtas     = 170;         // <= 256 so Stage-2 runs 1 thread/CTA (64 loads total, <3 us!)
static constexpr int32_t kWarpPdaSampleMaxCtas     = 512;         // Exact 2 CTAs/SM on 170-SM RTX 5090 (340 CTAs, 0 wave tail!)
static constexpr uint32_t kWarpPdaPhiloxTagExpRace = 0x57504442u; // "WPDB" matches glimmer_warppda_graph::kPhiloxTagExpRace

// Layout-identical POD mirror of glimmer_warppda_graph::WarpPdaGreedyPartial (16 B)
struct alignas(16) WarpPdaGreedyOut {
  float    best_val;
  int32_t  best_idx;
  uint32_t has_valid;
  uint32_t pad;
};
static_assert(sizeof(WarpPdaGreedyOut) == 16 && alignof(WarpPdaGreedyOut) == 16,
              "WarpPdaGreedyOut must be 16 B");

// Layout-identical POD mirror of glimmer_warppda_graph::WarpPdaSamplePartial (32 B)
struct alignas(16) WarpPdaSampleOut {
  float    max_s;
  float    sum_e;
  float    g_all_score;
  float    g_excl_score;
  float    draft_scaled;
  int32_t  g_all_idx;
  int32_t  g_excl_idx;
  uint32_t flags;
};
static_assert(sizeof(WarpPdaSampleOut) == 32 && alignof(WarpPdaSampleOut) == 16,
              "WarpPdaSampleOut must be 32 B");

// Per-CTA online LSE + valid count + draft logit partial for Certified Top-64 Filtered Sampling (24 B)
struct alignas(8) WarpPdaFilterLsePartial {
  float    max_s;
  float    sum_e;
  uint32_t valid_cnt;
  float    draft_lg;
  uint32_t flags;     // bit 0: has_valid, bit 1: draft_found
  uint32_t pad;
};
static_assert(sizeof(WarpPdaFilterLsePartial) == 24 && alignof(WarpPdaFilterLsePartial) == 8,
              "WarpPdaFilterLsePartial must be 24 B");

// Runtime env-overridable sparse union cap (default 4096 preserves legacy overflow contract;
// set NEUTR_LMHEAD_SPARSE_CAP=8192 or 16384 to avoid spilling constrained tool-call/JSON unions
// to full [16, 202048] FP32 logits). Strictly 0.0 KL: overflow always triggers full-vocab fallback.
static inline int32_t resolve_warppda_sparse_cap(int32_t override_cap = 0) noexcept {
  int32_t cap = kWarpPdaMaxActiveRows;
  if (override_cap > 0) {
    cap = override_cap;
  } else if (const char* ev = std::getenv("NEUTR_LMHEAD_SPARSE_CAP")) {
    char* end = nullptr;
    const long parsed = std::strtol(ev, &end, 10);
    if (end != ev && parsed > 0) {
      cap = (parsed > kGlimmerVocab) ? kGlimmerVocab : static_cast<int32_t>(parsed);
    }
  }
  if (cap < 1) cap = 1;
  if (cap > kGlimmerVocab) cap = kGlimmerVocab;
  return cap;
}

static inline bool warppda_async_dispatch_enabled() noexcept {
  const char* ev = std::getenv("NEUTR_LMHEAD_ASYNC_DISPATCH");
  if (ev == nullptr || ev[0] == '\0') return true;
  return !(ev[0] == '0' && ev[1] == '\0');
}

static constexpr int32_t kOnlineVerifyMaxM         = 64;
static constexpr int32_t kOnlineVerifyMaxBytes     = 128 * 1024;  // 128 KiB partial budget (fills high-SM GPUs at M=64!)
static constexpr int32_t kOnlineVerifyMaxNTiles64  = 248;         // 64 * 248 * 8B = 126,976 B (< 128 KiB!)
static constexpr int32_t kOnlineVerifyMaxNTilesCap = 680;         // Max partials slot count for M <= 16 (<= 128 KiB!)

static constexpr float   kNegInfSentinel           = -3.402823466e+38f;
#if GLIMMER_LM0KL_HAS_COND_GRAPH
using CondHandle_t = cudaGraphConditionalHandle;
#else
using CondHandle_t = uint64_t;
#endif

enum class WeightLayout : uint8_t {
  ROW_MAJOR = 0,  // ModelOpt row-major: q [V, K/2] U8 + s [V, K/16] UE4M3
  TILED_P8  = 1,  // Blackwell Warp-Direct Planar-8 (Nvfp4Matrix, is_p6 == 0)
  TILED_P6  = 2,  // Blackwell Warp-Direct Planar-P6 (Nvfp4Matrix, is_p6 == 1)
};

// Strict 8-byte aligned (value, token_id) pair for partial reductions
struct alignas(8) ValIdx {
  float   val;
  int32_t idx;
};
static_assert(sizeof(ValIdx) == 8 && alignof(ValIdx) == 8, "ValIdx must be 8B aligned");

// Zero-copy weight descriptor supporting Row-Major, Planar-8, and Planar-P6
struct LmWeightView {
  const uint8_t* q_ptr        = nullptr;
  const uint8_t* s_ptr        = nullptr;
  int32_t        V            = 0;
  int32_t        K            = 0;
  int32_t        n_row_tiles  = 0;  // (V + 15) / 16
  int32_t        n_k128_tiles = 0;  // (K + 127) / 128
  int32_t        n_k256_tiles = 0;  // (K + 255) / 256
  float          scale_2      = 1.0f;
  WeightLayout   layout       = WeightLayout::ROW_MAJOR;
  uint8_t        p6_base_off  = 0u;
  uint8_t        is_sm86_stride4 = 0u;

  static inline LmWeightView from_row_major(
      const uint8_t* q_data,
      const uint8_t* s_data,
      int32_t        vocab,
      int32_t        hidden,
      float          s2) noexcept {
    LmWeightView v{};
    v.q_ptr        = q_data;
    v.s_ptr        = s_data;
    v.V            = vocab;
    v.K            = hidden;
    v.n_row_tiles  = (vocab + 15) >> 4;
    v.n_k128_tiles = (hidden + 127) >> 7;
    v.n_k256_tiles = (hidden + 255) >> 8;
    v.scale_2      = s2;
    v.layout       = WeightLayout::ROW_MAJOR;
    v.p6_base_off  = 0u;
    return v;
  }

  static inline LmWeightView from_planar(
      const uint8_t* q_tiles,
      const uint8_t* s_tiles,
      int32_t        vocab,
      int32_t        hidden,
      float          s2,
      bool           is_p6,
      uint8_t        p6_base_off) noexcept {
    LmWeightView v{};
    v.q_ptr        = q_tiles;
    v.s_ptr        = s_tiles;
    v.V            = vocab;
    v.K            = hidden;
    v.n_row_tiles  = (vocab + 15) >> 4;
    v.n_k128_tiles = (hidden + 127) >> 7;
    v.n_k256_tiles = (hidden + 255) >> 8;
    v.scale_2      = s2;
    v.layout       = is_p6 ? WeightLayout::TILED_P6 : WeightLayout::TILED_P8;
    v.p6_base_off  = p6_base_off;
    return v;
  }

  // Duck-typed zero-copy adapter for glimmer_tc::Nvfp4Matrix
  template <typename Nvfp4MatrixT>
  static inline LmWeightView from_nvfp4_matrix(const Nvfp4MatrixT& m) noexcept {
    LmWeightView v{};
    v.q_ptr        = m.q_tiles;
    v.s_ptr        = m.s_tiles;
    v.V            = m.N;
    v.K            = m.K;
    v.n_row_tiles  = m.n_row_tiles;
    v.n_k128_tiles = m.n_k128_tiles;
    v.n_k256_tiles = m.n_k256_tiles;
    v.scale_2      = m.uniform_scale_2;
    v.layout       = m.is_p6 ? WeightLayout::TILED_P6 : WeightLayout::TILED_P8;
    v.p6_base_off  = m.p6_base_off;
    v.is_sm86_stride4 = m.is_sm86_stride4;
    return v;
  }

  inline size_t weight_bytes() const noexcept {
    if (layout == WeightLayout::ROW_MAJOR) {
      return static_cast<size_t>(V) * static_cast<size_t>((K >> 1) + (K >> 4));
    }
    const size_t qb = static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_k128_tiles) * 1024ull;
    const size_t sb = static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_k256_tiles) *
                      (layout == WeightLayout::TILED_P6 ? 192ull : 256ull);
    return qb + sb;
  }
};

