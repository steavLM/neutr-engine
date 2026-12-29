// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_spec_devloop.cuh (inside namespace glimmer).

}  // temporarily close namespace glimmer for global-scope mailbox declarations
#include "../../common/neutr_grammar_mailbox.cuh"
namespace glimmer {

// ============================================================================
// 0. Compile-Time Constants & Stateless Fixed-Randomness PRNG (`philox_u01`)
// ============================================================================

static constexpr int32_t kSpecMaxBatch       = 64;
static constexpr int32_t kSpecMaxDraftK      = kGlimmerDraftK;                   // 15
static constexpr int32_t kSpecBlockStride    = kGlimmerBlockSize;                // 16
static constexpr int32_t kSpecCascadeNodes   = glimmer_cascade::kTree32Nodes;    // 32
static constexpr int32_t kSpecTree64Nodes    = glimmer_tree64::kTree64MaxNodes;  // 64
static constexpr int32_t kSpecMaxVerifyNodes = glimmer_tree64::kTree64MaxNodes;  // 64
static constexpr int32_t kSpecTreeNodes      = glimmer_okc::kTreeNodes;          // 16
static constexpr int32_t kSpecMaxCands       = glimmer_okc::kMaxCands;           // 16
static constexpr int32_t kSpecMaxStopIds     = GLIMMER_MAX_EOS_TOKENS;           // 8
static constexpr float   kSpecGreedyTempEps  = 1.0e-5f;  // A3C2-P1-1: unified greedy eps across flash.cu / coldprose / devloop

// Stateless fixed-randomness uniform strictly in (0, 1), bit-exact with
// glimmer_okc::stateless_u01 used inside ZE/MZE tree build & verify kernels.
__host__ __device__ __forceinline__ double philox_u01_f64(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  return glimmer_okc::stateless_u01_f64(req_seed, abs_pos, tok_id);
}

__host__ __device__ __forceinline__ float philox_u01(
    uint64_t req_seed, int32_t abs_pos, int32_t tok_id) noexcept {
  return glimmer_okc::stateless_u01(req_seed, abs_pos, tok_id);
}

namespace spec_devloop_detail {

__host__ __device__ __forceinline__ uint64_t next_rng_u64(uint64_t& state) noexcept {
  state += 0x9e3779b97f4a7c15ULL;
  return glimmer_okc::splitmix64(state);
}

__host__ __device__ __forceinline__ float u64_to_u01_f32(uint64_t r) noexcept {
  const double d = (static_cast<double>(r >> 11) + 0.5) * 1.1102230246251565e-16;
  const float  u = static_cast<float>(d);
  return (u < 1.0e-7f) ? 1.0e-7f : ((u > 0.99999994f) ? 0.99999994f : u);
}

__device__ __forceinline__ int32_t clamp_valid_tok(int32_t tok, int32_t vocab_size) noexcept {
  return (tok >= 0 && tok < vocab_size) ? tok : 0;
}

__device__ __forceinline__ bool is_stop_token_dev(
    int32_t tok, const int32_t* __restrict__ stop_ids, int32_t n_stop_ids) noexcept {
  if (stop_ids == nullptr || n_stop_ids <= 0) return false;
  const int32_t lim = (n_stop_ids < kSpecMaxStopIds) ? n_stop_ids : kSpecMaxStopIds;
  for (int32_t i = 0; i < lim; ++i) {
    if (__ldg(stop_ids + i) == tok) return true;
  }
  return false;
}

__device__ __forceinline__ void apply_min_p_filter(
    const float* __restrict__ logits,
    int32_t V,
    double inv_t,
    float min_p,
    glimmer_okc::okc_detail::RowSoftmaxInfo& info,
    double* s_f64) noexcept {
  if (!(min_p > 0.0f && min_p < 1.0f) || !(info.Z > 0.0)) return;
  const float thresh_f = static_cast<float>(info.row_max + log(static_cast<double>(min_p)) / inv_t);
  const uint32_t min_p_key = glimmer_okc::okc_detail::float_to_ord_u32(thresh_f);
  if (min_p_key <= info.tau_key) return;
  const uint32_t max_k = glimmer_okc::okc_detail::float_to_ord_u32(static_cast<float>(info.row_max));
  info.tau_key = (min_p_key < max_k) ? min_p_key : max_k;
  const int tid  = threadIdx.x;
  const int bdim = blockDim.x;
  double lz = 0.0;
  for (int32_t v = tid; v < V; v += bdim) {
    const float lv = __ldg(logits + v);
    if (glimmer_okc::okc_detail::float_to_ord_u32(lv) >= info.tau_key) {
      lz += exp((static_cast<double>(lv) - info.row_max) * inv_t);
    }
  }
  info.Z = glimmer_okc::okc_detail::cta_reduce_sum_f64(lz, s_f64);
}

__device__ __forceinline__ void atomic_add_u64(uint64_t* ptr, uint64_t val) noexcept {
  if (val != 0ULL) {
    atomicAdd(reinterpret_cast<unsigned long long*>(ptr), static_cast<unsigned long long>(val));
  }
}

}  // namespace spec_devloop_detail

// ============================================================================
// 0b. Pure Host+Device CascadeDF2 M=32 Policy & Provisional Penalty Prefix Helpers
// ============================================================================

struct CascadeRuntimePolicy {
  bool    allow_m32           = true;   // NEUTR_CASCADE_M32=0|1
  bool    margin_overridden   = false;
  bool    min_pt_overridden   = false;
  bool    min_e1_overridden   = false;
  float   hysteresis_margin   = 0.12f;  // NEUTR_CASCADE_M32_MARGIN
  float   min_m32_ratio       = 1.35f;  // NEUTR_CASCADE_MIN_RATIO (unmeasured M=32/M=16 floor)
  float   min_p_tail_override = -1.0f;  // NEUTR_CASCADE_MIN_P_TAIL
  float   min_e1_override     = -1.0f;  // NEUTR_CASCADE_MIN_E1
  float   t_draft_ms_override = -1.0f;  // NEUTR_CASCADE_TDRAFT_MS
  float   t_ver16_ms_override = -1.0f;  // NEUTR_CASCADE_TVER16_MS
  float   t_ver32_ms_override = -1.0f;  // NEUTR_CASCADE_TVER32_MS
  int32_t tail_window         = 3;      // NEUTR_CASCADE_TAIL_WINDOW (trailing geomean, avoids 1-tok spike)
  int32_t min_warmup_m16      = 2;      // NEUTR_CASCADE_M32_WARMUP (measure real M=16 before M=32)
};

static inline bool spec_parse_env_float(const char* name, float& out_val) noexcept {
  const char* ev = std::getenv(name);
  if (ev == nullptr || ev[0] == '\0') return false;
  char* end = nullptr;
  const float v = std::strtof(ev, &end);
  if (end == ev || !std::isfinite(v)) return false;
  out_val = v;
  return true;
}

static inline bool spec_parse_env_int(const char* name, int32_t& out_val) noexcept {
  const char* ev = std::getenv(name);
  if (ev == nullptr || ev[0] == '\0') return false;
  char* end = nullptr;
  const long v = std::strtol(ev, &end, 10);
  if (end == ev) return false;
  out_val = static_cast<int32_t>(v);
  return true;
}

static inline CascadeRuntimePolicy resolve_cascade_runtime_policy() noexcept {
  CascadeRuntimePolicy p{};
  const auto& hw_p = glimmer_hw::glimmer_device_profile();
  const bool is_high_sm_bw = (hw_p.sm_arch_tag >= 120 && hw_p.num_sms > 64);
  p.hysteresis_margin = is_high_sm_bw ? 0.01f : 0.08f;
  if (is_high_sm_bw) {
    p.min_m32_ratio  = 1.10f;
    p.min_warmup_m16 = 1;
  }

  if (const char* ev = std::getenv("NEUTR_CASCADE_M32")) {
    if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0 || std::strcmp(ev, "false") == 0) {
      p.allow_m32 = false;
    } else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0 || std::strcmp(ev, "true") == 0) {
      p.allow_m32 = true;
    }
  }
  float fv = 0.0f;
  if (spec_parse_env_float("NEUTR_CASCADE_M32_MARGIN", fv)) {
    p.hysteresis_margin = std::max<float>(0.0f, std::min<float>(fv, 2.0f));
    p.margin_overridden = true;
  }
  if (spec_parse_env_float("NEUTR_CASCADE_MIN_RATIO", fv)) {
    p.min_m32_ratio = std::max<float>(1.0f, std::min<float>(fv, 5.0f));
  }
  if (spec_parse_env_float("NEUTR_CASCADE_MIN_P_TAIL", fv)) {
    p.min_p_tail_override = std::max<float>(0.0f, std::min<float>(fv, 1.0f));
    p.min_pt_overridden   = true;
  }
  if (spec_parse_env_float("NEUTR_CASCADE_MIN_E1", fv)) {
    p.min_e1_override   = std::max<float>(0.0f, std::min<float>(fv, 16.0f));
    p.min_e1_overridden = true;
  }
  if (spec_parse_env_float("NEUTR_CASCADE_TDRAFT_MS", fv) && fv > 0.05f && fv < 500.0f) {
    p.t_draft_ms_override = fv;
  }
  if (spec_parse_env_float("NEUTR_CASCADE_TVER16_MS", fv) && fv > 0.5f && fv < 5000.0f) {
    p.t_ver16_ms_override = fv;
  }
  if (spec_parse_env_float("NEUTR_CASCADE_TVER32_MS", fv) && fv > 0.5f && fv < 5000.0f) {
    p.t_ver32_ms_override = fv;
  }
  int32_t iv = 0;
  if (spec_parse_env_int("NEUTR_CASCADE_TAIL_WINDOW", iv)) {
    p.tail_window = std::max<int32_t>(1, std::min<int32_t>(iv, kSpecMaxDraftK));
  }
  if (spec_parse_env_int("NEUTR_CASCADE_M32_WARMUP", iv)) {
    p.min_warmup_m16 = std::max<int32_t>(0, std::min<int32_t>(iv, 64));
  }
  return p;
}

// Guarded CascadeDF2 EMA updater: snaps on the first real observation, uses a faster
// warmup alpha (0.25) for the first 8 samples, and prevents unmeasured M=32 latency
// from inverting/collapsing down onto live M=16 latency (fixes over-promotion bias).
__host__ __device__ __forceinline__ void cascade_update_lat_ema_guarded(
    float&    t_draft_ms,
    float&    t_ver16_ms,
    float&    t_ver32_ms,
    float     base_alpha,
    uint32_t& m16_obs,
    uint32_t& m32_obs,
    uint32_t& draft_obs,
    float     obs_draft_ms,
    float     obs_ver16_ms,
    float     obs_ver32_ms,
    float     min_unmeasured_ratio) noexcept {
  const float steady_a = (base_alpha < 1.0e-3f) ? 1.0e-3f : ((base_alpha > 0.5f) ? 0.5f : base_alpha);
  if (obs_draft_ms > 0.05f && obs_draft_ms < 500.0f) {
    if (draft_obs == 0u) {
      t_draft_ms = obs_draft_ms;
    } else {
      const float a = (draft_obs < 8u) ? ((steady_a > 0.25f) ? steady_a : 0.25f) : steady_a;
      t_draft_ms = (1.0f - a) * t_draft_ms + a * obs_draft_ms;
    }
    if (draft_obs < 0xFFFFFFFFu) ++draft_obs;
  }
  if (obs_ver16_ms > 0.5f && obs_ver16_ms < 5000.0f) {
    if (m16_obs == 0u) {
      t_ver16_ms = obs_ver16_ms;
    } else {
      const float a = (m16_obs < 8u) ? ((steady_a > 0.25f) ? steady_a : 0.25f) : steady_a;
      t_ver16_ms = (1.0f - a) * t_ver16_ms + a * obs_ver16_ms;
    }
    if (m16_obs < 0xFFFFFFFFu) ++m16_obs;
  }
  if (obs_ver32_ms > 0.5f && obs_ver32_ms < 5000.0f) {
    if (m32_obs == 0u) {
      t_ver32_ms = obs_ver32_ms;
    } else {
      const float a = (m32_obs < 8u) ? ((steady_a > 0.25f) ? steady_a : 0.25f) : steady_a;
      t_ver32_ms = (1.0f - a) * t_ver32_ms + a * obs_ver32_ms;
    }
    if (m32_obs < 0xFFFFFFFFu) ++m32_obs;
  }
  const float ratio_floor = (min_unmeasured_ratio < 1.0f) ? 1.0f : min_unmeasured_ratio;
  const float min_v32 = (m32_obs == 0u) ? (t_ver16_ms * ratio_floor) : t_ver16_ms;
  if (t_ver32_ms < min_v32) {
    t_ver32_ms = min_v32;
  }
}

// Strict M=32 promotion guard (0.0 KL: only chooses between M=16 and M=32 verify budgets).
// Fixes:
//   - stale/clamped t_ver32_ms bias (enforces min_ratio until >= 4 real M=32 timings)
//   - unguarded M32_SAM_EXTEND (adds e1/p_tail floors + remaining-budget cap)
//   - short/changing burst tail latency (requires min_warmup_m16 real M=16 timings + rem > 16)
__host__ __device__ __forceinline__ int32_t cascade_eval_m32_guard(
    int32_t  raw_mode,
    float    e1,
    float    e2_est,
    float    s_tail,
    float    p_tail,
    int32_t  sam_match_len,
    float    t_draft,
    float    t_ver16,
    float    t_ver32,
    uint32_t m16_obs,
    uint32_t m32_obs,
    int32_t  rem_tokens,
    bool     allow_m32,
    float    hyst_margin,
    float    min_ratio,
    float    min_p_tail,
    float    min_e1,
    float    sam_accept_prior,
    int32_t  sam_min_match_len,
    uint32_t min_warmup_m16) noexcept {
  if (!allow_m32 || raw_mode == 0) return 0;
  // Require > 24 remaining tokens so M=32 never causes a tail-latency spike on short tool-call tails.
  if (rem_tokens >= 0 && rem_tokens <= (kSpecBlockStride + 8)) return 0;
  if (min_warmup_m16 > 0u && m16_obs < min_warmup_m16) return 0;

  const float ratio_floor = (min_ratio < 1.0f) ? 1.0f : min_ratio;
  const float eff_v32 = (m32_obs < 4u)
      ? ((t_ver32 > t_ver16 * ratio_floor) ? t_ver32 : (t_ver16 * ratio_floor))
      : ((t_ver32 > t_ver16) ? t_ver32 : t_ver16);
  const float t_1hop = ((t_draft + t_ver16) > 1.0e-3f) ? (t_draft + t_ver16) : 1.0e-3f;
  const float rem_cap = (rem_tokens >= 0) ? static_cast<float>(rem_tokens) : 1.0e9f;
  const float clamped_e1 = (e1 > 0.0f) ? e1 : 0.0f;
  const float eff_e1 = (clamped_e1 < rem_cap) ? clamped_e1 : rem_cap;
  const float req_rate = (eff_e1 / t_1hop) * (1.0f + ((hyst_margin > 0.0f) ? hyst_margin : 0.0f));

  if (raw_mode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_SAM_EXTEND)) {
    const int32_t max_ext = kSpecCascadeNodes - (kSpecMaxDraftK + 1);
    const int32_t sam_ext = (sam_match_len <= 0) ? 0 : ((sam_match_len > max_ext) ? max_ext : sam_match_len);
    if (sam_match_len < sam_min_match_len || sam_ext <= 0) return 0;
    const float p_sam = (sam_accept_prior < 0.0f) ? 0.0f : ((sam_accept_prior > 1.0f) ? 1.0f : sam_accept_prior);
    float sam_g = 0.0f;
    for (int32_t m = 0; m < sam_ext; ++m) sam_g = sam_g * p_sam + 1.0f;
    const float e2_sam = ((s_tail > 0.0f) ? s_tail : 0.0f) * p_sam * sam_g;
    const float tot_sam = clamped_e1 + e2_sam;
    const float eff_sam = (tot_sam < rem_cap) ? tot_sam : rem_cap;
    const float t_sam = ((t_draft + eff_v32) > 1.0e-3f) ? (t_draft + eff_v32) : 1.0e-3f;
    const float min_e1_sam = ((min_e1 - 1.5f) > 4.0f) ? (min_e1 - 1.5f) : 4.0f;
    const float min_pt_sam = ((min_p_tail - 0.10f) > 0.0f) ? (min_p_tail - 0.10f) : 0.0f;
    if (p_tail >= min_pt_sam && e1 >= min_e1_sam && (eff_sam / t_sam) > req_rate) {
      return static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_SAM_EXTEND);
    }
    return 0;
  }

  if (raw_mode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_CASCADE_DF2)) {
    const float tot_df2 = clamped_e1 + ((e2_est > 0.0f) ? e2_est : 0.0f);
    const float eff_df2 = (tot_df2 < rem_cap) ? tot_df2 : rem_cap;
    const float t_2hop = ((2.0f * t_draft + eff_v32) > 1.0e-3f) ? (2.0f * t_draft + eff_v32) : 1.0e-3f;
    if (p_tail >= min_p_tail && e1 >= min_e1 && (eff_df2 / t_2hop) > req_rate) {
      return static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_CASCADE_DF2);
    }
    return 0;
  }
  return 0;
}

// Collect exact provisional token prefix for verify row `row` (0.000000 KL exact):
//   - Linear chain (`tree_parent == nullptr`): tokens[start..row], start = include_root ? 0 : 1
//   - Tree (`tree_parent != nullptr`): root-to-`row` inclusive ancestor path (skips root if !include_root)
//   - Returns -1 for dummy padding nodes (`tree_parent[row] == -2`), else length in [0..kSpecMaxVerifyNodes].
__host__ __device__ __forceinline__ int32_t collect_spec_provisional_prefix(
    int32_t        row,
    int32_t        n_verify,
    const int32_t* tokens,
    const int32_t* tree_parent,
    bool           include_root,
    int32_t*       out_prefix) noexcept {
  if (tokens == nullptr || out_prefix == nullptr || row < 0 || row >= n_verify) return 0;
  if (tree_parent == nullptr) {
    const int32_t start = include_root ? 0 : 1;
    int32_t len = 0;
    for (int32_t i = start; i <= row && len < kSpecMaxVerifyNodes; ++i) {
      out_prefix[len++] = tokens[i];
    }
    return len;
  }
  if (tree_parent[row] == -2) return -1;
  int32_t len = 0;
  int32_t cur = row;
  for (int32_t step = 0; step < kSpecMaxVerifyNodes; ++step) {
    if (cur < 0 || cur >= n_verify) break;
    if (cur == 0 && !include_root) break;
    out_prefix[len++] = tokens[cur];
    const int32_t p = tree_parent[cur];
    if (p < 0 || p >= cur) break;
    cur = p;
  }
  return len;
}

// Optional self-contained GPU penalty/bias & exact top_logprobs hooks for B=1 spec_devloop.
// All fields default to disabled/nullptr -> zero overhead and zero ABI change when unused.
struct GlimmerSpecPenLogprobHooks {
  glimmer_penalties::GlimmerSlotPenaltyConfig* d_pen_cfgs             = nullptr;
  int32_t*                                     d_pen_hist_tokens      = nullptr;
  int32_t*                                     d_pen_hist_counts      = nullptr;
  const int32_t*                               d_pen_bias_tokens      = nullptr;
  const float*                                 d_pen_bias_vals        = nullptr;
  int32_t                                      pen_num_slots          = 0;
  int32_t                                      pen_slot_id            = 0;
  bool                                         pen_active             = false;
  bool                                         include_root_in_prefix = true;  // matches flash.cu convention
  uint32_t*                                    d_pen_overflow_cnt     = nullptr;

  glimmer_penalties::GlimmerTopLogprobsResult* d_logprobs_out         = nullptr; // [logprobs_cap]
  int32_t*                                     d_logprobs_count       = nullptr; // [1] optional
  int32_t                                      logprobs_cap           = 0;
  int32_t                                      logprobs_top_k         = 0;       // 0..20
  bool                                         logprobs_active        = false;

  bool pen_enabled() const noexcept {
    return pen_active && d_pen_cfgs != nullptr && pen_num_slots > 0 &&
           pen_slot_id >= 0 && pen_slot_id < pen_num_slots;
  }

  bool logprobs_enabled() const noexcept {
    return logprobs_active && d_logprobs_out != nullptr && logprobs_cap > 0;
  }
};

// Optional async MappedHost grammar mailbox hooks for B=1 speculative decoding.
// Defaults to disabled/nullptr -> zero overhead and zero ABI change when unused.
struct GlimmerSpecAsyncGrammarHooks {
  neutr_grammar::MailboxRuntime* gm_rt            = nullptr;
  int32_t                        slot_id          = 0;
  uint64_t                       generation       = 0ULL;
  int8_t*                        d_tree_parent_i8 = nullptr;

  bool enabled() const noexcept {
    return gm_rt != nullptr && gm_rt->initialized;
  }
};

// Compact 1-warp tree parent narrowing (int32_t -> int8_t) for async grammar mailbox (0 B spills).
__global__ __launch_bounds__(64, 1)
void k_glimmer_pack_tree_parent_i8(
    const int32_t* __restrict__ d_parent_i32,
    int8_t*        __restrict__ d_parent_i8,
    int32_t                     n) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= n || d_parent_i8 == nullptr) return;
  const int32_t p = (d_parent_i32 != nullptr) ? d_parent_i32[tid] : (tid - 1);
  const int32_t clamped = (p < -128) ? -128 : ((p > 127) ? 127 : p);
  d_parent_i8[tid] = static_cast<int8_t>(clamped);
}

// ============================================================================
// 1. Speculative Mode Enum, Stats, Config & Result Structs
// ============================================================================

enum GlimmerSpecMode : int32_t {
  SPEC_GREEDY_CHAIN      = 0,  // Linear K=1..15 DFlash-2 + GPU N-Gram/SAM <10us bypass + exact greedy match (:8085 lossless default for T <= 0.05)
  SPEC_GREEDY_TREE16     = 1,  // OKC confidence-branched M=16 token tree from CandidateSelector top-16 + longest-path verify
  SPEC_SAMPLED_REJECTION = 2,  // Standard exact rejection sampling (Block Verify Alg 2 / token-wise) + OKC Sampled Copy Drafts (q=1.0 SAM bypass) + Online Per-Depth Calibration
  SPEC_SAMPLED_ZE        = 3,  // Stanford arXiv:2612.25280 Zero Entropy Speculation (:8085 exact 0.0 KL, 1.15x over DFlash-2, stateless philox_u01)
  SPEC_HYPERDRIVE_MZE    = 4,  // Stanford arXiv:2612.25280 Monotone Zero Entropy (:8086 Hyperdrive Superluminal 1.32x over DFlash-2, p(a) >= p(z))
  SPEC_GREEDY_TREE64     = 5,  // Wave 9 OmniTrie-64 M=32..64 Wide-Shallow/Adaptive 2D Bilinear Tree + 5.10x calibration + B5-1/B6-2 (strict 0.000000 KL!)
};

static inline bool is_spec_tree_mode(GlimmerSpecMode m) noexcept {
  return m == SPEC_GREEDY_TREE16 || m == SPEC_GREEDY_TREE64 ||
         m == SPEC_SAMPLED_ZE || m == SPEC_HYPERDRIVE_MZE;
}

static inline bool is_spec_tree64_mode(GlimmerSpecMode m) noexcept {
  return m == SPEC_GREEDY_TREE64;
}

static inline bool is_spec_sampled_mode(GlimmerSpecMode m) noexcept {
  return m == SPEC_SAMPLED_REJECTION || m == SPEC_SAMPLED_ZE || m == SPEC_HYPERDRIVE_MZE;
}

static inline GlimmerSpecMode select_spec_mode(
    const GlimmerSamplingParams& sp,
    const glimmer_neutr::GlimmerHyperdriveConfig& hd,
    bool prefer_tree16_greedy = false,
    bool prefer_ze_sampled    = true) noexcept {
  if (sp.temperature <= kSpecGreedyTempEps) {
    return prefer_tree16_greedy ? SPEC_GREEDY_TREE16 : SPEC_GREEDY_CHAIN;
  }
  if (hd.tier_mode == glimmer_neutr::GLIMMER_TIER_SUPERLUMINAL_8086) {
    return SPEC_HYPERDRIVE_MZE;
  }
  return prefer_ze_sampled ? SPEC_SAMPLED_ZE : SPEC_SAMPLED_REJECTION;
}

struct alignas(64) GlimmerSpecStats {
  uint64_t rounds          = 0;
  uint64_t drafted         = 0;
  uint64_t accepted        = 0;
  uint64_t emitted         = 0;
  uint64_t sam_hits        = 0;
  uint64_t dflash_runs     = 0;
  uint64_t ze_hits         = 0;
  uint64_t mze_hits        = 0;
  uint64_t lenient_accepts = 0;
  uint64_t tree_rounds     = 0;
  uint64_t tree64_rounds   = 0;
  uint64_t pad[5]          = {0, 0, 0, 0, 0};

  double mean_accept_len() const noexcept {
    return (rounds > 0ULL) ? (static_cast<double>(emitted) / static_cast<double>(rounds)) : 0.0;
  }

  double draft_accept_rate() const noexcept {
    return (drafted > 0ULL) ? (static_cast<double>(accepted) / static_cast<double>(drafted)) : 0.0;
  }
};
static_assert(sizeof(GlimmerSpecStats) == 128, "GlimmerSpecStats must remain exactly 128 bytes");

struct GlimmerSpecRoundConfig {
  GlimmerSpecMode mode                = SPEC_GREEDY_CHAIN;
  int32_t         draft_k             = kSpecMaxDraftK;     // 1..15 (ALWAYS 15 for DFlash-2 block_size=16!)
  int32_t         vocab_size          = kGlimmerVocabSize;  // 202048
  int32_t         max_new_tokens      = 256;                // per-launch emission cap
  int32_t         max_rounds          = 16;                 // max WHILE iterations per launch

  // Sampling parameters (active when mode is SAMPLED_REJECTION / SAMPLED_ZE / HYPERDRIVE_MZE)
  float           temperature         = 0.0f;
  float           top_p               = 1.0f;
  int32_t         top_k               = 0;
  float           min_p               = 0.0f;
  uint64_t        req_seed            = 0x9e3779b97f4a7c15ULL;

  // GPU N-Gram / Online SAM <10us DFlash-2 bypass settings
  bool            enable_sam_bypass   = true;
  int32_t         sam_min_hit_bypass  = kNgramSamDefaultMinHit;  // 6

  // OKC Sampled Rejection + Online Per-Depth Calibration settings
  bool            use_block_verify    = true;   // arXiv:2403.10444 Alg 2 exact block verification
  bool            enable_online_calib = true;   // online per-depth tau_draft[0..14]

  // OKC M=16 Tree Builder & ZE/MZE parameters (Wave 4+9 calibrated defaults!)
  float           tree_branch_thresh  = 0.80f;  // branch when calibrated top-1 confidence p1 < 0.80
  float           tree_depth_decay    = 0.96f;  // depth decay for SPEC_GREEDY_TREE16/TREE64
  int32_t         tree_max_kids       = 4;      // max fanout per branched node
  float           tree_logit_temp     = 3.2f;   // Track 10 P0 5.10x raw-logit calibration temp (Muse Glimmer 1/0.196116)
  float           ze_beta             = 0.25f;  // arXiv:2612.25280 optimal beta on Muse Glimmer 30B!
  float           viterbi_gamma       = 0.50f;  // exact backward lookahead discount (0.0f = myopic)
  bool            enable_bilinear_tree = true;  // fused 1-CTA 2D bilinear CandidateSelector Tree-16 (< 15 us!)
  int32_t         grace_min_match_len = 4;      // min matched len for Grace coherent mailbox bypass

  // Wave 9 OmniTrie-64 (M=32..64 Wide-Shallow Cold Prose / Adaptive Tree-64) + B5-1/B6-2 settings
  // Empirically calibrated on real 30B NVFP4 + DFlash-2 weights: cliff-free best-first OmniTrie-64
  // peaks at T=1.50f (wide/calib) & T=1.25f (deep) with max_depth=15 & d1_min=1 (pure mass!),
  // while Tree-16 retains Track 10's T=3.2f in `tree_logit_temp` for its `p1>=0.80` fanout-1 cliff.
  int32_t         tree64_m_budget        = kSpecTree64Nodes;  // 32..64 active verify nodes
  int32_t         tree64_topology        = static_cast<int32_t>(glimmer_tree64::TOPOLOGY_AUTO);
  float           tree64_calib_temp      = 1.50f;  // calibrated root_p1 & Balanced temperature for OmniTrie-64
  float           tree64_wide_temp       = 1.50f;  // empirically optimal Wide-Shallow cold-prose temperature
  float           tree64_deep_temp       = 1.25f;  // empirically optimal Deep-Spine math/code temperature
  float           tree64_wide_p1_thresh  = 0.70f;  // calibrated root_p1 < 0.70 -> Wide-Shallow (cold_none ~0.54)
  float           tree64_deep_p1_thresh  = 0.85f;  // calibrated root_p1 >= 0.85 -> Deep-Spine (effort=low ~0.90)
  int32_t         tree64_wide_max_depth  = 15;     // NEVER artificially truncate predictable phrases at depth 8!
  int32_t         tree64_d1_min_fanout   = 1;      // Pure calibrated probability mass (no forced +1.5f boost!)
  int32_t         tree64_d1_max_fanout   = 12;
  int32_t         tree64_d2_max_fanout   = 6;
  int32_t         tree64_d3_max_fanout   = 3;
  bool            enable_b51_online_head = false;  // live Rank-16 session head rescore + zero-host-sync update
  bool            enable_b62_shifted_suffix = true; // zero-FLOP shifted-suffix recovery into next round OmniTrie-64
  glimmer_df2_online::B51OnlineHeadConfig b51_cfg{};

  // DFlash-2 execution controls
  float           dflash_p_min        = 0.0f;   // CandidateSelector early confidence cutoff
  int32_t         dflash_attn_splits  = 0;      // 0 = context-adaptive (1/2/4), or 1..8 explicit splits
  int32_t         is_neutr            = 0;      // 1 = NeuTR certified splines

  // Target verifier output capability
  bool            target_writes_argmax = true;  // false -> runner computes d_verify_argmax from d_verify_logits
  bool            allow_verify_graph   = true;  // false -> disable per-round TP verify graph capture (SB-3 tail!)

  // Optional Hyperdrive :8086 configuration (strictly lossless when tier_mode == LOSSLESS_8085)
  glimmer_neutr::GlimmerHyperdriveConfig hyperdrive{};

  // Wave 5 CascadeDF2 (Adaptive M=16 / M=32 Hop-2 / Grace SAM Tree-32, strictly 0.000000 KL!)
  bool                                   enable_cascade_df2 = false;
  glimmer_cascade::CascadeGateConfig     cascade_cfg{};

  // Reflexive Multi-Hop Hyper-Flash (1x -> 2x -> 3x -> 4x DFlash-2 + Tree-64 + M64 SAM + PASTree)
  int32_t                                  hyperflash_max_hops    = 2;
  glimmer_hyperflash::HyperFlashGateConfig hyperflash_cfg{};
  bool                                     use_hyperlmhead_zero_mat = false;  // Opt-in STRATA_HYPERLMHEAD_ZERO_MAT=1 (0.000000 KL)

  // Stop token IDs (Meta Muse Glimmer 1.5 dual EOS: 200001 <|end_of_text|>, 200008 <|eot|>)
  int32_t         n_stop_ids          = 2;
  int32_t         stop_ids[kSpecMaxStopIds] = {
      GLIMMER_TOK_EOS_TEXT, GLIMMER_TOK_EOS_EOT, -1, -1, -1, -1, -1, -1
  };

  glimmer_tree64::OmniTrie64TrellisConfig make_tree64_cfg() const noexcept {
    glimmer_tree64::OmniTrie64TrellisConfig tc{};
    tc.m_budget             = tree64_m_budget;
    tc.topology             = tree64_topology;
    tc.tree_logit_temp      = tree64_calib_temp;
    tc.wide_tree_temp       = tree64_wide_temp;
    tc.deep_tree_temp       = tree64_deep_temp;
    tc.wide_p1_thresh       = tree64_wide_p1_thresh;
    tc.deep_p1_thresh       = tree64_deep_p1_thresh;
    tc.depth_decay          = tree_depth_decay;
    tc.wide_max_depth       = tree64_wide_max_depth;
    tc.wide_d1_min_fanout   = tree64_d1_min_fanout;
    tc.wide_d1_max_fanout   = tree64_d1_max_fanout;
    tc.wide_d2_max_fanout   = tree64_d2_max_fanout;
    tc.wide_d3_max_fanout   = tree64_d3_max_fanout;
    return tc;
  }

  void set_stop_ids(const int32_t* ids, int32_t n) noexcept {
    if (ids == nullptr || n <= 0) {
      n_stop_ids = 2;
      stop_ids[0] = GLIMMER_TOK_EOS_TEXT;
      stop_ids[1] = GLIMMER_TOK_EOS_EOT;
      for (int32_t i = 2; i < kSpecMaxStopIds; ++i) stop_ids[i] = -1;
      return;
    }
    const int32_t cnt = (n > kSpecMaxStopIds) ? kSpecMaxStopIds : n;
    n_stop_ids = cnt;
    for (int32_t i = 0; i < cnt; ++i) stop_ids[i] = ids[i];
    for (int32_t i = cnt; i < kSpecMaxStopIds; ++i) stop_ids[i] = -1;
  }

  void apply_sampling(const GlimmerSamplingParams& sp) noexcept {
    temperature = sp.temperature;
    top_p       = sp.top_p;
    top_k       = sp.top_k;
    min_p       = sp.min_p;
    req_seed    = sp.seed;
  }

  void sanitize() noexcept {
    if (draft_k < 1) draft_k = 1;
    if (draft_k > kSpecMaxDraftK) draft_k = kSpecMaxDraftK;
    if (vocab_size < 1) vocab_size = kGlimmerVocabSize;
    if (max_new_tokens < 1) max_new_tokens = 1;
    if (max_rounds < 1) max_rounds = 1;
    if (sam_min_hit_bypass < 1) sam_min_hit_bypass = 1;
    if (sam_min_hit_bypass > draft_k) sam_min_hit_bypass = draft_k;
    if (tree_max_kids < 1) tree_max_kids = 1;
    if (tree_max_kids > kSpecMaxCands) tree_max_kids = kSpecMaxCands;
    if (!(tree_logit_temp >= 0.25f && tree_logit_temp <= 16.0f)) tree_logit_temp = 3.2f;
    if (tree64_m_budget < 16) tree64_m_budget = 16;
    if (tree64_m_budget > kSpecTree64Nodes) tree64_m_budget = kSpecTree64Nodes;
    if (!(tree64_calib_temp >= 0.25f && tree64_calib_temp <= 16.0f)) tree64_calib_temp = 1.50f;
    if (!(tree64_wide_temp >= 0.25f && tree64_wide_temp <= 16.0f)) tree64_wide_temp = 1.50f;
    if (!(tree64_deep_temp >= 0.25f && tree64_deep_temp <= 16.0f)) tree64_deep_temp = 1.25f;
    if (tree64_wide_max_depth < 2) tree64_wide_max_depth = 2;
    if (tree64_wide_max_depth > kSpecMaxDraftK) tree64_wide_max_depth = kSpecMaxDraftK;
    if (tree64_d1_min_fanout < 1) tree64_d1_min_fanout = 1;
    if (tree64_d1_min_fanout > kSpecMaxCands) tree64_d1_min_fanout = kSpecMaxCands;
    if (tree64_d1_max_fanout < tree64_d1_min_fanout) tree64_d1_max_fanout = tree64_d1_min_fanout;
    if (tree64_d1_max_fanout > kSpecMaxCands) tree64_d1_max_fanout = kSpecMaxCands;
    if (tree64_d2_max_fanout < 1) tree64_d2_max_fanout = 1;
    if (tree64_d2_max_fanout > kSpecMaxCands) tree64_d2_max_fanout = kSpecMaxCands;
    if (tree64_d3_max_fanout < 1) tree64_d3_max_fanout = 1;
    if (tree64_d3_max_fanout > kSpecMaxCands) tree64_d3_max_fanout = kSpecMaxCands;
    if (dflash_attn_splits < 0) dflash_attn_splits = 0;
    if (dflash_attn_splits > kGlimmerMaxAttnSplits) dflash_attn_splits = kGlimmerMaxAttnSplits;
    if (n_stop_ids < 0) n_stop_ids = 0;
    if (n_stop_ids > kSpecMaxStopIds) n_stop_ids = kSpecMaxStopIds;
    if (is_spec_sampled_mode(mode) && temperature <= kSpecGreedyTempEps) {
      temperature = 1.0f;
    }
    if (top_p <= 0.0f || top_p > 1.0f) top_p = 1.0f;
    if (top_k < 0) top_k = 0;
    if (min_p < 0.0f || min_p >= 1.0f) min_p = 0.0f;
    if (ze_beta <= 0.0f) ze_beta = 0.25f;
    if (viterbi_gamma < 0.0f) viterbi_gamma = 0.0f;
    if (viterbi_gamma > 1.0f) viterbi_gamma = 1.0f;
    if (grace_min_match_len < 1) grace_min_match_len = 4;
    hyperdrive.sanitize();
  }

  void enforce_tier_policy() noexcept {
    sanitize();
    if (hyperdrive.tier_mode == glimmer_neutr::GLIMMER_TIER_LOSSLESS_8085 &&
        mode == SPEC_HYPERDRIVE_MZE) {
      mode = SPEC_SAMPLED_ZE;
    }
  }
};

struct GlimmerSpecDevLoopResult {
  int32_t  n_emitted         = 0;
  int32_t  n_accepted        = 0;
  int32_t  last_tok          = -1;
  int32_t  new_pos0          = 0;
  int32_t  rounds_executed   = 0;
  int32_t  sam_bypass_rounds = 0;
  int32_t  dflash_rounds     = 0;
  int32_t  stopped           = 0;
  uint64_t rng_state_out     = 0;
  uint64_t drafts_offered    = 0;
  float    root_p1           = -1.0f;
};

struct GlimmerSpecBatchResult {
  int32_t total_emitted  = 0;
  int32_t total_accepted = 0;
};

// ============================================================================
// 2. Callback Request / Context POD Descriptors & Default DFlash-2 Drafter
// ============================================================================

struct GlimmerDraftRequest {
  int32_t        batch_size      = 1;
  int32_t        draft_k         = kSpecMaxDraftK;
  GlimmerSpecMode mode           = SPEC_GREEDY_CHAIN;
  bool           need_cand_probs = false;
  float          p_min           = 0.0f;
  int32_t        attn_splits     = 0;
  int32_t        is_neutr        = 0;
  const int32_t* d_slot_ids      = nullptr;  // [B] (nullptr -> 0..B-1)
  const int32_t* d_anchor_toks   = nullptr;  // [B]
  const int32_t* d_pos0          = nullptr;  // [B] KV upper bound & default RoPE base
  const int32_t* d_rope_pos0     = nullptr;  // [B] optional RoPE-only offset (CascadeDF2 Hop-2!)
  int32_t        pos0_hint       = -1;       // optional host KV pos0 hint (<= 256 selects splits=1)
  const float*   d_temperatures  = nullptr;  // [B] (nullptr -> greedy)
  const int32_t* d_greedy_mask   = nullptr;  // [B] (nullptr -> greedy)
  const float*   d_uniforms      = nullptr;  // [B, draft_k] (nullptr -> greedy/argmax mode)
  int32_t*       d_draft_out     = nullptr;  // [B, draft_k]
  int32_t*       d_n_valid_out   = nullptr;  // [B]
  int32_t*       d_cand_ids_out  = nullptr;  // [B, draft_k, 16] (optional)
  float*         d_cand_q_out    = nullptr;  // [B, draft_k, 16] (optional)
  // Wave 4 extensions (defaulted -> 100% backwards-compatible with custom DraftFn!)
  const float*   d_tau_depth          = nullptr;  // [15] optional inline OKC per-depth temp mult
  float          viterbi_gamma        = 0.0f;     // exact backward lookahead discount
  bool           build_bilinear_tree  = false;    // true -> fused 2D bilinear Tree-16 builder!
  int32_t        tree_mode_int        = 0;
  float          tree_branch_thresh   = 0.80f;
  float          tree_depth_decay     = 0.96f;
  float          tree_logit_temp      = 0.0f;     // <= 0 -> dflash->cfg.tree_logit_temp
  float          ze_beta              = 0.25f;
  const uint64_t* d_req_seeds         = nullptr;
  uint64_t       req_seed_imm         = 0ULL;
  glimmer_okc::GlimmerDFlashTree16View tree_out{};
  const int32_t* d_sam_toks           = nullptr;  // [B, draft_k] for 3..7-gram zero-risk branch fusion
  const GlimmerNgramSamMeta* d_sam_meta = nullptr;
  int32_t        sam_min_branch_match = 3;
  // Wave 9 OmniTrie-64 + B5-1 Online Head + B6-2 Shifted Suffix extensions (all defaulted!)
  bool                                          build_omnitrie64  = false;
  glimmer_tree64::OmniTrie64TrellisConfig       tree64_cfg{};
  glimmer_tree64::GlimmerOmniTree64View         tree64_out{};
  const int32_t*                                d_sam_len         = nullptr;
  const int32_t*                                d_sam_matched_len = nullptr;
  const glimmer_tree64::ShiftedSuffixBranch*    d_b62_branch      = nullptr;
  const glimmer_df2_online::B51OnlineHeadView*  b51_head          = nullptr;
  float                                         b51_logit_scale   = 1.0f;
};

struct GlimmerVerifyRequest {
  int32_t         batch_size       = 1;
  int32_t         draft_k          = kSpecMaxDraftK;
  int32_t         n_verify_tokens  = kSpecBlockStride;  // 16/32/48/64 for tree, draft_k + 1 for chain
  int32_t         tree_stride      = 0;                 // 64 (TREE64), 32 (Cascade), 16 (TREE16/ZE/MZE), 0 (chain)
  GlimmerSpecMode mode             = SPEC_GREEDY_CHAIN;
  bool            is_tree          = false;
  bool            need_logits      = false;
  bool            allow_graph      = true;              // false -> skip TP verify LRU graph capture on tail fallback
  const int32_t*  d_slot_ids       = nullptr;  // [B] (nullptr -> 0..B-1)
  const int32_t*  d_verify_tokens  = nullptr;  // [B, tree_stride] when is_tree else [B, n_verify_tokens]
  const int32_t*  d_pos0           = nullptr;  // [B]
  const int32_t*  d_draft_len      = nullptr;  // [B]
  const int32_t*  d_bypass_flag    = nullptr;  // [B]
  const int32_t*  d_tree_parent    = nullptr;  // [B, tree_stride] (valid when is_tree)
  const int32_t*  d_tree_depth     = nullptr;  // [B, tree_stride] (valid when is_tree)
  const uint64_t* d_tree_mask      = nullptr;  // [B, tree_stride] exact uint64_t ancestor mask
  const int32_t*  d_cascade_mode   = nullptr;  // [B] optional Wave 5 CascadeMode (0=M16, 1=DF2, 2=SAM)
  float*          d_verify_logits  = nullptr;  // [B, n_verify_tokens, vocab_size] (strided by n_verify_tokens!)
  int32_t*        d_verify_argmax  = nullptr;  // [B, n_verify_tokens] (strided by n_verify_tokens!)
  // Opt-in Tier A zero-materialization online ZE fields (STRATA_HYPERLMHEAD_ZERO_MAT=1, 0.000000 KL)
  bool            ze_online_zero_mat = false;
  float           ze_temperature     = 0.0f;
  int32_t         ze_top_k           = 0;
  float           ze_top_p           = 1.0f;
  float           ze_min_p           = 0.0f;
  const uint64_t* d_ze_req_seeds     = nullptr;
  uint64_t        ze_req_seed_imm    = 0ULL;
};

struct GlimmerCommitContext {
  int32_t         batch_size              = 1;
  int32_t         draft_k                 = kSpecMaxDraftK;
  int32_t         n_verify_tokens         = kSpecBlockStride;
  int32_t         tree_stride             = 0;                 // 64 (TREE64), 32 (Cascade), 16 (TREE16/ZE/MZE), 0 (chain)
  int32_t         emit_stride             = kSpecBlockStride;  // 64 (TREE64), 32 (Cascade), 16 (TREE16/ZE/MZE/chain)
  GlimmerSpecMode mode                    = SPEC_GREEDY_CHAIN;
  bool            is_tree                 = false;
  const int32_t*  d_slot_ids              = nullptr;  // [B] (nullptr -> 0..B-1)
  const int32_t*  d_prev_pos0             = nullptr;  // [B] KV len before round
  const int32_t*  d_new_pos0              = nullptr;  // [B] KV len after round
  const int32_t*  d_n_accepted            = nullptr;  // [B] accepted draft tokens (0..K)
  const int32_t*  d_n_committed           = nullptr;  // [B] committed KV tokens == emitted (0..K+1)
  const int32_t*  d_round_emitted         = nullptr;  // [B, emit_stride] tokens emitted this round
  const int32_t*  d_accepted_tree_indices = nullptr;  // [B, tree_stride] accepted tree node indices (valid when is_tree)
  const int32_t*  d_stop_flag             = nullptr;  // [B] 1 if sequence stopped
};

// Wave 9 Track 10 #3a: Zero-codebook-load 1-warp extractor replacing the redundant
// `k_glimmer_selector_walk_bf16` after `k_glimmer_selector_trellis_scores` +
// `k_build_dflash_tree16_from_trellis` (< 2 us, 0B SMEM, 0B spills, calibrated T!).
__global__ __launch_bounds__(32, 16)
void k_glimmer_extract_cand_probs_from_trellis(
    const float*   __restrict__ d_trellis,      // [B_slots, 15, 256] L2-resident
    const int32_t* __restrict__ d_top_ids,      // [B_slots, draft_k, top_stride]
    const int32_t* __restrict__ d_draft_toks,   // [B_slots, draft_k] primary spine
    const float*   __restrict__ d_temperatures, // [B_slots] calibrated tree_logit_temp (e.g. 3.2f)
    const float*   __restrict__ d_tau_depth,    // [15] optional per-depth temp mult
    int32_t                     B_slots,
    int32_t                     draft_k,
    int32_t                     top_k,
    int32_t                     top_stride,
    int32_t                     vocab_size,
    int32_t*       __restrict__ d_n_valid_out,  // optional [B_slots]
    int32_t*       __restrict__ d_cand_ids_out, // [B_slots, draft_k, 16]
    float*         __restrict__ d_cand_q_out,   // [B_slots, draft_k, 16]
    int32_t                     mode_int        = 0,
    float                       tree_logit_temp = 3.2f) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
  if (b >= B_slots) return;

  const int32_t S              = min(max(draft_k, 1), 15);
  const int32_t k_cands        = min(max(top_k, 1), 16);
  const bool    is_greedy_mode = (static_cast<glimmer_okc::TreeBuildMode>(mode_int) == glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE);
  const float   eff_logit_temp = fmaxf(tree_logit_temp, 1.0f);
  const float   base_t         = (!is_greedy_mode && d_temperatures != nullptr && __ldg(d_temperatures + b) > 0.0f)
                                     ? (fmaxf(__ldg(d_temperatures + b), 1.0e-5f) * eff_logit_temp)
                                     : eff_logit_temp;
  const float*  tr_b           = d_trellis + static_cast<size_t>(b * 15) * 256;

  int32_t prev_c = 0;
  for (int32_t d = 0; d < S; ++d) {
    const float   tau   = (!is_greedy_mode && d_tau_depth != nullptr) ? fmaxf(__ldg(d_tau_depth + d), 1.0e-4f) : 1.0f;
    const float   inv_t = 1.0f / (base_t * tau);
    const bool    act   = (lane < k_cands);
    const size_t  toff  = static_cast<size_t>(b * draft_k + d) * top_stride + lane;
    int32_t cid = act ? __ldg(d_top_ids + toff) : -1;
    if (act && (cid < 0 || cid >= vocab_size)) cid = 0;

    const int32_t tr_off = (d == 0) ? lane : ((d << 8) + (prev_c << 4) + lane);
    const float   z_l    = act ? (__ldg(tr_b + tr_off) * inv_t) : -1.0e30f;

    float mz = z_l;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
    const float el = act ? __expf(z_l - mz) : 0.0f;
    float sz = el;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
    const float ql = (act && sz > 0.0f) ? (el / sz) : 0.0f;

    if (lane < kSpecMaxCands) {
      const size_t o = (static_cast<size_t>(b) * draft_k + d) * kSpecMaxCands + lane;
      if (d_cand_ids_out != nullptr) d_cand_ids_out[o] = cid;
      if (d_cand_q_out   != nullptr) d_cand_q_out[o]   = ql;
    }

    // Track primary spine column index for next depth's trellis row
    const int32_t dtok   = (d_draft_toks != nullptr) ? __ldg(d_draft_toks + static_cast<size_t>(b) * draft_k + d) : -1;
    const uint32_t eq_m  = __ballot_sync(0xFFFFFFFFu, act && (cid == dtok));
    if (eq_m != 0u) {
      prev_c = __ffs(eq_m) - 1;
    } else {
      // Fallback: argmax column
      float   bv = z_l;
      int32_t bi = act ? lane : 16;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      prev_c = __shfl_sync(0xFFFFFFFFu, bi, 0);
      if (prev_c < 0 || prev_c >= k_cands) prev_c = 0;
    }
  }
  if (lane == 0 && d_n_valid_out != nullptr) {
    d_n_valid_out[b] = S;
  }
}

// Default DFlash-2 drafter functor wrapping GlimmerDFlash2Engine
struct GlimmerDefaultDFlashDraftFn {
  const GlimmerDFlash2Engine* dflash   = nullptr;
  GlimmerExternalEmbed        tok_embd{};
  GlimmerExternalLMHead       lm_head{};
  strata::FastSplineTables    spline_tbl{};

  void operator()(const GlimmerDraftRequest& req, cudaStream_t stream) const {
    if (dflash == nullptr || !dflash->loaded) return;
    if (req.build_omnitrie64 && req.tree64_out.d_tree_tokens != nullptr) {
      // Wave 9 WideShallowOmniTrie64: ALWAYS run DFlash-2 at full trained block_size=16 (K=15),
      // apply optional B5-1 online session candidate rescore BEFORE 2D bilinear trellis, then
      // expand calibrated M=32..64 OmniTrie-64!
      const int32_t stage2_k = dflash->enqueue_draft_backbone_and_topk(
          req.batch_size, req.draft_k, req.d_slot_ids, req.d_anchor_toks, req.d_pos0,
          tok_embd, lm_head, req.attn_splits, req.is_neutr, spline_tbl, stream,
          req.pos0_hint, req.d_rope_pos0);
      if (stage2_k <= 0) return;
      const int32_t S = std::min<int32_t>(std::max<int32_t>(req.draft_k, 1), 15);
      if (req.b51_head != nullptr && req.b51_head->d_slot_id != nullptr && dflash->d_x != nullptr) {
        glimmer_df2_online::launch_b51_rescore_candidates(
            *req.b51_head, dflash->d_x, dflash->d_top_ids, dflash->d_top_vals,
            req.batch_size * req.draft_k, stage2_k, stage2_k,
            req.b51_logit_scale, /*resort_desc=*/true, stream);
      }
      if (dflash->d_sel_trellis != nullptr) {
        glimmer_tc::detail::launch_pdl(
            k_glimmer_selector_trellis_scores,
            dim3(static_cast<uint32_t>(S), static_cast<uint32_t>(req.batch_size)), dim3(256), 0, stream,
            dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
            dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
            req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k,
            dflash->cfg.vocab_size, dflash->d_sel_trellis);
        glimmer_tree64::k_build_omnitrie64_from_trellis<<<static_cast<uint32_t>(req.batch_size), 256u, 0, stream>>>(
            dflash->d_sel_trellis, dflash->d_top_ids, dflash->d_top_vals, req.d_anchor_toks,
            req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k, dflash->cfg.vocab_size,
            req.tree64_cfg, req.tree64_out, req.d_draft_out,
            req.d_sam_toks, req.d_sam_len, req.d_sam_matched_len, req.d_b62_branch);
      } else if (req.d_cand_ids_out != nullptr && req.d_cand_q_out != nullptr) {
        // A3C1-P1-5: When d_sel_trellis is null, emit normalized d_cand_q via selector walk (never raw logits!)
        k_glimmer_selector_walk_bf16<<<req.batch_size, 256, 0, stream>>>(
            dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
            dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
            req.d_temperatures, req.d_greedy_mask, req.d_uniforms,
            req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k, dflash->cfg.vocab_size,
            req.p_min, req.d_draft_out, req.d_n_valid_out,
            req.d_cand_ids_out, req.d_cand_q_out, req.is_neutr, spline_tbl,
            req.d_tau_depth, req.viterbi_gamma);
        glimmer_tree64::k_build_omnitrie64_from_trellis<<<static_cast<uint32_t>(req.batch_size), 256u, 0, stream>>>(
            nullptr, req.d_cand_ids_out, req.d_cand_q_out, req.d_anchor_toks,
            req.batch_size, req.draft_k, kSpecMaxCands, kSpecMaxCands, dflash->cfg.vocab_size,
            req.tree64_cfg, req.tree64_out, req.d_draft_out,
            req.d_sam_toks, req.d_sam_len, req.d_sam_matched_len, req.d_b62_branch);
      }
      return;
    }
    if (req.build_bilinear_tree && req.tree_out.d_tree_tokens != nullptr) {
      const float eff_tree_temp = (req.tree_logit_temp > 0.0f) ? req.tree_logit_temp : dflash->cfg.tree_logit_temp;
      if (req.need_cand_probs && req.d_cand_ids_out != nullptr && req.d_cand_q_out != nullptr) {
        // Wave 5+9 CascadeDF2 Hop-1: run 5L DFlash-2 backbone ONCE, emit BOTH 2D Bilinear Tree-16
        // AND calibrated top-16 candidate probs directly from L2-resident d_sel_trellis (NO redundant
        // k_glimmer_selector_walk_bf16 codebook pass!)
        const int32_t stage2_k = dflash->enqueue_draft_backbone_and_topk(
            req.batch_size, req.draft_k, req.d_slot_ids, req.d_anchor_toks, req.d_pos0,
            tok_embd, lm_head, req.attn_splits, req.is_neutr, spline_tbl, stream,
            req.pos0_hint, req.d_rope_pos0);
        if (stage2_k <= 0) return;
        const int32_t S = std::min<int32_t>(std::max<int32_t>(req.draft_k, 1), 15);
        if (dflash->d_sel_trellis != nullptr) {
          glimmer_tc::detail::launch_pdl(
              k_glimmer_selector_trellis_scores,
              dim3(static_cast<uint32_t>(S), static_cast<uint32_t>(req.batch_size)), dim3(256), 0, stream,
              dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
              dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
              req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k,
              dflash->cfg.vocab_size, dflash->d_sel_trellis);
          glimmer_tc::detail::launch_pdl(
              k_build_dflash_tree16_from_trellis_temp,
              dim3(static_cast<uint32_t>(req.batch_size)), dim3(256), 0, stream,
              dflash->d_sel_trellis, dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
              dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
              req.d_temperatures, req.d_tau_depth,
              req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k, dflash->cfg.vocab_size,
              req.tree_mode_int, req.tree_branch_thresh, req.tree_depth_decay,
              req.d_req_seeds, req.req_seed_imm, req.d_pos0, 0, req.ze_beta,
              req.tree_out, req.d_draft_out, req.d_sam_toks, req.d_sam_meta,
              req.sam_min_branch_match, req.viterbi_gamma, eff_tree_temp);
          k_glimmer_extract_cand_probs_from_trellis<<<static_cast<uint32_t>(req.batch_size), 32u, 0, stream>>>(
              dflash->d_sel_trellis, dflash->d_top_ids, req.d_draft_out,
              req.d_temperatures, req.d_tau_depth,
              req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k,
              dflash->cfg.vocab_size, req.d_n_valid_out, req.d_cand_ids_out, req.d_cand_q_out,
              req.tree_mode_int, eff_tree_temp);
        } else {
          k_build_dflash_tree16_bilinear<<<req.batch_size, 256, 0, stream>>>(
              dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
              dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
              req.d_temperatures, req.d_tau_depth,
              req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k, dflash->cfg.vocab_size,
              req.tree_mode_int, req.tree_branch_thresh, req.tree_depth_decay,
              req.d_req_seeds, req.req_seed_imm, req.d_pos0, 0, req.ze_beta,
              req.tree_out, req.d_draft_out, req.d_sam_toks, req.d_sam_meta,
              req.sam_min_branch_match, req.viterbi_gamma, eff_tree_temp);
          k_glimmer_selector_walk_bf16<<<req.batch_size, 256, 0, stream>>>(
              dflash->d_pred_cb, dflash->d_succ_cb, dflash->d_sel_hid,
              dflash->d_top_vals, dflash->d_top_ids, req.d_anchor_toks,
              req.d_temperatures, req.d_greedy_mask, req.d_uniforms,
              req.batch_size, req.draft_k, dflash->cfg.selector_top_k, stage2_k, dflash->cfg.vocab_size,
              req.p_min, req.d_draft_out, req.d_n_valid_out,
              req.d_cand_ids_out, req.d_cand_q_out, req.is_neutr, spline_tbl,
              req.d_tau_depth, req.viterbi_gamma);
        }
        return;
      }
      dflash->enqueue_draft_tree16_bilinear(
          req.batch_size,
          req.draft_k,
          req.d_slot_ids,
          req.d_anchor_toks,
          req.d_pos0,
          tok_embd,
          lm_head,
          req.tree_mode_int,
          req.tree_branch_thresh,
          req.tree_depth_decay,
          req.d_temperatures,
          req.d_tau_depth,
          req.d_req_seeds,
          req.req_seed_imm,
          req.ze_beta,
          req.tree_out,
          req.d_draft_out,
          req.d_sam_toks,
          req.d_sam_meta,
          req.attn_splits,
          req.is_neutr,
          spline_tbl,
          stream,
          req.sam_min_branch_match,
          req.viterbi_gamma,
          eff_tree_temp,
          req.pos0_hint);
      return;
    }
    if (req.batch_size == 1 && req.d_slot_ids == nullptr) {
      dflash->enqueue_draft_single(
          req.draft_k,
          req.d_anchor_toks,
          req.d_pos0,
          tok_embd,
          lm_head,
          req.d_draft_out,
          req.d_n_valid_out,
          req.need_cand_probs ? req.d_cand_ids_out : nullptr,
          req.need_cand_probs ? req.d_cand_q_out   : nullptr,
          req.d_temperatures,
          req.d_greedy_mask,
          req.d_uniforms,
          req.p_min,
          req.attn_splits,
          req.is_neutr,
          spline_tbl,
          stream,
          req.d_tau_depth,
          req.viterbi_gamma,
          req.d_rope_pos0,
          req.pos0_hint);
    } else {
      dflash->enqueue_draft_batch(
          req.batch_size,
          req.draft_k,
          req.d_slot_ids,
          req.d_anchor_toks,
          req.d_pos0,
          tok_embd,
          lm_head,
          req.d_draft_out,
          req.d_n_valid_out,
          req.need_cand_probs ? req.d_cand_ids_out : nullptr,
          req.need_cand_probs ? req.d_cand_q_out   : nullptr,
          req.d_temperatures,
          req.d_greedy_mask,
          req.d_uniforms,
          req.p_min,
          req.attn_splits,
          req.is_neutr,
          spline_tbl,
          stream,
          req.d_tau_depth,
          req.viterbi_gamma,
          req.d_rope_pos0,
          req.pos0_hint);
    }
  }
};

// ============================================================================
// 3. GlimmerSpecDevLoopState — GPU-Resident Buffers & Pinned Readback Arena
// ============================================================================

static constexpr int32_t kSpecInlineReadbackToks = 64;

struct alignas(64) GlimmerSingleReadbackPacket {
  int32_t  out_count;
  int32_t  total_accepted;
  int32_t  out_anchor;
  int32_t  out_pos0;
  int32_t  stop_flag;
  int32_t  bypass_flag;
  int32_t  wds_steps;
  int32_t  wds_bypass_cnt;
  int32_t  wds_dflash_cnt;
  float    root_p1;
  uint64_t out_rng_state;
  uint64_t stats_drafted;
  int32_t  inline_tokens[kSpecInlineReadbackToks];
};

__global__ __launch_bounds__(64)
void k_glimmer_pack_single_readback(
    GlimmerSingleReadbackPacket*                       __restrict__ pkt,
    const int32_t*                                     __restrict__ d_out_count,
    const int32_t*                                     __restrict__ d_total_accepted,
    const int32_t*                                     __restrict__ d_anchor_tok,
    const int32_t*                                     __restrict__ d_pos0,
    const int32_t*                                     __restrict__ d_stop_flag,
    const int32_t*                                     __restrict__ d_bypass_flag,
    const uint64_t*                                    __restrict__ d_rng_state,
    const glimmer_grace::GlimmerWhileDecideState*      __restrict__ d_wds,
    const int32_t*                                     __restrict__ d_out_tokens,
    int32_t                                                         copy_cap,
    const float*                                       __restrict__ d_root_p1 = nullptr,
    const GlimmerSpecStats*                            __restrict__ d_stats   = nullptr) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    pkt->out_count      = *d_out_count;
    pkt->total_accepted = *d_total_accepted;
    pkt->out_anchor     = *d_anchor_tok;
    pkt->out_pos0       = *d_pos0;
    pkt->stop_flag      = *d_stop_flag;
    pkt->bypass_flag    = *d_bypass_flag;
    pkt->out_rng_state  = *d_rng_state;
    pkt->wds_steps      = (d_wds != nullptr) ? d_wds->step_counter     : 0;
    pkt->wds_bypass_cnt = (d_wds != nullptr) ? d_wds->grace_bypass_cnt : 0;
    pkt->wds_dflash_cnt = (d_wds != nullptr) ? d_wds->dflash_run_cnt   : 0;
    pkt->root_p1        = (d_root_p1 != nullptr) ? *d_root_p1 : -1.0f;
    pkt->stats_drafted  = (d_stats   != nullptr) ? d_stats->drafted : 0ULL;
  }
  const int32_t n = *d_out_count;
  const int32_t lim = (n < copy_cap) ? n : copy_cap;
  if (tid < kSpecInlineReadbackToks) {
    pkt->inline_tokens[tid] = (tid < lim) ? d_out_tokens[tid] : 0;
  }
}

struct alignas(64) GlimmerSpecPinnedSlotMeta {
  int32_t  slot_ids[kSpecMaxBatch];
  int32_t  anchor_toks[kSpecMaxBatch];
  int32_t  pos0[kSpecMaxBatch];
  float    temperatures[kSpecMaxBatch];
  int32_t  greedy_mask[kSpecMaxBatch];
  int32_t  top_k[kSpecMaxBatch];
  float    top_p[kSpecMaxBatch];
  float    min_p[kSpecMaxBatch];
  uint64_t rng_state[kSpecMaxBatch];
  uint64_t req_seeds[kSpecMaxBatch];
  int32_t  stop_ids[kSpecMaxStopIds];
  // Readback fields
  int32_t  out_count[kSpecMaxBatch];
  int32_t  total_accepted[kSpecMaxBatch];
  int32_t  n_accepted[kSpecMaxBatch];
  int32_t  round_n_emitted[kSpecMaxBatch];
  int32_t  stop_flag[kSpecMaxBatch];
  int32_t  bypass_flag[kSpecMaxBatch];
  int32_t  out_anchor[kSpecMaxBatch];
  int32_t  out_pos0[kSpecMaxBatch];
  uint64_t out_rng_state[kSpecMaxBatch];
  int32_t  round_emitted[kSpecMaxBatch * kSpecMaxVerifyNodes];
  GlimmerSingleReadbackPacket single_pkt;
  int32_t  cascade_mode[kSpecMaxBatch];
  int32_t  hyperflash_mode[kSpecMaxBatch];
  int32_t  hyperflash_continue[kSpecMaxBatch];
};

struct GlimmerSpecDevLoopState {
  int32_t max_batch        = 0;
  int32_t max_gen          = 0;
  int32_t logits_vocab_cap = 0;

  // Core speculative buffers (zero dynamic allocation in hot paths!)
  int32_t* d_draft_toks       = nullptr;  // [max_batch, 32] (15 DFlash or up to 31 Grace SAM)
  int32_t* d_sam_draft_toks   = nullptr;  // [max_batch, 32] staging for heterogeneous batch SAM merge
  int32_t* d_verify_tokens    = nullptr;  // [max_batch, 32] contiguous [anchor, draft_0..K-1]
  int32_t* d_draft_len        = nullptr;  // [max_batch]
  int32_t* d_sam_draft_len    = nullptr;  // [max_batch]
  int32_t* d_cand_ids         = nullptr;  // [max_batch, 15 * 16]
  float*   d_cand_q           = nullptr;  // [max_batch, 15 * 16]
  float*   d_cand_q_cal       = nullptr;  // [max_batch, 15 * 16]
  float*   d_verify_logits    = nullptr;  // optional owned [max_batch, 32, logits_vocab_cap]
  int32_t* d_verify_argmax    = nullptr;  // [max_batch, 32]
  float*   d_verify_p_top1    = nullptr;  // optional [max_batch, 16] for :8086 lenient greedy
  float*   d_verify_p_draft   = nullptr;  // optional [max_batch, 16] for :8086 lenient greedy
  int32_t* d_verified_toks    = nullptr;  // [max_batch, 32] verifier raw output before commit
  int32_t* d_verified_n_acc   = nullptr;  // [max_batch]
  int32_t* d_verified_bonus   = nullptr;  // [max_batch]

  // Output & per-round commit buffers
  int32_t* d_out_tokens       = nullptr;  // [max_batch, max_gen]
  int32_t* d_out_count        = nullptr;  // [max_batch]
  int32_t* d_round_emitted    = nullptr;  // [max_batch, 32]
  int32_t* d_round_n_emitted  = nullptr;  // [max_batch]
  int32_t* d_n_accepted       = nullptr;  // [max_batch]
  int32_t* d_total_accepted   = nullptr;  // [max_batch]
  int32_t* d_bonus_tok        = nullptr;  // [max_batch]
  int32_t* d_anchor_tok       = nullptr;  // [max_batch]
  int32_t* d_pos0             = nullptr;  // [max_batch]
  int32_t* d_prev_pos0        = nullptr;  // [max_batch]
  int32_t* d_stop_flag        = nullptr;  // [max_batch]
  int32_t* d_stop_ids         = nullptr;  // [8]
  int32_t* d_n_stop_ids       = nullptr;  // [1]
  int32_t* d_max_new_tokens   = nullptr;  // [1]
  int32_t* d_max_rounds       = nullptr;  // [1] (Wave 10.6 Trap #1: device scalar for coherent WHILE seed!)
  int32_t* d_bypass_flag      = nullptr;  // [max_batch]
  int32_t* d_slot_ids         = nullptr;  // [max_batch]
  int32_t* d_lenient_streak   = nullptr;  // [max_batch]
  GlimmerNgramSamMeta* d_sam_meta = nullptr;  // [max_batch]

  // Per-slot sampling & RNG state on GPU
  float*    d_temperatures    = nullptr;  // [max_batch]
  int32_t*  d_greedy_mask     = nullptr;  // [max_batch]
  int32_t*  d_top_k           = nullptr;  // [max_batch]
  float*    d_top_p           = nullptr;  // [max_batch]
  float*    d_min_p           = nullptr;  // [max_batch]
  float*    d_walk_uniforms   = nullptr;  // [max_batch, 15]
  float*    d_draft_uniforms  = nullptr;  // [max_batch, 15]
  float*    d_verify_uniforms = nullptr;  // [max_batch, 16]
  uint64_t* d_rng_state       = nullptr;  // [max_batch]
  uint64_t* d_req_seeds       = nullptr;  // [max_batch]

  // Batched online per-depth calibration scratch
  float*   d_calib_exp        = nullptr;  // [max_batch, 15]
  float*   d_calib_obs        = nullptr;  // [max_batch, 15]
  float*   d_calib_grad       = nullptr;  // [max_batch, 15]
  uint8_t* d_calib_valid      = nullptr;  // [max_batch, 15]

  // Persistent GPU speculative telemetry
  GlimmerSpecStats* d_stats   = nullptr;  // [1]

  // OKC Online Per-Depth Calibrator, M=16 Token Tree & 48-CTA Fast Verify Scratch (~5 KB/slot)
  glimmer_okc::GlimmerProposalCalib     calib{};
  glimmer_okc::GlimmerDFlashTree16      tree{};
  glimmer_okc::GlimmerFastVerifyScratch fast_verify_scratch{};
  uint64_t*                             d_tree16_mask_u64 = nullptr;  // [max_batch * 16] widened u64 mask

  // Wave 5 CascadeDF2 (Adaptive Tree-16 / Hop-2 Tree-32 / Grace SAM Tree-32, 0.000000 KL!)
  glimmer_cascade::GlimmerCascadeTree32 cascade_tree{};
  glimmer_cascade::CascadeLatencyModel* d_cascade_lat         = nullptr;  // [1]
  glimmer_cascade::CascadeGateStats*    d_cascade_stats       = nullptr;  // [max_batch]
  int32_t*                              d_cascade_mode        = nullptr;  // [max_batch] 0=M16, 1=DF2, 2=SAM
  int32_t*                              d_cascade_target_m    = nullptr;  // [max_batch] 16 or 32
  int32_t*                              d_cascade_do_hop2     = nullptr;  // [max_batch]
  int32_t*                              d_cascade_do_ver32    = nullptr;  // [max_batch]
  int32_t*                              d_hop2_anchor         = nullptr;  // [max_batch]
  int32_t*                              d_hop2_pos0           = nullptr;  // [max_batch]
  int32_t*                              d_hop2_draft_toks     = nullptr;  // [max_batch, 16]
  int32_t*                              d_hop2_draft_len      = nullptr;  // [max_batch]
  int32_t*                              d_hop2_cand_ids       = nullptr;  // [max_batch, 15 * 16]
  float*                                d_hop2_cand_q         = nullptr;  // [max_batch, 15 * 16]
  int32_t*                              d_cascade_sam_toks    = nullptr;  // [max_batch, 16]
  int32_t*                              d_cascade_sam_len     = nullptr;  // [max_batch]
  int32_t*                              d_cascade_sam_byp     = nullptr;  // [max_batch]
  uint64_t*                             d_cascade_step_counts = nullptr;  // [3]: m16, m32_df2, m32_sam
  uint64_t*                             d_cascade_ts          = nullptr;  // [3]: %globaltimer draft_t0, draft_t1, ver_t0
  uint32_t*                             d_cascade_obs_counts  = nullptr;  // [3]: real obs counts {m16, m32, draft}

  // Reflexive Adaptive Multi-Hop Hyper-Flash (1x..4x DFlash-2 + Tree-64 + M64 SAM + PASTree)
  glimmer_hyperflash::GlimmerHyperFlashTree64 hf_tree{};
  glimmer_hyperflash::HyperFlashLatencyModel* d_hf_lat          = nullptr;  // [1]
  glimmer_hyperflash::HyperFlashGateState*    d_hf_state        = nullptr;  // [max_batch]
  int32_t*                                    d_hf_mode         = nullptr;  // [max_batch] 0..5
  int32_t*                                    d_hf_target_m     = nullptr;  // [max_batch] 16/32/48/64
  int32_t*                                    d_hf_continue     = nullptr;  // [max_batch] 0/1
  int32_t*                                    d_hop3_anchor     = nullptr;  // [max_batch]
  int32_t*                                    d_hop3_pos0       = nullptr;  // [max_batch]
  int32_t*                                    d_hop3_draft_toks = nullptr;  // [max_batch, 16]
  int32_t*                                    d_hop3_draft_len  = nullptr;  // [max_batch]
  int32_t*                                    d_hop3_cand_ids   = nullptr;  // [max_batch, 15 * 16]
  float*                                      d_hop3_cand_q     = nullptr;  // [max_batch, 15 * 16]
  int32_t*                                    d_hop4_anchor     = nullptr;  // [max_batch]
  int32_t*                                    d_hop4_pos0       = nullptr;  // [max_batch]
  int32_t*                                    d_hop4_draft_toks = nullptr;  // [max_batch, 16]
  int32_t*                                    d_hop4_draft_len  = nullptr;  // [max_batch]
  int32_t*                                    d_hop4_cand_ids   = nullptr;  // [max_batch, 15 * 16]
  float*                                      d_hop4_cand_q     = nullptr;  // [max_batch, 15 * 16]
  int32_t*                                    d_hf_sam_toks     = nullptr;  // [max_batch, 48]
  int32_t*                                    d_hf_sam_len      = nullptr;  // [max_batch]
  int32_t*                                    d_hf_sam_byp      = nullptr;  // [max_batch]
  uint64_t*                                   d_hf_step_counts  = nullptr;  // [6]: hop1..hop4, sam32, sam64
  uint64_t*                                   d_hf_ts           = nullptr;  // [3]: %globaltimer hop1_t0, hop1_t1, ver_t0

  // Wave 4-N5 Grace Coherent C2C device state
  glimmer_grace::GlimmerGracePollMeta*    d_grace_poll_meta    = nullptr;  // [max_batch]
  glimmer_grace::GlimmerWhileDecideState* d_while_decide_state = nullptr;  // [1]
  int32_t*                                d_sam_matched_len    = nullptr;  // [max_batch]

  // Wave 9 OmniTrie-64 (M=32..64) + B6-2 Shifted Suffix + optional B5-1 Online Head hook
  glimmer_tree64::GlimmerOmniTree64            omni_tree64{};
  glimmer_tree64::ShiftedSuffixBranch*         d_b62_branch     = nullptr;  // [max_batch]
  const glimmer_df2_online::B51OnlineHeadView* b51_head_view    = nullptr;  // non-owning optional hook
  const float*                                 d_b51_hidden_f32 = nullptr;  // optional FP32 hidden [K, 6656] override
  uint64_t                                     b51_gen          = 0ULL;     // monotonic gen bumped on re-init/destroy

  void attach_b51_head(
      const glimmer_df2_online::B51OnlineHeadView* v,
      const float* d_hidden_f32_override = nullptr,
      uint64_t     gen_override          = 0ULL) noexcept {
    b51_head_view    = v;
    d_b51_hidden_f32 = d_hidden_f32_override;
    b51_gen          = (gen_override != 0ULL) ? gen_override : (b51_gen + 1ULL);
  }

  // Wave 4/5/9 Low-Priority Overlapped Context KV Inject Stream (`s_ctx`) + Isolated Staging (M <= 64!)
  cudaStream_t    s_ctx           = nullptr;
  const strata::locality_domain::ProcessSmQuotaPartitioner* sm_quota_partitioner = nullptr;
  mutable uint64_t h_last_stats_drafted = 0ULL;
  cudaEvent_t     ev_tap49        = nullptr;
  cudaEvent_t     ev_ctx_done     = nullptr;
  float*          d_ctx_kv_stage  = nullptr;  // [5, 32, 2048] FP32
  float*          d_ctx_h_stage   = nullptr;  // [32, 6656] FP32
  float*          d_ctx_x_stage   = nullptr;  // [32, 6656] FP32
  GlimmerNVFP4Act d_ctx_act_nv{};             // [32, 33280] NVFP4
  __half*         d_ctx_act_f16   = nullptr;  // [32, 33280] FP16
  float*          d_ctx_part_f32  = nullptr;  // Isolated sm_8x Split-K scratch (prevents race with main stream!)
  int64_t         ctx_part_f32_cap = 0;

  // Single-DMA device readback packet + pinned host staging buffer
  GlimmerSingleReadbackPacket* d_single_pkt = nullptr;
  GlimmerSpecPinnedSlotMeta* h_meta = nullptr;

  bool initialized() const noexcept {
    return max_batch > 0 && d_draft_toks != nullptr && d_out_tokens != nullptr && d_stats != nullptr;
  }

  cudaError_t init(
      int32_t batch_cap        = 1,
      int32_t max_gen_tokens   = 256,
      int32_t alloc_logits_v   = 0,
      cudaStream_t stream      = 0) {
    destroy();
    if (batch_cap < 1 || batch_cap > kSpecMaxBatch || max_gen_tokens < kSpecBlockStride) {
      return cudaErrorInvalidValue;
    }
    max_batch        = batch_cap;
    max_gen          = max_gen_tokens;
    logits_vocab_cap = (alloc_logits_v > 0) ? alloc_logits_v : 0;

    auto alloc_z = [&](auto*& ptr, size_t count) -> cudaError_t {
      const size_t bytes = count * sizeof(*ptr);
      cudaError_t ce = cudaMalloc(&ptr, bytes);
      if (ce != cudaSuccess) return ce;
      return cudaMemsetAsync(ptr, 0, bytes, stream);
    };

    const size_t B    = static_cast<size_t>(max_batch);
    const size_t B16  = B * kSpecBlockStride;
    const size_t B32  = B * kSpecMaxVerifyNodes;
    const size_t B15  = B * kSpecMaxDraftK;
    const size_t B240 = B * kSpecMaxDraftK * kSpecMaxCands;

    cudaError_t ce = cudaSuccess;
    if ((ce = alloc_z(d_draft_toks,      B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_sam_draft_toks,  B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verify_tokens,   B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_draft_len,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_sam_draft_len,   B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cand_ids,        B240)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cand_q,          B240)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cand_q_cal,      B240)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verify_argmax,   B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verify_p_top1,   B16))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verify_p_draft,  B16))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verified_toks,   B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verified_n_acc,  B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verified_bonus,  B))    != cudaSuccess) { destroy(); return ce; }

    if ((ce = alloc_z(d_out_tokens,      B * static_cast<size_t>(max_gen))) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_out_count,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_round_emitted,   B32))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_round_n_emitted, B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_n_accepted,      B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_total_accepted,  B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_bonus_tok,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_anchor_tok,      B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_pos0,            B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_prev_pos0,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_stop_flag,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_stop_ids,        kSpecMaxStopIds)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_n_stop_ids,      1))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_max_new_tokens,  1))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_max_rounds,      1))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_bypass_flag,     B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_slot_ids,        B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_lenient_streak,  B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_sam_meta,        B))    != cudaSuccess) { destroy(); return ce; }

    if ((ce = alloc_z(d_temperatures,    B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_greedy_mask,     B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_top_k,           B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_top_p,           B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_min_p,           B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_walk_uniforms,   B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_draft_uniforms,  B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_verify_uniforms, B16))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_rng_state,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_req_seeds,       B))    != cudaSuccess) { destroy(); return ce; }

    if ((ce = alloc_z(d_calib_exp,       B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_calib_obs,       B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_calib_grad,      B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_calib_valid,     B15))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_stats,           1))    != cudaSuccess) { destroy(); return ce; }

    if (logits_vocab_cap > 0) {
      const size_t lcnt = B32 * static_cast<size_t>(logits_vocab_cap);
      if ((ce = alloc_z(d_verify_logits, lcnt)) != cudaSuccess) { destroy(); return ce; }
    }

    if ((ce = calib.allocate(stream))               != cudaSuccess) { destroy(); return ce; }
    if ((ce = tree.allocate(max_batch))             != cudaSuccess) { destroy(); return ce; }
    if ((ce = fast_verify_scratch.allocate(max_batch)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_tree16_mask_u64,     B16))  != cudaSuccess) { destroy(); return ce; }

    // Wave 5 CascadeDF2 buffers (seed d_cascade_lat with measured GB10 defaults!)
    if ((ce = cascade_tree.allocate(max_batch))     != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_lat,         1))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_stats,       B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_mode,        B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_target_m,    B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_do_hop2,     B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_do_ver32,    B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_anchor,         B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_pos0,           B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_draft_toks,     B16))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_draft_len,      B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_cand_ids,       B240)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop2_cand_q,         B240)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_sam_toks,    B16))  != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_sam_len,     B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_sam_byp,     B))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_step_counts, 3))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_ts,          3))    != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_cascade_obs_counts,  3))    != cudaSuccess) { destroy(); return ce; }
    {
      // Wave 9+11 Hardware-aware CascadeDF2 latency initialization (with env overrides
      // and conservative RTX 5090 M=32 seed so unmeasured bursts do not over-promote).
      const CascadeRuntimePolicy pol = resolve_cascade_runtime_policy();
      glimmer_cascade::CascadeLatencyModel init_lat{};
      const auto& hw_p = glimmer_hw::glimmer_device_profile();
      if (hw_p.sm_arch_tag >= 120 && hw_p.num_sms > 64) {
        init_lat.t_draft_ms = 2.2f;
        init_lat.t_ver16_ms = 11.5f;
        init_lat.t_ver32_ms = 14.5f;
      } else if (hw_p.sm_arch_tag == 89) {
        init_lat.t_draft_ms = 4.0f;
        init_lat.t_ver16_ms = 22.0f;
        init_lat.t_ver32_ms = 30.0f;
      } else if (hw_p.sm_arch_tag == 86) {
        init_lat.t_draft_ms = 5.5f;
        init_lat.t_ver16_ms = 32.0f;
        init_lat.t_ver32_ms = 43.0f;
      } else {
        init_lat.t_draft_ms = 7.0f;
        init_lat.t_ver16_ms = 58.0f;
        init_lat.t_ver32_ms = 78.0f;
      }
      if (pol.t_draft_ms_override > 0.0f) init_lat.t_draft_ms = pol.t_draft_ms_override;
      if (pol.t_ver16_ms_override > 0.0f) init_lat.t_ver16_ms = pol.t_ver16_ms_override;
      if (pol.t_ver32_ms_override > 0.0f) init_lat.t_ver32_ms = pol.t_ver32_ms_override;
      init_lat.t_ver32_ms = std::max<float>(init_lat.t_ver32_ms, init_lat.t_ver16_ms * pol.min_m32_ratio);
      if ((ce = cudaMemcpyAsync(d_cascade_lat, &init_lat, sizeof(init_lat),
                                cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
        destroy();
        return ce;
      }
    }

    // Reflexive Multi-Hop Hyper-Flash buffers (~16 KiB/slot; hardware-calibrated desktop defaults)
    if ((ce = hf_tree.allocate(max_batch))                != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_lat,          1))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_state,        B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_mode,         B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_target_m,     B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_continue,     B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_anchor,     B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_pos0,       B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_draft_toks, B16))            != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_draft_len,  B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_cand_ids,   B240))           != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop3_cand_q,     B240))           != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_anchor,     B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_pos0,       B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_draft_toks, B16))            != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_draft_len,  B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_cand_ids,   B240))           != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hop4_cand_q,     B240))           != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_sam_toks,     B * 48))         != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_sam_len,      B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_sam_byp,      B))              != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_step_counts,  glimmer_hyperflash::kNumHyperFlashModes)) != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_hf_ts,           3))              != cudaSuccess) { destroy(); return ce; }
    {
      glimmer_hyperflash::HyperFlashLatencyModel init_hf_lat{};
      init_hf_lat.obs_mask = 0u;  // Unmeasured until real %globaltimer samples arrive (never shadows cfg!)
      init_hf_lat.mode_tag = 0u;
      const auto& hw_p = glimmer_hw::glimmer_device_profile();
      if (hw_p.sm_arch_tag >= 120 && hw_p.num_sms > 64) {
        init_hf_lat.t_flash_ms = 2.2f;
        init_hf_lat.t_ver16_ms = 11.5f;
        init_hf_lat.t_ver32_ms = 14.5f;
        init_hf_lat.t_ver48_ms = 16.0f;
        init_hf_lat.t_ver64_ms = 17.5f;
      } else if (hw_p.sm_arch_tag == 89) {
        init_hf_lat.t_flash_ms = 4.0f;
        init_hf_lat.t_ver16_ms = 22.0f;
        init_hf_lat.t_ver32_ms = 30.0f;
        init_hf_lat.t_ver48_ms = 35.0f;
        init_hf_lat.t_ver64_ms = 40.0f;
      } else if (hw_p.sm_arch_tag == 86) {
        init_hf_lat.t_flash_ms = 5.5f;
        init_hf_lat.t_ver16_ms = 32.0f;
        init_hf_lat.t_ver32_ms = 43.0f;
        init_hf_lat.t_ver48_ms = 50.0f;
        init_hf_lat.t_ver64_ms = 57.0f;
      } else {
        init_hf_lat.t_flash_ms = 7.0f;
        init_hf_lat.t_ver16_ms = 55.4f;
        init_hf_lat.t_ver32_ms = 65.0f;
        init_hf_lat.t_ver48_ms = 70.0f;
        init_hf_lat.t_ver64_ms = 75.0f;
      }
      if ((ce = cudaMemcpyAsync(d_hf_lat, &init_hf_lat, sizeof(init_hf_lat),
                                cudaMemcpyHostToDevice, stream)) != cudaSuccess) {
        destroy();
        return ce;
      }
    }

    // Wave 9 OmniTrie-64 & B6-2 shifted-suffix buffers
    if ((ce = omni_tree64.allocate(max_batch))      != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_b62_branch,         B))     != cudaSuccess) { destroy(); return ce; }

    if ((ce = alloc_z(d_grace_poll_meta,    B))     != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_while_decide_state, 1))     != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_sam_matched_len,    B))     != cudaSuccess) { destroy(); return ce; }
    if ((ce = alloc_z(d_single_pkt,         1))     != cudaSuccess) { destroy(); return ce; }

    ce = cudaHostAlloc(reinterpret_cast<void**>(&h_meta),
                       sizeof(GlimmerSpecPinnedSlotMeta), cudaHostAllocDefault);
    if (ce != cudaSuccess) { h_meta = nullptr; destroy(); return ce; }
    std::memset(h_meta, 0, sizeof(GlimmerSpecPinnedSlotMeta));

    return cudaSuccess;
  }

  inline void set_sm_quota_partitioner(
      const strata::locality_domain::ProcessSmQuotaPartitioner* part) noexcept {
    sm_quota_partitioner = part;
  }

  // Lazy initializer for low-priority overlapped Context KV Inject stream (`s_ctx`) + isolated staging (M <= 32!)
  cudaError_t init_async_ctx_stream(cudaStream_t check_stream = nullptr) {
    if (s_ctx != nullptr && d_ctx_kv_stage != nullptr &&
        ev_tap49 != nullptr && ev_ctx_done != nullptr) {
      return cudaSuccess;
    }
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(check_stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return cudaErrorStreamCaptureUnsupported;
    }
    if (cs != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
    destroy_async_ctx_stream();
    cudaError_t ce = cudaSuccess;
    if (sm_quota_partitioner != nullptr && sm_quota_partitioner->active) {
      if (!sm_quota_partitioner->create_aux_stream(&s_ctx, cudaStreamNonBlocking)) {
        ce = cudaErrorUnknown;
      }
    } else {
      int low_p = 0, high_p = 0;
      cudaDeviceGetStreamPriorityRange(&low_p, &high_p);
      ce = cudaStreamCreateWithPriority(&s_ctx, cudaStreamNonBlocking, low_p);
    }
    if (ce != cudaSuccess) { destroy_async_ctx_stream(); return ce; }
    ce = cudaEventCreateWithFlags(&ev_tap49, cudaEventDisableTiming);
    if (ce != cudaSuccess) { destroy_async_ctx_stream(); return ce; }
    ce = cudaEventCreateWithFlags(&ev_ctx_done, cudaEventDisableTiming);
    if (ce != cudaSuccess) { destroy_async_ctx_stream(); return ce; }
    const int32_t H = kGlimmerHiddenSize;
    const int32_t FC_IN = kGlimmerNumExtract * H;
    const int32_t KV2 = 2 * kGlimmerNumKvHeads * kGlimmerHeadDim;
    auto ca = [&](auto*& p, size_t cnt) -> cudaError_t {
      return cudaMalloc(&p, cnt * sizeof(*p));
    };
    const int64_t need_ctx_part = 2ll * kSpecMaxVerifyNodes * H;
    if ((ce = ca(d_ctx_kv_stage,  static_cast<size_t>(kGlimmerNumLayers) * kSpecMaxVerifyNodes * KV2)) != cudaSuccess ||
        (ce = ca(d_ctx_h_stage,   static_cast<size_t>(kSpecMaxVerifyNodes) * H))                       != cudaSuccess ||
        (ce = ca(d_ctx_x_stage,   static_cast<size_t>(kSpecMaxVerifyNodes) * H))                       != cudaSuccess ||
        (ce = ca(d_ctx_act_nv.q,  static_cast<size_t>(kSpecMaxVerifyNodes) * (FC_IN >> 1)))            != cudaSuccess ||
        (ce = ca(d_ctx_act_nv.sc, static_cast<size_t>(kSpecMaxVerifyNodes) * (FC_IN >> 4)))            != cudaSuccess ||
        (ce = ca(d_ctx_act_nv.s2, static_cast<size_t>(kSpecMaxVerifyNodes)))                           != cudaSuccess ||
        (ce = ca(d_ctx_act_f16,   static_cast<size_t>(kSpecMaxVerifyNodes) * FC_IN))                   != cudaSuccess ||
        (ce = ca(d_ctx_part_f32,  static_cast<size_t>(need_ctx_part)))                                 != cudaSuccess) {
      destroy_async_ctx_stream();
      return ce;
    }
    ctx_part_f32_cap = need_ctx_part;
    d_ctx_act_nv.cols = FC_IN;
    return cudaSuccess;
  }

  void destroy_async_ctx_stream() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_ctx_kv_stage); freep(d_ctx_h_stage); freep(d_ctx_x_stage);
    freep(d_ctx_act_nv.q); freep(d_ctx_act_nv.sc); freep(d_ctx_act_nv.s2);
    freep(d_ctx_act_f16); freep(d_ctx_part_f32);
    ctx_part_f32_cap = 0;
    if (ev_tap49)    { cudaEventDestroy(ev_tap49);    ev_tap49    = nullptr; }
    if (ev_ctx_done) { cudaEventDestroy(ev_ctx_done); ev_ctx_done = nullptr; }
    if (s_ctx)       { cudaStreamDestroy(s_ctx);      s_ctx       = nullptr; }
  }

  void destroy() noexcept {
    destroy_async_ctx_stream();
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_draft_toks); freep(d_sam_draft_toks); freep(d_verify_tokens);
    freep(d_draft_len); freep(d_sam_draft_len);
    freep(d_cand_ids); freep(d_cand_q); freep(d_cand_q_cal);
    freep(d_verify_logits); freep(d_verify_argmax);
    freep(d_verify_p_top1); freep(d_verify_p_draft);
    freep(d_verified_toks); freep(d_verified_n_acc); freep(d_verified_bonus);
    freep(d_out_tokens); freep(d_out_count);
    freep(d_round_emitted); freep(d_round_n_emitted);
    freep(d_n_accepted); freep(d_total_accepted); freep(d_bonus_tok);
    freep(d_anchor_tok); freep(d_pos0); freep(d_prev_pos0);
    freep(d_stop_flag); freep(d_stop_ids); freep(d_n_stop_ids); freep(d_max_new_tokens); freep(d_max_rounds);
    freep(d_bypass_flag); freep(d_slot_ids); freep(d_lenient_streak); freep(d_sam_meta);
    freep(d_temperatures); freep(d_greedy_mask); freep(d_top_k); freep(d_top_p); freep(d_min_p);
    freep(d_walk_uniforms); freep(d_draft_uniforms); freep(d_verify_uniforms);
    freep(d_rng_state); freep(d_req_seeds);
    freep(d_calib_exp); freep(d_calib_obs); freep(d_calib_grad); freep(d_calib_valid);
    freep(d_stats);
    freep(d_tree16_mask_u64);
    freep(d_cascade_lat); freep(d_cascade_stats);
    freep(d_cascade_mode); freep(d_cascade_target_m);
    freep(d_cascade_do_hop2); freep(d_cascade_do_ver32);
    freep(d_hop2_anchor); freep(d_hop2_pos0);
    freep(d_hop2_draft_toks); freep(d_hop2_draft_len);
    freep(d_hop2_cand_ids); freep(d_hop2_cand_q);
    freep(d_cascade_sam_toks); freep(d_cascade_sam_len); freep(d_cascade_sam_byp);
    freep(d_cascade_step_counts);
    freep(d_cascade_ts);
    freep(d_cascade_obs_counts);
    freep(d_hf_lat); freep(d_hf_state);
    freep(d_hf_mode); freep(d_hf_target_m); freep(d_hf_continue);
    freep(d_hop3_anchor); freep(d_hop3_pos0);
    freep(d_hop3_draft_toks); freep(d_hop3_draft_len);
    freep(d_hop3_cand_ids); freep(d_hop3_cand_q);
    freep(d_hop4_anchor); freep(d_hop4_pos0);
    freep(d_hop4_draft_toks); freep(d_hop4_draft_len);
    freep(d_hop4_cand_ids); freep(d_hop4_cand_q);
    freep(d_hf_sam_toks); freep(d_hf_sam_len); freep(d_hf_sam_byp);
    freep(d_hf_step_counts);
    freep(d_hf_ts);
    freep(d_b62_branch);
    freep(d_grace_poll_meta); freep(d_while_decide_state); freep(d_sam_matched_len); freep(d_single_pkt);
    calib.free_buffers();
    tree.free_buffers();
    fast_verify_scratch.free_buffers();
    cascade_tree.free_buffers();
    hf_tree.free_buffers();
    omni_tree64.free_buffers();
    b51_head_view    = nullptr;
    d_b51_hidden_f32 = nullptr;
    if (h_meta) { cudaFreeHost(h_meta); h_meta = nullptr; }
    max_batch = 0;
    max_gen   = 0;
    logits_vocab_cap = 0;
  }

  cudaError_t reset_stats(cudaStream_t stream = 0) const {
    if (!d_stats) return cudaErrorInvalidValue;
    h_last_stats_drafted = 0ULL;
    cudaError_t ce = cudaMemsetAsync(d_stats, 0, sizeof(GlimmerSpecStats), stream);
    if (ce != cudaSuccess) return ce;
    if (d_cascade_step_counts) {
      ce = cudaMemsetAsync(d_cascade_step_counts, 0, 3 * sizeof(uint64_t), stream);
      if (ce != cudaSuccess) return ce;
    }
    if (d_hf_step_counts) {
      ce = cudaMemsetAsync(d_hf_step_counts, 0,
                           glimmer_hyperflash::kNumHyperFlashModes * sizeof(uint64_t), stream);
    }
    return ce;
  }

  cudaError_t fetch_cascade_counts(uint64_t out_counts[3], cudaStream_t stream = 0) const {
    if (!out_counts) return cudaErrorInvalidValue;
    out_counts[0] = out_counts[1] = out_counts[2] = 0ULL;
    if (!d_cascade_step_counts) return cudaSuccess;
    cudaError_t ce = cudaMemcpyAsync(out_counts, d_cascade_step_counts,
                                     3 * sizeof(uint64_t), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    return cudaStreamSynchronize(stream);
  }

  cudaError_t fetch_stats(GlimmerSpecStats* out, cudaStream_t stream = 0) const {
    if (!d_stats || !out) return cudaErrorInvalidValue;
    cudaError_t ce = cudaMemcpyAsync(out, d_stats, sizeof(GlimmerSpecStats), cudaMemcpyDeviceToHost, stream);
    if (ce != cudaSuccess) return ce;
    return cudaStreamSynchronize(stream);
  }

  cudaError_t reset_calibration(cudaStream_t stream = 0) const {
    return calib.reset(stream);
  }

  ~GlimmerSpecDevLoopState() { destroy(); }
  GlimmerSpecDevLoopState() = default;
  GlimmerSpecDevLoopState(const GlimmerSpecDevLoopState&) = delete;
  GlimmerSpecDevLoopState& operator=(const GlimmerSpecDevLoopState&) = delete;
};

