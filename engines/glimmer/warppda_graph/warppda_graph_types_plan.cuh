// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_warppda_graph.cuh (inside namespace glimmer_warppda_graph).
using glimmer_warp_pda::WarpPdaCursor;
using glimmer_warp_pda::WarpPdaTable;
using glimmer_warp_pda::WarpPdaWirePayload;
using glimmer_warp_pda::kClassMaskWords;
using glimmer_warp_pda::kClsInvalid;
using glimmer_warp_pda::kInvalidState;
using glimmer_warp_pda::kPdaVocabSize;
using glimmer_warp_pda::kTokenTransClsBytes;
using glimmer_warp_pda::eval_4cls_bits_warp;
using glimmer_warp_pda::pda_advance_cursor_scalar;
using glimmer_warp_pda::pda_apply_transition;
using glimmer_warp_pda::pda_can_transition;
using glimmer_warp_pda::pda_eval_state_scalar;
using glimmer_warp_pda::pda_invalid_entry;
using glimmer_warp_pda::warp_eval_state_valid_classes;

// =============================================================================
// 1. Fixed-Shape Graph Constants & POD Device Control / Plan / Commit Structs
// =============================================================================

#if defined(__CUDACC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
#define GLIMMER_WARPPDA_HAS_COND_GRAPH 1
#else
#define GLIMMER_WARPPDA_HAS_COND_GRAPH 0
#endif

// Fixed M=16 CUDA Graph capture shape for single-hop DFlash-2 (K=15) grammar verification
// (preserves the 128-byte WarpPdaCommitPacket ABI & <= 256-CTA graph footprint; eager and
// Hyper-Flash Tree-32/48/64 sparse grammar rounds use WarpPdaSparseLmWorkspace kWarpPdaMaxM=64!).
static constexpr int32_t  kGraphVerifyM      = 16;          // Fixed M=16 CUDA Graph shape (TP=1/2/4!)
static constexpr int32_t  kVerifyCtasPerRow  = 16;          // 16 CTAs/row x 16 rows = 256 CTAs max
static constexpr int32_t  kMaxEosIds         = 16;          // Max on-GPU EOS token IDs
static constexpr int32_t  kMaxMultiRounds    = 64;          // Max rounds inside one multi-round burst
static constexpr int32_t  kMaxMultiOut       = kMaxMultiRounds * kGraphVerifyM; // 1024 tokens (4 KiB)
static constexpr uint32_t kPhiloxTagAccept   = 0x57504441u; // "WPDA" independent accept stream tag
static constexpr uint32_t kPhiloxTagExpRace  = 0x57504442u; // "WPDB" independent Exp-Race stream tag

#if GLIMMER_WARPPDA_HAS_COND_GRAPH
using WarpPdaCondHandle_t = cudaGraphConditionalHandle;
#else
using WarpPdaCondHandle_t = unsigned long long;
#endif

enum WarpPdaStopReason : int32_t {
  kStopNone       = 0,
  kStopMaxRounds  = 1,
  kStopMaxOut     = 2,
  kStopRemCtx     = 3,
  kStopEos        = 4,
  kStopAccept     = 5,
  kStopDeadState  = 6,
  kStopDesync     = 7,
  kStopZeroCommit = 8,
  kStopCancelled  = 9,
};

enum WarpPdaDraftIndexMode : uint8_t {
  kDraftPositional      = 0u, // Live DFlash-2: draft[m] predicts output offset m
  kDraftPackedStochastic= 1u, // Legacy packed stochastic drafts: draft[stoch_idx]
  kDraftAutoAlign       = 2u, // Live DFlash-2 with 1-token formatting-shift re-lock on forced tokens
};

enum WarpPdaCommitStatus : int32_t {
  kStatusOk         = 0,  // Clean commit (1..16 tokens)
  kStatusDeadState  = 1,  // Fail-closed: PDA at accept/dead state (valid_cnt == 0) -> GLIMMER_ERR_STATE
  kStatusDesync     = 2,  // Fail-closed: invalid transition / corrupted logits -> GLIMMER_ERR_STATE
  kStatusZeroCommit = 3,  // No tokens could be planned (e.g. m_cap == 0)
};

// Tiny H2D control packet copied once per round (112 B, async, ZERO host sync!)
struct alignas(16) WarpPdaRoundCtrl {
  uint64_t rng_seed;
  int32_t  anchor_tok;
  int32_t  pos0;
  int32_t  m_cap;                    // min(kGraphVerifyM, max_out_tokens, rem_ctx)
  int32_t  k_df2;                    // number of DF2 draft tokens available (0..16)
  float    temperature;              // <= 0.0f => greedy; > 0.0f => exact 0.0 KL sampled
  int32_t  n_eos;                    // 0..kMaxEosIds
  int32_t  eos_ids[kMaxEosIds];      // on-GPU EOS stop IDs
  uint8_t  draft_index_mode;         // WarpPdaDraftIndexMode
  uint8_t  has_df2_drafts;           // 1 iff d_draft_toks populated this round
  uint8_t  is_sampled;               // 1 iff temperature > 0.0f
  uint8_t  has_filter;               // 1 iff top_k / top_p / min_p filter active
  float    top_p;                    // (0, 1) enables nucleus sampling over valid tokens
  float    min_p;                    // (0, 1] enables min_p filtering over valid tokens
  int32_t  top_k;                    // (0, vocab_size) enables top_k filtering over valid tokens
};
static_assert(sizeof(WarpPdaRoundCtrl) == 112 && alignof(WarpPdaRoundCtrl) == 16,
              "WarpPdaRoundCtrl layout check");

// Device-resident control & summary state for conditional WHILE multi-round bursts
struct alignas(16) WarpPdaMultiCtrl {
  int32_t       max_rounds;
  int32_t       max_out_tokens;
  int32_t       total_rem_ctx;
  int32_t       round_idx;
  int32_t       total_committed;
  int32_t       total_accepted;
  int32_t       total_forced;
  int32_t       total_stochastic;
  int32_t       total_df2_accepted;
  int32_t       total_df2_offered;
  int32_t       last_status;
  int32_t       hit_eos;
  int32_t       hit_accept;
  int32_t       stop_reason;
  int32_t       prev_pos0;
  int32_t       new_pos0;
  int32_t       next_anchor_tok;
  uint32_t      cancel_slot_bit;
  uint32_t      cancel_expected_gen;
  uint32_t      pad0;
  WarpPdaCursor final_cursor;
};
static_assert(alignof(WarpPdaMultiCtrl) == 16, "WarpPdaMultiCtrl must be 16B aligned");

struct WarpPdaMultiCommitPacket {
  int32_t       rounds_executed      = 0;
  int32_t       n_committed          = 0;
  int32_t       n_accepted           = 0;
  int32_t       prev_pos0            = 0;
  int32_t       new_pos0             = 0;
  int32_t       committed_forced     = 0;
  int32_t       committed_stochastic = 0;
  int32_t       df2_accepted         = 0;
  int32_t       df2_offered          = 0;
  int32_t       last_status          = kStatusOk;
  int32_t       hit_eos              = 0;
  int32_t       hit_accept           = 0;
  int32_t       stop_reason          = kStopNone;
  int32_t       next_anchor_tok      = 0;
  WarpPdaCursor next_cursor{};
};

// Device-resident per-round plan produced in 1 warp (< 1 us) by k_warppda_plan_and_splice_block
struct alignas(16) WarpPdaGraphPlan {
  int32_t  plan_tokens[kGraphVerifyM];                        // planned token IDs (-1 for bonus slot)
  uint8_t  is_forced[kGraphVerifyM];                          // 1 iff |Valid| == 1 (P == 1.0, 0.0 KL)
  uint8_t  row_needs_mask[kGraphVerifyM];                     // 1 iff m < active_slots && !is_forced[m]
  uint8_t  states[kGraphVerifyM];                             // PDA state BEFORE emitting slot m
  uint64_t stacks[kGraphVerifyM];                             // 8-deep PDA stack BEFORE emitting slot m
  uint32_t valid_tok_counts[kGraphVerifyM];                   // exact |Valid(s, stack)| at slot m
  uint32_t valid_cls_masks[kGraphVerifyM][kClassMaskWords];   // exact 256-bit class mask at slot m
  int32_t  plan_len;                                          // planned tokens in [0..m_cap]
  int32_t  active_slots;                                      // plan_len + has_bonus_slot (<= m_cap)
  int32_t  has_bonus_slot;                                    // 1 iff slot plan_len is un-drafted bonus
  int32_t  forced_planned;                                    // count of forced tokens in plan
  int32_t  stoch_planned;                                     // count of drafted stochastic tokens in plan
  int32_t  df2_rejected;                                      // 1 if a DF2 draft violated grammar
  int32_t  dead_at_start;                                     // 1 if initial cursor had valid_cnt == 0
  int32_t  reached_accept_plan;                               // 1 if plan reached (accept_state, stack=0)
  uint8_t  end_state;
  uint8_t  pad[7];
  uint64_t end_stack;
  // Tree-16 / Linear-Chain unified topology metadata (0B overhead on linear rounds!)
  int32_t  tree_parent[kGraphVerifyM];                        // parent node idx (-1 root, -2 pad)
  int32_t  tree_depth[kGraphVerifyM];                         // depth from root 0 (0..15)
  uint64_t tree_mask[kGraphVerifyM];                          // 64-bit ancestor mask (self + ancestors)
  int32_t  node_tokens[kGraphVerifyM];                        // verify input token at node i (node 0 = anchor)
  int32_t  is_tree_plan;                                      // 0 = linear chain, 1 = branched Tree-16
  int32_t  tree_nodes;                                        // active verify nodes in [0..m_cap]
};
static_assert(alignof(WarpPdaGraphPlan) == 16, "WarpPdaGraphPlan must be 16B aligned");

// Per-CTA greedy masked argmax partial (16 B x 16 CTAs x 16 rows = 4 KiB)
struct alignas(16) WarpPdaGreedyPartial {
  float    best_val;
  int32_t  best_idx;
  uint32_t has_valid;
  uint32_t pad;
};
static_assert(sizeof(WarpPdaGreedyPartial) == 16, "WarpPdaGreedyPartial must be 16 B");

// Per-CTA sampled masked FP32-fast + FP64-merged online-LSE + Exponential-Race partial
// (32 B x 16 CTAs x 16 rows = 8 KiB — runs at full FP32/SFU rate on GB10 & 5090, 0.000000 KL!)
struct alignas(16) WarpPdaSamplePartial {
  float    max_s;          // online max(logit / T) over valid tokens
  float    sum_e;          // online sum(exp(logit / T - max_s)) over valid tokens
  float    g_all_score;    // best Exp-Race score over ALL valid tokens
  float    g_excl_score;   // best Exp-Race score over valid tokens v != draft_tok
  float    draft_scaled;   // logit[draft_tok] / T (when draft_found == 1)
  int32_t  g_all_idx;      // winner over ALL valid tokens (-1 if empty)
  int32_t  g_excl_idx;     // winner over valid tokens != draft_tok (-1 if empty)
  uint32_t flags;          // bit 0: has_valid, bit 1: draft_found
};
static_assert(sizeof(WarpPdaSamplePartial) == 32, "WarpPdaSamplePartial must be 32 B");

// Single 128-byte D2H readback packet per round!
// Its device fields ALSO feed `GlimmerCommitContext` & `sam_pool.enqueue_ingest_dev_count` directly!
struct alignas(16) WarpPdaCommitPacket {
  int32_t       committed_tokens[kGraphVerifyM]; // offset   0..63 (feeds cctx.d_round_emitted & SAM!)
  int32_t       n_committed;                     // offset  64     (feeds cctx.d_n_committed & SAM!)
  int32_t       n_accepted;                      // offset  68     (feeds cctx.d_n_accepted)
  int32_t       prev_pos0;                       // offset  72     (feeds cctx.d_prev_pos0)
  int32_t       new_pos0;                        // offset  76     (feeds cctx.d_new_pos0)
  int32_t       committed_forced;                // offset  80     (zero-compute forced tokens)
  int32_t       committed_stochastic;            // offset  84     (masked stochastic tokens)
  int32_t       df2_accepted;                    // offset  88     (verified & accepted DF2 drafts)
  int32_t       df2_offered;                     // offset  92     (verified DF2 drafts)
  int32_t       status;                          // offset  96     (WarpPdaCommitStatus)
  int32_t       hit_eos;                         // offset 100
  int32_t       hit_accept;                      // offset 104
  int32_t       next_anchor_tok;                 // offset 108
  WarpPdaCursor next_cursor;                     // offset 112..127 (updated cursor mirror)
};
static_assert(sizeof(WarpPdaCommitPacket) == 128 && alignof(WarpPdaCommitPacket) == 16 &&
                  offsetof(WarpPdaCommitPacket, n_committed) == 64 &&
                  offsetof(WarpPdaCommitPacket, next_cursor) == 112,
              "WarpPdaCommitPacket must be exactly 128 B");

// =============================================================================
// 2. Callback Argument Descriptors (1-to-1 Drop-In Match for strata_glimmer_flash.cu!)
// =============================================================================

struct WarpPdaDraftArgs {
  const int32_t* d_anchor_tok   = nullptr; // [1] device pointer -> &d_ctrl->anchor_tok
  const int32_t* d_pos0         = nullptr; // [1] device pointer -> &d_ctrl->pos0
  int32_t        draft_k        = 15;      // fixed graph-capture draft length K
  int32_t*       d_draft_out    = nullptr; // [kGraphVerifyM]
  int32_t*       d_draft_len    = nullptr; // [1] (optional live valid count)
  int32_t*       d_cand_ids_out = nullptr; // [kGraphVerifyM * 16] (optional top-16 candidates)
};

struct WarpPdaPlanArgs {
  const WarpPdaTable*     d_table       = nullptr;
  const uint8_t*          d_tok_cls     = nullptr;
  const WarpPdaCursor*    d_cursor      = nullptr;
  const WarpPdaRoundCtrl* d_ctrl        = nullptr;
  const int32_t*          d_draft_toks  = nullptr;
  const int32_t*          d_draft_len   = nullptr;
  const int32_t*          d_cand_ids    = nullptr;
  const int32_t*          d_dflash_ran  = nullptr;
  int32_t                 vocab_size    = kPdaVocabSize;
  WarpPdaGraphPlan*       d_plan        = nullptr;
  int32_t*                d_verify_toks = nullptr;
};

struct WarpPdaVerifyArgs {
  int32_t                 n_verify_tokens    = kGraphVerifyM; // fixed M=16 for CUDA Graph (TP=1/2/4!)
  const int32_t*          d_verify_tokens    = nullptr;       // [16] = [anchor, plan[0..14]] or tree tokens
  const int32_t*          d_pos0             = nullptr;       // [1]  = &d_ctrl->pos0
  const int32_t*          d_active_rows      = nullptr;       // [1]  = &d_plan->active_slots (clamp padded KV!)
  const int32_t*          d_m_cap            = nullptr;       // [1]  = &d_ctrl->m_cap (clamp near rem_ctx < 16!)
  float*                  d_verify_logits    = nullptr;       // [16, vocab_size]
  int32_t                 vocab_size         = kPdaVocabSize;
  // Optional zero-spill fused LM-head direct-partials targets (populated by WarpPdaGraphRunner)
  const WarpPdaGraphPlan* d_plan             = nullptr;       // &d_plan_
  const WarpPdaRoundCtrl* d_ctrl             = nullptr;       // &d_ctrl_
  WarpPdaGreedyPartial*   d_greedy_partials  = nullptr;       // [16, kVerifyCtasPerRow]
  WarpPdaSamplePartial*   d_sample_partials  = nullptr;       // [16, kVerifyCtasPerRow]
  uint32_t*               d_row_tau_key      = nullptr;       // [16]
  int32_t                 n_partials_per_row = kVerifyCtasPerRow;
  // Unified Tree-16 / Linear-Chain verify mask & depth pointers
  const uint64_t*         d_tree_mask        = nullptr;       // [16] = d_plan->tree_mask
  const int32_t*          d_tree_depth       = nullptr;       // [16] = d_plan->tree_depth
};

struct WarpPdaCommitArgs {
  int32_t        n_verify_tokens         = kGraphVerifyM; // fixed M=16
  const int32_t* d_prev_pos0             = nullptr;       // [1] = &d_commit_pkt->prev_pos0
  const int32_t* d_new_pos0              = nullptr;       // [1] = &d_commit_pkt->new_pos0
  const int32_t* d_n_committed           = nullptr;       // [1] = &d_commit_pkt->n_committed
  const int32_t* d_n_accepted            = nullptr;       // [1] = &d_commit_pkt->n_accepted
  const int32_t* d_committed_tokens      = nullptr;       // [16] = d_commit_pkt->committed_tokens
  const int32_t* d_accepted_tree_indices = nullptr;       // [16] = d_accepted_tree_indices_
  const int32_t* d_is_tree_plan          = nullptr;       // [1]  = &d_plan->is_tree_plan
};

struct WarpPdaNoOpDraftFn {
  void operator()(const WarpPdaDraftArgs&, cudaStream_t) const noexcept {}
};

struct WarpPdaNoOpCommitFn {
  void operator()(const WarpPdaCommitArgs&, cudaStream_t) const noexcept {}
};

// =============================================================================
// 3. Device Inline Math & Comparison Helpers (0B Spill!)
// =============================================================================

namespace detail {

__host__ __device__ __forceinline__ int32_t clamp_tok(int32_t tok, int32_t vocab_size) noexcept {
  if (tok < 0 || tok >= vocab_size) return 0;
  return tok;
}

__host__ __device__ __forceinline__ bool is_nan_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
#else
  return std::isnan(x);
#endif
}

__host__ __device__ __forceinline__ bool is_finite_f32(float x) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
#else
  return std::isfinite(x);
#endif
}

__host__ __device__ __forceinline__ bool is_finite_f64(double x) noexcept {
#if defined(__CUDA_ARCH__)
  return ((__double_as_longlong(x) >> 52) & 0x7FFLL) != 0x7FFLL;
#else
  return std::isfinite(x);
#endif
}

__host__ __device__ __forceinline__ float sanitize_logit(float x) noexcept {
  return is_nan_f32(x) ? -INFINITY : x;
}

// Monotonic IEEE-754 float <-> uint32_t bijection (folds -0.0f to +0.0f), matches okc_spec.cuh!
__host__ __device__ __forceinline__ uint32_t float_to_ord_u32(float x) noexcept {
  const float y = x + 0.0f;
#if defined(__CUDA_ARCH__)
  const uint32_t b = __float_as_uint(y);
#else
  uint32_t b = 0u;
  std::memcpy(&b, &y, sizeof(b));
#endif
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__host__ __device__ __forceinline__ float ord_u32_to_float(uint32_t k) noexcept {
  const uint32_t b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
#if defined(__CUDA_ARCH__)
  return __uint_as_float(b);
#else
  float y = 0.0f;
  std::memcpy(&y, &b, sizeof(y));
  return y;
#endif
}

// Exact min_p threshold key in ordered uint32_t space (clamped <= max_k so argmax survives).
__host__ __device__ __forceinline__ uint32_t min_p_threshold_key(
    uint32_t max_k, double row_max, double inv_t, float min_p) noexcept {
  if (!(min_p > 0.0f)) return 0u;
  if (min_p >= 1.0f) return max_k;
  const double z_mp = row_max + ::log(static_cast<double>(min_p)) / inv_t;
  uint32_t mk = float_to_ord_u32(static_cast<float>(z_mp));
  if (mk < max_k) {
    const float z_cand = ord_u32_to_float(mk);
    if (::exp((static_cast<double>(z_cand) - row_max) * inv_t) < static_cast<double>(min_p)) {
      ++mk;
    }
  }
  return (mk > max_k) ? max_k : mk;
}

__device__ __forceinline__ uint32_t load_coherent_u32_sys(const uint32_t* ptr) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t val = 0u;
  asm volatile("ld.acquire.sys.global.b32 %0, [%1];"
               : "=r"(val)
               : "l"(reinterpret_cast<const void*>(ptr))
               : "memory");
  return val;
#else
  return *ptr;
#endif
}

static inline cudaError_t graph_add_node_compat(
    cudaGraphNode_t*       out,
    cudaGraph_t            g,
    const cudaGraphNode_t* deps,
    size_t                 ndep,
    cudaGraphNodeParams*   np) noexcept {
#if CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

static inline bool has_sampling_filter(
    float top_p, int32_t top_k, float min_p, int32_t vocab_size) noexcept {
  return (top_k > 0 && top_k < vocab_size) ||
         (top_p > 0.0f && top_p < 1.0f) ||
         (min_p > 0.0f);
}

// Full 53-bit tail-preserving -log(-log(u)) evaluated on the full-rate FP32/SFU pipe
// (ZERO 1/64-rate FP64 log() calls on Blackwell GB10 / RTX 5090!).
// Strictly finite over the full 53-bit uniform range u in (0, 1):
//   min = -log(-log(2^-54)) = -3.622471f, max = -log(2^-54) = +37.429947f (< 37.5f).
__host__ __device__ __forceinline__ float exp_race_neg_log_e_f32(uint64_t u64) noexcept {
  const uint64_t m53 = u64 >> 11;
  // Split at midpoint 2^52 so BOTH tails (u -> 0 and 1-u -> 0) keep full 24-bit mantissa!
  float E_v;
  if (m53 < (1ULL << 52)) {
    const float u_lo = (static_cast<float>(m53) + 0.5f) * 0x1.0p-53f;
    E_v = -logf(u_lo);
  } else {
    const uint64_t rem = (1ULL << 53) - m53; // in [1, 2^52]
    const float d = (static_cast<float>(rem) - 0.5f) * 0x1.0p-53f; // exact 1 - u in (0, 0.5]
    if (d < 1.0e-3f) {
      E_v = d * (1.0f + d * (0.5f + d * 0.33333334f));
    } else {
      E_v = -logf(1.0f - d);
    }
  }
  return -logf(E_v);
}

__host__ __device__ __forceinline__ float exp_race_score_f32(
    float z_v, float inv_t,
    uint64_t req_seed, uint32_t abs_pos, uint32_t vocab_id, uint32_t stream_tag) noexcept {
  const uint64_t u64 = glimmer_lm_unified::philox_u64(req_seed, abs_pos, vocab_id, stream_tag);
  return z_v * inv_t + exp_race_neg_log_e_f32(u64);
}

__host__ __device__ __forceinline__ bool greedy_better(
    uint32_t has_a, float val_a, int32_t idx_a,
    uint32_t has_b, float val_b, int32_t idx_b) noexcept {
  if (!has_a) return false;
  if (!has_b) return true;
  if (val_a != val_b) return val_a > val_b;
  return idx_a < idx_b;
}

__host__ __device__ __forceinline__ bool race_better_f32(
    int32_t idx_a, float score_a,
    int32_t idx_b, float score_b) noexcept {
  if (idx_a < 0) return false;
  if (idx_b < 0) return true;
  if (score_a != score_b) return score_a > score_b;
  return idx_a < idx_b;
}

__host__ __device__ __forceinline__ void lse_combine_f32(
    float& max_a, float& sum_a, float max_b, float sum_b) noexcept {
  if (sum_b <= 0.0f || !is_finite_f32(max_b)) return;
  if (sum_a <= 0.0f || !is_finite_f32(max_a)) {
    max_a = max_b;
    sum_a = sum_b;
    return;
  }
  const float m_new = (max_a >= max_b) ? max_a : max_b;
  sum_a = sum_a * expf(max_a - m_new) + sum_b * expf(max_b - m_new);
  max_a = m_new;
}

__host__ __device__ __forceinline__ void lse_add_sample_f32(
    float& max_s, float& sum_e, float scaled_val) noexcept {
  if (!is_finite_f32(scaled_val)) return;
  if (sum_e <= 0.0f || !is_finite_f32(max_s)) {
    max_s = scaled_val;
    sum_e = 1.0f;
    return;
  }
  if (scaled_val > max_s) {
    const float diff = max_s - scaled_val;
    sum_e = (diff > -80.0f ? sum_e * expf(diff) : 0.0f) + 1.0f;
    max_s = scaled_val;
  } else {
    const float diff = scaled_val - max_s;
    if (diff > -80.0f) sum_e += expf(diff);
  }
}

__host__ __device__ __forceinline__ void lse_combine_f64(
    double& max_a, double& sum_a, double max_b, double sum_b) noexcept {
  if (sum_b <= 0.0 || !is_finite_f64(max_b)) return;
  if (sum_a <= 0.0 || !is_finite_f64(max_a)) {
    max_a = max_b;
    sum_a = sum_b;
    return;
  }
  const double m_new = (max_a >= max_b) ? max_a : max_b;
  sum_a = sum_a * exp(max_a - m_new) + sum_b * exp(max_b - m_new);
  max_a = m_new;
}

__device__ __forceinline__ uint16_t pda_lookup_entry_dev(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    uint8_t state,
    int32_t tok) noexcept {
  if (__builtin_expect(__ldg(&tbl->state_fast_forced_tok[state]) == tok, 1)) {
    return __ldg(&tbl->state_fast_forced_entry[state]);
  }
  const uint8_t cls = __ldg(token_trans_cls + tok);
  return __ldg(&tbl->trans[state][cls]);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) noexcept {
  return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float warp_sum_f32(float v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

}  // namespace detail

// =============================================================================
// 4. Kernel 1: Device-Resident 1-Warp Planner & ForcedSplice + DF2 Fuser (< 1 us!)
// =============================================================================

__global__ __launch_bounds__(32, 4)
void k_warppda_plan_and_splice_block(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaCursor* __restrict__ d_cursor,
    const WarpPdaRoundCtrl* __restrict__ d_ctrl,
    const int32_t* __restrict__ d_draft_toks,     // [kGraphVerifyM] or nullptr
    const int32_t* __restrict__ d_draft_len,      // [1] or nullptr
    int32_t vocab_size,
    WarpPdaGraphPlan* __restrict__ out_plan,
    int32_t* __restrict__ out_verify_toks,        // [kGraphVerifyM]
    const int32_t* __restrict__ d_cand_ids = nullptr, // optional [kGraphVerifyM, cand_k] top-16 repair
    int32_t cand_k = 0) {
  if (blockIdx.x != 0) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int32_t anchor_tok = detail::clamp_tok(__ldg(&d_ctrl->anchor_tok), vocab_size);
  int32_t m_cap = __ldg(&d_ctrl->m_cap);
  if (m_cap < 0) m_cap = 0;
  if (m_cap > kGraphVerifyM) m_cap = kGraphVerifyM;

  int32_t k_df2 = (__ldg(&d_ctrl->has_df2_drafts) != 0u && d_draft_toks != nullptr)
                      ? __ldg(&d_ctrl->k_df2)
                      : 0;
  if (k_df2 < 0) k_df2 = 0;
  if (k_df2 > kGraphVerifyM) k_df2 = kGraphVerifyM;
  if (d_draft_len != nullptr && k_df2 > 0) {
    const int32_t dl = __ldg(d_draft_len);
    if (dl >= 0 && dl < k_df2) k_df2 = dl;
  }
  const uint8_t draft_mode = __ldg(&d_ctrl->draft_index_mode);

  // Coalesced warp-wide clear of per-slot flags & safe dummy padding in d_verify_toks[0..15]
  if (lane < kGraphVerifyM) {
    out_plan->plan_tokens[lane]      = -1;
    out_plan->is_forced[lane]        = 0u;
    out_plan->row_needs_mask[lane]   = 0u;
    out_plan->states[lane]           = kInvalidState;
    out_plan->stacks[lane]           = 0ULL;
    out_plan->valid_tok_counts[lane] = 0u;
    out_plan->tree_parent[lane]      = lane - 1;
    out_plan->tree_depth[lane]       = lane;
    out_plan->tree_mask[lane]        = (1ULL << (lane + 1)) - 1ULL;
    out_plan->node_tokens[lane]      = anchor_tok;
    out_verify_toks[lane]            = anchor_tok;
  }
  __syncwarp(); // A2-P0-1: Prevent Blackwell ITS intra-warp clear-vs-lane0-write race!

  uint8_t  cur_state      = d_cursor->state;
  uint64_t cur_stack      = d_cursor->stack;
  int32_t  m              = 0;
  int32_t  df_cursor      = 0;
  int32_t  forced_cnt     = 0;
  int32_t  stoch_cnt      = 0;
  int32_t  rej_df2        = 0;
  int32_t  hit_accept     = 0;
  int32_t  dead_at_start  = 0;
  int32_t  has_bonus_slot = 0;

  while (m < m_cap) {
    uint32_t my_word   = 0u;
    uint32_t valid_cnt = 0u;
    int32_t  forced_v  = -1;
    warp_eval_state_valid_classes(tbl, cur_state, cur_stack, lane, my_word, valid_cnt, forced_v);

    if (valid_cnt == 0u) {
      if (cur_state == __ldg(&tbl->accept_state) && cur_stack == 0ULL) {
        hit_accept = 1;
      }
      if (m == 0) {
        dead_at_start = 1;
      }
      break;
    }

    if (lane == 0) {
      out_plan->states[m]           = cur_state;
      out_plan->stacks[m]           = cur_stack;
      out_plan->valid_tok_counts[m] = valid_cnt;
    }
    if (lane < kClassMaskWords) {
      out_plan->valid_cls_masks[m][lane] = my_word;
    }

    if (valid_cnt == 1u && forced_v >= 0 && forced_v < vocab_size) {
      // Forced structural token: P_target(v* | prefix, mask) == 1.0 (0.000000 KL, 0 masking!)
      const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, cur_state, forced_v);
      const bool ok_f = pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut);
      if (!ok_f) {
        if (m == 0) dead_at_start = 1;
        break;
      }
      if (lane == 0) {
        out_plan->plan_tokens[m]    = forced_v;
        out_plan->is_forced[m]      = 1u;
        out_plan->row_needs_mask[m] = 0u;
        if (m + 1 < kGraphVerifyM) {
          out_verify_toks[m + 1]       = forced_v;
          out_plan->node_tokens[m + 1] = forced_v;
        }
      }
      // Keep DFlash-2 draft cursor synchronized with forced structural chains!
      if (draft_mode == kDraftPositional) {
        df_cursor = m + 1;
      } else if (draft_mode == kDraftAutoAlign) {
        if (d_draft_toks != nullptr && df_cursor < k_df2) {
          const int32_t d0 = __ldg(d_draft_toks + df_cursor);
          if (d0 == forced_v) {
            df_cursor += 1;
          } else if (df_cursor + 1 < k_df2 && __ldg(d_draft_toks + df_cursor + 1) == forced_v) {
            // Re-lock across a 1-token formatting shift (e.g. pretty-printed '\n' or space)!
            df_cursor += 2;
          } else if (df_cursor == m) {
            df_cursor += 1;
          }
        }
      }
      ++m;
      ++forced_cnt;
    } else {
      // Freeform / stochastic state (|Valid| > 1): validate DFlash-2 draft against PDA,
      // with optional top-K candidate repair when rank-1 violates JSON/grammar rules!
      const int32_t read_idx = (draft_mode == kDraftPositional) ? m : df_cursor;
      const bool have_draft  = (d_draft_toks != nullptr && read_idx < k_df2);
      bool ok_draft          = false;
      int32_t v_draft        = -1;
      uint16_t entry         = pda_invalid_entry();
      if (have_draft) {
        v_draft = __ldg(d_draft_toks + read_idx);
        if (v_draft >= 0 && v_draft < vocab_size) {
          const uint8_t cls = __ldg(token_trans_cls + v_draft);
          entry = __ldg(&tbl->trans[cur_state][cls]);
          ok_draft = pda_can_transition(entry, cur_stack, tbl->ret_state_lut);
        }
        if (!ok_draft && d_cand_ids != nullptr && cand_k > 0) {
          const int32_t ck = (cand_k < 16) ? cand_k : 16;
          const int32_t* crow = d_cand_ids + read_idx * cand_k;
          for (int32_t ci = 0; ci < ck; ++ci) {
            const int32_t vc = __ldg(crow + ci);
            if (vc >= 0 && vc < vocab_size) {
              const uint8_t ccls = __ldg(token_trans_cls + vc);
              const uint16_t cent = __ldg(&tbl->trans[cur_state][ccls]);
              if (pda_can_transition(cent, cur_stack, tbl->ret_state_lut)) {
                v_draft  = vc;
                entry    = cent;
                ok_draft = true;
                break;
              }
            }
          }
        }
      }
      if (!ok_draft) {
        // Fallback to ONE single verified bonus slot inside this SAME M=16 graphed pass!
        if (lane == 0) {
          out_plan->plan_tokens[m]    = -1;
          out_plan->is_forced[m]      = 0u;
          out_plan->row_needs_mask[m] = 1u;
        }
        has_bonus_slot = 1;
        if (have_draft) rej_df2 = 1;
        break;
      }
      if (lane == 0) {
        out_plan->plan_tokens[m]    = v_draft;
        out_plan->is_forced[m]      = 0u;
        out_plan->row_needs_mask[m] = 1u;
        if (m + 1 < kGraphVerifyM) {
          out_verify_toks[m + 1]       = v_draft;
          out_plan->node_tokens[m + 1] = v_draft;
        }
      }
      pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut);
      df_cursor = read_idx + 1;
      ++m;
      ++stoch_cnt;
    }
  }

  if (cur_state == __ldg(&tbl->accept_state) && cur_stack == 0ULL) {
    hit_accept = 1;
  }

  if (lane == 0) {
    out_plan->plan_len            = m;
    out_plan->has_bonus_slot      = has_bonus_slot;
    out_plan->active_slots        = m + has_bonus_slot;
    out_plan->forced_planned      = forced_cnt;
    out_plan->stoch_planned       = stoch_cnt;
    out_plan->df2_rejected        = rej_df2;
    out_plan->dead_at_start       = dead_at_start;
    out_plan->reached_accept_plan = hit_accept;
    out_plan->end_state           = cur_state;
    out_plan->end_stack           = cur_stack;
    out_plan->is_tree_plan        = 0;
    out_plan->tree_nodes          = m + has_bonus_slot;
  }
}

// =============================================================================
// 4b. Kernel 1b: 1-Warp Forced-Prefix / SAM Gate for Conditional DFlash-2 Skip (< 0.5 us!)
// =============================================================================
//
// Skips the entire 5-layer DFlash-2 forward pass (~1.4-1.8 ms!) on:
//   - Strong SAM suffix hits (`*d_sam_bypass != 0`), OR
//   - Rounds where the PDA has >= (m_cap - 1) consecutive forced tokens OR reaches
//     accept/dead purely via forced tokens (0 extra tokens could be drafted; 0.000000 KL!).

__global__ __launch_bounds__(32, 4)
void k_warppda_gate_dflash_cond(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaCursor* __restrict__ d_cursor,
    const WarpPdaRoundCtrl* __restrict__ d_ctrl,
    const int32_t* __restrict__ d_sam_bypass,     // [1] or nullptr (1 iff SAM already populated d_draft_toks)
    int32_t vocab_size,
    int32_t* __restrict__ d_draft_len,            // [1] optional
    int32_t* __restrict__ out_dflash_ran,         // [1] 1 if DFlash-2 runs, 0 if skipped
    WarpPdaCondHandle_t h_dflash) {
  if (blockIdx.x != 0) return;
  const int lane = static_cast<int>(threadIdx.x);

  const bool sam_hit = (d_sam_bypass != nullptr) && (__ldg(d_sam_bypass) != 0);
  const bool df2_on  = (__ldg(&d_ctrl->has_df2_drafts) != 0u) && (__ldg(&d_ctrl->k_df2) > 0);
  int32_t m_cap = __ldg(&d_ctrl->m_cap);
  if (m_cap < 0) m_cap = 0;
  if (m_cap > kGraphVerifyM) m_cap = kGraphVerifyM;

  bool need_df2 = false;
  if (!sam_hit && df2_on && m_cap >= 2) {
    uint8_t  cur_s  = d_cursor->state;
    uint64_t cur_k  = d_cursor->stack;
    int32_t  forced = 0;
    while (forced < m_cap) {
      uint32_t my_w = 0u;
      uint32_t vcnt = 0u;
      int32_t  ftok = -1;
      warp_eval_state_valid_classes(tbl, cur_s, cur_k, lane, my_w, vcnt, ftok);
      if (vcnt == 0u) {
        need_df2 = false;
        break;
      }
      if (vcnt == 1u && ftok >= 0 && ftok < vocab_size) {
        const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, cur_s, ftok);
        if (!pda_apply_transition(entry, cur_s, cur_k, tbl->ret_state_lut)) {
          need_df2 = false;
          break;
        }
        ++forced;
        continue;
      }
      // First stochastic state is at slot `forced`.
      // If `forced >= m_cap - 1`, slot `m_cap - 1` is the final slot in the M=16 verify batch
      // and is solved directly as a 1-token bonus slot (0 tokens could be gained from drafting!).
      need_df2 = (forced < m_cap - 1);
      break;
    }
  }

  if (lane == 0) {
    const uint32_t run = need_df2 ? 1u : 0u;
    if (out_dflash_ran != nullptr) *out_dflash_ran = static_cast<int32_t>(run);
    if (!sam_hit && d_draft_len != nullptr) {
      *d_draft_len = need_df2 ? -1 : 0;
    }
#if GLIMMER_WARPPDA_HAS_COND_GRAPH
    if (h_dflash != 0) cudaGraphSetConditional(h_dflash, run);
#else
    (void)h_dflash;
#endif
  }
}

// =============================================================================
// 4c. Kernel 1c: Unified PDA-Aware Hybrid ForcedSplice + 2D Bilinear Tree-16 Planner (< 15 us!)
// =============================================================================
//
// Runs directly on DFlash-2 backbone outputs (`d_pred_cb`, `d_succ_cb`, `d_sel_hid`,
// `d_top_vals`, `d_top_ids`) — skipping the grammar-blind `k_glimmer_selector_walk_bf16`!
//   - Masks illegal tokens BEFORE softmax and conditions `pred_cb[par_tok]` on the
//     ACTUAL forced/grammar-valid parent token (eliminates rank-1 '\n'/'"' crashes!).
//   - Best-first expansion by cumulative log_p: forced runs (p=1.0, delta log_p=0.0)
//     unroll identically to ForcedSplice; confident tool calls (p1_valid >= 0.85/0.90)
//     stay pure linear chain (`is_tree_plan == 0`); uncertain cold-prose / freeform JSON
//     strings branch wide into a PDA-valid Tree-16 (`is_tree_plan == 1`)!
//   - Never allocates nodes on terminal `accept_state` leaves; 0B PTX spills!

__global__ __launch_bounds__(256, 2)
void k_warppda_bilinear_tree_plan_m16(
    const WarpPdaTable* __restrict__ tbl,
    const uint8_t* __restrict__ token_trans_cls,
    const WarpPdaCursor* __restrict__ d_cursor,
    const WarpPdaRoundCtrl* __restrict__ d_ctrl,
    const int32_t* __restrict__ d_draft_toks,     // [16] SAM drafts when DFlash-2 skipped
    const int32_t* __restrict__ d_draft_len,      // [1]  SAM draft len when DFlash-2 skipped
    const int32_t* __restrict__ d_dflash_ran,     // [1]  1 iff DFlash-2 backbone+topk ran
    const uint16_t* __restrict__ pred_cb,         // [V, 256] BF16 DFlash-2 predecessor codebook
    const uint16_t* __restrict__ succ_cb,         // [V, 256] BF16 DFlash-2 successor codebook
    const float* __restrict__ sel_hid,            // [draft_k, 256] FP32 selector hidden
    const float* __restrict__ top_vals,           // [draft_k, top_stride] FP32
    const int32_t* __restrict__ top_ids,          // [draft_k, top_stride] int32
    int32_t draft_k,                              // 15
    int32_t top_k,                                // 16
    int32_t top_stride,                           // stage2_k (16/32/64)
    int32_t vocab_size,
    int32_t allow_branching,                      // 1 for TP=1 Tree-16, 0 for linear PDA-aware selector
    WarpPdaGraphPlan* __restrict__ out_plan,
    int32_t* __restrict__ out_verify_toks) {
  if (blockIdx.x != 0) return;

  constexpr int32_t kSelRank  = 256;
  constexpr int32_t kMaxCand  = 16;
  constexpr int32_t kMaxFront = 96;

  const int tid  = static_cast<int>(threadIdx.x); // 0..255
  const int wid  = tid >> 5;                      // 0..7
  const int lane = tid & 31;                      // 0..31
  const int d0   = lane << 3;                     // 0, 8, ..., 248

  const int32_t anchor_tok = detail::clamp_tok(__ldg(&d_ctrl->anchor_tok), vocab_size);
  int32_t m_cap = __ldg(&d_ctrl->m_cap);
  if (m_cap < 0) m_cap = 0;
  if (m_cap > kGraphVerifyM) m_cap = kGraphVerifyM;

  const bool use_bilinear =
      (__ldg(&d_ctrl->has_df2_drafts) != 0u) &&
      (d_dflash_ran == nullptr || __ldg(d_dflash_ran) != 0) &&
      (pred_cb != nullptr && succ_cb != nullptr && sel_hid != nullptr &&
       top_vals != nullptr && top_ids != nullptr &&
       draft_k > 0 && top_k > 0 && top_stride > 0);

  // Fast path: DFlash-2 skipped (forced prefix >= m_cap-1, terminal forced, or SAM hit) -> 1-warp linear ForcedSplice!
  if (!use_bilinear) {
    if (wid != 0) return;
    int32_t k_df2 = (__ldg(&d_ctrl->has_df2_drafts) != 0u && d_draft_toks != nullptr)
                        ? __ldg(&d_ctrl->k_df2)
                        : 0;
    if (k_df2 < 0) k_df2 = 0;
    if (k_df2 > kGraphVerifyM) k_df2 = kGraphVerifyM;
    if (d_draft_len != nullptr && k_df2 > 0) {
      const int32_t dl = __ldg(d_draft_len);
      if (dl >= 0 && dl < k_df2) k_df2 = dl;
    }
    const uint8_t draft_mode = __ldg(&d_ctrl->draft_index_mode);

    if (lane < kGraphVerifyM) {
      out_plan->plan_tokens[lane]      = -1;
      out_plan->is_forced[lane]        = 0u;
      out_plan->row_needs_mask[lane]   = 0u;
      out_plan->states[lane]           = kInvalidState;
      out_plan->stacks[lane]           = 0ULL;
      out_plan->valid_tok_counts[lane] = 0u;
      out_plan->tree_parent[lane]      = lane - 1;
      out_plan->tree_depth[lane]       = lane;
      out_plan->tree_mask[lane]        = (1ULL << (lane + 1)) - 1ULL;
      out_plan->node_tokens[lane]      = anchor_tok;
      out_verify_toks[lane]            = anchor_tok;
    }
    __syncwarp();

    uint8_t  cur_state      = d_cursor->state;
    uint64_t cur_stack      = d_cursor->stack;
    int32_t  m              = 0;
    int32_t  df_cursor      = 0;
    int32_t  forced_cnt     = 0;
    int32_t  stoch_cnt      = 0;
    int32_t  rej_df2        = 0;
    int32_t  hit_accept     = 0;
    int32_t  dead_at_start  = 0;
    int32_t  has_bonus_slot = 0;

    while (m < m_cap) {
      uint32_t my_word   = 0u;
      uint32_t valid_cnt = 0u;
      int32_t  forced_v  = -1;
      warp_eval_state_valid_classes(tbl, cur_state, cur_stack, lane, my_word, valid_cnt, forced_v);
      if (valid_cnt == 0u) {
        if (cur_state == __ldg(&tbl->accept_state) && cur_stack == 0ULL) hit_accept = 1;
        if (m == 0) dead_at_start = 1;
        break;
      }
      if (lane == 0) {
        out_plan->states[m]           = cur_state;
        out_plan->stacks[m]           = cur_stack;
        out_plan->valid_tok_counts[m] = valid_cnt;
      }
      if (lane < kClassMaskWords) {
        out_plan->valid_cls_masks[m][lane] = my_word;
      }
      if (valid_cnt == 1u && forced_v >= 0 && forced_v < vocab_size) {
        const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, cur_state, forced_v);
        if (!pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut)) {
          if (m == 0) dead_at_start = 1;
          break;
        }
        if (lane == 0) {
          out_plan->plan_tokens[m]    = forced_v;
          out_plan->is_forced[m]      = 1u;
          out_plan->row_needs_mask[m] = 0u;
          if (m + 1 < kGraphVerifyM) {
            out_verify_toks[m + 1]       = forced_v;
            out_plan->node_tokens[m + 1] = forced_v;
          }
        }
        if (draft_mode == kDraftPositional) {
          df_cursor = m + 1;
        } else if (draft_mode == kDraftAutoAlign) {
          if (d_draft_toks != nullptr && df_cursor < k_df2) {
            const int32_t d0v = __ldg(d_draft_toks + df_cursor);
            if (d0v == forced_v) df_cursor += 1;
            else if (df_cursor + 1 < k_df2 && __ldg(d_draft_toks + df_cursor + 1) == forced_v) df_cursor += 2;
            else if (df_cursor == m) df_cursor += 1;
          }
        }
        ++m;
        ++forced_cnt;
      } else {
        const int32_t read_idx = (draft_mode == kDraftPositional) ? m : df_cursor;
        const bool have_draft  = (d_draft_toks != nullptr && read_idx < k_df2);
        bool ok_draft          = false;
        int32_t v_draft        = -1;
        uint16_t entry         = pda_invalid_entry();
        if (have_draft) {
          v_draft = __ldg(d_draft_toks + read_idx);
          if (v_draft >= 0 && v_draft < vocab_size) {
            const uint8_t cls = __ldg(token_trans_cls + v_draft);
            entry = __ldg(&tbl->trans[cur_state][cls]);
            ok_draft = pda_can_transition(entry, cur_stack, tbl->ret_state_lut);
          }
        }
        if (!ok_draft) {
          if (lane == 0) {
            out_plan->plan_tokens[m]    = -1;
            out_plan->is_forced[m]      = 0u;
            out_plan->row_needs_mask[m] = 1u;
          }
          has_bonus_slot = 1;
          if (have_draft) rej_df2 = 1;
          break;
        }
        if (lane == 0) {
          out_plan->plan_tokens[m]    = v_draft;
          out_plan->is_forced[m]      = 0u;
          out_plan->row_needs_mask[m] = 1u;
          if (m + 1 < kGraphVerifyM) {
            out_verify_toks[m + 1]       = v_draft;
            out_plan->node_tokens[m + 1] = v_draft;
          }
        }
        pda_apply_transition(entry, cur_state, cur_stack, tbl->ret_state_lut);
        df_cursor = read_idx + 1;
        ++m;
        ++stoch_cnt;
      }
    }
    if (cur_state == __ldg(&tbl->accept_state) && cur_stack == 0ULL) hit_accept = 1;
    if (lane == 0) {
      out_plan->plan_len            = m;
      out_plan->has_bonus_slot      = has_bonus_slot;
      out_plan->active_slots        = m + has_bonus_slot;
      out_plan->forced_planned      = forced_cnt;
      out_plan->stoch_planned       = stoch_cnt;
      out_plan->df2_rejected        = rej_df2;
      out_plan->dead_at_start       = dead_at_start;
      out_plan->reached_accept_plan = hit_accept;
      out_plan->end_state           = cur_state;
      out_plan->end_stack           = cur_stack;
      out_plan->is_tree_plan        = 0;
      out_plan->tree_nodes          = m + has_bonus_slot;
    }
    return;
  }

  // Full 8-warp PDA-Aware Hybrid ForcedSplice + 2D Bilinear Tree-16 Planner!
  __shared__ int32_t  s_top_ids[15][kMaxCand];
  __shared__ float    s_top_vals[15][kMaxCand];
  __shared__ uint8_t  s_top_cls[15][kMaxCand];
  __shared__ float    s_cond[kSelRank];
  __shared__ float    s_scores[kMaxCand];
  __shared__ uint8_t  s_cand_ok[kMaxCand];
  __shared__ uint8_t  s_cand_ns[kMaxCand];
  __shared__ uint64_t s_cand_nstk[kMaxCand];

  __shared__ int32_t  s_n_tok[kGraphVerifyM];
  __shared__ int32_t  s_n_par[kGraphVerifyM];
  __shared__ int32_t  s_n_dep[kGraphVerifyM];
  __shared__ uint64_t s_n_mask[kGraphVerifyM];
  __shared__ uint8_t  s_n_state[kGraphVerifyM];
  __shared__ uint64_t s_n_stack[kGraphVerifyM];
  __shared__ uint32_t s_n_vcnt[kGraphVerifyM];
  __shared__ int32_t  s_n_ftok[kGraphVerifyM];
  __shared__ uint32_t s_n_clsmask[kGraphVerifyM][kClassMaskWords];
  __shared__ float    s_n_lp[kGraphVerifyM];
  __shared__ int32_t  s_n_dfpos[kGraphVerifyM];

  __shared__ float    s_f_lp[kMaxFront];
  __shared__ int32_t  s_f_tok[kMaxFront];
  __shared__ int8_t   s_f_par[kMaxFront];
  __shared__ int8_t   s_f_dep[kMaxFront];
  __shared__ int8_t   s_f_dfpos[kMaxFront];
  __shared__ uint8_t  s_f_state[kMaxFront];
  __shared__ uint64_t s_f_stack[kMaxFront];

  __shared__ int32_t  s_n_nodes;
  __shared__ int32_t  s_f_cnt;
  __shared__ int32_t  s_cur_nid;
  __shared__ int32_t  s_stop_loop;
  __shared__ int32_t  s_dead_at_start;
  __shared__ int32_t  s_hit_accept;
  __shared__ int32_t  s_rej_df2;
  __shared__ int32_t  s_pushed_toks[6];

  const int32_t S = (draft_k < 15) ? draft_k : 15;
  const int32_t C = (top_k < kMaxCand) ? top_k : kMaxCand;
  const bool    is_sampled = (__ldg(&d_ctrl->is_sampled) != 0u);
  const float   eff_temp   = is_sampled ? (fmaxf(__ldg(&d_ctrl->temperature), 0.50f) * 1.50f) : 1.80f;
  const float   inv_cal    = 1.0f / eff_temp;
  const float   p1_lin_thr = is_sampled ? 0.90f : 0.85f;
  const float   log_dec    = -0.040822f; // logf(0.96f)
  const uint8_t accept_st  = __ldg(&tbl->accept_state);

  // 1. Coalesced preload of top-16 candidates & L2-pinned token_trans_cls
  const int32_t n_pre = S * C;
  if (tid < n_pre) {
    const int32_t di = tid / C;
    const int32_t ci = tid - di * C;
    const size_t  off = static_cast<size_t>(di) * static_cast<size_t>(top_stride) + ci;
    int32_t cid = __ldg(top_ids + off);
    const bool valid_id = (cid >= 0 && cid < vocab_size);
    if (!valid_id) cid = 0;
    s_top_ids[di][ci]  = valid_id ? cid : -1;
    s_top_vals[di][ci] = valid_id ? __ldg(top_vals + off) : -1.0e30f;
    s_top_cls[di][ci]  = valid_id ? __ldg(token_trans_cls + cid) : kClsInvalid;
  }
  if (tid < kMaxFront) {
    s_f_lp[tid] = -1.0e30f;
  }

  // 2. Initialize root node 0 in Warp 0
  if (wid == 0) {
    const uint8_t  r_st  = d_cursor->state;
    const uint64_t r_stk = d_cursor->stack;
    uint32_t my_w = 0u, vcnt = 0u;
    int32_t  ftok = -1;
    warp_eval_state_valid_classes(tbl, r_st, r_stk, lane, my_w, vcnt, ftok);
    if (lane < kClassMaskWords) {
      s_n_clsmask[0][lane] = my_w;
    }
    if (lane == 0) {
      s_f_cnt         = 0;
      s_rej_df2       = 0;
      s_hit_accept    = (r_st == accept_st && r_stk == 0ULL) ? 1 : 0;
      s_dead_at_start = (m_cap > 0 && vcnt == 0u) ? 1 : 0;
      if (m_cap <= 0 || vcnt == 0u) {
        s_n_nodes   = 0;
        s_cur_nid   = 0;
        s_stop_loop = 1;
      } else {
        s_n_tok[0]   = anchor_tok;
        s_n_par[0]   = -1;
        s_n_dep[0]   = 0;
        s_n_mask[0]  = 1ULL;
        s_n_state[0] = r_st;
        s_n_stack[0] = r_stk;
        s_n_vcnt[0]  = vcnt;
        s_n_ftok[0]  = ftok;
        s_n_lp[0]    = 0.0f;
        s_n_dfpos[0] = 0;
        s_n_nodes    = 1;
        s_cur_nid    = 0;
        s_stop_loop  = 0;
      }
    }
  }
  __syncthreads();

  // 3. Best-First Hybrid ForcedSplice + 2D Bilinear Tree-16 Expansion (up to 15 new nodes)
  for (int32_t iter = 0; iter < kGraphVerifyM - 1; ++iter) {
    if (s_stop_loop != 0 || s_n_nodes >= m_cap) break;

    const int32_t  cur       = s_cur_nid;
    const int32_t  cur_dep   = s_n_dep[cur];
    const int32_t  cur_dfpos = s_n_dfpos[cur];
    const uint32_t cur_vcnt  = s_n_vcnt[cur];
    const int32_t  cur_ftok  = s_n_ftok[cur];
    const uint8_t  cur_st    = s_n_state[cur];
    const uint64_t cur_stk   = s_n_stack[cur];
    const float    cur_lp    = s_n_lp[cur];

    const bool do_forced = (cur_vcnt == 1u && cur_ftok >= 0 && cur_ftok < vocab_size);
    const bool do_stoch  = (!do_forced && cur_vcnt > 1u && cur_dfpos < S && (cur_dep + 1) < m_cap);

    if (do_forced) {
      if (tid == 0 && (cur_dep + 1) < m_cap) {
        uint8_t  ns   = cur_st;
        uint64_t nstk = cur_stk;
        const uint16_t entry = detail::pda_lookup_entry_dev(tbl, token_trans_cls, ns, cur_ftok);
        if (pda_apply_transition(entry, ns, nstk, tbl->ret_state_lut)) {
          int32_t next_df = cur_dfpos + 1;
          if (cur_dfpos < S) {
            if (s_top_ids[cur_dfpos][0] == cur_ftok) {
              next_df = cur_dfpos + 1;
            } else if (cur_dfpos + 1 < S && s_top_ids[cur_dfpos + 1][0] == cur_ftok) {
              next_df = cur_dfpos + 2;
            }
          }
          if (next_df > S) next_df = S;
          const int32_t fc = s_f_cnt;
          if (fc < kMaxFront) {
            s_f_lp[fc]    = cur_lp; // P == 1.0 -> delta log_p == 0.0 (unrolls forced chains first!)
            s_f_tok[fc]   = cur_ftok;
            s_f_par[fc]   = static_cast<int8_t>(cur);
            s_f_dep[fc]   = static_cast<int8_t>(cur_dep + 1);
            s_f_dfpos[fc] = static_cast<int8_t>(next_df);
            s_f_state[fc] = ns;
            s_f_stack[fc] = nstk;
            s_f_cnt       = fc + 1;
          }
        }
      }
    } else if (do_stoch) {
      // ALL 256 threads cooperate: condition pred_cb on ACTUAL parent token `s_n_tok[cur]`!
      const int32_t par_tok = detail::clamp_tok(s_n_tok[cur], vocab_size);
      const float pv = detail::bf16_u16_to_f32(
          __ldg(pred_cb + static_cast<size_t>(par_tok) * kSelRank + tid));
      s_cond[tid] = pv * __ldg(sel_hid + static_cast<size_t>(cur_dfpos) * kSelRank + tid);
      __syncthreads();

      const float4 c0 = *reinterpret_cast<const float4*>(s_cond + d0);
      const float4 c1 = *reinterpret_cast<const float4*>(s_cond + d0 + 4);

      for (int c = wid; c < C; c += 8) {
        const int32_t cid = s_top_ids[cur_dfpos][c];
        const uint8_t cls = s_top_cls[cur_dfpos][c];
        bool ok_c = false;
        if (cid >= 0 && cid < vocab_size && cls != kClsInvalid) {
          ok_c = (((s_n_clsmask[cur][cls >> 5] >> (cls & 31u)) & 1u) != 0u);
        }
        if (!ok_c) {
          if (lane == 0) {
            s_cand_ok[c] = 0u;
            s_scores[c]  = -1.0e30f;
            if (c == 0) s_rej_df2 = 1;
          }
          continue;
        }
        const uint4 pack = __ldg(reinterpret_cast<const uint4*>(
            succ_cb + static_cast<size_t>(cid) * kSelRank) + lane);
        float acc = c0.x * detail::bf16_u16_to_f32(pack.x & 0xFFFFu);
        acc = fmaf(c0.y, detail::bf16_u16_to_f32(pack.x >> 16),     acc);
        acc = fmaf(c0.z, detail::bf16_u16_to_f32(pack.y & 0xFFFFu), acc);
        acc = fmaf(c0.w, detail::bf16_u16_to_f32(pack.y >> 16),     acc);
        acc = fmaf(c1.x, detail::bf16_u16_to_f32(pack.z & 0xFFFFu), acc);
        acc = fmaf(c1.y, detail::bf16_u16_to_f32(pack.z >> 16),     acc);
        acc = fmaf(c1.z, detail::bf16_u16_to_f32(pack.w & 0xFFFFu), acc);
        acc = fmaf(c1.w, detail::bf16_u16_to_f32(pack.w >> 16),     acc);
        const float dot = detail::warp_sum_f32(acc);
        if (lane == 0) {
          uint8_t  ns   = cur_st;
          uint64_t nstk = cur_stk;
          const uint16_t entry = __ldg(&tbl->trans[cur_st][cls]);
          if (pda_apply_transition(entry, ns, nstk, tbl->ret_state_lut)) {
            s_cand_ok[c]   = 1u;
            s_cand_ns[c]   = ns;
            s_cand_nstk[c] = nstk;
            s_scores[c]    = dot + s_top_vals[cur_dfpos][c];
          } else {
            s_cand_ok[c] = 0u;
            s_scores[c]  = -1.0e30f;
            if (c == 0) s_rej_df2 = 1;
          }
        }
      }
      __syncthreads();

      // Thread 0 computes PDA-masked calibrated softmax & pushes top adaptive-fanout children
      if (tid == 0) {
        float max_s = -1.0e30f;
        int32_t n_ok = 0;
        for (int c = 0; c < C; ++c) {
          if (s_cand_ok[c] != 0u) {
            ++n_ok;
            if (s_scores[c] > max_s) max_s = s_scores[c];
          }
        }
        if (n_ok > 0) {
          float sum_e = 0.0f;
          for (int c = 0; c < C; ++c) {
            if (s_cand_ok[c] != 0u) {
              sum_e += __expf((s_scores[c] - max_s) * inv_cal);
            }
          }
          const float inv_z    = (sum_e > 1.0e-30f) ? (1.0f / sum_e) : 1.0f;
          const float log_z    = __logf(fmaxf(sum_e, 1.0e-30f));
          const float p1_valid = inv_z; // exp((max_s - max_s) * inv_cal) / sum_e

          int32_t max_fanout = 1;
          if (allow_branching != 0 && p1_valid < p1_lin_thr) {
            if (cur_dep == 0)      max_fanout = 6;
            else if (cur_dep == 1) max_fanout = 4;
            else if (cur_dep == 2) max_fanout = 3;
            else                   max_fanout = 2;
          }
          if (max_fanout > n_ok) max_fanout = n_ok;

          uint32_t used_mask = 0u;
          int32_t n_pushed = 0;
          const int32_t next_df = (cur_dfpos + 1 <= S) ? (cur_dfpos + 1) : S;

          for (int k = 0; k < max_fanout; ++k) {
            int   best_c = -1;
            float best_v = -1.0e30f;
            for (int c = 0; c < C; ++c) {
              if (s_cand_ok[c] != 0u && ((used_mask >> c) & 1u) == 0u) {
                if (best_c < 0 || s_scores[c] > best_v) {
                  best_v = s_scores[c];
                  best_c = c;
                }
              }
            }
            if (best_c < 0) break;
            used_mask |= (1u << best_c);
            const float lp_c = (best_v - max_s) * inv_cal - log_z;
            const float p_c  = __expf(fmaxf(lp_c, -30.0f));
            if (k > 0 && p_c < 0.03f) break;

            const int32_t cid = s_top_ids[cur_dfpos][best_c];
            bool dup = false;
            for (int j = 0; j < n_pushed; ++j) {
              if (s_pushed_toks[j] == cid) { dup = true; break; }
            }
            if (dup) continue;
            if (n_pushed < 6) s_pushed_toks[n_pushed++] = cid;

            const int32_t fc = s_f_cnt;
            if (fc < kMaxFront) {
              s_f_lp[fc]    = cur_lp + lp_c + log_dec;
              s_f_tok[fc]   = cid;
              s_f_par[fc]   = static_cast<int8_t>(cur);
              s_f_dep[fc]   = static_cast<int8_t>(cur_dep + 1);
              s_f_dfpos[fc] = static_cast<int8_t>(next_df);
              s_f_state[fc] = s_cand_ns[best_c];
              s_f_stack[fc] = s_cand_nstk[best_c];
              s_f_cnt       = fc + 1;
            }
          }
        }
      }
    }
    __syncthreads();

    // 4. Warp 0 pops highest-log_p non-terminal entry from frontier & allocates next node!
    if (wid == 0) {
      bool allocated = false;
      const int32_t fc = s_f_cnt;
      while (!allocated) {
        float   bp = -1.0e30f;
        int32_t bi = -1;
        for (int32_t i = lane; i < fc; i += 32) {
          const float v = s_f_lp[i];
          if (v > bp || (v == bp && bi >= 0 && i < bi)) {
            bp = v;
            bi = i;
          }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
          const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
          if (ov > bp || (ov == bp && oi >= 0 && (bi < 0 || oi < bi))) {
            bp = ov;
            bi = oi;
          }
        }
        if (bi < 0 || bp <= -1.0e20f) {
          if (lane == 0) s_stop_loop = 1;
          break;
        }
        if (lane == 0) s_f_lp[bi] = -1.0e30f;
        __syncwarp();
        const uint8_t  cst  = s_f_state[bi];
        const uint64_t cstk = s_f_stack[bi];
        uint32_t my_w = 0u, vcnt = 0u;
        int32_t  ftok = -1;
        warp_eval_state_valid_classes(tbl, cst, cstk, lane, my_w, vcnt, ftok);
        if (vcnt == 0u) {
          // Terminal accept/dead child: parent already predicts this token -> never waste a tree slot!
          if (lane == 0 && cst == accept_st && cstk == 0ULL) {
            s_hit_accept = 1;
          }
          continue;
        }
        const int32_t nid = s_n_nodes;
        if (lane < kClassMaskWords) {
          s_n_clsmask[nid][lane] = my_w;
        }
        if (lane == 0) {
          const int32_t par = static_cast<int32_t>(s_f_par[bi]);
          s_n_tok[nid]   = s_f_tok[bi];
          s_n_par[nid]   = par;
          s_n_dep[nid]   = static_cast<int32_t>(s_f_dep[bi]);
          s_n_mask[nid]  = s_n_mask[par] | (1ULL << nid);
          s_n_state[nid] = cst;
          s_n_stack[nid] = cstk;
          s_n_vcnt[nid]  = vcnt;
          s_n_ftok[nid]  = ftok;
          s_n_lp[nid]    = bp;
          s_n_dfpos[nid] = static_cast<int32_t>(s_f_dfpos[bi]);
          s_n_nodes      = nid + 1;
          s_cur_nid      = nid;
        }
        allocated = true;
      }
    }
    __syncthreads();
  }

  // 5. Emit final WarpPdaGraphPlan & d_verify_toks in Warp 0
  if (wid != 0) return;

  const int32_t n_nodes = s_n_nodes;
  int32_t is_tree = 0;
  for (int32_t n = 1; n < n_nodes; ++n) {
    if (s_n_par[n] != n - 1) {
      is_tree = 1;
      break;
    }
  }

  if (lane < kGraphVerifyM) {
    const int32_t n = lane;
    if (n < n_nodes) {
      const uint32_t vcnt = s_n_vcnt[n];
      const int32_t  ftok = s_n_ftok[n];
      const bool     is_f = (vcnt == 1u && ftok >= 0 && ftok < vocab_size);
      out_verify_toks[n]           = s_n_tok[n];
      out_plan->node_tokens[n]     = s_n_tok[n];
      out_plan->tree_parent[n]     = s_n_par[n];
      out_plan->tree_depth[n]      = s_n_dep[n];
      out_plan->tree_mask[n]       = s_n_mask[n];
      out_plan->states[n]          = s_n_state[n];
      out_plan->stacks[n]          = s_n_stack[n];
      out_plan->valid_tok_counts[n]= vcnt;
      #pragma unroll
      for (int cw = 0; cw < kClassMaskWords; ++cw) {
        out_plan->valid_cls_masks[n][cw] = s_n_clsmask[n][cw];
      }
      if (is_f) {
        out_plan->is_forced[n]      = 1u;
        out_plan->row_needs_mask[n] = 0u;
        out_plan->plan_tokens[n]    = ftok;
      } else {
        out_plan->is_forced[n]      = 0u;
        out_plan->row_needs_mask[n] = 1u;
        out_plan->plan_tokens[n]    = (is_tree == 0 && (n + 1) < n_nodes) ? s_n_tok[n + 1] : -1;
      }
    } else {
      out_verify_toks[n]           = anchor_tok;
      out_plan->node_tokens[n]     = anchor_tok;
      out_plan->tree_parent[n]     = (is_tree == 0) ? (n - 1) : -2;
      out_plan->tree_depth[n]      = (is_tree == 0) ? n : 0;
      out_plan->tree_mask[n]       = (is_tree == 0) ? ((1ULL << (n + 1)) - 1ULL) : ((1ULL << n) | 1ULL);
      out_plan->plan_tokens[n]     = -1;
      out_plan->is_forced[n]       = 0u;
      out_plan->row_needs_mask[n]  = 0u;
      out_plan->states[n]          = kInvalidState;
      out_plan->stacks[n]          = 0ULL;
      out_plan->valid_tok_counts[n]= 0u;
      #pragma unroll
      for (int cw = 0; cw < kClassMaskWords; ++cw) {
        out_plan->valid_cls_masks[n][cw] = 0u;
      }
    }
  }
  __syncwarp();

  if (lane == 0) {
    int32_t forced_cnt = 0;
    int32_t stoch_cnt  = 0;
    for (int32_t n = 0; n < n_nodes; ++n) {
      if (out_plan->is_forced[n] != 0u) ++forced_cnt;
      else ++stoch_cnt;
    }
    if (s_dead_at_start != 0 || n_nodes <= 0) {
      out_plan->plan_len            = 0;
      out_plan->has_bonus_slot      = 0;
      out_plan->active_slots        = 0;
      out_plan->forced_planned      = 0;
      out_plan->stoch_planned       = 0;
      out_plan->df2_rejected        = s_rej_df2;
      out_plan->dead_at_start       = s_dead_at_start;
      out_plan->reached_accept_plan = s_hit_accept;
      out_plan->end_state           = d_cursor->state;
      out_plan->end_stack           = d_cursor->stack;
      out_plan->is_tree_plan        = 0;
      out_plan->tree_nodes          = 0;
    } else if (is_tree == 0) {
      const bool last_is_forced = (out_plan->is_forced[n_nodes - 1] != 0u);
      const int32_t has_bonus   = last_is_forced ? 0 : 1;
      out_plan->plan_len            = n_nodes - has_bonus;
      out_plan->has_bonus_slot      = has_bonus;
      out_plan->active_slots        = n_nodes;
      out_plan->forced_planned      = forced_cnt;
      out_plan->stoch_planned       = (stoch_cnt > has_bonus) ? (stoch_cnt - has_bonus) : 0;
      out_plan->df2_rejected        = s_rej_df2;
      out_plan->dead_at_start       = 0;
      out_plan->reached_accept_plan = s_hit_accept;
      out_plan->end_state           = s_n_state[n_nodes - 1];
      out_plan->end_stack           = s_n_stack[n_nodes - 1];
      out_plan->is_tree_plan        = 0;
      out_plan->tree_nodes          = n_nodes;
    } else {
      out_plan->plan_len            = n_nodes;
      out_plan->has_bonus_slot      = 0;
      out_plan->active_slots        = n_nodes;
      out_plan->forced_planned      = forced_cnt;
      out_plan->stoch_planned       = stoch_cnt;
      out_plan->df2_rejected        = s_rej_df2;
      out_plan->dead_at_start       = 0;
      out_plan->reached_accept_plan = s_hit_accept;
      out_plan->end_state           = s_n_state[n_nodes - 1];
      out_plan->end_stack           = s_n_stack[n_nodes - 1];
      out_plan->is_tree_plan        = 1;
      out_plan->tree_nodes          = n_nodes;
    }
  }
}

// =============================================================================
// 5. Kernel 2a: Fused 1-Pass Greedy Masked Verify (`dim3(16, 16), 256`, 0B Spill!)
// =============================================================================
//
// - Forced rows and inactive/padded rows exit on instruction 3 (`~10 ns`, 0 DRAM!).
// - Active stochastic rows evaluate WarpPDA 256-bit class masks in registers via
//   `eval_4cls_bits_warp` on L2-pinned `token_trans_cls[202048]`, SKIPPING `float4`
//   logit loads whenever all 4 tokens are invalid (5x-20x speedup on enums/bools/ints!).
// - Strictly bit-exact tie-breaking vs `k_warppda_prune_dense_202k_dev + mask + argmax`!

__global__ __launch_bounds__(256, 2)
void k_warppda_masked_argmax_m16_part(
    const WarpPdaGraphPlan* __restrict__ plan,
    const uint8_t* __restrict__ token_trans_cls,   // [V] L2-pinned (16B aligned)
    const float* __restrict__ logits,              // [16, V] FP32 target verify logits
    int32_t vocab_size,
    WarpPdaGreedyPartial* __restrict__ out_partials) { // [16, kVerifyCtasPerRow]
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= kGraphVerifyM || __ldg(&plan->row_needs_mask[m]) == 0u) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  const uint32_t my_cls_word =
      (lane < kClassMaskWords) ? __ldg(&plan->valid_cls_masks[m][lane]) : 0u;

  const float*    row_logits = logits + static_cast<size_t>(m) * static_cast<size_t>(vocab_size);
  const float4*   logits4    = reinterpret_cast<const float4*>(row_logits);
  const uint32_t* cls4       = reinterpret_cast<const uint32_t*>(token_trans_cls);

  const int32_t n_v4       = vocab_size >> 2;
  const int32_t n_v4_round = (n_v4 + 31) & ~31;
  const int32_t stride     = static_cast<int32_t>(gridDim.x * blockDim.x);

  uint32_t has_v  = 0u;
  float    best_v = -INFINITY;
  int32_t  best_i = -1;

  for (int32_t v4 = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
       v4 < n_v4_round; v4 += stride) {
    const bool in_bounds    = (v4 < n_v4);
    const uint32_t packed4  = in_bounds ? __ldg(cls4 + v4) : 0u;
    // Unconditional warp-convergent shuffle (ALL 32 lanes participate!)
    const uint32_t raw_bits = eval_4cls_bits_warp(packed4, my_cls_word);
    const uint32_t valid4   = in_bounds ? raw_bits : 0u;

    if (valid4 != 0u) {
      const float4 lg = __ldg(logits4 + v4);
      const int32_t base = v4 << 2;
      if (valid4 & 1u) {
        const float x = detail::sanitize_logit(lg.x);
        if (detail::greedy_better(1u, x, base + 0, has_v, best_v, best_i)) {
          has_v = 1u; best_v = x; best_i = base + 0;
        }
      }
      if (valid4 & 2u) {
        const float x = detail::sanitize_logit(lg.y);
        if (detail::greedy_better(1u, x, base + 1, has_v, best_v, best_i)) {
          has_v = 1u; best_v = x; best_i = base + 1;
        }
      }
      if (valid4 & 4u) {
        const float x = detail::sanitize_logit(lg.z);
        if (detail::greedy_better(1u, x, base + 2, has_v, best_v, best_i)) {
          has_v = 1u; best_v = x; best_i = base + 2;
        }
      }
      if (valid4 & 8u) {
        const float x = detail::sanitize_logit(lg.w);
        if (detail::greedy_better(1u, x, base + 3, has_v, best_v, best_i)) {
          has_v = 1u; best_v = x; best_i = base + 3;
        }
      }
    }
  }

  // Safe tail when vocab_size % 4 != 0 (no-op for V = 202,048!)
  const int32_t tail_base = n_v4 << 2;
  if (tail_base < vocab_size && blockIdx.x == 0 && warp == 0) {
    const int32_t v   = tail_base + lane;
    const bool in_b   = (v < vocab_size);
    const uint32_t c  = in_b ? static_cast<uint32_t>(__ldg(token_trans_cls + v)) : 0u;
    const uint32_t w  = __shfl_sync(0xFFFFFFFFu, my_cls_word, static_cast<int>(c >> 5));
    const bool ok     = in_b && (((w >> (c & 31u)) & 1u) != 0u);
    if (ok) {
      const float x = detail::sanitize_logit(__ldg(row_logits + v));
      if (detail::greedy_better(1u, x, v, has_v, best_v, best_i)) {
        has_v = 1u; best_v = x; best_i = v;
      }
    }
  }

  // Warp reduction
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t oh = __shfl_down_sync(0xFFFFFFFFu, has_v,  off);
    const float    ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
    const int32_t  oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
    if (detail::greedy_better(oh, ov, oi, has_v, best_v, best_i)) {
      has_v = oh; best_v = ov; best_i = oi;
    }
  }

  __shared__ uint32_t s_has[8];
  __shared__ float    s_val[8];
  __shared__ int32_t  s_idx[8];
  if (lane == 0) {
    s_has[warp] = has_v;
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    uint32_t rh = (lane < 8) ? s_has[lane] : 0u;
    float    rv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t  ri = (lane < 8) ? s_idx[lane] : -1;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const uint32_t oh = __shfl_down_sync(0xFFFFFFFFu, rh, off);
      const float    ov = __shfl_down_sync(0xFFFFFFFFu, rv, off);
      const int32_t  oi = __shfl_down_sync(0xFFFFFFFFu, ri, off);
      if (detail::greedy_better(oh, ov, oi, rh, rv, ri)) {
        rh = oh; rv = ov; ri = oi;
      }
    }
    if (lane == 0) {
      WarpPdaGreedyPartial& dst = out_partials[m * static_cast<int32_t>(gridDim.x) + static_cast<int32_t>(blockIdx.x)];
      dst.best_val  = rv;
      dst.best_idx  = ri;
      dst.has_valid = rh;
      dst.pad       = 0u;
    }
  }
}

