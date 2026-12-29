// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_wave8_rt.cuh — Wave 3 TMA Pre-Warmer, Wave 8 Runtime & Host Sampler
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

namespace glimmer_engine {

// =============================================================================
// Wave 3 TMA Opt-In SMEM Pre-Warmer (MUST run once before any CUDA Graph capture!)
// Ensures zero cudaFuncSetAttribute() calls ever happen inside WHILE+IF capture.
// =============================================================================

static inline void prewarm_tma_optin_smem() {
  if (!glimmer_hw::glimmer_device_profile().has_pdl_tma) {
    // Pre-allocate peak sm_8x workspace before any CUDA Graph capture (zero cudaMalloc inside graph!).
    const int64_t sm8x_pf_cap = static_cast<int64_t>(
        glimmer_engine::resolve_prefill_chunk_cap(glimmer_hw::glimmer_device_profile(), false));
    (void)glimmer_sm8x::device_ws().ensure(sm8x_pf_cap * 20480ll, 4ll * 32ll * 20000ll);
    return;
  }
  auto warm_w4a16_cfg = [&](auto nt_tag, auto stg_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr size_t smem_b = glimmer_tma::detail::varB_tma_w4a16_smem_bytes<NT, STAGES, P6>();
    glimmer_tma::ensure_optin_smem(
        glimmer_tma::detail::k_varB_tma_w4a16_mb<NT, P6, true, false, true, STAGES>,
        static_cast<int>(smem_b));
    glimmer_tma::ensure_optin_smem(
        glimmer_tma::detail::k_varB_tma_w4a16_mb<NT, P6, false, true, true, STAGES>,
        static_cast<int>(smem_b));
  };
  for (int p = 0; p < 2; ++p) {
    if (p == 0) {
      warm_w4a16_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
      warm_w4a16_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
      warm_w4a16_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
    } else {
      warm_w4a16_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
      warm_w4a16_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
      warm_w4a16_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{});
    }
  }

  auto warm_w4a4_cfg = [&](auto nt_tag, auto stg_tag, auto k128_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr int  K128   = decltype(k128_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr int  C_WARPS = 4;
    constexpr size_t smem_b =
        glimmer_tma::detail::varB_tma2d_w4a4_smem_bytes<C_WARPS, NT, STAGES, K128, P6>();
    glimmer_tma::ensure_optin_smem(
        glimmer_tma::detail::k_varB_tma2d_w4a4_mb<C_WARPS, NT, P6, true, true, STAGES, K128>,
        static_cast<int>(smem_b));
  };
  auto warm_varc_cfg = [&](auto nt_tag, auto stg_tag, auto p6_tag) {
    constexpr int  NT     = decltype(nt_tag)::value;
    constexpr int  STAGES = decltype(stg_tag)::value;
    constexpr bool P6     = decltype(p6_tag)::value;
    constexpr size_t smem_b = glimmer_tma::detail::varC_tma_gate_up_smem_bytes<NT, STAGES, P6>();
    glimmer_tma::ensure_optin_smem(
        glimmer_tma::detail::k_varC_tma_gate_up_swiglu_mb<NT, P6, true, STAGES>,
        static_cast<int>(smem_b));
  };
  for (int p = 0; p < 2; ++p) {
    if (p == 0) {
      warm_w4a4_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::true_type{});
      warm_w4a4_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, std::true_type{});
      warm_w4a4_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::true_type{});
      warm_varc_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::true_type{});
      warm_varc_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::true_type{});
      warm_varc_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::true_type{});
    } else {
      warm_w4a4_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{}, std::false_type{});
      warm_w4a4_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{}, std::false_type{});
      warm_w4a4_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{}, std::false_type{});
      warm_varc_cfg(std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, std::false_type{});
      warm_varc_cfg(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, std::false_type{});
      warm_varc_cfg(std::integral_constant<int, 8>{}, std::integral_constant<int, 2>{}, std::false_type{});
    }
  }
}


// =============================================================================
// Wave 8 Core Helpers, Zero-Spill Kernels, Lazy Workspaces & Opt-In Prewarm
// =============================================================================

static inline int32_t glimmer_device_sm_count() noexcept {
  return glimmer_hw::glimmer_device_profile().effective_sms();
}

static inline uint64_t resolve_default_wave8_flags() noexcept {
  if (const char* ev_no = std::getenv("STRATA_GLIMMER_NO_WAVE8")) {
    if (std::strcmp(ev_no, "1") == 0 || std::strcmp(ev_no, "true") == 0 ||
        std::strcmp(ev_no, "on") == 0 || std::strcmp(ev_no, "yes") == 0) {
      return 0ULL;
    }
  }
  if (const char* ev_f = std::getenv("STRATA_GLIMMER_WAVE8_FLAGS")) {
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(ev_f, &endp, 0);
    if (endp != ev_f) {
      // Strictly mask to LOSSLESS bits on engine creation (Superluminal requires hyperdrive_mode >= 2!)
      return static_cast<uint64_t>(v) & GLIMMER_W8_LOSSLESS_MASK;
    }
  }
  return kWave9DefaultLosslessFlags;
}

// Guard-aware dense 202K WarpPDA logit mask kernel (0B spills; strictly fail-closed: dead states mask ALL logits to -INFINITY!)
__global__ __launch_bounds__(256)
void k_wave8_apply_pda_mask_f32(
    float* __restrict__ logits,
    const uint32_t* __restrict__ dense_mask,
    const glimmer_warp_pda::WarpPdaPruneOut* __restrict__ /*prune_out*/,
    int32_t V) {
  const int32_t v = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (v >= V) return;
  const uint32_t w = __ldg(dense_mask + (v >> 5));
  if (((w >> (v & 31)) & 1u) == 0u) {
    logits[v] = -INFINITY;
  }
}

// Tiny BF16 -> FP32 head converter for :8086 TurboQuant Cauchy-Schwarz certification (0B spills!)
__global__ __launch_bounds__(128)
void k_wave8_bf16_to_f32_head(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    int32_t n_elems) {
  const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n_elems) {
    dst[i] = __bfloat162float(__ldg(src + i));
  }
}

// Extract dequantized FP32 keys from NVFP4Block16KV for :8086 TurboQuant certification (0B spills!)
__global__ __launch_bounds__(128)
void k_wave8_extract_global_nvfp4_keys_f32(
    const glimmer_attn::NVFP4Block16KV* __restrict__ g_layer_kv,
    float* __restrict__ out_keys_f32,  // [n_toks, 128]
    int32_t n_toks,
    int32_t kv_head) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (t >= n_toks || d >= 128) return;
  const int32_t blk = t >> 4;
  const int32_t off = t & 15;
  const glimmer_attn::NVFP4Block16KV& b = g_layer_kv[blk];
  const uint8_t packed = b.head[kv_head].k_q[off][d >> 1];
  const uint8_t nib = ((d & 1) == 0) ? (packed & 0x0Fu) : (packed >> 4);
  const float sign = (nib & 8u) ? -1.0f : 1.0f;
  const uint32_t mag_code = nib & 7u;
  float mag = 0.0f;
  switch (mag_code) {
    case 0u: mag = 0.0f; break;
    case 1u: mag = 0.5f; break;
    case 2u: mag = 1.0f; break;
    case 3u: mag = 1.5f; break;
    case 4u: mag = 2.0f; break;
    case 5u: mag = 3.0f; break;
    case 6u: mag = 4.0f; break;
    default: mag = 6.0f; break;
  }
  const __nv_fp8_e4m3 sc_fp8 = reinterpret_cast<const __nv_fp8_e4m3&>(b.head[kv_head].k_sc[off][d >> 4]);
  const float sc = static_cast<float>(sc_fp8);
  out_keys_f32[static_cast<size_t>(t) * 128 + d] = sign * mag * sc;
}

// Per-slot lazy WarpPDA-ForcedSplice state (0 B VRAM until enabled!)
struct Wave8SlotWarpPdaState {
  bool                                   active       = false;
  bool                                   desynced     = false;
  bool                                   gpu_alloc    = false;
  glimmer_warp_pda::WarpPdaTable*        d_table      = nullptr;  // 144,256 B
  uint8_t*                               d_tok_cls    = nullptr;  // 202,048 B
  glimmer_warp_pda::WarpPdaCursor*       d_cursor     = nullptr;  // 16 B
  glimmer_warp_pda::WarpPdaPruneOut*     d_prune      = nullptr;  // 48 B
  uint32_t*                              d_dense_mask = nullptr;  // 25,256 B
  glimmer_warp_pda::WarpPdaSpliceResult* d_splice     = nullptr;  // 2,736 B
  glimmer_warp_pda::WarpPdaCommitResult* d_commit     = nullptr;  // 256 B
  glimmer_lm_unified::HierMaskNode128B*  d_hier_mask  = nullptr;  // 128 B
  uint8_t*                               d_stoch_acc  = nullptr;  // [kMaxSpliceM]
  int32_t*                               d_stoch_res  = nullptr;  // [kMaxSpliceM]

  std::unique_ptr<glimmer_warp_pda::WarpPdaTable> h_table;
  std::vector<uint8_t>                   h_tok_cls;
  glimmer_warp_pda::WarpPdaCursor        h_cursor{};

  bool ensure_gpu() {
    if (gpu_alloc) return true;
    const size_t mask_bytes = static_cast<size_t>((kVocab + 31) >> 5) * sizeof(uint32_t);
    if (cudaMalloc(&d_table, sizeof(glimmer_warp_pda::WarpPdaTable)) != cudaSuccess ||
        cudaMalloc(&d_tok_cls, glimmer_warp_pda::kTokenTransClsBytes) != cudaSuccess ||
        cudaMalloc(&d_cursor, sizeof(glimmer_warp_pda::WarpPdaCursor)) != cudaSuccess ||
        cudaMalloc(&d_prune, sizeof(glimmer_warp_pda::WarpPdaPruneOut)) != cudaSuccess ||
        cudaMalloc(&d_dense_mask, mask_bytes) != cudaSuccess ||
        cudaMalloc(&d_splice, sizeof(glimmer_warp_pda::WarpPdaSpliceResult)) != cudaSuccess ||
        cudaMalloc(&d_commit, sizeof(glimmer_warp_pda::WarpPdaCommitResult)) != cudaSuccess ||
        cudaMalloc(&d_hier_mask, sizeof(glimmer_lm_unified::HierMaskNode128B)) != cudaSuccess ||
        cudaMalloc(&d_stoch_acc, glimmer_warp_pda::kMaxSpliceM * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&d_stoch_res, glimmer_warp_pda::kMaxSpliceM * sizeof(int32_t)) != cudaSuccess) {
      destroy();
      return false;
    }
    gpu_alloc = true;
    return true;
  }

  void destroy() {
    auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    cf(d_table); cf(d_tok_cls); cf(d_cursor); cf(d_prune); cf(d_dense_mask);
    cf(d_splice); cf(d_commit); cf(d_hier_mask); cf(d_stoch_acc); cf(d_stoch_res);
    h_table.reset();
    h_tok_cls.clear();
    h_tok_cls.shrink_to_fit();
    h_cursor = glimmer_warp_pda::WarpPdaCursor{};
    gpu_alloc = false;
    active = false;
    desynced = false;
  }
};

// Host bit-exact mirror of device WarpPDA state evaluation & cursor advance
static inline void wave8_host_eval_pda_state(
    const glimmer_warp_pda::WarpPdaTable& tbl,
    const glimmer_warp_pda::WarpPdaCursor& cur,
    uint32_t& out_valid_cnt,
    int32_t& out_forced_tok) noexcept {
  out_valid_cnt  = 0u;
  out_forced_tok = -1;
  const uint8_t s = cur.state;
  const uint8_t flags = tbl.state_flags[s];
  if ((flags & glimmer_warp_pda::kStateFlagHasPop) == 0u &&
      ((flags & glimmer_warp_pda::kStateFlagHasPush) == 0u || ((cur.stack >> 56) == 0u))) {
    out_valid_cnt  = tbl.state_fast_valid_cnt[s];
    out_forced_tok = tbl.state_fast_forced_tok[s];
    return;
  }
  const int nc = (tbl.num_classes > 0) ? static_cast<int>(tbl.num_classes) : glimmer_warp_pda::kMaxTransClasses;
  uint32_t cnt = 0u;
  int32_t uniq = -1;
  for (int c = 0; c < nc; ++c) {
    const uint16_t entry = tbl.trans[s][c];
    if (glimmer_warp_pda::pda_can_transition(entry, cur.stack, tbl.ret_state_lut)) {
      const uint32_t cc = tbl.cls_tok_count[c];
      cnt += cc;
      if (cc == 1u) uniq = tbl.cls_unique_tok[c];
    }
  }
  out_valid_cnt  = cnt;
  out_forced_tok = (cnt == 1u) ? uniq : -1;
}

static inline bool wave8_host_advance_pda_cursor(
    const glimmer_warp_pda::WarpPdaTable& tbl,
    const std::vector<uint8_t>& tok_cls,
    glimmer_warp_pda::WarpPdaCursor& cur,
    int32_t tok,
    bool* out_was_forced = nullptr) noexcept {
  if (out_was_forced) *out_was_forced = false;
  if (tok < 0 || tok >= static_cast<int32_t>(tok_cls.size())) return false;
  uint32_t vcnt = 0u;
  int32_t  ftok = -1;
  wave8_host_eval_pda_state(tbl, cur, vcnt, ftok);
  if (vcnt == 1u && ftok == tok && out_was_forced) *out_was_forced = true;
  uint16_t entry = glimmer_warp_pda::pda_invalid_entry();
  if (tbl.state_fast_forced_tok[cur.state] == tok) {
    entry = tbl.state_fast_forced_entry[cur.state];
  } else {
    const uint8_t cls = tok_cls[static_cast<size_t>(tok)];
    entry = tbl.trans[cur.state][cls];
  }
  return glimmer_warp_pda::pda_apply_transition(entry, cur.state, cur.stack, tbl.ret_state_lut);
}

// Lazy workspace for 64-bit Exp-Race + LogHist64 + Online FP64 Entropy (`strata_glimmer_lm_unified.cuh`)
struct Wave8LmUnifiedWorkspace {
  static constexpr int32_t kMaxM = 64;
  static constexpr int32_t kCtas = 32;

  bool                                    ready        = false;
  glimmer_lm_unified::OnlineEntropyState* d_cta_ent    = nullptr;  // [64 * 32]
  glimmer_lm_unified::ExpRacePair*        d_cta_race   = nullptr;  // [64 * 32]
  glimmer_lm_unified::EntropyDeepConfOut* d_ent_out    = nullptr;  // [64]
  glimmer_lm_unified::TpLogHist64Slot*    d_hist_slots = nullptr;  // [64]
  glimmer_lm_unified::TpNucleusState*     d_nuc_states = nullptr;  // [64]
  uint32_t*                               d_tau_keys   = nullptr;  // [64]
  uint32_t*                               d_abs_pos    = nullptr;  // [64]

  bool init() {
    if (ready) return true;
    const size_t n_mc = static_cast<size_t>(kMaxM) * kCtas;
    if (cudaMalloc(&d_cta_ent,    n_mc * sizeof(glimmer_lm_unified::OnlineEntropyState)) != cudaSuccess ||
        cudaMalloc(&d_cta_race,   n_mc * sizeof(glimmer_lm_unified::ExpRacePair)) != cudaSuccess ||
        cudaMalloc(&d_ent_out,    static_cast<size_t>(kMaxM) * sizeof(glimmer_lm_unified::EntropyDeepConfOut)) != cudaSuccess ||
        cudaMalloc(&d_hist_slots, static_cast<size_t>(kMaxM) * sizeof(glimmer_lm_unified::TpLogHist64Slot)) != cudaSuccess ||
        cudaMalloc(&d_nuc_states, static_cast<size_t>(kMaxM) * sizeof(glimmer_lm_unified::TpNucleusState)) != cudaSuccess ||
        cudaMalloc(&d_tau_keys,   static_cast<size_t>(kMaxM) * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_abs_pos,    static_cast<size_t>(kMaxM) * sizeof(uint32_t)) != cudaSuccess) {
      destroy();
      return false;
    }
    ready = true;
    return true;
  }

  void destroy() {
    auto cf = [](auto*& ptr) { if (ptr) { cudaFree(ptr); ptr = nullptr; } };
    cf(d_cta_ent); cf(d_cta_race); cf(d_ent_out);
    cf(d_hist_slots); cf(d_nuc_states); cf(d_tau_keys); cf(d_abs_pos);
    ready = false;
  }
};

// Pre-warm ALL Wave 8 Stream-K & PDL opt-in dynamic SMEM attributes BEFORE CUDA Graph capture!
static inline void prewarm_wave8_optin_smem() {
  auto warm_sk_p6 = [&](auto p6_tag, auto l2n_tag) {
    constexpr bool P6  = decltype(p6_tag)::value;
    constexpr bool L2N = decltype(l2n_tag)::value;
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_m1<P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_m1<P6, L2N, true, 20480>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<P6, 20480>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_mb<2, 2, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<2, 2, P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_mb<4, 2, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<4, 2, P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a16_mb<8, 1, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a16_mb_smem_bytes<8, 1, P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a4_m1<P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a4_m1_smem_bytes<P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a4_mb<2, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<2, P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a4_mb<4, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<4, P6>()));
    (void)glimmer_streamk::ptx::ensure_optin_smem(
        glimmer_streamk::detail::k_streamk_w4a4_mb<8, P6, L2N, true>,
        static_cast<int>(glimmer_streamk::detail::streamk_w4a4_mb_smem_bytes<8, P6>()));
  };
  warm_sk_p6(std::true_type{}, std::false_type{});
  warm_sk_p6(std::true_type{}, std::true_type{});
  warm_sk_p6(std::false_type{}, std::false_type{});
  warm_sk_p6(std::false_type{}, std::true_type{});
  if (glimmer_streamk::gb10_sk_s2_enabled() &&
      glimmer_hw::glimmer_device_profile().sm_arch_tag == 121) {
    auto warm_sk_s2 = [](auto l2n_tag) {
      constexpr bool L2N = decltype(l2n_tag)::value;
      (void)glimmer_streamk::ptx::ensure_optin_smem(
          glimmer_streamk::detail::k_streamk_w4a16_m1<true, L2N, true, 6656, 2>,
          static_cast<int>(glimmer_streamk::detail::streamk_w4a16_m1_smem_bytes<true, 6656, 2>()));
      (void)glimmer_streamk::ptx::ensure_optin_smem(
          glimmer_streamk::detail::k_streamk_w4a4_m1<true, L2N, true, 2, 20480>,
          static_cast<int>(glimmer_streamk::detail::streamk_w4a4_m1_smem_bytes<true, 2, 20480>()));
      (void)glimmer_streamk::ptx::ensure_optin_smem(
          glimmer_streamk::detail::k_streamk_w4a4_m1<false, L2N, true, 2, 20480>,
          static_cast<int>(glimmer_streamk::detail::streamk_w4a4_m1_smem_bytes<false, 2, 20480>()));
    };
    warm_sk_s2(std::false_type{});
    warm_sk_s2(std::true_type{});
  }

  // Pre-warm PDL Attention M=32 O_proj opt-in SMEM (NT=4 uses dyn_b + static_h > 48 KiB)
  constexpr int pdl_nt4_dyn = static_cast<int>(glimmer_pdl_attn::oproj_mb_tree_smem_bytes<4>());
  constexpr int pdl_nt4_sta = 33280;
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_res_sumsq_mb<4, true, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>,
      pdl_nt4_dyn, pdl_nt4_sta);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_res_sumsq_mb<4, false, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>,
      pdl_nt4_dyn, pdl_nt4_sta);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_bf16_res_sumsq_mb<4, true, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>,
      pdl_nt4_dyn, pdl_nt4_sta);
  (void)glimmer_pdl_attn::ptx::ensure_optin_smem(
      glimmer_pdl_attn::k_pdl_oproj_w4a16_bf16_res_sumsq_mb<4, false, glimmer_pdl_attn::Stage3Mode::POSTNORM_SUB_SUMSQ, true>,
      pdl_nt4_dyn, pdl_nt4_sta);
}

// =============================================================================
// Host Sampling Helpers (Exact SplitMix64 + Temperature / Top-K / Top-P / Min-P)
// =============================================================================

// Unified Stateless Gumbel-Max Host Sampler (exact match with GPU ZE & Batch Verify!)
[[maybe_unused]] static inline int32_t sample_logits_stateless_gumbel_host(
    const float* logits,
    int32_t V,
    float temperature,
    float top_p,
    int32_t top_k,
    float min_p,
    uint64_t req_seed,
    int32_t abs_pos,
    std::vector<float>& probs_scratch) {
  if (temperature <= 0.0f) {
    int32_t best = 0;
    float   bv   = logits[0];
    for (int32_t i = 1; i < V; ++i) {
      if (logits[i] > bv) { bv = logits[i]; best = i; }
    }
    return best;
  }

  const uint64_t eff_seed = (req_seed != 0ULL) ? req_seed : 0x9E3779B97F4A7C15ULL;
  const double inv_t = 1.0 / static_cast<double>(temperature);
  double max_l = -1.0e300;
  for (int32_t i = 0; i < V; ++i) {
    if (static_cast<double>(logits[i]) > max_l) max_l = static_cast<double>(logits[i]);
  }

  const bool do_min_p = (min_p > 0.0f && min_p < 1.0f);
  const bool do_top_k = (top_k > 0 && top_k < V);
  const bool do_top_p = (top_p > 0.0f && top_p < 1.0f);

  if (!do_min_p && !do_top_k && !do_top_p) {
    double  best_g = -1.0e300;
    int32_t best_i = 0;
    for (int32_t i = 0; i < V; ++i) {
      const double g = (static_cast<double>(logits[i]) - max_l) * inv_t +
                       glimmer_okc::gumbel_noise_f64(eff_seed, abs_pos, i);
      if (g > best_g) { best_g = g; best_i = i; }
    }
    return best_i;
  }

  probs_scratch.resize(static_cast<size_t>(V));
  double sum_p = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    const double p = std::exp((static_cast<double>(logits[i]) - max_l) * inv_t);
    probs_scratch[static_cast<size_t>(i)] = static_cast<float>(p);
    sum_p += p;
  }
  const double inv_sum = (sum_p > 0.0) ? (1.0 / sum_p) : 0.0;
  double p_max = 0.0;
  for (int32_t i = 0; i < V; ++i) {
    const double p = static_cast<double>(probs_scratch[static_cast<size_t>(i)]) * inv_sum;
    probs_scratch[static_cast<size_t>(i)] = static_cast<float>(p);
    if (p > p_max) p_max = p;
  }

  const float thresh = do_min_p ? static_cast<float>(static_cast<double>(min_p) * p_max) : 0.0f;
  std::vector<int32_t> cand;
  cand.reserve(1024);
  for (int32_t i = 0; i < V; ++i) {
    const float p = probs_scratch[static_cast<size_t>(i)];
    if (p > 0.0f && (!do_min_p || p >= thresh)) cand.push_back(i);
  }
  if (cand.empty()) {
    int32_t best = 0;
    for (int32_t i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    cand.push_back(best);
  }
  if (do_top_k && static_cast<size_t>(top_k) < cand.size()) {
    std::nth_element(cand.begin(), cand.begin() + static_cast<ptrdiff_t>(top_k), cand.end(),
                     [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    cand.resize(static_cast<size_t>(top_k));
  }
  if (do_top_p) {
    std::sort(cand.begin(), cand.end(),
              [&](int32_t a, int32_t b) { return logits[a] > logits[b]; });
    double cum = 0.0;
    size_t keep = 0;
    for (size_t k = 0; k < cand.size(); ++k) {
      cum += static_cast<double>(probs_scratch[static_cast<size_t>(cand[k])]);
      keep = k + 1;
      if (cum >= static_cast<double>(top_p)) break;
    }
    cand.resize(std::max<size_t>(1, keep));
  }

  double  best_g = -1.0e300;
  int32_t best_i = cand[0];
  for (int32_t id : cand) {
    const double g = (static_cast<double>(logits[id]) - max_l) * inv_t +
                     glimmer_okc::gumbel_noise_f64(eff_seed, abs_pos, id);
    if (g > best_g || (g == best_g && id < best_i)) { best_g = g; best_i = id; }
  }
  return best_i;
}

}  // namespace glimmer_engine
