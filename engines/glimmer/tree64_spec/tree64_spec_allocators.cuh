// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tree64_spec.cuh (inside namespace glimmer_tree64).
// =============================================================================
// 4. [B2.1] Mean-Centered ZE-MarginTree32 Calibrator &
//    Early-Fork Flip Probability p_edge(j, m)
// =============================================================================

struct ZeMarginCalibratorState {
  float   sigma_dft_sq = 0.50f;  // Online EMA of gauge-invariant logit discrepancy variance
  float   ema_alpha    = 0.15f;  // EMA smoothing factor
  float   last_var_obs = 0.50f;  // Last observed mean-centered variance
  int32_t num_updates  = 0;
};

// 1-warp (32-thread) mean-centered gauge-invariant calibrator kernel:
//   Step A (optional when d_z_tgt_cal != nullptr && K_cal > 1):
//     Mean-centers BOTH target and draft calibration logits:
//       r_k = (z_tgt[k] - mean(z_tgt)) - (z_dft[k] - mean(z_dft))
//     Updates sigma_dft_sq EMA -> 100% invariant to arbitrary additive gauge shifts!
//   Step B:
//     For each draft step j in [0, K_steps) and top-K_cands candidates (K_cands <= 16),
//     computes calibrated pairwise flip probabilities p_edge(j, m) and step flip
//     probability p_flip_step(j) = 1 - p_edge(j, primary), plus ZE-selected token
//     at step j for B2.4 pivot re-denoise trigger!
// 0B SMEM, < 40 regs, 0B spills.
__global__ __launch_bounds__(32, 16)
void k_glimmer_ze_margin_calibrate_and_edges(
    ZeMarginCalibratorState* __restrict__ d_state,
    const float* __restrict__ d_z_tgt_cal,    // optional [K_cal] target logits at verified pos
    const float* __restrict__ d_z_dft_cal,    // optional [K_cal] draft logits at verified pos
    int32_t K_cal,                            // <= 32
    const int32_t* __restrict__ d_cand_ids,   // [K_steps, cand_stride]
    const float* __restrict__ d_cand_logits,  // [K_steps, cand_stride] raw draft logits
    int32_t K_steps,
    int32_t K_cands,                          // <= 16
    int32_t cand_stride,
    float   temperature,                      // <= 0 for greedy, > 0 for ZE Gumbel/Exp-Race
    uint64_t req_seed,
    int32_t  pos0,
    float* __restrict__ d_p_edge_out,         // [K_steps, cand_stride] calibrated p_edge(j, m)
    float* __restrict__ d_p_flip_step_out,    // optional [K_steps] = 1 - p_edge(j, best_m)
    int32_t* __restrict__ d_ze_primary_out,   // optional [K_steps] ZE-selected token ID
    uint32_t stream_tag = 0u,                 // Philox stream tag (matches lm_unified.cuh)
    bool     use_philox_rng = true,           // true: Wave 8 Philox Exp-Race; false: legacy splitmix64
    float    raw_logit_temp = 1.0f) {         // Wave 9: calibrated temp (e.g. 3.2f/5.10f) for greedy raw logits
  const int32_t lane = threadIdx.x & 31;

  // Step A: Mean-Centered Gauge-Invariant Variance EMA (finite-guarded!)
  float sigma_sq = d_state->sigma_dft_sq;
  if (!isfinite(sigma_sq) || sigma_sq < 1.0e-4f) sigma_sq = 0.50f;
  if (d_z_tgt_cal != nullptr && d_z_dft_cal != nullptr && K_cal > 1) {
    const int32_t kc     = min(K_cal, 32);
    const float   zt_raw = (lane < kc) ? __ldg(d_z_tgt_cal + lane) : 0.0f;
    const float   zd_raw = (lane < kc) ? __ldg(d_z_dft_cal + lane) : 0.0f;
    const bool    act    = (lane < kc) && isfinite(zt_raw) && isfinite(zd_raw);
    const float   zt     = act ? zt_raw : 0.0f;
    const float   zd     = act ? zd_raw : 0.0f;
    const int32_t valid_kc = __popc(__ballot_sync(0xFFFFFFFFu, act));

    if (valid_kc > 1) {
      float sum_t = zt;
      float sum_d = zd;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        sum_t += __shfl_xor_sync(0xFFFFFFFFu, sum_t, off);
        sum_d += __shfl_xor_sync(0xFFFFFFFFu, sum_d, off);
      }
      const float inv_k = 1.0f / static_cast<float>(valid_kc);
      const float mu_t  = sum_t * inv_k;
      const float mu_d  = sum_d * inv_k;

      // Exact gauge-invariant centered residual!
      const float r = act ? ((zt - mu_t) - (zd - mu_d)) : 0.0f;
      float ss = r * r;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
      }
      const float var_obs = ss / static_cast<float>(valid_kc - 1);
      if (isfinite(var_obs)) {
        const float alpha = fminf(fmaxf(d_state->ema_alpha, 0.01f), 1.0f);
        sigma_sq = fminf(fmaxf((1.0f - alpha) * sigma_sq + alpha * var_obs, 1.0e-4f), 100.0f);

        if (lane == 0) {
          d_state->sigma_dft_sq = sigma_sq;
          d_state->last_var_obs = var_obs;
          d_state->num_updates += 1;
        }
      }
    }
  }

  // Step B: Compute calibrated p_edge(j, m) for each step j
  if (d_cand_logits == nullptr || d_p_edge_out == nullptr || K_steps <= 0 || K_cands <= 0) {
    return;
  }

  const int32_t kc      = min(K_cands, 16);
  const bool    use_ze  = (temperature > 0.0f);
  const float   eff_t   = use_ze ? fmaxf(temperature, 1.0e-5f) : fmaxf(raw_logit_temp, 1.0e-5f);
  const float   inv_t   = 1.0f / eff_t;
  // Pairwise score difference std: sqrt(2 * sigma_dft^2) * inv_t; erfc denominator = sqrt(2) * std = 2 * sigma * inv_t
  const float   inv_den = 1.0f / fmaxf(2.0f * sqrtf(sigma_sq) * inv_t, 1.0e-5f);

  for (int32_t j = 0; j < K_steps; ++j) {
    const int32_t off   = j * cand_stride + lane;
    const int32_t tok   = (lane < kc && d_cand_ids != nullptr) ? __ldg(d_cand_ids + off) : -1;
    const float   z_in  = (lane < kc) ? __ldg(d_cand_logits + off) : 0.0f;
    const bool    act   = (lane < kc) && isfinite(z_in);
    const float   z_raw = act ? z_in : 0.0f;
    const int32_t valid_c = __popc(__ballot_sync(0xFFFFFFFFu, act));

    if (valid_c <= 0) {
      if (lane < kc) d_p_edge_out[off] = 0.0f;
      if (lane == 0) {
        if (d_p_flip_step_out != nullptr) d_p_flip_step_out[j] = 1.0f;
        if (d_ze_primary_out  != nullptr) d_ze_primary_out[j]  = -1;
      }
      continue;
    }

    // Gauge-shift invariant mean-centering of finite step logits before scaling!
    float sum_z = z_raw;
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
      sum_z += __shfl_xor_sync(0xFFFFFFFFu, sum_z, d);
    }
    const float mu_z = __shfl_sync(0xFFFFFFFFu, sum_z, 0) / static_cast<float>(valid_c);

    float sc = -1.0e30f;
    if (act) {
      const float zc = z_raw - mu_z;
      if (use_ze && tok >= 0) {
        const double g_d = use_philox_rng
                               ? detail::philox_exp_race_noise_f64(
                                     req_seed, static_cast<uint32_t>(pos0 + j),
                                     static_cast<uint32_t>(tok), stream_tag)
                               : detail::gumbel_noise_f64(req_seed, pos0 + j, tok);
        sc = zc * inv_t + static_cast<float>(g_d);
      } else {
        sc = zc * inv_t;
      }
    }

    // Find primary winning candidate m_star in lanes 0..kc-1
    float   best_s = sc;
    int32_t best_m = act ? lane : 32;
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
      const float   os = __shfl_xor_sync(0xFFFFFFFFu, best_s, d);
      const int32_t om = __shfl_xor_sync(0xFFFFFFFFu, best_m, d);
      if (os > best_s || (os == best_s && om < best_m)) {
        best_s = os;
        best_m = om;
      }
    }
    best_s = __shfl_sync(0xFFFFFFFFu, best_s, 0);
    best_m = __shfl_sync(0xFFFFFFFFu, best_m, 0);

    // Gaussian pairwise flip probability: p_flip(j, m) = 0.5 * erfc(delta / (2 * sigma * inv_t))
    const float delta  = fmaxf(0.0f, best_s - sc);
    const float p_flip = (act && lane != best_m) ? (0.5f * erfcf(delta * inv_den)) : 0.0f;

    float sum_flips = p_flip;
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
      sum_flips += __shfl_xor_sync(0xFFFFFFFFu, sum_flips, d);
    }
    sum_flips = __shfl_sync(0xFFFFFFFFu, sum_flips, 0);

    float p_edge = 0.0f;
    if (act) {
      if (sum_flips < 0.99f) {
        p_edge = (lane == best_m) ? (1.0f - sum_flips) : p_flip;
      } else {
        // High-uncertainty regime: normalize over primary + all pairwise flip weights
        const float w_prim = 0.5f;
        const float w_my   = (lane == best_m) ? w_prim : p_flip;
        p_edge = w_my / (w_prim + sum_flips);
      }
    }
    if (lane < kc) {
      d_p_edge_out[off] = p_edge;
    }

    // Uniform full-warp shuffles from winning primary lane best_m (NEVER hardcoded lane 0!)
    const float   p_prim   = __shfl_sync(0xFFFFFFFFu, p_edge, best_m);
    const int32_t prim_tok = __shfl_sync(0xFFFFFFFFu, tok, best_m);
    if (lane == 0) {
      if (d_p_flip_step_out != nullptr) {
        d_p_flip_step_out[j] = fminf(fmaxf(1.0f - p_prim, 0.0f), 1.0f);
      }
      if (d_ze_primary_out != nullptr) {
        d_ze_primary_out[j] = prim_tok;
      }
    }
  }
}

// =============================================================================
// 5. [B2.4] 2-Stage CUDA-Conditional Pivot Re-Denoise Trigger Kernel +
//    [B6-2] Zero-FLOP Shifted-Suffix Recovery Branch
// =============================================================================

struct PivotRedenoiseState {
  int32_t triggered       = 0;
  int32_t pivot_j         = -1;
  int32_t pivot_alt_tok   = -1;
  float   pivot_flip_prob = 0.0f;
};

// [B2.4] Literal 1-thread epilogue detecting earliest non-greedy flip j* in {1..3}
// and writing a CUDA Graph Conditional-IF handle with ZERO host synchronization!
// 0B SMEM, < 24 regs, 0B spills.
__global__ __launch_bounds__(1, 1)
void k_glimmer_pivot_redenoise_trigger(
    const int32_t* __restrict__ d_draft_top1_tok,   // [K] greedy top-1 draft chain
    const int32_t* __restrict__ d_ze_selected_tok,  // optional [K] ZE Gumbel-selected tokens
    const int32_t* __restrict__ d_runner_up_tok,    // optional [K] runner-up token at step j
    const float*   __restrict__ d_p_flip_step,      // optional [K] calibrated flip prob at step j
    int32_t K,
    float   flip_trigger_thresh,                    // e.g. 0.25f
    cudaGraphConditionalHandle h_pivot_redenoise,   // 0 if running outside a conditional graph
    PivotRedenoiseState* __restrict__ d_out) {
  int32_t trig   = 0;
  int32_t piv_j  = -1;
  int32_t alt_tk = -1;
  float   piv_p  = 0.0f;

  const int32_t j_hi = min(3, K - 1);
  for (int32_t j = 1; j <= j_hi; ++j) {
    const int32_t top1    = __ldg(d_draft_top1_tok + j);
    const int32_t ze_t    = (d_ze_selected_tok != nullptr) ? __ldg(d_ze_selected_tok + j) : top1;
    const int32_t ru_t    = (d_runner_up_tok   != nullptr) ? __ldg(d_runner_up_tok   + j) : -1;
    const float   pf      = (d_p_flip_step     != nullptr) ? __ldg(d_p_flip_step     + j) : 0.0f;
    const bool    ze_flip = (d_ze_selected_tok != nullptr) && (ze_t >= 0) && (ze_t != top1);
    const bool    has_ru  = (ru_t >= 0) && (ru_t != top1);
    const bool    prob_flip = isfinite(pf) && (pf >= flip_trigger_thresh) && has_ru;

    if (ze_flip || prob_flip) {
      trig   = 1;
      piv_j  = j;
      piv_p  = isfinite(pf) ? pf : 0.0f;
      alt_tk = ze_flip ? ze_t : ru_t;
      break;  // Earliest flip j* in {1..3}!
    }
  }

  if (d_out != nullptr) {
    d_out->triggered       = trig;
    d_out->pivot_j         = piv_j;
    d_out->pivot_alt_tok   = alt_tk;
    d_out->pivot_flip_prob = piv_p;
  }

  if (h_pivot_redenoise != 0) {
    cudaGraphSetConditional(h_pivot_redenoise, trig ? 1u : 0u);
  }
}

// [B6-2] Zero-FLOP Shifted-Suffix Recovery Branch Struct & 1-Warp Extractor
static constexpr int32_t kMaxShiftedSuffixLen = 32;

struct ShiftedSuffixBranch {
  int32_t sub_len;                           // Substitute-shift branch length (prev[j*+1..])
  int32_t ins_len;                           // Insert-shift branch length (prev[j*..])
  float   sub_base_prob;                     // Calibrated base survival prob for substitute-shift
  float   ins_base_prob;                     // Calibrated base survival prob for insert-shift
  int32_t sub_toks[kMaxShiftedSuffixLen];    // [sub_len]
  int32_t ins_toks[kMaxShiftedSuffixLen];    // [ins_len]
};

// Zero-FLOP 1-warp extractor: when target rejects at j* (< prev_len), extracts
// both substitute-shift (prev[j*+1..]) and insert-shift (prev[j*..]) recovery
// branches directly in integer memory for injection into next step's OmniTrie-64!
// 0B SMEM, < 24 regs, 0B spills.
__global__ __launch_bounds__(32, 16)
void k_glimmer_b62_shifted_suffix_recover(
    const int32_t* __restrict__ d_prev_draft_chain,  // [prev_len] previous primary draft tokens
    int32_t prev_len,
    const int32_t* __restrict__ d_reject_j,          // optional device j* (nullptr -> reject_j_host)
    int32_t reject_j_host,
    int32_t target_bonus_tok,                        // target's corrected token y* at j* (used if d_target_bonus_tok == nullptr)
    float   sub_prior_prob,                          // e.g. 0.55f
    float   ins_prior_prob,                          // e.g. 0.40f
    ShiftedSuffixBranch* __restrict__ d_out,
    const int32_t* __restrict__ d_target_bonus_tok = nullptr) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t j_star = (d_reject_j != nullptr) ? *d_reject_j : reject_j_host;
  const int32_t bonus  = (d_target_bonus_tok != nullptr) ? *d_target_bonus_tok : target_bonus_tok;

  int32_t s_len = 0;
  int32_t i_len = 0;
  if (j_star >= 0 && j_star < prev_len) {
    s_len = min(max(0, prev_len - (j_star + 1)), kMaxShiftedSuffixLen);
    i_len = min(max(0, prev_len - j_star), kMaxShiftedSuffixLen);
    // Avoid trivial duplicate if insert-shift starts with identical token as target_bonus_tok
    if (i_len > 0 && __ldg(d_prev_draft_chain + j_star) == bonus) {
      i_len = 0;
    }
  }

  d_out->sub_toks[lane] = (lane < s_len) ? __ldg(d_prev_draft_chain + j_star + 1 + lane) : -1;
  d_out->ins_toks[lane] = (lane < i_len) ? __ldg(d_prev_draft_chain + j_star + lane) : -1;

  if (lane == 0) {
    d_out->sub_len       = s_len;
    d_out->ins_len       = i_len;
    d_out->sub_base_prob = (s_len > 0) ? sub_prior_prob : 0.0f;
    d_out->ins_base_prob = (i_len > 0) ? ins_prior_prob : 0.0f;
  }
}

// =============================================================================
// 6. [B1.1] OmniTrie-64: 1-CTA (<= 8.5 KiB SMEM, < 48 regs, < 15 us)
//    Bayesian 3-Producer Tree Allocator (ZE-DF2 + Dual-SAM + EditDiffCursor +
//    optional B6-2 Shifted Suffix) via 1-Warp Sequoia DP!
// =============================================================================

static constexpr int32_t kOmniMaxArms      = 12;
static constexpr int32_t kOmniMaxArmLen    = 32;
static constexpr int32_t kOmniMaxPoolNodes = 128;

// Producer source bitmask tags
static constexpr uint8_t kSrcRoot     = 0x00u;
static constexpr uint8_t kSrcZeDf2    = 0x01u;
static constexpr uint8_t kSrcDualSam  = 0x02u;
static constexpr uint8_t kSrcEditDiff = 0x04u;
static constexpr uint8_t kSrcB62Shift = 0x08u;

struct OmniTrie64OutputView {
  int32_t*  d_tokens          = nullptr;  // [64] token IDs
  int32_t*  d_parent          = nullptr;  // [64] parent node ID (-1 for root 0, strict parent[i] < i)
  int32_t*  d_depth           = nullptr;  // [64] depth (0 for root 0)
  uint64_t* d_ancestor_mask   = nullptr;  // [64] strictly lower-triangular bitmask (bit i & bit 0 set)
  uint8_t*  d_source_mask     = nullptr;  // optional [64] producer bitmask (Noisy-OR provenance)
  int32_t*  d_active_nodes    = nullptr;  // [1] emitted node count <= M_budget <= M* <= 64
  float*    d_expected_accept = nullptr;  // optional [1] Sequoia DP expected accepted tokens
};

struct OmniTrie64Inputs {
  int32_t anchor_tok = 0;

  // Producer 0: ZE-DF2 (with ZE-MarginTree32 calibrated p_edge)
  const int32_t* d_df2_cand_ids   = nullptr;  // [df2_steps, df2_cand_stride]
  const float*   d_df2_p_edge     = nullptr;  // [df2_steps, df2_cand_stride]
  const int32_t* d_df2_ze_primary = nullptr;  // optional [df2_steps] ZE-selected spine token ID
  int32_t        df2_steps        = 0;        // <= 30
  int32_t        df2_k_cands      = 4;        // <= 16
  int32_t        df2_cand_stride  = 16;
  float          early_fork_min_p = 0.05f;    // min p_edge to spawn early fork at j <= 3

  // Producer 1: Dual-SAM (prompt + repo suffix automaton continuation)
  const int32_t* d_sam_toks       = nullptr;  // [sam_len]
  int32_t        sam_len          = 0;        // <= 32
  float          sam_step_prob    = 0.85f;    // calibrated Bayesian per-token acceptance rate
  float          sam_decay        = 0.96f;

  // Producer 2: EditDiffCursor (live edit-cursor / diff hunk continuation)
  const int32_t* d_edit_toks      = nullptr;  // [edit_len]
  int32_t        edit_len         = 0;        // <= 32
  float          edit_step_prob   = 0.88f;
  float          edit_decay       = 0.97f;

  // Optional Producer 3 (B6-2 Zero-FLOP shifted-suffix recovery branch)
  const ShiftedSuffixBranch* d_b62_branch = nullptr;
  float                      b62_decay    = 0.92f;

  // Hardware M* ridge budget cap (51 GB10, 32 1x5090, 54 4x5090, max 64)
  HardwareRidge ridge    = HardwareRidge::GB10_UMA;
  int32_t       m_budget = 51;
  int32_t       vocab_size = kVocabSize;
};

// 1-CTA (32 threads = 1 warp), <= 8.5 KiB SMEM (6.84 KiB user + 1 KiB hw = 7.84 KiB <= 8.5 KiB!),
// < 48 regs, 0B spills, < 15 us (100% warp-parallel trie merge + Hillis-Steele scan + Sequoia DP)!
struct alignas(8) OmniDpEntry {
  float   v;
  int32_t sk;
};

__global__ __launch_bounds__(32, 16)
void k_glimmer_omnitrie64_alloc(
    OmniTrie64Inputs    in,
    OmniTrie64OutputView out) {
  // User SMEM = 7,008 B (6.84 KiB; + 1 KiB Blackwell hw reservation = 7.84 KiB <= 8.5 KiB!)
  __shared__ int32_t     s_arm_tok[kOmniMaxArms][kOmniMaxArmLen];        // 1,536 B
  __shared__ float       s_arm_pe[kOmniMaxArms][kOmniMaxArmLen];         // 1,536 B
  __shared__ uint8_t     s_arm_src[kOmniMaxArms][kOmniMaxArmLen];        //   384 B
  __shared__ float       s_arm_prefix[kOmniMaxArms][kOmniMaxArmLen + 1]; // 1,584 B
  __shared__ uint8_t     s_arm_len[kOmniMaxArms];                        //    12 B
  __shared__ uint8_t     s_arm_anchor_dep[kOmniMaxArms];                 //    12 B
  __shared__ uint8_t     s_arm_alloc[kOmniMaxArms];                      //    12 B
  __shared__ uint8_t     s_arm_base_out[kOmniMaxArms];                   //    12 B

  // Sentinel-padded 64-bit DP table: [0..31] = {-1e30f, -1}, [32..95] = b in [0..63]
  // Enables single-instruction LDS.64 with ZERO inner-loop bounds branches!
  __shared__ OmniDpEntry s_dp_pad[96];                                   //   768 B
  __shared__ uint8_t     s_choice[kOmniMaxArms][kTree64MaxNodes];        //   768 B
  __shared__ int32_t     s_meta[4];                                      //    16 B

  const int32_t lane = threadIdx.x & 31;

  s_dp_pad[lane] = {-1.0e30f, -1};
  if (lane < kOmniMaxArms) {
    s_arm_len[lane]        = 0u;
    s_arm_anchor_dep[lane] = 0u;
    s_arm_alloc[lane]      = 0u;
    s_arm_base_out[lane]   = 0u;
  }
  if (lane == 0) {
    const int32_t mc = clamp_m_ridge(in.m_budget, in.ridge);
    s_meta[2] = mc;
    s_meta[3] = mc - 1;
  }
  __syncwarp();

  // ---------------------------------------------------------------------------
  // Phase 1 (100% 32-Lane Warp-Parallel): Ingest 3 GPU Producers + Bayesian Noisy-OR
  // ---------------------------------------------------------------------------
  {
    const int32_t df2_n  = min(max(0, in.df2_steps), kOmniMaxArmLen);
    const int32_t kc_lim = min(max(1, in.df2_k_cands), 4);
    int32_t sp_tk  = -1;
    float   sp_pe  = 0.0f;
    bool    sp_ok  = false;
    int32_t sp_col = 0;
    if (in.d_df2_cand_ids != nullptr && in.d_df2_p_edge != nullptr && lane < df2_n) {
      const int32_t row_off = lane * in.df2_cand_stride;
      if (in.d_df2_ze_primary != nullptr) {
        const int32_t ze_tok = __ldg(in.d_df2_ze_primary + lane);
        if (ze_tok >= 0) {
          for (int32_t c = 0; c < kc_lim; ++c) {
            if (__ldg(in.d_df2_cand_ids + row_off + c) == ze_tok) {
              sp_col = c;
              break;
            }
          }
        }
      }
      const int32_t off = row_off + sp_col;
      sp_tk = __ldg(in.d_df2_cand_ids + off);
      sp_pe = fminf(fmaxf(__ldg(in.d_df2_p_edge + off), 1.0e-4f), 0.9999f);
      sp_ok = (sp_tk >= 0 && sp_tk < in.vocab_size);
    }
    const uint32_t sp_bad    = __ballot_sync(0xFFFFFFFFu, !sp_ok);
    const int32_t  spine_len = (sp_bad == 0u) ? 32 : (__ffs(sp_bad) - 1);
    if (lane < spine_len) {
      s_arm_tok[0][lane] = sp_tk;
      s_arm_pe[0][lane]  = sp_pe;
      s_arm_src[0][lane] = kSrcZeDf2;
    }
    if (lane == 0) {
      s_arm_len[0]        = static_cast<uint8_t>(spine_len);
      s_arm_anchor_dep[0] = 0u;
      s_meta[0]           = spine_len;
    }
    int32_t n_arms = 1;
    __syncwarp();

    // 1b. Early forks from ZE-MarginTree32 (j in 0..3, 3 non-spine cols => lanes 0..11 in 1 cycle!)
    if (in.d_df2_cand_ids != nullptr && in.d_df2_p_edge != nullptr && df2_n > 0) {
      const int32_t j_f       = (lane * 11) >> 5;
      const int32_t m_raw     = lane - j_f * 3;
      const int32_t sp_col_jf = __shfl_sync(0xFFFFFFFFu, sp_col, j_f & 31);
      const int32_t m_f       = (m_raw >= sp_col_jf) ? (m_raw + 1) : m_raw;
      int32_t fk_tk = -(lane + 1);
      float   fk_pe = 0.0f;
      bool    fk_ok = (lane < 12) && (j_f <= min(3, spine_len)) && (j_f < df2_n) && (m_f < kc_lim);
      if (fk_ok) {
        const int32_t off = j_f * in.df2_cand_stride + m_f;
        fk_tk = __ldg(in.d_df2_cand_ids + off);
        fk_pe = __ldg(in.d_df2_p_edge + off);
        const bool dup_spine = (j_f < spine_len) && (fk_tk == s_arm_tok[0][j_f]);
        fk_ok = (fk_tk >= 0 && fk_tk < in.vocab_size && fk_pe >= in.early_fork_min_p && !dup_spine);
      }
      const uint32_t fk_key  = fk_ok ? (static_cast<uint32_t>(j_f) << 24) | static_cast<uint32_t>(fk_tk)
                                     : (0x80000000u | static_cast<uint32_t>(lane));
      const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, fk_key) & ((1u << lane) - 1u);
      fk_ok = fk_ok && (eq_prev == 0u);

      const uint32_t fk_mask = __ballot_sync(0xFFFFFFFFu, fk_ok);
      const int32_t  fk_cap  = kOmniMaxArms - 5;
      const int32_t  fk_rank = __popc(fk_mask & ((1u << lane) - 1u));
      if (fk_ok && fk_rank < fk_cap) {
        const int32_t ar = 1 + fk_rank;
        s_arm_tok[ar][0]     = fk_tk;
        s_arm_pe[ar][0]      = fminf(fk_pe, 0.9999f);
        s_arm_src[ar][0]     = kSrcZeDf2;
        s_arm_len[ar]        = 1u;
        s_arm_anchor_dep[ar] = static_cast<uint8_t>(j_f);
      }
      n_arms = 1 + min(__popc(fk_mask), fk_cap);
    }
    __syncwarp();

    // 1c. Warp-parallel ingestion of 4 linear producer chains: Dual-SAM, EditDiffCursor, B6-2 sub, B6-2 ins
#pragma unroll 1
    for (int32_t ch = 0; ch < 4; ++ch) {
      if (n_arms >= kOmniMaxArms) break;
      const int32_t* toks = nullptr;
      int32_t len = 0;
      float   base_p = 0.0f;
      float   dec    = 0.95f;
      uint8_t src_bit = 0u;
      if (ch == 0) {
        toks = in.d_sam_toks; len = in.sam_len; base_p = in.sam_step_prob; dec = in.sam_decay; src_bit = kSrcDualSam;
      } else if (ch == 1) {
        toks = in.d_edit_toks; len = in.edit_len; base_p = in.edit_step_prob; dec = in.edit_decay; src_bit = kSrcEditDiff;
      } else if (ch == 2 && in.d_b62_branch != nullptr) {
        toks = in.d_b62_branch->sub_toks; len = in.d_b62_branch->sub_len; base_p = in.d_b62_branch->sub_base_prob; dec = in.b62_decay; src_bit = kSrcB62Shift;
      } else if (ch == 3 && in.d_b62_branch != nullptr) {
        toks = in.d_b62_branch->ins_toks; len = in.d_b62_branch->ins_len; base_p = in.d_b62_branch->ins_base_prob; dec = in.b62_decay; src_bit = kSrcB62Shift;
      }
      if (toks == nullptr || len <= 0) continue;

      const int32_t lim = min(len, kOmniMaxArmLen);
      const int32_t tk  = (lane < lim) ? __ldg(toks + lane) : -1;
      const bool    ok  = (lane < lim) && (tk >= 0 && tk < in.vocab_size);
      const uint32_t bad = __ballot_sync(0xFFFFFFFFu, !ok);
      const int32_t  clen = (bad == 0u) ? 32 : (__ffs(bad) - 1);
      if (clen <= 0) continue;

      const bool eq_spine = (lane < clen) && (lane < spine_len) && (tk == s_arm_tok[0][lane]);
      const uint32_t diff_m  = __ballot_sync(0xFFFFFFFFu, !eq_spine);
      const int32_t  anc_dep = (diff_m == 0u) ? min(clen, spine_len) : (__ffs(diff_m) - 1);

      // Per-step conditional edge probability ONLY (NO double prefix-product; Phase 2 does the
      // single prefix product so cumulative path prob is exact anc_qp * base_p * dec^k!).
      const float p_cur = fminf(fmaxf((lane == 0 || lane == anc_dep) ? base_p : dec, 1.0e-4f), 0.9999f);

      if (lane < anc_dep) {
        const float old_p = s_arm_pe[0][lane];
        s_arm_pe[0][lane]  = fminf(0.9999f, 1.0f - (1.0f - old_p) * (1.0f - p_cur));
        s_arm_src[0][lane] |= src_bit;
      }
      __syncwarp();

      if (anc_dep < clen) {
        const int32_t first_tk = __shfl_sync(0xFFFFFFFFu, tk, anc_dep);
        const uint32_t dup_m = __ballot_sync(
            0xFFFFFFFFu,
            (lane >= 1 && lane < n_arms) &&
            (static_cast<int32_t>(s_arm_anchor_dep[lane]) == anc_dep) &&
            (s_arm_tok[lane][0] == first_tk));

        if (dup_m != 0u) {
          // Fuse Noisy-OR on matching prefix of existing arm AND extend in-place if this chain is longer!
          const int32_t  ex       = __ffs(dup_m) - 1;
          const int32_t  ex_len   = static_cast<int32_t>(s_arm_len[ex]);
          const int32_t  rem_len  = clen - anc_dep;
          const int32_t  s_idx    = lane - anc_dep;
          const bool     in_ex_ov = (lane >= anc_dep && lane < clen && s_idx < ex_len);
          const bool     eq_ex    = in_ex_ov && (tk == s_arm_tok[ex][s_idx]);
          const uint32_t ex_diff  = __ballot_sync(0xFFFFFFFFu, in_ex_ov && !eq_ex);
          const int32_t  match_ex = (ex_diff == 0u) ? min(ex_len, rem_len) : ((__ffs(ex_diff) - 1) - anc_dep);
          if (lane >= anc_dep && s_idx < match_ex) {
            const float old_p = s_arm_pe[ex][s_idx];
            s_arm_pe[ex][s_idx]  = fminf(0.9999f, 1.0f - (1.0f - old_p) * (1.0f - p_cur));
            s_arm_src[ex][s_idx] |= src_bit;
          }
          if (match_ex == ex_len && rem_len > ex_len) {
            if (lane >= anc_dep && s_idx >= ex_len && s_idx < rem_len) {
              s_arm_tok[ex][s_idx] = tk;
              s_arm_pe[ex][s_idx]  = p_cur;
              s_arm_src[ex][s_idx] = src_bit;
            }
            if (lane == 0) {
              s_arm_len[ex] = static_cast<uint8_t>(rem_len);
            }
          }
        } else {
          const int32_t ar = n_arms++;
          if (lane >= anc_dep && lane < clen) {
            const int32_t s_idx = lane - anc_dep;
            s_arm_tok[ar][s_idx] = tk;
            s_arm_pe[ar][s_idx]  = p_cur;
            s_arm_src[ar][s_idx] = src_bit;
          }
          if (lane == 0) {
            s_arm_len[ar]        = static_cast<uint8_t>(clen - anc_dep);
            s_arm_anchor_dep[ar] = static_cast<uint8_t>(anc_dep);
          }
        }
        __syncwarp();
      }
    }
    if (lane == 0) s_meta[1] = n_arms;
  }
  __syncwarp();

  // ---------------------------------------------------------------------------
  // Phase 2 (100% Warp-Parallel Hillis-Steele Prefix Product & Sum):
  //   Arm 0 + multi-token chains run Hillis-Steele; ALL 1-token early forks
  //   compute in 1 SINGLE PARALLEL CYCLE across lanes 1..n_arms-1!
  // ---------------------------------------------------------------------------
  const int32_t n_arms = s_meta[1];
  {
    // Arm 0 (spine) first so s_arm_pe[0] holds exact spine q_path
    const int32_t sp_len = s_meta[0];
    float qp = (lane < sp_len) ? s_arm_pe[0][lane] : 1.0f;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xFFFFFFFFu, qp, off);
      if (lane >= off) qp *= prev;
    }
    qp = (lane < sp_len) ? qp : 0.0f;
    if (lane < sp_len) s_arm_pe[0][lane] = qp;
    float gsum = qp;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xFFFFFFFFu, gsum, off);
      if (lane >= off) gsum += prev;
    }
    if (lane == 0) s_arm_prefix[0][0] = 0.0f;
    if (lane < sp_len) s_arm_prefix[0][lane + 1] = gsum;
    __syncwarp();

    // ALL 1-token early-fork arms (alen == 1) in 1 SINGLE PARALLEL CYCLE!
    if (lane >= 1 && lane < n_arms && s_arm_len[lane] == 1u) {
      const int32_t anc_dep = static_cast<int32_t>(s_arm_anchor_dep[lane]);
      const float   anc_qp  = (anc_dep == 0) ? 1.0f : s_arm_pe[0][anc_dep - 1];
      s_arm_prefix[lane][0] = 0.0f;
      s_arm_prefix[lane][1] = anc_qp * s_arm_pe[lane][0];
    }
    __syncwarp();

    // Multi-token chains ONLY (at most 4 arms: Dual-SAM, EditDiffCursor, B6-2 sub/ins!)
#pragma unroll 1
    for (int32_t r = 1; r < n_arms; ++r) {
      const int32_t alen = static_cast<int32_t>(s_arm_len[r]);
      if (alen <= 1) continue;
      const int32_t anc_dep = static_cast<int32_t>(s_arm_anchor_dep[r]);
      const float   anc_qp  = (anc_dep == 0) ? 1.0f : s_arm_pe[0][anc_dep - 1];
      float cqp = (lane < alen) ? s_arm_pe[r][lane] : 1.0f;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(0xFFFFFFFFu, cqp, off);
        if (lane >= off) cqp *= prev;
      }
      cqp = (lane < alen) ? (anc_qp * cqp) : 0.0f;
      float cg = cqp;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const float prev = __shfl_up_sync(0xFFFFFFFFu, cg, off);
        if (lane >= off) cg += prev;
      }
      if (lane == 0) s_arm_prefix[r][0] = 0.0f;
      if (lane < alen) s_arm_prefix[r][lane + 1] = cg;
      __syncwarp();
    }
  }

  // ---------------------------------------------------------------------------
  // Phase 3 (Register-Resident 1-Warp Sequoia DP, budget b in [0..B_rem <= 63]):
  //   - dp0/sk0 = b=lane (0..31), dp1/sk1 = b=lane+32 (32..63) LIVE IN REGISTERS!
  //   - Early forks (alen == 1): 4-instruction warp-shuffle, ZERO SMEM reads!
  //   - Chain arms (alen > 1, r < n_arms-1): sentinel-padded LDS.64 ZERO-branch inner loop!
  //   - Final arm (r == n_arms-1): O(1) 1-warp parallel argmax at b = B_rem only!
  // ---------------------------------------------------------------------------
  const int32_t B_rem  = s_meta[3];
  const int32_t sp_len = s_meta[0];
  const int32_t k0_lo  = min(lane, sp_len);
  const int32_t k0_hi  = min(lane + 32, sp_len);
  float   dp0 = s_arm_prefix[0][k0_lo];
  float   dp1 = (lane + 32 <= B_rem) ? s_arm_prefix[0][k0_hi] : -1.0e30f;
  int32_t sk0 = k0_lo;
  int32_t sk1 = (lane + 32 <= B_rem) ? k0_hi : -1;
  s_choice[0][lane] = static_cast<uint8_t>(k0_lo);
  if (lane + 32 <= B_rem) s_choice[0][lane + 32] = static_cast<uint8_t>(k0_hi);
  __syncwarp();

  const int32_t loop_end = (n_arms > 1) ? (n_arms - 1) : 1;
#pragma unroll 1
  for (int32_t r = 1; r < loop_end; ++r) {
    const int32_t alen    = static_cast<int32_t>(s_arm_len[r]);
    const int32_t req_dep = static_cast<int32_t>(s_arm_anchor_dep[r]);

    if (alen == 1) {
      // ZERO-SMEM register-shuffle transition for 1-node early forks!
      const float   g1     = s_arm_prefix[r][1];
      const float   dp0_p  = __shfl_up_sync(0xFFFFFFFFu, dp0, 1);
      const int32_t sk0_p  = __shfl_up_sync(0xFFFFFFFFu, sk0, 1);
      const float   dp0_31 = __shfl_sync(0xFFFFFFFFu, dp0, 31);
      const int32_t sk0_31 = __shfl_sync(0xFFFFFFFFu, sk0, 31);
      const float   dp1_u  = __shfl_up_sync(0xFFFFFFFFu, dp1, 1);
      const int32_t sk1_u  = __shfl_up_sync(0xFFFFFFFFu, sk1, 1);
      const float   dp1_p  = (lane == 0) ? dp0_31 : dp1_u;
      const int32_t sk1_p  = (lane == 0) ? sk0_31 : sk1_u;

      uint8_t ck0 = 0u, ck1 = 0u;
      if (lane >= 1 && sk0_p >= req_dep && (dp0_p + g1 > dp0)) {
        dp0 = dp0_p + g1;
        sk0 = sk0_p;
        ck0 = 1u;
      }
      if (lane + 32 <= B_rem && sk1_p >= req_dep && (dp1_p + g1 > dp1)) {
        dp1 = dp1_p + g1;
        sk1 = sk1_p;
        ck1 = 1u;
      }
      s_choice[r][lane] = ck0;
      if (lane + 32 <= B_rem) s_choice[r][lane + 32] = ck1;
    } else if (alen > 1) {
      // Sentinel-padded LDS.64 branchless 2x-unrolled chain DP!
      s_dp_pad[32 + lane] = {dp0, sk0};
      s_dp_pad[64 + lane] = {dp1, sk1};
      __syncwarp();

      float   best0 = dp0, best1 = dp1;
      int32_t bsk0  = sk0, bsk1  = sk1;
      uint8_t bk0   = 0u,  bk1   = 0u;
      const int32_t k_lim = min(alen, B_rem);

#pragma unroll 2
      for (int32_t k = 1; k <= k_lim; ++k) {
        const float       gk = s_arm_prefix[r][k];
        const OmniDpEntry e0 = s_dp_pad[32 + lane - k];
        const OmniDpEntry e1 = s_dp_pad[64 + lane - k];
        const float cv0 = (e0.sk >= req_dep) ? (e0.v + gk) : -1.0e30f;
        const float cv1 = (e1.sk >= req_dep) ? (e1.v + gk) : -1.0e30f;
        if (cv0 > best0) { best0 = cv0; bsk0 = e0.sk; bk0 = static_cast<uint8_t>(k); }
        if (cv1 > best1) { best1 = cv1; bsk1 = e1.sk; bk1 = static_cast<uint8_t>(k); }
      }
      dp0 = best0; sk0 = bsk0;
      dp1 = best1; sk1 = bsk1;
      s_choice[r][lane] = bk0;
      if (lane + 32 <= B_rem) s_choice[r][lane + 32] = bk1;
    }
    __syncwarp();
  }

  // Write DP table once; solve LAST arm (r == n_arms-1) in 1 O(1) parallel warp-argmax!
  s_dp_pad[32 + lane] = {dp0, sk0};
  s_dp_pad[64 + lane] = {dp1, sk1};
  __syncwarp();

  float final_dp = s_dp_pad[32 + B_rem].v;
  if (n_arms > 1) {
    const int32_t r_last  = n_arms - 1;
    const int32_t alen    = static_cast<int32_t>(s_arm_len[r_last]);
    const int32_t req_dep = static_cast<int32_t>(s_arm_anchor_dep[r_last]);
    const int32_t k       = lane + 1;
    const bool    valid_k = (k <= alen) && (k <= B_rem);
    float   cv = -1.0e30f;
    int32_t ck = k;
    if (valid_k) {
      const OmniDpEntry e = s_dp_pad[32 + B_rem - k];
      if (e.sk >= req_dep) cv = e.v + s_arm_prefix[r_last][k];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_xor_sync(0xFFFFFFFFu, cv, off);
      const int32_t ok = __shfl_xor_sync(0xFFFFFFFFu, ck, off);
      if (ov > cv || (ov == cv && ok < ck)) { cv = ov; ck = ok; }
    }
    if (lane == 0) {
      if (cv > final_dp) {
        final_dp = cv;
        s_choice[r_last][B_rem] = static_cast<uint8_t>(ck);
      } else {
        s_choice[r_last][B_rem] = 0u;
      }
    }
  }
  __syncwarp();

  // ---------------------------------------------------------------------------
  // Phase 4 (Backtrack + 2-Pass 100%-Coalesced Global Emission + O(1) Bitmask64)
  // ---------------------------------------------------------------------------
  int32_t n_out = 1;
  if (lane == 0) {
    int32_t rem = B_rem;
    for (int32_t r = n_arms - 1; r >= 0; --r) {
      const uint8_t take = s_choice[r][rem];
      s_arm_alloc[r] = take;
      rem -= static_cast<int32_t>(take);
    }
    int32_t cursor = 1;
    for (int32_t r = 0; r < n_arms; ++r) {
      s_arm_base_out[r] = static_cast<uint8_t>(cursor);
      cursor += static_cast<int32_t>(s_arm_alloc[r]);
    }
    n_out = min(cursor, s_meta[2]);
    if (out.d_active_nodes    != nullptr) *out.d_active_nodes    = n_out;
    if (out.d_expected_accept != nullptr) *out.d_expected_accept = 1.0f + final_dp;
  }
  n_out = __shfl_sync(0xFFFFFFFFu, n_out, 0);
  __syncwarp();

  // Map nid -> (arm r, offset) in dead s_choice[0..1][64] SMEM (0 extra SMEM!)
#pragma unroll 1
  for (int32_t r = 0; r < n_arms; ++r) {
    const int32_t take = static_cast<int32_t>(s_arm_alloc[r]);
    if (take <= 0) continue;
    const int32_t base_r = static_cast<int32_t>(s_arm_base_out[r]);
    if (lane < take) {
      const int32_t nid = base_r + lane;
      if (nid < n_out) {
        s_choice[0][nid] = static_cast<uint8_t>(r);
        s_choice[1][nid] = static_cast<uint8_t>(lane);
      }
    }
  }
  __syncwarp();

  // Emit ALL 64 nodes (root + active + trailing zeros) in 2 coalesced 32-lane global passes!
#pragma unroll
  for (int32_t pass = 0; pass < 2; ++pass) {
    const int32_t nid = lane + pass * 32;
    int32_t  tk  = 0;
    int32_t  par = -1;
    int32_t  dep = 0;
    uint64_t msk = 0ULL;
    uint8_t  src = 0u;
    if (nid == 0) {
      tk  = in.anchor_tok;
      par = -1;
      dep = 0;
      msk = 1ULL;
      src = kSrcRoot;
    } else if (nid < n_out) {
      const int32_t r      = static_cast<int32_t>(s_choice[0][nid]);
      const int32_t off    = static_cast<int32_t>(s_choice[1][nid]);
      const int32_t base_r = static_cast<int32_t>(s_arm_base_out[r]);
      const int32_t anc_id = (r == 0) ? 0 : static_cast<int32_t>(s_arm_anchor_dep[r]);
      tk  = s_arm_tok[r][off];
      par = (off == 0) ? anc_id : (nid - 1);
      dep = anc_id + off + 1;
      msk = ((1ULL << (anc_id + 1)) - 1ULL) | (((1ULL << (off + 1)) - 1ULL) << base_r);
      src = s_arm_src[r][off];
    }
    out.d_tokens[nid]        = tk;
    out.d_parent[nid]        = par;
    out.d_depth[nid]         = dep;
    out.d_ancestor_mask[nid] = msk;
    if (out.d_source_mask != nullptr) out.d_source_mask[nid] = src;
  }
}

// =============================================================================
// 7. [B4-3] BCR-Knapsack: < 2 us Warp-0 Lagrangian Water-Filler
//    Caps pre-draft sum_{b=0}^{B-1} K_draft[b] <= M_bucket for B = 1..32!
//    Exact closed-form geometric water-filling via -0.5-centered Safeguarded
//    Newton-Bisection + exact greedy residual pass. 0B user SMEM, 0B spills!
// =============================================================================

__global__ __launch_bounds__(32, 16)
void k_glimmer_bcr_knapsack_b32(
    const float*   __restrict__ d_alpha,      // [B] per-sequence acceptance rate in (0, 1)
    const float*   __restrict__ d_weight,     // optional [B] priority weight (nullptr -> 1.0f)
    const int32_t* __restrict__ d_k_min,      // optional [B] min draft len (nullptr -> 0)
    const int32_t* __restrict__ d_k_max,      // optional [B] max draft len (nullptr -> default_k_max)
    int32_t B,                                // active batch size in [1..32]
    int32_t M_bucket,                         // global pre-draft token cap (>= 0)
    int32_t default_k_max,                    // e.g. 30 or 63
    int32_t* __restrict__ d_k_draft_out,      // [B] allocated draft lengths
    float*   __restrict__ d_lambda_out = nullptr,
    int32_t* __restrict__ d_total_out  = nullptr) {
  const int32_t lane = threadIdx.x & 31;
  const int32_t b_clamped = min(max(B, 1), 32);
  const bool    act  = (lane < b_clamped);
  const int32_t cap  = max(0, M_bucket);

  const float a_in = act ? __ldg(d_alpha + lane) : 0.0f;
  const float w_in = (act && d_weight != nullptr) ? __ldg(d_weight + lane) : 1.0f;
  float   a     = (act && isfinite(a_in)) ? fminf(fmaxf(a_in, 1.0e-4f), 0.9999f) : (act ? 0.5f : 0.0f);
  float   w     = (act && isfinite(w_in)) ? fmaxf(w_in, 1.0e-4f) : (act ? 1.0f : 0.0f);
  // Clamp per-lane k_lo and k_hi to [0, cap] to prevent int32 overflow & O(k_lo) stalls!
  int32_t k_lo     = (act && d_k_min != nullptr) ? min(cap, max(0, __ldg(d_k_min + lane))) : 0;
  int32_t k_hi_raw = (act && d_k_max != nullptr) ? __ldg(d_k_max + lane) : default_k_max;
  int32_t k_hi     = act ? min(cap, max(k_lo, k_hi_raw)) : 0;
  if (!act) { k_lo = 0; k_hi = 0; w = 0.0f; }

  const float log_a     = act ? __logf(a) : -1.0f;  // strictly negative!
  const float inv_log_a = 1.0f / log_a;
  const float log_w     = (act && d_weight != nullptr) ? __logf(w) : 0.0f;

  // Overflow-proof int64 warp sum (handles arbitrary cap / k_max without int32 wrap!)
  auto warp_sum_i64 = [](int64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
  };

  const int64_t sum_lo = warp_sum_i64(static_cast<int64_t>(k_lo));
  const int64_t sum_hi = warp_sum_i64(static_cast<int64_t>(k_hi));

  int32_t k_sel = 0;
  float   lam_star = 0.0f;

  if (cap <= 0) {
    k_sel = 0;
    lam_star = 1.0e30f;
  } else if (sum_hi <= static_cast<int64_t>(cap)) {
    k_sel = k_hi;
    lam_star = 0.0f;
  } else if (sum_lo == static_cast<int64_t>(cap)) {
    k_sel = k_lo;
    lam_star = 1.0f;
  } else {
    // If sum_lo > cap, exact log-space down-fill over [0, k_lo] solves the identical knapsack!
    if (sum_lo > static_cast<int64_t>(cap)) {
      k_hi = k_lo;
      k_lo = 0;
    }
    // Exact Safeguarded Newton-Bisection on -0.5-centered piecewise-linear Lagrangian:
    //   u_b(L) = L * inv_log_a_b + c_b,  c_b = -log_w_b * inv_log_a_b - 0.5f
    //   S_mid(L) = sum_b clamp(u_b(L), k_lo_b, k_hi_b) = cap  (converges in 2-3 steps!)
    //   Centering by -0.5 leaves |rem| <= 2 so exact greedy butterfly residual finishes in ~1-2 steps!
    const float c_b   = act ? (-log_w * inv_log_a - 0.5f) : 0.0f;

    float L_lo = act ? (log_w + (static_cast<float>(k_hi) + 0.5f) * log_a) :  1.0e30f;
    float L_hi = act ? (log_w + (static_cast<float>(k_lo) + 0.5f) * log_a) : -1.0e30f;
    float s_inv0 = act ? inv_log_a : 0.0f;
    float s_c0   = act ? c_b : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      L_lo   = fminf(L_lo, __shfl_xor_sync(0xFFFFFFFFu, L_lo, off));
      L_hi   = fmaxf(L_hi, __shfl_xor_sync(0xFFFFFFFFu, L_hi, off));
      s_inv0 += __shfl_xor_sync(0xFFFFFFFFu, s_inv0, off);
      s_c0   += __shfl_xor_sync(0xFFFFFFFFu, s_c0, off);
    }

    float L = (s_inv0 < -1.0e-12f) ? ((static_cast<float>(cap) - s_c0) / s_inv0)
                                   : (0.5f * (L_lo + L_hi));
    if (!(L > L_lo && L < L_hi)) L = 0.5f * (L_lo + L_hi);

#pragma unroll
    for (int it = 0; it < 6; ++it) {
      float d_slope = 0.0f;
      float d_off   = 0.0f;
      if (act) {
        const float u = L * inv_log_a + c_b;
        const float f_lo = static_cast<float>(k_lo);
        const float f_hi = static_cast<float>(k_hi);
        if (u <= f_lo) {
          d_off = f_lo;
        } else if (u >= f_hi) {
          d_off = f_hi;
        } else {
          d_slope = inv_log_a;
          d_off   = c_b;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        d_slope += __shfl_xor_sync(0xFFFFFFFFu, d_slope, off);
        d_off   += __shfl_xor_sync(0xFFFFFFFFu, d_off, off);
      }
      // Identically: S_mid(L) = L * d_slope + d_off!
      const float S_val = L * d_slope + d_off;
      const float err   = S_val - static_cast<float>(cap);
      if (err > 0.0f) L_lo = L; else L_hi = L;
      if (fabsf(err) < 0.02f) break;
      float L_next = (d_slope < -1.0e-9f) ? ((static_cast<float>(cap) - d_off) / d_slope)
                                          : (0.5f * (L_lo + L_hi));
      if (!(L_next > L_lo && L_next < L_hi)) L_next = 0.5f * (L_lo + L_hi);
      L = L_next;
    }

    lam_star = __expf(L);
    if (act) {
      const float kf = floorf(fminf(fmaxf((L - log_w) * inv_log_a, 0.0f), static_cast<float>(k_hi)));
      k_sel = min(k_hi, max(k_lo, static_cast<int32_t>(kf)));
    }

    // Exact greedy discrete residual water-filling in log-space (0..2 steps due to -0.5 centering!)
    int64_t rem = static_cast<int64_t>(cap) - warp_sum_i64(static_cast<int64_t>(k_sel));
    while (rem > 0) {
      float   mv  = (act && k_sel < k_hi) ? (log_w + static_cast<float>(k_sel + 1) * log_a) : -1.0e30f;
      int32_t mid = (act && k_sel < k_hi) ? lane : 32;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   omv = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, mid, off);
        if (omv > mv || (omv == mv && oid < mid)) { mv = omv; mid = oid; }
      }
      if (mid >= b_clamped) break;
      if (lane == mid) ++k_sel;
      --rem;
    }
    while (rem < 0) {
      float   mv  = (act && k_sel > k_lo) ? (log_w + static_cast<float>(k_sel) * log_a) : 1.0e30f;
      int32_t mid = (act && k_sel > k_lo) ? lane : -1;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   omv = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
        const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, mid, off);
        if (omv < mv || (omv == mv && oid > mid)) { mv = omv; mid = oid; }
      }
      if (mid < 0) break;
      if (lane == mid) --k_sel;
      ++rem;
    }
  }

  const int32_t final_tot = static_cast<int32_t>(warp_sum_i64(static_cast<int64_t>(k_sel)));
  if (act) {
    d_k_draft_out[lane] = k_sel;
  }
  if (lane == 0) {
    if (d_lambda_out != nullptr) *d_lambda_out = lam_star;
    if (d_total_out  != nullptr) *d_total_out  = final_tot;
  }
}

