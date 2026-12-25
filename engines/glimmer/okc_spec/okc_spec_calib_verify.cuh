// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_okc_spec.cuh (inside namespace glimmer_okc).
// =============================================================================
// 1. Exact Sampled Copy Draft Verifier (T > 0, Point-Mass q(x_k)=1, 0.0 KL)
// =============================================================================

// Single-CTA (B=1) or batched (B=gridDim.x) warp-parallel exact rejection
// sampling verifier for GPU N-Gram / SAM copy drafts. Zero host sync!
__global__ __launch_bounds__(256, 2)
void k_verify_sampled_copy_draft(
    const float*   __restrict__ target_logits,   // [B, max_k + 1, V]
    const int32_t* __restrict__ draft_toks,      // [B, max_k]
    const int32_t* __restrict__ d_draft_len,     // [B] optional (nullptr -> max_k)
    int32_t                     max_k,           // <= 15
    int32_t                     vocab_size,      // V
    float                       temperature,     // T > 0
    int32_t                     top_k,           // <= 0 or >= V: disabled
    float                       top_p,           // <= 0 or >= 1: disabled
    const float*   __restrict__ d_uniforms,      // [B, max_k + 1]
    int32_t*       __restrict__ d_out_toks,      // [B, max_k + 1]
    int32_t*       __restrict__ d_n_accepted,    // [B]
    int32_t*       __restrict__ d_bonus_tok,     // [B]
    float                       min_p = 0.0f     // <= 0: disabled
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];

  const int32_t b     = static_cast<int32_t>(blockIdx.x);
  const int     tid   = threadIdx.x;
  const int32_t kp1   = max_k + 1;
  const double  inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);

  int32_t k_eff = max_k;
  if (d_draft_len != nullptr) {
    k_eff = __ldg(d_draft_len + b);
    if (k_eff < 0) k_eff = 0;
    if (k_eff > max_k) k_eff = max_k;
  }

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * max_k;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  int32_t n_acc = 0;
  int32_t bonus = 0;
  bool rejected = false;

  for (int32_t k = 0; k < k_eff; ++k) {
    const float* row = b_logits + static_cast<size_t>(k) * vocab_size;
    const okc_detail::RowSoftmaxInfo info = okc_detail::cta_compute_row_softmax(
        row, vocab_size, inv_t, top_k, top_p, s_f64, s_u32, min_p);

    const int32_t xk = __ldg(b_draft + k);
    double p_xk = 0.0;
    if (xk >= 0 && xk < vocab_size && info.Z > 0.0) {
      const float lx = __ldg(row + xk);
      if (okc_detail::float_to_ord_u32(lx) >= info.tau_key) {
        p_xk = exp((static_cast<double>(lx) - info.row_max) * inv_t) / info.Z;
      }
    }
    const double uk = static_cast<double>(__ldg(b_unif + k));

    if (uk < p_xk) {
      if (tid == 0) b_out[k] = xk;
      n_acc = k + 1;
    } else {
      // First reject at step k: resample EXACTLY from p_res(v) = p(v)/(1 - p(x_k)), v != x_k
      const double u_final = static_cast<double>(__ldg(b_unif + max_k));
      bonus = okc_detail::cta_sample_softmax_exclude(
          row, vocab_size, inv_t, info, xk, u_final, s_f64, s_u32);
      rejected = true;
      break;
    }
  }

  if (!rejected) {
    // All k_eff draft tokens accepted: sample bonus token at position k_eff from p_target
    const float* row_bonus = b_logits + static_cast<size_t>(k_eff) * vocab_size;
    const okc_detail::RowSoftmaxInfo info = okc_detail::cta_compute_row_softmax(
        row_bonus, vocab_size, inv_t, top_k, top_p, s_f64, s_u32, min_p);
    const double u_final = static_cast<double>(__ldg(b_unif + max_k));
    bonus = okc_detail::cta_sample_softmax_exclude(
        row_bonus, vocab_size, inv_t, info, -1, u_final, s_f64, s_u32);
  }

  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

inline cudaError_t launch_verify_sampled_copy_draft(
    const float*   target_logits,
    const int32_t* draft_toks,
    const int32_t* d_draft_len,
    int32_t        max_k,
    int32_t        vocab_size,
    float          temperature,
    int32_t        top_k,
    float          top_p,
    const float*   d_uniforms,
    int32_t*       d_out_toks,
    int32_t*       d_n_accepted,
    int32_t*       d_bonus_tok,
    int32_t        batch_size = 1,
    cudaStream_t   stream     = 0,
    float          min_p      = 0.0f) {
  if (batch_size <= 0) return cudaSuccess;
  k_verify_sampled_copy_draft<<<static_cast<uint32_t>(batch_size), 256, 0, stream>>>(
      target_logits, draft_toks, d_draft_len, max_k, vocab_size,
      temperature, top_k, top_p, d_uniforms, d_out_toks, d_n_accepted, d_bonus_tok, min_p);
  return cudaGetLastError();
}

// =============================================================================
// 2. Online Per-Depth DFlash-2 Proposal Calibrator & Exact Sampled Block Verify
// =============================================================================

struct GlimmerProposalCalibView {
  float* d_tau_depth   = nullptr;  // [15] proposal temp multiplier, init 1.0f, clamped [tau_min, tau_max]
  float* d_ema_exp_acc = nullptr;  // [15] EMA of expected acceptance prob sum_c min(p, q)
  float* d_ema_obs_acc = nullptr;  // [15] EMA of observed acceptance indicator
  float* d_ema_grad    = nullptr;  // [15] accumulated exact acceptance gradient dA / d(log tau)
  float* d_obs_count   = nullptr;  // [15] observation counter per depth
  float  tau_min       = kDefaultTauMin;
  float  tau_max       = kDefaultTauMax;
  float  ema_alpha     = 0.05f;
  float  lr            = 0.18f;
  float  weight_decay  = 0.002f;
  float  min_samples   = 8.0f;
};

__global__ __launch_bounds__(32)
void k_reset_proposal_calib(GlimmerProposalCalibView v) {
  const int d = threadIdx.x;
  if (d < kMaxDraftK) {
    if (v.d_tau_depth)   v.d_tau_depth[d]   = 1.0f;
    if (v.d_ema_exp_acc) v.d_ema_exp_acc[d] = 0.5f;
    if (v.d_ema_obs_acc) v.d_ema_obs_acc[d] = 0.5f;
    if (v.d_ema_grad)    v.d_ema_grad[d]    = 0.0f;
    if (v.d_obs_count)   v.d_obs_count[d]   = 0.0f;
  }
}

struct GlimmerProposalCalib {
  GlimmerProposalCalibView view{};

  cudaError_t allocate(cudaStream_t stream = 0) {
    free_buffers();
    cudaError_t ce = cudaMalloc(&view.d_tau_depth,   kMaxDraftK * sizeof(float));
    if (ce != cudaSuccess) return ce;
    ce = cudaMalloc(&view.d_ema_exp_acc, kMaxDraftK * sizeof(float));
    if (ce != cudaSuccess) { free_buffers(); return ce; }
    ce = cudaMalloc(&view.d_ema_obs_acc, kMaxDraftK * sizeof(float));
    if (ce != cudaSuccess) { free_buffers(); return ce; }
    ce = cudaMalloc(&view.d_ema_grad,    kMaxDraftK * sizeof(float));
    if (ce != cudaSuccess) { free_buffers(); return ce; }
    ce = cudaMalloc(&view.d_obs_count,   kMaxDraftK * sizeof(float));
    if (ce != cudaSuccess) { free_buffers(); return ce; }
    return reset(stream);
  }

  cudaError_t reset(cudaStream_t stream = 0) const {
    if (!view.d_tau_depth) return cudaErrorInvalidValue;
    k_reset_proposal_calib<<<1, 32, 0, stream>>>(view);
    return cudaGetLastError();
  }

  void free_buffers() noexcept {
    if (view.d_tau_depth)   { cudaFree(view.d_tau_depth);   view.d_tau_depth   = nullptr; }
    if (view.d_ema_exp_acc) { cudaFree(view.d_ema_exp_acc); view.d_ema_exp_acc = nullptr; }
    if (view.d_ema_obs_acc) { cudaFree(view.d_ema_obs_acc); view.d_ema_obs_acc = nullptr; }
    if (view.d_ema_grad)    { cudaFree(view.d_ema_grad);    view.d_ema_grad    = nullptr; }
    if (view.d_obs_count)   { cudaFree(view.d_obs_count);   view.d_obs_count   = nullptr; }
  }
};

namespace okc_detail {

__device__ __forceinline__ void apply_calib_update_one_depth(
    const GlimmerProposalCalibView& cv,
    int32_t d,
    float   exp_acc_mean,
    float   obs_acc_mean,
    float   grad_sum,
    float   cnt_sum) noexcept {
  if (cnt_sum <= 0.0f || d < 0 || d >= kMaxDraftK || cv.d_tau_depth == nullptr) return;
  const float a = cv.ema_alpha;
  if (cv.d_ema_exp_acc) {
    cv.d_ema_exp_acc[d] = (1.0f - a) * cv.d_ema_exp_acc[d] + a * exp_acc_mean;
  }
  if (cv.d_ema_obs_acc) {
    cv.d_ema_obs_acc[d] = (1.0f - a) * cv.d_ema_obs_acc[d] + a * obs_acc_mean;
  }
  const float new_g = (cv.d_ema_grad  ? cv.d_ema_grad[d]  : 0.0f) + grad_sum;
  const float new_c = (cv.d_obs_count ? cv.d_obs_count[d] : 0.0f) + cnt_sum;
  if (new_c >= cv.min_samples) {
    float g_avg = new_g / new_c;
    if (!(g_avg == g_avg)) g_avg = 0.0f;
    g_avg = fminf(fmaxf(g_avg, -1.5f), 1.5f);
    const float tau_old = fminf(fmaxf(cv.d_tau_depth[d], cv.tau_min), cv.tau_max);
    float log_tau = logf(tau_old);
    log_tau = log_tau + cv.lr * g_avg - cv.weight_decay * log_tau;
    float tau_new = expf(log_tau);
    if (!(tau_new == tau_new)) tau_new = 1.0f;
    tau_new = fminf(fmaxf(tau_new, cv.tau_min), cv.tau_max);
    cv.d_tau_depth[d] = tau_new;
    if (cv.d_ema_grad)  cv.d_ema_grad[d]  = 0.0f;
    if (cv.d_obs_count) cv.d_obs_count[d] = 0.0f;
  } else {
    if (cv.d_ema_grad)  cv.d_ema_grad[d]  = new_g;
    if (cv.d_obs_count) cv.d_obs_count[d] = new_c;
  }
}

}  // namespace okc_detail

// Online per-depth calibrator update kernel (zero host sync, deterministic reduce,
// 1 warp per depth d=0..K-1, CUDA-Graph safe).
__global__ __launch_bounds__(32)
void k_update_proposal_calib(
    GlimmerProposalCalibView    calib,
    const float*   __restrict__ d_step_exp_acc,  // [B, K]
    const float*   __restrict__ d_step_obs_acc,  // [B, K]
    const float*   __restrict__ d_step_grad,     // [B, K] exact dA/d(log tau) (optional: nullptr -> uses obs-exp fallback)
    const uint8_t* __restrict__ d_step_valid,    // [B, K] 1 if depth d reached & non-point-mass
    int32_t                     batch_size,
    int32_t                     K) {
  const int32_t d = static_cast<int32_t>(blockIdx.x);
  if (d >= K || d >= kMaxDraftK) return;
  const int lane = threadIdx.x & 31;

  double sum_exp = 0.0, sum_obs = 0.0, sum_g = 0.0, sum_c = 0.0;
  for (int32_t b = lane; b < batch_size; b += 32) {
    const size_t idx = static_cast<size_t>(b) * K + d;
    if (d_step_valid == nullptr || __ldg(d_step_valid + idx) != 0u) {
      const float ea = (d_step_exp_acc != nullptr) ? __ldg(d_step_exp_acc + idx) : 0.0f;
      const float oa = (d_step_obs_acc != nullptr) ? __ldg(d_step_obs_acc + idx) : 0.0f;
      const float g  = (d_step_grad != nullptr)    ? __ldg(d_step_grad + idx)    : (ea - oa);
      if (g == g && g > -10.0f && g < 10.0f) {
        sum_exp += static_cast<double>(ea);
        sum_obs += static_cast<double>(oa);
        sum_g   += static_cast<double>(g);
        sum_c   += 1.0;
      }
    }
  }
  sum_exp = okc_detail::warp_sum_f64(sum_exp);
  sum_obs = okc_detail::warp_sum_f64(sum_obs);
  sum_g   = okc_detail::warp_sum_f64(sum_g);
  sum_c   = okc_detail::warp_sum_f64(sum_c);

  if (lane == 0 && sum_c > 0.0) {
    okc_detail::apply_calib_update_one_depth(
        calib, d,
        static_cast<float>(sum_exp / sum_c),
        static_cast<float>(sum_obs / sum_c),
        static_cast<float>(sum_g),
        static_cast<float>(sum_c));
  }
}

// Helper: sample calibrated DFlash-2 proposal q_d = softmax(scores / (T * tau_d))
// and emit exact (d_draft_toks, d_q_rows) for exact block verification.
// Grid: dim3(B, K), Block: 32 (1 warp per (batch, depth)).
__global__ __launch_bounds__(32)
void k_sample_calibrated_dflash_proposal(
    const int32_t* __restrict__ d_cand_ids,    // [B, K, K_Q]
    const float*   __restrict__ d_cand_scores, // [B, K, K_Q]
    const float*   __restrict__ d_tau_depth,   // [K] (nullptr -> 1.0f)
    const float*   __restrict__ d_u_draft,     // [B, K] uniform in [0, 1)
    int32_t                     K,
    int32_t                     K_Q,           // <= 16
    float                       temperature,
    int32_t*       __restrict__ d_draft_toks,  // [B, K]
    float*         __restrict__ d_q_rows       // [B, K, K_Q]
) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(blockIdx.y);
  const int lane  = threadIdx.x & 31;
  if (d >= K) return;

  const size_t row_off = (static_cast<size_t>(b) * K + d) * K_Q;
  const float tau = (d_tau_depth != nullptr) ? __ldg(d_tau_depth + d) : 1.0f;
  const float eff_t = fmaxf(temperature * fmaxf(tau, 0.05f), 1.0e-7f);
  const float inv_et = 1.0f / eff_t;

  const bool active = (lane < K_Q);
  const int32_t cid = active ? __ldg(d_cand_ids + row_off + lane) : -1;
  const bool valid  = active && (cid >= 0);
  const float sc    = valid ? (__ldg(d_cand_scores + row_off + lane) * inv_et) : -FLT_MAX;

  const float max_s = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f32(sc), 0);
  const double e    = valid ? exp(static_cast<double>(sc - max_s)) : 0.0;
  const double z    = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_sum_f64(e), 0);
  const float q     = (valid && z > 0.0) ? static_cast<float>(e / z) : 0.0f;

  if (active && d_q_rows != nullptr) {
    d_q_rows[row_off + lane] = q;
  }

  const double cdf = okc_detail::warp_incl_scan_f64(static_cast<double>(q), lane);
  const double u   = static_cast<double>(__ldg(d_u_draft + static_cast<size_t>(b) * K + d));
  const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, valid && (cdf > u));
  const uint32_t val_mask = __ballot_sync(0xFFFFFFFFu, valid);
  int pick = 0;
  if (hit_mask != 0u) {
    pick = __ffs(hit_mask) - 1;
  } else if (val_mask != 0u) {
    pick = 31 - __clz(val_mask);
  }
  const int32_t chosen = __shfl_sync(0xFFFFFFFFu, cid, pick);
  if (lane == 0 && d_draft_toks != nullptr) {
    d_draft_toks[static_cast<size_t>(b) * K + d] = chosen;
  }
}

// Exact Sampled DFlash-2 Block Verifier (arXiv:2403.10444 Alg 2 or token-wise).
// Uses the exact calibrated proposal q_d from which each draft_toks[d] was drawn,
// guaranteeing 0.0 KL exact target distribution + optional zero-host-sync online calib!
__global__ __launch_bounds__(256, 4)
void k_verify_sampled_dflash_block(
    const float*             __restrict__ target_logits,    // [B, K + 1, V]
    const int32_t*           __restrict__ draft_toks,       // [B, K]
    const int32_t*           __restrict__ cand_ids,         // [B, K, K_Q]
    const float*             __restrict__ q_rows,           // [B, K, K_Q]
    int32_t                               K,                // <= 15
    int32_t                               K_Q,              // <= 16
    int32_t                               vocab_size,       // V
    float                                 temperature,      // T > 0
    int32_t                               top_k,
    float                                 top_p,
    const float*             __restrict__ d_uniforms,       // [B, K + 1]
    int32_t                               use_block_verify, // 1 = Alg 2 block verify, 0 = token-wise
    int32_t*                 __restrict__ d_out_toks,       // [B, K + 1]
    int32_t*                 __restrict__ d_n_accepted,     // [B]
    int32_t*                 __restrict__ d_bonus_tok,      // [B]
    GlimmerProposalCalibView              inline_calib,     // applied inline iff gridDim.x==1 && d_tau_depth!=nullptr
    float*                   __restrict__ d_step_exp_acc,   // optional [B, K]
    float*                   __restrict__ d_step_obs_acc,   // optional [B, K]
    float*                   __restrict__ d_step_grad,      // optional [B, K]
    uint8_t*                 __restrict__ d_step_valid,     // optional [B, K]
    float                                 min_p = 0.0f      // <= 0: disabled
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ double   s_row_max[kTreeNodes];
  __shared__ double   s_row_z[kTreeNodes];
  __shared__ uint32_t s_row_tau[kTreeNodes];
  __shared__ int32_t  s_row_arg[kTreeNodes];
  __shared__ int32_t  s_qids[kMaxDraftK][kMaxCands];
  __shared__ double   s_qprobs[kMaxDraftK][kMaxCands];
  __shared__ double   s_pcand[kMaxDraftK][kMaxCands];
  __shared__ int32_t  s_nq[kMaxDraftK];
  __shared__ double   s_pdraft[kMaxDraftK];
  __shared__ double   s_qdraft[kMaxDraftK];
  __shared__ double   s_pi[kTreeNodes];
  __shared__ int32_t  s_nacc_res;
  __shared__ double   s_scale_res;

  const int32_t b     = static_cast<int32_t>(blockIdx.x);
  const int     tid   = threadIdx.x;
  const int32_t kp1   = K + 1;
  const double  inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * K;
  const int32_t* b_cids   = cand_ids      + static_cast<size_t>(b) * K * K_Q;
  const float*   b_qrows  = q_rows        + static_cast<size_t>(b) * K * K_Q;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  // Step 1: Deduplicate sparse proposal q_d[0..K_Q-1] per depth d (by thread 0 in SMEM, tiny K*K_Q<=240)
  if (tid == 0) {
    for (int32_t d = 0; d < K; ++d) {
      int32_t nq = 0;
      const int32_t xd = b_draft[d];
      double qx = 0.0;
      for (int32_t c = 0; c < K_Q; ++c) {
        const int32_t cid = b_cids[d * K_Q + c];
        const double  qc  = static_cast<double>(b_qrows[d * K_Q + c]);
        if (cid < 0 || cid >= vocab_size || !(qc > 0.0)) continue;
        if (cid == xd) qx += qc;
        int32_t found = -1;
        for (int32_t j = 0; j < nq; ++j) {
          if (s_qids[d][j] == cid) { found = j; break; }
        }
        if (found >= 0) {
          s_qprobs[d][found] += qc;
        } else if (nq < kMaxCands) {
          s_qids[d][nq]   = cid;
          s_qprobs[d][nq] = qc;
          ++nq;
        }
      }
      s_nq[d]     = nq;
      s_qdraft[d] = qx;
    }
  }
  __syncthreads();

  // Step 2: Compute target softmax stats + gather P_d on sparse support q_d and draft token x_d
  const int32_t eval_rows = K;
  for (int32_t d = 0; d < eval_rows; ++d) {
    const float* row = b_logits + static_cast<size_t>(d) * vocab_size;
    const okc_detail::RowSoftmaxInfo info = okc_detail::cta_compute_row_softmax(
        row, vocab_size, inv_t, top_k, top_p, s_f64, s_u32, min_p);
    if (tid == 0) {
      s_row_max[d] = info.row_max;
      s_row_z[d]   = info.Z;
      s_row_tau[d] = info.tau_key;
      s_row_arg[d] = info.argmax_v;
      const double inv_z = (info.Z > 0.0) ? (1.0 / info.Z) : 0.0;

      const int32_t xd = b_draft[d];
      double px = 0.0;
      if (xd >= 0 && xd < vocab_size && info.Z > 0.0) {
        const float lx = row[xd];
        if (okc_detail::float_to_ord_u32(lx) >= info.tau_key) {
          px = exp((static_cast<double>(lx) - info.row_max) * inv_t) * inv_z;
        }
      }
      s_pdraft[d] = px;

      const int32_t nq = s_nq[d];
      for (int32_t j = 0; j < nq; ++j) {
        const int32_t cid = s_qids[d][j];
        double pc = 0.0;
        const float lc = row[cid];
        if (okc_detail::float_to_ord_u32(lc) >= info.tau_key) {
          pc = exp((static_cast<double>(lc) - info.row_max) * inv_t) * inv_z;
        }
        s_pcand[d][j] = pc;
      }
    }
    __syncthreads();
  }

  // Step 3: Decide exact n_accepted and residual scale (Block Verify Alg 2 or Token-Wise)
  if (tid == 0) {
    int32_t n_acc = 0;
    double  scale = 1.0;

    if (use_block_verify) {
      s_pi[0] = 1.0;
      for (int32_t s = 1; s <= K; ++s) {
        const double qx = s_qdraft[s - 1];
        const double px = s_pdraft[s - 1];
        if (qx > 0.0 && qx <= 1.0001) {
          const double r = s_pi[s - 1] * px / qx;
          s_pi[s] = (r < 1.0) ? r : 1.0;
        } else {
          s_pi[s] = 0.0;
        }
      }
      bool chosen = false;
      for (int32_t s = K; s >= 1; --s) {
        const double pp = s_pi[s];
        double acc_prob = pp;
        if (s < K && pp > 0.0 && pp < 1.0) {
          // Exact residual mass over FULL vocab:
          // h_s = pp * (1 - sum_{c in supp(q_s)} P_s(c)) + sum_{c in supp(q_s)} max(pp*P_s(c) - q_s(c), 0)
          const int32_t nq = s_nq[s];
          double sum_p_supp = 0.0;
          double sum_pos_in = 0.0;
          for (int32_t j = 0; j < nq; ++j) {
            const double pc = s_pcand[s][j];
            sum_p_supp += pc;
            const double diff = pp * pc - s_qprobs[s][j];
            if (diff > 0.0) sum_pos_in += diff;
          }
          const double out_mass = (1.0 - sum_p_supp > 0.0) ? (1.0 - sum_p_supp) : 0.0;
          const double hs = pp * out_mass + sum_pos_in;
          const double denom = hs + (1.0 - pp);
          acc_prob = (denom > 0.0) ? (hs / denom) : pp;
        }
        const double u = static_cast<double>(b_unif[s - 1]);
        if (!chosen && u < acc_prob) {
          n_acc  = s;
          scale  = pp;
          chosen = true;
          break;
        }
      }
    } else {
      for (int32_t s = 0; s < K; ++s) {
        const double qx = s_qdraft[s];
        const double px = s_pdraft[s];
        const double u  = static_cast<double>(b_unif[s]);
        if (qx > 0.0 && u * qx < px) {
          n_acc = s + 1;
        } else {
          break;
        }
      }
      scale = 1.0;
    }

    for (int32_t i = 0; i < n_acc; ++i) {
      b_out[i] = b_draft[i];
    }
    s_nacc_res  = n_acc;
    s_scale_res = scale;

    // Online calibration telemetry & gradient dA / d(log tau_d) for reached depths d <= min(n_acc, K-1)
    for (int32_t d = 0; d < K; ++d) {
      const size_t oidx = static_cast<size_t>(b) * K + d;
      const int32_t nq  = s_nq[d];
      bool valid_obs = (d <= n_acc) && (nq > 1);
      float exp_acc = 0.0f;
      float obs_acc = (d < n_acc) ? 1.0f : 0.0f;
      float grad_d  = 0.0f;
      if (valid_obs) {
        double ea = 0.0;
        double eq_logq = 0.0;
        int32_t pos_cnt = 0;
        for (int32_t j = 0; j < nq; ++j) {
          const double qc = s_qprobs[d][j];
          const double pc = s_pcand[d][j];
          ea += (pc < qc) ? pc : qc;
          if (qc > 1.0e-7) {
            eq_logq += qc * log(qc);
            ++pos_cnt;
          }
        }
        if (pos_cnt <= 1) {
          valid_obs = false;
        } else {
          double under_q_logq = 0.0;
          double under_q      = 0.0;
          for (int32_t j = 0; j < nq; ++j) {
            const double qc = s_qprobs[d][j];
            const double pc = s_pcand[d][j];
            if (qc > 1.0e-7 && qc < pc) {
              under_q_logq += qc * log(qc);
              under_q      += qc;
            }
          }
          // Exact dA / d(log tau_d) = - dA / d(log alpha_d) = sum_{q<p} q * (E_q[log q] - log q)
          const double g = under_q * eq_logq - under_q_logq;
          if (g == g && g > -10.0 && g < 10.0) {
            exp_acc = static_cast<float>(ea);
            grad_d  = static_cast<float>(g);
          } else {
            valid_obs = false;
          }
        }
      }
      if (d_step_exp_acc) d_step_exp_acc[oidx] = exp_acc;
      if (d_step_obs_acc) d_step_obs_acc[oidx] = obs_acc;
      if (d_step_grad)    d_step_grad[oidx]    = grad_d;
      if (d_step_valid)   d_step_valid[oidx]   = valid_obs ? 1u : 0u;

      if (gridDim.x == 1 && inline_calib.d_tau_depth != nullptr && valid_obs) {
        okc_detail::apply_calib_update_one_depth(inline_calib, d, exp_acc, obs_acc, grad_d, 1.0f);
      }
    }
  }
  __syncthreads();

  // Step 4: Exact bonus / residual draw at position t = n_acc
  const int32_t n_acc = s_nacc_res;
  const double  scale = s_scale_res;
  const double  u_fin = static_cast<double>(__ldg(b_unif + K));
  int32_t bonus = 0;

  if (n_acc == K) {
    const float* row_k = b_logits + static_cast<size_t>(K) * vocab_size;
    const okc_detail::RowSoftmaxInfo info = okc_detail::cta_compute_row_softmax(
        row_k, vocab_size, inv_t, top_k, top_p, s_f64, s_u32, min_p);
    bonus = okc_detail::cta_sample_softmax_exclude(
        row_k, vocab_size, inv_t, info, -1, u_fin, s_f64, s_u32);
  } else {
    okc_detail::RowSoftmaxInfo info;
    info.row_max  = s_row_max[n_acc];
    info.Z        = s_row_z[n_acc];
    info.tau_key  = s_row_tau[n_acc];
    info.argmax_v = s_row_arg[n_acc];
    const float* row_t = b_logits + static_cast<size_t>(n_acc) * vocab_size;
    bonus = okc_detail::cta_sample_residual_sparse_q(
        row_t, vocab_size, inv_t, info, scale,
        s_qids[n_acc], s_qprobs[n_acc], s_nq[n_acc], u_fin, s_f64, s_u32);
  }

  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

