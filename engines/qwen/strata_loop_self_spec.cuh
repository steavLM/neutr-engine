// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_loop_self_spec.cuh — Strictly Lossless Looped-Transformer Self-Speculation
//                             with 28L/44L Half-Verify (Zero-Recompute L0..27)
//
// Exploits the exact architectural invariant of NTLP v1 looped transformers:
//   Prelude [0, core_start) + Core Pass-0 [core_start, core_end) (28 layers on Qwen4-35B)
//   use 100% frozen stock weights and Pass-0 KV/QSA/GDN state across T=1, T=2, and T=3.
//
// Supports two 100% strictly lossless execution modes (selected by STRATA_LOOP_SELF_SPEC):
//   Mode 1 (Cascaded DFlash2 -> T=1 -> Half-Verify):
//     T=1 accelerated by DFlash2-v3 (+ W2 96K + StairCut + Online SAM) drafts N tokens,
//     populating L0..27 KV/QSA/GDN + (anchor, s_0). Confidence-gated early stop via
//     top1-top2 logit margin halts drafting on uncertain decision forks, then T_target
//     runs a single CUDA-graphed Half-Verify pass (Core p=1..T-1 + Coda L28..39 ONLY:
//     28L for T=2 [1.90x cheaper], 44L for T=3 [1.58x cheaper]).
//   Mode 2 (Pure Zero-External-Drafter Self-Spec: T=1 AR -> Half-Verify):
//     Zero DFlash2 / zero external draft weights. T=1 AR M=1 steps capture (anchor, s_0)
//     and stop immediately when logit margin < tau (never feeding uncertain tokens into
//     L0..27), then T_target Half-Verifies the entire block in one 28L/44L pass.
//   Mode 3 (Cascaded T >= 3 only):
//     Routes T >= 3 through Cascaded Half-Verify while keeping T=2 on direct SpecDevLoop.
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <unordered_map>
#include <vector>

#ifdef STRATA_GPU

namespace strata {

static constexpr int32_t kHvMaxK = 16;
static constexpr int32_t kHvQsaBlkSave = 8;

// Vectorized 16B copy of Pass-0 GDN S for a single slot across linear layer range [lin_beg, lin_end).
// Reads d_b_gdn_S_buf_idx[slot] directly on device so ping-pong double-buffering can never desync!
__global__ void k_hv_stash_restore_gdn_S_slot(
    __nv_bfloat16* __restrict__ d_gdn_S,
    __nv_bfloat16* __restrict__ d_gdn_S_bak,
    const int32_t* __restrict__ d_buf_idx,
    __nv_bfloat16* __restrict__ d_base_buf,
    int32_t slot_id,
    size_t seq_stride,
    size_t layer_elems,
    int32_t lin_beg,
    int32_t lin_end,
    int32_t is_restore) {
  const int32_t li = lin_beg + static_cast<int32_t>(blockIdx.y);
  if (li >= lin_end) return;
  const int32_t cur_b = (d_buf_idx != nullptr && d_gdn_S_bak != nullptr) ? (d_buf_idx[slot_id] & 1) : 0;
  __nv_bfloat16* slot_layer =
      ((cur_b == 0) ? d_gdn_S : d_gdn_S_bak) + static_cast<size_t>(slot_id) * seq_stride +
      static_cast<size_t>(li) * layer_elems;
  __nv_bfloat16* base_layer = d_base_buf + static_cast<size_t>(li) * layer_elems;
  const size_t n_vec = layer_elems >> 3;  // 8 bf16 = 16 bytes (uint4)
  uint4* dst = reinterpret_cast<uint4*>(is_restore ? slot_layer : base_layer);
  const uint4* src = reinterpret_cast<const uint4*>(is_restore ? base_layer : slot_layer);
  const size_t idx0 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx0; i < n_vec; i += stride) {
    dst[i] = src[i];
  }
}

// Copy m_acc rows from src_a / src_s (layout [S_in, hc_dim], handling optional StairCut alt branch!)
// into contiguous rows dst_a / dst_s + dst_off * hc_dim.
__global__ void k_hv_copy_anchor_s0_rows(
    const float* __restrict__ src_a,
    const float* __restrict__ src_s,
    float* __restrict__ dst_a,
    float* __restrict__ dst_s,
    int32_t dst_off,
    int32_t m_acc,
    int32_t hc_dim,
    int32_t tree_alt_won,
    int32_t tree_alt_start) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  if (r >= m_acc) return;
  const int32_t src_row = (tree_alt_won && r > 0) ? (tree_alt_start + r - 1) : r;
  const int32_t dst_row = dst_off + r;
  if (dst_row < 0 || dst_row >= kHvMaxK) return;
  const int32_t n_vec = hc_dim >> 2;  // 4 floats = 16 bytes
  const float4* sa = reinterpret_cast<const float4*>(src_a + static_cast<size_t>(src_row) * hc_dim);
  const float4* ss = reinterpret_cast<const float4*>(src_s + static_cast<size_t>(src_row) * hc_dim);
  float4* da = reinterpret_cast<float4*>(dst_a + static_cast<size_t>(dst_row) * hc_dim);
  float4* ds = reinterpret_cast<float4*>(dst_s + static_cast<size_t>(dst_row) * hc_dim);
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += static_cast<int32_t>(gridDim.x) * blockDim.x) {
    da[i] = sa[i];
    ds[i] = ss[i];
  }
}

// Wave 3C: Restore QSA 16-entry raw_k ring for L0..core_end-1 to exact `pos0 + m_commit`
// Keeps newly committed entries (pos0 + j) & 15 for 0 <= j < m_commit (untouched by N <= 16 drafting),
// and restores every other ring slot from the exact pos0 base stash (protecting partial-block wrap-around!).
__global__ __launch_bounds__(128)
void k_hv_merge_qsa_raw_slot(
    __half* __restrict__ d_b_qsa_raw_k,
    const __half* __restrict__ d_qsa_raw_base,
    int32_t slot_id, int32_t qsa_n_full, int32_t full_end,
    int32_t pos0, int32_t m_commit) {
  const int32_t r  = static_cast<int32_t>(blockIdx.x);  // 0..15
  const int32_t fi = static_cast<int32_t>(blockIdx.y);  // 0..full_end-1
  const int32_t d  = static_cast<int32_t>(threadIdx.x); // 0..127
  if (r >= 16 || fi >= full_end || d >= 128) return;
  const int32_t dist = (r - (pos0 & 15)) & 15;
  if (dist < m_commit) return;  // exact committed token's raw_k already in place!
  const size_t s_off = ((static_cast<size_t>(slot_id) * qsa_n_full + fi) * 16 + r) * 128 + d;
  const size_t b_off = (static_cast<size_t>(fi) * 16 + r) * 128 + d;
  d_b_qsa_raw_k[s_off] = d_qsa_raw_base[b_off];
}

// =============================================================================
// Wave-B Idea #5 & #1: Zero-Host-Sync On-Device Conditional T=1+DFlash2 Drafting
//                      + Fork-Only LoopCD-Hidden Blending Kernel
// =============================================================================
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
struct HvDraftCondCtl {
  int32_t slot_id;
  int32_t cur_tok;
  int32_t pos0;
  int32_t draft_k;       // fixed K=7 -> S=8
  int32_t S;             // 8
  int32_t k_cap;         // <= kHvMaxK (16)
  int32_t max_subs;      // <= 5
  int32_t max_context;
  int32_t ignore_eos;
  int32_t stop_on_think_close;
  int32_t stop_on_fork_only;  // 0=Half-Verify Cascaded, 1=Ponder-on-Fork!
  int32_t n_eos;
  int32_t eos[kDevLoopMaxEos];
  float   p_min;
  float   tau_margin;
  float   tau_fed;
  float   tau_next_hard;

  // Dynamic GPU-updated outputs
  int32_t N;
  int32_t subs_done;
  int32_t cur_k_eff;
  int32_t cur_pos0;
  int32_t cur_dst_off;
  int32_t cur_m1;
  int32_t fork_idx;       // -1 if no fork hit, else first index in [0..N-1] with margin < tau_margin
  int32_t last_tok;
  int32_t final_pos;
  float   min_margin;
  int32_t x_fed[kHvMaxK];
  int32_t y_pred[kHvMaxK];
  float   y_margin[kHvMaxK];

  // Rolling PLE history [0]=most recent prior forwarded token
  int32_t ple_hist_len;
  int32_t ple_hist[8];
};

__global__ __launch_bounds__(32)
void k_hv_cond_seed(
    HvDraftCondCtl* __restrict__ ctl,
    int32_t* __restrict__ eng_b_slot_ids,
    int32_t* __restrict__ df2_b_slot_ids,
    int32_t* __restrict__ df2_b_anchor_tok,
    int32_t* __restrict__ df2_b_pos0,
    float*   __restrict__ df2_b_p_min,
    cudaGraphConditionalHandle h_loop) {
  if (threadIdx.x != 0) return;
  eng_b_slot_ids[0]   = ctl->slot_id;
  df2_b_slot_ids[0]   = ctl->slot_id;
  df2_b_anchor_tok[0] = ctl->cur_tok;
  df2_b_pos0[0]       = ctl->pos0;
  df2_b_p_min[0]      = ctl->p_min;
  ctl->N              = 0;
  ctl->subs_done      = 0;
  ctl->cur_k_eff      = 0;
  ctl->cur_pos0       = ctl->pos0;
  ctl->cur_dst_off    = 0;
  ctl->cur_m1         = 0;
  ctl->fork_idx       = -1;
  ctl->last_tok       = ctl->cur_tok;
  ctl->final_pos      = ctl->pos0;
  ctl->min_margin     = 100.0f;
  const bool go = (ctl->k_cap >= 2 && ctl->max_subs > 0 && (ctl->pos0 + ctl->S + 2 < ctl->max_context));
  cudaGraphSetConditional(h_loop, go ? 1u : 0u);
}

__global__ __launch_bounds__(32)
void k_hv_cond_prep_t1(
    HvDraftCondCtl* __restrict__ ctl,
    const int32_t*  __restrict__ df2_b_anchor_tok,
    const int32_t*  __restrict__ df2_b_pos0,
    const int32_t*  __restrict__ df2_b_drafts_out,
    const int32_t*  __restrict__ df2_b_n_valid,
    int32_t*        __restrict__ eng_b_pos,
    int32_t*        __restrict__ eng_step_toks,
    int32_t*        __restrict__ eng_ver_row_draft_tok) {
  if (threadIdx.x != 0) return;
  const int32_t K = ctl->draft_k;
  const int32_t S = ctl->S;
  const int32_t rem_k = ctl->k_cap - ctl->N;
  const int32_t anchor = df2_b_anchor_tok[0];
  const int32_t pos = df2_b_pos0[0];
  int32_t nv = df2_b_n_valid[0];
  if (nv < 0) nv = 0;
  if (nv > K) nv = K;
  if (nv > rem_k - 1) nv = (rem_k > 1) ? (rem_k - 1) : 0;

  eng_b_pos[0] = pos;
  eng_step_toks[0] = anchor;
  for (int32_t j = 0; j < S; ++j) eng_ver_row_draft_tok[j] = -1;
  for (int32_t j = 0; j < K; ++j) {
    const int32_t dt = (j < nv) ? df2_b_drafts_out[j] : anchor;
    eng_step_toks[1 + j] = dt;
    if (j < nv) eng_ver_row_draft_tok[j] = dt;
  }
  ctl->cur_k_eff = nv;
  ctl->cur_pos0  = pos;
}

__global__ __launch_bounds__(512)
void k_hv_cond_ple_lookup(
    const int32_t*        __restrict__ d_step_toks,
    const HvDraftCondCtl* __restrict__ ctl,
    const DevLoopPleCfg*  __restrict__ pcfg,
    const uint8_t*        __restrict__ d_ple_table,
    float*                __restrict__ d_ple_emb) {
  const int s_tok = static_cast<int>(blockIdx.x);
  if (s_tok >= ctl->S) return;
  __shared__ uint64_t s_rows[32];
  const int n_heads = pcfg->n_heads;
  const int hd = pcfg->head_dim;
  const int ple_dim = n_heads * hd;

  if (threadIdx.x == 0) {
    const int n_gram = pcfg->ngram_size;
    const int per_gram = pcfg->heads_per_ngram;
    const int64_t eos = static_cast<int64_t>(pcfg->eos_token_id);
    int64_t ctx[8];
    ctx[0] = static_cast<int64_t>(d_step_toks[s_tok]);
    bool cut = false;
    const int hlen = ctl->ple_hist_len;
    for (int d = 1; d < n_gram; ++d) {
      int32_t prev_t = -1;
      if (!cut) {
        if (d <= s_tok) prev_t = d_step_toks[s_tok - d];
        else {
          const int h_idx = d - s_tok - 1;
          prev_t = (h_idx < hlen) ? ctl->ple_hist[h_idx] : -1;
        }
      }
      cut = cut || (prev_t < 0) || (prev_t == eos);
      ctx[d] = cut ? eos : static_cast<int64_t>(prev_t);
    }
    for (int n = 2; n <= n_gram; ++n) {
      uint64_t mixed = static_cast<uint64_t>(ctx[0]) * pcfg->multipliers[0];
      for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * pcfg->multipliers[j];
      const int base = (n - 2) * per_gram;
      for (int g = 0; g < per_gram; ++g) {
        const int h_i = base + g;
        s_rows[h_i] = (mixed % static_cast<uint64_t>(pcfg->head_vocab_sizes[h_i])) +
                      static_cast<uint64_t>(pcfg->head_offsets[h_i]);
      }
    }
  }
  __syncthreads();

  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int n_warps = blockDim.x >> 5;
  const int32_t qtype = pcfg->qtype;
  const size_t row_bytes = static_cast<size_t>(pcfg->row_bytes);
  float* dst_tok = d_ple_emb + static_cast<size_t>(s_tok) * ple_dim;
  for (int h_i = wid; h_i < n_heads; h_i += n_warps) {
    const uint8_t* row = d_ple_table + static_cast<size_t>(s_rows[h_i]) * row_bytes;
    float* dst = dst_tok + h_i * hd;
    dl_dequant_row(qtype, row, dst, hd, lane, 32);
  }
}

__global__ __launch_bounds__(32)
void k_hv_cond_commit_t1(
    HvDraftCondCtl* __restrict__ ctl,
    const int32_t*  __restrict__ eng_step_toks,
    const int32_t*  __restrict__ eng_ver_accepted,
    const int32_t*  __restrict__ eng_ver_corr_tok,
    const float*    __restrict__ eng_flm_margin,
    int32_t*        __restrict__ eng_b_m_acc,
    int32_t*        __restrict__ df2_b_anchor_tok,
    int32_t*        __restrict__ df2_b_pos0,
    int32_t*        __restrict__ df2_b_inj_src_idx,
    int32_t*        __restrict__ df2_b_inj_slot_id,
    int32_t*        __restrict__ df2_b_inj_pos,
    int32_t                      inj_pad,
    cudaGraphConditionalHandle h_loop) {
  if (threadIdx.x != 0) return;

  const int32_t sid   = ctl->slot_id;
  const int32_t pos0  = ctl->cur_pos0;
  const int32_t k_eff = ctl->cur_k_eff;
  const int32_t S     = ctl->S;
  const int32_t rem_k = ctl->k_cap - ctl->N;

  __shared__ int32_t emitted[16];
  int32_t m1 = 1;
  bool all_acc = true;
  for (int32_t j = 0; j < k_eff; ++j) {
    if (eng_ver_accepted[j] != 0) {
      emitted[j] = eng_step_toks[1 + j];
    } else {
      emitted[j] = eng_ver_corr_tok[j];
      m1 = j + 1;
      all_acc = false;
      break;
    }
  }
  if (all_acc) {
    emitted[k_eff] = eng_ver_corr_tok[k_eff];
    m1 = k_eff + 1;
  }
  if (m1 > rem_k) m1 = rem_k;
  if (m1 < 1) m1 = 1;

  const int32_t base_N = ctl->N;
  if (base_N < 0 || base_N >= kHvMaxK) {
    cudaGraphSetConditional(h_loop, 0u);
    return;
  }
  if (base_N + m1 > kHvMaxK) m1 = kHvMaxK - base_N;
  bool stop_draft = false;
  for (int32_t r = 0; r < m1; ++r) {
    const int32_t dst_i = base_N + r;
    const int32_t fed_t = eng_step_toks[r];
    const int32_t prd_t = emitted[r];
    const float   mr    = (eng_flm_margin != nullptr) ? eng_flm_margin[r] : 100.0f;
    ctl->x_fed[dst_i]    = fed_t;
    ctl->y_pred[dst_i]   = prd_t;
    ctl->y_margin[dst_i] = mr;
    if (mr < ctl->min_margin) ctl->min_margin = mr;
    if ((!ctl->ignore_eos && sdl_is_eos_arr(ctl->eos, ctl->n_eos, prd_t)) ||
        (ctl->stop_on_think_close && prd_t == 248069)) {
      stop_draft = true;
      // Truncate immediately on EOS / </think> so tokens past stop are NOT forwarded!
      m1 = r + 1;
      break;
    }
    if (ctl->stop_on_fork_only) {
      if (ctl->fork_idx < 0 && mr < ctl->tau_margin) {
        ctl->fork_idx = dst_i;
        stop_draft = true;
        // Stop feeding tokens past the fork right away!
        m1 = r + 1;
        break;
      }
    }
  }

  if (!ctl->stop_on_fork_only && !stop_draft) {
    for (int32_t r = 0; r < m1; ++r) {
      const float mr = ctl->y_margin[base_N + r];
      if (r < m1 - 1 && mr < ctl->tau_fed) {
        stop_draft = true;
        m1 = r + 1;
        break;
      }
      if (r == m1 - 1 && (mr < ctl->tau_next_hard || (base_N + m1 >= 4 && mr < ctl->tau_margin))) {
        stop_draft = true;
      }
    }
  }

  // Advance rolling PLE history by the m1 forwarded tokens
  for (int32_t r = 0; r < m1; ++r) {
    const int32_t fwd_tok = eng_step_toks[r];
    for (int k = 7; k >= 1; --k) ctl->ple_hist[k] = ctl->ple_hist[k - 1];
    ctl->ple_hist[0] = fwd_tok;
    if (ctl->ple_hist_len < 8) ctl->ple_hist_len += 1;
  }

  const int32_t new_N = base_N + m1;

  ctl->cur_dst_off = base_N;
  ctl->cur_m1      = m1;
  ctl->N           = new_N;
  ctl->subs_done  += 1;

  const int32_t next_tok = emitted[m1 - 1];
  const int32_t next_pos = pos0 + m1;
  ctl->last_tok  = next_tok;
  ctl->final_pos = next_pos;

  eng_b_m_acc[0] = m1;
  const int32_t pad_lim = (inj_pad > S) ? inj_pad : S;
  for (int32_t j = 0; j < pad_lim; ++j) {
    if (j < m1) {
      df2_b_inj_src_idx[j] = j;
      df2_b_inj_slot_id[j] = sid;
      df2_b_inj_pos[j]     = pos0 + j;
    } else {
      df2_b_inj_src_idx[j] = 0;
      df2_b_inj_slot_id[j] = -1;
      df2_b_inj_pos[j]     = 0;
    }
  }
  df2_b_anchor_tok[0] = next_tok;
  df2_b_pos0[0]       = next_pos;

  const int32_t rem_after = ctl->k_cap - new_N;
  const bool tail_stop = (!ctl->stop_on_fork_only)
      ? ((rem_after <= 1 && new_N > 0) || (new_N >= 4 && rem_after < 4))
      : (rem_after <= 1);
  const bool more = (!stop_draft && !tail_stop && new_N < ctl->k_cap &&
                     ctl->subs_done < ctl->max_subs && (next_pos + S + 2 < ctl->max_context));
  cudaGraphSetConditional(h_loop, more ? 1u : 0u);
}

// Device-driven copy of cur_m1 rows from (loop_pack.d_anchor, d_s_prev) -> (d_anchor[cur_dst_off..], d_s0[cur_dst_off..])
__global__ __launch_bounds__(256)
void k_hv_copy_anchor_s0_rows_cond(
    const HvDraftCondCtl* __restrict__ ctl,
    const float* __restrict__ src_a,
    const float* __restrict__ src_s,
    float* __restrict__ dst_a,
    float* __restrict__ dst_s,
    int32_t hc_dim) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t m1 = ctl->cur_m1;
  if (r >= m1) return;
  const int32_t dst_row = ctl->cur_dst_off + r;
  if (dst_row < 0 || dst_row >= kHvMaxK) return;
  const int32_t n_vec = hc_dim >> 2;
  const float4* sa = reinterpret_cast<const float4*>(src_a + static_cast<size_t>(r) * hc_dim);
  const float4* ss = reinterpret_cast<const float4*>(src_s + static_cast<size_t>(r) * hc_dim);
  float4* da = reinterpret_cast<float4*>(dst_a + static_cast<size_t>(dst_row) * hc_dim);
  float4* ds = reinterpret_cast<float4*>(dst_s + static_cast<size_t>(dst_row) * hc_dim);
  for (int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
       i += static_cast<int32_t>(gridDim.x) * blockDim.x) {
    da[i] = sa[i];
    ds[i] = ss[i];
  }
}
#endif  // __CUDACC__ && !STRATA_HIP_AMD && CUDART_VERSION >= 12040

// Fork-Only RMS-matched LoopCD-Hidden amplification:
// Identical per-stream RMS-preserving formula to k_loop_cd_hidden_per_stream, applied ONLY to the uncertain fork row!
// Grid: (hc_count), Block: (256).
__global__ __launch_bounds__(256)
void k_hv_apply_fork_loopcd(
    float*       __restrict__ res_row,
    const float* __restrict__ ref_row,
    int32_t H,
    float eps,
    float omega) {
  if (omega == 0.0f) return;
  const int32_t s = static_cast<int32_t>(blockIdx.x);
  const size_t base = static_cast<size_t>(s) * H;
  float ss_m = 0.0f;
  float ss_e = 0.0f;
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < H; c += 256) {
    const float mf = res_row[base + c];
    const float rf = __ldg(ref_row + base + c);
    const float ex = mf + omega * (mf - rf);
    ss_m += mf * mf;
    ss_e += ex * ex;
  }
  __shared__ float sm_m[8];
  __shared__ float sm_e[8];
  const int lane = threadIdx.x & 31;
  const int wid  = threadIdx.x >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    ss_m += __shfl_down_sync(0xFFFFFFFFu, ss_m, off);
    ss_e += __shfl_down_sync(0xFFFFFFFFu, ss_e, off);
  }
  if (lane == 0) {
    sm_m[wid] = ss_m;
    sm_e[wid] = ss_e;
  }
  __syncthreads();
  if (wid == 0) {
    float tm = (lane < 8) ? sm_m[lane] : 0.0f;
    float te = (lane < 8) ? sm_e[lane] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      tm += __shfl_down_sync(0xFFFFFFFFu, tm, off);
      te += __shfl_down_sync(0xFFFFFFFFu, te, off);
    }
    if (lane == 0) {
      const float inv_H = 1.0f / static_cast<float>(H);
      sm_m[0] = sqrtf(tm * inv_H + eps) * rsqrtf(te * inv_H + eps);
    }
  }
  __syncthreads();
  const float scale = sm_m[0];
  for (int32_t c = static_cast<int32_t>(threadIdx.x); c < H; c += 256) {
    const float mf = res_row[base + c];
    const float rf = __ldg(ref_row + base + c);
    res_row[base + c] = (mf + omega * (mf - rf)) * scale;
  }
}

struct LoopSelfSpecState {
  struct GraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const void* loop_work_ptr = nullptr;
    int32_t loop_scratch_cap = 0;
    int32_t loop_s2_cap = 0;
  };

  bool initialized = false;
  int32_t lin_coda_first = 0;
  int32_t full_coda_first = 0;
  size_t hc_dim = 0;
  size_t gdn_S_layer_elems = 0;
  size_t gdn_conv_layer_elems = 0;
  size_t ple_seq_stride = 0;
  int32_t qsa_n_full = 0;

  float*         d_anchor = nullptr;         // [kHvMaxK, hc_dim]
  float*         d_s0 = nullptr;             // [kHvMaxK, hc_dim]
  __nv_bfloat16* d_gdn_S_base = nullptr;     // [n_linear, gdn_S_layer_elems]
  float*         d_gdn_conv_base = nullptr;  // [n_linear, gdn_conv_layer_elems]
  float*         d_ple_conv_base = nullptr;  // [ple_seq_stride]
  __half*        d_qsa_raw_base = nullptr;   // [qsa_n_full, 16 * 128]
  __half*        d_qsa_blk_base = nullptr;   // [qsa_n_full, kHvQsaBlkSave * 128]
  // Wave 3C: Stashed L0..core_end-1 verify inputs (~22.6 MiB) for ~0.35 ms zero-replay mismatch rollback!
  float*         d_hv_ver_qkv = nullptr;       // [lin_coda_first, kHvMaxK, conv_dim]
  float*         d_hv_ver_qkv_act = nullptr;   // [lin_coda_first, kHvMaxK, conv_dim]
  float*         d_hv_ver_beta = nullptr;      // [lin_coda_first, kHvMaxK, Hv]
  float*         d_hv_ver_alpha = nullptr;     // [lin_coda_first, kHvMaxK, Hv]
  float*         d_hv_ver_ple_normc = nullptr; // [kHvMaxK, hc_dim]

  std::unordered_map<uint64_t, GraphEntry> graphs;

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
  struct DraftCondGraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    const uint8_t* df_lm_ptr = nullptr;
    const float* df2_feat_ptr = nullptr;
    int32_t df2_feat_cap = 0;
    const void* loop_work_ptr = nullptr;
    const void* loop_anchor_ptr = nullptr;
    const void* loop_s_prev_ptr = nullptr;
    int32_t loop_scratch_cap = 0;
    int32_t loop_s2_cap = 0;
  };
  Qwen38Engine* owner_eng = nullptr;
  HvDraftCondCtl* d_draft_ctl = nullptr;
  HvDraftCondCtl* h_draft_ctl = nullptr;
  DevLoopPleCfg* d_ple_cfg = nullptr;
  const uint8_t* d_ple_table = nullptr;
  void* ple_reg_ptr = nullptr;
  std::vector<void*> ple_reg_chunks;
  uint32_t* d_ple_prefault_sink = nullptr;
  bool ple_enabled = false;
  bool ple_registered = false;
  bool draft_cond_ready = false;
  std::unordered_map<uint32_t, DraftCondGraphEntry> draft_cond_graphs;
#endif

  // Live telemetry counters (printable with STRATA_HV_STATS=1)
  int64_t stat_rounds = 0;
  int64_t stat_drafted = 0;
  int64_t stat_committed = 0;
  int64_t stat_replays = 0;
  int64_t stat_fast_replays = 0;
  int64_t stat_full_accepts = 0;
  int64_t pf_rounds = 0;
  int64_t pf_toks = 0;
  int64_t pf_easy_blocks = 0;
  int64_t pf_fork_blocks = 0;
  int64_t pf_fork_changed = 0;

  void clear_graphs() {
    for (auto& kv : graphs) {
      if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
      if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    graphs.clear();
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    for (auto& kv : draft_cond_graphs) {
      if (kv.second.exec)  cudaGraphExecDestroy(kv.second.exec);
      if (kv.second.graph) cudaGraphDestroy(kv.second.graph);
    }
    draft_cond_graphs.clear();
#endif
  }

  void destroy() {
    clear_graphs();
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (ple_reg_ptr) {
      cudaHostUnregister(ple_reg_ptr);
      ple_reg_ptr = nullptr;
    }
    for (void* cp : ple_reg_chunks) (void)cudaHostUnregister(cp);
    ple_reg_chunks.clear();
    ple_registered = false;
    df(d_ple_prefault_sink);
    df(d_draft_ctl);
    if (h_draft_ctl) { cudaFreeHost(h_draft_ctl); h_draft_ctl = nullptr; }
    df(d_ple_cfg);
    d_ple_table = nullptr;
    ple_enabled = false;
    draft_cond_ready = false;
    owner_eng = nullptr;
#endif
    df(d_anchor);
    df(d_s0);
    df(d_gdn_S_base);
    df(d_gdn_conv_base);
    df(d_ple_conv_base);
    df(d_qsa_raw_base);
    df(d_qsa_blk_base);
    df(d_hv_ver_qkv);
    df(d_hv_ver_qkv_act);
    df(d_hv_ver_beta);
    df(d_hv_ver_alpha);
    df(d_hv_ver_ple_normc);
    initialized = false;
  }

  ~LoopSelfSpecState() { destroy(); }

  bool ensure_init(Qwen38Engine* eng) {
    if (initialized) return true;
    if (!eng || !eng->cfg.use_cuda || !eng->loop_pack.loaded || eng->loop_pack.max_passes < 2) return false;
    hc_dim = static_cast<size_t>(eng->cfg.hc_count) * eng->cfg.hidden;
    const size_t conv_dim = static_cast<size_t>(2 * eng->cfg.gdn_key_heads * eng->cfg.gdn_key_dim +
                                                eng->cfg.gdn_value_heads * eng->cfg.gdn_value_dim);
    gdn_conv_layer_elems = conv_dim * static_cast<size_t>(eng->cfg.gdn_conv_kernel - 1);
    gdn_S_layer_elems = static_cast<size_t>(eng->cfg.gdn_value_heads) * eng->cfg.gdn_key_dim * eng->cfg.gdn_value_dim;
    ple_seq_stride = (eng->cfg.ple_layer_id >= 0)
        ? (hc_dim * static_cast<size_t>(eng->cfg.ple_conv_kernel - 1) * eng->cfg.ple_ngram_size)
        : 0;
    qsa_n_full = (eng->qsa_loaded && eng->batch_qsa_enabled && eng->d_b_qsa_raw_k && eng->d_b_qsa_blk_k)
        ? eng->qsa_n_full : 0;

    // Count prefix [0, core_end) linear & full layers dynamically
    lin_coda_first = 0;
    full_coda_first = 0;
    const int32_t ce = eng->loop_pack.core_end;
    for (int32_t il = 0; il < ce && il < eng->cfg.n_layers; ++il) {
      if (eng->layers[static_cast<size_t>(il)].is_full) full_coda_first++;
      else                                              lin_coda_first++;
    }

    auto alloc_ok = [](auto** p, size_t bytes) -> bool {
      if (bytes == 0) { *p = nullptr; return true; }
      return cudaMalloc(p, bytes) == cudaSuccess;
    };
    if (!alloc_ok(&d_anchor,        static_cast<size_t>(kHvMaxK) * hc_dim * sizeof(float)) ||
        !alloc_ok(&d_s0,            static_cast<size_t>(kHvMaxK) * hc_dim * sizeof(float)) ||
        !alloc_ok(&d_gdn_S_base,    static_cast<size_t>(eng->cfg.n_linear) * gdn_S_layer_elems * sizeof(__nv_bfloat16)) ||
        !alloc_ok(&d_gdn_conv_base, static_cast<size_t>(eng->cfg.n_linear) * gdn_conv_layer_elems * sizeof(float)) ||
        !alloc_ok(&d_ple_conv_base, ple_seq_stride * sizeof(float)) ||
        !alloc_ok(&d_qsa_raw_base,  static_cast<size_t>(qsa_n_full) * 16 * 128 * sizeof(__half)) ||
        !alloc_ok(&d_qsa_blk_base,  static_cast<size_t>(qsa_n_full) * kHvQsaBlkSave * 128 * sizeof(__half)) ||
        !alloc_ok(&d_hv_ver_qkv,       static_cast<size_t>(lin_coda_first) * kHvMaxK * conv_dim * sizeof(float)) ||
        !alloc_ok(&d_hv_ver_qkv_act,   static_cast<size_t>(lin_coda_first) * kHvMaxK * conv_dim * sizeof(float)) ||
        !alloc_ok(&d_hv_ver_beta,      static_cast<size_t>(lin_coda_first) * kHvMaxK * static_cast<size_t>(eng->cfg.gdn_value_heads) * sizeof(float)) ||
        !alloc_ok(&d_hv_ver_alpha,     static_cast<size_t>(lin_coda_first) * kHvMaxK * static_cast<size_t>(eng->cfg.gdn_value_heads) * sizeof(float)) ||
        !alloc_ok(&d_hv_ver_ple_normc, (eng->cfg.ple_layer_id >= 0 ? (static_cast<size_t>(kHvMaxK) * hc_dim * sizeof(float)) : 0u))) {
      destroy();
      return false;
    }

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    owner_eng = eng;
    draft_cond_ready = false;
    if (cudaMalloc(&d_draft_ctl, sizeof(HvDraftCondCtl)) == cudaSuccess &&
        cudaMallocHost(&h_draft_ctl, sizeof(HvDraftCondCtl)) == cudaSuccess) {
      bool ple_ok = true;
      if (eng->cfg.ple_layer_id >= 0) {
        if (eng->ple_io_nvme || !eng->ple_host_ptr) {
          ple_ok = false;
        } else {
          DevLoopPleCfg pc{};
          pc.enabled = 1;
          pc.ngram_size = eng->cfg.ple_ngram_size;
          pc.heads_per_ngram = eng->cfg.ple_heads_per_ngram;
          pc.n_heads = eng->cfg.ple_n_heads;
          pc.head_dim = eng->cfg.ple_head_dim;
          pc.eos_token_id = eng->cfg.ple_eos_token_id;
          pc.qtype = eng->ple_qtype;
          pc.row_bytes = eng->ple_row_bytes;
          for (int i = 0; i < 8; ++i) pc.multipliers[i] = eng->cfg.ple_multipliers[i];
          for (int i = 0; i < 32; ++i) {
            pc.head_offsets[i] = eng->cfg.ple_head_offsets[i];
            pc.head_vocab_sizes[i] = eng->cfg.ple_head_vocab_sizes[i];
          }
          if (cudaMalloc(&d_ple_cfg, sizeof(DevLoopPleCfg)) == cudaSuccess &&
              cudaMemcpy(d_ple_cfg, &pc, sizeof(DevLoopPleCfg), cudaMemcpyHostToDevice) == cudaSuccess) {
            const uint8_t* sh_ptr = nullptr;
            size_t sh_sz = 0;
            if (eng->cfg.ple_table.shard_idx >= 0 &&
                static_cast<size_t>(eng->cfg.ple_table.shard_idx) < eng->shards.size()) {
              const auto& sh = eng->shards[static_cast<size_t>(eng->cfg.ple_table.shard_idx)];
              sh_ptr = sh.ptr;
              sh_sz  = sh.size;
            }
            const cudaError_t r = sdl_register_ple_host_pinned(
                eng->ple_host_ptr, static_cast<size_t>(eng->cfg.ple_table.nbytes),
                sh_ptr, sh_sz, eng->stream, /*allow_unpinned_uma=*/false,
                d_ple_table, ple_reg_ptr, ple_reg_chunks, d_ple_prefault_sink);
            if (r == cudaSuccess && d_ple_table != nullptr) {
              ple_registered = (ple_reg_ptr != nullptr || !ple_reg_chunks.empty());
              ple_enabled = true;
            } else {
              ple_ok = false;
            }
          } else {
            ple_ok = false;
          }
        }
      }
      draft_cond_ready = ple_ok;
    }
#endif
    // Pre-allocate loop_pack scratch to kHvMaxK (16) once so T=2/T=3/Ponder NEVER reallocate & flush CUDA graphs mid-request!
    if (eng->loop_pack.scratch_cap_m < kHvMaxK) {
      bool lp_re = false;
      eng->loop_pack.ensure_scratch_cap(kHvMaxK, eng->stream, &lp_re);
      if (lp_re) {
        eng->destroy_loop_graphs();
        clear_graphs();
      }
    }
    initialized = true;
    return true;
  }

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
  DraftCondGraphEntry* get_or_build_draft_cond_graph(
      Qwen38Engine* eng, int32_t K,
      const RawMatrixDesc& df_lm, const int32_t* df_vmap,
      const RawMatrixDesc* rescore_lm) {
    Qwen38Engine& E = *eng;
    const uint32_t key = static_cast<uint32_t>(K);
    const float* cur_df2_feat = E.df2.d_feat_buf;
    const int32_t cur_df2_cap = E.df2.feat_cap;
    const void* cur_lp_work = E.loop_pack.loaded ? E.loop_pack.d_work_buf : nullptr;
    const void* cur_lp_anchor = E.loop_pack.loaded ? E.loop_pack.d_anchor : nullptr;
    const void* cur_lp_s_prev = E.loop_pack.loaded ? E.loop_pack.d_s_prev : nullptr;
    const int32_t cur_lp_cap = E.loop_pack.loaded ? E.loop_pack.scratch_cap_m : 0;
    const int32_t cur_lp_s2_cap = E.loop_pack.loaded ? E.loop_pack.s2_scratch_cap_m : 0;
    auto it = draft_cond_graphs.find(key);
    if (it != draft_cond_graphs.end() && it->second.exec != nullptr &&
        it->second.df_lm_ptr == df_lm.ptr &&
        it->second.df2_feat_ptr == cur_df2_feat &&
        it->second.df2_feat_cap == cur_df2_cap &&
        it->second.loop_work_ptr == cur_lp_work &&
        it->second.loop_anchor_ptr == cur_lp_anchor &&
        it->second.loop_s_prev_ptr == cur_lp_s_prev &&
        it->second.loop_scratch_cap == cur_lp_cap &&
        it->second.loop_s2_cap == cur_lp_s2_cap) {
      return &it->second;
    }
    if (it != draft_cond_graphs.end()) {
      if (it->second.exec)  cudaGraphExecDestroy(it->second.exec);
      if (it->second.graph) cudaGraphDestroy(it->second.graph);
      draft_cond_graphs.erase(it);
    }

    const int32_t S = K + 1;
    const int32_t inj_pad = (S <= 4) ? 4 : 8;
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ex = nullptr;
    cudaGraphConditionalHandle h_loop = 0;
    if (cudaGraphCreate(&g, 0) != cudaSuccess) return nullptr;
    if (cudaGraphConditionalHandleCreate(&h_loop, g, 0, 0) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }

    // Node 1: Seed device scalars & WHILE condition
    HvDraftCondCtl* a_ctl = d_draft_ctl;
    int32_t* a_eb_sid = E.d_b_slot_ids;
    int32_t* a_db_sid = E.df2.d_b_slot_ids;
    int32_t* a_anchor = E.df2.d_b_anchor_tok;
    int32_t* a_pos0   = E.df2.d_b_pos0;
    float*   a_pmin   = E.df2.d_b_p_min;
    cudaGraphConditionalHandle a_h = h_loop;
    void* seed_args[] = {&a_ctl, &a_eb_sid, &a_db_sid, &a_anchor, &a_pos0, &a_pmin, &a_h};
    cudaKernelNodeParams kp{};
    kp.func = reinterpret_cast<void*>(k_hv_cond_seed);
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(32, 1, 1);
    kp.kernelParams = seed_args;
    cudaGraphNode_t n_seed = nullptr;
    if (cudaGraphAddKernelNode(&n_seed, g, nullptr, 0, &kp) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }

    // Node 2: WHILE(h_loop) conditional body
    cudaGraphNodeParams np{};
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h_loop;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t n_while = nullptr;
    if (dl_graph_add_node(&n_while, g, &n_seed, 1, &np) != cudaSuccess) {
      cudaGraphDestroy(g);
      return nullptr;
    }
    cudaGraph_t body = np.conditional.phGraph_out[0];

    CUDA_CHECK(cudaStreamSynchronize(E.stream));
    cudaGraph_t captured = nullptr;
    cudaError_t end_err = cudaSuccess;
    cudaError_t mid_err = cudaSuccess;
    {
      CudaCaptureScopeGuard cap_guard(E.stream);
      if (cudaStreamBeginCaptureToGraph(E.stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaGraphDestroy(g);
        return nullptr;
      }
      cap_guard.active = true;

      // 2a. DFlash2 draft (linear K=7 -> S=8)
      E.df2.enqueue_draft_batch(
          E.cublas, 1, K, E.tok_embd, df_lm, df_vmap,
          E.d_slot_spec_params, nullptr, 0, 0,
          E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream, rescore_lm, /*tree_mode=*/0);

      // 2b. Prep T=1 verify inputs + GPU PLE lookup
      k_hv_cond_prep_t1<<<1, 32, 0, E.stream>>>(
          d_draft_ctl, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_drafts_out, E.df2.d_b_n_valid,
          E.d_b_pos, E.d_step_toks, E.d_ver_row_draft_tok);
      if (ple_enabled) {
        k_hv_cond_ple_lookup<<<static_cast<unsigned>(S), 512, 0, E.stream>>>(
            E.d_step_toks, d_draft_ctl, d_ple_cfg, d_ple_table, E.d_ple_emb);
      }

      // 2c. T=1 forward (loop_half_mode = 1 -> captures L11 anchor & L27 s_0, fused NVFP4 lm_mode = 5 -> writes d_flm_margin!)
      E.enqueue_cuda_forward_batch(
          S, /*lm_mode=*/5, /*save_ver=*/true, false, true, S, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, /*eff_T=*/1, nullptr, /*half_mode=*/1);

      // 2d. Device-side T=1 commit + confidence/fork/EOS/think early-stop + WHILE condition update
      k_hv_cond_commit_t1<<<1, 32, 0, E.stream>>>(
          d_draft_ctl, E.d_step_toks, E.d_ver_accepted, E.d_ver_corr_tok, E.d_flm_margin,
          E.d_b_m_acc, E.df2.d_b_anchor_tok, E.df2.d_b_pos0,
          E.df2.d_b_inj_src_idx, E.df2.d_b_inj_slot_id, E.df2.d_b_inj_pos,
          inj_pad, h_loop);

      // 2e. Device-driven copy of accepted (anchor[0..m1-1], s_0[0..m1-1]) into d_anchor / d_s0
      k_hv_copy_anchor_s0_rows_cond<<<dim3(8, static_cast<unsigned>(S)), 256, 0, E.stream>>>(
          d_draft_ctl, E.loop_pack.d_anchor, E.loop_pack.d_s_prev, d_anchor, d_s0, static_cast<int32_t>(hc_dim));

      // 2f. Device-driven GDN/PLE/KV rollback + ping-pong flip (T=1 Pass-0)
      E.cuda_rollback_batch_seqs(1, S, false, 1, nullptr, nullptr);
      if (E.d_b_gdn_S_buf_idx && E.d_b_gdn_S_bak) {
        k_gdn_flip_accepted_buf_idx<<<1, 64, 0, E.stream>>>(
            E.d_b_gdn_S_buf_idx, E.d_b_slot_ids, E.d_b_m_acc, 1, S, nullptr, nullptr);
      }

      // 2g. Masked DFlash2 KV injection (overlapped pre-proj scatter or standard ragged inject)
      if (E.can_df2_preproj(S, true, true, false)) {
        E.df2.enqueue_scatter_preproj_kv_batch_ragged(
            inj_pad, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      } else {
        E.df2.enqueue_inject_batch_ragged(
            E.cublas, inj_pad, E.cfg.is_neutr, E.d_tbl, E.d_excess, E.d_tail, E.stream);
      }

      end_err = cudaStreamEndCapture(E.stream, &captured);
      cap_guard.active = false;
      mid_err = detail_cap::capture_err_tls();
    }
    if (end_err != cudaSuccess || mid_err != cudaSuccess ||
        cudaGraphInstantiate(&ex, g, 0) != cudaSuccess) {
      if (ex) cudaGraphExecDestroy(ex);
      cudaGraphDestroy(g);
      (void)cudaGetLastError();
      return nullptr;
    }

    auto res = draft_cond_graphs.emplace(
        key, DraftCondGraphEntry{g, ex, df_lm.ptr, cur_df2_feat, cur_df2_cap, cur_lp_work, cur_lp_anchor, cur_lp_s_prev, cur_lp_cap, cur_lp_s2_cap});
    fprintf(stderr, "[STRATA-HV-DEVLOOP] Captured T=1 conditional WHILE draft graph (K=%d, S=%d, inj_pad=%d)\n",
            K, S, inj_pad);
    return &res.first->second;
  }

  // Zero-Host-Sync On-Device T=1+DFlash2 Drafting (up to 5 sub-rounds in ONE GPU conditional WHILE graph!).
  // Returns true on success (populating out_N, x_fed, y_pred, y_margin, out_fork_idx, out_min_margin),
  // or false if ineligible (caller falls back cleanly to host drafting).
  bool draft_t1_on_device(
      Qwen38Engine* eng, int32_t slot_id, int32_t cur_tok, int32_t pos0,
      int32_t k_cap, int32_t draft_k_df2, const SlotSpecParams* sp_in,
      const int32_t* eos_ids, int32_t n_eos, int32_t ignore_eos,
      bool stop_on_think_close, bool stop_on_fork_only, float tau_margin,
      int32_t* out_N, int32_t* x_fed, int32_t* y_pred, float* y_margin,
      int32_t* out_fork_idx, float* out_min_margin) {
    if (!draft_cond_ready || !d_draft_ctl || !h_draft_ctl) return false;
    Qwen38Engine& E = *eng;
    if (k_cap < 2 || draft_k_df2 < 3) return false;
    if (E.lm_head.qtype != GGML_NVFP4 || !E.d_flm_val || !E.d_hc_gate) return false;
    if (!E.d_slot_spec_params || !E.df2.loaded || !E.df2.enabled || !E.df2.d_b_kc) return false;
    if (static_cast<size_t>(slot_id) >= E.df2.slot_kv_len.size() || E.df2.slot_kv_len[slot_id] != pos0) return false;
    if (E.cfg.exec_mode != 0 || !E.cfg.use_cuda_graph || !E.ep_graph_safe()) return false;

    const int32_t K = std::max<int32_t>(3, std::min<int32_t>(7, draft_k_df2));
    const int32_t S = K + 1;
    if (pos0 + S + 2 >= E.cfg.max_context) return false;
    if (!E.df2.ensure_feat_cap(S)) return false;
    if (!E.ensure_slot_kv_mapped(slot_id, pos0 + k_cap + 64)) return false;
    if (S > E.loop_pack.scratch_cap_m) {
      bool lp_re = false;
      E.loop_pack.ensure_scratch_cap(S, E.stream, &lp_re);
      if (lp_re) { E.destroy_loop_graphs(); clear_graphs(); }
    }

    static const bool df2_full_vocab = []() { const char* ev = getenv("STRATA_DF2_FULL_VOCAB"); return (ev && atoi(ev) != 0); }();
    static const bool df2_no_w2      = []() { const char* ev = getenv("STRATA_DF2_NO_W2"); return (ev && atoi(ev) != 0); }();
    const bool use_w2 = (!df2_full_vocab && !df2_no_w2 && E.lm_head_w2_draft.ptr != nullptr && E.lm_head_w2_draft.cols == E.cfg.hidden);
    const bool use_short = (!use_w2 && !df2_full_vocab && E.lm_head_mtp_short.ptr != nullptr && E.d_mtp_draft_vocab_map != nullptr);
    const RawMatrixDesc& full_df_lm = E.lm_head_mtp_nvfp4.ptr ? E.lm_head_mtp_nvfp4 : (E.df2.own_lm_nvfp4.ptr ? E.df2.own_lm_nvfp4 : E.lm_head);
    const RawMatrixDesc& df_lm = use_w2 ? E.lm_head_w2_draft : (use_short ? E.lm_head_mtp_short : full_df_lm);
    const int32_t* df_vmap = use_w2 ? E.d_lm_head_w2_vmap : (use_short ? E.d_mtp_draft_vocab_map : nullptr);

    DraftCondGraphEntry* ge = get_or_build_draft_cond_graph(eng, K, df_lm, df_vmap, use_w2 ? &full_df_lm : nullptr);
    if (!ge || !ge->exec) return false;

    SlotSpecParams sp_t1 = *sp_in;
    sp_t1.temp = 0.0f;
    sp_t1.accept_top_k = 1;
    sp_t1.slot_max_k = 0;
    E.h_slot_spec_params[0] = sp_t1;
    CUDA_CHECK(cudaMemcpyAsync(E.d_slot_spec_params, E.h_slot_spec_params, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, E.stream));

    HvDraftCondCtl c{};
    c.slot_id = slot_id;
    c.cur_tok = cur_tok;
    c.pos0 = pos0;
    c.draft_k = K;
    c.S = S;
    c.k_cap = std::min<int32_t>(k_cap, kHvMaxK);
    c.max_subs = 5;
    c.max_context = E.cfg.max_context;
    c.ignore_eos = ignore_eos ? 1 : 0;
    c.stop_on_think_close = stop_on_think_close ? 1 : 0;
    c.stop_on_fork_only = stop_on_fork_only ? 1 : 0;
    int32_t ne = 0;
    auto push_eos = [&](int32_t t) {
      if (ne >= kDevLoopMaxEos) return;
      for (int32_t i = 0; i < ne; ++i) if (c.eos[i] == t) return;
      c.eos[ne++] = t;
    };
    for (int32_t i = 0; i < n_eos; ++i) push_eos(eos_ids[i]);
    push_eos(248044);
    push_eos(248046);
    c.n_eos = ne;
    c.p_min = (pos0 >= 8192) ? 0.20f : 0.0f;
    c.tau_margin = tau_margin;
    c.tau_fed = 0.90f;
    c.tau_next_hard = 0.75f;

    const auto& hist = E.slot_tok_hists[static_cast<size_t>(slot_id)];
    const int32_t hlen = std::min<int32_t>(static_cast<int32_t>(hist.size()), 8);
    c.ple_hist_len = hlen;
    for (int32_t s = 0; s < hlen; ++s) {
      c.ple_hist[s] = hist[hist.size() - 1 - static_cast<size_t>(s)];
    }
    *h_draft_ctl = c;
    CUDA_CHECK(cudaMemcpyAsync(d_draft_ctl, h_draft_ctl, sizeof(HvDraftCondCtl), cudaMemcpyHostToDevice, E.stream));

    CUDA_CHECK(cudaGraphLaunch(ge->exec, E.stream));
    CUDA_CHECK(cudaMemcpyAsync(h_draft_ctl, d_draft_ctl, sizeof(HvDraftCondCtl), cudaMemcpyDeviceToHost, E.stream));
    CUDA_CHECK(cudaStreamSynchronize(E.stream));
    E.batch_async_tail_pending = false;

    const int32_t n_out = std::max<int32_t>(0, std::min<int32_t>(h_draft_ctl->N, c.k_cap));
    if (n_out <= 0) return false;
    auto& sh = E.slot_tok_hists[static_cast<size_t>(slot_id)];
    for (int32_t j = 0; j < n_out; ++j) {
      x_fed[j] = h_draft_ctl->x_fed[j];
      if (y_pred) y_pred[j] = h_draft_ctl->y_pred[j];
      if (y_margin) y_margin[j] = h_draft_ctl->y_margin[j];
      sh.push_back(h_draft_ctl->x_fed[j]);
    }
    E.df2.slot_kv_len[static_cast<size_t>(slot_id)] = h_draft_ctl->final_pos;
    if (out_N) *out_N = n_out;
    if (out_fork_idx) *out_fork_idx = h_draft_ctl->fork_idx;
    if (out_min_margin) *out_min_margin = h_draft_ctl->min_margin;
    return true;
  }
#endif

  // Stash or restore Pass-0 GDN S + GDN conv + PLE conv + QSA raw/blk for slot_id over [lin_beg, lin_end) / [full_beg, full_end).
  void stash_or_restore_pass0(
      Qwen38Engine* eng, int32_t slot_id, int32_t pos0,
      int32_t lin_beg, int32_t lin_end,
      int32_t full_beg, int32_t full_end,
      bool include_ple, bool is_restore, cudaStream_t stream) {
    const int32_t n_lin = lin_end - lin_beg;
    if (n_lin > 0) {
      const size_t seq_S = static_cast<size_t>(eng->cfg.n_linear) * gdn_S_layer_elems;
      const int blocks_x = 64;
      k_hv_stash_restore_gdn_S_slot<<<dim3(blocks_x, static_cast<unsigned>(n_lin)), 256, 0, stream>>>(
          eng->d_b_gdn_S, eng->d_b_gdn_S_bak, eng->d_b_gdn_S_buf_idx, d_gdn_S_base,
          slot_id, seq_S, gdn_S_layer_elems, lin_beg, lin_end, is_restore ? 1 : 0);

      const size_t seq_c = static_cast<size_t>(eng->cfg.n_linear) * gdn_conv_layer_elems;
      float* slot_c = eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * seq_c +
                      static_cast<size_t>(lin_beg) * gdn_conv_layer_elems;
      float* base_c = d_gdn_conv_base + static_cast<size_t>(lin_beg) * gdn_conv_layer_elems;
      const size_t c_bytes = static_cast<size_t>(n_lin) * gdn_conv_layer_elems * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? slot_c : base_c, is_restore ? base_c : slot_c,
                                 c_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (include_ple && ple_seq_stride > 0 && eng->d_b_ple_conv && d_ple_conv_base) {
      float* slot_p = eng->d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq_stride;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? slot_p : d_ple_conv_base,
                                 is_restore ? d_ple_conv_base : slot_p,
                                 ple_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    if (qsa_n_full > 0 && full_end > full_beg) {
      const int32_t max_blks = eng->cfg.max_context >> 2;
      const int32_t blk0 = std::max<int32_t>(0, pos0 >> 2);
      const int32_t n_blks = std::max<int32_t>(0, std::min<int32_t>(kHvQsaBlkSave, max_blks - blk0));
      const int32_t f_hi = std::min<int32_t>(full_end, qsa_n_full);
      for (int32_t fi = full_beg; fi < f_hi; ++fi) {
        __half* s_raw = eng->d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * qsa_n_full + fi) * 16 * 128;
        __half* b_raw = d_qsa_raw_base + static_cast<size_t>(fi) * 16 * 128;
        CUDA_CHECK(cudaMemcpyAsync(is_restore ? s_raw : b_raw, is_restore ? b_raw : s_raw,
                                   16 * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        if (n_blks > 0) {
          __half* s_blk = eng->d_b_qsa_blk_k + (static_cast<size_t>(slot_id) * qsa_n_full + fi) * max_blks * 128 +
                          static_cast<size_t>(blk0) * 128;
          __half* b_blk = d_qsa_blk_base + static_cast<size_t>(fi) * kHvQsaBlkSave * 128;
          CUDA_CHECK(cudaMemcpyAsync(is_restore ? s_blk : b_blk, is_restore ? b_blk : s_blk,
                                     static_cast<size_t>(n_blks) * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
  }

  // Launch (with CUDA graph cache) enqueue_cuda_forward_batch for loop_half_mode in {1, 2, 3}.
  void launch_forward_graphed(
      Qwen38Engine* eng, int32_t M, int32_t lm_mode, bool save_ver,
      int32_t seqs_S, int32_t eff_T, int32_t half_mode) {
    if (eng->loop_pack.loaded && M > eng->loop_pack.scratch_cap_m) {
      bool lp_re = false;
      eng->loop_pack.ensure_scratch_cap(M, eng->stream, &lp_re);
      if (lp_re) {
        eng->destroy_loop_graphs();
        clear_graphs();
      }
    }
    if (eng->cfg.exec_mode == 0 && eng->cfg.use_cuda_graph && eng->ep_graph_safe()) {
      const uint64_t gkey = (static_cast<uint64_t>(half_mode & 0x7) << 32) |
                            (static_cast<uint64_t>(eff_T & 0x7) << 28) |
                            (static_cast<uint64_t>(lm_mode & 0x7) << 24) |
                            (static_cast<uint64_t>(save_ver ? 1u : 0u) << 23) |
                            (static_cast<uint64_t>(seqs_S & 0xFF) << 12) |
                            static_cast<uint64_t>(M & 0xFFF);
      auto it = graphs.find(gkey);
      const void* cur_lp_ptr = eng->loop_pack.d_anchor;
      const int32_t cur_lp_cap = eng->loop_pack.scratch_cap_m;
      const int32_t cur_s2_cap = eng->loop_pack.s2_scratch_cap_m;
      if (it != graphs.end() &&
          (it->second.loop_work_ptr != cur_lp_ptr ||
           it->second.loop_scratch_cap != cur_lp_cap ||
           it->second.loop_s2_cap != cur_s2_cap)) {
        if (it->second.exec)  cudaGraphExecDestroy(it->second.exec);
        if (it->second.graph) cudaGraphDestroy(it->second.graph);
        graphs.erase(it);
        it = graphs.end();
      }
      if (it == graphs.end()) {
        GraphEntry ge{};
        ge.loop_work_ptr = cur_lp_ptr;
        ge.loop_scratch_cap = cur_lp_cap;
        ge.loop_s2_cap = cur_s2_cap;
        (void)try_capture_and_instantiate_graph(
            eng->stream, &ge.graph, &ge.exec, "hv_self_spec",
            [&]() {
              eng->enqueue_cuda_forward_batch(
                  M, lm_mode, save_ver, false, true, seqs_S, 0, false, 0,
                  nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_T, nullptr, half_mode);
            },
            cudaStreamCaptureModeThreadLocal, false);
        it = graphs.emplace(gkey, ge).first;
      }
      if (it->second.exec != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(it->second.exec, eng->stream));
      } else {
        eng->enqueue_cuda_forward_batch(
            M, lm_mode, save_ver, false, true, seqs_S, 0, false, 0,
            nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_T, nullptr, half_mode);
      }
    } else {
      eng->enqueue_cuda_forward_batch(
          M, lm_mode, save_ver, false, true, seqs_S, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_T, nullptr, half_mode);
    }
  }

  // Roll back ONLY Coda (il >= core_end) Pass-0 + loop_batch_state[0..T-2] to m_commit (< N).
  void rollback_coda_and_extra_passes(
      Qwen38Engine* eng, int32_t slot_id, int32_t pos0, int32_t N, int32_t eff_T) {
    const int Hk = eng->cfg.gdn_key_heads, Hv = eng->cfg.gdn_value_heads;
    const int dk = eng->cfg.gdn_key_dim, dv = eng->cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t ver_stride = static_cast<size_t>(eng->batch_ver_cap);
    const size_t gdn_conv_seq_stride = static_cast<size_t>(eng->cfg.n_linear) * gdn_conv_layer_elems;
    const size_t gdn_S_seq_stride = static_cast<size_t>(eng->cfg.n_linear) * gdn_S_layer_elems;

    // 1. Restore Coda GDN S at pos0 into active cur_b so rollback replays m_commit steps cleanly in-place!
    stash_or_restore_pass0(eng, slot_id, pos0, lin_coda_first, eng->cfg.n_linear,
                           full_coda_first, eng->cfg.n_full, false, true, eng->stream);

    // 2. Roll back Coda GDN conv + GDN S to pos0 + m_commit
    for (int il = eng->loop_pack.core_end; il < eng->cfg.n_layers; ++il) {
      const auto& L = eng->layers[static_cast<size_t>(il)];
      if (L.is_full) continue;
      const size_t si = static_cast<size_t>(L.state_index);
      if (eng->cfg.gdn_conv_kernel == 4) {
        k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, 1), 256, 0, eng->stream>>>(
            eng->d_b_ver_qkv + si * ver_stride * conv_dim, eng->d_b_gdn_conv, eng->d_b_gdn_conv_bak,
            gdn_conv_seq_stride, si * gdn_conv_layer_elems, eng->d_b_slot_ids, eng->d_b_m_acc,
            conv_dim, 1, N, nullptr, 0, 0, nullptr, nullptr);
      } else {
        k_gdn_conv_rollback_batch_seqs<<<dim3((conv_dim + 63) / 64, 1), 64, 0, eng->stream>>>(
            eng->d_b_ver_qkv + si * ver_stride * conv_dim, eng->d_b_gdn_conv, eng->d_b_gdn_conv_bak,
            gdn_conv_seq_stride, si * gdn_conv_layer_elems, eng->d_b_slot_ids, eng->d_b_m_acc,
            conv_dim, eng->cfg.gdn_conv_kernel, 1, N, nullptr);
      }
      if (dk == 128 && dv == 128) {
        k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, 1), 256, 0, eng->stream>>>(
            eng->d_b_ver_qkv_act + si * ver_stride * conv_dim,
            eng->d_b_ver_beta + si * ver_stride * Hv,
            eng->d_b_ver_alpha + si * ver_stride * Hv,
            L.ssm_dt, L.ssm_a, eng->d_b_gdn_S, eng->d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
            eng->d_b_slot_ids, eng->d_b_m_acc, conv_dim, Hk, Hv, 1, N, eng->cfg.is_neutr, eng->d_tbl,
            nullptr, eng->d_b_gdn_S_buf_idx, 0, 0, nullptr, nullptr);
      } else {
        k_gdn_recurrence_rollback_batch_seqs<<<dim3(Hv, dv / 32, 1), 128, 0, eng->stream>>>(
            eng->d_b_ver_qkv_act + si * ver_stride * conv_dim,
            eng->d_b_ver_beta + si * ver_stride * Hv,
            eng->d_b_ver_alpha + si * ver_stride * Hv,
            L.ssm_dt, L.ssm_a, eng->d_b_gdn_S, eng->d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
            eng->d_b_slot_ids, eng->d_b_m_acc, conv_dim, Hk, Hv, dk, dv, 1, N, eng->cfg.is_neutr, eng->d_tbl,
            nullptr, eng->d_b_gdn_S_buf_idx);
      }
    }

    // 3. Roll back extra Core passes loop_batch_state[0..eff_T-2]
    const int32_t n_ep = std::min<int32_t>(eff_T - 1, kMaxLoopExtraPasses);
    const size_t lc_seq_stride = static_cast<size_t>(eng->loop_n_core_lin) * gdn_conv_layer_elems;
    const size_t ls_seq_stride = static_cast<size_t>(eng->loop_n_core_lin) * gdn_S_layer_elems;
    for (int32_t ep = 0; ep < n_ep; ++ep) {
      const auto& lb = eng->loop_batch_state[ep];
      if (!lb.ready || !lb.d_b_gdn_conv_bak || !lb.d_b_gdn_S_bak || !lb.d_b_ver_qkv) continue;
      for (int32_t il = eng->loop_pack.core_start; il < eng->loop_pack.core_end; ++il) {
        const auto& L = eng->layers[static_cast<size_t>(il)];
        if (L.is_full) continue;
        const size_t li = static_cast<size_t>(L.state_index - eng->loop_core_lin_first);
        if (eng->cfg.gdn_conv_kernel == 4) {
          k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, 1), 256, 0, eng->stream>>>(
              lb.d_b_ver_qkv + li * ver_stride * conv_dim, lb.d_b_gdn_conv, lb.d_b_gdn_conv_bak,
              lc_seq_stride, li * gdn_conv_layer_elems, eng->d_b_slot_ids, eng->d_b_m_acc,
              conv_dim, 1, N, nullptr, 0, 0, nullptr, nullptr);
        } else {
          k_gdn_conv_rollback_batch_seqs<<<dim3((conv_dim + 63) / 64, 1), 64, 0, eng->stream>>>(
              lb.d_b_ver_qkv + li * ver_stride * conv_dim, lb.d_b_gdn_conv, lb.d_b_gdn_conv_bak,
              lc_seq_stride, li * gdn_conv_layer_elems, eng->d_b_slot_ids, eng->d_b_m_acc,
              conv_dim, eng->cfg.gdn_conv_kernel, 1, N, nullptr);
        }
        if (dk == 128 && dv == 128) {
          k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, 1), 256, 0, eng->stream>>>(
              lb.d_b_ver_qkv_act + li * ver_stride * conv_dim,
              lb.d_b_ver_beta + li * ver_stride * Hv,
              lb.d_b_ver_alpha + li * ver_stride * Hv,
              L.ssm_dt, L.ssm_a, lb.d_b_gdn_S, lb.d_b_gdn_S_bak, ls_seq_stride, li * gdn_S_layer_elems,
              eng->d_b_slot_ids, eng->d_b_m_acc, conv_dim, Hk, Hv, 1, N, eng->cfg.is_neutr, eng->d_tbl,
              nullptr, nullptr, 0, 0, nullptr, nullptr);
        } else {
          k_gdn_recurrence_rollback_batch_seqs<<<dim3(Hv, dv / 32, 1), 128, 0, eng->stream>>>(
              lb.d_b_ver_qkv_act + li * ver_stride * conv_dim,
              lb.d_b_ver_beta + li * ver_stride * Hv,
              lb.d_b_ver_alpha + li * ver_stride * Hv,
              L.ssm_dt, L.ssm_a, lb.d_b_gdn_S, lb.d_b_gdn_S_bak, ls_seq_stride, li * gdn_S_layer_elems,
              eng->d_b_slot_ids, eng->d_b_m_acc, conv_dim, Hk, Hv, dk, dv, 1, N, eng->cfg.is_neutr, eng->d_tbl,
              nullptr, nullptr);
        }
      }
    }
  }

  // Wave 3C: 100% Bit-Exact Zero-Replay L0..core_end-1 State Rollback from T=1 Stash (~0.35 ms vs ~12 ms half_mode=3!)
  // Replays ONLY GDN conv + GDN S + L1 PLE conv + QSA raw_k ring for m_commit (< N) tokens;
  // L0..27 KV cache & complete QSA blk_k blocks (< (pos0 + m_commit)>>2) are ALREADY bit-exact in place!
  void rollback_prefix_from_stash(
      Qwen38Engine* eng, int32_t slot_id, int32_t pos0, int32_t N, int32_t m_commit) {
    const int Hk = eng->cfg.gdn_key_heads, Hv = eng->cfg.gdn_value_heads;
    const int dk = eng->cfg.gdn_key_dim, dv = eng->cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_conv_seq_stride = static_cast<size_t>(eng->cfg.n_linear) * gdn_conv_layer_elems;
    const size_t gdn_S_seq_stride    = static_cast<size_t>(eng->cfg.n_linear) * gdn_S_layer_elems;

    // 1. Restore L0..core_end-1 GDN S base at pos0 into active cur_b slot buffer (in-place src for v4_s2!)
    if (lin_coda_first > 0) {
      k_hv_stash_restore_gdn_S_slot<<<dim3(64, static_cast<unsigned>(lin_coda_first)), 256, 0, eng->stream>>>(
          eng->d_b_gdn_S, eng->d_b_gdn_S_bak, eng->d_b_gdn_S_buf_idx, d_gdn_S_base,
          slot_id, gdn_S_seq_stride, gdn_S_layer_elems, 0, lin_coda_first, /*is_restore=*/1);
    }

    // 2. Roll back L1 PLE conv state to exact pos0 + m_commit using stashed d_hv_ver_ple_normc + d_ple_conv_base
    if (eng->cfg.ple_layer_id >= 0 && ple_seq_stride > 0 && eng->d_b_ple_conv && d_ple_conv_base && d_hv_ver_ple_normc) {
      k_ple_conv_rollback_batch_seqs<<<dim3((static_cast<int32_t>(hc_dim) + 255) / 256, 1), 256, 0, eng->stream>>>(
          d_hv_ver_ple_normc, eng->d_b_ple_conv, d_ple_conv_base, ple_seq_stride,
          eng->d_b_slot_ids, eng->d_b_m_acc, static_cast<int32_t>(hc_dim),
          eng->cfg.ple_conv_kernel, eng->cfg.ple_ngram_size, 1, N, nullptr,
          0, 0, nullptr, nullptr);
    }

    // 3. Replay m_commit steps of L0..core_end-1 GDN conv + GDN S directly from stashed verify inputs
    for (int il = 0; il < eng->loop_pack.core_end; ++il) {
      const auto& L = eng->layers[static_cast<size_t>(il)];
      if (L.is_full) continue;
      const size_t si = static_cast<size_t>(L.state_index);
      k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, 1), 256, 0, eng->stream>>>(
          d_hv_ver_qkv + si * kHvMaxK * conv_dim, eng->d_b_gdn_conv, d_gdn_conv_base,
          gdn_conv_seq_stride, si * gdn_conv_layer_elems, eng->d_b_slot_ids, eng->d_b_m_acc,
          conv_dim, 1, N, nullptr, 0, 0, nullptr, nullptr);
      k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, 1), 256, 0, eng->stream>>>(
          d_hv_ver_qkv_act + si * kHvMaxK * conv_dim,
          d_hv_ver_beta + si * kHvMaxK * Hv,
          d_hv_ver_alpha + si * kHvMaxK * Hv,
          L.ssm_dt, L.ssm_a, eng->d_b_gdn_S, eng->d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
          eng->d_b_slot_ids, eng->d_b_m_acc, conv_dim, Hk, Hv, 1, N, eng->cfg.is_neutr, eng->d_tbl,
          nullptr, eng->d_b_gdn_S_buf_idx, 0, 0, nullptr, nullptr);
    }

    // 4. Restore QSA 16-entry raw_k ring for L0..core_end-1 (keeps committed [pos0..pos0+m_commit-1], restores rest!)
    if (qsa_n_full > 0 && full_coda_first > 0 && eng->d_b_qsa_raw_k && d_qsa_raw_base) {
      const int32_t f_hi = std::min<int32_t>(full_coda_first, qsa_n_full);
      k_hv_merge_qsa_raw_slot<<<dim3(16u, static_cast<unsigned>(f_hi)), 128, 0, eng->stream>>>(
          eng->d_b_qsa_raw_k, d_qsa_raw_base, slot_id, qsa_n_full, f_hi, pos0, m_commit);
    }
  }

  // Strictly lossless burst runner for B=1 greedy T>=2 (Pure AR or Cascaded DFlash2 -> T=1 -> Half-Verify).
  int32_t run_burst(
      Qwen38Engine* eng,
      int32_t slot_id,
      int32_t cur_tok,
      int32_t pos0,
      int32_t draft_k_df2,
      int32_t max_rounds,
      int32_t token_budget,
      const SlotSpecParams* sp_in,
      const int32_t* eos_ids,
      int32_t n_eos,
      int32_t ignore_eos,
      int32_t block_premature_eos,
      int32_t self_spec_mode,  // 1=Cascaded DF2->T1->HV, 2=Pure AR T1->HV
      int32_t* out_toks,
      int32_t* out_eos_saves) {
    if (!eng || !sp_in || !out_toks || token_budget <= 0 || max_rounds <= 0) return -1;
    if (!eng->cfg.use_cuda || !eng->loop_pack.loaded || !eng->use_batch_nvfp4_kv) return -1;
    if (slot_id < 0 || slot_id >= eng->batch_pool_cap) return -1;
    const int32_t target_T = eng->get_slot_loop_passes(slot_id);
    if (target_T < 2 || (target_T - 1) > kMaxLoopExtraPasses) return -1;
    if (sp_in->temp > 0.0f || sp_in->accept_top_k > 1 || sp_in->grammar_row_base >= 0) return -1;
    if (!eng->d_b_gdn_S_bak || !eng->d_b_ver_qkv || !eng->d_b_m_acc || !eng->d_flm_margin) return -1;
    for (int32_t ep = 0; ep < target_T - 1; ++ep) {
      if (!eng->loop_batch_state[ep].ready) return -1;
    }
    if (!ensure_init(eng)) return -1;
    eng->flush_pending_gdn_slot(slot_id);

    const bool use_cascaded = (self_spec_mode != 2 && eng->df2.loaded && eng->df2.enabled &&
                               eng->df2.batch_cap > 0 && draft_k_df2 >= 2);
    static const int32_t env_hv_k = []() {
      const char* ev = getenv("STRATA_HV_K");
      return (ev && atoi(ev) > 0) ? atoi(ev) : 0;
    }();
    static const float env_hv_tau = []() {
      const char* ev = getenv("STRATA_HV_TAU");
      return (ev && atof(ev) >= 0.0) ? static_cast<float>(atof(ev)) : -1.0f;
    }();
    static const int32_t env_hv_stats = []() {
      const char* ev = getenv("STRATA_HV_STATS");
      return ev ? atoi(ev) : 0;
    }();

    // Calibrated defaults from GB10 empirical p1 & latency sweep (p1 >= 0.80 -> margin >= 1.38 -> ~100% agree!):
    //   Cascaded: T=2 targets K=10, T=3 targets K=12, tau=1.25; Pure AR: K=6 (T=2) / K=8 (T=3), tau=1.35
    const int32_t k_target_default = use_cascaded ? ((target_T >= 3) ? 12 : 10) : ((target_T >= 3) ? 8 : 6);
    const int32_t k_target = std::max<int32_t>(2, std::min<int32_t>(kHvMaxK, (env_hv_k > 0) ? env_hv_k : k_target_default));
    const float tau_margin = (env_hv_tau >= 0.0f) ? env_hv_tau : (use_cascaded ? 1.25f : 1.35f);

    auto is_eos_tok = [&](int32_t t) -> bool {
      if (ignore_eos) return false;
      for (int32_t e = 0; e < n_eos; ++e) {
        if (eos_ids[e] == t) return true;
      }
      return (t == 248044 || t == 248046);
    };
    const bool stop_on_think_close = ((sp_in->think_mask_flags & (kMaskBitBanInThink | 16)) != 0);
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;

    int32_t total_emitted = 0;
    int32_t total_eos_saves = 0;
    int32_t pos = pos0;
    int32_t cur = cur_tok;

    // Ensure slot_loop_passes is ALWAYS restored on exit
    struct LoopTRestore {
      Qwen38Engine* e;
      int32_t sid, orig_T;
      ~LoopTRestore() {
        e->hv_capture_t1_active = false;
        e->set_slot_loop_passes(sid, orig_T);
      }
    } t_guard{eng, slot_id, target_T};

    for (int32_t rd = 0; rd < max_rounds && total_emitted < token_budget; ++rd) {
      const int32_t rem_budget = token_budget - total_emitted;
      const int32_t k_cap = std::min<int32_t>(k_target, std::min<int32_t>(kHvMaxK, rem_budget));
      if (pos + k_cap + 2 >= eng->cfg.max_context) break;
      // Ensure VMM KV & QSA pages are mapped for Pass-0 AND extra Core passes while
      // slot_loop_passes == target_T (before Step 2 drops slot_loop_passes to 1).
      const int32_t need_kv_toks = pos + std::max<int32_t>(kHvMaxK, kHvQsaBlkSave * 4) + 96;
      if (!eng->ensure_slot_kv_mapped(slot_id, need_kv_toks)) break;

      // 1. Stash exact Pass-0 state at `pos` (ALL 30 GDN layers + PLE conv + QSA raw/blk + tok_hist len)
      stash_or_restore_pass0(eng, slot_id, pos, 0, eng->cfg.n_linear, 0, eng->cfg.n_full,
                             true, false, eng->stream);
      const size_t base_hist_len = eng->slot_tok_hists[static_cast<size_t>(slot_id)].size();

      // 2. Draft N tokens on T=1 (loop_half_mode = 1 -> captures L11 anchor & L27 s_0!)
      int32_t x_fed[kHvMaxK]{};
      int32_t N = 0;
      int32_t d_cur = cur;
      int32_t d_pos = pos;
      float min_draft_margin = 100.0f;
      bool used_devloop_draft = false;

      const int32_t tree_extra = (eng->cfg.tree_spec > 0) ? 1 : 0;
      if (use_cascaded && k_cap >= 2 && (pos + 2 + tree_extra < eng->cfg.max_context)) {
        static const int32_t env_hv_devloop = []() {
          const char* ev = getenv("STRATA_HV_DEVLOOP");
          return (ev && atoi(ev) != 0) ? 1 : 0;  // opt-in (=1): wins math/code/SAM (+2-6%), host T=1 StairCut wins prose/JSON
        }();
        bool sam_hit_ready = false;
        if (eng->cfg.suffix_lookup && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
          auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
          if (cur >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos) {
            sc.push_token(cur);
          }
          int32_t probe[16]{};
          if (sc.req_sam_hits > 0 || sc.propose(15, 0, false, probe, 5) >= 2) {
            sam_hit_ready = true;
          } else if (eng->shared_sam_enabled() &&
                     eng->shared_suffix_cache.propose_from_query(sc.cur_toks, 15, probe, 5) >= 2) {
            sam_hit_ready = true;
          }
        }
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if (env_hv_devloop != 0 && !sam_hit_ready && draft_cond_ready && draft_k_df2 >= 3) {
          eng->set_slot_loop_passes(slot_id, 1);
          int32_t dev_N = 0;
          int32_t dev_fork = -1;
          float dev_min_m = 100.0f;
          if (draft_t1_on_device(eng, slot_id, cur, pos, k_cap, draft_k_df2, sp_in,
                                 eos_ids, n_eos, ignore_eos, stop_on_think_close,
                                 /*stop_on_fork_only=*/false, tau_margin,
                                 &dev_N, x_fed, nullptr, nullptr, &dev_fork, &dev_min_m)) {
            N = dev_N;
            min_draft_margin = dev_min_m;
            used_devloop_draft = true;
          }
          eng->set_slot_loop_passes(slot_id, target_T);
        }
#endif
        if (!used_devloop_draft) {
        static const bool no_hv_gdn_stash = []() {
          const char* ev = getenv("STRATA_NO_HV_GDN_STASH");
          return (ev && atoi(ev) != 0);
        }();
        const bool want_prefix_stash =
            (!no_hv_gdn_stash && d_hv_ver_qkv != nullptr && d_hv_ver_qkv_act != nullptr &&
             d_hv_ver_beta != nullptr && d_hv_ver_alpha != nullptr &&
             eng->d_b_gdn_S_bak != nullptr && eng->d_b_gdn_S_buf_idx != nullptr &&
             eng->cfg.gdn_conv_kernel == 4 && eng->cfg.gdn_key_dim == 128 && eng->cfg.gdn_value_dim == 128 &&
             (eng->cfg.ple_layer_id < 0 || (d_hv_ver_ple_normc != nullptr && eng->d_b_ver_ple_normc != nullptr)));
        eng->set_slot_loop_passes(slot_id, 1);
        eng->hv_capture_t1_active = true;
        eng->hv_cap_anchor_dst = d_anchor;
        eng->hv_cap_s0_dst = d_s0;
        eng->hv_cap_lin_n = want_prefix_stash ? lin_coda_first : 0;
        eng->hv_cap_ver_qkv_dst     = want_prefix_stash ? d_hv_ver_qkv : nullptr;
        eng->hv_cap_ver_qkv_act_dst = want_prefix_stash ? d_hv_ver_qkv_act : nullptr;
        eng->hv_cap_ver_beta_dst    = want_prefix_stash ? d_hv_ver_beta : nullptr;
        eng->hv_cap_ver_alpha_dst   = want_prefix_stash ? d_hv_ver_alpha : nullptr;
        eng->hv_cap_ver_ple_dst     = want_prefix_stash ? d_hv_ver_ple_normc : nullptr;
        SlotSpecParams sp_t1 = *sp_in;
        sp_t1.temp = 0.0f;
        sp_t1.accept_top_k = 1;
        // Run 1..5 fast T=1+DFlash2 rounds until N >= k_cap or low confidence margin / EOS / </think>
        for (int32_t sub = 0; sub < 5 && N < k_cap; ++sub) {
          const int32_t rem_k = k_cap - N;
          const int32_t rem_room = std::min<int32_t>(
              kHvMaxK - N, std::max<int32_t>(0, eng->cfg.max_context - 2 - d_pos));
          const int32_t max_dk_safe = rem_room - 1 - tree_extra;
          if (max_dk_safe < 1 || (rem_k == 1 && N > 0) || (N >= 4 && (rem_k < 4 || max_dk_safe < 3))) {
            // Avoid tiny non-fused M=2..3 T=1 tail rounds once we already have N >= 4 for fused HV,
            // and reserve +tree_extra headroom so StairCut tree_alt_won (m_acc <= dk_sub + 2)
            // cannot overflow kHvMaxK (16) or desync L0..27 from N.
            break;
          }
          // Snap dk_sub to {7, 3} when rem_k >= 4 so T=1 only ever needs 2 warm CUDA graphs!
          const int32_t dk_pref = (rem_k >= 8) ? 7 : ((rem_k >= 4) ? 3 : std::max<int32_t>(1, rem_k - 1));
          const int32_t dk_cap = std::min<int32_t>(max_dk_safe, dk_pref);
          const int32_t dk_sub = std::max<int32_t>(1, std::min<int32_t>(draft_k_df2, dk_cap));
          // Strictly clamp slot_max_k = dk_sub so Online SAM & DFlash2 respect max_dk_safe!
          sp_t1.slot_max_k = dk_sub;
          eng->hv_cap_row_off = N;
          eng->hv_cap_n_margins = 0;
          int32_t tmp_out[32]{};
          int32_t tmp_cnt = 0;
          eng->cuda_slot_spec_step_batch(1, &slot_id, &d_cur, &d_pos, dk_sub, tmp_out, &tmp_cnt, &sp_t1);
          // Accept ALL tokens committed to L0..27 (guaranteed <= kHvMaxK - N) so L0..27/DF2 never desync
          // when tree_alt_won accepts dk_sub + 2 tokens; Step 4 enforces rem_budget + exact rollback.
          const int32_t m1 = std::min<int32_t>(tmp_cnt, kHvMaxK - N);
          if (m1 <= 0) break;
          // Record fed tokens
          x_fed[N] = d_cur;
          for (int32_t r = 1; r < m1; ++r) {
            x_fed[N + r] = tmp_out[r - 1];
          }
          N += m1;
          d_cur = tmp_out[m1 - 1];
          d_pos += m1;
          // Early stop drafting on EOS, </think>, or low confidence margin:
          //  - If an ALREADY-fed token (r < m1-1) had low margin (< 0.90, p1 < 0.71), stop immediately
          //    to avoid wasting another T=1 round past a likely disagreement.
          //  - If the NEXT un-fed token (r == m1-1) has margin < 0.75 (high replay risk) OR
          //    (N >= 4 && margin < tau_margin), stop cleanly without feeding the uncertain token!
          bool stop_draft = false;
          for (int32_t r = 0; r < m1; ++r) {
            const int32_t tok_r = tmp_out[r];
            if (is_eos_tok(tok_r) || (stop_on_think_close && tok_r == kTokThinkClose)) {
              stop_draft = true;
              break;
            }
          }
          if (eng->hv_cap_n_margins >= m1) {
            // Wave 3C: With ~0.35 ms zero-replay prefix rollback (vs ~12 ms half_mode=3),
            // avoid premature N<4 bailouts on moderate margins (0.50..0.75) without wasting extra T=1 sub-rounds on coin-flips!
            const float eff_fed_thr  = want_prefix_stash ? 0.85f : 0.90f;
            const float eff_next_thr = (want_prefix_stash && N < 4) ? 0.50f : 0.75f;
            const float eff_tau_m    = (env_hv_tau >= 0.0f) ? env_hv_tau : (want_prefix_stash ? 1.15f : tau_margin);
            for (int32_t r = 0; r < m1; ++r) {
              const float mr = eng->hv_cap_margins[r];
              if (mr < min_draft_margin) min_draft_margin = mr;
              if (r < m1 - 1 && mr < eff_fed_thr) stop_draft = true;
              if (r == m1 - 1 && (mr < eff_next_thr || (N >= 4 && mr < eff_tau_m))) stop_draft = true;
            }
          }
          if (stop_draft) break;
        }
        eng->hv_capture_t1_active = false;
        eng->hv_cap_lin_n = 0;
        eng->hv_cap_ver_qkv_dst = nullptr;
        eng->hv_cap_ver_qkv_act_dst = nullptr;
        eng->hv_cap_ver_beta_dst = nullptr;
        eng->hv_cap_ver_alpha_dst = nullptr;
        eng->hv_cap_ver_ple_dst = nullptr;
        eng->set_slot_loop_passes(slot_id, target_T);
        }
      } else {
        // Pure Zero-External-Drafter Self-Spec (or k_cap == 1 tail): T=1 AR M=1 steps (loop_half_mode = 1)
        eng->set_slot_loop_passes(slot_id, 1);
        eng->h_b_slot_ids_pinned[0] = slot_id;
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_spec_params, sp_in, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, eng->stream));
        int32_t draft_neg1 = -1;
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, &draft_neg1, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        for (int32_t step = 0; step < k_cap; ++step) {
          eng->h_step_toks_pinned[0] = d_cur;
          eng->h_b_pos_pinned[0] = d_pos;
          if (eng->cfg.ple_layer_id >= 0) {
            eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned, static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          // M=1 uses lm_mode=4 -> d_logits + k_spec_verify_logits_batch + k_hv_logits_top2_margin
          launch_forward_graphed(eng, 1, 4, false, 1, 1, /*half_mode=*/1);
          k_spec_verify_logits_batch<<<1, 256, 0, eng->stream>>>(
              eng->d_logits, eng->cfg.vocab, 1, 1, nullptr, nullptr, eng->d_slot_spec_params,
              eng->d_ver_row_draft_tok, nullptr, nullptr, nullptr,
              eng->d_ver_accepted, eng->d_ver_corr_tok, nullptr, nullptr, nullptr,
              eng->d_ver_noeos_tok, nullptr, 0, 0, nullptr, nullptr, nullptr);
          k_hv_logits_top2_margin<<<1, 256, 0, eng->stream>>>(
              eng->d_logits, eng->cfg.vocab, 1, eng->d_flm_margin,
              1, nullptr, nullptr, eng->d_slot_spec_params);
          // Copy anchor & s_0 row 0 -> d_anchor[N], d_s0[N]
          k_hv_copy_anchor_s0_rows<<<dim3(8, 1), 256, 0, eng->stream>>>(
              eng->loop_pack.d_anchor, eng->loop_pack.d_s_prev, d_anchor, d_s0, N, 1, static_cast<int32_t>(hc_dim), 0, 0);
          int32_t pred_tok = 0;
          float margin = 0.0f;
          CUDA_CHECK(cudaMemcpyAsync(&pred_tok, eng->d_ver_corr_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(&margin, eng->d_flm_margin, sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));

          x_fed[N] = d_cur;
          if (margin < min_draft_margin) min_draft_margin = margin;
          N += 1;
          d_cur = pred_tok;
          d_pos += 1;
          if (is_eos_tok(pred_tok) || (stop_on_think_close && pred_tok == kTokThinkClose) ||
              margin < 0.95f || (N >= 2 && margin < tau_margin)) {
            // Stop immediately! pred_tok (uncertain/EOS) is NOT fed into L0..27 -> ~0% replay!
            break;
          }
        }
        eng->set_slot_loop_passes(slot_id, target_T);
      }

      if (N <= 0) break;
      if (!eng->ensure_slot_kv_mapped(slot_id, pos + std::max<int32_t>(N, kHvQsaBlkSave * 4) + 96)) break;

      // 3. Half-Verify [x_fed[0..N-1]] at target_T (ONLY 28L for T=2, 44L for T=3 — skips ALL of L0..27!)
      // 3a. Restore ONLY Coda (L28..39) Pass-0 state to `pos` (leaving L0..27 untouched at `pos + N`!)
      stash_or_restore_pass0(eng, slot_id, pos, lin_coda_first, eng->cfg.n_linear,
                             full_coda_first, eng->cfg.n_full, false, true, eng->stream);

      // 3b. Load captured (anchor[0..N-1], s_0[0..N-1]) into loop_pack.d_anchor / d_s_prev (/ d_s_first for T>=3)
      if (N > eng->loop_pack.scratch_cap_m) {
        bool lp_re = false;
        eng->loop_pack.ensure_scratch_cap(N, eng->stream, &lp_re);
        if (lp_re) {
          eng->destroy_loop_graphs();
          clear_graphs();
        }
      }
      const size_t n_hc_bytes = static_cast<size_t>(N) * hc_dim * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_anchor, d_anchor, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_prev, d_s0,     n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      if (target_T >= 3 && eng->loop_pack.d_s_first) {
        CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_first, d_s0, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      }

      // 3c. Prepare slot_id, pos, draft tokens & SlotSpecParams for Half-Verify
      eng->h_b_slot_ids_pinned[0] = slot_id;
      eng->h_b_pos_pinned[0] = pos;
      for (int32_t j = 0; j < N - 1; ++j) eng->h_ver_row_draft_tok[j] = x_fed[j + 1];
      eng->h_ver_row_draft_tok[N - 1] = -1;
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, eng->h_ver_row_draft_tok, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_spec_params, sp_in, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, eng->stream));

#ifdef STRATA_HIP_AMD
      const bool can_fused_hv = false;
#else
      const bool can_fused_hv = (N >= 4 && N <= 64 && eng->lm_head.qtype == GGML_NVFP4 &&
                                 eng->d_flm_val != nullptr && eng->d_hc_gate != nullptr);
#endif
      const int32_t hv_lm_mode = can_fused_hv ? 5 : 4;
      launch_forward_graphed(eng, N, hv_lm_mode, true, N, target_T, /*half_mode=*/2);
      if (hv_lm_mode != 5) {
        k_spec_verify_logits_batch<<<N, 256, 0, eng->stream>>>(
            eng->d_logits, eng->cfg.vocab, N, N, nullptr, nullptr, eng->d_slot_spec_params,
            eng->d_ver_row_draft_tok, nullptr, nullptr, nullptr,
            eng->d_ver_accepted, eng->d_ver_corr_tok, nullptr, nullptr, nullptr,
            eng->d_ver_noeos_tok, nullptr, 0, 0, nullptr, nullptr, nullptr);
      }

      CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_accepted,  eng->d_ver_accepted,  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_corr_tok,  eng->d_ver_corr_tok,  static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_noeos_tok, eng->d_ver_noeos_tok, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));

      // 4. Exact greedy acceptance + EOS / premature-EOS / </think> guard
      int32_t m_commit = 1;
      int32_t emitted[kHvMaxK]{};
      bool hit_stop = false;
      for (int32_t j = 0; j < N; ++j) {
        int32_t t_j = eng->h_ver_corr_tok[j];
        // Premature-EOS guard: ONLY substitute on round 0, token 0 (exact match to host check)!
        // Later tokens/rounds MUST emit EOS cleanly so engine.zig re-checks isEosContextSafe(cslice)!
        if (rd == 0 && j == 0 && !ignore_eos && block_premature_eos && is_eos_tok(t_j)) {
          const int32_t alt_ne = eng->h_ver_noeos_tok[j];
          if (alt_ne >= 0 && !is_eos_tok(alt_ne)) {
            t_j = alt_ne;
            total_eos_saves++;
          }
        }
        emitted[j] = t_j;
        m_commit = j + 1;
        if (is_eos_tok(t_j) || (stop_on_think_close && t_j == kTokThinkClose)) {
          hit_stop = true;
          break;
        }
        if (j + 1 >= rem_budget) {
          hit_stop = true;
          break;
        }
        if (j < N - 1) {
          if (t_j != x_fed[j + 1]) {
            break;
          }
        }
      }

      // Copy emitted tokens to caller buffer
      for (int32_t j = 0; j < m_commit; ++j) {
        out_toks[total_emitted + j] = emitted[j];
      }
      total_emitted += m_commit;

      // 5. Commit / Rollback State (100% Bit-Exact!)
      stat_rounds += 1;
      stat_drafted += (N - 1);
      stat_committed += m_commit;
      if (env_hv_stats >= 2 && stat_rounds <= 12) {
        fprintf(stderr,
                "[HV-DBG] rd=%lld T=%d mode=%d pos=%d N=%d m_commit=%d min_m=%.2f x0=%d x1=%d y0=%d y1=%d\n",
                (long long)stat_rounds, target_T, use_cascaded ? 1 : 2, pos, N, m_commit, min_draft_margin,
                x_fed[0], (N > 1 ? x_fed[1] : -1), eng->h_ver_corr_tok[0], (N > 1 ? eng->h_ver_corr_tok[1] : -1));
      }

      if (m_commit == N) {
        // FULL ACCEPT: L0..27, L28..39, loop_batch_state[0..T-2], and df2 KV are ALL at exact pos + N!
        stat_full_accepts += 1;
      } else {
        // Rare mismatch or early EOS/budget:
        // (a) Roll back Coda L28..39 + loop_batch_state[0..T-2] to exact pos + m_commit
        stat_replays += 1;
        eng->h_b_m_acc_pinned[0] = m_commit;
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_m_acc, eng->h_b_m_acc_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        rollback_coda_and_extra_passes(eng, slot_id, pos, N, target_T);

        // (b) Roll back L0..27 to exact pos + m_commit:
        // Wave 3C Zero-Replay pure-state rollback (~0.35 ms) when T=1 verify inputs were stashed,
        // else fall back to 28L half_mode=3 forward replay (~12 ms).
        static const bool no_hv_gdn_stash_rb = []() {
          const char* ev = getenv("STRATA_NO_HV_GDN_STASH");
          return (ev && atoi(ev) != 0);
        }();
        const bool can_fast_prefix_rb =
            (use_cascaded && !used_devloop_draft && !no_hv_gdn_stash_rb &&
             d_hv_ver_qkv != nullptr && d_hv_ver_qkv_act != nullptr &&
             d_hv_ver_beta != nullptr && d_hv_ver_alpha != nullptr &&
             eng->d_b_gdn_S_bak != nullptr && eng->d_b_gdn_S_buf_idx != nullptr &&
             eng->cfg.gdn_conv_kernel == 4 && eng->cfg.gdn_key_dim == 128 && eng->cfg.gdn_value_dim == 128 &&
             (eng->cfg.ple_layer_id < 0 || (d_hv_ver_ple_normc != nullptr && eng->d_b_ver_ple_normc != nullptr)));
        if (can_fast_prefix_rb) {
          stat_fast_replays += 1;
          rollback_prefix_from_stash(eng, slot_id, pos, N, m_commit);
          auto& sh = eng->slot_tok_hists[static_cast<size_t>(slot_id)];
          sh.resize(base_hist_len);
          for (int32_t j = 0; j < m_commit; ++j) sh.push_back(x_fed[j]);
        } else {
          stash_or_restore_pass0(eng, slot_id, pos, 0, lin_coda_first, 0, full_coda_first,
                                 true, true, eng->stream);
          eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(base_hist_len);
          for (int32_t j = 0; j < m_commit; ++j) eng->h_step_toks_pinned[j] = x_fed[j];
          eng->h_b_slot_ids_pinned[0] = slot_id;
          eng->h_b_pos_pinned[0] = pos;
          if (eng->cfg.ple_layer_id >= 0) {
            eng->lookup_ple_batch_slots(1, m_commit, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                       static_cast<size_t>(m_commit) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(m_commit) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          launch_forward_graphed(eng, m_commit, /*lm_mode=*/2, /*save_ver=*/false, m_commit, 1, /*half_mode=*/3);
        }

        // (c) Align DFlash2 slot_kv_len cleanly to pos + m_commit (T=1 taps for x_fed[0..m_commit-1] are already valid!)
        if (eng->df2.loaded && eng->df2.batch_cap > 0 && slot_id < eng->df2.batch_cap &&
            static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size()) {
          if (eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] > pos + m_commit) {
            eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] = pos + m_commit;
          }
        }
      }

      // Mirror committed tokens to Online SAM when on-device T=1 drafting bypassed host step
      if (used_devloop_draft && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
        auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
        if (x_fed[0] >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos) {
          sc.push_token(x_fed[0]);
        }
        for (int32_t j = 1; j < m_commit; ++j) {
          sc.push_token(x_fed[j]);
        }
      }

      pos += m_commit;
      cur = emitted[m_commit - 1];
      if (hit_stop) break;
    }

    if (env_hv_stats && (stat_rounds % 25) == 0 && stat_rounds > 0) {
      fprintf(stderr,
              "[STRATA-HV] T=%d mode=%d rds=%lld tok/rd=%.2f full_acc=%.1f%% replay=%.1f%% fast_rb=%lld\n",
              target_T, use_cascaded ? 1 : 2, (long long)stat_rounds,
              static_cast<double>(stat_committed) / static_cast<double>(stat_rounds),
              100.0 * static_cast<double>(stat_full_accepts) / static_cast<double>(stat_rounds),
              100.0 * static_cast<double>(stat_replays) / static_cast<double>(stat_rounds),
              (long long)stat_fast_replays);
    }

    if (out_eos_saves) *out_eos_saves = total_eos_saves;
    return total_emitted;
  }

  // ===========================================================================
  // Wave-B Idea #1: "Ponder-on-Fork" + Fork-Only RMS-Matched LoopCD-Hidden
  //
  // Opt-in adaptive-compute mode (STRATA_PONDER_ON_FORK=1 or per-request ponder_on_fork=true, default OFF):
  //   - Easy tokens (T=1 top1-top2 logit margin >= tau_ponder):
  //       Accepted directly from T=1+DFlash2! Batch-amortized 16L (T=2) or 32L (T=3)
  //       Core-Only catch-up (loop_half_mode == 4, lm_mode == 2) keeps loop_batch_state
  //       100% exact at pos + N while skipping 12L Coda + lm_head (or exact Coda via
  //       STRATA_PONDER_EXACT_CODA=1 with 0 lm_head!).
  //   - Uncertain decision forks (first index f with margin < tau_ponder):
  //       Drafting halts immediately at f (y_pred[f] is NEVER fed into L0..27 -> ZERO replays!).
  //       Runs 16L/32L Core-Only catch-up (half_mode=4) -> optional Fork-Only RMS-matched
  //       LoopCD-Hidden or Aitken Delta^2 (ONLY on row f, 0 on easy rows!) -> Coda-Only (half_mode=5,
  //       lm_mode=1 -> lm_head ONLY on row f!) -> exact T=2/3 fork token t_fork!
  // ===========================================================================
  int32_t run_ponder_on_fork(
      Qwen38Engine* eng,
      int32_t slot_id,
      int32_t cur_tok,
      int32_t pos0,
      int32_t draft_k_df2,
      int32_t max_rounds,
      int32_t token_budget,
      const SlotSpecParams* sp_in,
      const int32_t* eos_ids,
      int32_t n_eos,
      int32_t ignore_eos,
      int32_t block_premature_eos,
      float tau_ponder,
      float fork_omega,
      int32_t* out_toks,
      int32_t* out_eos_saves) {
    if (!eng || !sp_in || !out_toks || token_budget <= 0 || max_rounds <= 0) return -1;
    if (!eng->cfg.use_cuda || !eng->loop_pack.loaded || !eng->use_batch_nvfp4_kv) return -1;
    if (slot_id < 0 || slot_id >= eng->batch_pool_cap) return -1;
    const int32_t target_T = eng->get_slot_loop_passes(slot_id);
    if (target_T < 2 || (target_T - 1) > kMaxLoopExtraPasses) return -1;
    if (sp_in->accept_top_k > 1 || sp_in->grammar_row_base >= 0) return -1;
    if (!eng->d_b_gdn_S_bak || !eng->d_b_ver_qkv || !eng->d_b_m_acc || !eng->d_flm_margin || !eng->d_logits) return -1;
    for (int32_t ep = 0; ep < target_T - 1; ++ep) {
      if (!eng->loop_batch_state[ep].ready) return -1;
    }
    if (!ensure_init(eng)) return -1;
    eng->flush_pending_gdn_slot(slot_id);

    static const int32_t env_pf_exact_coda = []() {
      const char* ev = getenv("STRATA_PONDER_EXACT_CODA");
      return (ev && atoi(ev) != 0) ? 1 : 0;
    }();
    static const int32_t env_hv_stats = []() {
      const char* ev = getenv("STRATA_HV_STATS");
      return ev ? atoi(ev) : 0;
    }();

    auto is_eos_tok = [&](int32_t t) -> bool {
      if (ignore_eos) return false;
      for (int32_t e = 0; e < n_eos; ++e) {
        if (eos_ids[e] == t) return true;
      }
      return (t == 248044 || t == 248046);
    };
    const bool stop_on_think_close = ((sp_in->think_mask_flags & (kMaskBitBanInThink | 16)) != 0);
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;

    int32_t total_emitted = 0;
    int32_t total_eos_saves = 0;
    int32_t pos = pos0;
    int32_t cur = cur_tok;

    struct LoopTRestorePf {
      Qwen38Engine* e;
      int32_t sid, orig_T;
      ~LoopTRestorePf() {
        e->hv_capture_t1_active = false;
        e->hv_pf_tau_stop = -1.0f;
        e->hv_pf_max_emit = 0;
        e->set_slot_loop_passes(sid, orig_T);
      }
    } t_guard{eng, slot_id, target_T};

    for (int32_t rd = 0; rd < max_rounds && total_emitted < token_budget; ++rd) {
      const int32_t rem_budget = token_budget - total_emitted;
      const int32_t k_cap = std::min<int32_t>(kHvMaxK, rem_budget);
      if (pos + k_cap + 2 >= eng->cfg.max_context) break;
      // Ensure VMM KV & QSA pages are mapped for Pass-0 AND extra Core passes while
      // slot_loop_passes == target_T (before Step 2 drops slot_loop_passes to 1).
      const int32_t need_kv_toks = pos + std::max<int32_t>(kHvMaxK, kHvQsaBlkSave * 4) + 96;
      if (!eng->ensure_slot_kv_mapped(slot_id, need_kv_toks)) break;

      const bool sampled_pf = (sp_in->temp > 0.0f);
      const size_t base_hist_len = eng->slot_tok_hists[static_cast<size_t>(slot_id)].size();
      // 1. Stash Coda (L28..39) Pass-0 state at `pos` (plus L0..27 when sampled_pf may truncate sub-round on fork)
      if (sampled_pf) {
        stash_or_restore_pass0(eng, slot_id, pos, 0, eng->cfg.n_linear,
                               0, eng->cfg.n_full, true, false, eng->stream);
      } else {
        stash_or_restore_pass0(eng, slot_id, pos, lin_coda_first, eng->cfg.n_linear,
                               full_coda_first, eng->cfg.n_full, false, false, eng->stream);
      }

      // 2. Draft up to k_cap easy tokens on T=1, stopping immediately on first fork (margin < tau_ponder) or EOS/</think>
      int32_t x_fed[kHvMaxK]{};
      int32_t y_pred[kHvMaxK]{};
      float   y_margin[kHvMaxK]{};
      int32_t N = 0;
      int32_t fork_idx = -1;
      float   min_m = 100.0f;
      bool    used_devloop_pf = false;
      bool    did_draft = false;

#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
      if (!sampled_pf && draft_cond_ready && k_cap >= 2 && draft_k_df2 >= 3 &&
          static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size() &&
          eng->df2.slot_kv_len[slot_id] == pos) {
        eng->set_slot_loop_passes(slot_id, 1);
        const bool ok = draft_t1_on_device(
            eng, slot_id, cur, pos, k_cap, draft_k_df2, sp_in,
            eos_ids, n_eos, ignore_eos, stop_on_think_close,
            /*stop_on_fork_only=*/true, tau_ponder,
            &N, x_fed, y_pred, y_margin, &fork_idx, &min_m);
        eng->set_slot_loop_passes(slot_id, target_T);
        if (!ok) {
          if (total_emitted == 0) return -1;  // cleanly fall back on first round
          break;
        }
        used_devloop_pf = true;
        did_draft = true;
      }
#endif
      if (!did_draft && !sampled_pf && k_cap >= 2 && eng->df2.loaded && eng->df2.enabled &&
          eng->df2.batch_cap > 0 && draft_k_df2 >= 2 &&
          static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size() &&
          eng->df2.slot_kv_len[slot_id] == pos) {
        // Host T=1+DFlash2 drafting (HIP / non-CUDA-13 path): truncates cleanly inside cuda_slot_spec_step_batch
        // on the first fork (margin < tau_ponder), EOS, or </think> before rollback & DF2 KV injection (0 replays!).
        eng->set_slot_loop_passes(slot_id, 1);
        eng->hv_capture_t1_active = true;
        eng->hv_cap_anchor_dst = d_anchor;
        eng->hv_cap_s0_dst = d_s0;
        eng->hv_pf_tau_stop = tau_ponder;
        eng->hv_pf_stop_think_close = stop_on_think_close;
        eng->hv_pf_ignore_eos = (ignore_eos != 0);
        eng->hv_pf_eos_ids = eos_ids;
        eng->hv_pf_n_eos = n_eos;
        SlotSpecParams sp_t1 = *sp_in;
        sp_t1.temp = 0.0f;
        sp_t1.accept_top_k = 1;
        int32_t d_cur = cur;
        int32_t d_pos = pos;
        const int32_t pf_tree_extra = (eng->cfg.tree_spec > 0) ? 1 : 0;
        for (int32_t sub = 0; sub < 5 && N < k_cap; ++sub) {
          const int32_t rem_k = k_cap - N;
          const int32_t rem_room = std::min<int32_t>(
              kHvMaxK - N, std::max<int32_t>(0, eng->cfg.max_context - 2 - d_pos));
          const int32_t max_dk_safe = rem_room - 1 - pf_tree_extra;
          if (max_dk_safe < 1 || (rem_k <= 1 && N > 0)) break;
          const int32_t dk_pref = (rem_k >= 8) ? 7 : ((rem_k >= 4) ? 3 : std::max<int32_t>(1, rem_k - 1));
          const int32_t dk_cap = std::min<int32_t>(max_dk_safe, dk_pref);
          const int32_t dk_sub = std::max<int32_t>(1, std::min<int32_t>(draft_k_df2, dk_cap));
          sp_t1.slot_max_k = dk_sub;
          eng->hv_cap_row_off = N;
          eng->hv_cap_n_margins = 0;
          eng->hv_pf_max_emit = rem_k;
          int32_t tmp_out[32]{};
          int32_t tmp_cnt = 0;
          eng->cuda_slot_spec_step_batch(1, &slot_id, &d_cur, &d_pos, dk_sub, tmp_out, &tmp_cnt, &sp_t1);
          const int32_t m1 = std::min<int32_t>(tmp_cnt, rem_k);
          if (m1 <= 0) break;
          for (int32_t r = 0; r < m1; ++r) {
            x_fed[N + r] = (r == 0) ? d_cur : tmp_out[r - 1];
            y_pred[N + r] = tmp_out[r];
            const float mr = (eng->hv_cap_n_margins > r) ? eng->hv_cap_margins[r] : 100.0f;
            y_margin[N + r] = mr;
            if (mr < min_m) min_m = mr;
          }
          const int32_t last_idx = N + m1 - 1;
          const int32_t last_tok = tmp_out[m1 - 1];
          const float last_mr = y_margin[last_idx];
          N += m1;
          d_cur = last_tok;
          d_pos += m1;
          if (is_eos_tok(last_tok) || (stop_on_think_close && last_tok == kTokThinkClose)) {
            break;
          }
          if (last_mr < tau_ponder) {
            fork_idx = last_idx;
            break;
          }
        }
        eng->hv_capture_t1_active = false;
        eng->hv_pf_tau_stop = -1.0f;
        eng->hv_pf_max_emit = 0;
        eng->set_slot_loop_passes(slot_id, target_T);
        used_devloop_pf = false;
        did_draft = true;
      } else if (!did_draft && sampled_pf && k_cap >= 2 && draft_k_df2 >= 1) {
        // Sampled Ponder-on-Fork (temp > 0): preserve caller's exact temp/top_p/top_k/min_p on non-fork tokens!
        static const bool no_hv_gdn_stash_pf = []() {
          const char* ev = getenv("STRATA_NO_HV_GDN_STASH");
          return (ev && atoi(ev) != 0);
        }();
        const bool want_prefix_stash =
            (!no_hv_gdn_stash_pf && d_hv_ver_qkv != nullptr && d_hv_ver_qkv_act != nullptr &&
             d_hv_ver_beta != nullptr && d_hv_ver_alpha != nullptr &&
             eng->d_b_gdn_S_bak != nullptr && eng->d_b_gdn_S_buf_idx != nullptr &&
             eng->cfg.gdn_conv_kernel == 4 && eng->cfg.gdn_key_dim == 128 && eng->cfg.gdn_value_dim == 128 &&
             (eng->cfg.ple_layer_id < 0 || (d_hv_ver_ple_normc != nullptr && eng->d_b_ver_ple_normc != nullptr)));
        eng->set_slot_loop_passes(slot_id, 1);
        eng->hv_capture_t1_active   = true;
        eng->hv_cap_anchor_dst      = d_anchor;
        eng->hv_cap_s0_dst          = d_s0;
        eng->hv_cap_lin_n           = want_prefix_stash ? lin_coda_first : 0;
        eng->hv_cap_ver_qkv_dst     = want_prefix_stash ? d_hv_ver_qkv : nullptr;
        eng->hv_cap_ver_qkv_act_dst = want_prefix_stash ? d_hv_ver_qkv_act : nullptr;
        eng->hv_cap_ver_beta_dst    = want_prefix_stash ? d_hv_ver_beta : nullptr;
        eng->hv_cap_ver_alpha_dst   = want_prefix_stash ? d_hv_ver_alpha : nullptr;
        eng->hv_cap_ver_ple_dst     = want_prefix_stash ? d_hv_ver_ple_normc : nullptr;

        int32_t d_cur = cur;
        int32_t d_pos = pos;
        int32_t N_adv = 0;
        for (int32_t sub = 0; sub < 5 && N < k_cap; ++sub) {
          const int32_t rem_k = k_cap - N;
          if (rem_k <= 1 && N > 0) break;
          const int32_t dk_cap = (rem_k >= 8) ? 7 : ((rem_k >= 4) ? 3 : (rem_k - 1));
          const int32_t dk_sub = std::max<int32_t>(1, std::min<int32_t>(draft_k_df2, dk_cap));
          SlotSpecParams sp_t1 = *sp_in;
          sp_t1.accept_top_k = 1;
          sp_t1.slot_max_k   = dk_sub;
          sp_t1.rng_seed    ^= (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(rd * 8 + sub + 1) + static_cast<uint64_t>(d_pos));
          eng->hv_cap_row_off   = N;
          eng->hv_cap_n_margins = 0;
          int32_t tmp_out[32]{};
          int32_t tmp_cnt = 0;
          eng->cuda_slot_spec_step_batch(1, &slot_id, &d_cur, &d_pos, dk_sub, tmp_out, &tmp_cnt, &sp_t1);
          const int32_t m1 = std::min<int32_t>(tmp_cnt, rem_k);
          if (m1 <= 0) break;

          const int32_t base_N = N;
          N_adv = base_N + m1;
          bool stop_draft = false;
          int32_t keep_m1 = m1;
          for (int32_t r = 0; r < m1; ++r) {
            const int32_t dst_i = base_N + r;
            const int32_t fed_t = (r == 0) ? d_cur : tmp_out[r - 1];
            const int32_t prd_t = tmp_out[r];
            const float   mr    = (r < eng->hv_cap_n_margins) ? eng->hv_cap_margins[r] : 100.0f;
            x_fed[dst_i]    = fed_t;
            y_pred[dst_i]   = prd_t;
            y_margin[dst_i] = mr;
            if (mr < min_m) min_m = mr;
            if (is_eos_tok(prd_t) || (stop_on_think_close && prd_t == kTokThinkClose)) {
              keep_m1 = r + 1;
              stop_draft = true;
              break;
            }
            if (mr < tau_ponder) {
              fork_idx = dst_i;
              keep_m1 = r + 1;
              stop_draft = true;
              break;
            }
          }
          N = base_N + keep_m1;
          d_cur = tmp_out[keep_m1 - 1];
          d_pos += keep_m1;
          if (stop_draft) break;
        }
        eng->hv_capture_t1_active   = false;
        eng->hv_cap_lin_n           = 0;
        eng->hv_cap_ver_qkv_dst     = nullptr;
        eng->hv_cap_ver_qkv_act_dst = nullptr;
        eng->hv_cap_ver_beta_dst    = nullptr;
        eng->hv_cap_ver_alpha_dst   = nullptr;
        eng->hv_cap_ver_ple_dst     = nullptr;
        eng->set_slot_loop_passes(slot_id, target_T);

        // If fork/EOS truncated mid-sub-round (N < N_adv), roll L0..27 & DF2 KV cleanly back to exact pos + N!
        if (N > 0 && N < N_adv) {
          eng->h_b_slot_ids_pinned[0] = slot_id;
          eng->h_b_m_acc_pinned[0]    = N;
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_m_acc, eng->h_b_m_acc_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          if (want_prefix_stash) {
            rollback_prefix_from_stash(eng, slot_id, pos, N_adv, N);
            auto& sh = eng->slot_tok_hists[static_cast<size_t>(slot_id)];
            sh.resize(base_hist_len);
            for (int32_t j = 0; j < N; ++j) sh.push_back(x_fed[j]);
          } else {
            stash_or_restore_pass0(eng, slot_id, pos, 0, lin_coda_first, 0, full_coda_first,
                                   true, true, eng->stream);
            eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(base_hist_len);
            for (int32_t j = 0; j < N; ++j) eng->h_step_toks_pinned[j] = x_fed[j];
            eng->h_b_pos_pinned[0] = pos;
            if (eng->cfg.ple_layer_id >= 0) {
              eng->lookup_ple_batch_slots(1, N, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
              CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                         static_cast<size_t>(N) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
            launch_forward_graphed(eng, N, /*lm_mode=*/2, /*save_ver=*/false, N, 1, /*half_mode=*/3);
          }
          if (eng->df2.loaded && eng->df2.batch_cap > 0 && slot_id < eng->df2.batch_cap &&
              static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size() &&
              eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] > pos + N) {
            eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] = pos + N;
          }
        }
        did_draft = true;
      }
      if (!did_draft) {
        // Tail k_cap == 1 (or df2 kv len mismatch): single T=1 AR capture -> always ponder at target_T
        eng->set_slot_loop_passes(slot_id, 1);
        eng->h_b_slot_ids_pinned[0] = slot_id;
        eng->h_b_pos_pinned[0] = pos;
        eng->h_step_toks_pinned[0] = cur;
        if (eng->cfg.ple_layer_id >= 0) {
          eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                     static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        launch_forward_graphed(eng, 1, /*lm_mode=*/2, /*save_ver=*/false, 1, 1, /*half_mode=*/1);
        k_hv_copy_anchor_s0_rows<<<dim3(8, 1), 256, 0, eng->stream>>>(
            eng->loop_pack.d_anchor, eng->loop_pack.d_s_prev, d_anchor, d_s0, 0, 1, static_cast<int32_t>(hc_dim), 0, 0);
        eng->slot_tok_hists[static_cast<size_t>(slot_id)].push_back(cur);
        eng->set_slot_loop_passes(slot_id, target_T);
        x_fed[0] = cur;
        y_pred[0] = -1;
        y_margin[0] = 0.0f;
        N = 1;
        fork_idx = 0;
        used_devloop_pf = true;
      }

      if (N <= 0) break;
      if (!eng->ensure_slot_kv_mapped(slot_id, pos + std::max<int32_t>(N, kHvQsaBlkSave * 4) + 96)) break;

      // Guard premature EOS on round 0, token 0 by forcing full T=2/3 fork resolution on index 0
      if (rd == 0 && !ignore_eos && block_premature_eos && is_eos_tok(y_pred[0])) {
        if (N == 1) fork_idx = 0;
      }

      // 3. Batch-amortized Core-Only Catch-Up (loop_half_mode == 4, lm_mode == 2: ONLY 16L for T=2, 32L for T=3!)
      if (N > eng->loop_pack.scratch_cap_m) {
        bool lp_re = false;
        eng->loop_pack.ensure_scratch_cap(N, eng->stream, &lp_re);
        if (lp_re) {
          eng->destroy_loop_graphs();
          clear_graphs();
        }
      }
      const size_t n_hc_bytes = static_cast<size_t>(N) * hc_dim * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_anchor, d_anchor, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_prev, d_s0,     n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      if (target_T >= 3 && eng->loop_pack.d_s_first) {
        CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_first, d_s0, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
      }
      eng->h_b_slot_ids_pinned[0] = slot_id;
      eng->h_b_pos_pinned[0] = pos;
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

      launch_forward_graphed(eng, N, /*lm_mode=*/2, /*save_ver=*/false, N, target_T, /*half_mode=*/4);

      bool hit_stop = false;
      int32_t emitted[kHvMaxK]{};
      for (int32_t j = 0; j < N; ++j) emitted[j] = y_pred[j];

      if (fork_idx >= 0) {
        // Case B: Uncertain decision fork at f = N - 1!
        const int32_t f = N - 1;
        // Optional Fork-Only RMS-matched LoopCD-Hidden OR Aitken Delta^2 extrapolation ONLY on row f!
        if (fork_omega != 0.0f) {
          const float* ref_row = (eng->loop_pack.loop_cd_ref_prev || target_T == 2)
              ? (eng->loop_pack.d_s_prev + static_cast<size_t>(f) * hc_dim)
              : (d_s0 + static_cast<size_t>(f) * hc_dim);
          k_hv_apply_fork_loopcd<<<static_cast<unsigned>(eng->cfg.hc_count), 256, 0, eng->stream>>>(
              eng->d_res_hc + static_cast<size_t>(f) * hc_dim, ref_row,
              eng->cfg.hidden, eng->cfg.rms_eps, fork_omega);
        } else if (target_T >= 3) {
          static const bool pf_aitken_en = []() {
            const char* ev = getenv("STRATA_LOOP_AITKEN");
            return (ev && atoi(ev) != 0);
          }();
          static const float pf_aitken_max = []() {
            const char* ev = getenv("STRATA_LOOP_AITKEN_MAX");
            return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.45f;
          }();
          if (pf_aitken_en && eng->loop_pack.d_s_prev != nullptr) {
            k_loop_aitken_extrap_per_stream<<<dim3(eng->cfg.hc_count, 1), 256, 0, eng->stream>>>(
                eng->d_res_hc + static_cast<size_t>(f) * hc_dim, nullptr,
                d_s0 + static_cast<size_t>(f) * hc_dim,
                eng->loop_pack.d_s_prev + static_cast<size_t>(f) * hc_dim,
                eng->cfg.hidden, eng->cfg.hc_count, eng->cfg.rms_eps, pf_aitken_max);
          }
        }
        // Restore Coda L28..39 to `pos` and run Coda-Only + lm_head ONLY on row f (lm_mode == 1)!
        stash_or_restore_pass0(eng, slot_id, pos, lin_coda_first, eng->cfg.n_linear,
                               full_coda_first, eng->cfg.n_full, false, true, eng->stream);
        launch_forward_graphed(eng, N, /*lm_mode=*/1, /*save_ver=*/false, N, /*eff_T=*/1, /*half_mode=*/5);

        SlotSpecParams sp_fork = *sp_in;
        if (sp_fork.temp > 0.0f) {
          sp_fork.rng_seed ^= (0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(rd + 1) + static_cast<uint64_t>(pos));
        }
        eng->h_slot_spec_params[0] = sp_fork;
        eng->h_ver_row_draft_tok[0] = -1;
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, eng->h_ver_row_draft_tok, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_spec_params, eng->h_slot_spec_params, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, eng->stream));
        k_spec_verify_logits_batch<<<1, 256, 0, eng->stream>>>(
            eng->d_logits, eng->cfg.vocab, 1, 1, nullptr, nullptr, eng->d_slot_spec_params,
            eng->d_ver_row_draft_tok, nullptr, nullptr, nullptr,
            eng->d_ver_accepted, eng->d_ver_corr_tok, nullptr, nullptr, nullptr,
            eng->d_ver_noeos_tok, nullptr, 0, 0, nullptr, nullptr, nullptr);
        CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_corr_tok, eng->d_ver_corr_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_noeos_tok, eng->d_ver_noeos_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        int32_t t_fork = eng->h_ver_corr_tok[0];
        int32_t alt_ne = eng->h_ver_noeos_tok[0];

        if (rd == 0 && f == 0 && !ignore_eos && block_premature_eos && is_eos_tok(t_fork)) {
          if (alt_ne >= 0 && !is_eos_tok(alt_ne)) {
            t_fork = alt_ne;
            total_eos_saves++;
          }
        }
        if (y_pred[f] >= 0 && t_fork != y_pred[f]) pf_fork_changed += 1;
        emitted[f] = t_fork;
        pf_fork_blocks += 1;
      } else {
        // Case A: All N tokens were high-confidence easy tokens (margin >= tau_ponder)!
        if (env_pf_exact_coda != 0) {
          // Optional exact-Coda mode: update Coda L28..39 KV/GDN from s_T with ZERO lm_head (lm_mode == 2)
          stash_or_restore_pass0(eng, slot_id, pos, lin_coda_first, eng->cfg.n_linear,
                                 full_coda_first, eng->cfg.n_full, false, true, eng->stream);
          launch_forward_graphed(eng, N, /*lm_mode=*/2, /*save_ver=*/false, N, /*eff_T=*/1, /*half_mode=*/5);
        }
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        pf_easy_blocks += 1;
      }

      // Check stop conditions on emitted[N-1] (earlier indices already stopped inside draft_t1_on_device)
      const int32_t last_e = emitted[N - 1];
      if (is_eos_tok(last_e) || (stop_on_think_close && last_e == kTokThinkClose) || N >= rem_budget) {
        hit_stop = true;
      }

      for (int32_t j = 0; j < N; ++j) out_toks[total_emitted + j] = emitted[j];
      total_emitted += N;

      // Mirror committed tokens into slot_suffix_caches when on-device drafting bypassed host step
      if (used_devloop_pf && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
        auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
        if (x_fed[0] >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == pos) {
          sc.push_token(x_fed[0]);
        }
        for (int32_t j = 1; j < N; ++j) sc.push_token(x_fed[j]);
      }

      pf_rounds += 1;
      pf_toks += N;
      pos += N;
      cur = last_e;
      if (hit_stop) break;
    }

    if (env_hv_stats && (pf_rounds % 25) == 0 && pf_rounds > 0) {
      fprintf(stderr,
              "[STRATA-PONDER] T=%d tau=%.2f omega=%.2f exact_coda=%d rds=%lld tok/rd=%.2f easy_blks=%lld fork_blks=%lld fork_chg=%.1f%%\n",
              target_T, tau_ponder, fork_omega, env_pf_exact_coda, (long long)pf_rounds,
              static_cast<double>(pf_toks) / static_cast<double>(pf_rounds),
              (long long)pf_easy_blocks, (long long)pf_fork_blocks,
              (pf_fork_blocks > 0 ? 100.0 * static_cast<double>(pf_fork_changed) / static_cast<double>(pf_fork_blocks) : 0.0));
    }

    if (out_eos_saves) *out_eos_saves = total_eos_saves;
    return total_emitted;
  }

  // Layer-1 Numerical Precision Audit Helper:
  // Runs tokens[0..N-1] at pos0 on slot_id through:
  //   run_half == 0: standard full 56L/72L parallel forward (M=N, loop_half_mode = 0, lm_mode = 1)
  //   run_half == 1: T=1 parallel (M=N, half_mode = 1) -> restore Coda -> Half-Verify 28L/44L (M=N, half_mode = 2)
  //   run_half == 2: T=1 AR step-by-step (M=1 x N, half_mode = 1) -> restore Coda -> Half-Verify 28L/44L (M=N, half_mode = 2)
  //   run_half == 3: standard full 56L/72L AR step-by-step (M=1 x N, loop_half_mode = 0, lm_mode = 1)
  // Copies exact [N, vocab] FP32 logits to out_logits_f32.
  int32_t eval_logits_compare(
      Qwen38Engine* eng, int32_t slot_id, const int32_t* toks, int32_t N,
      int32_t pos0, int32_t target_T, int32_t run_half, float* out_logits_f32) {
    if (!eng || !toks || !out_logits_f32 || N <= 0 || N > kHvMaxK) return -1;
    if (!ensure_init(eng)) return -2;
    eng->set_slot_loop_passes(slot_id, target_T);
    if (!eng->ensure_slot_kv_mapped(slot_id, pos0 + std::max<int32_t>(N, kHvQsaBlkSave * 4) + 96)) return -3;
    if (N > eng->loop_pack.scratch_cap_m) {
      bool lp_re = false;
      eng->loop_pack.ensure_scratch_cap(N, eng->stream, &lp_re);
      if (lp_re) {
        eng->destroy_loop_graphs();
        clear_graphs();
      }
    }
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;
    eng->h_b_slot_ids_pinned[0] = slot_id;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

    if (run_half == 0) {
      eng->h_b_pos_pinned[0] = pos0;
      for (int32_t j = 0; j < N; ++j) eng->h_step_toks_pinned[j] = toks[j];
      if (eng->cfg.ple_layer_id >= 0) {
        eng->lookup_ple_batch_slots(1, N, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                   static_cast<size_t>(N) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      eng->set_slot_loop_passes(slot_id, target_T);
      eng->enqueue_cuda_forward_batch(
          N, /*lm_mode=*/4, /*save_ver=*/false, false, true, N, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*half_mode=*/0);
      CUDA_CHECK(cudaMemcpyAsync(out_logits_f32, eng->d_logits,
                                 static_cast<size_t>(N) * eng->cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    } else if (run_half == 3) {
      eng->set_slot_loop_passes(slot_id, target_T);
      for (int32_t j = 0; j < N; ++j) {
        eng->h_b_pos_pinned[0] = pos0 + j;
        eng->h_step_toks_pinned[0] = toks[j];
        if (eng->cfg.ple_layer_id >= 0) {
          eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                     static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        eng->enqueue_cuda_forward_batch(
            1, /*lm_mode=*/4, /*save_ver=*/false, false, true, 1, 0, false, 0,
            nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*half_mode=*/0);
        CUDA_CHECK(cudaMemcpyAsync(out_logits_f32 + static_cast<size_t>(j) * eng->cfg.vocab, eng->d_logits,
                                   static_cast<size_t>(eng->cfg.vocab) * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      }
    } else {
      // 1. Stash Coda at pos0
      stash_or_restore_pass0(eng, slot_id, pos0, lin_coda_first, eng->cfg.n_linear,
                             full_coda_first, eng->cfg.n_full, false, false, eng->stream);
      eng->set_slot_loop_passes(slot_id, 1);
      if (run_half == 1) {
        // Parallel T=1 capture (M=N)
        eng->h_b_pos_pinned[0] = pos0;
        for (int32_t j = 0; j < N; ++j) eng->h_step_toks_pinned[j] = toks[j];
        if (eng->cfg.ple_layer_id >= 0) {
          eng->lookup_ple_batch_slots(1, N, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                     static_cast<size_t>(N) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(N) * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        eng->enqueue_cuda_forward_batch(
            N, /*lm_mode=*/2, /*save_ver=*/false, false, true, N, 0, false, 0,
            nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, /*half_mode=*/1);
        const size_t n_hc_bytes = static_cast<size_t>(N) * hc_dim * sizeof(float);
        if (target_T >= 3 && eng->loop_pack.d_s_first) {
          CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_first, eng->loop_pack.d_s_prev, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
        }
      } else {
        // Step-by-step AR T=1 capture (M=1 x N) -> packs into d_anchor/d_s0 -> copies to loop_pack
        for (int32_t j = 0; j < N; ++j) {
          eng->h_b_pos_pinned[0] = pos0 + j;
          eng->h_step_toks_pinned[0] = toks[j];
          if (eng->cfg.ple_layer_id >= 0) {
            eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
            CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                       static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          eng->enqueue_cuda_forward_batch(
              1, /*lm_mode=*/2, /*save_ver=*/false, false, true, 1, 0, false, 0,
              nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, /*half_mode=*/1);
          k_hv_copy_anchor_s0_rows<<<dim3(8, 1), 256, 0, eng->stream>>>(
              eng->loop_pack.d_anchor, eng->loop_pack.d_s_prev, d_anchor, d_s0, j, 1, static_cast<int32_t>(hc_dim), 0, 0);
          CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }
        const size_t n_hc_bytes = static_cast<size_t>(N) * hc_dim * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_anchor, d_anchor, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
        CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_prev, d_s0,     n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
        if (target_T >= 3 && eng->loop_pack.d_s_first) {
          CUDA_CHECK(cudaMemcpyAsync(eng->loop_pack.d_s_first, d_s0, n_hc_bytes, cudaMemcpyDeviceToDevice, eng->stream));
        }
      }
      // 3. Restore ONLY Coda at pos0 (leaving L0..27 untouched at pos0 + N!)
      stash_or_restore_pass0(eng, slot_id, pos0, lin_coda_first, eng->cfg.n_linear,
                             full_coda_first, eng->cfg.n_full, false, true, eng->stream);
      eng->h_b_pos_pinned[0] = pos0;
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos, eng->h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      // 4. Run Half-Verify (loop_half_mode = 2, lm_mode = 4 -> writes all [N, vocab] FP32 d_logits!)
      eng->set_slot_loop_passes(slot_id, target_T);
      eng->enqueue_cuda_forward_batch(
          N, /*lm_mode=*/4, /*save_ver=*/false, false, true, N, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*half_mode=*/2);
      CUDA_CHECK(cudaMemcpyAsync(out_logits_f32, eng->d_logits,
                                 static_cast<size_t>(N) * eng->cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    return N;
  }
};

}  // namespace strata

#endif  // STRATA_GPU
