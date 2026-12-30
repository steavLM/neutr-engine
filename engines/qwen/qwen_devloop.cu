// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 6: qwen_devloop.cu — MTP/conditional-WHILE kernels, gdn_tc_wy dispatch,
// SDL history kernels, loop conditional halt graphs, verify/spec/batch/PHOTON,
// late loop/checkpoint includes, and per-engine SDL/LoopD/Sparse state maps.
// Original strata_qwen38_flash.cu ranges:
//   L7662-L7789, L7840-L8022, L24595-L26351, L27049-L34601, L40784-L40789, L40819-L40903.

#ifdef QWEN_FLASH_SEC_DEVLOOP_KERNELS
#ifdef STRATA_GPU
// V8 Level 2/4: Record MTP draft token(s) on GPU and advance d_mtp_pos inside a single fused K-step CUDA Graph!
__global__ __launch_bounds__(32)
void k_mtp_record_and_advance(const int32_t* __restrict__ d_draft_tok,
                              int32_t* __restrict__ d_draft_buf,
                              int32_t* __restrict__ d_pos,
                              int32_t step_j,
                              int32_t pos_delta,
                              const int32_t* __restrict__ d_draft_tok2 = nullptr,
                              int32_t alt_slot = -1) {
  if (threadIdx.x == 0) {
    d_draft_buf[step_j] = d_draft_tok[0];
    if (d_draft_tok2 != nullptr && alt_slot >= 0) {
      d_draft_buf[alt_slot] = d_draft_tok2[0];
    }
    if (pos_delta != 0) d_pos[0] += pos_delta;
  }
}

__global__ __launch_bounds__(32)
void k_mtp_seed_alt_from_buf(const int32_t* __restrict__ d_draft_buf,
                             int32_t alt_slot,
                             int32_t* __restrict__ d_mtp_toks,
                             int32_t* __restrict__ d_pos,
                             int32_t pos_delta) {
  if (threadIdx.x == 0) {
    d_mtp_toks[0] = d_draft_buf[alt_slot];
    if (pos_delta != 0) d_pos[0] += pos_delta;
  }
}

__global__ __launch_bounds__(64)
void k_mtp_record_batch_and_advance(const int32_t* __restrict__ d_draft_tok,
                                    int32_t* __restrict__ d_draft_buf,
                                    int32_t* __restrict__ d_b_pos,
                                    int32_t B, int32_t step_j, int32_t advance_pos,
                                    const float* __restrict__ d_step_prob = nullptr,
                                    float* __restrict__ d_prob_buf = nullptr) {
  const int b = threadIdx.x;
  if (b < B) {
    d_draft_buf[step_j * B + b] = d_draft_tok[b];
    if (d_step_prob && d_prob_buf) d_prob_buf[step_j * B + b] = d_step_prob[b];
    if (advance_pos) d_b_pos[b] += 1;
  }
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
// V12.8/V13.0 On-device CUDA Conditional Graph (cudaGraphCondTypeWhile) control block for Batched MTP early exit (B <= 64)!
// 100% bit-exact with host confidence gating: exits as soon as all non-suffix slots drop below batch_spec_min_p.
struct BatchMtpCondCtl {
  int32_t  B;
  int32_t  K;
  int32_t  step;
  int32_t  min_k;
  float    min_p;
  uint64_t alive_mask;
  float    cum_p[64];
};

static inline cudaError_t strata_graph_add_node(cudaGraphNode_t* out, cudaGraph_t g, const cudaGraphNode_t* deps,
                                                size_t ndep, cudaGraphNodeParams* np) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
  return cudaGraphAddNode(out, g, deps, nullptr, ndep, np);
#else
  return cudaGraphAddNode(out, g, deps, ndep, np);
#endif
}

__global__ __launch_bounds__(64)
void k_mtp_chain_cond_seed(BatchMtpCondCtl* __restrict__ ctl, cudaGraphConditionalHandle h) {
  const int tid = threadIdx.x;
  if (tid < 64) ctl->cum_p[tid] = 1.0f;
  if (tid == 0) {
    ctl->step = 0;
    cudaGraphSetConditional(h, (ctl->K > 0) ? 1u : 0u);
  }
}

__global__ __launch_bounds__(64)
void k_mtp_record_batch_cond_step(const int32_t* __restrict__ d_draft_tok,
                                  const float* __restrict__ d_step_prob,
                                  int32_t* __restrict__ d_draft_buf,
                                  float* __restrict__ d_prob_buf,
                                  int32_t* __restrict__ d_b_pos,
                                  BatchMtpCondCtl* __restrict__ ctl,
                                  cudaGraphConditionalHandle h) {
  const int b = threadIdx.x;
  const int wid = b >> 5;
  const int32_t B = ctl->B;
  const int32_t K = ctl->K;
  const int32_t j = ctl->step;
  bool alive = false;
  if (b < B) {
    d_draft_buf[j * B + b] = d_draft_tok[b];
    const float p = d_step_prob[b];
    d_prob_buf[j * B + b] = p;
    const float cp = ctl->cum_p[b] * p;
    ctl->cum_p[b] = cp;
    alive = ((ctl->alive_mask & (1ULL << b)) != 0ULL);
    if (alive && j >= ctl->min_k) {
      if ((ctl->min_p < 0.0f && cp < -ctl->min_p) ||
          (ctl->min_p > 0.0f && p  <  ctl->min_p)) {
        alive = false;
      }
    }
  }
  __shared__ uint32_t s_wmask[2];
  const uint32_t wmask = __ballot_sync(0xFFFFFFFFu, b < B && alive);
  if ((b & 31) == 0) s_wmask[wid] = wmask;
  __syncthreads();
  const uint64_t next_mask = static_cast<uint64_t>(s_wmask[0]) | (static_cast<uint64_t>(s_wmask[1]) << 32);
  const bool keep_going = (j + 1 < K) && (next_mask != 0ULL);
  if (b < B) {
    if (keep_going) {
      d_b_pos[b] += 1;
    } else {
      for (int32_t jj = j + 1; jj < K; ++jj) {
        d_prob_buf[jj * B + b] = 0.0f;
      }
    }
  }
  if (b == 0) {
    ctl->step = j + 1;
    ctl->alive_mask = next_mask;
    cudaGraphSetConditional(h, keep_going ? 1u : 0u);
  }
}
#endif

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DEVLOOP_KERNELS

#ifdef QWEN_FLASH_SEC_DEVLOOP_WY_SDL
namespace strata {

static inline bool strata_no_f16in_m23() {
  static const bool v = []() {
    const char* ev = getenv("STRATA_NO_F16IN_M23");
    return (ev && atoi(ev) != 0);
  }();
  return v;
}

static inline bool strata_df2_tap_f32_enabled() {
  static const bool v = []() {
    const char* ev = getenv("STRATA_DF2_TAP_F32");
    return (ev && atoi(ev) != 0);
  }();
  return v;
}

#ifdef STRATA_GPU
// Tap single-stream [M, H] FP16 attn_hyper_connection.mix output (d_hc_gate) -> d_feat_buf[m, slot, H]
__global__ __launch_bounds__(256)
void k_df2_tap_f16(
    const __half* __restrict__ src_f16,
    float* __restrict__ dst_feat,
    int32_t M, int32_t slot, int32_t n_extract, int32_t H) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  const int m = blockIdx.y;
  if (c >= H || m >= M) return;
  dst_feat[(static_cast<size_t>(m) * n_extract + slot) * H + c] =
      __half2float(__ldg(src_f16 + static_cast<size_t>(m) * H + c));
}

// [Galaxy G5.1] 0.0 KL Tensor-Core Chunked-GDN WY64 Prefill gate:
//   Default = 2 (WY64-BF16-P2 Ozaki-2, cos=1.000000000, +4.23% 16K prefill, 0.0 KL).
//   Kill-switch: STRATA_GDN_TC_WY=0; opt-in 1-pass: STRATA_GDN_TC_WY=1.
static inline int32_t strata_gdn_tc_wy_mode() {
  static const int32_t mode = []() {
    const char* ev = getenv("STRATA_GDN_TC_WY");
    if (!ev || !ev[0]) return 2;
    const int32_t m = atoi(ev);
    return (m == 0 || m == 1 || m == 2) ? m : 2;
  }();
  return mode;
}

template <int IO_MODE>
static inline void strata_dispatch_gdn_tc_wy_bt64(
    int32_t mode,
    const void* qkv_act, const float* beta_raw, const float* alpha_raw,
    const float* ssm_dt, const float* ssm_a, __nv_bfloat16* state_S,
    void* gdn_out, int32_t conv_dim, int32_t Hk, int32_t Hv, int32_t M,
    cudaStream_t stream) {
  if (mode >= 2) {
    CUDA_CHECK((strata::gdn_tc_wy::launch_gdn_tc_wy_bt64<IO_MODE, 2>(
        qkv_act, beta_raw, alpha_raw, ssm_dt, ssm_a, state_S, gdn_out,
        conv_dim, Hk, Hv, M, stream)));
  } else {
    CUDA_CHECK((strata::gdn_tc_wy::launch_gdn_tc_wy_bt64<IO_MODE, 1>(
        qkv_act, beta_raw, alpha_raw, ssm_dt, ssm_a, state_S, gdn_out,
        conv_dim, Hk, Hv, M, stream)));
  }
}

// [Wave 11 / H1] Non-devloop per-slot SpecDec++ lenient acceptance with streak clamping + /health telemetry.
__global__ __launch_bounds__(64)
void k_hd_nondevloop_streak_accept(
    int32_t        B,
    int32_t        S_uniform,
    const int32_t* __restrict__ d_tok_off,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_ver_row_draft_tok,
    const float*   __restrict__ d_row_max_l,
    const int32_t* __restrict__ d_row_argmax,
    const float*   __restrict__ d_row_log_z,
    const float*   __restrict__ d_row_draft_l,
    int32_t        tree_alt_start,
    int32_t        tree_alt_k,
    int32_t        tree_alt_tok0,
    strata::hyperdrive::HyperdriveSpecConfig cfg,
    strata::hyperdrive::HyperdriveStreakState*   __restrict__ streak_state,
    strata::hyperdrive::HyperdriveSpecTelemetry* __restrict__ tel,
    int32_t*       __restrict__ d_ver_accepted) {
  const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (b >= B) return;
  const int32_t m0 = (d_tok_off != nullptr) ? d_tok_off[b] : (b * S_uniform);
  const int32_t m1 = (d_tok_off != nullptr) ? d_tok_off[b + 1] : ((b + 1) * S_uniform);
  const int32_t sid_raw = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const int32_t sid = (sid_raw >= 0 && sid_raw < strata::hyperdrive::kHdMaxSlots)
                          ? sid_raw
                          : (b & (strata::hyperdrive::kHdMaxSlots - 1));
  const int32_t kb = (b == 0 && tree_alt_start > 0) ? (tree_alt_start - 1) : (m1 - m0 - 1);
  int32_t cur_streak = (streak_state != nullptr) ? streak_state->streak[sid] : 0;
  const int32_t max_streak = cfg.lenient_max_streak;

  bool all_acc = true;
  int32_t fail_j = kb;
  for (int32_t j = 0; j < kb; ++j) {
    const int32_t mr = m0 + j;
    const int32_t dt = d_ver_row_draft_tok[mr];
    float dnll = 0.0f;
    uint32_t dflags = 0u;
    const int32_t st = strata::hyperdrive::hd_eval_greedy_or_lenient(
        dt, d_row_argmax[mr], d_row_max_l[mr], d_row_draft_l[mr], d_row_log_z[mr],
        cfg, max_streak, cur_streak, dnll, &dflags);
    d_ver_accepted[mr] = (st != 0) ? 1 : 0;
    strata::hyperdrive::hd_telemetry_record_accept(tel, st, dnll, dflags);
    if (st == 0) {
      all_acc = false;
      fail_j = j;
      for (int32_t j2 = j + 1; j2 < kb; ++j2) d_ver_accepted[m0 + j2] = 0;
      break;
    }
  }
  d_ver_accepted[m0 + kb] = 0;
  if (all_acc) {
    cur_streak = 0;
  } else if (b == 0 && tree_alt_start > 0 && tree_alt_k > 0) {
    if (fail_j == 0 && d_row_argmax[m0] == tree_alt_tok0) {
      cur_streak = 0;
      for (int32_t j = 0; j < tree_alt_k - 1; ++j) {
        const int32_t mr = tree_alt_start + j;
        const int32_t dt = d_ver_row_draft_tok[mr];
        float dnll = 0.0f;
        uint32_t dflags = 0u;
        const int32_t st = strata::hyperdrive::hd_eval_greedy_or_lenient(
            dt, d_row_argmax[mr], d_row_max_l[mr], d_row_draft_l[mr], d_row_log_z[mr],
            cfg, max_streak, cur_streak, dnll, &dflags);
        d_ver_accepted[mr] = (st != 0) ? 1 : 0;
        strata::hyperdrive::hd_telemetry_record_accept(tel, st, dnll, dflags);
        if (st == 0) {
          for (int32_t j2 = j + 1; j2 < tree_alt_k - 1; ++j2) d_ver_accepted[tree_alt_start + j2] = 0;
          break;
        }
      }
      d_ver_accepted[tree_alt_start + tree_alt_k - 1] = 0;
      cur_streak = 0;
    } else {
      for (int32_t j = 0; j < tree_alt_k; ++j) d_ver_accepted[tree_alt_start + j] = 0;
    }
  }
  if (streak_state != nullptr) streak_state->streak[sid] = cur_streak;
}


// [W7-A] Per-slot on-device GPU suffix history ring constants & host-driven append kernels (strictly per-request)
static constexpr int32_t kSdlHistCap  = 4096;
static constexpr int32_t kSdlHistMask = kSdlHistCap - 1;

__global__ __launch_bounds__(256)
void k_sdl_hist_append_span(
    const int32_t* __restrict__ d_src,
    int32_t cnt,
    int32_t start_pos,
    int32_t sid,
    int32_t slot_cap,
    int32_t* __restrict__ d_hist_toks,
    int32_t* __restrict__ d_hist_len) {
  if (sid < 0 || sid >= slot_cap || cnt <= 0 || !d_src || !d_hist_toks || !d_hist_len) return;
  __shared__ int32_t s_base;
  if (threadIdx.x == 0) {
    int32_t hlen = d_hist_len[sid];
    if (hlen < 0) hlen = 0;
    int32_t base = hlen;
    if (start_pos >= 0 && start_pos < hlen && (hlen - start_pos) < kSdlHistCap) {
      base = start_pos;
    }
    s_base = base;
  }
  __syncthreads();
  const int32_t base = s_base;
  int32_t* ring = d_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < cnt; i += 256) {
    ring[(base + i) & kSdlHistMask] = d_src[i];
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    d_hist_len[sid] = base + cnt;
  }
}

__global__ __launch_bounds__(32)
void k_sdl_hist_append_step_batch(
    const int32_t* __restrict__ d_packed,  // [n_slots, stride]: [sid, cur_tok, pos0, m_acc, emitted[0..m_acc-1]]
    int32_t stride,
    int32_t n_slots,
    int32_t slot_cap,
    int32_t* __restrict__ d_hist_toks,
    int32_t* __restrict__ d_hist_len) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (threadIdx.x != 0 || b >= n_slots || !d_packed || !d_hist_toks || !d_hist_len) return;
  const int32_t* rec = d_packed + static_cast<size_t>(b) * stride;
  const int32_t sid     = rec[0];
  const int32_t cur_tok = rec[1];
  const int32_t pos0    = rec[2];
  const int32_t m_acc   = rec[3];
  if (sid < 0 || sid >= slot_cap || m_acc <= 0) return;
  int32_t* ring = d_hist_toks + static_cast<size_t>(sid) * kSdlHistCap;
  int32_t hlen = d_hist_len[sid];
  if (hlen < 0) hlen = 0;
  if (hlen <= pos0 && cur_tok >= 0) {
    ring[hlen & kSdlHistMask] = cur_tok;
    hlen += 1;
  }
  for (int32_t j = 0; j < m_acc; ++j) {
    ring[hlen & kSdlHistMask] = rec[4 + j];
    hlen += 1;
  }
  d_hist_len[sid] = hlen;
}

#endif  // STRATA_GPU (closed original L7842/L1424)
}  // namespace strata
#endif  // QWEN_FLASH_SEC_DEVLOOP_WY_SDL

#ifdef QWEN_FLASH_SEC_DEVLOOP_COND_MTP
#ifdef STRATA_GPU
  // [GCPU Upgrade #1] CUDA 12.4+ Conditional-IF Zero-CPU-Sync Adaptive Loop-Halt Graph helper.
  // Captures and replays a nested IF-gate cascade (passes 0..2 -> IF(p=3) -> ... -> IF(p=T-1) -> LoopCD+Coda+Head)
  // via `loop_cond_pool.capture_loop_halt_cascade(...)` with ZERO host sync stalls.
  // Returns true iff the conditional graph launched cleanly; returns false to trigger seamless eager fallback!
  template <typename PreHookFn>
  bool try_launch_loop_cond_halt_graph(
      uint8_t kind,
      int32_t eff_loop_T,
      int32_t M,
      uint32_t key_flags,
      int32_t lm_mode,
      bool save_verify_bufs,
      bool save_mtp_rin,
      bool batch_seqs,
      int32_t seqs_S,
      int32_t tree_alt_start,
      int32_t ragged_B,
      int32_t loop_T_override,
      PreHookFn&& pre_hook_fn) {
#if STRATA_HAS_LOOP_COND_GRAPH
    if (!loop_cond_halt_graph_eligible(eff_loop_T, M)) return false;
    const bool use_per_pass_eps =
        loop_pack.use_per_pass_halt_eps && (loop_pack.d_halt_eps_by_pass != nullptr);
    const uint32_t eff_key_flags = key_flags | (use_per_pass_eps ? (1u << 29) : 0u);
    const uint64_t key = strata::StrataLoopCondGraphPool::make_key(kind, eff_loop_T, M, eff_key_flags);
    if (loop_cond_failed_keys.find(key) != loop_cond_failed_keys.end()) return false;

    if (!loop_cond_pool.has_exec(key)) {
      if (!loop_cond_ctrl.ready()) {
        (void)loop_cond_ctrl.init();
      }
      constexpr int32_t kFirstHaltPass = 2;
      const float* d_eps_by_pass = use_per_pass_eps ? loop_pack.d_halt_eps_by_pass : nullptr;
      const strata::LoopCondError_t cap_err = loop_cond_pool.capture_loop_halt_cascade(
          key,
          stream,
          eff_loop_T,
          kFirstHaltPass,
          loop_pack.d_tok_vel,
          M,
          loop_pack.halt_eps,
          loop_cond_ctrl.device_halted_pass(),
          /*prelude_and_initial_fn=*/
          [&](cudaStream_t /*cap_st*/) {
            pre_hook_fn();
            LoopCondStageSpec st1{};
            st1.mode           = 1;
            st1.pass_idx       = kFirstHaltPass;
            st1.emit_vel_after = true;
            enqueue_cuda_forward_batch(
                M, lm_mode, save_verify_bufs, save_mtp_rin,
                batch_seqs, seqs_S, tree_alt_start, false, ragged_B,
                nullptr, nullptr, -1, nullptr, nullptr, nullptr,
                loop_T_override, nullptr, 0, nullptr, 0, nullptr, &st1);
          },
          /*extra_pass_fn=*/
          [&](cudaStream_t /*cap_st*/, int32_t pass_idx, bool has_next_gate) {
            LoopCondStageSpec st2{};
            st2.mode           = 2;
            st2.pass_idx       = pass_idx;
            st2.emit_vel_after = has_next_gate;
            enqueue_cuda_forward_batch(
                M, lm_mode, save_verify_bufs, save_mtp_rin,
                batch_seqs, seqs_S, tree_alt_start, false, ragged_B,
                nullptr, nullptr, -1, nullptr, nullptr, nullptr,
                loop_T_override, nullptr, 0, nullptr, 0, nullptr, &st2);
          },
          /*coda_and_head_fn=*/
          [&](cudaStream_t /*cap_st*/) {
            LoopCondStageSpec st3{};
            st3.mode           = 3;
            st3.pass_idx       = 0;
            st3.emit_vel_after = false;
            enqueue_cuda_forward_batch(
                M, lm_mode, save_verify_bufs, save_mtp_rin,
                batch_seqs, seqs_S, tree_alt_start, false, ragged_B,
                nullptr, nullptr, -1, nullptr, nullptr, nullptr,
                loop_T_override, nullptr, 0, nullptr, 0, nullptr, &st3);
          },
          /*release_template_graph=*/true,
          d_eps_by_pass);

      if (cap_err != strata::kLoopCondOk) {
        (void)cudaGetLastError();
        loop_cond_failed_keys.emplace(key, static_cast<uint8_t>(1));
        fprintf(stderr,
                "[STRATA-LOOP] WARNING: Conditional-IF halt graph capture failed "
                "(kind=%u T=%d M=%d err=%d inst_res=%d); falling back to eager halt\n",
                static_cast<unsigned>(kind), eff_loop_T, M,
                static_cast<int>(cap_err), loop_cond_pool.last_instantiate_result());
        return false;
      }
      fprintf(stderr,
              "[STRATA-LOOP] Captured CUDA 12.4+ Conditional-IF zero-sync halt graph "
              "T=%d M=%d kind=%u gates=%d mode=%s eps=%.4f\n",
              eff_loop_T, M, static_cast<unsigned>(kind),
              eff_loop_T - 1 - kFirstHaltPass,
              use_per_pass_eps ? "weitzman_per_pass" : "scalar",
              static_cast<double>(loop_pack.halt_eps));
    }

    const strata::LoopCondError_t launch_err = loop_cond_pool.launch(key, stream);
    if (launch_err != strata::kLoopCondOk) {
      (void)cudaGetLastError();
      loop_cond_pool.destroy_slot(key);
      loop_cond_failed_keys.emplace(key, static_cast<uint8_t>(1));
      fprintf(stderr,
              "[STRATA-LOOP] WARNING: Conditional-IF halt graph launch failed "
              "(kind=%u T=%d M=%d err=%d); falling back to eager halt\n",
              static_cast<unsigned>(kind), eff_loop_T, M, static_cast<int>(launch_err));
      return false;
    }
    return true;
#else
    (void)kind; (void)eff_loop_T; (void)M; (void)key_flags;
    (void)lm_mode; (void)save_verify_bufs; (void)save_mtp_rin;
    (void)batch_seqs; (void)seqs_S; (void)tree_alt_start;
    (void)ragged_B; (void)loop_T_override; (void)pre_hook_fn;
    return false;
#endif
  }

  // Enqueues MTP Layer 48 forward pass onto `stream`!
  // If kv_only == true: updates MTP KV cache for M rows [d_mtp_toks[0..M-1], d_mtp_rin[0..M-1]] at positions [d_mtp_pos..+M-1].
  // If kv_only == false (M == 1): runs full layer 48, updates d_mtp_rin[0] = R_out and d_mtp_toks[0] = draft_tok for self-recurrent chaining!
  void enqueue_cuda_mtp_forward(int32_t M, bool kv_only, bool save_top2 = false) {
    strata_ws_rank_slot() = ep_rank;
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int K_exp = cfg.n_experts_used;
    const auto& L = mtp_layer;
    const bool use_nv_m = (has_blackwell_fp4_tc && M >= dense_nvfp4_mma_min_m);
    const bool use_nv_mh = (has_blackwell_fp4_tc && M * hc >= dense_nvfp4_mma_min_m);

    // 1. Token embedding -> enorm + Q8_1/Q8x2 -> fc_emb -> d_mtp_e2 [M, H]
    k_embed_lookup_batch<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
        tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_mtp_toks, M, d_emb, nullptr, 1);
    if (kv_only && n_vis_in_mtp_chunk > 0 && d_vis_embeds_mtp != nullptr && d_vis_tok_idx_mtp != nullptr) {
      k_scatter_vision_embeds_hc<<<dim3((H + 255) / 256, n_vis_in_mtp_chunk), 256, 0, stream>>>(
          d_vis_embeds_mtp, d_vis_tok_idx_mtp, n_vis_in_mtp_chunk, M, H, 1, d_emb, nullptr, nullptr);
    }
    const bool need_q_en = (M < 12) && qtype_supports_dp4a(mtp_fc_emb.qtype);
    k_grouped_rmsnorm_q8_1_batch<<<dim3(1, M), 512, 0, stream>>>(
        d_emb, mtp_enorm, d_mtp_en, need_q_en ? q_mtp_en : Q8_1Mat{}, 1, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
    NVFP4Mat nv_en_u{};
    if (use_nv_m && mtp_fc_emb.qtype == GGML_NVFP4) {
      launch_quant_nvfp4(d_mtp_en, nv_mtp_en, H, M);
      nv_en_u = nv_mtp_en;
    }
    dispatch_gemm_q8_1_cuda(mtp_fc_emb, q_mtp_en, d_mtp_en, M, d_mtp_e2, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_en_u, dense_nvfp4_mma_min_m);

    // 2. Pooled hnorm across HC*H + Q8_1/Q8x2 -> fc_hid on M*HC rows -> d_mtp_h2 [M, hc, H]
    const bool need_q_hn = (M * hc < 12) && qtype_supports_dp4a(mtp_fc_hid.qtype);
    k_pooled_rmsnorm_q8_1_batch<<<M, 256, 0, stream>>>(
        d_mtp_rin, mtp_hnorm, d_mtp_hn, need_q_hn ? q_mtp_hn : Q8_1Mat{}, hc_dim, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
    Q8_1Mat q_hn_streams{q_mtp_hn.q, q_mtp_hn.q_lo, q_mtp_hn.ds32, H};
    NVFP4Mat nv_hn_u{};
    if (use_nv_mh && mtp_fc_hid.qtype == GGML_NVFP4) {
      launch_quant_nvfp4(d_mtp_hn, nv_mtp_hn, H, M * hc);
      nv_hn_u = nv_mtp_hn;
    }
    dispatch_gemm_q8_1_cuda(mtp_fc_hid, q_hn_streams, d_mtp_hn, M * hc, d_mtp_h2, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_hn_u, dense_nvfp4_mma_min_m);

    // 3. Combine R_mtp[m, s, i] = h2[m, s, i] + e2[m, i]
    k_mtp_eh_combine_batch<<<dim3((hc_dim + 255) / 256, M), 256, 0, stream>>>(d_mtp_h2, d_mtp_e2, d_mtp_r, H, hc, M);

    // 4. Layer 48 HC Attn Mix
    bool mtp_attn_fwht_ready = false;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, L.hc_attn_norm, L.hc_attn_down_i4h, L.hc_attn_up_i4h,
            kv_only ? nullptr : &L.hc_attn_inject, M, false, false, false, false,
            d_inject, kv_only, nullptr, false,
            kv_only ? nullptr : &L.hc_attn_inject_i4h, false,
            (M == 1) ? &mtp_attn_fwht_ready : nullptr))
#endif
    {
      launch_hc_mix_batch(d_mtp_r, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, kv_only ? nullptr : &L.hc_attn_inject, M);
    }
    const NVFP4Mat nv_mix_u = use_nv_m ? nv_mixed : NVFP4Mat{};

    // 5. Layer 48 Attention K/V (or fused Q+K+V on HIP M==1!) + store into MTP KV cache
    bool mtp_qkv_fused_hip = false;
#ifdef STRATA_HIP_AMD
    if (!kv_only && M == 1 && d_fp16_x != nullptr &&
        L.attn_q.qtype == GGML_I4_H && L.attn_k.qtype == GGML_I4_H && L.attn_v.qtype == GGML_I4_H &&
        L.attn_q.cols == H && L.attn_k.cols == H && L.attn_v.cols == H && (H & 255) == 0 &&
        (L.attn_q.row_bytes & 15) == 0 && (L.attn_k.row_bytes & 15) == 0 && (L.attn_v.row_bytes & 15) == 0) {
      if (!mtp_attn_fwht_ready) {
        const uint32_t gfw = static_cast<uint32_t>(((H >> 8) + 7) >> 3);
        k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, 1, H);
      }
      const uint32_t g_att_p = static_cast<uint32_t>(
          ((L.attn_q.rows + 7) >> 3) + ((L.attn_k.rows + 7) >> 3) + ((L.attn_v.rows + 7) >> 3));
      k_rdna35_attn_qkv_m1_i4h<<<g_att_p, 256, 0, stream>>>(
          L.attn_q.ptr, L.attn_q.rows, L.attn_q.row_bytes, d_attn_qfull,
          L.attn_k.ptr, L.attn_k.rows, L.attn_k.row_bytes, d_attn_k,
          L.attn_v.ptr, L.attn_v.rows, L.attn_v.row_bytes, d_attn_v,
          nullptr, 0, 0, nullptr, H, d_fp16_x);
      mtp_qkv_fused_hip = true;
    } else
#endif
    {
      const bool skip_kv_fwht = (mtp_attn_fwht_ready && L.attn_k.qtype == GGML_I4_H && L.attn_v.qtype == GGML_I4_H && (H & 255) == 0);
      dispatch_dual_gemm_q8_1_cuda(L.attn_k, d_attn_k, L.attn_v, d_attn_v, q_mixed, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_kv_fwht, nv_mix_u, dense_nvfp4_mma_min_m);
    }
    if (kv_only) {
      if (use_nvfp4_kv && d_mtp_kv_k_f8 && d_mtp_kv_v_f8 && d_mtp_kv_ksc_f4 && d_mtp_kv_vsc_f4) {
        k_attn_qk_norm_rope_store_nvfp4<<<dim3(Hkv, M), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4,
            d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, d_mtp_pos,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 1,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor,
            nullptr, nullptr, nullptr, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
      } else if (use_fp8_kv && d_mtp_kv_k_f8 && d_mtp_kv_v_f8) {
        k_attn_qk_norm_rope_store_fp8<<<dim3(Hkv, M), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, d_mtp_pos,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 1,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor,
            nullptr, nullptr, nullptr, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
      } else if (use_fp16_kv && d_mtp_kv_k_h && d_mtp_kv_v_h) {
        k_attn_qk_norm_rope_store_batch_fp16<<<dim3(Hkv, M), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_mtp_kv_k_h, d_mtp_kv_v_h, d_mtp_pos,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 1,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor, orig_max_pos, d_yarn_factor, d_mrope_pos_cur, d_single_rope_delta);
      } else {
        k_attn_qk_norm_rope_store_batch<<<dim3(Hkv, M), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_mtp_kv_k, d_mtp_kv_v, d_mtp_pos,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 1,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 0, d_mrope_pos_cur, d_single_rope_delta);
      }
      return;
    }

    // 6. Full Layer 48 Attention + MoE + Shared Expert + MTP Head + Shared LM Head (M == 1!)
    if (!mtp_qkv_fused_hip) {
      const bool skip_q_fwht = (mtp_attn_fwht_ready && L.attn_q.qtype == GGML_I4_H && (H & 255) == 0);
      dispatch_gemm_q8_1_cuda(L.attn_q, q_mixed, d_mixed, 1, d_attn_qfull, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_q_fwht);
    }
    const bool need_q_ao = qtype_supports_dp4a(L.attn_o.qtype);
    const bool use_mtp_qsa = (mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_mtp_qsa_sel_blks != nullptr && d_mtp_qsa_n_sel != nullptr);
    if (use_nvfp4_kv && d_mtp_kv_k_f8 && d_mtp_kv_v_f8 && d_mtp_kv_ksc_f4 && d_mtp_kv_vsc_f4) {
      k_attn_qk_norm_rope_store_nvfp4<<<dim3(Hq + Hkv, 1), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4,
          d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, d_mtp_pos,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor,
          nullptr, nullptr, nullptr, orig_max_pos, d_yarn_factor, nullptr, d_single_rope_delta);
      const bool gqa8_base_ok = (strata_gqa8_nvfp4_attn_enabled() && hd == 256 && Hkv > 0 && Hq == Hkv * 8);
      const int32_t ns = (gqa8_base_ok && d_splitk_ml)
          ? strata_gqa8_nvfp4_splitk(1, Hkv)
          : ((d_splitk_ml && cfg.max_context > 4096) ? kStrataSplitK : 1);
      const bool use_gqa8 = (gqa8_base_ok && (ns > 1 || !need_q_ao));
      if (use_gqa8) {
        if (use_mtp_qsa) {
          k_attn_gqa8_splitk_stage1_nvfp4<false, true, false><<<dim3(Hkv, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8,
              d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
              d_excess, d_tail, d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks,
              nullptr, nullptr, nullptr, d_mtp_qsa_tail0);
        } else {
          k_attn_gqa8_splitk_stage1_nvfp4<false, false, false><<<dim3(Hkv, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8,
              d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
              d_excess, d_tail);
        }
      } else if (use_mtp_qsa) {
        k_attn_gqa_splitk_stage1_nvfp4<false, true, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8,
            d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0, 0, 0,
            d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
            d_excess, d_tail, d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks,
            nullptr, nullptr, nullptr, d_mtp_qsa_tail0);
      } else {
        k_attn_gqa_splitk_stage1_nvfp4<false, false, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8,
            d_mtp_kv_ksc_f4, d_mtp_kv_vsc_f4, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0, 0, 0,
            d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
            d_excess, d_tail);
      }
      if (ns > 1) {
        k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
      }
    } else if (use_fp8_kv && d_mtp_kv_k_f8 && d_mtp_kv_v_f8) {
      k_attn_qk_norm_rope_store_fp8<<<dim3(Hq + Hkv, 1), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, d_mtp_pos,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor,
          nullptr, nullptr, nullptr, orig_max_pos, d_yarn_factor, nullptr, d_single_rope_delta);
      const int32_t ns = (d_splitk_ml && cfg.max_context > 4096) ? kStrataSplitK : 1;
#ifdef STRATA_HIP_AMD
      const int G_mtp = (Hkv > 0) ? (Hq / Hkv) : 0;
      const bool use_hip_mtp_gqa = (d_splitk_ml != nullptr && hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 && (G_mtp == 4 || G_mtp == 12));
      if (use_hip_mtp_gqa) {
        const int32_t ns_gqa = std::min<int32_t>(kStrataSplitK, 16);
        if (G_mtp == 12) {
          if (use_mtp_qsa) {
            k_rdna35_attn_gqa_splitk_decode<true, 12, true, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8,
                d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks, d_mtp_qsa_tail0);
          } else {
            k_rdna35_attn_gqa_splitk_decode<true, 12, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                d_attn_qrot, d_attn_qfull, nullptr, nullptr,
                d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8,
                d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
          }
        } else if (use_mtp_qsa) {
          k_rdna35_attn_gqa_splitk_decode<true, 4, true, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, nullptr, nullptr,
              d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8,
              d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
              d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks, d_mtp_qsa_tail0);
        } else {
          k_rdna35_attn_gqa_splitk_decode<true, 4, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, nullptr, nullptr,
              d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8,
              d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
        }
        k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns_gqa, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
      } else
#endif
      {
        if (use_mtp_qsa) {
          k_attn_gqa_splitk_stage1_fp8<false, true, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
              d_excess, d_tail, d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks,
              nullptr, nullptr, nullptr, d_mtp_qsa_tail0);
        } else {
          k_attn_gqa_splitk_stage1_fp8<false, false, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_f8, d_mtp_kv_v_f8, d_mtp_kv_ks_f8, d_mtp_kv_vs_f8, 0, 0, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
              d_excess, d_tail);
        }
        if (ns > 1) {
          k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
              d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
        }
      }
    } else if (use_fp16_kv && d_mtp_kv_k_h && d_mtp_kv_v_h) {
      k_attn_qk_norm_rope_store_batch_fp16<<<dim3(Hq + Hkv, 1), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_mtp_kv_k_h, d_mtp_kv_v_h, d_mtp_pos,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 0, yarn_factor, orig_max_pos, d_yarn_factor, nullptr, d_single_rope_delta);
      const int32_t ns = (d_splitk_ml && cfg.max_context > 4096) ? kStrataSplitK : 1;
#ifdef STRATA_HIP_AMD
      const int G_mtp = (Hkv > 0) ? (Hq / Hkv) : 0;
      const bool use_hip_mtp_gqa = (d_splitk_ml != nullptr && hd == 256 && Hkv > 0 && (Hq % Hkv) == 0 && (G_mtp == 4 || G_mtp == 12));
      if (use_hip_mtp_gqa) {
        const int32_t ns_gqa = std::min<int32_t>(kStrataSplitK, 16);
        if (G_mtp == 12) {
          if (use_mtp_qsa) {
            k_rdna35_attn_gqa_splitk_decode<false, 12, true, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h,
                nullptr, nullptr, nullptr, nullptr,
                d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
                d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks, d_mtp_qsa_tail0);
          } else {
            k_rdna35_attn_gqa_splitk_decode<false, 12, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
                d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h,
                nullptr, nullptr, nullptr, nullptr,
                d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
          }
        } else if (use_mtp_qsa) {
          k_rdna35_attn_gqa_splitk_decode<false, 4, true, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h,
              nullptr, nullptr, nullptr, nullptr,
              d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail,
              d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks, d_mtp_qsa_tail0);
        } else {
          k_rdna35_attn_gqa_splitk_decode<false, 4, false, false><<<dim3(Hkv, 1, ns_gqa), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h,
              nullptr, nullptr, nullptr, nullptr,
              d_mtp_pos, 1, Hq, Hkv, ns_gqa, cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_excess, d_tail);
        }
        k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns_gqa, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
      } else
#endif
      {
        if (use_mtp_qsa) {
          k_attn_gqa_splitk_stage1<__half, false, true, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
              d_excess, d_tail, d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, kQsaTopkBlks,
              nullptr, nullptr, nullptr, d_mtp_qsa_tail0);
        } else {
          k_attn_gqa_splitk_stage1<__half, false, false, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_mtp_kv_k_h, d_mtp_kv_v_h, 0, 0,
              d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
              d_excess, d_tail);
        }
        if (ns > 1) {
          k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
              d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
        }
      }
    } else {
      k_attn_qk_norm_rope_store_batch<<<dim3(Hq + Hkv, 1), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_mtp_kv_k, d_mtp_kv_v, d_mtp_pos,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps, 0,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 0, nullptr, d_single_rope_delta);
      if (use_splitk_attn && d_splitk_ml) {
        const int32_t ns = (cfg.max_context > 4096) ? kStrataSplitK : 1;
        k_attn_gqa_splitk_stage1<float, false><<<dim3(Hq, 1, ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_mtp_kv_k, d_mtp_kv_v, 0, 0,
            d_mtp_pos, nullptr, Hq, Hkv, hd, ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{},
            d_excess, d_tail);
        if (ns > 1) {
          k_attn_gqa_splitk_merge<false><<<dim3(Hq, 1), 256, 0, stream>>>(
              d_attn_qfull, d_splitk_ml, d_splitk_o, d_mtp_pos, Hq, hd, ns, 1, 0,
              cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_excess, d_tail);
        }
      } else {
        k_attn_gqa_softmax_gate_q8_1_batch<<<dim3(Hq, 1), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_mtp_kv_k, d_mtp_kv_v,
            d_attn_scores, d_attn_ctx, need_q_ao ? q_attn_ctx : Q8_1Mat{}, d_mtp_pos, Hq, Hkv, hd, cfg.max_context, 0,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
    }
    dispatch_gemm_q8_1_cuda(L.attn_o, q_attn_ctx, d_attn_ctx, 1, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x);

    k_hc_combine_batch<<<dim3((H + 255) / 256, 1), 256, 0, stream>>>(
        d_mtp_r, d_block_out, d_inject, H, hc, 1, cfg.is_neutr, d_tbl, d_excess, d_tail);

    bool mtp_ffn_fwht_ready = false;
    bool mtp_ffn_e4m3_ready = false;
    bool mtp_ffn_w3_e4m3_ready = false;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, L.hc_ffn_norm, L.hc_ffn_down_i4h, L.hc_ffn_up_i4h, &L.hc_ffn_inject, 1,
            false, false, false, false, d_inject, false, nullptr, false,
            &L.hc_ffn_inject_i4h, false, &mtp_ffn_fwht_ready))
#endif
    {
      launch_hc_mix_batch(d_mtp_r, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, 1,
                          false, false, false, false, nullptr, false, true, false, nullptr,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                          false, nullptr, &mtp_ffn_e4m3_ready, false, true, &mtp_ffn_w3_e4m3_ready);
    }

    const bool mtp_is_w3_moe =
        (is_w3_qtype(L.ffn_gate_exps.qtype) && is_w3_qtype(L.ffn_down_exps.qtype) &&
         d_w3_xq != nullptr && d_w3_hq != nullptr);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    const bool mtp1_w3_shexp_ov =
        (mtp_is_w3_moe && copy_stream != nullptr && d_w3_scratch_s2 != nullptr && mtp_ffn_w3_e4m3_ready &&
         is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype));
#else
    constexpr bool mtp1_w3_shexp_ov = false;
#endif
    if (mtp1_w3_shexp_ov) {
      CUDA_CHECK(cudaEventRecord(ev_router_done, stream));
      CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_done, 0));
      launch_shexp_batch(L, 1, copy_stream, true, false, false, false, false, nullptr, -1, 0.0f, nullptr, d_w3_xq, d_w3_xs, d_w3_scratch_s2);
      CUDA_CHECK(cudaEventRecord(ev_miss_dma_done, copy_stream));
    }

    bool mtp_rt_fused = false;
#ifdef STRATA_HIP_AMD
    static const bool hip_v18_rt_mtp = !(getenv("STRATA_HIP_V18_ROUTER") && atoi(getenv("STRATA_HIP_V18_ROUTER")) == 0) &&
                                       !(getenv("STRATA_HIP_ROUTER_Q8") && atoi(getenv("STRATA_HIP_ROUTER_Q8")) == 0);
    if (hip_v18_rt_mtp && !mtp_ffn_fwht_ready &&
        L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256 &&
        d_fp16_x != nullptr && d_moe_down_tmp != nullptr && (H & 255) == 0) {
      const size_t xi8_b = (static_cast<size_t>(H) + 255u) & ~size_t(255u);
      int8_t*   rt_xq = reinterpret_cast<int8_t*>(d_moe_down_tmp);
      _Float16* rt_xs = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_moe_down_tmp) + xi8_b);
      const uint32_t gfw = static_cast<uint32_t>(((H >> 8) + 7) >> 3);
      k_rdna35_fwht_f32_to_f16_and_q8_b256<<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, rt_xq, rt_xs, 1, H);
      mtp_ffn_fwht_ready = true;
      const int gx_rt = (L.ffn_gate_inp.rows + 3) >> 2;
      if (d_coop_cnt != nullptr && cfg.n_experts <= 512 && K_exp <= 16) {
        k_rdna35_router_gemv_i8_h256_sudot4_v18<1, true><<<gx_rt, 128, 0, stream>>>(
            L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
            rt_xq, rt_xs, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H,
            d_coop_cnt + 64, d_sel_ids, d_sel_weights, K_exp,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        mtp_rt_fused = true;
      } else {
        k_rdna35_router_gemv_i8_h256_sudot4_v18<1, false><<<gx_rt, 128, 0, stream>>>(
            L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
            rt_xq, rt_xs, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H);
      }
    } else if (L.ffn_gate_inp_q8 != nullptr && L.ffn_gate_inp_q8s != nullptr && L.ffn_gate_inp_q8_h256 &&
        d_fp16_x != nullptr && (H & 255) == 0) {
      if (!mtp_ffn_fwht_ready) {
        const uint32_t gfw = static_cast<uint32_t>(((H >> 8) + 7) >> 3);
        k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, 1, H);
        mtp_ffn_fwht_ready = true;
      }
      const int gx_rt = (L.ffn_gate_inp.rows + 7) >> 3;
      if (d_coop_cnt != nullptr && cfg.n_experts <= 512 && K_exp <= 16) {
        k_rdna35_router_gemv_i8_h256<1, true, false><<<gx_rt, 256, 0, stream>>>(
            L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
            d_fp16_x, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H,
            d_coop_cnt + 64, d_sel_ids, d_sel_weights, K_exp,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        mtp_rt_fused = true;
      } else {
        k_rdna35_router_gemv_i8_h256<1><<<gx_rt, 256, 0, stream>>>(
            L.ffn_gate_inp_q8, reinterpret_cast<const _Float16*>(L.ffn_gate_inp_q8s),
            d_fp16_x, 0, 1, d_router_logits, L.ffn_gate_inp.rows, H);
      }
    } else
#endif
    {
      dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mixed, d_mixed, 1, d_router_logits, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (mtp_ffn_e4m3_ready && L.ffn_gate_inp.qtype == GGML_FP8_MMA));
    }
    if (!mtp_rt_fused) {
      if (cfg.n_experts <= 256) { k_moe_router_softmax_topk_batch<256><<<1, 256, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail); } else { k_moe_router_softmax_topk_batch<512><<<1, 512, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail); }
    }

    const bool mtp_is_sub4 =
        (L.ffn_down_exps.qtype == GGML_I4_H || L.ffn_down_exps.qtype == GGML_Q3_H || L.ffn_down_exps.qtype == GGML_Q2_H ||
         L.ffn_down_exps.qtype == GGML_Q3_32 || L.ffn_down_exps.qtype == GGML_Q2_16);
    const Q8_1Mat mtp_act_q = (L.ffn_down_exps.qtype == GGML_NVFP4 || mtp_is_sub4) ? Q8_1Mat{} : q_moe_act;
#ifdef STRATA_HIP_AMD
    const bool mtp_fused_moe_shexp =
        (d_fp16_x != nullptr &&
         (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H) &&
         L.ffn_up_exps.qtype == L.ffn_gate_exps.qtype && L.ffn_down_exps.qtype == L.ffn_gate_exps.qtype &&
         L.ffn_gate_shexp.qtype == GGML_I4_H && L.ffn_up_shexp.qtype == GGML_I4_H && L.ffn_down_shexp.qtype == GGML_I4_H &&
         L.ffn_gate_shexp.rows == L.ffn_gate_exps.rows && L.ffn_gate_shexp.cols == L.ffn_gate_exps.cols &&
         L.ffn_down_shexp.rows == L.ffn_down_exps.rows && L.ffn_down_shexp.cols == L.ffn_down_exps.cols &&
         (L.ffn_gate_exps.cols & 127) == 0 && (L.ffn_down_exps.cols & 127) == 0 &&
         (L.ffn_gate_shexp.row_bytes & 15) == 0 && (L.ffn_up_shexp.row_bytes & 15) == 0 && (L.ffn_down_shexp.row_bytes & 15) == 0 &&
         scratch_max_m >= 2);
#else
    constexpr bool mtp_fused_moe_shexp = false;
#endif
    if (mtp_is_w3_moe) {
      const bool mtp_w3_fused = launch_w3_moe_layer(L, 1, K_exp, d_block_out, false, 0, mtp_ffn_w3_e4m3_ready);
      if (mtp1_w3_shexp_ov) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss_dma_done, 0));
      } else {
        launch_shexp_batch(L, 1);
      }
      k_moe_shexp_hc_combine<<<dim3(((H >> 2) + 127) / 128, 1), 128, 0, stream>>>(
          mtp_w3_fused ? d_block_out : d_moe_down_tmp,
          mtp_w3_fused ? nullptr : d_sel_weights,
          d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
          mtp_w3_fused ? 1 : K_exp, H, hc, 1, cfg.is_neutr, d_tbl, d_excess, d_tail);
    } else {
      dispatch_moe_gate_up_swiglu_m1_cuda(
          L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
          nullptr, nullptr, d_sel_ids, nullptr, K_exp, q_mixed, d_moe_act_f32, mtp_act_q,
          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed, d_fp16_x, mtp_ffn_fwht_ready,
          mtp_fused_moe_shexp ? &L.ffn_gate_shexp : nullptr,
          mtp_fused_moe_shexp ? &L.ffn_up_shexp : nullptr,
          mtp_fused_moe_shexp ? L.ffn_gate_inp_shexp : nullptr,
          mtp_fused_moe_shexp ? d_shexp_gate_s : nullptr);
      dispatch_moe_down_m1_cuda(
          L.ffn_down_exps, L.down_exp_bytes, nullptr, d_sel_ids, nullptr, K_exp,
          mtp_act_q, d_moe_down_tmp, stream, d_moe_act_f32, d_fp16_x,
          mtp_fused_moe_shexp ? &L.ffn_down_shexp : nullptr,
          mtp_fused_moe_shexp ? d_shexp_out : nullptr);
      if (!mtp_fused_moe_shexp) {
        launch_shexp_batch(L, 1);
      }

      k_moe_shexp_hc_combine<<<dim3(((H >> 2) + 127) / 128, 1), 128, 0, stream>>>(
          d_moe_down_tmp, d_sel_weights, d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
          K_exp, H, hc, 1, cfg.is_neutr, d_tbl, d_excess, d_tail);
    }

    // Final MTP head mix + draft lm_head (Wave V14 W2 98K shortlist + exact top-16 W3 rescore, or V8 shortlist!)
    // Target verification ALWAYS uses exact full lm_head -> 100% lossless greedy parity!
    bool mtp_head_fwht_ready = false;
    bool mtp_head_e4m3_ready = false;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, mtp_hc_head_norm, mtp_hc_head_down_i4h, mtp_hc_head_up_i4h, nullptr, 1,
            false, false, false, false, nullptr, true, nullptr, false,
            nullptr, false, &mtp_head_fwht_ready))
#endif
    {
      launch_hc_mix_batch(d_mtp_r, mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, nullptr, 1,
                          false, false, false, false, nullptr, false, true, false, nullptr,
                          nullptr, nullptr, nullptr, nullptr, nullptr, false, false, -1, false,
                          false, nullptr, &mtp_head_e4m3_ready, false, false, nullptr, false, false,
                          false, nullptr, mtp_hc_head_up_soa_ptr);
    }
    static const bool env_no_w2_draft_m1 = []() {
      const char* ev = getenv("STRATA_NO_W2_DRAFT");
      return (ev && atoi(ev) != 0);
    }();
    const bool use_w2_rescore =
        (!env_no_w2_draft_m1 && lm_head_w2_draft.ptr != nullptr &&
         (is_w3_qtype(lm_head.qtype) || lm_head.qtype == GGML_NVFP4) &&
         d_w2_s1_val != nullptr && d_w2_s1_idx != nullptr &&
         d_w2_top16_ids != nullptr && d_w2_top16_logits != nullptr);
    if (use_w2_rescore) {
      dispatch_gemm_q8_1_cuda(lm_head_w2_draft, q_mixed, d_mixed, 1, d_logits, 1.0f, stream, cublas, nullptr, d_fp16_x, (mtp_head_e4m3_ready && is_w3_qtype(lm_head_w2_draft.qtype)));
      k_w2_topk_stage1_batch<<<dim3(kW2TopkStage1Blocks, 1), 256, 0, stream>>>(
          d_logits, lm_head_w2_draft.rows, d_w2_s1_val, d_w2_s1_idx);
      k_w2_topk_stage2_batch<<<dim3(1, 1), 256, 0, stream>>>(
          d_w2_s1_val, d_w2_s1_idx, d_lm_head_w2_vmap, lm_head.rows, d_w2_top16_ids);
      if (lm_head.qtype == GGML_NVFP4) {
        k_mtp_top16_rescore_nvfp4<<<dim3(16, 1), 128, 0, stream>>>(
            lm_head.ptr, lm_head.row_bytes, d_w2_top16_ids, d_mixed, d_w2_top16_logits,
            1, lm_head.rows, lm_head.cols, 16,
            lm_head.p6_dense_active, lm_head.p6_dense_base_off, lm_head.uniform_s2);
      } else {
        const uint32_t* lm_p = nullptr;
        const uint8_t*  lm_s = nullptr;
        const float*    lm_rs = nullptr;
        int32_t lm_P = 3;
        uint32_t lm_lo = kW3LutLoMain, lm_hi = kW3LutHiMain;
        w3_mat_ptrs(lm_head, lm_p, lm_s, lm_rs, lm_P, lm_lo, lm_hi);
        k_mtp_top16_rescore_w3<<<dim3(16, 1), 128, 0, stream>>>(
            lm_p, lm_s, lm_rs, d_w2_top16_ids, d_mixed, nullptr, nullptr, d_w2_top16_logits,
            1, lm_head.rows, lm_head.cols, 16, lm_lo, lm_hi);
      }
      k_mtp_top16_pick_batch<<<dim3(1, 1), 32, 0, stream>>>(
          d_w2_top16_ids, d_w2_top16_logits, nullptr, 0,
          d_mtp_draft_tok, d_top1_prob, save_top2 ? d_mtp_draft_tok2 : nullptr,
          nullptr, nullptr, nullptr);
    } else {
      const bool use_short = (lm_head_mtp_short.ptr != nullptr && d_mtp_draft_vocab_map != nullptr);
      const RawMatrixDesc& draft_lm = use_short ? lm_head_mtp_short : (lm_head_mtp_nvfp4.ptr ? lm_head_mtp_nvfp4 : lm_head);
      const int32_t draft_v = draft_lm.rows;
      const int32_t* vmap = use_short ? d_mtp_draft_vocab_map : nullptr;
      const bool skip_draft_lm_fwht = (mtp_head_fwht_ready && draft_lm.qtype == GGML_I4_H && (draft_lm.cols & 255) == 0);
      if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(draft_lm.qtype)) launch_quant_q8_1(d_mixed, q_mixed, H, 1);  // [W7-A]
      dispatch_gemm_q8_1_cuda(draft_lm, q_mixed, d_mixed, 1, d_logits, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, skip_draft_lm_fwht);
      k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, 1), 256, 0, stream>>>(
          d_logits, draft_v, d_argmax_val, d_argmax_idx,
          save_top2 ? d_argmax_val2 : nullptr, save_top2 ? d_argmax_idx2 : nullptr);
      k_argmax_stage2_batch<<<dim3(1, 1), kArgmaxBlocks, 0, stream>>>(
          d_argmax_val, d_argmax_idx, d_mtp_draft_tok, vmap,
          save_top2 ? d_argmax_val2 : nullptr, save_top2 ? d_argmax_idx2 : nullptr,
          save_top2 ? d_mtp_draft_tok2 : nullptr);
    }

    // Self-recurrent handoff: d_mtp_rin[0] <- d_mtp_r[0], d_mtp_toks[0] <- d_mtp_draft_tok[0]!
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin, d_mtp_r, static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, d_mtp_draft_tok, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
  }

  // Batched MTP Layer 48 forward pass for B independent slots (`d_b_slot_ids[0..B-1]`, `d_b_pos[0..B-1]`)!
  // kv_only == true: supports any C <= kMaxBatchVerM catchup entries reading from `rin_src` (or `d_mtp_rin`).
  // kv_only == false: runs full Layer 48 + lm_head + argmax for B <= 8 slots with self-recurrent handoff (100% CUDA-Graph capturable!).
  void enqueue_cuda_mtp_forward_batch_seqs(
      int32_t B, bool kv_only, const float* rin_src = nullptr, bool compute_prob = false,
      bool use_spec_params = false, int32_t spec_step_idx = 0,
      int32_t* out_q_ids = nullptr, float* out_q_probs = nullptr, float* out_draft_q = nullptr) {
    strata_ws_rank_slot() = ep_rank;
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int K_exp = cfg.n_experts_used;
    const auto& L = mtp_layer;
    const size_t mtp_kv_hd_data = use_batch_nvfp4_kv ? static_cast<size_t>(hd >> 1) : static_cast<size_t>(hd);
    const size_t mtp_kv_seq_stride = static_cast<size_t>(cfg.max_context) * Hkv * mtp_kv_hd_data;
    const size_t mtp_kv_bsc_seq_stride = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
    const size_t mtp_kv_sc_seq_stride = static_cast<size_t>(cfg.max_context) * Hkv;
    const float* rin_in = rin_src ? rin_src : d_mtp_rin;
    const bool b_fast_q8 = (B >= 4);
    const Q8_1Mat q_mix_u  = b_fast_q8 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
    const Q8_1Mat q_attn_u = b_fast_q8 ? Q8_1Mat{q_attn_ctx.q, nullptr, q_attn_ctx.ds32, q_attn_ctx.cols} : q_attn_ctx;
    const int32_t mtp_nv_min_m = (!kv_only && has_blackwell_fp4_tc && B >= 8) ? 8 : dense_nvfp4_mma_min_m;
    const bool use_nv_b = (has_blackwell_fp4_tc && B >= mtp_nv_min_m);
    const bool use_nv_bh = (has_blackwell_fp4_tc && B * hc >= mtp_nv_min_m);
    const int32_t mtp_f16_max_b = 11;
    const bool use_mtp_f16_hc = (!kv_only && B >= 4 && B <= mtp_f16_max_b && all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && d_hc_gate != nullptr);  // [W7-A]

    // 1. Token embedding -> enorm -> fc_emb -> d_mtp_e2 [B, H]
    k_embed_lookup_batch<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
        tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_mtp_toks, B, d_emb, nullptr, 1);
    const bool need_q_en = (B < 12) && qtype_supports_dp4a(mtp_fc_emb.qtype);
    const Q8_1Mat q_en_u = b_fast_q8 ? Q8_1Mat{q_mtp_en.q, nullptr, q_mtp_en.ds32, q_mtp_en.cols} : q_mtp_en;
    k_grouped_rmsnorm_q8_1_batch<<<dim3(1, B), 512, 0, stream>>>(
        d_emb, mtp_enorm, d_mtp_en, need_q_en ? q_en_u : Q8_1Mat{}, 1, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
    NVFP4Mat nv_en_u{};
    if (use_nv_b && mtp_fc_emb.qtype == GGML_NVFP4) { launch_quant_nvfp4(d_mtp_en, nv_mtp_en, H, B); nv_en_u = nv_mtp_en; }
    dispatch_gemm_q8_1_cuda(mtp_fc_emb, q_en_u, d_mtp_en, B, d_mtp_e2, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_en_u, mtp_nv_min_m);

    // 2. Pooled hnorm -> fc_hid on B * hc rows -> d_mtp_h2 [B, hc, H]
    const bool need_q_hn = (B * hc < 12) && qtype_supports_dp4a(mtp_fc_hid.qtype);
    k_pooled_rmsnorm_q8_1_batch<<<B, 256, 0, stream>>>(
        rin_in, mtp_hnorm, d_mtp_hn, need_q_hn ? q_mtp_hn : Q8_1Mat{}, hc_dim, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
    Q8_1Mat q_hn_streams{q_mtp_hn.q, q_mtp_hn.q_lo, q_mtp_hn.ds32, H};
    NVFP4Mat nv_hn_u{};
    if (use_nv_bh && mtp_fc_hid.qtype == GGML_NVFP4) { launch_quant_nvfp4(d_mtp_hn, nv_mtp_hn, H, B * hc); nv_hn_u = nv_mtp_hn; }
    dispatch_gemm_q8_1_cuda(mtp_fc_hid, q_hn_streams, d_mtp_hn, B * hc, d_mtp_h2, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_hn_u, mtp_nv_min_m);

    // 3. Combine R_mtp[b, s, i] = h2[b, s, i] + e2[b, i]
    k_mtp_eh_combine_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_mtp_h2, d_mtp_e2, d_mtp_r, H, hc, B);

    // 4. Layer 48 HC Attn Mix (V12.8/V12.9/V14.6: fused E4M3 quant -> eliminates 3 quants/MTP step!)
    bool mtp_attn_h_ready = false;
    bool mtp_attn_e4m3_ready = false;
    __half* mtp_attn_h_ptr = nullptr;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, L.hc_attn_norm, L.hc_attn_down_i4h, L.hc_attn_up_i4h,
            kv_only ? nullptr : &L.hc_attn_inject, B, false, false, false, false,
            d_inject, kv_only, nullptr, false,
            kv_only ? nullptr : &L.hc_attn_inject_i4h, false, nullptr))
#endif
    launch_hc_mix_batch(d_mtp_r, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, kv_only ? nullptr : &L.hc_attn_inject, B, false, b_fast_q8,
                        false, false, nullptr, false, true, false, nullptr, nullptr, nullptr, nullptr,
                        mtp_attn_h_ptr, &mtp_attn_h_ready, use_mtp_f16_hc, false, -1, false,
                        false, nullptr, &mtp_attn_e4m3_ready);
    if (use_nv_b && B < dense_nvfp4_mma_min_m) { launch_quant_nvfp4(d_mixed, nv_mixed, H, B); }
    const NVFP4Mat nv_mix_u = use_nv_b ? nv_mixed : NVFP4Mat{};

    // 5. Layer 48 Attention K/V (or fused Q+K+V when !kv_only!) -> per-slot MTP KV pool
    const bool mtp_fused_qkv =
        (!kv_only && mtp_attn_h_ready && mtp_attn_h_ptr != nullptr &&
         L.attn_q.qtype == GGML_NVFP4 && L.attn_k.qtype == GGML_NVFP4 && L.attn_v.qtype == GGML_NVFP4 &&
         (L.attn_q.cols & 63) == 0 && (L.attn_q.row_bytes & 15) == 0 &&
         (L.attn_k.row_bytes & 15) == 0 && (L.attn_v.row_bytes & 15) == 0);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
    const bool mtp_fused_w3_qkv =
        (!kv_only && B <= 32 && d_fp16_x != nullptr &&
         is_w3_qtype(L.attn_q.qtype) && is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype) &&
         L.attn_q.qtype == L.attn_k.qtype && L.attn_q.qtype == L.attn_v.qtype &&
         (L.attn_q.rows & 31) == 0 && (L.attn_q.cols & 127) == 0 &&
         (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 127) == 0 &&
         (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 127) == 0);
    const bool mtp_fused_w3_kv =
        (kv_only && B <= 32 && d_fp16_x != nullptr &&
         is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype) &&
         L.attn_k.qtype == L.attn_v.qtype &&
         (L.attn_k.rows & 31) == 0 && (L.attn_k.cols & 127) == 0 &&
         (L.attn_v.rows & 31) == 0 && (L.attn_v.cols & 127) == 0);
#else
    constexpr bool mtp_fused_w3_qkv = false;
    constexpr bool mtp_fused_w3_kv  = false;
    (void)mtp_fused_w3_kv;
#endif
    if (mtp_fused_qkv) {
      dispatch_multi_nvfp4_f16in_cuda(
          &L.attn_q, d_attn_qfull, &L.attn_k, d_attn_k, &L.attn_v, d_attn_v, nullptr, nullptr,
          mtp_attn_h_ptr, B, 1.0f, stream);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
    } else if (mtp_fused_w3_qkv) {
      dispatch_w3_multi_decode_cuda(
          L.attn_q, d_attn_qfull, L.attn_k, d_attn_k, &L.attn_v, d_attn_v,
          d_mixed, B, stream, d_fp16_x, mtp_attn_e4m3_ready);
    } else if (mtp_fused_w3_kv) {
      dispatch_w3_multi_decode_cuda(
          L.attn_k, d_attn_k, L.attn_v, d_attn_v, nullptr, nullptr,
          d_mixed, B, stream, d_fp16_x, mtp_attn_e4m3_ready);
#endif
    } else {
      dispatch_dual_gemm_q8_1_cuda(L.attn_k, d_attn_k, L.attn_v, d_attn_v, q_mix_u, d_mixed, B, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (mtp_attn_e4m3_ready && is_w3_qtype(L.attn_k.qtype)), nv_mix_u, mtp_nv_min_m);
    }
    if (kv_only) {
      if (use_batch_nvfp4_kv && d_b_mtp_kv_k_f8 && d_b_mtp_kv_v_f8 && d_b_mtp_kv_ksc_f4 && d_b_mtp_kv_vsc_f4) {
        k_attn_qk_norm_rope_store_batch_seqs_nvfp4<<<dim3(Hkv, B), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4,
            d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0, d_b_pos, d_b_slot_ids,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 1, nullptr, nullptr, yarn_factor,
            nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      } else if (use_batch_fp8_kv && d_b_mtp_kv_k_f8 && d_b_mtp_kv_v_f8) {
        k_attn_qk_norm_rope_store_batch_seqs_fp8<<<dim3(Hkv, B), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_sc_seq_stride, 0, d_b_pos, d_b_slot_ids,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 1, nullptr, nullptr, yarn_factor,
            nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      } else if (use_batch_fp16_kv && d_b_mtp_kv_k_h && d_b_mtp_kv_v_h) {
        k_attn_qk_norm_rope_store_batch_seqs_fp16<<<dim3(Hkv, B), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_b_mtp_kv_k_h, d_b_mtp_kv_v_h, mtp_kv_seq_stride, 0, d_b_pos, d_b_slot_ids,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 1, nullptr, nullptr, yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      } else {
        k_attn_qk_norm_rope_store_batch_seqs<<<dim3(Hkv, B), 256, 0, stream>>>(
            nullptr, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
            nullptr, d_b_mtp_kv_k, d_b_mtp_kv_v, mtp_kv_seq_stride, 0, d_b_pos, d_b_slot_ids,
            Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 1, nullptr, nullptr, d_b_rope_delta);
      }
      return;
    }

    // 6. Full Layer 48 Attention + MoE + Shared Expert + MTP Head + Shared LM Head (B <= 32!)
    if (!mtp_fused_qkv && !mtp_fused_w3_qkv) {
      dispatch_gemm_q8_1_cuda(L.attn_q, q_mix_u, d_mixed, B, d_attn_qfull, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (mtp_attn_e4m3_ready && is_w3_qtype(L.attn_q.qtype)), nv_mix_u, mtp_nv_min_m);
    }
    const bool need_q_ao = (B < 12) && qtype_supports_dp4a(L.attn_o.qtype);
    const bool use_b_mtp_qsa =
        (mtp_qsa_share_enabled && batch_qsa_enabled && qsa_enabled && qsa_loaded &&
         d_b_mtp_qsa_sel_blks != nullptr && d_b_mtp_qsa_n_sel != nullptr);
    const int32_t mtp_ns = (d_splitk_ml && B <= 4 && cfg.max_context > 4096) ? std::min<int32_t>(kStrataSplitK, 4) : 1;
    if (use_batch_nvfp4_kv && d_b_mtp_kv_k_f8 && d_b_mtp_kv_v_f8 && d_b_mtp_kv_ksc_f4 && d_b_mtp_kv_vsc_f4) {
      k_attn_qk_norm_rope_store_batch_seqs_nvfp4<<<dim3(Hq + Hkv, B), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4,
          d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
          mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0, d_b_pos, d_b_slot_ids,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, nullptr, nullptr, yarn_factor,
          nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      const bool gqa8_base_ok = (strata_gqa8_nvfp4_attn_enabled() && hd == 256 && Hkv > 0 && Hq == Hkv * 8);
      const int32_t nv_mtp_ns = (gqa8_base_ok && d_splitk_ml && B <= kMaxSplitKM)
          ? strata_gqa8_nvfp4_splitk(B, Hkv)
          : mtp_ns;
      const bool use_gqa8 = (gqa8_base_ok && (nv_mtp_ns > 1 || !need_q_ao));
      if (use_gqa8) {
        if (use_b_mtp_qsa) {
          k_attn_gqa8_splitk_stage1_nvfp4<true, true, true><<<dim3(Hkv, B, nv_mtp_ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8,
              d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
              mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
              d_b_pos, d_b_slot_ids, Hq, Hkv, hd, nv_mtp_ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
              d_excess, d_tail, d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, kQsaTopkBlks,
              nullptr, nullptr, nullptr, d_b_mtp_qsa_tail0);
        } else {
          k_attn_gqa8_splitk_stage1_nvfp4<true, false, false><<<dim3(Hkv, B, nv_mtp_ns), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8,
              d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
              mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
              d_b_pos, d_b_slot_ids, Hq, Hkv, hd, nv_mtp_ns, 1, 0,
              cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, Q8_1Mat{},
              d_excess, d_tail);
        }
      } else if (use_b_mtp_qsa) {
        k_attn_gqa_splitk_stage1_nvfp4<true, true, true><<<dim3(Hq, B, nv_mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8,
            d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, nv_mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail, d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, kQsaTopkBlks,
            nullptr, nullptr, nullptr, d_b_mtp_qsa_tail0);
      } else {
        k_attn_gqa_splitk_stage1_nvfp4<true, false, false><<<dim3(Hq, B, nv_mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8,
            d_b_mtp_kv_ksc_f4, d_b_mtp_kv_vsc_f4, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_bsc_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, nv_mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail);
      }
      if (nv_mtp_ns > 1) {
        k_attn_gqa_splitk_merge<true><<<dim3(Hq, B), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, nv_mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
      }
    } else if (use_batch_fp8_kv && d_b_mtp_kv_k_f8 && d_b_mtp_kv_v_f8) {
      k_attn_qk_norm_rope_store_batch_seqs_fp8<<<dim3(Hq + Hkv, B), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
          mtp_kv_seq_stride, 0, mtp_kv_sc_seq_stride, 0, d_b_pos, d_b_slot_ids,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, nullptr, nullptr, yarn_factor,
          nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      if (use_b_mtp_qsa) {
        k_attn_gqa_splitk_stage1_fp8<true, true, true><<<dim3(Hq, B, mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail, d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, kQsaTopkBlks,
            nullptr, nullptr, nullptr, d_b_mtp_qsa_tail0);
      } else {
        k_attn_gqa_splitk_stage1_fp8<true, false, false><<<dim3(Hq, B, mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_f8, d_b_mtp_kv_v_f8, d_b_mtp_kv_ks_f8, d_b_mtp_kv_vs_f8,
            mtp_kv_seq_stride, 0, mtp_kv_sc_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail);
      }
      if (mtp_ns > 1) {
        k_attn_gqa_splitk_merge<true><<<dim3(Hq, B), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
      }
    } else if (use_batch_fp16_kv && d_b_mtp_kv_k_h && d_b_mtp_kv_v_h) {
      k_attn_qk_norm_rope_store_batch_seqs_fp16<<<dim3(Hq + Hkv, B), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_b_mtp_kv_k_h, d_b_mtp_kv_v_h, mtp_kv_seq_stride, 0, d_b_pos, d_b_slot_ids,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, nullptr, nullptr, yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      if (use_b_mtp_qsa) {
        k_attn_gqa_splitk_stage1<__half, true, true, true><<<dim3(Hq, B, mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_h, d_b_mtp_kv_v_h, mtp_kv_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail, d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, kQsaTopkBlks,
            nullptr, nullptr, nullptr, d_b_mtp_qsa_tail0);
      } else {
        k_attn_gqa_splitk_stage1<__half, true, false, false><<<dim3(Hq, B, mtp_ns), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k_h, d_b_mtp_kv_v_h, mtp_kv_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail);
      }
      if (mtp_ns > 1) {
        k_attn_gqa_splitk_merge<true><<<dim3(Hq, B), 256, 0, stream>>>(
            d_attn_qfull, d_splitk_ml, d_splitk_o, d_b_pos, Hq, hd, mtp_ns, 1, 0,
            cfg.is_neutr, d_tbl, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{}, d_excess, d_tail);
      }
    } else {
      k_attn_qk_norm_rope_store_batch_seqs<<<dim3(Hq + Hkv, B), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, L.attn_q_norm, L.attn_k_norm,
          d_attn_qrot, d_b_mtp_kv_k, d_b_mtp_kv_v, mtp_kv_seq_stride, 0, d_b_pos, d_b_slot_ids,
          Hq, Hkv, hd, cfg.rotary_dim, cfg.rope_theta, cfg.rms_eps,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 1, 0, nullptr, nullptr, d_b_rope_delta);
      if (use_splitk_attn) {
        k_attn_gqa_splitk_stage1<float, true><<<dim3(Hq, B, 1), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k, d_b_mtp_kv_v, mtp_kv_seq_stride, 0,
            d_b_pos, d_b_slot_ids, Hq, Hkv, hd, 1, 1, 0,
            cfg.is_neutr, d_tbl, d_splitk_ml, d_splitk_o, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{},
            d_excess, d_tail);
      } else {
        for (int32_t am = 0; am < B; am += kAttnScoreChunk) {
          const int32_t acnt = std::min(kAttnScoreChunk, B - am);
          k_attn_gqa_softmax_gate_q8_1_batch_seqs<<<dim3(Hq, acnt), 256, 0, stream>>>(
              d_attn_qrot, d_attn_qfull, d_b_mtp_kv_k, d_b_mtp_kv_v, mtp_kv_seq_stride, 0,
              d_attn_scores, d_attn_ctx, need_q_ao ? q_attn_u : Q8_1Mat{}, d_b_pos, d_b_slot_ids,
              Hq, Hkv, hd, cfg.max_context, cfg.is_neutr, d_tbl, d_excess, d_tail, 1, am);
        }
      }
    }
    NVFP4Mat nv_ao_u{};
    if (use_nv_b && L.attn_o.qtype == GGML_NVFP4) { launch_quant_nvfp4(d_attn_ctx, nv_attn_ctx, Hq * hd, B); nv_ao_u = nv_attn_ctx; }
    dispatch_gemm_q8_1_cuda(L.attn_o, q_attn_u, d_attn_ctx, B, d_block_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_ao_u, mtp_nv_min_m);

    bool mtp_ffn_mixed_h_ready = false;
    bool mtp_ffn_e4m3_ready = false;
    bool mtp_ffn_w3_e4m3_ready = false;
    bool mtp_ffn_xn_ready = false;
    bool mtp_ffn_e4m3_xn_ready = false;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (L.hc_ffn_down.qtype == GGML_FP8_MMA && L.hc_ffn_up.qtype == GGML_FP8_HC_UP &&
        B <= 32 && hc == 4 && (H & 31) == 0 && d_hc_gate != nullptr) {
      uint8_t* mtp_e4m3_q = reinterpret_cast<uint8_t*>(d_hc_gate);
      float*   mtp_e4m3_s = reinterpret_cast<float*>(mtp_e4m3_q + ((static_cast<size_t>(B) * hc_dim + 255u) & ~size_t(255u)));
      k_hc_combine_rmsnorm_f4_batch<<<dim3(hc, B), 128, 0, stream>>>(
          d_mtp_r, d_block_out, d_inject, L.hc_ffn_norm, d_xn, nullptr,
          H, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, false,
          nullptr, nullptr, nullptr, nullptr, false, mtp_e4m3_q, mtp_e4m3_s);
      mtp_ffn_xn_ready = true;
      mtp_ffn_e4m3_xn_ready = true;
    } else
#endif
    {
      k_hc_combine_batch<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
          d_mtp_r, d_block_out, d_inject, H, hc, B, cfg.is_neutr, d_tbl, d_excess, d_tail);
    }
    __half* mtp_ffn_mixed_h_ptr = use_mtp_f16_hc ? reinterpret_cast<__half*>(d_hc_gate) : nullptr;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, L.hc_ffn_norm, L.hc_ffn_down_i4h, L.hc_ffn_up_i4h, &L.hc_ffn_inject, B,
            false, false, false, false, d_inject, false, nullptr, false,
            &L.hc_ffn_inject_i4h, false, nullptr))
#endif
    launch_hc_mix_batch(d_mtp_r, L.hc_ffn_norm, L.hc_ffn_down, L.hc_ffn_up, &L.hc_ffn_inject, B, mtp_ffn_xn_ready, b_fast_q8,
                        false, false, nullptr, false, true, false, nullptr, nullptr, nullptr, nullptr,
                        mtp_ffn_mixed_h_ptr, &mtp_ffn_mixed_h_ready, use_mtp_f16_hc, false, -1, false,
                        false, nullptr, &mtp_ffn_e4m3_ready, mtp_ffn_e4m3_xn_ready, true, &mtp_ffn_w3_e4m3_ready);
    if (use_nv_b && B < dense_nvfp4_mma_min_m && (L.ffn_gate_shexp.qtype == GGML_NVFP4 || L.ffn_gate_exps.qtype == GGML_NVFP4)) {
      launch_quant_nvfp4(d_mixed, nv_mixed, H, B);
    }

    const bool mtp_b_w3_moe =
        (is_w3_qtype(L.ffn_gate_exps.qtype) && is_w3_qtype(L.ffn_down_exps.qtype) &&
         d_w3_xq != nullptr && d_w3_hq != nullptr);
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    const bool mtp_w3_shexp_early =
        (mtp_b_w3_moe && B <= 32 && cfg.exec_mode == 0 && copy_stream != nullptr &&
         d_w3_scratch_s2 != nullptr && mtp_ffn_w3_e4m3_ready &&
         is_w3_qtype(L.ffn_gate_shexp.qtype) && is_w3_qtype(L.ffn_up_shexp.qtype) && is_w3_qtype(L.ffn_down_shexp.qtype));
#else
    constexpr bool mtp_w3_shexp_early = false;
#endif
    const bool mtp_shexp_f16 =
        (!mtp_w3_shexp_early && mtp_ffn_mixed_h_ready && mtp_ffn_mixed_h_ptr != nullptr && B >= 4 && B <= 64 &&
         L.ffn_gate_shexp.qtype == GGML_NVFP4 && L.ffn_up_shexp.qtype == GGML_NVFP4 && L.ffn_down_shexp.qtype == GGML_NVFP4 &&
         (L.ffn_gate_shexp.cols & 63) == 0 && (L.ffn_down_shexp.cols & 63) == 0 && d_shexp_u != nullptr);
    const bool mtp_overlap_shexp = (cfg.exec_mode == 0 && copy_stream != nullptr && (mtp_w3_shexp_early || mtp_shexp_f16));
    if (mtp_w3_shexp_early) {
      CUDA_CHECK(cudaEventRecord(ev_router_done, stream));
      CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_done, 0));
      launch_shexp_batch(L, B, copy_stream, true, b_fast_q8, false, false, false, nullptr, -1, 0.0f, nullptr, d_w3_xq, d_w3_xs, d_w3_scratch_s2);
      CUDA_CHECK(cudaEventRecord(ev_miss_dma_done, copy_stream));
    }
    dispatch_gemm_q8_1_cuda(L.ffn_gate_inp, q_mix_u, d_mixed, B, d_router_logits, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, (mtp_ffn_e4m3_ready && L.ffn_gate_inp.qtype == GGML_FP8_MMA));
    if (mtp_overlap_shexp && !mtp_w3_shexp_early) {
      CUDA_CHECK(cudaEventRecord(ev_router_done, stream));
      CUDA_CHECK(cudaStreamWaitEvent(copy_stream, ev_router_done, 0));
      launch_shexp_batch(L, B, copy_stream, false, b_fast_q8, false, false, false, mtp_ffn_mixed_h_ptr);
      CUDA_CHECK(cudaEventRecord(ev_miss_dma_done, copy_stream));
    }
    // Wave V14.6 + W14-E: Keep B <= 4 MTP 100% uncapped; apply adaptive safety floor at B >= 12 unless STRATA_MOE_UNION_STRICT=1.
    static const bool mtp_union_strict = []() {
      const char* ev = getenv("STRATA_MOE_UNION_STRICT");
      return (ev && ev[0] && atoi(ev) != 0);
    }();
    constexpr int32_t kMtpCapPerReq = 10;
    constexpr int32_t kMtpCapMax    = 48;
    constexpr int32_t kMtpKeepCore  = 4;
    const int32_t eff_mtp_cap_max = (!mtp_union_strict && B >= 12)
        ? std::min<int32_t>(cfg.n_experts, std::max<int32_t>(kMtpCapMax, B * K_exp))
        : kMtpCapMax;
    const bool mtp_union_bypassed = (!mtp_union_strict && B >= 12 && eff_mtp_cap_max >= cfg.n_experts - 16);
    const bool mtp_use_union_cap =
        (!mtp_union_bypassed && mtp_b_w3_moe && moe_union_cap_per_req > 0 && B >= 5 && B <= 32 &&
         cfg.n_experts <= 512 && K_exp <= 16 &&
         d_union_cand_ids != nullptr && d_union_cand_p != nullptr && d_union_top10_sum != nullptr);
    int32_t mtp_w3_tile_hint = 0;
    bool mtp_w3_grp_ready = false;
    if (mtp_use_union_cap) {
      const int32_t eff_mtp_per_req = std::max<int32_t>(kMtpCapPerReq, (eff_mtp_cap_max + B - 1) / std::max<int32_t>(1, B));
      const int32_t mtp_cap = std::min<int32_t>(eff_mtp_cap_max, std::max<int32_t>(16, B * eff_mtp_per_req));
      mtp_w3_tile_hint = std::min<int32_t>(B * K_exp, mtp_cap + (B * K_exp) / 16);
      if (cfg.n_experts <= 256) { k_moe_router_softmax_topk_batch<256><<<B, 256, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr,
          0.0f, 1, 0, d_union_cand_ids, d_union_cand_p, d_union_top10_sum, kUnionCandC); } else { k_moe_router_softmax_topk_batch<512><<<B, 512, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr,
          0.0f, 1, 0, d_union_cand_ids, d_union_cand_p, d_union_top10_sum, kUnionCandC); }
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0)) || defined(STRATA_HIP_AMD)
      k_moe_union_cap_group_fused<<<1, 512, 0, stream>>>(
          d_union_cand_ids, d_union_cand_p, d_union_top10_sum, nullptr,
          d_sel_ids, d_sel_weights,
          d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
          B, B, cfg.n_experts, kUnionCandC, K_exp,
          eff_mtp_per_req, eff_mtp_cap_max, kMtpKeepCore, moe_union_beta);
      mtp_w3_grp_ready = true;
#else
      k_moe_union_cap_parseval<<<1, 512, 0, stream>>>(
          d_union_cand_ids, d_union_cand_p, d_union_top10_sum, nullptr,
          d_sel_ids, d_sel_weights,
          B, B, cfg.n_experts, kUnionCandC, K_exp,
          eff_mtp_per_req, eff_mtp_cap_max, kMtpKeepCore, moe_union_beta, nullptr);
#endif
    } else {
      if (cfg.n_experts <= 256) { k_moe_router_softmax_topk_batch<256><<<B, 256, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail); } else { k_moe_router_softmax_topk_batch<512><<<B, 512, 0, stream>>>(
          d_router_logits, d_sel_ids, d_sel_weights, cfg.n_experts, K_exp,
          cfg.is_neutr, d_tbl, d_excess, d_tail); }
    }

    const Q8_1Mat moe_q_in = (cfg.use_q8x2 == 1 && !b_fast_q8) ? q_mixed : Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
    const Q8_1Mat moe_q_ac_base = ((cfg.use_q8x2 == 1 || cfg.use_q8x2 == 3) && !b_fast_q8) ? q_moe_act : Q8_1Mat{q_moe_act.q, nullptr, q_moe_act.ds32, q_moe_act.cols};
    const bool mtp_b_sub4 =
        (L.ffn_down_exps.qtype == GGML_I4_H || L.ffn_down_exps.qtype == GGML_Q3_H || L.ffn_down_exps.qtype == GGML_Q2_H ||
         L.ffn_down_exps.qtype == GGML_Q3_32 || L.ffn_down_exps.qtype == GGML_Q2_16);
    const Q8_1Mat moe_q_ac = (L.ffn_down_exps.qtype == GGML_NVFP4 || mtp_b_sub4) ? Q8_1Mat{} : moe_q_ac_base;
    bool mtp_b_w3_fused = false;
    if (mtp_b_w3_moe) {
      mtp_b_w3_fused = launch_w3_moe_layer(L, B, K_exp, d_block_out, false, mtp_w3_tile_hint, mtp_ffn_w3_e4m3_ready, mtp_w3_grp_ready);
    } else if (B == 1) {
      dispatch_moe_gate_up_swiglu_m1_cuda(
          L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
          nullptr, nullptr, d_sel_ids, nullptr, K_exp, moe_q_in, d_moe_act_f32, moe_q_ac,
          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, d_mixed, d_fp16_x);
      dispatch_moe_down_m1_cuda(
          L.ffn_down_exps, L.down_exp_bytes, nullptr, d_sel_ids, nullptr, K_exp,
          moe_q_ac, d_moe_down_tmp, stream, d_moe_act_f32, d_fp16_x);
    } else {
      const bool is_nv_m = (L.ffn_gate_exps.qtype == GGML_NVFP4);
      const bool is_i4h_m = (L.ffn_gate_exps.qtype == GGML_I4_H || L.ffn_gate_exps.qtype == GGML_Q3_H || L.ffn_gate_exps.qtype == GGML_Q2_H);
      const int32_t m_mode = ((is_nv_m && B >= 4) || (is_i4h_m && B >= 12)) ? 1 : 0;
      const int32_t g_tile = (m_mode >= 1) ? 32 : 8;
      const int max_tiles = std::min(B * K_exp, cfg.n_experts + (B * K_exp) / g_tile);
      k_moe_group_entries<<<1, 256, 0, stream>>>(
          d_sel_ids, B * K_exp, cfg.n_experts, d_n_unique[0], d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], g_tile);
      const __half* mtp_b_x_h = mtp_ffn_mixed_h_ready ? mtp_ffn_mixed_h_ptr : nullptr;
#ifdef STRATA_HIP_AMD
      if (is_i4h_m && d_fp16_x != nullptr && (H & 127) == 0) {
        if (m_mode >= 1) {
          const size_t q_bytes = ((static_cast<size_t>(B) * H >> 1) + 15u) & ~size_t(15u);
          uint32_t* x_q = reinterpret_cast<uint32_t*>(d_fp16_x);
          _Float16* x_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + q_bytes);
          if ((H & 255) == 0) k_rdna35_quant_act_to_i4h_256_1sc<false><<<B, 256, 0, stream>>>(d_mixed, x_q, x_s, B, H);
          else                k_rdna35_quant_act_to_i4h_1sc<false><<<(B + 7) >> 3, 256, 0, stream>>>(d_mixed, x_q, x_s, B, H);
        } else {
          if ((H & 255) == 0) {
            const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(B) * (H >> 8) + 7) >> 3);
            k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, B, H);
          } else {
            const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(B) * (H >> 7) + 7) >> 3);
            k_rdna35_fwht_f32_to_f16_blk<128><<<gfw, 256, 0, stream>>>(d_mixed, d_fp16_x, B, H);
          }
        }
        mtp_b_x_h = d_fp16_x;
      }
#endif
      dispatch_moe_gate_up_swiglu_grouped_cuda(
          L.ffn_gate_exps, L.gate_exp_bytes, L.ffn_up_exps, L.up_exp_bytes,
          nullptr, nullptr, d_n_unique[0], max_tiles, d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0],
          K_exp, moe_q_in, d_moe_act_f32, moe_q_ac, B * K_exp, false,
          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, m_mode, d_mixed, NVFP4Mat{}, NVFP4Mat{},
          0, false, false, mtp_b_x_h);
      dispatch_moe_down_grouped_cuda(
          L.ffn_down_exps, L.down_exp_bytes, nullptr, d_n_unique[0], max_tiles,
          d_grp_eid[0], d_grp_off[0], d_grp_cnt[0], d_sorted_entry[0], moe_q_ac, d_moe_down_tmp, stream, m_mode, d_moe_act_f32,
          NVFP4Mat{}, nullptr, 0, nullptr, 0, false, nullptr, false, B * K_exp, false, d_fp16_x);
    }
    if (mtp_overlap_shexp) {
      CUDA_CHECK(cudaStreamWaitEvent(stream, ev_miss_dma_done, 0));
    } else {
      launch_shexp_batch(L, B, nullptr, false, b_fast_q8, false, false, false,
                         mtp_shexp_f16 ? mtp_ffn_mixed_h_ptr : nullptr);
    }

    bool mtp_head_xn_ready = false;
    bool mtp_head_e4m3_xn_ready = false;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (mtp_hc_head_down.qtype == GGML_FP8_MMA && mtp_hc_head_up.qtype == GGML_FP8_HC_UP &&
        B <= 32 && hc == 4 && (H & 31) == 0 && d_hc_gate != nullptr) {
      uint8_t* mh_e4m3_q = reinterpret_cast<uint8_t*>(d_hc_gate);
      float*   mh_e4m3_s = reinterpret_cast<float*>(mh_e4m3_q + ((static_cast<size_t>(B) * hc_dim + 255u) & ~size_t(255u)));
      const float* m_in = (mtp_b_w3_moe && mtp_b_w3_fused) ? d_block_out : d_moe_down_tmp;
      const float* m_w  = (mtp_b_w3_moe && mtp_b_w3_fused) ? nullptr : d_sel_weights;
      const int32_t m_k = (mtp_b_w3_moe && mtp_b_w3_fused) ? 1 : K_exp;
      if (strata_shexp_hc_comb_b512_enabled() && (H & 3) == 0 && (H >> 2) >= 512 && (H >> 2) <= 1024) {
        k_moe_shexp_hc_combine_rmsnorm_f4<512><<<dim3(hc, B), 512, 0, stream>>>(
            m_in, m_w, d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
            mtp_hc_head_norm, d_xn, nullptr, m_k, H, hc, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, false,
            nullptr, nullptr, nullptr, nullptr, nullptr, false, false, mh_e4m3_q, mh_e4m3_s);
      } else {
        k_moe_shexp_hc_combine_rmsnorm_f4<128><<<dim3(hc, B), 128, 0, stream>>>(
            m_in, m_w, d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
            mtp_hc_head_norm, d_xn, nullptr, m_k, H, hc, cfg.rms_eps,
            cfg.is_neutr, d_tbl, d_excess, d_tail, false,
            nullptr, nullptr, nullptr, nullptr, nullptr, false, false, mh_e4m3_q, mh_e4m3_s);
      }
      mtp_head_xn_ready = true;
      mtp_head_e4m3_xn_ready = true;
    } else
#endif
    if (mtp_b_w3_moe && mtp_b_w3_fused) {
      k_moe_shexp_hc_combine<<<dim3(((H >> 2) + 127) / 128, B), 128, 0, stream>>>(
          d_block_out, nullptr, d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
          1, H, hc, B, cfg.is_neutr, d_tbl, d_excess, d_tail);
    } else {
      k_moe_shexp_hc_combine<<<dim3(((H >> 2) + 127) / 128, B), 128, 0, stream>>>(
          d_moe_down_tmp, d_sel_weights, d_shexp_out, d_shexp_gate_s, d_inject, d_mtp_r,
          K_exp, H, hc, B, cfg.is_neutr, d_tbl, d_excess, d_tail);
    }

    bool mtp_head_h_ready = false;
    bool mtp_head_e4m3_ready = false;
    __half* mtp_head_h_ptr = nullptr;
#ifdef STRATA_HIP_AMD
    if (!try_launch_rdna35_hc_mix_i4h(
            d_mtp_r, mtp_hc_head_norm, mtp_hc_head_down_i4h, mtp_hc_head_up_i4h, nullptr, B,
            false, false, false, false, nullptr, true, nullptr, false, nullptr, false, nullptr))
#endif
    launch_hc_mix_batch(d_mtp_r, mtp_hc_head_norm, mtp_hc_head_down, mtp_hc_head_up, nullptr, B, mtp_head_xn_ready, b_fast_q8,
                        false, false, nullptr, false, true, false, nullptr, nullptr, nullptr, nullptr,
                        mtp_head_h_ptr, &mtp_head_h_ready, use_mtp_f16_hc, false, -1, false,
                        false, nullptr, &mtp_head_e4m3_ready, mtp_head_e4m3_xn_ready, false, nullptr,
                        false, false, false, nullptr, mtp_hc_head_up_soa_ptr);
    static const bool env_no_w2_draft = []() {
      const char* ev = getenv("STRATA_NO_W2_DRAFT");
      return (ev && atoi(ev) != 0);
    }();
    const bool use_w2_rescore =
        (!env_no_w2_draft && lm_head_w2_draft.ptr != nullptr &&
         (is_w3_qtype(lm_head.qtype) || lm_head.qtype == GGML_NVFP4) &&
         d_w2_s1_val != nullptr && d_w2_s1_idx != nullptr &&
         d_w2_top16_ids != nullptr && d_w2_top16_logits != nullptr);
    if (!use_w2_rescore && use_nv_b && has_actual_nvfp4 && B < dense_nvfp4_mma_min_m) {
      launch_quant_nvfp4(d_mixed, nv_mixed, H, B);
    }
    if (use_w2_rescore) {
      dispatch_gemm_q8_1_cuda(lm_head_w2_draft, q_mix_u, d_mixed, B, d_logits, 1.0f, stream, cublas, nullptr, d_fp16_x, (mtp_head_e4m3_ready && is_w3_qtype(lm_head_w2_draft.qtype)), nv_mix_u, mtp_nv_min_m);
      k_w2_topk_stage1_batch<<<dim3(kW2TopkStage1Blocks, B), 256, 0, stream>>>(
          d_logits, lm_head_w2_draft.rows, d_w2_s1_val, d_w2_s1_idx);
      k_w2_topk_stage2_batch<<<dim3(1, B), 256, 0, stream>>>(
          d_w2_s1_val, d_w2_s1_idx, d_lm_head_w2_vmap, lm_head.rows, d_w2_top16_ids);
      if (lm_head.qtype == GGML_NVFP4) {
        k_mtp_top16_rescore_nvfp4<<<dim3(16, B), 128, 0, stream>>>(
            lm_head.ptr, lm_head.row_bytes, d_w2_top16_ids, d_mixed, d_w2_top16_logits,
            B, lm_head.rows, lm_head.cols, 16,
            lm_head.p6_dense_active, lm_head.p6_dense_base_off, lm_head.uniform_s2);
      } else {
        const uint32_t* lm_p = nullptr;
        const uint8_t*  lm_s = nullptr;
        const float*    lm_rs = nullptr;
        int32_t lm_P = 3;
        uint32_t lm_lo = kW3LutLoMain, lm_hi = kW3LutHiMain;
        w3_mat_ptrs(lm_head, lm_p, lm_s, lm_rs, lm_P, lm_lo, lm_hi);
        k_mtp_top16_rescore_w3<<<dim3(16, B), 128, 0, stream>>>(
            lm_p, lm_s, lm_rs, d_w2_top16_ids, d_mixed, nullptr, nullptr, d_w2_top16_logits,
            B, lm_head.rows, lm_head.cols, 16, lm_lo, lm_hi);
      }
      k_mtp_top16_pick_batch<<<dim3(1, B), 32, 0, stream>>>(
          d_w2_top16_ids, d_w2_top16_logits,
          use_spec_params ? d_slot_spec_params : nullptr, spec_step_idx,
          d_mtp_draft_tok, compute_prob ? d_top1_prob : nullptr, nullptr,
          out_q_ids, out_q_probs, out_draft_q);
    } else {
      const bool use_short = (lm_head_mtp_short.ptr != nullptr && d_mtp_draft_vocab_map != nullptr);
      const RawMatrixDesc& draft_lm = use_short ? lm_head_mtp_short : (lm_head_mtp_nvfp4.ptr ? lm_head_mtp_nvfp4 : lm_head);
      const int32_t draft_v = draft_lm.rows;
      const int32_t* vmap = use_short ? d_mtp_draft_vocab_map : nullptr;
      if (mtp_head_h_ready && mtp_head_h_ptr != nullptr &&
          draft_lm.qtype == GGML_NVFP4 && (draft_lm.cols & 63) == 0 && (draft_lm.row_bytes & 15) == 0) {
        dispatch_multi_nvfp4_f16in_cuda(&draft_lm, d_logits, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                        mtp_head_h_ptr, B, 1.0f, stream);
      } else {
        if (all_trunk_mixed_nvfp4 && qtype_supports_dp4a(draft_lm.qtype)) launch_quant_q8_1(d_mixed, q_mix_u, H, B);  // [W7-A]
        dispatch_gemm_q8_1_cuda(draft_lm, q_mix_u, d_mixed, B, d_logits, 1.0f, stream, cublas, nullptr, d_fp16_x, (mtp_head_e4m3_ready && is_w3_qtype(draft_lm.qtype)), nv_mix_u, mtp_nv_min_m);
      }
      if (use_spec_params && d_w2_s1_val != nullptr && d_w2_s1_idx != nullptr &&
          d_w2_top16_ids != nullptr && d_w2_top16_logits != nullptr) {
        k_w2_topk_stage1_batch<<<dim3(kW2TopkStage1Blocks, B), 256, 0, stream>>>(
            d_logits, draft_v, d_w2_s1_val, d_w2_s1_idx);
        k_w2_topk_stage2_batch<<<dim3(1, B), 256, 0, stream>>>(
            d_w2_s1_val, d_w2_s1_idx, vmap, lm_head.rows, d_w2_top16_ids, d_w2_top16_logits, false);
        k_mtp_top16_pick_batch<<<dim3(1, B), 32, 0, stream>>>(
            d_w2_top16_ids, d_w2_top16_logits, d_slot_spec_params, spec_step_idx,
            d_mtp_draft_tok, compute_prob ? d_top1_prob : nullptr, nullptr,
            out_q_ids, out_q_probs, out_draft_q);
      } else {
        k_argmax_stage1_batch<<<dim3(kArgmaxBlocks, B), 256, 0, stream>>>(d_logits, draft_v, d_argmax_val, d_argmax_idx);
        k_argmax_stage2_batch<<<dim3(1, B), kArgmaxBlocks, 0, stream>>>(d_argmax_val, d_argmax_idx, d_mtp_draft_tok, vmap);
        if (compute_prob && d_top1_prob) {
          k_top1_prob_batch<<<B, 1024, 0, stream>>>(d_logits, draft_v, d_argmax_val, d_top1_prob);
        }
      }
    }

    // Self-recurrent handoff for next batched draft step j + 1!
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin, d_mtp_r, static_cast<size_t>(B) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, d_mtp_draft_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
  }

  // Exact per-slot selective rollback for batched MTP/DFlash2 (T=1/2/3; accepted slots m_acc == S skip in 1 instruction!)
  // Phase 4: When d_alt_start/d_alt_cnt are non-null (B=1 on-device StairCut), also replays alt branch & compacts NVFP4 KV (+ QSA)!
  bool gdn_defer_ready(int32_t eff_loop_T = 1) const {
    if (!gdn_defer_enabled || cfg.gdn_key_dim != 128 || cfg.gdn_value_dim != 128) return false;
    if (!d_b_gdn_pend_k || !d_b_gdn_pend_v || !d_b_gdn_pend_gb || !d_b_gdn_pend_cnt || !d_b_gdn_pend_bank) return false;
    if (loop_pack.loaded && eff_loop_T >= 2 && loop_n_core_lin > 0) {
      const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& lb = loop_batch_state[ep];
        if (!lb.ready || !lb.d_b_gdn_pend_k || !lb.d_b_gdn_pend_v || !lb.d_b_gdn_pend_cnt) return false;
      }
    }
    return true;
  }

  // [v16] 1-to-1 parity check with qwen_attn_gdn.cu `gdn_defer_conv_commit`:
  // True iff forward skipped per-layer k_gdn_conv_state_commit_k4 and deferred conv commit to cuda_commit_deferred_gdn.
  // For ragged B=1 batches, requires M >= 2 && M <= kGdnMaxPendS (matching forward's `par_S = M` and `par_ok`!).
  bool gdn_defer_conv_ready_common(int32_t B, int32_t S, bool ragged, int32_t eff_loop_T, int32_t M = 0) const {
#ifdef STRATA_HIP_AMD
    (void)B; (void)S; (void)ragged; (void)eff_loop_T; (void)M;
    return false;
#else
    if (!strata_gdn_defer_conv_enabled() || !strata_gdn_rollback_fuse() ||
        strata_no_gdn_conv_l2_fuse() || !strata_gdn_conv_l2_par_enabled() ||
        strata_gdn_conv_l2_v2_enabled()) {
      return false;
    }
    if (cfg.gdn_conv_kernel != 4 || cfg.gdn_key_dim != 128 || cfg.gdn_value_dim != 128) return false;
    const int32_t Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int32_t conv_dim = 2 * Hk * 128 + Hv * 128;
    if (conv_dim <= 0 || (conv_dim & 127) != 0 || Hk < 0 || (2 * Hk) > (conv_dim >> 7)) return false;
    if (B <= 0) return false;
    if (ragged) {
      if (B != 1 || M < 2 || M > kGdnMaxPendS) return false;
      if (static_cast<size_t>(M) > static_cast<size_t>(batch_ver_cap)) return false;
    } else {
      if (S < 2 || S > kGdnMaxPendS) return false;
      if (static_cast<size_t>(B) * static_cast<size_t>(S) > static_cast<size_t>(batch_ver_cap)) return false;
    }
    if (!gdn_defer_ready(eff_loop_T)) return false;
    if (d_qkv_act != nullptr && (reinterpret_cast<uintptr_t>(d_qkv_act) & 15u) != 0u) return false;
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (!L.is_full && (reinterpret_cast<uintptr_t>(L.ssm_conv1d) & 15u) != 0u) return false;
    }
    return true;
#endif
  }

  bool gdn_defer_conv_ready_pass0(int32_t B, int32_t S, bool ragged, int32_t eff_loop_T = 1, int32_t M = 0) const {
    if (!gdn_defer_conv_ready_common(B, S, ragged, eff_loop_T, M)) return false;
    if (cfg.n_linear <= 0 || !d_b_ver_qkv || !d_b_ver_beta || !d_b_ver_alpha || !d_b_ver_qkv_act || !d_b_gdn_conv) {
      return false;
    }
    if (((reinterpret_cast<uintptr_t>(d_b_ver_qkv) | reinterpret_cast<uintptr_t>(d_b_ver_qkv_act)) & 15u) != 0u) {
      return false;
    }
    return true;
  }

  bool gdn_defer_conv_ready_lb(const LoopPassBatchState& lb, int32_t B, int32_t S, bool ragged, int32_t eff_loop_T, int32_t M = 0) const {
    if (!gdn_defer_conv_ready_common(B, S, ragged, eff_loop_T, M)) return false;
    if (!loop_pack.loaded || loop_n_core_lin <= 0 || eff_loop_T > 1 + loop_pack.num_state_slots()) return false;
    if (!lb.ready || !lb.d_b_ver_qkv || !lb.d_b_ver_beta || !lb.d_b_ver_alpha || !lb.d_b_ver_qkv_act ||
        !lb.d_b_gdn_conv || !lb.d_b_gdn_pend_k || !lb.d_b_gdn_pend_v || !lb.d_b_gdn_pend_gb ||
        !lb.d_b_gdn_pend_cnt || !lb.d_b_gdn_pend_bank) {
      return false;
    }
    if (((reinterpret_cast<uintptr_t>(lb.d_b_ver_qkv) | reinterpret_cast<uintptr_t>(lb.d_b_ver_qkv_act)) & 15u) != 0u) {
      return false;
    }
    return true;
  }

  void cuda_commit_deferred_gdn(int32_t B, int32_t S, bool ragged, int32_t eff_loop_T = 1,
                                int32_t alt_start = 0, int32_t alt_cnt = 0,
                                const int32_t* d_alt_start = nullptr, const int32_t* d_alt_cnt = nullptr,
                                int32_t M = 0) {
    const int32_t* r_tok_off = ragged ? d_b_tok_off : nullptr;
    if (d_b_gdn_pend_cnt && d_b_gdn_pend_bank && d_b_gdn_pend_alt) {
      k_gdn_commit_deferred_meta<<<1, 32, 0, stream>>>(
          d_b_gdn_pend_cnt, d_b_gdn_pend_bank, d_b_gdn_pend_alt,
          d_b_slot_ids, d_b_m_acc, B, S, r_tok_off,
          alt_start, alt_cnt, d_alt_start, d_alt_cnt);
    }
    const int32_t conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ver_stride = static_cast<size_t>(batch_ver_cap);
    const size_t gdn_conv_layer_elems = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    if (gdn_defer_conv_ready_pass0(B, S, ragged, eff_loop_T, M)) {
      const size_t gdn_conv_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_conv_layer_elems;
      k_gdn_conv_commit_all_layers_k4<<<dim3((conv_dim + 255) / 256, B, cfg.n_linear), 256, 0, stream>>>(
          d_b_ver_qkv, d_b_gdn_conv, ver_stride * static_cast<size_t>(conv_dim),
          gdn_conv_seq_stride, gdn_conv_layer_elems,
          d_b_slot_ids, d_b_m_acc, conv_dim, B, S, cfg.n_linear,
          r_tok_off, alt_start, alt_cnt, d_alt_start, d_alt_cnt);
    }
    if (loop_pack.loaded && eff_loop_T >= 2 && loop_n_core_lin > 0) {
      const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
      const size_t lc_seq_stride = static_cast<size_t>(loop_n_core_lin) * gdn_conv_layer_elems;
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& lb = loop_batch_state[ep];
        if (lb.ready && lb.d_b_gdn_pend_cnt && lb.d_b_gdn_pend_bank && lb.d_b_gdn_pend_alt) {
          k_gdn_commit_deferred_meta<<<1, 32, 0, stream>>>(
              lb.d_b_gdn_pend_cnt, lb.d_b_gdn_pend_bank, lb.d_b_gdn_pend_alt,
              d_b_slot_ids, d_b_m_acc, B, S, r_tok_off,
              alt_start, alt_cnt, d_alt_start, d_alt_cnt);
        }
        if (gdn_defer_conv_ready_lb(lb, B, S, ragged, eff_loop_T, M)) {
          k_gdn_conv_commit_all_layers_k4<<<dim3((conv_dim + 255) / 256, B, loop_n_core_lin), 256, 0, stream>>>(
              lb.d_b_ver_qkv, lb.d_b_gdn_conv, ver_stride * static_cast<size_t>(conv_dim),
              lc_seq_stride, gdn_conv_layer_elems,
              d_b_slot_ids, d_b_m_acc, conv_dim, B, S, loop_n_core_lin,
              r_tok_off, alt_start, alt_cnt, d_alt_start, d_alt_cnt);
        }
      }
    }
  }

  void reset_pending_gdn_slot(int32_t slot_id) {
    if (slot_id < 0) return;
    if (d_b_gdn_pend_cnt && slot_id < batch_pool_cap) {
      CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_cnt + slot_id, 0, sizeof(int32_t), stream));
      if (d_b_gdn_pend_alt) CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_alt + slot_id, 0, sizeof(int32_t), stream));
    }
    for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
      const auto& lb = loop_batch_state[ep];
      if (lb.ready && lb.d_b_gdn_pend_cnt && slot_id < lb.cap) {
        CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_cnt + slot_id, 0, sizeof(int32_t), stream));
        if (lb.d_b_gdn_pend_alt) CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_alt + slot_id, 0, sizeof(int32_t), stream));
      }
    }
  }

  void flush_pending_gdn_slot(int32_t slot_id) {
    if (!gdn_defer_enabled || slot_id < 0 || slot_id >= batch_pool_cap) return;
    if (cfg.gdn_key_dim != 128 || cfg.gdn_value_dim != 128) return;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const size_t gdn_S_layer_elems = static_cast<size_t>(Hv) * 128 * 128;
    const size_t pk_layer  = static_cast<size_t>(kGdnMaxPendS) * Hk * 128;
    const size_t pv_layer  = static_cast<size_t>(kGdnMaxPendS) * Hv * 128;
    const size_t pgb_layer = static_cast<size_t>(kGdnMaxPendS) * Hv;
    if (d_b_gdn_pend_cnt && d_b_gdn_pend_k && d_b_gdn_pend_v && d_b_gdn_pend_gb && cfg.n_linear > 0) {
      int32_t p_cnt = 0;
      CUDA_CHECK(cudaMemcpyAsync(&p_cnt, d_b_gdn_pend_cnt + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (p_cnt > 0) {
        const size_t s_seq = static_cast<size_t>(cfg.n_linear) * gdn_S_layer_elems;
        const size_t pk_slot  = static_cast<size_t>(cfg.n_linear) * pk_layer;
        const size_t pk_bank  = static_cast<size_t>(batch_pool_cap) * pk_slot;
        const size_t pv_slot  = static_cast<size_t>(cfg.n_linear) * pv_layer;
        const size_t pv_bank  = static_cast<size_t>(batch_pool_cap) * pv_slot;
        const size_t pgb_slot = static_cast<size_t>(cfg.n_linear) * pgb_layer;
        const size_t pgb_bank = static_cast<size_t>(batch_pool_cap) * pgb_slot;
        for (int il = 0; il < cfg.n_layers; ++il) {
          const auto& L = layers[static_cast<size_t>(il)];
          if (L.is_full) continue;
          const size_t si = static_cast<size_t>(L.state_index);
          k_gdn_flush_deferred_slot_v4_s2<<<dim3(Hv, 2), 256, 0, stream>>>(
              d_b_gdn_pend_k, d_b_gdn_pend_v, d_b_gdn_pend_gb,
              d_b_gdn_pend_cnt, d_b_gdn_pend_bank, d_b_gdn_pend_alt,
              d_b_gdn_S, d_b_gdn_S_bak, d_b_gdn_S_buf_idx,
              s_seq, si * gdn_S_layer_elems,
              pk_bank, pk_slot, si * pk_layer,
              pv_bank, pv_slot, si * pv_layer,
              pgb_bank, pgb_slot, si * pgb_layer,
              slot_id, Hk, Hv);
        }
        CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_cnt + slot_id, 0, sizeof(int32_t), stream));
        if (d_b_gdn_pend_alt) CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_alt + slot_id, 0, sizeof(int32_t), stream));
      }
    }
    if (loop_pack.loaded && loop_n_core_lin > 0) {
      const size_t ls_seq = static_cast<size_t>(loop_n_core_lin) * gdn_S_layer_elems;
      const size_t pk_slot  = static_cast<size_t>(loop_n_core_lin) * pk_layer;
      const size_t pv_slot  = static_cast<size_t>(loop_n_core_lin) * pv_layer;
      const size_t pgb_slot = static_cast<size_t>(loop_n_core_lin) * pgb_layer;
      for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        const auto& lb = loop_batch_state[ep];
        if (!lb.ready || slot_id >= lb.cap || !lb.d_b_gdn_pend_cnt || !lb.d_b_gdn_pend_v) continue;
        int32_t p_cnt = 0;
        CUDA_CHECK(cudaMemcpyAsync(&p_cnt, lb.d_b_gdn_pend_cnt + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (p_cnt > 0) {
          const size_t pk_bank  = static_cast<size_t>(lb.cap) * pk_slot;
          const size_t pv_bank  = static_cast<size_t>(lb.cap) * pv_slot;
          const size_t pgb_bank = static_cast<size_t>(lb.cap) * pgb_slot;
          for (int32_t il = loop_pack.core_start; il < loop_pack.core_end; ++il) {
            const auto& L = layers[static_cast<size_t>(il)];
            if (L.is_full) continue;
            const size_t li = static_cast<size_t>(L.state_index - loop_core_lin_first);
            k_gdn_flush_deferred_slot_v4_s2<<<dim3(Hv, 2), 256, 0, stream>>>(
                lb.d_b_gdn_pend_k, lb.d_b_gdn_pend_v, lb.d_b_gdn_pend_gb,
                lb.d_b_gdn_pend_cnt, lb.d_b_gdn_pend_bank, lb.d_b_gdn_pend_alt,
                lb.d_b_gdn_S, lb.d_b_gdn_S_bak, nullptr,
                ls_seq, li * gdn_S_layer_elems,
                pk_bank, pk_slot, li * pk_layer,
                pv_bank, pv_slot, li * pv_layer,
                pgb_bank, pgb_slot, li * pgb_layer,
                slot_id, Hk, Hv);
          }
          CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_cnt + slot_id, 0, sizeof(int32_t), stream));
          if (lb.d_b_gdn_pend_alt) CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_alt + slot_id, 0, sizeof(int32_t), stream));
        }
      }
    }
  }

  // Exact zero-hole, zero-host-sync KV + GDN + QSA bank propagation when Hyper-Loop runs at
  // exec_T == 1 < base_T (base_T >= 2): flushes ALL cfg.n_linear main deferred GDN layers on GPU,
  // clones active ping-pong main GDN S + conv + committed [pos0..pos0+m_acc) KV + QSA into
  // loop_batch_state[0 .. min(base_T - 1, num_state_slots()) - 1], and clears extra bank pending GDN!
  void propagate_hyperloop_banks_batch(int32_t B, const int32_t* slot_ids, const int32_t* pos0s,
                                       const int32_t* m_accs, int32_t base_T, int32_t exec_T) {
    // [P0-1] Strictly enforce exec_T == 1 so ep=0..exec_T-2 can NEVER be clobbered by pass-0 state!
    if (!loop_pack.loaded || base_T < 2 || exec_T != 1 ||
        B <= 0 || !slot_ids || !pos0s || !m_accs) {
      return;
    }
    const int32_t n_ep = std::min<int32_t>(base_T - 1, loop_pack.num_state_slots());
    if (n_ep <= 0) return;

    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim,   dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * static_cast<size_t>(cfg.gdn_conv_kernel - 1);
    const size_t gdn_c_seq   = static_cast<size_t>(cfg.n_linear) * gdn_c_layer;
    const size_t lc_seq      = static_cast<size_t>(loop_n_core_lin) * gdn_c_layer;
    const size_t gdn_s_layer = static_cast<size_t>(Hv) * static_cast<size_t>(dk) * static_cast<size_t>(dv);
    const size_t gdn_s_seq   = static_cast<size_t>(cfg.n_linear) * gdn_s_layer;
    const size_t ls_seq      = static_cast<size_t>(loop_n_core_lin) * gdn_s_layer;

    const size_t pk_layer  = static_cast<size_t>(kGdnMaxPendS) * static_cast<size_t>(Hk) * 128u;
    const size_t pv_layer  = static_cast<size_t>(kGdnMaxPendS) * static_cast<size_t>(Hv) * 128u;
    const size_t pgb_layer = static_cast<size_t>(kGdnMaxPendS) * static_cast<size_t>(Hv);
    const size_t pk_slot   = static_cast<size_t>(cfg.n_linear) * pk_layer;
    const size_t pk_bank   = static_cast<size_t>(batch_pool_cap) * pk_slot;
    const size_t pv_slot   = static_cast<size_t>(cfg.n_linear) * pv_layer;
    const size_t pv_bank   = static_cast<size_t>(batch_pool_cap) * pv_slot;
    const size_t pgb_slot  = static_cast<size_t>(cfg.n_linear) * pgb_layer;
    const size_t pgb_bank  = static_cast<size_t>(batch_pool_cap) * pgb_slot;

    const size_t kv_hd_data   = use_batch_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv_heads) * kv_hd_data;
    const size_t kv_layer     = static_cast<size_t>(cfg.max_context) * kv_row_elems;
    const size_t kv_seq       = static_cast<size_t>(cfg.n_full) * kv_layer;
    const size_t lkv_seq      = static_cast<size_t>(loop_n_core_full) * kv_layer;
    const size_t bsc_row      = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * bsc_row;
    const size_t kv_bsc_seq   = static_cast<size_t>(cfg.n_full) * kv_bsc_layer;
    const size_t lbsc_seq     = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer;
    const size_t sc_row       = static_cast<size_t>(cfg.n_kv_heads);
    const size_t kv_sc_layer  = static_cast<size_t>(cfg.max_context) * sc_row;
    const size_t kv_sc_seq    = static_cast<size_t>(cfg.n_full) * kv_sc_layer;
    const size_t lsc_seq      = static_cast<size_t>(loop_n_core_full) * kv_sc_layer;
    const size_t max_blks     = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));

    static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t), "BF16 size mismatch for GDN S clone");
    const uint32_t gdn_clone_bx = static_cast<uint32_t>(
        std::max<size_t>(1u, std::min<size_t>(64u, ((gdn_s_layer >> 3) + 255u) / 256u)));

    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid   = slot_ids[b];
      const int32_t pos0  = pos0s[b];
      const int32_t m_acc = m_accs[b];
      if (m_acc <= 0 || sid < 0 || sid >= batch_pool_cap) continue;

      // 1. Flush ALL cfg.n_linear deferred GDN layers on GPU (early-exits in 1 inst if pend_cnt<=0 -> 0 host sync!)
      if (gdn_defer_enabled && dk == 128 && dv == 128 && cfg.n_linear > 0 &&
          d_b_gdn_pend_cnt && d_b_gdn_pend_bank && d_b_gdn_pend_alt &&
          d_b_gdn_pend_k && d_b_gdn_pend_v && d_b_gdn_pend_gb && d_b_gdn_S) {
        for (int si = 0; si < cfg.n_linear; ++si) {
          k_gdn_flush_deferred_slot_v4_s2<<<dim3(static_cast<unsigned>(Hv), 2u), 256, 0, stream>>>(
              d_b_gdn_pend_k, d_b_gdn_pend_v, d_b_gdn_pend_gb,
              d_b_gdn_pend_cnt, d_b_gdn_pend_bank, d_b_gdn_pend_alt,
              d_b_gdn_S, d_b_gdn_S_bak, d_b_gdn_S_buf_idx,
              gdn_s_seq, static_cast<size_t>(si) * gdn_s_layer,
              pk_bank, pk_slot, static_cast<size_t>(si) * pk_layer,
              pv_bank, pv_slot, static_cast<size_t>(si) * pv_layer,
              pgb_bank, pgb_slot, static_cast<size_t>(si) * pgb_layer,
              sid, Hk, Hv);
        }
        CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_cnt + sid, 0, sizeof(int32_t), stream));
        CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_alt + sid, 0, sizeof(int32_t), stream));
      }

      const int32_t p_beg   = std::max<int32_t>(0, pos0);
      const int32_t pos_end = std::min<int32_t>(cfg.max_context, p_beg + m_acc);
      const int32_t cnt     = pos_end - p_beg;

      // 2. Clone core GDN S/conv, committed [p_beg..pos_end) KV rows, and QSA into every extra bank ep=0..n_ep-1
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        auto& lb = loop_batch_state[ep];
        if (!lb.ready || sid >= lb.cap) continue;

        if (loop_n_core_lin > 0) {
          if (d_b_gdn_S && lb.d_b_gdn_S) {
            strata::hyperloop::k_hyperloop_clone_gdn_S_slot<<<
                dim3(gdn_clone_bx, static_cast<uint32_t>(loop_n_core_lin)), 256, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(d_b_gdn_S),
                reinterpret_cast<const uint16_t*>(d_b_gdn_S_bak),
                d_b_gdn_S_buf_idx,
                reinterpret_cast<uint16_t*>(lb.d_b_gdn_S),
                sid, loop_core_lin_first, loop_n_core_lin,
                gdn_s_seq, ls_seq, gdn_s_layer);
          }
          if (d_b_gdn_conv && lb.d_b_gdn_conv && lc_seq > 0) {
            const size_t src_c_off = static_cast<size_t>(sid) * gdn_c_seq +
                                     static_cast<size_t>(loop_core_lin_first) * gdn_c_layer;
            CUDA_CHECK(cudaMemcpyAsync(
                lb.d_b_gdn_conv + static_cast<size_t>(sid) * lc_seq,
                d_b_gdn_conv + src_c_off,
                lc_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
          // Wipe any stale deferred GDN pending count from an earlier base_T round in extra bank ep
          if (lb.d_b_gdn_pend_cnt) {
            CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_cnt + sid, 0, sizeof(int32_t), stream));
          }
          if (lb.d_b_gdn_pend_alt) {
            CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_pend_alt + sid, 0, sizeof(int32_t), stream));
          }
        }

        if (loop_n_core_full > 0 && cnt > 0) {
          const size_t kv_copy_elems = static_cast<size_t>(cnt) * kv_row_elems;
          const size_t kv_row_off    = static_cast<size_t>(p_beg) * kv_row_elems;
          const size_t bsc_copy      = static_cast<size_t>(cnt) * bsc_row;
          const size_t bsc_off       = static_cast<size_t>(p_beg) * bsc_row;
          const size_t sc_copy       = static_cast<size_t>(cnt) * sc_row;
          const size_t sc_off        = static_cast<size_t>(p_beg) * sc_row;
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t fi = static_cast<size_t>(loop_core_full_first + j);
            const size_t s_kv  = static_cast<size_t>(sid) * kv_seq     + fi * kv_layer     + kv_row_off;
            const size_t d_kv  = static_cast<size_t>(sid) * lkv_seq    + static_cast<size_t>(j) * kv_layer     + kv_row_off;
            const size_t s_bsc = static_cast<size_t>(sid) * kv_bsc_seq + fi * kv_bsc_layer + bsc_off;
            const size_t d_bsc = static_cast<size_t>(sid) * lbsc_seq   + static_cast<size_t>(j) * kv_bsc_layer + bsc_off;
            const size_t s_sc  = static_cast<size_t>(sid) * kv_sc_seq  + fi * kv_sc_layer  + sc_off;
            const size_t d_sc  = static_cast<size_t>(sid) * lsc_seq    + static_cast<size_t>(j) * kv_sc_layer  + sc_off;
            if (use_batch_nvfp4_kv) {
              if (d_b_kv_k_f8 && lb.d_b_kv_k_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_f8 + d_kv, d_b_kv_k_f8 + s_kv, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_v_f8 && lb.d_b_kv_v_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_f8 + d_kv, d_b_kv_v_f8 + s_kv, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_ksc_f4 && lb.d_b_kv_ksc_f4)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ksc_f4 + d_bsc, d_b_kv_ksc_f4 + s_bsc, bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_vsc_f4 && lb.d_b_kv_vsc_f4)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vsc_f4 + d_bsc, d_b_kv_vsc_f4 + s_bsc, bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_ks_f8 && lb.d_b_kv_ks_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ks_f8 + d_sc, d_b_kv_ks_f8 + s_sc, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_vs_f8 && lb.d_b_kv_vs_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vs_f8 + d_sc, d_b_kv_vs_f8 + s_sc, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp8_kv) {
              if (d_b_kv_k_f8 && lb.d_b_kv_k_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_f8 + d_kv, d_b_kv_k_f8 + s_kv, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_v_f8 && lb.d_b_kv_v_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_f8 + d_kv, d_b_kv_v_f8 + s_kv, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_ks_f8 && lb.d_b_kv_ks_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ks_f8 + d_sc, d_b_kv_ks_f8 + s_sc, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_vs_f8 && lb.d_b_kv_vs_f8)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vs_f8 + d_sc, d_b_kv_vs_f8 + s_sc, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp16_kv) {
              if (d_b_kv_k_h && lb.d_b_kv_k_h)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_h + d_kv, d_b_kv_k_h + s_kv, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_v_h && lb.d_b_kv_v_h)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_h + d_kv, d_b_kv_v_h + s_kv, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            } else {
              if (d_b_kv_k && lb.d_b_kv_k)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k + d_kv, d_b_kv_k + s_kv, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              if (d_b_kv_v && lb.d_b_kv_v)
                CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v + d_kv, d_b_kv_v + s_kv, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
          }

          if (qsa_loaded && qsa_n_full > 0) {
            // [P2-2] Copy complete 4-token QSA blocks only (avoid incomplete/draft-polluted trailing blocks),
            // while keeping raw_k cloned on every step so future blocks pool identically on ep!
            const size_t b0         = std::min<size_t>(static_cast<size_t>(p_beg >> 2), max_blks);
            const size_t b_end_full = std::min<size_t>(static_cast<size_t>(pos_end >> 2), max_blks);
            const size_t blk_cnt    = (b_end_full > b0) ? (b_end_full - b0) : 0u;
            const size_t sb0        = b0 >> 3;
            const size_t sb_cnt     = (blk_cnt > 0u) ? (((b_end_full - 1u) >> 3) - sb0 + 1u) : 0u;
            for (int32_t j = 0; j < loop_n_core_full; ++j) {
              const size_t fi = static_cast<size_t>(loop_core_full_first + j);
              if (static_cast<int32_t>(fi) >= qsa_n_full) break;
              const size_t src_sl = static_cast<size_t>(sid) * static_cast<size_t>(qsa_n_full) + fi;
              const size_t dst_sl = static_cast<size_t>(sid) * static_cast<size_t>(loop_n_core_full) + static_cast<size_t>(j);
              if (qsa_fp8_blkk) {
                if (d_b_qsa_blk_k_f8 && lb.d_b_qsa_blk_k_f8 && qsa_fp8_layer_bytes > 0 && sb_cnt > 0) {
                  const size_t f8_off = sb0 * sizeof(QsaFp8BlkGroup);
                  if (f8_off < qsa_fp8_layer_bytes) {
                    const size_t f8_bytes = std::min<size_t>(sb_cnt * sizeof(QsaFp8BlkGroup), qsa_fp8_layer_bytes - f8_off);
                    CUDA_CHECK(cudaMemcpyAsync(
                        lb.d_b_qsa_blk_k_f8 + dst_sl * qsa_fp8_layer_bytes + f8_off,
                        d_b_qsa_blk_k_f8    + src_sl * qsa_fp8_layer_bytes + f8_off,
                        f8_bytes, cudaMemcpyDeviceToDevice, stream));
                  }
                }
              } else if (d_b_qsa_blk_k && lb.d_b_qsa_blk_k && blk_cnt > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    lb.d_b_qsa_blk_k + (dst_sl * max_blks + b0) * 128u,
                    d_b_qsa_blk_k    + (src_sl * max_blks + b0) * 128u,
                    blk_cnt * 128u * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              }
              if (d_b_qsa_blk_k_l2 && lb.d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && sb_cnt > 0) {
                const size_t l2_off = sb0 * static_cast<size_t>(kQsaL2SbBytes);
                if (l2_off < qsa_l2_layer_bytes) {
                  const size_t l2_bytes = std::min<size_t>(sb_cnt * static_cast<size_t>(kQsaL2SbBytes), qsa_l2_layer_bytes - l2_off);
                  CUDA_CHECK(cudaMemcpyAsync(
                      lb.d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes + l2_off,
                      d_b_qsa_blk_k_l2    + src_sl * qsa_l2_layer_bytes + l2_off,
                      l2_bytes, cudaMemcpyDeviceToDevice, stream));
                }
              }
              if (d_b_qsa_raw_k && lb.d_b_qsa_raw_k) {
                CUDA_CHECK(cudaMemcpyAsync(
                    lb.d_b_qsa_raw_k + dst_sl * static_cast<size_t>(kBatchQsaRawRing) * 128u,
                    d_b_qsa_raw_k    + src_sl * static_cast<size_t>(kBatchQsaRawRing) * 128u,
                    static_cast<size_t>(kBatchQsaRawRing) * 128u * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream));
              }
            }
          }
        }
      }
    }
  }

  // Exact zero-hole single-sequence KV + GDN + QSA bank propagation when Hyper-Loop runs at
  // exec_T == 1 < base_T (base_T >= 2) into loop_single_state[0 .. min(base_T - 1, num_state_slots()) - 1].
  void propagate_hyperloop_banks_single(int32_t pos0, int32_t m_acc, int32_t base_T, int32_t exec_T) {
    // [P0-1] Strictly enforce exec_T == 1 so ep=0..exec_T-2 can NEVER be clobbered by pass-0 state!
    if (!loop_pack.loaded || base_T < 2 || exec_T != 1 || m_acc <= 0) return;
    const int32_t n_ep = std::min<int32_t>(base_T - 1, loop_pack.num_state_slots());
    if (n_ep <= 0) return;

    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim,   dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * static_cast<size_t>(cfg.gdn_conv_kernel - 1);
    const size_t gdn_s_layer = static_cast<size_t>(Hv) * static_cast<size_t>(dk) * static_cast<size_t>(dv);

    const int32_t p_beg   = std::max<int32_t>(0, pos0);
    const int32_t pos_end = std::min<int32_t>(cfg.max_context, p_beg + m_acc);
    const int32_t cnt     = pos_end - p_beg;

    const size_t kv_hd_data   = use_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_row_elems = static_cast<size_t>(cfg.n_kv_heads) * kv_hd_data;
    const size_t bsc_row      = static_cast<size_t>(cfg.n_kv_heads) * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t sc_row       = static_cast<size_t>(cfg.n_kv_heads);
    const size_t max_blks     = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));

    for (int32_t ep = 0; ep < n_ep; ++ep) {
      auto& ls = loop_single_state[ep];
      if (!ls.ready) continue;

      if (loop_n_core_lin > 0) {
        for (int32_t li = 0; li < loop_n_core_lin; ++li) {
          const size_t si = static_cast<size_t>(loop_core_lin_first + li);
          if (si < d_gdn_conv.size() && d_gdn_conv[si] && ls.d_gdn_conv_raw) {
            CUDA_CHECK(cudaMemcpyAsync(
                ls.d_gdn_conv_raw + static_cast<size_t>(li) * gdn_c_layer,
                d_gdn_conv[si], gdn_c_layer * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
          if (si < d_gdn_S.size() && d_gdn_S[si] && ls.d_gdn_S_raw) {
            CUDA_CHECK(cudaMemcpyAsync(
                ls.d_gdn_S_raw + static_cast<size_t>(li) * gdn_s_layer,
                d_gdn_S[si], gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
          }
        }
      }

      if (loop_n_core_full > 0 && cnt > 0) {
        const size_t kv_copy_elems = static_cast<size_t>(cnt) * kv_row_elems;
        const size_t kv_row_off    = static_cast<size_t>(p_beg) * kv_row_elems;
        const size_t bsc_copy      = static_cast<size_t>(cnt) * bsc_row;
        const size_t bsc_off       = static_cast<size_t>(p_beg) * bsc_row;
        const size_t sc_copy       = static_cast<size_t>(cnt) * sc_row;
        const size_t sc_off        = static_cast<size_t>(p_beg) * sc_row;
        for (int32_t j = 0; j < loop_n_core_full; ++j) {
          const size_t fi = static_cast<size_t>(loop_core_full_first + j);
          if (use_nvfp4_kv) {
            if (fi < ls.d_kv_k_f8.size() && ls.d_kv_k_f8[fi] && d_kv_k_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi] + kv_row_off, d_kv_k_f8[fi] + kv_row_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_v_f8.size() && ls.d_kv_v_f8[fi] && d_kv_v_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi] + kv_row_off, d_kv_v_f8[fi] + kv_row_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_ksc_f4.size() && ls.d_kv_ksc_f4[fi] && d_kv_ksc_f4[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ksc_f4[fi] + bsc_off, d_kv_ksc_f4[fi] + bsc_off, bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_vsc_f4.size() && ls.d_kv_vsc_f4[fi] && d_kv_vsc_f4[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vsc_f4[fi] + bsc_off, d_kv_vsc_f4[fi] + bsc_off, bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_ks_f8.size() && ls.d_kv_ks_f8[fi] && d_kv_ks_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi] + sc_off, d_kv_ks_f8[fi] + sc_off, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_vs_f8.size() && ls.d_kv_vs_f8[fi] && d_kv_vs_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi] + sc_off, d_kv_vs_f8[fi] + sc_off, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          } else if (use_fp8_kv) {
            if (fi < ls.d_kv_k_f8.size() && ls.d_kv_k_f8[fi] && d_kv_k_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi] + kv_row_off, d_kv_k_f8[fi] + kv_row_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_v_f8.size() && ls.d_kv_v_f8[fi] && d_kv_v_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi] + kv_row_off, d_kv_v_f8[fi] + kv_row_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_ks_f8.size() && ls.d_kv_ks_f8[fi] && d_kv_ks_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi] + sc_off, d_kv_ks_f8[fi] + sc_off, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_vs_f8.size() && ls.d_kv_vs_f8[fi] && d_kv_vs_f8[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi] + sc_off, d_kv_vs_f8[fi] + sc_off, sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          } else if (use_fp16_kv) {
            if (fi < ls.d_kv_k_h.size() && ls.d_kv_k_h[fi] && d_kv_k_h[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_h[fi] + kv_row_off, d_kv_k_h[fi] + kv_row_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_v_h.size() && ls.d_kv_v_h[fi] && d_kv_v_h[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_h[fi] + kv_row_off, d_kv_v_h[fi] + kv_row_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          } else {
            if (fi < ls.d_kv_k.size() && ls.d_kv_k[fi] && d_kv_k[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k[fi] + kv_row_off, d_kv_k[fi] + kv_row_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (fi < ls.d_kv_v.size() && ls.d_kv_v[fi] && d_kv_v[fi])
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v[fi] + kv_row_off, d_kv_v[fi] + kv_row_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
        }

        if (qsa_loaded && qsa_n_full > 0) {
          // [P2-2] Copy complete 4-token QSA blocks only, keeping raw_k cloned on every step!
          const size_t b0         = std::min<size_t>(static_cast<size_t>(p_beg >> 2), max_blks);
          const size_t b_end_full = std::min<size_t>(static_cast<size_t>(pos_end >> 2), max_blks);
          const size_t blk_cnt    = (b_end_full > b0) ? (b_end_full - b0) : 0u;
          const size_t sb0        = b0 >> 3;
          const size_t sb_cnt     = (blk_cnt > 0u) ? (((b_end_full - 1u) >> 3) - sb0 + 1u) : 0u;
          const int32_t raw_beg = p_beg & ~3;
          const int32_t raw_cnt = std::min<int32_t>(kQsaRawRing, pos_end - raw_beg);
          const size_t r0 = static_cast<size_t>(raw_beg & (kQsaRawRing - 1));
          const size_t c1 = std::min<size_t>(static_cast<size_t>(raw_cnt), static_cast<size_t>(kQsaRawRing) - r0);
          const size_t c2 = static_cast<size_t>(raw_cnt) - c1;
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t fi = static_cast<size_t>(loop_core_full_first + j);
            if (static_cast<int32_t>(fi) >= qsa_n_full) break;
            if (d_qsa_blk_k && ls.d_qsa_blk_k && blk_cnt > 0) {
              CUDA_CHECK(cudaMemcpyAsync(
                  ls.d_qsa_blk_k + (static_cast<size_t>(j) * max_blks + b0) * 128u,
                  d_qsa_blk_k    + (fi * max_blks + b0) * 128u,
                  blk_cnt * 128u * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            }
            if (d_qsa_blk_k_l2 && ls.d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && sb_cnt > 0) {
              const size_t l2_off = sb0 * static_cast<size_t>(kQsaL2SbBytes);
              if (l2_off < qsa_l2_layer_bytes) {
                const size_t l2_bytes = std::min<size_t>(sb_cnt * static_cast<size_t>(kQsaL2SbBytes), qsa_l2_layer_bytes - l2_off);
                CUDA_CHECK(cudaMemcpyAsync(
                    ls.d_qsa_blk_k_l2 + static_cast<size_t>(j) * qsa_l2_layer_bytes + l2_off,
                    d_qsa_blk_k_l2    + fi * qsa_l2_layer_bytes + l2_off,
                    l2_bytes, cudaMemcpyDeviceToDevice, stream));
              }
            }
            if (d_qsa_raw_k && ls.d_qsa_raw_k && raw_cnt > 0) {
              if (c1 > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    ls.d_qsa_raw_k + (static_cast<size_t>(j) * kQsaRawRing + r0) * 128u,
                    d_qsa_raw_k    + (fi * kQsaRawRing + r0) * 128u,
                    c1 * 128u * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              }
              if (c2 > 0) {
                CUDA_CHECK(cudaMemcpyAsync(
                    ls.d_qsa_raw_k + static_cast<size_t>(j) * kQsaRawRing * 128u,
                    d_qsa_raw_k    + fi * kQsaRawRing * 128u,
                    c2 * 128u * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              }
            }
          }
        }
      }
    }
  }

  void cuda_rollback_batch_seqs(int32_t B, int32_t S, bool ragged = false, int32_t eff_loop_T = 1,
                                const int32_t* d_alt_start = nullptr, const int32_t* d_alt_cnt = nullptr,
                                bool skip_deferred_gdn = false, int32_t M = 0) {
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const int32_t* r_tok_off = ragged ? d_b_tok_off : nullptr;
    const size_t ple_seq_stride = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const size_t gdn_conv_layer_elems = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_conv_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_conv_layer_elems;
    const size_t gdn_S_layer_elems = static_cast<size_t>(Hv) * dk * dv;
    const size_t gdn_S_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_S_layer_elems;
    const bool do_dev_kv_alt = (d_alt_start != nullptr && d_alt_cnt != nullptr && B == 1 &&
                                use_batch_nvfp4_kv && d_b_kv_k_f8 != nullptr && d_b_kv_v_f8 != nullptr &&
                                d_b_kv_ksc_f4 != nullptr && d_b_kv_vsc_f4 != nullptr);
    const int32_t Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int32_t kv_stride_f4 = Hkv * (hd >> 1);
    const int32_t bsc_stride_f4 = Hkv * (hd >> 4);
    const size_t kv_layer_elems = static_cast<size_t>(cfg.max_context) * kv_stride_f4;
    const size_t kv_seq_stride = static_cast<size_t>(cfg.n_full) * kv_layer_elems;
    const size_t kv_bsc_layer_elems = static_cast<size_t>(cfg.max_context) * bsc_stride_f4;
    const size_t kv_bsc_seq_stride = static_cast<size_t>(cfg.n_full) * kv_bsc_layer_elems;
    const size_t kv_sc_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv;
    const size_t kv_sc_seq_stride = static_cast<size_t>(cfg.n_full) * kv_sc_layer_elems;
    const int32_t max_qsa_blks = cfg.max_context >> 2;
    const bool has_alt_qsa_blk = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);  // [LANE-D]
    const bool do_qsa_alt = (do_dev_kv_alt && batch_qsa_enabled && qsa_enabled && qsa_loaded &&
                             d_b_qsa_raw_k != nullptr && has_alt_qsa_blk && qsa_n_full > 0);

    if (cfg.ple_layer_id >= 0 && d_b_ple_conv && d_b_ple_conv_bak) {
      k_ple_conv_rollback_batch_seqs<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(
          d_b_ver_ple_normc, d_b_ple_conv, d_b_ple_conv_bak, ple_seq_stride,
          d_b_slot_ids, d_b_m_acc, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, B, S, r_tok_off,
          0, 0, d_alt_start, d_alt_cnt);
    }
    const size_t ver_stride = static_cast<size_t>(batch_ver_cap);
    const bool skip_conv_rb_p0 = (skip_deferred_gdn && gdn_defer_conv_ready_pass0(B, S, ragged, eff_loop_T, M));
    const bool fuse_gdn_conv_rb =
        (!skip_conv_rb_p0 && cfg.gdn_conv_kernel == 4 && cfg.n_linear > 0 && B > 0 && conv_dim > 0 &&
         strata_gdn_rollback_fuse() &&
         d_b_ver_qkv != nullptr && d_b_gdn_conv != nullptr && d_b_gdn_conv_bak != nullptr);
    if (fuse_gdn_conv_rb) {
      k_gdn_conv_rollback_all_layers_k4<<<dim3((conv_dim + 255) / 256, B, cfg.n_linear), 256, 0, stream>>>(
          d_b_ver_qkv, d_b_gdn_conv, d_b_gdn_conv_bak, ver_stride * static_cast<size_t>(conv_dim),
          gdn_conv_seq_stride, gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
          conv_dim, B, S, cfg.n_linear, r_tok_off, 0, 0, d_alt_start, d_alt_cnt);
    }
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (L.is_full) {
        if (do_dev_kv_alt) {
          const size_t si = static_cast<size_t>(L.state_index);
          const bool qsa_l = (do_qsa_alt && L.state_index >= 0 && L.state_index < qsa_n_full);
          k_kv_copy_slots_nvfp4_dev<<<(kv_stride_f4 + 255) / 256, 256, 0, stream>>>(
              d_b_kv_k_f8, d_b_kv_v_f8, d_b_kv_ksc_f4, d_b_kv_vsc_f4, d_b_kv_ks_f8, d_b_kv_vs_f8,
              kv_seq_stride, si * kv_layer_elems, kv_bsc_seq_stride, si * kv_bsc_layer_elems,
              kv_sc_seq_stride, si * kv_sc_layer_elems,
              d_b_slot_ids, d_b_pos, d_alt_start, d_alt_cnt, kv_stride_f4, bsc_stride_f4, Hkv,
              qsa_l ? d_b_qsa_raw_k : nullptr, qsa_l ? qsa_n_full : 0, qsa_l ? L.state_index : 0);
          if (qsa_l) {
            // [LANE-D] Tree alt branch QSA block pooling (FP16 or opt-in FP8) + L2 index update
            if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {
              k_qsa_pool_blocks_batch_seqs_fp8<<<dim3(2, 1), 128, 0, stream>>>(
                  d_b_qsa_raw_k, qsa_k_norm[L.state_index], d_b_qsa_blk_k_f8, qsa_n_full, L.state_index,
                  max_qsa_blks, qsa_fp8_layer_bytes, d_b_pos, d_b_slot_ids, S, nullptr,
                  qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, d_alt_start, d_alt_cnt);
              if (d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                k_qsa_update_l2_batch_seqs<true><<<dim3(3, 1), 128, 0, stream>>>(
                    d_b_qsa_blk_k_f8, d_b_qsa_blk_k_l2, qsa_n_full, L.state_index, max_qsa_blks,
                    qsa_l2_layer_bytes, qsa_fp8_layer_bytes, d_b_pos, d_b_slot_ids, S, nullptr,
                    qsa_rotary_dim, cfg.rope_theta, d_alt_start, d_alt_cnt);
              }
            } else {
              k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(2, 1), 128, 0, stream>>>(
                  d_b_qsa_raw_k, qsa_k_norm[L.state_index], d_b_qsa_blk_k, qsa_n_full, L.state_index, max_qsa_blks,
                  d_b_pos, d_b_slot_ids, S, nullptr,
                  qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, d_alt_start, d_alt_cnt);
              if (d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                k_qsa_update_l2_batch_seqs<false><<<dim3(3, 1), 128, 0, stream>>>(
                    d_b_qsa_blk_k, d_b_qsa_blk_k_l2, qsa_n_full, L.state_index, max_qsa_blks,
                    qsa_l2_layer_bytes, 0u, d_b_pos, d_b_slot_ids, S, nullptr,
                    qsa_rotary_dim, cfg.rope_theta, d_alt_start, d_alt_cnt);
              }
            }
          }
        }
        continue;
      }
      const size_t si = static_cast<size_t>(L.state_index);
      if (cfg.gdn_conv_kernel == 4) {
        if (!skip_conv_rb_p0 && !fuse_gdn_conv_rb) {
          k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, B), 256, 0, stream>>>(
              d_b_ver_qkv + si * ver_stride * conv_dim, d_b_gdn_conv, d_b_gdn_conv_bak,
              gdn_conv_seq_stride, si * gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
              conv_dim, B, S, r_tok_off, 0, 0, d_alt_start, d_alt_cnt);
        }
      } else {
        k_gdn_conv_rollback_batch_seqs<<<dim3((conv_dim + 63) / 64, B), 64, 0, stream>>>(
            d_b_ver_qkv + si * ver_stride * conv_dim, d_b_gdn_conv, d_b_gdn_conv_bak,
            gdn_conv_seq_stride, si * gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
            conv_dim, cfg.gdn_conv_kernel, B, S, r_tok_off);
      }
      if (dk == 128 && dv == 128) {
        if (!skip_deferred_gdn) {
          k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, B), 256, 0, stream>>>(
              d_b_ver_qkv_act + si * ver_stride * conv_dim,
              d_b_ver_beta + si * ver_stride * Hv,
              d_b_ver_alpha + si * ver_stride * Hv,
              L.ssm_dt, L.ssm_a, d_b_gdn_S, d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
              d_b_slot_ids, d_b_m_acc, conv_dim, Hk, Hv, B, S, cfg.is_neutr, d_tbl, r_tok_off, d_b_gdn_S_buf_idx,
              0, 0, d_alt_start, d_alt_cnt);
        }
      } else {
        k_gdn_recurrence_rollback_batch_seqs<<<dim3(Hv, dv / 32, B), 128, 0, stream>>>(
            d_b_ver_qkv_act + si * ver_stride * conv_dim,
            d_b_ver_beta + si * ver_stride * Hv,
            d_b_ver_alpha + si * ver_stride * Hv,
            L.ssm_dt, L.ssm_a, d_b_gdn_S, d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
            d_b_slot_ids, d_b_m_acc, conv_dim, Hk, Hv, dk, dv, B, S, cfg.is_neutr, d_tbl, r_tok_off, d_b_gdn_S_buf_idx);
      }
    }
    if (loop_pack.loaded && eff_loop_T >= 2 && (loop_n_core_lin > 0 || (do_dev_kv_alt && loop_n_core_full > 0))) {
      const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
      const size_t lc_seq_stride = static_cast<size_t>(loop_n_core_lin) * gdn_conv_layer_elems;
      const size_t ls_seq_stride = static_cast<size_t>(loop_n_core_lin) * gdn_S_layer_elems;
      const size_t lkv_seq_stride = static_cast<size_t>(loop_n_core_full) * kv_layer_elems;
      const size_t lbsc_seq_stride = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer_elems;
      const size_t lsc_seq_stride = static_cast<size_t>(loop_n_core_full) * kv_sc_layer_elems;
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& lb = loop_batch_state[ep];
        if (!lb.ready) continue;
        const bool skip_conv_rb_lb = (skip_deferred_gdn && gdn_defer_conv_ready_lb(lb, B, S, ragged, eff_loop_T, M));
        const bool fuse_lb_conv_rb =
            (!skip_conv_rb_lb && cfg.gdn_conv_kernel == 4 && loop_n_core_lin > 0 && B > 0 && conv_dim > 0 &&
             strata_gdn_rollback_fuse() &&
             lb.d_b_gdn_conv != nullptr && lb.d_b_gdn_conv_bak != nullptr &&
             lb.d_b_gdn_S_bak != nullptr && lb.d_b_ver_qkv != nullptr);
        if (fuse_lb_conv_rb) {
          k_gdn_conv_rollback_all_layers_k4<<<dim3((conv_dim + 255) / 256, B, loop_n_core_lin), 256, 0, stream>>>(
              lb.d_b_ver_qkv, lb.d_b_gdn_conv, lb.d_b_gdn_conv_bak, ver_stride * static_cast<size_t>(conv_dim),
              lc_seq_stride, gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
              conv_dim, B, S, loop_n_core_lin, r_tok_off, 0, 0, d_alt_start, d_alt_cnt);
        }
        for (int32_t il = loop_pack.core_start; il < loop_pack.core_end; ++il) {
          const auto& L = layers[static_cast<size_t>(il)];
          if (L.is_full) {
            if (do_dev_kv_alt && loop_n_core_full > 0 && lb.d_b_kv_k_f8 && lb.d_b_kv_v_f8 && lb.d_b_kv_ksc_f4 && lb.d_b_kv_vsc_f4) {
              const size_t fi = static_cast<size_t>(L.state_index - loop_core_full_first);
              const bool l_has_blk = qsa_fp8_blkk ? (lb.d_b_qsa_blk_k_f8 != nullptr) : (lb.d_b_qsa_blk_k != nullptr);  // [LANE-D]
              const bool l_qsa = (do_qsa_alt && lb.d_b_qsa_raw_k != nullptr && l_has_blk &&
                                  L.state_index >= 0 && L.state_index < qsa_n_full);
              k_kv_copy_slots_nvfp4_dev<<<(kv_stride_f4 + 255) / 256, 256, 0, stream>>>(
                  lb.d_b_kv_k_f8, lb.d_b_kv_v_f8, lb.d_b_kv_ksc_f4, lb.d_b_kv_vsc_f4, lb.d_b_kv_ks_f8, lb.d_b_kv_vs_f8,
                  lkv_seq_stride, fi * kv_layer_elems, lbsc_seq_stride, fi * kv_bsc_layer_elems,
                  lsc_seq_stride, fi * kv_sc_layer_elems,
                  d_b_slot_ids, d_b_pos, d_alt_start, d_alt_cnt, kv_stride_f4, bsc_stride_f4, Hkv,
                  l_qsa ? lb.d_b_qsa_raw_k : nullptr, l_qsa ? loop_n_core_full : 0, l_qsa ? static_cast<int32_t>(fi) : 0);
              if (l_qsa) {
                // [LANE-D] Loop tree alt branch QSA block pooling + L2 update
                if (qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 != nullptr) {
                  k_qsa_pool_blocks_batch_seqs_fp8<<<dim3(2, 1), 128, 0, stream>>>(
                      lb.d_b_qsa_raw_k, qsa_k_norm[L.state_index], lb.d_b_qsa_blk_k_f8, loop_n_core_full,
                      static_cast<int32_t>(fi), max_qsa_blks, qsa_fp8_layer_bytes, d_b_pos, d_b_slot_ids, S, nullptr,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, d_alt_start, d_alt_cnt);
                  if (lb.d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                    k_qsa_update_l2_batch_seqs<true><<<dim3(3, 1), 128, 0, stream>>>(
                        lb.d_b_qsa_blk_k_f8, lb.d_b_qsa_blk_k_l2, loop_n_core_full, static_cast<int32_t>(fi),
                        max_qsa_blks, qsa_l2_layer_bytes, qsa_fp8_layer_bytes, d_b_pos, d_b_slot_ids, S, nullptr,
                        qsa_rotary_dim, cfg.rope_theta, d_alt_start, d_alt_cnt);
                  }
                } else {
                  k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(2, 1), 128, 0, stream>>>(
                      lb.d_b_qsa_raw_k, qsa_k_norm[L.state_index], lb.d_b_qsa_blk_k, loop_n_core_full, static_cast<int32_t>(fi), max_qsa_blks,
                      d_b_pos, d_b_slot_ids, S, nullptr,
                      qsa_rotary_dim, cfg.rope_theta, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                      yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, d_alt_start, d_alt_cnt);
                  if (lb.d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
                    k_qsa_update_l2_batch_seqs<false><<<dim3(3, 1), 128, 0, stream>>>(
                        lb.d_b_qsa_blk_k, lb.d_b_qsa_blk_k_l2, loop_n_core_full, static_cast<int32_t>(fi),
                        max_qsa_blks, qsa_l2_layer_bytes, 0u, d_b_pos, d_b_slot_ids, S, nullptr,
                        qsa_rotary_dim, cfg.rope_theta, d_alt_start, d_alt_cnt);
                  }
                }
              }
            }
            continue;
          }
          if (!lb.d_b_gdn_conv_bak || !lb.d_b_gdn_S_bak || !lb.d_b_ver_qkv) continue;
          const size_t li = static_cast<size_t>(L.state_index - loop_core_lin_first);
          if (cfg.gdn_conv_kernel == 4) {
            if (!skip_conv_rb_lb && !fuse_lb_conv_rb) {
              k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, B), 256, 0, stream>>>(
                  lb.d_b_ver_qkv + li * ver_stride * conv_dim, lb.d_b_gdn_conv, lb.d_b_gdn_conv_bak,
                  lc_seq_stride, li * gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
                  conv_dim, B, S, r_tok_off, 0, 0, d_alt_start, d_alt_cnt);
            }
          } else {
            k_gdn_conv_rollback_batch_seqs<<<dim3((conv_dim + 63) / 64, B), 64, 0, stream>>>(
                lb.d_b_ver_qkv + li * ver_stride * conv_dim, lb.d_b_gdn_conv, lb.d_b_gdn_conv_bak,
                lc_seq_stride, li * gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
                conv_dim, cfg.gdn_conv_kernel, B, S, r_tok_off);
          }
          if (dk == 128 && dv == 128) {
            if (!skip_deferred_gdn) {
              k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, B), 256, 0, stream>>>(
                  lb.d_b_ver_qkv_act + li * ver_stride * conv_dim,
                  lb.d_b_ver_beta + li * ver_stride * Hv,
                  lb.d_b_ver_alpha + li * ver_stride * Hv,
                  L.ssm_dt, L.ssm_a, lb.d_b_gdn_S, lb.d_b_gdn_S_bak, ls_seq_stride, li * gdn_S_layer_elems,
                  d_b_slot_ids, d_b_m_acc, conv_dim, Hk, Hv, B, S, cfg.is_neutr, d_tbl, r_tok_off, nullptr,
                  0, 0, d_alt_start, d_alt_cnt);
            }
          } else {
            k_gdn_recurrence_rollback_batch_seqs<<<dim3(Hv, dv / 32, B), 128, 0, stream>>>(
                lb.d_b_ver_qkv_act + li * ver_stride * conv_dim,
                lb.d_b_ver_beta + li * ver_stride * Hv,
                lb.d_b_ver_alpha + li * ver_stride * Hv,
                L.ssm_dt, L.ssm_a, lb.d_b_gdn_S, lb.d_b_gdn_S_bak, ls_seq_stride, li * gdn_S_layer_elems,
                d_b_slot_ids, d_b_m_acc, conv_dim, Hk, Hv, dk, dv, B, S, cfg.is_neutr, d_tbl, r_tok_off, nullptr);
          }
        }
      }
    }
  }

  // Lever #5: Exact bit-identical alt-branch rollback + NVFP4 KV compaction on unified slot-0 (B=1, T=1)
  void cuda_rollback_batch_seqs_tree_alt(int32_t slot_id, int32_t S, int32_t tree_alt_start, int32_t alt_cnt,
                                         bool ragged = false, bool skip_deferred_gdn = false, int32_t M = 0) {
    if (d_tree_alt_ctrl != nullptr && h_tree_alt_ctrl_pinned != nullptr) {
      h_tree_alt_ctrl_pinned[0] = tree_alt_start;
      h_tree_alt_ctrl_pinned[1] = alt_cnt;
      CUDA_CHECK(cudaMemcpyAsync(d_tree_alt_ctrl, h_tree_alt_ctrl_pinned, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      cuda_rollback_batch_seqs(1, ragged ? 0 : S, ragged, 1, d_tree_alt_ctrl, d_tree_alt_ctrl + 1, skip_deferred_gdn, M);
      return;
    }
    const int32_t tas = tree_alt_start & 0xFFFF;
    const int32_t tap = (tree_alt_start >> 16) & 0xFF;
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const int32_t* r_tok_off = ragged ? d_b_tok_off : nullptr;
    const size_t ple_seq_stride = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const size_t gdn_conv_layer_elems = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_conv_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_conv_layer_elems;
    const size_t gdn_S_layer_elems = static_cast<size_t>(Hv) * dk * dv;
    const size_t gdn_S_seq_stride = static_cast<size_t>(cfg.n_linear) * gdn_S_layer_elems;
    const int32_t Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const size_t kv_hd_data = use_batch_nvfp4_kv ? static_cast<size_t>(hd >> 1) : static_cast<size_t>(hd);
    const size_t kv_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv * kv_hd_data;
    const size_t kv_seq_stride = static_cast<size_t>(cfg.n_full) * kv_layer_elems;
    const size_t kv_bsc_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
    const size_t kv_bsc_seq_stride = static_cast<size_t>(cfg.n_full) * kv_bsc_layer_elems;
    const size_t kv_sc_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv;
    const size_t kv_sc_seq_stride = static_cast<size_t>(cfg.n_full) * kv_sc_layer_elems;

    if (cfg.ple_layer_id >= 0 && d_b_ple_conv && d_b_ple_conv_bak) {
      k_ple_conv_rollback_batch_seqs<<<dim3((hc_dim + 255) / 256, 1), 256, 0, stream>>>(
          d_b_ver_ple_normc, d_b_ple_conv, d_b_ple_conv_bak, ple_seq_stride,
          d_b_slot_ids, d_b_m_acc, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, 1, S, r_tok_off,
          tree_alt_start, alt_cnt);
    }
    const size_t ver_stride = static_cast<size_t>(batch_ver_cap);
    const bool skip_tree_conv_rb = (skip_deferred_gdn && gdn_defer_conv_ready_pass0(1, S, ragged, 1, M));
    const bool fuse_tree_conv_rb =
        (!skip_tree_conv_rb && cfg.gdn_conv_kernel == 4 && cfg.n_linear > 0 && conv_dim > 0 &&
         strata_gdn_rollback_fuse() &&
         d_b_ver_qkv != nullptr && d_b_gdn_conv != nullptr && d_b_gdn_conv_bak != nullptr);
    if (fuse_tree_conv_rb) {
      k_gdn_conv_rollback_all_layers_k4<<<dim3((conv_dim + 255) / 256, 1, cfg.n_linear), 256, 0, stream>>>(
          d_b_ver_qkv, d_b_gdn_conv, d_b_gdn_conv_bak, ver_stride * static_cast<size_t>(conv_dim),
          gdn_conv_seq_stride, gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
          conv_dim, 1, S, cfg.n_linear, r_tok_off, tree_alt_start, alt_cnt);
    }
    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (L.is_full) {
        if (use_batch_nvfp4_kv && d_b_kv_k_f8 && d_b_kv_v_f8) {
          const size_t si = static_cast<size_t>(L.state_index);
          const size_t kv_off = static_cast<size_t>(slot_id) * kv_seq_stride + si * kv_layer_elems;
          const size_t bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq_stride + si * kv_bsc_layer_elems;
          const size_t sc_off = static_cast<size_t>(slot_id) * kv_sc_seq_stride + si * kv_sc_layer_elems;
          const int32_t kv_stride_f4 = Hkv * (hd >> 1);
          const int32_t bsc_stride_f4 = Hkv * (hd >> 4);
          k_kv_copy_slots_nvfp4<<<(kv_stride_f4 + 255) / 256, 256, 0, stream>>>(
              d_b_kv_k_f8 + kv_off, d_b_kv_v_f8 + kv_off,
              d_b_kv_ksc_f4 + bsc_off, d_b_kv_vsc_f4 + bsc_off,
              d_b_kv_ks_f8 + sc_off, d_b_kv_vs_f8 + sc_off,
              d_b_pos, tas, tap + 1, alt_cnt, kv_stride_f4, bsc_stride_f4, Hkv);
        }
        continue;
      }
      const size_t si = static_cast<size_t>(L.state_index);
      if (cfg.gdn_conv_kernel == 4 && !skip_tree_conv_rb && !fuse_tree_conv_rb) {
        k_gdn_conv_rollback_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, 1), 256, 0, stream>>>(
            d_b_ver_qkv + si * ver_stride * conv_dim, d_b_gdn_conv, d_b_gdn_conv_bak,
            gdn_conv_seq_stride, si * gdn_conv_layer_elems, d_b_slot_ids, d_b_m_acc,
            conv_dim, 1, S, r_tok_off, tree_alt_start, alt_cnt);
      }
      if (dk == 128 && dv == 128 && !skip_deferred_gdn) {
        k_gdn_recurrence_rollback_batch_seqs_v4_s2<<<dim3(Hv, 2, 1), 256, 0, stream>>>(
            d_b_ver_qkv_act + si * ver_stride * conv_dim,
            d_b_ver_beta + si * ver_stride * Hv,
            d_b_ver_alpha + si * ver_stride * Hv,
            L.ssm_dt, L.ssm_a, d_b_gdn_S, d_b_gdn_S_bak, gdn_S_seq_stride, si * gdn_S_layer_elems,
            d_b_slot_ids, d_b_m_acc, conv_dim, Hk, Hv, 1, S, cfg.is_neutr, d_tbl, r_tok_off, d_b_gdn_S_buf_idx,
            tree_alt_start, alt_cnt);
      }
    }
  }

  // Snapshot pre-verify GDN conv + PLE conv states (GDN S [56.6 MB] is saved in-kernel inside k_gdn_recurrence_batch!)
  void cuda_snapshot_verify_state(int32_t eff_loop_T = 1) {
    const int conv_dim = cfg.gdn_key_heads * cfg.gdn_key_dim * 2 + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t gdn_conv_bytes = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1) * sizeof(float);
    for (int i = 0; i < cfg.n_linear; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv_bak + static_cast<size_t>(i) * conv_dim * (cfg.gdn_conv_kernel - 1),
                                 d_gdn_conv[i], gdn_conv_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    if (loop_pack.loaded && eff_loop_T >= 2 && loop_n_core_lin > 0) {
      const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& ls = loop_single_state[ep];
        if (!ls.ready || !ls.d_gdn_conv_bak) continue;
        for (int32_t i = 0; i < loop_n_core_lin; ++i) {
          const size_t si = static_cast<size_t>(loop_core_lin_first + i);
          CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_conv_bak + static_cast<size_t>(i) * conv_dim * (cfg.gdn_conv_kernel - 1),
                                     ls.d_gdn_conv[si], gdn_conv_bytes, cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
    if (cfg.ple_layer_id >= 0 && d_ple_conv_state && d_ple_conv_bak) {
      const size_t ple_st_bytes = static_cast<size_t>(cfg.hc_count) * cfg.hidden *
                                  (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_bak, d_ple_conv_state, ple_st_bytes, cudaMemcpyDeviceToDevice, stream));
    }
  }

  // Exact bit-identical rollback of GDN + PLE recurrent states to `m_acc` accepted steps (0 GDN S D2D copies!)
  void cuda_rollback_to_accepted(int32_t m_acc, int32_t eff_loop_T = 1) {
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_conv_bytes = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1) * sizeof(float);

    if (cfg.ple_layer_id >= 0 && d_ple_conv_state && d_ple_conv_bak) {
      const size_t ple_st_bytes = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, d_ple_conv_bak, ple_st_bytes, cudaMemcpyDeviceToDevice, stream));
      const auto& Lple = layers[static_cast<size_t>(cfg.ple_layer_id)];
      k_ple_conv_add_batch<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
          d_ver_ple_normc, nullptr, Lple.ple_conv1d, d_ple_conv_state, nullptr,
          hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, m_acc,
          cfg.is_neutr, d_tbl, d_excess, d_tail);
    }

    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (L.is_full) continue;
      const size_t si = static_cast<size_t>(L.state_index);
      CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv[si], d_gdn_conv_bak + si * conv_dim * (cfg.gdn_conv_kernel - 1), gdn_conv_bytes, cudaMemcpyDeviceToDevice, stream));
      k_gdn_conv_silu_batch<<<(conv_dim + 63) / 64, 64, 0, stream>>>(
          d_ver_qkv + si * kMaxVerifyM * conv_dim, L.ssm_conv1d, d_gdn_conv[si], nullptr,
          conv_dim, cfg.gdn_conv_kernel, m_acc, cfg.is_neutr, d_tbl, d_excess, d_tail);
      k_gdn_recurrence_batch<true><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
          d_ver_qkv_act + si * kMaxVerifyM * conv_dim,
          d_ver_beta + si * kMaxVerifyM * Hv,
          d_ver_alpha + si * kMaxVerifyM * Hv,
          L.ssm_dt, L.ssm_a, d_gdn_S[si], nullptr,
          conv_dim, Hk, Hv, dk, dv, m_acc, cfg.is_neutr, d_tbl, d_excess, d_tail,
          d_gdn_S_bak + si * Hv * dk * dv, nullptr);
    }
    if (loop_pack.loaded && eff_loop_T >= 2 && loop_n_core_lin > 0) {
      const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& ls = loop_single_state[ep];
        if (!ls.ready || !ls.d_gdn_conv_bak || !ls.d_gdn_S_bak || !ls.d_ver_qkv) continue;
        for (int32_t il = loop_pack.core_start; il < loop_pack.core_end; ++il) {
          const auto& L = layers[static_cast<size_t>(il)];
          if (L.is_full) continue;
          const size_t si = static_cast<size_t>(L.state_index);
          const size_t li = static_cast<size_t>(L.state_index - loop_core_lin_first);
          CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_conv[si], ls.d_gdn_conv_bak + li * conv_dim * (cfg.gdn_conv_kernel - 1), gdn_conv_bytes, cudaMemcpyDeviceToDevice, stream));
          k_gdn_conv_silu_batch<<<(conv_dim + 63) / 64, 64, 0, stream>>>(
              ls.d_ver_qkv + li * kMaxVerifyM * conv_dim, L.ssm_conv1d, ls.d_gdn_conv[si], nullptr,
              conv_dim, cfg.gdn_conv_kernel, m_acc, cfg.is_neutr, d_tbl, d_excess, d_tail);
          k_gdn_recurrence_batch<true><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
              ls.d_ver_qkv_act + li * kMaxVerifyM * conv_dim,
              ls.d_ver_beta + li * kMaxVerifyM * Hv,
              ls.d_ver_alpha + li * kMaxVerifyM * Hv,
              L.ssm_dt, L.ssm_a, ls.d_gdn_S[si], nullptr,
              conv_dim, Hk, Hv, dk, dv, m_acc, cfg.is_neutr, d_tbl, d_excess, d_tail,
              ls.d_gdn_S_bak + li * Hv * dk * dv, nullptr);
        }
      }
    }
  }

  static inline bool fused_lm_m1_enabled() {
    static const bool en = []() {
      const char* ev = getenv("NEUTR_QWEN_FUSED_LM_M1");
      return !(ev && ev[0] != '\0' && atoi(ev) == 0);
    }();
    return en;
  }

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DEVLOOP_COND_MTP

#ifdef QWEN_FLASH_SEC_DEVLOOP_VERIFY_BATCH
#ifdef STRATA_GPU
  int32_t cuda_verify_round(int32_t first_tok, int32_t pos, const int32_t* drafts, int32_t K,
                            int32_t* out_emitted, bool /*update_mtp_rin*/) {
    const int32_t M = K + 1;
    if (!ensure_single_kv_mapped(pos + M + 64)) return 0;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    const size_t pre_hist_len = tok_hist.size();

    // 1. Host-RAM PLE lookups for [first_tok, drafts[0..K-1]]
    h_step_toks_pinned[0] = first_tok;
    for (int j = 0; j < K; ++j) h_step_toks_pinned[j + 1] = drafts[j];
    h_step_pos_pinned[0] = pos;

    if (cfg.ple_layer_id >= 0) {
      lookup_ple_batch_hist(h_step_toks_pinned, M, tok_hist, h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned,
                                 static_cast<size_t>(M) * ple_dim * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // 2+3. Snapshot pre-verify state + execute M-token batched target forward pass (ALL inside 1 CUDA Graph in mode 0!)
    // [NEW-P0-2] Resolve eff_loop_T ONCE before snapshot/rollback, grow scratch_cap_m >= M, and pass explicit loop_T_override!
    const int32_t orig_base_T = (loop_pack.loaded && cur_single_loop_passes > 1)
        ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
    int32_t eff_loop_T = resolve_single_loop_passes();
    if (eff_loop_T >= 2 && M > loop_pack.scratch_cap_m) {
      bool realloced = false;
      if (!loop_pack.ensure_scratch_cap(M, stream, &realloced)) {
        eff_loop_T = 1;
      } else if (realloced) {
        destroy_loop_graphs();
      }
    }
    l2_pin.pin_gdn_state(stream, d_gdn_S_slab, d_gdn_S_slab_bytes);
    const int32_t ver_s_lm_mode = can_use_fused_lm_plain(M) ? 6 : 0;
    if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() && M <= kMaxVerifyM &&
        !hyperloop_cfg.enabled &&
        !loop_pack.adaptive_halt_active(eff_loop_T)) {
      if (eff_loop_T == 1) {
        if (!graph_captured[M]) {
          graph_captured[M] = true;
          (void)try_capture_and_instantiate_graph(stream, &decode_graphs[M], &decode_graph_execs[M], "single_verify", [&]() {
            cuda_snapshot_verify_state(1);
            enqueue_cuda_forward_batch(M, ver_s_lm_mode, true, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
          });
        }
        if (decode_graph_execs[M] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(decode_graph_execs[M], stream));
        } else {
          cuda_snapshot_verify_state(1);
          enqueue_cuda_forward_batch(M, ver_s_lm_mode, true, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
        }
      } else {
        const int32_t ep = eff_loop_T - 2;
        if (!loop_graph_captured[ep][M]) {
          loop_graph_captured[ep][M] = true;
          (void)try_capture_and_instantiate_graph(stream, &loop_decode_graphs[ep][M], &loop_decode_graph_execs[ep][M], "single_loop_verify", [&]() {
            cuda_snapshot_verify_state(eff_loop_T);
            enqueue_cuda_forward_batch(M, ver_s_lm_mode, true, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
          });
        }
        if (loop_decode_graph_execs[ep][M] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(loop_decode_graph_execs[ep][M], stream));
        } else {
          cuda_snapshot_verify_state(eff_loop_T);
          enqueue_cuda_forward_batch(M, ver_s_lm_mode, true, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
        }
      }
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() && M <= kMaxVerifyM &&
               !hyperloop_cfg.enabled &&
               try_launch_loop_cond_halt_graph(
                   strata::LOOP_COND_KIND_SINGLE_VERIFY, eff_loop_T, M,
                   has_mtp ? 1u : 0u,
                   ver_s_lm_mode, true, has_mtp, false, 1, 0, 0, eff_loop_T,
                   [&]() { cuda_snapshot_verify_state(eff_loop_T); })) {
      // [GCPU Upgrade #1] Zero-CPU-sync conditional-IF adaptive halt verify graph launched!
    } else {
      cuda_snapshot_verify_state(eff_loop_T);
      enqueue_cuda_forward_batch(M, ver_s_lm_mode, true, has_mtp, false, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_loop_T);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 4. Exact greedy prefix acceptance!
    int32_t m_acc = 1;  // first_tok at pos always emits h_next_toks_pinned[0]
    out_emitted[0] = h_next_toks_pinned[0];
    for (int j = 0; j < K; ++j) {
      if (h_next_toks_pinned[j] == drafts[j]) {
        out_emitted[j + 1] = h_next_toks_pinned[j + 1];
        m_acc = j + 2;
      } else {
        break;
      }
    }

    // 5. Roll back GDN/PLE/tok_hist if any draft was rejected (CUDA-Graphed -> 1 launch instead of 145!)
    if (m_acc < M) {
      if (cfg.use_cuda_graph && m_acc >= 1 && m_acc <= kMaxVerifyM) {
        if (eff_loop_T == 1) {
          if (!rollback_captured[m_acc]) {
            rollback_captured[m_acc] = true;
            (void)try_capture_and_instantiate_graph(stream, &rollback_graphs[m_acc], &rollback_graph_execs[m_acc], "single_rollback", [&]() {
              cuda_rollback_to_accepted(m_acc, 1);
            });
          }
          if (rollback_graph_execs[m_acc] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(rollback_graph_execs[m_acc], stream));
          } else {
            cuda_rollback_to_accepted(m_acc, 1);
          }
        } else {
          const int32_t ep = eff_loop_T - 2;
          if (!loop_rollback_captured[ep][m_acc]) {
            loop_rollback_captured[ep][m_acc] = true;
            (void)try_capture_and_instantiate_graph(stream, &loop_rollback_graphs[ep][m_acc], &loop_rollback_graph_execs[ep][m_acc], "single_loop_rollback", [&]() {
              cuda_rollback_to_accepted(m_acc, eff_loop_T);
            });
          }
          if (loop_rollback_graph_execs[ep][m_acc] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(loop_rollback_graph_execs[ep][m_acc], stream));
          } else {
            cuda_rollback_to_accepted(m_acc, eff_loop_T);
          }
        }
      } else {
        cuda_rollback_to_accepted(m_acc, eff_loop_T);
      }
      tok_hist.resize(pre_hist_len + static_cast<size_t>(m_acc));
    }
    if (hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2 && eff_loop_T == 1) {
      propagate_hyperloop_banks_single(pos, m_acc, orig_base_T, 1);
    }
    if (has_mtp && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_mtp_qsa_sel_blks) {
      const int32_t* src_blks = d_qsa_guide_sel_blks ? d_qsa_guide_sel_blks : d_qsa_sel_blks;
      const int32_t* src_nsel = d_qsa_guide_n_sel ? d_qsa_guide_n_sel : d_qsa_n_sel;
      k_mtp_qsa_snapshot_single<<<1, 256, 0, stream>>>(
          src_blks, src_nsel, d_step_pos, m_acc - 1,
          d_mtp_qsa_sel_blks, d_mtp_qsa_n_sel, d_mtp_qsa_tail0,
          1, mtp_qsa_min_ctx, mtp_qsa_local_win);
    }
    cur_pos = pos + m_acc - 1;
    return m_acc;
  }

  // V8 Level 4: Exact bit-identical rollback when top-2 alt branch wins!
  // Replays GDN + PLE along [0, tree_alt_start .. tree_alt_start + alt_cnt - 1], compacts Full-Attn KV slots
  // [pos0 + tree_alt_start .. +alt_cnt-1] -> [pos0 + 1 .. +alt_cnt], and compacts d_mtp_rin[1 .. alt_cnt].
  void cuda_rollback_tree_alt(int32_t tree_alt_start, int32_t alt_cnt) {
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t gdn_conv_bytes = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1) * sizeof(float);
    const int32_t kv_stride = cfg.n_kv_heads * cfg.head_dim;

    if (cfg.ple_layer_id >= 0 && d_ple_conv_state && d_ple_conv_bak) {
      const size_t ple_st_bytes = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size * sizeof(float);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, d_ple_conv_bak, ple_st_bytes, cudaMemcpyDeviceToDevice, stream));
      const auto& Lple = layers[static_cast<size_t>(cfg.ple_layer_id)];
      k_ple_conv_add_batch<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
          d_ver_ple_normc, nullptr, Lple.ple_conv1d, d_ple_conv_state, nullptr,
          hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, tree_alt_start + alt_cnt,
          cfg.is_neutr, d_tbl, d_excess, d_tail, 0, tree_alt_start, alt_cnt);
    }

    for (int il = 0; il < cfg.n_layers; ++il) {
      const auto& L = layers[static_cast<size_t>(il)];
      if (L.is_full) {
        if (use_nvfp4_kv) {
          const int32_t kv_stride_f4 = cfg.n_kv_heads * (cfg.head_dim >> 1);
          const int32_t bsc_stride_f4 = cfg.n_kv_heads * (cfg.head_dim >> 4);
          k_kv_copy_slots_nvfp4<<<(kv_stride_f4 + 255) / 256, 256, 0, stream>>>(
              d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
              d_kv_ksc_f4[L.state_index], d_kv_vsc_f4[L.state_index],
              d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
              tree_alt_start, 1, alt_cnt, kv_stride_f4, bsc_stride_f4, cfg.n_kv_heads);
        } else if (use_fp8_kv) {
          k_kv_copy_slots_fp8<<<(kv_stride + 255) / 256, 256, 0, stream>>>(
              d_kv_k_f8[L.state_index], d_kv_v_f8[L.state_index],
              d_kv_ks_f8[L.state_index], d_kv_vs_f8[L.state_index], d_step_pos,
              tree_alt_start, 1, alt_cnt, kv_stride, cfg.n_kv_heads);
        } else if (use_fp16_kv) {
          k_kv_copy_slots_fp16<<<(kv_stride + 255) / 256, 256, 0, stream>>>(
              d_kv_k_h[L.state_index], d_kv_v_h[L.state_index], d_step_pos,
              tree_alt_start, 1, alt_cnt, kv_stride);
        } else {
          k_kv_copy_slots<<<(kv_stride + 255) / 256, 256, 0, stream>>>(
              d_kv_k[L.state_index], d_kv_v[L.state_index], d_step_pos,
              tree_alt_start, 1, alt_cnt, kv_stride);
        }
      } else {
        const size_t si = static_cast<size_t>(L.state_index);
        CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv[si], d_gdn_conv_bak + si * conv_dim * (cfg.gdn_conv_kernel - 1), gdn_conv_bytes, cudaMemcpyDeviceToDevice, stream));
        k_gdn_conv_silu_batch<<<(conv_dim + 63) / 64, 64, 0, stream>>>(
            d_ver_qkv + si * kMaxVerifyM * conv_dim, L.ssm_conv1d, d_gdn_conv[si], nullptr,
            conv_dim, cfg.gdn_conv_kernel, tree_alt_start + alt_cnt, cfg.is_neutr, d_tbl, d_excess, d_tail,
            0, tree_alt_start, alt_cnt);
        k_gdn_recurrence_batch<true><<<dim3(Hv, (dv + 31) / 32), 128, 0, stream>>>(
            d_ver_qkv_act + si * kMaxVerifyM * conv_dim,
            d_ver_beta + si * kMaxVerifyM * Hv,
            d_ver_alpha + si * kMaxVerifyM * Hv,
            L.ssm_dt, L.ssm_a, d_gdn_S[si], nullptr,
            conv_dim, Hk, Hv, dk, dv, tree_alt_start + alt_cnt, cfg.is_neutr, d_tbl, d_excess, d_tail,
            d_gdn_S_bak + si * Hv * dk * dv, nullptr, 0, tree_alt_start, alt_cnt);
      }
    }
    if (has_mtp && d_mtp_rin) {
      for (int32_t j = 0; j < alt_cnt; ++j) {
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin + static_cast<size_t>(1 + j) * hc_dim,
                                   d_mtp_rin + static_cast<size_t>(tree_alt_start + j) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
  }

  // V8 Level 4: Exact Top-2 Root Tree Verification Round!
  // Layout: [first_tok, d_main[0..K_main-1], d_alt[0..K_alt-1]], M = 1 + K_main + K_alt <= kMaxVerifyM.
  // Guarantees 100.000% bit-exact greedy parity & state identity vs sequential K=0 decoding!
  int32_t cuda_verify_tree_round(int32_t first_tok, int32_t pos,
                                 const int32_t* d_main, int32_t K_main,
                                 const int32_t* d_alt, int32_t K_alt,
                                 int32_t* out_emitted) {
    const int32_t tree_alt_start = 1 + K_main;
    const int32_t M = tree_alt_start + K_alt;
    if (!ensure_single_kv_mapped(pos + M + 64)) return 0;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    const size_t pre_hist_len = tok_hist.size();

    h_step_toks_pinned[0] = first_tok;
    for (int32_t j = 0; j < K_main; ++j) h_step_toks_pinned[1 + j] = d_main[j];
    for (int32_t j = 0; j < K_alt; ++j) h_step_toks_pinned[tree_alt_start + j] = d_alt[j];
    h_step_pos_pinned[0] = pos;

    if (cfg.ple_layer_id >= 0) {
      lookup_ple_host_ram(first_tok, h_ple_emb_pinned);
      const size_t keep_n = std::min<size_t>(tok_hist.size(), static_cast<size_t>(cfg.ple_ngram_size + 2));
      std::vector<int32_t> alt_hist(tok_hist.end() - static_cast<ptrdiff_t>(keep_n), tok_hist.end());
      for (int32_t j = 0; j < K_main; ++j) {
        lookup_ple_host_ram(d_main[j], h_ple_emb_pinned + static_cast<size_t>(1 + j) * ple_dim);
      }
      for (int32_t j = 0; j < K_alt; ++j) {
        lookup_ple_host_ram_hist(d_alt[j], alt_hist, h_ple_emb_pinned + static_cast<size_t>(tree_alt_start + j) * ple_dim);
      }
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned,
                                 static_cast<size_t>(M) * ple_dim * sizeof(float),
                                 cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    l2_pin.pin_gdn_state(stream, d_gdn_S_slab, d_gdn_S_slab_bytes);
    const int32_t tree_lm_mode = can_use_fused_lm_plain(M) ? 6 : 0;
    // [NEW-P0-2] cuda_verify_tree_round snapshots & rolls back T=1 only: force explicit loop_T_override = 1!
    if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() && M <= kMaxVerifyM) {
      if (!tree_decode_captured[M][tree_alt_start]) {
        tree_decode_captured[M][tree_alt_start] = true;
        (void)try_capture_and_instantiate_graph(stream, &tree_decode_graphs[M][tree_alt_start], &tree_decode_graph_execs[M][tree_alt_start], "single_tree_verify", [&]() {
          cuda_snapshot_verify_state(1);
          enqueue_cuda_forward_batch(M, tree_lm_mode, true, has_mtp, false, 1, tree_alt_start, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
        });
      }
      if (tree_decode_graph_execs[M][tree_alt_start] != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(tree_decode_graph_execs[M][tree_alt_start], stream));
      } else {
        cuda_snapshot_verify_state(1);
        enqueue_cuda_forward_batch(M, tree_lm_mode, true, has_mtp, false, 1, tree_alt_start, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
      }
    } else {
      cuda_snapshot_verify_state(1);
      enqueue_cuda_forward_batch(M, tree_lm_mode, true, has_mtp, false, 1, tree_alt_start, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int32_t m_acc = 1;
    out_emitted[0] = h_next_toks_pinned[0];
    if (h_next_toks_pinned[0] == d_main[0]) {
      for (int32_t j = 0; j < K_main; ++j) {
        if (h_next_toks_pinned[j] == d_main[j]) {
          out_emitted[j + 1] = h_next_toks_pinned[j + 1];
          m_acc = j + 2;
        } else {
          break;
        }
      }
      if (m_acc < tree_alt_start) {
        if (cfg.use_cuda_graph && m_acc >= 1 && m_acc <= kMaxVerifyM) {
          if (!rollback_captured[m_acc]) {
            rollback_captured[m_acc] = true;
            (void)try_capture_and_instantiate_graph(stream, &rollback_graphs[m_acc], &rollback_graph_execs[m_acc], "single_tree_main_rollback", [&]() {
              cuda_rollback_to_accepted(m_acc);
            });
          }
          if (rollback_graph_execs[m_acc] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(rollback_graph_execs[m_acc], stream));
          } else {
            cuda_rollback_to_accepted(m_acc);
          }
        } else {
          cuda_rollback_to_accepted(m_acc);
        }
        if (cfg.ple_layer_id >= 0) tok_hist.resize(pre_hist_len + static_cast<size_t>(m_acc));
      }
    } else if (K_alt > 0 && h_next_toks_pinned[0] == d_alt[0]) {
      // Alt branch won!
      out_emitted[1] = h_next_toks_pinned[tree_alt_start];
      m_acc = 2;
      for (int32_t j = 1; j < K_alt; ++j) {
        if (h_next_toks_pinned[tree_alt_start + j - 1] == d_alt[j]) {
          out_emitted[j + 1] = h_next_toks_pinned[tree_alt_start + j];
          m_acc = j + 2;
        } else {
          break;
        }
      }
      const int32_t alt_cnt = m_acc - 1;
      if (cfg.use_cuda_graph && alt_cnt >= 1 && alt_cnt < 3) {
        if (!tree_rb_captured[tree_alt_start][alt_cnt]) {
          tree_rb_captured[tree_alt_start][alt_cnt] = true;
          (void)try_capture_and_instantiate_graph(stream, &tree_rb_graphs[tree_alt_start][alt_cnt], &tree_rb_graph_execs[tree_alt_start][alt_cnt], "single_tree_alt_rollback", [&]() {
            cuda_rollback_tree_alt(tree_alt_start, alt_cnt);
          });
        }
        if (tree_rb_graph_execs[tree_alt_start][alt_cnt] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(tree_rb_graph_execs[tree_alt_start][alt_cnt], stream));
        } else {
          cuda_rollback_tree_alt(tree_alt_start, alt_cnt);
        }
      } else {
        cuda_rollback_tree_alt(tree_alt_start, alt_cnt);
      }
      if (cfg.ple_layer_id >= 0) {
        tok_hist.resize(pre_hist_len + 1);
        for (int32_t j = 0; j < alt_cnt; ++j) tok_hist.push_back(d_alt[j]);
      }
    } else {
      // Both main and alt rejected at root -> roll back to m_acc = 1!
      if (cfg.use_cuda_graph) {
        if (!rollback_captured[1]) {
          rollback_captured[1] = true;
          (void)try_capture_and_instantiate_graph(stream, &rollback_graphs[1], &rollback_graph_execs[1], "single_tree_root_rollback", [&]() {
            cuda_rollback_to_accepted(1);
          });
        }
        if (rollback_graph_execs[1] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(rollback_graph_execs[1], stream));
        } else {
          cuda_rollback_to_accepted(1);
        }
      } else {
        cuda_rollback_to_accepted(1);
      }
      if (cfg.ple_layer_id >= 0) tok_hist.resize(pre_hist_len + 1);
    }

    if (has_mtp && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_mtp_qsa_sel_blks) {
      invalidate_single_mtp_qsa();
    }
    cur_pos = pos + m_acc - 1;
    return m_acc;
  }

  // Cost-aware per-(T, ctx) DFlash2 p_min policy (0 graph recaptures via Wave 0 device-scalar d_p_min!).
  // Tightens draft tail pruning when verify cost rises (T >= 2 or long context >= 32K).
  static inline float effective_df2_pmin(int32_t loop_T, int32_t pos, float base_pmin) {
    static const bool adaptive_en = []() {
      const char* ev = getenv("STRATA_DF2_ADAPTIVE_PMIN");
      return !(ev && ev[0] == '0');
    }();
    static const float floor_t2 = []() {
      const char* ev = getenv("STRATA_DF2_PMIN_T2");
      return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.12f;
    }();
    static const float floor_t3_or_long = []() {
      const char* ev = getenv("STRATA_DF2_PMIN_T3");
      return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.18f;
    }();
    const float b = (base_pmin > 0.0f) ? base_pmin : 0.0f;
    if (!adaptive_en) return b;
    if (loop_T <= 1 && pos < 32768) return b;
    if (loop_T == 2 && pos < 32768) return std::max(b, floor_t2);
    return std::max(b, floor_t3_or_long);
  }

  // Exact CUDA Hybrid Suffix-Lookup + MTP Speculative Decoding loop with streaming & stop tokens!
  int32_t cuda_spec_decode_stream(int32_t first_tok, int32_t start_pos, int32_t n_gen,
                                  int32_t draft_k, float min_p,
                                  const int32_t* stop_toks, int32_t n_stop_toks,
                                  strata_token_cb_t on_tokens, void* user_data,
                                  int32_t* out_tokens) {
    if (n_gen <= 0) return 0;
    const bool use_df2 = (df2.loaded && df2.enabled);
    const bool has_verify_bak = (d_gdn_conv_bak != nullptr && d_gdn_S_bak != nullptr);
    if ((!use_df2 && !has_mtp && !cfg.suffix_lookup) || !has_verify_bak || draft_k <= 0) {
      int32_t tok = first_tok;
      int32_t pos = start_pos;
      int32_t written = 0;
      for (int32_t i = 0; i < n_gen; ++i) {
        tok = cuda_step(tok, pos++, nullptr);
        if (out_tokens) out_tokens[written] = tok;
        written += 1;
        const bool hit_stop = is_stop_token_in(tok, stop_toks, n_stop_toks);
        if (on_tokens && on_tokens(&tok, 1, user_data) != 0) break;
        if (hit_stop) break;
      }
      return written;
    }

    const int32_t max_k = std::min(draft_k, kMaxMtpDraftK);
    const size_t hc_dim = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    int32_t written = 0;
    int32_t cur_tok = first_tok;
    int32_t pos = start_pos;
    record_committed_token(start_pos, first_tok);

    int32_t tree_mode = cfg.tree_spec;
    if (const char* ev = getenv("STRATA_TREE_SPEC")) tree_mode = atoi(ev);
    if (tree_mode < 0) tree_mode = 0;
    if (tree_mode > 2) tree_mode = 2;
    if (min_p == 0.0f) {
      if (const char* ev = getenv("STRATA_SPEC_MIN_P")) min_p = static_cast<float>(atof(ev));
    }
    int32_t suf_max_k = suffix_max_k;
    if (const char* ev = getenv("STRATA_SUFFIX_MAX_K")) {
      suf_max_k = std::max<int32_t>(0, std::min<int32_t>(kMaxVerifyM - 1, atoi(ev)));
    }
    bool df2_no_suffix = false;
    if (const char* ev = getenv("STRATA_DF2_NO_SUFFIX")) df2_no_suffix = (atoi(ev) != 0);
    bool df2_full_vocab =
#ifndef STRATA_HIP_AMD
        (strata_qwen_effective_num_sms() >= 80);
#else
        false;
#endif
    if (const char* ev = getenv("STRATA_DF2_FULL_VOCAB"); ev && ev[0]) df2_full_vocab = (atoi(ev) != 0);

    while (written < n_gen) {
      const int32_t rem = n_gen - written;
      const int32_t ctx_rem = std::max<int32_t>(0, cfg.max_context - 1 - pos);
      const int32_t K_want = std::min(max_k, std::min(rem - 1, ctx_rem));
      if (rem <= 1) {
        const int32_t nt = cuda_step(cur_tok, pos, nullptr);
        if (out_tokens) out_tokens[written] = nt;
        written += 1;
        record_committed_token(pos + 1, nt);
        if (on_tokens) (void)on_tokens(&nt, 1, user_data);
        cur_tok = nt;
        pos += 1;
        break;
      }

      // --- Phase 1: Zero-VRAM Adaptive Suffix/N-gram Lookup (K<=15) -> DFlash2 / MTP Fallback ---
      const auto td0 = std::chrono::steady_clock::now();
      int32_t drafts[kMaxVerifyM]{};
      int32_t alt_drafts[4]{};
      int32_t k_actual = 0;
      int32_t k_alt_actual = 0;
      bool used_suffix = false;

      const bool has_neural_draft = (use_df2 || has_mtp);
      if (cfg.suffix_lookup && suf_max_k > 0 && !(use_df2 && df2_no_suffix)) {
        const int32_t max_k_strong = std::min(suf_max_k, std::min(kMaxVerifyM - 1, std::min(rem - 1, ctx_rem)));
        const int32_t max_k_weak = has_neural_draft ? 0 : std::min(std::min(max_k, 4), std::min(rem - 1, ctx_rem));
        const int32_t k_suf = suffix_cache.propose(max_k_strong, max_k_weak, !has_neural_draft, drafts);
        if (k_suf >= 2 || (k_suf >= 1 && (!has_neural_draft || rem <= 3))) {
          k_actual = k_suf;
          used_suffix = true;
        }
      }

      if (!used_suffix && use_df2 && K_want > 0) {
        const int32_t K_df = std::min<int32_t>(K_want, df2.cfg.block_size - 1);
        static const bool df2_no_w2_solo = []() { const char* ev = getenv("STRATA_DF2_NO_W2"); return (ev && atoi(ev) != 0); }();
        const bool use_w2 = (!df2_full_vocab && !df2_no_w2_solo && lm_head_w2_draft.ptr != nullptr && lm_head_w2_draft.cols == cfg.hidden);
        const bool use_short = (!use_w2 && !df2_full_vocab && lm_head_mtp_short.ptr != nullptr && d_mtp_draft_vocab_map != nullptr);
        const RawMatrixDesc& full_df_lm = lm_head_mtp_nvfp4.ptr ? lm_head_mtp_nvfp4 : (df2.own_lm_nvfp4.ptr ? df2.own_lm_nvfp4 : lm_head);
        const RawMatrixDesc& df_lm = use_w2 ? lm_head_w2_draft : (use_short ? lm_head_mtp_short : full_df_lm);
        const int32_t* df_vmap = use_w2 ? d_lm_head_w2_vmap : (use_short ? d_mtp_draft_vocab_map : nullptr);
        const int32_t df_loop_T = (loop_pack.loaded && cur_single_loop_passes > 1)
            ? loop_pack.clamp_passes(cur_single_loop_passes) : 1;
        const float eff_df_pmin = effective_df2_pmin(df_loop_T, pos, min_p);
        int32_t n_valid_df = K_df;
        {  // [W6-A] Ensure current anchor token is tracked in DynCtx before drafting
          const int32_t single_sid = kDf2SingleDynSlot;
          df2_dyn_ctx_append_anchors_batch(1, &single_sid, &cur_tok);
        }
        df2.run_draft_round(
            cublas, cur_tok, pos, K_df, eff_df_pmin,
            tok_embd, df_lm, df_vmap, cfg.use_cuda_graph,
            cfg.is_neutr, d_tbl, d_excess, d_tail, stream,
            drafts, &n_valid_df, use_w2 ? &full_df_lm : nullptr);
        k_actual = std::max<int32_t>(0, std::min<int32_t>(K_df, n_valid_df));
      } else if (!used_suffix && has_mtp && K_want > 0 && (pos - mtp_kv_len) <= kMtpRinRing) {
        // Lazy MTP KV catch-up from d_mtp_rin_hist ring for all committed positions [mtp_kv_len .. pos - 2]!
        // Uses disjoint pinned staging slots (h_step_toks_pinned + kMaxPrefillChunk, h_step_pos_pinned[2])
        // so Step-0 seed (h_step_toks_pinned[0], h_step_pos_pinned[1]) never races with catchup H2D DMA!
        const int32_t target_kv_len = pos - 1;
        bool did_catchup_iter = false;
        while (mtp_kv_len < target_kv_len) {
          if (did_catchup_iter) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
          }
          const int32_t kv_cnt = std::min(target_kv_len - mtp_kv_len, std::min(scratch_max_m, kMtpRinRing));
          mtp_rin_ring_read_d2d(d_mtp_rin, mtp_kv_len, kv_cnt);
          int32_t* h_cu_toks = h_step_toks_pinned + kMaxPrefillChunk;
          for (int32_t i = 0; i < kv_cnt; ++i) {
            h_cu_toks[i] = mtp_tok_hist[static_cast<size_t>(mtp_kv_len + 1 + i)];
          }
          h_step_pos_pinned[2] = mtp_kv_len;
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_cu_toks, static_cast<size_t>(kv_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          if (cfg.use_cuda_graph && kv_cnt <= kMaxVerifyM) {
            if (!mtp_kv_captured[kv_cnt]) {
              mtp_kv_captured[kv_cnt] = true;
              (void)try_capture_and_instantiate_graph(stream, &mtp_kv_graphs[kv_cnt], &mtp_kv_graph_execs[kv_cnt], "single_mtp_kv", [&]() {
                enqueue_cuda_mtp_forward(kv_cnt, true);
              });
            }
            if (mtp_kv_graph_execs[kv_cnt] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(mtp_kv_graph_execs[kv_cnt], stream));
            } else {
              enqueue_cuda_mtp_forward(kv_cnt, true);
            }
          } else {
            enqueue_cuda_mtp_forward(kv_cnt, true);
          }
          mtp_kv_len += kv_cnt;
          did_catchup_iter = true;
        }
        // Seed MTP step 0: Rin[pos - 1] paired with cur_tok (= tok_seq[pos]) at MTP position (pos - 1)
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin,
                                   mtp_rin_ring_ptr(pos - 1),
                                   hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        h_step_toks_pinned[0] = cur_tok;
        h_step_pos_pinned[1] = pos - 1;
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        const int32_t k_alt_cand = (tree_mode > 0 && min_p == 0.0f && cur_single_loop_passes <= 1) ? std::min<int32_t>(tree_mode, rem - 1) : 0;
        const bool do_tree = (k_alt_cand >= 1 && (1 + K_want + k_alt_cand) <= kMaxVerifyM &&
                              (pos + 1 + K_want + k_alt_cand) <= cfg.max_context);

        if (do_tree) {
          // V8 Level 4: Single fused CUDA Graph for K_main + top-2 root alt branch (K_alt = 1 or 2)!
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          auto enqueue_tree_draft = [&]() {
            enqueue_cuda_mtp_forward(1, false, true);
            k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, 0,
                (K_want > 1 || k_alt_cand > 1) ? 1 : 0, d_mtp_draft_tok2, K_want);
            if (k_alt_cand >= 2) {
              CUDA_CHECK(cudaMemcpyAsync(d_mtp_r0_bak, d_mtp_r, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            for (int32_t j = 1; j < K_want; ++j) {
              enqueue_cuda_mtp_forward(1, false, false);
              k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                  d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, j, (j + 1 < K_want) ? 1 : 0);
            }
            if (k_alt_cand >= 2) {
              CUDA_CHECK(cudaMemcpyAsync(d_mtp_rin, d_mtp_r0_bak, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              const int32_t pos_back = (K_want > 2) ? -(K_want - 2) : 0;
              k_mtp_seed_alt_from_buf<<<1, 32, 0, stream>>>(d_mtp_draft_buf, K_want, d_mtp_toks, d_mtp_pos, pos_back);
              enqueue_cuda_mtp_forward(1, false, false);
              k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                  d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, K_want + 1, 0);
            }
          };
          if (cfg.use_cuda_graph) {
            if (!mtp_tree_captured[K_want][k_alt_cand]) {
              mtp_tree_captured[K_want][k_alt_cand] = true;
              if (try_capture_and_instantiate_graph(stream, &mtp_tree_graphs[K_want][k_alt_cand], &mtp_tree_graph_execs[K_want][k_alt_cand], "single_mtp_tree", [&]() {
                    enqueue_tree_draft();
                  })) {
                stats.mtp_graph_captured = 1;
              }
            }
            if (mtp_tree_graph_execs[K_want][k_alt_cand] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(mtp_tree_graph_execs[K_want][k_alt_cand], stream));
            } else {
              enqueue_tree_draft();
            }
          } else {
            enqueue_tree_draft();
          }
          mtp_kv_len = pos;
          CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_mtp_draft_buf,
                                     static_cast<size_t>(K_want + k_alt_cand) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          for (int32_t j = 0; j < K_want; ++j) drafts[k_actual++] = h_next_toks_pinned[j];
          for (int32_t j = 0; j < k_alt_cand; ++j) alt_drafts[k_alt_actual++] = h_next_toks_pinned[K_want + j];
        } else if (min_p == 0.0f) {
          // V8 Level 2: Single fused K-step MTP chain CUDA Graph (1 launch, 1 D2H copy, 0 inter-step bubbles!)
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          auto enqueue_chain = [&]() {
            for (int32_t j = 0; j < K_want; ++j) {
              enqueue_cuda_mtp_forward(1, false, false);
              k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                  d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, j, (j + 1 < K_want) ? 1 : 0);
            }
          };
          if (cfg.use_cuda_graph) {
            if (!mtp_chain_captured[K_want]) {
              mtp_chain_captured[K_want] = true;
              if (try_capture_and_instantiate_graph(stream, &mtp_chain_graphs[K_want], &mtp_chain_graph_execs[K_want], "single_mtp_chain", [&]() {
                    enqueue_chain();
                  })) {
                stats.mtp_graph_captured = 1;
              }
            }
            if (mtp_chain_graph_execs[K_want] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(mtp_chain_graph_execs[K_want], stream));
            } else {
              enqueue_chain();
            }
          } else {
            enqueue_chain();
          }
          mtp_kv_len = pos;
          CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_mtp_draft_buf,
                                     static_cast<size_t>(K_want) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          for (int32_t j = 0; j < K_want; ++j) drafts[k_actual++] = h_next_toks_pinned[j];
        } else {
          // V8.5: Single fused K-step confidence-gated MTP chain CUDA Graph (0 inter-step host syncs!)
          // min_p > 0: per-step top-1 prob >= min_p; min_p < 0: cumulative prod(top-1 probs) >= -min_p!
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          const int32_t dv = (lm_head_mtp_short.ptr != nullptr) ? lm_head_mtp_short.rows : cfg.vocab;
          auto enqueue_chain_prob = [&]() {
            for (int32_t j = 0; j < K_want; ++j) {
              enqueue_cuda_mtp_forward(1, false, false);
              k_top1_prob_single<<<1, 1024, 0, stream>>>(d_logits, dv, d_argmax_val, d_top1_prob + j);
              k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                  d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, j, (j + 1 < K_want) ? 1 : 0);
            }
          };
          if (cfg.use_cuda_graph) {
            if (!mtp_chain_prob_captured[K_want]) {
              mtp_chain_prob_captured[K_want] = true;
              if (try_capture_and_instantiate_graph(stream, &mtp_chain_prob_graphs[K_want], &mtp_chain_prob_graph_execs[K_want], "single_mtp_chain_prob", [&]() {
                    enqueue_chain_prob();
                  })) {
                stats.mtp_graph_captured = 1;
              }
            }
            if (mtp_chain_prob_graph_execs[K_want] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(mtp_chain_prob_graph_execs[K_want], stream));
            } else {
              enqueue_chain_prob();
            }
          } else {
            enqueue_chain_prob();
          }
          mtp_kv_len = pos;
          CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_mtp_draft_buf,
                                     static_cast<size_t>(K_want) * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(h_top1_prob_pinned, d_top1_prob,
                                     static_cast<size_t>(K_want) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          if (K_want > 0) {
            const float p0 = h_top1_prob_pinned[0];
            if (std::isfinite(p0) && p0 > 0.0f && p0 <= 1.0f) single_last_top1_prob = p0;
          }
          float cum_p = 1.0f;
          const bool use_cum = (min_p < 0.0f);
          const float thresh = use_cum ? (-min_p) : min_p;
          for (int32_t j = 0; j < K_want; ++j) {
            const float pj = h_top1_prob_pinned[j];
            if (use_cum) {
              cum_p *= pj;
              if (cum_p < thresh) break;
            } else {
              if (pj < thresh) break;
            }
            drafts[k_actual++] = h_next_toks_pinned[j];
          }
        }
      }
      const auto td1 = std::chrono::steady_clock::now();
      stats.spec_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

      // --- Phase 2: Fast M=1 step if k_actual == 0, else Exact Batched / Tree Verify ---
      const auto tv0 = std::chrono::steady_clock::now();
      int32_t emitted[kMaxVerifyM]{};
      int32_t m_acc = 1;
      if (k_actual == 0) {
        emitted[0] = cuda_step(cur_tok, pos, nullptr);
      } else if (k_alt_actual > 0) {
        m_acc = cuda_verify_tree_round(cur_tok, pos, drafts, k_actual, alt_drafts, k_alt_actual, emitted);
        if (has_mtp && d_mtp_rin_hist && pos >= 0 && pos + m_acc <= cfg.max_context) {
          mtp_rin_ring_write_d2d(pos, d_mtp_rin, m_acc);
        }
      } else {
        m_acc = cuda_verify_round(cur_tok, pos, drafts, k_actual, emitted, has_mtp);
        if (has_mtp && d_mtp_rin_hist && pos >= 0 && pos + m_acc <= cfg.max_context) {
          mtp_rin_ring_write_d2d(pos, d_mtp_rin, m_acc);
        }
        if (use_df2) {
          df2.run_inject_accepted(cublas, pos, m_acc, cfg.use_cuda_graph, cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
        }
      }
      if (use_df2) {  // [W6-A] Append accepted single-seq tokens into DynCtx
        const int32_t single_sid = kDf2SingleDynSlot;
        df2_dyn_ctx_append_emitted_batch(1, &single_sid, emitted, kMaxVerifyM, &m_acc);
      }
      {  // [W7-A] Append accepted single-seq tokens into per-slot GPU suffix history ring
        const int32_t single_sid = kDf2SingleDynSlot;
        sdl_hist_append_step_batch(1, &single_sid, &cur_tok, &pos, emitted, kMaxVerifyM, &m_acc);
      }
      if (has_mtp && !use_df2 && d_mtp_rin_hist && (pos + m_acc - 1) - mtp_kv_len >= (kMtpRinRing / 2)) {
        // Eagerly flush MTP KV before the 2048-row ring buffer can ever wrap during long pure-suffix stretches!
        const int32_t target_kv_len = pos + m_acc - 1;
        while (mtp_kv_len < target_kv_len && mtp_kv_len + 1 < static_cast<int32_t>(mtp_tok_hist.size())) {
          const int32_t kv_cnt = std::min(target_kv_len - mtp_kv_len, std::min(scratch_max_m, kMtpRinRing / 2));
          mtp_rin_ring_read_d2d(d_mtp_rin, mtp_kv_len, kv_cnt);
          int32_t* h_cu_toks = h_step_toks_pinned + kMaxPrefillChunk;
          for (int32_t i = 0; i < kv_cnt; ++i) {
            h_cu_toks[i] = mtp_tok_hist[static_cast<size_t>(mtp_kv_len + 1 + i)];
          }
          h_step_pos_pinned[3] = mtp_kv_len;
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_cu_toks, static_cast<size_t>(kv_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 3, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          enqueue_cuda_mtp_forward(kv_cnt, true);
          CUDA_CHECK(cudaStreamSynchronize(stream));
          mtp_kv_len += kv_cnt;
        }
      }
      const auto tv1 = std::chrono::steady_clock::now();
      stats.spec_verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

      stats.spec_rounds += 1;
      stats.spec_drafts_offered += (k_actual + k_alt_actual);
      stats.spec_drafts_accepted += (m_acc - 1);
      if (used_suffix) {
        stats.spec_suffix_drafts_offered += k_actual;
        stats.spec_suffix_drafts_accepted += (m_acc - 1);
      }

      int32_t emit_cnt = 0;
      bool hit_stop = false;
      for (int32_t i = 0; i < m_acc && written < n_gen; ++i) {
        if (out_tokens) out_tokens[written] = emitted[i];
        written += 1;
        emit_cnt += 1;
        record_committed_token(pos + 1 + i, emitted[i]);
        if (is_stop_token_in(emitted[i], stop_toks, n_stop_toks)) {
          hit_stop = true;
          break;
        }
      }
      if (on_tokens && emit_cnt > 0 && on_tokens(emitted, emit_cnt, user_data) != 0) {
        break;
      }
      if (hit_stop) break;
      cur_tok = emitted[m_acc - 1];
      pos += m_acc;
    }
    return written;
  }

  int32_t cuda_spec_decode(int32_t first_tok, int32_t start_pos, int32_t n_gen,
                           int32_t draft_k, float min_p, int32_t* out_tokens) {
    return cuda_spec_decode_stream(first_tok, start_pos, n_gen, draft_k, min_p,
                                   nullptr, 0, nullptr, nullptr, out_tokens);
  }

  void ensure_cuda_batch_pool(int32_t B) {
    if (B <= batch_pool_cap) return;
    if (batch_async_tail_pending && stream) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    for (int m = 0; m <= kMaxBatchSlots; ++m) {
      if (batch_graph_execs[m]) { cudaGraphExecDestroy(batch_graph_execs[m]); batch_graph_execs[m] = nullptr; }
      if (batch_graphs[m]) { cudaGraphDestroy(batch_graphs[m]); batch_graphs[m] = nullptr; }
      batch_graph_captured[m] = false;
      if (batch_graph_lm6_execs[m]) { cudaGraphExecDestroy(batch_graph_lm6_execs[m]); batch_graph_lm6_execs[m] = nullptr; }
      if (batch_graph_lm6[m]) { cudaGraphDestroy(batch_graph_lm6[m]); batch_graph_lm6[m] = nullptr; }
      batch_graph_lm6_captured[m] = false;
      for (int ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        if (loop_batch_graph_execs[ep][m]) { cudaGraphExecDestroy(loop_batch_graph_execs[ep][m]); loop_batch_graph_execs[ep][m] = nullptr; }
        if (loop_batch_graphs[ep][m])      { cudaGraphDestroy(loop_batch_graphs[ep][m]);          loop_batch_graphs[ep][m] = nullptr; }
        loop_batch_graph_captured[ep][m] = false;
      }
      if (batch_mtp_graph_execs[m]) { cudaGraphExecDestroy(batch_mtp_graph_execs[m]); batch_mtp_graph_execs[m] = nullptr; }
      if (batch_mtp_graphs[m]) { cudaGraphDestroy(batch_mtp_graphs[m]); batch_mtp_graphs[m] = nullptr; }
      batch_mtp_graph_captured[m] = false;
      if (batch_mtp_suf_kv_graph_execs[m]) { cudaGraphExecDestroy(batch_mtp_suf_kv_graph_execs[m]); batch_mtp_suf_kv_graph_execs[m] = nullptr; }
      if (batch_mtp_suf_kv_graphs[m]) { cudaGraphDestroy(batch_mtp_suf_kv_graphs[m]); batch_mtp_suf_kv_graphs[m] = nullptr; }
      batch_mtp_suf_kv_captured[m] = false;
      if (batch_rb_ragged_graph_execs[m]) { cudaGraphExecDestroy(batch_rb_ragged_graph_execs[m]); batch_rb_ragged_graph_execs[m] = nullptr; }
      if (batch_rb_ragged_graphs[m]) { cudaGraphDestroy(batch_rb_ragged_graphs[m]); batch_rb_ragged_graphs[m] = nullptr; }
      batch_rb_ragged_captured[m] = false;
      for (int k = 0; k <= kMaxBatchDraftK; ++k) {
        if (batch_mtp_chain_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_graph_execs[m][k]); batch_mtp_chain_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_graphs[m][k]); batch_mtp_chain_graphs[m][k] = nullptr; }
        batch_mtp_chain_captured[m][k] = false;
        if (batch_mtp_chain_prob_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_prob_graph_execs[m][k]); batch_mtp_chain_prob_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_prob_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_prob_graphs[m][k]); batch_mtp_chain_prob_graphs[m][k] = nullptr; }
        batch_mtp_chain_prob_captured[m][k] = false;
        if (batch_mtp_chain_spec_graph_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_chain_spec_graph_execs[m][k]); batch_mtp_chain_spec_graph_execs[m][k] = nullptr; }
        if (batch_mtp_chain_spec_graphs[m][k]) { cudaGraphDestroy(batch_mtp_chain_spec_graphs[m][k]); batch_mtp_chain_spec_graphs[m][k] = nullptr; }
        batch_mtp_chain_spec_captured[m][k] = false;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        batch_mtp_chain_prob_is_cond[m][k] = false;
#endif
      }
#ifdef STRATA_HIP_AMD
      for (int k = 0; k < 2; ++k) {
        if (batch_mtp_hip_step_prob_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_hip_step_prob_execs[m][k]); batch_mtp_hip_step_prob_execs[m][k] = nullptr; }
        if (batch_mtp_hip_step_prob_graphs[m][k]) { cudaGraphDestroy(batch_mtp_hip_step_prob_graphs[m][k]); batch_mtp_hip_step_prob_graphs[m][k] = nullptr; }
        batch_mtp_hip_step_prob_captured[m][k] = false;
      }
      for (int k = 0; k < kMaxBatchDraftK; ++k) {
        if (batch_mtp_hip_step_spec_execs[m][k]) { cudaGraphExecDestroy(batch_mtp_hip_step_spec_execs[m][k]); batch_mtp_hip_step_spec_execs[m][k] = nullptr; }
        if (batch_mtp_hip_step_spec_graphs[m][k]) { cudaGraphDestroy(batch_mtp_hip_step_spec_graphs[m][k]); batch_mtp_hip_step_spec_graphs[m][k] = nullptr; }
        batch_mtp_hip_step_spec_captured[m][k] = false;
      }
#endif
      for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
        if (batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(batch_ver_graph_execs[m][s]); batch_ver_graph_execs[m][s] = nullptr; }
        if (batch_ver_graphs[m][s]) { cudaGraphDestroy(batch_ver_graphs[m][s]); batch_ver_graphs[m][s] = nullptr; }
        batch_ver_graph_captured[m][s] = false;
        if (batch_rb_graph_execs[m][s]) { cudaGraphExecDestroy(batch_rb_graph_execs[m][s]); batch_rb_graph_execs[m][s] = nullptr; }
        if (batch_rb_graphs[m][s]) { cudaGraphDestroy(batch_rb_graphs[m][s]); batch_rb_graphs[m][s] = nullptr; }
        batch_rb_graph_captured[m][s] = false;
      }
    }
    for (auto& kv : batch_ver_ragged_graphs) {
      if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
      if (kv.second.first) cudaGraphDestroy(kv.second.first);
    }
    batch_ver_ragged_graphs.clear();
    destroy_loop_graphs();
    for (int c = 0; c <= kMaxBatchVerM; ++c) {
      if (batch_mtp_kv_graph_execs[c]) { cudaGraphExecDestroy(batch_mtp_kv_graph_execs[c]); batch_mtp_kv_graph_execs[c] = nullptr; }
      if (batch_mtp_kv_graphs[c]) { cudaGraphDestroy(batch_mtp_kv_graphs[c]); batch_mtp_kv_graphs[c] = nullptr; }
      batch_mtp_kv_graph_captured[c] = false;
    }
    if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
    destroy_vmm_batch_sets();
    if (d_b_ple_conv) { cudaFree(d_b_ple_conv); d_b_ple_conv = nullptr; }
    if (d_b_gdn_conv) { cudaFree(d_b_gdn_conv); d_b_gdn_conv = nullptr; }
    if (d_b_gdn_S)    { cudaFree(d_b_gdn_S);    d_b_gdn_S = nullptr; }
    if (d_b_kv_k)     { cudaFree(d_b_kv_k);     d_b_kv_k = nullptr; }
    if (d_b_kv_v)     { cudaFree(d_b_kv_v);     d_b_kv_v = nullptr; }
    if (d_b_kv_k_h)   { cudaFree(d_b_kv_k_h);   d_b_kv_k_h = nullptr; }
    if (d_b_kv_v_h)   { cudaFree(d_b_kv_v_h);   d_b_kv_v_h = nullptr; }
    if (d_b_kv_k_f8)  { cudaFree(d_b_kv_k_f8);  d_b_kv_k_f8 = nullptr; }
    if (d_b_kv_v_f8)  { cudaFree(d_b_kv_v_f8);  d_b_kv_v_f8 = nullptr; }
    if (d_b_kv_ksc_f4) { cudaFree(d_b_kv_ksc_f4); d_b_kv_ksc_f4 = nullptr; }
    if (d_b_kv_vsc_f4) { cudaFree(d_b_kv_vsc_f4); d_b_kv_vsc_f4 = nullptr; }
    if (d_b_kv_ks_f8) { cudaFree(d_b_kv_ks_f8); d_b_kv_ks_f8 = nullptr; }
    if (d_b_kv_vs_f8) { cudaFree(d_b_kv_vs_f8); d_b_kv_vs_f8 = nullptr; }
    if (d_b_mtp_kv_k) { cudaFree(d_b_mtp_kv_k); d_b_mtp_kv_k = nullptr; }
    if (d_b_mtp_kv_v) { cudaFree(d_b_mtp_kv_v); d_b_mtp_kv_v = nullptr; }
    if (d_b_mtp_kv_k_h)  { cudaFree(d_b_mtp_kv_k_h);  d_b_mtp_kv_k_h = nullptr; }
    if (d_b_mtp_kv_v_h)  { cudaFree(d_b_mtp_kv_v_h);  d_b_mtp_kv_v_h = nullptr; }
    if (d_b_mtp_kv_k_f8) { cudaFree(d_b_mtp_kv_k_f8); d_b_mtp_kv_k_f8 = nullptr; }
    if (d_b_mtp_kv_v_f8) { cudaFree(d_b_mtp_kv_v_f8); d_b_mtp_kv_v_f8 = nullptr; }
    if (d_b_mtp_kv_ksc_f4) { cudaFree(d_b_mtp_kv_ksc_f4); d_b_mtp_kv_ksc_f4 = nullptr; }
    if (d_b_mtp_kv_vsc_f4) { cudaFree(d_b_mtp_kv_vsc_f4); d_b_mtp_kv_vsc_f4 = nullptr; }
    if (d_b_mtp_kv_ks_f8) { cudaFree(d_b_mtp_kv_ks_f8); d_b_mtp_kv_ks_f8 = nullptr; }
    if (d_b_mtp_kv_vs_f8) { cudaFree(d_b_mtp_kv_vs_f8); d_b_mtp_kv_vs_f8 = nullptr; }
    if (d_b_mtp_rin_last)  { cudaFree(d_b_mtp_rin_last);  d_b_mtp_rin_last = nullptr; }
    if (d_b_ple_conv_bak)  { cudaFree(d_b_ple_conv_bak);  d_b_ple_conv_bak = nullptr; }
    if (d_b_gdn_conv_bak)  { cudaFree(d_b_gdn_conv_bak);  d_b_gdn_conv_bak = nullptr; }
    if (d_b_gdn_S_bak)     { cudaFree(d_b_gdn_S_bak);     d_b_gdn_S_bak = nullptr; }
    if (d_b_gdn_S_buf_idx) { cudaFree(d_b_gdn_S_buf_idx); d_b_gdn_S_buf_idx = nullptr; }
    if (d_b_gdn_pend_k)    { cudaFree(d_b_gdn_pend_k);    d_b_gdn_pend_k = nullptr; }
    if (d_b_gdn_pend_v)    { cudaFree(d_b_gdn_pend_v);    d_b_gdn_pend_v = nullptr; }
    if (d_b_gdn_pend_gb)   { cudaFree(d_b_gdn_pend_gb);   d_b_gdn_pend_gb = nullptr; }
    if (d_b_gdn_pend_cnt)  { cudaFree(d_b_gdn_pend_cnt);  d_b_gdn_pend_cnt = nullptr; }
    if (d_b_gdn_pend_bank) { cudaFree(d_b_gdn_pend_bank); d_b_gdn_pend_bank = nullptr; }
    if (d_b_gdn_pend_alt)  { cudaFree(d_b_gdn_pend_alt);  d_b_gdn_pend_alt = nullptr; }
    if (d_b_ver_ple_normc) { cudaFree(d_b_ver_ple_normc); d_b_ver_ple_normc = nullptr; }
    if (d_b_ver_qkv)       { cudaFree(d_b_ver_qkv);       d_b_ver_qkv = nullptr; }
    if (d_b_ver_qkv_act)   { cudaFree(d_b_ver_qkv_act);   d_b_ver_qkv_act = nullptr; }
    if (d_b_ver_beta)      { cudaFree(d_b_ver_beta);      d_b_ver_beta = nullptr; }
    if (d_b_ver_alpha)     { cudaFree(d_b_ver_alpha);     d_b_ver_alpha = nullptr; }
    if (d_b_pos)      { cudaFree(d_b_pos);      d_b_pos = nullptr; }
    if (d_b_slot_ids) { cudaFree(d_b_slot_ids); d_b_slot_ids = nullptr; }
    if (d_b_m_acc)    { cudaFree(d_b_m_acc);    d_b_m_acc = nullptr; }
    if (d_b_src_idx)  { cudaFree(d_b_src_idx);  d_b_src_idx = nullptr; }
    if (d_b_tok_off)  { cudaFree(d_b_tok_off);  d_b_tok_off = nullptr; }
    if (d_b_tok_bi)   { cudaFree(d_b_tok_bi);   d_b_tok_bi = nullptr; }
    if (d_b_tok_s)    { cudaFree(d_b_tok_s);    d_b_tok_s = nullptr; }
    if (d_b_yarn_factor) { cudaFree(d_b_yarn_factor); d_b_yarn_factor = nullptr; }
    if (d_b_loop_cd_omega) { cudaFree(d_b_loop_cd_omega); d_b_loop_cd_omega = nullptr; }
    if (d_b_rope_delta) { cudaFree(d_b_rope_delta); d_b_rope_delta = nullptr; }
    if (h_b_rope_delta_pinned) { cudaFreeHost(h_b_rope_delta_pinned); h_b_rope_delta_pinned = nullptr; }
    if (h_b_yarn_pinned) { cudaFreeHost(h_b_yarn_pinned); h_b_yarn_pinned = nullptr; }
    if (h_b_loop_cd_omega_pinned) { cudaFreeHost(h_b_loop_cd_omega_pinned); h_b_loop_cd_omega_pinned = nullptr; }
    if (h_b_pos_pinned)      { cudaFreeHost(h_b_pos_pinned);      h_b_pos_pinned = nullptr; }
    if (h_b_slot_ids_pinned) { cudaFreeHost(h_b_slot_ids_pinned); h_b_slot_ids_pinned = nullptr; }
    if (h_b_m_acc_pinned)    { cudaFreeHost(h_b_m_acc_pinned);    h_b_m_acc_pinned = nullptr; }
    if (h_b_src_idx_pinned)  { cudaFreeHost(h_b_src_idx_pinned);  h_b_src_idx_pinned = nullptr; }
    if (h_b_drafts_pinned)      { cudaFreeHost(h_b_drafts_pinned);      h_b_drafts_pinned = nullptr; }
    if (h_b_draft_probs_pinned) { cudaFreeHost(h_b_draft_probs_pinned); h_b_draft_probs_pinned = nullptr; }
    if (h_b_tok_off_pinned)     { cudaFreeHost(h_b_tok_off_pinned);     h_b_tok_off_pinned = nullptr; }
    if (h_b_tok_bi_pinned)      { cudaFreeHost(h_b_tok_bi_pinned);      h_b_tok_bi_pinned = nullptr; }
    if (h_b_tok_s_pinned)       { cudaFreeHost(h_b_tok_s_pinned);       h_b_tok_s_pinned = nullptr; }
    if (h_b_cu_toks_pinned)     { cudaFreeHost(h_b_cu_toks_pinned);     h_b_cu_toks_pinned = nullptr; }
    if (h_b_cu_pos_pinned)      { cudaFreeHost(h_b_cu_pos_pinned);      h_b_cu_pos_pinned = nullptr; }
    if (h_b_cu_slots_pinned)    { cudaFreeHost(h_b_cu_slots_pinned);    h_b_cu_slots_pinned = nullptr; }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (d_b_mtp_cond_ctl)       { cudaFree(d_b_mtp_cond_ctl);           d_b_mtp_cond_ctl = nullptr; }
    if (h_b_mtp_cond_ctl)       { cudaFreeHost(h_b_mtp_cond_ctl);       h_b_mtp_cond_ctl = nullptr; }
#endif

    const int32_t cap = std::min<int32_t>(kMaxBatchSlots, std::max<int32_t>(B, 1));
    use_batch_nvfp4_kv = use_nvfp4_kv;
    use_batch_fp8_kv = (!use_batch_nvfp4_kv) && use_fp8_kv;
    bool want_bf16_kv = (!use_batch_nvfp4_kv) && (!use_batch_fp8_kv);
    if (!use_batch_nvfp4_kv && !use_batch_fp8_kv) {
      if (const char* ev = getenv("STRATA_BATCH_KV_FP16")) want_bf16_kv = (atoi(ev) != 0);
    }
    use_batch_fp16_kv = (!use_batch_nvfp4_kv) && (!use_batch_fp8_kv) && want_bf16_kv;

    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int Hv = cfg.gdn_value_heads;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + Hv * cfg.gdn_value_dim;
    const size_t ple_seq = std::max<size_t>(1, static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
    const size_t gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * conv_dim * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * Hv * cfg.gdn_key_dim * cfg.gdn_value_dim);
    const size_t kv_hd_data = use_batch_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_full) * kv_layer);
    const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_bsc_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_full) * kv_bsc_layer);
    const size_t kv_sc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads;
    const size_t kv_sc_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_full) * kv_sc_layer);
    CUDA_CHECK(cudaMalloc(&d_b_ple_conv, static_cast<size_t>(cap) * ple_seq * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b_gdn_conv, static_cast<size_t>(cap) * gdn_c_seq * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b_gdn_S,    static_cast<size_t>(cap) * gdn_s_seq * sizeof(__nv_bfloat16)));
    if (use_batch_nvfp4_kv || use_batch_fp8_kv) {
      if (vmm_kv_enabled && vmm_b_kv_k.init(&vmm_pool, cap, cfg.n_full, kv_layer * sizeof(uint8_t)) &&
          vmm_b_kv_v.init(&vmm_pool, cap, cfg.n_full, kv_layer * sizeof(uint8_t))) {
        d_b_kv_k_f8 = vmm_b_kv_k.ptr<uint8_t>();
        d_b_kv_v_f8 = vmm_b_kv_v.ptr<uint8_t>();
        if (use_batch_nvfp4_kv) {
          if (vmm_b_kv_ksc.init(&vmm_pool, cap, cfg.n_full, kv_bsc_layer * sizeof(uint8_t)) &&
              vmm_b_kv_vsc.init(&vmm_pool, cap, cfg.n_full, kv_bsc_layer * sizeof(uint8_t))) {
            d_b_kv_ksc_f4 = vmm_b_kv_ksc.ptr<uint8_t>();
            d_b_kv_vsc_f4 = vmm_b_kv_vsc.ptr<uint8_t>();
          } else {
            vmm_b_kv_ksc.destroy();
            vmm_b_kv_vsc.destroy();
            CUDA_CHECK(cudaMalloc(&d_b_kv_ksc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_b_kv_vsc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
          }
        }
        if (vmm_b_kv_ks.init(&vmm_pool, cap, cfg.n_full, kv_sc_layer * sizeof(float)) &&
            vmm_b_kv_vs.init(&vmm_pool, cap, cfg.n_full, kv_sc_layer * sizeof(float))) {
          d_b_kv_ks_f8 = vmm_b_kv_ks.ptr<float>();
          d_b_kv_vs_f8 = vmm_b_kv_vs.ptr<float>();
        } else {
          vmm_b_kv_ks.destroy();
          vmm_b_kv_vs.destroy();
          CUDA_CHECK(cudaMalloc(&d_b_kv_ks_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&d_b_kv_vs_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
        }
      } else {
        vmm_b_kv_k.destroy();
        vmm_b_kv_v.destroy();
        CUDA_CHECK(cudaMalloc(&d_b_kv_k_f8,  static_cast<size_t>(cap) * kv_seq * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_b_kv_v_f8,  static_cast<size_t>(cap) * kv_seq * sizeof(uint8_t)));
        if (use_batch_nvfp4_kv) {
          CUDA_CHECK(cudaMalloc(&d_b_kv_ksc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
          CUDA_CHECK(cudaMalloc(&d_b_kv_vsc_f4, static_cast<size_t>(cap) * kv_bsc_seq * sizeof(uint8_t)));
        }
        CUDA_CHECK(cudaMalloc(&d_b_kv_ks_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_kv_vs_f8, static_cast<size_t>(cap) * kv_sc_seq * sizeof(float)));
      }
    } else if (use_batch_fp16_kv) {
      CUDA_CHECK(cudaMalloc(&d_b_kv_k_h, static_cast<size_t>(cap) * kv_seq * sizeof(__half)));
      CUDA_CHECK(cudaMalloc(&d_b_kv_v_h, static_cast<size_t>(cap) * kv_seq * sizeof(__half)));
    } else {
      CUDA_CHECK(cudaMalloc(&d_b_kv_k,   static_cast<size_t>(cap) * kv_seq * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_kv_v,   static_cast<size_t>(cap) * kv_seq * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&d_b_pos,      static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_slot_ids, static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_src_idx,  static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tok_off,  static_cast<size_t>(kMaxBatchSlots + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tok_bi,   static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_b_tok_s,    static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_pos_pinned,      static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_slot_ids_pinned, static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_src_idx_pinned,  static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_tok_off_pinned,  static_cast<size_t>(kMaxBatchSlots + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_tok_bi_pinned,   static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_tok_s_pinned,    static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_cu_toks_pinned,  static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_cu_pos_pinned,   static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_b_cu_slots_pinned, static_cast<size_t>(kMaxPrefillChunk) * sizeof(int32_t)));
    const int32_t ver_cap = std::min<int32_t>(kMaxBatchVerM, std::max<int32_t>(128, cap * 4));
    if (has_mtp) {
      if (use_batch_nvfp4_kv || use_batch_fp8_kv) {
        if (vmm_kv_enabled && vmm_b_mtp_kv_k.init(&vmm_pool, cap, 1, kv_layer * sizeof(uint8_t)) &&
            vmm_b_mtp_kv_v.init(&vmm_pool, cap, 1, kv_layer * sizeof(uint8_t))) {
          d_b_mtp_kv_k_f8 = vmm_b_mtp_kv_k.ptr<uint8_t>();
          d_b_mtp_kv_v_f8 = vmm_b_mtp_kv_v.ptr<uint8_t>();
          if (use_batch_nvfp4_kv) {
            if (vmm_b_mtp_kv_ksc.init(&vmm_pool, cap, 1, kv_bsc_layer * sizeof(uint8_t)) &&
                vmm_b_mtp_kv_vsc.init(&vmm_pool, cap, 1, kv_bsc_layer * sizeof(uint8_t))) {
              d_b_mtp_kv_ksc_f4 = vmm_b_mtp_kv_ksc.ptr<uint8_t>();
              d_b_mtp_kv_vsc_f4 = vmm_b_mtp_kv_vsc.ptr<uint8_t>();
            } else {
              vmm_b_mtp_kv_ksc.destroy();
              vmm_b_mtp_kv_vsc.destroy();
              CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_ksc_f4, static_cast<size_t>(cap) * std::max<size_t>(1, kv_bsc_layer) * sizeof(uint8_t)));
              CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_vsc_f4, static_cast<size_t>(cap) * std::max<size_t>(1, kv_bsc_layer) * sizeof(uint8_t)));
            }
          }
          if (vmm_b_mtp_kv_ks.init(&vmm_pool, cap, 1, kv_sc_layer * sizeof(float)) &&
              vmm_b_mtp_kv_vs.init(&vmm_pool, cap, 1, kv_sc_layer * sizeof(float))) {
            d_b_mtp_kv_ks_f8 = vmm_b_mtp_kv_ks.ptr<float>();
            d_b_mtp_kv_vs_f8 = vmm_b_mtp_kv_vs.ptr<float>();
          } else {
            vmm_b_mtp_kv_ks.destroy();
            vmm_b_mtp_kv_vs.destroy();
            CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_ks_f8, static_cast<size_t>(cap) * std::max<size_t>(1, kv_sc_layer) * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_vs_f8, static_cast<size_t>(cap) * std::max<size_t>(1, kv_sc_layer) * sizeof(float)));
          }
        } else {
          vmm_b_mtp_kv_k.destroy();
          vmm_b_mtp_kv_v.destroy();
          CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_k_f8,  static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(uint8_t)));
          CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_v_f8,  static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(uint8_t)));
          if (use_batch_nvfp4_kv) {
            CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_ksc_f4, static_cast<size_t>(cap) * std::max<size_t>(1, kv_bsc_layer) * sizeof(uint8_t)));
            CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_vsc_f4, static_cast<size_t>(cap) * std::max<size_t>(1, kv_bsc_layer) * sizeof(uint8_t)));
          }
          CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_ks_f8, static_cast<size_t>(cap) * std::max<size_t>(1, kv_sc_layer) * sizeof(float)));
          CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_vs_f8, static_cast<size_t>(cap) * std::max<size_t>(1, kv_sc_layer) * sizeof(float)));
        }
      } else if (use_batch_fp16_kv) {
        CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_k_h, static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_v_h, static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(__half)));
      } else {
        CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_k,   static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_mtp_kv_v,   static_cast<size_t>(cap) * std::max<size_t>(1, kv_layer) * sizeof(float)));
      }
      CUDA_CHECK(cudaMalloc(&d_b_mtp_rin_last,  static_cast<size_t>(cap) * hc_dim * sizeof(float)));
      CUDA_CHECK(cudaMemset(d_b_mtp_rin_last, 0, static_cast<size_t>(cap) * hc_dim * sizeof(float)));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
      CUDA_CHECK(cudaMalloc(&d_b_mtp_cond_ctl, sizeof(BatchMtpCondCtl)));
      CUDA_CHECK(cudaMallocHost(&h_b_mtp_cond_ctl, sizeof(BatchMtpCondCtl)));
      CUDA_CHECK(cudaMemset(d_b_mtp_cond_ctl, 0, sizeof(BatchMtpCondCtl)));
#endif
    }
    if (has_mtp || df2.loaded) {
      gdn_defer_enabled = !(getenv("STRATA_NO_GDN_DEFER") && atoi(getenv("STRATA_NO_GDN_DEFER")) != 0);
      CUDA_CHECK(cudaMalloc(&d_b_ple_conv_bak,  static_cast<size_t>(cap) * ple_seq * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_gdn_conv_bak,  static_cast<size_t>(cap) * gdn_c_seq * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_gdn_S_bak,     static_cast<size_t>(cap) * gdn_s_seq * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&d_b_gdn_S_buf_idx, static_cast<size_t>(cap) * sizeof(int32_t)));
      CUDA_CHECK(cudaMemset(d_b_gdn_S_buf_idx, 0, static_cast<size_t>(cap) * sizeof(int32_t)));
      if (gdn_defer_enabled && cfg.n_linear > 0 && cfg.gdn_key_dim == 128 && cfg.gdn_value_dim == 128) {
        const size_t pk_el  = 2ULL * cap * cfg.n_linear * kGdnMaxPendS * cfg.gdn_key_heads * 128;
        const size_t pv_el  = 2ULL * cap * cfg.n_linear * kGdnMaxPendS * Hv * 128;
        const size_t pgb_el = 2ULL * cap * cfg.n_linear * kGdnMaxPendS * Hv;
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_k,    pk_el * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_v,    pv_el * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_gb,   pgb_el * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_cnt,  static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_bank, static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_b_gdn_pend_alt,  static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b_gdn_pend_cnt,  0, static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b_gdn_pend_bank, 0, static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b_gdn_pend_alt,  0, static_cast<size_t>(cap) * sizeof(int32_t)));
      }
      CUDA_CHECK(cudaMalloc(&d_b_ver_ple_normc, static_cast<size_t>(ver_cap) * hc_dim * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_ver_qkv,       std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * ver_cap * conv_dim) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_ver_qkv_act,   std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * ver_cap * conv_dim) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_ver_beta,      std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * ver_cap * Hv) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_ver_alpha,     std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * ver_cap * Hv) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_b_m_acc,         static_cast<size_t>(cap) * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&h_b_m_acc_pinned,       static_cast<size_t>(cap) * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&h_b_drafts_pinned,      static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&h_b_draft_probs_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(float)));
    }
    slot_tok_hists.resize(static_cast<size_t>(cap));
    slot_mtp_kv_len.assign(static_cast<size_t>(cap), -1);
    slot_suffix_caches.resize(static_cast<size_t>(cap));
    shadow_ensure_slots(cap);
    {
      const float def_yf = dynamic_yarn_enabled ? 1.0f : yarn_factor;
      slot_yarn_factors.assign(static_cast<size_t>(cap), def_yf);
      CUDA_CHECK(cudaMalloc(&d_b_yarn_factor, static_cast<size_t>(cap) * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&h_b_yarn_pinned, static_cast<size_t>(cap) * sizeof(float)));
      for (int32_t s = 0; s < cap; ++s) h_b_yarn_pinned[s] = def_yf;
      CUDA_CHECK(cudaMemcpy(d_b_yarn_factor, h_b_yarn_pinned, static_cast<size_t>(cap) * sizeof(float), cudaMemcpyHostToDevice));
      slot_loop_cd_omegas.assign(static_cast<size_t>(cap), default_loop_cd_omega);
      CUDA_CHECK(cudaMalloc(&d_b_loop_cd_omega, static_cast<size_t>(cap) * sizeof(float)));
      CUDA_CHECK(cudaMallocHost(&h_b_loop_cd_omega_pinned, static_cast<size_t>(cap) * sizeof(float)));
      for (int32_t s = 0; s < cap; ++s) h_b_loop_cd_omega_pinned[s] = default_loop_cd_omega;
      CUDA_CHECK(cudaMemcpy(d_b_loop_cd_omega, h_b_loop_cd_omega_pinned, static_cast<size_t>(cap) * sizeof(float), cudaMemcpyHostToDevice));
      slot_rope_deltas.assign(static_cast<size_t>(cap), 0);
      CUDA_CHECK(cudaMalloc(&d_b_rope_delta, static_cast<size_t>(cap) * sizeof(int32_t)));
      CUDA_CHECK(cudaMallocHost(&h_b_rope_delta_pinned, static_cast<size_t>(cap) * sizeof(int32_t)));
      for (int32_t s = 0; s < cap; ++s) h_b_rope_delta_pinned[s] = 0;
      CUDA_CHECK(cudaMemcpy(d_b_rope_delta, h_b_rope_delta_pinned, static_cast<size_t>(cap) * sizeof(int32_t), cudaMemcpyHostToDevice));
    }
    if (d_b_qsa_blk_k) { cudaFree(d_b_qsa_blk_k); d_b_qsa_blk_k = nullptr; }
    if (d_b_qsa_blk_k_l2) { cudaFree(d_b_qsa_blk_k_l2); d_b_qsa_blk_k_l2 = nullptr; }  // [LANE-D]
    if (d_b_qsa_blk_k_f8) { cudaFree(d_b_qsa_blk_k_f8); d_b_qsa_blk_k_f8 = nullptr; }  // [LANE-D]
    if (d_b_qsa_raw_k) { cudaFree(d_b_qsa_raw_k); d_b_qsa_raw_k = nullptr; }
    if (d_b_mtp_qsa_sel_blks) { cudaFree(d_b_mtp_qsa_sel_blks); d_b_mtp_qsa_sel_blks = nullptr; }
    if (d_b_mtp_qsa_n_sel)    { cudaFree(d_b_mtp_qsa_n_sel);    d_b_mtp_qsa_n_sel = nullptr; }
    if (d_b_mtp_qsa_tail0)    { cudaFree(d_b_mtp_qsa_tail0);    d_b_mtp_qsa_tail0 = nullptr; }
    if (qsa_loaded && qsa_n_full > 0) {
      const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      // [LANE-D] Disable opt-in FP8 blk_k automatically if PHOTON is loaded (PHOTON Skip-KV writes FP16 blk_sl directly)
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
      if (qsa_fp8_blkk && photon.loaded) {
        fprintf(stderr, "[STRATA-QSA] Disabling STRATA_QSA_FP8_BLKK=1 because PHOTON adapter is loaded\n");
        qsa_fp8_blkk = false;
      }
#endif
      if (qsa_fp8_blkk && qsa_fp8_layer_bytes > 0) {
        if (vmm_kv_enabled && vmm_b_qsa_blk_k_f8.init(&vmm_pool, cap, qsa_n_full, qsa_fp8_layer_bytes)) {
          d_b_qsa_blk_k_f8 = vmm_b_qsa_blk_k_f8.ptr<uint8_t>();
        } else {
          vmm_b_qsa_blk_k_f8.destroy();
          CUDA_CHECK(cudaMalloc(&d_b_qsa_blk_k_f8, static_cast<size_t>(cap) * qsa_n_full * qsa_fp8_layer_bytes));
        }
      } else {
        if (vmm_kv_enabled && vmm_b_qsa_blk_k.init(&vmm_pool, cap, qsa_n_full, max_blks * 128 * sizeof(__half))) {
          d_b_qsa_blk_k = vmm_b_qsa_blk_k.ptr<__half>();
        } else {
          vmm_b_qsa_blk_k.destroy();
          CUDA_CHECK(cudaMalloc(&d_b_qsa_blk_k, static_cast<size_t>(cap) * qsa_n_full * max_blks * 128 * sizeof(__half)));
        }
      }
      // [LANE-D] Allocate VMM-backed L2 superblock summary (0 B physical at idle; static fallback capped <= 128 MiB!)
      if (qsa_hier_enabled && qsa_l2_layer_bytes > 0) {
        if (vmm_kv_enabled && vmm_b_qsa_blk_k_l2.init(&vmm_pool, cap, qsa_n_full, qsa_l2_layer_bytes)) {
          d_b_qsa_blk_k_l2 = vmm_b_qsa_blk_k_l2.ptr<uint8_t>();
        } else {
          vmm_b_qsa_blk_k_l2.destroy();
          const size_t l2_tot = static_cast<size_t>(cap) * qsa_n_full * qsa_l2_layer_bytes;
          if (l2_tot <= (128ULL << 20)) {
            CUDA_CHECK(cudaMalloc(&d_b_qsa_blk_k_l2, l2_tot));
            CUDA_CHECK(cudaMemset(d_b_qsa_blk_k_l2, 0, l2_tot));
          } else {
            fprintf(stderr, "[STRATA-QSA] VMM disabled & static L2 index %.1f MiB > 128 MiB cap; falling back to exact full scan\n",
                    l2_tot / (1024.0 * 1024.0));
          }
        }
      }
      const size_t b_raw_bytes = static_cast<size_t>(cap) * qsa_n_full * kBatchQsaRawRing * 128 * sizeof(__half);
      CUDA_CHECK(cudaMalloc(&d_b_qsa_raw_k, b_raw_bytes));
      CUDA_CHECK(cudaMemset(d_b_qsa_raw_k, 0, b_raw_bytes));
      if (has_mtp) {
        CUDA_CHECK(cudaMalloc(&d_b_mtp_qsa_sel_blks, static_cast<size_t>(cap) * kQsaTopkBlks * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_b_mtp_qsa_n_sel,    static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_b_mtp_qsa_tail0,    static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b_mtp_qsa_n_sel, 0xFF, static_cast<size_t>(cap) * sizeof(int32_t)));
        CUDA_CHECK(cudaMemset(d_b_mtp_qsa_tail0, 0xFF, static_cast<size_t>(cap) * sizeof(int32_t)));
      }
    }
    batch_pool_cap = cap;
    batch_ver_cap = ver_cap;
    if (df2.loaded) {
      if (!df2.ensure_batch_pool(cap)) {
        fprintf(stderr, "[DFLASH2] WARNING: failed to allocate batched DFlash2 pool (cap=%d)\n", cap);
      }
    }
    slot_loop_passes.assign(static_cast<size_t>(cap), loop_pack.loaded ? loop_pack.default_passes : 1);
    slot_last_top1_prob.assign(static_cast<size_t>(cap), 0.5f);
    slot_last_margin.assign(static_cast<size_t>(cap), 1.0f);
    slot_attn_escalate.assign(static_cast<size_t>(cap), 0u);
    if (loop_pack.loaded) {
      init_loop_batch_state(cap);
    }
  }

  // Copy single-seq GPU state -> batch pool slot `slot_id` (copies ONLY 0..kv_len KV rows -> <0.5 ms!)
  int32_t cuda_single_to_slot(int32_t slot_id, int32_t kv_len) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return -1;
    ensure_cuda_batch_pool(slot_id + 1);
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    set_slot_loop_passes(slot_id, cur_single_loop_passes);
    update_slot_confidence(slot_id, single_last_top1_prob, single_last_margin);
    set_slot_attn_escalate(slot_id, single_attn_escalate);
    set_slot_loop_cd_omega(slot_id, cur_single_loop_cd_omega);
    set_slot_rope_delta(slot_id, single_rope_delta);
    if (!ensure_slot_kv_mapped(slot_id, klen + 64)) return -1;
    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_seq = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_c_seq = static_cast<size_t>(cfg.n_linear) * gdn_c_layer;
    const size_t gdn_s_layer = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
    const size_t gdn_s_seq = static_cast<size_t>(cfg.n_linear) * gdn_s_layer;
    const size_t kv_hd_data = use_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_seq = static_cast<size_t>(cfg.n_full) * kv_layer;
    const size_t kv_copy_elems = static_cast<size_t>(klen) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_bsc_seq = static_cast<size_t>(cfg.n_full) * kv_bsc_layer;
    const size_t kv_bsc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_sc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads;
    const size_t kv_sc_seq = static_cast<size_t>(cfg.n_full) * kv_sc_layer;
    const size_t kv_sc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads;

    // Ensure single-seq MTP KV is caught up to klen - 1 before migrating to a batch slot (only if within ring window)!
    if (has_mtp && klen > 0 && d_mtp_rin_hist) {
      const int32_t target_kv = klen - 1;
      bool did_s2s_cu = false;
      if (mtp_kv_len >= 0 && (klen - mtp_kv_len) <= kMtpRinRing) {
        while (mtp_kv_len < target_kv && mtp_kv_len + 1 < static_cast<int32_t>(mtp_tok_hist.size())) {
          if (did_s2s_cu) CUDA_CHECK(cudaStreamSynchronize(stream));
          const int32_t kv_cnt = std::min(target_kv - mtp_kv_len, std::min(scratch_max_m, kMtpRinRing));
          mtp_rin_ring_read_d2d(d_mtp_rin, mtp_kv_len, kv_cnt);
          int32_t* h_cu_toks = h_step_toks_pinned + kMaxPrefillChunk;
          for (int32_t i = 0; i < kv_cnt; ++i) {
            h_cu_toks[i] = mtp_tok_hist[static_cast<size_t>(mtp_kv_len + 1 + i)];
          }
          h_step_pos_pinned[2] = mtp_kv_len;
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_cu_toks, static_cast<size_t>(kv_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 2, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          enqueue_cuda_mtp_forward(kv_cnt, true);
          mtp_kv_len += kv_cnt;
          did_s2s_cu = true;
        }
      }
    }

    slot_tok_hists[static_cast<size_t>(slot_id)] = tok_hist;
    set_slot_yarn_factor(slot_id, cur_single_yarn_factor);
    if (static_cast<size_t>(slot_id) < slot_suffix_caches.size()) {
      auto& sc = slot_suffix_caches[static_cast<size_t>(slot_id)];
      sc.clear_all();
      sc.begin_request();
      const auto& src_h = !mtp_tok_hist.empty() ? mtp_tok_hist : tok_hist;
      const int32_t lim = std::min<int32_t>(klen, static_cast<int32_t>(src_h.size()));
      for (int32_t i = 0; i < lim; ++i) {
        if (src_h[static_cast<size_t>(i)] >= 0) sc.push_token(src_h[static_cast<size_t>(i)]);
      }
      if (cfg.suffix_lookup && shared_sam_enabled() && lim >= 4) {
        shared_suffix_cache.ingest_span(src_h.data(), lim);
      }
      shadow_seed_slot(slot_id, src_h.data(), lim);
      if (slot_id >= 0 && slot_id < kMaxBatchSlots) slot_exp_race_seed[slot_id] = 0ULL;
    }
    if (cfg.ple_layer_id >= 0 && d_ple_conv_state) {
      CUDA_CHECK(cudaMemcpyAsync(d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq, d_ple_conv_state,
                                 ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    for (int i = 0; i < cfg.n_linear; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq + static_cast<size_t>(i) * gdn_c_layer,
                                 d_gdn_conv[static_cast<size_t>(i)], gdn_c_layer * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq + static_cast<size_t>(i) * gdn_s_layer,
                                 d_gdn_S[static_cast<size_t>(i)], gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    if (d_b_gdn_S_buf_idx) {
      CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S_buf_idx + slot_id, 0, sizeof(int32_t), stream));
    }
    reset_pending_gdn_slot(slot_id);
    if (kv_copy_elems > 0) {
      const unsigned g_kv = static_cast<unsigned>((kv_copy_elems + 255) / 256);
      for (int i = 0; i < cfg.n_full; ++i) {
        const size_t dst_off = static_cast<size_t>(slot_id) * kv_seq + static_cast<size_t>(i) * kv_layer;
        const size_t dst_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + static_cast<size_t>(i) * kv_bsc_layer;
        const size_t dst_sc_off = static_cast<size_t>(slot_id) * kv_sc_seq + static_cast<size_t>(i) * kv_sc_layer;
        if (use_batch_nvfp4_kv && use_nvfp4_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_k_f8 + dst_off, d_kv_k_f8[static_cast<size_t>(i)], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_v_f8 + dst_off, d_kv_v_f8[static_cast<size_t>(i)], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_ksc_f4 + dst_bsc_off, d_kv_ksc_f4[static_cast<size_t>(i)], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_vsc_f4 + dst_bsc_off, d_kv_vsc_f4[static_cast<size_t>(i)], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_ks_f8 + dst_sc_off, d_kv_ks_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_vs_f8 + dst_sc_off, d_kv_vs_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp8_kv && use_fp8_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_k_f8 + dst_off, d_kv_k_f8[static_cast<size_t>(i)], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_v_f8 + dst_off, d_kv_v_f8[static_cast<size_t>(i)], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_ks_f8 + dst_sc_off, d_kv_ks_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_vs_f8 + dst_sc_off, d_kv_vs_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && use_fp16_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_k_h + dst_off, d_kv_k_h[static_cast<size_t>(i)], kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_v_h + dst_off, d_kv_v_h[static_cast<size_t>(i)], kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && !use_fp16_kv) {
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_kv_k[static_cast<size_t>(i)], d_b_kv_k_h + dst_off, kv_copy_elems);
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_kv_v[static_cast<size_t>(i)], d_b_kv_v_h + dst_off, kv_copy_elems);
        } else if (!use_batch_fp16_kv && use_fp16_kv) {
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_kv_k_h[static_cast<size_t>(i)], d_b_kv_k + dst_off, kv_copy_elems);
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_kv_v_h[static_cast<size_t>(i)], d_b_kv_v + dst_off, kv_copy_elems);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_k + dst_off, d_kv_k[static_cast<size_t>(i)], kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_kv_v + dst_off, d_kv_v[static_cast<size_t>(i)], kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
    if (has_mtp && (d_b_mtp_kv_k || d_b_mtp_kv_k_h || d_b_mtp_kv_k_f8) && d_b_mtp_rin_last && klen > 0) {
      if (kv_copy_elems > 0 && mtp_kv_len == klen - 1) {
        const unsigned g_kv = static_cast<unsigned>((kv_copy_elems + 255) / 256);
        const size_t dst_off = static_cast<size_t>(slot_id) * kv_layer;
        const size_t dst_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_layer;
        const size_t dst_sc_off = static_cast<size_t>(slot_id) * kv_sc_layer;
        if (use_batch_nvfp4_kv && use_nvfp4_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_k_f8 + dst_off, d_mtp_kv_k_f8, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_v_f8 + dst_off, d_mtp_kv_v_f8, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_ksc_f4 + dst_bsc_off, d_mtp_kv_ksc_f4, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_vsc_f4 + dst_bsc_off, d_mtp_kv_vsc_f4, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_ks_f8 + dst_sc_off, d_mtp_kv_ks_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_vs_f8 + dst_sc_off, d_mtp_kv_vs_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp8_kv && use_fp8_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_k_f8 + dst_off, d_mtp_kv_k_f8, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_v_f8 + dst_off, d_mtp_kv_v_f8, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_ks_f8 + dst_sc_off, d_mtp_kv_ks_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_vs_f8 + dst_sc_off, d_mtp_kv_vs_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && use_fp16_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_k_h + dst_off, d_mtp_kv_k_h, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_v_h + dst_off, d_mtp_kv_v_h, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && !use_fp16_kv) {
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_mtp_kv_k, d_b_mtp_kv_k_h + dst_off, kv_copy_elems);
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_mtp_kv_v, d_b_mtp_kv_v_h + dst_off, kv_copy_elems);
        } else if (!use_batch_fp16_kv && use_fp16_kv) {
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_mtp_kv_k_h, d_b_mtp_kv_k + dst_off, kv_copy_elems);
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_mtp_kv_v_h, d_b_mtp_kv_v + dst_off, kv_copy_elems);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_k + dst_off, d_mtp_kv_k, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_kv_v + dst_off, d_mtp_kv_v, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
      }
      if (d_mtp_rin_hist) {
        CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_rin_last + static_cast<size_t>(slot_id) * hc_dim,
                                   mtp_rin_ring_ptr(klen - 1),
                                   static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      slot_mtp_kv_len[static_cast<size_t>(slot_id)] = (mtp_kv_len == klen - 1) ? (klen - 1) : -1;
    } else if (slot_id < static_cast<int32_t>(slot_mtp_kv_len.size())) {
      slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
    }
    if (df2.loaded && slot_id < df2.batch_cap) {
      if (df2.enabled && df2.kv_len == klen && klen > 0) {
        df2.copy_single_to_slot(slot_id, stream);
      } else if (static_cast<size_t>(slot_id) < df2.slot_kv_len.size()) {
        df2.slot_kv_len[static_cast<size_t>(slot_id)] = (klen == 0) ? 0 : -1;
      }
    }
    df2_dyn_ctx_copy_slot(slot_id, kDf2SingleDynSlot);  // [W6-A]
    sdl_hist_copy_slot(slot_id, kDf2SingleDynSlot);     // [W7-A]
    const bool has_dst_b_qsa = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);  // [LANE-D]
    if (qsa_loaded && d_qsa_blk_k && d_qsa_raw_k && has_dst_b_qsa && d_b_qsa_raw_k && qsa_n_full > 0 && klen > 0) {
      const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      const size_t n_blks = static_cast<size_t>(klen >> 2);
      const size_t n_sbs = (n_blks + 7u) >> 3;  // [LANE-D]
      const size_t tail_start = n_blks << 2;
      const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
      const size_t b_ring_off = (tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128;
      for (int fi = 0; fi < qsa_n_full; ++fi) {
        const size_t dst_sl = static_cast<size_t>(slot_id) * qsa_n_full + fi;  // [LANE-D]
        if (n_blks > 0) {
          if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {  // [LANE-D]
            uint8_t* dst_f8 = d_b_qsa_blk_k_f8 + dst_sl * qsa_fp8_layer_bytes;
            k_qsa_fp16_to_fp8_blkk<<<static_cast<uint32_t>(n_blks), 128, 0, stream>>>(
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128, dst_f8, static_cast<int32_t>(n_blks));
            if (d_b_qsa_blk_k_l2 != nullptr && qsa_l2_layer_bytes > 0) {
              k_qsa_build_l2_range<true><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                  dst_f8, d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes,
                  nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
            }
          } else {
            CUDA_CHECK(cudaMemcpyAsync(
                d_b_qsa_blk_k + dst_sl * max_blks * 128,
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                n_blks * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            if (d_qsa_blk_k_l2 && d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {  // [LANE-D]
              CUDA_CHECK(cudaMemcpyAsync(
                  d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes,
                  d_qsa_blk_k_l2 + static_cast<size_t>(fi) * qsa_l2_layer_bytes,
                  n_sbs * kQsaL2SbBytes, cudaMemcpyDeviceToDevice, stream));
            } else if (d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {
              k_qsa_build_l2_range<false><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                  d_b_qsa_blk_k + dst_sl * max_blks * 128, d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes,
                  nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
            }
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            d_b_qsa_raw_k + dst_sl * kBatchQsaRawRing * 128 + b_ring_off,
            d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128 + ring_off,
            4 * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      }
      if (d_mtp_qsa_sel_blks && d_mtp_qsa_n_sel && d_mtp_qsa_tail0 &&
          d_b_mtp_qsa_sel_blks && d_b_mtp_qsa_n_sel && d_b_mtp_qsa_tail0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_b_mtp_qsa_sel_blks + static_cast<size_t>(slot_id) * kQsaTopkBlks,
            d_mtp_qsa_sel_blks, static_cast<size_t>(kQsaTopkBlks) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_b_mtp_qsa_n_sel + slot_id, d_mtp_qsa_n_sel, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_b_mtp_qsa_tail0 + slot_id, d_mtp_qsa_tail0, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
      }
    }
    if (loop_pack.loaded && cur_single_loop_passes >= 2) {
      const int32_t n_ep = single_active_loop_banks();
      const size_t lc_seq = static_cast<size_t>(loop_n_core_lin) * gdn_c_layer;
      const size_t ls_seq = static_cast<size_t>(loop_n_core_lin) * gdn_s_layer;
      const size_t lkv_seq = static_cast<size_t>(loop_n_core_full) * kv_layer;
      const size_t lbsc_seq = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer;
      const size_t lsc_seq = static_cast<size_t>(loop_n_core_full) * kv_sc_layer;
      const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      const size_t n_blks = static_cast<size_t>(klen >> 2);
      const size_t tail_start = n_blks << 2;
      const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
      const size_t b_ring_off = (tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128;
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        const auto& ls = loop_single_state[ep];
        auto& lb = loop_batch_state[ep];
        if (!ls.ready || !lb.ready) continue;
        if (loop_n_core_lin > 0) {
          CUDA_CHECK(cudaMemcpyAsync(lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq,
                                     ls.d_gdn_conv_raw, lc_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq,
                                     ls.d_gdn_S_raw, ls_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        if (kv_copy_elems > 0 && loop_n_core_full > 0) {
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t fi = static_cast<size_t>(loop_core_full_first + j);
            const size_t dst_off = static_cast<size_t>(slot_id) * lkv_seq + static_cast<size_t>(j) * kv_layer;
            const size_t dst_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + static_cast<size_t>(j) * kv_bsc_layer;
            const size_t dst_sc_off = static_cast<size_t>(slot_id) * lsc_seq + static_cast<size_t>(j) * kv_sc_layer;
            if (use_batch_nvfp4_kv && use_nvfp4_kv) {
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_f8 + dst_off, ls.d_kv_k_f8[fi], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_f8 + dst_off, ls.d_kv_v_f8[fi], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ksc_f4 + dst_bsc_off, ls.d_kv_ksc_f4[fi], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vsc_f4 + dst_bsc_off, ls.d_kv_vsc_f4[fi], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ks_f8 + dst_sc_off, ls.d_kv_ks_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vs_f8 + dst_sc_off, ls.d_kv_vs_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp8_kv && use_fp8_kv) {
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_f8 + dst_off, ls.d_kv_k_f8[fi], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_f8 + dst_off, ls.d_kv_v_f8[fi], kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_ks_f8 + dst_sc_off, ls.d_kv_ks_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_vs_f8 + dst_sc_off, ls.d_kv_vs_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp16_kv && use_fp16_kv) {
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k_h + dst_off, ls.d_kv_k_h[fi], kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v_h + dst_off, ls.d_kv_v_h[fi], kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            } else {
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_k + dst_off, ls.d_kv_k[fi], kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_kv_v + dst_off, ls.d_kv_v[fi], kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
          }
        }
        const bool lb_has_dst = qsa_fp8_blkk ? (lb.d_b_qsa_blk_k_f8 != nullptr) : (lb.d_b_qsa_blk_k != nullptr);  // [LANE-D]
        if (qsa_loaded && ls.d_qsa_blk_k && ls.d_qsa_raw_k && lb_has_dst && lb.d_b_qsa_raw_k && loop_n_core_full > 0 && klen > 0) {
          const size_t n_sbs = (n_blks + 7u) >> 3;  // [LANE-D]
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t dst_sl = static_cast<size_t>(slot_id) * loop_n_core_full + j;  // [LANE-D]
            if (n_blks > 0) {
              if (qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 != nullptr) {  // [LANE-D]
                uint8_t* dst_f8 = lb.d_b_qsa_blk_k_f8 + dst_sl * qsa_fp8_layer_bytes;
                k_qsa_fp16_to_fp8_blkk<<<static_cast<uint32_t>(n_blks), 128, 0, stream>>>(
                    ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128, dst_f8, static_cast<int32_t>(n_blks));
                if (lb.d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0) {
                  k_qsa_build_l2_range<true><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                      dst_f8, lb.d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes,
                      nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
                }
              } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    lb.d_b_qsa_blk_k + dst_sl * max_blks * 128,
                    ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                    n_blks * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
                if (ls.d_qsa_blk_k_l2 && lb.d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {  // [LANE-D]
                  CUDA_CHECK(cudaMemcpyAsync(
                      lb.d_b_qsa_blk_k_l2 + dst_sl * qsa_l2_layer_bytes,
                      ls.d_qsa_blk_k_l2 + static_cast<size_t>(j) * qsa_l2_layer_bytes,
                      n_sbs * kQsaL2SbBytes, cudaMemcpyDeviceToDevice, stream));
                }
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(
                lb.d_b_qsa_raw_k + dst_sl * kBatchQsaRawRing * 128 + b_ring_off,
                ls.d_qsa_raw_k + static_cast<size_t>(j) * kQsaRawRing * 128 + ring_off,
                4 * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          }
        }
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    // Reclaim single-seq VMM KV pages immediately now that state lives in `slot_id`!
    release_single_kv();
    return 0;
  }

  // Copy batch pool slot `slot_id` -> single-seq GPU state (copies ONLY 0..kv_len KV rows!)
  int32_t cuda_slot_to_single(int32_t slot_id, int32_t kv_len) {
    if (slot_id < 0 || slot_id >= batch_pool_cap) return -1;
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    set_single_loop_passes(get_slot_loop_passes(slot_id));
    if (static_cast<size_t>(slot_id) < slot_last_top1_prob.size()) {
      single_last_top1_prob = slot_last_top1_prob[static_cast<size_t>(slot_id)];
    }
    if (static_cast<size_t>(slot_id) < slot_last_margin.size()) {
      single_last_margin = slot_last_margin[static_cast<size_t>(slot_id)];
    }
    single_attn_escalate = slot_needs_attn_escalation(slot_id);
    set_single_loop_cd_omega(get_slot_loop_cd_omega(slot_id));
    set_single_rope_delta((static_cast<size_t>(slot_id) < slot_rope_deltas.size()) ? slot_rope_deltas[static_cast<size_t>(slot_id)] : 0);
    if (!ensure_single_kv_mapped(klen + 64)) return -1;
    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_seq = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_c_seq = static_cast<size_t>(cfg.n_linear) * gdn_c_layer;
    const size_t gdn_s_layer = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
    const size_t gdn_s_seq = static_cast<size_t>(cfg.n_linear) * gdn_s_layer;
    const size_t kv_hd_data = use_nvfp4_kv ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_seq = static_cast<size_t>(cfg.n_full) * kv_layer;
    const size_t kv_copy_elems = static_cast<size_t>(klen) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_bsc_seq = static_cast<size_t>(cfg.n_full) * kv_bsc_layer;
    const size_t kv_bsc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_sc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads;
    const size_t kv_sc_seq = static_cast<size_t>(cfg.n_full) * kv_sc_layer;
    const size_t kv_sc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads;

    tok_hist = slot_tok_hists[static_cast<size_t>(slot_id)];
    if (static_cast<size_t>(slot_id) < slot_suffix_caches.size()) {
      const auto& sc_src = slot_suffix_caches[static_cast<size_t>(slot_id)];
      mtp_tok_hist = sc_src.cur_toks;
      suffix_cache.begin_request();
      for (int32_t tk : mtp_tok_hist) suffix_cache.push_token(tk);
    }
    {
      const float sl_yf = (static_cast<size_t>(slot_id) < slot_yarn_factors.size())
          ? slot_yarn_factors[static_cast<size_t>(slot_id)]
          : (dynamic_yarn_enabled ? 1.0f : yarn_factor);
      set_single_yarn_factor(sl_yf);
    }
    mtp_kv_len = 0;
    cur_pos = std::max<int32_t>(0, klen - 1);
    if (cfg.ple_layer_id >= 0 && d_ple_conv_state) {
      CUDA_CHECK(cudaMemcpyAsync(d_ple_conv_state, d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq,
                                 ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    flush_pending_gdn_slot(slot_id);
    int32_t cur_gdn_buf = 0;
    if (d_b_gdn_S_buf_idx && d_b_gdn_S_bak) {
      CUDA_CHECK(cudaMemcpyAsync(&cur_gdn_buf, d_b_gdn_S_buf_idx + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    const __nv_bfloat16* src_gdn_S_pool = ((cur_gdn_buf & 1) && d_b_gdn_S_bak) ? d_b_gdn_S_bak : d_b_gdn_S;
    for (int i = 0; i < cfg.n_linear; ++i) {
      CUDA_CHECK(cudaMemcpyAsync(d_gdn_conv[static_cast<size_t>(i)],
                                 d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq + static_cast<size_t>(i) * gdn_c_layer,
                                 gdn_c_layer * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_gdn_S[static_cast<size_t>(i)],
                                 src_gdn_S_pool + static_cast<size_t>(slot_id) * gdn_s_seq + static_cast<size_t>(i) * gdn_s_layer,
                                 gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
    if (kv_copy_elems > 0) {
      const unsigned g_kv = static_cast<unsigned>((kv_copy_elems + 255) / 256);
      for (int i = 0; i < cfg.n_full; ++i) {
        const size_t src_off = static_cast<size_t>(slot_id) * kv_seq + static_cast<size_t>(i) * kv_layer;
        const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + static_cast<size_t>(i) * kv_bsc_layer;
        const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_seq + static_cast<size_t>(i) * kv_sc_layer;
        if (use_batch_nvfp4_kv && use_nvfp4_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_kv_k_f8[static_cast<size_t>(i)], d_b_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_v_f8[static_cast<size_t>(i)], d_b_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_ksc_f4[static_cast<size_t>(i)], d_b_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_vsc_f4[static_cast<size_t>(i)], d_b_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_ks_f8[static_cast<size_t>(i)], d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_vs_f8[static_cast<size_t>(i)], d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp8_kv && use_fp8_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_kv_k_f8[static_cast<size_t>(i)], d_b_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_v_f8[static_cast<size_t>(i)], d_b_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_ks_f8[static_cast<size_t>(i)], d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_vs_f8[static_cast<size_t>(i)], d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && use_fp16_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_kv_k_h[static_cast<size_t>(i)], d_b_kv_k_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_v_h[static_cast<size_t>(i)], d_b_kv_v_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && !use_fp16_kv) {
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_b_kv_k_h + src_off, d_kv_k[static_cast<size_t>(i)], kv_copy_elems);
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_b_kv_v_h + src_off, d_kv_v[static_cast<size_t>(i)], kv_copy_elems);
        } else if (!use_batch_fp16_kv && use_fp16_kv) {
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_b_kv_k + src_off, d_kv_k_h[static_cast<size_t>(i)], kv_copy_elems);
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_b_kv_v + src_off, d_kv_v_h[static_cast<size_t>(i)], kv_copy_elems);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(d_kv_k[static_cast<size_t>(i)], d_b_kv_k + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_kv_v[static_cast<size_t>(i)], d_b_kv_v + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
      }
    }
    if (has_mtp && (d_b_mtp_kv_k || d_b_mtp_kv_k_h || d_b_mtp_kv_k_f8) && d_b_mtp_rin_last && klen > 0 && slot_mtp_kv_len[static_cast<size_t>(slot_id)] == klen - 1) {
      if (kv_copy_elems > 0) {
        const unsigned g_kv = static_cast<unsigned>((kv_copy_elems + 255) / 256);
        const size_t src_off = static_cast<size_t>(slot_id) * kv_layer;
        const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_layer;
        const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_layer;
        if (use_batch_nvfp4_kv && use_nvfp4_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_k_f8, d_b_mtp_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_v_f8, d_b_mtp_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_ksc_f4, d_b_mtp_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_vsc_f4, d_b_mtp_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_ks_f8, d_b_mtp_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_vs_f8, d_b_mtp_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp8_kv && use_fp8_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_k_f8, d_b_mtp_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_v_f8, d_b_mtp_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_ks_f8, d_b_mtp_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_vs_f8, d_b_mtp_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && use_fp16_kv) {
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_k_h, d_b_mtp_kv_k_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_v_h, d_b_mtp_kv_v_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
        } else if (use_batch_fp16_kv && !use_fp16_kv) {
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_b_mtp_kv_k_h + src_off, d_mtp_kv_k, kv_copy_elems);
          k_f16_to_f32_vec<<<g_kv, 256, 0, stream>>>(d_b_mtp_kv_v_h + src_off, d_mtp_kv_v, kv_copy_elems);
        } else if (!use_batch_fp16_kv && use_fp16_kv) {
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_b_mtp_kv_k + src_off, d_mtp_kv_k_h, kv_copy_elems);
          k_f32_to_f16_vec<<<g_kv, 256, 0, stream>>>(d_b_mtp_kv_v + src_off, d_mtp_kv_v_h, kv_copy_elems);
        } else {
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_k, d_b_mtp_kv_k + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_mtp_kv_v, d_b_mtp_kv_v + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
      }
      if (d_mtp_rin_hist) {
        CUDA_CHECK(cudaMemcpyAsync(mtp_rin_ring_ptr(klen - 1),
                                   d_b_mtp_rin_last + static_cast<size_t>(slot_id) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      mtp_kv_len = klen - 1;
    }
    if (df2.loaded && slot_id < df2.batch_cap) {
      if (df2.enabled && static_cast<size_t>(slot_id) < df2.slot_kv_len.size() &&
          df2.slot_kv_len[static_cast<size_t>(slot_id)] == klen && klen > 0) {
        df2.copy_slot_to_single(slot_id, stream);
      } else {
        df2.kv_len = 0;
      }
    }
    df2_dyn_ctx_copy_slot(kDf2SingleDynSlot, slot_id);  // [W6-A]
    sdl_hist_copy_slot(kDf2SingleDynSlot, slot_id);     // [W7-A]
    const bool has_src_b_qsa = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);  // [LANE-D]
    if (qsa_loaded && d_qsa_blk_k && d_qsa_raw_k && has_src_b_qsa && d_b_qsa_raw_k && qsa_n_full > 0 && klen > 0) {
      const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      const size_t n_blks = static_cast<size_t>(klen >> 2);
      const size_t n_sbs = (n_blks + 7u) >> 3;  // [LANE-D]
      const size_t tail_start = n_blks << 2;
      const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
      const size_t b_ring_off = (tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128;
      for (int fi = 0; fi < qsa_n_full; ++fi) {
        const size_t src_sl = static_cast<size_t>(slot_id) * qsa_n_full + fi;  // [LANE-D]
        if (n_blks > 0) {
          if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 != nullptr) {  // [LANE-D]
            k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(n_blks), 128, 0, stream>>>(
                d_b_qsa_blk_k_f8 + src_sl * qsa_fp8_layer_bytes,
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128, static_cast<int32_t>(n_blks), 0);
            if (d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0) {
              k_qsa_build_l2_range<false><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                  d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                  d_qsa_blk_k_l2 + static_cast<size_t>(fi) * qsa_l2_layer_bytes,
                  nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
            }
          } else {
            CUDA_CHECK(cudaMemcpyAsync(
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                d_b_qsa_blk_k + src_sl * max_blks * 128,
                n_blks * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            if (d_qsa_blk_k_l2 && d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {  // [LANE-D]
              CUDA_CHECK(cudaMemcpyAsync(
                  d_qsa_blk_k_l2 + static_cast<size_t>(fi) * qsa_l2_layer_bytes,
                  d_b_qsa_blk_k_l2 + src_sl * qsa_l2_layer_bytes,
                  n_sbs * kQsaL2SbBytes, cudaMemcpyDeviceToDevice, stream));
            } else if (d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {
              k_qsa_build_l2_range<false><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                  d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                  d_qsa_blk_k_l2 + static_cast<size_t>(fi) * qsa_l2_layer_bytes,
                  nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
            }
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128 + ring_off,
            d_b_qsa_raw_k + src_sl * kBatchQsaRawRing * 128 + b_ring_off,
            4 * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      }
      if (d_mtp_qsa_sel_blks && d_mtp_qsa_n_sel && d_mtp_qsa_tail0 &&
          d_b_mtp_qsa_sel_blks && d_b_mtp_qsa_n_sel && d_b_mtp_qsa_tail0) {
        CUDA_CHECK(cudaMemcpyAsync(
            d_mtp_qsa_sel_blks,
            d_b_mtp_qsa_sel_blks + static_cast<size_t>(slot_id) * kQsaTopkBlks,
            static_cast<size_t>(kQsaTopkBlks) * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_mtp_qsa_n_sel, d_b_mtp_qsa_n_sel + slot_id, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            d_mtp_qsa_tail0, d_b_mtp_qsa_tail0 + slot_id, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
      }
    }
    if (loop_pack.loaded && cur_single_loop_passes >= 2) {
      const int32_t n_ep = single_active_loop_banks();
      const size_t lc_seq = static_cast<size_t>(loop_n_core_lin) * gdn_c_layer;
      const size_t ls_seq = static_cast<size_t>(loop_n_core_lin) * gdn_s_layer;
      const size_t lkv_seq = static_cast<size_t>(loop_n_core_full) * kv_layer;
      const size_t lbsc_seq = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer;
      const size_t lsc_seq = static_cast<size_t>(loop_n_core_full) * kv_sc_layer;
      const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      const size_t n_blks = static_cast<size_t>(klen >> 2);
      const size_t tail_start = n_blks << 2;
      const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
      const size_t b_ring_off = (tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128;
      for (int32_t ep = 0; ep < n_ep; ++ep) {
        auto& ls = loop_single_state[ep];
        const auto& lb = loop_batch_state[ep];
        if (!ls.ready || !lb.ready) continue;
        if (loop_n_core_lin > 0) {
          CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_conv_raw, lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq,
                                     lc_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_S_raw, lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq,
                                     ls_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        if (kv_copy_elems > 0 && loop_n_core_full > 0) {
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t fi = static_cast<size_t>(loop_core_full_first + j);
            const size_t src_off = static_cast<size_t>(slot_id) * lkv_seq + static_cast<size_t>(j) * kv_layer;
            const size_t src_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + static_cast<size_t>(j) * kv_bsc_layer;
            const size_t src_sc_off = static_cast<size_t>(slot_id) * lsc_seq + static_cast<size_t>(j) * kv_sc_layer;
            if (use_batch_nvfp4_kv && use_nvfp4_kv) {
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi], lb.d_b_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi], lb.d_b_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ksc_f4[fi], lb.d_b_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vsc_f4[fi], lb.d_b_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi], lb.d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi], lb.d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp8_kv && use_fp8_kv) {
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi], lb.d_b_kv_k_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi], lb.d_b_kv_v_f8 + src_off, kv_copy_elems * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi], lb.d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi], lb.d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            } else if (use_batch_fp16_kv && use_fp16_kv) {
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_h[fi], lb.d_b_kv_k_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_h[fi], lb.d_b_kv_v_h + src_off, kv_copy_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
            } else {
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k[fi], lb.d_b_kv_k + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
              CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v[fi], lb.d_b_kv_v + src_off, kv_copy_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
          }
        }
        const bool lb_has_src = qsa_fp8_blkk ? (lb.d_b_qsa_blk_k_f8 != nullptr) : (lb.d_b_qsa_blk_k != nullptr);  // [LANE-D]
        if (qsa_loaded && ls.d_qsa_blk_k && ls.d_qsa_raw_k && lb_has_src && lb.d_b_qsa_raw_k && loop_n_core_full > 0 && klen > 0) {
          const size_t n_sbs = (n_blks + 7u) >> 3;  // [LANE-D]
          for (int32_t j = 0; j < loop_n_core_full; ++j) {
            const size_t src_sl = static_cast<size_t>(slot_id) * loop_n_core_full + j;  // [LANE-D]
            if (n_blks > 0) {
              if (qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 != nullptr) {  // [LANE-D]
                k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(n_blks), 128, 0, stream>>>(
                    lb.d_b_qsa_blk_k_f8 + src_sl * qsa_fp8_layer_bytes,
                    ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128, static_cast<int32_t>(n_blks), 0);
                if (ls.d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0) {
                  k_qsa_build_l2_range<false><<<static_cast<uint32_t>(n_sbs), 128, 0, stream>>>(
                      ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                      ls.d_qsa_blk_k_l2 + static_cast<size_t>(j) * qsa_l2_layer_bytes,
                      nullptr, static_cast<int32_t>(n_blks), static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
                }
              } else {
                CUDA_CHECK(cudaMemcpyAsync(
                    ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                    lb.d_b_qsa_blk_k + src_sl * max_blks * 128,
                    n_blks * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
                if (ls.d_qsa_blk_k_l2 && lb.d_b_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0 && n_sbs > 0) {  // [LANE-D]
                  CUDA_CHECK(cudaMemcpyAsync(
                      ls.d_qsa_blk_k_l2 + static_cast<size_t>(j) * qsa_l2_layer_bytes,
                      lb.d_b_qsa_blk_k_l2 + src_sl * qsa_l2_layer_bytes,
                      n_sbs * kQsaL2SbBytes, cudaMemcpyDeviceToDevice, stream));
                }
              }
            }
            CUDA_CHECK(cudaMemcpyAsync(
                ls.d_qsa_raw_k + static_cast<size_t>(j) * kQsaRawRing * 128 + ring_off,
                lb.d_b_qsa_raw_k + src_sl * kBatchQsaRawRing * 128 + b_ring_off,
                4 * 128 * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
          }
        }
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return 0;
  }

  // Execute ONE CUDA-Graphed continuous-batching step across arbitrary active slots `slot_ids[0..B-1]`!
  // When `need_d_logits` is true, skip fused greedy `lm_mode == 6` (which writes only `d_next_toks`)
  // so callers reading `d_logits` (e.g. `k_spec_verify_logits_batch`) never see stale prefill logits.
  int32_t cuda_slot_step_batch(int32_t B, const int32_t* slot_ids, const int32_t* toks, const int32_t* positions,
                               int32_t* out_next_toks, float* out_logits, bool need_d_logits = false) {
    if (B <= 0 || B > kMaxBatchSlots || !slot_ids || !toks || !positions || !out_next_toks) return 0;
    int32_t max_sid = 0;
    for (int32_t b = 0; b < B; ++b) {
      if (slot_ids[b] < 0 || slot_ids[b] >= kMaxBatchSlots) return 0;
      if (slot_ids[b] > max_sid) max_sid = slot_ids[b];
    }
    if (max_sid >= batch_pool_cap) return 0;
    const int32_t orig_base_T = get_slot_loop_passes(slot_ids[0]);
    int32_t batch_T = orig_base_T;
    bool same_loop_T = true;
    for (int32_t b = 1; b < B; ++b) {
      if (get_slot_loop_passes(slot_ids[b]) != orig_base_T) { same_loop_T = false; break; }
    }
    if (same_loop_T && hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2) {
      // [P1-1 + P0-B3] Live lockstep Hyper-Loop in-horizon Bellman batch depth selection over {1, orig_base_T}.
      float b_p1[kMaxBatchSlots]{};
      float b_mrg[kMaxBatchSlots]{};
      for (int32_t b = 0; b < B; ++b) {
        const size_t si = static_cast<size_t>(slot_ids[b]);
        b_p1[b]  = (si < slot_last_top1_prob.size()) ? slot_last_top1_prob[si] : 0.5f;
        b_mrg[b] = (si < slot_last_margin.size())    ? slot_last_margin[si]    : 1.0f;
      }
      batch_T = select_hyperloop_batch_passes(slot_ids[0], b_p1, b_mrg, B, slot_ids);
    }
    if (!same_loop_T) {
      int32_t done_b = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t rc = cuda_slot_step_batch(
            1, &slot_ids[b], &toks[b], &positions[b], &out_next_toks[b],
            out_logits ? (out_logits + static_cast<size_t>(b) * cfg.vocab) : nullptr,
            need_d_logits);
        if (rc <= 0) return done_b;
        done_b += rc;
      }
      return done_b;
    }
    for (int32_t b = 0; b < B; ++b) {
      if (!ensure_slot_kv_mapped(slot_ids[b], positions[b] + 64)) return 0;
    }
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }

    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < static_cast<int32_t>(slot_mtp_kv_len.size())) slot_mtp_kv_len[static_cast<size_t>(sid)] = -1;
      if (sid < static_cast<int32_t>(slot_suffix_caches.size()) &&
          toks[b] >= 0 &&
          static_cast<int32_t>(slot_suffix_caches[static_cast<size_t>(sid)].cur_toks.size()) == positions[b]) {
        slot_suffix_caches[static_cast<size_t>(sid)].push_token(toks[b]);
      }
      if (toks[b] >= 0) shadow_observe_slot(sid, positions[b], &toks[b], 1);
      h_step_toks_pinned[b] = toks[b];
      h_b_pos_pinned[b] = positions[b];
      h_b_slot_ids_pinned[b] = sid;
    }
    if (cfg.ple_layer_id >= 0) {
      lookup_ple_batch_slots(B, 1, slot_ids, h_step_toks_pinned, h_ple_emb_pinned);
    }
    if (cfg.ple_layer_id >= 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(B) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (loop_pack.loaded && batch_T >= 2 && B > loop_pack.scratch_cap_m) {
      bool realloced = false;
      if (loop_pack.ensure_scratch_cap(B, stream, &realloced) && realloced) {
        destroy_loop_graphs();
      }
    }
    const bool do_batch_prof = (decode_profile_mode > 0 && decode_prof_batch_cnt[B] == 3);
    if (decode_profile_mode > 0) ++decode_prof_batch_cnt[B];
    // [M9-1A] Pin B=1 slot GDN recurrent state S in 18 MiB persisting L2; restore default for multi-slot B>=2!
    if (B == 1 && d_b_gdn_S != nullptr && slot_ids && slot_ids[0] >= 0 && slot_ids[0] < batch_pool_cap) {
      const size_t gdn_s_seq = static_cast<size_t>(cfg.n_linear) * cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim;
      l2_pin.pin_gdn_state(stream, d_b_gdn_S + static_cast<size_t>(slot_ids[0]) * gdn_s_seq, gdn_s_seq * sizeof(__nv_bfloat16));
    } else {
      l2_pin.pin_default(stream);
    }
    const bool use_batch_lm6 = (!need_d_logits && out_logits == nullptr && batch_T == 1 && can_use_fused_lm_plain(B));
    const int32_t batch_lm_mode = use_batch_lm6 ? 6 : 0;
    if (do_batch_prof) {
      b8_prof_force_step = true;
      enqueue_cuda_forward_batch(B, batch_lm_mode, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T);
      b8_prof_force_step = false;
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               (!hyperloop_cfg.enabled || batch_T == 1) &&
               !loop_pack.adaptive_halt_active(batch_T)) {
      if (batch_T == 1) {
        if (use_batch_lm6) {
          if (!batch_graph_lm6_captured[B]) {
            batch_graph_lm6_captured[B] = true;
            (void)try_capture_and_instantiate_graph(stream, &batch_graph_lm6[B], &batch_graph_lm6_execs[B], "batch_decode_lm6", [&]() {
              enqueue_cuda_forward_batch(B, 6, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
            });
          }
          if (batch_graph_lm6_execs[B] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(batch_graph_lm6_execs[B], stream));
          } else {
            enqueue_cuda_forward_batch(B, 6, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
          }
        } else {
          if (!batch_graph_captured[B]) {
            batch_graph_captured[B] = true;
            (void)try_capture_and_instantiate_graph(stream, &batch_graphs[B], &batch_graph_execs[B], "batch_decode", [&]() {
              enqueue_cuda_forward_batch(B, 0, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
            });
          }
          if (batch_graph_execs[B] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(batch_graph_execs[B], stream));
          } else {
            enqueue_cuda_forward_batch(B, 0, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1);
          }
        }
      } else {
        const int32_t ep = batch_T - 2;
        if (!loop_batch_graph_captured[ep][B]) {
          loop_batch_graph_captured[ep][B] = true;
          (void)try_capture_and_instantiate_graph(stream, &loop_batch_graphs[ep][B], &loop_batch_graph_execs[ep][B], "batch_loop_decode", [&]() {
            enqueue_cuda_forward_batch(B, 0, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T);
          });
        }
        if (loop_batch_graph_execs[ep][B] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(loop_batch_graph_execs[ep][B], stream));
        } else {
          enqueue_cuda_forward_batch(B, 0, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T);
        }
      }
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               !hyperloop_cfg.enabled &&
               try_launch_loop_cond_halt_graph(
                   strata::LOOP_COND_KIND_BATCH_DECODE, batch_T, B,
                   0u,
                   0, false, false, true, 1, 0, 0, batch_T, []() {})) {
      // [GCPU Upgrade #1] Zero-CPU-sync conditional-IF adaptive halt batch decode graph launched!
    } else {
      enqueue_cuda_forward_batch(B, batch_lm_mode, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T);
    }

    if (df2.loaded && df2.enabled && df2.batch_cap > 0 && df2.d_b_kc != nullptr) {
      int32_t df2_src[kMaxBatchSlots]{}, df2_sids[kMaxBatchSlots]{}, df2_pos[kMaxBatchSlots]{};
      int32_t df2_cnt = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        if (sid >= 0 && sid < df2.batch_cap && static_cast<size_t>(sid) < df2.slot_kv_len.size() &&
            (df2.slot_kv_len[static_cast<size_t>(sid)] == positions[b] || positions[b] == 0)) {
          df2_src[df2_cnt]  = b;
          df2_sids[df2_cnt] = sid;
          df2_pos[df2_cnt]  = positions[b];
          df2.slot_kv_len[static_cast<size_t>(sid)] = positions[b] + 1;
          ++df2_cnt;
        } else if (sid >= 0 && static_cast<size_t>(sid) < df2.slot_kv_len.size()) {
          df2.slot_kv_len[static_cast<size_t>(sid)] = -1;
        }
      }
      if (df2_cnt > 0) {
        df2.run_inject_accepted_batch_ragged(
            cublas, df2_cnt, df2_src, df2_sids, df2_pos,
            cfg.use_cuda_graph, cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
      }
    }
    if (has_mtp && batch_qsa_enabled && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_b_mtp_qsa_sel_blks) {
      const int32_t* src_blks = d_qsa_guide_sel_blks ? d_qsa_guide_sel_blks : d_qsa_sel_blks;
      const int32_t* src_nsel = d_qsa_guide_n_sel ? d_qsa_guide_n_sel : d_qsa_n_sel;
      k_scatter_slot_qsa_last_batch<<<dim3(1, B), 256, 0, stream>>>(
          src_blks, src_nsel, d_b_slot_ids, d_b_pos, nullptr, 1, B, nullptr,
          d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, d_b_mtp_qsa_tail0,
          1, mtp_qsa_min_ctx, mtp_qsa_local_win);
    }
    if (hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2 && batch_T == 1) {
      int32_t ones[kMaxBatchSlots];
      for (int32_t b = 0; b < B; ++b) ones[b] = 1;
      propagate_hyperloop_banks_batch(B, slot_ids, positions, ones, orig_base_T, 1);
    }
    CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    float h_batch_margins[kMaxBatchSlots]{};
    const bool read_hl_batch_margins =
        (hyperloop_cfg.enabled && batch_lm_mode == 6 && !hyperlmhead_cfg.enabled &&
         lm_head.qtype == GGML_NVFP4 && d_flm_margin != nullptr && B <= kMaxBatchSlots);
    if (read_hl_batch_margins) {
      CUDA_CHECK(cudaMemcpyAsync(h_batch_margins, d_flm_margin,
                                 static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    // [Track D Item #4 + NEW-P1-2] Zero-extra-sync QSA attention Lock/Mirror score slice gated on exact want_batch_qsa_layer preconditions!
    int32_t mon_n_blks[kMaxBatchSlots]{};
    const bool has_b_qsa_blk_step = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);
    const bool sample_qsa_mon_step =
        (hyperloop_attn_mon_cfg.enabled && hyperloop_cfg.enabled && h_qsa_mon_u16 != nullptr &&
         qsa_enabled && qsa_loaded && batch_qsa_enabled && qsa_n_full > 0 &&
         d_b_qsa_raw_k != nullptr && has_b_qsa_blk_step &&
         (use_batch_nvfp4_kv || use_batch_fp8_kv || use_batch_fp16_kv) &&
         d_qsa_scores_u != nullptr && B <= kMaxBatchSlots && B <= qsa_score_tile_m);
    if (sample_qsa_mon_step) {
      const int32_t max_blks = std::max<int32_t>(1, cfg.max_context >> 2);
      for (int32_t b = 0; b < B; ++b) {
        const int32_t nb = std::min<int32_t>(max_blks, (positions[b] + 1) >> 2);
        if (nb > kQsaTopkBlks) {
          const int32_t n_mon = std::min<int32_t>(nb, strata::coherence::kMaxMonitorBlocks);
          const int32_t b_start = nb - n_mon;
          mon_n_blks[b] = n_mon;
          CUDA_CHECK(cudaMemcpyAsync(
              h_qsa_mon_u16 + static_cast<size_t>(b) * static_cast<size_t>(strata::coherence::kMaxMonitorBlocks),
              d_qsa_scores_u + static_cast<size_t>(b) * static_cast<size_t>(max_blks) + static_cast<size_t>(b_start),
              static_cast<size_t>(n_mon) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
      }
    }
    if (out_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_logits, d_logits, static_cast<size_t>(B) * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (B >= 4 && ple_io_nvme) ple_nvme.keepalive_arm();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (B >= 4 && ple_io_nvme) ple_nvme.keepalive_disarm();
    for (int32_t b = 0; b < B; ++b) {
      out_next_toks[b] = h_next_toks_pinned[b];
      if (read_hl_batch_margins && std::isfinite(h_batch_margins[b]) && h_batch_margins[b] >= 0.0f) {
        const float m_clamped = std::min<float>(20.0f, h_batch_margins[b]);
        const float p_est = 1.0f / (1.0f + std::exp(-m_clamped));
        update_slot_confidence(slot_ids[b], p_est, h_batch_margins[b]);
      }
      if (hyperloop_attn_mon_cfg.enabled) {
        const int32_t n_mon = sample_qsa_mon_step ? mon_n_blks[b] : 0;
        if (n_mon >= 2) {
          float mon_f32[strata::coherence::kMaxMonitorBlocks]{};
          const uint16_t* src_u16 =
              h_qsa_mon_u16 + static_cast<size_t>(b) * static_cast<size_t>(strata::coherence::kMaxMonitorBlocks);
          for (int32_t k = 0; k < n_mon; ++k) mon_f32[k] = qsa_u16_to_f32_host(src_u16[k]);
          (void)update_slot_attn_monitor(slot_ids[b], mon_f32, n_mon);
        } else {
          set_slot_attn_escalate(slot_ids[b], false);
        }
      }
    }
    return B;
  }

  // Wave-12/V10+Scale True Batched MTP Speculative Step across B = 1..32 active slots (M = B*(K+1) <= kMaxBatchVerM=128)!
  // Exact greedy parity + selective per-slot GPU rollback + batched MTP KV catchup!
  // V12.8 Capture Batched MTP confidence-gated chain as a CUDA Conditional Graph (cudaGraphCondTypeWhile)!
  // Runs j = 0 unconditionally (commits prefix KV at pos-1), then exits early as soon as all non-suffix slots
  // fall below batch_spec_min_p — 100% bit-exact with unrolled chain, 4x smaller graph, saves 1-3 MTP steps/round!
  void capture_batch_mtp_chain_prob_graph(int32_t B, int32_t K) {
    const int32_t hc_dim = cfg.hc_count * cfg.hidden;
    CUDA_CHECK(cudaStreamSynchronize(stream));
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (v128_cond_mtp_early_exit && d_b_mtp_cond_ctl != nullptr && B <= 32) {
      cudaGraph_t g = nullptr;
      cudaGraphConditionalHandle h{};
      cudaError_t ce = cudaGraphCreate(&g, 0);
      if (ce == cudaSuccess) ce = cudaGraphConditionalHandleCreate(&h, g, 0, 0);
      cudaGraphNode_t n_seed = nullptr;
      cudaGraphNode_t n_gather = nullptr;
      cudaGraphNode_t n_while = nullptr;
      if (ce == cudaSuccess) {
        BatchMtpCondCtl* a_ctl = d_b_mtp_cond_ctl;
        cudaGraphConditionalHandle a_h = h;
        void* seed_args[] = {&a_ctl, &a_h};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_mtp_chain_cond_seed);
        kp.gridDim = dim3(1, 1, 1);
        kp.blockDim = dim3(64, 1, 1);
        kp.sharedMemBytes = 0;
        kp.kernelParams = seed_args;
        ce = cudaGraphAddKernelNode(&n_seed, g, nullptr, 0, &kp);
      }
      if (ce == cudaSuccess) {
        const float* a_pool = d_b_mtp_rin_last;
        float* a_dst = d_mtp_rin;
        const int32_t* a_sids = d_b_slot_ids;
        int32_t a_hcd = hc_dim;
        int32_t a_b = B;
        void* gath_args[] = {&a_pool, &a_dst, &a_sids, &a_hcd, &a_b};
        cudaKernelNodeParams kp{};
        kp.func = reinterpret_cast<void*>(k_gather_slot_rin_batch);
        kp.gridDim = dim3((hc_dim + 255) / 256, B, 1);
        kp.blockDim = dim3(256, 1, 1);
        kp.sharedMemBytes = 0;
        kp.kernelParams = gath_args;
        ce = cudaGraphAddKernelNode(&n_gather, g, &n_seed, 1, &kp);
      }
      cudaGraph_t body = nullptr;
      if (ce == cudaSuccess) {
        cudaGraphNodeParams np{};
        np.type = cudaGraphNodeTypeConditional;
        np.conditional.handle = h;
        np.conditional.type = cudaGraphCondTypeWhile;
        np.conditional.size = 1;
        ce = strata_graph_add_node(&n_while, g, &n_gather, 1, &np);
        if (ce == cudaSuccess) body = np.conditional.phGraph_out[0];
      }
      if (ce == cudaSuccess && body != nullptr) {
        CudaCaptureScopeGuard cap_guard(stream);
        ce = cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
        if (ce == cudaSuccess) {
          cap_guard.active = true;
          enqueue_cuda_mtp_forward_batch_seqs(B, false, nullptr, true);
          k_mtp_record_batch_cond_step<<<1, 64, 0, stream>>>(
              d_mtp_draft_tok, d_top1_prob, d_mtp_draft_buf, d_mtp_draft_prob,
              d_b_pos, d_b_mtp_cond_ctl, h);
          cudaGraph_t cap_out = nullptr;
          ce = cudaStreamEndCapture(stream, &cap_out);
          cap_guard.active = false;
          if (detail_cap::capture_err_tls() != cudaSuccess) ce = detail_cap::capture_err_tls();
        }
      }
      if (ce == cudaSuccess) {
        ce = instantiate_and_release_graph(&batch_mtp_chain_prob_graph_execs[B][K], &g);
      }
      if (ce == cudaSuccess) {
        batch_mtp_chain_prob_graphs[B][K] = nullptr;
        batch_mtp_chain_prob_captured[B][K] = true;
        batch_mtp_chain_prob_is_cond[B][K] = true;
        return;
      }
      cudaGetLastError();
      if (g) cudaGraphDestroy(g);
    }
#endif
    batch_mtp_chain_prob_captured[B][K] = true;
    (void)try_capture_and_instantiate_graph(stream, &batch_mtp_chain_prob_graphs[B][K], &batch_mtp_chain_prob_graph_execs[B][K], "batch_mtp_chain_prob", [&]() {
      k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
      for (int32_t j = 0; j < K; ++j) {
        enqueue_cuda_mtp_forward_batch_seqs(B, false, nullptr, true);
        k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
            d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, j, (j + 1 < K) ? 1 : 0,
            d_top1_prob, d_mtp_draft_prob);
      }
    });
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    batch_mtp_chain_prob_is_cond[B][K] = false;
#endif
  }

  // Lane G: Lazy-allocated async H2D upload of packed uint32_t grammar bitmask rows [n_rows, words_per_row].
  int32_t set_grammar_bitmaps(const uint32_t* host_bitmaps, int32_t n_rows, int32_t words_per_row) {
    if (n_rows <= 0 || words_per_row <= 0 || host_bitmaps == nullptr) return 0;
    if (n_rows > 4096 || cfg.vocab <= 0) return -1;
    const int64_t expected_words_i64 = (static_cast<int64_t>(cfg.vocab) + 31) / 32;
    if (expected_words_i64 <= 0 || expected_words_i64 > std::numeric_limits<int32_t>::max() ||
        static_cast<int64_t>(words_per_row) != expected_words_i64) return -1;
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
      if (n_rows > grammar_bitmap_cap || grammar_bitmap_words != words_per_row || d_grammar_bitmaps == nullptr) {
        if (d_grammar_bitmaps != nullptr) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          CUDA_CHECK(cudaFree(d_grammar_bitmaps));
          d_grammar_bitmaps = nullptr;
        }
        const int64_t cap_base = (grammar_bitmap_cap > 0) ? static_cast<int64_t>(grammar_bitmap_cap) : 0;
        const int64_t grown_cap = std::min<int64_t>(4096, std::max<int64_t>(8, cap_base * 2));
        const int64_t new_cap_i64 = std::min<int64_t>(4096, std::max<int64_t>(static_cast<int64_t>(n_rows), grown_cap));
        const size_t new_cap = static_cast<size_t>(new_cap_i64);
        const size_t wpr_sz = static_cast<size_t>(words_per_row);
        if (new_cap == 0 || wpr_sz > (std::numeric_limits<size_t>::max() / sizeof(uint32_t)) / new_cap) return -1;
        const size_t alloc_bytes = new_cap * wpr_sz * sizeof(uint32_t);
        CUDA_CHECK(cudaMalloc(&d_grammar_bitmaps, alloc_bytes));
        grammar_bitmap_cap = static_cast<int32_t>(new_cap_i64);
        grammar_bitmap_words = words_per_row;
      }
      const size_t copy_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(words_per_row) * sizeof(uint32_t);
      CUDA_CHECK(cudaMemcpyAsync(d_grammar_bitmaps, host_bitmaps, copy_bytes, cudaMemcpyHostToDevice, stream));
      return n_rows;
    }
#endif
    return 0;
  }

  // Exact & Sampled/Fast Batched Multi-Sequence Speculative Decode (B slots in 1 fused MTP draft + 1 Verify + 1 Selective Rollback!)
  int32_t cuda_slot_spec_step_batch(int32_t B, const int32_t* slot_ids, const int32_t* cur_toks,
                                    const int32_t* positions, int32_t draft_k,
                                    int32_t* out_emitted, int32_t* out_counts,
                                    const SlotSpecParams* slot_params = nullptr) {
    if (B <= 0 || B > kMaxBatchSlots || draft_k < 0 || !slot_ids || !cur_toks || !positions || !out_emitted || !out_counts) return 0;
    int32_t max_sid = 0;
    for (int32_t b = 0; b < B; ++b) {
      if (slot_ids[b] < 0 || slot_ids[b] >= kMaxBatchSlots) return 0;
      if (slot_ids[b] > max_sid) max_sid = slot_ids[b];
    }
    if (max_sid >= batch_pool_cap) return 0;

    // Resolve effective per-slot V14 sampling / fast-verify / ThinkGuard params
    SlotSpecParams eff_params[kMaxBatchSlots]{};
    bool any_spec_ex = false;
    bool any_sampled = false;
    bool any_gram_early = false;
    bool any_async_gram = false;
    for (int32_t b = 0; b < B; ++b) {
      if (slot_params != nullptr) {
        eff_params[b] = slot_params[b];
      } else {
        eff_params[b].temp = 0.0f;
        eff_params[b].top_p = 1.0f;
        eff_params[b].top_k = 0;
        eff_params[b].min_p = 0.0f;
        eff_params[b].rng_seed = static_cast<uint64_t>(positions[b]) * 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(slot_ids[b] + 1);
        eff_params[b].accept_top_k = v14_default_accept_top_k;
        eff_params[b].accept_margin = v14_default_accept_margin;
        eff_params[b].accept_soft = v14_default_accept_soft;
        eff_params[b].think_mask_flags = 0;
        eff_params[b].think_close_bias = 0.0f;
        eff_params[b].mtp_sample = v14_mtp_sample_enabled ? 1 : 0;
        eff_params[b].ban_tok_id = -1;
        eff_params[b].grammar_row_base = -1;
        eff_params[b].slot_max_k = 0;
      }
      if (eff_params[b].temp > 0.0f) any_sampled = true;
      if (eff_params[b].grammar_row_base >= 0) any_gram_early = true;
      if ((eff_params[b].think_mask_flags & kMaskBitAsyncGrammar) != 0) any_async_gram = true;
      if (eff_params[b].temp > 0.0f || eff_params[b].accept_top_k > 1 ||
          eff_params[b].accept_margin > 0.0f || eff_params[b].accept_soft > 0.0f ||
          eff_params[b].think_mask_flags != 0 || (slot_params != nullptr && draft_k == 0)) {
        any_spec_ex = true;
      }
    }
    const bool use_spec_ex = any_spec_ex && (d_slot_spec_params != nullptr && d_ver_accepted != nullptr && d_ver_corr_tok != nullptr);
    const int32_t out_stride = draft_k + 1;
    if (any_async_gram) {
      if (!use_spec_ex || !gm_rt.initialized || d_logits == nullptr ||
          d_gm_slot_ids == nullptr || d_gm_row_offsets == nullptr ||
          d_gm_row_counts == nullptr || d_gm_ar_toks == nullptr || h_gm_ar_toks == nullptr ||
          d_gm_emitted_counts == nullptr || d_gm_emitted_toks == nullptr) {
        for (int32_t b = 0; b < B; ++b) out_counts[b] = 0;
        return -13;
      }
      if (any_gram_early) {
        if (B <= 1) {
          out_counts[0] = 0;
          return -13;
        }
        // Split mixed async-grammar and legacy-grammar slots into separate sub-batches
        // so neither group drops its grammar constraints.
        int32_t noeos_saved[kMaxBatchSlots]{};
        for (int32_t b = 0; b < B; ++b) noeos_saved[b] = -1;
        int32_t done_b = 0;
        for (int32_t pass = 0; pass < 2; ++pass) {
          const bool want_async = (pass == 0);
          int32_t sub_idx[kMaxBatchSlots]{};
          int32_t sub_sids[kMaxBatchSlots]{};
          int32_t sub_toks[kMaxBatchSlots]{};
          int32_t sub_pos[kMaxBatchSlots]{};
          SlotSpecParams sub_params[kMaxBatchSlots]{};
          int32_t nb = 0;
          for (int32_t b = 0; b < B; ++b) {
            const bool is_ag = ((eff_params[b].think_mask_flags & kMaskBitAsyncGrammar) != 0);
            if (is_ag != want_async) continue;
            if (is_ag && eff_params[b].grammar_row_base >= 0) {
              for (int32_t k = 0; k < B; ++k) out_counts[k] = 0;
              return -13;
            }
            sub_idx[nb]    = b;
            sub_sids[nb]   = slot_ids[b];
            sub_toks[nb]   = cur_toks[b];
            sub_pos[nb]    = positions[b];
            sub_params[nb] = eff_params[b];
            ++nb;
          }
          if (nb == 0) continue;
          int32_t sub_counts[kMaxBatchSlots]{};
          std::vector<int32_t> sub_out;
          try {
            sub_out.assign(static_cast<size_t>(nb) * static_cast<size_t>(out_stride), 0);
          } catch (const std::bad_alloc&) {
            for (int32_t k = 0; k < B; ++k) out_counts[k] = 0;
            return -12;
          }
          const int32_t rc = cuda_slot_spec_step_batch(
              nb, sub_sids, sub_toks, sub_pos, draft_k,
              sub_out.data(), sub_counts, sub_params);
          if (rc < 0) {
            for (int32_t k = 0; k < B; ++k) out_counts[k] = 0;
            return rc;
          }
          for (int32_t i = 0; i < rc; ++i) {
            const int32_t orig_b = sub_idx[i];
            out_counts[orig_b] = sub_counts[i];
            memcpy(out_emitted + static_cast<size_t>(orig_b) * out_stride,
                   sub_out.data() + static_cast<size_t>(i) * out_stride,
                   static_cast<size_t>(out_stride) * sizeof(int32_t));
            noeos_saved[orig_b] = h_last_spec_noeos[i];
          }
          done_b += rc;
          if (rc < nb) break;
        }
        for (int32_t b = 0; b < B; ++b) h_last_spec_noeos[b] = noeos_saved[b];
        return done_b;
      }
    }
    const bool use_async_gram = any_async_gram;

    // Chunk batches > NEUTR_GM_MAX_LANES (32) when async grammar mailbox is active.
    if (use_async_gram && B > neutr_grammar::NEUTR_GM_MAX_LANES) {
      int32_t noeos_saved[kMaxBatchSlots]{};
      for (int32_t b = 0; b < B; ++b) noeos_saved[b] = -1;
      int32_t done_b = 0;
      for (int32_t b0 = 0; b0 < B; b0 += neutr_grammar::NEUTR_GM_MAX_LANES) {
        const int32_t nb = std::min<int32_t>(neutr_grammar::NEUTR_GM_MAX_LANES, B - b0);
        const int32_t rc = cuda_slot_spec_step_batch(
            nb, slot_ids + b0, cur_toks + b0, positions + b0, draft_k,
            out_emitted + b0 * out_stride, out_counts + b0, eff_params + b0);
        if (rc < 0) {
          for (int32_t k = 0; k < B; ++k) out_counts[k] = 0;
          return rc;
        }
        if (rc == 0) break;
        for (int32_t i = 0; i < rc; ++i) noeos_saved[b0 + i] = h_last_spec_noeos[i];
        done_b += rc;
      }
      for (int32_t b = 0; b < B; ++b) h_last_spec_noeos[b] = noeos_saved[b];
      return done_b;
    }
    // Mixed-T batch split: if active slots have different loop_passes, dispatch per-slot B=1 cleanly
    // so every slot preserves full DFlash2/MTP speculative decoding + exact d_logits verification!
    const int32_t orig_base_T = get_slot_loop_passes(slot_ids[0]);
    int32_t batch_T = orig_base_T;
    bool same_loop_T = true;
    for (int32_t b = 1; b < B; ++b) {
      if (get_slot_loop_passes(slot_ids[b]) != orig_base_T) { same_loop_T = false; break; }
    }
    if (same_loop_T && hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2) {
      // [P1-1 + P0-B3] Live lockstep Hyper-Loop in-horizon Bellman batch depth selection over {1, orig_base_T}.
      float b_p1[kMaxBatchSlots]{};
      float b_mrg[kMaxBatchSlots]{};
      for (int32_t b = 0; b < B; ++b) {
        const size_t si = static_cast<size_t>(slot_ids[b]);
        b_p1[b]  = (si < slot_last_top1_prob.size()) ? slot_last_top1_prob[si] : 0.5f;
        b_mrg[b] = (si < slot_last_margin.size())    ? slot_last_margin[si]    : 1.0f;
      }
      batch_T = select_hyperloop_batch_passes(slot_ids[0], b_p1, b_mrg, B, slot_ids);
    }
    if (!same_loop_T && B > 1) {
      int32_t noeos_saved[kMaxBatchSlots]{};
      for (int32_t b = 0; b < B; ++b) noeos_saved[b] = -1;
      int32_t done_b = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t rc = cuda_slot_spec_step_batch(
            1, &slot_ids[b], &cur_toks[b], &positions[b], draft_k,
            out_emitted + b * out_stride, &out_counts[b], &eff_params[b]);
        if (rc < 0) {
          for (int32_t k = 0; k < B; ++k) out_counts[k] = 0;
          return rc;
        }
        if (rc == 0) break;
        noeos_saved[b] = h_last_spec_noeos[0];
        done_b += rc;
      }
      for (int32_t b = 0; b < B; ++b) h_last_spec_noeos[b] = noeos_saved[b];
      return done_b;
    }

    bool all_forced_ar = true;
    for (int32_t b = 0; b < B; ++b) {
      if (eff_params[b].slot_max_k >= 0) { all_forced_ar = false; break; }
    }

    const int32_t eff_ver_cap = (batch_ver_cap > 0) ? batch_ver_cap : kMaxBatchVerM;
    int32_t K = all_forced_ar ? 0 : std::min(draft_k, std::min(kMaxBatchDraftK, std::max<int32_t>(0, eff_ver_cap / B - 1)));
    if (use_async_gram && K > 0) {
      const int32_t gm_k_cap = std::min<int32_t>(
          neutr_grammar::NEUTR_GM_MAX_PROPOSED_TOKS - 1,
          std::max<int32_t>(0, gm_rt.layout.max_packed_rows / B - 1));
      if (K > gm_k_cap) K = gm_k_cap;
    }

    // --- Check Batched + Sampled + Looped (T=1/2/3) DFlash2 readiness ---
    const bool has_ver_bufs = (d_b_gdn_S_bak != nullptr && d_b_ver_qkv != nullptr && d_b_m_acc != nullptr);
    bool loop_ver_ok = (batch_T <= 1);
    if (batch_T >= 2 && loop_pack.loaded &&
        batch_T <= loop_pack.trained_max_passes &&
        (!loop_pack.adaptive_halt_active(batch_T) || loop_cond_halt_runtime_ready()) &&
        (batch_T - 1) <= loop_pack.num_state_slots()) {
      loop_ver_ok = true;
      for (int32_t ep = 0; ep < batch_T - 1; ++ep) {
        const auto& lb = loop_batch_state[ep];
        if (!lb.ready ||
            (loop_n_core_lin > 0 && (!lb.d_b_gdn_conv_bak || !lb.d_b_gdn_S_bak || !lb.d_b_ver_qkv || B > lb.ver_bak_cap))) {
          loop_ver_ok = false;
          break;
        }
      }
    }
    const int32_t k_df_cap_b = (B > 0)
        ? std::min<int32_t>(kDf2MaxDraftM / B, std::max<int32_t>(0, (kDf2MaxBatchM / B) - 1))
        : 0;
    int32_t K_df = std::min<int32_t>(K, std::min<int32_t>(std::max<int32_t>(0, df2.cfg.block_size - 1), k_df_cap_b));
    bool df2_ready = df2.loaded && df2.enabled && K_df > 0 && has_ver_bufs && loop_ver_ok &&
                     B <= kDf2MaxBatchB && df2.batch_cap > max_sid &&
                     df2.d_b_kc != nullptr && df2.d_feat_buf != nullptr && (B * (K_df + 1)) <= df2.feat_cap;
    for (int32_t b = 0; b < B && df2_ready; ++b) {
      const int32_t sid = slot_ids[b];
      if (positions[b] < 1 || static_cast<size_t>(sid) >= df2.slot_kv_len.size() ||
          df2.slot_kv_len[static_cast<size_t>(sid)] != positions[b]) {
        df2_ready = false;
        break;
      }
      const int32_t avail = cfg.max_context - 1 - positions[b];
      if (avail < K_df) K_df = avail;
    }
    if (K_df <= 0) df2_ready = false;

    bool mtp_ready = (!df2_ready) && has_mtp && K > 0 && batch_T <= 1 && has_ver_bufs &&
                     (d_b_mtp_kv_k != nullptr || d_b_mtp_kv_k_h != nullptr || d_b_mtp_kv_k_f8 != nullptr) &&
                     d_b_mtp_rin_last != nullptr;
    for (int32_t b = 0; b < B && mtp_ready; ++b) {
      const int32_t sid = slot_ids[b];
      if (positions[b] < 1 || slot_mtp_kv_len[static_cast<size_t>(sid)] != positions[b] - 1) {
        mtp_ready = false;
        break;
      }
      const int32_t avail = cfg.max_context - 1 - positions[b];
      if (avail < K) K = avail;
    }
    if (df2_ready) K = K_df;

    for (int32_t b = 0; b < B; ++b) h_last_spec_noeos[b] = -1;
    if ((!df2_ready && !mtp_ready) || K <= 0) {
      if (use_async_gram) {
        if (batch_async_tail_pending) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          batch_async_tail_pending = false;
        }
        for (int32_t b = 0; b < B; ++b) {
          h_gm_slot_ids[b] = slot_ids[b];
          h_gm_ar_toks[b]  = cur_toks[b];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_gm_slot_ids, h_gm_slot_ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_gm_ar_toks, h_gm_ar_toks, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(B), 64, 0, stream>>>(
            gm_rt.arena_dev_ptr(), B, d_gm_slot_ids,
            gm_rt.d_slot_active, gm_rt.d_slot_gen,
            nullptr, nullptr,
            d_gm_ar_toks, nullptr, nullptr,
            gm_rt.d_slot_commit_seq, gm_rt.d_slot_emitted_count, gm_rt.d_slot_emitted_toks);
        neutr_grammar::k_neutr_grammar_publish_release<<<1, 32, 0, stream>>>(
            gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, B, B, nullptr);
      }
      int32_t tmp[kMaxBatchSlots]{};
      const int32_t rc = cuda_slot_step_batch(B, slot_ids, cur_toks, positions, tmp, nullptr, use_spec_ex);
      if (rc == B && use_spec_ex) {
        if (use_async_gram) {
          neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, stream>>>(
              gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, gm_rt.d_fail_closed, d_gm_step_force_stop,
              gm_rt.wall_clock_khz);
          neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((cfg.vocab + 255) / 256), static_cast<unsigned>(B)), 256, 0, stream>>>(
              d_logits, cfg.vocab, cfg.vocab, 0,
              gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, gm_rt.d_fail_closed, -1.0e30f, d_gm_step_force_stop);
        }
        memcpy(h_slot_spec_params, eff_params, static_cast<size_t>(B) * sizeof(SlotSpecParams));
        for (int32_t b = 0; b < B; ++b) {
          h_ver_row_draft_tok[b] = -1;
          h_ver_row_draft_q[b] = 1.0f;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_slot_spec_params, h_slot_spec_params, static_cast<size_t>(B) * sizeof(SlotSpecParams), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ver_row_draft_tok, h_ver_row_draft_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ver_row_draft_q, h_ver_row_draft_q, static_cast<size_t>(B) * sizeof(float), cudaMemcpyHostToDevice, stream));
        k_spec_verify_logits_batch<<<B, 256, 0, stream>>>(
            d_logits, cfg.vocab, B, 1, nullptr, nullptr, d_slot_spec_params,
            d_ver_row_draft_tok, d_ver_row_draft_q, nullptr, nullptr, d_ver_accepted, d_ver_corr_tok,
            nullptr, nullptr, nullptr, d_ver_noeos_tok,
            use_async_gram ? nullptr : d_grammar_bitmaps,
            use_async_gram ? 0 : grammar_bitmap_words,
            use_async_gram ? 0 : grammar_bitmap_cap);
        CUDA_CHECK(cudaMemcpyAsync(h_ver_corr_tok, d_ver_corr_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        if (d_ver_noeos_tok != nullptr) {
          CUDA_CHECK(cudaMemcpyAsync(h_ver_noeos_tok, d_ver_noeos_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        }
        uint32_t h_gm_fc_ar = 0u;
        if (use_async_gram) {
          CUDA_CHECK(cudaMemcpyAsync(&h_gm_fc_ar, gm_rt.d_fail_closed, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (use_async_gram && h_gm_fc_ar != 0u) {
          for (int32_t b = 0; b < B; ++b) {
            out_counts[b] = 0;
          }
          return -13;
        }
        for (int32_t b = 0; b < rc; ++b) {
          out_emitted[b * out_stride] = h_ver_corr_tok[b];
          out_counts[b] = 1;
          if (d_ver_noeos_tok != nullptr) h_last_spec_noeos[b] = h_ver_noeos_tok[b];
        }
        if (use_async_gram) {
          for (int32_t b = 0; b < B; ++b) {
            h_gm_emitted_counts[b] = 1;
            h_gm_emitted_toks[b * neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS] = h_ver_corr_tok[b];
          }
          CUDA_CHECK(cudaMemcpyAsync(d_gm_emitted_counts, h_gm_emitted_counts, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_gm_emitted_toks, h_gm_emitted_toks,
                                     static_cast<size_t>(B) * static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, stream));
          neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(B), 64, 0, stream>>>(
              gm_rt.d_cur_epoch, B, d_gm_slot_ids,
              d_gm_emitted_counts, d_gm_emitted_toks, neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS,
              gm_rt.d_slot_commit_seq, gm_rt.d_slot_emitted_count, gm_rt.d_slot_emitted_toks,
              0, gm_rt.d_fail_closed);
          batch_async_tail_pending = true;
        }
        return rc;
      }
      for (int32_t b = 0; b < rc; ++b) {
        out_emitted[b * out_stride] = tmp[b];
        out_counts[b] = 1;
      }
      return rc;
    }

    const int32_t S = K + 1;
    for (int32_t b = 0; b < B; ++b) {
      if (!ensure_slot_kv_mapped(slot_ids[b], positions[b] + std::max<int32_t>(S, (B == 1 ? 16 : S)) + 64)) return 0;
    }
    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;

    // --- Step 0: Sync per-slot SuffixNgramCache (strict per-slot isolation) & check 5-gram suffix hits! ---
    // Note: Keep suffix drafts for near-greedy slots (temp <= 0.05); sampled T>0 slots use MTP_SAMPLE=1!
    static const bool df2_no_suffix = []() {
      const char* ev = getenv("STRATA_DF2_NO_SUFFIX");
      return (ev && atoi(ev) != 0);
    }();
    static const int df2_full_vocab_env = []() {
      const char* ev = getenv("STRATA_DF2_FULL_VOCAB");
      return (ev && ev[0]) ? ((atoi(ev) != 0) ? 1 : 0) : -1;
    }();
    const bool df2_full_vocab = (df2_full_vocab_env >= 0)
        ? (df2_full_vocab_env != 0)
#ifndef STRATA_HIP_AMD
        : (strata_qwen_effective_num_sms() >= 80);
#else
        : false;
#endif
    static const float df2_batch_pmin_env = []() {
      const char* ev = getenv("STRATA_DF2_BATCH_PMIN");
      return (ev && ev[0]) ? static_cast<float>(atof(ev)) : -1.0f;
    }();

    int32_t suf_k[kMaxBatchSlots]{};
    int32_t suf_drafts[kMaxBatchSlots][16]{};
    bool all_suffix_hit = (cfg.suffix_lookup != 0) && !(df2_ready && df2_no_suffix);
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      if (sid < static_cast<int32_t>(slot_suffix_caches.size())) {
        auto& sc = slot_suffix_caches[static_cast<size_t>(sid)];
        if (cur_toks[b] >= 0 && static_cast<int32_t>(sc.cur_toks.size()) == positions[b]) {
          sc.push_token(cur_toks[b]);
        }
        if (cur_toks[b] >= 0) shadow_observe_slot(sid, positions[b], &cur_toks[b], 1);
        // Wave 3 Fix: allow SAM on ALL chat requests (ignore bit-8/bit-1/bit-2/bit-4 think flags & filter banned tokens!)
        // AND allow sampled T > 0 on high-confidence >=6-token verbatim matches (100% lossless exact Leviathan delta q=1.0)!
        const bool has_gram = (eff_params[b].grammar_row_base >= 0);
        const bool suf_allowed = cfg.suffix_lookup && !(df2_ready && df2_no_suffix) &&
                                 !has_gram && eff_params[b].slot_max_k >= 0;
        if (suf_allowed) {
          const int32_t ctx_rem_b = std::max<int32_t>(0, cfg.max_context - 2 - positions[b]);
          const int32_t sam_max_k = (B == 1 && eff_params[b].slot_max_k == 0)
              ? std::min<int32_t>(15, ctx_rem_b)
              : std::min<int32_t>(K, ctx_rem_b);
          const int32_t min_mlen = (eff_params[b].temp > 0.05f) ? 6 : 5;
          int32_t raw_k = sc.propose(sam_max_k, 0, false, suf_drafts[b], min_mlen);
          if (raw_k < 2 && shared_sam_enabled()) {
            const int32_t sh_min = (eff_params[b].temp > 0.05f) ? 6 : 5;
            raw_k = shared_suffix_cache.propose_from_query(sc.cur_toks, sam_max_k, suf_drafts[b], sh_min);
          }
          // Truncate any proposed draft token banned by think_mask_flags / ban_tok_id
          const int32_t tf = eff_params[b].think_mask_flags;
          const int32_t bt = eff_params[b].ban_tok_id;
          int32_t clean_k = 0;
          for (int32_t j = 0; j < raw_k; ++j) {
            const int32_t dt = suf_drafts[b][j];
            if ((tf & 1) && dt == 248069) break;
            if ((tf & 4) && bt >= 0 && dt == bt) break;
            if ((tf & 8) && (dt == 248045 || dt >= 248077)) break;
            ++clean_k;
          }
          suf_k[b] = clean_k;
          if (suf_k[b] < 2) all_suffix_hit = false;
        } else {
          all_suffix_hit = false;
        }
      } else {
        all_suffix_hit = false;
      }
    }

    // --- Step 1: Batched + Sampled + Masked DFlash2 Draft OR Fused K-step Batched MTP Chain ---
    int32_t df2_drafts[kDf2MaxBatchB * kDf2MaxBlock]{};
    int32_t df2_n_valid[kDf2MaxBatchB]{};
    int32_t df2_alt_drafts[kDf2MaxBatchB * 4]{};
    int32_t df2_alt_k[kDf2MaxBatchB]{};
    float   df2_draft_q[kDf2MaxBatchB * kDf2MaxBlock]{};
    int32_t* df2_q_ids   = df2_q_ids_host;
    float*   df2_q_probs = df2_q_probs_host;
    const bool use_prob_gate = (!df2_ready) && (!all_suffix_hit) && (batch_spec_min_p != 0.0f) &&
                               (d_mtp_draft_prob != nullptr) && (h_b_draft_probs_pinned != nullptr);
    const auto td0 = std::chrono::steady_clock::now();

    if (df2_ready) {
      // Upload SlotSpecParams unconditionally so k_df2_selector_walk_batch_bf16 applies masks, sampling & slot_max_k!
      if (d_slot_spec_params != nullptr) {
        memcpy(h_slot_spec_params, eff_params, static_cast<size_t>(B) * sizeof(SlotSpecParams));
        CUDA_CHECK(cudaMemcpyAsync(d_slot_spec_params, h_slot_spec_params, static_cast<size_t>(B) * sizeof(SlotSpecParams), cudaMemcpyHostToDevice, stream));
      }
      if (all_suffix_hit) {
        if (batch_async_tail_pending) {
          CUDA_CHECK(cudaStreamSynchronize(stream));
          batch_async_tail_pending = false;
        }
      } else {
        // StairCut / cost-calibrated dynamic p_min per slot (B, batch_T, ctx, temp)
        // [Wave 13-15] Strictly 0.0 KL Sampled Spec Turbo calibrated compute_sampled_p_min (CUDA + HIP)
        static const bool  sst_disabled = sampled_turbo_kill_switch();
        static const float sst_pm_base  = sampled_pmin_base_from_env();
        static const bool  sst_pm_expl  = sampled_pmin_explicit_from_env();
        static const float sst_think_pm = sampled_think_pmin_from_env();
        float df2_p_min[kDf2MaxBatchB]{};
        for (int32_t b = 0; b < B; ++b) {
          float pm = 0.0f;
          if (df2_batch_pmin_env >= 0.0f) {
            pm = df2_batch_pmin_env;
          } else {
            if (B == 1) {
              pm = (positions[b] >= 8192) ? 0.20f : 0.0f;
              if (batch_T >= 2) pm = std::max(pm, 0.12f * static_cast<float>(batch_T - 1));
            } else if (B <= 3) {
              pm = 0.25f + ((positions[b] >= 8192) ? 0.08f : 0.0f) + 0.05f * static_cast<float>(batch_T - 1);
            } else if (B <= 8) {
              pm = 0.35f + ((positions[b] >= 8192) ? 0.08f : 0.0f) + 0.06f * static_cast<float>(batch_T - 1);
            } else {
              pm = 0.40f + ((positions[b] >= 8192) ? 0.08f : 0.0f) + 0.06f * static_cast<float>(batch_T - 1);
            }
            if (eff_params[b].temp > 0.0f) {
              if (B == 1 && !sst_disabled) {
                const int32_t sid_b = slot_ids[b];
                const bool slot_cont = (sid_b >= 0 && sid_b < kMaxBatchSlots &&
                                        slot_spec_last_pos[sid_b] == positions[b] && positions[b] > 0);
                const float ema_b = (slot_cont && slot_spec_ema_acc[sid_b] > 0.0f)
                                        ? slot_spec_ema_acc[sid_b] : 4.0f;
                const float greedy_pm_base = std::max(pm, (batch_spec_min_p > 0.0f) ? batch_spec_min_p : 0.58f);
                const bool in_think_b = ((eff_params[b].think_mask_flags & 16) != 0);
                pm = compute_sampled_p_min(
                    greedy_pm_base, eff_params[b].temp, ema_b, K,
                    sst_pm_base, sst_pm_expl, /*hd_lenient_on=*/false,
                    in_think_b, sst_think_pm);
              } else {
                // Legacy fallback: only prune genuine distribution collapse
                pm *= 1.0f / (1.0f + 1.5f * eff_params[b].temp);
              }
            }
            pm = std::min(0.65f, std::max(0.0f, pm));
          }
          df2_p_min[b] = pm;
        }
        static const bool df2_no_w2 = []() { const char* ev = getenv("STRATA_DF2_NO_W2"); return (ev && atoi(ev) != 0); }();
        static const bool sampled_df2_full_vocab = []() {
          if (const char* kill = getenv("STRATA_NO_SAMPLED_TURBO"); kill && kill[0] && atoi(kill) != 0) return false;
          if (const char* ev = getenv("STRATA_SAMPLED_DF2_FULL_VOCAB"); ev && ev[0]) return (atoi(ev) != 0);
          return true;
        }();
        const bool use_sampled_full_vocab = (any_sampled && sampled_df2_full_vocab);
        const bool use_w2 = (!df2_full_vocab && !df2_no_w2 && !use_sampled_full_vocab && lm_head_w2_draft.ptr != nullptr && lm_head_w2_draft.cols == cfg.hidden);
        const bool use_short = (!use_w2 && !df2_full_vocab && !use_sampled_full_vocab && lm_head_mtp_short.ptr != nullptr && d_mtp_draft_vocab_map != nullptr);
        const RawMatrixDesc& full_df_lm = lm_head_mtp_nvfp4.ptr ? lm_head_mtp_nvfp4 : (df2.own_lm_nvfp4.ptr ? df2.own_lm_nvfp4 : lm_head);
        const RawMatrixDesc& df_lm = use_w2 ? lm_head_w2_draft : (use_short ? lm_head_mtp_short : full_df_lm);
        const int32_t* df_vmap = use_w2 ? d_lm_head_w2_vmap : (use_short ? d_mtp_draft_vocab_map : nullptr);

        struct Df2PleCtx { Qwen38Engine* self; int32_t B; const int32_t* sids; const int32_t* toks; };
        Df2PleCtx ple_ctx{this, B, slot_ids, cur_toks};
        auto ple_cb = [](void* raw) {
          auto* c = static_cast<Df2PleCtx*>(raw);
          if (c->self->cfg.ple_layer_id >= 0 && c->self->ple_io_nvme) {
            c->self->prefetch_ple_batch_anchors(c->B, c->sids, c->toks);
          }
        };
        df2_dyn_ctx_append_anchors_batch(B, slot_ids, cur_toks);  // [W6-A]
        df2.run_draft_round_batch(
            cublas, B, slot_ids, cur_toks, positions, K, df2_p_min,
            tok_embd, df_lm, df_vmap,
            d_slot_spec_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
            cfg.use_cuda_graph, cfg.is_neutr, d_tbl, d_excess, d_tail, stream,
            /*copy_q_dist=*/any_sampled,
            df2_drafts, df2_n_valid,
            any_sampled ? df2_draft_q : nullptr,
            any_sampled ? df2_q_ids : nullptr,
            any_sampled ? df2_q_probs : nullptr,
            +ple_cb, &ple_ctx, use_w2 ? &full_df_lm : nullptr,
            [&]() -> int32_t {
              if (!(B == 1 && batch_T == 1 && !any_sampled && !any_gram_early && cfg.tree_spec > 0 && use_batch_nvfp4_kv &&
                    cfg.gdn_conv_kernel == 4 && cfg.gdn_key_dim == 128 && cfg.gdn_value_dim == 128)) return 0;
#ifdef STRATA_GPU
              // Wave 11 lenient non-devloop streak kernel assumes tap==0; clamp to <= 2 when lenient is active.
              if (hd_spec_rt.cfg.is_lenient_active()) return std::min<int32_t>(2, cfg.tree_spec);
#endif
              static const bool multi_depth_tree = []() {
                const char* ev = getenv("STRATA_TREE_MULTI_DEPTH");
                return !(ev && atoi(ev) == 0);
              }();
              return (cfg.tree_spec >= 2 && multi_depth_tree) ? 3 : std::min<int32_t>(2, cfg.tree_spec);
            }(),
            df2_alt_drafts, df2_alt_k);
        batch_async_tail_pending = false;
      }
      for (int32_t b = 0; b < B; ++b) h_b_slot_ids_pinned[b] = slot_ids[b];
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    } else {
    for (int32_t b = 0; b < B; ++b) {
      h_b_slot_ids_pinned[b] = slot_ids[b];
      h_step_toks_pinned[b] = cur_toks[b];
      h_b_pos_pinned[b] = positions[b] - 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (use_spec_ex) {
      memcpy(h_slot_spec_params, eff_params, static_cast<size_t>(B) * sizeof(SlotSpecParams));
      CUDA_CHECK(cudaMemcpyAsync(d_slot_spec_params, h_slot_spec_params, static_cast<size_t>(B) * sizeof(SlotSpecParams), cudaMemcpyHostToDevice, stream));
    }

    if (all_suffix_hit) {
      auto enqueue_suf_kv = [&]() {
        k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
        enqueue_cuda_mtp_forward_batch_seqs(B, true);
      };
      if (cfg.exec_mode == 0 && cfg.use_cuda_graph) {
        if (!batch_mtp_suf_kv_captured[B]) {
          batch_mtp_suf_kv_captured[B] = true;
          (void)try_capture_and_instantiate_graph(stream, &batch_mtp_suf_kv_graphs[B], &batch_mtp_suf_kv_graph_execs[B], "batch_mtp_suf_kv", [&]() {
            enqueue_suf_kv();
          });
        }
        if (batch_mtp_suf_kv_graph_execs[B] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(batch_mtp_suf_kv_graph_execs[B], stream));
        } else {
          enqueue_suf_kv();
        }
      } else {
        enqueue_suf_kv();
      }
      // Sync before Step 2 reuses h_step_toks_pinned & h_b_pos_pinned!
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    } else if (use_spec_ex) {
#ifdef STRATA_HIP_AMD
      static const bool hip_mtp_early_exit = []() {
        const char* ev = getenv("STRATA_HIP_MTP_EARLY_EXIT");
        return !(ev && ev[0] == '0');
      }();
      if (hip_mtp_early_exit && use_prob_gate && K >= 2 && K <= kMaxBatchDraftK) {
        bool alive[kMaxBatchSlots]{};
        float cum_p[kMaxBatchSlots]{};
        for (int32_t b = 0; b < B; ++b) {
          alive[b] = (suf_k[b] < 2);
          cum_p[b] = 1.0f;
        }
        int32_t steps_run = 0;
        for (int32_t j = 0; j < K; ++j) {
          auto enqueue_step_spec = [&]() {
            if (j == 0) {
              k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
            }
            enqueue_cuda_mtp_forward_batch_seqs(
                B, false, nullptr, true, /*use_spec_params=*/true, /*spec_step_idx=*/j,
                d_mtp_q_ids_chain + static_cast<size_t>(j * B) * 16,
                d_mtp_q_probs_chain + static_cast<size_t>(j * B) * 16,
                d_mtp_draft_q_chain + static_cast<size_t>(j * B));
            k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
                d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, j, 1,
                d_top1_prob, d_mtp_draft_prob);
          };
          if (cfg.exec_mode == 0 && cfg.use_cuda_graph) {
            if (!batch_mtp_hip_step_spec_captured[B][j]) {
              batch_mtp_hip_step_spec_captured[B][j] = true;
              if (try_capture_and_instantiate_graph(stream, &batch_mtp_hip_step_spec_graphs[B][j], &batch_mtp_hip_step_spec_execs[B][j], "batch_mtp_hip_step_spec", [&]() {
                    enqueue_step_spec();
                  })) {
                stats.mtp_graph_captured = 1;
              }
            }
            if (batch_mtp_hip_step_spec_execs[B][j] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(batch_mtp_hip_step_spec_execs[B][j], stream));
            } else {
              enqueue_step_spec();
            }
          } else {
            enqueue_step_spec();
          }
          CUDA_CHECK(cudaMemcpyAsync(h_b_drafts_pinned + j * B, d_mtp_draft_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(h_b_draft_probs_pinned + j * B, d_top1_prob, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
          if (j == 0 && cfg.ple_layer_id >= 0 && ple_io_nvme) {
            prefetch_ple_batch_anchors(B, slot_ids, cur_toks);
          }
          CUDA_CHECK(cudaStreamSynchronize(stream));
          steps_run = j + 1;
          bool any_alive = false;
          for (int32_t b = 0; b < B; ++b) {
            if (!alive[b]) continue;
            const float p = h_b_draft_probs_pinned[j * B + b];
            cum_p[b] *= p;
            if (j >= batch_spec_min_k) {
              if ((batch_spec_min_p < 0.0f && cum_p[b] < -batch_spec_min_p) ||
                  (batch_spec_min_p > 0.0f && p < batch_spec_min_p)) {
                alive[b] = false;
              }
            }
            if (alive[b]) any_alive = true;
          }
          if (!any_alive && steps_run >= batch_spec_min_k) break;
        }
        for (int32_t jj = steps_run; jj < K; ++jj) {
          for (int32_t b = 0; b < B; ++b) h_b_draft_probs_pinned[jj * B + b] = 0.0f;
        }
        if (any_sampled && steps_run > 0) {
          CUDA_CHECK(cudaMemcpyAsync(h_mtp_draft_q_pinned, d_mtp_draft_q_chain, static_cast<size_t>(steps_run * B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(h_mtp_q_ids_pinned, d_mtp_q_ids_chain, static_cast<size_t>(steps_run * B) * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(h_mtp_q_probs_pinned, d_mtp_q_probs_chain, static_cast<size_t>(steps_run * B) * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        batch_async_tail_pending = false;
      } else
#endif
      {
      auto enqueue_batch_mtp_chain_spec = [&]() {
        k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
        for (int32_t j = 0; j < K; ++j) {
          enqueue_cuda_mtp_forward_batch_seqs(
              B, false, nullptr, true, /*use_spec_params=*/true, /*spec_step_idx=*/j,
              d_mtp_q_ids_chain + static_cast<size_t>(j * B) * 16,
              d_mtp_q_probs_chain + static_cast<size_t>(j * B) * 16,
              d_mtp_draft_q_chain + static_cast<size_t>(j * B));
          k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
              d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, j, (j + 1 < K) ? 1 : 0,
              d_top1_prob, d_mtp_draft_prob);
        }
      };
      if (cfg.exec_mode == 0 && cfg.use_cuda_graph) {
        if (!batch_mtp_chain_spec_captured[B][K]) {
          batch_mtp_chain_spec_captured[B][K] = true;
          if (try_capture_and_instantiate_graph(stream, &batch_mtp_chain_spec_graphs[B][K], &batch_mtp_chain_spec_graph_execs[B][K], "batch_mtp_chain_spec", [&]() {
                enqueue_batch_mtp_chain_spec();
              })) {
            stats.mtp_graph_captured = 1;
          }
        }
        if (batch_mtp_chain_spec_graph_execs[B][K] != nullptr) {
          CUDA_CHECK(cudaGraphLaunch(batch_mtp_chain_spec_graph_execs[B][K], stream));
        } else {
          enqueue_batch_mtp_chain_spec();
        }
      } else {
        enqueue_batch_mtp_chain_spec();
      }
      CUDA_CHECK(cudaMemcpyAsync(h_b_drafts_pinned, d_mtp_draft_buf, static_cast<size_t>(K * B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      if (use_prob_gate) {
        CUDA_CHECK(cudaMemcpyAsync(h_b_draft_probs_pinned, d_mtp_draft_prob, static_cast<size_t>(K * B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      if (any_sampled) {
        CUDA_CHECK(cudaMemcpyAsync(h_mtp_draft_q_pinned, d_mtp_draft_q_chain, static_cast<size_t>(K * B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_mtp_q_ids_pinned, d_mtp_q_ids_chain, static_cast<size_t>(K * B) * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_mtp_q_probs_pinned, d_mtp_q_probs_chain, static_cast<size_t>(K * B) * 16 * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      if (cfg.ple_layer_id >= 0 && ple_io_nvme) {
        prefetch_ple_batch_anchors(B, slot_ids, cur_toks);
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
      }
    } else {
#ifdef STRATA_HIP_AMD
      static const bool hip_mtp_early_exit = []() {
        const char* ev = getenv("STRATA_HIP_MTP_EARLY_EXIT");
        return !(ev && ev[0] == '0');
      }();
      if (hip_mtp_early_exit && use_prob_gate && K >= 2 && K <= kMaxBatchDraftK) {
        bool alive[kMaxBatchSlots]{};
        float cum_p[kMaxBatchSlots]{};
        for (int32_t b = 0; b < B; ++b) {
          alive[b] = (suf_k[b] < 2);
          cum_p[b] = 1.0f;
        }
        int32_t steps_run = 0;
        for (int32_t j = 0; j < K; ++j) {
          const int32_t gi = (j == 0) ? 0 : 1;
          auto enqueue_step_prob = [&]() {
            if (j == 0) {
              k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
            }
            enqueue_cuda_mtp_forward_batch_seqs(B, false, nullptr, true);
            k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
                d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, 0, 1,
                d_top1_prob, d_mtp_draft_prob);
          };
          if (cfg.exec_mode == 0 && cfg.use_cuda_graph) {
            if (!batch_mtp_hip_step_prob_captured[B][gi]) {
              batch_mtp_hip_step_prob_captured[B][gi] = true;
              if (try_capture_and_instantiate_graph(stream, &batch_mtp_hip_step_prob_graphs[B][gi], &batch_mtp_hip_step_prob_execs[B][gi], "batch_mtp_hip_step_prob", [&]() {
                    enqueue_step_prob();
                  })) {
                stats.mtp_graph_captured = 1;
              }
            }
            if (batch_mtp_hip_step_prob_execs[B][gi] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(batch_mtp_hip_step_prob_execs[B][gi], stream));
            } else {
              enqueue_step_prob();
            }
          } else {
            enqueue_step_prob();
          }
          CUDA_CHECK(cudaMemcpyAsync(h_b_drafts_pinned + j * B, d_mtp_draft_tok, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(h_b_draft_probs_pinned + j * B, d_top1_prob, static_cast<size_t>(B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
          if (j == 0 && cfg.ple_layer_id >= 0 && ple_io_nvme) {
            prefetch_ple_batch_anchors(B, slot_ids, cur_toks);
          }
          CUDA_CHECK(cudaStreamSynchronize(stream));
          steps_run = j + 1;
          bool any_alive = false;
          for (int32_t b = 0; b < B; ++b) {
            if (!alive[b]) continue;
            const float p = h_b_draft_probs_pinned[j * B + b];
            cum_p[b] *= p;
            if (j >= batch_spec_min_k) {
              if ((batch_spec_min_p < 0.0f && cum_p[b] < -batch_spec_min_p) ||
                  (batch_spec_min_p > 0.0f && p < batch_spec_min_p)) {
                alive[b] = false;
              }
            }
            if (alive[b]) any_alive = true;
          }
          if (!any_alive && steps_run >= batch_spec_min_k) break;
        }
        for (int32_t jj = steps_run; jj < K; ++jj) {
          for (int32_t b = 0; b < B; ++b) h_b_draft_probs_pinned[jj * B + b] = 0.0f;
        }
        batch_async_tail_pending = false;
      } else
#endif
      {
      auto enqueue_batch_mtp_chain = [&](bool with_prob) {
        k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
        for (int32_t j = 0; j < K; ++j) {
          enqueue_cuda_mtp_forward_batch_seqs(B, false, nullptr, with_prob);
          k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
              d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, j, (j + 1 < K) ? 1 : 0,
              with_prob ? d_top1_prob : nullptr, with_prob ? d_mtp_draft_prob : nullptr);
        }
      };
      if (cfg.exec_mode == 0 && cfg.use_cuda_graph) {
        if (use_prob_gate) {
          if (!batch_mtp_chain_prob_captured[B][K]) {
            capture_batch_mtp_chain_prob_graph(B, K);
            stats.mtp_graph_captured = 1;
          }
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
          if (batch_mtp_chain_prob_is_cond[B][K] && d_b_mtp_cond_ctl && h_b_mtp_cond_ctl) {
            uint64_t init_alive = 0ULL;
            for (int32_t b = 0; b < B; ++b) {
              if (suf_k[b] < 2) init_alive |= (1ULL << b);
            }
            h_b_mtp_cond_ctl->B = B;
            h_b_mtp_cond_ctl->K = K;
            h_b_mtp_cond_ctl->step = 0;
            h_b_mtp_cond_ctl->min_k = batch_spec_min_k;
            h_b_mtp_cond_ctl->min_p = batch_spec_min_p;
            h_b_mtp_cond_ctl->alive_mask = init_alive;
            CUDA_CHECK(cudaMemcpyAsync(d_b_mtp_cond_ctl, h_b_mtp_cond_ctl, sizeof(BatchMtpCondCtl), cudaMemcpyHostToDevice, stream));
          }
#endif
          if (batch_mtp_chain_prob_graph_execs[B][K] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(batch_mtp_chain_prob_graph_execs[B][K], stream));
          } else {
            enqueue_batch_mtp_chain(true);
          }
        } else {
          if (!batch_mtp_chain_captured[B][K]) {
            batch_mtp_chain_captured[B][K] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_mtp_chain_graphs[B][K], &batch_mtp_chain_graph_execs[B][K], "batch_mtp_chain", [&]() {
                  enqueue_batch_mtp_chain(false);
                })) {
              stats.mtp_graph_captured = 1;
            }
          }
          if (batch_mtp_chain_graph_execs[B][K] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(batch_mtp_chain_graph_execs[B][K], stream));
          } else {
            enqueue_batch_mtp_chain(false);
          }
        }
      } else {
        enqueue_batch_mtp_chain(use_prob_gate);
      }
      CUDA_CHECK(cudaMemcpyAsync(h_b_drafts_pinned, d_mtp_draft_buf, static_cast<size_t>(K * B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      if (use_prob_gate) {
        CUDA_CHECK(cudaMemcpyAsync(h_b_draft_probs_pinned, d_mtp_draft_prob, static_cast<size_t>(K * B) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      // V12.7 Overlap B anchor PLE lookups on CPU/NVMe while Step-1 GPU MTP draft chain executes (~6-9ms)!
      const auto tpf0 = std::chrono::steady_clock::now();
      if (cfg.ple_layer_id >= 0 && ple_io_nvme) {
        prefetch_ple_batch_anchors(B, slot_ids, cur_toks);
      }
      const auto tpf1 = std::chrono::steady_clock::now();
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
      if (b8_profile_mode > 0 && B == 8) {
        const double pf_ms = std::chrono::duration<double, std::milli>(tpf1 - tpf0).count();
        const double dr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (b8_prof_cnt < 25) {
          fprintf(stderr, "[B8-PROF] rd=%d step1_draft=%.2fms (anchor_pf=%.2fms)", b8_prof_cnt, dr_ms, pf_ms);
        }
      }
      }
    }
    }  // end if (df2_ready) ... else (MTP)
    const auto td1 = std::chrono::steady_clock::now();
    stats.spec_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

    // --- Step 2: Pack per-slot drafts (uniform OR Fixed-Bucket Ragged StairCut / Confidence-Gated / Hybrid Suffix!) ---
    const auto tv0 = std::chrono::steady_clock::now();
    int32_t slot_k[kMaxBatchSlots]{};
    int32_t slot_df2_k[kMaxBatchSlots]{};
    int32_t slot_drafts[kMaxBatchSlots][16]{};
    bool slot_used_suffix[kMaxBatchSlots]{};
    bool is_ragged = false;
    h_b_tok_off_pinned[0] = 0;
    size_t pre_hist_len[kMaxBatchSlots]{};
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      pre_hist_len[b] = slot_tok_hists[static_cast<size_t>(sid)].size();
      h_b_pos_pinned[b] = positions[b];
      int32_t kb = 0;
      const int32_t k_lim_b = (eff_params[b].slot_max_k < 0)
          ? 0
          : ((eff_params[b].slot_max_k > 0) ? std::min(K, eff_params[b].slot_max_k) : K);
      const int32_t k_lim_suf = (B == 1 && eff_params[b].slot_max_k == 0) ? 15 : k_lim_b;
      if (k_lim_b <= 0) {
        kb = 0;
      } else if (suf_k[b] >= 2) {
        kb = std::min(k_lim_suf, suf_k[b]);
        for (int32_t j = 0; j < kb; ++j) slot_drafts[b][j] = suf_drafts[b][j];
        slot_used_suffix[b] = true;
      } else if (df2_ready) {
        kb = std::max<int32_t>(0, std::min<int32_t>(k_lim_b, df2_n_valid[b]));
        for (int32_t j = 0; j < kb; ++j) {
          slot_drafts[b][j] = df2_drafts[b * kDf2MaxBlock + j];
        }
        slot_df2_k[b] = kb;
        // [Wave 13-15] Strictly 0.0 KL Tail Suffix Extension (Dirac q=1.0 on extended tail j >= slot_df2_k[b])
        // F_{kb-1}-measurable: appends verbatim SAM continuation tokens beyond DFlash2 draft tail up to K=15!
        const bool tail_suf_en =
            (B == 1 && kb >= 2 && cfg.suffix_lookup && !df2_no_suffix &&
             eff_params[b].grammar_row_base < 0 && eff_params[b].slot_max_k == 0 &&
             sid >= 0 && sid < static_cast<int32_t>(slot_suffix_caches.size()) &&
             (eff_params[b].temp <= 0.0f || sampled_gpu_suffix_enabled()));
        if (tail_suf_en) {
          const int32_t ctx_rem_b = std::max<int32_t>(0, cfg.max_context - 2 - positions[b]);
          const int32_t max_tot_k = std::min<int32_t>(15, ctx_rem_b);
          if (max_tot_k > kb) {
            const auto& sc = slot_suffix_caches[static_cast<size_t>(sid)];
            const size_t keep_hist = std::min<size_t>(sc.cur_toks.size(), 16u);
            std::vector<int32_t> q_tail;
            q_tail.reserve(keep_hist + static_cast<size_t>(kb));
            q_tail.insert(q_tail.end(),
                          sc.cur_toks.end() - static_cast<ptrdiff_t>(keep_hist),
                          sc.cur_toks.end());
            for (int32_t j = 0; j < kb; ++j) q_tail.push_back(slot_drafts[b][j]);
            const int32_t min_ml = (eff_params[b].temp > 0.0f) ? sampled_suffix_min_match_len() : 5;
            const int32_t s16_ml = (eff_params[b].temp > 0.0f) ? sampled_s16_min_match_len() : 7;
            int32_t ext_buf[16]{};
            int32_t mlen = 0;
            int32_t ext_raw = sc.propose_from_query(q_tail, max_tot_k - kb, ext_buf, min_ml, &mlen);
            if (ext_raw < 1 && shared_sam_enabled()) {
              ext_raw = shared_suffix_cache.propose_from_query(q_tail, max_tot_k - kb, ext_buf, min_ml, &mlen);
            }
            if (ext_raw >= 1 && mlen >= min_ml) {
              const int32_t cap_tot = (mlen >= s16_ml) ? max_tot_k : std::min<int32_t>(k_lim_b, max_tot_k);
              const int32_t tf = eff_params[b].think_mask_flags;
              const int32_t bt = eff_params[b].ban_tok_id;
              for (int32_t j = 0; j < ext_raw && kb < cap_tot; ++j) {
                const int32_t dt = ext_buf[j];
                if ((tf & 1) && dt == 248069) break;
                if ((tf & 4) && bt >= 0 && dt == bt) break;
                if ((tf & 8) && (dt == 248045 || dt >= 248077)) break;
                slot_drafts[b][kb++] = dt;
              }
            }
          }
        }
      } else if (use_prob_gate) {
        float cum_p = 1.0f;
        for (int32_t j = 0; j < k_lim_b; ++j) {
          const float p = h_b_draft_probs_pinned[j * B + b];
          cum_p *= p;
          if (j >= batch_spec_min_k) {
            if (batch_spec_min_p < 0.0f && cum_p < -batch_spec_min_p) break;
            if (batch_spec_min_p > 0.0f && p < batch_spec_min_p) break;
          }
          slot_drafts[b][kb++] = h_b_drafts_pinned[j * B + b];
        }
      } else {
        kb = k_lim_b;
        for (int32_t j = 0; j < k_lim_b; ++j) slot_drafts[b][j] = h_b_drafts_pinned[j * B + b];
      }
      slot_k[b] = kb;
    }

    // [Option A1] Post-draft CPU FSM walk + per-row bitmask upload before verify.
    if (any_gram_early) {
      static const bool gram_spec_on = []() {
        const char* ev = getenv("STRATA_GRAMMAR_SPEC");
        if (!ev) return true;
        while (*ev == ' ' || *ev == '\t' || *ev == '\r' || *ev == '\n') ++ev;
        size_t len = strlen(ev);
        while (len > 0 && (ev[len - 1] == ' ' || ev[len - 1] == '\t' ||
                           ev[len - 1] == '\r' || ev[len - 1] == '\n')) --len;
        if (len == 0) return true;
        auto eq_ci = [&](const char* lit) -> bool {
          const size_t n = strlen(lit);
          if (len != n) return false;
          for (size_t i = 0; i < n; ++i) {
            char c = ev[i];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != lit[i]) return false;
          }
          return true;
        };
        if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no")) return false;
        if (eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes")) return true;
        return true;
      }();
      ::StrataGrammarDraftCb snap_gram_cb = nullptr;
      void* snap_gram_ctx = nullptr;
      {
        std::lock_guard<std::mutex> lk(grammar_draft_cb_mu);
        snap_gram_cb = grammar_draft_cb;
        snap_gram_ctx = grammar_draft_cb_ctx;
      }
      const int64_t expected_words_i64 = (static_cast<int64_t>(cfg.vocab) + 31) / 32;
      thread_local bool tl_in_grammar_draft_cb = false;
      if (!gram_spec_on || snap_gram_cb == nullptr || tl_in_grammar_draft_cb ||
          cfg.vocab <= 0 || expected_words_i64 <= 0 ||
          expected_words_i64 > std::numeric_limits<int32_t>::max()) {
        for (int32_t b = 0; b < B; ++b) {
          if (eff_params[b].grammar_row_base >= 0) slot_k[b] = 0;
        }
      } else {
        struct GrammarCbReentrancyGuard {
          bool& flag;
          explicit GrammarCbReentrancyGuard(bool& f) : flag(f) { flag = true; }
          ~GrammarCbReentrancyGuard() { flag = false; }
        } reentrancy_guard(tl_in_grammar_draft_cb);
        int32_t pre_slot_k[kMaxBatchSlots]{};
        int32_t in_gram_active[kMaxBatchSlots]{};
        int32_t out_row_base[kMaxBatchSlots]{};
        for (int32_t b = 0; b < B; ++b) {
          pre_slot_k[b] = slot_k[b];
          in_gram_active[b] = (eff_params[b].grammar_row_base >= 0) ? 1 : 0;
          out_row_base[b] = eff_params[b].grammar_row_base;
        }
        const int32_t expected_words = static_cast<int32_t>(expected_words_i64);
        const uint32_t* gram_host_bm = nullptr;
        static_assert(sizeof(slot_drafts[0]) == 16 * sizeof(int32_t),
                      "slot_drafts row stride must match grammar_draft_cb contract (16 int32_t/slot)");
        const int32_t n_gram_rows = snap_gram_cb(
            snap_gram_ctx, B, slot_ids, &slot_drafts[0][0],
            slot_k, in_gram_active, out_row_base, expected_words, &gram_host_bm);
        if (n_gram_rows < 0) {
          for (int32_t b = 0; b < B; ++b) {
            slot_k[b] = in_gram_active[b] ? 0 : pre_slot_k[b];
          }
        } else {
          bool gram_params_dirty = false;
          const bool upload_failed =
              (n_gram_rows > 0 &&
               (gram_host_bm == nullptr ||
                set_grammar_bitmaps(gram_host_bm, n_gram_rows, expected_words) < 0));
          for (int32_t b = 0; b < B; ++b) {
            if (!in_gram_active[b]) {
              slot_k[b] = pre_slot_k[b];
              continue;
            }
            if (slot_k[b] < 0) slot_k[b] = 0;
            if (slot_k[b] > pre_slot_k[b]) slot_k[b] = pre_slot_k[b];
            const bool row_ok =
                !upload_failed &&
                out_row_base[b] >= 0 &&
                out_row_base[b] < n_gram_rows &&
                slot_k[b] < (n_gram_rows - out_row_base[b]);
            if (!row_ok) {
              // Fail closed: keep original pre-callback grammar_row_base and kMaskBitGrammarBitmap intact.
              slot_k[b] = 0;
              continue;
            }
            if (eff_params[b].grammar_row_base != out_row_base[b]) {
              eff_params[b].grammar_row_base = out_row_base[b];
              gram_params_dirty = true;
            }
          }
          if (gram_params_dirty && d_slot_spec_params != nullptr) {
            memcpy(h_slot_spec_params, eff_params, static_cast<size_t>(B) * sizeof(SlotSpecParams));
            CUDA_CHECK(cudaMemcpyAsync(d_slot_spec_params, h_slot_spec_params,
                                       static_cast<size_t>(B) * sizeof(SlotSpecParams),
                                       cudaMemcpyHostToDevice, stream));
          }
        }
      }
    }

    for (int32_t b = 0; b < B; ++b) {
      const int32_t kb = slot_k[b];
      const int32_t sb = kb + 1;
      if (sb != S) is_ragged = true;
      const int32_t m0 = h_b_tok_off_pinned[b];
      h_b_tok_off_pinned[b + 1] = m0 + sb;
      h_step_toks_pinned[m0] = cur_toks[b];
      h_b_tok_bi_pinned[m0] = b;
      h_b_tok_s_pinned[m0] = 0;
      for (int32_t j = 0; j < kb; ++j) {
        h_step_toks_pinned[m0 + 1 + j] = slot_drafts[b][j];
        h_b_tok_bi_pinned[m0 + 1 + j] = b;
        h_b_tok_s_pinned[m0 + 1 + j] = 1 + j;
      }
    }
    int32_t batch_tree_alt_start = 0;
    int32_t batch_tree_alt_parent = 0;
    int32_t batch_tree_alt_raw = 0;
    int32_t batch_tree_alt_k = 0;
    int32_t batch_tree_alt_toks[4]{};
    if (B == 1 && batch_T == 1 && !any_sampled && !any_gram_early && !use_async_gram && df2_ready && !slot_used_suffix[0] &&
        slot_k[0] == slot_df2_k[0] &&
        cfg.tree_spec > 0 && df2_alt_k[0] > 0 && slot_k[0] >= 1 && (1 + slot_k[0]) <= 15) {
      batch_tree_alt_k = std::min<int32_t>(2, df2_alt_k[0]);
      batch_tree_alt_start = 1 + slot_k[0];
      batch_tree_alt_parent = std::max<int32_t>(0, std::min<int32_t>(slot_k[0] - 1, df2_alt_drafts[2]));
      batch_tree_alt_raw = (batch_tree_alt_parent << 16) | batch_tree_alt_start;
      for (int32_t j = 0; j < batch_tree_alt_k; ++j) {
        batch_tree_alt_toks[j] = df2_alt_drafts[j];
        h_step_toks_pinned[batch_tree_alt_start + j] = batch_tree_alt_toks[j];
        h_b_tok_bi_pinned[batch_tree_alt_start + j] = 0;
        h_b_tok_s_pinned[batch_tree_alt_start + j] = batch_tree_alt_start + j;
      }
      h_b_tok_off_pinned[1] = batch_tree_alt_start + batch_tree_alt_k;
      if (h_b_tok_off_pinned[1] != S) is_ragged = true;
    }
    const int32_t M_eff = h_b_tok_off_pinned[B];
    const int32_t M_pad = is_ragged ? std::min<int32_t>(kMaxBatchVerM, (M_eff + 3) & ~3) : M_eff;
    for (int32_t m = M_eff; m < M_pad; ++m) {
      h_step_toks_pinned[m] = -1;
      h_b_tok_bi_pinned[m] = -1;
      h_b_tok_s_pinned[m] = 0;
    }

    const auto tple0 = std::chrono::steady_clock::now();
    const uint64_t ple_h0 = ple_nvme.cache_hits, ple_m0 = ple_nvme.cache_misses;
    if (cfg.ple_layer_id >= 0) {
      if (batch_tree_alt_start > 0 && B == 1) {
        auto& sh0 = slot_tok_hists[static_cast<size_t>(slot_ids[0])];
        // Shared prefix 0..batch_tree_alt_parent (tap+1 tokens), then snapshot alt_hist before main tail
        const int32_t n_pre_ple = batch_tree_alt_parent + 1;
        lookup_ple_batch_hist(h_step_toks_pinned, n_pre_ple, sh0, h_ple_emb_pinned);
        const size_t keep_n = std::min<size_t>(sh0.size(), static_cast<size_t>(cfg.ple_ngram_size + 2));
        std::vector<int32_t> alt_hist(sh0.end() - static_cast<ptrdiff_t>(keep_n), sh0.end());
        if (batch_tree_alt_start > n_pre_ple) {
          lookup_ple_batch_hist(h_step_toks_pinned + n_pre_ple, batch_tree_alt_start - n_pre_ple, sh0,
                                h_ple_emb_pinned + static_cast<size_t>(n_pre_ple) * ple_dim);
        }
        lookup_ple_batch_hist(h_step_toks_pinned + batch_tree_alt_start, batch_tree_alt_k, alt_hist,
                              h_ple_emb_pinned + static_cast<size_t>(batch_tree_alt_start) * ple_dim);
        if (M_pad > M_eff) {
          memset(h_ple_emb_pinned + static_cast<size_t>(M_eff) * ple_dim, 0,
                 static_cast<size_t>(M_pad - M_eff) * ple_dim * sizeof(float));
        }
      } else if (is_ragged) {
        lookup_ple_batch_slots_ragged(B, h_b_tok_off_pinned, slot_ids, h_step_toks_pinned, h_ple_emb_pinned);
        if (M_pad > M_eff) {
          memset(h_ple_emb_pinned + static_cast<size_t>(M_eff) * ple_dim, 0,
                 static_cast<size_t>(M_pad - M_eff) * ple_dim * sizeof(float));
        }
      } else {
        lookup_ple_batch_slots(B, S, slot_ids, h_step_toks_pinned, h_ple_emb_pinned);
      }
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(M_pad) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    const auto tple1 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (is_ragged) {
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned, static_cast<size_t>(B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned, static_cast<size_t>(M_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned, static_cast<size_t>(M_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    if (use_async_gram) {
      for (int32_t b = 0; b < B; ++b) {
        h_gm_slot_ids[b]    = slot_ids[b];
        h_gm_row_offsets[b] = h_b_tok_off_pinned[b];
        h_gm_row_counts[b]  = slot_k[b] + 1;
      }
      CUDA_CHECK(cudaMemcpyAsync(d_gm_slot_ids, h_gm_slot_ids, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_gm_row_offsets, h_gm_row_offsets, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_gm_row_counts, h_gm_row_counts, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      neutr_grammar::k_neutr_grammar_publish_batch<<<static_cast<unsigned>(B), 64, 0, stream>>>(
          gm_rt.arena_dev_ptr(), B, d_gm_slot_ids,
          gm_rt.d_slot_active, gm_rt.d_slot_gen,
          d_gm_row_offsets, d_gm_row_counts,
          d_step_toks, nullptr, nullptr,
          gm_rt.d_slot_commit_seq, gm_rt.d_slot_emitted_count, gm_rt.d_slot_emitted_toks);
      neutr_grammar::k_neutr_grammar_publish_release<<<1, 32, 0, stream>>>(
          gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, B, M_eff, nullptr);
    }

    const bool do_spec_prof = (decode_profile_mode > 0 && decode_prof_spec_cnt[B] == 3);
    if (decode_profile_mode > 0) ++decode_prof_spec_cnt[B];
    const bool do_stage_prof = ((b8_profile_mode >= 2 && B == 8 && b8_prof_cnt >= 3 && b8_prof_cnt <= 5) || do_spec_prof);
    const bool want_mtp_rin = (!df2_ready) && has_mtp;
    if (loop_pack.loaded && (batch_T >= 2 || hv_capture_t1_active)) {
      const int32_t need_lp_m = is_ragged ? M_pad : M_eff;
      if (need_lp_m > loop_pack.scratch_cap_m) {
        bool lp_realloc = false;
        loop_pack.ensure_scratch_cap(need_lp_m, stream, &lp_realloc);
        if (lp_realloc) destroy_loop_graphs();
      }
    }
    bool any_fast_topk = false;
    bool any_gram = false;
    bool any_think_mask = false;
    if (use_spec_ex) {
      for (int32_t b = 0; b < B; ++b) {
        if (eff_params[b].accept_top_k > 1) any_fast_topk = true;
        if (eff_params[b].grammar_row_base >= 0) any_gram = true;
        if (eff_params[b].think_mask_flags != 0 || eff_params[b].ban_tok_id >= 0) any_think_mask = true;
        const int32_t m0 = h_b_tok_off_pinned[b];
        const int32_t kb = slot_k[b];
        for (int32_t j = 0; j < kb; ++j) {
          const int32_t mr = m0 + j;
          h_ver_row_draft_tok[mr] = slot_drafts[b][j];
          const bool row_is_dirac = slot_used_suffix[b] || (df2_ready && j >= slot_df2_k[b]);
          if (any_sampled && !row_is_dirac) {
            if (df2_ready) {
              const size_t q_off = static_cast<size_t>(b) * kDf2MaxBlock + static_cast<size_t>(j);
              h_ver_row_draft_q[mr] = df2_draft_q[q_off];
              memcpy(h_ver_row_q_ids + static_cast<size_t>(mr) * kSpecMaxQSupport,
                     df2_q_ids + q_off * kDf2MaxTopK, kSpecMaxQSupport * sizeof(int32_t));
              memcpy(h_ver_row_q_probs + static_cast<size_t>(mr) * kSpecMaxQSupport,
                     df2_q_probs + q_off * kDf2MaxTopK, kSpecMaxQSupport * sizeof(float));
            } else {
              const size_t q_off = static_cast<size_t>(j * B + b);
              h_ver_row_draft_q[mr] = h_mtp_draft_q_pinned[q_off];
              int32_t* dst_ids = h_ver_row_q_ids + static_cast<size_t>(mr) * kSpecMaxQSupport;
              float*   dst_prs = h_ver_row_q_probs + static_cast<size_t>(mr) * kSpecMaxQSupport;
              memcpy(dst_ids, h_mtp_q_ids_pinned + q_off * 16, 16 * sizeof(int32_t));
              memcpy(dst_prs, h_mtp_q_probs_pinned + q_off * 16, 16 * sizeof(float));
              for (int qi = 16; qi < kSpecMaxQSupport; ++qi) {
                dst_ids[qi] = -1;
                dst_prs[qi] = 0.0f;
              }
            }
          } else {
            h_ver_row_draft_q[mr] = 1.0f;
            if (any_sampled) {
              int32_t* dst_ids = h_ver_row_q_ids + static_cast<size_t>(mr) * kSpecMaxQSupport;
              float*   dst_prs = h_ver_row_q_probs + static_cast<size_t>(mr) * kSpecMaxQSupport;
              for (int qi = 0; qi < kSpecMaxQSupport; ++qi) {
                dst_ids[qi] = (qi == 0) ? slot_drafts[b][j] : -1;
                dst_prs[qi] = (qi == 0) ? 1.0f : 0.0f;
              }
            }
          }
        }
        h_ver_row_draft_tok[m0 + kb] = -1;
        h_ver_row_draft_q[m0 + kb] = 1.0f;
        if (b == 0 && batch_tree_alt_start > 0) {
          for (int32_t j = 0; j < batch_tree_alt_k; ++j) {
            const int32_t mr = batch_tree_alt_start + j;
            h_ver_row_draft_tok[mr] = (j + 1 < batch_tree_alt_k) ? batch_tree_alt_toks[j + 1] : -1;
            h_ver_row_draft_q[mr] = 1.0f;
          }
        }
      }
      for (int32_t m = M_eff; m < M_pad; ++m) {
        h_ver_row_draft_tok[m] = -1;
        h_ver_row_draft_q[m] = 1.0f;
      }
      CUDA_CHECK(cudaMemcpyAsync(d_ver_row_draft_tok, h_ver_row_draft_tok, static_cast<size_t>(M_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_ver_row_draft_q, h_ver_row_draft_q, static_cast<size_t>(M_eff) * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (any_sampled) {
        CUDA_CHECK(cudaMemcpyAsync(d_ver_row_q_ids, h_ver_row_q_ids, static_cast<size_t>(M_eff) * kSpecMaxQSupport * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ver_row_q_probs, h_ver_row_q_probs, static_cast<size_t>(M_eff) * kSpecMaxQSupport * sizeof(float), cudaMemcpyHostToDevice, stream));
      }
    }

    const int32_t M_ver = is_ragged ? M_pad : M_eff;
#ifndef STRATA_HIP_AMD
    const bool no_fused_lm = strata_fused_lm_disabled();
    static const bool no_fused_bf16_hc_lm = []() { const char* ev = getenv("STRATA_NO_FUSED_BF16_HC"); return (ev && atoi(ev) != 0); }();
    const bool head_can_fused_h =
        (all_mixed_nvfp4 && !v125_hc_s8_mma && (cfg.hidden & 15) == 0 && cfg.hc_count <= 4 &&
         ((hc_head_down.qtype == GGML_Q8_P && hc_head_up.qtype == GGML_Q8_P) ||
          (hc_head_down.qtype == GGML_FP8_MMA && hc_head_up.qtype == GGML_FP8_HC_UP) ||
          (!no_fused_bf16_hc_lm && hc_head_down.qtype == GGML_BF16 && hc_head_up.qtype == GGML_BF16 &&
           hc_head_down.row_bytes == hc_head_down.cols * 2 && hc_head_up.row_bytes == hc_head_up.cols * 2 &&
           (hc_head_down.cols % 128 == 0) && (hc_head_up.cols % 64 == 0))));
    const bool allow_m1_3_fused = (fused_lm_m1_enabled() && M_ver >= 1 && M_ver <= 3);
    const bool lm_fused_geom_ok =
        (!no_fused_lm && (head_can_fused_h || allow_m1_3_fused) &&
         lm_head.qtype == GGML_NVFP4 && lm_head.cols == cfg.hidden && (lm_head.cols & 63) == 0 &&
         (lm_head.p6_dense_active ? ((lm_head.cols & 255) == 0) : ((lm_head.row_bytes & 15) == 0)) &&
         d_hc_gate != nullptr && d_flm_val != nullptr &&
         M_ver >= (fused_lm_m1_enabled() ? 1 : 4) && M_ver <= kDf2MaxBatchM &&
         !(has_blackwell_fp4_tc && M_ver >= dense_nvfp4_mma_min_m));
    const bool hd_lenient_on =
        (!use_async_gram && hd_spec_rt.cfg.is_lenient_active() && use_spec_ex && !any_sampled && !any_fast_topk && !any_gram &&
         hd_spec_rt.d_ver_log_z != nullptr && hd_spec_rt.d_ver_draft_l != nullptr &&
         d_ver_p1_max_l != nullptr && d_ver_p1_argmax != nullptr &&
         M_ver <= hd_spec_rt.max_ver_m);
    const bool hd_short_direct =
        (!use_async_gram && use_spec_ex && !any_sampled && !any_fast_topk &&
         target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
         M_ver <= target_lm_shortlist.max_M &&
         hd_spec_rt.d_ver_log_z != nullptr && hd_spec_rt.d_ver_draft_l != nullptr &&
         d_ver_p1_max_l != nullptr && d_ver_p1_argmax != nullptr &&
         M_ver <= hd_spec_rt.max_ver_m &&
         !any_gram && grammar_bitmap_cap == 0);
    const bool can_fused_greedy =
        (!use_async_gram && !hd_lenient_on && lm_fused_geom_ok && use_spec_ex && !any_sampled && !any_fast_topk && !any_gram &&
         !(target_lm_shortlist.active && any_think_mask));
    const bool can_fused_plain  = (!use_async_gram && lm_fused_geom_ok && !use_spec_ex);
#else
    const bool hd_lenient_on =
        (!use_async_gram && hd_spec_rt.cfg.is_lenient_active() && use_spec_ex && !any_sampled && !any_fast_topk && !any_gram &&
         hd_spec_rt.d_ver_log_z != nullptr && hd_spec_rt.d_ver_draft_l != nullptr &&
         d_ver_p1_max_l != nullptr && d_ver_p1_argmax != nullptr &&
         M_ver <= hd_spec_rt.max_ver_m);
    const bool hd_short_direct =
        (!use_async_gram && !cfg.use_cuda_graph && use_spec_ex && !any_sampled && !any_fast_topk &&
         target_lm_shortlist.active && lm_head_target_short.ptr != nullptr &&
         M_ver <= target_lm_shortlist.max_M &&
         hd_spec_rt.d_ver_log_z != nullptr && hd_spec_rt.d_ver_draft_l != nullptr &&
         d_ver_p1_max_l != nullptr && d_ver_p1_argmax != nullptr &&
         M_ver <= hd_spec_rt.max_ver_m &&
         !any_gram && grammar_bitmap_cap == 0);
    const bool no_fused_lm = strata_fused_lm_disabled();
    const bool lm_fused_geom_ok =
        (!no_fused_lm && lm_head.qtype == GGML_NVFP4 && (lm_head.cols & 127) == 0 && (lm_head.row_bytes & 15) == 0 &&
         d_fp16_x != nullptr && d_flm_val != nullptr && M_ver >= 1 && M_ver <= 8);
    const bool can_fused_greedy =
        (!use_async_gram && !hd_lenient_on && lm_fused_geom_ok && use_spec_ex && !any_sampled && !any_fast_topk && !any_gram &&
         !(target_lm_shortlist.active && any_think_mask));
    const bool can_fused_plain  = (!use_async_gram && lm_fused_geom_ok && !use_spec_ex);
#endif
    const int32_t ver_lm_mode = use_async_gram ? 4 : (hd_short_direct ? 7 : (can_fused_greedy ? 5 : (can_fused_plain ? 6 : (use_spec_ex ? 4 : 0))));
    const int32_t ver_half_mode = (hv_capture_t1_active && B == 1 && batch_T == 1 && loop_pack.loaded) ? 1 : 0;

    // [M9-1A] Pin B=1 slot GDN recurrent state S in 18 MiB persisting L2 BEFORE graph launch; reset for B>=2!
    if (B == 1 && M_ver <= 16 && d_b_gdn_S != nullptr && slot_ids && slot_ids[0] >= 0 && slot_ids[0] < batch_pool_cap) {
      const size_t gdn_s_seq = static_cast<size_t>(cfg.n_linear) * cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim;
      l2_pin.pin_gdn_state(stream, d_b_gdn_S + static_cast<size_t>(slot_ids[0]) * gdn_s_seq, gdn_s_seq * sizeof(__nv_bfloat16));
    } else {
      l2_pin.pin_default(stream);
    }

    bool used_loop_cond_graph = false;
    if (do_stage_prof) {
      b8_prof_force_step = true;
      if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, 0, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
      else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
      b8_prof_force_step = false;
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               (!hyperloop_cfg.enabled || df2_ready) &&
               !loop_pack.adaptive_halt_active(batch_T)) {
      // Unified graph cache key covering (batch_tree_alt_parent, ver_lm_mode, is_ragged, ver_half_mode, batch_T[1..8], B, batch_tree_alt_start, M_ver/S)
      const uint64_t rkey = (static_cast<uint64_t>(batch_tree_alt_parent & 0xF) << 33) |
                            (static_cast<uint64_t>(ver_lm_mode & 0x7) << 29) |
                            (static_cast<uint64_t>(is_ragged ? 0u : 1u) << 28) |
                            (static_cast<uint64_t>(ver_half_mode & 0x1) << 27) |
                            (static_cast<uint64_t>(std::max<int32_t>(0, batch_T - 1) & 0x7) << 24) |
                            (static_cast<uint64_t>(B & 0xFF) << 16) |
                            (static_cast<uint64_t>(batch_tree_alt_start & 0xF) << 12) |
                            static_cast<uint64_t>(M_ver & 0xFFF);
      auto it = batch_ver_ragged_graphs.find(rkey);
      if (it == batch_ver_ragged_graphs.end()) {
        cudaGraph_t rg = nullptr;
        cudaGraphExec_t re = nullptr;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040)
        cudaError_t cap_err = cudaStreamSynchronize(stream);
        if (cap_err == cudaSuccess) cap_err = cudaGraphCreate(&rg, 0);
        if (cap_err == cudaSuccess) {
          HdShortFbGraphGuard fb_guard(*this, rg);
          CudaCaptureScopeGuard cap_guard(stream);
          cap_err = cudaStreamBeginCaptureToGraph(stream, rg, nullptr, nullptr, 0, cudaStreamCaptureModeRelaxed);
          if (cap_err == cudaSuccess) {
            cap_guard.active = true;
            if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, batch_tree_alt_raw, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
            else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, batch_tree_alt_raw, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
            cudaGraph_t cap_rg = nullptr;
            cap_err = cudaStreamEndCapture(stream, &cap_rg);
            cap_guard.active = false;
            if (detail_cap::capture_err_tls() != cudaSuccess) cap_err = detail_cap::capture_err_tls();
          }
        }
        if (cap_err == cudaSuccess && rg != nullptr) {
          cap_err = instantiate_and_release_graph(&re, &rg);
        }
        if (cap_err != cudaSuccess || re == nullptr) {
          fprintf(stderr,
                  "[qwen:graph-cap] WARNING: batch_ver_ragged graph capture failed (rkey=0x%llx): %s (falling back to eager)\n",
                  static_cast<unsigned long long>(rkey), cudaGetErrorString(cap_err));
          if (re != nullptr) { cudaGraphExecDestroy(re); re = nullptr; }
          if (rg != nullptr) { cudaGraphDestroy(rg); rg = nullptr; }
          (void)cudaGetLastError();
        }
#else
        (void)try_capture_and_instantiate_graph(stream, &rg, &re, "batch_ver_ragged", [&]() {
          if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, batch_tree_alt_raw, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
          else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, batch_tree_alt_raw, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
        });
#endif
        it = batch_ver_ragged_graphs.emplace(rkey, std::make_pair(rg, re)).first;
      }
      if (it->second.second != nullptr) {
        CUDA_CHECK(cudaGraphLaunch(it->second.second, stream));
      } else {
        if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, batch_tree_alt_raw, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
        else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, batch_tree_alt_raw, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
      }
    } else if (cfg.exec_mode == 0 && cfg.use_cuda_graph && ep_graph_safe() &&
               !hyperloop_cfg.enabled &&
               ver_half_mode == 0 && loop_pack.adaptive_halt_active(batch_T)) {
      const uint32_t ver_flags =
          (static_cast<uint32_t>(B & 0xFF)) |
          (static_cast<uint32_t>(S & 0x1F) << 8) |
          (static_cast<uint32_t>(is_ragged ? 1u : 0u) << 13) |
          (static_cast<uint32_t>(ver_lm_mode & 0x7) << 14) |
          (static_cast<uint32_t>(want_mtp_rin ? 1u : 0u) << 17) |
          (static_cast<uint32_t>(batch_tree_alt_start & 0xF) << 18) |
          (static_cast<uint32_t>(batch_tree_alt_parent & 0xF) << 22);
      used_loop_cond_graph = try_launch_loop_cond_halt_graph(
          strata::LOOP_COND_KIND_BATCH_VERIFY, batch_T, M_ver, ver_flags,
          ver_lm_mode, true, want_mtp_rin, true,
          is_ragged ? 0 : S, batch_tree_alt_raw,
          is_ragged ? B : 0, batch_T, []() {});
      if (!used_loop_cond_graph) {
        if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, batch_tree_alt_raw, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
        else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, batch_tree_alt_raw, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
      }
    } else {
      if (is_ragged) enqueue_cuda_forward_batch(M_pad, ver_lm_mode, true, want_mtp_rin, true, 0, batch_tree_alt_raw, false, B, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
      else           enqueue_cuda_forward_batch(M_eff, ver_lm_mode, true, want_mtp_rin, true, S, batch_tree_alt_raw, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, batch_T, nullptr, ver_half_mode);
    }

    uint32_t h_gm_fc = 0u;
    if (use_spec_ex) {
      if (use_async_gram) {
        neutr_grammar::k_neutr_grammar_wait_ready<<<1, 32, 0, stream>>>(
            gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, gm_rt.d_fail_closed, d_gm_step_force_stop,
            gm_rt.wall_clock_khz);
        neutr_grammar::k_neutr_grammar_apply_compact_masks_f32<<<dim3(static_cast<unsigned>((cfg.vocab + 255) / 256), static_cast<unsigned>(M_eff)), 256, 0, stream>>>(
            d_logits, cfg.vocab, cfg.vocab, 0,
            gm_rt.arena_dev_ptr(), gm_rt.d_cur_epoch, gm_rt.d_fail_closed, -1.0e30f, d_gm_step_force_stop);
      }
      const bool want_blk_export = ((block_verify_enabled || exp_race_spec_enabled()) && any_sampled &&
                                    d_ver_p_ids != nullptr && d_ver_p_probs != nullptr && d_ver_p_nkeep != nullptr);
      if (ver_lm_mode != 5 && (ver_lm_mode != 7 || hd_lenient_on)) {
#ifdef STRATA_GPU
        if (hd_lenient_on) {
          if (ver_lm_mode != 7) {
            strata::hyperdrive::launch_hd_verify_pass1<SlotSpecParams>(
                d_logits, cfg.vocab, M_eff, S,
                is_ragged ? d_b_tok_bi : nullptr, is_ragged ? d_b_tok_s : nullptr,
                d_slot_spec_params, d_grammar_bitmaps, grammar_bitmap_words, grammar_bitmap_cap,
                d_ver_row_draft_tok,
                d_flm_val, d_flm_idx, d_flm_val2, d_flm_ne_val, d_flm_ne_idx,
                d_ver_p1_max_l, d_ver_p1_argmax, hd_spec_rt.d_ver_log_z,
                d_ver_noeos_tok, hd_spec_rt.d_ver_draft_l,
                d_ver_corr_tok, d_ver_accepted, hd_spec_rt.cfg, stream);
          }
          k_hd_nondevloop_streak_accept<<<static_cast<unsigned>((B + 63) / 64), 64, 0, stream>>>(
              B, S, is_ragged ? d_b_tok_off : nullptr, d_b_slot_ids,
              d_ver_row_draft_tok, d_ver_p1_max_l, d_ver_p1_argmax,
              hd_spec_rt.d_ver_log_z, hd_spec_rt.d_ver_draft_l,
              batch_tree_alt_start, batch_tree_alt_k, batch_tree_alt_toks[0],
              hd_spec_rt.cfg, hd_spec_rt.d_streak, hd_spec_rt.d_tel, d_ver_accepted);
        } else
#endif
        {
        const uint32_t* eff_gram_bm = use_async_gram ? nullptr : d_grammar_bitmaps;
        const int32_t   eff_gram_w  = use_async_gram ? 0 : grammar_bitmap_words;
        const int32_t   eff_gram_c  = use_async_gram ? 0 : grammar_bitmap_cap;
        const bool use_splitv_p1 = (M_eff <= 64 && d_flm_val != nullptr && d_ver_p1_max_l != nullptr);
        const bool use_splitv_p2 = (use_splitv_p1 && any_sampled && splitv_pass2_enabled() && has_splitv_p2_bufs());
        if (use_splitv_p1) {
          k_spec_verify_pass1_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(M_eff)), 256, 0, stream>>>(
              d_logits, cfg.vocab, M_eff, S,
              is_ragged ? d_b_tok_bi : nullptr, is_ragged ? d_b_tok_s : nullptr,
              d_slot_spec_params, eff_gram_bm, eff_gram_w, eff_gram_c,
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx);
          k_spec_verify_pass1_reduce<<<static_cast<unsigned>(M_eff), 32, 0, stream>>>(
              d_flm_val, d_flm_idx, d_flm_ne_val, d_flm_ne_idx, M_eff,
              d_ver_p1_max_l, d_ver_p1_argmax, d_ver_p1_noeos,
              use_splitv_p2 ? d_ver_p2_filt_cnt : nullptr);
          if (use_splitv_p2) {
            k_spec_verify_pass2_splitv<<<dim3(kSpecSplitV, static_cast<unsigned>(M_eff)), 256, 0, stream>>>(
                d_logits, cfg.vocab, M_eff, S,
                is_ragged ? d_b_tok_bi : nullptr, is_ragged ? d_b_tok_s : nullptr,
                d_slot_spec_params, eff_gram_bm, eff_gram_w, eff_gram_c,
                d_ver_p1_max_l,
                d_ver_p2_part_z, d_ver_p2_filt_cnt, d_ver_p2_filt_l, d_ver_p2_filt_i);
          }
        }
        k_spec_verify_logits_batch<<<M_eff, 256, 0, stream>>>(
            d_logits, cfg.vocab, M_eff, S,
            is_ragged ? d_b_tok_bi : nullptr, is_ragged ? d_b_tok_s : nullptr,
            d_slot_spec_params, d_ver_row_draft_tok, d_ver_row_draft_q,
            any_sampled ? d_ver_row_q_ids : nullptr, any_sampled ? d_ver_row_q_probs : nullptr,
            d_ver_accepted, d_ver_corr_tok,
            want_blk_export ? d_ver_p_ids : nullptr,
            want_blk_export ? d_ver_p_probs : nullptr,
            want_blk_export ? d_ver_p_nkeep : nullptr,
            d_ver_noeos_tok,
            eff_gram_bm, eff_gram_w, eff_gram_c,
            use_splitv_p1 ? d_ver_p1_max_l : nullptr,
            use_splitv_p1 ? d_ver_p1_argmax : nullptr,
            use_splitv_p1 ? d_ver_p1_noeos : nullptr,
            use_splitv_p2 ? d_ver_p2_part_z : nullptr,
            use_splitv_p2 ? d_ver_p2_filt_cnt : nullptr,
            use_splitv_p2 ? d_ver_p2_filt_l : nullptr,
            use_splitv_p2 ? d_ver_p2_filt_i : nullptr);
        }
      }
      if (use_async_gram) {
        CUDA_CHECK(cudaMemcpyAsync(&h_gm_fc, gm_rt.d_fail_closed, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(h_ver_accepted, d_ver_accepted, static_cast<size_t>(M_eff) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_ver_corr_tok, d_ver_corr_tok, static_cast<size_t>(M_eff) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      if (d_ver_noeos_tok != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(h_ver_noeos_tok, d_ver_noeos_tok, static_cast<size_t>(M_eff) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      }
      if (want_blk_export) {
        CUDA_CHECK(cudaMemcpyAsync(h_ver_p_ids, d_ver_p_ids, static_cast<size_t>(M_eff) * 128 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ver_p_probs, d_ver_p_probs, static_cast<size_t>(M_eff) * 128 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ver_p_nkeep, d_ver_p_nkeep, static_cast<size_t>(M_eff) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      }
    } else {
      CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, static_cast<size_t>(M_eff) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    // [Track D Item #4 + NEW-P1-2] Zero-extra-sync QSA attention Lock/Mirror score slice gated on exact want_batch_qsa_layer preconditions!
    int32_t mon_spec_n_blks[kMaxBatchSlots]{};
    const bool has_b_qsa_blk_spec = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);
    const int32_t m_fwd_spec = is_ragged ? M_pad : M_eff;
    const bool sample_qsa_mon_spec =
        (hyperloop_attn_mon_cfg.enabled && hyperloop_cfg.enabled && h_qsa_mon_u16 != nullptr &&
         qsa_enabled && qsa_loaded && batch_qsa_enabled && qsa_n_full > 0 &&
         d_b_qsa_raw_k != nullptr && has_b_qsa_blk_spec &&
         (use_batch_nvfp4_kv || use_batch_fp8_kv || use_batch_fp16_kv) &&
         d_qsa_scores_u != nullptr && B <= kMaxBatchSlots &&
         m_fwd_spec <= qsa_score_tile_m && ver_half_mode == 0);
    if (sample_qsa_mon_spec) {
      const int32_t max_blks = std::max<int32_t>(1, cfg.max_context >> 2);
      for (int32_t b = 0; b < B; ++b) {
        const int32_t row_b = h_b_tok_off_pinned[b];
        const int32_t nb = std::min<int32_t>(max_blks, (positions[b] + 1) >> 2);
        if (nb > kQsaTopkBlks && row_b >= 0 && row_b < qsa_score_tile_m) {
          const int32_t n_mon = std::min<int32_t>(nb, strata::coherence::kMaxMonitorBlocks);
          const int32_t b_start = nb - n_mon;
          mon_spec_n_blks[b] = n_mon;
          CUDA_CHECK(cudaMemcpyAsync(
              h_qsa_mon_u16 + static_cast<size_t>(b) * static_cast<size_t>(strata::coherence::kMaxMonitorBlocks),
              d_qsa_scores_u + static_cast<size_t>(row_b) * static_cast<size_t>(max_blks) + static_cast<size_t>(b_start),
              static_cast<size_t>(n_mon) * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
      }
    }
    if (ple_io_nvme) ple_nvme.keepalive_arm();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (ple_io_nvme) ple_nvme.keepalive_disarm();
    if (hyperloop_attn_mon_cfg.enabled) {
      for (int32_t b = 0; b < B; ++b) {
        const int32_t n_mon = sample_qsa_mon_spec ? mon_spec_n_blks[b] : 0;
        if (n_mon >= 2) {
          float mon_f32[strata::coherence::kMaxMonitorBlocks]{};
          const uint16_t* src_u16 =
              h_qsa_mon_u16 + static_cast<size_t>(b) * static_cast<size_t>(strata::coherence::kMaxMonitorBlocks);
          for (int32_t k = 0; k < n_mon; ++k) mon_f32[k] = qsa_u16_to_f32_host(src_u16[k]);
          (void)update_slot_attn_monitor(slot_ids[b], mon_f32, n_mon);
        } else {
          set_slot_attn_escalate(slot_ids[b], false);
        }
      }
    }
    const auto tver1 = std::chrono::steady_clock::now();
    if (b8_profile_mode > 0 && B == 8) {
      if (b8_prof_cnt < 25) {
        const double ple_ms = std::chrono::duration<double, std::milli>(tple1 - tple0).count();
        const double gpu_ms = std::chrono::duration<double, std::milli>(tver1 - tple1).count();
        fprintf(stderr, " | ple=%.2fms(h=%llu,m=%llu) | gpu_ver=%.2fms | Meff=%d Mpad=%d\n",
                ple_ms,
                static_cast<unsigned long long>(ple_nvme.cache_hits - ple_h0),
                static_cast<unsigned long long>(ple_nvme.cache_misses - ple_m0),
                gpu_ms, M_eff, M_pad);
      }
      ++b8_prof_cnt;
    }
    batch_async_tail_pending = false;

    if (use_async_gram && h_gm_fc != 0u) {
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        if (static_cast<size_t>(sid) < slot_tok_hists.size()) {
          slot_tok_hists[static_cast<size_t>(sid)].resize(pre_hist_len[b]);
        }
        out_counts[b] = 0;
      }
      return -13;
    }

    // --- Step 3: Exact / Sampled / Fast per-slot prefix acceptance + selective in-kernel rollback! ---
    bool any_reject = false;
    bool tree_alt_won = false;
    int32_t catchup_cnt = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t m0 = h_b_tok_off_pinned[b];
      const int32_t kb = slot_k[b];
      const int32_t sb = kb + 1;
      int32_t m_acc = 1;
      if (use_spec_ex) {
        // Exact SplitMix64 Exponential-Race Verification (T > 0, accept_soft <= 0):
        // Deterministic per-(seed, abs_pos) competing-exponentials draw preserves exact target
        // marginal probabilities (0.000000 KL) and keeps speculative drafting lossless at T > 0.
        const bool use_exp_race =
            (exp_race_spec_enabled() && any_sampled &&
             eff_params[b].temp > 0.0f && eff_params[b].accept_soft <= 0.0f &&
             h_ver_p_ids != nullptr && h_ver_p_probs != nullptr && h_ver_p_nkeep != nullptr);
        if (use_exp_race) {
          uint64_t req_seed = 0ULL;
          if (sid >= 0 && sid < kMaxBatchSlots) {
            if (slot_exp_race_seed[sid] == 0ULL) {
              const uint64_t raw_seed = (eff_params[b].rng_seed != 0ULL)
                  ? eff_params[b].rng_seed
                  : (0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(sid + 1));
              uint64_t mixed = neutr_spec::splitmix64_mix(raw_seed ^ 0x517cc1b727220a95ULL);
              if (mixed == 0ULL) mixed = 0x517cc1b727220a95ULL;
              slot_exp_race_seed[sid] = mixed;
            }
            req_seed = slot_exp_race_seed[sid];
          } else {
            req_seed = neutr_spec::splitmix64_mix(
                (eff_params[b].rng_seed ? eff_params[b].rng_seed : 0x9e3779b97f4a7c15ULL) ^ 0x517cc1b727220a95ULL);
          }
          auto draw_row_exp_race = [&](int32_t mr, int64_t abs_pos, bool& used_er) -> int32_t {
            const int32_t nk = h_ver_p_nkeep[mr];
            if (nk > 0) {
              const int32_t* pids = h_ver_p_ids + static_cast<size_t>(mr) * 128;
              const float*   pprs = h_ver_p_probs + static_cast<size_t>(mr) * 128;
              const auto er = neutr_spec::exp_race_draw(
                  pids, pprs, static_cast<size_t>(nk), req_seed, static_cast<uint64_t>(abs_pos));
              if (er.token_id >= 0) {
                used_er = true;
                return er.token_id;
              }
            }
            used_er = false;
            return h_ver_corr_tok[mr];
          };
          for (int32_t j = 0; j < kb; ++j) {
            bool er_ok = false;
            const int32_t drawn = draw_row_exp_race(m0 + j, static_cast<int64_t>(positions[b]) + j, er_ok);
            if (er_ok) {
              if (drawn == slot_drafts[b][j]) {
                out_emitted[b * out_stride + j] = drawn;
                m_acc = j + 2;
              } else {
                out_emitted[b * out_stride + j] = drawn;
                break;
              }
            } else {
              if (h_ver_accepted[m0 + j] != 0) {
                out_emitted[b * out_stride + j] = slot_drafts[b][j];
                m_acc = j + 2;
              } else {
                out_emitted[b * out_stride + j] = h_ver_corr_tok[m0 + j];
                break;
              }
            }
          }
          if (m_acc == kb + 1) {
            bool er_ok = false;
            out_emitted[b * out_stride + kb] = draw_row_exp_race(
                m0 + kb, static_cast<int64_t>(positions[b]) + kb, er_ok);
          } else if (b == 0 && batch_tree_alt_start > 0 && m_acc == (batch_tree_alt_parent + 1) &&
                     out_emitted[batch_tree_alt_parent] == batch_tree_alt_toks[0]) {
            tree_alt_won = true;
            const int32_t ap = batch_tree_alt_parent;
            m_acc = ap + 2;
            bool er_ok0 = false;
            const int32_t d0 = draw_row_exp_race(
                batch_tree_alt_start, static_cast<int64_t>(positions[b]) + ap + 1, er_ok0);
            out_emitted[ap + 1] = d0;
            if (batch_tree_alt_k >= 2 &&
                ((er_ok0 && d0 == batch_tree_alt_toks[1]) || (!er_ok0 && h_ver_accepted[batch_tree_alt_start] != 0))) {
              out_emitted[ap + 1] = batch_tree_alt_toks[1];
              bool er_ok1 = false;
              out_emitted[ap + 2] = draw_row_exp_race(
                  batch_tree_alt_start + 1, static_cast<int64_t>(positions[b]) + ap + 2, er_ok1);
              m_acc = ap + 3;
            }
          }
        } else {
        // V14.5/V14.6: Full-K Block Verification (Sun et al., ICLR 2025 Alg. 2):
        // - Exact (accept_soft <= 0): soft_boost = 1.0 (L1 < 1e-15 lossless!)
        // - Fast  (accept_soft >  0): soft_boost = exp(min(accept_soft, 0.45)) stacking Block Verify + soft relaxation!
        bool use_blk_ver =
            (block_verify_enabled && any_sampled && eff_params[b].temp > 0.0f &&
             kb >= 2 && kb <= kMaxVerifyM &&
             h_ver_p_ids != nullptr && h_ver_p_probs != nullptr && h_ver_p_nkeep != nullptr);
        if (use_blk_ver) {
          for (int32_t i = 0; i <= kb; ++i) {
            if (h_ver_p_nkeep[m0 + i] <= 0) { use_blk_ver = false; break; }
          }
        }
        if (use_blk_ver) {
          const double soft_boost = (eff_params[b].accept_soft > 0.0f)
              ? std::exp(static_cast<double>(std::min(eff_params[b].accept_soft, 0.45f)))
              : 1.0;
          double gamma[kMaxVerifyM + 1];
          gamma[0] = 1.0;
          for (int32_t i = 0; i < kb; ++i) {
            const int32_t mr = m0 + i;
            const int32_t nk = h_ver_p_nkeep[mr];
            const int32_t* pids = h_ver_p_ids + static_cast<size_t>(mr) * 128;
            const float*   pprs = h_ver_p_probs + static_cast<size_t>(mr) * 128;
            const int32_t dtok = slot_drafts[b][i];
            double pd = 0.0;
            for (int32_t k = 0; k < nk; ++k) {
              if (pids[k] == dtok) { pd = static_cast<double>(pprs[k]); break; }
            }
            const double qd = std::max(static_cast<double>(h_ver_row_draft_q[mr]), 1e-12);
            gamma[i + 1] = (pd > 0.0) ? std::min(1.0, gamma[i] * ((pd * soft_boost) / qd)) : 0.0;
          }
          auto lookup_q = [&](int32_t mr, int32_t tok_id) -> double {
            const int32_t* qids = h_ver_row_q_ids + static_cast<size_t>(mr) * kSpecMaxQSupport;
            const float*   qprs = h_ver_row_q_probs + static_cast<size_t>(mr) * kSpecMaxQSupport;
            for (int32_t qj = 0; qj < kSpecMaxQSupport; ++qj) {
              const int32_t qtok = qids[qj];
              if (qtok < 0) break;
              if (qtok == tok_id) return static_cast<double>(qprs[qj]);
            }
            return 0.0;
          };
          const double u_blk = w3_rand_u01_f64(eff_params[b].rng_seed, 99991ULL);
          const double u_tok = w3_rand_u01_f64(eff_params[b].rng_seed, 99992ULL);
          int32_t chosen_L = 0;
          double chosen_gamma = 1.0;
          if (u_blk < gamma[kb]) {
            chosen_L = kb;
            chosen_gamma = gamma[kb];
          } else {
            double rem = 1.0 - gamma[kb];
            double cum = gamma[kb];
            for (int32_t i = kb - 1; i >= 0; --i) {
              const int32_t mr = m0 + i;
              const int32_t nk = h_ver_p_nkeep[mr];
              const int32_t* pids = h_ver_p_ids + static_cast<size_t>(mr) * 128;
              const float*   pprs = h_ver_p_probs + static_cast<size_t>(mr) * 128;
              double sum_res = 0.0;
              for (int32_t k = 0; k < nk; ++k) {
                const double ri = gamma[i] * static_cast<double>(pprs[k]) - lookup_q(mr, pids[k]);
                if (ri > 0.0) sum_res += ri;
              }
              const double alive_i = gamma[i] - sum_res;
              const double denom = 1.0 - alive_i;
              const double stop_prob = (denom > 1e-15 && sum_res > 0.0 && rem > 0.0) ? (rem * (sum_res / denom)) : 0.0;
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
            out_emitted[b * out_stride + j] = slot_drafts[b][j];
          }
          const int32_t mr_c = m0 + chosen_L;
          const int32_t nk_c = h_ver_p_nkeep[mr_c];
          const int32_t* pids_c = h_ver_p_ids + static_cast<size_t>(mr_c) * 128;
          const float*   pprs_c = h_ver_p_probs + static_cast<size_t>(mr_c) * 128;
          int32_t samp_tok = (nk_c > 0) ? pids_c[0] : h_ver_corr_tok[mr_c];
          if (chosen_L == kb) {
            double cum_p = 0.0;
            if (nk_c > 0) samp_tok = pids_c[nk_c - 1];
            for (int32_t k = 0; k < nk_c; ++k) {
              cum_p += static_cast<double>(pprs_c[k]);
              if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
            }
          } else if (nk_c > 0) {
            double r_buf[128];
            double sum_r = 0.0;
            for (int32_t k = 0; k < nk_c; ++k) {
              const double ri = chosen_gamma * static_cast<double>(pprs_c[k]) - lookup_q(mr_c, pids_c[k]);
              r_buf[k] = (ri > 0.0) ? ri : 0.0;
              sum_r += r_buf[k];
            }
            if (sum_r > 1e-12) {
              const double thr = u_tok * sum_r;
              double cum_r = 0.0;
              int32_t last_pos_tok = pids_c[0];
              for (int32_t k = 0; k < nk_c; ++k) {
                if (r_buf[k] > 0.0) last_pos_tok = pids_c[k];
              }
              samp_tok = last_pos_tok;
              for (int32_t k = 0; k < nk_c; ++k) {
                if (r_buf[k] <= 0.0) continue;
                cum_r += r_buf[k];
                if (thr <= cum_r) { samp_tok = pids_c[k]; break; }
              }
            } else {
              double cum_p = 0.0;
              int32_t last_pos_tok = pids_c[0];
              for (int32_t k = 0; k < nk_c; ++k) {
                if (pprs_c[k] > 0.0f) last_pos_tok = pids_c[k];
              }
              samp_tok = last_pos_tok;
              for (int32_t k = 0; k < nk_c; ++k) {
                if (pprs_c[k] <= 0.0f) continue;
                cum_p += static_cast<double>(pprs_c[k]);
                if (u_tok <= cum_p) { samp_tok = pids_c[k]; break; }
              }
            }
          }
          out_emitted[b * out_stride + chosen_L] = samp_tok;
          m_acc = chosen_L + 1;
        } else {
          for (int32_t j = 0; j < kb; ++j) {
            if (h_ver_accepted[m0 + j] != 0) {
              out_emitted[b * out_stride + j] = slot_drafts[b][j];
              m_acc = j + 2;
            } else {
              out_emitted[b * out_stride + j] = h_ver_corr_tok[m0 + j];
              break;
            }
          }
          if (m_acc == kb + 1) {
            out_emitted[b * out_stride + kb] = h_ver_corr_tok[m0 + kb];
          } else if (b == 0 && batch_tree_alt_start > 0 && m_acc == (batch_tree_alt_parent + 1) &&
                     out_emitted[batch_tree_alt_parent] == batch_tree_alt_toks[0]) {
            // Lever #5 + Multi-Depth Adaptive-Parent StairCut: Alt branch WON at parent `ap`!
            tree_alt_won = true;
            const int32_t ap = batch_tree_alt_parent;
            m_acc = ap + 2;
            out_emitted[ap + 1] = h_ver_corr_tok[batch_tree_alt_start];
            if (batch_tree_alt_k >= 2 && h_ver_accepted[batch_tree_alt_start] != 0) {
              out_emitted[ap + 1] = batch_tree_alt_toks[1];
              out_emitted[ap + 2] = h_ver_corr_tok[batch_tree_alt_start + 1];
              m_acc = ap + 3;
            }
          }
        }
        }
        if (eff_params[b].think_mask_flags != 0) {
          // Ensure EOS (248044/248046) — and `</think>` (248069) when `ban_in_think` is armed —
          // is ALWAYS the final un-forwarded token (j == m_acc - 1) so KV/GDN rolls back cleanly
          // and host grammar enforcement activates strictly on `commitThinkClose` with zero prose leak!
          const bool stop_on_think_close = ((eff_params[b].think_mask_flags & (kMaskBitBanInThink | 16)) != 0);
          for (int32_t j = 0; j < m_acc; ++j) {
            const int32_t et = out_emitted[b * out_stride + j];
            if (et == 248044 || et == 248046 || (stop_on_think_close && et == kTokThinkClose)) {
              m_acc = j + 1;
              break;
            }
          }
          if (d_ver_noeos_tok != nullptr && m_acc >= 1) {
            const int32_t mr_last = (b == 0 && tree_alt_won && m_acc > (batch_tree_alt_parent + 1))
                ? (batch_tree_alt_start + (m_acc - (batch_tree_alt_parent + 2)))
                : (m0 + (m_acc - 1));
            int32_t alt = h_ver_noeos_tok[mr_last];
            if ((block_verify_enabled || exp_race_spec_enabled()) && any_sampled && h_ver_p_nkeep != nullptr &&
                eff_params[b].temp > 0.0f && h_ver_p_nkeep[mr_last] > 0) {
              const int32_t nk_l = h_ver_p_nkeep[mr_last];
              const int32_t* pids_l = h_ver_p_ids + static_cast<size_t>(mr_last) * 128;
              for (int32_t k = 0; k < nk_l; ++k) {
                if (pids_l[k] != 248044 && pids_l[k] != 248046) { alt = pids_l[k]; break; }
              }
            }
            h_last_spec_noeos[b] = alt;
          }
        }
      } else {
        const int32_t* preds = h_next_toks_pinned + m0;
        out_emitted[b * out_stride + 0] = preds[0];
        for (int32_t j = 0; j < kb; ++j) {
          if (preds[j] == slot_drafts[b][j]) {
            out_emitted[b * out_stride + j + 1] = preds[j + 1];
            m_acc = j + 2;
          } else {
            break;
          }
        }
      }
      out_counts[b] = m_acc;
      h_b_m_acc_pinned[b] = m_acc;
      if (hyperloop_cfg.enabled && kb > 0) {
        // [NEW-P1-3(c)] Refresh per-slot Hyper-Loop confidence EMA from verified draft acceptance ratio (0 extra syncs!).
        const int32_t sid_c = slot_ids[b];
        const float acc_frac = std::max<float>(0.05f, std::min<float>(0.99f,
            static_cast<float>(std::max<int32_t>(0, m_acc - 1)) / static_cast<float>(kb)));
        const float prev_p = (sid_c >= 0 && static_cast<size_t>(sid_c) < slot_last_top1_prob.size())
            ? slot_last_top1_prob[static_cast<size_t>(sid_c)] : 0.5f;
        const float new_p = 0.65f * prev_p + 0.35f * acc_frac;
        const float new_m = std::log(new_p / std::max<float>(1e-4f, 1.0f - new_p));
        update_slot_confidence(sid_c, new_p, std::max<float>(0.0f, new_m));
      }
      if (ver_half_mode == 1 && b == 0 && hv_cap_anchor_dst != nullptr && hv_cap_s0_dst != nullptr && m_acc > 0) {
        const size_t hc_dim_sz = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
        const size_t row_bytes = hc_dim_sz * sizeof(float);
        const int32_t n_cap = std::min<int32_t>(m_acc, 16 - hv_cap_row_off);
        if (n_cap > 0) {
          float* dst_a = hv_cap_anchor_dst + static_cast<size_t>(hv_cap_row_off) * hc_dim_sz;
          float* dst_s = hv_cap_s0_dst + static_cast<size_t>(hv_cap_row_off) * hc_dim_sz;
          if (tree_alt_won && batch_tree_alt_start > 0 && n_cap > (batch_tree_alt_parent + 1)) {
            const int32_t n_pre_c = batch_tree_alt_parent + 1;
            const int32_t n_alt_c = n_cap - n_pre_c;
            CUDA_CHECK(cudaMemcpyAsync(dst_a, loop_pack.d_anchor, static_cast<size_t>(n_pre_c) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_s, loop_pack.d_s_prev, static_cast<size_t>(n_pre_c) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            const size_t alt_off = static_cast<size_t>(batch_tree_alt_start) * hc_dim_sz;
            CUDA_CHECK(cudaMemcpyAsync(dst_a + static_cast<size_t>(n_pre_c) * hc_dim_sz, loop_pack.d_anchor + alt_off,
                                       static_cast<size_t>(n_alt_c) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_s + static_cast<size_t>(n_pre_c) * hc_dim_sz, loop_pack.d_s_prev + alt_off,
                                       static_cast<size_t>(n_alt_c) * row_bytes, cudaMemcpyDeviceToDevice, stream));
          } else {
            CUDA_CHECK(cudaMemcpyAsync(dst_a, loop_pack.d_anchor,
                                       static_cast<size_t>(n_cap) * row_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_s, loop_pack.d_s_prev,
                                       static_cast<size_t>(n_cap) * row_bytes, cudaMemcpyDeviceToDevice, stream));
          }
          // Wave 3C: Stash L0..core_end-1 GDN verify inputs + L1 PLE normc for zero-replay mismatch rollback
          if (hv_cap_ver_qkv_dst != nullptr && hv_cap_ver_qkv_act_dst != nullptr &&
              hv_cap_ver_beta_dst != nullptr && hv_cap_ver_alpha_dst != nullptr &&
              hv_cap_lin_n > 0 && d_b_ver_qkv != nullptr && d_b_ver_qkv_act != nullptr &&
              d_b_ver_beta != nullptr && d_b_ver_alpha != nullptr) {
            const int32_t conv_dim_hv = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
            const bool has_ple_hv = (cfg.ple_layer_id >= 0 && d_b_ver_ple_normc != nullptr && hv_cap_ver_ple_dst != nullptr);
            k_hv_stash_prefix_ver_rows<<<dim3(static_cast<unsigned>(hv_cap_lin_n + (has_ple_hv ? 1 : 0)),
                                              static_cast<unsigned>(n_cap)), 256, 0, stream>>>(
                d_b_ver_qkv, d_b_ver_qkv_act, d_b_ver_beta, d_b_ver_alpha,
                has_ple_hv ? d_b_ver_ple_normc : nullptr,
                hv_cap_ver_qkv_dst, hv_cap_ver_qkv_act_dst, hv_cap_ver_beta_dst, hv_cap_ver_alpha_dst,
                has_ple_hv ? hv_cap_ver_ple_dst : nullptr,
                hv_cap_lin_n, batch_ver_cap, 16,
                conv_dim_hv, cfg.gdn_value_heads, static_cast<int32_t>(hc_dim_sz),
                hv_cap_row_off, n_cap,
                (tree_alt_won && batch_tree_alt_start > 0) ? 1 : 0, batch_tree_alt_start, batch_tree_alt_parent);
          }
          if (d_flm_margin != nullptr) {
            if (ver_lm_mode != 5 && ver_lm_mode != 6 && d_logits != nullptr) {
              k_hv_logits_top2_margin<<<static_cast<unsigned>(M_eff), 256, 0, stream>>>(
                  d_logits, cfg.vocab, M_eff, d_flm_margin,
                  std::max<int32_t>(1, S), is_ragged ? d_b_tok_bi : nullptr, is_ragged ? d_b_tok_s : nullptr,
                  use_spec_ex ? d_slot_spec_params : nullptr,
                  use_spec_ex ? d_grammar_bitmaps : nullptr, grammar_bitmap_words, grammar_bitmap_cap);
            }
            float tmp_m[64]{};
            const int32_t m_cp = std::min<int32_t>(M_eff, 64);
            CUDA_CHECK(cudaMemcpyAsync(tmp_m, d_flm_margin, static_cast<size_t>(m_cp) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            hv_cap_n_margins = n_cap;
            for (int32_t r = 0; r < n_cap; ++r) {
              const int32_t src_r = (tree_alt_won && batch_tree_alt_start > 0 && r > batch_tree_alt_parent)
                  ? (batch_tree_alt_start + r - (batch_tree_alt_parent + 1))
                  : r;
              hv_cap_margins[r] = (src_r < m_cp) ? tmp_m[src_r] : 100.0f;
            }
            if (hv_pf_tau_stop >= 0.0f) {
              int32_t cut = m_acc;
              if (hv_pf_max_emit > 0 && cut > hv_pf_max_emit) cut = hv_pf_max_emit;
              for (int32_t r = 0; r < cut && r < n_cap; ++r) {
                const int32_t et = out_emitted[b * out_stride + r];
                bool hit_eos = false;
                if (!hv_pf_ignore_eos) {
                  hit_eos = (et == 248044 || et == 248046);
                  for (int32_t e = 0; !hit_eos && e < hv_pf_n_eos; ++e) {
                    if (hv_pf_eos_ids && hv_pf_eos_ids[e] == et) hit_eos = true;
                  }
                }
                if (hit_eos || (hv_pf_stop_think_close && et == kTokThinkClose) || hv_cap_margins[r] < hv_pf_tau_stop) {
                  cut = r + 1;
                  break;
                }
              }
              if (cut < m_acc) {
                m_acc = cut;
                out_counts[b] = m_acc;
                h_b_m_acc_pinned[b] = m_acc;
                hv_cap_n_margins = std::min<int32_t>(hv_cap_n_margins, m_acc);
              }
            }
          }
        }
      }
      if (b == 0 && tree_alt_won) {
        auto& sh0 = slot_tok_hists[static_cast<size_t>(sid)];
        const int32_t n_pre_h = std::min<int32_t>(m_acc, batch_tree_alt_parent + 1);
        sh0.resize(pre_hist_len[0] + static_cast<size_t>(n_pre_h));
        for (int32_t j = 0; j < m_acc - n_pre_h; ++j) sh0.push_back(batch_tree_alt_toks[j]);
        any_reject = true;
      } else if (m_acc < sb || (b == 0 && batch_tree_alt_start > 0)) {
        slot_tok_hists[static_cast<size_t>(sid)].resize(pre_hist_len[b] + static_cast<size_t>(m_acc));
        any_reject = true;
      }
      if (sid < static_cast<int32_t>(slot_suffix_caches.size())) {
        auto& sc = slot_suffix_caches[static_cast<size_t>(sid)];
        for (int32_t s = 0; s < m_acc - 1; ++s) {
          sc.push_token(out_emitted[b * out_stride + s]);
        }
      }
      if (m_acc > 1) {
        shadow_observe_slot(sid, positions[b] + 1, out_emitted + b * out_stride, m_acc - 1);
      }
      if (sid >= 0 && sid < kMaxBatchSlots) {
        const bool cont = (slot_spec_last_pos[sid] == positions[b] && positions[b] > 0);
        const float prev_ema = (cont && slot_spec_ema_acc[sid] > 0.0f) ? slot_spec_ema_acc[sid] : 4.0f;
        slot_spec_ema_acc[sid] = 0.85f * prev_ema + 0.15f * static_cast<float>(m_acc - 1);
        slot_spec_last_pos[sid] = positions[b] + m_acc;
      }
      stats.spec_rounds += 1;
      stats.spec_drafts_offered += kb;
      stats.spec_drafts_accepted += (m_acc - 1);
      static const bool log_step_stats = []() {
        const char* ev = getenv("STRATA_SPEC_STEP_STATS");
        return (ev && atoi(ev) != 0);
      }();
      if (log_step_stats) {
        static int64_t s_off[16] = {}, s_acc[16] = {}, s_rds = 0;
        const int32_t n_acc = m_acc - 1;
        for (int32_t j = 0; j < kb && j < 16; ++j) {
          s_off[j] += 1;
          if (j < n_acc) s_acc[j] += 1;
        }
        s_rds += 1;
        if ((s_rds % 50) == 0) {
          fprintf(stderr, "[STRATA-STEP-ACC] rds=%lld", (long long)s_rds);
          for (int j = 0; j < 8; ++j) {
            if (s_off[j] > 0) {
              fprintf(stderr, " j%d=%.1f%%(%lld/%lld)", j, 100.0 * s_acc[j] / s_off[j], (long long)s_acc[j], (long long)s_off[j]);
            }
          }
          fprintf(stderr, "\n");
        }
      }
      if (slot_used_suffix[b]) {
        stats.spec_suffix_drafts_offered += kb;
        stats.spec_suffix_drafts_accepted += (m_acc - 1);
      }
      if (!df2_ready) {
        // Queue MTP KV catchup entries for accepted tokens 0 .. m_acc - 2 into dedicated Step-4 pinned buffers!
        for (int32_t s = 0; s < m_acc - 1; ++s) {
          h_b_src_idx_pinned[catchup_cnt] = m0 + s;
          h_b_cu_toks_pinned[catchup_cnt] = out_emitted[b * out_stride + s];
          h_b_cu_pos_pinned[catchup_cnt] = positions[b] + s;
          h_b_cu_slots_pinned[catchup_cnt] = sid;
          catchup_cnt += 1;
        }
        slot_mtp_kv_len[static_cast<size_t>(sid)] = positions[b] + m_acc - 1;
      } else if (static_cast<size_t>(sid) < slot_mtp_kv_len.size()) {
        slot_mtp_kv_len[static_cast<size_t>(sid)] = -1;
      }
    }

    if (use_async_gram && h_gm_fc == 0u) {
      for (int32_t b = 0; b < B; ++b) {
        const int32_t n_em = std::max<int32_t>(
            0, std::min<int32_t>(out_counts[b], neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS));
        h_gm_emitted_counts[b] = n_em;
        int32_t* dst_e = h_gm_emitted_toks + b * neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS;
        if (n_em > 0) {
          memcpy(dst_e, out_emitted + b * out_stride, static_cast<size_t>(n_em) * sizeof(int32_t));
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(d_gm_emitted_counts, h_gm_emitted_counts, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_gm_emitted_toks, h_gm_emitted_toks,
                                 static_cast<size_t>(B) * static_cast<size_t>(neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      neutr_grammar::k_neutr_grammar_record_commit_batch<<<static_cast<unsigned>(B), 64, 0, stream>>>(
          gm_rt.d_cur_epoch, B, d_gm_slot_ids,
          d_gm_emitted_counts, d_gm_emitted_toks, neutr_grammar::NEUTR_GM_MAX_COMMIT_TOKS,
          gm_rt.d_slot_commit_seq, gm_rt.d_slot_emitted_count, gm_rt.d_slot_emitted_toks,
          0, gm_rt.d_fail_closed);
    }

    bool any_gt_pend = false;
    for (int32_t b = 0; b < B; ++b) {
      if (h_b_tok_off_pinned[b + 1] - h_b_tok_off_pinned[b] > kGdnMaxPendS) { any_gt_pend = true; break; }
    }
    const bool use_defer_gdn = (ver_half_mode == 0 && gdn_defer_ready(batch_T) && !any_gt_pend);

    CUDA_CHECK(cudaMemcpyAsync(d_b_m_acc, h_b_m_acc_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (tree_alt_won && B == 1 && batch_tree_alt_start > 0) {
      const int32_t alt_cnt = h_b_m_acc_pinned[0] - (batch_tree_alt_parent + 1);
      if (alt_cnt >= 1) {
        cuda_rollback_batch_seqs_tree_alt(slot_ids[0], S, batch_tree_alt_raw, alt_cnt, is_ragged, use_defer_gdn, M_ver);
      } else {
        cuda_rollback_batch_seqs(1, is_ragged ? 0 : S, is_ragged, batch_T, nullptr, nullptr, use_defer_gdn, M_ver);
      }
    } else if (any_reject) {
      if (is_ragged) {
        const bool rb_ragged_graph_ok = (B != 1) || (M_ver >= 2 && M_ver <= kGdnMaxPendS);
        if (cfg.exec_mode == 0 && cfg.use_cuda_graph && !any_gt_pend && ver_half_mode == 0 && rb_ragged_graph_ok) {
          if (batch_T <= 1) {
            if (!batch_rb_ragged_captured[B]) {
              batch_rb_ragged_captured[B] = true;
              (void)try_capture_and_instantiate_graph(stream, &batch_rb_ragged_graphs[B], &batch_rb_ragged_graph_execs[B], "batch_rb_ragged", [&]() {
                cuda_rollback_batch_seqs(B, 0, true, 1, nullptr, nullptr, gdn_defer_ready(1), M_ver);
              });
            }
            if (batch_rb_ragged_graph_execs[B] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(batch_rb_ragged_graph_execs[B], stream));
            } else {
              cuda_rollback_batch_seqs(B, 0, true, 1, nullptr, nullptr, gdn_defer_ready(1), M_ver);
            }
          } else {
            const int32_t ep = batch_T - 2;
            if (!loop_batch_rb_ragged_captured[ep][B]) {
              loop_batch_rb_ragged_captured[ep][B] = true;
              (void)try_capture_and_instantiate_graph(stream, &loop_batch_rb_ragged_graphs[ep][B], &loop_batch_rb_ragged_graph_execs[ep][B], "batch_loop_rb_ragged", [&]() {
                cuda_rollback_batch_seqs(B, 0, true, batch_T, nullptr, nullptr, gdn_defer_ready(batch_T), M_ver);
              });
            }
            if (loop_batch_rb_ragged_graph_execs[ep][B] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(loop_batch_rb_ragged_graph_execs[ep][B], stream));
            } else {
              cuda_rollback_batch_seqs(B, 0, true, batch_T, nullptr, nullptr, gdn_defer_ready(batch_T), M_ver);
            }
          }
        } else {
          cuda_rollback_batch_seqs(B, 0, true, batch_T, nullptr, nullptr, use_defer_gdn, M_ver);
        }
      } else {
        if (cfg.exec_mode == 0 && cfg.use_cuda_graph && !any_gt_pend && ver_half_mode == 0) {
          if (batch_T <= 1) {
            if (!batch_rb_graph_captured[B][S]) {
              batch_rb_graph_captured[B][S] = true;
              (void)try_capture_and_instantiate_graph(stream, &batch_rb_graphs[B][S], &batch_rb_graph_execs[B][S], "batch_rb", [&]() {
                cuda_rollback_batch_seqs(B, S, false, 1, nullptr, nullptr, gdn_defer_ready(1) && S <= kGdnMaxPendS);
              });
            }
            if (batch_rb_graph_execs[B][S] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(batch_rb_graph_execs[B][S], stream));
            } else {
              cuda_rollback_batch_seqs(B, S, false, 1, nullptr, nullptr, gdn_defer_ready(1) && S <= kGdnMaxPendS);
            }
          } else {
            const int32_t ep = batch_T - 2;
            if (!loop_batch_rb_captured[ep][B][S]) {
              loop_batch_rb_captured[ep][B][S] = true;
              (void)try_capture_and_instantiate_graph(stream, &loop_batch_rb_graphs[ep][B][S], &loop_batch_rb_graph_execs[ep][B][S], "batch_loop_rb", [&]() {
                cuda_rollback_batch_seqs(B, S, false, batch_T, nullptr, nullptr, gdn_defer_ready(batch_T) && S <= kGdnMaxPendS);
              });
            }
            if (loop_batch_rb_graph_execs[ep][B][S] != nullptr) {
              CUDA_CHECK(cudaGraphLaunch(loop_batch_rb_graph_execs[ep][B][S], stream));
            } else {
              cuda_rollback_batch_seqs(B, S, false, batch_T, nullptr, nullptr, gdn_defer_ready(batch_T) && S <= kGdnMaxPendS);
            }
          }
        } else {
          cuda_rollback_batch_seqs(B, S, false, batch_T, nullptr, nullptr, use_defer_gdn);
        }
      }
    }

    if (use_defer_gdn) {
      const int32_t alt_s_arg = (tree_alt_won && B == 1 && batch_tree_alt_start > 0 &&
                                 h_b_m_acc_pinned[0] > (batch_tree_alt_parent + 1))
          ? batch_tree_alt_raw : 0;
      const int32_t alt_c_arg = (alt_s_arg > 0) ? (h_b_m_acc_pinned[0] - (batch_tree_alt_parent + 1)) : 0;
      cuda_commit_deferred_gdn(B, S, is_ragged, batch_T, alt_s_arg, alt_c_arg, nullptr, nullptr, M_ver);
    } else {
      if (gdn_defer_enabled && d_b_gdn_pend_cnt && d_b_gdn_pend_alt) {
        k_gdn_clear_pend_cnt<<<1, 32, 0, stream>>>(d_b_gdn_pend_cnt, d_b_gdn_pend_alt, d_b_slot_ids, B);
      }
      if (gdn_defer_enabled && loop_pack.loaded && batch_T >= 2) {
        const int32_t n_ep = std::min<int32_t>(batch_T - 1, loop_pack.num_state_slots());
        for (int32_t ep = 0; ep < n_ep; ++ep) {
          const auto& lb = loop_batch_state[ep];
          if (lb.ready && lb.d_b_gdn_pend_cnt && lb.d_b_gdn_pend_alt) {
            k_gdn_clear_pend_cnt<<<1, 32, 0, stream>>>(lb.d_b_gdn_pend_cnt, lb.d_b_gdn_pend_alt, d_b_slot_ids, B);
          }
        }
      }
      if (d_b_gdn_S_buf_idx && d_b_gdn_S_bak) {
        const bool skip_flip_alt = (tree_alt_won && B == 1 && batch_tree_alt_start > 0 &&
                                    h_b_m_acc_pinned[0] > (batch_tree_alt_parent + 1) && d_tree_alt_ctrl != nullptr);
        k_gdn_flip_accepted_buf_idx<<<1, 64, 0, stream>>>(
            d_b_gdn_S_buf_idx, d_b_slot_ids, d_b_m_acc, B, S, is_ragged ? d_b_tok_off : nullptr,
            skip_flip_alt ? d_tree_alt_ctrl : nullptr);
      }
    }

    // [P0-1] Exact zero-hole KV/GDN/QSA bank propagation strictly when Hyper-Loop runs batch_T == 1 < orig_base_T!
    if (hyperloop_cfg.enabled && loop_pack.loaded && orig_base_T >= 2 && batch_T == 1) {
      propagate_hyperloop_banks_batch(B, slot_ids, positions, h_b_m_acc_pinned, orig_base_T, 1);
    }

    // --- Step 4: Async DFlash2 Ragged KV Injection OR MTP Rin/QSA Save + KV Catchup ---
    if (df2_ready) {
      int32_t df2_inj_src[kDf2MaxBatchM]{}, df2_inj_sid[kDf2MaxBatchM]{}, df2_inj_pos[kDf2MaxBatchM]{};
      int32_t df2_inj_cnt = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        const int32_t m0 = h_b_tok_off_pinned[b];
        const int32_t m_acc = h_b_m_acc_pinned[b];
        for (int32_t s = 0; s < m_acc && df2_inj_cnt < kDf2MaxBatchM; ++s) {
          df2_inj_src[df2_inj_cnt] = (b == 0 && tree_alt_won && s > batch_tree_alt_parent)
              ? (batch_tree_alt_start + s - (batch_tree_alt_parent + 1))
              : (m0 + s);
          df2_inj_sid[df2_inj_cnt] = sid;
          df2_inj_pos[df2_inj_cnt] = positions[b] + s;
          ++df2_inj_cnt;
        }
        if (static_cast<size_t>(sid) < df2.slot_kv_len.size()) {
          df2.slot_kv_len[static_cast<size_t>(sid)] = positions[b] + m_acc;
        }
      }
      const bool use_df2_preproj_now = (!do_stage_prof && !used_loop_cond_graph && can_df2_preproj(M_ver, true, true, false));
      df2.run_inject_accepted_batch_ragged(
          cublas, df2_inj_cnt, df2_inj_src, df2_inj_sid, df2_inj_pos,
          cfg.use_cuda_graph, cfg.is_neutr, d_tbl, d_excess, d_tail, stream, use_df2_preproj_now);
      df2_dyn_ctx_append_emitted_batch(B, slot_ids, out_emitted, out_stride, h_b_m_acc_pinned);  // [W6-A]
    } else {
      k_scatter_slot_rin_last_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(
          d_mtp_rin, d_b_mtp_rin_last, d_b_slot_ids, d_b_m_acc, S, hc_dim, B, is_ragged ? d_b_tok_off : nullptr);
      if (batch_qsa_enabled && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_b_mtp_qsa_sel_blks) {
        const int32_t* src_blks = d_qsa_guide_sel_blks ? d_qsa_guide_sel_blks : d_qsa_sel_blks;
        const int32_t* src_nsel = d_qsa_guide_n_sel ? d_qsa_guide_n_sel : d_qsa_n_sel;
        k_scatter_slot_qsa_last_batch<<<dim3(1, B), 256, 0, stream>>>(
            src_blks, src_nsel, d_b_slot_ids, d_b_pos, d_b_m_acc, S, B,
            is_ragged ? d_b_tok_off : nullptr,
            d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, d_b_mtp_qsa_tail0,
            1, mtp_qsa_min_ctx, mtp_qsa_local_win);
      }
      if (catchup_cnt > 0) {
        const int32_t cu_pad = (catchup_cnt <= 16)
            ? std::min<int32_t>(kMaxBatchVerM, (catchup_cnt + 3) & ~3)
            : std::min<int32_t>(kMaxBatchVerM, (catchup_cnt + 7) & ~7);
        for (int32_t c = catchup_cnt; c < cu_pad; ++c) {
          h_b_src_idx_pinned[c] = 0;
          h_b_cu_toks_pinned[c] = cur_toks[0];
          h_b_cu_pos_pinned[c] = 0;
          h_b_cu_slots_pinned[c] = -1;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_b_src_idx, h_b_src_idx_pinned, static_cast<size_t>(cu_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_b_cu_toks_pinned, static_cast<size_t>(cu_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_cu_pos_pinned, static_cast<size_t>(cu_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_cu_slots_pinned, static_cast<size_t>(cu_pad) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        k_gather_idx_rin_batch<<<dim3((hc_dim + 255) / 256, cu_pad), 256, 0, stream>>>(
            d_mtp_rin, d_res_hc, d_b_src_idx, hc_dim, cu_pad);
        if (cfg.exec_mode == 0 && cfg.use_cuda_graph && cu_pad <= kMaxBatchVerM) {
          if (!batch_mtp_kv_graph_captured[cu_pad]) {
            batch_mtp_kv_graph_captured[cu_pad] = true;
            (void)try_capture_and_instantiate_graph(stream, &batch_mtp_kv_graphs[cu_pad], &batch_mtp_kv_graph_execs[cu_pad], "batch_mtp_kv", [&]() {
              enqueue_cuda_mtp_forward_batch_seqs(cu_pad, true, d_res_hc);
            });
          }
          if (batch_mtp_kv_graph_execs[cu_pad] != nullptr) {
            CUDA_CHECK(cudaGraphLaunch(batch_mtp_kv_graph_execs[cu_pad], stream));
          } else {
            enqueue_cuda_mtp_forward_batch_seqs(cu_pad, true, d_res_hc);
          }
        } else {
          enqueue_cuda_mtp_forward_batch_seqs(cu_pad, true, d_res_hc);
        }
      }
    }
    sdl_hist_append_step_batch(B, slot_ids, cur_toks, positions, out_emitted, out_stride, h_b_m_acc_pinned);  // [W7-A]
    batch_async_tail_pending = true;
    const auto tv1 = std::chrono::steady_clock::now();
    stats.spec_verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();
    return B;
  }

  // V12.6 Multi-Request Batched Prefill directly into batch pool slots `slot_ids[0..B-1]` (ZERO single_to_slot copies!)
  int32_t cuda_slot_prefill_batch(int32_t B, const int32_t* slot_ids, const int32_t* toks_flat,
                                  const int32_t* tok_offsets, const int32_t* start_positions,
                                  int32_t* out_first_toks, float* out_logits) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (B <= 0 || B > kMaxBatchSlots || !slot_ids || !toks_flat || !tok_offsets || !start_positions) return 0;
    if (tok_offsets[0] != 0) return 0;
    const int32_t M = tok_offsets[B];
    if (M <= 0) return 0;

    int32_t max_sid = 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t len_b = tok_offsets[b + 1] - tok_offsets[b];
      if (sid < 0 || sid >= kMaxBatchSlots || len_b <= 0) return 0;
      if (start_positions[b] < 0 || start_positions[b] + len_b > cfg.max_context) return 0;
      if (sid > max_sid) max_sid = sid;
    }
    ensure_cuda_batch_pool(max_sid + 1);
    const int32_t sub_cap = std::max<int32_t>(16, std::min<int32_t>(scratch_max_m, prefill_chunk_m));
    if (M > scratch_max_m) {
      if (B > 1) {
        int32_t done_b = 0;
        for (int32_t b = 0; b < B; ++b) {
          const int32_t off_b = tok_offsets[b];
          const int32_t len_b = tok_offsets[b + 1] - off_b;
          const int32_t sub_off[2] = {0, len_b};
          const int32_t rc = cuda_slot_prefill_batch(
              1, &slot_ids[b], toks_flat + off_b, sub_off, &start_positions[b],
              out_first_toks ? &out_first_toks[b] : nullptr,
              out_logits ? (out_logits + static_cast<size_t>(b) * cfg.vocab) : nullptr);
          if (rc <= 0) return done_b;
          done_b += rc;
        }
        return done_b;
      }
      const int32_t sid = slot_ids[0];
      const int32_t off_b = tok_offsets[0];
      const int32_t len_b = tok_offsets[1] - off_b;
      const int32_t sp0 = start_positions[0];
      if (dynamic_yarn_enabled && sp0 == 0 &&
          static_cast<size_t>(sid) < slot_yarn_factors.size() &&
          static_cast<float>(len_b) > orig_max_pos * slot_yarn_factors[static_cast<size_t>(sid)]) {
        set_slot_yarn_for_ctx(sid, len_b);
      }
      if (!ensure_slot_kv_mapped(sid, sp0 + len_b + 64)) return 0;
      for (int32_t pos_off = 0; pos_off < len_b; pos_off += sub_cap) {
        const int32_t take = std::min<int32_t>(sub_cap, len_b - pos_off);
        const bool is_last = (pos_off + take == len_b);
        const int32_t sub_off[2] = {0, take};
        const int32_t cur_sp = sp0 + pos_off;
        const int32_t rc = cuda_slot_prefill_batch(
            1, &sid, toks_flat + off_b + pos_off, sub_off, &cur_sp,
            is_last ? out_first_toks : nullptr,
            is_last ? out_logits : nullptr);
        if (rc <= 0) return 0;
      }
      return 1;
    }
    // Prefill MUST ALWAYS execute at full base_T (get_slot_loop_passes) so all active loop banks
    // ep=-1..base_T-2, DFlash2 prompt KV, and out_first_toks are populated natively with horizons[base_T]!
    int32_t batch_T = get_slot_loop_passes(slot_ids[0]);
    bool same_loop_T = true;
    for (int32_t b = 1; b < B; ++b) {
      if (get_slot_loop_passes(slot_ids[b]) != batch_T) { same_loop_T = false; break; }
    }
    if (!same_loop_T) {
      int32_t done_b = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t off_b = tok_offsets[b];
        const int32_t len_b = tok_offsets[b + 1] - off_b;
        const int32_t sub_off[2] = {0, len_b};
        const int32_t rc = cuda_slot_prefill_batch(
            1, &slot_ids[b], toks_flat + off_b, sub_off, &start_positions[b],
            out_first_toks ? &out_first_toks[b] : nullptr,
            out_logits ? (out_logits + static_cast<size_t>(b) * cfg.vocab) : nullptr);
        if (rc <= 0) return done_b;
        done_b += rc;
      }
      return done_b;
    }
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t len_b = tok_offsets[b + 1] - tok_offsets[b];
      if (dynamic_yarn_enabled && start_positions[b] == 0 &&
          static_cast<size_t>(sid) < slot_yarn_factors.size() &&
          static_cast<float>(len_b) > orig_max_pos * slot_yarn_factors[static_cast<size_t>(sid)]) {
        set_slot_yarn_for_ctx(sid, len_b);
      }
      if (!ensure_slot_kv_mapped(sid, start_positions[b] + len_b + 64)) return 0;
    }
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    if (M >= 64) ensure_wy64_scratch();
    if (df2.loaded && df2.enabled && M > df2.feat_cap) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      if (df2.ensure_feat_cap(M)) {
        for (int g = 0; g <= kMaxVerifyM; ++g) {
          if (decode_graph_execs[g]) { cudaGraphExecDestroy(decode_graph_execs[g]); decode_graph_execs[g] = nullptr; }
          if (decode_graphs[g])      { cudaGraphDestroy(decode_graphs[g]);          decode_graphs[g] = nullptr; }
          graph_captured[g] = false;
        }
        for (int m = 0; m <= kMaxBatchSlots; ++m) {
          if (batch_graph_execs[m]) { cudaGraphExecDestroy(batch_graph_execs[m]); batch_graph_execs[m] = nullptr; }
          if (batch_graphs[m])      { cudaGraphDestroy(batch_graphs[m]);          batch_graphs[m] = nullptr; }
          batch_graph_captured[m] = false;
          for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
            if (batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(batch_ver_graph_execs[m][s]); batch_ver_graph_execs[m][s] = nullptr; }
            if (batch_ver_graphs[m][s])      { cudaGraphDestroy(batch_ver_graphs[m][s]);          batch_ver_graphs[m][s] = nullptr; }
            batch_ver_graph_captured[m][s] = false;
          }
        }
        for (auto& kv : batch_ver_ragged_graphs) {
          if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
          if (kv.second.first)  cudaGraphDestroy(kv.second.first);
        }
        batch_ver_ragged_graphs.clear();
        destroy_loop_graphs();
        for (auto& kv : prefill_graphs) {
          if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
          if (kv.second.first)  cudaGraphDestroy(kv.second.first);
        }
        prefill_graphs.clear();
      }
    }

    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_seq = std::max<size_t>(1, static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
    const size_t gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * conv_dim * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim);
    const size_t loop_gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_lin) * conv_dim * (cfg.gdn_conv_kernel - 1));
    const size_t loop_gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(loop_n_core_lin) * cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim);

    // 1. Reset fresh slots (start_pos == 0) & catch up boundary MTP KV for continuation slots (start_pos > 0)
    int32_t n_cont = 0;
    bool slot_mtp_ok[kMaxBatchSlots]{};
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t sp = start_positions[b];
      // [P2-1] Reset confidence & attn monitor on BOTH fresh (sp==0) AND continuation (sp>0 / Turn 2+ / prefix-cache hit) prefills!
      update_slot_confidence(sid, 0.5f, 1.0f);
      set_slot_attn_escalate(sid, false);
      if (sp == 0) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
        if (photon.loaded && sid < kPhotonLazyMaxSlots && photon.lazy_slots[sid].active) {
          photon.lazy_slots[sid].clear();
          if (photon.d_exact_blk_mask && photon.blk_excess_cap > 0) {
            CUDA_CHECK(cudaMemsetAsync(
                photon.d_exact_blk_mask + static_cast<size_t>(sid) * static_cast<size_t>(photon.blk_excess_cap),
                1, static_cast<size_t>(photon.blk_excess_cap), stream));
          }
        }
#endif
        if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
          CUDA_CHECK(cudaMemsetAsync(d_b_ple_conv + static_cast<size_t>(sid) * ple_seq, 0, ple_seq * sizeof(float), stream));
        }
        if (d_b_gdn_conv) {
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_conv + static_cast<size_t>(sid) * gdn_c_seq, 0, gdn_c_seq * sizeof(float), stream));
        }
        if (d_b_gdn_S) {
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S + static_cast<size_t>(sid) * gdn_s_seq, 0, gdn_s_seq * sizeof(__nv_bfloat16), stream));
        }
        if (loop_pack.loaded && loop_n_core_lin > 0) {
          const int32_t n_ep = slot_active_loop_banks(sid);
          for (int32_t ep = 0; ep < n_ep; ++ep) {
            auto& lb = loop_batch_state[ep];
            if (!lb.ready || sid >= lb.cap) continue;
            if (lb.d_b_gdn_conv) {
              CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_conv + static_cast<size_t>(sid) * loop_gdn_c_seq, 0, loop_gdn_c_seq * sizeof(float), stream));
            }
            if (lb.d_b_gdn_S) {
              CUDA_CHECK(cudaMemsetAsync(lb.d_b_gdn_S + static_cast<size_t>(sid) * loop_gdn_s_seq, 0, loop_gdn_s_seq * sizeof(__nv_bfloat16), stream));
            }
          }
        }
        if (d_b_gdn_S_buf_idx) {
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S_buf_idx + sid, 0, sizeof(int32_t), stream));
        }
        reset_pending_gdn_slot(sid);
        if (d_b_mtp_qsa_n_sel && sid < batch_pool_cap) {
          CUDA_CHECK(cudaMemsetAsync(d_b_mtp_qsa_n_sel + sid, 0xFF, sizeof(int32_t), stream));
        }
        if (d_b_mtp_qsa_tail0 && sid < batch_pool_cap) {
          CUDA_CHECK(cudaMemsetAsync(d_b_mtp_qsa_tail0 + sid, 0xFF, sizeof(int32_t), stream));
        }
        if (static_cast<size_t>(sid) < slot_rope_deltas.size()) slot_rope_deltas[static_cast<size_t>(sid)] = 0;
        if (d_b_rope_delta && h_b_rope_delta_pinned && sid < batch_pool_cap) {
          h_b_rope_delta_pinned[sid] = 0;
          CUDA_CHECK(cudaMemcpyAsync(d_b_rope_delta + sid, h_b_rope_delta_pinned + sid, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        slot_tok_hists[static_cast<size_t>(sid)].clear();
        if (static_cast<size_t>(sid) < slot_suffix_caches.size()) {
          slot_suffix_caches[static_cast<size_t>(sid)].clear_all();
          slot_suffix_caches[static_cast<size_t>(sid)].begin_request();
        }
        shadow_reset_slot(sid);
        if (sid >= 0 && sid < kMaxBatchSlots) slot_exp_race_seed[sid] = 0ULL;
        slot_mtp_kv_len[static_cast<size_t>(sid)] = -1;
        if (df2.loaded && static_cast<size_t>(sid) < df2.slot_kv_len.size()) {
          df2.slot_kv_len[static_cast<size_t>(sid)] = 0;
        }
        slot_mtp_ok[b] = has_mtp;
      } else {
        flush_pending_gdn_slot(sid);
        if (has_mtp && static_cast<size_t>(sid) < slot_mtp_kv_len.size() &&
            slot_mtp_kv_len[static_cast<size_t>(sid)] == sp - 1 &&
            d_b_mtp_rin_last && (d_b_mtp_kv_k || d_b_mtp_kv_k_h || d_b_mtp_kv_k_f8)) {
          h_b_cu_slots_pinned[n_cont] = sid;
          h_b_cu_toks_pinned[n_cont] = toks_flat[tok_offsets[b]];
          h_b_cu_pos_pinned[n_cont] = sp - 1;
          n_cont += 1;
          slot_mtp_ok[b] = true;
        } else {
          if (static_cast<size_t>(sid) < slot_mtp_kv_len.size()) slot_mtp_kv_len[static_cast<size_t>(sid)] = -1;
          slot_mtp_ok[b] = false;
        }
      }
    }
    if (n_cont > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_cu_slots_pinned, static_cast<size_t>(n_cont) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_b_cu_toks_pinned, static_cast<size_t>(n_cont) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_cu_pos_pinned, static_cast<size_t>(n_cont) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, n_cont), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, n_cont);
      enqueue_cuda_mtp_forward_batch_seqs(n_cont, true);
    }

    // 2. Pack ragged metadata & batched PLE lookup across all B sequences in one deduplicated NVMe/RAM batch!
    for (int32_t b = 0; b <= B; ++b) h_b_tok_off_pinned[b] = tok_offsets[b];
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t off_b = tok_offsets[b];
      const int32_t len_b = tok_offsets[b + 1] - off_b;
      h_b_slot_ids_pinned[b] = sid;
      h_b_pos_pinned[b] = start_positions[b];
      auto* sc = (static_cast<size_t>(sid) < slot_suffix_caches.size()) ? &slot_suffix_caches[static_cast<size_t>(sid)] : nullptr;
      for (int32_t s = 0; s < len_b; ++s) {
        const int32_t m = off_b + s;
        const int32_t tk = toks_flat[m];
        h_step_toks_pinned[m] = tk;
        h_b_tok_bi_pinned[m] = b;
        h_b_tok_s_pinned[m] = s;
        if (sc && tk >= 0) sc->push_token(tk);
      }
      df2_dyn_ctx_ingest_prefill(sid, toks_flat + off_b, len_b, start_positions[b]);  // [W6-A]
      sdl_hist_ingest_prefill(sid, toks_flat + off_b, len_b, start_positions[b]);     // [W7-A]
      if (start_positions[b] == 0) {
        shadow_seed_slot(sid, toks_flat + off_b, len_b);
      } else {
        shadow_observe_slot(sid, start_positions[b], toks_flat + off_b, len_b);
      }
    }
    if (cfg.ple_layer_id >= 0) {
      lookup_ple_batch_slots_ragged(B, h_b_tok_off_pinned, slot_ids, h_step_toks_pinned, h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(M) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned, static_cast<size_t>(B + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned, static_cast<size_t>(M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // 3. Single packed V12.5/V12.8 forward pass writing directly into each slot's persistent GPU state!
    //    When out_first_toks == nullptr && out_logits == nullptr (intermediate prefill chunk), lm_mode=2 skips lm_head!
    if (loop_pack.loaded && batch_T >= 2 && M > loop_pack.scratch_cap_m) {
      bool realloced = false;
      if (loop_pack.ensure_scratch_cap(M, stream, &realloced) && realloced) {
        destroy_loop_graphs();
        for (auto& kv : prefill_graphs) {
          if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
          if (kv.second.first)  cudaGraphDestroy(kv.second.first);
        }
        prefill_graphs.clear();
      }
    }
    const bool need_head = (out_first_toks != nullptr || out_logits != nullptr);
    enqueue_cuda_forward_batch(M, /*lm_mode=*/need_head ? 3 : 2, /*save_verify_bufs=*/false, /*save_mtp_rin=*/has_mtp,
                               /*batch_seqs=*/true, /*seqs_S=*/0, /*tree_alt_start=*/0,
                               /*qsa_sparse_prefill=*/false, /*ragged_B=*/B,
                               /*h_bp_tok_off=*/h_b_tok_off_pinned, /*h_bp_slot_ids=*/slot_ids,
                               /*host_start_pos=*/-1, /*h_bp_start_pos=*/start_positions,
                               /*on_ple_ready=*/nullptr, /*on_ple_ready_ctx=*/nullptr,
                               /*loop_T_override=*/batch_T);

    if (out_first_toks) {
      CUDA_CHECK(cudaMemcpyAsync(h_next_toks_pinned, d_next_toks, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    }
    if (out_logits) {
      CUDA_CHECK(cudaMemcpyAsync(out_logits, d_logits, static_cast<size_t>(B) * cfg.vocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }

    // Populate per-slot DFlash2 SWA KV cache for prompt positions in each slot's last sliding_window tokens!
    if (df2.loaded && df2.enabled && df2.batch_cap > 0 && df2.d_b_kc != nullptr) {
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        if (sid < 0 || sid >= df2.batch_cap) continue;
        const int32_t off_b = tok_offsets[b];
        const int32_t len_b = tok_offsets[b + 1] - off_b;
        const int32_t sp_b  = start_positions[b];
        const int32_t end_b = sp_b + len_b;
        const int32_t win_start = std::max<int32_t>(sp_b, end_b - df2.cfg.sliding_window);
        const int32_t inj_cnt = end_b - win_start;
        if (inj_cnt > 0) {
          df2.inject_slot_prefill_range(
              cublas, sid, off_b + (win_start - sp_b), inj_cnt, win_start,
              cfg.is_neutr, d_tbl, d_excess, d_tail, stream);
        }
        if (static_cast<size_t>(sid) < df2.slot_kv_len.size()) {
          df2.slot_kv_len[static_cast<size_t>(sid)] = end_b;
        }
      }
    }

    // 4. Save d_b_mtp_rin_last[slot] + Layer-47 QSA snapshot + ONE batched MTP KV catchup across all M - B prompt tokens!
    if (has_mtp && (d_b_mtp_kv_k || d_b_mtp_kv_k_h || d_b_mtp_kv_k_f8) && d_b_mtp_rin_last && d_mtp_rin) {
      int32_t tot_kv = 0;
      for (int32_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        const int32_t off_b = tok_offsets[b];
        const int32_t len_b = tok_offsets[b + 1] - off_b;
        h_b_m_acc_pinned[b] = len_b;
        if (slot_mtp_ok[b]) {
          for (int32_t s = 0; s < len_b - 1; ++s) {
            h_b_src_idx_pinned[tot_kv] = off_b + s;
            h_b_cu_toks_pinned[tot_kv] = toks_flat[off_b + s + 1];
            h_b_cu_pos_pinned[tot_kv] = start_positions[b] + s;
            h_b_cu_slots_pinned[tot_kv] = sid;
            tot_kv += 1;
          }
          slot_mtp_kv_len[static_cast<size_t>(sid)] = start_positions[b] + len_b - 1;
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(d_b_m_acc, h_b_m_acc_pinned, static_cast<size_t>(B) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      k_scatter_slot_rin_last_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(
          d_mtp_rin, d_b_mtp_rin_last, d_b_slot_ids, d_b_m_acc, 0, hc_dim, B, d_b_tok_off);
      if (batch_qsa_enabled && mtp_qsa_share_enabled && qsa_enabled && qsa_loaded && d_b_mtp_qsa_sel_blks &&
          ((!use_batch_fp8_kv && !use_batch_nvfp4_kv) || !d_b_kv_k_f8 || !d_b_kv_v_f8)) {
        // FP8 flash prefill already snapshotted Layer-43 per-slot inside enqueue_cuda_forward_batch;
        // invalidate if non-FP8 fallback was taken so MTP uses safe dense attention.
        k_scatter_slot_qsa_last_batch<<<dim3(1, B), 256, 0, stream>>>(
            nullptr, nullptr, d_b_slot_ids, d_b_pos, d_b_m_acc, 0, B, d_b_tok_off,
            d_b_mtp_qsa_sel_blks, d_b_mtp_qsa_n_sel, d_b_mtp_qsa_tail0,
            1, mtp_qsa_min_ctx, mtp_qsa_local_win);
      }
      if (tot_kv > 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_b_src_idx, h_b_src_idx_pinned, static_cast<size_t>(tot_kv) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_b_cu_toks_pinned, static_cast<size_t>(tot_kv) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_cu_pos_pinned, static_cast<size_t>(tot_kv) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_cu_slots_pinned, static_cast<size_t>(tot_kv) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        k_gather_idx_rin_batch<<<dim3((hc_dim + 255) / 256, tot_kv), 256, 0, stream>>>(
            d_mtp_rin, d_res_hc, d_b_src_idx, hc_dim, tot_kv);
        enqueue_cuda_mtp_forward_batch_seqs(tot_kv, true, d_res_hc);
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    batch_async_tail_pending = false;
    if (out_first_toks) {
      for (int32_t b = 0; b < B; ++b) {
        out_first_toks[b] = h_next_toks_pinned[b];
        if (slot_ids[b] == 0) {
          single_last_argmax_tok = h_next_toks_pinned[b];
        }
      }
    }
    return B;
  }

  // V12.6 -> V13.6 Full Startup & Post-Hotswap CUDA Graph + Live Kernel/cuBLASLt Pre-Warm
  // Eliminates cold-start TTFT / first-token skew across single-slot, prefill, batch, and post-hotswap paths!
  int32_t cuda_warmup_batch_graphs(int32_t max_slots, int32_t draft_k) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (cfg.exec_mode != 0 || !cfg.use_cuda_graph || !ep_graph_safe()) return 0;
    if (const char* ev = getenv("STRATA_SKIP_PREWARM"); ev && atoi(ev) != 0) return 0;
    const auto tw0 = std::chrono::steady_clock::now();

    const int32_t cap = std::max<int32_t>(1, std::min<int32_t>(max_slots, kMaxBatchSlots));
    const bool do_batch_pool = (cap > 1 || batch_pool_cap > 0);
    if (do_batch_pool) ensure_cuda_batch_pool(cap);
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }

    // Snapshot runtime counters so pre-warm never pollutes live /health stats
    const int32_t saved_single_loop_passes = cur_single_loop_passes;
    const std::vector<int32_t> saved_slot_loop_passes = slot_loop_passes;
    cur_single_loop_passes = 1;
    std::fill(slot_loop_passes.begin(), slot_loop_passes.end(), 1);
    const int64_t saved_ple_lookups = stats.ple_lookups;
    const double saved_ple_us_sum = stats.ple_lookup_us_sum;
    const int64_t saved_spec_rounds = stats.spec_rounds;
    const int64_t saved_spec_off = stats.spec_drafts_offered;
    const int64_t saved_spec_acc = stats.spec_drafts_accepted;
    const double saved_spec_draft_ms = stats.spec_draft_ms;
    const double saved_spec_verify_ms = stats.spec_verify_ms;
    const int64_t saved_suf_off = stats.spec_suffix_drafts_offered;
    const int64_t saved_suf_acc = stats.spec_suffix_drafts_accepted;

    const int32_t warm_tok = std::min<int32_t>(9707, std::max<int32_t>(0, cfg.vocab - 1));
    int32_t n_live = 0;
    int32_t n_single = 0;
    int32_t n_prefill = 0;
    int32_t n_batch = 0;

    // 0. Live kernel / cuBLAS / cuBLASLt / wy64_scratch / VMM physical-page warm-run BEFORE graph capture!
    //    Graph capture only records launches without executing kernels; executing tiny M=64, M=256, and M=1
    //    forward passes warms cuBLASLt FP8/NVFP4/BF16 heuristics, lazy CUDA module loading for the active
    //    MoE qtype (NVFP4 or Q3_32), wy64 scratch buffers, and initial VMM warm-cache pages.
    if (cfg.max_context >= 64) ensure_wy64_scratch();
    if (do_batch_pool && batch_pool_cap > 0 && cfg.max_context >= 128) {
      const int32_t warm_ms[2] = {64, 256};
      for (int32_t wm : warm_ms) {
        if (wm + 64 > cfg.max_context || wm > scratch_max_m) continue;
        std::vector<int32_t> wtoks(static_cast<size_t>(wm), warm_tok);
        const int32_t sid = 0;
        const int32_t offs[2] = {0, wm};
        const int32_t spos = 0;
        int32_t first_tok = 0;
        if (cuda_slot_prefill_batch(1, &sid, wtoks.data(), offs, &spos, &first_tok, nullptr) > 0) {
          n_live += 1;
        }
      }
    } else if (cfg.max_context >= 128) {
      const int32_t warm_ms[2] = {64, 256};
      for (int32_t wm : warm_ms) {
        if (wm + 64 > cfg.max_context || wm > scratch_max_m) continue;
        reset_state();
        std::vector<int32_t> wtoks(static_cast<size_t>(wm), warm_tok);
        (void)cuda_prefill(wtoks.data(), wm, 0, nullptr);
        n_live += 1;
      }
    }
    if (cfg.max_context >= 64) {
      reset_state();
      (void)cuda_step(warm_tok, 0, nullptr);
      n_live += 1;
    }

    // 1. Single-slot (B=1) decode, verify, rollback, MTP KV-catchup, and MTP chain graphs
    // [W12-C] When DFlash2 is already loaded (loaded before warmup in zig/src/main.zig -> engine.zig),
    // SpecDevLoop/BatchSpecDevLoop owns all speculative execution. Pre-warming ~110-130 legacy MTP graphs
    // consumes ~1.1-1.2 GiB of dead [heap] RSS per server. Keep lazy on-demand capture if ever called!
    static const bool force_warm_legacy_mtp = []() {
      const char* ev = getenv("STRATA_WARMUP_LEGACY_MTP");
      return (ev && atoi(ev) != 0);
    }();
    const bool warm_legacy_mtp = (!df2.loaded || !df2.enabled || force_warm_legacy_mtp);
    const int32_t single_K = std::max<int32_t>(0, std::min<int32_t>(draft_k, kMaxMtpDraftK));
    const int32_t single_M_max = std::min<int32_t>(kMaxVerifyM, single_K + 1);
    for (int32_t i = 0; i < kMaxVerifyM; ++i) h_step_toks_pinned[i] = warm_tok;
    h_step_pos_pinned[0] = 1;
    h_step_pos_pinned[1] = 0;
    h_step_pos_pinned[2] = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(kMaxVerifyM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (d_mtp_toks) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned, static_cast<size_t>(kMaxVerifyM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    if (d_mtp_pos) {
      CUDA_CHECK(cudaMemcpyAsync(d_mtp_pos, h_step_pos_pinned + 1, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!graph_captured[1]) {
      graph_captured[1] = true;
      if (try_capture_and_instantiate_graph(stream, &decode_graphs[1], &decode_graph_execs[1], "warm_b1", [&]() {
            enqueue_cuda_forward_batch(1, 0, false, has_mtp);
          })) {
        stats.cuda_graph_captured = 1;
        n_single += 1;
      }
    }
    if (warm_legacy_mtp && d_gdn_S_bak && d_ver_qkv) {
      for (int32_t m = 2; m <= single_M_max; ++m) {
        if (!graph_captured[m]) {
          graph_captured[m] = true;
          if (try_capture_and_instantiate_graph(stream, &decode_graphs[m], &decode_graph_execs[m], "warm_single_ver", [&]() {
                cuda_snapshot_verify_state();
                enqueue_cuda_forward_batch(m, 0, true, has_mtp);
              })) {
            stats.cuda_graph_captured = 1;
            n_single += 1;
          }
        }
      }
      for (int32_t m = 1; m <= single_M_max; ++m) {
        if (!rollback_captured[m]) {
          rollback_captured[m] = true;
          if (try_capture_and_instantiate_graph(stream, &rollback_graphs[m], &rollback_graph_execs[m], "warm_single_rb", [&]() {
                cuda_rollback_to_accepted(m);
              })) {
            n_single += 1;
          }
        }
      }
    }
    if (warm_legacy_mtp && has_mtp && single_K > 0) {
      for (int32_t kv_cnt = 1; kv_cnt <= single_K && kv_cnt <= kMaxVerifyM; ++kv_cnt) {
        if (!mtp_kv_captured[kv_cnt]) {
          mtp_kv_captured[kv_cnt] = true;
          if (try_capture_and_instantiate_graph(stream, &mtp_kv_graphs[kv_cnt], &mtp_kv_graph_execs[kv_cnt], "warm_mtp_kv", [&]() {
                enqueue_cuda_mtp_forward(kv_cnt, true);
              })) {
            n_single += 1;
          }
        }
      }
      const int32_t dv = (lm_head_mtp_short.ptr != nullptr) ? lm_head_mtp_short.rows : cfg.vocab;
      for (int32_t k = 1; k <= single_K; ++k) {
        if (!mtp_chain_captured[k]) {
          mtp_chain_captured[k] = true;
          if (try_capture_and_instantiate_graph(stream, &mtp_chain_graphs[k], &mtp_chain_graph_execs[k], "warm_mtp_chain", [&]() {
                for (int32_t j = 0; j < k; ++j) {
                  enqueue_cuda_mtp_forward(1, false, false);
                  k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                      d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, j, (j + 1 < k) ? 1 : 0);
                }
              })) {
            stats.mtp_graph_captured = 1;
            n_single += 1;
          }
        }
        if (!mtp_chain_prob_captured[k] && d_top1_prob && d_argmax_val) {
          mtp_chain_prob_captured[k] = true;
          if (try_capture_and_instantiate_graph(stream, &mtp_chain_prob_graphs[k], &mtp_chain_prob_graph_execs[k], "warm_mtp_chain_prob", [&]() {
                for (int32_t j = 0; j < k; ++j) {
                  enqueue_cuda_mtp_forward(1, false, false);
                  k_top1_prob_single<<<1, 1024, 0, stream>>>(d_logits, dv, d_argmax_val, d_top1_prob + j);
                  k_mtp_record_and_advance<<<1, 32, 0, stream>>>(
                      d_mtp_draft_tok, d_mtp_draft_buf, d_mtp_pos, j, (j + 1 < k) ? 1 : 0);
                }
              })) {
            stats.mtp_graph_captured = 1;
            n_single += 1;
          }
        }
      }
    }

    // 2. Single-sequence prefill CUDA graph buckets (M = 64..chunk_sz)
    if (!prefill_profile_enabled) {
      h_step_pos_pinned[0] = 0;
      CUDA_CHECK(cudaMemcpyAsync(d_step_pos, h_step_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const int32_t chunk_sz = std::max<int32_t>(16, std::min<int32_t>(scratch_max_m, prefill_chunk_m));
      const int32_t pf_ms[] = {64, 128, 256, 512, 1024, 2048, 4096, chunk_sz};
      auto capture_pf = [&](int32_t pm, int32_t lm_mode, bool qsa_sp) {
        if (pm <= 0 || pm > scratch_max_m || pm > cfg.max_context) return;
        if (prefill_graphs.size() >= 64) return;
        const uint64_t gkey = (static_cast<uint64_t>(1 & 7) << 28) |
                              (static_cast<uint64_t>(w3_fp4_prefill_mode() & 3) << 24) |
                              (static_cast<uint64_t>(pm) << 5) | (static_cast<uint64_t>(qsa_sp ? 1 : 0) << 4) |
                              (static_cast<uint64_t>(lm_mode) << 1) | (has_mtp ? 1ULL : 0ULL);
        if (prefill_graphs.find(gkey) != prefill_graphs.end()) return;
        cudaGraph_t pg = nullptr;
        cudaGraphExec_t pe = nullptr;
        if (try_capture_and_instantiate_graph(stream, &pg, &pe, "warm_prefill", [&]() {
              enqueue_cuda_forward_batch(pm, lm_mode, false, has_mtp, false, 1, 0, qsa_sp, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, 1);
            })) {
          n_prefill += 1;
        }
        prefill_graphs.emplace(gkey, std::make_pair(pg, pe));
      };
      for (int32_t pm : pf_ms) {
        capture_pf(pm, 1, false);
      }
      capture_pf(chunk_sz, 2, false);
      if (qsa_enabled && qsa_loaded) {
        capture_pf(chunk_sz, 2, true);
      }
    }

    // 3. Batched decode + Batched MTP graphs (all B = 1..B_max, including 3, 5, 6!)
    if (do_batch_pool && batch_pool_cap > 0) {
      const int32_t B_max = std::min<int32_t>(cap, 8);
      const int32_t K = std::max<int32_t>(0, std::min<int32_t>(draft_k, kMaxBatchDraftK));
      const int32_t S = K + 1;
      const int hc_dim = cfg.hc_count * cfg.hidden;

      // Seed valid device index buffers (graph capture records launches without executing kernels!)
      for (int32_t i = 0; i < kMaxBatchVerM; ++i) {
        h_b_slot_ids_pinned[i] = i % cap;
        h_b_pos_pinned[i] = 1;
        h_step_toks_pinned[i] = warm_tok;
        h_b_tok_bi_pinned[i] = i % cap;
        h_b_tok_s_pinned[i] = 0;
        h_b_src_idx_pinned[i] = 0;
      }
      for (int32_t i = 0; i <= cap; ++i) h_b_tok_off_pinned[i] = i;
      if (h_b_m_acc_pinned) {
        for (int32_t i = 0; i < cap; ++i) h_b_m_acc_pinned[i] = 1;
        CUDA_CHECK(cudaMemcpyAsync(d_b_m_acc, h_b_m_acc_pinned, static_cast<size_t>(cap) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned, static_cast<size_t>(cap + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_src_idx, h_b_src_idx_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      if (d_mtp_toks) {
        CUDA_CHECK(cudaMemcpyAsync(d_mtp_toks, h_step_toks_pinned, static_cast<size_t>(kMaxBatchVerM) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // 3a. Plain batch decode graphs for ALL B = 1..B_max
      for (int32_t B = 1; B <= B_max; ++B) {
        if (!batch_graph_captured[B]) {
          batch_graph_captured[B] = true;
          if (try_capture_and_instantiate_graph(stream, &batch_graphs[B], &batch_graph_execs[B], "warm_batch_decode", [&]() {
                enqueue_cuda_forward_batch(B, 0, false, false, true, 1);
              })) {
            n_batch += 1;
          }
        }
      }

      // 3b. Batched MTP chain + uniform/bucketed-ragged verify + rollback + bucketed MTP KV graphs (B = 1..B_max!)
      if (warm_legacy_mtp && has_mtp && K > 0 && d_b_mtp_rin_last && (d_b_mtp_kv_k || d_b_mtp_kv_k_h || d_b_mtp_kv_k_f8)) {
        const bool want_prob = (batch_spec_min_p != 0.0f) && (d_mtp_draft_prob != nullptr) && (h_b_draft_probs_pinned != nullptr);
        for (int32_t B = 1; B <= B_max; ++B) {
          if (B * S > kMaxBatchVerM) continue;
          auto enqueue_chain = [&](bool with_prob) {
            k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
            for (int32_t j = 0; j < K; ++j) {
              enqueue_cuda_mtp_forward_batch_seqs(B, false, nullptr, with_prob);
              k_mtp_record_batch_and_advance<<<1, 64, 0, stream>>>(
                  d_mtp_draft_tok, d_mtp_draft_buf, d_b_pos, B, j, (j + 1 < K) ? 1 : 0,
                  with_prob ? d_top1_prob : nullptr, with_prob ? d_mtp_draft_prob : nullptr);
            }
          };
          if (want_prob) {
            if (!batch_mtp_chain_prob_captured[B][K]) {
              capture_batch_mtp_chain_prob_graph(B, K);
              if (batch_mtp_chain_prob_graph_execs[B][K] != nullptr) n_batch += 1;
            }
          } else {
            if (!batch_mtp_chain_captured[B][K]) {
              batch_mtp_chain_captured[B][K] = true;
              if (try_capture_and_instantiate_graph(stream, &batch_mtp_chain_graphs[B][K], &batch_mtp_chain_graph_execs[B][K], "warm_batch_mtp_chain", [&]() {
                    enqueue_chain(false);
                  })) {
                n_batch += 1;
              }
            }
          }
          if (cfg.suffix_lookup != 0 && !batch_mtp_suf_kv_captured[B]) {
            batch_mtp_suf_kv_captured[B] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_mtp_suf_kv_graphs[B], &batch_mtp_suf_kv_graph_execs[B], "warm_batch_mtp_suf_kv", [&]() {
                  k_gather_slot_rin_batch<<<dim3((hc_dim + 255) / 256, B), 256, 0, stream>>>(d_b_mtp_rin_last, d_mtp_rin, d_b_slot_ids, hc_dim, B);
                  enqueue_cuda_mtp_forward_batch_seqs(B, true);
                })) {
              n_batch += 1;
            }
          }
          if (!batch_ver_graph_captured[B][S]) {
            batch_ver_graph_captured[B][S] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_ver_graphs[B][S], &batch_ver_graph_execs[B][S], "warm_batch_ver", [&]() {
                  enqueue_cuda_forward_batch(B * S, 0, true, true, true, S);
                })) {
              n_batch += 1;
            }
          }
          if (!batch_rb_graph_captured[B][S]) {
            batch_rb_graph_captured[B][S] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_rb_graphs[B][S], &batch_rb_graph_execs[B][S], "warm_batch_rb", [&]() {
                  cuda_rollback_batch_seqs(B, S, false, 1, nullptr, nullptr, gdn_defer_ready(1) && S <= kGdnMaxPendS);
                })) {
              n_batch += 1;
            }
          }
          if ((want_prob || cfg.suffix_lookup != 0) && !batch_rb_ragged_captured[B]) {
            batch_rb_ragged_captured[B] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_rb_ragged_graphs[B], &batch_rb_ragged_graph_execs[B], "warm_batch_rb_ragged", [&]() {
                  cuda_rollback_batch_seqs(B, 0, true, 1, nullptr, nullptr, gdn_defer_ready(1));
                })) {
              n_batch += 1;
            }
          }
          if (want_prob || cfg.suffix_lookup != 0) {
            const int32_t m_lo = (B + 3) & ~3;
            const int32_t m_hi = B * S;
            for (int32_t mp = m_lo; mp <= m_hi; mp += 4) {
              const uint32_t rkey = (static_cast<uint32_t>(B) << 16) | static_cast<uint32_t>(mp);
              if (batch_ver_ragged_graphs.find(rkey) == batch_ver_ragged_graphs.end()) {
                cudaGraph_t rg = nullptr;
                cudaGraphExec_t re = nullptr;
                if (try_capture_and_instantiate_graph(stream, &rg, &re, "warm_batch_ver_ragged", [&]() {
                      enqueue_cuda_forward_batch(mp, 0, true, true, true, 0, 0, false, B);
                    })) {
                  n_batch += 1;
                }
                batch_ver_ragged_graphs.emplace(rkey, std::make_pair(rg, re));
              }
            }
          }
        }
        const int32_t cu_buckets[] = {4, 8, 12, 16, 24, 32};
        for (int32_t cu : cu_buckets) {
          if (cu > kMaxBatchVerM || (cu > B_max * K && cu > 16)) continue;
          if (!batch_mtp_kv_graph_captured[cu]) {
            batch_mtp_kv_graph_captured[cu] = true;
            if (try_capture_and_instantiate_graph(stream, &batch_mtp_kv_graphs[cu], &batch_mtp_kv_graph_execs[cu], "warm_batch_mtp_kv", [&]() {
                  enqueue_cuda_mtp_forward_batch_seqs(cu, true, d_res_hc);
                })) {
              n_batch += 1;
            }
          }
        }
        if (d_b_gdn_S_buf_idx) {
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S_buf_idx, 0, static_cast<size_t>(cap) * sizeof(int32_t), stream));
        }
        if (d_b_gdn_pend_cnt) {
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_cnt,  0, static_cast<size_t>(cap) * sizeof(int32_t), stream));
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_bank, 0, static_cast<size_t>(cap) * sizeof(int32_t), stream));
          CUDA_CHECK(cudaMemsetAsync(d_b_gdn_pend_alt,  0, static_cast<size_t>(cap) * sizeof(int32_t), stream));
        }
        stats.mtp_graph_captured = 1;
      }
    }

    // 4. Cleanly reset state & release warmup KV mappings back into VMM warm cache (0.0 MiB idle mapped!)
    CUDA_CHECK(cudaStreamSynchronize(stream));
    batch_async_tail_pending = false;
    float warm_ex[CH_COUNT]{};
    CUDA_CHECK(cudaMemcpy(warm_ex, d_excess, CH_COUNT * sizeof(float), cudaMemcpyDeviceToHost));
    float max_warm_ex = 0.0f;
    for (int i = 0; i < CH_COUNT; ++i) max_warm_ex = std::max(max_warm_ex, warm_ex[i]);
    reset_state();
    for (int32_t s = 0; s < batch_pool_cap; ++s) {
      release_batch_slot(s);
    }
    cur_single_loop_passes = saved_single_loop_passes;
    slot_loop_passes = saved_slot_loop_passes;
    stats.ple_lookups = saved_ple_lookups;
    stats.ple_lookup_us_sum = saved_ple_us_sum;
    stats.spec_rounds = saved_spec_rounds;
    stats.spec_drafts_offered = saved_spec_off;
    stats.spec_drafts_accepted = saved_spec_acc;
    stats.spec_draft_ms = saved_spec_draft_ms;
    stats.spec_verify_ms = saved_spec_verify_ms;
    stats.spec_suffix_drafts_offered = saved_suf_off;
    stats.spec_suffix_drafts_accepted = saved_suf_acc;

    const int32_t n_cap = n_single + n_prefill + n_batch;
    const double tw_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();
    fprintf(stderr, "[STRATA-WARMUP] Pre-warmed %d CUDA graphs (single=%d, prefill=%d, batch=%d, live_runs=%d, warm_ex=%.6f) in %.0f ms\n",
            n_cap, n_single, n_prefill, n_batch, n_live, max_warm_ex, tw_ms);
    strata_host_malloc_trim();
    return n_cap;
  }

  // Batched B=1..16 independent-sequence generation on CUDA (CUDA-Graphed in mode 0!)
  int32_t cuda_generate_batch(int32_t B, const int32_t* prompts_flat, const int32_t* prompt_offsets,
                              int32_t n_gen, int32_t* out_tokens,
                              double* out_prefill_ms, double* out_decode_ms) {
    if (B <= 0 || B > kMaxBatchSlots || n_gen <= 0) return 0;
    if (B == 1) {
      reset_state();
      const int32_t plen = prompt_offsets[1] - prompt_offsets[0];
      const auto tp0 = std::chrono::steady_clock::now();
      int32_t tok = cuda_prefill(prompts_flat + prompt_offsets[0], plen, 0, nullptr);
      const auto tp1 = std::chrono::steady_clock::now();
      out_tokens[0] = tok;
      int32_t pos = plen;
      for (int32_t g = 1; g < n_gen; ++g) {
        tok = cuda_step(tok, pos++, nullptr);
        out_tokens[g] = tok;
      }
      const auto tp2 = std::chrono::steady_clock::now();
      if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
      if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
      return n_gen;
    }

    ensure_cuda_batch_pool(B);
    std::vector<int32_t> slot_ids(static_cast<size_t>(B), 0);
    std::vector<int32_t> cur_tok(static_cast<size_t>(B), 0);
    std::vector<int32_t> pos_b(static_cast<size_t>(B), 0);
    std::vector<int32_t> nxt_tok(static_cast<size_t>(B), 0);

    const auto tp0 = std::chrono::steady_clock::now();
    // Wave 9E: Pack prompts into W9-P1 single-launch ragged batched prefill chunks (up to scratch_max_m, e.g. 8192!)
    for (int32_t b0 = 0; b0 < B; ) {
      int32_t b1 = b0;
      int32_t chunk_toks = 0;
      while (b1 < B) {
        const int32_t plen = prompt_offsets[b1 + 1] - prompt_offsets[b1];
        if (plen <= 0 || chunk_toks + plen > scratch_max_m) break;
        chunk_toks += plen;
        ++b1;
      }
      const int32_t sub_B = b1 - b0;
      if (sub_B >= 2 && chunk_toks >= 64) {
        std::vector<int32_t> sub_sids(static_cast<size_t>(sub_B));
        std::vector<int32_t> sub_offs(static_cast<size_t>(sub_B + 1), 0);
        std::vector<int32_t> sub_spos(static_cast<size_t>(sub_B), 0);
        std::vector<int32_t> sub_toks(static_cast<size_t>(sub_B), 0);
        const int32_t base_off = prompt_offsets[b0];
        for (int32_t i = 0; i < sub_B; ++i) {
          const int32_t bi = b0 + i;
          sub_sids[static_cast<size_t>(i)] = bi;
          sub_offs[static_cast<size_t>(i + 1)] = prompt_offsets[bi + 1] - base_off;
          slot_ids[static_cast<size_t>(bi)] = bi;
          pos_b[static_cast<size_t>(bi)] = prompt_offsets[bi + 1] - prompt_offsets[bi];
        }
        const int32_t rc_bp = cuda_slot_prefill_batch(
            sub_B, sub_sids.data(), prompts_flat + base_off, sub_offs.data(),
            sub_spos.data(), sub_toks.data(), nullptr);
        if (rc_bp == sub_B) {
          for (int32_t i = 0; i < sub_B; ++i) {
            const int32_t bi = b0 + i;
            cur_tok[static_cast<size_t>(bi)] = sub_toks[static_cast<size_t>(i)];
            out_tokens[static_cast<size_t>(bi) * n_gen + 0] = sub_toks[static_cast<size_t>(i)];
          }
          b0 = b1;
          continue;
        }
      }
      // Fallback: single-sequence prefill + copy to slot
      const int32_t b = b0;
      reset_state();
      const int32_t off = prompt_offsets[b];
      const int32_t plen = prompt_offsets[b + 1] - off;
      const int32_t nt = cuda_prefill(prompts_flat + off, plen, 0, nullptr);
      slot_ids[static_cast<size_t>(b)] = b;
      cur_tok[static_cast<size_t>(b)] = nt;
      pos_b[static_cast<size_t>(b)] = plen;
      out_tokens[static_cast<size_t>(b) * n_gen + 0] = nt;
      cuda_single_to_slot(b, plen);
      b0 += 1;
    }
    const auto tp1 = std::chrono::steady_clock::now();

    for (int32_t g = 1; g < n_gen; ++g) {
      cuda_slot_step_batch(B, slot_ids.data(), cur_tok.data(), pos_b.data(), nxt_tok.data(), nullptr);
      for (int32_t b = 0; b < B; ++b) {
        const int32_t nt = nxt_tok[static_cast<size_t>(b)];
        out_tokens[static_cast<size_t>(b) * n_gen + g] = nt;
        cur_tok[static_cast<size_t>(b)] = nt;
        pos_b[static_cast<size_t>(b)] += 1;
      }
    }
    const auto tp2 = std::chrono::steady_clock::now();
    if (out_prefill_ms) *out_prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    if (out_decode_ms) *out_decode_ms = std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    return B * n_gen;
  }
#endif

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
  int32_t cuda_load_photon_ex(const char* hfp_path, int32_t threshold, int32_t lazy_spans,
                              int32_t front_anchor, int32_t tail_exact,
                              float adaptive_r_thresh, int32_t decode_lazy) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (!cfg.use_cuda || !use_nvfp4_kv) {
      fprintf(stderr, "[STRATA-PHOTON] Requires CUDA + NVFP4 KV cache\n");
      return -1;
    }
    auto apply_opts = [&]() {
      if (threshold > 0) photon.threshold = std::max<int32_t>(2048, threshold);
      if (lazy_spans >= 0) photon.lazy_spans = std::min<int32_t>(64, lazy_spans);
      if (front_anchor > 0) photon.front_anchor = std::max<int32_t>(512, std::min<int32_t>(4096, front_anchor)) & ~7;
      if (tail_exact > 0) photon.tail_exact = std::max<int32_t>(1024, std::min<int32_t>(4096, tail_exact));
      if (adaptive_r_thresh >= 0.0f) photon.adaptive_r_thresh = adaptive_r_thresh;
      if (decode_lazy >= 0) photon.decode_lazy = (decode_lazy != 0) ? 1 : 0;
    };
    if (!hfp_path || !hfp_path[0]) {
      if (photon.loaded) {
        apply_opts();
        return 0;
      }
      return -1;
    }
    apply_opts();
    const int32_t hc_dim = cfg.hc_count * cfg.hidden;
    const int32_t conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t gdn_c_layer = std::max<size_t>(1, static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_s_slot = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * cfg.gdn_value_heads * cfg.gdn_key_dim * cfg.gdn_value_dim);
    const size_t gdn_c_slot = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * gdn_c_layer);
    const size_t ple_c_slot = std::max<size_t>(1, static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
    const size_t qsa_r_slot = std::max<size_t>(1, static_cast<size_t>(std::max<int32_t>(1, qsa_n_full)) * kBatchQsaRawRing * 128);
    const int32_t max_blks = std::max<int32_t>(1024, cfg.max_context >> 2);
    if (!photon.load(hfp_path, max_blks, gdn_s_slot, gdn_c_slot, gdn_c_layer, ple_c_slot, qsa_r_slot, stream)) {
      return -2;
    }
    // Invalidate any previously captured batch decode CUDA graphs so decode-lazy pointers bind cleanly
    for (int m = 0; m <= kMaxBatchSlots; ++m) {
      if (batch_graph_execs[m]) { cudaGraphExecDestroy(batch_graph_execs[m]); batch_graph_execs[m] = nullptr; }
      if (batch_graphs[m])      { cudaGraphDestroy(batch_graphs[m]);          batch_graphs[m] = nullptr; }
      batch_graph_captured[m] = false;
      for (int s = 0; s <= kMaxBatchDraftK + 1; ++s) {
        if (batch_ver_graph_execs[m][s]) { cudaGraphExecDestroy(batch_ver_graph_execs[m][s]); batch_ver_graph_execs[m][s] = nullptr; }
        if (batch_ver_graphs[m][s])      { cudaGraphDestroy(batch_ver_graphs[m][s]);          batch_ver_graphs[m][s] = nullptr; }
        batch_ver_graph_captured[m][s] = false;
      }
    }
    for (auto& kv : batch_ver_ragged_graphs) {
      if (kv.second.second) cudaGraphExecDestroy(kv.second.second);
      if (kv.second.first)  cudaGraphDestroy(kv.second.first);
    }
    batch_ver_ragged_graphs.clear();
    return 0;
  }

  int32_t cuda_load_photon(const char* hfp_path, int32_t threshold, int32_t lazy_spans) {
    return cuda_load_photon_ex(hfp_path, threshold, lazy_spans, -1, -1, -1.0f, -1);
  }

  // [LANE-E] Load optional secondary C=4 adapter reusing shared scratch VRAM (+weights only)
  int32_t cuda_load_photon_c4(const char* hfp_c4_path, float adaptive_r_c4) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (!cfg.use_cuda || !use_nvfp4_kv) {
      fprintf(stderr, "[STRATA-PHOTON] Secondary C=4 requires CUDA + NVFP4 KV cache\n");
      return -1;
    }
    if (!photon.loaded) {
      fprintf(stderr, "[STRATA-PHOTON] Load primary adapter before secondary C=4 adapter\n");
      return -2;
    }
    if (!photon.load_c4(hfp_c4_path, adaptive_r_c4, stream)) {
      return -3;
    }
    return 0;
  }

  // Batched Stage-3b / Decode-Lazy Exact Span Refresh (mode == 4):
  // Packs up to 32 disjoint 4-tok-aligned islands (<= min(scratch_max_m, 4096) tokens) into ONE ragged
  // 40-layer pass seeded from the read-only Stage-0 GDN anchor & zero conv/PLE, with zero state writeback!
  int32_t photon_run_batched_refresh(
      int32_t slot_id,
      const int32_t* toks_buf, int32_t toks_len, int32_t toks_start_pos,
      const std::vector<std::pair<int32_t, int32_t>>& islands) {
    if (islands.empty() || !toks_buf || toks_len <= 0) return 0;
    const int32_t ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    const int32_t max_batch_toks = std::min<int32_t>(scratch_max_m, 4096);
    const int32_t max_batch_isls = std::min<int32_t>(32, kMaxBatchSlots);

    // O(1) swap preserves slot_tok_hists[slot_id] completely (safe both in prefill & mid-decode!)
    std::vector<int32_t> saved_hist;
    saved_hist.swap(slot_tok_hists[static_cast<size_t>(slot_id)]);

    int32_t total_toks_refreshed = 0;
    size_t idx = 0;
    while (idx < islands.size()) {
      int32_t n_b = 0;
      int32_t m_tot = 0;
      h_b_tok_off_pinned[0] = 0;
      while (idx < islands.size() && n_b < max_batch_isls) {
        const int32_t p0 = islands[idx].first;
        const int32_t p1 = islands[idx].second;
        const int32_t ilen = p1 - p0;
        const int32_t rel0 = p0 - toks_start_pos;
        if (ilen <= 0 || rel0 < 0 || rel0 + ilen > toks_len || ilen > max_batch_toks) {
          ++idx;
          continue;
        }
        if (n_b > 0 && m_tot + ilen > max_batch_toks) break;
        const int32_t off_b = m_tot;
        h_b_slot_ids_pinned[n_b] = slot_id;
        h_b_pos_pinned[n_b] = p0;
        for (int32_t s = 0; s < ilen; ++s) {
          h_step_toks_pinned[off_b + s] = toks_buf[rel0 + s];
          h_b_tok_bi_pinned[off_b + s] = n_b;
          h_b_tok_s_pinned[off_b + s] = s;
        }
        if (cfg.ple_layer_id >= 0) {
          auto& sh = slot_tok_hists[static_cast<size_t>(slot_id)];
          sh.clear();
          if (rel0 >= 2) {
            sh.push_back(toks_buf[rel0 - 2]);
            sh.push_back(toks_buf[rel0 - 1]);
          } else if (rel0 == 1) {
            sh.push_back(toks_buf[0]);
          }
          const int32_t sub_off[2] = {0, ilen};
          lookup_ple_batch_slots_ragged(1, sub_off, &slot_id,
                                        h_step_toks_pinned + off_b,
                                        h_ple_emb_pinned + static_cast<size_t>(off_b) * ple_dim);
        }
        m_tot += ilen;
        ++n_b;
        h_b_tok_off_pinned[n_b] = m_tot;
        ++idx;
      }
      if (n_b == 0 || m_tot <= 0) break;

      if (cfg.ple_layer_id >= 0) {
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned,
                                   static_cast<size_t>(m_tot) * ple_dim * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned,
                                 static_cast<size_t>(m_tot) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned,
                                 static_cast<size_t>(n_b) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned,
                                 static_cast<size_t>(n_b) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned,
                                 static_cast<size_t>(n_b + 1) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned,
                                 static_cast<size_t>(m_tot) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned,
                                 static_cast<size_t>(m_tot) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));

      PhotonPassCtx pctx4{};
      pctx4.mode = 4;
      pctx4.slot_id = slot_id;
      pctx4.compress_factor = static_cast<int32_t>(photon.hdr.compress_factor);
      pctx4.d_gdn_anchor = photon.d_gdn_anchor;
      enqueue_cuda_forward_batch(m_tot, /*lm_mode=*/2, /*save_verify_bufs=*/false, /*save_mtp_rin=*/false,
                                 /*batch_seqs=*/true, /*seqs_S=*/0, /*tree_alt_start=*/0,
                                 /*qsa_sparse_prefill=*/false, /*ragged_B=*/n_b,
                                 h_b_tok_off_pinned, h_b_slot_ids_pinned, /*host_start_pos=*/-1, h_b_pos_pinned,
                                 nullptr, nullptr, /*loop_T_override=*/1, /*d_tree_alt_start=*/nullptr,
                                 /*loop_half_mode=*/0, &pctx4);
      total_toks_refreshed += m_tot;
    }

    slot_tok_hists[static_cast<size_t>(slot_id)].swap(saved_hist);
    return total_toks_refreshed;
  }

  // [LANE-E] Strictly Opt-In Post-L2 PHOTON v5 (C=4 & C=8 Prefill Turbo + Native NVFP4 Skip-KV +
  // Tri-Criterion QSA / FP16-TC k-NN Novelty / L2 Anomaly Spike Selection + Batched Stage-3b +
  // Sub-Window 1,008-tok Pinned Adaptive-R + Zero-Replay Dynamic C=8/C=4/C=1 Routing + Decode LazyPHOTON)
  int32_t cuda_slot_prefill_photon_ex(int32_t slot_id, const int32_t* toks, int32_t n_toks,
                                      int32_t start_pos, float adaptive_r_override, int32_t force_c4,
                                      int32_t* out_first_tok, float* out_logits) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (slot_id < 0 || slot_id >= kMaxBatchSlots || !toks || n_toks <= 0 || start_pos < 0 ||
        start_pos + n_toks > cfg.max_context) {
      return 0;
    }
    ensure_cuda_batch_pool(slot_id + 1);
    const int32_t total_end = start_pos + n_toks;
    const int32_t exact_chunk = std::max<int32_t>(64, std::min<int32_t>(scratch_max_m, prefill_chunk_m));

    auto run_exact_chunked = [&](int32_t pos_from, int32_t count, bool emit_head) -> bool {
      int32_t done = 0;
      while (done < count) {
        const int32_t c = std::min<int32_t>(exact_chunk, count - done);
        const bool is_last = (done + c == count);
        const int32_t cur_p = pos_from + done;
        const int32_t offs[2] = {0, c};
        const int32_t rc = cuda_slot_prefill_batch(
            1, &slot_id, toks + (cur_p - start_pos), offs, &cur_p,
            (emit_head && is_last) ? out_first_tok : nullptr,
            (emit_head && is_last) ? out_logits : nullptr);
        if (rc <= 0) return false;
        done += c;
      }
      return true;
    };

    // Disarm any previous decode-lazy tracking on this slot before starting a new prefill
    if (photon.loaded && slot_id < kPhotonLazyMaxSlots && photon.lazy_slots[slot_id].active) {
      photon.lazy_slots[slot_id].clear();
      if (photon.d_exact_blk_mask && photon.blk_excess_cap > 0) {
        CUDA_CHECK(cudaMemsetAsync(
            photon.d_exact_blk_mask + static_cast<size_t>(slot_id) * static_cast<size_t>(photon.blk_excess_cap),
            1, static_cast<size_t>(photon.blk_excess_cap), stream));
      }
    }

    // Guard: fall back cleanly to exact 0.0 KL prefill if PHOTON unloaded, looped T>1, non-NVFP4 KV, or short suffix
    if (!photon.loaded || !use_batch_nvfp4_kv || !d_b_kv_k_f8 || !d_b_kv_ksc_f4 ||
        get_slot_loop_passes(slot_id) != 1 || n_toks < photon.threshold || n_toks < 2048) {
      return run_exact_chunked(start_pos, n_toks, (out_first_tok != nullptr || out_logits != nullptr)) ? 1 : 0;
    }

    // Per-request C=4 selection via RAII weight view (zero global mutation, always restores primary on return!)
    const bool req_force_c4 = (force_c4 != 0 && photon.c4_loaded);
    PhotonAdapter::ScopedWeightSelect req_c4_guard(photon, req_force_c4);

    // Set dynamic YaRN once upfront for the full context length and map all VMM KV pages before Stage 0!
    if (dynamic_yarn_enabled && start_pos == 0 &&
        static_cast<size_t>(slot_id) < slot_yarn_factors.size() &&
        static_cast<float>(total_end) > orig_max_pos * slot_yarn_factors[static_cast<size_t>(slot_id)]) {
      set_slot_yarn_for_ctx(slot_id, total_end);
    }
    if (!ensure_slot_kv_mapped(slot_id, total_end + 64)) return 0;
    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    ensure_wy64_scratch();

    const int32_t ph_C    = static_cast<int32_t>(photon.hdr.compress_factor);
    const int32_t front_a = std::max<int32_t>(512, std::min<int32_t>(4096, photon.front_anchor)) & ~7;
    const int32_t tail_e  = std::max<int32_t>(1024, std::min<int32_t>(4096, photon.tail_exact));

    // STAGE 0: Protected Exact Front Anchor (configurable front_anchor, aligned to 8)
    static const bool ph_prof = (getenv("STRATA_PHOTON_PROF") && atoi(getenv("STRATA_PHOTON_PROF")) != 0);
    static const bool no_photon_anom = (getenv("STRATA_NO_PHOTON_ANOM") && atoi(getenv("STRATA_NO_PHOTON_ANOM")) != 0);
    auto ph_sync_ms = [&]() -> double {
      if (!ph_prof) return 0.0;
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const double t_ph0 = ph_sync_ms();
    int32_t eff_start = start_pos;
    const int32_t sink_target = std::max<int32_t>(front_a, (start_pos + 7) & ~7);
    if (eff_start < sink_target && (total_end - sink_target) >= tail_e + 48) {
      if (!run_exact_chunked(eff_start, sink_target - eff_start, false)) return 0;
      eff_start = sink_target;
    } else if ((eff_start & 7) != 0) {
      const int32_t align_to = (eff_start + 7) & ~7;
      if (total_end - align_to >= tail_e + 48) {
        if (!run_exact_chunked(eff_start, align_to - eff_start, false)) return 0;
        eff_start = align_to;
      }
    }

    const int32_t M_rem = total_end - eff_start;
    constexpr int32_t kAlignUnit = 48; // 6 x C=8 or 12 x C=4 chunks = 12 QSA 4-tok blocks
    const int32_t N_pre  = (M_rem >= tail_e + kAlignUnit) ? (kAlignUnit * ((M_rem - tail_e) / kAlignUnit)) : 0;
    const int32_t N_tail = M_rem - N_pre;
    if (N_pre <= 0) {
      return run_exact_chunked(eff_start, M_rem, (out_first_tok != nullptr || out_logits != nullptr)) ? 1 : 0;
    }

    const int32_t hc_dim   = cfg.hc_count * cfg.hidden;
    const int32_t ple_dim  = cfg.ple_n_heads * cfg.ple_head_dim;
    const int32_t conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_seq   = std::max<size_t>(1, static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
    const size_t gdn_c_lay = std::max<size_t>(1, static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * gdn_c_lay);
    const size_t gdn_s_lay = std::max<size_t>(1, static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim);
    const size_t gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * gdn_s_lay);
    const size_t qsa_r_seq = std::max<size_t>(1, static_cast<size_t>(std::max<int32_t>(1, qsa_n_full)) * kBatchQsaRawRing * 128);

    // Count linear layers inside L0..L2 for fast content-adaptive R-ratio rollback
    int32_t n_lin_02 = 0;
    for (int32_t l = 0; l < std::min<int32_t>(3, cfg.n_layers); ++l) {
      if (!layers[static_cast<size_t>(l)].is_full) {
        n_lin_02 = std::max<int32_t>(n_lin_02, layers[static_cast<size_t>(l)].state_index + 1);
      }
    }

    // Snapshot stationary 30-layer GDN state right after Stage 0 for Stage-3b & Decode-Lazy exact refresh!
    flush_pending_gdn_slot(slot_id);
    k_photon_bf16_to_f16<<<static_cast<uint32_t>((gdn_s_seq + 255) / 256), 256, 0, stream>>>(
        d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq, photon.d_gdn_anchor, gdn_s_seq);
    photon.anchor_owner_slot = slot_id;
    if (photon.decode_lazy && slot_id < kPhotonLazyMaxSlots) {
      auto& ls = photon.lazy_slots[slot_id];
      ls.h_gdn_anchor.resize(gdn_s_seq);
      CUDA_CHECK(cudaMemcpyAsync(ls.h_gdn_anchor.data(), photon.d_gdn_anchor,
                                 gdn_s_seq * sizeof(__half), cudaMemcpyDeviceToHost, stream));
    }

    // Helper: pack single-slot ragged metadata and invoke enqueue_cuda_forward_batch (no logits, no df2/MTP)
    auto launch_single_slot_fwd = [&](const int32_t* tok_ptr, int32_t M_run, int32_t abs_pos0,
                                      bool need_ple, const PhotonPassCtx* pctx) {
      h_b_tok_off_pinned[0] = 0;
      h_b_tok_off_pinned[1] = M_run;
      h_b_slot_ids_pinned[0] = slot_id;
      h_b_pos_pinned[0] = abs_pos0;
      for (int32_t s = 0; s < M_run; ++s) {
        if (tok_ptr) h_step_toks_pinned[s] = tok_ptr[s];
        h_b_tok_bi_pinned[s] = 0;
        h_b_tok_s_pinned[s] = s;
      }
      if (need_ple && cfg.ple_layer_id >= 0 && tok_ptr != nullptr) {
        lookup_ple_batch_slots_ragged(1, h_b_tok_off_pinned, &slot_id, h_step_toks_pinned, h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(M_run) * ple_dim * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }
      if (tok_ptr != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      enqueue_cuda_forward_batch(M_run, /*lm_mode=*/2, /*save_verify_bufs=*/false, /*save_mtp_rin=*/false,
                                 /*batch_seqs=*/true, /*seqs_S=*/0, /*tree_alt_start=*/0,
                                 /*qsa_sparse_prefill=*/false, /*ragged_B=*/1,
                                 h_b_tok_off_pinned, &slot_id, /*host_start_pos=*/-1, &abs_pos0,
                                 nullptr, nullptr, /*loop_T_override=*/1, /*d_tree_alt_start=*/nullptr,
                                 /*loop_half_mode=*/0, pctx);
    };

    const int32_t blk_lo = eff_start >> 2;
    const int32_t blk_hi = std::min<int32_t>(photon.blk_excess_cap, (eff_start + N_pre) >> 2);
    const int32_t n_blks_pre = std::max<int32_t>(0, blk_hi - blk_lo);
    std::vector<uint8_t> h_exact_mask(static_cast<size_t>(n_blks_pre), 0u);
    const int32_t n_tiles = N_pre / 48;
    const bool collect_sigs = (n_tiles >= 8 && n_tiles <= kPhotonMaxSigTiles && photon.d_tile_sigs != nullptr);
    const bool collect_anom = (!no_photon_anom && collect_sigs && photon.d_tile_anom != nullptr);
    std::vector<uint8_t> tile_exact(static_cast<size_t>(std::max<int32_t>(0, n_tiles)), 0u);
    std::vector<uint8_t> tile_force_exact(static_cast<size_t>(std::max<int32_t>(0, n_tiles)), 0u);

    // Per-request effective Adaptive-R & Dynamic C=8/C=4/C=1 routing thresholds (zero global mutation!)
    const float eff_adapt_r = (adaptive_r_override >= 0.0f) ? adaptive_r_override : photon.adaptive_r_thresh;
    const bool can_dyn_c4 =
        (!req_force_c4 && ph_C == 8 && photon.c4_loaded && photon.adaptive_r_c4 > 0.0f && adaptive_r_override != 0.0f);
    const float eff_adapt_r_c4 = can_dyn_c4 ? photon.adaptive_r_c4 : 0.0f;
    const bool have_r_bufs =
        (photon.d_subwin_rmsloss != nullptr && photon.h_subwin_rmsloss != nullptr && photon.ev_r_ready != nullptr);
    const bool use_adapt_r = ((eff_adapt_r > 0.0f || eff_adapt_r_c4 > 0.0f) && have_r_bufs);
    const bool track_r = ((use_adapt_r || ph_prof) && have_r_bufs);

    // STAGE 1 + STAGE 2: Macro-Windows (up to 8,160 toks = 170 x 48-tok tiles; clamped so M_c <= scratch_max_m)
    const double t_ph_s0_end = ph_sync_ms();
    double ms_s1 = 0.0, ms_s2 = 0.0;
    int32_t prof_adapt_ex = 0, prof_adapt_c4 = 0, prof_subwin_boost = 0, prof_n_wins = 0;
    double prof_r_sum = 0.0, prof_r_max = 0.0;
    const int32_t min_route_C = can_dyn_c4 ? 4 : ph_C;
    const int32_t max_win = std::min<int32_t>(kPhotonMaxWinToks, std::max<int32_t>(48, ((scratch_max_m * min_route_C) / 48) * 48));
    const int32_t sub_cap = std::max<int32_t>(8, std::min<int32_t>(scratch_max_m, prefill_chunk_m) & ~7);

    for (int32_t rel = 0; rel < N_pre; ) {
      const int32_t win = std::min<int32_t>(max_win, N_pre - rel);
      const int32_t M_c = win / ph_C;
      const int32_t win_abs_pos = eff_start + rel;

      size_t pre_win_hist_sz = slot_tok_hists[static_cast<size_t>(slot_id)].size();
      const bool need_l02_snap = (eff_adapt_r > 0.0f || (can_dyn_c4 && sub_cap < win));
      if (need_l02_snap) {
        if (n_lin_02 > 0) {
          CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_gdn_S, d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq,
                                     static_cast<size_t>(n_lin_02) * gdn_s_lay * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_gdn_conv, d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq,
                                     static_cast<size_t>(n_lin_02) * gdn_c_lay * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));
        }
        if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
          CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_ple_conv, d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq,
                                     ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
      }
      if (track_r) {
        CUDA_CHECK(cudaMemsetAsync(photon.d_subwin_rmsloss, 0,
                                   static_cast<size_t>(kPhotonMaxSubWins) * sizeof(float), stream));
      }

      // Stage 1: Exact L0 -> L1.ple -> L1 -> L2 + Post-L2 Collapse & C-RMSPool
      const double t_w0 = ph_sync_ms();
      for (int32_t sub_off = 0; sub_off < win; ) {
        const int32_t sub = std::min<int32_t>(sub_cap, win - sub_off);
        PhotonPassCtx pctx1{};
        pctx1.mode = 1;
        pctx1.slot_id = slot_id;
        pctx1.compress_factor = ph_C;
        launch_single_slot_fwd(toks + (win_abs_pos - start_pos) + sub_off, sub, win_abs_pos + sub_off, true, &pctx1);
        launch_photon_chunk_post_l2(photon, d_res_hc, sub, sub_off, cublas, stream,
                                    track_r ? photon.d_subwin_rmsloss : nullptr);
        sub_off += sub;
      }
      // Record lightweight pinned-R event BEFORE tile signature/anomaly kernel so CPU R-wait overlaps with GPU!
      if (track_r) {
        if (!photon.subwin_r_mapped) {
          CUDA_CHECK(cudaMemcpyAsync(photon.h_subwin_rmsloss, photon.d_subwin_rmsloss,
                                     static_cast<size_t>(kPhotonMaxSubWins) * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream));
        }
        CUDA_CHECK(cudaEventRecord(photon.ev_r_ready, stream));
      }
      if (collect_sigs && (win % 48) == 0) {
        const int32_t w_tiles = win / 48;
        const int32_t t_base = rel / 48;
        k_photon_pool_tile48_sigs<<<w_tiles, 256, 0, stream>>>(
            photon.d_hbar,
            photon.d_tile_sigs + static_cast<size_t>(t_base) * 512,
            w_tiles,
            collect_anom ? (photon.d_tile_anom + t_base) : nullptr);
      }
      const double t_w1 = ph_sync_ms();
      ms_s1 += (t_w1 - t_w0);

      // Sub-Window (1,008-tok) Adaptive-R & 3-Tier Dynamic Multi-Rate Routing (C=8 / C=4 / C=1)
      bool route_win_c4 = false;
      if (track_r) {
        CUDA_CHECK(cudaEventSynchronize(photon.ev_r_ready));
        const int32_t n_subwins = std::min<int32_t>(
            kPhotonMaxSubWins, (win + kPhotonSubWinToks - 1) / kPhotonSubWinToks);
        float win_r_sum = 0.0f;
        for (int32_t sw = 0; sw < n_subwins; ++sw) win_r_sum += photon.h_subwin_rmsloss[sw];
        const float win_mean_R = win_r_sum / static_cast<float>(std::max<int32_t>(1, M_c));
        prof_r_sum += static_cast<double>(win_mean_R);
        if (static_cast<double>(win_mean_R) > prof_r_max) prof_r_max = static_cast<double>(win_mean_R);
        prof_n_wins += 1;

        if (eff_adapt_r > 0.0f && win_mean_R > eff_adapt_r) {
          // Whole macro-window exceeded threshold -> rollback L0..L2 and run 100% exact C=1!
          if (n_lin_02 > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq, photon.d_snap_gdn_S,
                                       static_cast<size_t>(n_lin_02) * gdn_s_lay * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq, photon.d_snap_gdn_conv,
                                       static_cast<size_t>(n_lin_02) * gdn_c_lay * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
          }
          if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
            CUDA_CHECK(cudaMemcpyAsync(d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq, photon.d_snap_ple_conv,
                                       ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
          slot_tok_hists[static_cast<size_t>(slot_id)].resize(pre_win_hist_sz);
          if (!run_exact_chunked(win_abs_pos, win, false)) return 0;
          const int32_t b_w0 = rel >> 2;
          const int32_t b_w1 = std::min<int32_t>(n_blks_pre, (rel + win) >> 2);
          for (int32_t b = b_w0; b < b_w1; ++b) h_exact_mask[static_cast<size_t>(b)] = 1u;
          for (int32_t t = rel / 48; t < (rel + win) / 48 && t < n_tiles; ++t) tile_exact[static_cast<size_t>(t)] = 1u;
          prof_adapt_ex += 1;
          ms_s2 += (ph_sync_ms() - t_w1);
          rel += win;
          continue;
        }

        // Sub-window boost: if specific 1,008-tok sub-windows exceed eff_adapt_r inside an otherwise calm window,
        // boost those exact sub-windows directly into Stage-3b exact refresh (tile_force_exact)!
        if (eff_adapt_r > 0.0f) {
          for (int32_t sw = 0; sw < n_subwins; ++sw) {
            const int32_t sw_tok0 = sw * kPhotonSubWinToks;
            const int32_t sw_tok1 = std::min<int32_t>(win, sw_tok0 + kPhotonSubWinToks);
            const int32_t sw_chunks = std::max<int32_t>(1, (sw_tok1 - sw_tok0) / ph_C);
            const float sw_mean_R = photon.h_subwin_rmsloss[sw] / static_cast<float>(sw_chunks);
            if (sw_mean_R > eff_adapt_r) {
              const int32_t t_sw0 = (rel + sw_tok0) / 48;
              const int32_t t_sw1 = std::min<int32_t>(n_tiles, (rel + sw_tok1 + 47) / 48);
              for (int32_t t = t_sw0; t < t_sw1; ++t) tile_force_exact[static_cast<size_t>(t)] = 1u;
              prof_subwin_boost += 1;
            }
          }
        }

        // Dynamic C=8 -> C=4 mid-tier routing: adaptive_r_c4 <= win_mean_R <= adaptive_r_thresh
        if (can_dyn_c4 && win_mean_R >= eff_adapt_r_c4) {
          route_win_c4 = true;
        }
      }

      // Register compressed window tokens in suffix cache so decode speculation sees the full prompt
      if (static_cast<size_t>(slot_id) < slot_suffix_caches.size()) {
        auto& sc = slot_suffix_caches[static_cast<size_t>(slot_id)];
        const int32_t base_idx = win_abs_pos - start_pos;
        for (int32_t i = 0; i < win; ++i) {
          const int32_t tk = toks[base_idx + i];
          if (tk >= 0) sc.push_token(tk);
        }
      }

      // Stage 2: Coarse 1/C-Rate L3..L39 Sweep (GDN jump-step gates + HFP5 Skip-KV NVFP4 + Coarse QSA!)
      if (route_win_c4) {
        PhotonAdapter::ScopedWeightSelect win_c4_guard(photon, true);
        const int32_t M_c4 = win / 4;
        if (sub_cap >= win) {
          // Zero-replay C=4 upgrade: d_res_hc STILL holds all exact post-L2 states for all `win` tokens!
          // Re-pools directly at C=4 in ~0.1ms with ZERO L0..L2 replay!
          launch_photon_repool_c4_from_streams(photon, d_res_hc, win, stream);
        } else {
          if (n_lin_02 > 0) {
            CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq, photon.d_snap_gdn_S,
                                       static_cast<size_t>(n_lin_02) * gdn_s_lay * sizeof(__nv_bfloat16),
                                       cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq, photon.d_snap_gdn_conv,
                                       static_cast<size_t>(n_lin_02) * gdn_c_lay * sizeof(float),
                                       cudaMemcpyDeviceToDevice, stream));
          }
          if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
            CUDA_CHECK(cudaMemcpyAsync(d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq, photon.d_snap_ple_conv,
                                       ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
          }
          slot_tok_hists[static_cast<size_t>(slot_id)].resize(pre_win_hist_sz);
          for (int32_t sub_off = 0; sub_off < win; ) {
            const int32_t sub = std::min<int32_t>(sub_cap, win - sub_off);
            PhotonPassCtx pctx1_c4{};
            pctx1_c4.mode = 1;
            pctx1_c4.slot_id = slot_id;
            pctx1_c4.compress_factor = 4;
            launch_single_slot_fwd(toks + (win_abs_pos - start_pos) + sub_off, sub, win_abs_pos + sub_off, true, &pctx1_c4);
            launch_photon_chunk_post_l2(photon, d_res_hc, sub, sub_off, cublas, stream, nullptr);
            sub_off += sub;
          }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_res_hc, photon.d_coarse,
                                   static_cast<size_t>(M_c4) * hc_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        PhotonPassCtx pctx2{};
        pctx2.mode = 2;
        pctx2.slot_id = slot_id;
        pctx2.win_base_pos = win_abs_pos;
        pctx2.win_tokens = win;
        pctx2.compress_factor = 4;
        pctx2.d_hbar2 = photon.d_hbar;
        launch_single_slot_fwd(nullptr, M_c4, win_abs_pos, false, &pctx2);
        prof_adapt_c4 += 1;
      } else {
        CUDA_CHECK(cudaMemcpyAsync(d_res_hc, photon.d_coarse,
                                   static_cast<size_t>(M_c) * hc_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        PhotonPassCtx pctx2{};
        pctx2.mode = 2;
        pctx2.slot_id = slot_id;
        pctx2.win_base_pos = win_abs_pos;
        pctx2.win_tokens = win;
        pctx2.compress_factor = ph_C;
        pctx2.d_hbar2 = photon.d_hbar;
        launch_single_slot_fwd(nullptr, M_c, win_abs_pos, false, &pctx2);
      }
      const double t_w2 = ph_sync_ms();
      ms_s2 += (t_w2 - t_w1);

      rel += win;
    }

    // STAGE 3a/3b/3c: Exact Tail + Tri-Criterion (Score-Weighted QSA + FP16-TC k-NN Novelty + L2 Anomaly Spike)
    //                 + Sub-Window Boost Batched Refresh + Final Logits/DFlash2!
    const double t_s3_0 = ph_sync_ms();
    int32_t prof_n_isl = 0, prof_isl_toks = 0;
    double ms_s3b = 0.0;
    const int32_t tail_pos = eff_start + N_pre;
    const int32_t N_probe = 256;
    const int32_t N_tail_pre = N_tail - N_probe;
    if (N_tail_pre > 0) {
      if (!run_exact_chunked(tail_pos, N_tail_pre, false)) return 0;
    }

    bool any_force_exact = false;
    for (uint8_t f : tile_force_exact) {
      if (f != 0u) { any_force_exact = true; break; }
    }
    const int32_t saved_pos = total_end - N_probe;
    const bool do_lazy_refresh =
        ((photon.lazy_spans > 0 || any_force_exact) && qsa_loaded && qsa_enabled &&
         N_pre >= 48 && blk_hi > blk_lo && N_probe <= scratch_max_m);

    if (do_lazy_refresh) {
      // Snapshot recurrent state + QSA raw ring + PLE token history at saved_pos (O(1) swap!)
      CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_gdn_S, d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq,
                                 gdn_s_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_gdn_conv, d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq,
                                 gdn_c_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
        CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_ple_conv, d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq,
                                   ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      if (d_b_qsa_raw_k) {
        CUDA_CHECK(cudaMemcpyAsync(photon.d_snap_qsa_raw, d_b_qsa_raw_k + static_cast<size_t>(slot_id) * qsa_r_seq,
                                   qsa_r_seq * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      }
      std::vector<int32_t> saved_hist;
      saved_hist.swap(slot_tok_hists[static_cast<size_t>(slot_id)]);
      {
        const size_t keep = std::min<size_t>(4, saved_hist.size());
        slot_tok_hists[static_cast<size_t>(slot_id)].assign(saved_hist.end() - keep, saved_hist.end());
      }

      // Stage 3a: Exact probe forward on final 256 tokens -> score-weighted QSA excess in [blk_lo, blk_hi)
      CUDA_CHECK(cudaMemsetAsync(photon.d_blk_excess + blk_lo, 0,
                                 static_cast<size_t>(blk_hi - blk_lo) * sizeof(float), stream));
      PhotonPassCtx pctx3{};
      pctx3.mode = 3;
      pctx3.slot_id = slot_id;
      pctx3.compress_factor = ph_C;
      pctx3.d_blk_excess = photon.d_blk_excess;
      pctx3.probe_blk_lo = blk_lo;
      pctx3.probe_blk_hi = blk_hi;
      launch_single_slot_fwd(toks + (saved_pos - start_pos), N_probe, saved_pos, true, &pctx3);

      // Compute bottom-up Post-L2 FP16-TC k-NN structural novelty (0.04 ms) in parallel on same stream before sync!
      const bool have_nov = (collect_sigs && photon.d_sim_mat != nullptr && photon.d_tile_nov != nullptr);
      const bool have_anom = collect_anom;
      if (have_nov) {
        const float one = 1.0f, zero = 0.0f;
        cublasSetStream(cublas, stream);
        for (int32_t t0 = 0; t0 < n_tiles; t0 += 128) {
          const int32_t t_cur = std::min<int32_t>(128, n_tiles - t0);
          cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                       n_tiles, t_cur, 512,
                       &one,
                       photon.d_tile_sigs, CUDA_R_16F, 512,
                       photon.d_tile_sigs + static_cast<size_t>(t0) * 512, CUDA_R_16F, 512,
                       &zero,
                       photon.d_sim_mat, CUDA_R_32F, n_tiles,
                       CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
          k_photon_knn8_novelty_score<<<t_cur, 256, 0, stream>>>(
              photon.d_sim_mat, photon.d_tile_nov + t0, t0, t_cur, n_tiles);
        }
      }

      std::vector<float> h_excess(static_cast<size_t>(blk_hi - blk_lo), 0.0f);
      std::vector<float> h_nov(have_nov ? static_cast<size_t>(n_tiles) : 0, 0.0f);
      std::vector<float> h_anom(have_anom ? static_cast<size_t>(n_tiles) : 0, 0.0f);
      CUDA_CHECK(cudaMemcpyAsync(h_excess.data(), photon.d_blk_excess + blk_lo,
                                 h_excess.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      if (have_nov) {
        CUDA_CHECK(cudaMemcpyAsync(h_nov.data(), photon.d_tile_nov,
                                   h_nov.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      if (have_anom) {
        CUDA_CHECK(cudaMemcpyAsync(h_anom.data(), photon.d_tile_anom,
                                   h_anom.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // Tri-Criterion Selection (55% QSA + 30% k-NN novelty + 15% L2 anomaly spike, or 65/35 with STRATA_NO_PHOTON_ANOM=1)
      // + Sub-Window Adaptive-R exact boost tiles!
      struct ScoredTile { float sc; int32_t tid; };
      std::vector<int32_t> sel_tids;
      sel_tids.reserve(static_cast<size_t>(photon.lazy_spans + 64));
      std::vector<uint8_t> picked(static_cast<size_t>(std::max<int32_t>(0, n_tiles)), 0u);

      // 1. Sub-window Adaptive-R boosted tiles (capped at 63 tiles = 3 x 1,008-tok sub-windows)
      constexpr int32_t kMaxBoostTiles = 63;
      int32_t boosted_n = 0;
      if (any_force_exact) {
        for (int32_t t = 0; t < n_tiles && boosted_n < kMaxBoostTiles; ++t) {
          if (tile_force_exact[static_cast<size_t>(t)] && !tile_exact[static_cast<size_t>(t)]) {
            picked[static_cast<size_t>(t)] = 1u;
            sel_tids.push_back(t);
            boosted_n += 1;
          }
        }
      }

      // 2. Budgeted lazy_spans selection across QSA / Novelty / L2 Anomaly Spike
      const int32_t budget = photon.lazy_spans;
      if (budget > 0) {
        std::vector<ScoredTile> qsa_scored;
        qsa_scored.reserve(static_cast<size_t>(n_tiles));
        for (int32_t t = 0; t < n_tiles; ++t) {
          if (tile_exact[static_cast<size_t>(t)] || picked[static_cast<size_t>(t)]) continue;
          const int32_t b0 = t * 12;
          if (b0 + 12 > static_cast<int32_t>(h_excess.size())) break;
          float sum_v = 0.0f, max_v = 0.0f;
          for (int32_t j = 0; j < 12; ++j) {
            const float v = h_excess[static_cast<size_t>(b0 + j)];
            sum_v += v;
            if (v > max_v) max_v = v;
          }
          const float comb = sum_v + 2.0f * max_v;
          if (comb > 0.0f) qsa_scored.push_back({comb, t});
        }
        std::sort(qsa_scored.begin(), qsa_scored.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.sc > b.sc; });

        int32_t used_budget = 0;
        const int32_t qsa_quota = (have_nov && have_anom)
            ? ((budget * 55 + 50) / 100)
            : (have_nov ? ((budget * 65 + 99) / 100)
                        : (have_anom ? ((budget * 85 + 50) / 100) : budget));
        const int32_t qsa_take = std::min<int32_t>(qsa_quota, static_cast<int32_t>(qsa_scored.size()));
        for (int32_t i = 0; i < qsa_take; ++i) {
          const int32_t tid = qsa_scored[static_cast<size_t>(i)].tid;
          picked[static_cast<size_t>(tid)] = 1u;
          sel_tids.push_back(tid);
          used_budget += 1;
        }

        // 15% L2 Anomaly Spike bucket (when enabled)
        if (have_anom && used_budget < budget) {
          std::vector<ScoredTile> anom_scored;
          anom_scored.reserve(static_cast<size_t>(n_tiles));
          for (int32_t t = 0; t < n_tiles; ++t) {
            if (tile_exact[static_cast<size_t>(t)] || picked[static_cast<size_t>(t)]) continue;
            if (h_anom[static_cast<size_t>(t)] > 0.0f) anom_scored.push_back({h_anom[static_cast<size_t>(t)], t});
          }
          std::sort(anom_scored.begin(), anom_scored.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.sc > b.sc; });
          const int32_t anom_quota = have_nov ? ((budget * 15 + 50) / 100) : (budget - used_budget);
          const int32_t anom_take = std::min<int32_t>(
              std::min<int32_t>(anom_quota, budget - used_budget),
              static_cast<int32_t>(anom_scored.size()));
          for (int32_t i = 0; i < anom_take; ++i) {
            const int32_t tid = anom_scored[static_cast<size_t>(i)].tid;
            picked[static_cast<size_t>(tid)] = 1u;
            sel_tids.push_back(tid);
            used_budget += 1;
          }
        }

        // Remaining ~30% (plus any unused QSA/anom overflow) -> FP16-TC k-NN Structural Novelty
        if (have_nov && used_budget < budget) {
          std::vector<ScoredTile> nov_scored;
          nov_scored.reserve(static_cast<size_t>(n_tiles));
          for (int32_t t = 0; t < n_tiles; ++t) {
            if (tile_exact[static_cast<size_t>(t)] || picked[static_cast<size_t>(t)]) continue;
            nov_scored.push_back({h_nov[static_cast<size_t>(t)], t});
          }
          std::sort(nov_scored.begin(), nov_scored.end(), [](const ScoredTile& a, const ScoredTile& b) { return a.sc > b.sc; });
          const int32_t take_nov = std::min<int32_t>(budget - used_budget, static_cast<int32_t>(nov_scored.size()));
          for (int32_t i = 0; i < take_nov; ++i) {
            const int32_t tid = nov_scored[static_cast<size_t>(i)].tid;
            picked[static_cast<size_t>(tid)] = 1u;
            sel_tids.push_back(tid);
            used_budget += 1;
          }
        }
      }
      std::sort(sel_tids.begin(), sel_tids.end());

      // Merge into disjoint 16-tok causal halo, 4-tok-aligned islands
      std::vector<std::pair<int32_t, int32_t>> islands;
      const int32_t max_isl_toks = std::min<int32_t>(scratch_max_m, 1024) & ~3;
      for (int32_t tid : sel_tids) {
        const int32_t w0 = eff_start + tid * 48;
        const int32_t w1 = eff_start + (tid + 1) * 48;
        const int32_t p0 = std::max<int32_t>(eff_start, (w0 - 16) & ~3);
        const int32_t p1 = std::min<int32_t>(eff_start + N_pre, (w1 + 3) & ~3);
        if (!islands.empty() && p0 <= islands.back().second && (p1 - islands.back().first) <= max_isl_toks) {
          islands.back().second = std::max(islands.back().second, p1);
        } else {
          islands.push_back({p0, p1});
        }
      }

      // Stage 3b: Restore exact state snapshot at saved_pos BEFORE mode==4 (mode==4 never writes GDN/conv/PLE/raw)
      CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_S + static_cast<size_t>(slot_id) * gdn_s_seq, photon.d_snap_gdn_S,
                                 gdn_s_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq, photon.d_snap_gdn_conv,
                                 gdn_c_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
        CUDA_CHECK(cudaMemcpyAsync(d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq, photon.d_snap_ple_conv,
                                   ple_seq * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      if (d_b_qsa_raw_k) {
        CUDA_CHECK(cudaMemcpyAsync(d_b_qsa_raw_k + static_cast<size_t>(slot_id) * qsa_r_seq, photon.d_snap_qsa_raw,
                                   qsa_r_seq * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      }
      slot_tok_hists[static_cast<size_t>(slot_id)].swap(saved_hist);

      const double t_s3b_0 = ph_sync_ms();
      prof_n_isl = static_cast<int32_t>(islands.size());
      prof_isl_toks = photon_run_batched_refresh(slot_id, toks, n_toks, start_pos, islands);
      ms_s3b = ph_sync_ms() - t_s3b_0;

      for (const auto& isl : islands) {
        const int32_t b0 = std::max<int32_t>(0, (isl.first >> 2) - blk_lo);
        const int32_t b1 = std::min<int32_t>(n_blks_pre, (isl.second >> 2) - blk_lo);
        for (int32_t b = b0; b < b1; ++b) h_exact_mask[static_cast<size_t>(b)] = 1u;
      }
    }

    // Arm Decode-Time LazyPHOTON Multi-Hop Exact Materialization for this slot!
    if (photon.decode_lazy && slot_id < kPhotonLazyMaxSlots && n_blks_pre > 0 &&
        photon.d_exact_blk_mask != nullptr && photon.d_unexact_blk_hits != nullptr) {
      auto& ls = photon.lazy_slots[slot_id];
      ls.active = true;
      ls.comp_start = eff_start;
      ls.comp_end = eff_start + N_pre;
      ls.prompt_start_pos = start_pos;
      ls.decode_steps = 0;
      ls.triggers_used = 0;
      ls.prompt_toks.assign(toks, toks + n_toks);
      ls.h_exact_mask = std::move(h_exact_mask);
      const size_t mask_off = static_cast<size_t>(slot_id) * static_cast<size_t>(photon.blk_excess_cap);
      CUDA_CHECK(cudaMemsetAsync(photon.d_exact_blk_mask + mask_off, 1,
                                 static_cast<size_t>(photon.blk_excess_cap), stream));
      CUDA_CHECK(cudaMemcpyAsync(photon.d_exact_blk_mask + mask_off + blk_lo, ls.h_exact_mask.data(),
                                 ls.h_exact_mask.size(), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemsetAsync(photon.d_unexact_blk_hits + mask_off, 0,
                                 static_cast<size_t>(photon.blk_excess_cap) * sizeof(uint32_t), stream));
    }

    // Final exact N_probe pass via cuda_slot_prefill_batch -> populates DFlash2 SWA KV, MTP, suffix cache & logits!
    const bool ok_final = run_exact_chunked(saved_pos, N_probe, (out_first_tok != nullptr || out_logits != nullptr));
    if (ok_final) df2_dyn_ctx_ingest_prefill(slot_id, toks, n_toks, start_pos);  // [W6-A] capture full prompt incl. compressed middle
    if (ok_final) sdl_hist_ingest_prefill(slot_id, toks, n_toks, start_pos);     // [W7-A]
    if (ph_prof) {
      const double t_end = ph_sync_ms();
      const double tot_ms = t_end - t_ph0;
      const double avg_r = (prof_n_wins > 0) ? (prof_r_sum / static_cast<double>(prof_n_wins)) : 0.0;
      fprintf(stderr,
              "[STRATA-PHOTON-PROF] C=%d n_toks=%d N_pre=%d tot=%.1fms (%.0f tok/s) | s0=%.1fms s1_l02=%.1fms s2_coarse=%.1fms s3_all=%.1fms (s3b=%.1fms isl=%d/%dtok adapt_c4=%d/%d adapt_ex=%d/%d subwin_boost=%d avg_R=%.4f max_R=%.4f)\n",
              ph_C, n_toks, N_pre, tot_ms, (tot_ms > 1e-3 ? static_cast<double>(n_toks) * 1000.0 / tot_ms : 0.0),
              t_ph_s0_end - t_ph0, ms_s1, ms_s2, t_end - t_s3_0, ms_s3b, prof_n_isl, prof_isl_toks,
              prof_adapt_c4, prof_n_wins, prof_adapt_ex, prof_n_wins, prof_subwin_boost, avg_r, prof_r_max);
    }
    return ok_final ? 1 : 0;
  }

  int32_t cuda_slot_prefill_photon(int32_t slot_id, const int32_t* toks, int32_t n_toks,
                                   int32_t start_pos, int32_t* out_first_tok, float* out_logits) {
    return cuda_slot_prefill_photon_ex(slot_id, toks, n_toks, start_pos, -1.0f, 0, out_first_tok, out_logits);
  }

  // Decode-Time LazyPHOTON Multi-Hop Exact Materialization Tick (fires on steps 2, 12, 22; max 3 triggers)
  int32_t cuda_slot_photon_lazy_tick(int32_t slot_id) {
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (!photon.loaded || !photon.decode_lazy || !qsa_loaded || !qsa_enabled ||
        slot_id < 0 || slot_id >= kPhotonLazyMaxSlots) {
      return 0;
    }
    auto& ls = photon.lazy_slots[slot_id];
    if (!ls.active || ls.triggers_used >= 3) return 0;
    ls.decode_steps += 1;
    if (ls.decode_steps != 1 && ls.decode_steps != 3 && ls.decode_steps != 8) return 0;

    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }

    const int32_t blk_lo = ls.comp_start >> 2;
    const int32_t blk_hi = std::min<int32_t>(photon.blk_excess_cap, ls.comp_end >> 2);
    const int32_t n_blks = blk_hi - blk_lo;
    if (n_blks <= 0 || static_cast<int32_t>(ls.h_exact_mask.size()) < n_blks) {
      ls.clear();
      return 0;
    }

    const size_t mask_off = static_cast<size_t>(slot_id) * static_cast<size_t>(photon.blk_excess_cap);
    std::vector<uint32_t> h_hits(static_cast<size_t>(n_blks), 0u);
    CUDA_CHECK(cudaMemcpyAsync(h_hits.data(), photon.d_unexact_blk_hits + mask_off + blk_lo,
                               static_cast<size_t>(n_blks) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemsetAsync(photon.d_unexact_blk_hits + mask_off + blk_lo, 0,
                               static_cast<size_t>(n_blks) * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t n_tiles = (ls.comp_end - ls.comp_start) / 48;
    struct HotTile { uint32_t hits; int32_t tid; };
    std::vector<HotTile> hot;
    hot.reserve(static_cast<size_t>(std::max<int32_t>(0, n_tiles)));
    for (int32_t t = 0; t < n_tiles; ++t) {
      const int32_t b0 = t * 12;
      if (b0 + 12 > n_blks) break;
      uint32_t sum_h = 0u;
      for (int32_t j = 0; j < 12; ++j) {
        if (ls.h_exact_mask[static_cast<size_t>(b0 + j)] == 0u) {
          sum_h += h_hits[static_cast<size_t>(b0 + j)];
        }
      }
      if (sum_h > 0u) hot.push_back({sum_h, t});
    }
    if (hot.empty()) return 0;

    std::sort(hot.begin(), hot.end(), [](const HotTile& a, const HotTile& b) { return a.hits > b.hits; });
    const int32_t pick_n = std::min<int32_t>(8, static_cast<int32_t>(hot.size()));
    std::vector<int32_t> sel_tids;
    sel_tids.reserve(static_cast<size_t>(pick_n));
    for (int32_t i = 0; i < pick_n; ++i) sel_tids.push_back(hot[static_cast<size_t>(i)].tid);
    std::sort(sel_tids.begin(), sel_tids.end());

    std::vector<std::pair<int32_t, int32_t>> islands;
    const int32_t max_isl_toks = std::min<int32_t>(scratch_max_m, 1024) & ~3;
    for (int32_t tid : sel_tids) {
      const int32_t w0 = ls.comp_start + tid * 48;
      const int32_t w1 = ls.comp_start + (tid + 1) * 48;
      const int32_t p0 = std::max<int32_t>(ls.comp_start, (w0 - 16) & ~3);
      const int32_t p1 = std::min<int32_t>(ls.comp_end, (w1 + 3) & ~3);
      if (!islands.empty() && p0 <= islands.back().second && (p1 - islands.back().first) <= max_isl_toks) {
        islands.back().second = std::max(islands.back().second, p1);
      } else {
        islands.push_back({p0, p1});
      }
    }
    if (islands.empty()) return 0;

    // Multi-slot safety: restore this slot's Stage-0 GDN anchor into photon.d_gdn_anchor if another slot overwrote it
    if (photon.anchor_owner_slot != slot_id && !ls.h_gdn_anchor.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(photon.d_gdn_anchor, ls.h_gdn_anchor.data(),
                                 ls.h_gdn_anchor.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
      photon.anchor_owner_slot = slot_id;
    }

    const int32_t refreshed_toks = photon_run_batched_refresh(
        slot_id, ls.prompt_toks.data(),
        static_cast<int32_t>(ls.prompt_toks.size()),
        ls.prompt_start_pos, islands);
    if (std::getenv("STRATA_PHOTON_PROF") != nullptr) {
      fprintf(stderr, "[STRATA-PHOTON-LAZY] slot=%d step=%d trig=%d isl=%zu/%dtok top_hits=%u\n",
              slot_id, ls.decode_steps, ls.triggers_used + 1, islands.size(), refreshed_toks, hot[0].hits);
    }

    for (const auto& isl : islands) {
      const int32_t b0 = std::max<int32_t>(0, (isl.first >> 2) - blk_lo);
      const int32_t b1 = std::min<int32_t>(n_blks, (isl.second >> 2) - blk_lo);
      for (int32_t b = b0; b < b1; ++b) ls.h_exact_mask[static_cast<size_t>(b)] = 1u;
    }
    CUDA_CHECK(cudaMemcpyAsync(photon.d_exact_blk_mask + mask_off + blk_lo, ls.h_exact_mask.data(),
                               static_cast<size_t>(n_blks), cudaMemcpyHostToDevice, stream));
    ls.triggers_used += 1;
    const int32_t n_refreshed = static_cast<int32_t>(islands.size());
    if (ls.triggers_used >= 3) {
      // Free host buffers once all 3 multi-hop decode refreshes are exhausted
      ls.active = false;
      ls.prompt_toks.clear();
      ls.h_exact_mask.clear();
      ls.h_gdn_anchor.clear();
      CUDA_CHECK(cudaMemsetAsync(photon.d_exact_blk_mask + mask_off, 1,
                                 static_cast<size_t>(photon.blk_excess_cap), stream));
    }
    return n_refreshed;
  }

  // [LANE-E] Enntity Distillation Teacher & Coarse Trace Extractor v2 (adds exact post-RoPE Q_ex & idxQ_ex probes!)
  int32_t cuda_extract_photon_teacher_v2(
      const int32_t* toks, int32_t n_toks,
      int32_t compress_factor,
      uint16_t* out_hbar2_f16,
      uint16_t* out_qsa_k_ex_f16,
      uint16_t* out_qsa_v_ex_f16,
      uint16_t* out_qsa_idxk_ex_f16,
      uint16_t* out_qsa_kc_f16,
      uint16_t* out_qsa_vc_f16,
      uint16_t* out_qsa_idxkc_f16,
      uint16_t* out_gdn_qkv_c_f16,
      float*    out_gdn_ba_c_f32,
      uint16_t* out_gdn_S_ex_f16,
      float*    out_gdn_dt_a_f32,
      float*    out_qsa_knorm_f32,
      float*    out_qsa_idxknorm_f32,
      int32_t   n_q_probes,
      uint16_t* out_qsa_q_ex_f16,
      uint16_t* out_qsa_idxq_ex_f16) {
#if !STRATA_ENABLE_PHOTON_ENABLED
    (void)toks; (void)n_toks; (void)compress_factor;
    (void)out_hbar2_f16; (void)out_qsa_k_ex_f16; (void)out_qsa_v_ex_f16;
    (void)out_qsa_idxk_ex_f16; (void)out_qsa_kc_f16; (void)out_qsa_vc_f16;
    (void)out_qsa_idxkc_f16; (void)out_gdn_qkv_c_f16; (void)out_gdn_ba_c_f32;
    (void)out_gdn_S_ex_f16; (void)out_gdn_dt_a_f32; (void)out_qsa_knorm_f32;
    (void)out_qsa_idxknorm_f32; (void)n_q_probes; (void)out_qsa_q_ex_f16;
    (void)out_qsa_idxq_ex_f16;
    return -1;
#else
    if (dist_device_id >= 0) CUDA_CHECK(cudaSetDevice(dist_device_id));
    if (!toks || n_toks < 64 || n_toks > 4096 || (n_toks & 7) != 0) return -2;
    if (compress_factor != 4 && compress_factor != 8) return -3;
    if (!cfg.use_cuda) return -4;
    ensure_cuda_batch_pool(1);
    if (!use_batch_nvfp4_kv || !d_b_kv_k_f8 || !d_b_kv_ksc_f4) return -4;
    if (n_toks > scratch_max_m || n_toks + 64 > cfg.max_context) return -5;
    if (cfg.hidden != 2048 || cfg.hc_count != 4) return -6;

    if (batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      batch_async_tail_pending = false;
    }
    if (dynamic_yarn_enabled) set_slot_yarn_for_ctx(0, n_toks);
    if (!ensure_slot_kv_mapped(0, n_toks + 64)) return -7;
    ensure_wy64_scratch();

    const int32_t slot_id = 0;
    const int32_t M_c = n_toks / compress_factor;
    const int32_t hc_dim = cfg.hc_count * cfg.hidden;
    const int32_t ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
    const int32_t Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int32_t Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int32_t dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int32_t conv_dim = 2 * Hk * dk + Hv * dv;
    const size_t ple_seq   = std::max<size_t>(1, static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size);
    const size_t gdn_c_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * conv_dim * (cfg.gdn_conv_kernel - 1));
    const size_t gdn_s_lay = std::max<size_t>(1, static_cast<size_t>(Hv) * dk * dv);
    const size_t gdn_s_seq = std::max<size_t>(1, static_cast<size_t>(cfg.n_linear) * gdn_s_lay);

    // Reset slot 0 cleanly
    if (photon.loaded && photon.lazy_slots[0].active) {
      photon.lazy_slots[0].clear();
      if (photon.d_exact_blk_mask && photon.blk_excess_cap > 0) {
        CUDA_CHECK(cudaMemsetAsync(photon.d_exact_blk_mask, 1, static_cast<size_t>(photon.blk_excess_cap), stream));
      }
    }
    const int32_t prev_slot_lp = get_slot_loop_passes(slot_id);
    if (static_cast<size_t>(slot_id) < slot_loop_passes.size()) slot_loop_passes[slot_id] = 1;
    if (cfg.ple_layer_id >= 0 && d_b_ple_conv) {
      CUDA_CHECK(cudaMemsetAsync(d_b_ple_conv, 0, ple_seq * sizeof(float), stream));
    }
    if (d_b_gdn_conv) {
      CUDA_CHECK(cudaMemsetAsync(d_b_gdn_conv, 0, gdn_c_seq * sizeof(float), stream));
    }
    if (d_b_gdn_S) {
      CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S, 0, gdn_s_seq * sizeof(__nv_bfloat16), stream));
    }
    if (d_b_gdn_S_buf_idx) {
      CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S_buf_idx, 0, sizeof(int32_t), stream));
    }
    reset_pending_gdn_slot(slot_id);
    if (static_cast<size_t>(slot_id) < slot_rope_deltas.size()) slot_rope_deltas[slot_id] = 0;
    if (d_b_rope_delta && h_b_rope_delta_pinned) {
      h_b_rope_delta_pinned[slot_id] = 0;
      CUDA_CHECK(cudaMemcpyAsync(d_b_rope_delta, h_b_rope_delta_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    slot_tok_hists[slot_id].clear();

    // Allocate temporary GPU staging buffers (freed on scope exit -> 0 persistent VRAM)
    PhotonTeacherHook hook{};
    hook.compress_factor = compress_factor;
    hook.n_toks = n_toks;
    hook.M_c = M_c;
    hook.n_q_probes = std::max<int32_t>(0, std::min<int32_t>(n_toks, n_q_probes));
    hook.h_qsa_k_ex_f16 = out_qsa_k_ex_f16;
    hook.h_qsa_v_ex_f16 = out_qsa_v_ex_f16;
    hook.h_qsa_idxk_ex_f16 = out_qsa_idxk_ex_f16;
    hook.h_qsa_kc_f16 = out_qsa_kc_f16;
    hook.h_qsa_vc_f16 = out_qsa_vc_f16;
    hook.h_qsa_idxkc_f16 = out_qsa_idxkc_f16;
    hook.h_gdn_qkv_c_f16 = out_gdn_qkv_c_f16;
    hook.h_gdn_ba_c_f32 = out_gdn_ba_c_f32;
    hook.h_qsa_q_ex_f16 = out_qsa_q_ex_f16;
    hook.h_qsa_idxq_ex_f16 = out_qsa_idxq_ex_f16;

    const size_t q_probe_elems = static_cast<size_t>(hook.n_q_probes) * static_cast<size_t>(Hq * hd);
    const size_t cap_f16_elems = std::max<size_t>(
        std::max<size_t>(
            std::max<size_t>(static_cast<size_t>(n_toks) * static_cast<size_t>(Hkv * hd),
                             static_cast<size_t>(M_c) * static_cast<size_t>(conv_dim)),
            gdn_s_lay),
        q_probe_elems);
    auto free_hook_bufs = [&]() {
      if (hook.d_hbar2_tmp)  { cudaFree(hook.d_hbar2_tmp);  hook.d_hbar2_tmp = nullptr; }
      if (hook.d_coarse_tmp) { cudaFree(hook.d_coarse_tmp); hook.d_coarse_tmp = nullptr; }
      if (hook.d_cap_f16)    { cudaFree(hook.d_cap_f16);    hook.d_cap_f16 = nullptr; }
      if (hook.d_cap_ba_f32) { cudaFree(hook.d_cap_ba_f32); hook.d_cap_ba_f32 = nullptr; }
      if (static_cast<size_t>(slot_id) < slot_loop_passes.size()) slot_loop_passes[slot_id] = prev_slot_lp;
    };

    if (cudaMalloc(&hook.d_hbar2_tmp, static_cast<size_t>(n_toks) * 2048ULL * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&hook.d_coarse_tmp, static_cast<size_t>(M_c) * hc_dim * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&hook.d_cap_f16, cap_f16_elems * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&hook.d_cap_ba_f32, static_cast<size_t>(M_c) * static_cast<size_t>(2 * Hv) * sizeof(float)) != cudaSuccess) {
      free_hook_bufs();
      return -8;
    }

    auto run_slot0_fwd = [&](const int32_t* tok_ptr, int32_t M_run, bool need_ple, const PhotonPassCtx* pctx) {
      const int32_t pos0 = 0;
      h_b_tok_off_pinned[0] = 0;
      h_b_tok_off_pinned[1] = M_run;
      h_b_slot_ids_pinned[0] = slot_id;
      h_b_pos_pinned[0] = pos0;
      for (int32_t s = 0; s < M_run; ++s) {
        if (tok_ptr) h_step_toks_pinned[s] = tok_ptr[s];
        h_b_tok_bi_pinned[s] = 0;
        h_b_tok_s_pinned[s] = s;
      }
      if (need_ple && cfg.ple_layer_id >= 0 && tok_ptr != nullptr) {
        lookup_ple_batch_slots_ragged(1, h_b_tok_off_pinned, &slot_id, h_step_toks_pinned, h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(M_run) * ple_dim * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
      }
      if (tok_ptr != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(d_step_toks, h_step_toks_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, h_b_pos_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_off, h_b_tok_off_pinned, 2 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_bi, h_b_tok_bi_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_tok_s, h_b_tok_s_pinned, static_cast<size_t>(M_run) * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, stream));
      enqueue_cuda_forward_batch(M_run, /*lm_mode=*/2, /*save_verify_bufs=*/false, /*save_mtp_rin=*/false,
                                 /*batch_seqs=*/true, /*seqs_S=*/0, /*tree_alt_start=*/0,
                                 /*qsa_sparse_prefill=*/false, /*ragged_B=*/1,
                                 h_b_tok_off_pinned, &slot_id, /*host_start_pos=*/-1, &pos0,
                                 nullptr, nullptr, /*loop_T_override=*/1, /*d_tree_alt_start=*/nullptr,
                                 /*loop_half_mode=*/0, pctx);
    };

    // Pass A: Exact 40-layer forward on slot 0 from pos=0 -> populates exact KV/QSA blk_k + captures hbar2 & exact QSA K/V/IdxK/Q/IdxQ
    hook.is_coarse_pass = false;
    PhotonPassCtx pctxA{};
    pctxA.mode = 0;
    pctxA.slot_id = slot_id;
    pctxA.compress_factor = compress_factor;
    pctxA.teacher_hook = &hook;
    run_slot0_fwd(toks, n_toks, true, &pctxA);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    flush_pending_gdn_slot(slot_id);

    if (out_hbar2_f16 != nullptr) {
      CUDA_CHECK(cudaMemcpy(out_hbar2_f16, hook.d_hbar2_tmp,
                            static_cast<size_t>(n_toks) * 2048ULL * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    }
    const bool have_qsa_idx_cap = (qsa_loaded && qsa_enabled && batch_qsa_enabled && d_b_qsa_blk_k != nullptr);
    if (out_qsa_idxk_ex_f16 != nullptr && !have_qsa_idx_cap) {
      std::memset(out_qsa_idxk_ex_f16, 0, static_cast<size_t>(cfg.n_full) * n_toks * 128ULL * sizeof(uint16_t));
    }
    if (out_qsa_idxq_ex_f16 != nullptr && !have_qsa_idx_cap && hook.n_q_probes > 0) {
      std::memset(out_qsa_idxq_ex_f16, 0,
                  static_cast<size_t>(cfg.n_full) * static_cast<size_t>(hook.n_q_probes) * 512ULL * sizeof(uint16_t));
    }
    if (out_gdn_S_ex_f16 != nullptr) {
      for (int32_t si = 0; si < cfg.n_linear; ++si) {
        k_photon_bf16_to_f16<<<static_cast<uint32_t>((gdn_s_lay + 255) / 256), 256, 0, stream>>>(
            d_b_gdn_S + static_cast<size_t>(si) * gdn_s_lay, hook.d_cap_f16, gdn_s_lay);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(out_gdn_S_ex_f16 + static_cast<size_t>(si) * gdn_s_lay,
                              hook.d_cap_f16, gdn_s_lay * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      }
    }
    if (out_gdn_dt_a_f32 != nullptr) {
      for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& L = layers[static_cast<size_t>(l)];
        if (L.is_full || L.state_index < 0 || L.state_index >= cfg.n_linear) continue;
        float* dst = out_gdn_dt_a_f32 + static_cast<size_t>(L.state_index) * (2 * Hv);
        CUDA_CHECK(cudaMemcpy(dst,      L.ssm_dt, static_cast<size_t>(Hv) * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(dst + Hv, L.ssm_a,  static_cast<size_t>(Hv) * sizeof(float), cudaMemcpyDeviceToHost));
      }
    }
    if (out_qsa_knorm_f32 != nullptr) {
      for (int32_t l = 0; l < cfg.n_layers; ++l) {
        const auto& L = layers[static_cast<size_t>(l)];
        if (!L.is_full || L.state_index < 0 || L.state_index >= cfg.n_full) continue;
        CUDA_CHECK(cudaMemcpy(out_qsa_knorm_f32 + static_cast<size_t>(L.state_index) * hd,
                              L.attn_k_norm, static_cast<size_t>(hd) * sizeof(float), cudaMemcpyDeviceToHost));
      }
    }
    if (out_qsa_idxknorm_f32 != nullptr) {
      if (qsa_loaded) {
        for (int32_t fi = 0; fi < cfg.n_full && fi < static_cast<int32_t>(qsa_k_norm.size()); ++fi) {
          CUDA_CHECK(cudaMemcpy(out_qsa_idxknorm_f32 + static_cast<size_t>(fi) * 128,
                                qsa_k_norm[static_cast<size_t>(fi)], 128 * sizeof(float), cudaMemcpyDeviceToHost));
        }
      } else {
        std::memset(out_qsa_idxknorm_f32, 0, static_cast<size_t>(cfg.n_full) * 128ULL * sizeof(float));
      }
    }

    // Pass B: Coarse L3..L39 on M_c = n_toks / C chunks, teacher-forced against Pass-A exact KV cache in slot 0!
    const bool need_pass_b = (out_qsa_kc_f16 != nullptr || out_qsa_vc_f16 != nullptr ||
                              out_qsa_idxkc_f16 != nullptr || out_gdn_qkv_c_f16 != nullptr ||
                              out_gdn_ba_c_f32 != nullptr);
    if (need_pass_b) {
      const int32_t n_pre_lin = std::min<int32_t>(3, cfg.n_linear);
      if (out_gdn_qkv_c_f16 != nullptr) {
        std::memset(out_gdn_qkv_c_f16, 0,
                    static_cast<size_t>(n_pre_lin) * static_cast<size_t>(M_c) * conv_dim * sizeof(uint16_t));
      }
      if (out_gdn_ba_c_f32 != nullptr) {
        std::memset(out_gdn_ba_c_f32, 0,
                    static_cast<size_t>(n_pre_lin) * static_cast<size_t>(M_c) * (2 * Hv) * sizeof(float));
      }
      if (out_qsa_idxkc_f16 != nullptr && !have_qsa_idx_cap) {
        std::memset(out_qsa_idxkc_f16, 0,
                    static_cast<size_t>(cfg.n_full) * static_cast<size_t>(M_c) * 128ULL * sizeof(uint16_t));
      }
      // Reset slot 0 GDN state & conv state to 0 (pos=0), preserving Pass-A exact KV cache & blk_k!
      if (d_b_gdn_S) CUDA_CHECK(cudaMemsetAsync(d_b_gdn_S, 0, gdn_s_seq * sizeof(__nv_bfloat16), stream));
      if (d_b_gdn_conv) CUDA_CHECK(cudaMemsetAsync(d_b_gdn_conv, 0, gdn_c_seq * sizeof(float), stream));
      CUDA_CHECK(cudaMemcpyAsync(d_res_hc, hook.d_coarse_tmp,
                                 static_cast<size_t>(M_c) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
      hook.is_coarse_pass = true;
      PhotonPassCtx pctxB{};
      pctxB.mode = 2;
      pctxB.slot_id = slot_id;
      pctxB.win_base_pos = 0;
      pctxB.win_tokens = n_toks;
      pctxB.compress_factor = compress_factor;
      pctxB.d_hbar2 = hook.d_hbar2_tmp;
      pctxB.teacher_hook = &hook;
      run_slot0_fwd(nullptr, M_c, false, &pctxB);
      CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    free_hook_bufs();
    return 0;
#endif
  }

  // Enntity Distillation Teacher & Coarse Trace Extractor v1 (preserved intact for backwards compatibility)
  int32_t cuda_extract_photon_teacher(
      const int32_t* toks, int32_t n_toks,
      int32_t compress_factor,
      uint16_t* out_hbar2_f16,
      uint16_t* out_qsa_k_ex_f16,
      uint16_t* out_qsa_v_ex_f16,
      uint16_t* out_qsa_idxk_ex_f16,
      uint16_t* out_qsa_kc_f16,
      uint16_t* out_qsa_vc_f16,
      uint16_t* out_qsa_idxkc_f16,
      uint16_t* out_gdn_qkv_c_f16,
      float*    out_gdn_ba_c_f32,
      uint16_t* out_gdn_S_ex_f16,
      float*    out_gdn_dt_a_f32,
      float*    out_qsa_knorm_f32,
      float*    out_qsa_idxknorm_f32) {
    return cuda_extract_photon_teacher_v2(
        toks, n_toks, compress_factor,
        out_hbar2_f16,
        out_qsa_k_ex_f16, out_qsa_v_ex_f16, out_qsa_idxk_ex_f16,
        out_qsa_kc_f16, out_qsa_vc_f16, out_qsa_idxkc_f16,
        out_gdn_qkv_c_f16, out_gdn_ba_c_f32,
        out_gdn_S_ex_f16, out_gdn_dt_a_f32,
        out_qsa_knorm_f32, out_qsa_idxknorm_f32,
        0, nullptr, nullptr);
  }
#endif

  int32_t load_photon_ex(const char* hfp_path, int32_t threshold, int32_t lazy_spans,
                         int32_t front_anchor, int32_t tail_exact,
                         float adaptive_r_thresh, int32_t decode_lazy) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (cfg.use_cuda) {
      return cuda_load_photon_ex(hfp_path, threshold, lazy_spans, front_anchor, tail_exact,
                                 adaptive_r_thresh, decode_lazy);
    }
#else
    (void)hfp_path; (void)threshold; (void)lazy_spans; (void)front_anchor;
    (void)tail_exact; (void)adaptive_r_thresh; (void)decode_lazy;
#endif
    return -1;
  }

  int32_t load_photon(const char* hfp_path, int32_t threshold, int32_t lazy_spans) {
    return load_photon_ex(hfp_path, threshold, lazy_spans, -1, -1, -1.0f, -1);
  }

  // [LANE-E] Optional secondary C=4 adapter loader
  int32_t load_photon_c4(const char* hfp_c4_path, float adaptive_r_c4) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (cfg.use_cuda) return cuda_load_photon_c4(hfp_c4_path, adaptive_r_c4);
#else
    (void)hfp_c4_path; (void)adaptive_r_c4;
#endif
    return -1;
  }

  int32_t slot_photon_lazy_tick(int32_t slot_id) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (cfg.use_cuda) return cuda_slot_photon_lazy_tick(slot_id);
#else
    (void)slot_id;
#endif
    return 0;
  }

  // [LANE-E] Race-free per-request PHOTON prefill override (adaptive_r_override, force_c4)
  int32_t slot_prefill_photon_ex(int32_t slot_id, const int32_t* toks, int32_t n_toks,
                                 int32_t start_pos, float adaptive_r_override, int32_t force_c4,
                                 int32_t* out_first_tok, float* out_logits) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (cfg.use_cuda) {
      return cuda_slot_prefill_photon_ex(slot_id, toks, n_toks, start_pos,
                                         adaptive_r_override, force_c4, out_first_tok, out_logits);
    }
#else
    (void)adaptive_r_override; (void)force_c4;
#endif
    const int32_t offs[2] = {0, n_toks};
    return slot_prefill_batch(1, &slot_id, toks, offs, &start_pos, out_first_tok, out_logits);
  }

  int32_t slot_prefill_photon(int32_t slot_id, const int32_t* toks, int32_t n_toks,
                              int32_t start_pos, int32_t* out_first_tok, float* out_logits) {
    return slot_prefill_photon_ex(slot_id, toks, n_toks, start_pos, -1.0f, 0, out_first_tok, out_logits);
  }

  int32_t slot_prefill_batch(int32_t B, const int32_t* slot_ids, const int32_t* toks_flat,
                             const int32_t* tok_offsets, const int32_t* start_positions,
                             int32_t* out_first_toks, float* out_logits) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_slot_prefill_batch(B, slot_ids, toks_flat, tok_offsets, start_positions, out_first_toks, out_logits);
    }
#endif
    if (B <= 0 || B > kMaxBatchSlots || !slot_ids || !toks_flat || !tok_offsets || !start_positions) return 0;
    for (int32_t b = 0; b < B; ++b) {
      const int32_t sid = slot_ids[b];
      const int32_t off = tok_offsets[b];
      const int32_t len = tok_offsets[b + 1] - off;
      if (sid < 0 || sid >= kMaxBatchSlots || len <= 0) return 0;
      if (start_positions[b] == 0) {
        reset_state();
      } else {
        slot_to_single(sid, start_positions[b]);
      }
      float* lp = out_logits ? (out_logits + static_cast<size_t>(b) * cfg.vocab) : nullptr;
      const int32_t ft = prefill(toks_flat + off, len, start_positions[b], lp);
      if (out_first_toks) out_first_toks[b] = ft;
      single_to_slot(sid, start_positions[b] + len);
    }
    return B;
  }

  int32_t warmup_batch_graphs(int32_t max_slots, int32_t draft_k) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_warmup_batch_graphs(max_slots, draft_k);
    }
#endif
    (void)max_slots; (void)draft_k;
    return 0;
  }

  int32_t slot_pool_init(int32_t max_slots) {
    const int32_t cap = std::max<int32_t>(1, std::min<int32_t>(max_slots, kMaxBatchSlots));
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      ensure_cuda_batch_pool(cap);
      return batch_pool_cap;
    }
#endif
    if (cap > cpu_slot_cap) {
      cpu_slots.resize(static_cast<size_t>(cap));
      slot_tok_hists.resize(static_cast<size_t>(cap));
      slot_mtp_kv_len.resize(static_cast<size_t>(cap), -1);
      shadow_ensure_slots(cap);
      cpu_slot_cap = cap;
    }
    return cpu_slot_cap;
  }

  int32_t single_to_slot(int32_t slot_id, int32_t kv_len) {
    if (slot_id < 0 || slot_id >= kMaxBatchSlots) return -1;
#ifdef STRATA_GPU
    if (cfg.use_cuda) return cuda_single_to_slot(slot_id, kv_len);
#endif
    slot_pool_init(slot_id + 1);
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    if (has_mtp && klen > 0) {
      const int32_t target_kv = klen - 1;
      while (mtp_kv_len < target_kv && mtp_kv_len + 1 < static_cast<int32_t>(mtp_tok_hist.size()) &&
             mtp_kv_len < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
        cpu_mtp_step(mtp_tok_hist[static_cast<size_t>(mtp_kv_len + 1)],
                     cpu_mtp_rin_hist[static_cast<size_t>(mtp_kv_len)], mtp_kv_len, true, nullptr);
        mtp_kv_len += 1;
      }
    }
    auto& st = cpu_slots[static_cast<size_t>(slot_id)];
    st.tok_hist = tok_hist;
    st.ple_conv = cpu_ple_conv_state;
    st.gdn_conv = cpu_gdn_conv;
    st.gdn_S = cpu_gdn_S;
    st.kv_k = cpu_kv_k;
    st.kv_v = cpu_kv_v;
    if (has_mtp && klen > 0 && klen - 1 < static_cast<int32_t>(cpu_mtp_rin_hist.size()) && mtp_kv_len == klen - 1) {
      st.mtp_kv_len = klen - 1;
      st.mtp_kv_k = cpu_mtp_kv_k;
      st.mtp_kv_v = cpu_mtp_kv_v;
      st.mtp_rin_last = cpu_mtp_rin_hist[static_cast<size_t>(klen - 1)];
    } else {
      st.mtp_kv_len = -1;
    }
    slot_tok_hists[static_cast<size_t>(slot_id)] = tok_hist;
    set_slot_yarn_factor(slot_id, cur_single_yarn_factor);
    slot_mtp_kv_len[static_cast<size_t>(slot_id)] = st.mtp_kv_len;
    return 0;
  }

  int32_t slot_to_single(int32_t slot_id, int32_t kv_len) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) return cuda_slot_to_single(slot_id, kv_len);
#endif
    if (slot_id < 0 || slot_id >= cpu_slot_cap) return -1;
    const auto& st = cpu_slots[static_cast<size_t>(slot_id)];
    tok_hist = st.tok_hist;
    cpu_ple_conv_state = st.ple_conv;
    cpu_gdn_conv = st.gdn_conv;
    cpu_gdn_S = st.gdn_S;
    cpu_kv_k = st.kv_k;
    cpu_kv_v = st.kv_v;
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    if (has_mtp && klen > 0 && st.mtp_kv_len == klen - 1) {
      cpu_mtp_kv_k = st.mtp_kv_k;
      cpu_mtp_kv_v = st.mtp_kv_v;
      if (klen - 1 < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
        cpu_mtp_rin_hist[static_cast<size_t>(klen - 1)] = st.mtp_rin_last;
      }
      mtp_kv_len = st.mtp_kv_len;
    } else {
      mtp_kv_len = 0;
    }
    cur_pos = std::max<int32_t>(0, klen - 1);
    return 0;
  }

  int32_t slot_step_batch(int32_t B, const int32_t* slot_ids, const int32_t* toks, const int32_t* positions,
                          int32_t* out_next_toks, float* out_logits) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_slot_step_batch(B, slot_ids, toks, positions, out_next_toks, out_logits);
    }
#endif
    if (B <= 0 || B > kMaxBatchSlots || !slot_ids || !toks || !positions || !out_next_toks) return 0;
    for (int32_t b = 0; b < B; ++b) {
      if (slot_ids[b] < 0 || slot_ids[b] >= cpu_slot_cap) return 0;
    }
    CpuSlotState saved_single;
    saved_single.tok_hist = tok_hist;
    saved_single.ple_conv = cpu_ple_conv_state;
    saved_single.gdn_conv = cpu_gdn_conv;
    saved_single.gdn_S = cpu_gdn_S;
    saved_single.kv_k = cpu_kv_k;
    saved_single.kv_v = cpu_kv_v;
    for (int32_t b = 0; b < B; ++b) {
      auto& sl = cpu_slots[static_cast<size_t>(slot_ids[b])];
      sl.mtp_kv_len = -1;
      slot_mtp_kv_len[static_cast<size_t>(slot_ids[b])] = -1;
      tok_hist = sl.tok_hist;
      cpu_ple_conv_state = sl.ple_conv;
      cpu_gdn_conv = sl.gdn_conv;
      cpu_gdn_S = sl.gdn_S;
      cpu_kv_k = sl.kv_k;
      cpu_kv_v = sl.kv_v;
      float* lp = out_logits ? (out_logits + static_cast<size_t>(b) * cfg.vocab) : nullptr;
      out_next_toks[b] = cpu_step(toks[b], positions[b], lp);
      sl.tok_hist = tok_hist;
      sl.ple_conv = cpu_ple_conv_state;
      sl.gdn_conv = cpu_gdn_conv;
      sl.gdn_S = cpu_gdn_S;
      sl.kv_k = cpu_kv_k;
      sl.kv_v = cpu_kv_v;
      slot_tok_hists[static_cast<size_t>(slot_ids[b])] = tok_hist;
    }
    tok_hist = std::move(saved_single.tok_hist);
    cpu_ple_conv_state = std::move(saved_single.ple_conv);
    cpu_gdn_conv = std::move(saved_single.gdn_conv);
    cpu_gdn_S = std::move(saved_single.gdn_S);
    cpu_kv_k = std::move(saved_single.kv_k);
    cpu_kv_v = std::move(saved_single.kv_v);
    return B;
  }

  int32_t slot_spec_step_batch(int32_t B, const int32_t* slot_ids, const int32_t* cur_toks,
                               const int32_t* positions, int32_t draft_k,
                               int32_t* out_emitted, int32_t* out_counts,
                               const SlotSpecParams* slot_params = nullptr) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_slot_spec_step_batch(B, slot_ids, cur_toks, positions, draft_k, out_emitted, out_counts, slot_params);
    }
#endif
    (void)slot_params;
    if (B <= 0 || B > kMaxBatchSlots || draft_k < 0 || !slot_ids || !cur_toks || !positions || !out_emitted || !out_counts) return 0;
    for (int32_t b = 0; b < B; ++b) {
      if (slot_ids[b] < 0 || slot_ids[b] >= cpu_slot_cap) return 0;
    }
    const int32_t out_stride = draft_k + 1;
    int32_t K = std::min(draft_k, std::min(kMaxBatchDraftK, std::max<int32_t>(0, kMaxBatchVerM / B - 1)));
    bool mtp_ready = has_mtp && K > 0;
    for (int32_t b = 0; b < B && mtp_ready; ++b) {
      const auto& sl = cpu_slots[static_cast<size_t>(slot_ids[b])];
      if (positions[b] < 1 || sl.mtp_kv_len != positions[b] - 1 || sl.mtp_rin_last.empty()) {
        mtp_ready = false;
        break;
      }
      const int32_t avail = cfg.max_context - 1 - positions[b];
      if (avail < K) K = avail;
    }
    if (!mtp_ready || K <= 0) {
      int32_t tmp[kMaxBatchSlots]{};
      const int32_t rc = slot_step_batch(B, slot_ids, cur_toks, positions, tmp, nullptr);
      for (int32_t b = 0; b < rc; ++b) {
        out_emitted[b * out_stride] = tmp[b];
        out_counts[b] = 1;
      }
      return rc;
    }

    // Preserve single-seq CPU state
    CpuSlotState saved_single;
    saved_single.tok_hist = tok_hist;
    saved_single.ple_conv = cpu_ple_conv_state;
    saved_single.gdn_conv = cpu_gdn_conv;
    saved_single.gdn_S = cpu_gdn_S;
    saved_single.kv_k = cpu_kv_k;
    saved_single.kv_v = cpu_kv_v;
    saved_single.mtp_kv_k = cpu_mtp_kv_k;
    saved_single.mtp_kv_v = cpu_mtp_kv_v;

    for (int32_t b = 0; b < B; ++b) {
      auto& sl = cpu_slots[static_cast<size_t>(slot_ids[b])];
      tok_hist = sl.tok_hist;
      cpu_ple_conv_state = sl.ple_conv;
      cpu_gdn_conv = sl.gdn_conv;
      cpu_gdn_S = sl.gdn_S;
      cpu_kv_k = sl.kv_k;
      cpu_kv_v = sl.kv_v;
      cpu_mtp_kv_k = sl.mtp_kv_k;
      cpu_mtp_kv_v = sl.mtp_kv_v;

      // 1. Draft K tokens with MTP
      int32_t drafts[kMaxBatchDraftK]{};
      std::vector<float> r_d = sl.mtp_rin_last;
      int32_t d_in = cur_toks[b];
      for (int32_t j = 0; j < K; ++j) {
        std::vector<float> r_next;
        d_in = cpu_mtp_step(d_in, r_d, (positions[b] - 1) + j, false, &r_next);
        drafts[j] = d_in;
        r_d = std::move(r_next);
      }

      // 2. Verify [cur_toks[b], drafts[0..K-1]] with exact rollback
      std::vector<CpuStateSnap> snaps(static_cast<size_t>(K + 2));
      std::vector<std::vector<float>> rins(static_cast<size_t>(K + 1));
      snaps[0] = cpu_snapshot();
      int32_t preds[kMaxBatchDraftK + 1]{};
      preds[0] = cpu_step(cur_toks[b], positions[b], nullptr);
      rins[0] = cpu_last_res_hc;
      snaps[1] = cpu_snapshot();
      for (int32_t j = 0; j < K; ++j) {
        preds[j + 1] = cpu_step(drafts[j], positions[b] + j + 1, nullptr);
        rins[static_cast<size_t>(j + 1)] = cpu_last_res_hc;
        snaps[static_cast<size_t>(j + 2)] = cpu_snapshot();
      }
      int32_t m_acc = 1;
      out_emitted[b * out_stride + 0] = preds[0];
      for (int32_t j = 0; j < K; ++j) {
        if (preds[j] == drafts[j]) {
          out_emitted[b * out_stride + j + 1] = preds[j + 1];
          m_acc = j + 2;
        } else {
          break;
        }
      }
      if (m_acc < K + 1) cpu_restore(snaps[static_cast<size_t>(m_acc)]);
      out_counts[b] = m_acc;

      // 3. Catch up MTP KV for accepted tokens 0..m_acc-2 & save Rin[pos + m_acc - 1]
      for (int32_t s = 0; s < m_acc - 1; ++s) {
        cpu_mtp_step(out_emitted[b * out_stride + s], rins[static_cast<size_t>(s)], positions[b] + s, true, nullptr);
      }
      sl.tok_hist = tok_hist;
      sl.ple_conv = cpu_ple_conv_state;
      sl.gdn_conv = cpu_gdn_conv;
      sl.gdn_S = cpu_gdn_S;
      sl.kv_k = cpu_kv_k;
      sl.kv_v = cpu_kv_v;
      sl.mtp_kv_k = cpu_mtp_kv_k;
      sl.mtp_kv_v = cpu_mtp_kv_v;
      sl.mtp_rin_last = rins[static_cast<size_t>(m_acc - 1)];
      sl.mtp_kv_len = positions[b] + m_acc - 1;
      slot_tok_hists[static_cast<size_t>(slot_ids[b])] = tok_hist;
      slot_mtp_kv_len[static_cast<size_t>(slot_ids[b])] = sl.mtp_kv_len;

      stats.spec_rounds += 1;
      stats.spec_drafts_offered += K;
      stats.spec_drafts_accepted += (m_acc - 1);
    }

    tok_hist = std::move(saved_single.tok_hist);
    cpu_ple_conv_state = std::move(saved_single.ple_conv);
    cpu_gdn_conv = std::move(saved_single.gdn_conv);
    cpu_gdn_S = std::move(saved_single.gdn_S);
    cpu_kv_k = std::move(saved_single.kv_k);
    cpu_kv_v = std::move(saved_single.kv_v);
    cpu_mtp_kv_k = std::move(saved_single.mtp_kv_k);
    cpu_mtp_kv_v = std::move(saved_single.mtp_kv_v);
    return B;
  }

  // Save compact host-RAM snapshot of current single-seq state at length `kv_len` (for prefix caching!)
  int32_t prefix_save(int32_t kv_len) {
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    if (klen <= 0) return 0;
    if (kv_codec.mode() != neutr_kv_codec::CodecMode::OFF) {
      const int64_t cap = strata_slot_prefix_state_bytes_impl(this, -1, klen);
      if (cap > 0) {
        std::vector<uint8_t> tmp_ntlk(static_cast<size_t>(cap));
        const int64_t written = strata_slot_export_prefix_state_impl(
            this, -1, klen, tmp_ntlk.data(), cap);
        if (written > 0) {
          PrefixSnapshot snap;
          snap.kv_len = klen;
          snap.compressed_ntlk.assign(tmp_ntlk.data(), tmp_ntlk.data() + static_cast<size_t>(written));
          snap.compressed_ntlk.shrink_to_fit();
          const int hc_dim = cfg.hc_count * cfg.hidden;
#ifdef STRATA_GPU
          if (cfg.use_cuda) {
            if (single_last_res_hc_valid && d_single_last_res_hc) {
              snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
              CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_single_last_res_hc,
                                         static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              snap.last_argmax_tok = single_last_argmax_tok;
            }
          } else
#endif
          {
            if (single_last_res_hc_valid && static_cast<int>(cpu_last_res_hc.size()) == hc_dim) {
              snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
              memcpy(snap.last_res_hc.data(), cpu_last_res_hc.data(), static_cast<size_t>(hc_dim) * sizeof(float));
              snap.last_argmax_tok = single_last_argmax_tok;
            }
          }
          const int32_t id = next_snap_id++;
          prefix_snapshots.emplace(id, std::move(snap));
          return id;
        }
      }
    }
    PrefixSnapshot snap;
    snap.kv_len = klen;
    snap.mtp_kv_len = mtp_kv_len;
    snap.yarn_factor = cur_single_yarn_factor;
    snap.rope_delta = single_rope_delta;
    snap.loop_passes = cur_single_loop_passes;
    snap.loop_cd_omega = cur_single_loop_cd_omega;
    snap.tok_hist = tok_hist;
    snap.mtp_tok_hist = mtp_tok_hist;
    snap.mtp_rin_start = std::max<int32_t>(0, std::min<int32_t>(mtp_kv_len, klen));

    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_elems = (cfg.ple_layer_id >= 0)
        ? (static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size)
        : 0;
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_s_layer = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
    const size_t kv_hd_data = (cfg.use_cuda && use_nvfp4_kv) ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_bsc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_sc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads;

    snap.ple_conv.resize(ple_elems);
    snap.gdn_conv.resize(static_cast<size_t>(cfg.n_linear) * gdn_c_layer);
    if (cfg.use_cuda) snap.gdn_S_bf16.resize(static_cast<size_t>(cfg.n_linear) * gdn_s_layer);
    else              snap.gdn_S.resize(static_cast<size_t>(cfg.n_linear) * gdn_s_layer);
    snap.kv_is_nvfp4 = (cfg.use_cuda != 0) && use_nvfp4_kv;
    snap.kv_is_fp8   = (cfg.use_cuda != 0) && use_fp8_kv;
    snap.kv_is_fp16  = (cfg.use_cuda != 0) && use_fp16_kv;
    if (snap.kv_is_nvfp4) {
      snap.kv_k_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_v_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_ksc_f4.resize(static_cast<size_t>(cfg.n_full) * kv_bsc_copy);
      snap.kv_vsc_f4.resize(static_cast<size_t>(cfg.n_full) * kv_bsc_copy);
      snap.kv_ks_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
      snap.kv_vs_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
    } else if (snap.kv_is_fp8) {
      snap.kv_k_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_v_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_ks_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
      snap.kv_vs_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
    } else if (snap.kv_is_fp16) {
      snap.kv_k_f16.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_v_f16.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
    } else {
      snap.kv_k.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      snap.kv_v.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
    }
    const int32_t tail_rows = std::max<int32_t>(0, klen - snap.mtp_rin_start);
    if (has_mtp) {
      if (snap.kv_is_nvfp4) {
        snap.mtp_kv_k_f8.resize(kv_copy);
        snap.mtp_kv_v_f8.resize(kv_copy);
        snap.mtp_kv_ksc_f4.resize(kv_bsc_copy);
        snap.mtp_kv_vsc_f4.resize(kv_bsc_copy);
        snap.mtp_kv_ks_f8.resize(kv_sc_copy);
        snap.mtp_kv_vs_f8.resize(kv_sc_copy);
      } else if (snap.kv_is_fp8) {
        snap.mtp_kv_k_f8.resize(kv_copy);
        snap.mtp_kv_v_f8.resize(kv_copy);
        snap.mtp_kv_ks_f8.resize(kv_sc_copy);
        snap.mtp_kv_vs_f8.resize(kv_sc_copy);
      } else if (snap.kv_is_fp16) {
        snap.mtp_kv_k_f16.resize(kv_copy);
        snap.mtp_kv_v_f16.resize(kv_copy);
      } else {
        snap.mtp_kv_k.resize(kv_copy);
        snap.mtp_kv_v.resize(kv_copy);
      }
      snap.mtp_rin_tail.resize(static_cast<size_t>(tail_rows) * hc_dim);
    }

#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (ple_elems > 0 && d_ple_conv_state) {
        CUDA_CHECK(cudaMemcpyAsync(snap.ple_conv.data(), d_ple_conv_state, ple_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      for (int i = 0; i < cfg.n_linear; ++i) {
        CUDA_CHECK(cudaMemcpyAsync(snap.gdn_conv.data() + static_cast<size_t>(i) * gdn_c_layer,
                                   d_gdn_conv[static_cast<size_t>(i)], gdn_c_layer * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(snap.gdn_S_bf16.data() + static_cast<size_t>(i) * gdn_s_layer,
                                   d_gdn_S[static_cast<size_t>(i)], gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      }
      for (int i = 0; i < cfg.n_full; ++i) {
        if (snap.kv_is_nvfp4) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_k_f8[static_cast<size_t>(i)], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_v_f8[static_cast<size_t>(i)], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ksc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy,
                                     d_kv_ksc_f4[static_cast<size_t>(i)], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vsc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy,
                                     d_kv_vsc_f4[static_cast<size_t>(i)], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                                     d_kv_ks_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                                     d_kv_vs_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp8) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_k_f8[static_cast<size_t>(i)], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_v_f8[static_cast<size_t>(i)], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                                     d_kv_ks_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                                     d_kv_vs_f8[static_cast<size_t>(i)], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp16) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f16.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_k_h[static_cast<size_t>(i)], kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f16.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_v_h[static_cast<size_t>(i)], kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        } else {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_k[static_cast<size_t>(i)], kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v.data() + static_cast<size_t>(i) * kv_copy,
                                     d_kv_v[static_cast<size_t>(i)], kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      }
      if (has_mtp) {
        if (snap.kv_is_nvfp4) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f8.data(), d_mtp_kv_k_f8, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f8.data(), d_mtp_kv_v_f8, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ksc_f4.data(), d_mtp_kv_ksc_f4, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vsc_f4.data(), d_mtp_kv_vsc_f4, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ks_f8.data(), d_mtp_kv_ks_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vs_f8.data(), d_mtp_kv_vs_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp8) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f8.data(), d_mtp_kv_k_f8, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f8.data(), d_mtp_kv_v_f8, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ks_f8.data(), d_mtp_kv_ks_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vs_f8.data(), d_mtp_kv_vs_f8, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp16) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f16.data(), d_mtp_kv_k_h, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f16.data(), d_mtp_kv_v_h, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        } else {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k.data(), d_mtp_kv_k, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v.data(), d_mtp_kv_v, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        if (tail_rows > 0 && d_mtp_rin_hist) {
          mtp_rin_ring_read_d2h(snap.mtp_rin_tail.data(), snap.mtp_rin_start, tail_rows);
        }
      }
      if (df2.loaded && df2.enabled && df2.kv_len == klen && klen > 0) {
        const size_t df2_el = df2.snapshot_kv_elems(klen);
        snap.df2_kc.resize(df2_el);
        snap.df2_vc.resize(df2_el);
        df2.snapshot_single_kv_d2h(snap.df2_kc.data(), snap.df2_vc.data(), snap.df2_kv_len, snap.df2_rows, stream);
      }
      if (d_df2_dyn_ctx_ids && d_df2_dyn_ctx_cnt && d_df2_dyn_ctx_cursor) {  // [W6-A]
        snap.df2_dyn_ctx_ids.resize(kDf2DynCtxMax);
        CUDA_CHECK(cudaMemcpyAsync(
            snap.df2_dyn_ctx_ids.data(),
            d_df2_dyn_ctx_ids + static_cast<size_t>(kDf2SingleDynSlot) * kDf2DynCtxMax,
            static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            &snap.df2_dyn_ctx_cnt, d_df2_dyn_ctx_cnt + kDf2SingleDynSlot,
            sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            &snap.df2_dyn_ctx_cursor, d_df2_dyn_ctx_cursor + kDf2SingleDynSlot,
            sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      }
      if (qsa_loaded && d_qsa_blk_k && d_qsa_raw_k && qsa_n_full > 0) {
        const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
        const int32_t n_blks = klen >> 2;
        const size_t tail_start = static_cast<size_t>(n_blks) << 2;
        const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
        snap.has_qsa = true;
        snap.qsa_blks = n_blks;
        if (n_blks > 0) snap.qsa_blk_k.resize(static_cast<size_t>(qsa_n_full) * n_blks * 128);
        snap.qsa_raw_k.resize(static_cast<size_t>(qsa_n_full) * 4 * 128);
        for (int fi = 0; fi < qsa_n_full; ++fi) {
          if (n_blks > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                snap.qsa_blk_k.data() + static_cast<size_t>(fi) * n_blks * 128,
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                static_cast<size_t>(n_blks) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
          }
          CUDA_CHECK(cudaMemcpyAsync(
              snap.qsa_raw_k.data() + static_cast<size_t>(fi) * 4 * 128,
              d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128 + ring_off,
              4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
      }
      if (loop_pack.loaded && cur_single_loop_passes >= 2) {
        const int32_t n_ep = single_active_loop_banks();
        snap.loop_extra.resize(static_cast<size_t>(n_ep));
        const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
        const int32_t n_blks = klen >> 2;
        const size_t tail_start = static_cast<size_t>(n_blks) << 2;
        const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
        for (int32_t ep = 0; ep < n_ep; ++ep) {
          const auto& ls = loop_single_state[ep];
          auto& es = snap.loop_extra[static_cast<size_t>(ep)];
          if (!ls.ready) continue;
          if (loop_n_core_lin > 0) {
            es.gdn_conv.resize(static_cast<size_t>(loop_n_core_lin) * gdn_c_layer);
            es.gdn_S_bf16.resize(static_cast<size_t>(loop_n_core_lin) * gdn_s_layer);
            CUDA_CHECK(cudaMemcpyAsync(es.gdn_conv.data(), ls.d_gdn_conv_raw, es.gdn_conv.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(es.gdn_S_bf16.data(), ls.d_gdn_S_raw, es.gdn_S_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
          }
          if (loop_n_core_full > 0) {
            if (snap.kv_is_nvfp4) {
              es.kv_k_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_ksc_f4.resize(static_cast<size_t>(loop_n_core_full) * kv_bsc_copy);
              es.kv_vsc_f4.resize(static_cast<size_t>(loop_n_core_full) * kv_bsc_copy);
              es.kv_ks_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
              es.kv_vs_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
            } else if (snap.kv_is_fp8) {
              es.kv_k_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_ks_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
              es.kv_vs_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
            } else if (snap.kv_is_fp16) {
              es.kv_k_f16.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f16.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
            } else {
              es.kv_k.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
            }
            for (int32_t j = 0; j < loop_n_core_full; ++j) {
              const size_t fi = static_cast<size_t>(loop_core_full_first + j);
              if (snap.kv_is_nvfp4) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_k_f8[fi], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_v_f8[fi], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ksc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, ls.d_kv_ksc_f4[fi], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vsc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, ls.d_kv_vsc_f4[fi], kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, ls.d_kv_ks_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, ls.d_kv_vs_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              } else if (snap.kv_is_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_k_f8[fi], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_v_f8[fi], kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, ls.d_kv_ks_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, ls.d_kv_vs_f8[fi], kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              } else if (snap.kv_is_fp16) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f16.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_k_h[fi], kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f16.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_v_h[fi], kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
              } else {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_k[fi], kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v.data() + static_cast<size_t>(j) * kv_copy, ls.d_kv_v[fi], kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              }
            }
            if (snap.has_qsa && ls.d_qsa_blk_k && ls.d_qsa_raw_k) {
              if (n_blks > 0) es.qsa_blk_k.resize(static_cast<size_t>(loop_n_core_full) * n_blks * 128);
              es.qsa_raw_k.resize(static_cast<size_t>(loop_n_core_full) * 4 * 128);
              for (int32_t j = 0; j < loop_n_core_full; ++j) {
                if (n_blks > 0) {
                  CUDA_CHECK(cudaMemcpyAsync(
                      es.qsa_blk_k.data() + static_cast<size_t>(j) * n_blks * 128,
                      ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                      static_cast<size_t>(n_blks) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    es.qsa_raw_k.data() + static_cast<size_t>(j) * 4 * 128,
                    ls.d_qsa_raw_k + static_cast<size_t>(j) * kQsaRawRing * 128 + ring_off,
                    4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
              }
            }
          }
        }
      }
      if (single_last_res_hc_valid && d_single_last_res_hc) {
        snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
        CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_single_last_res_hc,
                                   static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        snap.last_argmax_tok = single_last_argmax_tok;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
    } else
#endif
    {
      if (ple_elems > 0) memcpy(snap.ple_conv.data(), cpu_ple_conv_state.data(), ple_elems * sizeof(float));
      for (int i = 0; i < cfg.n_linear; ++i) {
        memcpy(snap.gdn_conv.data() + static_cast<size_t>(i) * gdn_c_layer, cpu_gdn_conv[static_cast<size_t>(i)].data(), gdn_c_layer * sizeof(float));
        memcpy(snap.gdn_S.data() + static_cast<size_t>(i) * gdn_s_layer, cpu_gdn_S[static_cast<size_t>(i)].data(), gdn_s_layer * sizeof(float));
      }
      for (int i = 0; i < cfg.n_full; ++i) {
        memcpy(snap.kv_k.data() + static_cast<size_t>(i) * kv_copy, cpu_kv_k[static_cast<size_t>(i)].data(), kv_copy * sizeof(float));
        memcpy(snap.kv_v.data() + static_cast<size_t>(i) * kv_copy, cpu_kv_v[static_cast<size_t>(i)].data(), kv_copy * sizeof(float));
      }
      if (has_mtp) {
        memcpy(snap.mtp_kv_k.data(), cpu_mtp_kv_k.data(), kv_copy * sizeof(float));
        memcpy(snap.mtp_kv_v.data(), cpu_mtp_kv_v.data(), kv_copy * sizeof(float));
        for (int32_t r = 0; r < tail_rows; ++r) {
          const int32_t p = snap.mtp_rin_start + r;
          if (p < static_cast<int32_t>(cpu_mtp_rin_hist.size()) && static_cast<int>(cpu_mtp_rin_hist[static_cast<size_t>(p)].size()) == hc_dim) {
            memcpy(snap.mtp_rin_tail.data() + static_cast<size_t>(r) * hc_dim,
                   cpu_mtp_rin_hist[static_cast<size_t>(p)].data(), static_cast<size_t>(hc_dim) * sizeof(float));
          }
        }
      }
      if (single_last_res_hc_valid && static_cast<int>(cpu_last_res_hc.size()) == hc_dim) {
        snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
        memcpy(snap.last_res_hc.data(), cpu_last_res_hc.data(), static_cast<size_t>(hc_dim) * sizeof(float));
        snap.last_argmax_tok = single_last_argmax_tok;
      }
    }

    const int32_t id = next_snap_id++;
    prefix_snapshots.emplace(id, std::move(snap));
    return id;
  }

  // Restore saved host-RAM prefix snapshot into single-seq state (NEVER resets telemetry accumulators!)
  int32_t prefix_restore(int32_t snap_id) {
    auto it = prefix_snapshots.find(snap_id);
    if (it == prefix_snapshots.end()) return -1;
    const auto& snap = it->second;
    if (!snap.compressed_ntlk.empty()) {
      const int32_t rc = strata_slot_import_prefix_state_impl(
          this, -1, snap.compressed_ntlk.data(), static_cast<int64_t>(snap.compressed_ntlk.size()));
      if (rc < 0) return rc;
      const int hc_dim = cfg.hc_count * cfg.hidden;
#ifdef STRATA_GPU
      if (cfg.use_cuda) {
        if (static_cast<int>(snap.last_res_hc.size()) == hc_dim && d_single_last_res_hc) {
          CUDA_CHECK(cudaMemcpyAsync(d_single_last_res_hc, snap.last_res_hc.data(),
                                     static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          single_last_res_hc_valid = true;
          single_last_argmax_tok = snap.last_argmax_tok;
        } else {
          single_last_res_hc_valid = false;
          single_last_argmax_tok = -1;
        }
      } else
#endif
      {
        if (static_cast<int>(snap.last_res_hc.size()) == hc_dim) {
          cpu_last_res_hc.assign(snap.last_res_hc.data(), snap.last_res_hc.data() + hc_dim);
          single_last_res_hc_valid = true;
          single_last_argmax_tok = snap.last_argmax_tok;
        } else {
          single_last_res_hc_valid = false;
          single_last_argmax_tok = -1;
        }
      }
      return rc;
    }
    const int32_t klen = snap.kv_len;
    const int hc_dim = cfg.hc_count * cfg.hidden;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    const size_t ple_elems = snap.ple_conv.size();
    const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_s_layer = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
    const size_t kv_hd_data = (cfg.use_cuda && snap.kv_is_nvfp4 && use_nvfp4_kv) ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
    const size_t kv_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * kv_hd_data;
    const size_t kv_bsc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
    const size_t kv_sc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads;
    const int32_t tail_rows = std::max<int32_t>(0, klen - snap.mtp_rin_start);

    tok_hist = snap.tok_hist;
    mtp_tok_hist = snap.mtp_tok_hist;
    mtp_kv_len = snap.mtp_kv_len;
    set_single_yarn_factor(snap.yarn_factor);
    set_single_rope_delta(snap.rope_delta);
    set_single_loop_passes(snap.loop_passes);
    set_single_loop_cd_omega(snap.loop_cd_omega);
    cur_pos = std::max<int32_t>(0, klen - 1);
    suffix_cache.begin_request();
    for (int32_t t : mtp_tok_hist) {
      if (t >= 0) suffix_cache.push_token(t);
    }

#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (!ensure_single_kv_mapped(klen + 64)) return -1;
      // [Galaxy G1.4] NVLink-C2C Zero-Copy 16B-vectorized direct GPU restore from pageable host RAM (opt-in STRATA_C2C_ZEROCOPY=1)
      auto h2d_restore = [&](void* dst, const void* src, size_t nbytes) {
        if (nbytes == 0) return;
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_C2C_ZEROCOPY_ENABLED
        if (c2c_zc_on && nbytes >= 4096u &&
            ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((nbytes & 15u) == 0u)) {
          const size_t n_u4 = nbytes >> 4;
          const unsigned grid = static_cast<unsigned>(
              std::min<size_t>((n_u4 + 255u) >> 8,
                               static_cast<size_t>(std::max<int32_t>(1, c2c_caps.sm_count) * 8)));
          strata::c2c::k_c2c_prefix_restore_vec16<<<grid, 256, 0, stream>>>(
              reinterpret_cast<const uint4*>(src), reinterpret_cast<uint4*>(dst), n_u4);
          return;
        }
#endif
        CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
      };
      if (ple_elems > 0 && d_ple_conv_state) {
        h2d_restore(d_ple_conv_state, snap.ple_conv.data(), ple_elems * sizeof(float));
      }
      for (int i = 0; i < cfg.n_linear; ++i) {
        h2d_restore(d_gdn_conv[static_cast<size_t>(i)],
                    snap.gdn_conv.data() + static_cast<size_t>(i) * gdn_c_layer,
                    gdn_c_layer * sizeof(float));
        h2d_restore(d_gdn_S[static_cast<size_t>(i)],
                    snap.gdn_S_bf16.data() + static_cast<size_t>(i) * gdn_s_layer,
                    gdn_s_layer * sizeof(__nv_bfloat16));
      }
      for (int i = 0; i < cfg.n_full; ++i) {
        if (snap.kv_is_nvfp4 && use_nvfp4_kv) {
          h2d_restore(d_kv_k_f8[static_cast<size_t>(i)],
                      snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(uint8_t));
          h2d_restore(d_kv_v_f8[static_cast<size_t>(i)],
                      snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(uint8_t));
          h2d_restore(d_kv_ksc_f4[static_cast<size_t>(i)],
                      snap.kv_ksc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy,
                      kv_bsc_copy * sizeof(uint8_t));
          h2d_restore(d_kv_vsc_f4[static_cast<size_t>(i)],
                      snap.kv_vsc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy,
                      kv_bsc_copy * sizeof(uint8_t));
          h2d_restore(d_kv_ks_f8[static_cast<size_t>(i)],
                      snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                      kv_sc_copy * sizeof(float));
          h2d_restore(d_kv_vs_f8[static_cast<size_t>(i)],
                      snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                      kv_sc_copy * sizeof(float));
        } else if (snap.kv_is_fp8 && use_fp8_kv) {
          h2d_restore(d_kv_k_f8[static_cast<size_t>(i)],
                      snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(uint8_t));
          h2d_restore(d_kv_v_f8[static_cast<size_t>(i)],
                      snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(uint8_t));
          h2d_restore(d_kv_ks_f8[static_cast<size_t>(i)],
                      snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                      kv_sc_copy * sizeof(float));
          h2d_restore(d_kv_vs_f8[static_cast<size_t>(i)],
                      snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy,
                      kv_sc_copy * sizeof(float));
        } else if (snap.kv_is_fp16 && use_fp16_kv) {
          h2d_restore(d_kv_k_h[static_cast<size_t>(i)],
                      snap.kv_k_f16.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(__half));
          h2d_restore(d_kv_v_h[static_cast<size_t>(i)],
                      snap.kv_v_f16.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(__half));
        } else {
          h2d_restore(d_kv_k[static_cast<size_t>(i)],
                      snap.kv_k.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(float));
          h2d_restore(d_kv_v[static_cast<size_t>(i)],
                      snap.kv_v.data() + static_cast<size_t>(i) * kv_copy,
                      kv_copy * sizeof(float));
        }
      }
      if (has_mtp) {
        if (snap.kv_is_nvfp4 && use_nvfp4_kv) {
          h2d_restore(d_mtp_kv_k_f8, snap.mtp_kv_k_f8.data(), kv_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_v_f8, snap.mtp_kv_v_f8.data(), kv_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_ksc_f4, snap.mtp_kv_ksc_f4.data(), kv_bsc_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_vsc_f4, snap.mtp_kv_vsc_f4.data(), kv_bsc_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_ks_f8, snap.mtp_kv_ks_f8.data(), kv_sc_copy * sizeof(float));
          h2d_restore(d_mtp_kv_vs_f8, snap.mtp_kv_vs_f8.data(), kv_sc_copy * sizeof(float));
        } else if (snap.kv_is_fp8 && use_fp8_kv) {
          h2d_restore(d_mtp_kv_k_f8, snap.mtp_kv_k_f8.data(), kv_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_v_f8, snap.mtp_kv_v_f8.data(), kv_copy * sizeof(uint8_t));
          h2d_restore(d_mtp_kv_ks_f8, snap.mtp_kv_ks_f8.data(), kv_sc_copy * sizeof(float));
          h2d_restore(d_mtp_kv_vs_f8, snap.mtp_kv_vs_f8.data(), kv_sc_copy * sizeof(float));
        } else if (snap.kv_is_fp16 && use_fp16_kv) {
          h2d_restore(d_mtp_kv_k_h, snap.mtp_kv_k_f16.data(), kv_copy * sizeof(__half));
          h2d_restore(d_mtp_kv_v_h, snap.mtp_kv_v_f16.data(), kv_copy * sizeof(__half));
        } else {
          h2d_restore(d_mtp_kv_k, snap.mtp_kv_k.data(), kv_copy * sizeof(float));
          h2d_restore(d_mtp_kv_v, snap.mtp_kv_v.data(), kv_copy * sizeof(float));
        }
        if (tail_rows > 0 && d_mtp_rin_hist) {
          mtp_rin_ring_write_h2d(snap.mtp_rin_start, snap.mtp_rin_tail.data(), tail_rows);
        }
      }
      if (df2.loaded) {
        if (snap.df2_kv_len == klen && snap.df2_rows > 0 &&
            snap.df2_kc.size() >= df2.snapshot_kv_elems(klen) &&
            snap.df2_vc.size() >= df2.snapshot_kv_elems(klen)) {
          df2.restore_single_kv_h2d(snap.df2_kc.data(), snap.df2_vc.data(), snap.df2_kv_len, snap.df2_rows, stream);
        } else {
          df2.kv_len = 0;
        }
      }
      if (d_df2_dyn_ctx_ids && d_df2_dyn_ctx_cnt && d_df2_dyn_ctx_cursor) {  // [W6-A]
        if (snap.df2_dyn_ctx_cnt >= 0 && snap.df2_dyn_ctx_cnt <= kDf2DynCtxMax &&
            static_cast<int32_t>(snap.df2_dyn_ctx_ids.size()) >= snap.df2_dyn_ctx_cnt) {
          if (snap.df2_dyn_ctx_cnt > 0) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_df2_dyn_ctx_ids + static_cast<size_t>(kDf2SingleDynSlot) * kDf2DynCtxMax,
                snap.df2_dyn_ctx_ids.data(),
                static_cast<size_t>(snap.df2_dyn_ctx_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          }
          const int32_t r_cnt = snap.df2_dyn_ctx_cnt;
          const int32_t r_cur = (snap.df2_dyn_ctx_cursor >= 0 && snap.df2_dyn_ctx_cursor < kDf2DynCtxMax)
                                    ? snap.df2_dyn_ctx_cursor : 0;
          if (h_df2_dyn_ctx_meta_pinned) {
            int32_t* h_meta = h_df2_dyn_ctx_meta_pinned + static_cast<size_t>(kDf2SingleDynSlot) * 2;
            h_meta[0] = r_cnt;
            h_meta[1] = r_cur;
            CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cnt + kDf2SingleDynSlot, h_meta + 0,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_df2_dyn_ctx_cursor + kDf2SingleDynSlot, h_meta + 1,
                                       sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          }
        } else {
          const auto& hist_src = !snap.mtp_tok_hist.empty() ? snap.mtp_tok_hist : snap.tok_hist;
          df2_dyn_ctx_ingest_prefill(kDf2SingleDynSlot,
                                     hist_src.empty() ? nullptr : hist_src.data(),
                                     static_cast<int32_t>(hist_src.size()), 0);
        }
      }
      {  // [W7-A] Restore per-slot GPU suffix history ring from restored prefix token history
        const auto& hist_src = !snap.mtp_tok_hist.empty() ? snap.mtp_tok_hist : snap.tok_hist;
        sdl_hist_ingest_prefill(kDf2SingleDynSlot,
                                hist_src.empty() ? nullptr : hist_src.data(),
                                static_cast<int32_t>(hist_src.size()), 0);
      }
      if (snap.has_qsa && qsa_loaded && d_qsa_blk_k && d_qsa_raw_k && qsa_n_full > 0) {
        const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
        const int32_t n_blks = snap.qsa_blks;
        const size_t tail_start = static_cast<size_t>(n_blks) << 2;
        const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
        for (int fi = 0; fi < qsa_n_full; ++fi) {
          if (n_blks > 0 && snap.qsa_blk_k.size() >= static_cast<size_t>(qsa_n_full) * n_blks * 128) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                snap.qsa_blk_k.data() + static_cast<size_t>(fi) * n_blks * 128,
                static_cast<size_t>(n_blks) * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
            // [LANE-D] Rebuild single-seq L2 index from restored QSA blk_k
            if (d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0) {
              const uint32_t n_sbs_r = static_cast<uint32_t>((n_blks + 7) >> 3);
              k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, stream>>>(
                  d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128,
                  d_qsa_blk_k_l2 + static_cast<size_t>(fi) * qsa_l2_layer_bytes,
                  nullptr, n_blks, static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
            }
          }
          if (snap.qsa_raw_k.size() >= static_cast<size_t>(qsa_n_full) * 4 * 128) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128 + ring_off,
                snap.qsa_raw_k.data() + static_cast<size_t>(fi) * 4 * 128,
                4 * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
          }
        }
      }
      if (loop_pack.loaded && snap.loop_passes >= 2 && !snap.loop_extra.empty()) {
        const int32_t n_ep = std::min<int32_t>(static_cast<int32_t>(snap.loop_extra.size()), loop_pack.num_state_slots());
        const size_t max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
        const int32_t n_blks = snap.qsa_blks;
        const size_t tail_start = static_cast<size_t>(n_blks) << 2;
        const size_t ring_off = (tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128;
        for (int32_t ep = 0; ep < n_ep; ++ep) {
          auto& ls = loop_single_state[ep];
          const auto& es = snap.loop_extra[static_cast<size_t>(ep)];
          if (!ls.ready) continue;
          if (loop_n_core_lin > 0 && es.gdn_conv.size() >= static_cast<size_t>(loop_n_core_lin) * gdn_c_layer) {
            CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_conv_raw, es.gdn_conv.data(), static_cast<size_t>(loop_n_core_lin) * gdn_c_layer * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_S_raw, es.gdn_S_bf16.data(), static_cast<size_t>(loop_n_core_lin) * gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
          }
          if (loop_n_core_full > 0) {
            for (int32_t j = 0; j < loop_n_core_full; ++j) {
              const size_t fi = static_cast<size_t>(loop_core_full_first + j);
              if (snap.kv_is_nvfp4 && use_nvfp4_kv && es.kv_k_f8.size() >= static_cast<size_t>(loop_n_core_full) * kv_copy) {
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi], es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi], es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ksc_f4[fi], es.kv_ksc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vsc_f4[fi], es.kv_vsc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi], es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, kv_sc_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi], es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, kv_sc_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
              } else if (snap.kv_is_fp8 && use_fp8_kv && es.kv_k_f8.size() >= static_cast<size_t>(loop_n_core_full) * kv_copy) {
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_f8[fi], es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_f8[fi], es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_ks_f8[fi], es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, kv_sc_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_vs_f8[fi], es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, kv_sc_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
              } else if (snap.kv_is_fp16 && use_fp16_kv && es.kv_k_f16.size() >= static_cast<size_t>(loop_n_core_full) * kv_copy) {
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k_h[fi], es.kv_k_f16.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(__half), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v_h[fi], es.kv_v_f16.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(__half), cudaMemcpyHostToDevice, stream));
              } else if (es.kv_k.size() >= static_cast<size_t>(loop_n_core_full) * kv_copy) {
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_k[fi], es.kv_k.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(ls.d_kv_v[fi], es.kv_v.data() + static_cast<size_t>(j) * kv_copy, kv_copy * sizeof(float), cudaMemcpyHostToDevice, stream));
              }
            }
            if (snap.has_qsa && ls.d_qsa_blk_k && ls.d_qsa_raw_k) {
              for (int32_t j = 0; j < loop_n_core_full; ++j) {
                if (n_blks > 0 && es.qsa_blk_k.size() >= static_cast<size_t>(loop_n_core_full) * n_blks * 128) {
                  CUDA_CHECK(cudaMemcpyAsync(
                      ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                      es.qsa_blk_k.data() + static_cast<size_t>(j) * n_blks * 128,
                      static_cast<size_t>(n_blks) * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                  // [LANE-D] Rebuild loop single-seq L2 index from restored QSA blk_k
                  if (ls.d_qsa_blk_k_l2 && qsa_l2_layer_bytes > 0) {
                    const uint32_t n_sbs_r = static_cast<uint32_t>((n_blks + 7) >> 3);
                    k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, stream>>>(
                        ls.d_qsa_blk_k + static_cast<size_t>(j) * max_blks * 128,
                        ls.d_qsa_blk_k_l2 + static_cast<size_t>(j) * qsa_l2_layer_bytes,
                        nullptr, n_blks, static_cast<int32_t>(max_blks), qsa_rotary_dim, cfg.rope_theta, 0);
                  }
                }
                if (es.qsa_raw_k.size() >= static_cast<size_t>(loop_n_core_full) * 4 * 128) {
                  CUDA_CHECK(cudaMemcpyAsync(
                      ls.d_qsa_raw_k + static_cast<size_t>(j) * kQsaRawRing * 128 + ring_off,
                      es.qsa_raw_k.data() + static_cast<size_t>(j) * 4 * 128,
                      4 * 128 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                }
              }
            }
          }
        }
      }
      if (static_cast<int>(snap.last_res_hc.size()) == hc_dim && d_single_last_res_hc) {
        h2d_restore(d_single_last_res_hc, snap.last_res_hc.data(), static_cast<size_t>(hc_dim) * sizeof(float));
        single_last_res_hc_valid = true;
        single_last_argmax_tok = snap.last_argmax_tok;
      } else {
        single_last_res_hc_valid = false;
        single_last_argmax_tok = -1;
      }
      invalidate_single_mtp_qsa();
      CUDA_CHECK(cudaStreamSynchronize(stream));
    } else
#endif
    {
      if (ple_elems > 0) memcpy(cpu_ple_conv_state.data(), snap.ple_conv.data(), ple_elems * sizeof(float));
      for (int i = 0; i < cfg.n_linear; ++i) {
        memcpy(cpu_gdn_conv[static_cast<size_t>(i)].data(), snap.gdn_conv.data() + static_cast<size_t>(i) * gdn_c_layer, gdn_c_layer * sizeof(float));
        memcpy(cpu_gdn_S[static_cast<size_t>(i)].data(), snap.gdn_S.data() + static_cast<size_t>(i) * gdn_s_layer, gdn_s_layer * sizeof(float));
      }
      for (int i = 0; i < cfg.n_full; ++i) {
        memcpy(cpu_kv_k[static_cast<size_t>(i)].data(), snap.kv_k.data() + static_cast<size_t>(i) * kv_copy, kv_copy * sizeof(float));
        memcpy(cpu_kv_v[static_cast<size_t>(i)].data(), snap.kv_v.data() + static_cast<size_t>(i) * kv_copy, kv_copy * sizeof(float));
      }
      if (has_mtp) {
        memcpy(cpu_mtp_kv_k.data(), snap.mtp_kv_k.data(), kv_copy * sizeof(float));
        memcpy(cpu_mtp_kv_v.data(), snap.mtp_kv_v.data(), kv_copy * sizeof(float));
        for (int32_t r = 0; r < tail_rows; ++r) {
          const int32_t p = snap.mtp_rin_start + r;
          if (p < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
            cpu_mtp_rin_hist[static_cast<size_t>(p)].assign(
                snap.mtp_rin_tail.data() + static_cast<size_t>(r) * hc_dim,
                snap.mtp_rin_tail.data() + static_cast<size_t>(r + 1) * hc_dim);
          }
        }
      }
      if (static_cast<int>(snap.last_res_hc.size()) == hc_dim) {
        cpu_last_res_hc.assign(snap.last_res_hc.data(), snap.last_res_hc.data() + hc_dim);
        single_last_res_hc_valid = true;
        single_last_argmax_tok = snap.last_argmax_tok;
      } else {
        single_last_res_hc_valid = false;
        single_last_argmax_tok = -1;
      }
    }
    return klen;
  }

  // Save compact host-RAM prefix snapshot directly from batch pool slot `slot_id` (zero single-seq clobber!)
  int32_t slot_prefix_save(int32_t slot_id, int32_t kv_len) {
    const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, cfg.max_context));
    if (klen <= 0 || slot_id < 0) return 0;
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      if (slot_id >= batch_pool_cap) return 0;
      if (batch_async_tail_pending) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        batch_async_tail_pending = false;
      }
      if (kv_codec.mode() != neutr_kv_codec::CodecMode::OFF) {
        const int64_t cap = strata_slot_prefix_state_bytes_impl(this, slot_id, klen);
        if (cap > 0) {
          std::vector<uint8_t> tmp_ntlk(static_cast<size_t>(cap));
          const int64_t written = strata_slot_export_prefix_state_impl(
              this, slot_id, klen, tmp_ntlk.data(), cap);
          if (written > 0) {
            PrefixSnapshot snap;
            snap.kv_len = klen;
            snap.compressed_ntlk.assign(tmp_ntlk.data(), tmp_ntlk.data() + static_cast<size_t>(written));
            snap.compressed_ntlk.shrink_to_fit();
            const int hc_dim = cfg.hc_count * cfg.hidden;
            const bool mtp_ok = has_mtp && static_cast<size_t>(slot_id) < slot_mtp_kv_len.size() &&
                                slot_mtp_kv_len[static_cast<size_t>(slot_id)] == klen - 1;
            if (slot_id == 0 && single_last_res_hc_valid && d_single_last_res_hc) {
              snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
              CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_single_last_res_hc,
                                         static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              snap.last_argmax_tok = single_last_argmax_tok;
            } else if (mtp_ok && d_b_mtp_rin_last) {
              snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
              CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_b_mtp_rin_last + static_cast<size_t>(slot_id) * hc_dim,
                                         static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
              CUDA_CHECK(cudaStreamSynchronize(stream));
              snap.last_argmax_tok = -1;
            }
            const int32_t id = next_snap_id++;
            prefix_snapshots.emplace(id, std::move(snap));
            return id;
          }
        }
      }
      PrefixSnapshot snap;
      snap.kv_len = klen;
      snap.yarn_factor = (static_cast<size_t>(slot_id) < slot_yarn_factors.size())
          ? slot_yarn_factors[static_cast<size_t>(slot_id)]
          : (dynamic_yarn_enabled ? 1.0f : yarn_factor);
      snap.rope_delta = (static_cast<size_t>(slot_id) < slot_rope_deltas.size())
          ? slot_rope_deltas[static_cast<size_t>(slot_id)]
          : 0;
      const int32_t sl_loop_T = get_slot_loop_passes(slot_id);
      snap.loop_passes = sl_loop_T;
      snap.loop_cd_omega = get_slot_loop_cd_omega(slot_id);
      const bool mtp_ok = has_mtp && static_cast<size_t>(slot_id) < slot_mtp_kv_len.size() &&
                          slot_mtp_kv_len[static_cast<size_t>(slot_id)] == klen - 1;
      snap.mtp_kv_len = mtp_ok ? (klen - 1) : 0;
      snap.mtp_rin_start = mtp_ok ? (klen - 1) : klen;
      if (static_cast<size_t>(slot_id) < slot_tok_hists.size()) snap.tok_hist = slot_tok_hists[static_cast<size_t>(slot_id)];
      if (static_cast<size_t>(slot_id) < slot_suffix_caches.size()) snap.mtp_tok_hist = slot_suffix_caches[static_cast<size_t>(slot_id)].cur_toks;

      const int hc_dim = cfg.hc_count * cfg.hidden;
      const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
      const size_t ple_elems = (cfg.ple_layer_id >= 0)
          ? (static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size)
          : 0;
      const size_t gdn_c_layer = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
      const size_t gdn_c_seq = static_cast<size_t>(cfg.n_linear) * gdn_c_layer;
      const size_t gdn_s_layer = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
      const size_t gdn_s_seq = static_cast<size_t>(cfg.n_linear) * gdn_s_layer;
      const size_t kv_hd_data = (use_batch_nvfp4_kv && use_nvfp4_kv) ? static_cast<size_t>(cfg.head_dim >> 1) : static_cast<size_t>(cfg.head_dim);
      const size_t kv_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * kv_hd_data;
      const size_t kv_seq = static_cast<size_t>(cfg.n_full) * kv_layer;
      const size_t kv_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * kv_hd_data;
      const size_t kv_bsc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
      const size_t kv_bsc_seq = static_cast<size_t>(cfg.n_full) * kv_bsc_layer;
      const size_t kv_bsc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads * static_cast<size_t>(cfg.head_dim >> 4);
      const size_t kv_sc_layer = static_cast<size_t>(cfg.max_context) * cfg.n_kv_heads;
      const size_t kv_sc_seq = static_cast<size_t>(cfg.n_full) * kv_sc_layer;
      const size_t kv_sc_copy = static_cast<size_t>(klen) * cfg.n_kv_heads;

      snap.ple_conv.resize(ple_elems);
      snap.gdn_conv.resize(gdn_c_seq);
      snap.gdn_S_bf16.resize(gdn_s_seq);
      snap.kv_is_nvfp4 = use_batch_nvfp4_kv && use_nvfp4_kv;
      snap.kv_is_fp8 = (!snap.kv_is_nvfp4) && use_batch_fp8_kv && use_fp8_kv;
      snap.kv_is_fp16 = (!snap.kv_is_nvfp4) && (!snap.kv_is_fp8) && use_batch_fp16_kv && use_fp16_kv;
      if (!snap.kv_is_nvfp4 && !snap.kv_is_fp8 && !snap.kv_is_fp16 &&
          (use_batch_fp16_kv != use_fp16_kv || use_batch_fp8_kv != use_fp8_kv || use_batch_nvfp4_kv != use_nvfp4_kv)) {
        return 0;  // mismatched KV dtypes: skip direct slot snapshot safely
      }
      if (snap.kv_is_nvfp4) {
        snap.kv_k_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_v_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_ksc_f4.resize(static_cast<size_t>(cfg.n_full) * kv_bsc_copy);
        snap.kv_vsc_f4.resize(static_cast<size_t>(cfg.n_full) * kv_bsc_copy);
        snap.kv_ks_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
        snap.kv_vs_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
      } else if (snap.kv_is_fp8) {
        snap.kv_k_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_v_f8.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_ks_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
        snap.kv_vs_f8.resize(static_cast<size_t>(cfg.n_full) * kv_sc_copy);
      } else if (snap.kv_is_fp16) {
        snap.kv_k_f16.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_v_f16.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      } else {
        snap.kv_k.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
        snap.kv_v.resize(static_cast<size_t>(cfg.n_full) * kv_copy);
      }
      if (has_mtp) {
        if (snap.kv_is_nvfp4) {
          snap.mtp_kv_k_f8.resize(kv_copy);
          snap.mtp_kv_v_f8.resize(kv_copy);
          snap.mtp_kv_ksc_f4.resize(kv_bsc_copy);
          snap.mtp_kv_vsc_f4.resize(kv_bsc_copy);
          snap.mtp_kv_ks_f8.resize(kv_sc_copy);
          snap.mtp_kv_vs_f8.resize(kv_sc_copy);
        } else if (snap.kv_is_fp8) {
          snap.mtp_kv_k_f8.resize(kv_copy);
          snap.mtp_kv_v_f8.resize(kv_copy);
          snap.mtp_kv_ks_f8.resize(kv_sc_copy);
          snap.mtp_kv_vs_f8.resize(kv_sc_copy);
        } else if (snap.kv_is_fp16) {
          snap.mtp_kv_k_f16.resize(kv_copy);
          snap.mtp_kv_v_f16.resize(kv_copy);
        } else {
          snap.mtp_kv_k.resize(kv_copy);
          snap.mtp_kv_v.resize(kv_copy);
        }
        if (mtp_ok) snap.mtp_rin_tail.resize(static_cast<size_t>(hc_dim));
      }

      if (ple_elems > 0 && d_b_ple_conv) {
        CUDA_CHECK(cudaMemcpyAsync(snap.ple_conv.data(), d_b_ple_conv + static_cast<size_t>(slot_id) * ple_elems,
                                   ple_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      flush_pending_gdn_slot(slot_id);
      int32_t cur_gdn_buf = 0;
      if (d_b_gdn_S_buf_idx && d_b_gdn_S_bak) {
        CUDA_CHECK(cudaMemcpyAsync(&cur_gdn_buf, d_b_gdn_S_buf_idx + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
      const __nv_bfloat16* src_gdn_S_pool = ((cur_gdn_buf & 1) && d_b_gdn_S_bak) ? d_b_gdn_S_bak : d_b_gdn_S;
      CUDA_CHECK(cudaMemcpyAsync(snap.gdn_conv.data(), d_b_gdn_conv + static_cast<size_t>(slot_id) * gdn_c_seq,
                                 gdn_c_seq * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(snap.gdn_S_bf16.data(), src_gdn_S_pool + static_cast<size_t>(slot_id) * gdn_s_seq,
                                 gdn_s_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      for (int i = 0; i < cfg.n_full; ++i) {
        const size_t src_off = static_cast<size_t>(slot_id) * kv_seq + static_cast<size_t>(i) * kv_layer;
        const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + static_cast<size_t>(i) * kv_bsc_layer;
        const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_seq + static_cast<size_t>(i) * kv_sc_layer;
        if (snap.kv_is_nvfp4) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ksc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy, d_b_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vsc_f4.data() + static_cast<size_t>(i) * kv_bsc_copy, d_b_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy, d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy, d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp8) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f8.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f8.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_ks_f8.data() + static_cast<size_t>(i) * kv_sc_copy, d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_vs_f8.data() + static_cast<size_t>(i) * kv_sc_copy, d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp16) {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k_f16.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_k_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v_f16.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_v_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        } else {
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_k.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_k + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.kv_v.data() + static_cast<size_t>(i) * kv_copy, d_b_kv_v + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      }
      if (has_mtp) {
        const size_t src_off = static_cast<size_t>(slot_id) * kv_layer;
        const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_layer;
        const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_layer;
        if (snap.kv_is_nvfp4 && d_b_mtp_kv_k_f8 && d_b_mtp_kv_ksc_f4) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f8.data(), d_b_mtp_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f8.data(), d_b_mtp_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ksc_f4.data(), d_b_mtp_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vsc_f4.data(), d_b_mtp_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ks_f8.data(), d_b_mtp_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vs_f8.data(), d_b_mtp_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp8 && d_b_mtp_kv_k_f8) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f8.data(), d_b_mtp_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f8.data(), d_b_mtp_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_ks_f8.data(), d_b_mtp_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_vs_f8.data(), d_b_mtp_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        } else if (snap.kv_is_fp16 && d_b_mtp_kv_k_h) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k_f16.data(), d_b_mtp_kv_k_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v_f16.data(), d_b_mtp_kv_v_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
        } else if (d_b_mtp_kv_k) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_k.data(), d_b_mtp_kv_k + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_kv_v.data(), d_b_mtp_kv_v + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
        if (mtp_ok && d_b_mtp_rin_last) {
          CUDA_CHECK(cudaMemcpyAsync(snap.mtp_rin_tail.data(), d_b_mtp_rin_last + static_cast<size_t>(slot_id) * hc_dim,
                                     static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        }
      }
      if (df2.loaded && df2.enabled && slot_id < df2.batch_cap &&
          static_cast<size_t>(slot_id) < df2.slot_kv_len.size() &&
          df2.slot_kv_len[static_cast<size_t>(slot_id)] == klen && klen > 0) {
        const size_t df2_el = df2.snapshot_kv_elems(klen);
        snap.df2_kc.resize(df2_el);
        snap.df2_vc.resize(df2_el);
        df2.snapshot_slot_kv_d2h(slot_id, snap.df2_kc.data(), snap.df2_vc.data(), snap.df2_kv_len, snap.df2_rows, stream);
      }
      if (d_df2_dyn_ctx_ids && d_df2_dyn_ctx_cnt && d_df2_dyn_ctx_cursor &&
          slot_id >= 0 && slot_id < kDf2DynSlots) {  // [W6-A]
        snap.df2_dyn_ctx_ids.resize(kDf2DynCtxMax);
        CUDA_CHECK(cudaMemcpyAsync(
            snap.df2_dyn_ctx_ids.data(),
            d_df2_dyn_ctx_ids + static_cast<size_t>(slot_id) * kDf2DynCtxMax,
            static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            &snap.df2_dyn_ctx_cnt, d_df2_dyn_ctx_cnt + slot_id,
            sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            &snap.df2_dyn_ctx_cursor, d_df2_dyn_ctx_cursor + slot_id,
            sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      }
      // Wave 2C: Snapshot QSA block-pooled K & tail raw K directly from batch slot (enables unified in-place QSA slot prefill + PrefixCache!)
      const size_t qsa_max_blks = std::max<size_t>(1, static_cast<size_t>(cfg.max_context >> 2));
      const int32_t qsa_n_blks = klen >> 2;
      const size_t qsa_tail_start = static_cast<size_t>(qsa_n_blks) << 2;
      const size_t qsa_b_ring_off = (qsa_tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128;
      const bool snap_has_b_qsa = qsa_fp8_blkk ? (d_b_qsa_blk_k_f8 != nullptr) : (d_b_qsa_blk_k != nullptr);  // [LANE-D]
      if (qsa_loaded && snap_has_b_qsa && d_b_qsa_raw_k && qsa_n_full > 0) {
        snap.has_qsa = true;
        snap.qsa_blks = qsa_n_blks;
        if (qsa_n_blks > 0) snap.qsa_blk_k.resize(static_cast<size_t>(qsa_n_full) * qsa_n_blks * 128);
        snap.qsa_raw_k.resize(static_cast<size_t>(qsa_n_full) * 4 * 128);
        const int32_t f8_stage_cap = (d_qsa_scores_u != nullptr)
            ? static_cast<int32_t>(std::max<size_t>(1, (static_cast<size_t>(qsa_score_tile_m) * qsa_max_blks) / 128u))
            : 0;  // [LANE-D]
        for (int fi = 0; fi < qsa_n_full; ++fi) {
          if (qsa_n_blks > 0) {
            if (qsa_fp8_blkk && d_b_qsa_blk_k_f8 && f8_stage_cap > 0) {  // [LANE-D]
              const uint8_t* src_f8 = d_b_qsa_blk_k_f8 + (static_cast<size_t>(slot_id) * qsa_n_full + fi) * qsa_fp8_layer_bytes;
              __half* stage_h = reinterpret_cast<__half*>(d_qsa_scores_u);
              for (int32_t b0 = 0; b0 < qsa_n_blks; b0 += f8_stage_cap) {
                const int32_t nb_c = std::min<int32_t>(f8_stage_cap, qsa_n_blks - b0);
                k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, stream>>>(src_f8, stage_h, nb_c, b0);
                CUDA_CHECK(cudaMemcpyAsync(
                    snap.qsa_blk_k.data() + (static_cast<size_t>(fi) * qsa_n_blks + b0) * 128,
                    stage_h, static_cast<size_t>(nb_c) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
              }
            } else {
              CUDA_CHECK(cudaMemcpyAsync(
                  snap.qsa_blk_k.data() + static_cast<size_t>(fi) * qsa_n_blks * 128,
                  d_b_qsa_blk_k + (static_cast<size_t>(slot_id) * qsa_n_full + fi) * qsa_max_blks * 128,
                  static_cast<size_t>(qsa_n_blks) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
            }
          }
          CUDA_CHECK(cudaMemcpyAsync(
              snap.qsa_raw_k.data() + static_cast<size_t>(fi) * 4 * 128,
              d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * qsa_n_full + fi) * kBatchQsaRawRing * 128 + qsa_b_ring_off,
              4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
        }
      }
      if (loop_pack.loaded && sl_loop_T >= 2) {
        const int32_t n_ep = slot_active_loop_banks(slot_id);
        snap.loop_extra.resize(static_cast<size_t>(n_ep));
        const size_t lc_seq = static_cast<size_t>(loop_n_core_lin) * gdn_c_layer;
        const size_t ls_seq = static_cast<size_t>(loop_n_core_lin) * gdn_s_layer;
        const size_t lkv_seq = static_cast<size_t>(loop_n_core_full) * kv_layer;
        const size_t lbsc_seq = static_cast<size_t>(loop_n_core_full) * kv_bsc_layer;
        const size_t lsc_seq = static_cast<size_t>(loop_n_core_full) * kv_sc_layer;
        for (int32_t ep = 0; ep < n_ep; ++ep) {
          const auto& lb = loop_batch_state[ep];
          auto& es = snap.loop_extra[static_cast<size_t>(ep)];
          if (!lb.ready) continue;
          if (loop_n_core_lin > 0) {
            es.gdn_conv.resize(lc_seq);
            es.gdn_S_bf16.resize(ls_seq);
            CUDA_CHECK(cudaMemcpyAsync(es.gdn_conv.data(), lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq, lc_seq * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(es.gdn_S_bf16.data(), lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq, ls_seq * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
          }
          if (loop_n_core_full > 0) {
            if (snap.kv_is_nvfp4) {
              es.kv_k_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_ksc_f4.resize(static_cast<size_t>(loop_n_core_full) * kv_bsc_copy);
              es.kv_vsc_f4.resize(static_cast<size_t>(loop_n_core_full) * kv_bsc_copy);
              es.kv_ks_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
              es.kv_vs_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
            } else if (snap.kv_is_fp8) {
              es.kv_k_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_ks_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
              es.kv_vs_f8.resize(static_cast<size_t>(loop_n_core_full) * kv_sc_copy);
            } else if (snap.kv_is_fp16) {
              es.kv_k_f16.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v_f16.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
            } else {
              es.kv_k.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
              es.kv_v.resize(static_cast<size_t>(loop_n_core_full) * kv_copy);
            }
            for (int32_t j = 0; j < loop_n_core_full; ++j) {
              const size_t src_off = static_cast<size_t>(slot_id) * lkv_seq + static_cast<size_t>(j) * kv_layer;
              const size_t src_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + static_cast<size_t>(j) * kv_bsc_layer;
              const size_t src_sc_off = static_cast<size_t>(slot_id) * lsc_seq + static_cast<size_t>(j) * kv_sc_layer;
              if (snap.kv_is_nvfp4) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ksc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, lb.d_b_kv_ksc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vsc_f4.data() + static_cast<size_t>(j) * kv_bsc_copy, lb.d_b_kv_vsc_f4 + src_bsc_off, kv_bsc_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, lb.d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, lb.d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              } else if (snap.kv_is_fp8) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f8.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_k_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f8.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_v_f8 + src_off, kv_copy * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_ks_f8.data() + static_cast<size_t>(j) * kv_sc_copy, lb.d_b_kv_ks_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_vs_f8.data() + static_cast<size_t>(j) * kv_sc_copy, lb.d_b_kv_vs_f8 + src_sc_off, kv_sc_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              } else if (snap.kv_is_fp16) {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k_f16.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_k_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v_f16.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_v_h + src_off, kv_copy * sizeof(__half), cudaMemcpyDeviceToHost, stream));
              } else {
                CUDA_CHECK(cudaMemcpyAsync(es.kv_k.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_k + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
                CUDA_CHECK(cudaMemcpyAsync(es.kv_v.data() + static_cast<size_t>(j) * kv_copy, lb.d_b_kv_v + src_off, kv_copy * sizeof(float), cudaMemcpyDeviceToHost, stream));
              }
            }
            const bool lb_snap_has_blk = qsa_fp8_blkk ? (lb.d_b_qsa_blk_k_f8 != nullptr) : (lb.d_b_qsa_blk_k != nullptr);  // [LANE-D]
            if (snap.has_qsa && lb_snap_has_blk && lb.d_b_qsa_raw_k) {
              if (qsa_n_blks > 0) es.qsa_blk_k.resize(static_cast<size_t>(loop_n_core_full) * qsa_n_blks * 128);
              es.qsa_raw_k.resize(static_cast<size_t>(loop_n_core_full) * 4 * 128);
              const int32_t lb_f8_cap = (d_qsa_scores_u != nullptr)
                  ? static_cast<int32_t>(std::max<size_t>(1, (static_cast<size_t>(qsa_score_tile_m) * qsa_max_blks) / 128u))
                  : 0;  // [LANE-D]
              for (int32_t j = 0; j < loop_n_core_full; ++j) {
                if (qsa_n_blks > 0) {
                  if (qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 && lb_f8_cap > 0) {  // [LANE-D]
                    const uint8_t* src_f8 = lb.d_b_qsa_blk_k_f8 + (static_cast<size_t>(slot_id) * loop_n_core_full + j) * qsa_fp8_layer_bytes;
                    __half* stage_h = reinterpret_cast<__half*>(d_qsa_scores_u);
                    for (int32_t b0 = 0; b0 < qsa_n_blks; b0 += lb_f8_cap) {
                      const int32_t nb_c = std::min<int32_t>(lb_f8_cap, qsa_n_blks - b0);
                      k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, stream>>>(src_f8, stage_h, nb_c, b0);
                      CUDA_CHECK(cudaMemcpyAsync(
                          es.qsa_blk_k.data() + (static_cast<size_t>(j) * qsa_n_blks + b0) * 128,
                          stage_h, static_cast<size_t>(nb_c) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                      CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                  } else {
                    CUDA_CHECK(cudaMemcpyAsync(
                        es.qsa_blk_k.data() + static_cast<size_t>(j) * qsa_n_blks * 128,
                        lb.d_b_qsa_blk_k + (static_cast<size_t>(slot_id) * loop_n_core_full + j) * qsa_max_blks * 128,
                        static_cast<size_t>(qsa_n_blks) * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                  }
                }
                CUDA_CHECK(cudaMemcpyAsync(
                    es.qsa_raw_k.data() + static_cast<size_t>(j) * 4 * 128,
                    lb.d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * loop_n_core_full + j) * kBatchQsaRawRing * 128 + qsa_b_ring_off,
                    4 * 128 * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
              }
            }
          }
        }
      }
      if (slot_id == 0 && single_last_res_hc_valid && d_single_last_res_hc) {
        snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
        CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_single_last_res_hc,
                                   static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        snap.last_argmax_tok = single_last_argmax_tok;
      } else if (mtp_ok && d_b_mtp_rin_last) {
        snap.last_res_hc.resize(static_cast<size_t>(hc_dim));
        CUDA_CHECK(cudaMemcpyAsync(snap.last_res_hc.data(), d_b_mtp_rin_last + static_cast<size_t>(slot_id) * hc_dim,
                                   static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        snap.last_argmax_tok = -1;
      }
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const int32_t id = next_snap_id++;
      prefix_snapshots.emplace(id, std::move(snap));
      return id;
    }
#endif
    return 0;
  }

  void prefix_free(int32_t snap_id) {
    if (prefix_snapshots.erase(snap_id) > 0) {
      strata_host_malloc_trim();
    }
  }

  int32_t step(int32_t tok, int32_t pos, float* out_logits) {
    cur_pos = pos;
#ifdef STRATA_GPU
    if (cfg.use_cuda) return cuda_step(tok, pos, out_logits);
#endif
    return cpu_step(tok, pos, out_logits);
  }

  inline void cpu_record_committed_token(int32_t pos_idx, int32_t tok) {
    if (pos_idx >= 0) {
      if (static_cast<int32_t>(mtp_tok_hist.size()) <= pos_idx) {
        mtp_tok_hist.resize(static_cast<size_t>(pos_idx + 1), -1);
      }
      mtp_tok_hist[static_cast<size_t>(pos_idx)] = tok;
    }
    suffix_cache.push_token(tok);
  }

  int32_t prefill(const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) return cuda_prefill(toks, n_toks, start_pos, out_last_logits);
#endif
    return prefill_cpu_impl(toks, n_toks, start_pos, out_last_logits);
  }

  int32_t prefill_interruptible(const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits,
                                const volatile uint8_t* preempt_flag, int32_t* out_done_toks) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) return cuda_prefill_impl(toks, n_toks, start_pos, out_last_logits, preempt_flag, out_done_toks);
#endif
    (void)preempt_flag;
    if (out_done_toks) *out_done_toks = n_toks;
    return prefill_cpu_impl(toks, n_toks, start_pos, out_last_logits);
  }

  int32_t prefill_cpu_impl(const int32_t* toks, int32_t n_toks, int32_t start_pos, float* out_last_logits) {
    if (n_toks <= 0) return 0;
    if (has_mtp && start_pos > 0 && mtp_kv_len == start_pos - 1 &&
        start_pos - 1 < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
      cpu_mtp_step(toks[0], cpu_mtp_rin_hist[static_cast<size_t>(start_pos - 1)], start_pos - 1, true, nullptr);
      mtp_kv_len = start_pos;
    }
    int32_t next_tok = 0;
    for (int32_t i = 0; i < n_toks; ++i) {
      cpu_record_committed_token(start_pos + i, toks[i]);
      float* lp = (i == n_toks - 1) ? out_last_logits : nullptr;
      next_tok = cpu_step(toks[i], start_pos + i, lp);
      if (has_mtp) {
        const int32_t p = start_pos + i;
        if (p >= 0 && p < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
          cpu_mtp_rin_hist[static_cast<size_t>(p)] = cpu_last_res_hc;
        }
        if (i + 1 < n_toks) {
          cpu_mtp_step(toks[i + 1], cpu_last_res_hc, p, true, nullptr);
          mtp_kv_len = p + 1;
        }
      }
    }
    return next_tok;
  }

  // Exact speculative verification against caller-supplied drafts (works on BOTH CPU and CUDA!)
  int32_t spec_verify_custom(int32_t first_tok, int32_t start_pos, const int32_t* custom_drafts,
                             int32_t draft_k, int32_t* out_accepted) {
    if (draft_k <= 0) {
      out_accepted[0] = step(first_tok, start_pos, nullptr);
      return 1;
    }
    const int32_t K = std::min(draft_k, kMaxVerifyM - 1);
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      const int32_t m_acc = cuda_verify_round(first_tok, start_pos, custom_drafts, K, out_accepted, false);
      stats.spec_rounds += 1;
      stats.spec_drafts_offered += K;
      stats.spec_drafts_accepted += (m_acc - 1);
      return m_acc;
    }
#endif
    // CPU exact speculative verify + rollback mirror!
    std::vector<CpuStateSnap> snaps(static_cast<size_t>(K + 2));
    snaps[0] = cpu_snapshot();
    int32_t preds[kMaxVerifyM]{};
    preds[0] = cpu_step(first_tok, start_pos, nullptr);
    snaps[1] = cpu_snapshot();
    for (int j = 0; j < K; ++j) {
      preds[j + 1] = cpu_step(custom_drafts[j], start_pos + j + 1, nullptr);
      snaps[static_cast<size_t>(j + 2)] = cpu_snapshot();
    }
    int32_t m_acc = 1;
    out_accepted[0] = preds[0];
    for (int j = 0; j < K; ++j) {
      if (preds[j] == custom_drafts[j]) {
        out_accepted[j + 1] = preds[j + 1];
        m_acc = j + 2;
      } else {
        break;
      }
    }
    if (m_acc < K + 1) {
      cpu_restore(snaps[static_cast<size_t>(m_acc)]);
    }
    cur_pos = start_pos + m_acc - 1;
    stats.spec_rounds += 1;
    stats.spec_drafts_offered += K;
    stats.spec_drafts_accepted += (m_acc - 1);
    return m_acc;
  }

  int32_t spec_decode_stream(int32_t first_tok, int32_t start_pos, int32_t n_gen,
                             int32_t draft_k, float min_p,
                             const int32_t* stop_toks, int32_t n_stop_toks,
                             strata_token_cb_t on_tokens, void* user_data,
                             int32_t* out_tokens) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_spec_decode_stream(first_tok, start_pos, n_gen, draft_k, min_p,
                                     stop_toks, n_stop_toks, on_tokens, user_data, out_tokens);
    }
#endif
    if (n_gen <= 0) return 0;
    if ((!has_mtp && !cfg.suffix_lookup) || draft_k <= 0) {
      int32_t tok = first_tok, pos = start_pos, written = 0;
      for (int32_t i = 0; i < n_gen; ++i) {
        tok = cpu_step(tok, pos++, nullptr);
        if (out_tokens) out_tokens[written] = tok;
        written += 1;
        const bool hit_stop = is_stop_token_in(tok, stop_toks, n_stop_toks);
        if (on_tokens && on_tokens(&tok, 1, user_data) != 0) break;
        if (hit_stop) break;
      }
      return written;
    }
    const int32_t max_k = std::min(draft_k, kMaxVerifyM - 1);
    int32_t written = 0, cur_tok = first_tok, pos = start_pos;
    cpu_record_committed_token(start_pos, first_tok);

    while (written < n_gen) {
      const int32_t rem = n_gen - written;
      const int32_t K_want = std::min(max_k, rem - 1);
      if (rem <= 1) {
        cur_tok = cpu_step(cur_tok, pos, nullptr);
        if (has_mtp && pos >= 0 && pos < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
          cpu_mtp_rin_hist[static_cast<size_t>(pos)] = cpu_last_res_hc;
        }
        if (out_tokens) out_tokens[written] = cur_tok;
        written += 1;
        cpu_record_committed_token(pos + 1, cur_tok);
        if (on_tokens) (void)on_tokens(&cur_tok, 1, user_data);
        pos += 1;
        break;
      }

      int32_t drafts[kMaxVerifyM]{};
      int32_t k_actual = 0;
      bool used_suffix = false;
      if (cfg.suffix_lookup) {
        const int32_t max_k_strong = std::min(kMaxVerifyM - 1, rem - 1);
        const int32_t max_k_weak = has_mtp ? 0 : std::min(std::min(max_k, 4), rem - 1);
        const int32_t k_suf = suffix_cache.propose(max_k_strong, max_k_weak, !has_mtp, drafts);
        if (k_suf >= 2 || (k_suf >= 1 && (!has_mtp || rem <= 3))) {
          k_actual = k_suf;
          used_suffix = true;
        }
      }

      if (!used_suffix && has_mtp && K_want > 0) {
        const int32_t target_kv_len = pos - 1;
        while (mtp_kv_len < target_kv_len) {
          cpu_mtp_step(mtp_tok_hist[static_cast<size_t>(mtp_kv_len + 1)],
                       cpu_mtp_rin_hist[static_cast<size_t>(mtp_kv_len)],
                       mtp_kv_len, true, nullptr);
          mtp_kv_len += 1;
        }
        std::vector<float> r_d = cpu_mtp_rin_hist[static_cast<size_t>(pos - 1)];
        int32_t d_in = cur_tok;
        for (int j = 0; j < K_want; ++j) {
          std::vector<float> r_next;
          d_in = cpu_mtp_step(d_in, r_d, (pos - 1) + j, false, &r_next);
          if (j == 0) mtp_kv_len = pos;
          drafts[k_actual++] = d_in;
          r_d = std::move(r_next);
        }
      }

      int32_t emitted[kMaxVerifyM]{};
      int32_t m_acc = 1;
      if (k_actual == 0) {
        emitted[0] = cpu_step(cur_tok, pos, nullptr);
        if (has_mtp && pos >= 0 && pos < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
          cpu_mtp_rin_hist[static_cast<size_t>(pos)] = cpu_last_res_hc;
        }
      } else {
        std::vector<CpuStateSnap> snaps(static_cast<size_t>(k_actual + 2));
        std::vector<std::vector<float>> rins(static_cast<size_t>(k_actual + 1));
        snaps[0] = cpu_snapshot();
        int32_t preds[kMaxVerifyM]{};
        preds[0] = cpu_step(cur_tok, pos, nullptr);
        rins[0] = cpu_last_res_hc;
        snaps[1] = cpu_snapshot();
        for (int j = 0; j < k_actual; ++j) {
          preds[j + 1] = cpu_step(drafts[j], pos + j + 1, nullptr);
          rins[static_cast<size_t>(j + 1)] = cpu_last_res_hc;
          snaps[static_cast<size_t>(j + 2)] = cpu_snapshot();
        }
        emitted[0] = preds[0];
        for (int j = 0; j < k_actual; ++j) {
          if (preds[j] == drafts[j]) { emitted[j + 1] = preds[j + 1]; m_acc = j + 2; }
          else break;
        }
        if (m_acc < k_actual + 1) cpu_restore(snaps[static_cast<size_t>(m_acc)]);
        if (has_mtp) {
          for (int j = 0; j < m_acc; ++j) {
            if (pos + j >= 0 && pos + j < static_cast<int32_t>(cpu_mtp_rin_hist.size())) {
              cpu_mtp_rin_hist[static_cast<size_t>(pos + j)] = rins[static_cast<size_t>(j)];
            }
          }
        }
      }

      int32_t emit_cnt = 0;
      bool hit_stop = false;
      for (int i = 0; i < m_acc && written < n_gen; ++i) {
        if (out_tokens) out_tokens[written] = emitted[i];
        written += 1;
        emit_cnt += 1;
        cpu_record_committed_token(pos + 1 + i, emitted[i]);
        if (is_stop_token_in(emitted[i], stop_toks, n_stop_toks)) {
          hit_stop = true;
          break;
        }
      }
      stats.spec_rounds += 1;
      stats.spec_drafts_offered += k_actual;
      stats.spec_drafts_accepted += (m_acc - 1);
      if (used_suffix) {
        stats.spec_suffix_drafts_offered += k_actual;
        stats.spec_suffix_drafts_accepted += (m_acc - 1);
      }
      if (on_tokens && emit_cnt > 0 && on_tokens(emitted, emit_cnt, user_data) != 0) {
        break;
      }
      if (hit_stop) break;
      cur_tok = emitted[m_acc - 1];
      pos += m_acc;
    }
    return written;
  }

  int32_t spec_decode(int32_t first_tok, int32_t start_pos, int32_t n_gen,
                      int32_t draft_k, float min_p, int32_t* out_tokens) {
    return spec_decode_stream(first_tok, start_pos, n_gen, draft_k, min_p,
                              nullptr, 0, nullptr, nullptr, out_tokens);
  }

  int32_t generate_batch(int32_t B, const int32_t* prompts_flat, const int32_t* prompt_offsets,
                         int32_t n_gen, int32_t* out_tokens,
                         double* out_prefill_ms, double* out_decode_ms) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      return cuda_generate_batch(B, prompts_flat, prompt_offsets, n_gen, out_tokens, out_prefill_ms, out_decode_ms);
    }
#endif
    if (B <= 0 || n_gen <= 0) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    double pf_ms = 0.0, dec_ms = 0.0;
    for (int32_t b = 0; b < B; ++b) {
      reset_state();
      const int32_t off = prompt_offsets[b];
      const int32_t plen = prompt_offsets[b + 1] - off;
      const auto tp0 = std::chrono::steady_clock::now();
      int32_t tok = prefill(prompts_flat + off, plen, 0, nullptr);
      const auto tp1 = std::chrono::steady_clock::now();
      out_tokens[static_cast<size_t>(b) * n_gen + 0] = tok;
      int32_t pos = plen;
      for (int32_t g = 1; g < n_gen; ++g) {
        tok = cpu_step(tok, pos++, nullptr);
        out_tokens[static_cast<size_t>(b) * n_gen + g] = tok;
      }
      const auto tp2 = std::chrono::steady_clock::now();
      pf_ms += std::chrono::duration<double, std::milli>(tp1 - tp0).count();
      dec_ms += std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    }
    (void)t0;
    if (out_prefill_ms) *out_prefill_ms = pf_ms;
    if (out_decode_ms) *out_decode_ms = dec_ms;
    return B * n_gen;
  }

  void fetch_telemetry(float out_excess[CH_COUNT], float out_tail[CH_COUNT]) {
#ifdef STRATA_GPU
    if (cfg.use_cuda) {
      CUDA_CHECK(cudaMemcpy(excess, d_excess, CH_COUNT * sizeof(float), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(tail, d_tail, CH_COUNT * sizeof(float), cudaMemcpyDeviceToHost));
      batch_async_tail_pending = false;
      refresh_hyperdrive_stats_on_gpu_thread();
      refresh_orbital_stats_on_gpu_thread();
    }
#endif
    memcpy(out_excess, excess, CH_COUNT * sizeof(float));
    memcpy(out_tail, tail, CH_COUNT * sizeof(float));
  }

  // [LANE-C] 2F: Build Layer-0 top-8 expert 64-bit signature table for CoactTree (~1.98 MiB, ~5 ms)
  void build_df2_l0_router_sig() {
#ifdef STRATA_GPU
    if (!cfg.use_cuda || !df2.loaded || layers.empty() || !tok_embd.ptr ||
        !layers[0].ffn_gate_inp.ptr || cfg.vocab <= 0 || cfg.n_experts <= 0) {
      return;
    }
    if (const char* ev = getenv("STRATA_NO_COACT_TREE"); ev && atoi(ev) != 0) return;
    if (df2.d_l0_router_sig != nullptr) {
      cudaFree(df2.d_l0_router_sig);
      df2.d_l0_router_sig = nullptr;
    }
    const int32_t V = cfg.vocab;
    const int32_t H = cfg.hidden;
    const int32_t E = cfg.n_experts;
    const int32_t K_sig = std::min<int32_t>(8, std::max<int32_t>(1, cfg.n_experts_used));
    constexpr int32_t kChunk = 512;
    uint64_t* d_sig = nullptr;
    int32_t* d_tok = nullptr;
    float* d_e = nullptr;
    float* d_rl = nullptr;
    if (cudaMalloc(&d_sig, static_cast<size_t>(V) * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&d_tok, static_cast<size_t>(kChunk) * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_e, static_cast<size_t>(kChunk) * H * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_rl, static_cast<size_t>(kChunk) * E * sizeof(float)) != cudaSuccess) {
      if (d_sig) cudaFree(d_sig);
      if (d_tok) cudaFree(d_tok);
      if (d_e) cudaFree(d_e);
      if (d_rl) cudaFree(d_rl);
      return;
    }
    for (int32_t off = 0; off < V; off += kChunk) {
      const int32_t cnt = std::min<int32_t>(kChunk, V - off);
      k_df2_fill_tok_range<<<(cnt + 255) / 256, 256, 0, stream>>>(d_tok, off, cnt);
      k_embed_lookup_batch<<<dim3((H + 255) / 256, cnt), 256, 0, stream>>>(
          tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_tok, cnt, d_e, nullptr, 0);
      k_df2_unit_rmsnorm_inplace<<<cnt, 256, 0, stream>>>(d_e, cnt, H, cfg.rms_eps);
      dispatch_gemm_q8_1_cuda(layers[0].ffn_gate_inp, Q8_1Mat{}, d_e, cnt, d_rl, 1.0f, stream);
      k_df2_pack_l0_router_sig64<<<cnt, 256, 0, stream>>>(d_rl, cnt, E, K_sig, d_sig + off);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(d_tok);
    cudaFree(d_e);
    cudaFree(d_rl);
    df2.d_l0_router_sig = d_sig;
    fprintf(stderr, "[LANE-C][COACT-TREE] Built Layer-0 top-%d router signatures for %d tokens (%.2f MiB)\n",
            K_sig, V, static_cast<double>(V) * sizeof(uint64_t) / 1048576.0);
#endif
  }

  // [LANE-C][M9-A3]: Extract real DFlash2 greedy verify traces (h_12 or h_20 FP16, draft emb FP16, rejected, draft_pos)
  // for offline training of Layer-12 / Layer-20 suffix compaction probes (`tools/train_l{12,20}_compact_probe.py`).
  int32_t cuda_extract_l20_traces(
      const int32_t* prompt_ids, int32_t prompt_len,
      int32_t max_steps, int32_t draft_k,
      uint16_t* out_h20_fp16, uint16_t* out_emb_fp16,
      uint8_t* out_rejected, int32_t* out_draft_pos,
      int32_t max_samples,
      int32_t tap_split_mode = 1,
      int32_t cont_split_mode = 2) {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (!cfg.use_cuda || !df2.loaded || !df2.enabled || cfg.n_layers < 24 ||
        !prompt_ids || prompt_len <= 0 || max_steps <= 0 || max_samples <= 0 ||
        !out_h20_fp16 || !out_emb_fp16 || !out_rejected || !out_draft_pos) {
      return -1;
    }
    const int32_t K = std::max<int32_t>(3, std::min<int32_t>(7, draft_k));
    const int32_t S = K + 1;
    const int32_t H = cfg.hidden;
    const int32_t ple_dim = std::max<int32_t>(1, cfg.ple_n_heads * cfg.ple_head_dim);
    ensure_cuda_batch_pool(std::max<int32_t>(1, batch_pool_cap));
    if (batch_pool_cap < 1 || !df2.ensure_batch_pool(batch_pool_cap) || !df2.ensure_feat_cap(S)) return -1;
    if (!ensure_slot_kv_mapped(0, prompt_len + max_steps * S + 64)) return -1;

    int32_t sid0 = 0;
    int32_t tok_off[2] = {0, prompt_len};
    int32_t sp0 = 0;
    int32_t cur_tok = 0;
    if (slot_prefill_batch(1, &sid0, prompt_ids, tok_off, &sp0, &cur_tok, nullptr) <= 0) return -1;
    int32_t pos = prompt_len;

    const bool use_w2 = (lm_head_w2_draft.ptr != nullptr && lm_head_w2_draft.cols == H);
    const bool use_short = (!use_w2 && lm_head_mtp_short.ptr != nullptr && d_mtp_draft_vocab_map != nullptr);
    const RawMatrixDesc& full_df_lm = lm_head_mtp_nvfp4.ptr ? lm_head_mtp_nvfp4 : (df2.own_lm_nvfp4.ptr ? df2.own_lm_nvfp4 : lm_head);
    const RawMatrixDesc& df_lm = use_w2 ? lm_head_w2_draft : (use_short ? lm_head_mtp_short : full_df_lm);
    const int32_t* df_vmap = use_w2 ? d_lm_head_w2_vmap : (use_short ? d_mtp_draft_vocab_map : nullptr);

    uint16_t* d_h20_tmp = nullptr;
    uint16_t* d_emb_tmp = nullptr;
    if (cudaMalloc(&d_h20_tmp, static_cast<size_t>(K) * H * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_emb_tmp, static_cast<size_t>(K) * H * sizeof(uint16_t)) != cudaSuccess) {
      if (d_h20_tmp) cudaFree(d_h20_tmp);
      if (d_emb_tmp) cudaFree(d_emb_tmp);
      return -1;
    }

    SlotSpecParams sp{};
    sp.temp = 0.0f;
    sp.top_p = 1.0f;
    sp.top_k = 0;
    sp.accept_top_k = 1;
    sp.ban_tok_id = -1;
    sp.grammar_row_base = -1;
    h_slot_spec_params[0] = sp;
    CUDA_CHECK(cudaMemcpyAsync(d_slot_spec_params, h_slot_spec_params, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, stream));

    std::vector<uint16_t> h_h20_step(static_cast<size_t>(K) * H);
    std::vector<uint16_t> h_emb_step(static_cast<size_t>(K) * H);
    std::vector<int32_t> h_acc(S, 0), h_corr(S, 0);
    int32_t n_written = 0;

    for (int32_t step = 0; step < max_steps && n_written < max_samples; ++step) {
      if (pos + S + 2 >= cfg.max_context) break;
      int32_t drafts[kDf2MaxBlock]{};
      int32_t n_valid = 0;
      float p_min_0 = 0.0f;
      df2.run_draft_round_batch(
          cublas, 1, &sid0, &cur_tok, &pos, K, &p_min_0,
          tok_embd, df_lm, df_vmap, d_slot_spec_params, nullptr, 0, 0,
          false, cfg.is_neutr, d_tbl, d_excess, d_tail, stream,
          false, drafts, &n_valid, nullptr, nullptr, nullptr,
          nullptr, nullptr, use_w2 ? &full_df_lm : nullptr, 0);
      const int32_t k_eff = std::max<int32_t>(1, std::min<int32_t>(K, n_valid));

      int32_t step_toks[kDf2MaxBlock + 1]{};
      int32_t ver_dt[kDf2MaxBlock + 1]{};
      step_toks[0] = cur_tok;
      for (int32_t j = 0; j < S; ++j) ver_dt[j] = -1;
      for (int32_t j = 0; j < K; ++j) {
        step_toks[1 + j] = (j < k_eff) ? drafts[j] : cur_tok;
        if (j < k_eff) ver_dt[j] = drafts[j];
      }
      CUDA_CHECK(cudaMemcpyAsync(d_b_slot_ids, &sid0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_b_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_step_toks, step_toks, static_cast<size_t>(S) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_ver_row_draft_tok, ver_dt, static_cast<size_t>(S) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      if (cfg.ple_layer_id >= 0) {
        const auto& sh0 = slot_tok_hists[0];
        const size_t kh = std::min<size_t>(sh0.size(), 16);
        std::vector<int32_t> tmp_h(sh0.end() - static_cast<ptrdiff_t>(kh), sh0.end());
        lookup_ple_batch_hist(step_toks, S, tmp_h, h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_emb_pinned, static_cast<size_t>(S) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, stream));
      }

      enqueue_cuda_forward_batch(S, 5, true, false, true, S, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, 0, nullptr, tap_split_mode);
      k_l20_pack_trace_fp16<<<dim3((H + 255) / 256, k_eff), 256, 0, stream>>>(
          d_res_hc, nullptr, d_emb, d_h20_tmp, d_emb_tmp, k_eff, H, cfg.hc_count);
      enqueue_cuda_forward_batch(S, 5, true, false, true, S, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, 0, nullptr, cont_split_mode);

      CUDA_CHECK(cudaMemcpyAsync(h_h20_step.data(), d_h20_tmp, static_cast<size_t>(k_eff) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_emb_step.data(), d_emb_tmp, static_cast<size_t>(k_eff) * H * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_acc.data(), d_ver_accepted, static_cast<size_t>(S) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_corr.data(), d_ver_corr_tok, static_cast<size_t>(S) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      int32_t m_acc = 1;
      int32_t emitted[kDf2MaxBlock + 1]{};
      bool all_acc = true;
      for (int32_t j = 0; j < k_eff; ++j) {
        if (n_written < max_samples) {
          memcpy(out_h20_fp16 + static_cast<size_t>(n_written) * H,
                 h_h20_step.data() + static_cast<size_t>(j) * H, static_cast<size_t>(H) * sizeof(uint16_t));
          memcpy(out_emb_fp16 + static_cast<size_t>(n_written) * H,
                 h_emb_step.data() + static_cast<size_t>(j) * H, static_cast<size_t>(H) * sizeof(uint16_t));
          out_rejected[n_written] = (all_acc && h_acc[j] != 0) ? 0u : 1u;
          out_draft_pos[n_written] = j + 1;
          n_written += 1;
        }
        if (all_acc) {
          if (h_acc[j] != 0) {
            emitted[j] = drafts[j];
          } else {
            emitted[j] = h_corr[j];
            m_acc = j + 1;
            all_acc = false;
          }
        }
      }
      if (all_acc) {
        emitted[k_eff] = h_corr[k_eff];
        m_acc = k_eff + 1;
      }

      CUDA_CHECK(cudaMemcpyAsync(d_b_m_acc, &m_acc, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      const bool use_defer_tr = (gdn_defer_ready(1) && S <= kGdnMaxPendS);
      cuda_rollback_batch_seqs(1, S, false, 1, nullptr, nullptr, use_defer_tr);
      if (use_defer_tr) {
        cuda_commit_deferred_gdn(1, S, false, 1);
      } else if (d_b_gdn_S_buf_idx && d_b_gdn_S_bak) {
        k_gdn_flip_accepted_buf_idx<<<1, 64, 0, stream>>>(d_b_gdn_S_buf_idx, d_b_slot_ids, d_b_m_acc, 1, S, nullptr, nullptr);
      }
      int32_t src_i[kDf2MaxBlock + 1], sid_i[kDf2MaxBlock + 1], pos_i[kDf2MaxBlock + 1];
      for (int32_t j = 0; j < m_acc; ++j) { src_i[j] = j; sid_i[j] = 0; pos_i[j] = pos + j; }
      df2.run_inject_accepted_batch_ragged(
          cublas, m_acc, src_i, sid_i, pos_i, false,
          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, can_df2_preproj(S, true, true, false));
      df2.slot_kv_len[0] = pos + m_acc;
      CUDA_CHECK(cudaStreamSynchronize(stream));

      auto& sh = slot_tok_hists[0];
      sh.push_back(cur_tok);
      for (int32_t j = 0; j < m_acc - 1; ++j) sh.push_back(emitted[j]);
      cur_tok = emitted[m_acc - 1];
      pos += m_acc;
      if (cur_tok == 248044 || cur_tok == 248046) break;
    }

    cudaFree(d_h20_tmp);
    cudaFree(d_emb_tmp);
    return n_written;
#else
    (void)prompt_ids; (void)prompt_len; (void)max_steps; (void)draft_k;
    (void)out_h20_fp16; (void)out_emb_fp16; (void)out_rejected; (void)out_draft_pos; (void)max_samples;
    return -1;
#endif
  }

  // Hyper-MoE Mode A (0.000000 KL): Coupon-Collector Bellman verify tree-width selector.
  // Returns M* in {4, 8, 16, 24, 32} bounded by max_m when STRATA_HYPERMOE_TREE_CTRL=1,
  // or max_m unchanged when disabled (0-bit diff default).
  inline int32_t hypermoe_select_verify_width(float q_hat, int32_t max_m) const {
    if (!hypermoe_cfg.tree_ctrl_enabled || max_m <= 0) return max_m;
    const int32_t m_star = strata::hypermoe::select_bellman_tree_width(q_hat, hypermoe_cfg.bellman, max_m);
    return (m_star > 0) ? m_star : max_m;
  }
};
#endif  // QWEN_FLASH_SEC_DEVLOOP_VERIFY_BATCH

#ifdef QWEN_FLASH_SEC_DEVLOOP_TAIL_INCLUDES
#include "strata_ondevice_loop.cuh"
#include "strata_spec_devloop.cuh"
#if defined(STRATA_GPU) && STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
#include "strata_loop_self_spec.cuh"
#endif
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
#define STRATA_LOOPD_PIPELINE_IMPL  // [LANE-F]
#include "strata_loopd_pipeline.cuh"  // [LANE-F]
#endif
#include "strata_kv_checkpoint.cuh"   // [M9-A2] Tier 5B/5C KV+GDN Checkpoint & Tier 2 Grace SoC helpers
#endif  // QWEN_FLASH_SEC_DEVLOOP_TAIL_INCLUDES

#ifdef QWEN_FLASH_SEC_DEVLOOP_MAPS
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
namespace {
std::mutex g_loopd_mu;  // [LANE-F]
std::unordered_map<void*, strata::StrataLoopDPipeline*> g_loopd_map;  // [LANE-F]
}
#endif

#ifdef STRATA_GPU
namespace {
// [LANE-C] 2D: Per-engine lossless Sparse-Expert Self-Speculation state map (opt-in STRATA_SPARSE_SELF_SPEC=1)
std::mutex g_sparse_mu;
std::unordered_map<void*, strata::SparseSelfSpecState*> g_sparse_map;
}
#endif

#ifdef STRATA_GPU
namespace {
std::mutex g_sdl_mu;
#if STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
std::unordered_map<void*, strata::LoopSelfSpecState*> g_hv_map;
#endif
#if defined(STRATA_HIP_AMD) || (defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
std::unordered_map<void*, strata::StrataSpecDevLoop*> g_sdl_map;
#endif
}
#endif

static void strata_sdl_invalidate_or_destroy(void* handle, bool destroy_entry) {
#ifdef STRATA_GPU
  if (handle) {
    // [LANE-C] 2D
    std::lock_guard<std::mutex> slk(g_sparse_mu);
    auto sit = g_sparse_map.find(handle);
    if (sit != g_sparse_map.end()) {
      if (destroy_entry) {
        delete sit->second;
        g_sparse_map.erase(sit);
      } else if (sit->second) {
        sit->second->invalidate_graphs();
      }
    }
  }
#endif
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
  if (handle && destroy_entry) {  // [LANE-F]
    std::lock_guard<std::mutex> lk(g_loopd_mu);
    auto lit = g_loopd_map.find(handle);
    if (lit != g_loopd_map.end()) {
      delete lit->second;
      g_loopd_map.erase(lit);
    }
  }
#endif
#ifdef STRATA_GPU
  if (!handle) return;
  std::lock_guard<std::mutex> lk(g_sdl_mu);
#if defined(STRATA_HIP_AMD) || (defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
  auto it = g_sdl_map.find(handle);
  if (it != g_sdl_map.end()) {
    if (destroy_entry) {
      delete it->second;
      g_sdl_map.erase(it);
    } else if (it->second) {
      it->second->invalidate_graphs();
    }
  }
#endif
#if STRATA_ENABLE_LOOP_SELF_SPEC_ENABLED
  auto hit = g_hv_map.find(handle);
  if (hit != g_hv_map.end()) {
    if (destroy_entry) {
      delete hit->second;
      g_hv_map.erase(hit);
    } else if (hit->second) {
      hit->second->clear_graphs();
    }
  }
#endif
#else
  (void)handle; (void)destroy_entry;
#endif
}

#endif  // QWEN_FLASH_SEC_DEVLOOP_MAPS
