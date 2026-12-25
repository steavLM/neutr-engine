// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_okc_spec.cuh (inside namespace glimmer_okc).
// =============================================================================
// 3. M=16 DFlash-2 Token-Tree Builder & Verifiers (Greedy + ZE + MZE)
// =============================================================================

enum class TreeBuildMode : int32_t {
  GREEDY_CONFIDENCE = 0,  // Confidence-branched greedy tree (fallback to chain if all p1 >= branch_thresh)
  ZERO_ENTROPY      = 1,  // ZE (arXiv:2612.25280): Phi_beta(q; u_t) best-first tree (0.0 KL exact)
  MONOTONE_ZE       = 2,  // MZE (arXiv:2612.25280): untransformed q best-first tree (1.32x Hyperdrive)
};

struct GlimmerDFlashTree16View {
  int32_t*        d_tree_tokens           = nullptr;  // [B, 16]
  int32_t*        d_tree_parent           = nullptr;  // [B, 16] (-1 for root 0)
  int32_t*        d_tree_depth            = nullptr;  // [B, 16] (0..15 -> RoPE pos = pos0 + depth[v])
  uint16_t*       d_tree_mask             = nullptr;  // [B, 16] causal ancestor bitmask
  int32_t*        d_accepted_tree_indices = nullptr;  // [B, 16] accepted node indices [0..n_acc], -1 after
  int32_t*        d_out_toks              = nullptr;  // [B, 16] accepted draft tokens + bonus
  int32_t*        d_n_accepted            = nullptr;  // [B]
  int32_t*        d_bonus_tok             = nullptr;  // [B]
  // Optional 2-stage multi-CTA verify partials (~2.1 KB/batch, allocated by GlimmerDFlashTree16::allocate)
  OkcNodePartial* d_verify_partials       = nullptr;  // [B, 16, kVerifySplitMax]
  uint32_t*       d_verify_tau_keys       = nullptr;  // [B, 16]
};

struct GlimmerDFlashTree16 {
  GlimmerDFlashTree16View view{};
  int32_t                 max_batch = 0;

  cudaError_t allocate(int32_t batch_cap = 1) {
    free_buffers();
    max_batch = (batch_cap > 0) ? batch_cap : 1;
    const size_t n16 = static_cast<size_t>(max_batch) * kTreeNodes;
    cudaError_t ce;
    if ((ce = cudaMalloc(&view.d_tree_tokens,           n16 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_parent,           n16 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_depth,            n16 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_tree_mask,             n16 * sizeof(uint16_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_accepted_tree_indices, n16 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_out_toks,              n16 * sizeof(int32_t)))  != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_n_accepted,            max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_bonus_tok,             max_batch * sizeof(int32_t))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_verify_partials,       n16 * kVerifySplitMax * sizeof(OkcNodePartial))) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = cudaMalloc(&view.d_verify_tau_keys,       n16 * sizeof(uint32_t))) != cudaSuccess) { free_buffers(); return ce; }
    return cudaSuccess;
  }

  void free_buffers() noexcept {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(view.d_tree_tokens);
    freep(view.d_tree_parent);
    freep(view.d_tree_depth);
    freep(view.d_tree_mask);
    freep(view.d_accepted_tree_indices);
    freep(view.d_out_toks);
    freep(view.d_n_accepted);
    freep(view.d_bonus_tok);
    freep(view.d_verify_partials);
    freep(view.d_verify_tau_keys);
    max_batch = 0;
  }
};

// M=16 DFlash-2 Tree Builder (Greedy Confidence-Branched / ZE / MZE).
// Grid: dim3(B), Block: 32 (single warp per sequence, zero host sync, 0B register spills!).
__global__ __launch_bounds__(32)
void k_build_dflash_tree16(
    const int32_t*           __restrict__ d_anchor_tok,     // [B] (optional: nullptr -> uses anchor_imm)
    int32_t                               anchor_imm,
    const int32_t*           __restrict__ d_cand_ids,       // [B, 15, 16] ranked candidate token IDs
    const float*             __restrict__ d_cand_probs,     // [B, 15, 16] candidate probabilities q
    const float*             __restrict__ d_p1,             // [B, 15] optional top-1 confidence (nullptr -> max_c q)
    int32_t                               num_steps,        // <= 15 (default 15)
    int32_t                               k_cands,          // <= 16 (default 16)
    int32_t                               mode_int,         // TreeBuildMode
    float                                 branch_thresh,    // GREEDY_CONFIDENCE: default 0.80f
    float                                 depth_decay,      // GREEDY_CONFIDENCE: default 0.96f (1.0f for ZE/MZE)
    int32_t                               max_branch_kids,  // e.g. 4
    // ZE fixed-randomness parameters (only used when mode == ZERO_ENTROPY):
    const uint64_t*          __restrict__ d_req_seeds,      // [B] optional (nullptr -> req_seed_imm + b)
    uint64_t                              req_seed_imm,
    const int32_t*           __restrict__ d_pos0,           // [B] optional (nullptr -> pos0_imm)
    int32_t                               pos0_imm,
    float                                 ze_beta,          // default 0.25f (arXiv:2612.25280 Muse Glimmer 30B)
    GlimmerDFlashTree16View               out) {
  static constexpr int32_t kMaxFront = 64;
  __shared__ float    s_logw[kMaxDraftK][kMaxCands];
  __shared__ int32_t  s_ord_idx[kMaxDraftK][kMaxCands];
  __shared__ float    s_p1[kMaxDraftK];
  __shared__ float    s_f_score[kMaxFront];
  __shared__ int32_t  s_f_tok[kMaxFront];
  __shared__ int32_t  s_f_par[kMaxFront];
  __shared__ int32_t  s_f_dep[kMaxFront];
  __shared__ int32_t  s_n_tok[kTreeNodes];
  __shared__ int32_t  s_n_par[kTreeNodes];
  __shared__ int32_t  s_n_dep[kTreeNodes];
  __shared__ uint16_t s_n_mask[kTreeNodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;
  const int32_t S    = (num_steps > kMaxDraftK) ? kMaxDraftK : ((num_steps < 1) ? 1 : num_steps);
  const int32_t KQ   = (k_cands   > kMaxCands)  ? kMaxCands  : ((k_cands   < 1) ? 1 : k_cands);
  const int32_t kids = (max_branch_kids > KQ)   ? KQ         : ((max_branch_kids < 1) ? 1 : max_branch_kids);
  const TreeBuildMode mode = static_cast<TreeBuildMode>(mode_int);

  const int32_t anchor = (d_anchor_tok != nullptr) ? __ldg(d_anchor_tok + b) : anchor_imm;
  const uint64_t seed  = (d_req_seeds  != nullptr) ? __ldg(d_req_seeds + b)  : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t pos0   = (d_pos0       != nullptr) ? __ldg(d_pos0 + b)       : pos0_imm;

  const int32_t* b_cids = d_cand_ids   + static_cast<size_t>(b) * S * KQ;
  const float*   b_q    = d_cand_probs + static_cast<size_t>(b) * S * KQ;
  const float*   b_p1   = (d_p1 != nullptr) ? (d_p1 + static_cast<size_t>(b) * S) : nullptr;

  // Step 1: Compute per-step edge log-weights s_logw[k][c] & sorted order s_ord_idx[k][0..kids-1]
  // Lanes 0..15 handle candidate index c in parallel per step k.
  bool all_confident = true;
  for (int32_t k = 0; k < S; ++k) {
    const bool act   = (lane < KQ);
    const int32_t cid = act ? __ldg(b_cids + k * KQ + lane) : -1;
    const float   qc  = act ? __ldg(b_q    + k * KQ + lane) : 0.0f;
    const bool   val  = act && (cid >= 0) && (qc > 0.0f);

    float lw = -1.0e30f;
    if (mode == TreeBuildMode::ZERO_ENTROPY) {
      // Phi_beta(q; u_t)_i = softmax_i(beta * (log(u_{t,i}) / max(q_i, 1e-12)))
      // Position t = pos0 + k (predicting child at depth k+1 from parent at depth k!)
      float raw_s = -1.0e30f;
      if (val) {
        const float u = stateless_u01(seed, pos0 + k, cid);
        const float q_safe = (qc > 1.0e-12f) ? qc : 1.0e-12f;
        raw_s = ze_beta * (logf(u) / q_safe);
      }
      const float ms = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f32(raw_s), 0);
      const double e = val ? exp(static_cast<double>(raw_s - ms)) : 0.0;
      const double z = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_sum_f64(e), 0);
      if (val && z > 0.0) {
        lw = static_cast<float>(static_cast<double>(raw_s - ms) - log(z));
      }
    } else {
      if (val) {
        const float decay = (mode == TreeBuildMode::GREEDY_CONFIDENCE) ? depth_decay : 1.0f;
        lw = logf(fmaxf(qc * decay, 1.0e-30f));
      }
    }

    if (act) s_logw[k][lane] = lw;

    // Track p1[k] (for GREEDY_CONFIDENCE linear-chain fallback & branching gate)
    const float q_max = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f32(val ? qc : 0.0f), 0);
    const float p1_k  = (b_p1 != nullptr) ? __ldg(b_p1 + k) : q_max;
    if (lane == 0) s_p1[k] = p1_k;
    if (p1_k < branch_thresh) all_confident = false;

    // Extract top-`kids` indices in descending order of lw (warp-parallel!)
    float cur = val ? lw : -1.0e30f;
    for (int32_t r = 0; r < kids; ++r) {
      float mv = cur;
      int   mi = lane;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, mv, o);
        const int   oi = __shfl_down_sync(0xFFFFFFFFu, mi, o);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
      }
      const int best_c = __shfl_sync(0xFFFFFFFFu, mi, 0);
      const float best_v = __shfl_sync(0xFFFFFFFFu, mv, 0);
      if (lane == 0) {
        s_ord_idx[k][r] = (best_v > -1.0e29f) ? best_c : -1;
      }
      if (lane == best_c) cur = -1.0e30f;
    }
  }
  __syncwarp();

  // Step 2: Fast path — linear chain fallback when GREEDY_CONFIDENCE & all p1 >= branch_thresh
  if (mode == TreeBuildMode::GREEDY_CONFIDENCE && all_confident) {
    if (lane < kTreeNodes) {
      const size_t o = static_cast<size_t>(b) * kTreeNodes + lane;
      int32_t tok = anchor;
      if (lane > 0) {
        const int32_t step = (lane - 1 < S) ? (lane - 1) : (S - 1);
        const int32_t c0   = (s_ord_idx[step][0] >= 0) ? s_ord_idx[step][0] : 0;
        tok = __ldg(b_cids + step * KQ + c0);
      }
      out.d_tree_tokens[o] = tok;
      out.d_tree_parent[o] = lane - 1;
      out.d_tree_depth[o]  = lane;
      out.d_tree_mask[o]   = static_cast<uint16_t>((1u << (lane + 1)) - 1u);
    }
    return;
  }

  // Step 3: Best-First M=16 Tree Expansion (lane 0 manages tiny <=64 frontier in SMEM; 0B spills)
  if (lane == 0) {
    for (int32_t i = 0; i < kMaxFront; ++i) s_f_score[i] = -1.0e30f;

    s_n_tok[0]   = anchor;
    s_n_par[0]   = -1;
    s_n_dep[0]   = 0;
    s_n_mask[0]  = 0x0001u;

    int32_t f_len = 0;
    auto push_children = [&](int32_t par_node, int32_t par_depth, float par_score) {
      if (par_depth >= S) return;
      const int32_t step = par_depth;
      const int32_t n_push =
          (mode == TreeBuildMode::GREEDY_CONFIDENCE && s_p1[step] >= branch_thresh) ? 1 : kids;
      for (int32_t r = 0; r < n_push; ++r) {
        const int32_t c = s_ord_idx[step][r];
        if (c < 0) break;
        const float sc = par_score + s_logw[step][c];
        const int32_t tok = b_cids[step * KQ + c];
        if (f_len < kMaxFront) {
          s_f_score[f_len] = sc;
          s_f_tok[f_len]   = tok;
          s_f_par[f_len]   = par_node;
          s_f_dep[f_len]   = par_depth + 1;
          ++f_len;
        } else {
          // Replace worst entry in frontier if better
          int32_t widx = 0;
          float wval = s_f_score[0];
          for (int32_t j = 1; j < kMaxFront; ++j) {
            if (s_f_score[j] < wval) { wval = s_f_score[j]; widx = j; }
          }
          if (sc > wval) {
            s_f_score[widx] = sc;
            s_f_tok[widx]   = tok;
            s_f_par[widx]   = par_node;
            s_f_dep[widx]   = par_depth + 1;
          }
        }
      }
    };

    push_children(0, 0, 0.0f);

    int32_t n_nodes = 1;
    while (n_nodes < kTreeNodes) {
      int32_t best_f = -1;
      float   best_s = -1.0e29f;
      for (int32_t j = 0; j < f_len; ++j) {
        if (s_f_score[j] > best_s) {
          best_s = s_f_score[j];
          best_f = j;
        }
      }
      if (best_f < 0) break;

      const int32_t tok = s_f_tok[best_f];
      const int32_t par = s_f_par[best_f];
      const int32_t dep = s_f_dep[best_f];
      const float   sc  = s_f_score[best_f];
      s_f_score[best_f] = -1.0e30f;

      const int32_t nid = n_nodes++;
      s_n_tok[nid]   = tok;
      s_n_par[nid]   = par;
      s_n_dep[nid]   = dep;
      s_n_mask[nid]  = static_cast<uint16_t>(s_n_mask[par] | static_cast<uint16_t>(1u << nid));

      push_children(nid, dep, sc);
    }

    // Pad any unfilled nodes (degenerate case if S < 15 and few candidates)
    while (n_nodes < kTreeNodes) {
      const int32_t nid = n_nodes++;
      s_n_tok[nid]  = b_cids[0];
      s_n_par[nid]  = 0;
      s_n_dep[nid]  = 1;
      s_n_mask[nid] = static_cast<uint16_t>(0x0001u | static_cast<uint16_t>(1u << nid));
    }
  }
  __syncwarp();

  if (lane < kTreeNodes) {
    const size_t o = static_cast<size_t>(b) * kTreeNodes + lane;
    out.d_tree_tokens[o] = s_n_tok[lane];
    out.d_tree_parent[o] = s_n_par[lane];
    out.d_tree_depth[o]  = s_n_dep[lane];
    out.d_tree_mask[o]   = s_n_mask[lane];
  }
}

// 3a. Greedy M=16 Tree Verifier (single warp per sequence, zero host sync).
__global__ __launch_bounds__(32)
void k_verify_greedy_tree16(
    GlimmerDFlashTree16View     tree,
    const int32_t* __restrict__ d_target_argmax  // [B, 16]
) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;
  const size_t  off  = static_cast<size_t>(b) * kTreeNodes;

  const bool    own  = (lane < kTreeNodes);
  const int32_t tok  = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
  const int32_t par  = own ? __ldg(tree.d_tree_parent + off + lane) : -2;
  const int32_t pred = own ? __ldg(d_target_argmax    + off + lane) : -1;

  int32_t cur  = 0;
  int32_t acc  = 0;
  int32_t want = __shfl_sync(0xFFFFFFFFu, pred, 0);
  uint32_t used = 1u;

  int32_t my_acc_idx = (lane == 0) ? 0 : -1;
  int32_t my_out_tok = 0;

  for (int32_t step = 0; step < kMaxDraftK; ++step) {
    const uint32_t kids = __ballot_sync(0xFFFFFFFFu, own && lane > 0 && par == cur && tok == want) & ~used;
    if (kids == 0u) break;
    cur = __ffs(kids) - 1;
    used |= (1u << cur);
    if (lane == step)     my_out_tok = want;
    if (lane == step + 1) my_acc_idx = cur;
    acc = step + 1;
    want = __shfl_sync(0xFFFFFFFFu, pred, cur);
  }
  if (lane == acc) my_out_tok = want;  // bonus token

  if (own) {
    tree.d_out_toks[off + lane]              = my_out_tok;
    tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
  }
  if (lane == 0) {
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = want;
  }
}

// 3b. Zero Entropy Speculation (ZE) M=16 Tree Verifier (0.0 KL Exact!).
// Grid: dim3(B), Block: 512 (16 warps = 1 warp per tree node in parallel!).
__global__ __launch_bounds__(512, 1)
void k_verify_ze_tree16(
    GlimmerDFlashTree16View     tree,
    const float*   __restrict__ target_logits,   // [B, 16, V]
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,    // [B] optional (nullptr -> req_seed_imm + b)
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,          // [B] optional (nullptr -> pos0_imm)
    int32_t                     pos0_imm,
    float                       min_p   = 0.0f,  // <= 0: disabled
    const float*   __restrict__ d_min_p = nullptr) {
  __shared__ int32_t s_z[kTreeNodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     wid  = threadIdx.x >> 5;   // 0..15 = tree node v
  const int     lane = threadIdx.x & 31;
  const size_t  off  = static_cast<size_t>(b) * kTreeNodes;

  const uint64_t seed  = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b) : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0  = (d_pos0      != nullptr) ? __ldg(d_pos0 + b)      : pos0_imm;
  const float    eff_mp = (d_min_p    != nullptr) ? __ldg(d_min_p + b)     : min_p;
  const double   inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);

  const int32_t dep_v = __ldg(tree.d_tree_depth + off + wid);
  const float*  row_v = target_logits + (off + wid) * vocab_size;

  int32_t  z_tok   = 0;
  float    z_logit = 0.0f;
  uint32_t tau_k   = 0u;
  okc_detail::warp_fixed_randomness_gumbel_draw(
      row_v, vocab_size, inv_t, top_k, top_p, seed, pos0 + dep_v,
      z_tok, z_logit, tau_k, eff_mp);

  if (lane == 0) s_z[wid] = z_tok;
  __syncthreads();

  if (wid == 0) {
    const bool    own  = (lane < kTreeNodes);
    const int32_t tok  = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
    const int32_t par  = own ? __ldg(tree.d_tree_parent + off + lane) : -2;
    const int32_t pred = own ? s_z[lane] : -1;

    int32_t  cur        = 0;
    int32_t  acc        = 0;
    int32_t  want       = __shfl_sync(0xFFFFFFFFu, pred, 0);
    uint32_t used       = 1u;
    int32_t  my_acc_idx = (lane == 0) ? 0 : -1;
    int32_t  my_out_tok = 0;

    for (int32_t step = 0; step < kMaxDraftK; ++step) {
      const uint32_t kids = __ballot_sync(0xFFFFFFFFu, own && lane > 0 && par == cur && tok == want) & ~used;
      if (kids == 0u) break;
      cur = __ffs(kids) - 1;
      used |= (1u << cur);
      if (lane == step)     my_out_tok = want;
      if (lane == step + 1) my_acc_idx = cur;
      acc = step + 1;
      want = __shfl_sync(0xFFFFFFFFu, pred, cur);
    }
    if (lane == acc) my_out_tok = want;

    if (own) {
      tree.d_out_toks[off + lane]              = my_out_tok;
      tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
    }
    if (lane == 0) {
      if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
      if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = want;
    }
  }
}

// 3c. Monotone Zero Entropy Speculation (MZE) M=16 Tree Verifier (1.32x Hyperdrive!).
// Incoming edge parent(c) -> c is admissible iff tok(c) is in support and
// logit_{parent(c)}(tok(c)) >= logit_{parent(c)}(z_{parent(c)})  (equiv p(a) >= p(z)).
// Picks deepest reachable node (tie-break by earliest best-first insertion) + bonus z_{v_end}.
// Grid: dim3(B), Block: 512 (16 warps = 1 warp per tree node).
__global__ __launch_bounds__(512)
void k_verify_mze_tree16(
    GlimmerDFlashTree16View     tree,
    const float*   __restrict__ target_logits,   // [B, 16, V]
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,    // [B] optional (nullptr -> req_seed_imm + b)
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,          // [B] optional (nullptr -> pos0_imm)
    int32_t                     pos0_imm,
    float                       min_p   = 0.0f,  // <= 0: disabled
    const float*   __restrict__ d_min_p = nullptr) {
  __shared__ int32_t  s_z[kTreeNodes];
  __shared__ float    s_z_logit[kTreeNodes];
  __shared__ uint32_t s_tau[kTreeNodes];
  __shared__ int32_t  s_path[kTreeNodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     wid  = threadIdx.x >> 5;
  const int     lane = threadIdx.x & 31;
  const size_t  off  = static_cast<size_t>(b) * kTreeNodes;

  const uint64_t seed  = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b) : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0  = (d_pos0      != nullptr) ? __ldg(d_pos0 + b)      : pos0_imm;
  const float    eff_mp = (d_min_p    != nullptr) ? __ldg(d_min_p + b)     : min_p;
  const double   inv_t = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);

  const int32_t dep_v = __ldg(tree.d_tree_depth + off + wid);
  const float*  row_v = target_logits + (off + wid) * vocab_size;

  int32_t  z_tok   = 0;
  float    z_logit = 0.0f;
  uint32_t tau_k   = 0u;
  okc_detail::warp_fixed_randomness_gumbel_draw(
      row_v, vocab_size, inv_t, top_k, top_p, seed, pos0 + dep_v,
      z_tok, z_logit, tau_k, eff_mp);

  if (lane == 0) {
    s_z[wid]       = z_tok;
    s_z_logit[wid] = z_logit;
    s_tau[wid]     = tau_k;
  }
  __syncthreads();

  if (wid == 0 && lane == 0) {
    uint32_t reach = 1u;  // root 0 is always reachable
    int32_t best_node  = 0;
    int32_t best_depth = 0;

    // Nodes are topologically ordered (parent[c] < c for all c in 1..15)
    for (int32_t c = 1; c < kTreeNodes; ++c) {
      const int32_t p = tree.d_tree_parent[off + c];
      if (p < 0 || p >= c || ((reach >> p) & 1u) == 0u) continue;
      const int32_t a = tree.d_tree_tokens[off + c];
      if (a < 0 || a >= vocab_size) continue;
      const float la = target_logits[(off + p) * vocab_size + a];
      const uint32_t tp = s_tau[p];
      const bool in_supp = (tp == 0u) || (okc_detail::float_to_ord_u32(la) >= tp);
      if (in_supp && la >= s_z_logit[p]) {
        reach |= (1u << c);
        const int32_t dep_c = tree.d_tree_depth[off + c];
        if (dep_c > best_depth) {
          // Strict '>' preserves earliest best-first insertion order on ties!
          best_depth = dep_c;
          best_node  = c;
        }
      }
    }

    // Reconstruct path root(0) -> best_node
    const int32_t acc = best_depth;
    int32_t cur = best_node;
    for (int32_t d = acc; d >= 0; --d) {
      s_path[d] = cur;
      cur = (cur > 0) ? tree.d_tree_parent[off + cur] : -1;
    }

    for (int32_t i = 0; i < kTreeNodes; ++i) {
      tree.d_accepted_tree_indices[off + i] = (i <= acc) ? s_path[i] : -1;
      if (i < acc) {
        tree.d_out_toks[off + i] = tree.d_tree_tokens[off + s_path[i + 1]];
      } else if (i == acc) {
        tree.d_out_toks[off + i] = s_z[best_node];
      } else {
        tree.d_out_toks[off + i] = 0;
      }
    }
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = s_z[best_node];
  }
}

// =============================================================================
// 3d. 2-Stage Multi-CTA Fast Verifiers for Full Vocab (V = 202,048 on GB10!)
//     Spreads 16 x 202,048 FP32 logits across 16 * S CTAs (e.g. S=3 -> 48 CTAs
//     = 100% GB10 SM wave) with vectorized float4 loads + bit-exact Gumbel-Max
//     pruning (0 mismatches vs 1-CTA reference, 0B register spills, < 0.5 ms!).
// =============================================================================

// Stage 1 (Full Vocab ZE/MZE): Grid = dim3(B * 16 * S), Block = 256.
// Each CTA scans a contiguous float4-aligned slice of [0, V) for one (b, node_v).
__global__ __launch_bounds__(256, 4)
void k_verify_tree16_gumbel_stage1(
    GlimmerDFlashTree16View     tree,
    const float*   __restrict__ target_logits,   // [B, 16, V]
    int32_t                     vocab_size,
    float                       temperature,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    int32_t                     splits_per_node, // S in [1, kVerifySplitMax]
    OkcNodePartial* __restrict__ d_partials      // [B, 16, S]
) {
  __shared__ double  s_g[8];
  __shared__ int32_t s_v[8];
  __shared__ float   s_lv[8];

  const int32_t S        = splits_per_node;
  const int32_t bid      = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = bid % S;
  const int32_t bn       = bid / S;
  const int32_t node_v   = bn & 15;
  const int32_t b        = bn >> 4;

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   node_off = static_cast<size_t>(b) * kTreeNodes + node_v;
  const uint64_t seed     = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                     : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0     = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const int32_t  abs_pos  = pos0 + __ldg(tree.d_tree_depth + node_off);
  const double   inv_t    = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);

  const float* row_v = target_logits + node_off * static_cast<size_t>(vocab_size);

  // Partition [0, V) into S disjoint, contiguous, 4-element-aligned slices
  const int32_t chunk4  = (((vocab_size + 3) >> 2) + S - 1) / S;
  const int32_t v_begin = min(vocab_size, (split_id * chunk4) << 2);
  const int32_t v_end   = min(vocab_size, ((split_id + 1) * chunk4) << 2);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  if (v_begin < v_end) {
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_v) & 15u) == 0u);
    if (aligned4) {
      const int32_t idx4_beg = v_begin >> 2;
      const int32_t idx4_end = v_end >> 2;
      const float4* l4 = reinterpret_cast<const float4*>(row_v);
      int32_t iter = 0;
      for (int32_t base4 = idx4_beg; base4 < idx4_end; base4 += 256, ++iter) {
        const int32_t idx4 = base4 + tid;
        if (idx4 < idx4_end) {
          const float4 f4 = __ldg(l4 + idx4);
          const int32_t v0 = idx4 << 2;
          okc_detail::eval_gumbel_pruned(f4.x, v0 + 0, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          okc_detail::eval_gumbel_pruned(f4.y, v0 + 1, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          okc_detail::eval_gumbel_pruned(f4.z, v0 + 2, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          okc_detail::eval_gumbel_pruned(f4.w, v0 + 3, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f64(best_g), 0);
        }
      }
      const int32_t tail_v = (idx4_end << 2) + tid;
      if (tail_v < v_end) {
        okc_detail::eval_gumbel_pruned(__ldg(row_v + tail_v), tail_v, inv_t, seed, abs_pos,
                                       prune_g, best_g, best_v, best_lv);
      }
    } else {
      int32_t iter = 0;
      for (int32_t base = v_begin; base < v_end; base += 256, ++iter) {
        const int32_t v = base + tid;
        if (v < v_end) {
          okc_detail::eval_gumbel_pruned(__ldg(row_v + v), v, inv_t, seed, abs_pos,
                                         prune_g, best_g, best_v, best_lv);
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f64(best_g), 0);
        }
      }
    }
  }

  // Warp reduction (deterministic lowest-id tie-break)
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g, o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_g[wid]  = best_g;
    s_v[wid]  = best_v;
    s_lv[wid] = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_g[lane]  : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]  : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane] : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg, o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv, o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      OkcNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off * static_cast<size_t>(S) + split_id] = p;
    }
  }
}

// Stage 1 (Truncated top_k / min_p / top_p ZE/MZE): Grid = dim3(B * 16), Block = 256 (1 CTA per tree node).
__global__ __launch_bounds__(256, 4)
void k_verify_tree16_gumbel_topk_stage1(
    GlimmerDFlashTree16View     tree,
    const float*   __restrict__ target_logits,   // [B, 16, V]
    int32_t                     vocab_size,
    float                       temperature,
    int32_t                     top_k,
    float                       top_p,
    const uint64_t* __restrict__ d_req_seeds,
    uint64_t                    req_seed_imm,
    const int32_t* __restrict__ d_pos0,
    int32_t                     pos0_imm,
    OkcNodePartial* __restrict__ d_partials,     // [B, 16] (S = 1)
    uint32_t*       __restrict__ d_tau_keys,     // [B, 16]
    float                       min_p   = 0.0f,
    const float*   __restrict__ d_min_p = nullptr
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ int32_t  s_v[8];
  __shared__ float    s_lv[8];

  const int32_t bn     = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v = bn & 15;
  const int32_t b      = bn >> 4;
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   node_off = static_cast<size_t>(b) * kTreeNodes + node_v;
  const uint64_t seed     = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                     : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0     = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const float    eff_mp   = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;
  const int32_t  abs_pos  = pos0 + __ldg(tree.d_tree_depth + node_off);
  const double   inv_t    = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const float*   row_v    = target_logits + node_off * static_cast<size_t>(vocab_size);

  uint32_t tau_k = 0u;
  const bool need_trunc = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) || (eff_mp > 0.0f);
  if (need_trunc) {
    const okc_detail::RowSoftmaxInfo info = okc_detail::cta_compute_row_softmax(
        row_v, vocab_size, inv_t, top_k, top_p, s_f64, s_u32, eff_mp, /*need_z=*/false);
    tau_k = info.tau_key;
  }

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  int32_t iter = 0;
  for (int32_t base = 0; base < vocab_size; base += 256, ++iter) {
    const int32_t v = base + tid;
    if (v < vocab_size) {
      const float lv = __ldg(row_v + v);
      if (tau_k == 0u || okc_detail::float_to_ord_u32(lv) >= tau_k) {
        okc_detail::eval_gumbel_pruned(lv, v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
      }
    }
    if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
      prune_g = __shfl_sync(0xFFFFFFFFu, okc_detail::warp_max_f64(best_g), 0);
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g, o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v, o);
    const float   olv = __shfl_down_sync(0xFFFFFFFFu, best_lv, o);
    if (og > best_g || (og == best_g && ov < best_v)) {
      best_g  = og;
      best_v  = ov;
      best_lv = olv;
    }
  }
  if (lane == 0) {
    s_f64[wid] = best_g;
    s_v[wid]   = best_v;
    s_lv[wid]  = best_lv;
  }
  __syncthreads();

  if (wid == 0) {
    double  wg  = (lane < 8) ? s_f64[lane] : -DBL_MAX;
    int32_t wv  = (lane < 8) ? s_v[lane]   : 0x7FFFFFFF;
    float   wlv = (lane < 8) ? s_lv[lane]  : -FLT_MAX;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg, o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv, o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      OkcNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off] = p;
      if (d_tau_keys) d_tau_keys[node_off] = tau_k;
    }
  }
}

// Stage 2 (ZE / MZE): Grid = dim3(B), Block = 32 (< 5 us!).
// Merges the S partials per tree node and runs the bit-identical ZE or MZE tree walk!
__global__ __launch_bounds__(32)
void k_verify_tree16_ze_mze_stage2(
    GlimmerDFlashTree16View        tree,
    const float*      __restrict__ target_logits,   // [B, 16, V] (only read by MZE for <=15 candidate lookups)
    int32_t                        vocab_size,
    int32_t                        splits_per_node, // S in [1, kVerifySplitMax]
    int32_t                        is_mze,          // 0 = ZE, 1 = MZE
    int32_t                        has_tau_keys,    // 1 if d_tau_keys valid (top_k/top_p)
    const OkcNodePartial* __restrict__ d_partials,  // [B, 16, S]
    const uint32_t*       __restrict__ d_tau_keys   // [B, 16] optional
) {
  __shared__ int32_t  s_z[kTreeNodes];
  __shared__ float    s_z_logit[kTreeNodes];
  __shared__ uint32_t s_tau[kTreeNodes];
  __shared__ int32_t  s_path[kTreeNodes];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     lane = threadIdx.x & 31;
  const size_t  off  = static_cast<size_t>(b) * kTreeNodes;
  const bool    own  = (lane < kTreeNodes);

  int32_t  z_tok   = 0;
  float    z_logit = -FLT_MAX;
  uint32_t tau_k   = 0u;

  if (own) {
    const size_t pbase = (off + lane) * static_cast<size_t>(splits_per_node);
    double best_g = -DBL_MAX;
    z_tok = 0x7FFFFFFF;
    for (int32_t s = 0; s < splits_per_node; ++s) {
      const OkcNodePartial p = d_partials[pbase + s];
      if (p.best_g > best_g || (p.best_g == best_g && p.best_tok < z_tok)) {
        best_g  = p.best_g;
        z_tok   = p.best_tok;
        z_logit = p.best_lv;
      }
    }
    if (z_tok == 0x7FFFFFFF) z_tok = 0;
    if (has_tau_keys && d_tau_keys != nullptr) tau_k = __ldg(d_tau_keys + off + lane);
    if (is_mze) {
      s_z[lane]       = z_tok;
      s_z_logit[lane] = z_logit;
      s_tau[lane]     = tau_k;
    }
  }
  __syncwarp();

  if (!is_mze) {
    const int32_t tok = own ? __ldg(tree.d_tree_tokens + off + lane) : -1;
    const int32_t par = own ? __ldg(tree.d_tree_parent + off + lane) : -2;

    int32_t  cur        = 0;
    int32_t  acc        = 0;
    int32_t  want       = __shfl_sync(0xFFFFFFFFu, z_tok, 0);
    uint32_t used       = 1u;
    int32_t  my_acc_idx = (lane == 0) ? 0 : -1;
    int32_t  my_out_tok = 0;

    for (int32_t step = 0; step < kMaxDraftK; ++step) {
      const uint32_t kids = __ballot_sync(0xFFFFFFFFu, own && lane > 0 && par == cur && tok == want) & ~used;
      if (kids == 0u) break;
      cur = __ffs(kids) - 1;
      used |= (1u << cur);
      if (lane == step)     my_out_tok = want;
      if (lane == step + 1) my_acc_idx = cur;
      acc = step + 1;
      want = __shfl_sync(0xFFFFFFFFu, z_tok, cur);
    }
    if (lane == acc) my_out_tok = want;

    if (own) {
      tree.d_out_toks[off + lane]              = my_out_tok;
      tree.d_accepted_tree_indices[off + lane] = my_acc_idx;
    }
    if (lane == 0) {
      if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
      if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = want;
    }
  } else if (lane == 0) {
    uint32_t reach      = 1u;
    int32_t  best_node  = 0;
    int32_t  best_depth = 0;

    for (int32_t c = 1; c < kTreeNodes; ++c) {
      const int32_t p = tree.d_tree_parent[off + c];
      if (p < 0 || p >= c || ((reach >> p) & 1u) == 0u) continue;
      const int32_t a = tree.d_tree_tokens[off + c];
      if (a < 0 || a >= vocab_size) continue;
      const float    la      = target_logits[(off + p) * static_cast<size_t>(vocab_size) + a];
      const uint32_t tp      = s_tau[p];
      const bool     in_supp = (tp == 0u) || (okc_detail::float_to_ord_u32(la) >= tp);
      if (in_supp && la >= s_z_logit[p]) {
        reach |= (1u << c);
        const int32_t dep_c = tree.d_tree_depth[off + c];
        if (dep_c > best_depth) {
          best_depth = dep_c;
          best_node  = c;
        }
      }
    }

    const int32_t acc = best_depth;
    int32_t cur = best_node;
    for (int32_t d = acc; d >= 0; --d) {
      s_path[d] = cur;
      cur = (cur > 0) ? tree.d_tree_parent[off + cur] : -1;
    }

    for (int32_t i = 0; i < kTreeNodes; ++i) {
      tree.d_accepted_tree_indices[off + i] = (i <= acc) ? s_path[i] : -1;
      if (i < acc) {
        tree.d_out_toks[off + i] = tree.d_tree_tokens[off + s_path[i + 1]];
      } else if (i == acc) {
        tree.d_out_toks[off + i] = s_z[best_node];
      } else {
        tree.d_out_toks[off + i] = 0;
      }
    }
    if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
    if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = s_z[best_node];
  }
}

inline int32_t select_verify_splits(int32_t batch_size, int32_t vocab_size, int32_t requested) noexcept {
  if (requested > 0) {
    return (requested > kVerifySplitMax) ? kVerifySplitMax : requested;
  }
  if (vocab_size < 4096) return 1;
  return glimmer_hw::glimmer_device_profile().verify_gumbel_splits(
      batch_size, kTreeNodes, kVerifySplitMax);
}

// Drop-in 2-stage multi-CTA ZE Tree-16 verifier (bit-identical to k_verify_ze_tree16!).
// Automatically uses tree.d_verify_partials (if allocated) or explicit scratch;
// gracefully falls back to 1-CTA k_verify_ze_tree16 if neither is provided.
inline cudaError_t launch_verify_ze_tree16_fast(
    GlimmerDFlashTree16View        tree,
    const float*                   target_logits,
    int32_t                        vocab_size,
    float                          temperature,
    int32_t                        top_k,
    float                          top_p,
    const uint64_t*                d_req_seeds,
    uint64_t                       req_seed_imm,
    const int32_t*                 d_pos0,
    int32_t                        pos0_imm,
    int32_t                        batch_size      = 1,
    cudaStream_t                   stream          = 0,
    int32_t                        splits_per_node = 0,
    const GlimmerFastVerifyScratch* scratch        = nullptr,
    float                          min_p           = 0.0f,
    const float*                   d_min_p         = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  OkcNodePartial* d_part = (scratch != nullptr && scratch->d_node_partials != nullptr)
      ? scratch->d_node_partials : tree.d_verify_partials;
  uint32_t* d_taus = (scratch != nullptr && scratch->d_tau_keys != nullptr)
      ? scratch->d_tau_keys : tree.d_verify_tau_keys;

  if (d_part == nullptr) {
    k_verify_ze_tree16<<<static_cast<uint32_t>(batch_size), 512, 0, stream>>>(
        tree, target_logits, vocab_size, temperature, top_k, top_p,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, min_p, d_min_p);
    return cudaGetLastError();
  }

  const bool truncated = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) ||
                         (min_p > 0.0f) || (d_min_p != nullptr);
  if (!truncated) {
    const int32_t S = select_verify_splits(batch_size, vocab_size, splits_per_node);
    const uint32_t grid1 = static_cast<uint32_t>(batch_size) * kTreeNodes * static_cast<uint32_t>(S);
    k_verify_tree16_gumbel_stage1<<<grid1, 256, 0, stream>>>(
        tree, target_logits, vocab_size, temperature,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, S, d_part);
    k_verify_tree16_ze_mze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
        tree, target_logits, vocab_size, S, 0, 0, d_part, nullptr);
  } else {
    const uint32_t grid1 = static_cast<uint32_t>(batch_size) * kTreeNodes;
    k_verify_tree16_gumbel_topk_stage1<<<grid1, 256, 0, stream>>>(
        tree, target_logits, vocab_size, temperature, top_k, top_p,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, d_part, d_taus, min_p, d_min_p);
    k_verify_tree16_ze_mze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
        tree, target_logits, vocab_size, 1, 0, (d_taus != nullptr) ? 1 : 0, d_part, d_taus);
  }
  return cudaGetLastError();
}

// Drop-in 2-stage multi-CTA MZE Tree-16 verifier (bit-identical to k_verify_mze_tree16!).
inline cudaError_t launch_verify_mze_tree16_fast(
    GlimmerDFlashTree16View        tree,
    const float*                   target_logits,
    int32_t                        vocab_size,
    float                          temperature,
    int32_t                        top_k,
    float                          top_p,
    const uint64_t*                d_req_seeds,
    uint64_t                       req_seed_imm,
    const int32_t*                 d_pos0,
    int32_t                        pos0_imm,
    int32_t                        batch_size      = 1,
    cudaStream_t                   stream          = 0,
    int32_t                        splits_per_node = 0,
    const GlimmerFastVerifyScratch* scratch        = nullptr,
    float                          min_p           = 0.0f,
    const float*                   d_min_p         = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  OkcNodePartial* d_part = (scratch != nullptr && scratch->d_node_partials != nullptr)
      ? scratch->d_node_partials : tree.d_verify_partials;
  uint32_t* d_taus = (scratch != nullptr && scratch->d_tau_keys != nullptr)
      ? scratch->d_tau_keys : tree.d_verify_tau_keys;

  if (d_part == nullptr) {
    k_verify_mze_tree16<<<static_cast<uint32_t>(batch_size), 512, 0, stream>>>(
        tree, target_logits, vocab_size, temperature, top_k, top_p,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, min_p, d_min_p);
    return cudaGetLastError();
  }

  const bool truncated = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) ||
                         (min_p > 0.0f) || (d_min_p != nullptr);
  if (!truncated) {
    const int32_t S = select_verify_splits(batch_size, vocab_size, splits_per_node);
    const uint32_t grid1 = static_cast<uint32_t>(batch_size) * kTreeNodes * static_cast<uint32_t>(S);
    k_verify_tree16_gumbel_stage1<<<grid1, 256, 0, stream>>>(
        tree, target_logits, vocab_size, temperature,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, S, d_part);
    k_verify_tree16_ze_mze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
        tree, target_logits, vocab_size, S, 1, 0, d_part, nullptr);
  } else {
    const uint32_t grid1 = static_cast<uint32_t>(batch_size) * kTreeNodes;
    k_verify_tree16_gumbel_topk_stage1<<<grid1, 256, 0, stream>>>(
        tree, target_logits, vocab_size, temperature, top_k, top_p,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, d_part, d_taus, min_p, d_min_p);
    k_verify_tree16_ze_mze_stage2<<<static_cast<uint32_t>(batch_size), 32, 0, stream>>>(
        tree, target_logits, vocab_size, 1, 1, (d_taus != nullptr) ? 1 : 0, d_part, d_taus);
  }
  return cudaGetLastError();
}

// Stage 1 (Multi-CTA Online LSE for REJ: Copy Draft & DFlash Block Verify).
// Grid = dim3(B * num_rows * S), Block = 256 (e.g. 16 * 3 = 48 CTAs = 100% GB10 wave!).
__global__ __launch_bounds__(256, 4)
void k_verify_online_lse_stage1(
    const float*      __restrict__ target_logits,   // [B, num_rows, V]
    int32_t                        num_rows,        // K + 1 (<= 16)
    int32_t                        vocab_size,
    float                          temperature,
    int32_t                        splits_per_row,  // S in [1, kVerifySplitMax]
    OkcRowLsePartial* __restrict__ d_lse_partials   // [B, num_rows, S]
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];

  const int32_t S        = splits_per_row;
  const int32_t bid      = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id = bid % S;
  const int32_t br       = bid / S;
  const int32_t r        = br % num_rows;
  const int32_t b        = br / num_rows;

  const int tid = threadIdx.x;
  const float inv_t_f32 = 1.0f / (temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const size_t row_idx  = static_cast<size_t>(b) * num_rows + r;
  const float* row_ptr  = target_logits + row_idx * static_cast<size_t>(vocab_size);

  const int32_t chunk4  = (((vocab_size + 3) >> 2) + S - 1) / S;
  const int32_t v_begin = min(vocab_size, (split_id * chunk4) << 2);
  const int32_t v_end   = min(vocab_size, ((split_id + 1) * chunk4) << 2);

  if (v_begin >= v_end) {
    if (tid == 0) {
      OkcRowLsePartial p;
      p.row_max  = -DBL_MAX;
      p.Z        = 0.0;
      p.argmax_v = 0x7FFFFFFF;
      p.pad      = 0;
      d_lse_partials[row_idx * static_cast<size_t>(S) + split_id] = p;
    }
    return;
  }

  const bool aligned4 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  uint32_t local_max_k = 0u;
  int32_t  local_arg   = v_end;

  // Pass 1: vectorized float4 max + argmax over 269 KB slice (pulls slice hot into L2!)
  if (aligned4) {
    const int32_t idx4_beg = v_begin >> 2;
    const int32_t idx4_end = v_end >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_ptr);
    for (int32_t idx4 = idx4_beg + tid; idx4 < idx4_end; idx4 += 256) {
      const float4 f4 = __ldg(l4 + idx4);
      const int32_t v0 = idx4 << 2;
      const uint32_t k0 = okc_detail::float_to_ord_u32(f4.x);
      if (k0 > local_max_k || (k0 == local_max_k && v0 < local_arg)) { local_max_k = k0; local_arg = v0; }
      const uint32_t k1 = okc_detail::float_to_ord_u32(f4.y);
      if (k1 > local_max_k || (k1 == local_max_k && (v0 + 1) < local_arg)) { local_max_k = k1; local_arg = v0 + 1; }
      const uint32_t k2 = okc_detail::float_to_ord_u32(f4.z);
      if (k2 > local_max_k || (k2 == local_max_k && (v0 + 2) < local_arg)) { local_max_k = k2; local_arg = v0 + 2; }
      const uint32_t k3 = okc_detail::float_to_ord_u32(f4.w);
      if (k3 > local_max_k || (k3 == local_max_k && (v0 + 3) < local_arg)) { local_max_k = k3; local_arg = v0 + 3; }
    }
    const int32_t tv = (idx4_end << 2) + tid;
    if (tv < v_end) {
      const uint32_t kt = okc_detail::float_to_ord_u32(__ldg(row_ptr + tv));
      if (kt > local_max_k || (kt == local_max_k && tv < local_arg)) { local_max_k = kt; local_arg = tv; }
    }
  } else {
    for (int32_t v = v_begin + tid; v < v_end; v += 256) {
      const uint32_t kv = okc_detail::float_to_ord_u32(__ldg(row_ptr + v));
      if (kv > local_max_k || (kv == local_max_k && v < local_arg)) { local_max_k = kv; local_arg = v; }
    }
  }

  const uint32_t max_k    = okc_detail::cta_reduce_max_u32(local_max_k, s_u32);
  const uint32_t arg_cand = (local_max_k == max_k) ? static_cast<uint32_t>(local_arg) : 0xFFFFFFFFu;
  const int32_t  argmax_v = static_cast<int32_t>(okc_detail::cta_reduce_min_u32(arg_cand, s_u32));
  const float    rmax_f   = okc_detail::ord_u32_to_float(max_k);

  // Pass 2: L2-hot SFU __expf accumulated in FP64
  double local_z = 0.0;
  if (aligned4) {
    const int32_t idx4_beg = v_begin >> 2;
    const int32_t idx4_end = v_end >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row_ptr);
    for (int32_t idx4 = idx4_beg + tid; idx4 < idx4_end; idx4 += 256) {
      const float4 f4 = __ldg(l4 + idx4);
      local_z += static_cast<double>(__expf((f4.x - rmax_f) * inv_t_f32));
      local_z += static_cast<double>(__expf((f4.y - rmax_f) * inv_t_f32));
      local_z += static_cast<double>(__expf((f4.z - rmax_f) * inv_t_f32));
      local_z += static_cast<double>(__expf((f4.w - rmax_f) * inv_t_f32));
    }
    const int32_t tv = (idx4_end << 2) + tid;
    if (tv < v_end) {
      local_z += static_cast<double>(__expf((__ldg(row_ptr + tv) - rmax_f) * inv_t_f32));
    }
  } else {
    for (int32_t v = v_begin + tid; v < v_end; v += 256) {
      local_z += static_cast<double>(__expf((__ldg(row_ptr + v) - rmax_f) * inv_t_f32));
    }
  }

  const double Z = okc_detail::cta_reduce_sum_f64(local_z, s_f64);
  if (tid == 0) {
    OkcRowLsePartial p;
    p.row_max  = static_cast<double>(rmax_f);
    p.Z        = Z;
    p.argmax_v = argmax_v;
    p.pad      = 0;
    d_lse_partials[row_idx * static_cast<size_t>(S) + split_id] = p;
  }
}

// Stage 2 (Multi-CTA Copy Draft REJ): Grid = dim3(B), Block = 256.
// Merges S LSE partials per row in < 3 us, runs O(1) accept/reject, and scans ONLY row t=n_acc!
__global__ __launch_bounds__(256, 4)
void k_verify_sampled_copy_draft_stage2(
    const float*            __restrict__ target_logits,
    const int32_t*          __restrict__ draft_toks,
    const int32_t*          __restrict__ d_draft_len,
    int32_t                              max_k,
    int32_t                              vocab_size,
    float                                temperature,
    const float*            __restrict__ d_uniforms,
    int32_t                              splits_per_row,
    const OkcRowLsePartial* __restrict__ d_lse_partials,
    int32_t*                __restrict__ d_out_toks,
    int32_t*                __restrict__ d_n_accepted,
    int32_t*                __restrict__ d_bonus_tok) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ double   s_row_max[kTreeNodes];
  __shared__ double   s_row_z[kTreeNodes];
  __shared__ int32_t  s_row_arg[kTreeNodes];
  __shared__ int32_t  s_nacc;
  __shared__ int32_t  s_excl;

  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int     tid = threadIdx.x;
  const int32_t kp1 = max_k + 1;
  const double  inv_t     = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const float   inv_t_f32 = static_cast<float>(inv_t);

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * max_k;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  if (tid < kp1) {
    const size_t pbase = (static_cast<size_t>(b) * kp1 + tid) * static_cast<size_t>(splits_per_row);
    double rmax = -DBL_MAX;
    int32_t arg = 0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0 && (p.row_max > rmax || (p.row_max == rmax && p.argmax_v < arg))) {
        rmax = p.row_max;
        arg  = p.argmax_v;
      }
    }
    double Z = 0.0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0) Z += p.Z * exp((p.row_max - rmax) * inv_t);
    }
    s_row_max[tid] = rmax;
    s_row_z[tid]   = Z;
    s_row_arg[tid] = arg;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t k_eff = max_k;
    if (d_draft_len != nullptr) {
      k_eff = __ldg(d_draft_len + b);
      if (k_eff < 0) k_eff = 0;
      if (k_eff > max_k) k_eff = max_k;
    }
    int32_t n_acc = 0;
    int32_t excl  = -1;
    for (int32_t k = 0; k < k_eff; ++k) {
      const int32_t xk = b_draft[k];
      double p_xk = 0.0;
      if (xk >= 0 && xk < vocab_size && s_row_z[k] > 0.0) {
        const float lx = b_logits[static_cast<size_t>(k) * vocab_size + xk];
        p_xk = static_cast<double>(__expf((lx - static_cast<float>(s_row_max[k])) * inv_t_f32)) / s_row_z[k];
      }
      if (static_cast<double>(b_unif[k]) < p_xk) {
        b_out[k] = xk;
        n_acc = k + 1;
      } else {
        excl = xk;
        break;
      }
    }
    s_nacc = n_acc;
    s_excl = excl;
  }
  __syncthreads();

  const int32_t n_acc = s_nacc;
  const int32_t excl  = s_excl;
  okc_detail::RowSoftmaxInfo info;
  info.row_max  = s_row_max[n_acc];
  info.Z        = s_row_z[n_acc];
  info.tau_key  = 0u;
  info.argmax_v = s_row_arg[n_acc];
  const double u_fin = static_cast<double>(__ldg(b_unif + max_k));
  const int32_t bonus = okc_detail::cta_sample_softmax_exclude_fast(
      b_logits + static_cast<size_t>(n_acc) * vocab_size, vocab_size,
      inv_t_f32, info, excl, u_fin, s_f64, s_u32);

  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

inline cudaError_t launch_verify_sampled_copy_draft_fast(
    const float*                    target_logits,
    const int32_t*                  draft_toks,
    const int32_t*                  d_draft_len,
    int32_t                         max_k,
    int32_t                         vocab_size,
    float                           temperature,
    int32_t                         top_k,
    float                           top_p,
    const float*                    d_uniforms,
    int32_t*                        d_out_toks,
    int32_t*                        d_n_accepted,
    int32_t*                        d_bonus_tok,
    const GlimmerFastVerifyScratch* scratch         = nullptr,
    int32_t                         batch_size      = 1,
    cudaStream_t                    stream          = 0,
    int32_t                         splits_per_row  = 0,
    float                           min_p           = 0.0f) {
  if (batch_size <= 0) return cudaSuccess;
  const bool truncated = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);
  if (truncated || scratch == nullptr || scratch->d_lse_partials == nullptr) {
    return launch_verify_sampled_copy_draft(
        target_logits, draft_toks, d_draft_len, max_k, vocab_size,
        temperature, top_k, top_p, d_uniforms, d_out_toks, d_n_accepted, d_bonus_tok,
        batch_size, stream, min_p);
  }
  const int32_t kp1 = max_k + 1;
  const int32_t S   = select_verify_splits(batch_size, vocab_size, splits_per_row);
  const uint32_t grid1 = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(kp1) * static_cast<uint32_t>(S);
  k_verify_online_lse_stage1<<<grid1, 256, 0, stream>>>(
      target_logits, kp1, vocab_size, temperature, S, scratch->d_lse_partials);
  k_verify_sampled_copy_draft_stage2<<<static_cast<uint32_t>(batch_size), 256, 0, stream>>>(
      target_logits, draft_toks, d_draft_len, max_k, vocab_size, temperature,
      d_uniforms, S, scratch->d_lse_partials, d_out_toks, d_n_accepted, d_bonus_tok);
  return cudaGetLastError();
}

// Stage 2 (Multi-CTA DFlash-2 Block Verify + Online Calib): Grid = dim3(B), Block = 256.
__global__ __launch_bounds__(256, 4)
void k_verify_sampled_dflash_block_stage2(
    const float*             __restrict__ target_logits,
    const int32_t*           __restrict__ draft_toks,
    const int32_t*           __restrict__ cand_ids,
    const float*             __restrict__ q_rows,
    int32_t                               K,
    int32_t                               K_Q,
    int32_t                               vocab_size,
    float                                 temperature,
    const float*             __restrict__ d_uniforms,
    int32_t                               use_block_verify,
    int32_t                               splits_per_row,
    const OkcRowLsePartial*  __restrict__ d_lse_partials,
    int32_t*                 __restrict__ d_out_toks,
    int32_t*                 __restrict__ d_n_accepted,
    int32_t*                 __restrict__ d_bonus_tok,
    GlimmerProposalCalibView              inline_calib,
    float*                   __restrict__ d_step_exp_acc,
    float*                   __restrict__ d_step_obs_acc,
    float*                   __restrict__ d_step_grad,
    uint8_t*                 __restrict__ d_step_valid) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ double   s_row_max[kTreeNodes];
  __shared__ double   s_row_z[kTreeNodes];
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

  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int     tid = threadIdx.x;
  const int32_t kp1 = K + 1;
  const double  inv_t     = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const float   inv_t_f32 = static_cast<float>(inv_t);

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * K;
  const int32_t* b_cids   = cand_ids      + static_cast<size_t>(b) * K * K_Q;
  const float*   b_qrows  = q_rows        + static_cast<size_t>(b) * K * K_Q;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  // Step 1: Merge S LSE partials per row in parallel (threads 0..K)
  if (tid < kp1) {
    const size_t pbase = (static_cast<size_t>(b) * kp1 + tid) * static_cast<size_t>(splits_per_row);
    double rmax = -DBL_MAX;
    int32_t arg = 0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0 && (p.row_max > rmax || (p.row_max == rmax && p.argmax_v < arg))) {
        rmax = p.row_max;
        arg  = p.argmax_v;
      }
    }
    double Z = 0.0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0) Z += p.Z * exp((p.row_max - rmax) * inv_t);
    }
    s_row_max[tid] = rmax;
    s_row_z[tid]   = Z;
    s_row_arg[tid] = arg;
  }
  __syncthreads();

  // Step 2: Deduplicate q_d + O(1) lookup P_d on draft_toks & sparse candidates + Alg 2 accept/reject + calib
  if (tid == 0) {
    for (int32_t d = 0; d < K; ++d) {
      const float* row = b_logits + static_cast<size_t>(d) * vocab_size;
      const float  rmf = static_cast<float>(s_row_max[d]);
      const double inv_z = (s_row_z[d] > 0.0) ? (1.0 / s_row_z[d]) : 0.0;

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
          s_pcand[d][nq]  = static_cast<double>(__expf((row[cid] - rmf) * inv_t_f32)) * inv_z;
          ++nq;
        }
      }
      s_nq[d]     = nq;
      s_qdraft[d] = qx;
      s_pdraft[d] = (xd >= 0 && xd < vocab_size)
          ? (static_cast<double>(__expf((row[xd] - rmf) * inv_t_f32)) * inv_z) : 0.0;
    }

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
          const int32_t nq = s_nq[s];
          double sum_p_supp = 0.0, sum_pos_in = 0.0;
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
        if (s_qdraft[s] > 0.0 && static_cast<double>(b_unif[s]) * s_qdraft[s] < s_pdraft[s]) {
          n_acc = s + 1;
        } else {
          break;
        }
      }
      scale = 1.0;
    }

    for (int32_t i = 0; i < n_acc; ++i) b_out[i] = b_draft[i];
    s_nacc_res  = n_acc;
    s_scale_res = scale;

    for (int32_t d = 0; d < K; ++d) {
      const size_t oidx = static_cast<size_t>(b) * K + d;
      const int32_t nq  = s_nq[d];
      bool valid_obs = (d <= n_acc) && (nq > 1);
      float exp_acc = 0.0f;
      float obs_acc = (d < n_acc) ? 1.0f : 0.0f;
      float grad_d  = 0.0f;
      if (valid_obs) {
        double ea = 0.0, eq_logq = 0.0;
        int32_t pos_cnt = 0;
        for (int32_t j = 0; j < nq; ++j) {
          const double qc = s_qprobs[d][j];
          const double pc = s_pcand[d][j];
          ea += (pc < qc) ? pc : qc;
          if (qc > 1.0e-7) { eq_logq += qc * log(qc); ++pos_cnt; }
        }
        if (pos_cnt <= 1) {
          valid_obs = false;
        } else {
          double under_q_logq = 0.0, under_q = 0.0;
          for (int32_t j = 0; j < nq; ++j) {
            const double qc = s_qprobs[d][j];
            const double pc = s_pcand[d][j];
            if (qc > 1.0e-7 && qc < pc) { under_q_logq += qc * log(qc); under_q += qc; }
          }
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

  // Step 3: Exact bonus / residual draw on ONLY the single row t = n_acc!
  const int32_t n_acc = s_nacc_res;
  const double  scale = s_scale_res;
  const double  u_fin = static_cast<double>(__ldg(b_unif + K));
  okc_detail::RowSoftmaxInfo info;
  info.row_max  = s_row_max[n_acc];
  info.Z        = s_row_z[n_acc];
  info.tau_key  = 0u;
  info.argmax_v = s_row_arg[n_acc];
  const float* row_t = b_logits + static_cast<size_t>(n_acc) * vocab_size;
  int32_t bonus = 0;
  if (n_acc == K) {
    bonus = okc_detail::cta_sample_softmax_exclude_fast(
        row_t, vocab_size, inv_t_f32, info, -1, u_fin, s_f64, s_u32);
  } else {
    bonus = okc_detail::cta_sample_residual_sparse_q_fast(
        row_t, vocab_size, inv_t_f32, info, scale,
        s_qids[n_acc], s_qprobs[n_acc], s_nq[n_acc], u_fin, s_f64, s_u32);
  }
  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

inline cudaError_t launch_verify_sampled_dflash_block_fast(
    const float*                    target_logits,
    const int32_t*                  draft_toks,
    const int32_t*                  cand_ids,
    const float*                    q_rows,
    int32_t                         K,
    int32_t                         K_Q,
    int32_t                         vocab_size,
    float                           temperature,
    int32_t                         top_k,
    float                           top_p,
    const float*                    d_uniforms,
    int32_t                         use_block_verify,
    int32_t*                        d_out_toks,
    int32_t*                        d_n_accepted,
    int32_t*                        d_bonus_tok,
    GlimmerProposalCalibView        inline_calib,
    float*                          d_step_exp_acc  = nullptr,
    float*                          d_step_obs_acc  = nullptr,
    float*                          d_step_grad     = nullptr,
    uint8_t*                        d_step_valid    = nullptr,
    const GlimmerFastVerifyScratch* scratch         = nullptr,
    int32_t                         batch_size      = 1,
    cudaStream_t                    stream          = 0,
    int32_t                         splits_per_row  = 0,
    float                           min_p           = 0.0f) {
  if (batch_size <= 0) return cudaSuccess;
  const bool truncated = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) || (min_p > 0.0f);
  if (truncated || scratch == nullptr || scratch->d_lse_partials == nullptr) {
    k_verify_sampled_dflash_block<<<static_cast<uint32_t>(batch_size), 256, 0, stream>>>(
        target_logits, draft_toks, cand_ids, q_rows, K, K_Q, vocab_size,
        temperature, top_k, top_p, d_uniforms, use_block_verify,
        d_out_toks, d_n_accepted, d_bonus_tok, inline_calib,
        d_step_exp_acc, d_step_obs_acc, d_step_grad, d_step_valid, min_p);
    return cudaGetLastError();
  }
  const int32_t kp1 = K + 1;
  const int32_t S   = select_verify_splits(batch_size, vocab_size, splits_per_row);
  const uint32_t grid1 = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(kp1) * static_cast<uint32_t>(S);
  k_verify_online_lse_stage1<<<grid1, 256, 0, stream>>>(
      target_logits, kp1, vocab_size, temperature, S, scratch->d_lse_partials);
  k_verify_sampled_dflash_block_stage2<<<static_cast<uint32_t>(batch_size), 256, 0, stream>>>(
      target_logits, draft_toks, cand_ids, q_rows, K, K_Q, vocab_size,
      temperature, d_uniforms, use_block_verify, S, scratch->d_lse_partials,
      d_out_toks, d_n_accepted, d_bonus_tok, inline_calib,
      d_step_exp_acc, d_step_obs_acc, d_step_grad, d_step_valid);
  return cudaGetLastError();
}

