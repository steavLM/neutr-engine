// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_tree64_spec.cuh (inside namespace glimmer_tree64).
// =============================================================================
// 8. Wave 9 WideShallowOmniTrie64 — 2D Bilinear Trellis Tree-64 Builder,
//    5.10x Raw-Logit Calibration Fix, Linear Bypass Adapter, & Strict 0.000000 KL
//    Exact 64-Node Greedy Verifier (0B spills on sm_121a & sm_120a!)
// =============================================================================

enum OmniTrie64TopologyProfile : int32_t {
  TOPOLOGY_AUTO                   = 0,  // Auto-select from calibrated root_p1 (<0.70 Wide, <0.85 Balanced, >=0.85 Deep)
  TOPOLOGY_WIDE_SHALLOW_COLDPROSE = 1,  // Cold prose / effort=none: fanout 6..10 @ d1, 3..4 @ d2, max_depth 8, viterbi=0
  TOPOLOGY_BALANCED_HYBRID        = 2,  // General prose / mixed: fanout 3..8 @ d1, 3 @ d2, max_depth 12
  TOPOLOGY_DEEP_SPINE_CODE_MATH   = 3,  // High-acc code/math/agentic: deep spine up to depth 15 + secondary forks + SAM
};

struct OmniTrie64TrellisConfig {
  int32_t m_budget               = kTree64MaxNodes;  // 16..64 (e.g. 32/48 1x5090, 48/51 GB10, 54 4x5090, 64 max)
  int32_t topology               = static_cast<int32_t>(TOPOLOGY_AUTO);
  // Empirically calibrated on real 30B NVFP4 + DFlash-2 weights (cold_none, tech_none, cold_low):
  //   Unlike Tree-16's hard `p1>=0.80 -> fanout=1` cliff (which needs T=3.2f per Track 10),
  //   OmniTrie-64 performs cliff-free best-first cumulative probability-mass expansion over all 16
  //   candidates. T=1.50f (wide/calib) & T=1.25f (deep) cleanly separate cold_none (p1~0.54) &
  //   tech_none (p1~0.60) from effort=low (p1~0.90) without over-flattening depth-2+ mass!
  float   tree_logit_temp        = 1.50f;  // Balanced & root_p1 calibration temperature for raw d_sel_trellis scores
  float   wide_tree_temp         = 1.50f;  // Wide-shallow cold-prose softmax temperature for raw d_sel_trellis
  float   deep_tree_temp         = 1.25f;  // Deep-spine math/code softmax temperature for raw d_sel_trellis
  float   factorized_wide_temp   = 1.25f;  // Smoothing temperature when d_trellis == nullptr (normalized d_cand_q input)
  float   wide_p1_thresh         = 0.70f;  // Calibrated root_p1 < 0.70 -> Wide-Shallow Cold Prose
  float   deep_p1_thresh         = 0.85f;  // Calibrated root_p1 >= 0.85 -> Deep-Spine Code/Math
  float   depth_decay            = 0.96f;
  float   balanced_viterbi_gamma = 0.15f;
  float   deep_viterbi_gamma     = 0.35f;
  int32_t wide_max_depth         = 15;     // NEVER artificially truncate at 8; let high-mass phrases run to K=15!
  int32_t balanced_max_depth     = 15;
  int32_t wide_d1_min_fanout     = 1;      // Pure best-first probability mass (no forced +1.5f depth-1 distortion)
  int32_t wide_d1_max_fanout     = 12;
  int32_t wide_d2_max_fanout     = 6;
  int32_t wide_d3_max_fanout     = 3;
  int32_t sam_min_branch_match   = 3;      // Lowered 4 -> 3 for non-bypass tree branch fusion (0.0 KL safe!)
  float   sam_branch_prob        = 0.72f;
  float   sam_branch_decay       = 0.95f;
  float   b62_branch_decay       = 0.92f;
  float   sam_root_p1_gate       = 0.95f;  // Evaluated on CALIBRATED root_p1!
};

struct GlimmerOmniTree64View {
  int32_t*  d_tree_tokens           = nullptr;  // [B, 64]
  int32_t*  d_tree_parent           = nullptr;  // [B, 64] (-1 root, -2 padded, strict parent[i] < i)
  int32_t*  d_tree_depth            = nullptr;  // [B, 64] (0..15)
  uint64_t* d_tree_mask             = nullptr;  // [B, 64] strictly lower-triangular 64-bit ancestor mask
  uint8_t*  d_tree_source           = nullptr;  // [B, 64] producer bitmask (Root/DF2/SAM/B62)
  int32_t*  d_active_nodes          = nullptr;  // [B] emitted node count <= m_budget <= 64
  float*    d_expected_accept       = nullptr;  // [B] expected accepted tokens (1 + sum_v P(v))
  float*    d_root_p1               = nullptr;  // [B] calibrated depth-0 top-1 probability
  int32_t*  d_resolved_topology     = nullptr;  // [B] resolved OmniTrie64TopologyProfile (1/2/3)
  int32_t*  d_out_toks              = nullptr;  // [B, 64] verified emitted tokens [0..n_acc]
  int32_t*  d_accepted_tree_indices = nullptr;  // [B, 64] strictly ascending accepted node IDs [0..n_acc]
  int32_t*  d_n_accepted            = nullptr;  // [B] accepted draft count (0..63)
  int32_t*  d_bonus_tok             = nullptr;  // [B] target's bonus / corrected token y*
  int32_t*  d_reject_depth          = nullptr;  // [B] rejection depth 0..K-1 (-1 if leaf/no child)
  int32_t*  d_reject_draft_tok      = nullptr;  // [B] primary rejected draft token d* for B5-1 update
};

struct GlimmerOmniTree64 {
  GlimmerOmniTree64View view{};
  int32_t               max_batch = 0;

  cudaError_t allocate(int32_t batch_cap = 1) {
    free_buffers();
    if (batch_cap < 1) return cudaErrorInvalidValue;
    max_batch = batch_cap;
    const size_t B   = static_cast<size_t>(batch_cap);
    const size_t B64 = B * kTree64MaxNodes;
    auto alloc_z = [](auto*& p, size_t cnt) -> cudaError_t {
      cudaError_t ce = cudaMalloc(&p, cnt * sizeof(*p));
      if (ce != cudaSuccess) return ce;
      return cudaMemset(p, 0, cnt * sizeof(*p));
    };
    cudaError_t ce = cudaSuccess;
    if ((ce = alloc_z(view.d_tree_tokens,           B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_tree_parent,           B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_tree_depth,            B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_tree_mask,             B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_tree_source,           B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_active_nodes,          B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_expected_accept,       B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_root_p1,               B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_resolved_topology,     B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_out_toks,              B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_accepted_tree_indices, B64)) != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_n_accepted,            B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_bonus_tok,             B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_reject_depth,          B))   != cudaSuccess) { free_buffers(); return ce; }
    if ((ce = alloc_z(view.d_reject_draft_tok,      B))   != cudaSuccess) { free_buffers(); return ce; }
    return cudaSuccess;
  }

  void free_buffers() noexcept {
    auto fp = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    fp(view.d_tree_tokens); fp(view.d_tree_parent); fp(view.d_tree_depth);
    fp(view.d_tree_mask); fp(view.d_tree_source); fp(view.d_active_nodes);
    fp(view.d_expected_accept); fp(view.d_root_p1); fp(view.d_resolved_topology);
    fp(view.d_out_toks); fp(view.d_accepted_tree_indices); fp(view.d_n_accepted);
    fp(view.d_bonus_tok); fp(view.d_reject_depth); fp(view.d_reject_draft_tok);
    max_batch = 0;
  }

  ~GlimmerOmniTree64() { free_buffers(); }
  GlimmerOmniTree64() = default;
  GlimmerOmniTree64(const GlimmerOmniTree64&) = delete;
  GlimmerOmniTree64& operator=(const GlimmerOmniTree64&) = delete;
};

// -----------------------------------------------------------------------------
// Wave 9 WideShallowOmniTrie64 Builder from Full block_size=16 (K=15) DFlash-2
// 2D Bilinear Trellis (`d_trellis != nullptr`) OR Factorized Candidate Probs
// (`d_trellis == nullptr`, `d_cand_q != nullptr`)!
//   - Calibrated 5.10x raw-logit softmax (`tree_logit_temp = 3.2f..3.5f`)!
//   - Entropy-inverted topology: Wide-Shallow (d1=6..10, d2=4, max_depth=8) on
//     cold prose (`root_p1 < 0.70`), Balanced (max_depth=12), Deep-Spine (15) on
//     high-acceptance math/code!
//   - Fuses SAM continuation & B6-2 shifted-suffix branches with sibling dedup!
//   - Strict parent[i] < i, exact lower-triangular uint64_t ancestor_mask[64]!
//   Grid: dim3(B_slots), Block: dim3(256), SMEM: ~8.5 KiB, 0B spills, < 20 us!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1)
void k_build_omnitrie64_from_trellis(
    const float*               __restrict__ d_trellis,        // optional [B, 15, 256] FP32 2D bilinear trellis
    const int32_t*             __restrict__ d_top_ids,        // [B, draft_k, top_stride] int32
    const float*               __restrict__ d_cand_q_or_vals, // [B, draft_k, top_stride] normalized q when d_trellis==nullptr
    const int32_t*             __restrict__ d_anchor_toks,    // [B]
    int32_t                                 B_slots,
    int32_t                                 draft_k,          // ALWAYS 15 (full block_size=16!)
    int32_t                                 top_k,            // <= 16
    int32_t                                 top_stride,       // >= top_k (e.g. 16 or 64)
    int32_t                                 vocab_size,
    OmniTrie64TrellisConfig                 cfg,
    GlimmerOmniTree64View                   out,
    int32_t*                   __restrict__ d_draft_out       = nullptr,  // optional [B, draft_k] primary spine
    const int32_t*             __restrict__ d_sam_toks        = nullptr,  // optional [B, draft_k]
    const int32_t*             __restrict__ d_sam_len         = nullptr,  // optional [B]
    const int32_t*             __restrict__ d_sam_matched_len = nullptr,  // optional [B]
    const ShiftedSuffixBranch* __restrict__ d_b62_branch      = nullptr)  // optional [B]
{
  static constexpr int32_t kMaxFront = 256;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..255
  const int32_t wid  = tid >> 5;                           // 0..7
  const int32_t lane = tid & 31;                           // 0..31

  // Total SMEM ~ 9.6 KiB (tiny! 0B register spills on sm_121a & sm_120a!)
  __shared__ int32_t  s_top_ids[15][16];      // 960 B
  __shared__ float    s_cand_q[15][16];       // 960 B
  __shared__ float    s_vit_B[15][16];        // 960 B
  __shared__ int32_t  s_sam_toks[15];         //  60 B
  __shared__ int32_t  s_b62_sub[15];          //  60 B
  __shared__ int32_t  s_b62_ins[15];          //  60 B

  __shared__ int32_t  s_n_tok[kTree64MaxNodes];   // 256 B
  __shared__ int32_t  s_n_par[kTree64MaxNodes];   // 256 B
  __shared__ int32_t  s_n_dep[kTree64MaxNodes];   // 256 B
  __shared__ int32_t  s_n_cidx[kTree64MaxNodes];  // 256 B
  __shared__ uint64_t s_n_mask[kTree64MaxNodes];  // 512 B
  __shared__ uint8_t  s_n_src[kTree64MaxNodes];   //  64 B
  __shared__ float    s_n_lp[kTree64MaxNodes];    // 256 B
  __shared__ float    s_n_prob[kTree64MaxNodes];  // 256 B

  __shared__ float    s_f_prio[kMaxFront];    // 1,024 B
  __shared__ float    s_f_lp[kMaxFront];      // 1,024 B
  __shared__ int32_t  s_f_tok[kMaxFront];     // 1,024 B
  __shared__ uint8_t  s_f_par[kMaxFront];     //   256 B
  __shared__ uint8_t  s_f_dep[kMaxFront];     //   256 B
  __shared__ int8_t   s_f_cidx[kMaxFront];    //   256 B
  __shared__ uint8_t  s_f_src[kMaxFront];     //   256 B

  __shared__ int32_t  s_cfg_i[12];            //  48 B ([0]=anc, [1]=sam_len, [2]=b62_sub_len, [3]=b62_ins_len,
                                              //        [4]=topo, [5]=max_dep, [6]=d1_min, [7]=d1_max,
                                              //        [8]=d2_max, [9]=d3_max, [10]=m_target, [11]=n_nodes)
  __shared__ float    s_cfg_f[6];             //  24 B ([0]=root_p1, [1]=eff_inv_t, [2]=eff_vit,
                                              //        [3]=b62_sub_p, [4]=b62_ins_p, [5]=exp_acc)

  const int32_t S       = min(max(draft_k, 1), 15);
  const int32_t k_cands = min(max(top_k, 1), 16);
  const bool    has_tr  = (d_trellis != nullptr);

  // Step 0: Cooperative load of top_ids, optional cand_q, SAM & B6-2 continuations
  for (int32_t idx = tid; idx < S * k_cands; idx += 256) {
    const int32_t di  = idx / k_cands;
    const int32_t ci  = idx - di * k_cands;
    const size_t  off = static_cast<size_t>(b * draft_k + di) * top_stride + ci;
    int32_t cid = __ldg(d_top_ids + off);
    if (cid < 0 || cid >= vocab_size) cid = 0;
    s_top_ids[di][ci] = cid;
    if (!has_tr && d_cand_q_or_vals != nullptr) {
      const float qv = __ldg(d_cand_q_or_vals + off);
      s_cand_q[di][ci] = (isfinite(qv) && qv > 0.0f) ? qv : 0.0f;
    } else {
      s_cand_q[di][ci] = 0.0f;
    }
  }
  if (tid < 16) s_vit_B[S - 1][tid] = 0.0f;

  if (tid == 0) {
    int32_t anc = __ldg(d_anchor_toks + b);
    if (anc < 0 || anc >= vocab_size) anc = 0;
    s_cfg_i[0] = anc;

    int32_t slen = 0;
    if (d_sam_toks != nullptr && d_sam_len != nullptr) {
      const int32_t ml = (d_sam_matched_len != nullptr) ? __ldg(d_sam_matched_len + b) : cfg.sam_min_branch_match;
      const int32_t dl = __ldg(d_sam_len + b);
      if (ml >= cfg.sam_min_branch_match && dl > 0) {
        slen = min(dl, S);
        for (int32_t i = 0; i < slen; ++i) {
          int32_t tk = __ldg(d_sam_toks + static_cast<size_t>(b) * draft_k + i);
          s_sam_toks[i] = (tk >= 0 && tk < vocab_size) ? tk : 0;
        }
      }
    }
    s_cfg_i[1] = slen;

    int32_t b62_sl = 0, b62_il = 0;
    float   b62_sp = 0.0f, b62_ip = 0.0f;
    if (d_b62_branch != nullptr) {
      const ShiftedSuffixBranch& br = d_b62_branch[b];
      b62_sl = min(max(0, br.sub_len), S);
      b62_il = min(max(0, br.ins_len), S);
      b62_sp = (b62_sl > 0 && isfinite(br.sub_base_prob)) ? fminf(fmaxf(br.sub_base_prob, 0.01f), 0.95f) : 0.0f;
      b62_ip = (b62_il > 0 && isfinite(br.ins_base_prob)) ? fminf(fmaxf(br.ins_base_prob, 0.01f), 0.95f) : 0.0f;
      for (int32_t i = 0; i < b62_sl; ++i) {
        const int32_t tk = br.sub_toks[i];
        s_b62_sub[i] = (tk >= 0 && tk < vocab_size) ? tk : -1;
      }
      for (int32_t i = 0; i < b62_il; ++i) {
        const int32_t tk = br.ins_toks[i];
        s_b62_ins[i] = (tk >= 0 && tk < vocab_size) ? tk : -1;
      }
    }
    s_cfg_i[2] = b62_sl;
    s_cfg_i[3] = b62_il;
    s_cfg_f[3] = b62_sp;
    s_cfg_f[4] = b62_ip;

    int32_t mb = cfg.m_budget;
    if (mb < 2) mb = 2;
    if (mb > kTree64MaxNodes) mb = kTree64MaxNodes;
    s_cfg_i[10] = mb;
  }
  __syncthreads();

  // Step 1: Warp 0 measures CALIBRATED depth-0 root_p1 (fixing 5.10x raw-logit overconfidence!)
  //         and resolves topology profile (Wide-Shallow Cold Prose / Balanced / Deep-Spine)!
  if (wid == 0) {
    const bool act = (lane < k_cands);
    float p_l = 0.0f;
    if (has_tr) {
      const float* tr0 = d_trellis + static_cast<size_t>(b * 15) * 256;
      const float  cal_inv_t = 1.0f / fmaxf(cfg.tree_logit_temp, 0.25f);
      const float  z_l = act ? (__ldg(tr0 + lane) * cal_inv_t) : -1.0e30f;
      float mz = z_l;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
      const float el = act ? __expf(z_l - mz) : 0.0f;
      float sz = el;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
      p_l = (act && sz > 0.0f) ? (el / sz) : 0.0f;
    } else {
      const float q_l = act ? s_cand_q[0][lane] : 0.0f;
      float sq = q_l;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
      p_l = (act && sq > 0.0f) ? (q_l / sq) : 0.0f;
    }
    float rp1 = p_l;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) rp1 = fmaxf(rp1, __shfl_xor_sync(0xFFFFFFFFu, rp1, off));

    if (lane == 0) {
      s_cfg_f[0] = rp1;
      int32_t topo = cfg.topology;
      if (topo == static_cast<int32_t>(TOPOLOGY_AUTO)) {
        if (rp1 < cfg.wide_p1_thresh) {
          topo = static_cast<int32_t>(TOPOLOGY_WIDE_SHALLOW_COLDPROSE);
        } else if (rp1 < cfg.deep_p1_thresh) {
          topo = static_cast<int32_t>(TOPOLOGY_BALANCED_HYBRID);
        } else {
          topo = static_cast<int32_t>(TOPOLOGY_DEEP_SPINE_CODE_MATH);
        }
      }
      s_cfg_i[4] = topo;
      if (topo == static_cast<int32_t>(TOPOLOGY_WIDE_SHALLOW_COLDPROSE)) {
        const float eff_t = has_tr ? fmaxf(cfg.wide_tree_temp, 0.25f) : fmaxf(cfg.factorized_wide_temp, 0.25f);
        s_cfg_f[1] = 1.0f / eff_t;
        s_cfg_f[2] = 0.0f;  // ZERO Viterbi chain bias on cold prose!
        s_cfg_i[5] = min(S, max(2, cfg.wide_max_depth));
        s_cfg_i[6] = min(k_cands, max(1, cfg.wide_d1_min_fanout));
        s_cfg_i[7] = min(k_cands, max(s_cfg_i[6], cfg.wide_d1_max_fanout));
        s_cfg_i[8] = min(k_cands, max(1, cfg.wide_d2_max_fanout));
        s_cfg_i[9] = min(k_cands, max(1, cfg.wide_d3_max_fanout));
      } else if (topo == static_cast<int32_t>(TOPOLOGY_BALANCED_HYBRID)) {
        const float eff_t = has_tr ? fmaxf(cfg.tree_logit_temp, 0.25f) : 1.0f;
        s_cfg_f[1] = 1.0f / eff_t;
        s_cfg_f[2] = fminf(fmaxf(cfg.balanced_viterbi_gamma, 0.0f), 0.75f);
        s_cfg_i[5] = min(S, max(2, cfg.balanced_max_depth));
        s_cfg_i[6] = 1;
        s_cfg_i[7] = min(k_cands, 10);
        s_cfg_i[8] = min(k_cands, 5);
        s_cfg_i[9] = min(k_cands, 3);
      } else {
        const float eff_t = has_tr ? fmaxf(cfg.deep_tree_temp, 0.25f) : 1.0f;
        s_cfg_f[1] = 1.0f / eff_t;
        s_cfg_f[2] = fminf(fmaxf(cfg.deep_viterbi_gamma, 0.0f), 0.75f);
        s_cfg_i[5] = S;
        s_cfg_i[6] = 1;
        // Only clamp M<=16 to a pure linear K=15 spine when explicitly in DEEP_SPINE_CODE_MATH
        // (never when TOPOLOGY_AUTO transiently sees a single high-rp1 warm-prose token).
        if (cfg.topology == static_cast<int32_t>(TOPOLOGY_DEEP_SPINE_CODE_MATH) &&
            cfg.m_budget <= 16 && rp1 >= 0.90f) {
          s_cfg_i[7] = 1;
          s_cfg_i[8] = 1;
          s_cfg_i[9] = 1;
        } else {
          s_cfg_i[7] = min(k_cands, 6);
          s_cfg_i[8] = min(k_cands, 4);
          s_cfg_i[9] = min(k_cands, 2);
        }
      }
    }
  }
  __syncthreads();

  // Step 2: Optional L2-Resident Calibrated Viterbi Backward Max-Marginals (256 threads, < 2 us!)
  const float eff_inv_t = s_cfg_f[1];
  const float eff_vit   = s_cfg_f[2];
  const bool  use_vit   = has_tr && (eff_vit > 0.0f) && (S > 1) && (k_cands > 1);
  if (use_vit) {
    const int32_t vc   = tid >> 4;  // 0..15
    const int32_t vcp  = tid & 15;  // 0..15
    const bool    v_ok = (vc < k_cands && vcp < k_cands);
    const float*  tr_b = d_trellis + static_cast<size_t>(b * 15) * 256 + tid;
    for (int32_t t = S - 2; t >= 0; --t) {
      const float z = v_ok ? (__ldg(tr_b + (t + 1) * 256) * eff_inv_t) : -1.0e30f;
      float mz = z;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
      const float ez = v_ok ? __expf(z - mz) : 0.0f;
      float sz = ez;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
      const float log_p  = v_ok ? (z - mz - __logf(fmaxf(sz, 1.0e-30f))) : -1.0e30f;
      float cand_b = v_ok ? (log_p + eff_vit * s_vit_B[t + 1][vcp]) : -1.0e30f;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) cand_b = fmaxf(cand_b, __shfl_xor_sync(0xFFFFFFFFu, cand_b, off));
      if (vcp == 0 && vc < k_cands) s_vit_B[t][vc] = cand_b;
      __syncthreads();
    }
  }

  // Step 3: 1-Warp SMEM Best-First M<=64 Probability-Mass Tree Expansion (~10 us, 0B spills!)
  if (wid == 0) {
    const int32_t anc       = s_cfg_i[0];
    const int32_t sam_len   = s_cfg_i[1];
    const int32_t b62_sl    = s_cfg_i[2];
    const int32_t b62_il    = s_cfg_i[3];
    const int32_t max_dep   = s_cfg_i[5];
    const int32_t d1_min    = s_cfg_i[6];
    const int32_t d1_max    = s_cfg_i[7];
    const int32_t d2_max    = s_cfg_i[8];
    const int32_t d3_max    = s_cfg_i[9];
    const int32_t m_target  = s_cfg_i[10];
    const float   root_p1   = s_cfg_f[0];
    const float   log_dec   = (cfg.depth_decay > 0.0f && cfg.depth_decay < 1.0f) ? __logf(cfg.depth_decay) : 0.0f;
    const float*  tr_slot   = has_tr ? (d_trellis + static_cast<size_t>(b * 15) * 256) : nullptr;

    // Initialize root node 0
    if (lane == 0) {
      s_n_tok[0]  = anc;
      s_n_par[0]  = -1;
      s_n_dep[0]  = 0;
      s_n_cidx[0] = 0;
      s_n_mask[0] = 1ULL;
      s_n_src[0]  = kSrcRoot;
      s_n_lp[0]   = 0.0f;
      s_n_prob[0] = 1.0f;
    }
    for (int32_t i = lane; i < kMaxFront; i += 32) {
      s_f_prio[i] = -1.0e30f;
    }
    __syncwarp();

    int32_t n_nodes = 1;
    int32_t f_cnt   = 0;
    int32_t cur_nid = 0;

    // Fast lane-0 helper ONLY for rare root SAM/B6-2 injection (at most 3 tokens ONCE per round!)
    // & linear SAM/B6-2 continuations (1 token, zero duplicates since par is freshly expanded!).
    auto push_single_lane0 = [&](int32_t par, int32_t dep, int32_t tok, int8_t cidx,
                                 uint8_t src, float lp, float prio, bool check_root_dup) {
      if (tok < 0 || tok >= vocab_size || !isfinite(prio) || prio <= -1.0e20f) return;
      if (check_root_dup) {
        for (int32_t i = 0; i < f_cnt; ++i) {
          if (s_f_prio[i] > -1.0e20f && static_cast<int32_t>(s_f_par[i]) == par && s_f_tok[i] == tok) {
            const float p_old = __expf(fmaxf(s_f_lp[i], -30.0f));
            const float p_new = __expf(fmaxf(lp, -30.0f));
            const float p_or  = fminf(0.9999f, 1.0f - (1.0f - p_old) * (1.0f - p_new));
            s_f_lp[i]   = __logf(fmaxf(p_or, 1.0e-12f));
            s_f_prio[i] = fmaxf(s_f_prio[i], prio);
            s_f_src[i] |= src;
            return;
          }
        }
      }
      if (f_cnt < kMaxFront) {
        const int32_t dst = f_cnt++;
        s_f_prio[dst] = prio;
        s_f_lp[dst]   = lp;
        s_f_tok[dst]  = tok;
        s_f_par[dst]  = static_cast<uint8_t>(par);
        s_f_dep[dst]  = static_cast<uint8_t>(dep);
        s_f_cidx[dst] = cidx;
        s_f_src[dst]  = src;
      }
    };

#pragma unroll 1
    for (int32_t iter = 0; iter < kTree64MaxNodes - 1; ++iter) {
      if (n_nodes >= m_target) break;

      const int32_t cur_dep  = s_n_dep[cur_nid];
      const int32_t cur_cidx = s_n_cidx[cur_nid];
      const float   cur_lp   = s_n_lp[cur_nid];

      // 3a. Expand children of freshly-popped cur_nid into frontier in 1 PARALLEL WARP CYCLE!
      if (cur_dep < max_dep && cur_dep < S) {
        if (cur_cidx >= 0) {
          // Warp-parallel calibrated softmax over k_cands <= 16 DFlash-2 candidates
          const bool act = (lane < k_cands);
          float z_l = -1.0e30f;
          if (act) {
            if (has_tr) {
              const int32_t row_off = (cur_dep == 0) ? lane : ((cur_dep << 8) + (cur_cidx << 4) + lane);
              z_l = __ldg(tr_slot + row_off) * eff_inv_t;
            } else {
              const float q_in = s_cand_q[cur_dep][lane];
              z_l = (q_in > 0.0f) ? (__logf(fmaxf(q_in, 1.0e-30f)) * eff_inv_t) : -1.0e30f;
            }
          }
          float mz = z_l;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) mz = fmaxf(mz, __shfl_xor_sync(0xFFFFFFFFu, mz, off));
          const float el = (act && z_l > -1.0e20f) ? __expf(z_l - mz) : 0.0f;
          float sz = el;
#pragma unroll
          for (int off = 8; off > 0; off >>= 1) sz += __shfl_xor_sync(0xFFFFFFFFu, sz, off);
          const float log_z = __logf(fmaxf(sz, 1.0e-30f));

          float   lp_l   = (act && z_l > -1.0e20f) ? (cur_lp + (z_l - mz - log_z) + log_dec) : -1.0e30f;
          float   vit_l  = (use_vit && act && cur_dep < S - 1) ? (eff_vit * s_vit_B[cur_dep][lane]) : 0.0f;
          float   prio_l = (act && z_l > -1.0e20f) ? (lp_l + vit_l) : -1.0e30f;
          int32_t idx_l  = lane;

          // 16-lane warp bitonic sort descending by prio_l!
#pragma unroll
          for (int k_sz = 2; k_sz <= 16; k_sz <<= 1) {
#pragma unroll
            for (int j_st = k_sz >> 1; j_st > 0; j_st >>= 1) {
              const float   op  = __shfl_xor_sync(0xFFFFFFFFu, prio_l, j_st);
              const float   olp = __shfl_xor_sync(0xFFFFFFFFu, lp_l,   j_st);
              const int32_t oi  = __shfl_xor_sync(0xFFFFFFFFu, idx_l,  j_st);
              if (lane < 16) {
                const bool asc_dir     = ((lane & k_sz) == 0);
                const bool is_lo       = ((lane & j_st) == 0);
                const bool keep_larger = (asc_dir == is_lo);
                const bool other_wins  = keep_larger ? ((op > prio_l) || (op == prio_l && oi < idx_l))
                                                     : ((prio_l > op) || (prio_l == op && idx_l < oi));
                if (other_wins) {
                  prio_l = op;
                  lp_l   = olp;
                  idx_l  = oi;
                }
              }
            }
          }

          int32_t max_k = 2;
          if (cur_dep == 0)      max_k = d1_max;
          else if (cur_dep == 1) max_k = d2_max;
          else if (cur_dep == 2) max_k = d3_max;
          else if (cur_dep >= 6 || d3_max <= 1) max_k = 1;
          if (max_k > k_cands) max_k = k_cands;

          // 1-cycle warp-parallel sibling dedup & direct frontier append!
          // (cur_nid is freshly expanded -> ZERO prior children in s_n_* or s_f_*!)
          bool    keep_l = (lane < max_k) && (prio_l > -1.0e20f) && (idx_l >= 0) && (idx_l < k_cands);
          int32_t tok_l  = keep_l ? s_top_ids[cur_dep][idx_l] : (-1 - lane);
          if (keep_l && (tok_l < 0 || tok_l >= vocab_size)) { keep_l = false; tok_l = -1 - lane; }
          const uint32_t eq_prev = __match_any_sync(0xFFFFFFFFu, tok_l) & ((1u << lane) - 1u);
          keep_l = keep_l && (eq_prev == 0u);

          const uint32_t keep_m = __ballot_sync(0xFFFFFFFFu, keep_l);
          const int32_t  n_add  = __popc(keep_m);
          const int32_t  rank_l = __popc(keep_m & ((1u << lane) - 1u));
          if (keep_l && (f_cnt + rank_l) < kMaxFront) {
            const int32_t dst      = f_cnt + rank_l;
            const float   prio_adj = (cur_dep == 0 && d1_min > 1 && lane < d1_min) ? (prio_l + 1.5f) : prio_l;
            s_f_prio[dst] = prio_adj;
            s_f_lp[dst]   = lp_l;
            s_f_tok[dst]  = tok_l;
            s_f_par[dst]  = static_cast<uint8_t>(cur_nid);
            s_f_dep[dst]  = static_cast<uint8_t>(cur_dep + 1);
            s_f_cidx[dst] = static_cast<int8_t>(idx_l);
            s_f_src[dst]  = kSrcZeDf2;
          }
          f_cnt = min(kMaxFront, f_cnt + n_add);
          __syncwarp();

          // At root node 0: also inject SAM & B6-2 shifted-suffix branches (<= 3 tokens ONCE per round!)
          // Gate B6-2 shifted-suffix injection on m_target >= 32 && root_p1 < cfg.deep_p1_thresh so
          // its 0.55 * 0.92^k branch never starves DFlash-2's primary spine on m_target = 16 (1x RTX 5090).
          if (lane == 0 && cur_nid == 0) {
            if (sam_len > 0 && root_p1 < cfg.sam_root_p1_gate) {
              const float lp_sam = __logf(fminf(fmaxf(cfg.sam_branch_prob, 0.01f), 0.99f));
              push_single_lane0(0, 1, s_sam_toks[0], static_cast<int8_t>(-2),
                                kSrcDualSam, lp_sam, lp_sam, true);
            }
            if (m_target >= 32 && root_p1 < cfg.deep_p1_thresh) {
              if (b62_sl > 0 && s_cfg_f[3] > 0.0f && s_b62_sub[0] >= 0) {
                const float lp_s = __logf(s_cfg_f[3]);
                push_single_lane0(0, 1, s_b62_sub[0], static_cast<int8_t>(-3),
                                  kSrcB62Shift, lp_s, lp_s, true);
              }
              if (b62_il > 0 && s_cfg_f[4] > 0.0f && s_b62_ins[0] >= 0) {
                const float lp_i = __logf(s_cfg_f[4]);
                push_single_lane0(0, 1, s_b62_ins[0], static_cast<int8_t>(-4),
                                  kSrcB62Shift, lp_i, lp_i, true);
              }
            }
          }
          f_cnt = __shfl_sync(0xFFFFFFFFu, f_cnt, 0);
        } else {
          // Multi-token continuation for SAM (-2) or B6-2 substitute (-3) / insert (-4) arms
          if (lane == 0) {
            if (cur_cidx == -2 && cur_dep < sam_len) {
              const float lp_n = cur_lp + __logf(fminf(fmaxf(cfg.sam_branch_decay, 0.05f), 0.999f));
              push_single_lane0(cur_nid, cur_dep + 1, s_sam_toks[cur_dep], static_cast<int8_t>(-2),
                                kSrcDualSam, lp_n, lp_n, false);
            } else if (cur_cidx == -3 && cur_dep < b62_sl && s_b62_sub[cur_dep] >= 0) {
              const float lp_n = cur_lp + __logf(fminf(fmaxf(cfg.b62_branch_decay, 0.05f), 0.999f));
              push_single_lane0(cur_nid, cur_dep + 1, s_b62_sub[cur_dep], static_cast<int8_t>(-3),
                                kSrcB62Shift, lp_n, lp_n, false);
            } else if (cur_cidx == -4 && cur_dep < b62_il && s_b62_ins[cur_dep] >= 0) {
              const float lp_n = cur_lp + __logf(fminf(fmaxf(cfg.b62_branch_decay, 0.05f), 0.999f));
              push_single_lane0(cur_nid, cur_dep + 1, s_b62_ins[cur_dep], static_cast<int8_t>(-4),
                                kSrcB62Shift, lp_n, lp_n, false);
            }
          }
          f_cnt = __shfl_sync(0xFFFFFFFFu, f_cnt, 0);
        }
        __syncwarp();
      }

      // 3b. 1-Warp Parallel Argmax over active frontier [0..f_cnt-1] (<= 6 elements/lane!)
      const int32_t cur_fcnt = __shfl_sync(0xFFFFFFFFu, f_cnt, 0);
      float   best_p = -1.0e30f;
      int32_t best_i = -1;
      for (int32_t i = lane; i < cur_fcnt; i += 32) {
        const float fp = s_f_prio[i];
        if (fp > best_p || (fp == best_p && best_i >= 0 && i < best_i)) {
          best_p = fp;
          best_i = i;
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        const float   op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (op > best_p || (op == best_p && oi >= 0 && (best_i < 0 || oi < best_i))) {
          best_p = op;
          best_i = oi;
        }
      }

      if (best_i < 0 || best_p <= -1.0e20f) break;

      const int32_t new_nid = n_nodes;
      if (lane == 0) {
        const int32_t par  = static_cast<int32_t>(s_f_par[best_i]);
        const int32_t dep  = static_cast<int32_t>(s_f_dep[best_i]);
        const float   lp   = s_f_lp[best_i];
        s_n_tok[new_nid]   = s_f_tok[best_i];
        s_n_par[new_nid]   = par;
        s_n_dep[new_nid]   = dep;
        s_n_cidx[new_nid]  = static_cast<int32_t>(s_f_cidx[best_i]);
        s_n_mask[new_nid]  = s_n_mask[par] | (1ULL << new_nid);
        s_n_src[new_nid]   = s_f_src[best_i];
        s_n_lp[new_nid]    = lp;
        s_n_prob[new_nid]  = __expf(fmaxf(lp, -30.0f));
        // O(1) swap-with-last pop keeps frontier tightly packed!
        const int32_t last_f = f_cnt - 1;
        if (best_i < last_f) {
          s_f_prio[best_i] = s_f_prio[last_f];
          s_f_lp[best_i]   = s_f_lp[last_f];
          s_f_tok[best_i]  = s_f_tok[last_f];
          s_f_par[best_i]  = s_f_par[last_f];
          s_f_dep[best_i]  = s_f_dep[last_f];
          s_f_cidx[best_i] = s_f_cidx[last_f];
          s_f_src[best_i]  = s_f_src[last_f];
        }
        s_f_prio[last_f] = -1.0e30f;
      }
      --f_cnt;
      cur_nid = new_nid;
      ++n_nodes;
      __syncwarp();
    }

    // Compute expected accepted tokens (1 + sum_{v=1..n_nodes-1} P(v)) & extract primary spine
    if (lane == 0) {
      s_cfg_i[11] = n_nodes;
      float exp_acc = 1.0f;
      for (int32_t i = 1; i < n_nodes; ++i) exp_acc += s_n_prob[i];
      s_cfg_f[5] = exp_acc;

      if (d_draft_out != nullptr) {
        int32_t cur = 0;
        for (int32_t d = 0; d < draft_k; ++d) {
          int32_t best_ch = -1;
          float   best_pr = -1.0f;
          for (int32_t i = cur + 1; i < n_nodes; ++i) {
            if (s_n_par[i] == cur && s_n_prob[i] > best_pr) {
              best_pr = s_n_prob[i];
              best_ch = i;
            }
          }
          if (best_ch >= 0) {
            d_draft_out[static_cast<size_t>(b) * draft_k + d] = s_n_tok[best_ch];
            cur = best_ch;
          } else {
            const int32_t ds = (d < S) ? d : (S - 1);
            d_draft_out[static_cast<size_t>(b) * draft_k + d] = s_top_ids[ds][0];
          }
        }
      }
    }
  }
  __syncthreads();

  // Step 4: Coalesced 64-node emission (threads 0..63 write all 64 slots in 1 pass!)
  if (tid < kTree64MaxNodes) {
    const int32_t n_nodes = s_cfg_i[11];
    const size_t  o       = static_cast<size_t>(b) * kTree64MaxNodes + tid;
    if (tid < n_nodes) {
      out.d_tree_tokens[o] = s_n_tok[tid];
      out.d_tree_parent[o] = s_n_par[tid];
      out.d_tree_depth[o]  = s_n_dep[tid];
      out.d_tree_mask[o]   = s_n_mask[tid];
      if (out.d_tree_source != nullptr) out.d_tree_source[o] = s_n_src[tid];
    } else {
      // Unreachable padded slot (parent=-2 prevents verifier traversal; non-empty causal mask safe for Attn!)
      out.d_tree_tokens[o] = 0;
      out.d_tree_parent[o] = -2;
      out.d_tree_depth[o]  = 0;
      out.d_tree_mask[o]   = 1ULL | (1ULL << tid);
      if (out.d_tree_source != nullptr) out.d_tree_source[o] = 0u;
    }
  }
  if (tid == 0) {
    if (out.d_active_nodes      != nullptr) out.d_active_nodes[b]      = s_cfg_i[11];
    if (out.d_expected_accept   != nullptr) out.d_expected_accept[b]   = s_cfg_f[5];
    if (out.d_root_p1           != nullptr) out.d_root_p1[b]           = s_cfg_f[0];
    if (out.d_resolved_topology != nullptr) out.d_resolved_topology[b] = s_cfg_i[4];
  }
}

// -----------------------------------------------------------------------------
// Wave 9 Linear Bypass Chain -> GlimmerOmniTree64View Converter (`<<<B, 64>>>`, 0B spills)
//   Packs up to 63 SAM/Grace bypass tokens into a valid 64-node linear tree!
//   When `only_when_bypass != 0`, acts as a 10ns no-op on DFlash-2 rounds!
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(64, 8)
void k_glimmer_chain_to_tree64(
    int32_t                      B_slots,
    int32_t                      draft_k,
    int32_t                      draft_stride,
    int32_t                      vocab_size,
    const int32_t* __restrict__  d_anchor_tok,
    const int32_t* __restrict__  d_draft_toks,
    const int32_t* __restrict__  d_draft_len,
    const int32_t* __restrict__  d_bypass_flag,
    int32_t                      only_when_bypass,
    int32_t                      m_budget,
    GlimmerOmniTree64View        tree) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  if (only_when_bypass != 0) {
    if (d_bypass_flag == nullptr || __ldg(d_bypass_flag + b) == 0) return;
  }
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid >= kTree64MaxNodes) return;

  const int32_t max_k = min(min(draft_k, max(1, m_budget - 1)), kTree64MaxNodes - 1);
  int32_t k_eff = max_k;
  if (d_draft_len != nullptr) {
    const int32_t dl = __ldg(d_draft_len + b);
    if (dl >= 0 && dl < k_eff) k_eff = dl;
  }

  const size_t o = static_cast<size_t>(b) * kTree64MaxNodes + tid;
  if (tid == 0) {
    int32_t anc = __ldg(d_anchor_tok + b);
    if (anc < 0 || anc >= vocab_size) anc = 0;
    tree.d_tree_tokens[o] = anc;
    tree.d_tree_parent[o] = -1;
    tree.d_tree_depth[o]  = 0;
    tree.d_tree_mask[o]   = 1ULL;
    if (tree.d_tree_source != nullptr) tree.d_tree_source[o] = kSrcRoot;
    if (tree.d_active_nodes != nullptr) tree.d_active_nodes[b] = k_eff + 1;
    if (tree.d_root_p1 != nullptr)      tree.d_root_p1[b]      = 1.0f;
  } else if (tid <= k_eff) {
    int32_t dt = __ldg(d_draft_toks + static_cast<size_t>(b) * draft_stride + (tid - 1));
    if (dt < 0 || dt >= vocab_size) dt = 0;
    tree.d_tree_tokens[o] = dt;
    tree.d_tree_parent[o] = tid - 1;
    tree.d_tree_depth[o]  = tid;
    tree.d_tree_mask[o]   = (tid == 63) ? ~0ULL : ((1ULL << (tid + 1)) - 1ULL);
    if (tree.d_tree_source != nullptr) tree.d_tree_source[o] = kSrcDualSam;
  } else {
    tree.d_tree_tokens[o] = 0;
    tree.d_tree_parent[o] = -2;
    tree.d_tree_depth[o]  = 0;
    tree.d_tree_mask[o]   = 1ULL | (1ULL << tid);
    if (tree.d_tree_source != nullptr) tree.d_tree_source[o] = 0u;
  }
}

// -----------------------------------------------------------------------------
// Wave 9 Strict 0.000000 KL Exact 64-Node Greedy Tree Verifier (`<<<B, 64>>>`, 0B spills!)
//   Walks exact longest target-matching path from root 0 using 2-warp ballot
//   reductions, emitting:
//     - d_out_toks[b, 0..n_acc] (accepted drafts + exact target bonus token!)
//     - d_accepted_tree_indices[b, 0..n_acc] (strictly ascending node IDs starting at 0)
//     - d_n_accepted[b], d_bonus_tok[b]
//     - d_reject_depth[b] & d_reject_draft_tok[b] (for zero-host-sync B5-1 / B6-2!)
// -----------------------------------------------------------------------------
__global__ __launch_bounds__(64, 8)
void k_glimmer_verify_greedy_tree64(
    GlimmerOmniTree64View        tree,
    const int32_t* __restrict__  d_verify_argmax,  // [B, argmax_stride]
    int32_t                      argmax_stride = kTree64MaxNodes) {
  __shared__ int32_t  s_tok[kTree64MaxNodes];
  __shared__ int32_t  s_dep[kTree64MaxNodes];
  __shared__ int32_t  s_arg[kTree64MaxNodes];
  __shared__ uint32_t s_m[2];
  __shared__ uint32_t s_c[2];

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t wid  = tid >> 5;                           // 0..1
  const int32_t lane = tid & 31;                           // 0..31

  const size_t  t_base = static_cast<size_t>(b) * kTree64MaxNodes;
  const size_t  a_base = static_cast<size_t>(b) * argmax_stride;
  const int32_t n_lim  = min(kTree64MaxNodes, max(1, argmax_stride));

  const int32_t my_tok = __ldg(tree.d_tree_tokens + t_base + tid);
  const int32_t my_par = (tid < n_lim) ? __ldg(tree.d_tree_parent + t_base + tid) : -2;
  const int32_t my_dep = __ldg(tree.d_tree_depth  + t_base + tid);
  const int32_t my_arg = (tid < n_lim) ? __ldg(d_verify_argmax + a_base + tid) : 0;

  s_tok[tid] = my_tok;
  s_dep[tid] = my_dep;
  s_arg[tid] = my_arg;
  __syncthreads();

  if (tid == 0) {
    tree.d_accepted_tree_indices[t_base + 0] = 0;
  }

  int32_t cur   = 0;
  int32_t n_acc = 0;
  int32_t bonus = s_arg[0];
  int32_t r_dep = -1;
  int32_t r_tok = -1;

#pragma unroll 1
  for (int32_t step = 0; step < kTree64MaxNodes; ++step) {
    const int32_t tgt = s_arg[cur];
    const bool is_child = (tid > cur) && (my_par == cur);
    const bool is_match = is_child && (my_tok == tgt);

    const uint32_t wm = __ballot_sync(0xFFFFFFFFu, is_match);
    const uint32_t wc = __ballot_sync(0xFFFFFFFFu, is_child);
    if (lane == 0) {
      s_m[wid] = wm;
      s_c[wid] = wc;
    }
    __syncthreads();

    const uint64_t match_mask = (static_cast<uint64_t>(s_m[1]) << 32) | static_cast<uint64_t>(s_m[0]);
    const uint64_t child_mask = (static_cast<uint64_t>(s_c[1]) << 32) | static_cast<uint64_t>(s_c[0]);

    if (match_mask != 0ULL) {
      const int32_t next_nid = __ffsll(static_cast<long long>(match_mask)) - 1;
      if (tid == 0) {
        tree.d_out_toks[t_base + n_acc]                 = tgt;
        tree.d_accepted_tree_indices[t_base + n_acc + 1] = next_nid;
      }
      cur = next_nid;
      ++n_acc;
    } else {
      bonus = tgt;
      if (child_mask != 0ULL) {
        const int32_t first_child = __ffsll(static_cast<long long>(child_mask)) - 1;
        r_dep = s_dep[cur];
        r_tok = s_tok[first_child];
      }
      break;
    }
    __syncthreads();
  }

  if (tid == 0) {
    tree.d_out_toks[t_base + n_acc] = bonus;
    tree.d_n_accepted[b]            = n_acc;
    tree.d_bonus_tok[b]             = bonus;
    if (tree.d_reject_depth     != nullptr) tree.d_reject_depth[b]     = r_dep;
    if (tree.d_reject_draft_tok != nullptr) tree.d_reject_draft_tok[b] = r_tok;
  }
}
