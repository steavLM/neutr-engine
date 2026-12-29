// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_spec_devloop.cuh (inside namespace glimmer).
// ============================================================================
// 4. Zero-Host-Sync GPU Kernels (0B Register Spills on Blackwell sm_121a!)
// ============================================================================

// 4a. Initialize B=1 launch control state on GPU without re-capturing the graph!
struct GlimmerSingleLaunchInit {
  int32_t  anchor_tok;
  int32_t  pos0;
  int32_t  draft_k;
  int32_t  max_new_tokens;
  int32_t  n_stop_ids;
  int4     stop_lo;
  int4     stop_hi;
  float    dflash_temp;
  int32_t  dflash_greedy;
  float    verify_temp;
  int32_t  top_k;
  float    top_p;
  float    min_p;
  uint64_t rng_state;
  uint64_t req_seed;
  int32_t  slot_id;
  int32_t  max_rounds;
};

__global__ __launch_bounds__(32)
void k_glimmer_init_single_launch(
    GlimmerSingleLaunchInit p,
    int32_t*  __restrict__ d_anchor_tok,
    int32_t*  __restrict__ d_pos0,
    int32_t*  __restrict__ d_prev_pos0,
    int32_t*  __restrict__ d_draft_len,
    int32_t*  __restrict__ d_out_count,
    int32_t*  __restrict__ d_n_accepted,
    int32_t*  __restrict__ d_total_accepted,
    int32_t*  __restrict__ d_round_n_emitted,
    int32_t*  __restrict__ d_stop_flag,
    int32_t*  __restrict__ d_bypass_flag,
    int32_t*  __restrict__ d_max_new_tokens,
    int32_t*  __restrict__ d_n_stop_ids,
    int32_t*  __restrict__ d_stop_ids,
    int32_t*  __restrict__ d_lenient_streak,
    float*    __restrict__ d_temperatures,
    int32_t*  __restrict__ d_greedy_mask,
    int32_t*  __restrict__ d_top_k,
    float*    __restrict__ d_top_p,
    float*    __restrict__ d_min_p,
    uint64_t* __restrict__ d_rng_state,
    uint64_t* __restrict__ d_req_seeds,
    int32_t*  __restrict__ d_slot_ids   = nullptr,
    glimmer_tree64::ShiftedSuffixBranch* __restrict__ d_b62_branch = nullptr,
    int32_t*  __restrict__ d_max_rounds = nullptr,
    float*    __restrict__ d_root_p1    = nullptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  if (d_b62_branch != nullptr) *d_b62_branch = glimmer_tree64::ShiftedSuffixBranch{};
  if (d_root_p1 != nullptr) *d_root_p1 = -1.0f;
  if (d_anchor_tok)      *d_anchor_tok      = p.anchor_tok;
  if (d_pos0)            *d_pos0            = p.pos0;
  if (d_prev_pos0)       *d_prev_pos0       = p.pos0;
  if (d_draft_len)       *d_draft_len       = p.draft_k;
  if (d_out_count)       *d_out_count       = 0;
  if (d_n_accepted)      *d_n_accepted      = 0;
  if (d_total_accepted)  *d_total_accepted  = 0;
  if (d_round_n_emitted) *d_round_n_emitted = 0;
  if (d_stop_flag)       *d_stop_flag       = 0;
  if (d_bypass_flag)     *d_bypass_flag     = 0;
  if (d_max_new_tokens)  *d_max_new_tokens  = p.max_new_tokens;
  if (d_max_rounds)      *d_max_rounds      = (p.max_rounds > 0) ? p.max_rounds : 1;
  if (d_n_stop_ids)      *d_n_stop_ids      = p.n_stop_ids;
  if (d_lenient_streak)  *d_lenient_streak  = 0;
  if (d_temperatures)    *d_temperatures    = p.dflash_temp;
  if (d_greedy_mask)     *d_greedy_mask     = p.dflash_greedy;
  if (d_top_k)           *d_top_k           = p.top_k;
  if (d_top_p)           *d_top_p           = p.top_p;
  if (d_min_p)           *d_min_p           = p.min_p;
  if (d_rng_state)       *d_rng_state       = p.rng_state;
  if (d_req_seeds)       *d_req_seeds       = p.req_seed;
  if (d_slot_ids)        *d_slot_ids        = p.slot_id;
  if (d_stop_ids != nullptr) {
    d_stop_ids[0] = p.stop_lo.x;
    d_stop_ids[1] = p.stop_lo.y;
    d_stop_ids[2] = p.stop_lo.z;
    d_stop_ids[3] = p.stop_lo.w;
    d_stop_ids[4] = p.stop_hi.x;
    d_stop_ids[5] = p.stop_hi.y;
    d_stop_ids[6] = p.stop_hi.z;
    d_stop_ids[7] = p.stop_hi.w;
  }
}

// 4b. Reset per-batch-round counters on GPU (`<<<B, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_reset_batch_round_flags(
    int32_t                B_slots,
    int32_t                draft_k,
    int32_t                max_new_per_slot,
    const int32_t* __restrict__ d_pos0,
    int32_t*       __restrict__ d_prev_pos0,
    int32_t*       __restrict__ d_draft_len,
    int32_t*       __restrict__ d_out_count,
    int32_t*       __restrict__ d_n_accepted,
    int32_t*       __restrict__ d_total_accepted,
    int32_t*       __restrict__ d_round_n_emitted,
    int32_t*       __restrict__ d_stop_flag,
    int32_t*       __restrict__ d_bypass_flag,
    int32_t*       __restrict__ d_max_new_tokens) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots || threadIdx.x != 0) return;
  if (d_prev_pos0 && d_pos0) d_prev_pos0[b] = d_pos0[b];
  if (d_draft_len)       d_draft_len[b]       = draft_k;
  if (d_out_count)       d_out_count[b]       = 0;
  if (d_n_accepted)      d_n_accepted[b]      = 0;
  if (d_total_accepted)  d_total_accepted[b]  = 0;
  if (d_round_n_emitted) d_round_n_emitted[b] = 0;
  if (d_stop_flag)       d_stop_flag[b]       = 0;
  if (d_bypass_flag)     d_bypass_flag[b]     = 0;
  if (b == 0 && d_max_new_tokens) *d_max_new_tokens = max_new_per_slot;
}

// 4c. On-GPU deterministic uniform generator (`<<<B, 32>>>`, zero host sync!)
// Advances d_rng_state[b] in-place so repeated WHILE iterations get independent draws.
__global__ __launch_bounds__(32)
void k_glimmer_gen_round_uniforms(
    uint64_t* __restrict__ d_rng_state,       // [B]
    int32_t                B_slots,
    int32_t                draft_k,           // <= 15
    float*    __restrict__ d_walk_uniforms,   // optional [B, draft_k]
    float*    __restrict__ d_draft_uniforms,  // optional [B, draft_k]
    float*    __restrict__ d_verify_uniforms  // optional [B, draft_k + 1]
) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  const int lane = threadIdx.x;
  const uint64_t base_st = (d_rng_state != nullptr) ? d_rng_state[b] : (0x9e3779b97f4a7c15ULL + static_cast<uint64_t>(b));

  const int32_t kp1 = draft_k + 1;
  if (d_walk_uniforms != nullptr && lane < draft_k) {
    const uint64_t h = glimmer_okc::splitmix64(base_st ^ (static_cast<uint64_t>(lane + 1) * 0x9e3779b97f4a7c15ULL));
    d_walk_uniforms[static_cast<size_t>(b) * draft_k + lane] = spec_devloop_detail::u64_to_u01_f32(h);
  }
  if (d_draft_uniforms != nullptr && lane < draft_k) {
    const uint64_t h = glimmer_okc::splitmix64(base_st ^ (static_cast<uint64_t>(lane + 33) * 0xbf58476d1ce4e5b9ULL));
    d_draft_uniforms[static_cast<size_t>(b) * draft_k + lane] = spec_devloop_detail::u64_to_u01_f32(h);
  }
  if (d_verify_uniforms != nullptr && lane < kp1) {
    const uint64_t h = glimmer_okc::splitmix64(base_st ^ (static_cast<uint64_t>(lane + 65) * 0x94d049bb133111ebULL));
    d_verify_uniforms[static_cast<size_t>(b) * kp1 + lane] = spec_devloop_detail::u64_to_u01_f32(h);
  }
  if (lane == 0 && d_rng_state != nullptr) {
    uint64_t st = base_st;
    (void)spec_devloop_detail::next_rng_u64(st);
    d_rng_state[b] = st;
  }
}

// 4d. Merge heterogeneous per-slot SAM bypass drafts into batched draft buffers (`<<<B, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_merge_sam_batch(
    int32_t                     B_slots,
    int32_t                     draft_k,
    const int32_t* __restrict__ d_bypass_flag,     // [B]
    const int32_t* __restrict__ d_sam_draft_toks,  // [B, draft_k]
    const int32_t* __restrict__ d_sam_draft_len,   // [B]
    int32_t*       __restrict__ d_draft_toks,      // [B, draft_k]
    int32_t*       __restrict__ d_draft_len        // [B]
) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  if (d_bypass_flag == nullptr || __ldg(d_bypass_flag + b) == 0) return;
  const int lane = threadIdx.x;
  const int32_t slen = __ldg(d_sam_draft_len + b);
  if (lane < slen && lane < draft_k) {
    d_draft_toks[static_cast<size_t>(b) * draft_k + lane] =
        __ldg(d_sam_draft_toks + static_cast<size_t>(b) * draft_k + lane);
  }
  if (lane == 0 && d_draft_len != nullptr) {
    d_draft_len[b] = (slen > draft_k) ? draft_k : ((slen < 0) ? 0 : slen);
  }
}

// 4e. Exact Online Per-Depth Calibration Proposal Re-Tempering & Sampling (`<<<dim3(B, K), 32>>>`)
// Given DFlash-2 raw top-16 probabilities q_raw = softmax(scores / T), applies per-depth
// calibration tau_d (`q_cal = softmax(log(q_raw) / tau_d) = softmax(scores / (T * tau_d))`)
// and samples d_draft_toks[b, d] ~ q_cal using d_draft_uniforms[b, d].
// Automatically skips slots where d_bypass_flag[b] != 0 (preserving SAM copy drafts).
__global__ __launch_bounds__(32)
void k_glimmer_apply_calib_and_sample(
    const int32_t* __restrict__ d_cand_ids,       // [B, K, K_Q]
    const float*   __restrict__ d_cand_q_raw,     // [B, K, K_Q]
    const float*   __restrict__ d_tau_depth,      // [K] (nullptr -> 1.0f)
    const float*   __restrict__ d_draft_uniforms, // [B, K]
    const int32_t* __restrict__ d_bypass_flag,    // [B] optional
    int32_t                     K,
    int32_t                     K_Q,              // <= 16
    int32_t*       __restrict__ d_draft_toks,     // [B, K]
    float*         __restrict__ d_cand_q_cal      // [B, K, K_Q]
) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t d = static_cast<int32_t>(blockIdx.y);
  const int lane  = threadIdx.x & 31;
  if (d >= K) return;
  if (d_bypass_flag != nullptr && __ldg(d_bypass_flag + b) != 0) return;

  const size_t row_off = (static_cast<size_t>(b) * K + d) * K_Q;
  const float tau = (d_tau_depth != nullptr) ? fmaxf(__ldg(d_tau_depth + d), 0.05f) : 1.0f;
  const float inv_tau = 1.0f / tau;

  const bool    active = (lane < K_Q);
  const int32_t cid    = active ? __ldg(d_cand_ids   + row_off + lane) : -1;
  const float   q_in   = active ? __ldg(d_cand_q_raw + row_off + lane) : 0.0f;
  const bool    valid  = active && (cid >= 0) && (q_in > 0.0f);

  const float log_q_scaled = valid ? (logf(fmaxf(q_in, 1.0e-30f)) * inv_tau) : -FLT_MAX;
  const float max_s = __shfl_sync(0xFFFFFFFFu, glimmer_okc::okc_detail::warp_max_f32(log_q_scaled), 0);
  const double e    = valid ? exp(static_cast<double>(log_q_scaled - max_s)) : 0.0;
  const double z    = __shfl_sync(0xFFFFFFFFu, glimmer_okc::okc_detail::warp_sum_f64(e), 0);
  const float  qc   = (valid && z > 0.0) ? static_cast<float>(e / z) : 0.0f;

  if (active && d_cand_q_cal != nullptr) {
    d_cand_q_cal[row_off + lane] = qc;
  }

  if (d_draft_toks != nullptr && d_draft_uniforms != nullptr) {
    const double cdf = glimmer_okc::okc_detail::warp_incl_scan_f64(static_cast<double>(qc), lane);
    const double u   = static_cast<double>(__ldg(d_draft_uniforms + static_cast<size_t>(b) * K + d));
    const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, valid && (cdf > u));
    const uint32_t val_mask = __ballot_sync(0xFFFFFFFFu, valid);
    int pick = 0;
    if (hit_mask != 0u) {
      pick = __ffs(hit_mask) - 1;
    } else if (val_mask != 0u) {
      pick = 31 - __clz(val_mask);
    }
    const int32_t chosen = __shfl_sync(0xFFFFFFFFu, cid, pick);
    if (lane == 0) {
      d_draft_toks[static_cast<size_t>(b) * K + d] = (chosen >= 0) ? chosen : 0;
    }
  }
}

// 4f. Pack contiguous [anchor, draft_0..K-1] for TargetVerifyFn (`<<<B, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_prep_verify_chain(
    int32_t                     B_slots,
    int32_t                     draft_k,
    int32_t                     vocab_size,
    const int32_t* __restrict__ d_anchor_tok,
    const int32_t* __restrict__ d_draft_toks,
    const int32_t* __restrict__ d_pos0,
    int32_t*       __restrict__ d_prev_pos0,
    int32_t*       __restrict__ d_verify_tokens  // [B, draft_k + 1]
) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  const int lane = threadIdx.x;
  const int32_t kp1 = draft_k + 1;
  if (lane == 0) {
    d_verify_tokens[static_cast<size_t>(b) * kp1 + 0] =
        spec_devloop_detail::clamp_valid_tok(__ldg(d_anchor_tok + b), vocab_size);
    if (d_prev_pos0 && d_pos0) d_prev_pos0[b] = __ldg(d_pos0 + b);
  } else if (lane < kp1) {
    const int32_t dt = __ldg(d_draft_toks + static_cast<size_t>(b) * draft_k + (lane - 1));
    d_verify_tokens[static_cast<size_t>(b) * kp1 + lane] =
        spec_devloop_detail::clamp_valid_tok(dt, vocab_size);
  }
}

// 4g. Pack linear chain [anchor, draft_0..k_eff-1] into GlimmerDFlashTree16View (`<<<B, 32>>>`)
// If `only_when_bypass != 0`, acts as a 10ns no-op whenever d_bypass_flag[b] == 0.
__global__ __launch_bounds__(32)
void k_glimmer_chain_to_tree16(
    int32_t                            B_slots,
    int32_t                            draft_k,
    int32_t                            vocab_size,
    const int32_t* __restrict__        d_anchor_tok,
    const int32_t* __restrict__        d_draft_toks,
    const int32_t* __restrict__        d_draft_len,
    const int32_t* __restrict__        d_bypass_flag,
    int32_t                            only_when_bypass,
    glimmer_okc::GlimmerDFlashTree16View tree) {
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots) return;
  if (only_when_bypass != 0) {
    if (d_bypass_flag == nullptr || __ldg(d_bypass_flag + b) == 0) return;
  }
  const int lane = threadIdx.x;
  if (lane >= kSpecTreeNodes) return;

  int32_t k_eff = draft_k;
  if (d_draft_len != nullptr) {
    const int32_t dl = __ldg(d_draft_len + b);
    if (dl >= 0 && dl < k_eff) k_eff = dl;
  }
  const size_t o = static_cast<size_t>(b) * kSpecTreeNodes + lane;
  if (lane == 0) {
    tree.d_tree_tokens[o] = spec_devloop_detail::clamp_valid_tok(__ldg(d_anchor_tok + b), vocab_size);
    tree.d_tree_parent[o] = -1;
    tree.d_tree_depth[o]  = 0;
    tree.d_tree_mask[o]   = 0x0001u;
  } else if (lane <= k_eff) {
    const int32_t dt = __ldg(d_draft_toks + static_cast<size_t>(b) * draft_k + (lane - 1));
    tree.d_tree_tokens[o] = spec_devloop_detail::clamp_valid_tok(dt, vocab_size);
    tree.d_tree_parent[o] = lane - 1;
    tree.d_tree_depth[o]  = lane;
    tree.d_tree_mask[o]   = static_cast<uint16_t>((1u << (lane + 1)) - 1u);
  } else {
    // Unreachable dummy node (parent = -2 prevents any tree verifier from traversing it)
    tree.d_tree_tokens[o] = 0;
    tree.d_tree_parent[o] = -2;
    tree.d_tree_depth[o]  = 0;
    tree.d_tree_mask[o]   = 0x0001u;
  }
}

// 4g-w5a. Widen Wave 4 uint16_t Tree-16 ancestor masks -> uint64_t (`<<<B, 32>>>`, 0B spills)
__global__ __launch_bounds__(32)
void k_glimmer_widen_tree16_mask_u64(
    const uint16_t* __restrict__ d_src,
    uint64_t*       __restrict__ d_dst,
    int32_t                      B_slots) {
  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (b >= B_slots || lane >= kSpecTreeNodes) return;
  const size_t idx = static_cast<size_t>(b) * kSpecTreeNodes + lane;
  d_dst[idx] = static_cast<uint64_t>(__ldg(d_src + idx));
}

// 4g-w5b. Sort each DFlash-2 step's 16 (q, id) candidates descending by q (`<<<K, 32>>>`, 0B spills!)
// Guarantees column 0 == (p_top1, prim_tok) and column 1 == (p_top2, second_tok) for CascadeDF2!
__global__ __launch_bounds__(32)
void k_glimmer_sort_cand_rows_desc(
    int32_t*       __restrict__ d_cand_ids,   // [K, 16]
    float*         __restrict__ d_cand_q,     // [K, 16]
    const int32_t* __restrict__ d_prim_toks,  // optional [K]
    int32_t                     K) {
  const int32_t s    = static_cast<int32_t>(blockIdx.x);
  const int32_t lane = static_cast<int32_t>(threadIdx.x);
  if (s >= K) return;

  const size_t  row_off = static_cast<size_t>(s) * kSpecMaxCands;
  const int32_t prim_id = (d_prim_toks != nullptr) ? __ldg(d_prim_toks + s) : -1;
  float   my_q  = (lane < kSpecMaxCands) ? d_cand_q[row_off + lane]   : -1.0f;
  int32_t my_id = (lane < kSpecMaxCands) ? d_cand_ids[row_off + lane] : -1;
  if (!isfinite(my_q) || my_id < 0) my_q = -1.0f;
  int32_t my_p  = (lane < kSpecMaxCands && my_id == prim_id && prim_id >= 0) ? 1 : 0;

  auto beats = [](float qa, int32_t pa, int32_t ida, float qb, int32_t pb, int32_t idb) -> bool {
    if (qa != qb) return qa > qb;
    if (pa != pb) return pa > pb;
    return ida < idb;
  };

  #pragma unroll
  for (int k = 2; k <= 16; k <<= 1) {
    #pragma unroll
    for (int j = k >> 1; j > 0; j >>= 1) {
      const float   oq  = __shfl_xor_sync(0xFFFFFFFFu, my_q,  j);
      const int32_t op  = __shfl_xor_sync(0xFFFFFFFFu, my_p,  j);
      const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, my_id, j);
      if (lane < kSpecMaxCands) {
        const bool asc_dir     = ((lane & k) == 0);
        const bool is_lo       = ((lane & j) == 0);
        const bool keep_larger = (asc_dir == is_lo);
        const bool other_wins  = keep_larger
            ? beats(oq, op, oid, my_q, my_p, my_id)
            : beats(my_q, my_p, my_id, oq, op, oid);
        if (other_wins) {
          my_q  = oq;
          my_p  = op;
          my_id = oid;
        }
      }
    }
  }
  if (lane < kSpecMaxCands) {
    d_cand_ids[row_off + lane] = my_id;
    d_cand_q[row_off + lane]   = (my_q < 0.0f) ? 0.0f : my_q;
  }
}

// 4g-w5c. Prepare Hop-2 anchor token + tail Grace SAM poll position (`<<<1, 32>>>`, 0B spills)
__global__ __launch_bounds__(32)
void k_glimmer_cascade_prep_hop2_inputs(
    const int32_t* __restrict__ d_hop1_draft_toks,
    const int32_t* __restrict__ d_pos0,
    int32_t                     hop1_k,
    int32_t                     vocab_size,
    int32_t*       __restrict__ d_hop2_anchor,
    int32_t*       __restrict__ d_hop2_pos0,
    int32_t*       __restrict__ d_cascade_sam_len,
    int32_t*       __restrict__ d_cascade_sam_byp) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t tail_idx = (hop1_k > 0) ? (hop1_k - 1) : 0;
  const int32_t tok = spec_devloop_detail::clamp_valid_tok(d_hop1_draft_toks[tail_idx], vocab_size);
  d_hop2_anchor[0] = tok;
  d_hop2_pos0[0]   = d_pos0[0] + hop1_k;
  if (d_cascade_sam_len) d_cascade_sam_len[0] = 0;
  if (d_cascade_sam_byp) d_cascade_sam_byp[0] = 0;
}

// 4g-w5c2. Zero-cost 1-warp GPU SAM/N-gram tail continuation probe at Hop-1 tail (`<<<1, 32>>>`, 0B spills!)
// Looks up the last 4..8 tokens of Hop-1's primary draft in the slot's on-GPU N-gram table.
// If Grace C2C did not already fill d_cascade_sam_toks and >= min_match_out continuation tokens exist,
// populates d_cascade_sam_toks[0..15] + d_cascade_sam_len[0] so Mode 2 (M32_SAM_EXTEND) fires at 0 ms draft cost!
__global__ __launch_bounds__(32)
void k_glimmer_cascade_gpu_sam_tail_probe(
    GlimmerNgramSamSlotState    st,
    const int32_t* __restrict__ d_hop1_draft_toks,
    int32_t                     hop1_k,
    int32_t                     min_match_out,
    int32_t*       __restrict__ d_cascade_sam_toks,
    int32_t*       __restrict__ d_cascade_sam_len,
    int32_t*       __restrict__ d_cascade_sam_byp) {
  if (blockIdx.x != 0) return;
  const uint32_t lane = threadIdx.x;
  if (!st.valid() || d_hop1_draft_toks == nullptr || d_cascade_sam_toks == nullptr ||
      d_cascade_sam_len == nullptr || hop1_k < 4) {
    return;
  }
  const int32_t min_out = (min_match_out > 1) ? min_match_out : 12;
  if (__ldg(d_cascade_sam_len) >= min_out) return;  // Grace C2C already supplied a longer suffix!

  const uint32_t cur_len = st.hdr->ring_len;
  if (cur_len < static_cast<uint32_t>(min_out) + 4u) return;

  __shared__ int32_t  s_tail[kNgramSamMaxN];
  __shared__ uint32_t s_hash_lo[kNgramSamMaxN + 1];
  __shared__ uint32_t s_tags[kNgramSamMaxN + 1];

  const uint32_t win_start = (cur_len > st.ring_cap) ? (cur_len - st.ring_cap) : 0u;
  const uint32_t min_n     = static_cast<uint32_t>((st.min_ngram > 4) ? st.min_ngram : 4);
  const uint32_t max_n_cap = static_cast<uint32_t>((st.max_ngram < hop1_k) ? st.max_ngram : hop1_k);
  const uint32_t max_n     = (max_n_cap <= static_cast<uint32_t>(kNgramSamMaxN))
      ? max_n_cap : static_cast<uint32_t>(kNgramSamMaxN);
  if (max_n < min_n) return;

  if (lane == 0u) {
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= max_n; ++len) {
      const int32_t tok = __ldg(d_hop1_draft_toks + (hop1_k - static_cast<int32_t>(len)));
      s_tail[len - 1u] = tok;
      acc = ngram_sam_detail::ng_hash_step(acc, tok);
      if (len >= min_n) {
        const uint64_t h = ngram_sam_detail::ng_hash_final(acc, len);
        s_hash_lo[len] = static_cast<uint32_t>(h);
        s_tags[len]    = ngram_sam_detail::ng_tag(h, len);
      }
    }
  }
  __syncwarp();

  uint32_t my_n     = 0u;
  uint32_t my_pos   = 0u;
  uint32_t my_avail = 0u;

  if (lane < 24u) {
    const uint32_t g     = lane >> 2;
    const uint32_t probe = lane & 3u;
    const uint32_t n     = static_cast<uint32_t>(st.min_ngram) + g;
    if (n >= min_n && n <= max_n) {
      const uint32_t idx = ((s_hash_lo[n] & st.ng_mask) + probe) & st.ng_mask;
      const uint64_t ent = st.ng_entries[idx];
      if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
        const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
        if (cand_end >= win_start + (n - 1u) &&
            cand_end + static_cast<uint32_t>(min_out) < cur_len) {
          bool eq = true;
          for (uint32_t j = 0u; j < n; ++j) {
            if (st.ring_toks[(cand_end - j) & st.ring_mask] != s_tail[j]) {
              eq = false;
              break;
            }
          }
          if (eq) {
            const uint32_t av = cur_len - 1u - cand_end;
            my_n     = n;
            my_pos   = cand_end;
            my_avail = (av > 16u) ? 16u : av;
          }
        }
      }
    }
  }

  // Pick longest suffix match (tie-break by most recent ring position)
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const uint32_t on  = __shfl_xor_sync(0xFFFFFFFFu, my_n,     off);
    const uint32_t op  = __shfl_xor_sync(0xFFFFFFFFu, my_pos,   off);
    const uint32_t oav = __shfl_xor_sync(0xFFFFFFFFu, my_avail, off);
    if (on > my_n || (on == my_n && on > 0u && op > my_pos)) {
      my_n     = on;
      my_pos   = op;
      my_avail = oav;
    }
  }

  if (my_n >= min_n && my_avail >= static_cast<uint32_t>(min_out)) {
    if (lane < my_avail && lane < 16u) {
      d_cascade_sam_toks[lane] = st.ring_toks[(my_pos + 1u + lane) & st.ring_mask];
    }
    if (lane == 0u) {
      d_cascade_sam_len[0] = static_cast<int32_t>(my_avail);
      if (d_cascade_sam_byp != nullptr) d_cascade_sam_byp[0] = 1;
    }
  }
}

// 4g-w5d. CascadeDF2 Dispatch + Bypass Linear Tree-16/Tree-32/Tree-64 Builder (`<<<1, 32>>>`, 0B spills!)
// Handles BOTH SAM/Grace bypass (`d_bypass_flag[0] != 0`) AND DFlash-2 gate dispatch
// (`d_bypass_flag[0] == 0`), sets strictly mutually exclusive conditional CUDA Graph handles
// (`h_hop2, h_build_tree32, h_ver16, h_ver32, h_ver64`), enforces non-wasteful WideVerifyPolicy
// thresholds (W=64: dl>=36 strong / dl>=42 general; W=32: dl>=18 strong / dl>=22 general; else W=16),
// and atomically tracks exact step counts `[m16, m32_df2, m32_sam]`.
__global__ __launch_bounds__(32)
void k_glimmer_cascade_dispatch_and_bypass(
    const int32_t*                              __restrict__ d_bypass_flag,
    const int32_t*                              __restrict__ d_anchor_tok,
    const int32_t*                              __restrict__ d_draft_toks,
    int32_t*                                    __restrict__ d_draft_len,
    int32_t                                                  vocab_size,
    int32_t*                                    __restrict__ d_cascade_mode,
    int32_t*                                    __restrict__ d_cascade_target_m,
    int32_t*                                    __restrict__ d_cascade_do_hop2,
    int32_t*                                    __restrict__ d_cascade_do_ver32,
    glimmer_cascade::GlimmerCascadeTree32View                ctree,
    uint64_t*                                   __restrict__ d_cascade_step_counts,
    GlimmerCondHandle_t                                      h_hop2,
    GlimmerCondHandle_t                                      h_build_tree32,
    GlimmerCondHandle_t                                      h_ver16,
    GlimmerCondHandle_t                                      h_ver32,
    GlimmerCondHandle_t                                      h_ver64        = 0,
    const glimmer_grace::GlimmerGracePollMeta*  __restrict__ d_grace_meta   = nullptr,
    const GlimmerNgramSamMeta*                  __restrict__ d_sam_meta     = nullptr,
    int32_t                                                  allow_w64      = 0) {
  if (blockIdx.x != 0) return;
  const int32_t lane   = static_cast<int32_t>(threadIdx.x);
  const int32_t bypass = (d_bypass_flag != nullptr) ? __ldg(d_bypass_flag) : 0;

  if (bypass != 0) {
    int32_t dl = (d_draft_len != nullptr) ? __ldg(d_draft_len) : 0;
    if (dl < 0) dl = 0;
    if (dl > kSpecMaxVerifyNodes - 1) dl = kSpecMaxVerifyNodes - 1;

    int32_t  match_len = 0;
    uint32_t flags     = 0u;
    if (d_grace_meta != nullptr) {
      match_len = __ldg(&d_grace_meta[0].match_len);
      flags     = __ldg(&d_grace_meta[0].flags);
    }
    if (match_len <= 0 && d_sam_meta != nullptr) {
      match_len = __ldg(&d_sam_meta[0].matched_len);
    }

    // Exact WideVerifyPolicy thresholds matching engines/common/neutr_shadow_suffix.h:
    //   - W=64 iff (h_ver64 != 0 || allow_w64 != 0) AND
    //       (dl >= 36 && (from_cursor || match_len >= 5 || WIDE_64)) || (dl >= 42 && match_len >= 4)
    //   - Else W=32 iff
    //       (dl >= 18 && (from_cursor || match_len >= 5 || WIDE_32)) || (dl >= 22 && match_len >= 4)
    //   - Else W=16 (eliminates wasteful dl == 16..17 promotion!)
    const bool from_cursor = ((flags & glimmer_grace::GLIMMER_GRACE_FLAG_FROM_CURSOR) != 0u);
    const bool flag_w64    = ((flags & glimmer_grace::GLIMMER_GRACE_FLAG_WIDE_64) != 0u);
    const bool flag_w32    = ((flags & glimmer_grace::GLIMMER_GRACE_FLAG_WIDE_32) != 0u);
    const bool can_w64     = (h_ver64 != 0) || (allow_w64 != 0);

    const bool want_w64 = can_w64 &&
        ((dl >= 36 && (from_cursor || match_len >= 5 || flag_w64)) ||
         (dl >= 42 && match_len >= 4));
    const bool want_w32 = !want_w64 &&
        ((dl >= 18 && (from_cursor || match_len >= 5 || flag_w32)) ||
         (dl >= 22 && match_len >= 4));

    const int32_t active = want_w64 ? kSpecTree64Nodes
                                    : (want_w32 ? kSpecCascadeNodes : kSpecTreeNodes);
    const int32_t dl_eff = (dl > active - 1) ? (active - 1) : dl;
    const int32_t mode   = (active == kSpecTreeNodes)
        ? static_cast<int32_t>(glimmer_cascade::CascadeMode::M16_TREE16)
        : static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_SAM_EXTEND);

    if (active == kSpecCascadeNodes) {
      // W=32 Grace C2C suffix bypass: build exact 32-node linear tree for h_ver32!
      const int32_t anchor = spec_devloop_detail::clamp_valid_tok(__ldg(d_anchor_tok), vocab_size);
      int32_t  tok_o = 0;
      int32_t  par_o = -1;
      int32_t  dep_o = 0;
      uint64_t msk_o = 0ULL;
      if (lane == 0) {
        tok_o = anchor;
        par_o = -1;
        dep_o = 0;
        msk_o = 1ULL;
      } else if (lane <= dl_eff) {
        tok_o = spec_devloop_detail::clamp_valid_tok(__ldg(d_draft_toks + (lane - 1)), vocab_size);
        par_o = lane - 1;
        dep_o = lane;
        msk_o = ((1ULL << (lane + 1)) - 1ULL) & 0xFFFFFFFFULL;
      } else {
        tok_o = 0;
        par_o = -2;
        dep_o = 0;
        msk_o = 1ULL | (1ULL << lane);
      }
      ctree.d_tree_tokens[lane] = tok_o;
      ctree.d_tree_parent[lane] = par_o;
      ctree.d_tree_depth[lane]  = dep_o;
      ctree.d_tree_mask[lane]   = msk_o;
      if (ctree.d_tree_pos_offset) ctree.d_tree_pos_offset[lane] = dep_o;
    }

    if (lane == 0) {
      if (d_draft_len)           d_draft_len[0]           = dl_eff;
      if (ctree.d_active_nodes)  ctree.d_active_nodes[0]  = (active == kSpecCascadeNodes) ? (dl_eff + 1) : kSpecTreeNodes;
      if (ctree.d_hop1_tail_nid) ctree.d_hop1_tail_nid[0] = (dl_eff < kSpecMaxDraftK) ? dl_eff : kSpecMaxDraftK;
      if (d_cascade_mode)        d_cascade_mode[0]        = mode;
      if (d_cascade_target_m)    d_cascade_target_m[0]    = active;
      if (d_cascade_do_hop2)     d_cascade_do_hop2[0]     = 0;
      if (d_cascade_do_ver32)    d_cascade_do_ver32[0]    = (active == kSpecCascadeNodes) ? 1 : 0;
      if (d_cascade_step_counts) {
        spec_devloop_detail::atomic_add_u64(d_cascade_step_counts + mode, 1ULL);
      }
#if GLIMMER_HAS_COND_GRAPH
      if (h_hop2         != 0) cudaGraphSetConditional(h_hop2,         0u);
      if (h_build_tree32 != 0) cudaGraphSetConditional(h_build_tree32, 0u);
      if (h_ver16        != 0) cudaGraphSetConditional(h_ver16,        (active == kSpecTreeNodes)    ? 1u : 0u);
      if (h_ver32        != 0) cudaGraphSetConditional(h_ver32,        (active == kSpecCascadeNodes) ? 1u : 0u);
      if (h_ver64        != 0) cudaGraphSetConditional(h_ver64,        (active == kSpecTree64Nodes)  ? 1u : 0u);
#else
      (void)h_hop2; (void)h_build_tree32; (void)h_ver16; (void)h_ver32; (void)h_ver64;
#endif
    }
  } else if (lane == 0) {
    int32_t mode = (d_cascade_mode != nullptr) ? d_cascade_mode[0] : 0;
    if (mode < 0 || mode > 2) mode = 0;
    const uint32_t do_hop2  = (mode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_CASCADE_DF2)) ? 1u : 0u;
    const uint32_t do_ver32 = (mode != static_cast<int32_t>(glimmer_cascade::CascadeMode::M16_TREE16)) ? 1u : 0u;
    if (d_draft_len)        d_draft_len[0]        = do_ver32 ? (kSpecCascadeNodes - 1) : kSpecMaxDraftK;
    if (d_cascade_target_m) d_cascade_target_m[0] = do_ver32 ? kSpecCascadeNodes : kSpecTreeNodes;
    if (d_cascade_step_counts) {
      spec_devloop_detail::atomic_add_u64(d_cascade_step_counts + mode, 1ULL);
    }
#if GLIMMER_HAS_COND_GRAPH
    if (h_hop2         != 0) cudaGraphSetConditional(h_hop2,         do_hop2);
    if (h_build_tree32 != 0) cudaGraphSetConditional(h_build_tree32, do_ver32);
    if (h_ver16        != 0) cudaGraphSetConditional(h_ver16,        1u - do_ver32);
    if (h_ver32        != 0) cudaGraphSetConditional(h_ver32,        do_ver32);
    if (h_ver64        != 0) cudaGraphSetConditional(h_ver64,        0u);
#else
    (void)h_hop2; (void)h_build_tree32; (void)h_ver16; (void)h_ver32; (void)h_ver64;
#endif
  }
}

// 4g-w5e. Count standard non-cascade M=16 step in Wave 5 & HyperFlash telemetry (`<<<1, 32>>>`, 0B spills)
__global__ __launch_bounds__(32)
void k_glimmer_cascade_count_m16(
    uint64_t* __restrict__ d_cascade_step_counts,
    uint64_t* __restrict__ d_hf_step_counts = nullptr) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    if (d_cascade_step_counts != nullptr) {
      spec_devloop_detail::atomic_add_u64(d_cascade_step_counts + 0, 1ULL);
    }
    if (d_hf_step_counts != nullptr) {
      spec_devloop_detail::atomic_add_u64(d_hf_step_counts + 0, 1ULL);
    }
  }
}

// 4g-hf1. Prepare Hop-N anchor & RoPE offset (pos0 + pos_offset) (`<<<1, 32>>>`, 0B spills)
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_prep_hop_inputs(
    const int32_t* __restrict__ d_prev_draft_toks,
    const int32_t* __restrict__ d_pos0,
    int32_t                     prev_k,
    int32_t                     pos_offset,
    int32_t                     vocab_size,
    int32_t*       __restrict__ d_next_anchor,
    int32_t*       __restrict__ d_next_pos0,
    int32_t*       __restrict__ d_hf_sam_len = nullptr,
    int32_t*       __restrict__ d_hf_sam_byp = nullptr) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t tail_idx = (prev_k > 0) ? (prev_k - 1) : 0;
  const int32_t tok = spec_devloop_detail::clamp_valid_tok(d_prev_draft_toks[tail_idx], vocab_size);
  d_next_anchor[0] = tok;
  d_next_pos0[0]   = d_pos0[0] + pos_offset;
  if (d_hf_sam_len) d_hf_sam_len[0] = 0;
  if (d_hf_sam_byp) d_hf_sam_byp[0] = 0;
}

// 4g-hf2. Zero-cost 1-warp GPU SAM/N-gram tail probe at Hop-1 tail (`<<<1, 32>>>`, 0B spills).
// Probes BOTH per-slot `st` AND optional `shared_state` (`sam_shared_slot`, e.g. `spec_draft_hint`)
// and extracts up to 48 continuation tokens for `M64_SAM_EXTEND`.
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_gpu_sam_tail_probe(
    GlimmerNgramSamSlotState                     st,
    const GlimmerNgramSamSlotState* __restrict__ shared_state,
    const int32_t*                  __restrict__ d_hop1_draft_toks,
    int32_t                                      hop1_k,
    int32_t                                      min_match_out,
    int32_t*                        __restrict__ d_hf_sam_toks,  // [48]
    int32_t*                        __restrict__ d_hf_sam_len,   // [1]
    int32_t*                        __restrict__ d_hf_sam_byp) { // [1]
  if (blockIdx.x != 0) return;
  const uint32_t lane = threadIdx.x;
  if (d_hop1_draft_toks == nullptr || d_hf_sam_toks == nullptr ||
      d_hf_sam_len == nullptr || hop1_k < 4) {
    return;
  }
  const int32_t min_out = (min_match_out > 1) ? min_match_out : 12;
  if (__ldg(d_hf_sam_len) >= 48) return;

  __shared__ int32_t  s_tail[kNgramSamMaxN];
  __shared__ uint32_t s_hash_lo[kNgramSamMaxN + 1];
  __shared__ uint32_t s_tags[kNgramSamMaxN + 1];

  const uint32_t min_n = 4u;
  const uint32_t max_n = (static_cast<uint32_t>(hop1_k) < static_cast<uint32_t>(kNgramSamMaxN))
      ? static_cast<uint32_t>(hop1_k) : static_cast<uint32_t>(kNgramSamMaxN);
  if (max_n < min_n) return;

  if (lane == 0u) {
    uint64_t acc = 0ULL;
    for (uint32_t len = 1u; len <= max_n; ++len) {
      const int32_t tok = __ldg(d_hop1_draft_toks + (hop1_k - static_cast<int32_t>(len)));
      s_tail[len - 1u] = tok;
      acc = ngram_sam_detail::ng_hash_step(acc, tok);
      if (len >= min_n) {
        const uint64_t h = ngram_sam_detail::ng_hash_final(acc, len);
        s_hash_lo[len] = static_cast<uint32_t>(h);
        s_tags[len]    = ngram_sam_detail::ng_tag(h, len);
      }
    }
  }
  __syncwarp();

  uint32_t best_n     = 0u;
  uint32_t best_pos   = 0u;
  uint32_t best_avail = 0u;
  int32_t  best_src   = 0;  // 0=none, 1=slot, 2=shared

  // Extract scalar fields directly into registers (no local struct copy or address-taken
  // reference -> 0B stack spills on sm_86/sm_89/sm_120a/sm_121a!).
  const bool has_sh = (shared_state != nullptr);
  #pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass == 1 && !has_sh) continue;
    const bool                   c_valid = (pass == 0) ? st.valid()     : shared_state->valid();
    const GlimmerNgramSamSlotHeader* c_hdr = (pass == 0) ? st.hdr       : shared_state->hdr;
    if (!c_valid) continue;
    if (pass == 1 && st.valid() && c_hdr == st.hdr) continue;
    const uint32_t cur_len = c_hdr->ring_len;
    if (cur_len < static_cast<uint32_t>(min_out) + min_n) continue;
    const uint32_t        c_ring_cap   = (pass == 0) ? st.ring_cap    : shared_state->ring_cap;
    const uint32_t        c_ring_mask  = (pass == 0) ? st.ring_mask   : shared_state->ring_mask;
    const int32_t*        c_ring_toks  = (pass == 0) ? st.ring_toks   : shared_state->ring_toks;
    const uint32_t        c_ng_mask    = (pass == 0) ? st.ng_mask     : shared_state->ng_mask;
    const uint64_t*       c_ng_entries = (pass == 0) ? st.ng_entries  : shared_state->ng_entries;
    const int32_t         c_min_ngram  = (pass == 0) ? st.min_ngram   : shared_state->min_ngram;
    const uint32_t win_start = (cur_len > c_ring_cap) ? (cur_len - c_ring_cap) : 0u;

    uint32_t my_n = 0u, my_pos = 0u, my_av = 0u;
    if (lane < 24u) {
      const uint32_t g     = lane >> 2;
      const uint32_t probe = lane & 3u;
      const uint32_t n     = static_cast<uint32_t>(c_min_ngram) + g;
      if (n >= min_n && n <= max_n) {
        const uint32_t idx = ((s_hash_lo[n] & c_ng_mask) + probe) & c_ng_mask;
        const uint64_t ent = c_ng_entries[idx];
        if (ngram_sam_detail::ng_unpack_tag(ent) == s_tags[n]) {
          const uint32_t cand_end = ngram_sam_detail::ng_unpack_pos(ent);
          if (cand_end >= win_start + (n - 1u) &&
              cand_end + static_cast<uint32_t>(min_out) < cur_len) {
            bool eq = true;
            for (uint32_t j = 0u; j < n; ++j) {
              const int32_t rt = c_ring_toks[(cand_end - j) & c_ring_mask];
              if (rt < 0 || rt != s_tail[j]) {
                eq = false;
                break;
              }
            }
            if (eq) {
              const uint32_t raw_av = cur_len - 1u - cand_end;
              const uint32_t cap_av = (raw_av > 48u) ? 48u : raw_av;
              uint32_t av = 0u;
              while (av < cap_av) {
                if (c_ring_toks[(cand_end + 1u + av) & c_ring_mask] < 0) break;
                ++av;
              }
              if (av >= static_cast<uint32_t>(min_out)) {
                my_n   = n;
                my_pos = cand_end;
                my_av  = av;
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t on  = __shfl_xor_sync(0xFFFFFFFFu, my_n,   off);
      const uint32_t op  = __shfl_xor_sync(0xFFFFFFFFu, my_pos, off);
      const uint32_t oav = __shfl_xor_sync(0xFFFFFFFFu, my_av,  off);
      if (on > my_n || (on == my_n && on > 0u && (oav > my_av || (oav == my_av && op > my_pos)))) {
        my_n   = on;
        my_pos = op;
        my_av  = oav;
      }
    }
    if (my_n >= min_n && my_av >= static_cast<uint32_t>(min_out)) {
      if (my_av > best_avail || (my_av == best_avail && my_n > best_n)) {
        best_n     = my_n;
        best_pos   = my_pos;
        best_avail = my_av;
        best_src   = (pass == 0) ? 1 : 2;
      }
    }
  }

  const int32_t existing_len = __ldg(d_hf_sam_len);
  if (best_src != 0 && static_cast<int32_t>(best_avail) > existing_len) {
    const int32_t* const win_ring_toks = (best_src == 1) ? st.ring_toks : shared_state->ring_toks;
    const uint32_t       win_ring_mask = (best_src == 1) ? st.ring_mask : shared_state->ring_mask;
    if (lane < best_avail && lane < 32u) {
      d_hf_sam_toks[lane] = win_ring_toks[(best_pos + 1u + lane) & win_ring_mask];
    }
    if ((lane + 32u) < best_avail && (lane + 32u) < 48u) {
      d_hf_sam_toks[lane + 32u] = win_ring_toks[(best_pos + 1u + lane + 32u) & win_ring_mask];
    }
    if (lane == 0u) {
      d_hf_sam_len[0] = static_cast<int32_t>(best_avail);
      if (d_hf_sam_byp != nullptr) d_hf_sam_byp[0] = 1;
    }
  }
}

// 4g-hf3. Zero-cost SAM bypass extension up to 63 tokens (`<<<1, 32>>>`, 0B spills).
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_sam64_extend_bypass(
    GlimmerNgramSamSlotState                     st,
    const GlimmerNgramSamSlotState* __restrict__ shared_state,
    const GlimmerNgramSamMeta*      __restrict__ d_sam_meta,
    const int32_t*                  __restrict__ d_bypass_flag,
    int32_t*                        __restrict__ d_draft_toks,
    int32_t*                        __restrict__ d_draft_len) {
  if (blockIdx.x != 0) return;
  const uint32_t lane = threadIdx.x;
  if (d_sam_meta == nullptr || d_bypass_flag == nullptr ||
      d_draft_toks == nullptr || d_draft_len == nullptr) {
    return;
  }
  if (__ldg(d_bypass_flag) == 0) return;
  const GlimmerNgramSamMeta m = d_sam_meta[0];
  if (m.bypass_dflash == 0 || m.avail_cont <= 15u) return;

  const bool from_sh = (m.source == GLIMMER_SRC_SHARED);
  GlimmerNgramSamSlotState src = st;
  if (from_sh) {
    if (shared_state == nullptr) return;
    src = *shared_state;
  }
  if (!src.valid()) return;

  const uint32_t raw_want = (m.avail_cont > 63u) ? 63u : m.avail_cont;
  const uint32_t cur_dl = static_cast<uint32_t>(max(__ldg(d_draft_len), 0));
  if (raw_want <= cur_dl) return;

  const uint32_t i0 = lane;
  const uint32_t i1 = lane + 32u;
  const int32_t t0 = (i0 < raw_want) ? src.ring_toks[(m.match_end_pos + 1u + i0) & src.ring_mask] : 0;
  const int32_t t1 = (i1 < raw_want) ? src.ring_toks[(m.match_end_pos + 1u + i1) & src.ring_mask] : 0;
  const uint32_t s0 = __ballot_sync(0xFFFFFFFFu, (i0 < raw_want) && (t0 < 0));
  const uint32_t s1 = __ballot_sync(0xFFFFFFFFu, (i1 < raw_want) && (t1 < 0));
  uint32_t want = raw_want;
  if (s0 != 0u)      want = static_cast<uint32_t>(__ffs(s0) - 1);
  else if (s1 != 0u) want = 32u + static_cast<uint32_t>(__ffs(s1) - 1);
  if (want <= cur_dl) return;

  if (i0 < want) d_draft_toks[i0] = t0;
  if (i1 < want) d_draft_toks[i1] = t1;
  if (lane == 0u) d_draft_len[0] = static_cast<int32_t>(want);
}

// 4g-hf4. Hyper-Flash Post-Hop-1 Conditional Gate Dispatch (`<<<1, 32>>>`, 0B spills).
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_dispatch_hop1(
    const int32_t* __restrict__ d_bypass_flag,
    const int32_t* __restrict__ d_hf_continue,
    GlimmerCondHandle_t         h_hop2,
    GlimmerCondHandle_t         h_hop3,
    GlimmerCondHandle_t         h_hop4) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const bool bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0);
  const uint32_t do_h2 = (!bypassed && d_hf_continue != nullptr && __ldg(d_hf_continue) != 0) ? 1u : 0u;
#if GLIMMER_HAS_COND_GRAPH
  if (h_hop2 != 0) cudaGraphSetConditional(h_hop2, do_h2);
  if (h_hop3 != 0) cudaGraphSetConditional(h_hop3, 0u);
  if (h_hop4 != 0) cudaGraphSetConditional(h_hop4, 0u);
#else
  (void)do_h2; (void)h_hop2; (void)h_hop3; (void)h_hop4;
#endif
}

// 4g-hf5. Hyper-Flash Final Mode Dispatch + SAM-64 Bypass Tree Builder (`<<<1, 32>>>`, 0B spills).
__global__ __launch_bounds__(32)
void k_glimmer_hyperflash_dispatch_final(
    const int32_t*                              __restrict__ d_bypass_flag,
    const int32_t*                              __restrict__ d_anchor_tok,
    const int32_t*                              __restrict__ d_draft_toks,
    int32_t*                                    __restrict__ d_draft_len,
    int32_t                                                  vocab_size,
    int32_t*                                    __restrict__ d_hf_mode,
    int32_t*                                    __restrict__ d_hf_target_m,
    glimmer_hyperflash::GlimmerHyperFlashTree64View          hftree,
    uint64_t*                                   __restrict__ d_hf_step_counts,      // [6]
    uint64_t*                                   __restrict__ d_cascade_step_counts, // [3]
    GlimmerCondHandle_t                                      h_build_t64,
    GlimmerCondHandle_t                                      h_ver16,
    GlimmerCondHandle_t                                      h_ver32,
    GlimmerCondHandle_t                                      h_ver48,
    GlimmerCondHandle_t                                      h_ver64) {
  if (blockIdx.x != 0) return;
  const int lane = threadIdx.x & 31;
  const bool bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0);

  if (bypassed) {
    int32_t dl = (d_draft_len != nullptr) ? __ldg(d_draft_len) : 0;
    if (dl < 0) dl = 0;
    if (dl > 63) dl = 63;

    int32_t active = 16;
    int32_t mode   = static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M16_1HOP);
    if (dl > 31) {
      active = 64;
      mode   = static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M64_SAM_EXTEND);
    } else if (dl > 15) {
      active = 32;
      mode   = static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M32_SAM_EXTEND);
    }

    if (active > 16) {
      const int32_t anchor = spec_devloop_detail::clamp_valid_tok(__ldg(d_anchor_tok), vocab_size);
      #pragma unroll
      for (int pass = 0; pass < 2; ++pass) {
        const int32_t idx = lane + (pass << 5);
        int32_t  tok_o = 0;
        int32_t  par_o = -1;
        int32_t  dep_o = 0;
        uint64_t msk_o = 0ULL;
        if (idx == 0) {
          tok_o = anchor;
          par_o = -1;
          dep_o = 0;
          msk_o = 1ULL;
        } else if (idx <= dl && idx < active) {
          tok_o = spec_devloop_detail::clamp_valid_tok(__ldg(d_draft_toks + (idx - 1)), vocab_size);
          par_o = idx - 1;
          dep_o = idx;
          msk_o = glimmer_hyperflash::prefix_mask_u64(idx + 1);
        } else if (idx < active) {
          tok_o = 0;
          par_o = -2;
          dep_o = 0;
          msk_o = 1ULL | (1ULL << idx);
        }
        hftree.d_tree_tokens[idx] = tok_o;
        hftree.d_tree_parent[idx] = par_o;
        hftree.d_tree_depth[idx]  = dep_o;
        hftree.d_tree_mask[idx]   = msk_o;
        if (hftree.d_tree_pos_offset) hftree.d_tree_pos_offset[idx] = dep_o;
      }
    }

    if (lane == 0) {
      if (hftree.d_active_nodes) hftree.d_active_nodes[0] = active;
      if (d_hf_mode)             d_hf_mode[0]             = mode;
      if (d_hf_target_m)         d_hf_target_m[0]         = active;
      if (d_hf_step_counts) {
        spec_devloop_detail::atomic_add_u64(d_hf_step_counts + mode, 1ULL);
      }
      if (d_cascade_step_counts) {
        const int32_t w5_b = (active > 16) ? 2 : 0;
        spec_devloop_detail::atomic_add_u64(d_cascade_step_counts + w5_b, 1ULL);
      }
#if GLIMMER_HAS_COND_GRAPH
      if (h_build_t64 != 0) cudaGraphSetConditional(h_build_t64, 0u);
      if (h_ver16     != 0) cudaGraphSetConditional(h_ver16,     (active == 16) ? 1u : 0u);
      if (h_ver32     != 0) cudaGraphSetConditional(h_ver32,     (active == 32) ? 1u : 0u);
      if (h_ver48     != 0) cudaGraphSetConditional(h_ver48,     0u);
      if (h_ver64     != 0) cudaGraphSetConditional(h_ver64,     (active == 64) ? 1u : 0u);
#else
      (void)h_build_t64; (void)h_ver16; (void)h_ver32; (void)h_ver48; (void)h_ver64;
#endif
    }
  } else if (lane == 0) {
    int32_t mode = (d_hf_mode != nullptr) ? d_hf_mode[0] : 0;
    if (mode < 0 || mode >= glimmer_hyperflash::kNumHyperFlashModes) mode = 0;
    const int32_t active = glimmer_hyperflash::mode_target_m(mode);
    if (d_hf_target_m) d_hf_target_m[0] = active;
    if (d_draft_len)   d_draft_len[0]   = active - 1;

    if (d_hf_step_counts) {
      spec_devloop_detail::atomic_add_u64(d_hf_step_counts + mode, 1ULL);
    }
    if (d_cascade_step_counts) {
      int32_t w5_b = 0;
      if (mode == static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M32_SAM_EXTEND) ||
          mode == static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M64_SAM_EXTEND)) {
        w5_b = 2;
      } else if (mode != static_cast<int32_t>(glimmer_hyperflash::HyperFlashMode::M16_1HOP)) {
        w5_b = 1;
      }
      spec_devloop_detail::atomic_add_u64(d_cascade_step_counts + w5_b, 1ULL);
    }
#if GLIMMER_HAS_COND_GRAPH
    if (h_build_t64 != 0) cudaGraphSetConditional(h_build_t64, (active > 16)  ? 1u : 0u);
    if (h_ver16     != 0) cudaGraphSetConditional(h_ver16,     (active == 16) ? 1u : 0u);
    if (h_ver32     != 0) cudaGraphSetConditional(h_ver32,     (active == 32) ? 1u : 0u);
    if (h_ver48     != 0) cudaGraphSetConditional(h_ver48,     (active == 48) ? 1u : 0u);
    if (h_ver64     != 0) cudaGraphSetConditional(h_ver64,     (active == 64) ? 1u : 0u);
#else
    (void)h_build_t64; (void)h_ver16; (void)h_ver32; (void)h_ver48; (void)h_ver64;
#endif
  }
}

// 4g-w5f. Guarded CascadeDF2 telemetry EMA update (`<<<1, 32>>>`, zero host sync, graph safe)
__global__ __launch_bounds__(32)
void k_glimmer_cascade_telemetry_update_guarded(
    glimmer_cascade::CascadeLatencyModel* __restrict__ d_lat,
    const uint64_t*                       __restrict__ d_ts,
    const int32_t*                        __restrict__ d_bypass_flag,
    uint32_t*                             __restrict__ d_obs_counts,
    int32_t                                            is_ver32,
    float                                              min_unmeasured_ratio) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || d_lat == nullptr || d_ts == nullptr || d_obs_counts == nullptr) {
    return;
  }
  const uint64_t t_end = glimmer_cascade::cascade_read_globaltimer_ns();
  if (t_end == 0ULL) return;
  const bool bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag) != 0);
  float obs_draft = 0.0f;
  if (!bypassed && d_ts[0] > 0ULL && d_ts[1] > d_ts[0]) {
    obs_draft = static_cast<float>(d_ts[1] - d_ts[0]) * 1.0e-6f;
  }
  float obs_ver16 = 0.0f;
  float obs_ver32 = 0.0f;
  if (d_ts[2] > 0ULL && t_end > d_ts[2]) {
    const float ver_ms = static_cast<float>(t_end - d_ts[2]) * 1.0e-6f;
    if (is_ver32 != 0) obs_ver32 = ver_ms;
    else               obs_ver16 = ver_ms;
  }
  cascade_update_lat_ema_guarded(
      d_lat->t_draft_ms, d_lat->t_ver16_ms, d_lat->t_ver32_ms, d_lat->ema_alpha,
      d_obs_counts[0], d_obs_counts[1], d_obs_counts[2],
      obs_draft, obs_ver16, obs_ver32, min_unmeasured_ratio);
}

// 4g-w5g. Guarded M=32 promotion filter run immediately after k_glimmer_cascade_gate_eval (`<<<1, 32>>>`)
__global__ __launch_bounds__(32)
void k_glimmer_cascade_guard_m32(
    const glimmer_cascade::CascadeGateStats*    __restrict__ d_stats,
    const glimmer_cascade::CascadeLatencyModel* __restrict__ d_lat,
    const uint32_t*                             __restrict__ d_obs_counts,
    const int32_t*                              __restrict__ d_out_count,
    const int32_t*                              __restrict__ d_max_new_tokens,
    int32_t                                                  max_new_imm,
    int32_t                                                  allow_m32,
    float                                                    hyst_margin,
    float                                                    min_ratio,
    float                                                    min_p_tail,
    float                                                    min_e1,
    float                                                    sam_accept_prior,
    int32_t                                                  sam_min_match_len,
    uint32_t                                                 min_warmup_m16,
    int32_t*                                    __restrict__ d_cascade_mode,
    int32_t*                                    __restrict__ d_cascade_target_m,
    int32_t*                                    __restrict__ d_cascade_do_hop2,
    int32_t*                                    __restrict__ d_cascade_do_ver32,
    glimmer_cascade::CascadeGateStats*          __restrict__ d_stats_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0 || d_stats == nullptr || d_cascade_mode == nullptr) return;
  const glimmer_cascade::CascadeGateStats st = d_stats[0];
  const float t_draft = (d_lat != nullptr) ? d_lat->t_draft_ms : 2.2f;
  const float t_ver16 = (d_lat != nullptr) ? d_lat->t_ver16_ms : 11.5f;
  const float t_ver32 = (d_lat != nullptr) ? d_lat->t_ver32_ms : 17.5f;
  const uint32_t m16_obs = (d_obs_counts != nullptr) ? d_obs_counts[0] : 0u;
  const uint32_t m32_obs = (d_obs_counts != nullptr) ? d_obs_counts[1] : 0u;
  int32_t rem_tokens = -1;
  const int32_t max_new = (d_max_new_tokens != nullptr) ? __ldg(d_max_new_tokens) : max_new_imm;
  if (max_new > 0 && d_out_count != nullptr) {
    rem_tokens = max_new - d_out_count[0];
    if (rem_tokens < 0) rem_tokens = 0;
  }
  const int32_t final_mode = cascade_eval_m32_guard(
      st.mode, st.e1, st.e2_est, st.s_tail, st.p_tail, st.sam_match_len,
      t_draft, t_ver16, t_ver32, m16_obs, m32_obs, rem_tokens,
      allow_m32 != 0, hyst_margin, min_ratio, min_p_tail, min_e1,
      sam_accept_prior, sam_min_match_len, min_warmup_m16);
  const int32_t target_m = (final_mode == 0) ? 16 : 32;
  const int32_t do_hop2  = (final_mode == static_cast<int32_t>(glimmer_cascade::CascadeMode::M32_CASCADE_DF2)) ? 1 : 0;
  const int32_t do_ver32 = (target_m == 32) ? 1 : 0;
  d_cascade_mode[0] = final_mode;
  if (d_cascade_target_m != nullptr) d_cascade_target_m[0] = target_m;
  if (d_cascade_do_hop2  != nullptr) d_cascade_do_hop2[0]  = do_hop2;
  if (d_cascade_do_ver32 != nullptr) d_cascade_do_ver32[0] = do_ver32;
  if (d_stats_out != nullptr) {
    d_stats_out[0].mode          = final_mode;
    d_stats_out[0].target_m      = target_m;
    d_stats_out[0].do_hop2_draft = do_hop2;
  }
}

// 4g-w8a. Exact Speculative Provisional-Prefix Penalties & logit_bias (`<<<n_verify, 128>>>`, 0.0 KL)
// Handles BOTH linear chains (d_tree_parent == nullptr) AND arbitrary DAG trees up to M=64
// (Tree-16, Cascade Tree-32, OmniTrie-64) by tracking exact root-to-node ancestor counts!
__global__ __launch_bounds__(128, 8)
void k_glimmer_apply_spec_penalties_exact(
    float*                                             __restrict__ d_logits,
    const glimmer_penalties::GlimmerSlotPenaltyConfig* __restrict__ d_slot_cfgs,
    const int32_t*                                     __restrict__ d_hist_tokens,
    const int32_t*                                     __restrict__ d_hist_counts,
    const int32_t*                                     __restrict__ d_bias_tokens,
    const float*                                       __restrict__ d_bias_vals,
    const int32_t*                                     __restrict__ d_verify_tokens,
    const int32_t*                                     __restrict__ d_tree_parent,
    int32_t                                                         slot_id,
    int32_t                                                         num_slots,
    int32_t                                                         n_verify,
    int32_t                                                         vocab_size,
    int32_t                                                         include_root_in_prefix) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_verify || d_logits == nullptr || d_slot_cfgs == nullptr ||
      slot_id < 0 || slot_id >= num_slots) {
    return;
  }
  const glimmer_penalties::GlimmerSlotPenaltyConfig cfg = d_slot_cfgs[slot_id];
  if (glimmer_penalties::is_slot_penalty_neutral(cfg)) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  float* logits_row = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
  const bool has_hist_pen = (cfg.repeat_penalty > 0.0f && cfg.repeat_penalty != 1.0f) ||
                            (cfg.presence_penalty != 0.0f) ||
                            (cfg.frequency_penalty != 0.0f);

  __shared__ int32_t  s_spec_tok[kSpecMaxVerifyNodes];
  __shared__ int32_t  s_spec_len;
  __shared__ uint32_t s_spec_seen_lo;
  __shared__ uint32_t s_spec_seen_hi;
  __shared__ uint64_t s_spec_bloom_a;
  __shared__ uint64_t s_spec_bloom_b;
  __shared__ alignas(16) int32_t s_bias_tok[glimmer_penalties::kMaxLogitBias];
  __shared__ float               s_bias_val[glimmer_penalties::kMaxLogitBias];

  const int32_t nb = (cfg.n_bias > 0 && d_bias_tokens != nullptr && d_bias_vals != nullptr)
                         ? ((cfg.n_bias > glimmer_penalties::kMaxLogitBias)
                                ? glimmer_penalties::kMaxLogitBias : cfg.n_bias)
                         : 0;
  if (nb > 0 && tid < glimmer_penalties::kMaxLogitBias) {
    s_bias_tok[tid] = (tid < nb) ? __ldg(d_bias_tokens + cfg.bias_offset + tid) : -1;
    s_bias_val[tid] = (tid < nb) ? __ldg(d_bias_vals + cfg.bias_offset + tid) : 0.0f;
  }

  if (tid == 0) {
    s_spec_len     = 0;
    s_spec_seen_lo = 0u;
    s_spec_seen_hi = 0u;
    s_spec_bloom_a = 0ULL;
    s_spec_bloom_b = 0ULL;
    if (has_hist_pen && d_verify_tokens != nullptr) {
      const int32_t plen = collect_spec_provisional_prefix(
          row, n_verify, d_verify_tokens, d_tree_parent,
          include_root_in_prefix != 0, s_spec_tok);
      s_spec_len = plen;
      if (plen > 0) {
        uint64_t ba = 0ULL;
        uint64_t bb = 0ULL;
        for (int32_t p = 0; p < plen; ++p) {
          const uint32_t u = static_cast<uint32_t>(s_spec_tok[p]);
          ba |= 1ULL << (u & 63u);
          bb |= 1ULL << ((u >> 6) & 63u);
        }
        s_spec_bloom_a = ba;
        s_spec_bloom_b = bb;
      }
    }
  }
  __syncthreads();

  const int32_t spec_len = s_spec_len;
  if (spec_len < 0) return;  // dummy padding tree node

  const uint64_t reg_bloom_a = s_spec_bloom_a;
  const uint64_t reg_bloom_b = s_spec_bloom_b;
  uint32_t lane_seen_lo = 0u;
  uint32_t lane_seen_hi = 0u;

  if (has_hist_pen && cfg.n_hist_unique > 0 && d_hist_tokens != nullptr && d_hist_counts != nullptr) {
    const int32_t* htok = d_hist_tokens + cfg.hist_offset;
    const int32_t* hcnt = d_hist_counts + cfg.hist_offset;
    const int32_t  n_u  = cfg.n_hist_unique;
    const int32_t  rot  = (spec_len > 0) ? ((row * 32) % n_u) : 0;

    for (int32_t base = tid; base < n_u; base += static_cast<int32_t>(blockDim.x)) {
      int32_t idx = base + rot;
      if (idx >= n_u) idx -= n_u;
      const int32_t tok = htok[idx];
      if (tok < 0 || tok >= vocab_size) continue;
      int32_t cnt = hcnt[idx];

      if (spec_len > 0) {
        const uint32_t u = static_cast<uint32_t>(tok);
        if ((((reg_bloom_a >> (u & 63u)) & (reg_bloom_b >> ((u >> 6) & 63u))) & 1ULL) != 0ULL) {
          for (int32_t p = 0; p < spec_len; ++p) {
            if (s_spec_tok[p] == tok) {
              ++cnt;
              if (p < 32) lane_seen_lo |= (1u << p);
              else        lane_seen_hi |= (1u << (p - 32));
            }
          }
        }
      }

      if (cnt > 0) {
        logits_row[tok] = glimmer_penalties::detail::apply_hist_penalties_exact(
            logits_row[tok], cnt,
            cfg.repeat_penalty, cfg.frequency_penalty, cfg.presence_penalty);
      }
    }
  }

  if (has_hist_pen && spec_len > 0) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lane_seen_lo |= __shfl_xor_sync(0xFFFFFFFFu, lane_seen_lo, off);
      lane_seen_hi |= __shfl_xor_sync(0xFFFFFFFFu, lane_seen_hi, off);
    }
    if ((tid & 31) == 0) {
      if (lane_seen_lo != 0u) atomicOr(&s_spec_seen_lo, lane_seen_lo);
      if (lane_seen_hi != 0u) atomicOr(&s_spec_seen_hi, lane_seen_hi);
    }
    __syncthreads();

    const uint32_t seen_lo = s_spec_seen_lo;
    const uint32_t seen_hi = s_spec_seen_hi;
    if (tid < spec_len) {
      const bool already_seen = (tid < 32)
          ? (((seen_lo >> tid) & 1u) != 0u)
          : (((seen_hi >> (tid - 32)) & 1u) != 0u);
      if (!already_seen) {
        const int32_t tok = s_spec_tok[tid];
        if (tok >= 0 && tok < vocab_size) {
          bool is_first = true;
          for (int32_t p = 0; p < tid; ++p) {
            if (s_spec_tok[p] == tok) {
              is_first = false;
              break;
            }
          }
          if (is_first) {
            int32_t cnt = 1;
            for (int32_t p = tid + 1; p < spec_len; ++p) {
              if (s_spec_tok[p] == tok) ++cnt;
            }
            logits_row[tok] = glimmer_penalties::detail::apply_hist_penalties_exact(
                logits_row[tok], cnt,
                cfg.repeat_penalty, cfg.frequency_penalty, cfg.presence_penalty);
          }
        }
      }
    }
  }

  // Phase 2: Sparse logit_bias (<= 64 entries/slot), strictly ordered after Phase 1.
  if (nb > 0) {
    if (has_hist_pen || nb > 32) __syncthreads();
    if (tid < glimmer_penalties::kMaxLogitBias) {
      const int32_t  my_btok    = s_bias_tok[tid];
      const uint32_t lane       = static_cast<uint32_t>(tid & 31);
      const uint32_t intra_mask = __match_any_sync(0xFFFFFFFFu, my_btok);
      if (tid < nb && my_btok >= 0 && my_btok < vocab_size) {
        float z = logits_row[my_btok];
        const uint32_t lower_mask = (1u << lane) - 1u;
        bool dup_earlier = (intra_mask & lower_mask) != 0u;
        bool dup_later   = (intra_mask & ~(lower_mask | (1u << lane))) != 0u;

        if (nb > 32 && !dup_earlier) {
          const int4* other4 = reinterpret_cast<const int4*>(
              (tid < 32) ? (s_bias_tok + 32) : s_bias_tok);
          bool found_other = false;
          #pragma unroll 1
          for (int k = 0; k < 8; ++k) {
            const int4 v = other4[k];
            if (v.x == my_btok || v.y == my_btok || v.z == my_btok || v.w == my_btok) {
              found_other = true;
              break;
            }
          }
          if (tid >= 32) {
            if (found_other) dup_earlier = true;
          } else {
            if (found_other) dup_later = true;
          }
        }

        if (!dup_earlier) {
          if (!dup_later) {
            const float my_bv = s_bias_val[tid];
            if (my_bv != 0.0f) logits_row[my_btok] = __fadd_rn(z, my_bv);
          } else {
            bool touched = false;
            for (int32_t j = tid; j < nb; ++j) {
              if (s_bias_tok[j] == my_btok) {
                const float bv = s_bias_val[j];
                if (bv != 0.0f) {
                  z = __fadd_rn(z, bv);
                  touched = true;
                }
              }
            }
            if (touched) logits_row[my_btok] = z;
          }
        }
      }
    }
  }
}

// 4g-w8b. Zero-Host-Sync Speculative Penalty History Updater (`<<<1, 256>>>`, CUDA Graph safe)
// When include_root_in_prefix != 0, pushes [old_anchor, d_round_emitted[0..n_emit-2]] so the
// newly emitted anchor stays outside d_hist_tokens on entry to the next round (exact flash.cu parity).
__global__ __launch_bounds__(256, 4)
void k_glimmer_update_spec_pen_history(
    glimmer_penalties::GlimmerSlotPenaltyConfig* __restrict__ d_slot_cfgs,
    int32_t*                                     __restrict__ d_hist_tokens,
    int32_t*                                     __restrict__ d_hist_counts,
    const int32_t*                               __restrict__ d_verify_tokens,
    const int32_t*                               __restrict__ d_round_emitted,
    const int32_t*                               __restrict__ d_round_n_emitted,
    int32_t                                                   slot_id,
    int32_t                                                   num_slots,
    int32_t                                                   max_emit_per_round,
    int32_t                                                   vocab_size,
    int32_t                                                   include_root_in_prefix,
    uint32_t*                                    __restrict__ d_overflow_count) {
  if (blockIdx.x != 0 || d_slot_cfgs == nullptr || d_hist_tokens == nullptr ||
      d_hist_counts == nullptr || d_round_emitted == nullptr || d_round_n_emitted == nullptr ||
      slot_id < 0 || slot_id >= num_slots) {
    return;
  }
  const int32_t n_emit = d_round_n_emitted[0];
  if (n_emit <= 0 || max_emit_per_round <= 0) return;
  const int32_t limit = (n_emit > max_emit_per_round) ? max_emit_per_round : n_emit;

  const int32_t tid      = static_cast<int32_t>(threadIdx.x);
  const int32_t hist_off = d_slot_cfgs[slot_id].hist_offset;
  const int32_t max_cap  = d_slot_cfgs[slot_id].max_hist_capacity;
  if (max_cap < 0) return;
  int32_t* htok = d_hist_tokens + hist_off;
  int32_t* hcnt = d_hist_counts + hist_off;

  __shared__ int32_t s_n_unique;
  __shared__ int32_t s_found_idx;

  if (tid == 0) {
    int32_t nu = d_slot_cfgs[slot_id].n_hist_unique;
    if (nu < 0) nu = 0;
    if (nu > max_cap) nu = max_cap;
    s_n_unique = nu;
  }
  __syncthreads();

  for (int32_t k = 0; k < limit; ++k) {
    const int32_t tok = (include_root_in_prefix != 0)
        ? ((k == 0) ? ((d_verify_tokens != nullptr) ? d_verify_tokens[0] : -1)
                    : d_round_emitted[k - 1])
        : d_round_emitted[k];
    if (tok < 0 || tok >= vocab_size) continue;

    if (tid == 0) s_found_idx = -1;
    __syncthreads();

    const int32_t cur_n = s_n_unique;
    for (int32_t idx = tid; idx < cur_n; idx += static_cast<int32_t>(blockDim.x)) {
      if (htok[idx] == tok) s_found_idx = idx;
    }
    __syncthreads();

    if (tid == 0) {
      if (s_found_idx >= 0) {
        hcnt[s_found_idx] += 1;
      } else if (cur_n < max_cap) {
        htok[cur_n] = tok;
        hcnt[cur_n] = 1;
        s_n_unique  = cur_n + 1;
      } else if (d_overflow_count != nullptr) {
        atomicAdd(d_overflow_count, 1u);
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_slot_cfgs[slot_id].n_hist_unique = s_n_unique;
  }
}

// 4g-w8c. Zero-Host-Sync Exact Speculative Emitted-Token Logprobs Extractor (`<<<max_emit, 256>>>`)
// Captures exact target distribution log-prob of every emitted token (and optional top_k <= 20)
// into GlimmerTopLogprobsResult[d_out_count - n_emit + e] with ZERO extra host sync per round.
// For trees, reads logits row d_accepted_tree_indices[e]; for linear chains, reads row e.
__global__ __launch_bounds__(256, 4)
void k_glimmer_extract_spec_emitted_logprobs(
    const float*                                 __restrict__ d_logits,
    const int32_t*                               __restrict__ d_round_emitted,
    const int32_t*                               __restrict__ d_round_n_emitted,
    const int32_t*                               __restrict__ d_accepted_tree_indices,
    const int32_t*                               __restrict__ d_out_count,
    glimmer_penalties::GlimmerTopLogprobsResult* __restrict__ d_out,
    int32_t*                                     __restrict__ d_logprobs_count,
    int32_t                                                   n_verify,
    int32_t                                                   vocab_size,
    int32_t                                                   logprobs_cap,
    int32_t                                                   top_k,
    float                                                     inv_temp) {
  const int32_t e   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (d_logits == nullptr || d_round_emitted == nullptr || d_round_n_emitted == nullptr ||
      d_out_count == nullptr || d_out == nullptr || logprobs_cap <= 0 || vocab_size <= 0) {
    return;
  }
  const int32_t n_emit = d_round_n_emitted[0];
  const int32_t tot_out = d_out_count[0];
  if (e == 0 && tid == 0 && d_logprobs_count != nullptr) {
    const int32_t clamped = (tot_out < 0) ? 0 : ((tot_out > logprobs_cap) ? logprobs_cap : tot_out);
    d_logprobs_count[0] = clamped;
  }
  if (n_emit <= 0 || e >= n_emit) return;
  const int32_t out_idx = tot_out - n_emit + e;
  if (out_idx < 0 || out_idx >= logprobs_cap) return;

  const int32_t src_row = (d_accepted_tree_indices != nullptr) ? d_accepted_tree_indices[e] : e;
  if (src_row < 0 || src_row >= n_verify) return;

  const int32_t warp       = tid >> 5;
  const int32_t lane       = tid & 31;
  const int32_t K          = (top_k < 0) ? 0
                                         : ((top_k > glimmer_penalties::kMaxTopLogprobs)
                                                ? glimmer_penalties::kMaxTopLogprobs : top_k);
  const int32_t thresh_ln  = (K > 0) ? (K - 1) : 0;
  const float*  logits_row = d_logits + static_cast<size_t>(src_row) * static_cast<size_t>(vocab_size);
  const bool    aligned4   = ((reinterpret_cast<uintptr_t>(logits_row) & 15u) == 0u);
  const bool    scale_temp = (inv_temp != 1.0f);

  const int32_t total_vec4 = vocab_size >> 2;
  float    cur_m = -INFINITY, cur_l = 0.0f, cur_c = 0.0f;
  uint32_t cur_pos_inf = 0u;
  uint64_t w_top = 0ULL, w_thresh = 0ULL;

  for (int32_t base_v = 0; base_v < total_vec4; base_v += 256) {
    const int32_t v_idx = base_v + tid;
    const bool    valid = (v_idx < total_vec4);
    float z0 = -INFINITY, z1 = -INFINITY, z2 = -INFINITY, z3 = -INFINITY;
    const int32_t t0 = v_idx << 2;

    if (valid) {
      const float4 raw = glimmer_penalties::load_vec4_f32_safe<float>(logits_row, v_idx, aligned4);
      z0 = scale_temp ? __fmul_rn(raw.x, inv_temp) : raw.x;
      z1 = scale_temp ? __fmul_rn(raw.y, inv_temp) : raw.y;
      z2 = scale_temp ? __fmul_rn(raw.z, inv_temp) : raw.z;
      z3 = scale_temp ? __fmul_rn(raw.w, inv_temp) : raw.w;
      z0 = (z0 == z0) ? z0 : -INFINITY;
      z1 = (z1 == z1) ? z1 : -INFINITY;
      z2 = (z2 == z2) ? z2 : -INFINITY;
      z3 = (z3 == z3) ? z3 : -INFINITY;

      const float m4 = fmaxf(fmaxf(z0, z1), fmaxf(z2, z3));
      if (isfinite(m4)) {
        if (m4 > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(cur_m, m4));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = m4;
        }
        const float e0 = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(z0, cur_m));
        const float e1 = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(z1, cur_m));
        const float e2 = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(z2, cur_m));
        const float e3 = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(z3, cur_m));
        glimmer_penalties::detail::kahan_add_f32(cur_l, cur_c, __fadd_rn(__fadd_rn(e0, e1), __fadd_rn(e2, e3)));
      } else if (m4 > 0.0f) {
        cur_pos_inf += ((isinf(z0) && z0 > 0.0f) ? 1u : 0u) +
                       ((isinf(z1) && z1 > 0.0f) ? 1u : 0u) +
                       ((isinf(z2) && z2 > 0.0f) ? 1u : 0u) +
                       ((isinf(z3) && z3 > 0.0f) ? 1u : 0u);
      }
    }
    if (K > 0) {
      const uint64_t k0 = valid ? glimmer_penalties::detail::pack_topk_key(z0, t0 + 0) : 0ULL;
      const uint64_t k1 = valid ? glimmer_penalties::detail::pack_topk_key(z1, t0 + 1) : 0ULL;
      const uint64_t k2 = valid ? glimmer_penalties::detail::pack_topk_key(z2, t0 + 2) : 0ULL;
      const uint64_t k3 = valid ? glimmer_penalties::detail::pack_topk_key(z3, t0 + 3) : 0ULL;
      glimmer_penalties::detail::warp_merge_quad_top32(w_top, w_thresh, k0, k1, k2, k3, thresh_ln);
    }
  }

  const int32_t tail_beg = total_vec4 << 2;
  if (tail_beg < vocab_size) {
    const int32_t t_idx = tail_beg + tid;
    const bool    valid = (t_idx < vocab_size);
    float z = -INFINITY;
    if (valid) {
      const float raw = logits_row[t_idx];
      z = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (isnan(z)) z = -INFINITY;
      if (isfinite(z)) {
        if (z > cur_m) {
          if (isfinite(cur_m)) {
            const float sc = glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(cur_m, z));
            cur_l = __fmul_rn(cur_l, sc);
            cur_c = __fmul_rn(cur_c, sc);
          }
          cur_m = z;
          glimmer_penalties::detail::kahan_add_f32(cur_l, cur_c, 1.0f);
        } else {
          glimmer_penalties::detail::kahan_add_f32(
              cur_l, cur_c, glimmer_penalties::detail::exp_fast_neg_f32(__fsub_rn(z, cur_m)));
        }
      } else if (z > 0.0f) {
        cur_pos_inf += 1u;
      }
    }
    if (K > 0) {
      const uint64_t kt = valid ? glimmer_penalties::detail::pack_topk_key(z, t_idx) : 0ULL;
      if (__any_sync(0xFFFFFFFFu, kt > w_thresh)) {
        w_top = glimmer_penalties::detail::warp_merge_top32_unsorted(w_top, kt);
      }
    }
  }

  __shared__ float    s_red_m[8];
  __shared__ float    s_red_l[8];
  __shared__ uint32_t s_red_inf[8];
  __shared__ uint64_t s_wtop[8][32];
  __shared__ double   s_lse_f64;
  __shared__ uint32_t s_pos_inf_tot;
  __shared__ float    s_pos_inf_lp;

  float    rm   = cur_m;
  float    rl   = __fsub_rn(cur_l, cur_c);
  uint32_t rinf = cur_pos_inf;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    glimmer_penalties::detail::merge_lse_f32(
        rm, rl, __shfl_xor_sync(0xFFFFFFFFu, rm, off), __shfl_xor_sync(0xFFFFFFFFu, rl, off));
    rinf += __shfl_xor_sync(0xFFFFFFFFu, rinf, off);
  }
  if (lane == 0) {
    s_red_m[warp]   = rm;
    s_red_l[warp]   = rl;
    s_red_inf[warp] = rinf;
  }

  if (K > 0) {
    (void)glimmer_penalties::detail::block_reduce_top32_8warps(w_top, s_wtop);
  } else {
    __syncthreads();
  }

  if (warp == 0) {
    float    bm   = (lane < 8) ? s_red_m[lane] : -INFINITY;
    float    bl   = (lane < 8) ? s_red_l[lane] : 0.0f;
    uint32_t binf = (lane < 8) ? s_red_inf[lane] : 0u;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      glimmer_penalties::detail::merge_lse_f32(
          bm, bl, __shfl_xor_sync(0xFFFFFFFFu, bm, off), __shfl_xor_sync(0xFFFFFFFFu, bl, off));
      binf += __shfl_xor_sync(0xFFFFFFFFu, binf, off);
    }
    if (lane == 0) {
      s_pos_inf_tot = binf;
      s_pos_inf_lp  = (binf == 0u) ? -INFINITY
                      : ((binf == 1u) ? 0.0f
                                      : static_cast<float>(-log(static_cast<double>(binf))));
      s_lse_f64 = (binf > 0u)
                      ? INFINITY
                      : ((bl > 0.0f && isfinite(bm))
                             ? (static_cast<double>(bm) + log(static_cast<double>(bl)))
                             : -INFINITY);
    }
  }
  __syncthreads();

  const double   lse_f64     = s_lse_f64;
  const uint32_t pos_inf_tot = s_pos_inf_tot;
  const float    pos_inf_lp  = s_pos_inf_lp;
  glimmer_penalties::GlimmerTopLogprobsResult* res = d_out + out_idx;
  if (tid < glimmer_penalties::kMaxTopLogprobs) {
    const uint64_t key = (tid < K) ? s_wtop[0][tid] : 0ULL;
    const int32_t  id  = glimmer_penalties::detail::unpack_topk_id(key);
    if (id >= 0) {
      const float zv = glimmer_penalties::detail::unpack_topk_val(key);
      res->top_token_ids[tid] = id;
      if (pos_inf_tot > 0u) {
        res->top_logprobs[tid] = (isinf(zv) && zv > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->top_logprobs[tid] = (isfinite(zv) && isfinite(lse_f64))
                                     ? static_cast<float>(static_cast<double>(zv) - lse_f64)
                                     : -INFINITY;
      }
    } else {
      res->top_token_ids[tid] = -1;
      res->top_logprobs[tid]  = -INFINITY;
    }
  }
  if (tid == 0) {
    const int32_t ctok = d_round_emitted[e];
    res->chosen_token_id = ctok;
    if (ctok >= 0 && ctok < vocab_size) {
      const float raw = logits_row[ctok];
      const float cz  = scale_temp ? __fmul_rn(raw, inv_temp) : raw;
      if (pos_inf_tot > 0u) {
        res->chosen_logprob = (isinf(cz) && cz > 0.0f) ? pos_inf_lp : -INFINITY;
      } else {
        res->chosen_logprob = (isfinite(cz) && isfinite(lse_f64))
                                  ? static_cast<float>(static_cast<double>(cz) - lse_f64)
                                  : -INFINITY;
      }
    } else {
      res->chosen_logprob = -INFINITY;
    }
  }
}

// 4h. Exact single-CTA-per-row argmax over target logits (`<<<B * n_rows, 256>>>`, 0B spills)
__global__ __launch_bounds__(256)
void k_glimmer_argmax_logits(
    const float* __restrict__ d_logits,      // [n_rows, V]
    int32_t                   n_rows,
    int32_t                   vocab_size,
    int32_t*     __restrict__ d_argmax_out   // [n_rows]
) {
  __shared__ float   s_val[8];
  __shared__ int32_t s_idx[8];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= n_rows) return;
  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const float* lr = d_logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
  float   bv = -FLT_MAX;
  int32_t bi = 0;
  for (int32_t v = tid; v < vocab_size; v += 256) {
    const float lv = __ldg(lr + v);
    if (lv > bv || (lv == bv && v < bi)) {
      bv = lv;
      bi = v;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const int32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (ov > bv || (ov == bv && oi < bi)) {
      bv = ov;
      bi = oi;
    }
  }
  if (lane == 0) {
    s_val[wid] = bv;
    s_idx[wid] = bi;
  }
  __syncthreads();
  if (tid == 0) {
    float   gv = s_val[0];
    int32_t gi = s_idx[0];
    for (int w = 1; w < 8; ++w) {
      if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
        gv = s_val[w];
        gi = s_idx[w];
      }
    }
    d_argmax_out[row] = gi;
  }
}

// 4i. Zero-Host-Sync Greedy Chain Verify + Commit Kernel (`<<<B, 32>>>`, 0B spills!)
// Compares d_target_argmax[0..K] against d_draft_toks[0..K-1], emits 1..K+1 tokens
// directly into d_out_tokens and d_round_emitted, updates d_anchor_tok, d_pos0,
// d_prev_pos0, d_stop_flag (on EOS {200001, 200008} or max_new_tokens), d_while_ctrl->eos_hit,
// d_n_accepted, d_round_n_emitted (for zero-host-sync DFlash-2 KV advance & SAM ingest),
// and atomic telemetry counters in d_stats.
__global__ __launch_bounds__(32)
void k_glimmer_verify_greedy_chain(
    const int32_t* __restrict__ d_target_argmax,     // [B, argmax_stride]
    const int32_t* __restrict__ d_draft_toks,        // [B, draft_k]
    const int32_t* __restrict__ d_draft_len,         // [B] optional (nullptr -> draft_k)
    const int32_t* __restrict__ d_bypass_flag,       // [B] optional
    int32_t                     draft_k,             // 1..15
    int32_t                     argmax_stride,       // >= draft_k + 1
    int32_t*       __restrict__ d_out_tokens,        // [B, out_stride]
    int32_t                     out_stride,          // max_gen
    int32_t*       __restrict__ d_out_count,         // [B]
    const int32_t* __restrict__ d_max_new_tokens,    // [1] optional (nullptr -> max_new_imm)
    int32_t                     max_new_imm,
    const int32_t* __restrict__ d_stop_ids,          // [n_stop_ids] optional
    const int32_t* __restrict__ d_n_stop_ids,        // [1] optional (nullptr -> n_stop_imm)
    int32_t                     n_stop_imm,
    int32_t*       __restrict__ d_anchor_tok,        // [B]
    int32_t*       __restrict__ d_pos0,              // [B]
    int32_t*       __restrict__ d_prev_pos0,         // [B] optional
    int32_t*       __restrict__ d_n_accepted,        // [B]
    int32_t*       __restrict__ d_total_accepted,    // [B] optional
    int32_t*       __restrict__ d_bonus_tok,         // [B] optional
    int32_t*       __restrict__ d_round_emitted,     // [B, 16] optional
    int32_t*       __restrict__ d_round_n_emitted,   // [B] optional
    int32_t*       __restrict__ d_stop_flag,         // [B]
    GlimmerCondWhileCtrlBlock*  d_while_ctrl         = nullptr,
    GlimmerSpecStats*           d_stats              = nullptr,
    // Optional :8086 Hyperdrive lenient greedy parameters (strictly 0.0 on :8085!)
    const float*   __restrict__ d_p_target_draft     = nullptr,
    const float*   __restrict__ d_p_target_top1      = nullptr,
    float                       hyperdrive_eps       = 0.0f,
    float                       lenient_p_floor      = 0.15f,
    float                       lenient_p_top1_ceil  = 0.85f,
    int32_t                     lenient_max_streak   = 4,
    int32_t*       __restrict__ d_lenient_streak     = nullptr) {
  if (threadIdx.x != 0) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);

  if (d_stop_flag != nullptr && d_stop_flag[b] != 0) {
    if (d_prev_pos0 && d_pos0) d_prev_pos0[b] = d_pos0[b];
    if (d_n_accepted)          d_n_accepted[b] = 0;
    if (d_round_n_emitted)     d_round_n_emitted[b] = 0;
    if (b == 0 && d_while_ctrl != nullptr) d_while_ctrl->eos_hit = 1;
    return;
  }

  const int32_t bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag + b) != 0) ? 1 : 0;
  int32_t k_eff = draft_k;
  if (d_draft_len != nullptr) {
    const int32_t dl = __ldg(d_draft_len + b);
    k_eff = (dl < 0) ? 0 : ((dl > draft_k) ? draft_k : dl);
  }

  const int32_t* b_arg   = d_target_argmax + static_cast<size_t>(b) * argmax_stride;
  const int32_t* b_draft = d_draft_toks    + static_cast<size_t>(b) * draft_k;

  int32_t n_match       = 0;
  int32_t round_lenient = 0;
  int32_t streak        = (d_lenient_streak != nullptr) ? d_lenient_streak[b] : 0;
  const bool use_lenient = (hyperdrive_eps > 0.0f &&
                            d_p_target_draft != nullptr &&
                            d_p_target_top1  != nullptr);

  for (int32_t j = 0; j < k_eff; ++j) {
    const int32_t dt = __ldg(b_draft + j);
    const int32_t tt = __ldg(b_arg + j);
    int32_t acc = 0;
    int32_t was_len = 0;
    if (use_lenient) {
      const float pd = __ldg(d_p_target_draft + static_cast<size_t>(b) * argmax_stride + j);
      const float p1 = __ldg(d_p_target_top1  + static_cast<size_t>(b) * argmax_stride + j);
      acc = glimmer_neutr::hyperdrive_eval_accept_step(
          dt, tt, pd, p1, hyperdrive_eps, lenient_p_floor, lenient_p_top1_ceil,
          lenient_max_streak, &streak, &was_len);
    } else {
      acc = (dt == tt) ? 1 : 0;
    }
    if (acc == 0) break;
    n_match = j + 1;
    round_lenient += was_len;
  }
  if (d_lenient_streak != nullptr) d_lenient_streak[b] = streak;

  const int32_t bonus = __ldg(b_arg + n_match);

  const int32_t old_cnt = (d_out_count != nullptr) ? d_out_count[b] : 0;
  const int32_t max_new = (d_max_new_tokens != nullptr) ? __ldg(d_max_new_tokens) : max_new_imm;
  int32_t eff_cap = out_stride;
  if (max_new > 0 && max_new < eff_cap) eff_cap = max_new;
  int32_t rem = eff_cap - old_cnt;
  if (rem < 0) rem = 0;

  const int32_t n_stops = (d_n_stop_ids != nullptr) ? __ldg(d_n_stop_ids) : n_stop_imm;

  int32_t* b_out = (d_out_tokens != nullptr)
      ? (d_out_tokens + static_cast<size_t>(b) * out_stride) : nullptr;
  int32_t* b_rem = (d_round_emitted != nullptr)
      ? (d_round_emitted + static_cast<size_t>(b) * kSpecBlockStride) : nullptr;

  int32_t n_emit      = 0;
  int32_t n_acc_draft = 0;
  int32_t last_tok    = (d_anchor_tok != nullptr) ? d_anchor_tok[b] : bonus;
  bool    hit_stop    = (rem <= 0);

  for (int32_t i = 0; i <= n_match; ++i) {
    if (n_emit >= rem) {
      hit_stop = true;
      break;
    }
    const int32_t tok = (i < n_match) ? __ldg(b_draft + i) : bonus;
    if (b_out != nullptr) b_out[old_cnt + n_emit] = tok;
    if (b_rem != nullptr) b_rem[n_emit]           = tok;
    last_tok = tok;
    ++n_emit;
    if (i < n_match) ++n_acc_draft;
    if (spec_devloop_detail::is_stop_token_dev(tok, d_stop_ids, n_stops)) {
      hit_stop = true;
      break;
    }
  }
  if (old_cnt + n_emit >= eff_cap) hit_stop = true;

  const int32_t old_pos = (d_pos0 != nullptr) ? d_pos0[b] : 0;
  if (d_prev_pos0 != nullptr) d_prev_pos0[b] = old_pos;
  if (d_pos0 != nullptr)      d_pos0[b]      = old_pos + n_emit;
  if (d_out_count != nullptr) d_out_count[b] = old_cnt + n_emit;
  if (d_anchor_tok != nullptr && n_emit > 0) d_anchor_tok[b] = last_tok;
  if (d_n_accepted != nullptr)      d_n_accepted[b]      = n_acc_draft;
  if (d_total_accepted != nullptr)  d_total_accepted[b] += n_acc_draft;
  if (d_bonus_tok != nullptr)       d_bonus_tok[b]       = bonus;
  if (d_round_n_emitted != nullptr) d_round_n_emitted[b] = n_emit;

  if (hit_stop) {
    if (d_stop_flag != nullptr) d_stop_flag[b] = 1;
    if (b == 0 && d_while_ctrl != nullptr) d_while_ctrl->eos_hit = 1;
  }

  if (d_stats != nullptr) {
    spec_devloop_detail::atomic_add_u64(&d_stats->rounds,          1ULL);
    spec_devloop_detail::atomic_add_u64(&d_stats->drafted,         static_cast<uint64_t>(k_eff));
    spec_devloop_detail::atomic_add_u64(&d_stats->accepted,        static_cast<uint64_t>(n_acc_draft));
    spec_devloop_detail::atomic_add_u64(&d_stats->emitted,         static_cast<uint64_t>(n_emit));
    spec_devloop_detail::atomic_add_u64(&d_stats->sam_hits,        static_cast<uint64_t>(bypassed));
    spec_devloop_detail::atomic_add_u64(&d_stats->dflash_runs,     static_cast<uint64_t>(1 - bypassed));
    spec_devloop_detail::atomic_add_u64(&d_stats->lenient_accepts, static_cast<uint64_t>(round_lenient));
  }
}

// 4j. Zero-Host-Sync Generic Commit Kernel for Verified Outputs (Sampled / Tree-16 / ZE / MZE)
// Reads verifier outputs (d_verified_toks[b, 0..n_acc], d_verified_n_acc[b], d_verified_bonus[b])
// and commits them to d_out_tokens / d_round_emitted, updating d_anchor_tok, d_pos0, d_stop_flag,
// d_while_ctrl->eos_hit, and d_stats (`<<<B, 32>>>`, 0B spills!).
__global__ __launch_bounds__(32)
void k_glimmer_commit_verified_round(
    const int32_t* __restrict__ d_verified_toks,    // [B, ver_stride]
    const int32_t* __restrict__ d_verified_n_acc,   // [B]
    const int32_t* __restrict__ d_verified_bonus,   // [B] optional
    const int32_t* __restrict__ d_draft_len,        // [B] optional (for stats.drafted)
    const int32_t* __restrict__ d_bypass_flag,      // [B] optional
    int32_t                     draft_k,            // 1..15
    int32_t                     ver_stride,         // >= draft_k + 1 (or 16 for tree)
    int32_t                     mode_int,           // GlimmerSpecMode
    int32_t*       __restrict__ d_out_tokens,       // [B, out_stride]
    int32_t                     out_stride,
    int32_t*       __restrict__ d_out_count,        // [B]
    const int32_t* __restrict__ d_max_new_tokens,   // [1] optional
    int32_t                     max_new_imm,
    const int32_t* __restrict__ d_stop_ids,         // [n_stop_ids] optional
    const int32_t* __restrict__ d_n_stop_ids,       // [1] optional
    int32_t                     n_stop_imm,
    int32_t*       __restrict__ d_anchor_tok,       // [B]
    int32_t*       __restrict__ d_pos0,             // [B]
    int32_t*       __restrict__ d_prev_pos0,        // [B] optional
    int32_t*       __restrict__ d_n_accepted,       // [B]
    int32_t*       __restrict__ d_total_accepted,   // [B] optional
    int32_t*       __restrict__ d_bonus_tok,        // [B] optional
    int32_t*       __restrict__ d_round_emitted,    // [B, emit_stride] optional
    int32_t*       __restrict__ d_round_n_emitted,  // [B] optional
    int32_t*       __restrict__ d_stop_flag,        // [B]
    GlimmerCondWhileCtrlBlock*  d_while_ctrl        = nullptr,
    GlimmerSpecStats*           d_stats             = nullptr,
    int32_t                     emit_stride         = kSpecBlockStride) {
  if (threadIdx.x != 0) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);

  if (d_stop_flag != nullptr && d_stop_flag[b] != 0) {
    if (d_prev_pos0 && d_pos0) d_prev_pos0[b] = d_pos0[b];
    if (d_n_accepted)          d_n_accepted[b] = 0;
    if (d_round_n_emitted)     d_round_n_emitted[b] = 0;
    if (b == 0 && d_while_ctrl != nullptr) d_while_ctrl->eos_hit = 1;
    return;
  }

  const int32_t bypassed = (d_bypass_flag != nullptr && __ldg(d_bypass_flag + b) != 0) ? 1 : 0;
  const int32_t max_acc_lim = (mode_int == SPEC_GREEDY_TREE64 && ver_stride > 1) ? (ver_stride - 1) : draft_k;
  int32_t k_eff = draft_k;
  if (d_draft_len != nullptr) {
    const int32_t dl = __ldg(d_draft_len + b);
    if (dl >= 0 && dl <= max_acc_lim) k_eff = dl;
  }

  int32_t n_acc = __ldg(d_verified_n_acc + b);
  if (n_acc < 0) n_acc = 0;
  if (n_acc > max_acc_lim) n_acc = max_acc_lim;

  const int32_t* b_ver = d_verified_toks + static_cast<size_t>(b) * ver_stride;
  const int32_t  bonus = (d_verified_bonus != nullptr) ? __ldg(d_verified_bonus + b) : __ldg(b_ver + n_acc);

  const int32_t old_cnt = (d_out_count != nullptr) ? d_out_count[b] : 0;
  const int32_t max_new = (d_max_new_tokens != nullptr) ? __ldg(d_max_new_tokens) : max_new_imm;
  int32_t eff_cap = out_stride;
  if (max_new > 0 && max_new < eff_cap) eff_cap = max_new;
  int32_t rem = eff_cap - old_cnt;
  if (rem < 0) rem = 0;

  const int32_t n_stops = (d_n_stop_ids != nullptr) ? __ldg(d_n_stop_ids) : n_stop_imm;

  int32_t* b_out = (d_out_tokens != nullptr)
      ? (d_out_tokens + static_cast<size_t>(b) * out_stride) : nullptr;
  const int32_t e_str = (emit_stride > 0) ? emit_stride : kSpecBlockStride;
  int32_t* b_rem = (d_round_emitted != nullptr)
      ? (d_round_emitted + static_cast<size_t>(b) * e_str) : nullptr;

  int32_t n_emit      = 0;
  int32_t n_acc_draft = 0;
  int32_t last_tok    = (d_anchor_tok != nullptr) ? d_anchor_tok[b] : bonus;
  bool    hit_stop    = (rem <= 0);

  for (int32_t i = 0; i <= n_acc; ++i) {
    if (n_emit >= rem) {
      hit_stop = true;
      break;
    }
    const int32_t tok = (i < n_acc) ? __ldg(b_ver + i) : bonus;
    if (b_out != nullptr) b_out[old_cnt + n_emit] = tok;
    if (b_rem != nullptr) b_rem[n_emit]           = tok;
    last_tok = tok;
    ++n_emit;
    if (i < n_acc) ++n_acc_draft;
    if (spec_devloop_detail::is_stop_token_dev(tok, d_stop_ids, n_stops)) {
      hit_stop = true;
      break;
    }
  }
  if (old_cnt + n_emit >= eff_cap) hit_stop = true;

  const int32_t old_pos = (d_pos0 != nullptr) ? d_pos0[b] : 0;
  if (d_prev_pos0 != nullptr)       d_prev_pos0[b]       = old_pos;
  if (d_pos0 != nullptr)            d_pos0[b]            = old_pos + n_emit;
  if (d_out_count != nullptr)       d_out_count[b]       = old_cnt + n_emit;
  if (d_anchor_tok != nullptr && n_emit > 0) d_anchor_tok[b] = last_tok;
  if (d_n_accepted != nullptr)      d_n_accepted[b]      = n_acc_draft;
  if (d_total_accepted != nullptr)  d_total_accepted[b] += n_acc_draft;
  if (d_bonus_tok != nullptr)       d_bonus_tok[b]       = bonus;
  if (d_round_n_emitted != nullptr) d_round_n_emitted[b] = n_emit;

  if (hit_stop) {
    if (d_stop_flag != nullptr) d_stop_flag[b] = 1;
    if (b == 0 && d_while_ctrl != nullptr) d_while_ctrl->eos_hit = 1;
  }

  if (d_stats != nullptr) {
    spec_devloop_detail::atomic_add_u64(&d_stats->rounds,      1ULL);
    spec_devloop_detail::atomic_add_u64(&d_stats->drafted,     static_cast<uint64_t>(k_eff));
    spec_devloop_detail::atomic_add_u64(&d_stats->accepted,    static_cast<uint64_t>(n_acc_draft));
    spec_devloop_detail::atomic_add_u64(&d_stats->emitted,     static_cast<uint64_t>(n_emit));
    spec_devloop_detail::atomic_add_u64(&d_stats->sam_hits,    static_cast<uint64_t>(bypassed));
    spec_devloop_detail::atomic_add_u64(&d_stats->dflash_runs, static_cast<uint64_t>(1 - bypassed));
    if (mode_int == SPEC_SAMPLED_ZE) {
      spec_devloop_detail::atomic_add_u64(&d_stats->ze_hits,     static_cast<uint64_t>(n_acc_draft));
      spec_devloop_detail::atomic_add_u64(&d_stats->tree_rounds, 1ULL);
    } else if (mode_int == SPEC_HYPERDRIVE_MZE) {
      spec_devloop_detail::atomic_add_u64(&d_stats->mze_hits,    static_cast<uint64_t>(n_acc_draft));
      spec_devloop_detail::atomic_add_u64(&d_stats->tree_rounds, 1ULL);
    } else if (mode_int == SPEC_GREEDY_TREE16) {
      spec_devloop_detail::atomic_add_u64(&d_stats->tree_rounds, 1ULL);
    } else if (mode_int == SPEC_GREEDY_TREE64) {
      spec_devloop_detail::atomic_add_u64(&d_stats->tree_rounds,   1ULL);
      spec_devloop_detail::atomic_add_u64(&d_stats->tree64_rounds, 1ULL);
    }
  }
}

// 4k. Unified Zero-Host-Sync Exact Sampled Chain Verifier (`<<<B, 256>>>`, 0B spills!)
// Dynamically handles BOTH:
//   - OKC Sampled Copy Drafts (point-mass q(x_k) = 1.0, 0.0 KL) when d_bypass_flag[b] == 1
//   - DFlash-2 Sparse Top-16 q (Block Verify Alg 2 or token-wise, 0.0 KL) when d_bypass_flag[b] == 0
//     + inline (B==1) or batched (B>1) Online Per-Depth Proposal Calibration (tau_draft[0..14])!
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_sampled_chain(
    const float*             __restrict__ target_logits,    // [B, K + 1, V]
    const int32_t*           __restrict__ draft_toks,       // [B, K]
    const int32_t*           __restrict__ d_draft_len,      // [B] optional (nullptr -> K)
    const int32_t*           __restrict__ d_bypass_flag,    // [B] optional (1 = OKC Sampled Copy Draft)
    const int32_t*           __restrict__ cand_ids,         // [B, K, K_Q]
    const float*             __restrict__ q_rows,           // [B, K, K_Q]
    int32_t                               K,                // <= 15
    int32_t                               K_Q,              // <= 16
    int32_t                               vocab_size,       // V
    const float*             __restrict__ d_temperatures,   // [B] optional (nullptr -> temperature_imm)
    float                                 temperature_imm,
    const int32_t*           __restrict__ d_top_k,          // [B] optional (nullptr -> top_k_imm)
    int32_t                               top_k_imm,
    const float*             __restrict__ d_top_p,          // [B] optional (nullptr -> top_p_imm)
    float                                 top_p_imm,
    const float*             __restrict__ d_min_p,          // [B] optional (nullptr -> min_p_imm)
    float                                 min_p_imm,
    const float*             __restrict__ d_uniforms,       // [B, K + 1]
    int32_t                               use_block_verify, // 1 = Alg 2 block verify, 0 = token-wise
    int32_t*                 __restrict__ d_out_toks,       // [B, K + 1]
    int32_t*                 __restrict__ d_n_accepted,     // [B]
    int32_t*                 __restrict__ d_bonus_tok,      // [B]
    glimmer_okc::GlimmerProposalCalibView inline_calib,     // applied inline iff gridDim.x == 1 && !copy && d_tau_depth != nullptr
    float*                   __restrict__ d_step_exp_acc,   // optional [B, K]
    float*                   __restrict__ d_step_obs_acc,   // optional [B, K]
    float*                   __restrict__ d_step_grad,      // optional [B, K]
    uint8_t*                 __restrict__ d_step_valid      // optional [B, K]
) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ double   s_row_max[kSpecTreeNodes];
  __shared__ double   s_row_z[kSpecTreeNodes];
  __shared__ uint32_t s_row_tau[kSpecTreeNodes];
  __shared__ int32_t  s_row_arg[kSpecTreeNodes];
  __shared__ int32_t  s_qids[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ double   s_qprobs[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ double   s_pcand[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ int32_t  s_nq[kSpecMaxDraftK];
  __shared__ double   s_pdraft[kSpecMaxDraftK];
  __shared__ double   s_qdraft[kSpecMaxDraftK];
  __shared__ double   s_pi[kSpecTreeNodes];
  __shared__ int32_t  s_nacc_res;
  __shared__ double   s_scale_res;

  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int     tid = threadIdx.x;
  const int32_t kp1 = K + 1;

  const float   temp  = (d_temperatures != nullptr) ? __ldg(d_temperatures + b) : temperature_imm;
  const int32_t top_k = (d_top_k        != nullptr) ? __ldg(d_top_k + b)        : top_k_imm;
  const float   top_p = (d_top_p        != nullptr) ? __ldg(d_top_p + b)        : top_p_imm;
  const float   min_p = (d_min_p        != nullptr) ? __ldg(d_min_p + b)        : min_p_imm;
  const double  inv_t = 1.0 / static_cast<double>(temp > 1.0e-7f ? temp : 1.0e-7f);

  int32_t k_eff = K;
  if (d_draft_len != nullptr) {
    k_eff = __ldg(d_draft_len + b);
    if (k_eff < 0) k_eff = 0;
    if (k_eff > K) k_eff = K;
  }

  const bool is_copy = (d_bypass_flag != nullptr && __ldg(d_bypass_flag + b) != 0) ||
                       (cand_ids == nullptr || q_rows == nullptr || K_Q <= 0);

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * K;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  // Step 1: Prepare sparse proposal q_d (point-mass q(x_d)=1 for copy draft, else DFlash-2 top-16)
  if (tid == 0) {
    for (int32_t d = 0; d < K; ++d) {
      const int32_t xd = __ldg(b_draft + d);
      if (d >= k_eff) {
        s_nq[d]     = 0;
        s_qdraft[d] = 0.0;
        continue;
      }
      if (is_copy) {
        if (xd >= 0 && xd < vocab_size) {
          s_qids[d][0]   = xd;
          s_qprobs[d][0] = 1.0;
          s_nq[d]        = 1;
          s_qdraft[d]    = 1.0;
        } else {
          s_nq[d]        = 0;
          s_qdraft[d]    = 0.0;
        }
      } else {
        const int32_t* b_cids  = cand_ids + static_cast<size_t>(b) * K * K_Q;
        const float*   b_qrows = q_rows   + static_cast<size_t>(b) * K * K_Q;
        int32_t nq = 0;
        double  qx = 0.0;
        for (int32_t c = 0; c < K_Q; ++c) {
          const int32_t cid = __ldg(b_cids  + d * K_Q + c);
          const double  qc  = static_cast<double>(__ldg(b_qrows + d * K_Q + c));
          if (cid < 0 || cid >= vocab_size || !(qc > 0.0)) continue;
          if (cid == xd) qx += qc;
          int32_t found = -1;
          for (int32_t j = 0; j < nq; ++j) {
            if (s_qids[d][j] == cid) { found = j; break; }
          }
          if (found >= 0) {
            s_qprobs[d][found] += qc;
          } else if (nq < kSpecMaxCands) {
            s_qids[d][nq]   = cid;
            s_qprobs[d][nq] = qc;
            ++nq;
          }
        }
        s_nq[d]     = nq;
        s_qdraft[d] = qx;
      }
    }
  }
  __syncthreads();

  // Step 2: Compute target softmax stats + gather P_d on sparse support q_d and draft token x_d
  // For point-mass copy drafts, stops early at first reject to save full-vocab scans!
  int32_t copy_n_acc    = 0;
  bool    copy_rejected = false;

  if (is_copy) {
    for (int32_t d = 0; d < k_eff; ++d) {
      const float* row = b_logits + static_cast<size_t>(d) * vocab_size;
      glimmer_okc::okc_detail::RowSoftmaxInfo info =
          glimmer_okc::okc_detail::cta_compute_row_softmax(
              row, vocab_size, inv_t, top_k, top_p, s_f64, s_u32);
      spec_devloop_detail::apply_min_p_filter(row, vocab_size, inv_t, min_p, info, s_f64);

      if (tid == 0) {
        s_row_max[d] = info.row_max;
        s_row_z[d]   = info.Z;
        s_row_tau[d] = info.tau_key;
        s_row_arg[d] = info.argmax_v;
      }
      const int32_t xd = __ldg(b_draft + d);
      double p_xd = 0.0;
      if (xd >= 0 && xd < vocab_size && info.Z > 0.0) {
        const float lx = __ldg(row + xd);
        if (glimmer_okc::okc_detail::float_to_ord_u32(lx) >= info.tau_key) {
          p_xd = exp((static_cast<double>(lx) - info.row_max) * inv_t) / info.Z;
        }
      }
      const double ud = static_cast<double>(__ldg(b_unif + d));
      if (ud < p_xd) {
        if (tid == 0) b_out[d] = xd;
        copy_n_acc = d + 1;
      } else {
        copy_rejected = true;
        break;
      }
    }
    if (tid == 0) {
      s_nacc_res  = copy_n_acc;
      s_scale_res = 1.0;
      for (int32_t d = 0; d < K; ++d) {
        const size_t oidx = static_cast<size_t>(b) * K + d;
        if (d_step_exp_acc) d_step_exp_acc[oidx] = 0.0f;
        if (d_step_obs_acc) d_step_obs_acc[oidx] = 0.0f;
        if (d_step_grad)    d_step_grad[oidx]    = 0.0f;
        if (d_step_valid)   d_step_valid[oidx]   = 0u;
      }
    }
    __syncthreads();
  } else {
    for (int32_t d = 0; d < k_eff; ++d) {
      const float* row = b_logits + static_cast<size_t>(d) * vocab_size;
      glimmer_okc::okc_detail::RowSoftmaxInfo info =
          glimmer_okc::okc_detail::cta_compute_row_softmax(
              row, vocab_size, inv_t, top_k, top_p, s_f64, s_u32);
      spec_devloop_detail::apply_min_p_filter(row, vocab_size, inv_t, min_p, info, s_f64);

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
          if (glimmer_okc::okc_detail::float_to_ord_u32(lx) >= info.tau_key) {
            px = exp((static_cast<double>(lx) - info.row_max) * inv_t) * inv_z;
          }
        }
        s_pdraft[d] = px;

        const int32_t nq = s_nq[d];
        for (int32_t j = 0; j < nq; ++j) {
          const int32_t cid = s_qids[d][j];
          double pc = 0.0;
          const float lc = row[cid];
          if (glimmer_okc::okc_detail::float_to_ord_u32(lc) >= info.tau_key) {
            pc = exp((static_cast<double>(lc) - info.row_max) * inv_t) * inv_z;
          }
          s_pcand[d][j] = pc;
        }
      }
      __syncthreads();
    }

    if (tid == 0) {
      int32_t n_acc = 0;
      double  scale = 1.0;

      if (use_block_verify) {
        s_pi[0] = 1.0;
        for (int32_t s = 1; s <= k_eff; ++s) {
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
        for (int32_t s = k_eff; s >= 1; --s) {
          const double pp = s_pi[s];
          double acc_prob = pp;
          if (s < k_eff && pp > 0.0 && pp < 1.0) {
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
        for (int32_t s = 0; s < k_eff; ++s) {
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

      for (int32_t i = 0; i < n_acc; ++i) b_out[i] = b_draft[i];
      s_nacc_res  = n_acc;
      s_scale_res = scale;

      // Exact online per-depth proposal calibration update (dA / d(log tau_d))
      for (int32_t d = 0; d < K; ++d) {
        const size_t  oidx = static_cast<size_t>(b) * K + d;
        const int32_t nq   = s_nq[d];
        bool  valid_obs = (d < k_eff) && (d <= n_acc) && (nq > 1);
        float exp_acc   = 0.0f;
        float obs_acc   = (d < n_acc) ? 1.0f : 0.0f;
        float grad_d    = 0.0f;
        if (valid_obs) {
          double ea = 0.0, eq_logq = 0.0;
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
            double under_q_logq = 0.0, under_q = 0.0;
            for (int32_t j = 0; j < nq; ++j) {
              const double qc = s_qprobs[d][j];
              const double pc = s_pcand[d][j];
              if (qc > 1.0e-7 && qc < pc) {
                under_q_logq += qc * log(qc);
                under_q      += qc;
              }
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
          glimmer_okc::okc_detail::apply_calib_update_one_depth(
              inline_calib, d, exp_acc, obs_acc, grad_d, 1.0f);
        }
      }
    }
    __syncthreads();
  }

  // Step 3: Exact bonus / residual draw at position t = n_acc
  const int32_t n_acc = s_nacc_res;
  const double  scale = s_scale_res;
  const double  u_fin = static_cast<double>(__ldg(b_unif + K));
  int32_t bonus = 0;

  if (n_acc == k_eff) {
    const float* row_k = b_logits + static_cast<size_t>(k_eff) * vocab_size;
    glimmer_okc::okc_detail::RowSoftmaxInfo info =
        glimmer_okc::okc_detail::cta_compute_row_softmax(
            row_k, vocab_size, inv_t, top_k, top_p, s_f64, s_u32);
    spec_devloop_detail::apply_min_p_filter(row_k, vocab_size, inv_t, min_p, info, s_f64);
    bonus = glimmer_okc::okc_detail::cta_sample_softmax_exclude(
        row_k, vocab_size, inv_t, info, -1, u_fin, s_f64, s_u32);
  } else {
    glimmer_okc::okc_detail::RowSoftmaxInfo info;
    info.row_max  = s_row_max[n_acc];
    info.Z        = s_row_z[n_acc];
    info.tau_key  = s_row_tau[n_acc];
    info.argmax_v = s_row_arg[n_acc];
    const float* row_t = b_logits + static_cast<size_t>(n_acc) * vocab_size;
    if (is_copy && copy_rejected) {
      // Exact residual p_res(v) = p(v) / (1 - p(x_k)) for v != x_k
      const int32_t xk = __ldg(b_draft + n_acc);
      bonus = glimmer_okc::okc_detail::cta_sample_softmax_exclude(
          row_t, vocab_size, inv_t, info, xk, u_fin, s_f64, s_u32);
    } else {
      bonus = glimmer_okc::okc_detail::cta_sample_residual_sparse_q(
          row_t, vocab_size, inv_t, info, scale,
          s_qids[n_acc], s_qprobs[n_acc], s_nq[n_acc], u_fin, s_f64, s_u32);
    }
  }

  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

// 4k-bis. Extract contiguous matched_len[B] from GlimmerNgramSamMeta[B] for batched Grace merge (< 1 us)
__global__ __launch_bounds__(32)
void k_glimmer_extract_sam_matched_len(
    const GlimmerNgramSamMeta* __restrict__ d_meta,
    int32_t*                   __restrict__ d_matched_len,
    int32_t B_slots) {
  if (blockIdx.x != 0 || d_meta == nullptr || d_matched_len == nullptr) return;
  for (int b = static_cast<int>(threadIdx.x); b < B_slots; b += static_cast<int>(blockDim.x)) {
    d_matched_len[b] = d_meta[b].matched_len;
  }
}

// 4k-ter. Online Per-Depth Calibration Update for ZE / MZE Tree Modes (`<<<1, 32>>>`, 0B spills!)
// Updates d_tau_depth[0..K-1] smoothly using observed acceptance depth along the verified tree path.
__global__ __launch_bounds__(32)
void k_glimmer_update_tree_calib(
    glimmer_okc::GlimmerProposalCalibView calib,
    const int32_t* __restrict__           d_n_accepted,   // [B]
    const int32_t* __restrict__           d_bypass_flag,  // [B] optional
    int32_t                               B_slots,
    int32_t                               K) {
  if (blockIdx.x != 0 || calib.d_tau_depth == nullptr || d_n_accepted == nullptr) return;
  const int d = static_cast<int>(threadIdx.x);
  if (d >= K || d >= glimmer_okc::kMaxDraftK) return;
  float sum_obs = 0.0f;
  float cnt     = 0.0f;
  for (int32_t b = 0; b < B_slots; ++b) {
    if (d_bypass_flag != nullptr && d_bypass_flag[b] != 0) continue;
    const int32_t na = d_n_accepted[b];
    if (d <= na) {
      sum_obs += (d < na) ? 1.0f : 0.0f;
      cnt += 1.0f;
    }
  }
  if (cnt <= 0.0f) return;
  const float obs = sum_obs / cnt;
  const float alpha = calib.ema_alpha;
  const float prev_obs = calib.d_ema_obs_acc[d];
  const float new_obs  = (calib.d_obs_count[d] < 0.5f) ? obs : ((1.0f - alpha) * prev_obs + alpha * obs);
  calib.d_ema_obs_acc[d] = new_obs;
  calib.d_obs_count[d]  += cnt;
  // Gentle multiplicative temperature nudge toward higher tree match rate when acceptance is low,
  // bounded conservatively inside [tau_min, tau_max] (strictly 0.0 KL lossless for ZE/MZE!).
  if (calib.d_obs_count[d] >= calib.min_samples) {
    const float err = 0.55f - new_obs;  // positive -> slightly broaden/cool toward target entropy
    float tau = calib.d_tau_depth[d] * expf(fminf(fmaxf(0.03f * err, -0.02f), 0.02f));
    if (tau < calib.tau_min) tau = calib.tau_min;
    if (tau > calib.tau_max) tau = calib.tau_max;
    calib.d_tau_depth[d] = tau;
  }
}

// 4k-quad. Stage-2 Multi-CTA Sampled Chain Verifier (paired with 48-CTA k_verify_online_lse_stage1!)
// Dynamically handles BOTH copy-draft (d_bypass_flag[b]==1) and DFlash-2 top-16 (d_bypass_flag[b]==0)
// inside Conditional CUDA WHILE+IF Graphs at 48-CTA speed (~0.16 ms vs ~1.8 ms, 0B spills!).
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_sampled_chain_stage2(
    const float*             __restrict__ target_logits,    // [B, K + 1, V]
    const int32_t*           __restrict__ draft_toks,       // [B, K]
    const int32_t*           __restrict__ d_draft_len,      // [B] optional
    const int32_t*           __restrict__ d_bypass_flag,    // [B] optional (1 = copy draft)
    const int32_t*           __restrict__ cand_ids,         // [B, K, K_Q]
    const float*             __restrict__ q_rows,           // [B, K, K_Q]
    int32_t                               K,
    int32_t                               K_Q,
    int32_t                               vocab_size,
    float                                 temperature,
    const float*             __restrict__ d_uniforms,       // [B, K + 1]
    int32_t                               use_block_verify,
    int32_t                               splits_per_row,
    const glimmer_okc::OkcRowLsePartial* __restrict__ d_lse_partials,
    int32_t*                 __restrict__ d_out_toks,       // [B, K + 1]
    int32_t*                 __restrict__ d_n_accepted,     // [B]
    int32_t*                 __restrict__ d_bonus_tok,      // [B]
    glimmer_okc::GlimmerProposalCalibView inline_calib,
    float*                   __restrict__ d_step_exp_acc,
    float*                   __restrict__ d_step_obs_acc,
    float*                   __restrict__ d_step_grad,
    uint8_t*                 __restrict__ d_step_valid) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ double   s_row_max[kSpecTreeNodes];
  __shared__ double   s_row_z[kSpecTreeNodes];
  __shared__ int32_t  s_row_arg[kSpecTreeNodes];
  __shared__ int32_t  s_qids[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ double   s_qprobs[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ double   s_pcand[kSpecMaxDraftK][kSpecMaxCands];
  __shared__ int32_t  s_nq[kSpecMaxDraftK];
  __shared__ double   s_pdraft[kSpecMaxDraftK];
  __shared__ double   s_qdraft[kSpecMaxDraftK];
  __shared__ double   s_pi[kSpecTreeNodes];
  __shared__ int32_t  s_nacc_res;
  __shared__ int32_t  s_is_copy_res;
  __shared__ int32_t  s_reject_tok_res;
  __shared__ double   s_scale_res;

  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int     tid = threadIdx.x;
  const int32_t kp1 = K + 1;
  const double  inv_t     = 1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f);
  const float   inv_t_f32 = static_cast<float>(inv_t);

  const float*   b_logits = target_logits + static_cast<size_t>(b) * kp1 * vocab_size;
  const int32_t* b_draft  = draft_toks    + static_cast<size_t>(b) * K;
  const int32_t* b_cids   = (cand_ids != nullptr) ? (cand_ids + static_cast<size_t>(b) * K * K_Q) : nullptr;
  const float*   b_qrows  = (q_rows   != nullptr) ? (q_rows   + static_cast<size_t>(b) * K * K_Q) : nullptr;
  const float*   b_unif   = d_uniforms    + static_cast<size_t>(b) * kp1;
  int32_t*       b_out    = d_out_toks    + static_cast<size_t>(b) * kp1;

  // Step 1: Merge S LSE partials per row in parallel (threads 0..K)
  if (tid < kp1) {
    const size_t pbase = (static_cast<size_t>(b) * kp1 + tid) * static_cast<size_t>(splits_per_row);
    double rmax = -DBL_MAX;
    int32_t arg = 0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const glimmer_okc::OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0 && (p.row_max > rmax || (p.row_max == rmax && p.argmax_v < arg))) {
        rmax = p.row_max;
        arg  = p.argmax_v;
      }
    }
    double Z = 0.0;
    for (int32_t s = 0; s < splits_per_row; ++s) {
      const glimmer_okc::OkcRowLsePartial p = d_lse_partials[pbase + s];
      if (p.Z > 0.0) Z += p.Z * exp((p.row_max - rmax) * inv_t);
    }
    s_row_max[tid] = rmax;
    s_row_z[tid]   = Z;
    s_row_arg[tid] = arg;
  }
  __syncthreads();

  if (tid == 0) {
    int32_t k_eff = K;
    if (d_draft_len != nullptr) {
      k_eff = __ldg(d_draft_len + b);
      if (k_eff < 0) k_eff = 0;
      if (k_eff > K) k_eff = K;
    }
    const bool is_copy = (d_bypass_flag != nullptr && __ldg(d_bypass_flag + b) != 0) ||
                         (b_cids == nullptr || b_qrows == nullptr || K_Q <= 0);
    s_is_copy_res = is_copy ? 1 : 0;

    if (is_copy) {
      int32_t n_acc = 0;
      int32_t rej_t = -1;
      for (int32_t d = 0; d < k_eff; ++d) {
        const float* row = b_logits + static_cast<size_t>(d) * vocab_size;
        const int32_t xd = b_draft[d];
        double px = 0.0;
        if (xd >= 0 && xd < vocab_size && s_row_z[d] > 0.0) {
          px = static_cast<double>(__expf((row[xd] - static_cast<float>(s_row_max[d])) * inv_t_f32)) / s_row_z[d];
        }
        if (static_cast<double>(b_unif[d]) < px) {
          b_out[d] = xd;
          n_acc = d + 1;
        } else {
          rej_t = xd;
          break;
        }
      }
      s_nacc_res       = n_acc;
      s_reject_tok_res = rej_t;
      s_scale_res      = 1.0;
      for (int32_t d = 0; d < K; ++d) {
        const size_t oidx = static_cast<size_t>(b) * K + d;
        if (d_step_exp_acc) d_step_exp_acc[oidx] = 0.0f;
        if (d_step_obs_acc) d_step_obs_acc[oidx] = 0.0f;
        if (d_step_grad)    d_step_grad[oidx]    = 0.0f;
        if (d_step_valid)   d_step_valid[oidx]   = 0u;
      }
    } else {
      for (int32_t d = 0; d < K; ++d) {
        if (d >= k_eff) {
          s_nq[d] = 0; s_qdraft[d] = 0.0; s_pdraft[d] = 0.0;
          continue;
        }
        const float* row   = b_logits + static_cast<size_t>(d) * vocab_size;
        const float  rmf   = static_cast<float>(s_row_max[d]);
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
          } else if (nq < kSpecMaxCands) {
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
        for (int32_t s = 1; s <= k_eff; ++s) {
          const double qx = s_qdraft[s - 1];
          const double px = s_pdraft[s - 1];
          if (qx > 0.0 && qx <= 1.0001) {
            const double r = s_pi[s - 1] * px / qx;
            s_pi[s] = (r < 1.0) ? r : 1.0;
          } else {
            s_pi[s] = 0.0;
          }
        }
        for (int32_t s = k_eff; s >= 1; --s) {
          const double pp = s_pi[s];
          double acc_prob = pp;
          if (s < k_eff && pp > 0.0 && pp < 1.0) {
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
          if (static_cast<double>(b_unif[s - 1]) < acc_prob) {
            n_acc = s;
            scale = pp;
            break;
          }
        }
      } else {
        for (int32_t s = 0; s < k_eff; ++s) {
          if (s_qdraft[s] > 0.0 && static_cast<double>(b_unif[s]) * s_qdraft[s] < s_pdraft[s]) {
            n_acc = s + 1;
          } else {
            break;
          }
        }
      }

      for (int32_t i = 0; i < n_acc; ++i) b_out[i] = b_draft[i];
      s_nacc_res       = n_acc;
      s_reject_tok_res = -1;
      s_scale_res      = scale;

      for (int32_t d = 0; d < K; ++d) {
        const size_t oidx = static_cast<size_t>(b) * K + d;
        const int32_t nq  = s_nq[d];
        bool valid_obs = (d < k_eff) && (d <= n_acc) && (nq > 1);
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
          glimmer_okc::okc_detail::apply_calib_update_one_depth(
              inline_calib, d, exp_acc, obs_acc, grad_d, 1.0f);
        }
      }
    }
  }
  __syncthreads();

  const int32_t n_acc   = s_nacc_res;
  const int32_t is_copy = s_is_copy_res;
  const double  scale   = s_scale_res;
  const double  u_fin   = static_cast<double>(__ldg(b_unif + K));
  glimmer_okc::okc_detail::RowSoftmaxInfo info;
  info.row_max  = s_row_max[n_acc];
  info.Z        = s_row_z[n_acc];
  info.tau_key  = 0u;
  info.argmax_v = s_row_arg[n_acc];
  const float* row_t = b_logits + static_cast<size_t>(n_acc) * vocab_size;
  int32_t bonus = 0;
  if (is_copy != 0) {
    bonus = glimmer_okc::okc_detail::cta_sample_softmax_exclude_fast(
        row_t, vocab_size, inv_t_f32, info, s_reject_tok_res, u_fin, s_f64, s_u32);
  } else if (n_acc == K || s_nq[n_acc] <= 0) {
    bonus = glimmer_okc::okc_detail::cta_sample_softmax_exclude_fast(
        row_t, vocab_size, inv_t_f32, info, -1, u_fin, s_f64, s_u32);
  } else {
    bonus = glimmer_okc::okc_detail::cta_sample_residual_sparse_q_fast(
        row_t, vocab_size, inv_t_f32, info, scale,
        s_qids[n_acc], s_qprobs[n_acc], s_nq[n_acc], u_fin, s_f64, s_u32);
  }
  if (tid == 0) {
    b_out[n_acc] = bonus;
    if (d_n_accepted != nullptr) d_n_accepted[b] = n_acc;
    if (d_bonus_tok  != nullptr) d_bonus_tok[b]  = bonus;
  }
}

static inline cudaError_t enqueue_verify_sampled_chain_fast(
    const float*                          target_logits,
    const int32_t*                        draft_toks,
    const int32_t*                        d_draft_len,
    const int32_t*                        d_bypass_flag,
    const int32_t*                        cand_ids,
    const float*                          q_rows,
    int32_t                               batch_size,
    int32_t                               K,
    int32_t                               K_Q,
    int32_t                               vocab_size,
    const float*                          d_temperatures,
    float                                 temperature_imm,
    const int32_t*                        d_top_k,
    int32_t                               top_k_imm,
    const float*                          d_top_p,
    float                                 top_p_imm,
    const float*                          d_min_p,
    float                                 min_p_imm,
    const float*                          d_uniforms,
    int32_t                               use_block_verify,
    int32_t*                              d_out_toks,
    int32_t*                              d_n_accepted,
    int32_t*                              d_bonus_tok,
    glimmer_okc::GlimmerProposalCalibView inline_calib,
    float*                                d_step_exp_acc,
    float*                                d_step_obs_acc,
    float*                                d_step_grad,
    uint8_t*                              d_step_valid,
    const glimmer_okc::GlimmerFastVerifyScratch* scratch,
    cudaStream_t                          stream = 0) {
  if (batch_size <= 0) return cudaSuccess;
  const bool can_fast = (scratch != nullptr && scratch->d_lse_partials != nullptr) &&
                        (d_temperatures == nullptr && d_top_k == nullptr &&
                         d_top_p == nullptr && d_min_p == nullptr) &&
                        !(top_k_imm > 0 && top_k_imm < vocab_size) &&
                        !(top_p_imm > 0.0f && top_p_imm < 1.0f) &&
                        !(min_p_imm > 0.0f);
  if (can_fast) {
    const int32_t kp1 = K + 1;
    const int32_t S   = glimmer_okc::select_verify_splits(batch_size, vocab_size, 0);
    const uint32_t grid1 = static_cast<uint32_t>(batch_size) * static_cast<uint32_t>(kp1) * static_cast<uint32_t>(S);
    glimmer_okc::k_verify_online_lse_stage1<<<grid1, 256u, 0, stream>>>(
        target_logits, kp1, vocab_size, temperature_imm, S, scratch->d_lse_partials);
    k_glimmer_verify_sampled_chain_stage2<<<static_cast<uint32_t>(batch_size), 256u, 0, stream>>>(
        target_logits, draft_toks, d_draft_len, d_bypass_flag, cand_ids, q_rows,
        K, K_Q, vocab_size, temperature_imm, d_uniforms, use_block_verify,
        S, scratch->d_lse_partials, d_out_toks, d_n_accepted, d_bonus_tok,
        inline_calib, d_step_exp_acc, d_step_obs_acc, d_step_grad, d_step_valid);
    return cudaGetLastError();
  }
  k_glimmer_verify_sampled_chain<<<static_cast<uint32_t>(batch_size), 256u, 0, stream>>>(
      target_logits, draft_toks, d_draft_len, d_bypass_flag, cand_ids, q_rows,
      K, K_Q, vocab_size,
      d_temperatures, temperature_imm,
      d_top_k, top_k_imm,
      d_top_p, top_p_imm,
      d_min_p, min_p_imm,
      d_uniforms, use_block_verify,
      d_out_toks, d_n_accepted, d_bonus_tok,
      inline_calib, d_step_exp_acc, d_step_obs_acc, d_step_grad, d_step_valid);
  return cudaGetLastError();
}

// 4l. Unified ZE / MZE Tree & Chain Verifier Kernel (`<<<B, 512>>>`, 0B spills!)
// Dispatches cleanly on-GPU for both M=16 trees and variable-length K=1..15 chains
// using glimmer_okc's exact stateless fixed-randomness Gumbel-Max draw (with min_p!).
__global__ __launch_bounds__(512, 2)
void k_glimmer_verify_ze_or_mze(
    glimmer_okc::GlimmerDFlashTree16View tree,
    const float*    __restrict__         target_logits,  // [B, logit_stride, V]
    int32_t                              num_nodes,      // 1..16 (16 for tree, K+1 for chain)
    int32_t                              logit_stride,   // >= num_nodes
    int32_t                              vocab_size,
    int32_t                              is_mze,         // 0 = ZE (0.0 KL exact), 1 = MZE (p(a) >= p(z))
    const float*    __restrict__         d_temperatures, // [B] optional
    float                                temperature_imm,
    const int32_t*  __restrict__         d_top_k,        // [B] optional
    int32_t                              top_k_imm,
    const float*    __restrict__         d_top_p,        // [B] optional
    float                                top_p_imm,
    const uint64_t* __restrict__         d_req_seeds,    // [B] optional
    uint64_t                             req_seed_imm,
    const int32_t*  __restrict__         d_pos0,         // [B] optional
    int32_t                              pos0_imm,
    const float*    __restrict__         d_min_p   = nullptr,
    float                                min_p_imm = 0.0f) {
  __shared__ int32_t  s_z[kSpecTreeNodes];
  __shared__ float    s_z_logit[kSpecTreeNodes];
  __shared__ uint32_t s_tau[kSpecTreeNodes];
  __shared__ int32_t  s_path[kSpecTreeNodes];

  const int32_t n_eff = (num_nodes > kSpecTreeNodes) ? kSpecTreeNodes : ((num_nodes < 1) ? 1 : num_nodes);
  {
    const int32_t b    = static_cast<int32_t>(blockIdx.x);
    const int     wid  = threadIdx.x >> 5;
    const int     lane = threadIdx.x & 31;
    if (wid < n_eff) {
      const size_t   toff  = static_cast<size_t>(b) * kSpecTreeNodes;
      const size_t   loff  = static_cast<size_t>(b) * static_cast<size_t>(logit_stride);
      const uint64_t seed  = (d_req_seeds    != nullptr) ? __ldg(d_req_seeds + b)    : (req_seed_imm + static_cast<uint64_t>(b));
      const int32_t  pos0  = (d_pos0         != nullptr) ? __ldg(d_pos0 + b)         : pos0_imm;
      const float    temp  = (d_temperatures != nullptr) ? __ldg(d_temperatures + b) : temperature_imm;
      const int32_t  tk    = (d_top_k        != nullptr) ? __ldg(d_top_k + b)        : top_k_imm;
      const float    tp    = (d_top_p        != nullptr) ? __ldg(d_top_p + b)        : top_p_imm;
      const float    mp    = (d_min_p        != nullptr) ? __ldg(d_min_p + b)        : min_p_imm;
      const double   inv_t = 1.0 / static_cast<double>(temp > 1.0e-7f ? temp : 1.0e-7f);
      const int32_t  dep_v = __ldg(tree.d_tree_depth + toff + wid);
      const float*   row_v = target_logits + (loff + wid) * static_cast<size_t>(vocab_size);
      int32_t  z_tok   = 0;
      float    z_logit = -FLT_MAX;
      uint32_t tau_k   = 0u;
      glimmer_okc::okc_detail::warp_fixed_randomness_gumbel_draw(
          row_v, vocab_size, inv_t, tk, tp, seed, pos0 + dep_v,
          z_tok, z_logit, tau_k, mp);
      if (lane == 0) {
        s_z[wid]       = z_tok;
        s_z_logit[wid] = z_logit;
        s_tau[wid]     = tau_k;
      }
    } else if (lane == 0) {
      s_z[wid]       = 0;
      s_z_logit[wid] = -FLT_MAX;
      s_tau[wid]     = 0u;
    }
  }
  __syncthreads();

  const int32_t b    = static_cast<int32_t>(blockIdx.x);
  const int     wid  = threadIdx.x >> 5;
  const int     lane = threadIdx.x & 31;
  const size_t  toff = static_cast<size_t>(b) * kSpecTreeNodes;
  const size_t  loff = static_cast<size_t>(b) * static_cast<size_t>(logit_stride);

  if (!is_mze) {
    // Exact Zero Entropy Speculation (0.0 KL exact)
    if (wid == 0) {
      const bool    own  = (lane < n_eff);
      const int32_t tok  = own ? __ldg(tree.d_tree_tokens + toff + lane) : -1;
      const int32_t par  = own ? __ldg(tree.d_tree_parent + toff + lane) : -2;
      const int32_t pred = own ? s_z[lane] : -1;

      int32_t  cur        = 0;
      int32_t  acc        = 0;
      int32_t  want       = __shfl_sync(0xFFFFFFFFu, pred, 0);
      uint32_t used       = 1u;
      int32_t  my_acc_idx = (lane == 0) ? 0 : -1;
      int32_t  my_out_tok = 0;

      for (int32_t step = 0; step < kSpecMaxDraftK; ++step) {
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

      if (lane < kSpecTreeNodes) {
        tree.d_out_toks[toff + lane]              = my_out_tok;
        tree.d_accepted_tree_indices[toff + lane] = my_acc_idx;
      }
      if (lane == 0) {
        if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
        if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = want;
      }
    }
  } else {
    // Monotone Zero Entropy Speculation (certifiable p(a) >= p(z))
    if (wid == 0 && lane == 0) {
      uint32_t reach      = 1u;
      int32_t  best_node  = 0;
      int32_t  best_depth = 0;

      for (int32_t c = 1; c < n_eff; ++c) {
        const int32_t p = tree.d_tree_parent[toff + c];
        if (p < 0 || p >= c || ((reach >> p) & 1u) == 0u) continue;
        const int32_t a = tree.d_tree_tokens[toff + c];
        if (a < 0 || a >= vocab_size) continue;
        const float la = target_logits[(loff + p) * static_cast<size_t>(vocab_size) + a];
        const uint32_t tpk = s_tau[p];
        const bool in_supp = (tpk == 0u) || (glimmer_okc::okc_detail::float_to_ord_u32(la) >= tpk);
        if (in_supp && la >= s_z_logit[p]) {
          reach |= (1u << c);
          const int32_t dep_c = tree.d_tree_depth[toff + c];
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
        cur = (cur > 0) ? tree.d_tree_parent[toff + cur] : -1;
      }

      for (int32_t i = 0; i < kSpecTreeNodes; ++i) {
        tree.d_accepted_tree_indices[toff + i] = (i <= acc) ? s_path[i] : -1;
        if (i < acc) {
          tree.d_out_toks[toff + i] = tree.d_tree_tokens[toff + s_path[i + 1]];
        } else if (i == acc) {
          tree.d_out_toks[toff + i] = s_z[best_node];
        } else {
          tree.d_out_toks[toff + i] = 0;
        }
      }
      if (tree.d_n_accepted) tree.d_n_accepted[b] = acc;
      if (tree.d_bonus_tok)  tree.d_bonus_tok[b]  = s_z[best_node];
    }
  }
}

// Host dispatcher choosing 2-stage 48-CTA / 16-CTA glimmer_okc::launch_verify_{ze,mze}_tree16_fast
// (with exact min_p support!) when uniform M=16 batch params apply, or k_glimmer_verify_ze_or_mze
// for variable num_nodes / per-slot temp/top_k/top_p params.
static inline cudaError_t enqueue_verify_ze_or_mze(
    GlimmerSpecMode                             mode,
    glimmer_okc::GlimmerDFlashTree16View        tree,
    const float*                                d_target_logits,
    int32_t                                     batch_size,
    int32_t                                     num_nodes,
    int32_t                                     logit_stride,
    int32_t                                     vocab_size,
    const float*                                d_temperatures,
    float                                       temperature_imm,
    const int32_t*                              d_top_k,
    int32_t                                     top_k_imm,
    const float*                                d_top_p,
    float                                       top_p_imm,
    const uint64_t*                             d_req_seeds,
    uint64_t                                    req_seed_imm,
    const int32_t*                              d_pos0,
    int32_t                                     pos0_imm,
    cudaStream_t                                stream    = 0,
    const float*                                d_min_p   = nullptr,
    float                                       min_p_imm = 0.0f,
    const glimmer_okc::GlimmerFastVerifyScratch* scratch  = nullptr) {
  if (batch_size <= 0) return cudaSuccess;
  const bool use_okc_direct = (num_nodes == kSpecTreeNodes) &&
                              (logit_stride == kSpecTreeNodes) &&
                              (d_temperatures == nullptr) &&
                              (d_top_k == nullptr) &&
                              (d_top_p == nullptr);
  if (use_okc_direct) {
    if (mode == SPEC_HYPERDRIVE_MZE) {
      return glimmer_okc::launch_verify_mze_tree16_fast(
          tree, d_target_logits, vocab_size, temperature_imm, top_k_imm, top_p_imm,
          d_req_seeds, req_seed_imm, d_pos0, pos0_imm,
          batch_size, stream, 0, scratch, min_p_imm, d_min_p);
    }
    return glimmer_okc::launch_verify_ze_tree16_fast(
        tree, d_target_logits, vocab_size, temperature_imm, top_k_imm, top_p_imm,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm,
        batch_size, stream, 0, scratch, min_p_imm, d_min_p);
  }
  const int32_t is_mze = (mode == SPEC_HYPERDRIVE_MZE) ? 1 : 0;
  k_glimmer_verify_ze_or_mze<<<static_cast<uint32_t>(batch_size), 512, 0, stream>>>(
      tree, d_target_logits, num_nodes, logit_stride, vocab_size, is_mze,
      d_temperatures, temperature_imm, d_top_k, top_k_imm, d_top_p, top_p_imm,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, d_min_p, min_p_imm);
  return cudaGetLastError();
}

// 4l-w64. 2-Stage 0B-Spill W=64 Exponential-Race / Zero-Entropy (ZE) Tree-64 Verifier
// Bit-exact RNG parity with `glimmer_okc::gumbel_noise_f64` (isomorphic to Exponential-Race
// `argmin_v (-log(u_v) / p_v)` == `argmax_v (z_v / T - log(-log(u_v)))`, exact 0.000000 KL!).
// Reuses `state->cascade_tree.view.d_verify_partials` ([B, 32, 8] = 256*B partials -> up to S=4 splits/node!).
static constexpr int32_t kTree64VerifySplitMax =
    (glimmer_cascade::kTree32Nodes * glimmer_cascade::kCascadeVerifySplitMax) / kSpecTree64Nodes;
static_assert(kTree64VerifySplitMax >= 1 &&
                  kSpecTree64Nodes * kTree64VerifySplitMax <=
                      glimmer_cascade::kTree32Nodes * glimmer_cascade::kCascadeVerifySplitMax,
              "kTree64VerifySplitMax must fit inside CascadeNodePartial[32 * kCascadeVerifySplitMax]");

// Stage 1 (Unfiltered full-vocab, float4 __ldg, need_g > 38.0 bound pruning, 0B spills on sm_86/89/120a/121a!)
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_tree64_ze_stage1(
    glimmer_tree64::GlimmerOmniTree64View           tree,
    const float*                       __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                                         vocab_size,
    float                                           temperature,
    const uint64_t*                    __restrict__ d_req_seeds,
    uint64_t                                        req_seed_imm,
    const int32_t*                     __restrict__ d_pos0,
    int32_t                                         pos0_imm,
    int32_t                                         splits_per_node,  // S in [1, kTree64VerifySplitMax]
    glimmer_cascade::CascadeNodePartial* __restrict__ d_partials,     // [B, 64, S]
    int32_t                                         logits_seq_stride = kSpecTree64Nodes) {
  __shared__ double  s_g[8];
  __shared__ int32_t s_v[8];
  __shared__ float   s_lv[8];

  const int32_t S          = max(splits_per_node, 1);
  const int32_t bid        = static_cast<int32_t>(blockIdx.x);
  const int32_t split_id   = bid % S;
  const int32_t bn         = bid / S;
  const int32_t node_v     = bn & 63;
  const int32_t b          = bn >> 6;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kSpecTree64Nodes;
  const size_t  node_off   = static_cast<size_t>(b) * kSpecTree64Nodes + node_v;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kSpecTree64Nodes), seq_stride)
      : min(kSpecTree64Nodes, seq_stride);

  if (node_v >= active || (node_v > 0 && __ldg(tree.d_tree_parent + node_off) == -2)) {
    if (threadIdx.x == 0) {
      glimmer_cascade::CascadeNodePartial p;
      p.best_g   = -DBL_MAX;
      p.best_tok = 0x7FFFFFFF;
      p.best_lv  = -FLT_MAX;
      d_partials[node_off * S + split_id] = p;
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const uint64_t seed      = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                      : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0      = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const int32_t  abs_pos   = pos0 + __ldg(tree.d_tree_depth + node_off);
  const bool     greedy    = !(temperature > 0.0f);
  const double   inv_t     = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));

  const float* row_v = target_logits + logit_row * static_cast<size_t>(vocab_size);

  const int32_t chunk4  = (((vocab_size + 3) >> 2) + S - 1) / S;
  const int32_t v_begin = min(vocab_size, (split_id * chunk4) << 2);
  const int32_t v_end   = min(vocab_size, ((split_id + 1) * chunk4) << 2);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;
  double  prune_g = -DBL_MAX;

  if (v_begin < v_end) {
    if (greedy) {
      for (int32_t v = v_begin + tid; v < v_end; v += 256) {
        const float lv = __ldg(row_v + v);
        if (!isfinite(lv)) continue;
        const double g = static_cast<double>(lv);
        if (g > best_g || (g == best_g && v < best_v)) {
          best_g  = g;
          best_v  = v;
          best_lv = lv;
        }
      }
    } else if ((reinterpret_cast<uintptr_t>(row_v) & 15u) == 0u) {
      const int32_t idx4_beg = v_begin >> 2;
      const int32_t idx4_end = v_end >> 2;
      const float4* l4 = reinterpret_cast<const float4*>(row_v);
      int32_t iter = 0;
      for (int32_t base4 = idx4_beg; base4 < idx4_end; base4 += 256, ++iter) {
        const int32_t idx4 = base4 + tid;
        if (idx4 < idx4_end) {
          const float4 f4 = __ldg(l4 + idx4);
          const int32_t v0 = idx4 << 2;
          if (isfinite(f4.x)) glimmer_okc::okc_detail::eval_gumbel_pruned(f4.x, v0 + 0, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          if (isfinite(f4.y)) glimmer_okc::okc_detail::eval_gumbel_pruned(f4.y, v0 + 1, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          if (isfinite(f4.z)) glimmer_okc::okc_detail::eval_gumbel_pruned(f4.z, v0 + 2, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          if (isfinite(f4.w)) glimmer_okc::okc_detail::eval_gumbel_pruned(f4.w, v0 + 3, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, glimmer_okc::okc_detail::warp_max_f64(best_g), 0);
        }
      }
      const int32_t tail_v = (idx4_end << 2) + tid;
      if (tail_v < v_end) {
        const float lv = __ldg(row_v + tail_v);
        if (isfinite(lv)) {
          glimmer_okc::okc_detail::eval_gumbel_pruned(lv, tail_v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
      }
    } else {
      int32_t iter = 0;
      for (int32_t base = v_begin; base < v_end; base += 256, ++iter) {
        const int32_t v = base + tid;
        if (v < v_end) {
          const float lv = __ldg(row_v + v);
          if (isfinite(lv)) {
            glimmer_okc::okc_detail::eval_gumbel_pruned(lv, v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
          }
        }
        if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
          prune_g = __shfl_sync(0xFFFFFFFFu, glimmer_okc::okc_detail::warp_max_f64(best_g), 0);
        }
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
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
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg,  o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv,  o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      glimmer_cascade::CascadeNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off * S + split_id] = p;
    }
  }
}

// Stage 1 (Truncated top_k / min_p / top_p, 1 CTA/node, 256 thr, 0B spills on sm_86/89/120a/121a!)
__global__ __launch_bounds__(256, 4)
void k_glimmer_verify_tree64_ze_topk_stage1(
    glimmer_tree64::GlimmerOmniTree64View           tree,
    const float*                       __restrict__ target_logits,    // [B, logits_seq_stride, V]
    int32_t                                         vocab_size,
    float                                           temperature,
    int32_t                                         top_k,
    float                                           top_p,
    const uint64_t*                    __restrict__ d_req_seeds,
    uint64_t                                        req_seed_imm,
    const int32_t*                     __restrict__ d_pos0,
    int32_t                                         pos0_imm,
    glimmer_cascade::CascadeNodePartial* __restrict__ d_partials,     // [B, 64] (S = 1)
    float                                           min_p             = 0.0f,
    const float*                       __restrict__ d_min_p           = nullptr,
    int32_t                                         logits_seq_stride = kSpecTree64Nodes) {
  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ int32_t  s_v[8];
  __shared__ float    s_lv[8];

  const int32_t bn         = static_cast<int32_t>(blockIdx.x);
  const int32_t node_v     = bn & 63;
  const int32_t b          = bn >> 6;
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kSpecTree64Nodes;
  const size_t  node_off   = static_cast<size_t>(b) * kSpecTree64Nodes + node_v;

  const int32_t active = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kSpecTree64Nodes), seq_stride)
      : min(kSpecTree64Nodes, seq_stride);

  if (node_v >= active || (node_v > 0 && __ldg(tree.d_tree_parent + node_off) == -2)) {
    if (threadIdx.x == 0) {
      glimmer_cascade::CascadeNodePartial p;
      p.best_g   = -DBL_MAX;
      p.best_tok = 0x7FFFFFFF;
      p.best_lv  = -FLT_MAX;
      d_partials[node_off] = p;
    }
    return;
  }

  const int tid  = threadIdx.x;
  const int lane = tid & 31;
  const int wid  = tid >> 5;

  const size_t   logit_row = static_cast<size_t>(b) * static_cast<size_t>(seq_stride) + node_v;
  const uint64_t seed      = (d_req_seeds != nullptr) ? __ldg(d_req_seeds + b)
                                                      : (req_seed_imm + static_cast<uint64_t>(b));
  const int32_t  pos0      = (d_pos0      != nullptr) ? __ldg(d_pos0 + b) : pos0_imm;
  const float    eff_mp    = (d_min_p     != nullptr) ? __ldg(d_min_p + b) : min_p;
  const int32_t  abs_pos   = pos0 + __ldg(tree.d_tree_depth + node_off);
  const bool     greedy    = !(temperature > 0.0f);
  const double   inv_t     = greedy ? 1.0 : (1.0 / static_cast<double>(temperature > 1.0e-7f ? temperature : 1.0e-7f));
  const float*   row_v     = target_logits + logit_row * static_cast<size_t>(vocab_size);

  double  best_g  = -DBL_MAX;
  int32_t best_v  = 0x7FFFFFFF;
  float   best_lv = -FLT_MAX;

  if (greedy) {
    for (int32_t v = tid; v < vocab_size; v += 256) {
      const float lv = __ldg(row_v + v);
      if (!isfinite(lv)) continue;
      const double g = static_cast<double>(lv);
      if (g > best_g || (g == best_g && v < best_v)) {
        best_g  = g;
        best_v  = v;
        best_lv = lv;
      }
    }
  } else {
    uint32_t tau_k = 0u;
    const bool need_trunc = (top_k > 0 && top_k < vocab_size) || (top_p > 0.0f && top_p < 1.0f) || (eff_mp > 0.0f);
    if (need_trunc) {
      tau_k = glimmer_cascade::detail::cta_compute_row_tau_key(
          row_v, vocab_size, inv_t, top_k, top_p, eff_mp, s_f64, s_u32);
    }

    double prune_g = -DBL_MAX;
    int32_t iter = 0;
    for (int32_t base = 0; base < vocab_size; base += 256, ++iter) {
      const int32_t v = base + tid;
      if (v < vocab_size) {
        const float lv = __ldg(row_v + v);
        if (isfinite(lv) && (tau_k == 0u || glimmer_okc::okc_detail::float_to_ord_u32(lv) >= tau_k)) {
          glimmer_okc::okc_detail::eval_gumbel_pruned(lv, v, inv_t, seed, abs_pos, prune_g, best_g, best_v, best_lv);
        }
      }
      if (iter == 0 || iter == 1 || iter == 4 || iter == 12) {
        prune_g = __shfl_sync(0xFFFFFFFFu, glimmer_okc::okc_detail::warp_max_f64(best_g), 0);
      }
    }
  }

  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const double  og  = __shfl_down_sync(0xFFFFFFFFu, best_g,  o);
    const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, best_v,  o);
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
      const double  og  = __shfl_down_sync(0xFFFFFFFFu, wg,  o);
      const int32_t ov  = __shfl_down_sync(0xFFFFFFFFu, wv,  o);
      const float   olv = __shfl_down_sync(0xFFFFFFFFu, wlv, o);
      if (og > wg || (og == wg && ov < wv)) {
        wg  = og;
        wv  = ov;
        wlv = olv;
      }
    }
    if (lane == 0) {
      glimmer_cascade::CascadeNodePartial p;
      p.best_g   = wg;
      p.best_tok = wv;
      p.best_lv  = wlv;
      d_partials[node_off] = p;
    }
  }
}

// Stage 2: 2-Warp (64-thread) Reduction across S Splits + Exact 64-Node Tree Walk (0B spills!)
__global__ __launch_bounds__(64, 8)
void k_glimmer_verify_tree64_ze_stage2(
    glimmer_tree64::GlimmerOmniTree64View                 tree,
    const glimmer_cascade::CascadeNodePartial* __restrict__ d_partials,  // [B, 64, S]
    int32_t                                               splits_per_node,
    int32_t                                               logits_seq_stride = kSpecTree64Nodes) {
  __shared__ int32_t  s_tok[kSpecTree64Nodes];
  __shared__ int32_t  s_dep[kSpecTree64Nodes];
  __shared__ int32_t  s_pred[kSpecTree64Nodes];
  __shared__ uint32_t s_m[2];
  __shared__ uint32_t s_c[2];

  const int32_t b          = static_cast<int32_t>(blockIdx.x);
  const int32_t tid        = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t wid        = tid >> 5;                           // 0..1
  const int32_t lane       = tid & 31;                           // 0..31
  const size_t  t_base     = static_cast<size_t>(b) * kSpecTree64Nodes;
  const int32_t S          = max(splits_per_node, 1);
  const int32_t seq_stride = (logits_seq_stride > 0) ? logits_seq_stride : kSpecTree64Nodes;
  const int32_t active     = (tree.d_active_nodes != nullptr)
      ? min(min(max(__ldg(tree.d_active_nodes + b), 1), kSpecTree64Nodes), seq_stride)
      : min(kSpecTree64Nodes, seq_stride);

  const bool own = (tid < active);
  int32_t pred = 0;
  if (own) {
    const size_t pbase = (t_base + tid) * static_cast<size_t>(S);
    double  bg = -DBL_MAX;
    int32_t bv = 0x7FFFFFFF;
    for (int32_t s = 0; s < S; ++s) {
      const glimmer_cascade::CascadeNodePartial p = d_partials[pbase + s];
      if (p.best_g > bg || (p.best_g == bg && p.best_tok < bv)) {
        bg = p.best_g;
        bv = p.best_tok;
      }
    }
    if (bv < 0 || bv == 0x7FFFFFFF) bv = 0;
    pred = bv;
  }

  const int32_t my_tok = own ? __ldg(tree.d_tree_tokens + t_base + tid) : -1;
  const int32_t my_par = own ? __ldg(tree.d_tree_parent + t_base + tid) : -2;
  const int32_t my_dep = own ? __ldg(tree.d_tree_depth  + t_base + tid) : 0;

  s_tok[tid]  = my_tok;
  s_dep[tid]  = my_dep;
  s_pred[tid] = pred;
  tree.d_accepted_tree_indices[t_base + tid] = (tid == 0) ? 0 : -1;
  tree.d_out_toks[t_base + tid]              = 0;
  __syncthreads();

  int32_t cur   = 0;
  int32_t n_acc = 0;
  int32_t bonus = s_pred[0];
  int32_t r_dep = -1;
  int32_t r_tok = -1;

  #pragma unroll 1
  for (int32_t step = 0; step < kSpecTree64Nodes; ++step) {
    const int32_t tgt      = s_pred[cur];
    const bool    is_child = own && (tid > cur) && (my_par == cur);
    const bool    is_match = is_child && (my_tok == tgt);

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
        tree.d_out_toks[t_base + n_acc]                  = tgt;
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
    if (tree.d_n_accepted       != nullptr) tree.d_n_accepted[b]       = n_acc;
    if (tree.d_bonus_tok        != nullptr) tree.d_bonus_tok[b]        = bonus;
    if (tree.d_reject_depth     != nullptr) tree.d_reject_depth[b]     = r_dep;
    if (tree.d_reject_draft_tok != nullptr) tree.d_reject_draft_tok[b] = r_tok;
  }
}

static inline cudaError_t enqueue_verify_tree64_ze(
    int32_t                                      batch_size,
    const glimmer_tree64::GlimmerOmniTree64View& tree,
    const float*                                 target_logits,
    int32_t                                      vocab_size,
    float                                        temperature,
    int32_t                                      top_k,
    float                                        top_p,
    const uint64_t*                              d_req_seeds,
    uint64_t                                     req_seed_imm,
    const int32_t*                               d_pos0,
    int32_t                                      pos0_imm,
    float                                        min_p,
    const float*                                 d_min_p,
    glimmer_cascade::CascadeNodePartial*         d_partials,
    cudaStream_t                                 stream            = nullptr,
    int32_t                                      logits_seq_stride = kSpecTree64Nodes) {
  if (batch_size <= 0) return cudaSuccess;
  if (d_partials == nullptr || target_logits == nullptr) return cudaErrorInvalidValue;
  const bool truncated = (top_k > 0 && top_k < vocab_size) ||
                         (top_p > 0.0f && top_p < 1.0f) ||
                         (min_p > 0.0f) || (d_min_p != nullptr);
  if (!truncated) {
    const int32_t S = glimmer_hw::glimmer_device_profile().verify_gumbel_splits(
        batch_size, kSpecTree64Nodes, kTree64VerifySplitMax);
    k_glimmer_verify_tree64_ze_stage1<<<
        static_cast<uint32_t>(batch_size * kSpecTree64Nodes * S), 256u, 0, stream>>>(
        tree, target_logits, vocab_size, temperature,
        d_req_seeds, req_seed_imm, d_pos0, pos0_imm, S, d_partials, logits_seq_stride);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess) return ce;
    k_glimmer_verify_tree64_ze_stage2<<<static_cast<uint32_t>(batch_size), 64u, 0, stream>>>(
        tree, d_partials, S, logits_seq_stride);
    return cudaGetLastError();
  }
  k_glimmer_verify_tree64_ze_topk_stage1<<<
      static_cast<uint32_t>(batch_size * kSpecTree64Nodes), 256u, 0, stream>>>(
      tree, target_logits, vocab_size, temperature, top_k, top_p,
      d_req_seeds, req_seed_imm, d_pos0, pos0_imm, d_partials, min_p, d_min_p, logits_seq_stride);
  cudaError_t ce = cudaGetLastError();
  if (ce != cudaSuccess) return ce;
  k_glimmer_verify_tree64_ze_stage2<<<static_cast<uint32_t>(batch_size), 64u, 0, stream>>>(
      tree, d_partials, 1, logits_seq_stride);
  return cudaGetLastError();
}

// 4m. Batched Multi-Slot GPU SAM/N-Gram Dynamic-Count Ingest (`<<<B, 32>>>`, 0B spills!)
__global__ __launch_bounds__(32)
void k_glimmer_ngram_sam_ingest_batch_dev_count(
    const GlimmerNgramSamSlotState* __restrict__ d_slots,
    const int32_t*                  __restrict__ d_slot_ids,
    int32_t                                      B_slots,
    const int32_t*                  __restrict__ d_round_emitted,    // [B, row_stride]
    const int32_t*                  __restrict__ d_round_n_emitted,  // [B]
    int32_t                                      max_n_new,
    int32_t                                      row_stride = kSpecBlockStride) {
  if (threadIdx.x != 0) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  if (b >= B_slots || d_slots == nullptr || d_round_emitted == nullptr || d_round_n_emitted == nullptr) return;
  const int32_t sid = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
  const GlimmerNgramSamSlotState& st = d_slots[sid];
  if (!st.valid()) return;
  int32_t n_new = d_round_n_emitted[b];
  if (n_new <= 0) return;
  if (n_new > max_n_new) n_new = max_n_new;
  const int32_t stride = (row_stride > 0) ? row_stride : kSpecBlockStride;
  const int32_t* row = d_round_emitted + static_cast<size_t>(b) * stride;
  for (int32_t i = 0; i < n_new; ++i) {
    ngram_sam_detail::ingest_one_token(st, row[i]);
  }
}

// 4n. Guarded Zero-Host-Sync DFlash-2 Context KV Injection Helper
// Never overwrites live SWA-2048 ring slots past *d_n_committed, and supports
// non-contiguous tree compaction via optional d_tree_indices[0..n_committed-1].
__global__ __launch_bounds__(128)
void k_glimmer_inject_ctx_kv_fp16_verified(
    const float*   __restrict__ kv_in,           // [M_max, 2048]
    __half*        __restrict__ kc_layer,        // [nkv, swa, 128]
    __half*        __restrict__ vc_layer,        // [nkv, swa, 128]
    const float*   __restrict__ k_norm,          // [128]
    const float*   __restrict__ inv_freq,        // [64]
    const int32_t* __restrict__ d_start_pos,     // [1] old_pos0
    const int32_t* __restrict__ d_n_committed,   // [1] n_emit (0..M_max)
    const int32_t* __restrict__ d_tree_indices,  // optional [16] (nullptr -> linear 0..n-1)
    int32_t M_max, int32_t nkv, int32_t swa, float eps,
    int32_t is_neutr, strata::FastSplineTables tbl) {
  const int kv = static_cast<int>(blockIdx.x);
  const int mi = static_cast<int>(blockIdx.y);
  if (kv >= nkv || mi >= M_max) return;
  const int32_t n_comm = (d_n_committed != nullptr) ? __ldg(d_n_committed) : M_max;
  if (mi >= n_comm) return;

  int32_t src_mi = mi;
  if (d_tree_indices != nullptr) {
    src_mi = __ldg(d_tree_indices + mi);
    if (src_mi < 0 || src_mi >= M_max) return;
  }

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t pos  = ((d_start_pos != nullptr) ? __ldg(d_start_pos) : 0) + mi;
  const int32_t slot = pos % swa;

  const int kv_dim = nkv * 128;
  const float* row = kv_in + static_cast<size_t>(src_mi) * (2 * kv_dim);
  const float* ki  = row + kv * 128;
  const float* vi  = row + kv_dim + kv * 128;

  __half* kd = kc_layer + (static_cast<size_t>(kv) * swa + slot) * 128;
  __half* vd = vc_layer + (static_cast<size_t>(kv) * swa + slot) * 128;

  vd[tid] = __float2half_rn(fminf(fmaxf(__ldg(vi + tid), -65000.0f), 65000.0f));

  __shared__ float s_k[128];
  __shared__ float s_red[4];
  const float kv_v = __ldg(ki + tid);
  float sq = df2_detail::warp_sum(kv_v * kv_v);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    float ex = 0.0f, tl = 0.0f;
    const float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    s_red[0] = df2_detail::fast_rsqrt(tot * (1.0f / 128.0f) + eps, is_neutr, tbl, &ex, &tl);
  }
  __syncthreads();
  s_k[tid] = (kv_v * s_red[0]) * __ldg(k_norm + tid);
  __syncthreads();

  if (tid < 64) {
    float sa, ca;
    df2_detail::rope_sincos_f64(pos, __ldg(inv_freq + tid), sa, ca);
    const float a = s_k[tid], b = s_k[tid + 64];
    s_k[tid]      = a * ca - b * sa;
    s_k[tid + 64] = b * ca + a * sa;
  }
  __syncthreads();
  kd[tid] = __float2half_rn(fminf(fmaxf(s_k[tid], -65000.0f), 65000.0f));
}

__global__ __launch_bounds__(32)
void k_glimmer_sync_kv_len_dev(
    int32_t*       __restrict__ d_slot_kv_len,
    int32_t                     slot_id,
    const int32_t* __restrict__ d_new_pos0) {
  if (blockIdx.x == 0 && threadIdx.x == 0 && d_slot_kv_len != nullptr && d_new_pos0 != nullptr) {
    const int32_t v = *d_new_pos0;
    d_slot_kv_len[slot_id] = (v >= 0) ? v : 0;
  }
}

// Convenience zero-host-sync DFlash-2 context KV injection for both linear chains and trees.
// Wave 4: Dispatches through Planar-P6 TMA-Fast `p6_fc` + `L.p6_kv_view`!
// 100% CUDA Graph & Conditional WHILE Graph capturable!
static inline void enqueue_dflash_inject_verified_ctx_kv(
    const GlimmerDFlash2Engine&  dflash,
    int32_t                      slot_id,
    const float*                 d_target_hidden_5xH,  // [M_max, 33280] FP32
    int32_t                      M_max,
    const int32_t*               d_prev_pos0,
    const int32_t*               d_new_pos0,
    const int32_t*               d_n_committed,
    const int32_t*               d_tree_indices,       // nullptr for linear chain
    int32_t                      is_neutr,
    strata::FastSplineTables     tbl,
    cudaStream_t                 stream) {
  if (!dflash.loaded || d_target_hidden_5xH == nullptr || M_max <= 0 ||
      slot_id < 0 || slot_id >= dflash.max_batch_slots) {
    return;
  }
  const int32_t H     = dflash.cfg.hidden_size;
  const int32_t FC_IN = dflash.cfg.num_extract * H;
  const size_t kv_layer_stride = static_cast<size_t>(dflash.cfg.num_kv_heads) * dflash.cfg.sliding_window * 128;
  const size_t kv_slot_stride  = static_cast<size_t>(dflash.cfg.num_layers) * kv_layer_stride;
  __half* kc_slot = dflash.d_kc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;
  __half* vc_slot = dflash.d_vc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;


  const bool use_nv  = (dflash.cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
  const bool use_f16 = !use_nv;

  k_glimmer_quant_f32_to_nvfp4_and_f16<<<M_max, 256, 0, stream>>>(
      d_target_hidden_5xH, dflash.d_act_nv, dflash.d_act_f16, M_max, FC_IN, use_nv, use_f16);
  dflash.dispatch_p6_gemm(dflash.p6_fc, dflash.d_h, M_max, stream);

  k_glimmer_rmsnorm_quant<<<M_max, 256, static_cast<size_t>(H) * sizeof(float), stream>>>(
      dflash.d_h, dflash.d_hidden_norm, dflash.d_x, dflash.d_act_nv, dflash.d_act_f16,
      M_max, H, dflash.cfg.rms_norm_eps, use_nv, use_f16, is_neutr, tbl);

  dim3 g_inj(static_cast<unsigned>(dflash.cfg.num_kv_heads), static_cast<unsigned>(M_max));
  for (int32_t l = 0; l < dflash.cfg.num_layers; ++l) {
    const auto& L = dflash.layers[l];
    dflash.dispatch_p6_gemm(L.p6_kv_view, dflash.d_qkv, M_max, stream);
    k_glimmer_inject_ctx_kv_fp16_verified<<<g_inj, 128, 0, stream>>>(
        dflash.d_qkv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
        L.d_k_norm, dflash.d_inv_freq,
        d_prev_pos0, d_n_committed, d_tree_indices,
        M_max, dflash.cfg.num_kv_heads, dflash.cfg.sliding_window,
        dflash.cfg.rms_norm_eps, is_neutr, tbl);
  }
  if (d_new_pos0 != nullptr) {
    k_glimmer_sync_kv_len_dev<<<1, 32, 0, stream>>>(dflash.d_slot_kv_len, slot_id, d_new_pos0);
  }
}

// Wave 4 Overlapped Context KV Stage (runs on low-priority `state.s_ctx` after `ev_tap49`!)
// Projects fc + hidden_norm + 5L kv_view into isolated `state.d_ctx_kv_stage[5, 16, 2048]`
// concurrently with base layers 49-51 / LM-head / verify (ZERO scratch collision with dflash!).
static inline cudaError_t enqueue_dflash_stage_ctx_kv_async(
    GlimmerSpecDevLoopState&    state,
    const GlimmerDFlash2Engine& dflash,
    const float*                d_target_hidden_5xH,
    int32_t                     M_max,
    int32_t                     is_neutr,
    strata::FastSplineTables    tbl,
    cudaStream_t                main_stream = nullptr) {
  if (!dflash.loaded || d_target_hidden_5xH == nullptr || M_max <= 0 || M_max > kSpecMaxVerifyNodes) {
    return cudaErrorInvalidValue;
  }
  if (state.s_ctx == nullptr || state.d_ctx_kv_stage == nullptr ||
      state.ev_tap49 == nullptr || state.ev_ctx_done == nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    const cudaError_t cap_q = cudaStreamIsCapturing(main_stream, &cs);
    if (cap_q != cudaSuccess) {
      (void)cudaGetLastError();
      return cudaErrorStreamCaptureUnsupported;
    }
    if (cs != cudaStreamCaptureStatusNone) {
      return cudaErrorStreamCaptureUnsupported;
    }
    cudaError_t init_ce = state.init_async_ctx_stream(main_stream);
    if (init_ce != cudaSuccess) return init_ce;
  }

  cudaError_t ce = cudaStreamWaitEvent(state.s_ctx, state.ev_tap49, 0);
  if (ce != cudaSuccess) return ce;

  const int32_t H     = dflash.cfg.hidden_size;
  const int32_t FC_IN = dflash.cfg.num_extract * H;
  const size_t  kv_stage_layer_stride = static_cast<size_t>(kSpecMaxVerifyNodes) * (2 * dflash.cfg.num_kv_heads * 128);
  const bool use_nv  = (dflash.cfg.gemm_mode == GemmMode::W4A4_NVFP4_TC);
  const bool use_f16 = !use_nv;

  k_glimmer_quant_f32_to_nvfp4_and_f16<<<M_max, 256, 0, state.s_ctx>>>(
      d_target_hidden_5xH, state.d_ctx_act_nv, state.d_ctx_act_f16, M_max, FC_IN, use_nv, use_f16);
  if (use_nv) {
    glimmer_tc::Nvfp4ActMatrix x_fc{state.d_ctx_act_nv.q, state.d_ctx_act_nv.sc, state.d_ctx_act_nv.s2, M_max, FC_IN, FC_IN};
    glimmer_tc::gemm_nvfp4_w4a4(dflash.p6_fc, x_fc, M_max, nullptr, state.d_ctx_h_stage, state.s_ctx, 1.0f);
  } else {
    glimmer_tma::gemm_nvfp4_w4a16_best(
        dflash.p6_fc, nullptr, M_max, nullptr, nullptr, state.d_ctx_h_stage, state.s_ctx, 1.0f,
        state.d_ctx_act_f16, state.d_ctx_part_f32, state.ctx_part_f32_cap);
  }

  k_glimmer_rmsnorm_quant<<<M_max, 256, static_cast<size_t>(H) * sizeof(float), state.s_ctx>>>(
      state.d_ctx_h_stage, dflash.d_hidden_norm, state.d_ctx_x_stage,
      state.d_ctx_act_nv, state.d_ctx_act_f16, M_max, H, dflash.cfg.rms_norm_eps,
      use_nv, use_f16, is_neutr, tbl);

  for (int32_t l = 0; l < dflash.cfg.num_layers; ++l) {
    float* dst_kv = state.d_ctx_kv_stage + static_cast<size_t>(l) * kv_stage_layer_stride;
    if (use_nv) {
      glimmer_tc::Nvfp4ActMatrix x_kv{state.d_ctx_act_nv.q, state.d_ctx_act_nv.sc, state.d_ctx_act_nv.s2, M_max, H, H};
      glimmer_tc::gemm_nvfp4_w4a4(dflash.layers[l].p6_kv_view, x_kv, M_max, nullptr, dst_kv, state.s_ctx, 1.0f);
    } else {
      glimmer_tma::gemm_nvfp4_w4a16_best(
          dflash.layers[l].p6_kv_view, nullptr, M_max, nullptr, nullptr, dst_kv, state.s_ctx, 1.0f,
          state.d_ctx_act_f16, state.d_ctx_part_f32, state.ctx_part_f32_cap);
    }
  }
  return cudaEventRecord(state.ev_ctx_done, state.s_ctx);
}

// Joins low-priority `s_ctx` on `main_stream` and injects ONLY the verified/accepted tokens into SWA-2048!
static inline cudaError_t enqueue_dflash_join_and_inject_staged_ctx_kv(
    const GlimmerSpecDevLoopState& state,
    const GlimmerDFlash2Engine&    dflash,
    int32_t                        slot_id,
    int32_t                        M_max,
    const int32_t*                 d_prev_pos0,
    const int32_t*                 d_new_pos0,
    const int32_t*                 d_n_committed,
    const int32_t*                 d_tree_indices,
    int32_t                        is_neutr,
    strata::FastSplineTables       tbl,
    cudaStream_t                   main_stream) {
  if (!dflash.loaded || state.d_ctx_kv_stage == nullptr || state.ev_ctx_done == nullptr ||
      M_max <= 0 || slot_id < 0 || slot_id >= dflash.max_batch_slots) {
    return cudaErrorInvalidValue;
  }
  cudaError_t ce = cudaStreamWaitEvent(main_stream, state.ev_ctx_done, 0);
  if (ce != cudaSuccess) return ce;

  const size_t kv_layer_stride = static_cast<size_t>(dflash.cfg.num_kv_heads) * dflash.cfg.sliding_window * 128;
  const size_t kv_slot_stride  = static_cast<size_t>(dflash.cfg.num_layers) * kv_layer_stride;
  const size_t kv_stage_layer_stride = static_cast<size_t>(kSpecMaxVerifyNodes) * (2 * dflash.cfg.num_kv_heads * 128);
  __half* kc_slot = dflash.d_kc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;
  __half* vc_slot = dflash.d_vc_pool + static_cast<size_t>(slot_id) * kv_slot_stride;

  dim3 g_inj(static_cast<unsigned>(dflash.cfg.num_kv_heads), static_cast<unsigned>(M_max));
  for (int32_t l = 0; l < dflash.cfg.num_layers; ++l) {
    const auto& L = dflash.layers[l];
    const float* src_kv = state.d_ctx_kv_stage + static_cast<size_t>(l) * kv_stage_layer_stride;
    k_glimmer_inject_ctx_kv_fp16_verified<<<g_inj, 128, 0, main_stream>>>(
        src_kv, kc_slot + l * kv_layer_stride, vc_slot + l * kv_layer_stride,
        L.d_k_norm, dflash.d_inv_freq,
        d_prev_pos0, d_n_committed, d_tree_indices,
        M_max, dflash.cfg.num_kv_heads, dflash.cfg.sliding_window,
        dflash.cfg.rms_norm_eps, is_neutr, tbl);
  }
  if (d_new_pos0 != nullptr) {
    k_glimmer_sync_kv_len_dev<<<1, 32, 0, main_stream>>>(dflash.d_slot_kv_len, slot_id, d_new_pos0);
  }
  return cudaGetLastError();
}

