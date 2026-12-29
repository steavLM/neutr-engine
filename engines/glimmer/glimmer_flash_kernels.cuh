// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_kernels.cuh — Constants & Zero-Spill Glue Kernels
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

namespace glimmer_engine {

static constexpr int32_t kMaxSlots           = 64;
static constexpr int32_t kGlimmerMaxCtx      = 4194304;  // Matches glimmer_qsa4m::kQsa4MMaxCtx
static constexpr int32_t kBatchLogitsRows    = 64;   // Matches TMA M<=64 sweet spot (51.7 MiB -> 2x fewer sampled LM-head passes!)
static constexpr int32_t kPrefillChunk       = 1024;
static constexpr int32_t kMaxPrefillChunkCap = 8192;

static inline int32_t resolve_prefill_chunk_cap(
    const glimmer_hw::GlimmerDeviceProfile& prof,
    bool use_sm120_cublaslt_mlp = false) {
  // Worst-case scratch per prefill row (covers BF16 activations, FP16 scratch,
  // NVFP4 act_h/act_i, attn_ws, and W4A16/cuBLASLt d_mlp_gateup_bf16).
  static constexpr uint64_t kEstScratchBytesPerRow = 240ULL * 1024ULL;
  static constexpr uint64_t kMinFreeHeadroomAboveScratch = 24ULL << 30;

  int32_t cap = kPrefillChunk;
  int32_t max_cap = 4096;
  size_t free_b = 0, total_b = 0;
  const bool have_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
  if (!have_mem) {
    (void)cudaGetLastError();
  }

  // Strictly gate >4096 prefill chunks to high-VRAM (>= 28 GiB) GPUs with ample free VRAM
  // and without sm_120a cuBLASLt MLP (whose prewarmed M buckets stop at 4096 and duplicates weights).
  const bool allow_8192 =
      have_mem &&
      !use_sm120_cublaslt_mlp &&
      (total_b >= (28ULL << 30)) &&
      (free_b >= (kMinFreeHeadroomAboveScratch + static_cast<uint64_t>(kMaxPrefillChunkCap) * kEstScratchBytesPerRow));
  if (allow_8192) {
    max_cap = kMaxPrefillChunkCap;
  }

  if (const char* ev_max = std::getenv("NEUTR_MAX_PREFILL_CHUNK")) {
    const int v = std::atoi(ev_max);
    if (v > 0) {
      const int rounded = (v + 63) & ~63;
      const int32_t safe_hw_ceil = allow_8192 ? kMaxPrefillChunkCap : 4096;
      max_cap = std::min<int32_t>(safe_hw_ceil, std::max<int32_t>(kPrefillChunk, rounded));
      if (rounded > safe_hw_ceil) {
        std::fprintf(stderr,
                     "[glimmer] NEUTR_MAX_PREFILL_CHUNK=%d clamped to %d (total=%.1f GiB, free=%.1f GiB, sm120_lt=%d)\n",
                     rounded, max_cap,
                     static_cast<double>(total_b) / static_cast<double>(1ULL << 30),
                     static_cast<double>(free_b) / static_cast<double>(1ULL << 30),
                     use_sm120_cublaslt_mlp ? 1 : 0);
      }
    }
  }

  if (prof.major >= 9 && !prof.integrated && prof.num_sms > 64) {
    if (have_mem) {
      if (total_b >= (120ULL << 30)) {
        cap = allow_8192 ? max_cap : 4096;
      } else if (total_b >= (28ULL << 30)) {
        if (use_sm120_cublaslt_mlp && total_b < (40ULL << 30)) {
          cap = 2048;
        } else {
          cap = allow_8192 ? max_cap : 4096;
        }
      }
    }
  } else if (prof.major >= 9 && prof.integrated) {
    if (have_mem) {
      if (prof.sm_arch_tag == 121 && total_b >= (96ULL << 30)) {
        // DGX Spark GB10 128 GiB UMA: df2_taps_cap stays capped at 2048 -> 0 extra d_df2_taps bytes,
        // cuts 8K-128K prefill weight reads!
        cap = allow_8192 ? max_cap : 4096;
      } else if (total_b >= (64ULL << 30)) {
        cap = 2048;
      }
    }
  } else if (prof.major == 8 && !prof.integrated && prof.num_sms > 64) {
    if (have_mem && total_b >= (22ULL << 30)) {
      // 24 GiB RTX 3090 (sm_86) / RTX 4090 (sm_89): halves 2K-8K prefill weight reads (~4.3 GiB headroom).
      cap = 2048;
    }
  }

  if (const char* ev = std::getenv("NEUTR_PREFILL_CHUNK")) {
    const int v = std::atoi(ev);
    if (v > 0) {
      const int rounded = (v + 63) & ~63;
      // Keep >= 1024 so d_df2_taps upper half [512..1023] always fits kMaxBatchSpecTokens=512.
      cap = std::min<int32_t>(max_cap, std::max<int32_t>(kPrefillChunk, rounded));
    }
  }
  cap = std::min<int32_t>(cap, max_cap);
  return cap;
}
static constexpr int32_t kMaxSpecBlock       = 16;   // 1 anchor + 15 drafts
static constexpr int32_t kMaxCascadeBlock    = 32;   // Wave 5 CascadeDF2 Tree-32 block
static constexpr int32_t kMaxHyperFlashBlock = 64;   // Reflexive Hyper-Flash Tree-64 block
static constexpr int32_t kMaxBatchSpecTokens = 512;  // <= 512 packed batch spec tokens (e.g. 32x16 or 64x8)
static_assert(kMaxSlots * 2 <= kMaxBatchSpecTokens, "d_argmax_ids must hold staged burst prefill tokens");
static_assert(kMaxSlots <= kBatchLogitsRows, "kMaxSlots must fit in kBatchLogitsRows");
static constexpr uint64_t kWave9DefaultLosslessFlags =
    GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
    GLIMMER_W8_FLAG_TREE64_OMNITRIE |
    GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;                // 0xFF (strictly inside GLIMMER_W8_LOSSLESS_MASK!)
static_assert((kWave9DefaultLosslessFlags & GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL &&
                  (kWave9DefaultLosslessFlags & ~GLIMMER_W8_LOSSLESS_MASK) == 0ULL,
              "Wave 9 default flags must remain strictly lossless (:8085)");
static constexpr int32_t kHidden             = GLIMMER_HIDDEN_SIZE;        // 6656
static constexpr int32_t kInter              = GLIMMER_INTERMEDIATE_SIZE;  // 19968
static constexpr int32_t kNumLayers          = GLIMMER_NUM_LAYERS;         // 52
static constexpr int32_t kNumSwaLayers       = 39;
static constexpr int32_t kNumGlobLayers      = 13;
static constexpr int32_t kQDim               = GLIMMER_ATTN_Q_DIM;         // 4096
static constexpr int32_t kKvDim              = GLIMMER_ATTN_KV_DIM;        // 256
static constexpr int32_t kQkvGateDim         = kQDim + 2 * kKvDim + kQDim; // 8704
static constexpr int32_t kVocab              = GLIMMER_VOCAB_SIZE;         // 202048
static constexpr int32_t kDFlashTaps         = GLIMMER_DFLASH_N_TAPS;      // 5
static constexpr int32_t kDynCtxShortlistV   = 98304;                      // :8086 ASCII-First DynCtx

// =============================================================================
// Zero-Spill Glue Kernels (All audited at 0B stack / 0B local on sm_121a!)
// =============================================================================

// Capture BF16 hidden state [M, H] entering tap layer into [M, 5 * H] FP32 DFlash-2 buffer.
__global__ __launch_bounds__(256)
void k_glimmer_capture_tap_bf16_to_f32(
    const __nv_bfloat16* __restrict__ d_h,
    float*               __restrict__ d_taps,
    int32_t M,
    int32_t H,
    int32_t tap_idx,
    int32_t n_taps) {
  const int32_t d = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || d >= H) return;
  const float v = __bfloat162float(__ldg(d_h + static_cast<int64_t>(m) * H + d));
  const int64_t dst_off =
      (static_cast<int64_t>(m) * n_taps + tap_idx) * H + d;
  d_taps[dst_off] = v;
}

// Fill device GlimmerMixedBatchPlan for single-sequence M=1..64 Tree-Masked Verify (100% WHILE-Graph safe!)
__global__ __launch_bounds__(64)
void k_glimmer_fill_tree_plan(
    glimmer_mixed::GlimmerMixedBatchPlan* __restrict__ d_plan,
    int32_t                                            slot_id,
    const int32_t*                        __restrict__ d_pos0,
    const uint64_t*                       __restrict__ d_tree_mask,
    const int32_t*                        __restrict__ d_tree_depth,
    int32_t                                            q_len,
    int32_t                                            force_splits) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t n_q = (q_len < 1) ? 1 : ((q_len > glimmer_mixed::kMaxTreeLen) ? glimmer_mixed::kMaxTreeLen : q_len);
  if (tid == 0) {
    d_plan->num_seqs       = 1;
    d_plan->force_n_splits = force_splits;
    d_plan->reserved0      = 0;
    d_plan->reserved1      = 0;
    auto& seq = d_plan->seqs[0];
    seq.slot_id   = slot_id;
    seq.seq_pos0  = *d_pos0;
    seq.q_len     = n_q;
    seq.flags     = glimmer_mixed::kSeqFlagHasTreeMask |
                    glimmer_mixed::kSeqFlagHasTreeDepth |
                    glimmer_mixed::kSeqFlagNoSwaCommit;
    seq.tap_start = 0;
    seq.tap_count = n_q;
  }
  if (tid < glimmer_mixed::kMaxTreeLen) {
    d_plan->seqs[0].tree_mask[tid]  = (tid < n_q && d_tree_mask != nullptr) ? d_tree_mask[tid] : 0ULL;
    d_plan->seqs[0].tree_depth[tid] = (tid < n_q && d_tree_depth != nullptr)
                                          ? static_cast<int8_t>(d_tree_depth[tid])
                                          : static_cast<int8_t>(0);
  }
}

// Single-launch selective commit of staged SWA KV [0 .. n_commit-1] across ALL 39 SWA layers!
// Supports BOTH linear chains (d_tree_indices == nullptr) AND M=16 trees (d_tree_indices != nullptr)!
// Grid: dim3(max_commit, num_swa_layers), Block: 64
__global__ __launch_bounds__(64, 8)
void k_glimmer_commit_all_swa_staged(
    const glimmer_attn::BF16TokenKV* __restrict__ d_spec_stage,  // [num_swa_layers, swa_stage_stride]
    int32_t                                       swa_stage_stride,
    uint8_t*                         __restrict__ swa_slot_base, // slot's SWA base pointer
    size_t                                        swa_layer_bytes,
    const int32_t*                   __restrict__ d_pos0,
    int32_t                                       pos0_host,
    const int32_t*                   __restrict__ d_n_commit,
    int32_t                                       n_commit_host,
    const int32_t*                   __restrict__ d_tree_indices) {
  const int32_t t      = static_cast<int32_t>(blockIdx.x);
  const int32_t s_idx  = static_cast<int32_t>(blockIdx.y);
  const int32_t n_comm = (d_n_commit != nullptr) ? *d_n_commit : n_commit_host;
  if (t >= n_comm) return;

  const int32_t src_t = (d_tree_indices != nullptr) ? d_tree_indices[t] : t;
  if (src_t < 0 || src_t >= swa_stage_stride) return;

  const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  const int32_t pos  = pos0 + t;
  const int32_t blk  = (pos >> 4) & glimmer_attn::kSwaBlockMask;
  const int32_t tr   = pos & 15;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t is_v = tid >> 5;
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;

  const glimmer_attn::BF16TokenKV& st =
      d_spec_stage[static_cast<size_t>(s_idx) * swa_stage_stride + src_t];
  glimmer_attn::BF16Block16KV* ring = reinterpret_cast<glimmer_attn::BF16Block16KV*>(
      swa_slot_base + static_cast<size_t>(s_idx) * swa_layer_bytes);

  const uint4* src = reinterpret_cast<const uint4*>(is_v ? st.v[h_kv] : st.k[h_kv]);
  uint4*       dst = reinterpret_cast<uint4*>(is_v ? ring[blk].head[h_kv].v[tr]
                                                   : ring[blk].head[h_kv].k[tr]);
  dst[c] = __ldg(src + c);
}

// Single-launch batched SWA commit across ALL B slots and ALL 39 SWA layers!
// Grid: dim3(K + 1, num_swa_layers, B), Block: 64
__global__ __launch_bounds__(64, 8)
void k_glimmer_commit_all_swa_staged_batch(
    const glimmer_attn::BF16TokenKV* __restrict__ d_spec_stage,  // [num_swa_layers, swa_stage_stride]
    int32_t                                       swa_stage_stride,
    uint8_t*                         __restrict__ swa_base_all,
    size_t                                        swa_slot_stride,
    size_t                                        swa_layer_bytes,
    const int32_t*                   __restrict__ d_slot_ids,    // [B]
    const int32_t*                   __restrict__ d_pos0_batch,  // [B]
    const int32_t*                   __restrict__ d_n_commit,    // [B]
    int32_t                                       block_stride) { // K + 1
  const int32_t t     = static_cast<int32_t>(blockIdx.x);
  const int32_t s_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t b     = static_cast<int32_t>(blockIdx.z);
  const int32_t n_com = d_n_commit[b];
  if (t >= n_com) return;

  const int32_t sid   = d_slot_ids[b];
  const int32_t pos0  = d_pos0_batch[b];
  const int32_t pos   = pos0 + t;
  const int32_t blk   = (pos >> 4) & glimmer_attn::kSwaBlockMask;
  const int32_t tr    = pos & 15;
  const int32_t src_t = b * block_stride + t;
  if (src_t >= swa_stage_stride) return;

  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t is_v = tid >> 5;
  const int32_t h_kv = (tid >> 4) & 1;
  const int32_t c    = tid & 15;

  const glimmer_attn::BF16TokenKV& st =
      d_spec_stage[static_cast<size_t>(s_idx) * swa_stage_stride + src_t];
  glimmer_attn::BF16Block16KV* ring = reinterpret_cast<glimmer_attn::BF16Block16KV*>(
      swa_base_all + static_cast<size_t>(sid) * swa_slot_stride +
      static_cast<size_t>(s_idx) * swa_layer_bytes);

  const uint4* src = reinterpret_cast<const uint4*>(is_v ? st.v[h_kv] : st.k[h_kv]);
  uint4*       dst = reinterpret_cast<uint4*>(is_v ? ring[blk].head[h_kv].v[tr]
                                                   : ring[blk].head[h_kv].k[tr]);
  dst[c] = __ldg(src + c);
}

// Mask tail entries [n_comm .. max_len) of d_emitted to -1 so DynCtx GPU ingest is 100% WHILE-graph safe!
// Supports up to 64 tokens (Hyper-Flash Tree-64 / M64_SAM_EXTEND) in a single launch (O2).
__global__ __launch_bounds__(64)
void k_glimmer_mask_emitted_tail(
    const int32_t* __restrict__ d_src,
    const int32_t* __restrict__ d_n_comm,
    int32_t*       __restrict__ d_dst,
    int32_t                     max_len) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid < max_len) {
    const int32_t n = *d_n_comm;
    d_dst[tid] = (tid < n) ? d_src[tid] : -1;
  }
}

// Single-launch SMEM-safe compaction of accepted Tree-16/Tree-32 path across ALL 13 Global NoPE layers!
// Copies global_kv[prev_pos0 + d_tree_indices[t]] -> global_kv[prev_pos0 + t] for t=0..n_comm-1.
// Grid: dim3(13), Block: 256 (0B spills, handles cross-block boundaries & arbitrary permutations!)
template <bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(256)
void k_glimmer_compact_global_tree32(
    uint8_t*       __restrict__ global_slot_base,
    size_t                      global_layer_bytes,
    const int32_t* __restrict__ d_prev_pos0,
    const int32_t* __restrict__ d_n_commit,
    const int32_t* __restrict__ d_tree_indices) {
  const int32_t g_idx  = static_cast<int32_t>(blockIdx.x);
  const int32_t tid    = static_cast<int32_t>(threadIdx.x);
  const int32_t n_comm = *d_n_commit;
  if (n_comm <= 1 || n_comm > kMaxCascadeBlock || d_tree_indices == nullptr) return;
  const int32_t pos0   = *d_prev_pos0;
  uint8_t* layer_ptr   = global_slot_base + static_cast<size_t>(g_idx) * global_layer_bytes;

  if constexpr (GLOBAL_IS_NVFP4) {
    // 32 tokens x 2 heads x (64B q + 8B sc) x 2 (K,V) = 9,216 B SMEM
    __shared__ uint8_t s_kq[kMaxCascadeBlock][2][64];
    __shared__ uint8_t s_ks[kMaxCascadeBlock][2][8];
    __shared__ uint8_t s_vq[kMaxCascadeBlock][2][64];
    __shared__ uint8_t s_vs[kMaxCascadeBlock][2][8];

    auto* g_blk = reinterpret_cast<glimmer_attn::NVFP4Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t src_t = d_tree_indices[t];
      const int32_t spos  = pos0 + src_t;
      const auto&   blk   = g_blk[spos >> 4];
      const int32_t tr    = spos & 15;
      if (tid < 128) {
        const int32_t h  = tid >> 6;
        const int32_t b  = tid & 63;
        s_kq[t][h][b] = blk.head[h].k_q[tr][b];
        s_vq[t][h][b] = blk.head[h].v_q[tr][b];
      } else if (tid < 144) {
        const int32_t i  = tid - 128;
        const int32_t h  = i >> 3;
        const int32_t b  = i & 7;
        s_ks[t][h][b] = blk.head[h].k_sc[tr][b];
        s_vs[t][h][b] = blk.head[h].v_sc[tr][b];
      }
    }
    __syncthreads();
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t dpos = pos0 + t;
      auto&         blk  = g_blk[dpos >> 4];
      const int32_t tr   = dpos & 15;
      if (tid < 128) {
        const int32_t h = tid >> 6;
        const int32_t b = tid & 63;
        blk.head[h].k_q[tr][b] = s_kq[t][h][b];
        blk.head[h].v_q[tr][b] = s_vq[t][h][b];
      } else if (tid < 144) {
        const int32_t i = tid - 128;
        const int32_t h = i >> 3;
        const int32_t b = i & 7;
        blk.head[h].k_sc[tr][b] = s_ks[t][h][b];
        blk.head[h].v_sc[tr][b] = s_vs[t][h][b];
      }
    }
  } else {
    // 32 tokens x 1024 B = 32,768 B SMEM (fits inside default 48 KiB SMEM!)
    __shared__ uint4 s_kv[kMaxCascadeBlock][64];
    auto* g_blk = reinterpret_cast<glimmer_attn::BF16Block16KV*>(layer_ptr);
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t src_t = d_tree_indices[t];
      const int32_t spos  = pos0 + src_t;
      const auto&   blk   = g_blk[spos >> 4];
      const int32_t tr    = spos & 15;
      if (tid < 64) {
        const int32_t is_v = tid >> 5;
        const int32_t h    = (tid >> 4) & 1;
        const int32_t c    = tid & 15;
        const uint4* src = reinterpret_cast<const uint4*>(is_v ? blk.head[h].v[tr] : blk.head[h].k[tr]);
        s_kv[t][tid] = __ldg(src + c);
      }
    }
    __syncthreads();
    for (int32_t t = 0; t < n_comm; ++t) {
      const int32_t dpos = pos0 + t;
      auto&         blk  = g_blk[dpos >> 4];
      const int32_t tr   = dpos & 15;
      if (tid < 64) {
        const int32_t is_v = tid >> 5;
        const int32_t h    = (tid >> 4) & 1;
        const int32_t c    = tid & 15;
        uint4* dst = reinterpret_cast<uint4*>(is_v ? blk.head[h].v[tr] : blk.head[h].k[tr]);
        dst[c] = s_kv[t][tid];
      }
    }
  }
}

// =============================================================================
// Wave 5 Zero-Spill Glue Kernels (QSA-4M L1/Expand + NoPe-Gist Ingest/Shift/Gate)
// =============================================================================
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED

// Incremental & full-rebuild 32-token L1 mean key builder directly from Global NoPE KV (`0B` spills!)
// Grid: dim3(l1_count, 2, n_layers), Block: 64 threads (1 thread = 2 dims of HD=128)
template <bool IS_NVFP4>
__global__ __launch_bounds__(64, 8)
void k_glimmer_qsa4m_build_l1_from_kv(
    const uint8_t*                          __restrict__ global_kv_base,
    size_t                                               kv_slot_stride_bytes,
    size_t                                               kv_layer_stride_bytes,
    glimmer_qsa4m::GlimmerQsa4MKey<128>*    __restrict__ d_l1_base,
    size_t                                               l1_slot_stride,
    size_t                                               l1_layer_stride,
    size_t                                               l1_head_stride,
    const int32_t*                          __restrict__ d_pos0,
    int32_t                                              slot_id,
    int32_t                                              pos0_host,
    int32_t                                              append_len,
    int32_t                                              g_idx_offset,
    int32_t                                              max_l1_blks,
    int32_t                                              total_seq_len_opt) {
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);  // 0..63
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);   // 0..1
  const int32_t g_idx = g_idx_offset + static_cast<int32_t>(blockIdx.z);
  const int32_t pos0  = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  if (pos0 < 0 || append_len <= 0) return;

  const int32_t touch_end = pos0 + append_len;
  const int32_t seq_len   = (total_seq_len_opt > touch_end) ? total_seq_len_opt : touch_end;
  const int32_t l1_beg    = pos0 >> glimmer_qsa4m::kQsa4ML1Shift;
  const int32_t l1_end    = min(((touch_end - 1) >> glimmer_qsa4m::kQsa4ML1Shift) + 1, max_l1_blks);
  const int32_t l1_blk    = l1_beg + static_cast<int32_t>(blockIdx.x);
  if (l1_blk < 0 || l1_blk >= l1_end) return;

  const int32_t tok_beg = l1_blk << glimmer_qsa4m::kQsa4ML1Shift;
  const int32_t cnt     = min(glimmer_qsa4m::kQsa4ML1Tokens, seq_len - tok_beg);
  if (cnt <= 0) return;

  const uint8_t* kv_layer = global_kv_base +
                            static_cast<size_t>(slot_id) * kv_slot_stride_bytes +
                            static_cast<size_t>(g_idx) * kv_layer_stride_bytes;
  float sum_lo = 0.0f;
  float sum_hi = 0.0f;

  if constexpr (IS_NVFP4) {
    const auto* blks = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_layer);
    const int32_t g16 = tid >> 3;
    const int32_t b16_0 = l1_blk << 1;
    const int32_t cnt0  = min(16, cnt);
    {
      const auto& ht = blks[b16_0].head[h_kv];
      for (int32_t r = 0; r < cnt0; ++r) {
        const uint8_t q_b  = __ldg(&ht.k_q[r][tid]);
        const uint8_t sc_b = __ldg(&ht.k_sc[r][g16]);
        const __half2 val  = __hmul2(glimmer_attn::e2m1x2_to_half2(q_b),
                                     glimmer_attn::ue4m3_broadcast_half2(sc_b));
        const float2 fv    = __half22float2(val);
        sum_lo += fv.x;
        sum_hi += fv.y;
      }
    }
    if (cnt > 16) {
      const auto& ht = blks[b16_0 + 1].head[h_kv];
      const int32_t cnt1 = cnt - 16;
      for (int32_t r = 0; r < cnt1; ++r) {
        const uint8_t q_b  = __ldg(&ht.k_q[r][tid]);
        const uint8_t sc_b = __ldg(&ht.k_sc[r][g16]);
        const __half2 val  = __hmul2(glimmer_attn::e2m1x2_to_half2(q_b),
                                     glimmer_attn::ue4m3_broadcast_half2(sc_b));
        const float2 fv    = __half22float2(val);
        sum_lo += fv.x;
        sum_hi += fv.y;
      }
    }
  } else {
    const auto* blks = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_layer);
    const int32_t b16_0 = l1_blk << 1;
    const int32_t cnt0  = min(16, cnt);
    {
      const auto& ht = blks[b16_0].head[h_kv];
      for (int32_t r = 0; r < cnt0; ++r) {
        const __nv_bfloat162 b2 =
            __ldg(reinterpret_cast<const __nv_bfloat162*>(&ht.k[r][tid * 2]));
        const float2 fv = __bfloat1622float2(b2);
        sum_lo += fv.x;
        sum_hi += fv.y;
      }
    }
    if (cnt > 16) {
      const auto& ht = blks[b16_0 + 1].head[h_kv];
      const int32_t cnt1 = cnt - 16;
      for (int32_t r = 0; r < cnt1; ++r) {
        const __nv_bfloat162 b2 =
            __ldg(reinterpret_cast<const __nv_bfloat162*>(&ht.k[r][tid * 2]));
        const float2 fv = __bfloat1622float2(b2);
        sum_lo += fv.x;
        sum_hi += fv.y;
      }
    }
  }

  const float inv = 1.0f / static_cast<float>(cnt);
  glimmer_qsa4m::GlimmerQsa4MKey<128>* dst =
      d_l1_base +
      static_cast<size_t>(slot_id) * l1_slot_stride +
      static_cast<size_t>(g_idx) * l1_layer_stride +
      static_cast<size_t>(h_kv) * l1_head_stride;
  *reinterpret_cast<__half2*>(&dst[l1_blk].k[tid * 2]) =
      __floats2half2_rn(sum_lo * inv, sum_hi * inv);
}

// Expand QSA-4M 32-token L1 blocks -> 16-token blocks for `glimmer_qsa::k_glimmer_global_attn_qsa_nvfp4*`
// AND atomically record verified C2C Orbital forced block injections (`0B` spills!)
// Grid: dim3(2) [h_kv], Block: 256
__global__ __launch_bounds__(256, 2)
void k_glimmer_qsa4m_expand_l1_to_blk16(
    const uint32_t*                       __restrict__ d_sel_32,      // [2, cap32]
    const int32_t*                        __restrict__ d_cnt_32,      // [2]
    const glimmer_qsa4m::Qsa4MSelectMeta* __restrict__ d_meta,        // [2]
    int32_t                                            cap32,
    const int32_t*                        __restrict__ d_pos0,
    int32_t                                            pos0_host,
    int32_t                                            M,
    int32_t*                              __restrict__ d_sel_16,      // [2, glimmer_qsa::kMaxAttendedBlks]
    int32_t*                              __restrict__ d_cnt_16,      // [2]
    uint64_t*                             __restrict__ d_orb_injected_total,
    int32_t                                            count_orbital_this_layer) {
  const int32_t h_kv = static_cast<int32_t>(blockIdx.x);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t c32  = __ldg(d_cnt_32 + h_kv);
  if (c32 < 0) {
    if (tid == 0) d_cnt_16[h_kv] = -1;
    return;
  }

  const int32_t pos0 = (d_pos0 != nullptr) ? __ldg(d_pos0) : pos0_host;
  const int32_t total_blk16 = ((pos0 + M) + 15) >> 4;
  const uint32_t* src = d_sel_32 + static_cast<size_t>(h_kv) * cap32;
  int32_t*        dst = d_sel_16 + static_cast<size_t>(h_kv) * glimmer_qsa::kMaxAttendedBlks;

  const int32_t eff_c32 = min(c32, glimmer_qsa::kMaxAttendedBlks >> 1);
  int32_t n16 = eff_c32 * 2;
  if (eff_c32 > 0) {
    const int32_t last_b16_hi = static_cast<int32_t>(__ldg(src + (eff_c32 - 1))) * 2 + 1;
    if (last_b16_hi >= total_blk16) n16 -= 1;
  }

  for (int32_t i = tid; i < eff_c32; i += 256) {
    const int32_t b16 = static_cast<int32_t>(__ldg(src + i)) << 1;
    const int32_t o0  = i << 1;
    dst[o0] = b16;
    if (o0 + 1 < n16) dst[o0 + 1] = b16 + 1;
  }

  if (tid == 0) {
    d_cnt_16[h_kv] = n16;
    if (count_orbital_this_layer != 0 && h_kv == 0 && d_meta != nullptr && d_orb_injected_total != nullptr) {
      const int32_t orb_acc = __ldg(&d_meta[0].n_orbital_accepted);
      if (orb_acc > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(d_orb_injected_total),
                  static_cast<unsigned long long>(orb_acc));
      }
    }
  }
}

// Warp-parallel 16-lane NVFP4 quantizer (0 arrays, 0 SMEM, 0B spills — bit-exact with quant_block16_nvfp4<false>!)
__device__ __forceinline__ void quant_bf16_vec128_nvfp4_warp(
    const __nv_bfloat16* __restrict__ src128,
    uint8_t*             __restrict__ dst_q64,
    uint8_t*             __restrict__ dst_sc8,
    int32_t                           tid) {
  const float val = __bfloat162float(__ldg(src128 + tid));
  float am = fabsf(val);
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 8));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 4));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
  am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));

  uint8_t sc8 = 0u;
  float inv = 0.0f;
  if (am > 0.0f) {
    const float raw_sc = fminf(fmaxf(__fdiv_rn(am, 6.0f), glimmer_attn::kFp8E4M3MinSub),
                               glimmer_attn::kFp8E4M3Max);
    sc8 = glimmer_attn::f32_to_ue4m3_rtne(raw_sc);
    if (sc8 == 0u) sc8 = 1u;
    inv = __fdiv_rn(1.0f, glimmer_attn::ue4m3_to_f32(sc8));
  }
  const float v_scaled = val * inv;
  const float v_peer   = __shfl_xor_sync(0xFFFFFFFFu, v_scaled, 1);
  if ((tid & 1) == 0) {
    dst_q64[tid >> 1] = glimmer_attn::f32x2_to_e2m1x2(v_scaled, v_peer);
  }
  if ((tid & 15) == 0) {
    dst_sc8[tid >> 4] = sc8;
  }
}

// Copy `count` tokens from Global NoPE KV [src_pos0 .. src_pos0+count) into NoPeGistFrameDevice
// band [dst_slot0 .. dst_slot0+count) across `n_layers` (1 or 13) x 2 KV heads (`0B` spills!).
// Grid: dim3(count, 2, n_layers), Block: 128
template <bool GLOBAL_IS_NVFP4>
__global__ __launch_bounds__(128, 4)
void k_glimmer_nope_gist_ingest_from_kv(
    const uint8_t* __restrict__ global_slot_base,
    size_t                      global_layer_bytes,
    uint8_t*       __restrict__ frame_k_q,
    uint8_t*       __restrict__ frame_k_sc,
    uint8_t*       __restrict__ frame_v_q,
    uint8_t*       __restrict__ frame_v_sc,
    float*         __restrict__ frame_mass,
    float*         __restrict__ frame_attn_bias,
    int32_t                     frame_cap,
    int32_t                     src_pos0,
    int32_t                     dst_slot0,
    int32_t                     count,
    int32_t                     g_idx_offset) {
  const int32_t t     = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t g_idx = g_idx_offset + static_cast<int32_t>(blockIdx.z);
  const int32_t tid   = static_cast<int32_t>(threadIdx.x);  // 0..127
  if (t >= count) return;

  const int32_t dst_slot = dst_slot0 + t;
  if (dst_slot < 0 || dst_slot >= frame_cap) return;

  const size_t flat_slot =
      (static_cast<size_t>(g_idx) * 2u + static_cast<size_t>(h_kv)) * static_cast<size_t>(frame_cap) +
      static_cast<size_t>(dst_slot);
  uint8_t* dkq  = frame_k_q  + flat_slot * 64u;
  uint8_t* dvq  = frame_v_q  + flat_slot * 64u;
  uint8_t* dksc = frame_k_sc + flat_slot * 8u;
  uint8_t* dvsc = frame_v_sc + flat_slot * 8u;

  const uint8_t* kv_layer = global_slot_base + static_cast<size_t>(g_idx) * global_layer_bytes;
  const int32_t  spos     = src_pos0 + t;
  const int32_t  blk      = spos >> 4;
  const int32_t  tr       = spos & 15;

  if constexpr (GLOBAL_IS_NVFP4) {
    const auto& ht = reinterpret_cast<const glimmer_attn::NVFP4Block16KV*>(kv_layer)[blk].head[h_kv];
    if (tid < 64) {
      dkq[tid] = __ldg(&ht.k_q[tr][tid]);
      dvq[tid] = __ldg(&ht.v_q[tr][tid]);
    } else if (tid < 72) {
      const int32_t s = tid - 64;
      dksc[s] = __ldg(&ht.k_sc[tr][s]);
      dvsc[s] = __ldg(&ht.v_sc[tr][s]);
    }
  } else {
    const auto& ht = reinterpret_cast<const glimmer_attn::BF16Block16KV*>(kv_layer)[blk].head[h_kv];
    quant_bf16_vec128_nvfp4_warp(ht.k[tr], dkq, dksc, tid);
    quant_bf16_vec128_nvfp4_warp(ht.v[tr], dvq, dvsc, tid);
  }

  if (tid == 0) {
    frame_mass[flat_slot]      = 1.0f;
    frame_attn_bias[flat_slot] = 0.0f;
  }
}

// Race-free in-place window overflow move: window[0..n_absorb) -> bridge[0..n_absorb),
// shift window[n_absorb..window_len) -> window[0..window_len-n_absorb), zero vacated window tail (`0B` spills!)
// Grid: dim3(num_heads=26), Block: 256
__global__ __launch_bounds__(256, 2)
void k_glimmer_nope_gist_shift_window_to_bridge(
    uint8_t* __restrict__ frame_k_q,
    uint8_t* __restrict__ frame_k_sc,
    uint8_t* __restrict__ frame_v_q,
    uint8_t* __restrict__ frame_v_sc,
    float*   __restrict__ frame_mass,
    float*   __restrict__ frame_attn_bias,
    int32_t               frame_cap,
    int32_t               bridge_off,
    int32_t               win_off,
    int32_t               window_len,
    int32_t               n_absorb) {
  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);  // 0..255
  if (n_absorb <= 0 || window_len < n_absorb) return;

  const size_t h_base = static_cast<size_t>(h) * static_cast<size_t>(frame_cap);
  uint8_t* kq  = frame_k_q  + h_base * 64u;
  uint8_t* vq  = frame_v_q  + h_base * 64u;
  uint8_t* ksc = frame_k_sc + h_base * 8u;
  uint8_t* vsc = frame_v_sc + h_base * 8u;
  float*   ms  = frame_mass + h_base;
  float*   bi  = frame_attn_bias + h_base;

  auto copy_range = [&](int32_t dst_slot0, int32_t src_slot0, int32_t cnt) {
    // 64 bytes/slot = 4 uint4s/slot for k_q & v_q; 8 bytes/slot = 1 uint2/slot for k_sc & v_sc
    const int32_t total_u4 = cnt * 4;
    for (int32_t idx = tid; idx < total_u4; idx += 256) {
      const int32_t s = idx >> 2;
      const int32_t w = idx & 3;
      reinterpret_cast<uint4*>(kq  + static_cast<size_t>(dst_slot0 + s) * 64u)[w] =
          reinterpret_cast<const uint4*>(kq + static_cast<size_t>(src_slot0 + s) * 64u)[w];
      reinterpret_cast<uint4*>(vq  + static_cast<size_t>(dst_slot0 + s) * 64u)[w] =
          reinterpret_cast<const uint4*>(vq + static_cast<size_t>(src_slot0 + s) * 64u)[w];
    }
    for (int32_t s = tid; s < cnt; s += 256) {
      *reinterpret_cast<uint2*>(ksc + static_cast<size_t>(dst_slot0 + s) * 8u) =
          *reinterpret_cast<const uint2*>(ksc + static_cast<size_t>(src_slot0 + s) * 8u);
      *reinterpret_cast<uint2*>(vsc + static_cast<size_t>(dst_slot0 + s) * 8u) =
          *reinterpret_cast<const uint2*>(vsc + static_cast<size_t>(src_slot0 + s) * 8u);
      ms[dst_slot0 + s] = ms[src_slot0 + s];
      bi[dst_slot0 + s] = bi[src_slot0 + s];
    }
  };

  // 1. Copy oldest n_absorb window tokens -> bridge band
  copy_range(bridge_off, win_off, n_absorb);
  __syncthreads();

  // 2. Shift remaining window tokens left in disjoint chunks of <= n_absorb
  const int32_t keep = window_len - n_absorb;
  for (int32_t base = 0; base < keep; base += n_absorb) {
    const int32_t cnt = min(n_absorb, keep - base);
    copy_range(win_off + base, win_off + base + n_absorb, cnt);
    __syncthreads();
  }

  // 3. Zero mass & attn_bias in vacated window tail [keep .. window_len)
  for (int32_t s = tid; s < n_absorb; s += 256) {
    ms[win_off + keep + s] = 0.0f;
    bi[win_off + keep + s] = 0.0f;
  }
}

// Zero mass & attn_bias on a compacted band (e.g. bridge [bridge_off .. bridge_off + count)) (`0B` spills!)
// Grid: dim3(num_heads=26), Block: 128
__global__ __launch_bounds__(128, 4)
void k_glimmer_nope_gist_zero_band(
    float* __restrict__ frame_mass,
    float* __restrict__ frame_attn_bias,
    int32_t             frame_cap,
    int32_t             band_off,
    int32_t             count) {
  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const size_t  off = static_cast<size_t>(h) * static_cast<size_t>(frame_cap) +
                      static_cast<size_t>(band_off);
  for (int32_t i = tid; i < count; i += 128) {
    frame_mass[off + i]      = 0.0f;
    frame_attn_bias[off + i] = 0.0f;
  }
}

// Apply Glimmer 1.5 sigmoid output gate to M=1 NoPe-Gist attention output + optional fused FP16 output (`0B` spills!)
// Grid: dim3(32) [q_head], Block: 128 [head_dim]
__global__ __launch_bounds__(128, 8)
void k_glimmer_apply_sigmoid_gate_bf16(
    __nv_bfloat16*       __restrict__ attn_out,    // [32, 128] in-place
    const __nv_bfloat16* __restrict__ gate,        // [32, 128]
    __half*              __restrict__ pre_f16_out) {
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 128 + static_cast<int32_t>(threadIdx.x);
  const float   o   = __bfloat162float(attn_out[idx]);
  const float   g   = glimmer_attn::fast_sigmoid(__bfloat162float(__ldg(gate + idx)));
  const float   y   = o * g;
  attn_out[idx] = __float2bfloat16_rn(y);
  if (pre_f16_out != nullptr) {
    pre_f16_out[idx] = __float2half_rn((y != y) ? y : fminf(fmaxf(y, -65504.0f), 65504.0f));
  }
}
#endif  // STRATA_ENABLE_SUPERLUMINAL_ENABLED

// Apply per-slot GPU vocab bitmask to [M, V] FP32 logits (disallowed & tail words -> -1e30f; P0-8!)
__global__ __launch_bounds__(256)
void k_glimmer_apply_logit_mask_f32(
    float*          __restrict__ logits,
    const uint32_t* __restrict__ bitmask,
    int32_t                      n_words,
    int32_t                      M,
    int32_t                      V) {
  const int32_t v = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || v >= V) return;
  const int32_t w = v >> 5;
  if (w >= n_words || (((__ldg(bitmask + w)) >> (v & 31)) & 1u) == 0u) {
    logits[static_cast<int64_t>(m) * V + v] = -1.0e30f;
  }
}

// Fast 1-CTA-per-row FP32 argmax kernel (0 spills, deterministic lowest-ID tie-break)
__global__ __launch_bounds__(256)
void k_glimmer_argmax_f32(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    float*       __restrict__ out_vals,
    int32_t                   M,
    int32_t                   V) {
  const int32_t row  = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const float* src = logits + static_cast<int64_t>(row) * V;
  float   best_v = -3.402823466e+38f;
  int32_t best_i = 0;

  for (int32_t i = tid; i < V; i += 256) {
    const float v = __ldg(src + i);
    if (v > best_v || (v == best_v && i < best_i)) {
      best_v = v;
      best_i = i;
    }
  }

  for (int32_t off = 16; off > 0; off >>= 1) {
    const float   ov = __shfl_down_sync(0xffffffffu, best_v, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  __shared__ float   s_v[8];
  __shared__ int32_t s_i[8];
  if (lane == 0) {
    s_v[warp] = best_v;
    s_i[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float   rv = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
    int32_t ri = (lane < 8) ? s_i[lane] : 0;
    for (int32_t off = 4; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xffffffffu, rv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, ri, off);
      if (ov > rv || (ov == rv && oi < ri)) {
        rv = ov;
        ri = oi;
      }
    }
    if (lane == 0) {
      if (out_ids)  out_ids[row]  = ri;
      if (out_vals) out_vals[row] = rv;
    }
  }
}

// Fast zero-spill Top-2 reduction over [M, V_short] FP32 pre-softcap logits -> mapped full vocab IDs!
// Grid: dim3(M), Block: 256 (0B stack / 0B spills, ~0.05 ms for M=16, V_short=98304!)
__global__ __launch_bounds__(256)
void k_glimmer_top2_shortlist_f32(
    const float*   __restrict__ logits,        // [M, V_short]
    const int32_t* __restrict__ short_to_full, // [V_short]
    int32_t*       __restrict__ out_argmax,    // [M] full vocab ID
    float*         __restrict__ out_max1,      // [M]
    float*         __restrict__ out_max2,      // [M]
    int32_t                     M,
    int32_t                     V_short,
    float                       logit_scale) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= M) return;
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;
  const float*  src  = logits + static_cast<int64_t>(row) * V_short;

  float   v1 = -3.402823466e+38f;
  float   v2 = -3.402823466e+38f;
  int32_t i1 = 0;

  for (int32_t i = tid; i < V_short; i += 256) {
    const float v = __ldg(src + i);
    if (v > v1 || (v == v1 && i < i1)) {
      v2 = v1;
      v1 = v;
      i1 = i;
    } else if (v > v2) {
      v2 = v;
    }
  }

  for (int32_t off = 16; off > 0; off >>= 1) {
    const float   ov1 = __shfl_down_sync(0xffffffffu, v1, off);
    const float   ov2 = __shfl_down_sync(0xffffffffu, v2, off);
    const int32_t oi1 = __shfl_down_sync(0xffffffffu, i1, off);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
      v2 = fmaxf(v1, ov2);
      v1 = ov1;
      i1 = oi1;
    } else {
      v2 = fmaxf(v2, ov1);
    }
  }

  __shared__ float   s_v1[8];
  __shared__ float   s_v2[8];
  __shared__ int32_t s_i1[8];
  if (lane == 0) {
    s_v1[warp] = v1;
    s_v2[warp] = v2;
    s_i1[warp] = i1;
  }
  __syncthreads();

  if (warp == 0) {
    float   rv1 = (lane < 8) ? s_v1[lane] : -3.402823466e+38f;
    float   rv2 = (lane < 8) ? s_v2[lane] : -3.402823466e+38f;
    int32_t ri1 = (lane < 8) ? s_i1[lane] : 0;
    for (int32_t off = 4; off > 0; off >>= 1) {
      const float   ov1 = __shfl_down_sync(0xffffffffu, rv1, off);
      const float   ov2 = __shfl_down_sync(0xffffffffu, rv2, off);
      const int32_t oi1 = __shfl_down_sync(0xffffffffu, ri1, off);
      if (ov1 > rv1 || (ov1 == rv1 && oi1 < ri1)) {
        rv2 = fmaxf(rv1, ov2);
        rv1 = ov1;
        ri1 = oi1;
      } else {
        rv2 = fmaxf(rv2, ov1);
      }
    }
    if (lane == 0) {
      out_argmax[row] = (short_to_full != nullptr) ? __ldg(short_to_full + ri1) : ri1;
      out_max1[row]   = rv1 * logit_scale;
      out_max2[row]   = rv2 * logit_scale;
    }
  }
}

// Assemble verify block [anchor_tok, draft[0 .. K-1]] on device (zero host round-trip!)
__global__ __launch_bounds__(32)
void k_glimmer_build_verify_toks(
    int32_t*       __restrict__ d_verify_toks,
    const int32_t* __restrict__ d_anchor_tok,
    int32_t                     anchor_imm,
    const int32_t* __restrict__ d_draft_toks,
    int32_t                     K) {
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (tid == 0) {
    d_verify_toks[0] = (d_anchor_tok != nullptr) ? *d_anchor_tok : anchor_imm;
  } else if (tid <= K) {
    d_verify_toks[tid] = d_draft_toks[tid - 1];
  }
}

// Assemble packed verify blocks [B, K+1] on device (zero host round-trip!)
__global__ __launch_bounds__(32)
void k_glimmer_build_verify_toks_batch(
    int32_t*       __restrict__ d_verify_toks_flat, // [B * (K + 1)]
    const int32_t* __restrict__ d_anchor_toks,      // [B]
    const int32_t* __restrict__ d_draft_toks_flat,  // [B * K]
    int32_t                     K) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  int32_t* dst = d_verify_toks_flat + b * (K + 1);
  if (tid == 0) {
    dst[0] = d_anchor_toks[b];
  } else if (tid <= K) {
    dst[tid] = d_draft_toks_flat[b * K + (tid - 1)];
  }
}

// Exact greedy / stateless-Gumbel batched verification on device (B warps, 0 spills!)
__global__ __launch_bounds__(32)
void k_glimmer_verify_greedy_batch_dev(
    const int32_t* __restrict__ d_draft_toks_flat,  // [B * K]
    const int32_t* __restrict__ d_valid_draft_lens, // [B] optional
    const int32_t* __restrict__ d_target_pred_flat, // [B * (K + 1)]
    int32_t                     K,
    int32_t*       __restrict__ d_out_emitted_flat, // [B * (K + 1)]
    int32_t*       __restrict__ d_n_accepted,       // [B]
    int32_t*       __restrict__ d_n_commit,         // [B]
    int32_t*       __restrict__ d_next_anchor) {    // [B] optional
  if (threadIdx.x != 0) return;
  const int32_t b = static_cast<int32_t>(blockIdx.x);
  const int32_t* draft = d_draft_toks_flat + b * K;
  const int32_t* pred  = d_target_pred_flat + b * (K + 1);
  int32_t*       emit  = d_out_emitted_flat + b * (K + 1);

  int32_t eff_k = K;
  if (d_valid_draft_lens != nullptr) {
    const int32_t vl = d_valid_draft_lens[b];
    if (vl >= 0 && vl < eff_k) eff_k = vl;
  }
  int32_t acc = 0;
  for (int32_t i = 0; i < eff_k; ++i) {
    const int32_t dt = draft[i];
    const int32_t tp = pred[i];
    if (dt == tp) {
      emit[i] = dt;
      acc += 1;
    } else {
      break;
    }
  }
  const int32_t bonus = pred[acc];
  emit[acc]       = bonus;
  d_n_accepted[b] = acc;
  d_n_commit[b]   = acc + 1;
  if (d_next_anchor != nullptr) d_next_anchor[b] = bonus;
}

// P0-2: Compact DFlash-2 KV pack/unpack kernels (40 MiB -> 2.64-2.95 MiB at 135-144 tokens, 0B spills!)
// Packs [n_slices, swa=2048, 128] FP16 -> [n_slices, df2_toks, 128] FP16 using coalesced 128-bit uint4 ops.
// Grid: dim3((df2_toks + 3) / 4, n_slices), Block: 64 (4 tokens/CTA x 16 threads x 16B = 1024B/CTA!)
__global__ __launch_bounds__(64, 8)
void k_glimmer_df2_kv_pack_compact(
    const __half* __restrict__ src_slot,  // [n_slices, swa, 128]
    __half*       __restrict__ dst_comp,  // [n_slices, df2_toks, 128]
    int32_t                    df2_toks,
    int32_t                    swa) {
  const int32_t sl  = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 4);
  const int32_t c16 = static_cast<int32_t>(threadIdx.x) & 15;  // 16 x uint4 = 256B = 128 halves
  if (tok >= df2_toks) return;
  const uint4* s4 = reinterpret_cast<const uint4*>(
      src_slot + (static_cast<size_t>(sl) * swa + tok) * 128);
  uint4* d4 = reinterpret_cast<uint4*>(
      dst_comp + (static_cast<size_t>(sl) * df2_toks + tok) * 128);
  d4[c16] = __ldg(s4 + c16);
}

__global__ __launch_bounds__(64, 8)
void k_glimmer_df2_kv_unpack_compact(
    const __half* __restrict__ src_comp,  // [n_slices, df2_toks, 128]
    __half*       __restrict__ dst_slot,  // [n_slices, swa, 128]
    int32_t                    df2_toks,
    int32_t                    swa) {
  const int32_t sl  = static_cast<int32_t>(blockIdx.y);
  const int32_t tok = static_cast<int32_t>(blockIdx.x) * 4 + (static_cast<int32_t>(threadIdx.x) >> 4);
  const int32_t c16 = static_cast<int32_t>(threadIdx.x) & 15;
  if (tok >= df2_toks) return;
  const uint4* s4 = reinterpret_cast<const uint4*>(
      src_comp + (static_cast<size_t>(sl) * df2_toks + tok) * 128);
  uint4* d4 = reinterpret_cast<uint4*>(
      dst_slot + (static_cast<size_t>(sl) * swa + tok) * 128);
  d4[c16] = __ldg(s4 + c16);
}

// P1-1: Gather committed tap rows [total_rows, 5*H] across all active batch slots in 1 launch (0B spills!)
// Grid: dim3((tap_elems + 1023) / 1024, total_rows), Block: 256 (float4 vectorized!)
__global__ __launch_bounds__(256)
void k_glimmer_pack_batch_taps_f32(
    const float*   __restrict__ d_src_taps,     // [M_tot, tap_elems]
    const int32_t* __restrict__ d_src_row_idx,  // [total_rows]
    float*         __restrict__ d_dst_taps,     // [total_rows, tap_elems]
    int32_t                     total_rows,
    int32_t                     tap_elems) {
  const int32_t r = static_cast<int32_t>(blockIdx.y);
  const int32_t idx4 = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  const int32_t n4 = tap_elems >> 2;
  if (r >= total_rows || idx4 >= n4) return;
  const int32_t src_r = __ldg(d_src_row_idx + r);
  const float4* src = reinterpret_cast<const float4*>(d_src_taps + static_cast<size_t>(src_r) * tap_elems);
  float4*       dst = reinterpret_cast<float4*>(d_dst_taps + static_cast<size_t>(r) * tap_elems);
  dst[idx4] = __ldg(src + idx4);
}


// P1-1 Async-Safe GPU DF2 Batch Injection Map Builder (1 warp, 0 H2D copies, 0 host lifetime hazard!)
__global__ __launch_bounds__(32)
void k_glimmer_build_batch_inj_maps(
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    const int32_t* __restrict__ d_n_commit,
    int32_t                     n_active,
    int32_t                     B_stride,
    int32_t                     max_out_per_slot,
    int32_t*       __restrict__ d_inj_src_row,
    int32_t*       __restrict__ d_inj_slot_id,
    int32_t*       __restrict__ d_inj_pos,
    int32_t*       __restrict__ d_inj_new_kv_len) {
  if (threadIdx.x != 0) return;
  int32_t cur = 0;
  for (int32_t b = 0; b < n_active; ++b) {
    const int32_t sid  = d_slot_ids[b];
    const int32_t pos0 = d_pos0[b];
    int32_t emit_n     = d_n_commit[b];
    if (emit_n < 1) emit_n = 1;
    if (emit_n > max_out_per_slot) emit_n = max_out_per_slot;
    for (int32_t j = 0; j < emit_n; ++j) {
      d_inj_src_row[cur] = b * B_stride + j;
      d_inj_slot_id[cur] = sid;
      d_inj_pos[cur]     = pos0 + j;
      ++cur;
    }
    d_inj_new_kv_len[b] = pos0 + emit_n;
  }
}

// Per-row sampling descriptor for zero-spill GPU stateless Gumbel-Max / greedy batch verify
struct alignas(16) BatchRowSampleDesc {
  uint64_t req_seed;
  float    temperature;
  float    top_p;
  float    min_p;
  int32_t  top_k;
  int32_t  abs_pos;
  int32_t  pad0;
};

// Zero-spill GPU stateless Gumbel-Max (or greedy when T <= 0) over [sub_M <= 32, V] logits!
// Uses exact same `glimmer_okc::gumbel_noise_f64(req_seed, abs_pos, v)` tape as ZE & M=1 fallback!
__global__ __launch_bounds__(256)
void k_glimmer_sample_gumbel_rows_f32(
    const float*              __restrict__ logits,    // [sub_M, V]
    const BatchRowSampleDesc* __restrict__ descs,     // [sub_M]
    int32_t*                  __restrict__ out_ids,   // [sub_M]
    int32_t                                sub_M,
    int32_t                                V) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  if (row >= sub_M) return;
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);
  const int32_t lane = tid & 31;
  const int32_t warp = tid >> 5;

  const BatchRowSampleDesc d = descs[row];
  const float* src = logits + static_cast<int64_t>(row) * V;

  __shared__ double   s_f64[8];
  __shared__ uint32_t s_u32[8];
  __shared__ int32_t  s_id[8];

  if (d.temperature <= 0.0f) {
    float   bv = -3.402823466e+38f;
    int32_t bi = 0;
    for (int32_t v = tid; v < V; v += 256) {
      const float lv = __ldg(src + v);
      if (lv > bv || (lv == bv && v < bi)) { bv = lv; bi = v; }
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      const float   ov = __shfl_down_sync(0xffffffffu, bv, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_f64[warp] = static_cast<double>(bv); s_id[warp] = bi; }
    __syncthreads();
    if (warp == 0) {
      double  rv = (lane < 8) ? s_f64[lane] : -1.0e300;
      int32_t ri = (lane < 8) ? s_id[lane]  : 0;
      for (int32_t off = 4; off > 0; off >>= 1) {
        const double  ov = __shfl_down_sync(0xffffffffu, rv, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, ri, off);
        if (ov > rv || (ov == rv && oi < ri)) { rv = ov; ri = oi; }
      }
      if (lane == 0) out_ids[row] = ri;
    }
    return;
  }

  const double inv_t = 1.0 / static_cast<double>(d.temperature);
  glimmer_okc::okc_detail::RowSoftmaxInfo info{};
  uint32_t tau_key = 0u;
  double   row_max = 0.0;
  const bool need_filter = (d.top_k > 0 && d.top_k < V) || (d.top_p > 0.0f && d.top_p < 1.0f) ||
                           (d.min_p > 0.0f && d.min_p < 1.0f);
  if (need_filter) {
    info = glimmer_okc::okc_detail::cta_compute_row_softmax(
        src, V, inv_t, d.top_k, d.top_p, s_f64, s_u32, d.min_p, /*need_z=*/false);
    tau_key = info.tau_key;
    row_max = info.row_max;
  } else {
    float lm = -3.402823466e+38f;
    for (int32_t v = tid; v < V; v += 256) {
      lm = fmaxf(lm, __ldg(src + v));
    }
    for (int32_t off = 16; off > 0; off >>= 1) {
      lm = fmaxf(lm, __shfl_down_sync(0xffffffffu, lm, off));
    }
    if (lane == 0) s_f64[warp] = static_cast<double>(lm);
    __syncthreads();
    if (warp == 0) {
      double rm = (lane < 8) ? s_f64[lane] : -1.0e300;
      for (int32_t off = 4; off > 0; off >>= 1) {
        rm = fmax(rm, __shfl_down_sync(0xffffffffu, rm, off));
      }
      if (lane == 0) s_f64[0] = rm;
    }
    __syncthreads();
    row_max = s_f64[0];
  }

  double  best_g = -1.0e300;
  int32_t best_i = 0;
  for (int32_t v = tid; v < V; v += 256) {
    const float lv = __ldg(src + v);
    if (need_filter && glimmer_okc::okc_detail::float_to_ord_u32(lv) < tau_key) continue;
    const double g = (static_cast<double>(lv) - row_max) * inv_t +
                     glimmer_okc::gumbel_noise_f64(d.req_seed, d.abs_pos, v);
    if (g > best_g || (g == best_g && v < best_i)) {
      best_g = g;
      best_i = v;
    }
  }
  for (int32_t off = 16; off > 0; off >>= 1) {
    const double  og = __shfl_down_sync(0xffffffffu, best_g, off);
    const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
    if (og > best_g || (og == best_g && oi < best_i)) {
      best_g = og;
      best_i = oi;
    }
  }
  if (lane == 0) { s_f64[warp] = best_g; s_id[warp] = best_i; }
  __syncthreads();
  if (warp == 0) {
    double  rg = (lane < 8) ? s_f64[lane] : -1.0e300;
    int32_t ri = (lane < 8) ? s_id[lane]  : 0;
    for (int32_t off = 4; off > 0; off >>= 1) {
      const double  og = __shfl_down_sync(0xffffffffu, rg, off);
      const int32_t oi = __shfl_down_sync(0xffffffffu, ri, off);
      if (og > rg || (og == rg && oi < ri)) { rg = og; ri = oi; }
    }
    if (lane == 0) out_ids[row] = ri;
  }
}



}  // namespace glimmer_engine
