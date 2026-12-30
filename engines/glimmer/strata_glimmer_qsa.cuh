// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_qsa.cuh — Meta Muse Glimmer 1.5 (30B NVFP4)
//   Hierarchical NoPE Block-Mean Sparse Attention (QSA) for 13 Global NoPE Layers
//
// Architecture Alignment (Muse Glimmer 1.5):
//   - 39 SWA-2048 BF16 layers (78 MiB fixed, untouched)
//   - 13 Global NoPE layers (il % 4 == 3, global_idx = il >> 2 in 0..12)
//     * Hq = 32, Hkv = 2 (16:1 GQA), Hd = 128, attn_scale = 3.87 / sqrt(128)
//     * NVFP4-unit VMM-KV layout: NVFP4Block16KV (4,608 B / 16 tok = 288 B/tok/layer)
//     * Zero RoPE phase cancellation inside block means (pure NoPE!)
//
// Core Components (namespace glimmer_qsa::):
//   1. Compact VMM-backed 2-Level Metadata (aligned 1:1 with NVFP4Block16KV):
//        - blk_k     : Block-16 FP16 mean K (256 B / 16 tok / layer / kv_head)
//        - blk_k_L2  : Superblock-256 FP16 mean K (256 B) + exact 16 B bounding-
//                      sphere & 4-subspace radius metadata (GlimmerQsaL2Meta)
//   2. Incremental O(1) & Full-Slot Rebuild Kernels (bit-exact match!):
//        - k_glimmer_qsa_update_blk_k  : O(1) incremental L1 update on KV append
//        - k_glimmer_qsa_update_l2     : O(1) incremental L2 update on KV append
//        - k_glimmer_qsa_rebuild_slot  : Fast full-slot rebuild across all 13
//                                        Global layers (glimmer_host_prefix_load /
//                                        GLMRKV01 restore / slot clone)
//   3. Graphed Device-Side Hierarchical Top-K Block Selector (0.0 graph drift!):
//        - Dynamic d_pos + exact dense fallback when seq_len < qsa_threshold
//        - Native Blackwell sm_121a FP16 Tensor Core (mma.m16n8k16) 16-head GQA
//          max-dot scorer (8 blocks x 16 GQA heads in 8 MMA instructions/warp!)
//        - Exact 2-level L2 Cauchy-Schwarz branch-and-bound pruning (0 false
//          negatives!) + optional capped L2 verification budget
//        - Always retains sink blocks [0..sink_blks) + recent tail blocks
//          [last-recent_blks+1..last] + top-K_sel middle blocks (ascending order)
//   4. Sparse NVFP4-Unit FlashAttn+Gate Kernel (k_glimmer_global_attn_qsa_nvfp4):
//        - Zero-barrier 4-warp Tensor Core Split-K for M=1 & batched B=1..32 decode
//        - 4-warp Tensor Core Split-K / direct-gated for M=16 linear/tree-16
//          verify (uint16_t tree_mask[16]) AND M=32..64 / ragged multi-slot verify
//        - 100% compatible with GlimmerHybridKVCache VMM VA + dynamic d_pos +
//          CUDA Graphs + PDL (GLIMMER_ENABLE_PDL) + 0B register spills!
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_mixed_batch.cuh"

namespace glimmer_qsa {

using glimmer_attn::BF16Block16KV;
using glimmer_attn::GlimmerAttnWorkspace;
using glimmer_attn::GlimmerHybridKVCache;
using glimmer_attn::GlobalKVMode;
using glimmer_attn::NVFP4Block16KV;

using glimmer_attn::kAttnScale;
using glimmer_attn::kGqaRatio;
using glimmer_attn::kHd;
using glimmer_attn::kHkv;
using glimmer_attn::kHq;
using glimmer_attn::kLog2E;
using glimmer_attn::kMaxSlots;
using glimmer_attn::kMaxSplits;
using glimmer_attn::kNumGlobalLayers;

// =============================================================================
// 1. Hierarchical QSA Constants, Policy & Metadata Structs
// =============================================================================

static constexpr int32_t  kQsaBlkSize         = 16;     // 16 tokens = 1 NVFP4Block16KV
static constexpr int32_t  kQsaBlkShift        = 4;
static constexpr int32_t  kQsaL2GroupBlks     = 16;     // 16 L1 blocks per L2 superblock
static constexpr int32_t  kQsaL2GroupShift    = 4;
static constexpr int32_t  kQsaSbTokens        = 256;    // 256 tokens per L2 superblock
static constexpr int32_t  kQsaSbShift         = 8;

static constexpr int32_t  kDefaultQsaThreshold      = INT32_MAX; // Opt-in only! :8085 Lossless stays 100% exact dense
static constexpr int32_t  kSuperluminalQsaThreshold = 65536;     // Explicit opt-in threshold for :8086 Superluminal
static constexpr int32_t  kDefaultSinkBlks     = 4;     // First 64 tokens [0..64)
static constexpr int32_t  kDefaultRecentBlks   = 128;   // Last 2048 tokens (matches SWA-2048)
static constexpr int32_t  kDefaultTopKBlks     = 256;   // Top-256 middle blocks (4096 tokens)
static constexpr int32_t  kMaxTopKBlks         = 512;   // Supports up to Top-512 middle blocks
static constexpr int32_t  kMaxAttendedBlks     = 1024;  // Max sink + topK + recent blocks
static constexpr int32_t  kMaxSeedSbs          = 64;    // Max 64 seed SBs = 1024 seed L1 blocks
static constexpr int32_t  kSeedBitmaskWords    = 256;   // 8,192 SBs = 2,097,152 tokens in 1 KiB SMEM
static constexpr int32_t  kDefaultMinL2MidBlks = 2048;  // Use 2-level L2 when n_mid >= 2048 (32K+)
static constexpr uint16_t kL2ValidMagic        = 0x615Au;

// 256 B contiguous block-16 FP16 mean K (16 x uint4 -> 2 cache lines, 100% coalesced)
struct alignas(16) GlimmerQsaBlkK {
  __half k[kHd];
};
static_assert(sizeof(GlimmerQsaBlkK) == 256, "GlimmerQsaBlkK must be 256 bytes");

// 16 B exact bounding-sphere + 4x32-dim subspace radii per L2 superblock (1 uint4 load!)
struct alignas(16) GlimmerQsaL2Meta {
  float    r_all;       // Exact max_j ||blk_k[j] - mu||_2 (with upward safety margin)
  __half   r_sub[4];    // Exact max_j ||blk_k[j]^p - mu^p||_2 for 4x32-dim subspaces (ceil-rounded)
  uint16_t valid_blks;  // Number of valid L1 blocks in this superblock (1..16)
  uint16_t magic;       // kL2ValidMagic when valid
};
static_assert(sizeof(GlimmerQsaL2Meta) == 16, "GlimmerQsaL2Meta must be 16 bytes");

// Runtime-configurable QSA policy (POD, passed directly by value to kernels!)
struct GlimmerQsaPolicy {
  int32_t qsa_threshold     = kDefaultQsaThreshold;  // INT32_MAX by default (Lossless :8085 safe!)
  int32_t sink_blks         = kDefaultSinkBlks;
  int32_t recent_blks       = kDefaultRecentBlks;
  int32_t top_k_blks        = kDefaultTopKBlks;
  int32_t l2_seed_sbs       = 32;    // Seed superblocks for L2 threshold (32 SBs = 512 L1 blks)
  int32_t l2_max_verify_sbs = 0;     // 0 => 100% exact branch-and-bound; >0 => cap L1 verify SBs
  int32_t min_l2_mid_blks   = kDefaultMinL2MidBlks;

  static constexpr GlimmerQsaPolicy lossless_dense() noexcept {
    return GlimmerQsaPolicy{};
  }
  static constexpr GlimmerQsaPolicy superluminal_8086(
      int32_t thresh = kSuperluminalQsaThreshold) noexcept {
    GlimmerQsaPolicy p{};
    p.qsa_threshold = thresh;
    return p;
  }
};

// Lightweight sequence descriptor for ragged batched multi-slot / Tree-16/32/64 verify (P0 #3)
struct alignas(16) GlimmerQsaSeqDesc {
  int32_t  slot_id;          // KV & QSA slot in [0, max_slots)
  int32_t  pos0;             // Starting logical KV pos (overridden if d_pos0_dyn != nullptr)
  int32_t  q_offset;         // Starting row in packed Q / gate / attn_out
  int32_t  q_len;            // 1..64 tokens in this verify/decode sequence
  int32_t  has_tree_mask;    // 0 => linear causal; 1 => use uint64_t tree_mask[0..q_len-1]
  int32_t  q_tile_offset;    // Prefix sum of ceil(q_len / 4) for CTA blockIdx.z routing
  int32_t  pad0;
  int32_t  pad1;
  uint64_t tree_mask[64];    // Bit j of tree_mask[i] = 1 iff tree node i attends to node j (0..63)
};
static_assert(sizeof(GlimmerQsaSeqDesc) == 544, "GlimmerQsaSeqDesc must be 544 bytes");

struct GlimmerQsaConfig {
  int32_t max_slots            = 1;
  int32_t max_global_ctx       = GLIMMER_MAX_POS_EMBED;  // 1,048,576 (1M+)
  int32_t num_global_layers    = kNumGlobalLayers;       // 13
  bool    use_vmm              = true;
  size_t  vmm_max_bytes        = 4ULL << 30;
  size_t  vmm_warm_cache_bytes = 32ULL << 20;
  int32_t device_id            = 0;
};

// =============================================================================
// 2. VMM-Backed Hierarchical QSA Metadata Store (blk_k + blk_k_L2)
// =============================================================================
// Layout:
//   - blk_k  : [max_slots, num_global_layers, kHkv, blk_k_head_bytes]
//              Each (slot, g_idx, h_kv) is a contiguous array of GlimmerQsaBlkK[max_blks]
//              (256 B/block -> zero cross-head pollution, 16 MiB/head @ 1M = 8 VMM pages!)
//   - l2_mu  : [max_slots, num_global_layers, kHkv, max_sbs] GlimmerQsaBlkK (256 B/SB)
//   - l2_meta: [max_slots, num_global_layers, kHkv, max_sbs] GlimmerQsaL2Meta (16 B/SB)
//              Backed by 1 VMM layer per slot (0 B idle for inactive slots, zero rounding bloat!)

struct GlimmerQsaCache {
  GlimmerQsaConfig cfg{};
  bool             ready          = false;
  bool             vmm_active     = false;
  int32_t          max_blks       = 0;
  int32_t          max_sbs        = 0;

  // L1 blk_k geometry
  uint8_t*         d_blk_k_flat       = nullptr;
  size_t           blk_k_head_bytes   = 0;
  size_t           blk_k_layer_bytes  = 0;
  size_t           blk_k_slot_bytes   = 0;

  // L2 blk_k_L2 (mu + meta packed per slot for zero VMM rounding waste)
  uint8_t*         d_l2_flat          = nullptr;
  size_t           l2_mu_head_bytes   = 0;
  size_t           l2_meta_head_bytes = 0;
  size_t           l2_meta_slot_off   = 0;
  size_t           l2_slot_bytes      = 0;

  strata::StrataVmmChunkPool vmm_pool;
  strata::StrataVmmSlotSet   blk_k_vmm;
  strata::StrataVmmSlotSet   l2_vmm;

  static size_t round_up(size_t val, size_t gran) {
    return (gran == 0) ? val : ((val + gran - 1) / gran) * gran;
  }

  bool init(const GlimmerQsaConfig& c) {
    destroy();
    if (c.max_slots <= 0 || c.max_slots > kMaxSlots) return false;
    if (c.max_global_ctx <= 0 || c.num_global_layers <= 0) return false;

    cfg      = c;
    max_blks = (cfg.max_global_ctx + kQsaBlkSize - 1) >> kQsaBlkShift;
    max_sbs  = (max_blks + kQsaL2GroupBlks - 1) >> kQsaL2GroupShift;

    const int32_t n_heads_total = cfg.num_global_layers * kHkv;
    const size_t raw_blk_head   = static_cast<size_t>(max_blks) * sizeof(GlimmerQsaBlkK);

    l2_mu_head_bytes   = round_up(static_cast<size_t>(max_sbs) * sizeof(GlimmerQsaBlkK), 256);
    l2_meta_head_bytes = round_up(static_cast<size_t>(max_sbs) * sizeof(GlimmerQsaL2Meta), 256);
    l2_meta_slot_off   = static_cast<size_t>(n_heads_total) * l2_mu_head_bytes;
    const size_t raw_l2_slot =
        l2_meta_slot_off + static_cast<size_t>(n_heads_total) * l2_meta_head_bytes;

    bool vmm_ok = false;
    if (cfg.use_vmm) {
      vmm_ok = vmm_pool.init(cfg.device_id, cfg.vmm_max_bytes, cfg.vmm_warm_cache_bytes);
    }

    if (vmm_ok) {
      blk_k_head_bytes  = round_up(raw_blk_head, vmm_pool.gran);
      blk_k_layer_bytes = static_cast<size_t>(kHkv) * blk_k_head_bytes;
      blk_k_slot_bytes  = static_cast<size_t>(cfg.num_global_layers) * blk_k_layer_bytes;
      l2_slot_bytes     = round_up(raw_l2_slot, vmm_pool.gran);

      if (!blk_k_vmm.init(&vmm_pool, cfg.max_slots, n_heads_total, blk_k_head_bytes) ||
          !l2_vmm.init(&vmm_pool, cfg.max_slots, 1, l2_slot_bytes)) {
        destroy();
        return false;
      }
      vmm_active = true;
    } else {
      blk_k_head_bytes  = round_up(raw_blk_head, 256);
      blk_k_layer_bytes = static_cast<size_t>(kHkv) * blk_k_head_bytes;
      blk_k_slot_bytes  = static_cast<size_t>(cfg.num_global_layers) * blk_k_layer_bytes;
      l2_slot_bytes     = round_up(raw_l2_slot, 256);

      const size_t total_l1 = static_cast<size_t>(cfg.max_slots) * blk_k_slot_bytes;
      const size_t total_l2 = static_cast<size_t>(cfg.max_slots) * l2_slot_bytes;
      if (cudaMalloc(&d_blk_k_flat, total_l1) != cudaSuccess ||
          cudaMalloc(&d_l2_flat, total_l2) != cudaSuccess) {
        destroy();
        return false;
      }
      (void)cudaMemset(d_blk_k_flat, 0, total_l1);
      (void)cudaMemset(d_l2_flat, 0, total_l2);
    }

    ready = true;
    return true;
  }

  void destroy() {
    if (vmm_active) {
      (void)cudaDeviceSynchronize();
    }
    blk_k_vmm.destroy();
    l2_vmm.destroy();
    vmm_pool.destroy();
    if (d_blk_k_flat) { (void)cudaFree(d_blk_k_flat); d_blk_k_flat = nullptr; }
    if (d_l2_flat)    { (void)cudaFree(d_l2_flat);    d_l2_flat    = nullptr; }
    vmm_active = false;
    ready      = false;
    max_blks   = 0;
    max_sbs    = 0;
  }

  ~GlimmerQsaCache() { destroy(); }

  bool ensure_slot_capacity(int32_t slot, int32_t total_tokens, cudaStream_t stream = nullptr) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return false;
    if (total_tokens < 0 || total_tokens > cfg.max_global_ctx) return false;
    if (!vmm_active || total_tokens <= 0) return true;
    const int32_t need_blks  = (total_tokens + kQsaBlkSize - 1) >> kQsaBlkShift;
    const size_t  need_l1    = static_cast<size_t>(need_blks) * sizeof(GlimmerQsaBlkK);
    if (!blk_k_vmm.ensure_slot_bytes(slot, need_l1, stream)) return false;
    if (!l2_vmm.ensure_slot_bytes(slot, l2_slot_bytes, stream)) return false;
    return true;
  }

  cudaError_t release_slot(int32_t slot, size_t keep_l1_pages = 0) {
    if (!ready || slot < 0 || slot >= cfg.max_slots) return cudaErrorInvalidValue;
    if (!vmm_active) return cudaSuccess;
    cudaError_t sync_err = cudaDeviceSynchronize();
    if (sync_err != cudaSuccess) return sync_err;
    blk_k_vmm.release_slot(slot, keep_l1_pages);
    l2_vmm.release_slot(slot, keep_l1_pages > 0 ? 1 : 0);
    return cudaSuccess;
  }

  uint8_t* blk_k_base_bytes() const {
    return vmm_active ? reinterpret_cast<uint8_t*>(blk_k_vmm.va_base) : d_blk_k_flat;
  }
  uint8_t* l2_base_bytes() const {
    return vmm_active ? reinterpret_cast<uint8_t*>(l2_vmm.va_base) : d_l2_flat;
  }

  int32_t map_global_idx(int32_t layer_id) const {
    const int32_t g = glimmer_attn::global_layer_idx(layer_id);
    return (g < cfg.num_global_layers) ? g : (g % std::max(1, cfg.num_global_layers));
  }

  GlimmerQsaBlkK* blk_k_ptr(int32_t slot, int32_t layer_id, int32_t h_kv) const {
    const int32_t g_idx = map_global_idx(layer_id);
    const size_t off =
        static_cast<size_t>(slot) * blk_k_slot_bytes +
        static_cast<size_t>(g_idx) * blk_k_layer_bytes +
        static_cast<size_t>(h_kv) * blk_k_head_bytes;
    return reinterpret_cast<GlimmerQsaBlkK*>(blk_k_base_bytes() + off);
  }

  GlimmerQsaBlkK* l2_mu_ptr(int32_t slot, int32_t layer_id, int32_t h_kv) const {
    const int32_t g_idx = map_global_idx(layer_id);
    const size_t head_linear = static_cast<size_t>(g_idx) * kHkv + h_kv;
    const size_t off =
        static_cast<size_t>(slot) * l2_slot_bytes + head_linear * l2_mu_head_bytes;
    return reinterpret_cast<GlimmerQsaBlkK*>(l2_base_bytes() + off);
  }

  GlimmerQsaL2Meta* l2_meta_ptr(int32_t slot, int32_t layer_id, int32_t h_kv) const {
    const int32_t g_idx = map_global_idx(layer_id);
    const size_t head_linear = static_cast<size_t>(g_idx) * kHkv + h_kv;
    const size_t off =
        static_cast<size_t>(slot) * l2_slot_bytes +
        l2_meta_slot_off + head_linear * l2_meta_head_bytes;
    return reinterpret_cast<GlimmerQsaL2Meta*>(l2_base_bytes() + off);
  }

  bool clone_slot_gpu(
      int32_t dst_slot, int32_t src_slot, int32_t seq_len, cudaStream_t stream = nullptr) {
    if (!ready || dst_slot < 0 || dst_slot >= cfg.max_slots ||
        src_slot < 0 || src_slot >= cfg.max_slots || dst_slot == src_slot ||
        seq_len < 0 || seq_len > cfg.max_global_ctx) {
      return false;
    }
    if (seq_len == 0) return true;

    const int32_t n_blks   = (seq_len + kQsaBlkSize - 1) >> kQsaBlkShift;
    const size_t  l1_bytes = static_cast<size_t>(n_blks) * sizeof(GlimmerQsaBlkK);
    // P1 #7: Verify src_slot has enough VMM-mapped pages BEFORE cudaMemcpyAsync!
    if (vmm_active) {
      const size_t gran = vmm_pool.gran;
      const size_t src_l1_mapped =
          (static_cast<size_t>(src_slot) < blk_k_vmm.mapped_pages.size())
              ? blk_k_vmm.mapped_pages[static_cast<size_t>(src_slot)] * gran
              : 0u;
      const size_t src_l2_mapped =
          (static_cast<size_t>(src_slot) < l2_vmm.mapped_pages.size())
              ? l2_vmm.mapped_pages[static_cast<size_t>(src_slot)] * gran
              : 0u;
      if (src_l1_mapped < l1_bytes || src_l2_mapped < l2_slot_bytes) {
        return false;
      }
    }
    if (!ensure_slot_capacity(dst_slot, seq_len, stream)) return false;
    const int32_t n_heads  = cfg.num_global_layers * kHkv;
    for (int32_t hl = 0; hl < n_heads; ++hl) {
      uint8_t* dst = blk_k_base_bytes() +
                     static_cast<size_t>(dst_slot) * blk_k_slot_bytes +
                     static_cast<size_t>(hl) * blk_k_head_bytes;
      const uint8_t* src = blk_k_base_bytes() +
                           static_cast<size_t>(src_slot) * blk_k_slot_bytes +
                           static_cast<size_t>(hl) * blk_k_head_bytes;
      if (cudaMemcpyAsync(dst, src, l1_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
        return false;
      }
    }
    uint8_t* l2_dst       = l2_base_bytes() + static_cast<size_t>(dst_slot) * l2_slot_bytes;
    const uint8_t* l2_src = l2_base_bytes() + static_cast<size_t>(src_slot) * l2_slot_bytes;
    if (cudaMemcpyAsync(l2_dst, l2_src, l2_slot_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
      return false;
    }
    return true;
  }

  size_t physical_bytes() const {
    if (vmm_active) {
      size_t p1 = 0, p2 = 0;
      for (auto mp : blk_k_vmm.mapped_pages) p1 += mp;
      for (auto mp : l2_vmm.mapped_pages)    p2 += mp;
      return p1 * static_cast<size_t>(cfg.num_global_layers * kHkv) * vmm_pool.gran +
             p2 * vmm_pool.gran;
    }
    return ready
               ? static_cast<size_t>(cfg.max_slots) * (blk_k_slot_bytes + l2_slot_bytes)
               : 0;
  }
};

// =============================================================================
// 3. CUDA-Graph-Safe QSA Selector & Sparse Attention Workspace
// =============================================================================

struct GlimmerQsaWorkspace {
  int32_t max_seqs     = 0;
  int32_t max_blks     = 0;
  int32_t max_sbs      = 0;
  int32_t cand_cap     = 0;
  int32_t max_M_splitk = 0;

  // Per-(seq, h_kv) hierarchical selector scratch
  float*   d_sb_lb        = nullptr;  // [max_seqs, kHkv, max_sbs]
  float*   d_sb_ub        = nullptr;  // [max_seqs, kHkv, max_sbs]
  int32_t* d_verify_sbs   = nullptr;  // [max_seqs, kHkv, max_sbs]
  int32_t* d_n_verify_sbs = nullptr;  // [max_seqs, kHkv]
  float*   d_tau_seed     = nullptr;  // [max_seqs, kHkv]
  float*   d_seed_scores  = nullptr;  // [max_seqs, kHkv, kMaxTopKBlks]
  int32_t* d_seed_blks    = nullptr;  // [max_seqs, kHkv, kMaxTopKBlks]
  int32_t* d_seed_cnt     = nullptr;  // [max_seqs, kHkv]
  float*   d_cand_scores  = nullptr;  // [max_seqs, kHkv, cand_cap]
  int32_t* d_cand_blks    = nullptr;  // [max_seqs, kHkv, cand_cap]
  int32_t* d_cand_cnt     = nullptr;  // [max_seqs, kHkv]

  // Final assembled attended block indices: [sink] + [topK_sorted] + [recent]
  int32_t* d_sel_blks     = nullptr;  // [max_seqs, kHkv, kMaxAttendedBlks]
  int32_t* d_n_sel        = nullptr;  // [max_seqs, kHkv] (-1 => exact dense fallback!)

  // Ragged sequence plan buffers (device + pinned host staging for async upload)
  GlimmerQsaSeqDesc* d_seqs        = nullptr;  // [max_seqs]
  GlimmerQsaSeqDesc* h_seqs_pinned = nullptr;  // [max_seqs]

  // Split-K partials supporting up to max_M_splitk tokens (e.g. M=64!)
  float* d_part_m = nullptr;  // [max_M_splitk, kHq, kMaxSplits]
  float* d_part_l = nullptr;  // [max_M_splitk, kHq, kMaxSplits]
  float* d_part_o = nullptr;  // [max_M_splitk, kHq, kMaxSplits, kHd]

  bool init(int32_t max_seqs_ = 8, int32_t max_global_ctx_ = GLIMMER_MAX_POS_EMBED, int32_t max_m_splitk_ = 64) {
    destroy();
    if (max_seqs_ <= 0 || max_seqs_ > kMaxSlots || max_global_ctx_ <= 0 || max_m_splitk_ <= 0) {
      return false;
    }
    max_seqs     = max_seqs_;
    max_blks     = (max_global_ctx_ + kQsaBlkSize - 1) >> kQsaBlkShift;
    max_sbs      = (max_blks + kQsaL2GroupBlks - 1) >> kQsaL2GroupShift;
    cand_cap     = max_blks;  // Overflow-proof even under 0% pruning white-noise stress!
    max_M_splitk = max_m_splitk_;

    const size_t sh     = static_cast<size_t>(max_seqs) * kHkv;
    const size_t n_sb   = sh * static_cast<size_t>(max_sbs);
    const size_t n_seed = sh * static_cast<size_t>(kMaxTopKBlks);
    const size_t n_cand = sh * static_cast<size_t>(cand_cap);
    const size_t n_sel  = sh * static_cast<size_t>(kMaxAttendedBlks);
    const size_t n_ml   = static_cast<size_t>(max_M_splitk) * kHq * kMaxSplits;
    const size_t n_o    = n_ml * kHd;

    if (cudaMalloc(&d_sb_lb,        n_sb   * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_sb_ub,        n_sb   * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_verify_sbs,   n_sb   * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_n_verify_sbs, sh     * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_tau_seed,     sh     * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_seed_scores,  n_seed * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_seed_blks,    n_seed * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_seed_cnt,     sh     * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cand_scores,  n_cand * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_cand_blks,    n_cand * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_cand_cnt,     sh     * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_sel_blks,     n_sel  * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_n_sel,        sh     * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&d_seqs,         static_cast<size_t>(max_seqs) * sizeof(GlimmerQsaSeqDesc)) != cudaSuccess ||
        cudaMallocHost(&h_seqs_pinned, static_cast<size_t>(max_seqs) * sizeof(GlimmerQsaSeqDesc)) != cudaSuccess ||
        cudaMalloc(&d_part_m,       n_ml   * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_part_l,       n_ml   * sizeof(float))   != cudaSuccess ||
        cudaMalloc(&d_part_o,       n_o    * sizeof(float))   != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }

  void destroy() {
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    cf(d_sb_lb); cf(d_sb_ub); cf(d_verify_sbs); cf(d_n_verify_sbs);
    cf(d_tau_seed); cf(d_seed_scores); cf(d_seed_blks); cf(d_seed_cnt);
    cf(d_cand_scores); cf(d_cand_blks); cf(d_cand_cnt);
    cf(d_sel_blks); cf(d_n_sel); cf(d_seqs);
    cf(d_part_m); cf(d_part_l); cf(d_part_o);
    if (h_seqs_pinned) { (void)cudaFreeHost(h_seqs_pinned); h_seqs_pinned = nullptr; }
    max_seqs = max_blks = max_sbs = cand_cap = max_M_splitk = 0;
  }

  ~GlimmerQsaWorkspace() { destroy(); }
};

// =============================================================================
// 4. Device Primitives: Ceil-FP16, Bitonic Sort & Blackwell FP16 TC GQA-16 Scorer
// =============================================================================

__device__ __forceinline__ __half f32_to_half_ceil_pos(float x) {
  if (!(x > 0.0f)) return __float2half_rn(0.0f);
  if (x >= 65504.0f) return __ushort_as_half(0x7BFFu);
  __half h = __float2half_rn(x);
  uint16_t bits = __half_as_ushort(h) & 0x7FFFu;
  if (__half2float(__ushort_as_half(bits)) < x && bits < 0x7BFFu) {
    bits += 1u;
  }
  return __ushort_as_half(bits);
}

__device__ __forceinline__ bool qsa_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// Deterministic SMEM bitonic sort on N (power-of-2) (val, idx) pairs using NTHREADS threads
template <int32_t N, bool DESCENDING>
__device__ __forceinline__ void bitonic_sort_smem_kv(
    float* __restrict__ vals,
    int32_t* __restrict__ idxs,
    int32_t tid,
    int32_t nthreads) {
  constexpr int32_t kHalf = N >> 1;
  for (int32_t k = 2; k <= N; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      const int32_t mask = j - 1;
      for (int32_t p = tid; p < kHalf; p += nthreads) {
        const int32_t i   = ((p & ~mask) << 1) | (p & mask);
        const int32_t ixj = i | j;
        const bool want_a_first = (((i & k) == 0) == DESCENDING);
        const float   va = vals[i],   vb = vals[ixj];
        const int32_t ia = idxs[i],   ib = idxs[ixj];
        const bool a_better = qsa_better(va, ia, vb, ib);
        if (a_better != want_a_first) {
          vals[i] = vb; vals[ixj] = va;
          idxs[i] = ib; idxs[ixj] = ia;
        }
      }
      __syncthreads();
    }
  }
}

// Single-warp (32-lane, ZERO __syncthreads()!) deterministic bitonic sort on 64 (val, idx) pairs!
template <bool DESCENDING>
__device__ __forceinline__ void warp_bitonic_sort_smem_kv_64(
    float* __restrict__ vals,
    int32_t* __restrict__ idxs,
    int32_t lane) {
#pragma unroll
  for (int32_t k = 2; k <= 64; k <<= 1) {
#pragma unroll
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      const int32_t mask = j - 1;
      const int32_t i    = ((lane & ~mask) << 1) | (lane & mask);
      const int32_t ixj  = i | j;
      const bool want_a_first = (((i & k) == 0) == DESCENDING);
      const float   va = vals[i],   vb = vals[ixj];
      const int32_t ia = idxs[i],   ib = idxs[ixj];
      const bool a_better = qsa_better(va, ia, vb, ib);
      if (a_better != want_a_first) {
        vals[i] = vb; vals[ixj] = va;
        idxs[i] = ib; idxs[ixj] = ia;
      }
      __syncwarp();
    }
  }
}

// Ascending bitonic sort on N (power-of-2) int32 block indices
template <int32_t N>
__device__ __forceinline__ void bitonic_sort_smem_i32_asc(
    int32_t* __restrict__ idxs,
    int32_t tid,
    int32_t nthreads) {
  constexpr int32_t kHalf = N >> 1;
  for (int32_t k = 2; k <= N; k <<= 1) {
    for (int32_t j = k >> 1; j > 0; j >>= 1) {
      const int32_t mask = j - 1;
      for (int32_t p = tid; p < kHalf; p += nthreads) {
        const int32_t i   = ((p & ~mask) << 1) | (p & mask);
        const int32_t ixj = i | j;
        const bool asc = ((i & k) == 0);
        const int32_t a = idxs[i], b = idxs[ixj];
        if ((a > b) == asc) {
          idxs[i] = b; idxs[ixj] = a;
        }
      }
      __syncthreads();
    }
  }
}

// Collaboratively load n_qt (1..MAX_QT) tokens of Q[16, 128] (BF16->FP16) into s_Q[qt][16][kStride]
template <int32_t MAX_QT, int32_t kStride>
__device__ __forceinline__ void cta_load_q_fp16(
    uint16_t (&s_Q)[MAX_QT][kGqaRatio][kStride],
    const __nv_bfloat16* __restrict__ q_base,
    int32_t q_tok_start,
    int32_t n_qt,
    int32_t h_kv,
    int32_t tid,
    int32_t nthreads) {
  const int32_t total_vec8 = n_qt * (kGqaRatio * (kHd / 8));  // n_qt * 256
  for (int32_t idx = tid; idx < total_vec8; idx += nthreads) {
    const int32_t qt = idx >> 8;
    const int32_t rem = idx & 255;
    const int32_t g  = rem >> 4;
    const int32_t c  = rem & 15;
    const __nv_bfloat16* src =
        q_base + (static_cast<int64_t>(q_tok_start + qt) * kHq + h_kv * kGqaRatio + g) * kHd + c * 8;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(src));
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    __half2 qh[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qh[k] = __float22half2_rn(__bfloat1622float2(qb[k]));
    }
    *reinterpret_cast<uint4*>(&s_Q[qt][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
  }
}

// Compute exact L2 norms of FP16 s_Q[qt][g][0..127] (full + 4x32-dim subspaces) using nthreads >= 128
template <int32_t MAX_QT, int32_t kStride>
__device__ __forceinline__ void cta_compute_q_norms_from_fp16(
    const uint16_t (&s_Q)[MAX_QT][kGqaRatio][kStride],
    float (&s_qn_all)[MAX_QT][kGqaRatio],
    float (&s_qn_sub)[MAX_QT][kGqaRatio][4],
    int32_t n_qt,
    int32_t tid,
    int32_t nthreads) {
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t nwarps = nthreads >> 5;
  // Each warp computes 1 (qt, g) head: 32 lanes x 4 dims = 128 dims!
  // Lanes 0..7 => sub 0 (dims 0..31), 8..15 => sub 1, 16..23 => sub 2, 24..31 => sub 3!
  const int32_t total_heads = n_qt * kGqaRatio;
  for (int32_t hg = warp; hg < total_heads; hg += nwarps) {
    const int32_t qt = hg >> 4;
    const int32_t g  = hg & 15;
    const __half2* hp = reinterpret_cast<const __half2*>(&s_Q[qt][g][lane * 4]);
    const float2 f0 = __half22float2(hp[0]);
    const float2 f1 = __half22float2(hp[1]);
    float s_sub = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y)));
    // Reduce within each 8-lane subspace group (lanes 0..7, 8..15, 16..23, 24..31)
    s_sub += __shfl_xor_sync(0xFFFFFFFFu, s_sub, 1);
    s_sub += __shfl_xor_sync(0xFFFFFFFFu, s_sub, 2);
    s_sub += __shfl_xor_sync(0xFFFFFFFFu, s_sub, 4);
    const int32_t sub_id = lane >> 3;
    if ((lane & 7) == 0) {
      s_qn_sub[qt][g][sub_id] = sqrtf(s_sub);
    }
    // Full 128-dim squared norm = sum across the 4 subspace groups (XOR 8, 16)
    float s_all = s_sub;
    s_all += __shfl_xor_sync(0xFFFFFFFFu, s_all, 8);
    s_all += __shfl_xor_sync(0xFFFFFFFFu, s_all, 16);
    if (lane == 0) {
      s_qn_all[qt][g] = sqrtf(s_all);
    }
  }
}

// Single warp computes exact max_{g=0..15} (q_g . k_b) for 8 FP16 blocks in s_K[k_base .. k_base+7]
// using Blackwell native FP16 mma.m16n8k16!
// Outputs: for lanes with groupID == 0 (lanes 0..3), out_e = score[2*tid4], out_o = score[2*tid4+1].
template <int32_t kStride>
__device__ __forceinline__ void warp_mma_max16_8blks(
    const uint16_t (&s_Q)[kGqaRatio][kStride],
    const uint16_t (*s_K)[kStride],
    int32_t lane,
    float& out_e,
    float& out_o) {
  const int32_t groupID = lane >> 2;  // 0..7
  const int32_t tid4    = lane & 3;   // 0..3

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
    glimmer_attn::mma_m16n8k16<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }

  float me = fmaxf(d0, d2);
  me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 4));
  me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 8));
  me = fmaxf(me, __shfl_xor_sync(0xFFFFFFFFu, me, 16));

  float mo = fmaxf(d1, d3);
  mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 4));
  mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 8));
  mo = fmaxf(mo, __shfl_xor_sync(0xFFFFFFFFu, mo, 16));

  out_e = me;
  out_o = mo;
}

// Single warp computes exact L2 lower bound max_g(q_g . mu) AND exact L2 Cauchy-Schwarz upper bound
// max_g(q_g . mu + min(||q_g|| r_all, sum_p ||q_g^p|| r_p)) for 8 superblocks simultaneously!
template <int32_t kStride>
__device__ __forceinline__ void warp_mma_l2_bounds_8sbs(
    const uint16_t (&s_Q)[kGqaRatio][kStride],
    const float (&s_qn_all)[kGqaRatio],
    const float (&s_qn_sub)[kGqaRatio][4],
    const uint16_t (*s_mu)[kStride],
    const GlimmerQsaL2Meta* __restrict__ s_meta,
    int32_t lane,
    float& lb_e, float& lb_o,
    float& ub_e, float& ub_o) {
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);
    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_mu[groupID   ][k_off + tid4 * 2]);
    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_mu[groupID   ][k_off + 8 + tid4 * 2]);
    glimmer_attn::mma_m16n8k16<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
  }

  const int32_t c0 = tid4 * 2;
  const int32_t c1 = c0 + 1;
  const GlimmerQsaL2Meta& m0 = s_meta[c0];
  const GlimmerQsaL2Meta& m1 = s_meta[c1];

  auto calc_pen = [&](int32_t g, const GlimmerQsaL2Meta& m) -> float {
    if (m.magic != kL2ValidMagic || m.valid_blks == 0u) return 1.0e29f;
    const float p_all = s_qn_all[g] * m.r_all;
    const float p_sub =
        fmaf(s_qn_sub[g][0], __half2float(m.r_sub[0]),
        fmaf(s_qn_sub[g][1], __half2float(m.r_sub[1]),
        fmaf(s_qn_sub[g][2], __half2float(m.r_sub[2]),
             s_qn_sub[g][3] * __half2float(m.r_sub[3]))));
    return fminf(p_all, p_sub);
  };

  const int32_t g0 = groupID;
  const int32_t g1 = groupID + 8;

  const bool v0 = (m0.magic == kL2ValidMagic && m0.valid_blks > 0u);
  const bool v1 = (m1.magic == kL2ValidMagic && m1.valid_blks > 0u);

  float le = v0 ? fmaxf(d0, d2) : -1.0e30f;
  float lo = v1 ? fmaxf(d1, d3) : -1.0e30f;
  float ue = v0 ? fmaxf(d0 + calc_pen(g0, m0), d2 + calc_pen(g1, m0)) : 1.0e30f;
  float uo = v1 ? fmaxf(d1 + calc_pen(g0, m1), d3 + calc_pen(g1, m1)) : 1.0e30f;

  le = fmaxf(le, __shfl_xor_sync(0xFFFFFFFFu, le, 4));
  le = fmaxf(le, __shfl_xor_sync(0xFFFFFFFFu, le, 8));
  le = fmaxf(le, __shfl_xor_sync(0xFFFFFFFFu, le, 16));

  lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 4));
  lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 8));
  lo = fmaxf(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, 16));

  ue = fmaxf(ue, __shfl_xor_sync(0xFFFFFFFFu, ue, 4));
  ue = fmaxf(ue, __shfl_xor_sync(0xFFFFFFFFu, ue, 8));
  ue = fmaxf(ue, __shfl_xor_sync(0xFFFFFFFFu, ue, 16));

  uo = fmaxf(uo, __shfl_xor_sync(0xFFFFFFFFu, uo, 4));
  uo = fmaxf(uo, __shfl_xor_sync(0xFFFFFFFFu, uo, 8));
  uo = fmaxf(uo, __shfl_xor_sync(0xFFFFFFFFu, uo, 16));

  lb_e = le; lb_o = lo;
  ub_e = ue; ub_o = uo;
}

// =============================================================================
// 5. Incremental O(1) Update & Full-Slot Rebuild Kernels (100% Bit-Exact Match!)
// =============================================================================
// Both incremental update and full-slot rebuild call the EXACT same device
// routines device_compute_l1_blk_k() and device_compute_l2_sb() -> 0 ULP drift!

// Compute exact FP16 mean K for ONE block-16 (blk) of (kv_layer_base, h_kv) using 64 threads!
template <bool IS_NVFP4>
__device__ __forceinline__ void device_compute_l1_blk_k(
    const uint8_t* __restrict__ kv_layer_bytes,
    GlimmerQsaBlkK* __restrict__ dst_blk_k,
    int32_t h_kv,
    int32_t blk,
    int32_t seq_len,
    int32_t tid) {
  // tid in 0..63 -> handles dims (2*tid, 2*tid + 1)
  const int32_t t0  = blk << kQsaBlkShift;
  const int32_t cnt = min(kQsaBlkSize, seq_len - t0);
  if (cnt <= 0) return;

  float sum_lo = 0.0f;
  float sum_hi = 0.0f;

  if constexpr (IS_NVFP4) {
    const NVFP4Block16KV::HeadTile& ht =
        reinterpret_cast<const NVFP4Block16KV*>(kv_layer_bytes)[blk].head[h_kv];
    const int32_t g16 = tid >> 3;  // 0..7
    if (cnt == kQsaBlkSize) {
#pragma unroll
      for (int32_t r = 0; r < kQsaBlkSize; ++r) {
        const uint8_t q_b  = __ldg(&ht.k_q[r][tid]);
        const uint8_t sc_b = __ldg(&ht.k_sc[r][g16]);
        const __half2 val  = __hmul2(glimmer_attn::e2m1x2_to_half2(q_b),
                                     glimmer_attn::ue4m3_broadcast_half2(sc_b));
        const float2 fv    = __half22float2(val);
        sum_lo += fv.x;
        sum_hi += fv.y;
      }
    } else {
      for (int32_t r = 0; r < cnt; ++r) {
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
    const BF16Block16KV::HeadTile& ht =
        reinterpret_cast<const BF16Block16KV*>(kv_layer_bytes)[blk].head[h_kv];
    for (int32_t r = 0; r < cnt; ++r) {
      const __nv_bfloat162 b2 =
          __ldg(reinterpret_cast<const __nv_bfloat162*>(&ht.k[r][tid * 2]));
      const float2 fv = __bfloat1622float2(b2);
      sum_lo += fv.x;
      sum_hi += fv.y;
    }
  }

  const float inv = 1.0f / static_cast<float>(cnt);
  *reinterpret_cast<__half2*>(&dst_blk_k[blk].k[tid * 2]) =
      __floats2half2_rn(sum_lo * inv, sum_hi * inv);
}

// Compute exact L2 superblock-256 mean + exact sphere/subspace radii using 128 threads!
__device__ __forceinline__ void device_compute_l2_sb(
    const GlimmerQsaBlkK* __restrict__ l1_blks,
    GlimmerQsaBlkK* __restrict__ l2_mu,
    GlimmerQsaL2Meta* __restrict__ l2_meta,
    int32_t sb,
    int32_t total_blks,
    int32_t d) {
  // d in 0..127; warp = d >> 5 in 0..3 IS the exact 32-dim subspace index!
  const int32_t b0  = sb << kQsaL2GroupShift;
  const int32_t cnt = min(kQsaL2GroupBlks, total_blks - b0);
  if (cnt <= 0) {
    if (d == 0) {
      GlimmerQsaL2Meta empty{};
      l2_meta[sb] = empty;
    }
    return;
  }

  const int32_t warp = d >> 5;
  const int32_t lane = d & 31;

  // Store 16 x 128 floats in SMEM (8 KiB, 0-way bank conflict!) -> 0B stack frame, 0B spills!
  __shared__ float s_kv[kQsaL2GroupBlks][kHd];
  __shared__ float s_w[4];

  float sum = 0.0f;
  for (int32_t j = 0; j < cnt; ++j) {
    const float v = __half2float(__ldg(&l1_blks[b0 + j].k[d]));
    s_kv[j][d] = v;
    sum += v;
  }

  const __half mu_h = __float2half_rn(sum * (1.0f / static_cast<float>(cnt)));
  l2_mu[sb].k[d] = mu_h;
  const float mu_f = __half2float(mu_h);

  float r_all_sq = 0.0f;
  float r_sub_sq = 0.0f;

  for (int32_t j = 0; j < cnt; ++j) {
    const float df = s_kv[j][d] - mu_f;
    const float sub_sq = glimmer_attn::warp_reduce_sum(df * df);
    r_sub_sq = fmaxf(r_sub_sq, sub_sq);
    if (lane == 0) s_w[warp] = sub_sq;
    __syncthreads();
    if (d == 0) {
      const float all_sq = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]);
      r_all_sq = fmaxf(r_all_sq, all_sq);
    }
    __syncthreads();
  }

  if (lane == 0) s_w[warp] = sqrtf(r_sub_sq);
  __syncthreads();

  if (d == 0) {
    // Tiny upward safety factor (0.2% + 1e-4) ensures strict soundness under --use_fast_math
    constexpr float kSafetyMul = 1.002f;
    constexpr float kSafetyAdd = 1.0e-4f;
    GlimmerQsaL2Meta meta;
    meta.r_all      = sqrtf(r_all_sq) * kSafetyMul + kSafetyAdd;
    meta.r_sub[0]   = f32_to_half_ceil_pos(s_w[0] * kSafetyMul + kSafetyAdd);
    meta.r_sub[1]   = f32_to_half_ceil_pos(s_w[1] * kSafetyMul + kSafetyAdd);
    meta.r_sub[2]   = f32_to_half_ceil_pos(s_w[2] * kSafetyMul + kSafetyAdd);
    meta.r_sub[3]   = f32_to_half_ceil_pos(s_w[3] * kSafetyMul + kSafetyAdd);
    meta.valid_blks = static_cast<uint16_t>(cnt);
    meta.magic      = kL2ValidMagic;
    l2_meta[sb]     = meta;
  }
}

// Incremental O(1) L1 blk_k update on KV append (100% CUDA Graph safe with dynamic d_pos0!).
// Supports BOTH single-slot (d_slot_ids == nullptr, M >= 1) AND batched multi-slot (d_slot_ids != nullptr, B slots),
// and BOTH single-layer (grid.z == 1) AND all-13-layers (grid.z == num_global_layers)!
template <bool IS_NVFP4>
__global__ __launch_bounds__(64, 8)
void k_glimmer_qsa_update_blk_k(
    const uint8_t* __restrict__ global_kv_base,
    size_t kv_slot_stride_bytes,
    size_t kv_layer_stride_bytes,
    uint8_t* __restrict__ blk_k_base,
    size_t blk_k_slot_stride_bytes,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M_or_B,
    int32_t slot_host,
    int32_t g_idx_offset,
    int32_t max_blks) {
  const int32_t tid   = threadIdx.x;  // 0..63
  const int32_t h_kv  = blockIdx.y;   // 0..1
  const int32_t g_idx = g_idx_offset + static_cast<int32_t>(blockIdx.z);

  glimmer_attn::pdl_wait_prior();

  int32_t slot    = slot_host;
  int32_t blk     = 0;
  int32_t seq_len = 0;

  if (d_slot_ids != nullptr) {
    // Batched decode mode: blockIdx.x = batch index b in [0, B)
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= M_or_B) return;
    slot    = d_slot_ids[b];
    const int32_t pos = d_pos0[b];
    if (slot < 0 || pos < 0) return;
    blk     = pos >> kQsaBlkShift;
    seq_len = pos + 1;
  } else {
    // Single-slot append of M tokens at [pos0 .. pos0 + M - 1]:
    // blockIdx.x = relative touched block offset in [0, ceil(M/16) + 1)
    const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    if (pos0 < 0 || M_or_B <= 0) return;
    const int32_t b0 = pos0 >> kQsaBlkShift;
    const int32_t b1 = (pos0 + M_or_B - 1) >> kQsaBlkShift;
    blk = b0 + static_cast<int32_t>(blockIdx.x);
    if (blk > b1) return;
    seq_len = pos0 + M_or_B;
  }
  if (blk < 0 || blk >= max_blks) return;

  const uint8_t* kv_layer =
      global_kv_base +
      static_cast<size_t>(slot) * kv_slot_stride_bytes +
      static_cast<size_t>(g_idx) * kv_layer_stride_bytes;
  GlimmerQsaBlkK* dst_l1 = reinterpret_cast<GlimmerQsaBlkK*>(
      blk_k_base +
      static_cast<size_t>(slot) * blk_k_slot_stride_bytes +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);

  device_compute_l1_blk_k<IS_NVFP4>(kv_layer, dst_l1, h_kv, blk, seq_len, tid);

  glimmer_attn::pdl_launch_dependents();
}

// Incremental O(1) L2 superblock-256 update (100% CUDA Graph safe with dynamic d_pos0!).
__global__ __launch_bounds__(128, 4)
void k_glimmer_qsa_update_l2(
    const uint8_t* __restrict__ blk_k_base,
    size_t blk_k_slot_stride_bytes,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    uint8_t* __restrict__ l2_base,
    size_t l2_slot_stride_bytes,
    size_t l2_mu_head_bytes,
    size_t l2_meta_slot_off,
    size_t l2_meta_head_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t M_or_B,
    int32_t slot_host,
    int32_t g_idx_offset,
    int32_t max_sbs) {
  const int32_t d     = threadIdx.x;  // 0..127
  const int32_t h_kv  = blockIdx.y;   // 0..1
  const int32_t g_idx = g_idx_offset + static_cast<int32_t>(blockIdx.z);

  glimmer_attn::pdl_wait_prior();

  int32_t slot       = slot_host;
  int32_t sb         = 0;
  int32_t total_blks = 0;

  if (d_slot_ids != nullptr) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= M_or_B) return;
    slot = d_slot_ids[b];
    const int32_t pos = d_pos0[b];
    if (slot < 0 || pos < 0) return;
    sb         = pos >> kQsaSbShift;
    total_blks = (pos + 1 + kQsaBlkSize - 1) >> kQsaBlkShift;
  } else {
    const int32_t pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    if (pos0 < 0 || M_or_B <= 0) return;
    const int32_t sb0 = pos0 >> kQsaSbShift;
    const int32_t sb1 = (pos0 + M_or_B - 1) >> kQsaSbShift;
    sb = sb0 + static_cast<int32_t>(blockIdx.x);
    if (sb > sb1) return;
    total_blks = (pos0 + M_or_B + kQsaBlkSize - 1) >> kQsaBlkShift;
  }
  if (sb < 0 || sb >= max_sbs) return;

  const GlimmerQsaBlkK* l1_blks = reinterpret_cast<const GlimmerQsaBlkK*>(
      blk_k_base +
      static_cast<size_t>(slot) * blk_k_slot_stride_bytes +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);
  const size_t hl = static_cast<size_t>(g_idx) * kHkv + h_kv;
  GlimmerQsaBlkK* l2_mu = reinterpret_cast<GlimmerQsaBlkK*>(
      l2_base + static_cast<size_t>(slot) * l2_slot_stride_bytes + hl * l2_mu_head_bytes);
  GlimmerQsaL2Meta* l2_meta = reinterpret_cast<GlimmerQsaL2Meta*>(
      l2_base + static_cast<size_t>(slot) * l2_slot_stride_bytes +
      l2_meta_slot_off + hl * l2_meta_head_bytes);

  device_compute_l2_sb(l1_blks, l2_mu, l2_meta, sb, total_blks, d);

  glimmer_attn::pdl_launch_dependents();
}

// Fast full-slot L1 rebuild across all 13 Global layers (for glimmer_host_prefix_load / GLMRKV01!)
// Grid: dim3(n_blks, kHkv, num_global_layers), Block: 64
template <bool IS_NVFP4>
__global__ __launch_bounds__(64, 8)
void k_glimmer_qsa_rebuild_slot(
    const uint8_t* __restrict__ global_kv_slot_base,
    size_t kv_layer_stride_bytes,
    uint8_t* __restrict__ blk_k_slot_base,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    int32_t seq_len,
    int32_t n_blks) {
  const int32_t blk   = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t g_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t tid   = threadIdx.x;  // 0..63
  if (blk >= n_blks) return;

  glimmer_attn::pdl_wait_prior();

  const uint8_t* kv_layer = global_kv_slot_base + static_cast<size_t>(g_idx) * kv_layer_stride_bytes;
  GlimmerQsaBlkK* dst_l1 = reinterpret_cast<GlimmerQsaBlkK*>(
      blk_k_slot_base +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);

  device_compute_l1_blk_k<IS_NVFP4>(kv_layer, dst_l1, h_kv, blk, seq_len, tid);

  glimmer_attn::pdl_launch_dependents();
}

// Fast full-slot L2 rebuild across all 13 Global layers (runs immediately after k_glimmer_qsa_rebuild_slot!)
// Grid: dim3(n_sbs, kHkv, num_global_layers), Block: 128
__global__ __launch_bounds__(128, 4)
void k_glimmer_qsa_rebuild_l2_slot(
    const uint8_t* __restrict__ blk_k_slot_base,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    uint8_t* __restrict__ l2_slot_base,
    size_t l2_mu_head_bytes,
    size_t l2_meta_slot_off,
    size_t l2_meta_head_bytes,
    int32_t total_blks,
    int32_t n_sbs) {
  const int32_t sb    = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv  = static_cast<int32_t>(blockIdx.y);
  const int32_t g_idx = static_cast<int32_t>(blockIdx.z);
  const int32_t d     = threadIdx.x;  // 0..127
  if (sb >= n_sbs) return;

  glimmer_attn::pdl_wait_prior();

  const GlimmerQsaBlkK* l1_blks = reinterpret_cast<const GlimmerQsaBlkK*>(
      blk_k_slot_base +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);
  const size_t hl = static_cast<size_t>(g_idx) * kHkv + h_kv;
  GlimmerQsaBlkK* l2_mu = reinterpret_cast<GlimmerQsaBlkK*>(
      l2_slot_base + hl * l2_mu_head_bytes);
  GlimmerQsaL2Meta* l2_meta = reinterpret_cast<GlimmerQsaL2Meta*>(
      l2_slot_base + l2_meta_slot_off + hl * l2_meta_head_bytes);

  device_compute_l2_sb(l1_blks, l2_mu, l2_meta, sb, total_blks, d);

  glimmer_attn::pdl_launch_dependents();
}

// =============================================================================
// 6. Graphed Device-Side Hierarchical Top-K Block Selector (L2 -> L1 -> Top-K)
// =============================================================================

// Device helper: resolve sequence parameters cleanly for single-seq, batched, or ragged mode
__device__ __forceinline__ void resolve_seq_params(
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    int32_t seq_idx,
    int32_t& out_slot,
    int32_t& out_pos0,
    int32_t& out_q_off,
    int32_t& out_q_len) {
  if (d_seqs != nullptr) {
    const GlimmerQsaSeqDesc& s = d_seqs[seq_idx];
    out_slot  = s.slot_id;
    out_pos0  = (d_pos0 != nullptr) ? d_pos0[seq_idx] : s.pos0;
    out_q_off = s.q_offset;
    out_q_len = s.q_len;
  } else if (d_slot_ids != nullptr) {
    out_slot  = d_slot_ids[seq_idx];
    out_pos0  = d_pos0[seq_idx];
    out_q_off = seq_idx;
    out_q_len = 1;
  } else {
    out_slot  = slot_host;
    out_pos0  = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
    out_q_off = 0;
    out_q_len = q_len_host;
  }
}

__device__ __forceinline__ void compute_qsa_regions(
    int32_t pos0,
    int32_t q_len,
    const GlimmerQsaPolicy& pol,
    int32_t& seq_len,
    int32_t& total_blks,
    int32_t& sink_end,
    int32_t& recent_beg,
    int32_t& mid_beg,
    int32_t& mid_end,
    int32_t& top_k) {
  seq_len    = pos0 + q_len;
  total_blks = (seq_len + kQsaBlkSize - 1) >> kQsaBlkShift;
  top_k      = min(max(1, pol.top_k_blks), kMaxTopKBlks);
  const int32_t max_sink_allowed = max(0, kMaxAttendedBlks - top_k - 1);
  sink_end   = min(min(max(0, pol.sink_blks), total_blks), max_sink_allowed);
  const int32_t min_recent_for_q = ((q_len + kQsaBlkSize - 1) >> kQsaBlkShift) + 2;
  int32_t eff_recent = max(max(1, pol.recent_blks), min_recent_for_q);
  const int32_t max_recent_allowed = max(0, kMaxAttendedBlks - sink_end - top_k);
  eff_recent = max(0, min(eff_recent, max_recent_allowed));
  recent_beg = max(sink_end, total_blks - eff_recent);
  mid_beg    = sink_end;
  mid_end    = recent_beg;
}

// Q1: Shared predicates across L2 score, L2 seed/filter, L1 score, and select stages
__device__ __forceinline__ bool qsa_use_dense_fallback(
    int32_t seq_len, int32_t n_mid, int32_t top_k, const GlimmerQsaPolicy& pol) {
  return (seq_len < pol.qsa_threshold) || (n_mid <= top_k);
}

__device__ __forceinline__ bool qsa_use_l2_stage(
    int32_t seq_len, int32_t n_mid, int32_t top_k, const GlimmerQsaPolicy& pol) {
  return !qsa_use_dense_fallback(seq_len, n_mid, top_k, pol) && (n_mid >= pol.min_l2_mid_blks);
}

// Stage A: Split-SB Blackwell FP16 Tensor Core L2 Exact Lower & Upper Bound Scorer
// Grid: dim3(n_l2_splits, kHkv, num_seqs), Block: 128 (4 warps)
__global__ __launch_bounds__(128, 2)
void k_glimmer_qsa_l2_score(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ l2_base,
    size_t l2_slot_stride_bytes,
    size_t l2_mu_head_bytes,
    size_t l2_meta_slot_off,
    size_t l2_meta_head_bytes,
    int32_t g_idx,
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    GlimmerQsaPolicy pol,
    int32_t max_sbs,
    float* __restrict__ d_sb_lb,
    float* __restrict__ d_sb_ub) {
  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t n_sp    = static_cast<int32_t>(gridDim.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;     // 0..31
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();

  int32_t slot, pos0, q_off, q_len;
  resolve_seq_params(d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
                     seq_idx, slot, pos0, q_off, q_len);
  if (slot < 0 || q_len <= 0) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  int32_t seq_len, total_blks, sink_end, recent_beg, mid_beg, mid_end, top_k;
  compute_qsa_regions(pos0, q_len, pol, seq_len, total_blks,
                      sink_end, recent_beg, mid_beg, mid_end, top_k);

  const int32_t n_mid = mid_end - mid_beg;
  if (!qsa_use_l2_stage(seq_len, n_mid, top_k, pol)) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const int32_t sb_first = mid_beg >> kQsaL2GroupShift;
  const int32_t sb_last  = min((mid_end - 1) >> kQsaL2GroupShift, max_sbs - 1);
  const int32_t n_sbs    = max(0, sb_last - sb_first + 1);

  const int32_t sbs_per_sp = (n_sbs + n_sp - 1) / n_sp;
  const int32_t local_beg  = sp * sbs_per_sp;
  const int32_t local_end  = min(n_sbs, local_beg + sbs_per_sp);
  if (local_beg >= local_end) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;  // 136
  __shared__ uint16_t         s_Q[4][kGqaRatio][kStride];   // 17,408 B
  __shared__ uint16_t         s_mu[32][kStride];            //  8,704 B
  __shared__ GlimmerQsaL2Meta s_meta[32];                   //    512 B
  __shared__ float            s_qn_all[4][kGqaRatio];       //    256 B
  __shared__ float            s_qn_sub[4][kGqaRatio][4];    //  1,024 B
  // Total static SMEM = 27,904 B (~27.25 KiB -> 3 CTAs/SM on GB10!)

  const size_t hl = static_cast<size_t>(g_idx) * kHkv + h_kv;
  const GlimmerQsaBlkK* l2_mu = reinterpret_cast<const GlimmerQsaBlkK*>(
      l2_base + static_cast<size_t>(slot) * l2_slot_stride_bytes + hl * l2_mu_head_bytes);
  const GlimmerQsaL2Meta* l2_meta = reinterpret_cast<const GlimmerQsaL2Meta*>(
      l2_base + static_cast<size_t>(slot) * l2_slot_stride_bytes +
      l2_meta_slot_off + hl * l2_meta_head_bytes);

  const int64_t meta_base = (static_cast<int64_t>(seq_idx) * kHkv + h_kv) * max_sbs;
  float* out_lb = d_sb_lb + meta_base;
  float* out_ub = d_sb_ub + meta_base;

  // Outer loop over query chunks of 4: s_Q and q_norms are computed ONLY ONCE per 4 tokens
  // (1x for M=1, 4x total for M=16!), while l2_mu (<= 512 KiB/head @ 512K) stays L2-cache hot!
  for (int32_t t0 = 0; t0 < q_len; t0 += 4) {
    const int32_t n_qt = min(4, q_len - t0);
    cta_load_q_fp16<4, kStride>(s_Q, q, q_off + t0, n_qt, h_kv, tid, 128);
    __syncthreads();
    cta_compute_q_norms_from_fp16<4, kStride>(s_Q, s_qn_all, s_qn_sub, n_qt, tid, 128);
    __syncthreads();

    for (int32_t loc = local_beg; loc < local_end; loc += 32) {
      const int32_t chunk = min(32, local_end - loc);

      // Collaboratively load up to 32 superblocks' mu[128] (512 uint4s / 128 thr = 4 uint4s/thr!)
#pragma unroll
      for (int32_t iter = 0; iter < 4; ++iter) {
        const int32_t idx = tid + iter * 128;  // 0..511
        const int32_t r   = idx >> 4;          // 0..31
        const int32_t c   = idx & 15;          // 0..15 (x8 halfs = 16 B)
        if (r < chunk) {
          const int32_t sb = sb_first + loc + r;
          *reinterpret_cast<uint4*>(&s_mu[r][c * 8]) =
              __ldg(reinterpret_cast<const uint4*>(l2_mu[sb].k) + c);
        } else {
          *reinterpret_cast<uint4*>(&s_mu[r][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < 32) {
        if (tid < chunk) {
          const int32_t sb = sb_first + loc + tid;
          *reinterpret_cast<uint4*>(&s_meta[tid]) =
              __ldg(reinterpret_cast<const uint4*>(&l2_meta[sb]));
        } else {
          GlimmerQsaL2Meta z{};
          s_meta[tid] = z;
        }
      }
      __syncthreads();

      const int32_t w_sb_base = warp * 8;
      float best_lb_e = -1.0e30f, best_lb_o = -1.0e30f;
      float best_ub_e = -1.0e30f, best_ub_o = -1.0e30f;

      if (w_sb_base < chunk) {
        for (int32_t qt = 0; qt < n_qt; ++qt) {
          float le, lo, ue, uo;
          warp_mma_l2_bounds_8sbs<kStride>(
              s_Q[qt], s_qn_all[qt], s_qn_sub[qt], &s_mu[w_sb_base], &s_meta[w_sb_base],
              lane, le, lo, ue, uo);
          best_lb_e = fmaxf(best_lb_e, le);
          best_lb_o = fmaxf(best_lb_o, lo);
          best_ub_e = fmaxf(best_ub_e, ue);
          best_ub_o = fmaxf(best_ub_o, uo);
        }
      }

      if (groupID == 0) {
        const int32_t r0 = w_sb_base + tid4 * 2;
        const int32_t r1 = r0 + 1;
        if (r0 < chunk) {
          const int32_t sb0 = sb_first + loc + r0;
          const bool is_boundary = (sb0 == sb_first) || (sb0 == sb_last);
          const float ub0 = is_boundary ? 1.0e30f : best_ub_e;
          out_lb[sb0] = (t0 == 0) ? best_lb_e : fmaxf(out_lb[sb0], best_lb_e);
          out_ub[sb0] = (t0 == 0) ? ub0       : fmaxf(out_ub[sb0], ub0);
        }
        if (r1 < chunk) {
          const int32_t sb1 = sb_first + loc + r1;
          const bool is_boundary = (sb1 == sb_first) || (sb1 == sb_last);
          const float ub1 = is_boundary ? 1.0e30f : best_ub_o;
          out_lb[sb1] = (t0 == 0) ? best_lb_o : fmaxf(out_lb[sb1], best_lb_o);
          out_ub[sb1] = (t0 == 0) ? ub1       : fmaxf(out_ub[sb1], ub1);
        }
      }
      __syncthreads();
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// Stage B: Seed Top-S_seed Superblocks -> Exact Inline L1 Threshold tau_seed -> Exact U_sb Filter
// Grid: dim3(kHkv, num_seqs), Block: 256 (8 warps)
__global__ __launch_bounds__(256, 2)
void k_glimmer_qsa_l2_seed_filter(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ blk_k_base,
    size_t blk_k_slot_stride_bytes,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    int32_t g_idx,
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    GlimmerQsaPolicy pol,
    int32_t max_sbs,
    const float* __restrict__ d_sb_lb,
    const float* __restrict__ d_sb_ub,
    int32_t* __restrict__ d_verify_sbs,
    int32_t* __restrict__ d_n_verify_sbs,
    float* __restrict__ d_tau_seed,
    float* __restrict__ d_seed_scores,
    int32_t* __restrict__ d_seed_blks,
    int32_t* __restrict__ d_seed_cnt,
    int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_n_sel) {
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.x);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = threadIdx.x;  // 0..255
  const int32_t warp    = tid >> 5;     // 0..7
  const int32_t lane    = tid & 31;     // 0..31
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();

  const int32_t meta_idx = seq_idx * kHkv + h_kv;

  int32_t slot, pos0, q_off, q_len;
  resolve_seq_params(d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
                     seq_idx, slot, pos0, q_off, q_len);
  if (slot < 0 || q_len <= 0) {
    if (tid == 0) {
      d_n_sel[meta_idx]        = -1;
      d_n_verify_sbs[meta_idx] = 0;
      d_seed_cnt[meta_idx]     = 0;
      d_cand_cnt[meta_idx]     = 0;
      d_tau_seed[meta_idx]     = -FLT_MAX;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  int32_t seq_len, total_blks, sink_end, recent_beg, mid_beg, mid_end, top_k;
  compute_qsa_regions(pos0, q_len, pol, seq_len, total_blks,
                      sink_end, recent_beg, mid_beg, mid_end, top_k);

  const int32_t n_mid = mid_end - mid_beg;

  // 1. Exact dense fallback when seq_len < qsa_threshold or middle fits inside top_k!
  if (qsa_use_dense_fallback(seq_len, n_mid, top_k, pol)) {
    if (tid == 0) {
      d_n_sel[meta_idx]        = -1;  // Dense sentinel!
      d_n_verify_sbs[meta_idx] = 0;
      d_seed_cnt[meta_idx]     = 0;
      d_cand_cnt[meta_idx]     = 0;
      d_tau_seed[meta_idx]     = -FLT_MAX;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const int32_t sb_first = mid_beg >> kQsaL2GroupShift;
  const int32_t sb_last  = min((mid_end - 1) >> kQsaL2GroupShift, max_sbs - 1);
  const int32_t n_sbs    = max(0, sb_last - sb_first + 1);

  int32_t* my_verify_sbs = d_verify_sbs + static_cast<size_t>(meta_idx) * max_sbs;

  // 2. Q1: Direct L1 path when !qsa_use_l2_stage (n_mid < min_l2_mid_blks) — never reads stale L2 bounds!
  if (!qsa_use_l2_stage(seq_len, n_mid, top_k, pol)) {
    for (int32_t i = tid; i < n_sbs; i += 256) {
      my_verify_sbs[i] = sb_first + i;
    }
    if (tid == 0) {
      d_n_verify_sbs[meta_idx] = n_sbs;
      d_tau_seed[meta_idx]     = -FLT_MAX;
      d_seed_cnt[meta_idx]     = 0;
      d_cand_cnt[meta_idx]     = 0;
      d_n_sel[meta_idx]        = 0;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  // 3. 2-Level Hierarchical L2 -> L1 Seed & Exact Branch-and-Bound Filter
  static constexpr int32_t kStride = kHd + 8;  // 136
  __shared__ uint16_t s_Q[2][kGqaRatio][kStride];        //  8,704 B
  __shared__ uint16_t s_K[64][kStride];                  // 17,408 B (4 full SBs = 64 L1 blks!)
  __shared__ float    s_blk_scores[1024];                //  4,096 B
  __shared__ int32_t  s_blk_ids[1024];                   //  4,096 B
  __shared__ float    s_seed_val[kMaxSeedSbs];           //    256 B
  __shared__ int32_t  s_seed_idx[kMaxSeedSbs];           //    256 B
  __shared__ float    s_tmp_val[kMaxSeedSbs];            //    256 B
  __shared__ int32_t  s_tmp_idx[kMaxSeedSbs];            //    256 B
  __shared__ uint32_t s_is_seed[kSeedBitmaskWords];      //  1,024 B (covers up to 2M tokens!)
  __shared__ int32_t  s_verify_cnt;
  // Total static SMEM = 36,356 B (~35.5 KiB -> 2 CTAs/SM on GB10!)

  const int32_t want_seed = min(kMaxSeedSbs, max(pol.l2_seed_sbs, ((top_k + 15) >> 4) + 4));
  const int32_t n_seed    = min(n_sbs, want_seed);

  const float* my_sb_lb = d_sb_lb + static_cast<size_t>(meta_idx) * max_sbs;
  const float* my_sb_ub = d_sb_ub + static_cast<size_t>(meta_idx) * max_sbs;

  // Step 3.1: Warp-0-only streaming 64-element bitonic Top-n_seed by L_sb (ZERO __syncthreads() in loop!)
  s_is_seed[tid] = 0u;
  if (warp == 0) {
    s_seed_val[lane]      = -1.0e30f;
    s_seed_idx[lane]      = -1;
    s_seed_val[lane + 32] = -1.0e30f;
    s_seed_idx[lane + 32] = -1;
    __syncwarp();

    for (int32_t base = 0; base < n_sbs; base += kMaxSeedSbs) {
      const int32_t loc0 = base + lane;
      const int32_t loc1 = base + lane + 32;
      if (loc0 < n_sbs) {
        const int32_t sb = sb_first + loc0;
        s_tmp_val[lane] = __ldg(my_sb_lb + sb);
        s_tmp_idx[lane] = sb;
      } else {
        s_tmp_val[lane] = -1.0e30f;
        s_tmp_idx[lane] = -1;
      }
      if (loc1 < n_sbs) {
        const int32_t sb = sb_first + loc1;
        s_tmp_val[lane + 32] = __ldg(my_sb_lb + sb);
        s_tmp_idx[lane + 32] = sb;
      } else {
        s_tmp_val[lane + 32] = -1.0e30f;
        s_tmp_idx[lane + 32] = -1;
      }
      __syncwarp();

      warp_bitonic_sort_smem_kv_64<false>(s_tmp_val, s_tmp_idx, lane);

      if (qsa_better(s_tmp_val[lane], s_tmp_idx[lane], s_seed_val[lane], s_seed_idx[lane])) {
        s_seed_val[lane] = s_tmp_val[lane];
        s_seed_idx[lane] = s_tmp_idx[lane];
      }
      if (qsa_better(s_tmp_val[lane + 32], s_tmp_idx[lane + 32], s_seed_val[lane + 32], s_seed_idx[lane + 32])) {
        s_seed_val[lane + 32] = s_tmp_val[lane + 32];
        s_seed_idx[lane + 32] = s_tmp_idx[lane + 32];
      }
      __syncwarp();

      warp_bitonic_sort_smem_kv_64<true>(s_seed_val, s_seed_idx, lane);
    }
  }
  __syncthreads();

  // Mark seed superblocks in O(1) 1 KiB SMEM bitmask
  if (tid < n_seed) {
    const int32_t sb = s_seed_idx[tid];
    if (sb >= sb_first) {
      const int32_t rel = sb - sb_first;
      if (rel < kSeedBitmaskWords * 32) {
        atomicOr(&s_is_seed[rel >> 5], 1u << (rel & 31));
      }
    }
  }

  // Clear all 1024 seed L1 score slots
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    const int32_t idx = tid + i * 256;
    s_blk_scores[idx] = -1.0e30f;
    s_blk_ids[idx]    = -1;
  }
  __syncthreads();

  // Step 3.2: Score all n_seed superblocks' L1 blk_k vectors inline with FP16 TC MMA!
  // Outer t0 loop loads s_Q ONLY ceil(q_len/2) times total (1x for M=1, 8x for M=16 instead of 64x!),
  // while the <= 128 KiB seed L1 blocks stay hot in L2 cache!
  const GlimmerQsaBlkK* l1_blks = reinterpret_cast<const GlimmerQsaBlkK*>(
      blk_k_base +
      static_cast<size_t>(slot) * blk_k_slot_stride_bytes +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);

  for (int32_t t0 = 0; t0 < q_len; t0 += 2) {
    const int32_t n_qt = min(2, q_len - t0);
    cta_load_q_fp16<2, kStride>(s_Q, q, q_off + t0, n_qt, h_kv, tid, 256);
    __syncthreads();

    // Process 4 seed SBs (= 64 L1 blocks = 8 warps x 8 blocks) per iteration!
    for (int32_t si0 = 0; si0 < n_seed; si0 += 4) {
      const int32_t n_si = min(4, n_seed - si0);
#pragma unroll
      for (int32_t iter = 0; iter < 4; ++iter) {
        const int32_t idx = tid + iter * 256;  // 0..1023
        const int32_t r   = idx >> 4;          // 0..63
        const int32_t c   = idx & 15;          // 0..15 (x8 halfs)
        const int32_t s_local = r >> 4;        // 0..3
        const int32_t j       = r & 15;        // 0..15
        if (s_local < n_si) {
          const int32_t sb = s_seed_idx[si0 + s_local];
          const int32_t b  = (sb << kQsaL2GroupShift) + j;
          if (b >= mid_beg && b < mid_end) {
            *reinterpret_cast<uint4*>(&s_K[r][c * 8]) =
                __ldg(reinterpret_cast<const uint4*>(l1_blks[b].k) + c);
          } else {
            *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      const int32_t w_r_base = warp * 8;
      const int32_t w_s_loc  = warp >> 1;  // 0..3
      float best_e = -1.0e30f, best_o = -1.0e30f;

      if (w_s_loc < n_si) {
        for (int32_t qt = 0; qt < n_qt; ++qt) {
          float me, mo;
          warp_mma_max16_8blks<kStride>(s_Q[qt], &s_K[w_r_base], lane, me, mo);
          best_e = fmaxf(best_e, me);
          best_o = fmaxf(best_o, mo);
        }
      }

      if (groupID == 0 && w_s_loc < n_si) {
        const int32_t sb = s_seed_idx[si0 + w_s_loc];
        const int32_t j0 = ((warp & 1) << 3) + tid4 * 2;
        const int32_t b0 = (sb << kQsaL2GroupShift) + j0;
        const int32_t b1 = b0 + 1;
        const int32_t out_slot0 = (si0 + w_s_loc) * 16 + j0;
        if (b0 >= mid_beg && b0 < mid_end) {
          s_blk_scores[out_slot0] = (t0 == 0) ? best_e : fmaxf(s_blk_scores[out_slot0], best_e);
          s_blk_ids[out_slot0]    = b0;
        }
        if (b1 >= mid_beg && b1 < mid_end) {
          s_blk_scores[out_slot0 + 1] = (t0 == 0) ? best_o : fmaxf(s_blk_scores[out_slot0 + 1], best_o);
          s_blk_ids[out_slot0 + 1]    = b1;
        }
      }
      __syncthreads();
    }
  }

  // Step 3.3: Bitonic sort all 1024 seed L1 blocks descending -> exact tau_seed & seed Top-K!
  bitonic_sort_smem_kv<1024, true>(s_blk_scores, s_blk_ids, tid, 256);

  float*   my_seed_scores = d_seed_scores + static_cast<size_t>(meta_idx) * kMaxTopKBlks;
  int32_t* my_seed_blks   = d_seed_blks   + static_cast<size_t>(meta_idx) * kMaxTopKBlks;
  for (int32_t i = tid; i < top_k; i += 256) {
    my_seed_scores[i] = s_blk_scores[i];
    my_seed_blks[i]   = s_blk_ids[i];
  }

  // Q5: Strictly verify top_k valid middle seed blocks exist; otherwise tau_seed = -FLT_MAX!
  const bool  have_full_k = (top_k > 0) && (top_k <= 1024) &&
                            (s_blk_ids[top_k - 1] >= mid_beg) &&
                            (s_blk_ids[top_k - 1] < mid_end) &&
                            isfinite(s_blk_scores[top_k - 1]);
  const float tau_seed    = have_full_k ? s_blk_scores[top_k - 1] : -FLT_MAX;
  __shared__ int32_t s_valid_seed_cnt;
  if (tid == 0) {
    int32_t vc = top_k;
    while (vc > 0 && (s_blk_ids[vc - 1] < mid_beg || s_blk_ids[vc - 1] >= mid_end)) --vc;
    s_valid_seed_cnt = vc;
  }

  // Step 3.4: Exact Cauchy-Schwarz L2 Pruning (U_sb >= tau_seed, skipping already-scored seeds!)
  if (tid == 0) s_verify_cnt = 0;
  __syncthreads();

  if (pol.l2_max_verify_sbs <= 0) {
    // 100% Exact branch-and-bound mode (0 false negatives guaranteed!)
    for (int32_t loc = tid; loc < n_sbs; loc += 256) {
      bool is_sd = false;
      if (loc < kSeedBitmaskWords * 32) {
        is_sd = (((s_is_seed[loc >> 5] >> (loc & 31)) & 1u) != 0u);
      } else {
        const int32_t sb = sb_first + loc;
        for (int32_t s = 0; s < n_seed; ++s) {
          if (s_seed_idx[s] == sb) { is_sd = true; break; }
        }
      }
      if (!is_sd) {
        const int32_t sb = sb_first + loc;
        const float ub   = __ldg(my_sb_ub + sb);
        if (ub >= tau_seed) {
          const int32_t pos = atomicAdd(&s_verify_cnt, 1);
          my_verify_sbs[pos] = sb;
        }
      }
    }
    __syncthreads();
  } else {
    // Optional capped verification budget mode: keep top min(cap, 512) surviving SBs by U_sb!
    const int32_t cap = min(pol.l2_max_verify_sbs, 512);
    // Reuse s_blk_scores[0..511] / s_blk_ids[0..511] (top) and [512..1023] (chunk)!
    for (int32_t i = tid; i < 512; i += 256) {
      s_blk_scores[i] = -1.0e30f;
      s_blk_ids[i]    = -1;
    }
    __syncthreads();

    for (int32_t base = 0; base < n_sbs; base += 512) {
      for (int32_t i = tid; i < 512; i += 256) {
        const int32_t loc = base + i;
        float val = -1.0e30f;
        int32_t id = -1;
        if (loc < n_sbs) {
          bool is_sd = false;
          if (loc < kSeedBitmaskWords * 32) {
            is_sd = (((s_is_seed[loc >> 5] >> (loc & 31)) & 1u) != 0u);
          } else {
            const int32_t sb_chk = sb_first + loc;
            for (int32_t s = 0; s < n_seed; ++s) {
              if (s_seed_idx[s] == sb_chk) { is_sd = true; break; }
            }
          }
          if (!is_sd) {
            const int32_t sb = sb_first + loc;
            const float ub   = __ldg(my_sb_ub + sb);
            if (ub >= tau_seed) {
              val = ub;
              id  = sb;
            }
          }
        }
        s_blk_scores[512 + i] = val;
        s_blk_ids[512 + i]    = id;
      }
      __syncthreads();

      bitonic_sort_smem_kv<512, false>(s_blk_scores + 512, s_blk_ids + 512, tid, 256);

      for (int32_t i = tid; i < 512; i += 256) {
        if (qsa_better(s_blk_scores[512 + i], s_blk_ids[512 + i], s_blk_scores[i], s_blk_ids[i])) {
          s_blk_scores[i] = s_blk_scores[512 + i];
          s_blk_ids[i]    = s_blk_ids[512 + i];
        }
      }
      __syncthreads();

      bitonic_sort_smem_kv<512, true>(s_blk_scores, s_blk_ids, tid, 256);
    }

    for (int32_t i = tid; i < cap; i += 256) {
      const int32_t sb = s_blk_ids[i];
      if (sb >= 0) {
        const int32_t pos = atomicAdd(&s_verify_cnt, 1);
        my_verify_sbs[pos] = sb;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    d_n_verify_sbs[meta_idx] = s_verify_cnt;
    d_tau_seed[meta_idx]     = tau_seed;
    d_seed_cnt[meta_idx]     = s_valid_seed_cnt;
    d_cand_cnt[meta_idx]     = 0;
    d_n_sel[meta_idx]        = 0;
  }

  glimmer_attn::pdl_launch_dependents();
}

// Stage C1: Split-SB Blackwell FP16 TC L1 Verification of Surviving Superblocks
// Grid: dim3(n_l1_splits, kHkv, num_seqs), Block: 128 (4 warps)
__global__ __launch_bounds__(128, 2)
void k_glimmer_qsa_l1_score_splits(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ blk_k_base,
    size_t blk_k_slot_stride_bytes,
    size_t blk_k_layer_stride_bytes,
    size_t blk_k_head_stride_bytes,
    int32_t g_idx,
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    GlimmerQsaPolicy pol,
    int32_t max_sbs,
    int32_t cand_cap,
    const int32_t* __restrict__ d_verify_sbs,
    const int32_t* __restrict__ d_n_verify_sbs,
    const float* __restrict__ d_tau_seed,
    float* __restrict__ d_cand_scores,
    int32_t* __restrict__ d_cand_blks,
    int32_t* __restrict__ d_cand_cnt) {
  const int32_t sp      = static_cast<int32_t>(blockIdx.x);
  const int32_t n_sp    = static_cast<int32_t>(gridDim.x);
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.y);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);

  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;     // 0..31
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();

  const int32_t meta_idx = seq_idx * kHkv + h_kv;
  const int32_t n_verify = __ldg(d_n_verify_sbs + meta_idx);
  if (n_verify <= 0) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const int32_t sbs_per_sp = (n_verify + n_sp - 1) / n_sp;
  const int32_t idx_beg    = sp * sbs_per_sp;
  const int32_t idx_end    = min(n_verify, idx_beg + sbs_per_sp);
  if (idx_beg >= idx_end) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  int32_t slot, pos0, q_off, q_len;
  resolve_seq_params(d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
                     seq_idx, slot, pos0, q_off, q_len);
  if (slot < 0 || q_len <= 0) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  int32_t seq_len, total_blks, sink_end, recent_beg, mid_beg, mid_end, top_k;
  compute_qsa_regions(pos0, q_len, pol, seq_len, total_blks,
                      sink_end, recent_beg, mid_beg, mid_end, top_k);
  if (qsa_use_dense_fallback(seq_len, mid_end - mid_beg, top_k, pol)) {
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  const float tau_seed = __ldg(d_tau_seed + meta_idx);

  static constexpr int32_t kStride = kHd + 8;  // 136
  __shared__ uint16_t s_Q[4][kGqaRatio][kStride];  // 17,408 B
  __shared__ uint16_t s_K[64][kStride];            // 17,408 B (4 full SBs = 64 L1 blks!)
  // Total static SMEM = 34,816 B (34.0 KiB -> 2 CTAs/SM = 96 active CTAs on GB10!)

  const bool q_fits_once = (q_len <= 4);
  if (q_fits_once) {
    cta_load_q_fp16<4, kStride>(s_Q, q, q_off, q_len, h_kv, tid, 128);
    __syncthreads();
  }

  const GlimmerQsaBlkK* l1_blks = reinterpret_cast<const GlimmerQsaBlkK*>(
      blk_k_base +
      static_cast<size_t>(slot) * blk_k_slot_stride_bytes +
      static_cast<size_t>(g_idx) * blk_k_layer_stride_bytes +
      static_cast<size_t>(h_kv) * blk_k_head_stride_bytes);
  const int32_t* my_verify_sbs = d_verify_sbs + static_cast<size_t>(meta_idx) * max_sbs;
  float*   my_cand_scores = d_cand_scores + static_cast<size_t>(meta_idx) * cand_cap;
  int32_t* my_cand_blks   = d_cand_blks   + static_cast<size_t>(meta_idx) * cand_cap;

  for (int32_t vi = idx_beg; vi < idx_end; vi += 4) {
    const int32_t n_sb_grp = min(4, idx_end - vi);
    int32_t sbs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      sbs[k] = (k < n_sb_grp) ? __ldg(my_verify_sbs + vi + k) : -1;
    }

    // Load 4 superblocks (64 L1 blocks = 1024 uint4s / 128 thr = 8 uint4s/thr)
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx = tid + iter * 128;  // 0..1023
      const int32_t r   = idx >> 4;          // 0..63
      const int32_t c   = idx & 15;          // 0..15
      const int32_t sb  = sbs[r >> 4];
      const int32_t b   = (sb >= 0) ? ((sb << kQsaL2GroupShift) + (r & 15)) : -1;
      if (b >= mid_beg && b < mid_end) {
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) =
            __ldg(reinterpret_cast<const uint4*>(l1_blks[b].k) + c);
      } else {
        *reinterpret_cast<uint4*>(&s_K[r][c * 8]) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    __syncthreads();

    // Warp w owns 1 full superblock sbs[w] = 16 L1 blocks (2 halves of 8 blocks: lo & hi!)
    const int32_t my_sb    = sbs[warp];
    const int32_t w_r_lo   = warp * 16;
    const int32_t w_r_hi   = w_r_lo + 8;
    float best_e0 = -1.0e30f, best_o0 = -1.0e30f;
    float best_e1 = -1.0e30f, best_o1 = -1.0e30f;

    if (q_fits_once) {
      if (my_sb >= 0) {
        for (int32_t qt = 0; qt < q_len; ++qt) {
          float me, mo;
          warp_mma_max16_8blks<kStride>(s_Q[qt], &s_K[w_r_lo], lane, me, mo);
          best_e0 = fmaxf(best_e0, me);
          best_o0 = fmaxf(best_o0, mo);
          warp_mma_max16_8blks<kStride>(s_Q[qt], &s_K[w_r_hi], lane, me, mo);
          best_e1 = fmaxf(best_e1, me);
          best_o1 = fmaxf(best_o1, mo);
        }
      }
    } else {
      for (int32_t t0 = 0; t0 < q_len; t0 += 4) {
        const int32_t n_qt = min(4, q_len - t0);
        cta_load_q_fp16<4, kStride>(s_Q, q, q_off + t0, n_qt, h_kv, tid, 128);
        __syncthreads();
        if (my_sb >= 0) {
          for (int32_t qt = 0; qt < n_qt; ++qt) {
            float me, mo;
            warp_mma_max16_8blks<kStride>(s_Q[qt], &s_K[w_r_lo], lane, me, mo);
            best_e0 = fmaxf(best_e0, me);
            best_o0 = fmaxf(best_o0, mo);
            warp_mma_max16_8blks<kStride>(s_Q[qt], &s_K[w_r_hi], lane, me, mo);
            best_e1 = fmaxf(best_e1, me);
            best_o1 = fmaxf(best_o1, mo);
          }
        }
        __syncthreads();
      }
    }

    if (groupID == 0 && my_sb >= 0) {
      const int32_t b_base = my_sb << kQsaL2GroupShift;
      const int32_t b0 = b_base + tid4 * 2;
      const int32_t b1 = b0 + 1;
      const int32_t b2 = b0 + 8;
      const int32_t b3 = b0 + 9;
      auto emit = [&](int32_t b, float sc) {
        if (b >= mid_beg && b < mid_end && sc >= tau_seed) {
          const int32_t p = atomicAdd(d_cand_cnt + meta_idx, 1);
          if (p < cand_cap) {
            my_cand_scores[p] = sc;
            my_cand_blks[p]   = b;
          }
        }
      };
      emit(b0, best_e0);
      emit(b1, best_o0);
      emit(b2, best_e1);
      emit(b3, best_o1);
    }
    __syncthreads();
  }

  glimmer_attn::pdl_launch_dependents();
}

// Stage C2: Exact Streaming Bitonic Top-K Merge + Ascending Sort + Unified [Sink | Top-K | Recent]
// Grid: dim3(kHkv, num_seqs), Block: 256 (8 warps)
__global__ __launch_bounds__(256, 4)
void k_glimmer_qsa_select_blocks(
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    GlimmerQsaPolicy pol,
    int32_t cand_cap,
    const float* __restrict__ d_seed_scores,
    const int32_t* __restrict__ d_seed_blks,
    const int32_t* __restrict__ d_seed_cnt,
    const float* __restrict__ d_cand_scores,
    const int32_t* __restrict__ d_cand_blks,
    const int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_sel_blks,
    int32_t* __restrict__ d_n_sel) {
  const int32_t h_kv    = static_cast<int32_t>(blockIdx.x);
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.y);
  const int32_t tid     = threadIdx.x;  // 0..255

  glimmer_attn::pdl_wait_prior();

  const int32_t meta_idx = seq_idx * kHkv + h_kv;
  if (__ldg(d_n_sel + meta_idx) < 0) {
    glimmer_attn::pdl_launch_dependents();
    return;  // Dense fallback sentinel already set by Stage B!
  }

  int32_t slot, pos0, q_off, q_len;
  resolve_seq_params(d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
                     seq_idx, slot, pos0, q_off, q_len);
  if (slot < 0 || q_len <= 0) {
    if (tid == 0) d_n_sel[meta_idx] = -1;
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  int32_t seq_len, total_blks, sink_end, recent_beg, mid_beg, mid_end, top_k;
  compute_qsa_regions(pos0, q_len, pol, seq_len, total_blks,
                      sink_end, recent_beg, mid_beg, mid_end, top_k);
  // Q1: Shared dense fallback predicate ensures select never reads stale workspace!
  if (qsa_use_dense_fallback(seq_len, mid_end - mid_beg, top_k, pol)) {
    if (tid == 0) d_n_sel[meta_idx] = -1;
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  __shared__ float   s_top_val[kMaxTopKBlks];   // 2,048 B
  __shared__ int32_t s_top_idx[kMaxTopKBlks];   // 2,048 B
  __shared__ float   s_cand_val[kMaxTopKBlks];  // 2,048 B
  __shared__ int32_t s_cand_idx[kMaxTopKBlks];  // 2,048 B
  // Total static SMEM = 8,192 B (8 KiB -> 4+ CTAs/SM!)

  const int32_t seed_cnt = min(max(0, __ldg(d_seed_cnt + meta_idx)), top_k);
  const float*   my_seed_scores = d_seed_scores + static_cast<size_t>(meta_idx) * kMaxTopKBlks;
  const int32_t* my_seed_blks   = d_seed_blks   + static_cast<size_t>(meta_idx) * kMaxTopKBlks;

  // Q4: Enforce strict [mid_beg, mid_end) clipping on both seed and candidate blocks
  //     so boundary superblocks can NEVER double-count across [Sink | TopK | Recent]!
  for (int32_t i = tid; i < kMaxTopKBlks; i += 256) {
    if (i < seed_cnt) {
      const int32_t sb_id = __ldg(my_seed_blks + i);
      if (sb_id >= mid_beg && sb_id < mid_end) {
        s_top_val[i] = __ldg(my_seed_scores + i);
        s_top_idx[i] = sb_id;
      } else {
        s_top_val[i] = -FLT_MAX;
        s_top_idx[i] = -1;
      }
    } else {
      s_top_val[i] = -FLT_MAX;
      s_top_idx[i] = -1;
    }
  }
  __syncthreads();

  const int32_t n_cands = min(max(0, __ldg(d_cand_cnt + meta_idx)), cand_cap);
  const float*   my_cand_scores = d_cand_scores + static_cast<size_t>(meta_idx) * cand_cap;
  const int32_t* my_cand_blks   = d_cand_blks   + static_cast<size_t>(meta_idx) * cand_cap;

  if (n_cands > 0) {
    // Ensure initial s_top is sorted descending before streaming merge
    if (seed_cnt > 0) {
      bitonic_sort_smem_kv<kMaxTopKBlks, true>(s_top_val, s_top_idx, tid, 256);
    }
    for (int32_t base = 0; base < n_cands; base += kMaxTopKBlks) {
      for (int32_t i = tid; i < kMaxTopKBlks; i += 256) {
        const int32_t ci = base + i;
        if (ci < n_cands) {
          const int32_t cb_id = __ldg(my_cand_blks + ci);
          if (cb_id >= mid_beg && cb_id < mid_end) {
            s_cand_val[i] = __ldg(my_cand_scores + ci);
            s_cand_idx[i] = cb_id;
          } else {
            s_cand_val[i] = -FLT_MAX;
            s_cand_idx[i] = -1;
          }
        } else {
          s_cand_val[i] = -FLT_MAX;
          s_cand_idx[i] = -1;
        }
      }
      __syncthreads();

      // Sort incoming batch ascending so [i] opposes descending s_top[i]
      bitonic_sort_smem_kv<kMaxTopKBlks, false>(s_cand_val, s_cand_idx, tid, 256);

      for (int32_t i = tid; i < kMaxTopKBlks; i += 256) {
        if (qsa_better(s_cand_val[i], s_cand_idx[i], s_top_val[i], s_top_idx[i])) {
          s_top_val[i] = s_cand_val[i];
          s_top_idx[i] = s_cand_idx[i];
        }
      }
      __syncthreads();

      bitonic_sort_smem_kv<kMaxTopKBlks, true>(s_top_val, s_top_idx, tid, 256);
    }
  }

  // Sort the top_k winning middle block indices in ascending order for coalesced L2 locality!
  // Q4: Clip strictly to [mid_beg, mid_end) so zero blocks overlap [Sink | TopK | Recent]!
  for (int32_t i = tid; i < kMaxTopKBlks; i += 256) {
    const int32_t b = s_top_idx[i];
    if (i >= top_k || b < mid_beg || b >= mid_end) {
      s_top_idx[i] = INT_MAX;
    }
  }
  __syncthreads();

  bitonic_sort_smem_i32_asc<kMaxTopKBlks>(s_top_idx, tid, 256);

  // Count exact valid selected middle blocks (usually == top_k)
  __shared__ int32_t s_actual_k;
  if (tid == 0) {
    int32_t ak = top_k;
    while (ak > 0 && s_top_idx[ak - 1] == INT_MAX) --ak;
    s_actual_k = ak;
  }
  __syncthreads();

  const int32_t actual_k = s_actual_k;
  const int32_t n_recent = total_blks - recent_beg;
  const int32_t n_total  = sink_end + actual_k + n_recent;

  int32_t* dst = d_sel_blks + static_cast<size_t>(meta_idx) * kMaxAttendedBlks;
  for (int32_t i = tid; i < n_total; i += 256) {
    int32_t blk_val;
    if (i < sink_end) {
      blk_val = i;
    } else if (i < sink_end + actual_k) {
      blk_val = s_top_idx[i - sink_end];
    } else {
      blk_val = recent_beg + (i - sink_end - actual_k);
    }
    dst[i] = blk_val;
  }
  if (tid == 0) {
    d_n_sel[meta_idx] = n_total;
  }

  glimmer_attn::pdl_launch_dependents();
}

// =============================================================================
// 7. Sparse NVFP4-Unit FlashAttn+Gate Kernels (M=1, M=16 Tree/Linear, M=32..64 Ragged)
// =============================================================================

// 7A. Ultra-Fast M=1 & Batched B=1..32 Decode: Zero-Barrier 4-Warp Tensor Core Split-K!
// Direct FP16 MMA (100% bit-exact e2m1 * e4m3 decode!), 0B register spills,
// and bit-exact dense fallback when d_n_sel[b, h_kv] < 0!
__global__ __launch_bounds__(128, 2)
void k_glimmer_global_attn_qsa_nvfp4_m1(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ kv_base,
    size_t kv_slot_stride_bytes,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_pos,
    int32_t pos_host,
    const int32_t* __restrict__ d_sel_blks,
    const int32_t* __restrict__ d_n_sel,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t B,
    int32_t n_splits,
    float attn_scale,
    const float* __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  const int32_t sp   = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t b    = static_cast<int32_t>(blockIdx.z);
  if (b >= B) return;

  const int32_t tid     = threadIdx.x;  // 0..127
  const int32_t warp    = tid >> 5;     // 0..3
  const int32_t lane    = tid & 31;     // 0..31
  const int32_t groupID = lane >> 2;    // 0..7
  const int32_t tid4    = lane & 3;     // 0..3

  glimmer_attn::pdl_wait_prior();

  const int32_t q_pos = (d_slot_ids != nullptr)
                            ? d_pos[b]
                            : ((d_pos != nullptr) ? *d_pos : pos_host);
  const int32_t slot  = (d_slot_ids != nullptr) ? d_slot_ids[b] : 0;
  const int32_t win_hi = q_pos + 1;

  const int32_t meta_idx = b * kHkv + h_kv;
  const int32_t n_sel    = (d_n_sel != nullptr) ? __ldg(d_n_sel + meta_idx) : -1;
  const bool    is_dense = (n_sel < 0);
  const int32_t total_tiles = is_dense ? ((win_hi + 15) >> 4) : n_sel;

  const int32_t tiles_per_split = (total_tiles + n_splits - 1) / n_splits;
  const int32_t ti_beg = sp * tiles_per_split;
  const int32_t ti_end = min(total_tiles, ti_beg + tiles_per_split);

  if (ti_beg >= ti_end) {
    if (warp == 0 && tid4 == 0) {
      const int32_t h0 = h_kv * kGqaRatio + groupID;
      const int32_t h1 = h0 + 8;
      const int64_t idx0 = (static_cast<int64_t>(b) * kHq + h0) * n_splits + sp;
      const int64_t idx1 = (static_cast<int64_t>(b) * kHq + h1) * n_splits + sp;
      part_m[idx0] = -1.0e30f;
      part_l[idx0] = 0.0f;
      part_m[idx1] = -1.0e30f;
      part_l[idx1] = 0.0f;
    }
    glimmer_attn::pdl_launch_dependents();
    return;
  }

  static constexpr int32_t kStride = kHd + 8;  // 136
  __shared__ uint16_t s_Q[kGqaRatio][kStride];  // 4,352 B
  __shared__ union {
    struct {
      uint16_t K[4][16][kStride];               // 17,408 B
      uint16_t V[4][16][kStride];               // 17,408 B
    } kv;
    struct {
      float o[4][kGqaRatio][kHd];               // 32,768 B
      float m[4][kGqaRatio];                    //    256 B
      float l[4][kGqaRatio];                    //    256 B
    } red;
  } sm;  // Total static SMEM = 39,168 B (38.25 KiB -> 2 CTAs/SM!)

  // Collaboratively load Q[16, 128] once (BF16 -> FP16)
  const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(b) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
  for (int32_t iter = 0; iter < 2; ++iter) {
    const int32_t idx8 = tid + iter * 128;
    const int32_t g = idx8 >> 4;
    const int32_t c = idx8 & 15;
    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    __half2 qh[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      qh[k] = __float22half2_rn(__bfloat1622float2(qb[k]));
    }
    *reinterpret_cast<uint4*>(&s_Q[g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
  }
  __syncthreads();

  const uint8_t* slot_kv_bytes =
      reinterpret_cast<const uint8_t*>(kv_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes;
  const int32_t* my_sel = (d_sel_blks != nullptr)
                              ? (d_sel_blks + static_cast<size_t>(meta_idx) * kMaxAttendedBlks)
                              : nullptr;
  const float scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  // Zero-__syncthreads() sparse/dense KV tile loop!
  for (int32_t ti = ti_beg + warp; ti < ti_end; ti += 4) {
    const int32_t blk_idx = is_dense ? ti : __ldg(my_sel + ti);
    const int32_t k0      = blk_idx << 4;
    if (k0 >= win_hi) continue;

    glimmer_attn::warp_load_kv_tile16<false, true, kStride>(
        sm.kv.K[warp], sm.kv.V[warp], slot_kv_bytes, h_kv, k0, win_hi, lane);
    __syncwarp();

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll
    for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + tid4 * 2]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + tid4 * 2]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID    ][k_off + 8 + tid4 * 2]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[groupID + 8][k_off + 8 + tid4 * 2]);

      const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + tid4 * 2]);
      const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID    ][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

      const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + tid4 * 2]);
      const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&sm.kv.K[warp][groupID + 8][k_off + 8 + tid4 * 2]);
      glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
    }

    const int32_t kp0 = k0 + tid4 * 2;
    const int32_t kp1 = kp0 + 1;
    const int32_t kp4 = kp0 + 8;
    const int32_t kp5 = kp0 + 9;
    const bool v0 = (kp0 < win_hi);
    const bool v1 = (kp1 < win_hi);
    const bool v4 = (kp4 < win_hi);
    const bool v5 = (kp5 < win_hi);

    s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
    s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
    s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
    s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
    s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
    s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
    s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
    s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

    if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
        (prov_n_tags == 5 || prov_n_tags == 6)) {
      const int32_t h0_p = h_kv * kGqaRatio + groupID;
      const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
      const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
      const uint8_t* prov_row = (d_slot_ids != nullptr)
          ? (d_kv_prov + static_cast<size_t>(slot) * static_cast<size_t>(prov_max_ctx))
          : d_kv_prov;
      if (v0 && kp0 >= 0 && kp0 < prov_max_ctx) {
        const uint8_t tg = __ldg(prov_row + kp0);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s0 += __ldg(b0_p + tg) * kLog2E;
          s2 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v1 && kp1 >= 0 && kp1 < prov_max_ctx) {
        const uint8_t tg = __ldg(prov_row + kp1);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s1 += __ldg(b0_p + tg) * kLog2E;
          s3 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v4 && kp4 >= 0 && kp4 < prov_max_ctx) {
        const uint8_t tg = __ldg(prov_row + kp4);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s4 += __ldg(b0_p + tg) * kLog2E;
          s6 += __ldg(b1_p + tg) * kLog2E;
        }
      }
      if (v5 && kp5 >= 0 && kp5 < prov_max_ctx) {
        const uint8_t tg = __ldg(prov_row + kp5);
        if (tg < static_cast<uint8_t>(prov_n_tags)) {
          s5 += __ldg(b0_p + tg) * kLog2E;
          s7 += __ldg(b1_p + tg) * kLog2E;
        }
      }
    }

    float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

    float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

    const float m0_new = fmaxf(m0, mt0);
    const float m1_new = fmaxf(m1, mt1);
    const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
    const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

    const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
    const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
    const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
    const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;

    const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
    const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
    const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
    const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;

    float lt0 = (p0 + p1) + (p4 + p5);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
    lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);

    float lt1 = (p2 + p3) + (p6 + p7);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
    lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);

    l0 = l0 * al0 + lt0;
    l1 = l1 * al1 + lt1;
    m0 = m0_new;
    m1 = m1_new;

#pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j][0] *= al0; o[j][1] *= al0;
      o[j][2] *= al1; o[j][3] *= al1;
    }

    const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(p0, p1);
    const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(p2, p3);
    const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(p4, p5);
    const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(p6, p7);

#pragma unroll
    for (int32_t j = 0; j < 16; ++j) {
      uint32_t bv0, bv1;
      glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &sm.kv.V[warp][lane & 15][j * 8]);
      glimmer_attn::mma_m16n8k16<true>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
    }
    __syncwarp();
  }

  // Merge 4 warps' partials in SMEM -> 1 clean output per CTA!
  __syncthreads();
  if (tid4 == 0) {
    sm.red.m[warp][groupID]     = m0;
    sm.red.l[warp][groupID]     = l0;
    sm.red.m[warp][groupID + 8] = m1;
    sm.red.l[warp][groupID + 8] = l1;
  }
#pragma unroll
  for (int32_t j = 0; j < 16; ++j) {
    const int32_t d = j * 8 + tid4 * 2;
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID    ][d]) = make_float2(o[j][0], o[j][1]);
    *reinterpret_cast<float2*>(&sm.red.o[warp][groupID + 8][d]) = make_float2(o[j][2], o[j][3]);
  }
  __syncthreads();

  for (int32_t g = 0; g < kGqaRatio; ++g) {
    float ma = -1.0e30f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (sm.red.l[w][g] > 0.0f) ma = fmaxf(ma, sm.red.m[w][g]);
    }
    float la = 0.0f;
    float oa = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float lw = sm.red.l[w][g];
      if (lw > 0.0f) {
        const float fac = exp2f(sm.red.m[w][g] - ma);
        la += lw * fac;
        oa = fmaf(sm.red.o[w][g][tid], fac, oa);
      }
    }
    const int32_t h = h_kv * kGqaRatio + g;
    const int64_t idx = (static_cast<int64_t>(b) * kHq + h) * n_splits + sp;
    if (tid == 0) {
      part_m[idx] = ma;
      part_l[idx] = la;
    }
    part_o[idx * kHd + tid] = oa;
  }

  glimmer_attn::pdl_launch_dependents();
}

// 7B. Unified Sparse/Dense NVFP4-Unit Global Attention + Gate Kernel
// Supports:
//   - M=1 decode, M=16 linear verify, M=16 tree-16 verify (uint16_t tree_mask[16])
//   - M=32..64 single-slot verify AND ragged batched multi-slot verify (num_seqs = 1..32!)
//   - WARPS=8 (8 query tokens sharing each NVFP4Block16KV load -> 2x lower DRAM BW for M>=8!)
//   - WARPS=4 (25.5 KiB SMEM -> 3 CTAs/SM for small M=2..7 and ragged multi-slot!)
//   - Dynamic d_pos inside CUDA Graphs + per-sequence automatic dense fallback (d_n_sel < 0)!
//   - Direct FP16 MMA (100% bit-exact e2m1 * e4m3), 0B register spills!
template <bool SPLIT_K, int32_t WARPS = 4>
__global__ __launch_bounds__(WARPS * 32, 2)
void k_glimmer_global_attn_qsa_nvfp4(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    int32_t gate_stride,
    __nv_bfloat16* __restrict__ attn_out,
    const void* __restrict__ kv_base,
    size_t kv_slot_stride_bytes,
    const GlimmerQsaSeqDesc* __restrict__ d_seqs,
    int32_t num_seqs,
    const int32_t* __restrict__ d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t M_host,
    const uint16_t* __restrict__ d_tree_mask_single,
    const uint64_t* __restrict__ d_tree_mask_single_u64,
    const int32_t* __restrict__ d_sel_blks,
    const int32_t* __restrict__ d_n_sel,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int32_t n_splits,
    float attn_scale,
    const float* __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t* __restrict__ d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  static_assert(WARPS == 4 || WARPS == 8, "WARPS must be 4 or 8");
  const int32_t sp        = SPLIT_K ? static_cast<int32_t>(blockIdx.x) : 0;
  const int32_t h_kv      = static_cast<int32_t>(blockIdx.y);
  const int32_t qt_global = SPLIT_K ? static_cast<int32_t>(blockIdx.z) : static_cast<int32_t>(blockIdx.x);

  const int32_t tid     = threadIdx.x;  // 0..127 (WARPS=4) or 0..255 (WARPS=8)
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;
  const int32_t groupID = lane >> 2;
  const int32_t tid4    = lane & 3;

  glimmer_attn::pdl_wait_prior();

  // Resolve (seq_idx, slot, pos0, q_off, q_len, local_t0, has_tree)
  int32_t seq_idx  = 0;
  int32_t slot     = slot_host;
  int32_t pos0     = 0;
  int32_t q_off    = 0;
  int32_t q_len    = M_host;
  int32_t local_t0 = qt_global * WARPS;
  bool    has_tree = (d_tree_mask_single != nullptr || d_tree_mask_single_u64 != nullptr);

  if (d_seqs != nullptr) {
    int32_t found = -1;
    for (int32_t s = 0; s < num_seqs; ++s) {
      const int32_t qto = d_seqs[s].q_tile_offset;
      const int32_t qtc = (d_seqs[s].q_len + WARPS - 1) / WARPS;
      if (qt_global >= qto && qt_global < qto + qtc) {
        found = s;
        break;
      }
    }
    if (found < 0) {
      glimmer_attn::pdl_launch_dependents();
      return;
    }
    seq_idx  = found;
    const GlimmerQsaSeqDesc& sd = d_seqs[seq_idx];
    slot     = sd.slot_id;
    pos0     = (d_pos0 != nullptr) ? d_pos0[seq_idx] : sd.pos0;
    q_off    = sd.q_offset;
    q_len    = sd.q_len;
    local_t0 = (qt_global - sd.q_tile_offset) * WARPS;
    has_tree = (sd.has_tree_mask != 0);
  } else {
    pos0 = (d_pos0 != nullptr) ? *d_pos0 : pos0_host;
  }

  const int32_t local_t = local_t0 + warp;
  const bool    active  = (local_t < q_len);
  const int32_t tok     = q_off + local_t;

  const int32_t win_hi   = pos0 + q_len;
  const int32_t meta_idx = seq_idx * kHkv + h_kv;
  const int32_t n_sel    = (d_n_sel != nullptr) ? __ldg(d_n_sel + meta_idx) : -1;
  const bool    is_dense = (n_sel < 0);
  const int32_t total_tiles = is_dense ? ((win_hi + 15) >> 4) : n_sel;

  int32_t ti_beg = 0;
  int32_t ti_end = total_tiles;
  if constexpr (SPLIT_K) {
    const int32_t tiles_per_split = (total_tiles + n_splits - 1) / n_splits;
    ti_beg = sp * tiles_per_split;
    ti_end = min(total_tiles, ti_beg + tiles_per_split);
    if (ti_beg >= ti_end) {
      if (active && tid4 == 0) {
        const int32_t h0 = h_kv * kGqaRatio + groupID;
        const int32_t h1 = h0 + 8;
        const int64_t idx0 = (static_cast<int64_t>(tok) * kHq + h0) * n_splits + sp;
        const int64_t idx1 = (static_cast<int64_t>(tok) * kHq + h1) * n_splits + sp;
        part_m[idx0] = -1.0e30f;
        part_l[idx0] = 0.0f;
        part_m[idx1] = -1.0e30f;
        part_l[idx1] = 0.0f;
      }
      glimmer_attn::pdl_launch_dependents();
      return;
    }
  }

  static constexpr int32_t kStride = kHd + 8;  // 136
  __shared__ uint16_t s_Q[WARPS][kGqaRatio][kStride];  // 17.4 KiB (W=4) / 34.8 KiB (W=8)
  __shared__ uint16_t s_K[16][kStride];                //  4.35 KiB
  __shared__ uint16_t s_V[16][kStride];                //  4.35 KiB
  __shared__ uint64_t s_tree_mask[WARPS];              //   32..64 B (keeps 64-bit mask out of MMA regs!)
  // Total static SMEM = 26.1 KiB (W=4 -> 3 CTAs/SM) / 43.5 KiB (W=8 -> 2 CTAs/SM, 2x less KV BW!)

  if (active) {
    const __nv_bfloat16* q_tok = q + (static_cast<int64_t>(tok) * kHq + h_kv * kGqaRatio) * kHd;
#pragma unroll
    for (int32_t iter = 0; iter < 8; ++iter) {
      const int32_t idx8 = lane + iter * 32;
      const int32_t g = idx8 >> 4;
      const int32_t c = idx8 & 15;
      const uint4 qv = __ldg(reinterpret_cast<const uint4*>(q_tok + g * kHd + c * 8));
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
      __half2 qh[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        qh[k] = glimmer_attn::bf16x2_to_f16x2_clamped(qb[k]);
      }
      *reinterpret_cast<uint4*>(&s_Q[warp][g][c * 8]) = *reinterpret_cast<const uint4*>(qh);
    }
  }
  __syncthreads();

  const uint8_t* slot_kv_bytes =
      reinterpret_cast<const uint8_t*>(kv_base) + static_cast<size_t>(slot) * kv_slot_stride_bytes;
  const int32_t* my_sel = (d_sel_blks != nullptr)
                              ? (d_sel_blks + static_cast<size_t>(meta_idx) * kMaxAttendedBlks)
                              : nullptr;

  const int32_t q_pos = pos0 + local_t;
  if (lane == 0) {
    uint64_t tm = ~0ULL;
    if (has_tree && active) {
      if (d_seqs != nullptr) {
        tm = (local_t < 64) ? d_seqs[seq_idx].tree_mask[local_t] : 0ULL;
      } else if (d_tree_mask_single_u64 != nullptr) {
        tm = (local_t < 64) ? __ldg(d_tree_mask_single_u64 + local_t) : 0ULL;
      } else if (d_tree_mask_single != nullptr) {
        tm = (local_t < 16) ? static_cast<uint64_t>(__ldg(d_tree_mask_single + local_t)) : 0ULL;
      }
      tm = glimmer_mixed::sanitize_tree_mask_row(tm, local_t, q_len);
    }
    s_tree_mask[warp] = tm;
  }
  __syncwarp();
  const float scale_log2e = attn_scale * kLog2E;

  float m0 = -1.0e30f, l0 = 0.0f;
  float m1 = -1.0e30f, l1 = 0.0f;
  float o[16][4];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    o[j][0] = 0.0f; o[j][1] = 0.0f; o[j][2] = 0.0f; o[j][3] = 0.0f;
  }

  for (int32_t ti = ti_beg; ti < ti_end; ++ti) {
    const int32_t blk_idx = is_dense ? ti : __ldg(my_sel + ti);
    const int32_t k0      = blk_idx << 4;
    if (k0 >= win_hi) continue;

    if constexpr (WARPS == 8) {
      // 256 threads collaboratively load 16-token NVFP4 HeadTile (128 K + 128 V, 16 elems/thr!)
      const int32_t is_v = tid >> 7;
      const int32_t loc  = tid & 127;
      const int32_t r    = loc >> 3;  // 0..15
      const int32_t blk  = loc & 7;   // 0..7 (16 elems)
      const int32_t kp   = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk * 16);
      if (kp < win_hi) {
        const auto& ht = reinterpret_cast<const NVFP4Block16KV*>(slot_kv_bytes)[blk_idx].head[h_kv];
        const uint2 q64 = __ldg(
            reinterpret_cast<const uint2*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk);
        const uint8_t sc8 = __ldg((is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk);
        const __half2 sc_h2 = glimmer_attn::ue4m3_broadcast_half2(sc8);
        __half2 dh[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(q64, sc_h2, dh);
        dst4[0] = *reinterpret_cast<const uint4*>(&dh[0]);
        dst4[1] = *reinterpret_cast<const uint4*>(&dh[4]);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z;
      }
    } else {
      // 128 threads collaboratively load & dequantize 16-token NVFP4 HeadTile (64 K + 64 V, 32 elems/thr!)
      const int32_t is_v     = tid >> 6;
      const int32_t loc      = tid & 63;
      const int32_t r        = loc >> 2;  // 0..15
      const int32_t blk_pair = loc & 3;   // 0..3
      const int32_t kp       = k0 + r;
      uint4* dst4 = reinterpret_cast<uint4*>((is_v ? s_V[r] : s_K[r]) + blk_pair * 32);
      if (kp < win_hi) {
        const auto& ht = reinterpret_cast<const NVFP4Block16KV*>(slot_kv_bytes)[blk_idx].head[h_kv];
        const uint4 q128 = __ldg(
            reinterpret_cast<const uint4*>(is_v ? ht.v_q[r] : ht.k_q[r]) + blk_pair);
        const uint16_t sc16 = __ldg(
            reinterpret_cast<const uint16_t*>(is_v ? ht.v_sc[r] : ht.k_sc[r]) + blk_pair);
        const __half2 sc_pair = glimmer_attn::ue4m3x2_to_half2(sc16);
        __half2 d_lo[8], d_hi[8];
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.x, q128.y), __low2half2(sc_pair), d_lo);
        glimmer_attn::dequant_block16_nvfp4_to_half2(make_uint2(q128.z, q128.w), __high2half2(sc_pair), d_hi);
        dst4[0] = *reinterpret_cast<const uint4*>(&d_lo[0]);
        dst4[1] = *reinterpret_cast<const uint4*>(&d_lo[4]);
        dst4[2] = *reinterpret_cast<const uint4*>(&d_hi[0]);
        dst4[3] = *reinterpret_cast<const uint4*>(&d_hi[4]);
      } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
      }
    }
    __syncthreads();

    const bool warp_can_attend = active && (has_tree ? (k0 < win_hi) : (k0 <= q_pos));
    if (warp_can_attend) {
      float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
      float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

#pragma unroll
      for (int32_t k_off = 0; k_off < kHd; k_off += 16) {
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + tid4 * 2]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + tid4 * 2]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID    ][k_off + 8 + tid4 * 2]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][groupID + 8][k_off + 8 + tid4 * 2]);

        const uint32_t b0_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + tid4 * 2]);
        const uint32_t b1_lo = *reinterpret_cast<const uint32_t*>(&s_K[groupID    ][k_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<true>(s0, s1, s2, s3, a0, a1, a2, a3, b0_lo, b1_lo);

        const uint32_t b0_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + tid4 * 2]);
        const uint32_t b1_hi = *reinterpret_cast<const uint32_t*>(&s_K[groupID + 8][k_off + 8 + tid4 * 2]);
        glimmer_attn::mma_m16n8k16<true>(s4, s5, s6, s7, a0, a1, a2, a3, b0_hi, b1_hi);
      }

      const uint64_t my_tree_mask = (has_tree && (k0 + 16 > pos0)) ? s_tree_mask[warp] : ~0ULL;
      auto key_valid = [&](int32_t kpos) -> bool {
        if (kpos >= win_hi) return false;
        if (!has_tree) return (kpos <= q_pos);
        if (kpos < pos0) return true;
        const int32_t rel = kpos - pos0;
        return (rel >= 0 && rel < 64 && rel < q_len) && (((my_tree_mask >> rel) & 1ULL) != 0ULL);
      };

      const int32_t kp0 = k0 + tid4 * 2;
      const int32_t kp1 = kp0 + 1;
      const int32_t kp4 = kp0 + 8;
      const int32_t kp5 = kp0 + 9;
      const bool v0 = key_valid(kp0);
      const bool v1 = key_valid(kp1);
      const bool v4 = key_valid(kp4);
      const bool v5 = key_valid(kp5);

      s0 = v0 ? (s0 * scale_log2e) : -1.0e30f;
      s1 = v1 ? (s1 * scale_log2e) : -1.0e30f;
      s2 = v0 ? (s2 * scale_log2e) : -1.0e30f;
      s3 = v1 ? (s3 * scale_log2e) : -1.0e30f;
      s4 = v4 ? (s4 * scale_log2e) : -1.0e30f;
      s5 = v5 ? (s5 * scale_log2e) : -1.0e30f;
      s6 = v4 ? (s6 * scale_log2e) : -1.0e30f;
      s7 = v5 ? (s7 * scale_log2e) : -1.0e30f;

      if (d_prov_layer_bias != nullptr && d_kv_prov != nullptr &&
          (prov_n_tags == 5 || prov_n_tags == 6)) {
        const int32_t h0_p = h_kv * kGqaRatio + groupID;
        const float* b0_p = d_prov_layer_bias + static_cast<int64_t>(h0_p) * prov_n_tags;
        const float* b1_p = d_prov_layer_bias + static_cast<int64_t>(h0_p + 8) * prov_n_tags;
        const uint8_t* prov_row = (d_seqs != nullptr)
            ? (d_kv_prov + static_cast<size_t>(slot) * static_cast<size_t>(prov_max_ctx))
            : d_kv_prov;
        if (v0 && kp0 >= 0 && kp0 < prov_max_ctx) {
          const uint8_t tg = __ldg(prov_row + kp0);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s0 += __ldg(b0_p + tg) * kLog2E;
            s2 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v1 && kp1 >= 0 && kp1 < prov_max_ctx) {
          const uint8_t tg = __ldg(prov_row + kp1);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s1 += __ldg(b0_p + tg) * kLog2E;
            s3 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v4 && kp4 >= 0 && kp4 < prov_max_ctx) {
          const uint8_t tg = __ldg(prov_row + kp4);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s4 += __ldg(b0_p + tg) * kLog2E;
            s6 += __ldg(b1_p + tg) * kLog2E;
          }
        }
        if (v5 && kp5 >= 0 && kp5 < prov_max_ctx) {
          const uint8_t tg = __ldg(prov_row + kp5);
          if (tg < static_cast<uint8_t>(prov_n_tags)) {
            s5 += __ldg(b0_p + tg) * kLog2E;
            s7 += __ldg(b1_p + tg) * kLog2E;
          }
        }
      }

      float mt0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 1));
      mt0 = fmaxf(mt0, __shfl_xor_sync(0xFFFFFFFFu, mt0, 2));

      float mt1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 1));
      mt1 = fmaxf(mt1, __shfl_xor_sync(0xFFFFFFFFu, mt1, 2));

      const float m0_new = fmaxf(m0, mt0);
      const float m1_new = fmaxf(m1, mt1);
      const float al0 = (l0 > 0.0f) ? exp2f(m0 - m0_new) : 0.0f;
      const float al1 = (l1 > 0.0f) ? exp2f(m1 - m1_new) : 0.0f;

      const float p0 = v0 ? exp2f(s0 - m0_new) : 0.0f;
      const float p1 = v1 ? exp2f(s1 - m0_new) : 0.0f;
      const float p4 = v4 ? exp2f(s4 - m0_new) : 0.0f;
      const float p5 = v5 ? exp2f(s5 - m0_new) : 0.0f;

      const float p2 = v0 ? exp2f(s2 - m1_new) : 0.0f;
      const float p3 = v1 ? exp2f(s3 - m1_new) : 0.0f;
      const float p6 = v4 ? exp2f(s6 - m1_new) : 0.0f;
      const float p7 = v5 ? exp2f(s7 - m1_new) : 0.0f;

      float lt0 = (p0 + p1) + (p4 + p5);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
      lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);

      float lt1 = (p2 + p3) + (p6 + p7);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
      lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);

      l0 = l0 * al0 + lt0;
      l1 = l1 * al1 + lt1;
      m0 = m0_new;
      m1 = m1_new;

#pragma unroll
      for (int j = 0; j < 16; ++j) {
        o[j][0] *= al0; o[j][1] *= al0;
        o[j][2] *= al1; o[j][3] *= al1;
      }

      const uint32_t pa0 = glimmer_attn::pack_16x2_u32<true>(p0, p1);
      const uint32_t pa1 = glimmer_attn::pack_16x2_u32<true>(p2, p3);
      const uint32_t pa2 = glimmer_attn::pack_16x2_u32<true>(p4, p5);
      const uint32_t pa3 = glimmer_attn::pack_16x2_u32<true>(p6, p7);

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        uint32_t bv0, bv1;
        glimmer_attn::ldmatrix_x2_trans(bv0, bv1, &s_V[lane & 15][j * 8]);
        glimmer_attn::mma_m16n8k16<true>(o[j][0], o[j][1], o[j][2], o[j][3], pa0, pa1, pa2, pa3, bv0, bv1);
      }
    }
    __syncthreads();
  }

  if (active) {
    const int32_t h0 = h_kv * kGqaRatio + groupID;
    const int32_t h1 = h0 + 8;
    if constexpr (SPLIT_K) {
      const int64_t idx0 = (static_cast<int64_t>(tok) * kHq + h0) * n_splits + sp;
      const int64_t idx1 = (static_cast<int64_t>(tok) * kHq + h1) * n_splits + sp;
      if (tid4 == 0) {
        part_m[idx0] = m0;
        part_l[idx0] = l0;
        part_m[idx1] = m1;
        part_l[idx1] = l1;
      }
      float* dst0 = part_o + idx0 * kHd;
      float* dst1 = part_o + idx1 * kHd;
#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(dst0 + d) = make_float2(o[j][0], o[j][1]);
        *reinterpret_cast<float2*>(dst1 + d) = make_float2(o[j][2], o[j][3]);
      }
    } else {
      const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
      const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
      const __nv_bfloat16* g_row0 = gate + static_cast<int64_t>(tok) * gate_stride + h0 * kHd;
      const __nv_bfloat16* g_row1 = gate + static_cast<int64_t>(tok) * gate_stride + h1 * kHd;
      __nv_bfloat16* out_row0 = attn_out + (static_cast<int64_t>(tok) * kHq + h0) * kHd;
      __nv_bfloat16* out_row1 = attn_out + (static_cast<int64_t>(tok) * kHq + h1) * kHd;

#pragma unroll
      for (int32_t j = 0; j < 16; ++j) {
        const int32_t d = j * 8 + tid4 * 2;
        const float2 g0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row0 + d));
        const float2 g1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(g_row1 + d));
        const float y0x = (o[j][0] * inv_l0) * glimmer_attn::fast_sigmoid(g0.x);
        const float y0y = (o[j][1] * inv_l0) * glimmer_attn::fast_sigmoid(g0.y);
        const float y1x = (o[j][2] * inv_l1) * glimmer_attn::fast_sigmoid(g1.x);
        const float y1y = (o[j][3] * inv_l1) * glimmer_attn::fast_sigmoid(g1.y);
        *reinterpret_cast<__nv_bfloat162*>(out_row0 + d) = __floats2bfloat162_rn(y0x, y0y);
        *reinterpret_cast<__nv_bfloat162*>(out_row1 + d) = __floats2bfloat162_rn(y1x, y1y);
      }
    }
  }

  glimmer_attn::pdl_launch_dependents();
}

// =============================================================================
// 8. Clean Drop-In Host Dispatchers for strata_glimmer_flash.cu
// =============================================================================

// 8.1 Incremental O(1) update for ONE Global layer (call right after launch_fused_qknorm_rope_kvstore!)
static inline void launch_glimmer_qsa_update_layer(
    const GlimmerHybridKVCache& kv,
    GlimmerQsaCache& qsa,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    cudaStream_t stream = nullptr) {
  if (!qsa.ready || !glimmer_attn::is_global_layer(layer_id) || M <= 0) return;
  const int32_t g_idx = qsa.map_global_idx(layer_id);
  const int32_t max_l1_touched = ((M + kQsaBlkSize - 2) >> kQsaBlkShift) + 1;
  const int32_t max_l2_touched = ((M + kQsaSbTokens - 2) >> kQsaSbShift) + 1;
  const bool is_nvfp4 = (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);

  if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<true>,
        dim3(max_l1_touched, kHkv, 1), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, g_idx, qsa.max_blks);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<false>,
        dim3(max_l1_touched, kHkv, 1), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, g_idx, qsa.max_blks);
  }

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_update_l2,
      dim3(max_l2_touched, kHkv, 1), dim3(128), 0, stream,
      qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      qsa.l2_base_bytes(), qsa.l2_slot_bytes, qsa.l2_mu_head_bytes,
      qsa.l2_meta_slot_off, qsa.l2_meta_head_bytes,
      static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, g_idx, qsa.max_sbs);
}

// 8.2 Incremental O(1) update across ALL 13 Global layers in 2 launches (e.g. post-tree-compact!)
static inline void launch_glimmer_qsa_update_all_layers(
    const GlimmerHybridKVCache& kv,
    GlimmerQsaCache& qsa,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    cudaStream_t stream = nullptr) {
  if (!qsa.ready || M <= 0) return;
  const int32_t n_gl = qsa.cfg.num_global_layers;
  const int32_t max_l1_touched = ((M + kQsaBlkSize - 2) >> kQsaBlkShift) + 1;
  const int32_t max_l2_touched = ((M + kQsaSbTokens - 2) >> kQsaSbShift) + 1;
  const bool is_nvfp4 = (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);

  if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<true>,
        dim3(max_l1_touched, kHkv, n_gl), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, 0, qsa.max_blks);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<false>,
        dim3(max_l1_touched, kHkv, n_gl), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, 0, qsa.max_blks);
  }

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_update_l2,
      dim3(max_l2_touched, kHkv, n_gl), dim3(128), 0, stream,
      qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      qsa.l2_base_bytes(), qsa.l2_slot_bytes, qsa.l2_mu_head_bytes,
      qsa.l2_meta_slot_off, qsa.l2_meta_head_bytes,
      static_cast<const int32_t*>(nullptr), d_pos0, pos0_host, M, slot_id, 0, qsa.max_sbs);
}

// 8.3 Incremental O(1) batched decode update for ONE Global layer (B slots with d_slot_ids, d_pos_ids)
static inline void launch_glimmer_qsa_update_batched(
    const GlimmerHybridKVCache& kv,
    GlimmerQsaCache& qsa,
    int32_t layer_id,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    int32_t B,
    cudaStream_t stream = nullptr) {
  if (!qsa.ready || !glimmer_attn::is_global_layer(layer_id) || B <= 0) return;
  const int32_t g_idx = qsa.map_global_idx(layer_id);
  const bool is_nvfp4 = (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);

  if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<true>,
        dim3(B, kHkv, 1), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        d_slot_ids, d_pos_ids, 0, B, 0, g_idx, qsa.max_blks);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_update_blk_k<false>,
        dim3(B, kHkv, 1), dim3(64), 0, stream,
        kv.global_base_bytes(), kv.global_slot_stride_bytes(), kv.global_layer_bytes,
        qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        d_slot_ids, d_pos_ids, 0, B, 0, g_idx, qsa.max_blks);
  }

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_update_l2,
      dim3(B, kHkv, 1), dim3(128), 0, stream,
      qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      qsa.l2_base_bytes(), qsa.l2_slot_bytes, qsa.l2_mu_head_bytes,
      qsa.l2_meta_slot_off, qsa.l2_meta_head_bytes,
      d_slot_ids, d_pos_ids, 0, B, 0, g_idx, qsa.max_sbs);
}

// 8.4 Full-slot rebuild across ALL 13 Global layers (call after glimmer_host_prefix_load / GLMRKV01!)
static inline bool launch_glimmer_qsa_rebuild_slot(
    const GlimmerHybridKVCache& kv,
    GlimmerQsaCache& qsa,
    int32_t slot_id,
    int32_t seq_len,
    cudaStream_t stream = nullptr) {
  if (!qsa.ready || !kv.ready || slot_id < 0 || slot_id >= qsa.cfg.max_slots || seq_len < 0) {
    return false;
  }
  if (seq_len == 0) return true;
  if (!qsa.ensure_slot_capacity(slot_id, seq_len, stream)) return false;

  const int32_t n_gl   = qsa.cfg.num_global_layers;
  const int32_t n_blks = (seq_len + kQsaBlkSize - 1) >> kQsaBlkShift;
  const int32_t n_sbs  = (n_blks + kQsaL2GroupBlks - 1) >> kQsaL2GroupShift;
  const bool is_nvfp4  = (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);

  const uint8_t* kv_slot_base =
      kv.global_base_bytes() + static_cast<size_t>(slot_id) * kv.global_slot_stride_bytes();
  uint8_t* blk_k_slot_base =
      qsa.blk_k_base_bytes() + static_cast<size_t>(slot_id) * qsa.blk_k_slot_bytes;
  uint8_t* l2_slot_base =
      qsa.l2_base_bytes() + static_cast<size_t>(slot_id) * qsa.l2_slot_bytes;

  if (is_nvfp4) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_rebuild_slot<true>,
        dim3(n_blks, kHkv, n_gl), dim3(64), 0, stream,
        kv_slot_base, kv.global_layer_bytes,
        blk_k_slot_base, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        seq_len, n_blks);
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_qsa_rebuild_slot<false>,
        dim3(n_blks, kHkv, n_gl), dim3(64), 0, stream,
        kv_slot_base, kv.global_layer_bytes,
        blk_k_slot_base, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
        seq_len, n_blks);
  }

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_rebuild_l2_slot,
      dim3(n_sbs, kHkv, n_gl), dim3(128), 0, stream,
      blk_k_slot_base, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      l2_slot_base, qsa.l2_mu_head_bytes, qsa.l2_meta_slot_off, qsa.l2_meta_head_bytes,
      n_blks, n_sbs);
  return true;
}

// 8.5 Graphed Hierarchical Top-K Block Selector Dispatcher (single-slot, batched, or ragged!)
static inline void launch_glimmer_qsa_select_blocks(
    const __nv_bfloat16* q,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    int32_t num_seqs,
    const GlimmerQsaSeqDesc* d_seqs,
    const int32_t* d_slot_ids,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t slot_host,
    int32_t q_len_host,
    const GlimmerQsaPolicy& pol = GlimmerQsaPolicy{},
    cudaStream_t stream = nullptr) {
  if (!qsa.ready || num_seqs <= 0 || num_seqs > ws.max_seqs) return;
  const int32_t g_idx = qsa.map_global_idx(layer_id);

  // Target 1x..2x SMs across active GPU (48..96 CTAs on GB10; up to 128 CTAs on RTX 5090)
  const int32_t sms = glimmer_hw::glimmer_device_profile().effective_sms();
  const int32_t n_l2_splits = std::max<int32_t>(1, std::min<int32_t>(kMaxSplits, sms / (num_seqs * kHkv)));
  const int32_t n_l1_splits = std::max<int32_t>(1, std::min<int32_t>(kMaxSplits, (sms * 2) / (num_seqs * kHkv)));

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_l2_score,
      dim3(n_l2_splits, kHkv, num_seqs), dim3(128), 0, stream,
      q, qsa.l2_base_bytes(), qsa.l2_slot_bytes, qsa.l2_mu_head_bytes,
      qsa.l2_meta_slot_off, qsa.l2_meta_head_bytes, g_idx,
      d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
      pol, ws.max_sbs, ws.d_sb_lb, ws.d_sb_ub);

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_l2_seed_filter,
      dim3(kHkv, num_seqs), dim3(256), 0, stream,
      q, qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      g_idx, d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
      pol, ws.max_sbs, ws.d_sb_lb, ws.d_sb_ub,
      ws.d_verify_sbs, ws.d_n_verify_sbs, ws.d_tau_seed,
      ws.d_seed_scores, ws.d_seed_blks, ws.d_seed_cnt, ws.d_cand_cnt, ws.d_n_sel);

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_l1_score_splits,
      dim3(n_l1_splits, kHkv, num_seqs), dim3(128), 0, stream,
      q, qsa.blk_k_base_bytes(), qsa.blk_k_slot_bytes, qsa.blk_k_layer_bytes, qsa.blk_k_head_bytes,
      g_idx, d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
      pol, ws.max_sbs, ws.cand_cap,
      ws.d_verify_sbs, ws.d_n_verify_sbs, ws.d_tau_seed,
      ws.d_cand_scores, ws.d_cand_blks, ws.d_cand_cnt);

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_qsa_select_blocks,
      dim3(kHkv, num_seqs), dim3(256), 0, stream,
      d_seqs, d_slot_ids, d_pos0, pos0_host, slot_host, q_len_host,
      pol, ws.cand_cap,
      ws.d_seed_scores, ws.d_seed_blks, ws.d_seed_cnt,
      ws.d_cand_scores, ws.d_cand_blks, ws.d_cand_cnt,
      ws.d_sel_blks, ws.d_n_sel);
}

static inline int32_t choose_qsa_n_splits(int32_t total_q_tiles, int32_t M_total, int32_t max_M_splitk, int32_t override_splits) {
  if (M_total > max_M_splitk) return 1;
  if (override_splits > 0) return std::min<int32_t>(override_splits, kMaxSplits);
  const int32_t sms = glimmer_hw::glimmer_device_profile().effective_sms();
  if (M_total == 1) return std::min<int32_t>(kMaxSplits, std::max<int32_t>(1, sms / kHkv));
  const int32_t base_ctas = kHkv * std::max<int32_t>(1, total_q_tiles);
  if (base_ctas >= sms) return 1;
  return std::min<int32_t>(kMaxSplits, std::max<int32_t>(1, sms / base_ctas));
}

// 8.6 Single-Slot Drop-In Dispatcher: M=1 Decode, M=2..16 Linear/Tree-16 Verify, M=32..64 Verify!
// 100% CUDA Graph safe with dynamic d_pos0 + automatic dense fallback when seq_len < qsa_threshold!
static inline void launch_glimmer_global_attn_qsa_gated_impl(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const GlimmerQsaPolicy& pol,
    const uint16_t* d_tree_mask_u16,
    const uint64_t* d_tree_mask_u64,
    float attn_scale,
    int32_t n_splits_override,
    cudaStream_t stream,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  if (M <= 0 || !glimmer_attn::is_global_layer(layer_id)) return;
  // P0 #3: Hard-reject legacy uint16_t tree masks with M > 16 (callers must pass uint64_t* for Tree-32/64!)
  if (d_tree_mask_u16 != nullptr && d_tree_mask_u64 == nullptr && M > 16) {
    std::fprintf(stderr, "[GLIMMER-QSA] ERROR: uint16_t tree mask cannot represent M=%d > 16; use uint64_t*!\n", M);
    return;
  }

  // 1. Run graphed hierarchical L2->L1 Top-K block selector (auto sets n_sel = -1 if < qsa_threshold)
  launch_glimmer_qsa_select_blocks(
      q, qsa, ws, layer_id, /*num_seqs=*/1,
      static_cast<const GlimmerQsaSeqDesc*>(nullptr),
      static_cast<const int32_t*>(nullptr),
      d_pos0, pos0_host, slot_id, M, pol, stream);

  const void* kv_ptr = static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id));

  // 2. Sparse/Dense NVFP4 Tensor Core Attention + Fused Sigmoid Output Gate
  if (M == 1 && d_tree_mask_u16 == nullptr && d_tree_mask_u64 == nullptr) {
    const int32_t ns = choose_qsa_n_splits(1, 1, ws.max_M_splitk, n_splits_override);
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_global_attn_qsa_nvfp4_m1,
        dim3(ns, kHkv, 1), dim3(128), 0, stream,
        q, kv_ptr, size_t(0),
        static_cast<const int32_t*>(nullptr), d_pos0, pos0_host,
        ws.d_sel_blks, ws.d_n_sel,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, 1, ns, attn_scale,
        d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    glimmer_attn::launch_kernel_pdl(
        glimmer_attn::k_glimmer_attn_reduce_gate,
        dim3(1, kHq), dim3(kHd), 0, stream,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
        1, ns,
        static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
        static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
        d_pos0, pos0_host, static_cast<__half*>(nullptr));
  } else if (M >= 8) {
    // WARPS=8 (256 threads): 8 query tokens share every NVFP4Block16KV load -> 2x lower DRAM BW!
    const int32_t q_tiles = (M + 7) >> 3;
    const int32_t ns = choose_qsa_n_splits(q_tiles, M, ws.max_M_splitk, n_splits_override);
    if (ns > 1) {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_global_attn_qsa_nvfp4<true, 8>,
          dim3(ns, kHkv, q_tiles), dim3(256), 0, stream,
          q, gate, gate_stride, attn_out,
          kv_ptr, size_t(0),
          static_cast<const GlimmerQsaSeqDesc*>(nullptr), 1,
          d_pos0, pos0_host, 0, M, d_tree_mask_u16, d_tree_mask_u64,
          ws.d_sel_blks, ws.d_n_sel,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      glimmer_attn::launch_kernel_pdl(
          glimmer_attn::k_glimmer_attn_reduce_gate,
          dim3(M, kHq), dim3(kHd), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          M, ns,
          static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, static_cast<__half*>(nullptr));
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_global_attn_qsa_nvfp4<false, 8>,
          dim3(q_tiles, kHkv, 1), dim3(256), 0, stream,
          q, gate, gate_stride, attn_out,
          kv_ptr, size_t(0),
          static_cast<const GlimmerQsaSeqDesc*>(nullptr), 1,
          d_pos0, pos0_host, 0, M, d_tree_mask_u16, d_tree_mask_u64,
          ws.d_sel_blks, ws.d_n_sel,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          1, attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
  } else {
    const int32_t q_tiles = (M + 3) >> 2;
    const int32_t ns = choose_qsa_n_splits(q_tiles, M, ws.max_M_splitk, n_splits_override);
    if (ns > 1) {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_global_attn_qsa_nvfp4<true, 4>,
          dim3(ns, kHkv, q_tiles), dim3(128), 0, stream,
          q, gate, gate_stride, attn_out,
          kv_ptr, size_t(0),
          static_cast<const GlimmerQsaSeqDesc*>(nullptr), 1,
          d_pos0, pos0_host, 0, M, d_tree_mask_u16, d_tree_mask_u64,
          ws.d_sel_blks, ws.d_n_sel,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
      glimmer_attn::launch_kernel_pdl(
          glimmer_attn::k_glimmer_attn_reduce_gate,
          dim3(M, kHq), dim3(kHd), 0, stream,
          ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
          M, ns,
          static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
          d_pos0, pos0_host, static_cast<__half*>(nullptr));
    } else {
      glimmer_attn::launch_kernel_pdl(
          k_glimmer_global_attn_qsa_nvfp4<false, 4>,
          dim3(q_tiles, kHkv, 1), dim3(128), 0, stream,
          q, gate, gate_stride, attn_out,
          kv_ptr, size_t(0),
          static_cast<const GlimmerQsaSeqDesc*>(nullptr), 1,
          d_pos0, pos0_host, 0, M, d_tree_mask_u16, d_tree_mask_u64,
          ws.d_sel_blks, ws.d_n_sel,
          static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
          1, attn_scale,
          d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
    }
  }
}

static inline void launch_glimmer_global_attn_qsa_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const GlimmerQsaPolicy& pol = GlimmerQsaPolicy{},
    const uint16_t* d_tree_mask_opt = nullptr,
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  launch_glimmer_global_attn_qsa_gated_impl(
      q, gate, gate_stride, attn_out, kv, qsa, ws, layer_id, slot_id,
      d_pos0, pos0_host, M, pol, d_tree_mask_opt, nullptr, attn_scale, n_splits_override, stream,
      d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
}

static inline void launch_glimmer_global_attn_qsa_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const GlimmerQsaPolicy& pol,
    const uint64_t* d_tree_mask_u64,
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  launch_glimmer_global_attn_qsa_gated_impl(
      q, gate, gate_stride, attn_out, kv, qsa, ws, layer_id, slot_id,
      d_pos0, pos0_host, M, pol, nullptr, d_tree_mask_u64, attn_scale, n_splits_override, stream,
      d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
}

static inline void launch_glimmer_global_attn_qsa_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    const GlimmerQsaPolicy& pol,
    std::nullptr_t,
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr,
    const float* d_prov_layer_bias = nullptr,
    const uint8_t* d_kv_prov = nullptr,
    int32_t prov_n_tags = 0,
    int32_t prov_max_ctx = 0) {
  launch_glimmer_global_attn_qsa_gated_impl(
      q, gate, gate_stride, attn_out, kv, qsa, ws, layer_id, slot_id,
      d_pos0, pos0_host, M, pol, nullptr, nullptr, attn_scale, n_splits_override, stream,
      d_prov_layer_bias, d_kv_prov, prov_n_tags, prov_max_ctx);
}

// 8.7 Batched Decode Drop-In Dispatcher (B = 1..32 slots, 1 token/slot, per-slot dense/sparse!)
static inline void launch_glimmer_global_attn_qsa_batched(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    const int32_t* d_slot_ids,
    const int32_t* d_pos_ids,
    int32_t B,
    const GlimmerQsaPolicy& pol = GlimmerQsaPolicy{},
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr) {
  if (B <= 0 || B > ws.max_seqs || !glimmer_attn::is_global_layer(layer_id)) return;

  launch_glimmer_qsa_select_blocks(
      q, qsa, ws, layer_id, B,
      static_cast<const GlimmerQsaSeqDesc*>(nullptr),
      d_slot_ids, d_pos_ids, 0, 0, 1, pol, stream);

  const int32_t ns = (n_splits_override > 0)
                         ? std::min<int32_t>(n_splits_override, kMaxSplits)
                         : std::max<int32_t>(1, std::min<int32_t>(kMaxSplits, glimmer_hw::glimmer_device_profile().effective_sms() / (B * kHkv)));
  const void* kv_slot0 = static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id));

  glimmer_attn::launch_kernel_pdl(
      k_glimmer_global_attn_qsa_nvfp4_m1,
      dim3(ns, kHkv, B), dim3(128), 0, stream,
      q, kv_slot0, kv.global_slot_stride_bytes(),
      d_slot_ids, d_pos_ids, 0,
      ws.d_sel_blks, ws.d_n_sel,
      ws.d_part_m, ws.d_part_l, ws.d_part_o, B, ns, attn_scale,
      static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);

  glimmer_attn::launch_kernel_pdl(
      glimmer_attn::k_glimmer_attn_reduce_gate,
      dim3(B, kHq), dim3(kHd), 0, stream,
      ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
      B, ns,
      static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
      static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
      static_cast<const int32_t*>(nullptr), 0, static_cast<__half*>(nullptr));
}

// 8.8 Ragged Batched Multi-Slot Verify Drop-In Dispatcher (M = 1..64/slot, optional tree-16/slot!)
static inline void launch_glimmer_global_attn_qsa_ragged(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    int32_t gate_stride,
    __nv_bfloat16* attn_out,
    const GlimmerHybridKVCache& kv,
    const GlimmerQsaCache& qsa,
    GlimmerQsaWorkspace& ws,
    int32_t layer_id,
    const GlimmerQsaSeqDesc* h_seqs_or_null,
    const GlimmerQsaSeqDesc* d_seqs_opt,
    const int32_t* d_pos0_dyn_opt,
    int32_t num_seqs,
    int32_t total_M,
    int32_t total_q_tiles,
    const GlimmerQsaPolicy& pol = GlimmerQsaPolicy{},
    float attn_scale = kAttnScale,
    int32_t n_splits_override = 0,
    cudaStream_t stream = nullptr) {
  if (num_seqs <= 0 || num_seqs > ws.max_seqs || total_M <= 0 || total_q_tiles <= 0 ||
      !glimmer_attn::is_global_layer(layer_id)) {
    return;
  }

  const GlimmerQsaSeqDesc* d_seqs_use = d_seqs_opt;
  if (d_seqs_use == nullptr && h_seqs_or_null != nullptr) {
    std::memcpy(ws.h_seqs_pinned, h_seqs_or_null,
                static_cast<size_t>(num_seqs) * sizeof(GlimmerQsaSeqDesc));
    const cudaError_t cp_err = cudaMemcpyAsync(
        ws.d_seqs, ws.h_seqs_pinned,
        static_cast<size_t>(num_seqs) * sizeof(GlimmerQsaSeqDesc),
        cudaMemcpyHostToDevice, stream);
    if (cp_err != cudaSuccess) return;
    d_seqs_use = ws.d_seqs;
  }
  if (d_seqs_use == nullptr) return;

  launch_glimmer_qsa_select_blocks(
      q, qsa, ws, layer_id, num_seqs,
      d_seqs_use, static_cast<const int32_t*>(nullptr),
      d_pos0_dyn_opt, 0, 0, 0, pol, stream);

  const void* kv_slot0 = static_cast<const void*>(kv.global_nvfp4_ptr(0, layer_id));
  const int32_t ns = choose_qsa_n_splits(total_q_tiles, total_M, ws.max_M_splitk, n_splits_override);

  if (ns > 1) {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_global_attn_qsa_nvfp4<true>,
        dim3(ns, kHkv, total_q_tiles), dim3(128), 0, stream,
        q, gate, gate_stride, attn_out,
        kv_slot0, kv.global_slot_stride_bytes(),
        d_seqs_use, num_seqs, d_pos0_dyn_opt, 0, 0, 0,
        static_cast<const uint16_t*>(nullptr), static_cast<const uint64_t*>(nullptr),
        ws.d_sel_blks, ws.d_n_sel,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale,
        static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
    glimmer_attn::launch_kernel_pdl(
        glimmer_attn::k_glimmer_attn_reduce_gate,
        dim3(total_M, kHq), dim3(kHd), 0, stream,
        ws.d_part_m, ws.d_part_l, ws.d_part_o, gate, gate_stride, attn_out,
        total_M, ns,
        static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
        static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
        static_cast<const int32_t*>(nullptr), 0, static_cast<__half*>(nullptr));
  } else {
    glimmer_attn::launch_kernel_pdl(
        k_glimmer_global_attn_qsa_nvfp4<false>,
        dim3(total_q_tiles, kHkv, 1), dim3(128), 0, stream,
        q, gate, gate_stride, attn_out,
        kv_slot0, kv.global_slot_stride_bytes(),
        d_seqs_use, num_seqs, d_pos0_dyn_opt, 0, 0, 0,
        static_cast<const uint16_t*>(nullptr), static_cast<const uint64_t*>(nullptr),
        ws.d_sel_blks, ws.d_n_sel,
        static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
        1, attn_scale,
        static_cast<const float*>(nullptr), static_cast<const uint8_t*>(nullptr), 0, 0);
  }
}

// Helper: build GlimmerQsaSeqDesc array directly from glimmer_mixed::GlimmerMixedBatchPlan
static inline void build_qsa_seqs_from_mixed_plan(
    const glimmer_mixed::GlimmerMixedBatchPlan& plan,
    GlimmerQsaSeqDesc* out_seqs,
    int32_t& out_num_seqs,
    int32_t& out_total_M,
    int32_t& out_total_q_tiles) {
  out_num_seqs = std::min<int32_t>(std::max<int32_t>(0, plan.num_seqs), kMaxSlots);
  int32_t q_off = 0;
  int32_t qt_off = 0;
  for (int32_t s = 0; s < out_num_seqs; ++s) {
    const auto& src = plan.seqs[s];
    GlimmerQsaSeqDesc& dst = out_seqs[s];
    dst = GlimmerQsaSeqDesc{};
    dst.slot_id       = src.slot_id;
    dst.pos0          = src.seq_pos0;
    dst.q_offset      = q_off;
    dst.q_len         = src.q_len;
    dst.has_tree_mask = ((src.flags & glimmer_mixed::kSeqFlagHasTreeMask) != 0) ? 1 : 0;
    dst.q_tile_offset = qt_off;
    // P0 #3: Copy & sanitize all 64 uint64_t tree masks (zero silent Tree-32/64 truncation!)
    for (int32_t i = 0; i < 64; ++i) {
      dst.tree_mask[i] = glimmer_mixed::sanitize_tree_mask_row(src.tree_mask[i], i, src.q_len);
    }
    q_off  += src.q_len;
    qt_off += (src.q_len + 3) >> 2;
  }
  out_total_M       = q_off;
  out_total_q_tiles = qt_off;
}

}  // namespace glimmer_qsa
