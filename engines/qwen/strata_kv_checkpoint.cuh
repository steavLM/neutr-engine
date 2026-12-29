// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Tier 5B + Tier 2 Helper Header: strata_kv_checkpoint.cuh
// =============================================================================
// Self-contained CUDA/CPU helpers for:
//   1. Tier 5B (NVMe Persistent Prefix-Cache Checkpoints):
//        - strata_slot_prefix_state_bytes_impl(...)
//        - strata_slot_export_prefix_state_impl(...)
//        - strata_slot_import_prefix_state_impl(...)
//      Bit-exact (0.0 KL) export & import of a single-seq (slot_id < 0) or
//      batch-pool slot (slot_id >= 0) prefix state:
//        * VMM-paged / contiguous NVFP4, FP8, FP16, or FP32 KV pages (full + MTP)
//        * 30L GDN recurrent state S (BF16 on GPU / FP32 on CPU) + Conv1d state
//          (with automatic deferred-GDN flush + double-buffer ping-pong resolution)
//        * PLE Conv1d state + token histories (tok_hist, mtp_tok_hist)
//        * QSA blk_k + blk_k_L2 hierarchical superblock index + raw_k tail ring
//        * DFlash2 KV cache + DynCtx shortlist ids + GPU suffix history ring
//        * Looped-core sidecar extra-pass states (when loop_passes >= 2)
//        * Exact slot metadata (yarn_factor, rope_delta, loop_passes, loop_cd_omega)
//   2. Tier 2 (Grace 20-Core Cortex-X925 Coherent SoC Accelerators):
//        - strata_get_ple_host_ptr_impl(...)
//        - strata_slot_set_cpu_suffix_hints_impl(...)
//        - strata_slot_consume_cpu_suffix_hints_impl(...)
//
// -----------------------------------------------------------------------------
// PARENT INTEGRATION GLUE FOR strata_qwen38_flash.cu (drop-in ~15 lines):
// Place right after `#include "strata_loopd_pipeline.cuh"` (after Qwen38Engine
// is fully defined), and expose the 5 extern "C" wrappers inside `extern "C"`:
//
//   #include "strata_kv_checkpoint.cuh"
//
//   extern "C" {
//   int64_t strata_slot_prefix_state_bytes(void* h, int32_t sid, int32_t kv_len) {
//     auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
//     return strata::strata_slot_prefix_state_bytes_impl(e, sid, kv_len);
//   }
//   int64_t strata_slot_export_prefix_state(void* h, int32_t sid, int32_t kv_len, uint8_t* out, int64_t cap) {
//     auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
//     return strata::strata_slot_export_prefix_state_impl(e, sid, kv_len, out, cap);
//   }
//   int32_t strata_slot_import_prefix_state(void* h, int32_t sid, const uint8_t* in, int64_t nbytes) {
//     auto* e = static_cast<strata::Qwen38Engine*>(h); STRATA_SET_DEV(e);
//     return strata::strata_slot_import_prefix_state_impl(e, sid, in, nbytes);
//   }
//   int32_t strata_slot_set_cpu_suffix_hints(void* h, int32_t sid, const int32_t* ids, int32_t len) {
//     auto* e = static_cast<strata::Qwen38Engine*>(h);
//     return strata::strata_slot_set_cpu_suffix_hints_impl(e, sid, ids, len);
//   }
//   const uint8_t* strata_get_ple_host_ptr(void* h, int64_t* out_nbytes, int32_t* out_row_bytes) {
//     auto* e = static_cast<strata::Qwen38Engine*>(h);
//     return strata::strata_get_ple_host_ptr_impl(e, out_nbytes, out_row_bytes);
//   }
//   }  // extern "C"
// =============================================================================

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

namespace strata {

static constexpr uint8_t  kCkptPayloadMagic[8] = {'N', 'T', 'S', 'T', '0', '0', '0', '1'};
static constexpr uint32_t kCkptPayloadVersion  = 1u;
static constexpr size_t   kCkptSectionAlign    = 64u;

static constexpr uint32_t kCkptKvDtypeFp32  = 0u;
static constexpr uint32_t kCkptKvDtypeFp16  = 1u;
static constexpr uint32_t kCkptKvDtypeFp8   = 2u;
static constexpr uint32_t kCkptKvDtypeNvfp4 = 3u;

static constexpr uint32_t kCkptFlagHasMtp        = 1u << 0;
static constexpr uint32_t kCkptFlagHasQsa        = 1u << 1;
static constexpr uint32_t kCkptFlagHasQsaL2      = 1u << 2;
static constexpr uint32_t kCkptFlagQsaFp8BlkK    = 1u << 3;
static constexpr uint32_t kCkptFlagHasDf2        = 1u << 4;
static constexpr uint32_t kCkptFlagHasDf2DynCtx  = 1u << 5;
static constexpr uint32_t kCkptFlagGdnSIsBf16    = 1u << 6;
static constexpr uint32_t kCkptFlagHasPle        = 1u << 7;
static constexpr uint32_t kCkptFlagHasLoopExtra  = 1u << 8;

static inline uint64_t ckpt_align64(uint64_t v) {
  return (v + (kCkptSectionAlign - 1u)) & ~static_cast<uint64_t>(kCkptSectionAlign - 1u);
}

// Fixed 192-byte little-endian sub-header at offset 0 of the exported state blob.
struct alignas(64) StrataCkptPayloadHeader {
  uint8_t  magic[8];
  uint32_t version;
  uint32_t kv_dtype;
  uint32_t flags;
  int32_t  kv_len;

  int32_t  mtp_kv_len;
  int32_t  mtp_rin_start;
  int32_t  rope_delta;
  float    yarn_factor;

  float    loop_cd_omega;
  int32_t  loop_passes;
  int32_t  n_linear;
  int32_t  n_full;

  int32_t  n_kv_heads;
  int32_t  head_dim;
  int32_t  hc_dim;
  int32_t  conv_dim;

  int32_t  gdn_v_heads;
  int32_t  gdn_k_dim;
  int32_t  gdn_v_dim;
  int32_t  gdn_conv_kernel;

  int32_t  ple_conv_kernel;
  int32_t  ple_ngram_size;
  int32_t  qsa_n_full;
  int32_t  qsa_blks;

  int32_t  qsa_l2_sbs;
  int32_t  qsa_l2_sb_bytes;
  int32_t  df2_kv_len;
  int32_t  df2_rows;

  uint64_t df2_elems;
  int32_t  df2_dyn_ctx_cnt;
  int32_t  df2_dyn_ctx_cursor;

  uint32_t tok_hist_len;
  uint32_t mtp_tok_hist_len;
  int32_t  tail_rows;
  int32_t  loop_n_extra;

  int32_t  loop_n_core_lin;
  int32_t  loop_n_core_full;
  uint64_t total_payload_bytes;

  uint64_t reserved[3];
};
static_assert(sizeof(StrataCkptPayloadHeader) == 192, "StrataCkptPayloadHeader size must stay fixed at 192 bytes");

namespace ckpt_detail {

struct Plan {
  bool     valid = false;
  bool     is_batch = false;
  bool     use_cuda = false;
  int32_t  slot_id = -1;
  int32_t  klen = 0;
  uint32_t kv_dtype = kCkptKvDtypeFp32;
  uint32_t flags = 0;

  int32_t  hc_dim = 0;
  int32_t  conv_dim = 0;
  size_t   ple_elems = 0;
  size_t   gdn_c_layer = 0;
  size_t   gdn_c_seq = 0;
  size_t   gdn_s_layer = 0;
  size_t   gdn_s_seq = 0;
  size_t   gdn_s_elem_bytes = 4;

  size_t   kv_hd_data = 0;
  size_t   kv_copy = 0;      // elements per full layer (uint8 for fp8/nvfp4, u16 for fp16, f32 for fp32)
  size_t   kv_elem_bytes = 4;
  size_t   kv_bsc_copy = 0;  // NVFP4 E4M3 block scale bytes per layer
  size_t   kv_sc_copy = 0;   // FP8/NVFP4 per-(tok,head) float scale count per layer

  int32_t  mtp_kv_len = 0;
  int32_t  mtp_rin_start = 0;
  int32_t  tail_rows = 0;

  int32_t  qsa_n_full = 0;
  int32_t  qsa_blks = 0;
  int32_t  qsa_l2_sbs = 0;
  int32_t  qsa_l2_sb_bytes = 0;

  int32_t  df2_kv_len = 0;
  int32_t  df2_rows = 0;
  uint64_t df2_elems = 0;

  uint32_t tok_hist_len = 0;
  uint32_t mtp_tok_hist_len = 0;

  int32_t  loop_passes = 1;
  int32_t  loop_n_extra = 0;
  int32_t  loop_n_core_lin = 0;
  int32_t  loop_n_core_full = 0;

  uint64_t total_bytes = 0;
};

static inline uint64_t add_kv_layer_group_bytes(uint64_t off, size_t n_layers, const Plan& p) {
  if (n_layers == 0 || p.kv_copy == 0) return off;
  const uint64_t data_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_copy) * p.kv_elem_bytes;
  off = ckpt_align64(off + data_bytes);  // K
  off = ckpt_align64(off + data_bytes);  // V
  if (p.kv_dtype == kCkptKvDtypeNvfp4) {
    const uint64_t bsc_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_bsc_copy);
    const uint64_t sc_bytes  = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_sc_copy) * sizeof(float);
    off = ckpt_align64(off + bsc_bytes);  // ksc_f4
    off = ckpt_align64(off + bsc_bytes);  // vsc_f4
    off = ckpt_align64(off + sc_bytes);   // ks_f8
    off = ckpt_align64(off + sc_bytes);   // vs_f8
  } else if (p.kv_dtype == kCkptKvDtypeFp8) {
    const uint64_t sc_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_sc_copy) * sizeof(float);
    off = ckpt_align64(off + sc_bytes);   // ks_f8
    off = ckpt_align64(off + sc_bytes);   // vs_f8
  }
  return off;
}

static inline uint64_t compute_total_bytes_ex(const Plan& p, int32_t n_full) {
  uint64_t off = ckpt_align64(sizeof(StrataCkptPayloadHeader));
  // 1. Token histories
  if (p.tok_hist_len > 0)     off = ckpt_align64(off + static_cast<uint64_t>(p.tok_hist_len) * sizeof(int32_t));
  if (p.mtp_tok_hist_len > 0) off = ckpt_align64(off + static_cast<uint64_t>(p.mtp_tok_hist_len) * sizeof(int32_t));
  // 2. PLE conv state
  if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0) {
    off = ckpt_align64(off + static_cast<uint64_t>(p.ple_elems) * sizeof(float));
  }
  // 3. GDN conv + S
  if (p.gdn_c_seq > 0) off = ckpt_align64(off + static_cast<uint64_t>(p.gdn_c_seq) * sizeof(float));
  if (p.gdn_s_seq > 0) off = ckpt_align64(off + static_cast<uint64_t>(p.gdn_s_seq) * p.gdn_s_elem_bytes);
  // 4. Full-attention KV
  off = add_kv_layer_group_bytes(off, static_cast<size_t>(std::max<int32_t>(0, n_full)), p);
  // 5. MTP KV + rin_tail
  if (p.flags & kCkptFlagHasMtp) {
    off = add_kv_layer_group_bytes(off, 1u, p);
    if (p.tail_rows > 0 && p.hc_dim > 0) {
      off = ckpt_align64(off + static_cast<uint64_t>(p.tail_rows) * static_cast<uint64_t>(p.hc_dim) * sizeof(float));
    }
  }
  // 6. QSA blk_k + blk_k_L2 + raw_k tail
  if ((p.flags & kCkptFlagHasQsa) && p.qsa_n_full > 0) {
    if (p.qsa_blks > 0) {
      const uint64_t blk_bytes = static_cast<uint64_t>(p.qsa_n_full) * static_cast<uint64_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
      off = ckpt_align64(off + blk_bytes);
      if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
        const uint64_t l2_bytes = static_cast<uint64_t>(p.qsa_n_full) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes);
        off = ckpt_align64(off + l2_bytes);
      }
    }
    const uint64_t raw_bytes = static_cast<uint64_t>(p.qsa_n_full) * 4u * 128u * sizeof(uint16_t);
    off = ckpt_align64(off + raw_bytes);
  }
  // 7. DFlash2 KV + DynCtx
  if ((p.flags & kCkptFlagHasDf2) && p.df2_elems > 0) {
    const uint64_t df2_b = p.df2_elems * sizeof(uint16_t);
    off = ckpt_align64(off + df2_b);  // df2_kc
    off = ckpt_align64(off + df2_b);  // df2_vc
  }
  if (p.flags & kCkptFlagHasDf2DynCtx) {
    off = ckpt_align64(off + static_cast<uint64_t>(kDf2DynCtxMax) * sizeof(int32_t));
  }
  // 8. Looped-core extra passes
  if ((p.flags & kCkptFlagHasLoopExtra) && p.loop_n_extra > 0) {
    for (int32_t ep = 0; ep < p.loop_n_extra; ++ep) {
      if (p.loop_n_core_lin > 0) {
        off = ckpt_align64(off + static_cast<uint64_t>(p.loop_n_core_lin) * static_cast<uint64_t>(p.gdn_c_layer) * sizeof(float));
        off = ckpt_align64(off + static_cast<uint64_t>(p.loop_n_core_lin) * static_cast<uint64_t>(p.gdn_s_layer) * p.gdn_s_elem_bytes);
      }
      if (p.loop_n_core_full > 0) {
        off = add_kv_layer_group_bytes(off, static_cast<size_t>(p.loop_n_core_full), p);
        if (p.flags & kCkptFlagHasQsa) {
          if (p.qsa_blks > 0) {
            const uint64_t ep_blk_b = static_cast<uint64_t>(p.loop_n_core_full) * static_cast<uint64_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
            off = ckpt_align64(off + ep_blk_b);
            if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
              const uint64_t ep_l2_b = static_cast<uint64_t>(p.loop_n_core_full) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes);
              off = ckpt_align64(off + ep_l2_b);
            }
          }
          const uint64_t ep_raw_b = static_cast<uint64_t>(p.loop_n_core_full) * 4u * 128u * sizeof(uint16_t);
          off = ckpt_align64(off + ep_raw_b);
        }
      }
    }
  }
  return off;
}

static inline Plan build_export_plan(const Qwen38Engine* eng, int32_t slot_id, int32_t kv_len) {
  Plan p{};
  if (!eng || kv_len <= 0) return p;
  const int32_t klen = std::max<int32_t>(0, std::min<int32_t>(kv_len, eng->cfg.max_context));
  if (klen <= 0) return p;

  const bool is_batch = (slot_id >= 0);
  const bool use_cuda = (eng->cfg.use_cuda != 0);
  if (is_batch) {
#ifdef STRATA_GPU
    if (use_cuda && slot_id >= eng->batch_pool_cap) return p;
#endif
    if (!use_cuda && slot_id >= eng->cpu_slot_cap) return p;
  }

  p.is_batch = is_batch;
  p.use_cuda = use_cuda;
  p.slot_id = slot_id;
  p.klen = klen;

  p.hc_dim = eng->cfg.hc_count * eng->cfg.hidden;
  p.conv_dim = 2 * eng->cfg.gdn_key_heads * eng->cfg.gdn_key_dim + eng->cfg.gdn_value_heads * eng->cfg.gdn_value_dim;
  p.ple_elems = (eng->cfg.ple_layer_id >= 0 && eng->cfg.ple_conv_kernel > 1 && eng->cfg.ple_ngram_size > 0)
      ? (static_cast<size_t>(p.hc_dim) * static_cast<size_t>(eng->cfg.ple_conv_kernel - 1) * static_cast<size_t>(eng->cfg.ple_ngram_size))
      : 0u;
  if (p.ple_elems > 0) p.flags |= kCkptFlagHasPle;

  p.gdn_c_layer = static_cast<size_t>(p.conv_dim) * static_cast<size_t>(std::max<int32_t>(0, eng->cfg.gdn_conv_kernel - 1));
  p.gdn_c_seq   = static_cast<size_t>(eng->cfg.n_linear) * p.gdn_c_layer;
  p.gdn_s_layer = static_cast<size_t>(eng->cfg.gdn_value_heads) * static_cast<size_t>(eng->cfg.gdn_key_dim) * static_cast<size_t>(eng->cfg.gdn_value_dim);
  p.gdn_s_seq   = static_cast<size_t>(eng->cfg.n_linear) * p.gdn_s_layer;
  if (use_cuda) {
    p.flags |= kCkptFlagGdnSIsBf16;
    p.gdn_s_elem_bytes = sizeof(uint16_t);
  } else {
    p.gdn_s_elem_bytes = sizeof(float);
  }

#ifdef STRATA_GPU
  if (use_cuda) {
    const bool kv_nvfp4 = is_batch ? (eng->use_batch_nvfp4_kv && eng->use_nvfp4_kv) : eng->use_nvfp4_kv;
    const bool kv_fp8   = (!kv_nvfp4) && (is_batch ? (eng->use_batch_fp8_kv && eng->use_fp8_kv) : eng->use_fp8_kv);
    const bool kv_fp16  = (!kv_nvfp4) && (!kv_fp8) && (is_batch ? (eng->use_batch_fp16_kv && eng->use_fp16_kv) : eng->use_fp16_kv);
    if (is_batch && !kv_nvfp4 && !kv_fp8 && !kv_fp16 &&
        (eng->use_batch_fp16_kv != eng->use_fp16_kv || eng->use_batch_fp8_kv != eng->use_fp8_kv || eng->use_batch_nvfp4_kv != eng->use_nvfp4_kv)) {
      return p;  // mismatched single vs batch KV dtype
    }
    if (kv_nvfp4) {
      p.kv_dtype = kCkptKvDtypeNvfp4;
      p.kv_hd_data = static_cast<size_t>(eng->cfg.head_dim >> 1);
      p.kv_elem_bytes = sizeof(uint8_t);
    } else if (kv_fp8) {
      p.kv_dtype = kCkptKvDtypeFp8;
      p.kv_hd_data = static_cast<size_t>(eng->cfg.head_dim);
      p.kv_elem_bytes = sizeof(uint8_t);
    } else if (kv_fp16) {
      p.kv_dtype = kCkptKvDtypeFp16;
      p.kv_hd_data = static_cast<size_t>(eng->cfg.head_dim);
      p.kv_elem_bytes = sizeof(uint16_t);
    } else {
      p.kv_dtype = kCkptKvDtypeFp32;
      p.kv_hd_data = static_cast<size_t>(eng->cfg.head_dim);
      p.kv_elem_bytes = sizeof(float);
    }
  } else
#endif
  {
    p.kv_dtype = kCkptKvDtypeFp32;
    p.kv_hd_data = static_cast<size_t>(eng->cfg.head_dim);
    p.kv_elem_bytes = sizeof(float);
  }

  p.kv_copy     = static_cast<size_t>(klen) * static_cast<size_t>(eng->cfg.n_kv_heads) * p.kv_hd_data;
  p.kv_bsc_copy = static_cast<size_t>(klen) * static_cast<size_t>(eng->cfg.n_kv_heads) * static_cast<size_t>(eng->cfg.head_dim >> 4);
  p.kv_sc_copy  = static_cast<size_t>(klen) * static_cast<size_t>(eng->cfg.n_kv_heads);

  // Token histories
  if (is_batch) {
    if (use_cuda) {
      if (static_cast<size_t>(slot_id) < eng->slot_tok_hists.size()) {
        p.tok_hist_len = static_cast<uint32_t>(eng->slot_tok_hists[static_cast<size_t>(slot_id)].size());
      }
      if (static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
        p.mtp_tok_hist_len = static_cast<uint32_t>(eng->slot_suffix_caches[static_cast<size_t>(slot_id)].cur_toks.size());
      }
    } else if (static_cast<size_t>(slot_id) < eng->cpu_slots.size()) {
      p.tok_hist_len = static_cast<uint32_t>(eng->cpu_slots[static_cast<size_t>(slot_id)].tok_hist.size());
    }
  } else {
    p.tok_hist_len = static_cast<uint32_t>(eng->tok_hist.size());
    p.mtp_tok_hist_len = static_cast<uint32_t>(eng->mtp_tok_hist.size());
  }

  // MTP
  if (eng->has_mtp) {
    p.flags |= kCkptFlagHasMtp;
    if (is_batch) {
      const bool mtp_ok = use_cuda
          ? (static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size() && eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] == klen - 1)
          : (static_cast<size_t>(slot_id) < eng->cpu_slots.size() && eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_len == klen - 1);
      p.mtp_kv_len = mtp_ok ? (klen - 1) : 0;
      p.mtp_rin_start = mtp_ok ? (klen - 1) : klen;
      p.tail_rows = mtp_ok ? 1 : 0;
    } else {
      p.mtp_kv_len = eng->mtp_kv_len;
      p.mtp_rin_start = std::max<int32_t>(0, std::min<int32_t>(eng->mtp_kv_len, klen));
      p.tail_rows = std::min<int32_t>(Qwen38Engine::kMtpRinRing, std::max<int32_t>(0, klen - p.mtp_rin_start));
    }
  }

#ifdef STRATA_GPU
  if (use_cuda) {
    // QSA blk_k + blk_k_L2 + raw_k tail
    const bool has_qsa_buf = is_batch
        ? ((eng->qsa_fp8_blkk ? (eng->d_b_qsa_blk_k_f8 != nullptr) : (eng->d_b_qsa_blk_k != nullptr)) && eng->d_b_qsa_raw_k != nullptr)
        : (eng->d_qsa_blk_k != nullptr && eng->d_qsa_raw_k != nullptr);
    if (eng->qsa_loaded && has_qsa_buf && eng->qsa_n_full > 0) {
      p.flags |= kCkptFlagHasQsa;
      if (eng->qsa_fp8_blkk) p.flags |= kCkptFlagQsaFp8BlkK;
      p.qsa_n_full = eng->qsa_n_full;
      p.qsa_blks = klen >> 2;
      const uint8_t* l2_ptr = is_batch ? eng->d_b_qsa_blk_k_l2 : eng->d_qsa_blk_k_l2;
      if (l2_ptr != nullptr && eng->qsa_l2_layer_bytes > 0 && p.qsa_blks > 0) {
        p.flags |= kCkptFlagHasQsaL2;
        p.qsa_l2_sbs = (p.qsa_blks + 7) >> 3;
        p.qsa_l2_sb_bytes = kQsaL2SbBytes;
      }
    }

    // DFlash2 KV
    const bool df2_ok = is_batch
        ? (eng->df2.loaded && eng->df2.enabled && slot_id < eng->df2.batch_cap &&
           static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size() &&
           eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] == klen)
        : (eng->df2.loaded && eng->df2.enabled && eng->df2.kv_len == klen);
    if (df2_ok) {
      const uint64_t el = static_cast<uint64_t>(eng->df2.snapshot_kv_elems(klen));
      if (el > 0) {
        p.flags |= kCkptFlagHasDf2;
        p.df2_kv_len = klen;
        p.df2_elems = el;
      }
    }
    const int32_t dyn_sid = is_batch ? slot_id : Qwen38Engine::kDf2SingleDynSlot;
    if (eng->d_df2_dyn_ctx_ids && eng->d_df2_dyn_ctx_cnt && eng->d_df2_dyn_ctx_cursor &&
        dyn_sid >= 0 && dyn_sid < Qwen38Engine::kDf2DynSlots) {
      p.flags |= kCkptFlagHasDf2DynCtx;
    }

    // Looped-core extra passes
    p.loop_passes = is_batch ? eng->get_slot_loop_passes(slot_id) : eng->cur_single_loop_passes;
    if (eng->loop_pack.loaded && p.loop_passes >= 2) {
      int32_t ready_ep = 0;
      const int32_t max_ep = is_batch ? eng->slot_active_loop_banks(slot_id) : eng->single_active_loop_banks();
      for (int32_t ep = 0; ep < max_ep; ++ep) {
        const bool ep_ready = is_batch ? eng->loop_batch_state[ep].ready : eng->loop_single_state[ep].ready;
        if (ep_ready) ready_ep = ep + 1;
        else break;
      }
      if (ready_ep > 0) {
        p.flags |= kCkptFlagHasLoopExtra;
        p.loop_n_extra = ready_ep;
        p.loop_n_core_lin = eng->loop_n_core_lin;
        p.loop_n_core_full = eng->loop_n_core_full;
      }
    }
  }
#endif

  p.total_bytes = compute_total_bytes_ex(p, eng->cfg.n_full);
  p.valid = true;
  return p;
}

static inline uint64_t compute_max_import_raw_bytes(const Qwen38Engine* eng, int32_t slot_id) {
  if (!eng || eng->cfg.max_context <= 0) return 0ULL;
  Plan p = build_export_plan(eng, slot_id, eng->cfg.max_context);
  if (!p.valid) return 0ULL;

  // Account for worst-case optional sections that may be present in an imported checkpoint
  // even when importing into a freshly reset slot.
  const uint32_t max_hist = static_cast<uint32_t>(eng->cfg.max_context) + 1024u;
  if (p.tok_hist_len < max_hist) p.tok_hist_len = max_hist;
  if (p.mtp_tok_hist_len < max_hist) p.mtp_tok_hist_len = max_hist;
  if (p.flags & kCkptFlagHasMtp) {
    if (p.tail_rows < Qwen38Engine::kMtpRinRing) p.tail_rows = Qwen38Engine::kMtpRinRing;
  }
#ifdef STRATA_GPU
  if (p.use_cuda) {
    if (eng->df2.loaded && eng->df2.enabled) {
      const uint64_t df2_max_el = static_cast<uint64_t>(eng->df2.snapshot_kv_elems(eng->cfg.max_context));
      if (df2_max_el > 0ULL) {
        p.flags |= kCkptFlagHasDf2;
        if (p.df2_elems < df2_max_el) p.df2_elems = df2_max_el;
      }
    }
    if (eng->loop_pack.loaded) {
      int32_t max_ready_ep = 0;
      for (int32_t ep = 0; ep < kMaxLoopExtraPasses; ++ep) {
        const bool ep_ready = p.is_batch ? eng->loop_batch_state[ep].ready : eng->loop_single_state[ep].ready;
        if (ep_ready) max_ready_ep = ep + 1;
        else break;
      }
      if (max_ready_ep > 0) {
        p.flags |= kCkptFlagHasLoopExtra;
        if (p.loop_n_extra < max_ready_ep) p.loop_n_extra = max_ready_ep;
        p.loop_n_core_lin = eng->loop_n_core_lin;
        p.loop_n_core_full = eng->loop_n_core_full;
      }
    }
  }
#endif
  return compute_total_bytes_ex(p, eng->cfg.n_full);
}

static inline void append_ntlk_span(
    std::vector<neutr_kv_codec::NeutrSpanDesc>& descs,
    uint64_t& cursor,
    uint64_t len,
    neutr_kv_codec::SpanKind kind) {
  if (len == 0u) return;
  const uint8_t k_u8 = static_cast<uint8_t>(kind);
  if (!descs.empty() &&
      kind == neutr_kv_codec::SpanKind::Bytes &&
      descs.back().kind == k_u8 &&
      descs.back().byte_offset + descs.back().byte_len == cursor) {
    descs.back().byte_len += len;
  } else {
    neutr_kv_codec::NeutrSpanDesc d{};
    d.byte_offset = cursor;
    d.byte_len    = len;
    d.kind        = k_u8;
    descs.push_back(d);
  }
  cursor += len;
}

static inline void append_ntlk_aligned(
    std::vector<neutr_kv_codec::NeutrSpanDesc>& descs,
    uint64_t& cursor,
    uint64_t len,
    neutr_kv_codec::SpanKind kind) {
  if (len == 0u) return;
  append_ntlk_span(descs, cursor, len, kind);
  const uint64_t aligned = ckpt_align64(cursor);
  if (aligned > cursor) {
    append_ntlk_span(descs, cursor, aligned - cursor, neutr_kv_codec::SpanKind::Bytes);
  }
}

static inline neutr_kv_codec::SpanKind gdn_s_span_kind(
    const Qwen38Engine* eng,
    const Plan& p,
    uint64_t bytes) {
  const bool is_bf16 = (p.flags & kCkptFlagGdnSIsBf16) != 0u;
  const bool is_128x128 = (eng->cfg.gdn_key_dim == 128 && eng->cfg.gdn_value_dim == 128);
  if (is_bf16) {
    if (is_128x128 && bytes > 0u && (bytes % neutr_kv_codec::kMatBf16RawBytes) == 0u) {
      return neutr_kv_codec::SpanKind::MatrixBF16_128;
    }
    return neutr_kv_codec::SpanKind::ByteShuffle2;
  }
  if (is_128x128 && bytes > 0u && (bytes % neutr_kv_codec::kMatF32RawBytes) == 0u) {
    return neutr_kv_codec::SpanKind::MatrixF32_128;
  }
  return neutr_kv_codec::SpanKind::ByteShuffle4;
}

static inline void append_kv_group_descs(
    std::vector<neutr_kv_codec::NeutrSpanDesc>& descs,
    uint64_t& cursor,
    size_t n_layers,
    const Plan& p) {
  if (n_layers == 0u || p.kv_copy == 0u) return;
  const uint64_t data_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_copy) * p.kv_elem_bytes;
  neutr_kv_codec::SpanKind data_kind = neutr_kv_codec::SpanKind::ByteShuffle4;
  if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
    data_kind = neutr_kv_codec::SpanKind::Bytes;
  } else if (p.kv_dtype == kCkptKvDtypeFp16) {
    data_kind = neutr_kv_codec::SpanKind::ByteShuffle2;
  }
  append_ntlk_aligned(descs, cursor, data_bytes, data_kind);  // K
  append_ntlk_aligned(descs, cursor, data_bytes, data_kind);  // V
  if (p.kv_dtype == kCkptKvDtypeNvfp4) {
    const uint64_t bsc_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_bsc_copy);
    const uint64_t sc_bytes  = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_sc_copy) * sizeof(float);
    append_ntlk_aligned(descs, cursor, bsc_bytes, neutr_kv_codec::SpanKind::Bytes);        // ksc_f4
    append_ntlk_aligned(descs, cursor, bsc_bytes, neutr_kv_codec::SpanKind::Bytes);        // vsc_f4
    append_ntlk_aligned(descs, cursor, sc_bytes,  neutr_kv_codec::SpanKind::ByteShuffle4); // ks_f8
    append_ntlk_aligned(descs, cursor, sc_bytes,  neutr_kv_codec::SpanKind::ByteShuffle4); // vs_f8
  } else if (p.kv_dtype == kCkptKvDtypeFp8) {
    const uint64_t sc_bytes = static_cast<uint64_t>(n_layers) * static_cast<uint64_t>(p.kv_sc_copy) * sizeof(float);
    append_ntlk_aligned(descs, cursor, sc_bytes, neutr_kv_codec::SpanKind::ByteShuffle4);  // ks_f8
    append_ntlk_aligned(descs, cursor, sc_bytes, neutr_kv_codec::SpanKind::ByteShuffle4);  // vs_f8
  }
}

static inline std::vector<neutr_kv_codec::NeutrSpanDesc> build_ntlk_span_descs(
    const Qwen38Engine* eng,
    const Plan& p) {
  std::vector<neutr_kv_codec::NeutrSpanDesc> descs;
  descs.reserve(64u + static_cast<size_t>(std::max<int32_t>(0, p.loop_n_extra)) * 16u);
  uint64_t cursor = 0u;

  // 0. Fixed header
  append_ntlk_aligned(descs, cursor, sizeof(StrataCkptPayloadHeader), neutr_kv_codec::SpanKind::Bytes);

  // 1. Token histories
  if (p.tok_hist_len > 0u) {
    append_ntlk_aligned(descs, cursor, static_cast<uint64_t>(p.tok_hist_len) * sizeof(int32_t),
                        neutr_kv_codec::SpanKind::ByteShuffle4);
  }
  if (p.mtp_tok_hist_len > 0u) {
    append_ntlk_aligned(descs, cursor, static_cast<uint64_t>(p.mtp_tok_hist_len) * sizeof(int32_t),
                        neutr_kv_codec::SpanKind::ByteShuffle4);
  }

  // 2. PLE conv state
  if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0u) {
    append_ntlk_aligned(descs, cursor, static_cast<uint64_t>(p.ple_elems) * sizeof(float),
                        neutr_kv_codec::SpanKind::ByteShuffle4);
  }

  // 3. GDN conv + S
  if (p.gdn_c_seq > 0u) {
    append_ntlk_aligned(descs, cursor, static_cast<uint64_t>(p.gdn_c_seq) * sizeof(float),
                        neutr_kv_codec::SpanKind::ByteShuffle4);
  }
  if (p.gdn_s_seq > 0u) {
    const uint64_t gdn_s_bytes = static_cast<uint64_t>(p.gdn_s_seq) * p.gdn_s_elem_bytes;
    append_ntlk_aligned(descs, cursor, gdn_s_bytes, gdn_s_span_kind(eng, p, gdn_s_bytes));
  }

  // 4. Full-attention KV
  append_kv_group_descs(descs, cursor, static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full)), p);

  // 5. MTP KV + rin_tail
  if (p.flags & kCkptFlagHasMtp) {
    append_kv_group_descs(descs, cursor, 1u, p);
    if (p.tail_rows > 0 && p.hc_dim > 0) {
      const uint64_t tail_b = static_cast<uint64_t>(p.tail_rows) * static_cast<uint64_t>(p.hc_dim) * sizeof(float);
      append_ntlk_aligned(descs, cursor, tail_b, neutr_kv_codec::SpanKind::ByteShuffle4);
    }
  }

  // 6. QSA blk_k + blk_k_L2 + raw_k tail
  if ((p.flags & kCkptFlagHasQsa) && p.qsa_n_full > 0) {
    if (p.qsa_blks > 0) {
      const uint64_t blk_bytes = static_cast<uint64_t>(p.qsa_n_full) * static_cast<uint64_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
      append_ntlk_aligned(descs, cursor, blk_bytes, neutr_kv_codec::SpanKind::ByteShuffle2);
      if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
        const uint64_t l2_bytes = static_cast<uint64_t>(p.qsa_n_full) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes);
        append_ntlk_aligned(descs, cursor, l2_bytes, neutr_kv_codec::SpanKind::Bytes);
      }
    }
    const uint64_t raw_bytes = static_cast<uint64_t>(p.qsa_n_full) * 4u * 128u * sizeof(uint16_t);
    append_ntlk_aligned(descs, cursor, raw_bytes, neutr_kv_codec::SpanKind::ByteShuffle2);
  }

  // 7. DFlash2 KV + DynCtx
  if ((p.flags & kCkptFlagHasDf2) && p.df2_elems > 0u) {
    const uint64_t df2_b = p.df2_elems * sizeof(uint16_t);
    append_ntlk_aligned(descs, cursor, df2_b, neutr_kv_codec::SpanKind::ByteShuffle2);  // df2_kc
    append_ntlk_aligned(descs, cursor, df2_b, neutr_kv_codec::SpanKind::ByteShuffle2);  // df2_vc
  }
  if (p.flags & kCkptFlagHasDf2DynCtx) {
    append_ntlk_aligned(descs, cursor, static_cast<uint64_t>(kDf2DynCtxMax) * sizeof(int32_t),
                        neutr_kv_codec::SpanKind::ByteShuffle4);
  }

  // 8. Looped-core extra passes
  if ((p.flags & kCkptFlagHasLoopExtra) && p.loop_n_extra > 0) {
    for (int32_t ep = 0; ep < p.loop_n_extra; ++ep) {
      if (p.loop_n_core_lin > 0) {
        const uint64_t cb = static_cast<uint64_t>(p.loop_n_core_lin) * static_cast<uint64_t>(p.gdn_c_layer) * sizeof(float);
        const uint64_t sb = static_cast<uint64_t>(p.loop_n_core_lin) * static_cast<uint64_t>(p.gdn_s_layer) * p.gdn_s_elem_bytes;
        append_ntlk_aligned(descs, cursor, cb, neutr_kv_codec::SpanKind::ByteShuffle4);
        append_ntlk_aligned(descs, cursor, sb, gdn_s_span_kind(eng, p, sb));
      }
      if (p.loop_n_core_full > 0) {
        append_kv_group_descs(descs, cursor, static_cast<size_t>(p.loop_n_core_full), p);
        if (p.flags & kCkptFlagHasQsa) {
          if (p.qsa_blks > 0) {
            const uint64_t ep_blk_b = static_cast<uint64_t>(p.loop_n_core_full) * static_cast<uint64_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
            append_ntlk_aligned(descs, cursor, ep_blk_b, neutr_kv_codec::SpanKind::ByteShuffle2);
            if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
              const uint64_t ep_l2_b = static_cast<uint64_t>(p.loop_n_core_full) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes);
              append_ntlk_aligned(descs, cursor, ep_l2_b, neutr_kv_codec::SpanKind::Bytes);
            }
          }
          const uint64_t ep_raw_b = static_cast<uint64_t>(p.loop_n_core_full) * 4u * 128u * sizeof(uint16_t);
          append_ntlk_aligned(descs, cursor, ep_raw_b, neutr_kv_codec::SpanKind::ByteShuffle2);
        }
      }
    }
  }

  // Cover any trailing bytes cleanly so [0, p.total_bytes) has zero gaps.
  if (cursor < p.total_bytes) {
    append_ntlk_span(descs, cursor, p.total_bytes - cursor, neutr_kv_codec::SpanKind::Bytes);
  }
  return descs;
}

}  // namespace ckpt_detail

// -----------------------------------------------------------------------------
// Tier 5B API #1: Query exact payload size in bytes before export
// -----------------------------------------------------------------------------
static inline int64_t strata_slot_prefix_state_bytes_impl(
    const Qwen38Engine* eng,
    int32_t slot_id,
    int32_t kv_len) {
  const auto p = ckpt_detail::build_export_plan(eng, slot_id, kv_len);
  if (!p.valid) return -1;
  uint64_t total = p.total_bytes;
  if (eng->kv_codec.mode() != neutr_kv_codec::CodecMode::OFF) {
    const uint32_t max_descs =
        std::max<uint32_t>(64u, 64u + static_cast<uint32_t>(std::max<int32_t>(0, p.loop_n_extra)) * 16u);
    total += static_cast<uint64_t>(neutr_kv_codec::max_packet_overhead_bytes(max_descs));
  }
  return static_cast<int64_t>(total);
}

// -----------------------------------------------------------------------------
// Tier 5B API #2: Export bit-exact slot/single-seq prefix state into host buffer
// -----------------------------------------------------------------------------
static inline StrataCkptPayloadHeader init_ckpt_payload_header(
    const Qwen38Engine* eng,
    int32_t slot_id,
    const ckpt_detail::Plan& p) {
  StrataCkptPayloadHeader hdr{};
  memcpy(hdr.magic, kCkptPayloadMagic, sizeof(kCkptPayloadMagic));
  hdr.version          = kCkptPayloadVersion;
  hdr.kv_dtype         = p.kv_dtype;
  hdr.flags            = p.flags;
  hdr.kv_len           = p.klen;
  hdr.mtp_kv_len       = p.mtp_kv_len;
  hdr.mtp_rin_start    = p.mtp_rin_start;
  hdr.rope_delta       = p.is_batch
      ? ((static_cast<size_t>(slot_id) < eng->slot_rope_deltas.size()) ? eng->slot_rope_deltas[static_cast<size_t>(slot_id)] : 0)
      : eng->single_rope_delta;
  hdr.yarn_factor      = p.is_batch
      ? ((static_cast<size_t>(slot_id) < eng->slot_yarn_factors.size())
             ? eng->slot_yarn_factors[static_cast<size_t>(slot_id)]
             : (eng->dynamic_yarn_enabled ? 1.0f : eng->yarn_factor))
      : eng->cur_single_yarn_factor;
  hdr.loop_cd_omega    = p.is_batch ? eng->get_slot_loop_cd_omega(slot_id) : eng->cur_single_loop_cd_omega;
  hdr.loop_passes      = p.loop_passes;
  hdr.n_linear         = eng->cfg.n_linear;
  hdr.n_full           = eng->cfg.n_full;
  hdr.n_kv_heads       = eng->cfg.n_kv_heads;
  hdr.head_dim         = eng->cfg.head_dim;
  hdr.hc_dim           = p.hc_dim;
  hdr.conv_dim         = p.conv_dim;
  hdr.gdn_v_heads      = eng->cfg.gdn_value_heads;
  hdr.gdn_k_dim        = eng->cfg.gdn_key_dim;
  hdr.gdn_v_dim        = eng->cfg.gdn_value_dim;
  hdr.gdn_conv_kernel  = eng->cfg.gdn_conv_kernel;
  hdr.ple_conv_kernel  = eng->cfg.ple_conv_kernel;
  hdr.ple_ngram_size   = eng->cfg.ple_ngram_size;
  hdr.qsa_n_full       = p.qsa_n_full;
  hdr.qsa_blks         = p.qsa_blks;
  hdr.qsa_l2_sbs       = p.qsa_l2_sbs;
  hdr.qsa_l2_sb_bytes  = p.qsa_l2_sb_bytes;
  hdr.df2_kv_len       = p.df2_kv_len;
  hdr.df2_rows         = 0;
  hdr.df2_elems        = p.df2_elems;
  hdr.df2_dyn_ctx_cnt  = -1;
  hdr.df2_dyn_ctx_cursor = 0;
  hdr.tok_hist_len     = p.tok_hist_len;
  hdr.mtp_tok_hist_len = p.mtp_tok_hist_len;
  hdr.tail_rows        = p.tail_rows;
  hdr.loop_n_extra     = p.loop_n_extra;
  hdr.loop_n_core_lin  = p.loop_n_core_lin;
  hdr.loop_n_core_full = p.loop_n_core_full;
  hdr.total_payload_bytes = p.total_bytes;
  return hdr;
}

static inline int64_t strata_slot_export_raw_ntst_impl(
    Qwen38Engine* eng,
    int32_t slot_id,
    const ckpt_detail::Plan& p,
    uint8_t* out_buf,
    int64_t buf_cap) {
  if (!eng || !out_buf || buf_cap <= 0 || !p.valid) return -1;
  if (static_cast<uint64_t>(buf_cap) < p.total_bytes) return -3;

  StrataCkptPayloadHeader hdr = init_ckpt_payload_header(eng, slot_id, p);

  // Reserve header slot (written at the end once df2_rows / dyn_ctx meta are populated)
  uint64_t off = ckpt_align64(sizeof(StrataCkptPayloadHeader));
  auto zero_pad_to = [&](uint64_t end_raw) {
    const uint64_t aligned = ckpt_align64(end_raw);
    if (aligned > end_raw) memset(out_buf + end_raw, 0, static_cast<size_t>(aligned - end_raw));
    off = aligned;
  };

  // 1. Token histories
  if (p.tok_hist_len > 0) {
    const int32_t* src = nullptr;
    if (p.is_batch) {
      src = p.use_cuda
          ? eng->slot_tok_hists[static_cast<size_t>(slot_id)].data()
          : eng->cpu_slots[static_cast<size_t>(slot_id)].tok_hist.data();
    } else {
      src = eng->tok_hist.data();
    }
    const size_t nbytes = static_cast<size_t>(p.tok_hist_len) * sizeof(int32_t);
    memcpy(out_buf + off, src, nbytes);
    zero_pad_to(off + nbytes);
  }
  if (p.mtp_tok_hist_len > 0) {
    const int32_t* src = p.is_batch
        ? eng->slot_suffix_caches[static_cast<size_t>(slot_id)].cur_toks.data()
        : eng->mtp_tok_hist.data();
    const size_t nbytes = static_cast<size_t>(p.mtp_tok_hist_len) * sizeof(int32_t);
    memcpy(out_buf + off, src, nbytes);
    zero_pad_to(off + nbytes);
  }

#ifdef STRATA_GPU
  if (p.use_cuda) {
    if (eng->batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      eng->batch_async_tail_pending = false;
    }

    const size_t kv_layer     = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * p.kv_hd_data;
    const size_t kv_seq       = static_cast<size_t>(eng->cfg.n_full) * kv_layer;
    const size_t kv_bsc_layer = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * static_cast<size_t>(eng->cfg.head_dim >> 4);
    const size_t kv_bsc_seq   = static_cast<size_t>(eng->cfg.n_full) * kv_bsc_layer;
    const size_t kv_sc_layer  = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads);
    const size_t kv_sc_seq    = static_cast<size_t>(eng->cfg.n_full) * kv_sc_layer;

    // 2. PLE conv state
    if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0) {
      const size_t ple_b = p.ple_elems * sizeof(float);
      if (p.is_batch && eng->d_b_ple_conv) {
        CUDA_CHECK(cudaMemcpyAsync(out_buf + off, eng->d_b_ple_conv + static_cast<size_t>(slot_id) * p.ple_elems,
                                   ple_b, cudaMemcpyDeviceToHost, eng->stream));
      } else if (!p.is_batch && eng->d_ple_conv_state) {
        CUDA_CHECK(cudaMemcpyAsync(out_buf + off, eng->d_ple_conv_state, ple_b, cudaMemcpyDeviceToHost, eng->stream));
      } else {
        memset(out_buf + off, 0, ple_b);
      }
      zero_pad_to(off + ple_b);
    }

    // 3. GDN conv + S (flush deferred GDN & resolve ping-pong bank on batch slots!)
    if (p.is_batch) {
      eng->flush_pending_gdn_slot(slot_id);
      int32_t cur_gdn_buf = 0;
      if (eng->d_b_gdn_S_buf_idx && eng->d_b_gdn_S_bak) {
        CUDA_CHECK(cudaMemcpyAsync(&cur_gdn_buf, eng->d_b_gdn_S_buf_idx + slot_id, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      }
      const __nv_bfloat16* src_gdn_S_pool = ((cur_gdn_buf & 1) && eng->d_b_gdn_S_bak) ? eng->d_b_gdn_S_bak : eng->d_b_gdn_S;
      if (p.gdn_c_seq > 0) {
        const size_t b = p.gdn_c_seq * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(out_buf + off, eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * p.gdn_c_seq,
                                   b, cudaMemcpyDeviceToHost, eng->stream));
        zero_pad_to(off + b);
      }
      if (p.gdn_s_seq > 0) {
        const size_t b = p.gdn_s_seq * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(out_buf + off, src_gdn_S_pool + static_cast<size_t>(slot_id) * p.gdn_s_seq,
                                   b, cudaMemcpyDeviceToHost, eng->stream));
        zero_pad_to(off + b);
      }
    } else {
      if (p.gdn_c_seq > 0) {
        for (int i = 0; i < eng->cfg.n_linear; ++i) {
          CUDA_CHECK(cudaMemcpyAsync(
              out_buf + off + static_cast<size_t>(i) * p.gdn_c_layer * sizeof(float),
              eng->d_gdn_conv[static_cast<size_t>(i)], p.gdn_c_layer * sizeof(float),
              cudaMemcpyDeviceToHost, eng->stream));
        }
        zero_pad_to(off + p.gdn_c_seq * sizeof(float));
      }
      if (p.gdn_s_seq > 0) {
        for (int i = 0; i < eng->cfg.n_linear; ++i) {
          CUDA_CHECK(cudaMemcpyAsync(
              out_buf + off + static_cast<size_t>(i) * p.gdn_s_layer * sizeof(__nv_bfloat16),
              eng->d_gdn_S[static_cast<size_t>(i)], p.gdn_s_layer * sizeof(__nv_bfloat16),
              cudaMemcpyDeviceToHost, eng->stream));
        }
        zero_pad_to(off + p.gdn_s_seq * sizeof(__nv_bfloat16));
      }
    }

    // 4. Full-attention KV pages
    const size_t n_full = static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full));
    if (n_full > 0 && p.kv_copy > 0) {
      const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
      const size_t layer_bsc_b  = p.kv_bsc_copy;
      const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
      const uint64_t off_k   = off;
      const uint64_t off_v   = ckpt_align64(off_k + static_cast<uint64_t>(n_full) * layer_data_b);
      uint64_t next_off      = ckpt_align64(off_v + static_cast<uint64_t>(n_full) * layer_data_b);
      uint64_t off_ksc = 0, off_vsc = 0, off_ks = 0, off_vs = 0;
      if (p.kv_dtype == kCkptKvDtypeNvfp4) {
        off_ksc = next_off;
        off_vsc = ckpt_align64(off_ksc + static_cast<uint64_t>(n_full) * layer_bsc_b);
        off_ks  = ckpt_align64(off_vsc + static_cast<uint64_t>(n_full) * layer_bsc_b);
        off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(n_full) * layer_sc_b);
        next_off = ckpt_align64(off_vs + static_cast<uint64_t>(n_full) * layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp8) {
        off_ks  = next_off;
        off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(n_full) * layer_sc_b);
        next_off = ckpt_align64(off_vs + static_cast<uint64_t>(n_full) * layer_sc_b);
      }

      for (size_t i = 0; i < n_full; ++i) {
        const size_t src_off     = static_cast<size_t>(slot_id) * kv_seq     + i * kv_layer;
        const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + i * kv_bsc_layer;
        const size_t src_sc_off  = static_cast<size_t>(slot_id) * kv_sc_seq  + i * kv_sc_layer;
        if (p.kv_dtype == kCkptKvDtypeNvfp4) {
          const uint8_t* pk   = p.is_batch ? (eng->d_b_kv_k_f8   + src_off)     : eng->d_kv_k_f8[i];
          const uint8_t* pv   = p.is_batch ? (eng->d_b_kv_v_f8   + src_off)     : eng->d_kv_v_f8[i];
          const uint8_t* pksc = p.is_batch ? (eng->d_b_kv_ksc_f4 + src_bsc_off) : eng->d_kv_ksc_f4[i];
          const uint8_t* pvsc = p.is_batch ? (eng->d_b_kv_vsc_f4 + src_bsc_off) : eng->d_kv_vsc_f4[i];
          const float*   pks  = p.is_batch ? (eng->d_b_kv_ks_f8  + src_sc_off)  : eng->d_kv_ks_f8[i];
          const float*   pvs  = p.is_batch ? (eng->d_b_kv_vs_f8  + src_sc_off)  : eng->d_kv_vs_f8[i];
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k   + i * layer_data_b, pk,   layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v   + i * layer_data_b, pv,   layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ksc + i * layer_bsc_b,  pksc, layer_bsc_b,  cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vsc + i * layer_bsc_b,  pvsc, layer_bsc_b,  cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ks  + i * layer_sc_b,   pks,  layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vs  + i * layer_sc_b,   pvs,  layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
        } else if (p.kv_dtype == kCkptKvDtypeFp8) {
          const uint8_t* pk  = p.is_batch ? (eng->d_b_kv_k_f8  + src_off)    : eng->d_kv_k_f8[i];
          const uint8_t* pv  = p.is_batch ? (eng->d_b_kv_v_f8  + src_off)    : eng->d_kv_v_f8[i];
          const float*   pks = p.is_batch ? (eng->d_b_kv_ks_f8 + src_sc_off) : eng->d_kv_ks_f8[i];
          const float*   pvs = p.is_batch ? (eng->d_b_kv_vs_f8 + src_sc_off) : eng->d_kv_vs_f8[i];
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k  + i * layer_data_b, pk,  layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v  + i * layer_data_b, pv,  layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ks + i * layer_sc_b,   pks, layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vs + i * layer_sc_b,   pvs, layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
        } else if (p.kv_dtype == kCkptKvDtypeFp16) {
          const __half* pk = p.is_batch ? (eng->d_b_kv_k_h + src_off) : eng->d_kv_k_h[i];
          const __half* pv = p.is_batch ? (eng->d_b_kv_v_h + src_off) : eng->d_kv_v_h[i];
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k + i * layer_data_b, pk, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v + i * layer_data_b, pv, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
        } else {
          const float* pk = p.is_batch ? (eng->d_b_kv_k + src_off) : eng->d_kv_k[i];
          const float* pv = p.is_batch ? (eng->d_b_kv_v + src_off) : eng->d_kv_v[i];
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k + i * layer_data_b, pk, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v + i * layer_data_b, pv, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
        }
      }
      // Zero inter-array alignment gaps
      auto zgap = [&](uint64_t base, uint64_t sz) {
        const uint64_t al = ckpt_align64(base + sz);
        if (al > base + sz) memset(out_buf + base + sz, 0, static_cast<size_t>(al - (base + sz)));
      };
      zgap(off_k, static_cast<uint64_t>(n_full) * layer_data_b);
      zgap(off_v, static_cast<uint64_t>(n_full) * layer_data_b);
      if (p.kv_dtype == kCkptKvDtypeNvfp4) {
        zgap(off_ksc, static_cast<uint64_t>(n_full) * layer_bsc_b);
        zgap(off_vsc, static_cast<uint64_t>(n_full) * layer_bsc_b);
        zgap(off_ks,  static_cast<uint64_t>(n_full) * layer_sc_b);
        zgap(off_vs,  static_cast<uint64_t>(n_full) * layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp8) {
        zgap(off_ks,  static_cast<uint64_t>(n_full) * layer_sc_b);
        zgap(off_vs,  static_cast<uint64_t>(n_full) * layer_sc_b);
      }
      off = next_off;
    }

    // 5. MTP KV + rin_tail
    if (p.flags & kCkptFlagHasMtp) {
      const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
      const size_t layer_bsc_b  = p.kv_bsc_copy;
      const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
      const size_t src_off      = static_cast<size_t>(slot_id) * kv_layer;
      const size_t src_bsc_off  = static_cast<size_t>(slot_id) * kv_bsc_layer;
      const size_t src_sc_off   = static_cast<size_t>(slot_id) * kv_sc_layer;
      auto copy_or_zero_d2h = [&](const void* src_ptr, size_t nbytes) {
        if (src_ptr && nbytes > 0) {
          CUDA_CHECK(cudaMemcpyAsync(out_buf + off, src_ptr, nbytes, cudaMemcpyDeviceToHost, eng->stream));
        } else if (nbytes > 0) {
          memset(out_buf + off, 0, nbytes);
        }
        zero_pad_to(off + nbytes);
      };
      if (p.kv_dtype == kCkptKvDtypeNvfp4) {
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_k_f8   ? eng->d_b_mtp_kv_k_f8   + src_off     : nullptr) : eng->d_mtp_kv_k_f8,   layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_v_f8   ? eng->d_b_mtp_kv_v_f8   + src_off     : nullptr) : eng->d_mtp_kv_v_f8,   layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_ksc_f4 ? eng->d_b_mtp_kv_ksc_f4 + src_bsc_off : nullptr) : eng->d_mtp_kv_ksc_f4, layer_bsc_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_vsc_f4 ? eng->d_b_mtp_kv_vsc_f4 + src_bsc_off : nullptr) : eng->d_mtp_kv_vsc_f4, layer_bsc_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_ks_f8  ? eng->d_b_mtp_kv_ks_f8  + src_sc_off  : nullptr) : eng->d_mtp_kv_ks_f8,  layer_sc_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_vs_f8  ? eng->d_b_mtp_kv_vs_f8  + src_sc_off  : nullptr) : eng->d_mtp_kv_vs_f8,  layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp8) {
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_k_f8  ? eng->d_b_mtp_kv_k_f8  + src_off    : nullptr) : eng->d_mtp_kv_k_f8,  layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_v_f8  ? eng->d_b_mtp_kv_v_f8  + src_off    : nullptr) : eng->d_mtp_kv_v_f8,  layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_ks_f8 ? eng->d_b_mtp_kv_ks_f8 + src_sc_off : nullptr) : eng->d_mtp_kv_ks_f8, layer_sc_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_vs_f8 ? eng->d_b_mtp_kv_vs_f8 + src_sc_off : nullptr) : eng->d_mtp_kv_vs_f8, layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp16) {
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_k_h ? eng->d_b_mtp_kv_k_h + src_off : nullptr) : eng->d_mtp_kv_k_h, layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_v_h ? eng->d_b_mtp_kv_v_h + src_off : nullptr) : eng->d_mtp_kv_v_h, layer_data_b);
      } else {
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_k ? eng->d_b_mtp_kv_k + src_off : nullptr) : eng->d_mtp_kv_k, layer_data_b);
        copy_or_zero_d2h(p.is_batch ? (eng->d_b_mtp_kv_v ? eng->d_b_mtp_kv_v + src_off : nullptr) : eng->d_mtp_kv_v, layer_data_b);
      }
      if (p.tail_rows > 0 && p.hc_dim > 0) {
        const size_t tail_b = static_cast<size_t>(p.tail_rows) * static_cast<size_t>(p.hc_dim) * sizeof(float);
        if (p.is_batch) {
          copy_or_zero_d2h(eng->d_b_mtp_rin_last ? (eng->d_b_mtp_rin_last + static_cast<size_t>(slot_id) * static_cast<size_t>(p.hc_dim)) : nullptr, tail_b);
        } else {
          if (eng->d_mtp_rin_hist) {
            eng->mtp_rin_ring_read_d2h(reinterpret_cast<float*>(out_buf + off), p.mtp_rin_start, p.tail_rows);
          } else {
            memset(out_buf + off, 0, tail_b);
          }
          zero_pad_to(off + tail_b);
        }
      }
    }

    // 6. QSA blk_k + blk_k_L2 + raw_k tail
    if ((p.flags & kCkptFlagHasQsa) && p.qsa_n_full > 0) {
      const size_t max_blks = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
      const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
      const size_t ring_off = p.is_batch
          ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
          : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);

      if (p.qsa_blks > 0) {
        const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
        const int32_t f8_stage_cap = (eng->d_qsa_scores_u != nullptr)
            ? static_cast<int32_t>(std::max<size_t>(1u, (static_cast<size_t>(eng->qsa_score_tile_m) * max_blks) / 128u))
            : 0;
        for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
          uint8_t* dst_fi = out_buf + off + static_cast<size_t>(fi) * per_layer_blk_b;
          if (p.is_batch) {
            const size_t sl_idx = static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi);
            if (eng->qsa_fp8_blkk && eng->d_b_qsa_blk_k_f8 && f8_stage_cap > 0) {
              const uint8_t* src_f8 = eng->d_b_qsa_blk_k_f8 + sl_idx * eng->qsa_fp8_layer_bytes;
              __half* stage_h = reinterpret_cast<__half*>(eng->d_qsa_scores_u);
              for (int32_t b0 = 0; b0 < p.qsa_blks; b0 += f8_stage_cap) {
                const int32_t nb_c = std::min<int32_t>(f8_stage_cap, p.qsa_blks - b0);
                k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, eng->stream>>>(src_f8, stage_h, nb_c, b0);
                CUDA_CHECK(cudaMemcpyAsync(dst_fi + static_cast<size_t>(b0) * 128u * sizeof(uint16_t),
                                           stage_h, static_cast<size_t>(nb_c) * 128u * sizeof(uint16_t),
                                           cudaMemcpyDeviceToHost, eng->stream));
                CUDA_CHECK(cudaStreamSynchronize(eng->stream));
              }
            } else {
              CUDA_CHECK(cudaMemcpyAsync(dst_fi, eng->d_b_qsa_blk_k + sl_idx * max_blks * 128u,
                                         per_layer_blk_b, cudaMemcpyDeviceToHost, eng->stream));
            }
          } else {
            CUDA_CHECK(cudaMemcpyAsync(dst_fi, eng->d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128u,
                                       per_layer_blk_b, cudaMemcpyDeviceToHost, eng->stream));
          }
        }
        zero_pad_to(off + static_cast<uint64_t>(p.qsa_n_full) * per_layer_blk_b);

        if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
          const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(p.qsa_l2_sb_bytes);
          for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
            const uint8_t* src_l2 = p.is_batch
                ? (eng->d_b_qsa_blk_k_l2 + (static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi)) * eng->qsa_l2_layer_bytes)
                : (eng->d_qsa_blk_k_l2 + static_cast<size_t>(fi) * eng->qsa_l2_layer_bytes);
            CUDA_CHECK(cudaMemcpyAsync(out_buf + off + static_cast<size_t>(fi) * per_layer_l2_b,
                                       src_l2, per_layer_l2_b, cudaMemcpyDeviceToHost, eng->stream));
          }
          zero_pad_to(off + static_cast<uint64_t>(p.qsa_n_full) * per_layer_l2_b);
        }
      }

      const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
      for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
        const __half* src_raw = p.is_batch
            ? (eng->d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi)) * kBatchQsaRawRing * 128u + ring_off)
            : (eng->d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128u + ring_off);
        CUDA_CHECK(cudaMemcpyAsync(out_buf + off + static_cast<size_t>(fi) * per_layer_raw_b,
                                   src_raw, per_layer_raw_b, cudaMemcpyDeviceToHost, eng->stream));
      }
      zero_pad_to(off + static_cast<uint64_t>(p.qsa_n_full) * per_layer_raw_b);
    }

    // 7. DFlash2 KV + DynCtx
    if ((p.flags & kCkptFlagHasDf2) && p.df2_elems > 0) {
      const uint64_t df2_b = p.df2_elems * sizeof(uint16_t);
      uint16_t* dst_kc = reinterpret_cast<uint16_t*>(out_buf + off);
      const uint64_t off_vc = ckpt_align64(off + df2_b);
      if (off_vc > off + df2_b) memset(out_buf + off + df2_b, 0, static_cast<size_t>(off_vc - (off + df2_b)));
      uint16_t* dst_vc = reinterpret_cast<uint16_t*>(out_buf + off_vc);
      int32_t out_klen = 0, out_rows = 0;
      if (p.is_batch) {
        eng->df2.snapshot_slot_kv_d2h(slot_id, dst_kc, dst_vc, out_klen, out_rows, eng->stream);
      } else {
        eng->df2.snapshot_single_kv_d2h(dst_kc, dst_vc, out_klen, out_rows, eng->stream);
      }
      hdr.df2_kv_len = out_klen;
      hdr.df2_rows   = out_rows;
      off = off_vc;
      zero_pad_to(off + df2_b);
    }
    if (p.flags & kCkptFlagHasDf2DynCtx) {
      const int32_t dyn_sid = p.is_batch ? slot_id : Qwen38Engine::kDf2SingleDynSlot;
      const size_t dyn_b = static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t);
      CUDA_CHECK(cudaMemcpyAsync(out_buf + off,
                                 eng->d_df2_dyn_ctx_ids + static_cast<size_t>(dyn_sid) * kDf2DynCtxMax,
                                 dyn_b, cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(&hdr.df2_dyn_ctx_cnt, eng->d_df2_dyn_ctx_cnt + dyn_sid,
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(&hdr.df2_dyn_ctx_cursor, eng->d_df2_dyn_ctx_cursor + dyn_sid,
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      zero_pad_to(off + dyn_b);
    }

    // 8. Looped-core extra passes
    if ((p.flags & kCkptFlagHasLoopExtra) && p.loop_n_extra > 0) {
      const size_t lc_seq   = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_c_layer;
      const size_t ls_seq   = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_s_layer;
      const size_t lkv_seq  = static_cast<size_t>(p.loop_n_core_full) * kv_layer;
      const size_t lbsc_seq = static_cast<size_t>(p.loop_n_core_full) * kv_bsc_layer;
      const size_t lsc_seq  = static_cast<size_t>(p.loop_n_core_full) * kv_sc_layer;
      const size_t max_blks = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
      const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
      const size_t ring_off = p.is_batch
          ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
          : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);

      for (int32_t ep = 0; ep < p.loop_n_extra; ++ep) {
        if (p.loop_n_core_lin > 0) {
          const size_t cb = lc_seq * sizeof(float);
          const size_t sb = ls_seq * sizeof(__nv_bfloat16);
          if (p.is_batch) {
            const auto& lb = eng->loop_batch_state[ep];
            CUDA_CHECK(cudaMemcpyAsync(out_buf + off, lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq, cb, cudaMemcpyDeviceToHost, eng->stream));
            zero_pad_to(off + cb);
            CUDA_CHECK(cudaMemcpyAsync(out_buf + off, lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq, sb, cudaMemcpyDeviceToHost, eng->stream));
            zero_pad_to(off + sb);
          } else {
            const auto& ls = eng->loop_single_state[ep];
            CUDA_CHECK(cudaMemcpyAsync(out_buf + off, ls.d_gdn_conv_raw, cb, cudaMemcpyDeviceToHost, eng->stream));
            zero_pad_to(off + cb);
            CUDA_CHECK(cudaMemcpyAsync(out_buf + off, ls.d_gdn_S_raw, sb, cudaMemcpyDeviceToHost, eng->stream));
            zero_pad_to(off + sb);
          }
        }
        if (p.loop_n_core_full > 0) {
          const size_t nf_ep = static_cast<size_t>(p.loop_n_core_full);
          const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
          const size_t layer_bsc_b  = p.kv_bsc_copy;
          const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
          const uint64_t off_k = off;
          const uint64_t off_v = ckpt_align64(off_k + static_cast<uint64_t>(nf_ep) * layer_data_b);
          uint64_t next_off    = ckpt_align64(off_v + static_cast<uint64_t>(nf_ep) * layer_data_b);
          uint64_t off_ksc = 0, off_vsc = 0, off_ks = 0, off_vs = 0;
          if (p.kv_dtype == kCkptKvDtypeNvfp4) {
            off_ksc = next_off;
            off_vsc = ckpt_align64(off_ksc + static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            off_ks  = ckpt_align64(off_vsc + static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(nf_ep) * layer_sc_b);
            next_off = ckpt_align64(off_vs + static_cast<uint64_t>(nf_ep) * layer_sc_b);
          } else if (p.kv_dtype == kCkptKvDtypeFp8) {
            off_ks  = next_off;
            off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(nf_ep) * layer_sc_b);
            next_off = ckpt_align64(off_vs + static_cast<uint64_t>(nf_ep) * layer_sc_b);
          }
          for (size_t j = 0; j < nf_ep; ++j) {
            const size_t fi = static_cast<size_t>(eng->loop_core_full_first) + j;
            const size_t src_off     = static_cast<size_t>(slot_id) * lkv_seq  + j * kv_layer;
            const size_t src_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + j * kv_bsc_layer;
            const size_t src_sc_off  = static_cast<size_t>(slot_id) * lsc_seq  + j * kv_sc_layer;
            if (p.kv_dtype == kCkptKvDtypeNvfp4) {
              const uint8_t* pk   = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_f8   + src_off)     : eng->loop_single_state[ep].d_kv_k_f8[fi];
              const uint8_t* pv   = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_f8   + src_off)     : eng->loop_single_state[ep].d_kv_v_f8[fi];
              const uint8_t* pksc = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_ksc_f4 + src_bsc_off) : eng->loop_single_state[ep].d_kv_ksc_f4[fi];
              const uint8_t* pvsc = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_vsc_f4 + src_bsc_off) : eng->loop_single_state[ep].d_kv_vsc_f4[fi];
              const float*   pks  = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_ks_f8  + src_sc_off)  : eng->loop_single_state[ep].d_kv_ks_f8[fi];
              const float*   pvs  = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_vs_f8  + src_sc_off)  : eng->loop_single_state[ep].d_kv_vs_f8[fi];
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k   + j * layer_data_b, pk,   layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v   + j * layer_data_b, pv,   layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ksc + j * layer_bsc_b,  pksc, layer_bsc_b,  cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vsc + j * layer_bsc_b,  pvsc, layer_bsc_b,  cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ks  + j * layer_sc_b,   pks,  layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vs  + j * layer_sc_b,   pvs,  layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
            } else if (p.kv_dtype == kCkptKvDtypeFp8) {
              const uint8_t* pk  = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_f8  + src_off)    : eng->loop_single_state[ep].d_kv_k_f8[fi];
              const uint8_t* pv  = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_f8  + src_off)    : eng->loop_single_state[ep].d_kv_v_f8[fi];
              const float*   pks = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_ks_f8 + src_sc_off) : eng->loop_single_state[ep].d_kv_ks_f8[fi];
              const float*   pvs = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_vs_f8 + src_sc_off) : eng->loop_single_state[ep].d_kv_vs_f8[fi];
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k  + j * layer_data_b, pk,  layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v  + j * layer_data_b, pv,  layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_ks + j * layer_sc_b,   pks, layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_vs + j * layer_sc_b,   pvs, layer_sc_b,   cudaMemcpyDeviceToHost, eng->stream));
            } else if (p.kv_dtype == kCkptKvDtypeFp16) {
              const __half* pk = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_h + src_off) : eng->loop_single_state[ep].d_kv_k_h[fi];
              const __half* pv = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_h + src_off) : eng->loop_single_state[ep].d_kv_v_h[fi];
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k + j * layer_data_b, pk, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v + j * layer_data_b, pv, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
            } else {
              const float* pk = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k + src_off) : eng->loop_single_state[ep].d_kv_k[fi];
              const float* pv = p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v + src_off) : eng->loop_single_state[ep].d_kv_v[fi];
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_k + j * layer_data_b, pk, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
              CUDA_CHECK(cudaMemcpyAsync(out_buf + off_v + j * layer_data_b, pv, layer_data_b, cudaMemcpyDeviceToHost, eng->stream));
            }
          }
          auto zgap_ep = [&](uint64_t base, uint64_t sz) {
            const uint64_t al = ckpt_align64(base + sz);
            if (al > base + sz) memset(out_buf + base + sz, 0, static_cast<size_t>(al - (base + sz)));
          };
          zgap_ep(off_k, static_cast<uint64_t>(nf_ep) * layer_data_b);
          zgap_ep(off_v, static_cast<uint64_t>(nf_ep) * layer_data_b);
          if (p.kv_dtype == kCkptKvDtypeNvfp4) {
            zgap_ep(off_ksc, static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            zgap_ep(off_vsc, static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            zgap_ep(off_ks,  static_cast<uint64_t>(nf_ep) * layer_sc_b);
            zgap_ep(off_vs,  static_cast<uint64_t>(nf_ep) * layer_sc_b);
          } else if (p.kv_dtype == kCkptKvDtypeFp8) {
            zgap_ep(off_ks,  static_cast<uint64_t>(nf_ep) * layer_sc_b);
            zgap_ep(off_vs,  static_cast<uint64_t>(nf_ep) * layer_sc_b);
          }
          off = next_off;

          if (p.flags & kCkptFlagHasQsa) {
            if (p.qsa_blks > 0) {
              const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
              const int32_t f8_stage_cap = (eng->d_qsa_scores_u != nullptr)
                  ? static_cast<int32_t>(std::max<size_t>(1u, (static_cast<size_t>(eng->qsa_score_tile_m) * max_blks) / 128u))
                  : 0;
              for (size_t j = 0; j < nf_ep; ++j) {
                uint8_t* dst_j = out_buf + off + j * per_layer_blk_b;
                if (p.is_batch) {
                  const auto& lb = eng->loop_batch_state[ep];
                  const size_t sl_idx = static_cast<size_t>(slot_id) * nf_ep + j;
                  if (eng->qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 && f8_stage_cap > 0) {
                    const uint8_t* src_f8 = lb.d_b_qsa_blk_k_f8 + sl_idx * eng->qsa_fp8_layer_bytes;
                    __half* stage_h = reinterpret_cast<__half*>(eng->d_qsa_scores_u);
                    for (int32_t b0 = 0; b0 < p.qsa_blks; b0 += f8_stage_cap) {
                      const int32_t nb_c = std::min<int32_t>(f8_stage_cap, p.qsa_blks - b0);
                      k_qsa_fp8_to_fp16_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, eng->stream>>>(src_f8, stage_h, nb_c, b0);
                      CUDA_CHECK(cudaMemcpyAsync(dst_j + static_cast<size_t>(b0) * 128u * sizeof(uint16_t),
                                                 stage_h, static_cast<size_t>(nb_c) * 128u * sizeof(uint16_t),
                                                 cudaMemcpyDeviceToHost, eng->stream));
                      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                    }
                  } else if (lb.d_b_qsa_blk_k) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_j, lb.d_b_qsa_blk_k + sl_idx * max_blks * 128u,
                                               per_layer_blk_b, cudaMemcpyDeviceToHost, eng->stream));
                  } else {
                    memset(dst_j, 0, per_layer_blk_b);
                  }
                } else {
                  const auto& ls = eng->loop_single_state[ep];
                  if (ls.d_qsa_blk_k) {
                    CUDA_CHECK(cudaMemcpyAsync(dst_j, ls.d_qsa_blk_k + j * max_blks * 128u,
                                               per_layer_blk_b, cudaMemcpyDeviceToHost, eng->stream));
                  } else {
                    memset(dst_j, 0, per_layer_blk_b);
                  }
                }
              }
              zero_pad_to(off + static_cast<uint64_t>(nf_ep) * per_layer_blk_b);

              if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
                const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(p.qsa_l2_sb_bytes);
                for (size_t j = 0; j < nf_ep; ++j) {
                  const uint8_t* src_l2 = p.is_batch
                      ? (eng->loop_batch_state[ep].d_b_qsa_blk_k_l2 ? (eng->loop_batch_state[ep].d_b_qsa_blk_k_l2 + (static_cast<size_t>(slot_id) * nf_ep + j) * eng->qsa_l2_layer_bytes) : nullptr)
                      : (eng->loop_single_state[ep].d_qsa_blk_k_l2 ? (eng->loop_single_state[ep].d_qsa_blk_k_l2 + j * eng->qsa_l2_layer_bytes) : nullptr);
                  if (src_l2) {
                    CUDA_CHECK(cudaMemcpyAsync(out_buf + off + j * per_layer_l2_b, src_l2, per_layer_l2_b, cudaMemcpyDeviceToHost, eng->stream));
                  } else {
                    memset(out_buf + off + j * per_layer_l2_b, 0, per_layer_l2_b);
                  }
                }
                zero_pad_to(off + static_cast<uint64_t>(nf_ep) * per_layer_l2_b);
              }
            }
            const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
            for (size_t j = 0; j < nf_ep; ++j) {
              const __half* src_raw = p.is_batch
                  ? (eng->loop_batch_state[ep].d_b_qsa_raw_k ? (eng->loop_batch_state[ep].d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * nf_ep + j) * kBatchQsaRawRing * 128u + ring_off) : nullptr)
                  : (eng->loop_single_state[ep].d_qsa_raw_k ? (eng->loop_single_state[ep].d_qsa_raw_k + j * kQsaRawRing * 128u + ring_off) : nullptr);
              if (src_raw) {
                CUDA_CHECK(cudaMemcpyAsync(out_buf + off + j * per_layer_raw_b, src_raw, per_layer_raw_b, cudaMemcpyDeviceToHost, eng->stream));
              } else {
                memset(out_buf + off + j * per_layer_raw_b, 0, per_layer_raw_b);
              }
            }
            zero_pad_to(off + static_cast<uint64_t>(nf_ep) * per_layer_raw_b);
          }
        }
      }
    }

    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  } else
#endif
  {
    // Pure CPU export path (FP32 KV + FP32 GDN S)
    if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0) {
      const float* src = p.is_batch
          ? eng->cpu_slots[static_cast<size_t>(slot_id)].ple_conv.data()
          : eng->cpu_ple_conv_state.data();
      memcpy(out_buf + off, src, p.ple_elems * sizeof(float));
      zero_pad_to(off + p.ple_elems * sizeof(float));
    }
    if (p.gdn_c_seq > 0) {
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        const float* src = p.is_batch
            ? eng->cpu_slots[static_cast<size_t>(slot_id)].gdn_conv[static_cast<size_t>(i)].data()
            : eng->cpu_gdn_conv[static_cast<size_t>(i)].data();
        memcpy(out_buf + off + static_cast<size_t>(i) * p.gdn_c_layer * sizeof(float), src, p.gdn_c_layer * sizeof(float));
      }
      zero_pad_to(off + p.gdn_c_seq * sizeof(float));
    }
    if (p.gdn_s_seq > 0) {
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        const float* src = p.is_batch
            ? eng->cpu_slots[static_cast<size_t>(slot_id)].gdn_S[static_cast<size_t>(i)].data()
            : eng->cpu_gdn_S[static_cast<size_t>(i)].data();
        memcpy(out_buf + off + static_cast<size_t>(i) * p.gdn_s_layer * sizeof(float), src, p.gdn_s_layer * sizeof(float));
      }
      zero_pad_to(off + p.gdn_s_seq * sizeof(float));
    }
    const size_t n_full = static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full));
    const size_t layer_b = p.kv_copy * sizeof(float);
    for (size_t i = 0; i < n_full; ++i) {
      const float* pk = p.is_batch
          ? eng->cpu_slots[static_cast<size_t>(slot_id)].kv_k[i].data()
          : eng->cpu_kv_k[i].data();
      memcpy(out_buf + off + i * layer_b, pk, layer_b);
    }
    zero_pad_to(off + static_cast<uint64_t>(n_full) * layer_b);
    for (size_t i = 0; i < n_full; ++i) {
      const float* pv = p.is_batch
          ? eng->cpu_slots[static_cast<size_t>(slot_id)].kv_v[i].data()
          : eng->cpu_kv_v[i].data();
      memcpy(out_buf + off + i * layer_b, pv, layer_b);
    }
    zero_pad_to(off + static_cast<uint64_t>(n_full) * layer_b);
    if (p.flags & kCkptFlagHasMtp) {
      const float* mk = p.is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_k.data() : eng->cpu_mtp_kv_k.data();
      const float* mv = p.is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_v.data() : eng->cpu_mtp_kv_v.data();
      memcpy(out_buf + off, mk, layer_b); zero_pad_to(off + layer_b);
      memcpy(out_buf + off, mv, layer_b); zero_pad_to(off + layer_b);
      if (p.tail_rows > 0 && p.hc_dim > 0) {
        const size_t row_b = static_cast<size_t>(p.hc_dim) * sizeof(float);
        if (p.is_batch) {
          memcpy(out_buf + off, eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_rin_last.data(), row_b);
          zero_pad_to(off + row_b);
        } else {
          for (int32_t r = 0; r < p.tail_rows; ++r) {
            const int32_t pos = p.mtp_rin_start + r;
            if (pos >= 0 && static_cast<size_t>(pos) < eng->cpu_mtp_rin_hist.size() &&
                static_cast<int32_t>(eng->cpu_mtp_rin_hist[static_cast<size_t>(pos)].size()) == p.hc_dim) {
              memcpy(out_buf + off + static_cast<size_t>(r) * row_b, eng->cpu_mtp_rin_hist[static_cast<size_t>(pos)].data(), row_b);
            } else {
              memset(out_buf + off + static_cast<size_t>(r) * row_b, 0, row_b);
            }
          }
          zero_pad_to(off + static_cast<uint64_t>(p.tail_rows) * row_b);
        }
      }
    }
  }

  if (off != p.total_bytes) {
    fprintf(stderr, "[STRATA-CKPT] ERROR: export byte mismatch (written=%llu, planned=%llu)\n",
            static_cast<unsigned long long>(off), static_cast<unsigned long long>(p.total_bytes));
    return -4;
  }
  memcpy(out_buf, &hdr, sizeof(hdr));
  return static_cast<int64_t>(off);
}

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
// Direct GPU-gathered NTLK exporter: keeps all device-resident GDN/KV/QSA/DF2
// sections in VRAM via D2D gather and compresses directly into out_buf without
// allocating or bouncing the full raw NTST0001 buffer through host RAM.
// Returns >= 0 (bytes written), -3 (buf small), -4/-5 (error), or kGatherFallback.
static constexpr int64_t kCkptGatherFallback = -1000;

static inline int64_t strata_slot_export_gpu_gathered_impl(
    Qwen38Engine* eng,
    int32_t slot_id,
    const ckpt_detail::Plan& p,
    uint8_t* out_buf,
    int64_t buf_cap) {
  if (!eng || !out_buf || buf_cap <= 0 || !p.valid || !p.use_cuda) {
    return kCkptGatherFallback;
  }
  // QSA FP8 blk_k requires per-tile FP8->FP16 kernel conversion; fall back cleanly.
  if ((p.flags & kCkptFlagHasQsa) != 0u && p.qsa_blks > 0 && p.is_batch && eng->qsa_fp8_blkk) {
    return kCkptGatherFallback;
  }

  StrataCkptPayloadHeader hdr = init_ckpt_payload_header(eng, slot_id, p);

  // Build contiguous host prefix: [StrataCkptPayloadHeader | tok_hist | mtp_tok_hist]
  // with exact 64-byte zero padding matching strata_slot_export_raw_ntst_impl.
  uint64_t prefix_bytes = ckpt_align64(sizeof(StrataCkptPayloadHeader));
  if (p.tok_hist_len > 0u) {
    prefix_bytes = ckpt_align64(prefix_bytes + static_cast<uint64_t>(p.tok_hist_len) * sizeof(int32_t));
  }
  if (p.mtp_tok_hist_len > 0u) {
    prefix_bytes = ckpt_align64(prefix_bytes + static_cast<uint64_t>(p.mtp_tok_hist_len) * sizeof(int32_t));
  }

  std::vector<uint8_t> h_prefix(static_cast<size_t>(prefix_bytes), 0u);
  uint64_t off = ckpt_align64(sizeof(StrataCkptPayloadHeader));
  if (p.tok_hist_len > 0u) {
    const int32_t* src = p.is_batch
        ? eng->slot_tok_hists[static_cast<size_t>(slot_id)].data()
        : eng->tok_hist.data();
    const size_t nbytes = static_cast<size_t>(p.tok_hist_len) * sizeof(int32_t);
    memcpy(h_prefix.data() + off, src, nbytes);
    off = ckpt_align64(off + nbytes);
  }
  if (p.mtp_tok_hist_len > 0u) {
    const int32_t* src = p.is_batch
        ? eng->slot_suffix_caches[static_cast<size_t>(slot_id)].cur_toks.data()
        : eng->mtp_tok_hist.data();
    const size_t nbytes = static_cast<size_t>(p.mtp_tok_hist_len) * sizeof(int32_t);
    memcpy(h_prefix.data() + off, src, nbytes);
    off = ckpt_align64(off + nbytes);
  }

  if (eng->batch_async_tail_pending) {
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
    eng->batch_async_tail_pending = false;
  }

  // Flush deferred GDN updates and fetch tiny scalar metadata (<= 12 bytes total)
  // needed to finalize header fields and select the active GDN ping-pong bank.
  int32_t cur_gdn_buf = 0;
  bool need_scalar_sync = false;
  if (p.is_batch) {
    eng->flush_pending_gdn_slot(slot_id);
    if (eng->d_b_gdn_S_buf_idx && eng->d_b_gdn_S_bak) {
      CUDA_CHECK(cudaMemcpyAsync(&cur_gdn_buf, eng->d_b_gdn_S_buf_idx + slot_id,
                                 sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      need_scalar_sync = true;
    }
  }
  if (p.flags & kCkptFlagHasDf2DynCtx) {
    const int32_t dyn_sid = p.is_batch ? slot_id : Qwen38Engine::kDf2SingleDynSlot;
    CUDA_CHECK(cudaMemcpyAsync(&hdr.df2_dyn_ctx_cnt, eng->d_df2_dyn_ctx_cnt + dyn_sid,
                               sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(&hdr.df2_dyn_ctx_cursor, eng->d_df2_dyn_ctx_cursor + dyn_sid,
                               sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
    need_scalar_sync = true;
  }
  if (need_scalar_sync) {
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  }

  std::vector<neutr_kv_codec::DeviceCopyOp> ops;
  ops.reserve(256u);

  auto ensure_zero64 = [&]() -> bool {
    if (eng->d_ckpt_zero64 != nullptr) return true;
    if (cudaMalloc(&eng->d_ckpt_zero64, kCkptSectionAlign) != cudaSuccess ||
        eng->d_ckpt_zero64 == nullptr) {
      eng->d_ckpt_zero64 = nullptr;
      return false;
    }
    if (cudaMemsetAsync(eng->d_ckpt_zero64, 0, kCkptSectionAlign, eng->stream) != cudaSuccess) {
      (void)cudaFree(eng->d_ckpt_zero64);
      eng->d_ckpt_zero64 = nullptr;
      return false;
    }
    return true;
  };

  auto push_op = [&](const void* d_ptr, uint64_t bytes) -> bool {
    if (bytes == 0u) return true;
    if (d_ptr == nullptr) return false;
    ops.push_back(neutr_kv_codec::DeviceCopyOp{d_ptr, off, bytes});
    off += bytes;
    return true;
  };

  auto push_pad64 = [&]() -> bool {
    const uint64_t aligned = ckpt_align64(off);
    if (aligned > off) {
      if (!ensure_zero64()) return false;
      ops.push_back(neutr_kv_codec::DeviceCopyOp{eng->d_ckpt_zero64, off, aligned - off});
      off = aligned;
    }
    return true;
  };

  const size_t kv_layer     = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * p.kv_hd_data;
  const size_t kv_seq       = static_cast<size_t>(eng->cfg.n_full) * kv_layer;
  const size_t kv_bsc_layer = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * static_cast<size_t>(eng->cfg.head_dim >> 4);
  const size_t kv_bsc_seq   = static_cast<size_t>(eng->cfg.n_full) * kv_bsc_layer;
  const size_t kv_sc_layer  = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads);
  const size_t kv_sc_seq    = static_cast<size_t>(eng->cfg.n_full) * kv_sc_layer;

  // 2. PLE conv state
  if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0u) {
    const size_t ple_b = p.ple_elems * sizeof(float);
    const void* ple_ptr = p.is_batch
        ? (eng->d_b_ple_conv ? static_cast<const void*>(eng->d_b_ple_conv + static_cast<size_t>(slot_id) * p.ple_elems) : nullptr)
        : static_cast<const void*>(eng->d_ple_conv_state);
    if (!push_op(ple_ptr, ple_b) || !push_pad64()) return kCkptGatherFallback;
  }

  // 3. GDN conv + S
  if (p.is_batch) {
    const __nv_bfloat16* src_gdn_S_pool = ((cur_gdn_buf & 1) && eng->d_b_gdn_S_bak) ? eng->d_b_gdn_S_bak : eng->d_b_gdn_S;
    if (p.gdn_c_seq > 0u) {
      const size_t b = p.gdn_c_seq * sizeof(float);
      const void* ptr = eng->d_b_gdn_conv ? static_cast<const void*>(eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * p.gdn_c_seq) : nullptr;
      if (!push_op(ptr, b) || !push_pad64()) return kCkptGatherFallback;
    }
    if (p.gdn_s_seq > 0u) {
      const size_t b = p.gdn_s_seq * sizeof(__nv_bfloat16);
      const void* ptr = src_gdn_S_pool ? static_cast<const void*>(src_gdn_S_pool + static_cast<size_t>(slot_id) * p.gdn_s_seq) : nullptr;
      if (!push_op(ptr, b) || !push_pad64()) return kCkptGatherFallback;
    }
  } else {
    if (p.gdn_c_seq > 0u) {
      const size_t lb = p.gdn_c_layer * sizeof(float);
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        if (!push_op(eng->d_gdn_conv[static_cast<size_t>(i)], lb)) return kCkptGatherFallback;
      }
      if (!push_pad64()) return kCkptGatherFallback;
    }
    if (p.gdn_s_seq > 0u) {
      const size_t lb = p.gdn_s_layer * sizeof(__nv_bfloat16);
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        if (!push_op(eng->d_gdn_S[static_cast<size_t>(i)], lb)) return kCkptGatherFallback;
      }
      if (!push_pad64()) return kCkptGatherFallback;
    }
  }

  // Helper emitting a contiguous layer group [K | V | (ksc_f4 | vsc_f4) | (ks_f8 | vs_f8)] in strict raw_off order.
  auto push_kv_layers = [&](size_t n_layers, auto&& get_k, auto&& get_v,
                            auto&& get_ksc, auto&& get_vsc, auto&& get_ks, auto&& get_vs) -> bool {
    if (n_layers == 0u || p.kv_copy == 0u) return true;
    const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
    const size_t layer_bsc_b  = p.kv_bsc_copy;
    const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
    for (size_t i = 0; i < n_layers; ++i) {
      if (!push_op(get_k(i), layer_data_b)) return false;
    }
    if (!push_pad64()) return false;
    for (size_t i = 0; i < n_layers; ++i) {
      if (!push_op(get_v(i), layer_data_b)) return false;
    }
    if (!push_pad64()) return false;
    if (p.kv_dtype == kCkptKvDtypeNvfp4) {
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_ksc(i), layer_bsc_b)) return false;
      }
      if (!push_pad64()) return false;
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_vsc(i), layer_bsc_b)) return false;
      }
      if (!push_pad64()) return false;
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_ks(i), layer_sc_b)) return false;
      }
      if (!push_pad64()) return false;
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_vs(i), layer_sc_b)) return false;
      }
      if (!push_pad64()) return false;
    } else if (p.kv_dtype == kCkptKvDtypeFp8) {
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_ks(i), layer_sc_b)) return false;
      }
      if (!push_pad64()) return false;
      for (size_t i = 0; i < n_layers; ++i) {
        if (!push_op(get_vs(i), layer_sc_b)) return false;
      }
      if (!push_pad64()) return false;
    }
    return true;
  };

  // 4. Full-attention KV pages
  const size_t n_full = static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full));
  if (n_full > 0u && p.kv_copy > 0u) {
    auto get_k = [&](size_t i) -> const void* {
      const size_t src_off = static_cast<size_t>(slot_id) * kv_seq + i * kv_layer;
      if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
        return p.is_batch ? (eng->d_b_kv_k_f8 ? eng->d_b_kv_k_f8 + src_off : nullptr) : eng->d_kv_k_f8[i];
      }
      if (p.kv_dtype == kCkptKvDtypeFp16) {
        return p.is_batch ? (eng->d_b_kv_k_h ? eng->d_b_kv_k_h + src_off : nullptr) : eng->d_kv_k_h[i];
      }
      return p.is_batch ? (eng->d_b_kv_k ? eng->d_b_kv_k + src_off : nullptr) : eng->d_kv_k[i];
    };
    auto get_v = [&](size_t i) -> const void* {
      const size_t src_off = static_cast<size_t>(slot_id) * kv_seq + i * kv_layer;
      if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
        return p.is_batch ? (eng->d_b_kv_v_f8 ? eng->d_b_kv_v_f8 + src_off : nullptr) : eng->d_kv_v_f8[i];
      }
      if (p.kv_dtype == kCkptKvDtypeFp16) {
        return p.is_batch ? (eng->d_b_kv_v_h ? eng->d_b_kv_v_h + src_off : nullptr) : eng->d_kv_v_h[i];
      }
      return p.is_batch ? (eng->d_b_kv_v ? eng->d_b_kv_v + src_off : nullptr) : eng->d_kv_v[i];
    };
    auto get_ksc = [&](size_t i) -> const void* {
      const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + i * kv_bsc_layer;
      return p.is_batch ? (eng->d_b_kv_ksc_f4 ? eng->d_b_kv_ksc_f4 + src_bsc_off : nullptr) : eng->d_kv_ksc_f4[i];
    };
    auto get_vsc = [&](size_t i) -> const void* {
      const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + i * kv_bsc_layer;
      return p.is_batch ? (eng->d_b_kv_vsc_f4 ? eng->d_b_kv_vsc_f4 + src_bsc_off : nullptr) : eng->d_kv_vsc_f4[i];
    };
    auto get_ks = [&](size_t i) -> const void* {
      const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_seq + i * kv_sc_layer;
      return p.is_batch ? (eng->d_b_kv_ks_f8 ? eng->d_b_kv_ks_f8 + src_sc_off : nullptr) : eng->d_kv_ks_f8[i];
    };
    auto get_vs = [&](size_t i) -> const void* {
      const size_t src_sc_off = static_cast<size_t>(slot_id) * kv_sc_seq + i * kv_sc_layer;
      return p.is_batch ? (eng->d_b_kv_vs_f8 ? eng->d_b_kv_vs_f8 + src_sc_off : nullptr) : eng->d_kv_vs_f8[i];
    };
    if (!push_kv_layers(n_full, get_k, get_v, get_ksc, get_vsc, get_ks, get_vs)) {
      return kCkptGatherFallback;
    }
  }

  // 5. MTP KV + rin_tail
  if (p.flags & kCkptFlagHasMtp) {
    const size_t src_off     = static_cast<size_t>(slot_id) * kv_layer;
    const size_t src_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_layer;
    const size_t src_sc_off  = static_cast<size_t>(slot_id) * kv_sc_layer;
    auto mtp_k = [&](size_t) -> const void* {
      if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
        return p.is_batch ? (eng->d_b_mtp_kv_k_f8 ? eng->d_b_mtp_kv_k_f8 + src_off : nullptr) : eng->d_mtp_kv_k_f8;
      }
      if (p.kv_dtype == kCkptKvDtypeFp16) {
        return p.is_batch ? (eng->d_b_mtp_kv_k_h ? eng->d_b_mtp_kv_k_h + src_off : nullptr) : eng->d_mtp_kv_k_h;
      }
      return p.is_batch ? (eng->d_b_mtp_kv_k ? eng->d_b_mtp_kv_k + src_off : nullptr) : eng->d_mtp_kv_k;
    };
    auto mtp_v = [&](size_t) -> const void* {
      if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
        return p.is_batch ? (eng->d_b_mtp_kv_v_f8 ? eng->d_b_mtp_kv_v_f8 + src_off : nullptr) : eng->d_mtp_kv_v_f8;
      }
      if (p.kv_dtype == kCkptKvDtypeFp16) {
        return p.is_batch ? (eng->d_b_mtp_kv_v_h ? eng->d_b_mtp_kv_v_h + src_off : nullptr) : eng->d_mtp_kv_v_h;
      }
      return p.is_batch ? (eng->d_b_mtp_kv_v ? eng->d_b_mtp_kv_v + src_off : nullptr) : eng->d_mtp_kv_v;
    };
    auto mtp_ksc = [&](size_t) -> const void* {
      return p.is_batch ? (eng->d_b_mtp_kv_ksc_f4 ? eng->d_b_mtp_kv_ksc_f4 + src_bsc_off : nullptr) : eng->d_mtp_kv_ksc_f4;
    };
    auto mtp_vsc = [&](size_t) -> const void* {
      return p.is_batch ? (eng->d_b_mtp_kv_vsc_f4 ? eng->d_b_mtp_kv_vsc_f4 + src_bsc_off : nullptr) : eng->d_mtp_kv_vsc_f4;
    };
    auto mtp_ks = [&](size_t) -> const void* {
      return p.is_batch ? (eng->d_b_mtp_kv_ks_f8 ? eng->d_b_mtp_kv_ks_f8 + src_sc_off : nullptr) : eng->d_mtp_kv_ks_f8;
    };
    auto mtp_vs = [&](size_t) -> const void* {
      return p.is_batch ? (eng->d_b_mtp_kv_vs_f8 ? eng->d_b_mtp_kv_vs_f8 + src_sc_off : nullptr) : eng->d_mtp_kv_vs_f8;
    };
    if (!push_kv_layers(1u, mtp_k, mtp_v, mtp_ksc, mtp_vsc, mtp_ks, mtp_vs)) {
      return kCkptGatherFallback;
    }
    if (p.tail_rows > 0 && p.hc_dim > 0) {
      const size_t tail_b = static_cast<size_t>(p.tail_rows) * static_cast<size_t>(p.hc_dim) * sizeof(float);
      if (p.is_batch) {
        const void* ptr = eng->d_b_mtp_rin_last
            ? static_cast<const void*>(eng->d_b_mtp_rin_last + static_cast<size_t>(slot_id) * static_cast<size_t>(p.hc_dim))
            : nullptr;
        if (!push_op(ptr, tail_b) || !push_pad64()) return kCkptGatherFallback;
      } else {
        if (!eng->d_mtp_rin_hist || p.mtp_rin_start < 0 || p.tail_rows > Qwen38Engine::kMtpRinRing) {
          return kCkptGatherFallback;
        }
        const int32_t idx0  = p.mtp_rin_start % Qwen38Engine::kMtpRinRing;
        const int32_t first = std::min<int32_t>(p.tail_rows, Qwen38Engine::kMtpRinRing - idx0);
        const size_t  b1    = static_cast<size_t>(first) * static_cast<size_t>(p.hc_dim) * sizeof(float);
        if (!push_op(eng->d_mtp_rin_hist + static_cast<size_t>(idx0) * static_cast<size_t>(p.hc_dim), b1)) {
          return kCkptGatherFallback;
        }
        if (p.tail_rows > first) {
          const size_t b2 = static_cast<size_t>(p.tail_rows - first) * static_cast<size_t>(p.hc_dim) * sizeof(float);
          if (!push_op(eng->d_mtp_rin_hist, b2)) return kCkptGatherFallback;
        }
        if (!push_pad64()) return kCkptGatherFallback;
      }
    }
  }

  // 6. QSA blk_k + blk_k_L2 + raw_k tail
  if ((p.flags & kCkptFlagHasQsa) && p.qsa_n_full > 0) {
    const size_t max_blks   = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
    const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
    const size_t ring_off   = p.is_batch
        ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
        : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);

    if (p.qsa_blks > 0) {
      const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
      for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
        const void* src_blk = nullptr;
        if (p.is_batch) {
          const size_t sl_idx = static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi);
          src_blk = eng->d_b_qsa_blk_k ? static_cast<const void*>(eng->d_b_qsa_blk_k + sl_idx * max_blks * 128u) : nullptr;
        } else {
          src_blk = eng->d_qsa_blk_k ? static_cast<const void*>(eng->d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128u) : nullptr;
        }
        if (!push_op(src_blk, per_layer_blk_b)) return kCkptGatherFallback;
      }
      if (!push_pad64()) return kCkptGatherFallback;

      if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
        const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(p.qsa_l2_sb_bytes);
        for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
          const void* src_l2 = p.is_batch
              ? (eng->d_b_qsa_blk_k_l2 ? static_cast<const void*>(eng->d_b_qsa_blk_k_l2 + (static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi)) * eng->qsa_l2_layer_bytes) : nullptr)
              : (eng->d_qsa_blk_k_l2 ? static_cast<const void*>(eng->d_qsa_blk_k_l2 + static_cast<size_t>(fi) * eng->qsa_l2_layer_bytes) : nullptr);
          if (!push_op(src_l2, per_layer_l2_b)) return kCkptGatherFallback;
        }
        if (!push_pad64()) return kCkptGatherFallback;
      }
    }

    const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
    for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
      const void* src_raw = p.is_batch
          ? (eng->d_b_qsa_raw_k ? static_cast<const void*>(eng->d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi)) * kBatchQsaRawRing * 128u + ring_off) : nullptr)
          : (eng->d_qsa_raw_k ? static_cast<const void*>(eng->d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128u + ring_off) : nullptr);
      if (!push_op(src_raw, per_layer_raw_b)) return kCkptGatherFallback;
    }
    if (!push_pad64()) return kCkptGatherFallback;
  }

  // 7. DFlash2 KV + DynCtx
  if ((p.flags & kCkptFlagHasDf2) && p.df2_elems > 0u) {
    if (!eng->df2.loaded) return kCkptGatherFallback;
    const size_t kv_tot = static_cast<size_t>(eng->df2.cfg.n_layers) * eng->df2.cfg.kv_heads *
                          eng->df2.cfg.sliding_window * eng->df2.cfg.head_dim;
    const __half* src_kc = nullptr;
    const __half* src_vc = nullptr;
    int32_t sl_len = 0;
    if (p.is_batch) {
      if (slot_id < 0 || slot_id >= eng->df2.batch_cap || !eng->df2.d_b_kc || !eng->df2.d_b_vc) {
        return kCkptGatherFallback;
      }
      sl_len = (static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size())
          ? eng->df2.slot_kv_len[static_cast<size_t>(slot_id)]
          : 0;
      src_kc = eng->df2.d_b_kc + static_cast<size_t>(slot_id) * kv_tot;
      src_vc = eng->df2.d_b_vc + static_cast<size_t>(slot_id) * kv_tot;
    } else {
      sl_len = eng->df2.kv_len;
      src_kc = eng->df2.d_kc;
      src_vc = eng->df2.d_vc;
    }
    if (!src_kc || !src_vc || sl_len <= 0) return kCkptGatherFallback;
    const int32_t rows    = std::min<int32_t>(sl_len, eng->df2.cfg.sliding_window);
    const size_t width_b  = static_cast<size_t>(rows) * eng->df2.cfg.head_dim * sizeof(__half);
    const size_t spitch_b = static_cast<size_t>(eng->df2.cfg.sliding_window) * eng->df2.cfg.head_dim * sizeof(__half);
    const size_t height   = static_cast<size_t>(eng->df2.cfg.n_layers) * eng->df2.cfg.kv_heads;
    const uint64_t df2_b  = p.df2_elems * sizeof(uint16_t);
    if (static_cast<uint64_t>(height) * static_cast<uint64_t>(width_b) != df2_b) {
      return kCkptGatherFallback;
    }
    hdr.df2_kv_len = sl_len;
    hdr.df2_rows   = rows;

    const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(src_kc);
    const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(src_vc);
    if (rows == eng->df2.cfg.sliding_window) {
      if (!push_op(kc_u8, df2_b) || !push_pad64()) return kCkptGatherFallback;
      if (!push_op(vc_u8, df2_b) || !push_pad64()) return kCkptGatherFallback;
    } else {
      for (size_t h_idx = 0; h_idx < height; ++h_idx) {
        if (!push_op(kc_u8 + h_idx * spitch_b, width_b)) return kCkptGatherFallback;
      }
      if (!push_pad64()) return kCkptGatherFallback;
      for (size_t h_idx = 0; h_idx < height; ++h_idx) {
        if (!push_op(vc_u8 + h_idx * spitch_b, width_b)) return kCkptGatherFallback;
      }
      if (!push_pad64()) return kCkptGatherFallback;
    }
  }
  if (p.flags & kCkptFlagHasDf2DynCtx) {
    const int32_t dyn_sid = p.is_batch ? slot_id : Qwen38Engine::kDf2SingleDynSlot;
    const size_t dyn_b = static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t);
    const void* dyn_ptr = eng->d_df2_dyn_ctx_ids
        ? static_cast<const void*>(eng->d_df2_dyn_ctx_ids + static_cast<size_t>(dyn_sid) * kDf2DynCtxMax)
        : nullptr;
    if (!push_op(dyn_ptr, dyn_b) || !push_pad64()) return kCkptGatherFallback;
  }

  // 8. Looped-core extra passes
  if ((p.flags & kCkptFlagHasLoopExtra) && p.loop_n_extra > 0) {
    const size_t lc_seq     = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_c_layer;
    const size_t ls_seq     = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_s_layer;
    const size_t lkv_seq    = static_cast<size_t>(p.loop_n_core_full) * kv_layer;
    const size_t lbsc_seq   = static_cast<size_t>(p.loop_n_core_full) * kv_bsc_layer;
    const size_t lsc_seq    = static_cast<size_t>(p.loop_n_core_full) * kv_sc_layer;
    const size_t max_blks   = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
    const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
    const size_t ring_off   = p.is_batch
        ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
        : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);

    for (int32_t ep = 0; ep < p.loop_n_extra; ++ep) {
      if (p.loop_n_core_lin > 0) {
        const size_t cb = lc_seq * sizeof(float);
        const size_t sb = ls_seq * sizeof(__nv_bfloat16);
        if (p.is_batch) {
          const auto& lb = eng->loop_batch_state[ep];
          const void* cp = lb.d_b_gdn_conv ? static_cast<const void*>(lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq) : nullptr;
          const void* sp = lb.d_b_gdn_S ? static_cast<const void*>(lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq) : nullptr;
          if (!push_op(cp, cb) || !push_pad64()) return kCkptGatherFallback;
          if (!push_op(sp, sb) || !push_pad64()) return kCkptGatherFallback;
        } else {
          const auto& ls = eng->loop_single_state[ep];
          if (!push_op(ls.d_gdn_conv_raw, cb) || !push_pad64()) return kCkptGatherFallback;
          if (!push_op(ls.d_gdn_S_raw, sb) || !push_pad64()) return kCkptGatherFallback;
        }
      }
      if (p.loop_n_core_full > 0) {
        const size_t nf_ep = static_cast<size_t>(p.loop_n_core_full);
        auto ep_k = [&](size_t j) -> const void* {
          const size_t fi      = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_off = static_cast<size_t>(slot_id) * lkv_seq + j * kv_layer;
          if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
            return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_f8 ? eng->loop_batch_state[ep].d_b_kv_k_f8 + src_off : nullptr)
                              : eng->loop_single_state[ep].d_kv_k_f8[fi];
          }
          if (p.kv_dtype == kCkptKvDtypeFp16) {
            return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_h ? eng->loop_batch_state[ep].d_b_kv_k_h + src_off : nullptr)
                              : eng->loop_single_state[ep].d_kv_k_h[fi];
          }
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_k ? eng->loop_batch_state[ep].d_b_kv_k + src_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_k[fi];
        };
        auto ep_v = [&](size_t j) -> const void* {
          const size_t fi      = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_off = static_cast<size_t>(slot_id) * lkv_seq + j * kv_layer;
          if (p.kv_dtype == kCkptKvDtypeNvfp4 || p.kv_dtype == kCkptKvDtypeFp8) {
            return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_f8 ? eng->loop_batch_state[ep].d_b_kv_v_f8 + src_off : nullptr)
                              : eng->loop_single_state[ep].d_kv_v_f8[fi];
          }
          if (p.kv_dtype == kCkptKvDtypeFp16) {
            return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_h ? eng->loop_batch_state[ep].d_b_kv_v_h + src_off : nullptr)
                              : eng->loop_single_state[ep].d_kv_v_h[fi];
          }
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_v ? eng->loop_batch_state[ep].d_b_kv_v + src_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_v[fi];
        };
        auto ep_ksc = [&](size_t j) -> const void* {
          const size_t fi          = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + j * kv_bsc_layer;
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_ksc_f4 ? eng->loop_batch_state[ep].d_b_kv_ksc_f4 + src_bsc_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_ksc_f4[fi];
        };
        auto ep_vsc = [&](size_t j) -> const void* {
          const size_t fi          = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + j * kv_bsc_layer;
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_vsc_f4 ? eng->loop_batch_state[ep].d_b_kv_vsc_f4 + src_bsc_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_vsc_f4[fi];
        };
        auto ep_ks = [&](size_t j) -> const void* {
          const size_t fi         = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_sc_off = static_cast<size_t>(slot_id) * lsc_seq + j * kv_sc_layer;
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_ks_f8 ? eng->loop_batch_state[ep].d_b_kv_ks_f8 + src_sc_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_ks_f8[fi];
        };
        auto ep_vs = [&](size_t j) -> const void* {
          const size_t fi         = static_cast<size_t>(eng->loop_core_full_first) + j;
          const size_t src_sc_off = static_cast<size_t>(slot_id) * lsc_seq + j * kv_sc_layer;
          return p.is_batch ? (eng->loop_batch_state[ep].d_b_kv_vs_f8 ? eng->loop_batch_state[ep].d_b_kv_vs_f8 + src_sc_off : nullptr)
                            : eng->loop_single_state[ep].d_kv_vs_f8[fi];
        };
        if (!push_kv_layers(nf_ep, ep_k, ep_v, ep_ksc, ep_vsc, ep_ks, ep_vs)) {
          return kCkptGatherFallback;
        }
        if (p.flags & kCkptFlagHasQsa) {
          if (p.qsa_blks > 0) {
            const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
            for (size_t j = 0; j < nf_ep; ++j) {
              const void* src_blk = nullptr;
              if (p.is_batch) {
                const auto& lb = eng->loop_batch_state[ep];
                const size_t sl_idx = static_cast<size_t>(slot_id) * nf_ep + j;
                src_blk = lb.d_b_qsa_blk_k ? static_cast<const void*>(lb.d_b_qsa_blk_k + sl_idx * max_blks * 128u) : nullptr;
              } else {
                const auto& ls = eng->loop_single_state[ep];
                src_blk = ls.d_qsa_blk_k ? static_cast<const void*>(ls.d_qsa_blk_k + j * max_blks * 128u) : nullptr;
              }
              if (!push_op(src_blk, per_layer_blk_b)) return kCkptGatherFallback;
            }
            if (!push_pad64()) return kCkptGatherFallback;

            if ((p.flags & kCkptFlagHasQsaL2) && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
              const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(p.qsa_l2_sb_bytes);
              for (size_t j = 0; j < nf_ep; ++j) {
                const void* src_l2 = p.is_batch
                    ? (eng->loop_batch_state[ep].d_b_qsa_blk_k_l2 ? static_cast<const void*>(eng->loop_batch_state[ep].d_b_qsa_blk_k_l2 + (static_cast<size_t>(slot_id) * nf_ep + j) * eng->qsa_l2_layer_bytes) : nullptr)
                    : (eng->loop_single_state[ep].d_qsa_blk_k_l2 ? static_cast<const void*>(eng->loop_single_state[ep].d_qsa_blk_k_l2 + j * eng->qsa_l2_layer_bytes) : nullptr);
                if (!push_op(src_l2, per_layer_l2_b)) return kCkptGatherFallback;
              }
              if (!push_pad64()) return kCkptGatherFallback;
            }
          }
          const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
          for (size_t j = 0; j < nf_ep; ++j) {
            const void* src_raw = p.is_batch
                ? (eng->loop_batch_state[ep].d_b_qsa_raw_k ? static_cast<const void*>(eng->loop_batch_state[ep].d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * nf_ep + j) * kBatchQsaRawRing * 128u + ring_off) : nullptr)
                : (eng->loop_single_state[ep].d_qsa_raw_k ? static_cast<const void*>(eng->loop_single_state[ep].d_qsa_raw_k + j * kQsaRawRing * 128u + ring_off) : nullptr);
            if (!push_op(src_raw, per_layer_raw_b)) return kCkptGatherFallback;
          }
          if (!push_pad64()) return kCkptGatherFallback;
        }
      }
    }
  }

  if (off != p.total_bytes) {
    fprintf(stderr, "[qwen] checkpoint gathered export byte mismatch (written=%llu, planned=%llu)\n",
            static_cast<unsigned long long>(off), static_cast<unsigned long long>(p.total_bytes));
    return -4;
  }

  memcpy(h_prefix.data(), &hdr, sizeof(hdr));
  const auto descs = ckpt_detail::build_ntlk_span_descs(eng, p);
  size_t out_written = 0u;
  const int32_t rc = eng->kv_codec.encode_gpu_gathered(
      h_prefix.data(), h_prefix.size(),
      ops.data(), static_cast<uint32_t>(ops.size()),
      static_cast<size_t>(p.total_bytes),
      descs.data(), static_cast<uint32_t>(descs.size()),
      out_buf, static_cast<size_t>(buf_cap), &out_written,
      static_cast<void*>(eng->stream));
  if (rc == neutr_kv_codec::kOk) return static_cast<int64_t>(out_written);
  if (rc == neutr_kv_codec::kErrUnsupported) return kCkptGatherFallback;
  if (rc == neutr_kv_codec::kErrBufSmall) return -3;
  return -5;
}
#endif

static inline int64_t strata_slot_export_prefix_state_impl(
    Qwen38Engine* eng,
    int32_t slot_id,
    int32_t kv_len,
    uint8_t* out_buf,
    int64_t buf_cap) {
  if (!eng || !out_buf || buf_cap <= 0) return -1;
  const auto p = ckpt_detail::build_export_plan(eng, slot_id, kv_len);
  if (!p.valid) return -2;

  const neutr_kv_codec::CodecMode cmode = eng->kv_codec.mode();
  if (cmode == neutr_kv_codec::CodecMode::OFF) {
    return strata_slot_export_raw_ntst_impl(eng, slot_id, p, out_buf, buf_cap);
  }

  try {
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (cmode == neutr_kv_codec::CodecMode::GPU && p.use_cuda) {
      const int64_t gathered_rc = strata_slot_export_gpu_gathered_impl(
          eng, slot_id, p, out_buf, buf_cap);
      if (gathered_rc != kCkptGatherFallback) {
        return gathered_rc;
      }
    }
#endif
    std::vector<uint8_t> raw(static_cast<size_t>(p.total_bytes));
    const int64_t raw_written = strata_slot_export_raw_ntst_impl(
        eng, slot_id, p, raw.data(), static_cast<int64_t>(raw.size()));
    if (raw_written < 0) return raw_written;

    const auto descs = ckpt_detail::build_ntlk_span_descs(eng, p);
    size_t out_written = 0u;
    void* primary_stream = nullptr;
#ifdef STRATA_GPU
    if (eng->cfg.use_cuda) primary_stream = static_cast<void*>(eng->stream);
#endif
    const int32_t rc = eng->kv_codec.encode_bytes(
        raw.data(), static_cast<size_t>(raw_written),
        descs.data(), static_cast<uint32_t>(descs.size()),
        out_buf, static_cast<size_t>(buf_cap), &out_written, primary_stream);
    if (rc == neutr_kv_codec::kErrBufSmall) return -3;
    if (rc != neutr_kv_codec::kOk) return -5;
    return static_cast<int64_t>(out_written);
  } catch (const std::bad_alloc&) {
    return -12;
  }
}

// -----------------------------------------------------------------------------
// Tier 5B API #3: Import bit-exact prefix state into single-seq (slot_id < 0)
// or batch slot (slot_id >= 0). Strictly validates dimensions, KV dtype, QSA,
// and bounds; maps VMM KV pages before H2D copy. Returns restored kv_len or <0.
// -----------------------------------------------------------------------------
static inline int32_t strata_slot_import_raw_ntst_impl(
    Qwen38Engine* eng,
    int32_t slot_id,
    const uint8_t* in_buf,
    int64_t in_bytes) {
  if (!eng || !in_buf || in_bytes < static_cast<int64_t>(sizeof(StrataCkptPayloadHeader))) return -1;

  StrataCkptPayloadHeader hdr{};
  memcpy(&hdr, in_buf, sizeof(hdr));
  if (memcmp(hdr.magic, kCkptPayloadMagic, sizeof(kCkptPayloadMagic)) != 0) return -2;
  if (hdr.version != kCkptPayloadVersion) return -3;
  if (hdr.kv_len <= 0 || hdr.kv_len > eng->cfg.max_context) return -4;
  if (hdr.total_payload_bytes > static_cast<uint64_t>(in_bytes)) return -5;

  const bool is_batch = (slot_id >= 0);
  const bool use_cuda = (eng->cfg.use_cuda != 0);
  if (is_batch) {
#ifdef STRATA_GPU
    if (use_cuda && slot_id >= eng->batch_pool_cap) return -6;
#endif
    if (!use_cuda && slot_id >= eng->cpu_slot_cap) return -6;
  }

  // Strict model geometry verification
  const int32_t hc_dim = eng->cfg.hc_count * eng->cfg.hidden;
  const int32_t conv_dim = 2 * eng->cfg.gdn_key_heads * eng->cfg.gdn_key_dim + eng->cfg.gdn_value_heads * eng->cfg.gdn_value_dim;
  if (hdr.n_linear != eng->cfg.n_linear || hdr.n_full != eng->cfg.n_full ||
      hdr.n_kv_heads != eng->cfg.n_kv_heads || hdr.head_dim != eng->cfg.head_dim ||
      hdr.hc_dim != hc_dim || hdr.conv_dim != conv_dim ||
      hdr.gdn_v_heads != eng->cfg.gdn_value_heads || hdr.gdn_k_dim != eng->cfg.gdn_key_dim ||
      hdr.gdn_v_dim != eng->cfg.gdn_value_dim || hdr.gdn_conv_kernel != eng->cfg.gdn_conv_kernel) {
    return -7;
  }

  // Verify GDN S dtype + KV dtype compatibility
  const bool want_bf16_gdn = use_cuda;
  if (((hdr.flags & kCkptFlagGdnSIsBf16) != 0) != want_bf16_gdn) return -8;

  uint32_t eng_kv_dtype = kCkptKvDtypeFp32;
#ifdef STRATA_GPU
  if (use_cuda) {
    const bool kv_nvfp4 = is_batch ? (eng->use_batch_nvfp4_kv && eng->use_nvfp4_kv) : eng->use_nvfp4_kv;
    const bool kv_fp8   = (!kv_nvfp4) && (is_batch ? (eng->use_batch_fp8_kv && eng->use_fp8_kv) : eng->use_fp8_kv);
    const bool kv_fp16  = (!kv_nvfp4) && (!kv_fp8) && (is_batch ? (eng->use_batch_fp16_kv && eng->use_fp16_kv) : eng->use_fp16_kv);
    if (kv_nvfp4)      eng_kv_dtype = kCkptKvDtypeNvfp4;
    else if (kv_fp8)   eng_kv_dtype = kCkptKvDtypeFp8;
    else if (kv_fp16)  eng_kv_dtype = kCkptKvDtypeFp16;
    else               eng_kv_dtype = kCkptKvDtypeFp32;
  }
#endif
  if (hdr.kv_dtype != eng_kv_dtype) return -9;

  // Verify QSA presence matches active QSA mode (lossless guarantee: never mix QSA-on vs QSA-off!)
#ifdef STRATA_GPU
  if (use_cuda && eng->qsa_loaded && eng->qsa_n_full > 0) {
    if ((hdr.flags & kCkptFlagHasQsa) == 0 || hdr.qsa_n_full != eng->qsa_n_full || hdr.qsa_blks != (hdr.kv_len >> 2)) {
      return -10;
    }
  }
#endif

  // Reconstruct plan from header & verify exact payload size
  ckpt_detail::Plan p{};
  p.is_batch = is_batch;
  p.use_cuda = use_cuda;
  p.slot_id = slot_id;
  p.klen = hdr.kv_len;
  p.kv_dtype = hdr.kv_dtype;
  p.flags = hdr.flags;
  p.hc_dim = hdr.hc_dim;
  p.conv_dim = hdr.conv_dim;
  p.ple_elems = (hdr.flags & kCkptFlagHasPle)
      ? (static_cast<size_t>(hdr.hc_dim) * static_cast<size_t>(std::max<int32_t>(0, hdr.ple_conv_kernel - 1)) * static_cast<size_t>(std::max<int32_t>(0, hdr.ple_ngram_size)))
      : 0u;
  p.gdn_c_layer = static_cast<size_t>(hdr.conv_dim) * static_cast<size_t>(std::max<int32_t>(0, hdr.gdn_conv_kernel - 1));
  p.gdn_c_seq   = static_cast<size_t>(hdr.n_linear) * p.gdn_c_layer;
  p.gdn_s_layer = static_cast<size_t>(hdr.gdn_v_heads) * static_cast<size_t>(hdr.gdn_k_dim) * static_cast<size_t>(hdr.gdn_v_dim);
  p.gdn_s_seq   = static_cast<size_t>(hdr.n_linear) * p.gdn_s_layer;
  p.gdn_s_elem_bytes = (hdr.flags & kCkptFlagGdnSIsBf16) ? sizeof(uint16_t) : sizeof(float);
  p.kv_hd_data = (hdr.kv_dtype == kCkptKvDtypeNvfp4) ? static_cast<size_t>(hdr.head_dim >> 1) : static_cast<size_t>(hdr.head_dim);
  p.kv_elem_bytes = (hdr.kv_dtype == kCkptKvDtypeNvfp4 || hdr.kv_dtype == kCkptKvDtypeFp8)
      ? sizeof(uint8_t) : ((hdr.kv_dtype == kCkptKvDtypeFp16) ? sizeof(uint16_t) : sizeof(float));
  p.kv_copy     = static_cast<size_t>(p.klen) * static_cast<size_t>(hdr.n_kv_heads) * p.kv_hd_data;
  p.kv_bsc_copy = static_cast<size_t>(p.klen) * static_cast<size_t>(hdr.n_kv_heads) * static_cast<size_t>(hdr.head_dim >> 4);
  p.kv_sc_copy  = static_cast<size_t>(p.klen) * static_cast<size_t>(hdr.n_kv_heads);
  p.mtp_kv_len  = hdr.mtp_kv_len;
  p.mtp_rin_start = hdr.mtp_rin_start;
  p.tail_rows   = hdr.tail_rows;
  p.qsa_n_full  = hdr.qsa_n_full;
  p.qsa_blks    = hdr.qsa_blks;
  p.qsa_l2_sbs  = hdr.qsa_l2_sbs;
  p.qsa_l2_sb_bytes = hdr.qsa_l2_sb_bytes;
  p.df2_kv_len  = hdr.df2_kv_len;
  p.df2_rows    = hdr.df2_rows;
  p.df2_elems   = hdr.df2_elems;
  p.tok_hist_len = hdr.tok_hist_len;
  p.mtp_tok_hist_len = hdr.mtp_tok_hist_len;
  p.loop_passes = hdr.loop_passes;
  p.loop_n_extra = hdr.loop_n_extra;
  p.loop_n_core_lin = hdr.loop_n_core_lin;
  p.loop_n_core_full = hdr.loop_n_core_full;

  const uint64_t expected_bytes = ckpt_detail::compute_total_bytes_ex(p, hdr.n_full);
  if (expected_bytes != hdr.total_payload_bytes || expected_bytes > static_cast<uint64_t>(in_bytes)) {
    return -11;
  }

  // Apply slot / single-seq metadata BEFORE ensuring VMM KV pages (loop_passes controls extra-pass VMM!)
  if (is_batch) {
    eng->set_slot_yarn_factor(slot_id, hdr.yarn_factor);
    eng->set_slot_rope_delta(slot_id, hdr.rope_delta);
    eng->set_slot_loop_passes(slot_id, hdr.loop_passes);
    eng->set_slot_loop_cd_omega(slot_id, hdr.loop_cd_omega);
  } else {
    eng->set_single_yarn_factor(hdr.yarn_factor);
    eng->set_single_rope_delta(hdr.rope_delta);
    eng->set_single_loop_passes(hdr.loop_passes);
    eng->set_single_loop_cd_omega(hdr.loop_cd_omega);
    eng->cur_pos = std::max<int32_t>(0, p.klen - 1);
  }

  uint64_t off = ckpt_align64(sizeof(StrataCkptPayloadHeader));

  // 1. Restore token histories + suffix caches
  std::vector<int32_t> tmp_tok_hist;
  std::vector<int32_t> tmp_mtp_hist;
  if (p.tok_hist_len > 0) {
    tmp_tok_hist.resize(p.tok_hist_len);
    memcpy(tmp_tok_hist.data(), in_buf + off, static_cast<size_t>(p.tok_hist_len) * sizeof(int32_t));
    off = ckpt_align64(off + static_cast<uint64_t>(p.tok_hist_len) * sizeof(int32_t));
  }
  if (p.mtp_tok_hist_len > 0) {
    tmp_mtp_hist.resize(p.mtp_tok_hist_len);
    memcpy(tmp_mtp_hist.data(), in_buf + off, static_cast<size_t>(p.mtp_tok_hist_len) * sizeof(int32_t));
    off = ckpt_align64(off + static_cast<uint64_t>(p.mtp_tok_hist_len) * sizeof(int32_t));
  }

  const auto& hist_for_suffix = !tmp_mtp_hist.empty() ? tmp_mtp_hist : tmp_tok_hist;
  if (is_batch) {
    if (use_cuda) {
      if (static_cast<size_t>(slot_id) < eng->slot_tok_hists.size()) eng->slot_tok_hists[static_cast<size_t>(slot_id)] = tmp_tok_hist;
      if (static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
        auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
        sc.clear_all();
        sc.begin_request();
        for (int32_t t : hist_for_suffix) {
          if (t >= 0) sc.push_token(t);
        }
      }
      eng->shadow_seed_slot(slot_id,
                            hist_for_suffix.empty() ? nullptr : hist_for_suffix.data(),
                            static_cast<int32_t>(hist_for_suffix.size()));
    } else if (static_cast<size_t>(slot_id) < eng->cpu_slots.size()) {
      eng->cpu_slots[static_cast<size_t>(slot_id)].tok_hist = tmp_tok_hist;
    }
  } else {
    eng->tok_hist = tmp_tok_hist;
    eng->mtp_tok_hist = !tmp_mtp_hist.empty() ? tmp_mtp_hist : tmp_tok_hist;
    eng->mtp_kv_len = hdr.mtp_kv_len;
    eng->suffix_cache.begin_request();
    for (int32_t t : hist_for_suffix) {
      if (t >= 0) eng->suffix_cache.push_token(t);
    }
  }

#ifdef STRATA_GPU
  if (use_cuda) {
    if (eng->batch_async_tail_pending) {
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      eng->batch_async_tail_pending = false;
    }

    // Ensure VMM physical chunks are mapped for all active KV/QSA/MTP buffers!
    if (is_batch) {
      if (!eng->ensure_slot_kv_mapped(slot_id, p.klen + 64)) return -12;
    } else {
      if (!eng->ensure_single_kv_mapped(p.klen + 64)) return -12;
    }

    const size_t kv_layer     = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * p.kv_hd_data;
    const size_t kv_seq       = static_cast<size_t>(eng->cfg.n_full) * kv_layer;
    const size_t kv_bsc_layer = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads) * static_cast<size_t>(eng->cfg.head_dim >> 4);
    const size_t kv_bsc_seq   = static_cast<size_t>(eng->cfg.n_full) * kv_bsc_layer;
    const size_t kv_sc_layer  = static_cast<size_t>(eng->cfg.max_context) * static_cast<size_t>(eng->cfg.n_kv_heads);
    const size_t kv_sc_seq    = static_cast<size_t>(eng->cfg.n_full) * kv_sc_layer;

    // 2. PLE conv state
    if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0) {
      const size_t ple_b = p.ple_elems * sizeof(float);
      if (is_batch && eng->d_b_ple_conv) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_ple_conv + static_cast<size_t>(slot_id) * p.ple_elems,
                                   in_buf + off, ple_b, cudaMemcpyHostToDevice, eng->stream));
      } else if (!is_batch && eng->d_ple_conv_state) {
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_conv_state, in_buf + off, ple_b, cudaMemcpyHostToDevice, eng->stream));
      }
      off = ckpt_align64(off + ple_b);
    }

    // 3. GDN conv + S
    if (is_batch) {
      eng->reset_pending_gdn_slot(slot_id);
      if (eng->d_b_gdn_S_buf_idx) {
        CUDA_CHECK(cudaMemsetAsync(eng->d_b_gdn_S_buf_idx + slot_id, 0, sizeof(int32_t), eng->stream));
      }
      if (p.gdn_c_seq > 0) {
        const size_t b = p.gdn_c_seq * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * p.gdn_c_seq,
                                   in_buf + off, b, cudaMemcpyHostToDevice, eng->stream));
        off = ckpt_align64(off + b);
      }
      if (p.gdn_s_seq > 0) {
        const size_t b = p.gdn_s_seq * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_gdn_S + static_cast<size_t>(slot_id) * p.gdn_s_seq,
                                   in_buf + off, b, cudaMemcpyHostToDevice, eng->stream));
        off = ckpt_align64(off + b);
      }
    } else {
      if (p.gdn_c_seq > 0) {
        for (int i = 0; i < eng->cfg.n_linear; ++i) {
          CUDA_CHECK(cudaMemcpyAsync(
              eng->d_gdn_conv[static_cast<size_t>(i)],
              in_buf + off + static_cast<size_t>(i) * p.gdn_c_layer * sizeof(float),
              p.gdn_c_layer * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
        }
        off = ckpt_align64(off + p.gdn_c_seq * sizeof(float));
      }
      if (p.gdn_s_seq > 0) {
        for (int i = 0; i < eng->cfg.n_linear; ++i) {
          CUDA_CHECK(cudaMemcpyAsync(
              eng->d_gdn_S[static_cast<size_t>(i)],
              in_buf + off + static_cast<size_t>(i) * p.gdn_s_layer * sizeof(__nv_bfloat16),
              p.gdn_s_layer * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, eng->stream));
        }
        off = ckpt_align64(off + p.gdn_s_seq * sizeof(__nv_bfloat16));
      }
    }

    // 4. Full-attention KV pages
    const size_t n_full = static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full));
    if (n_full > 0 && p.kv_copy > 0) {
      const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
      const size_t layer_bsc_b  = p.kv_bsc_copy;
      const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
      const uint64_t off_k   = off;
      const uint64_t off_v   = ckpt_align64(off_k + static_cast<uint64_t>(n_full) * layer_data_b);
      uint64_t next_off      = ckpt_align64(off_v + static_cast<uint64_t>(n_full) * layer_data_b);
      uint64_t off_ksc = 0, off_vsc = 0, off_ks = 0, off_vs = 0;
      if (p.kv_dtype == kCkptKvDtypeNvfp4) {
        off_ksc = next_off;
        off_vsc = ckpt_align64(off_ksc + static_cast<uint64_t>(n_full) * layer_bsc_b);
        off_ks  = ckpt_align64(off_vsc + static_cast<uint64_t>(n_full) * layer_bsc_b);
        off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(n_full) * layer_sc_b);
        next_off = ckpt_align64(off_vs + static_cast<uint64_t>(n_full) * layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp8) {
        off_ks  = next_off;
        off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(n_full) * layer_sc_b);
        next_off = ckpt_align64(off_vs + static_cast<uint64_t>(n_full) * layer_sc_b);
      }

      for (size_t i = 0; i < n_full; ++i) {
        const size_t dst_off     = static_cast<size_t>(slot_id) * kv_seq     + i * kv_layer;
        const size_t dst_bsc_off = static_cast<size_t>(slot_id) * kv_bsc_seq + i * kv_bsc_layer;
        const size_t dst_sc_off  = static_cast<size_t>(slot_id) * kv_sc_seq  + i * kv_sc_layer;
        if (p.kv_dtype == kCkptKvDtypeNvfp4) {
          uint8_t* pk   = is_batch ? (eng->d_b_kv_k_f8   + dst_off)     : eng->d_kv_k_f8[i];
          uint8_t* pv   = is_batch ? (eng->d_b_kv_v_f8   + dst_off)     : eng->d_kv_v_f8[i];
          uint8_t* pksc = is_batch ? (eng->d_b_kv_ksc_f4 + dst_bsc_off) : eng->d_kv_ksc_f4[i];
          uint8_t* pvsc = is_batch ? (eng->d_b_kv_vsc_f4 + dst_bsc_off) : eng->d_kv_vsc_f4[i];
          float*   pks  = is_batch ? (eng->d_b_kv_ks_f8  + dst_sc_off)  : eng->d_kv_ks_f8[i];
          float*   pvs  = is_batch ? (eng->d_b_kv_vs_f8  + dst_sc_off)  : eng->d_kv_vs_f8[i];
          CUDA_CHECK(cudaMemcpyAsync(pk,   in_buf + off_k   + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pv,   in_buf + off_v   + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pksc, in_buf + off_ksc + i * layer_bsc_b,  layer_bsc_b,  cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pvsc, in_buf + off_vsc + i * layer_bsc_b,  layer_bsc_b,  cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pks,  in_buf + off_ks  + i * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pvs,  in_buf + off_vs  + i * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
        } else if (p.kv_dtype == kCkptKvDtypeFp8) {
          uint8_t* pk  = is_batch ? (eng->d_b_kv_k_f8  + dst_off)    : eng->d_kv_k_f8[i];
          uint8_t* pv  = is_batch ? (eng->d_b_kv_v_f8  + dst_off)    : eng->d_kv_v_f8[i];
          float*   pks = is_batch ? (eng->d_b_kv_ks_f8 + dst_sc_off) : eng->d_kv_ks_f8[i];
          float*   pvs = is_batch ? (eng->d_b_kv_vs_f8 + dst_sc_off) : eng->d_kv_vs_f8[i];
          CUDA_CHECK(cudaMemcpyAsync(pk,  in_buf + off_k  + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pv,  in_buf + off_v  + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pks, in_buf + off_ks + i * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pvs, in_buf + off_vs + i * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
        } else if (p.kv_dtype == kCkptKvDtypeFp16) {
          __half* pk = is_batch ? (eng->d_b_kv_k_h + dst_off) : eng->d_kv_k_h[i];
          __half* pv = is_batch ? (eng->d_b_kv_v_h + dst_off) : eng->d_kv_v_h[i];
          CUDA_CHECK(cudaMemcpyAsync(pk, in_buf + off_k + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pv, in_buf + off_v + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
        } else {
          float* pk = is_batch ? (eng->d_b_kv_k + dst_off) : eng->d_kv_k[i];
          float* pv = is_batch ? (eng->d_b_kv_v + dst_off) : eng->d_kv_v[i];
          CUDA_CHECK(cudaMemcpyAsync(pk, in_buf + off_k + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(pv, in_buf + off_v + i * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
        }
      }
      off = next_off;
    }

    // 5. MTP KV + rin_tail
    if (p.flags & kCkptFlagHasMtp) {
      const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
      const size_t layer_bsc_b  = p.kv_bsc_copy;
      const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
      const size_t dst_off      = static_cast<size_t>(slot_id) * kv_layer;
      const size_t dst_bsc_off  = static_cast<size_t>(slot_id) * kv_bsc_layer;
      const size_t dst_sc_off   = static_cast<size_t>(slot_id) * kv_sc_layer;
      auto copy_h2d_if = [&](void* dst_ptr, size_t nbytes) {
        if (eng->has_mtp && dst_ptr && nbytes > 0) {
          CUDA_CHECK(cudaMemcpyAsync(dst_ptr, in_buf + off, nbytes, cudaMemcpyHostToDevice, eng->stream));
        }
        off = ckpt_align64(off + nbytes);
      };
      if (p.kv_dtype == kCkptKvDtypeNvfp4) {
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_k_f8   ? eng->d_b_mtp_kv_k_f8   + dst_off     : nullptr) : eng->d_mtp_kv_k_f8,   layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_v_f8   ? eng->d_b_mtp_kv_v_f8   + dst_off     : nullptr) : eng->d_mtp_kv_v_f8,   layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_ksc_f4 ? eng->d_b_mtp_kv_ksc_f4 + dst_bsc_off : nullptr) : eng->d_mtp_kv_ksc_f4, layer_bsc_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_vsc_f4 ? eng->d_b_mtp_kv_vsc_f4 + dst_bsc_off : nullptr) : eng->d_mtp_kv_vsc_f4, layer_bsc_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_ks_f8  ? eng->d_b_mtp_kv_ks_f8  + dst_sc_off  : nullptr) : eng->d_mtp_kv_ks_f8,  layer_sc_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_vs_f8  ? eng->d_b_mtp_kv_vs_f8  + dst_sc_off  : nullptr) : eng->d_mtp_kv_vs_f8,  layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp8) {
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_k_f8  ? eng->d_b_mtp_kv_k_f8  + dst_off    : nullptr) : eng->d_mtp_kv_k_f8,  layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_v_f8  ? eng->d_b_mtp_kv_v_f8  + dst_off    : nullptr) : eng->d_mtp_kv_v_f8,  layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_ks_f8 ? eng->d_b_mtp_kv_ks_f8 + dst_sc_off : nullptr) : eng->d_mtp_kv_ks_f8, layer_sc_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_vs_f8 ? eng->d_b_mtp_kv_vs_f8 + dst_sc_off : nullptr) : eng->d_mtp_kv_vs_f8, layer_sc_b);
      } else if (p.kv_dtype == kCkptKvDtypeFp16) {
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_k_h ? eng->d_b_mtp_kv_k_h + dst_off : nullptr) : eng->d_mtp_kv_k_h, layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_v_h ? eng->d_b_mtp_kv_v_h + dst_off : nullptr) : eng->d_mtp_kv_v_h, layer_data_b);
      } else {
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_k ? eng->d_b_mtp_kv_k + dst_off : nullptr) : eng->d_mtp_kv_k, layer_data_b);
        copy_h2d_if(is_batch ? (eng->d_b_mtp_kv_v ? eng->d_b_mtp_kv_v + dst_off : nullptr) : eng->d_mtp_kv_v, layer_data_b);
      }
      if (p.tail_rows > 0 && p.hc_dim > 0) {
        const size_t tail_b = static_cast<size_t>(p.tail_rows) * static_cast<size_t>(p.hc_dim) * sizeof(float);
        if (eng->has_mtp) {
          if (is_batch) {
            if (eng->d_b_mtp_rin_last && p.mtp_kv_len == p.klen - 1) {
              const size_t last_row_off = static_cast<size_t>(p.tail_rows - 1) * static_cast<size_t>(p.hc_dim) * sizeof(float);
              CUDA_CHECK(cudaMemcpyAsync(eng->d_b_mtp_rin_last + static_cast<size_t>(slot_id) * static_cast<size_t>(p.hc_dim),
                                         in_buf + off + last_row_off, static_cast<size_t>(p.hc_dim) * sizeof(float),
                                         cudaMemcpyHostToDevice, eng->stream));
              if (static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size()) eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] = p.klen - 1;
            } else if (static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size()) {
              eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
            }
          } else if (eng->d_mtp_rin_hist) {
            eng->mtp_rin_ring_write_h2d(p.mtp_rin_start, reinterpret_cast<const float*>(in_buf + off), p.tail_rows);
          }
        }
        off = ckpt_align64(off + tail_b);
      } else if (is_batch && static_cast<size_t>(slot_id) < eng->slot_mtp_kv_len.size()) {
        eng->slot_mtp_kv_len[static_cast<size_t>(slot_id)] = -1;
      }
    }

    // 6. QSA blk_k + blk_k_L2 + raw_k tail
    if ((p.flags & kCkptFlagHasQsa) && p.qsa_n_full > 0) {
      const size_t max_blks = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
      const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
      const size_t ring_off = is_batch
          ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
          : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);
      const bool restore_qsa = (eng->qsa_loaded && eng->qsa_n_full == p.qsa_n_full);

      if (p.qsa_blks > 0) {
        const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
        const uint64_t off_blkk = off;
        off = ckpt_align64(off + static_cast<uint64_t>(p.qsa_n_full) * per_layer_blk_b);

        uint64_t off_l2 = 0;
        const bool payload_has_l2 = ((p.flags & kCkptFlagHasQsaL2) != 0 && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes == kQsaL2SbBytes);
        if ((p.flags & kCkptFlagHasQsaL2) != 0 && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
          off_l2 = off;
          off = ckpt_align64(off + static_cast<uint64_t>(p.qsa_n_full) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes));
        }

        if (restore_qsa) {
          const uint32_t n_sbs_r = static_cast<uint32_t>((p.qsa_blks + 7) >> 3);
          const bool l2_dtype_match = (((p.flags & kCkptFlagQsaFp8BlkK) != 0) == eng->qsa_fp8_blkk);
          for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
            const uint8_t* src_blk = in_buf + off_blkk + static_cast<size_t>(fi) * per_layer_blk_b;
            if (is_batch) {
              const size_t sl_idx = static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi);
              if (eng->qsa_fp8_blkk && eng->d_b_qsa_blk_k_f8 && eng->d_qsa_scores_u) {
                uint8_t* dst_f8 = eng->d_b_qsa_blk_k_f8 + sl_idx * eng->qsa_fp8_layer_bytes;
                __half* stage_h = reinterpret_cast<__half*>(eng->d_qsa_scores_u);
                const int32_t st_cap_raw = static_cast<int32_t>(std::max<size_t>(8u, (static_cast<size_t>(eng->qsa_score_tile_m) * max_blks) / 128u));
                const int32_t st_cap = std::max<int32_t>(8, st_cap_raw & ~7);
                // Convert canonical FP16 blk_k into batch FP8 blk_k in 8-block-aligned superblock chunks
                for (int32_t b0 = 0; b0 < p.qsa_blks; b0 += st_cap) {
                  const int32_t nb_c = std::min<int32_t>(st_cap, p.qsa_blks - b0);
                  CUDA_CHECK(cudaMemcpyAsync(stage_h, src_blk + static_cast<size_t>(b0) * 128u * sizeof(uint16_t),
                                             static_cast<size_t>(nb_c) * 128u * sizeof(uint16_t),
                                             cudaMemcpyHostToDevice, eng->stream));
                  k_qsa_fp16_to_fp8_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, eng->stream>>>(
                      stage_h, dst_f8 + static_cast<size_t>(b0 >> 3) * sizeof(QsaFp8BlkGroup), nb_c);
                  CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                }
                if (eng->d_b_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                  if (payload_has_l2 && l2_dtype_match) {
                    const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(kQsaL2SbBytes);
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                                               in_buf + off_l2 + static_cast<size_t>(fi) * per_layer_l2_b,
                                               per_layer_l2_b, cudaMemcpyHostToDevice, eng->stream));
                  } else {
                    k_qsa_build_l2_range<true><<<n_sbs_r, 128, 0, eng->stream>>>(
                        dst_f8, eng->d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                        nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                  }
                }
              } else if (eng->d_b_qsa_blk_k) {
                CUDA_CHECK(cudaMemcpyAsync(eng->d_b_qsa_blk_k + sl_idx * max_blks * 128u,
                                           src_blk, per_layer_blk_b, cudaMemcpyHostToDevice, eng->stream));
                if (eng->d_b_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                  if (payload_has_l2 && l2_dtype_match) {
                    const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(kQsaL2SbBytes);
                    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                                               in_buf + off_l2 + static_cast<size_t>(fi) * per_layer_l2_b,
                                               per_layer_l2_b, cudaMemcpyHostToDevice, eng->stream));
                  } else {
                    k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, eng->stream>>>(
                        eng->d_b_qsa_blk_k + sl_idx * max_blks * 128u,
                        eng->d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                        nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                  }
                }
              }
            } else if (eng->d_qsa_blk_k) {
              CUDA_CHECK(cudaMemcpyAsync(eng->d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128u,
                                         src_blk, per_layer_blk_b, cudaMemcpyHostToDevice, eng->stream));
              if (eng->d_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                if (payload_has_l2 && ((p.flags & kCkptFlagQsaFp8BlkK) == 0)) {
                  const size_t per_layer_l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(kQsaL2SbBytes);
                  CUDA_CHECK(cudaMemcpyAsync(eng->d_qsa_blk_k_l2 + static_cast<size_t>(fi) * eng->qsa_l2_layer_bytes,
                                             in_buf + off_l2 + static_cast<size_t>(fi) * per_layer_l2_b,
                                             per_layer_l2_b, cudaMemcpyHostToDevice, eng->stream));
                } else {
                  k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, eng->stream>>>(
                      eng->d_qsa_blk_k + static_cast<size_t>(fi) * max_blks * 128u,
                      eng->d_qsa_blk_k_l2 + static_cast<size_t>(fi) * eng->qsa_l2_layer_bytes,
                      nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                }
              }
            }
          }
        }
      }

      const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
      if (restore_qsa) {
        for (int32_t fi = 0; fi < p.qsa_n_full; ++fi) {
          __half* dst_raw = is_batch
              ? (eng->d_b_qsa_raw_k ? (eng->d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * static_cast<size_t>(p.qsa_n_full) + static_cast<size_t>(fi)) * kBatchQsaRawRing * 128u + ring_off) : nullptr)
              : (eng->d_qsa_raw_k ? (eng->d_qsa_raw_k + static_cast<size_t>(fi) * kQsaRawRing * 128u + ring_off) : nullptr);
          if (dst_raw) {
            CUDA_CHECK(cudaMemcpyAsync(dst_raw, in_buf + off + static_cast<size_t>(fi) * per_layer_raw_b,
                                       per_layer_raw_b, cudaMemcpyHostToDevice, eng->stream));
          }
        }
      }
      off = ckpt_align64(off + static_cast<uint64_t>(p.qsa_n_full) * per_layer_raw_b);
    }

    // 7. DFlash2 KV + DynCtx + GPU suffix ring
    if ((p.flags & kCkptFlagHasDf2) && p.df2_elems > 0) {
      const uint64_t df2_b = p.df2_elems * sizeof(uint16_t);
      const uint16_t* src_kc = reinterpret_cast<const uint16_t*>(in_buf + off);
      const uint64_t off_vc = ckpt_align64(off + df2_b);
      const uint16_t* src_vc = reinterpret_cast<const uint16_t*>(in_buf + off_vc);
      if (eng->df2.loaded) {
        if (hdr.df2_kv_len == p.klen && hdr.df2_rows > 0 && p.df2_elems >= eng->df2.snapshot_kv_elems(p.klen)) {
          if (is_batch && slot_id < eng->df2.batch_cap) {
            eng->df2.restore_slot_kv_h2d(slot_id, src_kc, src_vc, hdr.df2_kv_len, hdr.df2_rows, eng->stream);
          } else if (!is_batch) {
            eng->df2.restore_single_kv_h2d(src_kc, src_vc, hdr.df2_kv_len, hdr.df2_rows, eng->stream);
          }
        } else {
          if (is_batch && static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size()) eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] = -1;
          else if (!is_batch) eng->df2.kv_len = 0;
        }
      }
      off = ckpt_align64(off_vc + df2_b);
    } else if (eng->df2.loaded) {
      if (is_batch && static_cast<size_t>(slot_id) < eng->df2.slot_kv_len.size()) eng->df2.slot_kv_len[static_cast<size_t>(slot_id)] = -1;
      else if (!is_batch) eng->df2.kv_len = 0;
    }

    const int32_t dyn_sid = is_batch ? slot_id : Qwen38Engine::kDf2SingleDynSlot;
    if (p.flags & kCkptFlagHasDf2DynCtx) {
      const size_t dyn_b = static_cast<size_t>(kDf2DynCtxMax) * sizeof(int32_t);
      if (eng->d_df2_dyn_ctx_ids && eng->d_df2_dyn_ctx_cnt && eng->d_df2_dyn_ctx_cursor &&
          dyn_sid >= 0 && dyn_sid < Qwen38Engine::kDf2DynSlots &&
          hdr.df2_dyn_ctx_cnt >= 0 && hdr.df2_dyn_ctx_cnt <= kDf2DynCtxMax) {
        if (hdr.df2_dyn_ctx_cnt > 0) {
          CUDA_CHECK(cudaMemcpyAsync(
              eng->d_df2_dyn_ctx_ids + static_cast<size_t>(dyn_sid) * kDf2DynCtxMax,
              in_buf + off, static_cast<size_t>(hdr.df2_dyn_ctx_cnt) * sizeof(int32_t),
              cudaMemcpyHostToDevice, eng->stream));
        }
        const int32_t r_cur = (hdr.df2_dyn_ctx_cursor >= 0 && hdr.df2_dyn_ctx_cursor < kDf2DynCtxMax) ? hdr.df2_dyn_ctx_cursor : 0;
        if (eng->h_df2_dyn_ctx_meta_pinned) {
          int32_t* h_meta = eng->h_df2_dyn_ctx_meta_pinned + static_cast<size_t>(dyn_sid) * 2;
          h_meta[0] = hdr.df2_dyn_ctx_cnt;
          h_meta[1] = r_cur;
          CUDA_CHECK(cudaMemcpyAsync(eng->d_df2_dyn_ctx_cnt + dyn_sid, h_meta + 0, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_df2_dyn_ctx_cursor + dyn_sid, h_meta + 1, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
        }
      }
      off = ckpt_align64(off + dyn_b);
    } else if (eng->d_df2_dyn_ctx_ids && eng->d_df2_dyn_ctx_cnt && eng->d_df2_dyn_ctx_cursor &&
               dyn_sid >= 0 && dyn_sid < Qwen38Engine::kDf2DynSlots) {
      eng->df2_dyn_ctx_ingest_prefill(dyn_sid,
                                      hist_for_suffix.empty() ? nullptr : hist_for_suffix.data(),
                                      static_cast<int32_t>(hist_for_suffix.size()), 0);
    }
    eng->sdl_hist_ingest_prefill(dyn_sid,
                                 hist_for_suffix.empty() ? nullptr : hist_for_suffix.data(),
                                 static_cast<int32_t>(hist_for_suffix.size()), 0);

    // 8. Looped-core extra passes
    if ((p.flags & kCkptFlagHasLoopExtra) && p.loop_n_extra > 0) {
      const size_t lc_seq   = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_c_layer;
      const size_t ls_seq   = static_cast<size_t>(p.loop_n_core_lin)  * p.gdn_s_layer;
      const size_t lkv_seq  = static_cast<size_t>(p.loop_n_core_full) * kv_layer;
      const size_t lbsc_seq = static_cast<size_t>(p.loop_n_core_full) * kv_bsc_layer;
      const size_t lsc_seq  = static_cast<size_t>(p.loop_n_core_full) * kv_sc_layer;
      const size_t max_blks = std::max<size_t>(1u, static_cast<size_t>(eng->cfg.max_context >> 2));
      const size_t tail_start = static_cast<size_t>(p.qsa_blks) << 2;
      const size_t ring_off = is_batch
          ? ((tail_start & static_cast<size_t>(kBatchQsaRawRing - 1)) * 128u)
          : ((tail_start & static_cast<size_t>(kQsaRawRing - 1)) * 128u);

      const bool can_restore_loop = eng->loop_pack.loaded &&
          eng->loop_n_core_lin == p.loop_n_core_lin &&
          eng->loop_n_core_full == p.loop_n_core_full;
      for (int32_t ep = 0; ep < p.loop_n_extra; ++ep) {
        const bool ep_ok = can_restore_loop && ep < kMaxLoopExtraPasses &&
            (is_batch ? eng->loop_batch_state[ep].ready : eng->loop_single_state[ep].ready);
        if (p.loop_n_core_lin > 0) {
          const size_t cb = lc_seq * sizeof(float);
          const size_t sb = ls_seq * sizeof(__nv_bfloat16);
          if (ep_ok) {
            if (is_batch) {
              auto& lb = eng->loop_batch_state[ep];
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * lc_seq, in_buf + off, cb, cudaMemcpyHostToDevice, eng->stream));
              off = ckpt_align64(off + cb);
              CUDA_CHECK(cudaMemcpyAsync(lb.d_b_gdn_S + static_cast<size_t>(slot_id) * ls_seq, in_buf + off, sb, cudaMemcpyHostToDevice, eng->stream));
              off = ckpt_align64(off + sb);
            } else {
              auto& ls = eng->loop_single_state[ep];
              CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_conv_raw, in_buf + off, cb, cudaMemcpyHostToDevice, eng->stream));
              off = ckpt_align64(off + cb);
              CUDA_CHECK(cudaMemcpyAsync(ls.d_gdn_S_raw, in_buf + off, sb, cudaMemcpyHostToDevice, eng->stream));
              off = ckpt_align64(off + sb);
            }
          } else {
            off = ckpt_align64(off + cb);
            off = ckpt_align64(off + sb);
          }
        }
        if (p.loop_n_core_full > 0) {
          const size_t nf_ep = static_cast<size_t>(p.loop_n_core_full);
          const size_t layer_data_b = p.kv_copy * p.kv_elem_bytes;
          const size_t layer_bsc_b  = p.kv_bsc_copy;
          const size_t layer_sc_b   = p.kv_sc_copy * sizeof(float);
          const uint64_t off_k = off;
          const uint64_t off_v = ckpt_align64(off_k + static_cast<uint64_t>(nf_ep) * layer_data_b);
          uint64_t next_off    = ckpt_align64(off_v + static_cast<uint64_t>(nf_ep) * layer_data_b);
          uint64_t off_ksc = 0, off_vsc = 0, off_ks = 0, off_vs = 0;
          if (p.kv_dtype == kCkptKvDtypeNvfp4) {
            off_ksc = next_off;
            off_vsc = ckpt_align64(off_ksc + static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            off_ks  = ckpt_align64(off_vsc + static_cast<uint64_t>(nf_ep) * layer_bsc_b);
            off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(nf_ep) * layer_sc_b);
            next_off = ckpt_align64(off_vs + static_cast<uint64_t>(nf_ep) * layer_sc_b);
          } else if (p.kv_dtype == kCkptKvDtypeFp8) {
            off_ks  = next_off;
            off_vs  = ckpt_align64(off_ks  + static_cast<uint64_t>(nf_ep) * layer_sc_b);
            next_off = ckpt_align64(off_vs + static_cast<uint64_t>(nf_ep) * layer_sc_b);
          }
          if (ep_ok) {
            for (size_t j = 0; j < nf_ep; ++j) {
              const size_t fi = static_cast<size_t>(eng->loop_core_full_first) + j;
              const size_t dst_off     = static_cast<size_t>(slot_id) * lkv_seq  + j * kv_layer;
              const size_t dst_bsc_off = static_cast<size_t>(slot_id) * lbsc_seq + j * kv_bsc_layer;
              const size_t dst_sc_off  = static_cast<size_t>(slot_id) * lsc_seq  + j * kv_sc_layer;
              if (p.kv_dtype == kCkptKvDtypeNvfp4) {
                uint8_t* pk   = is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_f8   + dst_off)     : eng->loop_single_state[ep].d_kv_k_f8[fi];
                uint8_t* pv   = is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_f8   + dst_off)     : eng->loop_single_state[ep].d_kv_v_f8[fi];
                uint8_t* pksc = is_batch ? (eng->loop_batch_state[ep].d_b_kv_ksc_f4 + dst_bsc_off) : eng->loop_single_state[ep].d_kv_ksc_f4[fi];
                uint8_t* pvsc = is_batch ? (eng->loop_batch_state[ep].d_b_kv_vsc_f4 + dst_bsc_off) : eng->loop_single_state[ep].d_kv_vsc_f4[fi];
                float*   pks  = is_batch ? (eng->loop_batch_state[ep].d_b_kv_ks_f8  + dst_sc_off)  : eng->loop_single_state[ep].d_kv_ks_f8[fi];
                float*   pvs  = is_batch ? (eng->loop_batch_state[ep].d_b_kv_vs_f8  + dst_sc_off)  : eng->loop_single_state[ep].d_kv_vs_f8[fi];
                CUDA_CHECK(cudaMemcpyAsync(pk,   in_buf + off_k   + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pv,   in_buf + off_v   + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pksc, in_buf + off_ksc + j * layer_bsc_b,  layer_bsc_b,  cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pvsc, in_buf + off_vsc + j * layer_bsc_b,  layer_bsc_b,  cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pks,  in_buf + off_ks  + j * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pvs,  in_buf + off_vs  + j * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
              } else if (p.kv_dtype == kCkptKvDtypeFp8) {
                uint8_t* pk  = is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_f8  + dst_off)    : eng->loop_single_state[ep].d_kv_k_f8[fi];
                uint8_t* pv  = is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_f8  + dst_off)    : eng->loop_single_state[ep].d_kv_v_f8[fi];
                float*   pks = is_batch ? (eng->loop_batch_state[ep].d_b_kv_ks_f8 + dst_sc_off) : eng->loop_single_state[ep].d_kv_ks_f8[fi];
                float*   pvs = is_batch ? (eng->loop_batch_state[ep].d_b_kv_vs_f8 + dst_sc_off) : eng->loop_single_state[ep].d_kv_vs_f8[fi];
                CUDA_CHECK(cudaMemcpyAsync(pk,  in_buf + off_k  + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pv,  in_buf + off_v  + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pks, in_buf + off_ks + j * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pvs, in_buf + off_vs + j * layer_sc_b,   layer_sc_b,   cudaMemcpyHostToDevice, eng->stream));
              } else if (p.kv_dtype == kCkptKvDtypeFp16) {
                __half* pk = is_batch ? (eng->loop_batch_state[ep].d_b_kv_k_h + dst_off) : eng->loop_single_state[ep].d_kv_k_h[fi];
                __half* pv = is_batch ? (eng->loop_batch_state[ep].d_b_kv_v_h + dst_off) : eng->loop_single_state[ep].d_kv_v_h[fi];
                CUDA_CHECK(cudaMemcpyAsync(pk, in_buf + off_k + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pv, in_buf + off_v + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
              } else {
                float* pk = is_batch ? (eng->loop_batch_state[ep].d_b_kv_k + dst_off) : eng->loop_single_state[ep].d_kv_k[fi];
                float* pv = is_batch ? (eng->loop_batch_state[ep].d_b_kv_v + dst_off) : eng->loop_single_state[ep].d_kv_v[fi];
                CUDA_CHECK(cudaMemcpyAsync(pk, in_buf + off_k + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
                CUDA_CHECK(cudaMemcpyAsync(pv, in_buf + off_v + j * layer_data_b, layer_data_b, cudaMemcpyHostToDevice, eng->stream));
              }
            }
          }
          off = next_off;

          if (p.flags & kCkptFlagHasQsa) {
            if (p.qsa_blks > 0) {
              const size_t per_layer_blk_b = static_cast<size_t>(p.qsa_blks) * 128u * sizeof(uint16_t);
              const uint64_t off_blkk = off;
              off = ckpt_align64(off + static_cast<uint64_t>(nf_ep) * per_layer_blk_b);
              uint64_t off_l2 = 0;
              const bool payload_has_l2 = ((p.flags & kCkptFlagHasQsaL2) != 0 && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes == kQsaL2SbBytes);
              if ((p.flags & kCkptFlagHasQsaL2) != 0 && p.qsa_l2_sbs > 0 && p.qsa_l2_sb_bytes > 0) {
                off_l2 = off;
                off = ckpt_align64(off + static_cast<uint64_t>(nf_ep) * static_cast<uint64_t>(p.qsa_l2_sbs) * static_cast<uint64_t>(p.qsa_l2_sb_bytes));
              }
              if (ep_ok && eng->qsa_loaded) {
                const uint32_t n_sbs_r = static_cast<uint32_t>((p.qsa_blks + 7) >> 3);
                const bool l2_dtype_match = (((p.flags & kCkptFlagQsaFp8BlkK) != 0) == eng->qsa_fp8_blkk);
                for (size_t j = 0; j < nf_ep; ++j) {
                  const uint8_t* src_blk = in_buf + off_blkk + j * per_layer_blk_b;
                  if (is_batch) {
                    auto& lb = eng->loop_batch_state[ep];
                    const size_t sl_idx = static_cast<size_t>(slot_id) * nf_ep + j;
                    if (!eng->qsa_fp8_blkk && lb.d_b_qsa_blk_k) {
                      CUDA_CHECK(cudaMemcpyAsync(lb.d_b_qsa_blk_k + sl_idx * max_blks * 128u, src_blk, per_layer_blk_b, cudaMemcpyHostToDevice, eng->stream));
                      if (lb.d_b_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                        if (payload_has_l2 && l2_dtype_match) {
                          const size_t l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(kQsaL2SbBytes);
                          CUDA_CHECK(cudaMemcpyAsync(lb.d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes, in_buf + off_l2 + j * l2_b, l2_b, cudaMemcpyHostToDevice, eng->stream));
                        } else {
                          k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, eng->stream>>>(
                              lb.d_b_qsa_blk_k + sl_idx * max_blks * 128u, lb.d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                              nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                        }
                      }
                    } else if (eng->qsa_fp8_blkk && lb.d_b_qsa_blk_k_f8 && eng->d_qsa_scores_u) {
                      uint8_t* dst_f8 = lb.d_b_qsa_blk_k_f8 + sl_idx * eng->qsa_fp8_layer_bytes;
                      __half* stage_h = reinterpret_cast<__half*>(eng->d_qsa_scores_u);
                      const int32_t st_cap_raw = static_cast<int32_t>(std::max<size_t>(8u, (static_cast<size_t>(eng->qsa_score_tile_m) * max_blks) / 128u));
                      const int32_t st_cap = std::max<int32_t>(8, st_cap_raw & ~7);
                      for (int32_t b0 = 0; b0 < p.qsa_blks; b0 += st_cap) {
                        const int32_t nb_c = std::min<int32_t>(st_cap, p.qsa_blks - b0);
                        CUDA_CHECK(cudaMemcpyAsync(stage_h, src_blk + static_cast<size_t>(b0) * 128u * sizeof(uint16_t),
                                                   static_cast<size_t>(nb_c) * 128u * sizeof(uint16_t),
                                                   cudaMemcpyHostToDevice, eng->stream));
                        k_qsa_fp16_to_fp8_blkk<<<static_cast<uint32_t>(nb_c), 128, 0, eng->stream>>>(
                            stage_h, dst_f8 + static_cast<size_t>(b0 >> 3) * sizeof(QsaFp8BlkGroup), nb_c);
                        CUDA_CHECK(cudaStreamSynchronize(eng->stream));
                      }
                      if (lb.d_b_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                        k_qsa_build_l2_range<true><<<n_sbs_r, 128, 0, eng->stream>>>(
                            dst_f8, lb.d_b_qsa_blk_k_l2 + sl_idx * eng->qsa_l2_layer_bytes,
                            nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                      }
                    }
                  } else {
                    auto& ls = eng->loop_single_state[ep];
                    if (ls.d_qsa_blk_k) {
                      CUDA_CHECK(cudaMemcpyAsync(ls.d_qsa_blk_k + j * max_blks * 128u, src_blk, per_layer_blk_b, cudaMemcpyHostToDevice, eng->stream));
                      if (ls.d_qsa_blk_k_l2 && eng->qsa_l2_layer_bytes > 0) {
                        if (payload_has_l2 && ((p.flags & kCkptFlagQsaFp8BlkK) == 0)) {
                          const size_t l2_b = static_cast<size_t>(p.qsa_l2_sbs) * static_cast<size_t>(kQsaL2SbBytes);
                          CUDA_CHECK(cudaMemcpyAsync(ls.d_qsa_blk_k_l2 + j * eng->qsa_l2_layer_bytes, in_buf + off_l2 + j * l2_b, l2_b, cudaMemcpyHostToDevice, eng->stream));
                        } else {
                          k_qsa_build_l2_range<false><<<n_sbs_r, 128, 0, eng->stream>>>(
                              ls.d_qsa_blk_k + j * max_blks * 128u, ls.d_qsa_blk_k_l2 + j * eng->qsa_l2_layer_bytes,
                              nullptr, p.qsa_blks, static_cast<int32_t>(max_blks), eng->qsa_rotary_dim, eng->cfg.rope_theta, 0);
                        }
                      }
                    }
                  }
                }
              }
            }
            const size_t per_layer_raw_b = 4u * 128u * sizeof(uint16_t);
            if (ep_ok && eng->qsa_loaded) {
              for (size_t j = 0; j < nf_ep; ++j) {
                __half* dst_raw = is_batch
                    ? (eng->loop_batch_state[ep].d_b_qsa_raw_k ? (eng->loop_batch_state[ep].d_b_qsa_raw_k + (static_cast<size_t>(slot_id) * nf_ep + j) * kBatchQsaRawRing * 128u + ring_off) : nullptr)
                    : (eng->loop_single_state[ep].d_qsa_raw_k ? (eng->loop_single_state[ep].d_qsa_raw_k + j * kQsaRawRing * 128u + ring_off) : nullptr);
                if (dst_raw) {
                  CUDA_CHECK(cudaMemcpyAsync(dst_raw, in_buf + off + j * per_layer_raw_b, per_layer_raw_b, cudaMemcpyHostToDevice, eng->stream));
                }
              }
            }
            off = ckpt_align64(off + static_cast<uint64_t>(nf_ep) * per_layer_raw_b);
          }
        }
      }
    }

    if (is_batch) {
      if (eng->d_b_mtp_qsa_n_sel) CUDA_CHECK(cudaMemsetAsync(eng->d_b_mtp_qsa_n_sel + slot_id, 0xFF, sizeof(int32_t), eng->stream));
      if (eng->d_b_mtp_qsa_tail0) CUDA_CHECK(cudaMemsetAsync(eng->d_b_mtp_qsa_tail0 + slot_id, 0xFF, sizeof(int32_t), eng->stream));
    } else {
      eng->invalidate_single_mtp_qsa();
    }
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));
  } else
#endif
  {
    // Pure CPU restore path
    if ((p.flags & kCkptFlagHasPle) && p.ple_elems > 0) {
      float* dst = is_batch
          ? eng->cpu_slots[static_cast<size_t>(slot_id)].ple_conv.data()
          : eng->cpu_ple_conv_state.data();
      memcpy(dst, in_buf + off, p.ple_elems * sizeof(float));
      off = ckpt_align64(off + p.ple_elems * sizeof(float));
    }
    if (p.gdn_c_seq > 0) {
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        float* dst = is_batch
            ? eng->cpu_slots[static_cast<size_t>(slot_id)].gdn_conv[static_cast<size_t>(i)].data()
            : eng->cpu_gdn_conv[static_cast<size_t>(i)].data();
        memcpy(dst, in_buf + off + static_cast<size_t>(i) * p.gdn_c_layer * sizeof(float), p.gdn_c_layer * sizeof(float));
      }
      off = ckpt_align64(off + p.gdn_c_seq * sizeof(float));
    }
    if (p.gdn_s_seq > 0) {
      for (int i = 0; i < eng->cfg.n_linear; ++i) {
        float* dst = is_batch
            ? eng->cpu_slots[static_cast<size_t>(slot_id)].gdn_S[static_cast<size_t>(i)].data()
            : eng->cpu_gdn_S[static_cast<size_t>(i)].data();
        memcpy(dst, in_buf + off + static_cast<size_t>(i) * p.gdn_s_layer * sizeof(float), p.gdn_s_layer * sizeof(float));
      }
      off = ckpt_align64(off + p.gdn_s_seq * sizeof(float));
    }
    const size_t n_full = static_cast<size_t>(std::max<int32_t>(0, eng->cfg.n_full));
    const size_t layer_b = p.kv_copy * sizeof(float);
    for (size_t i = 0; i < n_full; ++i) {
      float* pk = is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].kv_k[i].data() : eng->cpu_kv_k[i].data();
      memcpy(pk, in_buf + off + i * layer_b, layer_b);
    }
    off = ckpt_align64(off + static_cast<uint64_t>(n_full) * layer_b);
    for (size_t i = 0; i < n_full; ++i) {
      float* pv = is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].kv_v[i].data() : eng->cpu_kv_v[i].data();
      memcpy(pv, in_buf + off + i * layer_b, layer_b);
    }
    off = ckpt_align64(off + static_cast<uint64_t>(n_full) * layer_b);
    if (p.flags & kCkptFlagHasMtp) {
      if (eng->has_mtp) {
        float* mk = is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_k.data() : eng->cpu_mtp_kv_k.data();
        float* mv = is_batch ? eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_v.data() : eng->cpu_mtp_kv_v.data();
        memcpy(mk, in_buf + off, layer_b); off = ckpt_align64(off + layer_b);
        memcpy(mv, in_buf + off, layer_b); off = ckpt_align64(off + layer_b);
      } else {
        off = ckpt_align64(off + layer_b);
        off = ckpt_align64(off + layer_b);
      }
      if (p.tail_rows > 0 && p.hc_dim > 0) {
        const size_t row_b = static_cast<size_t>(p.hc_dim) * sizeof(float);
        if (eng->has_mtp) {
          if (is_batch) {
            const size_t last_off = static_cast<size_t>(p.tail_rows - 1) * row_b;
            memcpy(eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_rin_last.data(), in_buf + off + last_off, row_b);
            eng->cpu_slots[static_cast<size_t>(slot_id)].mtp_kv_len = (p.mtp_kv_len == p.klen - 1) ? (p.klen - 1) : -1;
          } else {
            for (int32_t r = 0; r < p.tail_rows; ++r) {
              const int32_t pos = p.mtp_rin_start + r;
              if (pos >= 0 && static_cast<size_t>(pos) < eng->cpu_mtp_rin_hist.size()) {
                const float* src_r = reinterpret_cast<const float*>(in_buf + off + static_cast<size_t>(r) * row_b);
                eng->cpu_mtp_rin_hist[static_cast<size_t>(pos)].assign(src_r, src_r + p.hc_dim);
              }
            }
          }
        }
        off = ckpt_align64(off + static_cast<uint64_t>(p.tail_rows) * row_b);
      }
    }
  }

  return p.klen;
}

static inline int32_t strata_slot_import_prefix_state_impl(
    Qwen38Engine* eng,
    int32_t slot_id,
    const uint8_t* in_buf,
    int64_t in_bytes) {
  if (!eng || !in_buf || in_bytes <= 0) return -1;

  try {
    // Auto-decode bit-exact NTLK compressed packets even when kv_codec mode is OFF.
    // Fail closed (-13) on any header/format/CRC32 tamper BEFORE allocating or touching GPU KV/GDN state.
    if (neutr_kv_codec::is_ntlk_packet(in_buf, static_cast<size_t>(in_bytes))) {
      neutr_kv_codec::NeutrLosslessHeader nhdr{};
      const int32_t hrc = neutr_kv_codec::validate_ntlk_envelope(
          in_buf, static_cast<size_t>(in_bytes), &nhdr);
      if (hrc != neutr_kv_codec::kOk) return -13;
      const uint64_t max_raw_bytes = ckpt_detail::compute_max_import_raw_bytes(eng, slot_id);
      if (max_raw_bytes < sizeof(StrataCkptPayloadHeader) ||
          nhdr.orig_bytes < sizeof(StrataCkptPayloadHeader) ||
          nhdr.orig_bytes > max_raw_bytes) {
        return -13;
      }
      std::vector<uint8_t> raw(static_cast<size_t>(nhdr.orig_bytes));
      size_t raw_written = 0u;
      void* primary_stream = nullptr;
#ifdef STRATA_GPU
      if (eng->cfg.use_cuda) primary_stream = static_cast<void*>(eng->stream);
#endif
      const int32_t drc = eng->kv_codec.decode_bytes(
          in_buf, static_cast<size_t>(in_bytes),
          raw.data(), raw.size(), &raw_written, primary_stream);
      if (drc != neutr_kv_codec::kOk || raw_written != raw.size()) {
        return -13;
      }
      return strata_slot_import_raw_ntst_impl(
          eng, slot_id, raw.data(), static_cast<int64_t>(raw_written));
    }

    return strata_slot_import_raw_ntst_impl(eng, slot_id, in_buf, in_bytes);
  } catch (const std::bad_alloc&) {
    return -12;
  }
}

// =============================================================================
// Tier 2: Grace 20-Core Cortex-X925 Coherent SoC & Shadow Suffix Hint Helpers
// =============================================================================

static constexpr int32_t kCpuSuffixHintMaxLen   = 15;
static constexpr int32_t kCpuSuffixHintExMaxLen = 63;

struct CpuSuffixHintSlot {
  int32_t  len              = 0;
  int32_t  ids[64]{};
  int32_t  matched_len      = 0;
  int32_t  from_cursor      = 0;
  int32_t  source_kind      = 0;
  int32_t  recommended_tier = 16;  // 16, 32, or 64 (neutr_spec::WideVerifyTier)
  uint64_t gen              = 0;
};

struct CpuSuffixHintExMeta {
  int32_t matched_len      = 0;
  int32_t from_cursor      = 0;
  int32_t source_kind      = 0;
  int32_t recommended_tier = 16;
};

struct CpuSuffixHintBank {
  // Indices [0 .. kMaxBatchSlots-1] map to batch slots; index kMaxBatchSlots maps to single-seq (slot_id < 0).
  CpuSuffixHintSlot slots[kMaxBatchSlots + 1]{};
};

static inline CpuSuffixHintBank& cpu_suffix_hint_bank() {
  static CpuSuffixHintBank bank;
  return bank;
}

static inline int32_t strata_slot_set_cpu_suffix_hints_impl(
    const Qwen38Engine* eng,
    int32_t slot_id,
    const int32_t* draft_ids,
    int32_t len) {
  (void)eng;
  const int32_t idx = (slot_id < 0) ? kMaxBatchSlots : slot_id;
  if (idx < 0 || idx > kMaxBatchSlots) return -1;
  auto& sl = cpu_suffix_hint_bank().slots[idx];
  if (!draft_ids || len <= 0) {
    sl.len              = 0;
    sl.matched_len      = 0;
    sl.from_cursor      = 0;
    sl.source_kind      = 0;
    sl.recommended_tier = 16;
    ++sl.gen;
    return 0;
  }
  const int32_t n = std::min<int32_t>(len, kCpuSuffixHintMaxLen);
  memcpy(sl.ids, draft_ids, static_cast<size_t>(n) * sizeof(int32_t));
  sl.len              = n;
  sl.matched_len      = 0;
  sl.from_cursor      = 0;
  sl.source_kind      = 0;
  sl.recommended_tier = 16;
  ++sl.gen;
  return n;
}

static inline int32_t strata_slot_set_cpu_suffix_hints_ex_impl(
    const Qwen38Engine* eng,
    int32_t slot_id,
    const int32_t* hint_ids,
    int32_t hint_len,
    int32_t matched_len,
    int32_t from_cursor,
    int32_t source_kind,
    int32_t recommended_tier) {
  (void)eng;
  const int32_t idx = (slot_id < 0) ? kMaxBatchSlots : slot_id;
  if (idx < 0 || idx > kMaxBatchSlots) return -1;
  auto& sl = cpu_suffix_hint_bank().slots[idx];
  if (!hint_ids || hint_len <= 0) {
    sl.len              = 0;
    sl.matched_len      = 0;
    sl.from_cursor      = 0;
    sl.source_kind      = 0;
    sl.recommended_tier = 16;
    ++sl.gen;
    return 0;
  }
  const int32_t n = std::min<int32_t>(hint_len, kCpuSuffixHintExMaxLen);
  memcpy(sl.ids, hint_ids, static_cast<size_t>(n) * sizeof(int32_t));
  sl.len              = n;
  sl.matched_len      = std::max<int32_t>(0, matched_len);
  sl.from_cursor      = (from_cursor != 0) ? 1 : 0;
  sl.source_kind      = source_kind;
  sl.recommended_tier = (recommended_tier >= 64) ? 64 : ((recommended_tier >= 32) ? 32 : 16);
  ++sl.gen;
  return n;
}

static inline int32_t strata_slot_consume_cpu_suffix_hints_impl(
    int32_t slot_id,
    int32_t max_k,
    int32_t* out_draft_ids) {
  const int32_t idx = (slot_id < 0) ? kMaxBatchSlots : slot_id;
  if (idx < 0 || idx > kMaxBatchSlots || !out_draft_ids || max_k <= 0) return 0;
  auto& sl = cpu_suffix_hint_bank().slots[idx];
  const int32_t n = std::min<int32_t>(sl.len, std::min<int32_t>(max_k, kCpuSuffixHintMaxLen));
  if (n <= 0) return 0;
  memcpy(out_draft_ids, sl.ids, static_cast<size_t>(n) * sizeof(int32_t));
  sl.len = 0;  // One-shot consume so stale hints are never reused across rounds!
  return n;
}

static inline int32_t strata_slot_consume_cpu_suffix_hints_ex_impl(
    int32_t slot_id,
    int32_t max_k,
    int32_t* out_draft_ids,
    CpuSuffixHintExMeta* out_meta) {
  if (out_meta) *out_meta = CpuSuffixHintExMeta{};
  const int32_t idx = (slot_id < 0) ? kMaxBatchSlots : slot_id;
  if (idx < 0 || idx > kMaxBatchSlots || !out_draft_ids || max_k <= 0) return 0;
  auto& sl = cpu_suffix_hint_bank().slots[idx];
  const int32_t n = std::min<int32_t>(sl.len, std::min<int32_t>(max_k, kCpuSuffixHintExMaxLen));
  if (n <= 0) return 0;
  memcpy(out_draft_ids, sl.ids, static_cast<size_t>(n) * sizeof(int32_t));
  if (out_meta) {
    out_meta->matched_len      = sl.matched_len;
    out_meta->from_cursor      = sl.from_cursor;
    out_meta->source_kind      = sl.source_kind;
    out_meta->recommended_tier = sl.recommended_tier;
  }
  sl.len = 0;  // One-shot consume so stale hints are never reused across rounds!
  return n;
}

// Exposes the exact mmap'd `ple_host_ptr` (when `--ple-io ram` is active) so the
// Grace X925 async PLE row prefetcher warms the EXACT virtual pages & coherent
// L2/L3/SLC lines before GPU Layer 0/1 reads them.
static inline const uint8_t* strata_get_ple_host_ptr_impl(
    const Qwen38Engine* eng,
    int64_t* out_nbytes,
    int32_t* out_row_bytes) {
  if (!eng || eng->ple_io_nvme || !eng->ple_host_ptr || eng->cfg.ple_layer_id < 0) {
    if (out_nbytes) *out_nbytes = 0;
    if (out_row_bytes) *out_row_bytes = 0;
    return nullptr;
  }
  if (out_nbytes) *out_nbytes = eng->cfg.ple_table.nbytes;
  if (out_row_bytes) *out_row_bytes = eng->ple_row_bytes;
  return eng->ple_host_ptr;
}

}  // namespace strata
