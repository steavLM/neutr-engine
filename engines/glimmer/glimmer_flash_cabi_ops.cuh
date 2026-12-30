// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_flash_cabi_ops.cuh — C ABI Sections 5-11: Prefix Cache, Telemetry, Wave 5/8/11
//
// Part of the single-TU modular decomposition of `strata_glimmer_flash.cu`.
// Included strictly in order by `strata_glimmer_flash.cu` so the 42 Glimmer
// kernel headers (non-template __global__) and `neutr_splines.cuh`
// (__constant__ c_spline_meta) keep exact single-TU linkage and 0 B spills.
// =============================================================================
#pragma once

extern "C" {

// -----------------------------------------------------------------------------
// 5. GPU & Host Prefix Snapshot Cache (52L KV + 5L DFlash-2 Context KV)
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_gpu_prefix_save(
    GlimmerHandle* h,
    int32_t slot_id,
    int32_t prefix_slot_id,
    size_t* out_bytes_or_null) {
  using namespace glimmer_engine;
  if (!h || slot_id < 0 || slot_id >= h->max_slots || prefix_slot_id < 0) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  // KIVI-2 / keepkv20 store global KV in `kivi2_rt` and unmap global VMM pages (`global_vmm_pages=0`).
  if (h->is_kivi2_mode()) return GLIMMER_ERR_UNSUPPORTED;
  if (slot_id == 0) h->flush_pending_ar_taps_slot0();
  const int32_t seq_len = h->slot_seq_len[slot_id];
  if (seq_len <= 0) return GLIMMER_ERR_STATE;

  auto& ps = h->gpu_prefixes[prefix_slot_id];
  const size_t prev_bytes = ps.total_bytes();
  h->gpu_prefix_used_bytes = (h->gpu_prefix_used_bytes >= prev_bytes)
                                 ? (h->gpu_prefix_used_bytes - prev_bytes)
                                 : 0ull;
  ps.free_gpu();

  size_t swa_total  = 0;
  size_t glob_total = 0;
  if (h->is_tp()) {
    size_t tp_kv_b = 0;
    if (!h->tp->gpu_prefix_save(slot_id, prefix_slot_id, seq_len, &tp_kv_b)) {
      return GLIMMER_ERR_OOM;
    }
    swa_total = tp_kv_b;
  } else {
    const int32_t swa_toks = std::min<int32_t>(seq_len, GLIMMER_SLIDING_WINDOW);
    const size_t swa_per_layer =
        glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(swa_toks, sizeof(glimmer_attn::BF16Block16KV));
    const size_t glob_per_layer =
        glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(seq_len, h->kv.global_blk16_bytes);
    swa_total  = static_cast<size_t>(kNumSwaLayers) * swa_per_layer;
    glob_total = static_cast<size_t>(kNumGlobLayers) * glob_per_layer;

    if (cudaMalloc(&ps.d_swa, swa_total) != cudaSuccess ||
        cudaMalloc(&ps.d_global, glob_total) != cudaSuccess) {
      ps.free_gpu();
      return GLIMMER_ERR_OOM;
    }
    for (int32_t s = 0; s < kNumSwaLayers; ++s) {
      const uint8_t* src = reinterpret_cast<const uint8_t*>(h->kv.swa_base_ptr()) +
                           (static_cast<size_t>(slot_id) * kNumSwaLayers + s) * h->kv.swa_layer_bytes;
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ps.d_swa) + static_cast<size_t>(s) * swa_per_layer,
                      src, swa_per_layer, cudaMemcpyDeviceToDevice, h->stream);
    }
    for (int32_t g = 0; g < kNumGlobLayers; ++g) {
      const uint8_t* src = h->kv.global_base_bytes() +
                           (static_cast<size_t>(slot_id) * kNumGlobLayers + g) * h->kv.global_layer_bytes;
      cudaMemcpyAsync(reinterpret_cast<uint8_t*>(ps.d_global) + static_cast<size_t>(g) * glob_per_layer,
                      src, glob_per_layer, cudaMemcpyDeviceToDevice, h->stream);
    }
  }

  size_t df2_bytes = 0;
  int32_t df2_toks = 0;
  if (h->has_dflash && h->dflash.d_kc_pool != nullptr) {
    const int32_t df2_swa    = h->dflash.cfg.sliding_window;
    const int32_t df2_slices = h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads;
    df2_toks = std::min<int32_t>(seq_len, df2_swa);
    const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
    const size_t comp_elems     = static_cast<size_t>(df2_slices) * df2_toks * 128;
    const size_t one_bytes      = comp_elems * sizeof(__half);
    if (cudaMalloc(&ps.d_df2_k, one_bytes) != cudaSuccess ||
        cudaMalloc(&ps.d_df2_v, one_bytes) != cudaSuccess) {
      if (h->is_tp()) h->tp->gpu_prefix_free(prefix_slot_id);
      ps.free_gpu();
      return GLIMMER_ERR_OOM;
    }
    const __half* src_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    const __half* src_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    if (df2_toks == df2_swa) {
      cudaMemcpyAsync(ps.d_df2_k, src_k, one_bytes, cudaMemcpyDeviceToDevice, h->stream);
      cudaMemcpyAsync(ps.d_df2_v, src_v, one_bytes, cudaMemcpyDeviceToDevice, h->stream);
    } else {
      dim3 g_pk(static_cast<unsigned>((df2_toks + 3) / 4), static_cast<unsigned>(df2_slices));
      k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(
          src_k, reinterpret_cast<__half*>(ps.d_df2_k), df2_toks, df2_swa);
      k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(
          src_v, reinterpret_cast<__half*>(ps.d_df2_v), df2_toks, df2_swa);
    }
    df2_bytes = 2 * one_bytes;
  }

  size_t last_hid_bytes = 0;
  const bool src_has_hid = h->has_valid_last_hidden(slot_id);
  if (src_has_hid) {
    const size_t hid_b = static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16);
    if (cudaMalloc(&ps.d_last_hidden, hid_b) != cudaSuccess) {
      if (h->is_tp()) h->tp->gpu_prefix_free(prefix_slot_id);
      ps.free_gpu();
      return GLIMMER_ERR_OOM;
    }
    cudaMemcpyAsync(ps.d_last_hidden,
                    h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
                    hid_b, cudaMemcpyDeviceToDevice, h->stream);
    last_hid_bytes = hid_b;
  }

  if (cudaStreamSynchronize(h->stream) != cudaSuccess) {
    if (h->is_tp()) h->tp->gpu_prefix_free(prefix_slot_id);
    ps.free_gpu();
    return GLIMMER_ERR_CUDA;
  }
  ps.seq_len         = seq_len;
  ps.df2_toks        = df2_toks;
  ps.swa_bytes       = swa_total;
  ps.global_bytes    = glob_total;
  ps.df2_kv_bytes    = df2_bytes;
  ps.has_last_hidden = src_has_hid;
  ps.last_argmax_tok = (src_has_hid && static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size())
                           ? h->slot_last_argmax_tok[static_cast<size_t>(slot_id)]
                           : -1;
  ps.prefix_tokens   = h->slot_tokens[slot_id];
  const size_t total_saved = swa_total + glob_total + df2_bytes + last_hid_bytes;
  h->gpu_prefix_used_bytes += total_saved;
  if (out_bytes_or_null) *out_bytes_or_null = total_saved;
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_gpu_prefix_load(
    GlimmerHandle* h,
    int32_t slot_id,
    int32_t prefix_slot_id) {
  using namespace glimmer_engine;
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  // KIVI-2 / keepkv20 store global KV in `kivi2_rt` and unmap global VMM pages (`global_vmm_pages=0`).
  if (h->is_kivi2_mode()) return GLIMMER_ERR_UNSUPPORTED;
  auto it = h->gpu_prefixes.find(prefix_slot_id);
  if (it == h->gpu_prefixes.end() || it->second.seq_len <= 0) return GLIMMER_ERR_STATE;
  const auto& ps = it->second;

  if (h->is_tp()) {
    int32_t tp_seq = 0;
    if (!h->tp->gpu_prefix_load(slot_id, prefix_slot_id, &tp_seq)) return GLIMMER_ERR_OOM;
  } else {
    if (!h->kv.ensure_slot_capacity(slot_id, ps.seq_len, h->stream)) return GLIMMER_ERR_OOM;

    const size_t swa_per_layer  = ps.swa_bytes / static_cast<size_t>(kNumSwaLayers);
    const size_t glob_per_layer = ps.global_bytes / static_cast<size_t>(kNumGlobLayers);
    for (int32_t s = 0; s < kNumSwaLayers; ++s) {
      uint8_t* dst = reinterpret_cast<uint8_t*>(h->kv.swa_base_ptr()) +
                     (static_cast<size_t>(slot_id) * kNumSwaLayers + s) * h->kv.swa_layer_bytes;
      cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(ps.d_swa) + static_cast<size_t>(s) * swa_per_layer,
                      swa_per_layer, cudaMemcpyDeviceToDevice, h->stream);
    }
    for (int32_t g = 0; g < kNumGlobLayers; ++g) {
      uint8_t* dst = h->kv.global_base_bytes() +
                     (static_cast<size_t>(slot_id) * kNumGlobLayers + g) * h->kv.global_layer_bytes;
      cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(ps.d_global) + static_cast<size_t>(g) * glob_per_layer,
                      glob_per_layer, cudaMemcpyDeviceToDevice, h->stream);
    }
  }
  if (h->has_dflash && ps.d_df2_k != nullptr && ps.d_df2_v != nullptr) {
    const int32_t df2_swa    = h->dflash.cfg.sliding_window;
    const int32_t df2_slices = h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads;
    const int32_t df2_toks   = (ps.df2_toks > 0) ? ps.df2_toks : df2_swa;
    const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
    __half* dst_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    __half* dst_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    if (df2_toks == df2_swa) {
      const size_t one_bytes = df2_slot_elems * sizeof(__half);
      cudaMemcpyAsync(dst_k, ps.d_df2_k, one_bytes, cudaMemcpyDeviceToDevice, h->stream);
      cudaMemcpyAsync(dst_v, ps.d_df2_v, one_bytes, cudaMemcpyDeviceToDevice, h->stream);
    } else {
      dim3 g_up(static_cast<unsigned>((df2_toks + 3) / 4), static_cast<unsigned>(df2_slices));
      k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(
          reinterpret_cast<const __half*>(ps.d_df2_k), dst_k, df2_toks, df2_swa);
      k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(
          reinterpret_cast<const __half*>(ps.d_df2_v), dst_v, df2_toks, df2_swa);
    }
    h->dflash.rollback_kv(slot_id, ps.seq_len, h->stream);
  }
  // Rebuild :8086 QSA-4M / QSA / NoPe-Gist metadata from restored global KV!
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (!h->is_tp()) {
    h->hyperprefill_qsa_ws.reset_slot(slot_id);
    if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
      h->qsa4m.rebuild_slot(h->kv, slot_id, ps.seq_len, h->stream);
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      (void)glimmer_qsa::launch_glimmer_qsa_rebuild_slot(h->kv, h->qsa_cache, slot_id, ps.seq_len, h->stream);
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_FULL_VMM &&
               h->selective_kv_active && h->selkv_rt.ready) {
      (void)h->selkv_rt.rebuild_slot(h->kv, slot_id, ps.seq_len, h->stream);
    } else if (h->is_nope_kv_mode()) {
      h->nope_slots[slot_id].reset_slot(h->stream);
      if (h->narmer_orbital.ready) h->narmer_orbital.evict_slot(slot_id, h->nvme_pager);
      h->sync_nope_slot_from_kv(slot_id, ps.seq_len, h->stream);
    }
  }
#endif
  // Audit #7 Bug C Fix: Replay saved prefix tokens into SAM & DynCtx instead of blinding SAM!
  if (h->sam_ready && h->use_sam) {
    h->sam_pool.reset_slot(slot_id, h->stream);
    if (!ps.prefix_tokens.empty()) {
      const int32_t n_pt = static_cast<int32_t>(ps.prefix_tokens.size());
      for (int32_t off = 0; off < n_pt; off += h->prefill_chunk_cap) {
        const int32_t ch = std::min<int32_t>(h->prefill_chunk_cap, n_pt - off);
        cudaMemcpyAsync(h->d_tok_ids, ps.prefix_tokens.data() + off,
                        static_cast<size_t>(ch) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream);
        h->sam_pool.enqueue_ingest(slot_id, h->d_tok_ids, ch, h->stream);
      }
    }
  }
  if (!h->is_tp() && h->dynctx.active) {
    h->dynctx.reset_slot(slot_id, h->stream);
    if (!ps.prefix_tokens.empty()) {
      (void)h->dynctx.ingest_and_pack_host(
          h->lm_weight_view(), slot_id, ps.prefix_tokens.data(),
          static_cast<int32_t>(ps.prefix_tokens.size()), h->stream);
    }
  }
  const bool restored_last_hidden =
      ps.has_last_hidden && ps.d_last_hidden != nullptr && h->d_slot_last_hidden != nullptr;
  if (restored_last_hidden) {
    cudaMemcpyAsync(h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
                    ps.d_last_hidden,
                    static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, h->stream);
  }
  {
    const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
    if (ce_sync != cudaSuccess) {
      std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
      return GLIMMER_ERR_CUDA;
    }
  }

  h->slot_seq_len[slot_id] = ps.seq_len;
  h->slot_sam_len[slot_id] = ps.seq_len;
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
    h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = restored_last_hidden ? 1u : 0u;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
    h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = restored_last_hidden ? ps.seq_len : 0;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
    h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = restored_last_hidden ? ps.last_argmax_tok : -1;
  }
  h->slot_tokens[slot_id]  = ps.prefix_tokens;
  if (slot_id == 0) h->ar_tap_count = 0;
  return GLIMMER_OK;
}

GLIMMER_API void glimmer_gpu_prefix_free(GlimmerHandle* h, int32_t prefix_slot_id) {
  if (!h) return;
  if (h->is_tp()) h->tp->gpu_prefix_free(prefix_slot_id);
  auto it = h->gpu_prefixes.find(prefix_slot_id);
  if (it != h->gpu_prefixes.end()) {
    const size_t freed_b = it->second.total_bytes();
    h->gpu_prefix_used_bytes = (h->gpu_prefix_used_bytes >= freed_b)
                                   ? (h->gpu_prefix_used_bytes - freed_b)
                                   : 0ull;
    it->second.free_gpu();
    h->gpu_prefixes.erase(it);
  }
}

GLIMMER_API int32_t glimmer_host_prefix_save(
    const GlimmerHandle* h,
    int32_t slot_id,
    void* host_buf,
    size_t buf_cap,
    size_t* out_bytes) {
  using namespace glimmer_engine;
  if (!h || slot_id < 0 || slot_id >= h->max_slots || !out_bytes) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  // KIVI-2 / keepkv20 store global KV in `kivi2_rt` and unmap global VMM pages (`global_vmm_pages=0`).
  if (h->is_kivi2_mode()) return GLIMMER_ERR_UNSUPPORTED;
  if (slot_id == 0 && host_buf != nullptr) const_cast<GlimmerHandle*>(h)->flush_pending_ar_taps_slot0();
  const int32_t seq_len = h->slot_seq_len[slot_id];
  // P0-11: Reject saving empty prefix (seq_len <= 0)!
  if (seq_len <= 0) return GLIMMER_ERR_STATE;

  const size_t full_glob_blk16 = h->is_tp()
      ? (h->tp->ranks[0].kv.global_blk16_bytes * 2ull)
      : h->kv.global_blk16_bytes;
  const glimmer_attn::GlobalKVMode eff_gmode = h->is_tp()
      ? h->tp->ranks[0].kv.cfg.global_mode
      : h->kv.cfg.global_mode;

  const int32_t swa_toks = std::min<int32_t>(seq_len, GLIMMER_SLIDING_WINDOW);
  const size_t swa_bytes =
      static_cast<size_t>(kNumSwaLayers) *
      glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(swa_toks, sizeof(glimmer_attn::BF16Block16KV));
  const size_t glob_bytes =
      static_cast<size_t>(kNumGlobLayers) *
      glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(seq_len, full_glob_blk16);
  const int32_t df2_swa    = h->has_dflash ? h->dflash.cfg.sliding_window : 0;
  const int32_t df2_slices = h->has_dflash ? (h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads) : 0;
  const int32_t df2_toks   = (h->has_dflash && h->dflash.d_kc_pool != nullptr)
                                 ? std::min<int32_t>(seq_len, df2_swa) : 0;
  const size_t df2_one     = (df2_toks > 0)
                                 ? (static_cast<size_t>(df2_slices) * df2_toks * 128 * sizeof(__half))
                                 : 0ull;
  const bool has_last_hidden = h->has_valid_last_hidden(slot_id);
  const size_t last_hid_bytes =
      has_last_hidden ? (static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16)) : 0ull;
  const size_t raw_total = sizeof(HostPrefixV3Header) + swa_bytes + glob_bytes + 2 * df2_one + last_hid_bytes;
  const neutr_kv_codec::CodecMode cmode = h->kv_codec.mode();
  if (cmode == neutr_kv_codec::CodecMode::OFF) {
    *out_bytes = raw_total;
    if (host_buf == nullptr) return GLIMMER_OK;
    if (buf_cap < raw_total) return GLIMMER_ERR_BUFFER_SMALL;
  } else {
    if (host_buf == nullptr) {
      *out_bytes = raw_total + neutr_kv_codec::max_packet_overhead_bytes(16u);
      return GLIMMER_OK;
    }
  }

  // GLMRPFX3: 64-byte header + direct zero-bounce-vector D2H copy + compact DF2 + optional 13 KiB last_hidden!
  HostPrefixV3Header hdr{};
  std::memcpy(hdr.base.magic, "GLMRPFX3", 8);
  hdr.base.seq_len      = seq_len;
  hdr.base.global_mode  = static_cast<int32_t>(eff_gmode);
  hdr.base.has_df2      = (df2_one > 0) ? 1 : 0;
  hdr.base.reserved0    = df2_toks;
  hdr.base.swa_bytes    = swa_bytes;
  hdr.base.global_bytes = glob_bytes;
  hdr.base.df2_k_bytes  = df2_one;
  hdr.base.df2_v_bytes  = df2_one;
  hdr.flags             = has_last_hidden ? kHostPrefixFlagHasLastHidden : 0u;
  hdr.last_argmax_tok   = (has_last_hidden && static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size())
                              ? h->slot_last_argmax_tok[static_cast<size_t>(slot_id)]
                              : -1;

  try {
    auto build_glimmer_descs = [&](neutr_kv_codec::NeutrSpanDesc (&descs)[8]) -> uint32_t {
      uint32_t ndescs = 0u;
      uint64_t cursor = 0u;
      auto push_span = [&](uint64_t len, neutr_kv_codec::SpanKind kind,
                           uint16_t block_bytes = 0u, uint16_t cols = 0u,
                           uint16_t stride = 0u, uint8_t scale_w = 0u) {
        if (len == 0u) return;
        neutr_kv_codec::NeutrSpanDesc& d = descs[ndescs++];
        d.byte_offset = cursor;
        d.byte_len    = len;
        d.kind        = static_cast<uint8_t>(kind);
        d.scale_w     = scale_w;
        d.cols        = cols;
        d.stride      = stride;
        d.block_bytes = block_bytes;
        cursor += len;
      };
      push_span(static_cast<uint64_t>(sizeof(HostPrefixV3Header)), neutr_kv_codec::SpanKind::Bytes);
      push_span(static_cast<uint64_t>(swa_bytes), neutr_kv_codec::SpanKind::ByteShuffle2);
      if (glob_bytes > 0ull) {
        if (eff_gmode == glimmer_attn::GlobalKVMode::NVFP4_UNIT && (glob_bytes % 2304ull) == 0ull) {
          push_span(static_cast<uint64_t>(glob_bytes), neutr_kv_codec::SpanKind::PageSplit,
                    /*block_bytes=*/2304u, /*cols=*/2048u, /*stride=*/2304u, /*scale_w=*/1u);
        } else {
          push_span(static_cast<uint64_t>(glob_bytes), neutr_kv_codec::SpanKind::ByteShuffle2);
        }
      }
      push_span(static_cast<uint64_t>(2ull * df2_one), neutr_kv_codec::SpanKind::ByteShuffle2);
      push_span(static_cast<uint64_t>(last_hid_bytes), neutr_kv_codec::SpanKind::ByteShuffle2);
      return ndescs;
    };

    // Direct GPU-gathered NTLK compression for single-GPU mode: avoids host
    // raw buffer allocation and eliminates D2H + H2D raw staging bounces.
    if (cmode == neutr_kv_codec::CodecMode::GPU && !h->is_tp()) {
      neutr_kv_codec::DeviceCopyOp ops[kNumSwaLayers + kNumGlobLayers + 4]{};
      uint32_t nops = 0u;
      uint64_t raw_off = static_cast<uint64_t>(sizeof(HostPrefixV3Header));

      const size_t swa_per_layer = swa_bytes / static_cast<size_t>(kNumSwaLayers);
      for (int32_t s = 0; s < kNumSwaLayers && swa_per_layer > 0; ++s) {
        const uint8_t* src_s = reinterpret_cast<const uint8_t*>(h->kv.swa_base_ptr()) +
                               (static_cast<size_t>(slot_id) * kNumSwaLayers + s) * h->kv.swa_layer_bytes;
        ops[nops++] = neutr_kv_codec::DeviceCopyOp{src_s, raw_off, static_cast<uint64_t>(swa_per_layer)};
        raw_off += static_cast<uint64_t>(swa_per_layer);
      }

      const size_t glob_per_layer = glob_bytes / static_cast<size_t>(kNumGlobLayers);
      for (int32_t g = 0; g < kNumGlobLayers && glob_per_layer > 0; ++g) {
        const uint8_t* src_g = h->kv.global_base_bytes() +
                               (static_cast<size_t>(slot_id) * kNumGlobLayers + g) * h->kv.global_layer_bytes;
        ops[nops++] = neutr_kv_codec::DeviceCopyOp{src_g, raw_off, static_cast<uint64_t>(glob_per_layer)};
        raw_off += static_cast<uint64_t>(glob_per_layer);
      }

      if (df2_one > 0) {
        const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
        const __half* src_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
        const __half* src_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
        if (df2_toks == df2_swa) {
          ops[nops++] = neutr_kv_codec::DeviceCopyOp{src_k, raw_off, static_cast<uint64_t>(df2_one)};
          raw_off += static_cast<uint64_t>(df2_one);
          ops[nops++] = neutr_kv_codec::DeviceCopyOp{src_v, raw_off, static_cast<uint64_t>(df2_one)};
          raw_off += static_cast<uint64_t>(df2_one);
        } else {
          __half* d_pk_k = reinterpret_cast<__half*>(h->d_df2_taps);
          __half* d_pk_v = d_pk_k + (df2_one / sizeof(__half));
          dim3 g_pk(static_cast<unsigned>((df2_toks + 3) / 4), static_cast<unsigned>(df2_slices));
          k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_k, d_pk_k, df2_toks, df2_swa);
          k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_v, d_pk_v, df2_toks, df2_swa);
          ops[nops++] = neutr_kv_codec::DeviceCopyOp{d_pk_k, raw_off, static_cast<uint64_t>(2ull * df2_one)};
          raw_off += static_cast<uint64_t>(2ull * df2_one);
        }
      }

      if (has_last_hidden && last_hid_bytes > 0) {
        ops[nops++] = neutr_kv_codec::DeviceCopyOp{
            h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
            raw_off,
            static_cast<uint64_t>(last_hid_bytes)};
        raw_off += static_cast<uint64_t>(last_hid_bytes);
      }

      neutr_kv_codec::NeutrSpanDesc descs[8]{};
      const uint32_t ndescs = build_glimmer_descs(descs);
      size_t written = 0u;
      const int32_t erc = h->kv_codec.encode_gpu_gathered(
          reinterpret_cast<const uint8_t*>(&hdr), sizeof(hdr),
          ops, nops, raw_total,
          descs, ndescs,
          static_cast<uint8_t*>(host_buf), buf_cap, &written,
          static_cast<void*>(h->stream));
      if (erc == neutr_kv_codec::kOk) {
        *out_bytes = written;
        return GLIMMER_OK;
      }
      if (erc != neutr_kv_codec::kErrUnsupported) {
        *out_bytes = 0u;
        if (erc == neutr_kv_codec::kErrBufSmall) return GLIMMER_ERR_BUFFER_SMALL;
        if (erc == neutr_kv_codec::kErrInvalidArg || erc == neutr_kv_codec::kErrBadDescs) {
          return GLIMMER_ERR_INVALID_ARG;
        }
        return GLIMMER_ERR_CUDA;
      }
    }

    std::vector<uint8_t> raw_vec;
    uint8_t* dst = nullptr;
    if (cmode == neutr_kv_codec::CodecMode::OFF) {
      dst = static_cast<uint8_t*>(host_buf);
    } else {
      raw_vec.resize(raw_total);
      dst = raw_vec.data();
    }
    std::memcpy(dst, &hdr, sizeof(hdr));
    dst += sizeof(hdr);

    if (h->is_tp()) {
      glimmer_attn::GlimmerKVPrefixSnapshot snap;
      if (!h->tp->host_prefix_save_kv(slot_id, seq_len, snap)) return GLIMMER_ERR_CUDA;
      if (snap.swa_host.size() != swa_bytes || snap.global_host.size() != glob_bytes) {
        return GLIMMER_ERR_BAD_FORMAT;
      }
      if (swa_bytes > 0) std::memcpy(dst, snap.swa_host.data(), swa_bytes);
      dst += swa_bytes;
      if (glob_bytes > 0) std::memcpy(dst, snap.global_host.data(), glob_bytes);
      dst += glob_bytes;
    } else {
      const size_t swa_per_layer = swa_bytes / static_cast<size_t>(kNumSwaLayers);
      for (int32_t s = 0; s < kNumSwaLayers && swa_per_layer > 0; ++s) {
        const uint8_t* src_s = reinterpret_cast<const uint8_t*>(h->kv.swa_base_ptr()) +
                               (static_cast<size_t>(slot_id) * kNumSwaLayers + s) * h->kv.swa_layer_bytes;
        cudaMemcpyAsync(dst + static_cast<size_t>(s) * swa_per_layer,
                        src_s, swa_per_layer, cudaMemcpyDeviceToHost, h->stream);
      }
      dst += swa_bytes;

      const size_t glob_per_layer = glob_bytes / static_cast<size_t>(kNumGlobLayers);
      for (int32_t g = 0; g < kNumGlobLayers && glob_per_layer > 0; ++g) {
        const uint8_t* src_g = h->kv.global_base_bytes() +
                               (static_cast<size_t>(slot_id) * kNumGlobLayers + g) * h->kv.global_layer_bytes;
        cudaMemcpyAsync(dst + static_cast<size_t>(g) * glob_per_layer,
                        src_g, glob_per_layer, cudaMemcpyDeviceToHost, h->stream);
      }
      dst += glob_bytes;
    }

    if (df2_one > 0) {
      const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
      const __half* src_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      const __half* src_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      if (df2_toks == df2_swa) {
        cudaMemcpyAsync(dst, src_k, df2_one, cudaMemcpyDeviceToHost, h->stream);
        cudaMemcpyAsync(dst + df2_one, src_v, df2_one, cudaMemcpyDeviceToHost, h->stream);
      } else {
        // Reuse d_df2_taps scratch as contiguous pack buffer with zero cudaMalloc.
        __half* d_pk_k = reinterpret_cast<__half*>(h->d_df2_taps);
        __half* d_pk_v = d_pk_k + (df2_one / sizeof(__half));
        dim3 g_pk(static_cast<unsigned>((df2_toks + 3) / 4), static_cast<unsigned>(df2_slices));
        k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_k, d_pk_k, df2_toks, df2_swa);
        k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_v, d_pk_v, df2_toks, df2_swa);
        cudaMemcpyAsync(dst, d_pk_k, 2 * df2_one, cudaMemcpyDeviceToHost, h->stream);
      }
      dst += 2 * df2_one;
    }
    if (has_last_hidden) {
      cudaMemcpyAsync(dst,
                      h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
                      last_hid_bytes, cudaMemcpyDeviceToHost, h->stream);
    }
    {
      const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
      if (ce_sync != cudaSuccess) {
        std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
        return GLIMMER_ERR_CUDA;
      }
    }
    if (cmode != neutr_kv_codec::CodecMode::OFF) {
      neutr_kv_codec::NeutrSpanDesc descs[8]{};
      const uint32_t ndescs = build_glimmer_descs(descs);
      size_t written = 0u;
      const int32_t erc = h->kv_codec.encode_bytes(
          raw_vec.data(), raw_vec.size(), descs, ndescs,
          static_cast<uint8_t*>(host_buf), buf_cap, &written,
          static_cast<void*>(h->stream));
      if (erc != neutr_kv_codec::kOk) {
        *out_bytes = 0u;
        if (erc == neutr_kv_codec::kErrBufSmall) return GLIMMER_ERR_BUFFER_SMALL;
        if (erc == neutr_kv_codec::kErrInvalidArg || erc == neutr_kv_codec::kErrBadDescs) {
          return GLIMMER_ERR_INVALID_ARG;
        }
        return GLIMMER_ERR_CUDA;
      }
      *out_bytes = written;
    }
    return GLIMMER_OK;
  } catch (const std::bad_alloc&) {
    *out_bytes = 0u;
    return GLIMMER_ERR_OOM;
  }
}

GLIMMER_API int32_t glimmer_host_prefix_load(
    GlimmerHandle* h,
    int32_t slot_id,
    const void* host_buf,
    size_t nbytes) {
  using namespace glimmer_engine;
  if (!h || slot_id < 0 || slot_id >= h->max_slots || !host_buf ||
      nbytes < sizeof(neutr_kv_codec::NeutrLosslessHeader)) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  // KIVI-2 / keepkv20 store global KV in `kivi2_rt` and unmap global VMM pages (`global_vmm_pages=0`).
  if (h->is_kivi2_mode()) return GLIMMER_ERR_UNSUPPORTED;

  const size_t full_glob_blk16 = h->is_tp()
      ? (h->tp->ranks[0].kv.global_blk16_bytes * 2ull)
      : h->kv.global_blk16_bytes;
  const glimmer_attn::GlobalKVMode eff_gmode = h->is_tp()
      ? h->tp->ranks[0].kv.cfg.global_mode
      : h->kv.cfg.global_mode;

  try {
    std::vector<uint8_t> decoded_raw;
    const void* eff_buf = host_buf;
    size_t eff_nbytes   = nbytes;
    const uint8_t* in_u8 = static_cast<const uint8_t*>(host_buf);
    if (neutr_kv_codec::is_ntlk_packet(in_u8, nbytes)) {
      neutr_kv_codec::NeutrLosslessHeader ntlk_hdr{};
      const int32_t hrc = neutr_kv_codec::validate_ntlk_envelope(in_u8, nbytes, &ntlk_hdr);
      const uint64_t max_swa_b =
          static_cast<uint64_t>(kNumSwaLayers) *
          glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(
              std::min<int32_t>(h->max_ctx, GLIMMER_SLIDING_WINDOW),
              sizeof(glimmer_attn::BF16Block16KV));
      const uint64_t max_glob_b =
          static_cast<uint64_t>(kNumGlobLayers) *
          glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(h->max_ctx, full_glob_blk16);
      const uint64_t max_df2_b = h->has_dflash
          ? (2ull * static_cast<uint64_t>(h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads) *
             static_cast<uint64_t>(h->dflash.cfg.sliding_window) * 128ull * sizeof(__half))
          : 0ull;
      const uint64_t max_raw_b =
          static_cast<uint64_t>(sizeof(HostPrefixV3Header)) +
          max_swa_b + max_glob_b + max_df2_b +
          static_cast<uint64_t>(kHidden) * sizeof(__nv_bfloat16);
      if (hrc != neutr_kv_codec::kOk ||
          ntlk_hdr.orig_bytes < static_cast<uint64_t>(sizeof(HostPrefixHeader)) ||
          ntlk_hdr.orig_bytes > max_raw_b) {
        return GLIMMER_ERR_INVALID_ARG;
      }
      decoded_raw.resize(static_cast<size_t>(ntlk_hdr.orig_bytes));
      size_t decoded_len = 0u;
      const int32_t drc = h->kv_codec.decode_bytes(
          in_u8, nbytes, decoded_raw.data(), decoded_raw.size(), &decoded_len,
          static_cast<void*>(h->stream));
      if (drc != neutr_kv_codec::kOk || decoded_len != decoded_raw.size()) {
        return GLIMMER_ERR_INVALID_ARG;
      }
      eff_buf    = decoded_raw.data();
      eff_nbytes = decoded_len;
    }
    if (eff_nbytes < sizeof(HostPrefixHeader)) {
      return GLIMMER_ERR_INVALID_ARG;
    }

    HostPrefixHeader hdr{};
    std::memcpy(&hdr, eff_buf, sizeof(hdr));
    // Accept legacy GLMRPFX1 (full 40 MiB), compact GLMRPFX2 (56B hdr), AND GLMRPFX3 (64B hdr + optional 13 KiB last_hidden)!
    const bool is_v1 = (std::memcmp(hdr.magic, "GLMRPFX1", 8) == 0);
    const bool is_v2 = (std::memcmp(hdr.magic, "GLMRPFX2", 8) == 0);
    const bool is_v3 = (std::memcmp(hdr.magic, "GLMRPFX3", 8) == 0);
    const bool is_compact_df2 = is_v2 || is_v3;
    if ((!is_v1 && !is_v2 && !is_v3) ||
        hdr.seq_len <= 0 || hdr.seq_len > h->max_ctx ||
        hdr.global_mode != static_cast<int32_t>(eff_gmode)) {
      return GLIMMER_ERR_BAD_FORMAT;
    }
    bool has_last_hidden = false;
    int32_t loaded_argmax_tok = -1;
    size_t hdr_size = sizeof(HostPrefixHeader);
    if (is_v3) {
      if (eff_nbytes < sizeof(HostPrefixV3Header)) return GLIMMER_ERR_BAD_FORMAT;
      HostPrefixV3Header v3hdr{};
      std::memcpy(&v3hdr, eff_buf, sizeof(v3hdr));
      if ((v3hdr.flags & ~kHostPrefixFlagHasLastHidden) != 0u) {
        return GLIMMER_ERR_BAD_FORMAT;
      }
      if (v3hdr.last_argmax_tok != -1 &&
          (v3hdr.last_argmax_tok < 0 || v3hdr.last_argmax_tok >= h->cfg.vocab_size)) {
        return GLIMMER_ERR_BAD_FORMAT;
      }
      has_last_hidden   = (v3hdr.flags & kHostPrefixFlagHasLastHidden) != 0u;
      loaded_argmax_tok = has_last_hidden ? v3hdr.last_argmax_tok : -1;
      hdr_size          = sizeof(HostPrefixV3Header);
    }
    const uint64_t last_hid_bytes =
        has_last_hidden ? (static_cast<uint64_t>(kHidden) * sizeof(__nv_bfloat16)) : 0ull;

    const int32_t swa_toks = std::min<int32_t>(hdr.seq_len, GLIMMER_SLIDING_WINDOW);
    const uint64_t exp_swa =
        static_cast<uint64_t>(kNumSwaLayers) *
        glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(swa_toks, sizeof(glimmer_attn::BF16Block16KV));
    const uint64_t exp_glob =
        static_cast<uint64_t>(kNumGlobLayers) *
        glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(hdr.seq_len, full_glob_blk16);
    const int32_t df2_swa    = h->has_dflash ? h->dflash.cfg.sliding_window : 0;
    const int32_t df2_slices = h->has_dflash ? (h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads) : 0;
    const int32_t exp_df2_toks =
        (h->has_dflash && h->dflash.d_kc_pool != nullptr && h->dflash.d_vc_pool != nullptr)
            ? (is_compact_df2 ? std::min<int32_t>(hdr.seq_len, df2_swa) : df2_swa)
            : 0;
    const uint64_t exp_df2 = (exp_df2_toks > 0)
                                 ? (static_cast<uint64_t>(df2_slices) * exp_df2_toks * 128 * sizeof(__half))
                                 : 0ull;
    if (hdr.swa_bytes != exp_swa || hdr.global_bytes != exp_glob) {
      return GLIMMER_ERR_BAD_FORMAT;
    }
    if (exp_df2 == 0ull) {
      if (hdr.df2_k_bytes != 0ull || hdr.df2_v_bytes != 0ull) return GLIMMER_ERR_BAD_FORMAT;
    } else if (hdr.has_df2 != 0) {
      if (is_compact_df2 && hdr.reserved0 != exp_df2_toks) return GLIMMER_ERR_BAD_FORMAT;
      if (hdr.df2_k_bytes != exp_df2 || hdr.df2_v_bytes != exp_df2) return GLIMMER_ERR_BAD_FORMAT;
    } else if (hdr.df2_k_bytes != 0ull || hdr.df2_v_bytes != 0ull) {
      return GLIMMER_ERR_BAD_FORMAT;
    }
    auto add_checked = [](uint64_t a, uint64_t b, uint64_t& out) -> bool {
      if (a > std::numeric_limits<uint64_t>::max() - b) return false;
      out = a + b;
      return true;
    };
    uint64_t need = static_cast<uint64_t>(hdr_size);
    if (!add_checked(need, hdr.swa_bytes, need) ||
        !add_checked(need, hdr.global_bytes, need) ||
        !add_checked(need, hdr.df2_k_bytes, need) ||
        !add_checked(need, hdr.df2_v_bytes, need) ||
        !add_checked(need, last_hid_bytes, need) ||
        static_cast<uint64_t>(eff_nbytes) < need) {
      return GLIMMER_ERR_BAD_FORMAT;
    }

    const uint8_t* swa_src      = static_cast<const uint8_t*>(eff_buf) + hdr_size;
    const uint8_t* glob_src     = swa_src + hdr.swa_bytes;
    const uint8_t* df2_src      = glob_src + hdr.global_bytes;
    const uint8_t* last_hid_src = df2_src + hdr.df2_k_bytes + hdr.df2_v_bytes;

    if (h->is_tp()) {
      glimmer_attn::GlimmerKVPrefixSnapshot snap;
      snap.seq_len           = hdr.seq_len;
      snap.num_swa_layers    = kNumSwaLayers;
      snap.num_global_layers = kNumGlobLayers;
      snap.global_mode       = static_cast<glimmer_attn::GlobalKVMode>(hdr.global_mode);
      snap.swa_host.assign(swa_src, swa_src + hdr.swa_bytes);
      snap.global_host.assign(glob_src, glob_src + hdr.global_bytes);
      if (!h->tp->host_prefix_load_kv(slot_id, snap)) return GLIMMER_ERR_CUDA;
    } else {
      if (!h->kv.restore_slot_from_host_ptrs(
              slot_id, hdr.seq_len, kNumSwaLayers, kNumGlobLayers,
              static_cast<glimmer_attn::GlobalKVMode>(hdr.global_mode),
              swa_src, static_cast<size_t>(hdr.swa_bytes),
              glob_src, static_cast<size_t>(hdr.global_bytes),
              h->stream)) {
        return GLIMMER_ERR_CUDA;
      }
    }

    if (h->has_dflash && h->dflash.d_kc_pool != nullptr && h->dflash.d_vc_pool != nullptr &&
        exp_df2 > 0ull && hdr.has_df2 != 0 && hdr.df2_k_bytes > 0) {
      const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
      __half* dst_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      __half* dst_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      if (!is_compact_df2 || exp_df2_toks == df2_swa) {
        cudaMemcpyAsync(dst_k, df2_src, hdr.df2_k_bytes, cudaMemcpyHostToDevice, h->stream);
        cudaMemcpyAsync(dst_v, df2_src + hdr.df2_k_bytes, hdr.df2_v_bytes, cudaMemcpyHostToDevice, h->stream);
      } else {
        __half* d_pk_k = reinterpret_cast<__half*>(h->d_df2_taps);
        __half* d_pk_v = d_pk_k + (hdr.df2_k_bytes / sizeof(__half));
        cudaMemcpyAsync(d_pk_k, df2_src, hdr.df2_k_bytes + hdr.df2_v_bytes, cudaMemcpyHostToDevice, h->stream);
        dim3 g_up(static_cast<unsigned>((exp_df2_toks + 3) / 4), static_cast<unsigned>(df2_slices));
        k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(d_pk_k, dst_k, exp_df2_toks, df2_swa);
        k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(d_pk_v, dst_v, exp_df2_toks, df2_swa);
      }
      h->dflash.rollback_kv(slot_id, hdr.seq_len, h->stream);
    }
    const bool restored_last_hidden =
        has_last_hidden && last_hid_bytes > 0ull && h->d_slot_last_hidden != nullptr;
    if (restored_last_hidden) {
      cudaMemcpyAsync(h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
                      last_hid_src, static_cast<size_t>(last_hid_bytes),
                      cudaMemcpyHostToDevice, h->stream);
    }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
    if (!h->is_tp()) {
      h->hyperprefill_qsa_ws.reset_slot(slot_id);
      if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
        h->qsa4m.rebuild_slot(h->kv, slot_id, hdr.seq_len, h->stream);
      } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
        (void)glimmer_qsa::launch_glimmer_qsa_rebuild_slot(h->kv, h->qsa_cache, slot_id, hdr.seq_len, h->stream);
      } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_FULL_VMM &&
                 h->selective_kv_active && h->selkv_rt.ready) {
        (void)h->selkv_rt.rebuild_slot(h->kv, slot_id, hdr.seq_len, h->stream);
      } else if (h->is_nope_kv_mode()) {
        h->nope_slots[slot_id].reset_slot(h->stream);
        if (h->narmer_orbital.ready) h->narmer_orbital.evict_slot(slot_id, h->nvme_pager);
        h->sync_nope_slot_from_kv(slot_id, hdr.seq_len, h->stream);
      }
    }
#endif
    if (h->sam_ready) h->sam_pool.reset_slot(slot_id, h->stream);
    if (!h->is_tp() && h->dynctx.active) h->dynctx.reset_slot(slot_id, h->stream);
    {
      const cudaError_t ce_sync = cudaStreamSynchronize(h->stream);
      if (ce_sync != cudaSuccess) {
        std::fprintf(stderr, "[glimmer] CUDA sync error at line %d: %s\n", __LINE__, cudaGetErrorString(ce_sync));
        return GLIMMER_ERR_CUDA;
      }
    }
    h->slot_seq_len[slot_id] = hdr.seq_len;
    h->slot_sam_len[slot_id] = hdr.seq_len;
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = restored_last_hidden ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = restored_last_hidden ? hdr.seq_len : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = restored_last_hidden ? loaded_argmax_tok : -1;
    }
    h->slot_tokens[slot_id].clear();
    if (slot_id == 0) h->ar_tap_count = 0;
    return GLIMMER_OK;
  } catch (const std::bad_alloc&) {
    return GLIMMER_ERR_OOM;
  }
}

GLIMMER_API int32_t glimmer_set_kv_codec_mode(GlimmerHandle* h, int32_t mode, int32_t codec_sms) {
  if (!h || mode < static_cast<int32_t>(neutr_kv_codec::CodecMode::OFF) ||
      mode > static_cast<int32_t>(neutr_kv_codec::CodecMode::GPU)) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  const int32_t eff_sms = (codec_sms > 0)
      ? std::max<int32_t>(1, std::min<int32_t>(codec_sms, 256))
      : h->runtime_cfg.kv_codec_sms;
  const int32_t rc = h->kv_codec.configure(
      neutr_kv_codec::mode_from_int(mode),
      h->runtime_cfg.kv_codec_green_ctx != 0,
      eff_sms,
      h->tp_dev0);
  if (rc == neutr_kv_codec::kOk) return GLIMMER_OK;
  if (rc == neutr_kv_codec::kErrInvalidArg) return GLIMMER_ERR_INVALID_ARG;
  if (rc == neutr_kv_codec::kErrUnsupported) return GLIMMER_ERR_UNSUPPORTED;
  return GLIMMER_ERR_CUDA;
}

GLIMMER_API int32_t glimmer_get_kv_codec_stats(const GlimmerHandle* h, GlimmerKvCodecStats* out_stats) {
  if (!h || !out_stats) return GLIMMER_ERR_INVALID_ARG;
  const neutr_kv_codec::CodecStats st = h->kv_codec.stats();
  std::memcpy(out_stats, &st, sizeof(GlimmerKvCodecStats));
  return GLIMMER_OK;
}

// -----------------------------------------------------------------------------
// 6. Telemetry
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_telemetry(
    const GlimmerHandle* h,
    GlimmerTelemetry* out) {
  if (!h || !out) return GLIMMER_ERR_INVALID_ARG;
  std::memset(out, 0, sizeof(*out));

  out->prefill_ms_total     = h->prefill_ms_total;
  out->decode_ms_total      = h->decode_ms_total;
  out->prefill_tokens_total = h->prefill_tokens_total;
  out->decode_tokens_total  = h->decode_tokens_total;
  out->prefill_tok_s = (h->prefill_ms_total > 0.0)
                           ? (static_cast<double>(h->prefill_tokens_total) * 1000.0 / h->prefill_ms_total)
                           : 0.0;
  out->decode_tok_s  = (h->decode_ms_total > 0.0)
                           ? (static_cast<double>(h->decode_tokens_total) * 1000.0 / h->decode_ms_total)
                           : 0.0;

  out->spec_rounds     = h->spec_rounds;
  out->drafts_offered  = h->drafts_offered;
  out->drafts_accepted = h->drafts_accepted;
  out->ngram_hits      = h->ngram_hits;
  out->sam_hits        = h->sam_hits;
  out->mean_accept_len = (h->spec_rounds > 0)
                             ? (static_cast<double>(h->drafts_accepted) / static_cast<double>(h->spec_rounds))
                             : 0.0;

  if (h->spline_bank.is_initialized()) {
    if (h->sleep_level > 0 || h->is_stream_capturing()) {
      if (h->cached_audit_valid) {
        out->unsafe_excess_total = h->cached_audit_snap.unsafe_excess_total;
        for (int i = 0; i < glimmer_neutr::SPLINE_COUNT && i < 16; ++i) {
          out->unsafe_excess_16[i] = h->cached_audit_snap.unsafe_excess_by_kind[i];
        }
      }
    } else {
      glimmer_neutr::GlimmerNeutrAuditSnapshot audit{};
      if (h->fetch_audit_once(&audit)) {
        out->unsafe_excess_total = audit.unsafe_excess_total;
        for (int i = 0; i < glimmer_neutr::SPLINE_COUNT && i < 16; ++i) {
          out->unsafe_excess_16[i] = audit.unsafe_excess_by_kind[i];
        }
      }
    }
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  size_t nope_bytes = h->nope_gist_ws.total_bytes +
                      (h->is_narmer_orbital_mode() ? h->narmer_orbital.staging_bytes() : 0ull);
  for (int32_t s = 0; s < h->max_slots; ++s) {
    if (h->nope_slots[s].frame.ready) nope_bytes += h->nope_slots[s].frame.slab_bytes;
  }
  size_t kv_bytes = 0;
  size_t vram_bytes_tot = 0;
  const size_t df_bytes = h->has_dflash ? (h->dflash.weight_vram_bytes + h->dflash.scratch_vram_bytes) : 0ull;
  const size_t extra_bytes = (h->dynctx.active ? h->dynctx.vram_bytes : 0ull) +
                             (h->mix1_pack.loaded ? h->mix1_pack.total_vram_bytes() : 0ull);
  if (h->is_tp()) {
    size_t tp_kv = 0, tp_vram = 0;
    h->tp->collect_vram_kv_bytes(tp_kv, tp_vram);
    kv_bytes       = tp_kv + (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull);
    vram_bytes_tot = tp_vram + h->weight_vram_bytes + h->scratch_vram_bytes +
                     (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull) + df_bytes + extra_bytes;
  } else {
    const size_t glob_b = h->is_kivi2_mode() ? h->kivi2_rt.total_physical_bytes()
                                             : h->kv.global_physical_bytes();
    kv_bytes = h->kv.swa_physical_bytes() + glob_b +
               (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull) +
               ((h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) ? h->qsa_cache.physical_bytes() : 0ull) +
               ((h->is_qsa4m_mode() && h->qsa4m.ready) ? h->qsa4m.physical_bytes() : 0ull) +
               ((h->selective_kv_active && h->selkv_rt.ready) ? h->selkv_rt.physical_bytes() : 0ull) +
               nope_bytes;
    vram_bytes_tot = h->weight_vram_bytes + h->scratch_vram_bytes + kv_bytes + df_bytes + extra_bytes;
  }
#else
  size_t kv_bytes = 0;
  size_t vram_bytes_tot = 0;
  const size_t df_bytes = h->has_dflash ? (h->dflash.weight_vram_bytes + h->dflash.scratch_vram_bytes) : 0ull;
  const size_t extra_bytes = h->dynctx.active ? h->dynctx.vram_bytes : 0ull;
  if (h->is_tp()) {
    size_t tp_kv = 0, tp_vram = 0;
    h->tp->collect_vram_kv_bytes(tp_kv, tp_vram);
    kv_bytes       = tp_kv + (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull);
    vram_bytes_tot = tp_vram + h->weight_vram_bytes + h->scratch_vram_bytes +
                     (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull) + df_bytes + extra_bytes;
  } else {
    kv_bytes = h->kv.swa_physical_bytes() + h->kv.global_physical_bytes() +
               (h->has_dflash ? h->dflash.kv_vram_bytes : 0ull);
    vram_bytes_tot = h->weight_vram_bytes + h->scratch_vram_bytes + kv_bytes + df_bytes + extra_bytes;
  }
#endif
  out->kv_mib     = static_cast<double>(kv_bytes) / (1024.0 * 1024.0);
  out->vram_bytes = vram_bytes_tot;

  out->graph_captured      = (h->graph_captured_any || (h->is_tp() && h->tp->graph_captured)) ? 1 : 0;
  out->hyperdrive_mode     = h->hyperdrive_mode;
  out->reserved_pad0       = 0;
  int32_t act_slots = 0;
  for (int32_t s = 0; s < h->max_slots; ++s) {
    if (h->slot_seq_len[s] > 0) ++act_slots;
  }
  out->active_slots = act_slots;
  out->seq_len      = h->slot_seq_len[0];
  out->has_dflash   = h->has_dflash ? 1 : 0;
  out->has_vit      = h->has_vit ? 1 : 0;
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_gpu_mem_info(
    const GlimmerHandle* h,
    uint64_t* out_free_bytes,
    uint64_t* out_total_bytes) {
  if (!h || (!out_free_bytes && !out_total_bytes)) return GLIMMER_ERR_INVALID_ARG;
  // NEW-P2-3: Save/restore caller's active CUDA device; on multi-GPU TP handles return
  // the tightest `min(free_bytes)` and `min(total_bytes)` across all active TP ranks!
  int prev_dev = -1;
  const bool had_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
  if (!had_prev) (void)cudaGetLastError();
  struct DevRestoreGuard {
    int  dev;
    bool active;
    ~DevRestoreGuard() {
      if (active) {
        if (cudaSetDevice(dev) != cudaSuccess) (void)cudaGetLastError();
      }
    }
  } restore_guard{prev_dev, had_prev};

  if (h->is_tp() && h->tp != nullptr && h->tp->tp_size > 0) {
    uint64_t min_free  = ~0ULL;
    uint64_t min_total = ~0ULL;
    for (int32_t r = 0; r < h->tp->tp_size; ++r) {
      if (cudaSetDevice(h->tp->dev_ids[r]) != cudaSuccess) {
        (void)cudaGetLastError();
        return GLIMMER_ERR_CUDA;
      }
      size_t fb = 0, tb = 0;
      if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
        (void)cudaGetLastError();
        return GLIMMER_ERR_CUDA;
      }
      const uint64_t fb64 = static_cast<uint64_t>(fb);
      const uint64_t tb64 = static_cast<uint64_t>(tb);
      if (fb64 < min_free)  min_free  = fb64;
      if (tb64 < min_total) min_total = tb64;
    }
    if (out_free_bytes)  *out_free_bytes  = min_free;
    if (out_total_bytes) *out_total_bytes = min_total;
    return GLIMMER_OK;
  }

  if (h->tp_dev0 >= 0) {
    if (cudaSetDevice(h->tp_dev0) != cudaSuccess) {
      (void)cudaGetLastError();
      return GLIMMER_ERR_CUDA;
    }
  }
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
    (void)cudaGetLastError();
    return GLIMMER_ERR_CUDA;
  }
  if (out_free_bytes)  *out_free_bytes  = static_cast<uint64_t>(free_b);
  if (out_total_bytes) *out_total_bytes = static_cast<uint64_t>(total_b);
  return GLIMMER_OK;
}

GLIMMER_API void glimmer_reset_telemetry(GlimmerHandle* h) {
  if (!h) return;
  h->prefill_ms_total            = 0.0;
  h->decode_ms_total             = 0.0;
  h->prefill_tokens_total        = 0;
  h->decode_tokens_total         = 0;
  h->spec_rounds                 = 0;
  h->drafts_offered              = 0;
  h->drafts_accepted             = 0;
  h->ngram_hits                  = 0;
  h->sam_hits                    = 0;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  h->nope_gist_compactions_total = 0;
#endif
  h->wave8_streamk_gemm_dispatches     = 0;
  h->wave8_pdl_attn_dispatches         = 0;
  if (h->is_tp()) {
    h->tp->streamk_dispatches.store(0ULL, std::memory_order_relaxed);
    h->tp->pdl_attn_dispatches.store(0ULL, std::memory_order_relaxed);
  }
  h->wave8_lm_unified_dispatches       = 0;
  h->wave8_warp_pda_spliced_tokens     = 0;
  h->wave8_warp_pda_masked_steps       = 0;
  h->wave8_adaptive_k_star_overrides   = 0;
  h->wave8_tree64_omnitrie_steps       = 0;
  h->wave8_chunked_batch_steps         = 0;
  h->wave8_gpu_penalty_steps           = 0;
  h->wave8_pen_hist_saturated          = 0;
  h->wave8_top_logprobs_tokens         = 0;
  h->wave8_mmap_brain_loads            = 0;
  h->wave8_super_thought_gate_triggers = 0;
  h->wave8_super_turboquant_certified  = 0;
  h->cached_audit_valid           = false;
  h->cached_cascade_m16_steps     = 0ULL;
  h->cached_cascade_m32_df2_steps = 0ULL;
  h->cached_cascade_m32_sam_steps = 0ULL;
  h->cached_orbital_injected_tot  = 0ULL;
  for (int i = 0; i < glimmer_hyperflash::kNumHyperFlashModes; ++i) h->cached_hf_step_counts[i] = 0ULL;
  for (int i = 0; i < 3; ++i) h->cached_hf_w5_counts[i] = 0ULL;
  if (h->spline_bank.is_initialized()) (void)h->spline_bank.reset_audit(h->stream);
  if (h->spec_state.initialized())     (void)h->spec_state.reset_stats(h->stream);
  if (h->spec_state.d_cascade_step_counts != nullptr) {
    (void)cudaMemsetAsync(h->spec_state.d_cascade_step_counts, 0, 3u * sizeof(uint64_t), h->stream);
  }
  if (h->spec_state.d_hf_step_counts != nullptr) {
    (void)cudaMemsetAsync(h->spec_state.d_hf_step_counts, 0,
                          glimmer_hyperflash::kNumHyperFlashModes * sizeof(uint64_t), h->stream);
  }
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (h->qsa4m.d_orbital_injected_total != nullptr) {
    (void)cudaMemsetAsync(h->qsa4m.d_orbital_injected_total, 0, sizeof(uint64_t), h->stream);
  }
#endif
}

// -----------------------------------------------------------------------------
// 7. Hyperdrive & Grace SoC Runtime Controls
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_set_hyperdrive_eps(GlimmerHandle* handle, float eps) {
  if (!handle) return GLIMMER_ERR_INVALID_ARG;
  const float clamped = std::isfinite(eps) ? std::clamp(eps, 0.0f, 0.25f) : 0.0f;
  if (clamped != handle->hyperdrive_eps) {
    handle->hyperdrive_eps = clamped;
    handle->invalidate_graphs();
  }
  return GLIMMER_OK;
}

GLIMMER_API void* glimmer_get_grace_mailbox_ptr(GlimmerHandle* handle) {
  if (!handle || !handle->grace_arena.initialized) return nullptr;
  return static_cast<void*>(handle->grace_arena.h_mailbox);
}

GLIMMER_API void* glimmer_get_grace_cancel_mask_ptr(GlimmerHandle* handle) {
  if (!handle || !handle->grace_arena.initialized) return nullptr;
  return static_cast<void*>(handle->grace_arena.h_cancel);
}

// -----------------------------------------------------------------------------
// 9. Wave 5 Superluminal Controls (`CascadeDF2`, `QSA-4M`, `Orbital`, `NoPe-Gist`)
// -----------------------------------------------------------------------------

GLIMMER_API int32_t glimmer_set_kv_mode(
    void*    h_raw,
    int32_t  kv_mode,
    uint64_t tier_commit_hash) {
#if !STRATA_ENABLE_SUPERLUMINAL_ENABLED
  (void)tier_commit_hash;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h) return -1;
  if (kv_mode == GLIMMER_KV_FULL_VMM) {
    h->teardown_wave5_kv_modes();
    return GLIMMER_OK;
  }
  return -1;
#else
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || kv_mode < GLIMMER_KV_FULL_VMM || kv_mode > GLIMMER_KV_ORBITAL_KIVI2) {
    return -1;
  }

  // STRICT :8085 FAIL-CLOSED ISOLATION:
  // On Lossless :8085 (hyperdrive_mode <= GLIMMER_HYPERDRIVE_SAFE) or multi-GPU TP, ONLY FULL_VMM is allowed!
  if ((h->hyperdrive_mode <= GLIMMER_HYPERDRIVE_SAFE || h->is_tp()) && kv_mode != GLIMMER_KV_FULL_VMM) {
    return -1;
  }

  // STRICT :8086 NON-ZERO TIER COMMIT HASH GATE for ORBITAL_QSA, NARMER_NOPE, KIVI2, KEEPKV_20_80, NARMER_ORBITAL & ORBITAL_KIVI2!
  if ((kv_mode == GLIMMER_KV_ORBITAL_QSA || kv_mode == GLIMMER_KV_NARMER_NOPE ||
       kv_mode == GLIMMER_KV_KIVI2 || kv_mode == GLIMMER_KV_KEEPKV_20_80 ||
       kv_mode == GLIMMER_KV_NARMER_ORBITAL || kv_mode == GLIMMER_KV_ORBITAL_KIVI2) &&
      tier_commit_hash == 0ULL) {
    return -1;
  }

  h->qsa4m_threshold = GlimmerHandle::resolve_qsa4m_threshold_env();

  if (kv_mode == GLIMMER_KV_FULL_VMM) {
    h->teardown_wave5_kv_modes();
    const int32_t prc = h->init_full_prov_bias_for_mode(tier_commit_hash);
    if (prc != GLIMMER_OK) return prc;
    return GLIMMER_OK;
  }

  // Ensure :8086 Superluminal base runtime is initialized
  h->ensure_superluminal_8086_ready();

  if (kv_mode == GLIMMER_KV_QSA) {
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    h->qsa4m.destroy();
    h->hyperprefill_qsa_ws.reset_all();
    h->narmer_orbital.destroy();
    h->orbital_ring.destroy();
    h->nvme_pager.destroy();
    h->kivi2_rt.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      h->nope_slots[s].destroy();
    }
    h->nope_gist_ws.destroy();
    h->narmer_prov_bias.destroy();
    if (!h->qsa_cache.ready) return -1;
    const int32_t prc = h->init_full_prov_bias_for_mode(tier_commit_hash);
    if (prc != GLIMMER_OK) {
      h->teardown_wave5_kv_modes();
      return prc;
    }
    h->kv_mode             = GLIMMER_KV_QSA;
    h->kv_tier_commit_hash = tier_commit_hash;
    h->invalidate_graphs();
    h->graph_kv_mode       = h->kv_mode;
    return GLIMMER_OK;
  }

  if (kv_mode == GLIMMER_KV_ORBITAL_QSA) {
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    h->narmer_orbital.destroy();
    h->kivi2_rt.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      h->nope_slots[s].destroy();
    }
    h->nope_gist_ws.destroy();

    if (h->qsa_ws.d_sel_blks == nullptr) {
      const int32_t ws_ctx = std::min<int32_t>(h->max_ctx, 1048576);
      if (!h->qsa_ws.init(std::min<int32_t>(h->max_slots, 8), ws_ctx, 64)) {
        return -1;
      }
    }
    if (h->orbital_ring.h_ring == nullptr) {
      if (h->orbital_ring.init(glimmer_qsa4m::kQsa4MMaxSlots) != cudaSuccess) {
        return -1;
      }
    }
    if (!h->qsa4m.ready) {
      int dev_id = 0;
      (void)cudaGetDevice(&dev_id);
      if (!h->qsa4m.init(h->max_slots, h->max_ctx, h->kv.cfg.use_vmm, dev_id)) {
        h->orbital_ring.destroy();
        return -1;
      }
    }
    if (!h->nvme_pager.is_initialized() || h->kv_tier_commit_hash != tier_commit_hash) {
      const char* spill_dir = std::getenv("STRATA_GLIMMER_NVME_DIR");
      const std::string dir = (spill_dir && spill_dir[0]) ? std::string(spill_dir) : "/tmp";
      const size_t max_disk_bytes = GlimmerHandle::resolve_nvme_pager_cap_bytes(dir, 24ULL << 30);
      size_t hot_cap = h->is_small_vram_gpu() ? 64u : 256u;
      if (const char* ev_hot = std::getenv("STRATA_GLIMMER_HOT_KV_SLABS")) {
        const long long hv = std::atoll(ev_hot);
        if (hv >= 1) hot_cap = static_cast<size_t>(hv);
      }
      auto pcfg = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086(
          dir, tier_commit_hash, max_disk_bytes, hot_cap);
      pcfg.check_disk_free_space = true;
      (void)h->nvme_pager.init(pcfg);
    }

    h->kv_mode             = GLIMMER_KV_ORBITAL_QSA;
    h->kv_tier_commit_hash = tier_commit_hash;
    h->narmer_prov_bias.destroy();
    const int32_t prc = h->init_full_prov_bias_for_mode(tier_commit_hash);
    if (prc != GLIMMER_OK) {
      h->teardown_wave5_kv_modes();
      return prc;
    }
    h->invalidate_graphs();
    h->graph_kv_mode       = h->kv_mode;

    // Pre-map slot 0 and rebuild summaries for any already-prefilled slots
    h->hyperprefill_qsa_ws.reset_all();
    h->qsa4m.configure_coherence_8086(h->make_qsa4m_config(), h->stream);
    (void)h->qsa4m.ensure_slot_capacity(0, std::max<int32_t>(16, h->slot_seq_len[0]), h->stream);
    for (int32_t s = 0; s < h->max_slots; ++s) {
      if (h->slot_seq_len[s] > 0) {
        h->qsa4m.rebuild_slot(h->kv, s, h->slot_seq_len[s], h->stream);
      }
    }
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    std::fprintf(stderr,
        "[glimmer:8086] Wave 5 ORBITAL_QSA active: max_ctx=%d, thresh=%d, orbital_slots=%d, nvme_pager=%d\n",
        h->max_ctx, h->qsa4m_threshold, h->orbital_ring.n_slots, h->nvme_pager.is_initialized() ? 1 : 0);
    return GLIMMER_OK;
  }

  if (kv_mode == GLIMMER_KV_NARMER_NOPE) {
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    h->qsa4m.destroy();
    h->hyperprefill_qsa_ws.reset_all();
    h->narmer_orbital.destroy();
    h->orbital_ring.destroy();
    h->nvme_pager.destroy();
    h->kivi2_rt.destroy();

    h->kv_mode             = GLIMMER_KV_NARMER_NOPE;
    h->kv_tier_commit_hash = tier_commit_hash;
    h->narmer_bounded_global_vmm = false;
    h->narmer_prov_bias.destroy();
    h->full_prov_bias.destroy();
    h->invalidate_graphs();
    h->graph_kv_mode       = h->kv_mode;

    if (!h->ensure_nope_slot_ready(0)) {
      h->kv_mode = GLIMMER_KV_FULL_VMM;
      h->kv_tier_commit_hash = 0ULL;
      h->graph_kv_mode = h->kv_mode;
      return -1;
    }
    if (h->narmer_prov_bias.init_from_env(
            GLIMMER_NUM_LAYERS, GLIMMER_NUM_HEADS, h->max_slots,
            h->nope_slots[0].frame.cfg.frame_cap(),
            /*is_lossless_8085=*/!h->is_superluminal_tier()) != glimmer_prov::PROV_OK) {
      h->teardown_wave5_kv_modes();
      return -1;
    }
    if (h->narmer_prov_bias.enabled) {
      h->init_narmer_prov_slot_tags(0, h->stream);
    }
    for (int32_t s = 0; s < h->max_slots; ++s) {
      if (h->slot_seq_len[s] > 0) {
        h->nope_slots[s].reset_slot(h->stream);
        h->sync_nope_slot_from_kv(s, h->slot_seq_len[s], h->stream);
      }
    }
    bool want_bounded_nope = h->is_small_vram_gpu();
    if (const char* ev_bnd = std::getenv("STRATA_NARMER_BOUNDED_GLOBAL_VMM")) {
      if (ev_bnd[0] != '\0') {
        want_bounded_nope = (std::atoi(ev_bnd) != 0);
      }
    }
    h->narmer_bounded_global_vmm = want_bounded_nope && h->kv.global_vmm_active;
    if (h->kv.global_vmm_active && h->narmer_bounded_global_vmm) {
      for (int32_t s = 0; s < h->max_slots; ++s) {
        const size_t keep_pages = (s < h->vmm_prewarm_slots) ? 1u : 0u;
        (void)h->kv.release_slot(s, keep_pages, false);
      }
    }
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    std::fprintf(stderr,
        "[glimmer:8086] Wave 5 NARMER_NOPE active: 13L x 2H x 128D fixed frame_cap=%d (gist=%.2f MiB, bounded_global_vmm=%d, global_vmm_mib=%.1f)\n",
        h->nope_slots[0].frame.cfg.frame_cap(),
        static_cast<double>(h->nope_slots[0].frame.cfg.gist_band_kv_bytes()) / (1024.0 * 1024.0),
        h->narmer_bounded_global_vmm ? 1 : 0,
        static_cast<double>(h->kv.global_physical_bytes()) / (1024.0 * 1024.0));
    return GLIMMER_OK;
  }

  if (kv_mode == GLIMMER_KV_KIVI2 || kv_mode == GLIMMER_KV_KEEPKV_20_80 ||
      kv_mode == GLIMMER_KV_ORBITAL_KIVI2) {
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    h->narmer_orbital.destroy();
    for (int32_t s = 0; s < glimmer_engine::kMaxSlots; ++s) {
      h->nope_slots[s].destroy();
    }
    h->nope_gist_ws.destroy();
    const bool keepkv20 = (kv_mode == GLIMMER_KV_KEEPKV_20_80);
    const bool want_qsa = (kv_mode == GLIMMER_KV_ORBITAL_KIVI2);
    // kivi2_rt.init() below discards all prior KIVI-2 slot state, so any QSA-4M L1/L2/L3 summaries
    // (e.g. from a previous ORBITAL_QSA / ORBITAL_KIVI2 session) are stale: always start fresh.
    // ORBITAL_KIVI2 never uses the NVMe slab pager (cold tier is Zig ORB1), so free it too.
    h->qsa4m.destroy();
    h->hyperprefill_qsa_ws.reset_all();
    h->nvme_pager.destroy();
    if (!want_qsa) {
      h->orbital_ring.destroy();
    }
    if (!h->kivi2_rt.init(
            h->max_slots, h->max_ctx, keepkv20, h->prefill_chunk_cap,
            glimmer_sperling::kTierSuperluminal8086, tier_commit_hash)) {
      h->teardown_wave5_kv_modes();
      return -1;
    }
    if (want_qsa) {
      if (!h->kivi2_rt.ensure_sparse_buffers(glimmer_engine::GlimmerQsa4MRuntime::kSel32Cap)) {
        h->teardown_wave5_kv_modes();
        return -1;
      }
      if (h->orbital_ring.h_ring == nullptr) {
        if (h->orbital_ring.init(glimmer_qsa4m::kQsa4MMaxSlots) != cudaSuccess) {
          h->teardown_wave5_kv_modes();
          return -1;
        }
      }
      if (!h->qsa4m.ready) {
        int dev_id = 0;
        (void)cudaGetDevice(&dev_id);
        if (!h->qsa4m.init(h->max_slots, h->max_ctx, h->kv.cfg.use_vmm, dev_id)) {
          h->teardown_wave5_kv_modes();
          return -1;
        }
      }
      if (!h->qsa4m.ensure_slot_capacity(0, std::max<int32_t>(16, h->slot_seq_len[0]), h->stream)) {
        h->teardown_wave5_kv_modes();
        return -1;
      }
    }
    // Release any idle Global NoPE VMM pages so Global KV occupies 0 B in NVFP4 pool!
    if (h->kv.global_vmm_active) {
      for (int32_t s = 0; s < h->max_slots; ++s) {
        (void)h->kv.release_slot(s, 0u, false);
      }
    }
    h->kv_mode             = kv_mode;
    h->kv_tier_commit_hash = tier_commit_hash;
    h->narmer_prov_bias.destroy();
    const int32_t prc = h->init_full_prov_bias_for_mode(tier_commit_hash);
    if (prc != GLIMMER_OK) {
      h->teardown_wave5_kv_modes();
      return prc;
    }
    h->invalidate_graphs();
    h->graph_kv_mode       = h->kv_mode;
    if (want_qsa) {
      h->qsa4m.configure_coherence_8086(h->make_qsa4m_config(), h->stream);
      std::fprintf(stderr,
          "[glimmer:8086] ORBITAL_KIVI2 (INT2-g64 + QSA-4M + Orbital Ring) active: 13L x 2H x 128D blk64 (max_ctx=%d, thresh=%d, orbital_slots=%d, global_vmm_pages=0)\n",
          h->max_ctx, h->qsa4m_threshold, h->orbital_ring.n_slots);
    } else if (keepkv20) {
      std::fprintf(stderr,
          "[glimmer:8086] KEEPKV_20_80 (%s %s + %s) active: 13L x 2H x 128D blk64 (max_ctx=%d, global_vmm_pages=0)\n",
          h->kivi2_rt.use_h2o ? "H2O" : "L51 +v_t",
          h->kivi2_rt.agg_use_mean ? "mean" : "max",
          h->kivi2_rt.hi_is_kivi4 ? "KIVI-INT4-g64" : "NVFP4-g16",
          h->max_ctx);
    } else {
      std::fprintf(stderr,
          "[glimmer:8086] KIVI2 (INT2-g64) active: 13L x 2H x 128D blk64 (max_ctx=%d, global_vmm_pages=0)\n",
          h->max_ctx);
    }
    return GLIMMER_OK;
  }

  if (kv_mode == GLIMMER_KV_NARMER_ORBITAL) {
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    h->qsa4m.destroy();
    h->hyperprefill_qsa_ws.reset_all();
    h->kivi2_rt.destroy();

    const char* spill_dir = std::getenv("STRATA_GLIMMER_NVME_DIR");
    const std::string dir = (spill_dir && spill_dir[0]) ? std::string(spill_dir) : "/tmp";
    const size_t default_cap = static_cast<size_t>(
        glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_l1_aligned_disk_bytes(
            static_cast<uint64_t>(glimmer_qsa4m::kQsa100MMaxCtx)));
    const size_t max_disk_bytes = GlimmerHandle::resolve_nvme_pager_cap_bytes(dir, default_cap);
    size_t hot_cap = h->is_small_vram_gpu() ? 64u : 256u;
    if (const char* ev_hot = std::getenv("STRATA_GLIMMER_HOT_KV_SLABS")) {
      const long long hv = std::atoll(ev_hot);
      if (hv >= 1) hot_cap = static_cast<size_t>(hv);
    }

    if (h->orbital_ring.h_ring == nullptr) {
      if (h->orbital_ring.init(glimmer_qsa4m::kQsa4MMaxSlots) != cudaSuccess) {
        h->teardown_wave5_kv_modes();
        return -1;
      }
    }
    if (!h->nvme_pager.is_initialized() || h->kv_tier_commit_hash != tier_commit_hash ||
        h->nvme_pager.max_disk_slots() == 0) {
      const auto pcfg = glimmer_qsa4m::GlimmerNvmePagerConfig::superluminal_8086_100m(
          dir, tier_commit_hash, max_disk_bytes, hot_cap, /*enforce_free_space=*/true);
      if (!h->nvme_pager.init(pcfg)) {
        h->teardown_wave5_kv_modes();
        return -1;
      }
    }
    if (!h->narmer_orbital.ready || h->kv_tier_commit_hash != tier_commit_hash) {
      const auto nocfg = glimmer_narmer_orbital::NarmerOrbitalConfig::superluminal_8086(
          tier_commit_hash, glimmer_qsa4m::kQsa4MMaxSlots);
      if (!h->narmer_orbital.init(nocfg)) {
        h->teardown_wave5_kv_modes();
        return -1;
      }
    }

    h->kv_mode             = GLIMMER_KV_NARMER_ORBITAL;
    h->kv_tier_commit_hash = tier_commit_hash;
    // Sync any already-populated slots into NoPe-Gist frames BEFORE enabling bounded
    // Global NoPE VMM and releasing excess pages beyond page 0 (avoids 3.66 GiB @ 1M on 24 GiB!).
    h->narmer_bounded_global_vmm = false;
    h->narmer_prov_bias.destroy();
    h->full_prov_bias.destroy();
    h->invalidate_graphs();
    h->graph_kv_mode       = h->kv_mode;

    if (!h->ensure_nope_slot_ready(0)) {
      h->teardown_wave5_kv_modes();
      return -1;
    }
    if (h->narmer_prov_bias.init_from_env(
            GLIMMER_NUM_LAYERS, GLIMMER_NUM_HEADS, h->max_slots,
            h->nope_slots[0].frame.cfg.frame_cap(),
            /*is_lossless_8085=*/!h->is_superluminal_tier()) != glimmer_prov::PROV_OK) {
      h->teardown_wave5_kv_modes();
      return -1;
    }
    if (h->narmer_prov_bias.enabled) {
      h->init_narmer_prov_slot_tags(0, h->stream);
    }
    for (int32_t s = 0; s < h->max_slots; ++s) {
      if (h->slot_seq_len[s] > 0) {
        h->nope_slots[s].reset_slot(h->stream);
        h->narmer_orbital.evict_slot(s, h->nvme_pager);
        h->sync_nope_slot_from_kv(s, h->slot_seq_len[s], h->stream);
      }
    }
    bool want_bounded = h->is_small_vram_gpu();
    if (const char* ev_bnd = std::getenv("STRATA_NARMER_BOUNDED_GLOBAL_VMM")) {
      if (ev_bnd[0] != '\0') {
        want_bounded = (std::atoi(ev_bnd) != 0);
      }
    }
    h->narmer_bounded_global_vmm = want_bounded && h->kv.global_vmm_active;
    if (h->kv.global_vmm_active) {
      for (int32_t s = 0; s < h->max_slots; ++s) {
        const size_t keep_pages =
            (h->narmer_bounded_global_vmm && s < h->vmm_prewarm_slots) ? 1u : 0u;
        if (h->slot_seq_len[s] == 0 || h->narmer_bounded_global_vmm) {
          (void)h->kv.release_slot(s, keep_pages, false);
        }
      }
    }
    if (h->stream) (void)cudaStreamSynchronize(h->stream);
    const double raw_100m_gib = static_cast<double>(
        glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_raw_bytes(
            static_cast<uint64_t>(glimmer_qsa4m::kQsa100MMaxCtx))) / (1024.0 * 1024.0 * 1024.0);
    const double l1_100m_gib = static_cast<double>(
        glimmer_qsa4m::GlimmerNvmePagerConfig::cold_nvfp4_l1_aligned_disk_bytes(
            static_cast<uint64_t>(glimmer_qsa4m::kQsa100MMaxCtx))) / (1024.0 * 1024.0 * 1024.0);
    std::fprintf(stderr,
        "[glimmer:8086] NARMER_ORBITAL active: cold_cap=%d (%u L1 blks), hot_slab=%.2f MiB, "
        "recalled_cap=%d, orbital_slots=%d, bounded_global_vmm=%d (global_vmm_mib=%.1f), "
        "nvme_raw_100m=%.2f GiB, nvme_l1_100m=%.2f GiB\n",
        glimmer_qsa4m::kQsa100MMaxCtx, glimmer_qsa4m::kQsa100MMaxL1Blks,
        static_cast<double>(h->nope_slots[0].frame.slab_bytes) / (1024.0 * 1024.0),
        h->nope_slots[0].frame.cfg.recalled_cap,
        h->orbital_ring.n_slots,
        h->narmer_bounded_global_vmm ? 1 : 0,
        static_cast<double>(h->kv.global_physical_bytes()) / (1024.0 * 1024.0),
        raw_100m_gib, l1_100m_gib);
    return GLIMMER_OK;
  }

  return -1;
#endif  // !STRATA_ENABLE_SUPERLUMINAL_ENABLED
}

GLIMMER_API int32_t glimmer_set_cascade_df2(void* h_raw, int32_t enable) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h) return GLIMMER_ERR_INVALID_ARG;
  const int32_t want = (enable != 0) ? 1 : 0;
  const int32_t want_hops = glimmer_hf_policy::resolve_default_hyperflash_max_hops(
      glimmer_hw::glimmer_device_profile().effective_sms(),
      want,
      strata_env_int("GLIMMER_HYPERFLASH_MAX_HOPS", 0, 0, 4));
  if (h->cascade_df2_enabled != want || h->hyperflash_max_hops != want_hops) {
    h->cascade_df2_enabled = want;
    h->hyperflash_max_hops = want_hops;
    h->invalidate_graphs();
  }
  return GLIMMER_OK;
}

GLIMMER_API void* glimmer_get_orbital_ring_ptr(void* h_raw, int32_t* out_max_slots) {
  if (out_max_slots) *out_max_slots = 0;
#if !STRATA_ENABLE_SUPERLUMINAL_ENABLED
  (void)h_raw;
  return nullptr;
#else
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !h->is_superluminal_tier() ||
      (h->kv_mode != GLIMMER_KV_ORBITAL_QSA && h->kv_mode != GLIMMER_KV_NARMER_ORBITAL &&
       h->kv_mode != GLIMMER_KV_ORBITAL_KIVI2) ||
      h->orbital_ring.h_ring == nullptr ||
      h->orbital_ring.n_slots <= 0) {
    return nullptr;
  }
  if (out_max_slots) *out_max_slots = h->orbital_ring.n_slots;
  return static_cast<void*>(h->orbital_ring.h_ring);
#endif
}

GLIMMER_API int32_t glimmer_slot_set_prov_spans(
    GlimmerHandle* h,
    int32_t slot_id,
    const GlimmerProvSpan* spans,
    int32_t n_spans) {
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_ERR_INVALID_ARG;
  if (n_spans < 0 || (n_spans > 0 && spans == nullptr)) return GLIMMER_ERR_INVALID_ARG;
#if !STRATA_ENABLE_SUPERLUMINAL_ENABLED
  return -8085;
#else
  if (!h->is_superluminal_tier()) return -8085;
  if (!h->full_prov_bias.enabled) return GLIMMER_OK;
  if (slot_id >= h->full_prov_bias.max_slots || h->full_prov_bias.d_kv_prov == nullptr) {
    return GLIMMER_ERR_INVALID_ARG;
  }
  const int32_t rc_rst = h->full_prov_bias.reset_slot(slot_id, h->stream);
  if (rc_rst != glimmer_prov::PROV_OK) return rc_rst;
  if (n_spans == 0) return GLIMMER_OK;

  std::vector<glimmer_prov::ProvSpan> tmp;
  tmp.reserve(static_cast<size_t>(n_spans));
  int32_t max_prompt_end = 0;
  for (int32_t i = 0; i < n_spans; ++i) {
    const int32_t st = std::max<int32_t>(0, spans[i].start);
    const int32_t ln = spans[i].len;
    if (ln <= 0 || st >= h->full_prov_bias.max_ctx) continue;
    const int32_t cl = std::min<int32_t>(ln, h->full_prov_bias.max_ctx - st);
    if (spans[i].tag >= static_cast<uint8_t>(h->full_prov_bias.n_tags)) continue;
    tmp.push_back(glimmer_prov::ProvSpan{st, cl, spans[i].tag});
    if (st + cl > max_prompt_end) max_prompt_end = st + cl;
  }
  if (!tmp.empty()) {
    const int32_t rc_tag = h->full_prov_bias.tag_prefill_spans(
        slot_id, tmp.data(), static_cast<int32_t>(tmp.size()), h->stream);
    if (rc_tag != glimmer_prov::PROV_OK) return rc_tag;
  }
  // Because attention is strictly causal, future decoded tokens >= max_prompt_end
  // default once to PROV_CURRENT_SELF (4) with ZERO per-decode-step launch overhead!
  if (max_prompt_end < h->full_prov_bias.max_ctx) {
    uint8_t* row = h->full_prov_bias.d_kv_prov +
                   static_cast<size_t>(slot_id) * static_cast<size_t>(h->full_prov_bias.max_ctx);
    const size_t tail_len = static_cast<size_t>(h->full_prov_bias.max_ctx - max_prompt_end);
    if (cudaMemsetAsync(row + max_prompt_end, static_cast<int>(glimmer_prov::PROV_CURRENT_SELF),
                        tail_len, h->stream) != cudaSuccess) {
      return GLIMMER_ERR_CUDA;
    }
  }
  return GLIMMER_OK;
#endif
}

GLIMMER_API int32_t glimmer_get_wave5_telemetry(void* h_raw, GlimmerWave5Telemetry* out) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !out) return GLIMMER_ERR_INVALID_ARG;
  std::memset(out, 0, sizeof(*out));

  out->kv_mode = h->kv_mode;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  out->qsa_enabled = (h->is_superluminal_tier() &&
                      ((h->is_qsa4m_mode() && h->qsa4m.ready) ||
                       (h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready)))
                         ? 1
                         : 0;
  out->cascade_df2_enabled = h->cascade_df2_enabled ? 1 : 0;
  out->max_context         = (h->kv_mode == GLIMMER_KV_NARMER_ORBITAL)
                                 ? glimmer_qsa4m::kQsa100MMaxCtx
                                 : h->max_ctx;

  size_t vmm_bytes = 0;
  if (h->is_tp()) {
    size_t tp_kv = 0, tp_vram = 0;
    h->tp->collect_vram_kv_bytes(tp_kv, tp_vram);
    vmm_bytes = tp_kv;
  } else {
    size_t nope_bytes = 0;
    if (h->is_narmer_orbital_mode()) {
      nope_bytes = h->nope_gist_ws.total_bytes + h->narmer_orbital.staging_bytes();
      for (int32_t s = 0; s < h->max_slots; ++s) {
        if (h->nope_slots[s].frame.ready) nope_bytes += h->nope_slots[s].frame.slab_bytes;
      }
    }
    const size_t glob_b = h->is_kivi2_mode() ? h->kivi2_rt.total_physical_bytes()
                                             : h->kv.global_physical_bytes();
    vmm_bytes = h->kv.swa_physical_bytes() + glob_b +
                ((h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) ? h->qsa_cache.physical_bytes() : 0ull) +
                ((h->is_qsa4m_mode() && h->qsa4m.ready) ? h->qsa4m.physical_bytes() : 0ull) +
                nope_bytes;
  }
  out->vmm_used_mib = static_cast<double>(vmm_bytes) / (1024.0 * 1024.0);
  out->nvme_spilled_mib = h->nvme_pager.is_initialized()
                              ? (static_cast<double>(h->nvme_pager.stats().slabs_spilled) * 2.0)
                              : 0.0;
#else
  out->qsa_enabled         = 0;
  out->cascade_df2_enabled = h->cascade_df2_enabled ? 1 : 0;
  out->max_context         = h->max_ctx;
  size_t vmm_bytes = 0;
  if (h->is_tp()) {
    size_t tp_kv = 0, tp_vram = 0;
    h->tp->collect_vram_kv_bytes(tp_kv, tp_vram);
    vmm_bytes = tp_kv;
  } else {
    vmm_bytes = h->kv.swa_physical_bytes() + h->kv.global_physical_bytes();
  }
  out->vmm_used_mib     = static_cast<double>(vmm_bytes) / (1024.0 * 1024.0);
  out->nvme_spilled_mib = 0.0;
#endif

  const bool stream_capturing = h->is_stream_capturing();
  if (!stream_capturing && h->sleep_level == 0 && h->spec_state.d_cascade_step_counts != nullptr) {
    uint64_t counts[3] = {0ULL, 0ULL, 0ULL};
    if (cudaMemcpyAsync(counts, h->spec_state.d_cascade_step_counts, sizeof(counts),
                        cudaMemcpyDeviceToHost, h->stream) == cudaSuccess &&
        cudaStreamSynchronize(h->stream) == cudaSuccess) {
      h->cached_cascade_m16_steps     = counts[0];
      h->cached_cascade_m32_df2_steps = counts[1];
      h->cached_cascade_m32_sam_steps = counts[2];
    }
  }
  out->cascade_m16_steps     = h->cached_cascade_m16_steps;
  out->cascade_m32_df2_steps = h->cached_cascade_m32_df2_steps;
  out->cascade_m32_sam_steps = h->cached_cascade_m32_sam_steps;
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (h->kv_mode == GLIMMER_KV_NARMER_ORBITAL && h->narmer_orbital.ready) {
    out->orbital_blocks_injected_total =
        h->narmer_orbital.stats(&h->nvme_pager).recalled_blocks_loaded;
  } else if (h->qsa4m.d_orbital_injected_total != nullptr) {
    if (!stream_capturing && h->sleep_level == 0) {
      uint64_t orb_tot = 0ULL;
      if (cudaMemcpyAsync(&orb_tot, h->qsa4m.d_orbital_injected_total, sizeof(uint64_t),
                          cudaMemcpyDeviceToHost, h->stream) == cudaSuccess &&
          cudaStreamSynchronize(h->stream) == cudaSuccess) {
        h->cached_orbital_injected_tot = orb_tot;
      }
    }
    out->orbital_blocks_injected_total = h->cached_orbital_injected_tot;
  }
  out->nope_gist_compactions_total = h->nope_gist_compactions_total;
#else
  out->orbital_blocks_injected_total = 0ULL;
  out->nope_gist_compactions_total   = 0ULL;
#endif
  return GLIMMER_OK;
}

GLIMMER_API int32_t glimmer_get_hyperflash_stats(const void* h_raw, GlimmerHyperFlashStats* out) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  if (!h || !out) return GLIMMER_ERR_INVALID_ARG;
  std::memset(out, 0, sizeof(*out));
  out->enabled  = (!h->is_tp() && h->cascade_df2_enabled != 0) ? 1 : 0;
  out->max_hops = (!h->is_tp() && h->cascade_df2_enabled != 0) ? h->hyperflash_max_hops : 1;

  // Capture-safe & VMM-sleep-safe telemetry readback matching glimmer_get_wave5_telemetry.
  const bool stream_capturing = h->is_stream_capturing();
  if (!stream_capturing && h->sleep_level == 0) {
    if (h->spec_state.d_hf_step_counts != nullptr) {
      uint64_t hf_cnt[glimmer_hyperflash::kNumHyperFlashModes] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
      if (cudaMemcpyAsync(hf_cnt, h->spec_state.d_hf_step_counts, sizeof(hf_cnt),
                          cudaMemcpyDeviceToHost, h->stream) == cudaSuccess &&
          cudaStreamSynchronize(h->stream) == cudaSuccess) {
        for (int i = 0; i < glimmer_hyperflash::kNumHyperFlashModes; ++i) {
          h->cached_hf_step_counts[i] = hf_cnt[i];
        }
      }
    }
    if (h->spec_state.d_cascade_step_counts != nullptr) {
      uint64_t w5_cnt[3] = {0ULL, 0ULL, 0ULL};
      if (cudaMemcpyAsync(w5_cnt, h->spec_state.d_cascade_step_counts, sizeof(w5_cnt),
                          cudaMemcpyDeviceToHost, h->stream) == cudaSuccess &&
          cudaStreamSynchronize(h->stream) == cudaSuccess) {
        for (int i = 0; i < 3; ++i) h->cached_hf_w5_counts[i] = w5_cnt[i];
      }
    }
  }

  const uint64_t hf_sum = h->cached_hf_step_counts[0] + h->cached_hf_step_counts[1] +
                          h->cached_hf_step_counts[2] + h->cached_hf_step_counts[3] +
                          h->cached_hf_step_counts[4] + h->cached_hf_step_counts[5];
  if (hf_sum > 0ULL) {
    out->hyperflash_hop1_steps  = h->cached_hf_step_counts[0];
    out->hyperflash_hop2_steps  = h->cached_hf_step_counts[1];
    out->hyperflash_hop3_steps  = h->cached_hf_step_counts[2];
    out->hyperflash_hop4_steps  = h->cached_hf_step_counts[3];
    out->hyperflash_sam32_steps = h->cached_hf_step_counts[4];
    out->hyperflash_sam64_steps = h->cached_hf_step_counts[5];
  } else {
    // Mirror Wave 5 CascadeDF2 counters when running in 2-hop default mode (GLIMMER_HYPERFLASH_MAX_HOPS=2)
    out->hyperflash_hop1_steps  = h->cached_hf_w5_counts[0];
    out->hyperflash_hop2_steps  = h->cached_hf_w5_counts[1];
    out->hyperflash_sam32_steps = h->cached_hf_w5_counts[2];
  }

  const uint64_t total_steps =
      out->hyperflash_hop1_steps + out->hyperflash_hop2_steps +
      out->hyperflash_hop3_steps + out->hyperflash_hop4_steps +
      out->hyperflash_sam32_steps + out->hyperflash_sam64_steps;
  if (total_steps > 0ULL) {
    const double weighted_hops =
        1.0 * static_cast<double>(out->hyperflash_hop1_steps +
                                  out->hyperflash_sam32_steps +
                                  out->hyperflash_sam64_steps) +
        2.0 * static_cast<double>(out->hyperflash_hop2_steps) +
        3.0 * static_cast<double>(out->hyperflash_hop3_steps) +
        4.0 * static_cast<double>(out->hyperflash_hop4_steps);
    out->hyperflash_mean_hops = weighted_hops / static_cast<double>(total_steps);
  }
  return GLIMMER_OK;
}

// =============================================================================
// 10. Wave 8 Unified C-ABI Extension (10 Additive Symbols -> 72 Total Exports!)
// =============================================================================

GLIMMER_API int32_t glimmer_wave8_set_flags(void* h_raw, uint64_t flags) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h) return GLIMMER_W8_ERR_INVALID;
  // STRICT :8085 LOSSLESS FIREWALL: Reject any Superluminal bit (Wave 8 bits 16..18
  // AND Wave 11 bits 19..23) unless hyperdrive_mode >= 2 (and single-GPU for Wave 11)!
  if ((flags & GLIMMER_W8_SUPERLUMINAL_MASK) != 0ULL
#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
      && (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO ||
          ((flags & GLIMMER_W11_ALL_SUPER_FLAGS) != 0ULL && h->is_tp()))
#endif
      ) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  const uint64_t clean_flags = flags & (GLIMMER_W8_LOSSLESS_MASK | GLIMMER_W8_SUPERLUMINAL_MASK);
  if (h->wave8_flags != clean_flags) {
    h->wave8_flags = clean_flags;
    if (h->is_tp()) h->tp->wave8_flags = clean_flags;
    h->invalidate_graphs();
    h->graph_wave8_flags = clean_flags;
    if ((clean_flags & GLIMMER_W8_SUPERLUMINAL_MASK) != 0ULL) {
      if (!h->ensure_wave8_superluminal_ready()) {
        h->graph_wave8_flags = h->wave8_flags;
        return GLIMMER_W8_ERR_CUDA;
      }
    }
  }
  return GLIMMER_W8_OK;
}

GLIMMER_API uint64_t glimmer_wave8_get_flags(const void* h_raw) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  return h ? h->wave8_flags : 0ULL;
}

GLIMMER_API int32_t glimmer_wave8_set_slot_warp_pda(
    void* h_raw, int32_t slot_id, const void* pda_table_144256b, uint32_t table_bytes, int32_t enable) {
  using namespace glimmer_engine;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_W8_ERR_INVALID;
  auto& pda = h->wave8_pda[slot_id];

  if (enable == 0) {
    const bool was_active = pda.active;
    pda.active   = false;
    pda.desynced = false;
    pda.h_cursor = glimmer_warp_pda::WarpPdaCursor{};
    // Wave 9 Track 2: preserve wave9_warppda_runner graph across schema toggles (0 recaptures!)
    if (slot_id == 0 && was_active) h->invalidate_graphs(/*keep_warppda_graph=*/true);
    return GLIMMER_W8_OK;
  }

  constexpr uint32_t kTableOnlyBytes    = GLIMMER_W8_WARP_PDA_TABLE_BYTES;
  constexpr uint32_t kTablePlusClsBytes = GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES;
  static_assert(kTablePlusClsBytes ==
                GLIMMER_W8_WARP_PDA_TABLE_BYTES + static_cast<uint32_t>(glimmer_warp_pda::kTokenTransClsBytes),
                "GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES mismatch");
  if (pda_table_144256b == nullptr ||
      (table_bytes != kTableOnlyBytes && table_bytes != kTablePlusClsBytes)) {
    return GLIMMER_W8_ERR_INVALID;
  }

  // P0-1: In table-only mode (144,256 B), REJECT any multi-token transition class (cls_tok_count[c] > 1)
  // BEFORE mutating slot state — never fabricate fake sequential token IDs!
  const auto* in_tbl = static_cast<const glimmer_warp_pda::WarpPdaTable*>(pda_table_144256b);
  if (table_bytes == kTableOnlyBytes) {
    for (int c = 1; c < glimmer_warp_pda::kMaxTransClasses; ++c) {
      if (in_tbl->cls_tok_count[c] > 1u) {
        return GLIMMER_W8_ERR_INVALID;
      }
    }
  }

  if (!pda.ensure_gpu()) return GLIMMER_W8_ERR_CUDA;
  if (!pda.h_table) {
    pda.h_table = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
  }
  std::memcpy(pda.h_table.get(), pda_table_144256b, sizeof(glimmer_warp_pda::WarpPdaTable));

  // Build or copy exact 202,048-byte token_trans_cls map
  pda.h_tok_cls.assign(glimmer_warp_pda::kTokenTransClsBytes, glimmer_warp_pda::kClsInvalid);
  if (table_bytes == kTablePlusClsBytes) {
    const uint8_t* cls_src = static_cast<const uint8_t*>(pda_table_144256b) + kTableOnlyBytes;
    std::memcpy(pda.h_tok_cls.data(), cls_src, GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);
  } else {
    // Singleton-only table (all cls_tok_count[c] <= 1): map strictly from cls_unique_tok[c]
    const auto& tbl = *pda.h_table;
    for (int c = 1; c < glimmer_warp_pda::kMaxTransClasses; ++c) {
      if (tbl.cls_tok_count[c] == 1u) {
        const int32_t v = tbl.cls_unique_tok[c];
        if (v >= 0 && v < glimmer_warp_pda::kPdaVocabSize) {
          pda.h_tok_cls[static_cast<size_t>(v)] = static_cast<uint8_t>(c);
        }
      }
    }
  }

  pda.h_cursor = glimmer_warp_pda::WarpPdaCursor{};
  pda.h_cursor.state = pda.h_table->start_state;
  pda.h_cursor.stack = 0ULL;

  if (cudaMemcpyAsync(pda.d_table, pda.h_table.get(), sizeof(glimmer_warp_pda::WarpPdaTable),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
      cudaMemcpyAsync(pda.d_tok_cls, pda.h_tok_cls.data(), glimmer_warp_pda::kTokenTransClsBytes,
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
      cudaMemcpyAsync(pda.d_cursor, &pda.h_cursor, sizeof(glimmer_warp_pda::WarpPdaCursor),
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
    pda.active   = false;
    pda.desynced = true;
    return GLIMMER_W8_ERR_CUDA;
  }
  pda.desynced = false;
  pda.active   = true;
  // Wave 9 Track 2: pda.d_table / pda.d_tok_cls / pda.d_cursor addresses are invariant across schemas!
  // Preserve captured wave9_warppda_runner (and TP verify cache!) -> ZERO recaptures across schemas!
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_move_slot_warp_pda(
    void* h_raw, int32_t dst_slot, int32_t src_slot) {
  using namespace glimmer_engine;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || dst_slot < 0 || dst_slot >= h->max_slots ||
      src_slot < 0 || src_slot >= h->max_slots) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (dst_slot == src_slot) return GLIMMER_W8_OK;

  auto& dst = h->wave8_pda[dst_slot];
  auto& src = h->wave8_pda[src_slot];

  if (!src.active && !src.desynced) {
    const bool dst_was_active = dst.active;
    dst.active   = false;
    dst.desynced = false;
    dst.h_cursor = glimmer_warp_pda::WarpPdaCursor{};
    if (dst_slot == 0 && dst_was_active) h->invalidate_graphs(/*keep_warppda_graph=*/true);
    return GLIMMER_W8_OK;
  }

  if (!src.gpu_alloc || !src.h_table ||
      src.h_tok_cls.size() != glimmer_warp_pda::kTokenTransClsBytes) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (!dst.ensure_gpu()) return GLIMMER_W8_ERR_CUDA;
  if (!dst.h_table) {
    dst.h_table = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
  }

  std::memcpy(dst.h_table.get(), src.h_table.get(), sizeof(glimmer_warp_pda::WarpPdaTable));
  dst.h_tok_cls = src.h_tok_cls;
  dst.h_cursor  = src.h_cursor;

  // Keep dst's existing device pointers invariant (CRITICAL for slot 0 wave9_warppda_runner graphs!).
  if (cudaMemcpyAsync(dst.d_table, src.d_table, sizeof(glimmer_warp_pda::WarpPdaTable),
                      cudaMemcpyDeviceToDevice, h->stream) != cudaSuccess ||
      cudaMemcpyAsync(dst.d_tok_cls, src.d_tok_cls, glimmer_warp_pda::kTokenTransClsBytes,
                      cudaMemcpyDeviceToDevice, h->stream) != cudaSuccess ||
      cudaMemcpyAsync(dst.d_cursor, src.d_cursor, sizeof(glimmer_warp_pda::WarpPdaCursor),
                      cudaMemcpyDeviceToDevice, h->stream) != cudaSuccess) {
    dst.active   = false;
    dst.desynced = true;
    return GLIMMER_W8_ERR_CUDA;
  }

  dst.active   = src.active;
  dst.desynced = src.desynced;
  src.active   = false;
  src.desynced = false;
  src.h_cursor = glimmer_warp_pda::WarpPdaCursor{};
  if (src_slot == 0) h->invalidate_graphs(/*keep_warppda_graph=*/true);
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_set_slot_penalties(
    void* h_raw, int32_t slot_id,
    const GlimmerWave8SlotPenaltyConfig* cfg,
    const int32_t* bias_token_ids, const float* bias_values, int32_t n_bias) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_W8_ERR_INVALID;

  if (cfg == nullptr) {
    const bool was_non_neutral = !glimmer_penalties::is_slot_penalty_neutral(h->h_pen_cfgs[slot_id]);
    h->h_pen_cfgs[slot_id] = glimmer_penalties::make_neutral_penalty_config(
        slot_id * GlimmerHandle::kWave8HistCapPerSlot,
        slot_id * glimmer_penalties::kMaxLogitBias,
        GlimmerHandle::kWave8HistCapPerSlot);
    // P1-2: Mark history unsynced so re-enabling penalties later rebuilds across intermediate tokens!
    h->slot_pen_hist_synced[slot_id] = false;
    if (h->wave8_pen_ready) {
      cudaMemcpyAsync(h->d_pen_cfgs + slot_id, &h->h_pen_cfgs[slot_id],
                      sizeof(glimmer_penalties::GlimmerSlotPenaltyConfig),
                      cudaMemcpyHostToDevice, h->stream);
    }
    if (slot_id == 0 && was_non_neutral) h->invalidate_graphs(/*keep_warppda_graph=*/true);
    return GLIMMER_W8_OK;
  }

  if (n_bias < 0 || n_bias > glimmer_penalties::kMaxLogitBias) return GLIMMER_W8_ERR_INVALID;
  if (n_bias > 0 && (!bias_token_ids || !bias_values)) return GLIMMER_W8_ERR_INVALID;

  if (!h->ensure_wave8_penalties_alloc()) return GLIMMER_W8_ERR_CUDA;

  const bool was_non_neutral = !glimmer_penalties::is_slot_penalty_neutral(h->h_pen_cfgs[slot_id]);
  auto& sc = h->h_pen_cfgs[slot_id];
  sc.repeat_penalty    = (cfg->repeat_penalty > 0.0f) ? cfg->repeat_penalty : 1.0f;
  sc.presence_penalty  = cfg->presence_penalty;
  sc.frequency_penalty = cfg->frequency_penalty;
  sc.n_bias            = n_bias;
  sc.hist_offset       = slot_id * GlimmerHandle::kWave8HistCapPerSlot;
  sc.bias_offset       = slot_id * glimmer_penalties::kMaxLogitBias;
  sc.max_hist_capacity = GlimmerHandle::kWave8HistCapPerSlot;
  const bool new_non_neutral = !glimmer_penalties::is_slot_penalty_neutral(sc);

  if (n_bias > 0) {
    if (cudaMemcpyAsync(h->d_pen_bias_tokens + sc.bias_offset, bias_token_ids,
                        static_cast<size_t>(n_bias) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
        cudaMemcpyAsync(h->d_pen_bias_vals + sc.bias_offset, bias_values,
                        static_cast<size_t>(n_bias) * sizeof(float),
                        cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
      return GLIMMER_W8_ERR_CUDA;
    }
  }

  if (!h->slot_pen_hist_synced[slot_id]) {
    h->wave8_rebuild_penalty_history(slot_id);
  } else {
    h->wave8_sync_penalty_slot_to_gpu(slot_id);
  }
  if (slot_id == 0 && was_non_neutral != new_non_neutral) {
    h->invalidate_graphs(/*keep_warppda_graph=*/true);
  }
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_set_slot_logprobs(void* h_raw, int32_t slot_id, int32_t top_k) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots ||
      top_k < 0 || top_k > GLIMMER_W8_MAX_TOP_LOGPROBS) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (top_k > 0 && !h->ensure_wave8_logprobs_alloc()) {
    return GLIMMER_W8_ERR_CUDA;
  }
  if (h->slot_top_logprobs_k[slot_id] != top_k) {
    h->slot_top_logprobs_k[slot_id] = top_k;
    if (slot_id == 0) h->invalidate_graphs();
  }
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_get_slot_top_logprobs(
    const void* h_raw, int32_t slot_id,
    GlimmerWave8TopLogprobsResult* out_buf, int32_t max_records) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots || max_records < 0) {
    return GLIMMER_W8_ERR_INVALID;
  }
  auto& q = h->slot_logprobs_ring[slot_id];
  if (max_records == 0) {
    return static_cast<int32_t>(q.size());
  }
  if (out_buf == nullptr) return GLIMMER_W8_ERR_INVALID;
  int32_t n = 0;
  while (n < max_records && !q.empty()) {
    out_buf[n++] = q.front();
    q.pop_front();
  }
  return n;
}

GLIMMER_API int32_t glimmer_wave8_set_slot_draft_k_hint(
    void* h_raw, int32_t slot_id, int32_t effort_level, int32_t k_hint) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots ||
      effort_level < GLIMMER_EFFORT_NONE || effort_level > GLIMMER_EFFORT_XHIGH) {
    return GLIMMER_W8_ERR_INVALID;
  }
  h->slot_effort_level[slot_id] = effort_level;
  h->slot_draft_k_hint[slot_id] = (k_hint > 0) ? std::min<int32_t>(k_hint, 15) : 0;
  h->wave9_ctrl.reset_slot(slot_id, effort_level);
  if (slot_id == 0) {
    h->wave8_active_k_star_slot0 = h->resolve_adaptive_k_star(0, h->hyperdrive_max_k, nullptr);
  }
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_mmap_brain_save(void* h_raw, int32_t slot_id, const char* path) {
  using namespace glimmer_engine;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots || !path || path[0] == '\0') {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (h->is_tp() || h->is_kivi2_mode()) return GLIMMER_W8_ERR_UNSUPPORTED;
  if (h->kv.cfg.global_mode != glimmer_attn::GlobalKVMode::NVFP4_UNIT) {
    return GLIMMER_W8_ERR_UNSUPPORTED;
  }
  if (slot_id == 0) h->flush_pending_ar_taps_slot0();
  const int32_t seq_len = h->slot_seq_len[slot_id];
  if (seq_len <= 0) return GLIMMER_W8_ERR_INVALID;

  if (cudaStreamSynchronize(h->stream) != cudaSuccess) return GLIMMER_W8_ERR_CUDA;

  const size_t active_glob_bytes =
      glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(seq_len, h->kv.global_blk16_bytes);
  const int32_t df2_slices = h->has_dflash ? (h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads) : 0;
  const int32_t df2_swa    = h->has_dflash ? h->dflash.cfg.sliding_window : 0;
  const bool df2_compat =
      h->has_dflash && (h->dflash.d_kc_pool != nullptr) &&
      (static_cast<uint64_t>(df2_slices) * 128ULL * sizeof(__half) == glimmer_mmap_brain::kDf2BytesPerTokOneKV);
  const uint32_t df2_toks = df2_compat ? static_cast<uint32_t>(std::min<int32_t>(seq_len, df2_swa)) : 0u;

  bool cuda_ok = true;
  bool abort_write = false;
  auto mark_cuda_fail = [&]() {
    cuda_ok = false;
    abort_write = true;
  };
  auto fill_global = [&](uint32_t g_layer, uint8_t* dst_buf, uint64_t layer_bytes) {
    if (abort_write) return;
    const size_t copy_b = std::min<size_t>(active_glob_bytes, static_cast<size_t>(layer_bytes));
    if (copy_b > 0) {
      const uint8_t* src_g = h->kv.global_base_bytes() +
                             (static_cast<size_t>(slot_id) * kNumGlobLayers + g_layer) * h->kv.global_layer_bytes;
      if (cudaMemcpy(dst_buf, src_g, copy_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
        mark_cuda_fail();
        return;
      }
    }
    if (copy_b < static_cast<size_t>(layer_bytes)) {
      std::memset(dst_buf + copy_b, 0, static_cast<size_t>(layer_bytes) - copy_b);
    }
  };

  // P2-3: Copy 78 MiB SWA from GPU ONCE and reuse host cache for the tip copy; zero any tail padding!
  std::vector<uint8_t> swa_host_cache;
  auto fill_swa = [&](bool /*is_tip*/, uint8_t* dst_buf, uint64_t swa_bytes) {
    if (abort_write) return;
    const size_t want_b = static_cast<size_t>(swa_bytes);
    if (swa_host_cache.size() == want_b) {
      std::memcpy(dst_buf, swa_host_cache.data(), want_b);
      return;
    }
    const size_t layer_b = std::min<size_t>(h->kv.swa_layer_bytes, static_cast<size_t>(glimmer_mmap_brain::kSwaLayerBytes));
    const size_t stride_b = static_cast<size_t>(glimmer_mmap_brain::kSwaLayerBytes);
    for (int32_t s_idx = 0; s_idx < kNumSwaLayers; ++s_idx) {
      const uint8_t* src_s = reinterpret_cast<const uint8_t*>(h->kv.swa_base_ptr()) +
                             (static_cast<size_t>(slot_id) * kNumSwaLayers + s_idx) * h->kv.swa_layer_bytes;
      uint8_t* dst_s = dst_buf + static_cast<size_t>(s_idx) * stride_b;
      if (cudaMemcpy(dst_s, src_s, layer_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
        mark_cuda_fail();
        return;
      }
      if (layer_b < stride_b) {
        std::memset(dst_s + layer_b, 0, stride_b - layer_b);
      }
    }
    const size_t written_b = static_cast<size_t>(kNumSwaLayers) * stride_b;
    if (written_b < want_b) {
      std::memset(dst_buf + written_b, 0, want_b - written_b);
    }
    swa_host_cache.assign(dst_buf, dst_buf + want_b);
  };

  auto fill_df2 = [&](uint8_t* dst_kv_buf, uint64_t df2_kv_bytes) {
    if (abort_write || df2_toks == 0u) return;
    const size_t one_b = static_cast<size_t>(df2_toks) * glimmer_mmap_brain::kDf2BytesPerTokOneKV;
    if (2ULL * one_b > df2_kv_bytes) { mark_cuda_fail(); return; }
    const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
    const __half* src_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    const __half* src_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
    if (static_cast<int32_t>(df2_toks) == df2_swa) {
      if (cudaMemcpy(dst_kv_buf, src_k, one_b, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemcpy(dst_kv_buf + one_b, src_v, one_b, cudaMemcpyDeviceToHost) != cudaSuccess) {
        mark_cuda_fail();
      }
    } else if (h->d_df2_taps != nullptr) {
      __half* d_pk_k = reinterpret_cast<__half*>(h->d_df2_taps);
      __half* d_pk_v = d_pk_k + (one_b / sizeof(__half));
      // P2-2: k_glimmer_df2_kv_pack_compact processes 4 tokens per CTA!
      const dim3 g_pk(static_cast<unsigned>((df2_toks + 3u) / 4u), static_cast<unsigned>(df2_slices));
      k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_k, d_pk_k, static_cast<int32_t>(df2_toks), df2_swa);
      k_glimmer_df2_kv_pack_compact<<<g_pk, 64u, 0, h->stream>>>(src_v, d_pk_v, static_cast<int32_t>(df2_toks), df2_swa);
      if (cudaMemcpyAsync(dst_kv_buf, d_pk_k, one_b, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
          cudaMemcpyAsync(dst_kv_buf + one_b, d_pk_v, one_b, cudaMemcpyDeviceToHost, h->stream) != cudaSuccess ||
          cudaStreamSynchronize(h->stream) != cudaSuccess) {
        mark_cuda_fail();
      }
    } else {
      mark_cuda_fail();
    }
  };

  std::vector<uint8_t> empty_sam;
  const uint32_t cap_toks = std::max<uint32_t>(
      glimmer_mmap_brain::kTokensPerHugepageQuantum, static_cast<uint32_t>(seq_len));
  // P1-3: Pass &abort_write so any CUDA copy error aborts & unlinks the temp file BEFORE rename()!
  const bool ok = glimmer_mmap_brain::MmapKvBrainWriter::write_file(
      std::string(path), cap_toks,
      static_cast<uint32_t>(seq_len), static_cast<uint32_t>(seq_len),
      h->kv_tier_commit_hash, df2_toks, empty_sam,
      fill_global, fill_swa, fill_df2, &abort_write);
  if (!cuda_ok) return GLIMMER_W8_ERR_CUDA;
  return ok ? GLIMMER_W8_OK : GLIMMER_W8_ERR_IO;
}

GLIMMER_API int32_t glimmer_wave8_mmap_brain_load(void* h_raw, int32_t slot_id, const char* path) {
  using namespace glimmer_engine;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || slot_id < 0 || slot_id >= h->max_slots || !path || path[0] == '\0') {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (h->is_tp() || h->is_kivi2_mode()) return GLIMMER_W8_ERR_UNSUPPORTED;
  if (h->kv.cfg.global_mode != glimmer_attn::GlobalKVMode::NVFP4_UNIT) {
    return GLIMMER_W8_ERR_UNSUPPORTED;
  }

  int cur_dev = 0;
  (void)cudaGetDevice(&cur_dev);
  glimmer_mmap_brain::MmapKvBrain brain;
  if (!brain.mount(std::string(path), cur_dev)) return GLIMMER_W8_ERR_IO;
  // Strict CRC32 + BLAKE3 full-section integrity check before touching GPU KV!
  if (!brain.verify_full_integrity()) {
    brain.unmount();
    return GLIMMER_W8_ERR_IO;
  }

  // P1-4a: Reject snapshot from a different model/tier commit hash when both are non-zero!
  if (h->kv_tier_commit_hash != 0ULL && brain.header().commit_hash != 0ULL &&
      brain.header().commit_hash != h->kv_tier_commit_hash) {
    brain.unmount();
    return GLIMMER_W8_ERR_INVALID;
  }

  const int32_t seq_len = static_cast<int32_t>(brain.header().n_tip_tokens);
  if (seq_len <= 0 || seq_len > h->max_ctx) {
    brain.unmount();
    return GLIMMER_W8_ERR_INVALID;
  }
  if (!h->kv.ensure_slot_capacity(slot_id, seq_len, h->stream)) {
    brain.unmount();
    return GLIMMER_W8_ERR_CUDA;
  }

  auto fail_after_async = [&](int32_t rc) -> int32_t {
    // P1-4c: Always drain async H2D copies from mmap pages BEFORE unmounting!
    (void)cudaStreamSynchronize(h->stream);
    brain.unmount();
    return rc;
  };

  // Restore all 39 SWA layers (tip checkpoint, 78 MiB exact)
  const size_t swa_layer_b = std::min<size_t>(h->kv.swa_layer_bytes, static_cast<size_t>(glimmer_mmap_brain::kSwaLayerBytes));
  for (int32_t s_idx = 0; s_idx < kNumSwaLayers; ++s_idx) {
    uint8_t* dst_s = reinterpret_cast<uint8_t*>(h->kv.swa_base_ptr()) +
                     (static_cast<size_t>(slot_id) * kNumSwaLayers + s_idx) * h->kv.swa_layer_bytes;
    const void* src_s = brain.swa_tip_layer_ptr(static_cast<uint32_t>(s_idx));
    if (!src_s || cudaMemcpyAsync(dst_s, src_s, swa_layer_b, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
      return fail_after_async(GLIMMER_W8_ERR_CUDA);
    }
  }

  // Restore active Global NoPE NVFP4 KV blocks across all 13 layers
  const size_t active_glob_bytes =
      glimmer_attn::GlimmerHybridKVCache::tokens_to_blk16_bytes(seq_len, h->kv.global_blk16_bytes);
  for (int32_t g_idx = 0; g_idx < kNumGlobLayers; ++g_idx) {
    uint8_t* dst_g = h->kv.global_base_bytes() +
                     (static_cast<size_t>(slot_id) * kNumGlobLayers + g_idx) * h->kv.global_layer_bytes;
    const void* src_g = brain.global_layer_ptr(static_cast<uint32_t>(g_idx));
    if (!src_g || cudaMemcpyAsync(dst_g, src_g, active_glob_bytes, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
      return fail_after_async(GLIMMER_W8_ERR_CUDA);
    }
  }

  // Restore DFlash-2 context KV if present in brain snapshot
  glimmer_mmap_brain::BrainDf2PrefixHeader df2_hdr{};
  if (h->has_dflash && h->dflash.d_kc_pool != nullptr &&
      brain.read_df2_header(df2_hdr) && df2_hdr.has_df2 == 1 && df2_hdr.df2_tokens > 0) {
    const __half* src_k = brain.df2_k_ptr();
    const __half* src_v = brain.df2_v_ptr();
    const int32_t df2_slices = h->dflash.cfg.num_layers * h->dflash.cfg.num_kv_heads;
    const int32_t df2_swa    = h->dflash.cfg.sliding_window;
    const size_t one_b = static_cast<size_t>(df2_hdr.df2_tokens) * glimmer_mmap_brain::kDf2BytesPerTokOneKV;
    // P1-4d: Bounds-check df2_k_bytes & df2_v_bytes against one_b before copying!
    if (src_k != nullptr && src_v != nullptr && df2_hdr.df2_tokens <= df2_swa &&
        df2_hdr.df2_k_bytes >= one_b && df2_hdr.df2_v_bytes >= one_b &&
        static_cast<uint64_t>(df2_slices) * 128ULL * sizeof(__half) == glimmer_mmap_brain::kDf2BytesPerTokOneKV) {
      const size_t df2_slot_elems = static_cast<size_t>(df2_slices) * df2_swa * 128;
      __half* dst_k = h->dflash.d_kc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      __half* dst_v = h->dflash.d_vc_pool + static_cast<size_t>(slot_id) * df2_slot_elems;
      if (df2_hdr.df2_tokens == df2_swa) {
        if (cudaMemcpyAsync(dst_k, src_k, one_b, cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
            cudaMemcpyAsync(dst_v, src_v, one_b, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
          return fail_after_async(GLIMMER_W8_ERR_CUDA);
        }
      } else if (h->d_df2_taps != nullptr) {
        __half* d_pk_k = reinterpret_cast<__half*>(h->d_df2_taps);
        __half* d_pk_v = d_pk_k + (one_b / sizeof(__half));
        if (cudaMemcpyAsync(d_pk_k, src_k, one_b, cudaMemcpyHostToDevice, h->stream) != cudaSuccess ||
            cudaMemcpyAsync(d_pk_v, src_v, one_b, cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
          return fail_after_async(GLIMMER_W8_ERR_CUDA);
        }
        // P2-2: k_glimmer_df2_kv_unpack_compact processes 4 tokens per CTA!
        const dim3 g_up(static_cast<unsigned>((df2_hdr.df2_tokens + 3u) / 4u), static_cast<unsigned>(df2_slices));
        k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(d_pk_k, dst_k, df2_hdr.df2_tokens, df2_swa);
        k_glimmer_df2_kv_unpack_compact<<<g_up, 64u, 0, h->stream>>>(d_pk_v, dst_v, df2_hdr.df2_tokens, df2_swa);
      }
      h->dflash.rollback_kv(slot_id, seq_len, h->stream);
    }
  }

#if STRATA_ENABLE_SUPERLUMINAL_ENABLED
  if (!h->is_tp()) {
    h->hyperprefill_qsa_ws.reset_slot(slot_id);
    if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_ORBITAL_QSA && h->qsa4m.ready) {
      h->qsa4m.rebuild_slot(h->kv, slot_id, seq_len, h->stream);
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
      (void)glimmer_qsa::launch_glimmer_qsa_rebuild_slot(h->kv, h->qsa_cache, slot_id, seq_len, h->stream);
    } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_FULL_VMM &&
               h->selective_kv_active && h->selkv_rt.ready) {
      (void)h->selkv_rt.rebuild_slot(h->kv, slot_id, seq_len, h->stream);
    } else if (h->is_nope_kv_mode()) {
      h->nope_slots[slot_id].reset_slot(h->stream);
      if (h->narmer_orbital.ready) h->narmer_orbital.evict_slot(slot_id, h->nvme_pager);
      h->sync_nope_slot_from_kv(slot_id, seq_len, h->stream);
    }
  }
#endif
  if (h->sam_ready) h->sam_pool.reset_slot(slot_id, h->stream);
  if (h->dynctx.active) h->dynctx.reset_slot(slot_id, h->stream);
  // P1-4b: Cleanly reset Wave 8 per-slot state (WarpPDA, penalties, logprobs, K*, ThoughtGate, LexHash)
  h->reset_wave8_slot_state(slot_id);

  const cudaError_t ce = cudaStreamSynchronize(h->stream);
  brain.unmount();
  if (ce != cudaSuccess) return GLIMMER_W8_ERR_CUDA;

  h->slot_seq_len[slot_id] = seq_len;
  h->slot_sam_len[slot_id] = seq_len;
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
    h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = 0u;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
    h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = 0;
  }
  if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
    h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] = -1;
  }
  h->slot_tokens[slot_id].clear();
  if (slot_id == 0) h->ar_tap_count = 0;
  h->wave8_mmap_brain_loads += 1;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_get_telemetry(const void* h_raw, GlimmerWave8Telemetry* out) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  if (!h || !out) return GLIMMER_W8_ERR_INVALID;
  std::memset(out, 0, sizeof(*out));
  out->active_flags                = h->wave8_flags;
  out->streamk_gemm_dispatches     = h->wave8_streamk_gemm_dispatches +
                                     (h->is_tp() ? h->tp->streamk_dispatches.load(std::memory_order_relaxed) : 0ULL);
  out->pdl_attn_dispatches         = h->wave8_pdl_attn_dispatches +
                                     (h->is_tp() ? h->tp->pdl_attn_dispatches.load(std::memory_order_relaxed) : 0ULL);
  out->lm_unified_dispatches       = h->wave8_lm_unified_dispatches;
  out->warp_pda_spliced_tokens     = h->wave8_warp_pda_spliced_tokens;
  out->warp_pda_masked_steps       = h->wave8_warp_pda_masked_steps;
  out->adaptive_k_star_overrides   = h->wave8_adaptive_k_star_overrides;
  out->tree64_omnitrie_steps       = h->wave8_tree64_omnitrie_steps;
  out->chunked_batch_steps         = h->wave8_chunked_batch_steps;
  out->gpu_penalty_steps           = h->wave8_gpu_penalty_steps;
  out->top_logprobs_tokens         = h->wave8_top_logprobs_tokens;
  out->mmap_brain_loads            = h->wave8_mmap_brain_loads;
  out->super_thought_gate_triggers = h->wave8_super_thought_gate_triggers;
  out->super_turboquant_certified  = h->wave8_super_turboquant_certified;
  out->unsafe_excess_total         = 0.0;
  if (h->spline_bank.is_initialized()) {
    if (h->sleep_level > 0 || h->is_stream_capturing()) {
      if (h->cached_audit_valid) {
        out->unsafe_excess_total = h->cached_audit_snap.unsafe_excess_total;
      }
    } else {
      glimmer_neutr::GlimmerNeutrAuditSnapshot audit{};
      if (h->fetch_audit_once(&audit)) {
        out->unsafe_excess_total = audit.unsafe_excess_total;
      }
    }
  }
  out->sm_count            = glimmer_engine::glimmer_device_sm_count();
  out->active_k_star_slot0 = h->wave8_active_k_star_slot0;
  return GLIMMER_W8_OK;
}

GLIMMER_API void* glimmer_wave8_get_grammar_mailbox_ptr(GlimmerHandle* h, uint64_t* out_bytes) {
  if (out_bytes) *out_bytes = 0ULL;
  if (!h || h->sleep_level > 0) return nullptr;
  if (!h->ensure_gm_ready()) return nullptr;
  if (out_bytes) *out_bytes = h->gm_rt.layout.total_bytes;
  return h->gm_rt.h_base;
}

GLIMMER_API int32_t glimmer_wave8_set_slot_async_grammar(
    GlimmerHandle* h, int32_t slot_id, uint64_t generation, int32_t enable) {
  if (!h || slot_id < 0 || slot_id >= h->max_slots) return GLIMMER_W8_ERR_INVALID;
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  const bool want_enable = (enable != 0);
  const bool prev_active = h->slot_async_gram_active[slot_id];
  const uint64_t prev_gen = h->slot_async_gram_gen[slot_id];

  if (!want_enable) {
    h->slot_async_gram_active[slot_id] = false;
    h->slot_async_gram_gen[slot_id]    = 0ULL;
    if (h->gm_rt.initialized) {
      if (!h->gm_rt.set_slot_state(slot_id, 0ULL, false, h->stream) ||
          !h->gm_rt.clear_slot_carryover(slot_id, h->stream)) {
        return GLIMMER_W8_ERR_CUDA;
      }
    }
    return GLIMMER_W8_OK;
  }

  if (!h->ensure_gm_ready()) return GLIMMER_W8_ERR_CUDA;
  if (!h->gm_rt.set_slot_state(slot_id, generation, true, h->stream)) {
    return GLIMMER_W8_ERR_CUDA;
  }
  if (!prev_active || prev_gen != generation) {
    if (!h->gm_rt.clear_slot_carryover(slot_id, h->stream)) {
      return GLIMMER_W8_ERR_CUDA;
    }
  }
  h->slot_async_gram_gen[slot_id]    = generation;
  h->slot_async_gram_active[slot_id] = true;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_move_slot_async_grammar(
    GlimmerHandle* h, int32_t dst_slot, int32_t src_slot) {
  if (!h || dst_slot < 0 || dst_slot >= h->max_slots ||
      src_slot < 0 || src_slot >= h->max_slots) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  if (dst_slot == src_slot) return GLIMMER_W8_OK;

  const bool src_prev = h->slot_async_gram_active[src_slot];
  if (!src_prev) {
    h->slot_async_gram_active[dst_slot] = false;
    h->slot_async_gram_gen[dst_slot]    = 0ULL;
    if (h->gm_rt.initialized) {
      if (!h->gm_rt.set_slot_state(dst_slot, 0ULL, false, h->stream) ||
          !h->gm_rt.clear_slot_carryover(dst_slot, h->stream)) {
        return GLIMMER_W8_ERR_CUDA;
      }
    }
    return GLIMMER_W8_OK;
  }

  if (!h->gm_rt.initialized) return GLIMMER_W8_ERR_INVALID;
  if (!h->gm_rt.move_slot_state(dst_slot, src_slot, h->stream)) {
    return GLIMMER_W8_ERR_CUDA;
  }
  h->slot_async_gram_active[dst_slot] = true;
  h->slot_async_gram_gen[dst_slot]    = h->slot_async_gram_gen[src_slot];
  h->slot_async_gram_active[src_slot] = false;
  h->slot_async_gram_gen[src_slot]    = 0ULL;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave8_get_grammar_mailbox_stats(
    const GlimmerHandle* h, GlimmerAsyncGrammarStats* out_stats) {
  if (!h || !out_stats) return GLIMMER_W8_ERR_INVALID;
  neutr_grammar::NeutrGmStatsPod pod{};
  h->gm_rt.read_stats(&pod, h->count_async_grammar_slots());
  std::memcpy(out_stats, &pod, sizeof(GlimmerAsyncGrammarStats));
  return GLIMMER_W8_OK;
}

// =============================================================================
// 11. Wave 11 (:8086 Superluminal ONLY) MFlashKV + EXL3 + TQ2 C-ABI
//     (6 Additive Symbols -> 54 Total Exported glimmer_* Symbols!)
// =============================================================================
#if !STRATA_ENABLE_SUPERLUMINAL_ENABLED

GLIMMER_API int32_t glimmer_wave11_mflash_configure(
    void* h_raw, const GlimmerWave11MFlashConfig* cfg) {
  (void)cfg;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave11_get_io_rings(
    void* h_raw, void** out_sq_ring, void** out_cq_ring, int32_t* out_cap) {
  if (out_sq_ring) *out_sq_ring = nullptr;
  if (out_cq_ring) *out_cq_ring = nullptr;
  if (out_cap)     *out_cap     = 0;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave11_load_lookahead_weights(void* h_raw, const char* path) {
  (void)path;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave11_load_exl3_dir(void* h_raw, const char* exl3_dir) {
  (void)exl3_dir;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave11_set_tq2_storage(
    void* h_raw, int32_t enable, float cert_eps) {
  (void)enable; (void)cert_eps;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave11_get_telemetry(
    const void* h_raw, GlimmerWave11Telemetry* out) {
  if (!h_raw || !out) return GLIMMER_W8_ERR_INVALID;
  std::memset(out, 0, sizeof(*out));
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave12_load_photon(
    void* h_raw, const char* path, const GlimmerWave12PhotonConfig* cfg) {
  (void)path; (void)cfg;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave12_calibrate_photon_taps(
    void* h_raw, const int32_t* tokens, int32_t n_tokens,
    const char* out_dir, const GlimmerWave12CalibConfig* cfg) {
  (void)tokens; (void)n_tokens; (void)out_dir; (void)cfg;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_wave12_prefill_orb2_bf16(
    void* h_raw, int32_t slot_id, const int32_t* tokens, int32_t n_tokens,
    const uint8_t* wire_hdr_80b, const uint16_t* payload_bf16, size_t payload_bytes,
    const GlimmerWave12Orb2SpliceConfig* cfg, float* out_logits_or_null) {
  (void)slot_id; (void)tokens; (void)n_tokens; (void)wire_hdr_80b;
  (void)payload_bf16; (void)payload_bytes; (void)cfg; (void)out_logits_or_null;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_selective_kv_configure(
    void* h_raw, const GlimmerSelectiveKvConfig* cfg) {
  (void)cfg;
  return h_raw ? GLIMMER_W8_ERR_SUPER_DENIED : GLIMMER_W8_ERR_INVALID;
}

GLIMMER_API int32_t glimmer_selective_kv_get_telemetry(
    const void* h_raw, GlimmerSelectiveKvTelemetry* out) {
  if (!h_raw || !out) return GLIMMER_W8_ERR_INVALID;
  std::memset(out, 0, sizeof(*out));
  return GLIMMER_W8_OK;
}

#else

GLIMMER_API int32_t glimmer_wave11_mflash_configure(
    void* h_raw, const GlimmerWave11MFlashConfig* cfg) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !cfg) return GLIMMER_W8_ERR_INVALID;
  // HARD DUAL-PORT FIREWALL: NEVER allow MFlashKV on :8085 Lossless or TP!
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  glimmer_mflash::GlimmerWave11MFlashConfig mcfg{};
  std::memcpy(&mcfg, cfg, sizeof(mcfg));
  uint64_t req_flags = GLIMMER_W11_FLAG_SUPER_MFLASHKV_4K | GLIMMER_W11_FLAG_SUPER_ASYNC_NVME_IO;
  if (mcfg.prefetch_lookahead > 0) {
    req_flags |= GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L;
  }
  const int32_t rc = h->w11_mflash.configure(
      h->hyperdrive_mode,
      glimmer_mflash::kPortSuperluminal8086,
      req_flags,
      mcfg);
  if (rc == GLIMMER_W8_OK) {
    h->wave8_flags |= req_flags;
    h->invalidate_graphs();
    h->graph_wave8_flags = h->wave8_flags;
  }
  return rc;
}

GLIMMER_API int32_t glimmer_wave11_get_io_rings(
    void* h_raw, void** out_sq_ring, void** out_cq_ring, int32_t* out_cap) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h) return GLIMMER_W8_ERR_INVALID;
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  if (!h->w11_mflash.mflash_active ||
      !h->w11_mflash.h_sq_entries ||
      !h->w11_mflash.h_cq_entries ||
      h->w11_mflash.ring_cap == 0u) {
    return GLIMMER_W8_ERR_UNSUPPORTED;
  }
  if (out_sq_ring) *out_sq_ring = static_cast<void*>(h->w11_mflash.h_sq_entries);
  if (out_cq_ring) *out_cq_ring = static_cast<void*>(h->w11_mflash.h_cq_entries);
  if (out_cap)     *out_cap     = static_cast<int32_t>(h->w11_mflash.ring_cap);
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave11_load_lookahead_weights(void* h_raw, const char* path) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !path || !path[0]) return GLIMMER_W8_ERR_INVALID;
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  std::FILE* fp = std::fopen(path, "rb");
  if (!fp) return GLIMMER_W8_ERR_IO;
  std::fclose(fp);
  h->w11_lookahead_path   = path;
  h->w11_lookahead_loaded = true;
  h->wave8_flags |= GLIMMER_W11_FLAG_SUPER_LOOKAHEAD_2L;
  h->invalidate_graphs();
  h->graph_wave8_flags = h->wave8_flags;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave11_load_exl3_dir(void* h_raw, const char* exl3_dir) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !exl3_dir || !exl3_dir[0]) return GLIMMER_W8_ERR_INVALID;
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  const std::string manifest_path = std::string(exl3_dir) + "/exl3_52l_manifest.json";
  std::FILE* fp = std::fopen(manifest_path.c_str(), "rb");
  if (!fp) return GLIMMER_W8_ERR_IO;
  char buf[4096];
  const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, fp);
  std::fclose(fp);
  buf[nread] = '\0';
  const std::string head(buf, nread);
  // Fail-closed manifest firewall check: reject spoofed lossless_kl0_eligible=true
  if (head.find("\"lossless_kl0_eligible\": true") != std::string::npos ||
      head.find("\"lossless_kl0_eligible\":true") != std::string::npos) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  const uint64_t commit_hash =
      (h->kv_tier_commit_hash != 0ULL) ? h->kv_tier_commit_hash : h->w11_mflash.tier_commit_hash;
  glimmer_mflash::Exl3FirewallMeta meta{};
  meta.tier_magic            = glimmer_mflash::kExl3TierMagic;
  meta.header_flags          = glimmer_mflash::kExl3FlagSuperOnly |
                               glimmer_mflash::kExl3FlagPackedE8 |
                               glimmer_mflash::kExl3FlagCrc32Valid;
  meta.lossless_kl0_eligible = false;
  meta.is_superluminal_only  = true;
  meta.allowed_port_mask     = (1u << 1); // :8086 only
  meta.forbidden_port_mask   = (1u << 0); // :8085 forbidden
  meta.tier_commit_hash      = commit_hash;
  const int32_t rc = h->w11_mflash.enable_exl3(
      h->hyperdrive_mode, glimmer_mflash::kPortSuperluminal8086, meta);
  if (rc != GLIMMER_W8_OK) return rc;
  h->w11_exl3_dir = exl3_dir;
  h->wave8_flags |= GLIMMER_W11_FLAG_SUPER_EXL3_MLP;
  h->invalidate_graphs();
  h->graph_wave8_flags = h->wave8_flags;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave11_set_tq2_storage(
    void* h_raw, int32_t enable, float cert_eps) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h) return GLIMMER_W8_ERR_INVALID;
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  if (enable == 0) {
    h->w11_mflash.tq2_storage_active = false;
    h->wave8_flags &= ~GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE;
    h->invalidate_graphs();
    h->graph_wave8_flags = h->wave8_flags;
    return GLIMMER_W8_OK;
  }
  if (!std::isfinite(cert_eps) || cert_eps <= 0.0f || cert_eps > 0.5f) {
    return GLIMMER_W8_ERR_INVALID;
  }
  const int32_t rc = h->w11_mflash.enable_tq2_storage(
      h->hyperdrive_mode, glimmer_mflash::kPortSuperluminal8086);
  if (rc != GLIMMER_W8_OK) return rc;
  h->w11_tq2_cert_eps = cert_eps;
  h->wave8_flags |= GLIMMER_W11_FLAG_SUPER_TQ2_STORAGE;
  h->invalidate_graphs();
  h->graph_wave8_flags = h->wave8_flags;
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_wave11_get_telemetry(
    const void* h_raw, GlimmerWave11Telemetry* out) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  if (!h || !out) return GLIMMER_W8_ERR_INVALID;
  glimmer_mflash::GlimmerWave11Telemetry mtel{};
  const int32_t rc = h->w11_mflash.get_telemetry(&mtel);
  if (rc != GLIMMER_W8_OK) return rc;
  if (h->spline_bank.is_initialized() && h->is_superluminal_tier()) {
    if (h->sleep_level > 0 || h->is_stream_capturing()) {
      if (h->cached_audit_valid) {
        mtel.unsafe_excess_total += h->cached_audit_snap.unsafe_excess_total;
      }
    } else {
      glimmer_neutr::GlimmerNeutrAuditSnapshot audit{};
      if (h->fetch_audit_once(&audit)) {
        mtel.unsafe_excess_total += audit.unsafe_excess_total;
      }
    }
  }
  std::memcpy(out, &mtel, sizeof(*out));
  return GLIMMER_W8_OK;
}

// =============================================================================
// 12. Glimmer-PHOTON (:8086 Superluminal ONLY) GHF1 Loader & Tap Calibration
// =============================================================================
GLIMMER_API int32_t glimmer_wave12_load_photon(
    void* h_raw, const char* path, const GlimmerWave12PhotonConfig* cfg) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !path || !path[0] || !cfg) return GLIMMER_W8_ERR_INVALID;
  // HARD DUAL-PORT FIREWALL: NEVER allow PHOTON on :8085 Lossless or multi-GPU TP!
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  if (cfg->tier_magic != GLIMMER_W11_MFLASH_TIER_MAGIC ||
      cfg->tier_commit_hash == 0ULL ||
      cfg->flags != 0u ||
      cfg->reserved0 != 0 ||
      (cfg->enable_teacher_taps != 0 && cfg->enable_teacher_taps != 1)) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->stream) (void)cudaStreamSynchronize(h->stream);
  std::string err;
  const int32_t rc = h->w12_photon.load_from_file(
      path,
      h->hyperdrive_mode,
      h->is_tp(),
      cfg->tier_commit_hash,
      cfg->win_tokens,
      cfg->tail_exact,
      cfg->enable_teacher_taps != 0,
      h->stream,
      &err);
  if (rc != glimmer_photon::kPhotonOk) {
    std::fprintf(stderr, "[glimmer:8086] PHOTON GHF1 load rejected (%d): %s\n", rc, err.c_str());
    h->w12_photon_path.clear();
    return rc;
  }
  h->w12_photon_path = path;
  h->invalidate_graphs();
  return GLIMMER_W8_OK;
}

// Offline GHF1 teacher-tap capture (:8086 single-GPU ONLY; fails closed with -2 on :8085/TP).
GLIMMER_API int32_t glimmer_wave12_calibrate_photon_taps(
    void* h_raw, const int32_t* tokens, int32_t n_tokens,
    const char* out_dir, const GlimmerWave12CalibConfig* cfg) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !tokens || !out_dir || !out_dir[0] || !cfg || n_tokens <= 0) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  if (cfg->tier_magic != GLIMMER_W11_MFLASH_TIER_MAGIC ||
      cfg->flags != 0u || cfg->reserved0 != 0 || cfg->reserved1 != 0 ||
      (cfg->dtype_f16 != 0 && cfg->dtype_f16 != 1)) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->is_kivi2_mode() || h->is_nope_kv_mode()) {
    return GLIMMER_W8_ERR_UNSUPPORTED;
  }
  const int32_t C = (cfg->compress_factor == 0) ? 8 : cfg->compress_factor;
  const int32_t win_tokens = (cfg->win_tokens == 0) ? glimmer_photon::kPhotonMaxWinToks : cfg->win_tokens;
  const int32_t k_early = (cfg->k_early_layers == 0) ? glimmer_photon::kPhotonEarlyLayersDef : cfg->k_early_layers;
  if ((C != 4 && C != 8) ||
      win_tokens < glimmer_photon::kPhotonWinAlign ||
      win_tokens > glimmer_photon::kPhotonMaxWinToks ||
      (win_tokens % glimmer_photon::kPhotonWinAlign) != 0 ||
      (win_tokens % C) != 0 ||
      k_early < 1 || k_early > 3) {
    return GLIMMER_W8_ERR_INVALID;
  }
  const int32_t M_c = win_tokens / C;
  if (M_c > h->prefill_chunk_cap) {
    return GLIMMER_W8_ERR_INVALID;
  }
  const int32_t n_eff = (n_tokens / win_tokens) * win_tokens;
  if (n_eff <= 0 || n_eff > h->max_ctx) {
    return GLIMMER_W8_ERR_INVALID;
  }
  const int32_t n_coarse = n_eff / C;
  const bool out_f16 = (cfg->dtype_f16 != 0);

#ifndef __linux__
  (void)n_coarse; (void)out_f16;
  return GLIMMER_W8_ERR_UNSUPPORTED;
#else
  if (::mkdir(out_dir, 0700) != 0 && errno != EEXIST) {
    return GLIMMER_W8_ERR_IO;
  }
  const int dir_fd = ::open(out_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dir_fd < 0) return GLIMMER_W8_ERR_IO;

  const uid_t my_euid = ::geteuid();
  struct stat dst{};
  if (::fstat(dir_fd, &dst) != 0 ||
      !S_ISDIR(dst.st_mode) ||
      dst.st_uid != my_euid ||
      (dst.st_mode & 0077) != 0) {
    ::close(dir_fd);
    return GLIMMER_W8_ERR_IO;
  }

  auto open_hardened_file = [&](const char* name, size_t total_bytes, bool* created_out) -> int {
    const int fd = ::openat(
        dir_fd, name, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 ||
        !S_ISREG(fst.st_mode) ||
        fst.st_uid != my_euid ||
        fst.st_nlink != 1) {
      ::close(fd);
      return -1;
    }
    if (::fchmod(fd, 0600) != 0) {
      ::close(fd);
      return -1;
    }
    const int fl = ::fcntl(fd, F_GETFL, 0);
    if (fl < 0 || ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
      ::close(fd);
      return -1;
    }
    if (created_out) *created_out = true;
    if (total_bytes > 0 && ::ftruncate(fd, static_cast<off_t>(total_bytes)) != 0) {
      ::close(fd);
      return -1;
    }
    return fd;
  };
  const size_t hbar_total = static_cast<size_t>(n_eff) * glimmer_engine::kHidden * sizeof(uint16_t);
  const size_t ek_total   = static_cast<size_t>(glimmer_photon::kPhotonGlobalLayers) *
                            static_cast<size_t>(n_eff) * glimmer_photon::kPhotonKvDim * sizeof(uint16_t);
  const size_t ck_total   = static_cast<size_t>(glimmer_photon::kPhotonGlobalLayers) *
                            static_cast<size_t>(n_coarse) * glimmer_photon::kPhotonKvDim * sizeof(uint16_t);

  bool created_hbar = false;
  bool created_ek   = false;
  bool created_ev   = false;
  bool created_ck   = false;
  bool created_cv   = false;
  int fd_hbar = open_hardened_file("hbar_l2.bin", hbar_total, &created_hbar);
  int fd_ek   = open_hardened_file("exact_k.bin", ek_total, &created_ek);
  int fd_ev   = open_hardened_file("exact_v.bin", ek_total, &created_ev);
  int fd_ck   = open_hardened_file("coarse_k.bin", ck_total, &created_ck);
  int fd_cv   = open_hardened_file("coarse_v.bin", ck_total, &created_cv);
  auto close_all = [&](bool unlink_on_error) {
    if (fd_hbar >= 0) { ::close(fd_hbar); fd_hbar = -1; }
    if (fd_ek   >= 0) { ::close(fd_ek);   fd_ek   = -1; }
    if (fd_ev   >= 0) { ::close(fd_ev);   fd_ev   = -1; }
    if (fd_ck   >= 0) { ::close(fd_ck);   fd_ck   = -1; }
    if (fd_cv   >= 0) { ::close(fd_cv);   fd_cv   = -1; }
    if (unlink_on_error) {
      if (created_hbar) (void)::unlinkat(dir_fd, "hbar_l2.bin", 0);
      if (created_ek)   (void)::unlinkat(dir_fd, "exact_k.bin", 0);
      if (created_ev)   (void)::unlinkat(dir_fd, "exact_v.bin", 0);
      if (created_ck)   (void)::unlinkat(dir_fd, "coarse_k.bin", 0);
      if (created_cv)   (void)::unlinkat(dir_fd, "coarse_v.bin", 0);
    }
    ::close(dir_fd);
  };
  if (fd_hbar < 0 || fd_ek < 0 || fd_ev < 0 || fd_ck < 0 || fd_cv < 0) {
    close_all(true);
    return GLIMMER_W8_ERR_IO;
  }

  auto pwrite_all = [](int fd, const void* buf, size_t n, size_t off, int* errno_out) -> bool {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
      const ssize_t r = ::pwrite(fd, p + done, n - done, static_cast<off_t>(off + done));
      if (r < 0) {
        if (errno == EINTR) continue;
        if (errno_out) *errno_out = errno;
        return false;
      }
      if (r == 0) {
        if (errno_out) *errno_out = EIO;
        return false;
      }
      done += static_cast<size_t>(r);
    }
    return true;
  };

  const int32_t tap_cap = std::max<int32_t>(M_c, h->prefill_chunk_cap);
  __nv_bfloat16* d_hbar_tmp   = nullptr;
  __nv_bfloat16* d_coarse_tmp = nullptr;
  __nv_bfloat16* d_k_tmp      = nullptr;
  __nv_bfloat16* d_v_tmp      = nullptr;
  auto free_gpu = [&]() {
    if (d_hbar_tmp)   { (void)cudaFree(d_hbar_tmp);   d_hbar_tmp   = nullptr; }
    if (d_coarse_tmp) { (void)cudaFree(d_coarse_tmp); d_coarse_tmp = nullptr; }
    if (d_k_tmp)      { (void)cudaFree(d_k_tmp);      d_k_tmp      = nullptr; }
    if (d_v_tmp)      { (void)cudaFree(d_v_tmp);      d_v_tmp      = nullptr; }
  };
  const size_t hbar_b   = static_cast<size_t>(win_tokens) * glimmer_engine::kHidden * sizeof(__nv_bfloat16);
  const size_t coarse_b = static_cast<size_t>(M_c) * glimmer_engine::kHidden * sizeof(__nv_bfloat16);
  const size_t kv_tmp_b = static_cast<size_t>(tap_cap) * glimmer_photon::kPhotonKvDim * sizeof(__nv_bfloat16);
  if (cudaMalloc(&d_hbar_tmp, hbar_b) != cudaSuccess ||
      cudaMalloc(&d_coarse_tmp, coarse_b) != cudaSuccess ||
      cudaMalloc(&d_k_tmp, kv_tmp_b) != cudaSuccess ||
      cudaMalloc(&d_v_tmp, kv_tmp_b) != cudaSuccess) {
    const cudaError_t ce = cudaGetLastError();
    std::fprintf(stderr, "[glimmer:8086] PHOTON calib cudaMalloc failed: %s\n", cudaGetErrorString(ce));
    free_gpu();
    close_all(true);
    return GLIMMER_W8_ERR_CUDA;
  }

  // Reset slot 0 FIRST, THEN map VMM global KV capacity (glimmer_slot_reset unmaps pages > 0!).
  (void)glimmer_slot_reset(h, 0);
  if (!h->ensure_kv_cap_for_mode(0, n_eff, h->stream)) {
    free_gpu();
    close_all(true);
    return GLIMMER_ERR_OOM;
  }

  struct CalibSink {
    int fd_hbar, fd_ek, fd_ev, fd_ck, fd_cv;
    int32_t n_eff, n_coarse;
    int32_t tok_pos = 0;
    int32_t c_pos = 0;
    int32_t kv_row_cursor[glimmer_photon::kPhotonGlobalLayers]{};
    bool out_f16 = false;
    bool io_ok = true;
    bool cuda_failed = false;
    std::vector<uint16_t> h_stage;
    std::vector<uint16_t> h_conv;
    decltype(pwrite_all) writer;

    void write_bf16_or_f16(int fd, const char* tag, int32_t g_idx,
                           const __nv_bfloat16* d_src, size_t n_elems, size_t off_bytes, cudaStream_t s) {
      if (!io_ok || n_elems == 0) return;
      if (h_stage.size() < n_elems) h_stage.resize(n_elems);
      const cudaError_t ce_cpy = cudaMemcpyAsync(
          h_stage.data(), d_src, n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, s);
      if (ce_cpy != cudaSuccess) {
        std::fprintf(stderr,
            "[glimmer:8086] PHOTON calib %s g=%d tok=%d c=%d off=%zu cudaMemcpyAsync failed: %s\n",
            tag, g_idx, tok_pos, c_pos, off_bytes, cudaGetErrorString(ce_cpy));
        cuda_failed = true;
        io_ok = false;
        return;
      }
      const cudaError_t ce_sync = cudaStreamSynchronize(s);
      if (ce_sync != cudaSuccess) {
        std::fprintf(stderr,
            "[glimmer:8086] PHOTON calib %s g=%d tok=%d c=%d off=%zu cudaStreamSynchronize failed: %s\n",
            tag, g_idx, tok_pos, c_pos, off_bytes, cudaGetErrorString(ce_sync));
        cuda_failed = true;
        io_ok = false;
        return;
      }
      int wr_errno = 0;
      if (!out_f16) {
        if (!writer(fd, h_stage.data(), n_elems * sizeof(uint16_t), off_bytes, &wr_errno)) {
          std::fprintf(stderr,
              "[glimmer:8086] PHOTON calib %s g=%d off=%zu bytes=%zu pwrite failed: %s (errno=%d)\n",
              tag, g_idx, off_bytes, n_elems * sizeof(uint16_t), std::strerror(wr_errno), wr_errno);
          io_ok = false;
        }
        return;
      }
      if (h_conv.size() < n_elems) h_conv.resize(n_elems);
      for (size_t i = 0; i < n_elems; ++i) {
        const uint32_t bits = static_cast<uint32_t>(h_stage[i]) << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &bits, sizeof(fv));
        const __half hv = __float2half_rn(fv);
        std::memcpy(&h_conv[i], &hv, sizeof(uint16_t));
      }
      if (!writer(fd, h_conv.data(), n_elems * sizeof(uint16_t), off_bytes, &wr_errno)) {
        std::fprintf(stderr,
            "[glimmer:8086] PHOTON calib %s g=%d off=%zu bytes=%zu pwrite failed: %s (errno=%d)\n",
            tag, g_idx, off_bytes, n_elems * sizeof(uint16_t), std::strerror(wr_errno), wr_errno);
        io_ok = false;
      }
    }
  } sink{fd_hbar, fd_ek, fd_ev, fd_ck, fd_cv, n_eff, n_coarse, 0, 0, {}, out_f16, true, false, {}, {}, pwrite_all};

  auto on_hbar = [](void* ctx, const __nv_bfloat16* d_hb, int32_t n_rows, cudaStream_t s) {
    auto* st = static_cast<CalibSink*>(ctx);
    const size_t n_el = static_cast<size_t>(n_rows) * glimmer_engine::kHidden;
    const size_t off  = static_cast<size_t>(st->tok_pos) * glimmer_engine::kHidden * sizeof(uint16_t);
    st->write_bf16_or_f16(st->fd_hbar, "hbar_l2", -1, d_hb, n_el, off, s);
  };
  auto on_kv = [](void* ctx, int32_t g_idx, bool is_coarse,
                  const __nv_bfloat16* d_k, const __nv_bfloat16* d_v, int32_t n_rows, cudaStream_t s) {
    auto* st = static_cast<CalibSink*>(ctx);
    if (g_idx < 0 || g_idx >= glimmer_photon::kPhotonGlobalLayers) { st->io_ok = false; return; }
    const int32_t row0 = is_coarse ? st->c_pos : st->kv_row_cursor[g_idx];
    const int32_t stride_n = is_coarse ? st->n_coarse : st->n_eff;
    const size_t n_el = static_cast<size_t>(n_rows) * glimmer_photon::kPhotonKvDim;
    const size_t off  = (static_cast<size_t>(g_idx) * static_cast<size_t>(stride_n) +
                         static_cast<size_t>(row0)) * glimmer_photon::kPhotonKvDim * sizeof(uint16_t);
    st->write_bf16_or_f16(is_coarse ? st->fd_ck : st->fd_ek, is_coarse ? "coarse_k" : "exact_k", g_idx, d_k, n_el, off, s);
    st->write_bf16_or_f16(is_coarse ? st->fd_cv : st->fd_ev, is_coarse ? "coarse_v" : "exact_v", g_idx, d_v, n_el, off, s);
    if (!is_coarse) st->kv_row_cursor[g_idx] += n_rows;
  };

  // Pass A: exact 52L forward pass capturing hbar_l2 + pre-norm exact_k/exact_v (slot 0 already reset + mapped).
  glimmer_photon::GlimmerPhotonTeacherHook hook_a{};
  hook_a.is_coarse_pass = false;
  hook_a.n_toks = n_eff;
  hook_a.user_ctx = &sink;
  hook_a.on_l2_hbar = on_hbar;
  hook_a.on_global_kv = on_kv;

  for (int32_t off = 0; off < n_eff && sink.io_ok; off += h->prefill_chunk_cap) {
    const int32_t sub = std::min<int32_t>(h->prefill_chunk_cap, n_eff - off);
    sink.tok_pos = off;
    for (int32_t g = 0; g < glimmer_photon::kPhotonGlobalLayers; ++g) sink.kv_row_cursor[g] = off;
    const cudaError_t ce_tok_a = cudaMemcpyAsync(
        h->d_tok_ids, tokens + off,
        static_cast<size_t>(sub) * sizeof(int32_t),
        cudaMemcpyHostToDevice, h->stream);
    if (ce_tok_a != cudaSuccess) {
      std::fprintf(stderr,
          "[glimmer:8086] PHOTON calib Pass A token cudaMemcpyAsync failed: %s\n",
          cudaGetErrorString(ce_tok_a));
      sink.cuda_failed = true;
      sink.io_ok = false;
      break;
    }
    glimmer_photon::GlimmerPhotonPassCtx pctx_a{};
    pctx_a.mode = 0;
    pctx_a.win_base_pos = off;
    pctx_a.win_tokens = sub;
    pctx_a.compress_factor = C;
    pctx_a.k_early_layers = k_early;
    pctx_a.d_k_tmp = d_k_tmp;
    pctx_a.d_v_tmp = d_v_tmp;
    pctx_a.k_tmp_cap = tap_cap;
    pctx_a.teacher_hook = &hook_a;
    h->enqueue_base_layers(
        0, h->d_tok_ids, false, sub, nullptr, off,
        false, false, 0, h->stream, false, nullptr, nullptr, false, false, 0, &pctx_a);
    h->slot_seq_len[0] = off + sub;
  }

  // Pass B: Stage 1 exact (L0..K_early-1) -> rmspool -> Stage 2 coarse (L{K_early}..L51) capturing coarse_k/coarse_v.
  if (sink.io_ok) {
    (void)glimmer_slot_reset(h, 0);
    if (!h->ensure_kv_cap_for_mode(0, n_coarse, h->stream)) {
      free_gpu();
      close_all(true);
      return GLIMMER_ERR_OOM;
    }
    glimmer_photon::GlimmerPhotonTeacherHook hook_b{};
    hook_b.is_coarse_pass = true;
    hook_b.n_toks = n_eff;
    hook_b.M_c = M_c;
    hook_b.user_ctx = &sink;
    hook_b.on_l2_hbar = nullptr;
    hook_b.on_global_kv = on_kv;

    for (int32_t w = 0; w < n_eff && sink.io_ok; w += win_tokens) {
      const int32_t c_pos = (w / win_tokens) * M_c;
      sink.c_pos = c_pos;
      for (int32_t off = 0; off < win_tokens && sink.io_ok; off += h->prefill_chunk_cap) {
        const int32_t sub = std::min<int32_t>(h->prefill_chunk_cap, win_tokens - off);
        const cudaError_t ce_tok_b = cudaMemcpyAsync(
            h->d_tok_ids, tokens + w + off,
            static_cast<size_t>(sub) * sizeof(int32_t),
            cudaMemcpyHostToDevice, h->stream);
        if (ce_tok_b != cudaSuccess) {
          std::fprintf(stderr,
              "[glimmer:8086] PHOTON calib Pass B token cudaMemcpyAsync failed: %s\n",
              cudaGetErrorString(ce_tok_b));
          sink.cuda_failed = true;
          sink.io_ok = false;
          break;
        }
        glimmer_photon::GlimmerPhotonPassCtx pctx1{};
        pctx1.mode = 1;
        pctx1.win_base_pos = w + off;
        pctx1.win_tokens = sub;
        pctx1.compress_factor = C;
        pctx1.k_early_layers = k_early;
        pctx1.d_hbar_dst = d_hbar_tmp + static_cast<size_t>(off) * glimmer_engine::kHidden;
        h->enqueue_base_layers(
            0, h->d_tok_ids, false, sub, nullptr, w + off,
            false, false, 0, h->stream, false, nullptr, nullptr, false, false, 0, &pctx1);
      }
      if (!sink.io_ok) break;
      glimmer_photon::GlimmerPhotonRuntime::launch_pool_buffers(
          d_hbar_tmp, d_coarse_tmp, C, M_c, h->stream);
      const cudaError_t ce_coarse = cudaMemcpyAsync(
          h->d_h, d_coarse_tmp, coarse_b, cudaMemcpyDeviceToDevice, h->stream);
      if (ce_coarse != cudaSuccess) {
        std::fprintf(stderr,
            "[glimmer:8086] PHOTON calib Pass B coarse cudaMemcpyAsync failed: %s\n",
            cudaGetErrorString(ce_coarse));
        sink.cuda_failed = true;
        sink.io_ok = false;
        break;
      }
      glimmer_photon::GlimmerPhotonPassCtx pctx2{};
      pctx2.mode = 2;
      pctx2.win_base_pos = w;
      pctx2.win_tokens = win_tokens;
      pctx2.compress_factor = C;
      pctx2.k_early_layers = k_early;
      pctx2.swa_pos0 = c_pos;
      pctx2.glob_pos0 = c_pos;
      pctx2.use_skip_kv_write = false;
      pctx2.d_k_tmp = d_k_tmp;
      pctx2.d_v_tmp = d_v_tmp;
      pctx2.k_tmp_cap = tap_cap;
      pctx2.teacher_hook = &hook_b;
      h->enqueue_base_layers(
          0, nullptr, true, M_c, nullptr, c_pos,
          false, false, 0, h->stream, false, nullptr, nullptr, false, false, 0, &pctx2);
      h->slot_seq_len[0] = c_pos + M_c;
    }
  }

  const cudaError_t ce_fin = cudaStreamSynchronize(h->stream);
  if (ce_fin != cudaSuccess) {
    std::fprintf(stderr,
        "[glimmer:8086] PHOTON calib final cudaStreamSynchronize failed: %s\n",
        cudaGetErrorString(ce_fin));
    sink.cuda_failed = true;
    sink.io_ok = false;
  }
  (void)glimmer_slot_reset(h, 0);
  free_gpu();

  bool meta_ok = false;
  if (sink.io_ok) {
    bool created_meta_tmp = false;
    const char* kMetaTmp = ".meta.json.tmp";
    const int fd_meta = open_hardened_file(kMetaTmp, 0, &created_meta_tmp);
    if (fd_meta >= 0) {
      char meta_buf[512];
      const int ml = std::snprintf(
          meta_buf, sizeof(meta_buf),
          "{\"format\":\"ghf1_taps_v1\",\"dtype\":\"%s\",\"n_tokens\":%d,\"n_coarse\":%d,"
          "\"compress_factor\":%d,\"win_tokens\":%d,\"k_early_layers\":%d,"
          "\"hidden_size\":%d,\"num_global_layers\":%d,\"kv_dim\":%d}\n",
          out_f16 ? "fp16" : "bf16", n_eff, n_coarse, C, win_tokens, k_early,
          glimmer_engine::kHidden, glimmer_photon::kPhotonGlobalLayers, glimmer_photon::kPhotonKvDim);
      bool wrote = false;
      if (ml > 0 && static_cast<size_t>(ml) < sizeof(meta_buf)) {
        int meta_errno = 0;
        wrote = pwrite_all(fd_meta, meta_buf, static_cast<size_t>(ml), 0, &meta_errno);
        if (!wrote) {
          std::fprintf(stderr, "[glimmer:8086] PHOTON calib meta.json pwrite failed: %s (errno=%d)\n",
                       std::strerror(meta_errno), meta_errno);
        } else if (::fsync(fd_meta) != 0) {
          wrote = false;
          std::fprintf(stderr, "[glimmer:8086] PHOTON calib meta.json fsync failed: %s (errno=%d)\n",
                       std::strerror(errno), errno);
        }
      }
      const int close_rc = ::close(fd_meta);
      if (wrote && close_rc == 0) {
        if (::renameat(dir_fd, kMetaTmp, dir_fd, "meta.json") == 0) {
          meta_ok = true;
        } else {
          std::fprintf(stderr, "[glimmer:8086] PHOTON calib meta.json renameat failed: %s (errno=%d)\n",
                       std::strerror(errno), errno);
        }
      }
      if (!meta_ok && created_meta_tmp) {
        (void)::unlinkat(dir_fd, kMetaTmp, 0);
      }
    }
  }
  const bool all_ok = sink.io_ok && meta_ok;
  close_all(!all_ok);
  if (!all_ok) return sink.cuda_failed ? GLIMMER_W8_ERR_CUDA : GLIMMER_W8_ERR_IO;
  std::fprintf(stderr,
      "[glimmer:8086] PHOTON taps captured to %s: n_tokens=%d n_coarse=%d C=%d win=%d K_early=%d dtype=%s\n",
      out_dir, n_eff, n_coarse, C, win_tokens, k_early, out_f16 ? "fp16" : "bf16");
  return n_eff;
#endif
}

GLIMMER_API int32_t glimmer_wave12_prefill_orb2_bf16(
    void* h_raw,
    int32_t slot_id,
    const int32_t* tokens,
    int32_t n_tokens,
    const uint8_t* wire_hdr_80b,
    const uint16_t* payload_bf16,
    size_t payload_bytes,
    const GlimmerWave12Orb2SpliceConfig* cfg,
    float* out_logits_or_null) {
  using namespace glimmer_engine;
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !tokens || n_tokens <= 0 || !wire_hdr_80b || !payload_bf16 ||
      payload_bytes == 0 || !cfg || cfg->reserved0 != 0 ||
      slot_id < 0 || slot_id >= h->max_slots) {
    return GLIMMER_W8_ERR_INVALID;
  }
  if (h->sleep_level > 0) return GLIMMER_ERR_STATE;
  // HARD DUAL-PORT FIREWALL: :8086 Superluminal non-TP ONLY!
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  // Fail-closed tier-commit-hash check against active :8086 handle state.
  if (h->kv_tier_commit_hash == 0ULL ||
      cfg->expected_tier_commit_hash != h->kv_tier_commit_hash) {
    return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_LOSSLESS_FORBIDDEN);
  }

  // 1. Decode & CRC32-verify the 80-byte Orb2FrameHeader + full record CRC32 + SHA-256 BEFORE any GPU work.
  glimmer_orb2::Orb2SpliceDescriptor desc{};
  glimmer_orb2::Orb2SpliceStatus st = glimmer_orb2::orb2_decode_wire_frame_header(
      wire_hdr_80b,
      cfg->tier_magic,
      static_cast<uint32_t>(slot_id),
      h->kv_tier_commit_hash,
      &desc);
  if (st != glimmer_orb2::ORB2_SPLICE_OK) return static_cast<int32_t>(st);

  if (desc.payload_bytes != static_cast<uint64_t>(payload_bytes) ||
      payload_bytes > glimmer_orb2::kOrb2MaxBlobBytes) {
    return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_SIZE_MISMATCH);
  }
  const auto* payload_u8 = reinterpret_cast<const uint8_t*>(payload_bf16);
  uint32_t crc = glimmer_orb2::orb2_crc32_ieee_update(
      0xFFFFFFFFu, wire_hdr_80b, glimmer_orb2::kOrb2FrameHeaderBytes);
  crc = glimmer_orb2::orb2_crc32_ieee_update(crc, payload_u8, payload_bytes);
  if ((~crc) != cfg->stored_rec_crc32) {
    return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_CORRUPT_HEADER);
  }
  if (glimmer_orb2::orb2_sha256_lo64(payload_u8, payload_bytes) != desc.content_sha256_lo) {
    return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_CORRUPT_HEADER);
  }

  // 2. Full NEUTRPRV v2 / encoder-hash / patch-grid / system_prefix_end / placeholder validation.
  glimmer_orb2::Orb2SpliceTarget full_tgt{};
  full_tgt.expected_tier_commit_hash = h->kv_tier_commit_hash;
  full_tgt.active_vit_hash           = cfg->active_vit_hash;
  full_tgt.expected_slot_id          = static_cast<uint32_t>(slot_id);
  full_tgt.dst_total_tokens          = n_tokens;
  full_tgt.hidden_dim                = kHidden;
  full_tgt.system_prefix_end         = cfg->system_prefix_end;
  full_tgt.dst_start_tok             = cfg->dst_start_tok;
  full_tgt.dst_token_ids_opt         = (cfg->expected_placeholder_tok > 0) ? tokens : nullptr;
  full_tgt.expected_media_token_id   = (cfg->expected_placeholder_tok > 0) ? cfg->expected_placeholder_tok : -1;
  st = glimmer_orb2::orb2_validate_splice_request(desc, full_tgt, payload_bytes);
  if (st != glimmer_orb2::ORB2_SPLICE_OK) return static_cast<int32_t>(st);

  // Reject any BF16 NaN/Inf element BEFORE allocating or uploading to GPU.
  const size_t n_bf16 = payload_bytes / sizeof(uint16_t);
  for (size_t i = 0u; i < n_bf16; ++i) {
    const uint16_t val_u16 = glimmer_orb2::orb2_read_le16(payload_u8 + i * sizeof(uint16_t));
    if ((val_u16 & 0x7F80u) == 0x7F80u) {
      return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_CORRUPT_HEADER);
    }
  }

  const int32_t n_media = static_cast<int32_t>(desc.n_media_tokens);
  if (n_media <= 0 || n_media > h->prefill_chunk_cap) {
    return static_cast<int32_t>(glimmer_orb2::ORB2_SPLICE_OUT_OF_BOUNDS);
  }

  // 3. Slot capacity checks (overflow-safe int64_t bounds check).
  if (slot_id == 0) h->flush_pending_ar_taps_slot0();
  const int32_t start_pos = h->slot_seq_len[slot_id];
  const int64_t end_pos64 = static_cast<int64_t>(start_pos) + static_cast<int64_t>(n_tokens);
  if (start_pos < 0 || end_pos64 > static_cast<int64_t>(h->max_ctx)) return GLIMMER_ERR_STATE;
  const int32_t end_pos   = static_cast<int32_t>(end_pos64);
  if (h->wave8_pda_is_dead_or_desynced(slot_id)) return GLIMMER_ERR_STATE;
  if (!h->ensure_kv_cap_for_mode(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
  if (h->is_qsa4m_mode() && h->qsa4m.ready) {
    if (!h->qsa4m.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
  } else if (h->is_superluminal_tier() && h->kv_mode == GLIMMER_KV_QSA && h->qsa_cache.ready) {
    if (!h->qsa_cache.ensure_slot_capacity(slot_id, end_pos, h->stream)) return GLIMMER_ERR_OOM;
  }

  __nv_bfloat16* d_orb2_src = nullptr;
  if (cudaMalloc(&d_orb2_src, payload_bytes) != cudaSuccess) return GLIMMER_ERR_OOM;
  if (cudaMemcpyAsync(d_orb2_src, payload_bf16, payload_bytes,
                      cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
    (void)cudaStreamSynchronize(h->stream);
    cudaFree(d_orb2_src);
    return GLIMMER_ERR_CUDA;
  }

  const int32_t media_start   = cfg->dst_start_tok;
  const int32_t media_end     = media_start + n_media;
  const int32_t df2_win_start = std::max<int32_t>(0, end_pos - GLIMMER_DFLASH_SLIDING_WINDOW);
  const auto lmv              = h->lm_weight_view();
  const bool dynctx_on        = h->is_superluminal_tier() && h->dynctx.active;
  const auto t0               = GlimmerHandle::Clock::now();

  int32_t pos = start_pos, done = 0;
  while (done < n_tokens) {
    int32_t chunk = std::min<int32_t>(h->prefill_chunk_cap, n_tokens - done);
    // Whole-frame patch-grid alignment: never split [media_start, media_end) across two chunks.
    if (done < media_start && done + chunk > media_start && done + chunk < media_end) {
      chunk = media_start - done;
    }
    const bool is_last_chunk    = (done + chunk == n_tokens);
    const bool chunk_needs_taps = h->has_dflash && (pos + chunk > df2_win_start);
    const int32_t skip          = chunk_needs_taps ? std::max<int32_t>(0, df2_win_start - pos) : 0;
    const int32_t cnt           = chunk_needs_taps ? (chunk - skip) : 0;

    if (cudaMemcpyAsync(h->d_tok_ids, tokens + done,
                        static_cast<size_t>(chunk) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, h->stream) != cudaSuccess) {
      (void)cudaStreamSynchronize(h->stream);
      cudaFree(d_orb2_src);
      return GLIMMER_ERR_CUDA;
    }
    glimmer_tc::embed_gather_nvfp4(
        h->embed_tokens, h->d_tok_ids, chunk, nullptr, h->d_h,
        h->cfg.rms_norm_eps, h->stream);

    // Real GPU ORB2 splice directly into h->d_h via zero-spill k_glimmer_orb2_splice_bf16!
    if (done <= media_start && done + chunk >= media_end) {
      glimmer_orb2::Orb2SpliceTarget chunk_tgt = full_tgt;
      chunk_tgt.dst_start_tok     = media_start - done;
      chunk_tgt.system_prefix_end = (cfg->system_prefix_end > done) ? (cfg->system_prefix_end - done) : 0;
      chunk_tgt.dst_total_tokens  = chunk;
      chunk_tgt.dst_token_ids_opt = nullptr;  // already verified across full prompt above
      uint8_t* d_chunk_prov = nullptr;
      if (h->full_prov_bias.enabled &&
          h->full_prov_bias.d_kv_prov != nullptr &&
          slot_id < h->full_prov_bias.max_slots &&
          end_pos <= h->full_prov_bias.max_ctx) {
        d_chunk_prov = h->full_prov_bias.d_kv_prov +
                       static_cast<size_t>(slot_id) * static_cast<size_t>(h->full_prov_bias.max_ctx) +
                       static_cast<size_t>(pos);
      }
      const auto sres = glimmer_orb2::orb2_validate_and_splice_bf16_device(
          h->d_h, d_chunk_prov, d_orb2_src, payload_bytes, desc, chunk_tgt, h->stream);
      if (sres.status != glimmer_orb2::ORB2_SPLICE_OK) {
        (void)cudaStreamSynchronize(h->stream);
        cudaFree(d_orb2_src);
        return static_cast<int32_t>(sres.status);
      }
    }

    if (h->is_kivi2_mode()) h->kivi2_rt.last_commit_ok = true;
    h->enqueue_base_layers(
        slot_id, h->d_tok_ids, /*embeds_already_in_dh=*/true, chunk,
        nullptr, pos, chunk_needs_taps, false, 0, h->stream,
        false, nullptr, nullptr, false, false, skip);
    if (h->is_kivi2_mode() && !h->kivi2_rt.last_commit_ok) {
      (void)cudaStreamSynchronize(h->stream);
      cudaFree(d_orb2_src);
      return GLIMMER_ERR_OOM;
    }

    if (chunk_needs_taps && cnt > 0) {
      const float* taps_base = h->d_df2_taps;
      if (cnt > 64 && cnt <= h->dflash.max_m_scratch) {
        for (int32_t off = 0; off < cnt; off += 64) {
          const int32_t sub = std::min<int32_t>(64, cnt - off);
          h->dflash.enqueue_inject_context_kv(
              slot_id, taps_base + static_cast<size_t>(off) * kDFlashTaps * kHidden,
              sub, nullptr, pos + skip + off,
              h->df2_is_neutr, h->df2_spline_tbl, h->stream);
        }
      } else {
        h->dflash.enqueue_inject_context_kv(
            slot_id, taps_base, cnt, nullptr, pos + skip,
            h->df2_is_neutr, h->df2_spline_tbl, h->stream);
      }
    }
    if (h->sam_ready && h->use_sam) {
      if (!h->sam_pool.enqueue_ingest_async(slot_id, h->d_tok_ids, chunk, h->stream)) {
        h->sam_pool.enqueue_ingest(slot_id, h->d_tok_ids, chunk, h->stream);
      }
    }
    if (h->lm0kl_frspec_ready && h->d_tok_ids != nullptr && chunk > 0) {
      (void)h->lm0kl_frspec.update_dynamic_prompt_tokens(
          glimmer_lmhead_0kl::LmWeightView::from_nvfp4_matrix(h->lm_head),
          h->d_tok_ids, chunk, h->stream, /*reset_existing=*/(slot_id == 0 && pos == 0));
    }
    if (dynctx_on) {
      h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_tok_ids, chunk, h->stream);
    }
    if (is_last_chunk) {
      if (h->slot_needs_wave8_penalties(slot_id)) {
        h->wave8_update_penalty_history(slot_id, tokens, n_tokens);
      }
      const __nv_bfloat16* last_h =
          h->d_x_norm + static_cast<int64_t>(chunk - 1) * kHidden;
      if (h->d_slot_last_hidden != nullptr) {
        cudaMemcpyAsync(
            h->d_slot_last_hidden + static_cast<size_t>(slot_id) * kHidden,
            last_h,
            static_cast<size_t>(kHidden) * sizeof(__nv_bfloat16),
            cudaMemcpyDeviceToDevice, h->stream);
      }
      h->enqueue_lm_head(last_h, 1, slot_id,
                         /*materialize_logits=*/(out_logits_or_null != nullptr),
                         /*need_argmax=*/true, h->stream, nullptr, nullptr,
                         /*allow_hyperdrive_shortlist=*/(out_logits_or_null == nullptr));
    }
    pos  += chunk;
    done += chunk;
  }

  if (h->has_dflash) h->dflash.rollback_kv(slot_id, pos, h->stream);
  if (h->is_nope_kv_mode()) {
    h->sync_nope_slot_from_kv(slot_id, pos, h->stream);
  }
  const bool ingested_first_emitted = (h->sam_ready && h->use_sam && out_logits_or_null == nullptr);
  if (ingested_first_emitted) {
    h->sam_pool.enqueue_ingest(slot_id, h->d_argmax_ids, 1, h->stream);
  } else if (h->sam_ready && h->use_sam) {
    h->sam_pool.wait_async_ingest(slot_id, h->stream);
  }
  if (dynctx_on && out_logits_or_null == nullptr) {
    h->dynctx.ingest_and_pack_gpu(lmv, slot_id, h->d_argmax_ids, 1, h->stream, 64);
  }

  GlimmerWave8TopLogprobsResult h_pf_lp{};
  const bool w8_pf_lp = h->slot_needs_wave8_logprobs(slot_id);
  if (w8_pf_lp) {
    h->enqueue_wave8_extract_top_logprobs_single(slot_id, h->d_logits, h->d_argmax_ids, 1.0f, h->stream, &h_pf_lp);
  }

  int32_t next_tok = -1;
  const cudaError_t ce_tok = cudaMemcpyAsync(
      &next_tok, h->d_argmax_ids, sizeof(int32_t), cudaMemcpyDeviceToHost, h->stream);
  cudaError_t ce_logits = cudaSuccess;
  if (ce_tok == cudaSuccess && out_logits_or_null != nullptr) {
    ce_logits = cudaMemcpyAsync(
        out_logits_or_null, h->d_logits,
        static_cast<size_t>(h->cfg.vocab_size) * sizeof(float),
        cudaMemcpyDeviceToHost, h->stream);
  }
  const cudaError_t se = cudaStreamSynchronize(h->stream);
  cudaFree(d_orb2_src);
  if (ce_tok != cudaSuccess || ce_logits != cudaSuccess || se != cudaSuccess) {
    return GLIMMER_ERR_CUDA;
  }
  if (next_tok < 0 || next_tok >= h->cfg.vocab_size) return GLIMMER_ERR_STATE;

  if (w8_pf_lp) {
    h->wave8_push_top_logprob_host(slot_id, h_pf_lp);
  }
  if (h->slot_needs_wave8_warp_pda(slot_id) && !h->wave8_advance_pda_after_emit(slot_id, next_tok)) {
    return GLIMMER_ERR_STATE;
  }

  h->slot_seq_len[slot_id] = pos;
  h->slot_sam_len[slot_id] = ingested_first_emitted ? (pos + 1) : pos;
  {
    const bool orb_has_hid = (h->d_slot_last_hidden != nullptr);
    const bool orb_unconstrained_greedy =
        (out_logits_or_null == nullptr) &&
        (h->d_logit_mask[slot_id] == nullptr) &&
        !h->slot_needs_wave8_penalties(slot_id) &&
        !h->slot_needs_wave8_warp_pda(slot_id);
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_valid.size()) {
      h->slot_last_hidden_valid[static_cast<size_t>(slot_id)] = orb_has_hid ? 1u : 0u;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_hidden_seq_len.size()) {
      h->slot_last_hidden_seq_len[static_cast<size_t>(slot_id)] = orb_has_hid ? pos : 0;
    }
    if (static_cast<size_t>(slot_id) < h->slot_last_argmax_tok.size()) {
      h->slot_last_argmax_tok[static_cast<size_t>(slot_id)] =
          (orb_has_hid && orb_unconstrained_greedy) ? next_tok : -1;
    }
  }
  h->record_slot_tokens(slot_id, tokens, n_tokens);
  const auto t1 = GlimmerHandle::Clock::now();
  h->prefill_ms_total     += std::chrono::duration<double, std::milli>(t1 - t0).count();
  h->prefill_tokens_total += static_cast<uint64_t>(n_tokens);
  return next_tok;
}

GLIMMER_API int32_t glimmer_selective_kv_configure(
    void* h_raw, const GlimmerSelectiveKvConfig* cfg) {
  auto* h = static_cast<GlimmerHandle*>(h_raw);
  if (!h || !cfg) return GLIMMER_W8_ERR_INVALID;
  // Fail-closed dual-port firewall: strictly denied on :8085 Lossless or multi-GPU TP.
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || h->is_tp()) {
    return GLIMMER_W8_ERR_SUPER_DENIED;
  }
  neutr_selective_kv::SelectiveKvParams params{};
  params.tier_magic       = cfg->tier_magic;
  params.flags            = cfg->flags;
  params.tier_commit_hash = cfg->tier_commit_hash;
  params.kl_budget        = cfg->kl_budget;
  params.block_size       = cfg->block_size;
  params.top_p_blocks     = cfg->top_p_blocks;
  params.eta_summary      = cfg->eta_summary;
  const int32_t rc = neutr_selective_kv::authorize_selective_kv(
      h->hyperdrive_mode, neutr_selective_kv::kPortSuperluminal8086, params);
  if (rc != neutr_selective_kv::kStatusOk) {
    return rc;
  }
  if (h->stream) (void)cudaStreamSynchronize(h->stream);
  if (!h->selkv_rt.init(h->max_slots, params, h->kv.cfg.device_id)) {
    h->selective_kv_active = false;
    return GLIMMER_W8_ERR_CUDA;
  }
  for (int32_t sid = 0; sid < h->max_slots; ++sid) {
    if (h->slot_seq_len[sid] > 0) {
      if (!h->selkv_rt.rebuild_slot(h->kv, sid, h->slot_seq_len[sid], h->stream)) {
        h->selkv_rt.destroy();
        h->selective_kv_active = false;
        return GLIMMER_W8_ERR_CUDA;
      }
    }
  }
  if (h->stream) (void)cudaStreamSynchronize(h->stream);
  h->selective_kv_cfg    = params;
  h->selective_kv_active = true;
  h->invalidate_graphs();
  return GLIMMER_W8_OK;
}

GLIMMER_API int32_t glimmer_selective_kv_get_telemetry(
    const void* h_raw, GlimmerSelectiveKvTelemetry* out) {
  const auto* h = static_cast<const GlimmerHandle*>(h_raw);
  if (!h || !out) return GLIMMER_W8_ERR_INVALID;
  std::memset(out, 0, sizeof(*out));
  if (h->hyperdrive_mode < GLIMMER_HYPERDRIVE_TURBO || !h->selective_kv_active || !h->selkv_rt.ready) {
    return GLIMMER_W8_OK;
  }
  out->active       = 1;
  out->block_size   = h->selective_kv_cfg.block_size;
  out->top_p_blocks = h->selective_kv_cfg.top_p_blocks;
  out->eta_summary  = h->selective_kv_cfg.eta_summary;
  out->kl_budget    = static_cast<double>(h->selective_kv_cfg.kl_budget);
  h->selkv_rt.read_telemetry(out);
  return GLIMMER_W8_OK;
}

#endif  // !STRATA_ENABLE_SUPERLUMINAL_ENABLED

}  // extern "C"
