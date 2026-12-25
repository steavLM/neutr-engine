// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_photon_kernels.cuh — Opt-In Post-L2 PHOTON v5 (HFP4/HFP5, C=4 & C=8)
//   Prefill Compression + Native NVFP4-KV Skip-KV Writer + Tri-Criterion
//   Selection (Score-Weighted QSA + FP16-TC k-NN Novelty + L2 Anomaly Spike)
//   + Batched Stage-3b Exact Span Refresh + Decode-Time LazyPHOTON
//   + Sub-Window (1,008-tok) Pinned Adaptive-R & Dynamic C=8/C=4/C=1 Routing
//   + Enntity Stage-2 Distillation Teacher Extractor (with Q/idxQ Probes)
//   for NeuTR Strata (Qwen3.8 / Qwen4-35B-A3B).
//
// Strictly opt-in (`--photon <path.hfp>` / `NEUTR_PHOTON`). When unloaded,
// zero VRAM is allocated and the default 0.0 KL exact prefill path is untouched.
// =============================================================================
#pragma once

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata {

static constexpr int32_t kPhotonMaxGdnLayers = 32;
static constexpr int32_t kPhotonMaxQsaLayers = 16;
static constexpr int32_t kPhotonMaxWinToks   = 8160;  // 170 * 48 = 1020 * 8 = 2040 * 4
static constexpr int32_t kPhotonSubWinToks   = 1008;  // 21 * 48 = 126 * 8 = 252 * 4 (sub-window Adaptive-R)
static constexpr int32_t kPhotonMaxSubWins   = 16;    // >= ceil(8160 / 1008) = 9
static constexpr int32_t kPhotonMaxSigTiles  = 32768; // up to 1.57M compressed toks (32 MiB FP16 sigs)
static constexpr int32_t kPhotonLazyMaxSlots = 4;     // concurrent decode-time LazyPHOTON slots

struct PhotonHeader {
  char     magic[4];         // "HFP4" (v1) or "HFP5" (v2)
  uint32_t version;          // 1 or 2
  uint32_t hidden_size;      // 2048
  uint32_t num_streams;      // 4
  uint32_t compress_factor;  // 4 or 8
  uint32_t chunk_gate_dim;   // 256
  uint32_t chunk_refine_dim; // 512
  uint32_t skip_hidden_dim;  // 1024 or 1536
  uint32_t skip_out_dim;     // 1152 (512 dK | 512 dV | 128 dIdxK)
  uint32_t num_gdn_layers;   // 30
  uint32_t num_qsa_layers;   // 10
};

struct PhotonGdnLayerGate {
  float* decay_mult = nullptr; // [32]
  float* beta_bias  = nullptr; // [32]
  float* v_scale    = nullptr; // [32]
  float* c_eff      = nullptr; // [32]
};

struct PhotonQsaSkipLayer {
  float* norm_w       = nullptr; // [2048] (HFP4) or [C, 2048] (HFP5)
  __half* w1          = nullptr; // [skip_hidden, 2048] FP16
  __half* w2          = nullptr; // [1152, skip_hidden] FP16
  float* conv_w       = nullptr; // [4, 2048] FP32 (HFP5)
  float* diff_w       = nullptr; // [2048] FP32 (HFP5)
  float* pos_bias     = nullptr; // [C, 2048] FP32 (HFP5)
  float* coarse_alpha = nullptr; // [C, 3] FP32 (HFP5)
  int32_t skip_hidden = 1024;
  bool is_v3          = false;
};

struct PhotonTeacherHook {
  int32_t compress_factor = 8;
  int32_t n_toks          = 0;
  int32_t M_c             = 0;
  int32_t n_q_probes      = 0; // v2 Stage-2 Q/idxQ probe count (e.g. 64; 0 disables probe capture)
  bool    is_coarse_pass  = false;

  // Per-call temporary GPU staging buffers (freed on return -> 0 persistent VRAM)
  __half* d_hbar2_tmp     = nullptr; // [n_toks, 2048] FP16
  float*  d_coarse_tmp    = nullptr; // [M_c, 4, 2048] FP32
  __half* d_cap_f16       = nullptr; // [max(n_toks * 512, M_c * 8192, n_q_probes * 4096, 32 * 128 * 128)] FP16
  float*  d_cap_ba_f32    = nullptr; // [M_c, 64] FP32

  // Nullable host output targets
  uint16_t* h_qsa_k_ex_f16    = nullptr;
  uint16_t* h_qsa_v_ex_f16    = nullptr;
  uint16_t* h_qsa_idxk_ex_f16 = nullptr;
  uint16_t* h_qsa_kc_f16      = nullptr;
  uint16_t* h_qsa_vc_f16      = nullptr;
  uint16_t* h_qsa_idxkc_f16   = nullptr;
  uint16_t* h_gdn_qkv_c_f16   = nullptr;
  float*    h_gdn_ba_c_f32    = nullptr;
  // v2 Stage-2 exact post-RoPE query probes at the 10 QSA layers (nullable)
  uint16_t* h_qsa_q_ex_f16    = nullptr; // [10, n_q_probes, 16, 256] FP16
  uint16_t* h_qsa_idxq_ex_f16 = nullptr; // [10, n_q_probes, 4, 128] FP16
};

struct PhotonPassCtx {
  // mode:
  //   0 = off (or teacher Pass A exact when teacher_hook != nullptr)
  //   1 = Stage 1: exact L0..L2 only (leaves d_res_hc [M, 4, 2048] FP32, skips lm_head)
  //   2 = Stage 2: coarse L3..L39 on M_c = win/C chunks (skips tok_embd & lm_head; GDN jump gates + Skip-KV + coarse QSA)
  //   3 = Stage 3a: exact L0..L39 probe pass (accumulates score-weighted QSA block scores into d_blk_excess)
  //   4 = Stage 3b / Decode-Lazy: batched ragged exact span refresh (read-only Stage-0 GDN anchor, zero conv/PLE, no state WB)
  int32_t mode            = 0;
  int32_t slot_id         = 0;
  int32_t win_base_pos    = 0;     // exact token start pos of current C-chunk window (multiple of 8)
  int32_t win_tokens      = 0;     // C * M_c
  int32_t compress_factor = 8;     // 4 or 8
  const __half* d_hbar2   = nullptr; // [win_tokens, 2048] FP16
  float* d_blk_excess     = nullptr; // [max_blks] FP32 (mode==3)
  int32_t probe_blk_lo    = 0;
  int32_t probe_blk_hi    = 0;
  const __half* d_gdn_anchor = nullptr; // [n_gdn, 32, 128, 128] FP16 (mode==4)
  PhotonTeacherHook* teacher_hook = nullptr;
};

struct PhotonLazySlot {
  bool active              = false;
  int32_t comp_start       = 0;
  int32_t comp_end         = 0;
  int32_t prompt_start_pos = 0;
  int32_t decode_steps     = 0;
  int32_t triggers_used    = 0;
  std::vector<int32_t> prompt_toks;
  std::vector<uint8_t> h_exact_mask; // [comp_start>>2 .. comp_end>>2) indexed from 0
  std::vector<__half>  h_gdn_anchor; // host backup of Stage-0 GDN anchor for multi-slot safety

  void clear() {
    active = false;
    comp_start = 0;
    comp_end = 0;
    prompt_start_pos = 0;
    decode_steps = 0;
    triggers_used = 0;
    prompt_toks.clear();
    h_exact_mask.clear();
    h_gdn_anchor.clear();
  }
};

struct PhotonWeightSet {
  bool loaded = false;
  bool chunker_fast_rmspool = false;
  size_t weight_bytes = 0;
  PhotonHeader hdr{};

  // 1. Post-L2 Chunker weights
  float*  collapse_w      = nullptr;
  float*  gate_norm_w     = nullptr;
  __half* gate_w1         = nullptr;
  __half* gate_w2         = nullptr;
  float*  gate_pos_bias   = nullptr;
  float*  refine_norm_w[4] = {};
  __half* refine_down[4]   = {};
  __half* refine_up[4]     = {};

  // 2. GDN jump-step gates & QSA Skip-KV MLPs
  PhotonGdnLayerGate gdn_gates[kPhotonMaxGdnLayers]{};
  PhotonQsaSkipLayer qsa_skip[kPhotonMaxQsaLayers]{};

  std::vector<void*> allocs;

  void* alloc_w(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) return nullptr;
    allocs.push_back(p);
    weight_bytes += bytes;
    return p;
  }

  void destroy() {
    for (void* p : allocs) {
      if (p) cudaFree(p);
    }
    allocs.clear();
    loaded = false;
    chunker_fast_rmspool = false;
    weight_bytes = 0;
    hdr = PhotonHeader{};
    collapse_w = nullptr; gate_norm_w = nullptr; gate_w1 = nullptr; gate_w2 = nullptr; gate_pos_bias = nullptr;
    for (int s = 0; s < 4; ++s) { refine_norm_w[s] = nullptr; refine_down[s] = nullptr; refine_up[s] = nullptr; }
    for (int32_t l = 0; l < kPhotonMaxGdnLayers; ++l) gdn_gates[l] = PhotonGdnLayerGate{};
    for (int32_t q = 0; q < kPhotonMaxQsaLayers; ++q) qsa_skip[q] = PhotonQsaSkipLayer{};
  }

  bool load_from_file(const char* hfp_path, bool require_c4, cudaStream_t stream) {
    destroy();
    if (!hfp_path || !hfp_path[0]) return false;
    std::ifstream f(hfp_path, std::ios::binary);
    if (!f) {
      fprintf(stderr, "[STRATA-PHOTON] Cannot open adapter: %s\n", hfp_path);
      return false;
    }
    f.read(reinterpret_cast<char*>(&hdr), sizeof(PhotonHeader));
    const bool is_hfp4 = (std::memcmp(hdr.magic, "HFP4", 4) == 0 && hdr.version == 1);
    const bool is_hfp5 = (std::memcmp(hdr.magic, "HFP5", 4) == 0 && hdr.version == 2);
    if (!f || (!is_hfp4 && !is_hfp5)) {
      fprintf(stderr, "[STRATA-PHOTON] Invalid .hfp header in %s\n", hfp_path);
      return false;
    }
    if (hdr.hidden_size != 2048 || hdr.num_streams != 4 ||
        (hdr.compress_factor != 4 && hdr.compress_factor != 8) ||
        (require_c4 && hdr.compress_factor != 4) ||
        hdr.skip_out_dim != 1152 || hdr.num_gdn_layers > kPhotonMaxGdnLayers ||
        hdr.num_qsa_layers > kPhotonMaxQsaLayers) {
      fprintf(stderr, "[STRATA-PHOTON] Unsupported geometry H=%u S=%u C=%u (require_c4=%d) SO=%u ngdn=%u nqsa=%u\n",
              hdr.hidden_size, hdr.num_streams, hdr.compress_factor, require_c4 ? 1 : 0, hdr.skip_out_dim,
              hdr.num_gdn_layers, hdr.num_qsa_layers);
      return false;
    }

    std::vector<uint8_t> tmp;
    bool any_nz_chunker = false;
    auto read_gpu = [&](size_t bytes, bool check_nz = false) -> void* {
      tmp.resize(bytes);
      f.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(bytes));
      if (!f) return nullptr;
      if (check_nz && !any_nz_chunker) {
        for (size_t i = 0; i < bytes; ++i) {
          if (tmp[i] != 0) { any_nz_chunker = true; break; }
        }
      }
      void* d = alloc_w(bytes);
      if (!d) return nullptr;
      if (cudaMemcpyAsync(d, tmp.data(), bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return nullptr;
      return d;
    };
    auto load_f32 = [&](size_t n) -> float* { return static_cast<float*>(read_gpu(n * sizeof(float), false)); };
    auto load_f16 = [&](size_t n, bool check_nz = false) -> __half* { return static_cast<__half*>(read_gpu(n * sizeof(__half), check_nz)); };
    auto alloc_const_f32 = [&](const std::vector<float>& vals) -> float* {
      void* d = alloc_w(vals.size() * sizeof(float));
      if (!d) return nullptr;
      if (cudaMemcpyAsync(d, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) return nullptr;
      return static_cast<float*>(d);
    };

    const size_t H  = hdr.hidden_size;
    const size_t S  = hdr.num_streams;
    const size_t C  = hdr.compress_factor;
    const size_t GD = hdr.chunk_gate_dim;
    const size_t RD = hdr.chunk_refine_dim;
    const size_t SH = hdr.skip_hidden_dim;
    const size_t SO = hdr.skip_out_dim;

    // 1. Post-L2 Chunker
    collapse_w    = load_f32(S);
    gate_norm_w   = load_f32(H);
    gate_w1       = load_f16(GD * H, true);
    gate_w2       = load_f16(S * GD, true);
    gate_pos_bias = load_f32(S * C);
    for (int s = 0; s < 4; ++s) {
      refine_norm_w[s] = load_f32(H);
      refine_down[s]   = load_f16(RD * H, true);
      refine_up[s]     = load_f16(H * RD, true);
    }
    if (!collapse_w || !gate_norm_w || !gate_w1 || !gate_w2 || !gate_pos_bias) {
      destroy();
      return false;
    }
    chunker_fast_rmspool = !any_nz_chunker;

    // 2. GDN Coarse Jump-Step Gates
    const std::vector<float> def_ceff_1(32, 1.0f);
    const std::vector<float> def_ceff_c(32, (C == 4) ? 2.5f : 4.4f);
    for (uint32_t l = 0; l < hdr.num_gdn_layers; ++l) {
      gdn_gates[l].decay_mult = load_f32(32);
      gdn_gates[l].beta_bias  = load_f32(32);
      gdn_gates[l].v_scale    = load_f32(32);
      gdn_gates[l].c_eff      = is_hfp5 ? load_f32(32) : alloc_const_f32((l < 3) ? def_ceff_1 : def_ceff_c);
      if (!gdn_gates[l].decay_mult || !gdn_gates[l].beta_bias || !gdn_gates[l].v_scale || !gdn_gates[l].c_eff) {
        destroy();
        return false;
      }
    }

    // 3. QSA Layer-2 Skip-KV MLPs
    for (uint32_t q = 0; q < hdr.num_qsa_layers; ++q) {
      if (is_hfp5) {
        qsa_skip[q].norm_w       = load_f32(C * H);
        qsa_skip[q].pos_bias     = load_f32(C * H);
        qsa_skip[q].conv_w       = load_f32(4 * H);
        qsa_skip[q].diff_w       = load_f32(H);
        qsa_skip[q].coarse_alpha = load_f32(C * 3);
        qsa_skip[q].w1           = load_f16(SH * H);
        qsa_skip[q].w2           = load_f16(SO * SH);
        qsa_skip[q].skip_hidden  = static_cast<int32_t>(SH);
        qsa_skip[q].is_v3        = true;
      } else {
        qsa_skip[q].norm_w       = load_f32(H);
        qsa_skip[q].w1           = load_f16(SH * H);
        qsa_skip[q].w2           = load_f16(SO * SH);
        qsa_skip[q].skip_hidden  = static_cast<int32_t>(SH);
        qsa_skip[q].is_v3        = false;
      }
      if (!qsa_skip[q].norm_w || !qsa_skip[q].w1 || !qsa_skip[q].w2) {
        destroy();
        return false;
      }
    }
    f.close();
#ifdef __linux__
    {
      int pfd = ::open(hfp_path, O_RDONLY);
      if (pfd >= 0) { (void)posix_fadvise(pfd, 0, 0, POSIX_FADV_DONTNEED); ::close(pfd); }
    }
#endif
    loaded = true;
    return true;
  }
};

struct PhotonAdapter {
  bool loaded = false;
  bool c4_loaded = false;
  bool chunker_fast_rmspool = false;
  int32_t threshold = 8192;
  int32_t lazy_spans = 32;
  int32_t front_anchor = 1024;
  int32_t tail_exact = 1536;
  float   adaptive_r_thresh = 0.0f;
  float   adaptive_r_c4 = 0.0f; // optional C=8 -> C=4 dynamic routing lower R threshold
  int32_t decode_lazy = 1;
  int32_t anchor_owner_slot = -1;
  size_t total_vram_bytes = 0;
  size_t scratch_vram_bytes = 0;
  PhotonHeader hdr{};

  // Primary & optional secondary C=4 weight sets (100% shared scratch VRAM!)
  PhotonWeightSet primary_weights{};
  PhotonWeightSet c4_weights{};

  // Active weight view (points to primary_weights or c4_weights via ScopedWeightSelect)
  float*  collapse_w      = nullptr;
  float*  gate_norm_w     = nullptr;
  __half* gate_w1         = nullptr;
  __half* gate_w2         = nullptr;
  float*  gate_pos_bias   = nullptr;
  float*  refine_norm_w[4] = {};
  __half* refine_down[4]   = {};
  __half* refine_up[4]     = {};
  PhotonGdnLayerGate gdn_gates[kPhotonMaxGdnLayers]{};
  PhotonQsaSkipLayer qsa_skip[kPhotonMaxQsaLayers]{};

  // 3. Reusable PHOTON runtime scratch buffers (allocated once on load, shared by C=8 & C=4)
  __half* d_hbar         = nullptr; // [kPhotonMaxWinToks, 2048] FP16 (~31.9 MiB)
  float*  d_coarse       = nullptr; // [max_mc, 4, 2048] FP32 (32 MiB C=8; grows to 64 MiB if C=4 loaded)
  size_t  d_coarse_cap_mc = 0;
  size_t  d_coarse_bytes  = 0;
  __half* d_skip_xn      = nullptr; // [1024, 2048] FP16 (4 MiB)
  __half* d_skip_mid     = nullptr; // [1024, SH] FP16 (3 MiB)
  int32_t d_skip_mid_cap_sh = 0;
  size_t  d_skip_mid_bytes  = 0;
  float*  d_skip_out     = nullptr; // [1024, 1152] FP32 (4.5 MiB)
  __half* d_gdn_anchor   = nullptr; // [n_gdn, 32, 128, 128] FP16 (30 MiB)
  float*  d_blk_excess   = nullptr; // [max_blks] FP32 (up to 4 MiB)
  int32_t blk_excess_cap = 0;

  // Stage-3b / adaptive-R state snapshot scratch & read-only zero conv buffers (mode == 4)
  __nv_bfloat16* d_snap_gdn_S    = nullptr;
  float*         d_snap_gdn_conv = nullptr;
  float*         d_snap_ple_conv = nullptr;
  __half*        d_snap_qsa_raw  = nullptr;
  float*         d_ple_conv_zero = nullptr; // [ple_c_slot_elems] FP32 read-only zeros (~192 KiB)
  float*         d_gdn_conv_zero = nullptr; // [gdn_c_layer_elems] FP32 read-only zeros (~96 KiB)

  // Sub-window (1,008-tok) pinned Adaptive-R accumulator + lightweight event
  float*         d_win_rmsloss    = nullptr; // alias of d_subwin_rmsloss for backwards compat
  float*         d_subwin_rmsloss = nullptr; // [kPhotonMaxSubWins] device or mapped pinned pointer
  float*         h_subwin_rmsloss = nullptr; // [kPhotonMaxSubWins] host pinned (cudaHostAllocMapped)
  bool           subwin_r_mapped  = false;   // true when GPU writes directly to mapped pinned host memory
  cudaEvent_t    ev_r_ready       = nullptr;

  // Bottom-up post-L2 FP16-TC k-NN structural novelty + L2 anomaly spike scratch
  __half* d_tile_sigs    = nullptr; // [kPhotonMaxSigTiles, 512] FP16 (32 MiB)
  float*  d_sim_mat      = nullptr; // [128, kPhotonMaxSigTiles] FP32 (16 MiB)
  float*  d_tile_nov     = nullptr; // [kPhotonMaxSigTiles] FP32 (128 KiB)
  float*  d_tile_anom    = nullptr; // [kPhotonMaxSigTiles] FP32 (128 KiB)

  // Decode-time LazyPHOTON tracking (up to kPhotonLazyMaxSlots concurrent slots)
  uint8_t*  d_exact_blk_mask   = nullptr; // [kPhotonLazyMaxSlots, blk_excess_cap] (1=exact, 0=compressed)
  uint32_t* d_unexact_blk_hits = nullptr; // [kPhotonLazyMaxSlots, blk_excess_cap]
  PhotonLazySlot lazy_slots[kPhotonLazyMaxSlots]{};

  // Fallback chunker scratch (only when !chunker_fast_rmspool)
  __half* d_chk_hbar_n = nullptr;
  __half* d_chk_gmid   = nullptr;
  float*  d_chk_gout   = nullptr;
  __half* d_chk_rin    = nullptr;
  __half* d_chk_rmid   = nullptr;
  float*  d_chk_rout   = nullptr;

  std::vector<void*> allocs;

  void apply_weight_set(const PhotonWeightSet& ws) {
    hdr = ws.hdr;
    chunker_fast_rmspool = ws.chunker_fast_rmspool;
    collapse_w = ws.collapse_w;
    gate_norm_w = ws.gate_norm_w;
    gate_w1 = ws.gate_w1;
    gate_w2 = ws.gate_w2;
    gate_pos_bias = ws.gate_pos_bias;
    for (int s = 0; s < 4; ++s) {
      refine_norm_w[s] = ws.refine_norm_w[s];
      refine_down[s] = ws.refine_down[s];
      refine_up[s] = ws.refine_up[s];
    }
    for (int32_t l = 0; l < kPhotonMaxGdnLayers; ++l) gdn_gates[l] = ws.gdn_gates[l];
    for (int32_t q = 0; q < kPhotonMaxQsaLayers; ++q) qsa_skip[q] = ws.qsa_skip[q];
  }

  struct ScopedWeightSelect {
    PhotonAdapter& ph;
    bool active_c4 = false;
    explicit ScopedWeightSelect(PhotonAdapter& adapter, bool use_c4) : ph(adapter) {
      if (use_c4 && ph.c4_loaded) {
        ph.apply_weight_set(ph.c4_weights);
        active_c4 = true;
      }
    }
    ~ScopedWeightSelect() {
      if (active_c4) ph.apply_weight_set(ph.primary_weights);
    }
    ScopedWeightSelect(const ScopedWeightSelect&) = delete;
    ScopedWeightSelect& operator=(const ScopedWeightSelect&) = delete;
  };

  void recompute_vram_bytes() {
    total_vram_bytes = primary_weights.weight_bytes + c4_weights.weight_bytes +
                       scratch_vram_bytes + d_coarse_bytes + d_skip_mid_bytes;
  }

  void* alloc_gpu(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 256)) != cudaSuccess) return nullptr;
    allocs.push_back(p);
    scratch_vram_bytes += bytes;
    return p;
  }

  void destroy() {
    primary_weights.destroy();
    c4_weights.destroy();
    if (d_coarse) { cudaFree(d_coarse); d_coarse = nullptr; }
    d_coarse_cap_mc = 0; d_coarse_bytes = 0;
    if (d_skip_mid) { cudaFree(d_skip_mid); d_skip_mid = nullptr; }
    d_skip_mid_cap_sh = 0; d_skip_mid_bytes = 0;
    for (void* p : allocs) {
      if (p) cudaFree(p);
    }
    allocs.clear();
    if (ev_r_ready) { cudaEventDestroy(ev_r_ready); ev_r_ready = nullptr; }
    if (h_subwin_rmsloss) { cudaFreeHost(h_subwin_rmsloss); h_subwin_rmsloss = nullptr; }
    d_subwin_rmsloss = nullptr;
    subwin_r_mapped = false;
    loaded = false;
    c4_loaded = false;
    anchor_owner_slot = -1;
    total_vram_bytes = 0;
    scratch_vram_bytes = 0;
    apply_weight_set(primary_weights);
    d_hbar = nullptr; d_skip_xn = nullptr; d_skip_out = nullptr;
    d_gdn_anchor = nullptr; d_blk_excess = nullptr; blk_excess_cap = 0;
    d_snap_gdn_S = nullptr; d_snap_gdn_conv = nullptr; d_snap_ple_conv = nullptr; d_snap_qsa_raw = nullptr;
    d_ple_conv_zero = nullptr; d_gdn_conv_zero = nullptr; d_win_rmsloss = nullptr;
    d_tile_sigs = nullptr; d_sim_mat = nullptr; d_tile_nov = nullptr; d_tile_anom = nullptr;
    d_exact_blk_mask = nullptr; d_unexact_blk_hits = nullptr;
    d_chk_hbar_n = nullptr; d_chk_gmid = nullptr; d_chk_gout = nullptr;
    d_chk_rin = nullptr; d_chk_rmid = nullptr; d_chk_rout = nullptr;
    for (int32_t s = 0; s < kPhotonLazyMaxSlots; ++s) lazy_slots[s].clear();
  }

  bool load(const char* hfp_path, int32_t max_blks,
            size_t gdn_s_slot_elems, size_t gdn_c_slot_elems, size_t gdn_c_layer_elems,
            size_t ple_c_slot_elems, size_t qsa_raw_slot_elems,
            cudaStream_t stream) {
    destroy();
    if (!primary_weights.load_from_file(hfp_path, /*require_c4=*/false, stream)) {
      destroy();
      return false;
    }
    apply_weight_set(primary_weights);
    const bool is_hfp5 = (std::memcmp(hdr.magic, "HFP5", 4) == 0 && hdr.version == 2);
    const size_t H  = hdr.hidden_size;
    const size_t S  = hdr.num_streams;
    const size_t C  = hdr.compress_factor;
    const size_t GD = hdr.chunk_gate_dim;
    const size_t RD = hdr.chunk_refine_dim;
    const size_t SH = hdr.skip_hidden_dim;
    const size_t SO = hdr.skip_out_dim;

    // 4. Reusable PHOTON v5 scratch, Stage-3b snapshot/zero, k-NN novelty, L2 anomaly & decode-lazy buffers
    const size_t max_mc = static_cast<size_t>(kPhotonMaxWinToks) / C;
    d_hbar       = static_cast<__half*>(alloc_gpu(static_cast<size_t>(kPhotonMaxWinToks) * H * sizeof(__half)));
    d_coarse_bytes = max_mc * S * H * sizeof(float);
    if (cudaMalloc(&d_coarse, std::max<size_t>(d_coarse_bytes, 256)) != cudaSuccess) {
      d_coarse = nullptr;
      d_coarse_bytes = 0;
    } else {
      d_coarse_cap_mc = max_mc;
    }
    d_skip_xn    = static_cast<__half*>(alloc_gpu(1024ULL * H * sizeof(__half)));
    d_skip_mid_bytes = 1024ULL * SH * sizeof(__half);
    if (cudaMalloc(&d_skip_mid, std::max<size_t>(d_skip_mid_bytes, 256)) != cudaSuccess) {
      d_skip_mid = nullptr;
      d_skip_mid_bytes = 0;
    } else {
      d_skip_mid_cap_sh = static_cast<int32_t>(SH);
    }
    d_skip_out   = static_cast<float*>(alloc_gpu(1024ULL * SO * sizeof(float)));
    d_gdn_anchor = static_cast<__half*>(alloc_gpu(gdn_s_slot_elems * sizeof(__half)));
    blk_excess_cap = std::max<int32_t>(1024, max_blks);
    d_blk_excess = static_cast<float*>(alloc_gpu(static_cast<size_t>(blk_excess_cap) * sizeof(float)));

    d_snap_gdn_S    = static_cast<__nv_bfloat16*>(alloc_gpu(gdn_s_slot_elems * sizeof(__nv_bfloat16)));
    d_snap_gdn_conv = static_cast<float*>(alloc_gpu(gdn_c_slot_elems * sizeof(float)));
    d_snap_ple_conv = static_cast<float*>(alloc_gpu(ple_c_slot_elems * sizeof(float)));
    d_snap_qsa_raw  = static_cast<__half*>(alloc_gpu(qsa_raw_slot_elems * sizeof(__half)));

    const size_t ple_zero_b = std::max<size_t>(1, ple_c_slot_elems) * sizeof(float);
    const size_t gdn_zero_b = std::max<size_t>(1, gdn_c_layer_elems) * sizeof(float);
    d_ple_conv_zero = static_cast<float*>(alloc_gpu(ple_zero_b));
    d_gdn_conv_zero = static_cast<float*>(alloc_gpu(gdn_zero_b));

    // Pinned zero-copy sub-window Adaptive-R array + lightweight event
    const size_t subwin_r_b = static_cast<size_t>(kPhotonMaxSubWins) * sizeof(float);
    if (cudaHostAlloc(&h_subwin_rmsloss, subwin_r_b, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
      std::memset(h_subwin_rmsloss, 0, subwin_r_b);
      int cur_dev = 0;
      int host_atomics = 0;
      (void)cudaGetDevice(&cur_dev);
      (void)cudaDeviceGetAttribute(&host_atomics, cudaDevAttrHostNativeAtomicSupported, cur_dev);
      float* d_mapped_ptr = nullptr;
      if (host_atomics != 0 && cudaHostGetDevicePointer(&d_mapped_ptr, h_subwin_rmsloss, 0) == cudaSuccess && d_mapped_ptr != nullptr) {
        d_subwin_rmsloss = d_mapped_ptr;
        subwin_r_mapped = true;
      } else {
        d_subwin_rmsloss = static_cast<float*>(alloc_gpu(subwin_r_b));
        subwin_r_mapped = false;
      }
    }
    d_win_rmsloss = d_subwin_rmsloss;
    if (cudaEventCreateWithFlags(&ev_r_ready, cudaEventDisableTiming) != cudaSuccess) {
      ev_r_ready = nullptr;
    }

    d_tile_sigs = static_cast<__half*>(alloc_gpu(static_cast<size_t>(kPhotonMaxSigTiles) * 512ULL * sizeof(__half)));
    d_sim_mat   = static_cast<float*>(alloc_gpu(128ULL * static_cast<size_t>(kPhotonMaxSigTiles) * sizeof(float)));
    d_tile_nov  = static_cast<float*>(alloc_gpu(static_cast<size_t>(kPhotonMaxSigTiles) * sizeof(float)));
    d_tile_anom = static_cast<float*>(alloc_gpu(static_cast<size_t>(kPhotonMaxSigTiles) * sizeof(float)));

    const size_t lazy_mask_b = static_cast<size_t>(kPhotonLazyMaxSlots) * static_cast<size_t>(blk_excess_cap);
    const size_t lazy_hits_b = lazy_mask_b * sizeof(uint32_t);
    d_exact_blk_mask   = static_cast<uint8_t*>(alloc_gpu(lazy_mask_b));
    d_unexact_blk_hits = static_cast<uint32_t*>(alloc_gpu(lazy_hits_b));

    if (!chunker_fast_rmspool) {
      d_chk_hbar_n = static_cast<__half*>(alloc_gpu(static_cast<size_t>(kPhotonMaxWinToks) * H * sizeof(__half)));
      d_chk_gmid   = static_cast<__half*>(alloc_gpu(static_cast<size_t>(kPhotonMaxWinToks) * GD * sizeof(__half)));
      d_chk_gout   = static_cast<float*>(alloc_gpu(static_cast<size_t>(kPhotonMaxWinToks) * S * sizeof(float)));
      d_chk_rin    = static_cast<__half*>(alloc_gpu(max_mc * H * sizeof(__half)));
      d_chk_rmid   = static_cast<__half*>(alloc_gpu(max_mc * RD * sizeof(__half)));
      d_chk_rout   = static_cast<float*>(alloc_gpu(max_mc * H * sizeof(float)));
    }

    if (!d_hbar || !d_coarse || !d_skip_xn || !d_skip_mid || !d_skip_out ||
        !d_gdn_anchor || !d_blk_excess || !d_snap_gdn_S || !d_snap_gdn_conv ||
        !d_snap_ple_conv || !d_snap_qsa_raw || !d_ple_conv_zero || !d_gdn_conv_zero ||
        !h_subwin_rmsloss || !d_subwin_rmsloss || !ev_r_ready ||
        !d_tile_sigs || !d_sim_mat || !d_tile_nov || !d_tile_anom ||
        !d_exact_blk_mask || !d_unexact_blk_hits) {
      destroy();
      return false;
    }

    if (cudaMemsetAsync(d_ple_conv_zero, 0, ple_zero_b, stream) != cudaSuccess ||
        cudaMemsetAsync(d_gdn_conv_zero, 0, gdn_zero_b, stream) != cudaSuccess ||
        (!subwin_r_mapped && cudaMemsetAsync(d_subwin_rmsloss, 0, subwin_r_b, stream) != cudaSuccess) ||
        cudaMemsetAsync(d_exact_blk_mask, 1, lazy_mask_b, stream) != cudaSuccess ||
        cudaMemsetAsync(d_unexact_blk_hits, 0, lazy_hits_b, stream) != cudaSuccess) {
      destroy();
      return false;
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      destroy();
      return false;
    }
    recompute_vram_bytes();
    loaded = true;
    fprintf(stderr,
            "[STRATA-PHOTON] Loaded Post-L2 %s C=%u adapter (%s): %.2f MiB weights + %.2f MiB scratch "
            "(SH=%u, fast_rmspool=%d, mapped_r=%d, thresh=%d, lazy_spans=%d, front=%d, tail=%d, adaptive_r=%.3f, decode_lazy=%d)\n",
            is_hfp5 ? "v5 (HFP5)" : "v2 (HFP4)", hdr.compress_factor, hfp_path,
            static_cast<double>(primary_weights.weight_bytes) / (1024.0 * 1024.0),
            static_cast<double>(total_vram_bytes - primary_weights.weight_bytes) / (1024.0 * 1024.0),
            hdr.skip_hidden_dim, chunker_fast_rmspool ? 1 : 0, subwin_r_mapped ? 1 : 0,
            threshold, lazy_spans, front_anchor, tail_exact, adaptive_r_thresh, decode_lazy);
    return true;
  }

  // Load optional secondary C=4 adapter reusing ALL shared scratch buffers (+weights only!)
  bool load_c4(const char* hfp_c4_path, float adapt_r_c4_in, cudaStream_t stream) {
    if (adapt_r_c4_in >= 0.0f) adaptive_r_c4 = adapt_r_c4_in;
    if (!hfp_c4_path || !hfp_c4_path[0]) return loaded;
    if (!loaded) {
      fprintf(stderr, "[STRATA-PHOTON] Primary adapter must be loaded before secondary C=4 adapter (%s)\n", hfp_c4_path);
      return false;
    }
    c4_loaded = false;
    c4_weights.destroy();
    if (!c4_weights.load_from_file(hfp_c4_path, /*require_c4=*/true, stream)) {
      c4_weights.destroy();
      recompute_vram_bytes();
      return false;
    }
    // Grow shared d_coarse / d_skip_mid in-place only if C=4 needs wider capacity (0 duplicate buffers!)
    const size_t need_mc = static_cast<size_t>(kPhotonMaxWinToks) / 4;
    if (d_coarse_cap_mc < need_mc) {
      const size_t new_b = need_mc * 4ULL * 2048ULL * sizeof(float);
      float* new_p = nullptr;
      if (cudaMalloc(&new_p, new_b) != cudaSuccess) {
        c4_weights.destroy();
        recompute_vram_bytes();
        return false;
      }
      if (d_coarse) cudaFree(d_coarse);
      d_coarse = new_p;
      d_coarse_cap_mc = need_mc;
      d_coarse_bytes = new_b;
    }
    const int32_t need_sh = static_cast<int32_t>(c4_weights.hdr.skip_hidden_dim);
    if (d_skip_mid_cap_sh < need_sh) {
      const size_t new_b = 1024ULL * static_cast<size_t>(need_sh) * sizeof(__half);
      __half* new_p = nullptr;
      if (cudaMalloc(&new_p, new_b) != cudaSuccess) {
        c4_weights.destroy();
        recompute_vram_bytes();
        return false;
      }
      if (d_skip_mid) cudaFree(d_skip_mid);
      d_skip_mid = new_p;
      d_skip_mid_cap_sh = need_sh;
      d_skip_mid_bytes = new_b;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      c4_weights.destroy();
      recompute_vram_bytes();
      return false;
    }
    c4_loaded = true;
    recompute_vram_bytes();
    fprintf(stderr,
            "[STRATA-PHOTON] Loaded secondary C=4 adapter (%s): +%.2f MiB weights (shared scratch, total=%.2f MiB, adapt_r_c4=%.3f)\n",
            hfp_c4_path,
            static_cast<double>(c4_weights.weight_bytes) / (1024.0 * 1024.0),
            static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0),
            adaptive_r_c4);
    return true;
  }
};

// =============================================================================
// Device Helpers & Kernels
// =============================================================================

__device__ __forceinline__ void st_rope_sincos_yarn_f64(
    double pos_d, int d, int rotary_dim, float rope_theta, float yarn_factor, float orig_max_pos,
    float& out_sin, float& out_cos) {
  const double freq = st_rope_inv_freq_yarn_f64(d, rotary_dim, rope_theta, yarn_factor, orig_max_pos);
  const double ang = pos_d * freq;
  const double inv_2pi = 0.15915494309189533577;
  const double two_pi  = 6.28318530717958647692;
  const float ang_f = static_cast<float>(ang - floor(ang * inv_2pi) * two_pi);
  __sincosf(ang_f, &out_sin, &out_cos);
}

// 1. Fused Post-L2 4-Stream Collapse + RMS-Energy-Preserving C=4 / C=8 Pool (fast_rmspool=true)
//    Optionally accumulates per-1,008-tok sub-window RMS scale ratio R into d_subwin_rmsloss[kPhotonMaxSubWins]
//    for sub-window Adaptive-R and dynamic C=8/C=4/C=1 routing.
// Grid: M_c, Block: 256 (8 dims/thread over H=2048)
template <int C, bool WRITE_HBAR = true>
__global__ __launch_bounds__(256)
void k_photon_collapse_rmspool(
    const float* __restrict__ streams_in, // [C*M_c, 4, 2048] FP32
    const float* __restrict__ collapse_w, // [4] (nullable -> 0.25)
    const float* __restrict__ gate_pbias, // [4, C] (nullable -> uniform 1/C)
    __half* __restrict__ h_bar_out,       // [C*M_c, 2048] FP16 (ignored when !WRITE_HBAR)
    float* __restrict__ coarse_out,       // [M_c, 4, 2048] FP32
    int32_t M_c,
    float* __restrict__ d_subwin_rmsloss = nullptr, // [kPhotonMaxSubWins] FP32 (nullable)
    int32_t tok_off = 0) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr int D = 2048;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M_c) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int d0  = tid * 8;

  const float cw0 = collapse_w ? collapse_w[0] : 0.25f;
  const float cw1 = collapse_w ? collapse_w[1] : 0.25f;
  const float cw2 = collapse_w ? collapse_w[2] : 0.25f;
  const float cw3 = collapse_w ? collapse_w[3] : 0.25f;

  __shared__ float s_alpha[4][C];
  if (tid < 4) {
    const int s = tid;
    if (gate_pbias != nullptr) {
      float g[C];
      float mx = -1e30f;
      #pragma unroll
      for (int r = 0; r < C; ++r) { g[r] = gate_pbias[s * C + r]; if (g[r] > mx) mx = g[r]; }
      float sm = 0.0f;
      #pragma unroll
      for (int r = 0; r < C; ++r) { g[r] = expf(g[r] - mx); sm += g[r]; }
      const float inv_s = 1.0f / fmaxf(sm, 1e-12f);
      #pragma unroll
      for (int r = 0; r < C; ++r) s_alpha[s][r] = g[r] * inv_s;
    } else {
      constexpr float inv_c = 1.0f / static_cast<float>(C);
      #pragma unroll
      for (int r = 0; r < C; ++r) s_alpha[s][r] = inv_c;
    }
  }
  __syncthreads();

  float acc0[8] = {}, acc1[8] = {}, acc2[8] = {}, acc3[8] = {};
  float tsq0 = 0.0f, tsq1 = 0.0f, tsq2 = 0.0f, tsq3 = 0.0f;

  for (int r = 0; r < C; ++r) {
    const int t = m * C + r;
    const float* base = streams_in + static_cast<size_t>(t) * 4 * D + d0;
    const float4 s0a = *reinterpret_cast<const float4*>(base + 0 * D);
    const float4 s0b = *reinterpret_cast<const float4*>(base + 0 * D + 4);
    const float4 s1a = *reinterpret_cast<const float4*>(base + 1 * D);
    const float4 s1b = *reinterpret_cast<const float4*>(base + 1 * D + 4);
    const float4 s2a = *reinterpret_cast<const float4*>(base + 2 * D);
    const float4 s2b = *reinterpret_cast<const float4*>(base + 2 * D + 4);
    const float4 s3a = *reinterpret_cast<const float4*>(base + 3 * D);
    const float4 s3b = *reinterpret_cast<const float4*>(base + 3 * D + 4);

    if constexpr (WRITE_HBAR) {
      if (h_bar_out != nullptr) {
        __half* hd = h_bar_out + static_cast<size_t>(t) * D + d0;
        hd[0] = __float2half_rn(cw0*s0a.x + cw1*s1a.x + cw2*s2a.x + cw3*s3a.x);
        hd[1] = __float2half_rn(cw0*s0a.y + cw1*s1a.y + cw2*s2a.y + cw3*s3a.y);
        hd[2] = __float2half_rn(cw0*s0a.z + cw1*s1a.z + cw2*s2a.z + cw3*s3a.z);
        hd[3] = __float2half_rn(cw0*s0a.w + cw1*s1a.w + cw2*s2a.w + cw3*s3a.w);
        hd[4] = __float2half_rn(cw0*s0b.x + cw1*s1b.x + cw2*s2b.x + cw3*s3b.x);
        hd[5] = __float2half_rn(cw0*s0b.y + cw1*s1b.y + cw2*s2b.y + cw3*s3b.y);
        hd[6] = __float2half_rn(cw0*s0b.z + cw1*s1b.z + cw2*s2b.z + cw3*s3b.z);
        hd[7] = __float2half_rn(cw0*s0b.w + cw1*s1b.w + cw2*s2b.w + cw3*s3b.w);
      }
    }

    const float a0 = s_alpha[0][r], a1 = s_alpha[1][r], a2 = s_alpha[2][r], a3 = s_alpha[3][r];
    tsq0 += a0 * (s0a.x*s0a.x + s0a.y*s0a.y + s0a.z*s0a.z + s0a.w*s0a.w + s0b.x*s0b.x + s0b.y*s0b.y + s0b.z*s0b.z + s0b.w*s0b.w);
    tsq1 += a1 * (s1a.x*s1a.x + s1a.y*s1a.y + s1a.z*s1a.z + s1a.w*s1a.w + s1b.x*s1b.x + s1b.y*s1b.y + s1b.z*s1b.z + s1b.w*s1b.w);
    tsq2 += a2 * (s2a.x*s2a.x + s2a.y*s2a.y + s2a.z*s2a.z + s2a.w*s2a.w + s2b.x*s2b.x + s2b.y*s2b.y + s2b.z*s2b.z + s2b.w*s2b.w);
    tsq3 += a3 * (s3a.x*s3a.x + s3a.y*s3a.y + s3a.z*s3a.z + s3a.w*s3a.w + s3b.x*s3b.x + s3b.y*s3b.y + s3b.z*s3b.z + s3b.w*s3b.w);

    acc0[0]=fmaf(a0,s0a.x,acc0[0]); acc0[1]=fmaf(a0,s0a.y,acc0[1]); acc0[2]=fmaf(a0,s0a.z,acc0[2]); acc0[3]=fmaf(a0,s0a.w,acc0[3]);
    acc0[4]=fmaf(a0,s0b.x,acc0[4]); acc0[5]=fmaf(a0,s0b.y,acc0[5]); acc0[6]=fmaf(a0,s0b.z,acc0[6]); acc0[7]=fmaf(a0,s0b.w,acc0[7]);
    acc1[0]=fmaf(a1,s1a.x,acc1[0]); acc1[1]=fmaf(a1,s1a.y,acc1[1]); acc1[2]=fmaf(a1,s1a.z,acc1[2]); acc1[3]=fmaf(a1,s1a.w,acc1[3]);
    acc1[4]=fmaf(a1,s1b.x,acc1[4]); acc1[5]=fmaf(a1,s1b.y,acc1[5]); acc1[6]=fmaf(a1,s1b.z,acc1[6]); acc1[7]=fmaf(a1,s1b.w,acc1[7]);
    acc2[0]=fmaf(a2,s2a.x,acc2[0]); acc2[1]=fmaf(a2,s2a.y,acc2[1]); acc2[2]=fmaf(a2,s2a.z,acc2[2]); acc2[3]=fmaf(a2,s2a.w,acc2[3]);
    acc2[4]=fmaf(a2,s2b.x,acc2[4]); acc2[5]=fmaf(a2,s2b.y,acc2[5]); acc2[6]=fmaf(a2,s2b.z,acc2[6]); acc2[7]=fmaf(a2,s2b.w,acc2[7]);
    acc3[0]=fmaf(a3,s3a.x,acc3[0]); acc3[1]=fmaf(a3,s3a.y,acc3[1]); acc3[2]=fmaf(a3,s3a.z,acc3[2]); acc3[3]=fmaf(a3,s3a.w,acc3[3]);
    acc3[4]=fmaf(a3,s3b.x,acc3[4]); acc3[5]=fmaf(a3,s3b.y,acc3[5]); acc3[6]=fmaf(a3,s3b.z,acc3[6]); acc3[7]=fmaf(a3,s3b.w,acc3[7]);
  }

  float psq0 = 0.0f, psq1 = 0.0f, psq2 = 0.0f, psq3 = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    psq0 += acc0[i]*acc0[i]; psq1 += acc1[i]*acc1[i];
    psq2 += acc2[i]*acc2[i]; psq3 += acc3[i]*acc3[i];
  }

  auto blk_sum = [&](float v, float* sm) {
    v = warp_reduce_sum(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
  };
  __shared__ float s_t[4][8], s_p[4][8], s_sc[4];
  blk_sum(tsq0, s_t[0]); blk_sum(tsq1, s_t[1]); blk_sum(tsq2, s_t[2]); blk_sum(tsq3, s_t[3]);
  blk_sum(psq0, s_p[0]); blk_sum(psq1, s_p[1]); blk_sum(psq2, s_p[2]); blk_sum(psq3, s_p[3]);
  __syncthreads();
  if (tid < 4) {
    const int s = tid;
    float tt = 0.0f, pp = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { tt += s_t[s][w]; pp += s_p[s][w]; }
    s_sc[s] = (pp > 1e-12f) ? sqrtf(fmaxf(tt, 1e-12f) / pp) : 1.0f;
  }
  __syncthreads();
  if (tid == 0 && d_subwin_rmsloss != nullptr) {
    const int32_t sw = (tok_off + m * C) / kPhotonSubWinToks;
    if (sw >= 0 && sw < kPhotonMaxSubWins) {
      atomicAdd(d_subwin_rmsloss + sw, 0.25f * (s_sc[0] + s_sc[1] + s_sc[2] + s_sc[3]));
    }
  }

  float* dst = coarse_out + static_cast<size_t>(m) * 4 * D + d0;
  const float sc0 = s_sc[0], sc1 = s_sc[1], sc2 = s_sc[2], sc3 = s_sc[3];
  *reinterpret_cast<float4*>(dst + 0*D + 0) = make_float4(acc0[0]*sc0, acc0[1]*sc0, acc0[2]*sc0, acc0[3]*sc0);
  *reinterpret_cast<float4*>(dst + 0*D + 4) = make_float4(acc0[4]*sc0, acc0[5]*sc0, acc0[6]*sc0, acc0[7]*sc0);
  *reinterpret_cast<float4*>(dst + 1*D + 0) = make_float4(acc1[0]*sc1, acc1[1]*sc1, acc1[2]*sc1, acc1[3]*sc1);
  *reinterpret_cast<float4*>(dst + 1*D + 4) = make_float4(acc1[4]*sc1, acc1[5]*sc1, acc1[6]*sc1, acc1[7]*sc1);
  *reinterpret_cast<float4*>(dst + 2*D + 0) = make_float4(acc2[0]*sc2, acc2[1]*sc2, acc2[2]*sc2, acc2[3]*sc2);
  *reinterpret_cast<float4*>(dst + 2*D + 4) = make_float4(acc2[4]*sc2, acc2[5]*sc2, acc2[6]*sc2, acc2[7]*sc2);
  *reinterpret_cast<float4*>(dst + 3*D + 0) = make_float4(acc3[0]*sc3, acc3[1]*sc3, acc3[2]*sc3, acc3[3]*sc3);
  *reinterpret_cast<float4*>(dst + 3*D + 4) = make_float4(acc3[4]*sc3, acc3[5]*sc3, acc3[6]*sc3, acc3[7]*sc3);
}

// 2. Fused Analytical C=4 / C=8 GDN Causal Conv (2-tap chunk-average) + Certified SiLU + Q/K L2-Norm + V-Scale!
//    Exact analytical C-chunk averaged 2-tap causal convolution:
//      C=8: a_prev = (3*w0 + 2*w1 + 1*w2) / 8, a_curr = (5*w0 + 6*w1 + 7*w2 + 8*w3) / 8
//      C=4: a_prev = (3*w0 + 2*w1 + 1*w2) / 4, a_curr = (1*w0 + 2*w1 + 3*w2 + 4*w3) / 4
// Grid: dim3(conv_dim / dk, (M_c + 63) / 64), Block: 128 (dk == 128)
template <bool IS_FP16, int C>
__global__ __launch_bounds__(128)
void k_photon_gdn_conv_silu_l2_c(
    const void* __restrict__ qkv_in_v,
    const float* __restrict__ conv_w,      // [conv_dim, 4]
    const float* __restrict__ conv_state,  // [conv_dim, 3]
    const float* __restrict__ v_scale,     // [Hv] (nullable -> 1.0)
    void* __restrict__ qkv_out_v,
    int32_t conv_dim, int32_t Hk, int32_t dk, int32_t M_c, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  const int h = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int m1 = min(M_c, m0 + 64);
  const int lane = static_cast<int>(threadIdx.x);
  const int c = h * dk + lane;
  if (c >= conv_dim || m0 >= M_c) return;

  const float* wc = conv_w + static_cast<size_t>(c) * 4;
  const float w0 = __ldg(wc + 0);
  const float w1 = __ldg(wc + 1);
  const float w2 = __ldg(wc + 2);
  const float w3 = __ldg(wc + 3);
  const float a_prev = (C == 4)
      ? ((3.0f * w0 + 2.0f * w1 + w2) * 0.25f)
      : ((3.0f * w0 + 2.0f * w1 + w2) * 0.125f);
  const float a_curr = (C == 4)
      ? ((1.0f * w0 + 2.0f * w1 + 3.0f * w2 + 4.0f * w3) * 0.25f)
      : ((5.0f * w0 + 6.0f * w1 + 7.0f * w2 + 8.0f * w3) * 0.125f);

  auto rd_in = [&](int m) -> float {
    const size_t off = static_cast<size_t>(m) * conv_dim + c;
    if constexpr (IS_FP16) {
      return __half2float(__ldg(reinterpret_cast<const __half*>(qkv_in_v) + off));
    } else {
      return __ldg(reinterpret_cast<const float*>(qkv_in_v) + off);
    }
  };

  float prev_c;
  if (m0 == 0) {
    const float* st_g = conv_state + static_cast<size_t>(c) * 3;
    prev_c = (__ldg(st_g + 0) + __ldg(st_g + 1) + __ldg(st_g + 2)) * (1.0f / 3.0f);
  } else {
    prev_c = rd_in(m0 - 1);
  }

  const bool do_l2 = (h < 2 * Hk);
  const float vsc = (!do_l2 && v_scale != nullptr) ? __ldg(v_scale + (h - 2 * Hk)) : 1.0f;
  __shared__ float smem[4];
  __shared__ float s_inv;
  const int wid = lane >> 5, wl = lane & 31;
  float ex_s = 0.0f, tl_s = 0.0f, ex_r = 0.0f, tl_r = 0.0f;

  for (int m = m0; m < m1; ++m) {
    const float cur = rd_in(m);
    const float acc = fmaf(a_prev, prev_c, a_curr * cur);
    prev_c = cur;
    float v = eval_silu(is_neutr, tbl, acc, &ex_s, &tl_s);
    if (do_l2) {
      float sq = warp_reduce_sum(v * v);
      if (wl == 0) smem[wid] = sq;
      __syncthreads();
      if (lane == 0) {
        const float tot = smem[0] + smem[1] + smem[2] + smem[3];
        s_inv = eval_rsqrt(is_neutr, tbl, tot + eps, &ex_r, &tl_r);
      }
      __syncthreads();
      v *= s_inv;
    } else {
      v *= vsc;
    }
    const size_t off = static_cast<size_t>(m) * conv_dim + c;
    if constexpr (IS_FP16) {
      reinterpret_cast<__half*>(qkv_out_v)[off] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
    } else {
      reinterpret_cast<float*>(qkv_out_v)[off] = v;
    }
  }
  if (is_neutr) {
    cta_record_telemetry<4>(ex_s, tl_s, d_ex, d_tl, CH_GDN_SILU_CONV);
    if (do_l2 && lane == 0) {
      if (ex_r != 0.0f) atomicAdd(d_ex + CH_GDN_L2_RSQRT, ex_r);
      if (tl_r != 0.0f) atomicAdd(d_tl + CH_GDN_L2_RSQRT, tl_r);
    }
  }
}

// 2b. GDN Coarse V-Scale standalone helper (used for fallback & teacher coarse pass after v_scale=1 capture)
template <bool IS_FP16>
__global__ __launch_bounds__(256)
void k_photon_gdn_scale_v(void* __restrict__ qkva_v, const float* __restrict__ v_scale,
                          int32_t conv_dim, int32_t v_off, int32_t v_dim, int32_t M) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(v_dim);
  if (idx >= total) return;
  const size_t t = idx / static_cast<size_t>(v_dim);
  const int c = static_cast<int>(idx - t * static_cast<size_t>(v_dim));
  const int vh = c >> 7;
  const float sc = v_scale[vh];
  const size_t off = t * static_cast<size_t>(conv_dim) + static_cast<size_t>(v_off + c);
  if constexpr (IS_FP16) {
    __half* p = reinterpret_cast<__half*>(qkva_v);
    p[off] = __float2half_rn(__half2float(p[off]) * sc);
  } else {
    float* p = reinterpret_cast<float*>(qkva_v);
    p[off] *= sc;
  }
}

// 3. HFP5 Skip-KV Pre-MLP: 4-tap causal depthwise conv + intra-chunk mean diff + phase-r RMSNorm + bias
template <int C>
__global__ __launch_bounds__(256)
void k_photon_skip_v3_conv_diff_rmsnorm(
    const __half* __restrict__ h_bar_full, // [N_tok, 2048] FP16
    const float* __restrict__ conv_w,      // [4, 2048]
    const float* __restrict__ diff_w,      // [2048]
    const float* __restrict__ norm_wc,     // [C, 2048]
    const float* __restrict__ pos_bc,      // [C, 2048]
    __half* __restrict__ x_out,            // [T_tile, 2048] FP16
    int32_t tile_offset, int32_t T_tile, float eps) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr int D = 2048;
  constexpr float inv_c = 1.0f / static_cast<float>(C);
  const int lt = static_cast<int>(blockIdx.x);
  if (lt >= T_tile) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int d0  = tid * 8;
  const int t   = tile_offset + lt;
  const int c0  = t & ~(C - 1);
  const int r   = t & (C - 1);

  auto load8 = [&](int pos, float (&dst)[8]) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(h_bar_full + static_cast<size_t>(pos) * D + d0));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    dst[0]=f0.x; dst[1]=f0.y; dst[2]=f1.x; dst[3]=f1.y;
    dst[4]=f2.x; dst[5]=f2.y; dst[6]=f3.x; dst[7]=f3.y;
  };

  float cmean[8] = {};
  float cur_h[8];
  for (int j = 0; j < C; ++j) {
    float tmp[8];
    load8(c0 + j, tmp);
    if (j == r) {
      #pragma unroll
      for (int i = 0; i < 8; ++i) cur_h[i] = tmp[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) cmean[i] += tmp[i];
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) cmean[i] *= inv_c;

  float hm3[8], hm2[8], hm1[8];
  load8((t >= 3) ? (t - 3) : 0, hm3);
  load8((t >= 2) ? (t - 2) : 0, hm2);
  load8((t >= 1) ? (t - 1) : 0, hm1);

  float u[8];
  float sq = 0.0f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = d0 + i;
    const float cv = conv_w[0 * D + d] * hm3[i]
                   + conv_w[1 * D + d] * hm2[i]
                   + conv_w[2 * D + d] * hm1[i]
                   + conv_w[3 * D + d] * cur_h[i];
    const float val = cur_h[i] + diff_w[d] * (cur_h[i] - cmean[i]) + cv;
    u[i] = val;
    sq += val * val;
  }

  sq = warp_reduce_sum(sq);
  __shared__ float s_red[8];
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];

  const float* nw = norm_wc + static_cast<size_t>(r) * D + d0;
  const float* pb = pos_bc  + static_cast<size_t>(r) * D + d0;
  __half* dst = x_out + static_cast<size_t>(lt) * D + d0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = __float2half_rn(u[i] * inv * nw[i] + pb[i]);
}

// HFP4 fallback pointwise RMSNorm
__global__ __launch_bounds__(256)
void k_photon_rmsnorm_f16_rows(const __half* __restrict__ x_in, const float* __restrict__ norm_w,
                               __half* __restrict__ x_out, int32_t T_tile, float eps) {
  constexpr int D = 2048;
  const int lt = static_cast<int>(blockIdx.x);
  if (lt >= T_tile) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int d0 = tid * 8;
  float u[8];
  float sq = 0.0f;
  const __half* src = x_in + static_cast<size_t>(lt) * D + d0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) { u[i] = __half2float(src[i]); sq += u[i] * u[i]; }
  sq = warp_reduce_sum(sq);
  __shared__ float s_red[8];
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    s_red[0] = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];
  __half* dst = x_out + static_cast<size_t>(lt) * D + d0;
  #pragma unroll
  for (int i = 0; i < 8; ++i) dst[i] = __float2half_rn(u[i] * inv * norm_w[d0 + i]);
}

__global__ __launch_bounds__(256)
void k_photon_silu_f16_inplace(__half* __restrict__ x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= n) return;
  const float v = __half2float(x[i]);
  x[i] = __float2half_rn(v / (1.0f + expf(-v)));
}

// 4. Native NVFP4 Skip-KV Store (causal left-chunk interp + Skip-KV delta + exact k_norm + exact pos YaRN RoPE + NVFP4 pack!)
// Grid: dim3(T_tile, Hkv=2), Block: 256 (hd=256)
template <int C>
__global__ __launch_bounds__(256)
void k_photon_skip_kv_store_nvfp4(
    const float* __restrict__ k_coarse_f32,
    const float* __restrict__ v_coarse_f32,
    const __nv_bfloat16* __restrict__ k_coarse_bf,
    const __nv_bfloat16* __restrict__ v_coarse_bf,
    const float* __restrict__ skip_out,     // [T_tile, 1152] (0..511 dK, 512..1023 dV)
    const float* __restrict__ k_norm_w,     // [256] (already +1.0)
    const float* __restrict__ coarse_alpha, // optional [C, 3]
    uint8_t* __restrict__ kv_k_pool,
    uint8_t* __restrict__ kv_v_pool,
    uint8_t* __restrict__ kv_ksc_pool,
    uint8_t* __restrict__ kv_vsc_pool,
    float* __restrict__ kv_ks_pool,
    float* __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    int32_t slot, int32_t Hkv, int32_t hd, int32_t rotary_dim,
    float rope_theta, float eps, float yarn_factor, float orig_max_pos,
    const float* __restrict__ d_b_yarn_ptr,
    int32_t base_token_pos, int32_t tile_token_offset, int32_t T_tile) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr int C_SHIFT = (C == 4) ? 2 : 3;
  const int lt = static_cast<int>(blockIdx.x);
  const int h  = static_cast<int>(blockIdx.y);
  if (lt >= T_tile || h >= Hkv) return;
  const int d    = static_cast<int>(threadIdx.x);
  const int wid  = d >> 5;
  const int lane = d & 31;

  const int rel_t  = tile_token_offset + lt;
  const int m      = rel_t >> C_SHIFT;
  const int m_prev = (m > 0) ? (m - 1) : 0;
  const int r      = rel_t & (C - 1);
  const int32_t pos = base_token_pos + rel_t;
  const float eff_yarn = d_b_yarn_ptr ? d_b_yarn_ptr[slot] : yarn_factor;

  const float ak = coarse_alpha ? coarse_alpha[r * 3 + 0] : 1.0f;
  const float av = coarse_alpha ? coarse_alpha[r * 3 + 1] : 1.0f;
  const size_t o_prev = static_cast<size_t>(m_prev) * (Hkv * hd) + static_cast<size_t>(h * hd + d);
  const size_t o_cur  = static_cast<size_t>(m)      * (Hkv * hd) + static_cast<size_t>(h * hd + d);
  const float kp = k_coarse_bf ? __bfloat162float(k_coarse_bf[o_prev]) : k_coarse_f32[o_prev];
  const float kc0= k_coarse_bf ? __bfloat162float(k_coarse_bf[o_cur])  : k_coarse_f32[o_cur];
  const float vp = v_coarse_bf ? __bfloat162float(v_coarse_bf[o_prev]) : v_coarse_f32[o_prev];
  const float vc0= v_coarse_bf ? __bfloat162float(v_coarse_bf[o_cur])  : v_coarse_f32[o_cur];

  const float kv = ((1.0f - ak) * kp + ak * kc0) + skip_out[static_cast<size_t>(lt) * 1152 + h * hd + d];
  const float vv = ((1.0f - av) * vp + av * vc0) + skip_out[static_cast<size_t>(lt) * 1152 + 512 + h * hd + d];

  __shared__ float s_vec[256];
  __shared__ float smem[8], smem_v[8];
  __shared__ float s_inv;

  float sq = warp_reduce_sum(kv * kv);
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    const float tot = smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7];
    s_inv = rsqrtf(tot / static_cast<float>(hd) + eps);
  }
  __syncthreads();
  s_vec[d] = kv * s_inv * k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(pos, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(pos, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }

  // Exact NVFP4 pack (identical to k_attn_qk_norm_rope_store_batch_seqs_nvfp4!)
  float amk = fabsf(out_v), amv = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amk = fmaxf(amk, __shfl_xor_sync(0xFFFFFFFFu, amk, off));
    amv = fmaxf(amv, __shfl_xor_sync(0xFFFFFFFFu, amv, off));
  }
  if (lane == 0) { smem[wid] = amk; smem_v[wid] = amv; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / (6.0f * 448.0f)), 1e-12f);
    smem[0] = 1.0f / ks;   smem[1] = ks;
    smem_v[0] = 1.0f / vs; smem_v[1] = vs;
    const size_t sc_off = static_cast<size_t>(slot) * kv_sc_seq_stride + sc_layer_off + static_cast<size_t>(pos) * Hkv + h;
    kv_ks_pool[sc_off] = ks;
    kv_vs_pool[sc_off] = vs;
  }
  __syncthreads();

  float gk = fabsf(out_v), gv = fabsf(vv);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    gk = fmaxf(gk, __shfl_xor_sync(0xFFFFFFFFu, gk, off));
    gv = fmaxf(gv, __shfl_xor_sync(0xFFFFFFFFu, gv, off));
  }
  const uint8_t ksc_b = float_to_fp8_e4m3_dev(gk * (1.0f / 6.0f) * smem[0]);
  const uint8_t vsc_b = float_to_fp8_e4m3_dev(gv * (1.0f / 6.0f) * smem_v[0]);
  const float k_sc_real = fp8_e4m3_to_fp32(ksc_b) * smem[1];
  const float v_sc_real = fp8_e4m3_to_fp32(vsc_b) * smem_v[1];
  const float kn = (k_sc_real > 0.0f) ? (out_v / k_sc_real) : 0.0f;
  const float vn = (v_sc_real > 0.0f) ? (vv / v_sc_real) : 0.0f;
  const float kn_hi = __shfl_xor_sync(0xFFFFFFFFu, kn, 1);
  const float vn_hi = __shfl_xor_sync(0xFFFFFFFFu, vn, 1);

  const size_t tk_h = static_cast<size_t>(pos) * Hkv + h;
  if ((d & 1) == 0) {
    const size_t kv_off = static_cast<size_t>(slot) * kv_seq_stride + layer_off + tk_h * static_cast<size_t>(hd >> 1) + (d >> 1);
    kv_k_pool[kv_off] = float2_to_fp4x2_dev(kn, kn_hi);
    kv_v_pool[kv_off] = float2_to_fp4x2_dev(vn, vn_hi);
  }
  if ((d & 15) == 0) {
    const size_t bsc_off = static_cast<size_t>(slot) * kv_bsc_seq_stride + bsc_layer_off + tk_h * static_cast<size_t>(hd >> 4) + (d >> 4);
    kv_ksc_pool[bsc_off] = ksc_b;
    kv_vsc_pool[bsc_off] = vsc_b;
  }
}

// 5. Native QSA Block Indexer Pool Store (exact 4-tok pool + qsa_k_norm + block-start YaRN RoPE -> d_b_qsa_blk_k)
// Grid: num_tile_blocks (= T_tile / 4), Block: 128
template <int C>
__global__ __launch_bounds__(128)
void k_photon_skip_idx_pool_store(
    const float* __restrict__ idx_qk_coarse, // [M_c, 640] (raw K at 512..639)
    const float* __restrict__ skip_out,      // [T_tile, 1152] (dIdxK at 1024..1151)
    const float* __restrict__ idx_k_norm_w,  // [128] (already +1.0)
    const float* __restrict__ coarse_alpha,  // optional [C, 3]
    __half* __restrict__ blk_sl,             // [max_blks, 128]
    int32_t rotary_dim, float rope_theta, float eps,
    float yarn_factor, float orig_max_pos, const float* __restrict__ d_yarn_ptr,
    int32_t base_token_pos, int32_t tile_token_offset, int32_t num_tile_blocks) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr int C_SHIFT = (C == 4) ? 2 : 3;
  constexpr int D = 128;
  const int lb = static_cast<int>(blockIdx.x);
  if (lb >= num_tile_blocks) return;
  const int d = static_cast<int>(threadIdx.x);

  const int lt0    = lb * 4;
  const int rel_t  = tile_token_offset + lt0;
  const int m      = rel_t >> C_SHIFT;
  const int m_prev = (m > 0) ? (m - 1) : 0;
  const int r0     = (C == 4) ? 0 : (rel_t & 7);
  const int32_t blk = (base_token_pos + rel_t) >> 2;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;

  const float ai = coarse_alpha
      ? 0.25f * (coarse_alpha[(r0 + 0) * 3 + 2] + coarse_alpha[(r0 + 1) * 3 + 2]
               + coarse_alpha[(r0 + 2) * 3 + 2] + coarse_alpha[(r0 + 3) * 3 + 2])
      : 1.0f;
  const float base_k = (1.0f - ai) * idx_qk_coarse[static_cast<size_t>(m_prev) * 640 + 512 + d]
                     + ai          * idx_qk_coarse[static_cast<size_t>(m)      * 640 + 512 + d];
  const float avg = base_k + 0.25f * (
      skip_out[static_cast<size_t>(lt0 + 0) * 1152 + 1024 + d] +
      skip_out[static_cast<size_t>(lt0 + 1) * 1152 + 1024 + d] +
      skip_out[static_cast<size_t>(lt0 + 2) * 1152 + 1024 + d] +
      skip_out[static_cast<size_t>(lt0 + 3) * 1152 + 1024 + d]);

  __shared__ float s_vec[128], s_red[4];
  float sq = warp_reduce_sum(avg * avg);
  if ((d & 31) == 0) s_red[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    s_red[0] = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
  }
  __syncthreads();
  s_vec[d] = avg * s_red[0] * idx_k_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  const int32_t p_start = blk << 2;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(p_start, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(p_start, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  blk_sl[static_cast<size_t>(blk) * D + d] = __float2half_rn(out_v);
}

// 6. Chunk-Center RoPE Prep for Coarse Queries:
//    - Q_full [M_c, Hq=16, 2*hd] -> q_rot_out [M_c, Hq, hd] FP32 (at p_m = base_pos + C*m + 0.5*(C-1))
// Grid: dim3(Hq, M_c), Block: 256
template <int C>
__global__ __launch_bounds__(256)
void k_photon_coarse_q_rope(
    const float* __restrict__ q_full_f32,
    const __nv_bfloat16* __restrict__ q_full_bf,
    const float* __restrict__ q_norm_w,
    float* __restrict__ q_rot_out,
    int32_t Hq, int32_t hd, int32_t rotary_dim,
    float rope_theta, float eps, float yarn_factor, float orig_max_pos,
    const float* __restrict__ d_yarn_ptr, int32_t base_pos) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (h >= Hq || d >= hd) return;
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;
  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + static_cast<size_t>(h) * (2 * hd) + d;
  const float v = q_full_bf ? __bfloat162float(q_full_bf[q_off]) : q_full_f32[q_off];

  __shared__ float s_vec[256], smem[8];
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) {
    smem[0] = rsqrtf((smem[0]+smem[1]+smem[2]+smem[3]+smem[4]+smem[5]+smem[6]+smem[7]) / static_cast<float>(hd) + eps);
  }
  __syncthreads();
  s_vec[d] = v * smem[0] * q_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  constexpr double c_d = static_cast<double>(C);
  constexpr double c_mid = 0.5 * static_cast<double>(C - 1);
  const double pos_d = static_cast<double>(base_pos) + c_d * static_cast<double>(m) + c_mid;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn_f64(pos_d, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn_f64(pos_d, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  q_rot_out[static_cast<size_t>(m) * (Hq * hd) + static_cast<size_t>(h) * hd + d] = out_v * st_yarn_mscale(eff_yarn);
}

// 6b. Chunk-Center RoPE Prep for Coarse QSA Indexer Q [M_c, 4, 128]
// Grid: dim3(4, M_c), Block: 128
template <int C>
__global__ __launch_bounds__(128)
void k_photon_coarse_idx_q_rope(
    const float* __restrict__ qsa_qk,     // [M_c, 640]
    const float* __restrict__ q_norm_w,   // [128]
    __half* __restrict__ qsa_qrot,        // [M_c, 4, 128]
    int32_t rotary_dim, float rope_theta, float eps,
    float yarn_factor, float orig_max_pos, const float* __restrict__ d_yarn_ptr,
    int32_t base_pos) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const float eff_yarn = d_yarn_ptr ? *d_yarn_ptr : yarn_factor;
  const float v = qsa_qk[static_cast<size_t>(m) * 640 + h * 128 + d];

  __shared__ float s_vec[128], smem[4];
  float sq = warp_reduce_sum(v * v);
  if ((d & 31) == 0) smem[d >> 5] = sq;
  __syncthreads();
  if (d == 0) smem[0] = rsqrtf((smem[0]+smem[1]+smem[2]+smem[3]) * (1.0f / 128.0f) + eps);
  __syncthreads();
  s_vec[d] = v * smem[0] * q_norm_w[d];
  __syncthreads();

  float out_v = s_vec[d];
  const int half_rot = rotary_dim >> 1;
  constexpr double c_d = static_cast<double>(C);
  constexpr double c_mid = 0.5 * static_cast<double>(C - 1);
  const double pos_d = static_cast<double>(base_pos) + c_d * static_cast<double>(m) + c_mid;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn_f64(pos_d, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn_f64(pos_d, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }
  qsa_qrot[(static_cast<size_t>(m) * 4 + h) * 128 + d] = __float2half_rn(out_v * st_yarn_mscale(eff_yarn));
}

// 7. Coarse QSA Block Scorer (query_stride = 4 or 8 -> vis_blks(m) = (base_pos + (m+1)*query_stride) >> 2)
// Grid: dim3(n_sp, M_c), Block: 256 (8 warps, each warp scores 1 block/iter across 4 heads)
__global__ __launch_bounds__(256)
void k_photon_coarse_qsa_score(
    const __half* __restrict__ qsa_qrot,  // [M_c, 4, 128]
    const __half* __restrict__ blk_k,     // [max_blks, 128]
    uint16_t* __restrict__ scores_u16,    // [M_c, score_stride]
    int32_t base_pos, int32_t M_c, int32_t score_stride, int32_t query_stride = 8) {
  const int sp   = static_cast<int>(blockIdx.x);
  const int n_sp = static_cast<int>(gridDim.x);
  const int m    = static_cast<int>(blockIdx.y);
  if (m >= M_c) return;
  const int32_t n_blks = (base_pos + (m + 1) * query_stride) >> 2;
  if (n_blks <= kQsaTopkBlks) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  __shared__ __half s_q[4][128];
  for (int i = tid; i < 512; i += 256) {
    s_q[i >> 7][i & 127] = qsa_qrot[static_cast<size_t>(m) * 512 + i];
  }
  __syncthreads();

  float q0[4], q1[4], q2[4], q3[4];
  const int d0 = lane * 4;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    q0[j] = __half2float(s_q[0][d0 + j]);
    q1[j] = __half2float(s_q[1][d0 + j]);
    q2[j] = __half2float(s_q[2][d0 + j]);
    q3[j] = __half2float(s_q[3][d0 + j]);
  }

  const int32_t chunk = (n_blks + n_sp - 1) / n_sp;
  const int32_t b_beg = sp * chunk;
  const int32_t b_end = min(n_blks, b_beg + chunk);

  for (int32_t b = b_beg + wid; b < b_end; b += 8) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(blk_k + static_cast<size_t>(b) * 128 + d0));
    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    float a0 = q0[0]*k01.x + q0[1]*k01.y + q0[2]*k23.x + q0[3]*k23.y;
    float a1 = q1[0]*k01.x + q1[1]*k01.y + q1[2]*k23.x + q1[3]*k23.y;
    float a2 = q2[0]*k01.x + q2[1]*k01.y + q2[2]*k23.x + q2[3]*k23.y;
    float a3 = q3[0]*k01.x + q3[1]*k01.y + q3[2]*k23.x + q3[3]*k23.y;
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);
    if (lane == 0) {
      const float sc = fmaxf(a0, 0.0f) + fmaxf(a1, 0.0f) + fmaxf(a2, 0.0f) + fmaxf(a3, 0.0f);
      scores_u16[static_cast<size_t>(m) * score_stride + b] =
          __half_as_ushort(__float2half_rn(fminf(sc, 65504.0f))) & 0x7FFFu;
    }
  }
}

// 7b. Coarse QSA Top-512 Selector (exact 2-pass histogram over n_blks = (base_pos + query_stride*(m_off + m + 1)) >> 2)
// Grid: m_cur, Block: 256, Smem: kQsaTopkSmemBytes
__global__ __launch_bounds__(256, 1)
void k_photon_coarse_qsa_topk(
    const uint16_t* __restrict__ qsa_scores_u16, // [m_cur, score_stride]
    int32_t* __restrict__ sel_blks,              // [M_c, 512]
    int32_t* __restrict__ n_sel,                 // [M_c] (-1 => dense up to n_blks, else 512)
    int32_t base_pos, int32_t m_cur, int32_t score_stride,
    int32_t m_off = 0, int32_t query_stride = 8) {
  const int m_loc = static_cast<int>(blockIdx.x);
  if (m_loc >= m_cur) return;
  const int m = m_off + m_loc;
  const int tid = static_cast<int>(threadIdx.x);
  const int32_t n_blks = (base_pos + (m + 1) * query_stride) >> 2;
  if (n_blks <= kQsaTopkBlks) {
    if (tid == 0) n_sel[m] = -1;
    return;
  }

  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint32_t* s_hist = reinterpret_cast<uint32_t*>(smem_raw);
  int32_t*  s_sel  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes);
  int32_t*  s_sub  = reinterpret_cast<int32_t*>(smem_raw + kQsaHistBytes + 2048);
  uint32_t* s_meta = reinterpret_cast<uint32_t*>(smem_raw + kQsaHistBytes + 2048 + kQsaHistSub * 2048);

  uint4* h4 = reinterpret_cast<uint4*>(s_hist);
  for (int i = tid; i < (kQsaHistBins >> 2); i += 256) h4[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < 16) s_meta[tid] = 0u;
  __syncthreads();

  const uint16_t* row = qsa_scores_u16 + static_cast<size_t>(m_loc) * score_stride;
  for (int b = tid; b < n_blks; b += 256) {
    const uint32_t u = static_cast<uint32_t>(__ldg(row + b));
    if (u != 0u) atomicAdd(&s_hist[u >> kQsaHistShift], 1u);
  }
  __syncthreads();

  {
    const int base = tid * kQsaHistBinsPerThr;
    uint32_t s = 0u;
    #pragma unroll 8
    for (int k = 0; k < kQsaHistBinsPerThr; ++k) {
      if (base + k > 0) s += s_hist[base + k];
    }
    s_sub[tid] = static_cast<int32_t>(s);
  }
  __syncthreads();

  if (tid == 0) {
    uint32_t cum = 0u;
    int grp_hit = -1;
    for (int g = 255; g >= 0; --g) {
      const uint32_t gc = static_cast<uint32_t>(s_sub[g]);
      if (cum + gc >= static_cast<uint32_t>(kQsaTopkBlks)) { grp_hit = g; break; }
      cum += gc;
    }
    uint32_t b0 = 0u;
    if (grp_hit >= 0) {
      const int hi = grp_hit * kQsaHistBinsPerThr + kQsaHistBinsPerThr - 1;
      const int lo = max(1, grp_hit * kQsaHistBinsPerThr);
      for (int i = hi; i >= lo; --i) {
        const uint32_t c = s_hist[i];
        if (cum + c >= static_cast<uint32_t>(kQsaTopkBlks)) { b0 = static_cast<uint32_t>(i); break; }
        cum += c;
      }
    }
    s_meta[0] = b0;
    s_meta[1] = static_cast<uint32_t>(kQsaTopkBlks) - cum;
  }
  __syncthreads();

  const uint32_t bin0  = s_meta[0];
  const uint32_t need0 = s_meta[1];
  const uint32_t u_lo  = (bin0 << kQsaHistShift);
  const uint32_t u_hi  = u_lo | static_cast<uint32_t>(kQsaHistSub - 1);
  for (int b = tid; b < n_blks; b += 256) {
    const uint32_t u = static_cast<uint32_t>(__ldg(row + b));
    if (u > u_hi) {
      const uint32_t po = atomicAdd(&s_meta[2], 1u);
      if (po < static_cast<uint32_t>(kQsaTopkBlks)) s_sel[po] = b;
    } else if (u >= u_lo) {
      const uint32_t sub = u_hi - u;
      const uint32_t po = atomicAdd(&s_meta[3 + sub], 1u);
      if (po < need0) s_sub[sub * kQsaTopkBlks + po] = b;
    }
  }
  __syncthreads();

  uint32_t dst_off = min(s_meta[2], static_cast<uint32_t>(kQsaTopkBlks));
  uint32_t rem_need = (dst_off < static_cast<uint32_t>(kQsaTopkBlks)) ? (static_cast<uint32_t>(kQsaTopkBlks) - dst_off) : 0u;
  #pragma unroll
  for (int sub = 0; sub < kQsaHistSub; ++sub) {
    const uint32_t take = min(s_meta[3 + sub], rem_need);
    for (uint32_t i = static_cast<uint32_t>(tid); i < take; i += 256u) {
      if (dst_off + i < static_cast<uint32_t>(kQsaTopkBlks)) {
        s_sel[dst_off + i] = s_sub[sub * kQsaTopkBlks + i];
      }
    }
    dst_off += take;
    rem_need -= take;
  }
  __syncthreads();

  // Ascending bitonic sort of 512 selected block indices for coalesced KV reads
  for (int k = 2; k <= kQsaTopkBlks; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int mask = j - 1;
      const int i = ((tid & ~mask) << 1) | (tid & mask);
      const int ixj = i | j;
      const int32_t a = s_sel[i], b = s_sel[ixj];
      if (((i & k) == 0) ? (a > b) : (a < b)) { s_sel[i] = b; s_sel[ixj] = a; }
      __syncthreads();
    }
  }

  int32_t* dst = sel_blks + static_cast<size_t>(m) * kQsaTopkBlks;
  dst[tid] = s_sel[tid];
  dst[tid + 256] = s_sel[tid + 256];
  if (tid == 0) n_sel[m] = kQsaTopkBlks;
}

// 8. Coarse GQA QSA FlashAttention over NVFP4 KV (8 warps = 8 Q-heads sharing 1 KV head!)
// Grid: dim3(M_c, Hkv=2), Block: 256
__global__ __launch_bounds__(256)
void k_photon_coarse_qsa_attn_nvfp4(
    const float* __restrict__ q_rot,            // [M_c, Hq, 256]
    const float* __restrict__ q_full_f32,       // [M_c, Hq, 512] (gate at +256)
    const __nv_bfloat16* __restrict__ q_full_bf,
    const uint8_t* __restrict__ kv_k_sl,        // slot-layer base [max_ctx, Hkv, 128]
    const uint8_t* __restrict__ kv_v_sl,
    const uint8_t* __restrict__ kv_ksc_sl,      // [max_ctx, Hkv, 16]
    const uint8_t* __restrict__ kv_vsc_sl,
    const float* __restrict__ kv_ks_sl,         // [max_ctx, Hkv]
    const float* __restrict__ kv_vs_sl,
    const int32_t* __restrict__ sel_blks,       // [M_c, 512]
    const int32_t* __restrict__ n_sel,          // [M_c] (-1 => dense)
    float* __restrict__ ctx_out,                // [M_c, Hq, 256]
    __half* __restrict__ ctx_out_f16,           // optional FP16 mirror
    int32_t base_pos, int32_t M_c, int32_t Hq, int32_t Hkv,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    int32_t query_stride = 8) {
  constexpr int HD = 256;
  const int m   = static_cast<int>(blockIdx.x);
  const int hkv = static_cast<int>(blockIdx.y);
  if (m >= M_c || hkv >= Hkv) return;

  const int G    = Hq / Hkv; // 8
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5; // 0..7 -> Q head offset g
  const int lane = tid & 31; // 8 dims/lane -> d = lane*8 .. lane*8+7
  const int d0   = lane * 8;
  const int hq   = hkv * G + wid;

  const int32_t vis_blks = (base_pos + (m + 1) * query_stride) >> 2;
  const int32_t ns = (n_sel != nullptr) ? n_sel[m] : -1;
  const bool dense = (ns < 0);
  const int32_t n_iter_blks = dense ? vis_blks : ns;
  const int32_t* my_sel = (sel_blks != nullptr) ? (sel_blks + static_cast<size_t>(m) * kQsaTopkBlks) : nullptr;

  float qv[8] = {};
  if (wid < G) {
    const float* qp = q_rot + static_cast<size_t>(m) * (Hq * HD) + static_cast<size_t>(hq) * HD + d0;
    const float4 qa = *reinterpret_cast<const float4*>(qp);
    const float4 qb = *reinterpret_cast<const float4*>(qp + 4);
    qv[0]=qa.x; qv[1]=qa.y; qv[2]=qa.z; qv[3]=qa.w;
    qv[4]=qb.x; qv[5]=qb.y; qv[6]=qb.z; qv[7]=qb.w;
  }

  float o_acc[8] = {};
  float m_run = -1e30f;
  float l_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;
  const float scale = rsqrtf(static_cast<float>(HD));

  __shared__ float s_K[4][HD];
  __shared__ float s_V[4][HD];

  for (int32_t bi = 0; bi < n_iter_blks; ++bi) {
    const int32_t blk = dense ? bi : __ldg(my_sel + bi);
    const int32_t pos0 = blk << 2;

    // All 256 threads cooperatively dequantize 4 tokens x 256 dims of NVFP4 K & V into SMEM!
    const int d = tid;
    const int b16 = d >> 4;
    const int byte_i = d >> 1;
    const int hi_nib = d & 1;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
      const size_t tk_h = static_cast<size_t>(pos0 + t) * Hkv + hkv;
      const float ks = fp8_e4m3_to_fp32(__ldg(kv_ksc_sl + tk_h * 16 + b16)) * __ldg(kv_ks_sl + tk_h);
      const float vs = fp8_e4m3_to_fp32(__ldg(kv_vsc_sl + tk_h * 16 + b16)) * __ldg(kv_vs_sl + tk_h);
      const uint8_t kb = __ldg(kv_k_sl + tk_h * 128 + byte_i);
      const uint8_t vb = __ldg(kv_v_sl + tk_h * 128 + byte_i);
      s_K[t][d] = e2m1_nibble_to_fp32(hi_nib ? (kb >> 4) : (kb & 0x0Fu)) * ks;
      s_V[t][d] = e2m1_nibble_to_fp32(hi_nib ? (vb >> 4) : (vb & 0x0Fu)) * vs;
    }
    __syncthreads();

    if (wid < G) {
      float sc[4];
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float4 ka = *reinterpret_cast<const float4*>(&s_K[t][d0]);
        const float4 kb = *reinterpret_cast<const float4*>(&s_K[t][d0 + 4]);
        float dot = qv[0]*ka.x + qv[1]*ka.y + qv[2]*ka.z + qv[3]*ka.w
                  + qv[4]*kb.x + qv[5]*kb.y + qv[6]*kb.z + qv[7]*kb.w;
        sc[t] = warp_reduce_sum(dot) * scale;
      }
      const float m_blk = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
      const float m_new = fmaxf(m_run, m_blk);
      if (m_run > -1e29f) {
        const float alpha = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_run - m_new, &ex, &tl);
        l_run *= alpha;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;
      }
      #pragma unroll
      for (int t = 0; t < 4; ++t) {
        const float w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, sc[t] - m_new, &ex, &tl);
        l_run += w;
        const float4 va = *reinterpret_cast<const float4*>(&s_V[t][d0]);
        const float4 vb = *reinterpret_cast<const float4*>(&s_V[t][d0 + 4]);
        o_acc[0] = fmaf(w, va.x, o_acc[0]); o_acc[1] = fmaf(w, va.y, o_acc[1]);
        o_acc[2] = fmaf(w, va.z, o_acc[2]); o_acc[3] = fmaf(w, va.w, o_acc[3]);
        o_acc[4] = fmaf(w, vb.x, o_acc[4]); o_acc[5] = fmaf(w, vb.y, o_acc[5]);
        o_acc[6] = fmaf(w, vb.z, o_acc[6]); o_acc[7] = fmaf(w, vb.w, o_acc[7]);
      }
      m_run = m_new;
    }
    __syncthreads();
  }

  if (wid < G) {
    const float inv_l = (l_run > 1e-20f) ? (1.0f / l_run) : 0.0f;
    const size_t g_off = static_cast<size_t>(m) * (Hq * 2 * HD) + static_cast<size_t>(hq) * (2 * HD) + HD + d0;
    const size_t o_off = static_cast<size_t>(m) * (Hq * HD) + static_cast<size_t>(hq) * HD + d0;
    float out8[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float gv = q_full_bf ? __bfloat162float(q_full_bf[g_off + i]) : q_full_f32[g_off + i];
      const float sg = eval_sigmoid(is_neutr, tbl, gv, &ex, &tl);
      out8[i] = (o_acc[i] * inv_l) * sg;
    }
    if (ctx_out_f16) {
      __half* dst_h = ctx_out_f16 + o_off;
      #pragma unroll
      for (int i = 0; i < 8; ++i) dst_h[i] = __float2half_rn(out8[i]);
    } else {
      float* dst_f = ctx_out + o_off;
      *reinterpret_cast<float4*>(dst_f)     = make_float4(out8[0], out8[1], out8[2], out8[3]);
      *reinterpret_cast<float4*>(dst_f + 4) = make_float4(out8[4], out8[5], out8[6], out8[7]);
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_ATTN_SOFTMAX_GATE);
}

// 9. Stage-3a Score-Weighted QSA Block Excess Probe Accumulator:
//    Tallies row-max-normalized QSA score (sc_f / max(row_max, 1e-3f)) for each top-512 selected
//    block in [blk_lo, blk_hi) across tail probe groups [g_start .. n_groups), eliminating scale
//    mismatch across the 10 QSA layers and amplifying needle hits over filler blocks.
// Grid: n_groups_cur, Block: 256
__global__ __launch_bounds__(256)
void k_photon_probe_blk_excess(
    const int32_t* __restrict__ sel_blks,      // [n_groups_cur, 512] (already offset by g_off)
    const int32_t* __restrict__ n_sel,         // [n_groups_cur] (already offset by g_off)
    const uint16_t* __restrict__ qsa_scores_u, // [n_groups_cur or m_cur, score_stride] (nullable)
    float* __restrict__ blk_excess,            // [max_blks]
    int32_t score_stride,
    int32_t n_groups_cur, int32_t g_off, int32_t g_start,
    int32_t blk_lo, int32_t blk_hi,
    int32_t unpooled_grp = 0, int32_t grp_tok = 10, int32_t m_cur = 0) {
  const int g_loc = static_cast<int>(blockIdx.x);
  const int g_global = g_off + g_loc;
  if (g_loc >= n_groups_cur || g_global < g_start) return;
  const int32_t ns = n_sel[g_loc];
  if (ns <= 0) return;

  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int32_t* row = sel_blks + static_cast<size_t>(g_loc) * kQsaTopkBlks;

  auto get_sc = [&](int32_t b) -> float {
    if (qsa_scores_u == nullptr || b < 0 || b >= score_stride) return 1.0f;
    if (!unpooled_grp) {
      const uint16_t u = __ldg(qsa_scores_u + static_cast<size_t>(g_loc) * score_stride + b);
      return __half2float(__ushort_as_half(u));
    }
    const int m0 = g_loc * grp_tok;
    const int m1 = min(m_cur, m0 + grp_tok);
    uint16_t mx = 0u;
    for (int mt = m0; mt < m1; ++mt) {
      const uint16_t u = __ldg(qsa_scores_u + static_cast<size_t>(mt) * score_stride + b);
      if (u > mx) mx = u;
    }
    return __half2float(__ushort_as_half(mx));
  };

  const int32_t b0 = (tid < ns) ? row[tid] : -1;
  const int32_t b1 = (tid + 256 < ns) ? row[tid + 256] : -1;
  const float sc0 = (b0 >= 0) ? get_sc(b0) : 0.0f;
  const float sc1 = (b1 >= 0) ? get_sc(b1) : 0.0f;

  float mx = fmaxf(sc0, sc1);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }
  __shared__ float s_mx[8];
  if (lane == 0) s_mx[wid] = mx;
  __syncthreads();
  if (tid == 0) {
    float m_all = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) m_all = fmaxf(m_all, s_mx[w]);
    s_mx[0] = (qsa_scores_u != nullptr) ? (1.0f / fmaxf(m_all, 1e-3f)) : 1.0f;
  }
  __syncthreads();
  const float inv_max = s_mx[0];

  if (b0 >= blk_lo && b0 < blk_hi) {
    atomicAdd(blk_excess + b0, (qsa_scores_u != nullptr) ? (sc0 * inv_max) : 1.0f);
  }
  if (b1 >= blk_lo && b1 < blk_hi) {
    atomicAdd(blk_excess + b1, (qsa_scores_u != nullptr) ? (sc1 * inv_max) : 1.0f);
  }
}

// 9b. Bottom-Up Post-L2 48-Token Tile Signature Pooler (2048 -> 512 L2-normalized FP16)
//     + Optional Free Per-Tile L2 Token-Transition Anomaly / Surprise Spike Score:
//       anom[t] = (max_{i=1..47} (1 - cos(h_i, h_{i-1}))) * (max_{i=0..47} ||h_i - mean_tile||^2 / ||mean_tile||^2)
// Grid: n_win_tiles (= win / 48), Block: 256 (each thread handles 8 input dims -> 2 output dims)
__global__ __launch_bounds__(256)
void k_photon_pool_tile48_sigs(
    const __half* __restrict__ h_bar, // [n_win_tiles * 48, 2048] FP16
    __half* __restrict__ sig_out,     // [n_win_tiles, 512] FP16
    int32_t n_win_tiles,
    float* __restrict__ anom_out = nullptr) { // [n_win_tiles] FP32 (nullable; nullptr disables anomaly pass)
  constexpr int D = 2048;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile >= n_win_tiles) return;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int d0   = tid * 8;
  const int t0   = tile * 48;

  __shared__ float s_red[8];
  __shared__ float s_red2[8];
  __shared__ float s_mean_sq;

  float acc0 = 0.0f, acc1 = 0.0f;
  float sum_h[8] = {};
  float prev_h[8] = {};
  float prev_norm2 = 0.0f;
  float max_trans = 0.0f;

  for (int dt = 0; dt < 48; ++dt) {
    const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
        h_bar + static_cast<size_t>(t0 + dt) * D + d0));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
    acc0 += f0.x + f0.y + f1.x + f1.y;
    acc1 += f2.x + f2.y + f3.x + f3.y;

    if (anom_out != nullptr) {
      const float cur[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
      float sq_i = 0.0f;
      float dp_i = 0.0f;
      #pragma unroll
      for (int j = 0; j < 8; ++j) {
        sum_h[j] += cur[j];
        sq_i += cur[j] * cur[j];
        if (dt > 0) dp_i += cur[j] * prev_h[j];
        prev_h[j] = cur[j];
      }
      sq_i = warp_reduce_sum(sq_i);
      dp_i = warp_reduce_sum(dp_i);
      if (lane == 0) {
        s_red[wid]  = sq_i;
        s_red2[wid] = dp_i;
      }
      __syncthreads();
      if (tid == 0) {
        float cur_n2 = 0.0f, cur_dp = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
          cur_n2 += s_red[w];
          cur_dp += s_red2[w];
        }
        if (dt > 0) {
          const float denom = sqrtf(fmaxf(cur_n2 * prev_norm2, 1e-12f));
          const float cs = fminf(1.0f, fmaxf(-1.0f, cur_dp / denom));
          const float tr = 1.0f - cs;
          if (tr > max_trans) max_trans = tr;
        }
        prev_norm2 = cur_n2;
      }
      __syncthreads();
    }
  }

  float sq = warp_reduce_sum(acc0 * acc0 + acc1 * acc1);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    const float tot = s_red[0]+s_red[1]+s_red[2]+s_red[3]+s_red[4]+s_red[5]+s_red[6]+s_red[7];
    s_red[0] = rsqrtf(tot + 1e-8f);
  }
  __syncthreads();
  const float inv = s_red[0];

  __half* dst = sig_out + static_cast<size_t>(tile) * 512 + tid * 2;
  dst[0] = __float2half_rn(acc0 * inv);
  dst[1] = __float2half_rn(acc1 * inv);

  if (anom_out != nullptr) {
    constexpr float inv48 = 1.0f / 48.0f;
    float mean_h[8];
    float msq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      mean_h[j] = sum_h[j] * inv48;
      msq += mean_h[j] * mean_h[j];
    }
    msq = warp_reduce_sum(msq);
    if (lane == 0) s_red[wid] = msq;
    __syncthreads();
    if (tid == 0) {
      float tot_m = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) tot_m += s_red[w];
      s_mean_sq = fmaxf(tot_m, 1e-6f);
    }
    __syncthreads();

    float max_dev_sq = 0.0f;
    for (int dt = 0; dt < 48; ++dt) {
      const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
          h_bar + static_cast<size_t>(t0 + dt) * D + d0));
      const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
      const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
      const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
      const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
      const float d0v = f0.x - mean_h[0], d1v = f0.y - mean_h[1];
      const float d2v = f1.x - mean_h[2], d3v = f1.y - mean_h[3];
      const float d4v = f2.x - mean_h[4], d5v = f2.y - mean_h[5];
      const float d6v = f3.x - mean_h[6], d7v = f3.y - mean_h[7];
      float dsq = d0v*d0v + d1v*d1v + d2v*d2v + d3v*d3v + d4v*d4v + d5v*d5v + d6v*d6v + d7v*d7v;
      dsq = warp_reduce_sum(dsq);
      if (lane == 0) s_red[wid] = dsq;
      __syncthreads();
      if (tid == 0) {
        float tot_d = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot_d += s_red[w];
        if (tot_d > max_dev_sq) max_dev_sq = tot_d;
      }
      __syncthreads();
    }
    if (tid == 0) {
      anom_out[tile] = max_trans * (max_dev_sq / s_mean_sq);
    }
  }
}

// 9c. Exact Top-8 Non-Adjacent Cosine Novelty Scorer over FP16-TC Similarity Matrix
//     nov_out[r] = 1.0f - mean(top8 cos(tile gt, tile c) for |c - gt| > 1)
// Grid: t_cur, Block: 256
__global__ __launch_bounds__(256)
void k_photon_knn8_novelty_score(
    const float* __restrict__ sim_mat, // [t_cur, n_tiles] FP32 row-major
    float* __restrict__ nov_out,       // [t_cur] FP32
    int32_t t0, int32_t t_cur, int32_t n_tiles) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= t_cur) return;
  const int gt   = t0 + r;
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const float* sim_row = sim_mat + static_cast<size_t>(r) * n_tiles;

  float lt[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) lt[k] = -2.0f;

  for (int c = tid; c < n_tiles; c += 256) {
    if (c >= gt - 1 && c <= gt + 1) continue;
    const float v = __ldg(sim_row + c);
    if (v > lt[7]) {
      int pos = 7;
      while (pos > 0 && v > lt[pos - 1]) {
        lt[pos] = lt[pos - 1];
        --pos;
      }
      lt[pos] = v;
    }
  }

  __shared__ float s_wv[8];
  __shared__ int   s_wi[8];
  __shared__ int   s_win;
  __shared__ float s_wval;

  int ptr = 0;
  float sum8 = 0.0f;
  int cnt8 = 0;
  for (int k = 0; k < 8; ++k) {
    float bv = (ptr < 8) ? lt[ptr] : -2.0f;
    int bi = tid;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float mv = -2.0f;
      int mi = -1;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_wv[w] > mv || (s_wv[w] == mv && s_wi[w] < mi)) { mv = s_wv[w]; mi = s_wi[w]; }
      }
      s_wval = mv;
      s_win  = mi;
    }
    __syncthreads();
    if (s_wval > -1.5f) {
      if (tid == 0) { sum8 += s_wval; cnt8 += 1; }
      if (tid == s_win) ptr += 1;
    }
    __syncthreads();
  }
  if (tid == 0) {
    nov_out[r] = (cnt8 > 0) ? (1.0f - sum8 / static_cast<float>(cnt8)) : 0.0f;
  }
}

// 10. Type Conversion & Teacher Capture Helpers
__global__ __launch_bounds__(256)
void k_photon_bf16_to_f16(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(__bfloat162float(src[i]));
}

__global__ __launch_bounds__(256)
void k_photon_f16_to_bf16(const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16(__half2float(src[i]));
}

__global__ __launch_bounds__(256)
void k_photon_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n) dst[i] = __float2half_rn(fminf(fmaxf(src[i], -65504.0f), 65504.0f));
}

// Extract raw QSA IdxK [M, 128] FP16 from d_qsa_qk [M, 640] FP32 (cols 512..639)
__global__ __launch_bounds__(128)
void k_photon_extract_idxk_f16(const float* __restrict__ qsa_qk, __half* __restrict__ dst, int32_t M) {
  const int m = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (m >= M || d >= 128) return;
  const float v = qsa_qk[static_cast<size_t>(m) * 640 + 512 + d];
  dst[static_cast<size_t>(m) * 128 + d] = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

// Pack GDN beta [M, Hv] | alpha [M, Hv] -> [M, 2*Hv] FP32
__global__ __launch_bounds__(64)
void k_photon_pack_ba_f32(const float* __restrict__ beta, const float* __restrict__ alpha,
                          float* __restrict__ dst, int32_t M, int32_t Hv) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  for (int c = static_cast<int>(threadIdx.x); c < 2 * Hv; c += 64) {
    dst[static_cast<size_t>(m) * (2 * Hv) + c] = (c < Hv)
        ? beta[static_cast<size_t>(m) * Hv + c]
        : alpha[static_cast<size_t>(m) * Hv + (c - Hv)];
  }
}

// 10b. Stage-2 Teacher Query Probe Gather (deterministic positions spanning [N/8 .. N-1], ending at N-1)
__host__ __device__ __forceinline__ int32_t photon_q_probe_pos(int32_t i, int32_t P, int32_t N) {
  if (N <= 1) return 0;
  if (P <= 1) return N - 1;
  const int32_t lo = N >> 3;
  const int32_t span = (N - 1) - lo;
  const int32_t pos = lo + static_cast<int32_t>((static_cast<int64_t>(i) * span) / (P - 1));
  return (pos < N) ? pos : (N - 1);
}

__global__ __launch_bounds__(256)
void k_photon_gather_q_probes_f32_to_f16(
    const float* __restrict__ q_rot, // [M, D] FP32 (D = Hq * hd = 4096)
    __half* __restrict__ dst,        // [P, D] FP16
    int32_t M, int32_t P, int32_t D) {
  const int p = static_cast<int>(blockIdx.y);
  if (p >= P) return;
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= D) return;
  const int32_t pos = photon_q_probe_pos(p, P, M);
  const float v = q_rot[static_cast<size_t>(pos) * D + d];
  dst[static_cast<size_t>(p) * D + d] = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
}

__global__ __launch_bounds__(256)
void k_photon_gather_idxq_probes_f16(
    const __half* __restrict__ idxq_rot, // [M, 512] FP16 (4 heads * 128)
    __half* __restrict__ dst,            // [P, 512] FP16
    int32_t M, int32_t P) {
  const int p = static_cast<int>(blockIdx.y);
  if (p >= P) return;
  const int d = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (d >= 512) return;
  const int32_t pos = photon_q_probe_pos(p, P, M);
  dst[static_cast<size_t>(p) * 512 + d] = idxq_rot[static_cast<size_t>(pos) * 512 + d];
}

inline void launch_photon_teacher_capture_q_probes(
    const PhotonTeacherHook& th,
    int32_t fi, int32_t M, int32_t Hq, int32_t hd,
    const float* d_attn_qrot,
    const __half* d_qsa_qrot,
    cudaStream_t stream) {
  if (th.n_q_probes <= 0 || th.d_cap_f16 == nullptr) return;
  const int32_t P = th.n_q_probes;
  if (th.h_qsa_q_ex_f16 != nullptr && d_attn_qrot != nullptr) {
    const int32_t D = Hq * hd;
    const size_t n_elems = static_cast<size_t>(P) * static_cast<size_t>(D);
    k_photon_gather_q_probes_f32_to_f16<<<dim3((D + 255) / 256, P), 256, 0, stream>>>(
        d_attn_qrot, th.d_cap_f16, M, P, D);
    (void)cudaStreamSynchronize(stream);
    (void)cudaMemcpy(th.h_qsa_q_ex_f16 + static_cast<size_t>(fi) * n_elems,
                     th.d_cap_f16, n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
  }
  if (th.h_qsa_idxq_ex_f16 != nullptr && d_qsa_qrot != nullptr) {
    const size_t n_elems = static_cast<size_t>(P) * 512ULL;
    k_photon_gather_idxq_probes_f16<<<dim3(2, P), 256, 0, stream>>>(
        d_qsa_qrot, th.d_cap_f16, M, P);
    (void)cudaStreamSynchronize(stream);
    (void)cudaMemcpy(th.h_qsa_idxq_ex_f16 + static_cast<size_t>(fi) * n_elems,
                     th.d_cap_f16, n_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
  }
}

// 11. Host Launcher: Post-L2 Chunker (C=4 or C=8), supports sub-chunking via tok_off (multiple of C)
inline void launch_photon_chunk_post_l2(
    const PhotonAdapter& ph,
    const float* d_res_hc, // [sub_toks, 4, 2048] FP32
    int32_t sub_toks,
    int32_t tok_off,
    cublasHandle_t cublas,
    cudaStream_t stream,
    float* d_subwin_rmsloss = nullptr) {
  const int32_t C = static_cast<int32_t>(ph.hdr.compress_factor);
  const int32_t M_c = sub_toks / C;
  __half* dst_hbar = ph.d_hbar + static_cast<size_t>(tok_off) * 2048;
  float* dst_coarse = ph.d_coarse + static_cast<size_t>(tok_off / C) * (4 * 2048);
  if (C == 4) {
    k_photon_collapse_rmspool<4, true><<<M_c, 256, 0, stream>>>(
        d_res_hc, ph.collapse_w, ph.gate_pos_bias, dst_hbar, dst_coarse, M_c, d_subwin_rmsloss, tok_off);
  } else {
    k_photon_collapse_rmspool<8, true><<<M_c, 256, 0, stream>>>(
        d_res_hc, ph.collapse_w, ph.gate_pos_bias, dst_hbar, dst_coarse, M_c, d_subwin_rmsloss, tok_off);
  }
  (void)cublas;
}

// 11b. Zero-Replay C=4 Re-Pool Launcher: when sub_cap >= win, d_res_hc STILL holds all post-L2 states!
//      Re-pools [win, 4, 2048] -> d_coarse [win/4, 4, 2048] + d_hbar [win, 2048] in ~0.1ms (ZERO L0..L2 replay!)
inline void launch_photon_repool_c4_from_streams(
    const PhotonAdapter& ph,
    const float* d_res_hc, // [win, 4, 2048] FP32 still intact from Stage-1!
    int32_t win,
    cudaStream_t stream) {
  const int32_t M_c4 = win / 4;
  k_photon_collapse_rmspool<4, true><<<M_c4, 256, 0, stream>>>(
      d_res_hc, ph.c4_weights.collapse_w, ph.c4_weights.gate_pos_bias,
      ph.d_hbar, ph.d_coarse, M_c4, nullptr, 0);
}

// 12. Host Launcher: Mode-A Exact-Position Skip-KV Writer into Native NVFP4 KV + QSA blk_k (C=4 or C=8)
inline void launch_photon_skip_kv_nvfp4(
    const PhotonAdapter& ph,
    int32_t qsa_ord,
    const float* k_coarse_f32,
    const float* v_coarse_f32,
    const __nv_bfloat16* k_coarse_bf,
    const __nv_bfloat16* v_coarse_bf,
    const float* idx_qk_coarse,
    const float* k_norm_w,
    const float* idx_k_norm_w,
    uint8_t* kv_k_pool, uint8_t* kv_v_pool,
    uint8_t* kv_ksc_pool, uint8_t* kv_vsc_pool,
    float* kv_ks_pool, float* kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    __half* blk_sl,
    int32_t slot, int32_t Hkv, int32_t hd, int32_t rotary_dim,
    float rope_theta, float eps, float yarn_factor, float orig_max_pos,
    const float* d_b_yarn_ptr,
    int32_t base_pos, int32_t M_c,
    cublasHandle_t cublas, cudaStream_t stream) {
  const auto& skip = ph.qsa_skip[qsa_ord];
  const int32_t C = static_cast<int32_t>(ph.hdr.compress_factor);
  const int32_t N_tok = M_c * C;
  const int32_t SH = skip.skip_hidden;
  const int32_t T_TILE = 1024; // multiple of 8 & 4; fits preallocated scratch!
  const float one = 1.0f, zero = 0.0f;
  cublasSetStream(cublas, stream);

  for (int32_t off = 0; off < N_tok; off += T_TILE) {
    const int32_t cur = std::min(T_TILE, N_tok - off);
    if (skip.is_v3) {
      if (C == 4) {
        k_photon_skip_v3_conv_diff_rmsnorm<4><<<cur, 256, 0, stream>>>(
            ph.d_hbar, skip.conv_w, skip.diff_w, skip.norm_w, skip.pos_bias,
            ph.d_skip_xn, off, cur, eps);
      } else {
        k_photon_skip_v3_conv_diff_rmsnorm<8><<<cur, 256, 0, stream>>>(
            ph.d_hbar, skip.conv_w, skip.diff_w, skip.norm_w, skip.pos_bias,
            ph.d_skip_xn, off, cur, eps);
      }
    } else {
      k_photon_rmsnorm_f16_rows<<<cur, 256, 0, stream>>>(
          ph.d_hbar + static_cast<size_t>(off) * 2048, skip.norm_w, ph.d_skip_xn, cur, eps);
    }

    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 SH, cur, 2048,
                 &one, skip.w1, CUDA_R_16F, 2048,
                 ph.d_skip_xn, CUDA_R_16F, 2048,
                 &zero, ph.d_skip_mid, CUDA_R_16F, SH,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    const size_t mid_n = static_cast<size_t>(cur) * static_cast<size_t>(SH);
    k_photon_silu_f16_inplace<<<static_cast<uint32_t>((mid_n + 255) / 256), 256, 0, stream>>>(
        ph.d_skip_mid, mid_n);

    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 1152, cur, SH,
                 &one, skip.w2, CUDA_R_16F, SH,
                 ph.d_skip_mid, CUDA_R_16F, SH,
                 &zero, ph.d_skip_out, CUDA_R_32F, 1152,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    const float* c_alpha = skip.is_v3 ? skip.coarse_alpha : nullptr;
    if (C == 4) {
      k_photon_skip_kv_store_nvfp4<4><<<dim3(cur, Hkv), 256, 0, stream>>>(
          k_coarse_f32, v_coarse_f32, k_coarse_bf, v_coarse_bf,
          ph.d_skip_out, k_norm_w, c_alpha,
          kv_k_pool, kv_v_pool, kv_ksc_pool, kv_vsc_pool, kv_ks_pool, kv_vs_pool,
          kv_seq_stride, layer_off, kv_bsc_seq_stride, bsc_layer_off, kv_sc_seq_stride, sc_layer_off,
          slot, Hkv, hd, rotary_dim, rope_theta, eps, yarn_factor, orig_max_pos, d_b_yarn_ptr,
          base_pos, off, cur);
      if (blk_sl && idx_qk_coarse && idx_k_norm_w) {
        k_photon_skip_idx_pool_store<4><<<cur / 4, 128, 0, stream>>>(
            idx_qk_coarse, ph.d_skip_out, idx_k_norm_w, c_alpha, blk_sl,
            rotary_dim, rope_theta, eps, yarn_factor, orig_max_pos,
            d_b_yarn_ptr ? (d_b_yarn_ptr + slot) : nullptr,
            base_pos, off, cur / 4);
      }
    } else {
      k_photon_skip_kv_store_nvfp4<8><<<dim3(cur, Hkv), 256, 0, stream>>>(
          k_coarse_f32, v_coarse_f32, k_coarse_bf, v_coarse_bf,
          ph.d_skip_out, k_norm_w, c_alpha,
          kv_k_pool, kv_v_pool, kv_ksc_pool, kv_vsc_pool, kv_ks_pool, kv_vs_pool,
          kv_seq_stride, layer_off, kv_bsc_seq_stride, bsc_layer_off, kv_sc_seq_stride, sc_layer_off,
          slot, Hkv, hd, rotary_dim, rope_theta, eps, yarn_factor, orig_max_pos, d_b_yarn_ptr,
          base_pos, off, cur);
      if (blk_sl && idx_qk_coarse && idx_k_norm_w) {
        k_photon_skip_idx_pool_store<8><<<cur / 4, 128, 0, stream>>>(
            idx_qk_coarse, ph.d_skip_out, idx_k_norm_w, c_alpha, blk_sl,
            rotary_dim, rope_theta, eps, yarn_factor, orig_max_pos,
            d_b_yarn_ptr ? (d_b_yarn_ptr + slot) : nullptr,
            base_pos, off, cur / 4);
      }
    }
  }
}

} // namespace strata

#endif // defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
