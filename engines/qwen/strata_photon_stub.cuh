// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_photon_stub.cuh — Zero-Overhead Fail-Closed Stub for Opt-In PHOTON v5
//
// Drop-in replacement for strata_photon_kernels.cuh (2,196 L) when
// STRATA_ENABLE_PHOTON_ENABLED == 0:
//
//   #if STRATA_ENABLE_PHOTON_ENABLED
//   #include "strata_photon_kernels.cuh"
//   #else
//   #include "strata_photon_stub.cuh"
//   #endif
//
// Design guarantees:
//   - Preserves exact namespace (strata), constants, struct names, field types,
//     method signatures, RAII ScopedWeightSelect, free launcher signatures, and
//     all 15 externally referenced __global__ k_photon_* kernel symbols on CUDA
//     so callers compile with zero #ifdef sprawl across the 11 external files.
//   - Fail-closed defaults: every loaded/active/enabled boolean defaults false,
//     decode_lazy defaults 0, anchor_owner_slot defaults -1, all VRAM counters
//     default 0, and every loader/allocator returns false/nullptr.
//   - Preserves all 11 qwen_cabi.h Photon exports (queries return 0 with zeroed
//     outputs; loaders return -1/-2; lazy tick returns 0; prefill falls back to
//     exact 0.0 KL prefill).
//   - Note for integration: qwen_devloop.cu cuda_extract_photon_teacher_v2() is
//     NOT gated by photon.loaded, so when switching qwen_engine_state.cuh to
//     this stub, guard cuda_extract_photon_teacher_v2() with
//     `#if STRATA_ENABLE_PHOTON_ENABLED ... #else return -1; #endif` so teacher
//     extraction fails closed instead of running no-op stub kernels.
//   - Precondition on CUDA builds (matching strata_photon_kernels.cuh):
//     neutr_splines.cuh (defining strata::FastSplineTables) is included before
//     this header (e.g. via qwen_device_tu.cu).
//   - On HIP/AMD (STRATA_GPU && STRATA_HIP_AMD), emits nothing (matching
//     strata_photon_kernels.cuh).
//   - On host-only C++17/C++20 builds (!STRATA_GPU), provides private opaque
//     stand-ins inside strata::photon_stub_detail so standalone unit tests
//     compile strictly without CUDA headers and without polluting global scope.
// =============================================================================
#pragma once

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
#  include <cuda_runtime.h>
#  include <cuda_fp16.h>
#  include <cuda_bf16.h>
#  include <cublas_v2.h>
#  include <cstddef>
#  include <cstdint>
#  include <vector>
#  define STRATA_PHOTON_STUB_ACTIVE_ 1
#  define STRATA_PHOTON_STUB_CUDA_   1
#elif !defined(STRATA_GPU)
#  include <cstddef>
#  include <cstdint>
#  include <vector>
#  define STRATA_PHOTON_STUB_ACTIVE_ 1
#  define STRATA_PHOTON_STUB_CUDA_   0
#else
#  define STRATA_PHOTON_STUB_ACTIVE_ 0
#  define STRATA_PHOTON_STUB_CUDA_   0
#endif

#if STRATA_PHOTON_STUB_ACTIVE_

namespace strata {

namespace photon_stub_detail {
#if STRATA_PHOTON_STUB_CUDA_
using half_t   = __half;
using bf16_t   = __nv_bfloat16;
using stream_t = cudaStream_t;
using event_t  = cudaEvent_t;
using cublas_t = cublasHandle_t;
#else
struct HostHalf { uint16_t raw = 0; };
struct HostBf16 { uint16_t raw = 0; };
struct HostStreamOpaque;
struct HostEventOpaque;
struct HostCublasOpaque;
using half_t   = HostHalf;
using bf16_t   = HostBf16;
using stream_t = HostStreamOpaque*;
using event_t  = HostEventOpaque*;
using cublas_t = HostCublasOpaque*;
#endif
}  // namespace photon_stub_detail

static constexpr int32_t kPhotonMaxGdnLayers = 32;
static constexpr int32_t kPhotonMaxQsaLayers = 16;
static constexpr int32_t kPhotonMaxWinToks   = 8160;
static constexpr int32_t kPhotonSubWinToks   = 1008;
static constexpr int32_t kPhotonMaxSubWins   = 16;
static constexpr int32_t kPhotonMaxSigTiles  = 32768;
static constexpr int32_t kPhotonLazyMaxSlots = 4;

struct PhotonHeader {
  char     magic[4]         = {};
  uint32_t version          = 0;
  uint32_t hidden_size      = 0;
  uint32_t num_streams      = 0;
  uint32_t compress_factor  = 0;
  uint32_t chunk_gate_dim   = 0;
  uint32_t chunk_refine_dim = 0;
  uint32_t skip_hidden_dim  = 0;
  uint32_t skip_out_dim     = 0;
  uint32_t num_gdn_layers   = 0;
  uint32_t num_qsa_layers   = 0;
};

struct PhotonGdnLayerGate {
  float* decay_mult = nullptr;
  float* beta_bias  = nullptr;
  float* v_scale    = nullptr;
  float* c_eff      = nullptr;
};

struct PhotonQsaSkipLayer {
  float* norm_w                       = nullptr;
  photon_stub_detail::half_t* w1      = nullptr;
  photon_stub_detail::half_t* w2      = nullptr;
  float* conv_w                       = nullptr;
  float* diff_w                       = nullptr;
  float* pos_bias                     = nullptr;
  float* coarse_alpha                 = nullptr;
  int32_t skip_hidden                 = 1024;
  bool is_v3                          = false;
};

struct PhotonTeacherHook {
  int32_t compress_factor = 8;
  int32_t n_toks          = 0;
  int32_t M_c             = 0;
  int32_t n_q_probes      = 0;
  bool    is_coarse_pass  = false;

  photon_stub_detail::half_t* d_hbar2_tmp  = nullptr;
  float*                      d_coarse_tmp = nullptr;
  photon_stub_detail::half_t* d_cap_f16    = nullptr;
  float*                      d_cap_ba_f32 = nullptr;

  uint16_t* h_qsa_k_ex_f16    = nullptr;
  uint16_t* h_qsa_v_ex_f16    = nullptr;
  uint16_t* h_qsa_idxk_ex_f16 = nullptr;
  uint16_t* h_qsa_kc_f16      = nullptr;
  uint16_t* h_qsa_vc_f16      = nullptr;
  uint16_t* h_qsa_idxkc_f16   = nullptr;
  uint16_t* h_gdn_qkv_c_f16   = nullptr;
  float*    h_gdn_ba_c_f32    = nullptr;
  uint16_t* h_qsa_q_ex_f16    = nullptr;
  uint16_t* h_qsa_idxq_ex_f16 = nullptr;
};

struct PhotonPassCtx {
  int32_t mode                                    = 0;
  int32_t slot_id                                 = 0;
  int32_t win_base_pos                            = 0;
  int32_t win_tokens                              = 0;
  int32_t compress_factor                         = 8;
  const photon_stub_detail::half_t* d_hbar2       = nullptr;
  float* d_blk_excess                             = nullptr;
  int32_t probe_blk_lo                            = 0;
  int32_t probe_blk_hi                            = 0;
  const photon_stub_detail::half_t* d_gdn_anchor  = nullptr;
  PhotonTeacherHook* teacher_hook                 = nullptr;
};

struct PhotonLazySlot {
  bool active              = false;
  int32_t comp_start       = 0;
  int32_t comp_end         = 0;
  int32_t prompt_start_pos = 0;
  int32_t decode_steps     = 0;
  int32_t triggers_used    = 0;
  std::vector<int32_t>                    prompt_toks;
  std::vector<uint8_t>                    h_exact_mask;
  std::vector<photon_stub_detail::half_t> h_gdn_anchor;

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
  bool loaded               = false;
  bool chunker_fast_rmspool = false;
  size_t weight_bytes       = 0;
  PhotonHeader hdr{};

  float*                      collapse_w       = nullptr;
  float*                      gate_norm_w      = nullptr;
  photon_stub_detail::half_t* gate_w1          = nullptr;
  photon_stub_detail::half_t* gate_w2          = nullptr;
  float*                      gate_pos_bias    = nullptr;
  float*                      refine_norm_w[4] = {};
  photon_stub_detail::half_t* refine_down[4]   = {};
  photon_stub_detail::half_t* refine_up[4]     = {};

  PhotonGdnLayerGate gdn_gates[kPhotonMaxGdnLayers]{};
  PhotonQsaSkipLayer qsa_skip[kPhotonMaxQsaLayers]{};

  std::vector<void*> allocs;

  void* alloc_w(size_t bytes) {
    (void)bytes;
    return nullptr;
  }

  void destroy() {
    allocs.clear();
    loaded = false;
    chunker_fast_rmspool = false;
    weight_bytes = 0;
    hdr = PhotonHeader{};
    collapse_w = nullptr;
    gate_norm_w = nullptr;
    gate_w1 = nullptr;
    gate_w2 = nullptr;
    gate_pos_bias = nullptr;
    for (int s = 0; s < 4; ++s) {
      refine_norm_w[s] = nullptr;
      refine_down[s] = nullptr;
      refine_up[s] = nullptr;
    }
    for (int32_t l = 0; l < kPhotonMaxGdnLayers; ++l) gdn_gates[l] = PhotonGdnLayerGate{};
    for (int32_t q = 0; q < kPhotonMaxQsaLayers; ++q) qsa_skip[q] = PhotonQsaSkipLayer{};
  }

  bool load_from_file(const char* hfp_path, bool require_c4, photon_stub_detail::stream_t stream) {
    (void)hfp_path;
    (void)require_c4;
    (void)stream;
    destroy();
    return false;
  }
};

struct PhotonAdapter {
  bool loaded               = false;
  bool c4_loaded            = false;
  bool chunker_fast_rmspool = false;
  int32_t threshold         = 8192;
  int32_t lazy_spans        = 32;
  int32_t front_anchor      = 1024;
  int32_t tail_exact        = 1536;
  float   adaptive_r_thresh = 0.0f;
  float   adaptive_r_c4     = 0.0f;
  int32_t decode_lazy       = 0;
  int32_t anchor_owner_slot = -1;
  size_t total_vram_bytes   = 0;
  size_t scratch_vram_bytes = 0;
  PhotonHeader hdr{};

  PhotonWeightSet primary_weights{};
  PhotonWeightSet c4_weights{};

  float*                      collapse_w       = nullptr;
  float*                      gate_norm_w      = nullptr;
  photon_stub_detail::half_t* gate_w1          = nullptr;
  photon_stub_detail::half_t* gate_w2          = nullptr;
  float*                      gate_pos_bias    = nullptr;
  float*                      refine_norm_w[4] = {};
  photon_stub_detail::half_t* refine_down[4]   = {};
  photon_stub_detail::half_t* refine_up[4]     = {};
  PhotonGdnLayerGate gdn_gates[kPhotonMaxGdnLayers]{};
  PhotonQsaSkipLayer qsa_skip[kPhotonMaxQsaLayers]{};

  photon_stub_detail::half_t* d_hbar            = nullptr;
  float*                      d_coarse          = nullptr;
  size_t                      d_coarse_cap_mc   = 0;
  size_t                      d_coarse_bytes    = 0;
  photon_stub_detail::half_t* d_skip_xn         = nullptr;
  photon_stub_detail::half_t* d_skip_mid        = nullptr;
  int32_t                     d_skip_mid_cap_sh = 0;
  size_t                      d_skip_mid_bytes  = 0;
  float*                      d_skip_out        = nullptr;
  photon_stub_detail::half_t* d_gdn_anchor      = nullptr;
  float*                      d_blk_excess      = nullptr;
  int32_t                     blk_excess_cap    = 0;

  photon_stub_detail::bf16_t* d_snap_gdn_S    = nullptr;
  float*                      d_snap_gdn_conv = nullptr;
  float*                      d_snap_ple_conv = nullptr;
  photon_stub_detail::half_t* d_snap_qsa_raw  = nullptr;
  float*                      d_ple_conv_zero = nullptr;
  float*                      d_gdn_conv_zero = nullptr;

  float*                      d_win_rmsloss    = nullptr;
  float*                      d_subwin_rmsloss = nullptr;
  float*                      h_subwin_rmsloss = nullptr;
  bool                        subwin_r_mapped  = false;
  photon_stub_detail::event_t ev_r_ready       = nullptr;

  photon_stub_detail::half_t* d_tile_sigs = nullptr;
  float*                      d_sim_mat   = nullptr;
  float*                      d_tile_nov  = nullptr;
  float*                      d_tile_anom = nullptr;

  uint8_t*       d_exact_blk_mask   = nullptr;
  uint32_t*      d_unexact_blk_hits = nullptr;
  PhotonLazySlot lazy_slots[kPhotonLazyMaxSlots]{};

  photon_stub_detail::half_t* d_chk_hbar_n = nullptr;
  photon_stub_detail::half_t* d_chk_gmid   = nullptr;
  float*                      d_chk_gout   = nullptr;
  photon_stub_detail::half_t* d_chk_rin    = nullptr;
  photon_stub_detail::half_t* d_chk_rmid   = nullptr;
  float*                      d_chk_rout   = nullptr;

  std::vector<void*> allocs;

  void apply_weight_set(const PhotonWeightSet& ws) {
    (void)ws;
  }

  struct ScopedWeightSelect {
    PhotonAdapter& ph;
    bool active_c4 = false;
    explicit ScopedWeightSelect(PhotonAdapter& adapter, bool use_c4) : ph(adapter) {
      (void)use_c4;
    }
    ~ScopedWeightSelect() {
      (void)ph;
    }
    ScopedWeightSelect(const ScopedWeightSelect&) = delete;
    ScopedWeightSelect& operator=(const ScopedWeightSelect&) = delete;
  };

  void recompute_vram_bytes() {
    total_vram_bytes = 0;
  }

  void* alloc_gpu(size_t bytes) {
    (void)bytes;
    return nullptr;
  }

  void destroy() {
    primary_weights.destroy();
    c4_weights.destroy();
    d_coarse = nullptr;
    d_coarse_cap_mc = 0;
    d_coarse_bytes = 0;
    d_skip_mid = nullptr;
    d_skip_mid_cap_sh = 0;
    d_skip_mid_bytes = 0;
    allocs.clear();
    ev_r_ready = nullptr;
    h_subwin_rmsloss = nullptr;
    d_subwin_rmsloss = nullptr;
    subwin_r_mapped = false;
    loaded = false;
    c4_loaded = false;
    chunker_fast_rmspool = false;
    decode_lazy = 0;
    anchor_owner_slot = -1;
    total_vram_bytes = 0;
    scratch_vram_bytes = 0;
    hdr = PhotonHeader{};
    collapse_w = nullptr;
    gate_norm_w = nullptr;
    gate_w1 = nullptr;
    gate_w2 = nullptr;
    gate_pos_bias = nullptr;
    for (int s = 0; s < 4; ++s) {
      refine_norm_w[s] = nullptr;
      refine_down[s] = nullptr;
      refine_up[s] = nullptr;
    }
    for (int32_t l = 0; l < kPhotonMaxGdnLayers; ++l) gdn_gates[l] = PhotonGdnLayerGate{};
    for (int32_t q = 0; q < kPhotonMaxQsaLayers; ++q) qsa_skip[q] = PhotonQsaSkipLayer{};
    d_hbar = nullptr;
    d_skip_xn = nullptr;
    d_skip_out = nullptr;
    d_gdn_anchor = nullptr;
    d_blk_excess = nullptr;
    blk_excess_cap = 0;
    d_snap_gdn_S = nullptr;
    d_snap_gdn_conv = nullptr;
    d_snap_ple_conv = nullptr;
    d_snap_qsa_raw = nullptr;
    d_ple_conv_zero = nullptr;
    d_gdn_conv_zero = nullptr;
    d_win_rmsloss = nullptr;
    d_tile_sigs = nullptr;
    d_sim_mat = nullptr;
    d_tile_nov = nullptr;
    d_tile_anom = nullptr;
    d_exact_blk_mask = nullptr;
    d_unexact_blk_hits = nullptr;
    d_chk_hbar_n = nullptr;
    d_chk_gmid = nullptr;
    d_chk_gout = nullptr;
    d_chk_rin = nullptr;
    d_chk_rmid = nullptr;
    d_chk_rout = nullptr;
    for (int32_t s = 0; s < kPhotonLazyMaxSlots; ++s) lazy_slots[s].clear();
  }

  bool load(const char* hfp_path, int32_t max_blks,
            size_t gdn_s_slot_elems, size_t gdn_c_slot_elems, size_t gdn_c_layer_elems,
            size_t ple_c_slot_elems, size_t qsa_raw_slot_elems,
            photon_stub_detail::stream_t stream) {
    (void)hfp_path;
    (void)max_blks;
    (void)gdn_s_slot_elems;
    (void)gdn_c_slot_elems;
    (void)gdn_c_layer_elems;
    (void)ple_c_slot_elems;
    (void)qsa_raw_slot_elems;
    (void)stream;
    destroy();
    return false;
  }

  bool load_c4(const char* hfp_c4_path, float adapt_r_c4_in, photon_stub_detail::stream_t stream) {
    (void)hfp_c4_path;
    (void)adapt_r_c4_in;
    (void)stream;
    c4_loaded = false;
    c4_weights.destroy();
    return false;
  }
};

// =============================================================================
// Host/Device Helper & Free Launcher No-Op Stubs
// =============================================================================

#if STRATA_PHOTON_STUB_CUDA_
__host__ __device__ __forceinline__ int32_t photon_q_probe_pos(int32_t i, int32_t P, int32_t N) {
  (void)i;
  (void)P;
  (void)N;
  return 0;
}
#else
inline int32_t photon_q_probe_pos(int32_t i, int32_t P, int32_t N) {
  (void)i;
  (void)P;
  (void)N;
  return 0;
}
#endif

inline void launch_photon_teacher_capture_q_probes(
    const PhotonTeacherHook& th,
    int32_t fi, int32_t M, int32_t Hq, int32_t hd,
    const float* d_attn_qrot,
    const photon_stub_detail::half_t* d_qsa_qrot,
    photon_stub_detail::stream_t stream) {
  (void)th;
  (void)fi;
  (void)M;
  (void)Hq;
  (void)hd;
  (void)d_attn_qrot;
  (void)d_qsa_qrot;
  (void)stream;
}

inline void launch_photon_chunk_post_l2(
    const PhotonAdapter& ph,
    const float* d_res_hc,
    int32_t sub_toks,
    int32_t tok_off,
    photon_stub_detail::cublas_t cublas,
    photon_stub_detail::stream_t stream,
    float* d_subwin_rmsloss = nullptr) {
  (void)ph;
  (void)d_res_hc;
  (void)sub_toks;
  (void)tok_off;
  (void)cublas;
  (void)stream;
  (void)d_subwin_rmsloss;
}

inline void launch_photon_repool_c4_from_streams(
    const PhotonAdapter& ph,
    const float* d_res_hc,
    int32_t win,
    photon_stub_detail::stream_t stream) {
  (void)ph;
  (void)d_res_hc;
  (void)win;
  (void)stream;
}

inline void launch_photon_skip_kv_nvfp4(
    const PhotonAdapter& ph,
    int32_t qsa_ord,
    const float* k_coarse_f32,
    const float* v_coarse_f32,
    const photon_stub_detail::bf16_t* k_coarse_bf,
    const photon_stub_detail::bf16_t* v_coarse_bf,
    const float* idx_qk_coarse,
    const float* k_norm_w,
    const float* idx_k_norm_w,
    uint8_t* kv_k_pool, uint8_t* kv_v_pool,
    uint8_t* kv_ksc_pool, uint8_t* kv_vsc_pool,
    float* kv_ks_pool, float* kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    photon_stub_detail::half_t* blk_sl,
    int32_t slot, int32_t Hkv, int32_t hd, int32_t rotary_dim,
    float rope_theta, float eps, float yarn_factor, float orig_max_pos,
    const float* d_b_yarn_ptr,
    int32_t base_pos, int32_t M_c,
    photon_stub_detail::cublas_t cublas,
    photon_stub_detail::stream_t stream) {
  (void)ph; (void)qsa_ord;
  (void)k_coarse_f32; (void)v_coarse_f32; (void)k_coarse_bf; (void)v_coarse_bf;
  (void)idx_qk_coarse; (void)k_norm_w; (void)idx_k_norm_w;
  (void)kv_k_pool; (void)kv_v_pool; (void)kv_ksc_pool; (void)kv_vsc_pool;
  (void)kv_ks_pool; (void)kv_vs_pool;
  (void)kv_seq_stride; (void)layer_off;
  (void)kv_bsc_seq_stride; (void)bsc_layer_off;
  (void)kv_sc_seq_stride; (void)sc_layer_off;
  (void)blk_sl; (void)slot; (void)Hkv; (void)hd; (void)rotary_dim;
  (void)rope_theta; (void)eps; (void)yarn_factor; (void)orig_max_pos;
  (void)d_b_yarn_ptr; (void)base_pos; (void)M_c;
  (void)cublas; (void)stream;
}

#if STRATA_PHOTON_STUB_CUDA_
// =============================================================================
// Empty __global__ Stubs for Externally Referenced k_photon_* Kernels (CUDA)
//
// Keeps all <<<...>>> launch sites and qwen_loader.cu cudaFuncSetAttribute()
// compiling cleanly with zero #ifdef sprawl in callers when Photon is disabled.
// Runtime entry points are fail-closed via photon.loaded == false (and
// cuda_extract_photon_teacher_v2() must be guarded with
// STRATA_ENABLE_PHOTON_ENABLED when switching qwen_engine_state.cuh to this stub).
// =============================================================================

template <int C, bool WRITE_HBAR = true>
__global__ void k_photon_collapse_rmspool(
    const float*, const float*, const float*,
    __half*, float*, int32_t,
    float* = nullptr, int32_t = 0) {}

template <bool IS_FP16, int C>
__global__ void k_photon_gdn_conv_silu_l2_c(
    const void*, const float*, const float*, const float*, void*,
    int32_t, int32_t, int32_t, int32_t, float,
    int32_t, FastSplineTables, float*, float*) {}

template <bool IS_FP16>
__global__ void k_photon_gdn_scale_v(
    void*, const float*, int32_t, int32_t, int32_t, int32_t) {}

template <int C>
__global__ void k_photon_coarse_q_rope(
    const float*, const __nv_bfloat16*, const float*, float*,
    int32_t, int32_t, int32_t,
    float, float, float, float, const float*, int32_t) {}

template <int C>
__global__ void k_photon_coarse_idx_q_rope(
    const float*, const float*, __half*,
    int32_t, float, float, float, float, const float*, int32_t) {}

__global__ void k_photon_coarse_qsa_score(
    const __half*, const __half*, uint16_t*,
    int32_t, int32_t, int32_t, int32_t = 8) {}

__global__ void k_photon_coarse_qsa_topk(
    const uint16_t*, int32_t*, int32_t*,
    int32_t, int32_t, int32_t, int32_t = 0, int32_t = 8) {}

__global__ void k_photon_coarse_qsa_attn_nvfp4(
    const float*, const float*, const __nv_bfloat16*,
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
    const float*, const float*,
    const int32_t*, const int32_t*,
    float*, __half*,
    int32_t, int32_t, int32_t, int32_t,
    int32_t, FastSplineTables, float*, float*,
    int32_t = 8) {}

__global__ void k_photon_probe_blk_excess(
    const int32_t*, const int32_t*, const uint16_t*, float*,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    int32_t = 0, int32_t = 10, int32_t = 0) {}

__global__ void k_photon_pool_tile48_sigs(
    const __half*, __half*, int32_t, float* = nullptr) {}

__global__ void k_photon_knn8_novelty_score(
    const float*, float*, int32_t, int32_t, int32_t) {}

__global__ void k_photon_bf16_to_f16(
    const __nv_bfloat16*, __half*, size_t) {}

__global__ void k_photon_f32_to_f16(
    const float*, __half*, size_t) {}

__global__ void k_photon_extract_idxk_f16(
    const float*, __half*, int32_t) {}

__global__ void k_photon_pack_ba_f32(
    const float*, const float*, float*, int32_t, int32_t) {}
#endif  // STRATA_PHOTON_STUB_CUDA_

}  // namespace strata

#endif  // STRATA_PHOTON_STUB_ACTIVE_

#undef STRATA_PHOTON_STUB_ACTIVE_
#undef STRATA_PHOTON_STUB_CUDA_
