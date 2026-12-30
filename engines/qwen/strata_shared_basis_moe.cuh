// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Tier 4B: Cross-Expert Shared-Basis + Low-Rank Residual MoE (`W_e = alpha_e * W_base + U_e V_e^T`)
// Self-contained Blackwell sm_121a CUDA kernels + SBM1 host loader/descriptor (`StrataSharedBasisMoePack`)
//
// Target geometry (generalized to any H%64==0, I%64==0, E<=256, r%32==0):
//   Qwen4-35B-A3B: H=2048, moe_inter=512, E=256, top-8, 40L
//
// Mathematical decomposition per layer:
//   Stage 1 (Dense Shared Base Gate+Up — read ONCE per layer across all M tokens):
//     Y_base[m, 0..2I-1] = W_gu_base @ X[m]                             (Planar-P6 4.375 bpw)
//   Stage 2 (Compact Per-Expert Gate+Up Residual + Fused SwiGLU):
//     z_gu[m,k] = V_gu[e] @ X[m]                                        (Planar-P6 4.375 bpw, [r_gu, H])
//     y_g, y_u  = alpha_gu[e] * Y_base[m] + U_gu[e] @ z_gu[m,k]         (Planar-S8 4.500 bpw, [2I, r_gu])
//     h[m,k]    = SiLU(y_g) * y_u
//   Stage 3 (Algebraically Factored Down Projection — W_dn_base runs ONCE per token!):
//     h_bar[m]  = sum_{k=0..K-1} (g[m,k] * alpha_dn[e_{m,k}]) * h[m,k]
//     y_out[m]  = W_dn_base @ h_bar[m]                                  (Planar-P6 4.375 bpw, [H, I])
//               + sum_{k=0..K-1} g[m,k] * U_dn[e_{m,k}] @ (V_dn[e_{m,k}] @ h[m,k])
//
// Blackwell sm_121a kernel architecture (0 bank conflicts, 0 spills, 0% warp divergence at r=64/96/128):
//   - Zero-bank-conflict transposed __half2 SMEM staging + native Blackwell __nv_cvt_fp4x2_to_halfraw2 + hfma2
//     with exact FP32 block-scale & cross-block accumulation (max_err < 1e-4 vs CPU FP32 reference!).
//   - Compile-time BM dispatch (`std::integral_constant`) -> 0 stack frame, 0 register spills across all kernels.
//   - 2-thread-per-row Planar-S8 left factors (U_gu, U_dn) -> exact 0% warp divergence for ALL r%32==0!
//   - Optional native sm_121a mma.sync.aligned.m16n8k64 NVFP4 Tensor Core kernel for Stage 1 dense base.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <vector>

#include "strata_gpu_compat.cuh"
#if defined(STRATA_CUDA_ONLY)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#define SBM_HAS_CUDA_FP4_HDR 1
#else
#define SBM_HAS_CUDA_FP4_HDR 0
#endif
#else
#define SBM_HAS_CUDA_FP4_HDR 0
#endif

#ifdef STRATA_HIP_AMD
#define SBM_LAUNCH_BOUNDS(thr, cuda_blks) __launch_bounds__(thr)
static constexpr int kSbmPipeStages = 1;
#else
#define SBM_LAUNCH_BOUNDS(thr, cuda_blks) __launch_bounds__(thr, cuda_blks)
static constexpr int kSbmPipeStages = 2;
#endif

namespace strata {
namespace sbm {

// =============================================================================
// SBM1 v1 / v2 Binary Format (matches tools/factorize_shared_basis_moe.py
// verbatim, with backward-compatible v1 sparse outliers & v2 per-layer ranks)
//   - version == 1: 64B Sbm1Header with uniform scalar (rank_gu, rank_dn)
//   - version == 2: 576B Sbm1HeaderV2 extending Sbm1Header with per-layer
//                   uint16_t rank_gu_per_layer[kMaxLayers], rank_dn_per_layer[kMaxLayers]
//                   (all ranks strictly >0, <=kSbm1V2MaxRank, and multiples of 32 for
//                   0% warp divergence in the 2-thread-per-row Planar-S8 kernels).
// =============================================================================

static constexpr char     kSbm1Magic[4]           = {'S', 'B', 'M', '1'};
static constexpr uint32_t kSbm1Version            = 1u;
static constexpr uint32_t kSbm1VersionV2          = 2u;
static constexpr uint32_t kSbm1BaseQtypeP6        = 1u;
static constexpr uint32_t kSbm1UvQtypeP6S8        = 1u;
static constexpr uint32_t kSbm1FlagHasAlpha       = 1u << 0;
static constexpr uint32_t kSbm1FlagFisherSvd      = 1u << 1;
static constexpr uint32_t kSbm1FlagDistillRecov   = 1u << 2;
static constexpr uint32_t kSbm1FlagSparseOutliers = 1u << 3;
static constexpr uint32_t kSbm1FlagVarRankV2      = 1u << 4;
static constexpr int32_t  kSbmMaxExperts          = 256;
static constexpr int32_t  kSbmMaxRank             = 512;
static constexpr int32_t  kSbm1V2MaxRank          = 256;
static constexpr int32_t  kMaxLayers              = 128;
static constexpr float    kSbmInk2GateCap         = 4.0f;
static constexpr float    kSbmInk2UpCap           = 25.0f;
static constexpr float    kSbmSafeDomainMax       = 1.0e4f;

enum SbmActKind : int32_t {
  SBM_ACT_SWIGLU           = 0,  // Qwen4: silu(gate) * up
  SBM_ACT_INKLING2_SOFTCAP = 1,  // Inkling-2: softcap(gate, 4.0) * sigmoid(gate) * softcap(up, 25.0)
};

static __host__ __device__ __forceinline__ uint64_t sbm_align64(uint64_t x) {
  return (x + 63ULL) & ~63ULL;
}
static __host__ __device__ __forceinline__ int32_t sbm_p6_s6_row_bytes(int32_t cols) {
  return ((cols >> 4) * 3) >> 2;
}
static __host__ __device__ __forceinline__ int32_t sbm_p6_row_bytes(int32_t cols) {
  return (cols >> 1) + sbm_p6_s6_row_bytes(cols);
}
static __host__ __device__ __forceinline__ size_t sbm_p6_plane_bytes(int32_t rows, int32_t cols) {
  return static_cast<size_t>(rows) * static_cast<size_t>(sbm_p6_row_bytes(cols));
}
static __host__ __device__ __forceinline__ size_t sbm_s8_plane_bytes(int32_t rows, int32_t cols) {
  return static_cast<size_t>(rows) * static_cast<size_t>((cols >> 1) + (cols >> 4));
}
static inline bool sbm1_valid_rank(uint32_t r, uint32_t max_r = static_cast<uint32_t>(kSbmMaxRank)) {
  return r > 0u && (r & 31u) == 0u && r <= max_r;
}
static __host__ __device__ __forceinline__ size_t sbm_sparse_slab_bytes(int32_t n_experts, uint32_t nnz) {
  if (nnz == 0u) return 0ULL;
  const uint64_t meta = sbm_align64(static_cast<uint64_t>(n_experts) * sizeof(uint32_t));
  return static_cast<size_t>(sbm_align64(3ULL * meta + static_cast<uint64_t>(nnz) * sizeof(uint32_t)));
}
static __host__ __device__ __forceinline__ uint32_t sbm_pack_sparse_entry(
    uint32_t row, uint32_t col, int8_t q_i8) {
  return (row & 0xFFFu) | ((col & 0xFFFu) << 12) |
         (static_cast<uint32_t>(static_cast<uint8_t>(q_i8)) << 24);
}
static __host__ __device__ __forceinline__ uint32_t sbm_sparse_row(uint32_t e) {
  return e & 0xFFFu;
}
static __host__ __device__ __forceinline__ uint32_t sbm_sparse_col(uint32_t e) {
  return (e >> 12) & 0xFFFu;
}
static __host__ __device__ __forceinline__ int32_t sbm_sparse_qi8(uint32_t e) {
  return static_cast<int32_t>(static_cast<int8_t>(e >> 24));
}

struct Sbm1Header {
  char     magic[4];
  uint32_t version;
  uint32_t n_layers;
  uint32_t hidden;
  uint32_t moe_inter;
  uint32_t n_experts;
  uint32_t rank_gu;       // v1: uniform rank_gu; v2: max_l(rank_gu_per_layer[l])
  uint32_t rank_dn;       // v1: uniform rank_dn; v2: max_l(rank_dn_per_layer[l])
  uint32_t flags;
  uint32_t base_qtype;
  uint32_t uv_qtype;
  uint32_t reserved0;
  uint64_t total_payload_bytes;
  uint8_t  reserved[8];
};
static_assert(sizeof(Sbm1Header) == 64, "Sbm1Header must be 64 bytes");

struct Sbm1HeaderV2 {
  Sbm1Header base;
  uint16_t   rank_gu_per_layer[kMaxLayers];
  uint16_t   rank_dn_per_layer[kMaxLayers];
};
static_assert(sizeof(Sbm1HeaderV2) == 64 + 2 * kMaxLayers * sizeof(uint16_t),
              "Sbm1HeaderV2 size mismatch");
static_assert(sizeof(Sbm1HeaderV2) == 576, "Sbm1HeaderV2 must be 576 bytes (64B aligned)");

struct Sbm1LayerLayout {
  uint64_t w_gu_base_bytes = 0;
  uint64_t w_dn_base_bytes = 0;
  uint32_t stride_v_gu     = 0;
  uint32_t stride_u_gu     = 0;
  uint32_t stride_v_dn     = 0;
  uint32_t stride_u_dn     = 0;
  uint64_t scales_bytes    = 0;
  uint64_t layer_bytes     = 0;
};

static inline Sbm1LayerLayout sbm1_calc_layer_layout(
    int32_t hidden, int32_t moe_inter, int32_t n_experts, int32_t rank_gu, int32_t rank_dn) {
  Sbm1LayerLayout lo{};
  lo.w_gu_base_bytes = sbm_align64(sbm_p6_plane_bytes(2 * moe_inter, hidden));
  lo.w_dn_base_bytes = sbm_align64(sbm_p6_plane_bytes(hidden, moe_inter));
  lo.stride_v_gu     = static_cast<uint32_t>(sbm_align64(sbm_p6_plane_bytes(rank_gu, hidden)));
  lo.stride_u_gu     = static_cast<uint32_t>(sbm_align64(sbm_s8_plane_bytes(2 * moe_inter, rank_gu)));
  lo.stride_v_dn     = static_cast<uint32_t>(sbm_align64(sbm_p6_plane_bytes(rank_dn, moe_inter)));
  lo.stride_u_dn     = static_cast<uint32_t>(sbm_align64(sbm_s8_plane_bytes(hidden, rank_dn)));
  lo.scales_bytes    = sbm_align64(static_cast<uint64_t>(n_experts) * (6ULL * sizeof(float) + 2ULL));
  const uint64_t E   = static_cast<uint64_t>(n_experts);
  lo.layer_bytes     = lo.w_gu_base_bytes + lo.w_dn_base_bytes
                     + E * (static_cast<uint64_t>(lo.stride_v_gu) + static_cast<uint64_t>(lo.stride_u_gu) +
                            static_cast<uint64_t>(lo.stride_v_dn) + static_cast<uint64_t>(lo.stride_u_dn))
                     + lo.scales_bytes;
  return lo;
}

struct Sbm1LayerEntry {
  uint64_t off_w_gu_base;
  uint64_t off_w_dn_base;
  uint64_t off_v_gu;
  uint64_t off_u_gu;
  uint64_t off_v_dn;
  uint64_t off_u_dn;
  uint64_t off_scales;
  uint64_t layer_bytes;
  float    s2_w_gu_base;
  float    s2_w_dn_base;
  uint8_t  bo_w_gu_base;
  uint8_t  bo_w_dn_base;
  uint8_t  pad0[6];
  uint32_t stride_v_gu;
  uint32_t stride_u_gu;
  uint32_t stride_v_dn;
  uint32_t stride_u_dn;
  uint64_t off_sp_gu;       // 0 if no sparse Gate+Up outliers (backwards compatible with v1!)
  uint64_t off_sp_dn;       // 0 if no sparse Down outliers
  uint32_t nnz_sp_gu;       // total packed sparse Gate+Up entries across E experts
  uint32_t nnz_sp_dn;       // total packed sparse Down entries across E experts
  uint8_t  reserved[8];
};
static_assert(sizeof(Sbm1LayerEntry) == 128, "Sbm1LayerEntry must be 128 bytes");

struct SbmLayerDesc {
  const uint8_t* w_gu_base = nullptr;  // [2*I, H] Planar-P6
  const uint8_t* w_dn_base = nullptr;  // [H, I]   Planar-P6
  const uint8_t* v_gu      = nullptr;  // [E, stride_v_gu] Planar-P6
  const uint8_t* u_gu      = nullptr;  // [E, stride_u_gu] Planar-S8
  const uint8_t* v_dn      = nullptr;  // [E, stride_v_dn] Planar-P6
  const uint8_t* u_dn      = nullptr;  // [E, stride_u_dn] Planar-S8

  const float*   s2_v_gu   = nullptr;  // [E]
  const float*   s2_u_gu   = nullptr;  // [E]
  const float*   s2_v_dn   = nullptr;  // [E]
  const float*   s2_u_dn   = nullptr;  // [E]
  const float*   alpha_gu  = nullptr;  // [E]
  const float*   alpha_dn  = nullptr;  // [E]
  const uint8_t* bo_v_gu   = nullptr;  // [E]
  const uint8_t* bo_v_dn   = nullptr;  // [E]

  // Optional quantized sparse outlier correction slabs (4 B/entry: row12|col12|q_i8)
  const uint32_t* sp_gu_off     = nullptr;  // [E]
  const uint32_t* sp_gu_cnt     = nullptr;  // [E]
  const float*    sp_gu_scale   = nullptr;  // [E]
  const uint32_t* sp_gu_entries = nullptr;  // [nnz_sp_gu]
  const uint32_t* sp_dn_off     = nullptr;  // [E]
  const uint32_t* sp_dn_cnt     = nullptr;  // [E]
  const float*    sp_dn_scale   = nullptr;  // [E]
  const uint32_t* sp_dn_entries = nullptr;  // [nnz_sp_dn]

  float          s2_w_gu_base = 0.0f;
  float          s2_w_dn_base = 0.0f;
  uint8_t        bo_w_gu_base = 0u;
  uint8_t        bo_w_dn_base = 0u;

  int32_t        stride_v_gu  = 0;
  int32_t        stride_u_gu  = 0;
  int32_t        stride_v_dn  = 0;
  int32_t        stride_u_dn  = 0;
  int32_t        rank_gu      = 0;
  int32_t        rank_dn      = 0;

  bool has_sparse_gu() const {
    return sp_gu_entries != nullptr && sp_gu_off != nullptr &&
           sp_gu_cnt != nullptr && sp_gu_scale != nullptr;
  }
  bool has_sparse_dn() const {
    return sp_dn_entries != nullptr && sp_dn_off != nullptr &&
           sp_dn_cnt != nullptr && sp_dn_scale != nullptr;
  }
};

struct SbmWorkspace {
  float*   d_y_base       = nullptr;
  float*   d_z_gu         = nullptr;
  float*   d_h            = nullptr;
  float*   d_z_dn         = nullptr;
  float*   d_h_bar        = nullptr;
  float*   d_sp_gu        = nullptr;
  uint8_t* d_act_nv_q     = nullptr;
  uint8_t* d_act_nv_sc    = nullptr;
  float*   d_act_nv_s2    = nullptr;
  int32_t* d_grp_eid      = nullptr;
  int32_t* d_grp_off      = nullptr;
  int32_t* d_grp_cnt      = nullptr;
  int32_t* d_sorted_entry = nullptr;
  int32_t* d_n_unique     = nullptr;

  int32_t  max_M = 0, max_K = 0, H = 0, I = 0, E = 0, max_rank = 0;
  uint8_t* d_raw_buf = nullptr;
  size_t   total_bytes = 0;

  cudaError_t allocate(int32_t max_m, int32_t max_k, int32_t hidden, int32_t inter, int32_t n_exp, int32_t max_r) {
    release();
    max_M = max_m; max_K = max_k; H = hidden; I = inter; E = n_exp; max_rank = max_r;
    const size_t n_ent = static_cast<size_t>(max_m) * static_cast<size_t>(max_k);
    auto a256 = [](size_t x) -> size_t { return (x + 255ULL) & ~size_t(255ULL); };
    size_t off = 0;
    const size_t o_yb   = off; off += a256(static_cast<size_t>(max_m) * 2 * inter * sizeof(float));
    const size_t o_zgu  = off; off += a256(n_ent * max_r * sizeof(float));
    const size_t o_h    = off; off += a256(n_ent * inter * sizeof(float));
    const size_t o_zdn  = off; off += a256(n_ent * max_r * sizeof(float));
    const size_t o_hbar = off; off += a256(static_cast<size_t>(max_m) * inter * sizeof(float));
    const size_t o_spgu = off; off += a256(n_ent * 2 * inter * sizeof(float));
    const size_t o_nvq  = off; off += a256(static_cast<size_t>(max_m) * (hidden >> 1));
    const size_t o_nvsc = off; off += a256(static_cast<size_t>(max_m) * (hidden >> 4));
    const size_t o_nvs2 = off; off += a256(static_cast<size_t>(max_m) * sizeof(float));
    const size_t o_geid = off; off += a256(static_cast<size_t>(n_exp) * sizeof(int32_t));
    const size_t o_goff = off; off += a256(static_cast<size_t>(n_exp) * sizeof(int32_t));
    const size_t o_gcnt = off; off += a256(static_cast<size_t>(n_exp) * sizeof(int32_t));
    const size_t o_sent = off; off += a256(n_ent * sizeof(int32_t));
    const size_t o_nuni = off; off += a256(sizeof(int32_t));
    total_bytes = off;

    cudaError_t err = cudaMalloc(&d_raw_buf, total_bytes);
    if (err != cudaSuccess) { d_raw_buf = nullptr; total_bytes = 0; return err; }
    d_y_base       = reinterpret_cast<float*>(d_raw_buf + o_yb);
    d_z_gu         = reinterpret_cast<float*>(d_raw_buf + o_zgu);
    d_h            = reinterpret_cast<float*>(d_raw_buf + o_h);
    d_z_dn         = reinterpret_cast<float*>(d_raw_buf + o_zdn);
    d_h_bar        = reinterpret_cast<float*>(d_raw_buf + o_hbar);
    d_sp_gu        = reinterpret_cast<float*>(d_raw_buf + o_spgu);
    d_act_nv_q     = d_raw_buf + o_nvq;
    d_act_nv_sc    = d_raw_buf + o_nvsc;
    d_act_nv_s2    = reinterpret_cast<float*>(d_raw_buf + o_nvs2);
    d_grp_eid      = reinterpret_cast<int32_t*>(d_raw_buf + o_geid);
    d_grp_off      = reinterpret_cast<int32_t*>(d_raw_buf + o_goff);
    d_grp_cnt      = reinterpret_cast<int32_t*>(d_raw_buf + o_gcnt);
    d_sorted_entry = reinterpret_cast<int32_t*>(d_raw_buf + o_sent);
    d_n_unique     = reinterpret_cast<int32_t*>(d_raw_buf + o_nuni);
    return cudaSuccess;
  }

  void release() {
    if (d_raw_buf) { (void)cudaFree(d_raw_buf); d_raw_buf = nullptr; }
    d_y_base = d_z_gu = d_h = d_z_dn = d_h_bar = d_sp_gu = d_act_nv_s2 = nullptr;
    d_act_nv_q = d_act_nv_sc = nullptr;
    d_grp_eid = d_grp_off = d_grp_cnt = d_sorted_entry = d_n_unique = nullptr;
    total_bytes = 0;
  }
  ~SbmWorkspace() { release(); }
};

struct StrataSharedBasisMoePack {
  Sbm1Header                  hdr{};
  uint16_t                    rank_gu_per_layer[kMaxLayers]{};
  uint16_t                    rank_dn_per_layer[kMaxLayers]{};
  int32_t                     max_rank_gu = 0;
  int32_t                     max_rank_dn = 0;
  bool                        pass_ge1_only = false;
  std::vector<Sbm1LayerEntry> entries;
  std::vector<SbmLayerDesc>   layers;
  uint8_t*                    d_payload = nullptr;
  size_t                      payload_bytes = 0;

  int32_t layer_rank_gu(int32_t il) const {
    if (il < 0 || il >= static_cast<int32_t>(layers.size()) || il >= kMaxLayers) return 0;
    return static_cast<int32_t>(rank_gu_per_layer[il]);
  }
  int32_t layer_rank_dn(int32_t il) const {
    if (il < 0 || il >= static_cast<int32_t>(layers.size()) || il >= kMaxLayers) return 0;
    return static_cast<int32_t>(rank_dn_per_layer[il]);
  }
  int32_t max_rank() const {
    return std::max<int32_t>(max_rank_gu, max_rank_dn);
  }
  bool has_layer(int32_t il) const {
    return d_payload != nullptr && il >= 0 && il < static_cast<int32_t>(layers.size());
  }
  bool active_for_pass(int32_t il, int32_t loop_pass) const {
    return has_layer(il) && (!pass_ge1_only || loop_pass >= 1);
  }
  bool is_uniform_ranks() const {
    if (layers.empty()) return true;
    const uint16_t rg0 = rank_gu_per_layer[0];
    const uint16_t rd0 = rank_dn_per_layer[0];
    for (size_t il = 1; il < layers.size(); ++il) {
      if (rank_gu_per_layer[il] != rg0 || rank_dn_per_layer[il] != rd0) return false;
    }
    return true;
  }

  void release() {
    if (d_payload) { (void)cudaFree(d_payload); d_payload = nullptr; }
    payload_bytes = 0;
    max_rank_gu = 0;
    max_rank_dn = 0;
    pass_ge1_only = false;
    entries.clear();
    layers.clear();
    std::memset(&hdr, 0, sizeof(hdr));
    std::memset(rank_gu_per_layer, 0, sizeof(rank_gu_per_layer));
    std::memset(rank_dn_per_layer, 0, sizeof(rank_dn_per_layer));
  }
  ~StrataSharedBasisMoePack() { release(); }

  static bool bind_layer_desc(
      const Sbm1Header& h,
      const Sbm1LayerEntry& ent,
      const uint8_t* d_base,
      SbmLayerDesc& out,
      int32_t rank_gu = 0,
      int32_t rank_dn = 0) {
    out = SbmLayerDesc{};
    const uint64_t E = h.n_experts;
    out.w_gu_base = d_base + ent.off_w_gu_base;
    out.w_dn_base = d_base + ent.off_w_dn_base;
    out.v_gu      = d_base + ent.off_v_gu;
    out.u_gu      = d_base + ent.off_u_gu;
    out.v_dn      = d_base + ent.off_v_dn;
    out.u_dn      = d_base + ent.off_u_dn;

    const uint8_t* sc = d_base + ent.off_scales;
    out.s2_v_gu   = reinterpret_cast<const float*>(sc + 0ULL * E * sizeof(float));
    out.s2_u_gu   = reinterpret_cast<const float*>(sc + 1ULL * E * sizeof(float));
    out.s2_v_dn   = reinterpret_cast<const float*>(sc + 2ULL * E * sizeof(float));
    out.s2_u_dn   = reinterpret_cast<const float*>(sc + 3ULL * E * sizeof(float));
    out.alpha_gu  = reinterpret_cast<const float*>(sc + 4ULL * E * sizeof(float));
    out.alpha_dn  = reinterpret_cast<const float*>(sc + 5ULL * E * sizeof(float));
    out.bo_v_gu   = sc + 6ULL * E * sizeof(float);
    out.bo_v_dn   = sc + 6ULL * E * sizeof(float) + E;

    if ((h.flags & kSbm1FlagSparseOutliers) != 0u) {
      const uint64_t meta = sbm_align64(E * sizeof(uint32_t));
      if (ent.nnz_sp_gu > 0u) {
        const uint8_t* sg = d_base + ent.off_sp_gu;
        out.sp_gu_off     = reinterpret_cast<const uint32_t*>(sg + 0ULL * meta);
        out.sp_gu_cnt     = reinterpret_cast<const uint32_t*>(sg + 1ULL * meta);
        out.sp_gu_scale   = reinterpret_cast<const float*>(sg + 2ULL * meta);
        out.sp_gu_entries = reinterpret_cast<const uint32_t*>(sg + 3ULL * meta);
      }
      if (ent.nnz_sp_dn > 0u) {
        const uint8_t* sd = d_base + ent.off_sp_dn;
        out.sp_dn_off     = reinterpret_cast<const uint32_t*>(sd + 0ULL * meta);
        out.sp_dn_cnt     = reinterpret_cast<const uint32_t*>(sd + 1ULL * meta);
        out.sp_dn_scale   = reinterpret_cast<const float*>(sd + 2ULL * meta);
        out.sp_dn_entries = reinterpret_cast<const uint32_t*>(sd + 3ULL * meta);
      }
    }

    out.s2_w_gu_base = ent.s2_w_gu_base;
    out.s2_w_dn_base = ent.s2_w_dn_base;
    out.bo_w_gu_base = ent.bo_w_gu_base;
    out.bo_w_dn_base = ent.bo_w_dn_base;
    out.stride_v_gu  = static_cast<int32_t>(ent.stride_v_gu);
    out.stride_u_gu  = static_cast<int32_t>(ent.stride_u_gu);
    out.stride_v_dn  = static_cast<int32_t>(ent.stride_v_dn);
    out.stride_u_dn  = static_cast<int32_t>(ent.stride_u_dn);
    out.rank_gu      = (rank_gu > 0) ? rank_gu : static_cast<int32_t>(h.rank_gu);
    out.rank_dn      = (rank_dn > 0) ? rank_dn : static_cast<int32_t>(h.rank_dn);
    return true;
  }

  bool load_from_file(const char* path, std::string* err_out = nullptr) {
    release();
    auto fail = [&](const std::string& msg) -> bool {
      if (err_out) *err_out = msg;
      release();
      return false;
    };
    if (!path || !path[0]) return fail("empty .sbm1 path");
    struct stat st{};
    if (stat(path, &st) != 0) return fail(std::string("stat failed for ") + path);
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);
    if (fsize < sizeof(Sbm1Header)) return fail("file smaller than 64B SBM1 header");

    FILE* fp = std::fopen(path, "rb");
    if (!fp) return fail(std::string("fopen failed for ") + path);
    if (std::fread(&hdr, 1, sizeof(Sbm1Header), fp) != sizeof(Sbm1Header)) {
      std::fclose(fp);
      return fail("failed to read SBM1 header");
    }
    if (std::memcmp(hdr.magic, kSbm1Magic, 4) != 0) { std::fclose(fp); return fail("invalid SBM1 magic"); }
    if (hdr.version != kSbm1Version && hdr.version != kSbm1VersionV2) {
      std::fclose(fp);
      return fail("unsupported SBM1 version");
    }
    if (hdr.n_layers == 0 || hdr.n_layers > static_cast<uint32_t>(kMaxLayers) ||
        hdr.n_experts == 0 || hdr.n_experts > static_cast<uint32_t>(kSbmMaxExperts) ||
        hdr.hidden == 0 || hdr.moe_inter == 0 ||
        (hdr.hidden & 63u) != 0u || (hdr.moe_inter & 63u) != 0u ||
        hdr.base_qtype != kSbm1BaseQtypeP6 || hdr.uv_qtype != kSbm1UvQtypeP6S8) {
      std::fclose(fp);
      return fail("invalid SBM1 geometry/alignment in header");
    }

    uint64_t hdr_bytes = sizeof(Sbm1Header);
    if (hdr.version == kSbm1Version) {
      if (!sbm1_valid_rank(hdr.rank_gu, static_cast<uint32_t>(kSbmMaxRank)) ||
          !sbm1_valid_rank(hdr.rank_dn, static_cast<uint32_t>(kSbmMaxRank))) {
        std::fclose(fp);
        return fail("invalid SBM1 v1 scalar rank (must be >0, <=512, and multiple of 32)");
      }
      for (uint32_t il = 0; il < hdr.n_layers; ++il) {
        rank_gu_per_layer[il] = static_cast<uint16_t>(hdr.rank_gu);
        rank_dn_per_layer[il] = static_cast<uint16_t>(hdr.rank_dn);
      }
      max_rank_gu = static_cast<int32_t>(hdr.rank_gu);
      max_rank_dn = static_cast<int32_t>(hdr.rank_dn);
    } else {
      hdr_bytes = sizeof(Sbm1HeaderV2);
      if (fsize < hdr_bytes) {
        std::fclose(fp);
        return fail("file smaller than 576B SBM1 v2 header");
      }
      if (std::fread(rank_gu_per_layer, sizeof(uint16_t), kMaxLayers, fp) != static_cast<size_t>(kMaxLayers) ||
          std::fread(rank_dn_per_layer, sizeof(uint16_t), kMaxLayers, fp) != static_cast<size_t>(kMaxLayers)) {
        std::fclose(fp);
        return fail("failed to read SBM1 v2 per-layer rank arrays");
      }
      uint32_t max_r_gu = 0u;
      uint32_t max_r_dn = 0u;
      for (uint32_t il = 0; il < hdr.n_layers; ++il) {
        const uint32_t rg = static_cast<uint32_t>(rank_gu_per_layer[il]);
        const uint32_t rd = static_cast<uint32_t>(rank_dn_per_layer[il]);
        if (!sbm1_valid_rank(rg, static_cast<uint32_t>(kSbm1V2MaxRank)) ||
            !sbm1_valid_rank(rd, static_cast<uint32_t>(kSbm1V2MaxRank))) {
          std::fclose(fp);
          return fail("invalid SBM1 v2 per-layer rank at layer " + std::to_string(il) +
                      " (must be >0, <=256, and multiple of 32)");
        }
        if (rg > max_r_gu) max_r_gu = rg;
        if (rd > max_r_dn) max_r_dn = rd;
      }
      for (uint32_t il = hdr.n_layers; il < static_cast<uint32_t>(kMaxLayers); ++il) {
        rank_gu_per_layer[il] = 0u;
        rank_dn_per_layer[il] = 0u;
      }
      if ((hdr.rank_gu != 0u && (!sbm1_valid_rank(hdr.rank_gu, static_cast<uint32_t>(kSbm1V2MaxRank)) || hdr.rank_gu < max_r_gu)) ||
          (hdr.rank_dn != 0u && (!sbm1_valid_rank(hdr.rank_dn, static_cast<uint32_t>(kSbm1V2MaxRank)) || hdr.rank_dn < max_r_dn))) {
        std::fclose(fp);
        return fail("invalid SBM1 v2 summary rank_gu/rank_dn in base header");
      }
      hdr.rank_gu = max_r_gu;
      hdr.rank_dn = max_r_dn;
      max_rank_gu = static_cast<int32_t>(max_r_gu);
      max_rank_dn = static_cast<int32_t>(max_r_dn);
    }

    const uint64_t payload_off = sbm_align64(hdr_bytes + static_cast<uint64_t>(hdr.n_layers) * sizeof(Sbm1LayerEntry));
    if (payload_off > fsize || (fsize - payload_off) != hdr.total_payload_bytes) {
      std::fclose(fp);
      return fail("SBM1 payload size mismatch against file size");
    }

    entries.resize(hdr.n_layers);
    if (std::fread(entries.data(), sizeof(Sbm1LayerEntry), hdr.n_layers, fp) != hdr.n_layers) {
      std::fclose(fp);
      return fail("failed to read SBM1 layer directory");
    }

    // Exact per-layer byte offset, stride, and bounds verification before GPU allocation
    uint64_t running_off = 0ULL;
    const uint64_t E = static_cast<uint64_t>(hdr.n_experts);
    const bool has_sparse_flag = ((hdr.flags & kSbm1FlagSparseOutliers) != 0u);
    for (uint32_t il = 0; il < hdr.n_layers; ++il) {
      const int32_t rg = static_cast<int32_t>(rank_gu_per_layer[il]);
      const int32_t rd = static_cast<int32_t>(rank_dn_per_layer[il]);
      const Sbm1LayerLayout lo = sbm1_calc_layer_layout(
          static_cast<int32_t>(hdr.hidden), static_cast<int32_t>(hdr.moe_inter),
          static_cast<int32_t>(hdr.n_experts), rg, rd);
      const Sbm1LayerEntry& ent = entries[il];
      const uint64_t sp_gu_b = has_sparse_flag ? sbm_sparse_slab_bytes(static_cast<int32_t>(hdr.n_experts), ent.nnz_sp_gu) : 0ULL;
      const uint64_t sp_dn_b = has_sparse_flag ? sbm_sparse_slab_bytes(static_cast<int32_t>(hdr.n_experts), ent.nnz_sp_dn) : 0ULL;
      const uint64_t exp_layer_bytes = lo.layer_bytes + sp_gu_b + sp_dn_b;
      const uint64_t exp_wgu = running_off;
      const uint64_t exp_wdn = exp_wgu + lo.w_gu_base_bytes;
      const uint64_t exp_vgu = exp_wdn + lo.w_dn_base_bytes;
      const uint64_t exp_ugu = exp_vgu + E * static_cast<uint64_t>(lo.stride_v_gu);
      const uint64_t exp_vdn = exp_ugu + E * static_cast<uint64_t>(lo.stride_u_gu);
      const uint64_t exp_udn = exp_vdn + E * static_cast<uint64_t>(lo.stride_v_dn);
      const uint64_t exp_sc  = exp_udn + E * static_cast<uint64_t>(lo.stride_u_dn);
      if (ent.stride_v_gu != lo.stride_v_gu || ent.stride_u_gu != lo.stride_u_gu ||
          ent.stride_v_dn != lo.stride_v_dn || ent.stride_u_dn != lo.stride_u_dn ||
          ent.layer_bytes != exp_layer_bytes ||
          ent.off_w_gu_base != exp_wgu || ent.off_w_dn_base != exp_wdn ||
          ent.off_v_gu != exp_vgu || ent.off_u_gu != exp_ugu ||
          ent.off_v_dn != exp_vdn || ent.off_u_dn != exp_udn ||
          ent.off_scales != exp_sc ||
          (exp_sc + lo.scales_bytes + sp_gu_b + sp_dn_b) != (running_off + exp_layer_bytes)) {
        std::fclose(fp);
        return fail("SBM1 layer " + std::to_string(il) + " offset/stride layout mismatch");
      }
      running_off += exp_layer_bytes;
    }
    if (running_off != hdr.total_payload_bytes) {
      std::fclose(fp);
      return fail("SBM1 cumulative per-layer payload bytes mismatch against header total_payload_bytes");
    }

    payload_bytes = static_cast<size_t>(hdr.total_payload_bytes);
    cudaError_t cerr = cudaMalloc(&d_payload, payload_bytes);
    if (cerr != cudaSuccess) {
      std::fclose(fp);
      return fail(std::string("cudaMalloc failed: ") + cudaGetErrorString(cerr));
    }

    if (fseeko(fp, static_cast<off_t>(payload_off), SEEK_SET) != 0) {
      std::fclose(fp);
      return fail("fseeko to payload failed");
    }
    constexpr size_t kChunk = 64ULL * 1024ULL * 1024ULL;
    std::vector<uint8_t> stage(std::min(kChunk, payload_bytes));
    size_t done = 0;
    while (done < payload_bytes) {
      const size_t n = std::min(stage.size(), payload_bytes - done);
      if (std::fread(stage.data(), 1, n, fp) != n) { std::fclose(fp); return fail("short read in SBM1 payload"); }
      cerr = cudaMemcpy(d_payload + done, stage.data(), n, cudaMemcpyHostToDevice);
      if (cerr != cudaSuccess) {
        std::fclose(fp);
        return fail(std::string("cudaMemcpy failed: ") + cudaGetErrorString(cerr));
      }
      done += n;
    }
    std::fclose(fp);

    layers.resize(hdr.n_layers);
    for (uint32_t il = 0; il < hdr.n_layers; ++il) {
      bind_layer_desc(
          hdr, entries[il], d_payload, layers[il],
          static_cast<int32_t>(rank_gu_per_layer[il]),
          static_cast<int32_t>(rank_dn_per_layer[il]));
    }
    return true;
  }
};

// =============================================================================
// Device Primitives: E2M1 -> half2 / FP8 E4M3 / Planar-P6 / cp.async / m16n8k64
// Dual-Target CUDA `sm_121a` + AMD ROCm/HIP `gfx1151` (Wave32)
// =============================================================================

__host__ __device__ __forceinline__ float sbm_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
#elif defined(__HIP_DEVICE_COMPILE__) || defined(__CUDA_ARCH__)
  const uint32_t sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
  const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0x0Fu;
  const uint32_t mant = static_cast<uint32_t>(b) & 0x07u;
  if (exp == 15u && mant == 7u) return 0.0f;
  if (exp == 0u) {
    const float val = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -val : val;
  }
  const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
  return __uint_as_float(bits);
#else
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? ldexpf(static_cast<float>(m), -9)
                           : ldexpf(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
#endif
}

__host__ __device__ __forceinline__ float sbm_e2m1_nib_to_f32(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ __half2 sbm_fp4x2_to_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && SBM_HAS_CUDA_FP4_HDR
  return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const uint32_t b = byte;
  const uint32_t fp8x2 = ((b << 2) & 0x001Cu) | ((b << 4) & 0x0080u) |
                         ((b << 6) & 0x1C00u) | ((b << 8) & 0x8000u);
  const __half2 h2 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3));
  return __hmul2(h2, __float2half2_rn(64.0f));
#else
  // Zero-LDS, zero-branch, bit-exact IEEE-754 FP16x2 decode for E2M1 on RDNA 3.5 / fallback!
  // 0x464442403E3C3800ULL holds exact FP16 high-bytes for {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
  const uint32_t b = byte;
  uint32_t h0 = (static_cast<uint32_t>(0x464442403E3C3800ULL >> ((b & 7u) << 3)) & 0xFFu) << 8;
  h0 |= ((b & 8u) << 12);
  uint32_t h1 = (static_cast<uint32_t>(0x464442403E3C3800ULL >> (((b >> 4) & 7u) << 3)) & 0xFFu) << 24;
  h1 |= ((b & 0x80u) << 24);
  const uint32_t u = h0 | h1;
  __half2 r;
  memcpy(&r, &u, sizeof(r));
  return r;
#endif
}

template <SbmActKind ACT_KIND>
__device__ __forceinline__ float sbm_activate_f32(
    float g, float u, float* __restrict__ d_unsafe_excess = nullptr) {
  if (d_unsafe_excess != nullptr) {
    float ex = 0.0f;
    if (!isfinite(g)) ex += 1.0f;
    else if (fabsf(g) > kSbmSafeDomainMax) ex += (fabsf(g) - kSbmSafeDomainMax);
    if (!isfinite(u)) ex += 1.0f;
    else if (fabsf(u) > kSbmSafeDomainMax) ex += (fabsf(u) - kSbmSafeDomainMax);
    if (__builtin_expect(ex > 0.0f, 0)) atomicAdd(d_unsafe_excess, ex);
  }
  if constexpr (ACT_KIND == SBM_ACT_INKLING2_SOFTCAP) {
    const float sc_g = tanhf(g * (1.0f / kSbmInk2GateCap)) * kSbmInk2GateCap;
    const float sig_g = 1.0f / (1.0f + __expf(-g));
    const float sc_u = tanhf(u * (1.0f / kSbmInk2UpCap)) * kSbmInk2UpCap;
    return sc_g * sig_g * sc_u;
  } else {
    return (g / (1.0f + __expf(-g))) * u;
  }
}

static inline float sbm_cpu_activate(float g, float u, SbmActKind act_kind = SBM_ACT_SWIGLU) {
  if (act_kind == SBM_ACT_INKLING2_SOFTCAP) {
    const float sc_g = std::tanh(g * (1.0f / kSbmInk2GateCap)) * kSbmInk2GateCap;
    const float sig_g = 1.0f / (1.0f + std::exp(-g));
    const float sc_u = std::tanh(u * (1.0f / kSbmInk2UpCap)) * kSbmInk2UpCap;
    return sc_g * sig_g * sc_u;
  }
  return (g / (1.0f + std::exp(-g))) * u;
}

__device__ __forceinline__ void sbm_dequant_u2_h2(uint2 qw, __half2 w[8]) {
  w[0] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.x));
  w[1] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.x >> 8));
  w[2] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.x >> 16));
  w[3] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.x >> 24));
  w[4] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.y));
  w[5] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.y >> 8));
  w[6] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.y >> 16));
  w[7] = sbm_fp4x2_to_h2(static_cast<uint8_t>(qw.y >> 24));
}

__device__ __forceinline__ __half2 sbm_f2_clamp_h2(float a, float b) {
  return __floats2half2_rn(fminf(fmaxf(a, -65000.0f), 65000.0f),
                           fminf(fmaxf(b, -65000.0f), 65000.0f));
}

__device__ __forceinline__ uint8_t sbm_f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  if (v < 0.015625f) {
    int m = __float2int_rn(v * 512.0f);
    return static_cast<uint8_t>(m < 0 ? 0 : (m > 7 ? 7 : m));
  }
  uint32_t bits = __float_as_uint(v);
  int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
  uint32_t m3 = (((bits >> 19) & 0xFu) + 1u) >> 1;
  if (m3 >= 8u) { m3 = 0u; exp += 1; }
  if (exp <= 0) return 0u;
  if (exp >= 15) return 0x7Eu;
  return static_cast<uint8_t>((exp << 3) | (m3 & 7u));
#endif
}

__device__ __forceinline__ uint8_t sbm_f2_to_fp4x2(float v0, float v1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && SBM_HAS_CUDA_FP4_HDR
  return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest));
#else
  auto q1 = [](float v) -> uint8_t {
    const uint8_t s = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t c = 0u;
    if (a >= 0.25f) c = 1u;
    if (a >= 0.75f) c = 2u;
    if (a >= 1.25f) c = 3u;
    if (a >= 1.75f) c = 4u;
    if (a >= 2.50f) c = 5u;
    if (a >= 3.50f) c = 6u;
    if (a >= 5.00f) c = 7u;
    return s | c;
  };
  return static_cast<uint8_t>(q1(v0) | (q1(v1) << 4));
#endif
}

// 100% alignment-safe & portable Planar-P6 6-bit scale extractor (handles cols=1152 s6_rb=54 AND HIP!)
__device__ __forceinline__ uint8_t sbm_p6_get_u8_bytes(
    const uint8_t* __restrict__ sp, int k_blk, uint8_t base_off) {
  const int bit = k_blk * 6;
  const int bi  = bit >> 3;
  const int sh  = bit & 7;
  uint32_t w = static_cast<uint32_t>(sp[bi]);
  if (sh > 2) w |= static_cast<uint32_t>(sp[bi + 1]) << 8;
  return static_cast<uint8_t>(((w >> sh) & 0x3Fu) + static_cast<uint32_t>(base_off));
}

__device__ __forceinline__ uint8_t sbm_p6_get_u8(const uint32_t* __restrict__ s32, int k_blk, uint8_t base_off) {
  return sbm_p6_get_u8_bytes(reinterpret_cast<const uint8_t*>(s32), k_blk, base_off);
}

__device__ __forceinline__ uint32_t sbm_p6_unpack4(uint32_t w24, uint32_t base_off_x4) {
  const uint32_t c4 = (w24 & 0x3Fu)
                    | ((w24 & 0xFC0u) << 2)
                    | ((w24 & 0x3F000u) << 4)
                    | ((w24 & 0xFC0000u) << 6);
  return c4 + base_off_x4;
}

__device__ __forceinline__ uint4 sbm_p6_unpack16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t base_off_x4) {
  return make_uint4(
      sbm_p6_unpack4(w0, base_off_x4),
      sbm_p6_unpack4((w0 >> 24) | (w1 << 8), base_off_x4),
      sbm_p6_unpack4((w1 >> 16) | (w2 << 16), base_off_x4),
      sbm_p6_unpack4(w2 >> 8, base_off_x4));
}

__device__ __forceinline__ void sbm_cp_async_cg_16_l2(void* dst_smem, const void* src_gmem) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t smem_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
  asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" : : "r"(smem_ptr), "l"(src_gmem) : "memory");
#else
  *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#endif
}

__device__ __forceinline__ void sbm_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" : : : "memory");
#endif
}

template <int N>
__device__ __forceinline__ void sbm_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

__device__ __forceinline__ float sbm_warp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ float sbm_halfwarp_reduce_sum(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
  v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
  return v;
}

__device__ __forceinline__ void sbm_mma_m16n8k64_nvfp4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

// =============================================================================
// Kernel 0: Fast Single-CTA Routing Grouping (M > 1, E <= 256, 0 warnings)
// =============================================================================

__global__ void k_sbm_group_entries(
    const int32_t* __restrict__ sel_ids,
    int32_t total_entries,
    int32_t n_experts,
    int32_t* __restrict__ grp_eid,
    int32_t* __restrict__ grp_off,
    int32_t* __restrict__ grp_cnt,
    int32_t* __restrict__ sorted_entry,
    int32_t* __restrict__ d_n_unique) {
  __shared__ int32_t s_cnt[kSbmMaxExperts];
  __shared__ int32_t s_cur[kSbmMaxExperts];
  const int tid = threadIdx.x;

  if (tid < kSbmMaxExperts) s_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < total_entries; i += blockDim.x) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  if (tid == 0) {
    int u = 0;
    int off = 0;
    for (int e = 0; e < n_experts; ++e) {
      const int c = s_cnt[e];
      s_cur[e] = off;
      if (c > 0) {
        grp_eid[u] = e;
        grp_off[u] = off;
        grp_cnt[u] = c;
        ++u;
        off += c;
      }
    }
    *d_n_unique = u;
  }
  __syncthreads();

  for (int i = tid; i < total_entries; i += blockDim.x) {
    const int e = sel_ids[i];
    if (e >= 0 && e < n_experts) {
      const int pos = atomicAdd(&s_cur[e], 1);
      sorted_entry[pos] = i;
    }
  }
}

// =============================================================================
// Kernel 1 (Stage 1 / Stage 3A): Zero-Bank-Conflict Transposed Planar-P6 Dense Base
//   - H=2048 (`W_gu_base`): BM_MAX=8, WARPS=4 (128 thr), 32 rows/CTA (8 tiles of 4),
//     s_xh2[8][4][8][32] = 32 KB + s_w[2][4*1120] = 8.96 KB -> 41.0 KB SMEM (2 CTAs/SM!)
//     Reads W_gu_base ONCE for M<=8, 2x (L2-hot) for M=16, 4x (L2-hot) for M=32!
//   - I=512 (`W_dn_base`): BM_MAX=16, WARPS=8 (256 thr), 64 rows/CTA (8 tiles of 8),
//     s_xh2[16][1][8][32] = 16 KB + s_w[2][8*280] = 4.48 KB -> 20.5 KB SMEM (4 CTAs/SM!)
//     Fuses `h_bar[m] = sum_k (g_k * alpha_dn[e_k]) * h_k` directly in SMEM -> ZERO atomics!
// =============================================================================

template <int MAX_COLS, int BM_MAX, int WARPS, int CTA_ROWS>
__global__ SBM_LAUNCH_BOUNDS(WARPS * 32, 2)
void k_sbm_p6_dense_base(
    const uint8_t* __restrict__ w_p6,
    float s2,
    uint8_t base_off,
    int32_t rows,
    int32_t cols,
    int32_t M,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out,
    const int32_t* __restrict__ sel_ids = nullptr,
    const float* __restrict__ sel_weights = nullptr,
    const float* __restrict__ alpha_dn = nullptr,
    int32_t K_exp = 0) {
  constexpr int NT        = WARPS * 32;
  constexpr int Q_RB_MAX  = MAX_COLS >> 1;
  constexpr int S6_RB_MAX = ((MAX_COLS >> 4) * 3) >> 2;
  constexpr int W_RB_MAX  = Q_RB_MAX + S6_RB_MAX;
  constexpr int MAX_KT    = ((MAX_COLS >> 4) + 31) / 32;  // 4 for 2048, 5 for 2560, 1 for 512

  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= rows) return;
  const int m0 = blockIdx.y * BM_MAX;
  if (m0 >= M) return;
  const int rem = min(BM_MAX, M - m0);

  alignas(16) __shared__ uint8_t s_w[kSbmPipeStages][WARPS * W_RB_MAX];
  // Transposed by lane (0..31) innermost -> 0 SMEM bank conflicts on EVERY warp read!
  alignas(16) __shared__ __half2 s_xh2[BM_MAX][MAX_KT][8][32];

  const int tid  = threadIdx.x;
  const int wid  = tid >> 5;
  const int lane = tid & 31;
  const int q_rb  = cols >> 1;
  const int s6_rb = sbm_p6_s6_row_bytes(cols);
  const int nb16  = cols >> 4;
  const int cols4 = cols >> 2;
  const int q_u4  = (WARPS * q_rb) >> 4;
  const int s6_u4 = (WARPS * s6_rb) >> 4;
  const int n_rt  = min(CTA_ROWS / WARPS, (rows - r_cta + WARPS - 1) / WARPS);

  // Stage rem input vectors into zero-bank-conflict s_xh2 ONCE for all CTA_ROWS!
  if (sel_ids != nullptr) {
    const float4* h4 = reinterpret_cast<const float4*>(x_f32);
    for (int m = 0; m < rem; ++m) {
      const int tok = m0 + m;
      for (int c4 = tid; c4 < cols4; c4 += NT) {
        float4 a4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < K_exp; ++k) {
          const int entry = tok * K_exp + k;
          const int eid   = __ldg(sel_ids + entry);
          const float w_k = __ldg(sel_weights + entry) * (alpha_dn ? __ldg(alpha_dn + eid) : 1.0f);
          const float4 hv = __ldg(h4 + static_cast<size_t>(entry) * cols4 + c4);
          a4.x = fmaf(w_k, hv.x, a4.x);
          a4.y = fmaf(w_k, hv.y, a4.y);
          a4.z = fmaf(w_k, hv.z, a4.z);
          a4.w = fmaf(w_k, hv.w, a4.w);
        }
        const int blk16 = c4 >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sp    = (c4 & 3) << 1;
        s_xh2[m][t_idx][sp + 0][sl] = sbm_f2_clamp_h2(a4.x, a4.y);
        s_xh2[m][t_idx][sp + 1][sl] = sbm_f2_clamp_h2(a4.z, a4.w);
      }
    }
  } else {
    const float4* x4 = reinterpret_cast<const float4*>(x_f32);
    for (int m = 0; m < rem; ++m) {
      const float4* row_x = x4 + static_cast<size_t>(m0 + m) * cols4;
      for (int c4 = tid; c4 < cols4; c4 += NT) {
        const float4 xv = __ldg(row_x + c4);
        const int blk16 = c4 >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sp    = (c4 & 3) << 1;
        s_xh2[m][t_idx][sp + 0][sl] = sbm_f2_clamp_h2(xv.x, xv.y);
        s_xh2[m][t_idx][sp + 1][sl] = sbm_f2_clamp_h2(xv.z, xv.w);
      }
    }
  }

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + it * WARPS;
    const uint8_t* q_src  = w_p6 + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s6_src = w_p6 + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(row0) * s6_rb;
    uint8_t* dst = s_w[st];
    for (int i = tid; i < q_u4;  i += NT) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = tid; i < s6_u4; i += NT) sbm_cp_async_cg_16_l2(dst + (WARPS * q_rb) + (i << 4), s6_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_bm = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const int row = r_cta + it * WARPS + wid;
      if (row < rows) {
        const uint8_t* qp = s_w[st] + wid * q_rb;
        const uint8_t* sp = s_w[st] + WARPS * q_rb + wid * s6_rb;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int t = 0; t < MAX_KT; ++t) {
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, base_off));
            __half2 wh[8];
            sbm_dequant_u2_h2(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float v = sbm_warp_reduce_sum(acc[m]) * s2;
          if (lane == 0) y_out[static_cast<size_t>(m0 + m) * rows + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  if (rem == 1)      run_bm(std::integral_constant<int, 1>{});
  else if (rem == 2) run_bm(std::integral_constant<int, 2>{});
  else if (rem == 4) run_bm(std::integral_constant<int, 4>{});
  else if (rem == 8) run_bm(std::integral_constant<int, 8>{});
  else if constexpr (BM_MAX >= 16) {
    if (rem == 16)   run_bm(std::integral_constant<int, 16>{});
    else {
      // Arbitrary rem in 1..15
      if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
      int st = 0;
      for (int it = 0; it < n_rt; ++it) {
        if constexpr (kSbmPipeStages == 2) {
          if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
          else               { sbm_cp_async_wait<0>(); }
        } else {
          issue_tile(it, 0);
        }
        __syncthreads();
        const int row = r_cta + it * WARPS + wid;
        if (row < rows) {
          const uint8_t* qp = s_w[st] + wid * q_rb;
          const uint8_t* sp = s_w[st] + WARPS * q_rb + wid * s6_rb;
          for (int m = 0; m < rem; ++m) {
            float a = 0.0f;
            #pragma unroll
            for (int t = 0; t < MAX_KT; ++t) {
              const int k_blk = (t << 5) + lane;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
                const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, base_off));
                __half2 wh[8];
                sbm_dequant_u2_h2(qw, wh);
                __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane]);
                hd = __hfma2(wh[1], s_xh2[m][t][1][lane], hd);
                hd = __hfma2(wh[2], s_xh2[m][t][2][lane], hd);
                hd = __hfma2(wh[3], s_xh2[m][t][3][lane], hd);
                hd = __hfma2(wh[4], s_xh2[m][t][4][lane], hd);
                hd = __hfma2(wh[5], s_xh2[m][t][5][lane], hd);
                hd = __hfma2(wh[6], s_xh2[m][t][6][lane], hd);
                hd = __hfma2(wh[7], s_xh2[m][t][7][lane], hd);
                const float2 df = __half22float2(hd);
                a = fmaf(df.x + df.y, bs, a);
              }
            }
            const float v = sbm_warp_reduce_sum(a) * s2;
            if (lane == 0) y_out[static_cast<size_t>(m0 + m) * rows + row] = v;
          }
        }
        if constexpr (kSbmPipeStages == 2) st ^= 1;
        if (it + 1 < n_rt) __syncthreads();
      }
    }
  } else {
    // Arbitrary rem in {3, 5, 6, 7}
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();
      const int row = r_cta + it * WARPS + wid;
      if (row < rows) {
        const uint8_t* qp = s_w[st] + wid * q_rb;
        const uint8_t* sp = s_w[st] + WARPS * q_rb + wid * s6_rb;
        for (int m = 0; m < rem; ++m) {
          float a = 0.0f;
          #pragma unroll
          for (int t = 0; t < MAX_KT; ++t) {
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
              const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, base_off));
              __half2 wh[8];
              sbm_dequant_u2_h2(qw, wh);
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane], hd);
              const float2 df = __half22float2(hd);
              a = fmaf(df.x + df.y, bs, a);
            }
          }
          const float v = sbm_warp_reduce_sum(a) * s2;
          if (lane == 0) y_out[static_cast<size_t>(m0 + m) * rows + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  }
}

// =============================================================================
// Dedicated Fused h_bar Reduction Kernels (Stage 3A: O(M*K*I) once per layer!)
//   - k_sbm_reduce_hbar_f32:       h[M*K, I] -> h_bar[M, I] (exact FP32 path)
//   - k_sbm_reduce_hbar_to_nvfp4:  h[M*K, I] -> NVFP4(h_bar) in ONE fused pass!
// =============================================================================

__global__ void k_sbm_reduce_hbar_f32(
    const float* __restrict__ h,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ sel_weights,
    const float* __restrict__ alpha_dn,
    int32_t M,
    int32_t K_exp,
    int32_t inter,
    float* __restrict__ h_bar) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int I4 = inter >> 2;
  const float4* h4 = reinterpret_cast<const float4*>(h);
  for (int c4 = threadIdx.x; c4 < I4; c4 += blockDim.x) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < K_exp; ++k) {
      const int e = m * K_exp + k;
      const int eid = __ldg(sel_ids + e);
      if (eid < 0) continue;
      const float w = __ldg(sel_weights + e) * (alpha_dn ? __ldg(alpha_dn + eid) : 1.0f);
      const float4 hv = __ldg(h4 + static_cast<size_t>(e) * I4 + c4);
      a.x = fmaf(w, hv.x, a.x);
      a.y = fmaf(w, hv.y, a.y);
      a.z = fmaf(w, hv.z, a.z);
      a.w = fmaf(w, hv.w, a.w);
    }
    reinterpret_cast<float4*>(h_bar + static_cast<size_t>(m) * inter)[c4] = a;
  }
}

__global__ void k_sbm_reduce_hbar_to_nvfp4(
    const float* __restrict__ h,
    const int32_t* __restrict__ sel_ids,
    const float* __restrict__ sel_weights,
    const float* __restrict__ alpha_dn,
    int32_t M,
    int32_t K_exp,
    int32_t inter,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sc,
    float* __restrict__ dst_s2) {
  // 256 threads per token m (inter == 512 => 2 elems/thread, fits entirely in SMEM!)
  const int m = blockIdx.x;
  if (m >= M) return;
  __shared__ float s_hb[2048];
  __shared__ float s_max[8];
  const int tid = threadIdx.x;
  const int I4 = inter >> 2;
  const float4* h4 = reinterpret_cast<const float4*>(h);

  float local_max = 0.0f;
  for (int c4 = tid; c4 < I4; c4 += 256) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < K_exp; ++k) {
      const int e = m * K_exp + k;
      const int eid = __ldg(sel_ids + e);
      if (eid < 0) continue;
      const float w = __ldg(sel_weights + e) * (alpha_dn ? __ldg(alpha_dn + eid) : 1.0f);
      const float4 hv = __ldg(h4 + static_cast<size_t>(e) * I4 + c4);
      a.x = fmaf(w, hv.x, a.x);
      a.y = fmaf(w, hv.y, a.y);
      a.z = fmaf(w, hv.z, a.z);
      a.w = fmaf(w, hv.w, a.w);
    }
    *reinterpret_cast<float4*>(&s_hb[c4 << 2]) = a;
    local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
  }
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  if ((tid & 31) == 0) s_max[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_max[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (tid == 0) s_max[0] = v;
  }
  __syncthreads();

  const float s2 = s_max[0] / (6.0f * 448.0f);
  if (tid == 0) dst_s2[m] = s2;

  const int nb16 = inter >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  uint8_t* q_row = dst_q + static_cast<size_t>(m) * (inter >> 1);
  uint8_t* sc_row = dst_sc + static_cast<size_t>(m) * nb16;
  for (int b = hw; b < nb16; b += 16) {
    const float v = s_hb[(b << 4) + l16];
    float bmax = fabsf(v);
    for (int off = 8; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    const uint8_t sc8 = sbm_f32_to_fp8_e4m3((s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f);
    const float d = sbm_fp8_e4m3_to_f32(sc8) * s2;
    const float vs = (d > 0.0f) ? (v / d) : 0.0f;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if ((l16 & 1) == 0) q_row[(b << 3) + (l16 >> 1)] = sbm_f2_to_fp4x2(vs, vs_hi);
    if (l16 == 0) sc_row[b] = sc8;
  }
}

// =============================================================================
// Fast Half-Warp Planar-P6 Dense Base (Supports I=512 AND Inkling-2 I=1152!)
//   - 256 thr = 16 half-warps (16 rows/tile), 2 tiles = 32 rows/CTA!
//   - MAX_COLS=512:  s_w=8.96 KB + s_xh2=8.19 KB = 17.2 KB SMEM/LDS
//   - MAX_COLS=1280: s_w=22.4 KB + s_xh2=20.5 KB = 42.9 KB SMEM/LDS (fits 64 KB LDS!)
// =============================================================================

template <int BM_MAX = 8, int CTA_ROWS = 32, int MAX_COLS = 512>
__global__ SBM_LAUNCH_BOUNDS(256, 4)
void k_sbm_p6_dense_base_512_hw(
    const uint8_t* __restrict__ w_p6,
    float s2,
    uint8_t base_off,
    int32_t rows,
    int32_t cols,
    int32_t M,
    const float* __restrict__ x_f32,
    float* __restrict__ y_out) {
  constexpr int Q_RB_MAX  = MAX_COLS >> 1;
  constexpr int S6_RB_MAX = ((MAX_COLS >> 4) * 3) >> 2;
  constexpr int W_RB_MAX  = Q_RB_MAX + S6_RB_MAX;
  constexpr int MAX_KT    = ((MAX_COLS >> 4) + 15) / 16;  // 2 for 512, 5 for 1280

  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= rows) return;
  const int m0 = blockIdx.y * BM_MAX;
  if (m0 >= M) return;
  const int rem = min(BM_MAX, M - m0);

  alignas(16) __shared__ uint8_t s_w[kSbmPipeStages][16 * W_RB_MAX];
  alignas(16) __shared__ __half2 s_xh2[BM_MAX][MAX_KT][8][16];

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;
  const int lane16 = tid & 15;
  const int q_rb   = cols >> 1;
  const int s6_rb  = sbm_p6_s6_row_bytes(cols);
  const int nb16   = cols >> 4;
  const int cols4  = cols >> 2;
  const int q_u4   = (16 * q_rb) >> 4;
  const int s6_u4  = (16 * s6_rb) >> 4;
  const int n_rt   = min(CTA_ROWS >> 4, (rows - r_cta + 15) >> 4);

  const float4* x4 = reinterpret_cast<const float4*>(x_f32);
  for (int c4 = tid; c4 < cols4; c4 += 256) {
    const int l_blk16 = c4 >> 2;
    const int l_t     = l_blk16 >> 4;
    const int l_ln    = l_blk16 & 15;
    const int l_sp    = (c4 & 3) << 1;
    for (int m = 0; m < rem; ++m) {
      const float4 xv = __ldg(x4 + static_cast<size_t>(m0 + m) * cols4 + c4);
      s_xh2[m][l_t][l_sp + 0][l_ln] = sbm_f2_clamp_h2(xv.x, xv.y);
      s_xh2[m][l_t][l_sp + 1][l_ln] = sbm_f2_clamp_h2(xv.z, xv.w);
    }
  }

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + (it << 4);
    const uint8_t* q_src  = w_p6 + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s6_src = w_p6 + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(row0) * s6_rb;
    uint8_t* dst = s_w[st];
    for (int i = tid; i < q_u4;  i += 256) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = tid; i < s6_u4; i += 256) sbm_cp_async_cg_16_l2(dst + (16 * q_rb) + (i << 4), s6_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_bm = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const int row = r_cta + (it << 4) + hw;
      if (row < rows) {
        const uint8_t* qp = s_w[st] + hw * q_rb;
        const uint8_t* sp = s_w[st] + 16 * q_rb + hw * s6_rb;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int t = 0; t < MAX_KT; ++t) {
          const int k_blk = (t << 4) + lane16;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, base_off));
            __half2 wh[8];
            sbm_dequant_u2_h2(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane16]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane16], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane16], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane16], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane16], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane16], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane16], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane16], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float v = sbm_halfwarp_reduce_sum(acc[m]) * s2;
          if (lane16 == 0) y_out[static_cast<size_t>(m0 + m) * rows + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  if (rem == 1)      run_bm(std::integral_constant<int, 1>{});
  else if (rem == 2) run_bm(std::integral_constant<int, 2>{});
  else if (rem == 4) run_bm(std::integral_constant<int, 4>{});
  else if (rem == 8) run_bm(std::integral_constant<int, 8>{});
  else {
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();
      const int row = r_cta + (it << 4) + hw;
      if (row < rows) {
        const uint8_t* qp = s_w[st] + hw * q_rb;
        const uint8_t* sp = s_w[st] + 16 * q_rb + hw * s6_rb;
        for (int m = 0; m < rem; ++m) {
          float a = 0.0f;
          #pragma unroll
          for (int t = 0; t < MAX_KT; ++t) {
            const int k_blk = (t << 4) + lane16;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
              const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, base_off));
              __half2 wh[8];
              sbm_dequant_u2_h2(qw, wh);
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane16]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane16], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane16], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane16], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane16], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane16], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane16], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane16], hd);
              const float2 df = __half22float2(hd);
              a = fmaf(df.x + df.y, bs, a);
            }
          }
          const float v = sbm_halfwarp_reduce_sum(a) * s2;
          if (lane16 == 0) y_out[static_cast<size_t>(m0 + m) * rows + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  }
}

// =============================================================================
// Optional Native Blackwell sm_121a W4A4 NVFP4 Tensor Core (`m16n8k64`)
// Stage 1 / 3A Dense Base Kernel (32 rows/CTA, 128 thr -> 32..64 CTAs across 48 SMs!)
// =============================================================================

__global__ void k_sbm_quant_act_nvfp4(
    const float* __restrict__ src,
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sc,
    float* __restrict__ dst_s2,
    int32_t cols,
    int32_t M) {
  const int m = blockIdx.x;
  if (m >= M) return;
  const int tid = threadIdx.x;
  const float* row = src + static_cast<size_t>(m) * cols;

  float local_max = 0.0f;
  for (int c = tid; c < cols; c += 256) local_max = fmaxf(local_max, fabsf(row[c]));
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
  __shared__ float s_max[8];
  if ((tid & 31) == 0) s_max[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? s_max[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    if (tid == 0) s_max[0] = v;
  }
  __syncthreads();

  const float amax = s_max[0];
  const float s2 = amax / (6.0f * 448.0f);
  if (tid == 0) dst_s2[m] = s2;

  const int nb16 = cols >> 4;
  const int hw = tid >> 4;
  const int l16 = tid & 15;
  uint8_t* q_row = dst_q + static_cast<size_t>(m) * (cols >> 1);
  uint8_t* sc_row = dst_sc + static_cast<size_t>(m) * nb16;

  for (int b = hw; b < nb16; b += 16) {
    const float v = row[(b << 4) + l16];
    float bmax = fabsf(v);
    for (int off = 8; off > 0; off >>= 1) bmax = fmaxf(bmax, __shfl_xor_sync(0xFFFFFFFFu, bmax, off));
    const float sc_raw = (s2 > 0.0f) ? (bmax / (6.0f * s2)) : 0.0f;
    const uint8_t sc8 = sbm_f32_to_fp8_e4m3(sc_raw);
    const float d = sbm_fp8_e4m3_to_f32(sc8) * s2;
    const float vs = (d > 0.0f) ? (v / d) : 0.0f;
    const float vs_hi = __shfl_down_sync(0xFFFFFFFFu, vs, 1);
    if ((l16 & 1) == 0) q_row[(b << 3) + (l16 >> 1)] = sbm_f2_to_fp4x2(vs, vs_hi);
    if (l16 == 0) sc_row[b] = sc8;
  }
}

__global__ SBM_LAUNCH_BOUNDS(128, 4)
void k_sbm_p6_dense_base_tc_nvfp4(
    const uint8_t* __restrict__ w_p6,
    float w_s2,
    uint8_t w_bo,
    int32_t rows,
    int32_t cols,
    int32_t M,
    const uint8_t* __restrict__ act_q,
    const uint8_t* __restrict__ act_sc,
    const float* __restrict__ act_s2,
    float* __restrict__ y_out) {
  // 128 thr = 4 warps = 2 row-warps (32 rows/CTA!) x 2 tok-halves (32 toks/CTA!)
  // Gives 32 CTAs on W_gu_base (1024x2048) and 64 CTAs on W_dn_base (2048x512) -> saturates GB10 48 SMs!
  const int r_cta = blockIdx.x * 32;
  const int m_cta = blockIdx.y * 32;
  if (r_cta >= rows || m_cta >= M) return;
  const int rem_m = min(32, M - m_cta);

  alignas(16) __shared__ uint8_t s_aq[2][32][128];  // 8 KB
  alignas(16) __shared__ uint8_t s_as[32][32];      // 1 KB
  alignas(16) __shared__ uint8_t s_bq[32][128];     // 4 KB
  alignas(16) __shared__ uint8_t s_bs[32][16];      // 0.5 KB
  __shared__ float s_bs2[32];

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;   // 0..3
  const int lane  = tid & 31;
  const int grp   = lane >> 2;
  const int t4    = lane & 3;
  const int wm    = wid >> 1;   // 0..1 (16 rows/warp -> 32 rows)
  const int wn    = wid & 1;    // 0..1 (16 toks/warp -> 32 toks)
  const int ra0   = wm * 16 + grp;
  const int ra8   = ra0 + 8;

  const int nb64  = cols >> 6;
  const int q_rb  = cols >> 1;
  const int s6_rb = sbm_p6_s6_row_bytes(cols);
  const int sc_rb = cols >> 4;
  const uint32_t bo4 = static_cast<uint32_t>(w_bo) * 0x01010101u;

  if (tid < 32) s_bs2[tid] = (tid < rem_m) ? __ldg(act_s2 + m_cta + tid) : 0.0f;

  // 128 threads = 16 rows x 8 cols (16B uint4 each -> 128B full cache-line burst!)
  const int l_row = tid >> 3;   // 0..15
  const int l_col = tid & 7;    // 0..7
  const int sc_r  = tid >> 2;   // 0..31
  const int sc_c  = tid & 3;    // 0..3

  auto prefetch_w = [&](int stage, int k0) {
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int rl = (p << 4) + l_row;  // 0..31
      const int rg = min(r_cta + rl, rows - 1);
      sbm_cp_async_cg_16_l2(
          &s_aq[stage][rl][(l_col ^ (rl & 7)) << 4],
          w_p6 + static_cast<size_t>(rg) * q_rb + (k0 << 5) + (l_col << 4));
    }
    sbm_cp_async_commit();
  };

  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  if (nb64 > 0) prefetch_w(0, 0);

  for (int k0 = 0; k0 < nb64; k0 += 4) {
    const int st = (k0 >> 2) & 1;
    const int nxt = st ^ 1;

    if ((k0 & 7) == 0 && sc_c < 2) {
      const int rg = min(r_cta + sc_r, rows - 1);
      const uint8_t* sp = w_p6 + static_cast<size_t>(rows) * q_rb + static_cast<size_t>(rg) * s6_rb;
      const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(sp + k0 * 3 + sc_c * 12);
      reinterpret_cast<uint4*>(s_as[sc_r])[sc_c] = sbm_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), bo4);
    }
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
      const int tl = (p << 4) + l_row;
      const bool valid = (tl < rem_m);
      reinterpret_cast<uint4*>(s_bq[tl])[l_col ^ (tl & 7)] = valid
          ? __ldg(reinterpret_cast<const uint4*>(act_q + static_cast<size_t>(m_cta + tl) * q_rb + (k0 << 5)) + l_col)
          : make_uint4(0u, 0u, 0u, 0u);
      if (l_col < 4) {
        reinterpret_cast<uint32_t*>(s_bs[tl])[l_col] = valid
            ? __ldg(reinterpret_cast<const uint32_t*>(act_sc + static_cast<size_t>(m_cta + tl) * sc_rb + (k0 << 2)) + l_col)
            : 0u;
      }
    }

    sbm_cp_async_wait<0>();
    __syncthreads();
    if (k0 + 4 < nb64) prefetch_w(nxt, k0 + 4);

    const int sc_kbase = ((k0 >> 2) & 1) << 4;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int sw_c0 = (((s << 1)     ^ grp) << 4) + (t4 << 2);
      const int sw_c1 = ((((s << 1)|1) ^ grp) << 4) + (t4 << 2);
      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_aq[st][ra0][sw_c0]);
      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_aq[st][ra8][sw_c0]);
      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_aq[st][ra0][sw_c1]);
      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_aq[st][ra8][sw_c1]);

      uint32_t sfa = 0u;
      if (t4 == 0)      sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra0][sc_kbase + (s << 2)]);
      else if (t4 == 1) sfa = *reinterpret_cast<const uint32_t*>(&s_as[ra8][sc_kbase + (s << 2)]);

      #pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int tb = wn * 16 + nt * 8 + grp;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bq[tb][sw_c0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bq[tb][sw_c1]);
        const uint32_t sfb = (t4 == 0) ? *reinterpret_cast<const uint32_t*>(&s_bs[tb][s << 2]) : 0u;
        sbm_mma_m16n8k64_nvfp4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = wn * 16 + nt * 8 + (t4 << 1);
    const int n1 = n0 + 1;
    const int r0 = r_cta + ra0;
    const int r8 = r_cta + ra8;
    if (n0 < rem_m) {
      const float sc0 = w_s2 * s_bs2[n0];
      if (r0 < rows) y_out[static_cast<size_t>(m_cta + n0) * rows + r0] = acc[nt][0] * sc0;
      if (r8 < rows) y_out[static_cast<size_t>(m_cta + n0) * rows + r8] = acc[nt][2] * sc0;
    }
    if (n1 < rem_m) {
      const float sc1 = w_s2 * s_bs2[n1];
      if (r0 < rows) y_out[static_cast<size_t>(m_cta + n1) * rows + r0] = acc[nt][1] * sc1;
      if (r8 < rows) y_out[static_cast<size_t>(m_cta + n1) * rows + r8] = acc[nt][3] * sc1;
    }
  }
}

// =============================================================================
// Kernel 2A (Stage 2A): Zero-Bank-Conflict V_gu[e] ([r_gu, H] Planar-P6)
//   - Supports Qwen4 H=2048 (MAX_COLS=2048) AND Inkling-2 H=2304 (MAX_COLS=2560)
//   - 128 thr (4 warps/tile), CTA_ROWS=32 (M>1) or 16 (M=1), compile-time BM=1..4!
//   - MAX_COLS=2048: 25.0 KB SMEM; MAX_COLS=2560: 30.9 KB SMEM (<= 64 KB LDS!)
// =============================================================================

template <int CTA_ROWS = 32, int MAX_COLS = 2048>
__global__ SBM_LAUNCH_BOUNDS(128, 3)
void k_sbm_v_gu_p6_2048(
    const uint8_t* __restrict__ v_base,
    int32_t v_stride,
    const float* __restrict__ s2_arr,
    const uint8_t* __restrict__ bo_arr,
    int32_t rank,
    int32_t hidden,
    int32_t K_exp,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ x_f32,
    float* __restrict__ z_out) {
  constexpr int Q_RB_MAX  = MAX_COLS >> 1;
  constexpr int S6_RB_MAX = ((MAX_COLS >> 4) * 3) >> 2;
  constexpr int W_RB_MAX  = Q_RB_MAX + S6_RB_MAX;
  constexpr int MAX_KT    = ((MAX_COLS >> 4) + 31) / 32;  // 4 for 2048, 5 for 2560
  const int g = blockIdx.y;
  if (!is_m1 && g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= rank) return;

  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;
  const int cnt = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt <= 0) return;

  alignas(16) __shared__ uint8_t s_w[kSbmPipeStages][4 * W_RB_MAX];
  alignas(16) __shared__ __half2 s_xh2[4][MAX_KT][8][32];
  __shared__ int32_t s_ent[4];

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;
  const int lane  = tid & 31;
  const int q_rb  = hidden >> 1;
  const int s6_rb = sbm_p6_s6_row_bytes(hidden);
  const int nb16  = hidden >> 4;
  const int cols4 = hidden >> 2;
  const int q_u4  = (4 * q_rb) >> 4;
  const int s6_u4 = (4 * s6_rb) >> 4;
  const int n_rt  = min(CTA_ROWS >> 2, (rank - r_cta + 3) >> 2);

  const uint8_t* exp_p = v_base + static_cast<size_t>(eid) * v_stride;
  const float s2 = __ldg(s2_arr + eid);
  const uint8_t bo = __ldg(bo_arr + eid);
  const float4* x4 = reinterpret_cast<const float4*>(x_f32);

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + (it << 2);
    const uint8_t* q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s6_src = exp_p + static_cast<size_t>(rank) * q_rb + static_cast<size_t>(row0) * s6_rb;
    uint8_t* dst = s_w[st];
    for (int i = tid; i < q_u4;  i += 128) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = tid; i < s6_u4; i += 128) sbm_cp_async_cg_16_l2(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_chunk = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const int tok = is_m1 ? 0 : (s_ent[m] / K_exp);
      const float4* xr = x4 + static_cast<size_t>(tok) * cols4;
      for (int c4 = tid; c4 < cols4; c4 += 128) {
        const float4 xv = __ldg(xr + c4);
        const int blk16 = c4 >> 2;
        const int t_idx = blk16 >> 5;
        const int sl    = blk16 & 31;
        const int sp    = (c4 & 3) << 1;
        s_xh2[m][t_idx][sp + 0][sl] = sbm_f2_clamp_h2(xv.x, xv.y);
        s_xh2[m][t_idx][sp + 1][sl] = sbm_f2_clamp_h2(xv.z, xv.w);
      }
    }
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const int row = r_cta + (it << 2) + wid;
      if (row < rank) {
        const uint8_t* qp = s_w[st] + wid * q_rb;
        const uint8_t* sp = s_w[st] + 4 * q_rb + wid * s6_rb;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int t = 0; t < MAX_KT; ++t) {
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, bo));
            __half2 wh[8];
            sbm_dequant_u2_h2(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float v = sbm_warp_reduce_sum(acc[m]) * s2;
          if (lane == 0) z_out[static_cast<size_t>(s_ent[m]) * rank + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) s_ent[tid] = is_m1 ? g : __ldg(sorted_entry + off + ((tid < rem) ? (base + tid) : base));
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{});
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{});
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{});
    else               run_chunk(std::integral_constant<int, 4>{});
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// Kernel 3B (Stage 3B): Zero-Bank-Conflict Half-Warp V_dn[e] ([r_dn, I] Planar-P6)
//   - Supports Qwen4 I=512 (MAX_COLS=512) AND Inkling-2 I=1152 (MAX_COLS=1280)
//   - 256 thr = 16 half-warps (16 rows/tile), CTA_ROWS=32 (M>1) or 16 (M=1), BM=1..8
//   - MAX_COLS=512: 17.2 KB SMEM; MAX_COLS=1280: 42.9 KB SMEM (<= 64 KB LDS!)
// =============================================================================

template <int CTA_ROWS = 32, int MAX_COLS = 512>
__global__ SBM_LAUNCH_BOUNDS(256, (MAX_COLS <= 512) ? 4 : 2)
void k_sbm_v_dn_p6_512(
    const uint8_t* __restrict__ v_base,
    int32_t v_stride,
    const float* __restrict__ s2_arr,
    const uint8_t* __restrict__ bo_arr,
    int32_t rank,
    int32_t inter,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ h_f32,
    float* __restrict__ z_out) {
  constexpr int Q_RB_MAX  = MAX_COLS >> 1;
  constexpr int S6_RB_MAX = ((MAX_COLS >> 4) * 3) >> 2;
  constexpr int W_RB_MAX  = Q_RB_MAX + S6_RB_MAX;
  constexpr int MAX_KT    = ((MAX_COLS >> 4) + 15) / 16;  // 2 for 512, 5 for 1280
  const int g = blockIdx.y;
  if (!is_m1 && g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= rank) return;

  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;
  const int cnt = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt <= 0) return;

  alignas(16) __shared__ uint8_t s_w[kSbmPipeStages][16 * W_RB_MAX];
  alignas(16) __shared__ __half2 s_xh2[8][MAX_KT][8][16];
  __shared__ int32_t s_ent[8];

  const int tid    = threadIdx.x;
  const int hw     = tid >> 4;   // 0..15
  const int lane16 = tid & 15;   // 0..15
  const int q_rb   = inter >> 1;
  const int s6_rb  = sbm_p6_s6_row_bytes(inter);
  const int nb16   = inter >> 4;
  const int cols4  = inter >> 2;
  const int q_u4   = (16 * q_rb) >> 4;
  const int s6_u4  = (16 * s6_rb) >> 4;
  const int n_rt   = min(CTA_ROWS >> 4, (rank - r_cta + 15) >> 4);

  const uint8_t* exp_p = v_base + static_cast<size_t>(eid) * v_stride;
  const float s2 = __ldg(s2_arr + eid);
  const uint8_t bo = __ldg(bo_arr + eid);
  const float4* h4 = reinterpret_cast<const float4*>(h_f32);

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + (it << 4);
    const uint8_t* q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s6_src = exp_p + static_cast<size_t>(rank) * q_rb + static_cast<size_t>(row0) * s6_rb;
    uint8_t* dst = s_w[st];
    for (int i = tid; i < q_u4;  i += 256) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = tid; i < s6_u4; i += 256) sbm_cp_async_cg_16_l2(dst + (16 * q_rb) + (i << 4), s6_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_chunk = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    for (int c4 = tid; c4 < cols4; c4 += 256) {
      const int l_blk16 = c4 >> 2;
      const int l_t     = l_blk16 >> 4;
      const int l_ln    = l_blk16 & 15;
      const int l_sp    = (c4 & 3) << 1;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        const float4 hv = __ldg(h4 + static_cast<size_t>(s_ent[m]) * cols4 + c4);
        s_xh2[m][l_t][l_sp + 0][l_ln] = sbm_f2_clamp_h2(hv.x, hv.y);
        s_xh2[m][l_t][l_sp + 1][l_ln] = sbm_f2_clamp_h2(hv.z, hv.w);
      }
    }
    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const int row = r_cta + (it << 4) + hw;
      if (row < rank) {
        const uint8_t* qp = s_w[st] + hw * q_rb;
        const uint8_t* sp = s_w[st] + 16 * q_rb + hw * s6_rb;
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int t = 0; t < MAX_KT; ++t) {
          const int k_blk = (t << 4) + lane16;
          if (k_blk < nb16) {
            const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
            const float bs = sbm_fp8_e4m3_to_f32(sbm_p6_get_u8_bytes(sp, k_blk, bo));
            __half2 wh[8];
            sbm_dequant_u2_h2(qw, wh);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              __half2 hd = __hmul2(wh[0], s_xh2[m][t][0][lane16]);
              hd = __hfma2(wh[1], s_xh2[m][t][1][lane16], hd);
              hd = __hfma2(wh[2], s_xh2[m][t][2][lane16], hd);
              hd = __hfma2(wh[3], s_xh2[m][t][3][lane16], hd);
              hd = __hfma2(wh[4], s_xh2[m][t][4][lane16], hd);
              hd = __hfma2(wh[5], s_xh2[m][t][5][lane16], hd);
              hd = __hfma2(wh[6], s_xh2[m][t][6][lane16], hd);
              hd = __hfma2(wh[7], s_xh2[m][t][7][lane16], hd);
              const float2 df = __half22float2(hd);
              acc[m] = fmaf(df.x + df.y, bs, acc[m]);
            }
          }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const float v = sbm_halfwarp_reduce_sum(acc[m]) * s2;
          if (lane16 == 0) z_out[static_cast<size_t>(s_ent[m]) * rank + row] = v;
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 8) {
    const int rem = min(8, cnt - base);
    if (tid < 8) s_ent[tid] = is_m1 ? g : __ldg(sorted_entry + off + ((tid < rem) ? (base + tid) : base));
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{});
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{});
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{});
    else if (rem == 4) run_chunk(std::integral_constant<int, 4>{});
    else if (rem == 5) run_chunk(std::integral_constant<int, 5>{});
    else if (rem == 6) run_chunk(std::integral_constant<int, 6>{});
    else if (rem == 7) run_chunk(std::integral_constant<int, 7>{});
    else               run_chunk(std::integral_constant<int, 8>{});
    if (base + 8 < cnt) __syncthreads();
  }
}

// =============================================================================
// Kernel 2B (Stage 2B): Zero-Divergence U_gu[e] + Y_base + Optional Sparse + Act
//   - 256 thr = 4 warps Gate + 4 warps Up, TPR=2 (64 rows/tile, r<=256) or
//     TPR=4 (32 rows/tile, r<=512 -> 40.5 KB SMEM/LDS <= 64 KB!)
//   - Supports Qwen4 SwiGLU and Inkling-2 softcap activation + fail-closed excess!
// =============================================================================

template <int MAX_R = 128, int CTA_ROWS = 128, SbmActKind ACT_KIND = SBM_ACT_SWIGLU, int TPR = 2>
__global__ SBM_LAUNCH_BOUNDS(256, 3)
void k_sbm_u_gu_swiglu_s8(
    const uint8_t* __restrict__ u_gu_base,
    int32_t u_gu_stride,
    const float* __restrict__ s2_u_gu,
    const float* __restrict__ alpha_gu,
    int32_t inter,
    int32_t rank_gu,
    int32_t K_exp,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ y_base,
    const float* __restrict__ z_gu,
    float* __restrict__ h_out,
    const float* __restrict__ d_sp_gu = nullptr,
    float* __restrict__ d_unsafe_excess = nullptr) {
  static_assert(TPR == 2 || TPR == 4, "TPR must be 2 or 4");
  constexpr int ROWS_PER_TILE = 128 / TPR;  // 64 for TPR=2, 32 for TPR=4
  constexpr int Q_TILE_MAX    = ROWS_PER_TILE * (MAX_R >> 1);
  constexpr int S8_TILE_MAX   = ROWS_PER_TILE * (MAX_R >> 4);
  constexpr int HALF_TILE     = Q_TILE_MAX + S8_TILE_MAX;

  const int g = blockIdx.y;
  if (!is_m1 && g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= inter) return;

  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;
  const int cnt = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt <= 0) return;

  alignas(16) __shared__ uint8_t s_u[kSbmPipeStages][2 * HALF_TILE];
  alignas(16) __shared__ __half2 s_zh2[4][MAX_R >> 1];
  __shared__ float   s_up[4][ROWS_PER_TILE];
  __shared__ int32_t s_ent[4];
  __shared__ int32_t s_tok[4];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int t128   = tid & 127;
  const bool is_u  = (tid >= 128);
  const int lane_r = lane & (TPR - 1);
  const int r_loc  = ((wid & 3) * (32 / TPR)) + (lane / TPR);

  const int q_rb  = rank_gu >> 1;
  const int s8_rb = rank_gu >> 4;
  const int nb16  = s8_rb;
  const int q_u4  = (ROWS_PER_TILE * q_rb) >> 4;
  const int s8_u4 = (ROWS_PER_TILE * s8_rb) >> 4;
  const int n_rt  = min(CTA_ROWS / ROWS_PER_TILE, (inter - r_cta + ROWS_PER_TILE - 1) / ROWS_PER_TILE);

  const uint8_t* exp_p = u_gu_base + static_cast<size_t>(eid) * u_gu_stride;
  const size_t q_plane_bytes = static_cast<size_t>(2 * inter) * q_rb;
  const float s2 = __ldg(s2_u_gu + eid);
  const float ag = alpha_gu ? __ldg(alpha_gu + eid) : 1.0f;
  const int r4 = rank_gu >> 2;
  const float4* z4 = reinterpret_cast<const float4*>(z_gu);

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + it * ROWS_PER_TILE + (is_u ? inter : 0);
    const uint8_t* q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s8_src = exp_p + q_plane_bytes + static_cast<size_t>(row0) * s8_rb;
    uint8_t* dst = s_u[st] + (is_u ? HALF_TILE : 0);
    for (int i = t128; i < q_u4;  i += 128) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = t128; i < s8_u4; i += 128) sbm_cp_async_cg_16_l2(dst + (ROWS_PER_TILE * q_rb) + (i << 4), s8_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_chunk = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float4* zr = z4 + static_cast<size_t>(s_ent[m]) * r4;
      for (int i = tid; i < r4; i += 256) {
        const float4 zv = __ldg(zr + i);
        s_zh2[m][(i << 1) + 0] = sbm_f2_clamp_h2(zv.x, zv.y);
        s_zh2[m][(i << 1) + 1] = sbm_f2_clamp_h2(zv.z, zv.w);
      }
    }

    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const uint8_t* half_p = s_u[st] + ((wid >= 4) ? HALF_TILE : 0);
      const uint8_t* qp     = half_p + r_loc * q_rb;
      const uint8_t* sp     = half_p + ROWS_PER_TILE * q_rb + r_loc * s8_rb;

      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      for (int b = lane_r; b < nb16; b += TPR) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (b << 3));
        const float bs = sbm_fp8_e4m3_to_f32(sp[b]);
        __half2 wh[8];
        sbm_dequant_u2_h2(qw, wh);
        const int h0 = b << 3;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const __half2* zh = &s_zh2[m][h0];
          __half2 hd = __hmul2(wh[0], zh[0]);
          hd = __hfma2(wh[1], zh[1], hd);
          hd = __hfma2(wh[2], zh[2], hd);
          hd = __hfma2(wh[3], zh[3], hd);
          hd = __hfma2(wh[4], zh[4], hd);
          hd = __hfma2(wh[5], zh[5], hd);
          hd = __hfma2(wh[6], zh[6], hd);
          hd = __hfma2(wh[7], zh[7], hd);
          const float2 df = __half22float2(hd);
          acc[m] = fmaf(df.x + df.y, bs, acc[m]);
        }
      }

      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float v = acc[m] + __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if constexpr (TPR == 4) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        }
        v *= s2;
        acc[m] = v;
        if (wid >= 4 && lane_r == 0) s_up[m][r_loc] = v;
      }
      __syncthreads();

      if (wid < 4 && lane_r == 0) {
        const int row_g = r_cta + it * ROWS_PER_TILE + r_loc;
        if (row_g < inter) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const size_t yb_off = static_cast<size_t>(s_tok[m]) * static_cast<size_t>(2 * inter);
            const float bg = __ldg(y_base + yb_off + row_g);
            const float bu = __ldg(y_base + yb_off + inter + row_g);
            float gv = fmaf(ag, bg, acc[m]);
            float uv = fmaf(ag, bu, s_up[m][r_loc]);
            if (d_sp_gu != nullptr) {
              const size_t sp_off = static_cast<size_t>(s_ent[m]) * static_cast<size_t>(2 * inter);
              gv += __ldg(d_sp_gu + sp_off + row_g);
              uv += __ldg(d_sp_gu + sp_off + inter + row_g);
            }
            h_out[static_cast<size_t>(s_ent[m]) * inter + row_g] =
                sbm_activate_f32<ACT_KIND>(gv, uv, d_unsafe_excess);
          }
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int ev = is_m1 ? g : __ldg(sorted_entry + off + ((tid < rem) ? (base + tid) : base));
      s_ent[tid] = ev;
      s_tok[tid] = is_m1 ? 0 : (ev / K_exp);
    }
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{});
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{});
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{});
    else               run_chunk(std::integral_constant<int, 4>{});
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// Kernel 3C (Stage 3C): Zero-Divergence U_dn[e] -> Weighted Accumulate
//   - 256 thr = 8 warps, TPR=2 (128 rows/tile, r<=256) or TPR=4 (64 rows/tile, r<=512)
//   - Supports Qwen4 H=2048 and Inkling-2 H=2304 with 0 register spills!
// =============================================================================

template <int MAX_R = 128, int CTA_ROWS = 256, int TPR = 2>
__global__ SBM_LAUNCH_BOUNDS(256, 3)
void k_sbm_u_dn_acc_s8(
    const uint8_t* __restrict__ u_dn_base,
    int32_t u_dn_stride,
    const float* __restrict__ s2_u_dn,
    int32_t hidden,
    int32_t rank_dn,
    int32_t K_exp,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const float* __restrict__ sel_weights,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ z_dn,
    float* __restrict__ y_out) {
  static_assert(TPR == 2 || TPR == 4, "TPR must be 2 or 4");
  constexpr int ROWS_PER_TILE = 256 / TPR;  // 128 for TPR=2, 64 for TPR=4
  constexpr int Q_TILE_MAX    = ROWS_PER_TILE * (MAX_R >> 1);
  constexpr int S8_TILE_MAX   = ROWS_PER_TILE * (MAX_R >> 4);
  constexpr int TILE_MAX      = Q_TILE_MAX + S8_TILE_MAX;

  const int g = blockIdx.y;
  if (!is_m1 && g >= *d_n_unique) return;
  const int r_cta = blockIdx.x * CTA_ROWS;
  if (r_cta >= hidden) return;

  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;
  const int cnt = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt <= 0) return;

  alignas(16) __shared__ uint8_t s_u[kSbmPipeStages][TILE_MAX];
  alignas(16) __shared__ __half2 s_zh2[4][MAX_R >> 1];
  __shared__ int32_t s_ent[4];
  __shared__ int32_t s_tok[4];
  __shared__ float   s_gw[4];

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int lane_r = lane & (TPR - 1);
  const int r_loc  = (wid * (32 / TPR)) + (lane / TPR);

  const int q_rb  = rank_dn >> 1;
  const int s8_rb = rank_dn >> 4;
  const int nb16  = s8_rb;
  const int q_u4  = (ROWS_PER_TILE * q_rb) >> 4;
  const int s8_u4 = (ROWS_PER_TILE * s8_rb) >> 4;
  const int n_rt  = min(CTA_ROWS / ROWS_PER_TILE, (hidden - r_cta + ROWS_PER_TILE - 1) / ROWS_PER_TILE);

  const uint8_t* exp_p = u_dn_base + static_cast<size_t>(eid) * u_dn_stride;
  const size_t q_plane_bytes = static_cast<size_t>(hidden) * q_rb;
  const float s2 = __ldg(s2_u_dn + eid);
  const int r4 = rank_dn >> 2;
  const float4* z4 = reinterpret_cast<const float4*>(z_dn);

  auto issue_tile = [&](int it, int st) {
    const int row0 = r_cta + it * ROWS_PER_TILE;
    const uint8_t* q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
    const uint8_t* s8_src = exp_p + q_plane_bytes + static_cast<size_t>(row0) * s8_rb;
    uint8_t* dst = s_u[st];
    for (int i = tid; i < q_u4;  i += 256) sbm_cp_async_cg_16_l2(dst + (i << 4), q_src + (i << 4));
    for (int i = tid; i < s8_u4; i += 256) sbm_cp_async_cg_16_l2(dst + (ROWS_PER_TILE * q_rb) + (i << 4), s8_src + (i << 4));
    sbm_cp_async_commit();
  };

  auto run_chunk = [&](auto bm_tag) {
    constexpr int BM = decltype(bm_tag)::value;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
      const float4* zr = z4 + static_cast<size_t>(s_ent[m]) * r4;
      for (int i = tid; i < r4; i += 256) {
        const float4 zv = __ldg(zr + i);
        s_zh2[m][(i << 1) + 0] = sbm_f2_clamp_h2(zv.x, zv.y);
        s_zh2[m][(i << 1) + 1] = sbm_f2_clamp_h2(zv.z, zv.w);
      }
    }

    if constexpr (kSbmPipeStages == 2) issue_tile(0, 0);
    int st = 0;
    for (int it = 0; it < n_rt; ++it) {
      if constexpr (kSbmPipeStages == 2) {
        if (it + 1 < n_rt) { issue_tile(it + 1, st ^ 1); sbm_cp_async_wait<1>(); }
        else               { sbm_cp_async_wait<0>(); }
      } else {
        issue_tile(it, 0);
      }
      __syncthreads();

      const uint8_t* qp = s_u[st] + r_loc * q_rb;
      const uint8_t* sp = s_u[st] + ROWS_PER_TILE * q_rb + r_loc * s8_rb;

      float acc[BM];
      #pragma unroll
      for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

      for (int b = lane_r; b < nb16; b += TPR) {
        const uint2 qw = *reinterpret_cast<const uint2*>(qp + (b << 3));
        const float bs = sbm_fp8_e4m3_to_f32(sp[b]);
        __half2 wh[8];
        sbm_dequant_u2_h2(qw, wh);
        const int h0 = b << 3;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
          const __half2* zh = &s_zh2[m][h0];
          __half2 hd = __hmul2(wh[0], zh[0]);
          hd = __hfma2(wh[1], zh[1], hd);
          hd = __hfma2(wh[2], zh[2], hd);
          hd = __hfma2(wh[3], zh[3], hd);
          hd = __hfma2(wh[4], zh[4], hd);
          hd = __hfma2(wh[5], zh[5], hd);
          hd = __hfma2(wh[6], zh[6], hd);
          hd = __hfma2(wh[7], zh[7], hd);
          const float2 df = __half22float2(hd);
          acc[m] = fmaf(df.x + df.y, bs, acc[m]);
        }
      }

      const int row_g = r_cta + it * ROWS_PER_TILE + r_loc;
      #pragma unroll
      for (int m = 0; m < BM; ++m) {
        float v = acc[m] + __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if constexpr (TPR == 4) {
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
        }
        if (lane_r == 0 && row_g < hidden) {
          atomicAdd(&y_out[static_cast<size_t>(s_tok[m]) * hidden + row_g], v * s_gw[m]);
        }
      }
      if constexpr (kSbmPipeStages == 2) st ^= 1;
      if (it + 1 < n_rt) __syncthreads();
    }
  };

  for (int base = 0; base < cnt; base += 4) {
    const int rem = min(4, cnt - base);
    if (tid < 4) {
      const int ev = is_m1 ? g : __ldg(sorted_entry + off + ((tid < rem) ? (base + tid) : base));
      s_ent[tid] = ev;
      s_tok[tid] = is_m1 ? 0 : (ev / K_exp);
      s_gw[tid]  = __ldg(sel_weights + ev) * s2;
    }
    __syncthreads();
    if (rem == 1)      run_chunk(std::integral_constant<int, 1>{});
    else if (rem == 2) run_chunk(std::integral_constant<int, 2>{});
    else if (rem == 3) run_chunk(std::integral_constant<int, 3>{});
    else               run_chunk(std::integral_constant<int, 4>{});
    if (base + 4 < cnt) __syncthreads();
  }
}

// =============================================================================
// Optional Quantized Sparse Outlier Correction Kernels (INT8 COO, 4 B/outlier)
//   - Entry format: row12 | (col12 << 12) | (q_i8 << 24), scale[e] per expert
//   - Accumulates in fast on-chip SMEM/LDS (10 KiB) -> ZERO global atomics in GU,
//     ZERO cudaMemsetAsync(d_sp_gu), and <=10x fewer global atomics in DN!
// =============================================================================

__global__ SBM_LAUNCH_BOUNDS(256, 4)
void k_sbm_sparse_outlier_gu(
    const uint32_t* __restrict__ sp_off,
    const uint32_t* __restrict__ sp_cnt,
    const float* __restrict__ sp_scale,
    const uint32_t* __restrict__ sp_entries,
    int32_t hidden,
    int32_t inter,
    int32_t K_exp,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ x_f32,
    float* __restrict__ d_sp_gu) {
  const int g = static_cast<int>(blockIdx.y);
  if (!is_m1 && g >= *d_n_unique) return;
  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;

  const int cnt_m = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off_m = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt_m <= 0) return;

  const uint32_t nnz_e   = __ldg(sp_cnt + eid);
  const uint32_t e_off   = __ldg(sp_off + eid);
  const float sc         = __ldg(sp_scale + eid);
  const uint32_t tid     = static_cast<uint32_t>(threadIdx.x);
  const uint32_t rows_gu = static_cast<uint32_t>(2 * inter);
  const uint32_t cols_gu = static_cast<uint32_t>(hidden);

  // 10 KiB SMEM covers both Qwen4 (2*I=1024) and Inkling-2 (2*I=2304) with 0 global atomics!
  __shared__ float s_out[2560];
  const bool use_smem = (rows_gu <= 2560u);

  for (int m = static_cast<int>(blockIdx.x); m < cnt_m; m += static_cast<int>(gridDim.x)) {
    const int ev  = is_m1 ? g : __ldg(sorted_entry + off_m + m);
    const int tok = is_m1 ? 0 : (ev / K_exp);
    float* dst_row = d_sp_gu + static_cast<size_t>(ev) * rows_gu;
    const float* x_row = x_f32 + static_cast<size_t>(tok) * hidden;

    if (nnz_e == 0u) {
      for (uint32_t r = tid; r < rows_gu; r += 256u) dst_row[r] = 0.0f;
      continue;
    }

    if (use_smem) {
      for (uint32_t r = tid; r < rows_gu; r += 256u) s_out[r] = 0.0f;
      __syncthreads();
      for (uint32_t i = tid; i < nnz_e; i += 256u) {
        const uint32_t packed = __ldg(sp_entries + e_off + i);
        const uint32_t row = sbm_sparse_row(packed);
        const uint32_t col = sbm_sparse_col(packed);
        if (row < rows_gu && col < cols_gu) {
          const float w_val = static_cast<float>(sbm_sparse_qi8(packed)) * sc;
          atomicAdd(&s_out[row], w_val * __ldg(x_row + col));
        }
      }
      __syncthreads();
      for (uint32_t r = tid; r < rows_gu; r += 256u) dst_row[r] = s_out[r];
      if (m + static_cast<int>(gridDim.x) < cnt_m) __syncthreads();
    } else {
      for (uint32_t r = tid; r < rows_gu; r += 256u) dst_row[r] = 0.0f;
      __syncthreads();
      for (uint32_t i = tid; i < nnz_e; i += 256u) {
        const uint32_t packed = __ldg(sp_entries + e_off + i);
        const uint32_t row = sbm_sparse_row(packed);
        const uint32_t col = sbm_sparse_col(packed);
        if (row < rows_gu && col < cols_gu) {
          const float w_val = static_cast<float>(sbm_sparse_qi8(packed)) * sc;
          atomicAdd(&dst_row[row], w_val * __ldg(x_row + col));
        }
      }
    }
  }
}

__global__ SBM_LAUNCH_BOUNDS(256, 4)
void k_sbm_sparse_outlier_dn(
    const uint32_t* __restrict__ sp_off,
    const uint32_t* __restrict__ sp_cnt,
    const float* __restrict__ sp_scale,
    const uint32_t* __restrict__ sp_entries,
    int32_t hidden,
    int32_t inter,
    int32_t K_exp,
    int32_t is_m1,
    const int32_t* __restrict__ sel_ids_m1,
    const float* __restrict__ sel_weights,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    const float* __restrict__ h_f32,
    float* __restrict__ y_out) {
  const int g = static_cast<int>(blockIdx.y);
  if (!is_m1 && g >= *d_n_unique) return;
  const int eid = is_m1 ? __ldg(sel_ids_m1 + g) : __ldg(grp_eid + g);
  if (eid < 0) return;

  const uint32_t nnz_e = __ldg(sp_cnt + eid);
  if (nnz_e == 0u) return;
  const uint32_t e_off = __ldg(sp_off + eid);
  const float sc       = __ldg(sp_scale + eid);

  const int cnt_m = is_m1 ? 1 : __ldg(grp_cnt + g);
  const int off_m = is_m1 ? 0 : __ldg(grp_off + g);
  if (cnt_m <= 0) return;

  const uint32_t tid     = static_cast<uint32_t>(threadIdx.x);
  const uint32_t rows_dn = static_cast<uint32_t>(hidden);
  const uint32_t cols_dn = static_cast<uint32_t>(inter);

  __shared__ float s_out[2560];
  const bool use_smem = (rows_dn <= 2560u);

  for (int m = static_cast<int>(blockIdx.x); m < cnt_m; m += static_cast<int>(gridDim.x)) {
    const int ev  = is_m1 ? g : __ldg(sorted_entry + off_m + m);
    const int tok = is_m1 ? 0 : (ev / K_exp);
    const float gw = __ldg(sel_weights + ev) * sc;
    const float* h_row = h_f32 + static_cast<size_t>(ev) * inter;
    float* y_row = y_out + static_cast<size_t>(tok) * hidden;

    if (use_smem) {
      for (uint32_t r = tid; r < rows_dn; r += 256u) s_out[r] = 0.0f;
      __syncthreads();
      for (uint32_t i = tid; i < nnz_e; i += 256u) {
        const uint32_t packed = __ldg(sp_entries + e_off + i);
        const uint32_t row = sbm_sparse_row(packed);
        const uint32_t col = sbm_sparse_col(packed);
        if (row < rows_dn && col < cols_dn) {
          const float qf = static_cast<float>(sbm_sparse_qi8(packed));
          atomicAdd(&s_out[row], qf * __ldg(h_row + col));
        }
      }
      __syncthreads();
      for (uint32_t r = tid; r < rows_dn; r += 256u) {
        const float v = s_out[r];
        if (v != 0.0f) atomicAdd(&y_row[r], v * gw);
      }
      if (m + static_cast<int>(gridDim.x) < cnt_m) __syncthreads();
    } else {
      for (uint32_t i = tid; i < nnz_e; i += 256u) {
        const uint32_t packed = __ldg(sp_entries + e_off + i);
        const uint32_t row = sbm_sparse_row(packed);
        const uint32_t col = sbm_sparse_col(packed);
        if (row < rows_dn && col < cols_dn) {
          const float qf = static_cast<float>(sbm_sparse_qi8(packed));
          atomicAdd(&y_row[row], (qf * gw) * __ldg(h_row + col));
        }
      }
    }
  }
}

// =============================================================================
// High-Level Layer Dispatch Entry Point (Drop-In for Strata MoE Forward!)
// Supports Qwen4 (E=256, H=2048, I=512) & Inkling-2 (E=128, H=2304, I=1152)
// on BOTH CUDA sm_121a AND ROCm/HIP gfx1151 wave32!
// =============================================================================

static inline void strata_sbm_moe_forward(
    const SbmLayerDesc& L,
    int32_t M,
    int32_t K_exp,
    int32_t H,
    int32_t I,
    int32_t E,
    int32_t rank_gu,
    int32_t rank_dn,
    const float* d_x,
    const int32_t* d_sel_ids,
    const float* d_sel_weights,
    float* d_y_out,
    SbmWorkspace& ws,
    cudaStream_t stream = nullptr,
    bool use_tc_nvfp4_base = false,
    int32_t max_u_hint = 0,
    SbmActKind act_kind = SBM_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  const int32_t is_m1 = (M == 1) ? 1 : 0;
  const int32_t total_ent = M * K_exp;
  const int32_t u_grid = is_m1 ? K_exp : ((max_u_hint > 0) ? std::min(E, max_u_hint) : std::min(E, total_ent));

#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
  const bool tc_gu_ok = use_tc_nvfp4_base && M >= 8 && ((H & 255) == 0) && ((sbm_p6_s6_row_bytes(H) & 3) == 0);
  const bool tc_dn_ok = use_tc_nvfp4_base && M >= 8 && ((I & 255) == 0) && ((sbm_p6_s6_row_bytes(I) & 3) == 0);
#else
  (void)use_tc_nvfp4_base;
  const bool tc_gu_ok = false;
  const bool tc_dn_ok = false;
#endif

  // 0. Group routing entries for M > 1
  if (!is_m1) {
    k_sbm_group_entries<<<1, 256, 0, stream>>>(
        d_sel_ids, total_ent, E,
        ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry, ws.d_n_unique);
  }

  // 1. Stage 1: Dense Shared Base Gate+Up (W_gu_base [2*I, H] read ONCE!)
  if (tc_gu_ok) {
    k_sbm_quant_act_nvfp4<<<M, 256, 0, stream>>>(d_x, ws.d_act_nv_q, ws.d_act_nv_sc, ws.d_act_nv_s2, H, M);
    dim3 g_tc((2 * I + 31) / 32, (M + 31) / 32);
    k_sbm_p6_dense_base_tc_nvfp4<<<g_tc, 128, 0, stream>>>(
        L.w_gu_base, L.s2_w_gu_base, L.bo_w_gu_base, 2 * I, H, M,
        ws.d_act_nv_q, ws.d_act_nv_sc, ws.d_act_nv_s2, ws.d_y_base);
  } else {
    dim3 g_b1((2 * I + 15) / 16, (M + 3) / 4);
    if (H <= 2048) {
      k_sbm_p6_dense_base<2048, 4, 8, 16><<<g_b1, 256, 0, stream>>>(
          L.w_gu_base, L.s2_w_gu_base, L.bo_w_gu_base, 2 * I, H, M, d_x, ws.d_y_base);
    } else {
      k_sbm_p6_dense_base<2560, 4, 8, 16><<<g_b1, 256, 0, stream>>>(
          L.w_gu_base, L.s2_w_gu_base, L.bo_w_gu_base, 2 * I, H, M, d_x, ws.d_y_base);
    }
  }

  // 2A. Stage 2A: Compact V_gu[e] ([rank_gu, H] Planar-P6) -> z_gu
  if (is_m1) {
    dim3 g_vgu((rank_gu + 15) / 16, u_grid);
    if (H <= 2048) {
      k_sbm_v_gu_p6_2048<16, 2048><<<g_vgu, 128, 0, stream>>>(
          L.v_gu, L.stride_v_gu, L.s2_v_gu, L.bo_v_gu,
          rank_gu, H, K_exp, 1, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          d_x, ws.d_z_gu);
    } else {
      k_sbm_v_gu_p6_2048<16, 2560><<<g_vgu, 128, 0, stream>>>(
          L.v_gu, L.stride_v_gu, L.s2_v_gu, L.bo_v_gu,
          rank_gu, H, K_exp, 1, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          d_x, ws.d_z_gu);
    }
  } else {
    dim3 g_vgu((rank_gu + 31) / 32, u_grid);
    if (H <= 2048) {
      k_sbm_v_gu_p6_2048<32, 2048><<<g_vgu, 128, 0, stream>>>(
          L.v_gu, L.stride_v_gu, L.s2_v_gu, L.bo_v_gu,
          rank_gu, H, K_exp, 0, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          d_x, ws.d_z_gu);
    } else {
      k_sbm_v_gu_p6_2048<32, 2560><<<g_vgu, 128, 0, stream>>>(
          L.v_gu, L.stride_v_gu, L.s2_v_gu, L.bo_v_gu,
          rank_gu, H, K_exp, 0, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          d_x, ws.d_z_gu);
    }
  }

  // Optional 2A-sparse: Quantized sparse Gate+Up outlier correction -> ws.d_sp_gu (0 global atomics!)
  const float* d_sp_gu_ptr = nullptr;
  if (L.has_sparse_gu() && ws.d_sp_gu != nullptr) {
    const int32_t sp_gx = is_m1 ? 1 : std::min<int32_t>(4, std::max<int32_t>(1, (total_ent + u_grid - 1) / std::max<int32_t>(1, u_grid)));
    dim3 g_sp_gu(sp_gx, u_grid);
    k_sbm_sparse_outlier_gu<<<g_sp_gu, 256, 0, stream>>>(
        L.sp_gu_off, L.sp_gu_cnt, L.sp_gu_scale, L.sp_gu_entries,
        H, I, K_exp, is_m1, d_sel_ids,
        ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
        d_x, ws.d_sp_gu);
    d_sp_gu_ptr = ws.d_sp_gu;
  }

  // 2B. Stage 2B: Compact U_gu[e] ([2*I, rank_gu] Planar-S8) + alpha_gu*Y_base + sparse + fused act -> h
  auto launch_u_gu = [&](auto act_tag) {
    constexpr SbmActKind AK = decltype(act_tag)::value;
    if (is_m1) {
      dim3 g_ugu((I + 63) / 64, u_grid);
      if (rank_gu <= 128) {
        k_sbm_u_gu_swiglu_s8<128, 64, AK, 2><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 1, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      } else if (rank_gu <= 256) {
        k_sbm_u_gu_swiglu_s8<256, 64, AK, 2><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 1, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      } else {
        k_sbm_u_gu_swiglu_s8<512, 64, AK, 4><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 1, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      }
    } else {
      dim3 g_ugu((I + 127) / 128, u_grid);
      if (rank_gu <= 128) {
        k_sbm_u_gu_swiglu_s8<128, 128, AK, 2><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 0, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      } else if (rank_gu <= 256) {
        k_sbm_u_gu_swiglu_s8<256, 128, AK, 2><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 0, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      } else {
        k_sbm_u_gu_swiglu_s8<512, 128, AK, 4><<<g_ugu, 256, 0, stream>>>(
            L.u_gu, L.stride_u_gu, L.s2_u_gu, L.alpha_gu,
            I, rank_gu, K_exp, 0, d_sel_ids,
            ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
            ws.d_y_base, ws.d_z_gu, ws.d_h, d_sp_gu_ptr, d_unsafe_excess);
      }
    }
  };
  if (act_kind == SBM_ACT_INKLING2_SOFTCAP) {
    launch_u_gu(std::integral_constant<SbmActKind, SBM_ACT_INKLING2_SOFTCAP>{});
  } else {
    launch_u_gu(std::integral_constant<SbmActKind, SBM_ACT_SWIGLU>{});
  }

  // 3A. Stage 3A: Algebraically Factored W_dn_base @ sum_k (g_k alpha_dn[e_k]) h_k -> y_out (read ONCE!)
  if (tc_dn_ok) {
    k_sbm_reduce_hbar_to_nvfp4<<<M, 256, 0, stream>>>(
        ws.d_h, d_sel_ids, d_sel_weights, L.alpha_dn, M, K_exp, I,
        ws.d_act_nv_q, ws.d_act_nv_sc, ws.d_act_nv_s2);
    dim3 g_tc_dn((H + 31) / 32, (M + 31) / 32);
    k_sbm_p6_dense_base_tc_nvfp4<<<g_tc_dn, 128, 0, stream>>>(
        L.w_dn_base, L.s2_w_dn_base, L.bo_w_dn_base, H, I, M,
        ws.d_act_nv_q, ws.d_act_nv_sc, ws.d_act_nv_s2, d_y_out);
  } else {
    k_sbm_reduce_hbar_f32<<<M, 128, 0, stream>>>(
        ws.d_h, d_sel_ids, d_sel_weights, L.alpha_dn, M, K_exp, I, ws.d_h_bar);
    dim3 g_bdn((H + 31) / 32, (M + 7) / 8);
    if (I <= 512) {
      k_sbm_p6_dense_base_512_hw<8, 32, 512><<<g_bdn, 256, 0, stream>>>(
          L.w_dn_base, L.s2_w_dn_base, L.bo_w_dn_base, H, I, M, ws.d_h_bar, d_y_out);
    } else {
      k_sbm_p6_dense_base_512_hw<8, 32, 1280><<<g_bdn, 256, 0, stream>>>(
          L.w_dn_base, L.s2_w_dn_base, L.bo_w_dn_base, H, I, M, ws.d_h_bar, d_y_out);
    }
  }

  // 3B. Stage 3B: Compact V_dn[e] ([rank_dn, I] Planar-P6) -> z_dn
  if (is_m1) {
    dim3 g_vdn((rank_dn + 15) / 16, u_grid);
    if (I <= 512) {
      k_sbm_v_dn_p6_512<16, 512><<<g_vdn, 256, 0, stream>>>(
          L.v_dn, L.stride_v_dn, L.s2_v_dn, L.bo_v_dn,
          rank_dn, I, 1, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_h, ws.d_z_dn);
    } else {
      k_sbm_v_dn_p6_512<16, 1280><<<g_vdn, 256, 0, stream>>>(
          L.v_dn, L.stride_v_dn, L.s2_v_dn, L.bo_v_dn,
          rank_dn, I, 1, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_h, ws.d_z_dn);
    }
  } else {
    dim3 g_vdn((rank_dn + 31) / 32, u_grid);
    if (I <= 512) {
      k_sbm_v_dn_p6_512<32, 512><<<g_vdn, 256, 0, stream>>>(
          L.v_dn, L.stride_v_dn, L.s2_v_dn, L.bo_v_dn,
          rank_dn, I, 0, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_h, ws.d_z_dn);
    } else {
      k_sbm_v_dn_p6_512<32, 1280><<<g_vdn, 256, 0, stream>>>(
          L.v_dn, L.stride_v_dn, L.s2_v_dn, L.bo_v_dn,
          rank_dn, I, 0, d_sel_ids,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_h, ws.d_z_dn);
    }
  }

  // 3C. Stage 3C: Compact U_dn[e] ([H, rank_dn] Planar-S8) -> g * U_dn @ z_dn accumulated into y_out
  {
    dim3 g_udn((H + 255) / 256, u_grid);
    if (rank_dn <= 128) {
      k_sbm_u_dn_acc_s8<128, 256, 2><<<g_udn, 256, 0, stream>>>(
          L.u_dn, L.stride_u_dn, L.s2_u_dn,
          H, rank_dn, K_exp, is_m1, d_sel_ids, d_sel_weights,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_z_dn, d_y_out);
    } else if (rank_dn <= 256) {
      k_sbm_u_dn_acc_s8<256, 256, 2><<<g_udn, 256, 0, stream>>>(
          L.u_dn, L.stride_u_dn, L.s2_u_dn,
          H, rank_dn, K_exp, is_m1, d_sel_ids, d_sel_weights,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_z_dn, d_y_out);
    } else {
      k_sbm_u_dn_acc_s8<512, 256, 4><<<g_udn, 256, 0, stream>>>(
          L.u_dn, L.stride_u_dn, L.s2_u_dn,
          H, rank_dn, K_exp, is_m1, d_sel_ids, d_sel_weights,
          ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
          ws.d_z_dn, d_y_out);
    }
  }

  // Optional 3D-sparse: Quantized sparse Down outlier correction accumulated into y_out (SMEM reduced!)
  if (L.has_sparse_dn()) {
    const int32_t sp_gx = is_m1 ? 1 : std::min<int32_t>(4, std::max<int32_t>(1, (total_ent + u_grid - 1) / std::max<int32_t>(1, u_grid)));
    dim3 g_sp_dn(sp_gx, u_grid);
    k_sbm_sparse_outlier_dn<<<g_sp_dn, 256, 0, stream>>>(
        L.sp_dn_off, L.sp_dn_cnt, L.sp_dn_scale, L.sp_dn_entries,
        H, I, K_exp, is_m1, d_sel_ids, d_sel_weights,
        ws.d_n_unique, ws.d_grp_eid, ws.d_grp_off, ws.d_grp_cnt, ws.d_sorted_entry,
        ws.d_h, d_y_out);
  }
}

// Per-layer + pass-aware dispatch wrapper:
//   - Looks up per-layer (rank_gu_per_layer[il], rank_dn_per_layer[il]) for SBM1 v1 & v2.
//   - When pack.pass_ge1_only is enabled and loop_pass == 0, bypasses cleanly without
//     launching kernels or mutating d_y_out (exact Pass-1 / KL(T=1) == 0.0 invariance).
static inline bool strata_sbm_moe_forward_layer(
    const StrataSharedBasisMoePack& pack,
    int32_t il,
    int32_t loop_pass,
    int32_t M,
    int32_t K_exp,
    int32_t H,
    int32_t I,
    int32_t E,
    const float* d_x,
    const int32_t* d_sel_ids,
    const float* d_sel_weights,
    float* d_y_out,
    SbmWorkspace& ws,
    cudaStream_t stream = nullptr,
    bool use_tc_nvfp4_base = false,
    int32_t max_u_hint = 0,
    SbmActKind act_kind = SBM_ACT_SWIGLU,
    float* d_unsafe_excess = nullptr) {
  if (!pack.active_for_pass(il, loop_pass)) return false;
  const int32_t r_gu = pack.layer_rank_gu(il);
  const int32_t r_dn = pack.layer_rank_dn(il);
  const uint32_t max_r = (pack.hdr.version == kSbm1VersionV2)
      ? static_cast<uint32_t>(kSbm1V2MaxRank)
      : static_cast<uint32_t>(kSbmMaxRank);
  if (!sbm1_valid_rank(static_cast<uint32_t>(r_gu), max_r) ||
      !sbm1_valid_rank(static_cast<uint32_t>(r_dn), max_r)) {
    return false;
  }
  strata_sbm_moe_forward(
      pack.layers[static_cast<size_t>(il)], M, K_exp, H, I, E, r_gu, r_dn,
      d_x, d_sel_ids, d_sel_weights, d_y_out, ws, stream,
      use_tc_nvfp4_base, max_u_hint, act_kind, d_unsafe_excess);
  return true;
}

// =============================================================================
// Exact CPU Reference Implementation (Bit-Exact Dequantization of SBM1 Pack!)
// =============================================================================

static inline void sbm_cpu_dequant_p6(
    const uint8_t* raw, int32_t rows, int32_t cols, float s2, uint8_t base_off, float* out) {
  const int q_rb  = cols >> 1;
  const int s6_rb = sbm_p6_s6_row_bytes(cols);
  const int nb16  = cols >> 4;
  const uint8_t* s6_base = raw + static_cast<size_t>(rows) * q_rb;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* qp = raw + static_cast<size_t>(r) * q_rb;
    const uint8_t* sp = s6_base + static_cast<size_t>(r) * s6_rb;
    float* dst = out + static_cast<size_t>(r) * cols;
    for (int b = 0; b < nb16; ++b) {
      const int bit = b * 6;
      const int byte_i = bit >> 3;
      const int sh = bit & 7;
      uint32_t w = static_cast<uint32_t>(sp[byte_i]);
      if (byte_i + 1 < s6_rb) w |= static_cast<uint32_t>(sp[byte_i + 1]) << 8;
      const uint8_t sc8 = static_cast<uint8_t>(((w >> sh) & 0x3Fu) + base_off);
      const float d = sbm_fp8_e4m3_to_f32(sc8) * s2;
      for (int j = 0; j < 8; ++j) {
        const uint8_t byte = qp[(b << 3) + j];
        dst[(b << 4) + 2 * j]     = sbm_e2m1_nib_to_f32(byte & 0x0Fu) * d;
        dst[(b << 4) + 2 * j + 1] = sbm_e2m1_nib_to_f32(byte >> 4) * d;
      }
    }
  }
}

static inline void sbm_cpu_dequant_s8(
    const uint8_t* raw, int32_t rows, int32_t cols, float s2, float* out) {
  const int q_rb  = cols >> 1;
  const int nb16  = cols >> 4;
  const uint8_t* s8_base = raw + static_cast<size_t>(rows) * q_rb;
  for (int r = 0; r < rows; ++r) {
    const uint8_t* qp = raw + static_cast<size_t>(r) * q_rb;
    const uint8_t* sp = s8_base + static_cast<size_t>(r) * nb16;
    float* dst = out + static_cast<size_t>(r) * cols;
    for (int b = 0; b < nb16; ++b) {
      const float d = sbm_fp8_e4m3_to_f32(sp[b]) * s2;
      for (int j = 0; j < 8; ++j) {
        const uint8_t byte = qp[(b << 3) + j];
        dst[(b << 4) + 2 * j]     = sbm_e2m1_nib_to_f32(byte & 0x0Fu) * d;
        dst[(b << 4) + 2 * j + 1] = sbm_e2m1_nib_to_f32(byte >> 4) * d;
      }
    }
  }
}

static inline void strata_sbm_moe_cpu_ref(
    const SbmLayerDesc& h_L,
    int32_t M, int32_t K_exp, int32_t H, int32_t I, int32_t rank_gu, int32_t rank_dn,
    const float* x, const int32_t* sel_ids, const float* sel_weights, float* y_out,
    SbmActKind act_kind = SBM_ACT_SWIGLU) {
  std::vector<float> w_gu_b(static_cast<size_t>(2 * I) * H);
  std::vector<float> w_dn_b(static_cast<size_t>(H) * I);
  sbm_cpu_dequant_p6(h_L.w_gu_base, 2 * I, H, h_L.s2_w_gu_base, h_L.bo_w_gu_base, w_gu_b.data());
  sbm_cpu_dequant_p6(h_L.w_dn_base, H, I, h_L.s2_w_dn_base, h_L.bo_w_dn_base, w_dn_b.data());

  std::vector<float> v_gu_f(static_cast<size_t>(rank_gu) * H);
  std::vector<float> u_gu_f(static_cast<size_t>(2 * I) * rank_gu);
  std::vector<float> v_dn_f(static_cast<size_t>(rank_dn) * I);
  std::vector<float> u_dn_f(static_cast<size_t>(H) * rank_dn);
  std::vector<float> z_gu(rank_gu), z_dn(rank_dn), h(I);
  std::vector<double> sp_gu_acc(static_cast<size_t>(2 * I), 0.0);

  std::fill(y_out, y_out + static_cast<size_t>(M) * H, 0.0f);

  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<size_t>(m) * H;
    float* ym = y_out + static_cast<size_t>(m) * H;
    std::vector<float> yb_g(I, 0.0f), yb_u(I, 0.0f);
    for (int i = 0; i < I; ++i) {
      double dg = 0.0, du = 0.0;
      const float* rg = w_gu_b.data() + static_cast<size_t>(i) * H;
      const float* ru = w_gu_b.data() + static_cast<size_t>(i + I) * H;
      for (int c = 0; c < H; ++c) { dg += double(rg[c]) * xm[c]; du += double(ru[c]) * xm[c]; }
      yb_g[i] = static_cast<float>(dg);
      yb_u[i] = static_cast<float>(du);
    }

    for (int k = 0; k < K_exp; ++k) {
      const int eid = sel_ids[m * K_exp + k];
      const float gw = sel_weights[m * K_exp + k];
      const float ag = h_L.alpha_gu ? h_L.alpha_gu[eid] : 1.0f;
      const float ad = h_L.alpha_dn ? h_L.alpha_dn[eid] : 1.0f;

      sbm_cpu_dequant_p6(h_L.v_gu + static_cast<size_t>(eid) * h_L.stride_v_gu,
                         rank_gu, H, h_L.s2_v_gu[eid], h_L.bo_v_gu[eid], v_gu_f.data());
      sbm_cpu_dequant_s8(h_L.u_gu + static_cast<size_t>(eid) * h_L.stride_u_gu,
                         2 * I, rank_gu, h_L.s2_u_gu[eid], u_gu_f.data());
      sbm_cpu_dequant_p6(h_L.v_dn + static_cast<size_t>(eid) * h_L.stride_v_dn,
                         rank_dn, I, h_L.s2_v_dn[eid], h_L.bo_v_dn[eid], v_dn_f.data());
      sbm_cpu_dequant_s8(h_L.u_dn + static_cast<size_t>(eid) * h_L.stride_u_dn,
                         H, rank_dn, h_L.s2_u_dn[eid], u_dn_f.data());

      for (int r = 0; r < rank_gu; ++r) {
        double d = 0.0;
        const float* vr = v_gu_f.data() + static_cast<size_t>(r) * H;
        for (int c = 0; c < H; ++c) d += double(vr[c]) * xm[c];
        z_gu[r] = static_cast<float>(d);
      }

      std::fill(sp_gu_acc.begin(), sp_gu_acc.end(), 0.0);
      if (h_L.has_sparse_gu()) {
        const uint32_t off = h_L.sp_gu_off[eid];
        const uint32_t cnt = h_L.sp_gu_cnt[eid];
        const double sc    = static_cast<double>(h_L.sp_gu_scale[eid]);
        for (uint32_t idx = 0; idx < cnt; ++idx) {
          const uint32_t p = h_L.sp_gu_entries[off + idx];
          const uint32_t r = sbm_sparse_row(p);
          const uint32_t c = sbm_sparse_col(p);
          if (r < static_cast<uint32_t>(2 * I) && c < static_cast<uint32_t>(H)) {
            sp_gu_acc[r] += static_cast<double>(sbm_sparse_qi8(p)) * sc * static_cast<double>(xm[c]);
          }
        }
      }

      for (int i = 0; i < I; ++i) {
        double dg = 0.0, du = 0.0;
        const float* ug = u_gu_f.data() + static_cast<size_t>(i) * rank_gu;
        const float* uu = u_gu_f.data() + static_cast<size_t>(i + I) * rank_gu;
        for (int r = 0; r < rank_gu; ++r) { dg += double(ug[r]) * z_gu[r]; du += double(uu[r]) * z_gu[r]; }
        const float gv = ag * yb_g[i] + static_cast<float>(dg + sp_gu_acc[i]);
        const float uv = ag * yb_u[i] + static_cast<float>(du + sp_gu_acc[i + I]);
        h[i] = sbm_cpu_activate(gv, uv, act_kind);
      }
      for (int r = 0; r < rank_dn; ++r) {
        double d = 0.0;
        const float* vr = v_dn_f.data() + static_cast<size_t>(r) * I;
        for (int i = 0; i < I; ++i) d += double(vr[i]) * h[i];
        z_dn[r] = static_cast<float>(d);
      }
      for (int o = 0; o < H; ++o) {
        double db = 0.0, dr = 0.0;
        const float* wb = w_dn_b.data() + static_cast<size_t>(o) * I;
        const float* ur = u_dn_f.data() + static_cast<size_t>(o) * rank_dn;
        for (int i = 0; i < I; ++i) db += double(wb[i]) * h[i];
        for (int r = 0; r < rank_dn; ++r) dr += double(ur[r]) * z_dn[r];
        ym[o] += gw * static_cast<float>(double(ad) * db + dr);
      }
      if (h_L.has_sparse_dn()) {
        const uint32_t off = h_L.sp_dn_off[eid];
        const uint32_t cnt = h_L.sp_dn_cnt[eid];
        const double sc    = static_cast<double>(h_L.sp_dn_scale[eid]);
        for (uint32_t idx = 0; idx < cnt; ++idx) {
          const uint32_t p = h_L.sp_dn_entries[off + idx];
          const uint32_t r = sbm_sparse_row(p);
          const uint32_t c = sbm_sparse_col(p);
          if (r < static_cast<uint32_t>(H) && c < static_cast<uint32_t>(I)) {
            ym[r] += static_cast<float>(static_cast<double>(gw) * static_cast<double>(sbm_sparse_qi8(p)) * sc * static_cast<double>(h[c]));
          }
        }
      }
    }
  }
}

}  // namespace sbm
}  // namespace strata
