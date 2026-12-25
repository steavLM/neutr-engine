// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_photon.cuh — Opt-In (:8086 Superluminal ONLY)
//   Glimmer-PHOTON GHF1 Runtime (C=4 or C=8, M_win=8192, tail_exact>=2048)
//
// Adapts Qwen PHOTON v5 (`strata_photon_kernels.cuh`) to Meta Muse Glimmer 1.5
// (`52L = 39 SWA-2048 + 13 Global NoPE`, H=6656, Hkv=2, Hd=128, NVFP4):
//   - ZERO GDN layers -> no recurrent S-matrix anchor/jump gates needed!
//   - Stage 1 (L0..L2 exact) -> RMS-energy-preserving BF16 pool (`d_hbar` -> `d_coarse`)
//   - Stage 2 (L3..L51 coarse M_c = M_win/C) + 13L Global Skip-KV MLP
//     (`SH=1024 -> SO=512` [dK | dV], full-rate 1:1 KV positions -> exact
//      QSA-4M L1/L2/L3, Orbital C2C offsets, and prov_spans alignment!)
//   - `tail_exact >= 2048` ensures the live SWA-2048 ring is 100% bit-exact.
//   - `8192 = 128*64 = 256*32 = 1024*8 = 2048*4` aligns cleanly with KIVI-2 blk64.
//   - Strictly 0 B VRAM allocated when unloaded; fail-closed on :8085 / TP!
//   - All kernels use 2-pass streaming reductions for guaranteed 0B stack/spills.
// =============================================================================
#ifndef STRATA_GLIMMER_PHOTON_CUH
#define STRATA_GLIMMER_PHOTON_CUH

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__) || defined(__unix__)
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "strata_glimmer_attn_kv.cuh"

namespace glimmer_photon {

// Tier isolation magic: "ORBS" (0x4F524253u, :8086 Superluminal ONLY)
static constexpr uint32_t kPhotonTierMagic     = 0x4F524253u;
static constexpr char     kGhf1Magic[4]        = {'G', 'H', 'F', '1'};
static constexpr uint32_t kGhf1Version         = 1u;

// Meta Muse Glimmer 1.5 geometry invariants
static constexpr int32_t kPhotonHidden         = 6656;
static constexpr int32_t kPhotonGlobalLayers   = 13;
static constexpr int32_t kPhotonHkv            = 2;
static constexpr int32_t kPhotonHd             = 128;
static constexpr int32_t kPhotonKvDim          = kPhotonHkv * kPhotonHd;       // 256
static constexpr int32_t kPhotonSkipHiddenDef  = 1024;
static constexpr int32_t kPhotonSkipOutDim     = kPhotonKvDim * 2;             // 512 (dK | dV)
static constexpr int32_t kPhotonMaxWinToks     = 8192;                         // 128 * blk64
static constexpr int32_t kPhotonWinAlign       = 64;                           // KIVI-2 blk64 aligned
static constexpr int32_t kPhotonSubWinToks     = 1024;
static constexpr int32_t kPhotonMaxSubWins     = kPhotonMaxWinToks / kPhotonSubWinToks; // 8
static constexpr int32_t kPhotonMinTailExact   = 2048;                         // full SWA-2048 window
static constexpr int32_t kPhotonEarlyLayersDef = 3;                            // L0..L2 exact
static constexpr int32_t kPhotonSkipTileToks   = 1024;
static constexpr int32_t kPhotonMaxSkipHidden  = 2048;
static constexpr int32_t kPhotonSalienceBlkTok = 32;   // matches QSA-4M L1 32-tok block granularity
static constexpr int32_t kPhotonMaxSalienceBlk = kPhotonMaxWinToks / kPhotonSalienceBlkTok;  // 256
static constexpr int32_t kPhotonMaxSaliencePerWin = 2;  // strict <= 2 salient spans per 8K window

// Regime-1 / Regime-3 band-pass constants for forward-only intrinsic salience:
//   Regime 1 (< 0.08): repetitive/flat prose -> shed (score = 0)
//   Regime 2 ([0.08, 1.45], non-uniform): structured surprising facts -> score > 0
//   Regime 3 (> 1.45, or > 1.15 with flat burst_ratio < 0.25): random noise flood -> shed (score = 0)
static constexpr float kSalienceRegime1Floor   = 0.08f;
static constexpr float kSalienceRegime3Ceil    = 1.45f;
static constexpr float kSalienceHighNoiseMean  = 1.15f;
static constexpr float kSalienceHighNoiseBurst = 0.25f;
static constexpr float kSalienceMinAbsScore    = 0.18f;

// Opt-in (:8086 Superluminal ONLY) Stage-1 intrinsic salience gate.
// Strictly returns false on :8085 lossless or multi-GPU TP regardless of env var.
inline bool intrinsic_salience_enabled(bool is_superluminal, bool is_tp) noexcept {
  if (!is_superluminal || is_tp) return false;
  const char* ev = std::getenv("STRATA_PHOTON_INTRINSIC_SALIENCE");
  if (ev == nullptr || ev[0] == '\0') return false;
  return (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "true") == 0 || std::strcmp(ev, "on") == 0);
}

// Error codes aligned with GLIMMER_W8_*
static constexpr int32_t kPhotonOk             = 0;
static constexpr int32_t kPhotonErrInvalid     = -1;
static constexpr int32_t kPhotonErrSuperDenied = -2;
static constexpr int32_t kPhotonErrIo          = -4;
static constexpr int32_t kPhotonErrCuda        = -5;

// =============================================================================
// 1. GHF1 Binary Format Header (64B LE, IEEE CRC32 over [0..60) + trailing payload CRC32)
// =============================================================================

struct Ghf1Header {
  char     magic[4];           // [0..4]   "GHF1"
  uint32_t version;            // [4..8]   1
  uint32_t tier_magic;         // [8..12]  0x4F524253u ("ORBS", :8086 ONLY)
  uint32_t flags;              // [12..16] 0 (reserved)
  uint64_t tier_commit_hash;   // [16..24] non-zero :8086 tier commit hash
  uint32_t hidden_size;        // [24..28] 6656
  uint32_t num_global_layers;  // [28..32] 13
  uint32_t num_kv_heads;       // [32..36] 2
  uint32_t head_dim;           // [36..40] 128
  uint32_t compress_factor;    // [40..44] 4 or 8
  uint32_t skip_hidden_dim;    // [44..48] 1024 (1..2048)
  uint32_t skip_out_dim;       // [48..52] 512 (256 dK | 256 dV)
  uint16_t win_tokens;         // [52..54] 8192 (multiple of 64, <= 8192)
  uint16_t tail_exact;         // [54..56] >= 2048 (restores live SWA-2048 ring verbatim)
  uint16_t k_early_layers;     // [56..58] 1..3 (default 3)
  uint16_t reserved0;          // [58..60] 0
  uint32_t header_crc32;       // [60..64] IEEE CRC32 over bytes [0..60)
};
static_assert(sizeof(Ghf1Header) == 64, "Ghf1Header must be exactly 64 bytes");

inline uint32_t crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t n) noexcept {
  uint32_t c = crc;
  for (size_t i = 0; i < n; ++i) {
    c ^= static_cast<uint32_t>(data[i]);
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
  }
  return c;
}

inline uint32_t crc32_ieee(const uint8_t* data, size_t n) noexcept {
  return ~crc32_ieee_update(0xFFFFFFFFu, data, n);
}

inline size_t ghf1_layer_payload_bytes(uint32_t C, uint32_t H, uint32_t SH, uint32_t SO) noexcept {
  const size_t norm_b  = static_cast<size_t>(C) * H * sizeof(float);
  const size_t bias_b  = static_cast<size_t>(C) * H * sizeof(float);
  const size_t conv_b  = 4u * static_cast<size_t>(H) * sizeof(float);
  const size_t diff_b  = static_cast<size_t>(H) * sizeof(float);
  const size_t alpha_b = static_cast<size_t>(C) * 2u * sizeof(float);
  const size_t w1_b    = static_cast<size_t>(SH) * H * sizeof(__half);
  const size_t w2_b    = static_cast<size_t>(SO) * SH * sizeof(__half);
  return norm_b + bias_b + conv_b + diff_b + alpha_b + w1_b + w2_b;
}

inline size_t ghf1_expected_payload_bytes(const Ghf1Header& hdr) noexcept {
  return static_cast<size_t>(hdr.num_global_layers) *
         ghf1_layer_payload_bytes(
             hdr.compress_factor, hdr.hidden_size, hdr.skip_hidden_dim, hdr.skip_out_dim);
}

inline bool validate_ghf1_header(const Ghf1Header& hdr, uint64_t expected_commit_hash,
                                 std::string* err_out = nullptr) {
  auto fail = [&](const char* msg) -> bool {
    if (err_out) *err_out = msg;
    return false;
  };
  if (std::memcmp(hdr.magic, kGhf1Magic, 4) != 0) return fail("bad GHF1 magic");
  if (hdr.version != kGhf1Version) return fail("unsupported GHF1 version");
  if (hdr.tier_magic != kPhotonTierMagic) return fail("tier_magic != ORBS (0x4F524253)");
  if (hdr.flags != 0u || hdr.reserved0 != 0u) return fail("non-zero reserved/flags field");
  if (hdr.tier_commit_hash == 0ULL) return fail("zero tier_commit_hash");
  if (expected_commit_hash != 0ULL && hdr.tier_commit_hash != expected_commit_hash) {
    return fail("tier_commit_hash mismatch");
  }
  const uint32_t exp_crc = crc32_ieee(reinterpret_cast<const uint8_t*>(&hdr), 60u);
  if (hdr.header_crc32 != exp_crc) return fail("header CRC32 mismatch");
  if (hdr.hidden_size != static_cast<uint32_t>(kPhotonHidden)) return fail("hidden_size != 6656");
  if (hdr.num_global_layers != static_cast<uint32_t>(kPhotonGlobalLayers)) {
    return fail("num_global_layers != 13");
  }
  if (hdr.num_kv_heads != static_cast<uint32_t>(kPhotonHkv)) return fail("num_kv_heads != 2");
  if (hdr.head_dim != static_cast<uint32_t>(kPhotonHd)) return fail("head_dim != 128");
  if (hdr.compress_factor != 4u && hdr.compress_factor != 8u) {
    return fail("compress_factor must be 4 or 8");
  }
  if (hdr.skip_hidden_dim == 0u || hdr.skip_hidden_dim > static_cast<uint32_t>(kPhotonMaxSkipHidden)) {
    return fail("invalid skip_hidden_dim");
  }
  if (hdr.skip_out_dim != static_cast<uint32_t>(kPhotonSkipOutDim)) {
    return fail("skip_out_dim != 512");
  }
  if (hdr.win_tokens == 0u || hdr.win_tokens > static_cast<uint16_t>(kPhotonMaxWinToks) ||
      (hdr.win_tokens % static_cast<uint16_t>(kPhotonWinAlign)) != 0u) {
    return fail("win_tokens must be multiple of 64 in [64, 8192]");
  }
  if (hdr.tail_exact < static_cast<uint16_t>(kPhotonMinTailExact)) {
    return fail("tail_exact must be >= 2048 to preserve live SWA-2048 ring");
  }
  if (hdr.k_early_layers == 0u || hdr.k_early_layers > 3u) {
    return fail("k_early_layers must be in [1, 3]");
  }
  return true;
}

// =============================================================================
// 2. Skip-KV Weights & Optional Teacher-Tap Calibration Hook
// =============================================================================

struct GlimmerPhotonSkipLayer {
  float*  norm_w       = nullptr;  // [C, H] FP32
  float*  pos_bias     = nullptr;  // [C, H] FP32
  float*  conv_w       = nullptr;  // [4, H] FP32
  float*  diff_w       = nullptr;  // [H] FP32
  float*  coarse_alpha = nullptr;  // [C, 2] FP32 ([r][0]=alpha_k, [r][1]=alpha_v)
  __half* w1           = nullptr;  // [SH, H] FP16 (row-major)
  __half* w2           = nullptr;  // [SO, SH] FP16 (row-major)
  int32_t skip_hidden  = kPhotonSkipHiddenDef;
};

// Nullable hook for offline GHF1 calibration (Pass A exact / Pass B coarse).
// Zero overhead when nullptr on normal serving paths.
struct GlimmerPhotonTeacherHook {
  bool    is_coarse_pass = false;
  int32_t n_toks         = 0;
  int32_t M_c            = 0;
  void*   user_ctx       = nullptr;
  void (*on_l2_hbar)(void* ctx, const __nv_bfloat16* d_hbar, int32_t n_toks,
                     cudaStream_t stream) = nullptr;
  void (*on_global_kv)(void* ctx, int32_t g_idx, bool is_coarse,
                       const __nv_bfloat16* d_k, const __nv_bfloat16* d_v,
                       int32_t n_rows, cudaStream_t stream) = nullptr;
};

struct GlimmerPhotonPassCtx {
  // mode: 0 = off (or Pass A exact w/ teacher_hook), 1 = Stage 1 (L0..K_early-1 exact),
  //       2 = Stage 2 (coarse + optional Skip-KV), 3 = Stage-3b exact refresh (no SWA commit!)
  int32_t mode              = 0;
  int32_t win_base_pos      = 0;
  int32_t win_tokens        = 0;
  int32_t compress_factor   = 8;
  int32_t k_early_layers    = kPhotonEarlyLayersDef;
  int32_t swa_pos0          = 0;
  int32_t glob_pos0         = 0;
  bool    use_skip_kv_write = false;
  __nv_bfloat16* d_hbar_dst = nullptr; // Stage 1 destination slice in d_hbar
  __nv_bfloat16* d_k_tmp    = nullptr; // Optional override for Pass A/B pre-norm K tap buffer
  __nv_bfloat16* d_v_tmp    = nullptr; // Optional override for Pass A/B pre-norm V tap buffer
  int32_t k_tmp_cap         = 0;       // Row capacity of d_k_tmp / d_v_tmp
  GlimmerPhotonTeacherHook* teacher_hook = nullptr;
};

// =============================================================================
// 3. Zero-Spill Device Kernels (2-pass streaming reductions, 0B stack/local!)
// =============================================================================

__device__ __forceinline__ float photon_warp_sum(float v) noexcept {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

// 3a. Stage 1 -> Stage 2 RMS-energy-preserving BF16 pooling (`[C * M_c, 6656]` -> `[M_c, 6656]`)
//     Optionally accumulates per-1024-token sub-window RMS energy ratio into `d_subwin_rms`.
//     Grid: M_c, Block: 256 (0B stack/local across sm_86/sm_89/sm_120a/sm_121a).
template <int C>
__global__ __launch_bounds__(256)
void k_glimmer_photon_rmspool(
    const __nv_bfloat16* __restrict__ h_in,         // [C * M_c, 6656] BF16
    __nv_bfloat16*       __restrict__ h_coarse_out, // [M_c, 6656] BF16
    int32_t                           M_c,
    float*               __restrict__ d_subwin_rms = nullptr, // [kPhotonMaxSubWins] FP32
    int32_t                           tok_off      = 0) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr float kInvC = 1.0f / static_cast<float>(C);
  const int32_t m   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (m >= M_c) return;

  __shared__ float s_red[8];
  __shared__ float s_tok_sq;
  __shared__ float s_pool_sq;

  // Pass 1: accumulate mean token energy and pooled energy (26 dims/thread, no local array).
  float tok_sq  = 0.0f;
  float pool_sq = 0.0f;
  for (int32_t d = tid; d < kPhotonHidden; d += 256) {
    float mean_v = 0.0f;
    #pragma unroll
    for (int r = 0; r < C; ++r) {
      const float v = __bfloat162float(
          __ldg(h_in + static_cast<size_t>(m * C + r) * kPhotonHidden + d));
      mean_v += v;
      tok_sq = fmaf(v, v, tok_sq);
    }
    mean_v *= kInvC;
    pool_sq = fmaf(mean_v, mean_v, pool_sq);
  }
  tok_sq  = photon_warp_sum(tok_sq);
  pool_sq = photon_warp_sum(pool_sq);
  if ((tid & 31) == 0) s_red[tid >> 5] = tok_sq;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) s += s_red[w];
    s_tok_sq = s * kInvC;
  }
  __syncthreads();
  if ((tid & 31) == 0) s_red[tid >> 5] = pool_sq;
  __syncthreads();
  if (tid == 0) {
    float s = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) s += s_red[w];
    s_pool_sq = fmaxf(s, 1.0e-12f);
    if (d_subwin_rms != nullptr) {
      const int32_t sw = (tok_off + m * C) / kPhotonSubWinToks;
      if (sw >= 0 && sw < kPhotonMaxSubWins) {
        const float ratio = sqrtf(fmaxf(s_tok_sq, 1.0e-12f) / s_pool_sq);
        atomicAdd(d_subwin_rms + sw, ratio);
      }
    }
  }
  __syncthreads();

  const float scale = (s_tok_sq > 1.0e-12f) ? fminf(sqrtf(s_tok_sq / s_pool_sq), 4.0f) : 1.0f;

  // Pass 2: write RMS-energy-preserving pooled BF16 row.
  __nv_bfloat16* dst = h_coarse_out + static_cast<size_t>(m) * kPhotonHidden;
  for (int32_t d = tid; d < kPhotonHidden; d += 256) {
    float mean_v = 0.0f;
    #pragma unroll
    for (int r = 0; r < C; ++r) {
      mean_v += __bfloat162float(
          __ldg(h_in + static_cast<size_t>(m * C + r) * kPhotonHidden + d));
    }
    dst[d] = __float2bfloat16_rn(mean_v * kInvC * scale);
  }
}

// 3b. Skip-KV Pre-MLP: 4-tap causal depthwise conv + intra-chunk mean diff
//     + phase-r RMSNorm + bias -> FP16 `[T_tile, 6656]`.
//     2-pass streaming reduction -> guaranteed 0B stack/spills!
//     Grid: T_tile, Block: 256.
template <int C>
__device__ __forceinline__ float photon_skip_eval_u(
    const __nv_bfloat16* __restrict__ h_bar_full,
    const float*         __restrict__ conv_w,
    const float*         __restrict__ diff_w,
    int32_t                           c0,
    int32_t                           r,
    int32_t                           t1,
    int32_t                           t2,
    int32_t                           t3,
    int32_t                           d) noexcept {
  constexpr float kInvC = 1.0f / static_cast<float>(C);
  float cmean = 0.0f;
  float cur_h = 0.0f;
  #pragma unroll
  for (int j = 0; j < C; ++j) {
    const float v = __bfloat162float(
        __ldg(h_bar_full + static_cast<size_t>(c0 + j) * kPhotonHidden + d));
    if (j == r) cur_h = v;
    cmean += v;
  }
  cmean *= kInvC;
  const float hm3 = __bfloat162float(__ldg(h_bar_full + static_cast<size_t>(t3) * kPhotonHidden + d));
  const float hm2 = __bfloat162float(__ldg(h_bar_full + static_cast<size_t>(t2) * kPhotonHidden + d));
  const float hm1 = __bfloat162float(__ldg(h_bar_full + static_cast<size_t>(t1) * kPhotonHidden + d));
  const float cv = __ldg(conv_w + 0 * kPhotonHidden + d) * hm3
                 + __ldg(conv_w + 1 * kPhotonHidden + d) * hm2
                 + __ldg(conv_w + 2 * kPhotonHidden + d) * hm1
                 + __ldg(conv_w + 3 * kPhotonHidden + d) * cur_h;
  return cur_h + __ldg(diff_w + d) * (cur_h - cmean) + cv;
}

template <int C>
__global__ __launch_bounds__(256)
void k_glimmer_photon_skip_conv_diff_rmsnorm(
    const __nv_bfloat16* __restrict__ h_bar_full, // [N_tok, 6656] BF16
    const float*         __restrict__ conv_w,     // [4, 6656] FP32
    const float*         __restrict__ diff_w,     // [6656] FP32
    const float*         __restrict__ norm_wc,    // [C, 6656] FP32
    const float*         __restrict__ pos_bc,     // [C, 6656] FP32
    __half*              __restrict__ x_out,      // [T_tile, 6656] FP16
    int32_t                           tile_offset,
    int32_t                           T_tile,
    float                             eps) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  const int32_t lt  = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (lt >= T_tile) return;

  const int32_t t  = tile_offset + lt;
  const int32_t c0 = t & ~(C - 1);
  const int32_t r  = t & (C - 1);
  const int32_t t1 = (t >= 1) ? (t - 1) : 0;
  const int32_t t2 = (t >= 2) ? (t - 2) : 0;
  const int32_t t3 = (t >= 3) ? (t - 3) : 0;

  float sq = 0.0f;
  for (int32_t d = tid; d < kPhotonHidden; d += 256) {
    const float u = photon_skip_eval_u<C>(h_bar_full, conv_w, diff_w, c0, r, t1, t2, t3, d);
    sq = fmaf(u, u, sq);
  }
  sq = photon_warp_sum(sq);
  __shared__ float s_red[8];
  if ((tid & 31) == 0) s_red[tid >> 5] = sq;
  __syncthreads();
  if (tid == 0) {
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    s_red[0] = rsqrtf(tot / static_cast<float>(kPhotonHidden) + eps);
  }
  __syncthreads();
  const float inv = s_red[0];

  const float* nw = norm_wc + static_cast<size_t>(r) * kPhotonHidden;
  const float* pb = pos_bc + static_cast<size_t>(r) * kPhotonHidden;
  __half* dst = x_out + static_cast<size_t>(lt) * kPhotonHidden;
  for (int32_t d = tid; d < kPhotonHidden; d += 256) {
    const float u = photon_skip_eval_u<C>(h_bar_full, conv_w, diff_w, c0, r, t1, t2, t3, d);
    dst[d] = __float2half_rn(u * inv * __ldg(nw + d) + __ldg(pb + d));
  }
}

// 3c. In-place FP16 SiLU activation between w1 and w2.
__global__ __launch_bounds__(256)
void k_glimmer_photon_silu_f16_inplace(__half* __restrict__ x, size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
  if (i >= n) return;
  const float v = __half2float(x[i]);
  x[i] = __float2half_rn(v / (1.0f + expf(-v)));
}

// 3d. Reconstruct full-rate Global NoPE BF16 K/V (`[T_tile, 2, 128]`) via causal left-chunk
//     interpolation of coarse `[M_c, 2, 128]` K/V + Skip-KV delta (`[T_tile, 512]`: dK|dV).
//     Grid: dim3(T_tile, 2), Block: 128 (1 thread = 1 dim of Hd=128).
template <int C>
__global__ __launch_bounds__(128)
void k_glimmer_photon_skip_kv_interp_bf16(
    const __nv_bfloat16* __restrict__ k_coarse,     // [M_c, 2, 128] BF16
    const __nv_bfloat16* __restrict__ v_coarse,     // [M_c, 2, 128] BF16
    const float*         __restrict__ skip_out,     // [T_tile, 512] FP32 (0..255 dK, 256..511 dV)
    const float*         __restrict__ coarse_alpha, // [C, 2] FP32 (nullable -> 1.0)
    __nv_bfloat16*       __restrict__ k_out,        // [T_tile, 2, 128] BF16
    __nv_bfloat16*       __restrict__ v_out,        // [T_tile, 2, 128] BF16
    int32_t                           tile_offset,
    int32_t                           T_tile,
    int32_t                           M_c) {
  static_assert(C == 4 || C == 8, "PHOTON compress factor C must be 4 or 8");
  constexpr int32_t C_SHIFT = (C == 4) ? 2 : 3;
  const int32_t lt = static_cast<int32_t>(blockIdx.x);
  const int32_t h  = static_cast<int32_t>(blockIdx.y);
  const int32_t d  = static_cast<int32_t>(threadIdx.x);
  if (lt >= T_tile || h >= kPhotonHkv || d >= kPhotonHd) return;

  const int32_t rel_t  = tile_offset + lt;
  const int32_t m_raw  = rel_t >> C_SHIFT;
  const int32_t m      = (m_raw < M_c) ? m_raw : (M_c - 1);
  const int32_t m_prev = (m > 0) ? (m - 1) : 0;
  const int32_t r      = rel_t & (C - 1);

  const float ak = coarse_alpha ? __ldg(coarse_alpha + r * 2 + 0) : 1.0f;
  const float av = coarse_alpha ? __ldg(coarse_alpha + r * 2 + 1) : 1.0f;

  const size_t o_prev = static_cast<size_t>(m_prev) * kPhotonKvDim + static_cast<size_t>(h * kPhotonHd + d);
  const size_t o_cur  = static_cast<size_t>(m)      * kPhotonKvDim + static_cast<size_t>(h * kPhotonHd + d);
  const float kp = __bfloat162float(__ldg(k_coarse + o_prev));
  const float kc = __bfloat162float(__ldg(k_coarse + o_cur));
  const float vp = __bfloat162float(__ldg(v_coarse + o_prev));
  const float vc = __bfloat162float(__ldg(v_coarse + o_cur));

  const float* so = skip_out + static_cast<size_t>(lt) * kPhotonSkipOutDim;
  const float kv = ((1.0f - ak) * kp + ak * kc) + __ldg(so + h * kPhotonHd + d);
  const float vv = ((1.0f - av) * vp + av * vc) + __ldg(so + kPhotonKvDim + h * kPhotonHd + d);

  const size_t out_off = static_cast<size_t>(lt) * kPhotonKvDim + static_cast<size_t>(h * kPhotonHd + d);
  k_out[out_off] = __float2bfloat16_rn(kv);
  v_out[out_off] = __float2bfloat16_rn(vv);
}

// 3e. Extract pre-norm Global NoPE K/V (`[n_rows, 2, 128]` BF16) from packed `d_qkvg`
//     (K at +q_dim, V at +q_dim + kv_dim, row stride qkvg_stride).
//     Grid: dim3(n_rows, 2), Block: 128.
__global__ __launch_bounds__(128)
void k_glimmer_photon_extract_kv_bf16(
    const __nv_bfloat16* __restrict__ qkvg,
    int32_t                           qkvg_stride,
    int32_t                           q_dim,
    int32_t                           kv_dim,
    __nv_bfloat16*       __restrict__ k_out,
    __nv_bfloat16*       __restrict__ v_out,
    int32_t                           n_rows) {
  const int32_t t = static_cast<int32_t>(blockIdx.x);
  const int32_t h = static_cast<int32_t>(blockIdx.y);
  const int32_t d = static_cast<int32_t>(threadIdx.x);
  if (t >= n_rows || h >= kPhotonHkv || d >= kPhotonHd) return;
  const __nv_bfloat16* row = qkvg + static_cast<size_t>(t) * static_cast<size_t>(qkvg_stride);
  const size_t dst = static_cast<size_t>(t) * kPhotonKvDim + static_cast<size_t>(h * kPhotonHd + d);
  k_out[dst] = __ldg(row + q_dim + h * kPhotonHd + d);
  v_out[dst] = __ldg(row + q_dim + kv_dim + h * kPhotonHd + d);
}

// 3f. Write reconstructed pre-norm BF16 K/V (`[T_tile, 2, 128]`) into Global NoPE KV cache,
//     applying unweighted `k_norm` (exact match to `k_fused_qknorm_rope_kvstore<true, *, true>`)
//     and optional NVFP4Block16KV packing.
//     Grid: dim3(T_tile, 2), Block: 64.
template <bool GLOBAL_IS_NVFP4>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(64, 4)
#else
__global__ __launch_bounds__(64, 8)
#endif
void k_glimmer_photon_write_global_kv(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t*             __restrict__ global_layer_bytes,
    int32_t                           dst_pos0,
    int32_t                           T_tile,
    float                             eps) {
  const int32_t lt   = static_cast<int32_t>(blockIdx.x);
  const int32_t h_kv = static_cast<int32_t>(blockIdx.y);
  const int32_t tid  = static_cast<int32_t>(threadIdx.x);  // 0..63
  if (lt >= T_tile || h_kv >= kPhotonHkv) return;

  const int32_t d0   = tid;
  const int32_t d1   = tid + 64;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t pos  = dst_pos0 + lt;

  const size_t base = static_cast<size_t>(lt) * kPhotonKvDim + static_cast<size_t>(h_kv * kPhotonHd);
  const float kx0 = glimmer_attn::bf16_to_f32(__ldg(k_in + base + d0));
  const float kx1 = glimmer_attn::bf16_to_f32(__ldg(k_in + base + d1));
  const __nv_bfloat16 vb0 = __ldg(v_in + base + d0);
  const __nv_bfloat16 vb1 = __ldg(v_in + base + d1);

  __shared__ float s_w[2];
  const float ksq = photon_warp_sum(kx0 * kx0 + kx1 * kx1);
  if (lane == 0) s_w[warp] = ksq;
  __syncthreads();
  const float kinv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / static_cast<float>(kPhotonHd)) + eps);
  const float k0 = kx0 * kinv;
  const float k1 = kx1 * kinv;

  const int32_t blk = pos >> 4;
  const int32_t tr  = pos & 15;
  if constexpr (!GLOBAL_IS_NVFP4) {
    auto* slot_ptr = reinterpret_cast<glimmer_attn::BF16Block16KV*>(global_layer_bytes);
    slot_ptr[blk].head[h_kv].k[tr][d0] = glimmer_attn::f32_to_bf16(k0);
    slot_ptr[blk].head[h_kv].k[tr][d1] = glimmer_attn::f32_to_bf16(k1);
    slot_ptr[blk].head[h_kv].v[tr][d0] = vb0;
    slot_ptr[blk].head[h_kv].v[tr][d1] = vb1;
  } else {
    __shared__ float s_k[kPhotonHd];
    __shared__ float s_v[kPhotonHd];
    s_k[d0] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k0));
    s_k[d1] = glimmer_attn::bf16_to_f32(glimmer_attn::f32_to_bf16(k1));
    s_v[d0] = glimmer_attn::bf16_to_f32(vb0);
    s_v[d1] = glimmer_attn::bf16_to_f32(vb1);
    __syncthreads();
    if (tid < 16) {
      const bool is_v = (tid >= 8);
      const int32_t b16 = tid & 7;
      const float* src_blk = (is_v ? s_v : s_k) + b16 * 16;
      float vals[16];
      #pragma unroll
      for (int i = 0; i < 16; ++i) vals[i] = src_blk[i];
      uint2 q_blk;
      uint8_t sc_blk;
      glimmer_attn::quant_block16_nvfp4<false>(vals, 1.0f, q_blk, sc_blk);
      auto* slot_ptr = reinterpret_cast<glimmer_attn::NVFP4Block16KV*>(global_layer_bytes);
      auto& ht = slot_ptr[blk].head[h_kv];
      if (!is_v) {
        reinterpret_cast<uint2*>(ht.k_q[tr])[b16] = q_blk;
        ht.k_sc[tr][b16] = sc_blk;
      } else {
        reinterpret_cast<uint2*>(ht.v_q[tr])[b16] = q_blk;
        ht.v_sc[tr][b16] = sc_blk;
      }
    }
  }
}

// 3g. Forward-only Stage-1 per-32-tok-block intrinsic salience with Regime-3 band-pass filter.
//     Reads early-layer exact hidden states `d_hbar` ([win_tokens, 6656] BF16) and writes
//     one band-pass salience score per 32-token block (`n_blks <= 256`).
//     Zero local arrays -> guaranteed 0 B stack/spills across sm_86/sm_89/sm_120a/sm_121a.
//     Grid: n_blks, Block: 256.
__global__ __launch_bounds__(256)
void k_glimmer_photon_block_salience_bf16(
    const __nv_bfloat16* __restrict__ h_bar,       // [win_tokens, 6656] BF16
    float*               __restrict__ d_scores,    // [n_blks] FP32
    int32_t                           win_tokens,
    int32_t                           n_blks) {
  const int32_t b   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (b >= n_blks) return;

  const int32_t tok_base = b * kPhotonSalienceBlkTok;
  if (tok_base + kPhotonSalienceBlkTok > win_tokens) {
    if (tid == 0) d_scores[b] = 0.0f;
    return;
  }

  __shared__ float s_innov[kPhotonSalienceBlkTok];
  __shared__ float s_energy[kPhotonSalienceBlkTok];
  __shared__ float s_red0[8];
  __shared__ float s_red1[8];
  __shared__ float s_red2[8];

  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  for (int32_t t = 0; t < kPhotonSalienceBlkTok; ++t) {
    const int32_t g_cur  = tok_base + t;
    const int32_t g_prev = (g_cur > 0) ? (g_cur - 1) : 0;
    const __nv_bfloat16* p_cur  = h_bar + static_cast<size_t>(g_cur) * kPhotonHidden;
    const __nv_bfloat16* p_prev = h_bar + static_cast<size_t>(g_prev) * kPhotonHidden;

    float sq_cur  = 0.0f;
    float sq_prev = 0.0f;
    float sq_diff = 0.0f;
    for (int32_t d = tid; d < kPhotonHidden; d += 256) {
      const float hc = __bfloat162float(__ldg(p_cur + d));
      const float hp = __bfloat162float(__ldg(p_prev + d));
      const float df = hc - hp;
      sq_cur  = fmaf(hc, hc, sq_cur);
      sq_prev = fmaf(hp, hp, sq_prev);
      sq_diff = fmaf(df, df, sq_diff);
    }

    sq_cur  = photon_warp_sum(sq_cur);
    sq_prev = photon_warp_sum(sq_prev);
    sq_diff = photon_warp_sum(sq_diff);
    if (lane == 0) {
      s_red0[warp] = sq_cur;
      s_red1[warp] = sq_prev;
      s_red2[warp] = sq_diff;
    }
    __syncthreads();

    if (tid == 0) {
      float tc = 0.0f, tp = 0.0f, td = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        tc += s_red0[w];
        tp += s_red1[w];
        td += s_red2[w];
      }
      s_energy[t] = tc * (1.0f / static_cast<float>(kPhotonHidden));
      if (g_cur == 0) {
        s_innov[t] = 0.0f;
      } else {
        const float denom = 0.5f * (tc + tp) + 1.0e-6f;
        s_innov[t] = td / denom;
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const int32_t i_start = (tok_base == 0) ? 1 : 0;
    const int32_t i_cnt   = kPhotonSalienceBlkTok - i_start;
    float sum_in = 0.0f;
    float peak_in = 0.0f;
    for (int32_t t = i_start; t < kPhotonSalienceBlkTok; ++t) {
      const float v = s_innov[t];
      sum_in += v;
      if (v > peak_in) peak_in = v;
    }
    const float mean_in = sum_in / static_cast<float>(i_cnt);

    float var_in = 0.0f;
    for (int32_t t = i_start; t < kPhotonSalienceBlkTok; ++t) {
      const float dv = s_innov[t] - mean_in;
      var_in = fmaf(dv, dv, var_in);
    }
    const float std_in = sqrtf(var_in / static_cast<float>(i_cnt));

    // 4 x 8-token sub-block energy variance (captures localized structural/topic transitions)
    float sb0 = 0.0f, sb1 = 0.0f, sb2 = 0.0f, sb3 = 0.0f;
    for (int32_t k = 0; k < 8; ++k) {
      sb0 += s_energy[k];
      sb1 += s_energy[8 + k];
      sb2 += s_energy[16 + k];
      sb3 += s_energy[24 + k];
    }
    sb0 *= 0.125f; sb1 *= 0.125f; sb2 *= 0.125f; sb3 *= 0.125f;
    const float mean_e = 0.25f * ((sb0 + sb1) + (sb2 + sb3));
    const float e0 = sb0 - mean_e, e1 = sb1 - mean_e, e2 = sb2 - mean_e, e3 = sb3 - mean_e;
    const float var_e = 0.25f * (e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
    const float sub_rel_std = sqrtf(var_e) / (mean_e + 1.0e-5f);

    // Regime-1 / Regime-3 band-pass ceiling: shed flat padding AND uniform random noise floods!
    const float burst_ratio = (peak_in - mean_in) / (mean_in + 1.0e-4f);
    float score = 0.0f;
    if (isfinite(mean_in) && isfinite(std_in) && isfinite(sub_rel_std) &&
        mean_in >= kSalienceRegime1Floor && mean_in <= kSalienceRegime3Ceil &&
        !(mean_in > kSalienceHighNoiseMean && burst_ratio < kSalienceHighNoiseBurst)) {
      const float burst_gain = 1.0f + 0.5f * fminf(fmaxf(burst_ratio, 0.0f), 3.0f);
      score = std_in * burst_gain + 0.5f * fminf(sub_rel_std, 2.0f);
      if (!isfinite(score) || score < 0.0f) score = 0.0f;
    }
    d_scores[b] = score;
  }
}

// =============================================================================
// 4. Runtime Manager (0 B VRAM when unloaded; strictly :8086 fail-closed)
// =============================================================================

struct GlimmerPhotonRuntime {
  bool           loaded             = false;
  bool           teacher_taps_armed = false;
  int32_t        win_tokens         = kPhotonMaxWinToks;
  int32_t        tail_exact         = kPhotonMinTailExact;
  size_t         weight_bytes       = 0;
  size_t         scratch_bytes      = 0;
  Ghf1Header     hdr{};
  GlimmerPhotonSkipLayer layers[kPhotonGlobalLayers]{};

  // Shared runtime scratch (allocated ONLY on load; 0 B when unloaded!)
  __nv_bfloat16* d_hbar       = nullptr;  // [win_tokens, 6656] BF16 (~104 MiB @ 8192)
  __nv_bfloat16* d_coarse     = nullptr;  // [win_tokens / C, 6656] BF16 (~13 MiB @ C=8)
  __nv_bfloat16* d_k_coarse   = nullptr;  // [max_mc_cap, 256] BF16 (~0.5 MiB)
  __nv_bfloat16* d_v_coarse   = nullptr;  // [max_mc_cap, 256] BF16 (~0.5 MiB)
  __nv_bfloat16* d_k_full     = nullptr;  // [1024, 256] BF16 (0.5 MiB)
  __nv_bfloat16* d_v_full     = nullptr;  // [1024, 256] BF16 (0.5 MiB)
  int32_t        max_mc_cap   = 0;
  __half*        d_skip_xn         = nullptr;  // [1024, 6656] FP16 (13 MiB)
  __half*        d_skip_mid        = nullptr;  // [1024, SH] FP16 (2 MiB @ SH=1024)
  float*         d_skip_out        = nullptr;  // [1024, 512] FP32 (2 MiB)
  float*         d_subwin_rms      = nullptr;  // [kPhotonMaxSubWins] FP32 (32 B)
  float*         d_salience_scores = nullptr;  // [kPhotonMaxSalienceBlk] FP32 (1 KiB; 0 B when unloaded)
  cublasHandle_t cublas_h          = nullptr;
  std::vector<void*> weight_allocs{};

  size_t total_vram_bytes() const noexcept { return weight_bytes + scratch_bytes; }

  // Only compress ranges strictly before [total_prompt_len - tail_exact, total_prompt_len),
  // guaranteeing the live SWA-2048 ring is 100% bit-exact at decode start.
  // Per-slot Glimmer-PHOTON telemetry (host-only, 0 B VRAM; reset on glimmer_slot_reset / final chunk).
  static constexpr int32_t kStatSlots                 = 64;
  static constexpr int32_t kStage3bPadLeft            = 64;
  static constexpr int32_t kStage3bPadRight           = 32;
  static constexpr int32_t kStage3bMaxRefresh         = 8192;
  static constexpr int32_t kStage3bMaxSalienceRefresh = 2048;  // hard cap so unsolicited salience never crowds out ORBS
  int64_t  slot_windows[kStatSlots]{};
  int64_t  slot_comp_toks[kStatSlots]{};
  int64_t  slot_exact_toks[kStatSlots]{};
  int64_t  slot_refresh_spans[kStatSlots]{};
  int64_t  slot_refresh_toks[kStatSlots]{};
  int64_t  slot_salience_spans[kStatSlots]{};
  int64_t  slot_salience_toks[kStatSlots]{};
  uint64_t total_windows        = 0;
  uint64_t total_comp_toks      = 0;
  uint64_t total_refresh_spans  = 0;
  uint64_t total_refresh_toks   = 0;
  uint64_t total_salience_spans = 0;

  void reset_slot_stats(int32_t slot) noexcept {
    if (slot < 0 || slot >= kStatSlots) return;
    slot_windows[slot] = 0;
    slot_comp_toks[slot] = 0;
    slot_exact_toks[slot] = 0;
    slot_refresh_spans[slot] = 0;
    slot_refresh_toks[slot] = 0;
    slot_salience_spans[slot] = 0;
    slot_salience_toks[slot] = 0;
  }

  bool should_compress_range(int32_t pos0, int32_t len, int32_t total_prompt_len) const noexcept {
    if (!loaded || pos0 < 0 || len <= 0 || len < kPhotonWinAlign) return false;
    if (total_prompt_len <= tail_exact) return false;
    const int32_t lim = total_prompt_len - tail_exact;
    if (lim <= 0 || pos0 > lim || len > lim - pos0) return false;
    return true;
  }

  void* alloc_w(size_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<size_t>(bytes, 256u)) != cudaSuccess) return nullptr;
    weight_allocs.push_back(p);
    weight_bytes += bytes;
    return p;
  }

  void destroy() {
    if (cublas_h != nullptr) {
      (void)cublasDestroy(cublas_h);
      cublas_h = nullptr;
    }
    for (void* p : weight_allocs) {
      if (p) (void)cudaFree(p);
    }
    weight_allocs.clear();
    if (d_hbar)       { (void)cudaFree(d_hbar);       d_hbar       = nullptr; }
    if (d_coarse)     { (void)cudaFree(d_coarse);     d_coarse     = nullptr; }
    if (d_k_coarse)   { (void)cudaFree(d_k_coarse);   d_k_coarse   = nullptr; }
    if (d_v_coarse)   { (void)cudaFree(d_v_coarse);   d_v_coarse   = nullptr; }
    if (d_k_full)     { (void)cudaFree(d_k_full);     d_k_full     = nullptr; }
    if (d_v_full)     { (void)cudaFree(d_v_full);     d_v_full     = nullptr; }
    max_mc_cap = 0;
    if (d_skip_xn)         { (void)cudaFree(d_skip_xn);         d_skip_xn         = nullptr; }
    if (d_skip_mid)        { (void)cudaFree(d_skip_mid);        d_skip_mid        = nullptr; }
    if (d_skip_out)        { (void)cudaFree(d_skip_out);        d_skip_out        = nullptr; }
    if (d_subwin_rms)      { (void)cudaFree(d_subwin_rms);      d_subwin_rms      = nullptr; }
    if (d_salience_scores) { (void)cudaFree(d_salience_scores); d_salience_scores = nullptr; }
    for (int32_t g = 0; g < kPhotonGlobalLayers; ++g) {
      layers[g] = GlimmerPhotonSkipLayer{};
    }
    hdr = Ghf1Header{};
    for (int32_t i = 0; i < kStatSlots; ++i) reset_slot_stats(i);
    total_windows = 0;
    total_comp_toks = 0;
    total_refresh_spans = 0;
    total_refresh_toks = 0;
    total_salience_spans = 0;
    loaded = false;
    teacher_taps_armed = false;
    weight_bytes = 0;
    scratch_bytes = 0;
  }

  ~GlimmerPhotonRuntime() { destroy(); }

  int32_t load_from_file(
      const char*  path,
      int32_t      hyperdrive_mode,
      bool         is_tp,
      uint64_t     expected_commit_hash,
      int32_t      win_tokens_override,
      int32_t      tail_exact_override,
      bool         arm_teacher_taps,
      cudaStream_t stream,
      std::string* err_out = nullptr) {
    // HARD :8085 LOSSLESS & TP FIREWALL — never load or allocate outside single-GPU :8086!
    if (hyperdrive_mode < 2 || is_tp) {
      if (err_out) *err_out = "PHOTON forbidden on lossless :8085 or TP";
      return kPhotonErrSuperDenied;
    }
    if (!path || !path[0] || expected_commit_hash == 0ULL) {
      if (err_out) *err_out = "invalid path or zero tier_commit_hash";
      return kPhotonErrInvalid;
    }

#if !(defined(__linux__) || defined(__APPLE__) || defined(__unix__))
    (void)win_tokens_override;
    (void)tail_exact_override;
    (void)arm_teacher_taps;
    (void)stream;
    if (err_out) *err_out = "GHF1 hardened POSIX file open unsupported on this platform";
    return kPhotonErrIo;
#else
    // Hardened POSIX open matching ORB1/dvec/ORB2: reject symlinks, FIFOs, dirs, and special files.
    const int fd = ::open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
      if (err_out) *err_out = "cannot open GHF1 file (missing or symlink rejected)";
      return (errno == ELOOP) ? kPhotonErrInvalid : kPhotonErrIo;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
      ::close(fd);
      if (err_out) *err_out = "GHF1 path is not a regular file";
      return kPhotonErrInvalid;
    }
    {
      const int fl = ::fcntl(fd, F_GETFL, 0);
      if (fl < 0 || ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK) != 0) {
        ::close(fd);
        if (err_out) *err_out = "GHF1 fcntl failed";
        return kPhotonErrIo;
      }
    }
    if (st.st_size < static_cast<off_t>(sizeof(Ghf1Header) + sizeof(uint32_t))) {
      ::close(fd);
      if (err_out) *err_out = "GHF1 file truncated";
      return kPhotonErrIo;
    }
    const size_t file_sz = static_cast<size_t>(st.st_size);
    auto read_all_fd = [&](uint8_t* dst, size_t n) -> bool {
      size_t got = 0;
      while (got < n) {
        const ssize_t r = ::read(fd, dst + got, n - got);
        if (r < 0) {
          if (errno == EINTR) continue;
          return false;
        }
        if (r == 0) return false;
        got += static_cast<size_t>(r);
      }
      return true;
    };
    Ghf1Header new_hdr{};
    if (!read_all_fd(reinterpret_cast<uint8_t*>(&new_hdr), sizeof(new_hdr))) {
      ::close(fd);
      if (err_out) *err_out = "GHF1 header read error";
      return kPhotonErrIo;
    }
    if (!validate_ghf1_header(new_hdr, expected_commit_hash, err_out)) {
      ::close(fd);
      return kPhotonErrInvalid;
    }
    const size_t pay_bytes = ghf1_expected_payload_bytes(new_hdr);
    if (file_sz != sizeof(Ghf1Header) + pay_bytes + sizeof(uint32_t)) {
      ::close(fd);
      if (err_out) *err_out = "GHF1 payload size mismatch";
      return kPhotonErrInvalid;
    }
    const int32_t eff_win = (win_tokens_override > 0)
                                ? win_tokens_override
                                : static_cast<int32_t>(new_hdr.win_tokens);
    const int32_t eff_tail = (tail_exact_override > 0)
                                 ? tail_exact_override
                                 : static_cast<int32_t>(new_hdr.tail_exact);
    if (eff_win < kPhotonWinAlign || eff_win > kPhotonMaxWinToks ||
        (eff_win % kPhotonWinAlign) != 0 || eff_tail < kPhotonMinTailExact) {
      ::close(fd);
      if (err_out) *err_out = "invalid win_tokens or tail_exact override";
      return kPhotonErrInvalid;
    }
    // Verify full payload IEEE CRC32 and finite weights before tearing down state or uploading to GPU!
    std::vector<uint8_t> payload(pay_bytes);
    uint32_t stored_pay_crc = 0u;
    const bool read_ok =
        read_all_fd(payload.data(), payload.size()) &&
        read_all_fd(reinterpret_cast<uint8_t*>(&stored_pay_crc), sizeof(stored_pay_crc));
#ifdef __linux__
    (void)posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
    ::close(fd);
    if (!read_ok) {
      if (err_out) *err_out = "GHF1 read error";
      return kPhotonErrIo;
    }
    const uint32_t calc_pay_crc = crc32_ieee(payload.data(), payload.size());
    if (calc_pay_crc != stored_pay_crc) {
      if (err_out) *err_out = "GHF1 payload CRC32 mismatch";
      return kPhotonErrInvalid;
    }
    // Scan all FP32 parameters and FP16 weights for NaN/Inf before calling destroy() or uploading!
    {
      const size_t scan_H  = new_hdr.hidden_size;
      const size_t scan_C  = new_hdr.compress_factor;
      const size_t scan_SH = new_hdr.skip_hidden_dim;
      const size_t scan_SO = new_hdr.skip_out_dim;
      const size_t f32_elems = (2u * scan_C + 5u) * scan_H + (2u * scan_C);
      const size_t f16_elems = (scan_SH * scan_H) + (scan_SO * scan_SH);
      size_t scan_off = 0u;
      for (int32_t g = 0; g < kPhotonGlobalLayers; ++g) {
        for (size_t i = 0u; i < f32_elems; ++i) {
          float v = 0.0f;
          std::memcpy(&v, payload.data() + scan_off, sizeof(float));
          scan_off += sizeof(float);
          if (!std::isfinite(v)) {
            if (err_out) *err_out = "GHF1 payload contains non-finite FP32 parameter";
            return kPhotonErrInvalid;
          }
        }
        for (size_t i = 0u; i < f16_elems; ++i) {
          uint16_t bits = 0u;
          std::memcpy(&bits, payload.data() + scan_off, sizeof(uint16_t));
          scan_off += sizeof(uint16_t);
          if ((bits & 0x7C00u) == 0x7C00u) {
            if (err_out) *err_out = "GHF1 payload contains non-finite FP16 weight";
            return kPhotonErrInvalid;
          }
        }
      }
    }

    destroy();
    hdr = new_hdr;
    win_tokens = eff_win;
    tail_exact = eff_tail;
    teacher_taps_armed = arm_teacher_taps;

    const size_t H  = hdr.hidden_size;
    const size_t C  = hdr.compress_factor;
    const size_t SH = hdr.skip_hidden_dim;
    const size_t SO = hdr.skip_out_dim;
    size_t cursor = 0;

    auto upload_slice = [&](size_t bytes) -> void* {
      if (cursor + bytes > payload.size()) return nullptr;
      void* d = alloc_w(bytes);
      if (!d) return nullptr;
      if (cudaMemcpyAsync(d, payload.data() + cursor, bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return nullptr;
      }
      cursor += bytes;
      return d;
    };

    for (int32_t g = 0; g < kPhotonGlobalLayers; ++g) {
      auto& L = layers[g];
      L.skip_hidden  = static_cast<int32_t>(SH);
      L.norm_w       = static_cast<float*>(upload_slice(C * H * sizeof(float)));
      L.pos_bias     = static_cast<float*>(upload_slice(C * H * sizeof(float)));
      L.conv_w       = static_cast<float*>(upload_slice(4u * H * sizeof(float)));
      L.diff_w       = static_cast<float*>(upload_slice(H * sizeof(float)));
      L.coarse_alpha = static_cast<float*>(upload_slice(C * 2u * sizeof(float)));
      L.w1           = static_cast<__half*>(upload_slice(SH * H * sizeof(__half)));
      L.w2           = static_cast<__half*>(upload_slice(SO * SH * sizeof(__half)));
      if (!L.norm_w || !L.pos_bias || !L.conv_w || !L.diff_w ||
          !L.coarse_alpha || !L.w1 || !L.w2) {
        destroy();
        if (err_out) *err_out = "CUDA alloc/upload failed for GHF1 weights";
        return kPhotonErrCuda;
      }
    }

    const int32_t mc_cap  = std::max<int32_t>(win_tokens / static_cast<int32_t>(C), kPhotonSkipTileToks);
    const size_t hbar_b   = static_cast<size_t>(win_tokens) * H * sizeof(__nv_bfloat16);
    const size_t coarse_b = static_cast<size_t>(win_tokens / static_cast<int32_t>(C)) * H * sizeof(__nv_bfloat16);
    const size_t kc_b     = static_cast<size_t>(mc_cap) * kPhotonKvDim * sizeof(__nv_bfloat16);
    const size_t kf_b     = static_cast<size_t>(kPhotonSkipTileToks) * kPhotonKvDim * sizeof(__nv_bfloat16);
    const size_t xn_b     = static_cast<size_t>(kPhotonSkipTileToks) * H * sizeof(__half);
    const size_t mid_b    = static_cast<size_t>(kPhotonSkipTileToks) * SH * sizeof(__half);
    const size_t out_b    = static_cast<size_t>(kPhotonSkipTileToks) * SO * sizeof(float);
    const size_t rms_b    = static_cast<size_t>(kPhotonMaxSubWins) * sizeof(float);
    const size_t sal_b    = static_cast<size_t>(kPhotonMaxSalienceBlk) * sizeof(float);

    if (cudaMalloc(&d_hbar, hbar_b) != cudaSuccess ||
        cudaMalloc(&d_coarse, coarse_b) != cudaSuccess ||
        cudaMalloc(&d_k_coarse, kc_b) != cudaSuccess ||
        cudaMalloc(&d_v_coarse, kc_b) != cudaSuccess ||
        cudaMalloc(&d_k_full, kf_b) != cudaSuccess ||
        cudaMalloc(&d_v_full, kf_b) != cudaSuccess ||
        cudaMalloc(&d_skip_xn, xn_b) != cudaSuccess ||
        cudaMalloc(&d_skip_mid, mid_b) != cudaSuccess ||
        cudaMalloc(&d_skip_out, out_b) != cudaSuccess ||
        cudaMalloc(&d_subwin_rms, rms_b) != cudaSuccess ||
        cudaMalloc(&d_salience_scores, sal_b) != cudaSuccess ||
        cublasCreate(&cublas_h) != CUBLAS_STATUS_SUCCESS) {
      destroy();
      if (err_out) *err_out = "CUDA/cuBLAS scratch alloc failed for GHF1";
      return kPhotonErrCuda;
    }
    max_mc_cap = mc_cap;
    scratch_bytes = hbar_b + coarse_b + 2u * kc_b + 2u * kf_b + xn_b + mid_b + out_b + rms_b + sal_b;
    (void)cudaMemsetAsync(d_subwin_rms, 0, rms_b, stream);
    (void)cudaMemsetAsync(d_salience_scores, 0, sal_b, stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      destroy();
      if (err_out) *err_out = "CUDA sync failed after GHF1 load";
      return kPhotonErrCuda;
    }

    loaded = true;
    std::fprintf(stderr,
        "[glimmer:8086] PHOTON GHF1 loaded (%s): C=%u SH=%u SO=%u win=%d tail_exact=%d K_early=%u "
        "(weights=%.2f MiB, scratch=%.2f MiB, teacher_taps=%d)\n",
        path, hdr.compress_factor, hdr.skip_hidden_dim, hdr.skip_out_dim,
        win_tokens, tail_exact, hdr.k_early_layers,
        static_cast<double>(weight_bytes) / (1024.0 * 1024.0),
        static_cast<double>(scratch_bytes) / (1024.0 * 1024.0),
        teacher_taps_armed ? 1 : 0);
    return kPhotonOk;
#endif
  }

  // Stage-1 forward-only intrinsic salience: score each 32-tok block in d_hbar[0..cur_win)
  // and select <= kPhotonMaxSaliencePerWin (2) peak non-overlapping blocks passing the
  // Regime-3 band-pass filter and relative-over-median threshold.
  int32_t select_stage1_salient_blocks(
      int32_t      cur_win_toks,
      int32_t*     out_rel_blks,  // caller array of size >= kPhotonMaxSaliencePerWin
      cudaStream_t stream) const {
    if (!loaded || d_hbar == nullptr || d_salience_scores == nullptr || out_rel_blks == nullptr) {
      return 0;
    }
    const int32_t n_blks = std::min<int32_t>(cur_win_toks / kPhotonSalienceBlkTok, kPhotonMaxSalienceBlk);
    if (n_blks <= 0) return 0;

    k_glimmer_photon_block_salience_bf16<<<static_cast<unsigned>(n_blks), 256u, 0, stream>>>(
        d_hbar, d_salience_scores, cur_win_toks, n_blks);

    float h_scores[kPhotonMaxSalienceBlk]{};
    if (cudaMemcpyAsync(h_scores, d_salience_scores,
                        static_cast<size_t>(n_blks) * sizeof(float),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
      return 0;
    }

    // Compute robust median + MAD across positive band-pass scores so homogeneous filler
    // prose and pure-noise windows emit 0 false-positive spans, while genuine topic/entity/
    // language/SQL outliers (> max(0.18, 2.0*med, med + 3.0*sigma_rob)) are pinned.
    float pos_vals[kPhotonMaxSalienceBlk]{};
    int32_t n_pos = 0;
    for (int32_t b = 0; b < n_blks; ++b) {
      if (std::isfinite(h_scores[b]) && h_scores[b] > 0.0f) {
        pos_vals[n_pos++] = h_scores[b];
      }
    }
    if (n_pos == 0) return 0;
    std::nth_element(pos_vals, pos_vals + (n_pos / 2), pos_vals + n_pos);
    const float med = pos_vals[n_pos / 2];

    float abs_dev[kPhotonMaxSalienceBlk]{};
    for (int32_t i = 0; i < n_pos; ++i) {
      abs_dev[i] = std::fabs(pos_vals[i] - med);
    }
    std::nth_element(abs_dev, abs_dev + (n_pos / 2), abs_dev + n_pos);
    const float sigma_rob = 1.4826f * abs_dev[n_pos / 2];
    const float thresh = std::max<float>(
        kSalienceMinAbsScore,
        std::max<float>(med * 2.0f, med + 3.0f * sigma_rob));

    int32_t picked = 0;
    for (int32_t k = 0; k < kPhotonMaxSaliencePerWin; ++k) {
      int32_t best_b = -1;
      float best_sc = thresh;
      for (int32_t b = 0; b < n_blks; ++b) {
        const float sc = h_scores[b];
        if (!std::isfinite(sc) || sc <= best_sc) continue;
        bool too_close = false;
        for (int32_t p = 0; p < picked; ++p) {
          if (std::abs(b - out_rel_blks[p]) < 4) {
            too_close = true;
            break;
          }
        }
        if (too_close) continue;
        best_sc = sc;
        best_b = b;
      }
      if (best_b < 0) break;
      out_rel_blks[picked++] = best_b;
    }
    return picked;
  }

  // Stage 1 -> Stage 2 pool launch (BF16 `d_hbar` [C * M_c, 6656] -> `d_coarse` [M_c, 6656]).
  bool launch_pool_stage1_to_stage2(int32_t M_c, int32_t tok_off, cudaStream_t stream) const {
    if (!loaded || M_c <= 0) return false;
    const int32_t max_mc = win_tokens / static_cast<int32_t>(hdr.compress_factor);
    if (M_c > max_mc) return false;
    if (hdr.compress_factor == 4u) {
      k_glimmer_photon_rmspool<4><<<static_cast<unsigned>(M_c), 256u, 0, stream>>>(
          d_hbar, d_coarse, M_c, d_subwin_rms, tok_off);
    } else {
      k_glimmer_photon_rmspool<8><<<static_cast<unsigned>(M_c), 256u, 0, stream>>>(
          d_hbar, d_coarse, M_c, d_subwin_rms, tok_off);
    }
    return true;
  }

  static void launch_pool_buffers(
      const __nv_bfloat16* h_in,
      __nv_bfloat16*       h_coarse_out,
      int32_t              compress_factor,
      int32_t              M_c,
      cudaStream_t         stream) {
    if (!h_in || !h_coarse_out || M_c <= 0) return;
    if (compress_factor == 4) {
      k_glimmer_photon_rmspool<4><<<static_cast<unsigned>(M_c), 256u, 0, stream>>>(
          h_in, h_coarse_out, M_c, nullptr, 0);
    } else {
      k_glimmer_photon_rmspool<8><<<static_cast<unsigned>(M_c), 256u, 0, stream>>>(
          h_in, h_coarse_out, M_c, nullptr, 0);
    }
  }

  static void launch_extract_kv(
      const __nv_bfloat16* d_qkvg,
      int32_t              qkvg_stride,
      int32_t              q_dim,
      int32_t              kv_dim,
      __nv_bfloat16*       d_k_out,
      __nv_bfloat16*       d_v_out,
      int32_t              n_rows,
      cudaStream_t         stream) {
    if (!d_qkvg || !d_k_out || !d_v_out || n_rows <= 0) return;
    k_glimmer_photon_extract_kv_bf16<<<dim3(static_cast<unsigned>(n_rows), kPhotonHkv), 128u, 0, stream>>>(
        d_qkvg, qkvg_stride, q_dim, kv_dim, d_k_out, d_v_out, n_rows);
  }

  static void launch_write_global_kv(
      bool                 global_is_nvfp4,
      const __nv_bfloat16* d_k_in,
      const __nv_bfloat16* d_v_in,
      uint8_t*             global_layer_bytes,
      int32_t              dst_pos0,
      int32_t              T_tile,
      float                rms_eps,
      cudaStream_t         stream) {
    if (!d_k_in || !d_v_in || !global_layer_bytes || dst_pos0 < 0 || T_tile <= 0) return;
    if (global_is_nvfp4) {
      k_glimmer_photon_write_global_kv<true><<<dim3(static_cast<unsigned>(T_tile), kPhotonHkv), 64u, 0, stream>>>(
          d_k_in, d_v_in, global_layer_bytes, dst_pos0, T_tile, rms_eps);
    } else {
      k_glimmer_photon_write_global_kv<false><<<dim3(static_cast<unsigned>(T_tile), kPhotonHkv), 64u, 0, stream>>>(
          d_k_in, d_v_in, global_layer_bytes, dst_pos0, T_tile, rms_eps);
    }
  }

  // Reconstruct full-rate BF16 K/V `[T_tile, 2, 128]` for global layer `g_idx` from coarse K/V.
  bool launch_skip_kv_tile(
      int32_t              g_idx,
      const __nv_bfloat16* d_k_coarse_in,
      const __nv_bfloat16* d_v_coarse_in,
      __nv_bfloat16*       d_k_out,
      __nv_bfloat16*       d_v_out,
      int32_t              tile_offset,
      int32_t              T_tile,
      int32_t              M_c,
      float                rms_eps,
      cudaStream_t         stream) {
    if (!loaded || cublas_h == nullptr || g_idx < 0 || g_idx >= kPhotonGlobalLayers ||
        !d_k_coarse_in || !d_v_coarse_in || !d_k_out || !d_v_out ||
        T_tile <= 0 || T_tile > kPhotonSkipTileToks || M_c <= 0) {
      return false;
    }
    const int32_t C = static_cast<int32_t>(hdr.compress_factor);
    const int32_t max_mc = win_tokens / C;
    if (M_c > max_mc || tile_offset < 0 || tile_offset >= win_tokens ||
        T_tile > (win_tokens - tile_offset) || (tile_offset + T_tile) > (M_c * C)) {
      return false;
    }
    const auto& L = layers[g_idx];
    const int32_t SH = L.skip_hidden;

    if (hdr.compress_factor == 4u) {
      k_glimmer_photon_skip_conv_diff_rmsnorm<4><<<static_cast<unsigned>(T_tile), 256u, 0, stream>>>(
          d_hbar, L.conv_w, L.diff_w, L.norm_w, L.pos_bias, d_skip_xn, tile_offset, T_tile, rms_eps);
    } else {
      k_glimmer_photon_skip_conv_diff_rmsnorm<8><<<static_cast<unsigned>(T_tile), 256u, 0, stream>>>(
          d_hbar, L.conv_w, L.diff_w, L.norm_w, L.pos_bias, d_skip_xn, tile_offset, T_tile, rms_eps);
    }

    if (cublasSetStream(cublas_h, stream) != CUBLAS_STATUS_SUCCESS) return false;
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    // Column-major view of row-major [T_tile, SH] = [T_tile, H] @ [SH, H]^T
    if (cublasGemmEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            SH, T_tile, kPhotonHidden,
            &alpha,
            L.w1, CUDA_R_16F, kPhotonHidden,
            d_skip_xn, CUDA_R_16F, kPhotonHidden,
            &beta,
            d_skip_mid, CUDA_R_16F, SH,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    const size_t n_mid = static_cast<size_t>(T_tile) * static_cast<size_t>(SH);
    k_glimmer_photon_silu_f16_inplace<<<static_cast<unsigned>((n_mid + 255u) / 256u), 256u, 0, stream>>>(
        d_skip_mid, n_mid);
    if (cublasGemmEx(
            cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
            kPhotonSkipOutDim, T_tile, SH,
            &alpha,
            L.w2, CUDA_R_16F, SH,
            d_skip_mid, CUDA_R_16F, SH,
            &beta,
            d_skip_out, CUDA_R_32F, kPhotonSkipOutDim,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    if (hdr.compress_factor == 4u) {
      k_glimmer_photon_skip_kv_interp_bf16<4><<<dim3(static_cast<unsigned>(T_tile), kPhotonHkv), 128u, 0, stream>>>(
          d_k_coarse_in, d_v_coarse_in, d_skip_out, L.coarse_alpha, d_k_out, d_v_out, tile_offset, T_tile, M_c);
    } else {
      k_glimmer_photon_skip_kv_interp_bf16<8><<<dim3(static_cast<unsigned>(T_tile), kPhotonHkv), 128u, 0, stream>>>(
          d_k_coarse_in, d_v_coarse_in, d_skip_out, L.coarse_alpha, d_k_out, d_v_out, tile_offset, T_tile, M_c);
    }
    return true;
  }
};

}  // namespace glimmer_photon

#endif  // STRATA_GLIMMER_PHOTON_CUH
