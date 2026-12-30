// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_vision_vit.cuh — Native Bundled FP32 Qwen4 Vision Transformer (ViT)
//
// Mathematically matches HuggingFace `Qwen4ExpVisionModel` / `Qwen4ExpVisionBlock`
// / `Qwen4ExpVisionPatchMerger`:
//   - 27-layer ViT (hidden=1152, heads=16, head_dim=72, intermediate=4304,
//     out_hidden=2048, patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
//     num_position_embeddings=2304 -> 48x48 bilinear align_corners=True).
//   - Loads all 333 `model.visual.*` BF16/F16/F32 tensors directly from
//     `model.safetensors.index.json` (or single `model.safetensors`) + optional
//     `config.json` ("vision_config") and promotes to pure IEEE FP32 on GPU
//     (~1.66 GiB VRAM only when vision is loaded; 0 B when unused).
//   - Dedicated `vit_cublas` handle with `CUBLAS_PEDANTIC_MATH` (NO TF32!) and
//     dedicated `vit_stream`, plus pure FP32 online-softmax bidirectional
//     FlashAttention (`k_vit_attn_f32`) guaranteeing 0 NaNs on Blackwell `sm_121a`
//     and AMD RDNA 3.5 `gfx1151`.
//   - Also provides `k_scatter_vision_embeds_hc` to overwrite `<|image_pad|>`
//     embeddings in `d_emb` and all `hc` residual streams (`d_res_hc` / BF16).
// =============================================================================

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cerrno>
#include <sys/types.h>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <mutex>
#include <chrono>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include "../common/fp_host_math.h"
#include "../common/safetensors_json.h"
#include "strata_gpu_compat.cuh"

#ifdef STRATA_CUDA_ONLY
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#endif

namespace strata {

static constexpr int32_t kVitMaxDepth   = 48;
static constexpr int32_t kVitMaxHeadDim = 128;

struct VisionConfig {
  int32_t depth                   = 27;
  int32_t hidden_size             = 1152;
  int32_t num_heads               = 16;
  int32_t head_dim                = 72;
  int32_t intermediate_size       = 4304;
  int32_t out_hidden_size         = 2048;
  int32_t patch_size              = 16;
  int32_t spatial_merge_size      = 2;
  int32_t temporal_patch_size     = 2;
  int32_t in_channels             = 3;
  int32_t num_position_embeddings = 2304;
  int32_t num_grid_per_side       = 48;
  float   layer_norm_eps          = 1e-6f;
  float   rope_theta              = 10000.0f;
  bool    use_postshuffle_norm    = false;
  bool    align_corners           = true;

  inline int32_t patch_dim() const {
    return in_channels * temporal_patch_size * patch_size * patch_size;
  }
  inline int32_t spatial_merge_unit() const {
    return spatial_merge_size * spatial_merge_size;
  }
  inline int32_t merged_dim() const {
    return hidden_size * spatial_merge_size * spatial_merge_size;
  }
};

// -----------------------------------------------------------------------------
// Bit-Exact BF16/F16 -> Pure IEEE FP32 Helpers (Shared Host + GPU Single Source)
// -----------------------------------------------------------------------------

#ifdef STRATA_GPU
static __host__ __device__ __forceinline__
#else
static inline
#endif
uint32_t vit_bf16_to_f32_bits(uint16_t b) {
  return static_cast<uint32_t>(b) << 16;
}

#ifdef STRATA_GPU
static __host__ __device__ __forceinline__
#else
static inline
#endif
uint32_t vit_f16_to_f32_bits(uint16_t h) {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
  const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
  if (exp == 0u) {
    if (mant == 0u) return sign;
    uint32_t m = mant;
    uint32_t e = 113u;
    while ((m & 0x0400u) == 0u) {
      m <<= 1;
      --e;
    }
    return sign | (e << 23) | ((m & 0x03FFu) << 13);
  }
  if (exp == 31u) {
    return sign | 0x7F800000u | (mant << 13);
  }
  return sign | ((exp + 112u) << 23) | (mant << 13);
}

#ifdef STRATA_GPU
static __host__ __device__ __forceinline__
#else
static inline
#endif
bool vit_f32_bits_is_finite(uint32_t bits) {
  return (bits & 0x7F800000u) != 0x7F800000u;
}

enum class VitDtype : uint8_t {
  F32  = 0,
  F16  = 1,
  BF16 = 2,
};

struct VitTensorLoc {
  std::string shard_path;
  int32_t  shard_idx     = -1;
  uint64_t file_offset   = 0;
  uint64_t byte_length   = 0;
  VitDtype dtype         = VitDtype::BF16;
  std::vector<int64_t> shape;
  size_t   elem_count    = 0;
  size_t   slab_elem_off = 0;
  size_t   plan_idx      = 0;
};

struct VitShardMeta {
  std::string shard_path;
  uint64_t data_base = 0;
  uint64_t min_off   = 0;
  uint64_t max_end   = 0;
  std::vector<size_t> plan_indices;
};

template <typename Fn>
using VitScopeExit = strata::safetensors_json::ScopeExit<Fn>;

template <typename Fn>
static inline auto make_vit_scope_exit(Fn&& fn, bool arm = true) {
  return strata::safetensors_json::make_scope_exit(std::forward<Fn>(fn), arm);
}

#ifdef STRATA_GPU

// -----------------------------------------------------------------------------
// Pure IEEE FP32 Vision Kernels (0 NaNs on Blackwell sm_121a & RDNA 3.5)
// -----------------------------------------------------------------------------

// Helper: FP32 SGEMM for row-major Y[M, N] = X[M, K] @ W[N, K]^T (+ beta * Y)
static inline cublasStatus_t vit_sgemm_rm(
    cublasHandle_t handle, int32_t M, int32_t N, int32_t K,
    const float* W_nk, const float* X_mk, float* Y_mn, float beta = 0.0f) {
  const float alpha = 1.0f;
#ifdef STRATA_HIP_AMD
  return hipblasSgemm(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
      N, M, K, &alpha, W_nk, K, X_mk, K, &beta, Y_mn, N);
#else
  return cublasSgemm(
      handle, CUBLAS_OP_T, CUBLAS_OP_N,
      N, M, K, &alpha, W_nk, K, X_mk, K, &beta, Y_mn, N);
#endif
}

// 1. Add patch_embed bias + bilinearly interpolated learned 2D pos_embed (align_corners=True)
// Matches HF `get_vision_interpolation_indices_and_weights(mode="bilinear", align_corners=True,
// spatial_merge_size=merge)` with patches in spatial-merge-block order (t, br, bc, ir, ic).
// Grid: dim3((H + 255) / 256, N_patches), Block: 256
__global__ __launch_bounds__(256)
void k_vit_add_bias_and_pos_embed_f32(
    float* __restrict__ x,               // [N_patches, H]
    const float* __restrict__ patch_b,   // [H]
    const float* __restrict__ pos_embed, // [side*side, H]
    int32_t N_patches, int32_t H,
    int32_t grid_h, int32_t grid_w,
    int32_t side, int32_t merge, int32_t align_corners) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  if (c >= H || p >= N_patches) return;

  const int hw = grid_h * grid_w;
  const int within = p % hw;
  const int blocks_w = grid_w / merge;
  const int mm = merge * merge;
  const int in_col    = within % merge;
  const int in_row    = (within / merge) % merge;
  const int block_col = (within / mm) % blocks_w;
  const int block_row = within / (mm * blocks_w);
  const int row = block_row * merge + in_row;
  const int col = block_col * merge + in_col;

  double hr = 0.0, wr = 0.0;
  if (align_corners) {
    hr = (grid_h <= 1) ? 0.0
         : (row == grid_h - 1) ? static_cast<double>(side - 1)
         : (static_cast<double>(row) * static_cast<double>(side - 1) / static_cast<double>(grid_h - 1));
    wr = (grid_w <= 1) ? 0.0
         : (col == grid_w - 1) ? static_cast<double>(side - 1)
         : (static_cast<double>(col) * static_cast<double>(side - 1) / static_cast<double>(grid_w - 1));
  } else {
    hr = ((static_cast<double>(row) + 0.5) * static_cast<double>(side) / static_cast<double>(grid_h)) - 0.5;
    wr = ((static_cast<double>(col) + 0.5) * static_cast<double>(side) / static_cast<double>(grid_w)) - 0.5;
    if (hr < 0.0) hr = 0.0;
    if (hr > static_cast<double>(side - 1)) hr = static_cast<double>(side - 1);
    if (wr < 0.0) wr = 0.0;
    if (wr > static_cast<double>(side - 1)) wr = static_cast<double>(side - 1);
  }

  int h0 = static_cast<int>(floor(hr));
  int w0 = static_cast<int>(floor(wr));
  if (h0 < 0) h0 = 0;
  if (h0 >= side) h0 = side - 1;
  if (w0 < 0) w0 = 0;
  if (w0 >= side) w0 = side - 1;
  const int h1 = (h0 + 1 < side) ? (h0 + 1) : (side - 1);
  const int w1 = (w0 + 1 < side) ? (w0 + 1) : (side - 1);

  const float dh = static_cast<float>(hr - static_cast<double>(h0));
  const float dw = static_cast<float>(wr - static_cast<double>(w0));
  const float wh0 = 1.0f - dh;
  const float wh1 = dh;
  const float ww0 = 1.0f - dw;
  const float ww1 = dw;

  const float p00 = __ldg(pos_embed + static_cast<size_t>(h0 * side + w0) * H + c);
  const float p01 = __ldg(pos_embed + static_cast<size_t>(h0 * side + w1) * H + c);
  const float p10 = __ldg(pos_embed + static_cast<size_t>(h1 * side + w0) * H + c);
  const float p11 = __ldg(pos_embed + static_cast<size_t>(h1 * side + w1) * H + c);

  const float pe = (wh0 * ww0) * p00 + (wh0 * ww1) * p01 + (wh1 * ww0) * p10 + (wh1 * ww1) * p11;
  x[static_cast<size_t>(p) * H + c] += __ldg(patch_b + c) + pe;
}

// Zero-stack Cody-Waite FP64 range reduction + degree-7/8 minimax sincos (<= 2 ULP, 0 B stack;
// eliminates libdevice Payne-Hanek's 32 B .local frame across sm_86/89/120a/121a).
__device__ __forceinline__ float2 vit_sincosf_nostack(float ang) {
  static constexpr double kInvPi2 = 0.63661977236758138243;
  static constexpr double kPi2Hi  = 1.57079632679489655800;
  static constexpr double kPi2Lo  = 6.12323399573676603587e-17;
  static constexpr float  kS1     = -1.6666654611e-01f;
  static constexpr float  kS2     =  8.3321608540e-03f;
  static constexpr float  kS3     = -1.9515295891e-04f;
  static constexpr float  kC1     =  4.1666641800e-02f;
  static constexpr float  kC2     = -1.3887316300e-03f;
  static constexpr float  kC3     =  2.4433157100e-05f;

  const double ang_d = static_cast<double>(ang);
  const double q_d   = rint(ang_d * kInvPi2);
  const double r_d   = fma(-q_d, kPi2Lo, fma(-q_d, kPi2Hi, ang_d));
  const float  r     = static_cast<float>(r_d);
  const float  r2    = r * r;
  const float  s     = fmaf(r * r2, fmaf(r2, fmaf(r2, kS3, kS2), kS1), r);
  const float  c     = fmaf(r2 * r2, fmaf(r2, fmaf(r2, kC3, kC2), kC1), fmaf(-0.5f, r2, 1.0f));
  const int32_t q    = static_cast<int32_t>(q_d);
  float out_s = (q & 1) ? c : s;
  float out_c = (q & 1) ? -s : c;
  if (q & 2) {
    out_s = -out_s;
    out_c = -out_c;
  }
  return make_float2(out_s, out_c);
}

// 2. Precompute 2D Vision RoPE cos/sin [N_patches, head_dim / 2]
// Matches HF `Qwen4ExpVisionRotaryEmbedding(dim = head_dim // 2, theta = 10000.0)`
// applied to `get_vision_position_ids(grid_thw, spatial_merge_size)`:
//   d in [0, half/2):     row * theta^(-2*d / half)
//   d in [half/2, half):  col * theta^(-2*(d - half/2) / half)
// Grid: N_patches, Block: 64
__global__ __launch_bounds__(64)
void k_vit_precompute_rope_f32(
    float* __restrict__ d_cos,   // [N_patches, half_hd]
    float* __restrict__ d_sin,   // [N_patches, half_hd]
    int32_t N_patches, int32_t half_hd,
    int32_t grid_h, int32_t grid_w, int32_t merge, float theta) {
  const int p = static_cast<int>(blockIdx.x);
  const int d = static_cast<int>(threadIdx.x);
  if (p >= N_patches || d >= half_hd) return;

  const int hw = grid_h * grid_w;
  const int within = p % hw;
  const int blocks_w = grid_w / merge;
  const int mm = merge * merge;
  const int in_col    = within % merge;
  const int in_row    = (within / merge) % merge;
  const int block_col = (within / mm) % blocks_w;
  const int block_row = within / (mm * blocks_w);
  const int row = block_row * merge + in_row;
  const int col = block_col * merge + in_col;

  const int quarter = half_hd >> 1;
  const int j = (d < quarter) ? d : (d - quarter);
  const int coord = (d < quarter) ? row : col;

  const double inv_freq = (j == 0)
      ? 1.0
      : exp(log(static_cast<double>(theta)) * (-static_cast<double>(2 * j) / static_cast<double>(half_hd)));
  const float ang = static_cast<float>(static_cast<double>(coord) * inv_freq);
  const float2 sc = vit_sincosf_nostack(ang);
  d_cos[static_cast<size_t>(p) * half_hd + d] = sc.y;
  d_sin[static_cast<size_t>(p) * half_hd + d] = sc.x;
}

// Portable 64-bit double warp sum reduction (works on every CUDA and ROCm/HIP version!)
__device__ __forceinline__ double vit_warp_reduce_sum_f64(double v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    uint64_t bits = 0;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t lo = static_cast<uint32_t>(bits & 0xFFFFFFFFULL);
    uint32_t hi = static_cast<uint32_t>(bits >> 32);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, off);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, off);
    uint64_t obits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    double other = 0.0;
    memcpy(&other, &obits, sizeof(other));
    v += other;
  }
  return v;
}

// 3. Exact FP64-accumulated LayerNorm (eps = 1e-6)
// Grid: N_rows, Block: 256
__global__ __launch_bounds__(256)
void k_vit_layernorm_f32(
    const float* __restrict__ x,      // [N_rows, D]
    const float* __restrict__ weight, // [D]
    const float* __restrict__ bias,   // [D]
    float* __restrict__ y,            // [N_rows, D]
    int32_t N_rows, int32_t D, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N_rows) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;

  const float* xr = x + static_cast<size_t>(row) * D;
  float* yr = y + static_cast<size_t>(row) * D;

  __shared__ double s_red[8];
  __shared__ float s_mean;
  __shared__ float s_inv_std;

  // Pass 1: mean
  double sum = 0.0;
  for (int c = tid; c < D; c += 256) {
    sum += static_cast<double>(__ldg(xr + c));
  }
  sum = vit_warp_reduce_sum_f64(sum);
  if (lane == 0) s_red[wid] = sum;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    s_mean = static_cast<float>(tot / static_cast<double>(D));
  }
  __syncthreads();
  const double mean_d = static_cast<double>(s_mean);

  // Pass 2: variance
  double sq = 0.0;
  for (int c = tid; c < D; c += 256) {
    const double diff = static_cast<double>(__ldg(xr + c)) - mean_d;
    sq += diff * diff;
  }
  sq = vit_warp_reduce_sum_f64(sq);
  if (lane == 0) s_red[wid] = sq;
  __syncthreads();
  if (tid == 0) {
    double tot = 0.0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const double var = tot / static_cast<double>(D);
    s_inv_std = static_cast<float>(1.0 / sqrt(var + static_cast<double>(eps)));
  }
  __syncthreads();

  const float mean_f = s_mean;
  const float inv_s = s_inv_std;
  for (int c = tid; c < D; c += 256) {
    const float norm_v = (__ldg(xr + c) - mean_f) * inv_s;
    yr[c] = norm_v * __ldg(weight + c) + __ldg(bias + c);
  }
}

// 4. Fused QKV bias add + 2D Vision RoPE + split/transpose [N, 3, H_heads, hd] -> [H_heads, N, hd]
// Matches HF:
//   qkv.reshape(seq_len, 3, num_heads, hd).permute(1, 0, 2, 3).unbind(0)
//   q_embed = (q * cos) + (rotate_half(q) * sin)
//   k_embed = (k * cos) + (rotate_half(k) * sin)
// Grid: dim3(num_heads, N_patches), Block: 128 (supports hd <= 128)
__global__ __launch_bounds__(128)
void k_vit_qkv_bias_rope_split_f32(
    const float* __restrict__ qkv,       // [N_patches, 3 * H]
    const float* __restrict__ qkv_bias,  // [3 * H]
    const float* __restrict__ d_cos,     // [N_patches, half_hd]
    const float* __restrict__ d_sin,     // [N_patches, half_hd]
    float* __restrict__ d_q,             // [num_heads, N_patches, hd]
    float* __restrict__ d_k,             // [num_heads, N_patches, hd]
    float* __restrict__ d_v,             // [num_heads, N_patches, hd]
    int32_t N_patches, int32_t num_heads, int32_t hd) {
  const int h = static_cast<int>(blockIdx.x);
  const int p = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  if (h >= num_heads || p >= N_patches) return;

  const int H = num_heads * hd;
  const int half_hd = hd >> 1;

  __shared__ float s_q[kVitMaxHeadDim];
  __shared__ float s_k[kVitMaxHeadDim];

  const size_t base = static_cast<size_t>(p) * (3 * H) + static_cast<size_t>(h) * hd;
  const size_t b_off = static_cast<size_t>(h) * hd;
  const size_t dst = (static_cast<size_t>(h) * N_patches + p) * hd;

  if (d < hd) {
    s_q[d] = __ldg(qkv + base + d) + __ldg(qkv_bias + b_off + d);
    s_k[d] = __ldg(qkv + base + H + d) + __ldg(qkv_bias + H + b_off + d);
    d_v[dst + d] = __ldg(qkv + base + 2 * H + d) + __ldg(qkv_bias + 2 * H + b_off + d);
  }
  __syncthreads();

  if (d < hd) {
    const int rd = (d < half_hd) ? d : (d - half_hd);
    const float cs = __ldg(d_cos + static_cast<size_t>(p) * half_hd + rd);
    const float sn = __ldg(d_sin + static_cast<size_t>(p) * half_hd + rd);
    float qr, kr;
    if (d < half_hd) {
      qr = s_q[d] * cs - s_q[d + half_hd] * sn;
      kr = s_k[d] * cs - s_k[d + half_hd] * sn;
    } else {
      qr = s_q[d] * cs + s_q[d - half_hd] * sn;
      kr = s_k[d] * cs + s_k[d - half_hd] * sn;
    }
    d_q[dst + d] = qr;
    d_k[dst + d] = kr;
  }
}

// 5. Pure IEEE FP32 Bidirectional Online-Softmax FlashAttention (is_causal = false)
// Supports arbitrary seg_len (= grid_h * grid_w) and grid_t frames (cu_seqlens per frame),
// head_dim <= 128 (4 regs/lane across 32-lane warp).
// Grid: dim3((seg_len + 7) / 8, num_heads, grid_t), Block: 256 (8 warps = 8 query rows/CTA)
__global__ __launch_bounds__(256)
void k_vit_attn_f32(
    const float* __restrict__ d_q,    // [num_heads, N_patches, hd]
    const float* __restrict__ d_k,    // [num_heads, N_patches, hd]
    const float* __restrict__ d_v,    // [num_heads, N_patches, hd]
    float* __restrict__ d_out,        // [N_patches, num_heads * hd]
    int32_t N_patches, int32_t seg_len, int32_t grid_t,
    int32_t num_heads, int32_t hd, float scale) {
  constexpr int kBC = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int h = static_cast<int>(blockIdx.y);
  const int frame = static_cast<int>(blockIdx.z);
  const int q_local = static_cast<int>(blockIdx.x) * 8 + wid;
  const bool q_valid = (q_local < seg_len);
  const int seg_base = frame * seg_len;
  const int q_global = seg_base + q_local;

  if (h >= num_heads || frame >= grid_t) return;

  const size_t head_base = static_cast<size_t>(h) * N_patches * hd;
  const float* q_ptr = d_q + head_base + static_cast<size_t>(q_global) * hd;

  float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (q_valid) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int d = lane + (r << 5);
      if (d < hd) q_reg[r] = __ldg(q_ptr + d);
    }
  }

  float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m_i = -1e38f;
  float l_i = 0.0f;

  // 16 * 128 * 4 * 2 = 16 KiB SMEM (high occupancy on sm_121a & gfx1151, zero bank conflicts!)
  __shared__ float s_k[kBC][kVitMaxHeadDim];
  __shared__ float s_v[kBC][kVitMaxHeadDim];

  const int total_elems_tile = kBC * hd;

  for (int k0 = 0; k0 < seg_len; k0 += kBC) {
    const int tile_n = (k0 + kBC <= seg_len) ? kBC : (seg_len - k0);

    // Cooperative coalesced load of K and V tiles into SMEM
    for (int idx = tid; idx < total_elems_tile; idx += 256) {
      const int j = idx / hd;
      const int d = idx - j * hd;
      if (j < tile_n) {
        const size_t kv_off = head_base + static_cast<size_t>(seg_base + k0 + j) * hd + d;
        s_k[j][d] = __ldg(d_k + kv_off);
        s_v[j][d] = __ldg(d_v + kv_off);
      } else {
        s_k[j][d] = 0.0f;
        s_v[j][d] = 0.0f;
      }
    }
    __syncthreads();

    if (q_valid) {
      // Keep the kBC=16 warp-uniform tile scores in lane registers (0 B local stack, 0 extra SMEM)
      // and evaluate expf(score - m_new) across lanes 0..tile_n-1 in parallel!
      float lane_score = -1e38f;
      float m_tile = -1e38f;

      for (int j = 0; j < tile_n; ++j) {
        float dot = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int d = lane + (r << 5);
          if (d < hd) dot = fmaf(q_reg[r], s_k[j][d], dot);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        const float sc = dot * scale;
        if (lane == j) lane_score = sc;
        m_tile = fmaxf(m_tile, sc);
      }

      const float m_new = fmaxf(m_i, m_tile);
      const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
      l_i *= alpha;
      #pragma unroll
      for (int r = 0; r < 4; ++r) o_reg[r] *= alpha;

      const float my_p = (lane < tile_n) ? expf(lane_score - m_new) : 0.0f;
      for (int j = 0; j < tile_n; ++j) {
        const float p = __shfl_sync(0xFFFFFFFFu, my_p, j);
        l_i += p;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int d = lane + (r << 5);
          if (d < hd) o_reg[r] = fmaf(p, s_v[j][d], o_reg[r]);
        }
      }
      m_i = m_new;
    }
    __syncthreads();
  }

  if (q_valid) {
    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    const size_t out_off = static_cast<size_t>(q_global) * (num_heads * hd) + static_cast<size_t>(h) * hd;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int d = lane + (r << 5);
      if (d < hd) d_out[out_off + d] = o_reg[r] * inv_l;
    }
  }
}

// 6. Residual + Bias Add: x[m, c] += y[m, c] + bias[c]
__global__ __launch_bounds__(256)
void k_vit_add_bias_residual_f32(
    float* __restrict__ x,
    const float* __restrict__ y,
    const float* __restrict__ bias,
    int32_t M, int32_t D) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (c >= D || m >= M) return;
  const size_t idx = static_cast<size_t>(m) * D + c;
  x[idx] += y[idx] + __ldg(bias + c);
}

// 7. Bias Add in-place: y[m, c] += bias[c]
__global__ __launch_bounds__(256)
void k_vit_add_bias_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int32_t M, int32_t D) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (c >= D || m >= M) return;
  y[static_cast<size_t>(m) * D + c] += __ldg(bias + c);
}

// 8. Bias + PyTorch tanh-approximate GELU (`gelu_pytorch_tanh`, used in 27 ViT MLP blocks)
__global__ __launch_bounds__(256)
void k_vit_bias_gelu_tanh_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int32_t M, int32_t D) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (c >= D || m >= M) return;
  const size_t idx = static_cast<size_t>(m) * D + c;
  const float v = y[idx] + __ldg(bias + c);
  float g;
  if (v >= 10.0f) {
    g = v;
  } else if (v <= -10.0f) {
    g = 0.0f;
  } else {
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    g = 0.5f * v * (1.0f + tanhf(inner));
  }
  y[idx] = g;
}

// 9. Bias + Exact erf GELU (`nn.GELU()`, used in `Qwen4ExpVisionPatchMerger`)
__global__ __launch_bounds__(256)
void k_vit_bias_gelu_exact_f32(
    float* __restrict__ y,
    const float* __restrict__ bias,
    int32_t M, int32_t D) {
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (c >= D || m >= M) return;
  const size_t idx = static_cast<size_t>(m) * D + c;
  const float v = y[idx] + __ldg(bias + c);
  y[idx] = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

// 10. Vision Embedding Scatter into LLM Token Embeddings & Hyper-Connection Streams
// Launches immediately after `k_embed_lookup_batch` during multimodal prefill (both main
// backbone with `dst_hc != nullptr` and MTP layer with `dst_hc == nullptr`).
// Grid: dim3((H + 255) / 256, n_vis), Block: 256
__global__ __launch_bounds__(256)
void k_scatter_vision_embeds_hc(
    const float* __restrict__ vis_embeds,     // [n_vis, H]
    const int32_t* __restrict__ vis_tok_idx,  // [n_vis] chunk-local token indices in [0, M)
    int32_t n_vis, int32_t M, int32_t H, int32_t hc,
    float* __restrict__ dst_emb,              // [M, H] (optional)
    float* __restrict__ dst_hc,               // [M, hc, H] FP32 (optional)
    __nv_bfloat16* __restrict__ dst_hc_bf16 = nullptr) {  // [M, hc, H] BF16 (optional)
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int i = static_cast<int>(blockIdx.y);
  if (c >= H || i >= n_vis) return;
  const int32_t m = __ldg(vis_tok_idx + i);
  if (m < 0 || m >= M) return;
  const float v = __ldg(vis_embeds + static_cast<size_t>(i) * H + c);
  if (dst_emb != nullptr) {
    dst_emb[static_cast<size_t>(m) * H + c] = v;
  }
  if (dst_hc != nullptr) {
    const size_t base = static_cast<size_t>(m) * (static_cast<size_t>(hc) * H) + c;
    for (int s = 0; s < hc; ++s) {
      dst_hc[base + static_cast<size_t>(s) * H] = v;
    }
  }
  if (dst_hc_bf16 != nullptr) {
    const __nv_bfloat16 bv = __float2bfloat16_rn(v);
    const size_t base = static_cast<size_t>(m) * (static_cast<size_t>(hc) * H) + c;
    for (int s = 0; s < hc; ++s) {
      dst_hc_bf16[base + static_cast<size_t>(s) * H] = bv;
    }
  }
}

// 11. Exact GPU BF16 -> Pure IEEE FP32 Promotion + Non-Finite Audit
// Bit-identical to `vit_parse::bf16_to_f32_host` (zero precision loss, zero atomics when finite).
__global__ __launch_bounds__(256)
void k_vit_bf16_to_f32(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t n,
    unsigned int* __restrict__ d_non_finite) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
  unsigned int local_nf = 0u;
  for (; idx < n; idx += stride) {
    const uint32_t bits = vit_bf16_to_f32_bits(__ldg(src + idx));
    if (!vit_f32_bits_is_finite(bits)) ++local_nf;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    dst[idx] = f;
  }
  if (local_nf != 0u && d_non_finite != nullptr) {
    atomicAdd(d_non_finite, local_nf);
  }
}

// 12. Exact GPU F16 -> Pure IEEE FP32 Promotion + Non-Finite Audit
// Bit-identical to `vit_parse::f16_to_f32_host` across all 65,536 IEEE-754 half bit patterns.
__global__ __launch_bounds__(256)
void k_vit_f16_to_f32(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t n,
    unsigned int* __restrict__ d_non_finite) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
  unsigned int local_nf = 0u;
  for (; idx < n; idx += stride) {
    const uint32_t bits = vit_f16_to_f32_bits(__ldg(src + idx));
    if (!vit_f32_bits_is_finite(bits)) ++local_nf;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(float));
    dst[idx] = f;
  }
  if (local_nf != 0u && d_non_finite != nullptr) {
    atomicAdd(d_non_finite, local_nf);
  }
}

// 13. Exact GPU F32 Non-Finite Audit (used when staging native F32 safetensors weights)
__global__ __launch_bounds__(256)
void k_vit_check_f32_finite(
    const float* __restrict__ src,
    size_t n,
    unsigned int* __restrict__ d_non_finite) {
  const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
  size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
  unsigned int local_nf = 0u;
  for (; idx < n; idx += stride) {
    const float v = __ldg(src + idx);
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(uint32_t));
    if (!vit_f32_bits_is_finite(bits)) ++local_nf;
  }
  if (local_nf != 0u && d_non_finite != nullptr) {
    atomicAdd(d_non_finite, local_nf);
  }
}

#endif  // STRATA_GPU

// -----------------------------------------------------------------------------
// Minimal Self-Contained JSON + Safetensors Parsing Helpers (Vision Model Dir)
// -----------------------------------------------------------------------------

namespace vit_parse {

using STTensorInfo = strata::safetensors_json::SafeTensorMeta;

static inline void skip_ws(const std::string& s, size_t& p, size_t end) {
  strata::safetensors_json::skip_ws(s, p, end);
}

static inline bool parse_json_string(const std::string& s, size_t& p, size_t end, std::string& out) {
  return strata::safetensors_json::parse_json_string(s, p, end, out);
}

static inline bool skip_json_value(const std::string& s, size_t& p, size_t end) {
  return strata::safetensors_json::skip_json_value(s, p, end);
}

static inline bool extract_json_object(
    const std::string& s, size_t obj_beg, size_t obj_end,
    const char* target_key, size_t& out_beg, size_t& out_end) {
  return strata::safetensors_json::extract_json_object(s, obj_beg, obj_end, target_key, out_beg, out_end);
}

static inline bool read_obj_int(
    const std::string& s, size_t obj_beg, size_t obj_end, const char* target_key, int32_t& out) {
  return strata::safetensors_json::read_json_int(s, obj_beg, obj_end, target_key, out);
}

static inline bool read_obj_float(
    const std::string& s, size_t obj_beg, size_t obj_end, const char* target_key, float& out) {
  return strata::safetensors_json::read_json_float(s, obj_beg, obj_end, target_key, out);
}

static inline bool parse_string_map(
    const std::string& s, size_t obj_beg, size_t obj_end,
    std::unordered_map<std::string, std::string>& out) {
  return strata::safetensors_json::parse_json_string_map(s, obj_beg, obj_end, out);
}

static inline bool parse_u64_array(
    const std::string& s, size_t& p, size_t end, std::vector<uint64_t>& out) {
  return strata::safetensors_json::parse_json_u64_array(s, p, end, out);
}

static inline bool parse_safetensors_header(
    const std::string& hdr,
    std::unordered_map<std::string, STTensorInfo>& out) {
  return strata::safetensors_json::parse_safetensors_header(hdr, out);
}

static inline float bf16_to_f32_host(uint16_t b) {
  return strata::fp_host::bf16_u16_to_f32_host(b);
}

static inline float f16_to_f32_host(uint16_t h) {
  return strata::fp_host::f16_u16_to_f32_host(h);
}

static inline bool read_file_all(const std::string& path, std::string& out) {
  return strata::safetensors_json::read_file_all(path, out);
}

static inline std::string strip_visual_prefix(const std::string& name) {
  static const char* kPref1 = "model.visual.";
  static const char* kPref2 = "visual.";
  if (name.compare(0, 13, kPref1) == 0) return name.substr(13);
  if (name.compare(0, 7, kPref2) == 0)  return name.substr(7);
  return std::string();
}

static inline bool parse_vit_dtype(const std::string& s, VitDtype& out) {
  if (s == "BF16") { out = VitDtype::BF16; return true; }
  if (s == "F16")  { out = VitDtype::F16;  return true; }
  if (s == "F32")  { out = VitDtype::F32;  return true; }
  return false;
}

static inline size_t vit_dtype_bytes(VitDtype dt) {
  return (dt == VitDtype::F32) ? 4u : 2u;
}

#if !defined(_WIN32)
static inline bool pread_all(int fd, void* dst, size_t nbytes, uint64_t offset) {
  return strata::safetensors_json::pread_all(fd, dst, nbytes, offset);
}
#endif

}  // namespace vit_parse

// -----------------------------------------------------------------------------
// VisionVitRuntime — Bundled 27-Layer FP32 ViT Engine (CUDA/HIP + CPU stub)
// Supports both Resident and Dynamic On-Demand VRAM staging (0 MiB idle VRAM).
// -----------------------------------------------------------------------------

struct VisionVitBlockPtrs {
  const float* norm1_w = nullptr;
  const float* norm1_b = nullptr;
  const float* norm2_w = nullptr;
  const float* norm2_b = nullptr;
  const float* qkv_w   = nullptr;
  const float* qkv_b   = nullptr;
  const float* proj_w  = nullptr;
  const float* proj_b  = nullptr;
  const float* fc1_w   = nullptr;
  const float* fc1_b   = nullptr;
  const float* fc2_w   = nullptr;
  const float* fc2_b   = nullptr;
};

struct VisionVitRuntime {
  VisionConfig cfg{};
  bool loaded = false;
  int64_t vram_weight_bytes = 0;

  // Dynamic On-Demand ViT state & pre-parsed metadata index
  bool dynamic_mode = false;
  bool weights_staged = false;
  std::string cached_model_dir;
  std::vector<VitShardMeta> shard_metas;
  std::unordered_map<std::string, VitTensorLoc> tensor_index;
  int64_t expected_fp32_bytes = 0;
  std::mutex vit_mu;
  int64_t dynamic_encodes = 0;
  double last_stage_ms = 0.0;
  double last_encode_ms = 0.0;

  VisionVitRuntime() = default;
  VisionVitRuntime(const VisionVitRuntime&) = delete;
  VisionVitRuntime& operator=(const VisionVitRuntime&) = delete;

  static inline void atomic_store_i64(int64_t* p, int64_t v) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#else
    *p = v;
#endif
  }
  static inline int64_t atomic_load_i64(const int64_t* p) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    return *p;
#endif
  }
  static inline void atomic_store_bool(bool* p, bool v) {
#if defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#else
    *p = v;
#endif
  }
  static inline bool atomic_load_bool(const bool* p) {
#if defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    return *p;
#endif
  }

  bool is_loaded() const { return atomic_load_bool(&loaded); }
  bool is_dynamic_mode() const { return atomic_load_bool(&dynamic_mode); }
  bool is_weights_staged() const { return atomic_load_bool(&weights_staged); }
  int64_t get_vram_weight_bytes() const { return atomic_load_i64(&vram_weight_bytes); }
  int32_t get_vision_mode() const {
    if (!is_loaded()) return 0;  // 0 = off
    return is_dynamic_mode() ? 2 : 1;  // 1 = resident, 2 = dynamic
  }

#ifdef STRATA_GPU
  cublasHandle_t vit_cublas = nullptr;
  cudaStream_t   vit_stream = nullptr;
  cudaEvent_t    vit_done_ev = nullptr;
  cudaEvent_t    vit_h2d_ev  = nullptr;

  // Single contiguous FP32 GPU weight slab (256-byte aligned per tensor, ~1.70 GiB for Qwen4 27L ViT)
  float* d_weight_slab = nullptr;
  size_t slab_elems = 0;

  struct VitTensorPlan {
    std::string rel_name;
    size_t elem_count = 0;
    size_t slab_elem_off = 0;  // 64-float (256-byte) aligned offset inside d_weight_slab
    const float** target_ptr = nullptr;
    int32_t shard_idx = -1;
    uint64_t file_offset = 0;
    uint64_t byte_length = 0;
    VitDtype dtype = VitDtype::BF16;
    std::vector<int64_t> shape;
    bool indexed = false;
  };
  std::vector<VitTensorPlan> tensor_plans;

  const float* patch_w     = nullptr;  // [hidden, patch_dim]
  const float* patch_b     = nullptr;  // [hidden]
  const float* pos_embed_w = nullptr;  // [num_pos, hidden]
  VisionVitBlockPtrs blocks[kVitMaxDepth]{};
  const float* merger_norm_w = nullptr;  // [hidden] (or merged_dim if postshuffle)
  const float* merger_norm_b = nullptr;
  const float* merger_fc1_w  = nullptr;  // [merged_dim, merged_dim]
  const float* merger_fc1_b  = nullptr;  // [merged_dim]
  const float* merger_fc2_w  = nullptr;  // [out_hidden, merged_dim]
  const float* merger_fc2_b  = nullptr;  // [out_hidden]

  // Dynamic FP32 scratch buffers (grown on demand for largest image seen; freed on dynamic release)
  int32_t scratch_cap_patches = 0;
  float* d_patches  = nullptr;  // [cap, patch_dim]
  float* d_x        = nullptr;  // [cap, H]
  float* d_norm     = nullptr;  // [cap, H]
  float* d_work     = nullptr;  // [cap, max(3*H, intermediate_size)]
  float* d_tmp      = nullptr;  // [cap, H]
  float* d_q        = nullptr;  // [num_heads, cap, hd]
  float* d_k        = nullptr;  // [num_heads, cap, hd]
  float* d_v        = nullptr;  // [num_heads, cap, hd]
  float* d_cos      = nullptr;  // [cap, hd / 2]
  float* d_sin      = nullptr;  // [cap, hd / 2]
  float* d_enc_out  = nullptr;  // [cap / merge_unit, out_hidden] (for host-output API)

  ~VisionVitRuntime() { cleanup(); }

  void null_weight_ptrs() {
    patch_w = nullptr;
    patch_b = nullptr;
    pos_embed_w = nullptr;
    for (int32_t l = 0; l < kVitMaxDepth; ++l) {
      blocks[l] = VisionVitBlockPtrs{};
    }
    merger_norm_w = nullptr;
    merger_norm_b = nullptr;
    merger_fc1_w = nullptr;
    merger_fc1_b = nullptr;
    merger_fc2_w = nullptr;
    merger_fc2_b = nullptr;
  }

  void free_scratch() {
    auto df = [](float*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    df(d_patches);
    df(d_x);
    df(d_norm);
    df(d_work);
    df(d_tmp);
    df(d_q);
    df(d_k);
    df(d_v);
    df(d_cos);
    df(d_sin);
    df(d_enc_out);
    scratch_cap_patches = 0;
  }

  // Release all GPU weight slab, scratch buffers, cuBLAS handle, events, and stream.
  // Safe to call repeatedly (idempotent) in both dynamic and resident modes.
  // Caller must hold `vit_mu`.
  void release_gpu_weights() {
    if (vit_stream) (void)cudaStreamSynchronize(vit_stream);
    free_scratch();
    null_weight_ptrs();
    if (d_weight_slab) { (void)cudaFree(d_weight_slab); d_weight_slab = nullptr; }
    if (vit_cublas)    { (void)cublasDestroy(vit_cublas); vit_cublas = nullptr; }
    if (vit_h2d_ev)    { (void)cudaEventDestroy(vit_h2d_ev); vit_h2d_ev = nullptr; }
    if (vit_done_ev)   { (void)cudaEventDestroy(vit_done_ev); vit_done_ev = nullptr; }
    if (vit_stream)    { (void)cudaStreamDestroy(vit_stream); vit_stream = nullptr; }
    atomic_store_bool(&weights_staged, false);
    atomic_store_i64(&vram_weight_bytes, 0);
  }

  void cleanup_locked() {
    release_gpu_weights();
    slab_elems = 0;
    expected_fp32_bytes = 0;
    cached_model_dir.clear();
    shard_metas.clear();
    tensor_index.clear();
    tensor_plans.clear();
    dynamic_encodes = 0;
    last_stage_ms = 0.0;
    last_encode_ms = 0.0;
    atomic_store_bool(&dynamic_mode, false);
    atomic_store_bool(&loaded, false);
  }

  void cleanup() {
    std::lock_guard<std::mutex> lk(vit_mu);
    cleanup_locked();
  }

  bool ensure_scratch(int32_t n_patches) {
    if (n_patches <= scratch_cap_patches) return true;
    if (vit_stream) (void)cudaStreamSynchronize(vit_stream);
    free_scratch();

    const int32_t cap = std::max<int32_t>(n_patches, 256);
    const size_t cap_u = static_cast<size_t>(cap);
    const size_t H = static_cast<size_t>(cfg.hidden_size);
    const size_t P = static_cast<size_t>(cfg.patch_dim());
    const size_t W_cols = static_cast<size_t>(std::max<int32_t>(3 * cfg.hidden_size, cfg.intermediate_size));
    const size_t half_hd = static_cast<size_t>(cfg.head_dim >> 1);
    const size_t n_merged_cap = (cap_u + static_cast<size_t>(cfg.spatial_merge_unit()) - 1) /
                                static_cast<size_t>(cfg.spatial_merge_unit());

    auto alloc_f = [](float*& ptr, size_t n) -> bool {
      return cudaMalloc(&ptr, std::max<size_t>(1, n) * sizeof(float)) == cudaSuccess;
    };
    const bool ok =
        alloc_f(d_patches, cap_u * P) &&
        alloc_f(d_x,       cap_u * H) &&
        alloc_f(d_norm,    cap_u * H) &&
        alloc_f(d_work,    cap_u * W_cols) &&
        alloc_f(d_tmp,     cap_u * H) &&
        alloc_f(d_q,       cap_u * H) &&
        alloc_f(d_k,       cap_u * H) &&
        alloc_f(d_v,       cap_u * H) &&
        alloc_f(d_cos,     cap_u * half_hd) &&
        alloc_f(d_sin,     cap_u * half_hd) &&
        alloc_f(d_enc_out, n_merged_cap * static_cast<size_t>(cfg.out_hidden_size));
    if (!ok) {
      free_scratch();
      fprintf(stderr, "[STRATA-VIT] Failed to allocate FP32 scratch for %d patches\n", cap);
      return false;
    }
    scratch_cap_patches = cap;
    return true;
  }

  // Fast contiguous single-slab GPU staging + exact GPU BF16/F16->FP32 promotion.
  // Streams raw bytes via pread in 2x8 MiB double-buffered chunks, converts bit-identically
  // on GPU with non_finite == 0 verification, and evicts shard page cache via posix_fadvise.
  // Caller must hold `vit_mu`.
  bool stage_weights_to_gpu(unsigned int* out_non_finite = nullptr) {
    if (out_non_finite) *out_non_finite = 0u;
    if (weights_staged && d_weight_slab != nullptr && vit_cublas != nullptr && vit_stream != nullptr) {
      return true;
    }
    if (tensor_plans.empty() || shard_metas.empty() || expected_fp32_bytes <= 0) {
      fprintf(stderr, "[STRATA-VIT] Cannot stage weights: metadata index is empty\n");
      return false;
    }

    release_gpu_weights();

    bool staged_ok = false;
    auto rollback_guard = make_vit_scope_exit([this, &staged_ok]() {
      if (!staged_ok) {
        this->release_gpu_weights();
      }
    });

    // 1. Create dedicated non-blocking stream + pedantic IEEE FP32 cuBLAS handle (NO TF32!)
    if (cudaStreamCreateWithFlags(&vit_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&vit_done_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&vit_h2d_ev, cudaEventDisableTiming) != cudaSuccess ||
        cublasCreate(&vit_cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(vit_cublas, vit_stream) != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "[STRATA-VIT] Failed to initialize dedicated ViT stream/cuBLAS handle\n");
      return false;
    }
#ifdef STRATA_CUDA_ONLY
    if (cublasSetMathMode(vit_cublas, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS) {
      (void)cublasSetMathMode(vit_cublas, CUBLAS_DEFAULT_MATH);
    }
#endif

    // 2. Allocate ONE single contiguous 256-byte-aligned-per-tensor FP32 slab
    const size_t slab_bytes = static_cast<size_t>(expected_fp32_bytes);
    if (cudaMalloc(&d_weight_slab, slab_bytes) != cudaSuccess) {
      fprintf(stderr, "[STRATA-VIT] cudaMalloc(%.1f MiB) failed for FP32 ViT weight slab\n",
              static_cast<double>(slab_bytes) / (1024.0 * 1024.0));
      return false;
    }
    for (const auto& tp : tensor_plans) {
      *(tp.target_ptr) = d_weight_slab + tp.slab_elem_off;
    }

    // 3. Allocate bounded 2 x 8 MiB host + GPU double-buffer and 4-byte non_finite counter.
    //    Declared in strict lifetime order: h_raw outlives tmp_guard (which syncs vit_stream).
    constexpr size_t kChunkBytes = 8u << 20;  // 8 MiB (divisible by 256 & 4)
    std::vector<uint8_t> h_raw[2];
    h_raw[0].resize(kChunkBytes);
    h_raw[1].resize(kChunkBytes);

    uint8_t* d_stage_tmp = nullptr;
    cudaEvent_t slot_ev[2] = {nullptr, nullptr};
    bool slot_in_flight[2] = {false, false};

    auto tmp_guard = make_vit_scope_exit([this, &d_stage_tmp, &slot_ev]() {
      if (this->vit_stream) (void)cudaStreamSynchronize(this->vit_stream);
      for (int s = 0; s < 2; ++s) {
        if (slot_ev[s]) { (void)cudaEventDestroy(slot_ev[s]); slot_ev[s] = nullptr; }
      }
      if (d_stage_tmp) { (void)cudaFree(d_stage_tmp); d_stage_tmp = nullptr; }
    });

    if (cudaMalloc(&d_stage_tmp, 2u * kChunkBytes + 256u) != cudaSuccess ||
        cudaEventCreateWithFlags(&slot_ev[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&slot_ev[1], cudaEventDisableTiming) != cudaSuccess) {
      fprintf(stderr, "[STRATA-VIT] Failed to allocate temporary GPU staging buffer\n");
      return false;
    }
    uint8_t* d_slot[2] = { d_stage_tmp, d_stage_tmp + kChunkBytes };
    unsigned int* d_nf = reinterpret_cast<unsigned int*>(d_stage_tmp + 2u * kChunkBytes);
    if (cudaMemsetAsync(d_nf, 0, sizeof(unsigned int), vit_stream) != cudaSuccess) {
      fprintf(stderr, "[STRATA-VIT] Failed to zero GPU non_finite counter\n");
      return false;
    }

    // 4. Stream each shard sequentially via pread -> H2D -> exact GPU BF16/F16->FP32 kernel
    int step = 0;
    for (const auto& sm : shard_metas) {
      if (sm.plan_indices.empty()) continue;
#if !defined(_WIN32)
      const int fd = ::open(sm.shard_path.c_str(), O_RDONLY);
      if (fd < 0) {
        fprintf(stderr, "[STRATA-VIT] Failed to open shard %s (errno=%d)\n", sm.shard_path.c_str(), errno);
        return false;
      }
#if defined(POSIX_FADV_SEQUENTIAL)
      if (sm.max_end > sm.min_off) {
        (void)posix_fadvise(fd, static_cast<off_t>(sm.min_off),
                            static_cast<off_t>(sm.max_end - sm.min_off),
                            POSIX_FADV_SEQUENTIAL);
      }
#endif
      auto fd_guard = make_vit_scope_exit([fd, &sm]() {
#if defined(POSIX_FADV_DONTNEED)
        if (sm.max_end > sm.min_off) {
          (void)posix_fadvise(fd, static_cast<off_t>(sm.min_off),
                              static_cast<off_t>(sm.max_end - sm.min_off),
                              POSIX_FADV_DONTNEED);
        }
#else
        (void)sm;
#endif
        ::close(fd);
      });
#else
      FILE* sf = fopen(sm.shard_path.c_str(), "rb");
      if (!sf) {
        fprintf(stderr, "[STRATA-VIT] Failed to open shard %s\n", sm.shard_path.c_str());
        return false;
      }
      auto fd_guard = make_vit_scope_exit([sf]() { fclose(sf); });
#endif

      for (size_t pidx : sm.plan_indices) {
        const auto& tp = tensor_plans[pidx];
        const size_t elem_bytes = vit_parse::vit_dtype_bytes(tp.dtype);
        const size_t max_elems_chunk = kChunkBytes / elem_bytes;
        size_t elem_done = 0;
        while (elem_done < tp.elem_count) {
          const size_t chunk_elems = std::min(tp.elem_count - elem_done, max_elems_chunk);
          const size_t chunk_bytes = chunk_elems * elem_bytes;
          const uint64_t foff = tp.file_offset + static_cast<uint64_t>(elem_done) * elem_bytes;
          const int slot = step & 1;
          ++step;

          if (slot_in_flight[slot]) {
            if (cudaEventSynchronize(slot_ev[slot]) != cudaSuccess) {
              fprintf(stderr, "[STRATA-VIT] Staging slot sync failed for %s\n", tp.rel_name.c_str());
              return false;
            }
            slot_in_flight[slot] = false;
          }

#if !defined(_WIN32)
          if (!vit_parse::pread_all(fd, h_raw[slot].data(), chunk_bytes, foff)) {
            fprintf(stderr, "[STRATA-VIT] pread error for model.visual.%s in %s\n",
                    tp.rel_name.c_str(), sm.shard_path.c_str());
            return false;
          }
#else
          if (fseeko(sf, static_cast<off_t>(foff), SEEK_SET) != 0 ||
              fread(h_raw[slot].data(), 1, chunk_bytes, sf) != chunk_bytes) {
            fprintf(stderr, "[STRATA-VIT] read error for model.visual.%s in %s\n",
                    tp.rel_name.c_str(), sm.shard_path.c_str());
            return false;
          }
#endif

          float* dst_ptr = d_weight_slab + tp.slab_elem_off + elem_done;
          constexpr int kThreads = 256;
          const int blocks = static_cast<int>(std::max<size_t>(
              1u, std::min<size_t>((chunk_elems + kThreads - 1u) / kThreads, 65535u)));

          if (tp.dtype == VitDtype::BF16) {
            if (cudaMemcpyAsync(d_slot[slot], h_raw[slot].data(), chunk_bytes,
                                cudaMemcpyHostToDevice, vit_stream) != cudaSuccess) {
              return false;
            }
            k_vit_bf16_to_f32<<<blocks, kThreads, 0, vit_stream>>>(
                reinterpret_cast<const uint16_t*>(d_slot[slot]), dst_ptr, chunk_elems, d_nf);
          } else if (tp.dtype == VitDtype::F16) {
            if (cudaMemcpyAsync(d_slot[slot], h_raw[slot].data(), chunk_bytes,
                                cudaMemcpyHostToDevice, vit_stream) != cudaSuccess) {
              return false;
            }
            k_vit_f16_to_f32<<<blocks, kThreads, 0, vit_stream>>>(
                reinterpret_cast<const uint16_t*>(d_slot[slot]), dst_ptr, chunk_elems, d_nf);
          } else {
            if (cudaMemcpyAsync(dst_ptr, h_raw[slot].data(), chunk_bytes,
                                cudaMemcpyHostToDevice, vit_stream) != cudaSuccess) {
              return false;
            }
            k_vit_check_f32_finite<<<blocks, kThreads, 0, vit_stream>>>(
                dst_ptr, chunk_elems, d_nf);
          }

          if (cudaEventRecord(slot_ev[slot], vit_stream) != cudaSuccess) {
            return false;
          }
          slot_in_flight[slot] = true;
          elem_done += chunk_elems;
        }
      }
      // fd_guard drops shard page cache (POSIX_FADV_DONTNEED) and closes fd here!
    }

    // 5. Finalize staging & verify 0 non-finite values (fail-closed)
    unsigned int h_nf = 0u;
    if (cudaMemcpyAsync(&h_nf, d_nf, sizeof(unsigned int), cudaMemcpyDeviceToHost, vit_stream) != cudaSuccess ||
        cudaStreamSynchronize(vit_stream) != cudaSuccess ||
        cudaGetLastError() != cudaSuccess) {
      fprintf(stderr, "[STRATA-VIT] CUDA error finalizing ViT GPU weight staging\n");
      return false;
    }
    if (out_non_finite) *out_non_finite = h_nf;
    if (h_nf != 0u) {
      fprintf(stderr, "[STRATA-VIT] ERROR: detected %u non-finite weight values during GPU staging; aborting\n", h_nf);
      return false;
    }

    staged_ok = true;
    atomic_store_bool(&weights_staged, true);
    atomic_store_i64(&vram_weight_bytes, expected_fp32_bytes);
    return true;
  }

  bool load_from_model_dir(const char* model_dir, bool dynamic = false) {
    std::lock_guard<std::mutex> lk(vit_mu);
    cleanup_locked();
    if (!model_dir || !model_dir[0]) return false;

    const std::string dir(model_dir);
    cfg = VisionConfig{};

    // 1. Optional config.json -> "vision_config"
    {
      std::string cfg_str;
      if (vit_parse::read_file_all(dir + "/config.json", cfg_str)) {
        size_t vb = 0, ve = 0;
        if (vit_parse::extract_json_object(cfg_str, 0, cfg_str.size(), "vision_config", vb, ve)) {
          vit_parse::read_obj_int(cfg_str, vb, ve, "depth", cfg.depth);
          vit_parse::read_obj_int(cfg_str, vb, ve, "hidden_size", cfg.hidden_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "num_heads", cfg.num_heads);
          vit_parse::read_obj_int(cfg_str, vb, ve, "intermediate_size", cfg.intermediate_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "out_hidden_size", cfg.out_hidden_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "patch_size", cfg.patch_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "spatial_merge_size", cfg.spatial_merge_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "temporal_patch_size", cfg.temporal_patch_size);
          vit_parse::read_obj_int(cfg_str, vb, ve, "in_channels", cfg.in_channels);
          vit_parse::read_obj_int(cfg_str, vb, ve, "num_position_embeddings", cfg.num_position_embeddings);
          vit_parse::read_obj_float(cfg_str, vb, ve, "layer_norm_eps", cfg.layer_norm_eps);
          vit_parse::read_obj_float(cfg_str, vb, ve, "rope_theta", cfg.rope_theta);
        }
      }
    }

    if (cfg.depth <= 0 || cfg.depth > kVitMaxDepth || cfg.num_heads <= 0 ||
        cfg.hidden_size <= 0 || (cfg.hidden_size % cfg.num_heads) != 0) {
      fprintf(stderr, "[STRATA-VIT] Invalid vision_config: depth=%d H=%d heads=%d\n",
              cfg.depth, cfg.hidden_size, cfg.num_heads);
      return false;
    }
    cfg.head_dim = cfg.hidden_size / cfg.num_heads;
    cfg.num_grid_per_side = static_cast<int32_t>(lround(sqrt(static_cast<double>(cfg.num_position_embeddings))));
    if (cfg.head_dim > kVitMaxHeadDim || (cfg.head_dim % 4) != 0 ||
        cfg.num_grid_per_side * cfg.num_grid_per_side != cfg.num_position_embeddings ||
        cfg.spatial_merge_size <= 0) {
      fprintf(stderr, "[STRATA-VIT] Unsupported vision geometry: hd=%d num_pos=%d merge=%d\n",
              cfg.head_dim, cfg.num_position_embeddings, cfg.spatial_merge_size);
      return false;
    }

    // 2. Discover safetensors shards carrying `model.visual.*` (or `visual.*`)
    std::unordered_map<std::string, std::vector<std::string>> shard_to_keys;
    {
      std::string idx_str;
      if (vit_parse::read_file_all(dir + "/model.safetensors.index.json", idx_str)) {
        size_t wb = 0, we = 0;
        if (!vit_parse::extract_json_object(idx_str, 0, idx_str.size(), "weight_map", wb, we)) {
          fprintf(stderr, "[STRATA-VIT] Missing weight_map in model.safetensors.index.json\n");
          return false;
        }
        std::unordered_map<std::string, std::string> wmap;
        if (!vit_parse::parse_string_map(idx_str, wb, we, wmap)) {
          fprintf(stderr, "[STRATA-VIT] Failed to parse weight_map in index json\n");
          return false;
        }
        for (const auto& kv : wmap) {
          if (!vit_parse::strip_visual_prefix(kv.first).empty()) {
            shard_to_keys[kv.second].push_back(kv.first);
          }
        }
      } else {
        const std::string single_path = dir + "/model.safetensors";
        FILE* probe = fopen(single_path.c_str(), "rb");
        if (probe) {
          fclose(probe);
          shard_to_keys["model.safetensors"] = {};
        }
      }
    }
    if (shard_to_keys.empty()) {
      fprintf(stderr, "[STRATA-VIT] No visual weights found in %s\n", model_dir);
      return false;
    }

    // 3. Build deterministic weight layout in single contiguous 256-byte-aligned FP32 slab
    tensor_plans.clear();
    tensor_plans.reserve(static_cast<size_t>(cfg.depth) * 12 + 16);
    std::unordered_map<std::string, size_t> rel_to_idx;

    size_t cursor = 0;
    auto add_tensor = [&](const std::string& rel, size_t elems, const float** dst_ptr) {
      // 256-byte alignment = 64 floats per tensor
      const size_t aligned = (cursor + 63u) & ~size_t(63u);
      rel_to_idx[rel] = tensor_plans.size();
      VitTensorPlan tp{};
      tp.rel_name = rel;
      tp.elem_count = elems;
      tp.slab_elem_off = aligned;
      tp.target_ptr = dst_ptr;
      tensor_plans.push_back(std::move(tp));
      cursor = aligned + elems;
    };

    const size_t H = static_cast<size_t>(cfg.hidden_size);
    const size_t I = static_cast<size_t>(cfg.intermediate_size);
    const size_t P = static_cast<size_t>(cfg.patch_dim());
    const size_t M_dim = static_cast<size_t>(cfg.merged_dim());
    const size_t O = static_cast<size_t>(cfg.out_hidden_size);
    const size_t N_pos = static_cast<size_t>(cfg.num_position_embeddings);

    add_tensor("patch_embed.proj.weight", H * P, &patch_w);
    add_tensor("patch_embed.proj.bias",   H,     &patch_b);
    add_tensor("pos_embed.weight",        N_pos * H, &pos_embed_w);

    for (int32_t l = 0; l < cfg.depth; ++l) {
      const std::string pfx = "blocks." + std::to_string(l) + ".";
      auto& B = blocks[l];
      add_tensor(pfx + "norm1.weight",         H,         &B.norm1_w);
      add_tensor(pfx + "norm1.bias",           H,         &B.norm1_b);
      add_tensor(pfx + "norm2.weight",         H,         &B.norm2_w);
      add_tensor(pfx + "norm2.bias",           H,         &B.norm2_b);
      add_tensor(pfx + "attn.qkv.weight",      3 * H * H, &B.qkv_w);
      add_tensor(pfx + "attn.qkv.bias",        3 * H,     &B.qkv_b);
      add_tensor(pfx + "attn.proj.weight",     H * H,     &B.proj_w);
      add_tensor(pfx + "attn.proj.bias",       H,         &B.proj_b);
      add_tensor(pfx + "mlp.linear_fc1.weight", I * H,    &B.fc1_w);
      add_tensor(pfx + "mlp.linear_fc1.bias",   I,        &B.fc1_b);
      add_tensor(pfx + "mlp.linear_fc2.weight", H * I,    &B.fc2_w);
      add_tensor(pfx + "mlp.linear_fc2.bias",   H,        &B.fc2_b);
    }

    const size_t mnorm_d = cfg.use_postshuffle_norm ? M_dim : H;
    add_tensor("merger.norm.weight",       mnorm_d,       &merger_norm_w);
    add_tensor("merger.norm.bias",         mnorm_d,       &merger_norm_b);
    add_tensor("merger.linear_fc1.weight", M_dim * M_dim, &merger_fc1_w);
    add_tensor("merger.linear_fc1.bias",   M_dim,         &merger_fc1_b);
    add_tensor("merger.linear_fc2.weight", O * M_dim,     &merger_fc2_w);
    add_tensor("merger.linear_fc2.bias",   O,             &merger_fc2_b);

    slab_elems = (cursor + 63u) & ~size_t(63u);
    expected_fp32_bytes = static_cast<int64_t>(slab_elems * sizeof(float));

    // 4. Parse safetensors headers ONLY (<10 ms, 0 B payload read) and validate all tensors
    std::vector<std::string> shard_names;
    shard_names.reserve(shard_to_keys.size());
    for (const auto& skv : shard_to_keys) shard_names.push_back(skv.first);
    std::sort(shard_names.begin(), shard_names.end());

    size_t indexed_count = 0;
    for (const auto& sname : shard_names) {
      const std::string spath = dir + "/" + sname;
      uint64_t data_base = 0;
      const int32_t sidx = static_cast<int32_t>(shard_metas.size());
      std::unordered_map<std::string, vit_parse::STTensorInfo> st_tensors;
      auto is_vis = [](const std::string& k) { return !vit_parse::strip_visual_prefix(k).empty(); };
      if (!strata::safetensors_json::parse_safetensors_header_from_path(
              spath, st_tensors, is_vis, sidx, &data_base, 128ULL << 20)) {
        fprintf(stderr, "[STRATA-VIT] Failed to parse safetensors header in %s\n", spath.c_str());
        cleanup_locked();
        return false;
      }

      VitShardMeta sm{};
      sm.shard_path = spath;
      sm.data_base = data_base;
      sm.min_off = UINT64_MAX;
      sm.max_end = 0;

      for (const auto& tkv : st_tensors) {
        const std::string rel = vit_parse::strip_visual_prefix(tkv.first);
        if (rel.empty()) continue;
        auto it = rel_to_idx.find(rel);
        if (it == rel_to_idx.end()) continue;
        const size_t pidx = it->second;
        VitTensorPlan& tp = tensor_plans[pidx];
        const auto& info = tkv.second;
        const uint64_t numel = info.numel();
        if (numel != tp.elem_count || info.off_end <= info.off_begin) {
          fprintf(stderr, "[STRATA-VIT] Shape mismatch for %s: got %llu elems, expected %zu\n",
                  tkv.first.c_str(), static_cast<unsigned long long>(numel), tp.elem_count);
          cleanup_locked();
          return false;
        }
        VitDtype dt = VitDtype::BF16;
        if (!vit_parse::parse_vit_dtype(info.dtype, dt)) {
          fprintf(stderr, "[STRATA-VIT] Unsupported dtype '%s' for %s\n",
                  info.dtype.c_str(), tkv.first.c_str());
          cleanup_locked();
          return false;
        }
        const uint64_t nbytes = info.off_end - info.off_begin;
        const uint64_t expected_raw = static_cast<uint64_t>(tp.elem_count) * vit_parse::vit_dtype_bytes(dt);
        if (nbytes != expected_raw) {
          fprintf(stderr, "[STRATA-VIT] Byte length mismatch for %s: got %llu, expected %llu\n",
                  tkv.first.c_str(), static_cast<unsigned long long>(nbytes),
                  static_cast<unsigned long long>(expected_raw));
          cleanup_locked();
          return false;
        }

        const uint64_t abs_off = data_base + info.off_begin;
        const uint64_t abs_end = abs_off + nbytes;
        if (abs_off < sm.min_off) sm.min_off = abs_off;
        if (abs_end > sm.max_end) sm.max_end = abs_end;

        if (!tp.indexed) {
          tp.shard_idx = sidx;
          tp.file_offset = abs_off;
          tp.byte_length = nbytes;
          tp.dtype = dt;
          tp.shape = info.shape;
          tp.indexed = true;
          sm.plan_indices.push_back(pidx);
          ++indexed_count;
        }

        VitTensorLoc loc{};
        loc.shard_path = spath;
        loc.shard_idx = sidx;
        loc.file_offset = abs_off;
        loc.byte_length = nbytes;
        loc.dtype = dt;
        loc.shape = info.shape;
        loc.elem_count = tp.elem_count;
        loc.slab_elem_off = tp.slab_elem_off;
        loc.plan_idx = pidx;
        tensor_index[tkv.first] = std::move(loc);
      }

      if (!sm.plan_indices.empty()) {
        std::sort(sm.plan_indices.begin(), sm.plan_indices.end(),
                  [this](size_t a, size_t b) {
                    return this->tensor_plans[a].file_offset < this->tensor_plans[b].file_offset;
                  });
        shard_metas.push_back(std::move(sm));
      }
    }

    if (indexed_count != tensor_plans.size()) {
      fprintf(stderr, "[STRATA-VIT] Incomplete visual weights: indexed %zu / %zu tensors\n",
              indexed_count, tensor_plans.size());
      for (const auto& tp : tensor_plans) {
        if (!tp.indexed) {
          fprintf(stderr, "[STRATA-VIT]   missing: model.visual.%s\n", tp.rel_name.c_str());
        }
      }
      cleanup_locked();
      return false;
    }

    cached_model_dir = dir;

    if (dynamic) {
      // Dynamic On-Demand Mode: 0 B GPU VRAM, no cuBLAS/stream, no locked host RAM until encode!
      atomic_store_bool(&dynamic_mode, true);
      atomic_store_bool(&weights_staged, false);
      atomic_store_i64(&vram_weight_bytes, 0);
      atomic_store_bool(&loaded, true);
      fprintf(stderr,
              "[STRATA-VIT] Ready in DYNAMIC mode (%zu tensors indexed, depth=%d, H=%d, out=%d, idle_vram=0.0 MiB, peak_stage=%.1f MiB) from %s\n",
              indexed_count, cfg.depth, cfg.hidden_size, cfg.out_hidden_size,
              static_cast<double>(expected_fp32_bytes) / (1024.0 * 1024.0), model_dir);
      return true;
    }

    // Resident Mode: stage once into single contiguous FP32 slab and keep resident in VRAM
    atomic_store_bool(&dynamic_mode, false);
    unsigned int non_finite_count = 0u;
    if (!stage_weights_to_gpu(&non_finite_count)) {
      cleanup_locked();
      return false;
    }
    atomic_store_bool(&loaded, true);
    fprintf(stderr,
            "[STRATA-VIT] Loaded %zu FP32 ViT tensors (depth=%d, H=%d, heads=%d, hd=%d, inter=%d, out=%d, %.1f MiB VRAM, non_finite=%u) from %s\n",
            indexed_count, cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.head_dim,
            cfg.intermediate_size, cfg.out_hidden_size,
            static_cast<double>(expected_fp32_bytes) / (1024.0 * 1024.0),
            non_finite_count, model_dir);
    return true;
  }

  // Core pure IEEE FP32 ViT forward pass (100% bit-identical in dynamic and resident modes).
  // Caller must hold `vit_mu` and have `weights_staged == true`.
  bool encode_image_locked(
      const float* h_patches_f32,
      int32_t grid_t, int32_t grid_h, int32_t grid_w,
      float* d_out_embeds,
      cudaStream_t sync_stream = nullptr) {
    if (!loaded || !weights_staged || !h_patches_f32 || !d_out_embeds) return false;
    const int32_t merge = cfg.spatial_merge_size;
    if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
        (grid_h % merge) != 0 || (grid_w % merge) != 0) {
      fprintf(stderr, "[STRATA-VIT] Invalid grid (%d, %d, %d) for merge=%d\n",
              grid_t, grid_h, grid_w, merge);
      return false;
    }

    const int64_t n_patches_64 = static_cast<int64_t>(grid_t) * grid_h * grid_w;
    if (n_patches_64 <= 0 || n_patches_64 > 65536) {
      fprintf(stderr, "[STRATA-VIT] Patch count %lld out of range [1..65536]\n",
              static_cast<long long>(n_patches_64));
      return false;
    }
    const int32_t N = static_cast<int32_t>(n_patches_64);
    const int32_t N_merged = N / cfg.spatial_merge_unit();
    const int32_t seg_len = grid_h * grid_w;
    const int32_t H = cfg.hidden_size;
    const int32_t I = cfg.intermediate_size;
    const int32_t P = cfg.patch_dim();
    const int32_t M_dim = cfg.merged_dim();
    const int32_t O = cfg.out_hidden_size;
    const int32_t half_hd = cfg.head_dim >> 1;

    if (!ensure_scratch(N)) return false;

    // Upload host patches in strict FIFO order on vit_stream.
    // When sync_stream != nullptr, sync vit_h2d_ev right after H2D so pageable caller buffers
    // can be freed immediately while all 27 ViT layers execute asynchronously on vit_stream.
    const size_t patch_bytes = static_cast<size_t>(N) * P * sizeof(float);
    if (cudaMemcpyAsync(d_patches, h_patches_f32, patch_bytes, cudaMemcpyHostToDevice, vit_stream) != cudaSuccess) {
      return false;
    }
    if (sync_stream != nullptr) {
      if (cudaEventRecord(vit_h2d_ev, vit_stream) != cudaSuccess) return false;
    }

    // Step 1: Patch embedding SGEMM: d_x[N, H] = d_patches[N, P] @ patch_w[H, P]^T
    if (vit_sgemm_rm(vit_cublas, N, H, P, patch_w, d_patches, d_x) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }

    // Step 2: Patch bias + bilinear align_corners=True pos_embed add
    k_vit_add_bias_and_pos_embed_f32<<<dim3(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(N)),
                                       256, 0, vit_stream>>>(
        d_x, patch_b, pos_embed_w, N, H, grid_h, grid_w,
        cfg.num_grid_per_side, merge, cfg.align_corners ? 1 : 0);

    // Step 3: Precompute 2D Vision RoPE cos/sin [N, head_dim / 2]
    k_vit_precompute_rope_f32<<<static_cast<unsigned>(N), 64, 0, vit_stream>>>(
        d_cos, d_sin, N, half_hd, grid_h, grid_w, merge, cfg.rope_theta);

    const float attn_scale = 1.0f / sqrtf(static_cast<float>(cfg.head_dim));
    const dim3 g_h(static_cast<unsigned>((H + 255) / 256), static_cast<unsigned>(N));
    const dim3 g_i(static_cast<unsigned>((I + 255) / 256), static_cast<unsigned>(N));
    const dim3 g_qkv(static_cast<unsigned>(cfg.num_heads), static_cast<unsigned>(N));
    const dim3 g_attn(static_cast<unsigned>((seg_len + 7) / 8),
                      static_cast<unsigned>(cfg.num_heads),
                      static_cast<unsigned>(grid_t));

    // Step 4: 27 ViT Transformer Blocks (pure FP32!)
    for (int32_t l = 0; l < cfg.depth; ++l) {
      const auto& B = blocks[l];

      // 4a. Attention sub-block
      k_vit_layernorm_f32<<<static_cast<unsigned>(N), 256, 0, vit_stream>>>(
          d_x, B.norm1_w, B.norm1_b, d_norm, N, H, cfg.layer_norm_eps);
      if (vit_sgemm_rm(vit_cublas, N, 3 * H, H, B.qkv_w, d_norm, d_work) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      k_vit_qkv_bias_rope_split_f32<<<g_qkv, 128, 0, vit_stream>>>(
          d_work, B.qkv_b, d_cos, d_sin, d_q, d_k, d_v, N, cfg.num_heads, cfg.head_dim);
      k_vit_attn_f32<<<g_attn, 256, 0, vit_stream>>>(
          d_q, d_k, d_v, d_norm, N, seg_len, grid_t, cfg.num_heads, cfg.head_dim, attn_scale);
      if (vit_sgemm_rm(vit_cublas, N, H, H, B.proj_w, d_norm, d_tmp) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      k_vit_add_bias_residual_f32<<<g_h, 256, 0, vit_stream>>>(d_x, d_tmp, B.proj_b, N, H);

      // 4b. MLP sub-block (`gelu_pytorch_tanh`)
      k_vit_layernorm_f32<<<static_cast<unsigned>(N), 256, 0, vit_stream>>>(
          d_x, B.norm2_w, B.norm2_b, d_norm, N, H, cfg.layer_norm_eps);
      if (vit_sgemm_rm(vit_cublas, N, I, H, B.fc1_w, d_norm, d_work) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      k_vit_bias_gelu_tanh_f32<<<g_i, 256, 0, vit_stream>>>(d_work, B.fc1_b, N, I);
      if (vit_sgemm_rm(vit_cublas, N, H, I, B.fc2_w, d_work, d_tmp) != CUBLAS_STATUS_SUCCESS) {
        return false;
      }
      k_vit_add_bias_residual_f32<<<g_h, 256, 0, vit_stream>>>(d_x, d_tmp, B.fc2_b, N, H);
    }

    // Step 5: Patch Merger (pre-shuffle LayerNorm -> 2x2 reshape [N_merged, 4608] -> FC1 + exact GELU -> FC2 [N_merged, 2048])
    if (cfg.use_postshuffle_norm) {
      k_vit_layernorm_f32<<<static_cast<unsigned>(N_merged), 256, 0, vit_stream>>>(
          d_x, merger_norm_w, merger_norm_b, d_norm, N_merged, M_dim, cfg.layer_norm_eps);
    } else {
      k_vit_layernorm_f32<<<static_cast<unsigned>(N), 256, 0, vit_stream>>>(
          d_x, merger_norm_w, merger_norm_b, d_norm, N, H, cfg.layer_norm_eps);
    }
    if (vit_sgemm_rm(vit_cublas, N_merged, M_dim, M_dim, merger_fc1_w, d_norm, d_work) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    k_vit_bias_gelu_exact_f32<<<dim3(static_cast<unsigned>((M_dim + 255) / 256), static_cast<unsigned>(N_merged)),
                                256, 0, vit_stream>>>(
        d_work, merger_fc1_b, N_merged, M_dim);
    if (vit_sgemm_rm(vit_cublas, N_merged, O, M_dim, merger_fc2_w, d_work, d_out_embeds) != CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    k_vit_add_bias_f32<<<dim3(static_cast<unsigned>((O + 255) / 256), static_cast<unsigned>(N_merged)),
                         256, 0, vit_stream>>>(
        d_out_embeds, merger_fc2_b, N_merged, O);

    if (sync_stream != nullptr) {
      (void)cudaEventRecord(vit_done_ev, vit_stream);
      (void)cudaStreamWaitEvent(sync_stream, vit_done_ev, 0);
      (void)cudaEventSynchronize(vit_h2d_ev);
    } else {
      if (cudaStreamSynchronize(vit_stream) != cudaSuccess) return false;
    }
    return cudaGetLastError() == cudaSuccess;
  }

  // Encode one image/video clip `[grid_t, grid_h, grid_w]` directly into GPU `d_out_embeds`.
  // Thread-safe and dynamic-mode-aware (synchronizes before releasing GPU weights in dynamic mode).
  bool encode_image(
      const float* h_patches_f32,
      int32_t grid_t, int32_t grid_h, int32_t grid_w,
      float* d_out_embeds,
      cudaStream_t sync_stream = nullptr) {
    std::lock_guard<std::mutex> lk(vit_mu);
    if (!loaded || !h_patches_f32 || !d_out_embeds) return false;
    auto rel_guard = make_vit_scope_exit([this]() { this->release_gpu_weights(); }, dynamic_mode);
    if (dynamic_mode && !weights_staged) {
      if (!stage_weights_to_gpu()) return false;
    }
    // In dynamic mode, always synchronize vit_stream before releasing GPU weight slab
    const bool ok = encode_image_locked(
        h_patches_f32, grid_t, grid_h, grid_w, d_out_embeds,
        dynamic_mode ? nullptr : sync_stream);
    return ok;
  }

  // Convenience host-output wrapper for C ABI `strata_vision_encode_image`:
  // encodes into internal `d_enc_out` and copies `[N_merged, out_hidden_size]` FP32 to `h_out_embeds`.
  // In dynamic mode, serializes via `vit_mu`, stages contiguous FP32 slab, runs exact ViT,
  // copies output to host, and guarantees release back to 0.0 MiB idle VRAM via RAII guard!
  // Returns `N_merged` (> 0) on success, or -1 on error.
  int32_t encode_image_to_host(
      const float* h_patches_f32,
      int32_t grid_t, int32_t grid_h, int32_t grid_w,
      float* h_out_embeds) {
    std::lock_guard<std::mutex> lk(vit_mu);
    if (!loaded || !h_patches_f32 || !h_out_embeds) return -1;
    const int32_t merge = cfg.spatial_merge_size;
    if (grid_t <= 0 || grid_h <= 0 || grid_w <= 0 ||
        (grid_h % merge) != 0 || (grid_w % merge) != 0) {
      return -1;
    }
    const int64_t n_patches_64 = static_cast<int64_t>(grid_t) * grid_h * grid_w;
    if (n_patches_64 <= 0 || n_patches_64 > 65536) return -1;
    const int32_t N = static_cast<int32_t>(n_patches_64);
    const int32_t N_merged = N / cfg.spatial_merge_unit();

    // RAII guard ensures GPU weights + scratch + cuBLAS/stream are ALWAYS released even on error!
    auto rel_guard = make_vit_scope_exit([this]() { this->release_gpu_weights(); }, dynamic_mode);

    double stage_ms = 0.0;
    if (dynamic_mode && !weights_staged) {
      const auto ts0 = std::chrono::steady_clock::now();
      if (!stage_weights_to_gpu()) return -1;
      const auto ts1 = std::chrono::steady_clock::now();
      stage_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
    }
    if (!weights_staged) return -1;

    const auto te0 = std::chrono::steady_clock::now();
    if (!ensure_scratch(N)) return -1;
    if (!encode_image_locked(h_patches_f32, grid_t, grid_h, grid_w, d_enc_out, nullptr)) {
      return -1;
    }
    const size_t out_bytes = static_cast<size_t>(N_merged) * static_cast<size_t>(cfg.out_hidden_size) * sizeof(float);
    if (cudaMemcpy(h_out_embeds, d_enc_out, out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
      return -1;
    }
    const auto te1 = std::chrono::steady_clock::now();
    const double encode_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();

    if (dynamic_mode) {
      rel_guard.active = false;
      release_gpu_weights();
      ++dynamic_encodes;
      last_stage_ms = stage_ms;
      last_encode_ms = encode_ms;
      fprintf(stderr,
              "[STRATA-VIT-DYN] stage=%.1fms encode=%.1fms released -> idle_vram=0.0 MiB\n",
              stage_ms, encode_ms);
    }
    return N_merged;
  }

#else  // !STRATA_GPU (CPU-only build stub)

  ~VisionVitRuntime() { cleanup(); }
  void cleanup() {
    std::lock_guard<std::mutex> lk(vit_mu);
    atomic_store_bool(&loaded, false);
    atomic_store_bool(&dynamic_mode, false);
    atomic_store_bool(&weights_staged, false);
    atomic_store_i64(&vram_weight_bytes, 0);
    expected_fp32_bytes = 0;
    cached_model_dir.clear();
    shard_metas.clear();
    tensor_index.clear();
    dynamic_encodes = 0;
    last_stage_ms = 0.0;
    last_encode_ms = 0.0;
  }
  bool load_from_model_dir(const char* /*model_dir*/, bool /*dynamic*/ = false) {
    fprintf(stderr, "[STRATA-VIT] CPU-only build: GPU vision encoder unavailable\n");
    return false;
  }
  int32_t encode_image_to_host(
      const float* /*h_patches_f32*/,
      int32_t /*grid_t*/, int32_t /*grid_h*/, int32_t /*grid_w*/,
      float* /*h_out_embeds*/) {
    return -1;
  }

#endif  // STRATA_GPU
};

}  // namespace strata
