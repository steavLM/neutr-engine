// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_loopd_pipeline.cuh — LoopD (arXiv:2612.03418) Track 1 + Track 2 for
//                             NeuTR Looped-JT (NTLP v1, core=[12..28), T=2/3)
//
// Two-phase single-header design (zero edits to any other header!):
//   Phase 1 (#ifndef STRATA_LOOPD_CORE_H):
//     Included in strata_qwen38_flash.cu right after strata_loop_sidecar.cuh.
//     Defines LDRA v1 binary format, LoopDLoraAdapter (0 B VRAM when unloaded),
//     LoopDCrossDepthCtx, all Track-1 / Track-2 CUDA kernels (100% NeuTR spline
//     compliant -> unsafe_excess_total == 0.0), and inline cross-depth hooks.
//   Phase 2 (#if defined(STRATA_LOOPD_PIPELINE_IMPL) && !defined(STRATA_LOOPD_IMPL_H)):
//     Included in strata_qwen38_flash.cu right after strata_loop_self_spec.cuh.
//     Defines StrataLoopDPipeline (Track 1 Cross-Depth L12..L27 Batching +
//     Pass-1 Early-Exit Coda / DFlash2 / LDRA Drafting + Early-Exit Fallback
//     Branch Tree + 100% Bit-Exact Rollback + Live/Standalone Parity Verifier)
//     and loopd_extract_teacher() for Spark GB10 Eq. (1) LDRA distillation.
//
// Strict Guarantees:
//   - Default OFF (STRATA_LOOPD_PIPE unset & STRATA_LOOPD_LORA unset):
//       0.00 MiB extra VRAM, 0.0 KL, zero runtime overhead.
//   - Active Track 1 (STRATA_LOOPD_PIPE=1) & Track 2 (STRATA_LOOPD_LORA=<path>):
//       100.000% bitwise-identical greedy T=2/3 outputs, 0.0 KL, 0.0 unsafe_excess.
//       Real prefix KV / QSA / GDN states are NEVER mutated by <MASK> rows or LDRA.
// =============================================================================

#ifndef STRATA_LOOPD_CORE_H
#define STRATA_LOOPD_CORE_H

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <string>
#include <vector>

namespace strata {

// -----------------------------------------------------------------------------
// LDRA v1 Binary Format (Track 2 — Rank-64 Pass-1 Diffusion LoRA + Coda Bridge)
// Exact byte-for-byte match with tools/train_loopd_lora.py!
// -----------------------------------------------------------------------------

static constexpr uint32_t kLdraVersion = 1u;
static constexpr uint32_t kLdraFlagHasBridge = 1u << 0;
static constexpr uint32_t kLdraFlagFp16      = 1u << 1;

static constexpr int32_t kLoopDMaxT          = 4;   // supports T=2, T=3 (up to 4)
static constexpr int32_t kLoopDMaxK          = 8;   // max micro-block size k <= 8
static constexpr int32_t kLoopDMaxMaskK      = 8;   // max <MASK> tokens per pass <= 8
static constexpr int32_t kLoopDMaxStages     = 8;   // up to T main + 1 mask + (T-1) fallback
static constexpr int32_t kLoopDQsaBlkSave    = 8;   // covers up to 32 tokens of QSA blocks

enum LdraTensorKind : uint32_t {
  LDRA_T_MASK_EMB      = 0,   // [hidden] FP16
  LDRA_T_MASK_POS_OFF  = 1,   // [max_mask_k, hidden] FP16
  LDRA_T_Q_PROJ_A      = 2,   // [rank, hidden] FP16 (QSA layer)
  LDRA_T_Q_PROJ_B      = 3,   // [Hq*2*hd, rank] FP16 (QSA layer)
  LDRA_T_O_PROJ_A      = 4,   // [rank, Hq*hd] FP16 (QSA layer)
  LDRA_T_O_PROJ_B      = 5,   // [hidden, rank] FP16 (QSA layer)
  LDRA_T_GDN_IN_A      = 6,   // [rank, hidden] FP16 (GDN layer -> ssm_qkv)
  LDRA_T_GDN_IN_B      = 7,   // [conv_dim, rank] FP16 (GDN layer -> ssm_qkv)
  LDRA_T_GDN_OUT_A     = 8,   // [rank, Hv*dv] FP16 (GDN layer -> ssm_out)
  LDRA_T_GDN_OUT_B     = 9,   // [hidden, rank] FP16 (GDN layer -> ssm_out)
  LDRA_T_FFN_GATE_A    = 10,  // [rank, hidden] FP16 (shexp gate)
  LDRA_T_FFN_GATE_B    = 11,  // [shexp_inter, rank] FP16
  LDRA_T_FFN_UP_A      = 12,  // [rank, hidden] FP16 (shexp up)
  LDRA_T_FFN_UP_B      = 13,  // [shexp_inter, rank] FP16
  LDRA_T_FFN_DOWN_A    = 14,  // [rank, shexp_inter] FP16 (shexp down)
  LDRA_T_FFN_DOWN_B    = 15,  // [hidden, rank] FP16
  LDRA_T_BRIDGE_NORM   = 16,  // [hc_count * hidden] FP32 (optional Pass-1->Logits bridge)
  LDRA_T_BRIDGE_A      = 17,  // [rank, hidden] FP16
  LDRA_T_BRIDGE_B      = 18,  // [hidden, rank] FP16
  LDRA_T_COUNT         = 19,
};

enum LdraDtype : uint32_t {
  LDRA_DTYPE_F32 = 0,
  LDRA_DTYPE_F16 = 1,
};

struct alignas(8) LdraHeader {
  char     magic[4];      // "LDRA"
  uint32_t version;       // 1
  uint32_t flags;         // kLdraFlag*
  uint32_t rank;          // e.g. 64
  uint32_t core_start;    // 12
  uint32_t core_end;      // 28
  uint32_t hidden;        // 2048
  uint32_t hc_count;      // 4
  uint32_t max_mask_k;    // 8
  uint32_t n_tensors;     // number of LdraTensorDesc entries right after header
  float    lora_scale;    // scale applied to B @ (A @ x), e.g. alpha / rank
  uint32_t align_bytes;   // 64
  uint32_t reserved[4];   // zero
};
static_assert(sizeof(LdraHeader) == 64, "LdraHeader must be exactly 64 bytes");

struct alignas(8) LdraTensorDesc {
  uint32_t kind;          // LdraTensorKind
  int32_t  layer_id;      // -1 for global/bridge, [core_start..core_end) for core layers
  uint32_t rows;
  uint32_t cols;
  uint32_t dtype;         // LdraDtype (0=FP32, 1=FP16)
  uint32_t reserved;
  uint64_t data_offset;   // byte offset from start of file (64-byte aligned)
};
static_assert(sizeof(LdraTensorDesc) == 32, "LdraTensorDesc must be exactly 32 bytes");

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)

// -----------------------------------------------------------------------------
// Track-2 LDRA FP16 Rank-64 Mask-Only Kernels (STRICTLY NEVER touch real rows!)
// -----------------------------------------------------------------------------

struct LdraProjPair {
  const __half* a = nullptr;  // [rank, in_dim] FP16
  const __half* b = nullptr;  // [out_dim, rank] FP16
  int32_t in_dim  = 0;
  int32_t out_dim = 0;
  int32_t rank    = 0;
  inline bool active() const { return a != nullptr && b != nullptr && rank > 0 && in_dim > 0 && out_dim > 0; }
};

struct LdraLayerWeights {
  LdraProjPair q_proj;
  LdraProjPair o_proj;
  LdraProjPair gdn_in;
  LdraProjPair gdn_out;
  LdraProjPair ffn_gate;
  LdraProjPair ffn_up;
  LdraProjPair ffn_down;
  bool any_active = false;
  bool any_shexp  = false;
};

// Initialize <MASK> rows [row_off .. row_off + n_mask) in d_res_hc [M, hc, H]:
//   d_res_hc[(row_off + j), s, d] = mask_emb[d] + mask_pos_off[j, d]
__global__ __launch_bounds__(256)
void k_loopd_init_mask_rows(
    const __half* __restrict__ mask_emb,      // [H]
    const __half* __restrict__ mask_pos_off,  // [max_mask_k, H] (optional)
    float* __restrict__ d_res_hc,             // [M, hc, H]
    int32_t row_off, int32_t n_mask, int32_t max_mask_k,
    int32_t H, int32_t hc) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int j = static_cast<int>(blockIdx.y);
  if (d >= H || j >= n_mask) return;
  float v = __half2float(__ldg(mask_emb + d));
  if (mask_pos_off != nullptr && j < max_mask_k) {
    v += __half2float(__ldg(mask_pos_off + static_cast<size_t>(j) * H + d));
  }
  const size_t base = static_cast<size_t>(row_off + j) * static_cast<size_t>(hc * H);
  for (int s = 0; s < hc; ++s) {
    d_res_hc[base + static_cast<size_t>(s) * H + d] = v;
  }
}

// Stage 1: mid_f32[j, r] = sum_k A[r, k] * x[(row_off + j), k]
// XKind: 0 = FP32, 1 = FP16, 2 = BF16. Operates STRICTLY on [row_off .. row_off + n_mask)!
template <int XKind>
__global__ __launch_bounds__(128)
void k_loopd_ldra_gemv_a_f16(
    const __half* __restrict__ A,       // [rank, K] FP16
    const void*   __restrict__ x_base,  // [M, K]
    float*        __restrict__ mid_f32, // [n_mask, rank]
    int32_t row_off, int32_t n_mask, int32_t rank, int32_t K) {
  const int r = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y);
  if (r >= rank || j >= n_mask) return;
  const int tid = threadIdx.x;
  const __half* a_row = A + static_cast<size_t>(r) * K;
  const size_t x_off = static_cast<size_t>(row_off + j) * K;
  float acc = 0.0f;
  for (int k = tid; k < K; k += 128) {
    float xv = 0.0f;
    if constexpr (XKind == 0) {
      xv = __ldg(static_cast<const float*>(x_base) + x_off + k);
    } else if constexpr (XKind == 1) {
      xv = __half2float(__ldg(static_cast<const __half*>(x_base) + x_off + k));
    } else {
      xv = __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(x_base) + x_off + k));
    }
    acc = fmaf(__half2float(__ldg(a_row + k)), xv, acc);
  }
  acc = warp_reduce_sum(acc);
  __shared__ float smem[4];
  if ((tid & 31) == 0) smem[tid >> 5] = acc;
  __syncthreads();
  if (tid == 0) {
    mid_f32[static_cast<size_t>(j) * rank + r] = smem[0] + smem[1] + smem[2] + smem[3];
  }
}

// Stage 2: y[(row_off + j), n] += scale * sum_r B[n, r] * mid_f32[j, r]
// YKind: 0 = FP32, 1 = FP16, 2 = BF16. Operates STRICTLY on [row_off .. row_off + n_mask)!
template <int YKind>
__global__ __launch_bounds__(256)
void k_loopd_ldra_gemv_b_f16(
    const __half* __restrict__ B,        // [N, rank] FP16
    const float*  __restrict__ mid_f32,  // [n_mask, rank]
    void*         __restrict__ y_base,   // [M, N]
    int32_t row_off, int32_t n_mask, int32_t N, int32_t rank, float scale) {
  const int n = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int j = static_cast<int>(blockIdx.y);
  if (n >= N || j >= n_mask) return;
  const __half* b_row = B + static_cast<size_t>(n) * rank;
  const float*  m_row = mid_f32 + static_cast<size_t>(j) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc = fmaf(__half2float(__ldg(b_row + r)), m_row[r], acc);
  }
  const float delta = acc * scale;
  const size_t y_idx = static_cast<size_t>(row_off + j) * N + n;
  if constexpr (YKind == 0) {
    static_cast<float*>(y_base)[y_idx] += delta;
  } else if constexpr (YKind == 1) {
    __half* yp = static_cast<__half*>(y_base);
    yp[y_idx] = __float2half_rn(__half2float(yp[y_idx]) + delta);
  } else {
    __nv_bfloat16* yp = static_cast<__nv_bfloat16*>(y_base);
    yp[y_idx] = __float2bfloat16(__bfloat162float(yp[y_idx]) + delta);
  }
}

// Pass-1-to-Logits Coda Bridge RMSNorm + HC Stream Collapse:
//   d_res_hc[j, hc, H] -> d_mixed[j, H] = (1/hc) * sum_s RMSNorm(d_res_hc[j, s, :], bridge_norm[s, :])
// Uses exact NeuTR eval_rsqrt spline -> unsafe_excess_total == 0.0!
__global__ __launch_bounds__(256)
void k_loopd_coda_bridge_norm_collapse(
    const float* __restrict__ res_hc,       // [n_rows, hc, H]
    const float* __restrict__ bridge_norm,  // [hc, H] FP32 (optional, 1.0 if null)
    float*       __restrict__ out_h,        // [n_rows, H] FP32
    int32_t n_rows, int32_t H, int32_t hc, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int j = static_cast<int>(blockIdx.x);
  if (j >= n_rows) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  __shared__ float s_inv[8];
  __shared__ float smem[8];

  const float* row_base = res_hc + static_cast<size_t>(j) * static_cast<size_t>(hc * H);
  float ex = 0.0f, tl = 0.0f;
  for (int s = 0; s < hc; ++s) {
    const float* xs = row_base + static_cast<size_t>(s) * H;
    float sq = 0.0f;
    for (int d = tid; d < H; d += 256) {
      const float v = __ldg(xs + d);
      sq = fmaf(v, v, sq);
    }
    sq = warp_reduce_sum(sq);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (tid == 0) {
      float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
      s_inv[s] = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(H) + eps, &ex, &tl);
    }
    __syncthreads();
  }
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float* dst = out_h + static_cast<size_t>(j) * H;
  for (int d = tid; d < H; d += 256) {
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
      const float x = __ldg(row_base + static_cast<size_t>(s) * H + d);
      const float g = bridge_norm ? __ldg(bridge_norm + static_cast<size_t>(s) * H + d) : 1.0f;
      acc = fmaf(x * s_inv[s], g, acc);
    }
    dst[d] = acc * inv_hc;
  }
  if (is_neutr && tid == 0) {
    if (ex != 0.0f) atomicAdd(d_ex + CH_RMS_HC, ex);
    if (tl != 0.0f) atomicAdd(d_tl + CH_RMS_HC, tl);
  }
}

// -----------------------------------------------------------------------------
// Track-2 Read-Only GDN & QSA Kernels for <MASK> Rows (ZERO State Mutation!)
// -----------------------------------------------------------------------------

// Read-only GDN conv1d + SiLU + L2-norm on <MASK> rows [row_off .. row_off + n_mask).
// Reads real prefix conv_state into local registers, evolves conv locally across mask rows
// (or independently per mask token), and NEVER writes to conv_state_pool!
__global__ __launch_bounds__(256)
void k_loopd_gdn_mask_conv_readonly(
    const float* __restrict__ qkv_in,          // [M, conv_dim]
    const float* __restrict__ conv_w,          // [conv_dim, K]
    const float* __restrict__ conv_state_pool, // READ-ONLY Pass-0 real prefix conv state!
    size_t conv_seq_stride, size_t layer_off,
    float* __restrict__ qkv_act_out,           // [M, conv_dim]
    int32_t slot_id, int32_t row_off, int32_t n_mask,
    int32_t conv_dim, int32_t conv_k,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const int km1 = conv_k - 1;
  const float* st = conv_state_pool + static_cast<size_t>(slot_id) * conv_seq_stride +
                    layer_off + static_cast<size_t>(c) * km1;
  const float* w  = conv_w + static_cast<size_t>(c) * conv_k;

  float hist[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < km1 && i < 4; ++i) hist[i] = __ldg(st + i);

  float ex = 0.0f, tl = 0.0f;
  for (int j = 0; j < n_mask; ++j) {
    const float x = __ldg(qkv_in + static_cast<size_t>(row_off + j) * conv_dim + c);
    float acc = 0.0f;
    for (int i = 0; i < km1; ++i) acc = fmaf(hist[i], __ldg(w + i), acc);
    acc = fmaf(x, __ldg(w + km1), acc);
    qkv_act_out[static_cast<size_t>(row_off + j) * conv_dim + c] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
    // Advance ONLY thread-local register history; NEVER write back to conv_state_pool!
    for (int i = 0; i + 1 < km1; ++i) hist[i] = hist[i + 1];
    if (km1 > 0) hist[km1 - 1] = x;
  }
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if ((threadIdx.x & 31) == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_GDN_SILU_CONV, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_GDN_SILU_CONV, tl);
    }
  }
}

// Read-only GDN recurrence on <MASK> rows [row_off .. row_off + n_mask) (dk=128, dv=128).
// Loads Pass-0's real prefix S (from active ping-pong bank) into registers, projects
// mask tokens sequentially in registers (without mutating state_S_pool or state_S_bak_pool!),
// and writes ONLY gdn_raw_out[row_off .. row_off + n_mask).
// Also supports optional fallback-write mode (write_dst_S != nullptr -> writes final BF16 S to
// isolated fallback snapshot buffer, STILL zero mutation to live state_S_pool!).
__global__ __launch_bounds__(256)
void k_loopd_gdn_mask_recurrence_readonly(
    const float* __restrict__ qkv_act,      // [M, conv_dim] (already L2-normalized Q/K)
    const float* __restrict__ beta_raw,     // [M, Hv]
    const float* __restrict__ alpha_raw,    // [M, Hv]
    const float* __restrict__ ssm_dt,       // [Hv]
    const float* __restrict__ ssm_a,        // [Hv]
    const __nv_bfloat16* __restrict__ state_S_pool,
    const __nv_bfloat16* __restrict__ state_S_bak_pool,
    const int32_t*       __restrict__ d_buf_idx,
    size_t s_seq_stride, size_t layer_off,
    float* __restrict__ gdn_raw_out,        // [M, Hv * 128]
    int32_t slot_id, int32_t row_off, int32_t n_rows,
    int32_t conv_dim, int32_t Hk, int32_t Hv,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __nv_bfloat16* __restrict__ src_S_direct = nullptr,  // if non-null, read from this [Hv*128*128] directly
    __nv_bfloat16*       __restrict__ dst_S_direct = nullptr   // if non-null, write final S here (fallback snapshot)
) {
  const int hv = static_cast<int>(blockIdx.x);
  const int v_half = static_cast<int>(blockIdx.y);  // 0: dv 0..63, 1: dv 64..127
  if (hv >= Hv || v_half >= 2) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int col_pair = (v_half << 5) + lane;
  const int hk = hv % Hk;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_part[8][2][32];
  __shared__ float s_beta;
  __shared__ float s_decay;

  const __nv_bfloat16* S_read = nullptr;
  if (src_S_direct != nullptr) {
    S_read = src_S_direct + static_cast<size_t>(hv) * 16384;
  } else {
    const int cur_b = (d_buf_idx != nullptr && state_S_bak_pool != nullptr) ? (d_buf_idx[slot_id] & 1) : 0;
    const __nv_bfloat16* pool = (cur_b == 0) ? state_S_pool : state_S_bak_pool;
    S_read = pool + static_cast<size_t>(slot_id) * s_seq_stride + layer_off + static_cast<size_t>(hv) * 16384;
  }

  const int r0 = wid * 16;
  float s0[16], s1[16];
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    const size_t roff = static_cast<size_t>(r0 + r) * 128;
    const uint32_t u = __ldg(reinterpret_cast<const uint32_t*>(S_read + roff) + col_pair);
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
    s0[r] = f01.x;
    s1[r] = f01.y;
  }

  const float dt_hv = __ldg(ssm_dt + hv);
  const float a_hv  = __ldg(ssm_a + hv);
  const float q_scale = rsqrtf(128.0f);
  float ex_b = 0.0f, tl_b = 0.0f, ex_g = 0.0f, tl_g = 0.0f;

  for (int j = 0; j < n_rows; ++j) {
    const int m = row_off + j;
    const float* qa = qkv_act + static_cast<size_t>(m) * conv_dim;
    if (tid < 128) {
      s_q[tid] = __ldg(qa + hk * 128 + tid) * q_scale;
      s_k[tid] = __ldg(qa + (Hk + hk) * 128 + tid);
    }
    if (tid == 0) {
      s_beta = eval_sigmoid(is_neutr, tbl, __ldg(beta_raw + static_cast<size_t>(m) * Hv + hv), &ex_b, &tl_b);
      const float sp = eval_softplus(is_neutr, tbl, __ldg(alpha_raw + static_cast<size_t>(m) * Hv + hv) + dt_hv, &ex_g, &tl_g);
      s_decay = eval_exp_neg(is_neutr, tbl, TBL_EXP_DECAY, sp * a_hv, &ex_g, &tl_g);
    }
    __syncthreads();

    const float g = s_decay;
    const float b = s_beta;
    float p0 = 0.0f, p1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      s0[r] *= g;
      s1[r] *= g;
      const float kr = s_k[r0 + r];
      p0 = fmaf(s0[r], kr, p0);
      p1 = fmaf(s1[r], kr, p1);
    }
    s_part[wid][0][lane] = p0;
    s_part[wid][1][lane] = p1;
    __syncthreads();

    float kv0 = 0.0f, kv1 = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
      kv0 += s_part[w][0][lane];
      kv1 += s_part[w][1][lane];
    }
    const float* v_ptr = qa + 2 * Hk * 128 + hv * 128;
    const float v0 = __ldg(v_ptr + col_pair * 2);
    const float v1 = __ldg(v_ptr + col_pair * 2 + 1);
    const float d0 = b * (v0 - kv0);
    const float d1 = b * (v1 - kv1);

    float o0 = 0.0f, o1 = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const float kr = s_k[r0 + r];
      const float qr = s_q[r0 + r];
      const float n0 = fmaf(kr, d0, s0[r]);
      const float n1 = fmaf(kr, d1, s1[r]);
      s0[r] = (n_rows > 1) ? __bfloat162float(__float2bfloat16_rn(n0)) : n0;
      s1[r] = (n_rows > 1) ? __bfloat162float(__float2bfloat16_rn(n1)) : n1;
      o0 = fmaf(n0, qr, o0);
      o1 = fmaf(n1, qr, o1);
    }
    __syncthreads();  // Wait for all warps to finish reading s_part (kv0/kv1) before reusing s_part!
    s_part[wid][0][lane] = o0;
    s_part[wid][1][lane] = o1;
    __syncthreads();

    if (wid == 0) {
      float sum0 = 0.0f, sum1 = 0.0f;
      #pragma unroll
      for (int w = 0; w < 8; ++w) {
        sum0 += s_part[w][0][lane];
        sum1 += s_part[w][1][lane];
      }
      float* out_p = gdn_raw_out + static_cast<size_t>(m) * (Hv * 128) + hv * 128;
      out_p[col_pair * 2]     = sum0;
      out_p[col_pair * 2 + 1] = sum1;
    }
    __syncthreads();
  }

  // Strictly NO write to live state_S_pool! Only optional isolated fallback snapshot buffer!
  if (dst_S_direct != nullptr) {
    __nv_bfloat16* S_dst = dst_S_direct + static_cast<size_t>(hv) * 16384;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      const size_t roff = static_cast<size_t>(r0 + r) * 128;
      const __nv_bfloat162 bf2 = __floats2bfloat162_rn(s0[r], s1[r]);
      reinterpret_cast<uint32_t*>(S_dst + roff)[col_pair] = *reinterpret_cast<const uint32_t*>(&bf2);
    }
  }

  if (is_neutr && tid == 0) {
    if (ex_b != 0.0f) atomicAdd(d_ex + CH_GDN_SIG_BETA_Z, ex_b);
    if (tl_b != 0.0f) atomicAdd(d_tl + CH_GDN_SIG_BETA_Z, tl_b);
    if (ex_g != 0.0f) atomicAdd(d_ex + CH_GDN_SOFTPLUS_EXP, ex_g);
    if (tl_g != 0.0f) atomicAdd(d_tl + CH_GDN_SOFTPLUS_EXP, tl_g);
  }
}

// Read-only QK-Norm + RoPE for <MASK> (or isolated 1-token fallback) rows [row_off .. row_off + n_rows).
// Writes rotated Q -> q_rot_out[row_off + j], rotated K -> mask_krot_out[j], V -> mask_v_out[j].
// Writes ZERO bytes to real prefix KV cache or QSA cache!
__global__ __launch_bounds__(256)
void k_loopd_qsa_mask_qk_rope_readonly(
    const float* __restrict__ q_full,       // [M, Hq * 2 * hd]
    const float* __restrict__ k_in,         // [M, Hkv * hd]
    const float* __restrict__ v_in,         // [M, Hkv * hd]
    const float* __restrict__ q_norm_w,     // [hd]
    const float* __restrict__ k_norm_w,     // [hd]
    float* __restrict__ q_rot_out,          // [M, Hq * hd]
    float* __restrict__ mask_krot_out,      // [n_rows, Hkv * hd] FP32
    float* __restrict__ mask_v_out,         // [n_rows, Hkv * hd] FP32
    int32_t row_off, int32_t n_rows, int32_t start_pos, int32_t slot_id,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float eps,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    float yarn_factor, float orig_max_pos,
    const float* __restrict__ d_b_yarn_ptr, const int32_t* __restrict__ d_b_rope_delta) {
  const int b = static_cast<int>(blockIdx.x);
  const int j = static_cast<int>(blockIdx.y);
  if (j >= n_rows || b >= Hq + Hkv) return;
  const int d = threadIdx.x;
  const bool is_q = (b < Hq);
  const int h = is_q ? b : (b - Hq);
  const int m = row_off + j;
  const float eff_yarn = (d_b_yarn_ptr != nullptr && slot_id >= 0) ? d_b_yarn_ptr[slot_id] : yarn_factor;
  const int32_t rope_pos = start_pos + j + ((d_b_rope_delta != nullptr && slot_id >= 0) ? d_b_rope_delta[slot_id] : 0);

  const size_t q_off = static_cast<size_t>(m) * (Hq * 2 * hd) + h * (2 * hd);
  const size_t k_off = static_cast<size_t>(m) * (Hkv * hd) + h * hd;
  const float* nw = is_q ? q_norm_w : k_norm_w;

  __shared__ float s_vec[256];
  __shared__ float s_inv;
  __shared__ float smem[8];

  const float v = (d < hd) ? (is_q ? q_full[q_off + d] : k_in[k_off + d]) : 0.0f;
  float sq = warp_reduce_sum(v * v);
  const int wid = d >> 5, lane = d & 31;
  if (lane == 0) smem[wid] = sq;
  __syncthreads();
  if (d == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float ex = 0.0f, tl = 0.0f;
    s_inv = eval_rsqrt(is_neutr, tbl, tot / static_cast<float>(hd) + eps, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_RMS_QK, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_RMS_QK, tl);
    }
  }
  __syncthreads();
  if (d < hd) s_vec[d] = v * s_inv * __ldg(nw + d);
  __syncthreads();

  float out_v = (d < hd) ? s_vec[d] : 0.0f;
  const int half_rot = rotary_dim >> 1;
  if (d < half_rot) {
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, d, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[d] * cs - s_vec[d + half_rot] * sn;
  } else if (d < rotary_dim) {
    const int i = d - half_rot;
    float sn, cs;
    st_rope_sincos_yarn(rope_pos, i, rotary_dim, rope_theta, eff_yarn, orig_max_pos, sn, cs);
    out_v = s_vec[i] * sn + s_vec[d] * cs;
  }

  if (d < hd) {
    if (is_q) {
      const float msc = st_yarn_mscale(eff_yarn);
      q_rot_out[static_cast<size_t>(m) * (Hq * hd) + h * hd + d] = out_v * msc;
    } else {
      const size_t mo = static_cast<size_t>(j) * (Hkv * hd) + h * hd + d;
      mask_krot_out[mo] = out_v;
      mask_v_out[mo]    = v_in[k_off + d];
    }
  }
}

// Read-only GQA attention for <MASK> rows (or 1-token fallback row):
//   - Attends causally to real prefix KV [0 .. prefix_len) (KvMode: 0=NVFP4, 1=FP8, 2=FP16, 3=F32)
//   - Attends bidirectionally to ALL mask tokens [0 .. n_mask) in (mask_krot, mask_v)
//     (when n_mask == 1 for fallback, this is exact causal self-attention [0 .. prefix_len]!)
//   - Writes ZERO bytes to real prefix KV cache or QSA cache!
//   - Uses exact NeuTR spline ops (eval_exp_neg, eval_fast_softmax_recip, eval_sigmoid).
template <int KvMode>
__global__ __launch_bounds__(256)
void k_loopd_qsa_mask_attn_readonly(
    const float* __restrict__ q_rot,         // [M, Hq * hd]
    const float* __restrict__ q_full,        // [M, Hq * 2 * hd]
    const uint8_t* __restrict__ kv_k_f8,     // NVFP4 or FP8
    const uint8_t* __restrict__ kv_v_f8,
    const uint8_t* __restrict__ kv_ksc_f4,   // NVFP4 only
    const uint8_t* __restrict__ kv_vsc_f4,
    const float*   __restrict__ kv_ks_f8,    // NVFP4 or FP8
    const float*   __restrict__ kv_vs_f8,
    const __half*  __restrict__ kv_k_h,      // FP16 only
    const __half*  __restrict__ kv_v_h,
    const float*   __restrict__ kv_k_f32,    // F32 only
    const float*   __restrict__ kv_v_f32,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    const float* __restrict__ mask_krot,     // [n_mask, Hkv * hd] FP32
    const float* __restrict__ mask_v,        // [n_mask, Hkv * hd] FP32
    float* __restrict__ ctx_out,             // [M, Hq * hd]
    __half* __restrict__ ctx_out_h,          // optional [M, Hq * hd] FP16
    Q8_1Mat ctx_q,                           // optional dp4a Q8_1 (row_off-adjusted)
    int32_t slot_id, int32_t row_off, int32_t n_mask, int32_t prefix_len,
    int32_t Hq, int32_t Hkv, int32_t hd,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int qh = static_cast<int>(blockIdx.x);
  const int j  = static_cast<int>(blockIdx.y);
  if (qh >= Hq || j >= n_mask) return;
  const int m = row_off + j;
  const int kvh = qh / (Hq / Hkv);
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;

  __shared__ float s_q[256];
  __shared__ float s_tile[32];
  __shared__ float s_meta[4];

  if (tid < hd) {
    s_q[tid] = __ldg(q_rot + static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid);
  }
  __syncthreads();

  const float scale = rsqrtf(static_cast<float>(hd));
  float m_run = -1e30f;
  float l_run = 0.0f;
  float o_run = 0.0f;
  float ex = 0.0f, tl = 0.0f;

  // 1. Causal attention over real Pass-0 prefix KV [0 .. prefix_len)
  const size_t s_kv_base  = static_cast<size_t>(slot_id) * kv_seq_stride + layer_off;
  const size_t s_bsc_base = static_cast<size_t>(slot_id) * kv_bsc_seq_stride + bsc_layer_off;
  const size_t s_sc_base  = static_cast<size_t>(slot_id) * kv_sc_seq_stride + sc_layer_off;
  const int hd_half = hd >> 1;
  const int hd_blk  = hd >> 4;
  const int byte_off = tid >> 1;
  const int is_hi    = tid & 1;
  const int blk_off  = tid >> 4;

  for (int32_t t0 = 0; t0 < prefix_len; t0 += 32) {
    const int32_t nt = (prefix_len - t0 < 32) ? (prefix_len - t0) : 32;
    for (int k = wid; k < nt; k += 8) {
      const int32_t t = t0 + k;
      const size_t tk_h = static_cast<size_t>(t) * Hkv + kvh;
      float dot = 0.0f;
      if constexpr (KvMode == 0) {
        const uint8_t* kt   = kv_k_f8   + s_kv_base  + tk_h * hd_half;
        const uint8_t* ksct = kv_ksc_f4 + s_bsc_base + tk_h * hd_blk;
        for (int d = lane * 2; d < hd; d += 64) {
          const float2 kf = __half22float2(fp4x2_to_h2_dev(__ldg(kt + (d >> 1))));
          const float bsc = fp8_e4m3_to_fp32(__ldg(ksct + (d >> 4)));
          dot = fmaf(s_q[d], kf.x * bsc, fmaf(s_q[d + 1], kf.y * bsc, dot));
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_tile[k] = dot * __ldg(kv_ks_f8 + s_sc_base + tk_h) * scale;
      } else if constexpr (KvMode == 1) {
        const uint8_t* kt = kv_k_f8 + s_kv_base + tk_h * hd;
        for (int d = lane; d < hd; d += 32) {
          dot = fmaf(s_q[d], fp8_e4m3_to_fp32(__ldg(kt + d)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_tile[k] = dot * __ldg(kv_ks_f8 + s_sc_base + tk_h) * scale;
      } else if constexpr (KvMode == 2) {
        const __half* kt = kv_k_h + s_kv_base + tk_h * hd;
        for (int d = lane; d < hd; d += 32) {
          dot = fmaf(s_q[d], __half2float(__ldg(kt + d)), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_tile[k] = dot * scale;
      } else {
        const float* kt = kv_k_f32 + s_kv_base + tk_h * hd;
        for (int d = lane; d < hd; d += 32) {
          dot = fmaf(s_q[d], __ldg(kt + d), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_tile[k] = dot * scale;
      }
    }
    __syncthreads();

    if (wid == 0) {
      float val = (lane < nt) ? s_tile[lane] : -1e30f;
      float m_tile = val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      const float m_new = fmaxf(m_run, m_tile);
      float alpha = 0.0f;
      if (lane == 0 && m_run > -1e29f) {
        alpha = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_run - m_new, &ex, &tl);
      }
      alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
      float w = 0.0f;
      if (lane < nt) {
        w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, val - m_new, &ex, &tl);
        if constexpr (KvMode == 0 || KvMode == 1) {
          const size_t tk_h = static_cast<size_t>(t0 + lane) * Hkv + kvh;
          s_tile[lane] = w * __ldg(kv_vs_f8 + s_sc_base + tk_h);
        } else {
          s_tile[lane] = w;
        }
      }
      const float l_tile = warp_reduce_sum(w);
      if (lane == 0) {
        s_meta[0] = alpha;
        s_meta[1] = m_new;
        s_meta[2] = l_run * alpha + l_tile;
      }
    }
    __syncthreads();
    const float alpha = s_meta[0];
    m_run = s_meta[1];
    l_run = s_meta[2];

    if (tid < hd) {
      o_run *= alpha;
      for (int k = 0; k < nt; ++k) {
        const size_t tk_h = static_cast<size_t>(t0 + k) * Hkv + kvh;
        float vv = 0.0f;
        if constexpr (KvMode == 0) {
          const float2 fv = __half22float2(fp4x2_to_h2_dev(__ldg(kv_v_f8 + s_kv_base + tk_h * hd_half + byte_off)));
          const float bsc = fp8_e4m3_to_fp32(__ldg(kv_vsc_f4 + s_bsc_base + tk_h * hd_blk + blk_off));
          vv = (is_hi ? fv.y : fv.x) * bsc;
        } else if constexpr (KvMode == 1) {
          vv = fp8_e4m3_to_fp32(__ldg(kv_v_f8 + s_kv_base + tk_h * hd + tid));
        } else if constexpr (KvMode == 2) {
          vv = __half2float(__ldg(kv_v_h + s_kv_base + tk_h * hd + tid));
        } else {
          vv = __ldg(kv_v_f32 + s_kv_base + tk_h * hd + tid);
        }
        o_run = fmaf(s_tile[k], vv, o_run);
      }
    }
    __syncthreads();
  }

  // 2. Bidirectional attention across ALL mask tokens [0 .. n_mask) in (mask_krot, mask_v)
  {
    const int nt = n_mask;
    for (int k = wid; k < nt; k += 8) {
      const float* kt = mask_krot + static_cast<size_t>(k) * (Hkv * hd) + kvh * hd;
      float dot = 0.0f;
      for (int d = lane; d < hd; d += 32) dot = fmaf(s_q[d], __ldg(kt + d), dot);
      dot = warp_reduce_sum(dot);
      if (lane == 0) s_tile[k] = dot * scale;
    }
    __syncthreads();

    if (wid == 0) {
      float val = (lane < nt) ? s_tile[lane] : -1e30f;
      float m_tile = val;
      #pragma unroll
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xFFFFFFFFu, m_tile, off));
      const float m_new = fmaxf(m_run, m_tile);
      float alpha = 0.0f;
      if (lane == 0 && m_run > -1e29f) {
        alpha = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, m_run - m_new, &ex, &tl);
      }
      alpha = __shfl_sync(0xFFFFFFFFu, alpha, 0);
      float w = 0.0f;
      if (lane < nt) {
        w = eval_exp_neg(is_neutr, tbl, TBL_EXP_ATTN, val - m_new, &ex, &tl);
        s_tile[lane] = w;
      }
      const float l_tile = warp_reduce_sum(w);
      if (lane == 0) {
        s_meta[0] = alpha;
        s_meta[1] = m_new;
        s_meta[2] = l_run * alpha + l_tile;
      }
    }
    __syncthreads();
    const float alpha = s_meta[0];
    l_run = s_meta[2];

    if (tid < hd) {
      o_run *= alpha;
      for (int k = 0; k < nt; ++k) {
        const float vv = __ldg(mask_v + static_cast<size_t>(k) * (Hkv * hd) + kvh * hd + tid);
        o_run = fmaf(s_tile[k], vv, o_run);
      }
    }
    __syncthreads();
  }

  // 3. Softmax reciprocal normalization + Q-gate sigmoid + output write
  if (tid == 0) {
    const int64_t ctx_tot = static_cast<int64_t>(prefix_len + n_mask);
    s_meta[3] = is_neutr ? eval_fast_softmax_recip(tbl, l_run, ctx_tot, &ex, &tl)
                         : (1.0f / fmaxf(l_run, 1e-12f));
  }
  __syncthreads();

  if (tid < hd) {
    const float inv_l = s_meta[3];
    const float q_gate = __ldg(q_full + static_cast<size_t>(m) * (Hq * 2 * hd) + qh * (2 * hd) + hd + tid);
    const float sig = eval_sigmoid(is_neutr, tbl, q_gate, &ex, &tl);
    const float res = (o_run * inv_l) * sig;
    const size_t oi = static_cast<size_t>(m) * (Hq * hd) + qh * hd + tid;
    ctx_out[oi] = res;
    if (ctx_out_h != nullptr) ctx_out_h[oi] = __float2half_rn(res);
    if (ctx_q.q != nullptr) {
      const int blk_off_q = tid & ~31;
      const size_t base = static_cast<size_t>(j) * (Hq * hd) + qh * hd;
      const int nb32 = (Hq * hd) >> 5;
      quant32_warp(res, lane, ctx_q.q + base + blk_off_q,
                   ctx_q.q_lo ? (ctx_q.q_lo + base + blk_off_q) : nullptr,
                   ctx_q.ds32 + static_cast<size_t>(j) * nb32 + ((qh * hd + blk_off_q) >> 5));
    }
  }
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if (lane == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_ATTN_SOFTMAX_GATE, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_ATTN_SOFTMAX_GATE, tl);
    }
  }
}

// Isolated 1-token GDN conv1d + SiLU (reads from src_conv, writes updated state to dst_conv; NEVER touches live!)
__global__ __launch_bounds__(256)
void k_loopd_fb_gdn_conv_single(
    const float* __restrict__ qkv_in,    // [M, conv_dim]
    const float* __restrict__ conv_w,    // [conv_dim, conv_k]
    const float* __restrict__ src_conv,  // [conv_dim * (conv_k - 1)]
    float*       __restrict__ dst_conv,  // [conv_dim * (conv_k - 1)]
    float*       __restrict__ qkv_act,   // [M, conv_dim]
    int32_t row_off, int32_t conv_dim, int32_t conv_k,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= conv_dim) return;
  const int km1 = conv_k - 1;
  const float* st = src_conv + static_cast<size_t>(c) * km1;
  float*       ds = dst_conv + static_cast<size_t>(c) * km1;
  const float* w  = conv_w   + static_cast<size_t>(c) * conv_k;
  const float x   = __ldg(qkv_in + static_cast<size_t>(row_off) * conv_dim + c);
  float acc = 0.0f;
  for (int i = 0; i < km1; ++i) {
    const float hi = __ldg(st + i);
    acc = fmaf(hi, __ldg(w + i), acc);
    if (i > 0) ds[i - 1] = hi;
  }
  if (km1 > 0) ds[km1 - 1] = x;
  acc = fmaf(x, __ldg(w + km1), acc);
  float ex = 0.0f, tl = 0.0f;
  qkv_act[static_cast<size_t>(row_off) * conv_dim + c] = eval_silu(is_neutr, tbl, acc, &ex, &tl);
  if (is_neutr) {
    ex = warp_reduce_sum(ex);
    tl = warp_reduce_sum(tl);
    if ((threadIdx.x & 31) == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_GDN_SILU_CONV, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_GDN_SILU_CONV, tl);
    }
  }
}

// Store 1 promoted fallback token's FP32 rotated K & V into live KV cache at `pos` (NVFP4/FP8/FP16/F32)
__global__ __launch_bounds__(256)
void k_loopd_fb_store_kv_nvfp4(
    const float* __restrict__ k_rot,  // [Hkv, hd]
    const float* __restrict__ v_in,   // [Hkv, hd]
    uint8_t* __restrict__ kv_k_pool, uint8_t* __restrict__ kv_v_pool,
    uint8_t* __restrict__ kv_ksc_pool, uint8_t* __restrict__ kv_vsc_pool,
    float*   __restrict__ kv_ks_pool, float*   __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off,
    size_t kv_bsc_seq_stride, size_t bsc_layer_off,
    size_t kv_sc_seq_stride, size_t sc_layer_off,
    int32_t slot_id, int32_t pos, int32_t Hkv, int32_t hd) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= Hkv) return;
  const int d = threadIdx.x;
  const int wid = d >> 5, lane = d & 31;
  __shared__ float smem[8], smem_v[8];
  const float kv = (d < hd) ? k_rot[static_cast<size_t>(h) * hd + d] : 0.0f;
  const float vv = (d < hd) ? v_in[static_cast<size_t>(h) * hd + d]  : 0.0f;
  float ak = fabsf(kv), av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / (6.0f * 448.0f)), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / (6.0f * 448.0f)), 1e-12f);
    smem[0] = 1.0f / ks; smem[1] = ks;
    smem_v[0] = 1.0f / vs; smem_v[1] = vs;
    const size_t sc_off = static_cast<size_t>(slot_id) * kv_sc_seq_stride + sc_layer_off + static_cast<size_t>(pos) * Hkv + h;
    kv_ks_pool[sc_off] = ks;
    kv_vs_pool[sc_off] = vs;
  }
  __syncthreads();
  float gk = fabsf(kv), gv = fabsf(vv);
  #pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    gk = fmaxf(gk, __shfl_xor_sync(0xFFFFFFFFu, gk, off));
    gv = fmaxf(gv, __shfl_xor_sync(0xFFFFFFFFu, gv, off));
  }
  const uint8_t ksc_b = float_to_fp8_e4m3_dev(gk * (1.0f / 6.0f) * smem[0]);
  const uint8_t vsc_b = float_to_fp8_e4m3_dev(gv * (1.0f / 6.0f) * smem_v[0]);
  const float k_sc_real = fp8_e4m3_to_fp32(ksc_b) * smem[1];
  const float v_sc_real = fp8_e4m3_to_fp32(vsc_b) * smem_v[1];
  const float kn = (k_sc_real > 0.0f) ? (kv / k_sc_real) : 0.0f;
  const float vn = (v_sc_real > 0.0f) ? (vv / v_sc_real) : 0.0f;
  const float kn_hi = __shfl_xor_sync(0xFFFFFFFFu, kn, 1);
  const float vn_hi = __shfl_xor_sync(0xFFFFFFFFu, vn, 1);
  if (d < hd) {
    const size_t tk_h = static_cast<size_t>(pos) * Hkv + h;
    if ((d & 1) == 0) {
      const size_t off = static_cast<size_t>(slot_id) * kv_seq_stride + layer_off + tk_h * static_cast<size_t>(hd >> 1) + (d >> 1);
      kv_k_pool[off] = float2_to_fp4x2_dev(kn, kn_hi);
      kv_v_pool[off] = float2_to_fp4x2_dev(vn, vn_hi);
    }
    if ((d & 15) == 0) {
      const size_t off = static_cast<size_t>(slot_id) * kv_bsc_seq_stride + bsc_layer_off + tk_h * static_cast<size_t>(hd >> 4) + (d >> 4);
      kv_ksc_pool[off] = ksc_b;
      kv_vsc_pool[off] = vsc_b;
    }
  }
}

__global__ __launch_bounds__(256)
void k_loopd_fb_store_kv_fp8(
    const float* __restrict__ k_rot, const float* __restrict__ v_in,
    uint8_t* __restrict__ kv_k_pool, uint8_t* __restrict__ kv_v_pool,
    float* __restrict__ kv_ks_pool, float* __restrict__ kv_vs_pool,
    size_t kv_seq_stride, size_t layer_off, size_t kv_sc_seq_stride, size_t sc_layer_off,
    int32_t slot_id, int32_t pos, int32_t Hkv, int32_t hd) {
  const int h = static_cast<int>(blockIdx.x);
  if (h >= Hkv) return;
  const int d = threadIdx.x;
  const int wid = d >> 5, lane = d & 31;
  __shared__ float smem[8], smem_v[8];
  const float kv = (d < hd) ? k_rot[static_cast<size_t>(h) * hd + d] : 0.0f;
  const float vv = (d < hd) ? v_in[static_cast<size_t>(h) * hd + d]  : 0.0f;
  float ak = fabsf(kv), av = fabsf(vv);
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor_sync(0xFFFFFFFFu, ak, off));
    av = fmaxf(av, __shfl_xor_sync(0xFFFFFFFFu, av, off));
  }
  if (lane == 0) { smem[wid] = ak; smem_v[wid] = av; }
  __syncthreads();
  if (d == 0) {
    float mk = 0.0f, mv = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { mk = fmaxf(mk, smem[w]); mv = fmaxf(mv, smem_v[w]); }
    const float ks = fmaxf(mk * (1.0f / 448.0f), 1e-12f);
    const float vs = fmaxf(mv * (1.0f / 448.0f), 1e-12f);
    smem[0] = 1.0f / ks; smem_v[0] = 1.0f / vs;
    const size_t sc_off = static_cast<size_t>(slot_id) * kv_sc_seq_stride + sc_layer_off + static_cast<size_t>(pos) * Hkv + h;
    kv_ks_pool[sc_off] = ks;
    kv_vs_pool[sc_off] = vs;
  }
  __syncthreads();
  if (d < hd) {
    const size_t off = static_cast<size_t>(slot_id) * kv_seq_stride + layer_off +
                       (static_cast<size_t>(pos) * Hkv + h) * hd + d;
    kv_k_pool[off] = float_to_fp8_e4m3_dev(kv * smem[0]);
    kv_v_pool[off] = float_to_fp8_e4m3_dev(vv * smem_v[0]);
  }
}

__global__ __launch_bounds__(256)
void k_loopd_fb_store_kv_fp16(
    const float* __restrict__ k_rot, const float* __restrict__ v_in,
    __half* __restrict__ kv_k_pool, __half* __restrict__ kv_v_pool,
    size_t kv_seq_stride, size_t layer_off,
    int32_t slot_id, int32_t pos, int32_t Hkv, int32_t hd) {
  const int h = static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;
  if (h >= Hkv || d >= hd) return;
  const size_t off = static_cast<size_t>(slot_id) * kv_seq_stride + layer_off +
                     (static_cast<size_t>(pos) * Hkv + h) * hd + d;
  kv_k_pool[off] = __float2half_rn(k_rot[static_cast<size_t>(h) * hd + d]);
  kv_v_pool[off] = __float2half_rn(v_in[static_cast<size_t>(h) * hd + d]);
}

__global__ __launch_bounds__(256)
void k_loopd_fb_store_kv_f32(
    const float* __restrict__ k_rot, const float* __restrict__ v_in,
    float* __restrict__ kv_k_pool, float* __restrict__ kv_v_pool,
    size_t kv_seq_stride, size_t layer_off,
    int32_t slot_id, int32_t pos, int32_t Hkv, int32_t hd) {
  const int h = static_cast<int>(blockIdx.x);
  const int d = threadIdx.x;
  if (h >= Hkv || d >= hd) return;
  const size_t off = static_cast<size_t>(slot_id) * kv_seq_stride + layer_off +
                     (static_cast<size_t>(pos) * Hkv + h) * hd + d;
  kv_k_pool[off] = k_rot[static_cast<size_t>(h) * hd + d];
  kv_v_pool[off] = v_in[static_cast<size_t>(h) * hd + d];
}

// Fast top-1 + top-2 argmax & margin kernel for [M, vocab] FP32 logits (self-contained)
__global__ __launch_bounds__(256)
void k_loopd_logits_top2(
    const float* __restrict__ logits,  // [M, vocab]
    int32_t vocab, int32_t M,
    int32_t* __restrict__ out_top1,    // [M]
    int32_t* __restrict__ out_top2,    // [M]
    float*   __restrict__ out_margin) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float* row = logits + static_cast<size_t>(m) * vocab;

  float v1 = -1e30f, v2 = -1e30f;
  int32_t i1 = 0, i2 = 0;
  for (int i = tid; i < vocab; i += 256) {
    const float v = __ldg(row + i);
    if (v > v1) {
      v2 = v1; i2 = i1;
      v1 = v;  i1 = i;
    } else if (v > v2) {
      v2 = v;  i2 = i;
    }
  }
  __shared__ float   s_v1[8], s_v2[8];
  __shared__ int32_t s_i1[8], s_i2[8];
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, v1, off);
    const int   oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
    const float ov2 = __shfl_xor_sync(0xFFFFFFFFu, v2, off);
    const int   oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
    if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
      if (v1 > ov2 || (v1 == ov2 && i1 < oi2)) { v2 = v1; i2 = i1; }
      else { v2 = ov2; i2 = oi2; }
      v1 = ov1; i1 = oi1;
    } else if (oi1 != i1 && (ov1 > v2 || (ov1 == v2 && oi1 < i2))) {
      v2 = ov1; i2 = oi1;
    }
  }
  if (lane == 0) {
    s_v1[wid] = v1; s_i1[wid] = i1;
    s_v2[wid] = v2; s_i2[wid] = i2;
  }
  __syncthreads();
  if (tid == 0) {
    float bv1 = -1e30f, bv2 = -1e30f;
    int32_t bi1 = 0, bi2 = 0;
    for (int w = 0; w < 8; ++w) {
      const float c1 = s_v1[w]; const int32_t ci1 = s_i1[w];
      const float c2 = s_v2[w]; const int32_t ci2 = s_i2[w];
      if (c1 > bv1 || (c1 == bv1 && ci1 < bi1)) {
        if (bv1 > c2 || (bv1 == c2 && bi1 < ci2)) { bv2 = bv1; bi2 = bi1; }
        else { bv2 = c2; bi2 = ci2; }
        bv1 = c1; bi1 = ci1;
      } else if (ci1 != bi1 && (c1 > bv2 || (c1 == bv2 && ci1 < bi2))) {
        bv2 = c1; bi2 = ci1;
      }
    }
    if (out_top1)   out_top1[m]   = bi1;
    if (out_top2)   out_top2[m]   = bi2;
    if (out_margin) out_margin[m] = bv1 - bv2;
  }
}

// Extract exact top-K sparse teacher probabilities for strata_extract_loopd_teacher (K <= 64).
// Uses exact FP32 expf / sum_exp on GPU (teacher extraction tool only, never affects NeuTR forward).
__global__ __launch_bounds__(256)
void k_loopd_logits_topk_probs(
    const float* __restrict__ logits,  // [M, vocab]
    int32_t vocab, int32_t M, int32_t K,
    int32_t* __restrict__ out_ids,     // [M, K]
    float*   __restrict__ out_probs) { // [M, K]
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = threadIdx.x;
  const int wid = tid >> 5, lane = tid & 31;
  const float* row = logits + static_cast<size_t>(m) * vocab;

  __shared__ float   s_max[8];
  __shared__ float   s_sum[8];
  __shared__ float   s_bv[8];
  __shared__ int32_t s_bi[8];
  __shared__ int32_t s_sel_id[64];
  __shared__ float   s_sel_val[64];

  // Pass 1: exact max logit
  float lmax = -1e30f;
  for (int i = tid; i < vocab; i += 256) lmax = fmaxf(lmax, __ldg(row + i));
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
  if (lane == 0) s_max[wid] = lmax;
  __syncthreads();
  if (tid == 0) {
    float mm = -1e30f;
    for (int w = 0; w < 8; ++w) mm = fmaxf(mm, s_max[w]);
    s_max[0] = mm;
  }
  __syncthreads();
  const float row_max = s_max[0];

  // Pass 2: exact partition function sum_i exp(logit_i - row_max)
  float lsum = 0.0f;
  for (int i = tid; i < vocab; i += 256) lsum += expf(__ldg(row + i) - row_max);
  lsum = warp_reduce_sum(lsum);
  if (lane == 0) s_sum[wid] = lsum;
  __syncthreads();
  if (tid == 0) {
    float ss = 0.0f;
    for (int w = 0; w < 8; ++w) ss += s_sum[w];
    s_sum[0] = 1.0f / fmaxf(ss, 1e-20f);
  }
  __syncthreads();
  const float inv_Z = s_sum[0];

  // Pass 3: exact iterative top-K selection (K <= 64, fast on single row during extraction)
  const int k_lim = (K > 64) ? 64 : K;
  for (int kk = 0; kk < k_lim; ++kk) {
    float bv = -1e30f;
    int32_t bi = -1;
    for (int i = tid; i < vocab; i += 256) {
      bool taken = false;
      for (int p = 0; p < kk; ++p) {
        if (s_sel_id[p] == i) { taken = true; break; }
      }
      if (!taken) {
        const float v = __ldg(row + i);
        if (v > bv) { bv = v; bi = i; }
      }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
      const int   oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
      if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_bv[wid] = bv; s_bi[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
      float fv = -1e30f; int32_t fi = 0;
      for (int w = 0; w < 8; ++w) {
        if (s_bv[w] > fv || (s_bv[w] == fv && s_bi[w] >= 0 && s_bi[w] < fi)) {
          fv = s_bv[w]; fi = s_bi[w];
        }
      }
      s_sel_id[kk]  = fi;
      s_sel_val[kk] = expf(fv - row_max) * inv_Z;
    }
    __syncthreads();
  }
  if (tid < k_lim) {
    out_ids[static_cast<size_t>(m) * K + tid]   = s_sel_id[tid];
    out_probs[static_cast<size_t>(m) * K + tid] = s_sel_val[tid];
  }
}

// Vectorized 16B copy of GDN S for a single slot across linear layer range [lin_beg, lin_end).
// Works for BOTH Pass-0 (reads d_buf_idx[slot_id] & 1) and extra passes (d_buf_idx == nullptr).
__global__ void k_loopd_stash_restore_gdn_S(
    __nv_bfloat16* __restrict__ d_gdn_S,
    __nv_bfloat16* __restrict__ d_gdn_S_bak,
    const int32_t* __restrict__ d_buf_idx,
    __nv_bfloat16* __restrict__ d_snap_buf,  // [(lin_end - lin_beg), layer_elems]
    int32_t slot_id,
    size_t seq_stride,
    size_t layer_elems,
    int32_t lin_beg,
    int32_t lin_end,
    int32_t is_restore) {
  const int32_t rel = static_cast<int32_t>(blockIdx.y);
  const int32_t li  = lin_beg + rel;
  if (li >= lin_end) return;
  const int32_t cur_b = (d_buf_idx != nullptr && d_gdn_S_bak != nullptr) ? (d_buf_idx[slot_id] & 1) : 0;
  __nv_bfloat16* slot_layer =
      ((cur_b == 0) ? d_gdn_S : d_gdn_S_bak) + static_cast<size_t>(slot_id) * seq_stride +
      static_cast<size_t>(li) * layer_elems;
  __nv_bfloat16* snap_layer = d_snap_buf + static_cast<size_t>(rel) * layer_elems;
  const size_t n_vec = layer_elems >> 3;  // 8 bf16 = 16 bytes
  uint4*       dst = reinterpret_cast<uint4*>(is_restore ? slot_layer : snap_layer);
  const uint4* src = reinterpret_cast<const uint4*>(is_restore ? snap_layer : slot_layer);
  const size_t idx0   = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = idx0; i < n_vec; i += stride) dst[i] = src[i];
}

// -----------------------------------------------------------------------------
// LoopDLoraAdapter — Track-2 Runtime Container (0.00 MiB VRAM when unloaded!)
// -----------------------------------------------------------------------------

struct LoopDLoraAdapter {
  bool loaded = false;
  LdraHeader hdr{};
  std::string path;

  uint8_t* d_arena = nullptr;
  size_t   arena_bytes = 0;

  const __half* d_mask_emb = nullptr;      // [hidden] FP16
  const __half* d_mask_pos_off = nullptr;  // [max_mask_k, hidden] FP16

  // Optional Pass-1-to-Logits Coda Bridge
  const float*  d_bridge_norm = nullptr;   // [hc_count * hidden] FP32
  LdraProjPair  bridge_lora{};

  // Per-layer [0..n_layers) pointers (only [core_start..core_end) populated)
  std::vector<LdraLayerWeights> layers;

  // Tiny mask-only scratch (<0.5 MiB total, allocated ONLY when loaded!)
  float* d_mid_f32   = nullptr;  // [max_mask_k, max_rank]
  float* d_mask_krot = nullptr;  // [max_mask_k, Hkv * hd]
  float* d_mask_v    = nullptr;  // [max_mask_k, Hkv * hd]
  size_t scratch_bytes = 0;
  int32_t max_rank = 0;
  int32_t scratch_hkv_hd = 0;

  size_t total_vram_bytes() const { return arena_bytes + scratch_bytes; }

  void destroy() {
    if (d_arena)     { cudaFree(d_arena);     d_arena = nullptr; }
    if (d_mid_f32)   { cudaFree(d_mid_f32);   d_mid_f32 = nullptr; }
    if (d_mask_krot) { cudaFree(d_mask_krot); d_mask_krot = nullptr; }
    if (d_mask_v)    { cudaFree(d_mask_v);    d_mask_v = nullptr; }
    d_mask_emb = nullptr;
    d_mask_pos_off = nullptr;
    d_bridge_norm = nullptr;
    bridge_lora = LdraProjPair{};
    layers.clear();
    arena_bytes = 0;
    scratch_bytes = 0;
    max_rank = 0;
    scratch_hkv_hd = 0;
    loaded = false;
    path.clear();
  }

  ~LoopDLoraAdapter() { destroy(); }

  inline bool has_coda_bridge() const {
    return loaded && (d_bridge_norm != nullptr || bridge_lora.active());
  }

  inline const LdraLayerWeights* get_layer(int32_t il) const {
    if (!loaded || il < 0 || static_cast<size_t>(il) >= layers.size()) return nullptr;
    const auto& lw = layers[static_cast<size_t>(il)];
    return lw.any_active ? &lw : nullptr;
  }

  // Strictly applies FP16 rank-R LoRA ONLY to rows [row_off .. row_off + n_mask)!
  template <int XKind, int YKind>
  inline void apply_mask_lora(
      const LdraProjPair& lp,
      const void* x_base, void* y_base,
      int32_t row_off, int32_t n_mask, cudaStream_t stream) const {
    if (!loaded || !lp.active() || !x_base || !y_base || n_mask <= 0 || !d_mid_f32) return;
    if (n_mask > static_cast<int32_t>(hdr.max_mask_k) || lp.rank > max_rank) return;
    k_loopd_ldra_gemv_a_f16<XKind><<<dim3(static_cast<uint32_t>(lp.rank), static_cast<uint32_t>(n_mask)), 128, 0, stream>>>(
        lp.a, x_base, d_mid_f32, row_off, n_mask, lp.rank, lp.in_dim);
    k_loopd_ldra_gemv_b_f16<YKind><<<dim3(static_cast<uint32_t>((lp.out_dim + 255) / 256), static_cast<uint32_t>(n_mask)), 256, 0, stream>>>(
        lp.b, d_mid_f32, y_base, row_off, n_mask, lp.out_dim, lp.rank, hdr.lora_scale);
  }

  // Fail-closed loader for .ldra binary artifact.
  bool load(const char* ldra_path, int32_t n_layers, int32_t core_start, int32_t core_end,
            int32_t hidden, int32_t hc_count, int32_t Hkv, int32_t hd, cudaStream_t stream) {
    destroy();
    if (!ldra_path || !ldra_path[0]) return false;
    std::ifstream f(ldra_path, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: cannot open LDRA file %s\n", ldra_path);
      return false;
    }
    const std::streamsize fsz = f.tellg();
    if (fsz < static_cast<std::streamsize>(sizeof(LdraHeader))) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: LDRA file too small (%lld B)\n", static_cast<long long>(fsz));
      return false;
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(fsz));
    if (!f.read(reinterpret_cast<char*>(buf.data()), fsz)) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: failed reading LDRA file %s\n", ldra_path);
      return false;
    }
    memcpy(&hdr, buf.data(), sizeof(LdraHeader));
    if (memcmp(hdr.magic, "LDRA", 4) != 0 || hdr.version != kLdraVersion) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: bad LDRA magic/version (v=%u)\n", hdr.version);
      return false;
    }
    if (static_cast<int32_t>(hdr.core_start) != core_start ||
        static_cast<int32_t>(hdr.core_end) != core_end ||
        static_cast<int32_t>(hdr.hidden) != hidden ||
        static_cast<int32_t>(hdr.hc_count) != hc_count ||
        hdr.max_mask_k == 0 || hdr.max_mask_k > static_cast<uint32_t>(kLoopDMaxMaskK) ||
        hdr.n_tensors == 0 || !std::isfinite(hdr.lora_scale)) {
      fprintf(stderr,
              "[STRATA-LOOPD] ERROR: LDRA arch mismatch (core=[%u,%u) H=%u hc=%u max_k=%u vs [%d,%d) H=%d hc=%d)\n",
              hdr.core_start, hdr.core_end, hdr.hidden, hdr.hc_count, hdr.max_mask_k,
              core_start, core_end, hidden, hc_count);
      return false;
    }
    const size_t table_bytes = sizeof(LdraHeader) + static_cast<size_t>(hdr.n_tensors) * sizeof(LdraTensorDesc);
    if (table_bytes > buf.size()) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: truncated LDRA tensor table\n");
      return false;
    }

    // Validate all tensor descriptors + scan for NaN/Inf on host before GPU upload
    std::vector<LdraTensorDesc> descs(hdr.n_tensors);
    memcpy(descs.data(), buf.data() + sizeof(LdraHeader), hdr.n_tensors * sizeof(LdraTensorDesc));
    int32_t m_rank = static_cast<int32_t>(hdr.rank);
    for (uint32_t i = 0; i < hdr.n_tensors; ++i) {
      const auto& d = descs[i];
      if (d.kind >= LDRA_T_COUNT || d.rows == 0 || d.cols == 0) {
        fprintf(stderr, "[STRATA-LOOPD] ERROR: invalid tensor desc %u (kind=%u %ux%u)\n", i, d.kind, d.rows, d.cols);
        return false;
      }
      const size_t esz = (d.dtype == LDRA_DTYPE_F32) ? 4u : ((d.dtype == LDRA_DTYPE_F16) ? 2u : 0u);
      if (esz == 0) {
        fprintf(stderr, "[STRATA-LOOPD] ERROR: unsupported dtype %u in tensor %u\n", d.dtype, i);
        return false;
      }
      const uint64_t nbytes = static_cast<uint64_t>(d.rows) * static_cast<uint64_t>(d.cols) * esz;
      if (d.data_offset < table_bytes || d.data_offset > buf.size() || nbytes > buf.size() - d.data_offset) {
        fprintf(stderr, "[STRATA-LOOPD] ERROR: out-of-bounds tensor %u offset=%llu nbytes=%llu\n",
                i, static_cast<unsigned long long>(d.data_offset), static_cast<unsigned long long>(nbytes));
        return false;
      }
      if (d.dtype == LDRA_DTYPE_F32) {
        const float* fp = reinterpret_cast<const float*>(buf.data() + d.data_offset);
        const size_t ne = static_cast<size_t>(d.rows) * d.cols;
        for (size_t e = 0; e < ne; ++e) {
          if (!std::isfinite(fp[e])) {
            fprintf(stderr, "[STRATA-LOOPD] ERROR: NaN/Inf in FP32 LDRA tensor %u\n", i);
            return false;
          }
        }
      } else {
        const uint16_t* hp = reinterpret_cast<const uint16_t*>(buf.data() + d.data_offset);
        const size_t ne = static_cast<size_t>(d.rows) * d.cols;
        for (size_t e = 0; e < ne; ++e) {
          if ((hp[e] & 0x7C00u) == 0x7C00u) {
            fprintf(stderr, "[STRATA-LOOPD] ERROR: NaN/Inf in FP16 LDRA tensor %u\n", i);
            return false;
          }
        }
      }
    }

    if (cudaMalloc(&d_arena, buf.size()) != cudaSuccess) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: cudaMalloc(%.2f MiB) failed for LDRA\n", buf.size() / (1024.0 * 1024.0));
      destroy();
      return false;
    }
    if (cudaMemcpyAsync(d_arena, buf.data(), buf.size(), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
      destroy();
      return false;
    }
    arena_bytes = buf.size();

    layers.assign(static_cast<size_t>(n_layers), LdraLayerWeights{});
    auto bind_a = [&](LdraProjPair& p, const LdraTensorDesc& d, const uint8_t* ptr) {
      p.a = reinterpret_cast<const __half*>(ptr);
      p.rank = static_cast<int32_t>(d.rows);
      p.in_dim = static_cast<int32_t>(d.cols);
      m_rank = std::max<int32_t>(m_rank, p.rank);
    };
    auto bind_b = [&](LdraProjPair& p, const LdraTensorDesc& d, const uint8_t* ptr) {
      p.b = reinterpret_cast<const __half*>(ptr);
      p.out_dim = static_cast<int32_t>(d.rows);
      if (p.rank == 0) p.rank = static_cast<int32_t>(d.cols);
      m_rank = std::max<int32_t>(m_rank, static_cast<int32_t>(d.cols));
    };

    for (const auto& d : descs) {
      const uint8_t* ptr = d_arena + d.data_offset;
      if (d.kind == LDRA_T_MASK_EMB) {
        if (d.dtype != LDRA_DTYPE_F16 || static_cast<int32_t>(d.rows * d.cols) != hidden) { destroy(); return false; }
        d_mask_emb = reinterpret_cast<const __half*>(ptr);
      } else if (d.kind == LDRA_T_MASK_POS_OFF) {
        if (d.dtype != LDRA_DTYPE_F16 || static_cast<int32_t>(d.cols) != hidden) { destroy(); return false; }
        d_mask_pos_off = reinterpret_cast<const __half*>(ptr);
      } else if (d.kind == LDRA_T_BRIDGE_NORM) {
        if (d.dtype != LDRA_DTYPE_F32 || static_cast<int32_t>(d.rows * d.cols) != hc_count * hidden) { destroy(); return false; }
        d_bridge_norm = reinterpret_cast<const float*>(ptr);
      } else if (d.kind == LDRA_T_BRIDGE_A) {
        if (d.dtype != LDRA_DTYPE_F16) { destroy(); return false; }
        bind_a(bridge_lora, d, ptr);
      } else if (d.kind == LDRA_T_BRIDGE_B) {
        if (d.dtype != LDRA_DTYPE_F16) { destroy(); return false; }
        bind_b(bridge_lora, d, ptr);
      } else {
        if (d.dtype != LDRA_DTYPE_F16 || d.layer_id < core_start || d.layer_id >= core_end || d.layer_id >= n_layers) {
          destroy();
          return false;
        }
        auto& lw = layers[static_cast<size_t>(d.layer_id)];
        switch (static_cast<LdraTensorKind>(d.kind)) {
          case LDRA_T_Q_PROJ_A:   bind_a(lw.q_proj,   d, ptr); break;
          case LDRA_T_Q_PROJ_B:   bind_b(lw.q_proj,   d, ptr); break;
          case LDRA_T_O_PROJ_A:   bind_a(lw.o_proj,   d, ptr); break;
          case LDRA_T_O_PROJ_B:   bind_b(lw.o_proj,   d, ptr); break;
          case LDRA_T_GDN_IN_A:   bind_a(lw.gdn_in,   d, ptr); break;
          case LDRA_T_GDN_IN_B:   bind_b(lw.gdn_in,   d, ptr); break;
          case LDRA_T_GDN_OUT_A:  bind_a(lw.gdn_out,  d, ptr); break;
          case LDRA_T_GDN_OUT_B:  bind_b(lw.gdn_out,  d, ptr); break;
          case LDRA_T_FFN_GATE_A: bind_a(lw.ffn_gate, d, ptr); lw.any_shexp = true; break;
          case LDRA_T_FFN_GATE_B: bind_b(lw.ffn_gate, d, ptr); lw.any_shexp = true; break;
          case LDRA_T_FFN_UP_A:   bind_a(lw.ffn_up,   d, ptr); lw.any_shexp = true; break;
          case LDRA_T_FFN_UP_B:   bind_b(lw.ffn_up,   d, ptr); lw.any_shexp = true; break;
          case LDRA_T_FFN_DOWN_A: bind_a(lw.ffn_down, d, ptr); lw.any_shexp = true; break;
          case LDRA_T_FFN_DOWN_B: bind_b(lw.ffn_down, d, ptr); lw.any_shexp = true; break;
          default: break;
        }
        lw.any_active = true;
      }
    }
    if (d_mask_emb == nullptr) {
      fprintf(stderr, "[STRATA-LOOPD] ERROR: LDRA missing required LDRA_T_MASK_EMB\n");
      destroy();
      return false;
    }

    max_rank = std::max<int32_t>(64, m_rank);
    scratch_hkv_hd = std::max<int32_t>(1, Hkv * hd);
    const size_t b_mid  = static_cast<size_t>(hdr.max_mask_k) * static_cast<size_t>(max_rank) * sizeof(float);
    const size_t b_kv   = static_cast<size_t>(hdr.max_mask_k) * static_cast<size_t>(scratch_hkv_hd) * sizeof(float);
    if (cudaMalloc(&d_mid_f32, b_mid) != cudaSuccess ||
        cudaMalloc(&d_mask_krot, b_kv) != cudaSuccess ||
        cudaMalloc(&d_mask_v, b_kv) != cudaSuccess) {
      destroy();
      return false;
    }
    scratch_bytes = b_mid + 2 * b_kv;
    if (stream) cudaStreamSynchronize(stream);
    path = ldra_path;
    loaded = true;
    fprintf(stderr,
            "[STRATA-LOOPD] Loaded LDRA v%u (%s): %.2f MiB weights + %.2f MiB mask scratch | "
            "core=[%u..%u) rank=%u max_mask_k=%u scale=%.4f bridge=%d\n",
            hdr.version, ldra_path,
            arena_bytes / (1024.0 * 1024.0), scratch_bytes / (1024.0 * 1024.0),
            hdr.core_start, hdr.core_end, hdr.rank, hdr.max_mask_k, hdr.lora_scale,
            has_coda_bridge() ? 1 : 0);
    return true;
  }
};

// -----------------------------------------------------------------------------
// Cross-Depth Core Batching Context (Track 1 + Track 2 Unified L12..L27 Sweep)
// -----------------------------------------------------------------------------

enum LoopDStageKind : int32_t {
  LOOPD_STAGE_MAIN     = 0,  // Normal pipeline block updating live pass state
  LOOPD_STAGE_MASK     = 1,  // Track-2 <MASK> block: LDRA LoRAs ONLY here, strictly read-only GDN/QSA!
  LOOPD_STAGE_FALLBACK = 2,  // Track-1 1-token early-exit fallback: reads snap, writes ONLY isolated fb_snap!
};

struct LoopDCrossDepthStage {
  int32_t row_off    = 0;
  int32_t count      = 0;
  int32_t pass_idx   = 0;  // 0..T-1 (0=Pass 1, 1=Pass 2, 2=Pass 3)
  int32_t start_pos  = 0;
  int32_t stage_kind = LOOPD_STAGE_MAIN;

  const float* d_anchor  = nullptr;  // [count, hc_dim]
  const float* d_s_prev  = nullptr;  // [count, hc_dim]
  const float* d_s_first = nullptr;  // [count, hc_dim]

  // Fallback-only isolated buffers (non-null ONLY when stage_kind == LOOPD_STAGE_FALLBACK):
  //   src_gdn_conv / src_gdn_S: snapshot of Core linear layers [0..n_core_lin) at start_pos
  //   dst_gdn_conv / dst_gdn_S: isolated post-fallback Core linear state (zero live mutation!)
  //   dst_fb_krot  / dst_fb_v : [n_core_full, Hkv * hd] FP32 1-token KV for promotion!
  const float*         fb_src_gdn_conv = nullptr;
  const __nv_bfloat16* fb_src_gdn_S    = nullptr;
  float*               fb_dst_gdn_conv = nullptr;
  __nv_bfloat16*       fb_dst_gdn_S    = nullptr;
  float*               fb_dst_krot     = nullptr;
  float*               fb_dst_v        = nullptr;
  float*               fb_dst_qsa_qk   = nullptr;
};

struct LoopDCrossDepthCtx {
  int32_t target_T   = 2;
  int32_t slot_id    = 0;
  int32_t n_stages   = 0;
  int32_t total_M    = 0;
  LoopDCrossDepthStage stages[kLoopDMaxStages]{};

  // Device scalars uploaded before launch:
  //   d_stage_pos[s] = stages[s].start_pos, d_stage_slot[0] = slot_id
  const int32_t* d_stage_pos  = nullptr;
  const int32_t* d_stage_slot = nullptr;

  // Optional Track-2 LDRA adapter (ONLY applied to stages with stage_kind == LOOPD_STAGE_MASK!)
  const LoopDLoraAdapter* ldra = nullptr;

  // Optional 1-token fallback scratch (reuse or pipeline-owned [Hkv*hd] FP32)
  float* d_fb_tmp_krot = nullptr;
  float* d_fb_tmp_v    = nullptr;

  // Optional exact-FP32 override (forces allow_batch_f16in = false inside cross-depth sweep)
  bool force_exact_f32 = false;
};

// -----------------------------------------------------------------------------
// Inline Cross-Depth Helpers (called ONLY when cd_ctx != nullptr inside L12..L27!)
// -----------------------------------------------------------------------------

// 1. Pre-layer WorkspaceEntry (il == cs) & CrossPassMixer (has_mixer(il)) per stage
static inline void loopd_cd_pre_layer(
    const LoopDCrossDepthCtx& ctx,
    const LoopPackRuntime& lp,
    int32_t il, float rms_eps,
    float* d_res_hc,
    cublasHandle_t cublas, cudaStream_t stream) {
  const bool is_cs = (il == lp.core_start);
  const bool is_mx = lp.has_mixer(il);
  if (!is_cs && !is_mx) return;
  const size_t hc_dim = static_cast<size_t>(lp.hc_dim);

  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0 || st.pass_idx <= 0 || st.stage_kind == LOOPD_STAGE_MASK) continue;
    float* res_slice = d_res_hc + static_cast<size_t>(st.row_off) * hc_dim;
    const auto& pp = lp.horizons[ctx.target_T - 2].extra_pass[st.pass_idx - 1];
    const bool small_m = (st.count <= kLoopSmallMMax || cublas == nullptr);

    if (is_cs) {
      k_loop_entry_norm_cat<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          st.d_anchor, st.d_s_prev, lp.entry_norm_a, lp.entry_norm_s, lp.d_s_hat,
          small_m ? lp.d_cat_f32 : nullptr,
          small_m ? nullptr : lp.d_cat_bf16,
          lp.hidden_size, lp.hc_count, rms_eps,
          lp.norm_direct_mult ? 1 : 0, lp.s_hat_mul_ref_rms ? 1 : 0);
      if (small_m) {
        lp.run_lowrank_bf16<0, 0, false>(
            lp.entry_a, lp.entry_b, lp.d_cat_f32, lp.d_delta,
            st.count, 2 * lp.hc_dim, lp.hc_dim, lp.entry_rank, cublas, stream);
      } else {
        lp.run_lowrank_bf16<2, 0, false>(
            lp.entry_a, lp.entry_b, lp.d_cat_bf16, lp.d_delta,
            st.count, 2 * lp.hc_dim, lp.hc_dim, lp.entry_rank, cublas, stream);
      }
      k_loop_entry_combine<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          st.d_anchor, lp.d_s_hat, lp.d_delta, pp.entry_gs_tanh, pp.entry_gm_eff,
          res_slice, lp.hidden_size, lp.hc_count, rms_eps, lp.delta_rms_match ? 1 : 0);
    }
    if (is_mx) {
      const auto& ms = lp.mixers[static_cast<size_t>(il)];
      k_loop_mixer_norm<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          st.d_s_prev, ms.norm,
          small_m ? lp.d_cat_f32 : nullptr,
          small_m ? nullptr : lp.d_cat_bf16,
          lp.hidden_size, lp.hc_count, rms_eps, lp.norm_direct_mult ? 1 : 0);
      if (small_m) {
        lp.run_lowrank_bf16<0, 0, false>(
            ms.mix_a, ms.mix_b, lp.d_cat_f32, lp.d_delta,
            st.count, lp.hc_dim, lp.hc_dim, ms.rank, cublas, stream);
      } else {
        lp.run_lowrank_bf16<2, 0, false>(
            ms.mix_a, ms.mix_b, lp.d_cat_bf16, lp.d_delta,
            st.count, lp.hc_dim, lp.hc_dim, ms.rank, cublas, stream);
      }
      k_loop_mixer_combine<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          res_slice, nullptr, lp.d_delta,
          pp.mixer_one_plus_dkappa[static_cast<size_t>(il)],
          pp.mixer_gamma_eff[static_cast<size_t>(il)],
          res_slice, lp.hidden_size, lp.hc_count, rms_eps, lp.delta_rms_match ? 1 : 0);
    }
  }
}

// 2. Per-stage NTLP v1 + Mask-Only LDRA LoRAs on GDN input projections
static inline void loopd_cd_apply_gdn_in_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t conv_dim, int32_t Hv, int32_t dv,
    const float* d_mixed, float* qkv_dst, float* d_z, float* beta_dst, float* alpha_dst,
    cublasHandle_t cublas, cudaStream_t stream) {
  const size_t z_dim = static_cast<size_t>(Hv) * dv;
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->gdn_in.active()) {
          ctx.ldra->apply_mask_lora<0, 0>(lw->gdn_in, d_mixed, qkv_dst, st.row_off, st.count, stream);
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll) continue;
    const float* xm = d_mixed   + static_cast<size_t>(st.row_off) * H;
    float*       yq = qkv_dst   + static_cast<size_t>(st.row_off) * conv_dim;
    float*       yz = d_z       + static_cast<size_t>(st.row_off) * z_dim;
    float*       yb = beta_dst  + static_cast<size_t>(st.row_off) * Hv;
    float*       ya = alpha_dst + static_cast<size_t>(st.row_off) * Hv;
    const auto& grp = ll->groups[LG_GDN_IN];
    if (grp.active()) {
      lp.apply_lora_group_stage1<0>(grp, xm, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_SSM_QKV,   yq, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_SSM_GATE,  yz, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_SSM_BETA,  yb, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_SSM_ALPHA, ya, st.count, cublas, stream);
    } else {
      lp.apply_lora<0, 0>(ll, LP_SSM_QKV,   xm, yq, st.count, cublas, stream);
      lp.apply_lora<0, 0>(ll, LP_SSM_GATE,  xm, yz, st.count, cublas, stream);
      lp.apply_lora<0, 0>(ll, LP_SSM_BETA,  xm, yb, st.count, cublas, stream);
      lp.apply_lora<0, 0>(ll, LP_SSM_ALPHA, xm, ya, st.count, cublas, stream);
    }
  }
}

// 3. Per-stage NTLP v1 + Mask-Only LDRA LoRAs on GDN output projection (ssm_out)
static inline void loopd_cd_apply_gdn_out_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t gdn_out_dim,
    const void* gdn_x, bool x_is_f16, void* d_block_out, bool y_is_f16,
    cublasHandle_t cublas, cudaStream_t stream) {
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->gdn_out.active()) {
          if (x_is_f16) {
            if (y_is_f16) ctx.ldra->apply_mask_lora<1, 1>(lw->gdn_out, gdn_x, d_block_out, st.row_off, st.count, stream);
            else          ctx.ldra->apply_mask_lora<1, 0>(lw->gdn_out, gdn_x, d_block_out, st.row_off, st.count, stream);
          } else {
            if (y_is_f16) ctx.ldra->apply_mask_lora<0, 1>(lw->gdn_out, gdn_x, d_block_out, st.row_off, st.count, stream);
            else          ctx.ldra->apply_mask_lora<0, 0>(lw->gdn_out, gdn_x, d_block_out, st.row_off, st.count, stream);
          }
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll || !ll->has(LP_SSM_OUT)) continue;
    const void* xs = x_is_f16
        ? static_cast<const void*>(static_cast<const __half*>(gdn_x) + static_cast<size_t>(st.row_off) * gdn_out_dim)
        : static_cast<const void*>(static_cast<const float*>(gdn_x)  + static_cast<size_t>(st.row_off) * gdn_out_dim);
    void* ys = y_is_f16
        ? static_cast<void*>(static_cast<__half*>(d_block_out) + static_cast<size_t>(st.row_off) * H)
        : static_cast<void*>(static_cast<float*>(d_block_out)  + static_cast<size_t>(st.row_off) * H);
    if (x_is_f16) {
      if (y_is_f16) lp.apply_lora<1, 1>(ll, LP_SSM_OUT, xs, ys, st.count, cublas, stream);
      else          lp.apply_lora<1, 0>(ll, LP_SSM_OUT, xs, ys, st.count, cublas, stream);
    } else {
      if (y_is_f16) lp.apply_lora<0, 1>(ll, LP_SSM_OUT, xs, ys, st.count, cublas, stream);
      else          lp.apply_lora<0, 0>(ll, LP_SSM_OUT, xs, ys, st.count, cublas, stream);
    }
  }
}

// 4. Per-stage NTLP v1 + Mask-Only LDRA LoRAs on Attention Q/K/V projections
static inline void loopd_cd_apply_attn_in_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t Hq, int32_t Hkv, int32_t hd,
    const float* d_mixed, float* d_attn_qfull, float* d_attn_k, float* d_attn_v,
    cublasHandle_t cublas, cudaStream_t stream) {
  const size_t q_dim  = static_cast<size_t>(Hq) * 2 * hd;
  const size_t kv_dim = static_cast<size_t>(Hkv) * hd;
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->q_proj.active()) {
          ctx.ldra->apply_mask_lora<0, 0>(lw->q_proj, d_mixed, d_attn_qfull, st.row_off, st.count, stream);
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll) continue;
    const float* xm = d_mixed      + static_cast<size_t>(st.row_off) * H;
    float*       yq = d_attn_qfull + static_cast<size_t>(st.row_off) * q_dim;
    float*       yk = d_attn_k     + static_cast<size_t>(st.row_off) * kv_dim;
    float*       yv = d_attn_v     + static_cast<size_t>(st.row_off) * kv_dim;
    const auto& grp = ll->groups[LG_ATTN_IN];
    if (grp.active()) {
      lp.apply_lora_group_stage1<0>(grp, xm, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_ATTN_Q, yq, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_ATTN_K, yk, st.count, cublas, stream);
      lp.apply_lora_group_stage2_proj<0, true>(ll, grp, LP_ATTN_V, yv, st.count, cublas, stream);
    } else {
      lp.apply_lora<0, 0>(ll, LP_ATTN_Q, xm, yq, st.count, cublas, stream);
      lp.apply_lora<0, 0>(ll, LP_ATTN_K, xm, yk, st.count, cublas, stream);
      lp.apply_lora<0, 0>(ll, LP_ATTN_V, xm, yv, st.count, cublas, stream);
    }
  }
}

// 5. Per-stage NTLP v1 + Mask-Only LDRA LoRAs on Attention output projection (attn_o)
static inline void loopd_cd_apply_attn_out_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t ctx_dim,
    const void* ao_x, bool x_is_f16, void* d_block_out, bool y_is_f16,
    cublasHandle_t cublas, cudaStream_t stream) {
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->o_proj.active()) {
          if (x_is_f16) {
            if (y_is_f16) ctx.ldra->apply_mask_lora<1, 1>(lw->o_proj, ao_x, d_block_out, st.row_off, st.count, stream);
            else          ctx.ldra->apply_mask_lora<1, 0>(lw->o_proj, ao_x, d_block_out, st.row_off, st.count, stream);
          } else {
            if (y_is_f16) ctx.ldra->apply_mask_lora<0, 1>(lw->o_proj, ao_x, d_block_out, st.row_off, st.count, stream);
            else          ctx.ldra->apply_mask_lora<0, 0>(lw->o_proj, ao_x, d_block_out, st.row_off, st.count, stream);
          }
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll || !ll->has(LP_ATTN_O)) continue;
    const void* xs = x_is_f16
        ? static_cast<const void*>(static_cast<const __half*>(ao_x) + static_cast<size_t>(st.row_off) * ctx_dim)
        : static_cast<const void*>(static_cast<const float*>(ao_x)  + static_cast<size_t>(st.row_off) * ctx_dim);
    void* ys = y_is_f16
        ? static_cast<void*>(static_cast<__half*>(d_block_out) + static_cast<size_t>(st.row_off) * H)
        : static_cast<void*>(static_cast<float*>(d_block_out)  + static_cast<size_t>(st.row_off) * H);
    if (x_is_f16) {
      if (y_is_f16) lp.apply_lora<1, 1>(ll, LP_ATTN_O, xs, ys, st.count, cublas, stream);
      else          lp.apply_lora<1, 0>(ll, LP_ATTN_O, xs, ys, st.count, cublas, stream);
    } else {
      if (y_is_f16) lp.apply_lora<0, 1>(ll, LP_ATTN_O, xs, ys, st.count, cublas, stream);
      else          lp.apply_lora<0, 0>(ll, LP_ATTN_O, xs, ys, st.count, cublas, stream);
    }
  }
}

// 6. Per-stage NTLP v1 LoRAs on MoE Router (ffn_gate_inp)
static inline void loopd_cd_apply_router_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t n_experts,
    const float* d_mixed, float* d_router_logits,
    cublasHandle_t cublas, cudaStream_t stream) {
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0 || st.pass_idx <= 0 || st.stage_kind == LOOPD_STAGE_MASK) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll || !ll->has(LP_FFN_GATE_INP)) continue;
    lp.apply_lora<0, 0>(ll, LP_FFN_GATE_INP,
                        d_mixed + static_cast<size_t>(st.row_off) * H,
                        d_router_logits + static_cast<size_t>(st.row_off) * n_experts,
                        st.count, cublas, stream);
  }
}

// 7. Per-stage NTLP v1 + Mask-Only LDRA LoRAs on Shared Expert gate+up & down
static inline void loopd_cd_apply_shexp_gu_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t shexp_inter,
    const float* d_mixed, float* d_shexp_g, float* d_shexp_u,
    cublasHandle_t cublas, cudaStream_t stream) {
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->any_shexp) {
          if (lw->ffn_gate.active()) ctx.ldra->apply_mask_lora<0, 0>(lw->ffn_gate, d_mixed, d_shexp_g, st.row_off, st.count, stream);
          if (lw->ffn_up.active())   ctx.ldra->apply_mask_lora<0, 0>(lw->ffn_up,   d_mixed, d_shexp_u, st.row_off, st.count, stream);
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll || !ll->any_shexp) continue;
    lp.apply_lora_pair_shexp<0, 0>(
        ll,
        d_mixed   + static_cast<size_t>(st.row_off) * H,
        d_shexp_g + static_cast<size_t>(st.row_off) * shexp_inter,
        d_shexp_u + static_cast<size_t>(st.row_off) * shexp_inter,
        st.count, cublas, stream, false);
  }
}

static inline void loopd_cd_apply_shexp_down_loras(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    int32_t il, int32_t H, int32_t shexp_inter,
    const float* d_shexp_g, float* d_shexp_out,
    cublasHandle_t cublas, cudaStream_t stream) {
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    if (st.stage_kind == LOOPD_STAGE_MASK) {
      if (ctx.ldra != nullptr && ctx.ldra->loaded) {
        const auto* lw = ctx.ldra->get_layer(il);
        if (lw && lw->ffn_down.active()) {
          ctx.ldra->apply_mask_lora<0, 0>(lw->ffn_down, d_shexp_g, d_shexp_out, st.row_off, st.count, stream);
        }
      }
      continue;
    }
    if (st.pass_idx <= 0) continue;
    const LoopLayerLoras* ll = lp.get_layer_loras(ctx.target_T, st.pass_idx, il);
    if (!ll || !ll->has(LP_FFN_DOWN_SHEXP)) continue;
    lp.apply_lora<0, 0>(
        ll, LP_FFN_DOWN_SHEXP,
        d_shexp_g   + static_cast<size_t>(st.row_off) * shexp_inter,
        d_shexp_out + static_cast<size_t>(st.row_off) * H,
        st.count, cublas, stream, false);
  }
}

// 8. Post-Core (il == ce - 1) optional LoopCD-Hidden + Aitken on final-pass stage
static inline void loopd_cd_post_core(
    const LoopDCrossDepthCtx& ctx, const LoopPackRuntime& lp,
    float rms_eps, float* d_res_hc,
    const float* d_b_loop_cd_omega, cudaStream_t stream) {
  if (ctx.target_T < 2) return;
  const size_t hc_dim = static_cast<size_t>(lp.hc_dim);
  static const bool aitken_en = []() {
    const char* ev = getenv("STRATA_LOOP_AITKEN");
    return (ev && atoi(ev) != 0);
  }();
  static const float aitken_max = []() {
    const char* ev = getenv("STRATA_LOOP_AITKEN_MAX");
    return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.45f;
  }();
  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0 || st.stage_kind != LOOPD_STAGE_MAIN || st.pass_idx != ctx.target_T - 1) continue;
    float* res_slice = d_res_hc + static_cast<size_t>(st.row_off) * hc_dim;
    const float* ref_buf = (lp.loop_cd_ref_prev || ctx.target_T == 2) ? st.d_s_prev : st.d_s_first;
    if (ref_buf && d_b_loop_cd_omega && ctx.d_stage_slot) {
      k_loop_cd_hidden_per_stream<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          res_slice, nullptr, ref_buf,
          nullptr, d_b_loop_cd_omega, ctx.d_stage_slot, nullptr, st.count,
          lp.hidden_size, lp.hc_count, rms_eps);
    }
    if (aitken_en && ctx.target_T >= 3 && st.d_s_first && st.d_s_prev) {
      k_loop_aitken_extrap_per_stream<<<dim3(static_cast<uint32_t>(lp.hc_count), static_cast<uint32_t>(st.count)), 256, 0, stream>>>(
          res_slice, nullptr, st.d_s_first, st.d_s_prev, lp.hidden_size, lp.hc_count, rms_eps, aitken_max);
    }
  }
}

// 9. Per-pass state view passed into cross-depth GDN & Attention state runners
struct LoopDPassStateView {
  // GDN state for this pass (p == 0: Pass-0 live pool; p >= 1: loop_batch_state[p - 1])
  float*         d_gdn_conv     = nullptr;
  __nv_bfloat16* d_gdn_S        = nullptr;
  __nv_bfloat16* d_gdn_S_bak    = nullptr;
  const int32_t* d_gdn_S_buf_idx = nullptr;
  size_t         gdn_conv_seq_stride = 0;
  size_t         gdn_S_seq_stride    = 0;
  size_t         gdn_layer_idx       = 0;

  // KV + QSA state for this pass
  int32_t  kv_mode = 0;  // 0=NVFP4, 1=FP8, 2=FP16, 3=F32
  uint8_t* d_kv_k_f8   = nullptr;
  uint8_t* d_kv_v_f8   = nullptr;
  uint8_t* d_kv_ksc_f4 = nullptr;
  uint8_t* d_kv_vsc_f4 = nullptr;
  float*   d_kv_ks_f8  = nullptr;
  float*   d_kv_vs_f8  = nullptr;
  __half*  d_kv_k_h    = nullptr;
  __half*  d_kv_v_h    = nullptr;
  float*   d_kv_k_f32  = nullptr;
  float*   d_kv_v_f32  = nullptr;
  size_t   kv_seq_stride     = 0;
  size_t   kv_layer_off      = 0;
  size_t   kv_bsc_seq_stride = 0;
  size_t   kv_bsc_layer_off  = 0;
  size_t   kv_sc_seq_stride  = 0;
  size_t   kv_sc_layer_off   = 0;
  __half*  d_qsa_raw_k       = nullptr;
  __half*  d_qsa_blk_k       = nullptr;
  int32_t  pass_qsa_n_full   = 0;
  int32_t  qsa_layer_idx     = 0;
};

// 10. Per-stage Cross-Depth GDN conv1d + SiLU + L2-norm + Recurrence
//     - LOOPD_STAGE_MAIN    : updates pass p's live GDN conv & S (100% bit-exact BF16 step round!)
//     - LOOPD_STAGE_MASK    : strictly READ-ONLY Pass-0 GDN conv & S (0 bytes mutated!)
//     - LOOPD_STAGE_FALLBACK: reads isolated fb_src_gdn_{conv,S}, writes ONLY fb_dst_gdn_{conv,S}!
static inline void loopd_cd_run_gdn_state(
    const LoopDCrossDepthCtx& ctx,
    const LoopDPassStateView* pass_views,  // [target_T]
    int32_t core_lin_rel,
    const float* qkv_dst, float* qkva_dst,
    const float* beta_dst, const float* alpha_dst,
    const float* ssm_conv1d, const float* ssm_dt, const float* ssm_a,
    float* d_gdn_raw,
    int32_t conv_dim, int32_t conv_k, int32_t Hk, int32_t Hv, int32_t dk, int32_t dv,
    float rms_eps, int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    cudaStream_t stream) {
  const size_t conv_layer_elems = static_cast<size_t>(conv_dim) * (conv_k - 1);
  const size_t S_layer_elems    = static_cast<size_t>(Hv) * dk * dv;

  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    const int32_t p = (st.stage_kind == LOOPD_STAGE_MASK) ? 0 : st.pass_idx;
    const auto& pv = pass_views[p];

    if (st.stage_kind == LOOPD_STAGE_MASK) {
      // Track 2: Strictly read-only Pass-0 GDN state!
      k_loopd_gdn_mask_conv_readonly<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
          qkv_dst, ssm_conv1d, pv.d_gdn_conv, pv.gdn_conv_seq_stride,
          pv.gdn_layer_idx * conv_layer_elems, qkva_dst,
          ctx.slot_id, st.row_off, st.count, conv_dim, conv_k, is_neutr, tbl, d_ex, d_tl);
      k_gdn_l2_norm_batch<<<dim3(2 * Hk, st.count), 128, 0, stream>>>(
          qkva_dst + static_cast<size_t>(st.row_off) * conv_dim,
          conv_dim, Hk, dk, rms_eps, is_neutr, tbl, d_ex, d_tl, nullptr);
      k_loopd_gdn_mask_recurrence_readonly<<<dim3(Hv, 2), 256, 0, stream>>>(
          qkva_dst, beta_dst, alpha_dst, ssm_dt, ssm_a,
          pv.d_gdn_S, pv.d_gdn_S_bak, pv.d_gdn_S_buf_idx,
          pv.gdn_S_seq_stride, pv.gdn_layer_idx * S_layer_elems,
          d_gdn_raw, ctx.slot_id, st.row_off, st.count, conv_dim, Hk, Hv,
          is_neutr, tbl, d_ex, d_tl, nullptr, nullptr);
    } else if (st.stage_kind == LOOPD_STAGE_FALLBACK) {
      // Track 1: 1-token isolated Early-Exit Fallback (zero live mutation!)
      const float*         src_c = st.fb_src_gdn_conv + static_cast<size_t>(core_lin_rel) * conv_layer_elems;
      float*               dst_c = st.fb_dst_gdn_conv + static_cast<size_t>(core_lin_rel) * conv_layer_elems;
      const __nv_bfloat16* src_s = st.fb_src_gdn_S    + static_cast<size_t>(core_lin_rel) * S_layer_elems;
      __nv_bfloat16*       dst_s = st.fb_dst_gdn_S    + static_cast<size_t>(core_lin_rel) * S_layer_elems;
      k_loopd_fb_gdn_conv_single<<<(conv_dim + 255) / 256, 256, 0, stream>>>(
          qkv_dst, ssm_conv1d, src_c, dst_c, qkva_dst,
          st.row_off, conv_dim, conv_k, is_neutr, tbl, d_ex, d_tl);
      k_gdn_l2_norm_batch<<<dim3(2 * Hk, 1), 128, 0, stream>>>(
          qkva_dst + static_cast<size_t>(st.row_off) * conv_dim,
          conv_dim, Hk, dk, rms_eps, is_neutr, tbl, d_ex, d_tl, nullptr);
      k_loopd_gdn_mask_recurrence_readonly<<<dim3(Hv, 2), 256, 0, stream>>>(
          qkva_dst, beta_dst, alpha_dst, ssm_dt, ssm_a,
          nullptr, nullptr, nullptr, 0, 0,
          d_gdn_raw, ctx.slot_id, st.row_off, 1, conv_dim, Hk, Hv,
          is_neutr, tbl, d_ex, d_tl, src_s, dst_s);
    } else {
      // Main pipeline stage: exact in-place update on Pass p's live GDN state!
      const float* qkv_s   = qkv_dst   + static_cast<size_t>(st.row_off) * conv_dim;
      float*       qkva_s  = qkva_dst  + static_cast<size_t>(st.row_off) * conv_dim;
      const float* beta_s  = beta_dst  + static_cast<size_t>(st.row_off) * Hv;
      const float* alpha_s = alpha_dst + static_cast<size_t>(st.row_off) * Hv;
      float*       raw_s   = d_gdn_raw + static_cast<size_t>(st.row_off) * (Hv * dv);
      if (conv_k == 4) {
        k_gdn_conv_silu_batch_seqs_k4<<<dim3((conv_dim + 255) / 256, 1), 256, 0, stream>>>(
            qkv_s, ssm_conv1d, pv.d_gdn_conv, pv.gdn_conv_seq_stride,
            pv.gdn_layer_idx * conv_layer_elems, qkva_s, ctx.d_stage_slot,
            conv_dim, 1, is_neutr, tbl, d_ex, d_tl, st.count, nullptr, nullptr, 0, nullptr);
      } else {
        k_gdn_conv_silu_batch_seqs<<<dim3((conv_dim + 255) / 256, 1), 256, 0, stream>>>(
            qkv_s, ssm_conv1d, pv.d_gdn_conv, pv.gdn_conv_seq_stride,
            pv.gdn_layer_idx * conv_layer_elems, qkva_s, ctx.d_stage_slot,
            conv_dim, conv_k, 1, is_neutr, tbl, d_ex, d_tl, st.count, nullptr, nullptr);
      }
      k_gdn_l2_norm_batch<<<dim3(2 * Hk, st.count), 128, 0, stream>>>(
          qkva_s, conv_dim, Hk, dk, rms_eps, is_neutr, tbl, d_ex, d_tl, nullptr);
      if (dk == 128 && dv == 128) {
        k_gdn_recurrence_batch_seqs_v4_s2<<<dim3(Hv, 2, 1), 256, 0, stream>>>(
            qkva_s, beta_s, alpha_s, ssm_dt, ssm_a,
            pv.d_gdn_S, pv.gdn_S_seq_stride, pv.gdn_layer_idx * S_layer_elems,
            raw_s, ctx.d_stage_slot, conv_dim, Hk, Hv, 1, is_neutr, tbl, d_ex, d_tl,
            st.count, pv.d_gdn_S_bak, nullptr, pv.d_gdn_S_buf_idx, /*ping_pong_write=*/false);
      } else {
        k_gdn_recurrence_batch_seqs<<<dim3(Hv, dv / 32, 1), 128, 0, stream>>>(
            qkva_s, beta_s, alpha_s, ssm_dt, ssm_a,
            pv.d_gdn_S, pv.gdn_S_seq_stride, pv.gdn_layer_idx * S_layer_elems,
            raw_s, ctx.d_stage_slot, conv_dim, Hk, Hv, dk, dv, 1, is_neutr, tbl, d_ex, d_tl,
            st.count, pv.d_gdn_S_bak, nullptr, pv.d_gdn_S_buf_idx, false);
      }
    }
  }
}

// 11. Per-stage Cross-Depth QSA + QK-Norm/RoPE + KV Store + GQA Attention
//     - LOOPD_STAGE_MAIN    : updates pass p's live QSA & KV cache + exact GQA decode
//     - LOOPD_STAGE_MASK    : ZERO KV/QSA writes; causal to Pass-0 prefix KV + bidirectional within mask block!
//     - LOOPD_STAGE_FALLBACK: ZERO KV/QSA writes; causal to Pass-p prefix KV + self; saves 1-tok K/V for promotion!
static inline void loopd_cd_run_attn_state(
    const LoopDCrossDepthCtx& ctx,
    const LoopDPassStateView* pass_views,  // [target_T]
    int32_t core_full_rel,
    bool use_qsa, int32_t max_context, int32_t qsa_rotary_dim,
    const float* d_qsa_qk, const float* qsa_q_norm, const float* qsa_k_norm,
    __half* d_qsa_qrot, uint16_t* d_qsa_scores_u, int32_t* d_qsa_sel_blks, int32_t* d_qsa_n_sel,
    const float* d_attn_qfull, const float* d_attn_k, const float* d_attn_v,
    const float* attn_q_norm, const float* attn_k_norm,
    float* d_attn_qrot, float* d_attn_ctx, __half* d_fp16_x, bool want_attn_ctx_h,
    bool need_q_attn, Q8_1Mat q_attn_u,
    float* d_splitk_ml, float* d_splitk_o,
    int32_t Hq, int32_t Hkv, int32_t hd, int32_t rotary_dim, float rope_theta, float rms_eps,
    float yarn_factor, float orig_max_pos, const float* d_b_yarn_factor, const int32_t* d_b_rope_delta,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    cudaStream_t stream) {
  const int32_t max_blks = max_context >> 2;
  const size_t q_dim  = static_cast<size_t>(Hq) * 2 * hd;
  const size_t qr_dim = static_cast<size_t>(Hq) * hd;
  const size_t kv_dim = static_cast<size_t>(Hkv) * hd;

  auto slice_q8 = [&](int32_t row_off) -> Q8_1Mat {
    if (!need_q_attn || !q_attn_u.q) return Q8_1Mat{};
    const size_t c = static_cast<size_t>(q_attn_u.cols);
    return Q8_1Mat{
        q_attn_u.q + static_cast<size_t>(row_off) * c,
        q_attn_u.q_lo ? (q_attn_u.q_lo + static_cast<size_t>(row_off) * c) : nullptr,
        q_attn_u.ds32 + static_cast<size_t>(row_off) * (c >> 5),
        q_attn_u.cols};
  };

  for (int32_t s = 0; s < ctx.n_stages; ++s) {
    const auto& st = ctx.stages[s];
    if (st.count <= 0) continue;
    const int32_t p = (st.stage_kind == LOOPD_STAGE_MASK) ? 0 : st.pass_idx;
    const auto& pv = pass_views[p];
    const Q8_1Mat q_sl = slice_q8(st.row_off);

    if (st.stage_kind == LOOPD_STAGE_MASK || st.stage_kind == LOOPD_STAGE_FALLBACK) {
      // Read-only QK-Norm/RoPE + causal-to-prefix + bidirectional-within-block attention (0 KV/QSA writes!)
      if (st.stage_kind == LOOPD_STAGE_FALLBACK && use_qsa && d_qsa_qk && st.fb_dst_qsa_qk) {
        CUDA_CHECK(cudaMemcpyAsync(
            st.fb_dst_qsa_qk + static_cast<size_t>(core_full_rel) * 640,
            d_qsa_qk + static_cast<size_t>(st.row_off) * 640,
            640 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      float* mk_buf = (st.stage_kind == LOOPD_STAGE_MASK)
          ? ctx.ldra->d_mask_krot
          : (st.fb_dst_krot ? (st.fb_dst_krot + static_cast<size_t>(core_full_rel) * kv_dim) : ctx.d_fb_tmp_krot);
      float* mv_buf = (st.stage_kind == LOOPD_STAGE_MASK)
          ? ctx.ldra->d_mask_v
          : (st.fb_dst_v    ? (st.fb_dst_v    + static_cast<size_t>(core_full_rel) * kv_dim) : ctx.d_fb_tmp_v);
      k_loopd_qsa_mask_qk_rope_readonly<<<dim3(Hq + Hkv, st.count), 256, 0, stream>>>(
          d_attn_qfull, d_attn_k, d_attn_v, attn_q_norm, attn_k_norm,
          d_attn_qrot, mk_buf, mv_buf,
          st.row_off, st.count, st.start_pos, ctx.slot_id,
          Hq, Hkv, hd, rotary_dim, rope_theta, rms_eps,
          is_neutr, tbl, d_ex, d_tl, yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      auto launch_ro_attn = [&](auto mode_tag) {
        constexpr int KM = decltype(mode_tag)::value;
        k_loopd_qsa_mask_attn_readonly<KM><<<dim3(Hq, st.count), 256, 0, stream>>>(
            d_attn_qrot, d_attn_qfull,
            pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ksc_f4, pv.d_kv_vsc_f4, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
            pv.d_kv_k_h, pv.d_kv_v_h, pv.d_kv_k_f32, pv.d_kv_v_f32,
            pv.kv_seq_stride, pv.kv_layer_off, pv.kv_bsc_seq_stride, pv.kv_bsc_layer_off,
            pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
            mk_buf, mv_buf, d_attn_ctx, want_attn_ctx_h ? d_fp16_x : nullptr, q_sl,
            ctx.slot_id, st.row_off, st.count, st.start_pos, Hq, Hkv, hd,
            is_neutr, tbl, d_ex, d_tl);
      };
      if      (pv.kv_mode == 0) launch_ro_attn(std::integral_constant<int, 0>{});
      else if (pv.kv_mode == 1) launch_ro_attn(std::integral_constant<int, 1>{});
      else if (pv.kv_mode == 2) launch_ro_attn(std::integral_constant<int, 2>{});
      else                      launch_ro_attn(std::integral_constant<int, 3>{});
      continue;
    }

    // Main pipeline stage: exact QSA + QK-Norm/RoPE/KV-store + GQA Split-K on Pass p!
    const int32_t* pos_p = ctx.d_stage_pos + s;
    const float* qf_s  = d_attn_qfull + static_cast<size_t>(st.row_off) * q_dim;
    const float* k_s   = d_attn_k     + static_cast<size_t>(st.row_off) * kv_dim;
    const float* v_s   = d_attn_v     + static_cast<size_t>(st.row_off) * kv_dim;
    float*       qr_s  = d_attn_qrot  + static_cast<size_t>(st.row_off) * qr_dim;
    float*       ctx_s = d_attn_ctx   + static_cast<size_t>(st.row_off) * qr_dim;
    __half*      ch_s  = (want_attn_ctx_h && d_fp16_x) ? (d_fp16_x + static_cast<size_t>(st.row_off) * qr_dim) : nullptr;
    const bool stage_qsa = (use_qsa && pv.d_qsa_raw_k != nullptr && pv.d_qsa_blk_k != nullptr && pv.kv_mode <= 2);

    if (stage_qsa) {
      k_qsa_prep_q_rawk_batch_seqs_fp16<<<dim3(5, st.count), 128, 0, stream>>>(
          d_qsa_qk + static_cast<size_t>(st.row_off) * 640, qsa_q_norm,
          d_qsa_qrot + static_cast<size_t>(st.row_off) * 4 * 128,
          pv.d_qsa_raw_k, pv.pass_qsa_n_full, pv.qsa_layer_idx,
          pos_p, ctx.d_stage_slot, st.count, nullptr, nullptr,
          qsa_rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, nullptr);
      k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(3, 1), 128, 0, stream>>>(
          pv.d_qsa_raw_k, qsa_k_norm, pv.d_qsa_blk_k, pv.pass_qsa_n_full, pv.qsa_layer_idx, max_blks,
          pos_p, ctx.d_stage_slot, st.count, nullptr,
          qsa_rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta);
      const int32_t n_sp_b = (st.count <= 16) ? 32 : 16;
      k_qsa_score_decode_splitk_batch_seqs_fp16<<<dim3(n_sp_b, st.count), 256, 0, stream>>>(
          d_qsa_qrot + static_cast<size_t>(st.row_off) * 4 * 128,
          pv.d_qsa_blk_k, d_qsa_scores_u, pv.pass_qsa_n_full, pv.qsa_layer_idx, max_blks,
          pos_p, ctx.d_stage_slot, st.count, nullptr, nullptr, nullptr);
      k_qsa_topk_from_u16_batch_seqs_fp16<<<dim3(st.count, 1), 256, kQsaTopkSmemBytes, stream>>>(
          d_qsa_scores_u,
          d_qsa_sel_blks + static_cast<size_t>(st.row_off) * kQsaTopkBlks,
          d_qsa_n_sel + st.row_off,
          pos_p, ctx.d_stage_slot, st.count, nullptr, nullptr, max_blks,
          nullptr, nullptr, nullptr, 0, 0);
    }

    const int32_t ns = (d_splitk_ml && max_context > 8192 && st.count <= 16)
        ? (stage_qsa ? ((st.count >= 6) ? 1 : ((st.count >= 2) ? 2 : 4)) : kStrataSplitK)
        : 1;
    const int32_t* sel_s  = stage_qsa ? (d_qsa_sel_blks + static_cast<size_t>(st.row_off) * kQsaTopkBlks) : nullptr;
    const int32_t* nsel_s = stage_qsa ? (d_qsa_n_sel + st.row_off) : nullptr;

    if (pv.kv_mode == 0) {
      k_attn_qk_norm_rope_store_batch_seqs_nvfp4<<<dim3(Hq + Hkv, st.count), 256, 0, stream>>>(
          qf_s, k_s, v_s, attn_q_norm, attn_k_norm, qr_s,
          pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ksc_f4, pv.d_kv_vsc_f4, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
          pv.kv_seq_stride, pv.kv_layer_off, pv.kv_bsc_seq_stride, pv.kv_bsc_layer_off,
          pv.kv_sc_seq_stride, pv.kv_sc_layer_off, pos_p, ctx.d_stage_slot,
          Hq, Hkv, hd, rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          st.count, 0, nullptr, nullptr, yarn_factor, nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, 0, nullptr);
      if (stage_qsa) {
        k_attn_gqa_splitk_stage1_nvfp4<true, true, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ksc_f4, pv.d_kv_vsc_f4, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
            pv.kv_seq_stride, pv.kv_layer_off, pv.kv_bsc_seq_stride, pv.kv_bsc_layer_off, pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, sel_s, nsel_s, kQsaTopkBlks,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      } else {
        k_attn_gqa_splitk_stage1_nvfp4<true, false, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ksc_f4, pv.d_kv_vsc_f4, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
            pv.kv_seq_stride, pv.kv_layer_off, pv.kv_bsc_seq_stride, pv.kv_bsc_layer_off, pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, nullptr, nullptr, 0,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      }
    } else if (pv.kv_mode == 1) {
      k_attn_qk_norm_rope_store_batch_seqs_fp8<<<dim3(Hq + Hkv, st.count), 256, 0, stream>>>(
          qf_s, k_s, v_s, attn_q_norm, attn_k_norm, qr_s,
          pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
          pv.kv_seq_stride, pv.kv_layer_off, pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
          pos_p, ctx.d_stage_slot, Hq, Hkv, hd, rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          st.count, 0, nullptr, nullptr, yarn_factor, nullptr, nullptr, nullptr, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, 0, nullptr);
      if (stage_qsa) {
        k_attn_gqa_splitk_stage1_fp8<true, true, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
            pv.kv_seq_stride, pv.kv_layer_off, pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, sel_s, nsel_s, kQsaTopkBlks,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      } else {
        k_attn_gqa_splitk_stage1_fp8<true, false, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_f8, pv.d_kv_v_f8, pv.d_kv_ks_f8, pv.d_kv_vs_f8,
            pv.kv_seq_stride, pv.kv_layer_off, pv.kv_sc_seq_stride, pv.kv_sc_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, nullptr, nullptr, 0,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      }
    } else if (pv.kv_mode == 2) {
      k_attn_qk_norm_rope_store_batch_seqs_fp16<<<dim3(Hq + Hkv, st.count), 256, 0, stream>>>(
          qf_s, k_s, v_s, attn_q_norm, attn_k_norm, qr_s,
          pv.d_kv_k_h, pv.d_kv_v_h, pv.kv_seq_stride, pv.kv_layer_off, pos_p, ctx.d_stage_slot,
          Hq, Hkv, hd, rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          st.count, 0, nullptr, nullptr, yarn_factor, orig_max_pos, d_b_yarn_factor, d_b_rope_delta, 0, nullptr);
      if (stage_qsa) {
        k_attn_gqa_splitk_stage1<__half, true, true, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_h, pv.d_kv_v_h, pv.kv_seq_stride, pv.kv_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, sel_s, nsel_s, kQsaTopkBlks,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      } else {
        k_attn_gqa_splitk_stage1<__half, true, false, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
            qr_s, qf_s, pv.d_kv_k_h, pv.d_kv_v_h, pv.kv_seq_stride, pv.kv_layer_off,
            pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
            d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, nullptr, nullptr, 0,
            nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
      }
    } else {
      k_attn_qk_norm_rope_store_batch_seqs<<<dim3(Hq + Hkv, st.count), 256, 0, stream>>>(
          qf_s, k_s, v_s, attn_q_norm, attn_k_norm, qr_s,
          pv.d_kv_k_f32, pv.d_kv_v_f32, pv.kv_seq_stride, pv.kv_layer_off, pos_p, ctx.d_stage_slot,
          Hq, Hkv, hd, rotary_dim, rope_theta, rms_eps, is_neutr, tbl, d_ex, d_tl,
          st.count, 0, nullptr, nullptr, d_b_rope_delta);
      k_attn_gqa_splitk_stage1<float, true, false, false><<<dim3(Hq, st.count, ns), 256, 0, stream>>>(
          qr_s, qf_s, pv.d_kv_k_f32, pv.d_kv_v_f32, pv.kv_seq_stride, pv.kv_layer_off,
          pos_p, ctx.d_stage_slot, Hq, Hkv, hd, ns, st.count, 0, is_neutr, tbl,
          d_splitk_ml, d_splitk_o, ctx_s, q_sl, d_ex, d_tl, nullptr, nullptr, 0,
          nullptr, nullptr, (ns == 1) ? ch_s : nullptr, nullptr, nullptr);
    }

    if (ns > 1) {
      k_attn_gqa_splitk_merge<true><<<dim3(Hq, st.count), 256, 0, stream>>>(
          qf_s, d_splitk_ml, d_splitk_o, pos_p, Hq, hd, ns, st.count, 0,
          is_neutr, tbl, ctx_s, q_sl, d_ex, d_tl, nullptr, nullptr, ch_s, nullptr);
    }
  }
}

#endif  // defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)

}  // namespace strata

#endif  // STRATA_LOOPD_CORE_H

// =============================================================================
// Phase 2: Full Pipeline Engine + Parity Verifier + Teacher Extractor
// Included right after strata_loop_self_spec.cuh with STRATA_LOOPD_PIPELINE_IMPL
// =============================================================================

#if defined(STRATA_LOOPD_PIPELINE_IMPL) && !defined(STRATA_LOOPD_IMPL_H)
#define STRATA_LOOPD_IMPL_H

#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)

namespace strata {

struct LoopDPass0Snap {
  int32_t pos0 = 0;
  size_t  hist_len = 0;
  float*         d_ple_conv = nullptr;   // [ple_seq_stride]
  float*         d_gdn_conv = nullptr;   // [lin_coda_first * gdn_conv_layer_elems]
  __nv_bfloat16* d_gdn_S    = nullptr;   // [lin_coda_first * gdn_S_layer_elems]
  __half*        d_qsa_raw  = nullptr;   // [full_coda_first * 16 * 128]
  __half*        d_qsa_blk  = nullptr;   // [full_coda_first * kLoopDQsaBlkSave * 128]
};

struct LoopDExtraSnap {
  int32_t pos0 = 0;
  float*         d_gdn_conv = nullptr;   // [n_core_lin * gdn_conv_layer_elems]
  __nv_bfloat16* d_gdn_S    = nullptr;   // [n_core_lin * gdn_S_layer_elems]
  __half*        d_qsa_raw  = nullptr;   // [n_core_full * 16 * 128]
  __half*        d_qsa_blk  = nullptr;   // [n_core_full * kLoopDQsaBlkSave * 128]
};

struct LoopDCodaSnap {
  int32_t pos0 = 0;
  float*         d_gdn_conv = nullptr;   // [n_coda_lin * gdn_conv_layer_elems]
  __nv_bfloat16* d_gdn_S    = nullptr;   // [n_coda_lin * gdn_S_layer_elems]
  __half*        d_qsa_raw  = nullptr;   // [n_coda_full * 16 * 128]
  __half*        d_qsa_blk  = nullptr;   // [n_coda_full * kLoopDQsaBlkSave * 128]
};

// Isolated 1-token Early-Exit Fallback Branch state (ZERO live mutation until promoted!)
struct LoopDFallbackSnap {
  bool    valid = false;
  int32_t tok   = -1;
  int32_t pos0  = 0;
  float*  d_anchor  = nullptr;  // [hc_dim]
  float*  d_s_prev  = nullptr;  // [hc_dim]
  float*  d_s_first = nullptr;  // [hc_dim]
  // Post-fallback Core L12..27 state for Pass 0..T-2 (at pos0 + 1)
  float*         d_core_gdn_conv[kLoopDMaxT]{};  // [n_core_lin * gdn_conv_layer_elems]
  __nv_bfloat16* d_core_gdn_S[kLoopDMaxT]{};     // [n_core_lin * gdn_S_layer_elems]
  float*         d_core_krot[kLoopDMaxT]{};      // [n_core_full * Hkv * hd]
  float*         d_core_v[kLoopDMaxT]{};         // [n_core_full * Hkv * hd]
  float*         d_core_qsa_qk[kLoopDMaxT]{};    // [n_core_full * 640] (when QSA enabled)
};

struct LoopDBlockMeta {
  int32_t ring = 0;
  int32_t pos0 = 0;
  int32_t len  = 0;
  int32_t toks[kLoopDMaxK]{};
  int32_t p1_pred[kLoopDMaxK]{};
  int32_t p1_alt[kLoopDMaxK]{};
  float   p1_margin[kLoopDMaxK]{};
  bool    fb_active = false;
  int32_t fb_tok    = -1;
};

struct StrataLoopDPipeline {
  bool inited = false;
  Qwen38Engine* owner = nullptr;

  int32_t n_linear = 0, n_full = 0, qsa_n_full = 0;
  int32_t lin_core_first = 0, n_core_lin = 0, lin_coda_first = 0, n_coda_lin = 0;
  int32_t full_core_first = 0, n_core_full = 0, full_coda_first = 0, n_coda_full = 0;
  int32_t max_blks = 0;
  size_t  hc_dim = 0;
  size_t  ple_seq_stride = 0;
  size_t  gdn_conv_layer_elems = 0;
  size_t  gdn_S_layer_elems = 0;
  size_t  kv_1tok_f32_elems = 0;
  size_t  total_vram_bytes = 0;

  // Per-ring stage hidden activations [kLoopDMaxT]
  float* d_ring_anchor[kLoopDMaxT]{};   // [kLoopDMaxK, hc_dim]
  float* d_ring_s_prev[kLoopDMaxT]{};   // [kLoopDMaxK, hc_dim]
  float* d_ring_s_first[kLoopDMaxT]{};  // [kLoopDMaxK, hc_dim]

  // Snapshot rings for 100% bit-exact rollback & fallback promotion
  LoopDPass0Snap    snap_p0[kLoopDMaxT]{};
  LoopDExtraSnap    snap_ep[kLoopDMaxT - 1][kLoopDMaxT]{};
  LoopDCodaSnap     snap_coda{};
  LoopDCodaSnap     snap_coda_ee{};
  LoopDFallbackSnap fb_ring[kLoopDMaxT]{};

  // Device scalars + output buffers
  int32_t* d_stage_pos  = nullptr;  // [kLoopDMaxStages]
  int32_t* d_stage_slot = nullptr;  // [1]
  int32_t* d_top1       = nullptr;  // [kLoopDMaxK + 2]
  int32_t* d_top2       = nullptr;  // [kLoopDMaxK + 2]
  float*   d_margin     = nullptr;  // [kLoopDMaxK + 2]
  float*   d_fb_tmp_k   = nullptr;  // [Hkv * hd]
  float*   d_fb_tmp_v   = nullptr;  // [Hkv * hd]
  float*   d_mask_h_l27 = nullptr;  // [(kLoopDMaxMaskK + 1) * hc_dim]

  // Telemetry stats (reported when STRATA_LOOPD_STATS=1)
  int64_t stat_ticks = 0;
  int64_t stat_committed = 0;
  int64_t stat_full_accepts = 0;
  int64_t stat_seam_hits = 0;
  int64_t stat_fb_hits = 0;
  int64_t stat_replays = 0;
  int64_t stat_ldra_drafts = 0;

  void cleanup() {
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    for (int r = 0; r < kLoopDMaxT; ++r) {
      df(d_ring_anchor[r]); df(d_ring_s_prev[r]); df(d_ring_s_first[r]);
      df(snap_p0[r].d_ple_conv); df(snap_p0[r].d_gdn_conv); df(snap_p0[r].d_gdn_S);
      df(snap_p0[r].d_qsa_raw);  df(snap_p0[r].d_qsa_blk);
      for (int ep = 0; ep < kLoopDMaxT - 1; ++ep) {
        df(snap_ep[ep][r].d_gdn_conv); df(snap_ep[ep][r].d_gdn_S);
        df(snap_ep[ep][r].d_qsa_raw);  df(snap_ep[ep][r].d_qsa_blk);
      }
      df(fb_ring[r].d_anchor); df(fb_ring[r].d_s_prev); df(fb_ring[r].d_s_first);
      for (int p = 0; p < kLoopDMaxT; ++p) {
        df(fb_ring[r].d_core_gdn_conv[p]); df(fb_ring[r].d_core_gdn_S[p]);
        df(fb_ring[r].d_core_krot[p]);     df(fb_ring[r].d_core_v[p]);
        df(fb_ring[r].d_core_qsa_qk[p]);
      }
    }
    auto df_coda = [&](LoopDCodaSnap& c) {
      df(c.d_gdn_conv); df(c.d_gdn_S); df(c.d_qsa_raw); df(c.d_qsa_blk);
    };
    df_coda(snap_coda);
    df_coda(snap_coda_ee);
    df(d_stage_pos); df(d_stage_slot);
    df(d_top1); df(d_top2); df(d_margin);
    df(d_fb_tmp_k); df(d_fb_tmp_v); df(d_mask_h_l27);
    total_vram_bytes = 0;
    inited = false;
    owner = nullptr;
  }

  ~StrataLoopDPipeline() { cleanup(); }

  bool ensure_init(Qwen38Engine* eng) {
    if (inited && owner == eng) return true;
    cleanup();
    if (!eng || !eng->loop_pack.loaded || !eng->cfg.use_cuda) return false;
    owner = eng;
    const auto& cfg = eng->cfg;
    n_linear   = cfg.n_linear;
    n_full     = cfg.n_full;
    qsa_n_full = (eng->qsa_enabled && eng->qsa_loaded) ? eng->qsa_n_full : 0;
    max_blks   = cfg.max_context >> 2;
    hc_dim     = static_cast<size_t>(cfg.hc_count) * cfg.hidden;
    ple_seq_stride = (cfg.ple_layer_id >= 0)
        ? (hc_dim * static_cast<size_t>(cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size) : 0;
    const int conv_dim = 2 * cfg.gdn_key_heads * cfg.gdn_key_dim + cfg.gdn_value_heads * cfg.gdn_value_dim;
    gdn_conv_layer_elems = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    gdn_S_layer_elems    = static_cast<size_t>(cfg.gdn_value_heads) * cfg.gdn_key_dim * cfg.gdn_value_dim;
    kv_1tok_f32_elems    = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;

    lin_core_first  = eng->loop_core_lin_first;
    n_core_lin      = eng->loop_n_core_lin;
    lin_coda_first  = lin_core_first + n_core_lin;
    n_coda_lin      = n_linear - lin_coda_first;
    full_core_first = eng->loop_core_full_first;
    n_core_full     = eng->loop_n_core_full;
    full_coda_first = full_core_first + n_core_full;
    n_coda_full     = n_full - full_coda_first;

    size_t vram = 0;
    auto alloc = [&](auto*& p, size_t n_elems) -> bool {
      if (n_elems == 0) { p = nullptr; return true; }
      const size_t nb = n_elems * sizeof(*p);
      if (cudaMalloc(&p, nb) != cudaSuccess) return false;
      vram += nb;
      return true;
    };

    const int32_t n_rings = std::min<int32_t>(kLoopDMaxT, std::max<int32_t>(2, eng->loop_pack.max_passes));
    for (int r = 0; r < n_rings; ++r) {
      if (!alloc(d_ring_anchor[r],  static_cast<size_t>(kLoopDMaxK) * hc_dim) ||
          !alloc(d_ring_s_prev[r],  static_cast<size_t>(kLoopDMaxK) * hc_dim) ||
          !alloc(d_ring_s_first[r], static_cast<size_t>(kLoopDMaxK) * hc_dim)) { cleanup(); return false; }

      if (!alloc(snap_p0[r].d_ple_conv, ple_seq_stride) ||
          !alloc(snap_p0[r].d_gdn_conv, static_cast<size_t>(lin_coda_first) * gdn_conv_layer_elems) ||
          !alloc(snap_p0[r].d_gdn_S,    static_cast<size_t>(lin_coda_first) * gdn_S_layer_elems) ||
          !alloc(snap_p0[r].d_qsa_raw,  static_cast<size_t>(qsa_n_full > 0 ? full_coda_first : 0) * 16 * 128) ||
          !alloc(snap_p0[r].d_qsa_blk,  static_cast<size_t>(qsa_n_full > 0 ? full_coda_first : 0) * kLoopDQsaBlkSave * 128)) {
        cleanup(); return false;
      }

      for (int ep = 0; ep < n_rings - 1; ++ep) {
        if (!alloc(snap_ep[ep][r].d_gdn_conv, static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems) ||
            !alloc(snap_ep[ep][r].d_gdn_S,    static_cast<size_t>(n_core_lin) * gdn_S_layer_elems) ||
            !alloc(snap_ep[ep][r].d_qsa_raw,  static_cast<size_t>(qsa_n_full > 0 ? n_core_full : 0) * 16 * 128) ||
            !alloc(snap_ep[ep][r].d_qsa_blk,  static_cast<size_t>(qsa_n_full > 0 ? n_core_full : 0) * kLoopDQsaBlkSave * 128)) {
          cleanup(); return false;
        }
      }

      // Fallback ring buffers (for zero-stall Early-Exit Fallback Branch promotion)
      auto& fb = fb_ring[r];
      if (!alloc(fb.d_anchor, hc_dim) || !alloc(fb.d_s_prev, hc_dim) || !alloc(fb.d_s_first, hc_dim)) {
        cleanup(); return false;
      }
      for (int p = 0; p < n_rings - 1; ++p) {
        if (!alloc(fb.d_core_gdn_conv[p], static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems) ||
            !alloc(fb.d_core_gdn_S[p],    static_cast<size_t>(n_core_lin) * gdn_S_layer_elems) ||
            !alloc(fb.d_core_krot[p],     static_cast<size_t>(n_core_full) * kv_1tok_f32_elems) ||
            !alloc(fb.d_core_v[p],        static_cast<size_t>(n_core_full) * kv_1tok_f32_elems) ||
            !alloc(fb.d_core_qsa_qk[p],   static_cast<size_t>(qsa_n_full > 0 ? n_core_full : 0) * 640)) {
          cleanup(); return false;
        }
      }
    }

    auto alloc_coda = [&](LoopDCodaSnap& c) -> bool {
      return alloc(c.d_gdn_conv, static_cast<size_t>(n_coda_lin) * gdn_conv_layer_elems) &&
             alloc(c.d_gdn_S,    static_cast<size_t>(n_coda_lin) * gdn_S_layer_elems) &&
             alloc(c.d_qsa_raw,  static_cast<size_t>(qsa_n_full > 0 ? n_coda_full : 0) * 16 * 128) &&
             alloc(c.d_qsa_blk,  static_cast<size_t>(qsa_n_full > 0 ? n_coda_full : 0) * kLoopDQsaBlkSave * 128);
    };
    if (!alloc_coda(snap_coda) || !alloc_coda(snap_coda_ee)) { cleanup(); return false; }

    if (!alloc(d_stage_pos,  kLoopDMaxStages) ||
        !alloc(d_stage_slot, 1) ||
        !alloc(d_top1,       kLoopDMaxK + 2) ||
        !alloc(d_top2,       kLoopDMaxK + 2) ||
        !alloc(d_margin,     kLoopDMaxK + 2) ||
        !alloc(d_fb_tmp_k,   kv_1tok_f32_elems) ||
        !alloc(d_fb_tmp_v,   kv_1tok_f32_elems) ||
        !alloc(d_mask_h_l27, static_cast<size_t>(kLoopDMaxMaskK + 1) * hc_dim)) {
      cleanup(); return false;
    }

    total_vram_bytes = vram;
    inited = true;
    fprintf(stderr,
            "[STRATA-LOOPD] Initialized Track-1 Cross-Depth Pipeline (lazy alloc %.1f MiB, rings=%d, core_lin=%d, core_full=%d)\n",
            total_vram_bytes / (1024.0 * 1024.0), n_rings, n_core_lin, n_core_full);
    return true;
  }

  // ---- Exact Stash / Restore Helpers (100% Ping-Pong & QSA Safe!) ----

  void stash_or_restore_qsa_range(
      __half* d_b_raw, __half* d_b_blk, int32_t pass_qsa_n_full,
      int32_t slot_id, int32_t pos0, int32_t f_beg, int32_t f_end,
      __half* snap_raw, __half* snap_blk, bool is_restore, cudaStream_t st) const {
    if (qsa_n_full <= 0 || !d_b_raw || !d_b_blk || !snap_raw || !snap_blk || f_beg >= f_end) return;
    const int32_t b0 = pos0 >> 2;
    const int32_t b_cnt = std::min<int32_t>(kLoopDQsaBlkSave, std::max<int32_t>(0, max_blks - b0));
    const size_t raw_b = 16u * 128u * sizeof(__half);
    const size_t blk_b = static_cast<size_t>(b_cnt) * 128u * sizeof(__half);
    for (int32_t fi = f_beg; fi < f_end; ++fi) {
      const int32_t rel = fi - f_beg;
      __half* live_raw = d_b_raw + (static_cast<size_t>(slot_id) * pass_qsa_n_full + fi) * 16 * 128;
      __half* buf_raw  = snap_raw + static_cast<size_t>(rel) * 16 * 128;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_raw : buf_raw,
                                 is_restore ? buf_raw  : live_raw, raw_b, cudaMemcpyDeviceToDevice, st));
      if (b_cnt > 0) {
        __half* live_blk = d_b_blk + ((static_cast<size_t>(slot_id) * pass_qsa_n_full + fi) * max_blks + b0) * 128;
        __half* buf_blk  = snap_blk + static_cast<size_t>(rel) * kLoopDQsaBlkSave * 128;
        CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_blk : buf_blk,
                                   is_restore ? buf_blk  : live_blk, blk_b, cudaMemcpyDeviceToDevice, st));
      }
    }
  }

  void stash_or_restore_pass0(
      Qwen38Engine* eng, int32_t slot_id, int32_t ring, int32_t pos0,
      bool prelude_only, bool is_restore, cudaStream_t st) {
    auto& sn = snap_p0[ring];
    if (!is_restore) {
      sn.pos0 = pos0;
      sn.hist_len = eng->slot_tok_hists[static_cast<size_t>(slot_id)].size();
    } else {
      pos0 = sn.pos0;
    }
    const int32_t lin_hi  = prelude_only ? lin_core_first  : lin_coda_first;
    const int32_t full_hi = prelude_only ? full_core_first : full_coda_first;

    if (ple_seq_stride > 0 && eng->d_b_ple_conv && sn.d_ple_conv) {
      float* live_ple = eng->d_b_ple_conv + static_cast<size_t>(slot_id) * ple_seq_stride;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_ple : sn.d_ple_conv,
                                 is_restore ? sn.d_ple_conv : live_ple,
                                 ple_seq_stride * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
    if (lin_hi > 0) {
      const size_t conv_seq = static_cast<size_t>(n_linear) * gdn_conv_layer_elems;
      const size_t S_seq    = static_cast<size_t>(n_linear) * gdn_S_layer_elems;
      float* live_conv = eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * conv_seq;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_conv : sn.d_gdn_conv,
                                 is_restore ? sn.d_gdn_conv : live_conv,
                                 static_cast<size_t>(lin_hi) * gdn_conv_layer_elems * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st));
      k_loopd_stash_restore_gdn_S<<<dim3(64, static_cast<uint32_t>(lin_hi)), 256, 0, st>>>(
          eng->d_b_gdn_S, eng->d_b_gdn_S_bak, eng->d_b_gdn_S_buf_idx, sn.d_gdn_S,
          slot_id, S_seq, gdn_S_layer_elems, 0, lin_hi, is_restore ? 1 : 0);
    }
    if (full_hi > 0 && qsa_n_full > 0) {
      stash_or_restore_qsa_range(eng->d_b_qsa_raw_k, eng->d_b_qsa_blk_k, qsa_n_full,
                                 slot_id, pos0, 0, full_hi, sn.d_qsa_raw, sn.d_qsa_blk, is_restore, st);
    }
  }

  void stash_or_restore_extra(
      Qwen38Engine* eng, int32_t slot_id, int32_t ep, int32_t ring, int32_t pos0,
      bool is_restore, cudaStream_t st) {
    if (ep < 0 || ep >= kLoopDMaxT - 1) return;
    const auto& lb = eng->loop_batch_state[ep];
    if (!lb.ready) return;
    auto& sn = snap_ep[ep][ring];
    if (!is_restore) sn.pos0 = pos0;
    else pos0 = sn.pos0;
    if (n_core_lin > 0) {
      const size_t conv_seq = static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems;
      const size_t S_seq    = static_cast<size_t>(n_core_lin) * gdn_S_layer_elems;
      float* live_conv = lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * conv_seq;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_conv : sn.d_gdn_conv,
                                 is_restore ? sn.d_gdn_conv : live_conv,
                                 static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st));
      k_loopd_stash_restore_gdn_S<<<dim3(64, static_cast<uint32_t>(n_core_lin)), 256, 0, st>>>(
          lb.d_b_gdn_S, nullptr, nullptr, sn.d_gdn_S,
          slot_id, S_seq, gdn_S_layer_elems, 0, n_core_lin, is_restore ? 1 : 0);
    }
    if (n_core_full > 0 && qsa_n_full > 0) {
      stash_or_restore_qsa_range(lb.d_b_qsa_raw_k, lb.d_b_qsa_blk_k, n_core_full,
                                 slot_id, pos0, 0, n_core_full, sn.d_qsa_raw, sn.d_qsa_blk, is_restore, st);
    }
  }

  void stash_or_restore_coda(
      Qwen38Engine* eng, int32_t slot_id, LoopDCodaSnap& sn, int32_t pos0,
      bool is_restore, cudaStream_t st) {
    if (!is_restore) sn.pos0 = pos0;
    else pos0 = sn.pos0;
    if (n_coda_lin > 0) {
      const size_t conv_seq = static_cast<size_t>(n_linear) * gdn_conv_layer_elems;
      const size_t S_seq    = static_cast<size_t>(n_linear) * gdn_S_layer_elems;
      float* live_conv = eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * conv_seq +
                         static_cast<size_t>(lin_coda_first) * gdn_conv_layer_elems;
      CUDA_CHECK(cudaMemcpyAsync(is_restore ? live_conv : sn.d_gdn_conv,
                                 is_restore ? sn.d_gdn_conv : live_conv,
                                 static_cast<size_t>(n_coda_lin) * gdn_conv_layer_elems * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st));
      k_loopd_stash_restore_gdn_S<<<dim3(64, static_cast<uint32_t>(n_coda_lin)), 256, 0, st>>>(
          eng->d_b_gdn_S, eng->d_b_gdn_S_bak, eng->d_b_gdn_S_buf_idx, sn.d_gdn_S,
          slot_id, S_seq, gdn_S_layer_elems, lin_coda_first, n_linear, is_restore ? 1 : 0);
    }
    if (n_coda_full > 0 && qsa_n_full > 0) {
      stash_or_restore_qsa_range(eng->d_b_qsa_raw_k, eng->d_b_qsa_blk_k, qsa_n_full,
                                 slot_id, pos0, full_coda_first, n_full, sn.d_qsa_raw, sn.d_qsa_blk, is_restore, st);
    }
  }

  // Promote isolated 1-token Early-Exit Fallback state -> live Pass-0..T-2 state (ZERO Pass-1..T-1 Core recompute!)
  void promote_fallback_state(
      Qwen38Engine* eng, int32_t slot_id, int32_t ring, int32_t target_T, cudaStream_t st) {
    const auto& fb = fb_ring[ring];
    const int32_t pos = fb.pos0;
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;

    // 1. Restore Prelude L0..cs-1 to snap_p0[ring] (pos0) and run exact 1-token Prelude for fb.tok!
    //    Guarantees 100.000% bit-exact Prelude PLE + GDN + QSA + full-attention KV across all 4 KV formats!
    stash_or_restore_pass0(eng, slot_id, ring, pos, /*prelude_only=*/true, /*is_restore=*/true, st);
    eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[ring].hist_len);
    eng->h_b_slot_ids_pinned[0] = slot_id;
    eng->h_step_toks_pinned[0]  = fb.tok;
    eng->h_b_pos_pinned[0]      = pos;
    if (ple_dim > 0) {
      eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                 static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks,  eng->h_step_toks_pinned,  sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,      eng->h_b_pos_pinned,      sizeof(int32_t), cudaMemcpyHostToDevice, st));
    eng->enqueue_cuda_forward_batch(
        1, /*lm_mode=*/2, /*save_ver=*/false, false, true, 1, 0, false, 0,
        nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, /*loop_half_mode=*/6);

    // 2. Restore Core L12..27 GDN S/conv & store 1-token KV (+ QSA raw/blk) for Pass 0..T-2 (pos + 1)!
    const int Hkv = eng->cfg.n_kv_heads, hd = eng->cfg.head_dim;
    const size_t kv_hd_data = eng->use_batch_nvfp4_kv ? static_cast<size_t>(hd >> 1) : static_cast<size_t>(hd);
    const size_t kv_layer_elems     = static_cast<size_t>(eng->cfg.max_context) * Hkv * kv_hd_data;
    const size_t kv_bsc_layer_elems = static_cast<size_t>(eng->cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
    const size_t kv_sc_layer_elems  = static_cast<size_t>(eng->cfg.max_context) * Hkv;
    CUDA_CHECK(cudaMemcpyAsync(d_stage_pos,  &pos,     sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_stage_slot, &slot_id, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    for (int32_t p = 0; p < target_T - 1; ++p) {
      if (p == 0) {
        const size_t conv_seq = static_cast<size_t>(n_linear) * gdn_conv_layer_elems;
        const size_t S_seq    = static_cast<size_t>(n_linear) * gdn_S_layer_elems;
        if (n_core_lin > 0) {
          CUDA_CHECK(cudaMemcpyAsync(
              eng->d_b_gdn_conv + static_cast<size_t>(slot_id) * conv_seq + static_cast<size_t>(lin_core_first) * gdn_conv_layer_elems,
              fb.d_core_gdn_conv[0], static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems * sizeof(float),
              cudaMemcpyDeviceToDevice, st));
          k_loopd_stash_restore_gdn_S<<<dim3(64, static_cast<uint32_t>(n_core_lin)), 256, 0, st>>>(
              eng->d_b_gdn_S, eng->d_b_gdn_S_bak, eng->d_b_gdn_S_buf_idx, fb.d_core_gdn_S[0],
              slot_id, S_seq, gdn_S_layer_elems, lin_core_first, lin_coda_first, 1);
        }
        // Restore Pass-0 Core QSA baseline at pos0 and replay exact 1-token QSA raw/blk write!
        if (n_core_full > 0 && qsa_n_full > 0) {
          stash_or_restore_qsa_range(eng->d_b_qsa_raw_k, eng->d_b_qsa_blk_k, qsa_n_full,
                                     slot_id, pos, full_core_first, full_coda_first,
                                     snap_p0[ring].d_qsa_raw + static_cast<size_t>(full_core_first) * 16 * 128,
                                     snap_p0[ring].d_qsa_blk + static_cast<size_t>(full_core_first) * kLoopDQsaBlkSave * 128,
                                     true, st);
          if (fb.d_core_qsa_qk[0]) {
            for (int32_t cf = 0; cf < n_core_full; ++cf) {
              const int32_t fi = full_core_first + cf;
              k_qsa_prep_q_rawk_batch_seqs_fp16<<<dim3(5, 1), 128, 0, st>>>(
                  fb.d_core_qsa_qk[0] + static_cast<size_t>(cf) * 640, eng->qsa_q_norm[fi],
                  eng->d_qsa_qrot, eng->d_b_qsa_raw_k, qsa_n_full, fi,
                  d_stage_pos, d_stage_slot, 1, nullptr, nullptr,
                  eng->qsa_rotary_dim, eng->cfg.rope_theta, eng->cfg.rms_eps,
                  eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail,
                  eng->yarn_factor, eng->orig_max_pos, eng->d_b_yarn_factor, eng->d_b_rope_delta, nullptr);
              k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(3, 1), 128, 0, st>>>(
                  eng->d_b_qsa_raw_k, eng->qsa_k_norm[fi], eng->d_b_qsa_blk_k, qsa_n_full, fi, max_blks,
                  d_stage_pos, d_stage_slot, 1, nullptr,
                  eng->qsa_rotary_dim, eng->cfg.rope_theta, eng->cfg.rms_eps,
                  eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail,
                  eng->yarn_factor, eng->orig_max_pos, eng->d_b_yarn_factor, eng->d_b_rope_delta);
            }
          }
        }
        const size_t kv_seq  = static_cast<size_t>(n_full) * kv_layer_elems;
        const size_t bsc_seq = static_cast<size_t>(n_full) * kv_bsc_layer_elems;
        const size_t sc_seq  = static_cast<size_t>(n_full) * kv_sc_layer_elems;
        for (int32_t cf = 0; cf < n_core_full; ++cf) {
          const size_t fi = static_cast<size_t>(full_core_first + cf);
          const float* kr = fb.d_core_krot[0] + static_cast<size_t>(cf) * kv_1tok_f32_elems;
          const float* vv = fb.d_core_v[0]    + static_cast<size_t>(cf) * kv_1tok_f32_elems;
          if (eng->use_batch_nvfp4_kv && eng->d_b_kv_k_f8 && eng->d_b_kv_ksc_f4) {
            k_loopd_fb_store_kv_nvfp4<<<Hkv, 256, 0, st>>>(
                kr, vv, eng->d_b_kv_k_f8, eng->d_b_kv_v_f8, eng->d_b_kv_ksc_f4, eng->d_b_kv_vsc_f4,
                eng->d_b_kv_ks_f8, eng->d_b_kv_vs_f8, kv_seq, fi * kv_layer_elems,
                bsc_seq, fi * kv_bsc_layer_elems, sc_seq, fi * kv_sc_layer_elems, slot_id, pos, Hkv, hd);
          } else if (eng->use_batch_fp8_kv && eng->d_b_kv_k_f8) {
            k_loopd_fb_store_kv_fp8<<<Hkv, 256, 0, st>>>(
                kr, vv, eng->d_b_kv_k_f8, eng->d_b_kv_v_f8, eng->d_b_kv_ks_f8, eng->d_b_kv_vs_f8,
                kv_seq, fi * kv_layer_elems, sc_seq, fi * kv_sc_layer_elems, slot_id, pos, Hkv, hd);
          } else if (eng->use_batch_fp16_kv && eng->d_b_kv_k_h) {
            k_loopd_fb_store_kv_fp16<<<Hkv, 256, 0, st>>>(
                kr, vv, eng->d_b_kv_k_h, eng->d_b_kv_v_h, kv_seq, fi * kv_layer_elems, slot_id, pos, Hkv, hd);
          } else if (eng->d_b_kv_k) {
            k_loopd_fb_store_kv_f32<<<Hkv, 256, 0, st>>>(
                kr, vv, eng->d_b_kv_k, eng->d_b_kv_v, kv_seq, fi * kv_layer_elems, slot_id, pos, Hkv, hd);
          }
        }
      } else {
        const int32_t ep = p - 1;
        const auto& lb = eng->loop_batch_state[ep];
        if (!lb.ready) continue;
        const size_t conv_seq = static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems;
        const size_t S_seq    = static_cast<size_t>(n_core_lin) * gdn_S_layer_elems;
        if (n_core_lin > 0) {
          CUDA_CHECK(cudaMemcpyAsync(
              lb.d_b_gdn_conv + static_cast<size_t>(slot_id) * conv_seq,
              fb.d_core_gdn_conv[p], static_cast<size_t>(n_core_lin) * gdn_conv_layer_elems * sizeof(float),
              cudaMemcpyDeviceToDevice, st));
          k_loopd_stash_restore_gdn_S<<<dim3(64, static_cast<uint32_t>(n_core_lin)), 256, 0, st>>>(
              lb.d_b_gdn_S, nullptr, nullptr, fb.d_core_gdn_S[p],
              slot_id, S_seq, gdn_S_layer_elems, 0, n_core_lin, 1);
        }
        if (n_core_full > 0 && qsa_n_full > 0) {
          stash_or_restore_qsa_range(lb.d_b_qsa_raw_k, lb.d_b_qsa_blk_k, n_core_full,
                                     slot_id, pos, 0, n_core_full, snap_ep[ep][ring].d_qsa_raw, snap_ep[ep][ring].d_qsa_blk, true, st);
          if (fb.d_core_qsa_qk[p]) {
            for (int32_t cf = 0; cf < n_core_full; ++cf) {
              const int32_t fi = full_core_first + cf;
              k_qsa_prep_q_rawk_batch_seqs_fp16<<<dim3(5, 1), 128, 0, st>>>(
                  fb.d_core_qsa_qk[p] + static_cast<size_t>(cf) * 640, eng->qsa_q_norm[fi],
                  eng->d_qsa_qrot, lb.d_b_qsa_raw_k, n_core_full, cf,
                  d_stage_pos, d_stage_slot, 1, nullptr, nullptr,
                  eng->qsa_rotary_dim, eng->cfg.rope_theta, eng->cfg.rms_eps,
                  eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail,
                  eng->yarn_factor, eng->orig_max_pos, eng->d_b_yarn_factor, eng->d_b_rope_delta, nullptr);
              k_qsa_pool_blocks_batch_seqs_fp16<<<dim3(3, 1), 128, 0, st>>>(
                  lb.d_b_qsa_raw_k, eng->qsa_k_norm[fi], lb.d_b_qsa_blk_k, n_core_full, cf, max_blks,
                  d_stage_pos, d_stage_slot, 1, nullptr,
                  eng->qsa_rotary_dim, eng->cfg.rope_theta, eng->cfg.rms_eps,
                  eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail,
                  eng->yarn_factor, eng->orig_max_pos, eng->d_b_yarn_factor, eng->d_b_rope_delta);
            }
          }
        }
        const size_t kv_seq  = static_cast<size_t>(n_core_full) * kv_layer_elems;
        const size_t bsc_seq = static_cast<size_t>(n_core_full) * kv_bsc_layer_elems;
        const size_t sc_seq  = static_cast<size_t>(n_core_full) * kv_sc_layer_elems;
        for (int32_t cf = 0; cf < n_core_full; ++cf) {
          const size_t fi = static_cast<size_t>(cf);
          const float* kr = fb.d_core_krot[p] + static_cast<size_t>(cf) * kv_1tok_f32_elems;
          const float* vv = fb.d_core_v[p]    + static_cast<size_t>(cf) * kv_1tok_f32_elems;
          if (eng->use_batch_nvfp4_kv && lb.d_b_kv_k_f8 && lb.d_b_kv_ksc_f4) {
            k_loopd_fb_store_kv_nvfp4<<<Hkv, 256, 0, st>>>(
                kr, vv, lb.d_b_kv_k_f8, lb.d_b_kv_v_f8, lb.d_b_kv_ksc_f4, lb.d_b_kv_vsc_f4,
                lb.d_b_kv_ks_f8, lb.d_b_kv_vs_f8, kv_seq, fi * kv_layer_elems,
                bsc_seq, fi * kv_bsc_layer_elems, sc_seq, fi * kv_sc_layer_elems, slot_id, pos, Hkv, hd);
          } else if (eng->use_batch_fp8_kv && lb.d_b_kv_k_f8) {
            k_loopd_fb_store_kv_fp8<<<Hkv, 256, 0, st>>>(
                kr, vv, lb.d_b_kv_k_f8, lb.d_b_kv_v_f8, lb.d_b_kv_ks_f8, lb.d_b_kv_vs_f8,
                kv_seq, fi * kv_layer_elems, sc_seq, fi * kv_sc_layer_elems, slot_id, pos, Hkv, hd);
          } else if (eng->use_batch_fp16_kv && lb.d_b_kv_k_h) {
            k_loopd_fb_store_kv_fp16<<<Hkv, 256, 0, st>>>(
                kr, vv, lb.d_b_kv_k_h, lb.d_b_kv_v_h, kv_seq, fi * kv_layer_elems, slot_id, pos, Hkv, hd);
          } else if (lb.d_b_kv_k) {
            k_loopd_fb_store_kv_f32<<<Hkv, 256, 0, st>>>(
                kr, vv, lb.d_b_kv_k, lb.d_b_kv_v, kv_seq, fi * kv_layer_elems, slot_id, pos, Hkv, hd);
          }
        }
      }
    }
    // 3. Copy promoted fallback hidden states into ring row 0!
    CUDA_CHECK(cudaMemcpyAsync(d_ring_anchor[ring],  fb.d_anchor,  hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_ring_s_prev[ring],  fb.d_s_prev,  hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_ring_s_first[ring], fb.d_s_first, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
  }

  // Helper: Run Prelude L0..core_start-1 (half_mode = 6, lm_mode = 2) on block `blk` (and optional 1-token fallback!)
  void run_prelude_for_block(
      Qwen38Engine* eng, int32_t slot_id, LoopDBlockMeta& blk, bool enable_fb, cudaStream_t st) {
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;
    const int32_t ring = blk.ring;
    // Always stash exact Pass-0 state (L0..27) BEFORE Prelude modifies L0..11!
    stash_or_restore_pass0(eng, slot_id, ring, blk.pos0, /*prelude_only=*/false, /*is_restore=*/false, st);

    eng->h_b_slot_ids_pinned[0] = slot_id;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));

    // Optional Early-Exit Fallback Branch Prelude (1 token at blk.pos0 -> isolated fb_ring[ring].d_anchor, then restore L0..11!)
    fb_ring[ring].valid = false;
    if (enable_fb && blk.fb_active && blk.fb_tok >= 0 && blk.fb_tok != blk.toks[0]) {
      eng->h_step_toks_pinned[0] = blk.fb_tok;
      eng->h_b_pos_pinned[0]     = blk.pos0;
      if (ple_dim > 0) {
        eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned, static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, st));
      }
      CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, st));
      eng->enqueue_cuda_forward_batch(
          1, /*lm_mode=*/2, /*save_ver=*/false, false, true, 1, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, /*loop_half_mode=*/6);
      auto& fb = fb_ring[ring];
      fb.valid = true;
      fb.tok   = blk.fb_tok;
      fb.pos0  = blk.pos0;
      CUDA_CHECK(cudaMemcpyAsync(fb.d_anchor, eng->d_res_hc, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
      // Restore Prelude L0..cs-1 + PLE history cleanly to exact blk.pos0!
      stash_or_restore_pass0(eng, slot_id, ring, blk.pos0, /*prelude_only=*/true, /*is_restore=*/true, st);
      eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[ring].hist_len);
    }

    // Run Prelude L0..cs-1 for main block tokens [0..blk.len-1]
    for (int32_t j = 0; j < blk.len; ++j) eng->h_step_toks_pinned[j] = blk.toks[j];
    eng->h_b_pos_pinned[0] = blk.pos0;
    if (ple_dim > 0) {
      eng->lookup_ple_batch_slots(1, blk.len, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                 static_cast<size_t>(blk.len) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, st));
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(blk.len) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, st));
    eng->enqueue_cuda_forward_batch(
        blk.len, /*lm_mode=*/2, /*save_ver=*/false, false, true, blk.len, 0, false, 0,
        nullptr, nullptr, -1, nullptr, nullptr, nullptr, 1, nullptr, /*loop_half_mode=*/6);
    CUDA_CHECK(cudaMemcpyAsync(d_ring_anchor[ring], eng->d_res_hc,
                               static_cast<size_t>(blk.len) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
  }

  // Helper: Run Early-Exit Coda (or Track-2 LDRA Coda Bridge) on Stage 0's Pass-1 L27 output
  // (+ optional Track-2 denoised <MASK> rows) to produce next k-token draft block + fallback root!
  void draft_next_block_from_pass1(
      Qwen38Engine* eng, int32_t slot_id,
      const LoopDBlockMeta& s0_blk,
      int32_t n_mask_ran, int32_t target_k, int32_t rem_budget,
      LoopDBlockMeta& out_next, int32_t next_ring, cudaStream_t st) {
    out_next = LoopDBlockMeta{};
    out_next.ring = next_ring;
    out_next.pos0 = s0_blk.pos0 + s0_blk.len;

    const bool use_ldra_mask = (n_mask_ran > 0 && eng->loopd_lora.loaded);
    const bool use_bridge    = (use_ldra_mask && eng->loopd_lora.has_coda_bridge());

    int32_t h_t1[kLoopDMaxK + 2]{};
    int32_t h_t2[kLoopDMaxK + 2]{};
    float   h_mg[kLoopDMaxK + 2]{};

    if (use_bridge) {
      // Zero-Coda-Layer Pass-1-to-Logits Bridge on [s0_last, mask_0 .. mask_{n_mask-1}]!
      const int32_t n_eval = 1 + n_mask_ran;
      CUDA_CHECK(cudaMemcpyAsync(d_mask_h_l27,
                                 d_ring_s_prev[s0_blk.ring] + static_cast<size_t>(s0_blk.len - 1) * hc_dim,
                                 hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
      k_loopd_coda_bridge_norm_collapse<<<n_eval, 256, 0, st>>>(
          d_mask_h_l27, eng->loopd_lora.d_bridge_norm, eng->d_mixed,
          n_eval, eng->cfg.hidden, eng->cfg.hc_count, eng->cfg.rms_eps,
          eng->cfg.is_neutr, eng->d_tbl, eng->d_excess, eng->d_tail);
      if (eng->loopd_lora.bridge_lora.active()) {
        eng->loopd_lora.apply_mask_lora<0, 0>(eng->loopd_lora.bridge_lora, eng->d_mixed, eng->d_mixed, 0, n_eval, st);
      }
      if (n_eval < 12 && qtype_supports_dp4a(eng->lm_head.qtype)) {
        eng->launch_quant_q8_1(eng->d_mixed, eng->q_mixed, eng->cfg.hidden, n_eval);
      }
      dispatch_gemm_q8_1_cuda(eng->lm_head, eng->q_mixed, eng->d_mixed, n_eval, eng->d_logits, 1.0f, st,
                              eng->cublas, nullptr, eng->d_fp16_x, false, NVFP4Mat{}, eng->dense_nvfp4_mma_min_m);
      k_loopd_logits_top2<<<n_eval, 256, 0, st>>>(eng->d_logits, eng->cfg.vocab, n_eval, d_top1, d_top2, d_margin);
      CUDA_CHECK(cudaMemcpyAsync(h_t1, d_top1,   static_cast<size_t>(n_eval) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_t2, d_top2,   static_cast<size_t>(n_eval) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(h_mg, d_margin, static_cast<size_t>(n_eval) * sizeof(float),   cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      const int32_t k_use = std::max<int32_t>(1, std::min<int32_t>(n_eval, std::min<int32_t>(target_k, rem_budget)));
      out_next.len = k_use;
      for (int32_t j = 0; j < k_use; ++j) out_next.toks[j] = h_t1[j];
      out_next.fb_tok    = h_t2[0];
      out_next.fb_active = (h_t2[0] >= 0 && h_t2[0] != h_t1[0]);
      stat_ldra_drafts += (k_use > 1 ? (k_use - 1) : 0);
      return;
    }

    // Track 1 (or LDRA without Coda Bridge): Run frozen Early-Exit Coda (half_mode=5, eff_T=1)
    // ALWAYS stash & restore canonical Coda state around Early-Exit Coda so canonical Coda is 100% untouched!
    const int32_t n_eval = use_ldra_mask ? (1 + n_mask_ran) : 1;
    stash_or_restore_coda(eng, slot_id, snap_coda_ee, s0_blk.pos0 + s0_blk.len - 1, /*is_restore=*/false, st);
    if (use_ldra_mask) {
      CUDA_CHECK(cudaMemcpyAsync(eng->d_res_hc,
                                 d_ring_s_prev[s0_blk.ring] + static_cast<size_t>(s0_blk.len - 1) * hc_dim,
                                 hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_res_hc + hc_dim,
                                 d_mask_h_l27 + hc_dim,
                                 static_cast<size_t>(n_mask_ran) * hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
    } else {
      CUDA_CHECK(cudaMemcpyAsync(eng->d_res_hc,
                                 d_ring_s_prev[s0_blk.ring] + static_cast<size_t>(s0_blk.len - 1) * hc_dim,
                                 hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
    }
    eng->h_b_slot_ids_pinned[0] = slot_id;
    eng->h_b_pos_pinned[0]      = s0_blk.pos0 + s0_blk.len - 1;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,      eng->h_b_pos_pinned,      sizeof(int32_t), cudaMemcpyHostToDevice, st));
    eng->enqueue_cuda_forward_batch(
        n_eval, /*lm_mode=*/4, /*save_ver=*/false, false, true, n_eval, 0, false, 0,
        nullptr, nullptr, -1, nullptr, nullptr, nullptr, /*loop_T_override=*/1, nullptr, /*loop_half_mode=*/5);
    k_loopd_logits_top2<<<n_eval, 256, 0, st>>>(eng->d_logits, eng->cfg.vocab, n_eval, d_top1, d_top2, d_margin);
    CUDA_CHECK(cudaMemcpyAsync(h_t1, d_top1,   static_cast<size_t>(n_eval) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_t2, d_top2,   static_cast<size_t>(n_eval) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(h_mg, d_margin, static_cast<size_t>(n_eval) * sizeof(float),   cudaMemcpyDeviceToHost, st));
    // Immediately restore canonical Coda L28..39!
    stash_or_restore_coda(eng, slot_id, snap_coda_ee, s0_blk.pos0 + s0_blk.len - 1, /*is_restore=*/true, st);
    CUDA_CHECK(cudaStreamSynchronize(st));

    const int32_t k_lim = std::max<int32_t>(1, std::min<int32_t>(target_k, rem_budget));
    out_next.toks[0]   = h_t1[0];
    out_next.len       = 1;
    out_next.fb_tok    = h_t2[0];
    out_next.fb_active = (h_t2[0] >= 0 && h_t2[0] != h_t1[0]);

    if (use_ldra_mask) {
      const int32_t k_use = std::min<int32_t>(n_eval, k_lim);
      out_next.len = k_use;
      for (int32_t j = 1; j < k_use; ++j) out_next.toks[j] = h_t1[j];
      stat_ldra_drafts += (k_use > 1 ? (k_use - 1) : 0);
      return;
    }

    // Track 1 zero-retraining multi-token fill (k_lim > 1):
    //   1) Zero-cost Online Suffix / N-gram continuation if available
    if (k_lim > 1 && eng->cfg.suffix_lookup && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
      auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
      int32_t probe[16]{};
      const int32_t n_suf = sc.propose(k_lim - 1, std::min<int32_t>(2, k_lim - 1), false, probe);
      if (n_suf > 0) {
        const int32_t add = std::min<int32_t>(n_suf, k_lim - 1);
        for (int32_t j = 0; j < add; ++j) out_next.toks[1 + j] = probe[j];
        out_next.len = 1 + add;
        return;
      }
    }
    //   2) Pure zero-external-drafter mode: stays clean at k=1 (exact Pass-1 early-exit argmax + fallback top-2!),
    //      still achieving full T-stage cross-depth L12..L27 amortization with ZERO wasted draft compute!
    //      (Note: DFlash2 is intentionally NOT invoked here because cross-depth pipelining does not capture
    //      Pass-1 DFlash2 hidden taps or advance DFlash2's KV ring to out_next.pos0.)
  }

  // ---- Main Track 1 + Track 2 Strictly Lossless Burst Runner ----
  int32_t run_burst(
      Qwen38Engine* eng,
      int32_t slot_id,
      int32_t cur_tok,
      int32_t pos0,
      int32_t max_rounds,
      int32_t token_budget,
      const SlotSpecParams* sp_in,
      const int32_t* eos_ids,
      int32_t n_eos,
      int32_t ignore_eos,
      int32_t block_premature_eos,
      int32_t* out_toks,
      int32_t* out_eos_saves) {
    if (!eng || !sp_in || !out_toks || token_budget <= 0 || max_rounds <= 0) return -1;
    if (!eng->cfg.use_cuda || !eng->loop_pack.loaded) return -1;
    if (slot_id < 0 || slot_id >= eng->batch_pool_cap) return -1;
    const int32_t target_T = eng->get_slot_loop_passes(slot_id);
    if (target_T < 2 || target_T > kLoopDMaxT || (target_T - 1) > kMaxLoopExtraPasses) return -1;
    if (sp_in->temp > 0.0f || sp_in->accept_top_k > 1 || sp_in->grammar_row_base >= 0) return -1;
    for (int32_t ep = 0; ep < target_T - 1; ++ep) {
      if (!eng->loop_batch_state[ep].ready) return -1;
    }
    if (!ensure_init(eng)) return -1;

    // Lazy opt-in LDRA autoload from STRATA_LOOPD_LORA if set and not yet loaded
    if (!eng->loopd_lora.loaded) {
      const char* ldra_ev = getenv("STRATA_LOOPD_LORA");
      if (ldra_ev && ldra_ev[0]) {
        eng->loopd_lora.load(ldra_ev, eng->cfg.n_layers, eng->loop_pack.core_start, eng->loop_pack.core_end,
                             eng->cfg.hidden, eng->cfg.hc_count, eng->cfg.n_kv_heads, eng->cfg.head_dim, eng->stream);
      }
    }

    // Flush any deferred GDN tokens before cross-depth execution so S is 100% materialized!
    eng->flush_pending_gdn_slot(slot_id);

    static const int32_t env_k = []() {
      const char* ev = getenv("STRATA_LOOPD_K");
      return (ev && atoi(ev) > 0) ? atoi(ev) : 0;
    }();
    static const bool env_fb = []() {
      const char* ev = getenv("STRATA_LOOPD_FALLBACK");
      return (ev && atoi(ev) != 0);
    }();
    static const bool env_exact_f32 = []() {
      const char* ev = getenv("STRATA_LOOPD_EXACT_F32");
      return (ev && atoi(ev) != 0);
    }();
    static const int32_t env_stats = []() {
      const char* ev = getenv("STRATA_LOOPD_STATS");
      return ev ? atoi(ev) : 0;
    }();
    static const int32_t env_verify = []() {
      const char* ev = getenv("STRATA_LOOPD_VERIFY");
      return ev ? atoi(ev) : 0;
    }();

    const int32_t default_k = eng->loopd_lora.loaded ? ((target_T >= 3) ? 3 : 4) : 1;
    const int32_t target_k  = std::max<int32_t>(1, std::min<int32_t>(kLoopDMaxK, (env_k > 0) ? env_k : default_k));
    const int32_t ple_dim   = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;
    cudaStream_t  st        = eng->stream;

    auto is_eos_tok = [&](int32_t t) -> bool {
      if (ignore_eos) return false;
      for (int32_t e = 0; e < n_eos; ++e) {
        if (eos_ids[e] == t) return true;
      }
      return (t == 248044 || t == 248046);
    };
    const bool stop_on_think_close = ((sp_in->think_mask_flags & (kMaskBitBanInThink | 16)) != 0);

    // Ensure loop_pack scratch capacity covers total_M <= T * k + k + T
    const int32_t max_M_need = target_T * target_k + kLoopDMaxMaskK + target_T;
    if (max_M_need > eng->loop_pack.scratch_cap_m) {
      bool lp_re = false;
      eng->loop_pack.ensure_scratch_cap(max_M_need, st, &lp_re);
      if (lp_re) eng->destroy_loop_graphs();
    }

    int32_t total_emitted   = 0;
    int32_t total_eos_saves = 0;
    int32_t pos_commit      = pos0;
    int32_t seed_tok        = cur_tok;

    // Active pipeline stages: active[0] = oldest (highest pass), active[n_active-1] = newest (pass 0)
    LoopDBlockMeta active[kLoopDMaxT]{};
    int32_t n_active = 0;
    int32_t next_ring_cursor = 0;
    auto alloc_ring = [&]() -> int32_t {
      const int32_t r = next_ring_cursor;
      next_ring_cursor = (next_ring_cursor + 1) % target_T;
      return r;
    };

    auto seed_pipeline = [&](int32_t first_tok, int32_t first_pos) {
      n_active = 1;
      active[0] = LoopDBlockMeta{};
      active[0].ring      = alloc_ring();
      active[0].pos0      = first_pos;
      active[0].len       = 1;
      active[0].toks[0]   = first_tok;
      active[0].fb_active = false;
      active[0].fb_tok    = -1;
      run_prelude_for_block(eng, slot_id, active[0], /*enable_fb=*/false, st);
    };

    // Initial seed from `cur_tok` at `pos0`
    seed_pipeline(seed_tok, pos_commit);
    bool ended_cleanly = false;

    for (int32_t tick = 0; tick < max_rounds * (target_T + 1) && total_emitted < token_budget; ++tick) {
      const int32_t rem_budget = token_budget - total_emitted;
      if (pos_commit + target_T * target_k + 4 >= eng->cfg.max_context) break;

      // Determine pass_idx for each active stage:
      //   active[0] is oldest: runs pass_idx = (n_active - 1)
      //   active[i] runs pass_idx = (n_active - 1 - i)
      //   active[n_active - 1] is newest: runs pass_idx = 0 (Pass 1)
      const bool oldest_is_final = (n_active == target_T);

      // Build unified Cross-Depth L12..L27 batch context!
      LoopDCrossDepthCtx cd{};
      cd.target_T        = target_T;
      cd.slot_id         = slot_id;
      cd.d_stage_pos     = d_stage_pos;
      cd.d_stage_slot    = d_stage_slot;
      cd.ldra            = eng->loopd_lora.loaded ? &eng->loopd_lora : nullptr;
      cd.d_fb_tmp_krot   = d_fb_tmp_k;
      cd.d_fb_tmp_v      = d_fb_tmp_v;
      cd.force_exact_f32 = env_exact_f32;

      int32_t h_stage_pos[kLoopDMaxStages]{};
      int32_t cur_row = 0;

      // 1. Add main pipeline stages active[0 .. n_active-1]
      int32_t main_stage_idx[kLoopDMaxT]{};
      for (int32_t i = 0; i < n_active; ++i) {
        const int32_t pass_idx = n_active - 1 - i;
        const int32_t ring = active[i].ring;
        // Stash extra-pass snapshot BEFORE pass_idx >= 1 mutates loop_batch_state[pass_idx - 1]!
        if (pass_idx >= 1) {
          stash_or_restore_extra(eng, slot_id, pass_idx - 1, ring, active[i].pos0, /*is_restore=*/false, st);
        }
        const int32_t si = cd.n_stages++;
        main_stage_idx[i] = si;
        auto& stg = cd.stages[si];
        stg.row_off    = cur_row;
        stg.count      = active[i].len;
        stg.pass_idx   = pass_idx;
        stg.start_pos  = active[i].pos0;
        stg.stage_kind = LOOPD_STAGE_MAIN;
        stg.d_anchor   = d_ring_anchor[ring];
        stg.d_s_prev   = d_ring_s_prev[ring];
        stg.d_s_first  = d_ring_s_first[ring];
        h_stage_pos[si] = active[i].pos0;
        if (pass_idx == 0) {
          // Pass 1 takes Prelude L11 output directly in d_res_hc!
          CUDA_CHECK(cudaMemcpyAsync(
              eng->d_res_hc + static_cast<size_t>(cur_row) * hc_dim,
              d_ring_anchor[ring], static_cast<size_t>(active[i].len) * hc_dim * sizeof(float),
              cudaMemcpyDeviceToDevice, st));
        }
        cur_row += active[i].len;
      }

      // 2. Add optional Track-1 Early-Exit Fallback stages (batched in the SAME L12..L27 sweep!)
      //    Placed AFTER main stages; reads snap at pos0, writes ONLY isolated fb_ring[ring] (0 live mutation!)
      int32_t fb_stage_idx[kLoopDMaxT];
      for (int32_t i = 0; i < kLoopDMaxT; ++i) fb_stage_idx[i] = -1;
      if (env_fb) {
        for (int32_t i = 0; i < n_active; ++i) {
          const int32_t pass_idx = n_active - 1 - i;
          const int32_t ring = active[i].ring;
          if (pass_idx >= target_T - 1) continue;  // Pass T doesn't need a fallback stage
          if (!fb_ring[ring].valid || cd.n_stages >= kLoopDMaxStages - 1) continue;
          const int32_t si = cd.n_stages++;
          fb_stage_idx[i] = si;
          auto& stg = cd.stages[si];
          stg.row_off    = cur_row;
          stg.count      = 1;
          stg.pass_idx   = pass_idx;
          stg.start_pos  = fb_ring[ring].pos0;
          stg.stage_kind = LOOPD_STAGE_FALLBACK;
          stg.d_anchor   = fb_ring[ring].d_anchor;
          stg.d_s_prev   = fb_ring[ring].d_s_prev;
          stg.d_s_first  = fb_ring[ring].d_s_first;
          if (pass_idx == 0) {
            stg.fb_src_gdn_conv = snap_p0[ring].d_gdn_conv + static_cast<size_t>(lin_core_first) * gdn_conv_layer_elems;
            stg.fb_src_gdn_S    = snap_p0[ring].d_gdn_S    + static_cast<size_t>(lin_core_first) * gdn_S_layer_elems;
            CUDA_CHECK(cudaMemcpyAsync(
                eng->d_res_hc + static_cast<size_t>(cur_row) * hc_dim,
                fb_ring[ring].d_anchor, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
          } else {
            stg.fb_src_gdn_conv = snap_ep[pass_idx - 1][ring].d_gdn_conv;
            stg.fb_src_gdn_S    = snap_ep[pass_idx - 1][ring].d_gdn_S;
          }
          stg.fb_dst_gdn_conv = fb_ring[ring].d_core_gdn_conv[pass_idx];
          stg.fb_dst_gdn_S    = fb_ring[ring].d_core_gdn_S[pass_idx];
          stg.fb_dst_krot     = fb_ring[ring].d_core_krot[pass_idx];
          stg.fb_dst_v        = fb_ring[ring].d_core_v[pass_idx];
          stg.fb_dst_qsa_qk   = fb_ring[ring].d_core_qsa_qk[pass_idx];
          h_stage_pos[si] = fb_ring[ring].pos0;
          cur_row += 1;
        }
      }

      // 3. Add optional Track-2 <MASK> Diffusion Stage (placed AFTER S[0] so it sees freshly updated Pass-0 state!)
      int32_t mask_stage_idx = -1;
      int32_t n_mask_ran     = 0;
      const auto& newest_blk = active[n_active - 1];
      if (eng->loopd_lora.loaded && target_k > 1 && cd.n_stages < kLoopDMaxStages) {
        const int32_t want_mask = std::min<int32_t>(
            target_k - 1, std::min<int32_t>(static_cast<int32_t>(eng->loopd_lora.hdr.max_mask_k),
                                            std::max<int32_t>(0, rem_budget - 1)));
        if (want_mask > 0 && (cur_row + want_mask) <= eng->scratch_max_m) {
          const int32_t si = cd.n_stages++;
          mask_stage_idx = si;
          n_mask_ran = want_mask;
          auto& stg = cd.stages[si];
          stg.row_off    = cur_row;
          stg.count      = want_mask;
          stg.pass_idx   = 0;
          stg.start_pos  = newest_blk.pos0 + newest_blk.len;
          stg.stage_kind = LOOPD_STAGE_MASK;
          h_stage_pos[si] = stg.start_pos;
          k_loopd_init_mask_rows<<<dim3(static_cast<uint32_t>((eng->cfg.hidden + 255) / 256), static_cast<uint32_t>(want_mask)), 256, 0, st>>>(
              eng->loopd_lora.d_mask_emb, eng->loopd_lora.d_mask_pos_off, eng->d_res_hc,
              cur_row, want_mask, static_cast<int32_t>(eng->loopd_lora.hdr.max_mask_k),
              eng->cfg.hidden, eng->cfg.hc_count);
          cur_row += want_mask;
        }
      }

      cd.total_M = cur_row;
      CUDA_CHECK(cudaMemcpyAsync(d_stage_pos,  h_stage_pos, static_cast<size_t>(cd.n_stages) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(d_stage_slot, &slot_id,    sizeof(int32_t), cudaMemcpyHostToDevice, st));

      // ---- SINGLE Cross-Depth Core Sweep L12..L27 across ALL stages simultaneously! ----
      eng->enqueue_cuda_forward_batch(
          cd.total_M, /*lm_mode=*/2, /*save_ver=*/false, false, true, 1, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr,
          /*loop_half_mode=*/7, /*photon_ctx_v=*/nullptr, /*l20_split_mode=*/0, /*loop_cd_ctx_v=*/&cd);
      stat_ticks += 1;

      // Save each stage's L27 output back to its ring slot (and fallback / mask buffers)
      for (int32_t i = 0; i < n_active; ++i) {
        const int32_t pass_idx = n_active - 1 - i;
        const int32_t ring = active[i].ring;
        const auto& stg = cd.stages[main_stage_idx[i]];
        const size_t nb = static_cast<size_t>(stg.count) * hc_dim * sizeof(float);
        CUDA_CHECK(cudaMemcpyAsync(d_ring_s_prev[ring],
                                   eng->d_res_hc + static_cast<size_t>(stg.row_off) * hc_dim,
                                   nb, cudaMemcpyDeviceToDevice, st));
        if (pass_idx == 0) {
          CUDA_CHECK(cudaMemcpyAsync(d_ring_s_first[ring], d_ring_s_prev[ring], nb, cudaMemcpyDeviceToDevice, st));
        }
        if (fb_stage_idx[i] >= 0) {
          const auto& fst = cd.stages[fb_stage_idx[i]];
          CUDA_CHECK(cudaMemcpyAsync(fb_ring[ring].d_s_prev,
                                     eng->d_res_hc + static_cast<size_t>(fst.row_off) * hc_dim,
                                     hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
          if (pass_idx == 0) {
            CUDA_CHECK(cudaMemcpyAsync(fb_ring[ring].d_s_first, fb_ring[ring].d_s_prev,
                                       hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
          }
        }
      }
      if (mask_stage_idx >= 0) {
        const auto& mst = cd.stages[mask_stage_idx];
        CUDA_CHECK(cudaMemcpyAsync(d_mask_h_l27 + hc_dim,
                                   eng->d_res_hc + static_cast<size_t>(mst.row_off) * hc_dim,
                                   static_cast<size_t>(mst.count) * hc_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st));
      }

      // ---- Warmup Tick (n_active < target_T): draft next block & push onto pipeline ----
      if (!oldest_is_final) {
        LoopDBlockMeta next_blk{};
        draft_next_block_from_pass1(eng, slot_id, active[n_active - 1], n_mask_ran, target_k, rem_budget,
                                    next_blk, alloc_ring(), st);
        run_prelude_for_block(eng, slot_id, next_blk, env_fb, st);
        active[n_active++] = next_blk;
        continue;
      }

      // ---- Steady-State Verification of Oldest Stage active[0] (Pass T finished!) ----
      const LoopDBlockMeta old_blk = active[0];
      stash_or_restore_coda(eng, slot_id, snap_coda, old_blk.pos0, /*is_restore=*/false, st);
      CUDA_CHECK(cudaMemcpyAsync(eng->d_res_hc, d_ring_s_prev[old_blk.ring],
                                 static_cast<size_t>(old_blk.len) * hc_dim * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st));
      eng->h_b_slot_ids_pinned[0] = slot_id;
      eng->h_b_pos_pinned[0]      = old_blk.pos0;
      for (int32_t j = 0; j < old_blk.len - 1; ++j) eng->h_ver_row_draft_tok[j] = old_blk.toks[j + 1];
      eng->h_ver_row_draft_tok[old_blk.len - 1] = -1;
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,      eng->h_b_pos_pinned,      sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, eng->h_ver_row_draft_tok, static_cast<size_t>(old_blk.len) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_slot_spec_params,  sp_in, sizeof(SlotSpecParams), cudaMemcpyHostToDevice, st));

      // Exact T-pass Coda L28..39 + Coda LoRAs [28..36) + lm_head (half_mode = 5, eff_T = target_T)
      eng->enqueue_cuda_forward_batch(
          old_blk.len, /*lm_mode=*/4, /*save_ver=*/false, false, true, old_blk.len, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*loop_half_mode=*/5);
      k_spec_verify_logits_batch<<<old_blk.len, 256, 0, st>>>(
          eng->d_logits, eng->cfg.vocab, old_blk.len, old_blk.len, nullptr, nullptr, eng->d_slot_spec_params,
          eng->d_ver_row_draft_tok, nullptr, nullptr, nullptr,
          eng->d_ver_accepted, eng->d_ver_corr_tok, nullptr, nullptr, nullptr,
          eng->d_ver_noeos_tok, nullptr, 0, 0, nullptr, nullptr, nullptr);
      CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_corr_tok,  eng->d_ver_corr_tok,  static_cast<size_t>(old_blk.len) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaMemcpyAsync(eng->h_ver_noeos_tok, eng->h_ver_noeos_tok, static_cast<size_t>(old_blk.len) * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
      CUDA_CHECK(cudaStreamSynchronize(st));

      // Strict 100% Bitwise-Exact Greedy Acceptance & EOS/Premature-EOS/Think Guard
      int32_t m_acc = 1;
      int32_t emitted[kLoopDMaxK]{};
      bool hit_stop = false;
      bool intra_mismatch = false;
      for (int32_t j = 0; j < old_blk.len; ++j) {
        int32_t t_j = eng->h_ver_corr_tok[j];
        if (total_emitted == 0 && j == 0 && !ignore_eos && block_premature_eos && is_eos_tok(t_j)) {
          const int32_t alt_ne = eng->h_ver_noeos_tok[j];
          if (alt_ne >= 0 && !is_eos_tok(alt_ne)) {
            t_j = alt_ne;
            total_eos_saves++;
          }
        }
        emitted[j] = t_j;
        m_acc = j + 1;
        if (is_eos_tok(t_j) || (stop_on_think_close && t_j == kTokThinkClose)) {
          hit_stop = true;
          break;
        }
        if (m_acc >= rem_budget) {
          hit_stop = true;
          break;
        }
        if (j < old_blk.len - 1 && t_j != old_blk.toks[j + 1]) {
          intra_mismatch = true;
          break;
        }
      }

      for (int32_t j = 0; j < m_acc; ++j) out_toks[total_emitted + j] = emitted[j];
      total_emitted += m_acc;
      stat_committed += m_acc;
      if (eng->cfg.suffix_lookup && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
        auto& sc = eng->slot_suffix_caches[static_cast<size_t>(slot_id)];
        for (int32_t j = 0; j < m_acc; ++j) sc.push_token(emitted[j]);
      }

      const int32_t y_star = emitted[m_acc - 1];
      const int32_t new_pos_commit = old_blk.pos0 + m_acc;

      // ---- Case 0: Stop condition (EOS / </think> / budget exhausted) -> restore exact state at new_pos_commit! ----
      if (hit_stop) {
        if (m_acc == old_blk.len) {
          // Pass T (ep = target_T - 2) and Coda are ALREADY at exact new_pos_commit!
          // Restore Pass 0..T-2 back to exact new_pos_commit from active[1]'s pre-execution snapshots!
          const int32_t r1 = active[1].ring;
          stash_or_restore_pass0(eng, slot_id, r1, new_pos_commit, /*prelude_only=*/false, /*is_restore=*/true, st);
          eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[r1].hist_len);
          for (int32_t ep = 0; ep < target_T - 2; ++ep) {
            stash_or_restore_extra(eng, slot_id, ep, r1, new_pos_commit, /*is_restore=*/true, st);
          }
        } else {
          // Restore ALL passes + Coda to old_blk.pos0, then replay exact m_acc accepted tokens!
          stash_or_restore_pass0(eng, slot_id, old_blk.ring, old_blk.pos0, false, true, st);
          for (int32_t ep = 0; ep < target_T - 1; ++ep) {
            stash_or_restore_extra(eng, slot_id, ep, old_blk.ring, old_blk.pos0, true, st);
          }
          stash_or_restore_coda(eng, slot_id, snap_coda, old_blk.pos0, true, st);
          eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[old_blk.ring].hist_len);
          if (m_acc > 0) {
            for (int32_t j = 0; j < m_acc; ++j) eng->h_step_toks_pinned[j] = old_blk.toks[j];
            eng->h_b_pos_pinned[0] = old_blk.pos0;
            if (ple_dim > 0) {
              eng->lookup_ple_batch_slots(1, m_acc, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
              CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                         static_cast<size_t>(m_acc) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, st));
            }
            CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(m_acc) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
            CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, st));
            eng->enqueue_cuda_forward_batch(
                m_acc, /*lm_mode=*/2, /*save_ver=*/false, false, true, m_acc, 0, false, 0,
                nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*loop_half_mode=*/0);
          }
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        ended_cleanly = true;
        break;
      }

      // ---- Case 1: Full Block Accept AND Seam Matches active[1].toks[0] -> ZERO FLUSH! ----
      if (!intra_mismatch && m_acc == old_blk.len && y_star == active[1].toks[0]) {
        stat_full_accepts += 1;
        stat_seam_hits    += 1;
        pos_commit = new_pos_commit;
        // Draft new newest block from active[n_active - 1] (which just finished Pass 1!)
        LoopDBlockMeta next_blk{};
        draft_next_block_from_pass1(eng, slot_id, active[n_active - 1], n_mask_ran, target_k,
                                    token_budget - total_emitted, next_blk, old_blk.ring, st);
        // Shift pipeline left seamlessly: active[1..T-1] -> active[0..T-2], active[T-1] = next_blk
        for (int32_t i = 0; i < target_T - 1; ++i) active[i] = active[i + 1];
        run_prelude_for_block(eng, slot_id, next_blk, env_fb, st);
        active[target_T - 1] = next_blk;
        continue;
      }

      // ---- Case 2: Full Block Accept, Seam Mismatch, BUT Early-Exit Fallback Branch HIT! ----
      if (!intra_mismatch && m_acc == old_blk.len && env_fb &&
          fb_ring[active[1].ring].valid && y_star == fb_ring[active[1].ring].tok) {
        stat_full_accepts += 1;
        stat_fb_hits      += 1;
        pos_commit = new_pos_commit;
        const int32_t r1 = active[1].ring;
        // Promote pre-computed fallback branch (100% preserves Pass 1..T-1 work, ZERO recompute!)
        promote_fallback_state(eng, slot_id, r1, target_T, st);
        // Active[0] becomes the promoted 1-token block (already completed Pass 1..T-1, ready for Pass T!)
        LoopDBlockMeta promoted{};
        promoted.ring      = r1;
        promoted.pos0      = new_pos_commit;
        promoted.len       = 1;
        promoted.toks[0]   = y_star;
        promoted.fb_active = false;
        promoted.fb_tok    = -1;
        fb_ring[r1].valid  = false;
        // Draft a fresh successor block from the promoted token's Pass-1 state and fill remaining stages
        active[0] = promoted;
        n_active  = 1;
        // Immediately run Pass T + Coda on promoted block (or pipeline if we draft a successor first):
        // Draft successor from promoted's Pass-1 L27 state (d_ring_s_first[r1]) so pipeline stays full!
        LoopDBlockMeta succ{};
        draft_next_block_from_pass1(eng, slot_id, active[0], /*n_mask_ran=*/0, target_k,
                                    token_budget - total_emitted, succ, old_blk.ring, st);
        run_prelude_for_block(eng, slot_id, succ, env_fb, st);
        active[1] = succ;
        n_active  = 2;
        if (target_T >= 3) {
          // For T=3, active[0] has ALREADY completed Pass 1 & Pass 2 (ready for Pass 3 = target_T - 1!),
          // while active[1] is ready for Pass 1. Run active[0] Pass 3 + Coda on next tick? Wait:
          // active[0] needs pass_idx = 2, active[1] needs pass_idx = 0!
          // Cleanest 100% exact path for T=3 fallback hit: immediately finish active[0]'s Pass 3 + Coda
          // (only 16L + 12L = 28L for 1 token, skipping ALL 44L of Prelude + Pass 1 + Pass 2!), emit its
          // exact token y_fb_next, then seamlessly re-seed from y_fb_next if it disagrees with succ.toks[0]!
          // Wait: even better, let's handle T=3 promoted block right here cleanly so `pass_idx = n_active - 1 - i`
          // ALWAYS holds invariant!
          LoopDCrossDepthCtx fb_cd{};
          fb_cd.target_T = target_T; fb_cd.slot_id = slot_id; fb_cd.n_stages = 1; fb_cd.total_M = 1;
          fb_cd.d_stage_pos = d_stage_pos; fb_cd.d_stage_slot = d_stage_slot; fb_cd.force_exact_f32 = env_exact_f32;
          fb_cd.stages[0].row_off = 0; fb_cd.stages[0].count = 1; fb_cd.stages[0].pass_idx = target_T - 1;
          fb_cd.stages[0].start_pos = promoted.pos0; fb_cd.stages[0].stage_kind = LOOPD_STAGE_MAIN;
          fb_cd.stages[0].d_anchor = d_ring_anchor[r1]; fb_cd.stages[0].d_s_prev = d_ring_s_prev[r1]; fb_cd.stages[0].d_s_first = d_ring_s_first[r1];
          CUDA_CHECK(cudaMemcpyAsync(d_stage_pos,  &promoted.pos0, sizeof(int32_t), cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(d_stage_slot, &slot_id,       sizeof(int32_t), cudaMemcpyHostToDevice, st));
          eng->enqueue_cuda_forward_batch(
              1, 2, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr,
              target_T, nullptr, 7, nullptr, 0, &fb_cd);
          eng->h_b_slot_ids_pinned[0] = slot_id; eng->h_b_pos_pinned[0] = promoted.pos0;
          eng->h_ver_row_draft_tok[0] = -1;
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,      eng->h_b_pos_pinned,      sizeof(int32_t), cudaMemcpyHostToDevice, st));
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ver_row_draft_tok, eng->h_ver_row_draft_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st));
          eng->enqueue_cuda_forward_batch(
              1, 4, false, false, true, 1, 0, false, 0, nullptr, nullptr, -1, nullptr, nullptr, nullptr,
              target_T, nullptr, 5);
          k_spec_verify_logits_batch<<<1, 256, 0, st>>>(
              eng->d_logits, eng->cfg.vocab, 1, 1, nullptr, nullptr, eng->d_slot_spec_params,
              eng->d_ver_row_draft_tok, nullptr, nullptr, nullptr,
              eng->d_ver_accepted, eng->d_ver_corr_tok, nullptr, nullptr, nullptr,
              eng->d_ver_noeos_tok, nullptr, 0, 0, nullptr, nullptr, nullptr);
          int32_t y_fb = 0;
          CUDA_CHECK(cudaMemcpyAsync(&y_fb, eng->d_ver_corr_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
          CUDA_CHECK(cudaStreamSynchronize(st));
          out_toks[total_emitted++] = y_fb;
          stat_committed += 1;
          pos_commit = promoted.pos0 + 1;
          if (eng->cfg.suffix_lookup && static_cast<size_t>(slot_id) < eng->slot_suffix_caches.size()) {
            eng->slot_suffix_caches[static_cast<size_t>(slot_id)].push_token(y_fb);
          }
          if (total_emitted >= token_budget || is_eos_tok(y_fb) || (stop_on_think_close && y_fb == kTokThinkClose)) {
            // Undo succ's Prelude L0..11 so Pass-0 is cleanly at pos_commit!
            stash_or_restore_pass0(eng, slot_id, succ.ring, pos_commit, true, true, st);
            eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[succ.ring].hist_len);
            CUDA_CHECK(cudaStreamSynchronize(st));
            ended_cleanly = true;
            break;
          }
          if (y_fb == succ.toks[0]) {
            // Even succ's Prelude was a hit!! Keep succ as active[0] (n_active=1)!
            active[0] = succ;
            n_active  = 1;
          } else {
            stash_or_restore_pass0(eng, slot_id, succ.ring, pos_commit, true, true, st);
            eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[succ.ring].hist_len);
            seed_pipeline(y_fb, pos_commit);
          }
        }
        continue;
      }

      // ---- Case 3: Unmatched Mismatch -> 100% Bit-Exact Restore + Re-Seed from y_star! ----
      stat_replays += 1;
      if (!intra_mismatch && m_acc == old_blk.len) {
        // Seam mismatch: Pass T (ep = target_T - 2) and Coda are ALREADY at exact new_pos_commit!
        // Restore Pass 0..T-2 back to exact new_pos_commit from active[1]'s pre-execution snapshots!
        const int32_t r1 = active[1].ring;
        stash_or_restore_pass0(eng, slot_id, r1, new_pos_commit, /*prelude_only=*/false, /*is_restore=*/true, st);
        eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[r1].hist_len);
        for (int32_t ep = 0; ep < target_T - 2; ++ep) {
          stash_or_restore_extra(eng, slot_id, ep, r1, new_pos_commit, /*is_restore=*/true, st);
        }
      } else {
        // Intra-block mismatch (1 <= m_acc < old_blk.len):
        // Restore ALL passes (0..T-1) + Coda to old_blk.pos0, then replay exact m_acc accepted tokens!
        stash_or_restore_pass0(eng, slot_id, old_blk.ring, old_blk.pos0, /*prelude_only=*/false, /*is_restore=*/true, st);
        for (int32_t ep = 0; ep < target_T - 1; ++ep) {
          stash_or_restore_extra(eng, slot_id, ep, old_blk.ring, old_blk.pos0, /*is_restore=*/true, st);
        }
        stash_or_restore_coda(eng, slot_id, snap_coda, old_blk.pos0, /*is_restore=*/true, st);
        eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[old_blk.ring].hist_len);

        for (int32_t j = 0; j < m_acc; ++j) eng->h_step_toks_pinned[j] = old_blk.toks[j];
        eng->h_b_pos_pinned[0] = old_blk.pos0;
        if (ple_dim > 0) {
          eng->lookup_ple_batch_slots(1, m_acc, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
          CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned,
                                     static_cast<size_t>(m_acc) * ple_dim * sizeof(float), cudaMemcpyHostToDevice, st));
        }
        CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, static_cast<size_t>(m_acc) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, st));
        eng->enqueue_cuda_forward_batch(
            m_acc, /*lm_mode=*/2, /*save_ver=*/false, false, true, m_acc, 0, false, 0,
            nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*loop_half_mode=*/0);
      }
      pos_commit = new_pos_commit;
      seed_pipeline(y_star, pos_commit);
    }

    // If the loop exited via tick limit or max_context guard (not hit_stop), restore
    // speculative Pass 0..(n_active-3) states cleanly back to exact pos_commit!
    if (!ended_cleanly && n_active > 0) {
      const int32_t r0 = active[0].ring;
      stash_or_restore_pass0(eng, slot_id, r0, pos_commit, /*prelude_only=*/false, /*is_restore=*/true, st);
      eng->slot_tok_hists[static_cast<size_t>(slot_id)].resize(snap_p0[r0].hist_len);
      for (int32_t ep = 0; ep <= n_active - 3; ++ep) {
        stash_or_restore_extra(eng, slot_id, ep, r0, pos_commit, /*is_restore=*/true, st);
      }
      CUDA_CHECK(cudaStreamSynchronize(st));
    }

    if (out_eos_saves) *out_eos_saves = total_eos_saves;
    if (env_verify > 0) {
      float h_ex[CH_COUNT]{}, h_tl[CH_COUNT]{};
      eng->fetch_telemetry(h_ex, h_tl);
      float ex_tot = 0.0f;
      for (int c = 0; c < CH_COUNT; ++c) ex_tot += h_ex[c];
      fprintf(stderr,
              "[STRATA-LOOPD-VERIFY] T=%d k=%d emitted=%d pos_commit=%d unsafe_excess=%.6f ldra=%d (%s)\n",
              target_T, target_k, total_emitted, pos_commit, ex_tot,
              eng->loopd_lora.loaded ? 1 : 0, (ex_tot == 0.0f) ? "PASS" : "WARN");
    }
    if (env_stats > 0) {
      fprintf(stderr,
              "[STRATA-LOOPD] T=%d k=%d emitted=%d ticks=%lld full_acc=%lld seam_hits=%lld fb_hits=%lld replays=%lld ldra_drafts=%lld (%.2f tok/tick)\n",
              target_T, target_k, total_emitted,
              static_cast<long long>(stat_ticks), static_cast<long long>(stat_full_accepts),
              static_cast<long long>(stat_seam_hits), static_cast<long long>(stat_fb_hits),
              static_cast<long long>(stat_replays), static_cast<long long>(stat_ldra_drafts),
              (stat_ticks > 0) ? (static_cast<double>(stat_committed) / static_cast<double>(stat_ticks)) : 0.0);
    }
    return total_emitted;
  }

  // ---- Standalone Parity Verifier (STRATA_LOOPD_VERIFY=1 / strata_test_loopd_parity) ----
  // Prefills identical prompt on slot_id, runs standard T-pass AR decoding for `n_steps`,
  // then resets & prefills identical prompt and runs StrataLoopDPipeline for `n_steps`.
  // Verifies 100.000% bitwise-identical greedy token sequence AND unsafe_excess_total == 0.0!
  // Returns 0 on exact PASS, >0 = number of mismatched tokens, <0 = setup error.
  int32_t eval_parity(
      Qwen38Engine* eng, int32_t slot_id,
      const int32_t* prompt_toks, int32_t n_prompt,
      int32_t n_steps, int32_t target_T,
      int32_t* out_ref_toks, int32_t* out_pipe_toks,
      float* out_unsafe_excess) {
    if (!eng || !prompt_toks || n_prompt <= 0 || n_steps <= 0) return -1;
    if (!eng->cfg.use_cuda || !eng->loop_pack.loaded) return -2;
    if (slot_id < 0 || slot_id >= eng->batch_pool_cap) return -3;
    if (target_T < 2 || target_T > eng->loop_pack.max_passes) return -4;
    if (!ensure_init(eng)) return -5;

    const int32_t orig_T = eng->get_slot_loop_passes(slot_id);
    eng->set_slot_loop_passes(slot_id, target_T);
    const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;
    const int32_t tok_off[2] = {0, n_prompt};
    const int32_t start_p0   = 0;

    // 1. Reference standard T-pass AR decode (M=1 step-by-step)
    int32_t first_ref = 0;
    if (eng->cuda_slot_prefill_batch(1, &slot_id, prompt_toks, tok_off, &start_p0, &first_ref, nullptr) <= 0) {
      eng->set_slot_loop_passes(slot_id, orig_T);
      return -7;
    }
    std::vector<int32_t> ref_toks(static_cast<size_t>(n_steps), -1);
    ref_toks[0] = first_ref;
    int32_t cur = first_ref;
    int32_t pos = n_prompt;
    eng->h_b_slot_ids_pinned[0] = slot_id;
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    for (int32_t i = 1; i < n_steps; ++i) {
      eng->h_step_toks_pinned[0] = cur;
      eng->h_b_pos_pinned[0]     = pos;
      if (ple_dim > 0) {
        eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
        CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned, static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
      eng->enqueue_cuda_forward_batch(
          1, /*lm_mode=*/0, /*save_ver=*/false, false, true, 1, 0, false, 0,
          nullptr, nullptr, -1, nullptr, nullptr, nullptr, target_T, nullptr, /*loop_half_mode=*/0);
      CUDA_CHECK(cudaMemcpyAsync(&cur, eng->d_next_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
      CUDA_CHECK(cudaStreamSynchronize(eng->stream));
      ref_toks[static_cast<size_t>(i)] = cur;
      pos += 1;
    }

    // 2. LoopD Cross-Depth Pipeline decode on identical prompt (zero telemetry first!)
    if (eng->d_excess) CUDA_CHECK(cudaMemsetAsync(eng->d_excess, 0, CH_COUNT * sizeof(float), eng->stream));
    if (eng->d_tail)   CUDA_CHECK(cudaMemsetAsync(eng->d_tail,   0, CH_COUNT * sizeof(float), eng->stream));
    int32_t first_pipe = 0;
    if (eng->cuda_slot_prefill_batch(1, &slot_id, prompt_toks, tok_off, &start_p0, &first_pipe, nullptr) <= 0) {
      eng->set_slot_loop_passes(slot_id, orig_T);
      return -8;
    }
    std::vector<int32_t> pipe_toks(static_cast<size_t>(n_steps), -1);
    pipe_toks[0] = first_pipe;
    if (n_steps > 1) {
      stat_ticks = stat_committed = stat_full_accepts = stat_seam_hits = stat_fb_hits = stat_replays = stat_ldra_drafts = 0;
      SlotSpecParams sp{};
      sp.temp = 0.0f;
      sp.top_p = 1.0f;
      sp.accept_top_k = 1;
      sp.grammar_row_base = -1;
      int32_t eos_dummy = -1;
      int32_t eos_saves = 0;
      const int32_t got = run_burst(
          eng, slot_id, first_pipe, n_prompt, n_steps * 2, n_steps - 1,
          &sp, &eos_dummy, 0, /*ignore_eos=*/1, /*block_premature_eos=*/0,
          pipe_toks.data() + 1, &eos_saves);
      if (got < n_steps - 1) {
        eng->set_slot_loop_passes(slot_id, orig_T);
        return -6;
      }
    }

    // 3. Compare token-by-token + check NeuTR unsafe_excess_total == 0.0
    int32_t mismatches = 0;
    for (int32_t i = 0; i < n_steps; ++i) {
      if (out_ref_toks)  out_ref_toks[i]  = ref_toks[static_cast<size_t>(i)];
      if (out_pipe_toks) out_pipe_toks[i] = pipe_toks[static_cast<size_t>(i)];
      if (ref_toks[static_cast<size_t>(i)] != pipe_toks[static_cast<size_t>(i)]) {
        if (mismatches < 8) {
          fprintf(stderr, "[STRATA-LOOPD-PARITY] MISMATCH step=%d ref=%d pipe=%d\n",
                  i, ref_toks[static_cast<size_t>(i)], pipe_toks[static_cast<size_t>(i)]);
        }
        ++mismatches;
      }
    }
    float h_ex[CH_COUNT]{}, h_tl[CH_COUNT]{};
    eng->fetch_telemetry(h_ex, h_tl);
    float ex_tot = 0.0f;
    for (int c = 0; c < CH_COUNT; ++c) ex_tot += h_ex[c];
    if (out_unsafe_excess) *out_unsafe_excess = ex_tot;
    eng->set_slot_loop_passes(slot_id, orig_T);
    fprintf(stderr, "[STRATA-LOOPD-PARITY] T=%d steps=%d mismatches=%d unsafe_excess_total=%.6f (%s)\n",
            target_T, n_steps, mismatches, ex_tot,
            (mismatches == 0 && ex_tot == 0.0f) ? "PASS 100.000% BIT-EXACT" : "FAIL");
    return mismatches;
  }
};

// -----------------------------------------------------------------------------
// Track-2 Teacher Extractor: strata_extract_loopd_teacher()
// Runs exact T-pass (default T=3) greedy rollout on slot 0 and exports:
//   - out_rollout_toks[n_gen]                    : exact T-pass greedy tokens
//   - out_topk_ids[n_gen, top_k]                 : exact teacher top-K token IDs
//   - out_topk_probs[n_gen, top_k]               : exact teacher top-K softmax probs
//   - out_p1_anchor_f16[n_gen, hc_dim]           : exact L11 Prelude anchor (FP16)
//   - out_p1_s0_f16[n_gen, hc_dim]               : exact Pass-1 L27 hidden state (FP16)
//   - out_pT_hfinal_f16[n_gen, hidden]           : exact Pass-T pre-lm_head hidden (FP16)
// -----------------------------------------------------------------------------
static inline int32_t loopd_extract_teacher(
    Qwen38Engine* eng,
    const int32_t* prompt_toks, int32_t n_prompt,
    int32_t n_gen, int32_t target_T, int32_t top_k,
    int32_t*  out_rollout_toks,
    int32_t*  out_topk_ids,
    float*    out_topk_probs,
    uint16_t* out_p1_anchor_f16,
    uint16_t* out_p1_s0_f16,
    uint16_t* out_pT_hfinal_f16) {
  if (!eng || !prompt_toks || n_prompt <= 0 || n_gen <= 0 || !out_rollout_toks) return -1;
  if (!eng->cfg.use_cuda || !eng->loop_pack.loaded) return -2;
  if (eng->batch_pool_cap <= 0) {
    eng->ensure_cuda_batch_pool(1);
    if (eng->batch_pool_cap <= 0) return -3;
  }
  const int32_t slot_id = 0;
  const int32_t eff_T = eng->loop_pack.clamp_passes((target_T >= 2) ? target_T : 3);
  const int32_t K = std::max<int32_t>(1, std::min<int32_t>(64, top_k));
  const int32_t H = eng->cfg.hidden;
  const int32_t hc_dim = eng->cfg.hc_count * H;
  const int32_t ple_dim = (eng->cfg.ple_layer_id >= 0) ? (eng->cfg.ple_n_heads * eng->cfg.ple_head_dim) : 0;

  const int32_t orig_T = eng->get_slot_loop_passes(slot_id);
  eng->set_slot_loop_passes(slot_id, eff_T);

  int32_t* d_tk_ids = nullptr;
  float*   d_tk_prb = nullptr;
  if (cudaMalloc(&d_tk_ids, static_cast<size_t>(K) * sizeof(int32_t)) != cudaSuccess ||
      cudaMalloc(&d_tk_prb, static_cast<size_t>(K) * sizeof(float))   != cudaSuccess) {
    if (d_tk_ids) cudaFree(d_tk_ids);
    if (d_tk_prb) cudaFree(d_tk_prb);
    eng->set_slot_loop_passes(slot_id, orig_T);
    return -4;
  }

  std::vector<float> tmp_hc(static_cast<size_t>(hc_dim));
  std::vector<float> tmp_h(static_cast<size_t>(H));
  auto f32_to_f16_host = [](const float* src, uint16_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) dst[i] = fp32_to_fp16_bits(src[i]);
  };

  int32_t cur = 0;
  const int32_t tok_off[2] = {0, n_prompt};
  const int32_t start_p0   = 0;
  if (eng->cuda_slot_prefill_batch(1, &slot_id, prompt_toks, tok_off, &start_p0, &cur, nullptr) <= 0) {
    cudaFree(d_tk_ids);
    cudaFree(d_tk_prb);
    eng->set_slot_loop_passes(slot_id, orig_T);
    return -5;
  }
  int32_t pos = n_prompt;
  eng->h_b_slot_ids_pinned[0] = slot_id;
  CUDA_CHECK(cudaMemcpyAsync(eng->d_b_slot_ids, eng->h_b_slot_ids_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));

  int32_t produced = 0;
  for (int32_t i = 0; i < n_gen && pos + 2 < eng->cfg.max_context; ++i) {
    eng->h_step_toks_pinned[0] = cur;
    eng->h_b_pos_pinned[0]     = pos;
    if (ple_dim > 0) {
      eng->lookup_ple_batch_slots(1, 1, &slot_id, eng->h_step_toks_pinned, eng->h_ple_emb_pinned);
      CUDA_CHECK(cudaMemcpyAsync(eng->d_ple_emb, eng->h_ple_emb_pinned, static_cast<size_t>(ple_dim) * sizeof(float), cudaMemcpyHostToDevice, eng->stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(eng->d_step_toks, eng->h_step_toks_pinned, sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(eng->d_b_pos,     eng->h_b_pos_pinned,     sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream));
    // Exact full T-pass forward (lm_mode = 4 -> leaves d_logits [vocab], d_mixed [H], loop_pack.d_anchor/d_s_first!)
    eng->enqueue_cuda_forward_batch(
        1, /*lm_mode=*/4, /*save_ver=*/false, false, true, 1, 0, false, 0,
        nullptr, nullptr, -1, nullptr, nullptr, nullptr, eff_T, nullptr, /*loop_half_mode=*/0);
    k_loopd_logits_topk_probs<<<1, 256, 0, eng->stream>>>(eng->d_logits, eng->cfg.vocab, 1, K, d_tk_ids, d_tk_prb);

    int32_t h_ids[64]{};
    float   h_prb[64]{};
    CUDA_CHECK(cudaMemcpyAsync(h_ids, d_tk_ids, static_cast<size_t>(K) * sizeof(int32_t), cudaMemcpyDeviceToHost, eng->stream));
    CUDA_CHECK(cudaMemcpyAsync(h_prb, d_tk_prb, static_cast<size_t>(K) * sizeof(float),   cudaMemcpyDeviceToHost, eng->stream));
    if (out_p1_anchor_f16 && eng->loop_pack.d_anchor) {
      CUDA_CHECK(cudaMemcpyAsync(tmp_hc.data(), eng->loop_pack.d_anchor, static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost, eng->stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(eng->stream));

    if (out_p1_anchor_f16 && eng->loop_pack.d_anchor) {
      f32_to_f16_host(tmp_hc.data(), out_p1_anchor_f16 + static_cast<size_t>(i) * hc_dim, static_cast<size_t>(hc_dim));
    }
    if (out_p1_s0_f16) {
      const float* p1_src = (eff_T >= 3 && eng->loop_pack.d_s_first) ? eng->loop_pack.d_s_first : eng->loop_pack.d_s_prev;
      if (p1_src) {
        CUDA_CHECK(cudaMemcpy(tmp_hc.data(), p1_src, static_cast<size_t>(hc_dim) * sizeof(float), cudaMemcpyDeviceToHost));
        f32_to_f16_host(tmp_hc.data(), out_p1_s0_f16 + static_cast<size_t>(i) * hc_dim, static_cast<size_t>(hc_dim));
      }
    }
    if (out_pT_hfinal_f16 && eng->d_mixed) {
      CUDA_CHECK(cudaMemcpy(tmp_h.data(), eng->d_mixed, static_cast<size_t>(H) * sizeof(float), cudaMemcpyDeviceToHost));
      f32_to_f16_host(tmp_h.data(), out_pT_hfinal_f16 + static_cast<size_t>(i) * H, static_cast<size_t>(H));
    }
    if (out_topk_ids)   memcpy(out_topk_ids   + static_cast<size_t>(i) * K, h_ids, static_cast<size_t>(K) * sizeof(int32_t));
    if (out_topk_probs) memcpy(out_topk_probs + static_cast<size_t>(i) * K, h_prb, static_cast<size_t>(K) * sizeof(float));

    const int32_t next_tok = h_ids[0];
    out_rollout_toks[i] = next_tok;
    cur = next_tok;
    pos += 1;
    produced += 1;
  }

  cudaFree(d_tk_ids);
  cudaFree(d_tk_prb);
  eng->set_slot_loop_passes(slot_id, orig_T);
  return produced;
}

}  // namespace strata

#endif  // defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)

#endif  // STRATA_LOOPD_PIPELINE_IMPL && !STRATA_LOOPD_IMPL_H
