// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_pdl_attn.cuh (inside namespace glimmer_pdl_attn).
// =============================================================================
// STAGE 4: 1-Wave PDL RMSNorm (<0.5 us/L) Consuming Precomputed `partial_sum_sq`
//          + Deterministic Standalone Reference Oracle (0 ULP Bit-Exact!)
// =============================================================================

static inline int32_t choose_1wave_rmsnorm_tiles_per_row(int32_t M, int32_t D) {
  const int32_t max_blk512 = std::max<int32_t>(1, (D + 511) / 512);  // 13 for H=6656
  const auto& hw = glimmer_hw::glimmer_device_profile();
  // Keep total CTAs <= 2 * effective_sms (strictly 1 occupancy wave at 64 threads/CTA!)
  const int32_t per_row = std::max<int32_t>(1, (hw.effective_sms() * 2) / std::max<int32_t>(1, M));
  return std::min<int32_t>(max_blk512, per_row);
}

// Stage 4a: 1-Wave PDL RMSNorm consuming precomputed chunk-64 `partial_sum_sq[M, n_chunks]`!
//   Grid: dim3(tiles_per_row, M), Block: 64 threads (2 warps, 512 elements per uint4 pass!)
//   SMEM = 516 B (s_p[128] + s_inv), < 28 regs, 0B spills, 0 ULP vs standalone deterministic RMSNorm!
template <glimmer_attn::NormMode MODE, bool USE_PDL>
__global__ __launch_bounds__(64, 8)
void k_pdl_rmsnorm_1wave(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ partial_sum_sq,
    __nv_bfloat16* __restrict__ y_bf16,
    __half* __restrict__ pre_f16_out,
    float* __restrict__ y_f32_opt,
    int32_t M,
    int32_t D,
    int32_t n_chunks,
    float eps) {
  const int32_t tile_id = blockIdx.x;
  const int32_t row     = blockIdx.y;
  const int32_t tid     = threadIdx.x;  // 0..63
  if (row >= M || n_chunks <= 0 || n_chunks > kMaxNormChunks || (D & 63) != 0) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  __shared__ float s_p[kMaxNormChunks];
  __shared__ float s_inv;

  if constexpr (USE_PDL) ptx::pdl_wait();

  const float* p_row = partial_sum_sq + static_cast<int64_t>(row) * n_chunks;
  for (int32_t c = tid; c < n_chunks; c += 64) {
    s_p[c] = __ldg(p_row + c);
  }
  __syncthreads();

  if (tid == 0) {
    const float tot = ptx::reduce_canonical_chunks_f32(s_p, n_chunks);
    s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
  __nv_bfloat16* y_row       = y_bf16 + static_cast<int64_t>(row) * D;
  __half* f16_row            = pre_f16_out ? (pre_f16_out + static_cast<int64_t>(row) * D) : nullptr;
  float* f32_row             = y_f32_opt ? (y_f32_opt + static_cast<int64_t>(row) * D) : nullptr;

  const int32_t n_blk512 = (D + 511) >> 9;
  const int32_t n_vec    = D >> 3;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4* y4       = reinterpret_cast<uint4*>(y_row);
  uint4* f16_4    = reinterpret_cast<uint4*>(f16_row);

  for (int32_t blk = tile_id; blk < n_blk512; blk += static_cast<int32_t>(gridDim.x)) {
    const int32_t vec_idx = (blk << 6) + tid;  // 64 uint4s = 512 BF16 elems!
    if (vec_idx < n_vec) {
      const uint4 xv = __ldg(x4 + vec_idx);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      uint4 wv;
      if constexpr (MODE != glimmer_attn::NormMode::UNWEIGHTED) {
        wv = __ldg(w4 + vec_idx);
      }
      const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
      uint4 yv;
      __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
      uint4 f16v;
      __half2* f16b = reinterpret_cast<__half2*>(&f16v);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 fx = __bfloat1622float2(xb[k]);
        if constexpr (MODE == glimmer_attn::NormMode::UNWEIGHTED) {
          fx.x *= inv;
          fx.y *= inv;
        } else if constexpr (MODE == glimmer_attn::NormMode::CENTERED) {
          const float2 fw = __bfloat1622float2(wb[k]);
          fx.x = (fx.x * inv) * (1.0f + fw.x);
          fx.y = (fx.y * inv) * (1.0f + fw.y);
        } else {
          const float2 fw = __bfloat1622float2(wb[k]);
          fx.x = (fx.x * inv) * fw.x;
          fx.y = (fx.y * inv) * fw.y;
        }
        if (f32_row != nullptr) {
          const int32_t el = (vec_idx << 3) + (k << 1);
          f32_row[el + 0] = fx.x;
          f32_row[el + 1] = fx.y;
        }
        const __nv_bfloat162 b2 = __float22bfloat162_rn(fx);
        yb[k] = b2;
        if (f16_4 != nullptr) f16b[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2);
      }
      y4[vec_idx] = yv;
      if (f16_4 != nullptr) f16_4[vec_idx] = f16v;
    }
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Stage 4b: Glimmer 1.5 PostNorm + Residual + PreNorm consuming Stage-3 `partial_sum_sq_sub`!
//   Eliminates the ENTIRE Pass-1 DRAM read + SMEM staging of `sub_out`!
//   Reads `sub_out` ONCE (applying post_attn_ln + residual add + canonical chunk-64
//   sum_sq_pre simultaneously!), then applies `pre_ffn_ln`!
//   Aliasing-safe: supports BOTH out-of-place AND in-place `res_in == res_out`!
template <bool PRE_IS_CENTERED, bool USE_PDL>
__global__ __launch_bounds__(256, 3)
void k_pdl_postnorm_res_prenorm_1wave(
    const __nv_bfloat16* __restrict__ sub_out,
    const float* __restrict__ partial_sum_sq_sub,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* __restrict__ w_post,
    const __nv_bfloat16* __restrict__ w_pre,
    __nv_bfloat16* res_out,
    __nv_bfloat16* __restrict__ pre_bf16_out,
    __half* __restrict__ pre_f16_out,
    int32_t M,
    int32_t D,
    int32_t n_chunks,
    float eps_post,
    float eps_pre) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;  // 0..255
  if (row >= M || n_chunks <= 0 || n_chunks > kMaxNormChunks || (D & 63) != 0) {
    if constexpr (USE_PDL) ptx::pdl_launch_dependents();
    return;
  }

  extern __shared__ __align__(16) __nv_bfloat16 s_res[];
  __shared__ float s_p[kMaxNormChunks];
  __shared__ float s_scalar;

  if constexpr (USE_PDL) ptx::pdl_wait();

  // 1) Immediately compute inv_post from Stage-3 precomputed `partial_sum_sq_sub` (0 Pass-1 read!)
  const float* p_row = partial_sum_sq_sub + static_cast<int64_t>(row) * n_chunks;
  if (tid < n_chunks) {
    s_p[tid] = __ldg(p_row + tid);
  }
  __syncthreads();
  if (tid == 0) {
    const float tot_post = ptx::reduce_canonical_chunks_f32(s_p, n_chunks);
    s_scalar = rsqrtf(tot_post / static_cast<float>(D) + eps_post);
  }
  __syncthreads();
  const float inv_post = s_scalar;

  // 2) Single pass: PostNorm(sub_out) + res_in -> res_out (+ stage in SMEM) + canonical chunk-64 sum_sq_pre
  const int32_t n_vec = D >> 3;
  const uint4* sub4  = reinterpret_cast<const uint4*>(sub_out + static_cast<int64_t>(row) * D);
  const uint4* rin4  = reinterpret_cast<const uint4*>(res_in  + static_cast<int64_t>(row) * D);
  const uint4* wp4   = reinterpret_cast<const uint4*>(w_post);
  const uint4* wpre4 = reinterpret_cast<const uint4*>(w_pre);
  uint4* rout4       = reinterpret_cast<uint4*>(res_out + static_cast<int64_t>(row) * D);
  uint4* sres4       = reinterpret_cast<uint4*>(s_res);

  for (int32_t c = tid; c < n_chunks; c += 256) {
    // 1 chunk = 64 elements = 8 uint4s -> compute exact 6-level binary tree sum_sq_pre!
    float s8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int32_t vi = (c << 3) + j;
      const uint4 sv  = __ldg(sub4 + vi);
      const uint4 wpv = __ldg(wp4  + vi);
      const uint4 rv  = rin4[vi];  // aliasing-safe load (supports res_in == res_out)
      const __nv_bfloat162* sb  = reinterpret_cast<const __nv_bfloat162*>(&sv);
      const __nv_bfloat162* wpb = reinterpret_cast<const __nv_bfloat162*>(&wpv);
      const __nv_bfloat162* rb  = reinterpret_cast<const __nv_bfloat162*>(&rv);
      uint4 out_rv;
      __nv_bfloat162* orb = reinterpret_cast<__nv_bfloat162*>(&out_rv);
      float p2[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fs = __bfloat1622float2(sb[k]);
        const float2 fw = __bfloat1622float2(wpb[k]);
        const float2 fr = __bfloat1622float2(rb[k]);
        const __nv_bfloat162 post_b2 = __floats2bfloat162_rn(
            (fs.x * inv_post) * (1.0f + fw.x),
            (fs.y * inv_post) * (1.0f + fw.y));
        const float2 fp = __bfloat1622float2(post_b2);
        const __nv_bfloat162 res_b2 = __floats2bfloat162_rn(fr.x + fp.x, fr.y + fp.y);
        orb[k] = res_b2;
        const float2 fn = __bfloat1622float2(res_b2);
        p2[k] = __fadd_rn(__fmul_rn(fn.x, fn.x), __fmul_rn(fn.y, fn.y));
      }
      rout4[vi] = out_rv;
      sres4[vi] = out_rv;
      s8[j] = __fadd_rn(__fadd_rn(p2[0], p2[1]), __fadd_rn(p2[2], p2[3]));
    }
    const float q0 = __fadd_rn(__fadd_rn(s8[0], s8[1]), __fadd_rn(s8[2], s8[3]));
    const float q1 = __fadd_rn(__fadd_rn(s8[4], s8[5]), __fadd_rn(s8[6], s8[7]));
    s_p[c] = __fadd_rn(q0, q1);
  }
  __syncthreads();

  if (tid == 0) {
    const float tot_pre = ptx::reduce_canonical_chunks_f32(s_p, n_chunks);
    s_scalar = rsqrtf(tot_pre / static_cast<float>(D) + eps_pre);
  }
  __syncthreads();
  const float inv_pre = s_scalar;

  uint4* pre4    = pre_bf16_out ? reinterpret_cast<uint4*>(pre_bf16_out + static_cast<int64_t>(row) * D) : nullptr;
  uint4* pref164 = pre_f16_out  ? reinterpret_cast<uint4*>(pre_f16_out  + static_cast<int64_t>(row) * D) : nullptr;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 rv = sres4[i];
    const uint4 wv = __ldg(wpre4 + i);
    const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&rv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 pv;
    __nv_bfloat162* pb = reinterpret_cast<__nv_bfloat162*>(&pv);
    uint4 f16v;
    __half2* f16b = reinterpret_cast<__half2*>(&f16v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fr = __bfloat1622float2(rb[k]);
      const float2 fw = __bfloat1622float2(wb[k]);
      float vx, vy;
      if constexpr (PRE_IS_CENTERED) {
        vx = (fr.x * inv_pre) * (1.0f + fw.x);
        vy = (fr.y * inv_pre) * (1.0f + fw.y);
      } else {
        vx = (fr.x * inv_pre) * fw.x;
        vy = (fr.y * inv_pre) * fw.y;
      }
      const __nv_bfloat162 b2 = __floats2bfloat162_rn(vx, vy);
      pb[k] = b2;
      if (pref164 != nullptr) f16b[k] = glimmer_attn::bf16x2_to_f16x2_clamped(b2);
    }
    if (pre4 != nullptr)    pre4[i]    = pv;
    if (pref164 != nullptr) pref164[i] = f16v;
  }

  if constexpr (USE_PDL) ptx::pdl_launch_dependents();
}

// Standalone Deterministic Chunk-64 Pairwise+Ascending RMSNorm Oracle:
//   Computes the EXACT 6-level binary tree on every 64-element chunk + exact
//   13x8 canonical reduction -> provably 0 ULP bit-identical to Stage 3 + Stage 4!
template <glimmer_attn::NormMode MODE>
__global__ __launch_bounds__(128, 4)
void k_det_rmsnorm_standalone(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y_bf16,
    float* __restrict__ y_f32_opt,
    int32_t M,
    int32_t D,
    float eps) {
  const int32_t row = blockIdx.x;
  const int32_t tid = threadIdx.x;  // 0..127
  const int32_t n_chunks = D / kNormChunkSize;
  if (row >= M || n_chunks <= 0 || n_chunks > kMaxNormChunks || (D & 63) != 0) return;

  __shared__ float s_p[kMaxNormChunks];
  __shared__ float s_inv;

  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
  for (int32_t c = tid; c < n_chunks; c += 128) {
    float s8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint4 xv = __ldg(x4 + (c << 3) + j);
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      float p2[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fx = __bfloat1622float2(xb[k]);
        p2[k] = __fadd_rn(__fmul_rn(fx.x, fx.x), __fmul_rn(fx.y, fx.y));
      }
      s8[j] = __fadd_rn(__fadd_rn(p2[0], p2[1]), __fadd_rn(p2[2], p2[3]));
    }
    const float q0 = __fadd_rn(__fadd_rn(s8[0], s8[1]), __fadd_rn(s8[2], s8[3]));
    const float q1 = __fadd_rn(__fadd_rn(s8[4], s8[5]), __fadd_rn(s8[6], s8[7]));
    s_p[c] = __fadd_rn(q0, q1);
  }
  __syncthreads();
  if (tid == 0) {
    const float tot = ptx::reduce_canonical_chunks_f32(s_p, n_chunks);
    s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = s_inv;

  const int32_t n_vec = D >> 3;
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  uint4* y4       = reinterpret_cast<uint4*>(y_bf16 + static_cast<int64_t>(row) * D);
  float* f32_row  = y_f32_opt ? (y_f32_opt + static_cast<int64_t>(row) * D) : nullptr;
  for (int32_t i = tid; i < n_vec; i += 128) {
    const uint4 xv = __ldg(x4 + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    uint4 wv;
    if constexpr (MODE != glimmer_attn::NormMode::UNWEIGHTED) wv = __ldg(w4 + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
    uint4 yv;
    __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 fx = __bfloat1622float2(xb[k]);
      if constexpr (MODE == glimmer_attn::NormMode::UNWEIGHTED) {
        fx.x *= inv; fx.y *= inv;
      } else if constexpr (MODE == glimmer_attn::NormMode::CENTERED) {
        const float2 fw = __bfloat1622float2(wb[k]);
        fx.x = (fx.x * inv) * (1.0f + fw.x);
        fx.y = (fx.y * inv) * (1.0f + fw.y);
      } else {
        const float2 fw = __bfloat1622float2(wb[k]);
        fx.x = (fx.x * inv) * fw.x;
        fx.y = (fx.y * inv) * fw.y;
      }
      if (f32_row != nullptr) {
        const int32_t el = (i << 3) + (k << 1);
        f32_row[el + 0] = fx.x;
        f32_row[el + 1] = fx.y;
      }
      yb[k] = __float22bfloat162_rn(fx);
    }
    y4[i] = yv;
  }
}

// =============================================================================
// Workspace & Unified 4-Stage PDL Attention Pipeline Launcher
// =============================================================================

struct PdlAttnWorkspace {
  __nv_bfloat16*             d_qkvg           = nullptr;  // [max_M, 8704]
  __nv_bfloat16*             d_q_rot          = nullptr;  // [max_M, 4096]
  __nv_bfloat16*             d_attn_out       = nullptr;  // [max_M, 4096]
  __half*                    d_attn_f16       = nullptr;  // [max_M, 4096] (fused in Stage 2!)
  float*                     d_part_m         = nullptr;  // [max_M, 32, 64]
  float*                     d_part_l         = nullptr;  // [max_M, 32, 64]
  float*                     d_part_o         = nullptr;  // [max_M, 32, 64, 128]
  float*                     d_partial_sum_sq = nullptr;  // [max_M, 104] FP32 (13.3 KiB @ M=32!)
  float*                     d_oproj_half     = nullptr;  // [512, 32] FP32 (64 KiB for 5090 832-CTA O_proj)
  uint32_t*                  d_oproj_arr      = nullptr;  // [512] u32 arrival counters (2 KiB, auto-reset)
  glimmer_attn::BF16TokenKV* d_swa_stage      = nullptr;  // [max_M]
  int32_t                    max_M            = 0;

  bool init(int32_t max_m, cudaStream_t init_stream = nullptr) {
    destroy();
    if (max_m <= 0) return false;
    max_M = max_m;
    const size_t qkvg_b = static_cast<size_t>(max_m) * kQkvGateDim * sizeof(__nv_bfloat16);
    const size_t q_b    = static_cast<size_t>(max_m) * kQDim * sizeof(__nv_bfloat16);
    const size_t f16_b  = static_cast<size_t>(max_m) * kQDim * sizeof(__half);
    const size_t pm_b   = static_cast<size_t>(max_m) * kHq * kMaxSplitKV * sizeof(float);
    const size_t po_b   = pm_b * kHd;
    const size_t ss_b   = static_cast<size_t>(max_m) * kNormChunksHidden * sizeof(float);
    const size_t oh_b   = static_cast<size_t>(kMaxOprojHalfTiles) * 32ull * sizeof(float);
    const size_t oa_b   = static_cast<size_t>(kMaxOprojHalfTiles) * sizeof(uint32_t);
    const size_t st_b   = static_cast<size_t>(max_m) * sizeof(glimmer_attn::BF16TokenKV);
    if (cudaMalloc(&d_qkvg, qkvg_b) != cudaSuccess ||
        cudaMalloc(&d_q_rot, q_b) != cudaSuccess ||
        cudaMalloc(&d_attn_out, q_b) != cudaSuccess ||
        cudaMalloc(&d_attn_f16, f16_b) != cudaSuccess ||
        cudaMalloc(&d_part_m, pm_b) != cudaSuccess ||
        cudaMalloc(&d_part_l, pm_b) != cudaSuccess ||
        cudaMalloc(&d_part_o, po_b) != cudaSuccess ||
        cudaMalloc(&d_partial_sum_sq, ss_b) != cudaSuccess ||
        cudaMalloc(&d_oproj_half, oh_b) != cudaSuccess ||
        cudaMalloc(&d_oproj_arr, oa_b) != cudaSuccess ||
        cudaMemsetAsync(d_oproj_arr, 0, oa_b, init_stream) != cudaSuccess ||
        cudaMalloc(&d_swa_stage, st_b) != cudaSuccess) {
      destroy();
      return false;
    }
    return true;
  }

  void destroy() {
    auto freep = [](auto*& p) {
      if (p) { cudaFree(p); p = nullptr; }
    };
    freep(d_qkvg); freep(d_q_rot); freep(d_attn_out); freep(d_attn_f16);
    freep(d_part_m); freep(d_part_l); freep(d_part_o);
    freep(d_partial_sum_sq); freep(d_oproj_half); freep(d_oproj_arr); freep(d_swa_stage);
    max_M = 0;
  }
};

// Stage 1 launcher: Row-order QKVGate + early PDL -> QK-Norm/RoPE/KV-Store
// Returns cudaError_t (never discards launch errors; validates M <= ws.max_M and K alignment!)
template <bool USE_PDL = true>
static inline cudaError_t launch_stage1_qkvgate_and_rope(
    const glimmer_tc::Nvfp4Matrix& W_qkvg,
    const __half* x_norm_f16,
    PdlAttnWorkspace& ws,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    cudaStream_t s = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || M > ws.max_M || W_qkvg.N <= 0 || W_qkvg.K <= 0 || (W_qkvg.K & 15) != 0 ||
      W_qkvg.q_tiles == nullptr || W_qkvg.s_tiles == nullptr ||
      x_norm_f16 == nullptr || ws.d_qkvg == nullptr || ws.d_q_rot == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int32_t n_n64 = (W_qkvg.n_row_tiles + 3) / 4;
  // Launch exactly kQkvN64Tiles (72) CTAs so EVERY CTA performs 1 Phase-1 [Q,K,V] tile,
  // fires early PDL `launch_dependents`, and then finishes <= 1 Phase-2 AttnGate tile!
  const int32_t ctas_x = std::min<int32_t>(kQkvN64Tiles, std::max<int32_t>(1, n_n64));

  cudaError_t err = cudaSuccess;
  if (M == 1) {
    // Pad dynamic SMEM to full n_k256_tiles * 256 halves (safe for ANY K % 256 != 0!)
    const size_t smem = static_cast<size_t>(W_qkvg.n_k256_tiles) * 256ull * sizeof(__half);
    if (smem > kMaxOptInSmemBytes) return cudaErrorInvalidValue;
    if (W_qkvg.is_p6) {
      auto kfn = k_pdl_qkvgate_roworder_w4a16_m1<true, USE_PDL>;
      err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 0, s);
      if (err != cudaSuccess) return err;
      err = ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, ws.d_qkvg, kQkvN64Tiles, out_scale);
    } else {
      auto kfn = k_pdl_qkvgate_roworder_w4a16_m1<false, USE_PDL>;
      err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 0, s);
      if (err != cudaSuccess) return err;
      err = ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, ws.d_qkvg, kQkvN64Tiles, out_scale);
    }
  } else if (M <= 8) {
    if (W_qkvg.is_p6) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<1, true, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    } else {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<1, false, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    }
  } else if (M <= 16) {
    if (W_qkvg.is_p6) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<2, true, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    } else {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<2, false, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    }
  } else {
    // NT=4 (M_TILE=32): 1x weight read across all 32 tokens (zero 2x DRAM re-read!)
    const int32_t m_blocks = (M + 31) / 32;
    if (W_qkvg.is_p6) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<4, true, USE_PDL>,
          dim3(ctas_x, m_blocks), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    } else {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qkvgate_roworder_w4a16_mb<4, false, USE_PDL>,
          dim3(ctas_x, m_blocks), dim3(128), 0, s,
          W_qkvg.q_tiles, W_qkvg.s_tiles,
          W_qkvg.N, W_qkvg.n_row_tiles, W_qkvg.K, W_qkvg.n_k128_tiles, W_qkvg.n_k256_tiles,
          W_qkvg.seg_desc, W_qkvg.p6_base_off,
          x_norm_f16, M, ws.d_qkvg, kQkvN64Tiles, out_scale);
    }
  }
  if (err != cudaSuccess) return err;

  // Stage 1b: Overlapped QK-Norm + NeoX RoPE/NoPE + KV Store
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  const dim3 rope_grid(M, kHq + kHkv);
  if (!is_glob) {
    glimmer_attn::BF16Block16KV* swa_ptr = kv.swa_layer_ptr(slot_id, layer_id);
    glimmer_attn::BF16TokenKV* eff_stage = (M > 1) ? ws.d_swa_stage : nullptr;
    if (sm120_shared_rope_enabled(glimmer_hw::glimmer_device_profile())) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qknorm_rope_kvstore_srope<USE_PDL>,
          dim3(M, 1), dim3(1024), 0, s,
          ws.d_qkvg, ws.d_q_rot, swa_ptr, eff_stage,
          d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
    } else {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_qknorm_rope_kvstore<false, false, USE_PDL>,
          rope_grid, dim3(64), 0, s,
          ws.d_qkvg, ws.d_q_rot, swa_ptr, static_cast<uint8_t*>(nullptr), eff_stage,
          d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
    }
  } else if (is_nvfp4) {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_nvfp4_ptr(slot_id, layer_id));
    err = ptx::launch_pdl<USE_PDL>(
        k_pdl_qknorm_rope_kvstore<true, true, USE_PDL>,
        rope_grid, dim3(64), 0, s,
        ws.d_qkvg, ws.d_q_rot, static_cast<glimmer_attn::BF16Block16KV*>(nullptr), g_ptr,
        static_cast<glimmer_attn::BF16TokenKV*>(nullptr),
        d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  } else {
    uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv.global_bf16_ptr(slot_id, layer_id));
    err = ptx::launch_pdl<USE_PDL>(
        k_pdl_qknorm_rope_kvstore<true, false, USE_PDL>,
        rope_grid, dim3(64), 0, s,
        ws.d_qkvg, ws.d_q_rot, static_cast<glimmer_attn::BF16Block16KV*>(nullptr), g_ptr,
        static_cast<glimmer_attn::BF16TokenKV*>(nullptr),
        d_pos0, pos0_host, M, glimmer_attn::kRopeTheta, glimmer_attn::kRmsEps);
  }
  return err;
}

// Stage 2 launcher: Standalone GQA-16 SplitKV-64 TcFlashDecode + 1x Fused `* sigmoid(AttnGate)` + `pre_f16`
// NOTE (Parity & Graph Contract): Bit-exactness between eager and captured CUDA-Graph runs holds
// when both use the same split count `ns`; pass an explicit `n_splits_override > 0` in parity gates
// or graph captures spanning growing sequence lengths!
template <bool USE_PDL = true>
static inline cudaError_t launch_stage2_splitkv64_attn_gate(
    PdlAttnWorkspace& ws,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    bool commit_swa_after = true,
    int32_t n_splits_override = 0,
    float attn_scale = glimmer_attn::kAttnScale,
    cudaStream_t s = nullptr,
    bool skip_attn_bf16_out = false) {
  const bool drop_bf16 = skip_attn_bf16_out && (ws.d_attn_f16 != nullptr);
  __nv_bfloat16* attn_out_ptr = drop_bf16 ? nullptr : ws.d_attn_out;
  if (M <= 0 || M > ws.max_M || ws.d_q_rot == nullptr || ws.d_qkvg == nullptr ||
      (attn_out_ptr == nullptr && ws.d_attn_f16 == nullptr)) {
    return cudaErrorInvalidValue;
  }
  const bool is_glob  = glimmer_attn::is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == glimmer_attn::GlobalKVMode::NVFP4_UNIT);
  const void* kv_ptr  = !is_glob
                            ? static_cast<const void*>(kv.swa_layer_ptr(slot_id, layer_id))
                            : (is_nvfp4
                                   ? static_cast<const void*>(kv.global_nvfp4_ptr(slot_id, layer_id))
                                   : static_cast<const void*>(kv.global_bf16_ptr(slot_id, layer_id)));
  glimmer_attn::BF16Block16KV* swa_ring = !is_glob ? kv.swa_layer_ptr(slot_id, layer_id) : nullptr;
  const __nv_bfloat16* gate_ptr = ws.d_qkvg + kQkvDim;
  const int32_t ctx_hint = (pos0_host > 0) ? (pos0_host + M) : (is_glob ? 4096 : glimmer_attn::kSwaWindow);
  const int32_t ns = choose_pdl_splitkv_splits(M, ctx_hint, !is_glob, n_splits_override);

  cudaError_t err = cudaSuccess;
  if (M == 1) {
    const dim3 grid(ns, kHkv, 1);
    if (!is_glob) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_tc_flash_decode_m1_splitkv64<true, false, USE_PDL>,
          grid, dim3(128), 0, s,
          ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
          kv_ptr, d_pos0, pos0_host, ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale);
    } else if (is_nvfp4) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_tc_flash_decode_m1_splitkv64<false, true, USE_PDL>,
          grid, dim3(128), 0, s,
          ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
          kv_ptr, d_pos0, pos0_host, ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale);
    } else {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_tc_flash_decode_m1_splitkv64<false, false, USE_PDL>,
          grid, dim3(128), 0, s,
          ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
          kv_ptr, d_pos0, pos0_host, ws.d_part_m, ws.d_part_l, ws.d_part_o, ns, attn_scale);
    }
    if (err != cudaSuccess) return err;
    if (ns > 1) {
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_splitkv_reduce_sigmoid_gate<USE_PDL>,
          dim3(1, kHq), dim3(64), 0, s,
          ws.d_part_m, ws.d_part_l, ws.d_part_o,
          gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16, 1, ns,
          static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
          d_pos0, pos0_host);
    }
  } else {
    const int32_t t_tiles = (M + 3) / 4;
    if (ns > 1) {
      const dim3 grid(ns, kHkv, t_tiles);
      if (!is_glob) {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<true, false, true, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, static_cast<__half*>(nullptr),
            kv_ptr, ws.d_swa_stage, d_pos0, pos0_host,
            ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale);
      } else if (is_nvfp4) {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<false, true, true, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, static_cast<__half*>(nullptr),
            kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr), d_pos0, pos0_host,
            ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale);
      } else {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<false, false, true, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, static_cast<__half*>(nullptr),
            kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr), d_pos0, pos0_host,
            ws.d_part_m, ws.d_part_l, ws.d_part_o, M, ns, attn_scale);
      }
      if (err != cudaSuccess) return err;
      err = ptx::launch_pdl<USE_PDL>(
          k_pdl_splitkv_reduce_sigmoid_gate<USE_PDL>,
          dim3(M, kHq), dim3(64), 0, s,
          ws.d_part_m, ws.d_part_l, ws.d_part_o,
          gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16, M, ns,
          (commit_swa_after && !is_glob) ? ws.d_swa_stage : static_cast<const glimmer_attn::BF16TokenKV*>(nullptr),
          (commit_swa_after && !is_glob) ? swa_ring : static_cast<glimmer_attn::BF16Block16KV*>(nullptr),
          d_pos0, pos0_host);
    } else {
      const dim3 grid(t_tiles, kHkv, 1);
      if (!is_glob) {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<true, false, false, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
            kv_ptr, ws.d_swa_stage, d_pos0, pos0_host,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            M, 1, attn_scale);
        if (err != cudaSuccess) return err;
        if (commit_swa_after) {
          glimmer_attn::launch_commit_swa_staged_kv(
              ws.d_swa_stage, kv, layer_id, slot_id, d_pos0, pos0_host, nullptr, M, s);
          err = cudaGetLastError();
        }
      } else if (is_nvfp4) {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<false, true, false, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
            kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr), d_pos0, pos0_host,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            M, 1, attn_scale);
      } else {
        err = ptx::launch_pdl<USE_PDL>(
            k_pdl_tc_flash_decode_mb_splitkv64<false, false, false, USE_PDL>,
            grid, dim3(128), 0, s,
            ws.d_q_rot, gate_ptr, kQkvGateDim, attn_out_ptr, ws.d_attn_f16,
            kv_ptr, static_cast<const glimmer_attn::BF16TokenKV*>(nullptr), d_pos0, pos0_host,
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<float*>(nullptr),
            M, 1, attn_scale);
      }
    }
  }
  return err;
}

static inline bool gb10_oproj_416_enabled(const glimmer_hw::GlimmerDeviceProfile& hw_p) noexcept {
  static const bool env_gb10_oproj_416 = []() {
    const char* ev = std::getenv("NEUTR_GB10_OPROJ_416");
    return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
  }();
  return env_gb10_oproj_416 && hw_p.sm_arch_tag == 121 && hw_p.num_sms >= 48 && hw_p.num_sms <= 64;
}

// Stage 3 launcher (O_proj W4A16-FP16): Canonical 8x512 Tree + Fused Residual Add + optional Chunk-64 `partial_sum_sq`
// Passing `partial_sum_sq == nullptr` skips the sum-of-squares reduction and global write (Strike #2b).
template <Stage3Mode MODE = Stage3Mode::DIRECT_RESIDUAL_SUMSQ, bool USE_PDL = true>
static inline cudaError_t launch_stage3_oproj_res_sumsq(
    const glimmer_tc::Nvfp4Matrix& W_o,
    const __half* attn_f16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* partial_sum_sq,
    int32_t M,
    cudaStream_t s = nullptr,
    float out_scale = 1.0f,
    float* oproj_half_buf = nullptr,
    uint32_t* oproj_arr_buf = nullptr) {
  if (M <= 0 || W_o.N <= 0 || W_o.K <= 0 || (W_o.K & 15) != 0 ||
      W_o.q_tiles == nullptr || W_o.s_tiles == nullptr ||
      attn_f16 == nullptr || out_bf16 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
    if (res_in == nullptr) return cudaErrorInvalidValue;
  }
  const int32_t n_chunks = (W_o.n_row_tiles + 3) / 4;
  const int32_t ctas_x   = std::max<int32_t>(1, n_chunks);

  if (M == 1) {
    const size_t smem = static_cast<size_t>(W_o.n_k256_tiles) * 256ull * sizeof(__half);
    if (smem + 784ull > kMaxOptInSmemBytes) return cudaErrorInvalidValue;
    const auto& hw_p = glimmer_hw::glimmer_device_profile();
    if (partial_sum_sq == nullptr && W_o.n_k128_tiles == 32 && W_o.n_k256_tiles == 16 &&
        W_o.n_row_tiles <= kMaxOprojHalfTiles &&
        oproj_half_buf != nullptr && oproj_arr_buf != nullptr &&
        sm120_oproj_832_enabled(hw_p)) {
      if (W_o.is_p6) {
        return ptx::launch_pdl<USE_PDL>(
            k_pdl_oproj_w4a16_m1_832<true, MODE, USE_PDL>,
            dim3(W_o.n_row_tiles * 2), dim3(64), smem, s,
            W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
            W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
            attn_f16, res_in, out_bf16, oproj_half_buf, oproj_arr_buf, out_scale);
      } else {
        return ptx::launch_pdl<USE_PDL>(
            k_pdl_oproj_w4a16_m1_832<false, MODE, USE_PDL>,
            dim3(W_o.n_row_tiles * 2), dim3(64), smem, s,
            W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
            W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
            attn_f16, res_in, out_bf16, oproj_half_buf, oproj_arr_buf, out_scale);
      }
    }
    if (partial_sum_sq == nullptr && W_o.n_k128_tiles == 32 && W_o.n_k256_tiles == 16 &&
        (hw_p.num_sms > 64 || gb10_oproj_416_enabled(hw_p))) {
      static const bool env_oproj_416 = []() {
        const char* ev = std::getenv("NEUTR_PDL_OPROJ_M1_416");
        return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
      }();
      if (env_oproj_416) {
        if (W_o.is_p6) {
          return ptx::launch_pdl<USE_PDL>(
              k_pdl_oproj_w4a16_m1_416<true, MODE, USE_PDL>,
              dim3(W_o.n_row_tiles), dim3(128), smem, s,
              W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
              W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
              attn_f16, res_in, out_bf16, out_scale);
        } else {
          return ptx::launch_pdl<USE_PDL>(
              k_pdl_oproj_w4a16_m1_416<false, MODE, USE_PDL>,
              dim3(W_o.n_row_tiles), dim3(128), smem, s,
              W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
              W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
              attn_f16, res_in, out_bf16, out_scale);
        }
      }
    }
    if (W_o.is_p6) {
      auto kfn = k_pdl_oproj_w4a16_res_sumsq_m1<true, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 784, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      auto kfn = k_pdl_oproj_w4a16_res_sumsq_m1<false, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 784, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else if (M <= 8) {
    constexpr size_t dyn_b = oproj_mb_tree_smem_bytes<1>();
    if (W_o.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_res_sumsq_mb<1, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_res_sumsq_mb<1, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else if (M <= 16) {
    constexpr size_t dyn_b = oproj_mb_tree_smem_bytes<2>();
    if (W_o.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_res_sumsq_mb<2, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_res_sumsq_mb<2, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else {
    const int32_t m_blocks = (M + 31) / 32;
    constexpr size_t dyn_b    = oproj_mb_tree_smem_bytes<4>();
    constexpr int    static_h = 33280;  // s_b (32 KiB) + s_ss (512 B)
    if (W_o.is_p6) {
      auto kfn = k_pdl_oproj_w4a16_res_sumsq_mb<4, true, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(dyn_b), static_h, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x, m_blocks), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      auto kfn = k_pdl_oproj_w4a16_res_sumsq_mb<4, false, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(dyn_b), static_h, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x, m_blocks), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_f16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  }
}

// Stage 3 launcher (Stream-K-Exact O_proj W4A16-BF16):
//   0 ULP bit-identical to `glimmer_streamk::gemm_streamk_w4a16` (8x512 / 4x512 / 2x512) & TP=1/2/4!
//   Passing `partial_sum_sq == nullptr` skips the sum-of-squares reduction and global write (Strike #2b).
template <Stage3Mode MODE = Stage3Mode::DIRECT_RESIDUAL_SUMSQ, bool USE_PDL = true>
static inline cudaError_t launch_stage3_oproj_bf16_res_sumsq(
    const glimmer_tc::Nvfp4Matrix& W_o,
    const __nv_bfloat16* attn_bf16,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* partial_sum_sq,
    int32_t M,
    cudaStream_t s = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || W_o.N <= 0 || W_o.K <= 0 || (W_o.K & 15) != 0 ||
      W_o.q_tiles == nullptr || W_o.s_tiles == nullptr ||
      attn_bf16 == nullptr || out_bf16 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
    if (res_in == nullptr) return cudaErrorInvalidValue;
  }
  const int32_t n_chunks = (W_o.n_row_tiles + 3) / 4;
  const int32_t ctas_x   = std::max<int32_t>(1, n_chunks);

  if (M == 1) {
    const size_t smem = static_cast<size_t>(W_o.n_k256_tiles) * 256ull * sizeof(__nv_bfloat16);
    if (smem + 784ull > kMaxOptInSmemBytes) return cudaErrorInvalidValue;
    const auto& hw_p = glimmer_hw::glimmer_device_profile();
    if (partial_sum_sq == nullptr && W_o.n_k128_tiles == 32 && W_o.n_k256_tiles == 16 &&
        (hw_p.num_sms > 64 || gb10_oproj_416_enabled(hw_p))) {
      static const bool env_oproj_416 = []() {
        const char* ev = std::getenv("NEUTR_PDL_OPROJ_M1_416");
        return !(ev != nullptr && ev[0] == '0' && ev[1] == '\0');
      }();
      if (env_oproj_416) {
        if (W_o.is_p6) {
          return ptx::launch_pdl<USE_PDL>(
              k_pdl_oproj_w4a16_bf16_m1_416<true, MODE, USE_PDL>,
              dim3(W_o.n_row_tiles), dim3(128), smem, s,
              W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
              W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
              attn_bf16, res_in, out_bf16, out_scale);
        } else {
          return ptx::launch_pdl<USE_PDL>(
              k_pdl_oproj_w4a16_bf16_m1_416<false, MODE, USE_PDL>,
              dim3(W_o.n_row_tiles), dim3(128), smem, s,
              W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
              W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
              attn_bf16, res_in, out_bf16, out_scale);
        }
      }
    }
    if (W_o.is_p6) {
      auto kfn = k_pdl_oproj_w4a16_bf16_res_sumsq_m1<true, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 784, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      auto kfn = k_pdl_oproj_w4a16_bf16_res_sumsq_m1<false, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(smem), 784, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x), dim3(128), smem, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else if (M <= 8) {
    constexpr size_t dyn_b = oproj_mb_tree_smem_bytes<1>();
    if (W_o.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_bf16_res_sumsq_mb<1, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_bf16_res_sumsq_mb<1, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else if (M <= 16) {
    constexpr size_t dyn_b = oproj_mb_tree_smem_bytes<2>();
    if (W_o.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_bf16_res_sumsq_mb<2, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_oproj_w4a16_bf16_res_sumsq_mb<2, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else {
    const int32_t m_blocks = (M + 31) / 32;
    constexpr size_t dyn_b    = oproj_mb_tree_smem_bytes<4>();
    constexpr int    static_h = 33280;
    if (W_o.is_p6) {
      auto kfn = k_pdl_oproj_w4a16_bf16_res_sumsq_mb<4, true, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(dyn_b), static_h, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x, m_blocks), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      auto kfn = k_pdl_oproj_w4a16_bf16_res_sumsq_mb<4, false, MODE, USE_PDL>;
      cudaError_t err = ptx::ensure_optin_smem(kfn, static_cast<int>(dyn_b), static_h, s);
      if (err != cudaSuccess) return err;
      return ptx::launch_pdl<USE_PDL>(
          kfn, dim3(ctas_x, m_blocks), dim3(128), dyn_b, s,
          W_o.q_tiles, W_o.s_tiles, W_o.N, W_o.n_row_tiles, W_o.K,
          W_o.n_k128_tiles, W_o.n_k256_tiles, W_o.seg_desc, W_o.p6_base_off,
          attn_bf16, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  }
}

// Stage 3 launcher (Down_proj W4A4): Canonical 12x1664 Tree (0 ULP vs Stream-K & TP=2/4!) + Fused Residual + optional SumSq
// Passing `partial_sum_sq == nullptr` skips the sum-of-squares reduction and global write (Strike #2b).
template <Stage3Mode MODE = Stage3Mode::DIRECT_RESIDUAL_SUMSQ, bool USE_PDL = true>
static inline cudaError_t launch_stage3_downproj_w4a4_res_sumsq(
    const glimmer_tc::Nvfp4Matrix& W_down,
    const glimmer_tc::Nvfp4ActMatrix& x_nv,
    const __nv_bfloat16* res_in,
    __nv_bfloat16* out_bf16,
    float* partial_sum_sq,
    int32_t M,
    cudaStream_t s = nullptr,
    float out_scale = 1.0f) {
  if (M <= 0 || W_down.N <= 0 || W_down.K <= 0 ||
      W_down.q_tiles == nullptr || W_down.s_tiles == nullptr ||
      x_nv.q == nullptr || x_nv.sc == nullptr || x_nv.s2 == nullptr ||
      x_nv.K_pad < W_down.K || (x_nv.K_pad & 127) != 0 ||
      out_bf16 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if constexpr (MODE == Stage3Mode::DIRECT_RESIDUAL_SUMSQ) {
    if (res_in == nullptr) return cudaErrorInvalidValue;
  }
  const int32_t n_chunks = (W_down.n_row_tiles + 3) / 4;
  const int32_t ctas_x   = std::max<int32_t>(1, n_chunks);
  if (M <= 8) {
    if (W_down.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<1, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<1, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else if (M <= 16) {
    if (W_down.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<2, true, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<2, false, MODE, USE_PDL>,
          dim3(ctas_x, 1), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  } else {
    const int32_t m_blocks = (M + 31) / 32;
    if (W_down.is_p6) {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<4, true, MODE, USE_PDL>,
          dim3(ctas_x, m_blocks), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    } else {
      return ptx::launch_pdl<USE_PDL>(
          k_pdl_downproj_w4a4_res_sumsq<4, false, MODE, USE_PDL>,
          dim3(ctas_x, m_blocks), dim3(128), 0, s,
          W_down.q_tiles, W_down.s_tiles, W_down.N, W_down.n_row_tiles,
          W_down.n_k128_tiles, W_down.n_k256_tiles, W_down.seg_desc, W_down.p6_base_off,
          x_nv, M, res_in, out_bf16, partial_sum_sq, out_scale);
    }
  }
}

// Stage 4 launcher: 1-Wave PDL RMSNorm consuming precomputed `partial_sum_sq`
// Guards against D > 8192 (s_p[128] overflow) and D % 64 != 0!
template <glimmer_attn::NormMode MODE = glimmer_attn::NormMode::CENTERED, bool USE_PDL = true>
static inline cudaError_t launch_stage4_rmsnorm_1wave(
    const __nv_bfloat16* x_res,
    const __nv_bfloat16* w_norm,
    const float* partial_sum_sq,
    __nv_bfloat16* y_bf16,
    __half* pre_f16_out,
    int32_t M,
    int32_t D = kHidden,
    float eps = glimmer_attn::kRmsEps,
    cudaStream_t s = nullptr,
    float* y_f32_opt = nullptr) {
  if (M <= 0 || D <= 0 || (D % kNormChunkSize) != 0 ||
      x_res == nullptr || partial_sum_sq == nullptr || y_bf16 == nullptr) {
    return cudaErrorInvalidValue;
  }
  if constexpr (MODE != glimmer_attn::NormMode::UNWEIGHTED) {
    if (w_norm == nullptr) return cudaErrorInvalidValue;
  }
  const int32_t n_chunks = D / kNormChunkSize;
  if (n_chunks <= 0 || n_chunks > kMaxNormChunks) {
    return cudaErrorInvalidValue;
  }
  const int32_t tpr = choose_1wave_rmsnorm_tiles_per_row(M, D);
  return ptx::launch_pdl<USE_PDL>(
      k_pdl_rmsnorm_1wave<MODE, USE_PDL>,
      dim3(tpr, M), dim3(64), 0, s,
      x_res, w_norm, partial_sum_sq, y_bf16, pre_f16_out, y_f32_opt, M, D, n_chunks, eps);
}

// Stage 4b launcher: Full Glimmer 1.5 PostNorm + Residual + PreNorm using Stage-3 `partial_sum_sq_sub`
// Guards against D > 8192 (s_p[128] overflow) and D % 64 != 0!
template <bool PRE_IS_CENTERED = true, bool USE_PDL = true>
static inline cudaError_t launch_stage4_postnorm_res_prenorm_1wave(
    const __nv_bfloat16* sub_out,
    const float* partial_sum_sq_sub,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* w_post,
    const __nv_bfloat16* w_pre,
    __nv_bfloat16* res_out,
    __nv_bfloat16* pre_bf16_out,
    __half* pre_f16_out,
    int32_t M,
    int32_t D = kHidden,
    float eps_post = glimmer_attn::kPostNormEps,
    float eps_pre  = glimmer_attn::kRmsEps,
    cudaStream_t s = nullptr) {
  if (M <= 0 || D <= 0 || (D % kNormChunkSize) != 0 ||
      sub_out == nullptr || partial_sum_sq_sub == nullptr || res_in == nullptr ||
      w_post == nullptr || w_pre == nullptr || res_out == nullptr) {
    return cudaErrorInvalidValue;
  }
  const int32_t n_chunks = D / kNormChunkSize;
  if (n_chunks <= 0 || n_chunks > kMaxNormChunks) {
    return cudaErrorInvalidValue;
  }
  const size_t smem = static_cast<size_t>(D) * sizeof(__nv_bfloat16);
  if (smem + 516ull > kMaxOptInSmemBytes) return cudaErrorInvalidValue;
  return ptx::launch_pdl<USE_PDL>(
      k_pdl_postnorm_res_prenorm_1wave<PRE_IS_CENTERED, USE_PDL>,
      dim3(M), dim3(256), smem, s,
      sub_out, partial_sum_sq_sub, res_in, w_post, w_pre,
      res_out, pre_bf16_out, pre_f16_out, M, D, n_chunks, eps_post, eps_pre);
}

// End-to-end 4-Stage PDL Attention Block (Direct Residual + 1-Wave PDL RMSNorm):
//   Short-circuits cleanly and returns cudaError_t on any validation or launch error!
template <bool USE_PDL = true>
static inline cudaError_t launch_pdl_attn_block_direct(
    const glimmer_tc::Nvfp4Matrix& W_qkvg,
    const glimmer_tc::Nvfp4Matrix& W_o,
    const __half* x_norm_f16,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* w_next_norm,
    __nv_bfloat16* res_out,
    __nv_bfloat16* next_norm_bf16,
    __half* next_norm_f16,
    PdlAttnWorkspace& ws,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    bool commit_swa_after = true,
    int32_t n_splits_override = 0,
    float attn_scale = glimmer_attn::kAttnScale,
    float eps_norm = glimmer_attn::kRmsEps,
    cudaStream_t s = nullptr,
    float* next_norm_f32_opt = nullptr) {
  if (M <= 0 || M > ws.max_M) return cudaErrorInvalidValue;
  cudaError_t err = launch_stage1_qkvgate_and_rope<USE_PDL>(
      W_qkvg, x_norm_f16, ws, kv, layer_id, slot_id, d_pos0, pos0_host, M, s);
  if (err != cudaSuccess) return err;
  err = launch_stage2_splitkv64_attn_gate<USE_PDL>(
      ws, kv, layer_id, slot_id, d_pos0, pos0_host, M, commit_swa_after, n_splits_override, attn_scale, s);
  if (err != cudaSuccess) return err;
  err = launch_stage3_oproj_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, USE_PDL>(
      W_o, ws.d_attn_f16, res_in, res_out, ws.d_partial_sum_sq, M, s);
  if (err != cudaSuccess) return err;
  return launch_stage4_rmsnorm_1wave<glimmer_attn::NormMode::CENTERED, USE_PDL>(
      res_out, w_next_norm, ws.d_partial_sum_sq, next_norm_bf16, next_norm_f16,
      M, kHidden, eps_norm, s, next_norm_f32_opt);
}

// End-to-end 4-Stage PDL Attention Block (Full Glimmer 1.5 PostAttnLN + Res + PreFfnLN):
template <bool USE_PDL = true>
static inline cudaError_t launch_pdl_attn_block_glimmer(
    const glimmer_tc::Nvfp4Matrix& W_qkvg,
    const glimmer_tc::Nvfp4Matrix& W_o,
    const __half* x_norm_f16,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* w_post_attn,
    const __nv_bfloat16* w_pre_ffn,
    __nv_bfloat16* sub_out,
    __nv_bfloat16* res_out,
    __nv_bfloat16* pre_ffn_bf16,
    __half* pre_ffn_f16,
    PdlAttnWorkspace& ws,
    glimmer_attn::GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t slot_id,
    const int32_t* d_pos0,
    int32_t pos0_host,
    int32_t M,
    bool commit_swa_after = true,
    int32_t n_splits_override = 0,
    float attn_scale = glimmer_attn::kAttnScale,
    float eps_post = glimmer_attn::kPostNormEps,
    float eps_pre = glimmer_attn::kRmsEps,
    cudaStream_t s = nullptr) {
  if (M <= 0 || M > ws.max_M) return cudaErrorInvalidValue;
  cudaError_t err = launch_stage1_qkvgate_and_rope<USE_PDL>(
      W_qkvg, x_norm_f16, ws, kv, layer_id, slot_id, d_pos0, pos0_host, M, s);
  if (err != cudaSuccess) return err;
  err = launch_stage2_splitkv64_attn_gate<USE_PDL>(
      ws, kv, layer_id, slot_id, d_pos0, pos0_host, M, commit_swa_after, n_splits_override, attn_scale, s);
  if (err != cudaSuccess) return err;
  err = launch_stage3_oproj_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, USE_PDL>(
      W_o, ws.d_attn_f16, nullptr, sub_out, ws.d_partial_sum_sq, M, s);
  if (err != cudaSuccess) return err;
  return launch_stage4_postnorm_res_prenorm_1wave<true, USE_PDL>(
      sub_out, ws.d_partial_sum_sq, res_in, w_post_attn, w_pre_ffn,
      res_out, pre_ffn_bf16, pre_ffn_f16, M, kHidden, eps_post, eps_pre, s);
}
