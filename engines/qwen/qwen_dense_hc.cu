// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Domain 2: qwen_dense_hc.cu — RMSNorm, SiLU, HC gate/collapse/mix/combine,
// PLE gate/conv kernels, quant launchers, FP8 HC, and forward HC prelude/combine.
// Original strata_qwen38_flash.cu ranges:
//   L1425-L2004, L12106-L12495, L13345-L14860, L15515-L16541, L23501-L23979.

#ifdef QWEN_FLASH_SEC_DENSE_HC_KERNELS
#ifdef STRATA_GPU

namespace detail_cap {
static inline int& capture_depth_tls() {
  static thread_local int depth = 0;
  return depth;
}
static inline cudaError_t& capture_err_tls() {
  static thread_local cudaError_t err = cudaSuccess;
  return err;
}
static inline bool is_capture_error(cudaError_t err) {
#ifdef STRATA_HIP_AMD
  return err == cudaErrorStreamCaptureInvalidated;
#else
  return err == cudaErrorStreamCaptureUnsupported ||
         err == cudaErrorStreamCaptureInvalidated ||
         err == cudaErrorStreamCaptureMerge ||
         err == cudaErrorStreamCaptureUnmatched ||
         err == cudaErrorStreamCaptureUnjoined ||
         err == cudaErrorStreamCaptureIsolation ||
         err == cudaErrorStreamCaptureImplicit ||
         err == cudaErrorCapturedEvent ||
         err == cudaErrorStreamCaptureWrongThread;
#endif
}
}  // namespace detail_cap

static inline bool is_stream_capturing(cudaStream_t s) {
  if (s == nullptr) return false;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(s, &cs);
  return (err != cudaSuccess || cs != cudaStreamCaptureStatusNone);
}

struct CudaCaptureScopeGuard {
  cudaStream_t st = nullptr;
  bool active = false;
  explicit CudaCaptureScopeGuard(cudaStream_t s) : st(s) {
    ++detail_cap::capture_depth_tls();
    detail_cap::capture_err_tls() = cudaSuccess;
  }
  ~CudaCaptureScopeGuard() {
    if (active && st != nullptr) {
      cudaGraph_t orphan = nullptr;
      (void)cudaStreamEndCapture(st, &orphan);
      if (orphan != nullptr) (void)cudaGraphDestroy(orphan);
      (void)cudaGetLastError();
    }
    --detail_cap::capture_depth_tls();
  }
};

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
      if (::strata::detail_cap::capture_depth_tls() > 0) {                   \
        if (::strata::detail_cap::capture_err_tls() == cudaSuccess) {        \
          ::strata::detail_cap::capture_err_tls() = err__;                   \
        }                                                                    \
        fprintf(stderr,                                                      \
                "[qwen:graph-cap] WARNING: CUDA error during capture %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
      } else {                                                               \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                cudaGetErrorString(err__));                                  \
        abort();                                                             \
      }                                                                      \
    }                                                                        \
  } while (0)

#define CAP_CHECK(call)                                                      \
  do {                                                                       \
    cudaError_t err__ = (call);                                              \
    if (err__ != cudaSuccess) {                                              \
      if (::strata::detail_cap::capture_depth_tls() > 0 ||                   \
          ::strata::detail_cap::is_capture_error(err__)) {                   \
        if (::strata::detail_cap::capture_err_tls() == cudaSuccess) {        \
          ::strata::detail_cap::capture_err_tls() = err__;                   \
        }                                                                    \
        fprintf(stderr,                                                      \
                "[qwen:graph-cap] WARNING: capture-scope CUDA error %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err__));              \
      } else {                                                               \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,        \
                cudaGetErrorString(err__));                                  \
        abort();                                                             \
      }                                                                      \
    }                                                                        \
  } while (0)

template <typename Fn>
static inline bool try_capture_and_instantiate_graph(
    cudaStream_t st,
    cudaGraph_t* out_graph,
    cudaGraphExec_t* out_exec,
    const char* tag,
    Fn&& body_fn,
    cudaStreamCaptureMode mode = cudaStreamCaptureModeThreadLocal,
    bool release_graph_after_instantiate = true) {
  if (out_exec) *out_exec = nullptr;
  if (out_graph) *out_graph = nullptr;
  cudaError_t err = cudaStreamSynchronize(st);
  if (err != cudaSuccess) {
    fprintf(stderr,
            "[qwen:graph-cap] WARNING: pre-capture sync failed (%s): %s (falling back to eager)\n",
            tag ? tag : "?", cudaGetErrorString(err));
    (void)cudaGetLastError();
    return false;
  }
  CudaCaptureScopeGuard guard(st);
  err = cudaStreamBeginCapture(st, mode);
  if (err != cudaSuccess) {
    fprintf(stderr,
            "[qwen:graph-cap] WARNING: cudaStreamBeginCapture failed (%s): %s (falling back to eager)\n",
            tag ? tag : "?", cudaGetErrorString(err));
    (void)cudaGetLastError();
    return false;
  }
  guard.active = true;
  body_fn();
  cudaGraph_t g = nullptr;
  const cudaError_t end_err = cudaStreamEndCapture(st, &g);
  guard.active = false;
  const cudaError_t mid_err = detail_cap::capture_err_tls();
  if (end_err != cudaSuccess || mid_err != cudaSuccess || g == nullptr) {
    const cudaError_t eff = (mid_err != cudaSuccess) ? mid_err : end_err;
    fprintf(stderr,
            "[qwen:graph-cap] WARNING: graph capture failed (%s): %s (falling back to eager)\n",
            tag ? tag : "?", cudaGetErrorString(eff));
    if (g != nullptr) (void)cudaGraphDestroy(g);
    (void)cudaGetLastError();
    return false;
  }
  cudaGraphExec_t ex = nullptr;
  const cudaError_t inst_err = release_graph_after_instantiate
      ? instantiate_and_release_graph(&ex, &g)
      : cudaGraphInstantiate(&ex, g, nullptr, nullptr, 0);
  if (inst_err != cudaSuccess || ex == nullptr) {
    fprintf(stderr,
            "[qwen:graph-cap] WARNING: cudaGraphInstantiate failed (%s): %s (falling back to eager)\n",
            tag ? tag : "?", cudaGetErrorString(inst_err));
    if (ex != nullptr) (void)cudaGraphExecDestroy(ex);
    if (g != nullptr) (void)cudaGraphDestroy(g);
    (void)cudaGetLastError();
    return false;
  }
  if (out_graph) *out_graph = g;
  if (out_exec) *out_exec = ex;
  return true;
}

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t st__ = (call);                                            \
    if (st__ != CUBLAS_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__, \
              static_cast<int>(st__));                                       \
      abort();                                                               \
    }                                                                        \
  } while (0)

// Grouped RMSNorm over [M, n_groups, dim] (512 threads, register-cached single HBM read!) + fused Q8_1 epilogue!
__global__ __launch_bounds__(512)
void k_grouped_rmsnorm_q8_1_batch(
    const float* __restrict__ x,      // [M, n_groups, dim]
    const float* __restrict__ gamma,  // [n_groups, dim]
    float* __restrict__ y,            // [M, n_groups, dim]
    Q8_1Mat y_q,                      // optional: [M, n_groups * dim] (if y_q.q != nullptr)
    int32_t n_groups, int32_t dim, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int g = blockIdx.x;
  const int m = blockIdx.y;
  const size_t row_off = (static_cast<size_t>(m) * n_groups + g) * dim;
  const float* xg = x + row_off;
  const float* gg = gamma + static_cast<size_t>(g) * dim;
  float* yg = y + row_off;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  float s = 0.0f;
  float rx[8];  // caches up to 4096 floats in pure registers (zero 2nd HBM read of xg!)
  const bool cache_regs = (dim <= 4096);
  if (cache_regs) {
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int i = (it << 9) + tid;
      float v = 0.0f;
      if (i < dim) {
        v = __ldg(xg + i);
        s = fmaf(v, v, s);
      }
      rx[it] = v;
    }
  } else {
    for (int i = tid; i < dim; i += 512) {
      const float v = __ldg(xg + i);
      s = fmaf(v, v, s);
    }
  }
  __shared__ float smem[16];
  s = warp_reduce_sum(s);
  if (lane == 0) smem[wid] = s;
  __syncthreads();
  __shared__ float inv_rms;
  if (wid == 0) {
    float ws = (lane < 16) ? smem[lane] : 0.0f;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) ws += __shfl_xor_sync(0xFFFFFFFFu, ws, off);
    if (lane == 0) {
      const float mean_sq = ws / static_cast<float>(dim) + eps;
      float ex = 0.0f, tl = 0.0f;
      inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex, &tl);
      if (is_neutr) {
        if (ex != 0.0f) atomicAdd(d_ex + ch, ex);
        if (tl != 0.0f) atomicAdd(d_tl + ch, tl);
      }
    }
  }
  __syncthreads();
  const float ir = inv_rms;
  const int tot_nb32 = (n_groups * dim) >> 5;
  if (cache_regs) {
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int base = it << 9;
      if (base >= dim) break;
      const int i = base + tid;
      float v = 0.0f;
      if (i < dim) {
        v = rx[it] * ir * __ldg(gg + i);
        yg[i] = v;
      }
      if (y_q.q != nullptr && (base + (tid & ~31)) < dim) {
        const int blk_off = base + (tid & ~31);
        const int b32_in_row = (g * dim + blk_off) >> 5;
        quant32_warp(v, lane,
                     y_q.q + row_off + blk_off,
                     y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                     y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
      }
    }
  } else {
    for (int base = 0; base < dim; base += 512) {
      const int i = base + tid;
      float v = 0.0f;
      if (i < dim) {
        v = __ldg(xg + i) * ir * __ldg(gg + i);
        yg[i] = v;
      }
      if (y_q.q != nullptr && (base + (tid & ~31)) < dim) {
        const int blk_off = base + (tid & ~31);
        const int b32_in_row = (g * dim + blk_off) >> 5;
        quant32_warp(v, lane,
                     y_q.q + row_off + blk_off,
                     y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                     y_q.ds32 + static_cast<size_t>(m) * tot_nb32 + b32_in_row);
      }
    }
  }
}

// Ultra-fast float4-vectorized Grouped RMSNorm + optional direct BF16 output (128 thr x 5 float4s = 2560, 0% tail idle!)
__global__ __launch_bounds__(128)
void k_grouped_rmsnorm_f4_batch(
    const float* __restrict__ x,      // [M, n_groups, dim]
    const float* __restrict__ gamma,  // [n_groups, dim]
    float* __restrict__ y,            // [M, n_groups, dim]
    __nv_bfloat16* __restrict__ y_bf16,
    int32_t n_groups, int32_t dim, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch,
    bool y_fp16_only = false,
    bool y_fp8_only = false) {
  const int g = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int d4 = dim >> 2;
  const size_t row4 = (static_cast<size_t>(m) * n_groups + g) * d4;
  const float4* xg4 = reinterpret_cast<const float4*>(x) + row4;
  const float4* gg4 = reinterpret_cast<const float4*>(gamma) + static_cast<size_t>(g) * d4;
  float4* yg4 = reinterpret_cast<float4*>(y) + row4;
  uint2* yh4 = reinterpret_cast<uint2*>(y) + row4;
  uint32_t* yf8_4 = reinterpret_cast<uint32_t*>(y) + row4;
  uint2* yb4 = y_bf16 ? (reinterpret_cast<uint2*>(y_bf16) + row4) : nullptr;

  float s = 0.0f;
  float4 rx[5];
  float4 rg[5];
  const bool cache_5 = (d4 <= 640);
  if (cache_5) {
    // [M9-1A] Prefetch constant gamma weights BEFORE waiting on upstream residual kernel via Blackwell PDL!
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = (it << 7) + tid;
      rg[it] = (i4 < d4) ? ldg_cs_f4(gg4 + i4) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    strata_pdl_wait();
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = (it << 7) + tid;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (i4 < d4) {
        v = __ldg(xg4 + i4);
        s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
      }
      rx[it] = v;
    }
  } else {
    strata_pdl_wait();
    for (int i4 = tid; i4 < d4; i4 += 128) {
      const float4 v = __ldg(xg4 + i4);
      s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
    }
  }
  __shared__ float smem[4];
  __shared__ float inv_rms;
  s = warp_reduce_sum(s);
  if (lane == 0) smem[wid] = s;
  __syncthreads();
  if (tid == 0) {
    const float mean_sq = (smem[0] + smem[1] + smem[2] + smem[3]) / static_cast<float>(dim) + eps;
    float ex = 0.0f, tl = 0.0f;
    inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + ch, ex);
      if (tl != 0.0f) atomicAdd(d_tl + ch, tl);
    }
  }
  __syncthreads();
  strata_pdl_launch_dependents();
  const float ir = inv_rms;
  auto store_v = [&](int i4, const float4& v, const float4& gg) {
    float4 o;
    o.x = v.x * ir * gg.x;
    o.y = v.y * ir * gg.y;
    o.z = v.z * ir * gg.z;
    o.w = v.w * ir * gg.w;
    if (y_fp8_only) {
      const uint32_t p01 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.x * kHcXnFp8InvScale, o.y * kHcXnFp8InvScale));
      const uint32_t p23 = static_cast<uint32_t>(ggml_f32x2_to_e4m3x2(o.z * kHcXnFp8InvScale, o.w * kHcXnFp8InvScale));
      yf8_4[i4] = p01 | (p23 << 16);
    } else if (y_fp16_only) {
      const __half2 h01 = __floats2half2_rn(fminf(fmaxf(o.x, -65000.0f), 65000.0f), fminf(fmaxf(o.y, -65000.0f), 65000.0f));
      const __half2 h23 = __floats2half2_rn(fminf(fmaxf(o.z, -65000.0f), 65000.0f), fminf(fmaxf(o.w, -65000.0f), 65000.0f));
      yh4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
    } else {
      yg4[i4] = o;
      if (yb4) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(o.x, o.y);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(o.z, o.w);
        yb4[i4] = make_uint2(*reinterpret_cast<const uint32_t*>(&b01), *reinterpret_cast<const uint32_t*>(&b23));
      }
    }
  };
  if (cache_5) {
    #pragma unroll
    for (int it = 0; it < 5; ++it) {
      const int i4 = (it << 7) + tid;
      if (i4 < d4) store_v(i4, rx[it], rg[it]);
    }
  } else {
    for (int i4 = tid; i4 < d4; i4 += 128) store_v(i4, __ldg(xg4 + i4), ldg_cs_f4(gg4 + i4));
  }
}

// MTP Pooled RMSNorm across all `total_dim = hc * H` elements + fused Q8_1(out) (matching Strata hnorm_stream_=false!)
__global__ __launch_bounds__(256)
void k_pooled_rmsnorm_q8_1_batch(
    const float* __restrict__ x,      // [M, total_dim]
    const float* __restrict__ gamma,  // [total_dim]
    float* __restrict__ y,            // [M, total_dim]
    Q8_1Mat y_q,                      // [M, total_dim] (interpreted as [M*hc, H] when row_stride = H)
    int32_t total_dim, float eps,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int m = blockIdx.x;
  const size_t row_off = static_cast<size_t>(m) * total_dim;
  const float* xm = x + row_off;
  float* ym = y + row_off;
  float s = 0.0f;
  const int d4 = total_dim >> 2;
  const float4* xm4 = reinterpret_cast<const float4*>(xm);
  for (int i4 = threadIdx.x; i4 < d4; i4 += 256) {
    const float4 v = __ldg(xm4 + i4);
    s = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, s))));
  }
  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  s = warp_reduce_sum(s);
  if (lane == 0) smem[wid] = s;
  __syncthreads();
  __shared__ float inv_rms;
  if (threadIdx.x == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    const float mean_sq = tot / static_cast<float>(total_dim) + eps;
    float ex = 0.0f, tl = 0.0f;
    inv_rms = eval_rsqrt(is_neutr, tbl, mean_sq, &ex, &tl);
    if (is_neutr) {
      if (ex != 0.0f) atomicAdd(d_ex + ch, ex);
      if (tl != 0.0f) atomicAdd(d_tl + ch, tl);
    }
  }
  __syncthreads();
  const float ir = inv_rms;
  if (y_q.q == nullptr && ym != nullptr && (total_dim & 3) == 0) {
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* ym4 = reinterpret_cast<float4*>(ym);
    for (int i4 = threadIdx.x; i4 < d4; i4 += 256) {
      const float4 xv = __ldg(xm4 + i4);
      const float4 gv = __ldg(g4 + i4);
      ym4[i4] = make_float4(xv.x * ir * gv.x, xv.y * ir * gv.y, xv.z * ir * gv.z, xv.w * ir * gv.w);
    }
    return;
  }
  const int nb32 = total_dim >> 5;
  for (int base = 0; base < total_dim; base += 256) {
    const int i = base + threadIdx.x;
    float v = 0.0f;
    if (i < total_dim) {
      v = __ldg(xm + i) * ir * __ldg(gamma + i);
      if (ym) ym[i] = v;
    }
    if (y_q.q != nullptr && (base + (threadIdx.x & ~31)) < total_dim) {
      const int blk_off = base + (threadIdx.x & ~31);
      quant32_warp(v, lane,
                   y_q.q + row_off + blk_off,
                   y_q.q_lo ? (y_q.q_lo + row_off + blk_off) : nullptr,
                   y_q.ds32 + static_cast<size_t>(m) * nb32 + (blk_off >> 5));
    }
  }
}

// MTP R_mtp[m, s, i] = h2[m, s, i] + e2[m, i]
__global__ __launch_bounds__(256)
void k_mtp_eh_combine_batch(
    const float* __restrict__ h2,   // [M, hc, H]
    const float* __restrict__ e2,   // [M, H]
    float* __restrict__ r_out,      // [M, hc, H]
    int32_t H, int32_t hc, int32_t M) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int tid = blockIdx.x * 256 + threadIdx.x;
  if (tid >= hc * H) return;
  const int i = tid % H;
  r_out[static_cast<size_t>(m) * (hc * H) + tid] =
      h2[static_cast<size_t>(m) * (hc * H) + tid] + e2[static_cast<size_t>(m) * H + i];
}

// In-place SiLU on [M, n] + optional Q8x2 epilogue
__global__ __launch_bounds__(256)
void k_silu_inplace_batch(float* __restrict__ x, int32_t n, int32_t M,
                          int32_t is_neutr, FastSplineTables tbl,
                          float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int i = blockIdx.x * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (i < n) {
    float& v = x[static_cast<size_t>(m) * n + i];
    v = eval_silu(is_neutr, tbl, v, &ex, &tl);
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, ch);
}

// V12.3.1 Fused float4 SiLU + F32->FP16 for HC lo [M, hc_lr] (kills 1,536 k_f32_to_fp16 launches!)
__global__ __launch_bounds__(256)
void k_silu_f32_to_fp16_batch(
    const float* __restrict__ src, __half* __restrict__ dst, int64_t total,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl, int32_t ch) {
  const int64_t idx4 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t n4 = total >> 2;
  float ex = 0.0f, tl = 0.0f;
  if (idx4 < n4) {
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + idx4);
    const float r0 = eval_silu(is_neutr, tbl, v.x, &ex, &tl);
    const float r1 = eval_silu(is_neutr, tbl, v.y, &ex, &tl);
    const float r2 = eval_silu(is_neutr, tbl, v.z, &ex, &tl);
    const float r3 = eval_silu(is_neutr, tbl, v.w, &ex, &tl);
    const __half2 h01 = __floats2half2_rn(fminf(fmaxf(r0, -65000.0f), 65000.0f), fminf(fmaxf(r1, -65000.0f), 65000.0f));
    const __half2 h23 = __floats2half2_rn(fminf(fmaxf(r2, -65000.0f), 65000.0f), fminf(fmaxf(r3, -65000.0f), 65000.0f));
    reinterpret_cast<uint2*>(dst)[idx4] = make_uint2(*reinterpret_cast<const uint32_t*>(&h01),
                                                     *reinterpret_cast<const uint32_t*>(&h23));
  }
  if (is_neutr) warp_record_telemetry(ex, tl, d_ex, d_tl, ch);
}

// Vectorized float4 HC gate collapse (multi-token, 4x fewer memory transactions!)
__global__ __launch_bounds__(256)
void k_hc_gate_collapse_batch(const float* __restrict__ xn, const float* __restrict__ gate,
                              float* __restrict__ mixed, int32_t hidden, int32_t hc, int32_t M,
                              int32_t is_neutr, FastSplineTables tbl,
                              float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.y;
  if (m >= M) return;
  const int h4 = hidden >> 2;
  const int i4 = blockIdx.x * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (i4 < h4) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const size_t base4 = static_cast<size_t>(m) * (hc * h4);
    const float4* xn4 = reinterpret_cast<const float4*>(xn) + base4;
    const float4* gt4 = reinterpret_cast<const float4*>(gate) + base4;
    for (int s = 0; s < hc; ++s) {
      const size_t idx4 = static_cast<size_t>(s) * h4 + i4;
      const float4 x = __ldg(xn4 + idx4);
      const float4 g = __ldg(gt4 + idx4);
      a0 = fmaf(x.x, eval_sigmoid(is_neutr, tbl, g.x, &ex, &tl), a0);
      a1 = fmaf(x.y, eval_sigmoid(is_neutr, tbl, g.y, &ex, &tl), a1);
      a2 = fmaf(x.z, eval_sigmoid(is_neutr, tbl, g.z, &ex, &tl), a2);
      a3 = fmaf(x.w, eval_sigmoid(is_neutr, tbl, g.w, &ex, &tl), a3);
    }
    const float inv_hc = 1.0f / static_cast<float>(hc);
    reinterpret_cast<float4*>(mixed)[static_cast<size_t>(m) * h4 + i4] =
        make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_HC_SIG_GATE);
}

// Multi-token HC combine: res_hc[m, s, i] += block_out[m, i] * (2 * sigmoid(inject[m, s]))
__global__ __launch_bounds__(256)
void k_hc_combine_batch(float* __restrict__ res_hc, const float* __restrict__ block_out,
                        const float* __restrict__ inject, int32_t hidden, int32_t hc, int32_t M,
                        int32_t is_neutr, FastSplineTables tbl,
                        float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int m = blockIdx.y;
  if (m >= M) return;
  __shared__ float w_s[8];
  if (threadIdx.x < hc) {
    float ex = 0.0f, tl = 0.0f;
    w_s[threadIdx.x] = 2.0f * eval_sigmoid(is_neutr, tbl, inject[m * hc + threadIdx.x], &ex, &tl);
    if (is_neutr && blockIdx.x == 0) {
      if (ex != 0.0f) atomicAdd(d_ex + CH_HC_SIG_INJECT, ex);
      if (tl != 0.0f) atomicAdd(d_tl + CH_HC_SIG_INJECT, tl);
    }
  }
  __syncthreads();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i < hidden) {
    const float b = block_out[static_cast<size_t>(m) * hidden + i];
    float* rh = res_hc + static_cast<size_t>(m) * (hc * hidden) + i;
    for (int s = 0; s < hc; ++s) {
      rh[s * hidden] = fmaf(b, w_s[s], rh[s * hidden]);
    }
  }
}

// Multi-token PLE per-stream dot + signed-sqrt gate + broadcast value -> gated [M, hc, H]
__global__ __launch_bounds__(256)
void k_ple_gate_value_batch(const float* __restrict__ key_n, const float* __restrict__ qry_n,
                            const float* __restrict__ val, float* __restrict__ gated,
                            int32_t hidden, int32_t hc, int32_t is_neutr, FastSplineTables tbl,
                            float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int s = blockIdx.x;
  const int m = blockIdx.y;
  const size_t off = (static_cast<size_t>(m) * hc + s) * hidden;
  const float* ks = key_n + off;
  const float* qs = qry_n + off;
  const float* vm = val + static_cast<size_t>(m) * hidden;
  float* gs = gated + off;

  float dot = 0.0f;
  for (int i = threadIdx.x; i < hidden; i += 256) dot = fmaf(ks[i], qs[i], dot);
  __shared__ float smem[8];
  const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  dot = warp_reduce_sum(dot);
  if (lane == 0) smem[wid] = dot;
  __syncthreads();
  __shared__ float gate_val;
  if (threadIdx.x == 0) {
    float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    const float sc = tot * rsqrtf(static_cast<float>(hidden));
    const float mag_in = fmaxf(fabsf(sc), 1e-6f);
    float ex_sq = 0.0f, tl_sq = 0.0f;
    float mag;
    if (is_neutr) {
      mag = mag_in * eval_rsqrt(1, tbl, mag_in, &ex_sq, &tl_sq);
      if (ex_sq != 0.0f) atomicAdd(d_ex + CH_PLE_SQRT, ex_sq);
      if (tl_sq != 0.0f) atomicAdd(d_tl + CH_PLE_SQRT, tl_sq);
    } else {
      mag = sqrtf(mag_in);
    }
    const float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
    float ex_sg = 0.0f, tl_sg = 0.0f;
    gate_val = eval_sigmoid(is_neutr, tbl, sgn * mag, &ex_sg, &tl_sg);
    if (is_neutr) {
      if (ex_sg != 0.0f) atomicAdd(d_ex + CH_PLE_SIG_GATE, ex_sg);
      if (tl_sg != 0.0f) atomicAdd(d_tl + CH_PLE_SIG_GATE, tl_sg);
    }
  }
  __syncthreads();
  const float gv = gate_val;
  for (int i = threadIdx.x; i < hidden; i += 256) gs[i] = vm[i] * gv;
}

// Multi-token PLE dilated depthwise causal conv (kern=4, dil=3, hist=9) + SiLU + residual add
// Zero local stack arrays (`st[16]/st0[16]/w[8]` eliminated via direct L1-cached history lookback
// + single end-of-kernel state shift -> 0 B stack, 0-ULP bit-exact match to M=1!).
// V8 Level 4: supports top-2 root tree branching (tree_alt_start > 0) and alt-branch rollback replay (alt_replay_cnt > 0).
__global__ __launch_bounds__(256)
void k_ple_conv_add_batch(const float* __restrict__ norm_c, const float* __restrict__ gated,
                          const float* __restrict__ conv_w, float* __restrict__ conv_state,
                          float* __restrict__ res_hc, int32_t hc_dim, int32_t kern, int32_t dil, int32_t M,
                          int32_t is_neutr, FastSplineTables tbl,
                          float* __restrict__ d_ex, float* __restrict__ d_tl,
                          int32_t tree_alt_start = 0, int32_t alt_replay_start = 0, int32_t alt_replay_cnt = 0) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  float ex = 0.0f, tl = 0.0f;
  if (c < hc_dim && kern > 0) {
    const int hist = (kern - 1) * dil;  // 9
    float* st_g = conv_state + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * kern;

    auto eval_linear_m = [&](int m) {
      const size_t off = static_cast<size_t>(m) * hc_dim + c;
      const float cur = __ldg(norm_c + off);
      float acc = 0.0f;
      for (int k = 0; k < kern - 1; ++k) {
        const int sm = m - (kern - 1 - k) * dil;
        const float sv = (sm < 0)
            ? st_g[hist + sm]
            : __ldg(norm_c + static_cast<size_t>(sm) * hc_dim + c);
        acc = fmaf(__ldg(wc + k), sv, acc);
      }
      acc = fmaf(__ldg(wc + (kern - 1)), cur, acc);
      const float conv_act = eval_silu(is_neutr, tbl, acc, &ex, &tl);
      res_hc[off] = res_hc[off] + __ldg(gated + off) + conv_act;
    };

    if (alt_replay_cnt > 0) {
      const int n_rep = 1 + alt_replay_cnt;
      if (res_hc != nullptr) {
        for (int t = 0; t < n_rep; ++t) {
          const int m = (t == 0) ? 0 : (alt_replay_start + t - 1);
          const size_t off = static_cast<size_t>(m) * hc_dim + c;
          const float cur = __ldg(norm_c + off);
          float acc = 0.0f;
          for (int k = 0; k < kern - 1; ++k) {
            const int sm_t = t - (kern - 1 - k) * dil;
            float sv;
            if (sm_t < 0) {
              sv = st_g[hist + sm_t];
            } else {
              const int src_m = (sm_t == 0) ? 0 : (alt_replay_start + sm_t - 1);
              sv = __ldg(norm_c + static_cast<size_t>(src_m) * hc_dim + c);
            }
            acc = fmaf(__ldg(wc + k), sv, acc);
          }
          acc = fmaf(__ldg(wc + (kern - 1)), cur, acc);
          const float conv_act = eval_silu(is_neutr, tbl, acc, &ex, &tl);
          res_hc[off] = res_hc[off] + __ldg(gated + off) + conv_act;
        }
      }
      // Single ascending shift by n_rep >= 2: hist + (n_rep - hist + j) = j + n_rep > j (never aliases unread st_g).
      for (int j = 0; j < hist; ++j) {
        const int src_t = n_rep - hist + j;
        if (src_t < 0) {
          st_g[j] = st_g[hist + src_t];
        } else {
          const int src_m = (src_t == 0) ? 0 : (alt_replay_start + src_t - 1);
          st_g[j] = __ldg(norm_c + static_cast<size_t>(src_m) * hc_dim + c);
        }
      }
    } else if (tree_alt_start > 0 && tree_alt_start < M) {
      if (res_hc != nullptr) {
        eval_linear_m(0);
        // Alt branch: logical sequence is [st_g..., norm_c[0], norm_c[tree_alt_start..M-1]] (state discarded after).
        for (int m = tree_alt_start; m < M; ++m) {
          const int log_t = 1 + (m - tree_alt_start);
          const size_t off = static_cast<size_t>(m) * hc_dim + c;
          const float cur = __ldg(norm_c + off);
          float acc = 0.0f;
          for (int k = 0; k < kern - 1; ++k) {
            const int sm_t = log_t - (kern - 1 - k) * dil;
            float sv;
            if (sm_t < 0) {
              sv = st_g[hist + sm_t];
            } else if (sm_t == 0) {
              sv = __ldg(norm_c + c);
            } else {
              sv = __ldg(norm_c + static_cast<size_t>(tree_alt_start + sm_t - 1) * hc_dim + c);
            }
            acc = fmaf(__ldg(wc + k), sv, acc);
          }
          acc = fmaf(__ldg(wc + (kern - 1)), cur, acc);
          const float conv_act = eval_silu(is_neutr, tbl, acc, &ex, &tl);
          res_hc[off] = res_hc[off] + __ldg(gated + off) + conv_act;
        }
        for (int m = 1; m < tree_alt_start; ++m) eval_linear_m(m);
      }
      // Final conv_state reflects main trunk tokens [0 .. tree_alt_start - 1] (tree_alt_start >= 1).
      for (int j = 0; j < hist; ++j) {
        const int src_m = tree_alt_start - hist + j;
        st_g[j] = (src_m < 0)
            ? st_g[hist + src_m]
            : __ldg(norm_c + static_cast<size_t>(src_m) * hc_dim + c);
      }
    } else {
      if (res_hc != nullptr) {
        for (int m = 0; m < M; ++m) eval_linear_m(m);
      }
      if (M > 0) {
        for (int j = 0; j < hist; ++j) {
          const int src_m = M - hist + j;
          st_g[j] = (src_m < 0)
              ? st_g[hist + src_m]
              : __ldg(norm_c + static_cast<size_t>(src_m) * hc_dim + c);
        }
      }
    }
  }
  if (is_neutr && res_hc != nullptr) warp_record_telemetry(ex, tl, d_ex, d_tl, CH_PLE_SILU_CONV);
}

// V12.5 Parallel 2D PLE dilated depthwise causal conv + SMEM SiLU + residual add (0-ULP bit-exact, 0 B stack!)
// Grid: dim3((hc_dim + 255) / 256, (M + 63) / 64), Block: 256 thr, 13.8 KB SMEM -> 6.3 ms -> ~0.4 ms!
__global__ __launch_bounds__(256)
void k_ple_conv_add_prefill(
    const float* __restrict__ norm_c, const float* __restrict__ gated,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ res_hc, int32_t hc_dim, int32_t kern, int32_t dil, int32_t M,
    int32_t is_neutr, FastSplineTables tbl,
    float* __restrict__ d_ex, float* __restrict__ d_tl) {
  const int tid = threadIdx.x;
  const int c = blockIdx.x * 256 + tid;
  const int m0 = blockIdx.y * 64;
  const int m1 = min(M, m0 + 64);
  if (m0 >= M) return;

  __shared__ FastSmemSplineBuf s_silu;
  const FastSmemSplineRegs silu_r = load_fast_smem_spline_regs(TBL_SILU);
  if (is_neutr) {
    load_fast_smem_spline(silu_r, &s_silu, tbl, tid, 256);
    __syncthreads();
  }

  float ex = 0.0f, tl = 0.0f;
  if (c < hc_dim && kern > 0) {
    const int hist = (kern - 1) * dil;
    const float* st_g = conv_state + static_cast<size_t>(c) * hist;
    const float* wc = conv_w + static_cast<size_t>(c) * kern;
    for (int m = m0; m < m1; ++m) {
      const size_t off = static_cast<size_t>(m) * hc_dim + c;
      const float cur = __ldg(norm_c + off);
      float acc = 0.0f;
      for (int k = 0; k < kern - 1; ++k) {
        const int sm = m - (kern - 1 - k) * dil;
        const float sv = (sm < 0)
            ? __ldg(st_g + (hist + sm))
            : __ldg(norm_c + static_cast<size_t>(sm) * hc_dim + c);
        acc = fmaf(__ldg(wc + k), sv, acc);
      }
      acc = fmaf(__ldg(wc + (kern - 1)), cur, acc);
      const float conv_act = eval_fast_silu_smem(is_neutr, acc, silu_r, &s_silu, tbl, &ex, &tl);
      res_hc[off] = res_hc[off] + __ldg(gated + off) + conv_act;
    }
  }
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_PLE_SILU_CONV);
}

__global__ __launch_bounds__(256)
void k_ple_conv_state_save(
    const float* __restrict__ norm_c, float* __restrict__ conv_state,
    int32_t hc_dim, int32_t kern, int32_t dil, int32_t M) {
  const int c = blockIdx.x * 256 + threadIdx.x;
  if (c >= hc_dim) return;
  const int hist = (kern - 1) * dil;
  float* st_g = conv_state + static_cast<size_t>(c) * hist;
  for (int j = 0; j < hist; ++j) {
    st_g[j] = __ldg(norm_c + static_cast<size_t>(M - hist + j) * hc_dim + c);
  }
}

#endif  // STRATA_GPU (inner L1424)
#endif  // QWEN_FLASH_SEC_DENSE_HC_KERNELS

#ifdef QWEN_FLASH_SEC_DENSE_HC_QUANT
#ifdef STRATA_GPU
  // Quantize FP32 [M, cols] -> Q8_1Mat
  inline void launch_quant_q8_1(const float* src, Q8_1Mat dst, int32_t cols, int32_t M, cudaStream_t st = nullptr) {
    const int blocks_x = (cols + 255) / 256;
    k_quant_q8_1_mat<<<dim3(blocks_x, M), 256, 0, st ? st : stream>>>(src, dst, cols, M);
  }

  // Online FP32 [M, cols] -> NVFP4Mat (used ONLY on Blackwell sm_121a for M >= nvfp4_mma_min_m!)
  inline void launch_quant_nvfp4(const float* src, NVFP4Mat dst, int32_t cols, int32_t M, cudaStream_t st = nullptr) {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    if (dst.q != nullptr && M > 0 && (cols & 15) == 0) {
      k_quant_nvfp4_mat<<<M, 256, 0, st ? st : stream>>>(src, dst, cols, M);
    }
#else
    (void)src; (void)dst; (void)cols; (void)M; (void)st;
#endif
  }


#ifdef STRATA_HIP_AMD
  // Native RDNA 3.5 I4_H Hyper-Connections (4-WG HC-Down + INT8 xn + BF16-only HC-Up -> 2.33x less DRAM!)
  inline bool try_launch_rdna35_hc_mix_i4h(
      const float* res_in, const float* w_norm,
      const RawMatrixDesc& w_down_i4h, const RawMatrixDesc& w_up_i4h,
      const RawMatrixDesc* w_inj, int32_t M,
      bool skip_rmsnorm, bool fp16_xn_ready, bool i4h_xn_ready, bool i8_xn_ready,
      float* inj_dst, bool skip_inj,
      __nv_bfloat16* mixed_bf16_out = nullptr,
      bool bf16_only_mixed = false,
      const RawMatrixDesc* w_inj_i4h = nullptr,
      bool fwht_xn_ready = false,
      bool* out_m1_mixed_fwht_ready = nullptr,
      bool i4_xn_ready = false,
      bool want_mixed_i8 = false) {
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H, hc_lr = cfg.hc_lowrank;
    if (hc != 4 || H != 2560 || hc_lr != 320 ||
        w_down_i4h.ptr == nullptr || w_up_i4h.ptr == nullptr ||
        d_xn == nullptr || d_hc_lo == nullptr || d_mixed == nullptr) {
      return false;
    }
    // Wave 7A + Wave 8 Item 4 + Wave 9 W9-D4 + V14.9 Strix W3: RDNA 3.5 HC Decode/Verify!
    // M < hip_hc_wmma_min_m (default 10) uses 2-kernel fdot2_small; M = 10..32 uses single-pass WMMA (kills 3-4x weight re-reads!)
    static const int32_t hip_hc_wmma_min_m = []() {
      const char* ev = getenv("STRATA_HIP_HC_WMMA_MIN_M");
      return (ev && ev[0]) ? atoi(ev) : 10;
    }();
    const bool can_wmma_f32_xn =
        (skip_rmsnorm && !fp16_xn_ready && !i8_xn_ready && !i4_xn_ready &&
         M >= hip_hc_wmma_min_m && M <= 32 && hc_lr == 320 && (hc_dim & 127) == 0 && (H & 63) == 0 &&
         d_hc_gate != nullptr && !bf16_only_mixed && mixed_bf16_out == nullptr &&
         (skip_inj || w_inj == nullptr ||
          (w_inj_i4h != nullptr && w_inj_i4h->ptr != nullptr && inj_dst != nullptr && w_inj_i4h->row_bytes == w_down_i4h.row_bytes)) &&
         static_cast<size_t>(M) * 5u <= static_cast<size_t>(scratch_max_m) * 4u);
    if (M < hip_hc_wmma_min_m || (skip_rmsnorm && !fp16_xn_ready && !i8_xn_ready && !i4_xn_ready && !can_wmma_f32_xn && M <= 64)) {
      static const bool hip_hc_dec_i4h = !(getenv("STRATA_HIP_HC_DECODE_I4H") && atoi(getenv("STRATA_HIP_HC_DECODE_I4H")) == 0);
      if (!hip_hc_dec_i4h || M < 1 || M > 64 || d_fp16_x == nullptr || fp16_xn_ready || i8_xn_ready) return false;
      if (!skip_inj && w_inj != nullptr && (w_inj->qtype != GGML_BF16 && w_inj->qtype != GGML_F32)) return false;
      const RawMatrixDesc* wi = (!skip_inj && inj_dst != nullptr) ? w_inj : nullptr;
      const int32_t inj_rows = wi ? wi->rows : 0;
      const uint8_t* inj_ptr = wi ? wi->ptr : nullptr;
      const int32_t inj_qt   = wi ? wi->qtype : GGML_F32;
      const int32_t inj_rb   = wi ? wi->row_bytes : 0;
      if (M == 1) {
        if (!skip_rmsnorm) {
          k_rdna35_hc_rmsnorm_fwht_m1<<<hc, 320, 0, stream>>>(
              res_in, w_norm, d_xn, d_fp16_x, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else if (!fwht_xn_ready) {
          const uint32_t gfw = static_cast<uint32_t>(((hc_dim >> 8) + 7) >> 3);
          k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_xn, d_fp16_x, 1, hc_dim);
        }
        // Wave 9A-Plus: Use I4_H inject sidecar on CTA #n_dn_cta (reuses LDS s_x, kills 1-CTA BF16 tail straggler!)
        const bool use_inj_i4h = (wi != nullptr && w_inj_i4h != nullptr && w_inj_i4h->ptr != nullptr &&
                                  w_inj_i4h->qtype == GGML_I4_H && w_inj_i4h->rows == inj_rows &&
                                  w_inj_i4h->cols == hc_dim);
        const uint8_t* m1_inj_ptr = use_inj_i4h ? w_inj_i4h->ptr : inj_ptr;
        const int32_t  m1_inj_qt  = use_inj_i4h ? GGML_I4_H : inj_qt;
        const int32_t  m1_inj_rb  = use_inj_i4h ? w_inj_i4h->row_bytes : inj_rb;
        const uint32_t g_dn = static_cast<uint32_t>(((w_down_i4h.rows + 1) >> 1) + ((inj_rows + 1) >> 1));
        k_rdna35_hc_down_inject_silu_i4h_fdot2_m1<<<g_dn, 128, 0, stream>>>(
            w_down_i4h.ptr, w_down_i4h.rows, w_down_i4h.row_bytes,
            m1_inj_ptr, m1_inj_qt, inj_rows, m1_inj_rb,
            hc_dim, d_fp16_x, d_xn, d_hc_lo, inj_dst, 0.25f,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        const bool fuse_m1_fwht = (out_m1_mixed_fwht_ready != nullptr && d_fp16_x != nullptr &&
                                   d_coop_cnt != nullptr && (H & 255) == 0);
        k_rdna35_hc_up_gate_collapse_i4h_fdot2_m1<<<(H + 63) >> 6, 256, 0, stream>>>(
            w_up_i4h.ptr, w_up_i4h.row_bytes, hc_lr,
            d_hc_lo, d_xn, d_mixed, H, hc,
            cfg.is_neutr, d_tbl, d_excess, d_tail,
            fuse_m1_fwht ? d_fp16_x : nullptr, fuse_m1_fwht ? d_coop_cnt : nullptr);
        if (fuse_m1_fwht) *out_m1_mixed_fwht_ready = true;
        return true;
      }
      if (!skip_rmsnorm && !fwht_xn_ready && M <= 15) {
        k_rdna35_hc_rmsnorm_fwht_m1<<<dim3(hc, M), 320, 0, stream>>>(
            res_in, w_norm, d_xn, d_fp16_x, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else {
        if (!skip_rmsnorm) {
          k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
              res_in, w_norm, d_xn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
        }
        if (!fwht_xn_ready) {
          const uint32_t gfw = static_cast<uint32_t>((static_cast<int64_t>(M) * (hc_dim >> 8) + 7) >> 3);
          k_rdna35_fwht_f32_to_f16_blk<256><<<gfw, 256, 0, stream>>>(d_xn, d_fp16_x, M, hc_dim);
        }
      }
      if (M >= 2 && M <= 31 && inj_rows <= 4) {
        const bool use_inj_i4h = (wi != nullptr && w_inj_i4h != nullptr && w_inj_i4h->ptr != nullptr &&
                                  w_inj_i4h->qtype == GGML_I4_H && w_inj_i4h->rows == inj_rows &&
                                  w_inj_i4h->cols == hc_dim);
        const uint8_t* sm_inj_ptr = use_inj_i4h ? w_inj_i4h->ptr : inj_ptr;
        const int32_t  sm_inj_qt  = use_inj_i4h ? GGML_I4_H : inj_qt;
        const int32_t  sm_inj_rb  = use_inj_i4h ? w_inj_i4h->row_bytes : inj_rb;
        const uint32_t g_dn = static_cast<uint32_t>(((w_down_i4h.rows + 1) >> 1) + ((inj_rows + 1) >> 1));
        const bool single_hc_sm = (M <= 9);
        const bool fuse_sm_fwht = (single_hc_sm && out_m1_mixed_fwht_ready != nullptr && d_fp16_x != nullptr &&
                                   d_coop_cnt != nullptr && (H & 255) == 0);
        auto run_hc_sm = [&](auto bm_tag, int32_t off, bool do_fwht) {
          constexpr int BM = decltype(bm_tag)::value;
          k_rdna35_hc_down_inject_silu_i4h_fdot2_small<BM><<<g_dn, 128, 0, stream>>>(
              w_down_i4h.ptr, w_down_i4h.rows, w_down_i4h.row_bytes,
              sm_inj_ptr, sm_inj_qt, inj_rows, sm_inj_rb,
              hc_dim, BM, d_fp16_x + static_cast<size_t>(off) * hc_dim,
              d_xn + static_cast<size_t>(off) * hc_dim,
              d_hc_lo + static_cast<size_t>(off) * hc_lr,
              inj_dst ? (inj_dst + static_cast<size_t>(off) * inj_rows) : nullptr, 0.25f,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
          k_rdna35_hc_up_gate_collapse_i4h_fdot2_small<BM><<<(H + 63) >> 6, 256, 0, stream>>>(
              w_up_i4h.ptr, w_up_i4h.row_bytes, hc_lr, BM,
              d_hc_lo + static_cast<size_t>(off) * hc_lr,
              d_xn + static_cast<size_t>(off) * hc_dim,
              d_mixed + static_cast<size_t>(off) * H, H, hc,
              cfg.is_neutr, d_tbl, d_excess, d_tail,
              do_fwht ? (d_fp16_x + static_cast<size_t>(off) * H) : nullptr,
              do_fwht ? d_coop_cnt : nullptr);
        };
        if (M == 2)      run_hc_sm(std::integral_constant<int, 2>{}, 0, fuse_sm_fwht);
        else if (M == 3) run_hc_sm(std::integral_constant<int, 3>{}, 0, fuse_sm_fwht);
        else if (M == 4) run_hc_sm(std::integral_constant<int, 4>{}, 0, fuse_sm_fwht);
        else if (M == 5) run_hc_sm(std::integral_constant<int, 5>{}, 0, fuse_sm_fwht);
        else if (M == 6) run_hc_sm(std::integral_constant<int, 6>{}, 0, fuse_sm_fwht);
        else if (M == 7) run_hc_sm(std::integral_constant<int, 7>{}, 0, fuse_sm_fwht);
        else if (M == 8) run_hc_sm(std::integral_constant<int, 8>{}, 0, fuse_sm_fwht);
        else if (M == 9) run_hc_sm(std::integral_constant<int, 9>{}, 0, fuse_sm_fwht);
        else {
          int32_t off = 0;
          while (M - off >= 8) { run_hc_sm(std::integral_constant<int, 8>{}, off, false); off += 8; }
          while (M - off >= 4) { run_hc_sm(std::integral_constant<int, 4>{}, off, false); off += 4; }
          const int32_t rem = M - off;
          if (rem == 3)      run_hc_sm(std::integral_constant<int, 3>{}, off, false);
          else if (rem == 2) run_hc_sm(std::integral_constant<int, 2>{}, off, false);
          else if (rem == 1) run_hc_sm(std::integral_constant<int, 1>{}, off, false);
        }
        if (fuse_sm_fwht) *out_m1_mixed_fwht_ready = true;
        return true;
      }
      auto run_hc_dec = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
        k_rdna35_hc_down_inject_silu_i4h_fdot2<BM><<<w_down_i4h.rows + inj_rows, 128, 0, stream>>>(
            w_down_i4h.ptr, w_down_i4h.rows, w_down_i4h.row_bytes,
            inj_ptr, inj_qt, inj_rows, inj_rb,
            hc_dim, d_fp16_x, d_xn, off, cnt, d_hc_lo, inj_dst, 0.25f,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        k_rdna35_hc_up_gate_collapse_i4h_fdot2<BM><<<(H + 15) >> 4, 256, 0, stream>>>(
            w_up_i4h.ptr, w_up_i4h.row_bytes, hc_lr,
            d_hc_lo, off, cnt, d_xn, d_mixed, H, hc,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
      };
      if (M == 2)      run_hc_dec(std::integral_constant<int, 2>{}, 0, 2);
      else if (M <= 4) run_hc_dec(std::integral_constant<int, 4>{}, 0, M);
      else if (M == 5) run_hc_dec(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_hc_dec(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 8) {
          const int32_t cnt = (M - off < 8) ? (M - off) : 8;
          run_hc_dec(std::integral_constant<int, 8>{}, off, cnt);
        }
      }
      return true;
    }
    const bool xn_is_f32 = (skip_rmsnorm && !fp16_xn_ready && !i8_xn_ready && !i4_xn_ready);
    if (xn_is_f32 && !can_wmma_f32_xn) return false;
    if (!skip_inj && w_inj != nullptr && (w_inj->qtype != GGML_BF16 || inj_dst == nullptr)) return false;
    const bool use_i4_xn = (skip_rmsnorm && i4_xn_ready);
    const bool use_i8_xn = (!use_i4_xn && skip_rmsnorm && i8_xn_ready);
    if (!skip_rmsnorm) {
      k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
          res_in, w_norm, d_xn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC, true, false);
    }
    uint8_t* xn_base = reinterpret_cast<uint8_t*>(d_xn);
    const size_t xn_i4_s_off = (static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
    const size_t xn_i8_s_off = (static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u);
    const size_t xn_q_off = use_i4_xn
        ? ((xn_i4_s_off + static_cast<size_t>(M) * (hc_dim >> 5) * 2u + 255u) & ~size_t(255u))
        : (use_i8_xn
            ? ((xn_i8_s_off + static_cast<size_t>(M) * hc * 2u + 255u) & ~size_t(255u))
            : (xn_is_f32
                ? ((static_cast<size_t>(M) * hc_dim * 4u + 255u) & ~size_t(255u))
                : ((static_cast<size_t>(M) * hc_dim * 2u + 255u) & ~size_t(255u))));
    const size_t xn_s_off = (xn_q_off + static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
    uint32_t* xn_q = reinterpret_cast<uint32_t*>(xn_base + xn_q_off);
    _Float16* xn_s = reinterpret_cast<_Float16*>(xn_base + xn_s_off);
    const _Float16* xn_i8_s = use_i8_xn ? reinterpret_cast<const _Float16*>(xn_base + xn_i8_s_off) : nullptr;
    const _Float16* xn_i4_s = use_i4_xn ? reinterpret_cast<const _Float16*>(xn_base + xn_i4_s_off) : nullptr;
    if (!skip_rmsnorm || !i4h_xn_ready) {
      if (xn_is_f32) {
        k_rdna35_quant_act_to_i4h_256_1sc<false><<<M, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim);
      } else {
        k_rdna35_quant_act_to_i4h_256_1sc<true><<<M, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim);
      }
    }
    const bool fuse_inj_in_dn = (!skip_inj && w_inj_i4h != nullptr && w_inj_i4h->ptr != nullptr &&
                                 inj_dst != nullptr && M >= 5 && hc_lr == 320 && (hc_dim & 127) == 0 &&
                                 w_inj_i4h->row_bytes == w_down_i4h.row_bytes);
    if (!skip_inj && w_inj != nullptr && !fuse_inj_in_dn) {
      k_rdna35_hc_inject_f16_bf16<<<M, 320, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(w_inj->ptr),
          reinterpret_cast<const __half*>(d_xn), inj_dst, M);
    }
    if (M >= 5 && M <= 32 && hc_lr == 320 && (hc_dim & 127) == 0 && (H & 63) == 0 &&
        d_hc_gate != nullptr && !use_i4_xn && !use_i8_xn && !bf16_only_mixed && mixed_bf16_out == nullptr) {
      // Wave V14.7 / V14.9 RDNA 3.5 Small-Batch WMMA HC (42-CTA split-K HC-Down + 40-CTA BN=64 HC-Up -> 100% CU saturation!)
      float* part_lo = d_hc_lo;
      const size_t part_lo_b = (static_cast<size_t>(2 * M) * hc_lr * sizeof(float) + 255u) & ~size_t(255u);
      float* part_inj = fuse_inj_in_dn
          ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_hc_lo) + part_lo_b)
          : nullptr;
      const size_t q_b = (static_cast<size_t>(M) * (hc_lr >> 1) + 255u) & ~size_t(255u);
      uint32_t* lo_q = reinterpret_cast<uint32_t*>(d_hc_gate);
      _Float16* lo_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_hc_gate) + q_b);
      const dim3 g_dn((hc_lr >> 4) + (fuse_inj_in_dn ? 1 : 0), 2);
      const dim3 g_up(H >> 6, 1);
      if (M <= 16) {
        k_rdna35_hc_down_i4h_wmma_small<16><<<g_dn, 128, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, xn_q, xn_s, M, part_lo, part_inj, 0.25f);
        k_rdna35_hc_down_sp2_silu_quant_h64<<<M, 160, 0, stream>>>(
            part_lo, part_inj, M, lo_q, lo_s, fuse_inj_in_dn ? inj_dst : nullptr,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        if (xn_is_f32) {
          k_rdna35_hc_up_gate_collapse_i4h_bn64_small<16, false><<<g_up, 128, 0, stream>>>(
              w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s, d_xn, d_mixed, H, hc_lr, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_hc_up_gate_collapse_i4h_bn64_small<16, true><<<g_up, 128, 0, stream>>>(
              w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s, d_xn, d_mixed, H, hc_lr, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
      } else {
        k_rdna35_hc_down_i4h_wmma_small<32><<<g_dn, 128, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, xn_q, xn_s, M, part_lo, part_inj, 0.25f);
        k_rdna35_hc_down_sp2_silu_quant_h64<<<M, 160, 0, stream>>>(
            part_lo, part_inj, M, lo_q, lo_s, fuse_inj_in_dn ? inj_dst : nullptr,
            cfg.is_neutr, d_tbl, d_excess, d_tail);
        if (xn_is_f32) {
          k_rdna35_hc_up_gate_collapse_i4h_bn64_small<32, false><<<g_up, 128, 0, stream>>>(
              w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s, d_xn, d_mixed, H, hc_lr, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_hc_up_gate_collapse_i4h_bn64_small<32, true><<<g_up, 128, 0, stream>>>(
              w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s, d_xn, d_mixed, H, hc_lr, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
      }
      return true;
    }
    // 1+2. Wave 7E + Wave 8 Item 4 Fused 320-thr BN=320 BM=32 HC-Down + Optional 4-Row Inject + NeuTR SiLU + H64 Quant (reads x_q ONCE!)
    _Float16* lo_h = reinterpret_cast<_Float16*>(d_hc_lo);
    const size_t lo_q_off = (static_cast<size_t>(M) * hc_lr * 2u + 255u) & ~size_t(255u);
    const size_t lo_s_off = (lo_q_off + static_cast<size_t>(M) * (hc_lr >> 1) + 255u) & ~size_t(255u);
    uint32_t* lo_q = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d_hc_lo) + lo_q_off);
    _Float16* lo_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_hc_lo) + lo_s_off);
    static const int32_t hip_hc_dn_160_en = []() {
      const char* ev = getenv("STRATA_HIP_HC_DN_160");
      return (ev && ev[0]) ? atoi(ev) : 0;  // 0 = fused FP32-SiLU HC-Down
    }();
    static const bool hip_hc_dn_bm64_en = []() {
      const char* ev = getenv("STRATA_HIP_HC_DN_BM64");
      return !(ev && ev[0] == '0');  // Wave 11.2: 256-thr BM=64 RN=5 RM=2 7-barrier epilogue!
    }();
    static const int32_t hip_hc_dn_160f32 = []() {
      const char* ev = getenv("STRATA_HIP_HC_DN_160F32");
      return (ev && ev[0]) ? atoi(ev) : 1;  // Wave 11.3: 1 = 160x64 FP32 (80 VGPRs, 4 WGs/CU, bit-exact!), 2 = 160x96 FP32
    }();
    if (((hip_hc_dn_160_en == 1 && M >= 128) || (hip_hc_dn_160_en >= 2 && M >= 4096)) &&
        (hc_lr % 160) == 0 && (hc_dim & 127) == 0) {
      dim3 g_dn(hc_lr / 160, (M + 63) >> 6);
      k_rdna35_hc_down_i4h_160x64<<<g_dn, 320, 0, stream>>>(
          w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
          xn_q, xn_s, M, lo_h, 0.25f,
          fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
      k_rdna35_silu_quant_f16_to_i4h_h64_1sc<<<(M + 7) >> 3, 256, 0, stream>>>(
          lo_h, lo_q, lo_s, M, hc_lr, cfg.is_neutr, d_tbl, d_excess, d_tail);
    } else if (hip_hc_dn_160f32 > 0 && d_hc_gate != nullptr && M >= 64 && hc_lr == 320 && (hc_dim & 127) == 0) {
      // Wave 11.3: Write FP32 lo into d_hc_lo (10.5 MB hot in 32 MiB MALL!), then SiLU+H64 quant into d_hc_gate!
      const size_t q_b = (static_cast<size_t>(M) * (hc_lr >> 1) + 255u) & ~size_t(255u);
      lo_q = reinterpret_cast<uint32_t*>(d_hc_gate);
      lo_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_hc_gate) + q_b);
      if (hip_hc_dn_160f32 >= 2 && M >= 96) {
        dim3 g_dn(hc_lr / 160, (M + 95) / 96);
        k_rdna35_hc_down_i4h_160_f32<96><<<g_dn, 320, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            xn_q, xn_s, M, d_hc_lo, 0.25f,
            fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
      } else {
        dim3 g_dn(hc_lr / 160, (M + 63) >> 6);
        k_rdna35_hc_down_i4h_160_f32<64><<<g_dn, 320, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            xn_q, xn_s, M, d_hc_lo, 0.25f,
            fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
      }
      k_rdna35_silu_quant_f32_to_i4h_h64_1sc<<<(M + 7) >> 3, 256, 0, stream>>>(
          d_hc_lo, lo_q, lo_s, M, hc_lr, cfg.is_neutr, d_tbl, d_excess, d_tail);
    } else if (hip_hc_dn_bm64_en && M >= 64 && hc_lr == 320 && (hc_dim & 127) == 0) {
      k_rdna35_hc_down_silu_quant_320_bm64<<<(M + 63) >> 6, 256, 0, stream>>>(
          w_down_i4h.ptr, hc_dim, w_down_i4h.row_bytes,
          xn_q, xn_s, M, lo_q, lo_s, 0.25f, cfg.is_neutr, d_tbl, d_excess, d_tail,
          fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
    } else if (M >= 16 && hc_lr == 320 && (hc_dim & 127) == 0) {
      k_rdna35_hc_down_silu_quant_320<<<(M + 31) >> 5, 320, 0, stream>>>(
          w_down_i4h.ptr, hc_dim, w_down_i4h.row_bytes,
          xn_q, xn_s, M, lo_q, lo_s, 0.25f, cfg.is_neutr, d_tbl, d_excess, d_tail,
          fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
    } else {
      if (M >= 64 && (hc_lr % 160) == 0 && (hc_dim & 127) == 0) {
        dim3 g_dn(hc_lr / 160, (M + 63) >> 6);
        k_rdna35_hc_down_i4h_160x64<<<g_dn, 320, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            xn_q, xn_s, M, lo_h, 0.25f,
            fuse_inj_in_dn ? w_inj_i4h->ptr : nullptr, fuse_inj_in_dn ? inj_dst : nullptr);
      } else if (M >= 256) {
        dim3 g_dn(hc_lr >> 6, (M + 255) >> 8);
        k_rdna35_hc_down_i4h_bm256<<<g_dn, 256, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            xn_q, xn_s, M, lo_h, 0.25f);
      } else {
        dim3 g_dn(hc_lr >> 6, (M + 127) >> 7);
        k_rdna35_hc_down_i4h_1sc_turbo<<<g_dn, 256, 0, stream>>>(
            w_down_i4h.ptr, hc_lr, hc_dim, w_down_i4h.row_bytes,
            xn_q, xn_s, M, lo_h, 0.25f);
      }
      k_rdna35_silu_quant_f16_to_i4h_h64_1sc<<<(M + 7) >> 3, 256, 0, stream>>>(
          lo_h, lo_q, lo_s, M, hc_lr, cfg.is_neutr, d_tbl, d_excess, d_tail);
    }
    // 3. Wave 9/11.4 Prefill Rocket: 3-WG/CU XN_I4 (+ optional MIXED_I8) or 2-WG/CU XN_I8 HC-Up
    dim3 g_up(H >> 7, (M + 63) >> 6);
    float* mixed_f32_dst = (bf16_only_mixed && mixed_bf16_out != nullptr) ? nullptr : d_mixed;
    if (use_i4_xn && bf16_only_mixed && mixed_bf16_out != nullptr) {
      if (want_mixed_i8) {
        const size_t mi8_s_off = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
        _Float16* mi8_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_mixed) + mi8_s_off);
        k_rdna35_hc_up_gate_collapse_i4h_bn128_xn_i4<true><<<g_up, 256, 0, stream>>>(
            w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s,
            xn_base, xn_i4_s, d_mixed, mi8_s, H, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else {
        k_rdna35_hc_up_gate_collapse_i4h_bn128_xn_i4<false><<<g_up, 256, 0, stream>>>(
            w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s,
            xn_base, xn_i4_s, mixed_bf16_out, nullptr, H, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
    } else if (use_i8_xn) {
      k_rdna35_hc_up_gate_collapse_i4h_bn128<true><<<g_up, 256, 0, stream>>>(
          w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s,
          d_xn, mixed_f32_dst, H, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail, mixed_bf16_out, xn_i8_s);
    } else {
      k_rdna35_hc_up_gate_collapse_i4h_bn128<false><<<g_up, 256, 0, stream>>>(
          w_up_i4h.ptr, w_up_i4h.row_bytes, lo_q, lo_s,
          d_xn, mixed_f32_dst, H, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail, mixed_bf16_out, nullptr);
    }
    return true;
  }

  // Strix Halo V14.7: On-the-fly 2D GGML_W3 dense weight [N, K] -> QuaRot I4_H [N, i4h_row_bytes(K)] in scratch!
  static inline void launch_rdna35_w3_to_i4h(
      const RawMatrixDesc& w, uint8_t* dst_i4h, cudaStream_t s) {
    const int32_t N = w.rows, K = w.cols;
    const size_t p_b = (static_cast<size_t>(N) * static_cast<size_t>(K) * 3u) >> 3;
    const size_t s_b = (static_cast<size_t>(N) * static_cast<size_t>(K)) >> 5;
    const uint32_t* planes = reinterpret_cast<const uint32_t*>(w.ptr);
    const uint8_t*  scales = w.ptr + p_b;
    const float*    rs     = reinterpret_cast<const float*>(w.ptr + p_b + s_b);
    const uint32_t lut_lo  = (w.qtype == GGML_W3_MTP) ? kW3LutLoMtp : kW3LutLoMain;
    const int32_t rb = i4h_row_bytes(K);
    if ((K & 255) == 0) {
      k_rdna35_w3_to_i4h_1sc<256><<<N >> 5, 256, 0, s>>>(planes, scales, rs, dst_i4h, rb, N, K, lut_lo);
    } else {
      k_rdna35_w3_to_i4h_1sc<128><<<N >> 5, 256, 0, s>>>(planes, scales, rs, dst_i4h, rb, N, K, lut_lo);
    }
  }
#endif

  // Launch multi-token Shared Expert (128-block parallel Q8_1/Q8x2 or W4A32 NVFP4 for M<=11; Blackwell NVFP4 / W4A16 BF16 / cuBLAS FP16 for M>=12!)
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DENSE_HC_QUANT

#ifdef QWEN_FLASH_SEC_DENSE_HC_MIX
#ifdef STRATA_GPU
  inline bool can_use_fp8_hc(const RawMatrixDesc& w_down, const RawMatrixDesc& w_up,
                             const RawMatrixDesc* w_inj, int32_t M, int32_t eff_dense_nv_min_m = -1) const {
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    const int32_t d_nv_min = (eff_dense_nv_min_m > 0) ? eff_dense_nv_min_m : dense_nvfp4_mma_min_m;
    const size_t max_w_b = kMaxFp16WeightElems * sizeof(__half);
    return (v134_fp8_prefill && has_blackwell_fp4_tc && v125_fused_hc_up && all_trunk_mixed_nvfp4 &&  // [W7-A]
            cublas_lt != nullptr && d_cublas_ws != nullptr && d_fp16_w != nullptr && d_fp16_x != nullptr &&
            nv_mixed.q != nullptr && M >= 256 && M >= d_nv_min && (((M + 15) & ~15) <= kMaxPrefillChunk) &&
            cfg.hc_count == 4 && (cfg.hidden & 63) == 0 &&
            ((w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P) ||
             (w_down.qtype == GGML_FP8_MMA && w_up.qtype == GGML_FP8_HC_UP)) &&
            (w_down.cols & 31) == 0 && (w_down.rows & 15) == 0 && w_down.rows <= 512 &&
            (w_up.cols & 31) == 0 && w_up.cols <= 320 &&
            (!w_inj || (w_inj->rows <= 4 && (w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32))) &&
            static_cast<size_t>(w_down.rows) * w_down.cols + 4096u < max_w_b &&
            static_cast<size_t>(w_up.rows) * w_up.cols + static_cast<size_t>(w_up.rows) * 4u + 4096u < max_w_b);
#else
    (void)w_down; (void)w_up; (void)w_inj; (void)M; (void)eff_dense_nv_min_m;
    return false;
#endif
  }

#ifndef STRATA_HIP_AMD
  inline void launch_hc_fuse_comb_moe_fallback(const StrataHcFuseCombArgs& fc,
                                               int32_t H, int32_t hc, int32_t M,
                                               bool y_fp16_only = true) {
    const bool fc_moe_red = (fc.moe_k > 1 &&
                             fc.moe_down_tmp != nullptr &&
                             fc.moe_sel_w != nullptr);
    const bool comb_pdl = strata_pdl_comb_enabled() &&
                          (strata_hc_down_splitk_pdl_enabled() || !strata_no_pdl());
    strata_launch_pdl_direct(comb_pdl,
        k_moe_shexp_hc_combine_rmsnorm_f4<512>, dim3(hc, M), dim3(512), 0, stream,
        fc_moe_red ? fc.moe_down_tmp : fc.block_out,
        fc_moe_red ? fc.moe_sel_w : fc.moe_w,
        fc.shexp_out, fc.shexp_gate_s,
        fc.inject, fc.res_hc, fc.next_gamma,
        reinterpret_cast<float*>(fc.y_xn_h), static_cast<__nv_bfloat16*>(nullptr),
        fc_moe_red ? fc.moe_k : 1, H, hc, fc.eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
        y_fp16_only,
        static_cast<const __nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
        static_cast<__nv_bfloat16*>(nullptr), static_cast<const __nv_bfloat16*>(nullptr),
        fc.shexp_out_is_fp16 ? reinterpret_cast<const __half*>(fc.shexp_out) : nullptr,
        /*y_fp8_only=*/false, /*moe_down_is_f16=*/false,
        static_cast<uint8_t*>(nullptr), static_cast<float*>(nullptr));
  }
#endif

  // Launch multi-token HC Mix: outputs d_mixed [M, H] AND q_mixed/nv_mixed AND optional d_inject [M, hc]
  // When skip_rmsnorm == true, d_xn (and q_xn for M < 12, or d_bf16_x when bf16_xn_ready!) were ALREADY produced!
  inline void launch_hc_mix_batch(const float* res_in, const float* w_norm,
                                  const RawMatrixDesc& w_down, const RawMatrixDesc& w_up,
                                  const RawMatrixDesc* w_inj, int32_t M, bool skip_rmsnorm = false,
                                  bool force_q8_1 = false, bool bf16_xn_ready = false,
                                  bool fp16_xn_ready = false, float* inject_out_ptr = nullptr,
                                  bool skip_inj = false, bool need_mixed_f32 = true,
                                  bool want_mixed_bf16 = false, bool* out_mixed_bf16_done = nullptr,
                                  const float* shexp_gate_w = nullptr, float* shexp_gate_out = nullptr,
                                  bool* out_shexp_gate_done = nullptr,
                                  __half* mixed_h_out = nullptr, bool* out_mixed_h_done = nullptr,
                                  bool allow_small_f16_hc = false, bool prefill_hc_fast = false,
                                  int32_t eff_dense_nv_min_m = -1, bool force_cublas_hc = false,
                                  bool fp8_xn_ready = false, float* out_mixed_nv_s2 = nullptr,
                                  bool* out_mixed_e4m3_done = nullptr, bool e4m3_xn_ready = false,
                                  bool also_fill_w3_xq = false, bool* out_w3_e4m3_done = nullptr,
                                  bool xn_q8_ready = false, bool xn_q8_b32_ready = false,
                                  bool want_mixed_q8b16 = false, bool* out_mixed_q8b16_done = nullptr,
                                  const uint8_t* hc_up_soa_ptr = nullptr,
                                  const StrataHcFuseCombArgs* fuse_comb = nullptr,
                                  float mixed_nv_s2_override = 0.0f) {
    (void)xn_q8_b32_ready;
    (void)want_mixed_q8b16;
    (void)hc_up_soa_ptr;
    (void)fuse_comb;
    (void)mixed_nv_s2_override;
    if (out_mixed_q8b16_done) *out_mixed_q8b16_done = false;
    if (out_mixed_bf16_done) *out_mixed_bf16_done = false;
    if (out_shexp_gate_done) *out_shexp_gate_done = false;
    if (out_mixed_h_done) *out_mixed_h_done = false;
    if (out_mixed_nv_s2) *out_mixed_nv_s2 = 0.0f;
    if (out_mixed_e4m3_done) *out_mixed_e4m3_done = false;
    if (out_w3_e4m3_done) *out_w3_e4m3_done = false;
    const int H = cfg.hidden, hc = cfg.hc_count, hc_lr = cfg.hc_lowrank;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int32_t d_nv_min = (eff_dense_nv_min_m > 0) ? eff_dense_nv_min_m : dense_nvfp4_mma_min_m;
    float* inj_dst = inject_out_ptr ? inject_out_ptr : d_inject;
    const RawMatrixDesc* w_inj_eff = skip_inj ? nullptr : w_inj;
#ifndef STRATA_HIP_AMD
    // [V17.3-2K-HC] Look up MMA-repacked Q8_P hc_down / hc_up pointers (0 ns inside CUDA graph!).
    // When STRATA_HC_V17_FUSE_COMB=1 (default ON), fuses Phase-0 Combine+RMSNorm directly into k_v17_hc_down
    // across all M=1..16 (BM=4/8/16; STRATA_HC_V17_M1=0 disables M==1 extension).
    const int32_t v17_min_m = strata_hc_v17_m1_enabled() ? 1 : 2;
    const uint8_t* v17_down_mma_ptr = nullptr;
    const uint8_t* v17_up_mma_ptr   = nullptr;
    if (strata_hc_v17_2k_enabled() && !strata_no_m9_hc() && !strata_no_hc_turbo() &&
        M >= v17_min_m && M <= 16 && H == 2048 && hc == 4 && hc_lr == 256 &&
        w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P &&
        w_down.cols == 8192 && w_down.row_bytes == 8704 && w_down.rows == 256 &&
        w_up.cols == 256 && w_up.row_bytes == 272 &&
        d_hc_down_tmp != nullptr && d_hc_down_cnt != nullptr &&
        (!w_inj_eff || (w_inj_eff->qtype == GGML_BF16 && w_inj_eff->rows <= 4 && w_inj_eff->cols == 8192)) &&
        w_down.ptr != nullptr && w_up.ptr != nullptr) {
      for (size_t il_i = 0; il_i < layers.size(); ++il_i) {
        const auto& Li = layers[il_i];
        if (Li.hc_attn_down.ptr == w_down.ptr && Li.hc_attn_up.ptr == w_up.ptr) {
          v17_down_mma_ptr = Li.hc_attn_down_mma_ptr;
          v17_up_mma_ptr   = Li.hc_attn_up_mma_ptr;
          break;
        }
        if (Li.hc_ffn_down.ptr == w_down.ptr && Li.hc_ffn_up.ptr == w_up.ptr) {
          v17_down_mma_ptr = Li.hc_ffn_down_mma_ptr;
          v17_up_mma_ptr   = Li.hc_ffn_up_mma_ptr;
          break;
        }
      }
      if (v17_down_mma_ptr == nullptr && has_mtp) {
        if (mtp_layer.hc_attn_down.ptr == w_down.ptr && mtp_layer.hc_attn_up.ptr == w_up.ptr) {
          v17_down_mma_ptr = mtp_layer.hc_attn_down_mma_ptr;
          v17_up_mma_ptr   = mtp_layer.hc_attn_up_mma_ptr;
        } else if (mtp_layer.hc_ffn_down.ptr == w_down.ptr && mtp_layer.hc_ffn_up.ptr == w_up.ptr) {
          v17_down_mma_ptr = mtp_layer.hc_ffn_down_mma_ptr;
          v17_up_mma_ptr   = mtp_layer.hc_ffn_up_mma_ptr;
        }
      }
    }
    const bool can_v17_2k_hc =
        (v17_down_mma_ptr != nullptr && v17_up_mma_ptr != nullptr &&
         ((reinterpret_cast<uintptr_t>(v17_down_mma_ptr) | reinterpret_cast<uintptr_t>(v17_up_mma_ptr)) & 31u) == 0u);

    const StrataHcFuseCombArgs* active_fuse_comb_v17 = nullptr;
    const StrataHcFuseCombArgs* active_fuse_comb = nullptr;
    if (fuse_comb != nullptr && (fuse_comb->mode == 1 || fuse_comb->mode == 2)) {
      const int32_t inj_rows_c = w_inj_eff ? w_inj_eff->rows : 0;
      const bool has_inj_c = (w_inj_eff != nullptr && w_inj_eff->ptr != nullptr && inj_rows_c > 0 && inj_dst != nullptr);
      const bool write_f32_c =
          (need_mixed_f32 || mixed_h_out == nullptr ||
           (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min));
      const int32_t f16in_min_m_c = strata_no_f16in_m23() ? 4 : 2;
      const bool m1_v17_fc_ok =
          (M == 1 && strata_hc_v17_m1_enabled() && can_v17_2k_hc &&
           !force_cublas_hc && !v125_hc_s8_mma && all_trunk_mixed_nvfp4);
      const bool common_fc_ok =
          skip_rmsnorm && (fp16_xn_ready || m1_v17_fc_ok) && !fp8_xn_ready && !bf16_xn_ready &&
          all_trunk_mixed_nvfp4 && (allow_small_f16_hc || m1_v17_fc_ok) && !force_cublas_hc &&
          !(prefill_hc_fast && M >= prefill_dense_nv_min_m) &&
          !v125_hc_s8_mma && cublas && d_fp16_w && d_fp16_x && d_hc_gate &&
          d_hc_down_tmp != nullptr && d_hc_down_cnt != nullptr &&
          w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P &&
          w_down.cols == 8192 && w_down.row_bytes == 8704 && w_down.rows == 256 &&
          w_up.cols == 256 && w_up.row_bytes == 272 && hc == 4 && H == 2048 &&
          strata_qwen_effective_num_sms() >= 80 &&
          (!w_inj || w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32) &&
          fuse_comb->y_xn_h == reinterpret_cast<__half*>(d_xn);
      const bool can_try_v17_fc =
          can_v17_2k_hc && strata_hc_v17_fuse_comb_enabled() && common_fc_ok &&
          ((M >= f16in_min_m_c) || m1_v17_fc_ok) && M <= 16 &&
          (!w_inj_eff || (w_inj_eff->qtype == GGML_BF16 && inj_rows_c <= 4 && w_inj_eff->row_bytes > 0)) &&
          strata_hc_fuse_comb_args_ok(fuse_comb, H) &&
          strata_hc_v17_fuse_comb_occ_ok(M, has_inj_c, strata_hc_down_splitk_pdl_enabled(), fuse_comb->mode, stream);
      const bool can_try_c =
          !can_v17_2k_hc && strata_hc_v16_fuse_comb_enabled() && common_fc_ok &&
          allow_small_f16_hc && fp16_xn_ready &&
          hc_up_soa_ptr != nullptr && M >= 5 && M <= 16 &&
          (!w_inj_eff || ((w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) && inj_rows_c <= 8)) &&
          strata_hc_fuse_comb_occ_ok(M, has_inj_c, strata_hc_down_splitk_pdl_enabled(), write_f32_c, fuse_comb->mode);
      if (can_try_v17_fc) {
        active_fuse_comb_v17 = fuse_comb;
      } else if (can_try_c) {
        active_fuse_comb = fuse_comb;
      } else if (fuse_comb->mode == 1) {
        const bool fb_fp16 = allow_small_f16_hc || (can_v17_2k_hc && fp16_xn_ready);
        const bool comb_pdl = strata_pdl_comb_enabled() &&
                              (strata_hc_down_splitk_pdl_enabled() || !strata_no_pdl());
        strata_launch_pdl_direct(comb_pdl,
            k_hc_combine_rmsnorm_f4_batch_t<512>, dim3(hc, M), dim3(512), 0, stream,
            fuse_comb->res_hc, fuse_comb->block_out, fuse_comb->inject, fuse_comb->next_gamma,
            reinterpret_cast<float*>(fuse_comb->y_xn_h), static_cast<__nv_bfloat16*>(nullptr),
            H, hc, fuse_comb->eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
            fb_fp16,
            static_cast<const __nv_bfloat16*>(nullptr), static_cast<float*>(nullptr),
            static_cast<__nv_bfloat16*>(nullptr),
            fuse_comb->block_out_is_fp16 ? reinterpret_cast<const __half*>(fuse_comb->block_out) : nullptr,
            /*y_fp8_only=*/false, static_cast<uint8_t*>(nullptr), static_cast<float*>(nullptr));
      } else {
        const bool fb_fp16 = allow_small_f16_hc || (can_v17_2k_hc && fp16_xn_ready);
        launch_hc_fuse_comb_moe_fallback(*fuse_comb, H, hc, M, fb_fp16);
      }
    }
#endif

#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
    // Wave V14.2: Native Blackwell sm_121a Per-32-Group FP8 E4M3 MMA HC (0 spills, 180-201 GB/s, fused d_mixed -> E4M3!)
    if (w_down.qtype == GGML_FP8_MMA && w_up.qtype == GGML_FP8_HC_UP &&
        hc == 4 && d_hc_gate != nullptr &&
        w_down.cols == hc * H && (w_down.rows & 31) == 0 && w_up.cols == w_down.rows &&
        (H & 31) == 0 && (w_down.cols & 31) == 0 &&
        !(M >= 256 && can_use_fp8_hc(w_down, w_up, w_inj_eff, M, eff_dense_nv_min_m))) {
      const int32_t hc_dim_l = hc * H;
      const int32_t N_dn = w_down.rows;
      const int32_t inj_rows = w_inj_eff ? w_inj_eff->rows : 0;
      const uint8_t* inj_ptr = w_inj_eff ? w_inj_eff->ptr : nullptr;
      const int32_t inj_qt   = w_inj_eff ? w_inj_eff->qtype : GGML_F32;
      const int32_t inj_rb   = w_inj_eff ? w_inj_eff->row_bytes : 0;
      const int32_t k_g32    = hc_dim_l >> 5;
      // Wave V14.6 P3: NW=2 + sp=12 (11x12 = 132 CTAs of 64 thr -> all resident in 1 wave + PDL!)
      static const int32_t env_hc_sp = []() {
        const char* ev = getenv("STRATA_HC_SP");
        return (ev && ev[0]) ? atoi(ev) : 0;
      }();
      const int32_t sp       = (k_g32 >= 128) ? ((env_hc_sp >= 2 && env_hc_sp <= 32) ? env_hc_sp : 16) : ((k_g32 >= 32) ? 8 : 2);
      const bool fuse_mix_e4m3 = (M <= 32 && out_mixed_e4m3_done != nullptr && d_fp16_x != nullptr && !want_mixed_bf16);
      const size_t gate_cap = static_cast<size_t>(scratch_max_m) * static_cast<size_t>(hc_dim_l) * sizeof(float);
      auto align256_l = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
      for (int32_t off = 0; off < M; off += 32) {
        const int32_t mc = std::min<int32_t>(32, M - off);
        const size_t xq_b   = align256_l(static_cast<size_t>(mc) * hc_dim_l);
        const size_t xs_b   = align256_l(static_cast<size_t>(mc) * k_g32 * sizeof(float));
        const size_t pl_b   = align256_l(static_cast<size_t>(sp) * mc * N_dn * sizeof(float));
        const size_t pinj_b = w_inj_eff ? align256_l(static_cast<size_t>(sp) * mc * inj_rows * sizeof(float)) : 0u;
        const size_t loq_b  = align256_l(static_cast<size_t>(mc) * N_dn);
        const size_t los_b  = align256_l(static_cast<size_t>(mc) * (N_dn >> 5) * sizeof(float));
        if (xq_b + xs_b + pl_b + pinj_b + loq_b + los_b > gate_cap) break;
        uint8_t* sc_base   = reinterpret_cast<uint8_t*>(d_hc_gate);
        uint8_t* xq_p      = sc_base;
        float*   xs_p      = reinterpret_cast<float*>(sc_base + xq_b);
        float*   pl_p      = reinterpret_cast<float*>(sc_base + xq_b + xs_b);
        float*   pinj_p    = w_inj_eff ? reinterpret_cast<float*>(sc_base + xq_b + xs_b + pl_b) : nullptr;
        uint8_t* loq_p     = sc_base + xq_b + xs_b + pl_b + pinj_b;
        float*   los_p     = reinterpret_cast<float*>(sc_base + xq_b + xs_b + pl_b + pinj_b + loq_b);
        const float* res_s = res_in + static_cast<size_t>(off) * hc_dim_l;
        float*       xn_s  = d_xn   + static_cast<size_t>(off) * hc_dim_l;
        float*       mx_s  = d_mixed + static_cast<size_t>(off) * H;
        float*       ij_s  = w_inj_eff ? (inj_dst + static_cast<size_t>(off) * inj_rows) : nullptr;

        if (!skip_rmsnorm) {
          k_grouped_rmsnorm_f4_e4m3_batch<<<dim3(hc, mc), 128, 0, stream>>>(
              res_s, w_norm, xn_s, xq_p, xs_p, hc, H, cfg.rms_eps,
              cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
        } else if (!(e4m3_xn_ready && M <= 32 && off == 0)) {
          launch_quant_f32_to_e4m3_g32(xn_s, xq_p, xs_p, mc, hc_dim_l, stream);
        }

        const int gx_dn = (((N_dn >> 4) + 1) >> 1) + (w_inj_eff ? 1 : 0);
        if (mc <= 16) {
          w3_launch_pdl(k_hc_down_inject_fp8_mma<16, 2>, dim3(gx_dn, sp), dim3(64), 0, stream,
                        w_down.ptr, inj_ptr, inj_qt, inj_rows, inj_rb,
                        xq_p, xs_p, xn_s, pl_p, pinj_p, mc, N_dn, hc_dim_l, sp, inv_hc);
        } else {
          w3_launch_pdl(k_hc_down_inject_fp8_mma<32, 2>, dim3(gx_dn, sp), dim3(64), 0, stream,
                        w_down.ptr, inj_ptr, inj_qt, inj_rows, inj_rb,
                        xq_p, xs_p, xn_s, pl_p, pinj_p, mc, N_dn, hc_dim_l, sp, inv_hc);
        }

        const int gy_red = (N_dn >> 5) + (w_inj_eff ? 1 : 0);
        w3_launch_pdl(k_hc_down_sk_reduce_silu_e4m3, dim3(mc, gy_red), dim3(32), 0, stream,
                      pl_p, loq_p, los_p, pinj_p, ij_s, mc, N_dn, inj_rows, sp,
                      cfg.is_neutr, d_tbl, d_excess, d_tail);

        uint8_t* mix_q_p = nullptr;
        float*   mix_s_p = nullptr;
        uint8_t* mix_q_a = nullptr;
        float*   mix_s_a = nullptr;
        if (fuse_mix_e4m3 && off == 0) {
          mix_q_p = reinterpret_cast<uint8_t*>(d_fp16_x);
          mix_s_p = reinterpret_cast<float*>(mix_q_p + align256_l(static_cast<size_t>(M) * H));
          if (also_fill_w3_xq && d_w3_xq != nullptr && d_w3_xs != nullptr) {
            mix_q_a = d_w3_xq;
            mix_s_a = d_w3_xs;
          }
        }
        // Wave V14.6 P3: NW=8 (3 CTAs/SM -> ALL 80 CTAs run in 1 single wave, ZERO wave-2 tail + PDL!)
        if (mc <= 16) {
          w3_launch_pdl(k_hc_up_collapse_fp8_mma<16, 8>, dim3(H >> 5, 1), dim3(256), 0, stream,
                        w_up.ptr, loq_p, los_p, xn_s, mx_s, mix_q_p, mix_s_p, mc, H, N_dn,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, mix_q_a, mix_s_a);
        } else {
          w3_launch_pdl(k_hc_up_collapse_fp8_mma<32, 8>, dim3(H >> 5, 1), dim3(256), 0, stream,
                        w_up.ptr, loq_p, los_p, xn_s, mx_s, mix_q_p, mix_s_p, mc, H, N_dn,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, mix_q_a, mix_s_a);
        }
      }
      if (fuse_mix_e4m3) {
        *out_mixed_e4m3_done = true;
        if (also_fill_w3_xq && d_w3_xq != nullptr && d_w3_xs != nullptr && out_w3_e4m3_done != nullptr) {
          *out_w3_e4m3_done = true;
        }
      }
      if (!all_trunk_mixed_nvfp4) {  // [W7-A]
        const Q8_1Mat q_mix_u_l = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
        launch_quant_q8_1(d_mixed, q_mix_u_l, H, M);
      }
      if (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min) {
        launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
      }
      return;
    }
#endif

#ifdef STRATA_HIP_AMD
    // Wave V18: Exact Block-32 Q8_P SUDOT4 Hyper-Connections (M=1..8, 0 extra VRAM, restores exact block-32 precision!)
    static const bool hip_no_q8p_hc = (getenv("STRATA_HIP_NO_Q8P_HC") && atoi(getenv("STRATA_HIP_NO_Q8P_HC")) != 0);
    static const bool hip_v18_hc_q8p = !(getenv("STRATA_HIP_V18_HC_Q8P") && atoi(getenv("STRATA_HIP_V18_HC_Q8P")) == 0);
    if (hip_v18_hc_q8p && !hip_no_q8p_hc && M >= 1 && M <= 8 && M <= scratch_max_m && hc == 4 &&
        w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P &&
        (w_down.rows == 320 || w_down.rows == 256) && w_up.cols == w_down.rows && w_down.cols == hc * H &&
        (H & 15) == 0 && (w_down.cols & 127) == 0 &&
        (w_down.row_bytes & 15) == 0 && (w_up.row_bytes & 15) == 0 &&
        d_fp16_x != nullptr && d_hc_lo != nullptr && (!skip_rmsnorm || !fp8_xn_ready) &&
        (!w_inj_eff || ((w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) &&
                        w_inj_eff->rows <= 8 && w_inj_eff->cols == hc * H))) {
      const int32_t hc_dim_l = hc * H;
      const int32_t N_dn = w_down.rows;
      bool xn_f16 = (skip_rmsnorm && fp16_xn_ready);
      const size_t xnq_b = (static_cast<size_t>(M) * hc_dim_l + 255u) & ~size_t(255u);
      int8_t*   xn_q = reinterpret_cast<int8_t*>(d_fp16_x);
      _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b);
      if (!skip_rmsnorm) {
        k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
            res_in, w_norm, d_xn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC, false, false);
        xn_f16 = false;
      }
      if (!skip_rmsnorm || !xn_q8_b32_ready) {
        const uint32_t gq_xn = static_cast<uint32_t>((static_cast<int64_t>(M) * (hc_dim_l >> 5) + 7) >> 3);
        if (xn_f16) k_rdna35_quant_to_q8_b32<true,  false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
        else        k_rdna35_quant_to_q8_b32<false, false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
      }
      const bool has_inj = (w_inj_eff != nullptr && inj_dst != nullptr);
      const bool inj_bf16 = has_inj && (w_inj_eff->qtype == GGML_BF16);
      const int32_t n_inj = has_inj ? w_inj_eff->rows : 0;
      auto run_v18_hc = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        if (xn_f16) {
          if (inj_bf16) {
            k_rdna35_hc_down_inject_q8p_sudot4_v18<BM, true,  true> <<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, M, inv_hc, d_hc_lo, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_hc_down_inject_q8p_sudot4_v18<BM, false, true> <<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, M, inv_hc, d_hc_lo, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          const size_t mq_b = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
          int8_t*   mq_p = want_mixed_q8b16 ? reinterpret_cast<int8_t*>(d_fp16_x) : nullptr;
          _Float16* ms_p = want_mixed_q8b16 ? reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + mq_b) : nullptr;
          if (N_dn == 256) {
            k_rdna35_hc_up_collapse_q8p_sudot4_v18<BM, true, 256> <<<H >> 4, 256, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, d_hc_lo, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, mq_p, ms_p);
          } else {
            k_rdna35_hc_up_collapse_q8p_sudot4_v18<BM, true, 320> <<<H >> 4, 256, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, d_hc_lo, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, mq_p, ms_p);
          }
        } else {
          if (inj_bf16) {
            k_rdna35_hc_down_inject_q8p_sudot4_v18<BM, true,  false><<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, M, inv_hc, d_hc_lo, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_hc_down_inject_q8p_sudot4_v18<BM, false, false><<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, M, inv_hc, d_hc_lo, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          const size_t mq_b = (static_cast<size_t>(M) * H + 255u) & ~size_t(255u);
          int8_t*   mq_p = want_mixed_q8b16 ? reinterpret_cast<int8_t*>(d_fp16_x) : nullptr;
          _Float16* ms_p = want_mixed_q8b16 ? reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + mq_b) : nullptr;
          if (N_dn == 256) {
            k_rdna35_hc_up_collapse_q8p_sudot4_v18<BM, false, 256><<<H >> 4, 256, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, d_hc_lo, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, mq_p, ms_p);
          } else {
            k_rdna35_hc_up_collapse_q8p_sudot4_v18<BM, false, 320><<<H >> 4, 256, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, d_hc_lo, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, mq_p, ms_p);
          }
        }
      };
      if      (M == 1) run_v18_hc(std::integral_constant<int, 1>{});
      else if (M == 2) run_v18_hc(std::integral_constant<int, 2>{});
      else if (M == 3) run_v18_hc(std::integral_constant<int, 3>{});
      else if (M == 4) run_v18_hc(std::integral_constant<int, 4>{});
      else if (M == 5) run_v18_hc(std::integral_constant<int, 5>{});
      else if (M == 6) run_v18_hc(std::integral_constant<int, 6>{});
      else if (M == 7) run_v18_hc(std::integral_constant<int, 7>{});
      else             run_v18_hc(std::integral_constant<int, 8>{});
      if (want_mixed_q8b16 && out_mixed_q8b16_done != nullptr) *out_mixed_q8b16_done = true;
      if (!all_trunk_mixed_nvfp4) {  // [W7-A]
        const Q8_1Mat q_mix_p = Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
        launch_quant_q8_1(d_mixed, q_mix_p, H, M);
      }
      return;
    }
    // Wave V15/V17: Native RDNA 3.5 Exact Q8_256/ROW320 (M=9..63 & M>=64) + Q8_P IU8 WMMA Hyper-Connections (0.0000 KL, 0 spills!)
    static const bool hip_v17_hc_q8 = !(getenv("STRATA_HIP_V17_HC_Q8") && atoi(getenv("STRATA_HIP_V17_HC_Q8")) == 0);
    const bool can_v17_small_hc_q8 =
        (hip_v17_hc_q8 && M >= 2 && M <= 63 && w_down.q8_prefill_ptr != nullptr && w_up.q8_prefill_ptr != nullptr &&
         w_down.q8_prefill_i4h_blk == 0 && w_up.q8_prefill_i4h_blk == 0 &&
         (w_down.rows == 320 || w_down.rows == 256) && (H & 127) == 0 && ((hc * H) & 2047) == 0 &&
         d_fp16_w != nullptr && d_fp16_x != nullptr);
    if (!hip_no_q8p_hc && (M >= 10 || can_v17_small_hc_q8) && M <= scratch_max_m && hc == 4 &&
        w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P &&
        w_down.cols == hc * H && w_up.cols == w_down.rows &&
        (w_down.cols & 63) == 0 && (w_up.cols & 63) == 0 && (H & 63) == 0 &&
        d_hc_gate != nullptr && (!skip_rmsnorm || !fp8_xn_ready) &&
        (!w_inj_eff || ((w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) &&
                        w_inj_eff->rows <= 8 && w_inj_eff->cols == hc * H))) {
      const int32_t hc_dim_l = hc * H;
      const int32_t N_dn = w_down.rows;
      bool xn_f16 = (skip_rmsnorm && fp16_xn_ready);
      const bool use_v152_hc_q8 = (M >= 64 && w_down.q8_prefill_ptr != nullptr && w_up.q8_prefill_ptr != nullptr &&
                                   hc == 4 && (N_dn == 320 || N_dn == 256) && (H & 127) == 0 && (hc_dim_l & 255) == 0);
      auto align256_h = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
      if (can_v17_small_hc_q8) {
        // Wave V17.1: Exact Q8_256/ROW320 decode/verify HC for ALL M=1..63 (incl. fp16_xn_ready at M=12..63!)
        const size_t xnq_b = align256_h(static_cast<size_t>(M) * hc_dim_l);
        const size_t xns_b = align256_h(static_cast<size_t>(M) * (hc_dim_l >> 8) * sizeof(_Float16));
        const size_t loq_b = align256_h(static_cast<size_t>(M) * N_dn);
        int8_t*   xn_q = reinterpret_cast<int8_t*>(d_fp16_x);
        _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b);
        int8_t*   lo_q = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b + xns_b);
        _Float16* lo_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b + xns_b + loq_b);
        if (!skip_rmsnorm && (H == 2560 || H == 2048)) {
          if (H == 2048) {
            k_rdna35_grouped_rmsnorm_q8_256_batch<2048><<<dim3(hc, M), 256, 0, stream>>>(
                res_in, w_norm, d_xn, xn_q, xn_s, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_grouped_rmsnorm_q8_256_batch<2560><<<dim3(hc, M), 320, 0, stream>>>(
                res_in, w_norm, d_xn, xn_q, xn_s, hc, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          xn_f16 = false;
        } else {
          if (!skip_rmsnorm) {
            k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
                res_in, w_norm, d_xn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC, false, false);
            xn_f16 = false;
          }
          const uint32_t gq_xn = static_cast<uint32_t>((static_cast<int64_t>(M) * (hc_dim_l >> 8) + 7) >> 3);
          if (xn_f16) k_rdna35_quant_to_q8_blk<true,  256, false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
          else        k_rdna35_quant_to_q8_blk<false, 256, false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
        }
        if (M == 1 && !xn_f16) {
          const bool has_inj = (w_inj_eff != nullptr && inj_dst != nullptr);
          const bool inj_bf16 = has_inj && (w_inj_eff->qtype == GGML_BF16);
          const int32_t n_inj = has_inj ? w_inj_eff->rows : 0;
          float* lo_f32 = reinterpret_cast<float*>(d_fp16_w);
          if (inj_bf16) {
            k_rdna35_hc_down_inject_q8_256_m1_sdot4<true> <<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, inv_hc, lo_f32, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_hc_down_inject_q8_256_m1_sdot4<false><<<N_dn + n_inj, 128, 0, stream>>>(
                w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb,
                has_inj ? static_cast<const void*>(w_inj_eff->ptr) : nullptr, n_inj,
                xn_q, xn_s, d_xn, inv_hc, lo_f32, inj_dst, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          k_rdna35_hc_up_collapse_q8_320_m1_sdot4<<<H >> 4, 256, 0, stream>>>(
              w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_f32, d_xn, d_mixed, H,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          float* sk_part = reinterpret_cast<float*>(d_fp16_w);
          const bool use_sk16_hc = (M <= 16 && N_dn == 256 && ((hc_dim_l >> 8) & 15) == 0 && (hc_dim_l >> 8) >= 16);
          if (use_sk16_hc) {
            k_rdna35_hc_down_q8_256_sk<16, 64, 16><<<dim3(N_dn >> 6, 16, 1), 128, 0, stream>>>(
                w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, sk_part);
            k_rdna35_hc_down_sk_reduce_silu_q8_320<16, 256><<<(M + 7) >> 3, 256, 0, stream>>>(
                sk_part, M, inv_hc, lo_q, lo_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            if (M <= 16) {
              k_rdna35_hc_down_q8_256_sk<16, 64, 8><<<dim3(N_dn >> 6, 8, 1), 128, 0, stream>>>(
                  w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, sk_part);
            } else {
              k_rdna35_hc_down_q8_256_sk<32, 64, 8><<<dim3(N_dn >> 6, 8, (M + 31) >> 5), 128, 0, stream>>>(
                  w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, sk_part);
            }
            if (N_dn == 256) {
              k_rdna35_hc_down_sk_reduce_silu_q8_320<8, 256><<<(M + 7) >> 3, 256, 0, stream>>>(
                  sk_part, M, inv_hc, lo_q, lo_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_rdna35_hc_down_sk_reduce_silu_q8_320<8, 320><<<(M + 7) >> 3, 256, 0, stream>>>(
                  sk_part, M, inv_hc, lo_q, lo_s, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          }
          if (w_inj_eff != nullptr && inj_dst != nullptr) {
            const bool inj_bf16 = (w_inj_eff->qtype == GGML_BF16);
            if (xn_f16) {
              if (inj_bf16) k_rdna35_hc_inject_generic<true,  true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
              else          k_rdna35_hc_inject_generic<true,  false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
            } else {
              if (inj_bf16) k_rdna35_hc_inject_generic<false, true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
              else          k_rdna35_hc_inject_generic<false, false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
            }
          }
          if (N_dn == 256) {
            if (M <= 16) {
              if (xn_f16) k_rdna35_hc_up_collapse_q8_320_small<16, 32, true,  256><<<dim3(H >> 5, 1), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
              else        k_rdna35_hc_up_collapse_q8_320_small<16, 32, false, 256><<<dim3(H >> 5, 1), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              if (xn_f16) k_rdna35_hc_up_collapse_q8_320_small<32, 32, true,  256><<<dim3(H >> 5, (M + 31) >> 5), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
              else        k_rdna35_hc_up_collapse_q8_320_small<32, 32, false, 256><<<dim3(H >> 5, (M + 31) >> 5), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          } else {
            if (M <= 16) {
              if (xn_f16) k_rdna35_hc_up_collapse_q8_320_small<16, 32, true,  320><<<dim3(H >> 5, 1), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
              else        k_rdna35_hc_up_collapse_q8_320_small<16, 32, false, 320><<<dim3(H >> 5, 1), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              if (xn_f16) k_rdna35_hc_up_collapse_q8_320_small<32, 32, true,  320><<<dim3(H >> 5, (M + 31) >> 5), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
              else        k_rdna35_hc_up_collapse_q8_320_small<32, 32, false, 320><<<dim3(H >> 5, (M + 31) >> 5), 64, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          }
        }
        if (!all_trunk_mixed_nvfp4) {  // [W7-A]
          const Q8_1Mat q_mix_p = Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols};
          launch_quant_q8_1(d_mixed, q_mix_p, H, M);
        }
        return;
      }
      if (!skip_rmsnorm) {
        if ((H & 3) == 0) {
          const bool emit_f16_xn = use_v152_hc_q8;
          k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
              res_in, w_norm, d_xn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC, emit_f16_xn, false);
          if (emit_f16_xn) xn_f16 = true;
        } else {
          k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
              res_in, w_norm, d_xn, Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
        }
      }
      if (use_v152_hc_q8) {
        // Wave V16/V20: Exact Q8_256 xn (+64B anti-channel-camping stride for 8192->8256B -> 5.65x faster hc_down, 0.0000 KL!)
        const int32_t xnq_row_b = q8_blk_x_row_b(hc_dim_l);
        const size_t xnq_b = align256_h(static_cast<size_t>(M) * static_cast<size_t>(xnq_row_b));
        const size_t xns_b = align256_h(static_cast<size_t>(M) * (hc_dim_l >> 8) * sizeof(_Float16));
        const size_t loh_b = align256_h(static_cast<size_t>(M) * N_dn * sizeof(_Float16));
        const size_t loq_b = align256_h(static_cast<size_t>(M) * N_dn);
        uint8_t*  sc_p = reinterpret_cast<uint8_t*>(d_hc_gate);
        int8_t*   xn_q = nullptr;
        _Float16* xn_s = nullptr;
        _Float16* lo_h = nullptr;
        int8_t*   lo_q = nullptr;
        _Float16* lo_s = nullptr;
        if (skip_rmsnorm && xn_q8_ready) {
          uint8_t* xnb = reinterpret_cast<uint8_t*>(d_xn);
          xn_q = reinterpret_cast<int8_t*>(xnb);
          xn_s = reinterpret_cast<_Float16*>(xnb + xnq_b);
          lo_h = reinterpret_cast<_Float16*>(sc_p);
          lo_q = reinterpret_cast<int8_t*>(sc_p + loh_b);
          lo_s = reinterpret_cast<_Float16*>(sc_p + loh_b + loq_b);
        } else {
          xn_q = reinterpret_cast<int8_t*>(sc_p);
          xn_s = reinterpret_cast<_Float16*>(sc_p + xnq_b);
          lo_h = reinterpret_cast<_Float16*>(sc_p + xnq_b + xns_b);
          lo_q = reinterpret_cast<int8_t*>(sc_p + xnq_b + xns_b + loh_b);
          lo_s = reinterpret_cast<_Float16*>(sc_p + xnq_b + xns_b + loh_b + loq_b);
          const uint32_t gq_xn = static_cast<uint32_t>((static_cast<int64_t>(M) * (hc_dim_l >> 8) + 7) >> 3);
          if (xn_f16) k_rdna35_quant_to_q8_blk<true,  256, false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l, xnq_row_b);
          else        k_rdna35_quant_to_q8_blk<false, 256, false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l, xnq_row_b);
        }
        static const bool hip_v19_hc_en = !(getenv("STRATA_HIP_V19_HC") && atoi(getenv("STRATA_HIP_V19_HC")) == 0);
        if (M >= 128 && N_dn == 256 && hip_v19_hc_en) {
          k_rdna35_hc_down_q8_256_128x128<<<dim3(2, (M + 127) >> 7), 256, 0, stream>>>(
              w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, inv_hc, lo_h, xnq_row_b);
        } else if (M >= 128) {
          k_rdna35_hc_down_q8_256_160x128<<<dim3((N_dn + 159) / 160, (M + 127) >> 7), 320, 0, stream>>>(
              w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, inv_hc, lo_h, xnq_row_b);
        } else {
          k_rdna35_hc_down_q8_256_160x64<<<dim3((N_dn + 159) / 160, (M + 63) >> 6), 320, 0, stream>>>(
              w_down.q8_prefill_ptr, N_dn, hc_dim_l, w_down.q8_prefill_rb, xn_q, xn_s, M, inv_hc, lo_h, xnq_row_b);
        }
        if (N_dn == 256) {
          k_rdna35_silu_quant_q8_row320<256><<<(M + 7) >> 3, 256, 0, stream>>>(
              lo_h, lo_q, lo_s, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_rdna35_silu_quant_q8_row320<320><<<(M + 7) >> 3, 256, 0, stream>>>(
              lo_h, lo_q, lo_s, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
        if (w_inj_eff != nullptr && inj_dst != nullptr) {
          const bool inj_bf16 = (w_inj_eff->qtype == GGML_BF16);
          if (xn_f16) {
            if (inj_bf16) k_rdna35_hc_inject_generic<true,  true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
            else          k_rdna35_hc_inject_generic<true,  false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
          } else {
            if (inj_bf16) k_rdna35_hc_inject_generic<false, true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
            else          k_rdna35_hc_inject_generic<false, false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
          }
        }
        const bool emit_v16_bf16 = (M >= 128 && want_mixed_bf16 && out_mixed_bf16_done != nullptr);
        if (M >= 128 || (skip_rmsnorm && xn_q8_ready)) {
          if (N_dn == 256) {
            if (emit_v16_bf16) {
              k_rdna35_hc_up_collapse_q8_320_v16<true,  256><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(
                  w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, xn_q, xn_s, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, xnq_row_b);
              *out_mixed_bf16_done = true;
            } else {
              k_rdna35_hc_up_collapse_q8_320_v16<false, 256><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(
                  w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, xn_q, xn_s, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, xnq_row_b);
            }
          } else {
            if (emit_v16_bf16) {
              k_rdna35_hc_up_collapse_q8_320_v16<true,  320><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(
                  w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, xn_q, xn_s, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, xnq_row_b);
              *out_mixed_bf16_done = true;
            } else {
              k_rdna35_hc_up_collapse_q8_320_v16<false, 320><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(
                  w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, xn_q, xn_s, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail, xnq_row_b);
            }
          }
        } else {
          if (N_dn == 256) {
            if (xn_f16) k_rdna35_hc_up_collapse_q8_320_fast<true,  256><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            else        k_rdna35_hc_up_collapse_q8_320_fast<false, 256><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            if (xn_f16) k_rdna35_hc_up_collapse_q8_320_fast<true,  320><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
            else        k_rdna35_hc_up_collapse_q8_320_fast<false, 320><<<dim3(H >> 7, (M + 63) >> 6), 256, 0, stream>>>(w_up.q8_prefill_ptr, w_up.q8_prefill_rb, lo_q, lo_s, d_xn, d_mixed, M, H, cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        }
        if (!all_trunk_mixed_nvfp4 && !emit_v16_bf16) {  // [W7-A]
          const Q8_1Mat q_mix_u_l = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
          launch_quant_q8_1(d_mixed, q_mix_u_l, H, M);
        }
        return;
      }
      const size_t xnq_b = align256_h(static_cast<size_t>(M) * hc_dim_l);
      const size_t xns_b = align256_h(static_cast<size_t>(M) * (hc_dim_l >> 5) * sizeof(_Float16));
      const size_t loq_b = align256_h(static_cast<size_t>(M) * N_dn);
      uint8_t*  sc_p  = reinterpret_cast<uint8_t*>(d_hc_gate);
      int8_t*   xn_q  = reinterpret_cast<int8_t*>(sc_p);
      _Float16* xn_s  = reinterpret_cast<_Float16*>(sc_p + xnq_b);
      int8_t*   lo_q  = reinterpret_cast<int8_t*>(sc_p + xnq_b + xns_b);
      _Float16* lo_s  = reinterpret_cast<_Float16*>(sc_p + xnq_b + xns_b + loq_b);
      const uint32_t gq_xn = static_cast<uint32_t>((static_cast<int64_t>(M) * (hc_dim_l >> 5) + 7) >> 3);
      if (xn_f16) k_rdna35_quant_to_q8_b32<true> <<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
      else        k_rdna35_quant_to_q8_b32<false><<<gq_xn, 256, 0, stream>>>(d_xn, xn_q, xn_s, M, hc_dim_l);
      if (M <= 16) {
        k_rdna35_hc_down_q8p_iu8_wmma<16><<<dim3((N_dn + 63) >> 6, 1), 128, 0, stream>>>(
            w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes, xn_q, xn_s, M, inv_hc,
            lo_q, lo_s, nullptr, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else if (M <= 32) {
        k_rdna35_hc_down_q8p_iu8_wmma<32><<<dim3((N_dn + 63) >> 6, 1), 128, 0, stream>>>(
            w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes, xn_q, xn_s, M, inv_hc,
            lo_q, lo_s, nullptr, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else {
        k_rdna35_hc_down_q8p_iu8_wmma<64><<<dim3((N_dn + 63) >> 6, (M + 63) >> 6), 256, 0, stream>>>(
            w_down.ptr, N_dn, hc_dim_l, w_down.row_bytes, xn_q, xn_s, M, inv_hc,
            lo_q, lo_s, nullptr, cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
      if (w_inj_eff != nullptr && inj_dst != nullptr) {
        const bool inj_bf16 = (w_inj_eff->qtype == GGML_BF16);
        if (xn_f16) {
          if (inj_bf16) k_rdna35_hc_inject_generic<true,  true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
          else          k_rdna35_hc_inject_generic<true,  false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
        } else {
          if (inj_bf16) k_rdna35_hc_inject_generic<false, true> <<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
          else          k_rdna35_hc_inject_generic<false, false><<<M, 256, 0, stream>>>(w_inj_eff->ptr, w_inj_eff->rows, hc_dim_l, d_xn, inj_dst, M, inv_hc);
        }
      }
      if (M <= 16) {
        if (xn_f16) k_rdna35_hc_up_collapse_q8p_iu8_wmma<16, true> <<<dim3(H >> 6, 1), 128, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        else        k_rdna35_hc_up_collapse_q8p_iu8_wmma<16, false><<<dim3(H >> 6, 1), 128, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else if (M <= 32) {
        if (xn_f16) k_rdna35_hc_up_collapse_q8p_iu8_wmma<32, true> <<<dim3(H >> 6, 1), 128, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        else        k_rdna35_hc_up_collapse_q8p_iu8_wmma<32, false><<<dim3(H >> 6, 1), 128, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
      } else {
        if (xn_f16) k_rdna35_hc_up_collapse_q8p_iu8_wmma<64, true> <<<dim3(H >> 6, (M + 63) >> 6), 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        else        k_rdna35_hc_up_collapse_q8p_iu8_wmma<64, false><<<dim3(H >> 6, (M + 63) >> 6), 256, 0, stream>>>(w_up.ptr, w_up.row_bytes, N_dn, lo_q, lo_s, d_xn, d_mixed, M, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
      if (!all_trunk_mixed_nvfp4) {  // [W7-A]
        const Q8_1Mat q_mix_u_l = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
        launch_quant_q8_1(d_mixed, q_mix_u_l, H, M);
      }
      return;
    }
#endif

    // Tensor Core prefill / Batched-MTP verify path (B=1 short prompt M<=48 stays on exact W8A32/FP32 path for 100% parity!)
    const bool is_nvfp4_hc =
        (all_trunk_mixed_nvfp4 && w_down.qtype == GGML_NVFP4 && w_up.qtype == GGML_NVFP4 && hc <= 4);  // [W7-A]
    const int32_t f16in_min_m = strata_no_f16in_m23() ? 4 : 2;
#ifndef STRATA_HIP_AMD
    const bool v17_m1_enter =
        (M == 1 && strata_hc_v17_m1_enabled() && can_v17_2k_hc && strata_qwen_effective_num_sms() >= 80 &&
         !is_nvfp4_hc && !force_cublas_hc && !v125_hc_s8_mma &&
         all_trunk_mixed_nvfp4 && d_hc_gate != nullptr &&
         (active_fuse_comb_v17 != nullptr || !skip_rmsnorm || fp16_xn_ready));
#else
    constexpr bool v17_m1_enter = false;
#endif
    const bool enter_tc_hc =
        ((M >= (is_nvfp4_hc ? (kMaxVerifyM + 1) : 12)) || force_cublas_hc || v17_m1_enter ||
         (allow_small_f16_hc && !is_nvfp4_hc && M >= f16in_min_m && M <= 11 && all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && d_hc_gate != nullptr));  // [W7-A]
    if (enter_tc_hc && cublas && d_fp16_w && d_fp16_x) {
      const bool fused_q8_hc =
          (all_trunk_mixed_nvfp4 &&  // [W7-A]
           ((w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P) ||
            (w_down.qtype == GGML_FP8_MMA && w_up.qtype == GGML_FP8_HC_UP)) &&
           (w_down.cols % 32 == 0) && (w_up.cols % 32 == 0) && hc <= 4 &&
           (!w_inj || w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32));
#ifdef STRATA_HIP_AMD
      const bool use_prefill_hc = ((hip_iu4_enabled && M >= 12) || force_cublas_hc || (prefill_hc_fast && M >= prefill_dense_nv_min_m));
#else
      const bool use_prefill_hc = (M >= 256 || force_cublas_hc || (prefill_hc_fast && M >= prefill_dense_nv_min_m));
#endif
      const bool v127_small_hc_f16 = ((allow_small_f16_hc && M >= f16in_min_m && M <= 128) || v17_m1_enter) &&
                                     !use_prefill_hc && !v125_hc_s8_mma && fused_q8_hc && (H & 3) == 0 && d_hc_gate != nullptr;
#ifndef STRATA_HIP_AMD
      static const bool no_fused_bf16_hc = []() {
        const char* ev = getenv("STRATA_NO_FUSED_BF16_HC");
        return (ev && atoi(ev) != 0);
      }();
      const bool v127_small_hc_bf16 =
          (!no_fused_bf16_hc && !fused_q8_hc && allow_small_f16_hc && !use_prefill_hc &&
           all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && M >= f16in_min_m && M <= 128 &&  // [W7-A]
           w_down.qtype == GGML_BF16 && w_up.qtype == GGML_BF16 &&
           w_down.row_bytes == w_down.cols * 2 && w_up.row_bytes == w_up.cols * 2 &&
           (w_down.cols % 128 == 0) && (w_up.cols % 64 == 0) &&
           (H & 15) == 0 && hc <= 4 &&
           (!w_inj_eff || w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) &&
           d_hc_gate != nullptr && d_fp16_x != nullptr);
#else
      constexpr bool v127_small_hc_bf16 = false;
#endif
      const bool use_direct_fp16_xn = ((use_prefill_hc || v127_small_hc_f16) && fused_q8_hc && (H & 3) == 0 && d_hc_gate != nullptr);
      const bool use_fp8_hc = (use_prefill_hc && can_use_fp8_hc(w_down, w_up, w_inj_eff, M, eff_dense_nv_min_m) && (!skip_rmsnorm || fp8_xn_ready));
      bool skip_down_conv = bf16_xn_ready && (w_down.qtype == GGML_BF16);
      bool xn_is_fp8 = skip_rmsnorm && fp8_xn_ready && use_fp8_hc;
#ifndef STRATA_HIP_AMD
      bool xn_is_fp16 = !xn_is_fp8 && skip_rmsnorm && (fp16_xn_ready || active_fuse_comb_v17 != nullptr) && use_direct_fp16_xn;
#else
      bool xn_is_fp16 = !xn_is_fp8 && skip_rmsnorm && fp16_xn_ready && use_direct_fp16_xn;
#endif
      if (!skip_rmsnorm) {
        if ((H & 3) == 0) {
          // [LANE-B] Avoid dual FP32+BF16 d_xn write when v127_small_hc_bf16 reads L2-hot FP32 d_xn directly
          __nv_bfloat16* bf16_out = (!fused_q8_hc && !v127_small_hc_bf16 && w_down.qtype == GGML_BF16)
              ? reinterpret_cast<__nv_bfloat16*>(d_fp16_x) : nullptr;
          strata_launch_pdl(
              k_grouped_rmsnorm_f4_batch, dim3(hc, M), dim3(128), 0, stream,
              res_in, w_norm, d_xn, bf16_out, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
              static_cast<int32_t>(CH_RMS_HC), use_direct_fp16_xn, use_fp8_hc);
          skip_down_conv = (bf16_out != nullptr);
          xn_is_fp8 = use_fp8_hc;
          xn_is_fp16 = !use_fp8_hc && use_direct_fp16_xn;
        } else {
          k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
              res_in, w_norm, d_xn, Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
        }
      }
      bool hc_nv_done = false;
      if (fused_q8_hc) {
        const int32_t inj_rows = w_inj_eff ? w_inj_eff->rows : 0;
        const uint8_t* inj_ptr = w_inj_eff ? w_inj_eff->ptr : nullptr;
        const int32_t inj_qt   = w_inj_eff ? w_inj_eff->qtype : GGML_F32;
        const int32_t inj_rb   = w_inj_eff ? w_inj_eff->row_bytes : 0;
        const int gx_up = (H + 31) >> 5;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
        uint8_t* fp8_lo = nullptr;
        float* fp8_lo_sc = nullptr;
        if (xn_is_fp8 && dispatch_hc_down_inject_q8p_fp8_lt(
                cublas_lt, d_cublas_ws, 32ULL << 20, w_down, w_inj_eff,
                reinterpret_cast<const uint8_t*>(d_xn), M, d_hc_lo, inj_dst, inv_hc,
                d_fp16_w, d_fp16_x, stream, cfg.is_neutr, d_tbl, d_excess, d_tail, &fp8_lo, &fp8_lo_sc)) {
          const NVFP4Mat nv_chunk_out = nv_mixed;
          __nv_bfloat16* mixed_bf16_dst = (want_mixed_bf16 && H <= 2560 && (H & 15) == 0)
              ? reinterpret_cast<__nv_bfloat16*>(d_mixed) : nullptr;
          float* mixed_dst = (mixed_bf16_dst == nullptr && (need_mixed_f32 || H > 2560)) ? d_mixed : nullptr;
          const size_t wup_f8_bytes = (static_cast<size_t>(w_up.rows) * w_up.cols + 255u) & ~size_t(255u);
          uint8_t* d_wup_f8 = reinterpret_cast<uint8_t*>(d_fp16_w);
          float*   d_wup_sc_buf = reinterpret_cast<float*>(d_wup_f8 + wup_f8_bytes);
          const float* d_wup_sc = d_wup_sc_buf;
          const float wup_fp8_max = 448.0f;
          if (w_up.qtype == GGML_FP8_HC_UP) {
            k_dequant_fp8_hc_up_to_fp8_row<<<dim3(H >> 5, hc), 256, 0, stream>>>(
                w_up.ptr, d_wup_f8, d_wup_sc_buf, H, hc, w_up.cols);
          } else if (w_up.cols <= 512) {
            k_dequant_q8p_to_fp8_warp_row<<<(w_up.rows + 7) / 8, 256, 0, stream>>>(
                w_up.ptr, w_up.rows, w_up.cols, w_up.row_bytes, d_wup_f8, d_wup_sc_buf, wup_fp8_max);
          } else {
            k_dequant_q8p_to_fp8_per_row<<<w_up.rows, 256, 0, stream>>>(
                w_up.ptr, w_up.rows, w_up.cols, w_up.row_bytes, d_wup_f8, d_wup_sc_buf, wup_fp8_max);
          }
          const bool fuse_sg_f8 = (shexp_gate_w != nullptr && shexp_gate_out != nullptr);
          if (fuse_sg_f8) {
            CUDA_CHECK(cudaMemsetAsync(shexp_gate_out, 0, static_cast<size_t>(M) * sizeof(float), stream));
          }
          const int n_mt = (M + 63) >> 6;
          const int gx_mt = std::min(n_mt, (M >= 1024) ? 16 : ((M >= 512) ? 8 : 4));
          const dim3 g_up(gx_mt, H >> 6);
          const float mix_s2 = (!strata_v125_mixed_nv_s2_explicit() && mixed_nv_s2_override > 0.0f)
              ? mixed_nv_s2_override
              : strata_v125_mixed_nv_s2();
          const bool want_hc_e4m3 = (also_fill_w3_xq && d_w3_xq != nullptr && d_w3_xs != nullptr && !has_trunk_nvfp4);
          const bool want_hc_both = (want_hc_e4m3 && w3_fp4_prefill_enabled() && nv_chunk_out.q != nullptr);
          if (want_hc_both) {
            if (mixed_dst != nullptr) {
              if (fuse_sg_f8) {
                k_hc_up_gate_collapse_fp8_prefill<1, true, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out, d_w3_xq, d_w3_xs);
              } else {
                k_hc_up_gate_collapse_fp8_prefill<1, false, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    nullptr, nullptr, d_w3_xq, d_w3_xs);
              }
            } else {
              if (fuse_sg_f8) {
                k_hc_up_gate_collapse_fp8_prefill<0, true, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out, d_w3_xq, d_w3_xs);
              } else {
                k_hc_up_gate_collapse_fp8_prefill<0, false, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    nullptr, nullptr, d_w3_xq, d_w3_xs);
              }
            }
            if (out_w3_e4m3_done) *out_w3_e4m3_done = true;
          } else if (want_hc_e4m3) {
            if (mixed_dst != nullptr) {
              if (fuse_sg_f8) {
                k_hc_up_gate_collapse_fp8_prefill<1, true, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out, d_w3_xq, d_w3_xs);
              } else {
                k_hc_up_gate_collapse_fp8_prefill<1, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    nullptr, nullptr, d_w3_xq, d_w3_xs);
              }
            } else {
              if (fuse_sg_f8) {
                k_hc_up_gate_collapse_fp8_prefill<0, true, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out, d_w3_xq, d_w3_xs);
              } else {
                k_hc_up_gate_collapse_fp8_prefill<0, false, true><<<g_up, 256, 0, stream>>>(
                    d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    nullptr, nullptr, d_w3_xq, d_w3_xs);
              }
            }
            if (out_w3_e4m3_done) *out_w3_e4m3_done = true;
          } else if (mixed_bf16_dst != nullptr) {
            if (fuse_sg_f8) {
              k_hc_up_gate_collapse_fp8_prefill<2, true><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  nullptr, mixed_bf16_dst, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  shexp_gate_w, shexp_gate_out);
            } else {
              k_hc_up_gate_collapse_fp8_prefill<2, false><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  nullptr, mixed_bf16_dst, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
            if (out_mixed_bf16_done) *out_mixed_bf16_done = true;
          } else if (mixed_dst != nullptr) {
            if (fuse_sg_f8) {
              k_hc_up_gate_collapse_fp8_prefill<1, true><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  shexp_gate_w, shexp_gate_out);
            } else {
              k_hc_up_gate_collapse_fp8_prefill<1, false><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          } else {
            if (fuse_sg_f8) {
              k_hc_up_gate_collapse_fp8_prefill<0, true><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                  shexp_gate_w, shexp_gate_out);
            } else {
              k_hc_up_gate_collapse_fp8_prefill<0, false><<<g_up, 256, 0, stream>>>(
                  d_wup_f8, d_wup_sc, w_up.cols, fp8_lo, fp8_lo_sc, reinterpret_cast<const uint8_t*>(d_xn),
                  nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          }
          if (fuse_sg_f8) {
            k_sigmoid_inplace_f32<<<(M + 255) / 256, 256, 0, stream>>>(
                shexp_gate_out, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_MOE_MLP);
            if (out_shexp_gate_done) *out_shexp_gate_done = true;
          }
          if (out_mixed_nv_s2) *out_mixed_nv_s2 = mix_s2;
          hc_nv_done = true;
        } else
#endif
        if (use_prefill_hc && dispatch_hc_down_inject_q8p_cublas(
                cublas, w_down, w_inj_eff, d_xn, M, d_hc_lo, inj_dst, inv_hc, d_fp16_w, d_fp16_x, stream, xn_is_fp16)) {
          const NVFP4Mat nv_chunk_out = (has_blackwell_fp4_tc && M >= d_nv_min) ? nv_mixed : NVFP4Mat{};
          const int64_t n_lo_tot = static_cast<int64_t>(M) * hc_lr;
          const bool can_up_cublas =
              (xn_is_fp16 && w_up.qtype == GGML_Q8_P && (w_up.cols & 31) == 0 && (H & 3) == 0 &&
               static_cast<size_t>(w_up.rows) * w_up.cols <= kMaxFp16WeightElems);
          __nv_bfloat16* mixed_bf16_dst = (want_mixed_bf16 && nv_chunk_out.q != nullptr && H <= 2560 && (H & 15) == 0)
              ? reinterpret_cast<__nv_bfloat16*>(d_mixed) : nullptr;
          float* mixed_dst = (mixed_bf16_dst == nullptr && (need_mixed_f32 || nv_chunk_out.q == nullptr || H > 2560)) ? d_mixed : nullptr;
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          const bool can_fused_s8_up =
              (v125_fused_hc_up && xn_is_fp16 && hc == 4 && (H & 63) == 0 &&
               w_up.qtype == GGML_Q8_P && (w_up.cols & 31) == 0 && w_up.cols <= 320 &&
               nv_chunk_out.q != nullptr && d_fp16_x != nullptr);
          if (can_fused_s8_up) {
            const int32_t nb32 = w_up.cols >> 5;
            int8_t* lo_q = reinterpret_cast<int8_t*>(d_fp16_x);
            const size_t lo_q_bytes = (static_cast<size_t>(M) * w_up.cols + 255u) & ~size_t(255u);
            float* lo_s = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_fp16_x) + lo_q_bytes);
            k_silu_quant_q8_hc_lo<<<(M * nb32 + 7) / 8, 256, 0, stream>>>(
                d_hc_lo, lo_q, lo_s, w_up.cols, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_HC_SILU);
            const bool fuse_sg_s8 = (shexp_gate_w != nullptr && shexp_gate_out != nullptr);
            if (fuse_sg_s8) {
              CUDA_CHECK(cudaMemsetAsync(shexp_gate_out, 0, static_cast<size_t>(M) * sizeof(float), stream));
            }
            const int n_mt = (M + 63) >> 6;
            const int gx_mt = std::min(n_mt, (M >= 1024) ? 16 : ((M >= 512) ? 8 : 4));
            const dim3 g_up(gx_mt, H >> 6);
            const float mix_s2 = (!strata_v125_mixed_nv_s2_explicit() && mixed_nv_s2_override > 0.0f)
                ? mixed_nv_s2_override
                : strata_v125_mixed_nv_s2();
            if (mixed_bf16_dst != nullptr) {
              if (fuse_sg_s8) {
                k_hc_up_gate_collapse_q8p_s8_prefill<2, true><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    nullptr, mixed_bf16_dst, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out);
              } else {
                k_hc_up_gate_collapse_q8p_s8_prefill<2, false><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    nullptr, mixed_bf16_dst, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
              if (out_mixed_bf16_done) *out_mixed_bf16_done = true;
            } else if (mixed_dst != nullptr) {
              if (fuse_sg_s8) {
                k_hc_up_gate_collapse_q8p_s8_prefill<1, true><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out);
              } else {
                k_hc_up_gate_collapse_q8p_s8_prefill<1, false><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    mixed_dst, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
            } else {
              if (fuse_sg_s8) {
                k_hc_up_gate_collapse_q8p_s8_prefill<0, true><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail,
                    shexp_gate_w, shexp_gate_out);
              } else {
                k_hc_up_gate_collapse_q8p_s8_prefill<0, false><<<g_up, 256, 0, stream>>>(
                    w_up.ptr, w_up.row_bytes, w_up.cols, lo_q, lo_s, reinterpret_cast<const __half*>(d_xn),
                    nullptr, nullptr, nv_chunk_out, H, M, mix_s2, cfg.is_neutr, d_tbl, d_excess, d_tail);
              }
            }
            if (fuse_sg_s8) {
              k_sigmoid_inplace_f32<<<(M + 255) / 256, 256, 0, stream>>>(
                  shexp_gate_out, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_MOE_MLP);
              if (out_shexp_gate_done) *out_shexp_gate_done = true;
            }
            if (out_mixed_nv_s2) *out_mixed_nv_s2 = mix_s2;
            hc_nv_done = true;
          } else
#endif
          {
            const bool use_silu_fp16 = (can_up_cublas && (n_lo_tot & 3) == 0 && d_fp16_x != nullptr);
            if (use_silu_fp16) {
              k_silu_f32_to_fp16_batch<<<((n_lo_tot >> 2) + 255) / 256, 256, 0, stream>>>(
                  d_hc_lo, d_fp16_x, n_lo_tot, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_HC_SILU);
            } else {
              k_silu_inplace_batch<<<dim3((hc_lr + 255) / 256, M), 256, 0, stream>>>(
                  d_hc_lo, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_HC_SILU);
            }
            if (!(can_up_cublas && dispatch_hc_up_gate_collapse_q8p_cublas(
                    cublas, w_up, use_silu_fp16 ? reinterpret_cast<const float*>(d_fp16_x) : d_hc_lo,
                    reinterpret_cast<const __half*>(d_xn), mixed_dst, H, hc, M,
                    d_fp16_w, d_fp16_x, reinterpret_cast<__half*>(d_hc_gate),
                    cfg.is_neutr, d_tbl, d_excess, d_tail, stream, use_silu_fp16, nv_chunk_out, &hc_nv_done,
                    mixed_bf16_dst, out_mixed_bf16_done, shexp_gate_w, shexp_gate_out, out_shexp_gate_done))) {
              k_hc_up_gate_collapse_q8p_mma_t<4><<<dim3(gx_up, (M + 31) >> 5), 256, 32768, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  d_hc_lo, d_xn, d_mixed, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          }
        } else if (M > 128) {
          const int gx_dn64 = ((w_down.rows + 63) >> 6) + (w_inj_eff ? 1 : 0);
          k_hc_down_inject_silu_q8p_mma_r64_t<8><<<dim3(gx_dn64, (M + 63) >> 6), 256, 0, stream>>>(
              w_down.ptr, w_down.rows, w_down.row_bytes,
              inj_ptr, inj_qt, inj_rows, inj_rb,
              w_down.cols, d_xn, M, d_hc_lo, inj_dst, inv_hc,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
          if (v125_hc_s8_mma) {
            k_hc_up_gate_collapse_q8p_s8_mma_t<4><<<dim3(gx_up, (M + 31) >> 5), 256, 32768, stream>>>(
                w_up.ptr, w_up.row_bytes, w_up.cols,
                d_hc_lo, d_xn, d_mixed, H, hc, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_hc_up_gate_collapse_q8p_mma_t<4><<<dim3(gx_up, (M + 31) >> 5), 256, 32768, stream>>>(
                w_up.ptr, w_up.row_bytes, w_up.cols,
                d_hc_lo, d_xn, d_mixed, H, hc, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        } else if (v127_small_hc_f16 && xn_is_fp16) {
          // V12.7 / [M9-1A] Split-K FP16-input Q8_P HC_DOWN + Deterministic SK Reduce/SiLU -> d16 HC_UP
          // M9-1A upgrades (STRATA_NO_M9_HC=1 kill-switch):
          //   - Wave-0 w_inj placement (blockIdx.x == 0), true cp_async_wait<1>(), L2::evict_first on HC weights,
          //     skip redundant d_mixed FP32 write when !write_mixed_f32, full Blackwell PDL chain!
          //   - Fix Wave 8 struct.ids (M=16) regression: gate lo_sm_sk8 strictly to M <= 8!
          const int gx_dn16 = ((w_down.rows + 15) >> 4) + (w_inj_eff ? 1 : 0);
          const int32_t n_lo_tot = M * w_down.rows;
          const int32_t n_inj_tot = w_inj_eff ? (M * inj_rows) : 0;
          const __half* xn_h = reinterpret_cast<const __half*>(d_xn);
          __half* hc_lo_h = reinterpret_cast<__half*>(d_hc_lo);
          // Skip redundant FP32 d_mixed write when caller guarantees FP16 mixed_h_out suffices (matches v127_small_hc_bf16).
          const bool write_mixed_f32_q8p =
              (need_mixed_f32 || mixed_h_out == nullptr ||
               (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min && !hc_nv_done));
          float* up_mixed_f32 = write_mixed_f32_q8p ? d_mixed : nullptr;
          auto run_hc_v127 = [&](auto nt_tag, auto sk_tag, int gy) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int SK = decltype(sk_tag)::value;
            float* y_lo_sk  = d_hc_gate;
            float* y_inj_sk = w_inj_eff ? (d_hc_gate + static_cast<size_t>(SK) * n_lo_tot) : nullptr;
            const int n_red = std::max(n_lo_tot, n_inj_tot);
#ifndef STRATA_HIP_AMD
            static const bool s_hc_down_1pass = []() {
              const char* e = std::getenv("STRATA_HC_DOWN_1PASS");
              return !(e && (e[0] == '0' || e[0] == 'n' || e[0] == 'N'));
            }();
            if (!strata_no_m9_hc() && !strata_no_hc_turbo() &&
                strata_qwen_effective_num_sms() >= 80 && M >= v17_min_m && M <= 16 && gy == 1 &&
                w_down.qtype == GGML_Q8_P && w_up.qtype == GGML_Q8_P &&
                w_down.cols == 8192 && w_down.row_bytes == 8704 && w_down.rows == 256 &&
                w_up.cols == 256 && w_up.row_bytes == 272 && hc == 4 && (H & 3) == 0 &&
                (!w_inj_eff || ((w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) && inj_rows <= 8))) {
              if (can_v17_2k_hc &&
                  strata_launch_hc_v17_2k(
                      v17_down_mma_ptr,
                      inj_ptr, inj_qt, inj_rows, inj_rb,
                      xn_h, M, d_hc_down_tmp, d_hc_down_cnt,
                      hc_lo_h, (w_inj_eff != nullptr && inj_rows > 0 && inj_dst != nullptr) ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                      v17_up_mma_ptr, H, hc, hc_lr,
                      up_mixed_f32, mixed_h_out,
                      cfg.is_neutr, d_tbl, d_excess, d_tail, stream, active_fuse_comb_v17)) {
                return;
              }
              const bool sk8_fit = (M <= 8 && d_coop_cnt != nullptr && d_hc_gate != nullptr &&
                  static_cast<size_t>(8) * M * (w_down.rows + inj_rows) <= static_cast<size_t>(std::max(M, 1)) * hc * H);
              const bool use_1pass = (s_hc_down_1pass || !sk8_fit);
              if (use_1pass || sk8_fit) {
                auto run_q8p_v7 = [&](auto bm_tag) {
                  constexpr int BM_T = decltype(bm_tag)::value;
                  if (use_1pass && hc_up_soa_ptr != nullptr && d_hc_down_tmp != nullptr && d_hc_down_cnt != nullptr &&
                      strata_launch_hc_down_up_q8p<BM_T>(
                          w_down.ptr, w_down.rows, w_down.row_bytes,
                          inj_ptr, inj_qt, inj_rows, inj_rb,
                          w_down.cols, xn_h, M, d_hc_down_tmp, d_hc_down_cnt,
                          hc_lo_h, (w_inj_eff != nullptr && inj_rows > 0 && inj_dst != nullptr) ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                          hc_up_soa_ptr, H, up_mixed_f32, mixed_h_out,
                          cfg.is_neutr, d_tbl, d_excess, d_tail, stream, active_fuse_comb)) {
                    return;
                  }
                  bool used_splitk_no_pdl = false;
                  if (use_1pass) {
                    const int32_t eff_inj_r = w_inj_eff ? inj_rows : 0;
                    if (strata_hc_down_splitk_enabled() && d_hc_down_tmp != nullptr && d_hc_down_cnt != nullptr) {
                      const bool has_inj = (w_inj_eff != nullptr && eff_inj_r > 0 && inj_dst != nullptr);
                      if (strata_hc_down_splitk_pdl_enabled()) {
                        strata_hc_launch_pdl(
                            k_m9_hc_down_q8p_splitk_f32l1<BM_T, true>, m9_hc_down_q8p_splitk_grid(has_inj), dim3(256), 0, stream,
                            w_down.ptr, w_down.rows, w_down.row_bytes,
                            inj_ptr, inj_qt, inj_rows, inj_rb,
                            w_down.cols, xn_h, M,
                            d_hc_down_tmp, d_hc_down_cnt,
                            hc_lo_h, has_inj ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else {
                        used_splitk_no_pdl = true;
                        k_m9_hc_down_q8p_splitk_f32l1<BM_T, false><<<m9_hc_down_q8p_splitk_grid(has_inj), dim3(256), 0, stream>>>(
                            w_down.ptr, w_down.rows, w_down.row_bytes,
                            inj_ptr, inj_qt, inj_rows, inj_rb,
                            w_down.cols, xn_h, M,
                            d_hc_down_tmp, d_hc_down_cnt,
                            hc_lo_h, has_inj ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      }
                    } else {
                      strata_launch_pdl(
                          k_m9_hc_down_q8p_1pass_tc<BM_T>, m9_hc_down_q8p_1pass_tc_grid(w_down.rows, eff_inj_r), dim3(256), 0, stream,
                          w_down.ptr, w_down.rows, w_down.row_bytes,
                          inj_ptr, inj_qt, inj_rows, inj_rb,
                          w_down.cols, xn_h, M, hc_lo_h, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                          cfg.is_neutr, d_tbl, d_excess, d_tail);
                    }
                  } else if constexpr (BM_T <= 8) {
                    float* y_lo_t  = d_hc_gate;
                    float* y_inj_t = w_inj_eff ? (d_hc_gate + static_cast<size_t>(8) * n_lo_tot) : nullptr;
                    strata_launch_pdl(
                        k_m9_hc_down_q8p_sk8_tc<BM_T>, m9_hc_down_q8p_sk8_tc_grid(w_inj_eff != nullptr), dim3(256), 0, stream,
                        w_down.ptr, w_down.rows, w_down.row_bytes,
                        inj_ptr, inj_qt, inj_rows, inj_rb,
                        w_down.cols, xn_h, M, y_lo_t, y_inj_t,
                        hc_lo_h, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                        cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 105);
                  }
                  if (hc_up_soa_ptr != nullptr) {
                    const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(hc_up_soa_ptr + m9_hc_up_q8p_soa_sc_off(H));
                    if (used_splitk_no_pdl) {
                      if (up_mixed_f32 != nullptr) {
                        k_m9_hc_up_q8p_soa_tc<BM_T, true, false, true><<<m9_hc_up_q8p_soa_tc_grid(H), dim3(128), 0, stream>>>(
                            hc_up_soa_ptr, sc_ptr, H, M, hc_lo_h, xn_h, up_mixed_f32, mixed_h_out,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else {
                        k_m9_hc_up_q8p_soa_tc<BM_T, true, false, false><<<m9_hc_up_q8p_soa_tc_grid(H), dim3(128), 0, stream>>>(
                            hc_up_soa_ptr, sc_ptr, H, M, hc_lo_h, xn_h, static_cast<float*>(nullptr), mixed_h_out,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      }
                    } else {
                      if (up_mixed_f32 != nullptr) {
                        strata_launch_pdl(
                            k_m9_hc_up_q8p_soa_tc<BM_T, true, true, true>, m9_hc_up_q8p_soa_tc_grid(H), dim3(128), 0, stream,
                            hc_up_soa_ptr, sc_ptr, H, M, hc_lo_h, xn_h, up_mixed_f32, mixed_h_out,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      } else {
                        strata_launch_pdl(
                            k_m9_hc_up_q8p_soa_tc<BM_T, true, true, false>, m9_hc_up_q8p_soa_tc_grid(H), dim3(128), 0, stream,
                            hc_up_soa_ptr, sc_ptr, H, M, hc_lo_h, xn_h, static_cast<float*>(nullptr), mixed_h_out,
                            cfg.is_neutr, d_tbl, d_excess, d_tail);
                      }
                    }
                  } else {
                    strata_launch_pdl(
                        k_m9_hc_up_f16in_d16_t<NT>, dim3((H + 15) >> 4, gy), dim3(128), 0, stream,
                        w_up.ptr, w_up.row_bytes, w_up.cols,
                        hc_lo_h, xn_h, up_mixed_f32, mixed_h_out, H, hc, M,
                        cfg.is_neutr, d_tbl, d_excess, d_tail);
                  }
                };
                if (M <= 4)      run_q8p_v7(std::integral_constant<int, 4>{});
                else if (M <= 8) run_q8p_v7(std::integral_constant<int, 8>{});
                else             run_q8p_v7(std::integral_constant<int, 16>{});
                return;
              }
            }
            if (!strata_no_m9_hc()) {
              strata_launch_pdl(
                  k_m9_hc_down_f16in_sk_t<NT, SK>, dim3(gx_dn16, gy, SK), dim3(256), 0, stream,
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, xn_h, M, y_lo_sk, y_inj_sk, inv_hc);
              strata_launch_pdl(
                  k_m9_hc_down_sk_reduce_silu<SK>, dim3((n_red + 255) / 256), dim3(256), 0, stream,
                  y_lo_sk, hc_lo_h, n_lo_tot,
                  y_inj_sk, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), n_inj_tot,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
              strata_launch_pdl(
                  k_m9_hc_up_f16in_d16_t<NT>, dim3((H + 15) >> 4, gy), dim3(128), 0, stream,
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  hc_lo_h, xn_h, up_mixed_f32, mixed_h_out, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
              return;
            }
#endif
            k_hc_down_f16in_sk_t<NT, SK><<<dim3(gx_dn16, gy, SK), 256, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, xn_h, M, y_lo_sk, y_inj_sk, inv_hc);
            k_hc_down_sk_reduce_silu<SK><<<(n_red + 255) / 256, 256, 0, stream>>>(
                y_lo_sk, hc_lo_h, n_lo_tot,
                y_inj_sk, w_inj_eff ? inj_dst : nullptr, n_inj_tot,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
            k_hc_up_f16in_d16_t<NT><<<dim3((H + 15) >> 4, gy), 128, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, w_up.cols,
                hc_lo_h, xn_h, up_mixed_f32, mixed_h_out, H, hc, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          };
          // [W8-A / M9-1A] On 48-SM GB10 (cols=8192), SK=8 yields 17*8=136 CTAs (94% SM util) for M<=8,
          // while M>=9 already saturates multi-wave occupancy at SK=4 without extra SK-reduce traffic!
          static const bool no_w8_hc_v127 = (getenv("STRATA_NO_W8_HC") && atoi(getenv("STRATA_NO_W8_HC")) != 0);
          const bool hi_sm_sk10 = (strata_qwen_effective_num_sms() >= 80 && (w_down.cols % 5120) == 0);
          const bool hi_sm_sk5  = (strata_qwen_effective_num_sms() >= 80 && (w_down.cols % 2560) == 0);
          const bool hi_sm_sk8  = (strata_qwen_effective_num_sms() >= 80 && (w_down.cols % 4096) == 0 &&
                                   static_cast<size_t>(8) * (w_down.rows + inj_rows) <= static_cast<size_t>(w_down.cols));
          const bool lo_sm_sk8  = (!no_w8_hc_v127 && strata_qwen_effective_num_sms() < 80 &&
                                   (w_down.cols % 4096) == 0 &&
                                   static_cast<size_t>(8) * (w_down.rows + inj_rows) <= static_cast<size_t>(w_down.cols));
          if (hi_sm_sk10 && M <= 40) {
            if (M <= 8)       run_hc_v127(std::integral_constant<int, 1>{}, std::integral_constant<int, 10>{}, 1);
            else if (M <= 16) run_hc_v127(std::integral_constant<int, 2>{}, std::integral_constant<int, 10>{}, 1);
            else if (M <= 24) run_hc_v127(std::integral_constant<int, 3>{}, std::integral_constant<int, 10>{}, 1);
            else if (M <= 32) run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 10>{}, 1);
            else              run_hc_v127(std::integral_constant<int, 5>{}, std::integral_constant<int, 10>{}, 1);
          } else if (hi_sm_sk5 && M > 40) {
            run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 5>{}, (M + 31) / 32);
          } else if (hi_sm_sk8 && M <= 40) {
            if (M <= 8)       run_hc_v127(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, 1);
            else if (M <= 16) run_hc_v127(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, 1);
            else if (M <= 24) run_hc_v127(std::integral_constant<int, 3>{}, std::integral_constant<int, 8>{}, 1);
            else if (M <= 32) run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, 1);
            else              run_hc_v127(std::integral_constant<int, 5>{}, std::integral_constant<int, 8>{}, 1);
          } else if (lo_sm_sk8 && M <= 32) {  // [W8-A] Restored M<=32 after live GB10 ablation (30.88 vs 31.97 ms/r at M=16!)
            if (M <= 8)       run_hc_v127(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, 1);
            else if (M <= 16) run_hc_v127(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{}, 1);
            else if (M <= 24) run_hc_v127(std::integral_constant<int, 3>{}, std::integral_constant<int, 8>{}, 1);
            else              run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{}, 1);
          } else {
            if (M <= 8)       run_hc_v127(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, 1);
            else if (M <= 16) run_hc_v127(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, 1);
            else if (M <= 24) run_hc_v127(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, 1);
            else if (M <= 32) run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1);
            else if (M <= 40) run_hc_v127(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, 1);
            else if (M <= 48) run_hc_v127(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{}, 1);
            else              run_hc_v127(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, (M + 31) / 32);
          }
          if (out_mixed_h_done && mixed_h_out != nullptr) *out_mixed_h_done = true;
        } else {
          // Exact 1-wave SM saturation on 48 SMs: 21 * 2 = 42 CTAs for M=17..64 (V12.5: native m16n8k32.s8 INT8 TC!)
          const int gx_dn16 = ((w_down.rows + 15) >> 4) + (w_inj_eff ? 1 : 0);
          auto run_hc_dn16 = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MT = NT * 8;
            if (v125_hc_s8_mma) {
              k_hc_down_inject_silu_q8p_s8_mma_r16_t<NT><<<dim3(gx_dn16, (M + MT - 1) / MT), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, d_xn, M, d_hc_lo, inj_dst, inv_hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_hc_down_inject_silu_q8p_mma_r16_t<NT><<<dim3(gx_dn16, (M + MT - 1) / MT), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, d_xn, M, d_hc_lo, inj_dst, inv_hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          };
          if (M <= 16)      run_hc_dn16(std::integral_constant<int, 1>{});
          else if (M <= 32) run_hc_dn16(std::integral_constant<int, 2>{});
          else if (M <= 48) run_hc_dn16(std::integral_constant<int, 3>{});
          else              run_hc_dn16(std::integral_constant<int, 4>{});

          auto run_hc_up_small = [&](auto nt_tag) {
            constexpr int NT = decltype(nt_tag)::value;
            constexpr int MT = NT * 8;
            const int gy = (M + MT - 1) / MT;
            if (v125_hc_s8_mma) {
              k_hc_up_gate_collapse_q8p_s8_mma_t<NT><<<dim3(gx_up, gy), 256, 32768, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  d_hc_lo, d_xn, d_mixed, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_hc_up_gate_collapse_q8p_mma_t<NT><<<dim3(gx_up, gy), 256, 32768, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  d_hc_lo, d_xn, d_mixed, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
          };
          if (M <= 16)      run_hc_up_small(std::integral_constant<int, 2>{});
          else if (M <= 24) run_hc_up_small(std::integral_constant<int, 3>{});
          else              run_hc_up_small(std::integral_constant<int, 4>{});
        }
#ifndef STRATA_HIP_AMD
      } else if (v127_small_hc_bf16) {
        // [LANE-B] Single-write d_xn (direct FP32 read when !skip_down_conv) + Planar-BF16 P5 + single-write d_mixed
        const int32_t inj_rows = w_inj_eff ? w_inj_eff->rows : 0;
        const uint8_t* inj_ptr = w_inj_eff ? w_inj_eff->ptr : nullptr;
        const int32_t inj_qt   = w_inj_eff ? w_inj_eff->qtype : GGML_F32;
        const int32_t inj_rb   = w_inj_eff ? w_inj_eff->row_bytes : 0;
        const int gx_dn16 = ((w_down.rows + 15) >> 4) + (w_inj_eff ? 1 : 0);
        const int32_t n_lo_tot  = M * w_down.rows;
        const int32_t n_inj_tot = w_inj_eff ? (M * inj_rows) : 0;
        const __nv_bfloat16* xn_bf16 = reinterpret_cast<const __nv_bfloat16*>(d_fp16_x);
        __nv_bfloat16* hc_lo_bf16 = reinterpret_cast<__nv_bfloat16*>(d_hc_lo);
        const bool dn_p5 = (w_down.p5_bf16_active != 0u);
        const bool up_p5 = (w_up.p5_bf16_active   != 0u);
        const bool dn_x_f32 = !skip_down_conv;
        const bool write_mixed_f32 =
            (need_mixed_f32 || mixed_h_out == nullptr ||
             (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min && !hc_nv_done));
        float* up_mixed_f32 = write_mixed_f32 ? d_mixed : nullptr;
        // Fix #4B: Case A fast path for hc_lr=16 (SK=8 -> 160 CTAs) and hc_lr=32 (SK=4 -> 144 CTAs)
        // with fused last-CTA reduction+SiLU+y_inj and wide aligned evict-first HC_UP (0.0 KL).
        const bool fast_bf16_case_a =
            (!strata_no_hc_fast_bf16() && strata_qwen_effective_num_sms() >= 80 && M >= 1 && M <= 8 &&
             (w_down.rows == 16 || w_down.rows == 32) && w_up.cols == w_down.rows &&
             w_down.cols == hc * H && (w_down.cols & 511) == 0 &&
             (reinterpret_cast<uintptr_t>(w_down.ptr) & 15u) == 0u &&
             (w_down.p5_bf16_active != 0u || w_down.row_bytes == w_down.cols * 2) &&
             (w_up.p5_bf16_active != 0u || w_up.row_bytes == w_up.cols * 2) &&
             ((reinterpret_cast<uintptr_t>(w_up.ptr) &
               ((w_up.cols == 32 || w_up.p5_bf16_active == 0u) ? 31u : 15u)) == 0u) &&
             (!w_inj_eff || ((w_inj_eff->qtype == GGML_BF16 || w_inj_eff->qtype == GGML_F32) &&
                             (reinterpret_cast<uintptr_t>(w_inj_eff->ptr) & 15u) == 0u &&
                             (w_inj_eff->row_bytes & 15) == 0 && w_inj_eff->rows <= 8)) &&
             d_coop_cnt != nullptr && d_hc_gate != nullptr &&
             static_cast<size_t>((w_down.rows == 16) ? 8 : 4) * (w_down.rows + inj_rows) <= static_cast<size_t>(hc * H));
        if (fast_bf16_case_a) {
          auto run_fast_case_a = [&](auto bm_tag, auto lr_tag, auto sk_tag) {
            constexpr int BM = decltype(bm_tag)::value;
            constexpr int LR = decltype(lr_tag)::value;
            constexpr int SK = decltype(sk_tag)::value;
            float* y_lo_sk  = d_hc_gate;
            float* y_inj_sk = w_inj_eff ? (d_hc_gate + static_cast<size_t>(SK) * M * LR) : nullptr;
            const int g_dn = LR + (w_inj_eff ? inj_rows : 0);
            if (dn_p5) {
              strata_launch_pdl(
                  k_hc_down_inject_silu_bf16_sk<BM, LR, SK, true>, dim3(g_dn, SK), dim3(256), 0, stream,
                  w_down.ptr, w_down.row_bytes, inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, d_xn, int32_t(0), M, y_lo_sk, y_inj_sk,
                  d_hc_lo, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 104,
                  w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
            } else {
              strata_launch_pdl(
                  k_hc_down_inject_silu_bf16_sk<BM, LR, SK, false>, dim3(g_dn, SK), dim3(256), 0, stream,
                  w_down.ptr, w_down.row_bytes, inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, d_xn, int32_t(0), M, y_lo_sk, y_inj_sk,
                  d_hc_lo, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), inv_hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 104,
                  uint8_t(0u), uint8_t(0u));
            }
            if (up_p5) {
              strata_launch_pdl(
                  k_hc_up_gate_collapse_bf16_p5_fast<BM, LR, true>, dim3((H + 15) >> 4), dim3(64), 0, stream,
                  w_up.ptr, w_up.row_bytes, d_hc_lo, int32_t(0), M,
                  d_xn, up_mixed_f32, mixed_h_out, H, hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  w_up.rows, w_up.p5_bf16_per_row, w_up.p5_bf16_base_exp);
            } else {
              strata_launch_pdl(
                  k_hc_up_gate_collapse_bf16_p5_fast<BM, LR, false>, dim3((H + 15) >> 4), dim3(64), 0, stream,
                  w_up.ptr, w_up.row_bytes, d_hc_lo, int32_t(0), M,
                  d_xn, up_mixed_f32, mixed_h_out, H, hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  int32_t(0), uint8_t(0u), uint8_t(0u));
            }
          };
          auto dispatch_lr = [&](auto bm_tag) {
            if (w_down.rows == 16) run_fast_case_a(bm_tag, std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
            else                   run_fast_case_a(bm_tag, std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
          };
          if (M == 1)      dispatch_lr(std::integral_constant<int, 1>{});
          else if (M == 2) dispatch_lr(std::integral_constant<int, 2>{});
          else if (M == 3) dispatch_lr(std::integral_constant<int, 3>{});
          else if (M == 4) dispatch_lr(std::integral_constant<int, 4>{});
          else if (M == 5) dispatch_lr(std::integral_constant<int, 5>{});
          else if (M == 6) dispatch_lr(std::integral_constant<int, 6>{});
          else if (M == 7) dispatch_lr(std::integral_constant<int, 7>{});
          else             dispatch_lr(std::integral_constant<int, 8>{});
          if (out_mixed_h_done && mixed_h_out != nullptr) *out_mixed_h_done = true;
        } else {
        auto run_hc_bf16 = [&](auto nt_tag, auto sk_tag, int gy) {
          constexpr int NT = decltype(nt_tag)::value;
          constexpr int SK = decltype(sk_tag)::value;
          float* y_lo_sk  = d_hc_gate;
          float* y_inj_sk = w_inj_eff ? (d_hc_gate + static_cast<size_t>(SK) * n_lo_tot) : nullptr;
          const int n_red = std::max(n_lo_tot, n_inj_tot);
          if (!strata_no_m9_hc()) {
            if (dn_p5) {
              if (dn_x_f32) {
                strata_launch_pdl(
                    k_m9_hc_down_bf16_sk_t<NT, SK, true, true>, dim3(gx_dn16, gy, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, static_cast<const __nv_bfloat16*>(nullptr), M, y_lo_sk, y_inj_sk, inv_hc,
                    d_xn, w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
              } else {
                strata_launch_pdl(
                    k_m9_hc_down_bf16_sk_t<NT, SK, true, false>, dim3(gx_dn16, gy, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, xn_bf16, M, y_lo_sk, y_inj_sk, inv_hc,
                    static_cast<const float*>(nullptr), w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
              }
            } else {
              if (dn_x_f32) {
                strata_launch_pdl(
                    k_m9_hc_down_bf16_sk_t<NT, SK, false, true>, dim3(gx_dn16, gy, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, static_cast<const __nv_bfloat16*>(nullptr), M, y_lo_sk, y_inj_sk, inv_hc,
                    d_xn, uint8_t(0u), uint8_t(0u));
              } else {
                strata_launch_pdl(
                    k_m9_hc_down_bf16_sk_t<NT, SK, false, false>, dim3(gx_dn16, gy, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, xn_bf16, M, y_lo_sk, y_inj_sk, inv_hc,
                    static_cast<const float*>(nullptr), uint8_t(0u), uint8_t(0u));
              }
            }
            strata_launch_pdl(
                k_m9_hc_down_sk_reduce_silu_bf16<SK>, dim3((n_red + 255) / 256), dim3(256), 0, stream,
                y_lo_sk, hc_lo_bf16, n_lo_tot,
                y_inj_sk, w_inj_eff ? inj_dst : static_cast<float*>(nullptr), n_inj_tot,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
            if (up_p5) {
              strata_launch_pdl(
                  k_m9_hc_up_bf16_d16_t<NT, true>, dim3((H + 15) >> 4, gy), dim3(128), 0, stream,
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  hc_lo_bf16, d_xn, up_mixed_f32, mixed_h_out, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  w_up.rows, w_up.p5_bf16_per_row, w_up.p5_bf16_base_exp);
            } else {
              strata_launch_pdl(
                  k_m9_hc_up_bf16_d16_t<NT, false>, dim3((H + 15) >> 4, gy), dim3(128), 0, stream,
                  w_up.ptr, w_up.row_bytes, w_up.cols,
                  hc_lo_bf16, d_xn, up_mixed_f32, mixed_h_out, H, hc, M,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  int32_t(0), uint8_t(0u), uint8_t(0u));
            }
            return;
          }
          if (dn_p5) {
            if (dn_x_f32) {
              k_hc_down_bf16_sk_t<NT, SK, true, true><<<dim3(gx_dn16, gy, SK), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, nullptr, M, y_lo_sk, y_inj_sk, inv_hc,
                  d_xn, w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
            } else {
              k_hc_down_bf16_sk_t<NT, SK, true, false><<<dim3(gx_dn16, gy, SK), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, xn_bf16, M, y_lo_sk, y_inj_sk, inv_hc,
                  nullptr, w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
            }
          } else {
            if (dn_x_f32) {
              k_hc_down_bf16_sk_t<NT, SK, false, true><<<dim3(gx_dn16, gy, SK), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, nullptr, M, y_lo_sk, y_inj_sk, inv_hc, d_xn);
            } else {
              k_hc_down_bf16_sk_t<NT, SK, false, false><<<dim3(gx_dn16, gy, SK), 256, 0, stream>>>(
                  w_down.ptr, w_down.rows, w_down.row_bytes,
                  inj_ptr, inj_qt, inj_rows, inj_rb,
                  w_down.cols, xn_bf16, M, y_lo_sk, y_inj_sk, inv_hc);
            }
          }
          k_hc_down_sk_reduce_silu_bf16<SK><<<(n_red + 255) / 256, 256, 0, stream>>>(
              y_lo_sk, hc_lo_bf16, n_lo_tot,
              y_inj_sk, w_inj_eff ? inj_dst : nullptr, n_inj_tot,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
          if (up_p5) {
            k_hc_up_bf16_d16_t<NT, true><<<dim3((H + 15) >> 4, gy), 128, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, w_up.cols,
                hc_lo_bf16, d_xn, up_mixed_f32, mixed_h_out, H, hc, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                w_up.rows, w_up.p5_bf16_per_row, w_up.p5_bf16_base_exp);
          } else {
            k_hc_up_bf16_d16_t<NT, false><<<dim3((H + 15) >> 4, gy), 128, 0, stream>>>(
                w_up.ptr, w_up.row_bytes, w_up.cols,
                hc_lo_bf16, d_xn, up_mixed_f32, mixed_h_out, H, hc, M,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        };
        static const bool no_w8_hc_bf16 = (getenv("STRATA_NO_W8_HC") && atoi(getenv("STRATA_NO_W8_HC")) != 0);
        const bool lo_sm_sk8_bf16 = (!no_w8_hc_bf16 && !strata_no_m9_hc() && strata_qwen_effective_num_sms() < 80 &&
                                     (w_down.cols % 1024) == 0 &&
                                     static_cast<size_t>(8) * (w_down.rows + inj_rows) <= static_cast<size_t>(w_down.cols));
        if (M <= 8 && lo_sm_sk8_bf16) run_hc_bf16(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}, 1);
        else if (M <= 8)              run_hc_bf16(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{}, 1);
        else if (M <= 16) run_hc_bf16(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, 1);
        else if (M <= 24) run_hc_bf16(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{}, 1);
        else if (M <= 32) run_hc_bf16(std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{}, 1);
        else if (M <= 40) run_hc_bf16(std::integral_constant<int, 5>{}, std::integral_constant<int, 4>{}, 1);
        else if (M <= 48) run_hc_bf16(std::integral_constant<int, 6>{}, std::integral_constant<int, 4>{}, 1);
        else              run_hc_bf16(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{}, (M + 31) / 32);
        if (out_mixed_h_done && mixed_h_out != nullptr) *out_mixed_h_done = true;
        }
#endif
      } else {
        dispatch_gemm_q8_1_cuda(w_down, q_xn, d_xn, M, d_hc_lo, inv_hc, stream, cublas, d_fp16_w, d_fp16_x, skip_down_conv);
        if (w_inj_eff) {
          // Reuse d_fp16_x / d_bf16_x converted by w_down (or fused RMSNorm) when qtypes match -> saves 96x conversions!
#ifdef STRATA_HIP_AMD
          const bool skip_inj_c = (w_down.qtype == w_inj_eff->qtype);
#else
          const bool skip_inj_c = (w_down.qtype == w_inj_eff->qtype && w_down.qtype != GGML_NVFP4);
#endif
          dispatch_gemm_q8_1_cuda(*w_inj_eff, q_xn, d_xn, M, inj_dst, inv_hc, stream, cublas, d_fp16_w, d_fp16_x, skip_inj_c);
        }
        k_silu_inplace_batch<<<dim3((hc_lr + 255) / 256, M), 256, 0, stream>>>(
            d_hc_lo, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_HC_SILU);
        dispatch_gemm_q8_1_cuda(w_up, q_hc_lo, d_hc_lo, M, d_hc_gate, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false);
        k_hc_gate_collapse_batch<<<dim3(((H >> 2) + 255) / 256, M), 256, 0, stream>>>(
            d_xn, d_hc_gate, d_mixed, H, hc, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      }
      if (!all_trunk_mixed_nvfp4) {  // [W7-A]
        const Q8_1Mat q_mix_prefill = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;  // [W6-C]
        launch_quant_q8_1(d_mixed, q_mix_prefill, H, M);
      }
      if (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min && !hc_nv_done) {
        launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
      }
      return;
    }

    const Q8_1Mat q_xn_use  = force_q8_1 ? Q8_1Mat{q_xn.q, nullptr, q_xn.ds32, q_xn.cols} : q_xn;
    const Q8_1Mat q_mix_use = force_q8_1 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
    const bool use_w8a32_down =
        (w_down.qtype == GGML_Q8_P && w_down.rows <= 512 && w_down.cols >= 1024 &&  // [W6-C]
         (!w_inj || w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32));
    const bool use_nvfp4_down =
        (w_down.qtype == GGML_NVFP4 && w_down.rows <= 512 && w_down.cols >= 1024 &&  // [W6-C]
         (w_down.cols & 15) == 0 && (!w_inj || w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32));
    const bool need_q_xn = (!use_w8a32_down && !use_nvfp4_down) && (qtype_supports_dp4a(w_down.qtype) || (w_inj && qtype_supports_dp4a(w_inj->qtype)));

    // 1. Grouped RMSNorm (float4 128-thr fast path when !need_q_xn, else 512-thr + fused Q8_1!)
    if (!skip_rmsnorm) {
      if (!need_q_xn && (H & 3) == 0) {
        strata_launch_pdl(
            k_grouped_rmsnorm_f4_batch, dim3(hc, M), dim3(128), 0, stream,
            res_in, w_norm, d_xn, static_cast<__nv_bfloat16*>(nullptr), hc, H, cfg.rms_eps, cfg.is_neutr,
            d_tbl, d_excess, d_tail, static_cast<int32_t>(CH_RMS_HC), false, false);
      } else {
        k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
            res_in, w_norm, d_xn, need_q_xn ? q_xn_use : Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_RMS_HC);
      }
    }

    // 2. Fused hc_down + scale + SiLU AND hc_inject + scale IN ONE LAUNCH (W8A32 Q8_P, NVFP4, Q8_1, OR BF16!)
    const bool can_fuse_down_q8 =
        (!use_w8a32_down && !use_nvfp4_down && w_down.qtype == GGML_Q8_0 && w_down.rows <= 512 && w_down.cols >= 1024 &&
         (!w_inj || w_inj->qtype == GGML_Q8_0 || w_inj->qtype == GGML_F32 || w_inj->qtype == GGML_BF16));
    const bool can_fuse_down_bf16 =
        (w_down.qtype == GGML_BF16 && w_down.rows <= 512 && w_down.cols >= 1024 &&
         (!w_inj || w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32));
    bool inj_done = false;
    if (use_w8a32_down || use_nvfp4_down || can_fuse_down_q8 || can_fuse_down_bf16) {
      const int32_t inj_rows = w_inj ? w_inj->rows : 0;
      const uint8_t* inj_ptr = w_inj ? w_inj->ptr : nullptr;
      const int32_t inj_qt   = w_inj ? w_inj->qtype : GGML_F32;
      const int32_t inj_rb   = w_inj ? w_inj->row_bytes : 0;
      auto run_down = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
        if (use_nvfp4_down) {
          if (strata_qwen_effective_num_sms() >= 80 && w_down.cols >= 4096) {
            k_hc_down_inject_silu_nvfp4_f32<BM, 256><<<w_down.rows + inj_rows, 256, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_hc_down_inject_silu_nvfp4_f32<BM, 128><<<w_down.rows + inj_rows, 128, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        } else if (use_w8a32_down) {
#ifndef STRATA_HIP_AMD
          // [M9-1A] High-BW sm_121a Q8_P HC_DOWN (BM=1: 2-row register-pipelined 256-bit v8.b32 L2::evict_first +
          // 32 KiB XOR-swizzled SMEM x + PDL = 0.961 ms @ 193.3 GB/s; BM=2..3: tiled SMEM x + L2::evict_first + PDL)
          const int32_t sms_dn = strata_qwen_effective_num_sms();
          const int tot_r_m9 = w_down.rows + inj_rows;
          const int g_dn_m9  = std::min(tot_r_m9, 3 * sms_dn);
          const bool inj_align_ok = (!w_inj || ((w_inj->row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(w_inj->ptr) & 15) == 0));
          const bool use_m9_dn = (BM == 1) ? strata_use_m9_hc_bm1() : !strata_no_m9_hc();
          if (use_m9_dn && (w_down.cols & 31) == 0 && inj_align_ok) {
            if constexpr (BM == 1) {
              if (!strata_no_hc_turbo() && off == 0 && cnt == 1 && w_down.cols <= 8192 &&
                  (w_down.row_bytes & 31) == 0 && (reinterpret_cast<uintptr_t>(w_down.ptr) & 31) == 0) {
                const int g_dn_t = std::min(tot_r_m9, sms_dn);
                strata_launch_pdl(
                    k_m9_hc_down_q8p_m1_turbo, dim3(g_dn_t), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
                return;
              }
              if (w_down.cols <= 8192 && (w_down.row_bytes & 31) == 0 && (reinterpret_cast<uintptr_t>(w_down.ptr) & 31) == 0) {
                strata_launch_pdl(
                    k_m9_hc_down_inject_silu_q8p_v8<1, 256>, dim3(g_dn_m9), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
                return;
              }
            } else if constexpr (BM == 2) {
              if ((w_down.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(w_down.ptr) & 15) == 0 && tot_r_m9 <= 4 * g_dn_m9) {
                strata_launch_pdl(
                    k_m9_hc_down_inject_silu_q8p_v8<2, 128>, dim3(g_dn_m9), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
                return;
              }
            } else if constexpr (BM == 3) {
              if ((w_down.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(w_down.ptr) & 15) == 0 && tot_r_m9 <= 4 * g_dn_m9) {
                strata_launch_pdl(
                    k_m9_hc_down_inject_silu_q8p_v8<3, 64>, dim3(g_dn_m9), dim3(256), 0, stream,
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
                return;
              }
            }
          }
          // [W8-A] Opt-in 2-stage cp.async Q8_P HC_DOWN (STRATA_W8_HC_CP2=1; GB10 live profile preferred direct q8p_f32: 2.9ms vs 3.2ms)
          static const bool en_w8_hc_dn = (getenv("STRATA_W8_HC_CP2") && atoi(getenv("STRATA_W8_HC_CP2")) != 0);
          const bool use_cp2_dn =
              (en_w8_hc_dn && (w_down.cols & 31) == 0 && (w_down.row_bytes & 15) == 0 &&
               w_down.row_bytes <= 11264 && (reinterpret_cast<uintptr_t>(w_down.ptr) & 15) == 0);
          if (use_cp2_dn) {
            const int tot_r = w_down.rows + inj_rows;
            const int g_dn = std::min(tot_r, 3 * sms_dn);
            const int32_t ws_s = strata_ws_rank_slot();
            if (w_down.row_bytes <= 8704) {
              if (sms_dn >= 80) {
                k_hc_down_inject_silu_q8p_cp2<BM, true, 8704><<<g_dn, 128, 0, stream>>>(
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, ws_s);
              } else {
                k_hc_down_inject_silu_q8p_cp2<BM, false, 8704><<<g_dn, 128, 0, stream>>>(
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, ws_s);
              }
            } else {
              if (sms_dn >= 80) {
                k_hc_down_inject_silu_q8p_cp2<BM, true, 11264><<<g_dn, 128, 0, stream>>>(
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, ws_s);
              } else {
                k_hc_down_inject_silu_q8p_cp2<BM, false, 11264><<<g_dn, 128, 0, stream>>>(
                    w_down.ptr, w_down.rows, w_down.row_bytes,
                    inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt,
                    d_hc_lo, d_inject, inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, ws_s);
              }
            }
          } else
#endif
          if (strata_qwen_effective_num_sms() >= 80 && w_down.cols >= 4096) {
            k_hc_down_inject_silu_q8p_f32<BM, 256><<<w_down.rows + inj_rows, 256, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_hc_down_inject_silu_q8p_f32<BM, 128><<<w_down.rows + inj_rows, 128, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        } else if (can_fuse_down_q8) {
          k_hc_down_inject_silu_q8_1<BM><<<w_down.rows + inj_rows, 256, 0, stream>>>(
              w_down.ptr, w_down.rows, w_down.row_bytes,
              inj_ptr, inj_qt, inj_rows, inj_rb,
              w_down.cols, q_xn_use, d_xn, off, cnt,
              d_hc_lo, d_inject, inv_hc,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          // [LANE-B] Planar-BF16 P5 dispatch for M=1..8 fused hc_down+inject+SiLU
#ifndef STRATA_HIP_AMD
          const bool fast_bf16_dn =
              (!strata_no_hc_fast_bf16() && strata_qwen_effective_num_sms() >= 80 &&
               (w_down.rows == 16 || w_down.rows == 32) &&
               w_down.cols == hc * H && (w_down.cols & 511) == 0 &&
               (reinterpret_cast<uintptr_t>(w_down.ptr) & 15u) == 0u &&
               (w_down.p5_bf16_active != 0u || w_down.row_bytes == w_down.cols * 2) &&
               (!w_inj || ((w_inj->qtype == GGML_BF16 || w_inj->qtype == GGML_F32) &&
                           (reinterpret_cast<uintptr_t>(w_inj->ptr) & 15u) == 0u &&
                           (w_inj->row_bytes & 15) == 0 && w_inj->rows <= 8)) &&
               d_coop_cnt != nullptr && d_hc_gate != nullptr &&
               static_cast<size_t>((w_down.rows == 16) ? 8 : 4) * (w_down.rows + inj_rows) <= static_cast<size_t>(hc * H));
          if (fast_bf16_dn) {
            auto run_dn_sk = [&](auto lr_tag, auto sk_tag) {
              constexpr int LR = decltype(lr_tag)::value;
              constexpr int SK = decltype(sk_tag)::value;
              float* y_lo_sk  = d_hc_gate;
              float* y_inj_sk = w_inj ? (d_hc_gate + static_cast<size_t>(SK) * cnt * LR) : nullptr;
              const int g_dn = LR + (w_inj ? inj_rows : 0);
              if (w_down.p5_bf16_active != 0u) {
                strata_launch_pdl(
                    k_hc_down_inject_silu_bf16_sk<BM, LR, SK, true>, dim3(g_dn, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.row_bytes, inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt, y_lo_sk, y_inj_sk,
                    d_hc_lo, w_inj ? d_inject : static_cast<float*>(nullptr), inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 104,
                    w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
              } else {
                strata_launch_pdl(
                    k_hc_down_inject_silu_bf16_sk<BM, LR, SK, false>, dim3(g_dn, SK), dim3(256), 0, stream,
                    w_down.ptr, w_down.row_bytes, inj_ptr, inj_qt, inj_rows, inj_rb,
                    w_down.cols, d_xn, off, cnt, y_lo_sk, y_inj_sk,
                    d_hc_lo, w_inj ? d_inject : static_cast<float*>(nullptr), inv_hc,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, d_coop_cnt + 104,
                    uint8_t(0u), uint8_t(0u));
              }
            };
            if (w_down.rows == 16) run_dn_sk(std::integral_constant<int, 16>{}, std::integral_constant<int, 8>{});
            else                   run_dn_sk(std::integral_constant<int, 32>{}, std::integral_constant<int, 4>{});
            return;
          }
#endif
          if (w_down.p5_bf16_active != 0u) {
            k_hc_down_inject_silu_bf16<BM, true><<<w_down.rows + inj_rows, 256, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                w_down.p5_bf16_per_row, w_down.p5_bf16_base_exp);
          } else {
            k_hc_down_inject_silu_bf16<BM, false><<<w_down.rows + inj_rows, 256, 0, stream>>>(
                w_down.ptr, w_down.rows, w_down.row_bytes,
                inj_ptr, inj_qt, inj_rows, inj_rb,
                w_down.cols, d_xn, off, cnt,
                d_hc_lo, d_inject, inv_hc,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
        }
      };
      if (M == 1)      run_down(std::integral_constant<int, 1>{}, 0, 1);
      else if (M == 2) run_down(std::integral_constant<int, 2>{}, 0, 2);
      else if (M == 3) run_down(std::integral_constant<int, 3>{}, 0, 3);
      else if (M == 4) run_down(std::integral_constant<int, 4>{}, 0, 4);
      else if (M == 5) run_down(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_down(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          run_down(std::integral_constant<int, 4>{}, off, cnt);
        }
      }
      inj_done = true;
    } else {
      dispatch_gemm_q8_1_cuda(w_down, q_xn_use, d_xn, M, d_hc_lo, inv_hc, stream);
      k_silu_inplace_batch<<<dim3((hc_lr + 255) / 256, M), 256, 0, stream>>>(
          d_hc_lo, hc_lr, M, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_HC_SILU);
    }

    // 3. Fused hc_up + sigmoid + collapse (W8A32 Q8_P, Q8_1, OR BF16!)
    if (w_up.qtype == GGML_Q8_P && w_up.cols <= 512 && (w_up.cols % 32 == 0) && hc <= 4) {  // [W6-C]
      const bool use_cp2 = ((H & 7) == 0 && hc == 4 && w_up.cols <= 320 && w_up.row_bytes <= 384 &&
                            (w_up.row_bytes & 15) == 0 && (reinterpret_cast<uintptr_t>(w_up.ptr) & 15) == 0);
      const int32_t sms = strata_qwen_effective_num_sms();
      const int blocks_x = use_cp2 ? std::min(H / 8, 4 * sms) : ((H + 15) / 16);
      auto run_up_q8 = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
        if (use_cp2) {
#ifndef STRATA_HIP_AMD
          // [M9-1A] Tight-SMEM Contiguous-Range Q8_P HC_UP + L2::evict_first + Blackwell PDL (17.4 KiB -> 0.913 ms @ 197.6 GB/s!)
          const bool use_m9_up = (BM == 1) ? strata_use_m9_hc_bm1() : !strata_no_m9_hc();
          if (use_m9_up) {
            if constexpr (BM == 1) {
              if (!strata_no_hc_turbo() && off == 0 && cnt == 1 &&
                  w_up.cols == 256 && w_up.row_bytes == 272 && hc == 4 && (H & 3) == 0 &&
                  hc_up_soa_ptr != nullptr) {
                const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(hc_up_soa_ptr + m9_hc_up_q8p_soa_sc_off(H));
                strata_launch_pdl(
                    k_m9_hc_up_q8p_soa_tc<1, false>, m9_hc_up_q8p_soa_tc_grid(H), dim3(128), 0, stream,
                    hc_up_soa_ptr, sc_ptr, H, int32_t(1), d_hc_lo, d_xn, d_mixed, static_cast<__half*>(nullptr),
                    cfg.is_neutr, d_tbl, d_excess, d_tail);
                return;
              }
            }
            const int n_tiles_up = H >> 3;
            const int g_up = (sms < 80 && n_tiles_up == 256) ? 128 : std::min(n_tiles_up, 3 * sms);
            if (w_up.cols <= 256 && w_up.row_bytes <= 272) {
              strata_launch_pdl(
                  k_m9_hc_up_gate_collapse_q8p_cp2<BM, 272, 64>, dim3(g_up), dim3(128), 0, stream,
                  w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
                  d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              strata_launch_pdl(
                  k_m9_hc_up_gate_collapse_q8p_cp2<BM, 384, 80>, dim3(g_up), dim3(128), 0, stream,
                  w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
                  d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
            return;
          }
#endif
          if constexpr (BM == 1) {
            if (sms >= 80 && off == 0 && cnt == 1) {
              k_hc_up_gate_collapse_q8p_m1_fast<<<H >> 2, 64, 0, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo,
                  d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
              return;
            }
          }
#ifndef STRATA_HIP_AMD
          // [W8-A] Opt-in 4-dim contiguous-range cp2_4d (STRATA_W8_HC_CP2=1; GB10 live profile preferred 8-dim cp2: 2.9ms vs 3.2ms)
          static const bool en_w8_hc_up = (getenv("STRATA_W8_HC_CP2") && atoi(getenv("STRATA_W8_HC_CP2")) != 0);
          if (en_w8_hc_up && (H & 3) == 0) {
            const int blocks_4d = std::min(H >> 2, 4 * sms);
            if (w_up.cols <= 256 && w_up.row_bytes <= 272) {
              k_hc_up_gate_collapse_q8p_cp2_4d<BM, 272, 64><<<blocks_4d, 128, 0, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
                  d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
            } else {
              k_hc_up_gate_collapse_q8p_cp2_4d<BM, 384, 80><<<blocks_4d, 128, 0, stream>>>(
                  w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
                  d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
            }
            return;
          }
#endif
          k_hc_up_gate_collapse_q8p_cp2<BM><<<blocks_x, 128, 0, stream>>>(
              w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
              d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        } else {
          k_hc_up_gate_collapse_q8p_f32<BM><<<blocks_x, 256, 0, stream>>>(
              w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
              d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
      };
      if (M == 1)      run_up_q8(std::integral_constant<int, 1>{}, 0, 1);
      else if (M == 2) run_up_q8(std::integral_constant<int, 2>{}, 0, 2);
      else if (M == 3) run_up_q8(std::integral_constant<int, 3>{}, 0, 3);
      else if (M == 4) run_up_q8(std::integral_constant<int, 4>{}, 0, 4);
      else if (M == 5) run_up_q8(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_up_q8(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          run_up_q8(std::integral_constant<int, 4>{}, off, cnt);
        }
      }
      if (!all_trunk_mixed_nvfp4) launch_quant_q8_1(d_mixed, q_mix_use, H, M);  // [W6-C] [W7-A]
    } else if (w_up.qtype == GGML_NVFP4 && w_up.cols <= 512 && (w_up.cols % 16 == 0) && hc <= 4) {  // [W6-C]
      const int blocks_x = (H + 15) / 16;
      auto run_up_nv = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
        k_hc_up_gate_collapse_nvfp4_f32<BM><<<blocks_x, 256, 0, stream>>>(
            w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
            d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
      };
      if (M == 1)      run_up_nv(std::integral_constant<int, 1>{}, 0, 1);
      else if (M == 2) run_up_nv(std::integral_constant<int, 2>{}, 0, 2);
      else if (M == 3) run_up_nv(std::integral_constant<int, 3>{}, 0, 3);
      else if (M == 4) run_up_nv(std::integral_constant<int, 4>{}, 0, 4);
      else if (M == 5) run_up_nv(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_up_nv(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          run_up_nv(std::integral_constant<int, 4>{}, off, cnt);
        }
      }
      if (!all_trunk_mixed_nvfp4) launch_quant_q8_1(d_mixed, q_mix_use, H, M);  // [W6-C] [W7-A]
    } else if (w_up.qtype == GGML_Q8_0 && w_up.cols <= 512 && (w_up.cols % 32 == 0) && hc <= 4) {
      const int blocks_x = (H + 31) / 32;
      auto run_up = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
        k_hc_up_gate_collapse_q8_1_fast<BM><<<blocks_x, 1024, 0, stream>>>(
            w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
            d_xn, d_mixed, all_trunk_mixed_nvfp4 ? Q8_1Mat{} : q_mix_use, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);  // [W7-A]
      };
      if (M == 1)      run_up(std::integral_constant<int, 1>{}, 0, 1);
      else if (M == 2) run_up(std::integral_constant<int, 2>{}, 0, 2);
      else if (M == 3) run_up(std::integral_constant<int, 3>{}, 0, 3);
      else if (M == 4) run_up(std::integral_constant<int, 4>{}, 0, 4);
      else if (M == 5) run_up(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_up(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          run_up(std::integral_constant<int, 4>{}, off, cnt);
        }
      }
    } else if (w_up.qtype == GGML_BF16 && w_up.cols <= 512 &&  // [W6-C]
               (w_up.cols & 7) == 0 && (w_up.row_bytes & 15) == 0 && hc <= 4) {
      const int blocks_x = (H + 7) / 8;
#ifndef STRATA_HIP_AMD
      const bool fast_bf16_up =
          (!strata_no_hc_fast_bf16() && strata_qwen_effective_num_sms() >= 80 &&
           (w_up.cols == 16 || w_up.cols == 32) &&
           (w_up.p5_bf16_active != 0u || w_up.row_bytes == w_up.cols * 2) &&
           ((reinterpret_cast<uintptr_t>(w_up.ptr) &
             ((w_up.cols == 32 || w_up.p5_bf16_active == 0u) ? 31u : 15u)) == 0u));
      const bool up_write_f32 =
          (need_mixed_f32 || mixed_h_out == nullptr || !all_trunk_mixed_nvfp4 ||
           (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min));
      float* up_mixed_f32 = up_write_f32 ? d_mixed : nullptr;
#endif
      // [LANE-B] Planar-BF16 P5 dispatch for M=1..8 fused hc_up+sigmoid+collapse
      auto run_up_bf = [&](auto bm_tag, int32_t off, int32_t cnt) {
        constexpr int BM = decltype(bm_tag)::value;
#ifndef STRATA_HIP_AMD
        if (fast_bf16_up) {
          auto run_up_fast = [&](auto lr_tag) {
            constexpr int LR = decltype(lr_tag)::value;
            if (w_up.p5_bf16_active != 0u) {
              strata_launch_pdl(
                  k_hc_up_gate_collapse_bf16_p5_fast<BM, LR, true>, dim3((H + 15) >> 4), dim3(64), 0, stream,
                  w_up.ptr, w_up.row_bytes, d_hc_lo, off, cnt,
                  d_xn, up_mixed_f32, mixed_h_out, H, hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  w_up.rows, w_up.p5_bf16_per_row, w_up.p5_bf16_base_exp);
            } else {
              strata_launch_pdl(
                  k_hc_up_gate_collapse_bf16_p5_fast<BM, LR, false>, dim3((H + 15) >> 4), dim3(64), 0, stream,
                  w_up.ptr, w_up.row_bytes, d_hc_lo, off, cnt,
                  d_xn, up_mixed_f32, mixed_h_out, H, hc,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  int32_t(0), uint8_t(0u), uint8_t(0u));
            }
          };
          if (w_up.cols == 16) run_up_fast(std::integral_constant<int, 16>{});
          else                 run_up_fast(std::integral_constant<int, 32>{});
          return;
        }
#endif
        if (w_up.p5_bf16_active != 0u) {
          k_hc_up_gate_collapse_bf16<BM, true><<<blocks_x, 256, 0, stream>>>(
              w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
              d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail,
              w_up.rows, w_up.p5_bf16_per_row, w_up.p5_bf16_base_exp);
        } else {
          k_hc_up_gate_collapse_bf16<BM, false><<<blocks_x, 256, 0, stream>>>(
              w_up.ptr, w_up.row_bytes, w_up.cols, d_hc_lo, off, cnt,
              d_xn, d_mixed, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        }
      };
      if (M == 1)      run_up_bf(std::integral_constant<int, 1>{}, 0, 1);
      else if (M == 2) run_up_bf(std::integral_constant<int, 2>{}, 0, 2);
      else if (M == 3) run_up_bf(std::integral_constant<int, 3>{}, 0, 3);
      else if (M == 4) run_up_bf(std::integral_constant<int, 4>{}, 0, 4);
      else if (M == 5) run_up_bf(std::integral_constant<int, 5>{}, 0, 5);
      else if (M <= 8) run_up_bf(std::integral_constant<int, 8>{}, 0, M);
      else {
        for (int32_t off = 0; off < M; off += 4) {
          const int32_t cnt = (M - off < 4) ? (M - off) : 4;
          run_up_bf(std::integral_constant<int, 4>{}, off, cnt);
        }
      }
#ifndef STRATA_HIP_AMD
      if (fast_bf16_up && out_mixed_h_done && mixed_h_out != nullptr) *out_mixed_h_done = true;
#endif
      if (!all_trunk_mixed_nvfp4) launch_quant_q8_1(d_mixed, q_mix_use, H, M);  // [W6-C] [W7-A]
    } else {
      const Q8_1Mat q_lo_use = force_q8_1 ? Q8_1Mat{q_hc_lo.q, nullptr, q_hc_lo.ds32, q_hc_lo.cols} : q_hc_lo;
      if (qtype_supports_dp4a(w_up.qtype)) launch_quant_q8_1(d_hc_lo, q_lo_use, hc_lr, M);
      dispatch_gemm_q8_1_cuda(w_up, q_lo_use, d_hc_lo, M, d_hc_gate, 1.0f, stream);
      k_hc_gate_collapse_batch<<<dim3(((H >> 2) + 255) / 256, M), 256, 0, stream>>>(
          d_xn, d_hc_gate, d_mixed, H, hc, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
      if (!all_trunk_mixed_nvfp4) launch_quant_q8_1(d_mixed, q_mix_use, H, M);  // [W7-A]
    }

    if (w_inj && !inj_done) {
      dispatch_gemm_q8_1_cuda(*w_inj, q_xn_use, d_xn, M, d_inject, inv_hc, stream);
    }
    if (has_blackwell_fp4_tc && has_trunk_nvfp4 && M >= d_nv_min) {
      launch_quant_nvfp4(d_mixed, nv_mixed, H, M);
    }
  }

  // Enqueue one expert layer in exec_mode == 1 (Strata W-TinyLFU + Pinned Arena + 2-Stream Async Overlap!)
  // Returns true if d_block_out already contains the combined weighted routed MoE output (hybrid CPU-cold path).
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DENSE_HC_MIX

#ifdef QWEN_FLASH_SEC_DENSE_HC_FWD_PRELUDE
#ifdef STRATA_GPU
  void ensure_wy64_scratch() {
    if (d_wy_W_f16 != nullptr || !gdn_wy64_enabled || cfg.gdn_key_dim != 128 || cfg.gdn_value_dim != 128) return;
#ifndef STRATA_HIP_AMD
    if (strata_cuda_max_optin_smem() < kStWy64ScanSmem) return;
#endif
    const size_t Hv = static_cast<size_t>(cfg.gdn_value_heads);
    const size_t MB = static_cast<size_t>(scratch_max_m);
    const size_t n_wy = (MB + kStWy64 - 1) / kStWy64;
    CUDA_CHECK(cudaMalloc(&d_wy_W_f16,      Hv * MB * 128 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wy_U_f16,      Hv * MB * 128 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wy_QK_f16,     Hv * n_wy * kStWy64 * kStWy64 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wy_S_hist_f16, Hv * n_wy * 128 * 128 * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_wy_ginit,      Hv * n_wy * kStWy64 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wy_gtail,      Hv * n_wy * kStWy64 * sizeof(float)));
  }

  inline bool can_df2_preproj(int32_t M, bool save_verify_bufs, bool batch_seqs, bool is_batch_prefill) const {
#ifdef STRATA_HIP_AMD
    // A/B verified on Strix Halo gfx1151 (40 CUs, unified LPDDR5X): concurrent df2_proj_stream
    // contends with Target L36-39 for memory bandwidth (-0.7 to -1.2 tok/s across T=1..3).
    (void)M; (void)save_verify_bufs; (void)batch_seqs; (void)is_batch_prefill;
    return false;
#else
    static const bool no_df2_overlap = []() {
      const char* ev = getenv("STRATA_NO_DF2_OVERLAP");
      return (ev && atoi(ev) != 0);
    }();
    return (!no_df2_overlap && save_verify_bufs && batch_seqs && !is_batch_prefill &&
            df2.loaded && df2.enabled && df2.d_b_pre_k != nullptr && df2.d_b_pre_v != nullptr &&
            df2.d_feat_buf != nullptr && df2.max_tap_layer >= 0 &&
            M >= 1 && M <= kDf2MaxBatchM && M <= df2.feat_cap &&
            df2_proj_stream != nullptr && ev_df2_tap_ready != nullptr &&
            ev_df2_preproj_done != nullptr && ev_df2_ovl_done != nullptr);
#endif
  }

  inline void wait_df2_ovl_done(cudaStream_t st) {
#ifdef STRATA_GPU
    if (df2_ovl_wait_pending && ev_df2_ovl_done != nullptr) {
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_df2_ovl_done, 0));
      df2_ovl_wait_pending = false;
      df2_preproj_wait_pending = false;
    } else if (df2_preproj_wait_pending && ev_df2_preproj_done != nullptr) {
      CUDA_CHECK(cudaStreamWaitEvent(st, ev_df2_preproj_done, 0));
      df2_preproj_wait_pending = false;
    }
#else
    (void)st;
#endif
  }

  void enqueue_cuda_forward_batch(int32_t M, int32_t lm_mode, bool save_verify_bufs, bool save_mtp_rin,
                                  bool batch_seqs = false, int32_t seqs_S = 1, int32_t tree_alt_start = 0,
                                  bool qsa_sparse_prefill = false, int32_t ragged_B = 0,
                                  const int32_t* h_bp_tok_off = nullptr,
                                  const int32_t* h_bp_slot_ids = nullptr,
                                  int32_t host_start_pos = -1,
                                  const int32_t* h_bp_start_pos = nullptr,
                                  void (*on_ple_ready)(void*) = nullptr,
                                  void* on_ple_ready_ctx = nullptr,
                                  int32_t loop_T_override = 0,
                                  const int32_t* d_tree_alt_start = nullptr,
                                  int32_t loop_half_mode = 0,
                                  const void* photon_ctx_v = nullptr,
                                  int32_t l20_split_mode = 0,            // [LANE-C] 2E: 1=L0..19, 2=L20..39+lm_head
                                  const void* loop_cd_ctx_v = nullptr,   // [LANE-F]
                                  const LoopCondStageSpec* loop_cond_stage = nullptr) { // [GCPU Upgrade #1]
    const int32_t lc_mode = (loop_cond_stage != nullptr) ? loop_cond_stage->mode : 0;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
#if STRATA_ENABLE_LOOPD_ENABLED
    const LoopDCrossDepthCtx* loop_cd_ctx = static_cast<const LoopDCrossDepthCtx*>(loop_cd_ctx_v);  // [LANE-F]
    const bool cd_active    = (loop_cd_ctx != nullptr && loop_cd_ctx->n_stages > 0 && loop_pack.loaded);  // [LANE-F]
    const bool cd_force_f32 = (cd_active && loop_cd_ctx->force_exact_f32);  // [LANE-F]
#else
    (void)loop_cd_ctx_v;  // [LANE-F]
    const bool cd_active = false; (void)cd_active;  // [LANE-F]
    const bool cd_force_f32 = false; (void)cd_force_f32;  // [LANE-F]
#endif
    const PhotonPassCtx* photon_ctx = static_cast<const PhotonPassCtx*>(photon_ctx_v);
    const bool photon_refresh =
        (photon_ctx != nullptr && photon_ctx->mode == 4 && photon.loaded &&
         photon.d_ple_conv_zero != nullptr && photon.d_gdn_conv_zero != nullptr &&
         (photon_ctx->d_gdn_anchor != nullptr || photon.d_gdn_anchor != nullptr));
    const bool photon_teacher_exact =
        (photon_ctx != nullptr && photon_ctx->mode == 0 && photon_ctx->teacher_hook != nullptr &&
         !photon_ctx->teacher_hook->is_coarse_pass);
    const bool photon_teacher_coarse =
        (photon_ctx != nullptr && photon_ctx->mode == 2 && photon_ctx->teacher_hook != nullptr &&
         photon_ctx->teacher_hook->is_coarse_pass);
    const int32_t photon_C = (photon_ctx != nullptr && (photon_ctx->compress_factor == 4 || photon_ctx->compress_factor == 8))
        ? photon_ctx->compress_factor
        : (photon.loaded ? static_cast<int32_t>(photon.hdr.compress_factor) : 8);
    const bool skip_df2_taps_photon = (photon_ctx != nullptr && (photon_ctx->mode >= 1 || photon_ctx->teacher_hook != nullptr));
#else
    (void)photon_ctx_v; (void)loop_cd_ctx_v;  // [LANE-F]
    const bool cd_active = false; (void)cd_active;  // [LANE-F]
    const bool cd_force_f32 = false; (void)cd_force_f32;  // [LANE-F]
    const void* photon_ctx = nullptr;
    const bool photon_refresh = false;
    const bool photon_teacher_exact = false;
    const bool photon_teacher_coarse = false;
    const int32_t photon_C = 8;
    const bool skip_df2_taps_photon = false;
    (void)photon_refresh; (void)photon_teacher_exact; (void)photon_teacher_coarse; (void)photon_C; (void)skip_df2_taps_photon;
#endif
    strata_ws_rank_slot() = ep_rank;
    if (M > 16) l2_pin.pin_default(stream);  // [M9-1A] Prefill / large batch resets single-slot GDN L2 pin (graph-capture safe)
    // [NEW-P0-2] Never silently upgrade eff_loop_T behind callers' backs when loop_T_override == 0;
    // callers resolve Hyper-Loop T explicitly via resolve_single_loop_passes() / select_hyperloop_batch_passes(),
    // ensure scratch_cap_m >= M, and pass loop_T_override explicitly. Enforce a hard defensive clamp here!
    int32_t eff_loop_T = (!loop_pack.loaded)
        ? 1
        : ((loop_T_override > 0)
               ? loop_pack.clamp_passes(loop_T_override)
               : (batch_seqs ? 1 : loop_pack.clamp_passes(cur_single_loop_passes)));
    if (eff_loop_T >= 2 && M > loop_pack.scratch_cap_m) {
      eff_loop_T = 1;
    }
    const int H = cfg.hidden, hc = cfg.hc_count, hc_dim = hc * H;
    const int Hk = cfg.gdn_key_heads, Hv = cfg.gdn_value_heads;
    const int dk = cfg.gdn_key_dim, dv = cfg.gdn_value_dim;
    const int conv_dim = 2 * Hk * dk + Hv * dv;
    const int Hq = cfg.n_heads, Hkv = cfg.n_kv_heads, hd = cfg.head_dim;
    const int K_exp = cfg.n_experts_used;
    const bool use_ragged = (batch_seqs && ragged_B > 0);
    const int32_t B_seqs = use_ragged ? ragged_B : (batch_seqs ? (M / std::max<int32_t>(1, seqs_S)) : 1);
    const bool is_any_batch_prefill =
        (batch_seqs && !save_verify_bufs && ragged_B > 0 &&
         h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr);
    const bool is_batch_prefill = (is_any_batch_prefill && M >= 64);
    int32_t bp_min_len = 0, bp_max_len = 0;
#ifdef STRATA_HIP_AMD
    bool bp_all_sp0 = false;
    bool bp_all_64_aligned = false;
#endif
    if (is_batch_prefill) {
      bp_min_len = h_bp_tok_off[1] - h_bp_tok_off[0];
      bp_max_len = bp_min_len;
#ifdef STRATA_HIP_AMD
      bp_all_sp0 = (h_bp_start_pos == nullptr || h_bp_start_pos[0] == 0);
      bp_all_64_aligned = ((bp_min_len & 63) == 0);
#endif
      for (int32_t bi = 1; bi < ragged_B; ++bi) {
        const int32_t lb = h_bp_tok_off[bi + 1] - h_bp_tok_off[bi];
        if (lb < bp_min_len) bp_min_len = lb;
        if (lb > bp_max_len) bp_max_len = lb;
#ifdef STRATA_HIP_AMD
        if (h_bp_start_pos != nullptr && h_bp_start_pos[bi] != 0) bp_all_sp0 = false;
        if ((lb & 63) != 0) bp_all_64_aligned = false;
#endif
      }
    }
    (void)bp_max_len;
    const int32_t* r_tok_off = use_ragged ? d_b_tok_off : nullptr;
    const int32_t* r_tok_bi  = use_ragged ? d_b_tok_bi  : nullptr;
    const int32_t* r_tok_s   = use_ragged ? d_b_tok_s   : nullptr;
    const size_t ple_seq_stride = static_cast<size_t>(hc_dim) * (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
    const size_t gdn_conv_layer_elems = static_cast<size_t>(conv_dim) * (cfg.gdn_conv_kernel - 1);
    const size_t gdn_S_layer_elems = static_cast<size_t>(Hv) * dk * dv;
    const size_t kv_hd_data = (batch_seqs && use_batch_nvfp4_kv) ? static_cast<size_t>(hd >> 1) : static_cast<size_t>(hd);
    const size_t kv_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv * kv_hd_data;
    const size_t kv_bsc_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv * static_cast<size_t>(hd >> 4);
    const size_t kv_sc_layer_elems = static_cast<size_t>(cfg.max_context) * Hkv;
    const bool is_prefill_fast = (!save_verify_bufs && (!batch_seqs || is_batch_prefill) && M >= prefill_dense_nv_min_m);
    const int32_t eff_dense_nv_min_m = is_prefill_fast ? std::min(dense_nvfp4_mma_min_m, prefill_dense_nv_min_m) : dense_nvfp4_mma_min_m;
    const bool use_nv_dense = (has_blackwell_fp4_tc && M >= eff_dense_nv_min_m);
    const NVFP4Mat nv_mix_u = (use_nv_dense && has_trunk_nvfp4) ? nv_mixed : NVFP4Mat{};
#ifdef STRATA_HIP_AMD
    const bool allow_batch_f16in = false;
#else
    const int32_t f16in_min_m = strata_no_f16in_m23() ? 4 : 2;
    const bool allow_batch_f16in = (!use_nv_dense && !cd_force_f32) && (M >= f16in_min_m && M <= 64);
#endif
#ifdef STRATA_HIP_AMD
    const bool use_prefill_hc = ((hip_iu4_enabled && M >= 12) || (is_prefill_fast && M >= prefill_dense_nv_min_m));
#else
    const bool use_prefill_hc = (M >= 256 || (is_prefill_fast && M >= prefill_dense_nv_min_m));
#endif
    // [W15-F5/F6] Keep short/medium cold prefills (M <= 1024 default, configurable via STRATA_DET_PREFILL_MAX_M)
    // 100% atomic-free & bit-exact deterministic across HC fused inject, shexp gate, and MoE down accumulation
    // (0 impact on 16.5K M=8192 chunked prefill or M<=16 decode!).
    static const int32_t det_prefill_max_m = []() {
      const char* ev = getenv("STRATA_DET_PREFILL_MAX_M");
      return (ev && ev[0]) ? atoi(ev) : 1024;
    }();

    // 1. Token embedding + broadcast to hc streams in ONE kernel! (Skipped in Half-Verify mode==2 & PHOTON Stage 2!)
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    const bool skip_emb_photon = (photon_ctx != nullptr && photon_ctx->mode == 2);
#else
    const bool skip_emb_photon = false;
#endif
    // [LANE-C][LANE-F][M9-A3][GCPU Upgrade #1]: Skip tok_embd on continuation passes & Conditional-IF stages 2/3
    if (loop_half_mode != 2 && loop_half_mode != 4 && loop_half_mode != 5 && loop_half_mode != 7 &&
        l20_split_mode != 2 && l20_split_mode != 4 && l20_split_mode != 5 &&
        lc_mode != 2 && lc_mode != 3 && !skip_emb_photon) {
      k_embed_lookup_batch<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
          tok_embd.ptr, tok_embd.qtype, H, tok_embd.row_bytes, d_step_toks, M, d_emb, d_res_hc, hc);
      if (!batch_seqs && n_vis_in_chunk > 0 && d_vis_embeds != nullptr && d_vis_tok_idx != nullptr) {
        k_scatter_vision_embeds_hc<<<dim3((H + 255) / 256, n_vis_in_chunk), 256, 0, stream>>>(
            d_vis_embeds, d_vis_tok_idx, n_vis_in_chunk, M, H, hc, d_emb, d_res_hc, nullptr);
      }
    }

    const bool prof_on = ((prefill_profile_enabled && M >= 256 && !batch_seqs) || b8_prof_force_step);
    const bool do_df2_preproj = (loop_half_mode != 2 && loop_half_mode != 3 && loop_half_mode != 4 && loop_half_mode != 5 && loop_half_mode != 6 && loop_half_mode != 7 &&
        l20_split_mode != 1 && l20_split_mode != 3 && l20_split_mode != 4 &&
        lc_mode == 0 &&
        !prof_on && can_df2_preproj(M, save_verify_bufs, batch_seqs, is_batch_prefill));  // [LANE-C][LANE-F][M9-A3][GCPU Upgrade #1]
    bool df2_preproj_launched = false;
    bool df2_ovl_launched = false;
    const bool prof_async = (prof_on && b8_prof_force_step);
    cudaEvent_t pev_a = nullptr, pev_b = nullptr;
    std::vector<cudaEvent_t> prof_evs;
    std::vector<double*>     prof_accs;
    double p_ple = 0, p_hc = 0, p_gdn_p = 0, p_gdn_r = 0, p_att_p = 0;
    double p_qsa_p = 0, p_qsa_sc = 0, p_qsa_tk = 0, p_att_f = 0;
    double p_moe_rt = 0, p_moe_gu = 0, p_moe_dn = 0, p_shexp = 0, p_comb = 0, p_lm = 0;
    int64_t prof_u_tot = 0, prof_c1 = 0, prof_c2 = 0, prof_c3 = 0, prof_c4 = 0, prof_c5_8 = 0, prof_c9p = 0;
    std::vector<int32_t> prof_layer_cap;
    if (prof_on && b8_prof_force_step && cfg.n_layers > 0 && cfg.n_experts <= 512) {
      if (d_prof_stats == nullptr || prof_stats_layers < cfg.n_layers) {
        if (d_prof_stats != nullptr) { cudaFree(d_prof_stats); d_prof_stats = nullptr; }
        const size_t prof_elems = static_cast<size_t>(cfg.n_layers) * 513u;
        CUDA_CHECK(cudaMalloc(&d_prof_stats, prof_elems * sizeof(int32_t)));
        prof_stats_layers = cfg.n_layers;
      }
      prof_layer_cap.assign(static_cast<size_t>(cfg.n_layers), 0);
    }
    if (prof_on) {
      if (prof_async) {
        prof_evs.reserve(700);
        prof_accs.reserve(700);
        cudaEvent_t e0 = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        prof_evs.push_back(e0);
      } else {
        CUDA_CHECK(cudaEventCreate(&pev_a));
        CUDA_CHECK(cudaEventCreate(&pev_b));
        CUDA_CHECK(cudaEventRecord(pev_a, stream));
      }
    }
    auto prof_mark = [&](double& acc) {
      if (!prof_on) return;
      if (prof_async) {
        cudaEvent_t ev = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev));
        CUDA_CHECK(cudaEventRecord(ev, stream));
        prof_evs.push_back(ev);
        prof_accs.push_back(&acc);
        return;
      }
      CUDA_CHECK(cudaEventRecord(pev_b, stream));
      CUDA_CHECK(cudaEventSynchronize(pev_b));
      float ms = 0.0f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, pev_a, pev_b));
      acc += static_cast<double>(ms);
      std::swap(pev_a, pev_b);
    };
    auto prof_finish_async = [&]() {
      if (!prof_async || prof_evs.empty()) return;
      CUDA_CHECK(cudaEventSynchronize(prof_evs.back()));
      for (size_t i = 0; i < prof_accs.size(); ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, prof_evs[i], prof_evs[i + 1]));
        *prof_accs[i] += static_cast<double>(ms);
      }
      for (cudaEvent_t ev : prof_evs) CUDA_CHECK(cudaEventDestroy(ev));
      prof_evs.clear();
      prof_accs.clear();
    };

    bool next_attn_xn_ready = false;
    bool next_attn_bf16_ready = false;
    bool next_attn_fp16_ready = false;
    bool next_attn_fp8_ready = false;
    bool next_attn_e4m3_xn_ready = false;
    bool next_attn_inj_ready = false;
    StrataHcFuseCombArgs pending_next_comb{};
    auto flush_pending_next_comb = [&]() {
#ifndef STRATA_HIP_AMD
      if (pending_next_comb.mode == 2) {
        launch_hc_fuse_comb_moe_fallback(pending_next_comb, H, hc, M);
        pending_next_comb.mode = 0;
      }
#endif
    };
#ifdef STRATA_HIP_AMD
    bool next_attn_i4h_ready = false;
    bool next_attn_xn_q8_ready = false;
    bool next_attn_xn_q8b32_ready = false;
    bool next_attn_i8_ready = false;
    bool next_attn_i4_ready = false;
    bool next_attn_fwht_ready = false;
    static const bool hip_xn_i4_en = []() {
      const char* ev = getenv("STRATA_HIP_XN_I4");
      return !(ev && ev[0] == '0');  // Wave 11.4: per-32-col INT4 xn (47.1 MB vs 83.9 MB, 3 WGs/CU 0B spill!)
    }();
    static const bool hip_mixed_i8_en = []() {
      const char* ev = getenv("STRATA_HIP_MIXED_I8");
      return !(ev && ev[0] == '0');  // Wave 11.4: per-128-col INT8 d_mixed (21.3 MB vs 41.9 MB BF16!)
    }();
    static const bool hip_rt_q8_ok = []() {
      const char* ev = getenv("STRATA_HIP_ROUTER_Q8");
      return !(ev && atoi(ev) == 0);
    }();
#endif
    bool res_is_bf16 = false;
    float* cur_inj = d_inject;
    float* alt_inj = d_inject_alt ? d_inject_alt : d_inject;

    struct LoopStep {
      int32_t il;
      int32_t pass;
      bool save_anchor_after;
      bool save_sprev_after;
      bool save_sfirst_after;
      bool apply_loop_cd_after;
      bool run_entry_before;
      bool run_mixer_before;
      bool force_no_fuse_next;
      bool is_final_core_pass;
      bool use_anchored_reentry = false;  // [NEW-P1-3(b)] True ONLY on contracted U-Loop spans!
    };
    static constexpr int32_t kMaxLoopSchedSteps = 256;
    LoopStep loop_sched[kMaxLoopSchedSteps]{};
    int32_t loop_n_steps = 0;
    auto push_loop_step = [&](const LoopStep& st) {
      if (loop_n_steps < kMaxLoopSchedSteps) {
        loop_sched[loop_n_steps++] = st;
      } else {
        fprintf(stderr, "[STRATA-LOOP] ERROR: loop_sched overflow (>%d steps)\n", kMaxLoopSchedSteps);
      }
    };
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
    if (photon_ctx != nullptr && photon_ctx->mode == 1) {
      // PHOTON Stage 1: Exact L0 -> L1.ple -> L1 -> L2 only; finalize FP32 d_res_hc after L2!
      const int32_t l_end = std::min<int32_t>(3, cfg.n_layers);
      for (int32_t il0 = 0; il0 < l_end; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, (il0 == l_end - 1), false});
      }
    } else if (photon_ctx != nullptr && photon_ctx->mode == 2) {
      // PHOTON Stage 2: Coarse 1/8-rate sweep L3..L39 (GDN jump-step gates + HFP5 Skip-KV + coarse QSA!)
      for (int32_t il0 = 3; il0 < cfg.n_layers; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, false});
      }
    } else
#endif
    if (loop_half_mode == 7 && cd_active) {  // [LANE-F] LoopD Cross-Depth Core-Only [cs..ce) ONCE across T stages!
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      for (int32_t il0 = cs; il0 < ce; ++il0) {
        const bool is_last_c = (il0 == ce - 1);
        const bool next_mix  = (!is_last_c && loop_pack.has_mixer(il0 + 1));
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, (is_last_c || next_mix), false});
      }
    } else if (loop_half_mode == 6 && loop_pack.loaded) {  // [LANE-F] LoopD Prelude-Only [0..cs)
      const int32_t cs = loop_pack.core_start;
      for (int32_t il0 = 0; il0 < cs; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, (il0 == cs - 1), false});
      }
    } else if (loop_half_mode == 5 && loop_pack.loaded) {
      // Ponder-on-Fork Coda-Only Mode: skip tok_embd + L0..27; run ONLY Coda [ce..n_layers) + lm_head on d_res_hc!
      const int32_t ce = loop_pack.core_end;
      for (int32_t il0 = ce; il0 < cfg.n_layers; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, false});
      }
    } else if (loop_half_mode == 4 && loop_pack.loaded && eff_loop_T >= 2) {
      // Ponder-on-Fork Core-Only Catch-Up: run ONLY Core p=1..eff_loop_T-1 [cs..ce) (16L for T=2, 32L for T=3; no Coda, no lm_head)!
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      for (int32_t p = 1; p < eff_loop_T; ++p) {
        const bool is_last_p = (p == eff_loop_T - 1);
        for (int32_t il0 = cs; il0 < ce; ++il0) {
          const bool is_first_c = (il0 == cs);
          const bool is_last_c  = (il0 == ce - 1);
          const bool next_is_mix = (!is_last_c && loop_pack.has_mixer(il0 + 1));
          const bool no_fuse = is_last_c || next_is_mix;
          push_loop_step(LoopStep{
              il0, p,
              false,
              (is_last_c && !is_last_p),
              false,
              false,  // fork-only LoopCD applied selectively on the fork row before Coda!
              is_first_c,
              loop_pack.has_mixer(il0),
              no_fuse,
              false,
          });
        }
      }
    } else if (loop_half_mode == 3 && loop_pack.loaded) {
      // Half-Verify Prefix-Only Replay: run Prelude [0..cs) + Core p=0 [cs..ce) ONLY (28L, no Coda, no lm_head)
      const int32_t ce = loop_pack.core_end;
      for (int32_t il0 = 0; il0 < ce; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, false});
      }
    } else if (loop_half_mode == 2 && loop_pack.loaded && eff_loop_T >= 2) {
      // Half-Verify Mode: skip Prelude [0..cs) + Core p=0 [cs..ce) completely (28L FREE!);
      // run ONLY Core p=1..eff_loop_T-1 [cs..ce) + Coda [ce..n_layers)!
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      for (int32_t p = 1; p < eff_loop_T; ++p) {
        const bool is_last_p = (p == eff_loop_T - 1);
        for (int32_t il0 = cs; il0 < ce; ++il0) {
          const bool is_first_c = (il0 == cs);
          const bool is_last_c  = (il0 == ce - 1);
          const bool next_is_mix = (!is_last_c && loop_pack.has_mixer(il0 + 1));
          const bool no_fuse = is_last_c || next_is_mix;
          push_loop_step(LoopStep{
              il0, p,
              false,
              (is_last_c && !is_last_p),
              false,
              (is_last_p && is_last_c),
              is_first_c,
              loop_pack.has_mixer(il0),
              no_fuse,
              false,
          });
        }
      }
      for (int32_t il0 = ce; il0 < cfg.n_layers; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, false});
      }
    } else if (lc_mode == 1 && loop_pack.loaded && eff_loop_T >= 4) {
      // [GCPU Upgrade #1] Conditional-IF Stage 1: Prelude [0..cs) + Core passes p=0..p_end (p_end = first_halt_check_pass).
      // Leaves d_s_prev = s_{p_end - 1} and d_res_hc = s_{p_end} so velocity gate & early-exit LoopCD are 100% bit-exact!
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      const int32_t p_end = std::max<int32_t>(0, std::min<int32_t>(loop_cond_stage->pass_idx, eff_loop_T - 1));
      for (int32_t il0 = 0; il0 < cs; ++il0) {
        const bool is_end = (il0 == cs - 1);
        push_loop_step(LoopStep{il0, 0, is_end, false, false, false, false, false, is_end, true});
      }
      for (int32_t p = 0; p <= p_end; ++p) {
        const bool is_p_end = (p == p_end);
        for (int32_t il0 = cs; il0 < ce; ++il0) {
          const bool is_first_c = (il0 == cs);
          const bool is_last_c  = (il0 == ce - 1);
          const bool next_is_mix = (p >= 1 && !is_last_c && loop_pack.has_mixer(il0 + 1));
          const bool no_fuse = is_last_c || next_is_mix;
          push_loop_step(LoopStep{
              il0, p,
              false,
              (is_last_c && !is_p_end),
              (eff_loop_T >= 3 && p == 0 && is_last_c),
              false,
              (p >= 1 && is_first_c),
              (p >= 1 && loop_pack.has_mixer(il0)),
              no_fuse,
              is_p_end,
          });
        }
      }
    } else if (lc_mode == 2 && loop_pack.loaded && eff_loop_T >= 4) {
      // [GCPU Upgrade #1] Conditional-IF Stage 2: Single Extra Core pass p = loop_cond_stage->pass_idx [cs..ce).
      // save_s_prev runs at entry (saving s_{p-1} ONLY when the IF branch is taken!).
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      const int32_t p  = loop_cond_stage->pass_idx;
      for (int32_t il0 = cs; il0 < ce; ++il0) {
        const bool is_first_c  = (il0 == cs);
        const bool is_last_c   = (il0 == ce - 1);
        const bool next_is_mix = (!is_last_c && loop_pack.has_mixer(il0 + 1));
        const bool no_fuse     = is_last_c || next_is_mix;
        push_loop_step(LoopStep{
            il0, p,
            false,
            false,
            false,
            false,
            is_first_c,
            loop_pack.has_mixer(il0),
            no_fuse,
            true,
        });
      }
    } else if (lc_mode == 3 && loop_pack.loaded && eff_loop_T >= 4) {
      // [GCPU Upgrade #1] Conditional-IF Stage 3: LoopCD (applied pre-loop) + Coda [ce..n_layers) + Head.
      const int32_t ce = loop_pack.core_end;
      for (int32_t il0 = ce; il0 < cfg.n_layers; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, true});
      }
    } else if (eff_loop_T <= 1) {
      const bool cap_hv = (loop_half_mode == 1 && loop_pack.loaded);
      const int32_t cs = cap_hv ? loop_pack.core_start : -1;
      const int32_t ce = cap_hv ? loop_pack.core_end : -1;
      // [LANE-C][M9-A3]: Optional mid-layer splits (0=full, 1=L0..19, 2=L20..39, 3=L0..11, 4=L12..19, 5=L12..39)
      const int32_t l12_cut = (l20_split_mode >= 3 && cfg.n_layers >= 24) ? 12 : 0;
      const int32_t l20_cut = (l20_split_mode != 0 && cfg.n_layers >= 24) ? std::min<int32_t>(20, cfg.n_layers / 2) : 0;
      const int32_t il_beg  = (l20_split_mode == 2 && l20_cut > 0) ? l20_cut
                              : ((l20_split_mode == 4 || l20_split_mode == 5) && l12_cut > 0 ? l12_cut : 0);
      const int32_t il_end  = (l20_split_mode == 3 && l12_cut > 0) ? l12_cut
                              : ((l20_split_mode == 1 || l20_split_mode == 4) && l20_cut > 0 ? l20_cut : cfg.n_layers);
      for (int32_t il0 = il_beg; il0 < il_end; ++il0) {
        const bool is_anc   = (cap_hv && il0 == cs - 1);
        const bool is_s0    = (cap_hv && il0 == ce - 1);
        const bool is_ph_l2 = (photon_teacher_exact && il0 == 2);
        const bool is_l20_e = ((l20_split_mode == 1 || l20_split_mode == 3 || l20_split_mode == 4) && il0 == il_end - 1);
        push_loop_step(LoopStep{il0, 0, is_anc, is_s0, false, false, false, false, (is_anc || is_s0 || is_ph_l2 || is_l20_e), true});
      }
    } else {
      const int32_t cs = loop_pack.core_start;
      const int32_t ce = loop_pack.core_end;
      for (int32_t il0 = 0; il0 < cs; ++il0) {
        const bool is_end = (il0 == cs - 1);
        push_loop_step(LoopStep{il0, 0, is_end, false, false, false, false, false, is_end, true});
      }
      const int32_t lp_n_state_slots = loop_pack.num_state_slots();
      // [P0-B2 + P1-1 + P1-B6] Contracted U-Loop intermediate spans are gated strictly on BOTH
      // hole-free KV/GDN banks (no unwritten [cs..span_start) holes or ep=1 desync) AND
      // manifold-aligned U-Loop activation (`STRATA_HYPERLOOP=1 && STRATA_HYPERLOOP_ULOOP=1`).
      const bool uloop_manifold_aligned = (hyperloop_cfg.enabled && hyperloop_cfg.uloop_enabled && loop_pack.loaded);
      const strata::hyperloop::ULoopSafetyCaps uloop_caps{
          /*kv_gdn_hole_free_bank=*/(lp_n_state_slots == 0),
          /*anchor_manifold_aligned=*/uloop_manifold_aligned};
      for (int32_t p = 0; p < eff_loop_T; ++p) {
        const bool is_last_p = (p == eff_loop_T - 1);
        const auto u_span = strata::hyperloop::build_uloop_span(
            p, eff_loop_T, cs, ce, hyperloop_cfg.enabled && hyperloop_cfg.uloop_enabled,
            lp_n_state_slots, uloop_caps);
        const int32_t span_beg = u_span.span_start;
        const int32_t span_end = ce;  // Hard invariant: span_end == core_end ALWAYS (preserves save_sprev/LoopCD)
        for (int32_t il0 = span_beg; il0 < span_end; ++il0) {
          const bool is_first_c = (il0 == span_beg);
          const bool is_last_c  = (il0 == span_end - 1);
          const bool next_is_mix = (p >= 1 && !is_last_c && loop_pack.has_mixer(il0 + 1));
          const bool no_fuse = is_last_c || next_is_mix;
          push_loop_step(LoopStep{
              il0, p,
              false,
              (is_last_c && !is_last_p),
              (eff_loop_T >= 3 && p == 0 && is_last_c),
              (is_last_p && is_last_c),
              (p >= 1 && is_first_c),
              (p >= 1 && loop_pack.has_mixer(il0)),
              no_fuse,
              is_last_p,
              (p >= 1 && is_first_c && u_span.contracted),
          });
        }
      }
      for (int32_t il0 = ce; il0 < cfg.n_layers; ++il0) {
        push_loop_step(LoopStep{il0, 0, false, false, false, false, false, false, false, true});
      }
    }

    struct LoopPassScope {
      Qwen38Engine* e = nullptr;
      int32_t ep = -1;
      bool is_batch = false;
      __half* saved_qsa_blk = nullptr;
      __half* saved_qsa_raw = nullptr;
      __nv_bfloat16* saved_gdn_S_bak = nullptr;
      float* saved_ver_qkv = nullptr;
      float* saved_ver_qkv_act = nullptr;
      float* saved_ver_beta = nullptr;
      float* saved_ver_alpha = nullptr;
      float* saved_b_gdn_conv = nullptr;
      __nv_bfloat16* saved_b_gdn_S = nullptr;
      float* saved_b_gdn_conv_bak = nullptr;
      __nv_bfloat16* saved_b_gdn_S_bak = nullptr;
      int32_t* saved_b_gdn_S_buf_idx = nullptr;
      float* saved_b_gdn_pend_k = nullptr;
      float* saved_b_gdn_pend_v = nullptr;
      float2* saved_b_gdn_pend_gb = nullptr;
      int32_t* saved_b_gdn_pend_cnt = nullptr;
      int32_t* saved_b_gdn_pend_bank = nullptr;
      int32_t* saved_b_gdn_pend_alt = nullptr;
      float* saved_b_ver_qkv = nullptr;
      float* saved_b_ver_qkv_act = nullptr;
      float* saved_b_ver_beta = nullptr;
      float* saved_b_ver_alpha = nullptr;
      uint8_t *saved_b_kv_k_f8 = nullptr, *saved_b_kv_v_f8 = nullptr;
      uint8_t *saved_b_kv_ksc_f4 = nullptr, *saved_b_kv_vsc_f4 = nullptr;
      float *saved_b_kv_ks_f8 = nullptr, *saved_b_kv_vs_f8 = nullptr;
      __half *saved_b_kv_k_h = nullptr, *saved_b_kv_v_h = nullptr;
      float *saved_b_kv_k = nullptr, *saved_b_kv_v = nullptr;
      __half *saved_b_qsa_blk_k = nullptr, *saved_b_qsa_raw_k = nullptr;
      uint8_t *saved_qsa_blk_l2 = nullptr, *saved_b_qsa_blk_l2 = nullptr, *saved_b_qsa_blk_f8 = nullptr;  // [LANE-D]

      LoopPassScope(Qwen38Engine* eng, int32_t extra_pass_idx, bool batch_mode)
          : e(eng), ep(extra_pass_idx), is_batch(batch_mode) {
        if (ep < 0) return;
        if (!is_batch) {
          auto& ls = e->loop_single_state[ep];
          std::swap(e->d_gdn_conv, ls.d_gdn_conv);
          std::swap(e->d_gdn_S, ls.d_gdn_S);
          std::swap(e->d_kv_k_f8, ls.d_kv_k_f8);
          std::swap(e->d_kv_v_f8, ls.d_kv_v_f8);
          std::swap(e->d_kv_ksc_f4, ls.d_kv_ksc_f4);
          std::swap(e->d_kv_vsc_f4, ls.d_kv_vsc_f4);
          std::swap(e->d_kv_ks_f8, ls.d_kv_ks_f8);
          std::swap(e->d_kv_vs_f8, ls.d_kv_vs_f8);
          std::swap(e->d_kv_k_h, ls.d_kv_k_h);
          std::swap(e->d_kv_v_h, ls.d_kv_v_h);
          std::swap(e->d_kv_k, ls.d_kv_k);
          std::swap(e->d_kv_v, ls.d_kv_v);
          saved_qsa_blk = e->d_qsa_blk_k; e->d_qsa_blk_k = ls.d_qsa_blk_k;
          saved_qsa_blk_l2 = e->d_qsa_blk_k_l2; e->d_qsa_blk_k_l2 = ls.d_qsa_blk_k_l2;  // [LANE-D]
          saved_qsa_raw = e->d_qsa_raw_k; e->d_qsa_raw_k = ls.d_qsa_raw_k;
          saved_gdn_S_bak = e->d_gdn_S_bak; e->d_gdn_S_bak = ls.d_gdn_S_bak;
          saved_ver_qkv = e->d_ver_qkv; e->d_ver_qkv = ls.d_ver_qkv;
          saved_ver_qkv_act = e->d_ver_qkv_act; e->d_ver_qkv_act = ls.d_ver_qkv_act;
          saved_ver_beta = e->d_ver_beta; e->d_ver_beta = ls.d_ver_beta;
          saved_ver_alpha = e->d_ver_alpha; e->d_ver_alpha = ls.d_ver_alpha;
        } else {
          auto& lb = e->loop_batch_state[ep];
          saved_b_gdn_conv = e->d_b_gdn_conv; e->d_b_gdn_conv = lb.d_b_gdn_conv;
          saved_b_gdn_S = e->d_b_gdn_S; e->d_b_gdn_S = lb.d_b_gdn_S;
          saved_b_gdn_conv_bak = e->d_b_gdn_conv_bak; e->d_b_gdn_conv_bak = lb.d_b_gdn_conv_bak;
          saved_b_gdn_S_bak = e->d_b_gdn_S_bak; e->d_b_gdn_S_bak = lb.d_b_gdn_S_bak;
          saved_b_gdn_S_buf_idx = e->d_b_gdn_S_buf_idx; e->d_b_gdn_S_buf_idx = nullptr;
          saved_b_gdn_pend_k = e->d_b_gdn_pend_k; e->d_b_gdn_pend_k = lb.d_b_gdn_pend_k;
          saved_b_gdn_pend_v = e->d_b_gdn_pend_v; e->d_b_gdn_pend_v = lb.d_b_gdn_pend_v;
          saved_b_gdn_pend_gb = e->d_b_gdn_pend_gb; e->d_b_gdn_pend_gb = lb.d_b_gdn_pend_gb;
          saved_b_gdn_pend_cnt = e->d_b_gdn_pend_cnt; e->d_b_gdn_pend_cnt = lb.d_b_gdn_pend_cnt;
          saved_b_gdn_pend_bank = e->d_b_gdn_pend_bank; e->d_b_gdn_pend_bank = lb.d_b_gdn_pend_bank;
          saved_b_gdn_pend_alt = e->d_b_gdn_pend_alt; e->d_b_gdn_pend_alt = lb.d_b_gdn_pend_alt;
          saved_b_ver_qkv = e->d_b_ver_qkv; e->d_b_ver_qkv = lb.d_b_ver_qkv;
          saved_b_ver_qkv_act = e->d_b_ver_qkv_act; e->d_b_ver_qkv_act = lb.d_b_ver_qkv_act;
          saved_b_ver_beta = e->d_b_ver_beta; e->d_b_ver_beta = lb.d_b_ver_beta;
          saved_b_ver_alpha = e->d_b_ver_alpha; e->d_b_ver_alpha = lb.d_b_ver_alpha;
          saved_b_kv_k_f8 = e->d_b_kv_k_f8; e->d_b_kv_k_f8 = lb.d_b_kv_k_f8;
          saved_b_kv_v_f8 = e->d_b_kv_v_f8; e->d_b_kv_v_f8 = lb.d_b_kv_v_f8;
          saved_b_kv_ksc_f4 = e->d_b_kv_ksc_f4; e->d_b_kv_ksc_f4 = lb.d_b_kv_ksc_f4;
          saved_b_kv_vsc_f4 = e->d_b_kv_vsc_f4; e->d_b_kv_vsc_f4 = lb.d_b_kv_vsc_f4;
          saved_b_kv_ks_f8 = e->d_b_kv_ks_f8; e->d_b_kv_ks_f8 = lb.d_b_kv_ks_f8;
          saved_b_kv_vs_f8 = e->d_b_kv_vs_f8; e->d_b_kv_vs_f8 = lb.d_b_kv_vs_f8;
          saved_b_kv_k_h = e->d_b_kv_k_h; e->d_b_kv_k_h = lb.d_b_kv_k_h;
          saved_b_kv_v_h = e->d_b_kv_v_h; e->d_b_kv_v_h = lb.d_b_kv_v_h;
          saved_b_kv_k = e->d_b_kv_k; e->d_b_kv_k = lb.d_b_kv_k;
          saved_b_kv_v = e->d_b_kv_v; e->d_b_kv_v = lb.d_b_kv_v;
          saved_b_qsa_blk_k = e->d_b_qsa_blk_k; e->d_b_qsa_blk_k = lb.d_b_qsa_blk_k;
          saved_b_qsa_blk_l2 = e->d_b_qsa_blk_k_l2; e->d_b_qsa_blk_k_l2 = lb.d_b_qsa_blk_k_l2;  // [LANE-D]
          saved_b_qsa_blk_f8 = e->d_b_qsa_blk_k_f8; e->d_b_qsa_blk_k_f8 = lb.d_b_qsa_blk_k_f8;  // [LANE-D]
          saved_b_qsa_raw_k = e->d_b_qsa_raw_k; e->d_b_qsa_raw_k = lb.d_b_qsa_raw_k;
        }
      }
      ~LoopPassScope() {
        if (ep < 0) return;
        if (!is_batch) {
          auto& ls = e->loop_single_state[ep];
          std::swap(e->d_gdn_conv, ls.d_gdn_conv);
          std::swap(e->d_gdn_S, ls.d_gdn_S);
          std::swap(e->d_kv_k_f8, ls.d_kv_k_f8);
          std::swap(e->d_kv_v_f8, ls.d_kv_v_f8);
          std::swap(e->d_kv_ksc_f4, ls.d_kv_ksc_f4);
          std::swap(e->d_kv_vsc_f4, ls.d_kv_vsc_f4);
          std::swap(e->d_kv_ks_f8, ls.d_kv_ks_f8);
          std::swap(e->d_kv_vs_f8, ls.d_kv_vs_f8);
          std::swap(e->d_kv_k_h, ls.d_kv_k_h);
          std::swap(e->d_kv_v_h, ls.d_kv_v_h);
          std::swap(e->d_kv_k, ls.d_kv_k);
          std::swap(e->d_kv_v, ls.d_kv_v);
          e->d_qsa_blk_k = saved_qsa_blk;
          e->d_qsa_blk_k_l2 = saved_qsa_blk_l2;  // [LANE-D]
          e->d_qsa_raw_k = saved_qsa_raw;
          e->d_gdn_S_bak = saved_gdn_S_bak;
          e->d_ver_qkv = saved_ver_qkv;
          e->d_ver_qkv_act = saved_ver_qkv_act;
          e->d_ver_beta = saved_ver_beta;
          e->d_ver_alpha = saved_ver_alpha;
        } else {
          e->d_b_gdn_conv = saved_b_gdn_conv;
          e->d_b_gdn_S = saved_b_gdn_S;
          e->d_b_gdn_conv_bak = saved_b_gdn_conv_bak;
          e->d_b_gdn_S_bak = saved_b_gdn_S_bak;
          e->d_b_gdn_S_buf_idx = saved_b_gdn_S_buf_idx;
          e->d_b_gdn_pend_k = saved_b_gdn_pend_k;
          e->d_b_gdn_pend_v = saved_b_gdn_pend_v;
          e->d_b_gdn_pend_gb = saved_b_gdn_pend_gb;
          e->d_b_gdn_pend_cnt = saved_b_gdn_pend_cnt;
          e->d_b_gdn_pend_bank = saved_b_gdn_pend_bank;
          e->d_b_gdn_pend_alt = saved_b_gdn_pend_alt;
          e->d_b_ver_qkv = saved_b_ver_qkv;
          e->d_b_ver_qkv_act = saved_b_ver_qkv_act;
          e->d_b_ver_beta = saved_b_ver_beta;
          e->d_b_ver_alpha = saved_b_ver_alpha;
          e->d_b_kv_k_f8 = saved_b_kv_k_f8;
          e->d_b_kv_v_f8 = saved_b_kv_v_f8;
          e->d_b_kv_ksc_f4 = saved_b_kv_ksc_f4;
          e->d_b_kv_vsc_f4 = saved_b_kv_vsc_f4;
          e->d_b_kv_ks_f8 = saved_b_kv_ks_f8;
          e->d_b_kv_vs_f8 = saved_b_kv_vs_f8;
          e->d_b_kv_k_h = saved_b_kv_k_h;
          e->d_b_kv_v_h = saved_b_kv_v_h;
          e->d_b_kv_k = saved_b_kv_k;
          e->d_b_kv_v = saved_b_kv_v;
          e->d_b_qsa_blk_k = saved_b_qsa_blk_k;
          e->d_b_qsa_blk_k_l2 = saved_b_qsa_blk_l2;  // [LANE-D]
          e->d_b_qsa_blk_k_f8 = saved_b_qsa_blk_f8;  // [LANE-D]
          e->d_b_qsa_raw_k = saved_b_qsa_raw_k;
        }
      }
    };

    struct LoopScaleGuard {
      LoopPackRuntime& lp;
      explicit LoopScaleGuard(LoopPackRuntime& p) : lp(p) { lp.set_active_pass_scale(0); }
      ~LoopScaleGuard() { lp.set_active_pass_scale(0); }
    } loop_scale_guard(loop_pack);

    // [GCPU Upgrade #1] Conditional-IF stage entry actions (bit-exact with eager halt path):
    //   - Stage 2 (IF body taken for pass p): save s_{p-1} -> d_s_prev ONLY when continuing!
    //   - Stage 3 (post-IF merge into Coda): apply LoopCD once on final s_p!
    if (lc_mode == 2 && loop_pack.loaded) {
      loop_pack.save_s_prev(d_res_hc, nullptr, M, stream);
    } else if (lc_mode == 3 && loop_pack.loaded) {
      loop_pack.apply_loop_cd(
          d_res_hc, nullptr, M, eff_loop_T, cfg.rms_eps,
          batch_seqs ? nullptr : d_single_loop_cd_omega,
          batch_seqs ? d_b_loop_cd_omega : nullptr,
          batch_seqs ? d_b_slot_ids : nullptr,
          batch_seqs ? r_tok_bi : nullptr,
          seqs_S, stream);
    }

    for (int32_t step_i = 0; step_i < loop_n_steps; ++step_i) {
      const LoopStep& lstep = loop_sched[step_i];
      const int il = lstep.il;
      const int32_t loop_pass = lstep.pass;
      // [Wave 16-C] PLT zero-VRAM KV/GDN slot sharing: p=1 -> ep=0, p>=2 -> ep=1 (kv_slot = min(p, 2))
      const int32_t ep = (loop_pass >= 1) ? loop_pack.resolve_state_ep(loop_pass) : -1;
      const bool shared_plt_repass = (ep >= 0 && loop_pass > (ep + 1));  // true only on p>=3 sharing ep=1 slot
      const LoopLayerLoras* cur_loras = cd_active ? nullptr : loop_pack.get_layer_loras(eff_loop_T, loop_pass, il);  // [LANE-F]
      loop_pack.set_active_pass_scale(cd_active ? 0 : loop_pass);  // [Wave 16-C] LOOM gamma_p = sqrt(2/p) for p>=3 (1.0f for p<=2)
      const bool layer_has_lora = (cur_loras != nullptr);
      const auto& L = layers[static_cast<size_t>(il)];
      const size_t st_lin  = static_cast<size_t>((ep >= 0) ? (L.state_index - loop_core_lin_first) : L.state_index);
      const size_t st_full = static_cast<size_t>((ep >= 0) ? (L.state_index - loop_core_full_first) : L.state_index);
      const int32_t pass_qsa_n_full = (ep >= 0) ? loop_n_core_full : qsa_n_full;
      const size_t gdn_conv_seq_stride = static_cast<size_t>((ep >= 0) ? loop_n_core_lin : cfg.n_linear) * gdn_conv_layer_elems;
      const size_t gdn_S_seq_stride    = static_cast<size_t>((ep >= 0) ? loop_n_core_lin : cfg.n_linear) * gdn_S_layer_elems;
      const size_t kv_seq_stride       = static_cast<size_t>((ep >= 0) ? loop_n_core_full : cfg.n_full) * kv_layer_elems;
      const size_t kv_bsc_seq_stride   = static_cast<size_t>((ep >= 0) ? loop_n_core_full : cfg.n_full) * kv_bsc_layer_elems;
      const size_t kv_sc_seq_stride    = static_cast<size_t>((ep >= 0) ? loop_n_core_full : cfg.n_full) * kv_sc_layer_elems;

      auto invalidate_next_attn_caches = [&]() {
        flush_pending_next_comb();
        next_attn_xn_ready = false;
        next_attn_bf16_ready = false;
        next_attn_fp16_ready = false;
        next_attn_fp8_ready = false;
        next_attn_e4m3_xn_ready = false;
        next_attn_inj_ready = false;
#ifdef STRATA_HIP_AMD
        next_attn_i4h_ready = false;
        next_attn_i8_ready = false;
        next_attn_i4_ready = false;
        next_attn_fwht_ready = false;
        next_attn_xn_q8_ready = false;
        next_attn_xn_q8b32_ready = false;
#endif
      };
      if (lstep.run_entry_before) {
        flush_pending_next_comb();
        static const float loop_vel_tau_env = []() {
          const char* ev = getenv("STRATA_LOOP_VEL_TAU");
          return (ev && ev[0]) ? static_cast<float>(atof(ev)) : 0.0f;
        }();
        if (loop_pass >= 2 && loop_vel_tau_env > 0.0f && M <= 256) {
          loop_pack.compute_residual_vel(M, stream);
        }
        // [P1-1 + NEW-P1-3(b)] Live U-Loop Anchored Re-Entry (arXiv:2612.41726 Eq. 5-6) ONLY on
        // genuinely contracted U-Loop spans (lstep.use_anchored_reentry == true); full uncontracted
        // core passes preserve trained loop_pack.run_workspace_entry(...)!
        if (res_is_bf16 && d_res_hc_bf16 != nullptr) {
          const int64_t n_res = static_cast<int64_t>(M) * hc_dim;
          k_bf16_to_f32_vec<<<((n_res >> 2) + 255) / 256, 256, 0, stream>>>(d_res_hc_bf16, d_res_hc, n_res);
          res_is_bf16 = false;
        }
        if (lstep.use_anchored_reentry && hyperloop_cfg.enabled && hyperloop_cfg.uloop_enabled &&
            loop_pack.d_anchor != nullptr && eff_loop_T >= 2 && loop_pass >= 1) {
          const size_t n_elems = static_cast<size_t>(M) * static_cast<size_t>(hc_dim);
          const float eta = 1.0f / static_cast<float>(eff_loop_T);
          strata::hyperloop::k_hyperloop_anchored_reentry<<<static_cast<uint32_t>((n_elems + 255u) / 256u), 256, 0, stream>>>(
              loop_pack.d_anchor, d_res_hc, n_elems, eta);
        } else {
          loop_pack.run_workspace_entry(eff_loop_T, loop_pass, M, cfg.rms_eps, d_res_hc, cublas, stream);
        }
        res_is_bf16 = false;
        invalidate_next_attn_caches();
      }
      if (lstep.run_mixer_before) {
        flush_pending_next_comb();
        loop_pack.run_cross_pass_mixer(eff_loop_T, loop_pass, il, M, cfg.rms_eps,
                                       d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, cublas, stream);
        res_is_bf16 = false;
        invalidate_next_attn_caches();
      }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
      if (cd_active) {  // [LANE-F] Per-stage NTLP v1 entry & cross-pass mixer
        flush_pending_next_comb();
        loopd_cd_pre_layer(*loop_cd_ctx, loop_pack, il, cfg.rms_eps, d_res_hc, cublas, stream);
        res_is_bf16 = false;
        invalidate_next_attn_caches();
      }
#endif
      LoopPassScope loop_pass_scope(this, ep, batch_seqs);

      // Layer-1 PLE injection
      if (L.is_ple && cfg.ple_layer_id >= 0) {
        flush_pending_next_comb();
        if (on_ple_ready) {
          on_ple_ready(on_ple_ready_ctx);
          on_ple_ready = nullptr;
        }
        const int ple_dim = cfg.ple_n_heads * cfg.ple_head_dim;
        bool ple_hop_done = false;
        if (!ple_hop_done) {
          if (M < 12 && qtype_supports_dp4a(L.ple_key.qtype)) launch_quant_q8_1(d_ple_emb, q_ple_emb, ple_dim, M);
          NVFP4Mat nv_ple_u{};
          if (use_nv_dense && L.ple_key.qtype == GGML_NVFP4) {
            launch_quant_nvfp4(d_ple_emb, nv_ple_emb, ple_dim, M);
            nv_ple_u = nv_ple_emb;
          }
          dispatch_dual_gemm_q8_1_cuda(L.ple_key, d_ple_k, L.ple_value, d_ple_v, q_ple_emb, d_ple_emb, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, nv_ple_u, eff_dense_nv_min_m);
        }
        if ((H & 3) == 0) {
          k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
              d_ple_k, L.ple_norm_key, d_ple_kn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
          k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
              d_res_hc, L.ple_norm_query, d_ple_qn, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
        } else {
          k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
              d_ple_k, L.ple_norm_key, d_ple_kn, Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
          k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
              d_res_hc, L.ple_norm_query, d_ple_qn, Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
        }
        k_ple_gate_value_batch<<<dim3(hc, M), 256, 0, stream>>>(
            d_ple_kn, d_ple_qn, d_ple_v, d_ple_gated, H, hc, cfg.is_neutr, d_tbl, d_excess, d_tail);
        float* ple_ver_p = save_verify_bufs ? (batch_seqs ? d_b_ver_ple_normc : d_ver_ple_normc) : nullptr;
        float* ple_normc_dst = ple_ver_p ? ple_ver_p : d_ple_normc;
        if ((H & 3) == 0) {
          k_grouped_rmsnorm_f4_batch<<<dim3(hc, M), 128, 0, stream>>>(
              d_ple_gated, L.ple_norm_conv, ple_normc_dst, nullptr, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
        } else {
          k_grouped_rmsnorm_q8_1_batch<<<dim3(hc, M), 512, 0, stream>>>(
              d_ple_gated, L.ple_norm_conv, ple_normc_dst, Q8_1Mat{}, hc, H, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, CH_PLE_RMS);
        }
        if (((is_batch_prefill && bp_min_len >= 64) ||
             (photon_refresh && h_bp_tok_off != nullptr && h_bp_slot_ids != nullptr)) &&
            cfg.ple_conv_kernel <= 8 &&
            (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size <= 16) {
          for (int32_t bi = 0; bi < B_seqs; ++bi) {
            const int32_t off_b = h_bp_tok_off[bi];
            const int32_t len_b = h_bp_tok_off[bi + 1] - off_b;
            const int32_t sid = h_bp_slot_ids[bi];
            float* st_b =
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
                photon_refresh ? photon.d_ple_conv_zero :
#endif
                (d_b_ple_conv + static_cast<size_t>(sid) * ple_seq_stride);
            k_ple_conv_add_prefill<<<dim3((hc_dim + 255) / 256, (len_b + 63) / 64), 256, 0, stream>>>(
                ple_normc_dst + static_cast<size_t>(off_b) * hc_dim,
                d_ple_gated + static_cast<size_t>(off_b) * hc_dim,
                L.ple_conv1d, st_b,
                d_res_hc + static_cast<size_t>(off_b) * hc_dim,
                hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, len_b,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
            if (!photon_refresh) {
              k_ple_conv_state_save<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
                  ple_normc_dst + static_cast<size_t>(off_b) * hc_dim, st_b,
                  hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, len_b);
            }
          }
        } else if (batch_seqs) {
          k_ple_conv_add_batch_seqs<<<dim3((hc_dim + 255) / 256, B_seqs), 256, 0, stream>>>(
              ple_normc_dst, d_ple_gated, L.ple_conv1d, d_b_ple_conv, ple_seq_stride, d_res_hc,
              d_b_slot_ids, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, B_seqs,
              cfg.is_neutr, d_tbl, d_excess, d_tail, seqs_S, save_verify_bufs ? d_b_ple_conv_bak : nullptr, r_tok_off, tree_alt_start, d_tree_alt_start);
        } else if (M >= 64 && tree_alt_start == 0 && cfg.ple_conv_kernel <= 8 &&
                   (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size <= 16) {
          k_ple_conv_add_prefill<<<dim3((hc_dim + 255) / 256, (M + 63) / 64), 256, 0, stream>>>(
              ple_normc_dst, d_ple_gated, L.ple_conv1d, d_ple_conv_state, d_res_hc,
              hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
          k_ple_conv_state_save<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
              ple_normc_dst, d_ple_conv_state, hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, M);
        } else {
          k_ple_conv_add_batch<<<(hc_dim + 255) / 256, 256, 0, stream>>>(
              ple_normc_dst, d_ple_gated, L.ple_conv1d, d_ple_conv_state, d_res_hc,
              hc_dim, cfg.ple_conv_kernel, cfg.ple_ngram_size, M,
              cfg.is_neutr, d_tbl, d_excess, d_tail, tree_alt_start);
        }
        next_attn_xn_ready = false;
        next_attn_bf16_ready = false;
        next_attn_fp16_ready = false;
        next_attn_fp8_ready = false;
        next_attn_e4m3_xn_ready = false;
        next_attn_inj_ready = false;
#ifdef STRATA_HIP_AMD
        next_attn_i4h_ready = false;
        next_attn_i8_ready = false;
        next_attn_fwht_ready = false;
        next_attn_xn_q8_ready = false;
        next_attn_xn_q8b32_ready = false;
#endif
        prof_mark(p_ple);
      }

      // 2. HC Attn Mix (skips grouped_rmsnorm & w_inj when fused into previous layer's moe_shexp_hc_combine!)
      const bool b_fast_q8 = (batch_seqs && M >= 4);
      const Q8_1Mat q_mix_u  = b_fast_q8 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
      const Q8_1Mat q_gdn_u  = b_fast_q8 ? Q8_1Mat{q_gdn_out.q, nullptr, q_gdn_out.ds32, q_gdn_out.cols} : q_gdn_out;
      const Q8_1Mat q_attn_u = b_fast_q8 ? Q8_1Mat{q_attn_ctx.q, nullptr, q_attn_ctx.ds32, q_attn_ctx.cols} : q_attn_ctx;
      const Q8_1Mat q_xn_u   = b_fast_q8 ? Q8_1Mat{q_xn.q, nullptr, q_xn.ds32, q_xn.cols} : q_xn;
      const bool qsa_uses_nv =
          (L.is_full && qsa_enabled && qsa_loaded && L.state_index >= 0 && L.state_index < qsa_n_full &&
           qsa_qk_proj[L.state_index].qtype == GGML_NVFP4 &&
           (qsa_qk_proj[L.state_index].cols & 63) == 0 && (qsa_qk_proj[L.state_index].row_bytes & 15) == 0);
      const bool w3_gdn_skip_mixed_f32 =
          (has_w3 && !has_trunk_nvfp4 && !L.is_full && v123_gdn_tc_enabled && M >= 256 &&
           (!batch_seqs || (is_batch_prefill && bp_min_len >= cfg.gdn_conv_kernel)) && !save_verify_bufs &&
           dk == 128 && dv == 128 && Hv * dv <= 6144 && (conv_dim % 128) == 0 && cfg.gdn_conv_kernel <= 4 &&
           d_w3_xq != nullptr && d_w3_xs != nullptr && d_fp16_x != nullptr &&
           is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) && is_w3_qtype(L.ssm_out.qtype) &&
           L.ssm_beta.qtype == GGML_FP8_MMA && L.ssm_alpha.qtype == GGML_FP8_MMA &&
           (L.ssm_qkv.rows & 31) == 0 && (L.ssm_qkv.cols & 127) == 0 &&
           (L.ssm_gate.rows & 31) == 0 && (L.ssm_gate.cols & 127) == 0 &&
           (L.ssm_out.rows & 31) == 0 && (L.ssm_out.cols & 127) == 0 &&
           strata_cuda_max_optin_smem() >= kGdnFused512SmemBytes &&
           can_use_fp8_hc(L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, M, eff_dense_nv_min_m));
      const bool w3_full_skip_mixed_f32 =
          (has_w3 && !has_trunk_nvfp4 && w3_fp4_prefill_enabled() && L.is_full && M >= 256 &&
           (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
           nv_mixed.q != nullptr && d_w3_xq != nullptr && d_w3_xs != nullptr &&
           L.attn_q.qtype == GGML_W3 && L.attn_k.qtype == GGML_W3 && L.attn_v.qtype == GGML_W3 &&
           (!qsa_enabled || !qsa_loaded || qsa_uses_nv) &&
           can_use_fp8_hc(L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, M, eff_dense_nv_min_m));
      const int32_t df2_attn_mix_slot =
          (df2.loaded && df2.enabled && df2.cfg.tap_attn_mix && lstep.is_final_core_pass &&
           il < static_cast<int>(df2.extract_slot.size()))
              ? df2.extract_slot[static_cast<size_t>(il)]
              : -1;
      const bool df2_tap_f32_env = strata_df2_tap_f32_enabled();
      // [LANE-B] Single-write d_mixed on hc_attn when all downstream GDN/Full-Attn projections read FP16 attn_mixed_h_ptr
      const bool attn_f16in_only =
          (allow_batch_f16in && !use_prefill_hc && d_hc_gate != nullptr && !layer_has_lora &&
           (!df2_tap_f32_env || df2_attn_mix_slot < 0) &&
           (!L.is_full
                ? (L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4 &&
                   (L.ssm_qkv.cols & 63) == 0 && (L.ssm_qkv.row_bytes & 15) == 0 && (L.ssm_gate.row_bytes & 15) == 0 &&
                   ((L.ssm_beta.qtype == GGML_NVFP4 && L.ssm_alpha.qtype == GGML_NVFP4 &&
                     (L.ssm_beta.row_bytes & 15) == 0 && (L.ssm_alpha.row_bytes & 15) == 0) ||
                    (L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
                     L.ssm_beta.cols == L.ssm_qkv.cols && L.ssm_alpha.cols == L.ssm_qkv.cols &&
                     L.ssm_beta.row_bytes == L.ssm_beta.cols * 2 && L.ssm_alpha.row_bytes == L.ssm_alpha.cols * 2 &&
                     (reinterpret_cast<uintptr_t>(L.ssm_beta.ptr) & 15) == 0 &&
                     (reinterpret_cast<uintptr_t>(L.ssm_alpha.ptr) & 15) == 0)))
                : (L.attn_q.qtype == GGML_NVFP4 && L.attn_k.qtype == GGML_NVFP4 && L.attn_v.qtype == GGML_NVFP4 &&
                   (L.attn_q.cols & 63) == 0 && (L.attn_q.row_bytes & 15) == 0 &&
                   (L.attn_k.row_bytes & 15) == 0 && (L.attn_v.row_bytes & 15) == 0 &&
                   (!qsa_enabled || !qsa_loaded || qsa_uses_nv))));
      const bool attn_need_mixed_f32 =
          layer_has_lora || cd_active || (df2_tap_f32_env && df2_attn_mix_slot >= 0) ||  // [LANE-F]
          (!attn_f16in_only && !w3_gdn_skip_mixed_f32 && !w3_full_skip_mixed_f32 &&
          (!use_nv_dense || (M < eff_dense_nv_min_m) ||
           (L.is_full
                ? (((qsa_enabled && qsa_loaded) && !qsa_uses_nv) || L.attn_q.qtype != GGML_NVFP4 || L.attn_k.qtype != GGML_NVFP4 || L.attn_v.qtype != GGML_NVFP4)
                : (L.ssm_qkv.qtype != GGML_NVFP4 || L.ssm_gate.qtype != GGML_NVFP4 || L.ssm_beta.qtype != GGML_NVFP4 || L.ssm_alpha.qtype != GGML_NVFP4))));
      // Wave V13.4: output BF16 d_mixed on GDN (BF16 beta/alpha) & Full-Attn (BF16 qsa_qk_proj) -> halves d_mixed write + eliminates 48x k_f32_to_bf16!
      const bool attn_gdn_f16_ok =
          (!L.is_full && v123_gdn_tc_enabled && M >= 256 && (!batch_seqs || (is_batch_prefill && bp_min_len >= cfg.gdn_conv_kernel)) && !save_verify_bufs &&
           dk == 128 && dv == 128 && Hv * dv <= 6144 && (conv_dim % 128) == 0 && cfg.gdn_conv_kernel <= 4 &&
           nv_gdn_out.q != nullptr && L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4 && L.ssm_out.qtype == GGML_NVFP4 &&
           L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16 &&
           L.ssm_beta.row_bytes == L.ssm_beta.cols * 2 && L.ssm_alpha.row_bytes == L.ssm_alpha.cols * 2);
      const bool attn_full_bf16_ok =
          (L.is_full && L.attn_q.qtype == GGML_NVFP4 && L.attn_k.qtype == GGML_NVFP4 && L.attn_v.qtype == GGML_NVFP4 &&
           qsa_enabled && qsa_loaded && L.state_index >= 0 && L.state_index < qsa_n_full &&
           qsa_qk_proj[L.state_index].qtype == GGML_BF16 &&
           qsa_qk_proj[L.state_index].row_bytes == qsa_qk_proj[L.state_index].cols * 2);
      const bool attn_want_mixed_bf16 =
          (df2_attn_mix_slot < 0 && v124_prefill_enabled && attn_need_mixed_f32 && M >= 256 &&
           (!batch_seqs || is_batch_prefill) && !save_verify_bufs && all_trunk_mixed_nvfp4 && use_nv_dense &&  // [W7-A]
           (M >= eff_dense_nv_min_m) && H <= 2560 && (H & 15) == 0 && cublas && d_fp16_w && d_fp16_x && d_hc_gate &&
           (attn_gdn_f16_ok || attn_full_bf16_ok));
      bool attn_mixed_is_bf16 = false;
      bool attn_mixed_h_ready = false;
      bool attn_mixed_e4m3_ready = false;
      bool attn_mixed_w3_e4m3_ready = false;
      float attn_mixed_nv_s2 = 0.0f;
      __half* attn_mixed_h_ptr = (allow_batch_f16in && d_hc_gate != nullptr)
          ? reinterpret_cast<__half*>(d_hc_gate) : nullptr;
#ifdef STRATA_HIP_AMD
      bool hip_attn_mixed_bf16 = false;
      bool hip_attn_mixed_i8 = false;
      bool hip_m1_attn_fwht_ready = false;
      bool hip_attn_mixed_q8b16_ready = false;
#endif
#ifdef STRATA_HIP_AMD
      if (!save_verify_bufs || M <= kMaxBatchVerM) {
        const bool can_hip_v16_bf16_mixed =
            (M >= 128 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs && all_trunk_mixed_nvfp4 &&  // [W7-A]
             L.hc_attn_down.q8_prefill_ptr != nullptr && L.hc_attn_up.q8_prefill_ptr != nullptr &&
             (!L.is_full
                  ? (L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_qkv.q8_prefill_ptr != nullptr &&
                     L.ssm_gate.qtype == GGML_NVFP4 && L.ssm_gate.q8_prefill_ptr != nullptr &&
                     L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16)
                  : (L.attn_q.qtype == GGML_NVFP4 && L.attn_q.q8_prefill_ptr != nullptr &&
                     L.attn_k.qtype == GGML_NVFP4 && L.attn_k.q8_prefill_ptr != nullptr &&
                     L.attn_v.qtype == GGML_NVFP4 && L.attn_v.q8_prefill_ptr != nullptr &&
                     (!qsa_enabled || !qsa_loaded ||
                      (L.state_index >= 0 && L.state_index < qsa_n_full &&
                       qsa_qk_proj[L.state_index].qtype == GGML_NVFP4 &&
                       qsa_qk_proj[L.state_index].q8_prefill_ptr != nullptr)))));
        const bool can_hip_bf16_mixed =
            (M >= 128 && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
             (!L.is_full
                  ? (((L.ssm_qkv.qtype == GGML_I4_H && L.ssm_gate.qtype == GGML_I4_H) ||
                      (is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype))) &&
                     L.ssm_beta.qtype == GGML_BF16 && L.ssm_alpha.qtype == GGML_BF16)
                  : (((L.attn_q.qtype == GGML_I4_H && L.attn_k.qtype == GGML_I4_H && L.attn_v.qtype == GGML_I4_H) ||
                      (is_w3_qtype(L.attn_q.qtype) && is_w3_qtype(L.attn_k.qtype) && is_w3_qtype(L.attn_v.qtype))) &&
                     (!qsa_enabled || !qsa_loaded || (L.state_index >= 0 && L.state_index < qsa_n_full && qsa_qk_proj[L.state_index].qtype == GGML_I4_H)))));
        const bool want_attn_mixed_i8 =
            (!layer_has_lora && hip_mixed_i8_en && !L.is_full && can_hip_bf16_mixed && next_attn_i4_ready && !batch_seqs &&
             ((L.ssm_qkv.qtype == GGML_I4_H && L.ssm_gate.qtype == GGML_I4_H) ||
              (w3_fp4_dense_enabled() && M >= 256 && is_w3_qtype(L.ssm_qkv.qtype) && is_w3_qtype(L.ssm_gate.qtype) && d_fp16_w != nullptr)) &&
             d_fp16_x != nullptr && L.ssm_beta.rows == 48 && L.ssm_alpha.rows == 48 &&
             L.ssm_beta.cols == H && L.ssm_alpha.cols == H &&
             L.ssm_beta.row_bytes == H * 2 && L.ssm_alpha.row_bytes == H * 2 &&
             (H & 255) == 0 && (L.ssm_qkv.rows & 255) == 0 && (L.ssm_gate.rows & 255) == 0 &&
             ((L.ssm_qkv.qtype != GGML_I4_H) || ((L.ssm_qkv.row_bytes & 15) == 0 && (L.ssm_gate.row_bytes & 15) == 0)));
        if (try_launch_rdna35_hc_mix_i4h(
                d_res_hc, L.hc_attn_norm, L.hc_attn_down_i4h, L.hc_attn_up_i4h, &L.hc_attn_inject, M,
                next_attn_xn_ready, next_attn_fp16_ready, next_attn_i4h_ready, next_attn_i8_ready, cur_inj, next_attn_inj_ready,
                can_hip_bf16_mixed ? reinterpret_cast<__nv_bfloat16*>(d_mixed) : nullptr,
                can_hip_bf16_mixed, &L.hc_attn_inject_i4h, next_attn_fwht_ready,
                ((M >= 1 && M <= 4) || M == 8) ? &hip_m1_attn_fwht_ready : nullptr,
                next_attn_i4_ready, want_attn_mixed_i8)) {
          hip_attn_mixed_bf16 = can_hip_bf16_mixed;
          hip_attn_mixed_i8 = want_attn_mixed_i8;
          if (can_hip_bf16_mixed) attn_mixed_is_bf16 = true;
        } else {
          const bool want_hip_attn_q8b16 =
              (M >= strata_hip_v18_nvfp4_min_m() && M <= strata_hip_v18_nvfp4_max_m() && M >= 1 && M <= 8 &&
               !can_hip_v16_bf16_mixed && !can_hip_bf16_mixed && all_trunk_mixed_nvfp4 && d_fp16_x != nullptr &&  // [W7-A]
               (!L.is_full ? (L.ssm_qkv.qtype == GGML_NVFP4 && L.ssm_gate.qtype == GGML_NVFP4)
                           : (L.attn_q.qtype == GGML_NVFP4)));
          launch_hc_mix_batch(d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, M,
                              next_attn_xn_ready, b_fast_q8, next_attn_bf16_ready, next_attn_fp16_ready, cur_inj, next_attn_inj_ready,
                              attn_need_mixed_f32, attn_want_mixed_bf16 || can_hip_v16_bf16_mixed, &attn_mixed_is_bf16, nullptr, nullptr, nullptr,
                              attn_mixed_h_ptr, &attn_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                              next_attn_fp8_ready, &attn_mixed_nv_s2, nullptr, false, false, nullptr, next_attn_xn_q8_ready, next_attn_xn_q8b32_ready,
                              want_hip_attn_q8b16, &hip_attn_mixed_q8b16_ready);
          if (attn_mixed_is_bf16) hip_attn_mixed_bf16 = true;
        }
      }
      else
#endif
      {
        launch_hc_mix_batch(d_res_hc, L.hc_attn_norm, L.hc_attn_down, L.hc_attn_up, &L.hc_attn_inject, M,
                            next_attn_xn_ready, b_fast_q8, next_attn_bf16_ready, next_attn_fp16_ready, cur_inj, next_attn_inj_ready,
                            attn_need_mixed_f32, attn_want_mixed_bf16, &attn_mixed_is_bf16, nullptr, nullptr, nullptr,
                            attn_mixed_h_ptr, &attn_mixed_h_ready, allow_batch_f16in, is_prefill_fast, eff_dense_nv_min_m, false,
                            next_attn_fp8_ready, &attn_mixed_nv_s2, &attn_mixed_e4m3_ready, next_attn_e4m3_xn_ready,
                            (has_w3 && M >= 64), &attn_mixed_w3_e4m3_ready,
                            false, false, false, nullptr, L.hc_attn_up_soa_ptr,
                            (pending_next_comb.mode == 2) ? &pending_next_comb : nullptr);
        pending_next_comb.mode = 0;
      }
      next_attn_xn_ready = false;
      next_attn_bf16_ready = false;
      next_attn_fp16_ready = false;
      next_attn_fp8_ready = false;
      next_attn_e4m3_xn_ready = false;
      next_attn_inj_ready = false;
#ifdef STRATA_HIP_AMD
      next_attn_i4h_ready = false;
      next_attn_i8_ready = false;
      next_attn_i4_ready = false;
      next_attn_fwht_ready = false;
      next_attn_xn_q8_ready = false;
      next_attn_xn_q8b32_ready = false;
#endif
      if (!skip_df2_taps_photon && df2_attn_mix_slot >= 0 && df2.d_feat_buf != nullptr && M <= df2.feat_cap) {
        if (!attn_need_mixed_f32 && attn_mixed_h_ready && attn_mixed_h_ptr != nullptr) {
          k_df2_tap_f16<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
              attn_mixed_h_ptr, df2.d_feat_buf, M, df2_attn_mix_slot, df2.cfg.n_extract, H);
        } else if (attn_mixed_is_bf16) {
          k_df2_tap_bf16<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
              reinterpret_cast<const __nv_bfloat16*>(d_mixed), df2.d_feat_buf, M, df2_attn_mix_slot, df2.cfg.n_extract, H);
        } else {
          k_df2_tap_f32<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
              d_mixed, df2.d_feat_buf, M, df2_attn_mix_slot, df2.cfg.n_extract, H);
        }
        if (do_df2_preproj && !df2_preproj_launched && lstep.is_final_core_pass && il == df2.max_tap_layer) {
          CUDA_CHECK(cudaEventRecord(ev_df2_tap_ready, stream));
          CUDA_CHECK(cudaStreamWaitEvent(df2_proj_stream, ev_df2_tap_ready, 0));
          if (df2.enqueue_preproject_kv(M, cfg.is_neutr, d_tbl, d_excess, d_tail, df2_proj_stream)) {
            CUDA_CHECK(cudaEventRecord(ev_df2_preproj_done, df2_proj_stream));
            df2_preproj_launched = true;
            if (df2.ovl_draft_hook != nullptr) {
              df2.ovl_draft_hook(df2.ovl_draft_ctx, M, df2_proj_stream);
              CUDA_CHECK(cudaEventRecord(ev_df2_ovl_done, df2_proj_stream));
              df2_ovl_launched = true;
            }
          }
        }
      }
      prof_mark(p_hc);

#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DENSE_HC_FWD_PRELUDE

#ifdef QWEN_FLASH_SEC_DENSE_HC_FWD_COMBINE
#ifdef STRATA_GPU
      // 8. Fused MoE weighted sum + Shared Expert gate add + HC FFN Combine (+ fused next-layer RMSNorm + w_inj!)
      const bool can_fuse_next_rms =
          (!lstep.force_no_fuse_next) &&
          (il + 1 < cfg.n_layers) && !layers[static_cast<size_t>(il + 1)].is_ple && (H & 3) == 0 && hc <= 4 &&
          !((!all_trunk_mixed_nvfp4) && M < 12 && (qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype) ||  // [W7-A]
                                             qtype_supports_dp4a(layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype)));
      bool shexp_out_is_fp16 = shexp_stream_isolated_hip ? hip_shexp_ov_f16 : false;
      if (cfg.exec_mode != 1 && !overlap_shexp && !hip_m1_fused_moe_shexp && !hip_small_fused_moe_shexp &&
          !w8_m1_fused_moe_shexp && !(b32_shexp_fused_gu && b32_shexp_fused_dn)) {  // [W8-A]
        bool shexp_hop_done = false;
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
        if (cd_active) {  // [LANE-F] Per-stage Shared Expert with NTLP v1 + Track-2 LDRA mask-only LoRAs
          const Q8_1Mat q_in = b_fast_q8 ? Q8_1Mat{q_mixed.q, nullptr, q_mixed.ds32, q_mixed.cols} : q_mixed;
          dispatch_dual_gemm_q8_1_cuda(
              L.ffn_gate_shexp, d_shexp_g, L.ffn_up_shexp, d_shexp_u,
              q_in, d_mixed, M, 1.0f, stream, cublas, d_fp16_w, d_fp16_x,
              false, nv_mix_u, eff_dense_nv_min_m, false, false);
          loopd_cd_apply_shexp_gu_loras(*loop_cd_ctx, loop_pack, il, H, cfg.shexp_inter, d_mixed, d_shexp_g, d_shexp_u, cublas, stream);
          k_swiglu_f32_batch<<<dim3((cfg.shexp_inter + 255) / 256, M), 256, 0, stream>>>(
              d_shexp_g, d_shexp_u, d_shexp_g, cfg.shexp_inter, M, cfg.is_neutr, d_tbl, d_excess, d_tail);
#if defined(__CUDACC__) && !defined(STRATA_HIP_AMD)
#endif
          if (M < 12 && qtype_supports_dp4a(L.ffn_down_shexp.qtype)) {
            launch_quant_q8_1(d_shexp_g, q_shexp_act, cfg.shexp_inter, M, stream);
          }
          dispatch_gemm_q8_1_cuda(L.ffn_down_shexp, q_shexp_act, d_shexp_g, M, d_shexp_out, 1.0f, stream, cublas, d_fp16_w, d_fp16_x, false, NVFP4Mat{}, eff_dense_nv_min_m);
          loopd_cd_apply_shexp_down_loras(*loop_cd_ctx, loop_pack, il, cfg.shexp_inter, H, d_shexp_g, d_shexp_out, cublas, stream);
          if (!ffn_shexp_gate_done) {
            k_shexp_gate_scalar<<<M, 256, 0, stream>>>(
                L.ffn_gate_inp_shexp, d_mixed, cfg.hidden, M, d_shexp_gate_s,
                cfg.is_neutr, d_tbl, d_excess, d_tail, nullptr);
          }
          shexp_hop_done = true;
        }
#endif
        if (!shexp_hop_done) {
          // Only skip x conversion when the exact quantized activation buffer is guaranteed
          // valid right before shared-expert dispatch (never assume BF16/FP16 d_fp16_x was
          // populated by the router, since fused M=2..16 Planar-P5/V17 routers read FP32
          // d_mixed directly and routed MoE kernels may overwrite d_fp16_x).
          const bool skip_sh = !hd_skip_routed_moe && ((M >= 17 && L.ffn_gate_shexp.qtype == GGML_I4_H && moe_x_i4h_ready && L.ffn_gate_shexp.cols == H) ||
                                (ffn_mixed_e4m3_ready && (L.ffn_gate_inp.qtype == GGML_FP8_MMA || is_w3_qtype(L.ffn_gate_inp.qtype) || M < 12) && is_w3_qtype(L.ffn_gate_shexp.qtype)));
#ifdef STRATA_HIP_AMD
          const bool want_sh_f16 = (can_fuse_next_rms && use_prefill_hc && (!batch_seqs || is_batch_prefill) && !save_verify_bufs);
#else
          const bool want_sh_f16 = (v124_prefill_enabled && can_fuse_next_rms && use_prefill_hc && (!batch_seqs || is_batch_prefill));
#endif
          shexp_out_is_fp16 = launch_shexp_batch(L, M, nullptr, skip_sh, b_fast_q8, ffn_mixed_is_bf16, want_sh_f16, ffn_shexp_gate_done,
                                                 shexp_stream_isolated_f16 ? ffn_mixed_h_ptr : nullptr, eff_dense_nv_min_m, ffn_mixed_nv_s2, nullptr,
                                                 ffn_mixed_w3_e4m3_ready ? d_w3_xq : nullptr,
                                                 ffn_mixed_w3_e4m3_ready ? d_w3_xs : nullptr,
                                                 nullptr, cur_loras, shexp_group_stage1_ready);
        }
        prof_mark(p_shexp);
      }
      if (!shexp_joined && shexp_forked && overlap_shexp &&
          ((shexp_late_join && (shexp_stream_isolated_f16 || w8_shexp_stream_iso_nv)) ||
           (shexp_stream_isolated_hip && hip_overlap_shexp_mode >= 2) ||
           m1_shexp_late)) {  // [W8-A]
        CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
        shexp_joined = true;
        prof_mark(p_shexp);
      } else if (!shexp_joined && shexp_forked) {
        // Defense-in-depth: never leave a forked copy_stream unjoined inside CUDA Graph capture.
        CAP_CHECK(cudaStreamWaitEvent(stream, ev_sh_cur, 0));
        shexp_joined = true;
        prof_mark(p_shexp);
      }
#ifdef STRATA_GPU
      if (hd_skip_routed_moe) {
        strata::hyperdrive::dispatch_hd_shexp_skip_post(
            d_shexp_gate_s, M, hd_sparsity.moe_skip_scale, d_hd_sparsity_tel, stream);
      }
#endif
#ifdef STRATA_HIP_AMD
      const bool hip_use_320_moe_comb =
          (!moe_fused_acc && can_fuse_next_rms && M >= 128 && H == 2560 && hc == 4 && K_exp <= 16 &&
           (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 &&  // [W7-A]
           cublas && d_fp16_w && d_fp16_x && d_hc_gate && (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
           layers[static_cast<size_t>(il + 1)].hc_attn_down_i4h.ptr != nullptr &&
           layers[static_cast<size_t>(il + 1)].hc_attn_up_i4h.ptr != nullptr &&
           (layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_BF16 ||
            layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_F32));
      const bool hip_use_v16_q8_moe_comb =
          (!hip_use_320_moe_comb && !moe_fused_acc && can_fuse_next_rms && M >= 128 && (H == 2560 || H == 2048) && hc == 4 && K_exp <= 16 &&
           (use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 &&  // [W7-A]
           cublas && d_fp16_w && d_fp16_x && d_hc_gate && d_inject_alt != nullptr &&
           (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
           layers[static_cast<size_t>(il + 1)].hc_attn_down.q8_prefill_ptr != nullptr &&
           layers[static_cast<size_t>(il + 1)].hc_attn_up.q8_prefill_ptr != nullptr &&
           layers[static_cast<size_t>(il + 1)].hc_attn_down.q8_prefill_i4h_blk == 0 &&
           layers[static_cast<size_t>(il + 1)].hc_attn_up.q8_prefill_i4h_blk == 0 &&
           layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype == GGML_Q8_P &&
           layers[static_cast<size_t>(il + 1)].hc_attn_up.qtype == GGML_Q8_P &&
           layers[static_cast<size_t>(il + 1)].hc_attn_inject.qtype == GGML_BF16);
#else
      const bool hip_use_320_moe_comb = false;
      const bool hip_use_v16_q8_moe_comb = false;
#endif
      static const bool use_wide_hc_comb_m = strata_wide_hc_combine_enabled();
#ifndef STRATA_HIP_AMD
      static const bool use_fused_comb = strata_fused_combine_enabled();
      const bool next_is_fp8_hc_m8 =
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
          (can_fuse_next_rms &&
           layers[static_cast<size_t>(il + 1)].hc_attn_down.qtype == GGML_FP8_MMA &&
           layers[static_cast<size_t>(il + 1)].hc_attn_up.qtype == GGML_FP8_HC_UP);
#else
          false;
#endif
      const bool can_fused_comb_m1_8 =
          (use_fused_comb && !hd_skip_routed_moe && !hip_use_320_moe_comb && !hip_use_v16_q8_moe_comb &&
           can_fuse_next_rms && M >= 1 && M <= 16 && hc >= 1 && hc <= 4 &&
           (H & 3) == 0 && (M == 1 ? ((H >> 2) >= 32) : ((H >> 2) >= 8)) && K_exp <= 16 && !next_is_fp8_hc_m8 &&
           (d_moe_down_tmp == nullptr || (reinterpret_cast<uintptr_t>(d_moe_down_tmp) & 15u) == 0u) &&
           (reinterpret_cast<uintptr_t>(d_shexp_out) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(d_xn) & 15u) == 0u &&
           d_coop_cnt != nullptr && d_hc_comb_sq != nullptr && d_shexp_gate_s != nullptr &&
           (d_shexp_out != nullptr) &&
           ((res_is_bf16 && d_res_hc_bf16 != nullptr && (reinterpret_cast<uintptr_t>(d_res_hc_bf16) & 7u) == 0u) ||
            (!res_is_bf16 && d_res_hc != nullptr && (reinterpret_cast<uintptr_t>(d_res_hc) & 15u) == 0u)));
      const bool skip_pre_reduce_for_wide_hc =
          (can_fused_comb_m1_8 ||
           (use_wide_hc_comb_m && M >= 2 && M <= 8 && hc >= 1 && hc <= 4 &&
            (H & 3) == 0 && (H >> 2) <= 640 && K_exp <= 16 &&
            !next_is_fp8_hc_m8 && d_coop_cnt != nullptr && d_hc_comb_sq != nullptr));
#else
      const bool can_fused_comb_m1_8 = false;
      const bool skip_pre_reduce_for_wide_hc = false;
#endif
      bool next_fp8_only = false;
      bool next_fp16_only = false;
      __nv_bfloat16* bf16_next = nullptr;
      bool fuse_next_inj = false;
      bool want_next_e4m3_xn = false;
      if (can_fuse_next_rms) {
        const auto& Lnext = layers[static_cast<size_t>(il + 1)];
        next_fp8_only =
            (use_prefill_hc && all_trunk_mixed_nvfp4 && cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc <= 4 &&  // [W7-A]
             (!batch_seqs || is_batch_prefill) && !save_verify_bufs &&
             can_use_fp8_hc(Lnext.hc_attn_down, Lnext.hc_attn_up, &Lnext.hc_attn_inject, M, eff_dense_nv_min_m));
        next_fp16_only =
            next_fp8_only ||
            ((use_prefill_hc || (allow_batch_f16in && !v125_hc_s8_mma)) && all_trunk_mixed_nvfp4 && cublas && d_fp16_w && d_fp16_x && d_hc_gate && hc <= 4 &&  // [W7-A]
             Lnext.hc_attn_down.qtype == GGML_Q8_P && Lnext.hc_attn_up.qtype == GGML_Q8_P &&
             (Lnext.hc_attn_down.cols % 32 == 0) && (Lnext.hc_attn_up.cols % 32 == 0) &&
             (Lnext.hc_attn_inject.qtype == GGML_BF16 || Lnext.hc_attn_inject.qtype == GGML_F32));
        // [LANE-B] Avoid dual FP32+BF16 d_xn write when next layer's hc_attn runs v127_small_hc_bf16 directly from FP32 d_xn
        const bool next_will_v127_bf16 =
#ifndef STRATA_HIP_AMD
            (!(getenv("STRATA_NO_FUSED_BF16_HC") && atoi(getenv("STRATA_NO_FUSED_BF16_HC")) != 0) &&
             !next_fp16_only && !use_prefill_hc && allow_batch_f16in &&
             all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && M >= (strata_no_f16in_m23() ? 4 : 2) && M <= 128 &&  // [W7-A]
             Lnext.hc_attn_down.qtype == GGML_BF16 && Lnext.hc_attn_up.qtype == GGML_BF16 &&
             Lnext.hc_attn_down.row_bytes == Lnext.hc_attn_down.cols * 2 && Lnext.hc_attn_up.row_bytes == Lnext.hc_attn_up.cols * 2 &&
             (Lnext.hc_attn_down.cols % 128 == 0) && (Lnext.hc_attn_up.cols % 64 == 0) &&
             (H & 15) == 0 && hc <= 4 &&
             (Lnext.hc_attn_inject.qtype == GGML_BF16 || Lnext.hc_attn_inject.qtype == GGML_F32) &&
             d_hc_gate != nullptr && d_fp16_x != nullptr);
#else
            false;
#endif
        bf16_next = (!next_fp16_only && !next_will_v127_bf16 && (M >= 12 || (allow_batch_f16in && M >= (strata_no_f16in_m23() ? 4 : 2) && all_trunk_mixed_nvfp4 && !v125_hc_s8_mma && d_hc_gate != nullptr)) && cublas && d_fp16_w && d_fp16_x && Lnext.hc_attn_down.qtype == GGML_BF16)  // [W7-A]
            ? reinterpret_cast<__nv_bfloat16*>(d_fp16_x) : nullptr;
        fuse_next_inj = ((M >= 256) && M > det_prefill_max_m && v123_hc_fused_inj_enabled && next_fp16_only &&
                         Lnext.hc_attn_inject.qtype == GGML_BF16 && d_inject_alt != nullptr);
        want_next_e4m3_xn =
#if (defined(STRATA_HAS_BLACKWELL_FP4) && (STRATA_HAS_BLACKWELL_FP4 != 0))
            (Lnext.hc_attn_down.qtype == GGML_FP8_MMA && Lnext.hc_attn_up.qtype == GGML_FP8_HC_UP &&
             !next_fp8_only && !next_fp16_only && M <= 32 && hc == 4 && d_hc_gate != nullptr && (H & 31) == 0);
#else
            false;
#endif
      }
#ifndef STRATA_HIP_AMD
      // V15.6: Shared guard for skipping k_moe_weighted_reduce_f4 and deferring FUSE_COMB=2 Phase 0.
      const bool next_comb_blocked_after =
          !can_fuse_next_rms ||
#if defined(STRATA_GPU)
          (il == 2 && photon_teacher_exact && photon_ctx != nullptr && photon_ctx->teacher_hook != nullptr) ||
#endif
          (!skip_df2_taps_photon && df2.loaded && df2.enabled && !df2.cfg.tap_attn_mix && lstep.is_final_core_pass &&
           il < static_cast<int>(df2.extract_slot.size()) && df2.extract_slot[static_cast<size_t>(il)] >= 0 &&
           df2.d_feat_buf != nullptr && M <= df2.feat_cap) ||
          lstep.save_anchor_after || lstep.save_sprev_after || lstep.save_sfirst_after || lstep.apply_loop_cd_after ||
          (lc_mode == 0 && loop_pack.loaded && !cd_active && loop_half_mode == 0 &&
           eff_loop_T > 3 && loop_pass >= 2 && loop_pass < eff_loop_T - 1 &&
           il == loop_pack.core_end - 1 && loop_pack.adaptive_halt_active(eff_loop_T)) ||
          (cd_active && il == loop_pack.core_end - 1) ||
          (lc_mode == 1 || lc_mode == 2) ||
          (l20_split_mode == 1 || l20_split_mode == 3 || l20_split_mode == 4) ||
          !(step_i + 1 < loop_n_steps && loop_sched[step_i + 1].il == il + 1 &&
            !loop_sched[step_i + 1].run_entry_before && !loop_sched[step_i + 1].run_mixer_before && !cd_active);
      auto can_defer_next_comb_mode2 =
          [&](int32_t m_min, const float* moe_in, const float* moe_w, int32_t moe_k,
              bool acc_is_bf16, bool down_is_f16) -> bool {
        if (next_comb_blocked_after || !strata_hc_fuse_comb_enabled() || hd_skip_routed_moe) return false;
        const bool moe_comb_red_ok =
            (moe_k == 1) ||
            (strata_hc_fuse_moe_red_enabled() && moe_k > 1 && moe_k <= 32 && moe_w != nullptr);
        const bool m1_v17_fc2 =
            (M == 1 && strata_hc_v17_m1_enabled() && strata_hc_v17_fuse_comb_enabled() &&
             !use_nv_dense && !cd_force_f32);
        if (!moe_comb_red_ok || moe_in == nullptr || acc_is_bf16 || down_is_f16 ||
            d_shexp_out == nullptr || d_shexp_gate_s == nullptr ||
            fuse_next_inj || want_next_e4m3_xn || res_is_bf16 ||
            (!next_fp16_only && !m1_v17_fc2) || next_fp8_only || bf16_next != nullptr ||
            use_prefill_hc || (!allow_batch_f16in && !m1_v17_fc2) || v125_hc_s8_mma || !all_trunk_mixed_nvfp4 ||
            H != 2048 || hc != 4 || M < m_min || M > 16 || strata_qwen_effective_num_sms() < 80 ||
            cublas == nullptr || d_fp16_w == nullptr || d_fp16_x == nullptr || d_hc_gate == nullptr ||
            d_hc_down_tmp == nullptr || d_hc_down_cnt == nullptr ||
            d_res_hc == nullptr || cur_inj == nullptr || d_xn == nullptr ||
            !(strata_hc_v17_fuse_comb_m_ok(M, /*mode=*/2) || strata_hc_fuse_comb_can_launch(M, /*mode=*/2))) {
          return false;
        }
        const auto& Ln = layers[static_cast<size_t>(il + 1)];
        const bool v17_next_ok =
            strata_hc_v17_fuse_comb_enabled() &&
            strata_hc_v17_fuse_comb_m_ok(M, /*mode=*/2) &&
            Ln.hc_attn_down_mma_ptr != nullptr && Ln.hc_attn_up_mma_ptr != nullptr &&
            ((reinterpret_cast<uintptr_t>(Ln.hc_attn_down_mma_ptr) |
              reinterpret_cast<uintptr_t>(Ln.hc_attn_up_mma_ptr)) & 31u) == 0u &&
            Ln.hc_attn_inject.qtype == GGML_BF16 && Ln.hc_attn_inject.rows <= 4 &&
            strata_hc_v17_fuse_comb_occ_ok(M, /*has_inj=*/true, strata_hc_down_splitk_pdl_enabled(), /*mode=*/2, stream);
        const bool v16_next_ok =
            !m1_v17_fc2 &&
            strata_hc_v16_fuse_comb_enabled() &&
            strata_hc_fuse_comb_can_launch(M, /*mode=*/2) &&
            Ln.hc_attn_up_soa_ptr != nullptr &&
            (Ln.hc_attn_inject.qtype == GGML_BF16 || Ln.hc_attn_inject.qtype == GGML_F32) &&
            Ln.hc_attn_inject.rows <= 8;
        return (v17_next_ok || v16_next_ok) && Ln.hc_attn_norm != nullptr &&
               Ln.hc_attn_down.qtype == GGML_Q8_P && Ln.hc_attn_up.qtype == GGML_Q8_P &&
               Ln.hc_attn_down.cols == 8192 && Ln.hc_attn_down.row_bytes == 8704 && Ln.hc_attn_down.rows == 256 &&
               Ln.hc_attn_up.cols == 256 && Ln.hc_attn_up.row_bytes == 272 &&
               ((reinterpret_cast<uintptr_t>(d_res_hc) | reinterpret_cast<uintptr_t>(moe_in) |
                 reinterpret_cast<uintptr_t>(d_shexp_out) | reinterpret_cast<uintptr_t>(cur_inj) |
                 reinterpret_cast<uintptr_t>(Ln.hc_attn_norm) | reinterpret_cast<uintptr_t>(d_xn)) & 15u) == 0u;
      };
      const bool skip_moe_red_for_fuse_comb =
          (!hip_use_320_moe_comb && !hip_use_v16_q8_moe_comb && !moe_fused_acc &&
           K_exp > 1 && K_exp <= 32 &&
           can_defer_next_comb_mode2(/*m_min=*/8, d_moe_down_tmp, d_sel_weights, K_exp,
                                     moe_fused_bf16, hip_moe_down_f16));
#else
      const bool skip_moe_red_for_fuse_comb = false;
#endif
      if (!hd_skip_routed_moe && !hip_use_320_moe_comb && !hip_use_v16_q8_moe_comb && !moe_fused_acc &&
          can_fuse_next_rms && M >= 8 && (H & 3) == 0 && d_block_out != nullptr &&
          !skip_pre_reduce_for_wide_hc && !skip_moe_red_for_fuse_comb) {
#ifdef STRATA_HIP_AMD
        k_moe_weighted_reduce_f4<<<dim3(((H >> 2) + 127) / 128, M), 128, 0, stream>>>(
            d_moe_down_tmp, d_sel_weights, d_block_out, K_exp, H, M, hip_moe_down_f16);
#else
        const bool red_pdl = strata_pdl_comb_enabled() &&
                             ((M <= 16 && strata_hc_down_splitk_pdl_enabled()) || !strata_no_pdl());
        strata_launch_pdl_direct(red_pdl,
            k_moe_weighted_reduce_f4<true>, dim3(((H >> 2) + 127) / 128, M), dim3(128), 0, stream,
            d_moe_down_tmp, d_sel_weights, d_block_out, K_exp, H, M, hip_moe_down_f16);
#endif
        moe_fused_acc = true;
      }
      const float* moe_comb_in  = hd_skip_routed_moe ? nullptr : (moe_fused_acc ? d_block_out : d_moe_down_tmp);
      const float* moe_comb_w   = hd_skip_routed_moe ? nullptr : (moe_fused_acc ? nullptr     : d_sel_weights);
      const int32_t moe_comb_k  = hd_skip_routed_moe ? 0       : (moe_fused_acc ? 1           : K_exp);
      const bool moe_acc_is_bf16 = (!hd_skip_routed_moe && moe_fused_bf16 && can_fuse_next_rms);
      const bool comb_down_is_f16 = (!hd_skip_routed_moe && !moe_fused_acc && hip_moe_down_f16);
      if (can_fuse_next_rms) {
        const auto& Lnext = layers[static_cast<size_t>(il + 1)];
#ifdef STRATA_HIP_AMD
        const bool hip_use_m1_moe_fwht =
            (!hip_use_320_moe_comb && !moe_acc_is_bf16 && !res_is_bf16 && !shexp_out_is_fp16 && !comb_down_is_f16 &&
             !next_fp16_only && !next_fp8_only && M >= 1 && M <= 15 && H == 2560 && hc == 4 && K_exp <= 16 &&
             d_fp16_x != nullptr && Lnext.hc_attn_down_i4h.ptr != nullptr && Lnext.hc_attn_up_i4h.ptr != nullptr);
        if (hip_use_m1_moe_fwht) {
          k_rdna35_hc_combine_rmsnorm_fwht_m1<<<dim3(hc, M), 320, 0, stream>>>(
              d_res_hc, moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj,
              Lnext.hc_attn_norm, d_xn, d_fp16_x, moe_comb_k, cfg.rms_eps,
              cfg.is_neutr, d_tbl, d_excess, d_tail);
          next_attn_xn_ready = true;
          next_attn_bf16_ready = false;
          next_attn_fp8_ready = false;
          next_attn_fp16_ready = false;
          next_attn_i4h_ready = false;
          next_attn_i8_ready = false;
          next_attn_i4_ready = false;
          next_attn_fwht_ready = true;
        } else if (hip_use_320_moe_comb && next_fp16_only && !next_fp8_only) {
          const bool next_attn_will_bf16_only =
              (!Lnext.is_full
                   ? (((Lnext.ssm_qkv.qtype == GGML_I4_H && Lnext.ssm_gate.qtype == GGML_I4_H) ||
                       (is_w3_qtype(Lnext.ssm_qkv.qtype) && is_w3_qtype(Lnext.ssm_gate.qtype))) &&
                      Lnext.ssm_beta.qtype == GGML_BF16 && Lnext.ssm_alpha.qtype == GGML_BF16)
                   : (((Lnext.attn_q.qtype == GGML_I4_H && Lnext.attn_k.qtype == GGML_I4_H && Lnext.attn_v.qtype == GGML_I4_H) ||
                       (is_w3_qtype(Lnext.attn_q.qtype) && is_w3_qtype(Lnext.attn_k.qtype) && is_w3_qtype(Lnext.attn_v.qtype))) &&
                      (!qsa_enabled || !qsa_loaded || (Lnext.state_index >= 0 && Lnext.state_index < qsa_n_full && qsa_qk_proj[Lnext.state_index].qtype == GGML_I4_H))));
          uint8_t* xn_base = reinterpret_cast<uint8_t*>(d_xn);
          if (hip_xn_i4_en && next_attn_will_bf16_only && cfg.is_neutr && d_tbl.flat_l1 != nullptr && res_is_bf16 && d_res_hc_bf16 != nullptr) {
            const size_t xn_i4_s_off = (static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            const size_t xn_q_off = (xn_i4_s_off + static_cast<size_t>(M) * (hc_dim >> 5) * 2u + 255u) & ~size_t(255u);
            const size_t xn_s_off = (xn_q_off + static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            int8_t*   xn_i4   = reinterpret_cast<int8_t*>(xn_base);
            _Float16* xn_i4_s = reinterpret_cast<_Float16*>(xn_base + xn_i4_s_off);
            uint32_t* xn_q    = reinterpret_cast<uint32_t*>(xn_base + xn_q_off);
            _Float16* xn_s    = reinterpret_cast<_Float16*>(xn_base + xn_s_off);
            k_rdna35_moe_shexp_hc_combine_rmsnorm_i4h_320<true><<<M, 320, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out,
                shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                d_shexp_gate_s, cur_inj, d_res_hc, d_res_hc_bf16,
                Lnext.hc_attn_norm, nullptr, xn_q, xn_s,
                (fuse_next_inj && Lnext.hc_attn_inject_i4h.ptr == nullptr) ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : nullptr,
                (fuse_next_inj && Lnext.hc_attn_inject_i4h.ptr == nullptr) ? alt_inj : nullptr,
                moe_comb_k, comb_down_is_f16, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, xn_i4, xn_i4_s,
                (!moe_fused_acc && hip_moe_down_i8_s != nullptr) ? reinterpret_cast<const _Float16*>(hip_moe_down_i8_s) : nullptr,
                (!moe_fused_acc && hip_moe_down_i4));
            next_attn_i4_ready = true;
            next_attn_i8_ready = false;
          } else {
            const size_t xn_i8_s_off = (static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u);
            const size_t xn_q_off = (xn_i8_s_off + static_cast<size_t>(M) * hc * 2u + 255u) & ~size_t(255u);
            const size_t xn_s_off = (xn_q_off + static_cast<size_t>(M) * (hc_dim >> 1) + 255u) & ~size_t(255u);
            int8_t*   xn_i8   = reinterpret_cast<int8_t*>(xn_base);
            _Float16* xn_i8_s = reinterpret_cast<_Float16*>(xn_base + xn_i8_s_off);
            uint32_t* xn_q    = reinterpret_cast<uint32_t*>(xn_base + xn_q_off);
            _Float16* xn_s    = reinterpret_cast<_Float16*>(xn_base + xn_s_off);
            k_rdna35_moe_shexp_hc_combine_rmsnorm_i4h_320<false><<<M, 320, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out,
                shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                d_shexp_gate_s, cur_inj, d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                Lnext.hc_attn_norm, nullptr, xn_q, xn_s,
                (fuse_next_inj && Lnext.hc_attn_inject_i4h.ptr == nullptr) ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : nullptr,
                (fuse_next_inj && Lnext.hc_attn_inject_i4h.ptr == nullptr) ? alt_inj : nullptr,
                moe_comb_k, comb_down_is_f16, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail, xn_i8, xn_i8_s,
                (!moe_fused_acc && hip_moe_down_i8_s != nullptr) ? reinterpret_cast<const _Float16*>(hip_moe_down_i8_s) : nullptr,
                (!moe_fused_acc && hip_moe_down_i4));
            next_attn_i4_ready = false;
            next_attn_i8_ready = true;
          }
          if (fuse_next_inj && Lnext.hc_attn_inject_i4h.ptr == nullptr) {
            std::swap(cur_inj, alt_inj);
            next_attn_inj_ready = true;
          }
          next_attn_xn_ready = true;
          next_attn_bf16_ready = false;
          next_attn_fp8_ready = false;
          next_attn_fp16_ready = false;
          next_attn_i4h_ready = true;
          next_attn_xn_q8_ready = false;
          next_attn_xn_q8b32_ready = false;
        } else if (hip_use_v16_q8_moe_comb && next_fp16_only && !next_fp8_only) {
          const size_t xnq_b = (static_cast<size_t>(M) * static_cast<size_t>(q8_blk_x_row_b(hc_dim)) + 255u) & ~size_t(255u);
          int8_t*   xn_q = reinterpret_cast<int8_t*>(d_xn);
          _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_xn) + xnq_b);
          if (H == 2048) {
            k_rdna35_moe_shexp_hc_combine_rmsnorm_q8_320<2048><<<M, 256, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out,
                shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                d_shexp_gate_s, cur_inj, d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                Lnext.hc_attn_norm, xn_q, xn_s,
                reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr), alt_inj,
                moe_comb_k, comb_down_is_f16, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                (!moe_fused_acc && hip_moe_down_i8_s != nullptr) ? reinterpret_cast<const _Float16*>(hip_moe_down_i8_s) : nullptr);
          } else {
            k_rdna35_moe_shexp_hc_combine_rmsnorm_q8_320<2560><<<M, 320, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out,
                shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                d_shexp_gate_s, cur_inj, d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
                Lnext.hc_attn_norm, xn_q, xn_s,
                reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr), alt_inj,
                moe_comb_k, comb_down_is_f16, cfg.rms_eps, cfg.is_neutr, d_tbl, d_excess, d_tail,
                (!moe_fused_acc && hip_moe_down_i8_s != nullptr) ? reinterpret_cast<const _Float16*>(hip_moe_down_i8_s) : nullptr);
          }
          std::swap(cur_inj, alt_inj);
          next_attn_inj_ready = true;
          next_attn_xn_ready = true;
          next_attn_bf16_ready = false;
          next_attn_fp8_ready = false;
          next_attn_fp16_ready = false;
          next_attn_i4h_ready = false;
          next_attn_i8_ready = false;
          next_attn_i4_ready = false;
          next_attn_xn_q8_ready = true;
          next_attn_xn_q8b32_ready = false;
        } else if (M >= 1 && M <= 8 && (H == 2560 || H == 2048) && hc == 4 &&
                   !(getenv("STRATA_HIP_V18_COMBINE") && atoi(getenv("STRATA_HIP_V18_COMBINE")) == 0) &&
                   !(getenv("STRATA_HIP_V18_HC_Q8P") && atoi(getenv("STRATA_HIP_V18_HC_Q8P")) == 0) &&
                   !(getenv("STRATA_HIP_NO_Q8P_HC") && atoi(getenv("STRATA_HIP_NO_Q8P_HC")) != 0) &&
                   !next_fp16_only && !next_fp8_only && bf16_next == nullptr && !fuse_next_inj &&
                   !res_is_bf16 && !moe_acc_is_bf16 && !shexp_out_is_fp16 && !comb_down_is_f16 &&
                   d_fp16_x != nullptr && !Lnext.is_ple &&
                   Lnext.hc_attn_down.qtype == GGML_Q8_P && Lnext.hc_attn_up.qtype == GGML_Q8_P) {
          const size_t xnq_b = (static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u);
          int8_t*   xn_q = reinterpret_cast<int8_t*>(d_fp16_x);
          _Float16* xn_s = reinterpret_cast<_Float16*>(reinterpret_cast<uint8_t*>(d_fp16_x) + xnq_b);
          if (H == 2048) {
            k_rdna35_moe_shexp_hc_combine_rmsnorm_v18<2048><<<M, 256, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                Lnext.hc_attn_norm, d_xn, xn_q, xn_s, moe_comb_k, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          } else {
            k_rdna35_moe_shexp_hc_combine_rmsnorm_v18<2560><<<M, 320, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                Lnext.hc_attn_norm, d_xn, xn_q, xn_s, moe_comb_k, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail);
          }
          next_attn_xn_ready = true;
          next_attn_bf16_ready = false;
          next_attn_fp8_ready = false;
          next_attn_fp16_ready = false;
          next_attn_i4h_ready = false;
          next_attn_i8_ready = false;
          next_attn_i4_ready = false;
          next_attn_xn_q8_ready = false;
          next_attn_xn_q8b32_ready = true;
        } else
#endif
        {
          if (fuse_next_inj) {
            CUDA_CHECK(cudaMemsetAsync(alt_inj, 0, static_cast<size_t>(M) * hc * sizeof(float), stream));
          }
          uint8_t* next_e4m3_q = want_next_e4m3_xn ? reinterpret_cast<uint8_t*>(d_hc_gate) : nullptr;
          float*   next_e4m3_s = want_next_e4m3_xn
              ? reinterpret_cast<float*>(next_e4m3_q + ((static_cast<size_t>(M) * hc_dim + 255u) & ~size_t(255u))) : nullptr;
#ifndef STRATA_HIP_AMD
          const int32_t m_min_fc2 = strata_hc_v17_fuse_comb_enabled()
              ? (strata_hc_v17_m1_enabled() ? 1 : (strata_no_f16in_m23() ? 4 : 2))
              : 5;
          const bool can_defer_next_comb =
              can_defer_next_comb_mode2(m_min_fc2, moe_comb_in, moe_comb_w, moe_comb_k,
                                        moe_acc_is_bf16, comb_down_is_f16);
          if (can_defer_next_comb) {
            pending_next_comb.mode = 2;
            pending_next_comb.res_hc = d_res_hc;
            pending_next_comb.block_out = moe_comb_in;
            pending_next_comb.block_out_is_fp16 = false;
            pending_next_comb.moe_w = (moe_comb_k == 1) ? moe_comb_w : nullptr;
            pending_next_comb.shexp_out = d_shexp_out;
            pending_next_comb.shexp_out_is_fp16 = shexp_out_is_fp16;
            pending_next_comb.shexp_gate_s = d_shexp_gate_s;
            pending_next_comb.inject = cur_inj;
            pending_next_comb.next_gamma = Lnext.hc_attn_norm;
            pending_next_comb.y_xn_h = reinterpret_cast<__half*>(d_xn);
            pending_next_comb.eps = cfg.rms_eps;
            pending_next_comb.moe_down_tmp = (moe_comb_k > 1) ? moe_comb_in : nullptr;
            pending_next_comb.moe_sel_w = (moe_comb_k > 1) ? moe_comb_w : nullptr;
            pending_next_comb.moe_k = moe_comb_k;
            pending_next_comb.moe_inter_h = H;
          } else if (can_fused_comb_m1_8 && !fuse_next_inj && !want_next_e4m3_xn && moe_comb_in != nullptr) {
            // V6-Flash/V15: 1-kernel wide vectorized float4 fused MoE weighted-reduce + Shexp + HC combine + RMSNorm.
            // Eliminates k_moe_weighted_reduce_f4 (40 launches/step), d_block_out round-trip, and 4x redundant reads.
            const bool comb_pdl = strata_pdl_comb_enabled() &&
                                  (strata_hc_down_splitk_pdl_enabled() || !strata_no_pdl());
            if (M == 1) {
              strata_launch_pdl_direct(comb_pdl,
                  k_moe_weighted_reduce_shexp_hc_combine_rmsnorm_f4<32, 64>, dim3(32, 1), dim3(64), 0, stream,
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 100, d_hc_comb_sq, next_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16);
            } else {
              strata_launch_pdl_direct(comb_pdl,
                  k_moe_weighted_reduce_shexp_hc_combine_rmsnorm_f4<8, 128>, dim3(8, M), dim3(128), 0, stream,
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, next_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16);
            }
          } else if (use_wide_hc_comb_m && !batch_seqs && M == 1 && hc >= 1 && hc <= 4 &&
                     (H & 3) == 0 && (H >> 2) <= 640 && moe_comb_k <= 16 &&
                     !fuse_next_inj && !want_next_e4m3_xn &&
                     d_coop_cnt != nullptr && d_hc_comb_sq != nullptr) {
            // V6-Flash: Multi-warp widened M=1 MoE+Shexp+HC combine + RMSNorm (32 CTAs x 64 thr, parallel Pass 2).
            k_moe_shexp_hc_combine_rmsnorm_f4_wide_batch<8, 64><<<dim3(hc, 8, 1), 64, 0, stream>>>(
                moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                cfg.is_neutr, d_tbl, d_excess, d_tail,
                d_coop_cnt + 100, d_hc_comb_sq, next_fp16_only,
                res_is_bf16 ? d_res_hc_bf16 : nullptr,
                moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                next_fp8_only, comb_down_is_f16);
          } else if (use_wide_hc_comb_m && M >= 2 && M <= 8 && hc >= 1 && hc <= 4 &&
                     (H & 3) == 0 && (H >> 2) <= 640 && moe_comb_k <= 16 &&
                     !fuse_next_inj && !want_next_e4m3_xn &&
                     d_coop_cnt != nullptr && d_hc_comb_sq != nullptr) {
            // V6-Flash: Multi-warp widened M=2..8 MoE+Shexp+HC combine + RMSNorm (STRATA_WIDE_HC_SPLIT=2|4|8, default 4).
            const int32_t wc_split = strata_wide_hc_split();
            if (wc_split == 2) {
              k_moe_shexp_hc_combine_rmsnorm_f4_wide_batch<2, 128><<<dim3(hc, 2, M), 128, 0, stream>>>(
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, next_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16);
            } else if (wc_split == 8) {
              k_moe_shexp_hc_combine_rmsnorm_f4_wide_batch<8, 64><<<dim3(hc, 8, M), 64, 0, stream>>>(
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, next_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16);
            } else {
              k_moe_shexp_hc_combine_rmsnorm_f4_wide_batch<4, 128><<<dim3(hc, 4, M), 128, 0, stream>>>(
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail,
                  d_coop_cnt + 128, d_hc_comb_sq, next_fp16_only,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16);
            }
          } else
#else
          (void)use_wide_hc_comb_m;
#endif
          {
#ifndef STRATA_HIP_AMD
            if (M <= 16 && strata_pdl_comb_enabled() && strata_hc_down_splitk_pdl_enabled()) {
              if (strata_shexp_hc_comb_b512_enabled() && (H & 3) == 0 && (H >> 2) >= 512 && (H >> 2) <= 1024) {
                strata_launch_pdl_direct(true,
                    k_moe_shexp_hc_combine_rmsnorm_f4<512>, dim3(hc, M), dim3(512), 0, stream,
                    moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                    Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, next_fp16_only,
                    fuse_next_inj ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : static_cast<const __nv_bfloat16*>(nullptr),
                    fuse_next_inj ? alt_inj : static_cast<float*>(nullptr),
                    res_is_bf16 ? d_res_hc_bf16 : static_cast<__nv_bfloat16*>(nullptr),
                    moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : static_cast<const __nv_bfloat16*>(nullptr),
                    shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : static_cast<const __half*>(nullptr),
                    next_fp8_only, comb_down_is_f16, next_e4m3_q, next_e4m3_s);
              } else {
                strata_launch_pdl_direct(true,
                    k_moe_shexp_hc_combine_rmsnorm_f4<128>, dim3(hc, M), dim3(128), 0, stream,
                    moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                    Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                    cfg.is_neutr, d_tbl, d_excess, d_tail, next_fp16_only,
                    fuse_next_inj ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : static_cast<const __nv_bfloat16*>(nullptr),
                    fuse_next_inj ? alt_inj : static_cast<float*>(nullptr),
                    res_is_bf16 ? d_res_hc_bf16 : static_cast<__nv_bfloat16*>(nullptr),
                    moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : static_cast<const __nv_bfloat16*>(nullptr),
                    shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : static_cast<const __half*>(nullptr),
                    next_fp8_only, comb_down_is_f16, next_e4m3_q, next_e4m3_s);
              }
            } else {
              launch_moe_shexp_hc_combine_rmsnorm_f4_cuda(
                  M, moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, stream, next_fp16_only,
                  fuse_next_inj ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : nullptr,
                  fuse_next_inj ? alt_inj : nullptr,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16, next_e4m3_q, next_e4m3_s);
            }
#else
            if (strata_shexp_hc_comb_b512_enabled() && (H & 3) == 0 && (H >> 2) >= 512 && (H >> 2) <= 1024) {
              k_moe_shexp_hc_combine_rmsnorm_f4<512><<<dim3(hc, M), 512, 0, stream>>>(
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, next_fp16_only,
                  fuse_next_inj ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : nullptr,
                  fuse_next_inj ? alt_inj : nullptr,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16, next_e4m3_q, next_e4m3_s);
            } else {
              k_moe_shexp_hc_combine_rmsnorm_f4<128><<<dim3(hc, M), 128, 0, stream>>>(
                  moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
                  Lnext.hc_attn_norm, d_xn, bf16_next, moe_comb_k, H, hc, cfg.rms_eps,
                  cfg.is_neutr, d_tbl, d_excess, d_tail, next_fp16_only,
                  fuse_next_inj ? reinterpret_cast<const __nv_bfloat16*>(Lnext.hc_attn_inject.ptr) : nullptr,
                  fuse_next_inj ? alt_inj : nullptr,
                  res_is_bf16 ? d_res_hc_bf16 : nullptr,
                  moe_acc_is_bf16 ? reinterpret_cast<const __nv_bfloat16*>(d_block_out) : nullptr,
                  shexp_out_is_fp16 ? reinterpret_cast<const __half*>(d_shexp_out) : nullptr,
                  next_fp8_only, comb_down_is_f16, next_e4m3_q, next_e4m3_s);
            }
#endif
          }
          if (fuse_next_inj) {
            std::swap(cur_inj, alt_inj);
            next_attn_inj_ready = true;
          }
          next_attn_xn_ready = true;
          next_attn_bf16_ready = (bf16_next != nullptr);
          next_attn_fp8_ready = next_fp8_only;
#ifndef STRATA_HIP_AMD
          next_attn_fp16_ready = !next_fp8_only && (next_fp16_only || pending_next_comb.mode == 2);
#else
          next_attn_fp16_ready = !next_fp8_only && next_fp16_only;
#endif
          next_attn_e4m3_xn_ready = want_next_e4m3_xn;
#ifdef STRATA_HIP_AMD
          next_attn_i4h_ready = false;
          next_attn_i8_ready = false;
          next_attn_i4_ready = false;
          next_attn_xn_q8_ready = false;
          next_attn_xn_q8b32_ready = false;
#endif
        }
      } else {
        static const bool hip_comb_bf16_read = []() {
          const char* ev = getenv("STRATA_HIP_COMB_BF16_READ");
          return !(ev && ev[0] == '0');  // Wave 11.3: read d_res_hc_bf16 directly inside combine (bit-exact!)
        }();
        const __nv_bfloat16* comb_bf16_in = nullptr;
        if (res_is_bf16) {
          if (hip_comb_bf16_read && d_res_hc_bf16 != nullptr) {
            comb_bf16_in = d_res_hc_bf16;
          } else {
            const int64_t n_res = static_cast<int64_t>(M) * hc_dim;
            k_bf16_to_f32_vec<<<((n_res >> 2) + 255) / 256, 256, 0, stream>>>(d_res_hc_bf16, d_res_hc, n_res);
          }
          res_is_bf16 = false;
        }
        k_moe_shexp_hc_combine<<<dim3(((H >> 2) + 127) / 128, M), 128, 0, stream>>>(
            moe_comb_in, moe_comb_w, d_shexp_out, d_shexp_gate_s, cur_inj, d_res_hc,
            moe_comb_k, H, hc, M, cfg.is_neutr, d_tbl, d_excess, d_tail, comb_down_is_f16,
            (!moe_fused_acc && hip_moe_down_i8_s != nullptr) ? hip_moe_down_i8_s : nullptr,
            (!moe_fused_acc && hip_moe_down_i4), comb_bf16_in);
      }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD)
      if (il == 2 && photon_teacher_exact && photon_ctx->teacher_hook != nullptr) {
        flush_pending_next_comb();
        auto* th = photon_ctx->teacher_hook;
        if (th->compress_factor == 4) {
          k_photon_collapse_rmspool<4><<<th->M_c, 256, 0, stream>>>(
              d_res_hc, nullptr, nullptr, th->d_hbar2_tmp, th->d_coarse_tmp, th->M_c, nullptr);
        } else {
          k_photon_collapse_rmspool<8><<<th->M_c, 256, 0, stream>>>(
              d_res_hc, nullptr, nullptr, th->d_hbar2_tmp, th->d_coarse_tmp, th->M_c, nullptr);
        }
      }
#endif
      if (!skip_df2_taps_photon && df2.loaded && df2.enabled && !df2.cfg.tap_attn_mix && lstep.is_final_core_pass && il < static_cast<int>(df2.extract_slot.size())) {
        const int32_t df2_slot = df2.extract_slot[static_cast<size_t>(il)];
        if (df2_slot >= 0 && df2.d_feat_buf != nullptr && M <= df2.feat_cap) {
          flush_pending_next_comb();
          k_df2_tap_hc_mean<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
              d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr,
              df2.d_feat_buf, M, df2_slot, df2.cfg.n_extract, H, hc);
          if (do_df2_preproj && !df2_preproj_launched && il == df2.max_tap_layer) {
            CUDA_CHECK(cudaEventRecord(ev_df2_tap_ready, stream));
            CUDA_CHECK(cudaStreamWaitEvent(df2_proj_stream, ev_df2_tap_ready, 0));
            if (df2.enqueue_preproject_kv(M, cfg.is_neutr, d_tbl, d_excess, d_tail, df2_proj_stream)) {
              CUDA_CHECK(cudaEventRecord(ev_df2_preproj_done, df2_proj_stream));
              df2_preproj_launched = true;
              if (df2.ovl_draft_hook != nullptr) {
                df2.ovl_draft_hook(df2.ovl_draft_ctx, M, df2_proj_stream);
                CUDA_CHECK(cudaEventRecord(ev_df2_ovl_done, df2_proj_stream));
                df2_ovl_launched = true;
              }
            }
          }
        }
      }
      if (lstep.save_anchor_after) {
        flush_pending_next_comb();
        loop_pack.save_anchor(d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, stream);
      }
      // [P1-1 + NEW-P1-3(a),(c)] Legacy mid-loop velocity early-exit gate (opt-in STRATA_HYPERLOOP=1):
      // Strictly gated to non-prefill, non-trained-horizon passes (eff_loop_T > trained_max_passes && loop_pass >= 1)
      // so trained horizons ({1, base_T}) are governed solely by pre-step Bellman selection with zero stale d_s_prev
      // reads on loop_pass==0 and zero early prefill halts; also enforces P0-B1 hole-free floor & DFlash2 protection.
      if (lc_mode == 0 && hyperloop_cfg.enabled && loop_pack.loaded && !cd_active && loop_half_mode == 0 &&
          !(df2.loaded && df2.enabled) &&
          !is_any_batch_prefill && lm_mode != 1 && lm_mode != 2 &&
          eff_loop_T > loop_pack.trained_max_passes && loop_pass >= 1 && loop_pass < eff_loop_T - 1 &&
          il == loop_pack.core_end - 1 && loop_pack.d_s_prev != nullptr && loop_pack.d_tok_vel != nullptr &&
          M > 0 && M <= 256) {
        const int32_t hl_min_hf_T = strata::hyperloop::hole_free_min_loop_passes(
            eff_loop_T, loop_pack.num_state_slots(), /*has_bank_clone=*/false);
        cudaStreamCaptureStatus hl_cap = cudaStreamCaptureStatusNone;
        const bool hl_capturing = (stream != nullptr &&
                                   cudaStreamIsCapturing(stream, &hl_cap) == cudaSuccess &&
                                   hl_cap != cudaStreamCaptureStatusNone);
        if (!hl_capturing && (loop_pass + 1 >= hl_min_hf_T)) {
          flush_pending_next_comb();
          k_loop_residual_velocity_res<<<static_cast<unsigned>(M), 256, 0, stream>>>(
              d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, loop_pack.d_s_prev, hc_dim, loop_pack.d_tok_vel);
          float h_vel_hl[256]{};
          float h_p1_hl[256]{};
          if (batch_seqs) {
            float mean_batch_p1 = 0.5f;
            if (!slot_last_top1_prob.empty() && h_b_slot_ids_pinned != nullptr && B_seqs > 0) {
              double sum_p1 = 0.0;
              int32_t cnt_p1 = 0;
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t sid_b = (h_bp_slot_ids != nullptr) ? h_bp_slot_ids[bi] : h_b_slot_ids_pinned[bi];
                if (sid_b >= 0 && static_cast<size_t>(sid_b) < slot_last_top1_prob.size()) {
                  sum_p1 += static_cast<double>(slot_last_top1_prob[static_cast<size_t>(sid_b)]);
                  ++cnt_p1;
                }
              }
              if (cnt_p1 > 0) mean_batch_p1 = static_cast<float>(sum_p1 / static_cast<double>(cnt_p1));
            }
            for (int32_t m_i = 0; m_i < M; ++m_i) h_p1_hl[m_i] = mean_batch_p1;
            if (h_bp_slot_ids != nullptr && h_bp_tok_off != nullptr && !slot_last_top1_prob.empty()) {
              for (int32_t bi = 0; bi < B_seqs; ++bi) {
                const int32_t sid_b = h_bp_slot_ids[bi];
                const float p_b = (sid_b >= 0 && static_cast<size_t>(sid_b) < slot_last_top1_prob.size())
                    ? slot_last_top1_prob[static_cast<size_t>(sid_b)] : mean_batch_p1;
                const int32_t t0 = std::max<int32_t>(0, h_bp_tok_off[bi]);
                const int32_t t1 = std::min<int32_t>(M, h_bp_tok_off[bi + 1]);
                for (int32_t m_i = t0; m_i < t1; ++m_i) h_p1_hl[m_i] = p_b;
              }
            } else if (!use_ragged && seqs_S > 0 && h_b_slot_ids_pinned != nullptr && !slot_last_top1_prob.empty()) {
              for (int32_t m_i = 0; m_i < M; ++m_i) {
                const int32_t bi = m_i / seqs_S;
                if (bi >= 0 && bi < B_seqs) {
                  const int32_t sid_b = h_b_slot_ids_pinned[bi];
                  if (sid_b >= 0 && static_cast<size_t>(sid_b) < slot_last_top1_prob.size()) {
                    h_p1_hl[m_i] = slot_last_top1_prob[static_cast<size_t>(sid_b)];
                  }
                }
              }
            }
          } else {
            for (int32_t m_i = 0; m_i < M; ++m_i) h_p1_hl[m_i] = single_last_top1_prob;
          }
          if (cudaMemcpyAsync(h_vel_hl, loop_pack.d_tok_vel, static_cast<size_t>(M) * sizeof(float),
                              cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
              cudaStreamSynchronize(stream) == cudaSuccess) {
            const bool hl_keep_going = (M == 1)
                ? strata::hyperloop::should_continue_loop_pass(
                      loop_pass, eff_loop_T, h_vel_hl[0], h_p1_hl[0], hyperloop_cfg, hl_min_hf_T)
                : strata::hyperloop::should_continue_loop_pass_batch(
                      loop_pass, eff_loop_T, h_vel_hl, h_p1_hl, M, hyperloop_cfg, hl_min_hf_T);
            if (!hl_keep_going) {
              loop_pack.apply_loop_cd(
                  d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, loop_pass + 1, cfg.rms_eps,
                  batch_seqs ? nullptr : d_single_loop_cd_omega,
                  batch_seqs ? d_b_loop_cd_omega : nullptr,
                  batch_seqs ? d_b_slot_ids : nullptr,
                  batch_seqs ? r_tok_bi : nullptr,
                  seqs_S, stream);
              invalidate_next_attn_caches();
              while (step_i + 1 < loop_n_steps && loop_sched[step_i + 1].pass > loop_pass) {
                ++step_i;
              }
              prof_mark(p_comb);
              continue;
            }
          }
        }
      }
      // [Wave 16-C + Weitzman Pandora's Box] Adaptive velocity early-exit gate (default WZ-Hyb0.5-ExpDP min_T=3):
      // Evaluates delta_p = ||s_p - s_{p-1}|| / (||s_{p-1}|| + 1e-6) at end of Core pass p >= 2 BEFORE overwriting d_s_prev;
      // if converged, applies LoopCD and skips passes p+1..T-1! (Pass-1 strictly invariant; opt-out NEUTR_WEITZMAN_HALT_EPS=0.)
      if (lc_mode == 0 && loop_pack.loaded && !cd_active && loop_half_mode == 0 &&
          eff_loop_T > 3 && loop_pass >= 2 && loop_pass < eff_loop_T - 1 &&
          il == loop_pack.core_end - 1 && loop_pack.adaptive_halt_active(eff_loop_T)) {
        flush_pending_next_comb();
        if (loop_pack.eval_pass_velocity_halt(
                d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, stream, nullptr, loop_pass)) {
          loop_pack.apply_loop_cd(
              d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, loop_pass + 1, cfg.rms_eps,
              batch_seqs ? nullptr : d_single_loop_cd_omega,
              batch_seqs ? d_b_loop_cd_omega : nullptr,
              batch_seqs ? d_b_slot_ids : nullptr,
              batch_seqs ? r_tok_bi : nullptr,
              seqs_S, stream);
          invalidate_next_attn_caches();
          while (step_i + 1 < loop_n_steps && loop_sched[step_i + 1].pass > loop_pass) {
            ++step_i;
          }
          prof_mark(p_comb);
          continue;
        }
      }
      if (lstep.save_sprev_after) {
        flush_pending_next_comb();
        loop_pack.save_s_prev(d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, stream);
      }
      if (lstep.save_sfirst_after) {
        flush_pending_next_comb();
        loop_pack.save_s_first(d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, stream);
      }
      if (lstep.apply_loop_cd_after) {
        flush_pending_next_comb();
        loop_pack.apply_loop_cd(
            d_res_hc, res_is_bf16 ? d_res_hc_bf16 : nullptr, M, eff_loop_T, cfg.rms_eps,
            batch_seqs ? nullptr : d_single_loop_cd_omega,
            batch_seqs ? d_b_loop_cd_omega : nullptr,
            batch_seqs ? d_b_slot_ids : nullptr,
            batch_seqs ? r_tok_bi : nullptr,
            seqs_S, stream);
      }
#if defined(STRATA_GPU) && !defined(STRATA_HIP_AMD) && STRATA_ENABLE_LOOPD_ENABLED
      if (cd_active && il == loop_pack.core_end - 1) {  // [LANE-F] Final-pass LoopCD + Aitken
        flush_pending_next_comb();
        loopd_cd_post_core(*loop_cd_ctx, loop_pack, cfg.rms_eps, d_res_hc, d_b_loop_cd_omega, stream);
      }
#endif
      prof_mark(p_comb);
    }
    flush_pending_next_comb();
    // [GCPU Upgrade #1] Conditional-IF Stage 1 & Stage 2 exit:
    // Materialize FP32 d_res_hc (guarantees identical representation across taken/skipped IF branches),
    // compute GPU-only per-token residual velocity into d_tok_vel, and return before GDN-clear/lm_head.
    if (lc_mode == 1 || lc_mode == 2) {
      if (res_is_bf16 && d_res_hc_bf16 != nullptr) {
        const int64_t n_res = static_cast<int64_t>(M) * hc_dim;
        k_bf16_to_f32_vec<<<static_cast<uint32_t>(((n_res >> 2) + 255) / 256), 256, 0, stream>>>(
            d_res_hc_bf16, d_res_hc, n_res);
        res_is_bf16 = false;
      }
      if (loop_cond_stage->emit_vel_after && loop_pack.d_s_prev != nullptr &&
          loop_pack.d_tok_vel != nullptr && M > 0 && M <= 256) {
        k_loop_residual_velocity<<<static_cast<unsigned>(M), 256, 0, stream>>>(
            d_res_hc, loop_pack.d_s_prev, hc_dim, loop_pack.d_tok_vel);
      }
      return;
    }
    // [LANE-C] 2E: L0..L19 half-pass returns cleanly before pending-GDN clear & lm_head
    if (l20_split_mode == 1 || l20_split_mode == 3 || l20_split_mode == 4) return;
    // Wave 2B: Non-deferred batch forward passes (e.g. M=1 AR decode, prefill, Ponder-on-Fork) committed
    // any pending deferred GDN tokens in Phase 0 -> clear d_pend_cnt on GPU before the next round!
    if (batch_seqs && gdn_defer_enabled && !photon_refresh && !cd_active && !(save_verify_bufs && loop_half_mode == 0 && cfg.gdn_key_dim == 128 && cfg.gdn_value_dim == 128)) {  // [LANE-F]
      if (d_b_gdn_pend_cnt && d_b_gdn_pend_alt) {
        k_gdn_clear_pend_cnt<<<1, 32, 0, stream>>>(d_b_gdn_pend_cnt, d_b_gdn_pend_alt, d_b_slot_ids, B_seqs);
      }
      if (loop_pack.loaded && eff_loop_T >= 2) {
        const int32_t n_ep = std::min<int32_t>(eff_loop_T - 1, loop_pack.num_state_slots());
        for (int32_t ep = 0; ep < n_ep; ++ep) {
          const auto& lb = loop_batch_state[ep];
          if (lb.ready && lb.d_b_gdn_pend_cnt && lb.d_b_gdn_pend_alt) {
            k_gdn_clear_pend_cnt<<<1, 32, 0, stream>>>(lb.d_b_gdn_pend_cnt, lb.d_b_gdn_pend_alt, d_b_slot_ids, B_seqs);
          }
        }
      }
    }
#endif  // STRATA_GPU
#endif  // QWEN_FLASH_SEC_DENSE_HC_FWD_COMBINE
