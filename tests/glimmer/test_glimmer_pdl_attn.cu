// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_pdl_attn.cu — [A2-3] 4-Stage PDL Tail-Chained Attention Pipeline
//                            Verification, 0-ULP Parity, CUDA-Graph & GB10 Bench
//
// Build (GB10 sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_ENABLE_PDL \
//     -gencode=arch=compute_121a,code=sm_121a -I. -I.. \
//     test_glimmer_pdl_attn.cu -lcuda -o test_glimmer_pdl_attn
//
// Cross-audit (RTX 5090 sm_120a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 --use_fast_math -DGLIMMER_ENABLE_PDL \
//     -gencode=arch=compute_120a,code=sm_120a -I. -I.. \
//     test_glimmer_pdl_attn.cu -lcuda -o /tmp/test_glimmer_pdl_attn_sm120a
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_device_profile.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_streamk_gemm.cuh"
#include "strata_glimmer_pdl_attn.cuh"

using namespace glimmer_tc;
using namespace glimmer_tma;
using glimmer_attn::BF16TokenKV;
using glimmer_attn::GlobalKVMode;
using glimmer_attn::GlimmerAttnWorkspace;
using glimmer_attn::GlimmerHybridKVCache;
using glimmer_attn::GlimmerKVConfig;
using glimmer_attn::NormMode;
using glimmer_attn::choose_n_splits;
using glimmer_attn::is_global_layer;
using glimmer_attn::kAttnScale;
using glimmer_attn::kPostNormEps;
using glimmer_attn::kRmsEps;
using glimmer_attn::launch_fused_postnorm_res_prenorm;
using glimmer_attn::launch_fused_qknorm_rope_kvstore_packed;
using glimmer_attn::launch_glimmer_attention_gated;
using glimmer_attn::launch_rmsnorm_centered;
using namespace glimmer_pdl_attn;

#define CHECK_CUDA(...)                                                           \
  do {                                                                            \
    cudaError_t err__ = (__VA_ARGS__);                                            \
    if (err__ != cudaSuccess) {                                                   \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(err__));                                    \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

#define ASSERT_TRUE(cond, fmt, ...)                                               \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__,         \
                   ##__VA_ARGS__);                                                \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

// =============================================================================
// Deterministic PRNG & Unfused Reference Helpers
// =============================================================================

static inline uint32_t xorshift32(uint32_t& st) {
  st ^= st << 13;
  st ^= st >> 17;
  st ^= st << 5;
  return st;
}

static inline float det_f32(uint32_t& st, float scale = 0.5f) {
  const float u = static_cast<float>(xorshift32(st) & 0xFFFFu) * (1.0f / 65536.0f);
  return (2.0f * u - 1.0f) * scale;
}

struct ParityStats {
  double cos_sim     = 1.0;
  double max_abs_err = 0.0;
  double mean_abs    = 0.0;
  int64_t exact_bits = 0;
  int64_t total      = 0;
  int32_t max_ulp    = 0;
};

static ParityStats compare_bf16(
    const std::vector<__nv_bfloat16>& a,
    const std::vector<__nv_bfloat16>& b) {
  ParityStats st{};
  st.total = static_cast<int64_t>(a.size());
  double dot = 0.0, na = 0.0, nb = 0.0, sabs = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint16_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 2);
    std::memcpy(&ub, &b[i], 2);
    if (ua == ub) ++st.exact_bits;
    const int32_t ulp = std::abs(static_cast<int32_t>(ua) - static_cast<int32_t>(ub));
    if (ulp > st.max_ulp) st.max_ulp = ulp;
    const double fa = static_cast<double>(__bfloat162float(a[i]));
    const double fb = static_cast<double>(__bfloat162float(b[i]));
    const double d  = std::fabs(fa - fb);
    if (d > st.max_abs_err) st.max_abs_err = d;
    sabs += d;
    dot  += fa * fb;
    na   += fa * fa;
    nb   += fb * fb;
  }
  st.mean_abs = (st.total > 0) ? (sabs / static_cast<double>(st.total)) : 0.0;
  st.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  return st;
}

static ParityStats compare_f32(
    const std::vector<float>& a,
    const std::vector<float>& b) {
  ParityStats st{};
  st.total = static_cast<int64_t>(a.size());
  double dot = 0.0, na = 0.0, nb = 0.0, sabs = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a[i], 4);
    std::memcpy(&ub, &b[i], 4);
    if (ua == ub) ++st.exact_bits;
    const int64_t ulp = std::llabs(static_cast<int64_t>(ua) - static_cast<int64_t>(ub));
    if (ulp > st.max_ulp) st.max_ulp = static_cast<int32_t>(std::min<int64_t>(ulp, INT32_MAX));
    const double fa = static_cast<double>(a[i]);
    const double fb = static_cast<double>(b[i]);
    const double d  = std::fabs(fa - fb);
    if (d > st.max_abs_err) st.max_abs_err = d;
    sabs += d;
    dot  += fa * fb;
    na   += fa * fa;
    nb   += fb * fb;
  }
  st.mean_abs = (st.total > 0) ? (sabs / static_cast<double>(st.total)) : 0.0;
  st.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 1.0;
  return st;
}

// Wave 4 unfused residual add helper (for Direct-Residual baseline comparison)
__global__ __launch_bounds__(256)
void k_unfused_residual_add_bf16(
    const __nv_bfloat16* __restrict__ res_in,
    const __nv_bfloat16* __restrict__ sub_out,
    __nv_bfloat16* __restrict__ res_out,
    int64_t n_elems) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i < n_elems) {
    const float a = __bfloat162float(__ldg(res_in + i));
    const float b = __bfloat162float(__ldg(sub_out + i));
    res_out[i] = __float2bfloat16_rn(__fadd_rn(a, b));
  }
}

// [Wave 8 Hardening] Adversarial PDL predecessor that triggers dependents EARLY
// and then writes *d_pos after `spin_cycles` cycles. Any secondary kernel that
// reads *d_pos BEFORE `pdl_wait()` will deterministically observe the stale value!
__global__ __launch_bounds__(32, 1)
void k_delayed_pos_writer_pdl(int32_t* d_pos, int32_t new_val, uint32_t spin_cycles) {
  if (threadIdx.x == 0) {
    glimmer_pdl_attn::ptx::pdl_launch_dependents();
    const uint64_t t0 = clock64();
    while (clock64() - t0 < static_cast<uint64_t>(spin_cycles)) {}
    *d_pos = new_val;
  }
}

// Wave 4 exact FP32 reference RMSNorm (same strided FMA sum as k_glimmer_rmsnorm, emits FP32 for <1e-5 audit)
__global__ __launch_bounds__(256)
void k_wave4_rmsnorm_centered_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y_f32,
    int32_t M, int32_t D, float eps) {
  const int32_t row  = blockIdx.x;
  if (row >= M) return;
  const int32_t tid  = threadIdx.x;
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const __nv_bfloat16* x_row = x + static_cast<int64_t>(row) * D;
  const uint4* x4 = reinterpret_cast<const uint4*>(x_row);
  const uint4* w4 = reinterpret_cast<const uint4*>(w);
  const int32_t n_vec = D >> 3;
  float sum_sq = 0.0f;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 v = __ldg(x4 + i);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(b2[k]);
      sum_sq = fmaf(f.x, f.x, sum_sq);
      sum_sq = fmaf(f.y, f.y, sum_sq);
    }
  }
  __shared__ float s_red[8];
  sum_sq = glimmer_attn::warp_reduce_sum(sum_sq);
  if (lane == 0) s_red[warp] = sum_sq;
  __syncthreads();
  float tot = (tid < 8) ? s_red[tid] : 0.0f;
  tot = glimmer_attn::warp_reduce_sum(tot);
  __shared__ float s_inv;
  if (tid == 0) s_inv = rsqrtf(tot / static_cast<float>(D) + eps);
  __syncthreads();
  const float inv = s_inv;
  float* y_row = y_f32 + static_cast<int64_t>(row) * D;
  for (int32_t i = tid; i < n_vec; i += 256) {
    const uint4 xv = __ldg(x4 + i);
    const uint4 wv = __ldg(w4 + i);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 fx = __bfloat1622float2(xb[k]);
      const float2 fw = __bfloat1622float2(wb[k]);
      const int32_t el = (i << 3) + (k << 1);
      y_row[el + 0] = (fx.x * inv) * (1.0f + fw.x);
      y_row[el + 1] = (fx.y * inv) * (1.0f + fw.y);
    }
  }
}

// Helper to create a realistic Planar-P6 Nvfp4Matrix
static Nvfp4Matrix make_synth_nvfp4_matrix(
    int32_t N, int32_t K, float scale_2, uint32_t seed, cudaStream_t stream) {
  const size_t q_sz  = static_cast<size_t>(N) * (K >> 1);
  const size_t sc_sz = static_cast<size_t>(N) * (K >> 4);
  std::vector<uint8_t> h_q(q_sz);
  std::vector<uint8_t> h_sc(sc_sz);
  uint32_t st = seed;
  uint32_t* q32 = reinterpret_cast<uint32_t*>(h_q.data());
  for (size_t i = 0; i < (q_sz >> 2); ++i) q32[i] = xorshift32(st);
  // 48-code UE4M3 span -> fits Planar-P6 (0x24..0x53)
  for (size_t i = 0; i < sc_sz; ++i) h_sc[i] = static_cast<uint8_t>(0x24u + (xorshift32(st) % 48u));
  Nvfp4Matrix mat{};
  CHECK_CUDA(repack_single_nvfp4(
      h_q.data(), h_sc.data(), N, K, scale_2, 0.0f, /*allow_p6=*/true, false, &mat, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  ASSERT_TRUE(mat.is_p6 == 1u, "Expected Planar-P6 for [%d, %d]", N, K);
  return mat;
}

// Populate KV cache with deterministic realistic history tokens [0..hist_len-1]
static void populate_kv_history(
    GlimmerHybridKVCache& kv,
    int32_t layer_id,
    int32_t hist_len,
    uint32_t seed,
    cudaStream_t s) {
  const int32_t chunk = 64;
  std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(chunk) * kQkvGateDim);
  __nv_bfloat16* d_qkvg_tmp = nullptr;
  __nv_bfloat16* d_q_tmp    = nullptr;
  CHECK_CUDA(cudaMalloc(&d_qkvg_tmp, h_qkvg.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_q_tmp, static_cast<size_t>(chunk) * kQDim * sizeof(__nv_bfloat16)));
  uint32_t st = seed;
  for (int32_t pos = 0; pos < hist_len; pos += chunk) {
    const int32_t m = std::min<int32_t>(chunk, hist_len - pos);
    for (size_t i = 0; i < static_cast<size_t>(m) * kQkvGateDim; ++i) {
      h_qkvg[i] = __float2bfloat16_rn(det_f32(st, 0.6f));
    }
    CHECK_CUDA(cudaMemcpyAsync(d_qkvg_tmp, h_qkvg.data(),
                               static_cast<size_t>(m) * kQkvGateDim * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, s));
    // Write directly into KV ring/global (swa_stage_opt = nullptr so SWA ring commits directly)
    launch_fused_qknorm_rope_kvstore_packed(
        d_qkvg_tmp, d_q_tmp, kv, layer_id, /*slot_id=*/0,
        /*d_pos0=*/nullptr, pos, m, /*swa_stage_opt=*/nullptr, s);
  }
  CHECK_CUDA(cudaStreamSynchronize(s));
  cudaFree(d_qkvg_tmp);
  cudaFree(d_q_tmp);
}

// Inspect static + max dynamic SMEM and registers across all PDL kernels
template <typename KernelFn>
static void audit_kernel_attrs(const char* name, KernelFn fn, size_t dyn_smem = 0) {
  cudaFuncAttributes attr{};
  CHECK_CUDA(cudaFuncGetAttributes(&attr, fn));
  const size_t tot_smem = attr.sharedSizeBytes + dyn_smem;
  std::printf("  [ATTR] %-44s regs=%3d  static_smem=%6zuB  dyn_smem=%6zuB  tot=%6zuB (%.2f KiB)\n",
              name, attr.numRegs, attr.sharedSizeBytes, dyn_smem, tot_smem,
              static_cast<double>(tot_smem) / 1024.0);
  ASSERT_TRUE(tot_smem <= kMaxOptInSmemBytes,
              "%s total SMEM %zu B exceeds 99 KiB (%zu B) cap!",
              name, tot_smem, kMaxOptInSmemBytes);
  ASSERT_TRUE(attr.localSizeBytes == 0,
              "%s has non-zero localSizeBytes=%zu B!", name, attr.localSizeBytes);
}

// =============================================================================
// Main Verification & Benchmark Suite
// =============================================================================

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  const auto& hw = glimmer_hw::glimmer_device_profile(0);
  std::printf("===========================================================================\n");
  std::printf("[A2-3] Glimmer 1.5 PDL Tail-Chained Attention Pipeline Verification Suite\n");
  std::printf("  GPU: %s (sm_%d%d, %d SMs, %.1f MiB L2, %.1f KiB SMEM/SM)\n",
              prop.name, prop.major, prop.minor, hw.num_sms,
              static_cast<double>(hw.l2_cache_bytes) / (1024.0 * 1024.0),
              static_cast<double>(hw.smem_per_sm_bytes) / 1024.0);
  std::printf("===========================================================================\n\n");

  cudaStream_t s = nullptr;
  CHECK_CUDA(cudaStreamCreate(&s));

  // ---------------------------------------------------------------------------
  // 1. Kernel Resource & 99 KiB SMEM Ceiling Audit
  // ---------------------------------------------------------------------------
  std::printf("[1/5] Auditing Kernel Attributes (SMEM <= 99 KiB, localSizeBytes == 0)...\n");
  audit_kernel_attrs("Stage1 QKVGate M=1 (P6, PDL)",
                     k_pdl_qkvgate_roworder_w4a16_m1<true, true>, kHidden * sizeof(__half));
  audit_kernel_attrs("Stage1 QKVGate M<=8 (NT=1, P6, PDL)",
                     k_pdl_qkvgate_roworder_w4a16_mb<1, true, true>, 0);
  audit_kernel_attrs("Stage1 QKVGate M<=16 (NT=2, P6, PDL)",
                     k_pdl_qkvgate_roworder_w4a16_mb<2, true, true>, 0);
  audit_kernel_attrs("Stage1 QKVGate M<=32 (NT=4, P6, PDL)",
                     k_pdl_qkvgate_roworder_w4a16_mb<4, true, true>, 0);
  audit_kernel_attrs("Stage1b QKNorm+RoPE+KV (SWA, PDL)",
                     k_pdl_qknorm_rope_kvstore<false, false, true>, 0);
  audit_kernel_attrs("Stage1b QKNorm+NoPE+KV (Global NVFP4, PDL)",
                     k_pdl_qknorm_rope_kvstore<true, true, true>, 0);
  audit_kernel_attrs("Stage2 TcFlashDecode M=1 (SWA BF16, PDL)",
                     k_pdl_tc_flash_decode_m1_splitkv64<true, false, true>, 0);
  audit_kernel_attrs("Stage2 TcFlashDecode M=1 (Global NVFP4, PDL)",
                     k_pdl_tc_flash_decode_m1_splitkv64<false, true, true>, 0);
  audit_kernel_attrs("Stage2 TcFlashDecode MB (SWA SplitKV, PDL)",
                     k_pdl_tc_flash_decode_mb_splitkv64<true, false, true, true>, 0);
  audit_kernel_attrs("Stage2 TcFlashDecode MB (Global NVFP4 SplitKV)",
                     k_pdl_tc_flash_decode_mb_splitkv64<false, true, true, true>, 0);
  audit_kernel_attrs("Stage2b SplitKV-64 Reduce+1xSigmoid (PDL)",
                     k_pdl_splitkv_reduce_sigmoid_gate<true>, 0);
  audit_kernel_attrs("Stage3 O_proj M=1 Res+SumSq (P6, PDL)",
                     k_pdl_oproj_w4a16_res_sumsq_m1<true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     kQDim * sizeof(__half));
  audit_kernel_attrs("Stage3 O_proj M<=16 Res+SumSq (NT=2, P6)",
                     k_pdl_oproj_w4a16_res_sumsq_mb<2, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     oproj_mb_tree_smem_bytes<2>());
  audit_kernel_attrs("Stage3 O_proj M<=32 Res+SumSq (NT=4, P6)",
                     k_pdl_oproj_w4a16_res_sumsq_mb<4, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     oproj_mb_tree_smem_bytes<4>());
  audit_kernel_attrs("Stage3 O_proj BF16 M=1 (StreamK-0ULP, P6)",
                     k_pdl_oproj_w4a16_bf16_res_sumsq_m1<true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     kQDim * sizeof(__nv_bfloat16));
  audit_kernel_attrs("Stage3 O_proj BF16 M<=16 (NT=2, StreamK)",
                     k_pdl_oproj_w4a16_bf16_res_sumsq_mb<2, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     oproj_mb_tree_smem_bytes<2>());
  audit_kernel_attrs("Stage3 O_proj BF16 M<=32 (NT=4, StreamK)",
                     k_pdl_oproj_w4a16_bf16_res_sumsq_mb<4, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>,
                     oproj_mb_tree_smem_bytes<4>());
  audit_kernel_attrs("Stage3 Down_proj W4A4 M<=16 (NT=2, P6)",
                     k_pdl_downproj_w4a4_res_sumsq<2, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>, 0);
  audit_kernel_attrs("Stage3 Down_proj W4A4 M<=32 (NT=4, P6)",
                     k_pdl_downproj_w4a4_res_sumsq<4, true, Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>, 0);
  audit_kernel_attrs("Stage4 1-Wave PDL RMSNorm (Centered, PDL)",
                     k_pdl_rmsnorm_1wave<NormMode::CENTERED, true>, 0);
  audit_kernel_attrs("Stage4b PDL PostNorm+Res+PreNorm (Glimmer)",
                     k_pdl_postnorm_res_prenorm_1wave<true, true>, kHidden * sizeof(__nv_bfloat16));
  std::printf("  PASS: All 21 kernels strictly <= 99 KiB SMEM and 0B local stack!\n\n");

  // ---------------------------------------------------------------------------
  // Build Synthetic Glimmer 1.5 Layer Weights & Hybrid KV Cache (1 SWA + 1 Global)
  // ---------------------------------------------------------------------------
  const int32_t max_M = 32;
  Nvfp4Matrix W_qkvg = make_synth_nvfp4_matrix(kQkvGateDim, kHidden, 0.00045f, 1001u, s);
  Nvfp4Matrix W_o    = make_synth_nvfp4_matrix(kHidden, kQDim,       0.00055f, 2002u, s);
  Nvfp4Matrix W_down = make_synth_nvfp4_matrix(kHidden, GLIMMER_INTERMEDIATE_SIZE, 0.00035f, 3003u, s);

  GlimmerKVConfig kv_cfg{};
  kv_cfg.max_slots         = 1;
  kv_cfg.max_global_ctx    = 4096;
  kv_cfg.global_mode       = GlobalKVMode::NVFP4_UNIT;
  kv_cfg.use_vmm           = false;  // Flat small test allocation (~10 MiB total)
  kv_cfg.num_swa_layers    = 1;      // Layer 0 (SWA-2048 BF16)
  kv_cfg.num_global_layers = 1;      // Layer 3 (Global NoPE NVFP4_UNIT)
  GlimmerHybridKVCache kv_pdl{}, kv_ref{};
  ASSERT_TRUE(kv_pdl.init(kv_cfg), "kv_pdl.init failed");
  ASSERT_TRUE(kv_ref.init(kv_cfg), "kv_ref.init failed");

  const int32_t kHistSwa  = 1024;
  const int32_t kHistGlob = 2048;
  populate_kv_history(kv_pdl, /*layer_id=*/0, kHistSwa,  7771u, s);
  populate_kv_history(kv_ref, /*layer_id=*/0, kHistSwa,  7771u, s);
  populate_kv_history(kv_pdl, /*layer_id=*/3, kHistGlob, 8882u, s);
  populate_kv_history(kv_ref, /*layer_id=*/3, kHistGlob, 8882u, s);

  // Allocate workspaces & activations
  PdlAttnWorkspace pdl_ws{};
  ASSERT_TRUE(pdl_ws.init(max_M), "pdl_ws.init failed");

  GlimmerAttnWorkspace ref_attn_ws{};
  ASSERT_TRUE(ref_attn_ws.init(max_M, kMaxSplitKV), "ref_attn_ws.init failed");
  W4A16Workspace tma_f16_ws{};
  CHECK_CUDA(alloc_w4a16_workspace(max_M, kHidden, &tma_f16_ws));

  __nv_bfloat16 *d_x_bf16 = nullptr, *d_res_in = nullptr;
  __nv_bfloat16 *d_w_post = nullptr, *d_w_pre = nullptr;
  __half *d_x_f16 = nullptr;
  __nv_bfloat16 *d_res_pdl = nullptr, *d_norm_pdl = nullptr, *d_sub_pdl = nullptr;
  __nv_bfloat16 *d_res_ref = nullptr, *d_norm_ref = nullptr, *d_sub_ref = nullptr;
  __nv_bfloat16 *d_norm_det = nullptr;
  __nv_bfloat16 *d_qkvg_ref = nullptr, *d_qrot_ref = nullptr, *d_attn_ref = nullptr;
  __half *d_next_f16 = nullptr, *d_attn_f16_ref = nullptr;
  float *d_norm_pdl_f32 = nullptr, *d_norm_det_f32 = nullptr, *d_norm_w4_f32 = nullptr;
  BF16TokenKV* d_swa_stage_ref = nullptr;

  const size_t h_sz = static_cast<size_t>(max_M) * kHidden * sizeof(__nv_bfloat16);
  CHECK_CUDA(cudaMalloc(&d_x_bf16, h_sz));
  CHECK_CUDA(cudaMalloc(&d_res_in, h_sz));
  CHECK_CUDA(cudaMalloc(&d_w_post, kHidden * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_w_pre,  kHidden * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_f16,  static_cast<size_t>(max_M) * kHidden * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_res_pdl,  h_sz));
  CHECK_CUDA(cudaMalloc(&d_norm_pdl, h_sz));
  CHECK_CUDA(cudaMalloc(&d_sub_pdl,  h_sz));
  CHECK_CUDA(cudaMalloc(&d_res_ref,  h_sz));
  CHECK_CUDA(cudaMalloc(&d_norm_ref, h_sz));
  CHECK_CUDA(cudaMalloc(&d_sub_ref,  h_sz));
  CHECK_CUDA(cudaMalloc(&d_norm_det, h_sz));
  CHECK_CUDA(cudaMalloc(&d_qkvg_ref, static_cast<size_t>(max_M) * kQkvGateDim * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_qrot_ref, static_cast<size_t>(max_M) * kQDim * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_attn_ref, static_cast<size_t>(max_M) * kQDim * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_next_f16, static_cast<size_t>(max_M) * kHidden * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_attn_f16_ref, static_cast<size_t>(max_M) * kQDim * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_norm_pdl_f32, static_cast<size_t>(max_M) * kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_norm_det_f32, static_cast<size_t>(max_M) * kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_norm_w4_f32,  static_cast<size_t>(max_M) * kHidden * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_swa_stage_ref, static_cast<size_t>(max_M) * sizeof(BF16TokenKV)));

  // Populate deterministic inputs
  uint32_t st = 424242u;
  std::vector<__nv_bfloat16> h_x(static_cast<size_t>(max_M) * kHidden);
  std::vector<__nv_bfloat16> h_res(static_cast<size_t>(max_M) * kHidden);
  std::vector<__half>        h_xf16(static_cast<size_t>(max_M) * kHidden);
  std::vector<__nv_bfloat16> h_wp(kHidden), h_wpre(kHidden);
  for (size_t i = 0; i < h_x.size(); ++i) {
    h_x[i]    = __float2bfloat16_rn(det_f32(st, 0.75f));
    h_xf16[i] = __float2half_rn(__bfloat162float(h_x[i]));
    h_res[i]  = __float2bfloat16_rn(det_f32(st, 0.50f));
  }
  for (int32_t i = 0; i < kHidden; ++i) {
    h_wp[i]   = __float2bfloat16_rn(det_f32(st, 0.15f));
    h_wpre[i] = __float2bfloat16_rn(det_f32(st, 0.15f));
  }
  CHECK_CUDA(cudaMemcpy(d_x_bf16, h_x.data(), h_sz, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_res_in, h_res.data(), h_sz, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_f16,  h_xf16.data(), h_xf16.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_post, h_wp.data(), kHidden * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_w_pre,  h_wpre.data(), kHidden * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  // ---------------------------------------------------------------------------
  // 2. Full 4-Stage Parity Across M in {1, 16, 32} (SWA BF16 + Global NVFP4)
  // ---------------------------------------------------------------------------
  std::printf("[2/5] Parity Verification vs Unfused Wave 4 & 0-ULP Standalone Det RMSNorm...\n");
  const int32_t test_Ms[] = {1, 16, 32};
  const int32_t test_layers[] = {0, 3};  // 0 = SWA-2048 BF16, 3 = Global NoPE NVFP4_UNIT

  for (int32_t layer_id : test_layers) {
    const bool is_glob = is_global_layer(layer_id);
    const int32_t pos0 = is_glob ? kHistGlob : kHistSwa;
    const char* lname  = is_glob ? "Global-NoPE(NVFP4)" : "SWA-2048(BF16)";

    for (int32_t M : test_Ms) {
      // Matched Split-KV count for exact stage comparison AND also test explicit SplitKV-64!
      const int32_t ref_ns = (M <= 16) ? choose_n_splits(M, pos0 + M, !is_glob, 0) : 1;

      // (A) Run 4-Stage PDL Pipeline (matched splits for exact Wave 4 comparison)
      launch_pdl_attn_block_direct<true>(
          W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
          d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
          layer_id, 0, nullptr, pos0, M, /*commit_swa_after=*/false,
          ref_ns, kAttnScale, kRmsEps, s, d_norm_pdl_f32);

      // (B) Unfused Wave 4 attention+gate+residual+RMSNorm Reference (same QKV & sequential-K O_proj
      //     to isolate attention+gate+residual+RMSNorm error to < 1e-5, PLUS Wave 4 TMA QKVGate cos audit!)
      glimmer_tma::gemm_nvfp4_w4a16_best(
          W_qkvg, (M == 1) ? nullptr : d_x_bf16, M, &tma_f16_ws, d_qkvg_ref, nullptr, s, 1.0f, d_x_f16);
      launch_fused_qknorm_rope_kvstore_packed(
          pdl_ws.d_qkvg, d_qrot_ref, kv_ref, layer_id, 0, nullptr, pos0, M,
          (!is_glob && M > 1) ? d_swa_stage_ref : nullptr, s);
      launch_glimmer_attention_gated(
          d_qrot_ref, pdl_ws.d_qkvg + kQkvDim, kQkvGateDim, d_attn_ref, kv_ref, ref_attn_ws,
          layer_id, 0, nullptr, pos0, M,
          (!is_glob && M > 1) ? d_swa_stage_ref : nullptr, /*commit_swa_after=*/false,
          kAttnScale, ref_ns, s, d_attn_f16_ref);
      // Unfused Wave 4 O_proj (matching sequential K-order via Stage 3 POSTNORM_SUB_SUMSQ or k_persist_w4a16)
      // plus separate Wave 4 residual add + Wave 4 k_glimmer_rmsnorm!
      launch_stage3_oproj_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
          W_o, d_attn_f16_ref, nullptr, d_sub_ref, pdl_ws.d_partial_sum_sq, M, s);
      const int64_t n_el = static_cast<int64_t>(M) * kHidden;
      k_unfused_residual_add_bf16<<<static_cast<uint32_t>((n_el + 255) / 256), 256, 0, s>>>(
          d_res_in, d_sub_ref, d_res_ref, n_el);
      launch_rmsnorm_centered(d_res_ref, d_w_pre, d_norm_ref, M, kHidden, kRmsEps, s, nullptr);
      k_wave4_rmsnorm_centered_f32<<<dim3(M), dim3(256), 0, s>>>(
          d_res_ref, d_w_pre, d_norm_w4_f32, M, kHidden, kRmsEps);

      // (C) Standalone Deterministic RMSNorm Oracle on d_res_pdl (must be 0 ULP vs Stage 4!)
      k_det_rmsnorm_standalone<NormMode::CENTERED><<<dim3(M), dim3(128), 0, s>>>(
          d_res_pdl, d_w_pre, d_norm_det, d_norm_det_f32, M, kHidden, kRmsEps);
      CHECK_CUDA(cudaStreamSynchronize(s));

      std::vector<__nv_bfloat16> h_norm_pdl(n_el), h_norm_ref(n_el), h_norm_det(n_el);
      std::vector<__nv_bfloat16> h_res_pdl(n_el), h_res_ref(n_el);
      std::vector<__nv_bfloat16> h_qkvg_pdl(static_cast<size_t>(M) * kQkvGateDim);
      std::vector<__nv_bfloat16> h_qkvg_ref(static_cast<size_t>(M) * kQkvGateDim);
      std::vector<__nv_bfloat16> h_attn_pdl(static_cast<size_t>(M) * kQDim);
      std::vector<__nv_bfloat16> h_attn_ref(static_cast<size_t>(M) * kQDim);
      std::vector<float> h_pdl_f32(n_el), h_det_f32(n_el), h_w4_f32(n_el);
      CHECK_CUDA(cudaMemcpy(h_norm_pdl.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_norm_ref.data(), d_norm_ref, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_norm_det.data(), d_norm_det, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_res_pdl.data(),  d_res_pdl,  n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_res_ref.data(),  d_res_ref,  n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_qkvg_pdl.data(), pdl_ws.d_qkvg, h_qkvg_pdl.size() * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_qkvg_ref.data(), d_qkvg_ref,    h_qkvg_ref.size() * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_attn_pdl.data(), pdl_ws.d_attn_out, h_attn_pdl.size() * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_attn_ref.data(), d_attn_ref, h_attn_ref.size() * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_pdl_f32.data(),  d_norm_pdl_f32, n_el * 4, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_det_f32.data(),  d_norm_det_f32, n_el * 4, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_w4_f32.data(),   d_norm_w4_f32,  n_el * 4, cudaMemcpyDeviceToHost));

      const ParityStats st_qkvg  = compare_bf16(h_qkvg_pdl, h_qkvg_ref);
      const ParityStats st_attn  = compare_bf16(h_attn_pdl, h_attn_ref);
      const ParityStats st_res   = compare_bf16(h_res_pdl,  h_res_ref);
      const ParityStats st_w4    = compare_bf16(h_norm_pdl, h_norm_ref);
      const ParityStats st_w4f32 = compare_f32(h_pdl_f32,   h_w4_f32);
      const ParityStats st_det   = compare_bf16(h_norm_pdl, h_norm_det);
      const ParityStats st_df32  = compare_f32(h_pdl_f32,   h_det_f32);

      // (D) Also verify SplitKV-64 (128 CTAs for M=1, 16 splits=128 CTAs M=16, 8 splits=128 CTAs M=32)
      const int32_t split64_ns = (M == 1) ? 64 : ((M == 16) ? 16 : 8);
      launch_pdl_attn_block_direct<true>(
          W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
          d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
          layer_id, 0, nullptr, pos0, M, /*commit_swa_after=*/false,
          split64_ns, kAttnScale, kRmsEps, s, d_norm_pdl_f32);
      CHECK_CUDA(cudaStreamSynchronize(s));
      std::vector<__nv_bfloat16> h_norm_sp64(n_el);
      CHECK_CUDA(cudaMemcpy(h_norm_sp64.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));
      const ParityStats st_sp64 = compare_bf16(h_norm_sp64, h_norm_ref);

      // (E) Full Glimmer PostNorm+Res+PreNorm mode parity vs Wave 4 k_fused_postnorm_res_prenorm
      launch_fused_postnorm_res_prenorm(
          d_sub_ref, d_res_in, d_w_post, d_w_pre, d_res_ref, d_norm_ref,
          M, kHidden, kPostNormEps, kRmsEps, true, s);
      launch_pdl_attn_block_glimmer<true>(
          W_qkvg, W_o, d_x_f16, d_res_in, d_w_post, d_w_pre,
          d_sub_pdl, d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
          layer_id, 0, nullptr, pos0, M, /*commit_swa_after=*/false,
          ref_ns, kAttnScale, kPostNormEps, kRmsEps, s);
      CHECK_CUDA(cudaStreamSynchronize(s));
      std::vector<__nv_bfloat16> h_glim_pdl(n_el), h_glim_ref(n_el);
      CHECK_CUDA(cudaMemcpy(h_glim_pdl.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_glim_ref.data(), d_norm_ref, n_el * 2, cudaMemcpyDeviceToHost));
      const ParityStats st_glim = compare_bf16(h_glim_pdl, h_glim_ref);

      std::printf(
          "  %-18s M=%2d | QKV_TMA cos=%.8f | Attn ulp=%d | Res ulp=%d | W4 cos=%.8f f32_max=%.2e (bf16_ulp=%d) | "
          "Stage4 vs DetRMS ulp=%d (f32=%.2e) | SplitKV-%2d cos=%.8f | GlimPostPre cos=%.8f\n",
          lname, M,
          st_qkvg.cos_sim, st_attn.max_ulp, st_res.max_ulp,
          st_w4.cos_sim, st_w4f32.max_abs_err, st_w4.max_ulp,
          st_det.max_ulp, st_df32.max_abs_err,
          split64_ns, st_sp64.cos_sim,
          st_glim.cos_sim);

      ASSERT_TRUE(st_qkvg.cos_sim  >= 0.999999, "QKVGate vs Wave 4 TMA cos < 0.999999");
      ASSERT_TRUE(st_attn.cos_sim  >= 0.999999, "Attn+Gate cos < 0.999999");
      ASSERT_TRUE(st_w4.cos_sim    >= 0.999999, "Direct vs Wave 4 cos < 0.999999");
      ASSERT_TRUE(st_w4f32.max_abs_err < 1e-5,  "Direct vs Wave 4 FP32 max_abs_err >= 1e-5 (got %.3e)", st_w4f32.max_abs_err);
      ASSERT_TRUE(st_det.max_ulp   == 0 && st_df32.max_ulp == 0,
                  "Stage 4 vs standalone det RMSNorm NOT 0 ULP! bf16_ulp=%d f32_ulp=%d",
                  st_det.max_ulp, st_df32.max_ulp);
      ASSERT_TRUE(st_sp64.cos_sim  >= 0.999999, "SplitKV-64 cos < 0.999999");
      ASSERT_TRUE(st_glim.cos_sim  >= 0.999999, "Glimmer PostNorm+Res+PreNorm cos < 0.999999");
    }
  }
  std::printf("  PASS: All M in {1, 16, 32} SWA+Global parity gates & 0-ULP RMSNorm passed!\n\n");

  // ---------------------------------------------------------------------------
  // 3. Stage 3 Down_proj (W4A4 [6656, 19968]) + Stage 4 1-Wave PDL RMSNorm 0-ULP
  // ---------------------------------------------------------------------------
  std::printf("[3/5] Stage 3 Down_proj (W4A4) Fused Res+SumSq + Stage 4 1-Wave RMSNorm Parity...\n");
  Nvfp4ActMatrix x_inter_nv{};
  x_inter_nv.M     = max_M;
  x_inter_nv.K     = GLIMMER_INTERMEDIATE_SIZE;
  x_inter_nv.K_pad = (GLIMMER_INTERMEDIATE_SIZE + 127) & ~127;
  CHECK_CUDA(cudaMalloc(&x_inter_nv.q,  static_cast<size_t>(max_M) * (x_inter_nv.K_pad >> 1)));
  CHECK_CUDA(cudaMalloc(&x_inter_nv.sc, static_cast<size_t>(max_M) * (x_inter_nv.K_pad >> 4)));
  CHECK_CUDA(cudaMalloc(&x_inter_nv.s2, static_cast<size_t>(max_M) * sizeof(float)));
  __nv_bfloat16* d_mlp_in = nullptr;
  CHECK_CUDA(cudaMalloc(&d_mlp_in, static_cast<size_t>(max_M) * GLIMMER_INTERMEDIATE_SIZE * sizeof(__nv_bfloat16)));
  std::vector<__nv_bfloat16> h_mlp(static_cast<size_t>(max_M) * GLIMMER_INTERMEDIATE_SIZE);
  for (size_t i = 0; i < h_mlp.size(); ++i) h_mlp[i] = __float2bfloat16_rn(det_f32(st, 0.6f));
  CHECK_CUDA(cudaMemcpy(d_mlp_in, h_mlp.data(), h_mlp.size() * 2, cudaMemcpyHostToDevice));
  glimmer_tc::quantize_bf16_to_nvfp4(d_mlp_in, max_M, GLIMMER_INTERMEDIATE_SIZE, 0.0f, x_inter_nv, s);
  CHECK_CUDA(cudaStreamSynchronize(s));

  for (int32_t M : test_Ms) {
    const int64_t n_el = static_cast<int64_t>(M) * kHidden;
    // Unfused Wave 4 W4A4 Down_proj + Residual + RMSNorm
    glimmer_tma::gemm_nvfp4_w4a4_fast(W_down, x_inter_nv, M, d_sub_ref, nullptr, s, 1.0f);
    k_unfused_residual_add_bf16<<<static_cast<uint32_t>((n_el + 255) / 256), 256, 0, s>>>(
        d_res_in, d_sub_ref, d_res_ref, n_el);
    launch_rmsnorm_centered(d_res_ref, d_w_pre, d_norm_ref, M, kHidden, kRmsEps, s, nullptr);

    // PDL Stage 3 Down_proj (fused residual + partial_sum_sq) + Stage 4 1-Wave PDL RMSNorm
    launch_stage3_downproj_w4a4_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>(
        W_down, x_inter_nv, d_res_in, d_res_pdl, pdl_ws.d_partial_sum_sq, M, s, 1.0f);
    launch_stage4_rmsnorm_1wave<NormMode::CENTERED, true>(
        d_res_pdl, d_w_pre, pdl_ws.d_partial_sum_sq, d_norm_pdl, d_next_f16,
        M, kHidden, kRmsEps, s, d_norm_pdl_f32);
    k_det_rmsnorm_standalone<NormMode::CENTERED><<<dim3(M), dim3(128), 0, s>>>(
        d_res_pdl, d_w_pre, d_norm_det, d_norm_det_f32, M, kHidden, kRmsEps);
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> h_p(n_el), h_r(n_el), h_d(n_el);
    std::vector<float> h_pf(n_el), h_df(n_el);
    CHECK_CUDA(cudaMemcpy(h_p.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_r.data(), d_norm_ref, n_el * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_d.data(), d_norm_det, n_el * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_pf.data(), d_norm_pdl_f32, n_el * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_df.data(), d_norm_det_f32, n_el * 4, cudaMemcpyDeviceToHost));
    const ParityStats st_w4  = compare_bf16(h_p, h_r);
    const ParityStats st_det = compare_bf16(h_p, h_d);
    const ParityStats st_f32 = compare_f32(h_pf, h_df);
    std::printf("  Down_proj(W4A4)+RMSNorm M=%2d | vs Wave4 cos=%.8f max=%.2e | vs DetRMSNorm max_ulp=%d (f32=%.2e)\n",
                M, st_w4.cos_sim, st_w4.max_abs_err, st_det.max_ulp, st_f32.max_abs_err);
    ASSERT_TRUE(st_w4.cos_sim >= 0.999999, "Down_proj W4A4 vs Wave4 cos < 0.999999");
    ASSERT_TRUE(st_det.max_ulp == 0 && st_f32.max_ulp == 0, "Down_proj Stage 4 NOT 0 ULP!");
  }
  std::printf("  PASS: Down_proj W4A4 fused residual+sum_sq + 1-wave PDL RMSNorm 0 ULP verified!\n\n");

  // ---------------------------------------------------------------------------
  // 4. CUDA Graph Capture & 0-ULP Replay Verification
  // ---------------------------------------------------------------------------
  std::printf("[4/5] CUDA Graph Capture & Replay Verification (M in {1, 16, 32})...\n");
  for (int32_t M : test_Ms) {
    const int64_t n_el = static_cast<int64_t>(M) * kHidden;
    // Eager reference
    launch_pdl_attn_block_direct<true>(
        W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
        d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
        /*layer_id=*/3, 0, nullptr, kHistGlob, M, false, 0, kAttnScale, kRmsEps, s);
    CHECK_CUDA(cudaStreamSynchronize(s));
    std::vector<__nv_bfloat16> h_eager(n_el);
    CHECK_CUDA(cudaMemcpy(h_eager.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));

    // Capture into CUDA Graph
    CHECK_CUDA(cudaMemsetAsync(d_norm_pdl, 0, n_el * 2, s));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    launch_pdl_attn_block_direct<true>(
        W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
        d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
        /*layer_id=*/3, 0, nullptr, kHistGlob, M, false, 0, kAttnScale, kRmsEps, s);
    CHECK_CUDA(cudaStreamEndCapture(s, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(gexec, s));
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> h_graph(n_el);
    CHECK_CUDA(cudaMemcpy(h_graph.data(), d_norm_pdl, n_el * 2, cudaMemcpyDeviceToHost));
    const ParityStats st_g = compare_bf16(h_graph, h_eager);
    std::printf("  CUDA-Graph Global-NoPE M=%2d | exact_bits=%lld/%lld max_ulp=%d\n",
                M, static_cast<long long>(st_g.exact_bits), static_cast<long long>(st_g.total), st_g.max_ulp);
    ASSERT_TRUE(st_g.max_ulp == 0, "CUDA Graph replay diverged from eager PDL!");
    cudaGraphExecDestroy(gexec);
    cudaGraphDestroy(graph);
  }
  std::printf("  PASS: Full 4-stage PDL pipeline captures cleanly & replays bit-exact (0 ULP)!\n\n");

  // ---------------------------------------------------------------------------
  // 5. Real GB10 Latency Benchmark (us/layer, CUDA-Graphed & Eager)
  // ---------------------------------------------------------------------------
  std::printf("[5/5] Real %s Microsecond/Layer Benchmark (Wave 4 Unfused vs 4-Stage PDL)...\n", prop.name);
  auto bench_graph_us = [&](auto&& fn, int warmup, int iters) -> double {
    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    fn();
    CHECK_CUDA(cudaStreamEndCapture(s, &g));
    CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < warmup; ++i) CHECK_CUDA(cudaGraphLaunch(ge, s));
    CHECK_CUDA(cudaStreamSynchronize(s));
    cudaEvent_t ev0, ev1;
    CHECK_CUDA(cudaEventCreate(&ev0));
    CHECK_CUDA(cudaEventCreate(&ev1));
    CHECK_CUDA(cudaEventRecord(ev0, s));
    for (int i = 0; i < iters; ++i) CHECK_CUDA(cudaGraphLaunch(ge, s));
    CHECK_CUDA(cudaEventRecord(ev1, s));
    CHECK_CUDA(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, ev0, ev1));
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
  };

  const int kWarmup = 15;
  const int kIters  = 60;
  std::printf("  %-18s | %-3s | %11s | %11s | %11s | %10s | %9s\n",
              "Layer", "M", "W4_Unf(us)", "PDL_OFF(us)", "PDL_ON(us)", "Saved(us)", "Speedup");
  std::printf("  --------------------------------------------------------------------------------------\n");
  for (int32_t layer_id : test_layers) {
    const bool is_glob = is_global_layer(layer_id);
    const int32_t pos0 = is_glob ? kHistGlob : kHistSwa;
    const char* lname  = is_glob ? "Global-NoPE(2K)" : "SWA-2048(1K)";
    for (int32_t M : test_Ms) {
      const int64_t n_el = static_cast<int64_t>(M) * kHidden;
      const double w4_us = bench_graph_us([&]() {
        glimmer_tma::gemm_nvfp4_w4a16_best(
            W_qkvg, (M == 1) ? nullptr : d_x_bf16, M, &tma_f16_ws, d_qkvg_ref, nullptr, s, 1.0f, d_x_f16);
        launch_fused_qknorm_rope_kvstore_packed(
            d_qkvg_ref, d_qrot_ref, kv_ref, layer_id, 0, nullptr, pos0, M,
            (!is_glob && M > 1) ? d_swa_stage_ref : nullptr, s);
        launch_glimmer_attention_gated(
            d_qrot_ref, d_qkvg_ref + kQkvDim, kQkvGateDim, d_attn_ref, kv_ref, ref_attn_ws,
            layer_id, 0, nullptr, pos0, M,
            (!is_glob && M > 1) ? d_swa_stage_ref : nullptr, false, kAttnScale, 0, s, d_attn_f16_ref);
        glimmer_tma::gemm_nvfp4_w4a16_best(
            W_o, (M == 1) ? nullptr : d_attn_ref, M, &tma_f16_ws, d_sub_ref, nullptr, s, 1.0f, d_attn_f16_ref);
        k_unfused_residual_add_bf16<<<static_cast<uint32_t>((n_el + 255) / 256), 256, 0, s>>>(
            d_res_in, d_sub_ref, d_res_ref, n_el);
        launch_rmsnorm_centered(d_res_ref, d_w_pre, d_norm_ref, M, kHidden, kRmsEps, s, d_next_f16);
      }, kWarmup, kIters);

      const double pdl_off_us = bench_graph_us([&]() {
        launch_pdl_attn_block_direct<false>(
            W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
            d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
            layer_id, 0, nullptr, pos0, M, false, 0, kAttnScale, kRmsEps, s);
      }, kWarmup, kIters);

      const double pdl_on_us = bench_graph_us([&]() {
        launch_pdl_attn_block_direct<true>(
            W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre,
            d_res_pdl, d_norm_pdl, d_next_f16, pdl_ws, kv_pdl,
            layer_id, 0, nullptr, pos0, M, false, 0, kAttnScale, kRmsEps, s);
      }, kWarmup, kIters);

      const double saved = w4_us - pdl_on_us;
      std::printf("  %-18s | %3d | %11.2f | %11.2f | %11.2f | %+10.2f | %8.3fx\n",
                  lname, M, w4_us, pdl_off_us, pdl_on_us, saved, w4_us / pdl_on_us);
    }
  }

  // Isolated Stage-4 1-Wave PDL RMSNorm vs Wave 4 Single-CTA 2-Pass RMSNorm
  std::printf("\n  [Isolated Stage-4 1-Wave PDL RMSNorm vs Wave 4 2-Pass RMSNorm]\n");
  for (int32_t M : test_Ms) {
    const double w4_norm_us = bench_graph_us([&]() {
      launch_rmsnorm_centered(d_res_ref, d_w_pre, d_norm_ref, M, kHidden, kRmsEps, s, d_next_f16);
    }, 30, 200);
    const double pdl_norm_us = bench_graph_us([&]() {
      launch_stage4_rmsnorm_1wave<NormMode::CENTERED, true>(
          d_res_pdl, d_w_pre, pdl_ws.d_partial_sum_sq, d_norm_pdl, d_next_f16,
          M, kHidden, kRmsEps, s);
    }, 30, 200);
    std::printf("    M=%2d: Wave4_2Pass=%.2f us  vs  Stage4_1Wave_PDL=%.2f us  (saved=%+.2f us, %.2fx)\n",
                M, w4_norm_us, pdl_norm_us, w4_norm_us - pdl_norm_us, w4_norm_us / pdl_norm_us);
  }

  // Isolated Down_proj W4A4 + Residual + RMSNorm (Stage 3 + Stage 4)
  std::printf("\n  [Stage 3 Down_proj (W4A4) Fused Res+SumSq + Stage 4 1-Wave PDL RMSNorm]\n");
  for (int32_t M : test_Ms) {
    const int64_t n_el = static_cast<int64_t>(M) * kHidden;
    const double w4_dn_us = bench_graph_us([&]() {
      glimmer_tma::gemm_nvfp4_w4a4_fast(W_down, x_inter_nv, M, d_sub_ref, nullptr, s, 1.0f);
      k_unfused_residual_add_bf16<<<static_cast<uint32_t>((n_el + 255) / 256), 256, 0, s>>>(
          d_res_in, d_sub_ref, d_res_ref, n_el);
      launch_rmsnorm_centered(d_res_ref, d_w_pre, d_norm_ref, M, kHidden, kRmsEps, s, d_next_f16);
    }, kWarmup, kIters);
    const double pdl_dn_us = bench_graph_us([&]() {
      launch_stage3_downproj_w4a4_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, true>(
          W_down, x_inter_nv, d_res_in, d_res_pdl, pdl_ws.d_partial_sum_sq, M, s, 1.0f);
      launch_stage4_rmsnorm_1wave<NormMode::CENTERED, true>(
          d_res_pdl, d_w_pre, pdl_ws.d_partial_sum_sq, d_norm_pdl, d_next_f16,
          M, kHidden, kRmsEps, s);
    }, kWarmup, kIters);
    std::printf("    M=%2d: Wave4_Unfused=%.2f us  vs  Stage3+4_PDL=%.2f us  (saved=%+.2f us, %.3fx)\n",
                M, w4_dn_us, pdl_dn_us, w4_dn_us - pdl_dn_us, w4_dn_us / pdl_dn_us);
  }

  // ---------------------------------------------------------------------------
  // 6. Wave 8 P0/P1 Hardening Regression Suite
  // ---------------------------------------------------------------------------
  std::printf("\n[6/6] Wave 8 P0/P1 Hardening Regression Suite...\n");

  // 6A. Adversarial PDL *d_pos0 RAW-race proof
  {
    int32_t* d_pos_dev = nullptr;
    CHECK_CUDA(cudaMalloc(&d_pos_dev, sizeof(int32_t)));
    for (int32_t layer_id : test_layers) {
      const bool is_glob    = is_global_layer(layer_id);
      const int32_t tgt_pos = is_glob ? kHistGlob : kHistSwa;
      const int32_t race_Ms[2] = {1, 16};
      for (int32_t M : race_Ms) {
        const int32_t fixed_ns = (M == 1) ? 16 : 8;
        // Compute ground truth with immutable host scalar pos0_host = tgt_pos (no PDL)
        CHECK_CUDA(launch_stage1_qkvgate_and_rope<false>(
            W_qkvg, d_x_f16, pdl_ws, kv_pdl, layer_id, 0, nullptr, tgt_pos, M, s));
        CHECK_CUDA(launch_stage2_splitkv64_attn_gate<false>(
            pdl_ws, kv_pdl, layer_id, 0, nullptr, tgt_pos, M, false, fixed_ns, kAttnScale, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        std::vector<__nv_bfloat16> h_qrot_ref(static_cast<size_t>(M) * kQDim);
        std::vector<__nv_bfloat16> h_attn_ref2(static_cast<size_t>(M) * kQDim);
        CHECK_CUDA(cudaMemcpy(h_qrot_ref.data(),  pdl_ws.d_q_rot,    h_qrot_ref.size() * 2,  cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_attn_ref2.data(), pdl_ws.d_attn_out, h_attn_ref2.size() * 2, cudaMemcpyDeviceToHost));

        // Now launch adversarial PDL predecessor that triggers dependents EARLY, spins 300K cycles,
        // and THEN writes *d_pos_dev = tgt_pos (starting from bogus stale *d_pos_dev = 0)!
        const int32_t stale_pos = 0;
        CHECK_CUDA(cudaMemcpyAsync(d_pos_dev, &stale_pos, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        CHECK_CUDA(cudaMemsetAsync(pdl_ws.d_q_rot,    0, h_qrot_ref.size() * 2,  s));
        CHECK_CUDA(cudaMemsetAsync(pdl_ws.d_attn_out, 0, h_attn_ref2.size() * 2, s));

        // Capture Stage 1b RAW-race graph
        cudaGraph_t g1 = nullptr;
        cudaGraphExec_t ge1 = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        k_delayed_pos_writer_pdl<<<1, 32, 0, s>>>(d_pos_dev, tgt_pos, 300000u);
        if (!is_glob) {
          glimmer_attn::BF16Block16KV* swa_ptr = kv_pdl.swa_layer_ptr(0, layer_id);
          glimmer_attn::BF16TokenKV* eff_stage = (M > 1) ? pdl_ws.d_swa_stage : nullptr;
          CHECK_CUDA(glimmer_pdl_attn::ptx::launch_pdl<true>(
              k_pdl_qknorm_rope_kvstore<false, false, true>,
              dim3(M, kHq + kHkv), dim3(64), 0, s,
              pdl_ws.d_qkvg, pdl_ws.d_q_rot, swa_ptr, static_cast<uint8_t*>(nullptr), eff_stage,
              d_pos_dev, /*pos0_host=*/0, M, glimmer_attn::kRopeTheta, kRmsEps));
        } else {
          uint8_t* g_ptr = reinterpret_cast<uint8_t*>(kv_pdl.global_nvfp4_ptr(0, layer_id));
          CHECK_CUDA(glimmer_pdl_attn::ptx::launch_pdl<true>(
              k_pdl_qknorm_rope_kvstore<true, true, true>,
              dim3(M, kHq + kHkv), dim3(64), 0, s,
              pdl_ws.d_qkvg, pdl_ws.d_q_rot, static_cast<glimmer_attn::BF16Block16KV*>(nullptr), g_ptr,
              static_cast<glimmer_attn::BF16TokenKV*>(nullptr),
              d_pos_dev, /*pos0_host=*/0, M, glimmer_attn::kRopeTheta, kRmsEps));
        }
        CHECK_CUDA(cudaStreamEndCapture(s, &g1));
        CHECK_CUDA(cudaGraphInstantiate(&ge1, g1, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(ge1, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        cudaGraphExecDestroy(ge1);
        cudaGraphDestroy(g1);

        // Reset *d_pos_dev = 0 again and capture Stage 2 RAW-race graph!
        CHECK_CUDA(cudaMemcpyAsync(d_pos_dev, &stale_pos, sizeof(int32_t), cudaMemcpyHostToDevice, s));
        cudaGraph_t g2 = nullptr;
        cudaGraphExec_t ge2 = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        k_delayed_pos_writer_pdl<<<1, 32, 0, s>>>(d_pos_dev, tgt_pos, 300000u);
        CHECK_CUDA(launch_stage2_splitkv64_attn_gate<true>(
            pdl_ws, kv_pdl, layer_id, 0, d_pos_dev, /*pos0_host=*/0, M, false, fixed_ns, kAttnScale, s));
        CHECK_CUDA(cudaStreamEndCapture(s, &g2));
        CHECK_CUDA(cudaGraphInstantiate(&ge2, g2, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(ge2, s));
        CHECK_CUDA(cudaStreamSynchronize(s));
        cudaGraphExecDestroy(ge2);
        cudaGraphDestroy(g2);

        std::vector<__nv_bfloat16> h_qrot_got(h_qrot_ref.size());
        std::vector<__nv_bfloat16> h_attn_got(h_attn_ref2.size());
        CHECK_CUDA(cudaMemcpy(h_qrot_got.data(), pdl_ws.d_q_rot,    h_qrot_got.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_attn_got.data(), pdl_ws.d_attn_out, h_attn_got.size() * 2, cudaMemcpyDeviceToHost));
        const ParityStats st_q = compare_bf16(h_qrot_got, h_qrot_ref);
        const ParityStats st_a = compare_bf16(h_attn_got, h_attn_ref2);
        ASSERT_TRUE(st_q.max_ulp == 0 && st_a.max_ulp == 0,
                    "PDL *d_pos0 RAW race detected! layer=%d M=%d q_ulp=%d attn_ulp=%d",
                    layer_id, M, st_q.max_ulp, st_a.max_ulp);
      }
    }
    cudaFree(d_pos_dev);
    std::printf("  [6A] Adversarial PDL *d_pos0 RAW-race test (Stage 1b + Stage 2, SWA+Global, M=1,16): 0 ULP PASS\n");
  }

  // 6B. Stage 4 SMEM s_p[128] overflow, D%64!=0, M>max_M & init(0) bounds rejection
  {
    PdlAttnWorkspace zero_ws{};
    ASSERT_TRUE(!zero_ws.init(0), "PdlAttnWorkspace::init(0) must return false!");
    ASSERT_TRUE((launch_stage4_rmsnorm_1wave<NormMode::CENTERED, true>(
                    d_res_pdl, d_w_pre, pdl_ws.d_partial_sum_sq, d_norm_pdl, nullptr,
                    1, /*D=*/8256, kRmsEps, s) == cudaErrorInvalidValue),
                "Stage 4a must reject D=8256 (>8192 / 128 chunks)!");
    ASSERT_TRUE((launch_stage4_rmsnorm_1wave<NormMode::CENTERED, true>(
                    d_res_pdl, d_w_pre, pdl_ws.d_partial_sum_sq, d_norm_pdl, nullptr,
                    1, /*D=*/6688, kRmsEps, s) == cudaErrorInvalidValue),
                "Stage 4a must reject D=6688 (D %% 64 != 0)!");
    ASSERT_TRUE((launch_stage4_postnorm_res_prenorm_1wave<true, true>(
                    d_sub_pdl, pdl_ws.d_partial_sum_sq, d_res_in, d_w_post, d_w_pre,
                    d_res_pdl, d_norm_pdl, nullptr, 1, /*D=*/8256, kPostNormEps, kRmsEps, s) == cudaErrorInvalidValue),
                "Stage 4b must reject D=8256 (>8192 / 128 chunks)!");
    ASSERT_TRUE(launch_pdl_attn_block_direct<true>(
                    W_qkvg, W_o, d_x_f16, d_res_in, d_w_pre, d_res_pdl, d_norm_pdl, nullptr,
                    pdl_ws, kv_pdl, 0, 0, nullptr, kHistSwa, max_M + 1, false, 0, kAttnScale, kRmsEps, s) == cudaErrorInvalidValue,
                "launch_pdl_attn_block_direct must reject M > ws.max_M!");
    ASSERT_TRUE(launch_pdl_attn_block_glimmer<true>(
                    W_qkvg, W_o, d_x_f16, d_res_in, d_w_post, d_w_pre, d_sub_pdl, d_res_pdl, d_norm_pdl, nullptr,
                    pdl_ws, kv_pdl, 0, 0, nullptr, kHistSwa, 0, false, 0, kAttnScale, kPostNormEps, kRmsEps, s) == cudaErrorInvalidValue,
                "launch_pdl_attn_block_glimmer must reject M == 0!");
    std::printf("  [6B] Stage 4 D>8192 / D%%64!=0, M>ws.max_M, M=0 & init(0) bounds rejection: PASS\n");
  }

  // 6C. Resident s_x K % 256 != 0 (K=384, M=1) over-read & zero-pad safety
  {
    const int32_t N_k = 128, K_k = 384;  // n_k128=3, n_k256=2 (K % 256 == 128 != 0!)
    Nvfp4Matrix W_k384 = make_synth_nvfp4_matrix(N_k, K_k, 0.005f, 9091u, s);
    std::vector<__nv_bfloat16> h_xbf(K_k);
    std::vector<__half> h_xf(K_k);
    uint32_t ks = 9092u;
    for (int i = 0; i < K_k; ++i) {
      const float v = det_f32(ks, 0.6f);
      h_xbf[i] = __float2bfloat16_rn(v);
      h_xf[i]  = __float2half_rn(__bfloat162float(h_xbf[i]));
    }
    __nv_bfloat16 *d_xk_bf = nullptr, *d_yk_bf = nullptr, *d_yk_f16o = nullptr, *d_yk_sk = nullptr;
    __half *d_xk_f16 = nullptr;
    float *d_psq_k = nullptr;
    CHECK_CUDA(cudaMalloc(&d_xk_bf,   K_k * 2));
    CHECK_CUDA(cudaMalloc(&d_xk_f16,  K_k * 2));
    CHECK_CUDA(cudaMalloc(&d_yk_bf,   N_k * 2));
    CHECK_CUDA(cudaMalloc(&d_yk_f16o, N_k * 2));
    CHECK_CUDA(cudaMalloc(&d_yk_sk,   N_k * 2));
    CHECK_CUDA(cudaMalloc(&d_psq_k,   4 * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_xk_bf,  h_xbf.data(), K_k * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xk_f16, h_xf.data(),  K_k * 2, cudaMemcpyHostToDevice));

    CHECK_CUDA(launch_stage3_oproj_bf16_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
        W_k384, d_xk_bf, nullptr, d_yk_bf, d_psq_k, 1, s, 1.0f));
    CHECK_CUDA(launch_stage3_oproj_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
        W_k384, d_xk_f16, nullptr, d_yk_f16o, d_psq_k, 1, s, 1.0f));

    glimmer_streamk::StreamKWorkspace sk_k{};
    CHECK_CUDA(glimmer_streamk::alloc_streamk_workspace(65536, &sk_k));
    glimmer_streamk::SplitKPlan pk{};
    pk.num_groups = 1; pk.num_quadrants = 1; pk.n_k128 = W_k384.n_k128_tiles;
    CHECK_CUDA(glimmer_streamk::gemm_streamk_w4a16<false>(
        W_k384, d_xk_bf, 1, pk, &sk_k, nullptr, d_yk_sk, nullptr, s, 1.0f));
    CHECK_CUDA(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> h_bf(N_k), h_f16o(N_k), h_sk(N_k);
    CHECK_CUDA(cudaMemcpy(h_bf.data(),   d_yk_bf,   N_k * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_f16o.data(), d_yk_f16o, N_k * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sk.data(),   d_yk_sk,   N_k * 2, cudaMemcpyDeviceToHost));
    const ParityStats st_kbf  = compare_bf16(h_bf, h_sk);
    const ParityStats st_kf16 = compare_bf16(h_f16o, h_sk);
    ASSERT_TRUE(st_kbf.max_ulp == 0, "K=384 BF16 resident s_x diverged from Stream-K (ulp=%d)!", st_kbf.max_ulp);
    ASSERT_TRUE(st_kf16.cos_sim >= 0.999999, "K=384 FP16 resident s_x cos=%.8f < 0.999999!", st_kf16.cos_sim);

    glimmer_streamk::free_streamk_workspace(&sk_k);
    free_nvfp4_matrix(&W_k384);
    cudaFree(d_xk_bf); cudaFree(d_xk_f16); cudaFree(d_yk_bf);
    cudaFree(d_yk_f16o); cudaFree(d_yk_sk); cudaFree(d_psq_k);
    std::printf("  [6C] Resident s_x K=384 (K%%256!=0) zero-pad safety (BF16 0 ULP, FP16 cos=%.8f): PASS\n", st_kf16.cos_sim);
  }

  // 6D. In-place residual aliasing safety (res_in == out_bf16 in Stage 3 & res_in == res_out in Stage 4b)
  {
    __nv_bfloat16* d_res_inplace = nullptr;
    __nv_bfloat16* d_norm_inplace = nullptr;
    CHECK_CUDA(cudaMalloc(&d_res_inplace,  h_sz));
    CHECK_CUDA(cudaMalloc(&d_norm_inplace, h_sz));
    const int32_t alias_Ms[2] = {1, 16};
    for (int32_t M : alias_Ms) {
      const size_t n_el = static_cast<size_t>(M) * kHidden;
      // Stage 3 O_proj Direct in-place vs out-of-place
      CHECK_CUDA(launch_stage3_oproj_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, false>(
          W_o, d_attn_f16_ref, d_res_in, d_res_pdl, pdl_ws.d_partial_sum_sq, M, s));
      CHECK_CUDA(cudaMemcpyAsync(d_res_inplace, d_res_in, n_el * 2, cudaMemcpyDeviceToDevice, s));
      CHECK_CUDA(launch_stage3_oproj_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, false>(
          W_o, d_attn_f16_ref, d_res_inplace, d_res_inplace, pdl_ws.d_partial_sum_sq, M, s));
      CHECK_CUDA(cudaStreamSynchronize(s));
      std::vector<__nv_bfloat16> h_oop(n_el), h_inp(n_el);
      CHECK_CUDA(cudaMemcpy(h_oop.data(), d_res_pdl,     n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_inp.data(), d_res_inplace, n_el * 2, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(compare_bf16(h_oop, h_inp).max_ulp == 0, "Stage 3 O_proj in-place alias mismatch M=%d!", M);

      // Stage 3 Down_proj Direct in-place vs out-of-place
      CHECK_CUDA(launch_stage3_downproj_w4a4_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, false>(
          W_down, x_inter_nv, d_res_in, d_res_pdl, pdl_ws.d_partial_sum_sq, M, s));
      CHECK_CUDA(cudaMemcpyAsync(d_res_inplace, d_res_in, n_el * 2, cudaMemcpyDeviceToDevice, s));
      CHECK_CUDA(launch_stage3_downproj_w4a4_res_sumsq<Stage3Mode::DIRECT_RESIDUAL_SUMSQ, false>(
          W_down, x_inter_nv, d_res_inplace, d_res_inplace, pdl_ws.d_partial_sum_sq, M, s));
      CHECK_CUDA(cudaStreamSynchronize(s));
      CHECK_CUDA(cudaMemcpy(h_oop.data(), d_res_pdl,     n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_inp.data(), d_res_inplace, n_el * 2, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(compare_bf16(h_oop, h_inp).max_ulp == 0, "Stage 3 Down_proj in-place alias mismatch M=%d!", M);

      // Stage 4b PostNorm+Res+PreNorm in-place vs out-of-place
      CHECK_CUDA(launch_stage3_oproj_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
          W_o, d_attn_f16_ref, nullptr, d_sub_pdl, pdl_ws.d_partial_sum_sq, M, s));
      CHECK_CUDA(launch_stage4_postnorm_res_prenorm_1wave<true, false>(
          d_sub_pdl, pdl_ws.d_partial_sum_sq, d_res_in, d_w_post, d_w_pre,
          d_res_pdl, d_norm_pdl, nullptr, M, kHidden, kPostNormEps, kRmsEps, s));
      CHECK_CUDA(cudaMemcpyAsync(d_res_inplace, d_res_in, n_el * 2, cudaMemcpyDeviceToDevice, s));
      CHECK_CUDA(launch_stage4_postnorm_res_prenorm_1wave<true, false>(
          d_sub_pdl, pdl_ws.d_partial_sum_sq, d_res_inplace, d_w_post, d_w_pre,
          d_res_inplace, d_norm_inplace, nullptr, M, kHidden, kPostNormEps, kRmsEps, s));
      CHECK_CUDA(cudaStreamSynchronize(s));
      CHECK_CUDA(cudaMemcpy(h_oop.data(), d_res_pdl,     n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_inp.data(), d_res_inplace, n_el * 2, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(compare_bf16(h_oop, h_inp).max_ulp == 0, "Stage 4b res in-place alias mismatch M=%d!", M);
      CHECK_CUDA(cudaMemcpy(h_oop.data(), d_norm_pdl,     n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_inp.data(), d_norm_inplace, n_el * 2, cudaMemcpyDeviceToHost));
      ASSERT_TRUE(compare_bf16(h_oop, h_inp).max_ulp == 0, "Stage 4b norm in-place alias mismatch M=%d!", M);
    }
    cudaFree(d_res_inplace);
    cudaFree(d_norm_inplace);
    std::printf("  [6D] In-place residual aliasing (Stage 3 O/Down + Stage 4b, M=1,16): 0 ULP PASS\n");
  }

  // 6E. Stage 3 Stream-K Canonical Tree 0-ULP Bitwise Parity
  {
    glimmer_streamk::StreamKWorkspace sk_ws{};
    CHECK_CUDA(glimmer_streamk::alloc_streamk_workspace(8ULL * 1024ULL * 1024ULL, &sk_ws));
    const glimmer_streamk::SplitKPlan plan_dn =
        glimmer_streamk::SplitKPlan::canonical_for_shape(kHidden, GLIMMER_INTERMEDIATE_SIZE, 1, true);
    const glimmer_streamk::SplitKPlan plan_o =
        glimmer_streamk::SplitKPlan::canonical_for_shape(kHidden, kQDim, 1, true);

    const int32_t sk_Ms[3] = {1, 16, 32};
    for (int32_t M : sk_Ms) {
      const size_t n_el = static_cast<size_t>(M) * kHidden;
      // (1) Down_proj W4A4 [6656, 19968] (12x1664): Stage 3 vs Stream-K W4A4 -> MUST be 0 ULP!
      CHECK_CUDA(launch_stage3_downproj_w4a4_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
          W_down, x_inter_nv, nullptr, d_sub_pdl, pdl_ws.d_partial_sum_sq, M, s, 1.0f));
      CHECK_CUDA(glimmer_streamk::gemm_streamk_w4a4<false>(
          W_down, x_inter_nv, M, plan_dn, &sk_ws, nullptr, d_sub_ref, nullptr, s, 1.0f));
      CHECK_CUDA(cudaStreamSynchronize(s));
      std::vector<__nv_bfloat16> h_p(n_el), h_r(n_el);
      CHECK_CUDA(cudaMemcpy(h_p.data(), d_sub_pdl, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_r.data(), d_sub_ref, n_el * 2, cudaMemcpyDeviceToHost));
      const ParityStats st_dn = compare_bf16(h_p, h_r);
      ASSERT_TRUE(st_dn.max_ulp == 0 && st_dn.exact_bits == st_dn.total,
                  "Stage 3 Down_proj vs Stream-K W4A4 NOT 0 ULP at M=%d! exact=%lld/%lld max_ulp=%d",
                  M, (long long)st_dn.exact_bits, (long long)st_dn.total, st_dn.max_ulp);

      // (2) O_proj W4A16-BF16 [6656, 4096] (8x512): Stage 3 BF16 vs Stream-K W4A16 -> MUST be 0 ULP!
      CHECK_CUDA(launch_stage3_oproj_bf16_res_sumsq<Stage3Mode::POSTNORM_SUB_SUMSQ, false>(
          W_o, d_attn_ref, nullptr, d_sub_pdl, pdl_ws.d_partial_sum_sq, M, s, 1.0f));
      CHECK_CUDA(glimmer_streamk::gemm_streamk_w4a16<false>(
          W_o, d_attn_ref, M, plan_o, &sk_ws, nullptr, d_sub_ref, nullptr, s, 1.0f));
      CHECK_CUDA(cudaStreamSynchronize(s));
      CHECK_CUDA(cudaMemcpy(h_p.data(), d_sub_pdl, n_el * 2, cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(h_r.data(), d_sub_ref, n_el * 2, cudaMemcpyDeviceToHost));
      const ParityStats st_o = compare_bf16(h_p, h_r);
      ASSERT_TRUE(st_o.max_ulp == 0 && st_o.exact_bits == st_o.total,
                  "Stage 3 O_proj BF16 vs Stream-K W4A16 NOT 0 ULP at M=%d! exact=%lld/%lld max_ulp=%d",
                  M, (long long)st_o.exact_bits, (long long)st_o.total, st_o.max_ulp);
    }
    glimmer_streamk::free_streamk_workspace(&sk_ws);
    std::printf("  [6E] Stage 3 vs Stream-K 0-ULP Bitwise Parity (Down 12x1664 + O_BF16 8x512, M=1,16,32): 0 ULP PASS\n");
  }

  // Cleanup
  free_nvfp4_matrix(&W_qkvg);
  free_nvfp4_matrix(&W_o);
  free_nvfp4_matrix(&W_down);
  pdl_ws.destroy();
  ref_attn_ws.destroy();
  free_w4a16_workspace(&tma_f16_ws);
  kv_pdl.destroy();
  kv_ref.destroy();
  cudaFree(x_inter_nv.q); cudaFree(x_inter_nv.sc); cudaFree(x_inter_nv.s2);
  cudaFree(d_mlp_in);
  cudaFree(d_x_bf16); cudaFree(d_res_in); cudaFree(d_w_post); cudaFree(d_w_pre);
  cudaFree(d_x_f16); cudaFree(d_res_pdl); cudaFree(d_norm_pdl); cudaFree(d_sub_pdl);
  cudaFree(d_res_ref); cudaFree(d_norm_ref); cudaFree(d_sub_ref); cudaFree(d_norm_det);
  cudaFree(d_qkvg_ref); cudaFree(d_qrot_ref); cudaFree(d_attn_ref);
  cudaFree(d_next_f16); cudaFree(d_attn_f16_ref);
  cudaFree(d_norm_pdl_f32); cudaFree(d_norm_det_f32); cudaFree(d_norm_w4_f32); cudaFree(d_swa_stage_ref);
  cudaStreamDestroy(s);

  std::printf("\n[ALL PASS] [A2-3] PDL Tail-Chained Attention Pipeline verified cleanly!\n");
  return 0;
}
