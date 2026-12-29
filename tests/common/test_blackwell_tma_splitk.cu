// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_blackwell_tma_splitk.cu — Verification & Desktop GPU Benchmark
//   for `engines/common/strata_blackwell_tma_splitk.cuh`
//
// Verifies:
//   1. Strict KL0 Guard: `SplitKDispatchPolicy{kl0_deterministic=true, allow_tma_reduce_env=true}`
//      (and env `STRATA_TMA_SPLITK_REDUCE=1`) unconditionally refuses `TMA_2D_REDUCE_ADD`.
//   2. FP64 Numerical Accuracy (< 1e-4 rel-L2) across Glimmer/Qwen4 decode shapes
//      for both `DETERMINISTIC_TWO_STAGE` and `TMA_2D_REDUCE_ADD` (BF16 & FP16).
//   3. Exact 0-bit diff bitwise determinism across 5 repeated launches of
//      `DETERMINISTIC_TWO_STAGE` (split_k > 1).
//   4. Hardware 2-D TMA OOB clipping on partial M and non-multiple-of-BN N tiles
//      with GPU canary guard band (Blackwell `sm_120a` / `sm_121a`).
//   5. CUDA Graph capture & 20x replay for both backends (verifying Memset+TMA
//      graph replay does not accumulate across replays).
//   6. Lightweight interleaved timing: `split_k=1` baseline vs
//      `DETERMINISTIC_TWO_STAGE` (1-wave) vs `TMA_2D_REDUCE_ADD` (1-wave, graphed).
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

#include "strata_blackwell_tma_splitk.cuh"

using namespace strata::blackwell_tma_splitk;

#define TEST_CHECK(expr)                                                     \
  do {                                                                       \
    if (!(expr)) {                                                           \
      std::fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n",               \
                   __FILE__, __LINE__, #expr);                               \
      std::fflush(stderr);                                                   \
      return 1;                                                              \
    }                                                                        \
  } while (0)

#define CK(expr)                                                             \
  do {                                                                       \
    cudaError_t _err = (expr);                                               \
    if (_err != cudaSuccess) {                                               \
      std::fprintf(stderr, "CUDA ERROR at %s:%d: %s (%d)\n",                 \
                   __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
      std::fflush(stderr);                                                   \
      return 1;                                                              \
    }                                                                        \
  } while (0)

// =============================================================================
// Exact FP64 Reference Kernel (0 B spills, high precision reference on GPU)
// =============================================================================
template <typename ElemT>
__global__ __launch_bounds__(256, 2)
void k_ref_gemm_fp64(
    const ElemT* __restrict__ x,
    const ElemT* __restrict__ w,
    double*      __restrict__ out_f64,
    int32_t M,
    int32_t N,
    int32_t K) {
  const int32_t n = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || n >= N) return;

  const ElemT* xr = x + static_cast<size_t>(m) * static_cast<size_t>(K);
  const ElemT* wr = w + static_cast<size_t>(n) * static_cast<size_t>(K);
  double acc = 0.0;
  for (int32_t k = 0; k < K; ++k) {
    double xv, wv;
    if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
      xv = static_cast<double>(__bfloat162float(xr[k]));
      wv = static_cast<double>(__bfloat162float(wr[k]));
    } else {
      xv = static_cast<double>(__half2float(xr[k]));
      wv = static_cast<double>(__half2float(wr[k]));
    }
    acc += xv * wv;
  }
  out_f64[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
}

// =============================================================================
// Host Helpers
// =============================================================================
static inline float deterministic_rand(uint64_t idx, uint64_t seed) noexcept {
  uint64_t x = idx * 0x9E3779B97F4A7C15ULL ^ (seed + 0xBF58476D1CE4E5B9ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= (x >> 31);
  const float u = static_cast<float>(x & 0xFFFFFFu) / static_cast<float>(0x1000000u);
  return (u - 0.5f) * 0.25f;
}

template <typename ElemT>
static inline ElemT host_float_to_elem(float v) noexcept {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    return __float2bfloat16(v);
  } else {
    return __float2half(v);
  }
}

template <typename ElemT>
static inline float host_elem_to_float(ElemT v) noexcept {
  if constexpr (std::is_same_v<ElemT, __nv_bfloat16>) {
    return __bfloat162float(v);
  } else {
    return __half2float(v);
  }
}

struct AccuracyMetrics {
  double rel_l2  = 0.0;
  double max_abs = 0.0;
};

static AccuracyMetrics compute_f32_vs_f64(const std::vector<float>& got,
                                          const std::vector<double>& ref) {
  double num = 0.0, den = 0.0, mx = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
    mx = std::max(mx, std::abs(d));
  }
  AccuracyMetrics m{};
  m.rel_l2  = std::sqrt(num / std::max(den, 1e-30));
  m.max_abs = mx;
  return m;
}

template <typename ElemT>
static AccuracyMetrics compute_elem_vs_f64(const std::vector<ElemT>& got,
                                           const std::vector<double>& ref) {
  double num = 0.0, den = 0.0, mx = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = static_cast<double>(host_elem_to_float(got[i]));
    const double d = g - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
    mx = std::max(mx, std::abs(d));
  }
  AccuracyMetrics m{};
  m.rel_l2  = std::sqrt(num / std::max(den, 1e-30));
  m.max_abs = mx;
  return m;
}

// =============================================================================
// 1. KL0 Guard Policy Tests
// =============================================================================
static int run_kl0_policy_tests() {
  std::printf("\n=== [1] KL0 Determinism Guard & Policy Tests ===\n");

  {
    SplitKDispatchPolicy p{true, true};
    TEST_CHECK(p.resolve_mode(true) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
    TEST_CHECK(p.resolve_mode(false) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
  }
  {
    SplitKDispatchPolicy p{true, false};
    TEST_CHECK(p.resolve_mode(true) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
  }
  {
    SplitKDispatchPolicy p{false, false};
    TEST_CHECK(p.resolve_mode(true) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
  }
  {
    SplitKDispatchPolicy p{false, true};
    TEST_CHECK(p.resolve_mode(false) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
    TEST_CHECK(p.resolve_mode(true) == SplitKReduceMode::TMA_2D_REDUCE_ADD);
  }

  setenv("STRATA_TMA_SPLITK_REDUCE", "1", 1);
  {
    SplitKDispatchPolicy p_kl0 = SplitKDispatchPolicy::from_env(/*kl0_det=*/true);
    TEST_CHECK(p_kl0.kl0_deterministic == true);
    TEST_CHECK(p_kl0.allow_tma_reduce_env == true);
    TEST_CHECK(p_kl0.resolve_mode(true) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);

    SplitKDispatchPolicy p_fast = SplitKDispatchPolicy::from_env(/*kl0_det=*/false);
    TEST_CHECK(p_fast.kl0_deterministic == false);
    TEST_CHECK(p_fast.allow_tma_reduce_env == true);
    TEST_CHECK(p_fast.resolve_mode(true) == SplitKReduceMode::TMA_2D_REDUCE_ADD);
  }
  setenv("STRATA_TMA_SPLITK_REDUCE", "0", 1);
  {
    SplitKDispatchPolicy p_off = SplitKDispatchPolicy::from_env(/*kl0_det=*/false);
    TEST_CHECK(p_off.allow_tma_reduce_env == false);
    TEST_CHECK(p_off.resolve_mode(true) == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
  }
  unsetenv("STRATA_TMA_SPLITK_REDUCE");

  std::printf("[PASS] KL0 guard strictly refuses TMA_2D_REDUCE_ADD whenever kl0_deterministic=true.\n");

  // Validate 1-wave planner across desktop GPUs: GB10 (48 SMs), RTX 4090 (128 SMs), RTX 5090 (170 SMs)
  std::printf("\n=== [1b] Desktop Multi-GPU 1-Wave Split-K Planner (GB10 / RTX 4090 / RTX 5090) ===\n");
  struct PlanCase { int32_t M, N, K; const char* tag; };
  const PlanCase cases[] = {
      {1, 6656, 6656, "O-proj"},
      {1, 4096, 2048, "Q-proj"},
      {1, 3072, 6656, "N=3072"},
      {1,  512, 6656, "GQA-KV"},
  };
  for (const auto& c : cases) {
    const int32_t nt = (c.N + kBN - 1) / kBN;
    const int32_t sk_gb10 = choose_1wave_split_k(c.M, c.N, c.K, 48);
    const int32_t sk_4090 = choose_1wave_split_k(c.M, c.N, c.K, 128);
    const int32_t sk_5090 = choose_1wave_split_k(c.M, c.N, c.K, 170);
    TEST_CHECK(sk_gb10 >= 1 && sk_4090 >= 1 && sk_5090 >= 1);
    std::printf("  %-6s (%d,%4d,%4d) n_tiles=%3d | GB10(48SM): sk=%2d (%3d CTAs) | 4090(128SM): sk=%2d (%3d CTAs) | 5090(170SM): sk=%2d (%3d CTAs)\n",
                c.tag, c.M, c.N, c.K, nt,
                sk_gb10, nt * sk_gb10,
                sk_4090, nt * sk_4090,
                sk_5090, nt * sk_5090);
  }
  return 0;
}

// =============================================================================
// 2. Accuracy, Bitwise Determinism, Canary OOB, CUDA Graph & Benchmark Runner
// =============================================================================
struct BenchShape {
  const char* name;
  int32_t M;
  int32_t N;
  int32_t K;
  bool    is_benchmark;
};

struct TimingRow {
  const char* name;
  int32_t M, N, K;
  int32_t split_k;
  double  bytes_mb;
  size_t  det2_ws_bytes;
  double  min_sk1,      med_sk1,      gbps_sk1;
  double  min_det2,     med_det2,     gbps_det2;
  double  min_tma_bf16, med_tma_bf16, gbps_tma_bf16;
  double  min_tma_f32,  med_tma_f32,  gbps_tma_f32;
};

template <typename ElemT>
static int verify_and_bench_shape(
    const BenchShape& s,
    cudaStream_t stream,
    bool has_tma,
    std::vector<TimingRow>* out_rows) {
  const size_t x_elems = static_cast<size_t>(s.M) * static_cast<size_t>(s.K);
  const size_t w_elems = static_cast<size_t>(s.N) * static_cast<size_t>(s.K);
  const size_t y_elems = static_cast<size_t>(s.M) * static_cast<size_t>(s.N);
  const int32_t sm_cnt = query_device_sm_count();
  const int32_t auto_sk = choose_1wave_split_k(s.M, s.N, s.K, sm_cnt);
  const int32_t det_sk  = std::max<int32_t>(2, auto_sk);

  std::vector<ElemT> h_x(x_elems);
  std::vector<ElemT> h_w(w_elems);
  for (size_t i = 0; i < x_elems; ++i) h_x[i] = host_float_to_elem<ElemT>(deterministic_rand(i, 101ULL));
  for (size_t i = 0; i < w_elems; ++i) h_w[i] = host_float_to_elem<ElemT>(deterministic_rand(i, 202ULL));

  constexpr size_t kCanaryCount = 256;
  constexpr uint32_t kCanaryBits = 0xDEADBEEFu;
  float canary_val = 0.0f;
  std::memcpy(&canary_val, &kCanaryBits, sizeof(float));

  ElemT*  d_x       = nullptr;
  ElemT*  d_w       = nullptr;
  ElemT*  d_y_elem  = nullptr;
  float*  d_y_f32   = nullptr;
  float*  d_ws      = nullptr;
  double* d_ref_f64 = nullptr;

  CK(cudaMalloc(&d_x, x_elems * sizeof(ElemT)));
  CK(cudaMalloc(&d_w, w_elems * sizeof(ElemT)));
  CK(cudaMalloc(&d_y_elem, y_elems * sizeof(ElemT)));
  CK(cudaMalloc(&d_y_f32, (y_elems + kCanaryCount) * sizeof(float)));
  CK(cudaMalloc(&d_ws, static_cast<size_t>(det_sk) * y_elems * sizeof(float)));
  CK(cudaMalloc(&d_ref_f64, y_elems * sizeof(double)));

  CK(cudaMemcpyAsync(d_x, h_x.data(), x_elems * sizeof(ElemT), cudaMemcpyHostToDevice, stream));
  CK(cudaMemcpyAsync(d_w, h_w.data(), w_elems * sizeof(ElemT), cudaMemcpyHostToDevice, stream));

  std::vector<float> h_canary_init(kCanaryCount, canary_val);
  CK(cudaMemcpyAsync(d_y_f32 + y_elems, h_canary_init.data(),
                     kCanaryCount * sizeof(float), cudaMemcpyHostToDevice, stream));

  {
    const dim3 rgrid(static_cast<uint32_t>((s.N + 255) / 256), static_cast<uint32_t>(s.M));
    k_ref_gemm_fp64<ElemT><<<rgrid, 256, 0, stream>>>(d_x, d_w, d_ref_f64, s.M, s.N, s.K);
    CK(cudaGetLastError());
  }
  std::vector<double> h_ref(y_elems);
  CK(cudaMemcpyAsync(h_ref.data(), d_ref_f64, y_elems * sizeof(double), cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));

  for (int32_t n = 0; n < std::min<int32_t>(8, s.N); ++n) {
    double cpu_acc = 0.0;
    for (int32_t k = 0; k < s.K; ++k) {
      cpu_acc += static_cast<double>(host_elem_to_float(h_x[k])) *
                 static_cast<double>(host_elem_to_float(h_w[static_cast<size_t>(n) * s.K + k]));
    }
    TEST_CHECK(std::abs(cpu_acc - h_ref[n]) < 1e-10);
  }

  const SplitKDispatchPolicy pol_kl0_guard{true, true};
  const SplitKDispatchPolicy pol_det{true, false};
  const SplitKDispatchPolicy pol_tma{false, true};

  SplitKLaunchPlan plan_guard{};
  CK(launch_splitk_gemm<ElemT>(
      d_x, d_w, d_y_elem, d_y_f32, d_ws, s.M, s.N, s.K,
      pol_kl0_guard, stream, det_sk, &plan_guard));
  TEST_CHECK(plan_guard.mode == SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
  TEST_CHECK(plan_guard.split_k == det_sk);
  TEST_CHECK(plan_guard.workspace_bytes == static_cast<size_t>(det_sk) * y_elems * sizeof(float));

  std::vector<float> h_det_f32_0(y_elems);
  std::vector<ElemT> h_det_elem_0(y_elems);
  CK(cudaMemcpyAsync(h_det_f32_0.data(), d_y_f32, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CK(cudaMemcpyAsync(h_det_elem_0.data(), d_y_elem, y_elems * sizeof(ElemT), cudaMemcpyDeviceToHost, stream));
  CK(cudaStreamSynchronize(stream));

  const AccuracyMetrics acc_det_f32  = compute_f32_vs_f64(h_det_f32_0, h_ref);
  const AccuracyMetrics acc_det_elem = compute_elem_vs_f64(h_det_elem_0, h_ref);
  TEST_CHECK(acc_det_f32.rel_l2 < 1e-4);

  // 5x Repeated Launch Bitwise Determinism (0-bit diff)
  std::vector<float> h_det_f32_rep(y_elems);
  std::vector<ElemT> h_det_elem_rep(y_elems);
  int bit_diffs = 0;
  for (int rep = 0; rep < 5; ++rep) {
    CK(cudaMemsetAsync(d_y_f32, 0xA5, y_elems * sizeof(float), stream));
    CK(cudaMemsetAsync(d_y_elem, 0x5A, y_elems * sizeof(ElemT), stream));
    CK(launch_splitk_gemm<ElemT>(
        d_x, d_w, d_y_elem, d_y_f32, d_ws, s.M, s.N, s.K,
        pol_det, stream, det_sk, nullptr));
    CK(cudaMemcpyAsync(h_det_f32_rep.data(), d_y_f32, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(h_det_elem_rep.data(), d_y_elem, y_elems * sizeof(ElemT), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    if (std::memcmp(h_det_f32_0.data(), h_det_f32_rep.data(), y_elems * sizeof(float)) != 0) ++bit_diffs;
    if (std::memcmp(h_det_elem_0.data(), h_det_elem_rep.data(), y_elems * sizeof(ElemT)) != 0) ++bit_diffs;
  }
  TEST_CHECK(bit_diffs == 0);

  AccuracyMetrics acc_tma_f32{};
  AccuracyMetrics acc_tma_elem{};
  if (has_tma) {
    SplitKLaunchPlan plan_tma{};
    CK(launch_splitk_gemm<ElemT>(
        d_x, d_w, d_y_elem, d_y_f32, /*d_partials_ws=*/nullptr, s.M, s.N, s.K,
        pol_tma, stream, auto_sk, &plan_tma));
    TEST_CHECK(plan_tma.mode == SplitKReduceMode::TMA_2D_REDUCE_ADD);
    TEST_CHECK(plan_tma.workspace_bytes == 0u);

    std::vector<float> h_tma_f32(y_elems);
    std::vector<ElemT> h_tma_elem(y_elems);
    std::vector<float> h_canary_after(kCanaryCount);
    CK(cudaMemcpyAsync(h_tma_f32.data(), d_y_f32, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(h_tma_elem.data(), d_y_elem, y_elems * sizeof(ElemT), cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(h_canary_after.data(), d_y_f32 + y_elems,
                       kCanaryCount * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));

    acc_tma_f32  = compute_f32_vs_f64(h_tma_f32, h_ref);
    acc_tma_elem = compute_elem_vs_f64(h_tma_elem, h_ref);
    TEST_CHECK(acc_tma_f32.rel_l2 < 1e-4);

    for (size_t i = 0; i < kCanaryCount; ++i) {
      uint32_t bits = 0;
      std::memcpy(&bits, &h_canary_after[i], sizeof(uint32_t));
      TEST_CHECK(bits == kCanaryBits);
    }
  }

  // CUDA Graph Capture + 20x Replay
  auto capture_and_replay = [&](const SplitKDispatchPolicy& pol,
                                int32_t sk,
                                bool want_elem,
                                float* ws_ptr,
                                std::vector<float>& out_f32_after,
                                cudaGraphExec_t* out_exec) -> int {
    cudaGraph_t graph = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CK(launch_splitk_gemm<ElemT>(
        d_x, d_w, want_elem ? d_y_elem : nullptr, d_y_f32, ws_ptr,
        s.M, s.N, s.K, pol, stream, sk, nullptr));
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(out_exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphDestroy(graph));

    for (int r = 0; r < 20; ++r) {
      CK(cudaGraphLaunch(*out_exec, stream));
    }
    CK(cudaMemcpyAsync(out_f32_after.data(), d_y_f32, y_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    return 0;
  };

  cudaGraphExec_t g_det2 = nullptr;
  cudaGraphExec_t g_tma_bf16 = nullptr;
  std::vector<float> h_g_det2(y_elems), h_g_tma(y_elems);
  TEST_CHECK(capture_and_replay(pol_det, auto_sk, true, d_ws, h_g_det2, &g_det2) == 0);
  const AccuracyMetrics acc_g_det2 = compute_f32_vs_f64(h_g_det2, h_ref);
  TEST_CHECK(acc_g_det2.rel_l2 < 1e-4);
  if (det_sk == auto_sk) {
    TEST_CHECK(std::memcmp(h_det_f32_0.data(), h_g_det2.data(), y_elems * sizeof(float)) == 0);
  }
  if (has_tma) {
    TEST_CHECK(capture_and_replay(pol_tma, auto_sk, true, nullptr, h_g_tma, &g_tma_bf16) == 0);
    const AccuracyMetrics acc_g_tma = compute_f32_vs_f64(h_g_tma, h_ref);
    TEST_CHECK(acc_g_tma.rel_l2 < 1e-4);
  }

  std::printf(
      "  [PASS] %-28s (M=%2d, N=%4d, K=%4d) auto_sk=%2d | "
      "DET2 f32 relL2=%.2e (elem=%.2e) 5x_diff=0 | "
      "TMA2D f32 relL2=%.2e (elem=%.2e) canary=%s | Graph20x=OK\n",
      s.name, s.M, s.N, s.K, auto_sk,
      acc_det_f32.rel_l2, acc_det_elem.rel_l2,
      acc_tma_f32.rel_l2, acc_tma_elem.rel_l2,
      has_tma ? "OK" : "SKIP_SM8X");

  if (s.is_benchmark && has_tma && out_rows != nullptr) {
    cudaGraphExec_t g_sk1     = nullptr;
    cudaGraphExec_t g_tma_f32 = nullptr;

    {
      cudaGraph_t graph = nullptr;
      CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CK(launch_splitk_gemm<ElemT>(
          d_x, d_w, d_y_elem, nullptr, nullptr, s.M, s.N, s.K,
          pol_det, stream, /*split_k_override=*/1, nullptr));
      CK(cudaStreamEndCapture(stream, &graph));
      CK(cudaGraphInstantiate(&g_sk1, graph, nullptr, nullptr, 0));
      CK(cudaGraphDestroy(graph));
    }
    {
      cudaGraph_t graph = nullptr;
      CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      CK(launch_splitk_gemm<ElemT>(
          d_x, d_w, nullptr, d_y_f32, nullptr, s.M, s.N, s.K,
          pol_tma, stream, auto_sk, nullptr));
      CK(cudaStreamEndCapture(stream, &graph));
      CK(cudaGraphInstantiate(&g_tma_f32, graph, nullptr, nullptr, 0));
      CK(cudaGraphDestroy(graph));
    }

    constexpr int kWarmup = 5;
    constexpr int kIters  = 20;
    cudaGraphExec_t execs[4] = {g_sk1, g_det2, g_tma_bf16, g_tma_f32};
    for (int w = 0; w < kWarmup; ++w) {
      for (int m = 0; m < 4; ++m) {
        CK(cudaGraphLaunch(execs[m], stream));
      }
    }
    CK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    std::vector<double> samples[4];
    for (int m = 0; m < 4; ++m) samples[m].resize(kIters);

    for (int i = 0; i < kIters; ++i) {
      for (int m = 0; m < 4; ++m) {
        const int idx = (m + i) & 3;
        CK(cudaEventRecord(ev0, stream));
        CK(cudaGraphLaunch(execs[idx], stream));
        CK(cudaEventRecord(ev1, stream));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples[idx][i] = static_cast<double>(ms) * 1000.0;
      }
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));

    auto stats = [](std::vector<double>& v, double& out_min, double& out_med) {
      std::sort(v.begin(), v.end());
      out_min = v.front();
      out_med = v[v.size() / 2];
    };

    const double total_bytes = static_cast<double>(w_elems + x_elems + y_elems) * sizeof(ElemT);
    TimingRow row{};
    row.name          = s.name;
    row.M             = s.M;
    row.N             = s.N;
    row.K             = s.K;
    row.split_k       = auto_sk;
    row.bytes_mb      = total_bytes / 1e6;
    row.det2_ws_bytes = required_workspace_bytes(s.M, s.N, auto_sk, SplitKReduceMode::DETERMINISTIC_TWO_STAGE);
    stats(samples[0], row.min_sk1,      row.med_sk1);
    stats(samples[1], row.min_det2,     row.med_det2);
    stats(samples[2], row.min_tma_bf16, row.med_tma_bf16);
    stats(samples[3], row.min_tma_f32,  row.med_tma_f32);
    row.gbps_sk1      = (total_bytes / 1e9) / (row.min_sk1 * 1e-6);
    row.gbps_det2     = (total_bytes / 1e9) / (row.min_det2 * 1e-6);
    row.gbps_tma_bf16 = (total_bytes / 1e9) / (row.min_tma_bf16 * 1e-6);
    row.gbps_tma_f32  = (total_bytes / 1e9) / (row.min_tma_f32 * 1e-6);
    out_rows->push_back(row);

    CK(cudaGraphExecDestroy(g_sk1));
    CK(cudaGraphExecDestroy(g_tma_f32));
  }

  CK(cudaGraphExecDestroy(g_det2));
  if (g_tma_bf16 != nullptr) CK(cudaGraphExecDestroy(g_tma_bf16));
  CK(cudaFree(d_ref_f64));
  CK(cudaFree(d_ws));
  CK(cudaFree(d_y_f32));
  CK(cudaFree(d_y_elem));
  CK(cudaFree(d_w));
  CK(cudaFree(d_x));
  return 0;
}

int main() {
  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, dev));
  const bool has_tma = device_supports_tma_reduce(dev);
  std::printf("Device: %s (sm_%d%d, %d SMs, L2=%.1f MiB, TMA_2D_REDUCE=%s)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount,
              static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
              has_tma ? "YES" : "NO");

  if (run_kl0_policy_tests() != 0) return 1;

  cudaStream_t stream = nullptr;
  CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  std::printf("\n=== [2] Accuracy, 5x Bitwise Determinism, OOB Canary & CUDA Graph 20x ===\n");
  const BenchShape bf16_shapes[] = {
      {"Glimmer O-proj M=1",        1, 6656, 6656, true},
      {"Qwen4/Glimmer Q-proj M=1",  1, 4096, 2048, true},
      {"Glimmer SpecVerify M=4",    4, 6656, 6656, true},
      {"Non-Pow2 N=3072 M=1",       1, 3072, 6656, true},
      {"GQA K/V-proj N=512 M=1",    1,  512, 6656, true},
      {"OOB Partial M=3,N=3020",    3, 3020, 6656, false},
  };

  std::vector<TimingRow> rows;
  for (const auto& s : bf16_shapes) {
    if (verify_and_bench_shape<__nv_bfloat16>(s, stream, has_tma, &rows) != 0) {
      return 1;
    }
  }

  {
    const BenchShape fp16_shape{"FP16 Sanity Q-proj M=4", 4, 4096, 2048, false};
    if (verify_and_bench_shape<__half>(fp16_shape, stream, has_tma, nullptr) != 0) {
      return 1;
    }
  }

  if (!rows.empty()) {
    std::printf("\n=== [3] Live %s (sm_%d%d, %d SMs) Interleaved CUDA-Graphed Timing (BF16) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    std::printf("  Note: Interleaved 20x rounds; min=cleanest window, med=median; TMA2D workspace=0 B.\n");
    std::printf("%-16s | %2s | %6s | %6s | %23s | %23s | %23s | %23s\n",
                "Shape (M,N,K)", "SK", "DataMB", "DET2WS",
                "SK=1 Baseline (min/med)", "DET2 1-Wave (min/med)",
                "TMA2D+Cast (min/med)", "TMA2D FP32 (min/med)");
    std::printf("-----------------+----+--------+--------+-------------------------+-------------------------+-------------------------+-------------------------\n");
    for (const auto& r : rows) {
      char label[32];
      std::snprintf(label, sizeof(label), "(%d,%d,%d)", r.M, r.N, r.K);
      std::printf("%-16s | %2d | %6.2f | %4zuKB | %5.1f/%5.1fus %5.1fGBs | %5.1f/%5.1fus %5.1fGBs | %5.1f/%5.1fus %5.1fGBs | %5.1f/%5.1fus %5.1fGBs\n",
                  label, r.split_k, r.bytes_mb, r.det2_ws_bytes / 1024u,
                  r.min_sk1,      r.med_sk1,      r.gbps_sk1,
                  r.min_det2,     r.med_det2,     r.gbps_det2,
                  r.min_tma_bf16, r.med_tma_bf16, r.gbps_tma_bf16,
                  r.min_tma_f32,  r.med_tma_f32,  r.gbps_tma_f32);
    }
  }
  std::printf("\nALL CHECKS PASSED\n");

  CK(cudaStreamDestroy(stream));
  return 0;
}
