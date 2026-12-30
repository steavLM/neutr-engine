// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_param_graph_locality.cu — Host C++20 + Live CUDA Verification
// for Parameterized Executable Graphs & Locality-Domain SM Partitioning
// =============================================================================
// Dual-mode test suite:
//   1. Host C++20 mode (Mac / CI, zero CUDA headers):
//        g++ -O2 -std=c++20 -x c++ -Wall -Wextra -Wpedantic -Werror
//          -DSTRATA_HOST_ONLY_TEST -Iengines/common
//          tests/common/test_param_graph_locality.cu -o test_host && ./test_host
//   2. Live CUDA GPU mode (sm_86..sm_121a):
//        nvcc -O3 -arch=sm_121a -std=c++20 -Iengines/common
//          tests/common/test_param_graph_locality.cu -o test_gpu && ./test_gpu
// =============================================================================

#include "cuda_cond_graph_compat.cuh"
#include "strata_locality_domain_compat.cuh"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
  ++g_checks;
  if (!cond) {
    ++g_failures;
    std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
  }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// =============================================================================
// Host-Safe Unit Tests (runs on both Host C++20 and Live CUDA builds)
// =============================================================================

void test_host_controller_and_env_logic() {
  using namespace strata::cuda_cond_graph;
  using namespace strata::locality_domain;

  // 1. ParameterizedOverlayGraphController host bookkeeping & tag isolation
  {
    ParameterizedOverlayGraphController ctrl;
    CHECK(ctrl.empty());
    CHECK(ctrl.size() == 0u);

#if !STRATA_HAS_CUDA_PARAM_GRAPH
    int fake_exec_storage = 1;
    int n0 = 10, n1 = 11, n2 = 12, n3 = 13;
    auto fake_exec = static_cast<ParameterizedOverlayGraphController::GraphExec_t>(&fake_exec_storage);
    auto h0 = static_cast<ParameterizedOverlayGraphController::GraphNode_t>(&n0);
    auto h1 = static_cast<ParameterizedOverlayGraphController::GraphNode_t>(&n1);
    auto h2 = static_cast<ParameterizedOverlayGraphController::GraphNode_t>(&n2);
    auto h3 = static_cast<ParameterizedOverlayGraphController::GraphNode_t>(&n3);

    CHECK(!ctrl.add_node(nullptr));
    CHECK(ctrl.add_node(h0, ParameterizedOverlayGraphController::kTagOverlay, true));
    CHECK(!ctrl.add_node(h0, ParameterizedOverlayGraphController::kTagOverlay, true));  // dedup
    ParameterizedOverlayGraphController::GraphNode_t batch[2] = {h1, h2};
    CHECK(ctrl.add_nodes(batch, 2u, ParameterizedOverlayGraphController::kTagOverlay, false) == 2u);
    CHECK(ctrl.add_node(h3, ParameterizedOverlayGraphController::kTagKlAudit, true));

    CHECK(ctrl.size() == 4u);
    CHECK(ctrl.count_nodes() == 4u);
    CHECK(ctrl.count_nodes(ParameterizedOverlayGraphController::kTagOverlay) == 3u);
    CHECK(ctrl.count_nodes(ParameterizedOverlayGraphController::kTagKlAudit) == 1u);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagOverlay) == 1u);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagKlAudit) == 1u);

    // Null exec must fail
    CHECK(ctrl.set_overlay_enabled(nullptr, true) == ParameterizedOverlayGraphController::kInvalidValue);
    CHECK(ctrl.apply_initial_states(nullptr) == ParameterizedOverlayGraphController::kInvalidValue);

    // Enable overlay -> only overlay nodes change, KL audit unchanged
    CHECK(ctrl.set_overlay_enabled(fake_exec, true) == ParameterizedOverlayGraphController::kOk);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagOverlay) == 3u);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagKlAudit) == 1u);

    // Disable KL audit -> overlay nodes stay enabled
    CHECK(ctrl.set_tag_enabled(fake_exec, ParameterizedOverlayGraphController::kTagKlAudit, false) ==
          ParameterizedOverlayGraphController::kOk);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagOverlay) == 3u);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagKlAudit) == 0u);

    // Restore initial states
    CHECK(ctrl.apply_initial_states(fake_exec) == ParameterizedOverlayGraphController::kOk);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagOverlay) == 1u);
    CHECK(ctrl.count_enabled(ParameterizedOverlayGraphController::kTagKlAudit) == 1u);

    // Disable all
    CHECK(ctrl.set_all_enabled(fake_exec, false) == ParameterizedOverlayGraphController::kOk);
    CHECK(ctrl.count_enabled() == 0u);

    ctrl.clear();
    CHECK(ctrl.empty());
#endif
  }

  // 2. SmQuotaEnvConfig parsing & resolution
  {
    auto clear_env = []() {
      unsetenv("STRATA_SM_QUOTA_COUNT");
      unsetenv("STRATA_SM_QUOTA_PCT");
      unsetenv("STRATA_LOCALITY_DOMAIN_ID");
      unsetenv("STRATA_SM_QUOTA_IGNORE_COSCHED");
      unsetenv("STRATA_SM_QUOTA_SUPPLEMENTAL_SMS");
    };
    clear_env();

    SmQuotaEnvConfig cfg = SmQuotaEnvConfig::from_env();
    CHECK(!cfg.requested);
    CHECK(cfg.resolve_target_sms(48) == 0);

    setenv("STRATA_SM_QUOTA_COUNT", "12", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(cfg.requested);
    CHECK(cfg.quota_sm_count == 12);
    CHECK(cfg.resolve_target_sms(48) == 12);
    CHECK(cfg.resolve_target_sms(8) == 8);  // clamped to total_sms

    clear_env();
    setenv("STRATA_SM_QUOTA_PCT", "25", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(cfg.requested);
    CHECK(cfg.resolve_target_sms(48) == 12);

    setenv("STRATA_SM_QUOTA_PCT", "75", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(cfg.resolve_target_sms(48) == 36);

    // Explicit count overrides pct
    setenv("STRATA_SM_QUOTA_COUNT", "16", 1);
    setenv("STRATA_LOCALITY_DOMAIN_ID", "1", 1);
    setenv("STRATA_SM_QUOTA_IGNORE_COSCHED", "true", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(cfg.resolve_target_sms(48) == 16);
    CHECK(cfg.locality_domain == 1);
    CHECK(cfg.ignore_cosched);

    // Domain-only config resolves via probed CUDA 13.5 topology (desktop 170-SM mock)
    clear_env();
    setenv("STRATA_LOCALITY_DOMAIN_ID", "0", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(cfg.requested);
    LocalityDomainTopology mock_topo{};
    mock_topo.total_sms = 170;
    mock_topo.driver_has_locality_domains = true;
    mock_topo.num_locality_domains = 2;
    mock_topo.domain_sm_counts[0] = 85;
    mock_topo.domain_sm_counts[1] = 85;
    CHECK(cfg.resolve_target_sms(170, &mock_topo) == 85);

    // Garbage env values ignored cleanly
    clear_env();
    setenv("STRATA_SM_QUOTA_COUNT", "not_a_number", 1);
    setenv("STRATA_SM_QUOTA_PCT", "NaN", 1);
    cfg = SmQuotaEnvConfig::from_env();
    CHECK(!cfg.requested);

    clear_env();
  }

#if !STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME
  // 3. Host-only stub checks
  {
    CHECK(STRATA_HAS_CUDA_COND_GRAPH == 0);
    CHECK(STRATA_HAS_CUDA_PARAM_GRAPH == 0);
    CHECK(STRATA_HAS_CUDA_135_GRAPH_APIS == 0);
    CHECK(STRATA_HAS_CUDA_LOCALITY_DOMAIN_RUNTIME == 0);

    LocalityDomainTopology topo = LocalityDomainTopology::probe(0);
    CHECK(!topo.driver_has_green_ctx);
    CHECK(!topo.driver_has_locality_domains);
    CHECK(topo.num_locality_domains == 0);

    ProcessSmQuotaPartitioner part;
    StreamHandle_t s = nullptr;
    CHECK(alignof(detail::StrataCuDevResource) == 8u);
    CHECK(!part.try_init_from_env(&s, 0));
    CHECK(s == nullptr);
    CHECK(!part.init(0, 8));
    CHECK(!part.active);
    CHECK(part.effective_sms(170) == 170);
    CHECK(!part.create_aux_stream(nullptr));
    CHECK(!part.create_aux_stream(&s));
    CHECK(s == nullptr);
    // Simulate active quota clamping behavior on host
    part.active = true;
    part.provisioned_sms = 32;
    CHECK(part.effective_sms(170) == 32);
    CHECK(part.effective_sms(16) == 16);
    part.active = false;
    part.provisioned_sms = 0;
  }
#endif
}

// =============================================================================
// Live CUDA GPU Tests
// =============================================================================
#if defined(__CUDACC__) && !defined(STRATA_HOST_ONLY_TEST) && !STRATA_IS_HIP_AMD_ENABLED

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t _ce = (call);                                                  \
    if (_ce != cudaSuccess) {                                                  \
      ++g_failures;                                                            \
      std::fprintf(stderr, "[CUDA FAIL] line %d: %s -> %s (%d)\n",             \
                   __LINE__, #call, cudaGetErrorString(_ce), int(_ce));        \
    }                                                                          \
    ++g_checks;                                                                \
  } while (0)

__global__ void k_copy_base(float* y, const float* x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i];
}

__global__ void k_add_overlay(float* y, const float* delta, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = y[i] + delta[i];
}

__global__ void k_bump_audit(uint32_t* counter) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(counter, 1u);
  }
}

__global__ void k_scale_vec(float* out, const float* in, float alpha, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] * alpha;
}

__global__ void k_vec_add(float* c, const float* a, const float* b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

#if STRATA_HAS_CUDA_COND_GRAPH
__global__ void k_while_init(int32_t* d_iter,
                             float* d_acc,
                             const int32_t* d_target_iters,
                             cudaGraphConditionalHandle handle) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *d_iter = 0;
    *d_acc  = 0.0f;
    cudaGraphSetConditional(handle, (*d_target_iters > 0) ? 1u : 0u);
  }
}

__global__ void k_while_step(int32_t* d_iter,
                             float* d_acc,
                             const int32_t* d_target_iters,
                             cudaGraphConditionalHandle handle) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int32_t next_iter = *d_iter + 1;
    *d_iter = next_iter;
    *d_acc  = *d_acc + static_cast<float>(next_iter) * 1.5f;
    cudaGraphSetConditional(handle, (next_iter < *d_target_iters) ? 1u : 0u);
  }
}

#if STRATA_HAS_CUDA_SWITCH_GRAPH
__global__ void k_switch_dispatch(const uint32_t* d_case_id,
                                  int32_t* d_out,
                                  cudaGraphConditionalHandle handle) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *d_out = -1;
    cudaGraphSetConditional(handle, *d_case_id);
  }
}

__global__ void k_switch_write_case(int32_t* d_out, int32_t val) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    *d_out = val;
  }
}
#endif  // STRATA_HAS_CUDA_SWITCH_GRAPH
#endif  // STRATA_HAS_CUDA_COND_GRAPH

void test_gpu_1_overlay_toggle() {
  using namespace strata::cuda_cond_graph;
  constexpr int N = 4096;
  const size_t bytes = N * sizeof(float);

  std::vector<float> h_x(N), h_delta(N), h_y(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    h_x[i]     = static_cast<float>((i % 97) - 48) * 0.25f;
    h_delta[i] = static_cast<float>((i % 31) + 1) * 0.125f;
  }

  float *d_x = nullptr, *d_delta = nullptr, *d_y = nullptr;
  uint32_t* d_audit = nullptr;
  CUDA_CHECK(cudaMalloc(&d_x, bytes));
  CUDA_CHECK(cudaMalloc(&d_delta, bytes));
  CUDA_CHECK(cudaMalloc(&d_y, bytes));
  CUDA_CHECK(cudaMalloc(&d_audit, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_delta, h_delta.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemset(d_audit, 0, sizeof(uint32_t)));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  ParameterizedOverlayGraphController ctrl;
  cudaGraph_t graph = nullptr;
  const dim3 block(256), grid((N + 255) / 256);

  CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  k_copy_base<<<grid, block, 0, stream>>>(d_y, d_x, N);
  CUDA_CHECK(ctrl.capture_tagged_region(
      stream,
      ParameterizedOverlayGraphController::kTagOverlay,
      [&](cudaStream_t s) { k_add_overlay<<<grid, block, 0, s>>>(d_y, d_delta, N); },
      /*initially_enabled=*/false));
  CUDA_CHECK(ctrl.capture_tagged_region(
      stream,
      ParameterizedOverlayGraphController::kTagKlAudit,
      [&](cudaStream_t s) { k_bump_audit<<<1, 1, 0, s>>>(d_audit); },
      /*initially_enabled=*/false));
  CUDA_CHECK(cudaStreamEndCapture(stream, &graph));

  CHECK(ctrl.count_nodes(ParameterizedOverlayGraphController::kTagOverlay) == 1u);
  CHECK(ctrl.count_nodes(ParameterizedOverlayGraphController::kTagKlAudit) == 1u);

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  CUDA_CHECK(ctrl.apply_initial_states(exec));

  unsigned int en = 99u;
  CUDA_CHECK(graph_exec_get_node_enabled_compat(exec, ctrl.entries()[0].node, &en));
  CHECK(en == 0u);

  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  uint32_t h_audit = 999u;
  CUDA_CHECK(cudaMemcpy(&h_audit, d_audit, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int mismatches_off1 = 0;
  for (int i = 0; i < N; ++i) {
    if (h_y[i] != h_x[i]) ++mismatches_off1;
  }
  CHECK(mismatches_off1 == 0);
  CHECK(h_audit == 0u);

  CUDA_CHECK(ctrl.set_overlay_enabled(exec, true));
  CUDA_CHECK(graph_exec_get_node_enabled_compat(exec, ctrl.entries()[0].node, &en));
  CHECK(en == 1u);
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_audit, d_audit, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int mismatches_on = 0;
  for (int i = 0; i < N; ++i) {
    if (h_y[i] != (h_x[i] + h_delta[i])) ++mismatches_on;
  }
  CHECK(mismatches_on == 0);
  CHECK(h_audit == 0u);

  CUDA_CHECK(ctrl.set_overlay_enabled(exec, false));
  CUDA_CHECK(ctrl.set_tag_enabled(exec, ParameterizedOverlayGraphController::kTagKlAudit, true));
  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, bytes, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(&h_audit, d_audit, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  int mismatches_off2 = 0;
  for (int i = 0; i < N; ++i) {
    if (h_y[i] != h_x[i]) ++mismatches_off2;
  }
  CHECK(mismatches_off2 == 0);
  CHECK(h_audit == 1u);

  for (int i = 0; i < 10; ++i) {
    CUDA_CHECK(ctrl.set_overlay_enabled(exec, (i & 1) != 0));
  }
  constexpr int kToggleIters = 200;
  double min_us = 1e9, max_us = 0.0, sum_us = 0.0;
  for (int i = 0; i < kToggleIters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t ce = ctrl.set_overlay_enabled(exec, (i & 1) != 0);
    auto t1 = std::chrono::steady_clock::now();
    CHECK(ce == cudaSuccess);
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    if (us < min_us) min_us = us;
    if (us > max_us) max_us = us;
    sum_us += us;
  }
  const double avg_us = sum_us / static_cast<double>(kToggleIters);
  std::printf("[TEST 1] Overlay toggle (200 iters): avg=%.3f us, min=%.3f us, max=%.3f us "
              "(0 ULP off/on/off, tag isolation verified)\n",
              avg_us, min_us, max_us);

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_audit));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_delta));
  CUDA_CHECK(cudaFree(d_x));
}

void test_gpu_2_inplace_kernel_params() {
  using namespace strata::cuda_cond_graph;
  constexpr int N = 2048;
  const size_t bytes = N * sizeof(float);

  std::vector<float> h_in(N), h_out(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    h_in[i] = static_cast<float>((i % 64) - 32) * 0.5f;
  }

  float *d_in = nullptr, *d_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_in, bytes));
  CUDA_CHECK(cudaMalloc(&d_out, bytes));
  CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));

  float alpha = 1.0f;
  int n_arg = N;
  void* kargs[4] = {&d_out, &d_in, &alpha, &n_arg};

  cudaKernelNodeParams kp{};
  kp.func           = reinterpret_cast<void*>(k_scale_vec);
  kp.gridDim        = dim3((N + 255) / 256, 1, 1);
  kp.blockDim       = dim3(256, 1, 1);
  kp.sharedMemBytes = 0;
  kp.kernelParams   = kargs;
  kp.extra          = nullptr;

  cudaGraphNode_t k_node = nullptr;
  CUDA_CHECK(cudaGraphAddKernelNode(&k_node, graph, nullptr, 0, &kp));

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  const float alphas[5] = {0.5f, -1.25f, 2.0f, 3.75f, 0.0f};
  for (int a = 0; a < 5; ++a) {
    alpha = alphas[a];
    CUDA_CHECK(graph_exec_set_kernel_params_compat(exec, k_node, &kp));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, bytes, cudaMemcpyDeviceToHost));
    int mismatches = 0;
    for (int i = 0; i < N; ++i) {
      if (h_out[i] != h_in[i] * alpha) ++mismatches;
    }
    CHECK(mismatches == 0);
  }
  std::printf("[TEST 2] In-place kernel params update across 5 alpha values: PASS (0 ULP)\n");

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_in));
}

void test_gpu_3_memcpy_batch_1d() {
  using namespace strata::cuda_cond_graph;
  constexpr size_t kSegs = 8u;
  const size_t seg_bytes[kSegs] = {256u, 512u, 1024u, 768u, 2048u, 1536u, 4096u, 3072u};

  void*       d_dsts[kSegs] = {};
  const void* d_srcs[kSegs] = {};
  void*       d_srcs_mut[kSegs] = {};
  std::vector<std::vector<uint8_t>> h_src(kSegs), h_dst(kSegs);

  for (size_t s = 0u; s < kSegs; ++s) {
    h_src[s].resize(seg_bytes[s]);
    h_dst[s].assign(seg_bytes[s], 0u);
    for (size_t b = 0u; b < seg_bytes[s]; ++b) {
      h_src[s][b] = static_cast<uint8_t>((s * 37u + b * 13u + 7u) & 0xFFu);
    }
    CUDA_CHECK(cudaMalloc(&d_srcs_mut[s], seg_bytes[s]));
    CUDA_CHECK(cudaMalloc(&d_dsts[s], seg_bytes[s]));
    CUDA_CHECK(cudaMemcpy(d_srcs_mut[s], h_src[s].data(), seg_bytes[s], cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_dsts[s], 0, seg_bytes[s]));
    d_srcs[s] = d_srcs_mut[s];
  }

  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));

  cudaGraphNode_t join_node = nullptr;
  CUDA_CHECK(graph_add_memcpy_batch_1d_compat(
      &join_node, graph, nullptr, 0u, d_dsts, d_srcs, seg_bytes, kSegs, cudaMemcpyDeviceToDevice));
  CHECK(join_node != nullptr);

  uint32_t* d_done = nullptr;
  CUDA_CHECK(cudaMalloc(&d_done, sizeof(uint32_t)));
  CUDA_CHECK(cudaMemset(d_done, 0, sizeof(uint32_t)));
  void* m_args[1] = {&d_done};
  cudaKernelNodeParams mp{};
  mp.func         = reinterpret_cast<void*>(k_bump_audit);
  mp.gridDim      = dim3(1, 1, 1);
  mp.blockDim     = dim3(1, 1, 1);
  mp.kernelParams = m_args;
  cudaGraphNode_t marker_node = nullptr;
  CUDA_CHECK(cudaGraphAddKernelNode(&marker_node, graph, &join_node, 1u, &mp));

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  CUDA_CHECK(cudaGraphLaunch(exec, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  size_t total_bytes = 0u;
  int byte_mismatches = 0;
  for (size_t s = 0u; s < kSegs; ++s) {
    CUDA_CHECK(cudaMemcpy(h_dst[s].data(), d_dsts[s], seg_bytes[s], cudaMemcpyDeviceToHost));
    if (std::memcmp(h_dst[s].data(), h_src[s].data(), seg_bytes[s]) != 0) {
      ++byte_mismatches;
    }
    total_bytes += seg_bytes[s];
  }
  uint32_t h_done = 0u;
  CUDA_CHECK(cudaMemcpy(&h_done, d_done, sizeof(uint32_t), cudaMemcpyDeviceToHost));
  CHECK(byte_mismatches == 0);
  CHECK(h_done == 1u);

  std::printf("[TEST 3] Batched 1D D2D memcpy graph (%zu segments, %zu B, cuda135=%d): PASS (bit-exact)\n",
              kSegs, total_bytes, STRATA_HAS_CUDA_135_GRAPH_APIS);

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaFree(d_done));
  for (size_t s = 0u; s < kSegs; ++s) {
    CUDA_CHECK(cudaFree(d_dsts[s]));
    CUDA_CHECK(cudaFree(d_srcs_mut[s]));
  }
}

void test_gpu_4_cond_while_and_switch() {
  using namespace strata::cuda_cond_graph;
#if STRATA_HAS_CUDA_COND_GRAPH
  int32_t *d_iter = nullptr, *d_target = nullptr;
  float* d_acc = nullptr;
  CUDA_CHECK(cudaMalloc(&d_iter, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_target, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_acc, sizeof(float)));

  cudaStream_t main_stream = nullptr, cap_stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

  cudaGraph_t graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&graph, 0));

  CondHandle_t while_handle = 0;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&while_handle, graph, 0u, 0u));

  CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      main_stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  k_while_init<<<1, 1, 0, main_stream>>>(d_iter, d_acc, d_target, while_handle);
  cudaGraphNode_t while_node = nullptr;
  CUDA_CHECK(inject_while_into_capturing_stream(
      main_stream,
      cap_stream,
      while_handle,
      [&](cudaStream_t s) {
        k_while_step<<<1, 1, 0, s>>>(d_iter, d_acc, d_target, while_handle);
      },
      &while_node));
  CHECK(while_node != nullptr);
  cudaGraph_t ended_graph = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(main_stream, &ended_graph));
  CHECK(ended_graph == graph);

  cudaGraphExec_t exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));

  const int32_t test_ns[3] = {1, 3, 5};
  for (int t = 0; t < 3; ++t) {
    const int32_t n = test_ns[t];
    CUDA_CHECK(cudaMemcpyAsync(d_target, &n, sizeof(int32_t), cudaMemcpyHostToDevice, main_stream));
    CUDA_CHECK(cudaGraphLaunch(exec, main_stream));
    CUDA_CHECK(cudaStreamSynchronize(main_stream));

    int32_t h_iter = -1;
    float h_acc = -1.0f;
    CUDA_CHECK(cudaMemcpy(&h_iter, d_iter, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&h_acc, d_acc, sizeof(float), cudaMemcpyDeviceToHost));

    const float expected = 1.5f * static_cast<float>(n * (n + 1) / 2);
    CHECK(h_iter == n);
    CHECK(h_acc == expected);
  }
  std::printf("[TEST 4a] Conditional WHILE graph (N={1,3,5} device-controlled): PASS (exact)\n");

  CUDA_CHECK(cudaGraphExecDestroy(exec));
  CUDA_CHECK(cudaGraphDestroy(graph));
  CUDA_CHECK(cudaFree(d_acc));
  CUDA_CHECK(cudaFree(d_target));
  CUDA_CHECK(cudaFree(d_iter));

#if STRATA_HAS_CUDA_SWITCH_GRAPH
  uint32_t* d_case_id = nullptr;
  int32_t*  d_sw_out  = nullptr;
  CUDA_CHECK(cudaMalloc(&d_case_id, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_sw_out, sizeof(int32_t)));

  cudaGraph_t sw_graph = nullptr;
  CUDA_CHECK(cudaGraphCreate(&sw_graph, 0));
  CondHandle_t sw_handle = 0;
  CUDA_CHECK(cudaGraphConditionalHandleCreate(&sw_handle, sw_graph, 0u, 0u));

  CUDA_CHECK(cudaStreamBeginCaptureToGraph(
      main_stream, sw_graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal));
  k_switch_dispatch<<<1, 1, 0, main_stream>>>(d_case_id, d_sw_out, sw_handle);
  cudaGraphNode_t sw_node = nullptr;
  CUDA_CHECK(inject_switch_into_capturing_stream(
      main_stream,
      cap_stream,
      sw_handle,
      4u,
      [&](unsigned int case_idx, cudaStream_t s) {
        const int32_t val = static_cast<int32_t>((case_idx + 1u) * 100u);
        k_switch_write_case<<<1, 1, 0, s>>>(d_sw_out, val);
      },
      &sw_node));
  CHECK(sw_node != nullptr);
  cudaGraph_t sw_ended = nullptr;
  CUDA_CHECK(cudaStreamEndCapture(main_stream, &sw_ended));
  CHECK(sw_ended == sw_graph);

  cudaGraphExec_t sw_exec = nullptr;
  CUDA_CHECK(cudaGraphInstantiate(&sw_exec, sw_graph, 0));

  for (uint32_t cid = 0u; cid <= 4u; ++cid) {
    CUDA_CHECK(cudaMemcpyAsync(d_case_id, &cid, sizeof(uint32_t), cudaMemcpyHostToDevice, main_stream));
    CUDA_CHECK(cudaGraphLaunch(sw_exec, main_stream));
    CUDA_CHECK(cudaStreamSynchronize(main_stream));
    int32_t h_val = -999;
    CUDA_CHECK(cudaMemcpy(&h_val, d_sw_out, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const int32_t expected = (cid < 4u) ? static_cast<int32_t>((cid + 1u) * 100u) : -1;
    CHECK(h_val == expected);
  }
  std::printf("[TEST 4b] Conditional SWITCH graph (T in {1,2,3,4} + OOB no-op): PASS (exact)\n");

  CUDA_CHECK(cudaGraphExecDestroy(sw_exec));
  CUDA_CHECK(cudaGraphDestroy(sw_graph));
  CUDA_CHECK(cudaFree(d_sw_out));
  CUDA_CHECK(cudaFree(d_case_id));
#endif  // STRATA_HAS_CUDA_SWITCH_GRAPH

  CUDA_CHECK(cudaStreamDestroy(cap_stream));
  CUDA_CHECK(cudaStreamDestroy(main_stream));
#endif  // STRATA_HAS_CUDA_COND_GRAPH
}

void test_gpu_5_locality_domain_and_sm_quota() {
  using namespace strata::locality_domain;

  LocalityDomainTopology topo = LocalityDomainTopology::probe(0);
  std::printf("[TEST 5] Topology probe(0): total_sms=%d, min_part=%d, align=%d, "
              "driver_ver=%d, has_green_ctx=%d, has_locality_domains=%d, num_domains=%d\n",
              topo.total_sms,
              topo.min_sm_partition_size,
              topo.coscheduled_alignment,
              topo.driver_version,
              topo.driver_has_green_ctx ? 1 : 0,
              topo.driver_has_locality_domains ? 1 : 0,
              topo.num_locality_domains);

  CHECK(topo.total_sms > 0);
  CHECK(topo.driver_has_green_ctx);
  CHECK(topo.driver_version >= 12040);

  unsetenv("STRATA_SM_QUOTA_COUNT");
  unsetenv("STRATA_SM_QUOTA_PCT");
  unsetenv("STRATA_LOCALITY_DOMAIN_ID");
  {
    ProcessSmQuotaPartitioner unset_part;
    cudaStream_t untouched = reinterpret_cast<cudaStream_t>(0x1234);
    CHECK(!unset_part.try_init_from_env(&untouched, 0));
    CHECK(!unset_part.active);
    CHECK(untouched == reinterpret_cast<cudaStream_t>(0x1234));
  }

  setenv("STRATA_SM_QUOTA_COUNT", "8", 1);
  unsetenv("STRATA_SM_QUOTA_PCT");
  unsetenv("STRATA_LOCALITY_DOMAIN_ID");

  ProcessSmQuotaPartitioner part;
  cudaStream_t gc_stream = nullptr;
  const bool env_ok = part.try_init_from_env(&gc_stream, 0);
  unsetenv("STRATA_SM_QUOTA_COUNT");

  CHECK(env_ok);
  CHECK(part.active);
  CHECK(gc_stream != nullptr);
  CHECK(part.stream == gc_stream);
  CHECK(part.provisioned_sms >= 8);
  CHECK(part.provisioned_sms < topo.total_sms);
  CHECK(part.provisioned_sms + part.remainder_sms <= topo.total_sms);

  constexpr int N = 4096;
  const size_t bytes = N * sizeof(float);
  std::vector<float> h_a(N), h_b(N), h_c(N, 0.0f);
  for (int i = 0; i < N; ++i) {
    h_a[i] = static_cast<float>(i) * 0.25f;
    h_b[i] = static_cast<float>(N - i) * 0.5f;
  }

  float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, bytes));
  CUDA_CHECK(cudaMalloc(&d_b, bytes));
  CUDA_CHECK(cudaMalloc(&d_c, bytes));
  CUDA_CHECK(cudaMemcpyAsync(d_a, h_a.data(), bytes, cudaMemcpyHostToDevice, gc_stream));
  CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), bytes, cudaMemcpyHostToDevice, gc_stream));

  k_vec_add<<<(N + 255) / 256, 256, 0, gc_stream>>>(d_c, d_a, d_b, N);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpyAsync(h_c.data(), d_c, bytes, cudaMemcpyDeviceToHost, gc_stream));
  CUDA_CHECK(cudaStreamSynchronize(gc_stream));

  int mismatches = 0;
  for (int i = 0; i < N; ++i) {
    if (h_c[i] != (h_a[i] + h_b[i])) ++mismatches;
  }
  CHECK(mismatches == 0);

  CUDA_CHECK(cudaFree(d_c));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_a));

  const int32_t prov_sms = part.provisioned_sms;
  const int32_t rem_sms  = part.remainder_sms;

  part.destroy();
  CHECK(!part.active);
  CHECK(part.stream == nullptr);
  CUDA_CHECK(cudaGetLastError());

  std::printf("[TEST 5] Green Context SM quota (req=8, provisioned=%d/%d SMs, rem=%d): "
              "vec_add PASS (0 ULP) + clean teardown\n",
              prov_sms, topo.total_sms, rem_sms);

  if (topo.total_sms >= 16) {
    ProcessSmQuotaPartitioner fine_part;
    const bool fine_ok = fine_part.init(0, 12, -1, /*ignore_cosched=*/true);
    CHECK(fine_ok);
    CHECK(fine_part.active);
    CHECK(fine_part.stream != nullptr);
    CHECK(fine_part.provisioned_sms >= 12 && fine_part.provisioned_sms < topo.total_sms);
    const int32_t fine_prov = fine_part.provisioned_sms;
    const int32_t fine_rem  = fine_part.remainder_sms;
    CUDA_CHECK(cudaStreamSynchronize(fine_part.stream));
    fine_part.destroy();
    CHECK(!fine_part.active);
    std::printf("[TEST 5b] Fine-grained Green Context quota (req=12, ignore_cosched=1): "
                "provisioned=%d/%d SMs, rem=%d PASS\n",
                fine_prov, topo.total_sms, fine_rem);
  }
}
#endif  // __CUDACC__ && !STRATA_HOST_ONLY_TEST && !STRATA_IS_HIP_AMD_ENABLED

}  // namespace

int main() {
  test_host_controller_and_env_logic();

#if defined(__CUDACC__) && !defined(STRATA_HOST_ONLY_TEST) && !STRATA_IS_HIP_AMD_ENABLED
  test_gpu_1_overlay_toggle();
  test_gpu_2_inplace_kernel_params();
  test_gpu_3_memcpy_batch_1d();
  test_gpu_4_cond_while_and_switch();
  test_gpu_5_locality_domain_and_sm_quota();
#else
  std::printf("[HOST-ONLY] All host C++20 controller, ABI, and SM-quota env checks passed.\n");
#endif

  std::printf("SUMMARY: %d checks, %d failures\n", g_checks, g_failures);
  return (g_failures == 0) ? 0 : 1;
}
