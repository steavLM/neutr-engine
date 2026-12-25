// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_tp_comm.cu — Standalone 104-AllReduce Microbenchmark for
//                           4x RTX 5090 PCIe Gen5 (PINNED_ZC vs NCCL, FP32 vs BF16,
//                           CTA sweep 1..32, CUDA-Graphed 104-call replay!)
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_cabi.h"
#include "glimmer_safetensors.h"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_attn_kv.cuh"
#include "strata_glimmer_mixed_batch.cuh"
#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_spec_devloop.cuh"
#include "strata_glimmer_tp.cuh"

static void bench_one(
    int32_t W, const int32_t* devs,
    const char* transport, bool bf16_wire,
    int32_t M, int32_t n_ctas, bool use_graph) {
  setenv("NEUTR_TP_TRANSPORT", transport, 1);
  setenv("NEUTR_TP_AR_BF16", bf16_wire ? "1" : "0", 1);
  setenv("NEUTR_TP_AR_FP32", bf16_wire ? "0" : "1", 1);
  char cbuf[16];
  std::snprintf(cbuf, sizeof(cbuf), "%d", n_ctas);
  setenv("NEUTR_TP_AR_CTAS_SMALL", cbuf, 1);
  setenv("NEUTR_TP_AR_CTAS_LARGE", cbuf, 1);

  glimmer_tp::GlimmerTpComm comm;
  if (!comm.init(W, devs)) {
    std::printf("  [SKIP] TP=%d %s wire=%s M=%d ctas=%d init failed\n",
                W, transport, bf16_wire ? "BF16" : "FP32", M, n_ctas);
    return;
  }
  glimmer_tp::GlimmerTpWorkerPool pool;
  pool.start(W, devs);

  cudaStream_t streams[8]{};
  float* d_in_f32[8]{};
  __nv_bfloat16* d_in_bf16[8]{};
  __nv_bfloat16* d_out_bf16[8]{};
  float* d_nccl_tmp[8]{};
  const size_t elems = static_cast<size_t>(M) * glimmer_tp::kTpHidden;

  pool.run_all([&](int32_t r) {
    cudaStreamCreateWithFlags(&streams[r], cudaStreamNonBlocking);
    cudaMalloc(&d_in_f32[r], elems * sizeof(float));
    cudaMalloc(&d_in_bf16[r], elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out_bf16[r], elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_nccl_tmp[r], elems * sizeof(float));
    cudaMemset(d_in_f32[r], 0, elems * sizeof(float));
    cudaMemset(d_in_bf16[r], 0, elems * sizeof(__nv_bfloat16));
    cudaMemset(d_out_bf16[r], 0, elems * sizeof(__nv_bfloat16));
  });

  constexpr int kCalls = 104;  // 52 layers x 2 AllReduces
  cudaGraph_t graphs[8]{};
  cudaGraphExec_t execs[8]{};

  const bool eff_graph = use_graph && (comm.mode != glimmer_tp::TP_TRANS_NCCL);
  if (eff_graph) {
    pool.run_all([&](int32_t r) {
      cudaStreamBeginCapture(streams[r], cudaStreamCaptureModeThreadLocal);
      for (int c = 0; c < kCalls; ++c) {
        comm.enqueue_allreduce_hidden(
            r, d_in_f32[r], d_in_bf16[r], d_out_bf16[r], d_nccl_tmp[r], M, streams[r]);
      }
      cudaStreamEndCapture(streams[r], &graphs[r]);
      cudaGraphInstantiate(&execs[r], graphs[r], 0);
    });
  }

  auto run_once = [&]() {
    if (eff_graph) {
      pool.run_all([&](int32_t r) { cudaGraphLaunch(execs[r], streams[r]); });
    } else {
      pool.run_all([&](int32_t r) {
        for (int c = 0; c < kCalls; ++c) {
          comm.enqueue_allreduce_hidden(
              r, d_in_f32[r], d_in_bf16[r], d_out_bf16[r], d_nccl_tmp[r], M, streams[r]);
        }
      });
    }
    pool.run_all([&](int32_t r) { cudaStreamSynchronize(streams[r]); });
  };

  for (int w = 0; w < 3; ++w) run_once();

  constexpr int kReps = 20;
  const auto t0 = std::chrono::steady_clock::now();
  for (int rep = 0; rep < kReps; ++rep) run_once();
  const auto t1 = std::chrono::steady_clock::now();
  const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double ms_104   = total_ms / static_cast<double>(kReps);
  const double us_1     = (ms_104 * 1000.0) / static_cast<double>(kCalls);

  std::printf("  TP=%d %-6s wire=%-4s graph=%d M=%2d (%6zu B) ctas=%2d -> %6.2f us/call | %5.2f ms / 104 calls\n",
              W, transport, bf16_wire ? "BF16" : "FP32", eff_graph ? 1 : 0, M,
              elems * (bf16_wire ? 2 : 4), n_ctas, us_1, ms_104);
  std::fflush(stdout);

  pool.run_all([&](int32_t r) {
    if (execs[r])  cudaGraphExecDestroy(execs[r]);
    if (graphs[r]) cudaGraphDestroy(graphs[r]);
    cudaFree(d_in_f32[r]);
    cudaFree(d_in_bf16[r]);
    cudaFree(d_out_bf16[r]);
    cudaFree(d_nccl_tmp[r]);
    cudaStreamDestroy(streams[r]);
  });
  pool.stop();
  comm.destroy();
}

int main() {
  const int32_t d2[2] = {0, 2};
  const int32_t d4[4] = {0, 1, 2, 3};

  std::printf("=== TP=2 (GPUs 0,2 PCIe Gen5 x16-x16) 104-AllReduce Sweep ===\n");
  for (int32_t c : {1, 2, 4, 8})      bench_one(2, d2, "pinned", false, 1,  c, true);
  for (int32_t c : {1, 2, 4, 8})      bench_one(2, d2, "pinned", true,  1,  c, true);
  for (int32_t c : {2, 4, 8, 16, 32}) bench_one(2, d2, "pinned", false, 16, c, true);
  for (int32_t c : {2, 4, 8, 16, 32}) bench_one(2, d2, "pinned", true,  16, c, true);
  bench_one(2, d2, "nccl", false, 1,  1, false);
  bench_one(2, d2, "nccl", true,  1,  1, false);
  bench_one(2, d2, "nccl", false, 16, 1, false);
  bench_one(2, d2, "nccl", true,  16, 1, false);

  std::printf("\n=== TP=4 (GPUs 0,1,2,3) 104-AllReduce Sweep ===\n");
  for (int32_t c : {1, 2, 4, 8})      bench_one(4, d4, "pinned", false, 1,  c, true);
  for (int32_t c : {1, 2, 4, 8})      bench_one(4, d4, "pinned", true,  1,  c, true);
  for (int32_t c : {2, 4, 8, 16, 32}) bench_one(4, d4, "pinned", false, 16, c, true);
  for (int32_t c : {2, 4, 8, 16, 32}) bench_one(4, d4, "pinned", true,  16, c, true);
  bench_one(4, d4, "nccl", false, 1,  1, false);
  bench_one(4, d4, "nccl", true,  1,  1, false);
  bench_one(4, d4, "nccl", false, 16, 1, false);
  bench_one(4, d4, "nccl", true,  16, 1, false);
  return 0;
}
