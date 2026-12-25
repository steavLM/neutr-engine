// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_kivi2_kv.cu — Correctness + Silicon Microbench for
//   KIVI-INT2-g64 (2.50 bpe) and Two-Tier Kept-KV K-Sketch Rescue (tt_sp_h15_r10)
//   Blackwell m16n8k16 FP16 Tensor Core kernels head-to-head vs production
//   glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true> (NVFP4Block16KV).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#include "strata_glimmer_kivi2_kv.cuh"

#define CHECK_CUDA(expr)                                                      \
  do {                                                                        \
    cudaError_t _e = (expr);                                                  \
    if (_e != cudaSuccess) {                                                  \
      fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,           \
              cudaGetErrorString(_e));                                        \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

using namespace glimmer_kivi2;

__global__ void k_pack_nvfp4_from_bf16(
    const __nv_bfloat16* __restrict__ d_k,
    const __nv_bfloat16* __restrict__ d_v,
    glimmer_attn::NVFP4Block16KV* __restrict__ d_out,
    int32_t num_blk16) {
  const int blk = blockIdx.x;
  const int hk  = blockIdx.y;
  const int off = threadIdx.x;  // 0..15
  if (blk >= num_blk16) return;
  const size_t tok = static_cast<size_t>(blk) * 16 + off;
  const size_t base = (tok * kHkv + hk) * kHd;
  auto& ht = d_out[blk].head[hk];
  for (int g = 0; g < kHd / 16; ++g) {
    float kf[16], vf[16];
    for (int i = 0; i < 16; ++i) {
      kf[i] = __bfloat162float(d_k[base + g * 16 + i]);
      vf[i] = __bfloat162float(d_v[base + g * 16 + i]);
    }
    uint2 kq, vq;
    uint8_t ksc, vsc;
    glimmer_attn::quant_block16_nvfp4<false>(kf, 1.0f, kq, ksc);
    glimmer_attn::quant_block16_nvfp4<false>(vf, 1.0f, vq, vsc);
    uint32_t* kdst = reinterpret_cast<uint32_t*>(&ht.k_q[off][g * 8]);
    uint32_t* vdst = reinterpret_cast<uint32_t*>(&ht.v_q[off][g * 8]);
    kdst[0] = kq.x; kdst[1] = kq.y;
    vdst[0] = vq.x; vdst[1] = vq.y;
    ht.k_sc[off][g] = ksc;
    ht.v_sc[off][g] = vsc;
  }
}

__global__ void k_fill_kv_pattern(
    __nv_bfloat16* __restrict__ d_k,
    __nv_bfloat16* __restrict__ d_v,
    size_t n_elems) {
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;
  uint32_t h1 = static_cast<uint32_t>(i) * 2654435761u;
  uint32_t h2 = (static_cast<uint32_t>(i) ^ 0x9E3779B9u) * 2246822519u;
  float fk = (static_cast<float>(int32_t(h1 >> 16) - 32768) / 32768.0f) * 0.25f;
  float fv = (static_cast<float>(int32_t(h2 >> 16) - 32768) / 32768.0f) * 0.25f;
  d_k[i] = __float2bfloat16_rn(fk);
  d_v[i] = __float2bfloat16_rn(fv);
}

static float bench_ms(int warmup, int iters, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_CUDA(cudaDeviceSynchronize());
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  CHECK_CUDA(cudaEventRecord(e0));
  for (int i = 0; i < iters; ++i) fn();
  CHECK_CUDA(cudaEventRecord(e1));
  CHECK_CUDA(cudaEventSynchronize(e1));
  float ms = 0.0f;
  CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  return ms / static_cast<float>(iters);
}

static float bench_cold_ms(uint8_t* d_flush, size_t flush_bytes, int warmup, int iters, const std::function<void()>& fn) {
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  for (int i = 0; i < warmup; ++i) {
    CHECK_CUDA(cudaMemsetAsync(d_flush, i & 255, flush_bytes));
    fn();
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  double sum_ms = 0.0;
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaMemsetAsync(d_flush, (i + 17) & 255, flush_bytes));
    CHECK_CUDA(cudaEventRecord(e0));
    fn();
    CHECK_CUDA(cudaEventRecord(e1));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    sum_ms += ms;
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  return static_cast<float>(sum_ms / double(iters));
}

static void cpu_unpack_kivi2(
    const Kivi2Block64KV& blk, int hk,
    std::vector<float>& k_out, std::vector<float>& v_out) {
  const auto& ht = blk.head[hk];
  k_out.assign(kBlkTok * kHd, 0.0f);
  v_out.assign(kBlkTok * kHd, 0.0f);
  for (int d = 0; d < kHd; ++d) {
    float sc = __half2float(ht.k_scale[d]);
    float zp = __half2float(ht.k_zp[d]);
    for (int sub = 0; sub < kNumSub; ++sub) {
      uint32_t w = ht.k_q[sub][d];
      for (int i = 0; i < kSubTok; ++i) {
        int t = sub * kSubTok + i;
        k_out[t * kHd + d] = static_cast<float>((w >> (2 * i)) & 3u) * sc + zp;
      }
    }
  }
  for (int t = 0; t < kBlkTok; ++t) {
    for (int d = 0; d < kHd; ++d) {
      int g = d >> 6;
      float sc = __half2float(ht.v_scale[t][g]);
      float zp = __half2float(ht.v_zp[t][g]);
      uint32_t w = ht.v_q[t][d >> 4];
      uint32_t q = (w >> ((d & 15) * 2)) & 3u;
      v_out[t * kHd + d] = static_cast<float>(q) * sc + zp;
    }
  }
}

int main() {
  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("[DEVICE] %s sm_%d%d mem=%.1f GiB l2=%d MiB SMs=%d\n",
         prop.name, prop.major, prop.minor,
         prop.totalGlobalMem / double(1ULL << 30),
         prop.l2CacheSize / (1024 * 1024),
         prop.multiProcessorCount);

  // 1. Fail-closed :8085 isolation test
  {
    Kivi2Config bad = Kivi2Config::lossless_8085();
    Kivi2Status st = launch_pack_blk64_from_bf16(bad, nullptr, nullptr, nullptr, 1);
    if (st != KIVI2_ERR_FORBIDDEN_8085) {
      fprintf(stderr, "FAIL: :8085 default did not fail closed (got %d)\n", int(st));
      return 1;
    }
    Kivi2Config bad_hash = Kivi2Config::superluminal_8086(0ULL);
    if (bad_hash.validate() != KIVI2_ERR_FORBIDDEN_8085) {
      fprintf(stderr, "FAIL: zero commit_hash did not fail closed\n");
      return 1;
    }
    printf("[PASS] :8085 fail-closed isolation verified\n");
  }

  // 2. Correctness check at N = 4096 (64 blocks of 64) for scalar AND TC kernels
  const Kivi2Config cfg = Kivi2Config::superluminal_8086(0x4A32563253494CULL);
  const int N_chk = 4096;
  const int B64_chk = N_chk / 64;
  const int B16_chk = N_chk / 16;
  std::mt19937 rng(20261222);
  std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt(128.0f));

  std::vector<__nv_bfloat16> h_k(N_chk * kHkv * kHd), h_v(N_chk * kHkv * kHd);
  std::vector<__half> h_q(kHq * kHd), h_gate(kHq * kHd);
  std::vector<__nv_bfloat16> h_q_bf(kHq * kHd), h_gate_bf(kHq * kHd);
  for (auto& x : h_k) x = __float2bfloat16_rn(nd(rng));
  for (auto& x : h_v) x = __float2bfloat16_rn(nd(rng));
  for (size_t i = 0; i < h_q.size(); ++i) {
    float qf = nd(rng) * 2.0f;
    h_q[i] = __float2half_rn(qf);
    h_q_bf[i] = __float2bfloat16_rn(__half2float(h_q[i]));
  }
  for (size_t i = 0; i < h_gate.size(); ++i) {
    float gf = nd(rng);
    h_gate[i] = __float2half_rn(gf);
    h_gate_bf[i] = __float2bfloat16_rn(__half2float(h_gate[i]));
  }

  __nv_bfloat16 *d_k, *d_v, *d_q_bf, *d_gate_bf, *d_out_bf, *d_out_bf_ref;
  __half *d_q, *d_gate;
  Kivi2Block64KV* d_k2;
  glimmer_attn::NVFP4Block16KV* d_nv_chk;
  float *d_po, *d_pm, *d_pl, *d_out, *d_scores, *d_scores_tc;
  int32_t *d_sel_all, *d_cnt_all;
  const int max_sp = 340;
  CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_gate, h_gate.size() * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_q_bf, h_q_bf.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_gate_bf, h_gate_bf.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_out_bf, kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_out_bf_ref, kHq * kHd * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_k2, B64_chk * sizeof(Kivi2Block64KV)));
  CHECK_CUDA(cudaMalloc(&d_nv_chk, B16_chk * sizeof(glimmer_attn::NVFP4Block16KV)));
  CHECK_CUDA(cudaMalloc(&d_po, max_sp * kHq * kHd * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_pm, max_sp * kHq * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_pl, max_sp * kHq * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_out, kHq * kHd * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores, kHkv * N_chk * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_scores_tc, kHkv * N_chk * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sel_all, kHkv * N_chk * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_cnt_all, kHkv * sizeof(int32_t)));

  CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_q_bf, h_q_bf.data(), h_q_bf.size() * 2, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_gate_bf, h_gate_bf.data(), h_gate_bf.size() * 2, cudaMemcpyHostToDevice));

  Kivi2Status pst = launch_pack_blk64_from_bf16(cfg, d_k, d_v, d_k2, B64_chk);
  k_pack_nvfp4_from_bf16<<<dim3(B16_chk, kHkv), 16>>>(d_k, d_v, d_nv_chk, B16_chk);
  CHECK_CUDA(cudaDeviceSynchronize());
  if (pst != KIVI2_OK) { fprintf(stderr, "pack failed %d\n", int(pst)); return 1; }

  // 2a. Scalar KIVI-2 parity vs exact CPU unpack
  Kivi2Status ast = launch_kivi2_attn_decode(cfg, d_k2, d_q, d_gate, d_po, d_pm, d_pl, d_out, B64_chk, 16);
  CHECK_CUDA(cudaDeviceSynchronize());
  if (ast != KIVI2_OK) { fprintf(stderr, "attn failed %d\n", int(ast)); return 1; }
  k_kivi2_ksketch_score_all<<<dim3(B64_chk, kHkv), 128>>>(d_k2, d_q, d_scores, B64_chk, cfg.attn_scale);
  CHECK_CUDA(cudaDeviceSynchronize());

  // 2b. TC KIVI-2 + TC K-sketch
  k_kivi2_tc_attn_decode_splitk<<<dim3(16, kHkv), 128>>>(
      d_q_bf, d_k2, d_pm, d_pl, d_po, B64_chk, 16, cfg.attn_scale);
  glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
      d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, 16,
      nullptr, nullptr, nullptr, 0, nullptr);
  k_kivi2_tc_ksketch_score_all<<<dim3(64, kHkv), 128>>>(
      d_q_bf, d_k2, d_scores_tc, B64_chk, cfg.attn_scale);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<Kivi2Block64KV> h_k2(B64_chk);
  std::vector<float> h_out(kHq * kHd), h_scores(kHkv * N_chk), h_scores_tc(kHkv * N_chk);
  std::vector<__nv_bfloat16> h_out_bf(kHq * kHd);
  CHECK_CUDA(cudaMemcpy(h_k2.data(), d_k2, B64_chk * sizeof(Kivi2Block64KV), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_out_bf.data(), d_out_bf, h_out_bf.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_scores.data(), d_scores, h_scores.size() * 4, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_scores_tc.data(), d_scores_tc, h_scores_tc.size() * 4, cudaMemcpyDeviceToHost));

  double max_err_attn = 0.0, max_err_kscore = 0.0;
  double max_err_tc_attn = 0.0, max_err_tc_kscore = 0.0;
  int bad_nan = 0;

  for (size_t i = 0; i < h_scores_tc.size(); ++i) {
    if (!std::isfinite(h_scores_tc[i])) ++bad_nan;
    max_err_tc_kscore = std::max(max_err_tc_kscore, double(std::fabs(h_scores_tc[i] - h_scores[i])));
  }
  for (size_t i = 0; i < h_out_bf.size(); ++i) {
    float v = __bfloat162float(h_out_bf[i]);
    if (!std::isfinite(v)) ++bad_nan;
    max_err_tc_attn = std::max(max_err_tc_attn, double(std::fabs(v - h_out[i])));
  }

  for (int hk = 0; hk < kHkv; ++hk) {
    std::vector<std::vector<float>> ku(B64_chk), vu(B64_chk);
    for (int b = 0; b < B64_chk; ++b) cpu_unpack_kivi2(h_k2[b], hk, ku[b], vu[b]);
    for (int b = 0; b < B64_chk; ++b) {
      for (int t = 0; t < 64; ++t) {
        float best = -1e30f;
        for (int g = 0; g < kGqaRatio; ++g) {
          int h = hk * kGqaRatio + g;
          float dot = 0.0f;
          for (int d = 0; d < kHd; ++d) dot += __half2float(h_q[h * kHd + d]) * cfg.attn_scale * ku[b][t * kHd + d];
          best = std::max(best, dot);
        }
        max_err_kscore = std::max(max_err_kscore, double(std::fabs(best - h_scores[hk * N_chk + b * 64 + t])));
      }
    }
    for (int g = 0; g < kGqaRatio; ++g) {
      int h = hk * kGqaRatio + g;
      std::vector<float> sc(N_chk);
      float mx = -1e30f;
      for (int b = 0; b < B64_chk; ++b) {
        for (int t = 0; t < 64; ++t) {
          float dot = 0.0f;
          for (int d = 0; d < kHd; ++d) dot += __half2float(h_q[h * kHd + d]) * cfg.attn_scale * ku[b][t * kHd + d];
          sc[b * 64 + t] = dot;
          mx = std::max(mx, dot);
        }
      }
      double den = 0.0;
      std::vector<double> acc(kHd, 0.0);
      for (int b = 0; b < B64_chk; ++b) {
        for (int t = 0; t < 64; ++t) {
          double w = std::exp(double(sc[b * 64 + t] - mx));
          den += w;
          for (int d = 0; d < kHd; ++d) acc[d] += w * double(vu[b][t * kHd + d]);
        }
      }
      for (int d = 0; d < kHd; ++d) {
        double gv = double(__half2float(h_gate[h * kHd + d]));
        double ref = (acc[d] / den) * (1.0 / (1.0 + std::exp(-gv)));
        max_err_attn = std::max(max_err_attn, std::fabs(ref - double(h_out[h * kHd + d])));
      }
    }
  }

  // 2c. TC NVFP4 gather (all N_chk indices shuffled!) vs production glimmer_attn TC NVFP4
  std::vector<int32_t> h_sel_all(kHkv * N_chk);
  for (int hk = 0; hk < kHkv; ++hk) {
    for (int i = 0; i < N_chk; ++i) h_sel_all[hk * N_chk + i] = i;
    std::shuffle(h_sel_all.begin() + hk * N_chk, h_sel_all.begin() + (hk + 1) * N_chk, rng);
  }
  int32_t h_cnt_all[2] = {N_chk, N_chk};
  CHECK_CUDA(cudaMemcpy(d_sel_all, h_sel_all.data(), h_sel_all.size() * 4, cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_cnt_all, h_cnt_all, 8, cudaMemcpyHostToDevice));

  glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true><<<dim3(16, kHkv, 1), 128>>>(
      d_q_bf, d_nv_chk, 0, nullptr, nullptr, N_chk - 1,
      d_pm, d_pl, d_po, 1, 16, cfg.attn_scale);
  glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
      d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf_ref, 1, 16,
      nullptr, nullptr, nullptr, 0, nullptr);
  k_nvfp4_tc_gather_attn_decode_splitk<<<dim3(16, kHkv), 128>>>(
      d_q_bf, d_nv_chk, d_sel_all, d_cnt_all, N_chk,
      d_pm, d_pl, d_po, 16, cfg.attn_scale);
  glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
      d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, 16,
      nullptr, nullptr, nullptr, 0, nullptr);
  CHECK_CUDA(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_ref_bf(kHq * kHd);
  CHECK_CUDA(cudaMemcpy(h_ref_bf.data(), d_out_bf_ref, h_ref_bf.size() * 2, cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_out_bf.data(), d_out_bf, h_out_bf.size() * 2, cudaMemcpyDeviceToHost));
  double max_err_tc_gather = 0.0;
  for (size_t i = 0; i < h_out_bf.size(); ++i) {
    float a = __bfloat162float(h_out_bf[i]);
    float b = __bfloat162float(h_ref_bf[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) ++bad_nan;
    max_err_tc_gather = std::max(max_err_tc_gather, double(std::fabs(a - b)));
  }

  printf("[PARITY N=4096] scalar_attn=%.3e scalar_kscore=%.3e tc_kivi2_attn=%.3e tc_kscore=%.3e tc_nvfp4_gather=%.3e nonfinite=%d\n",
         max_err_attn, max_err_kscore, max_err_tc_attn, max_err_tc_kscore, max_err_tc_gather, bad_nan);
  if (bad_nan > 0 || max_err_attn >= 2e-4 || max_err_kscore >= 2e-4 ||
      max_err_tc_attn >= 5e-3 || max_err_tc_kscore >= 5e-3 || max_err_tc_gather >= 2e-3) {
    fprintf(stderr, "FAIL: parity tolerance exceeded!\n");
    return 1;
  }
  printf("[PASS] All scalar + TC parity checks PASSED!\n");

  CHECK_CUDA(cudaFree(d_k)); CHECK_CUDA(cudaFree(d_v));
  CHECK_CUDA(cudaFree(d_k2)); CHECK_CUDA(cudaFree(d_nv_chk));
  CHECK_CUDA(cudaFree(d_scores)); CHECK_CUDA(cudaFree(d_scores_tc));
  CHECK_CUDA(cudaFree(d_sel_all)); CHECK_CUDA(cudaFree(d_cnt_all));

  // 3. Real TC Silicon Microbench vs PRODUCTION glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true>
  const size_t flush_bytes = 256ULL * 1024 * 1024;  // > 96 MiB RTX 5090 L2 -> true cold HBM!
  uint8_t* d_flush = nullptr;
  CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));

  // Verify fused K-sketch ballot-select parity on real synthetic scores (N_chk=4096)
  {
    std::vector<uint8_t> h_hot_c(kHkv * N_chk, 0u);
    for (int hk = 0; hk < kHkv; ++hk)
      for (int i = 0; i < N_chk / 10; ++i) h_hot_c[hk * N_chk + (i * 97) % N_chk] = 1u;
    uint8_t* d_hot_c;
    int32_t *d_fsel, *d_fcnt, *d_rsel, *d_rcnt;
    Kivi2Block64KV* d_k2_c;
    __nv_bfloat16 *d_k_c, *d_v_c;
    float* d_sc_c;
    CHECK_CUDA(cudaMalloc(&d_hot_c, h_hot_c.size()));
    CHECK_CUDA(cudaMalloc(&d_fsel, kHkv * N_chk * 4));
    CHECK_CUDA(cudaMalloc(&d_fcnt, kHkv * 4));
    CHECK_CUDA(cudaMalloc(&d_rsel, kHkv * N_chk * 4));
    CHECK_CUDA(cudaMalloc(&d_rcnt, kHkv * 4));
    CHECK_CUDA(cudaMalloc(&d_k2_c, B64_chk * sizeof(Kivi2Block64KV)));
    CHECK_CUDA(cudaMalloc(&d_k_c, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v_c, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_sc_c, kHkv * N_chk * 4));
    CHECK_CUDA(cudaMemcpy(d_k_c, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v_c, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hot_c, h_hot_c.data(), h_hot_c.size(), cudaMemcpyHostToDevice));
    k_kivi2_pack_blk64_from_bf16<<<dim3(B64_chk, kHkv), 128>>>(d_k_c, d_v_c, d_k2_c, B64_chk);
    CHECK_CUDA(cudaMemset(d_fcnt, 0, kHkv * 4));
    CHECK_CUDA(cudaMemset(d_rcnt, 0, kHkv * 4));
    k_kivi2_tc_ksketch_score_all<<<dim3(64, kHkv), 128>>>(d_q_bf, d_k2_c, d_sc_c, B64_chk, cfg.attn_scale);
    k_kivi2_select_above_thr<<<dim3((N_chk + 255) / 256, kHkv), 256>>>(d_sc_c, d_hot_c, d_rsel, d_rcnt, N_chk, N_chk, 0.05f);
    k_kivi2_tc_ksketch_fused_sel<<<dim3(64, kHkv), 128>>>(d_q_bf, d_k2_c, d_hot_c, d_fsel, d_fcnt, B64_chk, N_chk, cfg.attn_scale, 0.05f);
    CHECK_CUDA(cudaDeviceSynchronize());
    int h_fc[2], h_rc[2];
    CHECK_CUDA(cudaMemcpy(h_fc, d_fcnt, 8, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rc, d_rcnt, 8, cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_fs(kHkv * N_chk), h_rs(kHkv * N_chk);
    CHECK_CUDA(cudaMemcpy(h_fs.data(), d_fsel, h_fs.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_rs.data(), d_rsel, h_rs.size() * 4, cudaMemcpyDeviceToHost));
    bool set_ok = (h_fc[0] == h_rc[0] && h_fc[1] == h_rc[1]);
    if (set_ok) {
      for (int hk = 0; hk < kHkv; ++hk) {
        std::sort(h_fs.begin() + hk * N_chk, h_fs.begin() + hk * N_chk + h_fc[hk]);
        std::sort(h_rs.begin() + hk * N_chk, h_rs.begin() + hk * N_chk + h_rc[hk]);
        for (int i = 0; i < h_fc[hk]; ++i) {
          if (h_fs[hk * N_chk + i] != h_rs[hk * N_chk + i]) set_ok = false;
        }
      }
    }
    printf("[PARITY FUSED-SEL] ref_cnt=(%d,%d) fused_cnt=(%d,%d) exact_id_set=%s\n",
           h_rc[0], h_rc[1], h_fc[0], h_fc[1], set_ok ? "YES" : "NO");
    if (!set_ok) return 1;
    CHECK_CUDA(cudaFree(d_hot_c)); CHECK_CUDA(cudaFree(d_fsel)); CHECK_CUDA(cudaFree(d_fcnt));
    CHECK_CUDA(cudaFree(d_rsel)); CHECK_CUDA(cudaFree(d_rcnt)); CHECK_CUDA(cudaFree(d_k2_c));
    CHECK_CUDA(cudaFree(d_k_c)); CHECK_CUDA(cudaFree(d_v_c)); CHECK_CUDA(cudaFree(d_sc_c));
  }

  printf("\n=== TENSOR CORE v2 SILICON MICROBENCH (COLD-HBM 256MiB L2-flush | WARM-L2, H_kv=2, H_q=32) ===\n");
  printf("ctx     | splits | COLD prod NVFP4 (GB/s) | COLD KIVI-2 (GB/s, sp) | COLD Ksk-Fused | COLD g25%% | COLD TwoTier (sp) | WARM prod/K2/TT\n");
  printf("--------|--------|------------------------|------------------------|----------------|-----------|-------------------|----------------\n");

  const int ctxs[] = {32768, 131072, 262144, 524288};
  const int split_list[] = {128, 170, 256};

  for (int N : ctxs) {
    const int b64 = N / 64;
    const int b16 = N / 16;
    const int max_sel = (N / 4) + 256;

    __nv_bfloat16 *dk_b, *dv_b;
    Kivi2Block64KV* dk2;
    glimmer_attn::NVFP4Block16KV* dnv;
    float* dsc;
    uint8_t* dhot;
    int32_t *dsel, *dcnt;
    const size_t n_elems = size_t(N) * kHkv * kHd;
    CHECK_CUDA(cudaMalloc(&dk_b, n_elems * 2));
    CHECK_CUDA(cudaMalloc(&dv_b, n_elems * 2));
    CHECK_CUDA(cudaMalloc(&dk2, size_t(b64) * sizeof(Kivi2Block64KV)));
    CHECK_CUDA(cudaMalloc(&dnv, size_t(b16) * sizeof(glimmer_attn::NVFP4Block16KV)));
    CHECK_CUDA(cudaMalloc(&dsc, size_t(kHkv) * N * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&dhot, size_t(kHkv) * N));
    CHECK_CUDA(cudaMalloc(&dsel, size_t(kHkv) * max_sel * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&dcnt, kHkv * sizeof(int32_t)));

    k_fill_kv_pattern<<<int((n_elems + 255) / 256), 256>>>(dk_b, dv_b, n_elems);
    k_kivi2_pack_blk64_from_bf16<<<dim3(b64, kHkv), 128>>>(dk_b, dv_b, dk2, b64);
    k_pack_nvfp4_from_bf16<<<dim3(b16, kHkv), 16>>>(dk_b, dv_b, dnv, b16);

    // Realistic hot mask = 2% sink + 8% recency + 5% scattered heavy-hitters (= 15% hot)
    std::vector<uint8_t> h_hot(size_t(kHkv) * N, 0u);
    const int n_sink = int(N * 0.02);
    const int n_rec  = int(N * 0.08);
    const int n_hh   = int(N * 0.05);
    for (int hk = 0; hk < kHkv; ++hk) {
      size_t base = size_t(hk) * N;
      for (int i = 0; i < n_sink; ++i) h_hot[base + i] = 1u;
      for (int i = N - n_rec; i < N; ++i) h_hot[base + i] = 1u;
      for (int i = 0; i < n_hh; ++i) h_hot[base + (size_t(i) * 9973u) % N] = 1u;
    }
    CHECK_CUDA(cudaMemcpy(dhot, h_hot.data(), h_hot.size(), cudaMemcpyHostToDevice));
    // Calibrate fused threshold on real K-sketch scores so ~25% (15% hot + 10% cold) get selected!
    k_kivi2_tc_ksketch_score_all<<<dim3(std::min(512, b64), kHkv), 128>>>(d_q_bf, dk2, dsc, b64, cfg.attn_scale);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> h_cold_sc;
    {
      std::vector<float> h_sc_all(size_t(kHkv) * N);
      CHECK_CUDA(cudaMemcpy(h_sc_all.data(), dsc, h_sc_all.size() * 4, cudaMemcpyDeviceToHost));
      h_cold_sc.reserve(size_t(kHkv) * N);
      for (size_t i = 0; i < h_sc_all.size(); i += 16) {
        if (!h_hot[i]) h_cold_sc.push_back(h_sc_all[i]);
      }
      std::sort(h_cold_sc.begin(), h_cold_sc.end());
    }
    const float thr_10 = h_cold_sc[size_t(double(h_cold_sc.size()) * (0.75 / 0.85))];
    CHECK_CUDA(cudaMemset(dcnt, 0, kHkv * sizeof(int32_t)));
    k_kivi2_tc_ksketch_fused_sel<<<dim3(std::min(512, b64), kHkv), 128>>>(
        d_q_bf, dk2, dhot, dsel, dcnt, b64, max_sel, cfg.attn_scale, thr_10);
    CHECK_CUDA(cudaDeviceSynchronize());
    int h_cnt[2] = {0, 0};
    CHECK_CUDA(cudaMemcpy(h_cnt, dcnt, 8, cudaMemcpyDeviceToHost));
    const double sel_frac = double(h_cnt[0] + h_cnt[1]) / double(2 * N);

    const int c_iters = (N <= 131072) ? 25 : 15;
    const int w_iters = (N <= 131072) ? 60 : 30;
    const int ks_gx = std::min(512, b64);
    const double b_nv = double(N) * kBytesPerTokNvfp4Layer;
    const double b_k2 = double(N) * kBytesPerTokKivi2Layer;
    const double b_ks = double(N) * kBytesPerTokKivi2KOnlyLayer;

    const float ms_ks_c = bench_cold_ms(d_flush, flush_bytes, 4, c_iters, [&]() {
      CHECK_CUDA(cudaMemsetAsync(dcnt, 0, kHkv * sizeof(int32_t)));
      k_kivi2_tc_ksketch_fused_sel<<<dim3(ks_gx, kHkv), 128>>>(
          d_q_bf, dk2, dhot, dsel, dcnt, b64, max_sel, cfg.attn_scale, thr_10);
    });
    const float ms_ks_w = bench_ms(10, w_iters, [&]() {
      CHECK_CUDA(cudaMemsetAsync(dcnt, 0, kHkv * sizeof(int32_t)));
      k_kivi2_tc_ksketch_fused_sel<<<dim3(ks_gx, kHkv), 128>>>(
          d_q_bf, dk2, dhot, dsel, dcnt, b64, max_sel, cfg.attn_scale, thr_10);
    });
    // Re-populate dsel cleanly
    CHECK_CUDA(cudaMemset(dcnt, 0, kHkv * sizeof(int32_t)));
    k_kivi2_tc_ksketch_fused_sel<<<dim3(ks_gx, kHkv), 128>>>(
        d_q_bf, dk2, dhot, dsel, dcnt, b64, max_sel, cfg.attn_scale, thr_10);
    CHECK_CUDA(cudaDeviceSynchronize());

    for (int splits : split_list) {
      const float ms_nv_c = bench_cold_ms(d_flush, flush_bytes, 4, c_iters, [&]() {
        glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true><<<dim3(splits, kHkv, 1), 128>>>(
            d_q_bf, dnv, 0, nullptr, nullptr, N - 1,
            d_pm, d_pl, d_po, 1, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits,
            nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_k2_c = bench_cold_ms(d_flush, flush_bytes, 4, c_iters, [&]() {
        k_kivi2_tc_attn_decode_splitk<<<dim3(splits, kHkv), 128>>>(
            d_q_bf, dk2, d_pm, d_pl, d_po, b64, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits,
            nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_g_c = bench_cold_ms(d_flush, flush_bytes, 4, c_iters, [&]() {
        k_nvfp4_tc_gather_attn_decode_splitk<<<dim3(splits, kHkv), 128>>>(
            d_q_bf, dnv, dsel, dcnt, max_sel, d_pm, d_pl, d_po, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits,
            nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_tt_c = bench_cold_ms(d_flush, flush_bytes, 4, c_iters, [&]() {
        CHECK_CUDA(cudaMemsetAsync(dcnt, 0, kHkv * sizeof(int32_t)));
        k_kivi2_tc_ksketch_fused_sel<<<dim3(ks_gx, kHkv), 128>>>(
            d_q_bf, dk2, dhot, dsel, dcnt, b64, max_sel, cfg.attn_scale, thr_10);
        k_nvfp4_tc_gather_attn_decode_splitk<<<dim3(splits, kHkv), 128>>>(
            d_q_bf, dnv, dsel, dcnt, max_sel, d_pm, d_pl, d_po, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits,
            nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_nv_w = bench_ms(10, w_iters, [&]() {
        glimmer_attn::k_glimmer_attn_decode_tc_splitk<false, true><<<dim3(splits, kHkv, 1), 128>>>(
            d_q_bf, dnv, 0, nullptr, nullptr, N - 1, d_pm, d_pl, d_po, 1, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits, nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_k2_w = bench_ms(10, w_iters, [&]() {
        k_kivi2_tc_attn_decode_splitk<<<dim3(splits, kHkv), 128>>>(
            d_q_bf, dk2, d_pm, d_pl, d_po, b64, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits, nullptr, nullptr, nullptr, 0, nullptr);
      });
      const float ms_g_w = bench_ms(10, w_iters, [&]() {
        k_nvfp4_tc_gather_attn_decode_splitk<<<dim3(splits, kHkv), 128>>>(
            d_q_bf, dnv, dsel, dcnt, max_sel, d_pm, d_pl, d_po, splits, cfg.attn_scale);
        glimmer_attn::k_glimmer_attn_reduce_gate<<<dim3(1, kHq), 128>>>(
            d_pm, d_pl, d_po, d_gate_bf, kHq * kHd, d_out_bf, 1, splits, nullptr, nullptr, nullptr, 0, nullptr);
      });

      const double un = ms_nv_c * 1000.0, uk = ms_k2_c * 1000.0;
      const double uks = ms_ks_c * 1000.0, ug = ms_g_c * 1000.0, utt = ms_tt_c * 1000.0;
      const double wn = ms_nv_w * 1000.0, wk = ms_k2_w * 1000.0, wt = (ms_ks_w + ms_g_w) * 1000.0;

      printf("%7d | %6d | %7.1f (%7.1f GB/s) | %7.1f (%6.1f, %4.2fx) | %6.1f(%5.0fG) | %9.1f | %8.1f (%4.2fx) | %.0f/%.0f/%.0f\n",
             N, splits,
             un, b_nv / (un * 1e3),
             uk, b_k2 / (uk * 1e3), un / uk,
             uks, b_ks / (uks * 1e3), ug,
             utt, un / utt,
             wn, wk, wt);
    }
    printf("        |        | [sel_frac=%.3f | thr=%.3f | NVFP4=%.1f MiB | KIVI-2=%.1f MiB | K-only=%.1f MiB | Ksk WARM=%.1fus]\n",
           sel_frac, thr_10, b_nv / 1048576.0, b_k2 / 1048576.0, b_ks / 1048576.0, ms_ks_w * 1000.0);
    printf("--------|--------|------------------------|------------------------|----------------|-----------|-------------------|----------------\n");

    CHECK_CUDA(cudaFree(dk_b)); CHECK_CUDA(cudaFree(dv_b));
    CHECK_CUDA(cudaFree(dk2)); CHECK_CUDA(cudaFree(dnv));
    CHECK_CUDA(cudaFree(dsc)); CHECK_CUDA(cudaFree(dhot));
    CHECK_CUDA(cudaFree(dsel)); CHECK_CUDA(cudaFree(dcnt));
  }
  CHECK_CUDA(cudaFree(d_flush));

  CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_gate));
  CHECK_CUDA(cudaFree(d_q_bf)); CHECK_CUDA(cudaFree(d_gate_bf));
  CHECK_CUDA(cudaFree(d_out_bf)); CHECK_CUDA(cudaFree(d_out_bf_ref));
  CHECK_CUDA(cudaFree(d_po)); CHECK_CUDA(cudaFree(d_pm));
  CHECK_CUDA(cudaFree(d_pl)); CHECK_CUDA(cudaFree(d_out));
  return 0;
}
