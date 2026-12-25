// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_nvfp4_tc.cu — Real-Weight Verification & GB10 sm_121a Benchmark
//                            for strata_glimmer_nvfp4_tc.cuh
//
// Loads real Layer 0 + embed_tokens slice + lm_head from
// ./models/Muse-Glimmer-1.5-30B-NVFP4 (strictly < 1.2 GiB peak VRAM).
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_safetensors.h"
#include "strata_glimmer_nvfp4_tc.cuh"

using namespace glimmer_tc;

#define CHECK_CUDA(x)                                                        \
  do {                                                                       \
    cudaError_t err__ = (x);                                                 \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err__));                                    \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

struct ErrStats {
  double max_abs  = 0.0;
  double rel_l2   = 0.0;
  double cos_sim  = 0.0;
};

__global__ void k_test_swiglu_f32(
    const float* __restrict__ gate_up, float* __restrict__ out, int32_t M, int32_t I) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
  const int64_t tot = static_cast<int64_t>(M) * I;
  if (idx >= tot) return;
  const int64_t m = idx / I;
  const int64_t i = idx - m * I;
  const float g = gate_up[m * (2ll * I) + i];
  const float u = gate_up[m * (2ll * I) + I + i];
  out[idx] = (g / (1.0f + expf(-g))) * u;
}

// Helper kernel to verify warp_dot_nvfp4_p6_row (f32 + bf16) and read_nvfp4_p6_row_block16
__global__ void k_test_warp_dot_nvfp4_p6(
    Nvfp4Matrix W,
    const int32_t* __restrict__ rows,
    int32_t n_rows,
    const float* __restrict__ x_f32,
    const __nv_bfloat16* __restrict__ x_bf16,
    float* __restrict__ out_f32,
    float* __restrict__ out_bf16,
    float* __restrict__ out_blk16_dot) {
  const int r_idx = static_cast<int>(blockIdx.x);
  if (r_idx >= n_rows) return;
  const int32_t row = rows[r_idx];
  const float d_f32  = warp_dot_nvfp4_p6_row(W, row, x_f32);
  const float d_bf16 = warp_dot_nvfp4_p6_row(W, row, x_bf16);
  if (threadIdx.x == 0) {
    out_f32[r_idx]  = d_f32;
    out_bf16[r_idx] = d_bf16;
  }
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int nb16 = W.K >> 4;
  float b_acc = 0.0f;
  for (int b = lane; b < nb16; b += 32) {
    uint2 q64;
    uint8_t sc8;
    read_nvfp4_p6_row_block16(
        W.q_tiles, W.s_tiles, row, b, W.n_k128_tiles, W.n_k256_tiles,
        W.is_p6 != 0u, W.p6_base_off, q64, sc8);
    const float sc = detail::ue4m3_to_f32(sc8);
    float2 xv0[4], xv1[4];
    detail::load8_x_to_f2(x_f32, (b << 4) + 0, W.K, xv0);
    detail::load8_x_to_f2(x_f32, (b << 4) + 8, W.K, xv1);
    const float blk = detail::dot8_fp4_bf16(q64.x, xv0) + detail::dot8_fp4_bf16(q64.y, xv1);
    b_acc = fmaf(blk, sc, b_acc);
  }
  b_acc = detail::warp_reduce_sum(b_acc) * W.seg_desc.get(row);
  if (lane == 0) out_blk16_dot[r_idx] = b_acc;
}

static ErrStats compare_vec(const float* ref, const float* got, size_t n) {
  double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_a = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    const double d = std::abs(r - g);
    if (d > max_a) max_a = d;
    diff2 += d * d;
    dot += r * g;
    nr += r * r;
    ng += g * g;
  }
  ErrStats s;
  s.max_abs = max_a;
  s.rel_l2  = (nr > 0.0) ? std::sqrt(diff2 / nr) : 0.0;
  s.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
  return s;
}

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13;
  s ^= s >> 17;
  s ^= s << 5;
  return s;
}

// Fill realistic RMSNorm-scaled BF16 activations (std ~ 1.0 with occasional outliers)
static void fill_realistic_bf16(std::vector<__nv_bfloat16>& dst, size_t n, uint32_t seed, float scale = 1.0f) {
  dst.resize(n);
  uint32_t st = seed;
  for (size_t i = 0; i < n; ++i) {
    // Box-Muller approx via sum of 4 uniforms -> zero-mean std~1
    float u = 0.0f;
    for (int k = 0; k < 4; ++k) {
      u += (static_cast<float>(xorshift32(st) & 0xFFFFu) / 32768.0f) - 1.0f;
    }
    float v = u * 0.866f * scale;
    if ((i & 511) == 7) v *= 3.5f;  // realistic transformer outlier channel
    dst[i] = __float2bfloat16_rn(v);
  }
}

// Exact FP32 CPU reference matmul on ModelOpt NVFP4 segments for a subset of rows [0..n_check_rows)
static void cpu_ref_nvfp4_gemm_rows(
    const HostNvfp4Segment* segs, int32_t num_segs, int32_t K,
    const __nv_bfloat16* x_bf16, int32_t M,
    const std::vector<int32_t>& check_rows,
    std::vector<float>& out_ref) {
  const int32_t n_chk = static_cast<int32_t>(check_rows.size());
  out_ref.assign(static_cast<size_t>(M) * n_chk, 0.0f);
  const int32_t q_rb  = K >> 1;
  const int32_t sc_rb = K >> 4;

  // Convert X to FP32 once
  std::vector<float> xf(static_cast<size_t>(M) * K);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = __bfloat162float(x_bf16[i]);

  std::vector<float> w_row(K);
  for (int32_t ci = 0; ci < n_chk; ++ci) {
    const int32_t gr = check_rows[ci];
    int32_t seg_off = 0, s_idx = 0;
    for (; s_idx < num_segs; ++s_idx) {
      if (gr < seg_off + segs[s_idx].rows) break;
      seg_off += segs[s_idx].rows;
    }
    const int32_t lr = gr - seg_off;
    const uint8_t* qw = segs[s_idx].weight + static_cast<size_t>(lr) * q_rb;
    const uint8_t* sw = segs[s_idx].weight_scale + static_cast<size_t>(lr) * sc_rb;
    const float s2    = segs[s_idx].scale_2;

    for (int32_t b = 0; b < sc_rb; ++b) {
      const float bs = detail::host_fp8_e4m3_to_f32(sw[b]) * s2;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = qw[b * 8 + j];
        w_row[b * 16 + j * 2 + 0] = detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        w_row[b * 16 + j * 2 + 1] = detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = xf.data() + static_cast<size_t>(m) * K;
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(w_row[k]) * static_cast<double>(xm[k]);
      out_ref[static_cast<size_t>(m) * n_chk + ci] = static_cast<float>(acc);
    }
  }
}

// Exact FP32 CPU reference matmul using already-quantized NVFP4 activations (proves 100% exact W4A4 MMA!)
static void cpu_ref_nvfp4_act_gemm_rows(
    const HostNvfp4Segment* segs, int32_t num_segs, int32_t K,
    const Nvfp4ActMatrix& d_act, int32_t M,
    const std::vector<int32_t>& check_rows,
    std::vector<float>& out_ref,
    cudaStream_t stream) {
  const int32_t n_chk = static_cast<int32_t>(check_rows.size());
  out_ref.assign(static_cast<size_t>(M) * n_chk, 0.0f);
  const int32_t q_rb  = K >> 1;
  const int32_t sc_rb = K >> 4;

  std::vector<uint8_t> h_aq(static_cast<size_t>(M) * (d_act.K_pad >> 1));
  std::vector<uint8_t> h_as(static_cast<size_t>(M) * (d_act.K_pad >> 4));
  std::vector<float>   h_s2(M);
  CHECK_CUDA(cudaMemcpyAsync(h_aq.data(), d_act.q,  h_aq.size(), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(h_as.data(), d_act.sc, h_as.size(), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(h_s2.data(), d_act.s2, M * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  // Dequantize X_nv -> FP32
  std::vector<float> xf(static_cast<size_t>(M) * K);
  for (int32_t m = 0; m < M; ++m) {
    const uint8_t* aq = h_aq.data() + static_cast<size_t>(m) * (d_act.K_pad >> 1);
    const uint8_t* as = h_as.data() + static_cast<size_t>(m) * (d_act.K_pad >> 4);
    const float xs2   = h_s2[m];
    for (int32_t b = 0; b < sc_rb; ++b) {
      const float bs = detail::host_fp8_e4m3_to_f32(as[b]) * xs2;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = aq[b * 8 + j];
        xf[static_cast<size_t>(m) * K + b * 16 + j * 2 + 0] = detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        xf[static_cast<size_t>(m) * K + b * 16 + j * 2 + 1] = detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
      }
    }
  }

  std::vector<float> w_row(K);
  for (int32_t ci = 0; ci < n_chk; ++ci) {
    const int32_t gr = check_rows[ci];
    int32_t seg_off = 0, s_idx = 0;
    for (; s_idx < num_segs; ++s_idx) {
      if (gr < seg_off + segs[s_idx].rows) break;
      seg_off += segs[s_idx].rows;
    }
    const int32_t lr = gr - seg_off;
    const uint8_t* qw = segs[s_idx].weight + static_cast<size_t>(lr) * q_rb;
    const uint8_t* sw = segs[s_idx].weight_scale + static_cast<size_t>(lr) * sc_rb;
    const float s2    = segs[s_idx].scale_2;
    for (int32_t b = 0; b < sc_rb; ++b) {
      const float bs = detail::host_fp8_e4m3_to_f32(sw[b]) * s2;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = qw[b * 8 + j];
        w_row[b * 16 + j * 2 + 0] = detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        w_row[b * 16 + j * 2 + 1] = detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
      }
    }
    for (int32_t m = 0; m < M; ++m) {
      const float* xm = xf.data() + static_cast<size_t>(m) * K;
      double acc = 0.0;
      for (int32_t k = 0; k < K; ++k) acc += static_cast<double>(w_row[k]) * static_cast<double>(xm[k]);
      out_ref[static_cast<size_t>(m) * n_chk + ci] = static_cast<float>(acc);
    }
  }
}

static std::vector<int32_t> make_sample_rows(int32_t N, int32_t count = 128) {
  std::vector<int32_t> rows;
  const int32_t step = std::max<int32_t>(1, N / count);
  for (int32_t r = 0; r < N && static_cast<int32_t>(rows.size()) < count; r += step) {
    rows.push_back(r);
  }
  if (rows.back() != N - 1) rows.push_back(N - 1);
  return rows;
}

static void extract_check_rows(
    const float* full_y, int32_t M, int32_t N,
    const std::vector<int32_t>& check_rows, std::vector<float>& out) {
  const int32_t n_chk = static_cast<int32_t>(check_rows.size());
  out.resize(static_cast<size_t>(M) * n_chk);
  for (int32_t m = 0; m < M; ++m) {
    for (int32_t ci = 0; ci < n_chk; ++ci) {
      out[static_cast<size_t>(m) * n_chk + ci] = full_y[static_cast<size_t>(m) * N + check_rows[ci]];
    }
  }
}

template <typename Fn>
static float bench_median_ms(cudaStream_t stream, int warmup, int iters, Fn fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  std::vector<float> ms_list;
  ms_list.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaEventRecord(e0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    ms_list.push_back(ms);
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(ms_list.begin(), ms_list.end());
  return ms_list[ms_list.size() / 2];
}

static void load_nvfp4_host(
    const glimmer::SafetensorsStore& st,
    const std::string& prefix,
    std::vector<uint8_t>& h_w,
    std::vector<uint8_t>& h_s,
    HostNvfp4Segment& seg,
    int32_t& K_out) {
  glimmer::Nvfp4TensorSpec spec{};
  if (!st.find_nvfp4(prefix, &spec)) {
    fprintf(stderr, "FATAL: failed to find NVFP4 tensor %s\n", prefix.c_str());
    std::exit(1);
  }
  h_w.resize(spec.weight->nbytes);
  h_s.resize(spec.weight_scale->nbytes);
  if (!st.read_tensor(*spec.weight, h_w.data(), h_w.size()) ||
      !st.read_tensor(*spec.weight_scale, h_s.data(), h_s.size())) {
    fprintf(stderr, "FATAL: failed to read bytes for %s\n", prefix.c_str());
    std::exit(1);
  }
  seg.weight       = h_w.data();
  seg.weight_scale = h_s.data();
  seg.rows         = static_cast<int32_t>(spec.rows);
  seg.scale_2      = spec.scale_2;
  seg.input_scale  = spec.has_input_scale ? spec.act_scale : 0.0f;
  K_out            = static_cast<int32_t>(spec.cols);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  setvbuf(stderr, nullptr, _IONBF, 0);
  const std::string model_dir = (argc > 1)
      ? argv[1]
      : "./models/Muse-Glimmer-1.5-30B-NVFP4";

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("=== Muse Glimmer 1.5 Blackwell sm_121a NVFP4 TC Verification & Benchmark ===\n");
  printf("Device: %s (cc %d.%d, %d SMs, L2=%.1f MiB)\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
  printf("Model:  %s\n\n", model_dir.c_str());

  glimmer::SafetensorsStore st;
  if (!st.open(model_dir, /*use_odirect=*/false)) {
    fprintf(stderr, "FATAL: failed to open safetensors archive at %s\n", model_dir.c_str());
    return 1;
  }

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // ---------------------------------------------------------------------------
  // 1. Load Real Layer 0 Weights & Repack into Blackwell Warp-Direct Planar-P6
  // ---------------------------------------------------------------------------
  std::vector<uint8_t> h_qw, h_qs, h_kw, h_ks, h_vw, h_vs, h_gw, h_gs;
  std::vector<uint8_t> h_ow, h_os, h_mgw, h_mgs, h_muw, h_mus, h_mdw, h_mds;
  HostNvfp4Segment sq, sk, sv, sg, so, smg, smu, smd;
  int32_t Kq, Kk, Kv, Kg, Ko, Kmg, Kmu, Kmd;

  const std::string p0 = "model.language_model.layers.0.";
  load_nvfp4_host(st, p0 + "self_attn.q_proj",    h_qw,  h_qs,  sq,  Kq);
  load_nvfp4_host(st, p0 + "self_attn.k_proj",    h_kw,  h_ks,  sk,  Kk);
  load_nvfp4_host(st, p0 + "self_attn.v_proj",    h_vw,  h_vs,  sv,  Kv);
  load_nvfp4_host(st, p0 + "self_attn.gate_proj", h_gw,  h_gs,  sg,  Kg);
  load_nvfp4_host(st, p0 + "self_attn.o_proj",    h_ow,  h_os,  so,  Ko);
  load_nvfp4_host(st, p0 + "mlp.gate_proj",       h_mgw, h_mgs, smg, Kmg);
  load_nvfp4_host(st, p0 + "mlp.up_proj",         h_muw, h_mus, smu, Kmu);
  load_nvfp4_host(st, p0 + "mlp.down_proj",       h_mdw, h_mds, smd, Kmd);

  Nvfp4Matrix W_qkvg{}, W_o{}, W_gu{}, W_dn{}, W_o_p8{};
  auto t_rp0 = std::chrono::steady_clock::now();
  CHECK_CUDA(repack_qkv_gate_slab(sq, sk, sv, sg, Kq, true, &W_qkvg, stream));
  CHECK_CUDA(repack_single_nvfp4(so.weight, so.weight_scale, so.rows, Ko, so.scale_2, 0.0f, true, false, &W_o, stream));
  CHECK_CUDA(repack_gate_up_slab(smg, smu, Kmg, true, &W_gu, stream));
  CHECK_CUDA(repack_single_nvfp4(smd.weight, smd.weight_scale, smd.rows, Kmd, smd.scale_2, smd.input_scale, true, true, &W_dn, stream));
  // Also build a Planar-8 copy of O-proj (15 MB) to explicitly test P8 path
  CHECK_CUDA(repack_single_nvfp4(so.weight, so.weight_scale, so.rows, Ko, so.scale_2, 0.0f, false, false, &W_o_p8, stream));
  auto t_rp1 = std::chrono::steady_clock::now();
  const double repack_ms = std::chrono::duration<double, std::milli>(t_rp1 - t_rp0).count();

  const size_t layer0_bytes = W_qkvg.total_bytes() + W_o.total_bytes() + W_gu.total_bytes() + W_dn.total_bytes();
  printf("Layer 0 Repacked in %.1f ms (total=%.2f MiB, projected 52L=%.2f GiB):\n",
         repack_ms, layer0_bytes / (1024.0 * 1024.0),
         (layer0_bytes * 52.0) / (1024.0 * 1024.0 * 1024.0));
  auto print_mat = [](const char* name, const Nvfp4Matrix& m) {
    printf("  %-10s [%6d, %5d]  format=%s (bo=%2u)  segs=%u  s2=%.6g  in_sc=%.6g  size=%.2f MB\n",
           name, m.N, m.K, m.is_p6 ? "Planar-P6" : "Planar-8 ", m.p6_base_off,
           m.seg_desc.num_segments, m.uniform_scale_2, m.input_scale,
           m.total_bytes() / 1e6);
  };
  print_mat("QKVGate", W_qkvg);
  print_mat("O-Proj",  W_o);
  print_mat("GateUp",  W_gu);
  print_mat("Down",    W_dn);
  print_mat("O-ProjP8", W_o_p8);

  if (W_qkvg.N != 8704 || W_qkvg.K != 6656 || W_o.N != 6656 || W_o.K != 4096 ||
      W_gu.N != 39936 || W_gu.K != 6656 || W_dn.N != 6656 || W_dn.K != 19968) {
    fprintf(stderr, "FATAL: unexpected Layer 0 dimensions!\n");
    return 1;
  }

  // ---------------------------------------------------------------------------
  // 2. Accuracy Verification vs Exact FP32 CPU Reference (M=1, 4, 16, 512)
  // ---------------------------------------------------------------------------
  constexpr int32_t kMaxM = 512;
  std::vector<__nv_bfloat16> h_x_H, h_x_O, h_x_I;
  fill_realistic_bf16(h_x_H, static_cast<size_t>(kMaxM) * 6656,  12345u, 1.0f);
  fill_realistic_bf16(h_x_O, static_cast<size_t>(kMaxM) * 4096,  23456u, 1.0f);
  fill_realistic_bf16(h_x_I, static_cast<size_t>(kMaxM) * 19968, 34567u, 1.5f);

  __nv_bfloat16 *d_x_H = nullptr, *d_x_O = nullptr, *d_x_I = nullptr;
  __nv_bfloat16 *d_y_bf = nullptr, *d_h_bf = nullptr;
  float* d_y_f32 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x_H,  h_x_H.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_O,  h_x_O.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_I,  h_x_I.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_y_bf, static_cast<size_t>(kMaxM) * 39936 * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_h_bf, static_cast<size_t>(kMaxM) * 19968 * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_y_f32, static_cast<size_t>(kMaxM) * 39936 * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x_H, h_x_H.data(), h_x_H.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_O, h_x_O.data(), h_x_O.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_I, h_x_I.data(), h_x_I.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  Nvfp4ActMatrix act_H{}, act_O{}, act_I{};
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 6656,  &act_H));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 4096,  &act_O));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 19968, &act_I));

  printf("\n=== Accuracy Verification vs Exact FP32 CPU Dequant Reference ===\n");
  int failures = 0;

  auto verify_slab = [&](const char* name, const Nvfp4Matrix& W,
                         const HostNvfp4Segment* segs, int32_t nsegs,
                         const __nv_bfloat16* h_x, const __nv_bfloat16* d_x,
                         Nvfp4ActMatrix scratch, const int32_t* ms, int n_ms) {
    const auto check_rows = make_sample_rows(W.N, 96);
    std::vector<float> y_gpu_full, y_gpu_sub, y_ref_sub;

    for (int mi = 0; mi < n_ms; ++mi) {
      const int32_t M = ms[mi];
      const int32_t M_chk = std::min<int32_t>(M, 16);  // check first 16 tokens even at M=512
      cpu_ref_nvfp4_gemm_rows(segs, nsegs, W.K, h_x, M_chk, check_rows, y_ref_sub);

      // 1) W4A16 (FP32 out)
      y_gpu_full.resize(static_cast<size_t>(M_chk) * W.N);
      CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * W.N * sizeof(float), stream));
      gemm_nvfp4_w4a16_bf16(W, d_x, M, nullptr, d_y_f32, stream, 1.0f);
      CHECK_CUDA(cudaGetLastError());
      CHECK_CUDA(cudaMemcpyAsync(y_gpu_full.data(), d_y_f32,
                                 static_cast<size_t>(M_chk) * W.N * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      extract_check_rows(y_gpu_full.data(), M_chk, W.N, check_rows, y_gpu_sub);
      const ErrStats e16 = compare_vec(y_ref_sub.data(), y_gpu_sub.data(), y_ref_sub.size());

      // 2) W4A4 Dynamic per-token (verify BOTH exact W4A4 MMA parity vs CPU AND quant error vs W4A16!)
      CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * W.N * sizeof(float), stream));
      gemm_nvfp4_w4a4_bf16(W, d_x, M, scratch, ActQuantMode::DYNAMIC_PER_TOKEN, nullptr, d_y_f32, stream, 1.0f);
      CHECK_CUDA(cudaGetLastError());
      CHECK_CUDA(cudaMemcpyAsync(y_gpu_full.data(), d_y_f32,
                                 static_cast<size_t>(M_chk) * W.N * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      extract_check_rows(y_gpu_full.data(), M_chk, W.N, check_rows, y_gpu_sub);
      std::vector<float> y_ref_w4a4;
      cpu_ref_nvfp4_act_gemm_rows(segs, nsegs, W.K, scratch, M_chk, check_rows, y_ref_w4a4, stream);
      const ErrStats e4_exact = compare_vec(y_ref_w4a4.data(), y_gpu_sub.data(), y_ref_w4a4.size());
      const ErrStats e4d      = compare_vec(y_ref_sub.data(), y_gpu_sub.data(), y_ref_sub.size());

      // 3) W4A4 Static input_scale (if present)
      ErrStats e4s{};
      if (W.input_scale > 0.0f) {
        CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * W.N * sizeof(float), stream));
        gemm_nvfp4_w4a4_bf16(W, d_x, M, scratch, ActQuantMode::STATIC_INPUT_SCALE, nullptr, d_y_f32, stream, 1.0f);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(y_gpu_full.data(), d_y_f32,
                                   static_cast<size_t>(M_chk) * W.N * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        extract_check_rows(y_gpu_full.data(), M_chk, W.N, check_rows, y_gpu_sub);
        e4s = compare_vec(y_ref_sub.data(), y_gpu_sub.data(), y_ref_sub.size());
      }

      const bool ok16   = (e16.cos_sim >= 0.99999 && e16.rel_l2 < 5e-4);
      const bool ok4ex  = (e4_exact.cos_sim >= 0.999999 && e4_exact.rel_l2 < 1e-4);
      const bool ok4d   = (e4d.cos_sim >= 0.993);
      if (!ok16 || !ok4ex || !ok4d) failures++;
      printf("  %-8s M=%3d | W4A16: relL2=%.2e cos=%.7f | W4A4-MMA-exact: relL2=%.2e cos=%.7f | vs-FP32: cos=%.5f",
             name, M, e16.rel_l2, e16.cos_sim, e4_exact.rel_l2, e4_exact.cos_sim, e4d.cos_sim);
      if (W.input_scale > 0.0f) {
        printf(" (stat=%.5f)", e4s.cos_sim);
      }
      printf(" [%s]\n", (ok16 && ok4ex && ok4d) ? "PASS" : "FAIL");
    }
  };

  const int32_t test_ms[] = {1, 4, 16, 512};
  HostNvfp4Segment qkvg_segs[4] = {sq, sk, sv, sg};
  HostNvfp4Segment gu_segs[2]   = {smg, smu};
  verify_slab("QKVGate",  W_qkvg, qkvg_segs, 4, h_x_H.data(), d_x_H, act_H, test_ms, 4);
  verify_slab("O-Proj",   W_o,    &so,       1, h_x_O.data(), d_x_O, act_O, test_ms, 4);
  verify_slab("O-ProjP8", W_o_p8, &so,       1, h_x_O.data(), d_x_O, act_O, test_ms, 4);
  verify_slab("GateUp",   W_gu,   gu_segs,   2, h_x_H.data(), d_x_H, act_H, test_ms, 4);
  verify_slab("Down",     W_dn,   &smd,      1, h_x_I.data(), d_x_I, act_I, test_ms, 4);

  // Verify Multi-Segment Unequal scale_2 fallback (synthetic scaled copy of k_proj + v_proj)
  {
    HostNvfp4Segment uneven[2] = {sk, sv};
    uneven[0].scale_2 = sk.scale_2;
    uneven[1].scale_2 = sv.scale_2 * 1.75f;  // deliberately unequal!
    Nvfp4Matrix W_uneven{};
    CHECK_CUDA(repack_nvfp4_matrix(uneven, 2, 6656, true, false, &W_uneven, stream));
    const auto check_rows = make_sample_rows(W_uneven.N, 64);
    std::vector<float> y_ref, y_full(16 * W_uneven.N), y_sub;
    cpu_ref_nvfp4_gemm_rows(uneven, 2, 6656, h_x_H.data(), 16, check_rows, y_ref);
    gemm_nvfp4_w4a16_bf16(W_uneven, d_x_H, 16, nullptr, d_y_f32, stream, 1.0f);
    CHECK_CUDA(cudaMemcpy(y_full.data(), d_y_f32, y_full.size() * sizeof(float), cudaMemcpyDeviceToHost));
    extract_check_rows(y_full.data(), 16, W_uneven.N, check_rows, y_sub);
    const ErrStats e = compare_vec(y_ref.data(), y_sub.data(), y_ref.size());
    const bool ok = (W_uneven.seg_desc.num_segments == 2 && e.cos_sim >= 0.99999 && e.rel_l2 < 5e-4);
    if (!ok) failures++;
    printf("  MultiSeg M= 16 | segs=%u W4A16: max=%.2e relL2=%.2e cos=%.7f [%s]\n",
           W_uneven.seg_desc.num_segments, e.max_abs, e.rel_l2, e.cos_sim, ok ? "PASS" : "FAIL");
    free_nvfp4_matrix(&W_uneven);
  }

  // Verify Fused GateUp + SwiGLU -> NVFP4 -> Down-Proj against BOTH exact FP32-unfused W4A4 AND W4A16 reference!
  printf("\n=== Fused GateUp + SwiGLU -> NVFP4 -> Down-Proj Verification ===\n");
  float* d_h_f32 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_h_f32, static_cast<size_t>(kMaxM) * 19968 * sizeof(float)));
  for (int32_t M : {1, 4, 16, 512}) {
    const int32_t M_chk = std::min<int32_t>(M, 16);
    // 1) Reference W4A16: unfused W4A16 GateUp -> SwiGLU -> W4A16 Down
    fused_gate_up_swiglu_w4a16(W_gu, d_x_H, M, d_y_bf, d_h_bf, stream);
    gemm_nvfp4_w4a16_bf16(W_dn, d_h_bf, M, nullptr, d_y_f32, stream, 1.0f);
    std::vector<float> mlp_ref16(static_cast<size_t>(M_chk) * 6656);
    CHECK_CUDA(cudaMemcpyAsync(mlp_ref16.data(), d_y_f32, mlp_ref16.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // 2) Reference EXACT FP32-unfused W4A4: quant(X) -> W4A4 GateUp(FP32) -> SwiGLU(FP32) -> quant(H) -> W4A4 Down
    quantize_bf16_to_nvfp4(d_x_H, M, 6656, W_gu.input_scale, act_H, stream);
    gemm_nvfp4_w4a4(W_gu, act_H, M, nullptr, d_y_f32, stream, 1.0f);
    const int64_t n_sw = static_cast<int64_t>(M) * 19968;
    k_test_swiglu_f32<<<static_cast<uint32_t>((n_sw + 255) / 256), 256, 0, stream>>>(
        d_y_f32, d_h_f32, M, 19968);
    quantize_f32_to_nvfp4(d_h_f32, M, 19968, W_dn.input_scale, act_I, stream);
    gemm_nvfp4_w4a4(W_dn, act_I, M, nullptr, d_y_f32, stream, 1.0f);
    std::vector<float> mlp_unfused4(static_cast<size_t>(M_chk) * 6656);
    CHECK_CUDA(cudaMemcpyAsync(mlp_unfused4.data(), d_y_f32, mlp_unfused4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // 3) Fused W4A4: quant(X) -> fused_gate_up_swiglu_w4a4 -> act_I -> W4A4 Down (ZERO BF16 round-trip!)
    quantize_bf16_to_nvfp4(d_x_H, M, 6656, W_gu.input_scale, act_H, stream);
    fused_gate_up_swiglu_w4a4(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
    gemm_nvfp4_w4a4(W_dn, act_I, M, nullptr, d_y_f32, stream, 1.0f);
    std::vector<float> mlp_fused4(static_cast<size_t>(M_chk) * 6656);
    CHECK_CUDA(cudaMemcpyAsync(mlp_fused4.data(), d_y_f32, mlp_fused4.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const ErrStats e_vs4  = compare_vec(mlp_unfused4.data(), mlp_fused4.data(), mlp_fused4.size());
    const ErrStats e_vs16 = compare_vec(mlp_ref16.data(),    mlp_fused4.data(), mlp_fused4.size());
    const bool ok = (e_vs4.cos_sim >= 0.999999 && e_vs4.rel_l2 < 1e-4 && e_vs16.cos_sim >= 0.985);
    if (!ok) failures++;
    printf("  FusedMLP M=%3d | vs exact-unfused-W4A4: relL2=%.2e cos=%.7f | vs W4A16-MLP: relL2=%.4f cos=%.6f [%s]\n",
           M, e_vs4.rel_l2, e_vs4.cos_sim, e_vs16.rel_l2, e_vs16.cos_sim, ok ? "PASS" : "FAIL");
  }
  CHECK_CUDA(cudaFree(d_h_f32));

  // ---------------------------------------------------------------------------
  // 2b. Verify warp_dot_nvfp4_p6_row & read_nvfp4_p6_row_block16 (P6, P8, multi-seg!)
  // ---------------------------------------------------------------------------
  printf("\n=== Single-Row Planar-P6/P8 warp_dot_nvfp4_p6_row Verification ===\n");
  {
    auto verify_row_dot = [&](const char* name, const Nvfp4Matrix& W,
                              const HostNvfp4Segment* segs, int n_segs,
                              const std::vector<__nv_bfloat16>& h_x,
                              const __nv_bfloat16* d_x_bf) {
      std::vector<int32_t> check_rows;
      // Cover all 16 r_loc positions (0..15), segment boundaries, and tail rows!
      for (int32_t r = 0; r < 16 && r < W.N; ++r) check_rows.push_back(r);
      if (W.N > 5000) {
        check_rows.push_back(4095); check_rows.push_back(4096);
        check_rows.push_back(4351); check_rows.push_back(4352);
        check_rows.push_back(4607); check_rows.push_back(4608);
      }
      check_rows.push_back(W.N - 1);
      const int n_r = static_cast<int>(check_rows.size());
      std::vector<float> h_xf(W.K);
      for (int k = 0; k < W.K; ++k) h_xf[k] = __bfloat162float(h_x[k]);

      int32_t* d_rows = nullptr;
      float *d_xf = nullptr, *d_out_f32 = nullptr, *d_out_bf = nullptr, *d_out_b16 = nullptr;
      CHECK_CUDA(cudaMalloc(&d_rows, n_r * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_xf, W.K * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out_f32, n_r * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out_bf,  n_r * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_out_b16, n_r * sizeof(float)));
      CHECK_CUDA(cudaMemcpyAsync(d_rows, check_rows.data(), n_r * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaMemcpyAsync(d_xf,   h_xf.data(), W.K * sizeof(float), cudaMemcpyHostToDevice, stream));

      k_test_warp_dot_nvfp4_p6<<<n_r, 32, 0, stream>>>(
          W, d_rows, n_r, d_xf, d_x_bf, d_out_f32, d_out_bf, d_out_b16);

      std::vector<float> ref, g_f32(n_r), g_bf(n_r), g_b16(n_r);
      cpu_ref_nvfp4_gemm_rows(segs, n_segs, W.K, h_x.data(), 1, check_rows, ref);
      CHECK_CUDA(cudaMemcpyAsync(g_f32.data(), d_out_f32, n_r * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(g_bf.data(),  d_out_bf,  n_r * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(g_b16.data(), d_out_b16, n_r * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      const ErrStats ef  = compare_vec(ref.data(), g_f32.data(), n_r);
      const ErrStats eb  = compare_vec(ref.data(), g_bf.data(),  n_r);
      const ErrStats eb16 = compare_vec(ref.data(), g_b16.data(), n_r);
      const bool ok = (ef.cos_sim >= 0.999999 && eb.cos_sim >= 0.999999 && eb16.cos_sim >= 0.999999 &&
                       ef.rel_l2 < 1e-5 && eb.rel_l2 < 1e-5 && eb16.rel_l2 < 1e-5);
      if (!ok) failures++;
      printf("  %-10s (%s) | f32 relL2=%.2e | bf16 relL2=%.2e | blk16 relL2=%.2e [%s]\n",
             name, W.is_p6 ? "P6" : "P8", ef.rel_l2, eb.rel_l2, eb16.rel_l2, ok ? "PASS" : "FAIL");

      CHECK_CUDA(cudaFree(d_rows));
      CHECK_CUDA(cudaFree(d_xf));
      CHECK_CUDA(cudaFree(d_out_f32));
      CHECK_CUDA(cudaFree(d_out_bf));
      CHECK_CUDA(cudaFree(d_out_b16));
    };
    HostNvfp4Segment qkvg_segs[4] = {sq, sk, sv, sg};
    verify_row_dot("QKVGate",  W_qkvg, qkvg_segs, 4, h_x_H, d_x_H);
    verify_row_dot("O-Proj",   W_o,    &so,       1, h_x_O, d_x_O);
    verify_row_dot("O-ProjP8", W_o_p8, &so,       1, h_x_O, d_x_O);
  }

  // ---------------------------------------------------------------------------
  // 3. Layer 0 Microbenchmarks (M=1, 4, 16, 512, 1024, 2048)
  // ---------------------------------------------------------------------------
  printf("\n=== Layer 0 Wall-Clock Latency & Effective Bandwidth (GB10 sm_121a) ===\n");
  free_nvfp4_matrix(&W_o_p8);

  const double wb_qkvg = static_cast<double>(W_qkvg.total_bytes());
  const double wb_o    = static_cast<double>(W_o.total_bytes());
  const double wb_gu   = static_cast<double>(W_gu.total_bytes());
  const double wb_dn   = static_cast<double>(W_dn.total_bytes());
  const double wb_tot  = wb_qkvg + wb_o + wb_gu + wb_dn;
  const double flops_per_tok = 2.0 * (8704.0 * 6656.0 + 6656.0 * 4096.0 + 39936.0 * 6656.0 + 6656.0 * 19968.0);

  auto run_layer0_bench = [&](int32_t M,
                              const __nv_bfloat16* bx_H, const __nv_bfloat16* bx_O, const __nv_bfloat16* bx_I,
                              Nvfp4ActMatrix& ba_H, Nvfp4ActMatrix& ba_O, Nvfp4ActMatrix& ba_I,
                              __nv_bfloat16* by_bf) {
    const int iters = (M >= 1024) ? 10 : ((M >= 512) ? 15 : 40);
    const int warm  = (M >= 1024) ? 3 : 6;

    const float ms_qkvg_16 = bench_median_ms(stream, warm, iters, [&]() {
      gemm_nvfp4_w4a16_bf16(W_qkvg, bx_H, M, by_bf, nullptr, stream);
    });
    const float ms_o_16 = bench_median_ms(stream, warm, iters, [&]() {
      gemm_nvfp4_w4a16_bf16(W_o, bx_O, M, by_bf, nullptr, stream);
    });
    const float ms_q_h = bench_median_ms(stream, warm, iters, [&]() {
      quantize_bf16_to_nvfp4(bx_H, M, 6656, W_gu.input_scale, ba_H, stream);
    });
    const float ms_gu_fus = bench_median_ms(stream, warm, iters, [&]() {
      fused_gate_up_swiglu_w4a4(W_gu, ba_H, M, W_dn.input_scale, ba_I, nullptr, stream);
    });
    const float ms_dn_4 = bench_median_ms(stream, warm, iters, [&]() {
      gemm_nvfp4_w4a4(W_dn, ba_I, M, by_bf, nullptr, stream);
    });

    const float ms_qkvg_4 = bench_median_ms(stream, warm, iters, [&]() {
      quantize_bf16_to_nvfp4(bx_H, M, 6656, 0.0f, ba_H, stream);
      gemm_nvfp4_w4a4(W_qkvg, ba_H, M, by_bf, nullptr, stream);
    });
    const float ms_o_4 = bench_median_ms(stream, warm, iters, [&]() {
      quantize_bf16_to_nvfp4(bx_O, M, 4096, 0.0f, ba_O, stream);
      gemm_nvfp4_w4a4(W_o, ba_O, M, by_bf, nullptr, stream);
    });

    const float ms_gu_16 = bench_median_ms(stream, warm, iters, [&]() {
      gemm_nvfp4_w4a16_bf16(W_gu, bx_H, M, by_bf, nullptr, stream);
    });
    const float ms_dn_16 = bench_median_ms(stream, warm, iters, [&]() {
      gemm_nvfp4_w4a16_bf16(W_dn, bx_I, M, by_bf, nullptr, stream);
    });

    const double sum_mixed = ms_qkvg_16 + ms_o_16 + ms_q_h + ms_gu_fus + ms_dn_4;
    const double sum_w4a4  = ms_qkvg_4 + ms_o_4 + ms_q_h + ms_gu_fus + ms_dn_4;
    const double sum_w4a16 = ms_qkvg_16 + ms_o_16 + ms_gu_16 + ms_dn_16;
    const double tot_flops = flops_per_tok * M;
    const double tok_s_mix = static_cast<double>(M) / (sum_mixed * 52.0 * 1e-3);
    const double tok_s_4   = static_cast<double>(M) / (sum_w4a4  * 52.0 * 1e-3);

    printf("  M=%4d:\n", M);
    printf("    Slabs: QKVGate16=%.3fms(%.0fTF) O16=%.3fms(%.0fTF) Quant=%.3fms FusedGU4=%.3fms(%.0fTF) Down4=%.3fms(%.0fTF)\n",
           ms_qkvg_16, (2.0 * M * 8704.0 * 6656.0) / (ms_qkvg_16 * 1e9),
           ms_o_16,    (2.0 * M * 6656.0 * 4096.0) / (ms_o_16 * 1e9),
           ms_q_h,
           ms_gu_fus,  (2.0 * M * 39936.0 * 6656.0) / (ms_gu_fus * 1e9),
           ms_dn_4,    (2.0 * M * 6656.0 * 19968.0) / (ms_dn_4 * 1e9));
    printf("    MODELOPT_MIXED 1L=%.3f ms (%.1f GB/s, %.1f TFLOPS) | 52L proj=%.1f ms (%.0f tok/s)\n",
           sum_mixed, wb_tot / (sum_mixed * 1e6), tot_flops / (sum_mixed * 1e9), sum_mixed * 52.0, tok_s_mix);
    printf("    PURE_W4A4      1L=%.3f ms (%.1f GB/s, %.1f TFLOPS) | 52L proj=%.1f ms (%.0f tok/s)\n",
           sum_w4a4,  wb_tot / (sum_w4a4 * 1e6),  tot_flops / (sum_w4a4 * 1e9),  sum_w4a4 * 52.0, tok_s_4);
    printf("    PURE_W4A16     1L=%.3f ms (%.1f GB/s, %.1f TFLOPS) | 52L proj=%.1f ms\n",
           sum_w4a16, wb_tot / (sum_w4a16 * 1e6), tot_flops / (sum_w4a16 * 1e9), sum_w4a16 * 52.0);
  };

  for (int32_t M : {1, 4, 16, 512}) {
    run_layer0_bench(M, d_x_H, d_x_O, d_x_I, act_H, act_O, act_I, d_y_bf);
  }

  // Free 512-token FP32 scratch before benchmarking M=1024, 2048 so peak VRAM stays < 950 MiB!
  CHECK_CUDA(cudaFree(d_y_f32)); d_y_f32 = nullptr;
  CHECK_CUDA(cudaFree(d_y_bf));  d_y_bf  = nullptr;
  CHECK_CUDA(cudaFree(d_h_bf));  d_h_bf  = nullptr;
  CHECK_CUDA(cudaFree(d_x_O));   d_x_O   = nullptr;
  CHECK_CUDA(cudaFree(d_x_I));   d_x_I   = nullptr;
  free_nvfp4_act(&act_H);
  free_nvfp4_act(&act_O);
  free_nvfp4_act(&act_I);

  {
    constexpr int32_t kPrefM = 2048;
    __nv_bfloat16 *px_H = nullptr, *px_O = nullptr, *px_I = nullptr, *py_bf = nullptr;
    Nvfp4ActMatrix pa_H{}, pa_O{}, pa_I{};
    CHECK_CUDA(cudaMalloc(&px_H,  static_cast<size_t>(kPrefM) * 6656  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&px_O,  static_cast<size_t>(kPrefM) * 4096  * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&px_I,  static_cast<size_t>(kPrefM) * 19968 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&py_bf, static_cast<size_t>(kPrefM) * 39936 * sizeof(__nv_bfloat16)));
    // Tile valid 512-row data 4x into px_H/O/I so activations are realistic
    for (int rep = 0; rep < 4; ++rep) {
      CHECK_CUDA(cudaMemcpyAsync(px_H + static_cast<size_t>(rep) * 512 * 6656,  h_x_H.data(), h_x_H.size() * 2, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaMemcpyAsync(px_O + static_cast<size_t>(rep) * 512 * 4096,  h_x_O.data(), h_x_O.size() * 2, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaMemcpyAsync(px_I + static_cast<size_t>(rep) * 512 * 19968, h_x_I.data(), h_x_I.size() * 2, cudaMemcpyHostToDevice, stream));
    }
    CHECK_CUDA(alloc_nvfp4_act(kPrefM, 6656,  &pa_H));
    CHECK_CUDA(alloc_nvfp4_act(kPrefM, 4096,  &pa_O));
    CHECK_CUDA(alloc_nvfp4_act(kPrefM, 19968, &pa_I));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    for (int32_t M : {1024, 2048}) {
      run_layer0_bench(M, px_H, px_O, px_I, pa_H, pa_O, pa_I, py_bf);
    }

    free_nvfp4_act(&pa_H);
    free_nvfp4_act(&pa_O);
    free_nvfp4_act(&pa_I);
    CHECK_CUDA(cudaFree(px_H));
    CHECK_CUDA(cudaFree(px_O));
    CHECK_CUDA(cudaFree(px_I));
    CHECK_CUDA(cudaFree(py_bf));
  }

  // Free Layer 0 weights BEFORE loading embed_tokens & lm_head so peak VRAM stays strictly < 1.2 GiB!
  free_nvfp4_matrix(&W_qkvg);
  free_nvfp4_matrix(&W_o);
  free_nvfp4_matrix(&W_gu);
  free_nvfp4_matrix(&W_dn);

  // ---------------------------------------------------------------------------
  // 4. Embedding Gather Verification (Real embed_tokens Slice)
  // ---------------------------------------------------------------------------
  printf("\n=== Embedding Gather Verification (Raw BF16 + Unweighted RMSNorm eps=1e-5) ===\n");
  {
    glimmer::Nvfp4TensorSpec espec{};
    if (!st.find_nvfp4("model.language_model.embed_tokens", &espec)) {
      fprintf(stderr, "FATAL: embed_tokens not found\n");
      return 1;
    }
    // Load first 8192 rows (~30 MiB) to keep VRAM tiny
    constexpr int32_t V_slice = 8192;
    const int32_t H = static_cast<int32_t>(espec.cols);
    std::vector<uint8_t> ew(static_cast<size_t>(V_slice) * (H >> 1));
    std::vector<uint8_t> es(static_cast<size_t>(V_slice) * (H >> 4));
    // Read full shard prefix slice directly via mmap pointer
    std::memcpy(ew.data(), espec.weight->ptr, ew.size());
    std::memcpy(es.data(), espec.weight_scale->ptr, es.size());

    Nvfp4EmbedTable etbl{};
    CHECK_CUDA(upload_nvfp4_embed_table(ew.data(), es.data(), espec.scale_2, V_slice, H, &etbl, stream));

    const int32_t h_ids[4] = {0, 1, 100, 1000};
    int32_t* d_ids = nullptr;
    __nv_bfloat16 *d_raw = nullptr, *d_nrm = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ids, sizeof(h_ids)));
    CHECK_CUDA(cudaMalloc(&d_raw, 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_nrm, 4 * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_ids, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice));

    embed_gather_nvfp4(etbl, d_ids, 4, d_raw, d_nrm, kGlimmerEmbedRmsEps, stream);
    std::vector<__nv_bfloat16> got_raw(4 * H), got_nrm(4 * H);
    CHECK_CUDA(cudaMemcpyAsync(got_raw.data(), d_raw, got_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(got_nrm.data(), d_nrm, got_nrm.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<float> ref_raw(4 * H), ref_nrm(4 * H), f_raw(4 * H), f_nrm(4 * H);
    for (int m = 0; m < 4; ++m) {
      const int32_t tok = h_ids[m];
      double sum_sq = 0.0;
      for (int b = 0; b < (H >> 4); ++b) {
        const float bs = detail::host_fp8_e4m3_to_f32(es[static_cast<size_t>(tok) * (H >> 4) + b]) * espec.scale_2;
        for (int j = 0; j < 8; ++j) {
          const uint8_t byte = ew[static_cast<size_t>(tok) * (H >> 1) + b * 8 + j];
          const float v0 = detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
          const float v1 = detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
          ref_raw[m * H + b * 16 + j * 2 + 0] = v0;
          ref_raw[m * H + b * 16 + j * 2 + 1] = v1;
          sum_sq += static_cast<double>(v0) * v0 + static_cast<double>(v1) * v1;
        }
      }
      const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / H) + kGlimmerEmbedRmsEps);
      for (int k = 0; k < H; ++k) {
        ref_nrm[m * H + k] = ref_raw[m * H + k] * inv_rms;
        f_raw[m * H + k]   = __bfloat162float(got_raw[m * H + k]);
        f_nrm[m * H + k]   = __bfloat162float(got_nrm[m * H + k]);
      }
    }
    const ErrStats er = compare_vec(ref_raw.data(), f_raw.data(), ref_raw.size());
    const ErrStats en = compare_vec(ref_nrm.data(), f_nrm.data(), ref_nrm.size());
    const bool ok = (er.cos_sim >= 0.99999 && en.cos_sim >= 0.99999);
    if (!ok) failures++;
    printf("  Embed Raw  BF16: max=%.2e relL2=%.2e cos=%.7f\n", er.max_abs, er.rel_l2, er.cos_sim);
    printf("  Embed Norm BF16: max=%.2e relL2=%.2e cos=%.7f [%s]\n",
           en.max_abs, en.rel_l2, en.cos_sim, ok ? "PASS" : "FAIL");

    CHECK_CUDA(cudaFree(d_ids));
    CHECK_CUDA(cudaFree(d_raw));
    CHECK_CUDA(cudaFree(d_nrm));
    free_nvfp4_embed_table(&etbl);
  }

  // ---------------------------------------------------------------------------
  // 5. LM-Head Verification & Benchmark (Full 202,048 Vocab + 64K Shortlist)
  // ---------------------------------------------------------------------------
  printf("\n=== LM-Head Verification & Benchmark (Full V=202,048 & W2 64K Shortlist) ===\n");
  {
    glimmer::Nvfp4TensorSpec lspec{};
    if (!st.find_nvfp4("lm_head", &lspec)) {
      fprintf(stderr, "FATAL: lm_head not found\n");
      return 1;
    }
    const int32_t V_full = static_cast<int32_t>(lspec.rows);
    const int32_t H      = static_cast<int32_t>(lspec.cols);

    // 5a. W2 64K Shortlist (repack 65,536 non-contiguous token IDs -> ~239 MB VRAM)
    constexpr int32_t V_short = 65536;
    std::vector<int32_t> short_ids(V_short);
    for (int32_t i = 0; i < V_short; ++i) {
      short_ids[i] = (i * 3 + 7) % V_full;
    }
    Nvfp4Matrix W_short{};
    CHECK_CUDA(repack_nvfp4_shortlist(
        lspec.weight->ptr, lspec.weight_scale->ptr, lspec.scale_2,
        V_full, H, short_ids.data(), V_short, true, &W_short, stream));
    print_mat("LM-64K", W_short);

    LmHeadWorkspace ws{};
    CHECK_CUDA(alloc_lm_head_workspace(16, V_full, 8, &ws));

    float* d_logits = nullptr;
    int32_t *d_arg_id = nullptr, *d_tk_id = nullptr;
    float *d_arg_val = nullptr, *d_tk_val = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, 16ull * V_full * sizeof(float)));  // 12.9 MB
    CHECK_CUDA(cudaMalloc(&d_arg_id, 16 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_arg_val, 16 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tk_id, 16 * 8 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tk_val, 16 * 8 * sizeof(float)));

    // Verify shortlist: softcap=true, softcap=false, lock-free argmax, exact top-8!
    for (bool do_sc : {true, false}) {
      for (int32_t M : {1, 16}) {
        lm_head_nvfp4_bf16(W_short, d_x_H, M, d_logits, nullptr, nullptr, nullptr, nullptr,
                           0, &ws, do_sc, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        lm_head_nvfp4_bf16(W_short, d_x_H, M, nullptr, d_arg_id, d_arg_val, d_tk_id, d_tk_val,
                           8, &ws, do_sc, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);

        std::vector<float> h_log(static_cast<size_t>(M) * V_short);
        std::vector<int32_t> h_aid(M), h_tid(M * 8);
        std::vector<float> h_aval(M), h_tval(M * 8);
        CHECK_CUDA(cudaMemcpyAsync(h_log.data(), d_logits, h_log.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_aid.data(), d_arg_id, M * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_aval.data(), d_arg_val, M * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_tid.data(), d_tk_id, M * 8 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_tval.data(), d_tk_val, M * 8 * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int arg_mism = 0, topk_mism = 0;
        for (int m = 0; m < M; ++m) {
          std::vector<std::pair<float, int32_t>> pairs(V_short);
          for (int v = 0; v < V_short; ++v) {
            pairs[v] = {h_log[static_cast<size_t>(m) * V_short + v], short_ids[v]};
          }
          std::partial_sort(pairs.begin(), pairs.begin() + 8, pairs.end(),
                            [](const auto& a, const auto& b) {
                              if (a.first != b.first) return a.first > b.first;
                              return a.second < b.second;
                            });
          if (h_aid[m] != pairs[0].second || std::abs(h_aval[m] - pairs[0].first) > 1e-5f) arg_mism++;
          for (int k = 0; k < 8; ++k) {
            if (h_tid[m * 8 + k] != pairs[k].second || std::abs(h_tval[m * 8 + k] - pairs[k].first) > 1e-5f) {
              topk_mism++;
            }
          }
        }
        const bool ok = (arg_mism == 0 && topk_mism == 0);
        if (!ok) failures++;
        printf("  Short64K M=%2d softcap=%d | argmax_mism=%d top8_mism=%d (top0: id=%d val=%.4f) [%s]\n",
               M, do_sc ? 1 : 0, arg_mism, topk_mism, h_aid[0], h_aval[0], ok ? "PASS" : "FAIL");
      }
    }

    // Benchmark 64K Shortlist
    for (int32_t M : {1, 16}) {
      const float ms_arg = bench_median_ms(stream, 5, 30, [&]() {
        lm_head_nvfp4_bf16(W_short, d_x_H, M, nullptr, d_arg_id, d_arg_val, nullptr, nullptr,
                           1, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      });
      const float ms_full = bench_median_ms(stream, 5, 30, [&]() {
        lm_head_nvfp4_bf16(W_short, d_x_H, M, d_logits, nullptr, nullptr, nullptr, nullptr,
                           0, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      });
      printf("  Bench LM-64K  M=%2d | fused_argmax=%.3f ms (%.1f GB/s) | full_logits=%.3f ms (%.1f GB/s)\n",
             M, ms_arg, W_short.total_bytes() / (ms_arg * 1e6),
             ms_full, W_short.total_bytes() / (ms_full * 1e6));
    }
    free_nvfp4_matrix(&W_short);

    // 5a-2. W2 96K Shortlist benchmark (~358 MB VRAM)
    {
      constexpr int32_t V_short96 = 98304;
      std::vector<int32_t> short96_ids(V_short96);
      for (int32_t i = 0; i < V_short96; ++i) short96_ids[i] = (i * 2 + 5) % V_full;
      Nvfp4Matrix W_short96{};
      CHECK_CUDA(repack_nvfp4_shortlist(
          lspec.weight->ptr, lspec.weight_scale->ptr, lspec.scale_2,
          V_full, H, short96_ids.data(), V_short96, true, &W_short96, stream));
      print_mat("LM-96K", W_short96);
      for (int32_t M : {1, 16}) {
        const float ms_arg = bench_median_ms(stream, 5, 25, [&]() {
          lm_head_nvfp4_bf16(W_short96, d_x_H, M, nullptr, d_arg_id, d_arg_val, nullptr, nullptr,
                             1, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        });
        const float ms_full = bench_median_ms(stream, 5, 25, [&]() {
          lm_head_nvfp4_bf16(W_short96, d_x_H, M, d_logits, nullptr, nullptr, nullptr, nullptr,
                             0, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        });
        printf("  Bench LM-96K  M=%2d | fused_argmax=%.3f ms (%.1f GB/s) | full_logits=%.3f ms (%.1f GB/s)\n",
               M, ms_arg, W_short96.total_bytes() / (ms_arg * 1e6),
               ms_full, W_short96.total_bytes() / (ms_full * 1e6));
      }
      free_nvfp4_matrix(&W_short96);
    }

    // 5b. Full 202,048 Vocab LM-Head (~735 MB VRAM -> peak stays < 850 MiB!)
    Nvfp4Matrix W_full{};
    CHECK_CUDA(repack_single_nvfp4(
        lspec.weight->ptr, lspec.weight_scale->ptr, V_full, H, lspec.scale_2, 0.0f,
        true, false, &W_full, stream));
    print_mat("LM-202K", W_full);

    // Spot-check CPU reference accuracy on full lm_head (both softcap=true and softcap=false)
    {
      HostNvfp4Segment lseg{lspec.weight->ptr, lspec.weight_scale->ptr, V_full, lspec.scale_2, 0.0f};
      const auto check_rows = make_sample_rows(V_full, 64);
      std::vector<float> ref_raw, ref_sc, gpu_full(V_full), gpu_sub;
      cpu_ref_nvfp4_gemm_rows(&lseg, 1, H, h_x_H.data(), 1, check_rows, ref_raw);
      ref_sc.resize(ref_raw.size());
      for (size_t i = 0; i < ref_raw.size(); ++i) {
        ref_sc[i] = kGlimmerLogitSoftcap * std::tanh(ref_raw[i] * (kGlimmerLogitScale / kGlimmerLogitSoftcap));
      }

      lm_head_nvfp4_bf16(W_full, d_x_H, 1, d_logits, d_arg_id, d_arg_val, nullptr, nullptr,
                         1, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      CHECK_CUDA(cudaMemcpy(gpu_full.data(), d_logits, V_full * sizeof(float), cudaMemcpyDeviceToHost));
      extract_check_rows(gpu_full.data(), 1, V_full, check_rows, gpu_sub);
      const ErrStats esc = compare_vec(ref_sc.data(), gpu_sub.data(), ref_sc.size());

      lm_head_nvfp4_bf16(W_full, d_x_H, 1, d_logits, nullptr, nullptr, nullptr, nullptr,
                         0, &ws, false, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      CHECK_CUDA(cudaMemcpy(gpu_full.data(), d_logits, V_full * sizeof(float), cudaMemcpyDeviceToHost));
      extract_check_rows(gpu_full.data(), 1, V_full, check_rows, gpu_sub);
      const ErrStats eraw = compare_vec(ref_raw.data(), gpu_sub.data(), ref_raw.size());

      const bool ok = (esc.cos_sim >= 0.99999 && eraw.cos_sim >= 0.99999);
      if (!ok) failures++;
      printf("  Full202K M= 1 | softcap=1 max=%.2e cos=%.7f | softcap=0 max=%.2e cos=%.7f [%s]\n",
             esc.max_abs, esc.cos_sim, eraw.max_abs, eraw.cos_sim, ok ? "PASS" : "FAIL");
    }

    for (int32_t M : {1, 16}) {
      const float ms_arg = bench_median_ms(stream, 4, 20, [&]() {
        lm_head_nvfp4_bf16(W_full, d_x_H, M, nullptr, d_arg_id, d_arg_val, nullptr, nullptr,
                           1, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      });
      const float ms_full = bench_median_ms(stream, 4, 20, [&]() {
        lm_head_nvfp4_bf16(W_full, d_x_H, M, d_logits, nullptr, nullptr, nullptr, nullptr,
                           0, &ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
      });
      printf("  Bench LM-202K M=%2d | fused_argmax=%.3f ms (%.1f GB/s) | full_logits=%.3f ms (%.1f GB/s)\n",
             M, ms_arg, W_full.total_bytes() / (ms_arg * 1e6),
             ms_full, W_full.total_bytes() / (ms_full * 1e6));
    }

    free_nvfp4_matrix(&W_full);
    free_lm_head_workspace(&ws);
    CHECK_CUDA(cudaFree(d_logits));
    CHECK_CUDA(cudaFree(d_arg_id));
    CHECK_CUDA(cudaFree(d_arg_val));
    CHECK_CUDA(cudaFree(d_tk_id));
    CHECK_CUDA(cudaFree(d_tk_val));
  }

  CHECK_CUDA(cudaFree(d_x_H));
  CHECK_CUDA(cudaStreamDestroy(stream));

  printf("\n=== SUMMARY: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
