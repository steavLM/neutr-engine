// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_mix1_e8p.cu — Verification, Accuracy & Roofline Benchmark Suite
//                            for Muse Glimmer 1.5 Hadamard-Rotated E8P (2.125 bpw)
//                            & Dual-Precision E8P+1b (3.125 bpw) Dense MLP Engine
//
// Tests on REAL Muse Glimmer 1.5 Layer 24 weights (`./models/Muse-Glimmer-1.5-30B-NVFP4`):
//   1. Exact 9-shell LUT parity + O(1) GPU combinadic solver vs exhaustive 65,536-pt CPU search.
//   2. Exact Raw-NVFP4 vs Planar-P6 GPU packer bit-exactness + packing speed (< 5s for 40L!).
//   3. Exact GPU-vs-CPU kernel parity across M=1, 16, 32, 64 for E8P, E8P+1b, Asymmetric Gate/Up,
//      fused WHT-64 epilogue, and Down fused residual add (`y += x_res`).
//   4. Real Layer 24 weight-domain & output-domain SQNR (dB), Cosine Similarity, relL2 vs NVFP4.
//   5. Clean-L2-flushed benchmark at M=1, 16, 32, 64 vs Planar-P6 baseline + 52L trunk projection.
//   6. On-disk `.mix1_e8p.bin` save + load round-trip bit-exactness check.
//   7. CUDA Graph capture + replay exact verification (M=1 and M=16).
// =============================================================================

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "glimmer_config.h"
#include "glimmer_safetensors.h"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "strata_glimmer_mix1_e8p.cuh"

using namespace glimmer_tc;
using namespace glimmer_tma;
using namespace glimmer_mix1;

#define CHECK_CUDA(x)                                                        \
  do {                                                                       \
    cudaError_t err__ = (x);                                                 \
    if (err__ != cudaSuccess) {                                              \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(err__));                                    \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

// =============================================================================
// Helper Kernels: Clean-L2 Flush, Byte-Floor Roofline, Solver Unit-Test Kernel
// =============================================================================

__global__ __launch_bounds__(256)
void k_clean_l2_flush(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = buf[i];
    acc ^= v.x ^ v.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

__global__ __launch_bounds__(256)
void k_roof_read_v8_ef(const uint4* __restrict__ src, size_t n_v8, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_v8; i += stride) {
    uint4 a, b;
    glimmer_mix1::detail::ld_ef_256b_v8(src + i * 2, a, b);
    acc ^= a.x ^ b.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

__global__ __launch_bounds__(256)
void k_test_encode_8d_batch(
    const float* __restrict__ d_y,
    const uint4* __restrict__ d_e8p_h2,
    int32_t n_vecs,
    uint16_t* __restrict__ out_codes,
    float*    __restrict__ out_errs) {
  __shared__ uint4 s_lut[256];
  s_lut[threadIdx.x] = d_e8p_h2[threadIdx.x];
  __syncthreads();
  const int32_t idx = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
  if (idx >= n_vecs) return;
  const float* yp = d_y + idx * 8;
  uint16_t code = 0u;
  uint8_t rb = 0u;
  float wq = 0.0f, qq = 0.0f;
  glimmer_mix1::detail::encode_8d_e8p_exact<false>(
      yp[0], yp[1], yp[2], yp[3], yp[4], yp[5], yp[6], yp[7],
      s_lut, code, rb, wq, qq);
  float y2 = 0.0f;
  for (int j = 0; j < 8; ++j) y2 += yp[j] * yp[j];
  out_codes[idx] = code;
  out_errs[idx]  = fmaxf(0.0f, y2 - 2.0f * wq + qq);
}

// =============================================================================
// Timing, Accuracy & Host Reference Helpers
// =============================================================================

struct BenchRes {
  float min_ms = 0.0f;
  float med_ms = 0.0f;
  float p90_ms = 0.0f;
};

template <typename Fn>
static BenchRes bench_trials(
    cudaStream_t stream,
    const uint4* d_flush, size_t flush_u4, uint32_t* d_sink,
    bool do_flush, int warmup, int trials, Fn fn) {
  for (int i = 0; i < warmup; ++i) {
    if (do_flush) k_clean_l2_flush<<<96, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
    fn();
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  std::vector<float> v;
  v.reserve(trials);
  for (int i = 0; i < trials; ++i) {
    if (do_flush) k_clean_l2_flush<<<96, 256, 0, stream>>>(d_flush, flush_u4, d_sink);
    CHECK_CUDA(cudaEventRecord(e0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    v.push_back(ms);
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(v.begin(), v.end());
  return {v[0], v[trials / 2], v[(trials * 9) / 10]};
}

struct AccStats {
  double sqnr_db = 0.0;
  double cos_sim = 0.0;
  double rel_l2  = 0.0;
  double max_abs = 0.0;
};

static AccStats compute_stats(const float* ref, const float* got, size_t n) {
  double dot = 0.0, nr = 0.0, ng = 0.0, diff2 = 0.0, max_a = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    const double d = std::abs(r - g);
    if (d > max_a) max_a = d;
    diff2 += d * d;
    dot   += r * g;
    nr    += r * r;
    ng    += g * g;
  }
  AccStats s{};
  s.max_abs = max_a;
  s.rel_l2  = (nr > 0.0) ? std::sqrt(diff2 / nr) : 0.0;
  s.cos_sim = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
  s.sqnr_db = (diff2 > 1e-30 && nr > 0.0) ? (10.0 * std::log10(nr / diff2)) : 99.0;
  return s;
}

static inline uint32_t xorshift32(uint32_t& s) {
  s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s;
}

static void fill_bf16(std::vector<__nv_bfloat16>& dst, size_t n, uint32_t seed, float scale = 1.0f) {
  dst.resize(n);
  uint32_t st = seed;
  for (size_t i = 0; i < n; ++i) {
    float u = 0.0f;
    for (int k = 0; k < 4; ++k) u += (static_cast<float>(xorshift32(st) & 0xFFFFu) / 32768.0f) - 1.0f;
    dst[i] = __float2bfloat16_rn(u * 0.866f * scale);
  }
}

static void load_nvfp4_host(
    const glimmer::SafetensorsStore& st, const std::string& prefix,
    std::vector<uint8_t>& h_w, std::vector<uint8_t>& h_s,
    HostNvfp4Segment& seg, int32_t& K_out) {
  glimmer::Nvfp4TensorSpec spec{};
  if (!st.find_nvfp4(prefix, &spec)) {
    fprintf(stderr, "FATAL: failed to find %s\n", prefix.c_str());
    std::exit(1);
  }
  h_w.resize(spec.weight->nbytes);
  h_s.resize(spec.weight_scale->nbytes);
  if (!st.read_tensor(*spec.weight, h_w.data(), h_w.size()) ||
      !st.read_tensor(*spec.weight_scale, h_s.data(), h_s.size())) {
    fprintf(stderr, "FATAL: failed to read %s\n", prefix.c_str());
    std::exit(1);
  }
  seg.weight       = h_w.data();
  seg.weight_scale = h_s.data();
  seg.rows         = static_cast<int32_t>(spec.rows);
  seg.scale_2      = spec.scale_2;
  seg.input_scale  = spec.has_input_scale ? spec.act_scale : 0.0f;
  K_out            = static_cast<int32_t>(spec.cols);
}

static void dequant_nvfp4_row_cpu(
    const HostNvfp4Segment& seg, int32_t row, int32_t K, float* dst) {
  const uint8_t* qw = seg.weight + static_cast<size_t>(row) * (K >> 1);
  const uint8_t* sw = seg.weight_scale + static_cast<size_t>(row) * (K >> 4);
  const float s2    = seg.scale_2;
  for (int32_t b = 0; b < (K >> 4); ++b) {
    const float bs = glimmer_tc::detail::host_fp8_e4m3_to_f32(sw[b]) * s2;
    for (int32_t j = 0; j < 8; ++j) {
      const uint8_t byte = qw[b * 8 + j];
      dst[b * 16 + j * 2 + 0] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
      dst[b * 16 + j * 2 + 1] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
    }
  }
}

static inline float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }

static void download_mix1_matrix(
    const GlimmerMix1Matrix& mat,
    std::vector<uint8_t>& h_q, std::vector<uint8_t>& h_r, std::vector<uint8_t>& h_s) {
  h_q.resize(mat.q_bytes());
  h_r.resize(mat.r_bytes());
  h_s.resize(mat.s_bytes());
  CHECK_CUDA(cudaMemcpy(h_q.data(), mat.d_q, h_q.size(), cudaMemcpyDeviceToHost));
  if (!h_r.empty()) CHECK_CUDA(cudaMemcpy(h_r.data(), mat.d_r, h_r.size(), cudaMemcpyDeviceToHost));
  CHECK_CUDA(cudaMemcpy(h_s.data(), mat.d_s, h_s.size(), cudaMemcpyDeviceToHost));
}

static std::vector<int32_t> sample_rows(int32_t N, int32_t count = 128) {
  std::vector<int32_t> r;
  const int32_t step = std::max<int32_t>(1, N / count);
  for (int32_t i = 0; i < N && static_cast<int32_t>(r.size()) < count; i += step) r.push_back(i);
  if (r.back() != N - 1) r.push_back(N - 1);
  return r;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string model_dir = (argc > 1)
      ? argv[1]
      : "./models/Muse-Glimmer-1.5-30B-NVFP4";
  const int32_t layer_id = (argc > 2) ? std::atoi(argv[2]) : 24;

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("================================================================================\n");
  printf(" Muse Glimmer 1.5 MIX1 E8P (2.125 bpw) / E8P+1b (3.125 bpw) Verification & Bench\n");
  printf(" Device: %s (cc %d.%d, %d SMs, L2=%.1f MiB) | Real Layer %d\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0), layer_id);
  printf("================================================================================\n\n");

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  int failures = 0;

  // ===========================================================================
  // 1. Unit Tests: LUT Parity & O(1) 9-Shell Combinadic Solver vs Brute-Force
  // ===========================================================================
  printf("=== 1. Unit Tests: E8P LUT Parity & O(1) 9-Shell Solver vs 65,536-pt Brute Force ===\n");
  GlimmerMix1Workspace ws{};
  CHECK_CUDA(ws.init(64, kGlimmerHidden, kGlimmerInter, stream));
  {
    const bool lut_ok = verify_e8p_lut(ws.h_lut);
    printf("  LUT 256-entry D8+1/2 mod-4 parity invariant: [%s]\n", lut_ok ? "PASS" : "FAIL");
    if (!lut_ok) failures++;

    constexpr int32_t kNVec = 4096;
    std::vector<float> h_y(kNVec * 8);
    uint32_t st = 0x12345678u;
    for (int32_t i = 0; i < kNVec * 8; ++i) {
      float u = 0.0f;
      for (int k = 0; k < 6; ++k) u += (static_cast<float>(xorshift32(st) & 0xFFFFu) / 32768.0f) - 1.0f;
      h_y[i] = u * 1.35f;  // spans shells 0..8 including outliers!
    }
    float *d_y = nullptr, *d_errs = nullptr;
    uint16_t* d_codes = nullptr;
    CHECK_CUDA(cudaMalloc(&d_y,     h_y.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_codes, kNVec * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_errs,  kNVec * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_test_encode_8d_batch<<<(kNVec + 255) / 256, 256, 0, stream>>>(d_y, ws.d_e8p_h2, kNVec, d_codes, d_errs);
    std::vector<uint16_t> h_codes(kNVec);
    std::vector<float>    h_errs(kNVec);
    CHECK_CUDA(cudaMemcpyAsync(h_codes.data(), d_codes, kNVec * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(h_errs.data(),  d_errs,  kNVec * sizeof(float),    cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_codes));
    CHECK_CUDA(cudaFree(d_errs));

    double max_err_gap = 0.0;
    int exact_matches = 0;
    for (int32_t i = 0; i < kNVec; ++i) {
      float bf_err = 0.0f;
      const uint16_t bf_code = cpu_e8p_encode_8d_bruteforce(&h_y[i * 8], ws.h_lut, &bf_err);
      const double gap = std::abs(static_cast<double>(h_errs[i]) - static_cast<double>(bf_err));
      if (gap > max_err_gap) max_err_gap = gap;
      if (h_codes[i] == bf_code || gap < 1e-4) exact_matches++;
    }
    const bool solver_ok = (exact_matches == kNVec && max_err_gap < 2e-3);
    if (!solver_ok) failures++;
    printf("  O(1) 9-shell GPU solver vs 65,536-pt brute-force (%d vecs): match=%d/%d max_dist_gap=%.2e [%s]\n\n",
           kNVec, exact_matches, kNVec, max_err_gap, solver_ok ? "PASS" : "FAIL");
  }

  // ===========================================================================
  // 2. Live GB10 Byte-Floor Measurement (240 MiB, Clean-L2-Flushed)
  // ===========================================================================
  const size_t flush_bytes = 48ull * 1024 * 1024;
  uint4* d_flush = nullptr;
  uint32_t* d_sink = nullptr;
  CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
  CHECK_CUDA(cudaMalloc(&d_sink, 1024));
  CHECK_CUDA(cudaMemset(d_flush, 0x11, flush_bytes));
  const size_t flush_u4 = flush_bytes / 16;

  double byte_floor_gbs = 244.0;
  {
    const size_t roof_bytes = 240ull * 1024 * 1024;
    uint8_t* d_a = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, roof_bytes));
    CHECK_CUDA(cudaMemset(d_a, 0x5A, roof_bytes));
    CHECK_CUDA(cudaDeviceSynchronize());
    BenchRes r_v8 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
      k_roof_read_v8_ef<<<48, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_a), roof_bytes / 32, d_sink);
    });
    byte_floor_gbs = static_cast<double>(roof_bytes) / (r_v8.min_ms * 1e6);
    printf("=== 2. Live Spark GB10 LPDDR5X Read Byte Floor (240 MiB v8+EF) ===\n");
    printf("  READ v8+EF (48x256): min=%.3f ms (%.2f GB/s) | med=%.3f ms (%.2f GB/s)\n\n",
           r_v8.min_ms, byte_floor_gbs, r_v8.med_ms, static_cast<double>(roof_bytes) / (r_v8.med_ms * 1e6));
    CHECK_CUDA(cudaFree(d_a));
  }

  // ===========================================================================
  // 3. Load Real Layer 24 NVFP4 Weights & GPU-Pack to Planar-P6 + E8P + E8P+1b
  // ===========================================================================
  glimmer::SafetensorsStore st;
  if (!st.open(model_dir, /*use_odirect=*/false)) {
    fprintf(stderr, "FATAL: cannot open %s\n", model_dir.c_str());
    return 1;
  }

  std::vector<uint8_t> h_mgw, h_mgs, h_muw, h_mus, h_mdw, h_mds;
  HostNvfp4Segment smg{}, smu{}, smd{};
  int32_t Kmg = 0, Kmu = 0, Kmd = 0;
  const std::string pfx = "model.language_model.layers." + std::to_string(layer_id) + ".";
  load_nvfp4_host(st, pfx + "mlp.gate_proj", h_mgw, h_mgs, smg, Kmg);
  load_nvfp4_host(st, pfx + "mlp.up_proj",   h_muw, h_mus, smu, Kmu);
  load_nvfp4_host(st, pfx + "mlp.down_proj", h_mdw, h_mds, smd, Kmd);
  st.close();

  Nvfp4Matrix W_gu_p6{}, W_dn_p6{};
  CHECK_CUDA(repack_gate_up_slab(smg, smu, Kmg, true, &W_gu_p6, stream));
  CHECK_CUDA(repack_single_nvfp4(smd.weight, smd.weight_scale, smd.rows, Kmd, smd.scale_2, smd.input_scale,
                                 true, true, &W_dn_p6, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  const uint64_t smask = default_hadamard_sign_mask64();

  // Time GPU packing directly from Planar-P6 AND from raw host NVFP4!
  GlimmerMix1Layer L_e8p{}, L_e8p1b{}, L_raw_chk{};
  auto time_gpu_ms = [&](auto fn) -> float {
    cudaEvent_t e0, e1;
    CHECK_CUDA(cudaEventCreate(&e0));
    CHECK_CUDA(cudaEventCreate(&e1));
    CHECK_CUDA(cudaEventRecord(e0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    CHECK_CUDA(cudaEventDestroy(e0));
    CHECK_CUDA(cudaEventDestroy(e1));
    return ms;
  };

  // Pre-allocate before timing pure GPU packing kernel latency
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerInter, kGlimmerHidden, GLIMMER_MIX1_FMT_E8P_2125,   smask, &L_e8p.gateup.gate));
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerInter, kGlimmerHidden, GLIMMER_MIX1_FMT_E8P_2125,   smask, &L_e8p.gateup.up));
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerHidden, kGlimmerInter, GLIMMER_MIX1_FMT_E8P_2125,   smask, &L_e8p.down));
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerInter, kGlimmerHidden, GLIMMER_MIX1_FMT_E8P1B_3125, smask, &L_e8p1b.gateup.gate));
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerInter, kGlimmerHidden, GLIMMER_MIX1_FMT_E8P1B_3125, smask, &L_e8p1b.gateup.up));
  CHECK_CUDA(alloc_mix1_matrix(kGlimmerHidden, kGlimmerInter, GLIMMER_MIX1_FMT_E8P1B_3125, smask, &L_e8p1b.down));

  // Warmup once, then time pure GPU pack of full Layer 24 (Gate + Up + Down)
  CHECK_CUDA(pack_planar_mlp_layer_to_mix1(W_gu_p6, W_dn_p6,
      GLIMMER_MIX1_FMT_E8P_2125, GLIMMER_MIX1_FMT_E8P_2125, GLIMMER_MIX1_FMT_E8P_2125,
      smask, ws.d_e8p_h2, &L_e8p, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  const float pack_e8p_ms = time_gpu_ms([&]() {
    CHECK_CUDA(pack_planar_mlp_layer_to_mix1(W_gu_p6, W_dn_p6,
        GLIMMER_MIX1_FMT_E8P_2125, GLIMMER_MIX1_FMT_E8P_2125, GLIMMER_MIX1_FMT_E8P_2125,
        smask, ws.d_e8p_h2, &L_e8p, stream));
  });
  const float pack_e8p1b_ms = time_gpu_ms([&]() {
    CHECK_CUDA(pack_planar_mlp_layer_to_mix1(W_gu_p6, W_dn_p6,
        GLIMMER_MIX1_FMT_E8P1B_3125, GLIMMER_MIX1_FMT_E8P1B_3125, GLIMMER_MIX1_FMT_E8P1B_3125,
        smask, ws.d_e8p_h2, &L_e8p1b, stream));
  });

  // Also pack from RAW host NVFP4 and verify 100% bit-exact parity with Planar-P6 packer!
  auto t_raw0 = std::chrono::steady_clock::now();
  CHECK_CUDA(pack_gate_up_host_to_mix1(smg, smu, Kmg,
      GLIMMER_MIX1_FMT_E8P_2125, GLIMMER_MIX1_FMT_E8P_2125, smask, ws.d_e8p_h2, &L_raw_chk.gateup, stream));
  CHECK_CUDA(pack_nvfp4_host_to_mix1_matrix(smd.weight, smd.weight_scale, smd.scale_2,
      smd.rows, Kmd, GLIMMER_MIX1_FMT_E8P_2125, smask, ws.d_e8p_h2, &L_raw_chk.down, stream));
  auto t_raw1 = std::chrono::steady_clock::now();
  const double pack_raw_h2d_ms = std::chrono::duration<double, std::milli>(t_raw1 - t_raw0).count();

  printf("=== 3. GPU Packing Speed & Bit-Exact Raw-vs-Planar Parity (Layer %d) ===\n", layer_id);
  printf("  Planar-P6 MLP size : %6.2f MiB (GateUp=%.2f MiB, Down=%.2f MiB)\n",
         (W_gu_p6.total_bytes() + W_dn_p6.total_bytes()) / (1024.0 * 1024.0),
         W_gu_p6.total_bytes() / (1024.0 * 1024.0), W_dn_p6.total_bytes() / (1024.0 * 1024.0));
  printf("  E8P   2.125 bpw    : %6.2f MiB (%.1f%% bytes vs P6) | GPU pack=%.2f ms/layer -> 40L = %.2f s\n",
         L_e8p.total_bytes() / (1024.0 * 1024.0),
         100.0 * static_cast<double>(L_e8p.total_bytes()) / static_cast<double>(W_gu_p6.total_bytes() + W_dn_p6.total_bytes()),
         pack_e8p_ms, pack_e8p_ms * 40.0 / 1000.0);
  printf("  E8P1B 3.125 bpw    : %6.2f MiB (%.1f%% bytes vs P6) | GPU pack=%.2f ms/layer -> 40L = %.2f s\n",
         L_e8p1b.total_bytes() / (1024.0 * 1024.0),
         100.0 * static_cast<double>(L_e8p1b.total_bytes()) / static_cast<double>(W_gu_p6.total_bytes() + W_dn_p6.total_bytes()),
         pack_e8p1b_ms, pack_e8p1b_ms * 40.0 / 1000.0);
  printf("  Raw Host->GPU pack : %.2f ms/layer (incl. H2D+alloc) -> 40L = %.2f s [< 5.0 s: %s]\n",
         pack_raw_h2d_ms, pack_raw_h2d_ms * 40.0 / 1000.0,
         (pack_raw_h2d_ms * 40.0 / 1000.0 < 5.0) ? "PASS" : "WARN");

  // Verify bit-exact parity between Raw-NVFP4 packer and Planar-P6 packer
  {
    std::vector<uint8_t> qa, ra, sa, qb, rb, sb;
    download_mix1_matrix(L_e8p.gateup.gate, qa, ra, sa);
    download_mix1_matrix(L_raw_chk.gateup.gate, qb, rb, sb);
    bool g_eq = (qa == qb && sa == sb);
    download_mix1_matrix(L_e8p.down, qa, ra, sa);
    download_mix1_matrix(L_raw_chk.down, qb, rb, sb);
    bool d_eq = (qa == qb && sa == sb);
    bool ok = g_eq && d_eq;
    if (!ok) failures++;
    printf("  Raw-NVFP4 vs Planar-P6 GPU Packer bit-exact parity: Gate=%s Down=%s [%s]\n\n",
           g_eq ? "EXACT" : "DIFF", d_eq ? "EXACT" : "DIFF", ok ? "PASS" : "FAIL");
  }
  free_mix1_layer(&L_raw_chk);

  // ===========================================================================
  // 4. Real Layer 24 Weight-Domain Accuracy (SQNR dB, Cosine, relL2 vs NVFP4)
  // ===========================================================================
  printf("=== 4. Real Layer %d Weight-Domain Accuracy (E8P & E8P+1b vs Exact NVFP4) ===\n", layer_id);
  auto eval_weight_acc = [&](const char* label, const HostNvfp4Segment& seg, const GlimmerMix1Matrix& mat) {
    std::vector<uint8_t> hq, hr, hs;
    download_mix1_matrix(mat, hq, hr, hs);
    const auto rows = sample_rows(mat.N, 256);
    std::vector<float> ref_all, got_all;
    ref_all.reserve(rows.size() * mat.K);
    got_all.reserve(rows.size() * mat.K);
    std::vector<float> rw(mat.K), gw(mat.K);
    for (int32_t r : rows) {
      dequant_nvfp4_row_cpu(seg, r, mat.K, rw.data());
      cpu_dequant_row_unrot(mat.fmt, hq.data(), hr.empty() ? nullptr : hr.data(), hs.data(),
                            r, mat.K, ws.h_lut, mat.hadamard_sign_mask, gw.data());
      ref_all.insert(ref_all.end(), rw.begin(), rw.end());
      got_all.insert(got_all.end(), gw.begin(), gw.end());
    }
    AccStats s = compute_stats(ref_all.data(), got_all.data(), ref_all.size());
    printf("  %-18s %-11s | SQNR = %5.2f dB | cos = %.6f | relL2 = %.5f\n",
           label, format_name(mat.fmt), s.sqnr_db, s.cos_sim, s.rel_l2);
    return s;
  };
  AccStats wg_2 = eval_weight_acc("L24 mlp.gate_proj", smg, L_e8p.gateup.gate);
  AccStats wu_2 = eval_weight_acc("L24 mlp.up_proj",   smu, L_e8p.gateup.up);
  AccStats wd_2 = eval_weight_acc("L24 mlp.down_proj", smd, L_e8p.down);
  AccStats wg_3 = eval_weight_acc("L24 mlp.gate_proj", smg, L_e8p1b.gateup.gate);
  AccStats wu_3 = eval_weight_acc("L24 mlp.up_proj",   smu, L_e8p1b.gateup.up);
  AccStats wd_3 = eval_weight_acc("L24 mlp.down_proj", smd, L_e8p1b.down);
  if (wg_2.sqnr_db < 10.0 || wd_2.sqnr_db < 10.0 || wg_3.sqnr_db < 15.0 || wd_3.sqnr_db < 15.0) {
    failures++;
    printf("  [FAIL] Weight SQNR below expected lattice floor!\n");
  }
  printf("\n");

  // ===========================================================================
  // 5. Kernel Parity (vs Exact CPU E8P Ref) & Output-Domain Accuracy (vs NVFP4)
  // ===========================================================================
  constexpr int32_t kMaxM = 64;
  std::vector<__nv_bfloat16> h_x_H, h_x_I, h_x_res;
  fill_bf16(h_x_H,   kMaxM * kGlimmerHidden, 11111u, 0.8f);
  fill_bf16(h_x_I,   kMaxM * kGlimmerInter,  22222u, 0.5f);
  fill_bf16(h_x_res, kMaxM * kGlimmerHidden, 33333u, 0.4f);

  __nv_bfloat16 *d_x_H = nullptr, *d_x_I = nullptr, *d_x_res = nullptr;
  __nv_bfloat16 *d_act_bf = nullptr, *d_y_bf = nullptr;
  float *d_act_f32 = nullptr, *d_y_f32 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x_H,     h_x_H.size()   * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_I,     h_x_I.size()   * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_res,   h_x_res.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_act_bf,  kMaxM * kGlimmerInter  * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_y_bf,    kMaxM * kGlimmerHidden * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_act_f32, kMaxM * kGlimmerInter  * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_f32,   kMaxM * kGlimmerHidden * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x_H,   h_x_H.data(),   h_x_H.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_I,   h_x_I.data(),   h_x_I.size()   * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_res, h_x_res.data(), h_x_res.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  printf("=== 5. Kernel-vs-CPU Exact Parity & Real Output SQNR (M = 1, 16, 32, 64) ===\n");
  // Precompute CPU dequantized E8P & E8P+1b rows for exact kernel verification
  const auto chk_gu_rows = sample_rows(kGlimmerInter, 64);
  const auto chk_dn_rows = sample_rows(kGlimmerHidden, 64);

  auto verify_layer_kernels = [&](const char* tag, const GlimmerMix1Layer& L) {
    std::vector<uint8_t> gq, gr, gs, uq, ur, us, dq, dr, ds;
    download_mix1_matrix(L.gateup.gate, gq, gr, gs);
    download_mix1_matrix(L.gateup.up,   uq, ur, us);
    download_mix1_matrix(L.down,        dq, dr, ds);

    // Precompute sample rotated rows for CPU exact reference
    std::vector<std::vector<float>> cg_rot(chk_gu_rows.size(), std::vector<float>(kGlimmerHidden));
    std::vector<std::vector<float>> cu_rot(chk_gu_rows.size(), std::vector<float>(kGlimmerHidden));
    std::vector<std::vector<float>> cd_rot(chk_dn_rows.size(), std::vector<float>(kGlimmerInter));
    for (size_t i = 0; i < chk_gu_rows.size(); ++i) {
      cpu_dequant_row_rot(L.gateup.gate.fmt, gq.data(), gr.empty() ? nullptr : gr.data(), gs.data(),
                          chk_gu_rows[i], kGlimmerHidden, ws.h_lut, cg_rot[i].data());
      cpu_dequant_row_rot(L.gateup.up.fmt, uq.data(), ur.empty() ? nullptr : ur.data(), us.data(),
                          chk_gu_rows[i], kGlimmerHidden, ws.h_lut, cu_rot[i].data());
    }
    for (size_t i = 0; i < chk_dn_rows.size(); ++i) {
      cpu_dequant_row_rot(L.down.fmt, dq.data(), dr.empty() ? nullptr : dr.data(), ds.data(),
                          chk_dn_rows[i], kGlimmerInter, ws.h_lut, cd_rot[i].data());
    }

    for (int32_t M : {1, 16, 32, 64}) {
      // 1) GateUp + SwiGLU (+ fused WHT-64 into ws.d_act_rot_h)
      CHECK_CUDA(cudaMemsetAsync(d_act_f32, 0, static_cast<size_t>(M) * kGlimmerInter * sizeof(float), stream));
      fused_gate_up_swiglu_mix1(L.gateup, d_x_H, M, ws, d_act_bf, ws.d_act_rot_h, d_act_f32, stream);
      CHECK_CUDA(cudaGetLastError());
      std::vector<float> got_gu(static_cast<size_t>(M) * kGlimmerInter);
      CHECK_CUDA(cudaMemcpyAsync(got_gu.data(), d_act_f32, got_gu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      auto e4m3_to_f32_host = [](uint8_t u) -> float {
        const float s = (u & 0x80u) ? -1.0f : 1.0f;
        const int e = (u >> 3) & 0x0F;
        const int m = u & 0x07;
        if (e == 0) return s * ldexpf(static_cast<float>(m), -9);
        if (e == 15 && m == 7) return 0.0f;
        return s * ldexpf(static_cast<float>(8 + m), e - 10);
      };

      // CPU exact E8P reference for sampled GateUp rows (both unquantized FP32 & exact W2A8 FP8 parity!)
      std::vector<float> ref_sub(M * chk_gu_rows.size()), ref_q_sub(M * chk_gu_rows.size()), got_sub(M * chk_gu_rows.size());
      std::vector<float> x_rot_cpu(kGlimmerHidden), x_f32(kGlimmerHidden);
      std::vector<uint8_t> h_x_fp8;
      std::vector<float>   h_x_sc;
      if (M > 1) {
        h_x_fp8.resize(static_cast<size_t>(M) * kGlimmerHidden);
        h_x_sc.resize(static_cast<size_t>(M));
        CHECK_CUDA(cudaMemcpy(h_x_fp8.data(), ws.d_x_rot_fp8, h_x_fp8.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_x_sc.data(),  ws.d_x_rot_sc,  h_x_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
      }
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t k = 0; k < kGlimmerHidden; ++k) x_f32[k] = __bfloat162float(h_x_H[m * kGlimmerHidden + k]);
        for (int32_t b = 0; b < (kGlimmerHidden >> 6); ++b)
          cpu_fwht64(&x_f32[b * 64], &x_rot_cpu[b * 64], smask);
        for (size_t ci = 0; ci < chk_gu_rows.size(); ++ci) {
          double dg = 0.0, du = 0.0, dg_q = 0.0, du_q = 0.0;
          const float xsc = (M > 1) ? h_x_sc[m] : 1.0f;
          for (int32_t k = 0; k < kGlimmerHidden; ++k) {
            dg += static_cast<double>(cg_rot[ci][k]) * static_cast<double>(x_rot_cpu[k]);
            du += static_cast<double>(cu_rot[ci][k]) * static_cast<double>(x_rot_cpu[k]);
            if (M > 1) {
              const double xq = static_cast<double>(e4m3_to_f32_host(h_x_fp8[static_cast<size_t>(m) * kGlimmerHidden + k])) * xsc;
              dg_q += static_cast<double>(cg_rot[ci][k]) * xq;
              du_q += static_cast<double>(cu_rot[ci][k]) * xq;
            }
          }
          ref_sub[m * chk_gu_rows.size() + ci]   = cpu_silu(static_cast<float>(dg)) * static_cast<float>(du);
          ref_q_sub[m * chk_gu_rows.size() + ci] = (M > 1) ? (cpu_silu(static_cast<float>(dg_q)) * static_cast<float>(du_q))
                                                           : ref_sub[m * chk_gu_rows.size() + ci];
          got_sub[m * chk_gu_rows.size() + ci]   = got_gu[static_cast<size_t>(m) * kGlimmerInter + chk_gu_rows[ci]];
        }
      }
      AccStats eg_exact = compute_stats(ref_q_sub.data(), got_sub.data(), ref_q_sub.size());
      AccStats eg_fp32  = compute_stats(ref_sub.data(),   got_sub.data(), ref_sub.size());

      // Also verify fused WHT-64 `ws.d_act_rot_h` vs standalone CPU WHT-64 of `got_gu`!
      std::vector<__half> got_rot_h(static_cast<size_t>(M) * kGlimmerInter);
      CHECK_CUDA(cudaMemcpy(got_rot_h.data(), ws.d_act_rot_h, got_rot_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
      std::vector<float> ref_arot(kGlimmerInter), got_arot(kGlimmerInter);
      for (int32_t b = 0; b < (kGlimmerInter >> 6); ++b) {
        cpu_fwht64(&got_gu[(M - 1) * kGlimmerInter + b * 64], &ref_arot[b * 64], smask);
      }
      for (int32_t k = 0; k < kGlimmerInter; ++k) {
        got_arot[k] = __half2float(got_rot_h[(M - 1) * kGlimmerInter + k]);
      }
      AccStats erot = compute_stats(ref_arot.data(), got_arot.data(), kGlimmerInter);

      // 2) Down Projection (+ fused residual add `y += x_res`)
      CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * kGlimmerHidden * sizeof(float), stream));
      down_proj_mix1(L.down, d_x_I, nullptr, M, ws, d_x_res, d_y_bf, d_y_f32, stream);
      CHECK_CUDA(cudaGetLastError());
      std::vector<float> got_dn(static_cast<size_t>(M) * kGlimmerHidden);
      CHECK_CUDA(cudaMemcpyAsync(got_dn.data(), d_y_f32, got_dn.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      std::vector<uint8_t> h_a_fp8;
      std::vector<float>   h_a_sc;
      if (M > 1) {
        h_a_fp8.resize(static_cast<size_t>(M) * kGlimmerInter);
        h_a_sc.resize(static_cast<size_t>(M));
        CHECK_CUDA(cudaMemcpy(h_a_fp8.data(), ws.d_act_rot_fp8, h_a_fp8.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_a_sc.data(),  ws.d_act_rot_sc,  h_a_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
      }
      std::vector<float> ref_dsub(M * chk_dn_rows.size()), ref_dq_sub(M * chk_dn_rows.size()), got_dsub(M * chk_dn_rows.size());
      std::vector<float> a_rot_cpu(kGlimmerInter), a_f32(kGlimmerInter);
      for (int32_t m = 0; m < M; ++m) {
        for (int32_t k = 0; k < kGlimmerInter; ++k) a_f32[k] = __bfloat162float(h_x_I[m * kGlimmerInter + k]);
        for (int32_t b = 0; b < (kGlimmerInter >> 6); ++b)
          cpu_fwht64(&a_f32[b * 64], &a_rot_cpu[b * 64], smask);
        const float asc = (M > 1) ? h_a_sc[m] : 1.0f;
        for (size_t ci = 0; ci < chk_dn_rows.size(); ++ci) {
          double dd = 0.0, dd_q = 0.0;
          for (int32_t k = 0; k < kGlimmerInter; ++k) {
            dd += static_cast<double>(cd_rot[ci][k]) * static_cast<double>(a_rot_cpu[k]);
            if (M > 1) {
              const double aq = static_cast<double>(e4m3_to_f32_host(h_a_fp8[static_cast<size_t>(m) * kGlimmerInter + k])) * asc;
              dd_q += static_cast<double>(cd_rot[ci][k]) * aq;
            }
          }
          const float res = __bfloat162float(h_x_res[m * kGlimmerHidden + chk_dn_rows[ci]]);
          ref_dsub[m * chk_dn_rows.size() + ci]   = static_cast<float>(dd) + res;
          ref_dq_sub[m * chk_dn_rows.size() + ci] = (M > 1) ? (static_cast<float>(dd_q) + res)
                                                            : ref_dsub[m * chk_dn_rows.size() + ci];
          got_dsub[m * chk_dn_rows.size() + ci]   = got_dn[static_cast<size_t>(m) * kGlimmerHidden + chk_dn_rows[ci]];
        }
      }
      AccStats ed_exact = compute_stats(ref_dq_sub.data(), got_dsub.data(), ref_dq_sub.size());
      AccStats ed_fp32  = compute_stats(ref_dsub.data(),   got_dsub.data(), ref_dsub.size());

      const bool ok = (eg_exact.cos_sim >= 0.99998 && eg_exact.rel_l2 < 5e-3 &&
                       eg_fp32.cos_sim  >= 0.9990  &&
                       erot.cos_sim     >= 0.9999  &&
                       ed_exact.cos_sim >= 0.99998 && ed_exact.rel_l2 < 5e-3 &&
                       ed_fp32.cos_sim  >= 0.9995);
      if (!ok) failures++;
      printf("  %-10s M=%2d | GU exact: cos=%.6f relL2=%.2e (fp32=%.5f, WHT=%.6f) | Dn exact: cos=%.6f relL2=%.2e (fp32=%.5f) [%s]\n",
             tag, M, eg_exact.cos_sim, eg_exact.rel_l2, eg_fp32.cos_sim, erot.cos_sim,
             ed_exact.cos_sim, ed_exact.rel_l2, ed_fp32.cos_sim, ok ? "PASS" : "FAIL");
    }
  };

  verify_layer_kernels("E8P-2.125",  L_e8p);
  verify_layer_kernels("E8P1B-3.125", L_e8p1b);

  // Asymmetric Gate=E8P+1b / Up=E8P / Down=E8P check at M=1 & M=16
  {
    GlimmerMix1Layer L_asym{};
    L_asym.gateup.gate = L_e8p1b.gateup.gate; L_asym.gateup.gate.d_slab_owned = nullptr;
    L_asym.gateup.up   = L_e8p.gateup.up;     L_asym.gateup.up.d_slab_owned   = nullptr;
    L_asym.down        = L_e8p.down;          L_asym.down.d_slab_owned        = nullptr;
    verify_layer_kernels("Asym-G3U2", L_asym);
  }

  // Real Layer 24 Output-Domain SQNR / Cosine vs Exact NVFP4 W4A16 (GateUp+SwiGLU, Down, Full MLP)
  printf("\n=== 6. Real Layer %d Output-Domain SQNR/Cosine vs Exact NVFP4 (M=16) ===\n", layer_id);
  {
    constexpr int32_t M = 16;
    __nv_bfloat16 *d_gu_tmp = nullptr, *d_act_ref = nullptr;
    float *d_dn_ref = nullptr, *d_mlp_ref = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gu_tmp,  M * 39936 * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_act_ref, M * kGlimmerInter * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dn_ref,  M * kGlimmerHidden * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_mlp_ref, M * kGlimmerHidden * sizeof(float)));

    glimmer_tc::fused_gate_up_swiglu_w4a16(W_gu_p6, d_x_H, M, d_gu_tmp, d_act_ref, stream);
    glimmer_tc::gemm_nvfp4_w4a16_bf16(W_dn_p6, d_x_I,     M, nullptr, d_dn_ref,  stream, 1.0f);
    glimmer_tc::gemm_nvfp4_w4a16_bf16(W_dn_p6, d_act_ref, M, nullptr, d_mlp_ref, stream, 1.0f);

    std::vector<__nv_bfloat16> h_act_ref_bf(M * kGlimmerInter);
    std::vector<float> ref_gu(M * kGlimmerInter), ref_dn(M * kGlimmerHidden), ref_mlp(M * kGlimmerHidden);
    CHECK_CUDA(cudaMemcpyAsync(h_act_ref_bf.data(), d_act_ref, h_act_ref_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(ref_dn.data(),  d_dn_ref,  ref_dn.size()  * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(ref_mlp.data(), d_mlp_ref, ref_mlp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < ref_gu.size(); ++i) ref_gu[i] = __bfloat162float(h_act_ref_bf[i]);

    auto eval_out = [&](const char* name, const GlimmerMix1Layer& L) {
      std::vector<float> got_gu(M * kGlimmerInter), got_dn(M * kGlimmerHidden), got_mlp(M * kGlimmerHidden);
      fused_gate_up_swiglu_mix1(L.gateup, d_x_H, M, ws, nullptr, nullptr, d_act_f32, stream);
      down_proj_mix1(L.down, d_x_I, nullptr, M, ws, nullptr, nullptr, d_y_f32, stream);
      CHECK_CUDA(cudaMemcpyAsync(got_gu.data(), d_act_f32, got_gu.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(got_dn.data(), d_y_f32,   got_dn.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      mlp_layer_mix1(L, d_x_H, M, ws, d_act_bf, nullptr, d_y_bf, d_y_f32, false, stream);
      CHECK_CUDA(cudaMemcpyAsync(got_mlp.data(), d_y_f32, got_mlp.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      AccStats sg = compute_stats(ref_gu.data(),  got_gu.data(),  ref_gu.size());
      AccStats sd = compute_stats(ref_dn.data(),  got_dn.data(),  ref_dn.size());
      AccStats sm = compute_stats(ref_mlp.data(), got_mlp.data(), ref_mlp.size());
      printf("  %-12s GateUp+SwiGLU | SQNR=%5.2f dB | cos=%.5f | relL2=%.4f\n", name, sg.sqnr_db, sg.cos_sim, sg.rel_l2);
      printf("  %-12s Down-Proj     | SQNR=%5.2f dB | cos=%.5f | relL2=%.4f\n", name, sd.sqnr_db, sd.cos_sim, sd.rel_l2);
      printf("  %-12s End2End MLP   | SQNR=%5.2f dB | cos=%.5f | relL2=%.4f\n", name, sm.sqnr_db, sm.cos_sim, sm.rel_l2);
    };
    eval_out("E8P-2.125",   L_e8p);
    eval_out("E8P1B-3.125", L_e8p1b);

    CHECK_CUDA(cudaFree(d_gu_tmp));
    CHECK_CUDA(cudaFree(d_act_ref));
    CHECK_CUDA(cudaFree(d_dn_ref));
    CHECK_CUDA(cudaFree(d_mlp_ref));
  }

  // ===========================================================================
  // 7. On-Disk `.mix1_e8p.bin` Save + Load Round-Trip Verification
  // ===========================================================================
  printf("\n=== 7. On-Disk `.mix1_e8p.bin` Cache Save + Load Round-Trip ===\n");
  {
    const char* tmp_path = "/tmp/test_glimmer_l24.mix1_e8p.bin";
    GlimmerMix1ModelPack pack_out{};
    pack_out.plan = GlimmerMix1Plan::make_from_masks(1ull << layer_id, 0ull);
    pack_out.plan.hadamard_sign_mask = smask;
    // Borrow pointers cleanly for save, then null out before pack_out destructor
    pack_out.layers[layer_id] = L_e8p;
    pack_out.layers[layer_id].gateup.gate.d_slab_owned = nullptr;
    pack_out.layers[layer_id].gateup.up.d_slab_owned   = nullptr;
    pack_out.layers[layer_id].down.d_slab_owned        = nullptr;

    std::string err;
    auto t0 = std::chrono::steady_clock::now();
    bool ok_save = pack_out.save_to_file(tmp_path, &err);
    auto t1 = std::chrono::steady_clock::now();
    pack_out.layers[layer_id] = GlimmerMix1Layer{};

    GlimmerMix1ModelPack pack_in{};
    auto t2 = std::chrono::steady_clock::now();
    bool ok_load = ok_save && pack_in.load_from_file(tmp_path, 64, &err);
    auto t3 = std::chrono::steady_clock::now();

    bool bit_exact = false;
    if (ok_load && pack_in.has_layer(layer_id)) {
      std::vector<uint8_t> qa, ra, sa, qb, rb, sb;
      download_mix1_matrix(L_e8p.gateup.gate, qa, ra, sa);
      download_mix1_matrix(pack_in.layers[layer_id].gateup.gate, qb, rb, sb);
      bool eq1 = (qa == qb && sa == sb);
      download_mix1_matrix(L_e8p.down, qa, ra, sa);
      download_mix1_matrix(pack_in.layers[layer_id].down, qb, rb, sb);
      bool eq2 = (qa == qb && sa == sb);
      bit_exact = eq1 && eq2;
    }
    // Hardening (M1, M2, M4) regression checks
    const uint8_t m1_hi   = encode_e8p_val_to_e4m3_host(99.0f);
    const uint8_t m1_lo   = encode_e8p_val_to_e4m3_host(-99.0f);
    const uint8_t m1_nan  = encode_e8p_val_to_e4m3_host(std::numeric_limits<float>::quiet_NaN());
    const bool m1_ok = (m1_hi == 0x50u) && (m1_lo == 0xD0u) && (m1_nan == 0x00u);

    const GlimmerMix1Plan m4_p = GlimmerMix1Plan::make_superluminal_e8p(-5, 999);
    const bool m4_ok = m4_p.is_layer_compressed(0) && m4_p.is_layer_compressed(kGlimmerNumLayers - 1);

    // M2: Flip 1 bit in payload -> load_from_file MUST reject via FNV-1a checksum!
    bool m2_reject_corrupt = false;
    if (ok_save) {
      FILE* fp_c = std::fopen(tmp_path, "r+b");
      if (fp_c && fseeko(fp_c, 4096, SEEK_SET) == 0) {
        uint8_t b = 0;
        if (std::fread(&b, 1, 1, fp_c) == 1) {
          b ^= 0x01u;
          if (fseeko(fp_c, 4096, SEEK_SET) == 0) (void)std::fwrite(&b, 1, 1, fp_c);
        }
        std::fclose(fp_c);
        GlimmerMix1ModelPack pack_bad{};
        std::string bad_err;
        m2_reject_corrupt = !pack_bad.load_from_file(tmp_path, 64, &bad_err);
      } else if (fp_c) {
        std::fclose(fp_c);
      }
    }
    std::remove(tmp_path);
    const bool ok = ok_save && ok_load && bit_exact && m1_ok && m4_ok && m2_reject_corrupt;
    printf("  E8P Hardening: M1(clamp)=%d M4(boundary_lo)=%d M2(corrupt_reject)=%d [%s]\n",
           m1_ok ? 1 : 0, m4_ok ? 1 : 0, m2_reject_corrupt ? 1 : 0,
           (m1_ok && m4_ok && m2_reject_corrupt) ? "PASS" : "FAIL");
    if (!ok) failures++;
    printf("  Save=%.1f ms | Load=%.1f ms | Bit-Exact=%s [%s]%s%s\n\n",
           std::chrono::duration<double, std::milli>(t1 - t0).count(),
           std::chrono::duration<double, std::milli>(t3 - t2).count(),
           bit_exact ? "YES" : "NO", ok ? "PASS" : "FAIL",
           err.empty() ? "" : " err=", err.c_str());
  }

  // ===========================================================================
  // 8. CUDA Graph Capture + Replay Verification (M=1 and M=16, E8P & E8P+1b)
  // ===========================================================================
  printf("=== 8. CUDA Graph Capture + Replay Verification ===\n");
  for (int32_t M : {1, 16}) {
    auto test_graph = [&](const char* name, const GlimmerMix1Layer& L) {
      std::vector<float> eager(static_cast<size_t>(M) * kGlimmerHidden);
      std::vector<float> graph_out(static_cast<size_t>(M) * kGlimmerHidden);

      CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, eager.size() * sizeof(float), stream));
      mlp_layer_mix1(L, d_x_H, M, ws, d_act_bf, d_x_res, d_y_bf, d_y_f32, false, stream);
      CHECK_CUDA(cudaMemcpyAsync(eager.data(), d_y_f32, eager.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      mlp_layer_mix1(L, d_x_H, M, ws, d_act_bf, d_x_res, d_y_bf, d_y_f32, false, stream);
      CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
      CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

      CHECK_CUDA(cudaMemsetAsync(d_y_f32, 0, graph_out.size() * sizeof(float), stream));
      for (int rep = 0; rep < 5; ++rep) {
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
      }
      CHECK_CUDA(cudaMemcpyAsync(graph_out.data(), d_y_f32, graph_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      CHECK_CUDA(cudaGraphExecDestroy(exec));
      CHECK_CUDA(cudaGraphDestroy(graph));

      AccStats s = compute_stats(eager.data(), graph_out.data(), eager.size());
      const bool ok = (s.max_abs == 0.0);
      if (!ok) failures++;
      printf("  CUDA Graph %-11s M=%2d (5x replay) | max_abs=%.2e cos=%.7f [%s]\n",
             name, M, s.max_abs, s.cos_sim, ok ? "PASS" : "FAIL");
    };
    test_graph("E8P-2.125",   L_e8p);
    test_graph("E8P1B-3.125", L_e8p1b);
  }
  printf("\n");

  // ===========================================================================
  // 9. Clean-L2-Flushed Performance Benchmark (M = 1, 16, 32, 64) vs Planar-P6
  // ===========================================================================
  printf("=== 9. Clean-L2-Flushed MLP Performance vs Exact Planar-P6 (25 trials, floor=%.1f GB/s) ===\n",
         byte_floor_gbs);

  Nvfp4ActMatrix act_H{}, act_I{};
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, kGlimmerHidden, &act_H));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, kGlimmerInter,  &act_I));

  const double p6_gu_b  = static_cast<double>(W_gu_p6.total_bytes());
  const double p6_dn_b  = static_cast<double>(W_dn_p6.total_bytes());
  const double e2_gu_b  = static_cast<double>(L_e8p.gateup.total_bytes());
  const double e2_dn_b  = static_cast<double>(L_e8p.down.total_bytes());
  const double e3_gu_b  = static_cast<double>(L_e8p1b.gateup.total_bytes());
  const double e3_dn_b  = static_cast<double>(L_e8p1b.down.total_bytes());

  struct MPerf {
    int32_t M;
    float p6_gu, p6_dn, p6_tot;
    float e2_gu, e2_dn, e2_tot;
    float e3_gu, e3_dn, e3_tot;
  };
  std::vector<MPerf> perf_rows;

  for (int32_t M : {1, 16, 32, 64}) {
    quantize_bf16_to_nvfp4(d_x_H, M, kGlimmerHidden, W_gu_p6.input_scale, act_H, stream);
    quantize_bf16_to_nvfp4(d_x_I, M, kGlimmerInter,  W_dn_p6.input_scale, act_I, stream);
    launch_wht64_bf16_to_f16(d_x_I, ws.d_act_rot_h, M, kGlimmerInter, smask, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    BenchRes r_p6_gu = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      glimmer_tma::fused_gate_up_swiglu_best(W_gu_p6, act_H, M, W_dn_p6.input_scale, act_I, nullptr, stream);
    });
    BenchRes r_p6_dn = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      glimmer_tma::gemm_nvfp4_w4a4_fast(W_dn_p6, act_I, M, d_y_bf, nullptr, stream);
    });

    BenchRes r_e2_gu = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      fused_gate_up_swiglu_mix1(L_e8p.gateup, d_x_H, M, ws,
                                (M == 1) ? d_act_bf : nullptr,
                                (M == 1) ? nullptr : ws.d_act_rot_h, nullptr, stream);
    });
    BenchRes r_e2_dn = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      down_proj_mix1(L_e8p.down, (M == 1) ? d_act_bf : nullptr,
                     (M == 1) ? nullptr : ws.d_act_rot_h, M, ws, nullptr, d_y_bf, nullptr, stream);
    });
    BenchRes r_e2_mlp = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      mlp_layer_mix1(L_e8p, d_x_H, M, ws, d_act_bf, nullptr, d_y_bf, nullptr, false, stream);
    });

    BenchRes r_e3_gu = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      fused_gate_up_swiglu_mix1(L_e8p1b.gateup, d_x_H, M, ws,
                                (M == 1) ? d_act_bf : nullptr,
                                (M == 1) ? nullptr : ws.d_act_rot_h, nullptr, stream);
    });
    BenchRes r_e3_dn = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      down_proj_mix1(L_e8p1b.down, (M == 1) ? d_act_bf : nullptr,
                     (M == 1) ? nullptr : ws.d_act_rot_h, M, ws, nullptr, d_y_bf, nullptr, stream);
    });
    BenchRes r_e3_mlp = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 25, [&]() {
      mlp_layer_mix1(L_e8p1b, d_x_H, M, ws, d_act_bf, nullptr, d_y_bf, nullptr, false, stream);
    });

    const float p6_sum = r_p6_gu.min_ms + r_p6_dn.min_ms;
    printf("\n--- Batch M = %d ---\n", M);
    printf("  Planar-P6  4.375b | GU=%.3fms (%5.1f GB/s) | Dn=%.3fms (%5.1f GB/s) | MLP=%.3fms (med=%.3fms) | 1.000x\n",
           r_p6_gu.min_ms, p6_gu_b / (r_p6_gu.min_ms * 1e6),
           r_p6_dn.min_ms, p6_dn_b / (r_p6_dn.min_ms * 1e6),
           p6_sum, r_p6_gu.med_ms + r_p6_dn.med_ms);
    printf("  E8P        2.125b | GU=%.3fms (%5.1f GB/s) | Dn=%.3fms (%5.1f GB/s) | MLP=%.3fms (med=%.3fms) | %.3fx (%+.1f%%)\n",
           r_e2_gu.min_ms, e2_gu_b / (r_e2_gu.min_ms * 1e6),
           r_e2_dn.min_ms, e2_dn_b / (r_e2_dn.min_ms * 1e6),
           r_e2_mlp.min_ms, r_e2_mlp.med_ms,
           p6_sum / r_e2_mlp.min_ms, 100.0 * (r_e2_mlp.min_ms - p6_sum) / p6_sum);
    printf("  E8P+1b     3.125b | GU=%.3fms (%5.1f GB/s) | Dn=%.3fms (%5.1f GB/s) | MLP=%.3fms (med=%.3fms) | %.3fx (%+.1f%%)\n",
           r_e3_gu.min_ms, e3_gu_b / (r_e3_gu.min_ms * 1e6),
           r_e3_dn.min_ms, e3_dn_b / (r_e3_dn.min_ms * 1e6),
           r_e3_mlp.min_ms, r_e3_mlp.med_ms,
           p6_sum / r_e3_mlp.min_ms, 100.0 * (r_e3_mlp.min_ms - p6_sum) / p6_sum);

    perf_rows.push_back({M, r_p6_gu.min_ms, r_p6_dn.min_ms, p6_sum,
                         r_e2_gu.min_ms, r_e2_dn.min_ms, r_e2_mlp.min_ms,
                         r_e3_gu.min_ms, r_e3_dn.min_ms, r_e3_mlp.min_ms});
  }

  // ===========================================================================
  // 10. Projected 52-Layer Trunk Latency & DRAM Savings for `:8086` Superluminal
  // ===========================================================================
  printf("\n=== 10. Projected 52-Layer Muse Glimmer 1.5 Trunk Latency (`:8086` Superluminal) ===\n");
  // Exact 52L Attention (QKVGate + O-Proj = 2.26 GiB Planar-P6 @ ~230 GB/s = ~10.5 ms)
  const double attn_52l_ms = static_cast<double>(GlimmerMix1Plan::default_attn_planar_p6_bytes()) / (230.0 * 1e6);
  const GlimmerMix1Plan plans[4] = {
      GlimmerMix1Plan::make_superluminal_e8p(8, 48),
      GlimmerMix1Plan::make_gate_protected_dual(),
      GlimmerMix1Plan::make_dual_sensitivity(2.95f),
      GlimmerMix1Plan::make_all_middle_e8p1b(),
  };
  const char* pnames[4] = {
      "Superluminal-E8P (L8..47 @ 2.125b)    ",
      "Gate-Protected   (G=3.125, U/D=2.125) ",
      "Dual-Sensitivity (target 2.95b MLP)   ",
      "Ultra-Quality    (L8..47 @ 3.125b)    ",
  };
  printf("  Baseline 52L Planar-P6: %.2f GiB trunk | 52L Attn=~%.2f ms\n",
         plans[0].baseline_trunk_bytes() / (1024.0 * 1024.0 * 1024.0), attn_52l_ms);
  for (const auto& pr : perf_rows) {
    const double base_52l_ms = attn_52l_ms + 52.0 * pr.p6_tot;
    printf("\n  --- Projected 52L Trunk @ M = %d (Baseline 52L = %.2f ms) ---\n", pr.M, base_52l_ms);
    for (int pi = 0; pi < 4; ++pi) {
      const auto& pl = plans[pi];
      double mlp_52l_ms = 0.0;
      for (int il = 0; il < pl.n_layers; ++il) {
        if (!pl.is_layer_compressed(il)) {
          mlp_52l_ms += pr.p6_tot;
        } else {
          // Interpolate GU time for asymmetric gate/up
          const double gu_t =
              0.5 * ((pl.gate_fmt[il] == GLIMMER_MIX1_FMT_E8P1B_3125) ? pr.e3_gu : pr.e2_gu) +
              0.5 * ((pl.up_fmt[il]   == GLIMMER_MIX1_FMT_E8P1B_3125) ? pr.e3_gu : pr.e2_gu);
          const double dn_t = (pl.down_fmt[il] == GLIMMER_MIX1_FMT_E8P1B_3125) ? pr.e3_dn : pr.e2_dn;
          mlp_52l_ms += gu_t + dn_t;
        }
      }
      const double tot_ms = attn_52l_ms + mlp_52l_ms;
      printf("    %s | %.2f GiB (-%4.1f%% DRAM, avg %.2fb) | 52L=%.2f ms (saved %.2f ms, %.2fx)\n",
             pnames[pi],
             pl.total_trunk_bytes() / (1024.0 * 1024.0 * 1024.0),
             pl.trunk_dram_reduction_pct(),
             pl.avg_mlp_bpw(),
             tot_ms, base_52l_ms - tot_ms, base_52l_ms / tot_ms);
    }
  }

  free_mix1_layer(&L_e8p);
  free_mix1_layer(&L_e8p1b);
  free_nvfp4_matrix(&W_gu_p6);
  free_nvfp4_matrix(&W_dn_p6);
  free_nvfp4_act(&act_H);
  free_nvfp4_act(&act_I);
  CHECK_CUDA(cudaFree(d_x_H));
  CHECK_CUDA(cudaFree(d_x_I));
  CHECK_CUDA(cudaFree(d_x_res));
  CHECK_CUDA(cudaFree(d_act_bf));
  CHECK_CUDA(cudaFree(d_y_bf));
  CHECK_CUDA(cudaFree(d_act_f32));
  CHECK_CUDA(cudaFree(d_y_f32));
  CHECK_CUDA(cudaFree(d_flush));
  CHECK_CUDA(cudaFree(d_sink));
  CHECK_CUDA(cudaStreamDestroy(stream));

  printf("\n================================================================================\n");
  printf(" FINAL STATUS: %s (failures = %d)\n", (failures == 0) ? "ALL PASS" : "FAILED", failures);
  printf("================================================================================\n");
  return (failures == 0) ? 0 : 1;
}
