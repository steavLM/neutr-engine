// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_attn_kv.cu — Standalone Verification, Parity & Benchmark Suite
// for glimmer/strata_glimmer_attn_kv.cuh (Meta Muse Glimmer 1.5 30B NVFP4)
//
// Build on DGX Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_121a --use_fast_math \
//     -Xptxas -v -I.. test_glimmer_attn_kv.cu -lcuda -o test_glimmer_attn_kv
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata_glimmer_attn_kv.cuh"

using namespace glimmer_attn;

#define CUDA_CHECK(expr)                                                          \
  do {                                                                            \
    cudaError_t _err = (expr);                                                    \
    if (_err != cudaSuccess) {                                                    \
      std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_err));                                     \
      std::exit(1);                                                               \
    }                                                                             \
  } while (0)

// =============================================================================
// Deterministic PRNG & Exact CPU FP64/BF16/FP8/FP4 Reference Helpers
// =============================================================================

static inline float det_rand_f32(uint64_t seed, int64_t idx, float scale = 1.0f) {
  uint64_t x = seed ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL);
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  x ^= (x >> 31);
  // Uniform in [-1, 1] * scale
  double u = static_cast<double>(x >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((2.0 * u - 1.0) * scale);
}

static inline __nv_bfloat16 host_f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
    uint16_t nan_b = 0x7FC0u;
    __nv_bfloat16 r;
    std::memcpy(&r, &nan_b, sizeof(r));
    return r;
  }
  uint32_t lsb = (u >> 16) & 1u;
  uint32_t rounded = u + 0x7FFFu + lsb;
  uint16_t b = static_cast<uint16_t>(rounded >> 16);
  __nv_bfloat16 r;
  std::memcpy(&r, &b, sizeof(r));
  return r;
}

static inline float host_bf16_to_f32(__nv_bfloat16 b) {
  uint16_t u16;
  std::memcpy(&u16, &b, sizeof(u16));
  uint32_t u32 = static_cast<uint32_t>(u16) << 16;
  float f;
  std::memcpy(&f, &u32, sizeof(f));
  return f;
}

// Exact IEEE RTNE FP8 E4M3FN encode/decode (positive scales in [0, 448.0])
static inline float host_ue4m3_to_f32(uint8_t b) {
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return (b & 0x80u) ? -v : v;
}

static inline uint8_t host_f32_to_ue4m3_rtne(float v) {
  if (!(v > 0.0f)) return 0u;
  if (v >= 448.0f) return 0x7Eu;
  // Exact nearest-even lookup over all 127 non-negative finite E4M3FN values (0x00..0x7E)
  uint8_t best = 0;
  double best_dist = 1e30;
  for (int code = 0; code <= 0x7E; ++code) {
    double val = static_cast<double>(host_ue4m3_to_f32(static_cast<uint8_t>(code)));
    double d = std::fabs(static_cast<double>(v) - val);
    if (d < best_dist || (d == best_dist && ((code & 1) == 0))) {
      best_dist = d;
      best = static_cast<uint8_t>(code);
    }
  }
  return best;
}

static inline float host_e2m1_nib_to_f32(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
     -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f};
  return kLut[nib & 0xFu];
}

static inline uint8_t host_f32_to_e2m1_rtne(float v) {
  static constexpr float kPos[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  uint8_t sign = std::signbit(v) ? 8u : 0u;
  double a = std::fabs(static_cast<double>(v));
  uint8_t best = 0;
  double best_d = 1e30;
  for (int c = 0; c < 8; ++c) {
    double d = std::fabs(a - static_cast<double>(kPos[c]));
    if (d < best_d || (d == best_d && ((c & 1) == 0))) {
      best_d = d;
      best = static_cast<uint8_t>(c);
    }
  }
  return static_cast<uint8_t>(sign | best);
}

static void cpu_quant_block16_nvfp4(
    const float v[16], float inv_s2, uint8_t q_out[8], uint8_t& sc_out, float deq_out[16]) {
  float am = 0.0f;
  for (int i = 0; i < 16; ++i) am = std::max(am, std::fabs(v[i]));
  if (am == 0.0f) {
    std::memset(q_out, 0, 8);
    sc_out = 0u;
    if (deq_out) std::memset(deq_out, 0, 16 * sizeof(float));
    return;
  }
  float raw_sc = std::min(std::max(am * inv_s2 / 6.0f, kFp8E4M3MinSub), kFp8E4M3Max);
  uint8_t sc8 = host_f32_to_ue4m3_rtne(raw_sc);
  if (sc8 == 0u) sc8 = 1u;
  float scf = host_ue4m3_to_f32(sc8);
  float inv = inv_s2 / scf;
  sc_out = sc8;
  for (int i = 0; i < 8; ++i) {
    uint8_t n0 = host_f32_to_e2m1_rtne(v[2 * i + 0] * inv);
    uint8_t n1 = host_f32_to_e2m1_rtne(v[2 * i + 1] * inv);
    q_out[i] = static_cast<uint8_t>(n0 | (n1 << 4));
    if (deq_out) {
      deq_out[2 * i + 0] = host_e2m1_nib_to_f32(n0) * scf / inv_s2;
      deq_out[2 * i + 1] = host_e2m1_nib_to_f32(n1) * scf / inv_s2;
    }
  }
}

struct ErrStats {
  double max_abs = 0.0;
  double mean_abs = 0.0;
  double cosine = 1.0;
};

static ErrStats compare_bf16_vs_f64(const std::vector<__nv_bfloat16>& got,
                                    const std::vector<double>& ref) {
  ErrStats s{};
  double dot = 0.0, ng = 0.0, nr = 0.0, sum_abs = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    double g = static_cast<double>(host_bf16_to_f32(got[i]));
    double r = ref[i];
    double e = std::fabs(g - r);
    if (e > s.max_abs) s.max_abs = e;
    sum_abs += e;
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  s.mean_abs = sum_abs / std::max<size_t>(1, ref.size());
  s.cosine = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
  return s;
}

// =============================================================================
// CPU Reference for Norms
// =============================================================================

static void cpu_rmsnorm(const std::vector<__nv_bfloat16>& x,
                        const std::vector<__nv_bfloat16>* w,
                        int32_t M, int32_t D, double eps, int mode,
                        std::vector<double>& out) {
  out.resize(static_cast<size_t>(M) * D);
  for (int32_t r = 0; r < M; ++r) {
    double sq = 0.0;
    for (int32_t i = 0; i < D; ++i) {
      double v = static_cast<double>(host_bf16_to_f32(x[r * D + i]));
      sq += v * v;
    }
    double inv = 1.0 / std::sqrt(sq / static_cast<double>(D) + eps);
    for (int32_t i = 0; i < D; ++i) {
      double v = static_cast<double>(host_bf16_to_f32(x[r * D + i])) * inv;
      if (mode == 1) {
        v *= (1.0 + static_cast<double>(host_bf16_to_f32((*w)[i])));
      } else if (mode == 2) {
        v *= static_cast<double>(host_bf16_to_f32((*w)[i]));
      }
      out[r * D + i] = v;
    }
  }
}

// =============================================================================
// CPU Reference for QKNorm + NeoX RoPE + Attention + Sigmoid Gate
// =============================================================================

struct CpuTokQKV {
  std::vector<double> q;     // [32, 128] post-norm + optional RoPE
  std::vector<double> k;     // [2, 128]  post-norm + optional RoPE (unquantized)
  std::vector<double> v;     // [2, 128]  raw V (unquantized)
  std::vector<double> k_qat; // [2, 128]  NVFP4-unit quantized & dequantized K
  std::vector<double> v_qat; // [2, 128]  NVFP4-unit quantized & dequantized V
  std::vector<double> gate;  // [32, 128]
};

static CpuTokQKV cpu_process_token(
    const __nv_bfloat16* qkvg_row, int32_t pos, bool is_global, bool quant_qat) {
  CpuTokQKV out;
  out.q.resize(kQDim);
  out.k.resize(kKvDim);
  out.v.resize(kKvDim);
  out.gate.resize(kQDim);

  // Q: 32 heads
  for (int h = 0; h < kHq; ++h) {
    double sq = 0.0;
    double tmp[kHd];
    for (int d = 0; d < kHd; ++d) {
      double x = static_cast<double>(host_bf16_to_f32(qkvg_row[h * kHd + d]));
      tmp[d] = x;
      sq += x * x;
    }
    double inv = 1.0 / std::sqrt(sq / kHd + static_cast<double>(kRmsEps));
    for (int d = 0; d < kHd; ++d) tmp[d] *= inv;
    if (!is_global) {
      for (int i = 0; i < kHd / 2; ++i) {
        double inv_freq = std::pow(static_cast<double>(kRopeTheta), -2.0 * i / kHd);
        double ang = static_cast<double>(pos) * inv_freq;
        double c = std::cos(ang), s = std::sin(ang);
        double x0 = tmp[i], x1 = tmp[i + kHd / 2];
        out.q[h * kHd + i]           = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x0 * c - x1 * s)));
        out.q[h * kHd + i + kHd / 2] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x1 * c + x0 * s)));
      }
    } else {
      for (int d = 0; d < kHd; ++d) {
        out.q[h * kHd + d] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(tmp[d])));
      }
    }
  }

  // K & V: 2 KV heads
  for (int h = 0; h < kHkv; ++h) {
    double sq = 0.0;
    double tmp[kHd];
    for (int d = 0; d < kHd; ++d) {
      double x = static_cast<double>(host_bf16_to_f32(qkvg_row[kQDim + h * kHd + d]));
      tmp[d] = x;
      sq += x * x;
      out.v[h * kHd + d] = static_cast<double>(host_bf16_to_f32(qkvg_row[kQDim + kKvDim + h * kHd + d]));
    }
    double inv = 1.0 / std::sqrt(sq / kHd + static_cast<double>(kRmsEps));
    for (int d = 0; d < kHd; ++d) tmp[d] *= inv;
    if (!is_global) {
      for (int i = 0; i < kHd / 2; ++i) {
        double inv_freq = std::pow(static_cast<double>(kRopeTheta), -2.0 * i / kHd);
        double ang = static_cast<double>(pos) * inv_freq;
        double c = std::cos(ang), s = std::sin(ang);
        double x0 = tmp[i], x1 = tmp[i + kHd / 2];
        out.k[h * kHd + i]           = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x0 * c - x1 * s)));
        out.k[h * kHd + i + kHd / 2] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x1 * c + x0 * s)));
      }
    } else {
      for (int d = 0; d < kHd; ++d) {
        out.k[h * kHd + d] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(tmp[d])));
      }
    }
  }

  if (quant_qat) {
    out.k_qat.resize(kKvDim);
    out.v_qat.resize(kKvDim);
    for (int h = 0; h < kHkv; ++h) {
      for (int b = 0; b < 8; ++b) {
        float kv[16], vv[16], kd[16], vd[16];
        uint8_t qbuf[8], sc;
        for (int i = 0; i < 16; ++i) {
          kv[i] = static_cast<float>(out.k[h * kHd + b * 16 + i]);
          vv[i] = static_cast<float>(out.v[h * kHd + b * 16 + i]);
        }
        cpu_quant_block16_nvfp4(kv, 1.0f, qbuf, sc, kd);
        cpu_quant_block16_nvfp4(vv, 1.0f, qbuf, sc, vd);
        for (int i = 0; i < 16; ++i) {
          out.k_qat[h * kHd + b * 16 + i] = static_cast<double>(kd[i]);
          out.v_qat[h * kHd + b * 16 + i] = static_cast<double>(vd[i]);
        }
      }
    }
  }

  for (int i = 0; i < kQDim; ++i) {
    out.gate[i] = static_cast<double>(host_bf16_to_f32(qkvg_row[kQDim + 2 * kKvDim + i]));
  }
  return out;
}

[[maybe_unused]] static void cpu_attention_gated_for_token(
    const std::vector<CpuTokQKV>& seq,
    int32_t q_pos,
    bool is_swa,
    bool use_qat_kv,
    std::vector<double>& out_head_dim) {
  out_head_dim.assign(kQDim, 0.0);
  const int32_t k_lo = is_swa ? std::max<int32_t>(0, q_pos - (kSwaWindow - 1)) : 0;
  const int32_t k_hi = q_pos + 1;
  const double scale = static_cast<double>(kQkScaleFactor) / std::sqrt(static_cast<double>(kHd));

  const auto& qt = seq[q_pos];
  std::vector<double> scores(k_hi - k_lo);

  for (int h = 0; h < kHq; ++h) {
    const int h_kv = h / kGqaRatio;
    double mx = -1e30;
    for (int32_t kp = k_lo; kp < k_hi; ++kp) {
      const auto& kt = use_qat_kv ? seq[kp].k_qat : seq[kp].k;
      double dot = 0.0;
      for (int d = 0; d < kHd; ++d) {
        dot += qt.q[h * kHd + d] * kt[h_kv * kHd + d];
      }
      double s = dot * scale;
      scores[kp - k_lo] = s;
      if (s > mx) mx = s;
    }
    double denom = 0.0;
    for (int32_t kp = k_lo; kp < k_hi; ++kp) {
      double w = std::exp(scores[kp - k_lo] - mx);
      scores[kp - k_lo] = w;
      denom += w;
    }
    for (int d = 0; d < kHd; ++d) {
      double acc = 0.0;
      for (int32_t kp = k_lo; kp < k_hi; ++kp) {
        const auto& vt = use_qat_kv ? seq[kp].v_qat : seq[kp].v;
        acc += scores[kp - k_lo] * vt[h_kv * kHd + d];
      }
      double g = 1.0 / (1.0 + std::exp(-qt.gate[h * kHd + d]));
      out_head_dim[h * kHd + d] = (acc / denom) * g;
    }
  }
}

// =============================================================================
// Test 1: All Norms + Fused PostNorm+Res+PreNorm (+ NVFP4 MLP Act Quant)
// =============================================================================

static bool test_norms_and_fused() {
  std::printf("\n=== TEST 1: Norms & Fused PostNorm+Res+PreNorm (+NVFP4) ===\n");
  const int32_t M = 8, D = kHidden;
  std::vector<__nv_bfloat16> h_x(M * D), h_res(M * D), h_wpost(D), h_wpre(D), h_wfin(D);
  for (int i = 0; i < M * D; ++i) {
    h_x[i]   = host_f32_to_bf16(det_rand_f32(101, i, 2.0f));
    h_res[i] = host_f32_to_bf16(det_rand_f32(202, i, 1.5f));
  }
  for (int i = 0; i < D; ++i) {
    h_wpost[i] = host_f32_to_bf16(det_rand_f32(303, i, 0.4f));
    h_wpre[i]  = host_f32_to_bf16(det_rand_f32(404, i, 0.5f));
    h_wfin[i]  = host_f32_to_bf16(det_rand_f32(505, i, 2.5f));
  }

  __nv_bfloat16 *d_x, *d_res, *d_res_out, *d_y, *d_wpost, *d_wpre, *d_wfin;
  CUDA_CHECK(cudaMalloc(&d_x, M * D * 2));
  CUDA_CHECK(cudaMalloc(&d_res, M * D * 2));
  CUDA_CHECK(cudaMalloc(&d_res_out, M * D * 2));
  CUDA_CHECK(cudaMalloc(&d_y, M * D * 2));
  CUDA_CHECK(cudaMalloc(&d_wpost, D * 2));
  CUDA_CHECK(cudaMalloc(&d_wpre, D * 2));
  CUDA_CHECK(cudaMalloc(&d_wfin, D * 2));
  CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * D * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), M * D * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wpost, h_wpost.data(), D * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wpre, h_wpre.data(), D * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_wfin, h_wfin.data(), D * 2, cudaMemcpyHostToDevice));

  std::vector<__nv_bfloat16> h_y(M * D), h_rout(M * D);
  std::vector<double> ref;
  bool ok = true;

  // 1a. Unweighted RMSNorm (1e-5)
  launch_rmsnorm_unweighted(d_x, d_y, M, D, kRmsEps);
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));
  cpu_rmsnorm(h_x, nullptr, M, D, kRmsEps, 0, ref);


  // Actually check tighter BF16-rounded ref (exact match to BF16 output!)
  auto check_bf16_ref = [&](const char* label, const std::vector<__nv_bfloat16>& got,
                            const std::vector<double>& r64, double tol) {
    double max_vs_bf16 = 0.0;
    for (size_t i = 0; i < r64.size(); ++i) {
      double rbf = static_cast<double>(host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(r64[i]))));
      double g   = static_cast<double>(host_bf16_to_f32(got[i]));
      max_vs_bf16 = std::max(max_vs_bf16, std::fabs(g - rbf));
    }
    auto st = compare_bf16_vs_f64(got, r64);
    std::printf("  %-34s max_vs_bf16=%.3e max_vs_f64=%.3e cos=%.7f %s\n",
                label, max_vs_bf16, st.max_abs, st.cosine,
                (max_vs_bf16 < tol) ? "PASS" : "FAIL");
    return max_vs_bf16 < tol;
  };

  ok &= check_bf16_ref("Unweighted RMSNorm (1e-5):", h_y, ref, 1e-3);

  // 1b. Centered RMSNorm (1e-5)
  launch_rmsnorm_centered(d_x, d_wpre, d_y, M, D, kRmsEps);
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));
  cpu_rmsnorm(h_x, &h_wpre, M, D, kRmsEps, 1, ref);
  ok &= check_bf16_ref("Centered RMSNorm (1e-5):", h_y, ref, 1e-3);

  // 1c. Centered RMSNorm (1e-8)
  launch_rmsnorm_centered(d_x, d_wpost, d_y, M, D, kPostNormEps);
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));
  cpu_rmsnorm(h_x, &h_wpost, M, D, kPostNormEps, 1, ref);
  ok &= check_bf16_ref("Centered RMSNorm (1e-8):", h_y, ref, 1e-3);

  // 1d. Non-centered Final RMSNorm (1e-5)
  launch_rmsnorm_final(d_x, d_wfin, d_y, M, D, kRmsEps);
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));
  cpu_rmsnorm(h_x, &h_wfin, M, D, kRmsEps, 2, ref);
  ok &= check_bf16_ref("Non-centered Final Norm (1e-5):", h_y, ref, 1e-3);

  // 1e. Fused PostNorm(1e-8) + ResAdd + PreNorm(1e-5 centered)
  launch_fused_postnorm_res_prenorm(
      d_x, d_res, d_wpost, d_wpre, d_res_out, d_y, M, D, kPostNormEps, kRmsEps, true);
  CUDA_CHECK(cudaMemcpy(h_rout.data(), d_res_out, M * D * 2, cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));

  std::vector<double> ref_post, ref_res(M * D), ref_pre;
  std::vector<__nv_bfloat16> ref_res_bf16(M * D);
  cpu_rmsnorm(h_x, &h_wpost, M, D, kPostNormEps, 1, ref_post);
  for (int i = 0; i < M * D; ++i) {
    float p_bf = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(ref_post[i])));
    float r_bf = host_bf16_to_f32(h_res[i]);
    ref_res[i] = static_cast<double>(r_bf + p_bf);
    ref_res_bf16[i] = host_f32_to_bf16(r_bf + p_bf);
  }
  cpu_rmsnorm(ref_res_bf16, &h_wpre, M, D, kRmsEps, 1, ref_pre);
  ok &= check_bf16_ref("Fused PostNorm+Res (res_out):", h_rout, ref_res, 1e-3);
  ok &= check_bf16_ref("Fused PostNorm+Res+PreNorm:", h_y, ref_pre, 1e-3);

  // 1f. Fused PostNorm(1e-8) + ResAdd + FinalNorm(1e-5 non-centered)
  launch_fused_postnorm_res_prenorm(
      d_x, d_res, d_wpost, d_wfin, d_res_out, d_y, M, D, kPostNormEps, kRmsEps, false);
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));
  std::vector<double> ref_fin;
  cpu_rmsnorm(ref_res_bf16, &h_wfin, M, D, kRmsEps, 2, ref_fin);
  ok &= check_bf16_ref("Fused PostNorm+Res+FinalNorm:", h_y, ref_fin, 1e-3);

  // 1g. Fused PostNorm + Res + PreNorm + NVFP4 activation quant (dynamic per-token scale!)
  NVFP4ActView nv{};
  nv.cols = D;
  CUDA_CHECK(cudaMalloc(&nv.q, M * (D / 2)));
  CUDA_CHECK(cudaMalloc(&nv.sc, M * (D / 16)));
  CUDA_CHECK(cudaMalloc(&nv.s2, M * sizeof(float)));
  launch_fused_postnorm_res_prenorm_nvfp4(
      d_x, d_res, d_wpost, d_wpre, d_res_out, nv, d_y, M, D, kPostNormEps, kRmsEps, 0.0f, nullptr);
  std::vector<uint8_t> h_q(M * (D / 2)), h_sc(M * (D / 16));
  std::vector<float> h_s2(M);
  CUDA_CHECK(cudaMemcpy(h_q.data(), nv.q, h_q.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_sc.data(), nv.sc, h_sc.size(), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_s2.data(), nv.s2, h_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, M * D * 2, cudaMemcpyDeviceToHost));

  int32_t nvfp4_q_mism = 0, nvfp4_sc_mism = 0;
  double nvfp4_dot = 0.0, nvfp4_ng = 0.0, nvfp4_nr = 0.0;
  for (int r = 0; r < M; ++r) {
    float row_amax = 0.0f;
    for (int i = 0; i < D; ++i) row_amax = std::max(row_amax, std::fabs(host_bf16_to_f32(h_y[r * D + i])));
    float s2_ref = std::max(row_amax, 1e-12f) / kNvfp4Denom;
    if (std::fabs(h_s2[r] - s2_ref) > 1e-6f) ok = false;
    float inv_s2 = 1.0f / s2_ref;
    for (int b = 0; b < D / 16; ++b) {
      float v[16], dq[16];
      uint8_t rq[8], rsc;
      for (int i = 0; i < 16; ++i) v[i] = host_bf16_to_f32(h_y[r * D + b * 16 + i]);
      cpu_quant_block16_nvfp4(v, inv_s2, rq, rsc, dq);
      if (h_sc[r * (D / 16) + b] != rsc) ++nvfp4_sc_mism;
      for (int i = 0; i < 8; ++i) {
        if (h_q[r * (D / 2) + b * 8 + i] != rq[i]) ++nvfp4_q_mism;
      }
      for (int i = 0; i < 16; ++i) {
        nvfp4_dot += dq[i] * v[i];
        nvfp4_ng += dq[i] * dq[i];
        nvfp4_nr += v[i] * v[i];
      }
    }
  }
  double nvfp4_cos = nvfp4_dot / (std::sqrt(nvfp4_ng) * std::sqrt(nvfp4_nr));
  std::printf("  Fused Post+Res+Pre+NVFP4 (dyn):   sc_mism=%d q_mism=%d deq_cos=%.6f %s\n",
              nvfp4_sc_mism, nvfp4_q_mism, nvfp4_cos,
              (nvfp4_sc_mism == 0 && nvfp4_q_mism == 0 && nvfp4_cos > 0.995) ? "PASS" : "FAIL");
  ok &= (nvfp4_sc_mism == 0 && nvfp4_q_mism == 0 && nvfp4_cos > 0.995);

  CUDA_CHECK(cudaFree(nv.q));
  CUDA_CHECK(cudaFree(nv.sc));
  CUDA_CHECK(cudaFree(nv.s2));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_res));
  CUDA_CHECK(cudaFree(d_res_out));
  CUDA_CHECK(cudaFree(d_y));
  CUDA_CHECK(cudaFree(d_wpost));
  CUDA_CHECK(cudaFree(d_wpre));
  CUDA_CHECK(cudaFree(d_wfin));
  return ok;
}

// =============================================================================
// Helper: Populate KV Cache & Run Attention Verification
// =============================================================================

static bool verify_layer_scenario(
    const char* name,
    GlimmerHybridKVCache& kv,
    GlimmerAttnWorkspace& ws,
    int32_t layer_id,
    int32_t prefix_len,
    int32_t M_test,
    bool check_vs_unquant_qat = false,
    bool check_nvfp4_bit_exact = false) {
  const bool is_glob = is_global_layer(layer_id);
  const bool is_nvfp4 = is_glob && (kv.cfg.global_mode == GlobalKVMode::NVFP4_UNIT);
  const int32_t total_len = prefix_len + M_test;
  const int32_t slot = 0;

  if (!kv.ensure_slot_capacity(slot, total_len)) {
    std::fprintf(stderr, "[FAIL] %s: ensure_slot_capacity(%d) failed\n", name, total_len);
    return false;
  }

  // Generate deterministic QKVGate rows for all tokens [0..total_len-1]
  // Keep CPU seq history (for large 32K ctx, store only CPU K/V + test Q/Gate to keep CPU RAM & runtime fast!)
  const int32_t chunk_sz = 256;
  __nv_bfloat16* d_qkvg = nullptr;
  __nv_bfloat16* d_q = nullptr;
  __nv_bfloat16* d_out = nullptr;
  int32_t* d_pos0 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_qkvg, static_cast<size_t>(std::max(chunk_sz, M_test)) * kQkvGateDim * 2));
  CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(std::max(chunk_sz, M_test)) * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(M_test) * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_pos0, sizeof(int32_t)));

  // Store CPU K/V for all positions [0..total_len-1] (only 2*128 = 256 floats each -> 32K * 512 * 4 = 64 MB!)
  std::vector<float> cpu_k(static_cast<size_t>(total_len) * kKvDim);
  std::vector<float> cpu_v(static_cast<size_t>(total_len) * kKvDim);
  std::vector<float> cpu_k_qat, cpu_v_qat;
  if (is_nvfp4) {
    cpu_k_qat.resize(static_cast<size_t>(total_len) * kKvDim);
    cpu_v_qat.resize(static_cast<size_t>(total_len) * kKvDim);
  }
  std::vector<double> cpu_q_test(static_cast<size_t>(M_test) * kQDim);
  std::vector<double> cpu_gate_test(static_cast<size_t>(M_test) * kQDim);

  // Precompute 8 topic anchor directions (realistic low-rank semantic clusters in K/Q/V!)
  float topic_dir[8][kHd];
  for (int c = 0; c < 8; ++c) {
    for (int d = 0; d < kHd; ++d) {
      topic_dir[c][d] = det_rand_f32(0xABCDEF01ULL + c * 31ULL, d, 0.85f);
    }
  }
  auto fill_qkvg_row = [&](int32_t pos, __nv_bfloat16* row) {
    const uint64_t seed_base = 0x12345678ULL + static_cast<uint64_t>(layer_id) * 997ULL;
    const int64_t base = static_cast<int64_t>(pos) * kQkvGateDim;
    const int topic = pos & 7;
    // Every ~64th token is a salient anchor (like real transformer attention sinks / key facts)
    const float anchor_gain = 0.95f;
    for (int i = 0; i < kQkvGateDim; ++i) {
      float val;
      if (i < kQDim) {
        const int d = i & (kHd - 1);
        val = 0.75f * topic_dir[topic][d] + det_rand_f32(seed_base, base + i, 0.45f);
      } else if (i < kQDim + kKvDim) {
        const int d = (i - kQDim) & (kHd - 1);
        val = anchor_gain * topic_dir[topic][d] + det_rand_f32(seed_base, base + i, 0.40f);
      } else if (i < kQDim + 2 * kKvDim) {
        const int d = (i - kQDim - kKvDim) & (kHd - 1);
        float sc = (!is_glob && pos == 452) ? 50.0f : 0.12f;  // pos=452 MUST be masked at q=2500!
        val = 0.65f * topic_dir[topic][d] + det_rand_f32(seed_base, base + i, sc);
      } else {
        val = det_rand_f32(seed_base, base + i, 1.2f);
      }
      row[i] = host_f32_to_bf16(val);
    }
  };

  std::vector<__nv_bfloat16> h_chunk(static_cast<size_t>(std::max(chunk_sz, M_test)) * kQkvGateDim);

  // 1. Stream prefix tokens [0 .. prefix_len - 1] into GPU KV cache & CPU arrays
  for (int32_t p0 = 0; p0 < prefix_len; p0 += chunk_sz) {
    const int32_t cnt = std::min(chunk_sz, prefix_len - p0);
    for (int32_t t = 0; t < cnt; ++t) {
      __nv_bfloat16* row = h_chunk.data() + static_cast<size_t>(t) * kQkvGateDim;
      fill_qkvg_row(p0 + t, row);
      // CPU K/V only (skip Q/Gate for prefix tokens for fast 32K test!)
      for (int h = 0; h < kHkv; ++h) {
        double sq = 0.0, tmp[kHd];
        for (int d = 0; d < kHd; ++d) {
          double x = static_cast<double>(host_bf16_to_f32(row[kQDim + h * kHd + d]));
          tmp[d] = x;
          sq += x * x;
          cpu_v[(p0 + t) * kKvDim + h * kHd + d] =
              host_bf16_to_f32(row[kQDim + kKvDim + h * kHd + d]);
        }
        double inv = 1.0 / std::sqrt(sq / kHd + static_cast<double>(kRmsEps));
        for (int d = 0; d < kHd; ++d) tmp[d] *= inv;
        if (!is_glob) {
          for (int i = 0; i < kHd / 2; ++i) {
            double inv_freq = std::pow(static_cast<double>(kRopeTheta), -2.0 * i / kHd);
            double ang = static_cast<double>(p0 + t) * inv_freq;
            double c = std::cos(ang), s = std::sin(ang);
            double x0 = tmp[i], x1 = tmp[i + kHd / 2];
            cpu_k[(p0 + t) * kKvDim + h * kHd + i]           = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x0 * c - x1 * s)));
            cpu_k[(p0 + t) * kKvDim + h * kHd + i + kHd / 2] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(x1 * c + x0 * s)));
          }
        } else {
          for (int d = 0; d < kHd; ++d) {
            cpu_k[(p0 + t) * kKvDim + h * kHd + d] = host_bf16_to_f32(host_f32_to_bf16(static_cast<float>(tmp[d])));
          }
        }
        if (is_nvfp4) {
          for (int b = 0; b < 8; ++b) {
            uint8_t qb[8], sc;
            cpu_quant_block16_nvfp4(&cpu_k[(p0 + t) * kKvDim + h * kHd + b * 16], 1.0f, qb, sc,
                                    &cpu_k_qat[(p0 + t) * kKvDim + h * kHd + b * 16]);
            cpu_quant_block16_nvfp4(&cpu_v[(p0 + t) * kKvDim + h * kHd + b * 16], 1.0f, qb, sc,
                                    &cpu_v_qat[(p0 + t) * kKvDim + h * kHd + b * 16]);
          }
        }
      }
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_chunk.data(),
                          static_cast<size_t>(cnt) * kQkvGateDim * 2, cudaMemcpyHostToDevice));
    // Direct write into ring buffer for prefix fill (chunk_sz <= 256, no attention yet!)
    launch_fused_qknorm_rope_kvstore_packed(
        d_qkvg, d_q, kv, layer_id, slot, nullptr, p0, cnt, nullptr);
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // 2. Prepare the M_test query tokens at positions [prefix_len .. prefix_len + M_test - 1]
  for (int32_t t = 0; t < M_test; ++t) {
    __nv_bfloat16* row = h_chunk.data() + static_cast<size_t>(t) * kQkvGateDim;
    fill_qkvg_row(prefix_len + t, row);
    CpuTokQKV ctok = cpu_process_token(row, prefix_len + t, is_glob, is_nvfp4);
    for (int i = 0; i < kQDim; ++i) {
      cpu_q_test[t * kQDim + i] = ctok.q[i];
      cpu_gate_test[t * kQDim + i] = ctok.gate[i];
    }
    for (int i = 0; i < kKvDim; ++i) {
      cpu_k[(prefix_len + t) * kKvDim + i] = static_cast<float>(ctok.k[i]);
      cpu_v[(prefix_len + t) * kKvDim + i] = static_cast<float>(ctok.v[i]);
      if (is_nvfp4) {
        cpu_k_qat[(prefix_len + t) * kKvDim + i] = static_cast<float>(ctok.k_qat[i]);
        cpu_v_qat[(prefix_len + t) * kKvDim + i] = static_cast<float>(ctok.v_qat[i]);
      }
    }
  }
  CUDA_CHECK(cudaMemcpy(d_qkvg, h_chunk.data(),
                        static_cast<size_t>(M_test) * kQkvGateDim * 2, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos0, &prefix_len, sizeof(int32_t), cudaMemcpyHostToDevice));

  // 3. Run GPU fused_qknorm_rope_kvstore_packed + launch_glimmer_attention_gated
  BF16TokenKV* stage_ptr = (!is_glob && M_test > 1) ? ws.d_swa_stage : nullptr;
  launch_fused_qknorm_rope_kvstore_packed(
      d_qkvg, d_q, kv, layer_id, slot, d_pos0, prefix_len, M_test, stage_ptr);

  // Optional bit-exact NVFP4 byte audit right after kvstore!
  int32_t nvfp4_byte_mism = 0;
  if (check_nvfp4_bit_exact && is_nvfp4) {
    const int32_t blk_beg = prefix_len >> 4;
    const int32_t blk_end = ((prefix_len + M_test - 1) >> 4) + 1;
    std::vector<NVFP4Block16KV> gpu_blks(blk_end - blk_beg);
    CUDA_CHECK(cudaMemcpy(gpu_blks.data(), kv.global_nvfp4_ptr(slot, layer_id) + blk_beg,
                          gpu_blks.size() * sizeof(NVFP4Block16KV), cudaMemcpyDeviceToHost));
    for (int32_t t = 0; t < M_test; ++t) {
      const int32_t pos = prefix_len + t;
      const auto& gblk = gpu_blks[(pos >> 4) - blk_beg];
      const int32_t tr = pos & 15;
      for (int h = 0; h < kHkv; ++h) {
        for (int b = 0; b < 8; ++b) {
          uint8_t rk_q[8], rv_q[8], rk_sc, rv_sc;
          cpu_quant_block16_nvfp4(&cpu_k[pos * kKvDim + h * kHd + b * 16], 1.0f, rk_q, rk_sc, nullptr);
          cpu_quant_block16_nvfp4(&cpu_v[pos * kKvDim + h * kHd + b * 16], 1.0f, rv_q, rv_sc, nullptr);
          if (gblk.head[h].k_sc[tr][b] != rk_sc) ++nvfp4_byte_mism;
          if (gblk.head[h].v_sc[tr][b] != rv_sc) ++nvfp4_byte_mism;
          for (int i = 0; i < 8; ++i) {
            if (gblk.head[h].k_q[tr][b * 8 + i] != rk_q[i]) ++nvfp4_byte_mism;
            if (gblk.head[h].v_q[tr][b * 8 + i] != rv_q[i]) ++nvfp4_byte_mism;
          }
        }
      }
    }
  }

  launch_glimmer_attention_gated(
      d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
      d_out, kv, ws, layer_id, slot, d_pos0, prefix_len, M_test, stage_ptr, true);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> h_out(static_cast<size_t>(M_test) * kQDim);
  CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));

  // 4. Compute exact FP64 CPU reference for all M_test tokens (or sampled tokens if M_test is large)
  std::vector<double> ref_exact(static_cast<size_t>(M_test) * kQDim, 0.0);
  std::vector<double> ref_unq(static_cast<size_t>(M_test) * kQDim, 0.0);
  const double scale = static_cast<double>(kQkScaleFactor) / std::sqrt(static_cast<double>(kHd));

  auto compute_cpu_ref = [&](bool use_qat_kv, std::vector<double>& ref_out) {
    const auto& K_arr = use_qat_kv ? cpu_k_qat : cpu_k;
    const auto& V_arr = use_qat_kv ? cpu_v_qat : cpu_v;
    std::vector<double> scores;
    for (int32_t t = 0; t < M_test; ++t) {
      const int32_t q_pos = prefix_len + t;
      const int32_t k_lo = !is_glob ? std::max<int32_t>(0, q_pos - (kSwaWindow - 1)) : 0;
      const int32_t k_hi = q_pos + 1;
      scores.resize(k_hi - k_lo);
      for (int h = 0; h < kHq; ++h) {
        const int h_kv = h / kGqaRatio;
        const double* q_ptr = &cpu_q_test[t * kQDim + h * kHd];
        double mx = -1e30;
        for (int32_t kp = k_lo; kp < k_hi; ++kp) {
          const float* k_ptr = &K_arr[static_cast<size_t>(kp) * kKvDim + h_kv * kHd];
          double dot = 0.0;
          for (int d = 0; d < kHd; ++d) dot += q_ptr[d] * static_cast<double>(k_ptr[d]);
          double s = dot * scale;
          scores[kp - k_lo] = s;
          if (s > mx) mx = s;
        }
        double denom = 0.0;
        for (int32_t kp = k_lo; kp < k_hi; ++kp) {
          double w = std::exp(scores[kp - k_lo] - mx);
          scores[kp - k_lo] = w;
          denom += w;
        }
        double inv_d = 1.0 / denom;
        for (int d = 0; d < kHd; ++d) {
          double acc = 0.0;
          for (int32_t kp = k_lo; kp < k_hi; ++kp) {
            acc += scores[kp - k_lo] * static_cast<double>(V_arr[static_cast<size_t>(kp) * kKvDim + h_kv * kHd + d]);
          }
          double g = 1.0 / (1.0 + std::exp(-cpu_gate_test[t * kQDim + h * kHd + d]));
          ref_out[t * kQDim + h * kHd + d] = (acc * inv_d) * g;
        }
      }
    }
  };

  compute_cpu_ref(is_nvfp4, ref_exact);
  ErrStats st_exact = compare_bf16_vs_f64(h_out, ref_exact);

  bool pass = (st_exact.max_abs < 2e-3 && st_exact.cosine > 0.99999 && nvfp4_byte_mism == 0);
  if (check_vs_unquant_qat && is_nvfp4) {
    compute_cpu_ref(false, ref_unq);
    ErrStats st_unq = compare_bf16_vs_f64(h_out, ref_unq);
    pass &= (st_unq.cosine > 0.998);
    std::printf("  %-38s exact_max=%.3e exact_cos=%.7f | vs_unq_cos=%.6f | qat_mism=%d %s\n",
                name, st_exact.max_abs, st_exact.cosine, st_unq.cosine, nvfp4_byte_mism,
                pass ? "PASS" : "FAIL");
  } else {
    std::printf("  %-38s max_err=%.3e cos=%.7f %s\n",
                name, st_exact.max_abs, st_exact.cosine, pass ? "PASS" : "FAIL");
  }

  CUDA_CHECK(cudaFree(d_qkvg));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_pos0));
  return pass;
}

// =============================================================================
// Test 4: VMM-KV 1M+ Reservation, Prefix Snapshot/Restore, Continuous Batching
// =============================================================================

static bool test_vmm_prefix_and_batched() {
  std::printf("\n=== TEST 4: VMM-KV 1M+ Virtual Space, Prefix Snap/Restore & Batched Decode ===\n");
  bool ok = true;

  // 4a. 1M+ virtual reservation across ALL 52 layers (39 SWA + 13 Global NVFP4)
  {
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 1048576;  // 1M tokens!
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 512ULL << 20;  // Hard physical cap 512 MiB (<2 GiB!)
    cfg.num_swa_layers = 39;
    cfg.num_global_layers = 13;

    GlimmerHybridKVCache kv;
    if (!kv.init(cfg)) {
      std::fprintf(stderr, "  [FAIL] 1M VMM init failed!\n");
      return false;
    }
    const double va_gib = static_cast<double>(kv.global_va_reserved_bytes()) / (1024.0 * 1024.0 * 1024.0);
    const double swa_mib = static_cast<double>(kv.swa_physical_bytes()) / (1024.0 * 1024.0);
    const double glob_idle_mib = static_cast<double>(kv.global_physical_bytes()) / (1024.0 * 1024.0);
    ok &= (kv.global_vmm_active && std::fabs(va_gib - 3.65625) < 0.01 &&
           std::fabs(swa_mib - 78.0) < 0.1 && glob_idle_mib == 0.0);

    // Map 4096 tokens on demand -> only 1 page (2 MiB) per layer * 13 = 26 MiB physical!
    ok &= kv.ensure_slot_capacity(0, 4096);
    const double glob_4k_mib = static_cast<double>(kv.global_physical_bytes()) / (1024.0 * 1024.0);
    ok &= (std::fabs(glob_4k_mib - 26.0) < 0.1);

    // Release back to 0 physical pages!
    kv.release_slot(0, 0);
    const double glob_after_mib = static_cast<double>(kv.global_physical_bytes()) / (1024.0 * 1024.0);
    ok &= (glob_after_mib == 0.0);
    std::printf("  1M-tok 52L VMM: VA=%.3f GiB SWA=%.1f MiB Global(idle=%.1f, 4K=%.1f, rel=%.1f MiB) %s\n",
                va_gib, swa_mib, glob_idle_mib, glob_4k_mib, glob_after_mib, ok ? "PASS" : "FAIL");
  }

  // 4b. Prefix snapshot/restore + GPU D2D clone + Continuous-batching B=4 slots
  {
    GlimmerKVConfig cfg{};
    cfg.max_slots = 4;
    cfg.max_global_ctx = 16384;
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 1;
    cfg.num_global_layers = 1;

    GlimmerHybridKVCache kv;
    GlimmerAttnWorkspace ws;
    ok &= kv.init(cfg) && ws.init(16, 256);

    const int32_t prefix_len = 64;
    ok &= kv.ensure_slot_capacity(0, prefix_len + 8);
    __nv_bfloat16 *d_qkvg, *d_q, *d_out0, *d_out1;
    CUDA_CHECK(cudaMalloc(&d_qkvg, static_cast<size_t>(prefix_len) * kQkvGateDim * 2));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(prefix_len) * kQDim * 2));
    CUDA_CHECK(cudaMalloc(&d_out0, 4 * kQDim * 2));
    CUDA_CHECK(cudaMalloc(&d_out1, 4 * kQDim * 2));

    std::vector<__nv_bfloat16> h_qkvg(static_cast<size_t>(prefix_len) * kQkvGateDim);
    for (size_t i = 0; i < h_qkvg.size(); ++i) {
      h_qkvg[i] = host_f32_to_bf16(det_rand_f32(777, static_cast<int64_t>(i), 1.0f));
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_qkvg.data(), h_qkvg.size() * 2, cudaMemcpyHostToDevice));

    // Populate slot 0 on BOTH SWA (il=0) and Global NVFP4 (il=3)
    launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 0, 0, nullptr, 0, prefix_len);
    launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 3, 0, nullptr, 0, prefix_len);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Host snapshot slot 0 -> restore into slot 1; GPU clone slot 0 -> slot 2 & slot 3
    GlimmerKVPrefixSnapshot snap;
    ok &= kv.snapshot_slot_to_host(0, prefix_len, snap);
    ok &= kv.restore_slot_from_host(1, snap);
    ok &= kv.clone_slot_gpu(2, 0, prefix_len);
    ok &= kv.clone_slot_gpu(3, 0, prefix_len);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Run continuous-batching decode B=4 on slots {0,1,2,3} at identical pos=64 with identical token ->
    // ALL 4 slots MUST produce bit-identical BF16 output on BOTH il=0 (SWA) and il=3 (Global NVFP4)!
    int32_t h_slots[4] = {0, 1, 2, 3};
    int32_t h_pos[4] = {prefix_len, prefix_len, prefix_len, prefix_len};
    int32_t *d_slots, *d_pos;
    CUDA_CHECK(cudaMalloc(&d_slots, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_pos, 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_slots, h_slots, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos, h_pos, 4 * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Copy 4 identical copies of token 0 into d_qkvg[0..3]
    std::vector<__nv_bfloat16> h_b4(4 * kQkvGateDim);
    for (int b = 0; b < 4; ++b) {
      for (int i = 0; i < kQkvGateDim; ++i) {
        h_b4[b * kQkvGateDim + i] = host_f32_to_bf16(det_rand_f32(888, i, 1.0f));
      }
    }
    CUDA_CHECK(cudaMemcpy(d_qkvg, h_b4.data(), h_b4.size() * 2, cudaMemcpyHostToDevice));

    for (int il : {0, 3}) {
      launch_fused_qknorm_rope_kvstore_batched(d_qkvg, d_q, kv, il, d_slots, d_pos, 4);
      launch_glimmer_attention_decode_batched(
          d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
          d_out0, kv, ws, il, d_slots, d_pos, 4, kAttnScale, 8);
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<__nv_bfloat16> h_res(4 * kQDim);
      CUDA_CHECK(cudaMemcpy(h_res.data(), d_out0, h_res.size() * 2, cudaMemcpyDeviceToHost));
      double max_diff = 0.0;
      for (int b = 1; b < 4; ++b) {
        for (int i = 0; i < kQDim; ++i) {
          max_diff = std::max(max_diff,
              static_cast<double>(std::fabs(host_bf16_to_f32(h_res[b * kQDim + i]) -
                                            host_bf16_to_f32(h_res[i]))));
        }
      }
      std::printf("  Prefix snap/restore + GPU clone + B=4 batched (il=%d): max_slot_diff=%.3e %s\n",
                  il, max_diff, (max_diff == 0.0) ? "PASS" : "FAIL");
      ok &= (max_diff == 0.0);
    }

    CUDA_CHECK(cudaFree(d_slots));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_qkvg));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_out0));
    CUDA_CHECK(cudaFree(d_out1));
  }

  return ok;
}

// =============================================================================
// Test 5: CUDA Graph Capture + Replay Across Changing d_pos Without Recapture!
// =============================================================================

static bool test_cuda_graph_dynamic_pos() {
  std::printf("\n=== TEST 5: CUDA Graph Capture + Replay Across Changing d_pos ===\n");
  bool ok = true;

  GlimmerKVConfig cfg{};
  cfg.max_slots = 1;
  cfg.max_global_ctx = 8192;
  cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
  cfg.use_vmm = true;
  cfg.vmm_max_bytes = 256ULL << 20;
  cfg.num_swa_layers = 1;
  cfg.num_global_layers = 1;

  GlimmerHybridKVCache kv;
  GlimmerAttnWorkspace ws;
  ok &= kv.init(cfg) && ws.init(16, 256);
  ok &= kv.ensure_slot_capacity(0, 4200);

  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));

  __nv_bfloat16 *d_qkvg, *d_q, *d_out_graph, *d_out_eager;
  int32_t* d_pos;
  CUDA_CHECK(cudaMalloc(&d_qkvg, 16 * kQkvGateDim * 2));
  CUDA_CHECK(cudaMalloc(&d_q, 16 * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_out_graph, 16 * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_out_eager, 16 * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));

  // Populate 4100 tokens sequentially on il=0 (SWA) and il=3 (Global NVFP4)
  std::vector<__nv_bfloat16> h_tok(16 * kQkvGateDim);
  for (int32_t p = 0; p < 4100; p += 16) {
    for (int t = 0; t < 16; ++t) {
      for (int i = 0; i < kQkvGateDim; ++i) {
        h_tok[t * kQkvGateDim + i] = host_f32_to_bf16(det_rand_f32(5555, static_cast<int64_t>(p + t) * kQkvGateDim + i, 1.0f));
      }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_qkvg, h_tok.data(), h_tok.size() * 2, cudaMemcpyHostToDevice, stream));
    launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 0, 0, nullptr, p, 16, nullptr, stream);
    launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 3, 0, nullptr, p, 16, nullptr, stream);
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Capture ONE graph per (layer_id, M) and replay at positions {64, 512, 2048, 2500, 4096} without recapture!
  const int32_t test_positions[] = {64, 512, 2048, 2500, 4096};
  for (int il : {0, 3}) {
    for (int M : {1, 16}) {
      BF16TokenKV* stage_ptr = (!is_global_layer(il) && M > 1) ? ws.d_swa_stage : nullptr;
      const int32_t fixed_splits = 16;

      // Capture ONCE!
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      launch_fused_qknorm_rope_kvstore_packed(
          d_qkvg, d_q, kv, il, 0, d_pos, 0, M, stage_ptr, stream);
      launch_glimmer_attention_gated(
          d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
          d_out_graph, kv, ws, il, 0, d_pos, 0, M, stage_ptr, false,
          kAttnScale, fixed_splits, stream);
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
      CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

      double worst_diff = 0.0;
      for (int32_t pos : test_positions) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        // Replay captured graph!
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        // Run eager reference at the same pos!
        launch_fused_qknorm_rope_kvstore_packed(
            d_qkvg, d_q, kv, il, 0, d_pos, pos, M, stage_ptr, stream);
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out_eager, kv, ws, il, 0, d_pos, pos, M, stage_ptr, false,
            kAttnScale, fixed_splits, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hg(M * kQDim), he(M * kQDim);
        CUDA_CHECK(cudaMemcpy(hg.data(), d_out_graph, hg.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(he.data(), d_out_eager, he.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hg.size(); ++i) {
          worst_diff = std::max(worst_diff,
              static_cast<double>(std::fabs(host_bf16_to_f32(hg[i]) - host_bf16_to_f32(he[i]))));
        }
      }
      CUDA_CHECK(cudaGraphExecDestroy(exec));
      CUDA_CHECK(cudaGraphDestroy(graph));

      std::printf("  CUDA Graph Replay (il=%d, M=%2d, pos={64..4096}): max_diff=%.3e %s\n",
                  il, M, worst_diff, (worst_diff == 0.0) ? "PASS" : "FAIL");
      ok &= (worst_diff == 0.0);
    }
  }

  CUDA_CHECK(cudaFree(d_qkvg));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_out_graph));
  CUDA_CHECK(cudaFree(d_out_eager));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaStreamDestroy(stream));
  return ok;
}

// =============================================================================
// Test 6: Microsecond Benchmarks at ctx=512, 4096, 32768 (M=1 and M=16)
// =============================================================================

static void run_benchmarks() {
  std::printf("\n=== TEST 6: Latency Benchmarks on GB10 (sm_121a) ===\n");
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreate(&stream));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));

  GlimmerAttnWorkspace ws;
  ws.init(16, 256);

  __nv_bfloat16 *d_qkvg, *d_q, *d_out, *d_h0, *d_h1, *d_wp, *d_wpre;
  int32_t* d_pos;
  CUDA_CHECK(cudaMalloc(&d_qkvg, 16 * kQkvGateDim * 2));
  CUDA_CHECK(cudaMalloc(&d_q, 16 * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_out, 16 * kQDim * 2));
  CUDA_CHECK(cudaMalloc(&d_h0, 16 * kHidden * 2));
  CUDA_CHECK(cudaMalloc(&d_h1, 16 * kHidden * 2));
  CUDA_CHECK(cudaMalloc(&d_wp, kHidden * 2));
  CUDA_CHECK(cudaMalloc(&d_wpre, kHidden * 2));
  CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
  CUDA_CHECK(cudaMemset(d_qkvg, 0x3C, 16 * kQkvGateDim * 2));
  CUDA_CHECK(cudaMemset(d_q, 0x3C, 16 * kQDim * 2));
  CUDA_CHECK(cudaMemset(d_h0, 0x3C, 16 * kHidden * 2));
  CUDA_CHECK(cudaMemset(d_h1, 0x3C, 16 * kHidden * 2));
  CUDA_CHECK(cudaMemset(d_wp, 0x00, kHidden * 2));
  CUDA_CHECK(cudaMemset(d_wpre, 0x00, kHidden * 2));

  NVFP4ActView nv{};
  nv.cols = kHidden;
  CUDA_CHECK(cudaMalloc(&nv.q, 16 * (kHidden / 2)));
  CUDA_CHECK(cudaMalloc(&nv.sc, 16 * (kHidden / 16)));
  CUDA_CHECK(cudaMalloc(&nv.s2, 16 * sizeof(float)));

  auto bench_us = [&](auto fn, int warmup = 20, int iters = 100) -> float {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return (ms * 1000.0f) / static_cast<float>(iters);
  };

  // Norm benchmarks
  for (int M : {1, 16}) {
    float us_fused = bench_us([&]() {
      launch_fused_postnorm_res_prenorm(
          d_h0, d_h1, d_wp, d_wpre, d_h1, d_h0, M, kHidden, kPostNormEps, kRmsEps, true, stream);
    });
    float us_fused_fp4 = bench_us([&]() {
      launch_fused_postnorm_res_prenorm_nvfp4(
          d_h0, d_h1, d_wp, d_wpre, d_h1, nv, nullptr, M, kHidden, kPostNormEps, kRmsEps, 0.0f, nullptr, stream);
    });
    std::printf("  Fused PostNorm+Res+PreNorm     (M=%2d): %6.2f us | +NVFP4 quant: %6.2f us\n",
                M, us_fused, us_fused_fp4);
  }

  // Global NVFP4-unit KV + SWA-2048 BF16 KV cache (1 SWA + 1 Global layer for minimal benchmark VRAM)
  {
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 65536;
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 1;
    cfg.num_global_layers = 1;

    GlimmerHybridKVCache kv;
    kv.init(cfg);
    kv.ensure_slot_capacity(0, 33000);

    for (int M : {1, 16}) {
      int32_t pos = 4096;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_qkv_swa = bench_us([&]() {
        launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 0, 0, d_pos, pos, M, (M > 1 ? ws.d_swa_stage : nullptr), stream);
      });
      float us_qkv_glob = bench_us([&]() {
        launch_fused_qknorm_rope_kvstore_packed(d_qkvg, d_q, kv, 3, 0, d_pos, pos, M, nullptr, stream);
      });
      std::printf("  Fused QKNorm+RoPE+KVStore      (M=%2d): SWA=%.2f us | Global-NVFP4=%.2f us\n",
                  M, us_qkv_swa, us_qkv_glob);
    }

    std::printf("\n  --- Attention + Fused Sigmoid Gate Latency (us) ---\n");
    for (int ctx : {512, 4096, 32768}) {
      int32_t pos0 = ctx - 1;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m1 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 3, 0, d_pos, pos0, 1, nullptr, false, kAttnScale, 0, stream);
      });
      int32_t pos16 = ctx - 16;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos16, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m16 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 3, 0, d_pos, pos16, 16, nullptr, false, kAttnScale, 0, stream);
      });
      double kv_mb = static_cast<double>(ctx) * (sizeof(NVFP4Block16KV) / 16) / (1024.0 * 1024.0);
      double bw_m1 = (static_cast<double>(ctx) * (sizeof(NVFP4Block16KV) / 16)) / (us_m1 * 1e3);
      std::printf("  Global NoPE NVFP4-unit ctx=%5d (KV=%.2f MB): M= 1 -> %6.2f us (%.1f GB/s) | M=16 -> %6.2f us\n",
                  ctx, kv_mb, us_m1, bw_m1, us_m16);
    }

    for (int ctx : {512, 2048}) {
      int32_t pos0 = ctx - 1;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m1 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 0, 0, d_pos, pos0, 1, nullptr, false, kAttnScale, 0, stream);
      });
      int32_t pos16 = ctx - 16;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos16, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m16 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 0, 0, d_pos, pos16, 16, ws.d_swa_stage, true, kAttnScale, 0, stream);
      });
      double bw_m1 = (static_cast<double>(ctx) * sizeof(BF16TokenKV)) / (us_m1 * 1e3);
      std::printf("  SWA-2048 BF16          ctx=%5d (KV=%.2f MB): M= 1 -> %6.2f us (%.1f GB/s) | M=16 -> %6.2f us\n",
                  ctx, static_cast<double>(ctx) * sizeof(BF16TokenKV) / (1024.0 * 1024.0),
                  us_m1, bw_m1, us_m16);
    }
  }

  // Global BF16-debug benchmark comparison
  {
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 65536;
    cfg.global_mode = GlobalKVMode::BF16_DEBUG;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 0;
    cfg.num_global_layers = 1;

    GlimmerHybridKVCache kv;
    kv.init(cfg);
    kv.ensure_slot_capacity(0, 33000);

    for (int ctx : {512, 4096, 32768}) {
      int32_t pos0 = ctx - 1;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos0, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m1 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 3, 0, d_pos, pos0, 1, nullptr, false, kAttnScale, 0, stream);
      });
      int32_t pos16 = ctx - 16;
      CUDA_CHECK(cudaMemcpy(d_pos, &pos16, sizeof(int32_t), cudaMemcpyHostToDevice));
      float us_m16 = bench_us([&]() {
        launch_glimmer_attention_gated(
            d_q, d_qkvg + kQDim + 2 * kKvDim, kQkvGateDim,
            d_out, kv, ws, 3, 0, d_pos, pos16, 16, nullptr, false, kAttnScale, 0, stream);
      });
      double bw_m1 = (static_cast<double>(ctx) * sizeof(BF16TokenKV)) / (us_m1 * 1e3);
      std::printf("  Global NoPE BF16-debug ctx=%5d (KV=%.2f MB): M= 1 -> %6.2f us (%.1f GB/s) | M=16 -> %6.2f us\n",
                  ctx, static_cast<double>(ctx) * sizeof(BF16TokenKV) / (1024.0 * 1024.0),
                  us_m1, bw_m1, us_m16);
    }
  }

  CUDA_CHECK(cudaFree(nv.q));
  CUDA_CHECK(cudaFree(nv.sc));
  CUDA_CHECK(cudaFree(nv.s2));
  CUDA_CHECK(cudaFree(d_qkvg));
  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_out));
  CUDA_CHECK(cudaFree(d_h0));
  CUDA_CHECK(cudaFree(d_h1));
  CUDA_CHECK(cudaFree(d_wp));
  CUDA_CHECK(cudaFree(d_wpre));
  CUDA_CHECK(cudaFree(d_pos));
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaStreamDestroy(stream));
}

// =============================================================================
// Wave 4 CoreA Verification: Fused FP16 Pre-Convert, BF16 Tap Capture,
// P1-2 release_slot sync guard, and P0-11 restore_slot_from_host bounds checks
// =============================================================================

static bool test_wave4_fusions_and_fixes() {
  std::printf("\n=== TEST 5b: Wave 4 Fused FP16 Pre-Convert + BF16 Tap + KV Safety Fixes ===\n");
  bool ok = true;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // 1. Fused PostNorm+Res+PreNorm: pre_f16_out (clamped) + tap_out_bf16 (contiguous & strided)
  {
    const int32_t M = 16;
    const int32_t D = kHidden;
    const int32_t n_taps = 5;
    const int32_t tap_idx = 2;
    const size_t n_el = static_cast<size_t>(M) * D;

    std::vector<__nv_bfloat16> h_sub(n_el), h_res(n_el), h_wp(D), h_wpre(D);
    for (size_t i = 0; i < n_el; ++i) {
      h_sub[i] = host_f32_to_bf16(det_rand_f32(4101, static_cast<int64_t>(i), 2.5f));
      h_res[i] = host_f32_to_bf16(det_rand_f32(4102, static_cast<int64_t>(i), 3.0f));
    }
    for (int32_t i = 0; i < D; ++i) {
      h_wp[i]   = host_f32_to_bf16(det_rand_f32(4103, i, 0.25f));
      // Inject a huge weight on col 0 to trigger >65504 clamping!
      h_wpre[i] = (i == 0) ? host_f32_to_bf16(90000.0f) : host_f32_to_bf16(det_rand_f32(4104, i, 0.5f));
    }

    __nv_bfloat16 *d_sub = nullptr, *d_res = nullptr, *d_wp = nullptr, *d_wpre = nullptr;
    __nv_bfloat16 *d_rout = nullptr, *d_pre = nullptr, *d_tap = nullptr;
    __half *d_f16 = nullptr, *d_f16_rms = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sub,  n_el * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_res,  n_el * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wp,   D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wpre, D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rout, n_el * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_pre,  n_el * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tap,  n_el * n_taps * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_f16,     n_el * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_f16_rms, n_el * sizeof(__half)));
    CUDA_CHECK(cudaMemsetAsync(d_tap, 0, n_el * n_taps * sizeof(__nv_bfloat16), stream));

    CUDA_CHECK(cudaMemcpyAsync(d_sub,  h_sub.data(),  n_el * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_res,  h_res.data(),  n_el * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wp,   h_wp.data(),   D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wpre, h_wpre.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

    launch_fused_postnorm_res_prenorm(
        d_sub, d_res, d_wp, d_wpre, d_rout, d_pre, M, D,
        kPostNormEps, kRmsEps, /*pre_is_centered=*/true, stream,
        d_f16, d_tap + static_cast<size_t>(tap_idx) * D, n_taps * D);

    // Also test launch_rmsnorm_centered fused pre_f16_out
    launch_rmsnorm_centered(d_rout, d_wpre, d_sub, M, D, kRmsEps, stream, d_f16_rms);

    std::vector<__nv_bfloat16> h_rout(n_el), h_pre(n_el), h_tap(n_el * n_taps), h_rms_bf(n_el);
    std::vector<__half> h_f16(n_el), h_f16_rms(n_el);
    CUDA_CHECK(cudaMemcpyAsync(h_rout.data(),    d_rout,    n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_pre.data(),     d_pre,     n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_tap.data(),     d_tap,     n_el * n_taps * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_rms_bf.data(),  d_sub,     n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_f16.data(),     d_f16,     n_el * sizeof(__half), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_f16_rms.data(), d_f16_rms, n_el * sizeof(__half), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int f16_mism = 0, tap_mism = 0, rms_f16_mism = 0;
    for (int32_t m = 0; m < M; ++m) {
      for (int32_t c = 0; c < D; ++c) {
        const size_t idx = static_cast<size_t>(m) * D + c;
        const float pre_f = host_bf16_to_f32(h_pre[idx]);
        const __half exp_h = __float2half_rn(std::fmin(std::fmax(pre_f, -65504.0f), 65504.0f));
        uint16_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &h_f16[idx], 2);
        std::memcpy(&b_bits, &exp_h, 2);
        if (a_bits != b_bits) ++f16_mism;

        const float rms_f = host_bf16_to_f32(h_rms_bf[idx]);
        const __half exp_rh = __float2half_rn(std::fmin(std::fmax(rms_f, -65504.0f), 65504.0f));
        std::memcpy(&a_bits, &h_f16_rms[idx], 2);
        std::memcpy(&b_bits, &exp_rh, 2);
        if (a_bits != b_bits) ++rms_f16_mism;

        const size_t tap_off = (static_cast<size_t>(m) * n_taps + tap_idx) * D + c;
        uint16_t r_bits = 0, t_bits = 0;
        std::memcpy(&r_bits, &h_rout[idx], 2);
        std::memcpy(&t_bits, &h_tap[tap_off], 2);
        if (r_bits != t_bits) ++tap_mism;
      }
    }
    const bool pass1 = (f16_mism == 0 && rms_f16_mism == 0 && tap_mism == 0);
    std::printf("  [Fused Norm->FP16 + Tap] pre_f16_mism=%d rms_f16_mism=%d tap_bf16_mism=%d [%s]\n",
                f16_mism, rms_f16_mism, tap_mism, pass1 ? "PASS" : "FAIL");
    ok &= pass1;

    CUDA_CHECK(cudaFree(d_sub));
    CUDA_CHECK(cudaFree(d_res));
    CUDA_CHECK(cudaFree(d_wp));
    CUDA_CHECK(cudaFree(d_wpre));
    CUDA_CHECK(cudaFree(d_rout));
    CUDA_CHECK(cudaFree(d_pre));
    CUDA_CHECK(cudaFree(d_tap));
    CUDA_CHECK(cudaFree(d_f16));
    CUDA_CHECK(cudaFree(d_f16_rms));
  }

  // 2. Attention reduce_gate + M>16 non-splitK fused pre_f16_out bit-exact parity
  {
    GlimmerKVConfig cfg{};
    cfg.max_slots = 2;
    cfg.max_global_ctx = 4096;
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 1;
    cfg.num_global_layers = 1;

    GlimmerHybridKVCache kv;
    GlimmerAttnWorkspace ws;
    ok &= kv.init(cfg) && ws.init(16, 128);
    ok &= kv.ensure_slot_capacity(0, 256, stream);

    const int32_t M_max = 32;
    __nv_bfloat16 *d_q = nullptr, *d_gate = nullptr, *d_out = nullptr;
    __half* d_out_f16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q,       static_cast<size_t>(M_max) * kQDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_gate,    static_cast<size_t>(M_max) * kQDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out,     static_cast<size_t>(M_max) * kQDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_f16, static_cast<size_t>(M_max) * kQDim * sizeof(__half)));
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(M_max) * kQDim), h_g(static_cast<size_t>(M_max) * kQDim);
    for (size_t i = 0; i < h_q.size(); ++i) {
      h_q[i] = host_f32_to_bf16(det_rand_f32(4201, static_cast<int64_t>(i), 0.7f));
      h_g[i] = host_f32_to_bf16(det_rand_f32(4202, static_cast<int64_t>(i), 1.5f));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_q,    h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gate, h_g.data(), h_g.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

    int attn_f16_mism = 0;
    for (int32_t M : {1, 16, 32}) {
      launch_glimmer_attention_gated(
          d_q, d_gate, kQDim, d_out, kv, ws, /*layer_id=*/0, /*slot_id=*/0,
          nullptr, /*pos0=*/64, M, nullptr, false, kAttnScale, 0, stream, d_out_f16);
      const size_t n_el = static_cast<size_t>(M) * kQDim;
      std::vector<__nv_bfloat16> h_bf(n_el);
      std::vector<__half> h_h(n_el);
      CUDA_CHECK(cudaMemcpyAsync(h_bf.data(), d_out,     n_el * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_h.data(),  d_out_f16, n_el * sizeof(__half), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (size_t i = 0; i < n_el; ++i) {
        const float f = host_bf16_to_f32(h_bf[i]);
        const __half exp_h = __float2half_rn(std::fmin(std::fmax(f, -65504.0f), 65504.0f));
        uint16_t a_bits = 0, b_bits = 0;
        std::memcpy(&a_bits, &h_h[i], 2);
        std::memcpy(&b_bits, &exp_h, 2);
        if (a_bits != b_bits) ++attn_f16_mism;
      }
    }
    std::printf("  [Fused Attn->FP16 M=1,16,32] mismatches=%d [%s]\n",
                attn_f16_mism, attn_f16_mism == 0 ? "PASS" : "FAIL");
    ok &= (attn_f16_mism == 0);

    // 3. P0-11: restore_slot_from_host bounds check on truncated snapshot + P1-2 release_slot no-op guard
    GlimmerKVPrefixSnapshot snap{};
    bool snap_ok = kv.snapshot_slot_to_host(0, 64, snap, stream);
    GlimmerKVPrefixSnapshot bad_swa = snap;
    if (!bad_swa.swa_host.empty()) bad_swa.swa_host.pop_back();
    GlimmerKVPrefixSnapshot bad_glob = snap;
    if (!bad_glob.global_host.empty()) bad_glob.global_host.pop_back();
    GlimmerKVPrefixSnapshot bad_neg = snap;
    bad_neg.seq_len = -1;

    const bool rej_swa  = !kv.restore_slot_from_host(1, bad_swa, stream);
    const bool rej_glob = !kv.restore_slot_from_host(1, bad_glob, stream);
    const bool rej_neg  = !kv.restore_slot_from_host(1, bad_neg, stream);
    const bool acc_good = kv.restore_slot_from_host(1, snap, stream);
    // P1-2: release_slot with keep_global_pages >= mapped_pages should be a safe no-op
    kv.release_slot(1, /*keep_global_pages=*/4, /*release_swa=*/false);
    kv.release_slot(1, /*keep_global_pages=*/0, /*release_swa=*/true);

    // P0-4 & P0-5: ensure_slot_capacity(neg), release_slot(cudaError_t), clone_slot_gpu(neg/OOB/SWA-2048 wrap guard)
    const bool rej_cap_neg = !kv.ensure_slot_capacity(0, -1, stream);
    cudaError_t cerr = cudaSuccess;
    const bool rej_cln_neg  = !kv.clone_slot_gpu(1, 0, -5, stream, -1, &cerr) && (cerr == cudaErrorInvalidValue);
    const bool rej_cln_oob  = !kv.clone_slot_gpu(99, 0, 16, stream, -1, &cerr) && (cerr == cudaErrorInvalidValue);
    const bool rej_cln_swa  = !kv.clone_slot_gpu(1, 0, 1024, stream, /*src_seq_len=*/3000, &cerr) && (cerr == cudaErrorInvalidValue);
    const bool acc_cln_ok   = kv.clone_slot_gpu(1, 0, 64, stream, /*src_seq_len=*/64, &cerr) && (cerr == cudaSuccess);
    const cudaError_t rel_bad = kv.release_slot(-1, 0, false);
    const cudaError_t rel_ok  = kv.release_slot(1, 0, true);
    const bool pass_p04_p05 = rej_cap_neg && rej_cln_neg && rej_cln_oob && rej_cln_swa && acc_cln_ok &&
                              (rel_bad == cudaErrorInvalidValue) && (rel_ok == cudaSuccess);

    const bool pass3 = snap_ok && rej_swa && rej_glob && rej_neg && acc_good && pass_p04_p05;
    std::printf("  [KV Safety P0-11/P1-2/P0-4/P0-5] snap=%d rej_swa=%d rej_glob=%d rej_neg=%d good=%d p04_p05=%d [%s]\n",
                snap_ok ? 1 : 0, rej_swa ? 1 : 0, rej_glob ? 1 : 0, rej_neg ? 1 : 0, acc_good ? 1 : 0,
                pass_p04_p05 ? 1 : 0, pass3 ? "PASS" : "FAIL");
    ok &= pass3;

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_f16));
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  return ok;
}

// =============================================================================
// Main
// =============================================================================

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("Muse Glimmer 1.5 Attn/KV/Norm Suite on %s (SM %d.%d, %d SMs)\n",
              prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  bool all_ok = true;

  // Test 1: All norms & fused residual-norm (+ NVFP4)
  all_ok &= test_norms_and_fused();

  // Test 2: SWA-2048 BF16 (il=0) at pos=128 (M=1, M=16, M=64 prefill) + wraparound pos=2500 (M=1, M=16)
  {
    std::printf("\n=== TEST 2: SWA-2048 BF16 Layer (il=0) + Wraparound Cutoff ===\n");
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 4096;
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 1;
    cfg.num_global_layers = 1;
    GlimmerHybridKVCache kv;
    GlimmerAttnWorkspace ws;
    all_ok &= kv.init(cfg) && ws.init(16, 256);

    all_ok &= verify_layer_scenario("SWA il=0 pos=128  M= 1 (decode)", kv, ws, 0, 128, 1);
    all_ok &= verify_layer_scenario("SWA il=0 pos=128  M=16 (verify)", kv, ws, 0, 128, 16);
    all_ok &= verify_layer_scenario("SWA il=0 pos=128  M=64 (FA2 prefill)", kv, ws, 0, 128, 64);
    all_ok &= verify_layer_scenario("SWA il=0 pos=2500 M= 1 (wraparound)", kv, ws, 0, 2500, 1);
    all_ok &= verify_layer_scenario("SWA il=0 pos=2500 M=16 (wraparound)", kv, ws, 0, 2500, 16);
    all_ok &= verify_layer_scenario("SWA il=0 pos=2500 M=64 (wrap prefill)", kv, ws, 0, 2500, 64);
  }

  // Test 3a: Global NoPE BF16-debug mode (il=3) at ctx=128, 4096, 32768
  {
    std::printf("\n=== TEST 3a: Global NoPE BF16-Debug Mode (il=3) ===\n");
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 40960;
    cfg.global_mode = GlobalKVMode::BF16_DEBUG;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 0;
    cfg.num_global_layers = 1;
    GlimmerHybridKVCache kv;
    GlimmerAttnWorkspace ws;
    all_ok &= kv.init(cfg) && ws.init(16, 256);

    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx=  128 M= 1", kv, ws, 3, 127, 1);
    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx=  128 M=16", kv, ws, 3, 112, 16);
    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx= 4096 M= 1", kv, ws, 3, 4095, 1);
    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx= 4096 M=16", kv, ws, 3, 4080, 16);
    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx=32768 M= 1", kv, ws, 3, 32767, 1);
    all_ok &= verify_layer_scenario("Global BF16 il=3 ctx=32768 M=16", kv, ws, 3, 32752, 16);
  }

  // Test 3b: Global NoPE NVFP4-Unit QAT mode (il=3) at ctx=128, 4096, 32768
  {
    std::printf("\n=== TEST 3b: Global NoPE NVFP4-Unit QAT Mode (il=3) ===\n");
    GlimmerKVConfig cfg{};
    cfg.max_slots = 1;
    cfg.max_global_ctx = 40960;
    cfg.global_mode = GlobalKVMode::NVFP4_UNIT;
    cfg.use_vmm = true;
    cfg.vmm_max_bytes = 256ULL << 20;
    cfg.num_swa_layers = 0;
    cfg.num_global_layers = 1;
    GlimmerHybridKVCache kv;
    GlimmerAttnWorkspace ws;
    all_ok &= kv.init(cfg) && ws.init(16, 256);

    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx=  128 M= 1", kv, ws, 3, 127, 1, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx=  128 M=16", kv, ws, 3, 112, 16, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx=  128 M=64", kv, ws, 3, 128, 64, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx= 4096 M= 1", kv, ws, 3, 4095, 1, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx= 4096 M=16", kv, ws, 3, 4080, 16, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx=32768 M= 1", kv, ws, 3, 32767, 1, true, true);
    all_ok &= verify_layer_scenario("Global NVFP4 il=3 ctx=32768 M=16", kv, ws, 3, 32752, 16, true, true);
  }

  // Test 4: VMM 1M+ virtual reservation + Prefix snapshot/restore + Continuous Batching
  all_ok &= test_vmm_prefix_and_batched();

  // Test 5: CUDA Graph capture + replay across changing d_pos without recapture
  all_ok &= test_cuda_graph_dynamic_pos();

  // Test 5b: Wave 4 fused FP16 pre-convert, BF16 tap capture, and P0-11/P1-2 KV safety fixes
  all_ok &= test_wave4_fusions_and_fixes();

  // Test 6: Benchmarks
  run_benchmarks();

  std::printf("\n====================================================================\n");
  std::printf("OVERALL RESULT: %s\n", all_ok ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
  std::printf("====================================================================\n");
  return all_ok ? 0 : 1;
}
