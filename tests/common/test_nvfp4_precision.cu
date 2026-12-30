// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_nvfp4_precision.cu — Desktop Blackwell / Ada / Ampere CUDA Verification
// for engines/common/neutr_nvfp4_precision_kernels.cuh
// =============================================================================
// Verifies CPU reference parity, numerical precision recovery, raw GGML_NVFP4
// live-engine dispatch, and non-multiple / NaN / tiny-alpha edge cases across:
//   (a) ResServe M-Ext fused pack8 quantize + compensated GEMV (planar & GGML)
//   (b) FlipQuant 16x64 tile MixFP4 (E2M1/E0M3) GEMM with bit-7 scale tags
//   (c) SpliceGEMM bulk NVFP4 + decoupled sparse BF16 hot-channel epilogue
//
// Build (sm_86 / sm_89 / sm_120a / sm_121a):
//   nvcc -O3 -std=c++20 -arch=sm_121a -Iengines/common \
//       tests/common/test_nvfp4_precision.cu -o /tmp/test_nvfp4_precision_cuda

#define NEUTR_NVFP4_PRECISION_STANDALONE_KERNELS 1
#include "neutr_nvfp4_precision.hpp"
#include "neutr_nvfp4_precision_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#define CUDA_CHECK(expr)                                                               \
  do {                                                                                 \
    cudaError_t _err = (expr);                                                         \
    if (_err != cudaSuccess) {                                                         \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                   cudaGetErrorString(_err));                                          \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

namespace {

using namespace neutr::nvfp4;
namespace ncuda = neutr::nvfp4::cuda;

struct HostNVFP4 {
  int rows = 0;
  int cols = 0;
  int padded_cols = 0;
  float alpha = 1.0f;
  std::vector<float> row_alphas;
  std::vector<uint8_t> codes;
  std::vector<uint8_t> scales;
};

HostNVFP4 host_quantize_nvfp4(
    const float* data, int rows, int cols, int mode /*0=std,1=4/6,2=e0m3*/,
    bool per_row = false, float override_alpha = 0.0f, bool clamp_min = false) {
  HostNVFP4 t;
  t.rows = rows;
  t.cols = cols;
  t.padded_cols = ncuda::pad_k16(cols);
  const int blocks = t.padded_cols / 16;
  t.codes.assign(static_cast<size_t>(rows) * static_cast<size_t>(t.padded_cols / 2), 0u);
  t.scales.assign(static_cast<size_t>(rows) * static_cast<size_t>(blocks), 0u);
  t.row_alphas.assign(static_cast<size_t>(rows), 1.0f);

  auto calc_alpha = [](const float* p, size_t n) {
    float am = 0.0f;
    for (size_t i = 0; i < n; ++i) {
      if (!ncuda::hd_isnan(p[i])) am = std::max(am, std::fabs(p[i]));
    }
    return (am > 0.0f) ? (am / ncuda::kTensorScaleDenom) : 1.0f;
  };
  if (!per_row) {
    t.alpha = (override_alpha > 0.0f) ? override_alpha
                                      : calc_alpha(data, static_cast<size_t>(rows) * static_cast<size_t>(cols));
    std::fill(t.row_alphas.begin(), t.row_alphas.end(), t.alpha);
  } else {
    for (int r = 0; r < rows; ++r) {
      t.row_alphas[static_cast<size_t>(r)] =
          (override_alpha > 0.0f)
              ? override_alpha
              : calc_alpha(data + static_cast<size_t>(r) * static_cast<size_t>(cols), static_cast<size_t>(cols));
    }
    t.alpha = 1.0f;
  }

  for (int r = 0; r < rows; ++r) {
    const float a = t.row_alphas[static_cast<size_t>(r)];
    for (int b = 0; b < blocks; ++b) {
      float blk[16];
      float amax = 0.0f;
      for (int i = 0; i < 16; ++i) {
        const int col = b * 16 + i;
        float v = (col < cols) ? data[static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(col)] : 0.0f;
        if (ncuda::hd_isnan(v)) v = 0.0f;
        blk[i] = v;
        amax = std::max(amax, std::fabs(v));
      }
      auto pack = [&](float div, bool e0m3, uint8_t* dst8, uint8_t& out_sf) -> double {
        const uint8_t sf7 = (amax > 0.0f && a > 0.0f) ? ncuda::hd_float_to_ue4m3((amax / div) / a, clamp_min)
                                                      : (clamp_min ? 1u : 0u);
        out_sf = static_cast<uint8_t>(sf7 | (e0m3 ? 0x80u : 0x00u));
        const float eff = a * ncuda::hd_ue4m3_to_float(sf7);
        const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
        const bool use_inv = (eff > 0.0f) && ncuda::hd_isfinite(inv);
        auto q_elem = [&](float val) -> uint8_t {
          if (!(eff > 0.0f) || val == 0.0f) return 0u;
          const float scaled = use_inv ? (val * inv) : (val / eff);
          return e0m3 ? ncuda::hd_float_to_e0m3(scaled) : ncuda::hd_float_to_e2m1(scaled);
        };
        double err = 0.0;
        for (int i = 0; i < 16; i += 2) {
          const uint8_t c0 = q_elem(blk[i]);
          const uint8_t c1 = q_elem(blk[i + 1]);
          dst8[i >> 1] = static_cast<uint8_t>(c0 | (c1 << 4));
          const float r0 = eff * (e0m3 ? ncuda::hd_e0m3_to_float(c0) : ncuda::hd_e2m1_to_float(c0));
          const float r1 = eff * (e0m3 ? ncuda::hd_e0m3_to_float(c1) : ncuda::hd_e2m1_to_float(c1));
          const double e0 = blk[i] - r0, e1 = blk[i + 1] - r1;
          err += e0 * e0 + e1 * e1;
        }
        return err;
      };
      uint8_t* dst = t.codes.data() + static_cast<size_t>(r) * static_cast<size_t>(t.padded_cols / 2) +
                     static_cast<size_t>(b) * 8u;
      if (mode == 2) {
        uint8_t sf = 0;
        pack(7.0f, true, dst, sf);
        t.scales[static_cast<size_t>(r) * static_cast<size_t>(blocks) + static_cast<size_t>(b)] = sf;
      } else if (mode == 0) {
        uint8_t sf = 0;
        pack(6.0f, false, dst, sf);
        t.scales[static_cast<size_t>(r) * static_cast<size_t>(blocks) + static_cast<size_t>(b)] = sf;
      } else {
        uint8_t p6[8], p4[8], sf6 = 0, sf4 = 0;
        const double e6 = pack(6.0f, false, p6, sf6);
        const double e4 = pack(4.0f, false, p4, sf4);
        if (e4 < e6) {
          std::memcpy(dst, p4, 8);
          t.scales[static_cast<size_t>(r) * static_cast<size_t>(blocks) + static_cast<size_t>(b)] = sf4;
        } else {
          std::memcpy(dst, p6, 8);
          t.scales[static_cast<size_t>(r) * static_cast<size_t>(blocks) + static_cast<size_t>(b)] = sf6;
        }
      }
    }
  }
  return t;
}

std::vector<float> host_dequantize(const HostNVFP4& t) {
  std::vector<float> out(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols), 0.0f);
  const int blocks = t.padded_cols / 16;
  for (int r = 0; r < t.rows; ++r) {
    const float a = t.row_alphas[static_cast<size_t>(r)];
    for (int b = 0; b < blocks; ++b) {
      const uint8_t sf = t.scales[static_cast<size_t>(r) * static_cast<size_t>(blocks) + static_cast<size_t>(b)];
      const bool e0m3 = (sf & 0x80u) != 0u;
      const float eff = a * ncuda::hd_ue4m3_to_float(sf);
      const uint8_t* p = t.codes.data() + static_cast<size_t>(r) * static_cast<size_t>(t.padded_cols / 2) +
                         static_cast<size_t>(b) * 8u;
      for (int i = 0; i < 16; ++i) {
        const int col = b * 16 + i;
        if (col >= t.cols) break;
        const uint8_t byte_v = p[i >> 1];
        const uint8_t c4 = (i & 1) ? ((byte_v >> 4) & 0xFu) : (byte_v & 0xFu);
        out[static_cast<size_t>(r) * static_cast<size_t>(t.cols) + static_cast<size_t>(col)] =
            eff * (e0m3 ? ncuda::hd_e0m3_to_float(c4) : ncuda::hd_e2m1_to_float(c4));
      }
    }
  }
  return out;
}

std::vector<float> host_gemm_nt(const float* X, const float* W, int M, int N, int K) {
  std::vector<float> Y(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      const float* xm = X + static_cast<size_t>(m) * static_cast<size_t>(K);
      const float* wn = W + static_cast<size_t>(n) * static_cast<size_t>(K);
      for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
      Y[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] = acc;
    }
  }
  return Y;
}

// Pack planar HostNVFP4 into NeuTR GGML_NVFP4 (qtype 40) row layout:
// [0..K/2) E2M1 nibbles, [K/2..K/2+K/16) UE4M3 scales, [align4(..)) FP32 s2, 16B row pad.
std::vector<uint8_t> pack_ggml_nvfp4_rows(const HostNVFP4& w, int& out_row_bytes) {
  const int K = w.padded_cols;
  const int q_bytes = K >> 1;
  const int s_bytes = K >> 4;
  const int s2_off = (q_bytes + s_bytes + 3) & ~3;
  out_row_bytes = (s2_off + 4 + 15) & ~15;
  std::vector<uint8_t> buf(static_cast<size_t>(w.rows) * static_cast<size_t>(out_row_bytes), 0u);
  for (int n = 0; n < w.rows; ++n) {
    uint8_t* dst_row = buf.data() + static_cast<size_t>(n) * static_cast<size_t>(out_row_bytes);
    std::memcpy(dst_row,
                w.codes.data() + static_cast<size_t>(n) * static_cast<size_t>(q_bytes),
                static_cast<size_t>(q_bytes));
    for (int b = 0; b < s_bytes; ++b) {
      dst_row[q_bytes + b] =
          w.scales[static_cast<size_t>(n) * static_cast<size_t>(s_bytes) + static_cast<size_t>(b)] & 0x7Fu;
    }
    const float row_s2 = w.row_alphas[static_cast<size_t>(n)];
    std::memcpy(dst_row + s2_off, &row_s2, sizeof(float));
  }
  return buf;
}

struct Metrics {
  double mse = 0, nmse = 0, snr_db = 0, cosine = 0, max_abs = 0;
};

Metrics eval_metrics(const std::vector<float>& ref, const std::vector<float>& got) {
  double sq = 0, re = 0, ge = 0, dot = 0, mx = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i], g = got[i], d = g - r;
    sq += d * d;
    re += r * r;
    ge += g * g;
    dot += r * g;
    mx = std::max(mx, std::fabs(d));
  }
  Metrics m;
  m.mse = sq / static_cast<double>(ref.size());
  m.nmse = (re > 0) ? (sq / re) : 0.0;
  m.snr_db = (sq > 0 && re > 0) ? (10.0 * std::log10(re / sq)) : 120.0;
  m.cosine = (re > 0 && ge > 0) ? (dot / std::sqrt(re * ge)) : 1.0;
  m.max_abs = mx;
  return m;
}

}  // namespace

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== NeuTR NVFP4 Precision CUDA Verification ===\n");
  std::printf("Device: %s (SM %d.%d, SMs=%d)\n", prop.name, prop.major, prop.minor,
              prop.multiProcessorCount);

  const int M = 16;
  const int N = 1024;
  const int K = 2048;
  const int S = 64;
  const int kWarmup = 5;
  const int kIters = 20;

  std::mt19937 rng(20261229);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  std::uniform_real_distribution<float> unif(-1.0f, 1.0f);

  std::vector<float> h_X(static_cast<size_t>(M) * static_cast<size_t>(K));
  std::vector<float> h_W(static_cast<size_t>(N) * static_cast<size_t>(K));
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      const float scale = ((k % 32) == 5) ? 14.0f : 1.0f;
      h_X[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] = norm(rng) * scale;
    }
  }
  for (int n = 0; n < N; ++n) {
    const int rt = n / 16;
    for (int k = 0; k < K; ++k) {
      const int kt = k / 64;
      if (((rt + kt) & 1) == 0) {
        h_W[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] = unif(rng) * 0.45f;
      } else {
        const float u = norm(rng);
        h_W[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
            ((k % 16) == 0) ? (u * 1.1f) : (u * 0.14f);
      }
    }
  }

  const std::vector<float> h_Y_fp32 = host_gemm_nt(h_X.data(), h_W.data(), M, N, K);

  // 1. Plain NVFP4 & ResServe (planar + per-row GGML_NVFP4) host references
  const HostNVFP4 h_Xq = host_quantize_nvfp4(h_X.data(), M, K, 0);
  const HostNVFP4 h_Wq = host_quantize_nvfp4(h_W.data(), N, K, 0);
  const std::vector<float> h_X_deq = host_dequantize(h_Xq);
  const std::vector<float> h_W_deq = host_dequantize(h_Wq);
  const std::vector<float> h_Y_plain_cpu = host_gemm_nt(h_X_deq.data(), h_W_deq.data(), M, N, K);

  std::vector<float> h_R(static_cast<size_t>(M) * static_cast<size_t>(K));
  for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = h_X[i] - h_X_deq[i];
  const HostNVFP4 h_Rq = host_quantize_nvfp4(h_R.data(), M, K, 0, false, h_Xq.alpha);
  const std::vector<float> h_R_deq = host_dequantize(h_Rq);
  std::vector<float> h_XR_sum(h_X_deq.size());
  for (size_t i = 0; i < h_XR_sum.size(); ++i) h_XR_sum[i] = h_X_deq[i] + h_R_deq[i];
  const std::vector<float> h_Y_resserve_cpu = host_gemm_nt(h_XR_sum.data(), h_W_deq.data(), M, N, K);

  // Per-row ResServe reference for GGML_NVFP4 live dispatch
  const HostNVFP4 h_Xq_pr = host_quantize_nvfp4(h_X.data(), M, K, 0, true);
  const std::vector<float> h_Xpr_deq = host_dequantize(h_Xq_pr);
  std::vector<float> h_Rpr(static_cast<size_t>(M) * static_cast<size_t>(K));
  for (size_t i = 0; i < h_Rpr.size(); ++i) h_Rpr[i] = h_X[i] - h_Xpr_deq[i];
  std::vector<float> h_XRpr_sum(h_Xpr_deq.size());
  for (int m = 0; m < M; ++m) {
    const HostNVFP4 rm = host_quantize_nvfp4(
        h_Rpr.data() + static_cast<size_t>(m) * static_cast<size_t>(K), 1, K, 0, false,
        h_Xq_pr.row_alphas[static_cast<size_t>(m)]);
    const auto rm_deq = host_dequantize(rm);
    for (int k = 0; k < K; ++k) {
      const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k);
      h_XRpr_sum[idx] = h_Xpr_deq[idx] + rm_deq[static_cast<size_t>(k)];
    }
  }
  const std::vector<float> h_Y_ggml_cpu = host_gemm_nt(h_XRpr_sum.data(), h_W_deq.data(), M, N, K);
  int ggml_row_bytes = 0;
  const std::vector<uint8_t> h_W_ggml = pack_ggml_nvfp4_rows(h_Wq, ggml_row_bytes);

  // 2. FlipQuant per-16x64 tile gradient-guided format map
  const float alpha_w_fq = h_Wq.alpha;
  const HostNVFP4 h_W0_46 = host_quantize_nvfp4(h_W.data(), N, K, 1, false, alpha_w_fq, true);
  const HostNVFP4 h_W1_e0 = host_quantize_nvfp4(h_W.data(), N, K, 2, false, alpha_w_fq, true);
  const HostNVFP4 h_X_46  = host_quantize_nvfp4(h_X.data(), M, K, 1, true, 0.0f, true);
  const std::vector<float> h_W0_deq = host_dequantize(h_W0_46);
  const std::vector<float> h_W1_deq = host_dequantize(h_W1_e0);
  const std::vector<float> h_X46_deq = host_dequantize(h_X_46);
  const std::vector<float> h_Y_46_cpu = host_gemm_nt(h_X46_deq.data(), h_W0_deq.data(), M, N, K);

  const int num_rt = N / 16;
  const int num_kt = K / 64;
  const int num_tiles = num_rt * num_kt;
  std::vector<float> theta(static_cast<size_t>(num_tiles), -1.0f);
  std::vector<double> adam_m(static_cast<size_t>(num_tiles), 0.0), adam_v(static_cast<size_t>(num_tiles), 0.0);
  std::vector<uint8_t> flip_map(static_cast<size_t>(num_tiles), 0u);
  std::vector<float> dY_tiles(static_cast<size_t>(num_tiles) * static_cast<size_t>(M) * 16u, 0.0f);
  for (int rt = 0; rt < num_rt; ++rt) {
    for (int kt = 0; kt < num_kt; ++kt) {
      const int u = rt * num_kt + kt;
      float* dst = dY_tiles.data() + static_cast<size_t>(u) * static_cast<size_t>(M) * 16u;
      for (int m = 0; m < M; ++m) {
        const float* xm = h_X46_deq.data() + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(kt) * 64u;
        for (int dr = 0; dr < 16; ++dr) {
          const int n = rt * 16 + dr;
          const float* w0r = h_W0_deq.data() + static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(kt) * 64u;
          const float* w1r = h_W1_deq.data() + static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(kt) * 64u;
          float acc = 0.0f;
          for (int dk = 0; dk < 64; ++dk) acc += xm[dk] * (w1r[dk] - w0r[dk]);
          dst[static_cast<size_t>(m) * 16u + static_cast<size_t>(dr)] = acc;
        }
      }
    }
  }
  std::vector<float> Y_cur = h_Y_46_cpu;
  double b1p = 1.0, b2p = 1.0;
  for (int step = 0; step < 80; ++step) {
    for (int u = 0; u < num_tiles; ++u) {
      const uint8_t new_m = (theta[static_cast<size_t>(u)] > 0.0f) ? 1u : 0u;
      if (new_m != flip_map[static_cast<size_t>(u)]) {
        const float sgn = new_m ? 1.0f : -1.0f;
        const int rt = u / num_kt;
        const float* dy = dY_tiles.data() + static_cast<size_t>(u) * static_cast<size_t>(M) * 16u;
        for (int m = 0; m < M; ++m) {
          for (int dr = 0; dr < 16; ++dr) {
            Y_cur[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(rt * 16 + dr)] +=
                sgn * dy[static_cast<size_t>(m) * 16u + static_cast<size_t>(dr)];
          }
        }
        flip_map[static_cast<size_t>(u)] = new_m;
      }
    }
    b1p *= 0.9;
    b2p *= 0.999;
    const double bc1 = 1.0 - b1p, bc2 = 1.0 - b2p;
    const double inv_mn = 2.0 / static_cast<double>(M * N);
    for (int u = 0; u < num_tiles; ++u) {
      const int rt = u / num_kt;
      const float* dy = dY_tiles.data() + static_cast<size_t>(u) * static_cast<size_t>(M) * 16u;
      double g = 0.0;
      for (int m = 0; m < M; ++m) {
        for (int dr = 0; dr < 16; ++dr) {
          const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(rt * 16 + dr);
          g += static_cast<double>(Y_cur[idx] - h_Y_fp32[idx]) * inv_mn *
               static_cast<double>(dy[static_cast<size_t>(m) * 16u + static_cast<size_t>(dr)]);
        }
      }
      adam_m[static_cast<size_t>(u)] = 0.9 * adam_m[static_cast<size_t>(u)] + 0.1 * g;
      adam_v[static_cast<size_t>(u)] = 0.999 * adam_v[static_cast<size_t>(u)] + 0.001 * g * g;
      theta[static_cast<size_t>(u)] -= static_cast<float>(
          0.02 * (adam_m[static_cast<size_t>(u)] / bc1) / (std::sqrt(adam_v[static_cast<size_t>(u)] / bc2) + 1e-12));
    }
  }
  int fq_flipped = 0;
  HostNVFP4 h_W_fq = h_W0_46;
  for (int rt = 0; rt < num_rt; ++rt) {
    for (int kt = 0; kt < num_kt; ++kt) {
      const int u = rt * num_kt + kt;
      flip_map[static_cast<size_t>(u)] = (theta[static_cast<size_t>(u)] > 0.0f) ? 1u : 0u;
      if (flip_map[static_cast<size_t>(u)]) {
        ++fq_flipped;
        for (int dr = 0; dr < 16; ++dr) {
          const int n = rt * 16 + dr;
          for (int bo = 0; bo < 4; ++bo) {
            const int b = kt * 4 + bo;
            h_W_fq.scales[static_cast<size_t>(n) * static_cast<size_t>(K / 16) + static_cast<size_t>(b)] =
                h_W1_e0.scales[static_cast<size_t>(n) * static_cast<size_t>(K / 16) + static_cast<size_t>(b)] | 0x80u;
            std::memcpy(h_W_fq.codes.data() + static_cast<size_t>(n) * static_cast<size_t>(K / 2) + static_cast<size_t>(b) * 8u,
                        h_W1_e0.codes.data() + static_cast<size_t>(n) * static_cast<size_t>(K / 2) + static_cast<size_t>(b) * 8u, 8);
          }
        }
      }
    }
  }
  const std::vector<float> h_Wfq_deq = host_dequantize(h_W_fq);
  const std::vector<float> h_Y_fq_cpu = host_gemm_nt(h_X46_deq.data(), h_Wfq_deq.data(), M, N, K);

  // 3. SpliceGEMM top-64 variance channel selection
  std::vector<double> ch_var(static_cast<size_t>(K), 0.0);
  for (int k = 0; k < K; ++k) {
    double s1 = 0, s2 = 0;
    for (int m = 0; m < M; ++m) {
      const double v = h_X[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)];
      s1 += v;
      s2 += v * v;
    }
    const double mu = s1 / static_cast<double>(M);
    ch_var[static_cast<size_t>(k)] = s2 / static_cast<double>(M) - mu * mu;
  }
  std::vector<int> ord(static_cast<size_t>(K));
  std::iota(ord.begin(), ord.end(), 0);
  std::partial_sort(ord.begin(), ord.begin() + S, ord.end(),
                    [&](int a, int b) { return ch_var[static_cast<size_t>(a)] > ch_var[static_cast<size_t>(b)]; });
  std::vector<int> hot(ord.begin(), ord.begin() + S);
  std::sort(hot.begin(), hot.end());

  std::vector<float> h_X_bulk(h_X), h_W_bulk(h_W);
  for (int m = 0; m < M; ++m)
    for (int j : hot) h_X_bulk[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(j)] = 0.0f;
  for (int n = 0; n < N; ++n)
    for (int j : hot) h_W_bulk[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(j)] = 0.0f;

  const HostNVFP4 h_Xbulk_q = host_quantize_nvfp4(h_X_bulk.data(), M, K, 0);
  const HostNVFP4 h_Wbulk_q = host_quantize_nvfp4(h_W_bulk.data(), N, K, 0);
  const float alpha_fs = h_Xbulk_q.alpha * h_Wbulk_q.alpha;

  std::vector<__nv_bfloat16> h_X_hot(static_cast<size_t>(M) * static_cast<size_t>(S));
  std::vector<__nv_bfloat16> h_W_hot(static_cast<size_t>(N) * static_cast<size_t>(S));
  for (int m = 0; m < M; ++m)
    for (int i = 0; i < S; ++i)
      h_X_hot[static_cast<size_t>(m) * static_cast<size_t>(S) + static_cast<size_t>(i)] =
          __float2bfloat16(h_X[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(hot[static_cast<size_t>(i)])]);
  for (int n = 0; n < N; ++n)
    for (int i = 0; i < S; ++i)
      h_W_hot[static_cast<size_t>(n) * static_cast<size_t>(S) + static_cast<size_t>(i)] =
          __float2bfloat16(h_W[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(hot[static_cast<size_t>(i)])]);

  const std::vector<float> h_Xb_deq = host_dequantize(h_Xbulk_q);
  const std::vector<float> h_Wb_deq = host_dequantize(h_Wbulk_q);
  std::vector<float> h_Y_fs_cpu = host_gemm_nt(h_Xb_deq.data(), h_Wb_deq.data(), M, N, K);
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      float corr = 0.0f;
      for (int i = 0; i < S; ++i) {
        corr += __bfloat162float(h_X_hot[static_cast<size_t>(m) * static_cast<size_t>(S) + static_cast<size_t>(i)]) *
                __bfloat162float(h_W_hot[static_cast<size_t>(n) * static_cast<size_t>(S) + static_cast<size_t>(i)]);
      }
      h_Y_fs_cpu[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] += corr;
    }
  }

  float *d_X = nullptr, *d_Y = nullptr, *d_X46_alphas = nullptr;
  uint8_t *d_Xb_c = nullptr, *d_Xb_s = nullptr, *d_Xr_c = nullptr, *d_Xr_s = nullptr;
  uint8_t *d_W_c = nullptr, *d_W_s = nullptr, *d_W_ggml = nullptr, *d_scratch = nullptr;
  uint8_t *d_X46_c = nullptr, *d_X46_s = nullptr, *d_Wfq_c = nullptr, *d_Wfq_s = nullptr;
  uint8_t *d_Xfs_c = nullptr, *d_Xfs_s = nullptr, *d_Wfs_c = nullptr, *d_Wfs_s = nullptr;
  __nv_bfloat16 *d_X_hot = nullptr, *d_W_hot = nullptr;

  const size_t x_fp32_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
  const size_t y_fp32_bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
  const size_t x_c_bytes = h_Xq.codes.size();
  const size_t x_s_bytes = h_Xq.scales.size();
  const size_t w_c_bytes = h_Wq.codes.size();
  const size_t w_s_bytes = h_Wq.scales.size();
  const size_t scratch_bytes = ncuda::resserve_ggml_scratch_bytes(M, K);
  const size_t xh_bytes = h_X_hot.size() * sizeof(__nv_bfloat16);
  const size_t wh_bytes = h_W_hot.size() * sizeof(__nv_bfloat16);

  CUDA_CHECK(cudaMalloc(&d_X, x_fp32_bytes));
  CUDA_CHECK(cudaMalloc(&d_Y, y_fp32_bytes));
  CUDA_CHECK(cudaMalloc(&d_X46_alphas, static_cast<size_t>(M) * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Xb_c, x_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_Xb_s, x_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_Xr_c, x_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_Xr_s, x_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_W_c, w_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_W_s, w_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_W_ggml, h_W_ggml.size()));
  CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
  CUDA_CHECK(cudaMalloc(&d_X46_c, x_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_X46_s, x_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_Wfq_c, w_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_Wfq_s, w_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_Xfs_c, x_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_Xfs_s, x_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_Wfs_c, w_c_bytes));
  CUDA_CHECK(cudaMalloc(&d_Wfs_s, w_s_bytes));
  CUDA_CHECK(cudaMalloc(&d_X_hot, xh_bytes));
  CUDA_CHECK(cudaMalloc(&d_W_hot, wh_bytes));

  CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), x_fp32_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W_c, h_Wq.codes.data(), w_c_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W_s, h_Wq.scales.data(), w_s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W_ggml, h_W_ggml.data(), h_W_ggml.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_X46_c, h_X_46.codes.data(), x_c_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_X46_s, h_X_46.scales.data(), x_s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_X46_alphas, h_X_46.row_alphas.data(), static_cast<size_t>(M) * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wfq_c, h_W_fq.codes.data(), w_c_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wfq_s, h_W_fq.scales.data(), w_s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Xfs_c, h_Xbulk_q.codes.data(), x_c_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Xfs_s, h_Xbulk_q.scales.data(), x_s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wfs_c, h_Wbulk_q.codes.data(), w_c_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_Wfs_s, h_Wbulk_q.scales.data(), w_s_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_X_hot, h_X_hot.data(), xh_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_W_hot, h_W_hot.data(), wh_bytes, cudaMemcpyHostToDevice));

  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  std::vector<float> h_Y_gpu(static_cast<size_t>(M) * static_cast<size_t>(N));

  auto time_kernel = [&](auto&& fn) -> float {
    for (int i = 0; i < kWarmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < kIters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return (ms * 1000.0f) / static_cast<float>(kIters);
  };

  const float us_quant = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_resserve_quantize(d_X, d_Xb_c, d_Xb_s, d_Xr_c, d_Xr_s, M, K, h_Xq.alpha));
  });
  const float us_plain = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_plain_nvfp4_gemv(d_Xb_c, d_Xb_s, d_W_c, d_W_s, d_Y, M, N, K, h_Xq.alpha * h_Wq.alpha));
  });
  CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y, y_fp32_bytes, cudaMemcpyDeviceToHost));
  const Metrics parity_plain = eval_metrics(h_Y_plain_cpu, h_Y_gpu);
  const Metrics acc_plain = eval_metrics(h_Y_fp32, h_Y_gpu);

  const float us_resserve = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_resserve_compensated_gemv(
        d_Xb_c, d_Xb_s, d_Xr_c, d_Xr_s, d_W_c, d_W_s, d_Y, M, N, K, h_Xq.alpha * h_Wq.alpha));
  });
  CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y, y_fp32_bytes, cudaMemcpyDeviceToHost));
  const Metrics parity_resserve = eval_metrics(h_Y_resserve_cpu, h_Y_gpu);
  const Metrics acc_resserve = eval_metrics(h_Y_fp32, h_Y_gpu);

  const float us_ggml_res = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_resserve_ggml_nvfp4_gemv(
        d_X, d_W_ggml, ggml_row_bytes, h_Wq.alpha, d_Y, d_scratch, scratch_bytes, M, N, K, 1.0f));
  });
  CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y, y_fp32_bytes, cudaMemcpyDeviceToHost));
  const Metrics parity_ggml = eval_metrics(h_Y_ggml_cpu, h_Y_gpu);
  const Metrics acc_ggml = eval_metrics(h_Y_fp32, h_Y_gpu);

  const float us_flipquant = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_flipquant_mixfp4_gemm(
        d_X46_c, d_X46_s, d_X46_alphas, d_Wfq_c, d_Wfq_s, d_Y, M, N, K, h_W_fq.alpha));
  });
  CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y, y_fp32_bytes, cudaMemcpyDeviceToHost));
  const Metrics parity_fq = eval_metrics(h_Y_fq_cpu, h_Y_gpu);
  const Metrics acc_fq = eval_metrics(h_Y_fp32, h_Y_gpu);
  const Metrics acc_46 = eval_metrics(h_Y_fp32, h_Y_46_cpu);

  const float us_splice = time_kernel([&]() {
    CUDA_CHECK(ncuda::launch_splice_gemm(
        d_Xfs_c, d_Xfs_s, d_Wfs_c, d_Wfs_s, d_X_hot, d_W_hot, d_Y, M, N, K, S, alpha_fs));
  });
  CUDA_CHECK(cudaMemcpy(h_Y_gpu.data(), d_Y, y_fp32_bytes, cudaMemcpyDeviceToHost));
  const Metrics parity_fs = eval_metrics(h_Y_fs_cpu, h_Y_gpu);
  const Metrics acc_fs = eval_metrics(h_Y_fp32, h_Y_gpu);

  std::printf("Plain NVFP4      | NMSE=%.6f | CPU parity=%.2e | M=16 %.1f us\n", acc_plain.nmse, parity_plain.max_abs, us_plain);
  std::printf("ResServe planar  | NMSE=%.6f | CPU parity=%.2e | M=16 %.1f us (+quant %.1f us)\n",
              acc_resserve.nmse, parity_resserve.max_abs, us_resserve, us_quant);
  std::printf("ResServe GGML    | NMSE=%.6f | CPU parity=%.2e | M=16 %.1f us (fused)\n",
              acc_ggml.nmse, parity_ggml.max_abs, us_ggml_res);
  std::printf("FlipQuant 16x64  | NMSE=%.6f | CPU parity=%.2e | M=16 %.1f us (E0M3=%d/%d)\n",
              acc_fq.nmse, parity_fq.max_abs, us_flipquant, fq_flipped, num_tiles);
  std::printf("SpliceGEMM S=64  | NMSE=%.6f | CPU parity=%.2e | M=16 %.1f us\n",
              acc_fs.nmse, parity_fs.max_abs, us_splice);

  const bool parity_ok = (parity_plain.max_abs < 1e-3) && (parity_resserve.max_abs < 1e-3) &&
                         (parity_ggml.max_abs < 1e-3) && (parity_fq.max_abs < 1e-3) &&
                         (parity_fs.max_abs < 1e-3);
  const bool quality_ok = (acc_resserve.nmse < acc_plain.nmse) &&
                          (acc_ggml.nmse < acc_plain.nmse) &&
                          (acc_fq.nmse < acc_46.nmse) &&
                          (acc_fs.nmse < acc_plain.nmse * 0.25);

  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  CUDA_CHECK(cudaFree(d_X));
  CUDA_CHECK(cudaFree(d_Y));
  CUDA_CHECK(cudaFree(d_X46_alphas));
  CUDA_CHECK(cudaFree(d_Xb_c));
  CUDA_CHECK(cudaFree(d_Xb_s));
  CUDA_CHECK(cudaFree(d_Xr_c));
  CUDA_CHECK(cudaFree(d_Xr_s));
  CUDA_CHECK(cudaFree(d_W_c));
  CUDA_CHECK(cudaFree(d_W_s));
  CUDA_CHECK(cudaFree(d_W_ggml));
  CUDA_CHECK(cudaFree(d_scratch));
  CUDA_CHECK(cudaFree(d_X46_c));
  CUDA_CHECK(cudaFree(d_X46_s));
  CUDA_CHECK(cudaFree(d_Wfq_c));
  CUDA_CHECK(cudaFree(d_Wfq_s));
  CUDA_CHECK(cudaFree(d_Xfs_c));
  CUDA_CHECK(cudaFree(d_Xfs_s));
  CUDA_CHECK(cudaFree(d_Wfs_c));
  CUDA_CHECK(cudaFree(d_Wfs_s));
  CUDA_CHECK(cudaFree(d_X_hot));
  CUDA_CHECK(cudaFree(d_W_hot));

  if (!parity_ok || !quality_ok) {
    std::fprintf(stderr, "[FAIL] parity_ok=%d quality_ok=%d\n", parity_ok, quality_ok);
    return 1;
  }

  // Edge-case regression suite: non-multiple N/M/K, NaN->0, tiny/zero bulk alpha
  {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    if (ncuda::hd_float_to_e2m1(qnan) != 0u || ncuda::hd_float_to_e0m3(qnan) != 0u) {
      std::fprintf(stderr, "[FAIL] NaN must quantize to 0\n");
      return 1;
    }

    for (int Ke : {192, 80}) {
      const int Me = 13, Ne = 1017;
      std::vector<float> Xe(static_cast<size_t>(Me) * static_cast<size_t>(Ke));
      std::vector<float> We(static_cast<size_t>(Ne) * static_cast<size_t>(Ke));
      for (auto& v : Xe) v = norm(rng);
      for (auto& v : We) v = unif(rng) * 0.5f;
      for (int m = 0; m < Me; ++m) Xe[static_cast<size_t>(m) * static_cast<size_t>(Ke) + static_cast<size_t>(Ke - 1)] = 4.0f;
      for (int n = 0; n < Ne; ++n) We[static_cast<size_t>(n) * static_cast<size_t>(Ke) + static_cast<size_t>(Ke - 1)] = (n & 1) ? 2.0f : -2.0f;

      const HostNVFP4 Xe_q = host_quantize_nvfp4(Xe.data(), Me, Ke, 1, true, 0.0f, true);
      HostNVFP4 We_0 = host_quantize_nvfp4(We.data(), Ne, Ke, 1, false, 0.0f, true);
      const HostNVFP4 We_1 = host_quantize_nvfp4(We.data(), Ne, Ke, 2, false, We_0.alpha, true);
      const int e_blks = We_0.padded_cols / 16;
      const int e_kt = (e_blks + 3) / 4;
      for (int n = 0; n < Ne; ++n) {
        const int rt = n / 16;
        for (int kt = 0; kt < e_kt; ++kt) {
          if (((rt + kt) & 1) == 1) {
            for (int bo = 0; bo < 4; ++bo) {
              const int b = kt * 4 + bo;
              if (b >= e_blks) break;
              We_0.scales[static_cast<size_t>(n) * static_cast<size_t>(e_blks) + static_cast<size_t>(b)] =
                  We_1.scales[static_cast<size_t>(n) * static_cast<size_t>(e_blks) + static_cast<size_t>(b)] | 0x80u;
              std::memcpy(We_0.codes.data() + static_cast<size_t>(n) * static_cast<size_t>(We_0.padded_cols / 2) + static_cast<size_t>(b) * 8u,
                          We_1.codes.data() + static_cast<size_t>(n) * static_cast<size_t>(We_0.padded_cols / 2) + static_cast<size_t>(b) * 8u, 8);
            }
          }
        }
      }
      const std::vector<float> Ye_cpu = host_gemm_nt(host_dequantize(Xe_q).data(), host_dequantize(We_0).data(), Me, Ne, Ke);

      uint8_t *de_xc = nullptr, *de_xs = nullptr, *de_wc = nullptr, *de_ws = nullptr;
      float *de_xa = nullptr, *de_y = nullptr;
      CUDA_CHECK(cudaMalloc(&de_xc, Xe_q.codes.size()));
      CUDA_CHECK(cudaMalloc(&de_xs, Xe_q.scales.size()));
      CUDA_CHECK(cudaMalloc(&de_xa, static_cast<size_t>(Me) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&de_wc, We_0.codes.size()));
      CUDA_CHECK(cudaMalloc(&de_ws, We_0.scales.size()));
      CUDA_CHECK(cudaMalloc(&de_y, static_cast<size_t>(Me) * static_cast<size_t>(Ne) * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(de_xc, Xe_q.codes.data(), Xe_q.codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(de_xs, Xe_q.scales.data(), Xe_q.scales.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(de_xa, Xe_q.row_alphas.data(), static_cast<size_t>(Me) * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(de_wc, We_0.codes.data(), We_0.codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(de_ws, We_0.scales.data(), We_0.scales.size(), cudaMemcpyHostToDevice));

      if (Ke % 64 != 0) {
        const cudaError_t rej = ncuda::launch_flipquant_mixfp4_gemm(
            de_xc, de_xs, de_xa, de_wc, de_ws, de_y, Me, Ne, Ke, We_0.alpha, true);
        if (rej != cudaErrorInvalidValue) {
          std::fprintf(stderr, "[FAIL] strict_k64 failed to reject K=%d\n", Ke);
          return 1;
        }
      }
      CUDA_CHECK(ncuda::launch_flipquant_mixfp4_gemm(
          de_xc, de_xs, de_xa, de_wc, de_ws, de_y, Me, Ne, Ke, We_0.alpha, (Ke % 64 == 0)));
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> Ye_gpu(static_cast<size_t>(Me) * static_cast<size_t>(Ne));
      CUDA_CHECK(cudaMemcpy(Ye_gpu.data(), de_y, Ye_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const Metrics pe = eval_metrics(Ye_cpu, Ye_gpu);
      CUDA_CHECK(cudaFree(de_xc)); CUDA_CHECK(cudaFree(de_xs)); CUDA_CHECK(cudaFree(de_xa));
      CUDA_CHECK(cudaFree(de_wc)); CUDA_CHECK(cudaFree(de_ws)); CUDA_CHECK(cudaFree(de_y));
      if (pe.max_abs >= 1e-3) {
        std::fprintf(stderr, "[FAIL] FlipQuant M=%d N=%d K=%d parity=%.4e\n", Me, Ne, Ke, pe.max_abs);
        return 1;
      }
    }

    for (int Kr : {192, 24}) {
      const int Mr = 7, Nr = 37;
      std::vector<float> Xr(static_cast<size_t>(Mr) * static_cast<size_t>(Kr));
      std::vector<float> Wr(static_cast<size_t>(Nr) * static_cast<size_t>(Kr));
      for (auto& v : Xr) v = norm(rng) * 2.0f;
      for (auto& v : Wr) v = norm(rng) * 0.5f;
      for (int m = 0; m < Mr; ++m) Xr[static_cast<size_t>(m) * static_cast<size_t>(Kr) + static_cast<size_t>(Kr - 1)] = 3.0f;
      for (int n = 0; n < Nr; ++n) Wr[static_cast<size_t>(n) * static_cast<size_t>(Kr) + static_cast<size_t>(Kr - 1)] = 1.5f;
      Xr[3] = qnan;

      const HostNVFP4 Xrq = host_quantize_nvfp4(Xr.data(), Mr, Kr, 0);
      const HostNVFP4 Wrq = host_quantize_nvfp4(Wr.data(), Nr, Kr, 0);
      const std::vector<float> Xr_deq = host_dequantize(Xrq);
      const std::vector<float> Wr_deq = host_dequantize(Wrq);
      std::vector<float> Rr(static_cast<size_t>(Mr) * static_cast<size_t>(Kr), 0.0f);
      for (size_t i = 0; i < Rr.size(); ++i) Rr[i] = (ncuda::hd_isnan(Xr[i]) ? 0.0f : Xr[i]) - Xr_deq[i];
      const HostNVFP4 Rrq = host_quantize_nvfp4(Rr.data(), Mr, Kr, 0, false, Xrq.alpha);
      const std::vector<float> Rr_deq = host_dequantize(Rrq);
      std::vector<float> XRr_sum(Xr_deq.size());
      for (size_t i = 0; i < XRr_sum.size(); ++i) XRr_sum[i] = Xr_deq[i] + Rr_deq[i];
      const std::vector<float> Yr_cpu = host_gemm_nt(XRr_sum.data(), Wr_deq.data(), Mr, Nr, Kr);

      float *dr_x = nullptr, *dr_y = nullptr;
      uint8_t *dr_xbc = nullptr, *dr_xbs = nullptr, *dr_xrc = nullptr, *dr_xrs = nullptr;
      uint8_t *dr_wc = nullptr, *dr_ws = nullptr;
      CUDA_CHECK(cudaMalloc(&dr_x, Xr.size() * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dr_y, static_cast<size_t>(Mr) * static_cast<size_t>(Nr) * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&dr_xbc, Xrq.codes.size()));
      CUDA_CHECK(cudaMalloc(&dr_xbs, Xrq.scales.size()));
      CUDA_CHECK(cudaMalloc(&dr_xrc, Rrq.codes.size()));
      CUDA_CHECK(cudaMalloc(&dr_xrs, Rrq.scales.size()));
      CUDA_CHECK(cudaMalloc(&dr_wc, Wrq.codes.size()));
      CUDA_CHECK(cudaMalloc(&dr_ws, Wrq.scales.size()));
      CUDA_CHECK(cudaMemcpy(dr_x, Xr.data(), Xr.size() * sizeof(float), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dr_wc, Wrq.codes.data(), Wrq.codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(dr_ws, Wrq.scales.data(), Wrq.scales.size(), cudaMemcpyHostToDevice));

      if (Kr % 16 != 0) {
        if (ncuda::launch_resserve_quantize(dr_x, dr_xbc, dr_xbs, dr_xrc, dr_xrs, Mr, Kr, Xrq.alpha, true) !=
            cudaErrorInvalidValue) {
          std::fprintf(stderr, "[FAIL] strict_k16 failed to reject K=%d\n", Kr);
          return 1;
        }
      }
      CUDA_CHECK(ncuda::launch_resserve_quantize(
          dr_x, dr_xbc, dr_xbs, dr_xrc, dr_xrs, Mr, Kr, Xrq.alpha, (Kr % 16 == 0)));
      CUDA_CHECK(ncuda::launch_resserve_compensated_gemv(
          dr_xbc, dr_xbs, dr_xrc, dr_xrs, dr_wc, dr_ws, dr_y, Mr, Nr, Kr, Xrq.alpha * Wrq.alpha, (Kr % 16 == 0)));
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<uint8_t> got_xbc(Xrq.codes.size());
      CUDA_CHECK(cudaMemcpy(got_xbc.data(), dr_xbc, got_xbc.size(), cudaMemcpyDeviceToHost));
      if (((got_xbc[1] >> 4) & 0xFu) != 0u) {
        std::fprintf(stderr, "[FAIL] GPU quantized NaN to non-zero nibble\n");
        return 1;
      }
      std::vector<float> Yr_gpu(static_cast<size_t>(Mr) * static_cast<size_t>(Nr));
      CUDA_CHECK(cudaMemcpy(Yr_gpu.data(), dr_y, Yr_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      const Metrics pr = eval_metrics(Yr_cpu, Yr_gpu);
      CUDA_CHECK(cudaFree(dr_x)); CUDA_CHECK(cudaFree(dr_y));
      CUDA_CHECK(cudaFree(dr_xbc)); CUDA_CHECK(cudaFree(dr_xbs));
      CUDA_CHECK(cudaFree(dr_xrc)); CUDA_CHECK(cudaFree(dr_xrs));
      CUDA_CHECK(cudaFree(dr_wc)); CUDA_CHECK(cudaFree(dr_ws));
      if (pr.max_abs >= 1e-3) {
        std::fprintf(stderr, "[FAIL] ResServe K=%d parity=%.4e\n", Kr, pr.max_abs);
        return 1;
      }
    }

    for (float tiny_alpha : {1e-35f, 0.0f}) {
      const int Mf = 5, Nf = 19, Kf = 64, Sf = 4;
      std::vector<float> Xb(static_cast<size_t>(Mf) * static_cast<size_t>(Kf), 1e-18f);
      std::vector<float> Wb(static_cast<size_t>(Nf) * static_cast<size_t>(Kf), 1e-18f);
      const HostNVFP4 Xbq = host_quantize_nvfp4(Xb.data(), Mf, Kf, 0);
      const HostNVFP4 Wbq = host_quantize_nvfp4(Wb.data(), Nf, Kf, 0);
      std::vector<__nv_bfloat16> Xh(static_cast<size_t>(Mf) * static_cast<size_t>(Sf));
      std::vector<__nv_bfloat16> Wh(static_cast<size_t>(Nf) * static_cast<size_t>(Sf));
      for (int m = 0; m < Mf; ++m)
        for (int s = 0; s < Sf; ++s)
          Xh[static_cast<size_t>(m) * static_cast<size_t>(Sf) + static_cast<size_t>(s)] =
              __float2bfloat16(static_cast<float>(m + s + 1));
      for (int n = 0; n < Nf; ++n)
        for (int s = 0; s < Sf; ++s)
          Wh[static_cast<size_t>(n) * static_cast<size_t>(Sf) + static_cast<size_t>(s)] =
              __float2bfloat16(((n + s) % 2 == 0) ? 0.0f : 1.5f);

      uint8_t *df_xc = nullptr, *df_xs = nullptr, *df_wc = nullptr, *df_ws = nullptr;
      __nv_bfloat16 *df_xh = nullptr, *df_wh = nullptr;
      float *df_y = nullptr;
      CUDA_CHECK(cudaMalloc(&df_xc, Xbq.codes.size()));
      CUDA_CHECK(cudaMalloc(&df_xs, Xbq.scales.size()));
      CUDA_CHECK(cudaMalloc(&df_wc, Wbq.codes.size()));
      CUDA_CHECK(cudaMalloc(&df_ws, Wbq.scales.size()));
      CUDA_CHECK(cudaMalloc(&df_xh, Xh.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&df_wh, Wh.size() * sizeof(__nv_bfloat16)));
      CUDA_CHECK(cudaMalloc(&df_y, static_cast<size_t>(Mf) * static_cast<size_t>(Nf) * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(df_xc, Xbq.codes.data(), Xbq.codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(df_xs, Xbq.scales.data(), Xbq.scales.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(df_wc, Wbq.codes.data(), Wbq.codes.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(df_ws, Wbq.scales.data(), Wbq.scales.size(), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(df_xh, Xh.data(), Xh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(df_wh, Wh.data(), Wh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

      CUDA_CHECK(ncuda::launch_splice_gemm(
          df_xc, df_xs, df_wc, df_ws, df_xh, df_wh, df_y, Mf, Nf, Kf, Sf, tiny_alpha, true));
      CUDA_CHECK(cudaDeviceSynchronize());
      std::vector<float> Yf_gpu(static_cast<size_t>(Mf) * static_cast<size_t>(Nf));
      CUDA_CHECK(cudaMemcpy(Yf_gpu.data(), df_y, Yf_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double max_err = 0.0;
      for (int m = 0; m < Mf; ++m) {
        for (int n = 0; n < Nf; ++n) {
          const float got = Yf_gpu[static_cast<size_t>(m) * static_cast<size_t>(Nf) + static_cast<size_t>(n)];
          if (!ncuda::hd_isfinite(got)) {
            std::fprintf(stderr, "[FAIL] SpliceGEMM tiny alpha=%.1e non-finite output\n", tiny_alpha);
            return 1;
          }
          float ref = 0.0f;
          for (int s = 0; s < Sf; ++s) {
            ref += __bfloat162float(Xh[static_cast<size_t>(m) * static_cast<size_t>(Sf) + static_cast<size_t>(s)]) *
                   __bfloat162float(Wh[static_cast<size_t>(n) * static_cast<size_t>(Sf) + static_cast<size_t>(s)]);
          }
          max_err = std::max(max_err, std::fabs(static_cast<double>(got - ref)));
        }
      }
      CUDA_CHECK(cudaFree(df_xc)); CUDA_CHECK(cudaFree(df_xs));
      CUDA_CHECK(cudaFree(df_wc)); CUDA_CHECK(cudaFree(df_ws));
      CUDA_CHECK(cudaFree(df_xh)); CUDA_CHECK(cudaFree(df_wh));
      CUDA_CHECK(cudaFree(df_y));
      if (max_err >= 1e-4) {
        std::fprintf(stderr, "[FAIL] SpliceGEMM tiny alpha=%.1e max_err=%.4e\n", tiny_alpha, max_err);
        return 1;
      }
    }
  }

  std::printf("[PASS] All NVFP4 precision CUDA kernels + edge-case regressions PASSED.\n");
  return 0;
}
