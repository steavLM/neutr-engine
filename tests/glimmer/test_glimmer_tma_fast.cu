// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_tma_fast.cu — Blackwell sm_121a Byte-Floor Roofline &
//                            TMA / 48-SM Persistent-CTA / PDL Ablation Suite
//                            for Meta Muse Glimmer 1.5 (30B NVFP4)
//
// Strictly loads Layer 0 weights first (< 350 MiB), frees them before LM-Head
// (< 850 MiB peak VRAM << 1.5 GiB limit). Never touches :8085/:8086.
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

using namespace glimmer_tc;
using namespace glimmer_tma;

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
// Clean Read-Only L2 Flush + Live Spark GB10 Byte-Floor Roofline Kernels
// =============================================================================

// Read-only normal-cache scan of 48 MiB (> 2x 24 MiB L2) -> evicts all prior
// weight matrices from L2 WITHOUT injecting artificial dirty L2 writebacks!
__global__ __launch_bounds__(256)
void k_clean_l2_flush(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = buf[i];  // normal L2 cached read -> fills L2 with clean lines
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
    glimmer_tma::ptx::ld_ef_256b_v8(src + i * 2, a, b);
    acc ^= a.x ^ b.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

__global__ __launch_bounds__(256)
void k_roof_read_u4_ef(const uint4* __restrict__ src, size_t n_u4, uint32_t* __restrict__ sink) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = glimmer_tma::ptx::ld_ef_v4(src + i);
    acc ^= v.x ^ v.w;
  }
  if (acc == 0xdeadbeefu) sink[tid & 63] = acc;
}

__global__ __launch_bounds__(256)
void k_roof_copy_u4_ef(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < n_u4; i += stride) {
    const uint4 v = glimmer_tma::ptx::ld_ef_v4(src + i);
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst + i), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  }
}

template <int CHUNK_B, int STAGES>
__global__ __launch_bounds__(128)
void k_roof_tma1d_ef(const uint8_t* __restrict__ src, size_t n_chunks, uint32_t* __restrict__ sink) {
  __shared__ alignas(128) uint8_t smem[STAGES][CHUNK_B];
  __shared__ alignas(8) uint64_t mbar[STAGES];
  if (threadIdx.x == 0) {
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) glimmer_tma::ptx::mbarrier_init(&mbar[s], 1u);
  }
  __syncthreads();
  uint32_t par = 0u;

  const size_t start = (static_cast<size_t>(blockIdx.x) * n_chunks) / gridDim.x;
  const size_t end   = (static_cast<size_t>(blockIdx.x + 1) * n_chunks) / gridDim.x;
  const size_t cnt   = end - start;

  if (threadIdx.x == 0) {
    for (int s = 0; s < STAGES && static_cast<size_t>(s) < cnt; ++s) {
      glimmer_tma::ptx::mbarrier_expect_tx(&mbar[s], CHUNK_B);
      glimmer_tma::ptx::tma1d_ef(smem[s], src + (start + s) * CHUNK_B, CHUNK_B, &mbar[s]);
    }
  }
  uint32_t acc = 0u;
  for (size_t i = 0; i < cnt; ++i) {
    const int s = static_cast<int>(i % STAGES);
    glimmer_tma::ptx::mbarrier_wait_parity(&mbar[s], (par >> s) & 1u);
    par ^= (1u << s);
    acc ^= reinterpret_cast<const uint32_t*>(smem[s])[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0 && i + STAGES < cnt) {
      glimmer_tma::ptx::mbarrier_expect_tx(&mbar[s], CHUNK_B);
      glimmer_tma::ptx::tma1d_ef(smem[s], src + (start + i + STAGES) * CHUNK_B, CHUNK_B, &mbar[s]);
    }
  }
  if (acc == 0xdeadbeefu) sink[(blockIdx.x * 128 + threadIdx.x) & 63] = acc;
}

// =============================================================================
// Timing & Accuracy Helpers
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

struct ErrStats {
  double max_abs = 0.0;
  double rel_l2  = 0.0;
  double cos_sim = 0.0;
};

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

static void cpu_ref_fp32_dequant(
    const HostNvfp4Segment* segs, int32_t num_segs, int32_t K,
    const __nv_bfloat16* x_bf16, int32_t M,
    const std::vector<int32_t>& check_rows, std::vector<float>& out_ref) {
  const int32_t n_chk = static_cast<int32_t>(check_rows.size());
  out_ref.assign(static_cast<size_t>(M) * n_chk, 0.0f);
  const int32_t q_rb  = K >> 1;
  const int32_t sc_rb = K >> 4;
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
      const float bs = glimmer_tc::detail::host_fp8_e4m3_to_f32(sw[b]) * s2;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = qw[b * 8 + j];
        w_row[b * 16 + j * 2 + 0] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        w_row[b * 16 + j * 2 + 1] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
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


static void cpu_ref_fp32_dequant_w4a4(
    const HostNvfp4Segment* segs, int32_t num_segs, int32_t K,
    const Nvfp4ActMatrix& act_dev, int32_t M, cudaStream_t stream,
    const std::vector<int32_t>& check_rows, std::vector<float>& out_ref) {
  const int32_t n_chk = static_cast<int32_t>(check_rows.size());
  out_ref.assign(static_cast<size_t>(M) * n_chk, 0.0f);
  const int32_t q_rb  = K >> 1;
  const int32_t sc_rb = K >> 4;
  const int32_t qp_rb = act_dev.K_pad >> 1;
  const int32_t sp_rb = act_dev.K_pad >> 4;
  std::vector<uint8_t> hq(static_cast<size_t>(M) * qp_rb);
  std::vector<uint8_t> hs(static_cast<size_t>(M) * sp_rb);
  std::vector<float>   hs2(M);
  CHECK_CUDA(cudaMemcpyAsync(hq.data(),  act_dev.q,  hq.size(), stream ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(hs.data(),  act_dev.sc, hs.size(), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(hs2.data(), act_dev.s2, M * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  std::vector<float> xf(static_cast<size_t>(M) * K);
  for (int32_t m = 0; m < M; ++m) {
    const uint8_t* aq = hq.data() + static_cast<size_t>(m) * qp_rb;
    const uint8_t* as = hs.data() + static_cast<size_t>(m) * sp_rb;
    for (int32_t b = 0; b < sc_rb; ++b) {
      const float bs = glimmer_tc::detail::host_fp8_e4m3_to_f32(as[b]) * hs2[m];
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = aq[b * 8 + j];
        xf[static_cast<size_t>(m) * K + b * 16 + j * 2 + 0] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        xf[static_cast<size_t>(m) * K + b * 16 + j * 2 + 1] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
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
      const float bs = glimmer_tc::detail::host_fp8_e4m3_to_f32(sw[b]) * s2;
      for (int32_t j = 0; j < 8; ++j) {
        const uint8_t byte = qw[b * 8 + j];
        w_row[b * 16 + j * 2 + 0] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte & 0x0Fu) * bs;
        w_row[b * 16 + j * 2 + 1] = glimmer_tc::detail::host_fp4_e2m1_to_f32(byte >> 4) * bs;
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

static std::vector<int32_t> make_sample_rows(int32_t N, int32_t count = 64) {
  std::vector<int32_t> rows;
  const int32_t step = std::max<int32_t>(1, N / count);
  for (int32_t r = 0; r < N && static_cast<int32_t>(rows.size()) < count; r += step) rows.push_back(r);
  if (rows.back() != N - 1) rows.push_back(N - 1);
  return rows;
}

static void extract_rows(const float* y, int32_t M, int32_t N,
                         const std::vector<int32_t>& rows, std::vector<float>& out) {
  const int32_t nc = static_cast<int32_t>(rows.size());
  out.resize(static_cast<size_t>(M) * nc);
  for (int32_t m = 0; m < M; ++m)
    for (int32_t ci = 0; ci < nc; ++ci)
      out[static_cast<size_t>(m) * nc + ci] = y[static_cast<size_t>(m) * N + rows[ci]];
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const std::string model_dir = (argc > 1)
      ? argv[1]
      : "./models/Muse-Glimmer-1.5-30B-NVFP4";

  cudaDeviceProp prop{};
  CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
  printf("=== Muse Glimmer 1.5 Blackwell sm_121a Byte-Floor & TMA/Persistent-CTA Ablation ===\n");
  printf("Device: %s (cc %d.%d, %d SMs, L2=%.1f MiB)\n\n",
         prop.name, prop.major, prop.minor, prop.multiProcessorCount,
         static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

  cudaStream_t stream = nullptr;
  CHECK_CUDA(cudaStreamCreate(&stream));

  // 48 MiB clean-read L2 flush buffer
  const size_t flush_bytes = 48ull * 1024 * 1024;
  uint4* d_flush = nullptr;
  uint32_t* d_sink = nullptr;
  CHECK_CUDA(cudaMalloc(&d_flush, flush_bytes));
  CHECK_CUDA(cudaMalloc(&d_sink, 1024));
  CHECK_CUDA(cudaMemset(d_flush, 0x11, flush_bytes));
  const size_t flush_u4 = flush_bytes / 16;

  // ===========================================================================
  // 1. Measure Spark GB10 Live Uncontended LPDDR5X Byte Floor (240 MiB)
  // ===========================================================================
  double byte_floor_gbs = 240.0;
  {
    const size_t roof_bytes = 240ull * 1024 * 1024;
    uint8_t *d_a = nullptr, *d_b = nullptr;
    CHECK_CUDA(cudaMalloc(&d_a, roof_bytes));
    CHECK_CUDA(cudaMalloc(&d_b, roof_bytes / 2));
    CHECK_CUDA(cudaMemset(d_a, 0x5A, roof_bytes));
    CHECK_CUDA(cudaMemset(d_b, 0x00, roof_bytes / 2));
    CHECK_CUDA(cudaDeviceSynchronize());

    printf("=== 1. Live Spark GB10 LPDDR5X Byte Floor (240 MiB, clean-L2-flushed, 25 trials) ===\n");
    auto r_copy = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 25, [&]() {
      k_roof_copy_u4_ef<<<96, 256, 0, stream>>>(
          reinterpret_cast<const uint4*>(d_a), reinterpret_cast<uint4*>(d_b), (roof_bytes / 2) / 16);
    });
    auto r_u4 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 25, [&]() {
      k_roof_read_u4_ef<<<48, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_a), roof_bytes / 16, d_sink);
    });
    auto r_v8 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 25, [&]() {
      k_roof_read_v8_ef<<<48, 256, 0, stream>>>(reinterpret_cast<const uint4*>(d_a), roof_bytes / 32, d_sink);
    });
    auto r_tma = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 25, [&]() {
      k_roof_tma1d_ef<8192, 3><<<48, 128, 0, stream>>>(d_a, roof_bytes / 8192, d_sink);
    });
    double gb_copy = static_cast<double>(roof_bytes) / (r_copy.min_ms * 1e6);
    double gb_u4   = static_cast<double>(roof_bytes) / (r_u4.min_ms * 1e6);
    double gb_v8   = static_cast<double>(roof_bytes) / (r_v8.min_ms * 1e6);
    double gb_tma  = static_cast<double>(roof_bytes) / (r_tma.min_ms * 1e6);
    byte_floor_gbs = std::max({gb_u4, gb_v8, gb_tma});
    printf("  COPY u4+EF  (2x120MiB, 96x256) | min=%.3fms (%6.2f GB/s) | med=%.3fms (%6.2f GB/s)\n",
           r_copy.min_ms, gb_copy, r_copy.med_ms, roof_bytes / (r_copy.med_ms * 1e6));
    printf("  READ u4+EF  (240MiB,   48x256) | min=%.3fms (%6.2f GB/s) | med=%.3fms (%6.2f GB/s)\n",
           r_u4.min_ms, gb_u4, r_u4.med_ms, roof_bytes / (r_u4.med_ms * 1e6));
    printf("  READ v8+EF  (240MiB,   48x256) | min=%.3fms (%6.2f GB/s) | med=%.3fms (%6.2f GB/s)\n",
           r_v8.min_ms, gb_v8, r_v8.med_ms, roof_bytes / (r_v8.med_ms * 1e6));
    printf("  READ TMA+EF (240MiB,   48x128) | min=%.3fms (%6.2f GB/s) | med=%.3fms (%6.2f GB/s)\n",
           r_tma.min_ms, gb_tma, r_tma.med_ms, roof_bytes / (r_tma.med_ms * 1e6));
    printf("  ==> Empirical Uncontended Read Byte Floor: %.2f GB/s\n\n", byte_floor_gbs);

    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_b));
  }

  // ===========================================================================
  // 2. Load Real Layer 0 NVFP4 Weights (< 350 MiB VRAM total)
  // ===========================================================================
  glimmer::SafetensorsStore st;
  if (!st.open(model_dir, /*use_odirect=*/false)) {
    fprintf(stderr, "FATAL: cannot open %s\n", model_dir.c_str());
    return 1;
  }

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

  Nvfp4Matrix W_qkvg{}, W_o{}, W_gu{}, W_dn{};
  CHECK_CUDA(repack_qkv_gate_slab(sq, sk, sv, sg, Kq, true, &W_qkvg, stream));
  CHECK_CUDA(repack_single_nvfp4(so.weight, so.weight_scale, so.rows, Ko, so.scale_2, 0.0f, true, false, &W_o, stream));
  CHECK_CUDA(repack_gate_up_slab(smg, smu, Kmg, true, &W_gu, stream));
  CHECK_CUDA(repack_single_nvfp4(smd.weight, smd.weight_scale, smd.rows, Kmd, smd.scale_2, smd.input_scale, true, true, &W_dn, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));

  const double wb_qkvg = static_cast<double>(W_qkvg.total_bytes());
  const double wb_o    = static_cast<double>(W_o.total_bytes());
  const double wb_gu   = static_cast<double>(W_gu.total_bytes());
  const double wb_dn   = static_cast<double>(W_dn.total_bytes());
  const double wb_tot  = wb_qkvg + wb_o + wb_gu + wb_dn;
  printf("Layer 0 Planar-P6 Total: %.2f MB (%.2f MiB) | QKVGate=%.2f O=%.2f GateUp=%.2f Down=%.2f MB\n\n",
         wb_tot / 1e6, wb_tot / (1024.0 * 1024.0),
         wb_qkvg / 1e6, wb_o / 1e6, wb_gu / 1e6, wb_dn / 1e6);

  constexpr int32_t kMaxM = 80;
  std::vector<__nv_bfloat16> h_x_H, h_x_O, h_x_I;
  fill_bf16(h_x_H, kMaxM * 6656,  11111u, 1.0f);
  fill_bf16(h_x_O, kMaxM * 4096,  22222u, 1.0f);
  fill_bf16(h_x_I, kMaxM * 19968, 33333u, 1.5f);

  __nv_bfloat16 *d_x_H = nullptr, *d_x_O = nullptr, *d_x_I = nullptr;
  __half *d_pre_f16_H = nullptr, *d_pre_f16_O = nullptr;
  __nv_bfloat16 *d_y_bf = nullptr, *d_y_bf2 = nullptr;
  float *d_y_ref = nullptr, *d_y_got = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x_H,       h_x_H.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_O,       h_x_O.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_x_I,       h_x_I.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_pre_f16_H, h_x_H.size() * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_pre_f16_O, h_x_O.size() * sizeof(__half)));
  CHECK_CUDA(cudaMalloc(&d_y_bf,  kMaxM * 39936 * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_y_bf2, kMaxM * 39936 * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMalloc(&d_y_ref, kMaxM * 39936 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_y_got, kMaxM * 39936 * sizeof(float)));
  CHECK_CUDA(cudaMemcpy(d_x_H, h_x_H.data(), h_x_H.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_O, h_x_O.data(), h_x_O.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  CHECK_CUDA(cudaMemcpy(d_x_I, h_x_I.data(), h_x_I.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  // Pre-convert FP16 buffers for pre_x_f16 fused-skip verification & benchmarking
  {
    const int64_t nH = (static_cast<int64_t>(kMaxM) * 6656) >> 3;
    const int64_t nO = (static_cast<int64_t>(kMaxM) * 4096) >> 3;
    glimmer_tma::detail::k_bf16_to_f16_clamped<<<static_cast<uint32_t>((nH + 255) / 256), 256, 0, stream>>>(d_x_H, d_pre_f16_H, nH);
    glimmer_tma::detail::k_bf16_to_f16_clamped<<<static_cast<uint32_t>((nO + 255) / 256), 256, 0, stream>>>(d_x_O, d_pre_f16_O, nO);
    CHECK_CUDA(cudaStreamSynchronize(stream));
  }

  Nvfp4ActMatrix act_H{}, act_O{}, act_I{}, act_I_ref{};
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 6656,  &act_H));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 4096,  &act_O));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 19968, &act_I));
  CHECK_CUDA(alloc_nvfp4_act(kMaxM, 19968, &act_I_ref));

  W4A16Workspace f16_ws{};
  CHECK_CUDA(alloc_w4a16_workspace(kMaxM, 19968, &f16_ws));

  // ===========================================================================
  // 3. Accuracy Verification vs FP32 CPU Dequant & Exact glimmer_tc:: Reference
  // ===========================================================================
  printf("=== 2. Accuracy Verification (Real Layer 0 Weights, M=1 & M=16) ===\n");
  int failures = 0;

  HostNvfp4Segment qkvg_segs[4] = {sq, sk, sv, sg};
  HostNvfp4Segment gu_segs[2]   = {smg, smu};

  auto check_shape = [&](const char* name, const Nvfp4Matrix& W,
                         const HostNvfp4Segment* segs, int nsegs,
                         const std::vector<__nv_bfloat16>& h_x,
                         const __nv_bfloat16* d_x, const __half* d_pre_f16, Nvfp4ActMatrix act) {
    const auto rows = make_sample_rows(W.N, 64);
    for (int M : {1, 16, 32, 64}) {
      quantize_bf16_to_nvfp4(d_x, M, W.K, 0.0f, act, stream);
      std::vector<float> fp32_ref_sub, dq_ref_sub, tc_ref(static_cast<size_t>(M) * W.N), got(static_cast<size_t>(M) * W.N), sub;
      cpu_ref_fp32_dequant(segs, nsegs, W.K, h_x.data(), M, rows, fp32_ref_sub);
      cpu_ref_fp32_dequant_w4a4(segs, nsegs, W.K, act, M, stream, rows, dq_ref_sub);

      // Baseline W4A4 reference
      CHECK_CUDA(cudaMemsetAsync(d_y_ref, 0, tc_ref.size() * sizeof(float), stream));
      glimmer_tc::gemm_nvfp4_w4a4(W, act, M, nullptr, d_y_ref, stream);
      CHECK_CUDA(cudaMemcpyAsync(tc_ref.data(), d_y_ref, tc_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      const GemmVariant vars[3] = {GemmVariant::VAR_A_V4, GemmVariant::VAR_A_V8, GemmVariant::VAR_B_TMA};
      const char* vnames[3]     = {"VarA-v4 ", "VarA-v8 ", "VarB-TMA"};
      const int v_start = (M > 16) ? 2 : 0;  // M=32/64 focus on VarB-TMA
      for (int vi = v_start; vi < 3; ++vi) {
        CHECK_CUDA(cudaMemsetAsync(d_y_got, 0, got.size() * sizeof(float), stream));
        gemm_nvfp4_w4a4_variant<true>(W, act, M, vars[vi], nullptr, d_y_got, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        ErrStats e_tc = compare_vec(tc_ref.data(), got.data(), got.size());
        extract_rows(got.data(), M, W.N, rows, sub);
        ErrStats e_fp = compare_vec(fp32_ref_sub.data(), sub.data(), sub.size());
        ErrStats e_dq = compare_vec(dq_ref_sub.data(), sub.data(), sub.size());
        bool ok = (e_tc.cos_sim >= 0.999999 && e_tc.rel_l2 < 1e-5 && e_dq.cos_sim > 0.99999);
        if (!ok) failures++;
        printf("  %-8s M=%2d %s | vs-TC: relL2=%.2e cos=%.7f | vs-FP32dq: cos=%.7f (vs-BF16=%.5f) [%s]\n",
               name, M, vnames[vi], e_tc.rel_l2, e_tc.cos_sim, e_dq.cos_sim, e_fp.cos_sim, ok ? "PASS" : "FAIL");
      }

      if (W.K <= 6656) {
        CHECK_CUDA(cudaMemsetAsync(d_y_got, 0, got.size() * sizeof(float), stream));
        gemm_nvfp4_w4a16_tma<true>(W, d_x, M, &f16_ws, nullptr, d_y_got, stream);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        extract_rows(got.data(), M, W.N, rows, sub);
        ErrStats e_fp = compare_vec(fp32_ref_sub.data(), sub.data(), sub.size());
        bool ok = (e_fp.cos_sim >= 0.99999 && e_fp.rel_l2 < 1e-4);
        if (!ok) failures++;
        printf("  %-8s M=%2d TMA-W4A16| vs-FP32: relL2=%.2e cos=%.7f [%s]\n",
               name, M, e_fp.rel_l2, e_fp.cos_sim, ok ? "PASS" : "FAIL");

        // Verify pre_x_f16 != nullptr skip path (pass x_bf16=nullptr, ws=nullptr for M>1!)
        if (M > 1 && d_pre_f16 != nullptr) {
          std::vector<float> got_pre(got.size());
          CHECK_CUDA(cudaMemsetAsync(d_y_got, 0, got.size() * sizeof(float), stream));
          gemm_nvfp4_w4a16_best(W, nullptr, M, nullptr, nullptr, d_y_got, stream, 1.0f, d_pre_f16);
          CHECK_CUDA(cudaGetLastError());
          CHECK_CUDA(cudaMemcpyAsync(got_pre.data(), d_y_got, got_pre.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          ErrStats e_pre = compare_vec(got.data(), got_pre.data(), got.size());
          bool ok_pre = (e_pre.max_abs == 0.0);
          if (!ok_pre) failures++;
          printf("  %-8s M=%2d pre_f16  | vs-ws: maxAbs=%.2e (bit-exact skip!) [%s]\n",
                 name, M, e_pre.max_abs, ok_pre ? "PASS" : "FAIL");
        }
      }
    }
  };

  check_shape("QKVGate", W_qkvg, qkvg_segs, 4, h_x_H, d_x_H, d_pre_f16_H, act_H);
  check_shape("O-Proj",  W_o,    &so,       1, h_x_O, d_x_O, d_pre_f16_O, act_O);
  check_shape("GateUp",  W_gu,   gu_segs,   2, h_x_H, d_x_H, d_pre_f16_H, act_H);
  check_shape("Down",    W_dn,   &smd,      1, h_x_I, d_x_I, nullptr,     act_I);

  // Verify Variant C (Fused GateUp -> SwiGLU -> NVFP4 -> Down) vs glimmer_tc fused (M=1,16,32,64)!
  for (int M : {1, 16, 32, 64}) {
    quantize_bf16_to_nvfp4(d_x_H, M, 6656, W_gu.input_scale, act_H, stream);
    glimmer_tc::fused_gate_up_swiglu_w4a4(W_gu, act_H, M, W_dn.input_scale, act_I_ref, nullptr, stream);
    glimmer_tc::gemm_nvfp4_w4a4(W_dn, act_I_ref, M, nullptr, d_y_ref, stream);

    std::vector<float> ref(static_cast<size_t>(M) * 6656), got(static_cast<size_t>(M) * 6656);
    CHECK_CUDA(cudaMemcpyAsync(ref.data(), d_y_ref, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));

    if (M <= 16) {
      glimmer_tma::fused_gate_up_swiglu_fast<true>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, true);
      glimmer_tma::gemm_nvfp4_w4a4_variant<true>(W_dn, act_I, M, GemmVariant::VAR_A_V8, nullptr, d_y_got, stream);
      CHECK_CUDA(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      ErrStats e = compare_vec(ref.data(), got.data(), ref.size());
      bool ok = (e.cos_sim >= 0.999999 && e.rel_l2 < 1e-4);
      if (!ok) failures++;
      printf("  VarC+PDL M=%2d GU->Down | vs-TC-FusedMLP: relL2=%.2e cos=%.7f [%s]\n",
             M, e.rel_l2, e.cos_sim, ok ? "PASS" : "FAIL");
    }

    // Verify VarC-TMA fused GateUp -> SwiGLU -> NVFP4 -> Down!
    glimmer_tma::fused_gate_up_swiglu_tma<true>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, 48);
    glimmer_tma::gemm_nvfp4_w4a4_variant<true>(W_dn, act_I, M, GemmVariant::VAR_B_TMA, nullptr, d_y_got, stream, 1.0f, 48);
    CHECK_CUDA(cudaMemcpyAsync(got.data(), d_y_got, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ErrStats e2 = compare_vec(ref.data(), got.data(), ref.size());
    bool ok2 = (e2.cos_sim >= 0.999999 && e2.rel_l2 < 1e-4);
    if (!ok2) failures++;
    printf("  VarC-TMA M=%2d GU->Down | vs-TC-FusedMLP: relL2=%.2e cos=%.7f [%s]\n",
           M, e2.rel_l2, e2.cos_sim, ok2 ? "PASS" : "FAIL");
  }


  // Verify real Layer-0 entering hidden state from glimmer_golden.bin (W4A4 vs unquantized FP32 > 0.998!)
  {
    const std::string gpath = model_dir + "/glimmer_golden.bin";
    FILE* fp = std::fopen(gpath.c_str(), "rb");
    if (fp) {
      struct GoldenHdr {
        char magic[8]; uint32_t ver, flags;
        int32_t H, V, L, T, n_ckpt, topk, df_k, df_anc, df_tk;
        float c1, c2; uint32_t r0;
      } hdr{};
      if (std::fread(&hdr, sizeof(hdr), 1, fp) == 1 && std::memcmp(hdr.magic, "GLMRGLD1", 8) == 0 && hdr.H == 6656) {
        std::fseek(fp, static_cast<long>(hdr.T * 4 + hdr.n_ckpt * 8), SEEK_CUR);
        std::vector<float> ckpt0(hdr.H), ckpt1(hdr.H);
        if (std::fread(ckpt0.data(), 4, hdr.H, fp) == static_cast<size_t>(hdr.H) &&
            std::fread(ckpt1.data(), 4, hdr.H, fp) == static_cast<size_t>(hdr.H)) {
          // ckpt1 is entering L0 (post-embed unweighted RMSNorm)
          std::vector<__nv_bfloat16> h_real(hdr.H);
          for (int i = 0; i < hdr.H; ++i) h_real[i] = __float2bfloat16_rn(ckpt1[i]);
          __nv_bfloat16* d_real = nullptr;
          CHECK_CUDA(cudaMalloc(&d_real, hdr.H * sizeof(__nv_bfloat16)));
          CHECK_CUDA(cudaMemcpy(d_real, h_real.data(), hdr.H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
          const auto rows = make_sample_rows(W_qkvg.N, 96);
          std::vector<float> ref_sub, got_full(W_qkvg.N), got_sub;
          cpu_ref_fp32_dequant(qkvg_segs, 4, 6656, h_real.data(), 1, rows, ref_sub);
          quantize_bf16_to_nvfp4(d_real, 1, 6656, 0.0f, act_H, stream);
          gemm_nvfp4_w4a4_fast(W_qkvg, act_H, 1, nullptr, d_y_got, stream);
          CHECK_CUDA(cudaMemcpyAsync(got_full.data(), d_y_got, W_qkvg.N * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          extract_rows(got_full.data(), 1, W_qkvg.N, rows, got_sub);
          ErrStats e_real = compare_vec(ref_sub.data(), got_sub.data(), ref_sub.size());
          bool ok_r = (e_real.cos_sim > 0.998);
          if (!ok_r) failures++;
          printf("  RealL0   M= 1 QKVGate  | VarB-TMA W4A4 vs unquant-FP32 (glimmer_golden.bin): cos=%.6f [%s]\n",
                 e_real.cos_sim, ok_r ? "PASS" : "FAIL");
          CHECK_CUDA(cudaFree(d_real));
        }
      }
      std::fclose(fp);
    }
  }

  // ===========================================================================
  // 4. Systematic Ablation Benchmark: M=1 and M=16 (Clean-L2-Flushed, 30 trials)
  // ===========================================================================
  printf("\n=== 3. Systematic sm_121a Ablation (Clean-L2-Flushed, 30 trials, %% of %.1f GB/s floor) ===\n",
         byte_floor_gbs);

  auto print_ab = [&](const char* shape, const char* var, double bytes, BenchRes r, float base_min) {
    const double gb_min = bytes / (r.min_ms * 1e6);
    const double gb_med = bytes / (r.med_ms * 1e6);
    const double pct    = 100.0 * gb_min / byte_floor_gbs;
    const double spd    = (base_min > 0.0f) ? (base_min / r.min_ms) : 1.0;
    printf("  %-8s %-18s | min=%.3fms (%6.1f GB/s, %5.1f%%) | med=%.3fms (%6.1f GB/s) | %.3fx\n",
           shape, var, r.min_ms, gb_min, pct, r.med_ms, gb_med, spd);
  };

  for (int M : {1, 16}) {
    printf("\n--- Batch M = %d ---\n", M);
    quantize_bf16_to_nvfp4(d_x_H, M, 6656,  W_gu.input_scale, act_H, stream);
    quantize_bf16_to_nvfp4(d_x_O, M, 4096,  0.0f,             act_O, stream);
    quantize_bf16_to_nvfp4(d_x_I, M, 19968, W_dn.input_scale, act_I, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    struct ShapeJob {
      const char* name;
      const Nvfp4Matrix* W;
      const __nv_bfloat16* d_x;
      Nvfp4ActMatrix act;
      double bytes;
    };
    ShapeJob jobs[4] = {
      {"QKVGate", &W_qkvg, d_x_H, act_H, wb_qkvg},
      {"O-Proj",  &W_o,    d_x_O, act_O, wb_o},
      {"GateUp",  &W_gu,   d_x_H, act_H, wb_gu},
      {"Down",    &W_dn,   d_x_I, act_I, wb_dn},
    };

    double tc_w4a4_min = 0.0, best_w4a4_min = 0.0;
    double tc_mix_min  = 0.0, best_mix_min  = 0.0;

    for (int ji = 0; ji < 4; ++ji) {
      const auto& J = jobs[ji];
      // Baseline glimmer_tc W4A4 (for GateUp compare fused)
      BenchRes r_tc4 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
        if (ji == 2) glimmer_tc::fused_gate_up_swiglu_w4a4(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream);
        else         glimmer_tc::gemm_nvfp4_w4a4(*J.W, J.act, M, d_y_bf, nullptr, stream);
      });
      print_ab(J.name, (ji == 2) ? "TC-base FusedGU4" : "TC-base W4A4", J.bytes, r_tc4, r_tc4.min_ms);
      tc_w4a4_min += r_tc4.min_ms;

      float win4 = r_tc4.min_ms;
      if (ji == 2) {
        // Variant C (v4 & v8) + CTA sweep (48 vs 96)
        BenchRes r_c4 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          fused_gate_up_swiglu_fast<true>(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream, false, 48);
        });
        BenchRes r_c8 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          fused_gate_up_swiglu_fast<true>(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream, true, 48);
        });
        BenchRes r_c8_96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          fused_gate_up_swiglu_fast<true>(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream, true, 96);
        });
        print_ab(J.name, "VarC Fused v4 48",  J.bytes, r_c4,    r_tc4.min_ms);
        print_ab(J.name, "VarC Fused v8 48",  J.bytes, r_c8,    r_tc4.min_ms);
        print_ab(J.name, "VarC Fused v8 96",  J.bytes, r_c8_96, r_tc4.min_ms);
        win4 = std::min({win4, r_c4.min_ms, r_c8.min_ms, r_c8_96.min_ms});
        // Also benchmark raw GateUp with VarB-TMA
        BenchRes r_ct48 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          fused_gate_up_swiglu_tma<true>(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream, 48);
        });
        BenchRes r_ct96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          fused_gate_up_swiglu_tma<true>(*J.W, J.act, M, W_dn.input_scale, act_I, nullptr, stream, 96);
        });
        print_ab(J.name, "VarC-TMA Fused 48", J.bytes, r_ct48, r_tc4.min_ms);
        print_ab(J.name, "VarC-TMA Fused 96", J.bytes, r_ct96, r_tc4.min_ms);
        win4 = std::min({win4, r_ct48.min_ms, r_ct96.min_ms});
      } else {
        BenchRes r_a4 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a4_variant<true>(*J.W, J.act, M, GemmVariant::VAR_A_V4, d_y_bf, nullptr, stream, 1.0f, 48);
        });
        BenchRes r_a8_48 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a4_variant<true>(*J.W, J.act, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 48);
        });
        BenchRes r_a8_96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a4_variant<true>(*J.W, J.act, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 96);
        });
        BenchRes r_bt_48 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a4_variant<true>(*J.W, J.act, M, GemmVariant::VAR_B_TMA, d_y_bf, nullptr, stream, 1.0f, 48);
        });
        BenchRes r_bt_96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a4_variant<true>(*J.W, J.act, M, GemmVariant::VAR_B_TMA, d_y_bf, nullptr, stream, 1.0f, 96);
        });
        print_ab(J.name, "VarA v4    48CTA", J.bytes, r_a4,    r_tc4.min_ms);
        print_ab(J.name, "VarA v8    48CTA", J.bytes, r_a8_48, r_tc4.min_ms);
        print_ab(J.name, "VarA v8    96CTA", J.bytes, r_a8_96, r_tc4.min_ms);
        print_ab(J.name, "VarB TMA   48CTA", J.bytes, r_bt_48, r_tc4.min_ms);
        print_ab(J.name, "VarB TMA   96CTA", J.bytes, r_bt_96, r_tc4.min_ms);
        win4 = std::min({win4, r_a4.min_ms, r_a8_48.min_ms, r_a8_96.min_ms, r_bt_48.min_ms, r_bt_96.min_ms});
      }
      best_w4a4_min += win4;

      if (ji < 2) {
        // Also compare W4A16 on QKVGate & O!
        BenchRes r_tc16 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          glimmer_tc::gemm_nvfp4_w4a16_bf16(*J.W, J.d_x, M, d_y_bf, nullptr, stream);
        });
        print_ab(J.name, "TC-base W4A16", J.bytes, r_tc16, r_tc16.min_ms);
        float win16 = r_tc16.min_ms;
        BenchRes r_t16_48 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a16_tma<true>(*J.W, J.d_x, M, &f16_ws, d_y_bf, nullptr, stream, 1.0f, 48);
        });
        BenchRes r_t16_96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
          gemm_nvfp4_w4a16_tma<true>(*J.W, J.d_x, M, &f16_ws, d_y_bf, nullptr, stream, 1.0f, 96);
        });
        print_ab(J.name, "TMA-W4A16  48CTA", J.bytes, r_t16_48, r_tc16.min_ms);
        print_ab(J.name, "TMA-W4A16  96CTA", J.bytes, r_t16_96, r_tc16.min_ms);
        win16 = std::min({win16, r_t16_48.min_ms, r_t16_96.min_ms});
        if (M > 1) {
          const __half* pre_ptr = (ji == 0) ? d_pre_f16_H : d_pre_f16_O;
          BenchRes r_t16_pre48 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
            gemm_nvfp4_w4a16_tma<true>(*J.W, nullptr, M, nullptr, d_y_bf, nullptr, stream, 1.0f, 48, pre_ptr);
          });
          BenchRes r_t16_pre96 = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
            gemm_nvfp4_w4a16_tma<true>(*J.W, nullptr, M, nullptr, d_y_bf, nullptr, stream, 1.0f, 96, pre_ptr);
          });
          print_ab(J.name, "TMA-W4A16 pre48 ", J.bytes, r_t16_pre48, r_tc16.min_ms);
          print_ab(J.name, "TMA-W4A16 pre96 ", J.bytes, r_t16_pre96, r_tc16.min_ms);
          win16 = std::min({win16, r_t16_pre48.min_ms, r_t16_pre96.min_ms});
        }
        tc_mix_min   += r_tc16.min_ms;
        best_mix_min += win16;
      } else {
        tc_mix_min   += r_tc4.min_ms;
        best_mix_min += win4;
      }
    }

    printf("  ==> M=%2d PURE_W4A4 1L: TC=%.3fms (%.1f GB/s, 52L=%.1fms) -> BEST=%.3fms (%.1f GB/s, %.1f%% floor, 52L=%.1fms)\n",
           M, tc_w4a4_min, wb_tot / (tc_w4a4_min * 1e6), tc_w4a4_min * 52.0,
           best_w4a4_min, wb_tot / (best_w4a4_min * 1e6), 100.0 * (wb_tot / (best_w4a4_min * 1e6)) / byte_floor_gbs,
           best_w4a4_min * 52.0);
    printf("  ==> M=%2d MIXED     1L: TC=%.3fms (%.1f GB/s, 52L=%.1fms) -> BEST=%.3fms (%.1f GB/s, %.1f%% floor, 52L=%.1fms)\n",
           M, tc_mix_min, wb_tot / (tc_mix_min * 1e6), tc_mix_min * 52.0,
           best_mix_min, wb_tot / (best_mix_min * 1e6), 100.0 * (wb_tot / (best_mix_min * 1e6)) / byte_floor_gbs,
           best_mix_min * 52.0);
  }

  // ===========================================================================
  // 5. Variant D: PDL-Chained Sequences (QKVGate -> O and GateUp -> Down, M=16)
  // ===========================================================================
  printf("\n=== 4. Variant D: PDL-Chained Sequence Ablation (M=16, 30 trials) ===\n");
  {
    const int M = 16;
    quantize_bf16_to_nvfp4(d_x_H, M, 6656, W_gu.input_scale, act_H, stream);
    quantize_bf16_to_nvfp4(d_x_O, M, 4096, 0.0f,             act_O, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const double wb_attn = wb_qkvg + wb_o;
    const double wb_mlp  = wb_gu + wb_dn;

    BenchRes r_attn_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      glimmer_tc::gemm_nvfp4_w4a4(W_qkvg, act_H, M, d_y_bf, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a4(W_o,    act_O, M, d_y_bf2, nullptr, stream);
    });
    BenchRes r_attn_nopdl = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      gemm_nvfp4_w4a4_variant<false>(W_qkvg, act_H, M, GemmVariant::VAR_B_TMA, d_y_bf, nullptr, stream, 1.0f, 96);
      gemm_nvfp4_w4a4_variant<false>(W_o,    act_O, M, GemmVariant::VAR_B_TMA, d_y_bf2, nullptr, stream, 1.0f, 96);
    });
    BenchRes r_attn_pdl = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      gemm_nvfp4_w4a4_variant<true>(W_qkvg, act_H, M, GemmVariant::VAR_B_TMA, d_y_bf, nullptr, stream, 1.0f, 96);
      gemm_nvfp4_w4a4_variant<true>(W_o,    act_O, M, GemmVariant::VAR_B_TMA, d_y_bf2, nullptr, stream, 1.0f, 96);
    });
    BenchRes r_mlp_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      glimmer_tc::fused_gate_up_swiglu_w4a4(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a4(W_dn, act_I, M, d_y_bf, nullptr, stream);
    });
    BenchRes r_mlp_nopdl = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      fused_gate_up_swiglu_tma<false>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, 48);
      gemm_nvfp4_w4a4_variant<false>(W_dn, act_I, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 48);
    });
    BenchRes r_mlp_pdl = bench_trials(stream, d_flush, flush_u4, d_sink, true, 4, 30, [&]() {
      fused_gate_up_swiglu_tma<true>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, 48);
      gemm_nvfp4_w4a4_variant<true>(W_dn, act_I, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 48);
    });
    print_ab("QKV->O",  "TC-base W4A4", wb_attn, r_attn_tc,    r_attn_tc.min_ms);
    print_ab("QKV->O",  "TMA  PDL=OFF", wb_attn, r_attn_nopdl, r_attn_tc.min_ms);
    print_ab("QKV->O",  "TMA  PDL=ON ", wb_attn, r_attn_pdl,   r_attn_tc.min_ms);
    print_ab("GU->Dn",  "TC-base     ", wb_mlp,  r_mlp_tc,     r_mlp_tc.min_ms);
    print_ab("GU->Dn",  "TMA  PDL=OFF", wb_mlp,  r_mlp_nopdl,  r_mlp_tc.min_ms);
    print_ab("GU->Dn",  "TMA  PDL=ON ", wb_mlp,  r_mlp_pdl,    r_mlp_tc.min_ms);

    // Full 4-slab realistic 1-Layer round-robin (naturally cold-L2: 264.6 MB >> 24 MiB!)
    BenchRes r_1l_tc4 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      glimmer_tc::gemm_nvfp4_w4a4(W_qkvg, act_H, M, d_y_bf, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a4(W_o,    act_O, M, d_y_bf2, nullptr, stream);
      glimmer_tc::fused_gate_up_swiglu_w4a4(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a4(W_dn, act_I, M, d_y_bf, nullptr, stream);
    });
    BenchRes r_1l_tma4 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      gemm_nvfp4_w4a4_variant<true>(W_qkvg, act_H, M, GemmVariant::VAR_B_TMA, d_y_bf, nullptr, stream, 1.0f, 96);
      gemm_nvfp4_w4a4_variant<true>(W_o,    act_O, M, GemmVariant::VAR_B_TMA, d_y_bf2, nullptr, stream, 1.0f, 96);
      fused_gate_up_swiglu_tma<true>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, 48);
      gemm_nvfp4_w4a4_variant<true>(W_dn,   act_I, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 48);
    });
    BenchRes r_1l_tcmix = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      glimmer_tc::gemm_nvfp4_w4a16_bf16(W_qkvg, d_x_H, M, d_y_bf, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a16_bf16(W_o,    d_x_O, M, d_y_bf2, nullptr, stream);
      glimmer_tc::fused_gate_up_swiglu_w4a4(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
      glimmer_tc::gemm_nvfp4_w4a4(W_dn, act_I, M, d_y_bf, nullptr, stream);
    });
    BenchRes r_1l_tmamix = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      gemm_nvfp4_w4a16_tma<true>(W_qkvg, d_x_H, M, &f16_ws, d_y_bf, nullptr, stream, 1.0f, 48);
      gemm_nvfp4_w4a16_tma<true>(W_o,    d_x_O, M, &f16_ws, d_y_bf2, nullptr, stream, 1.0f, 48);
      fused_gate_up_swiglu_tma<true>(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream, 48);
      gemm_nvfp4_w4a4_variant<true>(W_dn,   act_I, M, GemmVariant::VAR_A_V8, d_y_bf, nullptr, stream, 1.0f, 48);
    });
    BenchRes r_1l_tmamix_pre = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      gemm_nvfp4_w4a16_best(W_qkvg, nullptr, M, nullptr, d_y_bf, nullptr, stream, 1.0f, d_pre_f16_H);
      gemm_nvfp4_w4a16_best(W_o,    nullptr, M, nullptr, d_y_bf2, nullptr, stream, 1.0f, d_pre_f16_O);
      fused_gate_up_swiglu_best(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
      gemm_nvfp4_w4a4_fast(W_dn, act_I, M, d_y_bf, nullptr, stream);
    });
    BenchRes r_1l_tmamix_pre96 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 4, 30, [&]() {
      gemm_nvfp4_w4a16_tma<true>(W_qkvg, nullptr, M, nullptr, d_y_bf, nullptr, stream, 1.0f, 96, d_pre_f16_H);
      gemm_nvfp4_w4a16_tma<true>(W_o,    nullptr, M, nullptr, d_y_bf2, nullptr, stream, 1.0f, 96, d_pre_f16_O);
      fused_gate_up_swiglu_best(W_gu, act_H, M, W_dn.input_scale, act_I, nullptr, stream);
      gemm_nvfp4_w4a4_fast(W_dn, act_I, M, d_y_bf, nullptr, stream);
    });
    print_ab("Full-1L", "TC-base W4A4 ", wb_tot, r_1l_tc4,          r_1l_tc4.min_ms);
    print_ab("Full-1L", "TMA+PDL W4A4 ", wb_tot, r_1l_tma4,         r_1l_tc4.min_ms);
    print_ab("Full-1L", "TC-base MIXED", wb_tot, r_1l_tcmix,        r_1l_tcmix.min_ms);
    print_ab("Full-1L", "TMA+PDL MIXED", wb_tot, r_1l_tmamix,       r_1l_tcmix.min_ms);
    print_ab("Full-1L", "TMA+preF16 48", wb_tot, r_1l_tmamix_pre,   r_1l_tcmix.min_ms);
    print_ab("Full-1L", "TMA+preF16 96", wb_tot, r_1l_tmamix_pre96, r_1l_tcmix.min_ms);
    printf("  ==> Full-1L 52L proj (M=16 W4A4  ): TC=%.1f ms -> TMA=%.1f ms (min) | med: TC=%.1f -> TMA=%.1f ms\n",
           r_1l_tc4.min_ms * 52.0, r_1l_tma4.min_ms * 52.0, r_1l_tc4.med_ms * 52.0, r_1l_tma4.med_ms * 52.0);
    printf("  ==> Full-1L 52L proj (M=16 MIXED ): TC=%.1f -> TMA=%.1f | pre48=%.1f | pre96=%.1f ms (min) | med: %.1f -> %.1f / %.1f / %.1f ms\n",
           r_1l_tcmix.min_ms * 52.0, r_1l_tmamix.min_ms * 52.0, r_1l_tmamix_pre.min_ms * 52.0, r_1l_tmamix_pre96.min_ms * 52.0,
           r_1l_tcmix.med_ms * 52.0, r_1l_tmamix.med_ms * 52.0, r_1l_tmamix_pre.med_ms * 52.0, r_1l_tmamix_pre96.med_ms * 52.0);

    // Wave 4 TREE-32 & Batched M=64 Fast-Path Benchmarks
    for (int Mb : {32, 64}) {
      quantize_bf16_to_nvfp4(d_x_H, Mb, 6656,  W_gu.input_scale, act_H, stream);
      quantize_bf16_to_nvfp4(d_x_O, Mb, 4096,  0.0f,             act_O, stream);
      quantize_bf16_to_nvfp4(d_x_I, Mb, 19968, W_dn.input_scale, act_I, stream);
      CHECK_CUDA(cudaStreamSynchronize(stream));
      printf("\n--- Wave 4 Batched M = %d (TC-base vs TMA-Fast) ---\n", Mb);
      BenchRes r_qkv_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        glimmer_tc::gemm_nvfp4_w4a16_bf16(W_qkvg, d_x_H, Mb, d_y_bf, nullptr, stream);
      });
      BenchRes r_qkv_tma = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        gemm_nvfp4_w4a16_best(W_qkvg, nullptr, Mb, nullptr, d_y_bf, nullptr, stream, 1.0f, d_pre_f16_H);
      });
      BenchRes r_o_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        glimmer_tc::gemm_nvfp4_w4a16_bf16(W_o, d_x_O, Mb, d_y_bf2, nullptr, stream);
      });
      BenchRes r_o_tma = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        gemm_nvfp4_w4a16_best(W_o, nullptr, Mb, nullptr, d_y_bf2, nullptr, stream, 1.0f, d_pre_f16_O);
      });
      BenchRes r_gu_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        glimmer_tc::fused_gate_up_swiglu_w4a4(W_gu, act_H, Mb, W_dn.input_scale, act_I, nullptr, stream);
      });
      BenchRes r_gu_tma = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        fused_gate_up_swiglu_best(W_gu, act_H, Mb, W_dn.input_scale, act_I, nullptr, stream);
      });
      BenchRes r_dn_tc = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        glimmer_tc::gemm_nvfp4_w4a4(W_dn, act_I, Mb, d_y_bf, nullptr, stream);
      });
      BenchRes r_dn_tma = bench_trials(stream, d_flush, flush_u4, d_sink, true, 3, 20, [&]() {
        gemm_nvfp4_w4a4_fast(W_dn, act_I, Mb, d_y_bf, nullptr, stream);
      });
      print_ab("QKVGate", "TC-base W4A16", wb_qkvg, r_qkv_tc,  r_qkv_tc.min_ms);
      print_ab("QKVGate", "TMA-W4A16 pre", wb_qkvg, r_qkv_tma, r_qkv_tc.min_ms);
      print_ab("O-Proj",  "TC-base W4A16", wb_o,    r_o_tc,    r_o_tc.min_ms);
      print_ab("O-Proj",  "TMA-W4A16 pre", wb_o,    r_o_tma,   r_o_tc.min_ms);
      print_ab("GateUp",  "TC-base Fused", wb_gu,   r_gu_tc,   r_gu_tc.min_ms);
      print_ab("GateUp",  "VarC-TMA 48  ", wb_gu,   r_gu_tma,  r_gu_tc.min_ms);
      print_ab("Down",    "TC-base W4A4 ", wb_dn,   r_dn_tc,   r_dn_tc.min_ms);
      print_ab("Down",    "VarB-TMA 48  ", wb_dn,   r_dn_tma,  r_dn_tc.min_ms);
    }
  }

  // Free Layer 0 weights BEFORE loading LM-Head (strictly < 1.1 GiB peak VRAM!)
  free_nvfp4_matrix(&W_qkvg);
  free_nvfp4_matrix(&W_o);
  free_nvfp4_matrix(&W_gu);
  free_nvfp4_matrix(&W_dn);
  free_nvfp4_act(&act_H);
  free_nvfp4_act(&act_O);
  free_nvfp4_act(&act_I);
  free_nvfp4_act(&act_I_ref);
  CHECK_CUDA(cudaFree(d_x_O));
  CHECK_CUDA(cudaFree(d_x_I));
  CHECK_CUDA(cudaFree(d_pre_f16_O));
  CHECK_CUDA(cudaFree(d_y_bf));
  CHECK_CUDA(cudaFree(d_y_bf2));
  CHECK_CUDA(cudaFree(d_y_ref));
  CHECK_CUDA(cudaFree(d_y_got));

  // ===========================================================================
  // 6. High-Value Target #1: Persistent 48-SM LM-Head (64K & Full 202,048!)
  // ===========================================================================
  printf("\n=== 5. LM-Head Verification & Persistent 48-SM Benchmark (64K & Full 202,048) ===\n");
  {
    glimmer::Nvfp4TensorSpec lspec{};
    if (!st.find_nvfp4("lm_head", &lspec)) {
      fprintf(stderr, "FATAL: lm_head not found\n");
      return 1;
    }
    const int32_t V_full = static_cast<int32_t>(lspec.rows);
    const int32_t H      = static_cast<int32_t>(lspec.cols);

    LmHeadWorkspace lm_ws{};
    CHECK_CUDA(alloc_lm_head_workspace(kMaxM, V_full, 1, &lm_ws));
    int32_t *d_id_tc = nullptr, *d_id_fast = nullptr;
    float   *d_val_tc = nullptr, *d_val_fast = nullptr;
    CHECK_CUDA(cudaMalloc(&d_id_tc,    kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_id_fast,  kMaxM * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_val_tc,   kMaxM * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_val_fast, kMaxM * sizeof(float)));

    // 6a. 64K shortlist first (~239 MB)
    {
      std::vector<int32_t> row_ids(65536);
      for (int32_t i = 0; i < 65536; ++i) row_ids[i] = i * 3;
      Nvfp4Matrix W64{};
      CHECK_CUDA(repack_nvfp4_shortlist(
          lspec.weight->ptr, lspec.weight_scale->ptr, lspec.scale_2, V_full, H,
          row_ids.data(), 65536, true, &W64, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      const double bytes64 = static_cast<double>(W64.total_bytes());

      for (int M : {1, 16}) {
        // Verify exact argmax match vs glimmer_tc
        glimmer_tc::lm_head_nvfp4_bf16(W64, d_x_H, M, nullptr, d_id_tc, d_val_tc, nullptr, nullptr,
                                       1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        glimmer_tma::lm_head_nvfp4_fast<true>(W64, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                              &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        std::vector<int32_t> id0(M), id1(M);
        std::vector<float> v0(M), v1(M);
        CHECK_CUDA(cudaMemcpyAsync(id0.data(), d_id_tc, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(v0.data(), d_val_tc, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int mism = 0; float max_dv = 0.0f;
        for (int m = 0; m < M; ++m) {
          if (id0[m] != id1[m]) mism++;
          max_dv = std::max(max_dv, std::fabs(v0[m] - v1[m]));
        }
        if (mism > 0 || max_dv > 1e-3f) failures++;
        printf("  LM-64K  M=%2d argmax match: mism=%d max_dv=%.2e (id0=%d val=%.4f vs id1=%d val=%.4f) [%s]\n",
               M, mism, max_dv, id0[0], v0[0], id1[0], v1[0], (mism == 0 && max_dv <= 1e-3f) ? "PASS" : "FAIL");

        BenchRes r_tc = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 25, [&]() {
          glimmer_tc::lm_head_nvfp4_bf16(W64, d_x_H, M, nullptr, d_id_tc, d_val_tc, nullptr, nullptr,
                                         1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        });
        BenchRes r_f48 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 25, [&]() {
          glimmer_tma::lm_head_nvfp4_fast<true>(W64, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                                &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48);
        });
        BenchRes r_tma48 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 25, [&]() {
          glimmer_tma::lm_head_nvfp4_tma<true>(W64, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                               &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48);
        });
        BenchRes r_tma96 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 25, [&]() {
          glimmer_tma::lm_head_nvfp4_tma<true>(W64, (M == 1) ? d_x_H : nullptr, M, (M == 1) ? &f16_ws : nullptr, nullptr, d_id_fast, d_val_fast,
                                               &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 96, 0, -1, true, (M == 1) ? nullptr : d_pre_f16_H);
        });
        CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int mism_t = 0; float max_dvt = 0.0f;
        for (int m = 0; m < M; ++m) {
          if (id0[m] != id1[m]) mism_t++;
          max_dvt = std::max(max_dvt, std::fabs(v0[m] - v1[m]));
        }
        if (mism_t > 0 || max_dvt > 1e-3f) failures++;
        printf("  LM-64K  M=%2d TMA argmax: mism=%d max_dv=%.2e [%s]\n",
               M, mism_t, max_dvt, (mism_t == 0 && max_dvt <= 1e-3f) ? "PASS" : "FAIL");
        print_ab("LM-64K", M == 1 ? "TC-base M=1 " : "TC-base M=16", bytes64, r_tc,    r_tc.min_ms);
        print_ab("LM-64K", M == 1 ? "Pers48  M=1 " : "Pers48  M=16", bytes64, r_f48,   r_tc.min_ms);
        print_ab("LM-64K", M == 1 ? "TMA48   M=1 " : "TMA48   M=16", bytes64, r_tma48, r_tc.min_ms);
        print_ab("LM-64K", M == 1 ? "TMA96   M=1 " : "TMA96pr M=16", bytes64, r_tma96, r_tc.min_ms);
      }
      free_nvfp4_matrix(&W64);
    }

    // 6b. Full 202,048 Vocab (~735.5 MB -> peak < 870 MiB!)
    {
      Nvfp4Matrix W202{};
      CHECK_CUDA(repack_single_nvfp4(
          lspec.weight->ptr, lspec.weight_scale->ptr, V_full, H, lspec.scale_2, 0.0f,
          true, false, &W202, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      const double bytes202 = static_cast<double>(W202.total_bytes());

      for (int M : {1, 16, 32, 64, 80}) {
        glimmer_tc::lm_head_nvfp4_bf16(W202, d_x_H, M, nullptr, d_id_tc, d_val_tc, nullptr, nullptr,
                                       1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        glimmer_tma::lm_head_nvfp4_best(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                        &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        std::vector<int32_t> id0(M), id1(M);
        std::vector<float> v0(M), v1(M);
        CHECK_CUDA(cudaMemcpyAsync(id0.data(), d_id_tc, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(v0.data(), d_val_tc, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int mism = 0; float max_dv = 0.0f;
        for (int m = 0; m < M; ++m) {
          if (id0[m] != id1[m]) mism++;
          max_dv = std::max(max_dv, std::fabs(v0[m] - v1[m]));
        }
        bool ok_lm = (mism == 0 && max_dv <= 1e-3f);
        if (!ok_lm) failures++;
        printf("  LM-202K M=%2d TMA-best greedy: mism=%d max_dv=%.2e (id0=%d val=%.4f vs id1=%d val=%.4f) [%s]\n",
               M, mism, max_dv, id0[0], v0[0], id1[0], v1[0], ok_lm ? "PASS" : "FAIL");

        if (M == 80) {
          // Also verify lm_head_nvfp4_fast P1-3 fallback at M=80 (no double-unpack!)
          glimmer_tma::lm_head_nvfp4_fast<true>(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                                &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
          CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          int mism_f = 0; float dv_f = 0.0f;
          for (int m = 0; m < M; ++m) {
            if (id0[m] != id1[m]) mism_f++;
            dv_f = std::max(dv_f, std::fabs(v0[m] - v1[m]));
          }
          bool ok_f = (mism_f == 0 && dv_f <= 1e-3f);
          if (!ok_f) failures++;
          printf("  LM-202K M=80 P1-3 fallback fast: mism=%d max_dv=%.2e [%s]\n",
                 mism_f, dv_f, ok_f ? "PASS" : "FAIL");
          continue;
        }

        // Verify pre_x_f16 skip path for M > 1 (pass hidden_bf16=nullptr, f16_ws=nullptr!)
        if (M > 1) {
          glimmer_tma::lm_head_nvfp4_best(W202, nullptr, M, nullptr, nullptr, d_id_fast, d_val_fast,
                                          &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, d_pre_f16_H);
          CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          int mism_p = 0; float dv_p = 0.0f;
          for (int m = 0; m < M; ++m) {
            if (id0[m] != id1[m]) mism_p++;
            dv_p = std::max(dv_p, std::fabs(v0[m] - v1[m]));
          }
          bool ok_p = (mism_p == 0 && dv_p <= 1e-3f);
          if (!ok_p) failures++;
          printf("  LM-202K M=%2d pre_f16 greedy: mism=%d max_dv=%.2e [%s]\n",
                 M, mism_p, dv_p, ok_p ? "PASS" : "FAIL");
        }

        BenchRes r_tc = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
          glimmer_tc::lm_head_nvfp4_bf16(W202, d_x_H, M, nullptr, d_id_tc, d_val_tc, nullptr, nullptr,
                                         1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
        });
        BenchRes r_tma48 = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
          glimmer_tma::lm_head_nvfp4_tma<true>(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast,
                                               &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48);
        });
        char lbl_tc[32], lbl_tma[32];
        snprintf(lbl_tc,  sizeof(lbl_tc),  "TC-base M=%-2d", M);
        snprintf(lbl_tma, sizeof(lbl_tma), "TMA48   M=%-2d", M);
        print_ab("LM-202K", lbl_tc,  bytes202, r_tc,    r_tc.min_ms);
        print_ab("LM-202K", lbl_tma, bytes202, r_tma48, r_tc.min_ms);
        if (M > 1) {
          BenchRes r_tma_pre = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
            glimmer_tma::lm_head_nvfp4_best(W202, nullptr, M, nullptr, nullptr, d_id_fast, d_val_fast,
                                            &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, d_pre_f16_H);
          });
          char lbl_pre[32];
          snprintf(lbl_pre, sizeof(lbl_pre), "TMA48pr M=%-2d", M);
          print_ab("LM-202K", lbl_pre, bytes202, r_tma_pre, r_tc.min_ms);
        }

        if (M == 16) {
          // Sampled y_f32 LM-202K coalesced warp-transpose epilogue verification & benchmark!
          float *d_log_tc = nullptr, *d_log_tma = nullptr;
          const size_t n_log = static_cast<size_t>(M) * V_full;
          CHECK_CUDA(cudaMalloc(&d_log_tc,  n_log * sizeof(float)));
          CHECK_CUDA(cudaMalloc(&d_log_tma, n_log * sizeof(float)));
          CHECK_CUDA(cudaMemsetAsync(d_log_tc,  0, n_log * sizeof(float), stream));
          CHECK_CUDA(cudaMemsetAsync(d_log_tma, 0, n_log * sizeof(float), stream));
          glimmer_tc::lm_head_nvfp4_bf16(W202, d_x_H, M, d_log_tc, d_id_tc, d_val_tc, nullptr, nullptr,
                                         1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
          glimmer_tma::lm_head_nvfp4_best(W202, nullptr, M, nullptr, d_log_tma, d_id_fast, d_val_fast,
                                          &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, d_pre_f16_H);
          std::vector<float> h_log_tc(n_log), h_log_tma(n_log);
          CHECK_CUDA(cudaMemcpyAsync(h_log_tc.data(),  d_log_tc,  n_log * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaMemcpyAsync(h_log_tma.data(), d_log_tma, n_log * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          ErrStats e_log = compare_vec(h_log_tc.data(), h_log_tma.data(), n_log);
          bool ok_log = (e_log.cos_sim >= 0.999999 && e_log.rel_l2 < 1e-4);
          if (!ok_log) failures++;
          printf("  LM-202K M=16 SAMPLED y_f32 (3.23M logits): relL2=%.2e cos=%.7f maxAbs=%.2e [%s]\n",
                 e_log.rel_l2, e_log.cos_sim, e_log.max_abs, ok_log ? "PASS" : "FAIL");

          const double bytes_samp = bytes202 + static_cast<double>(n_log) * sizeof(float);
          BenchRes r_samp_tc = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
            glimmer_tc::lm_head_nvfp4_bf16(W202, d_x_H, M, d_log_tc, d_id_tc, d_val_tc, nullptr, nullptr,
                                           1, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream);
          });
          BenchRes r_samp_tma = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
            glimmer_tma::lm_head_nvfp4_tma<true>(W202, d_x_H, M, &f16_ws, d_log_tma, d_id_fast, d_val_fast,
                                                 &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48);
          });
          BenchRes r_samp_pre = bench_trials(stream, d_flush, flush_u4, d_sink, false, 3, 20, [&]() {
            glimmer_tma::lm_head_nvfp4_best(W202, nullptr, M, nullptr, d_log_tma, d_id_fast, d_val_fast,
                                            &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, d_pre_f16_H);
          });
          print_ab("LM-SAMP", "TC-base  M=16", bytes_samp, r_samp_tc,  r_samp_tc.min_ms);
          print_ab("LM-SAMP", "TMA48    M=16", bytes_samp, r_samp_tma, r_samp_tc.min_ms);
          print_ab("LM-SAMP", "TMA48pre M=16", bytes_samp, r_samp_pre, r_samp_tc.min_ms);
          CHECK_CUDA(cudaFree(d_log_tc));
          CHECK_CUDA(cudaFree(d_log_tma));
        }

        if (M == 1 || M == 16) {
          // Verify multi-slice init_and_unpack=false still applies softcap inside kernel (no defer!)
          const int32_t s0 = 0, s1 = W202.n_row_tiles / 3, s2 = (2 * W202.n_row_tiles) / 3, s3 = W202.n_row_tiles;
          glimmer_tc::detail::k_lm_head_init_keys<<<(M + 31) / 32, 32, 0, stream>>>(lm_ws.d_argmax_keys, M);
          glimmer_tma::lm_head_nvfp4_tma<true>(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48, s0, s1, false);
          glimmer_tma::lm_head_nvfp4_tma<true>(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48, s1, s2, false);
          glimmer_tma::lm_head_nvfp4_tma<true>(W202, d_x_H, M, &f16_ws, nullptr, d_id_fast, d_val_fast, &lm_ws, true, kGlimmerLogitScale, kGlimmerLogitSoftcap, stream, 48, s2, s3, false);
          glimmer_tc::detail::k_lm_head_unpack_keys<<<(M + 31) / 32, 32, 0, stream>>>(lm_ws.d_argmax_keys, M, d_id_fast, d_val_fast);
          CHECK_CUDA(cudaMemcpyAsync(id1.data(), d_id_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaMemcpyAsync(v1.data(), d_val_fast, M * 4, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          int mism_s = 0; float dv_s = 0.0f;
          for (int m = 0; m < M; ++m) {
            if (id0[m] != id1[m]) mism_s++;
            dv_s = std::max(dv_s, std::fabs(v0[m] - v1[m]));
          }
          if (mism_s > 0 || dv_s > 1e-3f) failures++;
          printf("    (3-slice init_and_unpack=false argmax mism=%d max_dv=%.2e [%s])\n",
                 mism_s, dv_s, (mism_s == 0 && dv_s <= 1e-3f) ? "PASS" : "FAIL");
        }
      }
      free_nvfp4_matrix(&W202);
    }

    free_lm_head_workspace(&lm_ws);
    CHECK_CUDA(cudaFree(d_id_tc));
    CHECK_CUDA(cudaFree(d_id_fast));
    CHECK_CUDA(cudaFree(d_val_tc));
    CHECK_CUDA(cudaFree(d_val_fast));
  }

  free_w4a16_workspace(&f16_ws);
  CHECK_CUDA(cudaFree(d_x_H));
  CHECK_CUDA(cudaFree(d_pre_f16_H));
  CHECK_CUDA(cudaFree(d_flush));
  CHECK_CUDA(cudaFree(d_sink));
  CHECK_CUDA(cudaStreamDestroy(stream));

  printf("\n=== SUMMARY: %s (failures=%d) ===\n", failures == 0 ? "ALL PASSED" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
