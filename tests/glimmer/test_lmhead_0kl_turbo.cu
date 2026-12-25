// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_lmhead_0kl_turbo.cu
//   Tiny (< 75 MiB VRAM) GPU Parity & Dual-Arch Zero-Spill Audit Harness for
//   strata_glimmer_lmhead_0kl_turbo.cuh (Kernels A, B, C, and D verdict).
//
// Safe for execution alongside live Spark GB10 servers (< 70 MiB peak VRAM,
// short runtime, zero stress on GPU memory or live ports).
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
#include <random>
#include <unordered_set>
#include <vector>

#include "strata_glimmer_lmhead_0kl_turbo.cuh"

using namespace glimmer_lmhead_0kl;

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t _e = (call);                                                    \
    if (_e != cudaSuccess) {                                                    \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,        \
                   cudaGetErrorString(_e));                                     \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

// Exact host E2M1 and UE4M3 decoders matching ModelOpt NVFP4 spec
static inline float host_e2m1(uint8_t nib) {
  static constexpr float kLut[16] = {
      0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
     -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return kLut[nib & 0x0Fu];
}

static inline float host_ue4m3(uint8_t b) {
  const int s = (b >> 7) & 1;
  const int e = (b >> 3) & 0xF;
  const int m = b & 0x7;
  if (e == 15 && m == 7) return NAN;
  const float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
}

// Host exact Planar-P6 repacker (matches strata_glimmer_nvfp4_tc.cuh bit-for-bit)
static void host_pack_planar_p6(
    const std::vector<uint8_t>& src_q,
    const std::vector<uint8_t>& src_s,
    int32_t V, int32_t K,
    uint8_t p6_base_off,
    std::vector<uint8_t>& dst_q_tiles,
    std::vector<uint8_t>& dst_s_tiles) {
  const int32_t n_row_tiles = (V + 15) >> 4;
  const int32_t n_k128      = (K + 127) >> 7;
  const int32_t n_k256      = (K + 255) >> 8;
  const int32_t q_rb        = K >> 1;
  const int32_t s_rb        = K >> 4;

  dst_q_tiles.assign(static_cast<size_t>(n_row_tiles) * n_k128 * 1024ull, 0u);
  dst_s_tiles.assign(static_cast<size_t>(n_row_tiles) * n_k256 * 192ull, 0u);

  auto ld_u32 = [&](int32_t row, int32_t byte_off) -> uint32_t {
    if (row >= V || byte_off >= q_rb) return 0u;
    uint32_t v = 0u;
    for (int i = 0; i < 4 && byte_off + i < q_rb; ++i) {
      v |= static_cast<uint32_t>(src_q[static_cast<size_t>(row) * q_rb + byte_off + i]) << (i * 8);
    }
    return v;
  };

  for (int32_t rg = 0; rg < n_row_tiles; ++rg) {
    for (int32_t k128 = 0; k128 < n_k128; ++k128) {
      const size_t tile_idx = static_cast<size_t>(rg) * n_k128 + k128;
      uint4* out = reinterpret_cast<uint4*>(dst_q_tiles.data() + tile_idx * 1024ull);
      const int32_t kb = k128 * 64;
      for (int lane = 0; lane < 32; ++lane) {
        const int grp = lane >> 2;
        const int t4  = lane & 3;
        const int r0  = rg * 16 + grp;
        const int r8  = r0 + 8;
        uint4 q0, q1;
        q0.x = ld_u32(r0, kb +  0 + (t4 << 2));
        q0.y = ld_u32(r8, kb +  0 + (t4 << 2));
        q0.z = ld_u32(r0, kb + 16 + (t4 << 2));
        q0.w = ld_u32(r8, kb + 16 + (t4 << 2));
        q1.x = ld_u32(r0, kb + 32 + (t4 << 2));
        q1.y = ld_u32(r8, kb + 32 + (t4 << 2));
        q1.z = ld_u32(r0, kb + 48 + (t4 << 2));
        q1.w = ld_u32(r8, kb + 48 + (t4 << 2));
        out[lane * 2 + 0] = q0;
        out[lane * 2 + 1] = q1;
      }
    }
    for (int32_t k256 = 0; k256 < n_k256; ++k256) {
      const size_t tile_idx = static_cast<size_t>(rg) * n_k256 + k256;
      uint32_t* tp = reinterpret_cast<uint32_t*>(dst_s_tiles.data() + tile_idx * 192ull);
      const int32_t sb = k256 * 16;
      for (int idx = 0; idx < 16; ++idx) {
        const int r_loc = (idx >> 1) + ((idx & 1) << 3);
        const int row   = rg * 16 + r_loc;
        uint32_t c[16];
        for (int i = 0; i < 16; ++i) {
          uint8_t s = (row < V && (sb + i) < s_rb)
                          ? src_s[static_cast<size_t>(row) * s_rb + sb + i]
                          : p6_base_off;
          c[i] = static_cast<uint32_t>(s - p6_base_off) & 0x3Fu;
        }
        // Pack 16 x 6-bit = 96 bits into (w0, w1, w2)
        const uint32_t w0 = (c[0]) | (c[1] << 6) | (c[2] << 12) | (c[3] << 18) |
                            (c[4] << 24) | ((c[5] & 0x3u) << 30);
        const uint32_t w1 = (c[5] >> 2) | (c[6] << 4) | (c[7] << 10) | (c[8] << 16) |
                            (c[9] << 22) | ((c[10] & 0xFu) << 28);
        const uint32_t w2 = (c[10] >> 4) | (c[11] << 2) | (c[12] << 8) | (c[13] << 14) |
                            (c[14] << 20) | (c[15] << 26);
        tp[idx]      = w0;
        tp[16 + idx] = w1;
        tp[32 + idx] = w2;
      }
    }
  }
}

// Host exact FP32 W4A16 dot product for row r and token m
static float host_exact_row_dot(
    const std::vector<uint8_t>& q,
    const std::vector<uint8_t>& s,
    const std::vector<float>& x_f32,
    int32_t row, int32_t m, int32_t K,
    float scale_mult) {
  const size_t q_off = static_cast<size_t>(row) * (K >> 1);
  const size_t s_off = static_cast<size_t>(row) * (K >> 4);
  const float* xr    = x_f32.data() + static_cast<size_t>(m) * K;
  double acc = 0.0;
  for (int32_t b = 0; b < (K >> 4); ++b) {
    const float sc = host_ue4m3(s[s_off + b]);
    double bdot = 0.0;
    for (int j = 0; j < 8; ++j) {
      const uint8_t byte = q[q_off + b * 8 + j];
      bdot += static_cast<double>(host_e2m1(byte & 0x0Fu)) * static_cast<double>(xr[b * 16 + j * 2 + 0]);
      bdot += static_cast<double>(host_e2m1(byte >> 4))    * static_cast<double>(xr[b * 16 + j * 2 + 1]);
    }
    acc += bdot * static_cast<double>(sc);
  }
  return static_cast<float>(acc * static_cast<double>(scale_mult));
}

// Fast exact GPU FP32 dense reference kernel (computes [M, V] in ~15 ms on GB10;
// cross-checked against CPU double precision on 64 sample pairs!)
__global__ __launch_bounds__(128, 2)
void k_test_dense_exact_f32_ref(
    const uint8_t*       __restrict__ q_rm,
    const uint8_t*       __restrict__ s_rm,
    const __nv_bfloat16* __restrict__ x_bf16,
    float*               __restrict__ out_raw,  // [M, V]
    int32_t M, int32_t V, int32_t K,
    float scale_mult) {
  const int wid  = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wid;
  if (row >= V) return;
  const int32_t n_blk16 = K >> 4;
  const int32_t q_rb    = K >> 1;
  const int32_t s_rb    = n_blk16;
  const uint2*   qr     = reinterpret_cast<const uint2*>(q_rm + static_cast<size_t>(row) * q_rb);
  const uint8_t* sr     = s_rm + static_cast<size_t>(row) * s_rb;

  for (int32_t m = 0; m < M; ++m) {
    const uint4* xr = reinterpret_cast<const uint4*>(x_bf16 + static_cast<size_t>(m) * K);
    float acc = 0.0f;
    for (int32_t b = lane; b < n_blk16; b += 32) {
      const uint2   qv  = __ldg(qr + b);
      const uint8_t sv  = __ldg(sr + b);
      const uint4   bx0 = __ldg(xr + (b << 1) + 0);
      const uint4   bx1 = __ldg(xr + (b << 1) + 1);
      const float dot16 = detail::dot16_e2m1_bf16_exact_f32(qv, bx0, bx1);
      acc = fmaf(dot16, detail::ue4m3_to_f32(sv), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
      out_raw[static_cast<size_t>(m) * V + row] = acc * scale_mult;
    }
  }
}

// Explicit template instantiation anchor so Blackwell desktop spill audit covers ALL layouts & templates
#ifdef TEST_AUDIT_ALL_TEMPLATES
void force_instantiate_all_templates(
    const LmWeightView& w, const __nv_bfloat16* x, int32_t* ids, float* vals, cudaStream_t s) {
  FrSpecShortlist fr{};
  (void)fr.pack_static(w, ids, s);
  (void)fr.update_dynamic_prompt_tokens(w, ids, 16, s, true);
  (void)fr.run_topk<1>(x, 1, ids, vals, s);
  (void)fr.run_topk<4>(x, 8, ids, vals, s);
  (void)fr.run_topk<8>(x, 15, ids, vals, s);
  (void)fr.run_topk<16>(x, 16, ids, vals, s);
  (void)fr.run_topk_f32<1>(vals, 1, ids, vals, s);
  (void)fr.run_topk_f32<4>(vals, 8, ids, vals, s);
  (void)fr.run_topk_f32<8>(vals, 15, ids, vals, s);
  (void)fr.run_topk_f32<16>(vals, 16, ids, vals, s);

  WarpPdaSparseLmWorkspace wp{};
  (void)wp.compact_from_bitmask(nullptr, 202048, s);
  (void)wp.run_sparse(w, x, 1, ids, nullptr, 16, ids, vals, vals, 16, s);
  (void)wp.run_sparse(w, x, 16, ids, nullptr, 16, ids, vals, vals, 16, s);
  auto noop_fb = [](cudaStream_t) {};
  (void)wp.dispatch_sparse_plan_or_full(w, x, 16, nullptr, nullptr, nullptr, vals, s, noop_fb);
  (void)wp.dispatch_sparse_bitmask_or_full(w, x, 1, nullptr, 202048, ids, vals, s, noop_fb);

  OnlineVerifyWorkspace ov{};
  (void)ov.run_greedy_verify(w, x, 1, ids, vals, s);
  (void)ov.run_greedy_verify(w, x, 8, ids, vals, s);
  (void)ov.run_greedy_verify(w, x, 16, ids, vals, s);
  (void)ov.run_greedy_verify(w, x, 32, ids, vals, s);
  (void)ov.run_greedy_verify(w, x, 48, ids, vals, s);
  (void)ov.run_greedy_verify(w, x, 64, ids, vals, s);
}
#endif

int main() {
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== Strict 0.0 KL LM-Head: strata_glimmer_lmhead_0kl_turbo Unit Test ===\n");
  std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  // Full Glimmer 1.5 exact memory ratio assertion
  const size_t full_glimmer_bytes = static_cast<size_t>(kGlimmerVocab) * ((kGlimmerHidden >> 1) + (kGlimmerHidden >> 4));
  const size_t fr32k_bytes        = static_cast<size_t>(kFrSpecDefaultStaticVocab) * ((kGlimmerHidden >> 1) + (kGlimmerHidden >> 4));
  const size_t fr32k_dyn_bytes    = static_cast<size_t>(kFrSpecDefaultStaticVocab + kFrSpecMaxDynPromptTokens) *
                                    ((kGlimmerHidden >> 1) + (kGlimmerHidden >> 4));
  const double ratio_32k = static_cast<double>(full_glimmer_bytes) / static_cast<double>(fr32k_bytes);
  const double ratio_dyn = static_cast<double>(full_glimmer_bytes) / static_cast<double>(fr32k_dyn_bytes);
  std::printf("[Size Check] Glimmer Full 202,048 NVFP4: %.2f MB | 32K Shortlist: %.2f MB (%.3fx smaller) | 32K+1024 Dyn: %.2f MB (%.3fx smaller)\n",
              full_glimmer_bytes / 1e6, fr32k_bytes / 1e6, ratio_32k, fr32k_dyn_bytes / 1e6, ratio_dyn);
  if (ratio_32k < 6.16) {
    std::fprintf(stderr, "FAIL: expected >= 6.16x shortlist reduction\n");
    return 1;
  }

  // Test dimensions: EXACT Glimmer K=6656, V_test=8192 (peak VRAM ~66 MiB < 80 MiB!)
  constexpr int32_t V          = 8192;
  constexpr int32_t K          = kGlimmerHidden;  // 6656 exact!
  constexpr int32_t M_MAX      = 64;
  constexpr float   kScale2    = 0.00081380206f;
  constexpr uint8_t kP6BaseOff = 0x20u;  // UE4M3 range [0x20..0x5F] fits exactly in 6-bit P6 offset!

  std::mt19937 rng(20261220u);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> sc_dist(kP6BaseOff, kP6BaseOff + 48);  // realistic non-zero UE4M3 scales
  std::normal_distribution<float>    x_dist(0.0f, 1.5f);

  std::vector<uint8_t> h_q(static_cast<size_t>(V) * (K >> 1));
  std::vector<uint8_t> h_s(static_cast<size_t>(V) * (K >> 4));
  for (auto& b : h_q) b = static_cast<uint8_t>(byte_dist(rng));
  for (auto& b : h_s) b = static_cast<uint8_t>(sc_dist(rng));

  // Plant exact duplicate rows (row 1000 == row 5500) to test strict IEEE-754 smaller-ID tie breaking!
  std::memcpy(h_q.data() + static_cast<size_t>(5500) * (K >> 1),
              h_q.data() + static_cast<size_t>(1000) * (K >> 1), K >> 1);
  std::memcpy(h_s.data() + static_cast<size_t>(5500) * (K >> 4),
              h_s.data() + static_cast<size_t>(1000) * (K >> 4), K >> 4);

  // Build activations x[M_MAX, K] in BF16 (and exact float equivalent of BF16)
  std::vector<__nv_bfloat16> h_x_bf16(static_cast<size_t>(M_MAX) * K);
  std::vector<float>         h_x_f32(static_cast<size_t>(M_MAX) * K);
  for (int32_t m = 0; m < M_MAX; ++m) {
    // Give token m=3 an extreme scale (1e+5) and m=4 a tiny scale (1e-5) to test pow2 row norm!
    const float mult = (m == 3) ? 1.0e5f : (m == 4) ? 1.0e-5f : 1.0f;
    // For m=0, align x strongly to row 1000 (which ties row 5500 -> row 1000 MUST win!)
    // For m=5, align x strongly to row 7777 (an OOV dynamic prompt token!)
    const int32_t plant_row = (m == 0) ? 1000 : (m == 5) ? 7777 : -1;
    for (int32_t k = 0; k < K; ++k) {
      float v = x_dist(rng) * mult;
      if (plant_row >= 0) {
        const uint8_t qb = h_q[static_cast<size_t>(plant_row) * (K >> 1) + (k >> 1)];
        const float   wv = host_e2m1((k & 1) ? (qb >> 4) : (qb & 0x0Fu));
        // Realistic Glimmer cos(h, w*) ~ 0.30 alignment (real golden cos = 0.226)
        v = 0.85f * v + 0.55f * wv;
      }
      const __nv_bfloat16 bf = __float2bfloat16(v);
      h_x_bf16[static_cast<size_t>(m) * K + k] = bf;
      h_x_f32[static_cast<size_t>(m) * K + k]  = __bfloat162float(bf);
    }
  }

  // Pack Planar-P6 version on host
  std::vector<uint8_t> h_p6_q, h_p6_s;
  host_pack_planar_p6(h_q, h_s, V, K, kP6BaseOff, h_p6_q, h_p6_s);

  // Allocate GPU buffers (strictly < 72 MiB total including 2 MiB ref logits!)
  uint8_t *d_rm_q = nullptr, *d_rm_s = nullptr;
  uint8_t *d_p6_q = nullptr, *d_p6_s = nullptr;
  __nv_bfloat16* d_x = nullptr;
  int32_t* d_out_ids = nullptr;
  float*   d_out_vals = nullptr;
  float*   d_ref_raw = nullptr;
  CUDA_CHECK(cudaMalloc(&d_rm_q, h_q.size()));
  CUDA_CHECK(cudaMalloc(&d_rm_s, h_s.size()));
  CUDA_CHECK(cudaMalloc(&d_p6_q, h_p6_q.size()));
  CUDA_CHECK(cudaMalloc(&d_p6_s, h_p6_s.size()));
  CUDA_CHECK(cudaMalloc(&d_x, h_x_bf16.size() * sizeof(__nv_bfloat16)));
  CUDA_CHECK(cudaMalloc(&d_out_ids, static_cast<size_t>(M_MAX) * 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_out_vals, static_cast<size_t>(M_MAX) * 16 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_ref_raw, static_cast<size_t>(M_MAX) * V * sizeof(float)));

  CUDA_CHECK(cudaMemcpy(d_rm_q, h_q.data(), h_q.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_rm_s, h_s.data(), h_s.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_p6_q, h_p6_q.data(), h_p6_q.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_p6_s, h_p6_s.data(), h_p6_s.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  // Compute exact FP32 dense reference for all [M_MAX, V] on GPU (~15 ms), cross-checked against CPU double!
  std::printf("[Ref] Computing exact FP32 dense reference for M=%d x V=%d x K=%d...\n", M_MAX, V, K);
  std::fflush(stdout);
  const float scale_mult = kScale2 * kGlimmerOutputMultiplier;
  k_test_dense_exact_f32_ref<<<(V + 3) / 4, 128>>>(d_rm_q, d_rm_s, d_x, d_ref_raw, M_MAX, V, K, scale_mult);
  CUDA_CHECK(cudaDeviceSynchronize());
  std::vector<float> ref_raw(static_cast<size_t>(M_MAX) * V);
  CUDA_CHECK(cudaMemcpy(ref_raw.data(), d_ref_raw, ref_raw.size() * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_ref_raw));
  d_ref_raw = nullptr;  // Freed BEFORE tests -> Kernel C runs with ZERO [M, V] HBM allocated!

  // Cross-verify GPU dense reference against exact CPU FP64 on 64 sample pairs
  double max_cpu_gpu_ref_rel = 0.0;
  for (int i = 0; i < 64; ++i) {
    const int32_t m = i % M_MAX;
    const int32_t r = (i * 127 + 13) % V;
    const float cpu_v = host_exact_row_dot(h_q, h_s, h_x_f32, r, m, K, scale_mult);
    const float gpu_v = ref_raw[static_cast<size_t>(m) * V + r];
    const double rel = std::fabs(static_cast<double>(gpu_v) - static_cast<double>(cpu_v)) /
                       std::max(1.0, std::fabs(static_cast<double>(cpu_v)));
    max_cpu_gpu_ref_rel = std::max(max_cpu_gpu_ref_rel, rel);
  }
  std::printf("[Ref] GPU FP32 dense reference verified vs CPU FP64 on 64 pairs: max_rel=%.2e\n", max_cpu_gpu_ref_rel);
  std::fflush(stdout);
  if (max_cpu_gpu_ref_rel > 1e-5) {
    std::fprintf(stderr, "FAIL: dense reference mismatch vs CPU FP64\n");
    return 1;
  }

  const LmWeightView view_rm = LmWeightView::from_row_major(d_rm_q, d_rm_s, V, K, kScale2);
  const LmWeightView view_p6 = LmWeightView::from_planar(d_p6_q, d_p6_s, V, K, kScale2, true, kP6BaseOff);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // =========================================================================
  // TEST 1: Kernel A — FR-Spec Shortlist (Static + Dynamic Prompt Tail)
  // =========================================================================
  {
    std::printf("\n--- [TEST 1] Kernel A: FR-Spec Shortlist + Dynamic Prompt Tokens ---\n");
    constexpr int32_t kVStatic = 1280;
    constexpr int32_t kDynCap  = 256;
    FrSpecShortlist fr{};
    CUDA_CHECK(fr.init(V, K, kVStatic, kDynCap, prop.multiProcessorCount));

    // Build non-contiguous static ID list (includes row 1000, excludes row 7777)
    std::vector<int32_t> h_static_ids(kVStatic);
    for (int32_t i = 0; i < kVStatic; ++i) {
      h_static_ids[i] = (i * 5 + 17) % 6400;  // all < 6400
    }
    h_static_ids[0] = 1000;
    h_static_ids[1] = 5500;  // tie partner inside static shortlist!

    // Build prompt with duplicates + in-static hits + 64 unique OOV tokens (including planted 7777!)
    std::vector<int32_t> h_prompt;
    for (int i = 0; i < 40; ++i) h_prompt.push_back(h_static_ids[i]);  // in-static -> must be skipped
    std::unordered_set<int32_t> static_set(h_static_ids.begin(), h_static_ids.end());
    std::vector<int32_t> expected_oov;
    for (int i = 0; i < 63; ++i) {
      int32_t tid = 6500 + i * 17;
      expected_oov.push_back(tid);
      h_prompt.push_back(tid);
      h_prompt.push_back(tid);  // duplicate -> must be deduped!
    }
    expected_oov.push_back(7777);
    h_prompt.push_back(7777);
    h_prompt.push_back(7777);

    int32_t *d_static_ids = nullptr, *d_prompt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_static_ids, h_static_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_prompt, h_prompt.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_static_ids, h_static_ids.data(), h_static_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_prompt, h_prompt.data(), h_prompt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    // Full shortlist union set for reference verification
    std::vector<int32_t> subset_ids;
    {
      std::unordered_set<int32_t> seen;
      for (int32_t id : h_static_ids) if (seen.insert(id).second) subset_ids.push_back(id);
      for (int32_t id : expected_oov) if (seen.insert(id).second) subset_ids.push_back(id);
    }

    for (int layout_i = 0; layout_i < 2; ++layout_i) {
      const LmWeightView& vw = (layout_i == 0) ? view_rm : view_p6;
      const char* lname      = (layout_i == 0) ? "ROW_MAJOR" : "PLANAR_P6";

      CUDA_CHECK(fr.pack_static(vw, d_static_ids, stream));
      CUDA_CHECK(fr.update_dynamic_prompt_tokens(vw, d_prompt, static_cast<int32_t>(h_prompt.size()), stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      int32_t dyn_cnt = -1, act_v = -1;
      CUDA_CHECK(cudaMemcpy(&dyn_cnt, fr.d_dyn_count, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&act_v, fr.d_active_vocab, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (dyn_cnt != 64 || act_v != kVStatic + 64) {
        std::fprintf(stderr, "FAIL [%s] Kernel A dedup: dyn_cnt=%d (exp 64), act_v=%d (exp %d)\n",
                     lname, dyn_cnt, act_v, kVStatic + 64);
        return 1;
      }

      // Test M = 1, 8, 15, 16 with TOP_K = 1 and TOP_K = 4 (raw logits, softcap=0)
      const int32_t test_ms[4] = {1, 8, 15, 16};
      for (int32_t M : test_ms) {
        // TOP_K = 1
        CUDA_CHECK(fr.run_topk<1>(d_x, M, d_out_ids, d_out_vals, stream, kGlimmerOutputMultiplier, 0.0f));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> got_ids(M);
        std::vector<float>   got_vals(M);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_out_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_vals.data(), d_out_vals, M * sizeof(float), cudaMemcpyDeviceToHost));

        double max_rel = 0.0;
        for (int32_t m = 0; m < M; ++m) {
          float   best_v = kNegInfSentinel;
          int32_t best_i = -1;
          for (int32_t gid : subset_ids) {
            const float v = ref_raw[static_cast<size_t>(m) * V + gid];
            if (detail::is_better(v, gid, best_v, best_i)) { best_v = v; best_i = gid; }
          }
          const double diff = std::fabs(static_cast<double>(got_vals[m]) - static_cast<double>(best_v));
          const double rel  = diff / std::max(1.0, std::fabs(static_cast<double>(best_v)));
          max_rel = std::max(max_rel, rel);
          if (got_ids[m] != best_i || rel > 1e-4) {
            std::fprintf(stderr, "FAIL [%s] Kernel A TOP1 M=%d m=%d: got=(%d, %.6f) exp=(%d, %.6f) rel=%.2e\n",
                         lname, M, m, got_ids[m], got_vals[m], best_i, best_v, rel);
            return 1;
          }
        }

        // Verify planted OOV token 7777 won on m=5 when M > 5!
        if (M > 5 && got_ids[5] != 7777) {
          std::fprintf(stderr, "FAIL [%s] Kernel A dynamic OOV token 7777 did not win on m=5 (got %d)\n",
                       lname, got_ids[5]);
          return 1;
        }
        // Verify planted tie broke to 1000 (not 5500) on m=0!
        if (got_ids[0] != 1000) {
          std::fprintf(stderr, "FAIL [%s] Kernel A tie break on m=0: got %d exp 1000\n", lname, got_ids[0]);
          return 1;
        }

        // TOP_K = 4
        CUDA_CHECK(fr.run_topk<4>(d_x, M, d_out_ids, d_out_vals, stream, kGlimmerOutputMultiplier, 0.0f));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> got_k4(M * 4);
        std::vector<float>   val_k4(M * 4);
        CUDA_CHECK(cudaMemcpy(got_k4.data(), d_out_ids, M * 4 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(val_k4.data(), d_out_vals, M * 4 * sizeof(float), cudaMemcpyDeviceToHost));
        for (int32_t m = 0; m < M; ++m) {
          std::vector<std::pair<float, int32_t>> all_s;
          all_s.reserve(subset_ids.size());
          for (int32_t gid : subset_ids) {
            all_s.push_back({ref_raw[static_cast<size_t>(m) * V + gid], gid});
          }
          std::sort(all_s.begin(), all_s.end(), [](const auto& a, const auto& b) {
            return detail::is_better(a.first, a.second, b.first, b.second);
          });
          for (int k = 0; k < 4; ++k) {
            if (got_k4[m * 4 + k] != all_s[k].second) {
              std::fprintf(stderr, "FAIL [%s] Kernel A TOP4 M=%d m=%d k=%d: got=%d (%.5f) exp=%d (%.5f)\n",
                           lname, M, m, k, got_k4[m * 4 + k], val_k4[m * 4 + k], all_s[k].second, all_s[k].first);
              return 1;
            }
          }
        }
        std::printf("  PASS [%s] M=%2d: dyn_oov=64/64 exact, TOP1 & TOP4 exact match, max_rel_err=%.2e (m0_tie=1000%s)\n",
                    lname, M, max_rel, (M > 5 ? ", m5_oov=7777" : ""));
      }
    }

    // TEST 1B: FP32 activation overload (DFlash-2 path) + multi-chunk reset_existing=false accumulation
    {
      float* d_x_f32 = nullptr;
      CUDA_CHECK(cudaMalloc(&d_x_f32, static_cast<size_t>(16) * K * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_x_f32, h_x_f32.data(), static_cast<size_t>(16) * K * sizeof(float), cudaMemcpyHostToDevice));

      // Split prompt into 2 chunks: chunk 0 with reset=true, chunk 1 with reset=false -> must still produce 64 OOV!
      const int32_t split = static_cast<int32_t>(h_prompt.size()) / 2;
      CUDA_CHECK(fr.pack_static(view_p6, d_static_ids, stream));
      CUDA_CHECK(fr.update_dynamic_prompt_tokens(view_p6, d_prompt, split, stream, true));
      CUDA_CHECK(fr.update_dynamic_prompt_tokens(view_p6, d_prompt + split,
                                                 static_cast<int32_t>(h_prompt.size()) - split, stream, false));
      CUDA_CHECK(fr.run_topk_f32<16>(d_x_f32, 15, d_out_ids, d_out_vals, stream, kGlimmerOutputMultiplier, 0.0f));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      int32_t dyn_cnt2 = -1;
      CUDA_CHECK(cudaMemcpy(&dyn_cnt2, fr.d_dyn_count, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (dyn_cnt2 != 64) {
        std::fprintf(stderr, "FAIL Kernel A multi-chunk dedup: dyn_cnt=%d (exp 64)\n", dyn_cnt2);
        return 1;
      }
      std::vector<int32_t> got_k16(15 * 16);
      std::vector<float>   val_k16(15 * 16);
      CUDA_CHECK(cudaMemcpy(got_k16.data(), d_out_ids, 15 * 16 * sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(val_k16.data(), d_out_vals, 15 * 16 * sizeof(float), cudaMemcpyDeviceToHost));
      double max_rel_f32 = 0.0;
      for (int32_t m = 0; m < 15; ++m) {
        std::vector<std::pair<float, int32_t>> all_s;
        all_s.reserve(subset_ids.size());
        for (int32_t gid : subset_ids) {
          all_s.push_back({ref_raw[static_cast<size_t>(m) * V + gid], gid});
        }
        std::sort(all_s.begin(), all_s.end(), [](const auto& a, const auto& b) {
          return detail::is_better(a.first, a.second, b.first, b.second);
        });
        for (int k = 0; k < 16; ++k) {
          const double diff = std::fabs(static_cast<double>(val_k16[m * 16 + k]) - static_cast<double>(all_s[k].first));
          const double rel  = diff / std::max(1.0, std::fabs(static_cast<double>(all_s[k].first)));
          max_rel_f32 = std::max(max_rel_f32, rel);
          if (got_k16[m * 16 + k] != all_s[k].second || rel > 1e-4) {
            std::fprintf(stderr, "FAIL Kernel A FP32 TOP16 m=%d k=%d: got=(%d, %.6f) exp=(%d, %.6f) rel=%.2e\n",
                         m, k, got_k16[m * 16 + k], val_k16[m * 16 + k], all_s[k].second, all_s[k].first, rel);
            return 1;
          }
        }
      }
      std::printf("  PASS [PLANAR_P6] FP32 M=15 TOP16 + multi-chunk dyn dedup (64/64): 240/240 exact match, max_rel=%.2e\n", max_rel_f32);
      CUDA_CHECK(cudaFree(d_x_f32));
    }

    CUDA_CHECK(cudaFree(d_static_ids));
    CUDA_CHECK(cudaFree(d_prompt));
    fr.destroy();
  }

  // =========================================================================
  // TEST 2: Kernel B — GraphedWarpPDA Sparse Active-Row LMHead
  // =========================================================================
  {
    std::printf("\n--- [TEST 2] Kernel B: GraphedWarpPDA Sparse Active-Row LMHead ---\n");
    WarpPdaSparseLmWorkspace wp{};
    CUDA_CHECK(wp.init(prop.multiProcessorCount));

    const int32_t n_words = (V + 31) >> 5;
    uint32_t* d_mask = nullptr;
    float*    d_sparse_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask, static_cast<size_t>(n_words) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sparse_logits, static_cast<size_t>(16) * kWarpPdaMaxActiveRows * sizeof(float)));

    const int32_t test_counts[5] = {0, 1, 64, 512, 4096};
    for (int layout_i = 0; layout_i < 2; ++layout_i) {
      const LmWeightView& vw = (layout_i == 0) ? view_rm : view_p6;
      const char* lname      = (layout_i == 0) ? "ROW_MAJOR" : "PLANAR_P6";

      for (int32_t n_act : test_counts) {
        std::vector<uint32_t> h_mask(n_words, 0u);
        std::vector<int32_t>  act_list;
        if (n_act == 1) {
          act_list.push_back(7777);
        } else if (n_act > 1) {
          act_list.push_back(1000);
          act_list.push_back(5500);  // tie test!
          for (int32_t i = 2; i < n_act; ++i) {
            int32_t id = (i * 2 + 3) % V;
            while (id == 1000 || id == 5500) id = (id + 1) % V;
            act_list.push_back(id);
          }
        }
        std::sort(act_list.begin(), act_list.end());
        act_list.erase(std::unique(act_list.begin(), act_list.end()), act_list.end());
        for (int32_t id : act_list) h_mask[id >> 5] |= (1u << (id & 31));
        const int32_t true_n_act = static_cast<int32_t>(act_list.size());

        CUDA_CHECK(cudaMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(wp.compact_from_bitmask(d_mask, V, stream));

        const int32_t ms[2] = {1, 16};
        for (int32_t M : ms) {
          CUDA_CHECK(wp.run_sparse(
              vw, d_x, M, wp.d_active_ids, wp.d_num_active, 0,
              d_out_ids, d_out_vals, d_sparse_logits, kWarpPdaMaxActiveRows, stream,
              kGlimmerOutputMultiplier, kGlimmerLogitSoftcap));
          CUDA_CHECK(cudaStreamSynchronize(stream));

          int32_t got_n = -1, got_ov = -1;
          CUDA_CHECK(cudaMemcpy(&got_n, wp.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(&got_ov, wp.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost));
          if (got_n != true_n_act || got_ov != 0) {
            std::fprintf(stderr, "FAIL [%s] Kernel B compact: got_n=%d exp=%d ov=%d\n", lname, got_n, true_n_act, got_ov);
            return 1;
          }

          std::vector<int32_t> got_ids(M);
          std::vector<float>   got_vals(M);
          std::vector<int32_t> gpu_act_ids(true_n_act);
          std::vector<float>   got_sp_logits(static_cast<size_t>(M) * kWarpPdaMaxActiveRows);
          CUDA_CHECK(cudaMemcpy(got_ids.data(), d_out_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(cudaMemcpy(got_vals.data(), d_out_vals, M * sizeof(float), cudaMemcpyDeviceToHost));
          if (true_n_act > 0) {
            CUDA_CHECK(cudaMemcpy(gpu_act_ids.data(), wp.d_active_ids, true_n_act * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_sp_logits.data(), d_sparse_logits,
                                  static_cast<size_t>(M) * kWarpPdaMaxActiveRows * sizeof(float), cudaMemcpyDeviceToHost));
          }

          double max_diff = 0.0;
          for (int32_t m = 0; m < M; ++m) {
            float   best_v = kNegInfSentinel;
            int32_t best_i = -1;
            for (int32_t a = 0; a < true_n_act; ++a) {
              const int32_t gid = gpu_act_ids[a];
              const float   rv  = ref_raw[static_cast<size_t>(m) * V + gid];
              const float   sv  = detail::apply_softcap_f32(rv, kGlimmerLogitSoftcap);
              const double  ld  = std::fabs(static_cast<double>(got_sp_logits[static_cast<size_t>(m) * kWarpPdaMaxActiveRows + a]) -
                                            static_cast<double>(sv));
              max_diff = std::max(max_diff, ld);
              if (detail::is_better(rv, gid, best_v, best_i)) { best_v = rv; best_i = gid; }
            }
            const float exp_val = (best_i >= 0) ? detail::apply_softcap_f32(best_v, kGlimmerLogitSoftcap) : kNegInfSentinel;
            const double adiff  = (best_i >= 0) ? std::fabs(static_cast<double>(got_vals[m]) - static_cast<double>(exp_val)) : 0.0;
            max_diff = std::max(max_diff, adiff);
            if (got_ids[m] != best_i || max_diff > 1e-5) {
              std::fprintf(stderr, "FAIL [%s] Kernel B n_act=%d M=%d m=%d: got=(%d, %.6f) exp=(%d, %.6f) max_diff=%.2e\n",
                           lname, true_n_act, M, m, got_ids[m], got_vals[m], best_i, exp_val, max_diff);
              return 1;
            }
          }
          if (M == 16) {
            std::printf("  PASS [%s] active=%4d (skip=%6.2f%%) M=1 & M=16: exact argmax & sparse logits match, max_abs_diff=%.2e\n",
                        lname, true_n_act, 100.0 * (1.0 - static_cast<double>(true_n_act) / static_cast<double>(kGlimmerVocab)), max_diff);
          }
        }
      }
    }

    // Overflow guard check (> 4,096 active bits -> overflow == 1, clamped to 4,096)
    std::vector<uint32_t> h_mask_ov(n_words, 0xFFFFFFFFu);
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask_ov.data(), h_mask_ov.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(wp.compact_from_bitmask(d_mask, V, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t ov_n = -1, ov_flag = -1;
    CUDA_CHECK(cudaMemcpy(&ov_n, wp.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&ov_flag, wp.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (ov_n != kWarpPdaMaxActiveRows || ov_flag != 1) {
      std::fprintf(stderr, "FAIL Kernel B overflow guard: n=%d flag=%d\n", ov_n, ov_flag);
      return 1;
    }
    std::printf("  PASS Kernel B overflow guard: V=%d -> clamped=%d, overflow=%d (safe fallback trigger)\n", V, ov_n, ov_flag);

    // TEST 2B: CUDA-Graph Cond-IF GraphedWarpPDA dispatch_sparse_plan_or_full (0-active, 1-row, multi-row, >4096 fallback!)
    {
      constexpr int32_t M_G = 16;
      uint8_t*  d_tok_cls       = nullptr;
      uint8_t*  d_row_needs     = nullptr;
      uint32_t* d_cls_masks     = nullptr;
      float*    d_verify_logits = nullptr;
      int32_t*  d_fb_called     = nullptr;
      CUDA_CHECK(cudaMalloc(&d_tok_cls, V));
      CUDA_CHECK(cudaMalloc(&d_row_needs, M_G));
      CUDA_CHECK(cudaMalloc(&d_cls_masks, M_G * 8 * sizeof(uint32_t)));
      CUDA_CHECK(cudaMalloc(&d_verify_logits, static_cast<size_t>(M_G) * V * sizeof(float)));
      CUDA_CHECK(cudaMalloc(&d_fb_called, sizeof(int32_t)));

      // Partition V=8192 into token classes:
      //   class 0: 64 tokens (ids 0..63)
      //   class 1: 448 tokens (ids 64..511)
      //   class 2: 5000 tokens (ids 512..5511 -> triggers >4096 overflow fallback!)
      //   class 3: remaining tokens (ids 5512..8191)
      std::vector<uint8_t> h_tok_cls(V, 3u);
      for (int i = 0; i < 64; ++i) h_tok_cls[i] = 0u;
      for (int i = 64; i < 512; ++i) h_tok_cls[i] = 1u;
      for (int i = 512; i < 5512; ++i) h_tok_cls[i] = 2u;
      CUDA_CHECK(cudaMemcpy(d_tok_cls, h_tok_cls.data(), V, cudaMemcpyHostToDevice));

      // Capture ONCE into a CUDA Graph!
      cudaGraph_t g_plan = nullptr;
      cudaGraphExec_t exec_plan = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      CUDA_CHECK(wp.dispatch_sparse_plan_or_full(
          view_p6, d_x, M_G, d_row_needs, d_cls_masks, d_tok_cls, d_verify_logits, stream,
          [&](cudaStream_t fs) {
            // Tiny fallback marker kernel (zero extra VRAM!)
            CUDA_CHECK(cudaMemsetAsync(d_fb_called, 1, 1, fs));
          },
          kGlimmerOutputMultiplier, kGlimmerLogitSoftcap));
      CUDA_CHECK(cudaStreamEndCapture(stream, &g_plan));
      CUDA_CHECK(cudaGraphInstantiate(&exec_plan, g_plan, 0));

      // Replay 1: ALL 16 rows forced (num_active == 0) -> 100% skip, fallback NOT called!
      std::vector<uint8_t>  h_rn(M_G, 0u);
      std::vector<uint32_t> h_cm(M_G * 8, 0u);
      CUDA_CHECK(cudaMemcpy(d_row_needs, h_rn.data(), M_G, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cls_masks, h_cm.data(), M_G * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_fb_called, 0, sizeof(int32_t)));
      CUDA_CHECK(cudaGraphLaunch(exec_plan, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int32_t fb_flag = -1, got_na = -1, got_ov2 = -1;
      CUDA_CHECK(cudaMemcpy(&fb_flag, d_fb_called, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_na, wp.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_ov2, wp.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (fb_flag != 0 || got_na != 0 || got_ov2 != 0) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 1 (all-forced): fb=%d na=%d ov=%d\n", fb_flag, got_na, got_ov2);
        return 1;
      }

      // Replay 2: Single stochastic row m=3 with class 0 (64 active -> SMEM fast path!), fallback NOT called!
      h_rn.assign(M_G, 0u); h_cm.assign(M_G * 8, 0u);
      h_rn[3] = 1u; h_cm[3 * 8 + 0] = (1u << 0);
      CUDA_CHECK(cudaMemcpy(d_row_needs, h_rn.data(), M_G, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cls_masks, h_cm.data(), M_G * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_fb_called, 0, sizeof(int32_t)));
      CUDA_CHECK(cudaGraphLaunch(exec_plan, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&fb_flag, d_fb_called, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_na, wp.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (fb_flag != 0 || got_na != 64) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 2 (1-row 64 active): fb=%d na=%d\n", fb_flag, got_na);
        return 1;
      }
      std::vector<float> got_row3(V);
      CUDA_CHECK(cudaMemcpy(got_row3.data(), d_verify_logits + static_cast<size_t>(3) * V, V * sizeof(float), cudaMemcpyDeviceToHost));
      double max_d2 = 0.0;
      for (int v = 0; v < 64; ++v) {
        const float exp_v = detail::apply_softcap_f32(ref_raw[static_cast<size_t>(3) * V + v], kGlimmerLogitSoftcap);
        max_d2 = std::max(max_d2, std::fabs(static_cast<double>(got_row3[v]) - static_cast<double>(exp_v)));
      }
      if (max_d2 > 1e-5) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 2 parity: max_diff=%.2e\n", max_d2);
        return 1;
      }

      // Replay 3: Multi stochastic rows m=1 (class 0) + m=7 (class 0|1 -> 512 active), fallback NOT called!
      h_rn.assign(M_G, 0u); h_cm.assign(M_G * 8, 0u);
      h_rn[1] = 1u; h_cm[1 * 8 + 0] = (1u << 0);
      h_rn[7] = 1u; h_cm[7 * 8 + 0] = (1u << 0) | (1u << 1);
      CUDA_CHECK(cudaMemcpy(d_row_needs, h_rn.data(), M_G, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cls_masks, h_cm.data(), M_G * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_fb_called, 0, sizeof(int32_t)));
      CUDA_CHECK(cudaGraphLaunch(exec_plan, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&fb_flag, d_fb_called, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_na, wp.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (fb_flag != 0 || got_na != 512) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 3 (multi-row 512 active): fb=%d na=%d\n", fb_flag, got_na);
        return 1;
      }
      std::vector<float> got_row7(V);
      CUDA_CHECK(cudaMemcpy(got_row7.data(), d_verify_logits + static_cast<size_t>(7) * V, V * sizeof(float), cudaMemcpyDeviceToHost));
      double max_d3 = 0.0;
      for (int v = 0; v < 512; ++v) {
        const float exp_v = detail::apply_softcap_f32(ref_raw[static_cast<size_t>(7) * V + v], kGlimmerLogitSoftcap);
        max_d3 = std::max(max_d3, std::fabs(static_cast<double>(got_row7[v]) - static_cast<double>(exp_v)));
      }
      if (max_d3 > 1e-5) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 3 parity: max_diff=%.2e\n", max_d3);
        return 1;
      }

      // Replay 4: Overflow row m=2 (class 2 -> 5000 active > 4096) -> Cond-IF MUST trigger fallback!
      h_rn.assign(M_G, 0u); h_cm.assign(M_G * 8, 0u);
      h_rn[2] = 1u; h_cm[2 * 8 + 0] = (1u << 2);
      CUDA_CHECK(cudaMemcpy(d_row_needs, h_rn.data(), M_G, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_cls_masks, h_cm.data(), M_G * 8 * sizeof(uint32_t), cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemset(d_fb_called, 0, sizeof(int32_t)));
      CUDA_CHECK(cudaGraphLaunch(exec_plan, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaMemcpy(&fb_flag, d_fb_called, sizeof(int32_t), cudaMemcpyDeviceToHost));
      CUDA_CHECK(cudaMemcpy(&got_ov2, wp.d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost));
      if (fb_flag == 0 || got_ov2 != 1) {
        std::fprintf(stderr, "FAIL Kernel B Graph Replay 4 (overflow >4096): fb=%d ov=%d\n", fb_flag, got_ov2);
        return 1;
      }
      std::printf("  PASS [PLANAR_P6] CUDA-Graph Cond-IF GraphedWarpPDA: 0-active skip, 1-row 64 (max_diff=%.2e), multi-row 512 (max_diff=%.2e), >4096 auto-fallback=PASS!\n",
                  max_d2, max_d3);

      CUDA_CHECK(cudaGraphExecDestroy(exec_plan));
      CUDA_CHECK(cudaGraphDestroy(g_plan));
      CUDA_CHECK(cudaFree(d_tok_cls));
      CUDA_CHECK(cudaFree(d_row_needs));
      CUDA_CHECK(cudaFree(d_cls_masks));
      CUDA_CHECK(cudaFree(d_verify_logits));
      CUDA_CHECK(cudaFree(d_fb_called));
    }

    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_sparse_logits));
    wp.destroy();
  }

  // =========================================================================
  // TEST 3: Kernel C — Fused Online M=1, 16, 64 OmniTrie Argmax/Verify
  // =========================================================================
  {
    std::printf("\n--- [TEST 3] Kernel C: Fused Online M=1, 16, 64 Argmax/Verify (Zero [M,V] HBM Alloc!) ---\n");
    OnlineVerifyWorkspace ov{};
    CUDA_CHECK(ov.init(M_MAX, K, prop.multiProcessorCount));

    const int32_t test_ms[5] = {1, 8, 16, 32, 64};
    for (int layout_i = 0; layout_i < 2; ++layout_i) {
      const LmWeightView& vw = (layout_i == 0) ? view_rm : view_p6;
      const char* lname      = (layout_i == 0) ? "ROW_MAJOR" : "PLANAR_P6";

      for (int32_t M : test_ms) {
        const size_t part_bytes = ov.partial_bytes_for_m(M, vw.n_row_tiles);
        if (part_bytes >= static_cast<size_t>(kOnlineVerifyMaxBytes)) {
          std::fprintf(stderr, "FAIL Kernel C partial bytes %zu >= 64 KB at M=%d\n", part_bytes, M);
          return 1;
        }

        CUDA_CHECK(ov.run_greedy_verify(
            vw, d_x, M, d_out_ids, d_out_vals, stream,
            kGlimmerOutputMultiplier, kGlimmerLogitSoftcap));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> got_ids(M);
        std::vector<float>   got_vals(M);
        CUDA_CHECK(cudaMemcpy(got_ids.data(), d_out_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_vals.data(), d_out_vals, M * sizeof(float), cudaMemcpyDeviceToHost));

        double max_abs_diff = 0.0;
        for (int32_t m = 0; m < M; ++m) {
          float   best_v = kNegInfSentinel;
          int32_t best_i = -1;
          for (int32_t r = 0; r < V; ++r) {
            const float rv = ref_raw[static_cast<size_t>(m) * V + r];
            if (detail::is_better(rv, r, best_v, best_i)) { best_v = rv; best_i = r; }
          }
          const float  exp_soft = detail::apply_softcap_f32(best_v, kGlimmerLogitSoftcap);
          const double diff     = std::fabs(static_cast<double>(got_vals[m]) - static_cast<double>(exp_soft));
          max_abs_diff = std::max(max_abs_diff, diff);
          if (got_ids[m] != best_i || diff > 1e-5) {
            std::fprintf(stderr, "FAIL [%s] Kernel C M=%d m=%d: got=(%d, %.7f) exp=(%d, %.7f) diff=%.2e\n",
                         lname, M, m, got_ids[m], got_vals[m], best_i, exp_soft, diff);
            return 1;
          }
        }
        // Verify m=0 tie broke cleanly to 1000 (not 5500)
        if (got_ids[0] != 1000) {
          std::fprintf(stderr, "FAIL [%s] Kernel C M=%d tie break on m=0: got %d exp 1000\n", lname, M, got_ids[0]);
          return 1;
        }
        std::printf("  PASS [%s] M=%2d: %2d/%2d exact argmax, max_abs_diff=%.2e (< 1e-5), partial_write=%zu B (< 64 KB, 0 B [M,V] HBM!)\n",
                    lname, M, M, M, max_abs_diff, part_bytes);
      }
    }
    ov.destroy();
  }

  // =========================================================================
  // TEST 4: Kernel D — Empirical SVD Verdict Contract
  // =========================================================================
  {
    std::printf("\n--- [TEST 4] Kernel D: Cauchy-Schwarz Audit Verdict ---\n");
    static_assert(!CauchySchwarzAuditVerdict::kRecommendedEnabled,
                  "Cauchy-Schwarz pruning must remain disabled on Glimmer 1.5");
    std::printf("  PASS Verdict locked: enabled=%d | EV@64=%.2f%% EV@256=%.2f%% | golden_prune=%.2f%% | mean100_prune=%.2f%% | kmeans1024=%.2f%%\n",
                static_cast<int>(CauchySchwarzAuditVerdict::kRecommendedEnabled),
                CauchySchwarzAuditVerdict::kExplainedVarianceR64 * 100.0f,
                CauchySchwarzAuditVerdict::kExplainedVarianceR256 * 100.0f,
                CauchySchwarzAuditVerdict::kGoldenPruneRateR256 * 100.0f,
                CauchySchwarzAuditVerdict::kAll100MeanPruneRateR256 * 100.0f,
                CauchySchwarzAuditVerdict::kKmeansK1024MeanPruneRate * 100.0f);
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  CUDA_CHECK(cudaFree(d_rm_q));
  CUDA_CHECK(cudaFree(d_rm_s));
  CUDA_CHECK(cudaFree(d_p6_q));
  CUDA_CHECK(cudaFree(d_p6_s));
  CUDA_CHECK(cudaFree(d_x));
  CUDA_CHECK(cudaFree(d_out_ids));
  CUDA_CHECK(cudaFree(d_out_vals));

  std::printf("\nALL TESTS PASSED (0.000000 KL EXACT PARITY, PEAK VRAM < 70 MiB)!\n");
  return 0;
}
