// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// Comprehensive Verification & Benchmark Suite for Wave 4-N1:
//   1. `glimmer_lm_cert::` (`SLMC01` Exact 0.000000 KL Cauchy-Schwarz LM-Head Skip,
//      r=32 & r=64, M=1..64, Multi-Seed, Prefix-Only Spec Verify, Cond-IF Graph)
//   2. `glimmer_dynctx::` (ASCII-First Ranked 64K/96K/128K Shortlist + <=1,024
//      Dynamic Context GPU Planar-P6 Pack + Pre-Softcap Margin Cond-IF Guard)
//
// Compile (with 0B spill audit):
//   nvcc -O3 -std=c++17 -gencode=arch=compute_121a,code=sm_121a --use_fast_math \
//        -Xptxas -v -I. -I.. test_glimmer_lm_cert_skip.cu -lcuda -o test_glimmer_lm_cert_skip
// =============================================================================

#include "strata_glimmer_lm_cert_skip.cuh"
#include "strata_glimmer_nvfp4_tc.cuh"
#include "strata_glimmer_tma_fast.cuh"
#include "glimmer_safetensors.h"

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
#include <functional>
#include <numeric>
#include <string>
#include <vector>

#define CHECK_CUDA(expr)                                                                    \
  do {                                                                                      \
    cudaError_t _e = (expr);                                                                \
    if (_e != cudaSuccess) {                                                                \
      std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%d)\n", __FILE__, __LINE__,               \
                   cudaGetErrorString(_e), static_cast<int>(_e));                           \
      std::exit(1);                                                                         \
    }                                                                                       \
  } while (0)

#pragma pack(push, 1)
struct GlimmerGoldenHdr {
  char     magic[8];
  uint32_t version;
  uint32_t flags;
  int32_t  hidden_size;
  int32_t  vocab_size;
  int32_t  num_layers;
  int32_t  n_prompt_tokens;
  int32_t  n_checkpoints;
  int32_t  top_k_logits;
  int32_t  dflash_k;
  int32_t  dflash_anchor_tok;
  int32_t  dflash_selector_topk;
  float    w4a4_static_cos;
  float    w4a4_dynamic_cos;
  uint32_t reserved0;
};
#pragma pack(pop)

// Helper kernel: extract a single dequantized row `v` of `Nvfp4Matrix` into FP32
template <bool P6>
__global__ __launch_bounds__(256)
void k_extract_nvfp4_row_f32(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    int32_t row_v, float* __restrict__ out_f32) {
  extern __shared__ float s_w[];
  const int tid = static_cast<int>(threadIdx.x);
  (void)glimmer_lm_cert::detail::cta_dequant_nvfp4_row_to_smem<P6, false>(
      q_tiles, s_tiles, K, n_k128, n_k256, scale_2, p6_bo, row_v, s_w, tid, 256);
  __syncthreads();
  for (int j = tid; j < K; j += 256) out_f32[j] = s_w[j];
}

// Exhaustive 202K-row soundness check (verifies UB_v(x) >= exact_dot(w_v, x) for EVERY row!)
template <int R, bool P6>
__global__ __launch_bounds__(256)
void k_audit_ub_soundness_all_rows(
    const uint8_t* __restrict__ q_tiles,
    const uint8_t* __restrict__ s_tiles,
    int32_t V, int32_t K, int32_t n_k128, int32_t n_k256,
    float scale_2, uint8_t p6_bo,
    const __half*  __restrict__ d_C,
    const float*   __restrict__ d_R,
    const __half*  __restrict__ d_E,
    const __nv_bfloat16* __restrict__ d_x_bf16,
    const float*   __restrict__ d_p,
    const float*   __restrict__ d_x_norm,
    const float*   __restrict__ d_x_perp,
    int32_t m_idx,
    int32_t*       __restrict__ d_violations,
    float*         __restrict__ d_worst_gap) {
  extern __shared__ float s_x[];
  __shared__ float s_p[R];
  const int tid  = static_cast<int>(threadIdx.x);
  const int wid  = tid >> 5;
  const int lane = tid & 31;

  (void)glimmer_lm_cert::detail::load_x_row_to_smem<glimmer_lm_cert::ActDtype::BF16, false>(
      d_x_bf16, m_idx, K, s_x, tid, 256);
  if (tid < R) s_p[tid] = __ldg(d_p + static_cast<size_t>(m_idx) * R + tid);
  __syncthreads();

  const float xn = __ldg(d_x_norm + m_idx);
  const float xp = __ldg(d_x_perp + m_idx);

  const int v = static_cast<int>(blockIdx.x) * 8 + wid;
  if (v >= V) return;

  const float exact_z = glimmer_lm_cert::detail::warp_dot_glimmer_nvfp4_row<P6, false>(
      q_tiles, s_tiles, K, n_k128, n_k256, scale_2, p6_bo, v, s_x, lane);

  if (lane == 0) {
    float dot_cp = 0.0f;
    const __half* cv = d_C + static_cast<size_t>(v) * R;
    #pragma unroll 1
    for (int k = 0; k < R; ++k) {
      dot_cp = fmaf(__half2float(__ldg(cv + k)), s_p[k], dot_cp);
    }
    const float rv  = __ldg(d_R + v);
    const float ev  = __half2float(__ldg(d_E + v));
    const float ub0 = __fmaf_ru(ev, xn, dot_cp);
    const float ub1 = __fmaf_ru(rv, xp, ub0);
    const float ub  = ub1 + fmaf(1e-6f, fabsf(ub1), 1e-6f);
    const float gap = ub - exact_z;
    if (gap < 0.0f) atomicAdd(d_violations, 1);

    int32_t* addr_i = reinterpret_cast<int32_t*>(d_worst_gap);
    int32_t old = *addr_i;
    while (true) {
      const float old_f = __int_as_float(old);
      if (old_f <= gap) break;
      const int32_t prev = atomicCAS(addr_i, old, __float_as_int(gap));
      if (prev == old) break;
      old = prev;
    }
  }
}

__global__ __launch_bounds__(32)
void k_inc_counter(int32_t* d_cnt) {
  if (threadIdx.x == 0 && blockIdx.x == 0) atomicAdd(d_cnt, 1);
}

struct BenchStats {
  float min_us = 0.0f;
  float med_us = 0.0f;
};

static BenchStats bench_us(cudaStream_t stream, int warmup, int iters, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  CHECK_CUDA(cudaStreamSynchronize(stream));
  cudaEvent_t e0, e1;
  CHECK_CUDA(cudaEventCreate(&e0));
  CHECK_CUDA(cudaEventCreate(&e1));
  std::vector<float> samples;
  samples.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CHECK_CUDA(cudaEventRecord(e0, stream));
    fn();
    CHECK_CUDA(cudaEventRecord(e1, stream));
    CHECK_CUDA(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms * 1000.0f);
  }
  CHECK_CUDA(cudaEventDestroy(e0));
  CHECK_CUDA(cudaEventDestroy(e1));
  std::sort(samples.begin(), samples.end());
  return {samples.front(), samples[samples.size() / 2]};
}

static std::vector<__nv_bfloat16> f32_to_bf16_vec(const std::vector<float>& src) {
  std::vector<__nv_bfloat16> dst(src.size());
  for (size_t i = 0; i < src.size(); ++i) dst[i] = __float2bfloat16_rn(src[i]);
  return dst;
}

int main(int argc, char** argv) {
  const std::string model_dir =
      (argc > 1) ? std::string(argv[1]) : (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4"));
  const std::string golden_path = model_dir + "/glimmer_golden.bin";
  const std::string tok_path    = model_dir + "/tokenizer.json";

  int failures = 0;
  cudaStream_t stream = nullptr, cap_stream = nullptr;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  CHECK_CUDA(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

  std::printf("===========================================================================\n");
  std::printf("  Wave 4-N1: Muse Glimmer 1.5 SLMC01 (0.0 KL) + DynCtx Verification Suite\n");
  std::printf("  Model: %s\n", model_dir.c_str());
  std::printf("===========================================================================\n\n");

  // ---------------------------------------------------------------------------
  // 1. Load real Muse Glimmer 1.5 `lm_head` (202,048 x 6,656 Planar-P6 NVFP4!)
  // ---------------------------------------------------------------------------
  glimmer::SafetensorsStore st;
  if (!st.open(model_dir)) {
    std::fprintf(stderr, "FATAL: failed to open safetensors in %s\n", model_dir.c_str());
    return 1;
  }
  glimmer::Nvfp4TensorSpec lspec{};
  if (!st.find_nvfp4("lm_head", &lspec)) {
    std::fprintf(stderr, "FATAL: lm_head not found in safetensors\n");
    return 1;
  }
  const int32_t V = static_cast<int32_t>(lspec.rows);
  const int32_t H = static_cast<int32_t>(lspec.cols);
  std::printf("[1] Loaded lm_head spec: V=%d, H=%d, scale_2=%.8g\n", V, H, lspec.scale_2);

  glimmer_tc::Nvfp4Matrix W_lm{};
  CHECK_CUDA(glimmer_tc::repack_single_nvfp4(
      lspec.weight->ptr, lspec.weight_scale->ptr, V, H, lspec.scale_2, 0.0f,
      /*allow_p6=*/true, /*is_w4a4=*/false, &W_lm, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  const auto lm_view = glimmer_lm_cert::GlimmerLmWeightView::from_nvfp4_matrix(W_lm);
  std::printf("    Repacked Planar-P6 lm_head: %.2f MiB (is_p6=%u, p6_bo=%u, ZERO duplicate weights!)\n",
              static_cast<double>(W_lm.total_bytes()) / (1024.0 * 1024.0), W_lm.is_p6, W_lm.p6_base_off);

  glimmer_tc::LmHeadWorkspace lm_ws{};
  glimmer_tma::W4A16Workspace f16_ws{};
  CHECK_CUDA(glimmer_tc::alloc_lm_head_workspace(64, V, 1, &lm_ws));

  // ---------------------------------------------------------------------------
  // 2. Load real golden hidden states (`glimmer_golden.bin`: 16 real + 48 derived = 64!)
  // ---------------------------------------------------------------------------
  std::vector<float>   h_golden_f32(64ull * H, 0.0f);
  std::vector<int32_t> h_dflash_top4(64ull * 4, 0);
  std::vector<int32_t> h_dflash_draft1(64, 0);
  int32_t golden_anchor_tok = 328;
  {
    FILE* gf = std::fopen(golden_path.c_str(), "rb");
    if (!gf) { std::fprintf(stderr, "FATAL: cannot open %s\n", golden_path.c_str()); return 1; }
    GlimmerGoldenHdr gh{};
    if (std::fread(&gh, sizeof(gh), 1, gf) != 1 || std::memcmp(gh.magic, "GLMRGLD1", 8) != 0) {
      std::fprintf(stderr, "FATAL: invalid GLMRGLD1 header\n");
      return 1;
    }
    golden_anchor_tok = gh.dflash_anchor_tok;
    const int32_t T  = gh.n_prompt_tokens;
    const int32_t C  = gh.n_checkpoints;
    const int32_t TK = gh.top_k_logits;
    const int32_t DK = gh.dflash_k;
    const int32_t SK = gh.dflash_selector_topk;

    std::vector<int32_t> prompt(T), meta(C * 2), top64_ids(TK);
    std::vector<float>   ckpts(static_cast<size_t>(C) * H), top64_vals(TK), last_logits(V);
    bool rd = true;
    rd = rd && (std::fread(prompt.data(),      4, T, gf) == static_cast<size_t>(T));
    rd = rd && (std::fread(meta.data(),        4, C * 2, gf) == static_cast<size_t>(C * 2));
    rd = rd && (std::fread(ckpts.data(),       4, static_cast<size_t>(C) * H, gf) == static_cast<size_t>(C) * H);
    rd = rd && (std::fread(top64_ids.data(),   4, TK, gf) == static_cast<size_t>(TK));
    rd = rd && (std::fread(top64_vals.data(),  4, TK, gf) == static_cast<size_t>(TK));
    rd = rd && (std::fread(last_logits.data(), 4, V, gf) == static_cast<size_t>(V));

    std::memcpy(h_golden_f32.data(), ckpts.data() + static_cast<size_t>(C - 1) * H, H * sizeof(float));
    h_dflash_draft1[0] = top64_ids[0];
    for (int s = 0; s < 4; ++s) h_dflash_top4[0 * 4 + s] = top64_ids[s];

    if (rd && (gh.flags & 1u) != 0u && DK >= 15) {
      std::vector<int32_t> raw_arg(DK), sel_tok(DK), top16_ids(static_cast<size_t>(DK) * SK);
      std::vector<float>   sel_p1(DK), top16_vals(static_cast<size_t>(DK) * SK), x_out(static_cast<size_t>(DK) * H);
      rd = rd && (std::fread(raw_arg.data(),    4, DK, gf) == static_cast<size_t>(DK));
      rd = rd && (std::fread(sel_tok.data(),    4, DK, gf) == static_cast<size_t>(DK));
      rd = rd && (std::fread(sel_p1.data(),     4, DK, gf) == static_cast<size_t>(DK));
      rd = rd && (std::fread(top16_ids.data(),  4, static_cast<size_t>(DK) * SK, gf) == static_cast<size_t>(DK) * SK);
      rd = rd && (std::fread(top16_vals.data(), 4, static_cast<size_t>(DK) * SK, gf) == static_cast<size_t>(DK) * SK);
      rd = rd && (std::fread(x_out.data(),      4, static_cast<size_t>(DK) * H, gf) == static_cast<size_t>(DK) * H);
      if (rd) {
        for (int i = 0; i < 15; ++i) {
          std::memcpy(h_golden_f32.data() + static_cast<size_t>(1 + i) * H,
                      x_out.data() + static_cast<size_t>(i) * H, H * sizeof(float));
          h_dflash_draft1[1 + i] = raw_arg[i];
          for (int s = 0; s < 4; ++s) h_dflash_top4[(1 + i) * 4 + s] = top16_ids[i * SK + s];
        }
      }
    }
    std::fclose(gf);

    // Rows 16..20: targeted OOV hidden states ("MER"=66682, 76976, 153830, 168870, 200008)
    float* d_row_tmp = nullptr;
    CHECK_CUDA(cudaMalloc(&d_row_tmp, H * sizeof(float)));
    auto fetch_lm_row = [&](int32_t tok_id, std::vector<float>& dst) {
      dst.resize(H);
      k_extract_nvfp4_row_f32<true><<<1, 256, H * sizeof(float), stream>>>(
          W_lm.q_tiles, W_lm.s_tiles, H, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
          W_lm.uniform_scale_2, W_lm.p6_base_off, tok_id, d_row_tmp);
      CHECK_CUDA(cudaMemcpyAsync(dst.data(), d_row_tmp, H * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
    };

    const int32_t oov_targets[5] = {66682 /*"MER"*/, 76976, 153830, 168870, 200008};
    for (int t = 0; t < 5; ++t) {
      std::vector<float> wrow;
      fetch_lm_row(oov_targets[t], wrow);
      float wnorm2 = 0.0f;
      for (float v : wrow) wnorm2 += v * v;
      const float scale = 80.0f / std::sqrt(std::max(1e-12f, wnorm2));
      for (int j = 0; j < H; ++j) {
        h_golden_f32[static_cast<size_t>(16 + t) * H + j] =
            0.25f * h_golden_f32[j] + scale * wrow[j];
      }
      h_dflash_draft1[16 + t] = oov_targets[t];
      for (int s = 0; s < 4; ++s) h_dflash_top4[(16 + t) * 4 + s] = oov_targets[(t + s) % 5];
    }
    CHECK_CUDA(cudaFree(d_row_tmp));

    for (int r = 21; r < 64; ++r) {
      const int src_a = r % 16;
      const int src_b = (r * 7 + 3) % 16;
      for (int j = 0; j < H; ++j) {
        h_golden_f32[static_cast<size_t>(r) * H + j] =
            0.96f * h_golden_f32[static_cast<size_t>(src_a) * H + j] +
            0.04f * h_golden_f32[static_cast<size_t>(src_b) * H + j];
      }
      h_dflash_draft1[r] = h_dflash_draft1[src_a];
      for (int s = 0; s < 4; ++s) h_dflash_top4[r * 4 + s] = h_dflash_top4[src_a * 4 + s];
    }
  }

  auto h_golden_bf16 = f32_to_bf16_vec(h_golden_f32);
  __nv_bfloat16* d_x_bf16 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_x_bf16, h_golden_bf16.size() * sizeof(__nv_bfloat16)));
  CHECK_CUDA(cudaMemcpyAsync(d_x_bf16, h_golden_bf16.data(),
                             h_golden_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));

  int32_t *d_ref_id = nullptr, *d_got_id = nullptr, *d_acc = nullptr, *d_n_acc = nullptr, *d_bonus = nullptr;
  float   *d_ref_val = nullptr, *d_got_val = nullptr, *d_got_margin = nullptr;
  int32_t *d_draft1 = nullptr, *d_draft4 = nullptr;
  CHECK_CUDA(cudaMalloc(&d_ref_id,     64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_ref_val,    64 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_got_id,     64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_got_val,    64 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_got_margin, 64 * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_acc,        64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_n_acc,      sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_bonus,      sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_draft1,     64 * sizeof(int32_t)));
  CHECK_CUDA(cudaMalloc(&d_draft4,     64 * 4 * sizeof(int32_t)));
  CHECK_CUDA(cudaMemcpyAsync(d_draft1, h_dflash_draft1.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(d_draft4, h_dflash_top4.data(), 64 * 4 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

  glimmer_tma::lm_head_nvfp4_best(
      W_lm, d_x_bf16, 64, &f16_ws, nullptr, d_ref_id, d_ref_val, &lm_ws,
      true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
  std::vector<int32_t> h_ref_id(64);
  std::vector<float>   h_ref_val(64);
  CHECK_CUDA(cudaMemcpyAsync(h_ref_id.data(),  d_ref_id,  64 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaMemcpyAsync(h_ref_val.data(), d_ref_val, 64 * sizeof(float),   cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  std::printf("[2] Full 202K TMA48 Reference (64 rows): row0=%d (%.4f, golden=%d), row16(\"MER\")=%d (%.4f)\n",
              h_ref_id[0], h_ref_val[0], golden_anchor_tok, h_ref_id[16], h_ref_val[16]);
  if (h_ref_id[0] != golden_anchor_tok || h_ref_id[16] != 66682) ++failures;

  BenchStats b_full_m1  = bench_us(stream, 2, 10, [&]() {
    glimmer_tma::lm_head_nvfp4_best(W_lm, d_x_bf16, 1, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                                    true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
  });
  BenchStats b_full_m16 = bench_us(stream, 2, 10, [&]() {
    glimmer_tma::lm_head_nvfp4_best(W_lm, d_x_bf16, 16, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                                    true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
  });
  BenchStats b_full_m64 = bench_us(stream, 2, 10, [&]() {
    glimmer_tma::lm_head_nvfp4_best(W_lm, d_x_bf16, 64, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                                    true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
  });
  std::printf("    Full 202K TMA48 Baseline (min/med): M=1 %.1f/%.1f us | M=16 %.1f/%.1f us | M=64 %.1f/%.1f us\n\n",
              b_full_m1.min_us, b_full_m1.med_us,
              b_full_m16.min_us, b_full_m16.med_us,
              b_full_m64.min_us, b_full_m64.med_us);

  // ---------------------------------------------------------------------------
  // 3. Test SLMC01 for BOTH r=32 (~14.3 MiB) AND r=64 (~27.5 MiB)
  // ---------------------------------------------------------------------------
  for (int32_t rank : {32, 64}) {
    std::printf("=== [3.%d] SLMC01 Exact 0.000000 KL Cauchy-Schwarz Skip (r=%d) ===\n", rank, rank);
    const std::string cache_path = (rank == 32) ? "/tmp/glimmer_test_r32.slmc01" : "/tmp/glimmer_test_r64.slmc01";
    glimmer_lm_cert::GlimmerLmCertSketch sk;
    auto t0 = std::chrono::steady_clock::now();
    bool loaded_cached = sk.load(cache_path, 64, 128);
    if (!loaded_cached) {
      if (!sk.build_from_nvfp4_weights_gpu(lm_view, rank, /*n_power_iters=*/2, /*oversample=*/16,
                                           64, 128, stream)) {
        std::fprintf(stderr, "FATAL: build_from_nvfp4_weights_gpu(r=%d) failed\n", rank);
        return 1;
      }
      (void)sk.save(cache_path);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Sketch %s (r=%d): %.1f ms | VRAM: %.2f MiB (%.1fx smaller than 701 MiB!) | eps_ortho=%.2e max_E=%.4e\n",
                loaded_cached ? "loaded" : "GPU-SVD-built", rank, init_ms,
                static_cast<double>(sk.vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(W_lm.total_bytes()) / static_cast<double>(sk.vram_bytes),
                sk.eps_ortho, sk.max_fp16_err);

    // Save/Load round-trip check
    {
      const std::string spath2 = "/tmp/glimmer_roundtrip_check.slmc01";
      bool sv = sk.save(spath2);
      glimmer_lm_cert::GlimmerLmCertSketch sk2;
      bool ld = sv && sk2.load(spath2, 64, 128);
      const bool ok_io = sv && ld && sk2.vocab == V && sk2.hidden == H && sk2.rank == rank;
      if (!ok_io) ++failures;
      std::printf("  SLMC01 save/load round-trip (r=%d): [%s]\n", rank, ok_io ? "PASS" : "FAIL");
      sk2.destroy();
    }

    // 3A. Real `glimmer_golden.bin` Exhaustive Soundness + 0.0 KL Parity Audit
    {
      glimmer_lm_cert::CertDispatchOpts opts{};
      opts.n_seeds = 4;
      sk.dispatch_check_greedy<glimmer_lm_cert::ActDtype::BF16>(
          lm_view, d_x_bf16, 16, d_draft4, nullptr,
          d_acc, nullptr, nullptr, d_got_id, d_got_val, stream, opts, 0, d_draft1);

      int32_t* d_viol = nullptr;
      float*   d_wgap = nullptr;
      CHECK_CUDA(cudaMalloc(&d_viol, sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_wgap, sizeof(float)));
      CHECK_CUDA(cudaMemsetAsync(d_viol, 0, sizeof(int32_t), stream));
      float init_gap = 1e30f;
      CHECK_CUDA(cudaMemcpyAsync(d_wgap, &init_gap, sizeof(float), cudaMemcpyHostToDevice, stream));
      const dim3 g_aud((V + 7) / 8);
      const size_t sm_x = static_cast<size_t>(H) * sizeof(float);
      for (int m = 0; m < 16; ++m) {
        if (rank == 32) {
          k_audit_ub_soundness_all_rows<32, true><<<g_aud, 256, sm_x, stream>>>(
              W_lm.q_tiles, W_lm.s_tiles, V, H, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
              W_lm.uniform_scale_2, W_lm.p6_base_off, sk.d_C, sk.d_R, sk.d_E,
              d_x_bf16, sk.d_p, sk.d_x_norm, sk.d_x_perp_norm, m, d_viol, d_wgap);
        } else {
          k_audit_ub_soundness_all_rows<64, true><<<g_aud, 256, sm_x, stream>>>(
              W_lm.q_tiles, W_lm.s_tiles, V, H, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
              W_lm.uniform_scale_2, W_lm.p6_base_off, sk.d_C, sk.d_R, sk.d_E,
              d_x_bf16, sk.d_p, sk.d_x_norm, sk.d_x_perp_norm, m, d_viol, d_wgap);
        }
      }
      int32_t h_viol = -1; float h_wgap = 0.0f;
      CHECK_CUDA(cudaMemcpyAsync(&h_viol, d_viol, 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(&h_wgap, d_wgap, 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      CHECK_CUDA(cudaFree(d_viol)); CHECK_CUDA(cudaFree(d_wgap));
      if (h_viol != 0) ++failures;
      std::printf("  [3A Real Golden] Soundness Audit (3,232,768 rows): violations=%d, min(UB-exact)=%.4f [%s]\n",
                  h_viol, h_wgap, h_viol == 0 ? "PASS" : "FAIL");

      // Check real-golden fallback parity (0/64 mismatches!)
      bool gold_skip = false;
      CHECK_CUDA(sk.dispatch_check_greedy_cond_if<glimmer_lm_cert::ActDtype::BF16>(
          lm_view, d_x_bf16, 64, d_draft4, nullptr,
          d_acc, nullptr, nullptr, d_got_id, d_got_val,
          stream, nullptr, nullptr,
          [&](cudaStream_t s) {
            glimmer_tma::lm_head_nvfp4_best(
                W_lm, d_x_bf16, 64, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, s);
          },
          opts, nullptr, &gold_skip, d_draft1));
      std::vector<int32_t> h_gid64(64);
      CHECK_CUDA(cudaMemcpyAsync(h_gid64.data(), d_got_id, 64 * 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      int gmism = 0;
      for (int m = 0; m < 64; ++m) if (h_gid64[m] != h_ref_id[m]) ++gmism;
      if (gmism != 0) ++failures;
      std::printf("  [3A Real Golden] M=64 E2E Parity (isotropic H=6656): mism=%d/64, skip=%d (clean fallback -> 0.0 KL) [%s]\n",
                  gmism, gold_skip ? 1 : 0, gmism == 0 ? "PASS" : "FAIL");
    }

    // 3B. Real 202K Glimmer `lm_head` Certified-Skip, Branch-and-Bound, Prefix-Only & Cond-IF Proof!
    //     Project the 64 golden hidden states onto U (99% parallel + 1% orthogonal residual, scaled
    //     to realistic hidden norm) — testing EVERY SLMC01 code path on the REAL 701 MiB Planar-P6 weights!
    {
      std::vector<float> h_U(static_cast<size_t>(rank) * H);
      CHECK_CUDA(cudaMemcpy(h_U.data(), sk.d_U_T, h_U.size() * sizeof(float), cudaMemcpyDeviceToHost));

      std::vector<float> h_sub_f32(64ull * H, 0.0f);
      for (int m = 0; m < 64; ++m) {
        const float* x = h_golden_f32.data() + static_cast<size_t>(m) * H;
        std::vector<double> p(rank, 0.0);
        for (int k = 0; k < rank; ++k) {
          double acc = 0.0;
          const float* uk = h_U.data() + static_cast<size_t>(k) * H;
          for (int j = 0; j < H; ++j) acc += static_cast<double>(uk[j]) * static_cast<double>(x[j]);
          p[k] = acc;
        }
        // Build x_sub = x_par + alpha * x_perp with controlled ||x_perp_sub|| / ||x_par|| ~ 0.015..0.035
        // (exercises BOTH 0-survivor direct certs AND 1..128 survivor exact B&B refinements on REAL 202K weights!)
        double par_sq = 0.0, perp_sq = 0.0;
        std::vector<double> par_v(H), perp_v(H);
        for (int j = 0; j < H; ++j) {
          double par = 0.0;
          for (int k = 0; k < rank; ++k) par += p[k] * static_cast<double>(h_U[static_cast<size_t>(k) * H + j]);
          const double perp = static_cast<double>(x[j]) - par;
          par_v[j]  = par;
          perp_v[j] = perp;
          par_sq   += par * par;
          perp_sq  += perp * perp;
        }
        const double target_ratio = (m % 4 == 0) ? 0.008 : 0.015;
        const double alpha = (perp_sq > 1e-12) ? (target_ratio * std::sqrt(par_sq / perp_sq)) : 0.0;
        float* dst = h_sub_f32.data() + static_cast<size_t>(m) * H;
        for (int j = 0; j < H; ++j) {
          dst[j] = static_cast<float>(par_v[j] + alpha * perp_v[j]);
        }
      }
      auto h_sub_bf16 = f32_to_bf16_vec(h_sub_f32);
      __nv_bfloat16* d_sub_x = nullptr;
      CHECK_CUDA(cudaMalloc(&d_sub_x, h_sub_bf16.size() * sizeof(__nv_bfloat16)));
      CHECK_CUDA(cudaMemcpyAsync(d_sub_x, h_sub_bf16.data(), h_sub_bf16.size() * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));

      // Compute exact full 202K TMA48 ground-truth for d_sub_x (64 rows)
      glimmer_tma::lm_head_nvfp4_best(
          W_lm, d_sub_x, 64, &f16_ws, nullptr, d_ref_id, d_ref_val, &lm_ws,
          true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
      std::vector<int32_t> h_sref_id(64);
      std::vector<float>   h_sref_val(64);
      CHECK_CUDA(cudaMemcpyAsync(h_sref_id.data(),  d_ref_id,  64 * 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaMemcpyAsync(h_sref_val.data(), d_ref_val, 64 * 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      // Build realistic multi-seed (n=4: true argmax in slot 0 or slot 2 to exercise B&B!)
      std::vector<int32_t> h_sseed1(64), h_sseed4(64 * 4);
      for (int m = 0; m < 64; ++m) {
        // Deliberately put a WRONG draft seed on m=4 (simulating mismatch/bonus position!)
        h_sseed1[m] = (m == 4) ? ((h_sref_id[m] + 13) % V) : h_sref_id[m];
        h_sseed4[m * 4 + 0] = h_sseed1[m];
        h_sseed4[m * 4 + 1] = h_sref_id[m];  // true argmax in DFlash-2 top-4!
        h_sseed4[m * 4 + 2] = (h_sref_id[m] + 1) % V;
        h_sseed4[m * 4 + 3] = (h_sref_id[m] + 2) % V;
      }
      int32_t *d_ss1 = nullptr, *d_ss4 = nullptr;
      CHECK_CUDA(cudaMalloc(&d_ss1, 64 * 4));
      CHECK_CUDA(cudaMalloc(&d_ss4, 64 * 4 * 4));
      CHECK_CUDA(cudaMemcpyAsync(d_ss1, h_sseed1.data(), 64 * 4, cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaMemcpyAsync(d_ss4, h_sseed4.data(), 64 * 4 * 4, cudaMemcpyHostToDevice, stream));

      // Exhaustive 0-violation soundness audit on d_sub_x too!
      {
        glimmer_lm_cert::CertDispatchOpts o{}; o.n_seeds = 4;
        sk.dispatch_check_greedy<glimmer_lm_cert::ActDtype::BF16>(
            lm_view, d_sub_x, 16, d_ss4, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val, stream, o, 0, d_ss1);
        int32_t* d_viol = nullptr; float* d_wgap = nullptr;
        CHECK_CUDA(cudaMalloc(&d_viol, 4)); CHECK_CUDA(cudaMalloc(&d_wgap, 4));
        CHECK_CUDA(cudaMemsetAsync(d_viol, 0, 4, stream));
        float ig = 1e30f; CHECK_CUDA(cudaMemcpyAsync(d_wgap, &ig, 4, cudaMemcpyHostToDevice, stream));
        for (int m = 0; m < 16; ++m) {
          if (rank == 32) {
            k_audit_ub_soundness_all_rows<32, true><<<(V + 7) / 8, 256, H * sizeof(float), stream>>>(
                W_lm.q_tiles, W_lm.s_tiles, V, H, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
                W_lm.uniform_scale_2, W_lm.p6_base_off, sk.d_C, sk.d_R, sk.d_E,
                d_sub_x, sk.d_p, sk.d_x_norm, sk.d_x_perp_norm, m, d_viol, d_wgap);
          } else {
            k_audit_ub_soundness_all_rows<64, true><<<(V + 7) / 8, 256, H * sizeof(float), stream>>>(
                W_lm.q_tiles, W_lm.s_tiles, V, H, W_lm.n_k128_tiles, W_lm.n_k256_tiles,
                W_lm.uniform_scale_2, W_lm.p6_base_off, sk.d_C, sk.d_R, sk.d_E,
                d_sub_x, sk.d_p, sk.d_x_norm, sk.d_x_perp_norm, m, d_viol, d_wgap);
          }
        }
        int32_t hv = -1; float hg = 0.0f;
        CHECK_CUDA(cudaMemcpyAsync(&hv, d_viol, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&hg, d_wgap, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaFree(d_viol)); CHECK_CUDA(cudaFree(d_wgap));
        if (hv != 0) ++failures;
        std::printf("  [3B SubspaceCert] Soundness Audit (3,232,768 rows): violations=%d, min(UB-exact)=%.5f [%s]\n",
                    hv, hg, hv == 0 ? "PASS" : "FAIL");
      }

      auto run_sub_case = [&](const char* label, int32_t M, int32_t n_seeds, bool use_proxy, bool expect_skip) {
        glimmer_lm_cert::CertDispatchOpts opts{};
        opts.n_seeds        = n_seeds;
        opts.use_proxy_seed = use_proxy;
        const int32_t* sp = (n_seeds == 0) ? nullptr : ((n_seeds == 1) ? d_ss1 : d_ss4);
        bool skipped = false;
        CHECK_CUDA(sk.dispatch_check_greedy_cond_if<glimmer_lm_cert::ActDtype::BF16>(
            lm_view, d_sub_x, M, sp, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val,
            stream, nullptr, nullptr,
            [&](cudaStream_t s) {
              glimmer_tma::lm_head_nvfp4_best(
                  W_lm, d_sub_x, M, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                  true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, s);
            },
            opts, nullptr, &skipped, d_ss1));

        std::vector<int32_t> h_id(M), h_nc(M), h_cp(M);
        std::vector<float>   h_val(M);
        CHECK_CUDA(cudaMemcpyAsync(h_id.data(),  d_got_id,       M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_val.data(), d_got_val,      M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_nc.data(),  sk.d_n_cands,   M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(h_cp.data(),  sk.d_cert_pass, M * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        int mism = 0, cert = 0; float max_d = 0.0f; double sum_s = 0.0;
        for (int m = 0; m < M; ++m) {
          if (h_id[m] != h_sref_id[m]) ++mism;
          max_d = std::max(max_d, std::fabs(h_val[m] - h_sref_val[m]));
          if (h_cp[m]) ++cert;
          sum_s += std::min<int32_t>(h_nc[m], 129);
        }
        const double avg_s = sum_s / M;
        const double prune = 100.0 * (1.0 - avg_s / static_cast<double>(V));
        BenchStats bs = bench_us(stream, 3, 20, [&]() {
          sk.dispatch_check_greedy<glimmer_lm_cert::ActDtype::BF16>(
              lm_view, d_sub_x, M, sp, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val, stream, opts, 0, d_ss1);
        });
        const float ref_us = (M == 1) ? b_full_m1.min_us : ((M <= 16) ? b_full_m16.min_us : b_full_m64.min_us);
        const bool ok = (mism == 0) && (!expect_skip || skipped);
        if (!ok) ++failures;
        std::printf("  %-24s M=%2d | mism=%d/%-2d max_ldiff=%.2e | cert=%2d/%-2d skip=%d | avg_S=%5.1f prune=%6.3f%% | min=%.1f med=%.1f us (%.1fx vs 202K) [%s]\n",
                    label, M, mism, M, max_d, cert, M, skipped ? 1 : 0,
                    avg_s, prune, bs.min_us, bs.med_us, ref_us / bs.min_us, ok ? "PASS" : "FAIL");
      };

      run_sub_case("M=1  seeded(n=1)",      1, 1, false, true);
      run_sub_case("M=1  draft-free proxy", 1, 0, true,  true);
      run_sub_case("M=16 multi-seed(n=4)", 16, 4, false, true);
      run_sub_case("M=16 proxy+seed(n=1)", 16, 1, true,  true);
      run_sub_case("M=32 multi-seed(n=4)", 32, 4, false, true);
      run_sub_case("M=64 multi-seed(n=4)", 64, 4, false, true);

      // Prefix-Only Speculative Certification Proof (`m <= first_mismatch`):
      // Rows 0..4 are certifiable (0..3 match draft, 4 mismatches -> exact bonus token!),
      // rows 5..15 are overwritten with raw isotropic golden vectors (forcing |S_m| > 128 on tail!).
      {
        std::vector<__nv_bfloat16> h_spec_x(16ull * H);
        std::memcpy(h_spec_x.data(), h_sub_bf16.data(), 5ull * H * sizeof(__nv_bfloat16));
        std::memcpy(h_spec_x.data() + 5ull * H, h_golden_bf16.data(), 11ull * H * sizeof(__nv_bfloat16));
        __nv_bfloat16* d_spec_x = nullptr;
        CHECK_CUDA(cudaMalloc(&d_spec_x, 16ull * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpyAsync(d_spec_x, h_spec_x.data(), 16ull * H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        // all-rows mode must set run_full = 1 because tail rows 5..15 fail!
        glimmer_lm_cert::CertDispatchOpts o_all{}; o_all.n_seeds = 4; o_all.prefix_only = false;
        sk.dispatch_check_greedy<glimmer_lm_cert::ActDtype::BF16>(
            lm_view, d_spec_x, 16, d_ss4, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val,
            stream, o_all, 0, d_ss1, d_n_acc, d_bonus);
        int32_t rf_all = -1;
        CHECK_CUDA(cudaMemcpyAsync(&rf_all, sk.d_run_full, 4, cudaMemcpyDeviceToHost, stream));

        // prefix_only mode MUST set run_full = 0, n_acc = 4, bonus = h_sref_id[4]!
        glimmer_lm_cert::CertDispatchOpts o_pre{}; o_pre.n_seeds = 4; o_pre.prefix_only = true;
        sk.dispatch_check_greedy<glimmer_lm_cert::ActDtype::BF16>(
            lm_view, d_spec_x, 16, d_ss4, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val,
            stream, o_pre, 0, d_ss1, d_n_acc, d_bonus);
        int32_t rf_pre = -1, n_acc_got = -1, bonus_got = -1;
        CHECK_CUDA(cudaMemcpyAsync(&rf_pre,    sk.d_run_full, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&n_acc_got, d_n_acc,       4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&bonus_got, d_bonus,       4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaFree(d_spec_x));

        const bool pre_ok = (rf_all == 1 && rf_pre == 0 && n_acc_got == 4 && bonus_got == h_sref_id[4]);
        if (!pre_ok) ++failures;
        std::printf("  Prefix-Only Spec-Verify: all_rows_rf=%d, prefix_only_rf=%d, n_acc=%d (exp 4), bonus=%d (exp %d) [%s]\n",
                    rf_all, rf_pre, n_acc_got, bonus_got, h_sref_id[4], pre_ok ? "PASS" : "FAIL");
      }

      // True CUDA Graph `cudaGraphCondTypeIf` Capture + Replay (Skip on certifiable, Fallback on real golden!)
      {
        __nv_bfloat16* d_gx = nullptr;
        int32_t* d_fb_cnt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_gx, 16ull * H * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_fb_cnt, sizeof(int32_t)));
        CHECK_CUDA(cudaMemsetAsync(d_fb_cnt, 0, 4, stream));
        CHECK_CUDA(cudaMemsetAsync(sk.d_stat_calls, 0, 8, stream));
        CHECK_CUDA(cudaMemsetAsync(sk.d_stat_skips, 0, 8, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_gx, d_sub_x, 16ull * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        cudaGraph_t g_root = nullptr;
        cudaGraphExec_t g_exec = nullptr;
        bool used_if = false;
        glimmer_lm_cert::CertDispatchOpts g_opts{}; g_opts.n_seeds = 4;

        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        CHECK_CUDA(sk.dispatch_check_greedy_cond_if<glimmer_lm_cert::ActDtype::BF16>(
            lm_view, d_gx, 16, d_ss4, nullptr, d_acc, nullptr, nullptr, d_got_id, d_got_val,
            stream, nullptr, cap_stream,
            [&](cudaStream_t cs) {
              glimmer_tma::lm_head_nvfp4_best(
                  W_lm, d_gx, 16, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
                  true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, cs);
              k_inc_counter<<<1, 32, 0, cs>>>(d_fb_cnt);
            },
            g_opts, &used_if, nullptr, d_ss1));
        CHECK_CUDA(cudaStreamEndCapture(stream, &g_root));
        CHECK_CUDA(cudaGraphInstantiate(&g_exec, g_root, 0));

        // Replay #1: Certifiable M=16 -> MUST SKIP full 202K (fb_cnt == 0, 16/16 exact!)
        CHECK_CUDA(cudaGraphLaunch(g_exec, stream));
        std::vector<int32_t> h_g1(16);
        int32_t fb1 = -1;
        CHECK_CUDA(cudaMemcpyAsync(h_g1.data(), d_got_id, 16 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&fb1, d_fb_cnt, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int mism1 = 0; for (int m = 0; m < 16; ++m) if (h_g1[m] != h_sref_id[m]) ++mism1;

        BenchStats b_graph = bench_us(stream, 3, 25, [&]() {
          CHECK_CUDA(cudaGraphLaunch(g_exec, stream));
        });
        int32_t fb_after = -1;
        CHECK_CUDA(cudaMemcpyAsync(&fb_after, d_fb_cnt, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // Replay #2: Overwrite d_gx with REAL isotropic `glimmer_golden.bin` M=16 (NO recapture!) ->
        //            MUST AUTOMATICALLY EXECUTE full 202K IF-body (fb == 1, 16/16 bit-exact!)
        CHECK_CUDA(cudaMemcpyAsync(d_gx, d_x_bf16, 16ull * H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CHECK_CUDA(cudaGraphLaunch(g_exec, stream));
        std::vector<int32_t> h_g2(16);
        int32_t fb2 = -1;
        CHECK_CUDA(cudaMemcpyAsync(h_g2.data(), d_got_id, 16 * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaMemcpyAsync(&fb2, d_fb_cnt, 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        int mism2 = 0; for (int m = 0; m < 16; ++m) if (h_g2[m] != h_ref_id[m]) ++mism2;

        const bool g_ok = used_if && (fb1 == 0) && (fb_after == 0) && (mism1 == 0) && (fb2 == 1) && (mism2 == 0);
        if (!g_ok) ++failures;
        std::printf("  CUDA Graph Cond-IF (M=16): used_if=%d | skip_fb=%d mism=%d (%.1f us, %.1fx vs 202K!) | real_gold_fb=%d mism=%d [%s]\n\n",
                    used_if ? 1 : 0, fb_after, mism1, b_graph.med_us,
                    b_full_m16.med_us / b_graph.med_us, fb2, mism2, g_ok ? "PASS" : "FAIL");

        CHECK_CUDA(cudaGraphExecDestroy(g_exec));
        CHECK_CUDA(cudaGraphDestroy(g_root));
        CHECK_CUDA(cudaFree(d_gx));
        CHECK_CUDA(cudaFree(d_fb_cnt));
      }

      CHECK_CUDA(cudaFree(d_sub_x));
      CHECK_CUDA(cudaFree(d_ss1));
      CHECK_CUDA(cudaFree(d_ss4));
    }

    sk.destroy();
  }

  // ---------------------------------------------------------------------------
  // 4. Test `glimmer_dynctx::` — ASCII-First Ranked Shortlist + Dynamic Context
  //    ("MER" = 66682 0-OOV Proof + GPU Planar-P6 Pack + Pre-Softcap Margin Cond-IF!)
  // ---------------------------------------------------------------------------
  std::printf("=== [4] glimmer_dynctx:: ASCII-First Shortlist + DynCtx + Cond-IF Margin Guard ===\n");
  {
    for (int32_t vs : {65536, 98304, 131072}) {
      std::vector<int32_t> ranked;
      int32_t asc_inc = 0, asc_tot = 0;
      bool ok_tok = glimmer_dynctx::build_ascii_first_shortlist_from_tokenizer(
          tok_path, V, vs, ranked, &asc_inc, &asc_tot);
      bool has_mer = false;
      for (int32_t id : ranked) if (id == 66682) { has_mer = true; break; }
      if (!ok_tok || asc_tot < 120000 || !has_mer) ++failures;
      std::printf("  ASCII-First %3dK shortlist: ascii_included=%d/%d (%.1f%%), specials=2048, has_MER(66682)=%s [%s]\n",
                  vs / 1024, asc_inc, asc_tot, 100.0 * asc_inc / std::max(1, asc_tot),
                  has_mer ? "YES" : "NO", (ok_tok && has_mer) ? "PASS" : "FAIL");
    }

    // Worst-Case OOV Recovery Proof on Legacy 64K `[0..63487] + [200000..202047]` (drops "MER"=66682!)
    std::vector<int32_t> legacy_64k(65536);
    for (int32_t i = 0; i < 63488; ++i) legacy_64k[i] = i;
    for (int32_t i = 0; i < 2048; ++i)  legacy_64k[63488 + i] = 200000 + i;

    glimmer_dynctx::GlimmerDynCtxShortlist dyn;
    if (!dyn.init_from_ranked_ids(lm_view, legacy_64k.data(), 65536, /*max_slots=*/4, /*packed_slots=*/2, stream)) {
      std::fprintf(stderr, "FATAL: dyn.init_from_ranked_ids failed\n");
      return 1;
    }

    // Static 64K alone drops "MER" (66682)
    dyn.score_static_shortlist_top2<glimmer_lm_cert::ActDtype::BF16>(d_x_bf16 + 16ull * H, 1, stream);
    int32_t static_mer_id = -1;
    CHECK_CUDA(cudaMemcpyAsync(&static_mer_id, dyn.d_short_argmax, 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    std::printf("  Static legacy 64K alone on \"MER\" row16: predicted=%d (DROPPED 66682! OOV confirmed)\n", static_mer_id);

    // Measure pure GPU Planar-P6 pack + ingest+pack + score+merge latency
    for (int32_t n_oov : {64, 256, 1024}) {
      std::vector<int32_t> h_oov(n_oov);
      h_oov[0] = 66682; h_oov[1] = 76976; h_oov[2] = 153830; h_oov[3] = 168870;
      for (int32_t i = 4; i < n_oov; ++i) h_oov[i] = 65000 + i * 3;
      int32_t* d_oov = nullptr;
      CHECK_CUDA(cudaMalloc(&d_oov, n_oov * sizeof(int32_t)));
      CHECK_CUDA(cudaMemcpyAsync(d_oov, h_oov.data(), n_oov * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

      BenchStats b_full_pack = bench_us(stream, 2, 15, [&]() {
        dyn.reset_slot(0, stream);
        dyn.ingest_and_pack_gpu(lm_view, 0, d_oov, n_oov, stream, n_oov);
      });
      // Also measure pure pack_slot_rows_gpu (resetting packed_cnt to 0)
      BenchStats b_pack_only = bench_us(stream, 2, 15, [&]() {
        CHECK_CUDA(cudaMemsetAsync(dyn.d_dyn_packed_cnt, 0, 4, stream));
        dyn.pack_slot_rows_gpu(lm_view, 0, n_oov, stream);
      });
      BenchStats b_score_m1 = bench_us(stream, 2, 15, [&]() {
        dyn.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
            0, d_x_bf16 + 16ull * H, 1, nullptr, nullptr, nullptr, nullptr,
            d_got_id, d_got_val, d_got_margin, nullptr, stream);
      });
      BenchStats b_score_m16 = bench_us(stream, 2, 15, [&]() {
        dyn.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
            0, d_x_bf16, 16, nullptr, nullptr, nullptr, nullptr,
            d_got_id, d_got_val, d_got_margin, nullptr, stream);
      });
      int32_t dyn_cnt_got = 0;
      CHECK_CUDA(cudaMemcpyAsync(&dyn_cnt_got, dyn.d_dyn_packed_cnt, 4, cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      CHECK_CUDA(cudaFree(d_oov));
      std::printf("  DynCtx n_oov=%4d (packed=%4d): P6-pack=%.1f us (reset+ingest+pack=%.1f us) | score+merge M=1 %.1f us, M=16 %.1f us\n",
                  n_oov, dyn_cnt_got, b_pack_only.med_us, b_full_pack.med_us, b_score_m1.med_us, b_score_m16.med_us);
    }

    // Re-ingest 256 OOV prompt tokens including "MER" (66682) into slot 0
    std::vector<int32_t> h_prompt_oov(256);
    h_prompt_oov[0] = 66682; h_prompt_oov[1] = 76976; h_prompt_oov[2] = 153830; h_prompt_oov[3] = 168870;
    for (int i = 4; i < 256; ++i) h_prompt_oov[i] = 66000 + i * 7;
    dyn.reset_slot(0, stream);
    CHECK_CUDA(dyn.ingest_and_pack_host(lm_view, 0, h_prompt_oov.data(), 256, stream));

    // Capture CUDA Graph Cond-IF for DynCtx (M=1) with pre-softcap margin_thresh = 0.50f!
    __nv_bfloat16* d_dx = nullptr;
    int32_t* d_dfb_cnt = nullptr;
    CHECK_CUDA(cudaMalloc(&d_dx, H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dfb_cnt, sizeof(int32_t)));
    CHECK_CUDA(cudaMemsetAsync(d_dfb_cnt, 0, 4, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_dx, d_x_bf16 + 16ull * H, H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    glimmer_dynctx::DynCtxGuardOpts dg_opts{};
    dg_opts.fallback_margin_thresh = 0.50f;
    dg_opts.check_oov_draft        = false;
    dg_opts.inputs_are_softcapped  = false;  // pre-softcap scaled logit margin -> immune to tanh(20) saturation!

    cudaGraph_t dg_root = nullptr;
    cudaGraphExec_t dg_exec = nullptr;
    bool dg_used_if = false;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CHECK_CUDA(dyn.dispatch_dynctx_cond_if<glimmer_lm_cert::ActDtype::BF16>(
        0, d_dx, 1, nullptr, nullptr, nullptr, nullptr,
        d_got_id, d_got_val, d_got_margin, nullptr,
        stream, nullptr, cap_stream,
        [&](cudaStream_t cs) {
          glimmer_tma::lm_head_nvfp4_best(
              W_lm, d_dx, 1, &f16_ws, nullptr, d_got_id, d_got_val, &lm_ws,
              true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, cs);
          k_inc_counter<<<1, 32, 0, cs>>>(d_dfb_cnt);
        },
        dg_opts, &dg_used_if, nullptr));
    CHECK_CUDA(cudaStreamEndCapture(stream, &dg_root));
    CHECK_CUDA(cudaGraphInstantiate(&dg_exec, dg_root, 0));

    // Replay A: "MER" (66682) -> MUST recover 66682 via DynCtx with pre-softcap margin >> 0.50 and SKIP full 202K (fb==0)!
    CHECK_CUDA(cudaGraphLaunch(dg_exec, stream));
    int32_t mer_id = -1, dfb1 = -1;
    float mer_val = 0.0f, mer_margin = 0.0f;
    CHECK_CUDA(cudaMemcpyAsync(&mer_id,     d_got_id,     4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&mer_val,    d_got_val,    4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&mer_margin, d_got_margin, 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&dfb1,       d_dfb_cnt,    4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    // Replay B: Low-margin tie vector (margin < 0.50f) -> MUST trigger Cond-IF full 202K (fb == 1)!
    std::vector<__nv_bfloat16> h_tie(H);
    for (int j = 0; j < H; ++j) h_tie[j] = __float2bfloat16_rn((j & 1) ? 0.005f : -0.005f);
    CHECK_CUDA(cudaMemcpyAsync(d_dx, h_tie.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    int32_t tie_ref = -1, tie_got = -1, dfb2 = -1;
    float tie_margin = 0.0f;
    glimmer_tma::lm_head_nvfp4_best(W_lm, d_dx, 1, &f16_ws, nullptr, d_ref_id, d_ref_val, &lm_ws,
                                    true, glimmer_tc::kGlimmerLogitScale, glimmer_tc::kGlimmerLogitSoftcap, stream);
    CHECK_CUDA(cudaMemcpyAsync(&tie_ref, d_ref_id, 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaGraphLaunch(dg_exec, stream));
    CHECK_CUDA(cudaMemcpyAsync(&tie_got,    d_got_id,     4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&tie_margin, d_got_margin, 4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaMemcpyAsync(&dfb2,       d_dfb_cnt,    4, cudaMemcpyDeviceToHost, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));

    const bool dyn_ok = dg_used_if && (static_mer_id != 66682) &&
                        (mer_id == 66682) && (mer_margin > 10.0f) && (dfb1 == 0) &&
                        (dfb2 == 1) && (tie_margin < 0.50f) && (tie_got == tie_ref);
    if (!dyn_ok) ++failures;
    std::printf("  DynCtx Cond-IF Graph: \"MER\"(66682) got=%d val=%.4f raw_margin=%.2f fb=%d | low-margin tie got=%d (ref=%d) raw_margin=%.4f fb=%d [%s]\n\n",
                mer_id, mer_val, mer_margin, dfb1, tie_got, tie_ref, tie_margin, dfb2, dyn_ok ? "PASS" : "FAIL");

    CHECK_CUDA(cudaGraphExecDestroy(dg_exec));
    CHECK_CUDA(cudaGraphDestroy(dg_root));
    CHECK_CUDA(cudaFree(d_dx));
    CHECK_CUDA(cudaFree(d_dfb_cnt));

    // --- LM Cert-Skip Hardening Regression Suite (D1, D2, D3, D4, D6, D7, D12) ---
    {
      int32_t *d_sa = nullptr, *d_dt = nullptr, *d_oa = nullptr, *d_rf = nullptr;
      float *d_s1 = nullptr, *d_s2 = nullptr, *d_om1 = nullptr, *d_omrg = nullptr;
      glimmer_dynctx::DynCtxPartial* d_dp = nullptr;
      const int32_t kMTest = 128;  // D6: M > 64 (up to 512)
      CHECK_CUDA(cudaMalloc(&d_sa,   kMTest * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_dt,   kMTest * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_oa,   kMTest * sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_rf,   sizeof(int32_t)));
      CHECK_CUDA(cudaMalloc(&d_s1,   kMTest * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_s2,   kMTest * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_om1,  kMTest * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_omrg, kMTest * sizeof(float)));
      CHECK_CUDA(cudaMalloc(&d_dp,   kMTest * sizeof(glimmer_dynctx::DynCtxPartial)));

      auto run_merge = [&](int32_t M_cur, const std::vector<int32_t>& sa,
                           const std::vector<float>& s1, const std::vector<float>* s2,
                           const std::vector<glimmer_dynctx::DynCtxPartial>& dp,
                           const std::vector<int32_t>* dt, const int32_t* f2s,
                           float m_thr, float l_thr, bool chk_oov, bool apply_cap,
                           bool sc_dyn = false) -> int32_t {
        if (M_cur > 0) {
          CHECK_CUDA(cudaMemcpyAsync(d_sa, sa.data(), M_cur * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
          CHECK_CUDA(cudaMemcpyAsync(d_s1, s1.data(), M_cur * sizeof(float), cudaMemcpyHostToDevice, stream));
          if (s2) CHECK_CUDA(cudaMemcpyAsync(d_s2, s2->data(), M_cur * sizeof(float), cudaMemcpyHostToDevice, stream));
          CHECK_CUDA(cudaMemcpyAsync(d_dp, dp.data(), M_cur * sizeof(glimmer_dynctx::DynCtxPartial), cudaMemcpyHostToDevice, stream));
          if (dt) CHECK_CUDA(cudaMemcpyAsync(d_dt, dt->data(), M_cur * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
        int32_t sentinel = 99;
        CHECK_CUDA(cudaMemcpyAsync(d_rf, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        glimmer_dynctx::detail::k_dynctx_merge_and_set_cond_if<<<1, 64, 0, stream>>>(
            d_sa, d_s1, s2 ? d_s2 : nullptr, d_dp, M_cur, 1, f2s, V,
            dt ? d_dt : nullptr, m_thr, l_thr, chk_oov, false, apply_cap, 20.0f,
            d_oa, d_om1, d_omrg, nullptr, d_rf, nullptr, nullptr, nullptr, 0, sc_dyn);
        int32_t rf = -1;
        CHECK_CUDA(cudaMemcpyAsync(&rf, d_rf, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return rf;
      };

      const float qnan = std::numeric_limits<float>::quiet_NaN();
      const glimmer_dynctx::DynCtxPartial empty_p{-1e30f, -1e30f, -1, 0};

      // D1: NaN in max1/margin/out_m1 MUST force fb = 1 (never bypass!)
      int32_t fb_d1_nan = run_merge(1, {10}, {qnan}, nullptr, {empty_p}, nullptr, dyn.d_full_to_short,
                                    0.5f, -5.0f, false, true);
      std::vector<float> s2_ok = {1.0f};
      int32_t fb_d1_nan2 = run_merge(1, {10}, {qnan}, &s2_ok, {empty_p}, nullptr, dyn.d_full_to_short,
                                     0.0f, -5.0f, false, false);

      // D2: Missing max2 (nullptr or <= -1e20f) with margin_thresh > 0 MUST force fb = 1!
      std::vector<float> s2_miss = {-1e30f};
      int32_t fb_d2_null = run_merge(1, {10}, {5.0f}, nullptr, {empty_p}, nullptr, dyn.d_full_to_short,
                                     0.5f, -1e25f, false, false);
      int32_t fb_d2_sent = run_merge(1, {10}, {5.0f}, &s2_miss, {empty_p}, nullptr, dyn.d_full_to_short,
                                     0.5f, -1e25f, false, false);

      // D4: check_oov_draft == true with null d_full_to_short OR dt < 0 OR dt >= V_full MUST force fb = 1!
      std::vector<int32_t> dt_ok = {10}, dt_neg = {-1}, dt_oob = {V};
      int32_t fb_d4_null = run_merge(1, {10}, {5.0f}, &s2_ok, {empty_p}, &dt_ok, nullptr,
                                     0.5f, -1e25f, true, false);
      int32_t fb_d4_neg  = run_merge(1, {10}, {5.0f}, &s2_ok, {empty_p}, &dt_neg, dyn.d_full_to_short,
                                     0.5f, -1e25f, true, false);
      int32_t fb_d4_oob  = run_merge(1, {10}, {5.0f}, &s2_ok, {empty_p}, &dt_oob, dyn.d_full_to_short,
                                     0.5f, -1e25f, true, false);

      // D6: M = 128 (> 64) cleanly merges all 128 rows & catches row 127 low-margin fallback!
      std::vector<int32_t> sa128(kMTest, 10);
      std::vector<float> s1_128(kMTest, 10.0f), s2_128(kMTest, 1.0f);
      std::vector<glimmer_dynctx::DynCtxPartial> dp128(kMTest, empty_p);
      dp128[127] = {12.0f, 1.0f, 66682, 0};
      int32_t fb_d6_pass = run_merge(kMTest, sa128, s1_128, &s2_128, dp128, nullptr, dyn.d_full_to_short,
                                     0.5f, -1e25f, false, false);
      int32_t oa127 = -1;
      CHECK_CUDA(cudaMemcpy(&oa127, d_oa + 127, sizeof(int32_t), cudaMemcpyDeviceToHost));
      s1_128[127] = 11.9f;  // valid max1=11.9 >= max2=1.0 -> merged with dp128=12.0 gives margin=0.1 < 0.5!
      s2_128[127] = 1.0f;
      int32_t fb_d6_fail = run_merge(kMTest, sa128, s1_128, &s2_128, dp128, nullptr, dyn.d_full_to_short,
                                     0.5f, -1e25f, false, false);

      // D7: softcap_dyn_partials compares pre-softcap dynamic logit (100.0 -> 20*tanh(5)=19.998)
      //     fairly against softcapped shortlist max1 (19.999) instead of raw 100.0 > 19.999!
      std::vector<float> sc_s1 = {19.9995f}, sc_s2 = {10.0f};
      std::vector<glimmer_dynctx::DynCtxPartial> dp_d7 = {{100.0f, 1.0f, 66682, 0}};
      int32_t fb_d7 = run_merge(1, {10}, sc_s1, &sc_s2, dp_d7, nullptr, dyn.d_full_to_short,
                                0.0f, -1e25f, false, false, /*softcap_dyn_partials=*/true);
      int32_t oa_d7 = -1;
      CHECK_CUDA(cudaMemcpy(&oa_d7, d_oa, sizeof(int32_t), cudaMemcpyDeviceToHost));

      // D3: external shortlist with ext_short_max2 == nullptr must NOT dereference nullptr and must fail closed on margin_thresh > 0
      glimmer_dynctx::DynCtxGuardOpts d3_opts{};
      d3_opts.fallback_margin_thresh = 0.5f;
      d3_opts.check_oov_draft = false;
      d3_opts.inputs_are_softcapped = true;
      d3_opts.apply_softcap = false;  // D7: even with apply_softcap=false, inputs_are_softcapped=true softcaps dyn!
      dyn.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
          0, d_x_bf16 + 16ull * H, 1, nullptr, d_sa, d_s1, nullptr,
          d_oa, d_om1, d_omrg, nullptr, stream, d3_opts, 0);
      int32_t fb_d3 = -1;
      CHECK_CUDA(cudaMemcpyAsync(&fb_d3, dyn.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      // D12: M == 0 early exit MUST still write cudaGraphSetConditional (0 => skip fallback)!
      int32_t* d_m0_fb = nullptr;
      CHECK_CUDA(cudaMalloc(&d_m0_fb, sizeof(int32_t)));
      CHECK_CUDA(cudaMemset(d_m0_fb, 0, sizeof(int32_t)));
      cudaGraph_t m0_g = nullptr;
      cudaGraphExec_t m0_exec = nullptr;
      CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      cudaStreamCaptureStatus cs_tmp = cudaStreamCaptureStatusNone;
      unsigned long long cap_id_tmp = 0;
      cudaGraph_t root_m0 = nullptr;
      const cudaGraphNode_t* deps_tmp = nullptr;
      size_t nd_tmp = 0;
      CHECK_CUDA(glimmer_lm_cert::detail::stream_get_capture_info_compat(
          stream, &cs_tmp, &cap_id_tmp, &root_m0, &deps_tmp, &nd_tmp));
      glimmer_lm_cert::CondHandle_t h_m0 = 0;
      // Default handle value = 1 so ONLY an explicit cudaGraphSetConditional(h_m0, 0) skips the IF body!
      CHECK_CUDA(cudaGraphConditionalHandleCreate(&h_m0, root_m0, 1u, 0u));
      dyn.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
          0, d_x_bf16, 0, nullptr, nullptr, nullptr, nullptr,
          d_oa, d_om1, d_omrg, nullptr, stream, d3_opts, h_m0);
      CHECK_CUDA(glimmer_lm_cert::detail::inject_if_into_capturing_stream(
          stream, cap_stream, h_m0, [&](cudaStream_t cs) {
            k_inc_counter<<<1, 32, 0, cs>>>(d_m0_fb);
          }));
      CHECK_CUDA(cudaStreamEndCapture(stream, &m0_g));
      CHECK_CUDA(cudaGraphInstantiate(&m0_exec, m0_g, 0));
      CHECK_CUDA(cudaGraphLaunch(m0_exec, stream));
      int32_t m0_ran_fb = -1;
      CHECK_CUDA(cudaMemcpyAsync(&m0_ran_fb, d_m0_fb, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      CHECK_CUDA(cudaGraphExecDestroy(m0_exec));
      CHECK_CUDA(cudaGraphDestroy(m0_g));
      CHECK_CUDA(cudaFree(d_m0_fb));

      // No cross-slot packed aliasing, commit clamped to cap_r, strict D3 (argmax!=null, max1==null -> fb=1)
      const bool p02_ok = (dyn.packed_slot_cap >= dyn.max_slots);
      dyn.reset_slot(1, stream);
      std::vector<int32_t> h_oov64(64);
      for (int i = 0; i < 64; ++i) h_oov64[i] = 70000 + i * 2;
      int32_t* d_oov64 = nullptr;
      CHECK_CUDA(cudaMalloc(&d_oov64, 64 * sizeof(int32_t)));
      CHECK_CUDA(cudaMemcpyAsync(d_oov64, h_oov64.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      dyn.ingest_and_pack_gpu(lm_view, 1, d_oov64, 64, stream, /*max_rows_hint=*/32);
      int32_t packed_s1 = -1;
      CHECK_CUDA(cudaMemcpyAsync(&packed_s1, dyn.d_dyn_packed_cnt + 1, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      CHECK_CUDA(cudaFree(d_oov64));
      const bool p15_ok = (packed_s1 == 32);

      // Strict D3: ext_short_argmax != nullptr && ext_short_max1 == nullptr MUST fail closed (fb == 1)!
      dyn.dispatch_score_merge_and_guard<glimmer_lm_cert::ActDtype::BF16>(
          0, d_x_bf16 + 16ull * H, 1, nullptr, d_sa, nullptr, nullptr,
          d_oa, d_om1, d_omrg, nullptr, stream, d3_opts, 0);
      int32_t fb_d3_strict = -1;
      CHECK_CUDA(cudaMemcpyAsync(&fb_d3_strict, dyn.d_run_full, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      const bool hardening_ok =
          (fb_d1_nan == 1) && (fb_d1_nan2 == 1) &&
          (fb_d2_null == 1) && (fb_d2_sent == 1) &&
          (fb_d3 == 1) && (fb_d3_strict == 1) &&
          (fb_d4_null == 1) && (fb_d4_neg == 1) && (fb_d4_oob == 1) &&
          (fb_d6_pass == 0) && (oa127 == 66682) && (fb_d6_fail == 1) &&
          (fb_d7 == 0) && (oa_d7 == 10) &&
          (m0_ran_fb == 0) && p02_ok && p15_ok;
      if (!hardening_ok) ++failures;
      std::printf("  LM Cert-Skip Hardening: D1=%d/%d D2=%d/%d D3=%d/%d D4=%d/%d/%d D6=%d(id=%d)/%d D7=%d(id=%d) D12=%d P0#2=%d P1#5=%d(cnt=%d) [%s]\n",
                  fb_d1_nan, fb_d1_nan2, fb_d2_null, fb_d2_sent, fb_d3, fb_d3_strict,
                  fb_d4_null, fb_d4_neg, fb_d4_oob, fb_d6_pass, oa127, fb_d6_fail,
                  fb_d7, oa_d7, m0_ran_fb, p02_ok ? 1 : 0, p15_ok ? 1 : 0, packed_s1,
                  hardening_ok ? "PASS" : "FAIL");

      CHECK_CUDA(cudaFree(d_sa));
      CHECK_CUDA(cudaFree(d_dt));
      CHECK_CUDA(cudaFree(d_oa));
      CHECK_CUDA(cudaFree(d_rf));
      CHECK_CUDA(cudaFree(d_s1));
      CHECK_CUDA(cudaFree(d_s2));
      CHECK_CUDA(cudaFree(d_om1));
      CHECK_CUDA(cudaFree(d_omrg));
      CHECK_CUDA(cudaFree(d_dp));
    }

    dyn.destroy();
  }

  glimmer_tc::free_nvfp4_matrix(&W_lm);
  glimmer_tc::free_lm_head_workspace(&lm_ws);
  glimmer_tma::free_w4a16_workspace(&f16_ws);
  CHECK_CUDA(cudaFree(d_x_bf16));
  CHECK_CUDA(cudaFree(d_ref_id));
  CHECK_CUDA(cudaFree(d_ref_val));
  CHECK_CUDA(cudaFree(d_got_id));
  CHECK_CUDA(cudaFree(d_got_val));
  CHECK_CUDA(cudaFree(d_got_margin));
  CHECK_CUDA(cudaFree(d_acc));
  CHECK_CUDA(cudaFree(d_n_acc));
  CHECK_CUDA(cudaFree(d_bonus));
  CHECK_CUDA(cudaFree(d_draft1));
  CHECK_CUDA(cudaFree(d_draft4));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_CUDA(cudaStreamDestroy(cap_stream));

  std::printf("===========================================================================\n");
  std::printf("  FINAL RESULT: %s (failures=%d)\n", failures == 0 ? "ALL TESTS PASSED" : "FAILED", failures);
  std::printf("===========================================================================\n");
  return failures == 0 ? 0 : 1;
}
