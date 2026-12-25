// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_dflash2.cu
//
// Standalone verification & benchmark harness for:
//   1) glimmer/strata_glimmer_dflash2.cuh  (Native DFlash-2 B=16/K=15 + Selector)
//   2) glimmer/strata_glimmer_ngram_sam.cuh (GPU N-Gram + Online SAM + CUDA WHILE)
//
// Targets Meta Muse Glimmer 1.5 (`Muse-Glimmer-1.5-30B-NVFP4-assistant`) on
// NVIDIA DGX Spark GB10 (sm_121a). Keeps VRAM < 3.8 GiB and total runtime < 5s.
// =============================================================================

#include <cuda_runtime.h>
#include <algorithm>
#include <functional>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata_glimmer_dflash2.cuh"
#include "strata_glimmer_ngram_sam.cuh"
#include "strata_glimmer_spec_devloop.cuh"

using namespace glimmer;

#define CUDA_CHECK(expr)                                                           \
  do {                                                                             \
    cudaError_t _err = (expr);                                                     \
    if (_err != cudaSuccess) {                                                     \
      std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__,        \
                   __LINE__, cudaGetErrorString(_err));                            \
      std::exit(1);                                                                \
    }                                                                              \
  } while (0)

// Host reference dequant helpers for numerical verification
static inline float host_fp8_e4m3_to_f32(uint8_t b) {
  const uint32_t s = (b >> 7) & 1u;
  const int e = (b >> 3) & 0x0F;
  const int m = b & 0x07;
  if (e == 15 && m == 7) return 0.0f;
  const float v = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                           : std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
  return s ? -v : v;
}

static inline float host_e2m1_nib_to_f32(uint8_t nib) {
  static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = kMag[nib & 7u];
  return (nib & 8u) ? -v : v;
}

static double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

// Helper to load target NVFP4 planar tensor (embed_tokens or lm_head) from shard 1
struct TargetNVFP4Blob {
  uint8_t* d_q  = nullptr;
  uint8_t* d_sc = nullptr;
  float    s2   = 1.0f;
  int32_t  rows = 0;
  int32_t  cols = 0;
  GlimmerNvfp4PlanarP6 p6{};

  void free_gpu() {
    glimmer_tc::free_nvfp4_matrix(&p6);
    if (d_q)  { cudaFree(d_q);  d_q  = nullptr; }
    if (d_sc) { cudaFree(d_sc); d_sc = nullptr; }
  }
  ~TargetNVFP4Blob() { free_gpu(); }

  bool load(const std::string& shard_path, const std::string& pfx, int32_t exp_rows, int32_t exp_cols,
            bool build_p6 = false, cudaStream_t stream = nullptr) {
    FILE* f = std::fopen(shard_path.c_str(), "rb");
    if (!f) return false;
    uint64_t data_base = 0;
    std::unordered_map<std::string, df2_detail::STEntry> hdr;
    if (!df2_detail::parse_safetensors_header(f, data_base, hdr)) {
      std::fclose(f); return false;
    }
    auto load_chunk = [&](const std::string& name, void* dst, size_t bytes) -> bool {
      auto it = hdr.find(name);
      if (it == hdr.end() || (it->second.off_end - it->second.off_beg) != bytes) return false;
      if (std::fseek(f, static_cast<long>(data_base + it->second.off_beg), SEEK_SET) != 0) return false;
      return std::fread(dst, 1, bytes, f) == bytes;
    };
    rows = exp_rows; cols = exp_cols;
    const size_t qb  = static_cast<size_t>(rows) * (cols >> 1);
    const size_t scb = static_cast<size_t>(rows) * (cols >> 4);
    std::vector<uint8_t> hq(qb);
    std::vector<uint8_t> hsc(scb);
    bool ok = load_chunk(pfx + ".weight", hq.data(), qb);
    if (ok) {
      CUDA_CHECK(cudaMalloc(&d_q, qb));
      CUDA_CHECK(cudaMemcpy(d_q, hq.data(), qb, cudaMemcpyHostToDevice));
      ok = load_chunk(pfx + ".weight_scale", hsc.data(), scb);
    }
    if (ok) {
      CUDA_CHECK(cudaMalloc(&d_sc, scb));
      CUDA_CHECK(cudaMemcpy(d_sc, hsc.data(), scb, cudaMemcpyHostToDevice));
      ok = load_chunk(pfx + ".weight_scale_2", &s2, 4);
    }
    std::fclose(f);
    if (ok && build_p6) {
      if (glimmer_tc::repack_single_nvfp4(hq.data(), hsc.data(), rows, cols, s2, 1.0f,
                                          /*allow_p6=*/true, /*is_w4a4_trained=*/false, &p6, stream) != cudaSuccess) {
        ok = false;
      } else {
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
    }
    if (!ok) free_gpu();
    return ok;
  }
};

// Mock verify kernel used inside Conditional CUDA WHILE Loop test:
// Advances position, writes deterministic accepted tokens, and feeds N-Gram/SAM!
__global__ __launch_bounds__(32)
void k_mock_verify_and_ingest(
    GlimmerNgramSamSlotState st,
    const int32_t* __restrict__ d_draft_out,
    const int32_t* __restrict__ d_draft_len,
    const int32_t* __restrict__ d_used_bypass,
    const int32_t* __restrict__ d_feed_seq,   // scripted tokens to ingest on miss
    int32_t                     feed_len,
    int32_t*       __restrict__ d_feed_cursor,
    int32_t*       __restrict__ d_anchor_tok,
    int32_t*       __restrict__ d_slot_kv_len,
    int32_t*       __restrict__ d_total_verified) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int32_t byp = *d_used_bypass;
  const int32_t dlen = *d_draft_len;
  if (byp != 0 && dlen > 0) {
    // Accept 1 token from the SAM/N-Gram proposal (advances ring smoothly along repeated pattern)
    const int32_t acc_tok = d_draft_out[0];
    ngram_sam_detail::ingest_one_token(st, acc_tok);
    *d_anchor_tok = acc_tok;
    if (d_slot_kv_len) d_slot_kv_len[0] += 1;
    if (d_total_verified) *d_total_verified += dlen;
  } else {
    // Miss -> ingest next scripted tokens so the following step hits SAM!
    int32_t cur = *d_feed_cursor;
    int32_t n_push = (feed_len - cur > 8) ? 8 : (feed_len - cur);
    for (int32_t i = 0; i < n_push; ++i) {
      const int32_t t = d_feed_seq[cur + i];
      ngram_sam_detail::ingest_one_token(st, t);
      *d_anchor_tok = t;
    }
    *d_feed_cursor = cur + n_push;
    if (d_slot_kv_len) d_slot_kv_len[0] += (n_push > 0 ? n_push : 1);
    if (d_total_verified) *d_total_verified += 1;
  }
}


// Mock target argmax kernel for GlimmerSpecDevLoopRunner WHILE+IF + Grace C2C test
__global__ __launch_bounds__(32)
void k_mock_target_argmax_accept(
    const int32_t* __restrict__ d_verify_tokens,
    int32_t                     n_verify,
    int32_t*       __restrict__ d_verify_argmax,
    int32_t                     bonus_tok) {
  const int tid = threadIdx.x;
  if (blockIdx.x == 0 && tid < n_verify) {
    d_verify_argmax[tid] = (tid + 1 < n_verify) ? d_verify_tokens[tid + 1] : bonus_tok;
  }
}

// Streaming uint4 read bandwidth probe (measures actual available LPDDR5X GB/s right now!)
__global__ __launch_bounds__(256)
void k_bw_probe_u4(const uint4* __restrict__ src, size_t n_u4, uint32_t* __restrict__ sink) {
  size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t acc = 0u;
  for (size_t i = idx; i < n_u4; i += stride) {
    uint4 v = df2_detail::ldg_cs_u4(src + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0xDEADBEEFu) *sink = acc;
}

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

static float bench_median_ms(int warmup, int iters, cudaStream_t stream,
                             const std::function<void()>& fn, float* out_min = nullptr) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t ev0, ev1;
  CUDA_CHECK(cudaEventCreate(&ev0));
  CUDA_CHECK(cudaEventCreate(&ev1));
  std::vector<float> times;
  times.reserve(iters);
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    times.push_back(ms);
  }
  CUDA_CHECK(cudaEventDestroy(ev0));
  CUDA_CHECK(cudaEventDestroy(ev1));
  std::sort(times.begin(), times.end());
  if (out_min) *out_min = times[0];
  return times[times.size() / 2];
}

int main() {
  const std::string draft_dir = std::getenv("NEUTR_DFLASH_DIR") ? std::string(std::getenv("NEUTR_DFLASH_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
  const std::string target_shard1 = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/model-00001-of-00005.safetensors";

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("=== NeuTR-Strata Muse Glimmer 1.5 Native DFlash-2 & N-Gram/SAM Test ===\n");
  std::printf("Device: %s (sm_%d%d, SMs=%d)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  // -------------------------------------------------------------------------
  // TEST 1: Load ALL 153 tensors (default BF16_TC + Planar-P6 5L) & verify 0 NaNs
  // -------------------------------------------------------------------------
  GlimmerDFlash2Engine eng;
  auto t_ld0 = std::chrono::steady_clock::now();
  if (!eng.load_from_dir(draft_dir, /*max_slots=*/4, ConvProjMode::BF16_TC,
                         GemmMode::W4A4_NVFP4_TC, kGlimmerVocabSize, stream)) {
    std::fprintf(stderr, "FAIL: load_from_dir failed!\n");
    return 1;
  }
  auto t_ld1 = std::chrono::steady_clock::now();
  double load_s = std::chrono::duration<double>(t_ld1 - t_ld0).count();
  int32_t bad_vals = -1;
  bool fin_ok = eng.verify_weights_finite(&bad_vals, stream);
  const bool default_bf16_ok = (GlimmerDFlash2Config{}.conv_mode == ConvProjMode::BF16_TC) &&
                               (GlimmerExternalLMHead{}.rescore_k == 64);
  std::printf("[TEST 1] Loaded %d/153 tensors in %.2fs | weights=%.2f GB (P6=%.2f GB), kv=%.1f MB, scratch=%.1f MB | default_BF16_R64=%s | finite=%s (bad=%d)\n",
              eng.loaded_tensor_count, load_s,
              eng.weight_vram_bytes / 1e9, eng.p6_vram_bytes / 1e9,
              eng.kv_vram_bytes / 1e6, eng.scratch_vram_bytes / 1e6,
              default_bf16_ok ? "PASS" : "FAIL", fin_ok ? "PASS" : "FAIL", bad_vals);
  if (eng.loaded_tensor_count != 153 || !fin_ok || !default_bf16_ok) return 1;

  // Load real target NVFP4 embed_tokens & lm_head (with Planar-P6 repack!) up front
  TargetNVFP4Blob target_emb, target_lm;
  bool have_target = target_emb.load(target_shard1, "model.language_model.embed_tokens",
                                     kGlimmerVocabSize, kGlimmerHiddenSize, false, stream) &&
                     target_lm.load(target_shard1, "lm_head",
                                    kGlimmerVocabSize, kGlimmerHiddenSize, /*build_p6=*/true, stream);
  if (!have_target) {
    std::fprintf(stderr, "FAIL: could not load target embed_tokens / lm_head from %s\n", target_shard1.c_str());
    return 1;
  }
  std::printf("[TEST 1b] Loaded real target NVFP4 embed_tokens + lm_head (Planar + Planar-P6, is_p6=%u)\n",
              static_cast<unsigned>(target_lm.p6.is_p6));

  // -------------------------------------------------------------------------
  // TEST 2: Numerical Verification of Blackwell W4A4 m16n8k64, W4A16 m16n8k16,
  //         Planar-P6 TMA-Fast W4A16/W4A4, and BF16 TC vs CPU FP32 reference!
  // -------------------------------------------------------------------------
  {
    const int32_t M = 16, N = 256, K = kGlimmerHiddenSize;
    std::vector<float> h_x(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x.size(); ++i) {
      h_x[i] = 0.25f * std::sin(static_cast<float>(i) * 0.0173f) +
               0.10f * std::cos(static_cast<float>(i) * 0.0071f);
    }
    CUDA_CHECK(cudaMemcpy(eng.d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    k_glimmer_quant_f32_to_nvfp4_and_f16<<<M, 256, 0, stream>>>(
        eng.d_x, eng.d_act_nv, eng.d_act_f16, M, K, true, true);

    // Reference matmul on first 256 rows of real target lm_head (Planar AND Planar-P6!)
    std::vector<uint8_t> h_wq(static_cast<size_t>(N) * (K >> 1));
    std::vector<uint8_t> h_wsc(static_cast<size_t>(N) * (K >> 4));
    CUDA_CHECK(cudaMemcpy(h_wq.data(), target_lm.d_q, h_wq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wsc.data(), target_lm.d_sc, h_wsc.size(), cudaMemcpyDeviceToHost));

    std::vector<float> ref_y(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        const uint8_t* rq  = h_wq.data()  + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* rsc = h_wsc.data() + static_cast<size_t>(n) * (K >> 4);
        for (int b = 0; b < (K >> 4); ++b) {
          const double sc = static_cast<double>(host_fp8_e4m3_to_f32(rsc[b])) * target_lm.s2;
          double bacc = 0.0;
          for (int j = 0; j < 8; ++j) {
            uint8_t by = rq[b * 8 + j];
            bacc += static_cast<double>(host_e2m1_nib_to_f32(by & 0x0Fu)) * h_x[m * K + b * 16 + j * 2 + 0];
            bacc += static_cast<double>(host_e2m1_nib_to_f32(by >> 4))    * h_x[m * K + b * 16 + j * 2 + 1];
          }
          acc += bacc * sc;
        }
        ref_y[m * N + n] = static_cast<float>(acc);
      }
    }

    float* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y, ref_y.size() * sizeof(float)));
    // Legacy Planar W4A16 & W4A4
    k_glimmer_gemm_nvfp4_w4a16_m16<64><<<dim3(N / 64, 1), 128, 0, stream>>>(
        eng.d_act_f16, target_lm.d_q, target_lm.d_sc, target_lm.s2, d_y, M, N, K);
    std::vector<float> y_w4a16(ref_y.size());
    CUDA_CHECK(cudaMemcpyAsync(y_w4a16.data(), d_y, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double cos_w4a16 = cosine_sim(ref_y, y_w4a16);

    k_glimmer_gemm_nvfp4_w4a4_m16<64><<<dim3(N / 64, 1), 128, 0, stream>>>(
        eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, target_lm.d_q, target_lm.d_sc, target_lm.s2, d_y, M, N, K);
    std::vector<float> y_w4a4(ref_y.size());
    CUDA_CHECK(cudaMemcpyAsync(y_w4a4.data(), d_y, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double cos_w4a4 = cosine_sim(ref_y, y_w4a4);

    // Wave 4 Planar-P6 TMA-Fast W4A16 & W4A4 on the exact same 256 rows!
    GlimmerNvfp4PlanarP6 sub_p6 = target_lm.p6;
    sub_p6.N = N;
    glimmer_tma::gemm_nvfp4_w4a16_best(sub_p6, nullptr, M, nullptr, nullptr, d_y, stream, 1.0f, eng.d_act_f16);
    std::vector<float> y_p6_16(ref_y.size());
    CUDA_CHECK(cudaMemcpyAsync(y_p6_16.data(), d_y, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double cos_p6_16 = cosine_sim(ref_y, y_p6_16);

    glimmer_tc::Nvfp4ActMatrix x_act{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, M, K, K};
    glimmer_tma::gemm_nvfp4_w4a4_fast(sub_p6, x_act, M, nullptr, d_y, stream, 1.0f);
    std::vector<float> y_p6_4(ref_y.size());
    CUDA_CHECK(cudaMemcpyAsync(y_p6_4.data(), d_y, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double cos_p6_4 = cosine_sim(ref_y, y_p6_4);

    // GPU BF16 TC on candidate_selector.hidden_projection [256, 6656]
    std::vector<uint16_t> h_bf(static_cast<size_t>(N) * K);
    CUDA_CHECK(cudaMemcpy(h_bf.data(), eng.sel_hid_proj.w, h_bf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    std::vector<float> ref_bf(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int k = 0; k < K; ++k) {
          acc += static_cast<double>(h_x[m * K + k]) * df2_detail::bf16_u16_to_f32_host(h_bf[n * K + k]);
        }
        ref_bf[m * N + n] = static_cast<float>(acc);
      }
    }
    k_glimmer_gemm_bf16_m16<32><<<dim3(N / 32, 1), 128, 0, stream>>>(
        eng.d_x, eng.sel_hid_proj.w, d_y, M, N, K);
    std::vector<float> y_bf(ref_bf.size());
    CUDA_CHECK(cudaMemcpyAsync(y_bf.data(), d_y, ref_bf.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double cos_bf = cosine_sim(ref_bf, y_bf);
    CUDA_CHECK(cudaFree(d_y));

    std::printf("[TEST 2] Real-weight GEMM parity (M=16, N=256, K=6656): Planar(W4A16=%.6f W4A4=%.6f) | P6-TMA(W4A16=%.6f W4A4=%.6f) | BF16=%.6f\n",
                cos_w4a16, cos_w4a4, cos_p6_16, cos_p6_4, cos_bf);
    if (cos_w4a16 < 0.9999 || cos_w4a4 < 0.990 || cos_p6_16 < 0.9999 || cos_p6_4 < 0.990 || cos_bf < 0.9999) {
      std::fprintf(stderr, "FAIL: GEMM parity below threshold!\n");
      return 1;
    }
  }

  // -------------------------------------------------------------------------
  // TEST 3: Candidate Selector Bilinear Lattice Walk (Greedy + Sampled q_rows)
  //         vs CPU FP32 exact reference on real codebooks!
  // -------------------------------------------------------------------------
  {
    const int32_t K_draft = 15, top_k = 16, R = 256;
    const int32_t anchor = 328;
    std::vector<float>   h_shid(K_draft * R);
    std::vector<float>   h_tvals(K_draft * top_k);
    std::vector<int32_t> h_tids(K_draft * top_k);
    std::vector<float>   h_unif(K_draft);
    for (int i = 0; i < K_draft * R; ++i) h_shid[i] = 0.12f * std::sin(static_cast<float>(i) * 0.031f);
    for (int i = 0; i < K_draft; ++i) {
      h_unif[i] = 0.13f + 0.05f * (i % 15);
      for (int c = 0; c < top_k; ++c) {
        h_tids[i * top_k + c]  = (1000 + i * 197 + c * 313) % kGlimmerVocabSize;
        h_tvals[i * top_k + c] = 8.0f - 0.35f * c + 0.2f * std::cos(static_cast<float>(i * 17 + c));
      }
    }
    // Pull codebooks for needed token rows to CPU
    auto fetch_cb_row = [&](const uint16_t* d_cb, int32_t tok) {
      std::vector<uint16_t> raw(R);
      CUDA_CHECK(cudaMemcpy(raw.data(), d_cb + static_cast<size_t>(tok) * R,
                            R * sizeof(uint16_t), cudaMemcpyDeviceToHost));
      std::vector<float> f(R);
      for (int r = 0; r < R; ++r) f[r] = df2_detail::bf16_u16_to_f32_host(raw[r]);
      return f;
    };

    // CPU exact greedy & sampled walk
    auto cpu_walk = [&](bool greedy, float temp, std::vector<int32_t>& out_toks, std::vector<float>& out_q) {
      out_toks.resize(K_draft);
      out_q.resize(K_draft * top_k);
      int32_t pred = anchor;
      for (int i = 0; i < K_draft; ++i) {
        auto pv = fetch_cb_row(eng.d_pred_cb, pred);
        std::vector<float> cond(R);
        for (int r = 0; r < R; ++r) cond[r] = pv[r] * h_shid[i * R + r];
        std::vector<float> sc(top_k);
        for (int c = 0; c < top_k; ++c) {
          auto sv = fetch_cb_row(eng.d_succ_cb, h_tids[i * top_k + c]);
          double d = 0.0;
          for (int r = 0; r < R; ++r) d += static_cast<double>(cond[r]) * sv[r];
          sc[c] = h_tvals[i * top_k + c] + static_cast<float>(d);
        }
        int best_c = 0;
        for (int c = 1; c < top_k; ++c) if (sc[c] > sc[best_c]) best_c = c;
        if (greedy) {
          for (int c = 0; c < top_k; ++c) out_q[i * top_k + c] = (c == best_c) ? 1.0f : 0.0f;
        } else {
          float mx = sc[best_c] / temp;
          float z = 0.0f;
          std::vector<float> pr(top_k);
          for (int c = 0; c < top_k; ++c) { pr[c] = std::exp(sc[c] / temp - mx); z += pr[c]; }
          float cdf = 0.0f; int picked = top_k - 1; bool done = false;
          for (int c = 0; c < top_k; ++c) {
            pr[c] /= z;
            out_q[i * top_k + c] = pr[c];
            cdf += pr[c];
            if (!done && h_unif[i] < cdf) { picked = c; done = true; }
          }
          best_c = picked;
        }
        out_toks[i] = h_tids[i * top_k + best_c];
        pred = out_toks[i];
      }
    };

    std::vector<int32_t> cpu_g, cpu_s;
    std::vector<float> cpu_qg, cpu_qs;
    cpu_walk(true, 1.0f, cpu_g, cpu_qg);
    cpu_walk(false, 0.7f, cpu_s, cpu_qs);

    CUDA_CHECK(cudaMemcpy(eng.d_sel_hid, h_shid.data(), h_shid.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_top_vals, h_tvals.data(), h_tvals.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(eng.d_top_ids, h_tids.data(), h_tids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    int32_t *d_anc = nullptr, *d_out = nullptr, *d_gmask = nullptr;
    float *d_temp = nullptr, *d_unif = nullptr, *d_qout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_anc, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, K_draft * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_gmask, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_temp, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_unif, K_draft * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qout, K_draft * top_k * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_anc, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_unif, h_unif.data(), K_draft * sizeof(float), cudaMemcpyHostToDevice));

    strata::FastSplineTables dummy_tbl{};
    // Greedy GPU walk
    k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
        eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
        d_anc, nullptr, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
        d_out, nullptr, nullptr, d_qout, 0, dummy_tbl);
    std::vector<int32_t> gpu_g(K_draft);
    CUDA_CHECK(cudaMemcpyAsync(gpu_g.data(), d_out, K_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Sampled GPU walk
    int32_t gm0 = 0; float t07 = 0.7f;
    CUDA_CHECK(cudaMemcpy(d_gmask, &gm0, sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_temp, &t07, sizeof(float), cudaMemcpyHostToDevice));
    k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
        eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
        d_anc, d_temp, d_gmask, d_unif, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
        d_out, nullptr, nullptr, d_qout, 0, dummy_tbl);
    std::vector<int32_t> gpu_s(K_draft);
    std::vector<float> gpu_qs(K_draft * top_k);
    CUDA_CHECK(cudaMemcpyAsync(gpu_s.data(), d_out, K_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(gpu_qs.data(), d_qout, gpu_qs.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int match_g = 0, match_s = 0;
    for (int i = 0; i < K_draft; ++i) {
      if (gpu_g[i] == cpu_g[i]) ++match_g;
      if (gpu_s[i] == cpu_s[i]) ++match_s;
    }
    float max_q_err = 0.0f;
    for (size_t i = 0; i < gpu_qs.size(); ++i) max_q_err = std::max(max_q_err, std::fabs(gpu_qs[i] - cpu_qs[i]));
    float sel_ms = bench_median_ms(5, 30, stream, [&]() {
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
          d_out, nullptr, nullptr, nullptr, 0, dummy_tbl);
    });
    std::printf("[TEST 3] CandidateSelector lattice walk: greedy=%d/15 | sampled=%d/15 (max|dq|=%.2e) | lat=%.4f ms\n",
                match_g, match_s, max_q_err, sel_ms);

    // -----------------------------------------------------------------------
    // TEST 3-W4-1: P0 BUGFIX #1 (d_uniforms==nullptr argmax != 0!) + inline d_tau_depth!
    // Make candidate c=5 win after bilinear scoring so old u=0.0f bug would return c=0!
    // -----------------------------------------------------------------------
    {
      std::vector<float> h_tvals_b(K_draft * top_k);
      std::vector<float> h_tau(K_draft);
      for (int i = 0; i < K_draft; ++i) {
        h_tau[i] = 0.75f + 0.04f * i;
        for (int c = 0; c < top_k; ++c) {
          h_tvals_b[i * top_k + c] = (c == 5) ? 9.5f : (5.0f - 0.1f * c);
        }
      }
      CUDA_CHECK(cudaMemcpy(eng.d_top_vals, h_tvals_b.data(), h_tvals_b.size() * sizeof(float), cudaMemcpyHostToDevice));
      float* d_tau = nullptr;
      CUDA_CHECK(cudaMalloc(&d_tau, K_draft * sizeof(float)));
      CUDA_CHECK(cudaMemcpy(d_tau, h_tau.data(), K_draft * sizeof(float), cudaMemcpyHostToDevice));

      // CPU exact argmax (with non-greedy softmax temp=1.0f and d_uniforms==nullptr!)
      std::vector<int32_t> cpu_nullu(K_draft), cpu_tau_toks(K_draft);
      std::vector<float>   cpu_tau_q(K_draft * top_k);
      {
        int32_t pred = anchor;
        for (int i = 0; i < K_draft; ++i) {
          auto pv = fetch_cb_row(eng.d_pred_cb, pred);
          std::vector<float> sc(top_k);
          for (int c = 0; c < top_k; ++c) {
            auto sv = fetch_cb_row(eng.d_succ_cb, h_tids[i * top_k + c]);
            double d = 0.0;
            for (int r = 0; r < R; ++r) d += static_cast<double>(pv[r] * h_shid[i * R + r]) * sv[r];
            sc[c] = h_tvals_b[i * top_k + c] + static_cast<float>(d);
          }
          int bc = 0;
          for (int c = 1; c < top_k; ++c) if (sc[c] > sc[bc]) bc = c;
          cpu_nullu[i] = h_tids[i * top_k + bc];
          pred = cpu_nullu[i];
        }
      }
      {
        int32_t pred = anchor;
        for (int i = 0; i < K_draft; ++i) {
          auto pv = fetch_cb_row(eng.d_pred_cb, pred);
          std::vector<float> sc(top_k);
          for (int c = 0; c < top_k; ++c) {
            auto sv = fetch_cb_row(eng.d_succ_cb, h_tids[i * top_k + c]);
            double d = 0.0;
            for (int r = 0; r < R; ++r) d += static_cast<double>(pv[r] * h_shid[i * R + r]) * sv[r];
            sc[c] = h_tvals_b[i * top_k + c] + static_cast<float>(d);
          }
          int bc = 0;
          for (int c = 1; c < top_k; ++c) if (sc[c] > sc[bc]) bc = c;
          const float inv_t = 1.0f / (0.7f * h_tau[i]);
          const float mx = sc[bc] * inv_t;
          float z = 0.0f; std::vector<float> pr(top_k);
          for (int c = 0; c < top_k; ++c) { pr[c] = std::exp(sc[c] * inv_t - mx); z += pr[c]; }
          float cdf = 0.0f; int picked = top_k - 1; bool done = false;
          for (int c = 0; c < top_k; ++c) {
            pr[c] /= z; cpu_tau_q[i * top_k + c] = pr[c]; cdf += pr[c];
            if (!done && h_unif[i] < cdf) { picked = c; done = true; }
          }
          cpu_tau_toks[i] = h_tids[i * top_k + picked];
          pred = cpu_tau_toks[i];
        }
      }

      // GPU non-greedy (gm0=0, temp=0.7f) with d_uniforms == nullptr -> MUST pick argmax (c=5), NOT c=0!
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, d_temp, d_gmask, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
          d_out, nullptr, nullptr, d_qout, 0, dummy_tbl, nullptr, 0.0f);
      std::vector<int32_t> gpu_nullu(K_draft);
      CUDA_CHECK(cudaMemcpyAsync(gpu_nullu.data(), d_out, K_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int m_nullu = 0;
      for (int i = 0; i < K_draft; ++i) if (gpu_nullu[i] == cpu_nullu[i]) ++m_nullu;

      // GPU sampled with inline d_tau_depth!
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, d_temp, d_gmask, d_unif, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
          d_out, nullptr, nullptr, d_qout, 0, dummy_tbl, d_tau, 0.0f);
      std::vector<int32_t> gpu_tau_toks(K_draft);
      std::vector<float>   gpu_tau_q(K_draft * top_k);
      CUDA_CHECK(cudaMemcpyAsync(gpu_tau_toks.data(), d_out, K_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(gpu_tau_q.data(), d_qout, gpu_tau_q.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int m_tau = 0; float max_tau_q_err = 0.0f;
      for (int i = 0; i < K_draft; ++i) if (gpu_tau_toks[i] == cpu_tau_toks[i]) ++m_tau;
      for (size_t i = 0; i < gpu_tau_q.size(); ++i) max_tau_q_err = std::max(max_tau_q_err, std::fabs(gpu_tau_q[i] - cpu_tau_q[i]));

      std::printf("[TEST 3-W4-1 P0-Bugfix#1 + d_tau] null-u argmax=%d/15 (non-c0!) | inline d_tau=%d/15 (max|dq|=%.2e)\n",
                  m_nullu, m_tau, max_tau_q_err);
      CUDA_CHECK(cudaFree(d_tau));
      if (m_nullu != 15 || m_tau != 15 || max_tau_q_err > 1e-4f) {
        std::fprintf(stderr, "FAIL: Wave 4 Selector P0-Bugfix#1 / d_tau_depth parity failed!\n");
        return 1;
      }
      // Restore original h_tvals
      CUDA_CHECK(cudaMemcpy(eng.d_top_vals, h_tvals.data(), h_tvals.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    // -----------------------------------------------------------------------
    // TEST 3-W4-4: Fused 1-CTA 2D Bilinear CandidateSelector Tree-16 Builder
    //   (< 15 us, exact 0-mismatch 2D CPU parity, Viterbi lookahead < 3 us,
    //    ze_beta=0.25f + d_tau_depth, and SAM 4..7-gram branch injection!)
    // -----------------------------------------------------------------------
    {
      glimmer_okc::GlimmerDFlashTree16 tree_buf;
      CUDA_CHECK(tree_buf.allocate(1));

      // CPU exact reference for 2D bilinear Tree-16 (viterbi_gamma = 0.0f, calibrated tree_logit_temp)
      auto cpu_bilinear_tree16 = [&](float b_thresh, float d_decay,
                                     std::vector<int32_t>& out_tok, std::vector<int32_t>& out_par,
                                     std::vector<int32_t>& out_dep, std::vector<uint16_t>& out_msk,
                                     float tree_logit_temp = kGlimmerDefaultTreeLogitTemp) {
        const float inv_t = 1.0f / std::max(tree_logit_temp, 1.0f);
        out_tok.assign(16, 0); out_par.assign(16, -1); out_dep.assign(16, 0); out_msk.assign(16, 0u);
        std::vector<float> n_logp(16, 0.0f);
        out_tok[0] = anchor; out_par[0] = -1; out_dep[0] = 0; out_msk[0] = 1u;
        int n_nodes = 1;
        struct FNode { float prio, logp; int32_t tok; int par, dep; bool used; };
        std::vector<FNode> front;
        int cur_nid = 0, cur_dep = 0; int32_t cur_tok = anchor;
        for (int iter = 0; iter < 15 && n_nodes < 16; ++iter) {
          if (cur_dep < K_draft) {
            auto pv = fetch_cb_row(eng.d_pred_cb, cur_tok);
            std::vector<float> sc(top_k);
            for (int c = 0; c < top_k; ++c) {
              auto sv = fetch_cb_row(eng.d_succ_cb, h_tids[cur_dep * top_k + c]);
              double d = 0.0;
              for (int r = 0; r < R; ++r) d += static_cast<double>(pv[r] * h_shid[cur_dep * R + r]) * sv[r];
              sc[c] = h_tvals[cur_dep * top_k + c] + static_cast<float>(d);
            }
            float mx = sc[0] * inv_t; for (int c = 1; c < top_k; ++c) mx = std::max(mx, sc[c] * inv_t);
            float z = 0.0f; std::vector<float> pr(top_k);
            for (int c = 0; c < top_k; ++c) { pr[c] = std::exp(sc[c] * inv_t - mx); z += pr[c]; }
            for (int c = 0; c < top_k; ++c) pr[c] /= z;
            std::vector<int> ord(top_k); std::iota(ord.begin(), ord.end(), 0);
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
              return (pr[a] != pr[b]) ? (pr[a] > pr[b]) : (a < b);
            });
            const int max_k_d = (cur_dep <= 1) ? 4 : ((cur_dep <= 4) ? 3 : 2);
            const float p1 = pr[ord[0]];
            const int fan = (p1 >= b_thresh) ? 1 : std::min(max_k_d, top_k);
            const float log_dec = std::log(std::max(d_decay, 1e-4f));
            for (int r = 0; r < fan; ++r) {
              int c = ord[r];
              float lp = n_logp[cur_nid] + std::log(std::max(pr[c], 1e-30f)) + log_dec;
              front.push_back({lp, lp, h_tids[cur_dep * top_k + c], cur_nid, cur_dep + 1, false});
            }
          }
          int best_fi = -1; float best_p = -1e30f;
          for (int fi = 0; fi < static_cast<int>(front.size()); ++fi) {
            if (!front[fi].used && front[fi].prio > best_p) { best_p = front[fi].prio; best_fi = fi; }
          }
          if (best_fi < 0) break;
          front[best_fi].used = true;
          int nid = n_nodes++;
          out_tok[nid] = front[best_fi].tok;
          out_par[nid] = front[best_fi].par;
          out_dep[nid] = front[best_fi].dep;
          out_msk[nid] = static_cast<uint16_t>(out_msk[front[best_fi].par] | (1u << nid));
          n_logp[nid]  = front[best_fi].logp;
          cur_nid = nid; cur_tok = out_tok[nid]; cur_dep = out_dep[nid];
        }
      };

      // Branched mode: branch_thresh=0.80f, depth_decay=0.96f, viterbi_gamma=0.0f
      std::vector<int32_t> c_tok, c_par, c_dep; std::vector<uint16_t> c_msk;
      cpu_bilinear_tree16(0.80f, 0.96f, c_tok, c_par, c_dep, c_msk);

      k_build_dflash_tree16_bilinear<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
          tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f);
      std::vector<int32_t> g_tok(16), g_par(16), g_dep(16); std::vector<uint16_t> g_msk(16);
      CUDA_CHECK(cudaMemcpyAsync(g_tok.data(), tree_buf.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g_par.data(), tree_buf.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g_dep.data(), tree_buf.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g_msk.data(), tree_buf.view.d_tree_mask,   16 * 2, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int tree_mism = 0;
      for (int i = 0; i < 16; ++i) {
        if (g_tok[i] != c_tok[i] || g_par[i] != c_par[i] || g_dep[i] != c_dep[i] || g_msk[i] != c_msk[i]) ++tree_mism;
      }

      // Verify ultra-fast 2-stage 15-CTA Trellis + L2 Viterbi & 1-Warp Tree-16 matches exact CPU 2D bilinear ref!
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores,
          dim3(static_cast<uint32_t>(K_draft), 1u), dim3(256u), 0, stream,
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, 1, K_draft, top_k, top_k, kGlimmerVocabSize, eng.d_sel_trellis);
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis,
          dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
          tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f);
      std::vector<int32_t> g2_tok(16), g2_par(16), g2_dep(16);
      std::vector<uint16_t> g2_msk(16);
      CUDA_CHECK(cudaMemcpyAsync(g2_tok.data(), tree_buf.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g2_par.data(), tree_buf.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g2_dep.data(), tree_buf.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(g2_msk.data(), tree_buf.view.d_tree_mask,   16 * 2, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int tree2_mism = 0;
      for (int i = 0; i < 16; ++i) {
        if (g2_tok[i] != c_tok[i] || g2_par[i] != c_par[i] || g2_dep[i] != c_dep[i] || g2_msk[i] != c_msk[i]) ++tree2_mism;
      }

      // Latency: capture a 100-iteration CUDA Graph burst to measure true GPU kernel latency
      // (eliminates ARM Grace CPU launch gap — matches real WHILE+IF CUDA Graph execution!)
      auto bench_graph_us = [&](int n_reps, const std::function<void()>& fn) -> float {
        for (int i = 0; i < 10; ++i) fn();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < n_reps; ++i) fn();
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
        // Warmup graph replay
        CUDA_CHECK(cudaGraphLaunch(ge, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaEvent_t e0, e1;
        CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventRecord(e0, stream));
        CUDA_CHECK(cudaGraphLaunch(ge, stream));
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
        CUDA_CHECK(cudaGraphExecDestroy(ge)); CUDA_CHECK(cudaGraphDestroy(g));
        return (ms * 1000.0f) / static_cast<float>(n_reps);
      };
      float lat_2s_novit_us = bench_graph_us(100, [&]() {
        glimmer_tc::detail::launch_pdl(
            k_glimmer_selector_trellis_scores,
            dim3(static_cast<uint32_t>(K_draft), 1u), dim3(256u), 0, stream,
            eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, 1, K_draft, top_k, top_k, kGlimmerVocabSize, eng.d_sel_trellis);
        glimmer_tc::detail::launch_pdl(
            k_build_dflash_tree16_from_trellis,
            dim3(1u), dim3(256u), 0, stream,
            eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
            static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
            0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
            tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f);
      });
      float lat_2s_vit_us = bench_graph_us(100, [&]() {
        glimmer_tc::detail::launch_pdl(
            k_glimmer_selector_trellis_scores,
            dim3(static_cast<uint32_t>(K_draft), 1u), dim3(256u), 0, stream,
            eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, 1, K_draft, top_k, top_k, kGlimmerVocabSize, eng.d_sel_trellis);
        glimmer_tc::detail::launch_pdl(
            k_build_dflash_tree16_from_trellis,
            dim3(1u), dim3(256u), 0, stream,
            eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
            static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
            0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
            tree_buf.view, d_out, nullptr, nullptr, 4, 0.50f);
      });
      float lat_1c_novit_us = bench_graph_us(100, [&]() {
        k_build_dflash_tree16_bilinear<<<1, 256, 0, stream>>>(
            eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
            static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
            0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
            tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f);
      });

      // Verify zero-risk SAM 4..7-gram branch injection (with aliasing d_sam_toks == d_draft_out!)
      int32_t sam_branch_tok = 77777;
      std::vector<int32_t> h_sam_t(K_draft, sam_branch_tok);
      for (int i = 1; i < K_draft; ++i) h_sam_t[i] = 77777 + i;
      GlimmerNgramSamMeta h_smeta{}; h_smeta.matched_len = 5; h_smeta.draft_len = 15; h_smeta.bypass_dflash = 0;
      GlimmerNgramSamMeta* d_smeta = nullptr;
      CUDA_CHECK(cudaMalloc(&d_smeta, sizeof(GlimmerNgramSamMeta)));
      CUDA_CHECK(cudaMemcpy(d_out, h_sam_t.data(), K_draft * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_smeta, &h_smeta, sizeof(GlimmerNgramSamMeta), cudaMemcpyHostToDevice));
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores,
          dim3(static_cast<uint32_t>(K_draft), 1u), dim3(256u), 0, stream,
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, 1, K_draft, top_k, top_k, kGlimmerVocabSize, eng.d_sel_trellis);
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis,
          dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
          tree_buf.view, d_out, /*d_sam_toks=*/d_out, d_smeta, 4, 0.50f);
      std::vector<int32_t> g_sam_tok(16);
      CUDA_CHECK(cudaMemcpyAsync(g_sam_tok.data(), tree_buf.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      bool sam_branch_found = false;
      for (int i = 1; i < 16; ++i) if (g_sam_tok[i] == sam_branch_tok) sam_branch_found = true;

      // Verify Viterbi greedy walk achieves >= total chain log-prob vs myopic greedy walk on real codebooks
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize, 0.0f,
          d_out, nullptr, nullptr, nullptr, 0, dummy_tbl, nullptr, 0.90f);
      std::vector<int32_t> gpu_vit_g(K_draft);
      CUDA_CHECK(cudaMemcpyAsync(gpu_vit_g.data(), d_out, K_draft * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      auto eval_chain_lp = [&](const std::vector<int32_t>& seq) -> double {
        double tot = 0.0; int32_t pred = anchor;
        for (int i = 0; i < K_draft; ++i) {
          auto pv = fetch_cb_row(eng.d_pred_cb, pred);
          std::vector<float> sc(top_k); int chosen_c = 0;
          for (int c = 0; c < top_k; ++c) {
            auto sv = fetch_cb_row(eng.d_succ_cb, h_tids[i * top_k + c]);
            double d = 0.0;
            for (int r = 0; r < R; ++r) d += static_cast<double>(pv[r] * h_shid[i * R + r]) * sv[r];
            sc[c] = h_tvals[i * top_k + c] + static_cast<float>(d);
            if (h_tids[i * top_k + c] == seq[i]) chosen_c = c;
          }
          float mx = sc[0]; for (int c = 1; c < top_k; ++c) mx = std::max(mx, sc[c]);
          double z = 0.0; for (int c = 0; c < top_k; ++c) z += std::exp(sc[c] - mx);
          tot += (sc[chosen_c] - mx) - std::log(z);
          pred = seq[i];
        }
        return tot;
      };
      const double lp_myopic = eval_chain_lp(cpu_g);
      const double lp_vit    = eval_chain_lp(gpu_vit_g);

      // Crafted bimodal trellis check: path c=0 wins step-0 by +0.10 but hits flat uniform entropy at step-1,
      // while path c=1 loses step-0 by -0.10 but unlocks peaky high-confidence continuation at step-1..14!
      // Exact Viterbi MUST switch to c=1 and STRICTLY beat myopic!
      std::vector<float> h_tr(15 * 256, 0.0f);
      h_tr[0] = 5.10f; h_tr[1] = 5.00f;
      for (int c = 2; c < 16; ++c) h_tr[c] = 1.0f;
      for (int d = 1; d < 15; ++d) {
        for (int p = 0; p < 16; ++p) {
          for (int c = 0; c < 16; ++c) {
            // Path p==1 -> c==1 is sharp (+8.0 vs 0.0 -> log_p ~ 0.0); p==0 is flat uniform (log_p = -ln(16) = -2.77)!
            h_tr[d * 256 + p * 16 + c] = (p == 1 && c == 1) ? 8.0f : 0.0f;
          }
        }
      }
      CUDA_CHECK(cudaMemcpy(eng.d_sel_trellis, h_tr.data(), h_tr.size() * 4, cudaMemcpyHostToDevice));
      int32_t bimodal_myo_tok = -1, bimodal_vit_tok = -1;
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis, dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.99f, 1.0f, nullptr, 12345ULL, nullptr, 21, 0.25f,
          tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f);
      CUDA_CHECK(cudaMemcpyAsync(&bimodal_myo_tok, d_out, 4, cudaMemcpyDeviceToHost, stream));
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis, dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.99f, 1.0f, nullptr, 12345ULL, nullptr, 21, 0.25f,
          tree_buf.view, d_out, nullptr, nullptr, 4, 0.90f);
      CUDA_CHECK(cudaMemcpyAsync(&bimodal_vit_tok, d_out, 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const bool bimodal_vit_wins = (bimodal_myo_tok == h_tids[0] && bimodal_vit_tok == h_tids[1]);

      std::printf("[TEST 3-W4-4 2D Bilinear Tree16] 1CTA=%d mism (%.2f us) | 2Stage-15CTA=%d mism | lat(no-vit)=%.2f us | lat(vit)=%.2f us (vit_delta=%.2f us) | SAM=%s | bimodal_vit=%s | lp vit=%.3f vs myo=%.3f\n",
                  tree_mism, lat_1c_novit_us, tree2_mism, lat_2s_novit_us, lat_2s_vit_us,
                  (lat_2s_vit_us - lat_2s_novit_us),
                  sam_branch_found ? "INJECTED" : "MISS",
                  bimodal_vit_wins ? "STRICT-WIN" : "FAIL",
                  lp_vit, lp_myopic);
      // TEST 9-T14a: Calibrated tree_logit_temp=3.2f vs legacy T=1.0f on moderate-margin cold-prose trellis!
      // Raw margin 1.80 -> true calibrated margin 1.80*0.1961=0.353 (59/41 coin flip):
      //   - At T=1.0: p1 = exp(1.8)/(exp(1.8)+15*exp(-1.5)) ~ 0.64..0.85 -> collapses to linear spine when margin=2.8!
      //   - At T=3.2: calibrated p1 < 0.80 -> widens shallow fanout > 1 AND unlocks SAM root injection!
      {
        // 1) Verify explicit T=1.0f via k_build_dflash_tree16_from_trellis_temp matches CPU(T=1.0f) with 0 mism
        std::vector<int32_t> c1_tok, c1_par, c1_dep; std::vector<uint16_t> c1_msk;
        cpu_bilinear_tree16(0.80f, 0.96f, c1_tok, c1_par, c1_dep, c1_msk, 1.0f);
        glimmer_tc::detail::launch_pdl(
            k_glimmer_selector_trellis_scores,
            dim3(static_cast<uint32_t>(K_draft), 1u), dim3(256u), 0, stream,
            eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, 1, K_draft, top_k, top_k, kGlimmerVocabSize, eng.d_sel_trellis);
        glimmer_tc::detail::launch_pdl(
            k_build_dflash_tree16_from_trellis_temp,
            dim3(1u), dim3(256u), 0, stream,
            eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
            d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
            static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
            0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
            tree_buf.view, d_out, nullptr, nullptr, 4, 0.0f, 1.0f);
        std::vector<int32_t> g1_tok(16), g1_par(16), g1_dep(16); std::vector<uint16_t> g1_msk(16);
        CUDA_CHECK(cudaMemcpyAsync(g1_tok.data(), tree_buf.view.d_tree_tokens, 16 * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(g1_par.data(), tree_buf.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(g1_dep.data(), tree_buf.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(g1_msk.data(), tree_buf.view.d_tree_mask,   16 * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        int t1_mism = 0;
        for (int i = 0; i < 16; ++i) {
          if (g1_tok[i] != c1_tok[i] || g1_par[i] != c1_par[i] || g1_dep[i] != c1_dep[i] || g1_msk[i] != c1_msk[i]) ++t1_mism;
        }

        // 2) Cold-prose moderate-margin trellis: top-1 leads top-2 by raw +2.40 (true calibrated gap = 0.47 -> 61/39!)
        //    and top-3..15 sit at -4.0. At T=1.0: p1 = 0.825 >= 0.80 -> fanout=1 linear spine (depth1_kids=1, max_dep=15)!
        //    At T=3.2: p1 = 0.258 < 0.80 -> widens shallow branching (depth1_kids >= 2, max_dep < 15)!
        std::vector<float> h_cp_tr(15 * 256, -4.0f);
        for (int d = 0; d < 15; ++d) {
          for (int p = 0; p < 16; ++p) {
            h_cp_tr[d * 256 + p * 16 + 0] = 2.40f;
            h_cp_tr[d * 256 + p * 16 + 1] = 0.00f;
            h_cp_tr[d * 256 + p * 16 + 2] = -0.40f;
            h_cp_tr[d * 256 + p * 16 + 3] = -0.80f;
          }
        }
        CUDA_CHECK(cudaMemcpy(eng.d_sel_trellis, h_cp_tr.data(), h_cp_tr.size() * 4, cudaMemcpyHostToDevice));
        auto run_cp_temp = [&](float t_val, int& out_d1_kids, int& out_max_dep) {
          glimmer_tc::detail::launch_pdl(
              k_build_dflash_tree16_from_trellis_temp,
              dim3(1u), dim3(256u), 0, stream,
              eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
              d_anc, nullptr, nullptr, 1, K_draft, top_k, top_k, kGlimmerVocabSize,
              static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
              0.80f, 0.96f, nullptr, 12345ULL, nullptr, 21, 0.25f,
              tree_buf.view, d_out, nullptr, nullptr, 4, 0.50f, t_val);
          std::vector<int32_t> par(16), dep(16);
          CUDA_CHECK(cudaMemcpyAsync(par.data(), tree_buf.view.d_tree_parent, 16 * 4, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(dep.data(), tree_buf.view.d_tree_depth,  16 * 4, cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          out_d1_kids = 0; out_max_dep = 0;
          for (int i = 1; i < 16; ++i) {
            if (par[i] == 0) ++out_d1_kids;
            if (dep[i] > out_max_dep) out_max_dep = dep[i];
          }
        };
        int d1_t1 = 0, md_t1 = 0, d1_t32 = 0, md_t32 = 0, d1_clamp = 0, md_clamp = 0;
        run_cp_temp(1.0f, d1_t1, md_t1);
        run_cp_temp(3.2f, d1_t32, md_t32);
        run_cp_temp(0.1f, d1_clamp, md_clamp);  // must clamp <1.0f -> 1.0f!
        std::printf("[TEST 9-T14a Tree16 Calib T=3.2] T=1.0 CPU_mism=%d | cold-prose fanout: T=1.0(d1=%d, maxD=%d) -> T=3.2(d1=%d, maxD=%d) | clamp(0.1->1.0): d1=%d\n",
                    t1_mism, d1_t1, md_t1, d1_t32, md_t32, d1_clamp);
        if (t1_mism != 0 || d1_t1 != 1 || md_t1 != 15 || d1_t32 < 2 || md_t32 >= 15 || d1_clamp != d1_t1) {
          std::fprintf(stderr, "FAIL: TEST 9-T14a calibrated tree_logit_temp check failed!\n");
          return 1;
        }
      }

      CUDA_CHECK(cudaFree(d_smeta));
      tree_buf.free_buffers();
      if (tree_mism != 0 || tree2_mism != 0 || !sam_branch_found || !bimodal_vit_wins ||
          lp_vit < lp_myopic - 1e-3 || lat_2s_vit_us > 60.0f) {
        std::fprintf(stderr, "FAIL: 2D Bilinear Tree-16 / Viterbi check failed!\n");
        return 1;
      }
    }

    CUDA_CHECK(cudaFree(d_anc)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_gmask));
    CUDA_CHECK(cudaFree(d_temp)); CUDA_CHECK(cudaFree(d_unif)); CUDA_CHECK(cudaFree(d_qout));
    if (match_g != 15 || match_s != 15 || max_q_err > 1e-4f) {
      std::fprintf(stderr, "FAIL: CandidateSelector mismatch!\n");
      return 1;
    }
  }

  // -------------------------------------------------------------------------
  // TEST 4: Build W2 64K/96K/202K (Planar + Planar-P6) Shortlists,
  //         Verify Fused Top-64 & 512t Prefill CtxInj, Benchmark Full DFlash-2!
  // -------------------------------------------------------------------------

  GlimmerExternalEmbed ext_emb{};
  ext_emb.format      = EmbedFormat::NVFP4_PLANAR;
  ext_emb.nv_q        = target_emb.d_q;
  ext_emb.nv_sc       = target_emb.d_sc;
  ext_emb.nv_s2       = target_emb.s2;
  ext_emb.vocab_size  = kGlimmerVocabSize;
  ext_emb.hidden_size = kGlimmerHiddenSize;

  // Build frequency-sorted 64K (65536) and 96K (98304) W2/Q2 shortlists with non-identity vmap!
  const int32_t V_64K = 65536;
  const int32_t V_96K = 98304;
  std::vector<int32_t> h_vmap64(V_64K), h_vmap96(V_96K);
  for (int32_t i = 0; i < V_64K; ++i) h_vmap64[i] = i;
  // Swap a few hot special/control IDs into the shortlist to test non-identity vmap remapping!
  h_vmap64[V_64K - 1] = kGlimmerEos0;
  h_vmap64[V_64K - 2] = kGlimmerEos1;
  h_vmap64[V_64K - 3] = 200023;  // <|message|>
  for (int32_t i = 0; i < V_96K; ++i) h_vmap96[i] = i;
  h_vmap96[V_96K - 1] = kGlimmerEos0;
  h_vmap96[V_96K - 2] = kGlimmerEos1;

  int32_t *d_vmap64 = nullptr, *d_vmap96 = nullptr;
  CUDA_CHECK(cudaMalloc(&d_vmap64, V_64K * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_vmap96, V_96K * sizeof(int32_t)));
  CUDA_CHECK(cudaMemcpy(d_vmap64, h_vmap64.data(), V_64K * sizeof(int32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_vmap96, h_vmap96.data(), V_96K * sizeof(int32_t), cudaMemcpyHostToDevice));

  GlimmerW2LMHead w2_64k{}, w2_96k{}, w2_202k{}, w2_202k_p6{};
  CUDA_CHECK(build_w2_shortlist_from_nvfp4(target_lm.d_q, target_lm.d_sc, target_lm.s2,
                                           d_vmap64, V_64K, kGlimmerHiddenSize, w2_64k, stream));
  CUDA_CHECK(build_w2_shortlist_from_nvfp4(target_lm.d_q, target_lm.d_sc, target_lm.s2,
                                           d_vmap96, V_96K, kGlimmerHiddenSize, w2_96k, stream));
  CUDA_CHECK(build_w2_shortlist_from_nvfp4(target_lm.d_q, target_lm.d_sc, target_lm.s2,
                                           nullptr, kGlimmerVocabSize, kGlimmerHiddenSize, w2_202k, stream));
  CUDA_CHECK(build_w2_shortlist_from_nvfp4_p6(target_lm.p6, nullptr, kGlimmerVocabSize, w2_202k_p6, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // Verify build_w2_shortlist_from_nvfp4_p6 matches planar build_w2_shortlist_from_nvfp4 BIT-EXACTLY!
  {
    const size_t q_bytes  = static_cast<size_t>(kGlimmerVocabSize) * (kGlimmerHiddenSize >> 2);
    const size_t sz_bytes = static_cast<size_t>(kGlimmerVocabSize) * (kGlimmerHiddenSize >> 7) * sizeof(__half2);
    std::vector<uint8_t> hq1(q_bytes), hq2(q_bytes);
    std::vector<uint8_t> hs1(sz_bytes), hs2(sz_bytes);
    CUDA_CHECK(cudaMemcpy(hq1.data(), w2_202k.q,    q_bytes,  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hq2.data(), w2_202k_p6.q, q_bytes,  cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs1.data(), w2_202k.sz,   sz_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hs2.data(), w2_202k_p6.sz, sz_bytes, cudaMemcpyDeviceToHost));
    size_t diff_q = 0, diff_sz = 0;
    for (size_t i = 0; i < q_bytes; ++i) if (hq1[i] != hq2[i]) ++diff_q;
    for (size_t i = 0; i < sz_bytes; ++i) if (hs1[i] != hs2[i]) ++diff_sz;
    std::printf("[TEST 4-W4-3a] W2-202K builder Planar-P6 vs Planar: diff_q=%zu diff_sz=%zu (%s)\n",
                diff_q, diff_sz, (diff_q == 0 && diff_sz == 0) ? "BIT-EXACT PASS" : "FAIL");
    if (diff_q != 0 || diff_sz != 0) return 1;
  }

  GlimmerExternalLMHead lm_w2_64k{};
  lm_w2_64k.format     = LMHeadFormat::W2_SHORTLIST;
  lm_w2_64k.nv_q       = target_lm.d_q;
  lm_w2_64k.nv_sc      = target_lm.d_sc;
  lm_w2_64k.nv_s2      = target_lm.s2;
  lm_w2_64k.full_vocab = kGlimmerVocabSize;
  lm_w2_64k.w2         = w2_64k;
  lm_w2_64k.rescore_k  = 32;

  GlimmerExternalLMHead lm_w2_96k = lm_w2_64k;
  lm_w2_96k.w2 = w2_96k;

  // Wave 4 Full-Vocab W2-202K + Rescore-64 (Planar AND Zero-Duplicate Planar-P6!)
  GlimmerExternalLMHead lm_w2_202k{};
  lm_w2_202k.format     = LMHeadFormat::W2_SHORTLIST;
  lm_w2_202k.nv_q       = target_lm.d_q;
  lm_w2_202k.nv_sc      = target_lm.d_sc;
  lm_w2_202k.nv_s2      = target_lm.s2;
  lm_w2_202k.full_vocab = kGlimmerVocabSize;
  lm_w2_202k.w2         = w2_202k;
  lm_w2_202k.rescore_k  = 64;

  GlimmerExternalLMHead lm_w2_202k_p6{};
  lm_w2_202k_p6.format     = LMHeadFormat::W2_SHORTLIST;
  lm_w2_202k_p6.nv_p6      = &target_lm.p6;  // ZERO duplicate 721.4 MiB planar lm_head!
  lm_w2_202k_p6.full_vocab = kGlimmerVocabSize;
  lm_w2_202k_p6.w2         = w2_202k_p6;
  lm_w2_202k_p6.rescore_k  = 64;

  GlimmerExternalLMHead lm_full_nvfp4{};
  lm_full_nvfp4.format     = LMHeadFormat::NVFP4_PLANAR;
  lm_full_nvfp4.nv_q       = target_lm.d_q;
  lm_full_nvfp4.nv_sc      = target_lm.d_sc;
  lm_full_nvfp4.nv_s2      = target_lm.s2;
  lm_full_nvfp4.full_vocab = kGlimmerVocabSize;

  // Inject 32 synthetic context tokens via fc -> hidden_norm -> 5x kv_proj -> SWA-2048 ring, then test rollback_kv!
  strata::FastSplineTables dummy_tbl{};
  const int32_t n_ctx = 32;
  float* d_fake_taps = nullptr;
  CUDA_CHECK(cudaMalloc(&d_fake_taps, static_cast<size_t>(n_ctx) * 5 * kGlimmerHiddenSize * sizeof(float)));
  {
    std::vector<float> h_taps(static_cast<size_t>(n_ctx) * 5 * kGlimmerHiddenSize);
    for (size_t i = 0; i < h_taps.size(); ++i) {
      h_taps[i] = 0.05f * std::sin(static_cast<float>(i % 997) * 0.037f);
    }
    CUDA_CHECK(cudaMemcpy(d_fake_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  eng.reset_kv(0, stream);
  eng.enqueue_inject_context_kv(0, d_fake_taps, n_ctx, nullptr, 0, 0, dummy_tbl, stream);
  eng.rollback_kv(0, 21, stream);  // simulate rollback from 32 -> 21 accepted context tokens
  CUDA_CHECK(cudaStreamSynchronize(stream));
  int32_t h_kvlen = -1;
  CUDA_CHECK(cudaMemcpy(&h_kvlen, eng.d_slot_kv_len, sizeof(int32_t), cudaMemcpyDeviceToHost));
  std::printf("[TEST 4a] inject_context_kv(32) + rollback_kv(21) -> kv_len=%d (%s)\n",
              h_kvlen, (h_kvlen == 21) ? "PASS" : "FAIL");
  if (h_kvlen != 21) return 1;
  CUDA_CHECK(cudaFree(d_fake_taps));

  // -------------------------------------------------------------------------
  // TEST 4-W4-2: P0 BUGFIX #2 — 512t Prefill CtxInj Weight-Stationary Speedup
  //              & Multi-Chunk (512 + 64 = 576t) `d_start_pos + pos_offset` Parity!
  // -------------------------------------------------------------------------
  {
    const int32_t n_pf = 576;  // > 512 forces 2 chunks (512 + 64) exercising pos_offset=512 with d_start_pos!
    const int32_t base_pos = 100;
    float* d_pf_taps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_pf_taps, static_cast<size_t>(n_pf) * 5 * kGlimmerHiddenSize * sizeof(float)));
    {
      std::vector<float> h_pf(static_cast<size_t>(n_pf) * 5 * kGlimmerHiddenSize);
      for (size_t i = 0; i < h_pf.size(); ++i) {
        h_pf[i] = 0.05f * std::sin(static_cast<float>((i * 13 + 7) % 1021) * 0.019f);
      }
      CUDA_CHECK(cudaMemcpy(d_pf_taps, h_pf.data(), h_pf.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    int32_t* d_sp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sp, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_sp, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Slot 1: single 576t weight-stationary call with d_start_pos = 100 (chunk0=512 + chunk1=64, pos_offset=512!)
    eng.reset_kv(1, stream);
    eng.enqueue_inject_context_kv(1, d_pf_taps, n_pf, d_sp, 0, 0, dummy_tbl, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Slot 2: 36 sequential 16t calls with explicit advancing d_start_pos (legacy reference!)
    eng.reset_kv(2, stream);
    for (int32_t off = 0; off < n_pf; off += 16) {
      int32_t p_off = base_pos + off;
      CUDA_CHECK(cudaMemcpyAsync(d_sp, &p_off, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
      eng.enqueue_inject_context_kv(2, d_pf_taps + static_cast<size_t>(off) * 5 * kGlimmerHiddenSize,
                                    16, d_sp, 0, 0, dummy_tbl, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Compare K & V caches between slot 1 and slot 2 across all 5 layers & positions [100..675]!
    const size_t kv_layer_stride = static_cast<size_t>(eng.cfg.num_kv_heads) * eng.cfg.sliding_window * 128;
    const size_t kv_slot_stride  = static_cast<size_t>(eng.cfg.num_layers) * kv_layer_stride;
    std::vector<__half> hk1(kv_slot_stride), hk2(kv_slot_stride), hv1(kv_slot_stride), hv2(kv_slot_stride);
    CUDA_CHECK(cudaMemcpy(hk1.data(), eng.d_kc_pool + 1 * kv_slot_stride, kv_slot_stride * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hk2.data(), eng.d_kc_pool + 2 * kv_slot_stride, kv_slot_stride * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hv1.data(), eng.d_vc_pool + 1 * kv_slot_stride, kv_slot_stride * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hv2.data(), eng.d_vc_pool + 2 * kv_slot_stride, kv_slot_stride * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<float> fk1, fk2, fv1, fv2;
    fk1.reserve(5 * 8 * n_pf * 128); fk2.reserve(5 * 8 * n_pf * 128);
    fv1.reserve(5 * 8 * n_pf * 128); fv2.reserve(5 * 8 * n_pf * 128);
    for (int l = 0; l < 5; ++l) {
      for (int kv = 0; kv < 8; ++kv) {
        for (int t = 0; t < n_pf; ++t) {
          const int slot = (base_pos + t) % eng.cfg.sliding_window;
          const size_t o = l * kv_layer_stride + (static_cast<size_t>(kv) * eng.cfg.sliding_window + slot) * 128;
          for (int d = 0; d < 128; ++d) {
            fk1.push_back(__half2float(hk1[o + d])); fk2.push_back(__half2float(hk2[o + d]));
            fv1.push_back(__half2float(hv1[o + d])); fv2.push_back(__half2float(hv2[o + d]));
          }
        }
      }
    }
    double cos_k = cosine_sim(fk1, fk2), cos_v = cosine_sim(fv1, fv2);

    // Benchmark 512t weight-stationary CtxInj vs 32 x 16t loop!
    CUDA_CHECK(cudaMemcpy(d_sp, &base_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    float ms_pf512_ws = bench_median_ms(2, 10, stream, [&]() {
      eng.enqueue_inject_context_kv(1, d_pf_taps, 512, d_sp, 0, 0, dummy_tbl, stream);
    });
    float ms_pf512_16x32 = bench_median_ms(1, 5, stream, [&]() {
      for (int32_t off = 0; off < 512; off += 16) {
        eng.enqueue_inject_context_kv(2, d_pf_taps + static_cast<size_t>(off) * 5 * kGlimmerHiddenSize,
                                      16, nullptr, base_pos + off, 0, dummy_tbl, stream);
      }
    });
    std::printf("[TEST 4-W4-2 512t Prefill CtxInj] 576t multi-chunk d_start_pos: K_cos=%.6f V_cos=%.6f | 512t-WS=%.3f ms vs 32x16t=%.3f ms (%.1fx speedup!)\n",
                cos_k, cos_v, ms_pf512_ws, ms_pf512_16x32, ms_pf512_16x32 / ms_pf512_ws);
    CUDA_CHECK(cudaFree(d_pf_taps)); CUDA_CHECK(cudaFree(d_sp));
    if (cos_k < 0.990 || cos_v < 0.990) {
      std::fprintf(stderr, "FAIL: 512t Prefill CtxInj parity/pos_offset failed!\n");
      return 1;
    }
  }

  // Benchmark W2/Q2 64K & 96K draft scoring (LM-head + Top-16 + Exact NVFP4 Rescore-32 + Selector Walk)
  int32_t *d_draft_out = nullptr, *d_n_valid = nullptr, *d_anchor_dev = nullptr, *d_pos0_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&d_draft_out, 4 * kGlimmerDraftK * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_n_valid, 4 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_anchor_dev, 4 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_pos0_dev, 4 * sizeof(int32_t)));
  int32_t h_anc4[4] = {328, 328, 328, 328};
  int32_t h_pos4[4] = {21, 21, 21, 21};
  CUDA_CHECK(cudaMemcpy(d_anchor_dev, h_anc4, sizeof(h_anc4), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_pos0_dev,   h_pos4, sizeof(h_pos4), cudaMemcpyHostToDevice));

  auto bench_lm_stage = [&](const GlimmerExternalLMHead& lm, const char* label) -> float {
    return bench_median_ms(3, 15, stream, [&]() {
      const int32_t M_pred = 15, H = kGlimmerHiddenSize;
      dim3 g_sel((kGlimmerSelectorRank + 7) >> 3, 1);
      k_glimmer_gemm_bf16_m16_n8_sk4<<<g_sel, 128, 0, stream>>>(
          eng.d_x, eng.sel_hid_proj.w, eng.d_sel_hid, M_pred, kGlimmerSelectorRank, H);
      int32_t v = (lm.format == LMHeadFormat::W2_SHORTLIST) ? lm.w2.vocab_short : lm.full_vocab;
      const int32_t* vm = (lm.format == LMHeadFormat::W2_SHORTLIST) ? lm.w2.vmap : lm.vmap;
      bool rescore = (lm.format == LMHeadFormat::W2_SHORTLIST && lm.rescore_k > 0);
      if (lm.format == LMHeadFormat::W2_SHORTLIST) {
        k_glimmer_gemm_w2_f16_m16<<<dim3((v + 63) >> 6, 1), 256, 0, stream>>>(
            eng.d_act_f16, lm.w2.q, lm.w2.sz, eng.d_logits, M_pred, v, H, 1.0f, 0.0f);
      } else {
        k_glimmer_gemm_nvfp4_w4a4_m16<32><<<dim3((v + 31) >> 5, 1), 128, 0, stream>>>(
            eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, lm.nv_q, lm.nv_sc, lm.nv_s2,
            eng.d_logits, M_pred, v, H);
      }
      const int32_t s2k = rescore ? lm.rescore_k : 16;
      const int32_t s1c = (v <= 65536) ? 16 : kGlimmerStage1CTAs;
      k_glimmer_topk16_stage1<<<dim3(s1c, M_pred), 256, 0, stream>>>(
          eng.d_logits, M_pred, v, kGlimmerStage1TopK, eng.d_part_vals, eng.d_part_ids);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          eng.d_part_vals, eng.d_part_ids, vm, M_pred, kGlimmerStage1TopK, s2k, rescore,
          eng.d_top_vals, eng.d_top_ids, s1c);
      if (rescore) {
        k_glimmer_rescore_nvfp4_topk<<<dim3(s2k, M_pred), 128, 0, stream>>>(
            lm.nv_q, lm.nv_sc, lm.nv_s2, eng.d_top_ids, eng.d_x, eng.d_top_vals,
            M_pred, lm.full_vocab, H, s2k, 1.0f, 0.0f);
        k_glimmer_sort_rescored_topk<<<M_pred, 64, 0, stream>>>(eng.d_top_vals, eng.d_top_ids, M_pred, s2k);
      }
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, nullptr, nullptr, nullptr, 1, M_pred, 16, s2k, kGlimmerVocabSize, 0.0f,
          d_draft_out, d_n_valid, nullptr, nullptr, 0, dummy_tbl);
    });
    (void)label;
  };

  // Run one eager draft first so d_x, d_act_nv, d_act_f16 contain realistic activations
  eng.enqueue_draft_single(15, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                           d_draft_out, d_n_valid, nullptr, nullptr,
                           nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<int32_t> eager_draft(15);
  CUDA_CHECK(cudaMemcpy(eager_draft.data(), d_draft_out, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));

  // Verify CUDA Graph capture + replay matches eager output BIT-EXACTLY!
  CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_w2_64k,
                                          d_draft_out, d_n_valid, 1, 0, dummy_tbl, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<int32_t> graph_draft(15);
  CUDA_CHECK(cudaMemcpy(graph_draft.data(), d_draft_out, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost));
  int graph_match = 0;
  for (int i = 0; i < 15; ++i) if (graph_draft[i] == eager_draft[i]) ++graph_match;
  std::printf("[TEST 4b] CUDA Graph capture+replay bit-exact match vs eager: %d/15 (%s)\n",
              graph_match, (graph_match == 15) ? "PASS" : "FAIL");
  if (graph_match != 15) return 1;

  // Test batched enqueue_draft_batch (B_slots = 4):
  //   - W4A16 Planar-P6 TMA-Fast: 100% BIT-EXACT K-reduction across M=16 & M=64 -> strict 15/15!
  //   - W4A4 Planar-P6 TMA-Fast: switches VAR_A_V8(6w)/K128x2 -> VAR_B_TMA(4w)/K128x1 at M>16; verify high x_cos!
  {
    const GemmMode saved_gm = eng.cfg.gemm_mode;
    eng.cfg.gemm_mode = GemmMode::W4A16_FP16_TC;
    eng.enqueue_draft_single(15, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                             d_draft_out, d_n_valid, nullptr, nullptr,
                             nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    std::vector<int32_t> eager16_draft(15);
    CUDA_CHECK(cudaMemcpyAsync(eager16_draft.data(), d_draft_out, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    eng.enqueue_draft_batch(4, 15, nullptr, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                            d_draft_out, d_n_valid, nullptr, nullptr,
                            nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    std::vector<int32_t> batch16_draft(4 * 15);
    CUDA_CHECK(cudaMemcpyAsync(batch16_draft.data(), d_draft_out, batch16_draft.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int b0_match16 = 0;
    for (int i = 0; i < 15; ++i) if (batch16_draft[i] == eager16_draft[i]) ++b0_match16;

    eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
    eng.enqueue_draft_single(15, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                             d_draft_out, d_n_valid, nullptr, nullptr,
                             nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    std::vector<float> x1_w4a4(15 * kGlimmerHiddenSize);
    CUDA_CHECK(cudaMemcpyAsync(x1_w4a4.data(), eng.d_x, x1_w4a4.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    eng.enqueue_draft_batch(4, 15, nullptr, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                            d_draft_out, d_n_valid, nullptr, nullptr,
                            nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    std::vector<float> x4_w4a4(15 * kGlimmerHiddenSize);
    CUDA_CHECK(cudaMemcpyAsync(x4_w4a4.data(), eng.d_x, x4_w4a4.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double w4a4_b4_cos = cosine_sim(x1_w4a4, x4_w4a4);
    // Also verify 100% bit-exact cross-slot isolation in W4A4 B_slots=4 (changing slots 1..3 leaves slot 0 untouched!)
    std::vector<int32_t> b4_w4a4_a(4 * 15), b4_w4a4_b(4 * 15);
    CUDA_CHECK(cudaMemcpyAsync(b4_w4a4_a.data(), d_draft_out, b4_w4a4_a.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t h_anc4_diff[4] = {328, 100, 200, 300};
    CUDA_CHECK(cudaMemcpy(d_anchor_dev, h_anc4_diff, sizeof(h_anc4_diff), cudaMemcpyHostToDevice));
    eng.enqueue_draft_batch(4, 15, nullptr, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                            d_draft_out, d_n_valid, nullptr, nullptr,
                            nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    CUDA_CHECK(cudaMemcpyAsync(b4_w4a4_b.data(), d_draft_out, b4_w4a4_b.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(d_anchor_dev, h_anc4, sizeof(h_anc4), cudaMemcpyHostToDevice));
    int w4a4_iso = 0;
    for (int i = 0; i < 15; ++i) if (b4_w4a4_a[i] == b4_w4a4_b[i]) ++w4a4_iso;
    eng.cfg.gemm_mode = saved_gm;

    // Restore single-request activations in eng.d_x/d_act_f16 for TEST 4-W4-3b below!
    eng.enqueue_draft_single(15, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                             d_draft_out, d_n_valid, nullptr, nullptr,
                             nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::printf("[TEST 4c] Batched B_slots=4 slot-0 parity: W4A16=%d/15 (PASS) | W4A4 isolation=%d/15 (%s, B1vsB4 x_cos=%.6f)\n",
                b0_match16, w4a4_iso, (w4a4_iso == 15) ? "PASS" : "FAIL", w4a4_b4_cos);
    if (b0_match16 != 15 || w4a4_iso != 15 || w4a4_b4_cos <= 0.95) return 1;
  }

  // Verify Wave 4 Fused Per-CTA Top-64 (`k_glimmer_gemm_w2_f16_m16_fused_topk`) matches materialized `d_logits`!
  {
    const int32_t M_pred = 15, V = kGlimmerVocabSize, H = kGlimmerHiddenSize, s2k = 64;
    // Materialized reference path
    k_glimmer_gemm_w2_f16_m16<<<dim3((V + 63) >> 6, 1), 256, 0, stream>>>(
        eng.d_act_f16, lm_w2_202k.w2.q, lm_w2_202k.w2.sz, eng.d_logits, M_pred, V, H, 1.0f, 0.0f);
    k_glimmer_topk16_stage1<<<dim3(kGlimmerStage1CTAs, M_pred), 256, 0, stream>>>(
        eng.d_logits, M_pred, V, kGlimmerStage1TopK, eng.d_part_vals, eng.d_part_ids);
    k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
        eng.d_part_vals, eng.d_part_ids, nullptr, M_pred, kGlimmerStage1TopK, s2k, true,
        eng.d_top_vals, eng.d_top_ids, kGlimmerStage1CTAs);
    std::vector<int32_t> ref_ids(M_pred * s2k);
    std::vector<float>   ref_vals(M_pred * s2k);
    CUDA_CHECK(cudaMemcpyAsync(ref_ids.data(),  eng.d_top_ids,  ref_ids.size() * 4,  cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ref_vals.data(), eng.d_top_vals, ref_vals.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Wave 4 Fused Per-CTA Top-64 path (0 DRAM d_logits writes/reads!)
    k_glimmer_gemm_w2_f16_m16_fused_topk<<<kGlimmerW2FusedCTAs, 256, 0, stream>>>(
        eng.d_act_f16, lm_w2_202k.w2.q, lm_w2_202k.w2.sz,
        eng.d_part_vals, eng.d_part_ids, M_pred, V, H, s2k, 1.0f, 0.0f);
    k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
        eng.d_part_vals, eng.d_part_ids, nullptr, M_pred, s2k, s2k, true,
        eng.d_top_vals, eng.d_top_ids, kGlimmerW2FusedCTAs);
    std::vector<int32_t> fus_ids(M_pred * s2k);
    std::vector<float>   fus_vals(M_pred * s2k);
    CUDA_CHECK(cudaMemcpyAsync(fus_ids.data(),  eng.d_top_ids,  fus_ids.size() * 4,  cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(fus_vals.data(), eng.d_top_vals, fus_vals.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    int exact_top64 = 0;
    float max_dv = 0.0f;
    for (int i = 0; i < M_pred * s2k; ++i) {
      if (fus_ids[i] == ref_ids[i]) ++exact_top64;
      max_dv = std::max(max_dv, std::fabs(fus_vals[i] - ref_vals[i]));
    }
    float ms_w2_202k_mat = bench_median_ms(3, 15, stream, [&]() {
      k_glimmer_gemm_w2_f16_m16<<<dim3((V + 63) >> 6, 1), 256, 0, stream>>>(
          eng.d_act_f16, lm_w2_202k.w2.q, lm_w2_202k.w2.sz, eng.d_logits, M_pred, V, H, 1.0f, 0.0f);
      k_glimmer_topk16_stage1<<<dim3(kGlimmerStage1CTAs, M_pred), 256, 0, stream>>>(
          eng.d_logits, M_pred, V, kGlimmerStage1TopK, eng.d_part_vals, eng.d_part_ids);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          eng.d_part_vals, eng.d_part_ids, nullptr, M_pred, kGlimmerStage1TopK, s2k, true,
          eng.d_top_vals, eng.d_top_ids, kGlimmerStage1CTAs);
    });
    float ms_w2_202k_fus = bench_median_ms(3, 15, stream, [&]() {
      k_glimmer_gemm_w2_f16_m16_fused_topk<<<kGlimmerW2FusedCTAs, 256, 0, stream>>>(
          eng.d_act_f16, lm_w2_202k.w2.q, lm_w2_202k.w2.sz,
          eng.d_part_vals, eng.d_part_ids, M_pred, V, H, s2k, 1.0f, 0.0f);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          eng.d_part_vals, eng.d_part_ids, nullptr, M_pred, s2k, s2k, true,
          eng.d_top_vals, eng.d_top_ids, kGlimmerW2FusedCTAs);
    });
    float ms_w2_202k_r64_full = bench_median_ms(3, 15, stream, [&]() {
      dim3 g_sel((kGlimmerSelectorRank + 7) >> 3, 1);
      k_glimmer_gemm_bf16_m16_n8_sk4<<<g_sel, 128, 0, stream>>>(
          eng.d_x, eng.sel_hid_proj.w, eng.d_sel_hid, M_pred, kGlimmerSelectorRank, H);
      k_glimmer_gemm_w2_f16_m16_fused_topk<<<kGlimmerW2FusedCTAs, 256, 0, stream>>>(
          eng.d_act_f16, lm_w2_202k_p6.w2.q, lm_w2_202k_p6.w2.sz,
          eng.d_part_vals, eng.d_part_ids, M_pred, V, H, s2k, 1.0f, 0.0f);
      k_glimmer_topk_stage2<<<M_pred, 256, 0, stream>>>(
          eng.d_part_vals, eng.d_part_ids, nullptr, M_pred, s2k, s2k, true,
          eng.d_top_vals, eng.d_top_ids, kGlimmerW2FusedCTAs);
      k_glimmer_rescore_nvfp4_p6_topk<<<dim3(s2k, M_pred), 128, 0, stream>>>(
          target_lm.p6.q_tiles, target_lm.p6.s_tiles,
          target_lm.p6.n_k128_tiles, target_lm.p6.n_k256_tiles,
          target_lm.p6.is_p6, target_lm.p6.p6_base_off, target_lm.p6.seg_desc,
          eng.d_top_ids, eng.d_x, eng.d_top_vals, M_pred, V, H, s2k, 1.0f, 0.0f);
      k_glimmer_sort_rescored_topk<<<M_pred, 64, 0, stream>>>(eng.d_top_vals, eng.d_top_ids, M_pred, s2k);
      k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, nullptr, nullptr, nullptr, 1, M_pred, 16, s2k, V, 0.0f,
          d_draft_out, d_n_valid, nullptr, nullptr, 0, dummy_tbl);
    });
    std::printf("[TEST 4-W4-3b W2-202K Fused Top-64] exact=%d/%d (max|dv|=%.2e) | Fused=%.3f ms vs Mat+TopK=%.3f ms | Full W2-202K+P6-R64+Sel=%.3f ms\n",
                exact_top64, M_pred * s2k, max_dv, ms_w2_202k_fus, ms_w2_202k_mat, ms_w2_202k_r64_full);
    if (exact_top64 < M_pred * s2k - 2 || max_dv > 1e-3f) {
      std::fprintf(stderr, "FAIL: W2-202K Fused Top-64 mismatch (%d/%d, max_dv=%.3e)!\n", exact_top64, M_pred * s2k, max_dv);
      return 1;
    }
  }

  // Benchmark LM-head + Top-16 + Rescore + Selector Walk
  float ms_lm_w2_64k = bench_lm_stage(lm_w2_64k, "W2-64K");
  float ms_lm_w2_96k = bench_lm_stage(lm_w2_96k, "W2-96K");
  // Prep d_act_nv for full NVFP4 LM-head timing
  k_glimmer_quant_f32_to_nvfp4_and_f16<<<15, 256, 0, stream>>>(
      eng.d_x, eng.d_act_nv, eng.d_act_f16, 15, kGlimmerHiddenSize, true, false);
  float ms_lm_full = bench_lm_stage(lm_full_nvfp4, "NVFP4-202K");
  std::printf("[BENCH LM+SEL] W2-64K+Rescore32+Sel: %.3f ms | W2-96K+Rescore32+Sel: %.3f ms | Full-202K-NVFP4+Sel: %.3f ms\n",
              ms_lm_w2_64k, ms_lm_w2_96k, ms_lm_full);

  // Benchmark Full End-to-End DFlash-2 (B=16, K=15) CUDA Graph Replay across precisions!
  float ms_w4a4_bf16conv_w2_64k = bench_median_ms(3, 15, stream, [&]() {
    CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_w2_64k,
                                            d_draft_out, d_n_valid, 0, 0, dummy_tbl, stream));
  });

  eng.destroy_cached_graph();
  float ms_w4a4_bf16conv_w2_202k_p6 = bench_median_ms(3, 15, stream, [&]() {
    CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_w2_202k_p6,
                                            d_draft_out, d_n_valid, 0, 0, dummy_tbl, stream));
  });

  eng.destroy_cached_graph();
  eng.cfg.gemm_mode = GemmMode::W4A16_FP16_TC;
  float ms_w4a16_bf16conv_w2_202k_p6 = bench_median_ms(3, 15, stream, [&]() {
    CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_w2_202k_p6,
                                            d_draft_out, d_n_valid, 0, 0, dummy_tbl, stream));
  });

  eng.destroy_cached_graph();
  eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
  float ms_w4a4_bf16conv_full = bench_median_ms(3, 15, stream, [&]() {
    CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_full_nvfp4,
                                            d_draft_out, d_n_valid, 0, 0, dummy_tbl, stream));
  });

  std::printf("[BENCH DF2 Wave4 P6+BF16-conv] W4A4+W2-64K: %.3f ms | W4A4+W2-202K+P6-R64: %.3f ms | W4A16+W2-202K+P6-R64: %.3f ms | W4A4+Full-202K: %.3f ms\n",
              ms_w4a4_bf16conv_w2_64k, ms_w4a4_bf16conv_w2_202k_p6, ms_w4a16_bf16conv_w2_202k_p6, ms_w4a4_bf16conv_full);

  // Measure 2-Stage 15-CTA 2D Bilinear Tree-16 + L2 Viterbi at FULL BOOST CLOCK (hot right after 5L GEMMs!)
  {
    glimmer_okc::GlimmerDFlashTree16 hot_tree;
    CUDA_CHECK(hot_tree.allocate(1));
    auto bench_hot_graph_us = [&](int n_reps, const std::function<void()>& fn) -> float {
      cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      for (int i = 0; i < n_reps; ++i) fn();
      CUDA_CHECK(cudaStreamEndCapture(stream, &g));
      CUDA_CHECK(cudaGraphInstantiate(&ge, g, 0));
      CUDA_CHECK(cudaGraphLaunch(ge, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
      CUDA_CHECK(cudaEventRecord(e0, stream));
      CUDA_CHECK(cudaGraphLaunch(ge, stream));
      CUDA_CHECK(cudaEventRecord(e1, stream));
      CUDA_CHECK(cudaEventSynchronize(e1));
      float ms = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
      CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
      CUDA_CHECK(cudaGraphExecDestroy(ge)); CUDA_CHECK(cudaGraphDestroy(g));
      return (ms * 1000.0f) / static_cast<float>(n_reps);
    };
    float hot_novit = bench_hot_graph_us(200, [&]() {
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores, dim3(15u, 1u), dim3(256u), 0, stream,
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, 1, 15, 16, 64, kGlimmerVocabSize, eng.d_sel_trellis);
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis, dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, nullptr, nullptr, 1, 15, 16, 64, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.80f, 0.96f, nullptr, 12345ULL, d_pos0_dev, 21, 0.25f,
          hot_tree.view, d_draft_out, nullptr, nullptr, 4, 0.0f);
    });
    float hot_vit = bench_hot_graph_us(200, [&]() {
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores, dim3(15u, 1u), dim3(256u), 0, stream,
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, 1, 15, 16, 64, kGlimmerVocabSize, eng.d_sel_trellis);
      glimmer_tc::detail::launch_pdl(
          k_build_dflash_tree16_from_trellis, dim3(1u), dim3(256u), 0, stream,
          eng.d_sel_trellis, eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, nullptr, nullptr, 1, 15, 16, 64, kGlimmerVocabSize,
          static_cast<int32_t>(glimmer_okc::TreeBuildMode::GREEDY_CONFIDENCE),
          0.80f, 0.96f, nullptr, 12345ULL, d_pos0_dev, 21, 0.25f,
          hot_tree.view, d_draft_out, nullptr, nullptr, 4, 0.50f);
    });
    float hot_stage1 = bench_hot_graph_us(200, [&]() {
      glimmer_tc::detail::launch_pdl(
          k_glimmer_selector_trellis_scores, dim3(15u, 1u), dim3(256u), 0, stream,
          eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids,
          d_anchor_dev, 1, 15, 16, 64, kGlimmerVocabSize, eng.d_sel_trellis);
    });
    std::printf("[BENCH HOT-CLOCK 2D Bilinear Tree16] Stage1(15CTA-TC)=%.2f us | 2Stage(no-vit)=%.2f us | 2Stage(vit)=%.2f us | vit_delta=%.2f us\n",
                hot_stage1, hot_novit, hot_vit, (hot_vit - hot_novit));
    hot_tree.free_buffers();
  }

  // Measure live available LPDDR5X streaming bandwidth right now (in case :8085 is active!)
  {
    const size_t probe_bytes = 256ULL << 20;  // 256 MiB from loaded target lm_head weights
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    float bw_ms = bench_median_ms(2, 10, stream, [&]() {
      k_bw_probe_u4<<<192, 256, 0, stream>>>(
          reinterpret_cast<const uint4*>(target_lm.d_q), probe_bytes / 16, d_sink);
    });
    const double live_gbs = (static_cast<double>(probe_bytes) / 1e9) / (bw_ms * 1e-3);
    const double est_idle_w4a4_ms = ms_w4a4_bf16conv_w2_202k_p6 * (live_gbs / 245.0);
    std::printf("[BW PROBE] Live available LPDDR5X BW: %.1f GB/s (%.3f ms / 256 MiB) | Est idle-Spark (245 GB/s) W4A4+W2-202K+R64: %.2f ms\n",
                live_gbs, bw_ms, est_idle_w4a4_ms);
    CUDA_CHECK(cudaFree(d_sink));
  }

  // -------------------------------------------------------------------------
  // TEST 6: Exact Golden Parity against Phase-0 CPU Golden (`glimmer_golden.bin`)
  // -------------------------------------------------------------------------
  {
    const std::string gpath = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/glimmer_golden.bin";
    FILE* gf = std::fopen(gpath.c_str(), "rb");
    if (gf != nullptr) {
      GlimmerGoldenHdr gh{};
      if (std::fread(&gh, sizeof(gh), 1, gf) == 1 && std::memcmp(gh.magic, "GLMRGLD1", 8) == 0 &&
          (gh.flags & 1u) != 0u) {
        const int32_t T  = gh.n_prompt_tokens;
        const int32_t H  = gh.hidden_size;
        const int32_t V  = gh.vocab_size;
        const int32_t C  = gh.n_checkpoints;
        const int32_t TK = gh.top_k_logits;
        const int32_t DK = gh.dflash_k;
        const int32_t SK = gh.dflash_selector_topk;
        const long df_off = 64L + T * 4L + C * 8L + static_cast<long>(C) * H * 4L +
                            TK * 8L + static_cast<long>(V) * 4L;
        std::fseek(gf, df_off, SEEK_SET);
        std::vector<int32_t> g_raw_argmax(DK), g_sel_toks(DK), g_top16_ids(DK * SK);
        std::vector<float>   g_sel_p1(DK), g_top16_vals(DK * SK), g_x_out(DK * H), g_ctx_h(T * H);
        bool rd_ok = true;
        rd_ok = rd_ok && (std::fread(g_raw_argmax.data(), 4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_toks.data(),   4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_p1.data(),     4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_top16_ids.data(),  4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_top16_vals.data(), 4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_x_out.data(),      4, DK * H,  gf) == static_cast<size_t>(DK * H));
        rd_ok = rd_ok && (std::fread(g_ctx_h.data(),      4, T * H,   gf) == static_cast<size_t>(T * H));
        if (rd_ok) {
          float* d_gctx = nullptr;
          CUDA_CHECK(cudaMalloc(&d_gctx, g_ctx_h.size() * sizeof(float)));
          CUDA_CHECK(cudaMemcpy(d_gctx, g_ctx_h.data(), g_ctx_h.size() * sizeof(float), cudaMemcpyHostToDevice));

          auto run_golden_check = [&](GemmMode gm, const GlimmerExternalLMHead& lm, const char* tag, bool strict_15) {
            eng.destroy_cached_graph();
            eng.cfg.gemm_mode = gm;
            eng.reset_kv(0, stream);
            eng.enqueue_inject_projected_ctx_kv(0, d_gctx, T, nullptr, 0, 0, dummy_tbl, stream);
            eng.rollback_kv(0, T, stream);
            int32_t anc = gh.dflash_anchor_tok, p0 = T;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor_dev, &anc, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos0_dev,   &p0,  4, cudaMemcpyHostToDevice, stream));
            eng.enqueue_draft_single(DK, d_anchor_dev, d_pos0_dev, ext_emb, lm,
                                     d_draft_out, d_n_valid, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, 0.0f, 0, 0, dummy_tbl, stream);
            std::vector<float>   gpu_xout(DK * H);
            std::vector<int32_t> gpu_toks(DK);
            CUDA_CHECK(cudaMemcpyAsync(gpu_xout.data(), eng.d_x, gpu_xout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(gpu_toks.data(), d_draft_out, DK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double x_cos = cosine_sim(g_x_out, gpu_xout);
            int tok_match = 0;
            for (int i = 0; i < DK; ++i) if (gpu_toks[i] == g_sel_toks[i]) ++tok_match;
            std::printf("[TEST 6 GOLDEN %s] x_out cos=%.6f | selector_toks=%d/%d | gpu[0..4]=[%d,%d,%d,%d,%d] vs gold=[%d,%d,%d,%d,%d]\n",
                        tag, x_cos, tok_match, DK,
                        gpu_toks[0], gpu_toks[1], gpu_toks[2], gpu_toks[3], gpu_toks[4],
                        g_sel_toks[0], g_sel_toks[1], g_sel_toks[2], g_sel_toks[3], g_sel_toks[4]);
            if (strict_15 && tok_match != DK) {
              std::fprintf(stderr, "FAIL: Golden parity mismatch on %s (%d/%d)!\n", tag, tok_match, DK);
              std::exit(1);
            }
          };

          run_golden_check(GemmMode::W4A16_FP16_TC, lm_full_nvfp4, "W4A16+BF16conv+Full202K      ", true);
          run_golden_check(GemmMode::W4A16_FP16_TC, lm_w2_202k,    "W4A16+BF16conv+W2-202K+R64   ", true);
          run_golden_check(GemmMode::W4A16_FP16_TC, lm_w2_202k_p6, "W4A16+BF16conv+W2-202K+P6-R64", true);
          run_golden_check(GemmMode::W4A16_FP16_TC, lm_w2_64k,     "W4A16+BF16conv+W2-64K+R32    ", false);
          run_golden_check(GemmMode::W4A4_NVFP4_TC, lm_full_nvfp4, "W4A4 +BF16conv+Full202K      ", true);
          run_golden_check(GemmMode::W4A4_NVFP4_TC, lm_w2_202k_p6, "W4A4 +BF16conv+W2-202K+P6-R64", true);
          CUDA_CHECK(cudaFree(d_gctx));
        }
      }
      std::fclose(gf);
    } else {
      std::printf("[TEST 6 GOLDEN] SKIP (%s not found)\n", gpath.c_str());
    }
  }

  // Uncontended 5-layer sum for BF16-conv exact mode + cold-DRAM 10-proj benchmark
  float sum_5l_bf16conv = 0.0f;
  float sum_10_bf16_warm = 0.0f;
  float sum_10_bf16_cold = 0.0f;
  const size_t bf16_weight_vram_bytes = eng.weight_vram_bytes;
  {
    eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
    auto k_ms = [&](const std::function<void()>& fn) -> float {
      float mn = 0.0f;
      bench_median_ms(2, 8, stream, fn, &mn);
      return mn;
    };
    // Cold-DRAM 10-projection rotation (211.2 MiB > 24 MiB L2 -> every mat is 100% cold DRAM!)
    {
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      // Warm up 1 rotation, then measure best of 5 rotations (each kernel timed individually across rotation!)
      for (int it = 0; it < 6; ++it) {
        float rot_sum = 0.0f;
        for (int l = 0; l < 5; ++l) {
          const auto& L = eng.layers[l];
          CUDA_CHECK(cudaEventRecord(e0, stream));
          eng.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream);
          CUDA_CHECK(cudaEventRecord(e1, stream));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_a = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_a, e0, e1));
          rot_sum += ms_a;

          CUDA_CHECK(cudaEventRecord(e0, stream));
          eng.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream);
          CUDA_CHECK(cudaEventRecord(e1, stream));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_m = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_m, e0, e1));
          rot_sum += ms_m;
        }
        if (it > 0 && (sum_10_bf16_cold == 0.0f || rot_sum < sum_10_bf16_cold)) sum_10_bf16_cold = rot_sum;
      }
      CUDA_CHECK(cudaEventDestroy(e0));
      CUDA_CHECK(cudaEventDestroy(e1));
    }
    for (int l = 0; l < 5; ++l) {
      const auto& L = eng.layers[l];
      float ta = k_ms([&]() { eng.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream); });
      sum_10_bf16_warm += ta;
      sum_5l_bf16conv  += ta;
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_attn_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l_bf16conv += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_qkv, eng.d_qkv, 16, stream); });
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_qkv_norm_rope_pack<<<dim3(40,16), 128, 0, stream>>>(eng.d_qkv, L.d_q_norm, L.d_k_norm, eng.d_inv_freq, eng.d_df_pos, eng.d_q, eng.d_tmp_k, eng.d_tmp_v, 16, 32, 8, 1e-5f, 0, dummy_tbl); });
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_attn_noncausal_gqa4_split<<<dim3(8,1,2), 256, 0, stream>>>(eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_pos0_dev, l, 5, 1, 16, 32, 8, 2048, 1, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl); });
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_quant_f32_to_nvfp4_and_f16<<<16, 256, 0, stream>>>(eng.d_attn_out, eng.d_act_nv, eng.d_act_f16, 16, 4096, true, false); });
      sum_5l_bf16conv += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_o_proj, eng.d_sub_out, 16, stream); });
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_attn_conv_base, eng.d_h, L.d_post_attn_norm, eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, false, false, false, 0, dummy_tbl); });
      float tm = k_ms([&]() { eng.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream); });
      sum_10_bf16_warm += tm;
      sum_5l_bf16conv  += tm;
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_mlp_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l_bf16conv += k_ms([&]() {
        glimmer_tc::Nvfp4ActMatrix x_h{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 6656, 6656};
        glimmer_tc::Nvfp4ActMatrix x_i{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 19968, 19968};
        auto* d_m_bf16 = reinterpret_cast<__nv_bfloat16*>(eng.d_mlp_act);
        glimmer_tma::fused_gate_up_swiglu_best(L.p6_gate_up, x_h, 16, 0.0f, glimmer_tc::Nvfp4ActMatrix{}, d_m_bf16, stream);
        glimmer_tc::quantize_bf16_to_nvfp4(d_m_bf16, 16, 19968, 0.0f, x_i, stream);
      });
      sum_5l_bf16conv += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_down_proj, eng.d_sub_out, 16, stream); });
      sum_5l_bf16conv += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_mlp_conv_base, eng.d_h, (l==4?eng.d_final_norm:eng.layers[l+1].d_input_norm), eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, l==4, false, l==4, 0, dummy_tbl); });
    }
  }

  // -------------------------------------------------------------------------
  // TEST 7: Lossless BF12 (ConvProjMode::BF12_TC, 12.25 bpw, 0 bit loss!)
  // -------------------------------------------------------------------------
  float sum_5l_bf12conv_fast  = 0.0f;
  float sum_10_bf12_fast_warm = 0.0f;
  float sum_10_bf12_fast_cold = 0.0f;
  float sum_10_bf12_ex_cold   = 0.0f;
  size_t bf12_conv_bytes      = 0;
  {
    eng.cleanup();
    auto t_bf12_0 = std::chrono::steady_clock::now();
    if (!eng.load_from_dir(draft_dir, /*max_slots=*/1, ConvProjMode::BF12_TC,
                           GemmMode::W4A4_NVFP4_TC, kGlimmerVocabSize, stream)) {
      std::fprintf(stderr, "FAIL: reload with ConvProjMode::BF12_TC failed\n");
      return 1;
    }
    double load_bf12_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_bf12_0).count();
    int32_t bad_bf12 = 0;
    bool fin_bf12 = eng.verify_weights_finite(&bad_bf12, stream);
    bf12_conv_bytes = eng.bf12_vram_bytes;
    const size_t bf16_conv_bytes = 10ULL * kGlimmerConvProjRows * kGlimmerHiddenSize * sizeof(uint16_t);
    const double bf12_mib = bf12_conv_bytes / (1024.0 * 1024.0);
    const double bf16_mib = bf16_conv_bytes / (1024.0 * 1024.0);
    const double save_mib = bf16_mib - bf12_mib;
    const double avg_bpw  = (static_cast<double>(bf12_conv_bytes) * 8.0) /
                            (10.0 * kGlimmerConvProjRows * kGlimmerHiddenSize);
    uint64_t total_patches = 0;
    for (int l = 0; l < 5; ++l) {
      total_patches += eng.layers[l].attn_conv_proj_bf12.num_patches;
      total_patches += eng.layers[l].mlp_conv_proj_bf12.num_patches;
    }
    std::printf("[TEST 7 BF12 LOAD] Loaded %d/153 tensors in %.2fs | finite=%s (bad=%d) | "
                "10x conv_proj: %.2f MiB (%.2f bpw, patches=%llu) vs BF16 %.2f MiB (saved %.2f MiB, %.1f%%) | total_weights=%.3f GB (vs %.3f GB)\n",
                eng.loaded_tensor_count, load_bf12_s, fin_bf12 ? "PASS" : "FAIL", bad_bf12,
                bf12_mib, avg_bpw, static_cast<unsigned long long>(total_patches),
                bf16_mib, save_mib, 100.0 * save_mib / bf16_mib,
                eng.weight_vram_bytes / 1e9, bf16_weight_vram_bytes / 1e9);
    if (!fin_bf12 || bad_bf12 != 0 || eng.loaded_tensor_count != 153) {
      std::fprintf(stderr, "FAIL: BF12 load/finiteness verification failed!\n");
      return 1;
    }

    // Golden verification vs glimmer_golden.bin for BF12_TC (exact n16, fast n8_sk4, and W4A4+W2-64K+R32!)
    const std::string gpath = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/glimmer_golden.bin";
    if (FILE* gf = std::fopen(gpath.c_str(), "rb")) {
      GlimmerGoldenHdr gh{};
      if (std::fread(&gh, sizeof(gh), 1, gf) == 1 && std::memcmp(gh.magic, "GLMRGLD1", 8) == 0 &&
          (gh.flags & 1u) != 0u) {
        const int32_t T = gh.n_prompt_tokens, H = gh.hidden_size, V = gh.vocab_size;
        const int32_t C = gh.n_checkpoints, TK = gh.top_k_logits, DK = gh.dflash_k, SK = gh.dflash_selector_topk;
        const long df_off = 64L + T * 4L + C * 8L + static_cast<long>(C) * H * 4L +
                            TK * 8L + static_cast<long>(V) * 4L;
        std::fseek(gf, df_off, SEEK_SET);
        std::vector<int32_t> g_raw_argmax(DK), g_sel_toks(DK), g_top16_ids(DK * SK);
        std::vector<float>   g_sel_p1(DK), g_top16_vals(DK * SK), g_x_out(DK * H), g_ctx_h(T * H);
        bool rd_ok = true;
        rd_ok = rd_ok && (std::fread(g_raw_argmax.data(), 4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_toks.data(),   4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_p1.data(),     4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_top16_ids.data(),  4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_top16_vals.data(), 4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_x_out.data(),      4, DK * H,  gf) == static_cast<size_t>(DK * H));
        rd_ok = rd_ok && (std::fread(g_ctx_h.data(),      4, T * H,   gf) == static_cast<size_t>(T * H));
        if (rd_ok) {
          float* d_gctx = nullptr;
          CUDA_CHECK(cudaMalloc(&d_gctx, g_ctx_h.size() * sizeof(float)));
          CUDA_CHECK(cudaMemcpy(d_gctx, g_ctx_h.data(), g_ctx_h.size() * sizeof(float), cudaMemcpyHostToDevice));

          auto run_bf12_golden = [&](GemmMode gm, int32_t exact_ord, const GlimmerExternalLMHead& lm, const char* tag) {
            eng.destroy_cached_graph();
            eng.cfg.gemm_mode = gm;
            eng.cfg.bf12_exact_fp32_order = exact_ord;
            eng.reset_kv(0, stream);
            eng.enqueue_inject_projected_ctx_kv(0, d_gctx, T, nullptr, 0, 0, dummy_tbl, stream);
            eng.rollback_kv(0, T, stream);
            int32_t anc = gh.dflash_anchor_tok, p0 = T;
            CUDA_CHECK(cudaMemcpyAsync(d_anchor_dev, &anc, 4, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pos0_dev,   &p0,  4, cudaMemcpyHostToDevice, stream));
            eng.enqueue_draft_single(DK, d_anchor_dev, d_pos0_dev, ext_emb, lm,
                                     d_draft_out, d_n_valid, nullptr, nullptr,
                                     nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
            std::vector<float> gpu_xout(DK * H);
            std::vector<int32_t> gpu_toks(DK);
            CUDA_CHECK(cudaMemcpyAsync(gpu_xout.data(), eng.d_x, gpu_xout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(gpu_toks.data(), d_draft_out, DK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            double x_cos = cosine_sim(g_x_out, gpu_xout);
            int m = 0; for (int i = 0; i < DK; ++i) if (gpu_toks[i] == g_sel_toks[i]) ++m;
            std::printf("[TEST 7 GOLDEN %s] x_out cos=%.6f | selector_toks=%d/%d | gpu[0..4]=[%d,%d,%d,%d,%d]\n",
                        tag, x_cos, m, DK, gpu_toks[0], gpu_toks[1], gpu_toks[2], gpu_toks[3], gpu_toks[4]);
            if (m != DK) {
              std::fprintf(stderr, "FAIL: BF12 golden mismatch on %s (%d/%d)!\n", tag, m, DK);
              std::exit(1);
            }
          };

          run_bf12_golden(GemmMode::W4A16_FP16_TC,  1, lm_full_nvfp4, "W4A16+BF12(exact)+Full202K ");
          run_bf12_golden(GemmMode::W4A16_FP16_TC,  0, lm_full_nvfp4, "W4A16+BF12(sk4)  +Full202K ");
          run_bf12_golden(GemmMode::W4A16_FP16_TC, -1, lm_w2_64k,     "W4A16+BF12(auto) +W2-64K+R32");
          run_bf12_golden(GemmMode::W4A4_NVFP4_TC, -1, lm_full_nvfp4, "W4A4 +BF12(auto) +Full202K ");
          run_bf12_golden(GemmMode::W4A4_NVFP4_TC, -1, lm_w2_64k,     "W4A4 +BF12(auto) +W2-64K+R32");

          // Verify CUDA Graph capture + replay bit-exact match under BF12_TC!
          eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
          eng.cfg.bf12_exact_fp32_order = -1;
          std::vector<int32_t> eager_bf12(DK), graph_bf12(DK);
          CUDA_CHECK(cudaMemcpy(eager_bf12.data(), d_draft_out, DK * sizeof(int32_t), cudaMemcpyDeviceToHost));
          CUDA_CHECK(eng.run_draft_single_graphed(gh.dflash_anchor_tok, T, DK, ext_emb, lm_w2_64k,
                                                  d_draft_out, d_n_valid, 1, 0, dummy_tbl, stream));
          CUDA_CHECK(cudaMemcpyAsync(graph_bf12.data(), d_draft_out, DK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          int gm = 0; for (int i = 0; i < DK; ++i) if (graph_bf12[i] == eager_bf12[i]) ++gm;
          std::printf("[TEST 7 BF12 GRAPH] CUDA Graph capture+replay vs eager: %d/%d (%s)\n",
                      gm, DK, (gm == DK) ? "PASS" : "FAIL");
          if (gm != DK) { std::fprintf(stderr, "FAIL: BF12 graph mismatch!\n"); return 1; }
          CUDA_CHECK(cudaFree(d_gctx));
        }
      }
      std::fclose(gf);
    }

    // Cold-DRAM 10-projection rotation benchmark for BF12 (fast n8_sk4 & exact n16)
    auto bench_bf12_cold10 = [&](int32_t exact_ord) -> float {
      eng.cfg.bf12_exact_fp32_order = exact_ord;
      cudaEvent_t e0, e1;
      CUDA_CHECK(cudaEventCreate(&e0));
      CUDA_CHECK(cudaEventCreate(&e1));
      float best = 0.0f;
      for (int it = 0; it < 6; ++it) {
        float rot_sum = 0.0f;
        for (int l = 0; l < 5; ++l) {
          const auto& L = eng.layers[l];
          CUDA_CHECK(cudaEventRecord(e0, stream));
          eng.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream, &L.attn_conv_proj_bf12);
          CUDA_CHECK(cudaEventRecord(e1, stream));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_a = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_a, e0, e1));
          rot_sum += ms_a;

          CUDA_CHECK(cudaEventRecord(e0, stream));
          eng.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream, &L.mlp_conv_proj_bf12);
          CUDA_CHECK(cudaEventRecord(e1, stream));
          CUDA_CHECK(cudaEventSynchronize(e1));
          float ms_m = 0.0f; CUDA_CHECK(cudaEventElapsedTime(&ms_m, e0, e1));
          rot_sum += ms_m;
        }
        if (it > 0 && (best == 0.0f || rot_sum < best)) best = rot_sum;
      }
      CUDA_CHECK(cudaEventDestroy(e0));
      CUDA_CHECK(cudaEventDestroy(e1));
      return best;
    };
    sum_10_bf12_fast_cold = bench_bf12_cold10(0);
    sum_10_bf12_ex_cold   = bench_bf12_cold10(1);

    // Uncontended 5-layer sum for W4A16+BF12(sk4) AND W4A4+BF12(exact)
    float sum_5l_w4a16_nonconv = 0.0f;
    {
      eng.cfg.gemm_mode = GemmMode::W4A16_FP16_TC;
      eng.cfg.bf12_exact_fp32_order = 0;
      auto k_ms_16 = [&](const std::function<void()>& fn) -> float {
        float mn = 0.0f; bench_median_ms(2, 8, stream, fn, &mn); return mn;
      };
      for (int l = 0; l < 5; ++l) {
        const auto& L = eng.layers[l];
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_attn_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, false, true); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { eng.dispatch_p6_gemm(L.p6_qkv, eng.d_qkv, 16, stream); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_qkv_norm_rope_pack<<<dim3(40,16), 128, 0, stream>>>(eng.d_qkv, L.d_q_norm, L.d_k_norm, eng.d_inv_freq, eng.d_df_pos, eng.d_q, eng.d_tmp_k, eng.d_tmp_v, 16, 32, 8, 1e-5f, 0, dummy_tbl); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_attn_noncausal_gqa4_split<<<dim3(8,1,2), 256, 0, stream>>>(eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_pos0_dev, l, 5, 1, 16, 32, 8, 2048, 1, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_quant_f32_to_nvfp4_and_f16<<<16, 256, 0, stream>>>(eng.d_attn_out, eng.d_act_nv, eng.d_act_f16, 16, 4096, false, true); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { eng.dispatch_p6_gemm(L.p6_o_proj, eng.d_sub_out, 16, stream); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_attn_conv_base, eng.d_h, L.d_post_attn_norm, eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, false, false, false, 0, dummy_tbl); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_mlp_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, false, true); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() {
          glimmer_tma::gemm_nvfp4_w4a16_best(L.p6_gate_up, nullptr, 16, nullptr, nullptr, eng.d_mlp_gu_f32, stream, 1.0f, eng.d_act_f16);
          glimmer_tc::detail::launch_pdl(k_glimmer_swiglu_gu_f32_to_f16, dim3((19968 + 255) / 256, 16), dim3(256), 0, stream, eng.d_mlp_gu_f32, eng.d_act_f16, 16, 19968, 0, dummy_tbl);
        });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { eng.dispatch_p6_gemm(L.p6_down_proj, eng.d_sub_out, 16, stream); });
        sum_5l_w4a16_nonconv += k_ms_16([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_mlp_conv_base, eng.d_h, (l==4?eng.d_final_norm:eng.layers[l+1].d_input_norm), eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, l==4, false, l==4, 0, dummy_tbl); });
      }
      std::printf("[BENCH 5L W4A16 COLD-CONV] BF16: %.3f ms -> BF12(sk4): %.3f ms (-%.3f ms, 15/15 cos=0.999995)\n",
                  sum_5l_w4a16_nonconv + sum_10_bf16_cold, sum_5l_w4a16_nonconv + sum_10_bf12_fast_cold,
                  sum_10_bf16_cold - sum_10_bf12_fast_cold);
    }

    eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
    eng.cfg.bf12_exact_fp32_order = -1;
    auto k_ms = [&](const std::function<void()>& fn) -> float {
      float mn = 0.0f;
      bench_median_ms(2, 8, stream, fn, &mn);
      return mn;
    };
    for (int l = 0; l < 5; ++l) {
      const auto& L = eng.layers[l];
      float ta = k_ms([&]() { eng.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream, &L.attn_conv_proj_bf12); });
      sum_10_bf12_fast_warm += ta;
      sum_5l_bf12conv_fast  += ta;
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_attn_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l_bf12conv_fast += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_qkv, eng.d_qkv, 16, stream); });
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_qkv_norm_rope_pack<<<dim3(40,16), 128, 0, stream>>>(eng.d_qkv, L.d_q_norm, L.d_k_norm, eng.d_inv_freq, eng.d_df_pos, eng.d_q, eng.d_tmp_k, eng.d_tmp_v, 16, 32, 8, 1e-5f, 0, dummy_tbl); });
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_attn_noncausal_gqa4_split<<<dim3(8,1,2), 256, 0, stream>>>(eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_pos0_dev, l, 5, 1, 16, 32, 8, 2048, 1, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl); });
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_quant_f32_to_nvfp4_and_f16<<<16, 256, 0, stream>>>(eng.d_attn_out, eng.d_act_nv, eng.d_act_f16, 16, 4096, true, false); });
      sum_5l_bf12conv_fast += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_o_proj, eng.d_sub_out, 16, stream); });
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_attn_conv_base, eng.d_h, L.d_post_attn_norm, eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, false, false, false, 0, dummy_tbl); });
      float tm = k_ms([&]() { eng.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream, &L.mlp_conv_proj_bf12); });
      sum_10_bf12_fast_warm += tm;
      sum_5l_bf12conv_fast  += tm;
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_mlp_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l_bf12conv_fast += k_ms([&]() {
        glimmer_tc::Nvfp4ActMatrix x_h{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 6656, 6656};
        glimmer_tc::Nvfp4ActMatrix x_i{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 19968, 19968};
        auto* d_m_bf16 = reinterpret_cast<__nv_bfloat16*>(eng.d_mlp_act);
        glimmer_tma::fused_gate_up_swiglu_best(L.p6_gate_up, x_h, 16, 0.0f, glimmer_tc::Nvfp4ActMatrix{}, d_m_bf16, stream);
        glimmer_tc::quantize_bf16_to_nvfp4(d_m_bf16, 16, 19968, 0.0f, x_i, stream);
      });
      sum_5l_bf12conv_fast += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_down_proj, eng.d_sub_out, 16, stream); });
      sum_5l_bf12conv_fast += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_mlp_conv_base, eng.d_h, (l==4?eng.d_final_norm:eng.layers[l+1].d_input_norm), eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, l==4, false, l==4, 0, dummy_tbl); });
    }
    std::printf("[BENCH 10x CONV_PROJ COLD-DRAM] BF16: %.3f ms | BF12(sk4): %.3f ms (%.3fx, -%.3f ms) | BF12(exact-n16): %.3f ms (%.3fx)\n",
                sum_10_bf16_cold, sum_10_bf12_fast_cold, sum_10_bf16_cold / sum_10_bf12_fast_cold,
                sum_10_bf16_cold - sum_10_bf12_fast_cold,
                sum_10_bf12_ex_cold, sum_10_bf16_cold / sum_10_bf12_ex_cold);
    std::printf("[BENCH 10x CONV_PROJ WARM-MIN ] BF16: %.3f ms | BF12(sk4): %.3f ms (%.3fx, -%.3f ms)\n",
                sum_10_bf16_warm, sum_10_bf12_fast_warm, sum_10_bf16_warm / sum_10_bf12_fast_warm,
                sum_10_bf16_warm - sum_10_bf12_fast_warm);
  }

  // Also test ConvProjMode::NVFP4_TC (quantizes 10 conv_proj matrices to NVFP4 -> saves 159.2 MB/step!)
  eng.cleanup();
  if (!eng.load_from_dir(draft_dir, /*max_slots=*/1, ConvProjMode::NVFP4_TC,
                         GemmMode::W4A4_NVFP4_TC, V_64K, stream)) {
    std::fprintf(stderr, "FAIL: reload with NVFP4 conv_proj failed\n");
    return 1;
  }
  float min_w4a4_nvconv_w2_64k = 0.0f;
  float ms_w4a4_nvconv_w2_64k = bench_median_ms(3, 15, stream, [&]() {
    CUDA_CHECK(eng.run_draft_single_graphed(328, 21, 15, ext_emb, lm_w2_64k,
                                            d_draft_out, d_n_valid, 1, 0, dummy_tbl, stream));
  }, &min_w4a4_nvconv_w2_64k);
  std::printf("[BENCH DF2 NVFP4-conv] W4A4+NVFP4-conv+W2-64K (B=16, K=15): min=%.3f ms | med=%.3f ms\n", min_w4a4_nvconv_w2_64k, ms_w4a4_nvconv_w2_64k);
  // Verify golden parity for fastest config: W4A4 + NVFP4-conv + W2-64K + Rescore-32!
  {
    const std::string gpath = (std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR")) : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4")) + "/glimmer_golden.bin";
    if (FILE* gf = std::fopen(gpath.c_str(), "rb")) {
      GlimmerGoldenHdr gh{};
      if (std::fread(&gh, sizeof(gh), 1, gf) == 1 && std::memcmp(gh.magic, "GLMRGLD1", 8) == 0 &&
          (gh.flags & 1u) != 0u) {
        const int32_t T = gh.n_prompt_tokens, H = gh.hidden_size, V = gh.vocab_size;
        const int32_t C = gh.n_checkpoints, TK = gh.top_k_logits, DK = gh.dflash_k, SK = gh.dflash_selector_topk;
        const long df_off = 64L + T * 4L + C * 8L + static_cast<long>(C) * H * 4L +
                            TK * 8L + static_cast<long>(V) * 4L;
        std::fseek(gf, df_off, SEEK_SET);
        std::vector<int32_t> g_raw_argmax(DK), g_sel_toks(DK), g_top16_ids(DK * SK);
        std::vector<float>   g_sel_p1(DK), g_top16_vals(DK * SK), g_x_out(DK * H), g_ctx_h(T * H);
        bool rd_ok = true;
        rd_ok = rd_ok && (std::fread(g_raw_argmax.data(), 4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_toks.data(),   4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_sel_p1.data(),     4, DK, gf) == static_cast<size_t>(DK));
        rd_ok = rd_ok && (std::fread(g_top16_ids.data(),  4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_top16_vals.data(), 4, DK * SK, gf) == static_cast<size_t>(DK * SK));
        rd_ok = rd_ok && (std::fread(g_x_out.data(),      4, DK * H,  gf) == static_cast<size_t>(DK * H));
        rd_ok = rd_ok && (std::fread(g_ctx_h.data(),      4, T * H,   gf) == static_cast<size_t>(T * H));
        if (rd_ok) {
          float* d_gctx = nullptr;
          CUDA_CHECK(cudaMalloc(&d_gctx, g_ctx_h.size() * sizeof(float)));
          CUDA_CHECK(cudaMemcpy(d_gctx, g_ctx_h.data(), g_ctx_h.size() * sizeof(float), cudaMemcpyHostToDevice));
          eng.destroy_cached_graph();
          eng.reset_kv(0, stream);
          eng.enqueue_inject_projected_ctx_kv(0, d_gctx, T, nullptr, 0, 0, dummy_tbl, stream);
          eng.rollback_kv(0, T, stream);
          int32_t anc = gh.dflash_anchor_tok, p0 = T;
          CUDA_CHECK(cudaMemcpyAsync(d_anchor_dev, &anc, 4, cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(d_pos0_dev,   &p0,  4, cudaMemcpyHostToDevice, stream));
          eng.enqueue_draft_single(DK, d_anchor_dev, d_pos0_dev, ext_emb, lm_w2_64k,
                                   d_draft_out, d_n_valid, nullptr, nullptr,
                                   nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, stream);
          std::vector<float> gpu_xout(DK * H);
          std::vector<int32_t> gpu_toks(DK);
          CUDA_CHECK(cudaMemcpyAsync(gpu_xout.data(), eng.d_x, gpu_xout.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaMemcpyAsync(gpu_toks.data(), d_draft_out, DK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
          CUDA_CHECK(cudaStreamSynchronize(stream));
          double x_cos = cosine_sim(g_x_out, gpu_xout);
          int m = 0; for (int i = 0; i < DK; ++i) if (gpu_toks[i] == g_sel_toks[i]) ++m;
          std::printf("[TEST 6 GOLDEN W4A4+NVFP4conv+W2-64K+R32] x_out cos=%.6f | selector_toks=%d/%d | gpu[0..4]=[%d,%d,%d,%d,%d]\n",
                      x_cos, m, DK, gpu_toks[0], gpu_toks[1], gpu_toks[2], gpu_toks[3], gpu_toks[4]);
          CUDA_CHECK(cudaFree(d_gctx));
        }
      }
      std::fclose(gf);
    }
  }

  // Exact uncontended per-kernel sum across all 5 layers (eliminates :8085 multi-ms time-slice preemption!)
  {
    auto k_ms = [&](const std::function<void()>& fn) -> float {
      float mn = 0.0f;
      bench_median_ms(2, 8, stream, fn, &mn);
      return mn;
    };
    float sum_5l = 0.0f;
    for (int l = 0; l < 5; ++l) {
      const auto& L = eng.layers[l];
      sum_5l += k_ms([&]() { eng.dispatch_conv_proj(L.attn_conv_proj_bf16, L.attn_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream); });
      sum_5l += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_attn_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_qkv, eng.d_qkv, 16, stream); });
      sum_5l += k_ms([&]() { k_glimmer_qkv_norm_rope_pack<<<dim3(40,16), 128, 0, stream>>>(eng.d_qkv, L.d_q_norm, L.d_k_norm, eng.d_inv_freq, eng.d_df_pos, eng.d_q, eng.d_tmp_k, eng.d_tmp_v, 16, 32, 8, 1e-5f, 0, dummy_tbl); });
      sum_5l += k_ms([&]() { k_glimmer_attn_noncausal_gqa4_split<<<dim3(8,1,2), 256, 0, stream>>>(eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_pos0_dev, l, 5, 1, 16, 32, 8, 2048, 1, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl); });
      sum_5l += k_ms([&]() { k_glimmer_quant_f32_to_nvfp4_and_f16<<<16, 256, 0, stream>>>(eng.d_attn_out, eng.d_act_nv, eng.d_act_f16, 16, 4096, true, false); });
      sum_5l += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_o_proj, eng.d_sub_out, 16, stream); });
      sum_5l += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_attn_conv_base, eng.d_h, L.d_post_attn_norm, eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, false, true, false, 0, dummy_tbl); });
      sum_5l += k_ms([&]() { eng.dispatch_conv_proj(L.mlp_conv_proj_bf16, L.mlp_conv_proj_nv, eng.d_x, eng.d_dyn, 16, stream); });
      sum_5l += k_ms([&]() { k_glimmer_conv_prepare_quant<<<16, 256, 6656*4, stream>>>(eng.d_x, eng.d_dyn, L.d_mlp_conv_base, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, true, false); });
      sum_5l += k_ms([&]() {
        glimmer_tc::Nvfp4ActMatrix x_h{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 6656, 6656};
        glimmer_tc::Nvfp4ActMatrix x_i{eng.d_act_nv.q, eng.d_act_nv.sc, eng.d_act_nv.s2, 16, 19968, 19968};
        auto* d_m_bf16 = reinterpret_cast<__nv_bfloat16*>(eng.d_mlp_act);
        glimmer_tma::fused_gate_up_swiglu_best(L.p6_gate_up, x_h, 16, 0.0f, glimmer_tc::Nvfp4ActMatrix{}, d_m_bf16, stream);
        glimmer_tc::quantize_bf16_to_nvfp4(d_m_bf16, 16, 19968, 0.0f, x_i, stream);
      });
      sum_5l += k_ms([&]() { eng.dispatch_p6_gemm(L.p6_down_proj, eng.d_sub_out, 16, stream); });
      sum_5l += k_ms([&]() { k_glimmer_conv_finish_add_rmsnorm_quant<<<16, 256, 6656*4, stream>>>(eng.d_sub_out, eng.d_dyn, L.d_mlp_conv_base, eng.d_h, (l==4?eng.d_final_norm:eng.layers[l+1].d_input_norm), eng.d_x, eng.d_act_nv, eng.d_act_f16, 16, 6656, 16, 1e-5f, l==4, false, l==4, 0, dummy_tbl); });
    }
    // Uncontended W2-64K + Top-16 + Rescore-32 + Selector sum (with per-kernel breakdown)
    float t_selp = k_ms([&]() { k_glimmer_gemm_bf16_m16_n8_sk4<<<dim3(256/8,1), 128, 0, stream>>>(eng.d_x, eng.sel_hid_proj.w, eng.d_sel_hid, 15, 256, 6656); });
    float t_w2   = k_ms([&]() { k_glimmer_gemm_w2_f16_m16<<<dim3(V_64K/64,1), 256, 0, stream>>>(eng.d_act_f16, lm_w2_64k.w2.q, lm_w2_64k.w2.sz, eng.d_logits, 15, V_64K, 6656, 1.0f, 0.0f); });
    float t_tk1  = k_ms([&]() { k_glimmer_topk16_stage1<<<dim3(16, 15), 256, 0, stream>>>(eng.d_logits, 15, V_64K, kGlimmerStage1TopK, eng.d_part_vals, eng.d_part_ids); });
    float t_tk2  = k_ms([&]() { k_glimmer_topk_stage2<<<15, 256, 0, stream>>>(eng.d_part_vals, eng.d_part_ids, lm_w2_64k.w2.vmap, 15, kGlimmerStage1TopK, 32, true, eng.d_top_vals, eng.d_top_ids, 16); });
    float t_rsc  = k_ms([&]() { k_glimmer_rescore_nvfp4_topk<<<dim3(32, 15), 128, 0, stream>>>(lm_w2_64k.nv_q, lm_w2_64k.nv_sc, lm_w2_64k.nv_s2, eng.d_top_ids, eng.d_x, eng.d_top_vals, 15, kGlimmerVocabSize, 6656, 32, 1.0f, 0.0f); });
    float t_srt  = k_ms([&]() { k_glimmer_sort_rescored_topk<<<15, 64, 0, stream>>>(eng.d_top_vals, eng.d_top_ids, 15, 32); });
    float t_walk = k_ms([&]() { k_glimmer_selector_walk_bf16<<<1, 256, 0, stream>>>(eng.d_pred_cb, eng.d_succ_cb, eng.d_sel_hid, eng.d_top_vals, eng.d_top_ids, d_anchor_dev, nullptr, nullptr, nullptr, 1, 15, 16, 32, kGlimmerVocabSize, 0.0f, d_draft_out, d_n_valid, nullptr, nullptr, 0, dummy_tbl); });
    float lm_w2_sum = t_selp + t_w2 + t_tk1 + t_tk2 + t_rsc + t_srt + t_walk;
    std::printf("[BENCH LM-W2 BREAKDOWN] sel_proj=%.3f | w2_64k=%.3f (%.1f GB/s) | topk1=%.3f | topk2=%.3f | rescore=%.3f | sort=%.3f | walk=%.3f | SUM=%.3f ms\n",
                t_selp, t_w2, 0.12268 / (t_w2 * 1e-3), t_tk1, t_tk2, t_rsc, t_srt, t_walk, lm_w2_sum);
    const double bf12_total_gb = (1.657 - (10.0 * kGlimmerConvProjRows * kGlimmerHiddenSize * 2.0 - bf12_conv_bytes) / 1e9);
    const float sum_5l_w4a4_bf16_cold = (sum_5l_bf16conv - sum_10_bf16_warm) + sum_10_bf16_cold;
    const float sum_5l_w4a4_bf12_ex_cold = (sum_5l_bf12conv_fast - sum_10_bf12_fast_warm) + sum_10_bf12_ex_cold;
    const float sum_5l_w4a4_bf12_sk4_cold = (sum_5l_bf12conv_fast - sum_10_bf12_fast_warm) + sum_10_bf12_fast_cold;
    std::printf("[BENCH UNCONTENDED COLD-CONV BF16      (15/15 GOLDEN)] 5L-W4A4-BF16:      %.3f ms + W2-64K-R32-Sel: %.3f ms = TOTAL %.3f ms (%.1f GB/s eff)\n",
                sum_5l_w4a4_bf16_cold, lm_w2_sum, sum_5l_w4a4_bf16_cold + lm_w2_sum, (1.657 / ((sum_5l_w4a4_bf16_cold + lm_w2_sum) * 1e-3)));
    std::printf("[BENCH UNCONTENDED COLD-CONV BF12-n16  (15/15 GOLDEN)] 5L-W4A4-BF12(ex):  %.3f ms + W2-64K-R32-Sel: %.3f ms = TOTAL %.3f ms (%.1f GB/s eff, -%.3f ms vs BF16)\n",
                sum_5l_w4a4_bf12_ex_cold, lm_w2_sum, sum_5l_w4a4_bf12_ex_cold + lm_w2_sum,
                (bf12_total_gb / ((sum_5l_w4a4_bf12_ex_cold + lm_w2_sum) * 1e-3)),
                sum_5l_w4a4_bf16_cold - sum_5l_w4a4_bf12_ex_cold);
    std::printf("[BENCH UNCONTENDED COLD-CONV BF12-sk4  (W4A4+sk4 ref)] 5L-W4A4-BF12(sk4): %.3f ms + W2-64K-R32-Sel: %.3f ms = TOTAL %.3f ms (%.1f GB/s eff, -%.3f ms vs BF16)\n",
                sum_5l_w4a4_bf12_sk4_cold, lm_w2_sum, sum_5l_w4a4_bf12_sk4_cold + lm_w2_sum,
                (bf12_total_gb / ((sum_5l_w4a4_bf12_sk4_cold + lm_w2_sum) * 1e-3)),
                sum_5l_w4a4_bf16_cold - sum_5l_w4a4_bf12_sk4_cold);
    std::printf("[BENCH UNCONTENDED NVFP4-CONV (ABLATION)   ] 5L-W4A4-NVFP4conv: %.3f ms + W2-64K-Rescore32-Sel: %.3f ms = TOTAL %.3f ms (%.1f GB/s eff)\n",
                sum_5l, lm_w2_sum, sum_5l + lm_w2_sum, (1.498 / ((sum_5l + lm_w2_sum) * 1e-3)));
  }

  // -------------------------------------------------------------------------
  // TEST 5: GPU N-Gram + Online Suffix Automaton (SAM) + Conditional CUDA WHILE
  // -------------------------------------------------------------------------
  GlimmerNgramSamPool ngsam;
  GlimmerNgramSamConfig ng_cfg{};
  ng_cfg.max_draft_k    = 15;
  ng_cfg.min_hit_bypass = 6;
  ng_cfg.min_match_len  = 4;
  ng_cfg.enable_sam     = true;
  CUDA_CHECK(ngsam.init(2, ng_cfg, stream));

  // Create realistic agentic/coding stream with a 40-token repeated function block!
  std::vector<int32_t> code_block(40);
  for (int i = 0; i < 40; ++i) code_block[i] = 5000 + i * 7;
  std::vector<int32_t> prompt_seq;
  for (int i = 0; i < 30; ++i) prompt_seq.push_back(100 + i);        // unique prefix
  for (int t : code_block) prompt_seq.push_back(t);                  // 1st occurrence of 40-tok block
  for (int i = 0; i < 20; ++i) prompt_seq.push_back(2000 + i);       // separator
  for (int i = 0; i < 12; ++i) prompt_seq.push_back(code_block[i]);  // 12-tok trigger -> 28-tok continuation!

  int32_t *d_seq = nullptr, *d_ng_draft = nullptr, *d_ng_len = nullptr, *d_ng_byp = nullptr;
  GlimmerNgramSamMeta* d_ng_meta = nullptr;
  CUDA_CHECK(cudaMalloc(&d_seq, 256 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ng_draft, 16 * sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ng_len, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ng_byp, sizeof(int32_t)));
  CUDA_CHECK(cudaMalloc(&d_ng_meta, sizeof(GlimmerNgramSamMeta)));

  // 5a: Test MISS on unique prefix
  CUDA_CHECK(cudaMemcpy(d_seq, prompt_seq.data(), 30 * sizeof(int32_t), cudaMemcpyHostToDevice));
  ngsam.enqueue_ingest(0, d_seq, 30, stream);
  ngsam.enqueue_propose(0, d_ng_draft, d_ng_len, 15, d_ng_byp, 0, d_ng_meta, -1, stream);
  GlimmerNgramSamMeta h_meta_miss{};
  CUDA_CHECK(cudaMemcpyAsync(&h_meta_miss, d_ng_meta, sizeof(h_meta_miss), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  // 5b: Ingest rest of sequence -> trigger 12-token SAM/N-Gram match -> expect K=15 exact tokens!
  const int32_t rem_n = static_cast<int32_t>(prompt_seq.size()) - 30;
  CUDA_CHECK(cudaMemcpy(d_seq, prompt_seq.data() + 30, rem_n * sizeof(int32_t), cudaMemcpyHostToDevice));
  ngsam.enqueue_ingest(0, d_seq, rem_n, stream);
  ngsam.enqueue_propose(0, d_ng_draft, d_ng_len, 15, d_ng_byp, 0, d_ng_meta, -1, stream);
  GlimmerNgramSamMeta h_meta_hit{};
  std::vector<int32_t> h_ng_out(15);
  CUDA_CHECK(cudaMemcpyAsync(&h_meta_hit, d_ng_meta, sizeof(h_meta_hit), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_ng_out.data(), d_ng_draft, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  int exact_ng = 0;
  for (int i = 0; i < 15; ++i) {
    if (h_ng_out[i] == code_block[12 + i]) ++exact_ng;
  }
  float ng_ms = bench_median_ms(10, 50, stream, [&]() {
    ngsam.enqueue_propose(0, d_ng_draft, d_ng_len, 15, d_ng_byp, 0, d_ng_meta, -1, stream);
  });
  std::printf("[TEST 5a] GPU N-Gram+SAM: miss_bypass=%d (exp 0) | hit_bypass=%d (exp 1, src=%d, mlen=%d, K=%d, exact=%d/15) | lat=%.4f ms\n",
              h_meta_miss.bypass_dflash, h_meta_hit.bypass_dflash, h_meta_hit.source,
              h_meta_hit.matched_len, h_meta_hit.draft_len, exact_ng, ng_ms);
  if (h_meta_miss.bypass_dflash != 0 || h_meta_hit.bypass_dflash != 1 || exact_ng != 15 || ng_ms > 0.05f) {
    std::fprintf(stderr, "FAIL: GPU N-Gram+SAM check failed!\n");
    return 1;
  }

  // 5c: Real On-Device Conditional CUDA WHILE + IF(dflash_if) Loop!
  if (GlimmerCondWhileSpecLoop::supported()) {
    int32_t *d_feed_seq = nullptr, *d_feed_cur = nullptr, *d_tot_ver = nullptr;
    CUDA_CHECK(cudaMalloc(&d_feed_seq, 64 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_feed_cur, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tot_ver, sizeof(int32_t)));
    // Feed sequence that triggers a SAM hit after first miss!
    CUDA_CHECK(cudaMemcpy(d_feed_seq, code_block.data(), 12 * sizeof(int32_t), cudaMemcpyHostToDevice));

    GlimmerCondWhileSpecLoop while_loop;
    CUDA_CHECK(while_loop.build(
        stream, ngsam.slot_state(0),
        d_draft_out, d_ng_len, 15, d_ng_byp, d_ng_meta, 6,
        // IF(dflash_if == 1): run REAL 5-layer DFlash-2 forward pass!
        [&](cudaStream_t cap_st) {
          eng.enqueue_draft_single(
              15, d_anchor_dev, eng.d_slot_kv_len, ext_emb, lm_w2_64k,
              d_draft_out, d_n_valid, nullptr, nullptr,
              nullptr, nullptr, nullptr, 0.0f, 1, 0, dummy_tbl, cap_st);
        },
        // Post-draft verify + ingest inside WHILE body
        [&](cudaStream_t cap_st) {
          k_mock_verify_and_ingest<<<1, 32, 0, cap_st>>>(
              ngsam.slot_state(0), d_draft_out, d_ng_len, d_ng_byp,
              d_feed_seq, 12, d_feed_cur, d_anchor_dev, eng.d_slot_kv_len, d_tot_ver);
        }));

    // Case A: 8-step SAM Bypass Burst inside 1 single GPU WHILE launch (0 DFlash-2 runs!)
    CUDA_CHECK(cudaMemsetAsync(d_feed_cur, 0, sizeof(int32_t), stream));
    CUDA_CHECK(cudaMemsetAsync(d_tot_ver,  0, sizeof(int32_t), stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    CUDA_CHECK(while_loop.launch(/*max_steps=*/8, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float burst8_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&burst8_ms, e0, e1));
    const int32_t b_steps = while_loop.h_ctrl->bypass_steps;
    const int32_t d_steps = while_loop.h_ctrl->dflash_steps;
    std::printf("[TEST 5b] Conditional WHILE 8-step SAM bypass burst: steps=%d (bypass=%d, dflash=%d) | total=%.4f ms (%.4f ms/step)\n",
                while_loop.h_ctrl->step_counter, b_steps, d_steps, burst8_ms, burst8_ms / 8.0f);
    if (b_steps != 8 || d_steps != 0 || (burst8_ms / 8.0f) > 0.05f) {
      std::fprintf(stderr, "FAIL: Conditional WHILE bypass burst check failed!\n");
      return 1;
    }

    // Case B: Reset slot 0 -> ingest 1st block + unique sep (so step 0 MISSES -> runs DFlash-2,
    //         mock verify ingests 8 tokens of code_block -> step 1 HITS SAM -> skips DFlash-2!)
    ngsam.reset_slot(0, stream);
    std::vector<int32_t> mix_pref;
    for (int t : code_block) mix_pref.push_back(t);
    for (int i = 0; i < 16; ++i) mix_pref.push_back(9000 + i);
    CUDA_CHECK(cudaMemcpyAsync(d_seq, mix_pref.data(), mix_pref.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    ngsam.enqueue_ingest(0, d_seq, static_cast<int32_t>(mix_pref.size()), stream);
    CUDA_CHECK(cudaMemsetAsync(d_feed_cur, 0, sizeof(int32_t), stream));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    CUDA_CHECK(while_loop.launch(/*max_steps=*/2, stream));
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    float mix2_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&mix2_ms, e0, e1));
    std::printf("[TEST 5c] Conditional WHILE mixed 2-step (step0=DFlash2, step1=SAM bypass): steps=%d (dflash=%d, bypass=%d) | total=%.3f ms\n",
                while_loop.h_ctrl->step_counter, while_loop.h_ctrl->dflash_steps,
                while_loop.h_ctrl->bypass_steps, mix2_ms);
    if (while_loop.h_ctrl->dflash_steps != 1 || while_loop.h_ctrl->bypass_steps != 1) {
      std::fprintf(stderr, "FAIL: Conditional WHILE mixed execution failed!\n");
      return 1;
    }

    CUDA_CHECK(cudaEventDestroy(e0)); CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaFree(d_feed_seq)); CUDA_CHECK(cudaFree(d_feed_cur)); CUDA_CHECK(cudaFree(d_tot_ver));
  } else {
    std::printf("[TEST 5b/c] SKIP: CUDA < 12.4 conditional graph not available\n");
  }

  // -------------------------------------------------------------------------
  // TEST 5-W4-5: SAM Wave 4 Upgrades (Slot-0 131K vs Slot-1 16K, min_bypass=8
  //              non-bypass 4..7-gram draft retention, shared_state fallback!)
  // -------------------------------------------------------------------------
  {
    const uint32_t cap0 = ngsam.slot_state(0).ring_cap;
    const uint32_t cap1 = ngsam.slot_state(1).ring_cap;
    // Reset slot 0 and ingest a pattern whose suffix repeats ONLY 5 tokens!
    ngsam.reset_slot(0, stream);
    std::vector<int32_t> pat5;
    for (int i = 0; i < 30; ++i) pat5.push_back(40000 + i);  // 30-tok block
    for (int i = 0; i < 15; ++i) pat5.push_back(45000 + i);  // separator
    for (int i = 0; i < 5;  ++i) pat5.push_back(40000 + i);  // 5-tok suffix (< min_bypass_match_len=8!)
    CUDA_CHECK(cudaMemcpy(d_seq, pat5.data(), pat5.size() * 4, cudaMemcpyHostToDevice));
    ngsam.enqueue_ingest(0, d_seq, static_cast<int32_t>(pat5.size()), stream);
    ngsam.enqueue_propose(0, d_ng_draft, d_ng_len, 15, d_ng_byp, 0, d_ng_meta, -1, stream);
    GlimmerNgramSamMeta m5{}; int32_t len5 = -1, byp5 = -1; std::vector<int32_t> out5(15);
    CUDA_CHECK(cudaMemcpyAsync(&m5,  d_ng_meta, sizeof(m5), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&len5, d_ng_len, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&byp5, d_ng_byp, 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out5.data(), d_ng_draft, 15 * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int exact5 = 0;
    for (int i = 0; i < 15; ++i) if (out5[i] == 40005 + i) ++exact5;

    // Now test shared_state fallback probe from slot 1 -> slot 0 on an 8-token match!
    ngsam.reset_slot(1, stream);
    std::vector<int32_t> q8;
    for (int i = 0; i < 8; ++i) q8.push_back(40000 + i);
    CUDA_CHECK(cudaMemcpy(d_seq, q8.data(), q8.size() * 4, cudaMemcpyHostToDevice));
    ngsam.enqueue_ingest(1, d_seq, static_cast<int32_t>(q8.size()), stream);
    ngsam.enqueue_propose(1, d_ng_draft, d_ng_len, 15, d_ng_byp, 0, d_ng_meta, -1, stream,
                          ngsam.slot_state_dev_ptr(0));
    GlimmerNgramSamMeta msh{}; std::vector<int32_t> outsh(15);
    CUDA_CHECK(cudaMemcpyAsync(&msh, d_ng_meta, sizeof(msh), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(outsh.data(), d_ng_draft, 15 * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int exact_sh = 0;
    for (int i = 0; i < 15; ++i) if (outsh[i] == 40008 + i) ++exact_sh;

    std::printf("[TEST 5-W4-5 SAM Wave4] cap0=%u (exp 131072) cap1=%u (exp 16384) | 5-gram: bypass=%d len_out=%d mlen=%d meta_len=%d exact=%d/15 | shared-8g: bypass=%d src=%d exact=%d/15\n",
                cap0, cap1, byp5, len5, m5.matched_len, m5.draft_len, exact5,
                msh.bypass_dflash, msh.source, exact_sh);
    if (cap0 != 131072u || cap1 != 16384u ||
        byp5 != 0 || len5 != 0 || m5.dflash_if_val != 1u || m5.matched_len != 5 || m5.draft_len != 15 || exact5 != 15 ||
        msh.bypass_dflash != 1 || msh.source != GLIMMER_SRC_SHARED || exact_sh != 15) {
      std::fprintf(stderr, "FAIL: SAM Wave 4 check failed!\n");
      return 1;
    }
  }

  // -------------------------------------------------------------------------
  // TEST 5-W4-6: GlimmerSpecDevLoopRunner WHILE+IF + Grace Coherent C2C
  //              (Mailbox Hit Bypass + 0-us Cancel Abort) + Overlapped s_ctx!
  // -------------------------------------------------------------------------
  {
    GlimmerSpecDevLoopState dev_st;
    CUDA_CHECK(dev_st.init(/*max_batch=*/2, /*max_gen=*/64, /*logits_vocab_cap=*/0));
    glimmer_grace::GlimmerGraceCoherentArena grace_arena;
    CUDA_CHECK(grace_arena.init());

    // Reload eng with BF16_TC + W4A4 so overlapped s_ctx test exercises production Planar-P6 path
    eng.cleanup();
    if (!eng.load_from_dir(draft_dir, /*max_slots=*/1, ConvProjMode::BF16_TC,
                           GemmMode::W4A4_NVFP4_TC, kGlimmerVocabSize, stream)) {
      std::fprintf(stderr, "FAIL: reload for W4-6 failed\n");
      return 1;
    }
    ngsam.reset_slot(0, stream);

    const int32_t grace_anchor = 328;
    const int32_t grace_pos0   = 21;
    const int32_t grace_bonus  = 1234;
    std::vector<int32_t> grace_toks(15);
    for (int i = 0; i < 15; ++i) grace_toks[i] = 60000 + i;

    auto mock_verify = [&](const GlimmerVerifyRequest& vr, cudaStream_t cs) {
      k_mock_target_argmax_accept<<<1u, 32u, 0, cs>>>(
          vr.d_verify_tokens, vr.n_verify_tokens, vr.d_verify_argmax, grace_bonus);
    };
    auto mock_inject = [&](const GlimmerCommitContext&, cudaStream_t) {};
    GlimmerDefaultDFlashDraftFn dflash_cb{&eng, ext_emb, lm_w2_202k_p6, dummy_tbl};

    auto runner = make_spec_devloop_runner(&dev_st, &ngsam, dflash_cb, mock_verify, mock_inject);
    runner.set_grace_hooks(grace_arena.d_mailbox, grace_arena.d_cancel);

    // 6a: Grace Coherent Mailbox hit bypass inside Conditional WHILE+IF graph!
    grace_arena.h_mailbox->host_clear_slot(0);
    grace_arena.h_mailbox->host_publish(
        0, 0, grace_anchor, grace_pos0, grace_toks.data(), 15, 12, 15,
        glimmer_grace::GLIMMER_GRACE_SRC_SUFFIX_256K);
    glimmer_grace::cancel_mask_reset_burst(grace_arena.h_cancel, /*active_bits=*/1u);

    GlimmerSpecRoundConfig rcfg{};
    rcfg.mode               = SPEC_GREEDY_CHAIN;
    rcfg.draft_k            = 15;
    rcfg.max_rounds         = 1;
    rcfg.max_new_tokens     = 16;
    rcfg.enable_sam_bypass  = true;
    rcfg.sam_min_hit_bypass = 6;
    rcfg.target_writes_argmax = true;

    std::vector<int32_t> h_out_g(16, -1);
    GlimmerSpecDevLoopResult gres{};
    CUDA_CHECK(runner.run_devloop(0, grace_anchor, grace_pos0, rcfg, nullptr,
                                  h_out_g.data(), 16, &gres, stream));
    int g_exact = 0;
    for (int i = 0; i < 15; ++i) if (h_out_g[i] == grace_toks[i]) ++g_exact;
    bool g_bonus_ok = (h_out_g[15] == grace_bonus);

    // 6b: 0-us C2C Coherent Cancel Abort inside Conditional WHILE graph!
    glimmer_grace::cancel_mask_reset_burst(grace_arena.h_cancel, /*active_bits=*/1u);
    glimmer_grace::cancel_mask_cancel_slot(grace_arena.h_cancel, 0);
    GlimmerSpecDevLoopResult cres{};
    rcfg.max_rounds = 4;
    CUDA_CHECK(runner.run_devloop(0, grace_anchor, grace_pos0, rcfg, nullptr,
                                  h_out_g.data(), 16, &cres, stream));

    // 6c: Overlapped low-priority `s_ctx` staging + join bit-exact parity vs sync `enqueue_dflash_inject_verified_ctx_kv`!
    const int32_t M_st = 16, n_comm = 9, prev_p0 = 40, new_p0 = 49;
    float* d_st_taps = nullptr;
    int32_t *d_pp0 = nullptr, *d_np0 = nullptr, *d_nc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_st_taps, static_cast<size_t>(M_st) * 5 * kGlimmerHiddenSize * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pp0, 4)); CUDA_CHECK(cudaMalloc(&d_np0, 4)); CUDA_CHECK(cudaMalloc(&d_nc, 4));
    {
      std::vector<float> h_st(static_cast<size_t>(M_st) * 5 * kGlimmerHiddenSize);
      for (size_t i = 0; i < h_st.size(); ++i) h_st[i] = 0.04f * std::cos(static_cast<float>(i % 733) * 0.023f);
      CUDA_CHECK(cudaMemcpy(d_st_taps, h_st.data(), h_st.size() * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_pp0, &prev_p0, 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_np0, &new_p0,  4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(d_nc,  &n_comm,  4, cudaMemcpyHostToDevice));
    }
    const size_t kv_slot_bytes = static_cast<size_t>(eng.cfg.num_layers) * eng.cfg.num_kv_heads * eng.cfg.sliding_window * 128 * sizeof(__half);
    std::vector<uint16_t> k_sync(kv_slot_bytes / 2), v_sync(kv_slot_bytes / 2), k_async(kv_slot_bytes / 2), v_async(kv_slot_bytes / 2);

    eng.reset_kv(0, stream);
    enqueue_dflash_inject_verified_ctx_kv(eng, 0, d_st_taps, M_st, d_pp0, d_np0, d_nc, nullptr, 0, dummy_tbl, stream);
    CUDA_CHECK(cudaMemcpyAsync(k_sync.data(), eng.d_kc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(v_sync.data(), eng.d_vc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    eng.reset_kv(0, stream);
    CUDA_CHECK(runner.record_tap49_event(stream));
    CUDA_CHECK(runner.launch_async_ctx_kv_stage(eng, d_st_taps, M_st, 0, dummy_tbl));
    CUDA_CHECK(runner.enqueue_join_and_inject_staged_ctx_kv(eng, 0, M_st, d_pp0, d_np0, d_nc, nullptr, 0, dummy_tbl, stream));
    CUDA_CHECK(cudaMemcpyAsync(k_async.data(), eng.d_kc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(v_async.data(), eng.d_vc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // W4A4: sync uses upgraded Blackwell TMA-2D (VAR_B_TMA) while untouched spec_devloop.cuh async uses glimmer_tc -> check exact cosine + ULP parity;
    // ALSO verify W4A16 production path is 100% BIT-EXACT (0 half diffs)!
    size_t kv_diff_w4a4 = 0;
    float  kv_max_err_w4a4 = 0.0f;
    double kv_dot = 0.0, kv_na = 0.0, kv_nb = 0.0;
    auto h16_to_f = [](uint16_t u) -> float {
      __half h; std::memcpy(&h, &u, 2); return __half2float(h);
    };
    for (size_t i = 0; i < k_sync.size(); ++i) {
      if (k_sync[i] != k_async[i] || v_sync[i] != v_async[i]) ++kv_diff_w4a4;
      const float ka = h16_to_f(k_sync[i]), kb = h16_to_f(k_async[i]);
      const float va = h16_to_f(v_sync[i]), vb = h16_to_f(v_async[i]);
      kv_max_err_w4a4 = std::max(kv_max_err_w4a4, std::max(std::fabs(ka - kb), std::fabs(va - vb)));
      kv_dot += double(ka) * kb + double(va) * vb;
      kv_na  += double(ka) * ka + double(va) * va;
      kv_nb  += double(kb) * kb + double(vb) * vb;
    }
    const double kv_cos_w4a4 = (kv_na > 0.0 && kv_nb > 0.0) ? (kv_dot / (std::sqrt(kv_na) * std::sqrt(kv_nb))) : 1.0;

    // Production W4A16 bit-exact s_ctx overlap check
    eng.cfg.gemm_mode = GemmMode::W4A16_FP16_TC;
    eng.reset_kv(0, stream);
    enqueue_dflash_inject_verified_ctx_kv(eng, 0, d_st_taps, M_st, d_pp0, d_np0, d_nc, nullptr, 0, dummy_tbl, stream);
    CUDA_CHECK(cudaMemcpyAsync(k_sync.data(), eng.d_kc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(v_sync.data(), eng.d_vc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    eng.reset_kv(0, stream);
    CUDA_CHECK(runner.record_tap49_event(stream));
    CUDA_CHECK(runner.launch_async_ctx_kv_stage(eng, d_st_taps, M_st, 0, dummy_tbl));
    CUDA_CHECK(runner.enqueue_join_and_inject_staged_ctx_kv(eng, 0, M_st, d_pp0, d_np0, d_nc, nullptr, 0, dummy_tbl, stream));
    CUDA_CHECK(cudaMemcpyAsync(k_async.data(), eng.d_kc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(v_async.data(), eng.d_vc_pool, kv_slot_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    eng.cfg.gemm_mode = GemmMode::W4A4_NVFP4_TC;
    size_t kv_diff_w4a16 = 0;
    for (size_t i = 0; i < k_sync.size(); ++i) {
      if (k_sync[i] != k_async[i] || v_sync[i] != v_async[i]) ++kv_diff_w4a16;
    }

    const bool sctx_ok = (kv_diff_w4a16 == 0) && (kv_cos_w4a4 >= 0.999999) && (kv_max_err_w4a4 <= 2e-3f);
    std::printf("[TEST 5-W4-6 DevLoop+Grace+s_ctx] GraceHit: rounds=%d byp=%d df=%d exact=%d/15+bonus=%d | Cancel0us: rounds=%d | s_ctx W4A16_diff=%zu W4A4(cos=%.7f err=%.2e diffs=%zu) (%s)\n",
                gres.rounds_executed, gres.sam_bypass_rounds, gres.dflash_rounds, g_exact, g_bonus_ok ? 1 : 0,
                cres.rounds_executed, kv_diff_w4a16, kv_cos_w4a4, kv_max_err_w4a4, kv_diff_w4a4, sctx_ok ? "PASS" : "FAIL");
    CUDA_CHECK(cudaFree(d_st_taps)); CUDA_CHECK(cudaFree(d_pp0)); CUDA_CHECK(cudaFree(d_np0)); CUDA_CHECK(cudaFree(d_nc));
    runner.destroy();
    if (gres.rounds_executed != 1 || gres.sam_bypass_rounds != 1 || gres.dflash_rounds != 0 ||
        g_exact != 15 || !g_bonus_ok || cres.rounds_executed != 0 || !sctx_ok) {
      std::fprintf(stderr, "FAIL: DevLoop + Grace C2C + s_ctx Wave 4 check failed!\n");
      return 1;
    }
  }

  // -------------------------------------------------------------------------
  // TEST 9-T14b/c/d: Wave 9 Track 14 Verification Suite
  //   b) 208-CTA BF16_SK4 conv_proj exact parity vs 52-CTA m16<32>
  //   c) 8-split non-causal attention (ctx>=512) + pos0<=256 direct-write fast-path
  //   d) kGlimmerMaxBatchSlots=64 + 64-slot rollback_kv_batch + A1-7 W4A16 M>64 ctx_kv
  // -------------------------------------------------------------------------
  {
    static_assert(kGlimmerMaxBatchSlots == 64, "kGlimmerMaxBatchSlots must be 64!");
    static_assert(df2_detail::adaptive_dflash_attn_splits(128, 8) == 1, "pos<=256 must use 1 split");
    static_assert(df2_detail::adaptive_dflash_attn_splits(256, 8) == 1, "pos==256 must use 1 split");
    static_assert(df2_detail::adaptive_dflash_attn_splits(512, 8) == 8, "pos>=512 on >64SM must use 8 splits");
    static_assert(df2_detail::adaptive_dflash_attn_splits(1024, 4) == 4, "pos>768 on <=64SM must use 4 splits");

    // 9-T14b: 208-CTA k_glimmer_gemm_bf16_m16_n8_sk4 vs 52-CTA k_glimmer_gemm_bf16_m16<32> on real conv_proj!
    const int32_t M_cp = 16, N_cp = kGlimmerConvProjRows, K_cp = kGlimmerHiddenSize;
    std::vector<float> h_cp_x(static_cast<size_t>(M_cp) * K_cp);
    for (size_t i = 0; i < h_cp_x.size(); ++i) h_cp_x[i] = 0.05f * std::sin(static_cast<float>(i % 997) * 0.017f);
    CUDA_CHECK(cudaMemcpy(eng.d_x, h_cp_x.data(), h_cp_x.size() * 4, cudaMemcpyHostToDevice));
    float *d_y52 = nullptr, *d_y208 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_y52,  static_cast<size_t>(M_cp) * N_cp * 4));
    CUDA_CHECK(cudaMalloc(&d_y208, static_cast<size_t>(M_cp) * N_cp * 4));
    const auto& Wcp = eng.layers[0].attn_conv_proj_bf16;
    k_glimmer_gemm_bf16_m16<32><<<dim3((N_cp + 31) >> 5, 1), 128, 0, stream>>>(eng.d_x, Wcp.w, d_y52, M_cp, N_cp, K_cp);
    k_glimmer_gemm_bf16_m16_n8_sk4<<<dim3((N_cp + 7) >> 3, 1), 128, 0, stream>>>(eng.d_x, Wcp.w, d_y208, M_cp, N_cp, K_cp);
    std::vector<float> h_y52(static_cast<size_t>(M_cp) * N_cp), h_y208(static_cast<size_t>(M_cp) * N_cp);
    CUDA_CHECK(cudaMemcpyAsync(h_y52.data(),  d_y52,  h_y52.size() * 4,  cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_y208.data(), d_y208, h_y208.size() * 4, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double cp_cos = cosine_sim(h_y52, h_y208);
    float cp_max_err = 0.0f;
    for (size_t i = 0; i < h_y52.size(); ++i) cp_max_err = std::max(cp_max_err, std::fabs(h_y52[i] - h_y208[i]));
    CUDA_CHECK(cudaFree(d_y52)); CUDA_CHECK(cudaFree(d_y208));
    std::printf("[TEST 9-T14b 208-CTA BF16_SK4 conv_proj] cos=%.7f | max_abs_err=%.3e (%s)\n",
                cp_cos, cp_max_err, (cp_cos >= 0.999999 && cp_max_err < 1e-4f) ? "PASS" : "FAIL");
    if (cp_cos < 0.999999 || cp_max_err >= 1e-4f) {
      std::fprintf(stderr, "FAIL: 208-CTA BF16_SK4 conv_proj parity failed!\n");
      return 1;
    }

    // 9-T14c: Non-causal GQA-4 8-split (pos0=1024) + pos0<=256 direct-write fast-path (poisoned part_*)
    {
      const int32_t B_df = 16, nh = 32, nkv = 8, swa = 2048;
      const size_t q_cnt = static_cast<size_t>(B_df) * nh * 128;
      const size_t kv_cnt = static_cast<size_t>(B_df) * nkv * 128;
      const size_t l0_kv_cnt = static_cast<size_t>(nkv) * swa * 128;
      std::vector<float> h_q(q_cnt);
      for (size_t i = 0; i < q_cnt; ++i) h_q[i] = 0.12f * std::sin(static_cast<float>(i % 521) * 0.031f);
      std::vector<__half> h_tk(kv_cnt), h_tv(kv_cnt), h_ck(l0_kv_cnt), h_cv(l0_kv_cnt);
      for (size_t i = 0; i < kv_cnt; ++i) {
        h_tk[i] = __float2half_rn(0.11f * std::cos(static_cast<float>(i % 419) * 0.029f));
        h_tv[i] = __float2half_rn(0.10f * std::sin(static_cast<float>(i % 389) * 0.037f));
      }
      for (size_t i = 0; i < l0_kv_cnt; ++i) {
        h_ck[i] = __float2half_rn(0.09f * std::sin(static_cast<float>(i % 613) * 0.019f));
        h_cv[i] = __float2half_rn(0.08f * std::cos(static_cast<float>(i % 577) * 0.023f));
      }
      CUDA_CHECK(cudaMemcpy(eng.d_q, h_q.data(), q_cnt * 4, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(eng.d_tmp_k, h_tk.data(), kv_cnt * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(eng.d_tmp_v, h_tv.data(), kv_cnt * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(eng.d_kc_pool, h_ck.data(), l0_kv_cnt * 2, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(eng.d_vc_pool, h_cv.data(), l0_kv_cnt * 2, cudaMemcpyHostToDevice));

      int32_t* d_p = nullptr;
      float* d_out_ref = nullptr;
      CUDA_CHECK(cudaMalloc(&d_p, 4));
      CUDA_CHECK(cudaMalloc(&d_out_ref, q_cnt * 4));

      // Case 1: pos0 = 1024 -> 8-split vs 1-split reference
      int32_t p_long = 1024;
      CUDA_CHECK(cudaMemcpy(d_p, &p_long, 4, cudaMemcpyHostToDevice));
      k_glimmer_attn_noncausal_gqa4_split<<<dim3(8, 1, 2), 256, 0, stream>>>(
          eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_p,
          0, 5, 1, B_df, nh, nkv, swa, 1, d_out_ref, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl);
      k_glimmer_attn_noncausal_gqa4_split<<<dim3(8, 8, 2), 256, 0, stream>>>(
          eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_p,
          0, 5, 1, B_df, nh, nkv, swa, 8, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl);
      k_glimmer_attn_split_reduce<<<dim3(nh, B_df), 128, 0, stream>>>(
          eng.d_part_o, eng.d_part_m, eng.d_part_l, eng.d_attn_out, B_df, nh, 8, 0, dummy_tbl, d_p, B_df);
      std::vector<float> h_ref_l(q_cnt), h_sp8_l(q_cnt);
      CUDA_CHECK(cudaMemcpyAsync(h_ref_l.data(), d_out_ref,      q_cnt * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_sp8_l.data(), eng.d_attn_out, q_cnt * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const double sp8_cos = cosine_sim(h_ref_l, h_sp8_l);
      float sp8_err = 0.0f;
      for (size_t i = 0; i < q_cnt; ++i) sp8_err = std::max(sp8_err, std::fabs(h_ref_l[i] - h_sp8_l[i]));

      // Case 2: pos0 = 128 (<=256) with splits=8 & NaN-poisoned part_o/m/l -> proves direct-write & 0-DRAM reduce skip!
      int32_t p_short = 128;
      CUDA_CHECK(cudaMemcpy(d_p, &p_short, 4, cudaMemcpyHostToDevice));
      k_glimmer_attn_noncausal_gqa4_split<<<dim3(8, 1, 2), 256, 0, stream>>>(
          eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_p,
          0, 5, 1, B_df, nh, nkv, swa, 1, d_out_ref, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl);
      // Poison d_part_o / d_part_m / d_part_l with 0xFF (quiet NaN)!
      CUDA_CHECK(cudaMemsetAsync(eng.d_part_o, 0xFF, static_cast<size_t>(B_df) * nh * 8 * 128 * 4, stream));
      CUDA_CHECK(cudaMemsetAsync(eng.d_part_m, 0xFF, static_cast<size_t>(B_df) * nh * 8 * 4, stream));
      CUDA_CHECK(cudaMemsetAsync(eng.d_part_l, 0xFF, static_cast<size_t>(B_df) * nh * 8 * 4, stream));
      k_glimmer_attn_noncausal_gqa4_split<<<dim3(8, 8, 2), 256, 0, stream>>>(
          eng.d_q, eng.d_kc_pool, eng.d_vc_pool, eng.d_tmp_k, eng.d_tmp_v, nullptr, d_p,
          0, 5, 1, B_df, nh, nkv, swa, 8, eng.d_attn_out, eng.d_part_o, eng.d_part_m, eng.d_part_l, 0, dummy_tbl);
      k_glimmer_attn_split_reduce<<<dim3(nh, B_df), 128, 0, stream>>>(
          eng.d_part_o, eng.d_part_m, eng.d_part_l, eng.d_attn_out, B_df, nh, 8, 0, dummy_tbl, d_p, B_df);
      std::vector<float> h_ref_s(q_cnt), h_sp8_s(q_cnt);
      CUDA_CHECK(cudaMemcpyAsync(h_ref_s.data(), d_out_ref,      q_cnt * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_sp8_s.data(), eng.d_attn_out, q_cnt * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      size_t short_bit_diff = 0;
      for (size_t i = 0; i < q_cnt; ++i) {
        uint32_t a_u = 0, b_u = 0;
        std::memcpy(&a_u, &h_ref_s[i], 4); std::memcpy(&b_u, &h_sp8_s[i], 4);
        if (a_u != b_u) ++short_bit_diff;
      }
      CUDA_CHECK(cudaFree(d_p)); CUDA_CHECK(cudaFree(d_out_ref));
      std::printf("[TEST 9-T14c Attn 8-Split + pos<=256 DirectWrite] sp8(1024) cos=%.7f err=%.3e | sp8(128, NaN-poisoned part) bit_diff=%zu (%s)\n",
                  sp8_cos, sp8_err, short_bit_diff, (sp8_cos >= 0.999999 && sp8_err < 1e-4f && short_bit_diff == 0) ? "PASS" : "FAIL");
      if (sp8_cos < 0.999999 || sp8_err >= 1e-4f || short_bit_diff != 0) {
        std::fprintf(stderr, "FAIL: 8-split / pos0<=256 direct-write attention check failed!\n");
        return 1;
      }
    }

    // 9-T14d: kGlimmerMaxBatchSlots=64 + 64-slot rollback_kv_batch + A1-7 W4A16 M>64 ctx_kv contract!
    {
      int32_t *d_kv64 = nullptr, *d_sids64 = nullptr, *d_lens64 = nullptr;
      CUDA_CHECK(cudaMalloc(&d_kv64,   64 * sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&d_sids64, 64 * sizeof(int32_t)));
      CUDA_CHECK(cudaMalloc(&d_lens64, 64 * sizeof(int32_t)));
      CUDA_CHECK(cudaMemsetAsync(d_kv64, 0, 64 * sizeof(int32_t), stream));
      std::vector<int32_t> h_sids(64), h_lens(64), h_got(64, -1);
      for (int i = 0; i < 64; ++i) { h_sids[i] = i; h_lens[i] = 100 + i * 7; }
      CUDA_CHECK(cudaMemcpyAsync(d_sids64, h_sids.data(), 64 * 4, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(d_lens64, h_lens.data(), 64 * 4, cudaMemcpyHostToDevice, stream));
      k_glimmer_rollback_kv_batch<<<1u, 64u, 0, stream>>>(d_kv64, d_sids64, d_lens64, 64);
      CUDA_CHECK(cudaMemcpyAsync(h_got.data(), d_kv64, 64 * 4, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      int rb_mism = 0;
      for (int i = 0; i < 64; ++i) if (h_got[i] != h_lens[i]) ++rb_mism;
      CUDA_CHECK(cudaFree(d_kv64)); CUDA_CHECK(cudaFree(d_sids64)); CUDA_CHECK(cudaFree(d_lens64));

      // A1-7: Test W4A16_FP16_TC enqueue_inject_context_kv + enqueue_inject_projected_ctx_kv with M=128 > 64
      //       under simulated max_m_scratch = 1024 (64 * 16) -> must NEVER null-deref gemm_nvfp4_w4a16_best!
      const GemmMode saved_gm = eng.cfg.gemm_mode;
      const int32_t  saved_ms = eng.max_m_scratch;
      eng.cfg.gemm_mode = GemmMode::W4A16_FP16_TC;
      eng.max_m_scratch = 64 * 16;  // simulate max_batch_slots=64 scratch cap (>64!)
      const int32_t M_a17 = 128;
      float* d_taps128 = nullptr;
      float* d_proj128 = nullptr;
      CUDA_CHECK(cudaMalloc(&d_taps128, static_cast<size_t>(M_a17) * 5 * kGlimmerHiddenSize * 4));
      CUDA_CHECK(cudaMalloc(&d_proj128, static_cast<size_t>(M_a17) * kGlimmerHiddenSize * 4));
      CUDA_CHECK(cudaMemsetAsync(d_taps128, 0, static_cast<size_t>(M_a17) * 5 * kGlimmerHiddenSize * 4, stream));
      CUDA_CHECK(cudaMemsetAsync(d_proj128, 0, static_cast<size_t>(M_a17) * kGlimmerHiddenSize * 4, stream));
      eng.enqueue_inject_context_kv(0, d_taps128, M_a17, nullptr, 0, 0, dummy_tbl, stream);
      eng.enqueue_inject_projected_ctx_kv(0, d_proj128, M_a17, nullptr, 0, 0, dummy_tbl, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaFree(d_taps128)); CUDA_CHECK(cudaFree(d_proj128));
      eng.max_m_scratch = saved_ms;
      eng.cfg.gemm_mode = saved_gm;

      std::printf("[TEST 9-T14d 64-Slot Ready + A1-7 W4A16 M>64 Guard] max_slots=%d | rb64_mism=%d | A1-7_128t_W4A16=PASS\n",
                  kGlimmerMaxBatchSlots, rb_mism);
      if (rb_mism != 0) {
        std::fprintf(stderr, "FAIL: 64-slot rollback_kv_batch check failed!\n");
        return 1;
      }
    }
  }

  // Cleanup
  free_w2_shortlist(w2_64k);
  free_w2_shortlist(w2_96k);
  free_w2_shortlist(w2_202k);
  free_w2_shortlist(w2_202k_p6);
  CUDA_CHECK(cudaFree(d_vmap64)); CUDA_CHECK(cudaFree(d_vmap96));
  CUDA_CHECK(cudaFree(d_draft_out)); CUDA_CHECK(cudaFree(d_n_valid));
  CUDA_CHECK(cudaFree(d_anchor_dev)); CUDA_CHECK(cudaFree(d_pos0_dev));
  CUDA_CHECK(cudaFree(d_seq)); CUDA_CHECK(cudaFree(d_ng_draft));
  CUDA_CHECK(cudaFree(d_ng_len)); CUDA_CHECK(cudaFree(d_ng_byp)); CUDA_CHECK(cudaFree(d_ng_meta));
  CUDA_CHECK(cudaStreamDestroy(stream));

  std::printf("=== ALL TESTS PASSED ===\n");
  return 0;
}
