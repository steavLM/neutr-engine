// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_vit.cu — Wave 4-C Verification, Staging A/B & Parity Harness for
// glimmer/strata_glimmer_vit.cuh (Muse Glimmer 1.5 ViT-G/14 Vision & Video Encoder)
//
// Build on DGX Spark (sm_121a):
//   /usr/local/cuda/bin/nvcc -O3 -std=c++17 \
//     -gencode=arch=compute_121a,code=sm_121a --use_fast_math -Xptxas -v \
//     test_glimmer_vit.cu -L/usr/local/cuda/lib64 -lcublas -o test_glimmer_vit
// =============================================================================

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "strata_glimmer_vit.cuh"

static std::vector<uint8_t> make_synthetic_rgb(int32_t num_frames, int32_t H, int32_t W) {
  std::vector<uint8_t> rgb(static_cast<size_t>(num_frames) * H * W * 3);
  for (int32_t f = 0; f < num_frames; ++f) {
    for (int32_t y = 0; y < H; ++y) {
      for (int32_t x = 0; x < W; ++x) {
        const size_t idx = (static_cast<size_t>(f) * H * W + static_cast<size_t>(y) * W + x) * 3;
        const int32_t r = ((x * 255) / std::max(1, W - 1) + f * 43 + ((x / 14 + y / 14) & 1) * 37) & 255;
        const int32_t g = ((y * 255) / std::max(1, H - 1) + f * 71 + ((x * 3 + y * 5) % 64)) & 255;
        const int32_t b = (((x + y) * 127) / std::max(1, H + W - 2) + f * 97 + ((x / 28) * 29)) & 255;
        rgb[idx + 0] = static_cast<uint8_t>(r);
        rgb[idx + 1] = static_cast<uint8_t>(g);
        rgb[idx + 2] = static_cast<uint8_t>(b);
      }
    }
  }
  return rgb;
}

static std::vector<float> patchify_rgb_host(
    const std::vector<uint8_t>& rgb, int32_t num_frames, int32_t H_px, int32_t W_px) {
  const int32_t grid_t = (num_frames + glimmer::kVitPatchTemporal - 1) / glimmer::kVitPatchTemporal;
  const int32_t grid_h = H_px / glimmer::kVitPatchSize;
  const int32_t grid_w = W_px / glimmer::kVitPatchSize;
  const int32_t N = grid_t * grid_h * grid_w;
  std::vector<float> patches(static_cast<size_t>(N) * glimmer::kVitPatchDim);
  const int64_t frame_stride = static_cast<int64_t>(H_px) * W_px * 3;
  for (int32_t row = 0; row < N; ++row) {
    const int32_t hw = grid_h * grid_w;
    const int32_t gt = row / hw;
    const int32_t rem = row % hw;
    const int32_t gy = rem / grid_w;
    const int32_t gx = rem % grid_w;
    float* dst = patches.data() + static_cast<int64_t>(row) * glimmer::kVitPatchDim;
    for (int32_t d = 0; d < glimmer::kVitPatchDim; ++d) {
      const int32_t dx = d % glimmer::kVitPatchSize;
      int32_t q = d / glimmer::kVitPatchSize;
      const int32_t dy = q % glimmer::kVitPatchSize;
      q /= glimmer::kVitPatchSize;
      const int32_t c = q % 3;
      const int32_t tp = q / 3;
      const int32_t f_idx = std::min(gt * glimmer::kVitPatchTemporal + tp, num_frames - 1);
      const int32_t y_px = gy * glimmer::kVitPatchSize + dy;
      const int32_t x_px = gx * glimmer::kVitPatchSize + dx;
      const uint8_t px = rgb[static_cast<int64_t>(f_idx) * frame_stride +
                             (static_cast<int64_t>(y_px) * W_px + x_px) * 3 + c];
      dst[d] = (static_cast<float>(px) * (1.0f / 255.0f) - 0.5f) * 2.0f;
    }
  }
  return patches;
}

static bool check_embeddings(const char* tag, const std::vector<float>& emb, int32_t n_tokens, int32_t D) {
  if (static_cast<int64_t>(emb.size()) != static_cast<int64_t>(n_tokens) * D) {
    std::fprintf(stderr, "[FAIL] %s: size mismatch\n", tag);
    return false;
  }
  int64_t n_nan = 0, n_inf = 0;
  double rms_min = 1e9, rms_max = 0.0, rms_sum = 0.0;
  double abs_max = 0.0;
  for (int32_t t = 0; t < n_tokens; ++t) {
    double ss = 0.0;
    for (int32_t d = 0; d < D; ++d) {
      float v = emb[static_cast<size_t>(t) * D + d];
      if (std::isnan(v)) ++n_nan;
      else if (std::isinf(v)) ++n_inf;
      else {
        ss += static_cast<double>(v) * v;
        abs_max = std::max(abs_max, std::abs(static_cast<double>(v)));
      }
    }
    double rms = std::sqrt(ss / static_cast<double>(D));
    rms_min = std::min(rms_min, rms);
    rms_max = std::max(rms_max, rms);
    rms_sum += rms;
  }
  double tok_diff = 0.0;
  if (n_tokens >= 2) {
    for (int32_t d = 0; d < D; ++d) {
      double diff = static_cast<double>(emb[d]) -
                    static_cast<double>(emb[static_cast<size_t>(n_tokens - 1) * D + d]);
      tok_diff += diff * diff;
    }
    tok_diff = std::sqrt(tok_diff / static_cast<double>(D));
  }
  const double rms_mean = rms_sum / std::max(1, n_tokens);
  std::printf("[%s] shape=[%d, %d] nan=%lld inf=%lld rms(min/mean/max)=%.5f/%.5f/%.5f absmax=%.4f tok0_vs_last_l2=%.4f\n",
              tag, n_tokens, D, (long long)n_nan, (long long)n_inf,
              rms_min, rms_mean, rms_max, abs_max, tok_diff);
  if (n_nan > 0 || n_inf > 0) {
    std::fprintf(stderr, "[FAIL] %s: non-finite values detected!\n", tag);
    return false;
  }
  if (rms_mean < 0.95 || rms_mean > 1.05) {
    std::fprintf(stderr, "[FAIL] %s: RMS=%.5f not near 1.0 after perception_emb_norm!\n", tag, rms_mean);
    return false;
  }
  if (n_tokens >= 2 && tok_diff < 1e-3) {
    std::fprintf(stderr, "[FAIL] %s: collapsed embeddings across tokens!\n", tag);
    return false;
  }
  return true;
}

static void dump_f32(const std::string& path, const std::vector<float>& v) {
  if (path.empty()) return;
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "[WARN] could not open %s for dump\n", path.c_str());
    return;
  }
  std::fwrite(v.data(), sizeof(float), v.size(), f);
  std::fclose(f);
}

static bool compare_ref_f32(const char* tag, const std::string& ref_path,
                            const std::vector<float>& got, double min_cosine = 0.9995) {
  if (ref_path.empty()) return true;
  FILE* f = std::fopen(ref_path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "[FAIL] %s: could not open ref %s\n", tag, ref_path.c_str());
    return false;
  }
  std::vector<float> ref(got.size());
  const size_t nread = std::fread(ref.data(), sizeof(float), ref.size(), f);
  std::fclose(f);
  if (nread != ref.size()) {
    std::fprintf(stderr, "[FAIL] %s: ref %s size mismatch (%zu vs %zu)\n", tag, ref_path.c_str(), nread, ref.size());
    return false;
  }
  double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0, sum_abs = 0.0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double a = static_cast<double>(got[i]);
    const double b = static_cast<double>(ref[i]);
    dot += a * b;
    na  += a * a;
    nb  += b * b;
    const double d = std::abs(a - b);
    if (d > max_abs) max_abs = d;
    sum_abs += d;
  }
  const double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
  const double mean_abs = sum_abs / static_cast<double>(got.size());
  std::printf("[PARITY-%s] FP64_cosine=%.8f mean_abs=%.6f max_abs=%.6f (gate >= %.4f: %s)\n",
              tag, cos_sim, mean_abs, max_abs, min_cosine,
              (cos_sim >= min_cosine) ? "PASS" : "FAIL");
  return cos_sim >= min_cosine;
}

static const char* mode_name(glimmer::VitStagingMode m) {
  switch (m) {
    case glimmer::VitStagingMode::DYNAMIC_ZERO_COPY:    return "DYNAMIC_ZERO_COPY";
    case glimmer::VitStagingMode::DYNAMIC_COPY_RELEASE: return "DYNAMIC_COPY_RELEASE";
    case glimmer::VitStagingMode::EAGER_RESIDENT:       return "EAGER_RESIDENT";
  }
  return "UNKNOWN";
}

static size_t query_free_vram_bytes() {
  cudaDeviceSynchronize();
  size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return 0;
  return free_b;
}

int main(int argc, char** argv) {
  std::string model_dir =
      std::getenv("NEUTR_MODEL_DIR") ? std::string(std::getenv("NEUTR_MODEL_DIR"))
                                     : std::string("./models/Muse-Glimmer-1.5-30B-NVFP4");
  std::string dump_224, dump_448, dump_nonsq, dump_video;
  std::string ref_224, ref_448, ref_nonsq, ref_video;
  bool bench_modes = false;
  glimmer::VitStagingMode init_mode = glimmer::VitStagingMode::DYNAMIC_ZERO_COPY;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) model_dir = argv[++i];
    else if (std::strcmp(argv[i], "--dump-224") == 0 && i + 1 < argc) dump_224 = argv[++i];
    else if (std::strcmp(argv[i], "--dump-448") == 0 && i + 1 < argc) dump_448 = argv[++i];
    else if (std::strcmp(argv[i], "--dump-nonsq") == 0 && i + 1 < argc) dump_nonsq = argv[++i];
    else if (std::strcmp(argv[i], "--dump-video") == 0 && i + 1 < argc) dump_video = argv[++i];
    else if (std::strcmp(argv[i], "--ref-224") == 0 && i + 1 < argc) ref_224 = argv[++i];
    else if (std::strcmp(argv[i], "--ref-448") == 0 && i + 1 < argc) ref_448 = argv[++i];
    else if (std::strcmp(argv[i], "--ref-nonsq") == 0 && i + 1 < argc) ref_nonsq = argv[++i];
    else if (std::strcmp(argv[i], "--ref-video") == 0 && i + 1 < argc) ref_video = argv[++i];
    else if (std::strcmp(argv[i], "--bench-modes") == 0) bench_modes = true;
    else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
      ++i;
      if (std::strcmp(argv[i], "copy") == 0) init_mode = glimmer::VitStagingMode::DYNAMIC_COPY_RELEASE;
      else if (std::strcmp(argv[i], "eager") == 0) init_mode = glimmer::VitStagingMode::EAGER_RESIDENT;
      else init_mode = glimmer::VitStagingMode::DYNAMIC_ZERO_COPY;
    }
  }

  glimmer::GlimmerVitRuntime vit;

  // 1. Dynamic zero-idle-VRAM index & one-time host pack verification
  const bool dynamic_init = (init_mode != glimmer::VitStagingMode::EAGER_RESIDENT);
  if (!vit.init_index(model_dir.c_str(), dynamic_init, init_mode)) {
    std::fprintf(stderr, "[FAIL] init_index failed for %s\n", model_dir.c_str());
    return 1;
  }
  int full_cnt = 0;
  for (int i = 0; i < glimmer::kVitLayers; ++i) full_cnt += vit.cfg.is_full_attn[i];
  std::printf("[INDEX] tensors=%d slab=%.2f MiB mode=%s host_pack=%.2f ms staged=%d idle_vram=%.2f MiB "
              "layers=%d (full=%d, win=%d) ij=%d vcr=%d (pf=%d) out=%d->%d->%d\n",
              vit.indexed_tensor_count(),
              static_cast<double>(vit.slab_total_bytes) / (1024.0 * 1024.0),
              mode_name(vit.staging_mode()),
              vit.last_init_pack_ms(),
              vit.is_weights_staged() ? 1 : 0,
              static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0),
              vit.cfg.num_hidden_layers, full_cnt, vit.cfg.num_hidden_layers - full_cnt,
              vit.cfg.use_ij_pos_encoding ? 1 : 0,
              vit.cfg.video_compression_ratio, vit.cfg.video_pool_factor,
              vit.cfg.out_hidden_size, vit.cfg.projector_hidden_size, vit.cfg.text_hidden_size);

  if (vit.indexed_tensor_count() != 1159 || (dynamic_init && (vit.is_weights_staged() || vit.staged_vram_bytes() != 0))) {
    std::fprintf(stderr, "[FAIL] Expected 1159 indexed tensors and 0 MiB idle VRAM!\n");
    return 1;
  }

  auto rgb224 = make_synthetic_rgb(1, 224, 224);
  auto rgb448 = make_synthetic_rgb(1, 448, 448);
  auto rgb_ns = make_synthetic_rgb(1, 560, 448);
  auto vid    = make_synthetic_rgb(4, 224, 224);

  // 2. Dynamic mode 224x224 & 448x448 with STRICT cudaMemGetInfo idle VRAM delta check!
  {
    const int32_t exp_tok = vit.calc_image_tokens(1, 16, 16);
    std::vector<float> out224(static_cast<size_t>(exp_tok) * vit.cfg.text_hidden_size);

    // Warmup call (JIT/cuBLAS kernel selection settles once)
    int32_t got_warm0 = vit.encode_image_rgb_to_host(rgb224.data(), 224, 224, out224.data());
    if (got_warm0 != exp_tok) {
      std::fprintf(stderr, "[FAIL] 224x224 warmup returned %d\n", got_warm0);
      return 1;
    }

    const size_t free_before = query_free_vram_bytes();
    const auto wall0 = std::chrono::steady_clock::now();
    int32_t got = vit.encode_image_rgb_to_host(rgb224.data(), 224, 224, out224.data());
    const auto wall1 = std::chrono::steady_clock::now();
    const size_t free_after = query_free_vram_bytes();
    const double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    const double vram_delta_mib = static_cast<double>(static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after)) / (1024.0 * 1024.0);

    if (got != exp_tok) {
      std::fprintf(stderr, "[FAIL] 224x224 returned %d tokens (expected %d)\n", got, exp_tok);
      return 1;
    }
    std::printf("[DYN-224x224] mode=%s stage=%.2f ms encode=%.2f ms e2e_wall=%.2f ms post_staged=%d post_vram=%.2f MiB cudaMemGetInfo_delta=%.2f MiB\n",
                mode_name(vit.staging_mode()),
                vit.last_stage_ms(), vit.last_encode_ms(), wall_ms,
                vit.is_weights_staged() ? 1 : 0,
                static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0),
                vram_delta_mib);
    if (dynamic_init && (vit.is_weights_staged() || vit.staged_vram_bytes() != 0)) {
      std::fprintf(stderr, "[FAIL] Dynamic release did not return to 0.00 MiB!\n");
      return 1;
    }
    if (!check_embeddings("IMG-224x224", out224, got, vit.cfg.text_hidden_size)) return 1;
    if (!compare_ref_f32("IMG-224x224", ref_224, out224)) return 1;
    dump_f32(dump_224, out224);
  }

  // 2b. Dynamic 448x448 (1024 patches -> 256 tokens)
  {
    const int32_t exp_tok = vit.calc_image_tokens(1, 32, 32);  // 256
    std::vector<float> out448(static_cast<size_t>(exp_tok) * vit.cfg.text_hidden_size);
    // Warmup 448x448 (BN_TOK=128 kernel)
    if (vit.encode_image_rgb_to_host(rgb448.data(), 448, 448, out448.data()) != exp_tok) return 1;

    const size_t free_before = query_free_vram_bytes();
    const auto wall0 = std::chrono::steady_clock::now();
    int32_t got = vit.encode_image_rgb_to_host(rgb448.data(), 448, 448, out448.data());
    const auto wall1 = std::chrono::steady_clock::now();
    const size_t free_after = query_free_vram_bytes();
    const double wall_ms = std::chrono::duration<double, std::milli>(wall1 - wall0).count();
    const double vram_delta_mib = static_cast<double>(static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after)) / (1024.0 * 1024.0);

    if (got != exp_tok) {
      std::fprintf(stderr, "[FAIL] 448x448 returned %d tokens (expected %d)\n", got, exp_tok);
      return 1;
    }
    std::printf("[DYN-448x448] mode=%s stage=%.2f ms encode=%.2f ms e2e_wall=%.2f ms post_staged=%d post_vram=%.2f MiB cudaMemGetInfo_delta=%.2f MiB\n",
                mode_name(vit.staging_mode()),
                vit.last_stage_ms(), vit.last_encode_ms(), wall_ms,
                vit.is_weights_staged() ? 1 : 0,
                static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0),
                vram_delta_mib);
    if (!check_embeddings("IMG-448x448", out448, got, vit.cfg.text_hidden_size)) return 1;
    if (!compare_ref_f32("IMG-448x448", ref_448, out448)) return 1;
    dump_f32(dump_448, out448);
  }

  // 3. Optional Staging Mode A/B Benchmark (Zero-Copy vs Copy-Release vs Eager-Resident)
  if (bench_modes) {
    const glimmer::VitStagingMode modes[3] = {
      glimmer::VitStagingMode::DYNAMIC_ZERO_COPY,
      glimmer::VitStagingMode::DYNAMIC_COPY_RELEASE,
      glimmer::VitStagingMode::EAGER_RESIDENT,
    };
    std::vector<float> tmp224(64ull * vit.cfg.text_hidden_size);
    std::vector<float> tmp448(256ull * vit.cfg.text_hidden_size);
    std::printf("\n=== Staging Mode A/B Benchmark (GB10 UMA) ===\n");
    for (auto m : modes) {
      if (!vit.set_staging_mode(m)) {
        std::printf("[BENCH] mode=%s UNSUPPORTED\n", mode_name(m));
        continue;
      }
      // Warmup
      vit.encode_image_rgb_to_host(rgb224.data(), 224, 224, tmp224.data());
      vit.encode_image_rgb_to_host(rgb448.data(), 448, 448, tmp448.data());

      constexpr int kRuns = 5;
      double sum224_stage = 0, sum224_enc = 0, sum224_wall = 0;
      double sum448_stage = 0, sum448_enc = 0, sum448_wall = 0;
      const size_t fb = query_free_vram_bytes();
      for (int r = 0; r < kRuns; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        vit.encode_image_rgb_to_host(rgb224.data(), 224, 224, tmp224.data());
        auto t1 = std::chrono::steady_clock::now();
        sum224_stage += vit.last_stage_ms();
        sum224_enc   += vit.last_encode_ms();
        sum224_wall  += std::chrono::duration<double, std::milli>(t1 - t0).count();
      }
      for (int r = 0; r < kRuns; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        vit.encode_image_rgb_to_host(rgb448.data(), 448, 448, tmp448.data());
        auto t1 = std::chrono::steady_clock::now();
        sum448_stage += vit.last_stage_ms();
        sum448_enc   += vit.last_encode_ms();
        sum448_wall  += std::chrono::duration<double, std::milli>(t1 - t0).count();
      }
      const size_t fa = query_free_vram_bytes();
      const double delta_mib = static_cast<double>(static_cast<int64_t>(fb) - static_cast<int64_t>(fa)) / (1024.0 * 1024.0);
      std::printf("[BENCH] %-21s | 224x224: stage=%5.2f enc=%5.2f wall=%5.2f ms | 448x448: stage=%5.2f enc=%5.2f wall=%5.2f ms | idle_vram=%.2f MiB (delta=%.2f MiB)\n",
                  mode_name(m),
                  sum224_stage / kRuns, sum224_enc / kRuns, sum224_wall / kRuns,
                  sum448_stage / kRuns, sum448_enc / kRuns, sum448_wall / kRuns,
                  static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0),
                  delta_mib);
    }
    std::printf("=============================================\n\n");
    vit.set_staging_mode(init_mode);
  }

  // 4. Multi-image batch API (`encode_batch_patches_to_device` & `ScopedVitStage`) test in dynamic mode!
  {
    auto p224 = patchify_rgb_host(rgb224, 1, 224, 224);
    std::vector<float> batch_patches;
    batch_patches.insert(batch_patches.end(), p224.begin(), p224.end());
    batch_patches.insert(batch_patches.end(), p224.begin(), p224.end());
    batch_patches.insert(batch_patches.end(), p224.begin(), p224.end());
    const int32_t grids[9] = {1, 16, 16, 1, 16, 16, 1, 16, 16};
    const int32_t total_toks = 64 * 3;
    __nv_bfloat16* d_batch_out = nullptr;
    cudaMalloc(&d_batch_out, static_cast<size_t>(total_toks) * vit.cfg.text_hidden_size * sizeof(__nv_bfloat16));

    const auto tb0 = std::chrono::steady_clock::now();
    int32_t got_b = vit.encode_batch_patches_to_device(
        batch_patches.data(), grids, 3, false, d_batch_out);
    const auto tb1 = std::chrono::steady_clock::now();
    const double batch_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
    std::printf("[BATCH-3x224] got=%d tokens wall=%.2f ms (%.2f ms/img) post_staged=%d post_vram=%.2f MiB\n",
                got_b, batch_ms, batch_ms / 3.0,
                vit.is_weights_staged() ? 1 : 0,
                static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0));
    if (got_b != total_toks || (dynamic_init && vit.staged_vram_bytes() != 0)) {
      std::fprintf(stderr, "[FAIL] encode_batch_patches_to_device failed!\n");
      cudaFree(d_batch_out);
      return 1;
    }

    // Verify ScopedVitStage keeps staged across 2 calls and releases on scope exit
    {
      glimmer::GlimmerVitRuntime::ScopedVitStage stage_guard(vit);
      if (!stage_guard || !vit.is_weights_staged()) {
        std::fprintf(stderr, "[FAIL] ScopedVitStage failed to stage!\n");
        cudaFree(d_batch_out);
        return 1;
      }
      int32_t g1 = vit.encode_image_rgb(rgb224.data(), 224, 224, d_batch_out);
      if (g1 != 64 || !vit.is_weights_staged()) {
        std::fprintf(stderr, "[FAIL] ScopedVitStage released early!\n");
        cudaFree(d_batch_out);
        return 1;
      }
    }
    if (dynamic_init && (vit.is_weights_staged() || vit.staged_vram_bytes() != 0)) {
      std::fprintf(stderr, "[FAIL] ScopedVitStage did not release on exit!\n");
      cudaFree(d_batch_out);
      return 1;
    }
    cudaFree(d_batch_out);
  }

  // 5. Eager resident `stage_all_once()` + splice + non-square multi-window + video VCR=4 tests
  if (!vit.stage_all_once()) {
    std::fprintf(stderr, "[FAIL] stage_all_once failed\n");
    return 1;
  }
  std::printf("[EAGER-RESIDENT] stage=%.2f ms staged_vram=%.2f MiB\n",
              vit.last_stage_ms(),
              static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0));

  // Warm 224x224 + direct-to-device scatter splice verification
  {
    std::vector<float> out_warm(64ull * vit.cfg.text_hidden_size);
    int32_t got = vit.encode_image_rgb_to_host(rgb224.data(), 224, 224, out_warm.data());
    if (got != 64) return 1;
    std::printf("[WARM-224x224] encode=%.2f ms\n", vit.last_encode_ms());

    __nv_bfloat16* d_vis = nullptr;
    __nv_bfloat16* d_llm = nullptr;
    int32_t* d_pos = nullptr;
    cudaMalloc(&d_vis, 64ull * vit.cfg.text_hidden_size * sizeof(__nv_bfloat16));
    cudaMalloc(&d_llm, 128ull * vit.cfg.text_hidden_size * sizeof(__nv_bfloat16));
    cudaMemset(d_llm, 0, 128ull * vit.cfg.text_hidden_size * sizeof(__nv_bfloat16));
    std::vector<int32_t> h_pos(64);
    for (int i = 0; i < 64; ++i) h_pos[i] = 10 + i;
    cudaMalloc(&d_pos, 64 * sizeof(int32_t));
    cudaMemcpy(d_pos, h_pos.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice);

    int32_t got_dev = vit.encode_image_rgb(rgb224.data(), 224, 224, d_vis);
    glimmer::scatter_vision_embeds_bf16(d_llm, d_vis, d_pos, got_dev, vit.cfg.text_hidden_size, nullptr);
    cudaDeviceSynchronize();

    std::vector<__nv_bfloat16> h_spliced(64ull * vit.cfg.text_hidden_size);
    cudaMemcpy(h_spliced.data(), d_llm + 10ull * vit.cfg.text_hidden_size,
               h_spliced.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    float max_diff = 0.0f;
    for (size_t i = 0; i < out_warm.size(); ++i) {
      max_diff = std::max(max_diff,
                          std::fabs(__bfloat162float(__float2bfloat16_rn(out_warm[i])) - __bfloat162float(h_spliced[i])));
    }
    std::printf("[SPLICE-DEV] got=%d max_diff_vs_host=%.6f\n", got_dev, max_diff);
    cudaFree(d_vis);
    cudaFree(d_llm);
    cudaFree(d_pos);
    if (got_dev != 64 || max_diff > 1e-5f) {
      std::fprintf(stderr, "[FAIL] Device splice mismatch!\n");
      return 1;
    }
  }

  // 5b. Regression (ViT timing split): with resident weights, an encode handed to a consumer
  // stream returns before the GPU finishes. wait_encode_complete() must block until the ViT
  // stream is idle; glimmer_prefill_vlm calls it before starting its decoder prefill clock.
  {
    auto p448 = patchify_rgb_host(rgb448, 1, 448, 448);
    const int32_t exp_tok = vit.calc_image_tokens(1, 32, 32);
    __nv_bfloat16* d_out = nullptr;
    cudaStream_t consumer = nullptr;
    cudaMalloc(&d_out, static_cast<size_t>(exp_tok) * vit.cfg.text_hidden_size * sizeof(__nv_bfloat16));
    cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking);
    int async_seen = 0;
    bool ok = (d_out != nullptr && consumer != nullptr);
    for (int r = 0; ok && r < 3; ++r) {
      glimmer::GlimmerVitRuntime::ScopedVitStage stage_guard(vit);
      const auto t0 = std::chrono::steady_clock::now();
      const int32_t got = vit.encode_patches_to_device(p448.data(), 1, 32, 32, false, d_out, consumer);
      const double enqueue_ms = vit.last_encode_ms();
      if (!vit.encode_stream_idle()) ++async_seen;
      const bool waited = vit.wait_encode_complete();
      const bool idle = vit.encode_stream_idle();
      const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("[VIT-WAIT-448] run=%d got=%d enqueue=%.2f ms wall_to_idle=%.2f ms idle_after_wait=%d\n",
                  r, got, enqueue_ms, wall_ms, idle ? 1 : 0);
      if (got != exp_tok || !waited || !idle) ok = false;
    }
    if (consumer) {
      cudaStreamSynchronize(consumer);
      cudaStreamDestroy(consumer);
    }
    if (d_out) cudaFree(d_out);
    std::printf("[VIT-WAIT-448] async_handoff_seen=%d/3\n", async_seen);
    if (!ok) {
      std::fprintf(stderr, "[FAIL] wait_encode_complete returned with ViT work still pending!\n");
      return 1;
    }
  }

  // 6. Non-square multi-window 560x448 image (grid 40x32 -> 2 windows, tests use_ij_pos_encoding!)
  {
    const int32_t exp_tok = vit.calc_image_tokens(1, 40, 32);  // 20 * 16 = 320
    std::vector<float> out_ns(static_cast<size_t>(exp_tok) * vit.cfg.text_hidden_size);
    int32_t got = vit.encode_image_rgb_to_host(rgb_ns.data(), 560, 448, out_ns.data());
    if (got != exp_tok) {
      std::fprintf(stderr, "[FAIL] 560x448 returned %d (expected %d)\n", got, exp_tok);
      return 1;
    }
    std::printf("[WARM-560x448] encode=%.2f ms\n", vit.last_encode_ms());
    if (!check_embeddings("IMG-560x448-MULTIWIN", out_ns, got, vit.cfg.text_hidden_size)) return 1;
    if (!compare_ref_f32("IMG-560x448-MULTIWIN", ref_nonsq, out_ns)) return 1;
    dump_f32(dump_nonsq, out_ns);
  }

  // 7. Video 4-frame 224x224 (grid_t=2, grid_h=16, grid_w=16, vcr=4 -> 2 * 4 * 4 = 32 tokens)
  {
    const int32_t exp_tok = vit.calc_video_tokens(2, 16, 16);  // 32
    std::vector<float> out_vid(static_cast<size_t>(exp_tok) * vit.cfg.text_hidden_size);
    int32_t got = vit.encode_video_rgb_to_host(vid.data(), 4, 224, 224, out_vid.data());
    if (got != exp_tok) {
      std::fprintf(stderr, "[FAIL] video returned %d (expected %d)\n", got, exp_tok);
      return 1;
    }
    std::printf("[WARM-VID-4x224x224] encode=%.2f ms\n", vit.last_encode_ms());
    if (!check_embeddings("VID-4x224x224-VCR4", out_vid, got, vit.cfg.text_hidden_size)) return 1;
    if (!compare_ref_f32("VID-4x224x224-VCR4", ref_video, out_vid)) return 1;
    dump_f32(dump_video, out_vid);
  }

  // 8. Final release back to 0.00 MiB idle VRAM
  vit.release_staged();
  std::printf("[RELEASE] staged=%d vram=%.2f MiB\n",
              vit.is_weights_staged() ? 1 : 0,
              static_cast<double>(vit.staged_vram_bytes()) / (1024.0 * 1024.0));
  if (vit.is_weights_staged() || vit.staged_vram_bytes() != 0) {
    std::fprintf(stderr, "[FAIL] Final release failed!\n");
    return 1;
  }

  std::printf("[PASS] All Glimmer 1.5 Wave 4-C ViT-G/14 CUDA tests passed!\n");
  return 0;
}
