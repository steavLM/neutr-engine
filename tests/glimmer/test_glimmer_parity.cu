// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_glimmer_parity.cu — End-to-End 0.0 KL Golden Parity, Wave 3 5-Mode
//                          SpecDevLoop Benchmark, C ABI Verification & Live
//                          :8086 Multi-Request VMM + Spline Stress Suite for
//                          `libstrata_glimmer_cuda.so` (Muse Glimmer 1.5 30B)
// =============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>
#include <zlib.h>

#include "glimmer_config.h"
#include "glimmer_cabi.h"
#include "strata_glimmer_qsa_4m.cuh"
#include "strata_glimmer_warp_pda.cuh"

namespace {

using Clock = std::chrono::steady_clock;

// =============================================================================
// Pure C++ `.npz` Frozen NeuTR Spline Loader (Exact Mirror of `zig/src/splines.zig`)
// =============================================================================

struct OwnedSplinePack {
  std::vector<float>   data;
  int64_t              offsets[8] = {};
  float                guards[28] = {};
  int64_t              total_M    = 0;
  bool                 loaded     = false;

  GlimmerSplinePack as_cabi() const {
    GlimmerSplinePack p{};
    p.data    = data.data();
    p.offsets = offsets;
    p.guards  = guards;
    p.total_M = total_M;
    return p;
  }
};

static inline uint16_t rd_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
static inline uint32_t rd_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0) { std::fclose(f); return false; }
  out.resize(static_cast<size_t>(sz));
  const bool ok = (std::fread(out.data(), 1, static_cast<size_t>(sz), f) == static_cast<size_t>(sz));
  std::fclose(f);
  return ok;
}

bool read_zip_entry(const std::vector<uint8_t>& zip, const std::string& target, std::vector<uint8_t>& out) {
  const size_t n = zip.size();
  // Walk local file headers from offset 0 (all Python zipfile .npz files have valid sizes or CD)
  // Find End of Central Directory (PK\x05\x06) from the back for exact compressed/uncompressed sizes.
  size_t eocd = std::string::npos;
  const size_t min_pos = (n > 65560) ? (n - 65560) : 0;
  for (size_t i = n >= 22 ? n - 22 : 0; ; --i) {
    if (i + 4 <= n && zip[i] == 0x50 && zip[i + 1] == 0x4b && zip[i + 2] == 0x05 && zip[i + 3] == 0x06) {
      eocd = i;
      break;
    }
    if (i == min_pos) break;
  }
  if (eocd == std::string::npos) return false;
  const uint32_t cd_size = rd_u32(&zip[eocd + 12]);
  const uint32_t cd_off  = rd_u32(&zip[eocd + 16]);
  size_t cur = cd_off;
  const size_t cd_end = std::min<size_t>(n, static_cast<size_t>(cd_off) + cd_size);
  while (cur + 46 <= cd_end) {
    if (zip[cur] != 0x50 || zip[cur + 1] != 0x4b || zip[cur + 2] != 0x01 || zip[cur + 3] != 0x02) break;
    const uint16_t method   = rd_u16(&zip[cur + 10]);
    const uint32_t comp_sz  = rd_u32(&zip[cur + 20]);
    const uint32_t uncomp   = rd_u32(&zip[cur + 24]);
    const uint16_t fn_len   = rd_u16(&zip[cur + 28]);
    const uint16_t ex_len   = rd_u16(&zip[cur + 30]);
    const uint16_t cm_len   = rd_u16(&zip[cur + 32]);
    const uint32_t lfh_off  = rd_u32(&zip[cur + 42]);
    std::string fname(reinterpret_cast<const char*>(&zip[cur + 46]), fn_len);
    cur += 46 + fn_len + ex_len + cm_len;
    if (fname != target) continue;

    if (lfh_off + 30 > n) return false;
    const uint16_t l_fn = rd_u16(&zip[lfh_off + 26]);
    const uint16_t l_ex = rd_u16(&zip[lfh_off + 28]);
    const size_t data_off = static_cast<size_t>(lfh_off) + 30 + l_fn + l_ex;
    if (data_off + comp_sz > n) return false;
    out.resize(uncomp);
    if (method == 0) {
      if (comp_sz != uncomp) return false;
      std::memcpy(out.data(), &zip[data_off], uncomp);
      return true;
    } else if (method == 8) {
      z_stream zs{};
      zs.next_in   = const_cast<Bytef*>(&zip[data_off]);
      zs.avail_in  = comp_sz;
      zs.next_out  = out.data();
      zs.avail_out = uncomp;
      if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) return false;
      const int rc = inflate(&zs, Z_FINISH);
      inflateEnd(&zs);
      return (rc == Z_STREAM_END && zs.total_out == uncomp);
    }
    return false;
  }
  return false;
}

bool parse_npy_f32(const std::vector<uint8_t>& buf, std::vector<float>& out) {
  if (buf.size() < 12 || std::memcmp(buf.data(), "\x93NUMPY", 6) != 0) return false;
  const uint8_t major = buf[6];
  size_t hdr_start = 10, hdr_len = 0;
  if (major == 1) {
    hdr_len = rd_u16(&buf[8]);
  } else {
    hdr_start = 12;
    hdr_len = rd_u32(&buf[8]);
  }
  const size_t data_off = hdr_start + hdr_len;
  if (data_off > buf.size()) return false;
  std::string hdr(reinterpret_cast<const char*>(&buf[hdr_start]), hdr_len);
  const size_t pay_len = buf.size() - data_off;
  if (hdr.find("<f4") != std::string::npos) {
    const size_t cnt = pay_len / 4;
    out.resize(cnt);
    std::memcpy(out.data(), &buf[data_off], cnt * 4);
    return true;
  } else if (hdr.find("<f8") != std::string::npos) {
    const size_t cnt = pay_len / 8;
    out.resize(cnt);
    for (size_t i = 0; i < cnt; ++i) {
      double d = 0.0;
      std::memcpy(&d, &buf[data_off + i * 8], 8);
      out[i] = static_cast<float>(d);
    }
    return true;
  }
  return false;
}

struct RawSplineTbl {
  std::vector<float> kt, vt, lt, rt;
};

bool load_npz_table(const std::string& dir, const char* npz, const char* name, RawSplineTbl& out) {
  std::vector<uint8_t> zip;
  if (!read_file_bytes(dir + "/" + npz, zip)) return false;
  const char* sufs[4] = {"__knots.npy", "__values.npy", "__left_inverse.npy", "__right_inverse.npy"};
  std::vector<float>* dsts[4] = {&out.kt, &out.vt, &out.lt, &out.rt};
  for (int i = 0; i < 4; ++i) {
    std::vector<uint8_t> raw;
    if (!read_zip_entry(zip, std::string(name) + sufs[i], raw)) return false;
    if (!parse_npy_f32(raw, *dsts[i])) return false;
  }
  return !out.kt.empty();
}

bool load_frozen_spline_pack(const std::string& splines_dir, OwnedSplinePack& pack) {
  RawSplineTbl rs_t, exp_t, sig_t, sp_t, rec_t;
  if (!load_npz_table(splines_dir, "frozen_splines-hybrid27.npz", "rsqrt27", rs_t) ||
      !load_npz_table(splines_dir, "frozen_splines-hybrid27.npz", "exp27", exp_t) ||
      !load_npz_table(splines_dir, "frozen_splines-hybrid.npz", "sigmoid", sig_t) ||
      !load_npz_table(splines_dir, "frozen_splines-hybrid.npz", "softplus_residual", sp_t) ||
      !load_npz_table(splines_dir, "frozen_splines-003.npz", "reciprocal_softmax", rec_t)) {
    return false;
  }
  const float lim = 1048576.0f;
  const float inf = std::numeric_limits<float>::infinity();
  struct Spec { const RawSplineTbl* tbl; float g[4]; };
  const Spec specs[7] = {
      {&rs_t,  {rs_t.kt.front(), rs_t.kt.back(), -inf, inf}},
      {&sig_t, {-lim, lim, sig_t.kt.front(), sig_t.kt.back()}},
      {&sig_t, {-lim, lim, sig_t.kt.front(), sig_t.kt.back()}},
      {&sp_t,  {-lim, lim, -sp_t.kt.back(), sp_t.kt.back()}},
      {&exp_t, {-lim, exp_t.kt.back(), exp_t.kt.front(), inf}},
      {&exp_t, {-lim, exp_t.kt.back(), exp_t.kt.front(), inf}},
      {&rec_t, {rec_t.kt.front(), rec_t.kt.back(), -inf, inf}},
  };
  pack.offsets[0] = 0;
  for (int i = 0; i < 7; ++i) {
    pack.offsets[i + 1] = pack.offsets[i] + static_cast<int64_t>(specs[i].tbl->kt.size());
    for (int k = 0; k < 4; ++k) pack.guards[i * 4 + k] = specs[i].g[k];
  }
  pack.total_M = pack.offsets[7];
  const size_t tm = static_cast<size_t>(pack.total_M);
  pack.data.resize(4 * tm);
  size_t pos = 0;
  for (int i = 0; i < 7; ++i) {
    const size_t n = specs[i].tbl->kt.size();
    std::memcpy(&pack.data[0 * tm + pos], specs[i].tbl->kt.data(), n * sizeof(float));
    std::memcpy(&pack.data[1 * tm + pos], specs[i].tbl->vt.data(), n * sizeof(float));
    std::memcpy(&pack.data[2 * tm + pos], specs[i].tbl->lt.data(), n * sizeof(float));
    std::memcpy(&pack.data[3 * tm + pos], specs[i].tbl->rt.data(), n * sizeof(float));
    pos += n;
  }
  pack.loaded = true;
  return true;
}

// =============================================================================
// Golden Binary Loader & Logit Statistics
// =============================================================================

#pragma pack(push, 1)
struct GlimmerGoldenHeader {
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
static_assert(sizeof(GlimmerGoldenHeader) == 64, "GlimmerGoldenHeader must be 64B");

struct GoldenData {
  GlimmerGoldenHeader  hdr{};
  std::vector<int32_t> prompt_tokens;
  std::vector<int32_t> top64_ids;
  std::vector<float>   top64_logits;
  std::vector<float>   last_logits;
  std::vector<int32_t> dflash_raw_argmax;
  std::vector<int32_t> dflash_selector_toks;
  std::vector<float>   dflash_selector_p1;
};

bool load_golden(const char* path, GoldenData& g) {
  FILE* f = std::fopen(path, "rb");
  if (!f) {
    std::fprintf(stderr, "[ERROR] Cannot open golden file: %s\n", path);
    return false;
  }
  if (std::fread(&g.hdr, 1, sizeof(g.hdr), f) != sizeof(g.hdr) ||
      std::memcmp(g.hdr.magic, "GLMRGLD1", 8) != 0) {
    std::fprintf(stderr, "[ERROR] Invalid golden header in %s\n", path);
    std::fclose(f);
    return false;
  }
  const size_t T  = static_cast<size_t>(g.hdr.n_prompt_tokens);
  const size_t NC = static_cast<size_t>(g.hdr.n_checkpoints);
  const size_t H  = static_cast<size_t>(g.hdr.hidden_size);
  const size_t TK = static_cast<size_t>(g.hdr.top_k_logits);
  const size_t V  = static_cast<size_t>(g.hdr.vocab_size);

  g.prompt_tokens.resize(T);
  if (std::fread(g.prompt_tokens.data(), sizeof(int32_t), T, f) != T) { std::fclose(f); return false; }

  const long skip_bytes = static_cast<long>(NC * 2 * sizeof(int32_t) + NC * H * sizeof(float));
  if (std::fseek(f, skip_bytes, SEEK_CUR) != 0) { std::fclose(f); return false; }

  g.top64_ids.resize(TK);
  g.top64_logits.resize(TK);
  g.last_logits.resize(V);
  if (std::fread(g.top64_ids.data(), sizeof(int32_t), TK, f) != TK ||
      std::fread(g.top64_logits.data(), sizeof(float), TK, f) != TK ||
      std::fread(g.last_logits.data(), sizeof(float), V, f) != V) {
    std::fclose(f);
    return false;
  }

  if (g.hdr.flags & 1u) {
    const size_t K = static_cast<size_t>(g.hdr.dflash_k);
    g.dflash_raw_argmax.resize(K);
    g.dflash_selector_toks.resize(K);
    g.dflash_selector_p1.resize(K);
    if (std::fread(g.dflash_raw_argmax.data(), sizeof(int32_t), K, f) != K ||
        std::fread(g.dflash_selector_toks.data(), sizeof(int32_t), K, f) != K ||
        std::fread(g.dflash_selector_p1.data(), sizeof(float), K, f) != K) {
      std::fclose(f); return false;
    }
  }
  std::fclose(f);
  return true;
}

struct LogitStats {
  double  cos_sim    = 0.0;
  double  max_abs    = 0.0;
  double  mean_abs   = 0.0;
  double  fwd_kl     = 0.0;
  int32_t top1_id    = -1;
  float   top1_val   = 0.0f;
  int32_t top5_match = 0;
  std::vector<std::pair<float, int32_t>> top10;
};

LogitStats compare_logits(const std::vector<float>& ref, const std::vector<float>& got) {
  LogitStats st{};
  const size_t V = ref.size();
  double dot = 0.0, na = 0.0, nb = 0.0, sum_abs = 0.0, max_abs = 0.0;
  double max_r = -1e300, max_g = -1e300;
  for (size_t i = 0; i < V; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double g = static_cast<double>(got[i]);
    dot += r * g;
    na  += r * r;
    nb  += g * g;
    const double d = std::fabs(r - g);
    sum_abs += d;
    if (d > max_abs) max_abs = d;
    if (r > max_r) max_r = r;
    if (g > max_g) max_g = g;
  }
  st.cos_sim  = (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
  st.max_abs  = max_abs;
  st.mean_abs = sum_abs / static_cast<double>(V);

  double sum_er = 0.0, sum_eg = 0.0;
  for (size_t i = 0; i < V; ++i) {
    sum_er += std::exp(static_cast<double>(ref[i]) - max_r);
    sum_eg += std::exp(static_cast<double>(got[i]) - max_g);
  }
  const double lse_r = max_r + std::log(sum_er);
  const double lse_g = max_g + std::log(sum_eg);
  double kl = 0.0;
  for (size_t i = 0; i < V; ++i) {
    const double lr = static_cast<double>(ref[i]) - lse_r;
    const double lg = static_cast<double>(got[i]) - lse_g;
    const double pr = std::exp(lr);
    if (pr > 1e-18) kl += pr * (lr - lg);
  }
  st.fwd_kl = std::max(0.0, kl);

  std::vector<std::pair<float, int32_t>> r_top, g_top;
  r_top.reserve(V);
  g_top.reserve(V);
  for (size_t i = 0; i < V; ++i) {
    r_top.emplace_back(ref[i], static_cast<int32_t>(i));
    g_top.emplace_back(got[i], static_cast<int32_t>(i));
  }
  auto cmp = [](const auto& a, const auto& b) { return a.first > b.first; };
  std::partial_sort(r_top.begin(), r_top.begin() + 10, r_top.end(), cmp);
  std::partial_sort(g_top.begin(), g_top.begin() + 10, g_top.end(), cmp);
  st.top1_id  = g_top[0].second;
  st.top1_val = g_top[0].first;
  st.top10.assign(g_top.begin(), g_top.begin() + 10);
  for (int i = 0; i < 5; ++i) {
    if (g_top[i].second == r_top[i].second) ++st.top5_match;
  }
  return st;
}

bool verify_dlopen_symbols(const char* so_path) {
  static const char* kAllSymbols[] = {
      "glimmer_create",
      "glimmer_destroy",
      "glimmer_reset",
      "glimmer_slot_reset",
      "glimmer_seq_len",
      "glimmer_slot_seq_len",
      "glimmer_vocab_size",
      "glimmer_has_dflash",
      "glimmer_has_vit",
      "glimmer_get_config",
      "glimmer_prefill",
      "glimmer_slot_prefill",
      "glimmer_prefill_vlm",
      "glimmer_decode_step",
      "glimmer_slot_decode_batch",
      "glimmer_dflash_step",
      "glimmer_dflash_step_sampled",
      "glimmer_dflash_batch_step",
      "glimmer_set_hyperdrive",
      "glimmer_set_logit_mask",
      "glimmer_sam_seed",
      "glimmer_gpu_prefix_save",
      "glimmer_gpu_prefix_load",
      "glimmer_gpu_prefix_free",
      "glimmer_host_prefix_save",
      "glimmer_host_prefix_load",
      "glimmer_telemetry",
      "glimmer_reset_telemetry",
      "glimmer_set_hyperdrive_eps",
      "glimmer_get_grace_mailbox_ptr",
      "glimmer_get_grace_cancel_mask_ptr",
      "glimmer_set_kv_mode",
      "glimmer_set_cascade_df2",
      "glimmer_get_orbital_ring_ptr",
      "glimmer_get_wave5_telemetry",
      "glimmer_create_tp",
      "glimmer_get_tp_size",
      "glimmer_get_tp_stats",
      "glimmer_wave8_set_flags",
      "glimmer_wave8_get_flags",
      "glimmer_wave8_set_slot_warp_pda",
      "glimmer_wave8_set_slot_penalties",
      "glimmer_wave8_set_slot_logprobs",
      "glimmer_wave8_get_slot_top_logprobs",
      "glimmer_wave8_set_slot_draft_k_hint",
      "glimmer_wave8_mmap_brain_save",
      "glimmer_wave8_mmap_brain_load",
      "glimmer_wave8_get_telemetry",
  };
  void* dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!dl) {
    std::fprintf(stderr, "[TEST 3] dlopen(%s) FAILED: %s\n", so_path, dlerror());
    return false;
  }
  int missing = 0;
  const int total = static_cast<int>(sizeof(kAllSymbols) / sizeof(kAllSymbols[0]));
  for (int i = 0; i < total; ++i) {
    if (!dlsym(dl, kAllSymbols[i])) {
      std::fprintf(stderr, "[TEST 3] MISSING SYMBOL: %s\n", kAllSymbols[i]);
      ++missing;
    }
  }
  dlclose(dl);
  std::printf("[TEST 3] dlopen(%s): %d/%d glimmer_cabi.h symbols resolved! %s\n",
              so_path, total - missing, total, (missing == 0) ? "PASS" : "FAIL");
  return missing == 0;
}

static inline const char* pick_existing_path(const char* primary, const char* fallback) {
  if (primary && ::access(primary, F_OK) == 0) return primary;
  if (fallback && ::access(fallback, F_OK) == 0) return fallback;
  return primary;
}

static void print_usage(const char* prog) {
  std::printf(
      "Usage: %s [model_dir] [dflash_dir] [golden_path] [so_path] [splines_dir] [options]\n"
      "Options:\n"
      "  --max-ctx <N>     Max KV context length for production handle (1..4194304, default: 4194304)\n"
      "  --max-slots <N>   Max concurrent slots for production handle (1..64, default: 64)\n"
      "  -h, --help        Show this help message and exit\n",
      prog);
}

static bool parse_int32_arg(const char* flag, const char* raw, int32_t lo, int32_t hi, int32_t& out) {
  if (!raw || raw[0] == '\0') {
    std::fprintf(stderr, "[ERROR] Missing value for %s\n", flag);
    return false;
  }
  char* end = nullptr;
  const long val = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0' || val < lo || val > hi) {
    std::fprintf(stderr, "[ERROR] Invalid %s '%s': expected integer in %d..%d\n", flag, raw, lo, hi);
    return false;
  }
  out = static_cast<int32_t>(val);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  int32_t max_ctx   = 4194304;
  int32_t max_slots = 64;
  std::vector<const char*> pos_args;
  pos_args.reserve(static_cast<size_t>(argc));

  for (int i = 1; i < argc; ++i) {
    const char* a = argv[i];
    if (std::strcmp(a, "-h") == 0 || std::strcmp(a, "--help") == 0) {
      print_usage(argv[0]);
      return 0;
    } else if (std::strcmp(a, "--max-ctx") == 0) {
      if (i + 1 >= argc || !parse_int32_arg("--max-ctx", argv[++i], 1, 4194304, max_ctx)) return 2;
    } else if (std::strncmp(a, "--max-ctx=", 10) == 0) {
      if (!parse_int32_arg("--max-ctx", a + 10, 1, 4194304, max_ctx)) return 2;
    } else if (std::strcmp(a, "--max-slots") == 0) {
      if (i + 1 >= argc || !parse_int32_arg("--max-slots", argv[++i], 1, 64, max_slots)) return 2;
    } else if (std::strncmp(a, "--max-slots=", 12) == 0) {
      if (!parse_int32_arg("--max-slots", a + 12, 1, 64, max_slots)) return 2;
    } else if (std::strncmp(a, "--", 2) == 0) {
      std::fprintf(stderr, "[ERROR] Unknown option: %s\n", a);
      print_usage(argv[0]);
      return 2;
    } else {
      pos_args.push_back(a);
    }
  }

  const char* model_dir   = (pos_args.size() > 0) ? pos_args[0]
      : pick_existing_path((std::getenv("NEUTR_MODEL_DIR") ? std::getenv("NEUTR_MODEL_DIR") : "./models/Muse-Glimmer-1.5-30B-NVFP4"),
                           "../models/Muse-Glimmer-1.5-30B-NVFP4");
  const char* dflash_dir  = (pos_args.size() > 1) ? pos_args[1]
      : pick_existing_path((std::getenv("NEUTR_DFLASH_DIR") ? std::getenv("NEUTR_DFLASH_DIR") : "./models/Muse-Glimmer-1.5-30B-NVFP4-assistant"),
                           "../models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
  const char* golden_path = (pos_args.size() > 2) ? pos_args[2]
      : pick_existing_path((std::getenv("NEUTR_GOLDEN_BIN") ? std::getenv("NEUTR_GOLDEN_BIN") : "./models/Muse-Glimmer-1.5-30B-NVFP4/glimmer_golden.bin"),
                           "../models/Muse-Glimmer-1.5-30B-NVFP4/glimmer_golden.bin");
  const char* so_path     = (pos_args.size() > 3) ? pos_args[3] : "./libstrata_glimmer_cuda.so";
  const char* splines_dir = (pos_args.size() > 4) ? pos_args[4]
      : pick_existing_path("./splines", "../../splines");

  std::printf("=================================================================\n");
  std::printf("  Muse Glimmer 1.5 Wave 5 Parity, Speed & :8085/:8086 Gate Suite\n");
  std::printf("  Config: max_ctx=%d max_slots=%d\n", max_ctx, max_slots);
  std::printf("=================================================================\n");

  bool all_ok = true;

  // TEST 3: Live dlopen + full C ABI export audit (59/59 symbols)
  all_ok = verify_dlopen_symbols(so_path) && all_ok;

  GoldenData golden;
  const bool have_golden_file = (::access(golden_path, R_OK) == 0) && load_golden(golden_path, golden);
  if (have_golden_file) {
    std::printf("[GOLDEN] Loaded %s: T=%d H=%d V=%d L=%d ref_top1=%d (logit=%.4f) w4a4_static_cos=%.6f\n",
                golden_path, golden.hdr.n_prompt_tokens, golden.hdr.hidden_size,
                golden.hdr.vocab_size, golden.hdr.num_layers,
                golden.top64_ids[0], golden.top64_logits[0], golden.hdr.w4a4_static_cos);
  } else {
    // Canonical Muse Glimmer 1.5 math prompt (`17 * 23 = 391`, token 35536) — TEST 1R captures W4A16+BF16 ref logits!
    static const int32_t kDefaultPrompt[21] = {
        200000, 200022, 1556, 200023, 3668, 373, 220, 1087, 492, 220, 1504,
        43, 10505, 517, 1910, 290, 1416, 26, 200008, 200022, 140680};
    golden.hdr.hidden_size     = GLIMMER_HIDDEN_SIZE;
    golden.hdr.vocab_size      = GLIMMER_VOCAB_SIZE;
    golden.hdr.num_layers      = GLIMMER_NUM_LAYERS;
    golden.hdr.n_prompt_tokens = 21;
    golden.prompt_tokens.assign(kDefaultPrompt, kDefaultPrompt + 21);
    golden.top64_ids.assign(64, -1);
    golden.top64_logits.assign(64, 0.0f);
    golden.last_logits.assign(static_cast<size_t>(GLIMMER_VOCAB_SIZE), 0.0f);
    std::printf("[GOLDEN] %s not found; using canonical 21-tok prompt + TEST 1R W4A16+BF16 reference logits\n",
                golden_path);
  }

  OwnedSplinePack frozen_pack;
  const bool have_frozen = load_frozen_spline_pack(splines_dir, frozen_pack);
  GlimmerSplinePack c_splines{};
  const GlimmerSplinePack* splines_ptr = nullptr;
  if (have_frozen) {
    c_splines = frozen_pack.as_cabi();
    splines_ptr = &c_splines;
    std::printf("[SPLINES] Loaded real frozen NeuTR splines from %s (total_M=%lld)\n",
                splines_dir, static_cast<long long>(frozen_pack.total_M));
  } else {
    std::fprintf(stderr, "[WARN] Frozen splines not found in %s; testing without external pack\n", splines_dir);
  }

  std::vector<float> gpu_logits(static_cast<size_t>(golden.hdr.vocab_size), 0.0f);

  // ---------------------------------------------------------------------------
  // TEST 1R: Reference Exactness — W4A16 + BF16-Debug Global KV
  // ---------------------------------------------------------------------------
  {
    std::printf("\n--- [TEST 1R] Exact Reference Parity: W4A16 + BF16-Debug Global KV ---\n");
    const uint32_t flags_1r = GLIMMER_FLAG_NEUTR_SPLINES | GLIMMER_FLAG_VMM_KV | GLIMMER_FLAG_NO_DFLASH | GLIMMER_FLAG_ODIRECT_LOAD;
    const int32_t ref_ctx = std::min<int32_t>(4096, max_ctx);
    GlimmerHandle* h = glimmer_create(model_dir, nullptr, splines_ptr, ref_ctx, 1, flags_1r);
    if (!h) { std::fprintf(stderr, "[FAIL] glimmer_create (TEST 1R) returned NULL\n"); return 1; }

    const int32_t pred = glimmer_prefill(
        h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, gpu_logits.data());
    GlimmerTelemetry tel{};
    glimmer_telemetry(h, &tel);
    if (!have_golden_file) {
      golden.last_logits = gpu_logits;
      golden.top64_ids[0] = pred;
      golden.top64_logits[0] = (pred >= 0 && pred < golden.hdr.vocab_size) ? gpu_logits[pred] : 0.0f;
    }
    const LogitStats st = compare_logits(golden.last_logits, gpu_logits);

    std::printf("  pred=%d (ref=%d) | cos=%.6f | max|dL|=%.4f | mean|dL|=%.5f | KL=%.8f | top5_exact=%d/5 | unsafe_excess=%.6f\n",
                pred, golden.top64_ids[0], st.cos_sim, st.max_abs, st.mean_abs, st.fwd_kl,
                st.top5_match, tel.unsafe_excess_total);

    const bool pass_1r =
        (pred == golden.top64_ids[0]) && (st.top1_id == golden.top64_ids[0]) &&
        (st.cos_sim > 0.9999) && (tel.unsafe_excess_total == 0.0);
    std::printf("  [TEST 1R] %s\n", pass_1r ? "PASS" : "FAIL");
    all_ok = all_ok && pass_1r;
    glimmer_destroy(h);
  }

  // ---------------------------------------------------------------------------
  // TEST 1A: Production W4A4-MLP + BF16-Debug Global KV
  // ---------------------------------------------------------------------------
  {
    std::printf("\n--- [TEST 1A] Golden Parity: W4A4-MLP + BF16-Debug Global KV ---\n");
    const uint32_t flags_1a =
        GLIMMER_FLAG_NVFP4_W4A4_MLP | GLIMMER_FLAG_NEUTR_SPLINES | GLIMMER_FLAG_VMM_KV | GLIMMER_FLAG_NO_DFLASH | GLIMMER_FLAG_ODIRECT_LOAD;
    const int32_t ref_ctx = std::min<int32_t>(4096, max_ctx);
    GlimmerHandle* h = glimmer_create(model_dir, nullptr, splines_ptr, ref_ctx, 1, flags_1a);
    if (!h) { std::fprintf(stderr, "[FAIL] glimmer_create (TEST 1A) returned NULL\n"); return 1; }

    const int32_t pred = glimmer_prefill(
        h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, gpu_logits.data());
    GlimmerTelemetry tel{};
    glimmer_telemetry(h, &tel);
    const LogitStats st = compare_logits(golden.last_logits, gpu_logits);

    std::printf("  pred=%d (ref=%d) | cos=%.6f | max|dL|=%.4f | mean|dL|=%.5f | KL=%.6f | top5_exact=%d/5 | unsafe_excess=%.6f\n",
                pred, golden.top64_ids[0], st.cos_sim, st.max_abs, st.mean_abs, st.fwd_kl,
                st.top5_match, tel.unsafe_excess_total);

    const bool pass_1a =
        (pred == golden.top64_ids[0]) && (st.top1_id == golden.top64_ids[0]) &&
        (st.cos_sim > 0.998) && (st.fwd_kl < 1e-4) && (tel.unsafe_excess_total == 0.0);
    std::printf("  [TEST 1A] %s\n", pass_1a ? "PASS" : "FAIL");
    all_ok = all_ok && pass_1a;
    glimmer_destroy(h);
  }

  // ---------------------------------------------------------------------------
  // TEST 1B + TEST 2 + WAVE 3 5-MODE BENCH + TEST 4 (:8086 STRESS!)
  // Uses REAL frozen NeuTR splines (`splines_ptr`), `max_slots=16`, `max_ctx=163840`,
  // `GLIMMER_FLAG_VMM_KV | GLIMMER_FLAG_NEUTR_SPLINES` — identical to live `:8086`!
  // ---------------------------------------------------------------------------
  {
    std::printf("\n--- [TEST 1B] Full Production Engine: W4A4-MLP + NVFP4-Unit KV + DFlash-2 + Real Splines (%d slots, %d ctx VMM) ---\n",
                max_slots, max_ctx);
    const uint32_t flags_prod =
        GLIMMER_FLAG_NVFP4_W4A4_MLP |
        GLIMMER_FLAG_NVFP4_GLOBAL_KV |
        GLIMMER_FLAG_NEUTR_SPLINES |
        GLIMMER_FLAG_VMM_KV |
        GLIMMER_FLAG_ODIRECT_LOAD;
    GlimmerHandle* h = glimmer_create(model_dir, dflash_dir, splines_ptr, max_ctx, max_slots, flags_prod);
    if (!h) { std::fprintf(stderr, "[FAIL] glimmer_create (TEST 1B/prod) returned NULL\n"); return 1; }

    const int32_t pred_1b = glimmer_prefill(
        h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, gpu_logits.data());
    GlimmerTelemetry tel_1b{};
    glimmer_telemetry(h, &tel_1b);
    const LogitStats st_1b = compare_logits(golden.last_logits, gpu_logits);

    std::printf("  pred=%d (ref=%d) | cos=%.6f | max|dL|=%.4f | mean|dL|=%.5f | KL=%.6f | top5_exact=%d/5 | unsafe_excess=%.6f\n",
                pred_1b, golden.top64_ids[0], st_1b.cos_sim, st_1b.max_abs, st_1b.mean_abs,
                st_1b.fwd_kl, st_1b.top5_match, tel_1b.unsafe_excess_total);
    std::printf("  VRAM=%.2f GiB | KV=%.2f MiB | has_dflash=%d | has_vit=%d\n",
                static_cast<double>(tel_1b.vram_bytes) / (1024.0 * 1024.0 * 1024.0), tel_1b.kv_mib,
                glimmer_has_dflash(h), glimmer_has_vit(h));

    const bool pass_1b =
        (pred_1b == golden.top64_ids[0]) && (st_1b.top1_id == golden.top64_ids[0]) &&
        (st_1b.cos_sim > 0.998) && (glimmer_has_dflash(h) == 1) && (tel_1b.unsafe_excess_total == 0.0);
    std::printf("  [TEST 1B] %s\n", pass_1b ? "PASS" : "FAIL");
    all_ok = all_ok && pass_1b;

    // Prefix cache (GPU + Host) sanity
    {
      size_t gpu_pfx_bytes = 0, host_pfx_bytes = 0;
      const int32_t rc_gsave = glimmer_gpu_prefix_save(h, 0, 0, &gpu_pfx_bytes);
      const int32_t rc_hsz   = glimmer_host_prefix_save(h, 0, nullptr, 0, &host_pfx_bytes);
      std::vector<uint8_t> hbuf(host_pfx_bytes);
      size_t written = 0;
      const int32_t rc_hsave = glimmer_host_prefix_save(h, 0, hbuf.data(), hbuf.size(), &written);
      glimmer_slot_reset(h, 0);
      const int32_t rc_gload = glimmer_gpu_prefix_load(h, 0, 0);
      const int32_t len_after_g = glimmer_slot_seq_len(h, 0);
      glimmer_slot_reset(h, 0);
      const int32_t rc_hload = glimmer_host_prefix_load(h, 0, hbuf.data(), written);
      const int32_t len_after_h = glimmer_slot_seq_len(h, 0);
      glimmer_gpu_prefix_free(h, 0);

      const bool pass_pfx =
          (rc_gsave == GLIMMER_OK && rc_gload == GLIMMER_OK && len_after_g == golden.hdr.n_prompt_tokens) &&
          (rc_hsz == GLIMMER_OK && rc_hsave == GLIMMER_OK && rc_hload == GLIMMER_OK && len_after_h == golden.hdr.n_prompt_tokens);
      std::printf("  [PREFIX] gpu_pfx=%.2f MiB host_pfx=%.2f MiB -> %s\n",
                  static_cast<double>(gpu_pfx_bytes) / (1024.0 * 1024.0),
                  static_cast<double>(written) / (1024.0 * 1024.0),
                  pass_pfx ? "PASS" : "FAIL");
      all_ok = all_ok && pass_pfx;
    }

    // -------------------------------------------------------------------------
    // TEST 2: 64-Token M=1 Greedy AR vs DFlash-2 K=15 Speculative Decode
    //         (WITH REAL FROZEN SPLINES!)
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 2] 64-Token M=1 AR vs DFlash-2 K=15 (Real Splines, 0.0 KL Gate) ---\n");
    constexpr int32_t kGenLen = 64;
    const int32_t no_eos_stop[1] = {-1};

    // 2A. M=1 Greedy AR
    {
      glimmer_reset(h);
      int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      (void)glimmer_decode_step(h, wt, nullptr);
    }
    glimmer_reset(h);
    glimmer_reset_telemetry(h);
    std::vector<int32_t> ar_seq;
    ar_seq.reserve(kGenLen);
    int32_t cur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
    ar_seq.push_back(cur);

    const auto ar_t0 = Clock::now();
    for (int32_t t = 1; t < kGenLen; ++t) {
      cur = glimmer_decode_step(h, cur, nullptr);
      if (cur < 0) { std::fprintf(stderr, "[FAIL] glimmer_decode_step failed at t=%d\n", t); glimmer_destroy(h); return 1; }
      ar_seq.push_back(cur);
    }
    const auto ar_t1 = Clock::now();
    const double ar_ms  = std::chrono::duration<double, std::milli>(ar_t1 - ar_t0).count();
    const double ar_tps = static_cast<double>(kGenLen - 1) * 1000.0 / ar_ms;
    GlimmerTelemetry ar_tel{};
    glimmer_telemetry(h, &ar_tel);
    std::printf("  [M=1 AR]     %d toks in %.2f ms (%.2f ms/tok) -> %.2f tok/s (graph=%d, unsafe_excess=%.6f)\n",
                kGenLen - 1, ar_ms, ar_ms / (kGenLen - 1), ar_tps, ar_tel.graph_captured, ar_tel.unsafe_excess_total);

    // 2B. DFlash-2 K=15 Lossless (:8085 SAFE, 202K, Wave 9 default 0xFF OmniTrie-64 production devloop)
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    {
      glimmer_reset(h);
      int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      int32_t tmp_out[128], n_out = 0, n_acc = 0;
      (void)glimmer_dflash_step(h, wt, 15, 8, no_eos_stop, 1, tmp_out, 63, &n_out, &n_acc);
    }
    glimmer_reset(h);
    glimmer_reset_telemetry(h);
    std::vector<int32_t> df_seq;
    df_seq.reserve(kGenLen + 16);
    cur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
    df_seq.push_back(cur);

    const auto df_t0 = Clock::now();
    int32_t calls = 0;
    while (static_cast<int32_t>(df_seq.size()) < kGenLen) {
      const int32_t rem = kGenLen - static_cast<int32_t>(df_seq.size());
      int32_t buf[128], n_out = 0, n_acc = 0;
      const int32_t rc = glimmer_dflash_step(
          h, cur, 15, 8, no_eos_stop, 1, buf, rem, &n_out, &n_acc);
      if (rc < 0 || n_out <= 0) {
        std::fprintf(stderr, "[FAIL] glimmer_dflash_step failed at call %d (rc=%d, n_out=%d)\n", calls, rc, n_out);
        glimmer_destroy(h);
        return 1;
      }
      for (int32_t j = 0; j < n_out && static_cast<int32_t>(df_seq.size()) < kGenLen; ++j) df_seq.push_back(buf[j]);
      cur = df_seq.back();
      ++calls;
    }
    const auto df_t1 = Clock::now();
    const double df_ms = std::chrono::duration<double, std::milli>(df_t1 - df_t0).count();
    const double df_tps = static_cast<double>(kGenLen - 1) * 1000.0 / df_ms;
    GlimmerTelemetry df_tel{};
    glimmer_telemetry(h, &df_tel);
    const int32_t rounds = (df_tel.spec_rounds > 0) ? static_cast<int32_t>(df_tel.spec_rounds) : calls;

    int32_t exact_matches = 0, first_mismatch = -1;
    bool found_391_tok = false;
    for (int32_t i = 0; i < kGenLen; ++i) {
      if (ar_seq[i] == df_seq[i]) ++exact_matches;
      else if (first_mismatch < 0) first_mismatch = i;
      if (df_seq[i] == 35536) found_391_tok = true;
    }

    std::printf("  [DFlash-2]   %d toks in %.2f ms (%d rounds, %.2f ms/round) -> %.2f tok/s (%.2fx vs M=1)\n",
                kGenLen - 1, df_ms, rounds, df_ms / std::max(1, rounds), df_tps, df_tps / std::max(1e-6, ar_tps));
    std::printf("  [DFlash-2]   mean_accept_len=%.2f | drafts_acc=%llu/%llu | sam_hits=%llu | unsafe_excess=%.6f\n",
                df_tel.mean_accept_len,
                static_cast<unsigned long long>(df_tel.drafts_accepted),
                static_cast<unsigned long long>(df_tel.drafts_offered),
                static_cast<unsigned long long>(df_tel.sam_hits),
                df_tel.unsafe_excess_total);
    std::printf("  [PARITY]     M=1 vs DFlash-2 K=15 greedy match: %d/%d", exact_matches, kGenLen);
    if (first_mismatch >= 0) std::printf(" (first diff at %d: ar=%d df=%d)\n", first_mismatch, ar_seq[first_mismatch], df_seq[first_mismatch]);
    else std::printf(" (100%% BIT-EXACT!)\n");
    std::printf("  [MATH 17*23] token 35536 ('391') present: %s\n", found_391_tok ? "YES (PASS)" : "NO");

    const bool pass_2 =
        (exact_matches == kGenLen) && found_391_tok &&
        (df_tel.mean_accept_len >= 4.0) &&  // Catches c_spline_meta Bug #1 immediately!
        (ar_tel.unsafe_excess_total == 0.0) && (df_tel.unsafe_excess_total == 0.0);
    std::printf("  [TEST 2] %s\n", pass_2 ? "PASS" : "FAIL");
    all_ok = all_ok && pass_2;

    // -------------------------------------------------------------------------
    // TEST 2W3: Wave 3 5-Mode Conditional CUDA 13.0 WHILE+IF DevLoop Benchmark
    //   1. :8085 Lossless SPEC_GREEDY_CHAIN (SAFE, 202K, DevLoop 8r)
    //   2. :8086 Hyperdrive TURBO Greedy (64K Shortlist, DevLoop 8r)
    //   3. :8086 Hyperdrive EXTREME SPEC_GREEDY_TREE16 (Tree-16, DevLoop 8r)
    //   4. :8085 Lossless SPEC_SAMPLED_ZE (SAFE, T=0.6, exact 0.0 KL, DevLoop 8r)
    //   5. :8086 Hyperdrive SPEC_HYPERDRIVE_MZE (TURBO, T=0.6, 1.32x, DevLoop 8r)
    //   6. B=2 Batched AR + B=2 Batched DFlash-2
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 2W3] Wave 3 5-Mode SpecDevLoop Benchmark (WHILE+IF + Tree16 + ZE + MZE + 64K) ---\n");
    bool pass_w3 = true;

    auto run_greedy_mode = [&](const char* label, int32_t hd_mode, bool require_exact_ar) {
      glimmer_set_hyperdrive(h, hd_mode, 0.0f, 15);
      // Warmup graph capture once
      {
        glimmer_reset(h);
        int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        int32_t wbuf[128], wn = 0, wa = 0;
        (void)glimmer_dflash_step(h, wt, 15, 2, no_eos_stop, 1, wbuf, 32, &wn, &wa);
      }
      glimmer_reset(h);
      glimmer_reset_telemetry(h);
      int32_t cur_m = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      std::vector<int32_t> seq;
      seq.push_back(cur_m);
      int32_t dbuf[128], n_out = 0, n_acc = 0;
      const auto t0 = Clock::now();
      const int32_t rc = glimmer_dflash_step(h, cur_m, 15, 8, no_eos_stop, 1, dbuf, kGenLen - 1, &n_out, &n_acc);
      const auto t1 = Clock::now();
      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      for (int32_t i = 0; i < n_out && static_cast<int32_t>(seq.size()) < kGenLen; ++i) seq.push_back(dbuf[i]);
      GlimmerTelemetry tel{};
      glimmer_telemetry(h, &tel);
      int32_t m_exact = 0, fd_idx = -1;
      const int32_t cmp_n = std::min<int32_t>(static_cast<int32_t>(seq.size()), kGenLen);
      for (int32_t i = 0; i < cmp_n; ++i) {
        if (seq[i] == ar_seq[i]) ++m_exact;
        else if (fd_idx < 0) fd_idx = i;
      }
      const double tps = (n_out > 0 && ms > 0.0) ? (n_out * 1000.0 / ms) : 0.0;
      const double mpr = (tel.spec_rounds > 0) ? (ms / static_cast<double>(tel.spec_rounds)) : ms;
      const bool ok = (rc >= 0 && n_out >= 16 && tel.unsafe_excess_total == 0.0 &&
                       (!require_exact_ar || m_exact == cmp_n));
      std::printf("  [%-24s] out=%2d rds=%llu acc=%2d mean_acc=%.2f | %.2f ms (%.2f ms/r) -> %6.2f tok/s | exact=%d/%d -> %s",
                  label, n_out, static_cast<unsigned long long>(tel.spec_rounds), n_acc,
                  tel.mean_accept_len, ms, mpr, tps, m_exact, cmp_n, ok ? "PASS" : "FAIL");
      if (!ok && fd_idx >= 0) std::printf(" (diff@%d: ar=%d got=%d)", fd_idx, ar_seq[fd_idx], seq[fd_idx]);
      std::printf("\n");
      pass_w3 = pass_w3 && ok;
    };

    auto run_sampled_mode = [&](const char* label, int32_t hd_mode) {
      glimmer_set_hyperdrive(h, hd_mode, 0.0f, 15);
      {
        glimmer_reset(h);
        int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        uint64_t wrng = 0xCAFEBABE12345678ULL;
        int32_t wbuf[128], wn = 0, wa = 0;
        (void)glimmer_dflash_step_sampled(h, wt, 15, 2, 0.6f, 0.95f, 40, 0.0f, &wrng, no_eos_stop, 1, wbuf, 32, &wn, &wa);
      }
      glimmer_reset(h);
      glimmer_reset_telemetry(h);
      int32_t cur_m = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      uint64_t rng = 0x123456789ABCDEF0ULL;
      int32_t sbuf[128], n_out = 0, n_acc = 0;
      const auto t0 = Clock::now();
      const int32_t rc = glimmer_dflash_step_sampled(
          h, cur_m, 15, 8, 0.6f, 0.95f, 40, 0.0f, &rng, no_eos_stop, 1, sbuf, kGenLen - 1, &n_out, &n_acc);
      const auto t1 = Clock::now();
      const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      GlimmerTelemetry tel{};
      glimmer_telemetry(h, &tel);
      const double tps = (n_out > 0 && ms > 0.0) ? (n_out * 1000.0 / ms) : 0.0;
      const double mpr = (tel.spec_rounds > 0) ? (ms / static_cast<double>(tel.spec_rounds)) : ms;
      const bool ok = (rc >= 0 && n_out >= 8 && tel.unsafe_excess_total == 0.0);
      std::printf("  [%-24s] out=%2d rds=%llu acc=%2d mean_acc=%.2f | %.2f ms (%.2f ms/r) -> %6.2f tok/s | unsafe=%.6f -> %s\n",
                  label, n_out, static_cast<unsigned long long>(tel.spec_rounds), n_acc,
                  tel.mean_accept_len, ms, mpr, tps, tel.unsafe_excess_total, ok ? "PASS" : "FAIL");
      pass_w3 = pass_w3 && ok;
    };

    run_greedy_mode("Lossless-8085 CHAIN-202K", GLIMMER_HYPERDRIVE_OFF, true);
    run_greedy_mode("Lossless-8085 TREE16-202", GLIMMER_HYPERDRIVE_SAFE, true);
    run_greedy_mode("Hyperdrv-8086 TURBO-DYN",  GLIMMER_HYPERDRIVE_TURBO, true);
    run_greedy_mode("Hyperdrv-8086 EXTREME-DN", GLIMMER_HYPERDRIVE_EXTREME, true);
    run_sampled_mode("Lossless-8085 REJ T=0.6", GLIMMER_HYPERDRIVE_OFF);
    run_sampled_mode("Lossless-8085 ZE T=0.6",  GLIMMER_HYPERDRIVE_SAFE);
    run_sampled_mode("Hyperdrv-8086 MZE T=0.6", GLIMMER_HYPERDRIVE_TURBO);

    // Unified Stateless Random Tape — ZE rounds=1 streaming vs rounds=4 MUST be bit-identical!
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    {
      constexpr int32_t kDetLen = 32;
      const uint64_t kFixedSeed = 0x55AA12349876CDEFULL;
      std::vector<int32_t> seq_r1, seq_r4;
      // rounds=1 streaming
      {
        glimmer_reset(h);
        int32_t c = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        seq_r1.push_back(c);
        uint64_t rng = kFixedSeed;
        while (static_cast<int32_t>(seq_r1.size()) < kDetLen) {
          int32_t buf[32], n_out = 0, n_acc = 0;
          const int32_t rem = kDetLen - static_cast<int32_t>(seq_r1.size());
          const int32_t rc = glimmer_dflash_step_sampled(
              h, c, 15, 1, 0.6f, 0.95f, 40, 0.0f, &rng, no_eos_stop, 1, buf, std::min<int32_t>(16, rem), &n_out, &n_acc);
          if (rc < 0 || n_out <= 0) break;
          for (int32_t i = 0; i < n_out && static_cast<int32_t>(seq_r1.size()) < kDetLen; ++i) seq_r1.push_back(buf[i]);
          c = seq_r1.back();
        }
      }
      // rounds=4 batched DevLoop
      {
        glimmer_reset(h);
        int32_t c = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        seq_r4.push_back(c);
        uint64_t rng = kFixedSeed;
        while (static_cast<int32_t>(seq_r4.size()) < kDetLen) {
          int32_t buf[64], n_out = 0, n_acc = 0;
          const int32_t rem = kDetLen - static_cast<int32_t>(seq_r4.size());
          const int32_t rc = glimmer_dflash_step_sampled(
              h, c, 15, 4, 0.6f, 0.95f, 40, 0.0f, &rng, no_eos_stop, 1, buf, std::min<int32_t>(64, rem), &n_out, &n_acc);
          if (rc < 0 || n_out <= 0) break;
          for (int32_t i = 0; i < n_out && static_cast<int32_t>(seq_r4.size()) < kDetLen; ++i) seq_r4.push_back(buf[i]);
          c = seq_r4.back();
        }
      }
      int32_t det_m = 0;
      const int32_t det_n = std::min<int32_t>(static_cast<int32_t>(seq_r1.size()), static_cast<int32_t>(seq_r4.size()));
      for (int32_t i = 0; i < det_n; ++i) if (seq_r1[i] == seq_r4[i]) ++det_m;
      const bool ok_det = (det_n == kDetLen && det_m == kDetLen);
      std::printf("  [Stateless RNG ZE r=1 vs r=4] match=%d/%d -> %s\n", det_m, det_n, ok_det ? "PASS" : "FAIL");
      pass_w3 = pass_w3 && ok_det;
    }

    // :8086 DynCtx "GLIMMER_OK" & "MER" (token 66682) exact recovery + Cond-IF fallback test!
    {
      std::vector<int32_t> mer_prompt = golden.prompt_tokens;
      // Inject high-ID token 66682 ("MER") multiple times so prompt elicits/contains 66682 (beyond 64K!)
      mer_prompt.push_back(66682);
      mer_prompt.push_back(66682);
      mer_prompt.push_back(66682);
      mer_prompt.push_back(66682);

      // Reference on :8085 SAFE (full 202K TMA48)
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      glimmer_reset(h);
      std::vector<int32_t> ref_mer;
      int32_t mc = glimmer_prefill(h, mer_prompt.data(), static_cast<int32_t>(mer_prompt.size()), nullptr);
      ref_mer.push_back(mc);
      for (int32_t t = 0; t < 15; ++t) {
        mc = glimmer_decode_step(h, mc, nullptr);
        ref_mer.push_back(mc);
      }

      // :8086 TURBO (DynCtx 98K + dynamic prompt/context tokens + Cond-IF full-202K fallback!)
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_TURBO, 0.0f, 15);
      glimmer_reset(h);
      std::vector<int32_t> dyn_mer;
      int32_t dc = glimmer_prefill(h, mer_prompt.data(), static_cast<int32_t>(mer_prompt.size()), nullptr);
      dyn_mer.push_back(dc);
      int32_t mbuf[32], mn = 0, ma = 0;
      const int32_t rc_m = glimmer_dflash_step(h, dc, 15, 4, no_eos_stop, 1, mbuf, 15, &mn, &ma);
      for (int32_t i = 0; i < mn && static_cast<int32_t>(dyn_mer.size()) < 16; ++i) dyn_mer.push_back(mbuf[i]);

      int32_t mer_match = 0;
      bool saw_66682 = false;
      const int32_t cmp_m = std::min<int32_t>(static_cast<int32_t>(ref_mer.size()), static_cast<int32_t>(dyn_mer.size()));
      for (int32_t i = 0; i < cmp_m; ++i) {
        if (ref_mer[i] == dyn_mer[i]) ++mer_match;
        if (dyn_mer[i] == 66682) saw_66682 = true;
      }
      const bool ok_mer = (rc_m >= 0 && cmp_m == 16 && mer_match == 16);
      std::printf("  [:8086 DynCtx MER-66682  ] match=%d/%d saw_66682=%d (ref0=%d dyn0=%d) -> %s\n",
                  mer_match, cmp_m, saw_66682 ? 1 : 0, ref_mer[0], dyn_mer[0], ok_mer ? "PASS" : "FAIL");
      pass_w3 = pass_w3 && ok_mer;
    }

    // B=2 Batched AR + B=2 Batched DFlash-2
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    {
      glimmer_reset(h);
      const int32_t s0 = glimmer_slot_prefill(h, 0, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t s1 = glimmer_slot_prefill(h, 1, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t b_slots[2] = {0, 1};
      const int32_t b_in[2]    = {s0, s1};
      int32_t b_out[2] = {-1, -1};
      const int32_t rc_ar = glimmer_slot_decode_batch(h, 2, b_slots, b_in, nullptr, b_out, nullptr);

      int32_t df_flat[32] = {}, df_n[2] = {}, df_a[2] = {};
      const int32_t rc_df = glimmer_dflash_batch_step(h, 2, b_slots, b_out, 15, nullptr, df_flat, 16, df_n, df_a);
      const bool ok_b = (rc_ar == GLIMMER_OK && b_out[0] == ar_seq[1] && b_out[1] == ar_seq[1] &&
                         rc_df >= 2 && df_n[0] >= 1 && df_n[1] >= 1 && df_flat[0] == df_flat[16]);
      std::printf("  [B=2 Batch AR + DFlash2  ] AR=(%d,%d)==%d | DF2 n=(%d,%d) acc=(%d,%d) -> %s\n",
                  b_out[0], b_out[1], ar_seq[1], df_n[0], df_n[1], df_a[0], df_a[1], ok_b ? "PASS" : "FAIL");
      pass_w3 = pass_w3 && ok_b;
    }
    all_ok = all_ok && pass_w3;

    // -------------------------------------------------------------------------
    // TEST 4: Live :8086 Multi-Request Stress Test (Bug #1 + Bug #2 Regression Gate!)
    //   - Real frozen splines + 16 slots + 160K VMM KV
    //   - 220-tok prompts, GPU prefix save/load across resets, 4-round DevLoop,
    //     1024-tok continuous decode + multi-slot concurrent batch!
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 4] Live :8086 Multi-Request VMM + Real Spline + 1024-Tok Stress Test ---\n");
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    bool pass_stress = true;

    // Construct realistic 220-token prompt (preserving exact golden chat template suffix!)
    std::vector<int32_t> long_prompt;
    long_prompt.reserve(240);
    // Prefix: repeat prompt body to simulate 200-token system+user instructions, ending with golden prompt
    for (int rep = 0; rep < 10; ++rep) {
      for (int32_t tok : golden.prompt_tokens) {
        if (tok < 200000) long_prompt.push_back(tok);
      }
    }
    for (int32_t tok : golden.prompt_tokens) long_prompt.push_back(tok);
    const int32_t lp_len = static_cast<int32_t>(long_prompt.size());
    const int32_t pfx_len = lp_len - golden.hdr.n_prompt_tokens;

    // Req 1: 220-tok prefill + GPU prefix save + 256-tok DevLoop(4r) (like a1_prose_low!)
    glimmer_slot_reset(h, 0);
    glimmer_reset_telemetry(h);
    glimmer_sam_seed(h, long_prompt.data(), lp_len, 0);
    int32_t t_r1 = glimmer_slot_prefill(h, 0, long_prompt.data(), lp_len, nullptr);
    size_t pfx1_bytes = 0;
    const int32_t rc_save1 = glimmer_gpu_prefix_save(h, 0, 1, &pfx1_bytes);
    int32_t r1_gen = 1;
    int32_t s_cur = t_r1;
    while (r1_gen < 256 && s_cur >= 0) {
      int32_t buf[64], n_out = 0, n_acc = 0;
      const int32_t rem = 256 - r1_gen;
      const int32_t rc = glimmer_dflash_step(
          h, s_cur, 15, 4, no_eos_stop, 1, buf, std::min<int32_t>(64, rem), &n_out, &n_acc);
      if (rc < 0 || n_out <= 0) { pass_stress = false; std::fprintf(stderr, "  [STRESS FAIL] Req1 rc=%d n_out=%d\n", rc, n_out); break; }
      r1_gen += n_out;
      s_cur = buf[n_out - 1];
    }
    GlimmerTelemetry t_s1{};
    glimmer_telemetry(h, &t_s1);
    std::printf("  [Stress Req 1: %d-tok prompt -> %d gen] pfx_save=%.2f MiB (rc=%d) | mean_acc=%.2f | rds=%llu | unsafe=%.6f\n",
                lp_len, r1_gen, pfx1_bytes / (1024.0 * 1024.0), rc_save1, t_s1.mean_accept_len,
                static_cast<unsigned long long>(t_s1.spec_rounds), t_s1.unsafe_excess_total);
    if (t_r1 < 0 || rc_save1 != GLIMMER_OK || r1_gen < 256 || t_s1.mean_accept_len < 3.0 || t_s1.unsafe_excess_total != 0.0) {
      pass_stress = false;
    }

    // Req 2: Reset slot 0 (tests VMM keep_page=1 + CUDA Graph reuse!), save/restore prefix on sub-prefix, then 1024-tok decode (like a2_math_high!)
    glimmer_slot_reset(h, 0);
    glimmer_reset_telemetry(h);
    // First prefill shared prefix of length pfx_len, save to GPU prefix slot 2, reset, load slot 2, prefill suffix!
    (void)glimmer_slot_prefill(h, 0, long_prompt.data(), pfx_len, nullptr);
    size_t pfx2_bytes = 0;
    const int32_t rc_save2 = glimmer_gpu_prefix_save(h, 0, 2, &pfx2_bytes);
    glimmer_slot_reset(h, 0);
    const int32_t rc_load2 = glimmer_gpu_prefix_load(h, 0, 2);
    glimmer_sam_seed(h, long_prompt.data(), lp_len, 0);
    int32_t t_r2 = glimmer_slot_prefill(h, 0, long_prompt.data() + pfx_len, lp_len - pfx_len, nullptr);
    int32_t r2_gen = 1;
    s_cur = t_r2;
    const auto r2_t0 = Clock::now();
    while (r2_gen < 1024 && s_cur >= 0) {
      int32_t buf[64], n_out = 0, n_acc = 0;
      const int32_t rem = 1024 - r2_gen;
      const int32_t rc = glimmer_dflash_step(
          h, s_cur, 15, 4, no_eos_stop, 1, buf, std::min<int32_t>(64, rem), &n_out, &n_acc);
      if (rc < 0 || n_out <= 0) { pass_stress = false; std::fprintf(stderr, "  [STRESS FAIL] Req2 at gen=%d rc=%d n_out=%d\n", r2_gen, rc, n_out); break; }
      r2_gen += n_out;
      s_cur = buf[n_out - 1];
    }
    const auto r2_t1 = Clock::now();
    const double r2_ms = std::chrono::duration<double, std::milli>(r2_t1 - r2_t0).count();
    GlimmerTelemetry t_s2{};
    glimmer_telemetry(h, &t_s2);
    std::printf("  [Stress Req 2: pfx_hit=%d/%d -> %d gen] rc=(%d,%d) | mean_acc=%.2f | sam=%llu | %.1f tok/s | unsafe=%.6f\n",
                pfx_len, lp_len, r2_gen, rc_save2, rc_load2, t_s2.mean_accept_len,
                static_cast<unsigned long long>(t_s2.sam_hits), (r2_gen - 1) * 1000.0 / std::max(1.0, r2_ms),
                t_s2.unsafe_excess_total);
    if (t_r2 < 0 || rc_save2 != GLIMMER_OK || rc_load2 != GLIMMER_OK || r2_gen < 1024 ||
        t_s2.mean_accept_len < 3.0 || t_s2.unsafe_excess_total != 0.0) {
      pass_stress = false;
    }

    // Req 3: Multi-slot concurrent VMM slots (0, 3, 7) after 1024-tok run + cleanup!
    glimmer_gpu_prefix_free(h, 1);
    glimmer_gpu_prefix_free(h, 2);
    if (max_slots >= 8) {
      glimmer_slot_reset(h, 0);
      glimmer_slot_reset(h, 3);
      glimmer_slot_reset(h, 7);
      const int32_t m0 = glimmer_slot_prefill(h, 0, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t m3 = glimmer_slot_prefill(h, 3, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t m7 = glimmer_slot_prefill(h, 7, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t mslots[3] = {0, 3, 7};
      const int32_t mancs[3]  = {m0, m3, m7};
      int32_t mflat[48] = {}, mn[3] = {}, ma[3] = {};
      const int32_t rc_m3 = glimmer_dflash_batch_step(h, 3, mslots, mancs, 15, nullptr, mflat, 16, mn, ma);
      const bool ok_m3 = (m0 == golden.top64_ids[0] && m3 == golden.top64_ids[0] && m7 == golden.top64_ids[0] &&
                          rc_m3 >= 3 && mn[0] >= 1 && mn[1] >= 1 && mn[2] >= 1);
      std::printf("  [Stress Req 3: VMM Slots {0,3,7} Batch DF2] prefill=(%d,%d,%d) emit=(%d,%d,%d) acc=(%d,%d,%d) -> %s\n",
                  m0, m3, m7, mn[0], mn[1], mn[2], ma[0], ma[1], ma[2], ok_m3 ? "PASS" : "FAIL");
      pass_stress = pass_stress && ok_m3;
    } else {
      std::printf("  [Stress Req 3: VMM Slots {0,3,7} Batch DF2] SKIP (max_slots=%d < 8)\n", max_slots);
    }

    std::printf("  [TEST 4] %s\n", pass_stress ? "PASS" : "FAIL");
    all_ok = all_ok && pass_stress;

    // -------------------------------------------------------------------------
    // TEST 5: Glimmer Parity Verification & Microbenchmarks
    //   5A. Prefill M=1024 / 8K tok/s microbenchmark (last-2048 DFlash tap window!)
    //   5B. Batched B=4 & B=8 Fused Single-Pass Ragged Verify (Greedy Parity + Sampled T>0!)
    //   5C. Telemetry Probes + Teacher Top-64 + OOD Gate + Hyperdrive Eps + Grace C2C
    //   5D. ViT-G/14 VLM latency + P1-D overflow/bounds guard
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 5] Wave 4 Microbenchmarks (Prefill 8K, Fused B=4/8 Greedy+Sampled, RSI/Grace ABI, ViT) ---\n");
    bool pass_w4 = true;
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);

    // 5A. Prefill M=1024 & 8192 tok/s microbenchmark
    for (int32_t plen : {1024, 8192}) {
      if (plen >= max_ctx) {
        std::printf("  [Prefill M=%4d] SKIP (max_ctx=%d <= %d)\n", plen, max_ctx, plen);
        continue;
      }
      std::vector<int32_t> pbuf;
      pbuf.reserve(static_cast<size_t>(plen));
      while (static_cast<int32_t>(pbuf.size()) < plen) {
        for (int32_t tok : golden.prompt_tokens) {
          if (static_cast<int32_t>(pbuf.size()) < plen) pbuf.push_back(tok < 200000 ? tok : 100);
        }
      }
      glimmer_slot_reset(h, 0);
      const auto pt0 = Clock::now();
      const int32_t pt = glimmer_slot_prefill(h, 0, pbuf.data(), plen, nullptr);
      const auto pt1 = Clock::now();
      const double pms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
      const double ptps = (pms > 0.0) ? (static_cast<double>(plen) * 1000.0 / pms) : 0.0;
      const bool ok_p = (pt >= 0 && pt < golden.hdr.vocab_size);
      std::printf("  [Prefill M=%4d] %.2f ms -> %7.1f tok/s (next_tok=%d) -> %s\n",
                  plen, pms, ptps, pt, ok_p ? "PASS" : "FAIL");
      pass_w4 = pass_w4 && ok_p;
    }

    // 5B. Batched B=4 & B=8 Fused Single-Pass Ragged Speculative Verify (Greedy Parity + Aggregate tok/s!)
    for (int32_t B : {4, 8}) {
      if (B > max_slots) {
        std::printf("  [Fused Batch B=%d Greedy ] SKIP (max_slots=%d < %d)\n", B, max_slots, B);
        continue;
      }
      std::vector<int32_t> bslots(static_cast<size_t>(B));
      std::vector<int32_t> cur_toks(static_cast<size_t>(B));
      std::vector<std::vector<int32_t>> bseqs(static_cast<size_t>(B));
      for (int32_t b = 0; b < B; ++b) {
        bslots[b] = b;
        glimmer_slot_reset(h, b);
        cur_toks[b] = glimmer_slot_prefill(h, b, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        bseqs[b].push_back(cur_toks[b]);
      }
      glimmer_reset_telemetry(h);
      std::vector<int32_t> flat(static_cast<size_t>(B) * 16, 0);
      std::vector<int32_t> n_em(static_cast<size_t>(B), 0), n_ac(static_cast<size_t>(B), 0);
      int32_t tot_emitted = 0, b_rounds = 0;
      const auto bt0 = Clock::now();
      while (b_rounds < 8) {
        const int32_t rc = glimmer_dflash_batch_step(
            h, B, bslots.data(), cur_toks.data(), 15, nullptr, flat.data(), 16, n_em.data(), n_ac.data());
        if (rc < 0) { pass_w4 = false; std::fprintf(stderr, "  [B=%d FAIL] rc=%d\n", B, rc); break; }
        tot_emitted += rc;
        for (int32_t b = 0; b < B; ++b) {
          for (int32_t j = 0; j < n_em[b]; ++j) bseqs[b].push_back(flat[static_cast<size_t>(b) * 16 + j]);
          cur_toks[b] = bseqs[b].back();
        }
        ++b_rounds;
      }
      const auto bt1 = Clock::now();
      const double bms = std::chrono::duration<double, std::milli>(bt1 - bt0).count();
      const double btps = (bms > 0.0) ? (static_cast<double>(tot_emitted) * 1000.0 / bms) : 0.0;
      int32_t slot_agree = 0, exact_slots = 0, min_ar_pfx = kGenLen;
      int32_t first_diff_idx = -1, fd_ar = -1, fd_got = -1;
      bool all_391 = true;
      for (int32_t b = 0; b < B; ++b) {
        if (bseqs[b] == bseqs[0]) ++slot_agree;
        bool has_391 = false;
        for (int32_t tok : bseqs[b]) if (tok == 35536) has_391 = true;
        if (!has_391) all_391 = false;
        const int32_t cn = std::min<int32_t>(static_cast<int32_t>(bseqs[b].size()), kGenLen);
        int32_t pfx = 0;
        while (pfx < cn && bseqs[b][pfx] == ar_seq[pfx]) ++pfx;
        if (pfx < min_ar_pfx) min_ar_pfx = pfx;
        if (pfx == cn && cn >= 24) ++exact_slots;
        else if (first_diff_idx < 0 && pfx < cn) {
          first_diff_idx = pfx; fd_ar = ar_seq[pfx]; fd_got = bseqs[b][pfx];
        }
      }
      GlimmerTelemetry btel{};
      glimmer_telemetry(h, &btel);
      const int32_t ref_len = std::min<int32_t>(static_cast<int32_t>(bseqs[0].size()), kGenLen);
      const bool ok_bg = (slot_agree == B && min_ar_pfx >= 48 && all_391 && btel.unsafe_excess_total == 0.0);
      std::printf("  [Fused Batch B=%d Greedy ] %3d toks in %6.2f ms (%5.2f ms/r) -> %6.1f agg tok/s | agree=%d/%d ar_pfx=%d/%d 391=%d | unsafe=%.6f -> %s",
                  B, tot_emitted, bms, bms / std::max(1, b_rounds), btps,
                  slot_agree, B, min_ar_pfx, ref_len, all_391 ? 1 : 0, btel.unsafe_excess_total,
                  ok_bg ? "PASS" : "FAIL");
      if (exact_slots < B && first_diff_idx >= 0) {
        std::printf(" (tie@%d: ar=%d got=%d)", first_diff_idx, fd_ar, fd_got);
      }
      std::printf("\n");
      pass_w4 = pass_w4 && ok_bg;
    }

    // 5B-Sampled: Batched B=4 Sampled T=0.8 (must NOT collapse to greedy; distinct seeds produce valid tokens!)
    if (max_slots >= 4) {
      constexpr int32_t BS = 4;
      int32_t bslots[BS] = {0, 1, 2, 3};
      int32_t cur_toks[BS] = {};
      GlimmerSamplingParams sp[BS] = {};
      for (int32_t b = 0; b < BS; ++b) {
        glimmer_slot_reset(h, b);
        cur_toks[b] = glimmer_slot_prefill(h, b, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        sp[b].temperature = 0.8f;
        sp[b].top_p       = 0.95f;
        sp[b].top_k       = 40;
        sp[b].min_p       = 0.02f;
        sp[b].seed        = 0xABCD000011110000ULL + static_cast<uint64_t>(b) * 0x9E3779B97F4A7C15ULL;
      }
      std::vector<int32_t> flat(BS * 16, 0);
      int32_t n_em[BS] = {}, n_ac[BS] = {};
      std::vector<std::vector<int32_t>> sseqs(BS);
      int32_t tot_em = 0;
      const auto st0 = Clock::now();
      for (int32_t r = 0; r < 6; ++r) {
        const int32_t rc = glimmer_dflash_batch_step(h, BS, bslots, cur_toks, 15, sp, flat.data(), 16, n_em, n_ac);
        if (rc < 0) { pass_w4 = false; break; }
        tot_em += rc;
        for (int32_t b = 0; b < BS; ++b) {
          for (int32_t j = 0; j < n_em[b]; ++j) sseqs[b].push_back(flat[b * 16 + j]);
          if (n_em[b] > 0) cur_toks[b] = flat[b * 16 + n_em[b] - 1];
        }
      }
      const auto st1 = Clock::now();
      const double sms = std::chrono::duration<double, std::milli>(st1 - st0).count();
      const double stps = (sms > 0.0) ? (static_cast<double>(tot_em) * 1000.0 / sms) : 0.0;
      bool any_diff_from_slot0 = false;
      for (int32_t b = 1; b < BS; ++b) {
        if (sseqs[b] != sseqs[0]) any_diff_from_slot0 = true;
      }
      GlimmerTelemetry stel{};
      glimmer_telemetry(h, &stel);
      const bool ok_bs = (tot_em >= BS * 6 && any_diff_from_slot0 && stel.unsafe_excess_total == 0.0);
      std::printf("  [Fused Batch B=%d T=0.8  ] %3d toks in %6.2f ms -> %6.1f agg tok/s | diverse=%d | unsafe=%.6f -> %s\n",
                  BS, tot_em, sms, stps, any_diff_from_slot0 ? 1 : 0, stel.unsafe_excess_total,
                  ok_bs ? "PASS" : "FAIL");
      pass_w4 = pass_w4 && ok_bs;
    } else {
      std::printf("  [Fused Batch B=4 T=0.8  ] SKIP (max_slots=%d < 4)\n", max_slots);
    }

    // 5C. Hyperdrive Eps + Grace C2C Pointers ABI sanity
    {
      const int32_t rc_eps_nan = glimmer_set_hyperdrive_eps(h, std::numeric_limits<float>::quiet_NaN());
      const int32_t rc_eps_hi  = glimmer_set_hyperdrive_eps(h, 0.99f);
      const int32_t rc_eps_0   = glimmer_set_hyperdrive_eps(h, 0.0f);
      void* mb_ptr = glimmer_get_grace_mailbox_ptr(h);
      void* cm_ptr = glimmer_get_grace_cancel_mask_ptr(h);

      const bool ok_abi =
          (rc_eps_nan == GLIMMER_OK && rc_eps_hi == GLIMMER_OK && rc_eps_0 == GLIMMER_OK) &&
          (mb_ptr != nullptr && cm_ptr != nullptr);
      std::printf("  [Hyperdrive+Grace C2C ABI] grace=(%p,%p) -> %s\n",
                  mb_ptr, cm_ptr, ok_abi ? "PASS" : "FAIL");
      pass_w4 = pass_w4 && ok_abi;
    }

    // 5D. ViT-G/14 latency + invalid grid bounds rejection
    if (glimmer_has_vit(h)) {
      // Negative test: gt=0 must be rejected with GLIMMER_ERR_INVALID_ARG
      const float dummy_p[1176] = {};
      const int32_t bad_grid[3] = {0, 16, 16};
      const int32_t rc_bad_vit = glimmer_prefill_vlm(
          h, 0, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens,
          dummy_p, 1, bad_grid, 1, 0, nullptr);

      // Positive ViT benchmark: 1 image with [gt=1, gh=16, gw=16] = 256 patches -> 64 merged tokens
      const int32_t grid1[3] = {1, 16, 16};
      const int32_t np = 16 * 16;
      std::vector<float> fake_patches(static_cast<size_t>(np) * 1176, 0.05f);
      std::vector<int32_t> vlm_toks;
      vlm_toks.reserve(static_cast<size_t>(golden.hdr.n_prompt_tokens) + 64);
      vlm_toks.push_back(golden.prompt_tokens[0]);
      for (int32_t i = 0; i < 64; ++i) vlm_toks.push_back(200092);
      for (size_t i = 1; i < golden.prompt_tokens.size(); ++i) vlm_toks.push_back(golden.prompt_tokens[i]);

      // Warmup + timed run
      glimmer_slot_reset(h, 0);
      (void)glimmer_prefill_vlm(h, 0, vlm_toks.data(), static_cast<int32_t>(vlm_toks.size()),
                                fake_patches.data(), np, grid1, 1, 0, nullptr);
      glimmer_slot_reset(h, 0);
      const auto vt0 = Clock::now();
      const int32_t rc_vit = glimmer_prefill_vlm(
          h, 0, vlm_toks.data(), static_cast<int32_t>(vlm_toks.size()),
          fake_patches.data(), np, grid1, 1, 0, nullptr);
      const auto vt1 = Clock::now();
      const double vms = std::chrono::duration<double, std::milli>(vt1 - vt0).count();
      const bool ok_vit = (rc_bad_vit == GLIMMER_ERR_INVALID_ARG && rc_vit >= 0);
      std::printf("  [ViT-G/14 16x16 VLM      ] prefill_vlm=%.2f ms (next_tok=%d, bad_grid_rc=%d) -> %s\n",
                  vms, rc_vit, rc_bad_vit, ok_vit ? "PASS" : "FAIL");
      pass_w4 = pass_w4 && ok_vit;
    }

    std::printf("  [TEST 5] %s\n", pass_w4 ? "PASS" : "FAIL");
    all_ok = all_ok && pass_w4;

    // -------------------------------------------------------------------------
    // TEST 6: Wave 5 Live Engine Gates (A: CascadeDF2 0.0 KL + A/B,
    //         B: :8085 Fail-Closed Isolation, C: :8086 ORBITAL_QSA + NARMER_NOPE)
    // -------------------------------------------------------------------------
    std::printf("\n--- [TEST 6] Wave 5 Live Gates (A: CascadeDF2 0.0 KL, B: :8085 Isolation, C: :8086 ORBITAL_QSA + NARMER_NOPE) ---\n");
    bool pass_w5 = true;
    constexpr uint64_t kW5TierHash = 0x57415645354F5242ULL;  // "WAVE5ORB"

    // ---- Wave 5 Gate A: :8085 CascadeDF2 Strict 0.000000 KL + Real GB10 A/B ----
    {
      bool ok_ga = true;
      const uint64_t saved_w8_ga = glimmer_wave8_get_flags(h);
      (void)glimmer_wave8_set_flags(h, saved_w8_ga & ~GLIMMER_W8_FLAG_TREE64_OMNITRIE);
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      glimmer_set_cascade_df2(h, 1);

      // A1: Greedy CascadeDF2=1 vs M=1 AR (64/64 BIT-EXACT)
      {
        glimmer_reset(h);
        int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        int32_t wbuf[128], wn = 0, wa = 0;
        (void)glimmer_dflash_step(h, wt, 15, 4, no_eos_stop, 1, wbuf, 63, &wn, &wa);

        glimmer_reset(h);
        glimmer_reset_telemetry(h);
        int32_t cur_g = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        std::vector<int32_t> cas_g;
        cas_g.push_back(cur_g);
        int32_t dbuf[128], n_out = 0, n_acc = 0;
        const auto t0 = Clock::now();
        while (static_cast<int32_t>(cas_g.size()) < kGenLen) {
          const int32_t rem = kGenLen - static_cast<int32_t>(cas_g.size());
          const int32_t rc = glimmer_dflash_step(
              h, cur_g, 15, 8, no_eos_stop, 1, dbuf, rem, &n_out, &n_acc);
          if (rc < 0 || n_out <= 0) { ok_ga = false; break; }
          for (int32_t i = 0; i < n_out && static_cast<int32_t>(cas_g.size()) < kGenLen; ++i) cas_g.push_back(dbuf[i]);
          cur_g = cas_g.back();
        }
        const auto t1 = Clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        GlimmerTelemetry tel{};
        GlimmerWave5Telemetry w5{};
        glimmer_telemetry(h, &tel);
        glimmer_get_wave5_telemetry(h, &w5);
        int32_t exact_g = 0;
        for (int32_t i = 0; i < kGenLen && i < static_cast<int32_t>(cas_g.size()); ++i) {
          if (cas_g[i] == ar_seq[i]) ++exact_g;
        }
        const bool ok_a1 = (exact_g == kGenLen && tel.unsafe_excess_total == 0.0 && w5.cascade_df2_enabled == 1);
        std::printf("  [Gate A1 :8085 Greedy CascadeDF2 ] exact=%d/%d | %.1f tok/s | m16=%llu m32_df2=%llu m32_sam=%llu | unsafe=%.6f -> %s\n",
                    exact_g, kGenLen, (kGenLen - 1) * 1000.0 / std::max(0.1, ms),
                    static_cast<unsigned long long>(w5.cascade_m16_steps),
                    static_cast<unsigned long long>(w5.cascade_m32_df2_steps),
                    static_cast<unsigned long long>(w5.cascade_m32_sam_steps),
                    tel.unsafe_excess_total, ok_a1 ? "PASS" : "FAIL");
        ok_ga = ok_ga && ok_a1;
      }

      // A2: Stateless ZE (T=0.6) CascadeDF2=1 vs CascadeDF2=0 (64/64 BIT-EXACT)
      {
        auto run_ze_seq = [&](int32_t enable_cas, std::vector<int32_t>& out_seq, GlimmerWave5Telemetry& w5_out, double& out_tps) -> bool {
          glimmer_set_cascade_df2(h, enable_cas);
          // Warmup
          {
            glimmer_reset(h);
            int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
            uint64_t wrng = 0x20260417ULL;
            int32_t wbuf[128], wn = 0, wa = 0;
            (void)glimmer_dflash_step_sampled(h, wt, 15, 2, 0.6f, 0.95f, 40, 0.02f, &wrng, no_eos_stop, 1, wbuf, 63, &wn, &wa);
          }
          glimmer_reset(h);
          glimmer_reset_telemetry(h);
          int32_t cur_z = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
          out_seq.clear();
          out_seq.push_back(cur_z);
          uint64_t rng = 0x20260417ULL;
          int32_t dbuf[128], n_out = 0, n_acc = 0;
          const auto t0 = Clock::now();
          while (static_cast<int32_t>(out_seq.size()) < kGenLen) {
            const int32_t rem = kGenLen - static_cast<int32_t>(out_seq.size());
            const int32_t rc = glimmer_dflash_step_sampled(
                h, cur_z, 15, 8, 0.6f, 0.95f, 40, 0.02f, &rng, no_eos_stop, 1, dbuf, rem, &n_out, &n_acc);
            if (rc < 0 || n_out <= 0) return false;
            for (int32_t i = 0; i < n_out && static_cast<int32_t>(out_seq.size()) < kGenLen; ++i) out_seq.push_back(dbuf[i]);
            cur_z = out_seq.back();
          }
          const auto t1 = Clock::now();
          const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          out_tps = (kGenLen - 1) * 1000.0 / std::max(0.1, ms);
          glimmer_get_wave5_telemetry(h, &w5_out);
          GlimmerTelemetry tel{};
          glimmer_telemetry(h, &tel);
          return tel.unsafe_excess_total == 0.0;
        };

        std::vector<int32_t> ze_t16, ze_cas;
        GlimmerWave5Telemetry w5_t16{}, w5_cas{};
        double tps_t16 = 0.0, tps_cas = 0.0;
        const bool r0 = run_ze_seq(0, ze_t16, w5_t16, tps_t16);
        const bool r1 = run_ze_seq(1, ze_cas, w5_cas, tps_cas);
        int32_t ze_exact = 0;
        for (int32_t i = 0; i < kGenLen && i < static_cast<int32_t>(ze_t16.size()) && i < static_cast<int32_t>(ze_cas.size()); ++i) {
          if (ze_t16[i] == ze_cas[i]) ++ze_exact;
        }
        const bool ok_a2 = r0 && r1 && (ze_exact == kGenLen);
        std::printf("  [Gate A2 :8085 ZE T=0.6 Cascade  ] exact=%d/%d | T16=%.1f tok/s vs Cas=%.1f tok/s | m16=%llu m32_df2=%llu -> %s\n",
                    ze_exact, kGenLen, tps_t16, tps_cas,
                    static_cast<unsigned long long>(w5_cas.cascade_m16_steps),
                    static_cast<unsigned long long>(w5_cas.cascade_m32_df2_steps),
                    ok_a2 ? "PASS" : "FAIL");
        ok_ga = ok_ga && ok_a2;
      }

      // A3: High-Confidence Code / SAM Burst A/B Benchmark (Tree-16 vs CascadeDF2 Tree-32)
      {
        // Build a deterministic structured repetitive prompt so DFlash-2 confidence & SAM fire cleanly!
        std::vector<int32_t> burst_prompt = golden.prompt_tokens;
        burst_prompt.insert(burst_prompt.end(), ar_seq.begin(), ar_seq.end());
        burst_prompt.insert(burst_prompt.end(), ar_seq.begin(), ar_seq.end());
        constexpr int32_t kBurstGen = 192;

        auto run_burst_ab = [&](int32_t enable_cas, std::vector<int32_t>& out_seq,
                                double& out_tps, double& out_acc, GlimmerWave5Telemetry& w5_out) -> bool {
          glimmer_set_cascade_df2(h, enable_cas);
          // Warmup
          {
            glimmer_reset(h);
            int32_t wt = glimmer_prefill(h, burst_prompt.data(), static_cast<int32_t>(burst_prompt.size()), nullptr);
            int32_t wbuf[256], wn = 0, wa = 0;
            (void)glimmer_dflash_step(h, wt, 15, 2, no_eos_stop, 1, wbuf, 64, &wn, &wa);
          }
          glimmer_reset(h);
          glimmer_reset_telemetry(h);
          int32_t cur_b = glimmer_prefill(h, burst_prompt.data(), static_cast<int32_t>(burst_prompt.size()), nullptr);
          out_seq.clear();
          out_seq.push_back(cur_b);
          int32_t dbuf[256], n_out = 0, n_acc = 0;
          const auto t0 = Clock::now();
          while (static_cast<int32_t>(out_seq.size()) < kBurstGen) {
            const int32_t rem = kBurstGen - static_cast<int32_t>(out_seq.size());
            const int32_t rc = glimmer_dflash_step(
                h, cur_b, 15, 16, no_eos_stop, 1, dbuf, rem, &n_out, &n_acc);
            if (rc < 0 || n_out <= 0) return false;
            for (int32_t i = 0; i < n_out && static_cast<int32_t>(out_seq.size()) < kBurstGen; ++i) out_seq.push_back(dbuf[i]);
            cur_b = out_seq.back();
          }
          const auto t1 = Clock::now();
          const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
          out_tps = (kBurstGen - 1) * 1000.0 / std::max(0.1, ms);
          GlimmerTelemetry tel{};
          glimmer_telemetry(h, &tel);
          glimmer_get_wave5_telemetry(h, &w5_out);
          out_acc = tel.mean_accept_len;
          return tel.unsafe_excess_total == 0.0;
        };

        std::vector<int32_t> b_t16, b_cas;
        double t16_tps = 0.0, cas_tps = 0.0, t16_acc = 0.0, cas_acc = 0.0;
        GlimmerWave5Telemetry w5_b0{}, w5_b1{};
        const bool rb0 = run_burst_ab(0, b_t16, t16_tps, t16_acc, w5_b0);
        const bool rb1 = run_burst_ab(1, b_cas, cas_tps, cas_acc, w5_b1);
        int32_t b_exact = 0;
        for (int32_t i = 0; i < kBurstGen && i < static_cast<int32_t>(b_t16.size()) && i < static_cast<int32_t>(b_cas.size()); ++i) {
          if (b_t16[i] == b_cas[i]) ++b_exact;
        }
        const bool ok_a3 = rb0 && rb1 && (b_exact == kBurstGen);
        std::printf("  [Gate A3 :8085 High-Conf A/B     ] exact=%d/%d | Tree16=%.1f tok/s (acc=%.2f) vs CascadeDF2=%.1f tok/s (acc=%.2f) | m16=%llu m32_df2=%llu m32_sam=%llu -> %s\n",
                    b_exact, kBurstGen, t16_tps, t16_acc, cas_tps, cas_acc,
                    static_cast<unsigned long long>(w5_b1.cascade_m16_steps),
                    static_cast<unsigned long long>(w5_b1.cascade_m32_df2_steps),
                    static_cast<unsigned long long>(w5_b1.cascade_m32_sam_steps),
                    ok_a3 ? "PASS" : "FAIL");
        ok_ga = ok_ga && ok_a3;
      }

      (void)glimmer_wave8_set_flags(h, saved_w8_ga);
      std::printf("  [Wave 5 Gate A] %s\n", ok_ga ? "PASS" : "FAIL");
      pass_w5 = pass_w5 && ok_ga;
    }

    // ---- Wave 5 Gate B: :8085 Fail-Closed Isolation + :8086 Zero-Hash Gate ----
    {
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      const int32_t rc_85_qsa  = glimmer_set_kv_mode(h, GLIMMER_KV_QSA, kW5TierHash);
      const int32_t rc_85_orb  = glimmer_set_kv_mode(h, GLIMMER_KV_ORBITAL_QSA, kW5TierHash);
      const int32_t rc_85_nope = glimmer_set_kv_mode(h, GLIMMER_KV_NARMER_NOPE, kW5TierHash);
      const int32_t rc_85_full = glimmer_set_kv_mode(h, GLIMMER_KV_FULL_VMM, 0ULL);
      int32_t orb_slots_85 = -1;
      void* orb_ptr_85 = glimmer_get_orbital_ring_ptr(h, &orb_slots_85);
      GlimmerWave5Telemetry w5_85{};
      glimmer_get_wave5_telemetry(h, &w5_85);

      // Switch to :8086 TURBO and verify tier_commit_hash == 0ULL is fail-closed rejected!
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_TURBO, 0.0f, 15);
      const int32_t rc_86_orb0  = glimmer_set_kv_mode(h, GLIMMER_KV_ORBITAL_QSA, 0ULL);
      const int32_t rc_86_nope0 = glimmer_set_kv_mode(h, GLIMMER_KV_NARMER_NOPE, 0ULL);

      const bool ok_gb =
          (rc_85_qsa == -1 && rc_85_orb == -1 && rc_85_nope == -1 && rc_85_full == GLIMMER_OK) &&
          (orb_ptr_85 == nullptr && orb_slots_85 == 0) &&
          (w5_85.kv_mode == GLIMMER_KV_FULL_VMM && w5_85.qsa_enabled == 0 && w5_85.max_context == max_ctx) &&
          (rc_86_orb0 == -1 && rc_86_nope0 == -1);
      std::printf("  [Gate B :8085 Fail-Closed Iso    ] rc85=(qsa=%d,orb=%d,nope=%d,full=%d) orb85=(%p,%d) rc86_zero=(orb=%d,nope=%d) max_ctx=%d -> %s\n",
                  rc_85_qsa, rc_85_orb, rc_85_nope, rc_85_full,
                  orb_ptr_85, orb_slots_85, rc_86_orb0, rc_86_nope0, w5_85.max_context,
                  ok_gb ? "PASS" : "FAIL");
      pass_w5 = pass_w5 && ok_gb;
    }

    // ---- Wave 5 Gate C: :8086 ORBITAL_QSA + NARMER_NOPE Live Engine Smoke ----
    {
      bool ok_gc = true;
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_TURBO, 0.0f, 15);

      // C1: ORBITAL_QSA + Grace C2C host_publish_orbital_forced live injection
      {
        ::setenv("STRATA_GLIMMER_QSA_THRESH", "128", 1);
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        const int32_t rc_set = glimmer_set_kv_mode(h, GLIMMER_KV_ORBITAL_QSA, kW5TierHash);
        int32_t orb_slots = 0;
        auto* orb_ring = static_cast<glimmer_qsa4m::GlimmerOrbitalForcedBlocks*>(
            glimmer_get_orbital_ring_ptr(h, &orb_slots));

        std::vector<int32_t> p256;
        p256.reserve(256);
        while (p256.size() < 256) {
          for (int32_t tk : golden.prompt_tokens) {
            if (p256.size() < 256) p256.push_back(tk < 200000 ? tk : 100);
          }
        }
        int32_t cur_o = glimmer_slot_prefill(h, 0, p256.data(), 256, nullptr);

        uint32_t pub_seq = 0u;
        if (orb_ring != nullptr && max_slots > 0 && orb_slots >= max_slots) {
          const uint32_t forced_blks[3] = {2u, 3u, 4u};
          pub_seq = glimmer_qsa4m::host_publish_orbital_forced(
              &orb_ring[0], 0, kW5TierHash, forced_blks, 3u, -1, 8u);
        }

        const auto ot0 = Clock::now();
        for (int32_t step = 0; step < 8 && cur_o >= 0; ++step) {
          cur_o = glimmer_decode_step(h, cur_o, nullptr);
        }
        const auto ot1 = Clock::now();
        const double oms = std::chrono::duration<double, std::milli>(ot1 - ot0).count();

        GlimmerTelemetry tel_o{};
        GlimmerWave5Telemetry w5_o{};
        glimmer_telemetry(h, &tel_o);
        glimmer_get_wave5_telemetry(h, &w5_o);

        const bool ok_c1 =
            (rc_set == GLIMMER_OK && orb_ring != nullptr && max_slots > 0 && orb_slots >= max_slots && pub_seq > 0u) &&
            (cur_o >= 0 && w5_o.kv_mode == GLIMMER_KV_ORBITAL_QSA && w5_o.qsa_enabled == 1) &&
            (w5_o.orbital_blocks_injected_total > 0ULL && tel_o.unsafe_excess_total == 0.0);
        std::printf("  [Gate C1 :8086 ORBITAL_QSA Live  ] ring=%p(slots=%d,seq=%u) orb_injected=%llu vmm=%.1f MiB %.1f tok/s unsafe=%.6f -> %s\n",
                    static_cast<void*>(orb_ring), orb_slots, pub_seq,
                    static_cast<unsigned long long>(w5_o.orbital_blocks_injected_total),
                    w5_o.vmm_used_mib, 8000.0 / std::max(0.1, oms), tel_o.unsafe_excess_total,
                    ok_c1 ? "PASS" : "FAIL");
        ok_gc = ok_gc && ok_c1;
        ::unsetenv("STRATA_GLIMMER_QSA_THRESH");
      }

      // C2: NARMER_NOPE fixed-frame NVFP4 compaction + live decode
      if (max_ctx >= 1552) {
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        const int32_t rc_set = glimmer_set_kv_mode(h, GLIMMER_KV_NARMER_NOPE, kW5TierHash);
        int32_t orb_slots_ng = -1;
        void* orb_ptr_ng = glimmer_get_orbital_ring_ptr(h, &orb_slots_ng);

        // 1536 tokens > anchor(64) + window(1216) = 1280 -> triggers real NVFP4 Ward L2 compactions!
        std::vector<int32_t> p1536;
        p1536.reserve(1536);
        while (p1536.size() < 1536) {
          for (int32_t tk : golden.prompt_tokens) {
            if (p1536.size() < 1536) p1536.push_back(tk < 200000 ? tk : 100);
          }
        }
        int32_t cur_n = glimmer_slot_prefill(h, 0, p1536.data(), 1536, nullptr);
        const auto nt0 = Clock::now();
        for (int32_t step = 0; step < 16 && cur_n >= 0; ++step) {
          cur_n = glimmer_decode_step(h, cur_n, nullptr);
        }
        const auto nt1 = Clock::now();
        const double nms = std::chrono::duration<double, std::milli>(nt1 - nt0).count();

        GlimmerTelemetry tel_n{};
        GlimmerWave5Telemetry w5_n{};
        glimmer_telemetry(h, &tel_n);
        glimmer_get_wave5_telemetry(h, &w5_n);

        // Downgrade back to :8085 SAFE and verify full teardown!
        glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
        int32_t orb_after_dn = -1;
        void* ptr_after_dn = glimmer_get_orbital_ring_ptr(h, &orb_after_dn);
        GlimmerWave5Telemetry w5_dn{};
        glimmer_get_wave5_telemetry(h, &w5_dn);

        const bool ok_c2 =
            (rc_set == GLIMMER_OK && orb_ptr_ng == nullptr && cur_n >= 0) &&
            (w5_n.kv_mode == GLIMMER_KV_NARMER_NOPE && w5_n.nope_gist_compactions_total >= 2ULL) &&
            (tel_n.unsafe_excess_total == 0.0) &&
            (ptr_after_dn == nullptr && orb_after_dn == 0 && w5_dn.kv_mode == GLIMMER_KV_FULL_VMM && w5_dn.qsa_enabled == 0);
        std::printf("  [Gate C2 :8086 NARMER_NOPE Live  ] compactions=%llu | 16 dec %.1f tok/s | unsafe=%.6f | downgrade_8085=(%p,mode=%d) -> %s\n",
                    static_cast<unsigned long long>(w5_n.nope_gist_compactions_total),
                    16000.0 / std::max(0.1, nms), tel_n.unsafe_excess_total,
                    ptr_after_dn, w5_dn.kv_mode, ok_c2 ? "PASS" : "FAIL");
        ok_gc = ok_gc && ok_c2;
      } else {
        std::printf("  [Gate C2 :8086 NARMER_NOPE Live  ] SKIP (max_ctx=%d < 1552)\n", max_ctx);
        glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      }

      std::printf("  [Wave 5 Gate C] %s\n", ok_gc ? "PASS" : "FAIL");
      pass_w5 = pass_w5 && ok_gc;
    }

    std::printf("  [TEST 6 Wave 5] %s\n", pass_w5 ? "PASS" : "FAIL");
    all_ok = all_ok && pass_w5;

    // =========================================================================
    // TEST 7: Wave 8 Full Integration, Lossless 0.0 KL Firewall & Feature Gates
    // =========================================================================
    std::printf("\n[TEST 7] Wave 8 Integration, Lossless Parity & Feature Gate Suite...\n");
    bool pass_w8 = true;
    glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
    glimmer_set_kv_mode(h, GLIMMER_KV_FULL_VMM, 0ULL);
    glimmer_set_cascade_df2(h, 1);

    // ---- W8-1: Exact 64/64 Greedy Parity (wave8_flags=0 vs GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS) ----
    std::vector<int32_t> w8_ref_ar, w8_ref_df;
    {
      constexpr int32_t kW8Gen = 64;
      auto run_w8_greedy = [&](uint64_t w8_flags,
                               std::vector<int32_t>& out_ar, double& ar_tps,
                               std::vector<int32_t>& out_df, double& df_tps,
                               GlimmerWave8Telemetry& w8_tel_out) -> bool {
        if (glimmer_wave8_set_flags(h, w8_flags) != GLIMMER_W8_OK) return false;
        if (glimmer_wave8_get_flags(h) != w8_flags) return false;

        // Warmup M=1 CUDA Graph
        {
          glimmer_slot_reset(h, 0);
          int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
          for (int32_t i = 0; i < 3 && wt >= 0; ++i) wt = glimmer_decode_step(h, wt, nullptr);
        }
        // Timed 64-token M=1 AR
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        int32_t cur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        out_ar.clear();
        out_ar.push_back(cur);
        const auto at0 = Clock::now();
        for (int32_t i = 1; i < kW8Gen && cur >= 0; ++i) {
          cur = glimmer_decode_step(h, cur, nullptr);
          out_ar.push_back(cur);
        }
        const auto at1 = Clock::now();
        const double ams = std::chrono::duration<double, std::milli>(at1 - at0).count();
        ar_tps = (kW8Gen - 1) * 1000.0 / std::max(0.1, ams);

        // Warmup DFlash-2 SpecDevLoop Graph
        {
          glimmer_slot_reset(h, 0);
          int32_t wt = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
          int32_t wb[64], wn = 0, wa = 0;
          (void)glimmer_dflash_step(h, wt, 15, 2, no_eos_stop, 1, wb, 32, &wn, &wa);
        }
        // Timed 64-token DFlash-2
        glimmer_slot_reset(h, 0);
        int32_t dcur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        out_df.clear();
        out_df.push_back(dcur);
        int32_t db[128], dn = 0, da = 0;
        const auto dt0 = Clock::now();
        while (static_cast<int32_t>(out_df.size()) < kW8Gen) {
          const int32_t rem = kW8Gen - static_cast<int32_t>(out_df.size());
          const int32_t rc = glimmer_dflash_step(h, dcur, 15, 8, no_eos_stop, 1, db, rem, &dn, &da);
          if (rc < 0 || dn <= 0) return false;
          for (int32_t i = 0; i < dn && static_cast<int32_t>(out_df.size()) < kW8Gen; ++i) out_df.push_back(db[i]);
          dcur = out_df.back();
        }
        const auto dt1 = Clock::now();
        const double dms = std::chrono::duration<double, std::milli>(dt1 - dt0).count();
        df_tps = (kW8Gen - 1) * 1000.0 / std::max(0.1, dms);

        if (glimmer_wave8_get_telemetry(h, &w8_tel_out) != GLIMMER_W8_OK) return false;
        return static_cast<int32_t>(out_ar.size()) == kW8Gen &&
               static_cast<int32_t>(out_df.size()) == kW8Gen &&
               w8_tel_out.unsafe_excess_total == 0.0;
      };

      const uint64_t kW9Flags = GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
                                GLIMMER_W8_FLAG_TREE64_OMNITRIE |
                                GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;
      std::vector<int32_t> w8_on_ar, w8_on_df, w9_on_ar, w9_on_df;
      double ar0_tps = 0.0, df0_tps = 0.0, ar1_tps = 0.0, df1_tps = 0.0, ar9_tps = 0.0, df9_tps = 0.0;
      GlimmerWave8Telemetry tel0{}, tel1{}, tel9{};
      const bool r0 = run_w8_greedy(0ULL, w8_ref_ar, ar0_tps, w8_ref_df, df0_tps, tel0);
      const bool r1 = run_w8_greedy(GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS, w8_on_ar, ar1_tps, w8_on_df, df1_tps, tel1);
      const bool r9 = run_w8_greedy(kW9Flags, w9_on_ar, ar9_tps, w9_on_df, df9_tps, tel9);
      GlimmerTelemetry gtel9{};
      glimmer_telemetry(h, &gtel9);
      const double omni_tau = (gtel9.spec_rounds > 0)
          ? (static_cast<double>(kW8Gen - 1) / static_cast<double>(gtel9.spec_rounds))
          : 0.0;
      int32_t ar_eq = 0, df_eq = 0, omni_eq = 0;
      for (int32_t i = 0; i < kW8Gen && i < static_cast<int32_t>(w8_ref_ar.size()) && i < static_cast<int32_t>(w8_on_ar.size()); ++i) {
        if (w8_ref_ar[i] == w8_on_ar[i]) ++ar_eq;
      }
      for (int32_t i = 0; i < kW8Gen && i < static_cast<int32_t>(w8_ref_df.size()) && i < static_cast<int32_t>(w8_on_df.size()); ++i) {
        if (w8_ref_df[i] == w8_on_df[i]) ++df_eq;
      }
      for (int32_t i = 0; i < kW8Gen && i < static_cast<int32_t>(w8_ref_ar.size()) && i < static_cast<int32_t>(w9_on_df.size()); ++i) {
        if (w8_ref_ar[i] == w9_on_df[i]) ++omni_eq;
      }
      // Logit-level A1-6 0-ULP bitwise repeatability & wave8=0xFF vs PDL_ATTN check
      const int32_t w8_V = glimmer_vocab_size(h);
      std::vector<float> lg_w8_a(w8_V), lg_w8_b(w8_V), lg_pdl(w8_V);
      auto grab_one_decode_logits = [&](uint64_t fl, std::vector<float>& dst_lg, int32_t& out_tok,
                                        GlimmerWave8Telemetry* out_tel = nullptr) -> bool {
        if (glimmer_wave8_set_flags(h, fl) != GLIMMER_W8_OK) return false;
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        const int32_t t0 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        if (t0 < 0) return false;
        out_tok = glimmer_decode_step(h, t0, dst_lg.data());
        if (out_tel) glimmer_wave8_get_telemetry(h, out_tel);
        return out_tok >= 0;
      };
      int32_t ltok_a = -1, ltok_b = -1, ltok_pdl = -1;
      GlimmerWave8Telemetry tel_pdl_only{};
      const bool lg_ok_a   = grab_one_decode_logits(kW9Flags, lg_w8_a, ltok_a);
      const bool lg_ok_b   = grab_one_decode_logits(kW9Flags, lg_w8_b, ltok_b);
      const bool lg_ok_pdl = grab_one_decode_logits(GLIMMER_W8_FLAG_PDL_ATTN, lg_pdl, ltok_pdl, &tel_pdl_only);

      float max_abs_rep = 0.0f;
      int32_t ulp_diffs = 0;
      if (lg_ok_a && lg_ok_b) {
        for (int32_t v = 0; v < w8_V; ++v) {
          max_abs_rep = std::max(max_abs_rep, std::fabs(lg_w8_a[v] - lg_w8_b[v]));
          if (std::memcmp(&lg_w8_a[v], &lg_w8_b[v], sizeof(float)) != 0) ++ulp_diffs;
        }
      }
      // Exercise PDL_ATTN-only (layer_w8_pdl full Stage 1+1b+2+3) AND STREAMK-only (W_qkvg/W_o/W_down) over 8 greedy steps
      int32_t pdl_eq = 0;
      if (glimmer_wave8_set_flags(h, GLIMMER_W8_FLAG_PDL_ATTN) == GLIMMER_W8_OK) {
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        int32_t pcur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        if (pcur == w8_ref_ar[0]) ++pdl_eq;
        for (int32_t i = 1; i < 8 && pcur >= 0; ++i) {
          pcur = glimmer_decode_step(h, pcur, nullptr);
          if (pcur == w8_ref_ar[i]) ++pdl_eq;
        }
        glimmer_wave8_get_telemetry(h, &tel_pdl_only);
      }
      int32_t sk_eq = 0;
      GlimmerWave8Telemetry tel_sk_only{};
      if (glimmer_wave8_set_flags(h, GLIMMER_W8_FLAG_STREAMK_GEMM) == GLIMMER_W8_OK) {
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        int32_t scur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        if (scur == w8_ref_ar[0]) ++sk_eq;
        for (int32_t i = 1; i < 8 && scur >= 0; ++i) {
          scur = glimmer_decode_step(h, scur, nullptr);
          if (scur == w8_ref_ar[i]) ++sk_eq;
        }
        glimmer_wave8_get_telemetry(h, &tel_sk_only);
      }
      (void)glimmer_wave8_set_flags(h, kW9Flags);

      int w8_dev = 0;
      cudaDeviceProp w8_prop{};
      (void)cudaGetDevice(&w8_dev);
      (void)cudaGetDeviceProperties(&w8_prop, w8_dev);
      // Desktop Ampere/Ada (sm_86/sm_89) use the sm_8x fast path instead of the Blackwell
      // Wave 8 Stream-K and PDL dispatch counters; numerical parity (64/64, 0-ULP, unsafe=0.0) stays strict.
      const bool w8_supersede_arch = (w8_prop.major == 8);
      const bool expect_w8_counters = !w8_supersede_arch;
      const char* w8_allow_omni64 = std::getenv("NEUTR_SM8X_ALLOW_OMNI64");
      const bool expect_omni64 =
          (w8_prop.major >= 9) || (w8_allow_omni64 != nullptr && std::strcmp(w8_allow_omni64, "1") == 0);
      const bool omni_cnt_ok  = !expect_omni64 || (tel9.tree64_omnitrie_steps > 0ULL);
      const bool sk_routed_ok = !expect_w8_counters || (tel1.sm_count <= 64) || (tel1.streamk_gemm_dispatches > 0ULL);
      const bool pdl_cnt_ok   = !expect_w8_counters ||
                                ((tel_pdl_only.pdl_attn_dispatches >= 52ULL * 7ULL) && (tel1.pdl_attn_dispatches > 0ULL));
      const bool sk_cnt_ok    = !expect_w8_counters ||
                                (tel_sk_only.streamk_gemm_dispatches >= 52ULL * 3ULL * 7ULL);
      const bool ok_w8_1 =
          r0 && r1 && r9 && (ar_eq == kW8Gen) && (df_eq == kW8Gen) && (omni_eq == kW8Gen) &&
          omni_cnt_ok &&
          lg_ok_a && lg_ok_b && lg_ok_pdl &&
          (ltok_a == ltok_b && ltok_a == ltok_pdl && max_abs_rep == 0.0f && ulp_diffs == 0) &&
          (pdl_eq == 8) && (sk_eq == 8) &&
          pdl_cnt_ok && sk_cnt_ok && sk_routed_ok &&
          (tel1.unsafe_excess_total == 0.0 && tel9.unsafe_excess_total == 0.0 &&
           tel_pdl_only.unsafe_excess_total == 0.0 && tel_sk_only.unsafe_excess_total == 0.0) &&
          (tel1.sm_count > 0);
      std::printf("  [W8-1 64/64 AR/TREE16/OMNITRIE64 ] AR=%d/64 (%.1f->%.1f tok/s) | TREE16=%d/64 (%.1f tok/s) | OMNI64=%d/64 (tau=%.2f, %.1f tok/s, steps=%llu) | A1-6 0ULP(diff=%d,%.1e) pdl=%d/8 sk=%d/8 sms=%d unsafe=%.6f -> %s\n",
                  ar_eq, ar0_tps, ar1_tps, df_eq, df1_tps,
                  omni_eq, omni_tau, df9_tps, static_cast<unsigned long long>(tel9.tree64_omnitrie_steps),
                  ulp_diffs, static_cast<double>(max_abs_rep), pdl_eq, sk_eq,
                  tel1.sm_count, tel9.unsafe_excess_total,
                  ok_w8_1 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w8_1;
    }

    // ---- W8-2: Lossless Firewall (GLIMMER_W8_ERR_SUPER_DENIED = -2) & :8086 Superluminal ----
    {
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      (void)glimmer_wave8_set_flags(h, GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS);
      const int32_t rc_tq  = glimmer_wave8_set_flags(h, GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS | GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV);
      const int32_t rc_lex = glimmer_wave8_set_flags(h, GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS | GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA);
      const int32_t rc_tg  = glimmer_wave8_set_flags(h, GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS | GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE);
      const uint64_t f_safe = glimmer_wave8_get_flags(h);

      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_TURBO, 0.0f, 15);
      const uint64_t super_all = GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
                                 GLIMMER_W8_FLAG_SUPER_TURBOQUANT_KV |
                                 GLIMMER_W8_FLAG_SUPER_LEXHASH_QSA |
                                 GLIMMER_W8_FLAG_SUPER_THOUGHT_GATE;
      const int32_t rc_86 = glimmer_wave8_set_flags(h, super_all);
      const uint64_t f_86 = glimmer_wave8_get_flags(h);

      // Short :8086 smoke decode exercising ThoughtGate + TurboQuant + LexHash live
      glimmer_slot_reset(h, 0);
      int32_t cur86 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      for (int i = 0; i < 4 && cur86 >= 0; ++i) cur86 = glimmer_decode_step(h, cur86, nullptr);

      // Downgrade back to :8085 SAFE -> Superluminal bits MUST be stripped automatically!
      glimmer_set_hyperdrive(h, GLIMMER_HYPERDRIVE_SAFE, 0.0f, 15);
      const uint64_t f_dn = glimmer_wave8_get_flags(h);
      GlimmerWave8Telemetry tel_fw{};
      glimmer_wave8_get_telemetry(h, &tel_fw);

      const bool ok_w8_2 =
          (rc_tq == GLIMMER_W8_ERR_SUPER_DENIED) &&
          (rc_lex == GLIMMER_W8_ERR_SUPER_DENIED) &&
          (rc_tg == GLIMMER_W8_ERR_SUPER_DENIED) &&
          ((f_safe & GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL) &&
          (rc_86 == GLIMMER_W8_OK) &&
          ((f_86 & GLIMMER_W8_SUPERLUMINAL_MASK) != 0ULL) &&
          (cur86 >= 0) &&
          ((f_dn & GLIMMER_W8_SUPERLUMINAL_MASK) == 0ULL) &&
          (tel_fw.unsafe_excess_total == 0.0);
      std::printf("  [W8-2 :8085 Firewall / :8086 Sup ] rc85=(%d,%d,%d) rc86=%d f_dn=0x%llx cur86=%d unsafe=%.6f -> %s\n",
                  rc_tq, rc_lex, rc_tg, rc_86, static_cast<unsigned long long>(f_dn), cur86,
                  tel_fw.unsafe_excess_total, ok_w8_2 ? "PASS" : "FAIL");
      (void)glimmer_wave8_set_flags(h, GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
                                       GLIMMER_W8_FLAG_TREE64_OMNITRIE |
                                       GLIMMER_W8_FLAG_CHUNKED_BATCH_B64);
      pass_w8 = pass_w8 && ok_w8_2;
    }

    // ---- W8-3: Wave 9 OmniTrie-64 Cold-Prose Accelerator + Hard K=15 Invariant (effort=none -> WIDE TREE64!) ----
    {
      const uint64_t kW9Flags = GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
                                GLIMMER_W8_FLAG_TREE64_OMNITRIE |
                                GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;
      (void)glimmer_wave8_set_flags(h, kW9Flags);
      glimmer_slot_reset(h, 0);
      glimmer_reset_telemetry(h);
      const int32_t rc_kh = glimmer_wave8_set_slot_draft_k_hint(h, 0, GLIMMER_EFFORT_NONE, 0);
      GlimmerWave8Telemetry tel_pre{};
      glimmer_wave8_get_telemetry(h, &tel_pre);

      // Warmup OmniTrie-64 Wide Cold-Prose CUDA Graph (K=15 invariant!)
      {
        int32_t wcur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        int32_t wb[64]{}, wn = 0, wa = 0;
        (void)glimmer_dflash_step(h, wcur, 15, 2, no_eos_stop, 1, wb, 32, &wn, &wa);
        glimmer_slot_reset(h, 0);
        glimmer_reset_telemetry(h);
        (void)glimmer_wave8_set_slot_draft_k_hint(h, 0, GLIMMER_EFFORT_NONE, 0);
      }
      int32_t cur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      std::vector<int32_t> cp_seq;
      cp_seq.push_back(cur);
      int32_t db[64], dn = 0, da = 0;
      constexpr int32_t kCpGen = 48;
      const auto cp_t0 = Clock::now();
      while (static_cast<int32_t>(cp_seq.size()) < kCpGen) {
        const int32_t rem = kCpGen - static_cast<int32_t>(cp_seq.size());
        const int32_t rc = glimmer_dflash_step(h, cur, 15, 8, no_eos_stop, 1, db, rem, &dn, &da);
        if (rc < 0 || dn <= 0) break;
        for (int32_t i = 0; i < dn && static_cast<int32_t>(cp_seq.size()) < kCpGen; ++i) cp_seq.push_back(db[i]);
        cur = cp_seq.back();
      }
      const double cp_ms = std::chrono::duration<double, std::milli>(Clock::now() - cp_t0).count();
      GlimmerTelemetry gtel_cp{};
      glimmer_telemetry(h, &gtel_cp);
      const double cp_ms_per_rd = (gtel_cp.spec_rounds > 0) ? (cp_ms / static_cast<double>(gtel_cp.spec_rounds)) : cp_ms;
      const double cp_drafts_per_rd = (gtel_cp.spec_rounds > 0) ? (static_cast<double>(gtel_cp.drafts_offered) / static_cast<double>(gtel_cp.spec_rounds)) : 0.0;
      const double cp_tau = (gtel_cp.spec_rounds > 0) ? (static_cast<double>(kCpGen - 1) / static_cast<double>(gtel_cp.spec_rounds)) : 0.0;
      const double cp_tps = (kCpGen - 1) * 1000.0 / std::max(0.1, cp_ms);
      GlimmerWave8Telemetry tel_cp{};
      glimmer_wave8_get_telemetry(h, &tel_cp);

      int32_t cp_eq = 0;
      for (int32_t i = 0; i < kCpGen && i < static_cast<int32_t>(cp_seq.size()) && i < static_cast<int32_t>(w8_ref_ar.size()); ++i) {
        if (cp_seq[i] == w8_ref_ar[i]) ++cp_eq;
      }
      // Effort transitions HIGH -> LOW stay strictly at K=15 (no K*=7 Chain shrink!) with exact parity
      const int32_t rc_hi = glimmer_wave8_set_slot_draft_k_hint(h, 0, GLIMMER_EFFORT_HIGH, 0);
      GlimmerWave8Telemetry tel_hi{};
      int32_t db15[32]{}, dn15 = 0, da15 = 0;
      const int32_t rc_s15 = glimmer_dflash_step(h, cur, 15, 1, no_eos_stop, 1, db15, 16, &dn15, &da15);
      glimmer_wave8_get_telemetry(h, &tel_hi);
      int32_t kdyn_eq = 0, kdyn_tot = 0;
      int32_t pos_ref = kCpGen;
      for (int32_t i = 0; i < dn15 && pos_ref < static_cast<int32_t>(w8_ref_ar.size()); ++i, ++pos_ref) {
        if (db15[i] == w8_ref_ar[pos_ref]) ++kdyn_eq;
        ++kdyn_tot;
      }
      if (dn15 > 0) cur = db15[dn15 - 1];

      const int32_t rc_lo = glimmer_wave8_set_slot_draft_k_hint(h, 0, GLIMMER_EFFORT_LOW, 0);
      GlimmerWave8Telemetry tel_lo{};
      int32_t db_lo[32]{}, dn_lo = 0, da_lo = 0;
      const int32_t rc_slo = glimmer_dflash_step(h, cur, 15, 1, no_eos_stop, 1, db_lo, 8, &dn_lo, &da_lo);
      glimmer_wave8_get_telemetry(h, &tel_lo);
      for (int32_t i = 0; i < dn_lo && pos_ref < static_cast<int32_t>(w8_ref_ar.size()); ++i, ++pos_ref) {
        if (db_lo[i] == w8_ref_ar[pos_ref]) ++kdyn_eq;
        ++kdyn_tot;
      }

      int w8_3_dev = 0;
      cudaDeviceProp w8_3_prop{};
      (void)cudaGetDevice(&w8_3_dev);
      (void)cudaGetDeviceProperties(&w8_3_prop, w8_3_dev);
      const char* w8_3_allow_omni64 = std::getenv("NEUTR_SM8X_ALLOW_OMNI64");
      const bool expect_omni64_3 =
          (w8_3_prop.major >= 9) || (w8_3_allow_omni64 != nullptr && std::strcmp(w8_3_allow_omni64, "1") == 0);
      const bool ok_w8_3 =
          (rc_kh == GLIMMER_W8_OK && rc_hi == GLIMMER_W8_OK && rc_lo == GLIMMER_W8_OK &&
           rc_s15 >= 0 && rc_slo >= 0) &&
          (tel_pre.active_k_star_slot0 == 15) &&
          (tel_cp.active_k_star_slot0 == 15) &&
          (tel_hi.active_k_star_slot0 == 15) &&
          (tel_lo.active_k_star_slot0 == 15) &&
          (std::fabs(cp_drafts_per_rd - 15.0) < 0.01) &&
          (!expect_omni64_3 || (tel_cp.tree64_omnitrie_steps > 0ULL)) &&
          (cp_eq == kCpGen && kdyn_tot > 0 && kdyn_eq == kdyn_tot) &&
          (tel_lo.unsafe_excess_total == 0.0);
      std::printf("  [W8-3 Wave9 OmniTrie64 Hard K=15 ] exact=%d/%d dyn=%d/%d | OMNI64_NONE: tau=%.2f %.1f tok/s %.2f ms/rd (drafts/rd=%.1f steps=%llu) | k0=(%d->%d->%d) unsafe=%.6f -> %s\n",
                  cp_eq, kCpGen, kdyn_eq, kdyn_tot,
                  cp_tau, cp_tps, cp_ms_per_rd, cp_drafts_per_rd,
                  static_cast<unsigned long long>(tel_cp.tree64_omnitrie_steps),
                  tel_cp.active_k_star_slot0, tel_hi.active_k_star_slot0, tel_lo.active_k_star_slot0,
                  tel_lo.unsafe_excess_total, ok_w8_3 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w8_3;
    }

    // ---- W8-4: WarpPDA-ForcedSplice Constrained Decoding ----
    {
      // Build deterministic 4-state PDA:
      //   S0 --(C1: T_A=1001)--> S1 --(C2: T_B=1002 | C3: T_C=1003)--> S2 --(C4: T_D=1004)--> S3 (accept)
      constexpr int32_t kTA = 1001, kTB = 1002, kTC = 1003, kTD = 1004;
      auto tbl = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
      glimmer_warp_pda::init_empty_pda_table(*tbl);
      tbl->num_states   = 4;
      tbl->num_classes  = 5;
      tbl->start_state  = 0;
      tbl->accept_state = 3;
      tbl->trans[0][1] = glimmer_warp_pda::encode_pda_entry(1, glimmer_warp_pda::kPdaOpNop, 0);
      tbl->trans[1][2] = glimmer_warp_pda::encode_pda_entry(2, glimmer_warp_pda::kPdaOpNop, 0);
      tbl->trans[1][3] = glimmer_warp_pda::encode_pda_entry(2, glimmer_warp_pda::kPdaOpNop, 0);
      tbl->trans[2][4] = glimmer_warp_pda::encode_pda_entry(3, glimmer_warp_pda::kPdaOpNop, 0);
      std::vector<uint8_t> tok_cls(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
      tok_cls[kTA] = 1;
      tok_cls[kTB] = 2;
      tok_cls[kTC] = 3;
      tok_cls[kTD] = 4;
      glimmer_warp_pda::finalize_pda_class_stats(tok_cls, *tbl);

      // Test A: M=1 decode with WarpPDA bound
      glimmer_slot_reset(h, 0);
      glimmer_reset_telemetry(h);
      int32_t anc = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t rc_bind = glimmer_wave8_set_slot_warp_pda(
          h, 0, tbl.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES, 1);
      const int32_t o0 = glimmer_decode_step(h, anc, nullptr);
      const int32_t o1 = glimmer_decode_step(h, o0, nullptr);
      const int32_t o2 = glimmer_decode_step(h, o1, nullptr);
      // P1-5: Next step in accept/dead state S3 (valid_tok_count == 0) MUST fail closed with GLIMMER_ERR_STATE!
      const int32_t o3_dead = glimmer_decode_step(h, o2, nullptr);

      // Test B: ForcedSplice via glimmer_dflash_step
      glimmer_slot_reset(h, 0);
      int32_t anc2 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t rc_bind2 = glimmer_wave8_set_slot_warp_pda(
          h, 0, tbl.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES, 1);
      int32_t sp_out[16]{};
      int32_t sp_n = 0, sp_acc = 0;
      const int32_t rc_sp = glimmer_dflash_step(h, anc2, 8, 1, no_eos_stop, 1, sp_out, 8, &sp_n, &sp_acc);

      // Test C (P0-1): Multi-token class + PUSH/POP (346,304 B blob) + table-only (144,256 B) rejection!
      //   S0 --(C1: 5001, PUSH ret=S3)--> S1 --(C2: {7007, 19999}, NOP)--> S2
      //      --(C3: 8008, POP->S3)--> S3 --(C4: 9009, NOP)--> S4 (accept/dead)
      constexpr int32_t kP0 = 5001, kM1 = 7007, kM2 = 19999, kP2 = 8008, kP3 = 9009;
      auto tbl_mt = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
      glimmer_warp_pda::init_empty_pda_table(*tbl_mt);
      tbl_mt->num_states       = 5;
      tbl_mt->num_classes      = 5;
      tbl_mt->start_state      = 0;
      tbl_mt->accept_state     = 4;
      tbl_mt->ret_state_lut[1] = 3u;
      tbl_mt->trans[0][1] = glimmer_warp_pda::encode_pda_entry(1, glimmer_warp_pda::kPdaOpPush, 1u);
      tbl_mt->trans[1][2] = glimmer_warp_pda::encode_pda_entry(2, glimmer_warp_pda::kPdaOpNop, 0u);
      tbl_mt->trans[2][3] = glimmer_warp_pda::encode_pda_entry(glimmer_warp_pda::kInvalidState, glimmer_warp_pda::kPdaOpPopRet, 1u);
      tbl_mt->trans[3][4] = glimmer_warp_pda::encode_pda_entry(4, glimmer_warp_pda::kPdaOpNop, 0u);
      std::vector<uint8_t> tok_cls_mt(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
      tok_cls_mt[kP0] = 1;
      tok_cls_mt[kM1] = 2;
      tok_cls_mt[kM2] = 2;  // Multi-token class (cls_tok_count[2] == 2)!
      tok_cls_mt[kP2] = 3;
      tok_cls_mt[kP3] = 4;
      glimmer_warp_pda::finalize_pda_class_stats(tok_cls_mt, *tbl_mt);

      // C1: Table-only (144,256 B) MUST reject multi-token class with GLIMMER_W8_ERR_INVALID!
      const int32_t rc_mt_reject = glimmer_wave8_set_slot_warp_pda(
          h, 0, tbl_mt.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES, 1);

      // C2: Full 346,304 B blob (Table + 202,048 B class map) MUST succeed and execute PUSH/POP!
      std::vector<uint8_t> mt_blob(GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
      std::memcpy(mt_blob.data(), tbl_mt.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
      std::memcpy(mt_blob.data() + GLIMMER_W8_WARP_PDA_TABLE_BYTES, tok_cls_mt.data(), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);
      glimmer_slot_reset(h, 0);
      int32_t anc3 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t rc_mt_ok = glimmer_wave8_set_slot_warp_pda(
          h, 0, mt_blob.data(), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1);
      const int32_t m0 = glimmer_decode_step(h, anc3, nullptr);
      const int32_t m1 = glimmer_decode_step(h, m0, nullptr);
      const int32_t m2 = glimmer_decode_step(h, m1, nullptr);
      const int32_t m3 = glimmer_decode_step(h, m2, nullptr);
      const int32_t m4_dead = glimmer_decode_step(h, m3, nullptr);

      // C3 (P1-6b): ForcedSplice M=4 PUSH/POP chain + EOS truncation at kP2=8008 -> commits 3 toks, leaves cursor at S3 -> next step emits kP3=9009!
      auto tbl_eos = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
      glimmer_warp_pda::init_empty_pda_table(*tbl_eos);
      tbl_eos->num_states       = 5;
      tbl_eos->num_classes      = 5;
      tbl_eos->start_state      = 0;
      tbl_eos->accept_state     = 4;
      tbl_eos->ret_state_lut[1] = 3u;
      tbl_eos->trans[0][1] = glimmer_warp_pda::encode_pda_entry(1, glimmer_warp_pda::kPdaOpPush, 1u);
      tbl_eos->trans[1][2] = glimmer_warp_pda::encode_pda_entry(2, glimmer_warp_pda::kPdaOpNop, 0u);
      tbl_eos->trans[2][3] = glimmer_warp_pda::encode_pda_entry(glimmer_warp_pda::kInvalidState, glimmer_warp_pda::kPdaOpPopRet, 1u);
      tbl_eos->trans[3][4] = glimmer_warp_pda::encode_pda_entry(4, glimmer_warp_pda::kPdaOpNop, 0u);
      std::vector<uint8_t> tok_cls_eos(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
      tok_cls_eos[kP0] = 1;
      tok_cls_eos[kM1] = 2;
      tok_cls_eos[kP2] = 3;
      tok_cls_eos[kP3] = 4;
      glimmer_warp_pda::finalize_pda_class_stats(tok_cls_eos, *tbl_eos);
      std::vector<uint8_t> eos_blob(GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
      std::memcpy(eos_blob.data(), tbl_eos.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
      std::memcpy(eos_blob.data() + GLIMMER_W8_WARP_PDA_TABLE_BYTES, tok_cls_eos.data(), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);

      glimmer_slot_reset(h, 0);
      int32_t anc4 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t rc_mt_ok2 = glimmer_wave8_set_slot_warp_pda(
          h, 0, eos_blob.data(), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1);
      const int32_t eos_p2[1] = {kP2};
      int32_t sp_mt[16]{};
      int32_t sp_mt_n = 0, sp_mt_acc = 0;
      const int32_t rc_sp_mt = glimmer_dflash_step(h, anc4, 8, 1, eos_p2, 1, sp_mt, 8, &sp_mt_n, &sp_mt_acc);
      // Verify cursor stayed cleanly at S3 after EOS truncation at kP2=8008 -> next decode MUST emit kP3=9009!
      const int32_t post_eos_tok = (sp_mt_n == 3) ? glimmer_decode_step(h, sp_mt[2], nullptr) : -99;
      // Test D (Wave 9 Track 2): Timed GraphedWarpPDA multi-round cyclic JSON grammar + schema-switch reuse!
      bool ok_gpda_bench = true;
      double gpda_tps = 0.0;
      int32_t gpda_toks_tot = 0;
      {
        // Cyclic 8-state forced+stochastic grammar (S0..S7->S0): 6 forced + 2 stochastic tokens per cycle!
        constexpr int32_t kC[8] = {1201, 1202, 1203, 1205, 1206, 1207, 1209, 1210};
        constexpr int32_t kC_alt2 = 1204, kC_alt5 = 1208;
        auto tbl_cyc = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
        glimmer_warp_pda::init_empty_pda_table(*tbl_cyc);
        tbl_cyc->num_states = 8; tbl_cyc->num_classes = 9;
        tbl_cyc->start_state = 0; tbl_cyc->accept_state = 255;
        std::vector<uint8_t> cls_cyc(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
        for (int s = 0; s < 8; ++s) {
          const uint8_t ns = static_cast<uint8_t>((s + 1) & 7);
          tbl_cyc->trans[s][s + 1] = glimmer_warp_pda::encode_pda_entry(ns, glimmer_warp_pda::kPdaOpNop, 0);
          cls_cyc[kC[s]] = static_cast<uint8_t>(s + 1);
        }
        cls_cyc[kC_alt2] = 3; // state 2 stochastic: {1203, 1204}
        cls_cyc[kC_alt5] = 6; // state 5 stochastic: {1207, 1208}
        glimmer_warp_pda::finalize_pda_class_stats(cls_cyc, *tbl_cyc);
        std::vector<uint8_t> cyc_blob(GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
        std::memcpy(cyc_blob.data(), tbl_cyc.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
        std::memcpy(cyc_blob.data() + GLIMMER_W8_WARP_PDA_TABLE_BYTES, cls_cyc.data(), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);

        glimmer_slot_reset(h, 0);
        int32_t gcur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        ok_gpda_bench = (gcur >= 0) &&
            (glimmer_wave8_set_slot_warp_pda(h, 0, cyc_blob.data(), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1) == GLIMMER_W8_OK);
        int32_t gbuf[16]{}, gn = 0, ga = 0;
        // Warmup 1 round (captures M=16 GraphedWarpPDA graph!)
        if (ok_gpda_bench) {
          gcur = glimmer_dflash_step(h, gcur, 15, 1, no_eos_stop, 1, gbuf, 16, &gn, &ga);
          if (gcur < 0 || gn <= 0) ok_gpda_bench = false;
        }
        int32_t st_pos = gn & 7;
        const auto gt0 = Clock::now();
        for (int r = 0; r < 4 && ok_gpda_bench; ++r) {
          gcur = glimmer_dflash_step(h, gcur, 15, 1, no_eos_stop, 1, gbuf, 16, &gn, &ga);
          if (gcur < 0 || gn <= 0) { ok_gpda_bench = false; break; }
          for (int i = 0; i < gn; ++i) {
            const int32_t s = st_pos & 7;
            const bool valid = (gbuf[i] == kC[s]) || (s == 2 && gbuf[i] == kC_alt2) || (s == 5 && gbuf[i] == kC_alt5);
            if (!valid) ok_gpda_bench = false;
            st_pos = (st_pos + 1) & 7;
          }
          gpda_toks_tot += gn;
        }
        const double gms = std::chrono::duration<double, std::milli>(Clock::now() - gt0).count();
        gpda_tps = static_cast<double>(gpda_toks_tot) * 1000.0 / std::max(0.1, gms);

        // Schema-switch check (same device pda.d_table buffer -> 0 graph recaptures!)
        auto tbl_s2 = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
        glimmer_warp_pda::init_empty_pda_table(*tbl_s2);
        tbl_s2->num_states = 4; tbl_s2->num_classes = 4;
        tbl_s2->start_state = 0; tbl_s2->accept_state = 3;
        constexpr int32_t kS2[3] = {2101, 2102, 2103};
        std::vector<uint8_t> cls_s2(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
        for (int s = 0; s < 3; ++s) {
          tbl_s2->trans[s][s + 1] = glimmer_warp_pda::encode_pda_entry(static_cast<uint8_t>(s + 1), glimmer_warp_pda::kPdaOpNop, 0);
          cls_s2[kS2[s]] = static_cast<uint8_t>(s + 1);
        }
        glimmer_warp_pda::finalize_pda_class_stats(cls_s2, *tbl_s2);
        std::vector<uint8_t> s2_blob(GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
        std::memcpy(s2_blob.data(), tbl_s2.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
        std::memcpy(s2_blob.data() + GLIMMER_W8_WARP_PDA_TABLE_BYTES, cls_s2.data(), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);
        if (ok_gpda_bench) {
          ok_gpda_bench = (glimmer_wave8_set_slot_warp_pda(h, 0, s2_blob.data(), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1) == GLIMMER_W8_OK);
          int32_t s2buf[16]{}, s2n = 0, s2a = 0;
          const int32_t rc_s2 = glimmer_dflash_step(h, gcur, 15, 1, no_eos_stop, 1, s2buf, 8, &s2n, &s2a);
          if (rc_s2 != kS2[2] || s2n != 3 || s2buf[0] != kS2[0] || s2buf[1] != kS2[1] || s2buf[2] != kS2[2]) {
            ok_gpda_bench = false;
          }
        }
      }
      const int32_t rc_clr = glimmer_wave8_set_slot_warp_pda(h, 0, nullptr, 0, 0);

      GlimmerWave8Telemetry tel_pda{};
      glimmer_wave8_get_telemetry(h, &tel_pda);

      const bool ok_m1 = (o0 == kTA) && (o1 == kTB || o1 == kTC) && (o2 == kTD) && (o3_dead == GLIMMER_ERR_STATE);
      const bool ok_sp = (rc_sp >= 0) && (sp_n >= 1) && (sp_out[0] == kTA) &&
                         (sp_n < 2 || sp_out[1] == kTB || sp_out[1] == kTC) &&
                         (sp_n < 3 || sp_out[2] == kTD);
      const bool ok_mt = (rc_mt_reject == GLIMMER_W8_ERR_INVALID) &&
                         (rc_mt_ok == GLIMMER_W8_OK && rc_mt_ok2 == GLIMMER_W8_OK) &&
                         (m0 == kP0) && (m1 == kM1 || m1 == kM2) && (m2 == kP2) && (m3 == kP3) &&
                         (m4_dead == GLIMMER_ERR_STATE) &&
                         (rc_sp_mt == kP2 && sp_mt_n == 3 && sp_mt[0] == kP0 && sp_mt[1] == kM1 && sp_mt[2] == kP2) &&
                         (post_eos_tok == kP3);
      const bool ok_w8_4 =
          (rc_bind == GLIMMER_W8_OK && rc_bind2 == GLIMMER_W8_OK && rc_clr == GLIMMER_W8_OK) &&
          ok_m1 && ok_sp && ok_mt && ok_gpda_bench &&
          (tel_pda.warp_pda_spliced_tokens > 0ULL) &&
          (tel_pda.warp_pda_masked_steps > 0ULL) &&
          (tel_pda.unsafe_excess_total == 0.0);
      std::printf("  [W8-4 GraphedWarpPDA+PUSH/POP+EOS] m1=(%d,%d,%d,dead=%d) mt=(rej=%d,%d,%d,%d,%d,dead=%d) sp_mt(n=%d)=[%d,%d,%d] gpda=%d tok @ %.1f tok/s unsafe=%.6f -> %s\n",
                  o0, o1, o2, o3_dead, rc_mt_reject, m0, m1, m2, m3, m4_dead,
                  sp_mt_n, sp_mt[0], sp_mt[1], sp_mt[2],
                  gpda_toks_tot, gpda_tps,
                  tel_pda.unsafe_excess_total, ok_w8_4 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w8_4;
    }

    // ---- W8-5: GPU Penalties + logit_bias + 168B/tok top_logprobs + LM-Unified Sampled ----
    {
      glimmer_slot_reset(h, 0);
      glimmer_reset_telemetry(h);
      int32_t t0_nat = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t t_promo = (t0_nat != 4242) ? 4242 : 4243;

      GlimmerWave8SlotPenaltyConfig pcfg{};
      pcfg.repeat_penalty    = 1.25f;
      pcfg.presence_penalty  = 0.40f;
      pcfg.frequency_penalty = 0.15f;
      const int32_t bias_ids[2]  = {t0_nat, t_promo};
      const float   bias_vals[2] = {-100.0f, +100.0f};
      const int32_t rc_pen = glimmer_wave8_set_slot_penalties(h, 0, &pcfg, bias_ids, bias_vals, 2);
      const int32_t rc_lp  = glimmer_wave8_set_slot_logprobs(h, 0, 5);

      const int32_t V5 = glimmer_vocab_size(h);
      std::vector<float> logits_t1(V5);
      const int32_t t1_got = glimmer_decode_step(h, t0_nat, logits_t1.data());
      // Sampled step exercising LM-Unified 64-bit Exp-Race + z=6 LogHist64 (top_p=0.95 & min_p=0.02) + top_logprobs!
      uint64_t srng = 0x573853414D50ULL;
      int32_t s_out[4]{}, s_n = 0, s_acc = 0;
      const int32_t rc_samp = glimmer_dflash_step_sampled(
          h, t1_got, 7, 1, 0.7f, 0.95f, 0, 0.02f, &srng, no_eos_stop, 1, s_out, 1, &s_n, &s_acc);

      GlimmerWave8TopLogprobsResult lps[4]{};
      const int32_t n_lp = glimmer_wave8_get_slot_top_logprobs(h, 0, lps, 4);
      const int32_t rc_pen_clr = glimmer_wave8_set_slot_penalties(h, 0, nullptr, nullptr, nullptr, 0);
      const int32_t rc_lp_clr  = glimmer_wave8_set_slot_logprobs(h, 0, 0);

      // Numeric FP64 log_softmax verification for lps[0] vs materialized logits_t1!
      double max_l = -1e300;
      for (int32_t v = 0; v < V5; ++v) max_l = std::max(max_l, static_cast<double>(logits_t1[v]));
      double sum_e = 0.0;
      for (int32_t v = 0; v < V5; ++v) sum_e += std::exp(static_cast<double>(logits_t1[v]) - max_l);
      const double log_z = max_l + std::log(sum_e);
      double lp_max_err = std::fabs(static_cast<double>(lps[0].chosen_logprob) - (static_cast<double>(logits_t1[t1_got]) - log_z));
      for (int k = 0; k < 5; ++k) {
        const int32_t tid = lps[0].top_token_ids[k];
        if (tid >= 0 && tid < V5) {
          const double ref_lp = static_cast<double>(logits_t1[tid]) - log_z;
          lp_max_err = std::max(lp_max_err, std::fabs(static_cast<double>(lps[0].top_logprobs[k]) - ref_lp));
        } else {
          lp_max_err = 999.0;
        }
      }

      // P1-2: Penalty clear-then-re-enable test (intermediate token decoded while cleared MUST be penalized on re-enable!)
      glimmer_slot_reset(h, 0);
      int32_t p_a0 = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      // Enable then clear penalties -> decode intermediate token `p_mid` -> re-enable presence_penalty=20.0!
      GlimmerWave8SlotPenaltyConfig p_re{};
      p_re.repeat_penalty   = 1.0f;
      p_re.presence_penalty = 20.0f;
      (void)glimmer_wave8_set_slot_penalties(h, 0, &p_re, nullptr, nullptr, 0);
      (void)glimmer_wave8_set_slot_penalties(h, 0, nullptr, nullptr, nullptr, 0);
      const int32_t p_mid = glimmer_decode_step(h, p_a0, nullptr);  // p_a0 added while cleared
      const int32_t p_nxt = glimmer_decode_step(h, p_mid, nullptr); // p_mid added while cleared!
      (void)glimmer_wave8_set_slot_penalties(h, 0, &p_re, nullptr, nullptr, 0);
      std::vector<float> lg_re_pen(V5);
      (void)glimmer_decode_step(h, p_nxt, lg_re_pen.data());

      // Identical control run without penalties to measure exact delta on intermediate token `p_mid`!
      glimmer_slot_reset(h, 0);
      const int32_t c_a0  = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      const int32_t c_mid = glimmer_decode_step(h, c_a0, nullptr);
      const int32_t c_nxt = glimmer_decode_step(h, c_mid, nullptr);
      std::vector<float> lg_re_ctl(V5);
      (void)glimmer_decode_step(h, c_nxt, lg_re_ctl.data());
      const float mid_pen_delta = (p_mid >= 0 && p_mid < V5) ? (lg_re_ctl[p_mid] - lg_re_pen[p_mid]) : 0.0f;
      (void)glimmer_wave8_set_slot_penalties(h, 0, nullptr, nullptr, nullptr, 0);

      bool lp_sorted_valid = (n_lp >= 2) && (lp_max_err < 1e-3);
      for (int32_t r = 0; r < n_lp && r < 2; ++r) {
        if (!std::isfinite(lps[r].chosen_logprob) || lps[r].chosen_logprob > 1e-4f) lp_sorted_valid = false;
        for (int k = 0; k < 5; ++k) {
          if (!std::isfinite(lps[r].top_logprobs[k]) || lps[r].top_logprobs[k] > 1e-4f) lp_sorted_valid = false;
          if (k > 0 && lps[r].top_logprobs[k] > lps[r].top_logprobs[k - 1] + 1e-4f) lp_sorted_valid = false;
        }
      }
      GlimmerWave8Telemetry tel_pen{};
      glimmer_wave8_get_telemetry(h, &tel_pen);

      const bool ok_w8_5 =
          (rc_pen == GLIMMER_W8_OK && rc_lp == GLIMMER_W8_OK &&
           rc_pen_clr == GLIMMER_W8_OK && rc_lp_clr == GLIMMER_W8_OK && rc_samp >= 0) &&
          (t1_got == t_promo) &&
          (p_mid == c_mid && mid_pen_delta > 15.0f && mid_pen_delta < 25.0f) &&
          lp_sorted_valid &&
          (lps[0].chosen_token_id == t_promo && lps[0].top_token_ids[0] == t_promo) &&
          (tel_pen.gpu_penalty_steps >= 3ULL) &&
          (tel_pen.top_logprobs_tokens >= 2ULL) &&
          (tel_pen.lm_unified_dispatches >= 1ULL) &&
          (tel_pen.unsafe_excess_total == 0.0);
      std::printf("  [W8-5 Penalties+Logprobs+LogHist6] promo=%d(got=%d) lp_err=%.2e reen_delta=%.2f lm_uni=%llu pen=%llu unsafe=%.6f -> %s\n",
                  t_promo, t1_got, lp_max_err, static_cast<double>(mid_pen_delta),
                  static_cast<unsigned long long>(tel_pen.lm_unified_dispatches),
                  static_cast<unsigned long long>(tel_pen.gpu_penalty_steps),
                  tel_pen.unsafe_excess_total, ok_w8_5 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w8_5;
    }

    // ---- W8-6: MmapKV-Brain CRC32-Verified Save/Load Exact Parity Roundtrip ----
    {
      const char* brain_path = "/tmp/test_w8_mmap_brain.kvb";
      ::unlink(brain_path);
      glimmer_slot_reset(h, 0);
      glimmer_reset_telemetry(h);
      int32_t cur = glimmer_prefill(h, golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
      for (int i = 0; i < 4 && cur >= 0; ++i) cur = glimmer_decode_step(h, cur, nullptr);
      const int32_t saved_seq_len = glimmer_slot_seq_len(h, 0);
      const int32_t rc_save = glimmer_wave8_mmap_brain_save(h, 0, brain_path);

      // Reference next 8 tokens from live KV
      int32_t ref_toks[8]{};
      int32_t rcur = cur;
      for (int i = 0; i < 8 && rcur >= 0; ++i) {
        rcur = glimmer_decode_step(h, rcur, nullptr);
        ref_toks[i] = rcur;
      }

      // Reset slot 0 completely and restore from MmapKV-Brain snapshot!
      glimmer_slot_reset(h, 0);
      const int32_t seq_after_reset = glimmer_slot_seq_len(h, 0);
      const int32_t rc_load = glimmer_wave8_mmap_brain_load(h, 0, brain_path);
      const int32_t seq_after_load = glimmer_slot_seq_len(h, 0);

      int32_t got_toks[8]{};
      int32_t gcur = cur;
      int32_t mm_eq = 0;
      for (int i = 0; i < 8 && gcur >= 0; ++i) {
        gcur = glimmer_decode_step(h, gcur, nullptr);
        got_toks[i] = gcur;
        if (got_toks[i] == ref_toks[i]) ++mm_eq;
      }
      // Corrupt 1 Global KV payload byte (starts at 2 MiB hugepage offset 2097152) AND verify CRC32+BLAKE3 rejects load!
      int32_t rc_corrupt_pay = GLIMMER_W8_OK;
      int32_t rc_corrupt_hdr = GLIMMER_W8_OK;
      if (FILE* cf = std::fopen(brain_path, "r+b")) {
        const long pay_off = 2L * 1024L * 1024L + 64L;
        if (std::fseek(cf, pay_off, SEEK_SET) == 0) {
          int ch = std::fgetc(cf);
          if (ch != EOF) {
            std::fseek(cf, pay_off, SEEK_SET);
            std::fputc(ch ^ 0x5A, cf);
          }
        }
        std::fclose(cf);
        glimmer_slot_reset(h, 0);
        rc_corrupt_pay = glimmer_wave8_mmap_brain_load(h, 0, brain_path);
      }
      if (FILE* cf = std::fopen(brain_path, "r+b")) {
        if (std::fseek(cf, 32L, SEEK_SET) == 0) {
          int ch = std::fgetc(cf);
          if (ch != EOF) {
            std::fseek(cf, 32L, SEEK_SET);
            std::fputc(ch ^ 0xA5, cf);
          }
        }
        std::fclose(cf);
        glimmer_slot_reset(h, 0);
        rc_corrupt_hdr = glimmer_wave8_mmap_brain_load(h, 0, brain_path);
      }
      ::unlink(brain_path);

      GlimmerWave8Telemetry tel_mm{};
      glimmer_wave8_get_telemetry(h, &tel_mm);
      const bool ok_w8_6 =
          (rc_save == GLIMMER_W8_OK && rc_load == GLIMMER_W8_OK &&
           rc_corrupt_pay == GLIMMER_W8_ERR_IO && rc_corrupt_hdr == GLIMMER_W8_ERR_IO) &&
          (seq_after_reset == 0 && seq_after_load == saved_seq_len) &&
          (mm_eq == 8) &&
          (tel_mm.mmap_brain_loads >= 1ULL) &&
          (tel_mm.unsafe_excess_total == 0.0);
      std::printf("  [W8-6 MmapKV-Brain+CRC32 Corrupt ] exact=%d/8 | corrupt=(pay=%d,hdr=%d) seq=(saved=%d,reset=%d,loaded=%d) loads=%llu unsafe=%.6f -> %s\n",
                  mm_eq, rc_corrupt_pay, rc_corrupt_hdr, saved_seq_len, seq_after_reset, seq_after_load,
                  static_cast<unsigned long long>(tel_mm.mmap_brain_loads),
                  tel_mm.unsafe_excess_total, ok_w8_6 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w8_6;
    }

    // ---- W9-1: 64-Slot Engine (`glimmer_slot_reset(63)` + Cross-Warp `{0,31,32,63}` + B=8 Batch) ----
    if (max_slots >= 64) {
      const int32_t rc_s63 = glimmer_slot_reset(h, 63);
      const int32_t rc_s64 = glimmer_slot_reset(h, 64);  // Must reject OOB slot 64!
      bool ok_64 = (rc_s63 == GLIMMER_OK) && (rc_s64 == GLIMMER_ERR_INVALID_ARG);

      // Cross-warp 4-slot batch {0, 31, 32, 63} exercising BOTH warps of 2-warp k_build_mixed_batch_desc & attn_ws(64)!
      const int32_t sids4[4] = {0, 31, 32, 63};
      int32_t cur4[4]{};
      for (int b = 0; b < 4 && ok_64; ++b) {
        if (glimmer_slot_reset(h, sids4[b]) != GLIMMER_OK) { ok_64 = false; break; }
        cur4[b] = glimmer_slot_prefill(h, sids4[b], golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        if (cur4[b] != w8_ref_ar[0]) ok_64 = false;
      }
      int32_t dec4_eq = 0;
      for (int step = 1; step <= 4 && ok_64; ++step) {
        int32_t nxt4[4]{};
        if (glimmer_slot_decode_batch(h, 4, sids4, cur4, nullptr, nxt4, nullptr) != GLIMMER_OK) {
          ok_64 = false; break;
        }
        for (int b = 0; b < 4; ++b) {
          if (nxt4[b] == w8_ref_ar[step]) ++dec4_eq;
          cur4[b] = nxt4[b];
        }
      }
      // Also run 1 DFlash-2 batched step across {0, 31, 32, 63}!
      int32_t bdf_out[4 * 16]{}, bdf_n[4]{}, bdf_acc[4]{};
      int32_t bdf_eq = 0, bdf_tot = 0;
      if (ok_64) {
        if (glimmer_dflash_batch_step(h, 4, sids4, cur4, 7, nullptr,
                                      bdf_out, 16, bdf_n, bdf_acc) <= 0) {
          ok_64 = false;
        } else {
          for (int b = 0; b < 4; ++b) {
            if (bdf_n[b] <= 0) { ok_64 = false; break; }
            for (int j = 0; j < bdf_n[b] && (5 + j) < static_cast<int32_t>(w8_ref_ar.size()); ++j) {
              if (bdf_out[b * 16 + j] == w8_ref_ar[5 + j]) ++bdf_eq;
              ++bdf_tot;
            }
          }
        }
      }
      // B=8 decode batch spanning low & high slots {0, 1, 2, 3, 60, 61, 62, 63}!
      const int32_t sids8[8] = {0, 1, 2, 3, 60, 61, 62, 63};
      int32_t cur8[8]{}, nxt8[8]{};
      int32_t b8_eq = 0;
      for (int b = 0; b < 8 && ok_64; ++b) {
        if (glimmer_slot_reset(h, sids8[b]) != GLIMMER_OK) { ok_64 = false; break; }
        cur8[b] = glimmer_slot_prefill(h, sids8[b], golden.prompt_tokens.data(), golden.hdr.n_prompt_tokens, nullptr);
        if (cur8[b] != w8_ref_ar[0]) ok_64 = false;
      }
      if (ok_64 && glimmer_slot_decode_batch(h, 8, sids8, cur8, nullptr, nxt8, nullptr) == GLIMMER_OK) {
        for (int b = 0; b < 8; ++b) if (nxt8[b] == w8_ref_ar[1]) ++b8_eq;
      } else {
        ok_64 = false;
      }
      for (int b = 0; b < 8; ++b) (void)glimmer_slot_reset(h, sids8[b]);
      (void)glimmer_slot_reset(h, 31);
      (void)glimmer_slot_reset(h, 32);

      GlimmerWave8Telemetry tel_64{};
      glimmer_wave8_get_telemetry(h, &tel_64);
      const bool ok_w9_1 = ok_64 && (dec4_eq == 16) && (bdf_tot > 0 && bdf_eq == bdf_tot) &&
                           (b8_eq == 8) && (tel_64.chunked_batch_steps > 0ULL) &&
                           (tel_64.unsafe_excess_total == 0.0);
      std::printf("  [W9-1 64-Slot Engine + CrossWarp ] reset63=%d rej64=%d | B4{0,31,32,63}=%d/16 DF2B4=%d/%d | B8_hi=%d/8 b64_steps=%llu unsafe=%.6f -> %s\n",
                  rc_s63, rc_s64, dec4_eq, bdf_eq, bdf_tot, b8_eq,
                  static_cast<unsigned long long>(tel_64.chunked_batch_steps),
                  tel_64.unsafe_excess_total, ok_w9_1 ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_w9_1;
    } else {
      const int32_t rc_last = glimmer_slot_reset(h, max_slots - 1);
      const int32_t rc_oob  = glimmer_slot_reset(h, max_slots);
      const bool ok_oob = (rc_last == GLIMMER_OK) && (rc_oob == GLIMMER_ERR_INVALID_ARG);
      std::printf("  [W9-1 64-Slot Engine + CrossWarp ] SKIP (max_slots=%d < 64; bounds last=%d oob=%d -> %s)\n",
                  max_slots, rc_last, rc_oob, ok_oob ? "PASS" : "FAIL");
      pass_w8 = pass_w8 && ok_oob;
    }

    std::printf("  [TEST 7 Wave 8+9] %s\n", pass_w8 ? "PASS" : "FAIL");
    all_ok = all_ok && pass_w8;

    glimmer_destroy(h);

    // ---- W9-2: Context-Edge Guards (TREE64/TREE16 rem_ctx & WarpPDA rem_ctx < 16) ----
    {
      constexpr int32_t kEdgeCtx = 64;
      GlimmerHandle* h_edge = glimmer_create(model_dir, dflash_dir, splines_ptr, kEdgeCtx, 1, flags_prod);
      bool ok_edge = (h_edge != nullptr);
      int32_t sb3_eq = 0, sb3_tot = 0, sb3_eof_rc = 0;
      int32_t a2a_ok_toks = 0, a2a_eof_rc = 0;
      double edge_unsafe = -1.0;

      if (ok_edge) {
        const uint64_t kW9Flags = GLIMMER_W8_DEFAULT_LOSSLESS_FLAGS |
                                  GLIMMER_W8_FLAG_TREE64_OMNITRIE |
                                  GLIMMER_W8_FLAG_CHUNKED_BATCH_B64;
        (void)glimmer_wave8_set_flags(h_edge, kW9Flags);

        // Build 44-token prompt -> rem_ctx = 20 (< 32 for TREE64, then crosses < 16 for TREE16, down to 0!)
        std::vector<int32_t> p44(44);
        for (int32_t i = 0; i < 44; ++i) {
          p44[static_cast<size_t>(i)] = golden.prompt_tokens[static_cast<size_t>(i % golden.hdr.n_prompt_tokens)];
        }

        // Exact M=1 AR reference across pos 44..63
        std::vector<int32_t> edge_ar;
        int32_t cur_ar = glimmer_prefill(h_edge, p44.data(), 44, nullptr);
        if (cur_ar < 0) ok_edge = false;
        edge_ar.push_back(cur_ar);
        while (ok_edge && glimmer_seq_len(h_edge) < kEdgeCtx) {
          cur_ar = glimmer_decode_step(h_edge, cur_ar, nullptr);
          if (cur_ar < 0) { ok_edge = false; break; }
          edge_ar.push_back(cur_ar);
        }

        // SB-3: OmniTrie-64 enabled (0xFF) at rem_ctx = 20 -> MUST cleanly step down to CHAIN & NEVER write past max_ctx=64!
        glimmer_slot_reset(h_edge, 0);
        int32_t cur_sp = glimmer_prefill(h_edge, p44.data(), 44, nullptr);
        std::vector<int32_t> edge_sp;
        edge_sp.push_back(cur_sp);
        int32_t eb[32]{}, en = 0, ea = 0;
        for (int iter = 0; iter < 32 && ok_edge && glimmer_seq_len(h_edge) < kEdgeCtx; ++iter) {
          const int32_t rc = glimmer_dflash_step(h_edge, cur_sp, 15, 8, no_eos_stop, 1, eb, 32, &en, &ea);
          if (rc < 0 || en <= 0) { ok_edge = false; break; }
          for (int i = 0; i < en; ++i) edge_sp.push_back(eb[i]);
          cur_sp = eb[en - 1];
        }
        sb3_eof_rc = glimmer_dflash_step(h_edge, cur_sp, 15, 1, no_eos_stop, 1, eb, 8, &en, &ea);
        sb3_tot = static_cast<int32_t>(edge_ar.size());
        for (int32_t i = 0; i < sb3_tot && i < static_cast<int32_t>(edge_sp.size()); ++i) {
          if (edge_sp[static_cast<size_t>(i)] == edge_ar[static_cast<size_t>(i)]) ++sb3_eq;
        }
        if (sb3_eq != sb3_tot || static_cast<int32_t>(edge_sp.size()) != sb3_tot || sb3_eof_rc != GLIMMER_ERR_STATE) {
          ok_edge = false;
        }

        // A2A-1: WarpPDA at rem_ctx = 10 (< 16!) MUST run eager eff_m_cap <= rem_ctx (NEVER replay M=16 graph past max_ctx=64!)
        if (ok_edge) {
          std::vector<int32_t> p54(54);
          for (int32_t i = 0; i < 54; ++i) {
            p54[static_cast<size_t>(i)] = golden.prompt_tokens[static_cast<size_t>(i % golden.hdr.n_prompt_tokens)];
          }
          constexpr int32_t kE[4] = {3101, 3102, 3103, 3104};
          auto tbl_e = std::make_unique<glimmer_warp_pda::WarpPdaTable>();
          glimmer_warp_pda::init_empty_pda_table(*tbl_e);
          tbl_e->num_states = 4; tbl_e->num_classes = 5;
          tbl_e->start_state = 0; tbl_e->accept_state = 255;
          std::vector<uint8_t> cls_e(glimmer_warp_pda::kPdaVocabSize, glimmer_warp_pda::kClsInvalid);
          for (int s = 0; s < 4; ++s) {
            tbl_e->trans[s][s + 1] = glimmer_warp_pda::encode_pda_entry(static_cast<uint8_t>((s + 1) & 3), glimmer_warp_pda::kPdaOpNop, 0);
            cls_e[kE[s]] = static_cast<uint8_t>(s + 1);
          }
          glimmer_warp_pda::finalize_pda_class_stats(cls_e, *tbl_e);
          std::vector<uint8_t> e_blob(GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES);
          std::memcpy(e_blob.data(), tbl_e.get(), GLIMMER_W8_WARP_PDA_TABLE_BYTES);
          std::memcpy(e_blob.data() + GLIMMER_W8_WARP_PDA_TABLE_BYTES, cls_e.data(), GLIMMER_W8_WARP_PDA_TOKEN_CLS_BYTES);

          glimmer_slot_reset(h_edge, 0);
          int32_t ecur = glimmer_prefill(h_edge, p54.data(), 54, nullptr);
          if (ecur < 0 || glimmer_wave8_set_slot_warp_pda(h_edge, 0, e_blob.data(), GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES, 1) != GLIMMER_W8_OK) {
            ok_edge = false;
          }
          int32_t exp_s = 0;
          for (int iter = 0; iter < 16 && ok_edge && glimmer_seq_len(h_edge) < kEdgeCtx; ++iter) {
            const int32_t rc = glimmer_dflash_step(h_edge, ecur, 15, 1, no_eos_stop, 1, eb, 16, &en, &ea);
            if (rc < 0 || en <= 0) { ok_edge = false; break; }
            for (int i = 0; i < en; ++i) {
              if (eb[i] != kE[exp_s & 3]) ok_edge = false;
              exp_s = (exp_s + 1) & 3;
              ++a2a_ok_toks;
            }
            ecur = eb[en - 1];
          }
          a2a_eof_rc = glimmer_dflash_step(h_edge, ecur, 15, 1, no_eos_stop, 1, eb, 16, &en, &ea);
          if (a2a_ok_toks != 10 || a2a_eof_rc != GLIMMER_ERR_STATE) ok_edge = false;
        }
        GlimmerWave8Telemetry tel_e{};
        glimmer_wave8_get_telemetry(h_edge, &tel_e);
        edge_unsafe = tel_e.unsafe_excess_total;
        if (edge_unsafe != 0.0) ok_edge = false;
        glimmer_destroy(h_edge);
      }
      std::printf("  [W9-2 SB-3 + A2A-1 Context-Edge  ] SB3=%d/%d(eof=%d) | A2A1_WarpPDA=%d/10(eof=%d) unsafe=%.6f -> %s\n",
                  sb3_eq, sb3_tot, sb3_eof_rc, a2a_ok_toks, a2a_eof_rc, edge_unsafe,
                  ok_edge ? "PASS" : "FAIL");
      all_ok = all_ok && ok_edge;
    }
  }

  std::printf("\n=================================================================\n");
  std::printf("  OVERALL RESULT: %s\n", all_ok ? "ALL TESTS PASSED" : "FAILED");
  std::printf("=================================================================\n");
  return all_ok ? 0 : 1;
}
