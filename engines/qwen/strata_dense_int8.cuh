// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// [W6-C] Opt-In BF16-Matched INT8 Dense + INT8 lm_head Sidecar Loader (SI8D v1)
//
// Activated strictly via STRATA_DENSE_INT8=<path> (default OFF -> 0 bytes VRAM, 0 behavior change).
// Loads GGML_Q8_0 (block-32, 34 B/block: fp16 scale + int8[32]) BF16-matched dense trunk and/or
// lm_head overrides into ONE contiguous GPU buffer (d_dense_int8_buf) BEFORE LM-P6 / DENSE-P6
// repacking and CUDA graph warmup, while preserving Planar-P6 NVFP4 routed MoE experts and
// Planar-P5 BF16 Hyper-Connections / routers untouched!
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <sys/stat.h>

#ifdef STRATA_GPU
#ifdef STRATA_HIP_AMD
#include "strata_gpu_compat.cuh"
#else
#include <cuda_runtime.h>
#endif
#endif

namespace strata {

static constexpr char     kSi8dMagic[4]        = {'S', 'I', '8', 'D'};
static constexpr uint32_t kSi8dVersion         = 1u;
static constexpr uint32_t kSi8dQtypeQ8_0       = 8u;
static constexpr uint32_t kSi8dFlagHasLmHead   = 1u << 0;
static constexpr uint32_t kSi8dFlagHasDense    = 1u << 1;
static constexpr uint32_t kSi8dMaxTensors      = 65536u;

static inline uint64_t si8d_align64(uint64_t x) { return (x + 63ULL) & ~63ULL; }
static inline size_t   si8d_align256(size_t x)  { return (x + 255ULL) & ~size_t(255ULL); }
static inline uint32_t si8d_q8_0_row_bytes(uint32_t cols) { return (cols / 32u) * 34u; }

// 64-byte aligned, little-endian SI8D v1 binary header
struct Si8dHeader {
  char     magic[4];            // "SI8D"
  uint32_t version;             // 1
  uint32_t n_tensors;           // number of Si8dEntry directory records
  uint32_t qtype;               // 8 (GGML_Q8_0)
  uint32_t flags;               // bit 0 = has_lm_head, bit 1 = has_dense_trunk
  uint32_t reserved0;           // 0 (8-byte alignment pad before total_payload_bytes)
  uint64_t total_payload_bytes; // payload bytes from align64(64 + n_tensors * 96) to EOF
  uint8_t  reserved[32];        // zero padding to 64 bytes
};
static_assert(sizeof(Si8dHeader) == 64, "Si8dHeader must be exactly 64 bytes");

// 96-byte little-endian directory entry
struct Si8dEntry {
  char     name[64];     // null-terminated canonical Strata tensor key
  uint32_t rows;         // output rows
  uint32_t cols;         // input cols (must be multiple of 32)
  uint32_t qtype;        // 8 (GGML_Q8_0)
  uint32_t row_bytes;    // (cols / 32) * 34
  uint64_t data_offset;  // 64-byte-aligned byte offset from start of file
  uint64_t data_bytes;   // rows * row_bytes
};
static_assert(sizeof(Si8dEntry) == 96, "Si8dEntry must be exactly 96 bytes");

enum Si8dTargetKind : int32_t {
  SI8D_TARGET_UNKNOWN    = 0,
  SI8D_TARGET_LM_HEAD    = 1,
  SI8D_TARGET_SSM_QKV    = 2,
  SI8D_TARGET_SSM_GATE   = 3,
  SI8D_TARGET_SSM_BETA   = 4,
  SI8D_TARGET_SSM_ALPHA  = 5,
  SI8D_TARGET_SSM_OUT    = 6,
  SI8D_TARGET_ATTN_Q     = 7,
  SI8D_TARGET_ATTN_K     = 8,
  SI8D_TARGET_ATTN_V     = 9,
  SI8D_TARGET_ATTN_O     = 10,
  SI8D_TARGET_SHEXP_GATE = 11,
  SI8D_TARGET_SHEXP_UP   = 12,
  SI8D_TARGET_SHEXP_DOWN = 13,
  SI8D_TARGET_PLE_KEY    = 14,
  SI8D_TARGET_PLE_VALUE  = 15,
  SI8D_TARGET_QSA_QK     = 16,
};

// Map canonical Strata tensor key (and manifest.json field aliases) to (layer_idx, target_kind).
// Explicitly rejects routed MoE experts, norms, routers, HC BF16 matrices, GDN scalars, and PLE n-gram table.
static inline bool si8d_resolve_target_key(const char* name, int32_t& out_layer, Si8dTargetKind& out_kind) {
  out_layer = -1;
  out_kind  = SI8D_TARGET_UNKNOWN;
  if (!name || !name[0]) return false;

  if (strcmp(name, "lm_head.weight") == 0 || strcmp(name, "lm_head") == 0 ||
      strcmp(name, "output.weight") == 0) {
    out_layer = -1;
    out_kind  = SI8D_TARGET_LM_HEAD;
    return true;
  }

  if (strncmp(name, "blk.", 4) != 0) return false;
  const char* p = name + 4;
  if (*p < '0' || *p > '9') return false;
  int32_t il = 0;
  while (*p >= '0' && *p <= '9') {
    if (il > 10000) return false;
    il = il * 10 + (*p - '0');
    ++p;
  }
  if (*p != '.') return false;
  ++p;

  auto match_key = [&](const char* a, const char* b = nullptr, const char* c = nullptr) -> bool {
    if (strcmp(p, a) == 0) return true;
    if (b && strcmp(p, b) == 0) return true;
    if (c && strcmp(p, c) == 0) return true;
    return false;
  };

  if (match_key("attn_qkv.weight", "ssm_qkv.weight", "ssm_qkv")) {
    out_layer = il; out_kind = SI8D_TARGET_SSM_QKV; return true;
  }
  if (match_key("attn_gate.weight", "ssm_gate.weight", "ssm_gate")) {
    out_layer = il; out_kind = SI8D_TARGET_SSM_GATE; return true;
  }
  if (match_key("ssm_beta.weight", "ssm_beta")) {
    out_layer = il; out_kind = SI8D_TARGET_SSM_BETA; return true;
  }
  if (match_key("ssm_alpha.weight", "ssm_alpha")) {
    out_layer = il; out_kind = SI8D_TARGET_SSM_ALPHA; return true;
  }
  if (match_key("ssm_out.weight", "ssm_out")) {
    out_layer = il; out_kind = SI8D_TARGET_SSM_OUT; return true;
  }
  if (match_key("attn_q.weight", "attn_q")) {
    out_layer = il; out_kind = SI8D_TARGET_ATTN_Q; return true;
  }
  if (match_key("attn_k.weight", "attn_k")) {
    out_layer = il; out_kind = SI8D_TARGET_ATTN_K; return true;
  }
  if (match_key("attn_v.weight", "attn_v")) {
    out_layer = il; out_kind = SI8D_TARGET_ATTN_V; return true;
  }
  if (match_key("attn_output.weight", "attn_o.weight", "attn_o")) {
    out_layer = il; out_kind = SI8D_TARGET_ATTN_O; return true;
  }
  if (match_key("ffn_gate_shexp.weight", "ffn_gate_shexp")) {
    out_layer = il; out_kind = SI8D_TARGET_SHEXP_GATE; return true;
  }
  if (match_key("ffn_up_shexp.weight", "ffn_up_shexp")) {
    out_layer = il; out_kind = SI8D_TARGET_SHEXP_UP; return true;
  }
  if (match_key("ffn_down_shexp.weight", "ffn_down_shexp")) {
    out_layer = il; out_kind = SI8D_TARGET_SHEXP_DOWN; return true;
  }
  if (match_key("ple_key.weight", "ple_key", "ple_proj_down.weight")) {
    out_layer = il; out_kind = SI8D_TARGET_PLE_KEY; return true;
  }
  if (match_key("ple_value.weight", "ple_value", "ple_proj_up.weight")) {
    out_layer = il; out_kind = SI8D_TARGET_PLE_VALUE; return true;
  }
  if (match_key("qsa_qk.weight", "qsa_qk")) {
    out_layer = il; out_kind = SI8D_TARGET_QSA_QK; return true;
  }
  return false;
}

// Parse & strictly validate SI8D v1 header + directory from an open FILE*.
static inline bool si8d_parse_header_and_dir(
    FILE* fp, uint64_t file_size,
    Si8dHeader& hdr_out, std::vector<Si8dEntry>& entries_out,
    std::string* err_out = nullptr) {
  auto fail = [&](const std::string& msg) -> bool {
    if (err_out) *err_out = msg;
    return false;
  };
  entries_out.clear();
  memset(&hdr_out, 0, sizeof(hdr_out));
  if (!fp) return fail("null file handle");
  if (file_size < sizeof(Si8dHeader)) return fail("file smaller than 64-byte SI8D header");

  if (fseeko(fp, 0, SEEK_SET) != 0) return fail("fseeko(0) failed");
  if (fread(&hdr_out, 1, sizeof(Si8dHeader), fp) != sizeof(Si8dHeader)) {
    return fail("failed to read 64-byte SI8D header");
  }
  if (memcmp(hdr_out.magic, kSi8dMagic, 4) != 0) {
    return fail("invalid SI8D magic (expected \"SI8D\")");
  }
  if (hdr_out.version != kSi8dVersion) {
    return fail("unsupported SI8D version " + std::to_string(hdr_out.version));
  }
  if (hdr_out.qtype != kSi8dQtypeQ8_0) {
    return fail("unsupported SI8D qtype " + std::to_string(hdr_out.qtype) + " (expected 8 = GGML_Q8_0)");
  }
  if (hdr_out.n_tensors == 0u || hdr_out.n_tensors > kSi8dMaxTensors) {
    return fail("invalid SI8D n_tensors " + std::to_string(hdr_out.n_tensors));
  }

  const uint64_t dir_bytes = static_cast<uint64_t>(hdr_out.n_tensors) * sizeof(Si8dEntry);
  const uint64_t payload_base = si8d_align64(sizeof(Si8dHeader) + dir_bytes);
  if (payload_base > file_size) {
    return fail("SI8D directory exceeds file size");
  }
  if (hdr_out.total_payload_bytes > file_size - payload_base) {
    return fail("SI8D total_payload_bytes exceeds file size");
  }

  entries_out.resize(static_cast<size_t>(hdr_out.n_tensors));
  if (fread(entries_out.data(), sizeof(Si8dEntry), hdr_out.n_tensors, fp) != hdr_out.n_tensors) {
    entries_out.clear();
    return fail("failed to read SI8D directory entries");
  }

  for (uint32_t i = 0; i < hdr_out.n_tensors; ++i) {
    const Si8dEntry& e = entries_out[static_cast<size_t>(i)];
    if (strnlen(e.name, sizeof(e.name)) >= sizeof(e.name)) {
      entries_out.clear();
      return fail("SI8D entry " + std::to_string(i) + " name is not null-terminated");
    }
    if (e.qtype != kSi8dQtypeQ8_0) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " has unsupported qtype " + std::to_string(e.qtype));
    }
    if (e.rows == 0u || e.cols == 0u || (e.cols & 31u) != 0u) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " has invalid dims");
    }
    const uint32_t expect_rb = si8d_q8_0_row_bytes(e.cols);
    if (e.row_bytes != expect_rb) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " row_bytes mismatch");
    }
    const uint64_t expect_bytes = static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.row_bytes);
    if (e.data_bytes != expect_bytes) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " data_bytes mismatch");
    }
    if (e.data_offset < payload_base || (e.data_offset & 63ULL) != 0ULL) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " data_offset unaligned or inside header/dir");
    }
    if (e.data_bytes > file_size - e.data_offset) {
      entries_out.clear();
      return fail("SI8D entry " + std::string(e.name) + " payload out of bounds");
    }
  }
  return true;
}

// Standalone host GGML_Q8_0 row dequantizer (fp16 scale + int8[32], 34 B/block) for verification/tests.
static inline float si8d_fp16_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp  = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
      uint32_t fb = 0u;
      memcpy(&fb, &f, sizeof(fb));
      bits = sign | fb;
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  memcpy(&out, &bits, sizeof(out));
  return out;
}

static inline void si8d_dequant_q8_0_row(const uint8_t* src, float* dst, uint32_t cols) {
  const uint32_t nb = cols >> 5;
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* bp = src + static_cast<size_t>(b) * 34u;
    uint16_t h = 0u;
    memcpy(&h, bp, sizeof(h));
    const float d = si8d_fp16_to_f32(h);
    const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
    float* o = dst + static_cast<size_t>(b) * 32u;
    for (uint32_t j = 0; j < 32u; ++j) {
      o[j] = static_cast<float>(qs[j]) * d;
    }
  }
}

struct StrataDenseInt8State {
  static constexpr int32_t kQtypeF32   = 0;
  static constexpr int32_t kQtypeF16   = 1;
  static constexpr int32_t kQtypeQ8_0  = 8;
  static constexpr int32_t kQtypeBF16  = 30;
  static constexpr int32_t kQtypeNVFP4 = 40;

  bool     loaded          = false;
  int32_t  n_tensors       = 0;
  int64_t  vram_bytes      = 0;
  uint32_t flags           = 0u;
  bool     has_lm_head     = false;
  bool     has_dense_trunk = false;
#ifdef STRATA_GPU
  uint8_t* d_dense_int8_buf = nullptr;
#endif
  std::vector<uint8_t> h_dense_int8_buf;

  struct PendingQsa {
    int32_t        layer_idx = -1;
    int32_t        rows      = 0;
    int32_t        cols      = 0;
    int32_t        row_bytes = 0;
    const uint8_t* ptr       = nullptr;
  };
  std::vector<PendingQsa> pending_qsa;

  void cleanup() {
#ifdef STRATA_GPU
    if (d_dense_int8_buf) {
      cudaFree(d_dense_int8_buf);
      d_dense_int8_buf = nullptr;
    }
#endif
    h_dense_int8_buf.clear();
    h_dense_int8_buf.shrink_to_fit();
    pending_qsa.clear();
    loaded          = false;
    n_tensors       = 0;
    vram_bytes      = 0;
    flags           = 0u;
    has_lm_head     = false;
    has_dense_trunk = false;
  }

  template <typename MatT>
  static inline void apply_desc_override(MatT& m, const uint8_t* ptr, int32_t row_bytes) {
    m.ptr                = ptr;
    m.qtype              = kQtypeQ8_0;
    m.row_bytes          = row_bytes;
    m.uniform_s2         = 0.0f;
    m.q8_prefill_ptr     = nullptr;
    m.q8_prefill_rb      = 0;
    m.q8_prefill_i4h_blk = 0;
    m.p6_exp_s2          = nullptr;
    m.p6_exp_base_off    = nullptr;
    m.p6_dense_base_off  = 0u;
    m.p6_dense_active    = 0u;
    m.p5_bf16_active     = 0u;
    m.p5_bf16_per_row    = 0u;
    m.p5_bf16_base_exp   = 0u;
  }

  // Load SI8D v1 sidecar into Qwen38Engine right after body matrices are loaded
  // and BEFORE LM-P6 / DENSE-P6 repacking and CUDA graph warmup.
  template <typename EngineT>
  bool load_into_engine(EngineT* eng, const char* path) {
    if (!eng || !path || !path[0]) return false;
    cleanup();

    FILE* fp = fopen(path, "rb");
    if (!fp) {
      fprintf(stderr, "[STRATA-DENSE-INT8] Error: failed to open SI8D file '%s'\n", path);
      return false;
    }
    struct stat st{};
    if (fstat(fileno(fp), &st) != 0 || st.st_size <= 0) {
      fprintf(stderr, "[STRATA-DENSE-INT8] Error: failed to stat SI8D file '%s'\n", path);
      fclose(fp);
      return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(st.st_size);

    Si8dHeader hdr{};
    std::vector<Si8dEntry> entries;
    std::string parse_err;
    if (!si8d_parse_header_and_dir(fp, file_size, hdr, entries, &parse_err)) {
      fprintf(stderr, "[STRATA-DENSE-INT8] Error: invalid SI8D '%s': %s\n", path, parse_err.c_str());
      fclose(fp);
      return false;
    }

    using MatT = decltype(eng->lm_head);
    struct MatchItem {
      const Si8dEntry* entry      = nullptr;
      MatT*            target     = nullptr;
      Si8dTargetKind   kind       = SI8D_TARGET_UNKNOWN;
      int32_t          layer_idx  = -1;
      size_t           buf_off    = 0u;
    };

    std::vector<MatchItem> matches;
    matches.reserve(entries.size());
    size_t total_buf_bytes = 0u;
    int32_t skipped_high_prec = 0;
    int32_t skipped_mismatch  = 0;

    auto is_higher_prec = [](int32_t qt) -> bool {
      return qt == kQtypeBF16 || qt == kQtypeF16 || qt == kQtypeF32;
    };

    for (const Si8dEntry& e : entries) {
      int32_t il = -1;
      Si8dTargetKind kind = SI8D_TARGET_UNKNOWN;
      if (!si8d_resolve_target_key(e.name, il, kind)) {
        ++skipped_mismatch;
        continue;
      }

      if (kind == SI8D_TARGET_QSA_QK) {
        if (il < 0 || il >= eng->cfg.n_layers || !eng->layers[static_cast<size_t>(il)].is_full ||
            e.cols != static_cast<uint32_t>(eng->cfg.hidden)) {
          ++skipped_mismatch;
          continue;
        }
        const size_t off = total_buf_bytes;
        total_buf_bytes = si8d_align256(total_buf_bytes + static_cast<size_t>(e.data_bytes));
        matches.push_back({&e, nullptr, kind, il, off});
        continue;
      }

      MatT* target = nullptr;
      if (kind == SI8D_TARGET_LM_HEAD) {
        target = &eng->lm_head;
      } else {
        if (il < 0 || il >= eng->cfg.n_layers) {
          ++skipped_mismatch;
          continue;
        }
        auto& L = eng->layers[static_cast<size_t>(il)];
        switch (kind) {
          case SI8D_TARGET_SSM_QKV:    if (!L.is_full) target = &L.ssm_qkv; break;
          case SI8D_TARGET_SSM_GATE:   if (!L.is_full) target = &L.ssm_gate; break;
          case SI8D_TARGET_SSM_BETA:   if (!L.is_full) target = &L.ssm_beta; break;
          case SI8D_TARGET_SSM_ALPHA:  if (!L.is_full) target = &L.ssm_alpha; break;
          case SI8D_TARGET_SSM_OUT:    if (!L.is_full) target = &L.ssm_out; break;
          case SI8D_TARGET_ATTN_Q:     if (L.is_full)  target = &L.attn_q; break;
          case SI8D_TARGET_ATTN_K:     if (L.is_full)  target = &L.attn_k; break;
          case SI8D_TARGET_ATTN_V:     if (L.is_full)  target = &L.attn_v; break;
          case SI8D_TARGET_ATTN_O:     if (L.is_full)  target = &L.attn_o; break;
          case SI8D_TARGET_SHEXP_GATE: target = &L.ffn_gate_shexp; break;
          case SI8D_TARGET_SHEXP_UP:   target = &L.ffn_up_shexp; break;
          case SI8D_TARGET_SHEXP_DOWN: target = &L.ffn_down_shexp; break;
          case SI8D_TARGET_PLE_KEY:    if (L.is_ple)   target = &L.ple_key; break;
          case SI8D_TARGET_PLE_VALUE:  if (L.is_ple)   target = &L.ple_value; break;
          default: break;
        }
      }

      if (!target || target->ptr == nullptr) {
        ++skipped_mismatch;
        continue;
      }
      if (is_higher_prec(target->qtype)) {
        // Never downgrade BF16/F16/F32 tensors (e.g. BF16 ssm_beta/alpha or BF16 lm_head) to Q8_0.
        ++skipped_high_prec;
        continue;
      }
      if (static_cast<uint32_t>(target->rows) != e.rows ||
          static_cast<uint32_t>(target->cols) != e.cols) {
        fprintf(stderr, "[STRATA-DENSE-INT8] Warning: shape mismatch for %s (engine=%dx%d, si8=%ux%u); skipping\n",
                e.name, target->rows, target->cols, e.rows, e.cols);
        ++skipped_mismatch;
        continue;
      }

      const size_t off = total_buf_bytes;
      total_buf_bytes = si8d_align256(total_buf_bytes + static_cast<size_t>(e.data_bytes));
      matches.push_back({&e, target, kind, il, off});
    }

    if (matches.empty() || total_buf_bytes == 0u) {
      fprintf(stderr, "[STRATA-DENSE-INT8] Warning: 0 eligible tensors matched in '%s' (high_prec_kept=%d, skipped=%d)\n",
              path, skipped_high_prec, skipped_mismatch);
      fclose(fp);
      return false;
    }

    uint8_t* dst_base = nullptr;
    const bool use_gpu = (eng->cfg.use_cuda != 0);
#ifdef STRATA_GPU
    if (use_gpu) {
      cudaError_t err = cudaMalloc(&d_dense_int8_buf, total_buf_bytes);
      if (err != cudaSuccess) {
        fprintf(stderr, "[STRATA-DENSE-INT8] Error: cudaMalloc(%.2f MiB) failed: %s\n",
                static_cast<double>(total_buf_bytes) / (1024.0 * 1024.0), cudaGetErrorString(err));
        fclose(fp);
        cleanup();
        return false;
      }
      dst_base = d_dense_int8_buf;
    }
#endif
    if (!use_gpu) {
      h_dense_int8_buf.resize(total_buf_bytes);
      dst_base = h_dense_int8_buf.data();
    }

    bool io_ok = true;
#ifdef STRATA_GPU
    if (use_gpu) {
      constexpr size_t kStageBytes = 16ULL * 1024ULL * 1024ULL;
      size_t max_t_bytes = 0u;
      for (const auto& m : matches) {
        if (m.entry->data_bytes > max_t_bytes) max_t_bytes = static_cast<size_t>(m.entry->data_bytes);
      }
      const size_t stage_cap = std::min<size_t>(kStageBytes, std::max<size_t>(4096u, max_t_bytes));
      uint8_t* h_stage = nullptr;
      bool stage_pinned = false;
      std::vector<uint8_t> h_stage_vec;
      if (cudaMallocHost(&h_stage, stage_cap) == cudaSuccess) {
        stage_pinned = true;
      } else {
        h_stage_vec.resize(stage_cap);
        h_stage = h_stage_vec.data();
      }

      for (const auto& m : matches) {
        const Si8dEntry& e = *m.entry;
        if (fseeko(fp, static_cast<off_t>(e.data_offset), SEEK_SET) != 0) {
          io_ok = false;
          break;
        }
        uint64_t rem = e.data_bytes;
        uint64_t pos = 0u;
        while (rem > 0u) {
          const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, static_cast<uint64_t>(stage_cap)));
          if (fread(h_stage, 1, chunk, fp) != chunk) {
            io_ok = false;
            break;
          }
          if (cudaMemcpyAsync(d_dense_int8_buf + m.buf_off + pos, h_stage, chunk,
                              cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
              cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            io_ok = false;
            break;
          }
          pos += chunk;
          rem -= chunk;
        }
        if (!io_ok) break;
      }
      if (stage_pinned) cudaFreeHost(h_stage);
    }
#endif
    if (!use_gpu) {
      for (const auto& m : matches) {
        const Si8dEntry& e = *m.entry;
        if (fseeko(fp, static_cast<off_t>(e.data_offset), SEEK_SET) != 0 ||
            fread(dst_base + m.buf_off, 1, static_cast<size_t>(e.data_bytes), fp) != static_cast<size_t>(e.data_bytes)) {
          io_ok = false;
          break;
        }
      }
    }
    fclose(fp);

    if (!io_ok) {
      fprintf(stderr, "[STRATA-DENSE-INT8] Error: I/O or H2D upload failed while reading '%s'\n", path);
      cleanup();
      return false;
    }

    // Commit descriptor overrides atomically after all bytes are uploaded!
    bool matched_head  = false;
    bool matched_trunk = false;
    int32_t applied_count = 0;

    for (const auto& m : matches) {
      const Si8dEntry& e = *m.entry;
      const uint8_t* ptr = dst_base + m.buf_off;
      if (m.kind == SI8D_TARGET_QSA_QK) {
        pending_qsa.push_back({m.layer_idx, static_cast<int32_t>(e.rows), static_cast<int32_t>(e.cols),
                               static_cast<int32_t>(e.row_bytes), ptr});
        matched_trunk = true;
        ++applied_count;
        continue;
      }
      if (m.kind == SI8D_TARGET_LM_HEAD) {
        // Preserve original NVFP4 lm_head (owned by d_backbone, 0 extra VRAM!) as fast draft head
        // for DFlash2 / MTP drafting while target decode & verification execute exact GGML_Q8_0!
        if (eng->lm_head.qtype == kQtypeNVFP4 && eng->lm_head.ptr != nullptr &&
            eng->lm_head_mtp_nvfp4.ptr == nullptr) {
          eng->lm_head_mtp_nvfp4 = eng->lm_head;
        }
        matched_head = true;
      } else {
        matched_trunk = true;
      }
      apply_desc_override(*m.target, ptr, static_cast<int32_t>(e.row_bytes));
      ++applied_count;
    }

    loaded          = true;
    n_tensors       = applied_count;
    vram_bytes      = static_cast<int64_t>(total_buf_bytes);
    has_lm_head     = matched_head;
    has_dense_trunk = matched_trunk;
    flags           = (matched_head ? kSi8dFlagHasLmHead : 0u) |
                      (matched_trunk ? kSi8dFlagHasDense : 0u);

    fprintf(stderr,
            "[STRATA-DENSE-INT8] Loaded SI8D v1 (%s): %d tensors (%.2f MiB Q8_0, head=%d, trunk=%d)\n",
            path, n_tensors, static_cast<double>(vram_bytes) / (1024.0 * 1024.0),
            has_lm_head ? 1 : 0, has_dense_trunk ? 1 : 0);
    return true;
  }

  // Optional post-hook invoked right after qsa_indexer.bin initializes qsa_qk_proj[].
  // Replaces ONLY NVFP4 qsa_qk_proj tensors (never downgrades BF16!).
  template <typename EngineT>
  int32_t apply_pending_qsa(EngineT* eng) {
    if (!eng || pending_qsa.empty()) return 0;
    int32_t applied = 0;
    for (const auto& pq : pending_qsa) {
      if (pq.layer_idx < 0 || pq.layer_idx >= eng->cfg.n_layers) continue;
      const auto& L = eng->layers[static_cast<size_t>(pq.layer_idx)];
      if (!L.is_full) continue;
      const int32_t fi = L.state_index;
      if (fi < 0 || static_cast<size_t>(fi) >= eng->qsa_qk_proj.size()) continue;
      auto& qm = eng->qsa_qk_proj[static_cast<size_t>(fi)];
      if (qm.qtype == kQtypeNVFP4 && qm.rows == pq.rows && qm.cols == pq.cols) {
        apply_desc_override(qm, pq.ptr, pq.row_bytes);
        ++applied;
      }
    }
    return applied;
  }
};

}  // namespace strata
