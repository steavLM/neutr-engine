// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#pragma once
// =============================================================================
// strata_glimmer_prov_bias.cuh — Opt-In F6-v2 / O3 5- or 6-Tag Frozen-Base
//   Efference-Copy Provenance Logit Bias (Default-OFF, 0 B when disabled)
//
// Canonical 6 provenance tag IDs (uint8_t, 3 bits, kProvTagMask = 0x07u):
//   0 = PROV_SYSTEM              (system / user / trusted framing)
//   1 = PROV_VERIFIED_TOOL       (authenticated / sandboxed tool output)
//   2 = PROV_UNTRUSTED_EXTERNAL  (raw external / web / RAG content)
//   3 = PROV_PRIOR_SELF          (historical assistant turns prior to boundary)
//   4 = PROV_CURRENT_SELF        (active turn tokens / newly decoded tokens)
//   5 = PROV_RECALLED_STALE_KV   (O3: recalled/compressed cold KV — Orbital/Sperling/NoPe-Gist)
//
// For Muse Glimmer 1.5 (52 layers x 32 Q heads x n_tags x 4 B):
//   - NEUTRPRV v1 (n_tags = 5): 33,280 bytes (32.5 KiB) FP32 payload (33,312 B file)
//   - NEUTRPRV v2 (n_tags = 6): 39,936 bytes (39.0 KiB) FP32 payload (39,968 B file)
// For Qwen3-8B (36 layers x 32 Q heads x 6 tags x 4 B):
//   - NEUTRPRV v2 (n_tags = 6): 27,648 bytes (27.0 KiB) FP32 payload (27,680 B file)
//
// Safety invariants:
//   - Strictly 0 B allocated and 0.0 logit diff when disabled / env var unset.
//   - Fail-closed :8085 lossless gate: non-empty STRATA_PROV_BIAS_PATH is
//     hard-rejected with PROV_ERR_FORBIDDEN_8085 (-8085) unless caller
//     explicitly passes is_lossless_8085 = false.
//   - Backwards-compatible fail-closed little-endian binary format ("NEUTRPRV"
//     magic, version = 1 with n_tags = 5 OR version = 2 with n_tags = 6, exact
//     shape + byte-length + IEEE CRC32 + finiteness check).
//   - Masked padding and +/-Inf causal masks remain strictly unmodified.
// =============================================================================

#if !defined(GLIMMER_PROV_HOST_ONLY) && (defined(__CUDACC__) || __has_include(<cuda_runtime.h>))
#define GLIMMER_PROV_HAS_CUDA 1
#include <cuda_runtime.h>
#define GLIMMER_PROV_HD __host__ __device__ __forceinline__
#else
#define GLIMMER_PROV_HAS_CUDA 0
#define GLIMMER_PROV_HD inline
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/stat.h>
#endif

#include "glimmer_config.h"
#include "../common/strata_env.h"

namespace glimmer_prov {

// =============================================================================
// 1. Canonical Constants, Provenance Tag Enum & Status Codes
// =============================================================================

enum ProvTag : uint8_t {
  PROV_SYSTEM             = 0u,
  PROV_VERIFIED_TOOL      = 1u,
  PROV_UNTRUSTED_EXTERNAL = 2u,
  PROV_PRIOR_SELF         = 3u,
  PROV_CURRENT_SELF       = 4u,
  PROV_RECALLED_STALE_KV  = 5u,
};

static constexpr int32_t     kNumProvTagsV1        = 5;
static constexpr int32_t     kNumProvTagsV2        = 6;
static constexpr int32_t     kMaxProvTags          = kNumProvTagsV2;  // 6
static constexpr int32_t     kNumProvTags          = kNumProvTagsV2;  // canonical v2 width (v1=5 also supported)
static constexpr uint8_t     kProvTagMask          = 0x07u;
static constexpr char        kProvMagic[8]         = {'N', 'E', 'U', 'T', 'R', 'P', 'R', 'V'};
static constexpr uint32_t    kProvFormatVersionV1  = 1u;
static constexpr uint32_t    kProvFormatVersionV2  = 2u;
static constexpr uint32_t    kProvFormatVersion    = kProvFormatVersionV2;
static constexpr uint32_t    kProvHeaderBytes      = 32u;
static constexpr int32_t     kDefaultGlimmerLayers = GLIMMER_NUM_LAYERS;  // 52
static constexpr int32_t     kDefaultGlimmerHeadsQ = GLIMMER_NUM_HEADS;   // 32
static constexpr float       kDefaultMaxAbsBias    = 16.0f;
static constexpr const char* kProvBiasEnvVar       = "STRATA_PROV_BIAS_PATH";

static_assert(kDefaultGlimmerLayers == 52, "Expected 52 layers for Muse Glimmer 1.5");
static_assert(kDefaultGlimmerHeadsQ == 32, "Expected 32 Q heads for Muse Glimmer 1.5");
static_assert(
    static_cast<size_t>(kDefaultGlimmerLayers) * kDefaultGlimmerHeadsQ * kNumProvTagsV1 * sizeof(float) == 33280u,
    "Glimmer 1.5 v1 5-tag provenance bias table must be 33,280 bytes (32.5 KiB)");
static_assert(
    static_cast<size_t>(kDefaultGlimmerLayers) * kDefaultGlimmerHeadsQ * kNumProvTagsV2 * sizeof(float) == 39936u,
    "Glimmer 1.5 v2 6-tag provenance bias table must be 39,936 bytes (39.0 KiB)");
static_assert(
    static_cast<size_t>(36) * kDefaultGlimmerHeadsQ * kNumProvTagsV2 * sizeof(float) == 27648u,
    "Qwen3-8B v2 6-tag provenance bias table must be 27,648 bytes (27.0 KiB)");

enum ProvStatus : int32_t {
  PROV_OK                 = 0,
  PROV_ERR_INVALID_ARG    = -1,
  PROV_ERR_IO             = -2,
  PROV_ERR_BAD_MAGIC      = -3,
  PROV_ERR_BAD_VERSION    = -4,
  PROV_ERR_BAD_FLAGS      = -5,
  PROV_ERR_SHAPE_MISMATCH = -6,
  PROV_ERR_SIZE_MISMATCH  = -7,
  PROV_ERR_CRC_MISMATCH   = -8,
  PROV_ERR_NON_FINITE     = -9,
  PROV_ERR_OUT_OF_RANGE   = -10,
  PROV_ERR_CUDA           = -11,
  PROV_ERR_OVERFLOW       = -12,
  PROV_ERR_FORBIDDEN_8085 = -8085,
};

inline const char* prov_status_str(int32_t rc) noexcept {
  switch (rc) {
    case PROV_OK:                 return "OK";
    case PROV_ERR_INVALID_ARG:    return "INVALID_ARG";
    case PROV_ERR_IO:             return "IO_ERROR";
    case PROV_ERR_BAD_MAGIC:      return "BAD_MAGIC";
    case PROV_ERR_BAD_VERSION:    return "BAD_VERSION";
    case PROV_ERR_BAD_FLAGS:      return "BAD_FLAGS";
    case PROV_ERR_SHAPE_MISMATCH: return "SHAPE_MISMATCH";
    case PROV_ERR_SIZE_MISMATCH:  return "SIZE_MISMATCH";
    case PROV_ERR_CRC_MISMATCH:   return "CRC_MISMATCH";
    case PROV_ERR_NON_FINITE:     return "NON_FINITE";
    case PROV_ERR_OUT_OF_RANGE:   return "OUT_OF_RANGE";
    case PROV_ERR_CUDA:           return "CUDA_ERROR";
    case PROV_ERR_OVERFLOW:       return "SIZE_OVERFLOW";
    case PROV_ERR_FORBIDDEN_8085: return "FORBIDDEN_ON_LOSSLESS_8085";
    default:                      return "UNKNOWN_ERROR";
  }
}

GLIMMER_PROV_HD bool is_supported_n_tags(int32_t n_tags) noexcept {
  return n_tags == kNumProvTagsV1 || n_tags == kNumProvTagsV2;
}

GLIMMER_PROV_HD bool is_valid_prov_tag(
    uint8_t tag,
    int32_t n_tags = kMaxProvTags) noexcept {
  return is_supported_n_tags(n_tags) && tag < static_cast<uint8_t>(n_tags);
}

// Fast-math-immune IEEE-754 +/-Inf predicate (1 instruction on GPU).
GLIMMER_PROV_HD bool is_f32_inf(float v) noexcept {
#if defined(__CUDA_ARCH__)
  return (__float_as_uint(v) & 0x7FFFFFFFu) == 0x7F800000u;
#else
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  return (bits & 0x7FFFFFFFu) == 0x7F800000u;
#endif
}

GLIMMER_PROV_HD float ld_f32_ro(const float* p) noexcept {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

GLIMMER_PROV_HD uint8_t ld_u8_ro(const uint8_t* p) noexcept {
#if defined(__CUDA_ARCH__)
  return __ldg(p);
#else
  return *p;
#endif
}

// =============================================================================
// 2. Binary File Format ("NEUTRPRV", 32-byte little-endian header + FP32 body)
// =============================================================================

struct alignas(4) ProvBiasFileHeader {
  char     magic[8];       // "NEUTRPRV"
  uint32_t version;        // 1 (n_tags == 5) or 2 (n_tags == 6)
  uint32_t n_layers;       // e.g. 52 for Muse Glimmer 1.5, 36 for Qwen3-8B
  uint32_t n_heads_q;      // e.g. 32 for Muse Glimmer 1.5 / Qwen3-8B
  uint32_t n_tags;         // 5 (v1) or 6 (v2)
  uint32_t flags;          // 0 (reserved; non-zero rejected fail-closed)
  uint32_t payload_crc32;  // IEEE 802.3 CRC32 over raw little-endian float32 payload
};
static_assert(sizeof(ProvBiasFileHeader) == kProvHeaderBytes,
              "ProvBiasFileHeader must be exactly 32 bytes");

struct ProvBiasLoadOptions {
  float max_abs_bias     = kDefaultMaxAbsBias;  // optional bound for enforce_range / clamp_range
  bool  enforce_range    = false;               // reject |v| > max_abs_bias fail-closed
  bool  clamp_range      = false;               // clamp finite v to [-max_abs_bias, +max_abs_bias]
  bool  is_lossless_8085 = true;                // fail-closed :8085 default
};

struct alignas(4) ProvSpan {
  int32_t start;
  int32_t len;
  uint8_t tag;
  uint8_t reserved[3];
};
static_assert(sizeof(ProvSpan) == 12, "ProvSpan must be exactly 12 bytes");

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline void write_u32_le(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline float read_f32_le(const uint8_t* p) noexcept {
  const uint32_t bits = read_u32_le(p);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

inline void write_f32_le(uint8_t* p, float v) noexcept {
  uint32_t bits = 0u;
  std::memcpy(&bits, &v, sizeof(bits));
  write_u32_le(p, bits);
}

inline uint32_t compute_crc32(const uint8_t* data, size_t nbytes) noexcept {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < nbytes; ++i) {
    crc ^= static_cast<uint32_t>(data[i]);
    for (int b = 0; b < 8; ++b) {
      const uint32_t mask = 0u - (crc & 1u);
      crc = (crc >> 1) ^ (0xEDB88320u & mask);
    }
  }
  return ~crc;
}

inline bool mul_u64_checked(uint64_t a, uint64_t b, uint64_t* out) noexcept {
  if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
  *out = a * b;
  return true;
}

inline int32_t validate_tier_env_gate(
    bool is_lossless_8085,
    const char* env_name = kProvBiasEnvVar) noexcept {
  if (is_lossless_8085 && strata_env_str(env_name, nullptr) != nullptr) {
    return PROV_ERR_FORBIDDEN_8085;
  }
  return PROV_OK;
}

inline int32_t write_prov_bias_file(
    const char* path,
    const float* data,
    int32_t n_layers,
    int32_t n_heads_q,
    int32_t n_tags = kNumProvTagsV2,
    uint32_t flags = 0u) noexcept {
  if (path == nullptr || path[0] == '\0' || data == nullptr ||
      n_layers <= 0 || n_heads_q <= 0 || !is_supported_n_tags(n_tags) || flags != 0u) {
    return PROV_ERR_INVALID_ARG;
  }
  const uint32_t version =
      (n_tags == kNumProvTagsV1) ? kProvFormatVersionV1 : kProvFormatVersionV2;
  uint64_t n_elems = 0u;
  uint64_t payload_bytes = 0u;
  if (!mul_u64_checked(static_cast<uint64_t>(n_layers), static_cast<uint64_t>(n_heads_q), &n_elems) ||
      !mul_u64_checked(n_elems, static_cast<uint64_t>(n_tags), &n_elems) ||
      !mul_u64_checked(n_elems, sizeof(float), &payload_bytes) ||
      payload_bytes > std::numeric_limits<size_t>::max()) {
    return PROV_ERR_OVERFLOW;
  }
  for (uint64_t i = 0; i < n_elems; ++i) {
    if (!std::isfinite(data[i])) return PROV_ERR_NON_FINITE;
  }

  std::vector<uint8_t> payload(static_cast<size_t>(payload_bytes));
  for (uint64_t i = 0; i < n_elems; ++i) {
    write_f32_le(payload.data() + i * 4u, data[i]);
  }
  const uint32_t crc = compute_crc32(payload.data(), payload.size());

  uint8_t hdr[kProvHeaderBytes]{};
  std::memcpy(hdr, kProvMagic, sizeof(kProvMagic));
  write_u32_le(hdr + 8,  version);
  write_u32_le(hdr + 12, static_cast<uint32_t>(n_layers));
  write_u32_le(hdr + 16, static_cast<uint32_t>(n_heads_q));
  write_u32_le(hdr + 20, static_cast<uint32_t>(n_tags));
  write_u32_le(hdr + 24, flags);
  write_u32_le(hdr + 28, crc);

  FILE* fp = std::fopen(path, "wb");
  if (fp == nullptr) return PROV_ERR_IO;
  const bool ok =
      (std::fwrite(hdr, 1, sizeof(hdr), fp) == sizeof(hdr)) &&
      (std::fwrite(payload.data(), 1, payload.size(), fp) == payload.size()) &&
      (std::fflush(fp) == 0);
  const int close_rc = std::fclose(fp);
  return (ok && close_rc == 0) ? PROV_OK : PROV_ERR_IO;
}

inline int32_t read_and_validate_prov_bias_file(
    const char* path,
    int32_t expected_layers,
    int32_t expected_heads_q,
    const ProvBiasLoadOptions& opts,
    std::vector<float>* out_bias,
    bool* out_all_zero,
    int32_t* out_n_tags = nullptr) {
  if (path == nullptr || path[0] == '\0' || out_bias == nullptr ||
      expected_layers <= 0 || expected_heads_q <= 0) {
    return PROV_ERR_INVALID_ARG;
  }
  if (opts.is_lossless_8085) {
    return PROV_ERR_FORBIDDEN_8085;
  }
  if (opts.enforce_range || opts.clamp_range) {
    if (!std::isfinite(opts.max_abs_bias) || opts.max_abs_bias <= 0.0f) {
      return PROV_ERR_INVALID_ARG;
    }
  }
  if (opts.enforce_range && opts.clamp_range) {
    return PROV_ERR_INVALID_ARG;
  }

#if defined(__unix__) || defined(__APPLE__)
  struct stat st{};
  if (::stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
    return PROV_ERR_IO;
  }
  if (st.st_size < 0) {
    return PROV_ERR_IO;
  }
  const uint64_t stat_size = static_cast<uint64_t>(st.st_size);
  if (stat_size < kProvHeaderBytes) {
    return PROV_ERR_SIZE_MISMATCH;
  }
#endif

  FILE* fp = std::fopen(path, "rb");
  if (fp == nullptr) return PROV_ERR_IO;

  uint8_t hdr[kProvHeaderBytes]{};
  if (std::fread(hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
    std::fclose(fp);
    return PROV_ERR_SIZE_MISMATCH;
  }

  if (std::memcmp(hdr, kProvMagic, sizeof(kProvMagic)) != 0) {
    std::fclose(fp);
    return PROV_ERR_BAD_MAGIC;
  }
  const uint32_t version   = read_u32_le(hdr + 8);
  const uint32_t n_layers  = read_u32_le(hdr + 12);
  const uint32_t n_heads_q = read_u32_le(hdr + 16);
  const uint32_t n_tags    = read_u32_le(hdr + 20);
  const uint32_t flags     = read_u32_le(hdr + 24);
  const uint32_t file_crc  = read_u32_le(hdr + 28);

  if (version != kProvFormatVersionV1 && version != kProvFormatVersionV2) {
    std::fclose(fp);
    return PROV_ERR_BAD_VERSION;
  }
  if (flags != 0u) {
    std::fclose(fp);
    return PROV_ERR_BAD_FLAGS;
  }
  const uint32_t expected_tags_for_ver =
      (version == kProvFormatVersionV1)
          ? static_cast<uint32_t>(kNumProvTagsV1)
          : static_cast<uint32_t>(kNumProvTagsV2);
  if (n_layers != static_cast<uint32_t>(expected_layers) ||
      n_heads_q != static_cast<uint32_t>(expected_heads_q) ||
      n_tags != expected_tags_for_ver) {
    std::fclose(fp);
    return PROV_ERR_SHAPE_MISMATCH;
  }

  uint64_t expected_elems = 0u;
  uint64_t expected_payload_bytes = 0u;
  uint64_t expected_file_bytes = 0u;
  if (!mul_u64_checked(static_cast<uint64_t>(expected_layers), static_cast<uint64_t>(expected_heads_q), &expected_elems) ||
      !mul_u64_checked(expected_elems, static_cast<uint64_t>(n_tags), &expected_elems) ||
      !mul_u64_checked(expected_elems, sizeof(float), &expected_payload_bytes) ||
      expected_payload_bytes > std::numeric_limits<uint64_t>::max() - kProvHeaderBytes) {
    std::fclose(fp);
    return PROV_ERR_OVERFLOW;
  }
  expected_file_bytes = kProvHeaderBytes + expected_payload_bytes;
  if (expected_payload_bytes > std::numeric_limits<size_t>::max()) {
    std::fclose(fp);
    return PROV_ERR_OVERFLOW;
  }

#if defined(__unix__) || defined(__APPLE__)
  if (stat_size != expected_file_bytes) {
    std::fclose(fp);
    return PROV_ERR_SIZE_MISMATCH;
  }
#endif

  std::vector<uint8_t> payload(static_cast<size_t>(expected_payload_bytes));
  const size_t nread = std::fread(payload.data(), 1, payload.size(), fp);
  uint8_t extra_byte = 0u;
  const size_t nextra = std::fread(&extra_byte, 1, 1, fp);
  std::fclose(fp);
  if (nread != payload.size() || nextra != 0u) {
    return PROV_ERR_SIZE_MISMATCH;
  }

  const uint32_t actual_crc = compute_crc32(payload.data(), payload.size());
  if (actual_crc != file_crc) {
    return PROV_ERR_CRC_MISMATCH;
  }

  std::vector<float> vals(static_cast<size_t>(expected_elems));
  bool all_zero = true;
  for (uint64_t i = 0; i < expected_elems; ++i) {
    float v = read_f32_le(payload.data() + i * 4u);
    if (!std::isfinite(v)) {
      return PROV_ERR_NON_FINITE;
    }
    if (opts.enforce_range && std::fabs(v) > opts.max_abs_bias) {
      return PROV_ERR_OUT_OF_RANGE;
    }
    if (opts.clamp_range) {
      v = std::max(-opts.max_abs_bias, std::min(opts.max_abs_bias, v));
    }
    if (v != 0.0f) all_zero = false;
    vals[static_cast<size_t>(i)] = v;
  }

  *out_bias = std::move(vals);
  if (out_all_zero != nullptr) *out_all_zero = all_zero;
  if (out_n_tags != nullptr) *out_n_tags = static_cast<int32_t>(n_tags);
  return PROV_OK;
}

// =============================================================================
// 3. Lightweight Device View & Zero-Overhead Disabled Template Helper
// =============================================================================

struct ProvBiasView {
  const float*   d_bias    = nullptr;  // [n_layers, n_heads_q, n_tags] (n_tags = 5 or 6)
  const uint8_t* d_kv_prov = nullptr;  // [max_slots, max_ctx]
  int32_t        n_layers  = 0;
  int32_t        n_heads_q = 0;
  int32_t        n_tags    = 0;
  int32_t        max_slots = 0;
  int32_t        max_ctx   = 0;
  int32_t        enabled   = 0;

  template <bool ENABLED = true>
  GLIMMER_PROV_HD float apply_prov_bias(
      int32_t layer,
      int32_t q_head,
      int32_t kv_pos,
      bool is_masked_pad,
      float logit,
      int32_t slot = 0) const noexcept {
    if constexpr (!ENABLED) {
      return logit;
    } else {
      if (!enabled || is_masked_pad || is_f32_inf(logit) ||
          d_bias == nullptr || d_kv_prov == nullptr || !is_supported_n_tags(n_tags)) {
        return logit;
      }
      if (layer < 0 || layer >= n_layers ||
          q_head < 0 || q_head >= n_heads_q ||
          slot < 0 || slot >= max_slots ||
          kv_pos < 0 || kv_pos >= max_ctx) {
        return logit;
      }
      const uint8_t tag = ld_u8_ro(d_kv_prov + static_cast<int64_t>(slot) * max_ctx + kv_pos);
      if (!is_valid_prov_tag(tag, n_tags)) {
        return logit;
      }
      const int64_t bias_idx =
          (static_cast<int64_t>(layer) * n_heads_q + q_head) * n_tags + tag;
      return logit + ld_f32_ro(d_bias + bias_idx);
    }
  }
};

template <bool ENABLED = true>
GLIMMER_PROV_HD float apply_prov_bias(
    const ProvBiasView& view,
    int32_t layer,
    int32_t q_head,
    int32_t kv_pos,
    bool is_masked_pad,
    float logit,
    int32_t slot = 0) noexcept {
  return view.template apply_prov_bias<ENABLED>(layer, q_head, kv_pos, is_masked_pad, logit, slot);
}

// =============================================================================
// 4. CUDA Kernels (0 B Local Spill Design — Bias Cached in 24 B Shared Memory)
// =============================================================================

#if defined(__CUDACC__)

// Applies per-(layer, q_head, prov_tag) additive bias in-place to scores
// tensor [n_heads_q, q_len, k_len]. Supports both v1 (n_tags=5) and v2 (n_tags=6).
// Masked pad entries and +/-Inf causal masks remain strictly untouched.
__global__ void k_apply_prov_bias_scores(
    float* __restrict__         scores,
    ProvBiasView                view,
    int32_t                     layer,
    int32_t                     slot,
    int32_t                     q_len,
    int32_t                     k_len,
    int32_t                     k_offset,
    const uint8_t* __restrict__ d_pad_mask,
    int32_t                     q_start_pos,
    int32_t                     apply_causal) {
  if (!view.enabled || scores == nullptr ||
      view.d_bias == nullptr || view.d_kv_prov == nullptr ||
      !is_supported_n_tags(view.n_tags)) {
    return;
  }
  const int32_t h_q = static_cast<int32_t>(blockIdx.z);
  const int32_t q   = static_cast<int32_t>(blockIdx.y);
  if (layer < 0 || layer >= view.n_layers ||
      slot < 0 || slot >= view.max_slots ||
      h_q >= view.n_heads_q || q >= q_len) {
    return;
  }

  __shared__ float s_bias[kMaxProvTags];
  if (threadIdx.x < static_cast<unsigned>(view.n_tags)) {
    const int64_t b_base =
        (static_cast<int64_t>(layer) * view.n_heads_q + h_q) * view.n_tags;
    s_bias[threadIdx.x] = __ldg(view.d_bias + b_base + threadIdx.x);
  }
  __syncthreads();

  const int32_t k = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (k >= k_len) return;

  if (d_pad_mask != nullptr && __ldg(d_pad_mask + k) != 0u) {
    return;
  }
  const int64_t kv_pos = static_cast<int64_t>(k_offset) + k;
  if (kv_pos < 0 || kv_pos >= static_cast<int64_t>(view.max_ctx)) {
    return;
  }
  if (apply_causal != 0 && kv_pos > static_cast<int64_t>(q_start_pos) + q) {
    return;
  }

  const uint8_t* prov_row = view.d_kv_prov + static_cast<int64_t>(slot) * view.max_ctx;
  const uint8_t tag = __ldg(prov_row + kv_pos);
  if (!is_valid_prov_tag(tag, view.n_tags)) {
    return;
  }

  const int64_t score_idx =
      (static_cast<int64_t>(h_q) * q_len + q) * k_len + k;
  const float s = scores[score_idx];
  if (is_f32_inf(s)) {
    return;
  }
  scores[score_idx] = s + s_bias[tag];
}

__global__ void k_tag_prov_range(
    uint8_t* __restrict__ d_kv_prov,
    int32_t               slot,
    int32_t               max_ctx,
    int32_t               start,
    int32_t               len,
    uint8_t               tag,
    int32_t               n_tags = kMaxProvTags) {
  if (d_kv_prov == nullptr || slot < 0 || max_ctx <= 0 ||
      start < 0 || len <= 0 || !is_valid_prov_tag(tag, n_tags)) {
    return;
  }
  const int64_t raw_end = static_cast<int64_t>(start) + static_cast<int64_t>(len);
  const int64_t end = (raw_end < static_cast<int64_t>(max_ctx)) ? raw_end : static_cast<int64_t>(max_ctx);
  uint8_t* row = d_kv_prov + static_cast<int64_t>(slot) * max_ctx;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = static_cast<int64_t>(start) + tid; pos < end; pos += stride) {
    row[pos] = tag;
  }
}

__global__ void k_tag_prefill_spans(
    uint8_t* __restrict__        d_kv_prov,
    int32_t                      slot,
    int32_t                      max_ctx,
    const ProvSpan* __restrict__ d_spans,
    int32_t                      n_spans,
    int32_t                      n_tags = kMaxProvTags) {
  if (d_kv_prov == nullptr || d_spans == nullptr || slot < 0 || max_ctx <= 0) {
    return;
  }
  const int32_t si = static_cast<int32_t>(blockIdx.x);
  if (si >= n_spans) return;
  const ProvSpan sp = d_spans[si];
  if (sp.start < 0 || sp.len <= 0 || !is_valid_prov_tag(sp.tag, n_tags)) return;
  const int64_t raw_end = static_cast<int64_t>(sp.start) + static_cast<int64_t>(sp.len);
  const int64_t end = (raw_end < static_cast<int64_t>(max_ctx)) ? raw_end : static_cast<int64_t>(max_ctx);
  uint8_t* row = d_kv_prov + static_cast<int64_t>(slot) * max_ctx;
  for (int64_t pos = static_cast<int64_t>(sp.start) + threadIdx.x; pos < end; pos += blockDim.x) {
    row[pos] = sp.tag;
  }
}

// CUDA-graph-safe decode auto-tagger: marks [d_pos0[0], d_pos0[0] + n_tokens)
// as PROV_CURRENT_SELF (4).
__global__ void k_tag_decode_pos_current_self(
    uint8_t* __restrict__       d_kv_prov,
    int32_t                     slot,
    int32_t                     max_ctx,
    const int32_t* __restrict__ d_pos0,
    int32_t                     n_tokens) {
  if (d_kv_prov == nullptr || d_pos0 == nullptr ||
      slot < 0 || max_ctx <= 0 || n_tokens <= 0) {
    return;
  }
  const int32_t pos0 = __ldg(d_pos0);
  if (pos0 < 0) return;
  const int64_t raw_end = static_cast<int64_t>(pos0) + static_cast<int64_t>(n_tokens);
  const int64_t end = (raw_end < static_cast<int64_t>(max_ctx)) ? raw_end : static_cast<int64_t>(max_ctx);
  uint8_t* row = d_kv_prov + static_cast<int64_t>(slot) * max_ctx;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = static_cast<int64_t>(pos0) + tid; pos < end; pos += stride) {
    row[pos] = static_cast<uint8_t>(PROV_CURRENT_SELF);
  }
}

// Turn-boundary promotion: converts every PROV_CURRENT_SELF (4) in [0, limit_len)
// to PROV_PRIOR_SELF (3). Tags 0, 1, 2, 3, and 5 remain strictly unmodified.
__global__ void k_promote_current_to_prior(
    uint8_t* __restrict__ d_kv_prov,
    int32_t               slot,
    int32_t               max_ctx,
    int32_t               limit_len) {
  if (d_kv_prov == nullptr || slot < 0 || max_ctx <= 0 || limit_len <= 0) {
    return;
  }
  const int32_t n = (limit_len < max_ctx) ? limit_len : max_ctx;
  uint8_t* row = d_kv_prov + static_cast<int64_t>(slot) * max_ctx;
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t pos = tid; pos < n; pos += stride) {
    if (row[pos] == static_cast<uint8_t>(PROV_CURRENT_SELF)) {
      row[pos] = static_cast<uint8_t>(PROV_PRIOR_SELF);
    }
  }
}

#endif  // defined(__CUDACC__)

#if GLIMMER_PROV_HAS_CUDA
// =============================================================================
// 5. Owning GPU State Struct (Default-OFF, Strictly 0 B When Disabled)
// =============================================================================

struct ProvBiasState {
  bool     enabled         = false;
  bool     all_zero_bias   = true;
  int32_t  n_layers        = 0;
  int32_t  n_heads_q       = 0;
  int32_t  n_tags          = 0;
  int32_t  max_slots       = 0;
  int32_t  max_ctx         = 0;
  float*   d_bias          = nullptr;  // [n_layers, n_heads_q, 5|6] (32.5 / 39.0 KiB for Glimmer 30B)
  uint8_t* d_kv_prov       = nullptr;  // [max_slots, max_ctx] (1 B/tok when enabled)
  size_t   allocated_bytes = 0u;

  ProvBiasState() = default;
  ProvBiasState(const ProvBiasState&) = delete;
  ProvBiasState& operator=(const ProvBiasState&) = delete;

  ProvBiasState(ProvBiasState&& o) noexcept { *this = std::move(o); }
  ProvBiasState& operator=(ProvBiasState&& o) noexcept {
    if (this != &o) {
      destroy();
      enabled         = o.enabled;
      all_zero_bias   = o.all_zero_bias;
      n_layers        = o.n_layers;
      n_heads_q       = o.n_heads_q;
      n_tags          = o.n_tags;
      max_slots       = o.max_slots;
      max_ctx         = o.max_ctx;
      d_bias          = o.d_bias;
      d_kv_prov       = o.d_kv_prov;
      allocated_bytes = o.allocated_bytes;
      o.enabled         = false;
      o.all_zero_bias   = true;
      o.n_layers        = 0;
      o.n_heads_q       = 0;
      o.n_tags          = 0;
      o.max_slots       = 0;
      o.max_ctx         = 0;
      o.d_bias          = nullptr;
      o.d_kv_prov       = nullptr;
      o.allocated_bytes = 0u;
    }
    return *this;
  }

  ~ProvBiasState() { destroy(); }

  void destroy() noexcept {
    if (d_bias != nullptr) {
      (void)cudaFree(d_bias);
      d_bias = nullptr;
    }
    if (d_kv_prov != nullptr) {
      (void)cudaFree(d_kv_prov);
      d_kv_prov = nullptr;
    }
    enabled         = false;
    all_zero_bias   = true;
    n_layers        = 0;
    n_heads_q       = 0;
    n_tags          = 0;
    max_slots       = 0;
    max_ctx         = 0;
    allocated_bytes = 0u;
  }

  ProvBiasView view() const noexcept {
    ProvBiasView v{};
    v.d_bias    = enabled ? d_bias : nullptr;
    v.d_kv_prov = enabled ? d_kv_prov : nullptr;
    v.n_layers  = enabled ? n_layers : 0;
    v.n_heads_q = enabled ? n_heads_q : 0;
    v.n_tags    = enabled ? n_tags : 0;
    v.max_slots = enabled ? max_slots : 0;
    v.max_ctx   = enabled ? max_ctx : 0;
    v.enabled   = enabled ? 1 : 0;
    return v;
  }

  int32_t init_from_file(
      const char* bias_path,
      int32_t expected_layers,
      int32_t expected_heads_q,
      int32_t slots_n,
      int32_t ctx_max,
      const ProvBiasLoadOptions& opts = ProvBiasLoadOptions{}) {
    if (bias_path == nullptr || bias_path[0] == '\0') {
      destroy();
      return PROV_OK;
    }
    if (opts.is_lossless_8085) {
      return PROV_ERR_FORBIDDEN_8085;
    }
    if (slots_n <= 0 || ctx_max <= 0 || expected_layers <= 0 || expected_heads_q <= 0) {
      return PROV_ERR_INVALID_ARG;
    }

    std::vector<float> host_bias;
    bool all_zero = true;
    int32_t loaded_tags = 0;
    const int32_t vrc = read_and_validate_prov_bias_file(
        bias_path, expected_layers, expected_heads_q, opts, &host_bias, &all_zero, &loaded_tags);
    if (vrc != PROV_OK) {
      return vrc;
    }

    uint64_t bias_bytes_u64 = 0u;
    uint64_t prov_bytes_u64 = 0u;
    if (!mul_u64_checked(static_cast<uint64_t>(host_bias.size()), sizeof(float), &bias_bytes_u64) ||
        !mul_u64_checked(static_cast<uint64_t>(slots_n), static_cast<uint64_t>(ctx_max), &prov_bytes_u64) ||
        bias_bytes_u64 > std::numeric_limits<size_t>::max() ||
        prov_bytes_u64 > std::numeric_limits<size_t>::max() ||
        bias_bytes_u64 > std::numeric_limits<uint64_t>::max() - prov_bytes_u64) {
      return PROV_ERR_OVERFLOW;
    }

    const size_t bias_bytes = static_cast<size_t>(bias_bytes_u64);
    const size_t prov_bytes = static_cast<size_t>(prov_bytes_u64);

    float* new_d_bias = nullptr;
    uint8_t* new_d_kv_prov = nullptr;
    if (cudaMalloc(&new_d_bias, bias_bytes) != cudaSuccess) {
      return PROV_ERR_CUDA;
    }
    if (cudaMalloc(&new_d_kv_prov, prov_bytes) != cudaSuccess) {
      (void)cudaFree(new_d_bias);
      return PROV_ERR_CUDA;
    }
    if (cudaMemcpy(new_d_bias, host_bias.data(), bias_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(new_d_kv_prov, static_cast<int>(PROV_SYSTEM), prov_bytes) != cudaSuccess) {
      (void)cudaFree(new_d_bias);
      (void)cudaFree(new_d_kv_prov);
      return PROV_ERR_CUDA;
    }

    destroy();
    d_bias          = new_d_bias;
    d_kv_prov       = new_d_kv_prov;
    n_layers        = expected_layers;
    n_heads_q       = expected_heads_q;
    n_tags          = loaded_tags;
    max_slots       = slots_n;
    max_ctx         = ctx_max;
    all_zero_bias   = all_zero;
    allocated_bytes = bias_bytes + prov_bytes;
    enabled         = true;
    return PROV_OK;
  }

  int32_t init_from_env(
      int32_t expected_layers = kDefaultGlimmerLayers,
      int32_t expected_heads_q = kDefaultGlimmerHeadsQ,
      int32_t slots_n = 1,
      int32_t ctx_max = 1,
      bool is_lossless_8085 = true,
      const char* env_name = kProvBiasEnvVar,
      float max_abs_bias = kDefaultMaxAbsBias,
      bool enforce_range = false,
      bool clamp_range = false) {
    if (env_name == nullptr || env_name[0] == '\0') {
      return PROV_ERR_INVALID_ARG;
    }
    const char* path = std::getenv(env_name);
    if (path == nullptr || path[0] == '\0') {
      destroy();
      return PROV_OK;
    }
    if (is_lossless_8085) {
      return PROV_ERR_FORBIDDEN_8085;
    }
    ProvBiasLoadOptions opts{};
    opts.max_abs_bias     = max_abs_bias;
    opts.enforce_range    = enforce_range;
    opts.clamp_range      = clamp_range;
    opts.is_lossless_8085 = false;
    return init_from_file(path, expected_layers, expected_heads_q, slots_n, ctx_max, opts);
  }

  int32_t reset_slot(int32_t slot, cudaStream_t stream = nullptr) const noexcept {
    if (!enabled) return PROV_OK;
    if (slot < 0 || slot >= max_slots || d_kv_prov == nullptr) return PROV_ERR_INVALID_ARG;
    uint8_t* row = d_kv_prov + static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
    return (cudaMemsetAsync(row, static_cast<int>(PROV_SYSTEM), static_cast<size_t>(max_ctx), stream) == cudaSuccess)
               ? PROV_OK
               : PROV_ERR_CUDA;
  }

  int32_t tag_prefill_spans(
      int32_t slot,
      const ProvSpan* h_spans,
      int32_t n_spans,
      cudaStream_t stream = nullptr) const noexcept {
    if (n_spans < 0 || (n_spans > 0 && h_spans == nullptr)) return PROV_ERR_INVALID_ARG;
    if (!enabled || n_spans == 0) return PROV_OK;
    if (slot < 0 || slot >= max_slots || d_kv_prov == nullptr) return PROV_ERR_INVALID_ARG;

    // Atomic fail-closed validation before issuing any device writes.
    for (int32_t i = 0; i < n_spans; ++i) {
      const ProvSpan& sp = h_spans[i];
      if (!is_valid_prov_tag(sp.tag, n_tags) || sp.start < 0 || sp.len < 0 ||
          static_cast<int64_t>(sp.start) + static_cast<int64_t>(sp.len) > static_cast<int64_t>(max_ctx)) {
        return PROV_ERR_INVALID_ARG;
      }
    }

    uint8_t* row = d_kv_prov + static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
    for (int32_t i = 0; i < n_spans; ++i) {
      const ProvSpan& sp = h_spans[i];
      if (sp.len == 0) continue;
      if (cudaMemsetAsync(row + sp.start, static_cast<int>(sp.tag), static_cast<size_t>(sp.len), stream) != cudaSuccess) {
        return PROV_ERR_CUDA;
      }
    }
    return PROV_OK;
  }

  int32_t tag_decode_step_as_current_self(
      int32_t slot,
      int32_t kv_pos,
      int32_t n_tokens = 1,
      cudaStream_t stream = nullptr) const noexcept {
    if (n_tokens < 0) return PROV_ERR_INVALID_ARG;
    if (!enabled || n_tokens == 0) return PROV_OK;
    if (slot < 0 || slot >= max_slots || d_kv_prov == nullptr || kv_pos < 0 ||
        static_cast<int64_t>(kv_pos) + static_cast<int64_t>(n_tokens) > static_cast<int64_t>(max_ctx)) {
      return PROV_ERR_INVALID_ARG;
    }
    uint8_t* row = d_kv_prov + static_cast<size_t>(slot) * static_cast<size_t>(max_ctx);
    return (cudaMemsetAsync(row + kv_pos,
                            static_cast<int>(PROV_CURRENT_SELF),
                            static_cast<size_t>(n_tokens),
                            stream) == cudaSuccess)
               ? PROV_OK
               : PROV_ERR_CUDA;
  }

#if defined(__CUDACC__)
  int32_t tag_decode_step_as_current_self_dev(
      int32_t slot,
      const int32_t* d_pos0,
      int32_t n_tokens = 1,
      cudaStream_t stream = nullptr) const noexcept {
    if (n_tokens < 0 || (n_tokens > 0 && d_pos0 == nullptr)) return PROV_ERR_INVALID_ARG;
    if (!enabled || n_tokens == 0) return PROV_OK;
    if (slot < 0 || slot >= max_slots || d_kv_prov == nullptr) return PROV_ERR_INVALID_ARG;
    const int32_t blocks = std::min<int32_t>(1024, (n_tokens + 255) / 256);
    k_tag_decode_pos_current_self<<<blocks, 256, 0, stream>>>(
        d_kv_prov, slot, max_ctx, d_pos0, n_tokens);
    return (cudaGetLastError() == cudaSuccess) ? PROV_OK : PROV_ERR_CUDA;
  }

  int32_t promote_current_self_to_prior_self(
      int32_t slot,
      int32_t up_to_len = -1,
      cudaStream_t stream = nullptr) const noexcept {
    if (!enabled) return PROV_OK;
    if (slot < 0 || slot >= max_slots || d_kv_prov == nullptr) return PROV_ERR_INVALID_ARG;
    const int32_t limit = (up_to_len < 0) ? max_ctx : std::min(up_to_len, max_ctx);
    if (limit == 0) return PROV_OK;
    const int32_t blocks = std::min<int32_t>(1024, (limit + 255) / 256);
    k_promote_current_to_prior<<<blocks, 256, 0, stream>>>(
        d_kv_prov, slot, max_ctx, limit);
    return (cudaGetLastError() == cudaSuccess) ? PROV_OK : PROV_ERR_CUDA;
  }

  int32_t apply_scores(
      float* d_scores,
      int32_t layer,
      int32_t slot,
      int32_t q_len,
      int32_t k_len,
      int32_t k_offset = 0,
      const uint8_t* d_pad_mask = nullptr,
      int32_t q_start_pos = 0,
      int32_t apply_causal = 0,
      cudaStream_t stream = nullptr) const noexcept {
    if (!enabled) return PROV_OK;
    if (d_scores == nullptr || layer < 0 || layer >= n_layers ||
        slot < 0 || slot >= max_slots || q_len <= 0 || k_len <= 0) {
      return PROV_ERR_INVALID_ARG;
    }
    const dim3 grid(
        static_cast<unsigned>((k_len + 255) / 256),
        static_cast<unsigned>(q_len),
        static_cast<unsigned>(n_heads_q));
    k_apply_prov_bias_scores<<<grid, 256, 0, stream>>>(
        d_scores, view(), layer, slot, q_len, k_len, k_offset,
        d_pad_mask, q_start_pos, apply_causal);
    return (cudaGetLastError() == cudaSuccess) ? PROV_OK : PROV_ERR_CUDA;
  }
#endif  // defined(__CUDACC__)
};
#endif  // GLIMMER_PROV_HAS_CUDA

}  // namespace glimmer_prov
