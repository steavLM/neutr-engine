// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Included in order by engines/glimmer/strata_glimmer_nvfp4_tc.cuh (inside namespace glimmer_tc).
// =============================================================================
// Constants & Enums
// =============================================================================

static constexpr int32_t  kMaxFusedSegments     = 4;
static constexpr float    kGlimmerLogitScale    = 0.19611613513818404f;  // 1 / sqrt(6656 / 256)
static constexpr float    kGlimmerLogitSoftcap  = 20.0f;
static constexpr float    kGlimmerEmbedRmsEps   = 1e-5f;
static constexpr float    kNvfp4GlobalDenom     = 2688.0f;               // 6.0 * 448.0
static constexpr uint64_t kL2EvictFirstHint     = 0x12F0000000000000ull;

enum class PrecisionMode : int32_t {
  W4A16          = 0,  // BF16 activations everywhere (0.0 KL reference baseline)
  W4A4           = 1,  // NVFP4xNVFP4 m16n8k64 everywhere (max TFLOPS)
  MODELOPT_MIXED = 2,  // Exact QAT recipe: W4A16 attn/lm_head + W4A4 MLP
};

enum class ActQuantMode : int32_t {
  STATIC_INPUT_SCALE = 0,  // Single-pass using calibrated ModelOpt input_scale
  DYNAMIC_PER_TOKEN  = 1,  // Exact QAT dynamic per-token amax / 2688.0
};

// =============================================================================
// Public Data Structures
// =============================================================================

struct HostNvfp4Segment {
  const uint8_t* weight       = nullptr;  // Host [rows, K/2] U8 (2x E2M1, low nibble first)
  const uint8_t* weight_scale = nullptr;  // Host [rows, K/16] F8_E4M3
  int32_t        rows         = 0;
  float          scale_2      = 0.0f;     // amax_w / 2688.0
  float          input_scale  = 0.0f;     // optional calibrated activation scale_2
};

// Per-segment scale_2 device argument (passed by value, 36 bytes)
struct SegmentScale2Desc {
  float   uniform_s2;
  uint8_t num_segments;
  int32_t seg_end[kMaxFusedSegments];
  float   seg_s2[kMaxFusedSegments];

  __host__ __device__ __forceinline__ float get(int32_t row) const {
    if (num_segments <= 1u) return uniform_s2;
    float s = seg_s2[0];
    if (row >= seg_end[0]) s = seg_s2[1];
    if (num_segments > 2u && row >= seg_end[1]) s = seg_s2[2];
    if (num_segments > 3u && row >= seg_end[2]) s = seg_s2[3];
    return s;
  }
};

// Blackwell Warp-Direct Planar-P6 / Planar-8 NVFP4 Weight Matrix
//   - q_tiles: [n_row_tiles, n_k128_tiles, 32] of uint4[2] (1024 B / tile)
//   - s_tiles: [n_row_tiles, n_k256_tiles, ...]
//       is_p6 == 1: 192 B (48 x uint32_t, 3x16 SOA 6-bit offset codes) / tile
//       is_p6 == 0: 256 B (16 x uint4, exact UE4M3 bytes) / tile
struct Nvfp4Matrix {
  uint8_t*          q_tiles         = nullptr;
  uint8_t*          s_tiles         = nullptr;
  int32_t*          row_id_map      = nullptr;  // optional [N] global vocab IDs (W2 shortlist)
  int32_t           N               = 0;
  int32_t           K               = 0;
  int32_t           n_row_tiles     = 0;        // (N + 15) / 16
  int32_t           n_k128_tiles    = 0;        // (K + 127) / 128
  int32_t           n_k256_tiles    = 0;        // (K + 255) / 256
  float             uniform_scale_2 = 0.0f;
  float             input_scale     = 0.0f;
  uint8_t           is_p6           = 0u;
  uint8_t           p6_base_off     = 0u;
  uint8_t           is_w4a4_trained = 0u;
  uint8_t           is_sm86_stride4 = 0u;  // 1 when q_tiles uses sm_86 Marlin-stride-4 & P8 s_tiles are NaN-sanitized
  SegmentScale2Desc seg_desc        = {};

  size_t q_bytes() const {
    return static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_k128_tiles) * 1024ull;
  }
  size_t s_bytes() const {
    const size_t tile_b = is_p6 ? 192ull : 256ull;
    return static_cast<size_t>(n_row_tiles) * static_cast<size_t>(n_k256_tiles) * tile_b;
  }
  size_t total_bytes() const {
    return q_bytes() + s_bytes() +
           (row_id_map ? static_cast<size_t>(N) * sizeof(int32_t) : 0ull);
  }
};

// Row-major Planar-8 NVFP4 Embedding Table (optimized for random token_id gather)
struct Nvfp4EmbedTable {
  uint8_t* q_plane = nullptr;  // [V, K/2] U8
  uint8_t* s_plane = nullptr;  // [V, K/16] UE4M3
  int32_t  V       = 0;
  int32_t  K       = 0;
  float    scale_2 = 0.0f;

  size_t total_bytes() const {
    return static_cast<size_t>(V) * static_cast<size_t>((K >> 1) + (K >> 4));
  }
};

// Dynamic / Static NVFP4 Activation Matrix (16-elem blocks, K padded to 128)
struct Nvfp4ActMatrix {
  uint8_t* q     = nullptr;  // [M, K_pad/2] packed E2M1
  uint8_t* sc    = nullptr;  // [M, K_pad/16] UE4M3
  float*   s2    = nullptr;  // [M] per-token global scale_2
  int32_t  M     = 0;
  int32_t  K     = 0;
  int32_t  K_pad = 0;
};

// LM-Head Scratch Workspace for Lock-Free Argmax & Optional Top-K
struct LmHeadWorkspace {
  uint64_t* d_argmax_keys  = nullptr;  // [max_M]
  uint64_t* d_partial_topk = nullptr;  // [max_M * max_grid_x * max_K]
  int32_t   max_M          = 0;
  int32_t   max_grid_x     = 0;
  int32_t   max_K          = 0;
};

// Marlin-stride-4 packer/unpacker for sm_86 mma.m16n8k16 A-fragment layout.
// Lane t4 (0..3) holds 4 byte pairs (cols 2*t4..+1, +8..+9, +16..+17, +24..+25)
// packed into w32 as: n0,n4 = p0, n1,n5 = p1, n2,n6 = p2, n3,n7 = p3.
__host__ __device__ __forceinline__ uint32_t pack_e2m1_stride4_u32(
    uint8_t p0, uint8_t p1, uint8_t p2, uint8_t p3) {
  const uint32_t lo4 = (static_cast<uint32_t>(p0 & 0x0Fu)) |
                       (static_cast<uint32_t>(p1 & 0x0Fu) << 4) |
                       (static_cast<uint32_t>(p2 & 0x0Fu) << 8) |
                       (static_cast<uint32_t>(p3 & 0x0Fu) << 12);
  const uint32_t hi4 = (static_cast<uint32_t>(p0 >> 4) << 16) |
                       (static_cast<uint32_t>(p1 >> 4) << 20) |
                       (static_cast<uint32_t>(p2 >> 4) << 24) |
                       (static_cast<uint32_t>(p3 >> 4) << 28);
  return lo4 | hi4;
}

__host__ __device__ __forceinline__ void unpack_e2m1_stride4_bytes(
    uint32_t w32, uint8_t& p0, uint8_t& p1, uint8_t& p2, uint8_t& p3) {
  p0 = static_cast<uint8_t>((w32 & 0x0Fu) | ((w32 >> 12) & 0xF0u));
  p1 = static_cast<uint8_t>(((w32 >> 4) & 0x0Fu) | ((w32 >> 16) & 0xF0u));
  p2 = static_cast<uint8_t>(((w32 >> 8) & 0x0Fu) | ((w32 >> 20) & 0xF0u));
  p3 = static_cast<uint8_t>(((w32 >> 12) & 0x0Fu) | ((w32 >> 24) & 0xF0u));
}

// Runtime gate: auto-ON strictly on sm_86, auto-OFF on sm_89/sm_120a/sm_121a.
// NEUTR_SM86_STRIDE4=0 disables on sm_86; =1 may only opt in on major == 8.
static inline bool sm86_stride4_enabled() noexcept {
  static int s_cached[16] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
  int maj_min = s_cached[dev];
  if (maj_min == 0) {
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
      maj_min = maj * 10 + min;
      s_cached[dev] = maj_min;
    } else {
      (void)cudaGetLastError();
      return false;
    }
  }
  const int maj = maj_min / 10;
  const int min = maj_min % 10;
  if (maj != 8) return false;
  static const int env_mode = []() -> int {
    const char* ev = std::getenv("NEUTR_SM86_STRIDE4");
    if (ev == nullptr || ev[0] == '\0') return -1;
    return (std::atoi(ev) != 0) ? 1 : 0;
  }();
  if (env_mode >= 0) return env_mode != 0;
  return (min == 6);
}

