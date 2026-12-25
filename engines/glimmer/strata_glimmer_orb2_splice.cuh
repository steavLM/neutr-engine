// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_orb2_splice.cuh — Fail-Closed ORB2 ViT/JEPA Tensor Re-Hydration
//   & Embedding Splice Contract (:8086 Superluminal ONLY)
//
// Closes the ORB2 live multimodal tensor re-hydration loop between
// `zig/src/glimmer_orbital_orb2.zig` (80-byte `Orb2FrameHeader` wire format)
// and Glimmer's BF16 embedding prefill path (`d_h [n_tokens, hidden_dim]`):
//
//   1. Hard `:8085` lossless firewall:
//      `tier_magic` MUST equal `0x4F524253u` ("ORBS") and `tier_commit_hash`
//      MUST be non-zero (and match `expected_tier_commit_hash` when supplied).
//   2. Provenance enforcement (NEUTRPRV v2):
//      `prov_tag` MUST be `2` (`PROV_UNTRUSTED_EXTERNAL`) or `5`
//      (`PROV_RECALLED_STALE_KV`); `0` (trusted system) and any other tag fail
//      closed. Furthermore, `dst_start_tok >= system_prefix_end` is strictly
//      enforced so recalled media can NEVER overwrite system tokens.
//   3. Encoder-hash & payload-kind gating:
//      Raw cached tensors (`vit_bf16_proj=2`, `vit_fp16_hidden=3`,
//      `jepa_latent=4`) require non-zero `encoder_id_hash == active_vit_hash`;
//      mismatch fails closed with `ORB2_SPLICE_STALE_ENCODER` so caller falls
//      back to re-encoding the compressed blob or text stub.
//   4. Whole-frame patch-grid & byte-size integrity:
//      Never slices patch grids! Enforces `grid_t * grid_h * grid_w == n_media_tokens`
//      (for 3D vision/video patch grids; or `grid_t >= 1` exact match for JEPA
//      latents when grid dimensions are specified), exact payload byte length
//      `n_media_tokens * hidden_dim * sizeof(uint16_t)` (and `<= 256 MiB`),
//      overflow-safe bounds inside `[system_prefix_end, dst_total_tokens]`, and
//      optional 80-byte wire header CRC32 + record CRC32 verification.
//   5. Dual host/device compilation:
//      Compiles cleanly with plain `clang++ -std=c++17` (host tests, zero CUDA
//      headers required) AND with `nvcc` (adds zero-spill device splice kernel
//      `k_glimmer_orb2_splice_bf16` when `__CUDACC__` is defined).
// =============================================================================
#ifndef STRATA_GLIMMER_ORB2_SPLICE_CUH
#define STRATA_GLIMMER_ORB2_SPLICE_CUH

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace glimmer_orb2 {

// =============================================================================
// 1. Wire-Format Constants (byte-identical to `zig/src/glimmer_orbital_orb2.zig`)
// =============================================================================

inline constexpr uint32_t kOrb2FrameMagic         = 0x3242524Fu;  // "ORB2" LE
inline constexpr uint32_t kOrb2TierMagic          = 0x4F524253u;  // "ORBS" (:8086 ONLY)
inline constexpr size_t   kOrb2FrameHeaderBytes   = 80u;
inline constexpr size_t   kOrb2RecCrcBytes        = 4u;
inline constexpr uint64_t kOrb2MaxBlobBytes       = 256ULL * 1024ULL * 1024ULL;

inline constexpr uint8_t  kOrb2ProvSystem         = 0u;  // FORBIDDEN on ORB2 media
inline constexpr uint8_t  kOrb2ProvUntrustedExt   = 2u;  // PROV_UNTRUSTED_EXTERNAL
inline constexpr uint8_t  kOrb2ProvRecalledStale  = 5u;  // PROV_RECALLED_STALE_KV

inline constexpr uint8_t  kOrb2ModalityText       = 0u;
inline constexpr uint8_t  kOrb2ModalityVision     = 1u;
inline constexpr uint8_t  kOrb2ModalityAudio      = 2u;
inline constexpr uint8_t  kOrb2ModalityJepa       = 3u;

inline constexpr uint8_t  kOrb2KindCompressed     = 1u;  // media_compressed (must decode/re-encode)
inline constexpr uint8_t  kOrb2KindVitBf16Proj    = 2u;  // vit_bf16_proj ([n_media_tokens, H] BF16)
inline constexpr uint8_t  kOrb2KindVitFp16Hidden  = 3u;  // vit_fp16_hidden (raw ViT hidden, not BF16 LLM embeds)
inline constexpr uint8_t  kOrb2KindJepaLatent     = 4u;  // jepa_latent ([n_media_tokens, H] BF16)

inline constexpr uint8_t  kOrb2FlagVideo          = 1u << 0;
inline constexpr uint8_t  kOrb2AllowedFlagsMask   = kOrb2FlagVideo;

inline constexpr int32_t  kGlimmerDefaultHidden   = 6656;

// =============================================================================
// 2. Fail-Closed Status Codes
// =============================================================================

enum Orb2SpliceStatus : int32_t {
  ORB2_SPLICE_OK                  =  0,
  ORB2_SPLICE_INVALID_ARG         = -1,
  ORB2_SPLICE_LOSSLESS_FORBIDDEN  = -2,  // tier_magic != ORBS or tier_commit_hash == 0 / mismatch
  ORB2_SPLICE_INVALID_PROV_TAG    = -3,  // prov_tag not in {2, 5} (rejects 0 / system)
  ORB2_SPLICE_STALE_ENCODER       = -4,  // encoder_id_hash == 0 or != active_vit_hash
  ORB2_SPLICE_UNSUPPORTED_KIND    = -5,  // payload_kind not spliceable as BF16 LLM embeddings
  ORB2_SPLICE_GRID_MISMATCH       = -6,  // grid_t * grid_h * grid_w != n_media_tokens (no partial slicing)
  ORB2_SPLICE_SIZE_MISMATCH       = -7,  // payload_bytes != n_media_tokens * hidden_dim * 2 or > 256 MiB
  ORB2_SPLICE_SYSTEM_OVERWRITE    = -8,  // dst_start_tok < system_prefix_end
  ORB2_SPLICE_OUT_OF_BOUNDS       = -9,  // dst_start_tok + n_media_tokens > dst_total_tokens or overflow
  ORB2_SPLICE_PLACEHOLDER_MISMATCH= -10, // optional token-ID array check failed (non-media token at target)
  ORB2_SPLICE_CORRUPT_HEADER      = -11, // wire header magic / CRC32 / reserved bytes invalid
  ORB2_SPLICE_CUDA_ERROR          = -12, // device launch / memcpy failure
};

inline const char* orb2_splice_status_str(Orb2SpliceStatus st) noexcept {
  switch (st) {
    case ORB2_SPLICE_OK:                   return "ORB2_SPLICE_OK";
    case ORB2_SPLICE_INVALID_ARG:          return "ORB2_SPLICE_INVALID_ARG";
    case ORB2_SPLICE_LOSSLESS_FORBIDDEN:   return "ORB2_SPLICE_LOSSLESS_FORBIDDEN";
    case ORB2_SPLICE_INVALID_PROV_TAG:     return "ORB2_SPLICE_INVALID_PROV_TAG";
    case ORB2_SPLICE_STALE_ENCODER:        return "ORB2_SPLICE_STALE_ENCODER";
    case ORB2_SPLICE_UNSUPPORTED_KIND:     return "ORB2_SPLICE_UNSUPPORTED_KIND";
    case ORB2_SPLICE_GRID_MISMATCH:        return "ORB2_SPLICE_GRID_MISMATCH";
    case ORB2_SPLICE_SIZE_MISMATCH:        return "ORB2_SPLICE_SIZE_MISMATCH";
    case ORB2_SPLICE_SYSTEM_OVERWRITE:     return "ORB2_SPLICE_SYSTEM_OVERWRITE";
    case ORB2_SPLICE_OUT_OF_BOUNDS:        return "ORB2_SPLICE_OUT_OF_BOUNDS";
    case ORB2_SPLICE_PLACEHOLDER_MISMATCH: return "ORB2_SPLICE_PLACEHOLDER_MISMATCH";
    case ORB2_SPLICE_CORRUPT_HEADER:       return "ORB2_SPLICE_CORRUPT_HEADER";
    case ORB2_SPLICE_CUDA_ERROR:           return "ORB2_SPLICE_CUDA_ERROR";
    default:                               return "ORB2_SPLICE_UNKNOWN";
  }
}

// =============================================================================
// 3. Pure C POD Descriptor Matching `Orb2FrameHeader` (80B wire) + Tier Envelope
// =============================================================================

struct alignas(8) Orb2SpliceDescriptor {
  // Tier isolation envelope (from Orb2FileHeader + active :8086 runtime)
  uint32_t tier_magic;          // offset  0: Must be 0x4F524253u ("ORBS")
  uint32_t slot_id;             // offset  4: Target KV slot ID
  uint64_t tier_commit_hash;    // offset  8: Non-zero :8086 tier commit hash

  // Exact fields mirroring `glimmer_orbital_orb2.zig` `Orb2FrameHeader` (80 B)
  uint32_t frame_magic;         // offset 16: Must be 0x3242524Fu ("ORB2")
  uint32_t record_id;           // offset 20
  uint64_t blob_id;             // offset 24
  uint32_t start_tok;           // offset 32: Original ORB1/ORB2 start token
  uint8_t  modality;            // offset 36: 1=vision, 3=jepa (0=text, 2=audio)
  uint8_t  payload_kind;        // offset 37: 2=vit_bf16_proj, 4=jepa_latent
  uint8_t  prov_tag;            // offset 38: Must be 2 or 5 (NEVER 0!)
  uint8_t  flags;               // offset 39: bit0=FLAG_VIDEO
  uint64_t encoder_id_hash;     // offset 40: Must match active_vit_hash (non-zero)
  uint16_t grid_t;              // offset 48: Temporal grid dim (>= 1)
  uint16_t grid_h;              // offset 50: Spatial grid height (>= 1)
  uint16_t grid_w;              // offset 52: Spatial grid width (>= 1)
  uint16_t reserved0;           // offset 54: Must be 0
  uint32_t n_media_tokens;      // offset 56: Whole-frame media token count
  uint32_t reserved1;           // offset 60: Must be 0
  uint64_t content_sha256_lo;   // offset 64: Low 64 bits of SHA-256 over payload
  uint64_t payload_bytes;       // offset 72: Exact byte length of BF16 tensor
  uint64_t timestamp_ns;        // offset 80
  uint32_t source_turn_id;      // offset 88
  uint32_t frame_hdr_crc32;     // offset 92: Optional header CRC32 when decoded from wire
};
static_assert(sizeof(Orb2SpliceDescriptor) == 96, "Orb2SpliceDescriptor must be 96 B");
static_assert(offsetof(Orb2SpliceDescriptor, tier_commit_hash) == 8,  "tier_commit_hash offset");
static_assert(offsetof(Orb2SpliceDescriptor, frame_magic)      == 16, "frame_magic offset");
static_assert(offsetof(Orb2SpliceDescriptor, encoder_id_hash)  == 40, "encoder_id_hash offset");
static_assert(offsetof(Orb2SpliceDescriptor, grid_t)           == 48, "grid_t offset");
static_assert(offsetof(Orb2SpliceDescriptor, n_media_tokens)   == 56, "n_media_tokens offset");
static_assert(offsetof(Orb2SpliceDescriptor, payload_bytes)    == 72, "payload_bytes offset");

// Runtime splice context & audit output (host-only, 0 B VRAM)
struct Orb2SpliceTarget {
  uint64_t       expected_tier_commit_hash = 0ULL;  // Non-zero active :8086 commit hash
  uint64_t       active_vit_hash           = 0ULL;  // Non-zero active ViT/JEPA encoder hash
  uint32_t       expected_slot_id          = 0u;    // Target KV slot ID (must match desc.slot_id)
  int32_t        dst_total_tokens          = 0;     // Total rows in dst_embeds_bf16
  int32_t        hidden_dim                = kGlimmerDefaultHidden;
  int32_t        system_prefix_end         = 0;     // Protected system tokens [0, system_prefix_end)
  int32_t        dst_start_tok             = 0;     // Destination token offset in current chunk/prompt
  const int32_t* dst_token_ids_opt         = nullptr; // Optional prompt token IDs [dst_total_tokens]
  int32_t        expected_media_token_id   = -1;    // When >=0 & dst_token_ids_opt!=null, verifies all target slots
  bool           require_grid_exact        = true;  // Whole-frame grid_t*grid_h*grid_w == n_media_tokens
};

struct Orb2SpliceResult {
  Orb2SpliceStatus status           = ORB2_SPLICE_INVALID_ARG;
  uint32_t         tokens_spliced   = 0u;
  uint64_t         bytes_spliced    = 0ULL;
  uint8_t          effective_prov   = 0u;
};

// =============================================================================
// 4. IEEE CRC32 + Wire Header Decoder (Exact Match to `Orb2FrameHeader` 80 B)
// =============================================================================

inline uint32_t orb2_crc32_ieee_update(uint32_t crc, const uint8_t* data, size_t n) noexcept {
  uint32_t c = crc;
  for (size_t i = 0u; i < n; ++i) {
    c ^= static_cast<uint32_t>(data[i]);
    for (int k = 0; k < 8; ++k) {
      c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
    }
  }
  return c;
}

inline uint32_t orb2_crc32_ieee(const uint8_t* data, size_t n) noexcept {
  return ~orb2_crc32_ieee_update(0xFFFFFFFFu, data, n);
}

inline uint16_t orb2_read_le16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline uint32_t orb2_read_le32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

inline uint64_t orb2_read_le64(const uint8_t* p) noexcept {
  return static_cast<uint64_t>(orb2_read_le32(p)) |
         (static_cast<uint64_t>(orb2_read_le32(p + 4)) << 32);
}

inline void orb2_write_le16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void orb2_write_le32(uint8_t* p, uint32_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void orb2_write_le64(uint8_t* p, uint64_t v) noexcept {
  orb2_write_le32(p, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
  orb2_write_le32(p + 4, static_cast<uint32_t>(v >> 32));
}

inline uint32_t orb2_rotr32(uint32_t x, uint32_t n) noexcept {
  return (x >> n) | (x << (32u - n));
}

inline uint32_t orb2_read_be32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) |
         (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) |
         static_cast<uint32_t>(p[3]);
}

inline void orb2_sha256_compress(uint32_t state[8], const uint8_t block[64]) noexcept {
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
      0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
      0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
      0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
      0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
      0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
      0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = orb2_read_be32(block + static_cast<size_t>(i) * 4u);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = orb2_rotr32(w[i - 15], 7u) ^ orb2_rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3);
    const uint32_t s1 = orb2_rotr32(w[i - 2], 17u) ^ orb2_rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1    = orb2_rotr32(e, 6u) ^ orb2_rotr32(e, 11u) ^ orb2_rotr32(e, 25u);
    const uint32_t ch    = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
    const uint32_t S0    = orb2_rotr32(a, 2u) ^ orb2_rotr32(a, 13u) ^ orb2_rotr32(a, 22u);
    const uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;
    h = g; g = f; f = e; e = d + temp1;
    d = c; c = b; b = a; a = temp1 + temp2;
  }
  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

// Self-contained SHA-256 returning the little-endian low 64 bits of the digest,
// byte-identical to `zig/src/glimmer_orbital_orb2.zig::contentSha256Lo`.
inline uint64_t orb2_sha256_lo64(const uint8_t* data, size_t len) noexcept {
  uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  size_t off = 0u;
  while (len - off >= 64u) {
    orb2_sha256_compress(state, data + off);
    off += 64u;
  }
  uint8_t tail[64];
  std::memset(tail, 0, sizeof(tail));
  const size_t rem = len - off;
  if (rem > 0u && data != nullptr) {
    std::memcpy(tail, data + off, rem);
  }
  tail[rem] = 0x80u;
  if (rem >= 56u) {
    orb2_sha256_compress(state, tail);
    std::memset(tail, 0, sizeof(tail));
  }
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 0; i < 8; ++i) {
    tail[56 + i] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
  }
  orb2_sha256_compress(state, tail);

  uint8_t digest8[8];
  digest8[0] = static_cast<uint8_t>((state[0] >> 24) & 0xFFu);
  digest8[1] = static_cast<uint8_t>((state[0] >> 16) & 0xFFu);
  digest8[2] = static_cast<uint8_t>((state[0] >> 8)  & 0xFFu);
  digest8[3] = static_cast<uint8_t>( state[0]        & 0xFFu);
  digest8[4] = static_cast<uint8_t>((state[1] >> 24) & 0xFFu);
  digest8[5] = static_cast<uint8_t>((state[1] >> 16) & 0xFFu);
  digest8[6] = static_cast<uint8_t>((state[1] >> 8)  & 0xFFu);
  digest8[7] = static_cast<uint8_t>( state[1]        & 0xFFu);
  return orb2_read_le64(digest8);
}

// Decode a raw 80-byte `Orb2FrameHeader` emitted by `glimmer_orbital_orb2.zig`,
// verifying frame_magic, header IEEE CRC32 over [0..76), and zero reserved fields.
inline Orb2SpliceStatus orb2_decode_wire_frame_header(
    const uint8_t        wire_hdr[kOrb2FrameHeaderBytes],
    uint32_t             tier_magic,
    uint32_t             slot_id,
    uint64_t             tier_commit_hash,
    Orb2SpliceDescriptor* out_desc) noexcept {
  if (!wire_hdr || !out_desc) return ORB2_SPLICE_INVALID_ARG;
  if (tier_magic != kOrb2TierMagic || tier_commit_hash == 0ULL) {
    return ORB2_SPLICE_LOSSLESS_FORBIDDEN;
  }

  const uint32_t fmagic = orb2_read_le32(wire_hdr + 0);
  if (fmagic != kOrb2FrameMagic) return ORB2_SPLICE_CORRUPT_HEADER;
  const uint32_t stored_crc = orb2_read_le32(wire_hdr + 76);
  const uint32_t calc_crc   = orb2_crc32_ieee(wire_hdr, 76u);
  if (stored_crc != calc_crc) return ORB2_SPLICE_CORRUPT_HEADER;

  const uint16_t res0 = orb2_read_le16(wire_hdr + 38);
  const uint32_t res1 = orb2_read_le32(wire_hdr + 44);
  if (res0 != 0u || res1 != 0u) return ORB2_SPLICE_CORRUPT_HEADER;

  Orb2SpliceDescriptor d{};
  d.tier_magic        = tier_magic;
  d.slot_id           = slot_id;
  d.tier_commit_hash  = tier_commit_hash;
  d.frame_magic       = fmagic;
  d.blob_id           = orb2_read_le64(wire_hdr + 4);
  d.record_id         = orb2_read_le32(wire_hdr + 12);
  d.start_tok         = orb2_read_le32(wire_hdr + 16);
  d.modality          = wire_hdr[20];
  d.payload_kind      = wire_hdr[21];
  d.prov_tag          = wire_hdr[22];
  d.flags             = wire_hdr[23];
  d.encoder_id_hash   = orb2_read_le64(wire_hdr + 24);
  d.grid_t            = orb2_read_le16(wire_hdr + 32);
  d.grid_h            = orb2_read_le16(wire_hdr + 34);
  d.grid_w            = orb2_read_le16(wire_hdr + 36);
  d.reserved0         = res0;
  d.n_media_tokens    = orb2_read_le32(wire_hdr + 40);
  d.reserved1         = res1;
  d.content_sha256_lo = orb2_read_le64(wire_hdr + 48);
  d.payload_bytes     = orb2_read_le64(wire_hdr + 56);
  d.timestamp_ns      = orb2_read_le64(wire_hdr + 64);
  d.source_turn_id    = orb2_read_le32(wire_hdr + 72);
  d.frame_hdr_crc32   = stored_crc;

  *out_desc = d;
  return ORB2_SPLICE_OK;
}

// Encode an `Orb2SpliceDescriptor` into the canonical 80-byte `Orb2FrameHeader` wire format.
inline void orb2_encode_wire_frame_header(
    const Orb2SpliceDescriptor& d,
    uint8_t                     out_wire_hdr[kOrb2FrameHeaderBytes]) noexcept {
  std::memset(out_wire_hdr, 0, kOrb2FrameHeaderBytes);
  orb2_write_le32(out_wire_hdr + 0,  d.frame_magic);
  orb2_write_le64(out_wire_hdr + 4,  d.blob_id);
  orb2_write_le32(out_wire_hdr + 12, d.record_id);
  orb2_write_le32(out_wire_hdr + 16, d.start_tok);
  out_wire_hdr[20] = d.modality;
  out_wire_hdr[21] = d.payload_kind;
  out_wire_hdr[22] = d.prov_tag;
  out_wire_hdr[23] = d.flags;
  orb2_write_le64(out_wire_hdr + 24, d.encoder_id_hash);
  orb2_write_le16(out_wire_hdr + 32, d.grid_t);
  orb2_write_le16(out_wire_hdr + 34, d.grid_h);
  orb2_write_le16(out_wire_hdr + 36, d.grid_w);
  orb2_write_le16(out_wire_hdr + 38, d.reserved0);
  orb2_write_le32(out_wire_hdr + 40, d.n_media_tokens);
  orb2_write_le32(out_wire_hdr + 44, d.reserved1);
  orb2_write_le64(out_wire_hdr + 48, d.content_sha256_lo);
  orb2_write_le64(out_wire_hdr + 56, d.payload_bytes);
  orb2_write_le64(out_wire_hdr + 64, d.timestamp_ns);
  orb2_write_le32(out_wire_hdr + 72, d.source_turn_id);
  const uint32_t crc = orb2_crc32_ieee(out_wire_hdr, 76u);
  orb2_write_le32(out_wire_hdr + 76, crc);
}

// =============================================================================
// 5. Fail-Closed Validation Gate (Zero Writes Before Every Invariant Passes!)
// =============================================================================

inline bool orb2_is_valid_prov_tag(uint8_t prov_tag) noexcept {
  return (prov_tag == kOrb2ProvUntrustedExt) || (prov_tag == kOrb2ProvRecalledStale);
}

inline bool orb2_is_spliceable_bf16_kind(uint8_t payload_kind) noexcept {
  return (payload_kind == kOrb2KindVitBf16Proj) || (payload_kind == kOrb2KindJepaLatent);
}

inline bool orb2_is_valid_modality_for_kind(uint8_t modality, uint8_t payload_kind) noexcept {
  if (payload_kind == kOrb2KindVitBf16Proj) return modality == kOrb2ModalityVision;
  if (payload_kind == kOrb2KindJepaLatent)  return (modality == kOrb2ModalityJepa || modality == kOrb2ModalityVision);
  return false;
}

inline Orb2SpliceStatus orb2_validate_splice_request(
    const Orb2SpliceDescriptor& desc,
    const Orb2SpliceTarget&     target,
    size_t                      src_payload_bytes) noexcept {
  // 1. HARD :8085 LOSSLESS FIREWALL (checked first so lossless always fails closed with -2)
  if (desc.tier_magic != kOrb2TierMagic ||
      desc.tier_commit_hash == 0ULL ||
      target.expected_tier_commit_hash == 0ULL ||
      desc.tier_commit_hash != target.expected_tier_commit_hash) {
    return ORB2_SPLICE_LOSSLESS_FORBIDDEN;
  }

  // 2. Frame header integrity & cross-slot isolation invariants
  if (desc.frame_magic != kOrb2FrameMagic ||
      desc.reserved0 != 0u ||
      desc.reserved1 != 0u ||
      (desc.flags & ~kOrb2AllowedFlagsMask) != 0u ||
      desc.slot_id != target.expected_slot_id) {
    return ORB2_SPLICE_CORRUPT_HEADER;
  }

  // 3. Strict NEUTRPRV v2 provenance gate (MUST be 2 or 5; rejects 0 / system!)
  if (!orb2_is_valid_prov_tag(desc.prov_tag)) {
    return ORB2_SPLICE_INVALID_PROV_TAG;
  }

  // 4. Payload kind & modality gate (must be projected BF16 LLM-space tensor, not raw JPEG or unprojected FP16)
  if (!orb2_is_spliceable_bf16_kind(desc.payload_kind) ||
      !orb2_is_valid_modality_for_kind(desc.modality, desc.payload_kind)) {
    return ORB2_SPLICE_UNSUPPORTED_KIND;
  }

  // 5. Strict ViT/JEPA encoder-hash gate (rejects stale or zero encoder hash!)
  if (target.active_vit_hash == 0ULL ||
      desc.encoder_id_hash == 0ULL ||
      desc.encoder_id_hash != target.active_vit_hash) {
    return ORB2_SPLICE_STALE_ENCODER;
  }

  // 6. Basic geometry & non-empty frame validation
  if (target.hidden_dim <= 0 ||
      target.dst_total_tokens <= 0 ||
      target.system_prefix_end < 0 ||
      target.system_prefix_end > target.dst_total_tokens ||
      target.dst_start_tok < 0 ||
      desc.n_media_tokens == 0u) {
    return ORB2_SPLICE_INVALID_ARG;
  }

  // 7. System-token overwrite protection (NEVER allow recalled media into [0, system_prefix_end)!)
  if (target.dst_start_tok < target.system_prefix_end) {
    return ORB2_SPLICE_SYSTEM_OVERWRITE;
  }

  // 8. Whole-frame patch-grid integrity check (NEVER slice a patch grid!)
  if (target.require_grid_exact) {
    if (desc.grid_t == 0u || desc.grid_h == 0u || desc.grid_w == 0u) {
      return ORB2_SPLICE_GRID_MISMATCH;
    }
    const uint64_t grid_prod =
        static_cast<uint64_t>(desc.grid_t) *
        static_cast<uint64_t>(desc.grid_h) *
        static_cast<uint64_t>(desc.grid_w);
    if (grid_prod != static_cast<uint64_t>(desc.n_media_tokens)) {
      return ORB2_SPLICE_GRID_MISMATCH;
    }
  }

  // 9. Exact BF16 payload byte count check (overflow-safe & <= 256 MiB ORB2 cap)
  const uint64_t n_tok64 = static_cast<uint64_t>(desc.n_media_tokens);
  const uint64_t h64     = static_cast<uint64_t>(target.hidden_dim);
  const uint64_t row_b   = h64 * sizeof(uint16_t);
  if (row_b == 0ULL || n_tok64 > (kOrb2MaxBlobBytes / row_b)) {
    return ORB2_SPLICE_SIZE_MISMATCH;
  }
  const uint64_t expected_bytes = n_tok64 * row_b;
  if (desc.payload_bytes != expected_bytes ||
      static_cast<uint64_t>(src_payload_bytes) != expected_bytes ||
      expected_bytes > kOrb2MaxBlobBytes) {
    return ORB2_SPLICE_SIZE_MISMATCH;
  }

  // 10. Overflow-safe destination token bounds check (whole frame must fit without truncation)
  const uint64_t dst_end64 = static_cast<uint64_t>(target.dst_start_tok) + n_tok64;
  if (dst_end64 > static_cast<uint64_t>(target.dst_total_tokens)) {
    return ORB2_SPLICE_OUT_OF_BOUNDS;
  }

  // 11. Optional placeholder token-ID verification (guarantees target span holds ONLY media placeholders)
  if (target.dst_token_ids_opt != nullptr && target.expected_media_token_id >= 0) {
    for (uint32_t i = 0u; i < desc.n_media_tokens; ++i) {
      const int32_t tid = target.dst_token_ids_opt[static_cast<size_t>(target.dst_start_tok) + i];
      if (tid != target.expected_media_token_id) {
        return ORB2_SPLICE_PLACEHOLDER_MISMATCH;
      }
    }
  }

  return ORB2_SPLICE_OK;
}

// =============================================================================
// 6. Host BF16 Splice Entrypoint (`orb2_validate_and_splice_bf16`)
// =============================================================================
// Validates all ORB2 invariants first; if ANY check fails, leaves `dst_embeds_bf16`
// and `dst_prov_tags_opt` 100% UNMODIFIED and returns the exact error status.
//
// `dst_embeds_bf16`: `[dst_total_tokens, hidden_dim]` row-major uint16_t (BF16 bit pattern)
// `src_payload_bf16`: `[n_media_tokens, hidden_dim]` row-major BF16 bytes from ORB2 sidecar
// `dst_prov_tags_opt`: optional `[dst_total_tokens]` NEUTRPRV v2 tag buffer; when non-null,
//   stamped with `desc.prov_tag` (`2` or `5`) across `[dst_start_tok, dst_start_tok + n_media_tokens)`.
inline Orb2SpliceResult orb2_validate_and_splice_bf16(
    uint16_t*                   dst_embeds_bf16,
    uint8_t*                    dst_prov_tags_opt,
    const void*                 src_payload_bf16,
    size_t                      src_payload_bytes,
    const Orb2SpliceDescriptor& desc,
    const Orb2SpliceTarget&     target) noexcept {
  Orb2SpliceResult res{};
  if (!dst_embeds_bf16 || !src_payload_bf16) {
    res.status = ORB2_SPLICE_INVALID_ARG;
    return res;
  }

  const Orb2SpliceStatus st = orb2_validate_splice_request(desc, target, src_payload_bytes);
  if (st != ORB2_SPLICE_OK) {
    res.status = st;
    return res;
  }

  const size_t dst_row_off =
      static_cast<size_t>(target.dst_start_tok) * static_cast<size_t>(target.hidden_dim);
  const size_t copy_bytes = static_cast<size_t>(desc.payload_bytes);

  // Reject aliasing overlap between source and destination slices fail-closed.
  const auto dst_lo = reinterpret_cast<uintptr_t>(dst_embeds_bf16 + dst_row_off);
  const auto dst_hi = dst_lo + copy_bytes;
  const auto src_lo = reinterpret_cast<uintptr_t>(src_payload_bf16);
  const auto src_hi = src_lo + copy_bytes;
  if (dst_hi < dst_lo || src_hi < src_lo || !(dst_hi <= src_lo || src_hi <= dst_lo)) {
    res.status = ORB2_SPLICE_INVALID_ARG;
    return res;
  }

  // Enforce cryptographic SHA-256 low-64 content binding before copying into dst_embeds_bf16.
  const auto* src_bytes = static_cast<const uint8_t*>(src_payload_bf16);
  if (orb2_sha256_lo64(src_bytes, src_payload_bytes) != desc.content_sha256_lo) {
    res.status = ORB2_SPLICE_CORRUPT_HEADER;
    return res;
  }

  // Reject any BF16 NaN/Inf element before touching dst_embeds_bf16 or dst_prov_tags_opt.
  const size_t n_bf16 = copy_bytes / sizeof(uint16_t);
  for (size_t i = 0u; i < n_bf16; ++i) {
    const uint16_t val = orb2_read_le16(src_bytes + i * sizeof(uint16_t));
    if ((val & 0x7F80u) == 0x7F80u) {
      res.status = ORB2_SPLICE_CORRUPT_HEADER;
      return res;
    }
  }

  std::memcpy(dst_embeds_bf16 + dst_row_off, src_payload_bf16, copy_bytes);
  if (dst_prov_tags_opt != nullptr) {
    std::memset(dst_prov_tags_opt + static_cast<size_t>(target.dst_start_tok),
                static_cast<int>(desc.prov_tag),
                static_cast<size_t>(desc.n_media_tokens));
  }

  res.status         = ORB2_SPLICE_OK;
  res.tokens_spliced = desc.n_media_tokens;
  res.bytes_spliced  = desc.payload_bytes;
  res.effective_prov = desc.prov_tag;
  return res;
}

// Convenience overload: decodes raw 80-byte wire header + verifies record CRC32
// over `wire_hdr[0..80) || payload` against `stored_rec_crc32`, then splices.
inline Orb2SpliceResult orb2_validate_wire_and_splice_bf16(
    uint16_t*               dst_embeds_bf16,
    uint8_t*                dst_prov_tags_opt,
    const uint8_t           wire_hdr[kOrb2FrameHeaderBytes],
    const void*             src_payload_bf16,
    size_t                  src_payload_bytes,
    uint32_t                stored_rec_crc32,
    uint32_t                tier_magic,
    uint32_t                slot_id,
    uint64_t                tier_commit_hash,
    const Orb2SpliceTarget& target) noexcept {
  Orb2SpliceResult res{};
  if (!dst_embeds_bf16 || !wire_hdr || !src_payload_bf16) {
    res.status = ORB2_SPLICE_INVALID_ARG;
    return res;
  }

  Orb2SpliceDescriptor desc{};
  const Orb2SpliceStatus dec_st = orb2_decode_wire_frame_header(
      wire_hdr, tier_magic, slot_id, tier_commit_hash, &desc);
  if (dec_st != ORB2_SPLICE_OK) {
    res.status = dec_st;
    return res;
  }

  // Verify trailing record CRC32 over frame_hdr[0..80) || payload before touching destination.
  if (static_cast<uint64_t>(src_payload_bytes) != desc.payload_bytes ||
      desc.payload_bytes > kOrb2MaxBlobBytes) {
    res.status = ORB2_SPLICE_SIZE_MISMATCH;
    return res;
  }
  uint32_t c = orb2_crc32_ieee_update(0xFFFFFFFFu, wire_hdr, kOrb2FrameHeaderBytes);
  c = orb2_crc32_ieee_update(c, static_cast<const uint8_t*>(src_payload_bf16), src_payload_bytes);
  if ((~c) != stored_rec_crc32) {
    res.status = ORB2_SPLICE_CORRUPT_HEADER;
    return res;
  }
  if (orb2_sha256_lo64(static_cast<const uint8_t*>(src_payload_bf16), src_payload_bytes) !=
      desc.content_sha256_lo) {
    res.status = ORB2_SPLICE_CORRUPT_HEADER;
    return res;
  }

  return orb2_validate_and_splice_bf16(
      dst_embeds_bf16, dst_prov_tags_opt, src_payload_bf16, src_payload_bytes, desc, target);
}

// =============================================================================
// 7. Optional CUDA Device Splice Kernel (`0 B` spills; enabled under `__CUDACC__`)
// =============================================================================
#if defined(__CUDACC__)

// Zero-spill contiguous row copy + optional provenance tag stamp for live GPU `d_h`
// `[dst_total_tokens, hidden_dim]` BF16 prefill embedding buffer.
// Grid: n_media_tokens, Block: 256 (0B stack/local; vectorized uint4 when 8-BF16 aligned).
__global__ __launch_bounds__(256)
void k_glimmer_orb2_splice_bf16(
    __nv_bfloat16*       __restrict__ d_dst_embeds,
    uint8_t*             __restrict__ d_dst_prov_opt,
    const __nv_bfloat16* __restrict__ d_src_embeds,
    int32_t                           dst_start_tok,
    int32_t                           n_media_tokens,
    int32_t                           hidden_dim,
    uint8_t                           prov_tag) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (row >= n_media_tokens) return;

  const __nv_bfloat16* src = d_src_embeds + static_cast<size_t>(row) * static_cast<size_t>(hidden_dim);
  __nv_bfloat16*       dst = d_dst_embeds + static_cast<size_t>(dst_start_tok + row) * static_cast<size_t>(hidden_dim);

  if ((hidden_dim & 7) == 0 &&
      (reinterpret_cast<uintptr_t>(src) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    const int32_t n_u4 = hidden_dim >> 3;
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4*       d4 = reinterpret_cast<uint4*>(dst);
    for (int32_t i = tid; i < n_u4; i += 256) {
      d4[i] = __ldg(s4 + i);
    }
  } else {
    for (int32_t d = tid; d < hidden_dim; d += 256) {
      dst[d] = __ldg(src + d);
    }
  }

  if (tid == 0 && d_dst_prov_opt != nullptr) {
    d_dst_prov_opt[dst_start_tok + row] = prov_tag;
  }
}

// Validate on host (fail-closed) then splice device BF16 embeddings into `d_dst_embeds`.
inline Orb2SpliceResult orb2_validate_and_splice_bf16_device(
    __nv_bfloat16*              d_dst_embeds,
    uint8_t*                    d_dst_prov_opt,
    const __nv_bfloat16*        d_src_embeds,
    size_t                      src_payload_bytes,
    const Orb2SpliceDescriptor& desc,
    const Orb2SpliceTarget&     target,
    cudaStream_t                stream) noexcept {
  Orb2SpliceResult res{};
  if (!d_dst_embeds || !d_src_embeds) {
    res.status = ORB2_SPLICE_INVALID_ARG;
    return res;
  }
  const Orb2SpliceStatus st = orb2_validate_splice_request(desc, target, src_payload_bytes);
  if (st != ORB2_SPLICE_OK) {
    res.status = st;
    return res;
  }
  const size_t dst_row_off =
      static_cast<size_t>(target.dst_start_tok) * static_cast<size_t>(target.hidden_dim);
  const size_t copy_bytes = static_cast<size_t>(desc.payload_bytes);
  // Reject aliasing overlap between source and destination slices before __restrict__ kernel launch.
  const auto dst_lo = reinterpret_cast<uintptr_t>(d_dst_embeds + dst_row_off);
  const auto dst_hi = dst_lo + copy_bytes;
  const auto src_lo = reinterpret_cast<uintptr_t>(d_src_embeds);
  const auto src_hi = src_lo + copy_bytes;
  if (dst_hi < dst_lo || src_hi < src_lo || !(dst_hi <= src_lo || src_hi <= dst_lo)) {
    res.status = ORB2_SPLICE_INVALID_ARG;
    return res;
  }
  k_glimmer_orb2_splice_bf16<<<static_cast<unsigned>(desc.n_media_tokens), 256u, 0, stream>>>(
      d_dst_embeds, d_dst_prov_opt, d_src_embeds,
      target.dst_start_tok, static_cast<int32_t>(desc.n_media_tokens),
      target.hidden_dim, desc.prov_tag);
  if (cudaGetLastError() != cudaSuccess) {
    res.status = ORB2_SPLICE_CUDA_ERROR;
    return res;
  }
  res.status         = ORB2_SPLICE_OK;
  res.tokens_spliced = desc.n_media_tokens;
  res.bytes_spliced  = desc.payload_bytes;
  res.effective_prov = desc.prov_tag;
  return res;
}

#endif  // __CUDACC__

}  // namespace glimmer_orb2

#endif  // STRATA_GLIMMER_ORB2_SPLICE_CUH
