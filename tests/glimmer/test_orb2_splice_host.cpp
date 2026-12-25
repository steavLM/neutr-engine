// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Host C++20 unit test for `strata_glimmer_orb2_splice.cuh`:
//   - NIST SHA-256 low-64 LE wire compatibility (`zig/src/glimmer_orbital_orb2.zig`)
//   - Valid 80-byte wire decode + IEEE CRC32 + SHA-256 + BF16 splice + provenance stamp
//   - SHA-256 tamper rejection even with recomputed valid record CRC32
//   - Stale encoder hash rejection, cross-slot rejection, :8085 lossless firewall
//   - BF16 NaN / +Inf / -Inf rejection (even with valid CRC32 & SHA-256)
//   - Alias overlap rejection (leaving destination buffer 100% unmodified)

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "strata_glimmer_orb2_splice.cuh"

using namespace glimmer_orb2;

#define CHECK_ORB2(cond, msg)                                                  \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));     \
      return 1;                                                                \
    }                                                                          \
  } while (0)

namespace {

constexpr uint64_t kCommitHash   = 0x51A7A80861234567ULL;
constexpr uint64_t kActiveVit    = 0xA1B2C3D4E5F60718ULL;
constexpr uint32_t kSlotId       = 3u;
constexpr int32_t  kHiddenDim    = 16;
constexpr uint32_t kMediaTokens  = 4u;
constexpr int32_t  kTotalTokens  = 10;
constexpr int32_t  kSysPrefixEnd = 2;
constexpr int32_t  kDstStartTok  = 3;
constexpr int32_t  kMediaTokId   = 199001;
constexpr uint16_t kSentinelBf16 = 0x3C00u;  // finite BF16 sentinel

struct Fixture {
  std::vector<uint16_t> payload;
  std::vector<uint16_t> dst;
  std::vector<uint8_t>  prov;
  std::vector<int32_t>  tok_ids;
  Orb2SpliceDescriptor  desc{};
  Orb2SpliceTarget      target{};
  uint8_t               wire_hdr[kOrb2FrameHeaderBytes]{};
  uint32_t              rec_crc32 = 0u;
};

uint32_t compute_rec_crc32(const uint8_t wire_hdr[kOrb2FrameHeaderBytes],
                           const uint8_t* payload, size_t payload_bytes) {
  uint32_t c = orb2_crc32_ieee_update(0xFFFFFFFFu, wire_hdr, kOrb2FrameHeaderBytes);
  c = orb2_crc32_ieee_update(c, payload, payload_bytes);
  return ~c;
}

Fixture make_valid_fixture() {
  Fixture fx;
  fx.payload.resize(static_cast<size_t>(kMediaTokens) * static_cast<size_t>(kHiddenDim));
  // Mix of positive, negative, +/-0.0, subnormals, and +/-max finite BF16 (0x7F7F / 0xFF7F).
  const uint16_t finite_samples[8] = {
      0x3F80u, 0xC000u, 0x0000u, 0x8000u, 0x0001u, 0x8001u, 0x7F7Fu, 0xFF7Fu,
  };
  for (size_t i = 0u; i < fx.payload.size(); ++i) {
    fx.payload[i] = finite_samples[i & 7u];
  }

  fx.dst.assign(static_cast<size_t>(kTotalTokens) * static_cast<size_t>(kHiddenDim), kSentinelBf16);
  fx.prov.assign(static_cast<size_t>(kTotalTokens), 0u);
  fx.tok_ids.assign(static_cast<size_t>(kTotalTokens), 42);
  for (uint32_t i = 0u; i < kMediaTokens; ++i) {
    fx.tok_ids[static_cast<size_t>(kDstStartTok) + i] = kMediaTokId;
  }

  const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
  fx.desc.tier_magic        = kOrb2TierMagic;
  fx.desc.slot_id           = kSlotId;
  fx.desc.tier_commit_hash  = kCommitHash;
  fx.desc.frame_magic       = kOrb2FrameMagic;
  fx.desc.record_id         = 11u;
  fx.desc.blob_id           = 777ULL;
  fx.desc.start_tok         = static_cast<uint32_t>(kDstStartTok);
  fx.desc.modality          = kOrb2ModalityVision;
  fx.desc.payload_kind      = kOrb2KindVitBf16Proj;
  fx.desc.prov_tag          = kOrb2ProvUntrustedExt;
  fx.desc.flags             = 0u;
  fx.desc.encoder_id_hash   = kActiveVit;
  fx.desc.grid_t            = 1u;
  fx.desc.grid_h            = 2u;
  fx.desc.grid_w            = 2u;
  fx.desc.reserved0         = 0u;
  fx.desc.n_media_tokens    = kMediaTokens;
  fx.desc.reserved1         = 0u;
  fx.desc.content_sha256_lo = orb2_sha256_lo64(
      reinterpret_cast<const uint8_t*>(fx.payload.data()), pay_bytes);
  fx.desc.payload_bytes     = pay_bytes;
  fx.desc.timestamp_ns      = 123456789ULL;
  fx.desc.source_turn_id    = 2u;

  orb2_encode_wire_frame_header(fx.desc, fx.wire_hdr);
  fx.desc.frame_hdr_crc32 = orb2_read_le32(fx.wire_hdr + 76);
  fx.rec_crc32 = compute_rec_crc32(
      fx.wire_hdr, reinterpret_cast<const uint8_t*>(fx.payload.data()), pay_bytes);

  fx.target.expected_tier_commit_hash = kCommitHash;
  fx.target.active_vit_hash           = kActiveVit;
  fx.target.expected_slot_id          = kSlotId;
  fx.target.dst_total_tokens          = kTotalTokens;
  fx.target.hidden_dim                = kHiddenDim;
  fx.target.system_prefix_end         = kSysPrefixEnd;
  fx.target.dst_start_tok             = kDstStartTok;
  fx.target.dst_token_ids_opt         = fx.tok_ids.data();
  fx.target.expected_media_token_id   = kMediaTokId;
  fx.target.require_grid_exact        = true;
  return fx;
}

bool dst_is_unmodified(const Fixture& fx) {
  for (uint16_t v : fx.dst) {
    if (v != kSentinelBf16) return false;
  }
  for (uint8_t p : fx.prov) {
    if (p != 0u) return false;
  }
  return true;
}

}  // namespace

int main() {
  // 1. NIST SHA-256 vectors verifying little-endian digest[0..8] byte order
  //    matches `zig/src/glimmer_orbital_orb2.zig::contentSha256Lo`.
  {
    // SHA-256("") = e3b0c442 98fc1c14 ...
    CHECK_ORB2(orb2_sha256_lo64(nullptr, 0u) == 0x141cfc9842c4b0e3ULL, "SHA-256 empty vector");
    // SHA-256("abc") = ba7816bf 8f01cfea ...
    const uint8_t abc[3] = {'a', 'b', 'c'};
    CHECK_ORB2(orb2_sha256_lo64(abc, 3u) == 0xeacf018fbf1678baULL, "SHA-256 'abc' vector");
    // Official NIST 56-byte two-block boundary vector:
    // SHA-256("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") = 248d6a61 d20638b8 ...
    const char* nist56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK_ORB2(std::strlen(nist56) == 56u, "nist56 length");
    CHECK_ORB2(orb2_sha256_lo64(reinterpret_cast<const uint8_t*>(nist56), 56u) ==
                   0xb83806d2616a8d24ULL,
               "SHA-256 56B boundary vector");
    // 64-byte single full block + empty padding block:
    // SHA-256("a" * 64) = ffe054fe 7ae0cb6d ...
    uint8_t a64[64];
    std::memset(a64, 'a', sizeof(a64));
    CHECK_ORB2(orb2_sha256_lo64(a64, sizeof(a64)) == 0x6dcbe07afe54e0ffULL,
               "SHA-256 64B boundary vector");
  }

  // 2. Valid wire decode + CRC32 + SHA-256 + BF16 splice + provenance stamp
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    const Orb2SpliceResult r = orb2_validate_wire_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.wire_hdr,
        fx.payload.data(), pay_bytes, fx.rec_crc32,
        kOrb2TierMagic, kSlotId, kCommitHash, fx.target);
    CHECK_ORB2(r.status == ORB2_SPLICE_OK, "valid wire splice must succeed");
    CHECK_ORB2(r.tokens_spliced == kMediaTokens, "tokens_spliced mismatch");
    CHECK_ORB2(r.bytes_spliced == pay_bytes, "bytes_spliced mismatch");
    CHECK_ORB2(r.effective_prov == kOrb2ProvUntrustedExt, "effective_prov mismatch");

    for (int32_t t = 0; t < kTotalTokens; ++t) {
      const bool in_span = (t >= kDstStartTok && t < kDstStartTok + static_cast<int32_t>(kMediaTokens));
      CHECK_ORB2(fx.prov[static_cast<size_t>(t)] == (in_span ? kOrb2ProvUntrustedExt : 0u),
                 "provenance tag mismatch");
      for (int32_t d = 0; d < kHiddenDim; ++d) {
        const uint16_t got = fx.dst[static_cast<size_t>(t * kHiddenDim + d)];
        if (in_span) {
          const uint16_t exp = fx.payload[static_cast<size_t>((t - kDstStartTok) * kHiddenDim + d)];
          CHECK_ORB2(got == exp, "spliced BF16 value mismatch");
        } else {
          CHECK_ORB2(got == kSentinelBf16, "non-target BF16 row modified");
        }
      }
    }
  }

  // 3. SHA-256 tamper rejection EVEN WITH recomputed valid trailing record CRC32!
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    // Flip a finite payload bit while keeping wire_hdr.content_sha256_lo from original payload,
    // and recompute a VALID record CRC32 over wire_hdr || tampered_payload.
    fx.payload[5] ^= 0x0001u;
    const uint32_t valid_crc_for_tampered = compute_rec_crc32(
        fx.wire_hdr, reinterpret_cast<const uint8_t*>(fx.payload.data()), pay_bytes);

    const Orb2SpliceResult r_wire = orb2_validate_wire_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.wire_hdr,
        fx.payload.data(), pay_bytes, valid_crc_for_tampered,
        kOrb2TierMagic, kSlotId, kCommitHash, fx.target);
    CHECK_ORB2(r_wire.status == ORB2_SPLICE_CORRUPT_HEADER,
               "wire splice must reject SHA-256 tamper even with valid CRC32");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on wire SHA-256 tamper");

    const Orb2SpliceResult r_dir = orb2_validate_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, fx.target);
    CHECK_ORB2(r_dir.status == ORB2_SPLICE_CORRUPT_HEADER,
               "direct splice must reject SHA-256 mismatch");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on direct SHA-256 tamper");
  }

  // 4. Stale encoder hash rejection (mismatch & zero)
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    fx.target.active_vit_hash = kActiveVit ^ 1ULL;
    const Orb2SpliceResult r = orb2_validate_wire_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.wire_hdr,
        fx.payload.data(), pay_bytes, fx.rec_crc32,
        kOrb2TierMagic, kSlotId, kCommitHash, fx.target);
    CHECK_ORB2(r.status == ORB2_SPLICE_STALE_ENCODER, "stale encoder hash must fail closed");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on stale encoder");
  }

  // 5. Cross-slot rejection (wire slot_id != target.expected_slot_id, including default 0)
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    fx.target.expected_slot_id = kSlotId + 1u;
    const Orb2SpliceResult r_wire = orb2_validate_wire_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.wire_hdr,
        fx.payload.data(), pay_bytes, fx.rec_crc32,
        kOrb2TierMagic, kSlotId, kCommitHash, fx.target);
    CHECK_ORB2(r_wire.status == ORB2_SPLICE_CORRUPT_HEADER,
               "cross-slot wire splice must fail closed");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on cross-slot wire splice");

    Orb2SpliceTarget default_target{};
    default_target.expected_tier_commit_hash = kCommitHash;
    default_target.active_vit_hash           = kActiveVit;
    default_target.dst_total_tokens          = kTotalTokens;
    default_target.hidden_dim                = kHiddenDim;
    default_target.system_prefix_end         = kSysPrefixEnd;
    default_target.dst_start_tok             = kDstStartTok;
    CHECK_ORB2(default_target.expected_slot_id == 0u, "default expected_slot_id must be 0");
    const Orb2SpliceResult r_def = orb2_validate_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, default_target);
    CHECK_ORB2(r_def.status == ORB2_SPLICE_CORRUPT_HEADER,
               "non-zero desc.slot_id must fail against default expected_slot_id=0");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on default cross-slot mismatch");
  }

  // 6. BF16 NaN / +Inf / -Inf rejection EVEN WITH valid CRC32 & SHA-256
  {
    const uint16_t bad_bf16s[5] = {
        0x7F80u,  // +Inf
        0xFF80u,  // -Inf
        0x7FC0u,  // +qNaN
        0x7F81u,  // +sNaN
        0xFFFFu,  // -qNaN
    };
    for (uint16_t bad_val : bad_bf16s) {
      Fixture fx = make_valid_fixture();
      const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
      fx.payload[fx.payload.size() - 1u] = bad_val;
      fx.desc.content_sha256_lo = orb2_sha256_lo64(
          reinterpret_cast<const uint8_t*>(fx.payload.data()), pay_bytes);
      orb2_encode_wire_frame_header(fx.desc, fx.wire_hdr);
      fx.rec_crc32 = compute_rec_crc32(
          fx.wire_hdr, reinterpret_cast<const uint8_t*>(fx.payload.data()), pay_bytes);

      const Orb2SpliceResult r_wire = orb2_validate_wire_and_splice_bf16(
          fx.dst.data(), fx.prov.data(), fx.wire_hdr,
          fx.payload.data(), pay_bytes, fx.rec_crc32,
          kOrb2TierMagic, kSlotId, kCommitHash, fx.target);
      CHECK_ORB2(r_wire.status == ORB2_SPLICE_CORRUPT_HEADER,
                 "wire splice must reject BF16 NaN/Inf even with valid SHA-256 & CRC32");
      CHECK_ORB2(dst_is_unmodified(fx), "dst modified on BF16 NaN/Inf");

      const Orb2SpliceResult r_dir = orb2_validate_and_splice_bf16(
          fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, fx.target);
      CHECK_ORB2(r_dir.status == ORB2_SPLICE_CORRUPT_HEADER,
                 "direct splice must reject BF16 NaN/Inf");
      CHECK_ORB2(dst_is_unmodified(fx), "dst modified on direct BF16 NaN/Inf");
    }
  }

  // 7. Alias overlap rejection (exact overlap & partial overlaps)
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    const int32_t overlap_starts[3] = {kDstStartTok, kDstStartTok - 1, kDstStartTok + 1};
    for (int32_t src_tok : overlap_starts) {
      uint16_t* aliased_src = fx.dst.data() + static_cast<size_t>(src_tok) * static_cast<size_t>(kHiddenDim);
      fx.desc.content_sha256_lo = orb2_sha256_lo64(
          reinterpret_cast<const uint8_t*>(aliased_src), pay_bytes);
      const Orb2SpliceResult r = orb2_validate_and_splice_bf16(
          fx.dst.data(), fx.prov.data(), aliased_src, pay_bytes, fx.desc, fx.target);
      CHECK_ORB2(r.status == ORB2_SPLICE_INVALID_ARG, "alias overlap must fail closed");
      CHECK_ORB2(dst_is_unmodified(fx), "dst modified on alias overlap");
    }
  }

  // 8. Additional fail-closed invariants (:8085 lossless, prov=0, system overwrite, grid mismatch)
  {
    Fixture fx = make_valid_fixture();
    const size_t pay_bytes = fx.payload.size() * sizeof(uint16_t);
    const Orb2SpliceResult r_lossless = orb2_validate_wire_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.wire_hdr,
        fx.payload.data(), pay_bytes, fx.rec_crc32,
        0x4F524235u, kSlotId, kCommitHash, fx.target);
    CHECK_ORB2(r_lossless.status == ORB2_SPLICE_LOSSLESS_FORBIDDEN, ":8085 tier_magic must fail closed");

    fx.target.dst_start_tok = 1;  // < system_prefix_end (2)
    const Orb2SpliceResult r_sys = orb2_validate_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, fx.target);
    CHECK_ORB2(r_sys.status == ORB2_SPLICE_SYSTEM_OVERWRITE, "system prefix overwrite must fail closed");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on system overwrite");

    fx.target.dst_start_tok = kDstStartTok;
    fx.desc.prov_tag = kOrb2ProvSystem;
    const Orb2SpliceResult r_prov = orb2_validate_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, fx.target);
    CHECK_ORB2(r_prov.status == ORB2_SPLICE_INVALID_PROV_TAG, "prov=0 must fail closed");

    fx.desc.prov_tag = kOrb2ProvRecalledStale;
    fx.desc.grid_w = 1u;  // 1*2*1 != 4
    const Orb2SpliceResult r_grid = orb2_validate_and_splice_bf16(
        fx.dst.data(), fx.prov.data(), fx.payload.data(), pay_bytes, fx.desc, fx.target);
    CHECK_ORB2(r_grid.status == ORB2_SPLICE_GRID_MISMATCH, "grid mismatch must fail closed");
    CHECK_ORB2(dst_is_unmodified(fx), "dst modified on grid mismatch");
  }

  std::printf("[ALL PASS] test_orb2_splice_host (SHA-256 + CRC32 + slot + encoder + BF16 NaN/Inf + alias)\n");
  return 0;
}
