// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Host unit test for neutr_orbital_tp_sync.cuh & wire parity with
// engines/qwen/strata_qwen_orbital_c2c.cuh.
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "strata_qwen_orbital_c2c.cuh"
#include "neutr_orbital_tp_sync.cuh"

#define TEST_CHECK(expr)                                                          \
  do {                                                                            \
    if (!(expr)) {                                                                \
      std::fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n",                    \
                   __FILE__, __LINE__, #expr);                                    \
      std::fflush(stderr);                                                        \
      std::_Exit(1);                                                              \
    }                                                                             \
  } while (0)

static_assert(sizeof(neutr::orbital_tp::OrbitalForcedFrame) ==
                  sizeof(strata::orbital_c2c::QwenOrbitalForcedBlocks),
              "OrbitalForcedFrame size mismatch with QwenOrbitalForcedBlocks");
static_assert(alignof(neutr::orbital_tp::OrbitalForcedFrame) ==
                  alignof(strata::orbital_c2c::QwenOrbitalForcedBlocks),
              "OrbitalForcedFrame alignment mismatch");
static_assert(neutr::orbital_tp::kTierMagic == strata::orbital_c2c::kTierMagic,
              "tier_magic mismatch");

static constexpr uint64_t kHash = 0x4F52425380860001ULL;

int main() {
  using namespace neutr::orbital_tp;

  // 1. Checksum parity between Qwen publisher and neutr_orbital_tp_sync
  strata::orbital_c2c::QwenOrbitalForcedBlocks qentry{};
  const uint32_t raw_blks[] = {50u, 10u, 11u, 10u, 200u, 1000u};
  const uint32_t seq = strata::orbital_c2c::host_publish_orbital_forced(
      &qentry, 3, kHash, raw_blks, 6u, 4096, 2048u, 1u);
  TEST_CHECK(seq == 2u);

  OrbitalForcedFrame mirror{};
  std::memcpy(&mirror, &qentry, sizeof(mirror));
  TEST_CHECK(compute_forced_checksum_xor(mirror) == qentry.checksum_xor);
  TEST_CHECK(validate_forced_frame(mirror, 3, kHash) == STATUS_OK);

  // Reject invalid frame.flags (> 1 or flags == 0 when count > 0)
  {
    OrbitalForcedFrame bad_flags = mirror;
    bad_flags.flags = 2u;
    bad_flags.checksum_xor = compute_forced_checksum_xor(bad_flags);
    TEST_CHECK(validate_forced_frame(bad_flags, 3, kHash) == STATUS_BAD_CHECKSUM);

    bad_flags = mirror;
    bad_flags.flags = 0u;
    bad_flags.checksum_xor = compute_forced_checksum_xor(bad_flags);
    TEST_CHECK(validate_forced_frame(bad_flags, 3, kHash) == STATUS_BAD_CHECKSUM);

    OrbitalForcedFrame empty_ok = mirror;
    empty_ok.count = 0u;
    empty_ok.flags = 0u;
    empty_ok.checksum_xor = compute_forced_checksum_xor(empty_ok);
    TEST_CHECK(validate_forced_frame(empty_ok, 3, kHash) == STATUS_OK);
  }

  // 2. Rank-0 snapshot + Stage-3b span builder (L1=32 tok, pad [-64, +32), cap 2048)
  OrbitalStepSnapshot snap{};
  const OrbitalStatus st = snapshot_orbital_ring_entry(&mirror, 3, kHash, 42ULL, &snap);
  TEST_CHECK(st == STATUS_OK);
  TEST_CHECK(snap.rank0_seq_gen == 2u);

  snap.span_count = build_photon_refresh_spans(
      snap.frame, /*l1_shift=*/5, /*l1_tokens=*/32,
      /*pad_left=*/64, /*pad_right=*/32,
      /*comp_end=*/10000, /*max_coalesce_len=*/2048, /*max_total_tokens=*/8192,
      snap.spans, kMaxBroadcastSpans);
  finalize_snapshot_checksums(&snap);
  // Sorted unique: 10 (320..352 -> 256..384), 11 (352..384 -> 288..416) -> coalesced 256..416
  //                50 (1600..1632 -> 1536..1664)
  //                200 (6400..6432 -> 6336..6464)
  //                1000 (32000 >= comp_end=10000 -> dropped)
  TEST_CHECK(snap.span_count == 3u);
  TEST_CHECK(snap.spans[0].beg == 256 && snap.spans[0].end == 416);
  TEST_CHECK(snap.spans[1].beg == 1536 && snap.spans[1].end == 1664);
  TEST_CHECK(snap.spans[2].beg == 6336 && snap.spans[2].end == 6464);

  // 3. Round-trip serialize -> deserialize -> Rank-1 validation
  uint8_t wire[sizeof(OrbitalStepSnapshot)];
  serialize_snapshot_le(snap, wire);
  OrbitalStepSnapshot r1_snap{};
  TEST_CHECK(deserialize_snapshot_le(wire, sizeof(wire), 3, kHash, 42ULL, &r1_snap));
  TEST_CHECK(!validate_broadcast_snapshot(r1_snap, 2, kHash, 42ULL));             // slot mismatch
  TEST_CHECK(!validate_broadcast_snapshot(r1_snap, 3, kHash ^ 1ULL, 42ULL));      // hash mismatch
  TEST_CHECK(!validate_broadcast_snapshot(r1_snap, 3, 0ULL, 42ULL));              // zero hash
  TEST_CHECK(!validate_broadcast_snapshot(r1_snap, 3, kHash, 43ULL));             // epoch mismatch
  TEST_CHECK(validate_broadcast_snapshot(r1_snap, 3, kHash, 42ULL, 6464));        // exact max_span_end
  TEST_CHECK(!validate_broadcast_snapshot(r1_snap, 3, kHash, 42ULL, 6463));       // exceeds max_span_end

  // Reject unknown snapshot flag bits
  {
    OrbitalStepSnapshot bad_sf = r1_snap;
    bad_sf.flags |= (1u << 4);
    bad_sf.hdr_checksum_xor = compute_snapshot_hdr_xor(bad_sf);
    TEST_CHECK(!validate_broadcast_snapshot(bad_sf, 3, kHash, 42ULL));
  }

  // 4. Adversarial bit-flips rejected on wire and out_snap zeroed on failure
  wire[offsetof(OrbitalStepSnapshot, frame) + offsetof(OrbitalForcedFrame, blk_ids)] ^= 1u;
  TEST_CHECK(!deserialize_snapshot_le(wire, sizeof(wire), 3, kHash, 42ULL, &r1_snap));
  TEST_CHECK(r1_snap.wire_magic == 0u && r1_snap.rank0_seq_gen == 0u && r1_snap.frame.count == 0u);
  serialize_snapshot_le(snap, wire);
  wire[offsetof(OrbitalStepSnapshot, spans)] ^= 0x80u;
  TEST_CHECK(!deserialize_snapshot_le(wire, sizeof(wire), 3, kHash, 42ULL, &r1_snap));
  TEST_CHECK(r1_snap.wire_magic == 0u && r1_snap.span_count == 0u);

  // 5. Torn seqlock (odd seq_gen), bad magic, bad hash, bad count, non-zero reserved[]
  OrbitalForcedFrame bad = mirror;
  bad.seq_gen = 3u;
  TEST_CHECK(snapshot_orbital_ring_entry(&bad, 3, kHash, 43ULL, &snap) == STATUS_TORN);
  TEST_CHECK(validate_broadcast_snapshot(snap, 3, kHash, 43ULL));  // valid empty reject envelope!
  TEST_CHECK(!validate_broadcast_snapshot(snap, 3, 0ULL, 43ULL));  // zero hash always rejected!
  {
    // Non-STATUS_OK envelope with leaked non-zero frame or rank0_seq_gen MUST be rejected
    OrbitalStepSnapshot leaked = snap;
    leaked.rank0_seq_gen = 2u;
    finalize_snapshot_checksums(&leaked);
    TEST_CHECK(!validate_broadcast_snapshot(leaked, 3, kHash, 43ULL));

    leaked = snap;
    leaked.frame.tier_magic = kTierMagic;
    finalize_snapshot_checksums(&leaked);
    TEST_CHECK(!validate_broadcast_snapshot(leaked, 3, kHash, 43ULL));
  }

  bad = mirror;
  bad.tier_magic = 0xDEADBEEFu;
  TEST_CHECK(snapshot_orbital_ring_entry(&bad, 3, kHash, 44ULL, &snap) == STATUS_BAD_MAGIC);
  TEST_CHECK(!validate_broadcast_snapshot(snap, 3, kHash, 44ULL));  // fail closed on corruption!

  bad = mirror;
  bad.tier_commit_hash = kHash + 1ULL;
  TEST_CHECK(snapshot_orbital_ring_entry(&bad, 3, kHash, 45ULL, &snap) == STATUS_BAD_HASH);
  TEST_CHECK(!validate_broadcast_snapshot(snap, 3, kHash, 45ULL));

  bad = mirror;
  bad.count = 129u;
  TEST_CHECK(snapshot_orbital_ring_entry(&bad, 3, kHash, 46ULL, &snap) == STATUS_BAD_COUNT);
  TEST_CHECK(!validate_broadcast_snapshot(snap, 3, kHash, 46ULL));

  bad = mirror;
  bad.reserved[2] = 1u;
  bad.checksum_xor = compute_forced_checksum_xor(bad);
  TEST_CHECK(snapshot_orbital_ring_entry(&bad, 3, kHash, 47ULL, &snap) == STATUS_BAD_CHECKSUM);
  TEST_CHECK(!validate_broadcast_snapshot(snap, 3, kHash, 47ULL));

  // 6. Total-token cap in span builder
  OrbitalRefreshSpan capped[kMaxBroadcastSpans];
  const uint32_t cn = build_photon_refresh_spans(
      mirror, 5, 32, 64, 32, 10000, 2048, /*max_total_tokens=*/200, capped, kMaxBroadcastSpans);
  TEST_CHECK(cn == 2u);
  TEST_CHECK(capped[0].beg == 256 && capped[0].end == 416);   // 160 toks
  TEST_CHECK(capped[1].beg == 1536 && capped[1].end == 1576); // +40 toks = 200

  // 7. Cross-rank agreement check
  const uint32_t seq_ok[2] = {2u, 2u};
  const uint32_t ck_ok[2]  = {mirror.checksum_xor, mirror.checksum_xor};
  const uint32_t sp_ok[2]  = {snap.span_checksum_xor, snap.span_checksum_xor};
  TEST_CHECK(verify_rank_agreement(seq_ok, ck_ok, sp_ok, 2));
  const uint32_t seq_div[2] = {2u, 4u};
  TEST_CHECK(!verify_rank_agreement(seq_div, ck_ok, sp_ok, 2));
  const uint32_t ck_div[2]  = {mirror.checksum_xor, mirror.checksum_xor ^ 1u};
  TEST_CHECK(!verify_rank_agreement(seq_ok, ck_div, sp_ok, 2));

  // 8. Null / lossless fail-closed
  TEST_CHECK(snapshot_orbital_ring_entry(nullptr, 0, kHash, 1ULL, &snap) == STATUS_NONE);
  TEST_CHECK(validate_broadcast_snapshot(snap, 0, kHash, 1ULL));
  TEST_CHECK(snapshot_orbital_ring_entry(&mirror, 3, 0ULL, 1ULL, &snap) == STATUS_DISABLED);

  // 9. Regression: overlapping padded blocks exceeding max_coalesce_len MUST stay
  //    strictly non-overlapping, respect max_total_tokens, and pass validate_broadcast_snapshot!
  {
    strata::orbital_c2c::QwenOrbitalForcedBlocks ov_entry{};
    const uint32_t ov_blks[] = {10u, 11u, 12u, 13u, 14u};
    TEST_CHECK(strata::orbital_c2c::host_publish_orbital_forced(
                   &ov_entry, 1, kHash, ov_blks, 5u, 4096, 2048u, 1u) == 2u);
    OrbitalForcedFrame ov_frame{};
    std::memcpy(&ov_frame, &ov_entry, sizeof(ov_frame));
    OrbitalStepSnapshot ov_snap{};
    TEST_CHECK(snapshot_orbital_ring_entry(&ov_frame, 1, kHash, 77ULL, &ov_snap) == STATUS_OK);
    // Block 10: [256, 384) len=128; Block 11: [288, 416) coalesces -> [256, 416) len=160;
    // Block 12: [320, 448) exceeds max_coalesce_len=160 -> clamped to [416, 448);
    // Block 13: [352, 480) -> coalesces with [416, 448) -> [416, 480);
    // Block 14: [384, 512) -> coalesces with [416, 480) -> [416, 512).
    ov_snap.span_count = build_photon_refresh_spans(
        ov_snap.frame, /*l1_shift=*/5, /*l1_tokens=*/32,
        /*pad_left=*/64, /*pad_right=*/32,
        /*comp_end=*/10000, /*max_coalesce_len=*/160, /*max_total_tokens=*/8192,
        ov_snap.spans, kMaxBroadcastSpans);
    finalize_snapshot_checksums(&ov_snap);
    TEST_CHECK(ov_snap.span_count == 2u);
    TEST_CHECK(ov_snap.spans[0].beg == 256 && ov_snap.spans[0].end == 416);
    TEST_CHECK(ov_snap.spans[1].beg == 416 && ov_snap.spans[1].end == 512);
    for (uint32_t i = 0u; i < ov_snap.span_count; ++i) {
      TEST_CHECK(ov_snap.spans[i].beg >= 0 && ov_snap.spans[i].end > ov_snap.spans[i].beg);
      if (i > 0u) TEST_CHECK(ov_snap.spans[i].beg >= ov_snap.spans[i - 1u].end);
    }
    TEST_CHECK(validate_broadcast_snapshot(ov_snap, 1, kHash, 77ULL));

    // Also verify max_total_tokens accounting across the non-coalesced overlap boundary
    OrbitalRefreshSpan ov_capped[kMaxBroadcastSpans];
    const uint32_t ov_cn = build_photon_refresh_spans(
        ov_snap.frame, 5, 32, 64, 32, 10000, 160, /*max_total_tokens=*/180,
        ov_capped, kMaxBroadcastSpans);
    TEST_CHECK(ov_cn == 2u);
    TEST_CHECK(ov_capped[0].beg == 256 && ov_capped[0].end == 416);  // 160 toks
    TEST_CHECK(ov_capped[1].beg == 416 && ov_capped[1].end == 436);  // +20 toks = 180

    // Guard l1_shift >= 31, int64 b_start + l1_tokens clamping, and unknown snapshot_status
    TEST_CHECK(build_photon_refresh_spans(
                   ov_snap.frame, /*l1_shift=*/31, 32, 0, 0, 10000, 2048, 0,
                   ov_capped, kMaxBroadcastSpans) == 0u);
    OrbitalForcedFrame big_f = ov_frame;
    big_f.count = 1u;
    big_f.blk_ids[0] = static_cast<uint32_t>(INT_MAX - 8);
    const uint32_t bn = build_photon_refresh_spans(
        big_f, /*l1_shift=*/0, /*l1_tokens=*/64, /*pad_left=*/0, /*pad_right=*/64,
        /*comp_end=*/INT_MAX, /*max_coalesce_len=*/2048, /*max_total_tokens=*/0,
        ov_capped, kMaxBroadcastSpans);
    TEST_CHECK(bn == 1u);
    TEST_CHECK(ov_capped[0].beg == INT_MAX - 8 && ov_capped[0].end == INT_MAX);

    OrbitalStepSnapshot bad_status_snap = ov_snap;
    bad_status_snap.span_count = 0u;
    bad_status_snap.snapshot_status = STATUS_BAD_SNAPSHOT + 1u;
    finalize_snapshot_checksums(&bad_status_snap);
    TEST_CHECK(!validate_broadcast_snapshot(bad_status_snap, 1, kHash, 77ULL));
  }

  std::printf("PASS: test_orbital_tp_sync (9/9 groups, snapshot=%zuB, frame=%zuB)\n",
              sizeof(OrbitalStepSnapshot), sizeof(OrbitalForcedFrame));
  return 0;
}
