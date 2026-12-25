// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Host 2-thread test for DistGroup::broadcast_orbital_snapshot_host.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

#include "neutr_dist_comm.cuh"

#define TEST_CHECK(expr)                                                          \
  do {                                                                            \
    if (!(expr)) {                                                                \
      std::fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n",                    \
                   __FILE__, __LINE__, #expr);                                    \
      std::fflush(stderr);                                                        \
      std::_Exit(1);                                                              \
    }                                                                             \
  } while (0)

static constexpr uint64_t kHash = 0x4F52425380860001ULL;

int main() {
  using namespace neutr::orbital_tp;

  // Reject out-of-range world_size in GroupRegistry::acquire
  TEST_CHECK(neutr_dist::GroupRegistry::instance().acquire(9001, 0) == nullptr);
  TEST_CHECK(neutr_dist::GroupRegistry::instance().acquire(9002, neutr_dist::kMaxWorldSize + 1) == nullptr);

  neutr_dist::DistGroup grp(1, 2);
  grp.register_rank_cpu(0);
  grp.register_rank_cpu(1);

  // Build valid frame + snapshot on Rank 0
  OrbitalForcedFrame f{};
  f.seq_gen = 6u;
  f.seq_commit = 6u;
  f.tier_magic = kTierMagic;
  f.count = 2u;
  f.tier_commit_hash = kHash;
  f.slot_id = 0;
  f.query_pos = 2048;
  f.flags = 1u;
  f.blk_ids[0] = 12u;
  f.blk_ids[1] = 44u;
  f.checksum_xor = compute_forced_checksum_xor(f);

  OrbitalStepSnapshot r0_snap{};
  TEST_CHECK(snapshot_orbital_ring_entry(&f, 0, kHash, 99ULL, &r0_snap) == STATUS_OK);
  r0_snap.span_count = build_photon_refresh_spans(
      r0_snap.frame, 5, 32, 64, 32, 4096, 2048, 8192, r0_snap.spans, kMaxBroadcastSpans);
  finalize_snapshot_checksums(&r0_snap);

  OrbitalStepSnapshot got[2]{};
  bool ok[2]{false, false};
  std::thread t0([&] {
    ok[0] = grp.broadcast_orbital_snapshot_host(0, &r0_snap, 0, kHash, 99ULL, &got[0]);
  });
  std::thread t1([&] {
    ok[1] = grp.broadcast_orbital_snapshot_host(1, nullptr, 0, kHash, 99ULL, &got[1]);
  });
  t0.join();
  t1.join();
  TEST_CHECK(ok[0] && ok[1]);
  TEST_CHECK(got[0].rank0_seq_gen == 6u && got[1].rank0_seq_gen == 6u);
  TEST_CHECK(got[0].frame.checksum_xor == got[1].frame.checksum_xor);
  TEST_CHECK(got[0].span_count == 2u && got[1].span_count == 2u);
  TEST_CHECK(got[0].spans[0].beg == got[1].spans[0].beg && got[0].spans[1].end == got[1].spans[1].end);

  // Corrupted frame fails closed on BOTH ranks (matching expected_epoch = 99ULL so checksum catches flip)!
  OrbitalStepSnapshot bad_snap = r0_snap;
  bad_snap.frame.blk_ids[0] ^= 1u;
  bool bad_ok[2]{true, true};
  std::thread b0([&] {
    bad_ok[0] = grp.broadcast_orbital_snapshot_host(0, &bad_snap, 0, kHash, 99ULL, &got[0]);
  });
  std::thread b1([&] {
    bad_ok[1] = grp.broadcast_orbital_snapshot_host(1, nullptr, 0, kHash, 99ULL, &got[1]);
  });
  b0.join();
  b1.join();
  TEST_CHECK(!bad_ok[0] && !bad_ok[1]);
  TEST_CHECK(got[0].rank0_seq_gen == 0u && got[1].rank0_seq_gen == 0u);

  // Valid snapshot with epoch mismatch (expected_epoch = 100ULL vs snap.step_epoch = 99ULL) fails closed on BOTH ranks!
  bool epoch_ok[2]{true, true};
  std::thread e0([&] {
    epoch_ok[0] = grp.broadcast_orbital_snapshot_host(0, &r0_snap, 0, kHash, 100ULL, &got[0]);
  });
  std::thread e1([&] {
    epoch_ok[1] = grp.broadcast_orbital_snapshot_host(1, nullptr, 0, kHash, 100ULL, &got[1]);
  });
  e0.join();
  e1.join();
  TEST_CHECK(!epoch_ok[0] && !epoch_ok[1]);
  TEST_CHECK(got[0].rank0_seq_gen == 0u && got[1].rank0_seq_gen == 0u);

  // Asymmetric rank expectation (Rank 0 expects 99ULL, Rank 1 expects 100ULL) fails closed on BOTH ranks!
  bool asym_ok[2]{true, true};
  std::thread a0([&] {
    asym_ok[0] = grp.broadcast_orbital_snapshot_host(0, &r0_snap, 0, kHash, 99ULL, &got[0]);
  });
  std::thread a1([&] {
    asym_ok[1] = grp.broadcast_orbital_snapshot_host(1, nullptr, 0, kHash, 100ULL, &got[1]);
  });
  a0.join();
  a1.join();
  TEST_CHECK(!asym_ok[0] && !asym_ok[1]);
  TEST_CHECK(got[0].rank0_seq_gen == 0u && got[1].rank0_seq_gen == 0u);

  std::printf("PASS: test_dist_group_orbital_tp (2-rank agree + corruption + epoch mismatch + asymmetric reject)\n");
  return 0;
}
