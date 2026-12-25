// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Real 2-GPU RTX 5090 (sm_120a) proof for TP>=2 Orbital snapshot broadcast:
//   - Measures PCIe P2P (`cudaMemcpyPeerAsync`) vs `libnccl.so.2` `ncclBroadcast`
//     for the fixed 1664 B `OrbitalStepSnapshot` (576 B ORBS + Stage-3b spans).
//   - Tests `QwenOrbitalForcedBlocks` C2C publisher -> Rank 0 snapshot -> real
//     GPU0->GPU1 transfer -> host+device checksum validation + cross-rank agree.
//   - Tests adversarial single-bit flip on GPU1 mirror -> fail-closed reject.
//   - Tests real 2-GPU `DistGroup` CUDA registration & P2P/NCCL probe.
//   - Tests device-side snapshot checksum verification (`k_verify_snapshot_dev`) on GPU0 & GPU1.
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "neutr_dist_comm.cuh"
#include "neutr_orbital_tp_sync.cuh"
#include "strata_qwen_orbital_c2c.cuh"

static constexpr uint64_t kHash = 0x4F52425380860001ULL;

#define TEST_CHECK(expr)                                                          \
  do {                                                                            \
    if (!(expr)) {                                                                \
      std::fprintf(stderr, "TEST_CHECK FAILED at %s:%d: %s\n",                    \
                   __FILE__, __LINE__, #expr);                                    \
      std::fflush(stderr);                                                        \
      std::_Exit(1);                                                              \
    }                                                                             \
  } while (0)

#define CK(x) do { \
  cudaError_t _e = (x); \
  if (_e != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    return 1; \
  } \
} while (0)

__global__ void k_verify_snapshot_dev(
    const neutr::orbital_tp::OrbitalStepSnapshot* __restrict__ s,
    int32_t expected_slot,
    uint64_t expected_hash,
    uint32_t* __restrict__ out_ok,
    uint32_t* __restrict__ out_seq,
    uint32_t* __restrict__ out_ck,
    uint32_t* __restrict__ out_sp_ck) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint32_t fc = neutr::orbital_tp::compute_forced_checksum_xor(s->frame);
  const uint32_t sc = neutr::orbital_tp::compute_spans_checksum_xor(s->spans, s->span_count);
  const uint32_t hc = neutr::orbital_tp::compute_snapshot_hdr_xor(*s);
  const bool ok =
      (s->wire_magic == neutr::orbital_tp::kSnapshotMagic) &&
      (s->wire_version == neutr::orbital_tp::kSnapshotVersion) &&
      (s->frame.tier_magic == neutr::orbital_tp::kTierMagic) &&
      (s->frame.tier_commit_hash == expected_hash) &&
      (s->frame.slot_id == expected_slot) &&
      (s->frame.seq_gen == s->rank0_seq_gen) &&
      (s->frame.seq_commit == s->rank0_seq_gen) &&
      (fc == s->frame.checksum_xor) &&
      (sc == s->span_checksum_xor) &&
      (hc == s->hdr_checksum_xor);
  *out_ok = ok ? 1u : 0u;
  *out_seq = s->rank0_seq_gen;
  *out_ck = fc;
  *out_sp_ck = sc;
}

__global__ void k_flip_one_bit(uint8_t* ptr, size_t off, uint8_t mask) {
  if (threadIdx.x == 0 && blockIdx.x == 0) ptr[off] ^= mask;
}

static double median_us(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

int main() {
  using namespace neutr::orbital_tp;

  int ngpu = 0;
  CK(cudaGetDeviceCount(&ngpu));
  std::printf("[tp2-gpu] visible_gpus=%d\n", ngpu);
  if (ngpu < 2) {
    std::fprintf(stderr, "Need >=2 GPUs\n");
    return 2;
  }

  for (int g = 0; g < 2; ++g) {
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, g));
    std::printf("[tp2-gpu] gpu%d: %s sm_%d%d vram=%.1fGiB\n",
                g, p.name, p.major, p.minor, p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
  }

  int can01 = 0, can10 = 0;
  CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
  CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
  std::printf("[tp2-gpu] p2p canAccess: 0->1=%d 1->0=%d\n", can01, can10);
  if (can01) { CK(cudaSetDevice(0)); cudaError_t e = cudaDeviceEnablePeerAccess(1, 0); if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); }
  if (can10) { CK(cudaSetDevice(1)); cudaError_t e = cudaDeviceEnablePeerAccess(0, 0); if (e == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError(); }

  // 1. Register DistGroup across real GPU 0 & GPU 1
  neutr_dist::DistGroup grp(1, 2);
  TEST_CHECK(grp.register_rank_cuda(0, 0, 1024));
  TEST_CHECK(grp.register_rank_cuda(1, 1, 1024));
  std::printf("[tp2-gpu] DistGroup backend=%d p2p_direct=%d p2p_gpu_sync=%d nccl_ready=%d\n",
              grp.backend, grp.p2p_direct_ok ? 1 : 0, grp.p2p_gpu_sync_ok ? 1 : 0, grp.nccl_ready ? 1 : 0);

  // 2. Host-mapped C2C ring write -> Rank 0 snapshot + Stage-3b span build
  strata::orbital_c2c::QwenOrbitalForcedBlocks* h_ring = nullptr;
  CK(cudaSetDevice(0));
  CK(cudaHostAlloc(&h_ring, sizeof(*h_ring), cudaHostAllocMapped));
  std::memset(h_ring, 0, sizeof(*h_ring));
  const uint32_t blks[] = {250u, 10u, 11u, 12u, 80u, 900u, 5000u};
  const uint32_t seq = strata::orbital_c2c::host_publish_orbital_forced(
      h_ring, 0, kHash, blks, 7u, 8192, 6000u, 1u);
  TEST_CHECK(seq == 2u);

  OrbitalStepSnapshot r0_snap{};
  const auto* entry = reinterpret_cast<const OrbitalForcedFrame*>(h_ring);
  TEST_CHECK(snapshot_orbital_ring_entry(entry, 0, kHash, 101ULL, &r0_snap) == STATUS_OK);
  r0_snap.span_count = build_photon_refresh_spans(
      r0_snap.frame, 5, 32, 64, 32, 40000, 2048, 8192, r0_snap.spans, kMaxBroadcastSpans);
  finalize_snapshot_checksums(&r0_snap);
  TEST_CHECK(r0_snap.span_count == 4u);

  // 3. Allocate device mirrors & verify buffers on GPU 0 and GPU 1
  OrbitalStepSnapshot* d_snap[2]{};
  uint32_t* d_res[2]{};  // [ok, seq, fc, sc]
  cudaStream_t st[2]{};
  for (int g = 0; g < 2; ++g) {
    CK(cudaSetDevice(g));
    CK(cudaStreamCreate(&st[g]));
    CK(cudaMalloc(&d_snap[g], sizeof(OrbitalStepSnapshot)));
    CK(cudaMalloc(&d_res[g], 4 * sizeof(uint32_t)));
  }

  // P2P / H2D broadcast + benchmark (200 iterations)
  CK(cudaSetDevice(0));
  CK(cudaMemcpyAsync(d_snap[0], &r0_snap, sizeof(r0_snap), cudaMemcpyHostToDevice, st[0]));
  CK(cudaStreamSynchronize(st[0]));

  std::vector<double> p2p_us;
  p2p_us.reserve(200);
  for (int it = -20; it < 200; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    if (can10) {
      CK(cudaSetDevice(1));
      CK(cudaMemcpyPeerAsync(d_snap[1], 1, d_snap[0], 0, sizeof(OrbitalStepSnapshot), st[1]));
      CK(cudaStreamSynchronize(st[1]));
    } else {
      CK(cudaSetDevice(1));
      CK(cudaMemcpyAsync(d_snap[1], &r0_snap, sizeof(r0_snap), cudaMemcpyHostToDevice, st[1]));
      CK(cudaStreamSynchronize(st[1]));
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    if (it >= 0) p2p_us.push_back(us);
  }
  std::printf("[tp2-gpu] snapshot_bcast(%zuB) %s median=%.2f us\n",
              sizeof(OrbitalStepSnapshot), can10 ? "P2P" : "H2D", median_us(p2p_us));

  // Verify on BOTH GPUs inside CUDA kernels
  uint32_t h_res[2][4]{};
  for (int g = 0; g < 2; ++g) {
    CK(cudaSetDevice(g));
    k_verify_snapshot_dev<<<1, 1, 0, st[g]>>>(
        d_snap[g], 0, kHash, d_res[g] + 0, d_res[g] + 1, d_res[g] + 2, d_res[g] + 3);
    CK(cudaMemcpyAsync(h_res[g], d_res[g], 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st[g]));
    CK(cudaStreamSynchronize(st[g]));
    TEST_CHECK(h_res[g][0] == 1u);
  }
  const uint32_t seqs[2] = {h_res[0][1], h_res[1][1]};
  const uint32_t fcs[2]  = {h_res[0][2], h_res[1][2]};
  const uint32_t scs[2]  = {h_res[0][3], h_res[1][3]};
  TEST_CHECK(verify_rank_agreement(seqs, fcs, scs, 2));
  std::printf("[tp2-gpu] kernel_verify GPU0+GPU1 PASS (seq=%u fc=0x%x sc=0x%x spans=%u)\n",
              seqs[0], fcs[0], scs[0], r0_snap.span_count);

  // 4. Optional real libnccl.so.2 ncclBroadcast test across GPU 0 -> GPU 1!
  if (void* lib = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL)) {
    using InitAllFn = int(*)(void**, int, const int*);
    using BcastFn   = int(*)(const void*, void*, size_t, int, int, void*, cudaStream_t);
    using DestrFn   = int(*)(void*);
    using GroupFn   = int(*)();
    using ErrFn     = const char*(*)(int);
    auto fn_init = reinterpret_cast<InitAllFn>(dlsym(lib, "ncclCommInitAll"));
    auto fn_bc   = reinterpret_cast<BcastFn>(dlsym(lib, "ncclBroadcast"));
    auto fn_dest = reinterpret_cast<DestrFn>(dlsym(lib, "ncclCommDestroy"));
    auto fn_gs   = reinterpret_cast<GroupFn>(dlsym(lib, "ncclGroupStart"));
    auto fn_ge   = reinterpret_cast<GroupFn>(dlsym(lib, "ncclGroupEnd"));
    auto fn_err  = reinterpret_cast<ErrFn>(dlsym(lib, "ncclGetErrorString"));
    if (fn_init && fn_bc && fn_dest && fn_gs && fn_ge) {
      int devs[2] = {0, 1};
      void* comms[2]{nullptr, nullptr};
      int irc = fn_init(comms, 2, devs);
      if (irc == 0) {
        CK(cudaSetDevice(1));
        CK(cudaMemsetAsync(d_snap[1], 0, sizeof(OrbitalStepSnapshot), st[1]));
        CK(cudaStreamSynchronize(st[1]));
        std::vector<double> nccl_us;
        nccl_us.reserve(200);
        for (int it = -20; it < 200; ++it) {
          const auto t0 = std::chrono::steady_clock::now();
          int rc_g = fn_gs();
          if (rc_g != 0) { std::fprintf(stderr, "ncclGroupStart rc=%d (%s)\n", rc_g, fn_err ? fn_err(rc_g) : "?"); return 1; }
          CK(cudaSetDevice(0));
          int rc0 = fn_bc(d_snap[0], d_snap[0], sizeof(OrbitalStepSnapshot), 1, 0, comms[0], st[0]);
          CK(cudaSetDevice(1));
          int rc1 = fn_bc(d_snap[1], d_snap[1], sizeof(OrbitalStepSnapshot), 1, 0, comms[1], st[1]);
          int rc_e = fn_ge();
          if (rc0 != 0 || rc1 != 0 || rc_e != 0) {
            std::fprintf(stderr, "ncclBroadcast failed rc0=%d rc1=%d rc_e=%d (%s)\n",
                         rc0, rc1, rc_e, fn_err ? fn_err(rc_e ? rc_e : (rc0 ? rc0 : rc1)) : "?");
            return 1;
          }
          for (int g = 0; g < 2; ++g) { CK(cudaSetDevice(g)); CK(cudaStreamSynchronize(st[g])); }
          const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          if (it >= 0) nccl_us.push_back(us);
        }
        CK(cudaSetDevice(1));
        k_verify_snapshot_dev<<<1, 1, 0, st[1]>>>(
            d_snap[1], 0, kHash, d_res[1] + 0, d_res[1] + 1, d_res[1] + 2, d_res[1] + 3);
        CK(cudaMemcpyAsync(h_res[1], d_res[1], 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st[1]));
        CK(cudaStreamSynchronize(st[1]));
        TEST_CHECK(h_res[1][0] == 1u);
        TEST_CHECK(h_res[1][2] == fcs[0] && h_res[1][3] == scs[0]);
        std::printf("[tp2-gpu] NCCL ncclBroadcast(%zuB) GPU0->GPU1 PASS median=%.2f us\n",
                    sizeof(OrbitalStepSnapshot), median_us(nccl_us));
        fn_dest(comms[0]);
        fn_dest(comms[1]);
      } else {
        std::printf("[tp2-gpu] NCCL init returned non-zero (skipped)\n");
      }
    }
    dlclose(lib);
  }

  // 5. Adversarial single-bit corruption on GPU 1 mirror -> MUST fail closed!
  CK(cudaSetDevice(1));
  k_flip_one_bit<<<1, 1, 0, st[1]>>>(
      reinterpret_cast<uint8_t*>(d_snap[1]),
      offsetof(OrbitalStepSnapshot, frame) + offsetof(OrbitalForcedFrame, blk_ids),
      0x01u);
  k_verify_snapshot_dev<<<1, 1, 0, st[1]>>>(
      d_snap[1], 0, kHash, d_res[1] + 0, d_res[1] + 1, d_res[1] + 2, d_res[1] + 3);
  CK(cudaMemcpyAsync(h_res[1], d_res[1], 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st[1]));
  CK(cudaStreamSynchronize(st[1]));
  TEST_CHECK(h_res[1][0] == 0u);
  const uint32_t fcs_bad[2] = {h_res[0][2], h_res[1][2]};
  TEST_CHECK(!verify_rank_agreement(seqs, fcs_bad, scs, 2));
  std::printf("[tp2-gpu] adversarial bit-flip on GPU1 REJECTED cleanly\n");

  for (int g = 0; g < 2; ++g) {
    CK(cudaSetDevice(g));
    cudaFree(d_snap[g]);
    cudaFree(d_res[g]);
    cudaStreamDestroy(st[g]);
  }
  cudaFreeHost(h_ring);
  std::printf("PASS: test_tp2_orbital_gpu (2x RTX 5090 sm_120a)\n");
  return 0;
}
