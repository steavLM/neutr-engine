// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Real 2-GPU / 2-process cross-node control-plane simulation:
//   - Rank 0 process (CUDA_VISIBLE_DEVICES=0) publishes 576 B ORBS frame,
//     builds sorted Stage-3b PhotonRefreshSpans, serializes the 1664 B
//     `OrbitalStepSnapshot` over a TCP socket to Rank 1, verifies on GPU 0.
//   - Rank 1 process (CUDA_VISIBLE_DEVICES=1, stateless — no ring/NVMe!)
//     receives framed bytes, runs `deserialize_snapshot_le`, uploads to GPU 1,
//     verifies checksums inside a CUDA kernel, returns `(seq_gen, fc, sc)` ACK.
//   - Rank 0 checks `verify_rank_agreement` across both independent processes.
//   - Second frame flips 1 byte in transit -> Rank 1 rejects fail-closed!
#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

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
    std::fflush(stderr); \
    std::_Exit(1); \
  } \
} while (0)

struct AckMsg {
  uint32_t accepted;
  uint32_t seq_gen;
  uint32_t frame_ck;
  uint32_t span_ck;
};

static bool send_all(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  while (len > 0) {
    ssize_t n = ::send(fd, p, len, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

static bool recv_all(int fd, void* buf, size_t len) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  while (len > 0) {
    ssize_t n = ::recv(fd, p, len, 0);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    p += n;
    len -= static_cast<size_t>(n);
  }
  return true;
}

__global__ void k_verify_dev(
    const neutr::orbital_tp::OrbitalStepSnapshot* __restrict__ s,
    int32_t slot_id,
    uint64_t hash,
    AckMsg* __restrict__ out) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  const uint32_t fc = neutr::orbital_tp::compute_forced_checksum_xor(s->frame);
  const uint32_t sc = neutr::orbital_tp::compute_spans_checksum_xor(s->spans, s->span_count);
  const uint32_t hc = neutr::orbital_tp::compute_snapshot_hdr_xor(*s);
  const bool ok = (s->wire_magic == neutr::orbital_tp::kSnapshotMagic) &&
                  (s->frame.tier_magic == neutr::orbital_tp::kTierMagic) &&
                  (s->frame.tier_commit_hash == hash) &&
                  (s->frame.slot_id == slot_id) &&
                  (fc == s->frame.checksum_xor) &&
                  (sc == s->span_checksum_xor) &&
                  (hc == s->hdr_checksum_xor);
  out->accepted = ok ? 1u : 0u;
  out->seq_gen  = s->rank0_seq_gen;
  out->frame_ck = fc;
  out->span_ck  = sc;
}

static void run_rank1(int port, int slot_id, uint64_t hash, int n_iters) {
  using namespace neutr::orbital_tp;
  CK(cudaSetDevice(0));  // CUDA_VISIBLE_DEVICES=1 remaps physical GPU 1 -> device 0
  OrbitalStepSnapshot* d_snap = nullptr;
  AckMsg* d_ack = nullptr;
  CK(cudaMalloc(&d_snap, sizeof(*d_snap)));
  CK(cudaMalloc(&d_ack, sizeof(*d_ack)));

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  TEST_CHECK(fd >= 0);
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<uint16_t>(port));
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bool connected = false;
  for (int retry = 0; retry < 50; ++retry) {
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      connected = true;
      break;
    }
    ::usleep(10000);
  }
  TEST_CHECK(connected);

  // Receive n_iters valid frames + 1 corrupted frame
  for (int i = 0; i < n_iters + 1; ++i) {
    uint64_t epoch = 0;
    uint32_t len = 0;
    TEST_CHECK(recv_all(fd, &epoch, sizeof(epoch)));
    TEST_CHECK(recv_all(fd, &len, sizeof(len)));
    TEST_CHECK(len == sizeof(OrbitalStepSnapshot));
    uint8_t wire[sizeof(OrbitalStepSnapshot)];
    TEST_CHECK(recv_all(fd, wire, sizeof(wire)));

    OrbitalStepSnapshot snap{};
    AckMsg ack{};
    if (deserialize_snapshot_le(wire, sizeof(wire), slot_id, hash, epoch, &snap)) {
      CK(cudaMemcpy(d_snap, &snap, sizeof(snap), cudaMemcpyHostToDevice));
      k_verify_dev<<<1, 1>>>(d_snap, slot_id, hash, d_ack);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(&ack, d_ack, sizeof(ack), cudaMemcpyDeviceToHost));
    }
    TEST_CHECK(send_all(fd, &ack, sizeof(ack)));
  }

  ::close(fd);
  cudaFree(d_snap);
  cudaFree(d_ack);
  std::_Exit(0);
}

int main() {
  using namespace neutr::orbital_tp;
  const int n_iters = 200;

  int ngpu = 0;
  if (cudaGetDeviceCount(&ngpu) != cudaSuccess || ngpu < 2) {
    std::fprintf(stderr, "Need >=2 GPUs (found %d)\n", ngpu);
    return 2;
  }

  int srv = ::socket(AF_INET, SOCK_STREAM, 0);
  TEST_CHECK(srv >= 0);
  int one = 1;
  ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  TEST_CHECK(::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
  socklen_t alen = sizeof(addr);
  TEST_CHECK(::getsockname(srv, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
  const int port = ntohs(addr.sin_port);
  TEST_CHECK(::listen(srv, 1) == 0);

  pid_t child = ::fork();
  TEST_CHECK(child >= 0);
  if (child == 0) {
    ::close(srv);
    // Isolate child process strictly to physical GPU 1!
    ::setenv("CUDA_VISIBLE_DEVICES", "1", 1);
    run_rank1(port, 0, kHash, n_iters);
  }

  ::setenv("CUDA_VISIBLE_DEVICES", "0", 1);
  CK(cudaSetDevice(0));
  OrbitalStepSnapshot* d_snap0 = nullptr;
  AckMsg* d_ack0 = nullptr;
  CK(cudaMalloc(&d_snap0, sizeof(*d_snap0)));
  CK(cudaMalloc(&d_ack0, sizeof(*d_ack0)));

  int cfd = -1;
  for (int attempt = 0; attempt < 100; ++attempt) {
    int st = 0;
    const pid_t w = ::waitpid(child, &st, WNOHANG);
    if (w == child) {
      std::fprintf(stderr, "Rank 1 child exited prematurely before connect (status=%d)\n", st);
      ::close(srv);
      cudaFree(d_snap0);
      cudaFree(d_ack0);
      return 1;
    }
    pollfd pfd{};
    pfd.fd = srv;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, 100);
    if (prc < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (prc > 0 && (pfd.revents & POLLIN) != 0) {
      cfd = ::accept(srv, nullptr, nullptr);
      if (cfd < 0 && errno == EINTR) continue;
      break;
    }
  }
  if (cfd < 0) {
    std::fprintf(stderr, "Timed out waiting for Rank 1 TCP connection\n");
    ::close(srv);
    int st = 0;
    (void)::waitpid(child, &st, 0);
    cudaFree(d_snap0);
    cudaFree(d_ack0);
    return 1;
  }
  ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

  strata::orbital_c2c::QwenOrbitalForcedBlocks ring{};
  const uint32_t blks[] = {250u, 10u, 11u, 12u, 80u, 900u, 5000u};
  TEST_CHECK(strata::orbital_c2c::host_publish_orbital_forced(&ring, 0, kHash, blks, 7u, 8192, 6000u, 1u) == 2u);
  const auto* entry = reinterpret_cast<const OrbitalForcedFrame*>(&ring);

  std::vector<double> rtt_us;
  rtt_us.reserve(n_iters);
  for (int i = 0; i < n_iters; ++i) {
    const uint64_t epoch = static_cast<uint64_t>(i + 1);
    OrbitalStepSnapshot snap{};
    TEST_CHECK(snapshot_orbital_ring_entry(entry, 0, kHash, epoch, &snap) == STATUS_OK);
    snap.span_count = build_photon_refresh_spans(
        snap.frame, 5, 32, 64, 32, 40000, 2048, 8192, snap.spans, kMaxBroadcastSpans);
    finalize_snapshot_checksums(&snap);

    uint8_t wire[sizeof(OrbitalStepSnapshot)];
    serialize_snapshot_le(snap, wire);
    const uint32_t len = sizeof(wire);

    const auto t0 = std::chrono::steady_clock::now();
    TEST_CHECK(send_all(cfd, &epoch, sizeof(epoch)));
    TEST_CHECK(send_all(cfd, &len, sizeof(len)));
    TEST_CHECK(send_all(cfd, wire, sizeof(wire)));

    // Overlap Rank 0 GPU verify with Rank 1 network + GPU verify
    CK(cudaMemcpy(d_snap0, &snap, sizeof(snap), cudaMemcpyHostToDevice));
    k_verify_dev<<<1, 1>>>(d_snap0, 0, kHash, d_ack0);
    CK(cudaDeviceSynchronize());
    AckMsg ack0{};
    CK(cudaMemcpy(&ack0, d_ack0, sizeof(ack0), cudaMemcpyDeviceToHost));

    AckMsg ack1{};
    TEST_CHECK(recv_all(cfd, &ack1, sizeof(ack1)));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    TEST_CHECK(ack0.accepted == 1u && ack1.accepted == 1u);
    const uint32_t seqs[2] = {ack0.seq_gen, ack1.seq_gen};
    const uint32_t fcs[2]  = {ack0.frame_ck, ack1.frame_ck};
    const uint32_t scs[2]  = {ack0.span_ck, ack1.span_ck};
    TEST_CHECK(verify_rank_agreement(seqs, fcs, scs, 2));
    if (i >= 20) rtt_us.push_back(us);
  }

  // Adversarial in-transit 1-bit flip MUST be rejected fail-closed by Rank 1!
  {
    const uint64_t epoch = static_cast<uint64_t>(n_iters + 1);
    OrbitalStepSnapshot snap{};
    TEST_CHECK(snapshot_orbital_ring_entry(entry, 0, kHash, epoch, &snap) == STATUS_OK);
    finalize_snapshot_checksums(&snap);
    uint8_t wire[sizeof(OrbitalStepSnapshot)];
    serialize_snapshot_le(snap, wire);
    wire[offsetof(OrbitalStepSnapshot, frame) + offsetof(OrbitalForcedFrame, blk_ids)] ^= 0x04u;
    const uint32_t len = sizeof(wire);
    TEST_CHECK(send_all(cfd, &epoch, sizeof(epoch)));
    TEST_CHECK(send_all(cfd, &len, sizeof(len)));
    TEST_CHECK(send_all(cfd, wire, sizeof(wire)));
    AckMsg ack1{};
    TEST_CHECK(recv_all(cfd, &ack1, sizeof(ack1)));
    TEST_CHECK(ack1.accepted == 0u);
  }

  int status = 0;
  ::close(cfd);
  ::close(srv);
  ::waitpid(child, &status, 0);
  TEST_CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);

  cudaFree(d_snap0);
  cudaFree(d_ack0);
  std::sort(rtt_us.begin(), rtt_us.end());
  std::printf("PASS: test_tp2_tcp_crossnode (2-process GPU0<->GPU1 TCP RTT+verify median=%.2f us, 1-bit flip REJECTED)\n",
              rtt_us[rtt_us.size() / 2]);
  return 0;
}
