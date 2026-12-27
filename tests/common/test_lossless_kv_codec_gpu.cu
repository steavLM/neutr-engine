// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// test_lossless_kv_codec_gpu.cu — CUDA GPU <-> CPU Bit-Exact Parity & Green Ctx
// =============================================================================
// Standalone CUDA test verifying:
//   1. `neutr_green_ctx::CodecGreenCtx` topology probe, Green Context partition
//      (or clean low-priority fallback), stream execution, and strict teardown.
//   2. Byte-for-byte identical NTLK encoding between GPU and CPU across:
//        - FP32 128x128 (adversarial IEEE-754 + low-rank + incompressible)
//        - BF16 128x128 (all 65,536 bit patterns + structured GDN decay)
//        - Glimmer BF16Block16KV (`ByteShuffle2`) & NVFP4Block16KV (`PageSplit`)
//        - Multi-span Qwen + Glimmer hybrid payloads
//        - rANS32 modes 1 (RLE), 2 (sparse odd/even), 3 (dense), and RAW
//   3. Cross-decode parity: GPU-encode -> CPU-decode AND CPU-encode -> GPU-decode.
//   4. Device-resident paths: `encode_gpu_raw` and `decode_to_gpu_raw` with
//      CUDA event sync across primary and codec streams.
//   5. Fail-closed tamper rejection on GPU decode (`crc_errors` incremented).
//
// Build example (do NOT pass --use_fast_math):
//   nvcc -O3 -std=c++17 -DNEUTR_KV_CODEC_HAS_CUDA_TU=1 -Iengines/common \
//     tests/common/test_lossless_kv_codec_gpu.cu \
//     engines/common/neutr_lossless_kv_codec_gpu.cu -ldl \
//     -o test_lossless_kv_codec_gpu
// =============================================================================

#ifndef NEUTR_KV_CODEC_HAS_CUDA_TU
#  define NEUTR_KV_CODEC_HAS_CUDA_TU 1
#endif

#include "neutr_green_ctx.cuh"
#include "neutr_lossless_kv_codec.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

static int g_failures = 0;

#define TEST_CHECK(cond)                                                          \
  do {                                                                            \
    if (!(cond)) {                                                                \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);      \
      ++g_failures;                                                               \
    }                                                                             \
  } while (0)

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  uint32_t next_u32() { return static_cast<uint32_t>(next()); }
  float next_unit_f32() {
    const uint32_t u = next_u32() >> 8;
    return (static_cast<float>(u) * (1.0f / 8388608.0f)) - 1.0f;
  }
};

__global__ void k_touch_stream(uint32_t* out, uint32_t val) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    out[0] = val;
  }
}

static void test_green_ctx_lifecycle() {
  const auto topo = neutr_green_ctx::CodecGreenCtx::probe_topology(0);
  std::fprintf(stderr,
               "[test_lossless_kv_codec_gpu] topology: total_sms=%d min_part=%d align=%d driver_green=%d\n",
               topo.total_sms, topo.min_sm_partition_size, topo.coscheduled_alignment,
               topo.driver_has_green_ctx ? 1 : 0);
  TEST_CHECK(topo.total_sms > 0);

  // 1. Test Green Context enabled path (activates on CUDA 12.4+/13+ GPUs >= 8 SMs, else falls back).
  {
    neutr_green_ctx::CodecGreenCtx gctx;
    TEST_CHECK(gctx.init_codec_partition(0, 4, true, false));
    TEST_CHECK(gctx.initialized);
    TEST_CHECK(gctx.codec_stream != nullptr);
    std::fprintf(stderr,
                 "[test_lossless_kv_codec_gpu] green_ctx_active=%d codec_sms=%d primary_sms=%d\n",
                 gctx.green_ctx_active ? 1 : 0, gctx.codec_sms, gctx.primary_sms);

    uint32_t* d_val = nullptr;
    TEST_CHECK(cudaMalloc(&d_val, sizeof(uint32_t)) == cudaSuccess);
    k_touch_stream<<<1, 1, 0, gctx.codec_stream>>>(d_val, 0x13572468u);
    uint32_t h_val = 0u;
    TEST_CHECK(cudaMemcpyAsync(&h_val, d_val, sizeof(uint32_t), cudaMemcpyDeviceToHost, gctx.codec_stream) == cudaSuccess);
    TEST_CHECK(cudaStreamSynchronize(gctx.codec_stream) == cudaSuccess);
    TEST_CHECK(h_val == 0x13572468u);
    TEST_CHECK(cudaFree(d_val) == cudaSuccess);

    // Strict teardown + idempotent second destroy.
    gctx.destroy();
    gctx.destroy();
    TEST_CHECK(!gctx.initialized);
    TEST_CHECK(gctx.codec_stream == nullptr);
  }

  // 2. Test explicit fallback path (enable_green_ctx = false).
  {
    neutr_green_ctx::CodecGreenCtx gctx;
    TEST_CHECK(gctx.init_codec_partition(0, 4, false, false));
    TEST_CHECK(gctx.initialized);
    TEST_CHECK(!gctx.green_ctx_active);
    TEST_CHECK(gctx.codec_sms == 0);
    TEST_CHECK(gctx.codec_stream != nullptr);
    gctx.destroy();
  }
}

static void verify_gpu_cpu_parity(neutr_kv_codec::GpuCodecWorkspace& gpu_ws,
                                  const char* label,
                                  const std::vector<uint8_t>& raw,
                                  const std::vector<neutr_kv_codec::NeutrSpanDesc>& descs) {
  using namespace neutr_kv_codec;
  const NeutrSpanDesc* dptr = descs.empty() ? nullptr : descs.data();
  const uint32_t nd = static_cast<uint32_t>(descs.size());
  const size_t cap = raw.size() + max_packet_overhead_bytes(nd + 4u);

  std::vector<uint8_t> cpu_pkt(cap, 0u);
  size_t cpu_pkt_len = 0u;
  TEST_CHECK(encode_host(raw.data(), raw.size(), dptr, nd, cpu_pkt.data(), cpu_pkt.size(), &cpu_pkt_len) == kOk);

  std::vector<uint8_t> gpu_pkt(cap, 0u);
  size_t gpu_pkt_len = 0u;
  TEST_CHECK(gpu_ws.encode_bytes(raw.data(), raw.size(), dptr, nd, gpu_pkt.data(), gpu_pkt.size(), &gpu_pkt_len) == kOk);

  // 1. Exact byte-for-byte NTLK packet parity between GPU and CPU encoders.
  TEST_CHECK(gpu_pkt_len == cpu_pkt_len);
  if (gpu_pkt_len == cpu_pkt_len) {
    TEST_CHECK(std::memcmp(gpu_pkt.data(), cpu_pkt.data(), cpu_pkt_len) == 0);
  }

  // 2. GPU-encode -> CPU-decode parity.
  std::vector<uint8_t> dec_cpu(raw.size(), 0xAAu);
  size_t dec_cpu_len = 0u;
  TEST_CHECK(decode_host(gpu_pkt.data(), gpu_pkt_len, dec_cpu.data(), dec_cpu.size(), &dec_cpu_len) == kOk);
  TEST_CHECK(dec_cpu_len == raw.size());
  TEST_CHECK(std::memcmp(dec_cpu.data(), raw.data(), raw.size()) == 0);

  // 3. CPU-encode -> GPU-decode parity.
  std::vector<uint8_t> dec_gpu(raw.size(), 0x55u);
  size_t dec_gpu_len = 0u;
  TEST_CHECK(gpu_ws.decode_bytes(cpu_pkt.data(), cpu_pkt_len, dec_gpu.data(), dec_gpu.size(), &dec_gpu_len) == kOk);
  TEST_CHECK(dec_gpu_len == raw.size());
  TEST_CHECK(std::memcmp(dec_gpu.data(), raw.data(), raw.size()) == 0);

  // 4. Device-resident encode_gpu_raw + decode_to_gpu_raw across primary stream.
  cudaStream_t pri_stream = nullptr;
  TEST_CHECK(cudaStreamCreateWithFlags(&pri_stream, cudaStreamNonBlocking) == cudaSuccess);
  uint8_t* d_in = nullptr;
  uint8_t* d_out = nullptr;
  if (!raw.empty()) {
    TEST_CHECK(cudaMalloc(&d_in, raw.size()) == cudaSuccess);
    TEST_CHECK(cudaMalloc(&d_out, raw.size()) == cudaSuccess);
    TEST_CHECK(cudaMemcpyAsync(d_in, raw.data(), raw.size(), cudaMemcpyHostToDevice, pri_stream) == cudaSuccess);
    TEST_CHECK(cudaMemsetAsync(d_out, 0xCC, raw.size(), pri_stream) == cudaSuccess);
  }

  std::vector<uint8_t> dev_pkt(cap, 0u);
  size_t dev_pkt_len = 0u;
  TEST_CHECK(gpu_ws.encode_gpu_raw(d_in, raw.size(), dptr, nd, dev_pkt.data(), dev_pkt.size(),
                                   &dev_pkt_len, pri_stream) == kOk);
  TEST_CHECK(dev_pkt_len == cpu_pkt_len);
  if (dev_pkt_len == cpu_pkt_len) {
    TEST_CHECK(std::memcmp(dev_pkt.data(), cpu_pkt.data(), cpu_pkt_len) == 0);
  }

  size_t dev_dec_len = 0u;
  TEST_CHECK(gpu_ws.decode_to_gpu_raw(dev_pkt.data(), dev_pkt_len, d_out, raw.size(),
                                      &dev_dec_len, pri_stream) == kOk);
  TEST_CHECK(dev_dec_len == raw.size());
  std::vector<uint8_t> host_chk(raw.size(), 0u);
  if (!raw.empty()) {
    TEST_CHECK(cudaMemcpyAsync(host_chk.data(), d_out, raw.size(), cudaMemcpyDeviceToHost, pri_stream) == cudaSuccess);
    TEST_CHECK(cudaStreamSynchronize(pri_stream) == cudaSuccess);
    TEST_CHECK(std::memcmp(host_chk.data(), raw.data(), raw.size()) == 0);
  }
  if (d_in) TEST_CHECK(cudaFree(d_in) == cudaSuccess);
  if (d_out) TEST_CHECK(cudaFree(d_out) == cudaSuccess);
  TEST_CHECK(cudaStreamDestroy(pri_stream) == cudaSuccess);

  std::fprintf(stderr, "[test_lossless_kv_codec_gpu] parity PASS [%s]: %zu -> %zu B (%.2fx)\n",
               label, raw.size(), gpu_pkt_len,
               gpu_pkt_len > 0u ? (static_cast<double>(raw.size()) / static_cast<double>(gpu_pkt_len)) : 0.0);
}

static void test_gpu_parity_suite() {
  using namespace neutr_kv_codec;

  GpuCodecWorkspace gpu_ws;
  TEST_CHECK(gpu_ws.configure(CodecMode::GPU, true, 4, 0) == kOk);
  TEST_CHECK(gpu_ws.mode() == CodecMode::GPU);

  SplitMix64 rng(0x5041524954593132ull);

  // Case 1: Adversarial IEEE-754 FP32 128x128 + low-rank FP32 128x128.
  {
    std::vector<uint32_t> mats(2u * kMatElems, 0u);
    const uint32_t specials[] = {
        0x00000000u, 0x80000000u, 0x7F800000u, 0xFF800000u,
        0x7FC01234u, 0x7F800007u, 0xFFC0DEADu, 0x00000001u,
        (76u << 23) | 1u, (77u << 23) | 1u, (177u << 23) | 1u, (178u << 23) | 1u
    };
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      if ((i % 9u) == 0u) mats[i] = specials[(i / 9u) % (sizeof(specials) / sizeof(specials[0]))];
      else {
        const float v = rng.next_unit_f32() * 0.5f;
        std::memcpy(&mats[i], &v, 4u);
      }
    }
    std::vector<float> lr(kMatElems, 0.0f);
    for (int k = 0; k < 20; ++k) {
      const float alpha = std::pow(0.88f, static_cast<float>(k));
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) { u[i] = rng.next_unit_f32() * alpha; v[i] = rng.next_unit_f32(); }
      for (uint32_t r = 0u; r < kMatDim; ++r)
        for (uint32_t c = 0u; c < kMatDim; ++c)
          lr[r * kMatDim + c] += u[r] * v[c];
    }
    std::memcpy(mats.data() + kMatElems, lr.data(), kMatF32RawBytes);

    std::vector<uint8_t> raw(mats.size() * 4u);
    std::memcpy(raw.data(), mats.data(), raw.size());
    std::vector<NeutrSpanDesc> descs = {
        {0u, raw.size(), static_cast<uint8_t>(SpanKind::MatrixF32_128), 0u, 0u, 0u, 0u}
    };
    verify_gpu_cpu_parity(gpu_ws, "fp32_128_adv_and_lowrank", raw, descs);
  }

  // Case 2: All 65,536 BF16 bit patterns + structured GDN decay BF16 128x128.
  {
    std::vector<uint16_t> mats(5u * kMatElems, 0u);
    for (uint32_t i = 0u; i < 65536u; ++i) {
      mats[i] = static_cast<uint16_t>((i * 257u + 19u) & 0xFFFFu);
    }
    std::vector<float> acc(kMatElems, 0.0f);
    for (int t = 0; t < 32; ++t) {
      const float alpha = std::pow(0.91f, static_cast<float>(t));
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) { u[i] = rng.next_unit_f32() * alpha; v[i] = rng.next_unit_f32(); }
      for (uint32_t r = 0u; r < kMatDim; ++r)
        for (uint32_t c = 0u; c < kMatDim; ++c)
          acc[r * kMatDim + c] += u[r] * v[c];
    }
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      mats[4u * kMatElems + i] = f32_to_bf16_rn_bits(acc[i]);
    }
    std::vector<uint8_t> raw(mats.size() * 2u);
    std::memcpy(raw.data(), mats.data(), raw.size());
    std::vector<NeutrSpanDesc> descs = {
        {0u, raw.size(), static_cast<uint8_t>(SpanKind::MatrixBF16_128), 0u, 0u, 0u, 0u}
    };
    verify_gpu_cpu_parity(gpu_ws, "bf16_128_all65536_and_gdn", raw, descs);
  }

  // Case 3: Multi-span hybrid (Bytes, ByteShuffle2, ByteShuffle4, PageSplit 2304/2048,
  //         PageSplit scale_w=2, MatrixF32_128, MatrixBF16_128) + rANS32 modes 1/2/3.
  {
    std::vector<NeutrSpanDesc> descs;
    uint64_t off = 0u;
    auto add = [&](size_t len, SpanKind k, uint8_t sw, uint16_t cols, uint16_t stride, uint16_t blk) {
      descs.push_back(NeutrSpanDesc{off, static_cast<uint64_t>(len), static_cast<uint8_t>(k), sw, cols, stride, blk});
      off += len;
    };
    add(kChunkBytes,           SpanKind::Bytes,          0u, 0u,    0u,    0u);  // RLE chunk (mode 1)
    add(kChunkBytes,           SpanKind::ByteShuffle2,   0u, 0u,    0u,    0u);  // sparse (mode 2)
    add(16u * 2304u + 13u,     SpanKind::PageSplit,      1u, 2048u, 2304u, 2304u);
    add(16u * 512u + 7u,       SpanKind::PageSplit,      2u, 448u,  512u,  512u);
    add(kChunkBytes + 333u,    SpanKind::ByteShuffle4,   0u, 0u,    0u,    0u);  // dense (mode 3)
    add(kMatF32RawBytes,       SpanKind::MatrixF32_128,  0u, 0u,    0u,    0u);
    add(kMatBf16RawBytes,      SpanKind::MatrixBF16_128, 0u, 0u,    0u,    0u);

    std::vector<uint8_t> raw(static_cast<size_t>(off), 0u);
    std::memset(raw.data() + descs[0].byte_offset, 0x42, static_cast<size_t>(descs[0].byte_len));
    for (size_t i = 0u; i < descs[1].byte_len; i += 2u) {
      const uint16_t b = f32_to_bf16_rn_bits(rng.next_unit_f32() * 0.25f);
      detail::write_u16_le(raw.data() + descs[1].byte_offset + i, b);
    }
    for (size_t b = 0u; b < 16u; ++b) {
      uint8_t* bp = raw.data() + descs[2].byte_offset + b * 2304u;
      for (size_t i = 0u; i < 2048u; ++i) bp[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
      for (size_t i = 2048u; i < 2304u; ++i) bp[i] = static_cast<uint8_t>(0x3Cu + (rng.next_u32() & 0x03u));
    }
    for (size_t i = 0u; i < descs[3].byte_len; ++i) {
      raw[descs[3].byte_offset + i] = static_cast<uint8_t>((i * 7u) & 0x1Fu);
    }
    for (size_t i = 0u; i + 4u <= descs[4].byte_len; i += 4u) {
      const float v = rng.next_unit_f32();
      detail::write_u32_le(raw.data() + descs[4].byte_offset + i, detail::f32_to_bits(v));
    }
    std::vector<float> mf(kMatElems, 0.0f);
    for (int r = 0; r < 10; ++r) {
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) { u[i] = rng.next_unit_f32(); v[i] = rng.next_unit_f32(); }
      for (uint32_t row = 0u; row < kMatDim; ++row)
        for (uint32_t col = 0u; col < kMatDim; ++col)
          mf[row * kMatDim + col] += u[row] * v[col];
    }
    std::memcpy(raw.data() + descs[5].byte_offset, mf.data(), kMatF32RawBytes);
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      detail::write_u16_le(raw.data() + descs[6].byte_offset + i * 2u, f32_to_bf16_rn_bits(mf[i]));
    }
    verify_gpu_cpu_parity(gpu_ws, "multispan_hybrid_qwen_glimmer", raw, descs);
  }

  // Case 4: Incompressible CSPRNG payload -> literal fallback parity.
  {
    std::vector<uint8_t> rnd(80000u);
    for (size_t i = 0u; i < rnd.size(); ++i) rnd[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    verify_gpu_cpu_parity(gpu_ws, "incompressible_literal_fallback", rnd, {});
  }

  // Case 5: Fail-closed tamper check on GPU decode.
  {
    std::vector<uint8_t> raw(32768u, 0x11u);
    std::vector<uint8_t> pkt(raw.size() + max_packet_overhead_bytes(2u));
    size_t plen = 0u;
    TEST_CHECK(gpu_ws.encode_bytes(raw.data(), raw.size(), nullptr, 0u, pkt.data(), pkt.size(), &plen) == kOk);
    pkt[plen - 1u] ^= 0x01u;
    const uint64_t before_err = gpu_ws.stats().crc_errors;
    std::vector<uint8_t> dec(raw.size(), 0u);
    size_t dlen = 0u;
    TEST_CHECK(gpu_ws.decode_bytes(pkt.data(), plen, dec.data(), dec.size(), &dlen) == kErrStoredCrc);
    TEST_CHECK(gpu_ws.stats().crc_errors == before_err + 1u);
  }

  gpu_ws.destroy();
}

}  // namespace

int main() {
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
    std::fprintf(stderr, "[test_lossless_kv_codec_gpu] SKIP: no CUDA device detected\n");
    return 0;
  }

  test_green_ctx_lifecycle();
  test_gpu_parity_suite();

  if (g_failures != 0) {
    std::fprintf(stderr, "[test_lossless_kv_codec_gpu] FAILED (%d check(s) failed)\n", g_failures);
    return 1;
  }
  std::fprintf(stderr, "[test_lossless_kv_codec_gpu] PASS (all GPU parity & Green Context checks succeeded)\n");
  return 0;
}
