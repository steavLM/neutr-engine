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
//   4. Device-resident paths: `encode_gpu_raw`, `encode_gpu_gathered`, and
//      `decode_to_gpu_raw` with CUDA event sync across primary and codec streams.
//   5. Multi-wave >64 MiB GPU encode <-> CPU/GPU decode bit-exact parity on a
//      realistic 80 MiB hybrid Glimmer BF16 SWA + NVFP4 Global + Qwen BF16 GDN
//      payload with encode/decode latency reporting.
//   6. Fail-closed tamper rejection on GPU decode (`crc_errors` incremented).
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

#include <chrono>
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

static void test_encode_gpu_gathered_zero_bounce() {
  using namespace neutr_kv_codec;

  GpuCodecWorkspace gpu_ws;
  TEST_CHECK(gpu_ws.configure(CodecMode::GPU, true, 8, 0) == kOk);
  TEST_CHECK(gpu_ws.mode() == CodecMode::GPU);

  SplitMix64 rng(0x4741544845524544ull);

  // Assemble a 64-byte host header + 4 separate device buffers matching a hybrid
  // Glimmer + Qwen prefix export: SWA BF16, NVFP4 Global, DF2 KV, BF16 GDN matrices.
  const size_t hdr_bytes  = 64u;
  const size_t buf0_bytes = 4u * 65536u;       // 256 KiB BF16 SWA KV (ByteShuffle2)
  const size_t buf1_bytes = 64u * 2304u;       // 144 KiB NVFP4 Global (PageSplit 2304/2048)
  const size_t buf2_bytes = 2u * 65536u;       // 128 KiB DF2 FP16/BF16 KV (ByteShuffle2)
  const size_t buf3_bytes = 4u * kMatBf16RawBytes;  // 128 KiB (4 x 128x128 BF16 GDN mats)
  const size_t raw_total  = hdr_bytes + buf0_bytes + buf1_bytes + buf2_bytes + buf3_bytes;

  std::vector<uint8_t> ref_raw(raw_total, 0u);
  for (size_t i = 0u; i < hdr_bytes; ++i) {
    ref_raw[i] = static_cast<uint8_t>((i * 5u + 7u) & 0xFFu);
  }
  const size_t off0 = hdr_bytes;
  const size_t off1 = off0 + buf0_bytes;
  const size_t off2 = off1 + buf1_bytes;
  const size_t off3 = off2 + buf2_bytes;

  for (size_t i = 0u; i < buf0_bytes; i += 2u) {
    detail::write_u16_le(ref_raw.data() + off0 + i, f32_to_bf16_rn_bits(rng.next_unit_f32() * 0.25f));
  }
  for (size_t b = 0u; b < 64u; ++b) {
    uint8_t* bp = ref_raw.data() + off1 + b * 2304u;
    for (size_t i = 0u; i < 2048u; ++i) bp[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (size_t i = 2048u; i < 2304u; ++i) bp[i] = static_cast<uint8_t>(0x3Cu + (rng.next_u32() & 0x03u));
  }
  for (size_t i = 0u; i < buf2_bytes; i += 2u) {
    detail::write_u16_le(ref_raw.data() + off2 + i, f32_to_bf16_rn_bits(rng.next_unit_f32() * 0.125f));
  }
  for (size_t m = 0u; m < 4u; ++m) {
    std::vector<float> acc(kMatElems, 0.0f);
    for (int rank = 0; rank < 16; ++rank) {
      const float alpha = std::pow(0.90f, static_cast<float>(rank));
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) { u[i] = rng.next_unit_f32() * alpha; v[i] = rng.next_unit_f32(); }
      for (uint32_t r = 0u; r < kMatDim; ++r)
        for (uint32_t c = 0u; c < kMatDim; ++c)
          acc[r * kMatDim + c] += u[r] * v[c];
    }
    uint8_t* mp = ref_raw.data() + off3 + m * kMatBf16RawBytes;
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      detail::write_u16_le(mp + i * 2u, f32_to_bf16_rn_bits(acc[i]));
    }
  }

  const std::vector<NeutrSpanDesc> descs = {
      {0u,   hdr_bytes,  static_cast<uint8_t>(SpanKind::Bytes),          0u, 0u,    0u,    0u},
      {off0, buf0_bytes, static_cast<uint8_t>(SpanKind::ByteShuffle2),   0u, 0u,    0u,    0u},
      {off1, buf1_bytes, static_cast<uint8_t>(SpanKind::PageSplit),      1u, 2048u, 2304u, 2304u},
      {off2, buf2_bytes, static_cast<uint8_t>(SpanKind::ByteShuffle2),   0u, 0u,    0u,    0u},
      {off3, buf3_bytes, static_cast<uint8_t>(SpanKind::MatrixBF16_128), 0u, 0u,    0u,    0u},
  };

  cudaStream_t pri_stream = nullptr;
  TEST_CHECK(cudaStreamCreateWithFlags(&pri_stream, cudaStreamNonBlocking) == cudaSuccess);

  uint8_t* d_b0 = nullptr;
  uint8_t* d_b1 = nullptr;
  uint8_t* d_b2 = nullptr;
  uint8_t* d_b3 = nullptr;
  TEST_CHECK(cudaMalloc(&d_b0, buf0_bytes) == cudaSuccess);
  TEST_CHECK(cudaMalloc(&d_b1, buf1_bytes) == cudaSuccess);
  TEST_CHECK(cudaMalloc(&d_b2, buf2_bytes) == cudaSuccess);
  TEST_CHECK(cudaMalloc(&d_b3, buf3_bytes) == cudaSuccess);

  TEST_CHECK(cudaMemcpyAsync(d_b0, ref_raw.data() + off0, buf0_bytes, cudaMemcpyHostToDevice, pri_stream) == cudaSuccess);
  TEST_CHECK(cudaMemcpyAsync(d_b1, ref_raw.data() + off1, buf1_bytes, cudaMemcpyHostToDevice, pri_stream) == cudaSuccess);
  TEST_CHECK(cudaMemcpyAsync(d_b2, ref_raw.data() + off2, buf2_bytes, cudaMemcpyHostToDevice, pri_stream) == cudaSuccess);
  TEST_CHECK(cudaMemcpyAsync(d_b3, ref_raw.data() + off3, buf3_bytes, cudaMemcpyHostToDevice, pri_stream) == cudaSuccess);

  const DeviceCopyOp ops[4] = {
      {d_b0, off0, buf0_bytes},
      {d_b1, off1, buf1_bytes},
      {d_b2, off2, buf2_bytes},
      {d_b3, off3, buf3_bytes},
  };

  const size_t cap = raw_total + max_packet_overhead_bytes(static_cast<uint32_t>(descs.size()) + 4u);
  std::vector<uint8_t> gpu_pkt(cap, 0u);
  size_t gpu_pkt_len = 0u;
  TEST_CHECK(gpu_ws.encode_gpu_gathered(
      ref_raw.data(), hdr_bytes, ops, 4u, raw_total,
      descs.data(), static_cast<uint32_t>(descs.size()),
      gpu_pkt.data(), gpu_pkt.size(), &gpu_pkt_len, pri_stream) == kOk);

  // Verify exact wire parity with CPU reference encoder.
  std::vector<uint8_t> cpu_pkt(cap, 0u);
  size_t cpu_pkt_len = 0u;
  TEST_CHECK(encode_host(ref_raw.data(), raw_total, descs.data(),
                         static_cast<uint32_t>(descs.size()),
                         cpu_pkt.data(), cpu_pkt.size(), &cpu_pkt_len) == kOk);
  TEST_CHECK(gpu_pkt_len == cpu_pkt_len);
  if (gpu_pkt_len == cpu_pkt_len) {
    TEST_CHECK(std::memcmp(gpu_pkt.data(), cpu_pkt.data(), cpu_pkt_len) == 0);
  }

  // Verify CPU decode recovers ref_raw bit-for-bit.
  std::vector<uint8_t> dec(raw_total, 0xA5u);
  size_t dec_len = 0u;
  TEST_CHECK(decode_host(gpu_pkt.data(), gpu_pkt_len, dec.data(), dec.size(), &dec_len) == kOk);
  TEST_CHECK(dec_len == raw_total);
  TEST_CHECK(std::memcmp(dec.data(), ref_raw.data(), raw_total) == 0);

  // Verify invalid argument rejection (out-of-bounds op).
  const DeviceCopyOp bad_op{d_b0, raw_total - 8u, 64u};
  size_t dummy_written = 99u;
  TEST_CHECK(gpu_ws.encode_gpu_gathered(
      ref_raw.data(), hdr_bytes, &bad_op, 1u, raw_total,
      descs.data(), static_cast<uint32_t>(descs.size()),
      gpu_pkt.data(), gpu_pkt.size(), &dummy_written, pri_stream) == kErrInvalidArg);
  TEST_CHECK(dummy_written == 0u);

  // Verify OFF-mode passthrough gather matches ref_raw verbatim.
  TEST_CHECK(gpu_ws.configure(CodecMode::OFF, false, 8, 0) == kOk);
  std::vector<uint8_t> off_buf(raw_total, 0u);
  size_t off_written = 0u;
  TEST_CHECK(gpu_ws.encode_gpu_gathered(
      ref_raw.data(), hdr_bytes, ops, 4u, raw_total,
      descs.data(), static_cast<uint32_t>(descs.size()),
      off_buf.data(), off_buf.size(), &off_written, pri_stream) == kOk);
  TEST_CHECK(off_written == raw_total);
  TEST_CHECK(std::memcmp(off_buf.data(), ref_raw.data(), raw_total) == 0);

  TEST_CHECK(cudaFree(d_b0) == cudaSuccess);
  TEST_CHECK(cudaFree(d_b1) == cudaSuccess);
  TEST_CHECK(cudaFree(d_b2) == cudaSuccess);
  TEST_CHECK(cudaFree(d_b3) == cudaSuccess);
  TEST_CHECK(cudaStreamDestroy(pri_stream) == cudaSuccess);
  gpu_ws.destroy();

  std::fprintf(stderr,
               "[test_lossless_kv_codec_gpu] encode_gpu_gathered PASS: %zu -> %zu B (%.2fx)\n",
               raw_total, gpu_pkt_len,
               gpu_pkt_len > 0u ? (static_cast<double>(raw_total) / static_cast<double>(gpu_pkt_len)) : 0.0);
}

static void test_multiwave_over_64mib_parity() {
  using namespace neutr_kv_codec;

  GpuCodecWorkspace gpu_ws;
  TEST_CHECK(gpu_ws.configure(CodecMode::GPU, true, 8, 0) == kOk);
  TEST_CHECK(gpu_ws.mode() == CodecMode::GPU);

  // Realistic ~80 MiB hybrid payload (> 64 MiB previous cap):
  //   - 64 B header (Bytes)
  //   - 32 MiB Glimmer BF16 SWA KV (ByteShuffle2)
  //   - ~24 MiB Glimmer NVFP4 Global KV (PageSplit 2304/2048, 10922 tiles = 25,164,288 B)
  //   - 24 MiB Qwen BF16 128x128 GDN matrices (768 matrices = 3 full matrix waves)
  // Exercises >1000 rANS32 chunks (>= 4 chunk waves) and 3 matrix waves on GPU.
  const size_t hdr_bytes   = 64u;
  const size_t swa_bytes   = 32ULL << 20;
  const size_t nvfp4_tiles = 10922u;
  const size_t glob_bytes  = nvfp4_tiles * 2304u;
  const size_t n_gdn_mats  = 768u;
  const size_t gdn_bytes   = n_gdn_mats * kMatBf16RawBytes;
  const size_t raw_total   = hdr_bytes + swa_bytes + glob_bytes + gdn_bytes;
  TEST_CHECK(raw_total > (64ULL << 20));

  std::vector<uint8_t> raw(raw_total, 0u);
  SplitMix64 rng(0x38304D6942574156ull);

  for (size_t i = 0u; i < hdr_bytes; ++i) {
    raw[i] = static_cast<uint8_t>((i * 11u + 3u) & 0xFFu);
  }

  // Generate compact repeatable templates so 80 MiB fixture synthesis stays fast on CPU,
  // with per-block variation so chunks and matrices are non-trivial.
  const size_t off_swa  = hdr_bytes;
  const size_t off_glob = off_swa + swa_bytes;
  const size_t off_gdn  = off_glob + glob_bytes;

  // BF16 SWA KV: realistic clustered exponent distribution.
  std::vector<uint8_t> swa_tile(65536u);
  for (size_t i = 0u; i < swa_tile.size(); i += 2u) {
    detail::write_u16_le(swa_tile.data() + i, f32_to_bf16_rn_bits(rng.next_unit_f32() * 0.25f));
  }
  for (size_t pos = 0u; pos < swa_bytes; pos += swa_tile.size()) {
    std::memcpy(raw.data() + off_swa + pos, swa_tile.data(), swa_tile.size());
    raw[off_swa + pos] ^= static_cast<uint8_t>((pos >> 16) & 0xFFu);
  }

  // NVFP4 Global KV: 2048 B nibbles + 256 B clustered E4M3FN scales per 2304 B tile.
  std::vector<uint8_t> nvfp4_proto(2304u);
  for (size_t i = 0u; i < 2048u; ++i) nvfp4_proto[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
  for (size_t i = 2048u; i < 2304u; ++i) nvfp4_proto[i] = static_cast<uint8_t>(0x3Au + (rng.next_u32() & 0x07u));
  for (size_t t = 0u; t < nvfp4_tiles; ++t) {
    uint8_t* dst = raw.data() + off_glob + t * 2304u;
    std::memcpy(dst, nvfp4_proto.data(), 2304u);
    dst[0] ^= static_cast<uint8_t>(t & 0xFFu);
    dst[2048] = static_cast<uint8_t>(0x38u + (t & 0x07u));
  }

  // Qwen BF16 128x128 GDN matrices: low-rank decay prototypes varied across 768 matrices.
  std::vector<uint16_t> mat_proto(4u * kMatElems, 0u);
  for (size_t p = 0u; p < 4u; ++p) {
    std::vector<float> acc(kMatElems, 0.0f);
    for (int rank = 0; rank < 20; ++rank) {
      const float alpha = std::pow(0.90f, static_cast<float>(rank));
      float u[kMatDim], v[kMatDim];
      for (uint32_t i = 0u; i < kMatDim; ++i) { u[i] = rng.next_unit_f32() * alpha; v[i] = rng.next_unit_f32(); }
      for (uint32_t r = 0u; r < kMatDim; ++r)
        for (uint32_t c = 0u; c < kMatDim; ++c)
          acc[r * kMatDim + c] += u[r] * v[c];
    }
    for (uint32_t i = 0u; i < kMatElems; ++i) {
      mat_proto[p * kMatElems + i] = f32_to_bf16_rn_bits(acc[i]);
    }
  }
  for (size_t m = 0u; m < n_gdn_mats; ++m) {
    uint8_t* dst = raw.data() + off_gdn + m * kMatBf16RawBytes;
    std::memcpy(dst, &mat_proto[(m & 3u) * kMatElems], kMatBf16RawBytes);
    dst[0] ^= static_cast<uint8_t>(m & 0x0Fu);
  }

  const std::vector<NeutrSpanDesc> descs = {
      {0u,       hdr_bytes,  static_cast<uint8_t>(SpanKind::Bytes),          0u, 0u,    0u,    0u},
      {off_swa,  swa_bytes,  static_cast<uint8_t>(SpanKind::ByteShuffle2),   0u, 0u,    0u,    0u},
      {off_glob, glob_bytes, static_cast<uint8_t>(SpanKind::PageSplit),      1u, 2048u, 2304u, 2304u},
      {off_gdn,  gdn_bytes,  static_cast<uint8_t>(SpanKind::MatrixBF16_128), 0u, 0u,    0u,    0u},
  };

  // Upload once to device to measure steady-state GPU encode via encode_gpu_raw.
  uint8_t* d_raw = nullptr;
  TEST_CHECK(cudaMalloc(&d_raw, raw_total) == cudaSuccess);
  TEST_CHECK(cudaMemcpy(d_raw, raw.data(), raw_total, cudaMemcpyHostToDevice) == cudaSuccess);

  const size_t cap = raw_total + max_packet_overhead_bytes(static_cast<uint32_t>(descs.size()) + 4u);
  std::vector<uint8_t> pkt(cap, 0u);
  size_t pkt_len = 0u;

  const auto t_enc0 = std::chrono::steady_clock::now();
  TEST_CHECK(gpu_ws.encode_gpu_raw(
      d_raw, raw_total, descs.data(), static_cast<uint32_t>(descs.size()),
      pkt.data(), pkt.size(), &pkt_len, nullptr) == kOk);
  const auto t_enc1 = std::chrono::steady_clock::now();
  const double enc_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();

  TEST_CHECK(gpu_ws.mode() == CodecMode::GPU);
  TEST_CHECK(pkt_len > 0u && pkt_len < raw_total);

  // 1. GPU-encode -> GPU-decode parity + latency measurement.
  std::vector<uint8_t> dec_gpu(raw_total, 0u);
  size_t dec_gpu_len = 0u;
  const auto t_dec0 = std::chrono::steady_clock::now();
  TEST_CHECK(gpu_ws.decode_bytes(pkt.data(), pkt_len, dec_gpu.data(), dec_gpu.size(), &dec_gpu_len) == kOk);
  const auto t_dec1 = std::chrono::steady_clock::now();
  const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();

  TEST_CHECK(dec_gpu_len == raw_total);
  TEST_CHECK(std::memcmp(dec_gpu.data(), raw.data(), raw_total) == 0);

  // 2. GPU-encode -> CPU-decode bit-exact parity.
  std::vector<uint8_t> dec_cpu(raw_total, 0x5Au);
  size_t dec_cpu_len = 0u;
  TEST_CHECK(decode_host(pkt.data(), pkt_len, dec_cpu.data(), dec_cpu.size(), &dec_cpu_len) == kOk);
  TEST_CHECK(dec_cpu_len == raw_total);
  TEST_CHECK(std::memcmp(dec_cpu.data(), raw.data(), raw_total) == 0);

  const CodecStats st = gpu_ws.stats();
  std::fprintf(stderr,
               "[test_lossless_kv_codec_gpu] >64MiB multi-wave PASS: raw=%zu B -> pkt=%zu B (%.2fx) "
               "mode=%s green_ctx_active=%d codec_sms=%d encode_ms=%.2f decode_ms=%.2f\n",
               raw_total, pkt_len,
               static_cast<double>(raw_total) / static_cast<double>(pkt_len),
               mode_name(gpu_ws.mode()), st.green_ctx_active, st.codec_sms, enc_ms, dec_ms);

  TEST_CHECK(cudaFree(d_raw) == cudaSuccess);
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
  test_encode_gpu_gathered_zero_bounce();
  test_multiwave_over_64mib_parity();

  if (g_failures != 0) {
    std::fprintf(stderr, "[test_lossless_kv_codec_gpu] FAILED (%d check(s) failed)\n", g_failures);
    return 1;
  }
  std::fprintf(stderr, "[test_lossless_kv_codec_gpu] PASS (all GPU parity & Green Context checks succeeded)\n");
  return 0;
}
