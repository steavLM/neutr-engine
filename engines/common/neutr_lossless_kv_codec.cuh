// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_lossless_kv_codec.cuh — Lossless KV Codec Workspace API Header
// =============================================================================
// Thin C++/CUDA API header declaring `neutr_kv_codec::GpuCodecWorkspace`,
// `CodecMode`, and the 80-byte POD `CodecStats` struct shared by Qwen and
// Glimmer backends. Contains ZERO `__global__` definitions so host/HIP builds
// and multi-TU CUDA builds never duplicate device symbols.
//
// When `NEUTR_KV_CODEC_HAS_CUDA_TU` is defined as non-zero (and not building
// for ROCm/HIP), the workspace methods are implemented out-of-line by
// `engines/common/neutr_lossless_kv_codec_gpu.cu` (compiled without
// `--use_fast_math`). Otherwise, inline host/HIP fallback definitions are
// provided directly in this header.
// =============================================================================
#pragma once

#include "strata_arch_macros.h"
#include "neutr_lossless_kv_codec_host.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <type_traits>
#include <vector>

#if STRATA_IS_HIP_AMD_ENABLED
#  include <hip/hip_runtime.h>
#endif

namespace neutr_kv_codec {

enum class CodecMode : int32_t {
  OFF = 0,
  CPU = 1,
  GPU = 2,
};

inline CodecMode mode_from_int(int32_t v) noexcept {
  if (v == static_cast<int32_t>(CodecMode::CPU)) return CodecMode::CPU;
  if (v == static_cast<int32_t>(CodecMode::GPU)) return CodecMode::GPU;
  return CodecMode::OFF;
}

inline const char* mode_name(CodecMode m) noexcept {
  switch (m) {
    case CodecMode::CPU: return "cpu";
    case CodecMode::GPU: return "gpu";
    case CodecMode::OFF:
    default:             return "off";
  }
}

// Binary-exact 80-byte POD telemetry snapshot (align 8, matches
// StrataKvCodecStats and GlimmerKvCodecStats layout byte-for-byte).
struct alignas(8) CodecStats {
  int32_t  mode                   = 0;
  int32_t  green_ctx_active       = 0;
  int32_t  codec_sms              = 0;
  int32_t  reserved0              = 0;
  uint64_t encode_calls           = 0u;
  uint64_t decode_calls           = 0u;
  uint64_t raw_bytes_total        = 0u;
  uint64_t compressed_bytes_total = 0u;
  uint64_t literal_fallbacks      = 0u;
  uint64_t crc_errors             = 0u;
  double   encode_ms_total        = 0.0;
  double   decode_ms_total        = 0.0;
};
static_assert(sizeof(CodecStats) == 80, "CodecStats must be 80 bytes");
static_assert(alignof(CodecStats) == 8, "CodecStats must be 8-byte aligned");
static_assert(offsetof(CodecStats, mode) == 0, "CodecStats.mode offset mismatch");
static_assert(offsetof(CodecStats, encode_calls) == 16, "CodecStats.encode_calls offset mismatch");
static_assert(offsetof(CodecStats, encode_ms_total) == 64, "CodecStats.encode_ms_total offset mismatch");
static_assert(offsetof(CodecStats, decode_ms_total) == 72, "CodecStats.decode_ms_total offset mismatch");
static_assert(std::is_trivially_copyable<CodecStats>::value, "CodecStats must be POD");

struct DeviceCopyOp {
  const void* d_ptr;
  uint64_t    raw_off;
  uint64_t    bytes;
};

struct GpuCodecWorkspace {
  mutable std::mutex mu_;
  CodecMode          mode_             = CodecMode::OFF;
  bool               enable_green_ctx_ = false;
  int32_t            req_codec_sms_    = 8;
  int32_t            dev_id_           = 0;
  CodecStats         stats_{};
  void*              gpu_impl_         = nullptr;

  GpuCodecWorkspace() = default;
  GpuCodecWorkspace(const GpuCodecWorkspace&) = delete;
  GpuCodecWorkspace& operator=(const GpuCodecWorkspace&) = delete;
  GpuCodecWorkspace(GpuCodecWorkspace&&) = delete;
  GpuCodecWorkspace& operator=(GpuCodecWorkspace&&) = delete;

  ~GpuCodecWorkspace() { destroy(); }

  int32_t    configure(CodecMode mode, bool enable_green_ctx = false,
                       int32_t codec_sms = 8, int32_t dev_id = 0);
  void       destroy();

  CodecMode  mode() const;
  CodecStats stats() const;
  bool       is_green_ctx_active() const;
  int32_t    codec_sms() const;

  int32_t    encode_bytes(const uint8_t* raw, size_t raw_bytes,
                          const NeutrSpanDesc* descs, uint32_t ndescs,
                          uint8_t* out_buf, size_t out_cap, size_t* out_written,
                          void* primary_cuda_stream = nullptr);

  int32_t    encode_gpu_raw(const uint8_t* d_raw, size_t raw_bytes,
                            const NeutrSpanDesc* descs, uint32_t ndescs,
                            uint8_t* out_host_buf, size_t out_cap, size_t* out_written,
                            void* primary_cuda_stream = nullptr);

  int32_t    encode_gpu_gathered(
      const uint8_t* h_hdr, size_t hdr_bytes,
      const DeviceCopyOp* ops, uint32_t nops, size_t raw_bytes,
      const NeutrSpanDesc* descs, uint32_t ndescs,
      uint8_t* out_host_buf, size_t out_cap, size_t* out_written,
      void* primary_cuda_stream = nullptr);

  int32_t    decode_bytes(const uint8_t* in_buf, size_t in_bytes,
                          uint8_t* out_raw, size_t out_cap, size_t* out_written,
                          void* primary_cuda_stream = nullptr);

  int32_t    decode_to_gpu_raw(const uint8_t* in_host_buf, size_t in_bytes,
                               uint8_t* d_out_raw, size_t out_cap, size_t* out_written,
                               void* primary_cuda_stream = nullptr);
};

// =============================================================================
// Inline Host / ROCm-HIP Fallback Implementations (when CUDA TU is not linked)
// =============================================================================

#if !(defined(NEUTR_KV_CODEC_HAS_CUDA_TU) && (NEUTR_KV_CODEC_HAS_CUDA_TU != 0)) || STRATA_IS_HIP_AMD_ENABLED

inline int32_t GpuCodecWorkspace::configure(CodecMode mode, bool enable_green_ctx,
                                            int32_t codec_sms, int32_t dev_id) {
  std::lock_guard<std::mutex> lk(mu_);
  // Without the standalone CUDA TU (pure host or ROCm/HIP build), GPU mode
  // transparently executes on the bit-exact host codec with 0 B VRAM allocated.
  mode_ = (mode == CodecMode::GPU) ? CodecMode::CPU : mode;
  enable_green_ctx_ = enable_green_ctx;
  req_codec_sms_    = codec_sms;
  dev_id_           = dev_id;
  stats_.mode             = static_cast<int32_t>(mode_);
  stats_.green_ctx_active = 0;
  stats_.codec_sms        = 0;
  return kOk;
}

inline void GpuCodecWorkspace::destroy() {
  std::lock_guard<std::mutex> lk(mu_);
  gpu_impl_               = nullptr;
  mode_                   = CodecMode::OFF;
  stats_.mode             = static_cast<int32_t>(CodecMode::OFF);
  stats_.green_ctx_active = 0;
  stats_.codec_sms        = 0;
}

inline CodecMode GpuCodecWorkspace::mode() const {
  std::lock_guard<std::mutex> lk(mu_);
  return mode_;
}

inline CodecStats GpuCodecWorkspace::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

inline bool GpuCodecWorkspace::is_green_ctx_active() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.green_ctx_active != 0;
}

inline int32_t GpuCodecWorkspace::codec_sms() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.codec_sms;
}

inline int32_t GpuCodecWorkspace::encode_bytes(const uint8_t* raw, size_t raw_bytes,
                                               const NeutrSpanDesc* descs, uint32_t ndescs,
                                               uint8_t* out_buf, size_t out_cap,
                                               size_t* out_written,
                                               void* primary_cuda_stream) {
  (void)primary_cuda_stream;
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;
  if (mode_ == CodecMode::OFF) {
    if (out_cap < raw_bytes) return kErrBufSmall;
    if (raw_bytes > 0u) {
      if (!raw || !out_buf) return kErrInvalidArg;
      std::memcpy(out_buf, raw, raw_bytes);
    }
    if (out_written) *out_written = raw_bytes;
    return kOk;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bool was_literal = false;
  size_t written = 0u;
  const int32_t rc = encode_host(raw, raw_bytes, descs, ndescs, out_buf, out_cap, &written, &was_literal);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (rc == kOk) {
    stats_.encode_calls += 1u;
    stats_.raw_bytes_total += static_cast<uint64_t>(raw_bytes);
    stats_.compressed_bytes_total += static_cast<uint64_t>(written);
    if (was_literal) stats_.literal_fallbacks += 1u;
    stats_.encode_ms_total += ms;
    if (out_written) *out_written = written;
  }
  return rc;
}

inline int32_t GpuCodecWorkspace::decode_bytes(const uint8_t* in_buf, size_t in_bytes,
                                               uint8_t* out_raw, size_t out_cap,
                                               size_t* out_written,
                                               void* primary_cuda_stream) {
  (void)primary_cuda_stream;
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;

  const auto t0 = std::chrono::steady_clock::now();
  size_t written = 0u;
  const int32_t rc = decode_host(in_buf, in_bytes, out_raw, out_cap, &written);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  if (rc == kOk) {
    stats_.decode_calls += 1u;
    stats_.decode_ms_total += ms;
    if (out_written) *out_written = written;
  } else if (rc == kErrStoredCrc || rc == kErrOrigCrc) {
    stats_.crc_errors += 1u;
  }
  return rc;
}

inline int32_t GpuCodecWorkspace::encode_gpu_raw(const uint8_t* d_raw, size_t raw_bytes,
                                                 const NeutrSpanDesc* descs, uint32_t ndescs,
                                                 uint8_t* out_host_buf, size_t out_cap,
                                                 size_t* out_written,
                                                 void* primary_cuda_stream) {
#if STRATA_IS_HIP_AMD_ENABLED
  if (out_written) *out_written = 0u;
  if (raw_bytes > 0u && !d_raw) return kErrInvalidArg;
  std::vector<uint8_t> host_raw;
  try {
    host_raw.resize(raw_bytes);
  } catch (const std::bad_alloc&) {
    return kErrGpuRuntime;
  }
  if (raw_bytes > 0u) {
    hipStream_t s = static_cast<hipStream_t>(primary_cuda_stream);
    if (hipMemcpyAsync(host_raw.data(), d_raw, raw_bytes, hipMemcpyDeviceToHost, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
      return kErrGpuRuntime;
    }
  }
  return encode_bytes(host_raw.data(), raw_bytes, descs, ndescs, out_host_buf, out_cap, out_written, nullptr);
#else
  (void)d_raw;
  (void)raw_bytes;
  (void)descs;
  (void)ndescs;
  (void)out_host_buf;
  (void)out_cap;
  (void)primary_cuda_stream;
  if (out_written) *out_written = 0u;
  return kErrUnsupported;
#endif
}

inline int32_t GpuCodecWorkspace::encode_gpu_gathered(
    const uint8_t* h_hdr, size_t hdr_bytes,
    const DeviceCopyOp* ops, uint32_t nops, size_t raw_bytes,
    const NeutrSpanDesc* descs, uint32_t ndescs,
    uint8_t* out_host_buf, size_t out_cap, size_t* out_written,
    void* primary_cuda_stream) {
  if (out_written) *out_written = 0u;
  if (!out_host_buf) return kErrInvalidArg;
  if (hdr_bytes > raw_bytes) return kErrInvalidArg;
  if (hdr_bytes > 0u && !h_hdr) return kErrInvalidArg;
  if (nops > 0u && !ops) return kErrInvalidArg;

  bool has_device_bytes = false;
  for (uint32_t i = 0u; i < nops; ++i) {
    if (ops[i].bytes == 0u) continue;
    if (!ops[i].d_ptr) return kErrInvalidArg;
    if (ops[i].raw_off < static_cast<uint64_t>(hdr_bytes) ||
        ops[i].raw_off > static_cast<uint64_t>(raw_bytes) ||
        ops[i].bytes > static_cast<uint64_t>(raw_bytes) - ops[i].raw_off) {
      return kErrInvalidArg;
    }
    has_device_bytes = true;
  }

#if STRATA_IS_HIP_AMD_ENABLED
  std::vector<uint8_t> host_raw;
  try {
    host_raw.assign(raw_bytes, 0u);
  } catch (const std::bad_alloc&) {
    return kErrGpuRuntime;
  }
  if (hdr_bytes > 0u) {
    std::memcpy(host_raw.data(), h_hdr, hdr_bytes);
  }
  if (has_device_bytes) {
    hipStream_t s = static_cast<hipStream_t>(primary_cuda_stream);
    for (uint32_t i = 0u; i < nops; ++i) {
      if (ops[i].bytes == 0u) continue;
      if (hipMemcpyAsync(host_raw.data() + static_cast<size_t>(ops[i].raw_off),
                         ops[i].d_ptr, static_cast<size_t>(ops[i].bytes),
                         hipMemcpyDeviceToHost, s) != hipSuccess) {
        return kErrGpuRuntime;
      }
    }
    if (hipStreamSynchronize(s) != hipSuccess) {
      return kErrGpuRuntime;
    }
  }
  return encode_bytes(host_raw.data(), raw_bytes, descs, ndescs,
                      out_host_buf, out_cap, out_written, nullptr);
#else
  (void)primary_cuda_stream;
  if (has_device_bytes) return kErrInvalidArg;
  if (hdr_bytes == raw_bytes) {
    return encode_bytes(h_hdr, raw_bytes, descs, ndescs,
                        out_host_buf, out_cap, out_written, nullptr);
  }
  std::vector<uint8_t> host_raw;
  try {
    host_raw.assign(raw_bytes, 0u);
  } catch (const std::bad_alloc&) {
    return kErrGpuRuntime;
  }
  if (hdr_bytes > 0u) {
    std::memcpy(host_raw.data(), h_hdr, hdr_bytes);
  }
  return encode_bytes(host_raw.data(), raw_bytes, descs, ndescs,
                      out_host_buf, out_cap, out_written, nullptr);
#endif
}

inline int32_t GpuCodecWorkspace::decode_to_gpu_raw(const uint8_t* in_host_buf, size_t in_bytes,
                                                    uint8_t* d_out_raw, size_t out_cap,
                                                    size_t* out_written,
                                                    void* primary_cuda_stream) {
#if STRATA_IS_HIP_AMD_ENABLED
  if (out_written) *out_written = 0u;
  NeutrLosslessHeader hdr{};
  const int32_t hrc = validate_ntlk_envelope(in_host_buf, in_bytes, &hdr);
  if (hrc != kOk) {
    if (hrc == kErrStoredCrc) {
      std::lock_guard<std::mutex> lk(mu_);
      stats_.crc_errors += 1u;
    }
    return hrc;
  }
  if (hdr.orig_bytes > static_cast<uint64_t>(out_cap)) return kErrBufSmall;
  if (hdr.orig_bytes > 0u && !d_out_raw) return kErrInvalidArg;
  std::vector<uint8_t> host_raw;
  try {
    host_raw.resize(static_cast<size_t>(hdr.orig_bytes));
  } catch (const std::bad_alloc&) {
    return kErrGpuRuntime;
  }
  size_t written = 0u;
  const int32_t drc = decode_bytes(in_host_buf, in_bytes, host_raw.data(), host_raw.size(), &written, nullptr);
  if (drc != kOk) return drc;
  if (written > 0u) {
    hipStream_t s = static_cast<hipStream_t>(primary_cuda_stream);
    if (hipMemcpyAsync(d_out_raw, host_raw.data(), written, hipMemcpyHostToDevice, s) != hipSuccess ||
        hipStreamSynchronize(s) != hipSuccess) {
      return kErrGpuRuntime;
    }
  }
  if (out_written) *out_written = written;
  return kOk;
#else
  (void)in_host_buf;
  (void)in_bytes;
  (void)d_out_raw;
  (void)out_cap;
  (void)primary_cuda_stream;
  if (out_written) *out_written = 0u;
  return kErrUnsupported;
#endif
}

#endif  // !NEUTR_KV_CODEC_HAS_CUDA_TU || STRATA_IS_HIP_AMD_ENABLED

}  // namespace neutr_kv_codec
