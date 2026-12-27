// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// neutr_lossless_kv_codec_gpu.cu — Standalone CUDA Lossless KV Codec TU
// =============================================================================
// Must be compiled WITHOUT `--use_fast_math` so IEEE-754 operations
// (`__fsub_rn`, `__fdiv_rn`, `__fmaf_rn`) match `neutr_lossless_kv_codec_host.hpp`
// bit-for-bit across `sm_86`, `sm_89`, `sm_120a`, and `sm_121a`.
//
// Properties:
//   - Zero `extern "C"` symbols (all code inside `namespace neutr_kv_codec`).
//   - Zero stack and zero local-memory spills (`0 B STACK / 0 B LOCAL`) across
//     every `__global__` kernel.
//   - Executes on a disjoint CUDA 13 Green Context SM partition + lowest-priority
//     non-blocking stream (`neutr_green_ctx::CodecGreenCtx`), with safe fallback.
//   - Lazy-allocated bounded device scratch (0 B idle VRAM when `mode != GPU`,
//     clean fallback to host reference codec on large payloads or OOM).
// =============================================================================

#ifndef NEUTR_KV_CODEC_HAS_CUDA_TU
#  define NEUTR_KV_CODEC_HAS_CUDA_TU 1
#endif

#include "neutr_lossless_kv_codec.cuh"
#include "neutr_green_ctx.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace neutr_kv_codec {

namespace gpu_detail {

// =============================================================================
// Device Alignment-Safe Memory & Bit-Exact Arithmetic Primitives
// =============================================================================

__device__ __forceinline__ uint16_t read_u16_le_dev(const uint8_t* p) {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               (static_cast<uint16_t>(p[1]) << 8));
}

__device__ __forceinline__ uint32_t read_u32_le_dev(const uint8_t* p) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    return *reinterpret_cast<const uint32_t*>(p);
  }
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ void write_u16_le_dev(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

__device__ __forceinline__ void write_u32_le_dev(uint8_t* p, uint32_t v) {
  if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(p) = v;
    return;
  }
  p[0] = static_cast<uint8_t>(v & 0xFFu);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  p[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  p[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

__device__ __forceinline__ uint32_t order_u32_dev(uint32_t u) {
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ uint32_t unorder_u32_dev(uint32_t o) {
  return (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
}

__device__ __forceinline__ uint32_t residual_u32_dev(uint32_t actual_bits, uint32_t pred_bits) {
  const uint32_t diff = order_u32_dev(actual_bits) - order_u32_dev(pred_bits);
  return (diff << 1) ^ (0u - (diff >> 31));
}

__device__ __forceinline__ uint32_t restore_u32_dev(uint32_t pred_bits, uint32_t res) {
  const uint32_t diff = (res >> 1) ^ (0u - (res & 1u));
  return unorder_u32_dev(order_u32_dev(pred_bits) + diff);
}

__device__ __forceinline__ uint16_t order_u16_dev(uint16_t u) {
  return (u & 0x8000u) ? static_cast<uint16_t>(~u) : static_cast<uint16_t>(u ^ 0x8000u);
}

__device__ __forceinline__ uint16_t unorder_u16_dev(uint16_t o) {
  return (o & 0x8000u) ? static_cast<uint16_t>(o ^ 0x8000u) : static_cast<uint16_t>(~o);
}

__device__ __forceinline__ uint16_t residual_u16_dev(uint16_t actual_bits, uint16_t pred_bits) {
  const uint16_t diff = static_cast<uint16_t>(order_u16_dev(actual_bits) - order_u16_dev(pred_bits));
  const uint32_t d = static_cast<uint32_t>(diff);
  const uint32_t s = (d & 0x8000u) ? 0xFFFFu : 0u;
  return static_cast<uint16_t>(((d << 1) ^ s) & 0xFFFFu);
}

__device__ __forceinline__ uint16_t restore_u16_dev(uint16_t pred_bits, uint16_t res) {
  const uint32_t z = static_cast<uint32_t>(res);
  const uint32_t s = (z & 1u) ? 0xFFFFu : 0u;
  const uint16_t diff = static_cast<uint16_t>(((z >> 1) ^ s) & 0xFFFFu);
  return unorder_u16_dev(static_cast<uint16_t>(order_u16_dev(pred_bits) + diff));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits_dev(float f) {
  uint32_t bits = __float_as_uint(f);
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    if ((bits & 0x007FFFFFu) != 0u) {
      return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>(bits >> 16);
  }
  const uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x00007FFFu + lsb;
  return static_cast<uint16_t>(bits >> 16);
}

__device__ __forceinline__ float sanitize_f32_bits_dev(uint32_t u) {
  const uint32_t exp = (u >> 23) & 0xFFu;
  if (exp < kSanitizeExpMin || exp > kSanitizeExpMax) return 0.0f;
  return __uint_as_float(u);
}

__device__ __forceinline__ float sanitize_bf16_bits_dev(uint16_t b) {
  return sanitize_f32_bits_dev(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ bool is_valid_pivot_dev(float d) {
  const uint32_t exp = (__float_as_uint(d) >> 23) & 0xFFu;
  return (exp >= kPivotExpMin && exp <= kPivotExpMax);
}

__device__ __forceinline__ float guard_vec_elem_dev(float v) {
  const uint32_t exp = (__float_as_uint(v) >> 23) & 0xFFu;
  if (exp > kPivotExpMax) return 0.0f;
  return v;
}

__device__ __forceinline__ float safe_pivot_scale_dev(float l_val, float d_val) {
  if (!is_valid_pivot_dev(d_val)) return 0.0f;
  const uint32_t l_exp = (__float_as_uint(l_val) >> 23) & 0xFFu;
  if (l_exp == 0u || l_exp > kPivotExpMax) return 0.0f;
  const float sc = __fdiv_rn(l_val, d_val);
  const uint32_t sc_exp = (__float_as_uint(sc) >> 23) & 0xFFu;
  if (sc_exp > kScaleExpMax) return 0.0f;
  return sc;
}

__device__ __forceinline__ bool better_piv_dev(uint32_t a_abs, uint32_t a_idx,
                                               uint32_t b_abs, uint32_t b_idx) {
  if (a_idx == 0xFFFFFFFFu) return false;
  if (b_idx == 0xFFFFFFFFu) return true;
  return (a_abs > b_abs) || (a_abs == b_abs && a_idx < b_idx);
}

// =============================================================================
// 1. 64-Pivot Low-Rank 128x128 Matrix Predictor Kernels (F32 & BF16)
//    Dynamic SMEM = 65536 B (`extern __shared__ float p[]`), 0 B STACK / LOCAL
// =============================================================================

template <bool IsBf16>
__device__ __forceinline__ void predict_128_enc_impl(
    const uint8_t* __restrict__ d_raw,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_mat_meta_base,
    uint32_t* __restrict__ d_seq_res) {
  extern __shared__ float p[];
  __shared__ float    s_u[kMatDim];
  __shared__ float    s_l[kMatDim];
  __shared__ uint8_t  s_row_done[kMatDim];
  __shared__ uint8_t  s_col_done[kMatDim];
  __shared__ uint8_t  s_piv_r[kMatPivots];
  __shared__ uint8_t  s_piv_c[kMatPivots];
  __shared__ uint8_t  s_row_ord[kMatDim];
  __shared__ uint8_t  s_col_ord[kMatDim];
  __shared__ uint32_t s_red_mag[8];
  __shared__ uint32_t s_red_idx[8];
  __shared__ float    s_piv_d;
  __shared__ int32_t  s_d_valid;

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint8_t* raw_mat = d_raw + d_mat_raw_offsets[m];
  uint8_t* meta_ptr = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes;
  uint8_t* out_pr = meta_ptr;
  uint8_t* out_pc = meta_ptr + kMatPivots;
  uint32_t* out_res = d_seq_res + static_cast<size_t>(m) * kMatElems;

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    if constexpr (IsBf16) {
      p[i] = sanitize_bf16_bits_dev(read_u16_le_dev(raw_mat + i * 2u));
    } else {
      p[i] = sanitize_f32_bits_dev(read_u32_le_dev(raw_mat + i * 4u));
    }
  }
  if (tid < kMatDim) {
    s_row_done[tid] = 0u;
    s_col_done[tid] = 0u;
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    uint32_t best_abs = 0u;
    uint32_t best_idx = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < kMatElems; i += 256u) {
      const uint32_t r = i >> 7;
      const uint32_t c = i & 127u;
      if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
        const uint32_t abs_u = __float_as_uint(p[i]) & 0x7FFFFFFFu;
        if (better_piv_dev(abs_u, i, best_abs, best_idx)) {
          best_abs = abs_u;
          best_idx = i;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const uint32_t o_abs = __shfl_down_sync(0xFFFFFFFFu, best_abs, off);
      const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
      if (better_piv_dev(o_abs, o_idx, best_abs, best_idx)) {
        best_abs = o_abs;
        best_idx = o_idx;
      }
    }
    if ((tid & 31u) == 0u) {
      s_red_mag[tid >> 5] = best_abs;
      s_red_idx[tid >> 5] = best_idx;
    }
    __syncthreads();

    if (tid == 0u) {
      uint32_t g_abs = 0u;
      uint32_t g_idx = 0xFFFFFFFFu;
      for (uint32_t w = 0u; w < 8u; ++w) {
        if (better_piv_dev(s_red_mag[w], s_red_idx[w], g_abs, g_idx)) {
          g_abs = s_red_mag[w];
          g_idx = s_red_idx[w];
        }
      }
      const uint32_t pr = g_idx >> 7;
      const uint32_t pc = g_idx & 127u;
      s_piv_r[k] = static_cast<uint8_t>(pr);
      s_piv_c[k] = static_cast<uint8_t>(pc);
      out_pr[k]  = static_cast<uint8_t>(pr);
      out_pc[k]  = static_cast<uint8_t>(pc);
      s_row_done[pr] = 1u;
      s_col_done[pc] = 1u;
      const float d = p[pr * kMatDim + pc];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;
    }
    __syncthreads();

    if (s_d_valid != 0) {
      const uint32_t pr = s_piv_r[k];
      const uint32_t pc = s_piv_c[k];
      if (tid < kMatDim) {
        s_u[tid] = (s_col_done[tid] != 0u) ? 0.0f : guard_vec_elem_dev(p[pr * kMatDim + tid]);
      } else {
        const uint32_t r = tid - kMatDim;
        s_l[r] = (s_row_done[r] != 0u) ? 0.0f : safe_pivot_scale_dev(p[r * kMatDim + pc], s_piv_d);
      }
      __syncthreads();

      for (uint32_t i = tid; i < kMatElems; i += 256u) {
        const uint32_t r = i >> 7;
        const uint32_t c = i & 127u;
        if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
          p[i] = __fmaf_rn(-s_l[r], s_u[c], p[i]);
        }
      }
      __syncthreads();
    }
  }

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    p[i] = 0.0f;
  }
  if (tid < kMatDim) {
    s_row_done[tid] = 0u;
    s_col_done[tid] = 0u;
    s_row_ord[tid]  = 0xFFu;
    s_col_ord[tid]  = 0xFFu;
  }
  __syncthreads();

  if (tid == 0u) {
    for (uint32_t k = 0u; k < kMatPivots; ++k) {
      s_row_ord[s_piv_r[k]] = static_cast<uint8_t>(k);
      s_col_ord[s_piv_c[k]] = static_cast<uint8_t>(k);
    }
    uint32_t nr = kMatPivots;
    uint32_t nc = kMatPivots;
    for (uint32_t i = 0u; i < kMatDim; ++i) {
      if (s_row_ord[i] == 0xFFu) s_row_ord[i] = static_cast<uint8_t>(nr++);
      if (s_col_ord[i] == 0xFFu) s_col_ord[i] = static_cast<uint8_t>(nc++);
    }
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = s_piv_r[k];
    const uint32_t pc = s_piv_c[k];
    const uint32_t shell_base = k * (256u - k);

    if (tid < kMatDim) {
      const uint32_t c = tid;
      if (s_col_done[c] == 0u) {
        const uint32_t idx = pr * kMatDim + c;
        const float pred = p[idx];
        const uint32_t seq_idx = shell_base + (static_cast<uint32_t>(s_col_ord[c]) - k);
        float san = 0.0f;
        if constexpr (IsBf16) {
          const uint16_t raw_b = read_u16_le_dev(raw_mat + idx * 2u);
          out_res[seq_idx] = residual_u16_dev(raw_b, f32_to_bf16_rn_bits_dev(pred));
          san = sanitize_bf16_bits_dev(raw_b);
        } else {
          const uint32_t raw_u = read_u32_le_dev(raw_mat + idx * 4u);
          out_res[seq_idx] = residual_u32_dev(raw_u, __float_as_uint(pred));
          san = sanitize_f32_bits_dev(raw_u);
        }
        s_u[c] = guard_vec_elem_dev(__fsub_rn(san, pred));
      } else {
        s_u[c] = 0.0f;
      }
    } else {
      const uint32_t r = tid - kMatDim;
      if (s_row_done[r] == 0u && r != pr) {
        const uint32_t idx = r * kMatDim + pc;
        const float pred = p[idx];
        const uint32_t seq_idx =
            shell_base + (128u - k) + (static_cast<uint32_t>(s_row_ord[r]) - k - 1u);
        float san = 0.0f;
        if constexpr (IsBf16) {
          const uint16_t raw_b = read_u16_le_dev(raw_mat + idx * 2u);
          out_res[seq_idx] = residual_u16_dev(raw_b, f32_to_bf16_rn_bits_dev(pred));
          san = sanitize_bf16_bits_dev(raw_b);
        } else {
          const uint32_t raw_u = read_u32_le_dev(raw_mat + idx * 4u);
          out_res[seq_idx] = residual_u32_dev(raw_u, __float_as_uint(pred));
          san = sanitize_f32_bits_dev(raw_u);
        }
        s_l[r] = guard_vec_elem_dev(__fsub_rn(san, pred));
      } else {
        s_l[r] = 0.0f;
      }
    }
    __syncthreads();

    if (tid == 0u) {
      const float d = s_u[pc];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;
      s_row_done[pr] = 1u;
      s_col_done[pc] = 1u;
    }
    __syncthreads();

    if (s_d_valid != 0) {
      if (tid < kMatDim) {
        s_l[tid] = (s_row_done[tid] != 0u) ? 0.0f : safe_pivot_scale_dev(s_l[tid], s_piv_d);
      }
      __syncthreads();

      for (uint32_t i = tid; i < kMatElems; i += 256u) {
        const uint32_t r = i >> 7;
        const uint32_t c = i & 127u;
        if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
          p[i] = __fmaf_rn(s_l[r], s_u[c], p[i]);
        }
      }
      __syncthreads();
    }
  }

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    const uint32_t r = i >> 7;
    const uint32_t c = i & 127u;
    if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
      const uint32_t ir = static_cast<uint32_t>(s_row_ord[r]) - kMatPivots;
      const uint32_t jc = static_cast<uint32_t>(s_col_ord[c]) - kMatPivots;
      const uint32_t seq_idx = 12288u + ir * 64u + jc;
      const float pred = p[i];
      if constexpr (IsBf16) {
        const uint16_t raw_b = read_u16_le_dev(raw_mat + i * 2u);
        out_res[seq_idx] = residual_u16_dev(raw_b, f32_to_bf16_rn_bits_dev(pred));
      } else {
        const uint32_t raw_u = read_u32_le_dev(raw_mat + i * 4u);
        out_res[seq_idx] = residual_u32_dev(raw_u, __float_as_uint(pred));
      }
    }
  }
}

template <bool IsBf16>
__device__ __forceinline__ void predict_128_dec_impl(
    const uint32_t* __restrict__ d_seq_res,
    const uint8_t* __restrict__ d_mat_meta_base,
    const uint8_t* __restrict__ d_mat_bad,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_out_raw) {
  extern __shared__ float p[];
  __shared__ float   s_u[kMatDim];
  __shared__ float   s_l[kMatDim];
  __shared__ uint8_t s_row_done[kMatDim];
  __shared__ uint8_t s_col_done[kMatDim];
  __shared__ uint8_t s_piv_r[kMatPivots];
  __shared__ uint8_t s_piv_c[kMatPivots];
  __shared__ uint8_t s_row_ord[kMatDim];
  __shared__ uint8_t s_col_ord[kMatDim];
  __shared__ float   s_piv_d;
  __shared__ int32_t s_d_valid;

  const uint32_t m = blockIdx.x;
  if (d_mat_bad[m] != 0u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t* in_res = d_seq_res + static_cast<size_t>(m) * kMatElems;
  const uint8_t* meta_ptr = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes;
  const uint8_t* in_pr = meta_ptr;
  const uint8_t* in_pc = meta_ptr + kMatPivots;
  uint8_t* out_mat = d_out_raw + d_mat_raw_offsets[m];

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    p[i] = 0.0f;
  }
  if (tid < kMatDim) {
    s_row_done[tid] = 0u;
    s_col_done[tid] = 0u;
    s_row_ord[tid]  = 0xFFu;
    s_col_ord[tid]  = 0xFFu;
  }
  if (tid < kMatPivots) {
    s_piv_r[tid] = in_pr[tid];
    s_piv_c[tid] = in_pc[tid];
  }
  __syncthreads();

  if (tid == 0u) {
    for (uint32_t k = 0u; k < kMatPivots; ++k) {
      s_row_ord[s_piv_r[k]] = static_cast<uint8_t>(k);
      s_col_ord[s_piv_c[k]] = static_cast<uint8_t>(k);
    }
    uint32_t nr = kMatPivots;
    uint32_t nc = kMatPivots;
    for (uint32_t i = 0u; i < kMatDim; ++i) {
      if (s_row_ord[i] == 0xFFu) s_row_ord[i] = static_cast<uint8_t>(nr++);
      if (s_col_ord[i] == 0xFFu) s_col_ord[i] = static_cast<uint8_t>(nc++);
    }
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = s_piv_r[k];
    const uint32_t pc = s_piv_c[k];
    const uint32_t shell_base = k * (256u - k);

    if (tid < kMatDim) {
      const uint32_t c = tid;
      if (s_col_done[c] == 0u) {
        const uint32_t idx = pr * kMatDim + c;
        const float pred = p[idx];
        const uint32_t seq_idx = shell_base + (static_cast<uint32_t>(s_col_ord[c]) - k);
        float san = 0.0f;
        if constexpr (IsBf16) {
          const uint16_t raw_b = restore_u16_dev(
              f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
          write_u16_le_dev(out_mat + idx * 2u, raw_b);
          san = sanitize_bf16_bits_dev(raw_b);
        } else {
          const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
          write_u32_le_dev(out_mat + idx * 4u, raw_u);
          san = sanitize_f32_bits_dev(raw_u);
        }
        s_u[c] = guard_vec_elem_dev(__fsub_rn(san, pred));
      } else {
        s_u[c] = 0.0f;
      }
    } else {
      const uint32_t r = tid - kMatDim;
      if (s_row_done[r] == 0u && r != pr) {
        const uint32_t idx = r * kMatDim + pc;
        const float pred = p[idx];
        const uint32_t seq_idx =
            shell_base + (128u - k) + (static_cast<uint32_t>(s_row_ord[r]) - k - 1u);
        float san = 0.0f;
        if constexpr (IsBf16) {
          const uint16_t raw_b = restore_u16_dev(
              f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
          write_u16_le_dev(out_mat + idx * 2u, raw_b);
          san = sanitize_bf16_bits_dev(raw_b);
        } else {
          const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
          write_u32_le_dev(out_mat + idx * 4u, raw_u);
          san = sanitize_f32_bits_dev(raw_u);
        }
        s_l[r] = guard_vec_elem_dev(__fsub_rn(san, pred));
      } else {
        s_l[r] = 0.0f;
      }
    }
    __syncthreads();

    if (tid == 0u) {
      const float d = s_u[pc];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;
      s_row_done[pr] = 1u;
      s_col_done[pc] = 1u;
    }
    __syncthreads();

    if (s_d_valid != 0) {
      if (tid < kMatDim) {
        s_l[tid] = (s_row_done[tid] != 0u) ? 0.0f : safe_pivot_scale_dev(s_l[tid], s_piv_d);
      }
      __syncthreads();

      for (uint32_t i = tid; i < kMatElems; i += 256u) {
        const uint32_t r = i >> 7;
        const uint32_t c = i & 127u;
        if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
          p[i] = __fmaf_rn(s_l[r], s_u[c], p[i]);
        }
      }
      __syncthreads();
    }
  }

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    const uint32_t r = i >> 7;
    const uint32_t c = i & 127u;
    if (s_row_done[r] == 0u && s_col_done[c] == 0u) {
      const uint32_t ir = static_cast<uint32_t>(s_row_ord[r]) - kMatPivots;
      const uint32_t jc = static_cast<uint32_t>(s_col_ord[c]) - kMatPivots;
      const uint32_t seq_idx = 12288u + ir * 64u + jc;
      const float pred = p[i];
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16_dev(
            f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
        write_u16_le_dev(out_mat + i * 2u, raw_b);
      } else {
        const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
        write_u32_le_dev(out_mat + i * 4u, raw_u);
      }
    }
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_predict_f32_128_enc(
    const uint8_t* __restrict__ d_raw,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_mat_meta_base,
    uint32_t* __restrict__ d_seq_res) {
  predict_128_enc_impl<false>(d_raw, d_mat_raw_offsets, d_mat_meta_base, d_seq_res);
}

__global__ __launch_bounds__(256, 1) void k_ntlk_predict_f32_128_dec(
    const uint32_t* __restrict__ d_seq_res,
    const uint8_t* __restrict__ d_mat_meta_base,
    const uint8_t* __restrict__ d_mat_bad,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_out_raw) {
  predict_128_dec_impl<false>(d_seq_res, d_mat_meta_base, d_mat_bad, d_mat_raw_offsets, d_out_raw);
}

__global__ __launch_bounds__(256, 1) void k_ntlk_predict_bf16_128_enc(
    const uint8_t* __restrict__ d_raw,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_mat_meta_base,
    uint32_t* __restrict__ d_seq_res) {
  predict_128_enc_impl<true>(d_raw, d_mat_raw_offsets, d_mat_meta_base, d_seq_res);
}

__global__ __launch_bounds__(256, 1) void k_ntlk_predict_bf16_128_dec(
    const uint32_t* __restrict__ d_seq_res,
    const uint8_t* __restrict__ d_mat_meta_base,
    const uint8_t* __restrict__ d_mat_bad,
    const uint64_t* __restrict__ d_mat_raw_offsets,
    uint8_t* __restrict__ d_out_raw) {
  predict_128_dec_impl<true>(d_seq_res, d_mat_meta_base, d_mat_bad, d_mat_raw_offsets, d_out_raw);
}

// =============================================================================
// 2. Implicit-MSB 4-Lane Bit-Packing & Unpacking Kernels (F32 & BF16)
//    128 threads = 4 warps (1 warp per lane), 0 B STACK / 0 B LOCAL
// =============================================================================

__global__ __launch_bounds__(128, 2) void k_ntlk_pack_4lane(
    const uint32_t* __restrict__ d_seq_res,
    const uint8_t* __restrict__ d_mat_is_bf16,
    uint8_t* __restrict__ d_mat_meta_base,
    uint32_t* __restrict__ d_mat_staging_u32,
    uint16_t* __restrict__ d_mat_lane_u32s) {
  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;   // lane in 0..3
  const uint32_t wlane = tid & 31u; // thread in warp (128 elems/thread)

  const uint32_t max_w = (d_mat_is_bf16[m] != 0u) ? 16u : 32u;
  const uint32_t* res = d_seq_res + static_cast<size_t>(m) * kMatElems;
  uint8_t* widths = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes + kMatPivots * 2u;

  const uint32_t e_begin = wlane * 128u;
  const uint32_t e_end   = e_begin + 128u;

  uint32_t my_bits = 0u;
  for (uint32_t e = e_begin; e < e_end; ++e) {
    const uint32_t idx = e * 4u + warp;
    const uint32_t v = res[idx];
    uint32_t w = (v == 0u) ? 0u : (32u - static_cast<uint32_t>(__clz(v)));
    if (w > max_w) w = max_w;
    widths[idx] = static_cast<uint8_t>(w);
    if (w > 1u) my_bits += (w - 1u);
  }

  // 5-step warp inclusive scan for exact starting bit offset.
  uint32_t scan = my_bits;
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
    if (wlane >= static_cast<uint32_t>(off)) scan += prev;
  }
  const uint32_t start_bit  = scan - my_bits;
  const uint32_t total_bits = __shfl_sync(0xFFFFFFFFu, scan, 31);
  const uint32_t lane_u32s  = (total_bits + 31u) >> 5;
  if (wlane == 0u) {
    d_mat_lane_u32s[static_cast<size_t>(m) * 4u + warp] = static_cast<uint16_t>(lane_u32s);
  }

  uint32_t* lane_u32 = d_mat_staging_u32
                       + static_cast<size_t>(m) * (4u * kMaxLaneU32sF32)
                       + static_cast<size_t>(warp) * kMaxLaneU32sF32;
  for (uint32_t wi = wlane; wi < lane_u32s; wi += 32u) {
    lane_u32[wi] = 0u;
  }
  __syncwarp();

  if (my_bits > 0u) {
    const uint32_t first_w = start_bit >> 5;
    const uint32_t last_w  = (scan - 1u) >> 5;
    uint32_t word_idx = first_w;
    uint32_t bit_in_w = start_bit & 31u;
    uint64_t acc = 0ull;
    for (uint32_t e = e_begin; e < e_end; ++e) {
      const uint32_t idx = e * 4u + warp;
      const uint32_t w = widths[idx];
      if (w <= 1u) continue;
      const uint32_t pb = w - 1u;  // in [1..31]
      const uint32_t payload = res[idx] & ((1u << pb) - 1u);
      acc |= (static_cast<uint64_t>(payload) << bit_in_w);
      bit_in_w += pb;
      if (bit_in_w >= 32u) {
        const uint32_t out_w = static_cast<uint32_t>(acc & 0xFFFFFFFFull);
        if (word_idx == first_w || word_idx == last_w) {
          atomicOr(&lane_u32[word_idx], out_w);
        } else {
          lane_u32[word_idx] = out_w;
        }
        acc >>= 32;
        bit_in_w -= 32u;
        ++word_idx;
      }
    }
    if (bit_in_w > 0u) {
      const uint32_t out_w = static_cast<uint32_t>(acc & 0xFFFFFFFFull);
      atomicOr(&lane_u32[word_idx], out_w);
    }
  }
}

__global__ __launch_bounds__(128, 2) void k_ntlk_unpack_4lane(
    const uint8_t* __restrict__ d_mat_meta_base,
    const uint16_t* __restrict__ d_mat_lane_u32s,
    const uint8_t* __restrict__ d_mat_blob,
    const uint32_t* __restrict__ d_mat_lane_byte_offs,
    const uint8_t* __restrict__ d_mat_is_bf16,
    uint8_t* __restrict__ d_mat_bad,
    uint32_t* __restrict__ d_seq_res,
    uint32_t* __restrict__ d_err_flag) {
  __shared__ uint8_t  s_seen_r[kMatDim];
  __shared__ uint8_t  s_seen_c[kMatDim];
  __shared__ uint32_t s_bad;

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t wlane = tid & 31u;

  const bool is_bf16 = (d_mat_is_bf16[m] != 0u);
  const uint32_t max_w = is_bf16 ? 16u : 32u;
  const uint32_t max_lu = is_bf16 ? kMaxLaneU32sBf16 : kMaxLaneU32sF32;

  const uint8_t* meta_ptr = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes;
  const uint8_t* piv_r = meta_ptr;
  const uint8_t* piv_c = meta_ptr + kMatPivots;
  const uint8_t* widths = meta_ptr + kMatPivots * 2u;

  s_seen_r[tid] = 0u;
  s_seen_c[tid] = 0u;
  if (tid == 0u) s_bad = 0u;
  __syncthreads();

  // Fail-closed pivot uniqueness & range validation before predict_dec ever reads them.
  if (tid == 0u) {
    for (uint32_t k = 0u; k < kMatPivots; ++k) {
      const uint8_t r = piv_r[k];
      const uint8_t c = piv_c[k];
      if (r >= kMatDim || c >= kMatDim || s_seen_r[r] != 0u || s_seen_c[c] != 0u) {
        s_bad = 1u;
        break;
      }
      s_seen_r[r] = 1u;
      s_seen_c[c] = 1u;
    }
  }
  __syncthreads();
  if (s_bad != 0u) {
    if (tid == 0u) {
      d_mat_bad[m] = 1u;
      atomicOr(d_err_flag, 2u);
    }
    return;
  }

  const uint32_t e_begin = wlane * 128u;
  const uint32_t e_end   = e_begin + 128u;

  uint32_t my_bits = 0u;
  uint32_t local_bad = 0u;
  for (uint32_t e = e_begin; e < e_end; ++e) {
    const uint32_t w = widths[e * 4u + warp];
    if (w > max_w) local_bad = 1u;
    else if (w > 1u) my_bits += (w - 1u);
  }
  if (__any_sync(0xFFFFFFFFu, local_bad != 0u)) {
    if (wlane == 0u) atomicOr(&s_bad, 1u);
  }

  uint32_t scan = my_bits;
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, scan, off);
    if (wlane >= static_cast<uint32_t>(off)) scan += prev;
  }
  const uint32_t start_bit  = scan - my_bits;
  const uint32_t total_bits = __shfl_sync(0xFFFFFFFFu, scan, 31);
  const uint32_t expect_lu  = (total_bits + 31u) >> 5;
  const uint32_t stored_lu  = d_mat_lane_u32s[static_cast<size_t>(m) * 4u + warp];
  const uint8_t* lane_ptr   = d_mat_blob + d_mat_lane_byte_offs[static_cast<size_t>(m) * 4u + warp];

  if (wlane == 0u) {
    if (stored_lu > max_lu || stored_lu != expect_lu) {
      atomicOr(&s_bad, 1u);
    } else {
      const uint32_t rem_bits = total_bits & 31u;
      if (rem_bits != 0u) {
        const uint32_t last_w = read_u32_le_dev(lane_ptr + static_cast<size_t>(stored_lu - 1u) * 4u);
        if ((last_w >> rem_bits) != 0u) {
          atomicOr(&s_bad, 1u);
        }
      }
    }
  }
  __syncthreads();

  if (s_bad != 0u) {
    if (tid == 0u) {
      d_mat_bad[m] = 1u;
      atomicOr(d_err_flag, 2u);
    }
    return;
  }
  if (tid == 0u) d_mat_bad[m] = 0u;

  uint32_t* out_res = d_seq_res + static_cast<size_t>(m) * kMatElems;
  uint32_t bit_pos = start_bit;
  for (uint32_t e = e_begin; e < e_end; ++e) {
    const uint32_t idx = e * 4u + warp;
    const uint32_t w = widths[idx];
    uint32_t val = 0u;
    if (w == 1u) {
      val = 1u;
    } else if (w > 1u) {
      const uint32_t pb = w - 1u;
      const uint32_t wi = bit_pos >> 5;
      const uint32_t bo = bit_pos & 31u;
      uint64_t chunk = static_cast<uint64_t>(read_u32_le_dev(lane_ptr + static_cast<size_t>(wi) * 4u));
      if (bo + pb > 32u) {
        chunk |= (static_cast<uint64_t>(read_u32_le_dev(lane_ptr + static_cast<size_t>(wi + 1u) * 4u)) << 32);
      }
      const uint32_t low = static_cast<uint32_t>((chunk >> bo) & ((1ull << pb) - 1ull));
      val = (1u << pb) | low;
      bit_pos += pb;
    }
    out_res[idx] = val;
  }
}

// =============================================================================
// 3. Span Transform Kernels (Bytes, ByteShuffle2, ByteShuffle4, PageSplit)
//    0 B STACK / LOCAL
// =============================================================================

__global__ __launch_bounds__(256, 1) void k_ntlk_transform_enc(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t byte_len,
    uint8_t kind,
    uint8_t scale_w,
    uint16_t cols,
    uint16_t block_bytes) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  uint64_t dst_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (kind == static_cast<uint8_t>(SpanKind::Bytes)) {
    for (; dst_idx < byte_len; dst_idx += stride) {
      dst[dst_idx] = src[dst_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2) ||
      kind == static_cast<uint8_t>(SpanKind::ByteShuffle4)) {
    const uint64_t w = (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2)) ? 2ull : 4ull;
    const uint64_t n_elems = byte_len / w;
    const uint64_t shuf_end = n_elems * w;
    for (; dst_idx < byte_len; dst_idx += stride) {
      uint64_t src_idx = dst_idx;
      if (dst_idx < shuf_end) {
        const uint64_t plane = dst_idx / n_elems;
        const uint64_t elem  = dst_idx - plane * n_elems;
        src_idx = elem * w + plane;
      }
      dst[dst_idx] = src[src_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::PageSplit)) {
    const uint64_t blk_b = block_bytes;
    const uint64_t c_b   = cols;
    const uint64_t sc_b  = blk_b - c_b;
    const uint64_t n_blk = byte_len / blk_b;
    const uint64_t total_sc  = n_blk * sc_b;
    const uint64_t total_pay = n_blk * c_b;
    const uint64_t rem_off   = total_sc + total_pay;
    const bool shuf_sc = (scale_w == 2u || scale_w == 4u);
    const uint64_t sw = shuf_sc ? static_cast<uint64_t>(scale_w) : 1ull;
    const uint64_t n_sc_elems = total_sc / sw;
    const uint64_t sc_shuf_end = n_sc_elems * sw;

    for (; dst_idx < byte_len; dst_idx += stride) {
      uint64_t src_idx = dst_idx;
      if (dst_idx < total_sc) {
        uint64_t flat_sc = dst_idx;
        if (shuf_sc && dst_idx < sc_shuf_end) {
          const uint64_t plane = dst_idx / n_sc_elems;
          const uint64_t elem  = dst_idx - plane * n_sc_elems;
          flat_sc = elem * sw + plane;
        }
        const uint64_t blk = flat_sc / sc_b;
        const uint64_t off = flat_sc - blk * sc_b;
        src_idx = blk * blk_b + c_b + off;
      } else if (dst_idx < rem_off) {
        const uint64_t flat_pay = dst_idx - total_sc;
        const uint64_t blk = flat_pay / c_b;
        const uint64_t off = flat_pay - blk * c_b;
        src_idx = blk * blk_b + off;
      }
      dst[dst_idx] = src[src_idx];
    }
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_transform_dec(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t byte_len,
    uint8_t kind,
    uint8_t scale_w,
    uint16_t cols,
    uint16_t block_bytes) {
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  uint64_t dst_idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  if (kind == static_cast<uint8_t>(SpanKind::Bytes)) {
    for (; dst_idx < byte_len; dst_idx += stride) {
      dst[dst_idx] = src[dst_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2) ||
      kind == static_cast<uint8_t>(SpanKind::ByteShuffle4)) {
    const uint64_t w = (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2)) ? 2ull : 4ull;
    const uint64_t n_elems = byte_len / w;
    const uint64_t shuf_end = n_elems * w;
    for (; dst_idx < byte_len; dst_idx += stride) {
      uint64_t src_idx = dst_idx;
      if (dst_idx < shuf_end) {
        const uint64_t elem  = dst_idx / w;
        const uint64_t plane = dst_idx - elem * w;
        src_idx = plane * n_elems + elem;
      }
      dst[dst_idx] = src[src_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::PageSplit)) {
    const uint64_t blk_b = block_bytes;
    const uint64_t c_b   = cols;
    const uint64_t sc_b  = blk_b - c_b;
    const uint64_t n_blk = byte_len / blk_b;
    const uint64_t total_sc  = n_blk * sc_b;
    const uint64_t rem_off   = n_blk * blk_b;
    const bool shuf_sc = (scale_w == 2u || scale_w == 4u);
    const uint64_t sw = shuf_sc ? static_cast<uint64_t>(scale_w) : 1ull;
    const uint64_t n_sc_elems = total_sc / sw;
    const uint64_t sc_shuf_end = n_sc_elems * sw;

    for (; dst_idx < byte_len; dst_idx += stride) {
      uint64_t src_idx = dst_idx;
      if (dst_idx < rem_off) {
        const uint64_t blk = dst_idx / blk_b;
        const uint64_t off = dst_idx - blk * blk_b;
        if (off < c_b) {
          src_idx = total_sc + blk * c_b + off;
        } else {
          const uint64_t flat_sc = blk * sc_b + (off - c_b);
          if (shuf_sc && flat_sc < sc_shuf_end) {
            const uint64_t elem  = flat_sc / sw;
            const uint64_t plane = flat_sc - elem * sw;
            src_idx = plane * n_sc_elems + elem;
          } else {
            src_idx = flat_sc;
          }
        }
      }
      dst[dst_idx] = src[src_idx];
    }
  }
}

// =============================================================================
// 4. 32-Way Warp-Interleaved 12-Bit Static rANS Kernels, 0 B STACK / LOCAL
// =============================================================================

__global__ __launch_bounds__(256, 1) void k_ntlk_rans32_enc(
    const uint8_t* __restrict__ d_low,
    uint32_t low_bytes,
    uint8_t* __restrict__ d_chunk_out_slots,
    uint16_t* __restrict__ d_rans_rev_scratch,
    uint32_t* __restrict__ d_chunk_words) {
  __shared__ uint32_t s_hist[256];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_cdf[256];
  __shared__ int32_t  s_deficit[256];
  __shared__ uint32_t s_rcp_m[256];
  __shared__ uint8_t  s_rcp_sh1[256];
  __shared__ uint8_t  s_rcp_sh2[256];
  __shared__ uint8_t  s_active_syms[256];
  __shared__ uint32_t s_states[kRansLanes];
  __shared__ int32_t  s_red_val[8];
  __shared__ uint32_t s_red_idx[8];
  __shared__ uint32_t s_active;
  __shared__ uint32_t s_sum_f;
  __shared__ uint8_t  s_single_sym;
  __shared__ uint32_t s_w_cursor;
  __shared__ uint32_t s_overflow;

  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t c_off = c * kChunkBytes;
  const uint32_t rem = low_bytes - c_off;
  const uint32_t chunk_len = (rem < kChunkBytes) ? rem : kChunkBytes;

  const uint8_t* chunk_in = d_low + c_off;
  uint8_t* chunk_out = d_chunk_out_slots + static_cast<size_t>(c) * kChunkBytes;
  uint16_t* rev_words = d_rans_rev_scratch + static_cast<size_t>(c) * (kChunkBytes / 2u);

  s_hist[tid] = 0u;
  __syncthreads();

  for (uint32_t i = tid; i < chunk_len; i += 256u) {
    atomicAdd(&s_hist[chunk_in[i]], 1u);
  }
  __syncthreads();

  const uint32_t h = s_hist[tid];
  if (h == 0u) {
    s_freq[tid] = 0u;
    s_deficit[tid] = 0;
  } else {
    const uint32_t num = h * kProbScale;
    uint32_t q = num / chunk_len;
    if (q == 0u) q = 1u;
    s_freq[tid] = static_cast<uint16_t>(q);
    s_deficit[tid] = static_cast<int32_t>(num) - static_cast<int32_t>(q * chunk_len);
  }
  __syncthreads();

  if (tid == 0u) {
    uint32_t act = 0u;
    uint32_t sum_f = 0u;
    uint8_t last_sym = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
      if (s_freq[s] > 0u) {
        ++act;
        last_sym = static_cast<uint8_t>(s);
        sum_f += s_freq[s];
      }
    }
    s_active = act;
    s_sum_f = sum_f;
    s_single_sym = last_sym;
  }
  __syncthreads();

  if (s_active == 1u && chunk_len > 2u) {
    if (tid == 0u) {
      chunk_out[0] = 1u;
      chunk_out[1] = s_single_sym;
      d_chunk_words[c] = 2u;
    }
    return;
  }
  if (chunk_len <= kSmallChunkRawMax) {
    for (uint32_t i = tid; i < chunk_len; i += 256u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) {
      d_chunk_words[c] = kChunkRawFlag | chunk_len;
    }
    return;
  }

  while (s_sum_f < kProbScale) {
    const bool ok = (s_freq[tid] > 0u);
    int32_t val = ok ? s_deficit[tid] : (-2147483647 - 1);
    uint32_t idx = ok ? tid : 256u;
    for (int off = 16; off > 0; off >>= 1) {
      const int32_t o_val = __shfl_down_sync(0xFFFFFFFFu, val, off);
      const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, idx, off);
      if (o_idx < 256u && (idx >= 256u || o_val > val || (o_val == val && o_idx < idx))) {
        val = o_val;
        idx = o_idx;
      }
    }
    if ((tid & 31u) == 0u) {
      s_red_val[tid >> 5] = val;
      s_red_idx[tid >> 5] = idx;
    }
    __syncthreads();
    if (tid == 0u) {
      int32_t bval = -2147483647 - 1;
      uint32_t bidx = 256u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wi = s_red_idx[w];
        const int32_t wv = s_red_val[w];
        if (wi < 256u && (bidx >= 256u || wv > bval || (wv == bval && wi < bidx))) {
          bval = wv;
          bidx = wi;
        }
      }
      s_freq[bidx] += 1u;
      s_deficit[bidx] -= static_cast<int32_t>(chunk_len);
      s_sum_f += 1u;
    }
    __syncthreads();
  }

  while (s_sum_f > kProbScale) {
    const bool ok = (s_freq[tid] > 1u);
    int32_t val = ok ? s_deficit[tid] : 2147483647;
    uint32_t idx = ok ? tid : 256u;
    for (int off = 16; off > 0; off >>= 1) {
      const int32_t o_val = __shfl_down_sync(0xFFFFFFFFu, val, off);
      const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, idx, off);
      if (o_idx < 256u && (idx >= 256u || o_val < val || (o_val == val && o_idx < idx))) {
        val = o_val;
        idx = o_idx;
      }
    }
    if ((tid & 31u) == 0u) {
      s_red_val[tid >> 5] = val;
      s_red_idx[tid >> 5] = idx;
    }
    __syncthreads();
    if (tid == 0u) {
      int32_t bval = 2147483647;
      uint32_t bidx = 256u;
      for (uint32_t w = 0u; w < 8u; ++w) {
        const uint32_t wi = s_red_idx[w];
        const int32_t wv = s_red_val[w];
        if (wi < 256u && (bidx >= 256u || wv < bval || (wv == bval && wi < bidx))) {
          bval = wv;
          bidx = wi;
        }
      }
      s_freq[bidx] -= 1u;
      s_deficit[bidx] += static_cast<int32_t>(chunk_len);
      s_sum_f -= 1u;
    }
    __syncthreads();
  }

  if (tid == 0u) {
    uint32_t acc = 0u;
    uint32_t k = 0u;
    for (uint32_t s = 0u; s < 256u; ++s) {
      s_cdf[s] = static_cast<uint16_t>(acc);
      acc += s_freq[s];
      if (s_freq[s] > 0u) {
        s_active_syms[k++] = static_cast<uint8_t>(s);
      }
    }
  }
  {
    const uint32_t f = s_freq[tid];
    if (f <= 1u) {
      s_rcp_m[tid]   = 0u;
      s_rcp_sh1[tid] = 0u;
      s_rcp_sh2[tid] = 0u;
    } else {
      const uint32_t l = 32u - static_cast<uint32_t>(__clz(f - 1u));
      const uint64_t num = (1ull << 32) * ((1ull << l) - static_cast<uint64_t>(f));
      s_rcp_m[tid]   = static_cast<uint32_t>((num / static_cast<uint64_t>(f)) + 1ull);
      s_rcp_sh1[tid] = 1u;
      s_rcp_sh2[tid] = static_cast<uint8_t>(l - 1u);
    }
  }
  __syncthreads();

  const uint32_t active = s_active;
  const uint32_t table_bytes =
      (active <= kSparseMaxActive) ? (2u + active + (active * 3u + 1u) / 2u) : 385u;
  const uint32_t fixed_overhead = table_bytes + kRansLanes * 4u;
  if (fixed_overhead >= chunk_len) {
    for (uint32_t i = tid; i < chunk_len; i += 256u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) d_chunk_words[c] = kChunkRawFlag | chunk_len;
    return;
  }

  const uint32_t max_words = (chunk_len - 1u - fixed_overhead) >> 1;

  if (tid < kRansLanes) {
    uint32_t state = kRansL;
    uint32_t w_cursor = max_words;
    bool overflow = false;
    const uint32_t n_steps = (chunk_len + 31u) >> 5;

    for (uint32_t step_rev = n_steps; step_rev > 0u; --step_rev) {
      const uint32_t pos = (step_rev - 1u) * kRansLanes + tid;
      bool emit = false;
      uint16_t emit_w = 0u;
      uint8_t sym = 0u;
      uint32_t f = 0u;

      if (pos < chunk_len) {
        sym = chunk_in[pos];
        f = s_freq[sym];
        if (state >= (f << 20)) {
          emit = true;
          emit_w = static_cast<uint16_t>(state & 0xFFFFu);
          state >>= 16;
        }
      }
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, emit);
      const uint32_t n_emit = static_cast<uint32_t>(__popc(mask));
      if (n_emit > w_cursor) {
        overflow = true;
        break;
      }
      w_cursor -= n_emit;
      if (emit) {
        const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << tid) - 1u)));
        rev_words[w_cursor + rank] = emit_w;
      }
      if (pos < chunk_len) {
        const uint32_t t = __umulhi(state, s_rcp_m[sym]);
        const uint32_t q = (((state - t) >> s_rcp_sh1[sym]) + t) >> s_rcp_sh2[sym];
        const uint32_t r = state - q * f;
        state = (q << kProbBits) + r + s_cdf[sym];
      }
    }

    s_states[tid] = state;
    if (tid == 0u) {
      s_w_cursor = w_cursor;
      s_overflow = overflow ? 1u : 0u;
    }
  }
  __syncthreads();

  const uint32_t nw = max_words - s_w_cursor;
  const uint32_t total_chunk_bytes = fixed_overhead + nw * 2u;
  if (s_overflow != 0u || total_chunk_bytes >= chunk_len) {
    for (uint32_t i = tid; i < chunk_len; i += 256u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) d_chunk_words[c] = kChunkRawFlag | chunk_len;
    return;
  }

  if (tid == 0u) {
    if (active <= kSparseMaxActive) {
      chunk_out[0] = 2u;
      chunk_out[1] = static_cast<uint8_t>(active);
      for (uint32_t i = 0u; i < active; ++i) {
        chunk_out[2u + i] = s_active_syms[i];
      }
      uint32_t pos = 2u + active;
      uint32_t i = 0u;
      while (i + 1u < active) {
        const uint16_t f0 = s_freq[s_active_syms[i]];
        const uint16_t f1 = s_freq[s_active_syms[i + 1u]];
        chunk_out[pos + 0u] = static_cast<uint8_t>(f0 & 0xFFu);
        chunk_out[pos + 1u] = static_cast<uint8_t>(((f0 >> 8) & 0x0Fu) | ((f1 & 0x0Fu) << 4));
        chunk_out[pos + 2u] = static_cast<uint8_t>((f1 >> 4) & 0xFFu);
        pos += 3u;
        i += 2u;
      }
      if (i < active) {
        const uint16_t fl = s_freq[s_active_syms[i]];
        chunk_out[pos + 0u] = static_cast<uint8_t>(fl & 0xFFu);
        chunk_out[pos + 1u] = static_cast<uint8_t>((fl >> 8) & 0x0Fu);
      }
    } else {
      chunk_out[0] = 3u;
      uint32_t pos = 1u;
      for (uint32_t i = 0u; i < 256u; i += 2u) {
        const uint16_t f0 = s_freq[i];
        const uint16_t f1 = s_freq[i + 1u];
        chunk_out[pos + 0u] = static_cast<uint8_t>(f0 & 0xFFu);
        chunk_out[pos + 1u] = static_cast<uint8_t>(((f0 >> 8) & 0x0Fu) | ((f1 & 0x0Fu) << 4));
        chunk_out[pos + 2u] = static_cast<uint8_t>((f1 >> 4) & 0xFFu);
        pos += 3u;
      }
    }
    d_chunk_words[c] = total_chunk_bytes;
  }
  if (tid < kRansLanes) {
    write_u32_le_dev(chunk_out + table_bytes + tid * 4u, s_states[tid]);
  }
  uint8_t* w_dst = chunk_out + fixed_overhead;
  for (uint32_t i = tid; i < nw; i += 256u) {
    write_u16_le_dev(w_dst + i * 2u, rev_words[s_w_cursor + i]);
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_rans32_dec(
    const uint8_t* __restrict__ d_chunk_blob,
    const uint32_t* __restrict__ d_chunk_offsets,
    const uint32_t* __restrict__ d_chunk_words,
    uint8_t* __restrict__ d_out_low,
    uint32_t low_bytes,
    uint32_t* __restrict__ d_err_flag) {
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_cdf[257];
  __shared__ uint8_t  s_lut[kProbScale];
  __shared__ uint32_t s_table_bytes;
  __shared__ uint32_t s_bad;

  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t c_off = c * kChunkBytes;
  const uint32_t rem = low_bytes - c_off;
  const uint32_t chunk_len = (rem < kChunkBytes) ? rem : kChunkBytes;

  const uint32_t cw = d_chunk_words[c];
  const uint32_t stored_len = cw & 0x7FFFFFFFu;
  const uint8_t* in = d_chunk_blob + d_chunk_offsets[c];
  uint8_t* out = d_out_low + c_off;

  if ((cw & kChunkRawFlag) != 0u) {
    if (stored_len != chunk_len) {
      if (tid == 0u) atomicOr(d_err_flag, 1u);
      return;
    }
    for (uint32_t i = tid; i < chunk_len; i += 256u) {
      out[i] = in[i];
    }
    return;
  }

  if (stored_len < 2u) {
    if (tid == 0u) atomicOr(d_err_flag, 1u);
    return;
  }

  if (in[0] == 1u) {
    if (stored_len != 2u) {
      if (tid == 0u) atomicOr(d_err_flag, 1u);
      return;
    }
    const uint8_t sym = in[1];
    for (uint32_t i = tid; i < chunk_len; i += 256u) {
      out[i] = sym;
    }
    return;
  }

  s_freq[tid] = 0u;
  if (tid == 0u) s_bad = 0u;
  __syncthreads();

  if (tid == 0u) {
    const uint8_t mode = in[0];
    if (mode == 2u) {
      const uint32_t active = in[1];
      const uint32_t packed_f = (active * 3u + 1u) / 2u;
      const uint32_t tb = 2u + active + packed_f;
      if (active < 2u || active > kSparseMaxActive || stored_len < tb) {
        s_bad = 1u;
      } else {
        for (uint32_t i = 1u; i < active; ++i) {
          if (in[2u + i] <= in[2u + i - 1u]) {
            s_bad = 1u;
            break;
          }
        }
        if (s_bad == 0u) {
          const uint8_t* fptr = in + 2u + active;
          uint32_t pos = 0u;
          uint32_t i = 0u;
          while (i + 1u < active) {
            const uint8_t b0 = fptr[pos + 0u];
            const uint8_t b1 = fptr[pos + 1u];
            const uint8_t b2 = fptr[pos + 2u];
            const uint16_t f0 = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
            const uint16_t f1 = static_cast<uint16_t>((b1 >> 4) | (static_cast<uint16_t>(b2) << 4));
            if (f0 == 0u || f1 == 0u) {
              s_bad = 1u;
              break;
            }
            s_freq[in[2u + i]]      = f0;
            s_freq[in[2u + i + 1u]] = f1;
            pos += 3u;
            i += 2u;
          }
          if (s_bad == 0u && i < active) {
            const uint8_t b0 = fptr[pos + 0u];
            const uint8_t b1 = fptr[pos + 1u];
            if ((b1 & 0xF0u) != 0u) {
              s_bad = 1u;
            } else {
              const uint16_t fl = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
              if (fl == 0u) s_bad = 1u;
              else s_freq[in[2u + i]] = fl;
            }
          }
        }
        s_table_bytes = tb;
      }
    } else if (mode == 3u) {
      constexpr uint32_t kDense = 385u;
      if (stored_len < kDense) {
        s_bad = 1u;
      } else {
        uint32_t pos = 1u;
        for (uint32_t i = 0u; i < 256u; i += 2u) {
          const uint8_t b0 = in[pos + 0u];
          const uint8_t b1 = in[pos + 1u];
          const uint8_t b2 = in[pos + 2u];
          s_freq[i]      = static_cast<uint16_t>(b0 | ((b1 & 0x0Fu) << 8));
          s_freq[i + 1u] = static_cast<uint16_t>((b1 >> 4) | (static_cast<uint16_t>(b2) << 4));
          pos += 3u;
        }
        s_table_bytes = kDense;
      }
    } else {
      s_bad = 1u;
    }

    if (s_bad == 0u) {
      uint32_t sum = 0u;
      for (uint32_t s = 0u; s < 256u; ++s) {
        s_cdf[s] = static_cast<uint16_t>(sum);
        sum += s_freq[s];
      }
      s_cdf[256] = static_cast<uint16_t>(sum);
      const uint32_t min_bytes = s_table_bytes + kRansLanes * 4u;
      if (sum != kProbScale || stored_len < min_bytes || ((stored_len - min_bytes) & 1u) != 0u) {
        s_bad = 1u;
      }
    }
  }
  __syncthreads();

  if (s_bad != 0u) {
    if (tid == 0u) atomicOr(d_err_flag, 1u);
    return;
  }

  for (uint32_t j = 0u; j < 16u; ++j) {
    const uint32_t slot = tid * 16u + j;
    uint32_t lo = 0u;
    uint32_t hi = 256u;
    while (lo + 1u < hi) {
      const uint32_t mid = (lo + hi) >> 1;
      if (s_cdf[mid] <= slot) lo = mid;
      else hi = mid;
    }
    s_lut[slot] = static_cast<uint8_t>(lo);
  }
  __syncthreads();

  if (tid < kRansLanes) {
    const uint32_t tb = s_table_bytes;
    const uint32_t nw = (stored_len - (tb + kRansLanes * 4u)) >> 1;
    const uint8_t* w_src = in + tb + kRansLanes * 4u;

    uint32_t state = read_u32_le_dev(in + tb + tid * 4u);
    bool lane_bad = (state < kRansL);
    if (__any_sync(0xFFFFFFFFu, lane_bad)) {
      if (tid == 0u) atomicOr(d_err_flag, 1u);
      return;
    }

    uint32_t wpos = 0u;
    const uint32_t n_steps = (chunk_len + 31u) >> 5;
    for (uint32_t step = 0u; step < n_steps; ++step) {
      const uint32_t pos = step * kRansLanes + tid;
      bool need = false;
      if (pos < chunk_len) {
        const uint32_t slot = state & (kProbScale - 1u);
        const uint8_t sym = s_lut[slot];
        out[pos] = sym;
        state = static_cast<uint32_t>(s_freq[sym]) * (state >> kProbBits) +
                slot - static_cast<uint32_t>(s_cdf[sym]);
        need = (state < kRansL);
      }
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, need);
      const uint32_t n_need = static_cast<uint32_t>(__popc(mask));
      if (wpos + n_need > nw) {
        if (tid == 0u) atomicOr(d_err_flag, 1u);
        return;
      }
      if (need) {
        const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << tid) - 1u)));
        const uint16_t w = read_u16_le_dev(w_src + static_cast<size_t>(wpos + rank) * 2u);
        state = (state << 16) | static_cast<uint32_t>(w);
      }
      wpos += n_need;
    }

    const bool bad_end = (state != kRansL) || (wpos != nw);
    if (__any_sync(0xFFFFFFFFu, bad_end)) {
      if (tid == 0u) atomicOr(d_err_flag, 1u);
    }
  }
}

// =============================================================================
// 5. Compact Copy Kernels (Fixed-Stride Slots -> Packed Wire Payload)
// =============================================================================

__global__ __launch_bounds__(256, 1) void k_ntlk_compact_chunks(
    const uint8_t* __restrict__ d_chunk_slots,
    const uint32_t* __restrict__ d_chunk_words,
    const uint32_t* __restrict__ d_chunk_offsets,
    uint8_t* __restrict__ d_out_blob) {
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t len = d_chunk_words[c] & 0x7FFFFFFFu;
  const uint8_t* src = d_chunk_slots + static_cast<size_t>(c) * kChunkBytes;
  uint8_t* dst = d_out_blob + d_chunk_offsets[c];
  for (uint32_t i = tid; i < len; i += 256u) {
    dst[i] = src[i];
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_compact_mat_lanes(
    const uint32_t* __restrict__ d_mat_staging_u32,
    const uint16_t* __restrict__ d_mat_lane_u32s,
    const uint32_t* __restrict__ d_mat_lane_byte_offs,
    uint8_t* __restrict__ d_out_blob) {
  const uint32_t idx = blockIdx.x;  // m * 4 + lane
  const uint32_t m = idx >> 2;
  const uint32_t l = idx & 3u;
  const uint32_t tid = threadIdx.x;
  const uint32_t n_u32 = d_mat_lane_u32s[idx];
  const uint32_t* src = d_mat_staging_u32
                        + static_cast<size_t>(m) * (4u * kMaxLaneU32sF32)
                        + static_cast<size_t>(l) * kMaxLaneU32sF32;
  uint8_t* dst = d_out_blob + d_mat_lane_byte_offs[idx];
  for (uint32_t wi = tid; wi < n_u32; wi += 256u) {
    write_u32_le_dev(dst + static_cast<size_t>(wi) * 4u, src[wi]);
  }
}

// =============================================================================
// 6. IEEE 802.3 CRC32 Chunk + GF(2) Combine Kernels, 0 B STACK / LOCAL
// =============================================================================

__device__ __forceinline__ uint32_t gf2_matrix_times_smem(const uint32_t* mat, uint32_t vec) {
  uint32_t sum = 0u;
  uint32_t idx = 0u;
  while (vec != 0u) {
    if (vec & 1u) sum ^= mat[idx];
    vec >>= 1;
    ++idx;
  }
  return sum;
}

__device__ __forceinline__ void gf2_matrix_square_smem(uint32_t* sq, const uint32_t* mat) {
  for (uint32_t n = 0u; n < 32u; ++n) {
    sq[n] = gf2_matrix_times_smem(mat, mat[n]);
  }
}

__device__ __forceinline__ void gf2_build_len_matrix_smem(uint64_t len,
                                                          uint32_t* s_out,
                                                          uint32_t* s_odd,
                                                          uint32_t* s_even) {
  for (uint32_t n = 0u; n < 32u; ++n) {
    s_out[n] = 1u << n;
  }
  if (len == 0u) return;

  s_odd[0] = 0xEDB88320u;
  for (uint32_t n = 1u; n < 32u; ++n) {
    s_odd[n] = 1u << (n - 1u);
  }
  gf2_matrix_square_smem(s_even, s_odd);
  gf2_matrix_square_smem(s_odd, s_even);

  uint64_t rem = len;
  while (rem != 0u) {
    gf2_matrix_square_smem(s_even, s_odd);
    if (rem & 1u) {
      for (uint32_t n = 0u; n < 32u; ++n) {
        s_out[n] = gf2_matrix_times_smem(s_even, s_out[n]);
      }
    }
    rem >>= 1;
    if (rem == 0u) break;
    gf2_matrix_square_smem(s_odd, s_even);
    if (rem & 1u) {
      for (uint32_t n = 0u; n < 32u; ++n) {
        s_out[n] = gf2_matrix_times_smem(s_odd, s_out[n]);
      }
    }
    rem >>= 1;
  }
}

__device__ __forceinline__ uint32_t gf2_crc32_combine_smem(uint32_t crc1, uint32_t crc2,
                                                           uint64_t len2,
                                                           uint32_t* s_odd,
                                                           uint32_t* s_even) {
  if (len2 == 0u) return crc1;
  s_odd[0] = 0xEDB88320u;
  for (uint32_t n = 1u; n < 32u; ++n) {
    s_odd[n] = 1u << (n - 1u);
  }
  gf2_matrix_square_smem(s_even, s_odd);
  gf2_matrix_square_smem(s_odd, s_even);

  uint64_t rem = len2;
  while (rem != 0u) {
    gf2_matrix_square_smem(s_even, s_odd);
    if (rem & 1u) crc1 = gf2_matrix_times_smem(s_even, crc1);
    rem >>= 1;
    if (rem == 0u) break;
    gf2_matrix_square_smem(s_odd, s_even);
    if (rem & 1u) crc1 = gf2_matrix_times_smem(s_odd, crc1);
    rem >>= 1;
  }
  return crc1 ^ crc2;
}

__global__ __launch_bounds__(256, 1) void k_ntlk_crc32_chunk(
    const uint8_t* __restrict__ d_data,
    uint64_t total_len,
    uint32_t* __restrict__ d_block_crcs) {
  __shared__ uint32_t s_tbl[256];
  __shared__ uint32_t s_crc[256];
  __shared__ uint32_t s_len[256];
  __shared__ uint32_t s_mat[32];
  __shared__ uint32_t s_odd[32];
  __shared__ uint32_t s_even[32];

  const uint32_t tid = threadIdx.x;

  uint32_t c_val = tid;
  for (int bit = 0; bit < 8; ++bit) {
    uint32_t mask = 0u - (c_val & 1u);
    asm("" : "+r"(mask));
    c_val = (c_val >> 1) ^ (0xEDB88320u & mask);
  }
  s_tbl[tid] = c_val;
  __syncthreads();

  const uint64_t blk_start = static_cast<uint64_t>(blockIdx.x) * kChunkBytes;
  if (blk_start >= total_len) {
    if (tid == 0u) d_block_crcs[blockIdx.x] = 0u;
    return;
  }
  const uint64_t rem = total_len - blk_start;
  const uint32_t blk_len = (rem < kChunkBytes) ? static_cast<uint32_t>(rem) : kChunkBytes;

  if (blk_len == kChunkBytes) {
    const uint8_t* p = d_data + blk_start + static_cast<uint64_t>(tid) * 256u;
    uint32_t crc = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < 256u; ++i) {
      crc = s_tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
    }
    s_crc[tid] = crc ^ 0xFFFFFFFFu;
    if (tid == 0u) {
      gf2_build_len_matrix_smem(256u, s_mat, s_odd, s_even);
    }
    __syncthreads();

    for (uint32_t stride = 1u; stride < 256u; stride <<= 1) {
      if ((tid & ((stride << 1) - 1u)) == 0u) {
        s_crc[tid] = gf2_matrix_times_smem(s_mat, s_crc[tid]) ^ s_crc[tid + stride];
      }
      __syncthreads();
      if (stride < 128u) {
        if (tid < 32u) {
          s_odd[tid] = gf2_matrix_times_smem(s_mat, s_mat[tid]);
        }
        __syncthreads();
        if (tid < 32u) {
          s_mat[tid] = s_odd[tid];
        }
        __syncthreads();
      }
    }
    if (tid == 0u) d_block_crcs[blockIdx.x] = s_crc[0];
    return;
  }

  const uint32_t t_start = (blk_len * tid) >> 8;
  const uint32_t t_end   = (blk_len * (tid + 1u)) >> 8;
  const uint32_t t_len   = t_end - t_start;
  uint32_t crc = 0xFFFFFFFFu;
  const uint8_t* p = d_data + blk_start + t_start;
  for (uint32_t i = 0u; i < t_len; ++i) {
    crc = s_tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  }
  s_crc[tid] = (t_len > 0u) ? (crc ^ 0xFFFFFFFFu) : 0u;
  s_len[tid] = t_len;
  __syncthreads();

  if (tid == 0u) {
    uint32_t acc = s_crc[0];
    for (uint32_t i = 1u; i < 256u; ++i) {
      if (s_len[i] > 0u) {
        acc = gf2_crc32_combine_smem(acc, s_crc[i], s_len[i], s_odd, s_even);
      }
    }
    d_block_crcs[blockIdx.x] = acc;
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_crc32_combine(
    const uint32_t* __restrict__ d_block_crcs,
    uint32_t num_blocks,
    uint64_t total_len,
    uint32_t* __restrict__ d_out_crc) {
  __shared__ uint32_t s_mat_64k[32];
  __shared__ uint32_t s_odd[32];
  __shared__ uint32_t s_even[32];

  if (threadIdx.x != 0u) return;
  if (total_len == 0u || num_blocks == 0u) {
    d_out_crc[0] = 0u;
    return;
  }
  if (num_blocks == 1u) {
    d_out_crc[0] = d_block_crcs[0];
    return;
  }

  gf2_build_len_matrix_smem(kChunkBytes, s_mat_64k, s_odd, s_even);
  uint32_t acc = d_block_crcs[0];
  for (uint32_t b = 1u; b + 1u < num_blocks; ++b) {
    acc = gf2_matrix_times_smem(s_mat_64k, acc) ^ d_block_crcs[b];
  }
  const uint64_t last_len = total_len - static_cast<uint64_t>(num_blocks - 1u) * kChunkBytes;
  if (last_len == kChunkBytes) {
    acc = gf2_matrix_times_smem(s_mat_64k, acc) ^ d_block_crcs[num_blocks - 1u];
  } else {
    acc = gf2_crc32_combine_smem(acc, d_block_crcs[num_blocks - 1u], last_len, s_odd, s_even);
  }
  d_out_crc[0] = acc;
}

// =============================================================================
// Bounded Lazy GPU Workspace Pimpl Implementation
// =============================================================================

static constexpr size_t kMaxGpuPayloadBytes = 64ULL << 20;  // 64 MiB single-call GPU cap

struct DevBuf {
  void*  ptr = nullptr;
  size_t cap = 0u;

  void release() {
    if (ptr != nullptr) {
      (void)cudaFree(ptr);
      ptr = nullptr;
      cap = 0u;
    }
  }

  bool ensure(size_t need) {
    if (need == 0u) return true;
    if (cap >= need && ptr != nullptr) return true;
    release();
    const size_t alloc_sz = (need + 4095u) & ~static_cast<size_t>(4095u);
    if (cudaMalloc(&ptr, alloc_sz) != cudaSuccess) {
      (void)cudaGetLastError();
      ptr = nullptr;
      cap = 0u;
      return false;
    }
    cap = alloc_sz;
    return true;
  }
};

struct GpuImpl {
  neutr_green_ctx::CodecGreenCtx green_ctx;
  cudaEvent_t evt_in  = nullptr;
  cudaEvent_t evt_out = nullptr;
  bool smem_attr_set  = false;
  int32_t dev_id      = 0;

  DevBuf d_raw_stage;
  DevBuf d_low_buf;
  DevBuf d_chunk_slots;
  DevBuf d_rans_scratch;
  DevBuf d_chunk_words;
  DevBuf d_chunk_offs;
  DevBuf d_comp_buf;
  DevBuf d_mat_raw_offs;
  DevBuf d_mat_is_bf16;
  DevBuf d_mat_bad;
  DevBuf d_mat_seq_res;
  DevBuf d_mat_staging_u32;
  DevBuf d_mat_lane_u32s;
  DevBuf d_mat_lane_byte_offs;
  DevBuf d_crc_blocks;
  DevBuf d_crc_out;
  DevBuf d_err_flag;

  bool init(int32_t device_id, int32_t req_codec_sms, bool enable_green_ctx) {
    destroy();
    dev_id = device_id;
    if (cudaSetDevice(dev_id) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (!green_ctx.init_codec_partition(dev_id, req_codec_sms, enable_green_ctx, false)) {
      return false;
    }
    if (cudaEventCreateWithFlags(&evt_in, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&evt_out, cudaEventDisableTiming) != cudaSuccess) {
      (void)cudaGetLastError();
      destroy();
      return false;
    }
    if (!configure_smem_attrs()) {
      destroy();
      return false;
    }
    return true;
  }

  bool configure_smem_attrs() {
    if (smem_attr_set) return true;
    const cudaError_t e1 = cudaFuncSetAttribute(
        k_ntlk_predict_f32_128_enc, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    const cudaError_t e2 = cudaFuncSetAttribute(
        k_ntlk_predict_f32_128_dec, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    const cudaError_t e3 = cudaFuncSetAttribute(
        k_ntlk_predict_bf16_128_enc, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    const cudaError_t e4 = cudaFuncSetAttribute(
        k_ntlk_predict_bf16_128_dec, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || e4 != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    smem_attr_set = true;
    return true;
  }

  void release_scratch() {
    d_raw_stage.release();
    d_low_buf.release();
    d_chunk_slots.release();
    d_rans_scratch.release();
    d_chunk_words.release();
    d_chunk_offs.release();
    d_comp_buf.release();
    d_mat_raw_offs.release();
    d_mat_is_bf16.release();
    d_mat_bad.release();
    d_mat_seq_res.release();
    d_mat_staging_u32.release();
    d_mat_lane_u32s.release();
    d_mat_lane_byte_offs.release();
    d_crc_blocks.release();
    d_crc_out.release();
    d_err_flag.release();
  }

  void destroy() {
    if (green_ctx.codec_stream != nullptr) {
      (void)cudaSetDevice(dev_id);
      (void)cudaStreamSynchronize(green_ctx.codec_stream);
    }
    release_scratch();
    if (evt_out != nullptr) { (void)cudaEventDestroy(evt_out); evt_out = nullptr; }
    if (evt_in  != nullptr) { (void)cudaEventDestroy(evt_in);  evt_in  = nullptr; }
    green_ctx.destroy();
    smem_attr_set = false;
  }

  ~GpuImpl() { destroy(); }

  bool compute_crc32_gpu(const uint8_t* d_ptr, uint64_t len, uint32_t& out_crc) {
    if (len == 0u) {
      out_crc = 0u;
      return true;
    }
    const uint32_t n_blocks = static_cast<uint32_t>((len + kChunkBytes - 1u) / kChunkBytes);
    if (!d_crc_blocks.ensure(static_cast<size_t>(n_blocks) * sizeof(uint32_t)) ||
        !d_crc_out.ensure(sizeof(uint32_t))) {
      return false;
    }
    cudaStream_t s = green_ctx.codec_stream;
    k_ntlk_crc32_chunk<<<n_blocks, 256, 0, s>>>(
        d_ptr, len, static_cast<uint32_t*>(d_crc_blocks.ptr));
    k_ntlk_crc32_combine<<<1, 256, 0, s>>>(
        static_cast<const uint32_t*>(d_crc_blocks.ptr),
        n_blocks, len, static_cast<uint32_t*>(d_crc_out.ptr));
    if (cudaMemcpyAsync(&out_crc, d_crc_out.ptr, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  }

  int32_t encode_device_ptr(const uint8_t* d_raw, size_t raw_bytes,
                            const NeutrSpanDesc* descs, uint32_t ndescs,
                            uint8_t* out_host_buf, size_t out_cap,
                            size_t* out_written, bool* out_was_literal) {
    if (out_was_literal) *out_was_literal = false;
    if (out_written) *out_written = 0u;
    if (!out_host_buf || (raw_bytes > 0u && !d_raw)) return kErrInvalidArg;
    if (raw_bytes > kMaxGpuPayloadBytes) return kErrGpuRuntime;

    cudaStream_t s = green_ctx.codec_stream;
    auto fail_gpu_sync = [&]() -> int32_t {
      (void)cudaStreamSynchronize(s);
      (void)cudaGetLastError();
      return kErrGpuRuntime;
    };
    if (raw_bytes == 0u) {
      if (ndescs != 0u) return kErrBadDescs;
      if (out_was_literal) *out_was_literal = true;
      return detail::emit_literal_packet(nullptr, 0u, 0u, out_host_buf, out_cap, out_written);
    }

    NeutrSpanDesc default_desc{};
    if (!descs || ndescs == 0u) {
      default_desc.byte_offset = 0u;
      default_desc.byte_len    = static_cast<uint64_t>(raw_bytes);
      default_desc.kind        = static_cast<uint8_t>(SpanKind::Bytes);
      descs  = &default_desc;
      ndescs = 1u;
    }

    detail::ValidatedLayout layout{};
    const int32_t vrc = detail::validate_descs(
        descs, ndescs, static_cast<uint64_t>(raw_bytes), layout);
    if (vrc != kOk) return vrc;
    if (layout.total_low_bytes > kMaxGpuPayloadBytes) return kErrGpuRuntime;

    uint32_t orig_crc = 0u;
    if (!compute_crc32_gpu(d_raw, static_cast<uint64_t>(raw_bytes), orig_crc)) {
      return kErrGpuRuntime;
    }

    const uint32_t low_bytes = static_cast<uint32_t>(layout.total_low_bytes);
    const uint32_t num_chunks =
        (low_bytes == 0u)
            ? 0u
            : static_cast<uint32_t>((static_cast<uint64_t>(low_bytes) + kChunkBytes - 1u) / kChunkBytes);
    const uint32_t num_mats = layout.num_mats;

    if (low_bytes > 0u) {
      if (!d_low_buf.ensure(low_bytes) ||
          !d_chunk_slots.ensure(static_cast<size_t>(num_chunks) * kChunkBytes) ||
          !d_rans_scratch.ensure(static_cast<size_t>(num_chunks) * (kChunkBytes / 2u) * sizeof(uint16_t)) ||
          !d_chunk_words.ensure(static_cast<size_t>(num_chunks) * sizeof(uint32_t))) {
        return kErrGpuRuntime;
      }
    }

    // 1. Transform non-matrix spans into d_low_buf[0 .. non_mat_low_bytes).
    uint64_t low_off = 0u;
    for (uint32_t i = 0u; i < ndescs; ++i) {
      const SpanKind k = static_cast<SpanKind>(descs[i].kind);
      if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) continue;
      if (descs[i].byte_len > 0u) {
        const uint32_t blocks = static_cast<uint32_t>(
            std::min<uint64_t>((descs[i].byte_len + 255u) / 256u, 4096ull));
        k_ntlk_transform_enc<<<blocks, 256, 0, s>>>(
            d_raw + descs[i].byte_offset,
            static_cast<uint8_t*>(d_low_buf.ptr) + low_off,
            descs[i].byte_len,
            descs[i].kind, descs[i].scale_w, descs[i].cols, descs[i].block_bytes);
        low_off += descs[i].byte_len;
      }
    }

    // 2. Encode 128x128 FP32 / BF16 matrices: write [piv_r, piv_c, widths] into
    //    d_low_buf[non_mat_low_bytes..] and pack 4 lanes into d_mat_staging_u32.
    std::vector<uint16_t> h_mat_lane_u32s(static_cast<size_t>(num_mats) * 4u, 0u);
    std::vector<uint32_t> h_mat_lane_byte_offs(static_cast<size_t>(num_mats) * 4u, 0u);
    size_t mat_blob_bytes = 0u;

    if (num_mats > 0u) {
      std::vector<uint64_t> h_mat_raw_offs;
      std::vector<uint8_t>  h_mat_is_bf16;
      h_mat_raw_offs.reserve(num_mats);
      h_mat_is_bf16.reserve(num_mats);
      for (uint32_t i = 0u; i < ndescs; ++i) {
        const SpanKind k = static_cast<SpanKind>(descs[i].kind);
        if (k == SpanKind::MatrixF32_128) {
          const uint32_t cnt = static_cast<uint32_t>(descs[i].byte_len / kMatF32RawBytes);
          for (uint32_t j = 0u; j < cnt; ++j) {
            h_mat_raw_offs.push_back(descs[i].byte_offset + static_cast<uint64_t>(j) * kMatF32RawBytes);
            h_mat_is_bf16.push_back(0u);
          }
        } else if (k == SpanKind::MatrixBF16_128) {
          const uint32_t cnt = static_cast<uint32_t>(descs[i].byte_len / kMatBf16RawBytes);
          for (uint32_t j = 0u; j < cnt; ++j) {
            h_mat_raw_offs.push_back(descs[i].byte_offset + static_cast<uint64_t>(j) * kMatBf16RawBytes);
            h_mat_is_bf16.push_back(1u);
          }
        }
      }

      if (!d_mat_raw_offs.ensure(static_cast<size_t>(num_mats) * sizeof(uint64_t)) ||
          !d_mat_is_bf16.ensure(num_mats) ||
          !d_mat_seq_res.ensure(static_cast<size_t>(num_mats) * kMatElems * sizeof(uint32_t)) ||
          !d_mat_staging_u32.ensure(static_cast<size_t>(num_mats) * 4u * kMaxLaneU32sF32 * sizeof(uint32_t)) ||
          !d_mat_lane_u32s.ensure(static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t))) {
        return fail_gpu_sync();
      }

      if (cudaMemcpyAsync(d_mat_raw_offs.ptr, h_mat_raw_offs.data(),
                          static_cast<size_t>(num_mats) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_is_bf16.ptr, h_mat_is_bf16.data(),
                          num_mats, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      uint8_t* d_mat_meta_base = static_cast<uint8_t*>(d_low_buf.ptr) + layout.non_mat_low_bytes;
      uint32_t m_cursor = 0u;
      while (m_cursor < num_mats) {
        const uint8_t bf = h_mat_is_bf16[m_cursor];
        uint32_t run_end = m_cursor + 1u;
        while (run_end < num_mats && h_mat_is_bf16[run_end] == bf) ++run_end;
        const uint32_t run_cnt = run_end - m_cursor;
        const uint64_t* run_offs = static_cast<const uint64_t*>(d_mat_raw_offs.ptr) + m_cursor;
        uint8_t* run_meta = d_mat_meta_base + static_cast<size_t>(m_cursor) * kMatMetaLowBytes;
        uint32_t* run_res = static_cast<uint32_t*>(d_mat_seq_res.ptr) + static_cast<size_t>(m_cursor) * kMatElems;
        if (bf != 0u) {
          k_ntlk_predict_bf16_128_enc<<<run_cnt, 256, 65536, s>>>(d_raw, run_offs, run_meta, run_res);
        } else {
          k_ntlk_predict_f32_128_enc<<<run_cnt, 256, 65536, s>>>(d_raw, run_offs, run_meta, run_res);
        }
        m_cursor = run_end;
      }

      k_ntlk_pack_4lane<<<num_mats, 128, 0, s>>>(
          static_cast<const uint32_t*>(d_mat_seq_res.ptr),
          static_cast<const uint8_t*>(d_mat_is_bf16.ptr),
          d_mat_meta_base,
          static_cast<uint32_t*>(d_mat_staging_u32.ptr),
          static_cast<uint16_t*>(d_mat_lane_u32s.ptr));
    }

    // 3. rANS32 encode the unified d_low_buf (non-matrix spans + matrix pivots/widths).
    std::vector<uint32_t> h_chunk_words(num_chunks, 0u);
    std::vector<uint32_t> h_chunk_offs(num_chunks, 0u);
    size_t chunk_blob_bytes = 0u;

    if (num_chunks > 0u) {
      k_ntlk_rans32_enc<<<num_chunks, 256, 0, s>>>(
          static_cast<const uint8_t*>(d_low_buf.ptr),
          low_bytes,
          static_cast<uint8_t*>(d_chunk_slots.ptr),
          static_cast<uint16_t*>(d_rans_scratch.ptr),
          static_cast<uint32_t*>(d_chunk_words.ptr));
      if (cudaMemcpyAsync(h_chunk_words.data(), d_chunk_words.ptr,
                          static_cast<size_t>(num_chunks) * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (num_mats > 0u) {
      if (cudaMemcpyAsync(h_mat_lane_u32s.data(), d_mat_lane_u32s.ptr,
                          static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
      h_chunk_offs[c] = static_cast<uint32_t>(chunk_blob_bytes);
      chunk_blob_bytes += static_cast<size_t>(h_chunk_words[c] & 0x7FFFFFFFu);
    }
    for (size_t i = 0u; i < h_mat_lane_u32s.size(); ++i) {
      h_mat_lane_byte_offs[i] = static_cast<uint32_t>(mat_blob_bytes);
      mat_blob_bytes += static_cast<size_t>(h_mat_lane_u32s[i]) * 4u;
    }

    // 4. Check literal fallback condition (identical to host codec).
    const size_t desc_bytes = static_cast<size_t>(ndescs) * sizeof(NeutrSpanDesc);
    const size_t cw_bytes   = static_cast<size_t>(num_chunks) * sizeof(uint32_t);
    const size_t ml_bytes   = static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t);
    const size_t stored_bytes = desc_bytes + cw_bytes + chunk_blob_bytes + ml_bytes + mat_blob_bytes;

    if (stored_bytes >= raw_bytes) {
      const size_t total = sizeof(NeutrLosslessHeader) + raw_bytes;
      if (out_cap < total) return kErrBufSmall;
      NeutrLosslessHeader hdr{};
      std::memcpy(hdr.magic, kMagic, 4u);
      hdr.version              = kVersion;
      hdr.flags                = kFlagLiteral;
      hdr.orig_bytes           = static_cast<uint64_t>(raw_bytes);
      hdr.stored_bytes         = static_cast<uint64_t>(raw_bytes);
      hdr.orig_crc32           = orig_crc;
      hdr.stored_crc32         = orig_crc;
      hdr.num_chunks           = 0u;
      hdr.num_mats             = 0u;
      hdr.low_bytes            = 0u;
      hdr.transform_desc_count = 0u;
      detail::serialize_header(out_host_buf, hdr);
      if (cudaMemcpyAsync(out_host_buf + sizeof(NeutrLosslessHeader), d_raw, raw_bytes,
                          cudaMemcpyDeviceToHost, s) != cudaSuccess ||
          cudaStreamSynchronize(s) != cudaSuccess) {
        (void)cudaGetLastError();
        return kErrGpuRuntime;
      }
      if (out_was_literal) *out_was_literal = true;
      if (out_written) *out_written = total;
      return kOk;
    }

    const size_t total_packet = sizeof(NeutrLosslessHeader) + stored_bytes;
    if (out_cap < total_packet) return kErrBufSmall;

    // 5. Compact chunks + matrix 4-lane payloads on GPU, copy ONLY compressed bytes D2H.
    const size_t compact_blob_bytes = chunk_blob_bytes + mat_blob_bytes;
    if (compact_blob_bytes > 0u && !d_comp_buf.ensure(compact_blob_bytes)) {
      return kErrGpuRuntime;
    }
    if (num_chunks > 0u && chunk_blob_bytes > 0u) {
      if (!d_chunk_offs.ensure(static_cast<size_t>(num_chunks) * sizeof(uint32_t)) ||
          cudaMemcpyAsync(d_chunk_offs.ptr, h_chunk_offs.data(),
                          static_cast<size_t>(num_chunks) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      k_ntlk_compact_chunks<<<num_chunks, 256, 0, s>>>(
          static_cast<const uint8_t*>(d_chunk_slots.ptr),
          static_cast<const uint32_t*>(d_chunk_words.ptr),
          static_cast<const uint32_t*>(d_chunk_offs.ptr),
          static_cast<uint8_t*>(d_comp_buf.ptr));
    }
    if (num_mats > 0u && mat_blob_bytes > 0u) {
      if (!d_mat_lane_byte_offs.ensure(static_cast<size_t>(num_mats) * 4u * sizeof(uint32_t)) ||
          cudaMemcpyAsync(d_mat_lane_byte_offs.ptr, h_mat_lane_byte_offs.data(),
                          static_cast<size_t>(num_mats) * 4u * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      k_ntlk_compact_mat_lanes<<<num_mats * 4u, 256, 0, s>>>(
          static_cast<const uint32_t*>(d_mat_staging_u32.ptr),
          static_cast<const uint16_t*>(d_mat_lane_u32s.ptr),
          static_cast<const uint32_t*>(d_mat_lane_byte_offs.ptr),
          static_cast<uint8_t*>(d_comp_buf.ptr) + chunk_blob_bytes);
    }

    uint8_t* payload = out_host_buf + sizeof(NeutrLosslessHeader);
    size_t off = 0u;
    for (uint32_t i = 0u; i < ndescs; ++i) {
      detail::serialize_desc(payload + off, descs[i]);
      off += sizeof(NeutrSpanDesc);
    }
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      detail::write_u32_le(payload + off, h_chunk_words[c]);
      off += 4u;
    }
    const size_t chunk_host_off = off;
    off += chunk_blob_bytes;
    for (size_t i = 0u; i < h_mat_lane_u32s.size(); ++i) {
      detail::write_u16_le(payload + off, h_mat_lane_u32s[i]);
      off += 2u;
    }
    const size_t mat_host_off = off;

    if (chunk_blob_bytes > 0u) {
      if (cudaMemcpyAsync(payload + chunk_host_off, d_comp_buf.ptr, chunk_blob_bytes,
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (mat_blob_bytes > 0u) {
      if (cudaMemcpyAsync(payload + mat_host_off,
                          static_cast<const uint8_t*>(d_comp_buf.ptr) + chunk_blob_bytes,
                          mat_blob_bytes, cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    const uint32_t stored_crc = crc32_ieee(payload, stored_bytes);
    NeutrLosslessHeader hdr{};
    std::memcpy(hdr.magic, kMagic, 4u);
    hdr.version = kVersion;
    hdr.flags = 0u;
    if (num_mats > 0u)       hdr.flags |= kFlagHasMatrices;
    if (layout.has_mat_bf16) hdr.flags |= kFlagMatrixBf16;
    hdr.orig_bytes           = static_cast<uint64_t>(raw_bytes);
    hdr.stored_bytes         = static_cast<uint64_t>(stored_bytes);
    hdr.orig_crc32           = orig_crc;
    hdr.stored_crc32         = stored_crc;
    hdr.num_chunks           = num_chunks;
    hdr.num_mats             = num_mats;
    hdr.low_bytes            = low_bytes;
    hdr.transform_desc_count = ndescs;
    detail::serialize_header(out_host_buf, hdr);

    if (out_written) *out_written = total_packet;
    return kOk;
  }

  int32_t decode_to_stage_gpu(const uint8_t* in_host_buf, size_t in_bytes,
                              size_t* out_orig_bytes) {
    if (out_orig_bytes) *out_orig_bytes = 0u;
    if (!in_host_buf) return kErrInvalidArg;

    NeutrLosslessHeader hdr{};
    const int32_t env_rc = validate_ntlk_envelope(in_host_buf, in_bytes, &hdr);
    if (env_rc != kOk) return env_rc;

    if (hdr.orig_bytes > kMaxGpuPayloadBytes || hdr.stored_bytes > kMaxGpuPayloadBytes) {
      return kErrGpuRuntime;
    }

    const uint8_t* payload = in_host_buf + sizeof(NeutrLosslessHeader);
    const size_t stored_bytes = static_cast<size_t>(hdr.stored_bytes);

    cudaStream_t s = green_ctx.codec_stream;
    auto fail_gpu_sync = [&]() -> int32_t {
      (void)cudaStreamSynchronize(s);
      (void)cudaGetLastError();
      return kErrGpuRuntime;
    };

    if ((hdr.flags & kFlagLiteral) != 0u) {
      if (hdr.orig_bytes > 0u) {
        if (!d_raw_stage.ensure(static_cast<size_t>(hdr.orig_bytes))) return kErrGpuRuntime;
        if (cudaMemcpyAsync(d_raw_stage.ptr, payload, static_cast<size_t>(hdr.orig_bytes),
                            cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
          return fail_gpu_sync();
        }
      }
      if (out_orig_bytes) *out_orig_bytes = static_cast<size_t>(hdr.orig_bytes);
      return kOk;
    }

    const size_t desc_bytes = static_cast<size_t>(hdr.transform_desc_count) * sizeof(NeutrSpanDesc);
    if (desc_bytes > stored_bytes) return kErrTruncated;

    std::vector<NeutrSpanDesc> descs(hdr.transform_desc_count);
    for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
      detail::deserialize_desc(payload + static_cast<size_t>(i) * sizeof(NeutrSpanDesc), descs[i]);
    }

    detail::ValidatedLayout layout{};
    const int32_t vrc = detail::validate_descs(
        descs.data(), hdr.transform_desc_count, hdr.orig_bytes, layout);
    if (vrc != kOk) return vrc;
    if (layout.total_low_bytes > kMaxGpuPayloadBytes) return kErrGpuRuntime;

    if (layout.total_low_bytes != static_cast<uint64_t>(hdr.low_bytes) ||
        layout.num_mats != hdr.num_mats) {
      return kErrBadHeader;
    }
    const uint32_t expected_chunks =
        (layout.total_low_bytes == 0u)
            ? 0u
            : static_cast<uint32_t>((layout.total_low_bytes + kChunkBytes - 1u) / kChunkBytes);
    if (expected_chunks != hdr.num_chunks) {
      return kErrBadHeader;
    }
    const bool flag_has_mats = (hdr.flags & kFlagHasMatrices) != 0u;
    const bool flag_bf16     = (hdr.flags & kFlagMatrixBf16) != 0u;
    if (flag_has_mats != (layout.num_mats > 0u) || flag_bf16 != layout.has_mat_bf16) {
      return kErrBadHeader;
    }

    size_t off = desc_bytes;
    const size_t cw_bytes = static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t);
    if (cw_bytes > stored_bytes - off) return kErrTruncated;
    std::vector<uint32_t> h_chunk_words(hdr.num_chunks);
    std::vector<uint32_t> h_chunk_offs(hdr.num_chunks);
    const uint64_t avail_after_cw = static_cast<uint64_t>(stored_bytes - off - cw_bytes);
    uint64_t total_chunk_blob = 0u;
    for (uint32_t c = 0u; c < hdr.num_chunks; ++c) {
      const uint32_t cw = detail::read_u32_le(payload + off + static_cast<size_t>(c) * 4u);
      const uint32_t stored_len = cw & 0x7FFFFFFFu;
      const uint64_t c_off = static_cast<uint64_t>(c) * kChunkBytes;
      const uint32_t c_len = static_cast<uint32_t>(
          std::min<uint64_t>(kChunkBytes, static_cast<uint64_t>(hdr.low_bytes) - c_off));
      if (stored_len == 0u || stored_len > c_len) {
        return kErrBadRansStream;
      }
      if (static_cast<uint64_t>(stored_len) > avail_after_cw - total_chunk_blob) {
        return kErrTruncated;
      }
      h_chunk_words[c] = cw;
      h_chunk_offs[c]  = static_cast<uint32_t>(total_chunk_blob);
      total_chunk_blob += static_cast<uint64_t>(stored_len);
    }
    off += cw_bytes;
    const size_t chunk_blob_off = off;
    off += static_cast<size_t>(total_chunk_blob);

    const size_t ml_bytes = static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint16_t);
    if (ml_bytes > stored_bytes - off) return kErrTruncated;
    std::vector<uint16_t> h_mat_lane_u32s(static_cast<size_t>(hdr.num_mats) * 4u, 0u);
    std::vector<uint32_t> h_mat_lane_byte_offs(static_cast<size_t>(hdr.num_mats) * 4u, 0u);
    const uint64_t avail_mat_blob = static_cast<uint64_t>(stored_bytes - off - ml_bytes);
    uint64_t total_mat_blob = 0u;
    for (size_t i = 0u; i < h_mat_lane_u32s.size(); ++i) {
      h_mat_lane_u32s[i] = detail::read_u16_le(payload + off + i * 2u);
      const uint64_t lane_bytes = static_cast<uint64_t>(h_mat_lane_u32s[i]) * 4u;
      if (lane_bytes > avail_mat_blob - total_mat_blob) return kErrTruncated;
      h_mat_lane_byte_offs[i] = static_cast<uint32_t>(total_mat_blob);
      total_mat_blob += lane_bytes;
    }
    off += ml_bytes;
    if (total_mat_blob != avail_mat_blob) return kErrTruncated;
    const size_t mat_blob_off = off;

    std::vector<uint64_t> h_mat_raw_offs;
    std::vector<uint8_t>  h_mat_is_bf16;
    if (hdr.num_mats > 0u) {
      h_mat_raw_offs.reserve(hdr.num_mats);
      h_mat_is_bf16.reserve(hdr.num_mats);
      uint32_t m_idx = 0u;
      for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
        const SpanKind k = static_cast<SpanKind>(descs[i].kind);
        if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) {
          const bool bf = (k == SpanKind::MatrixBF16_128);
          const uint32_t m_raw_b = bf ? kMatBf16RawBytes : kMatF32RawBytes;
          const uint32_t max_lu  = bf ? kMaxLaneU32sBf16 : kMaxLaneU32sF32;
          const uint32_t cnt = static_cast<uint32_t>(descs[i].byte_len / m_raw_b);
          for (uint32_t j = 0u; j < cnt; ++j) {
            for (uint32_t l = 0u; l < 4u; ++l) {
              if (h_mat_lane_u32s[static_cast<size_t>(m_idx) * 4u + l] > max_lu) {
                return kErrBadMatrix;
              }
            }
            h_mat_raw_offs.push_back(descs[i].byte_offset + static_cast<uint64_t>(j) * m_raw_b);
            h_mat_is_bf16.push_back(bf ? 1u : 0u);
            ++m_idx;
          }
        }
      }
    }

    if (!d_raw_stage.ensure(static_cast<size_t>(hdr.orig_bytes)) ||
        !d_err_flag.ensure(sizeof(uint32_t))) {
      return kErrGpuRuntime;
    }
    if (cudaMemsetAsync(d_err_flag.ptr, 0, sizeof(uint32_t), s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    const size_t comp_h2d_bytes = static_cast<size_t>(total_chunk_blob + total_mat_blob);
    if (comp_h2d_bytes > 0u && !d_comp_buf.ensure(comp_h2d_bytes)) {
      return fail_gpu_sync();
    }

    // 1. Decode unified low_stream (non-matrix spans + matrix pivots/widths).
    if (hdr.low_bytes > 0u) {
      if (!d_low_buf.ensure(hdr.low_bytes) ||
          !d_chunk_words.ensure(static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t)) ||
          !d_chunk_offs.ensure(static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t))) {
        return fail_gpu_sync();
      }
      if (total_chunk_blob > 0u &&
          cudaMemcpyAsync(d_comp_buf.ptr, payload + chunk_blob_off,
                          static_cast<size_t>(total_chunk_blob),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      if (cudaMemcpyAsync(d_chunk_words.ptr, h_chunk_words.data(),
                          static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_chunk_offs.ptr, h_chunk_offs.data(),
                          static_cast<size_t>(hdr.num_chunks) * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      k_ntlk_rans32_dec<<<hdr.num_chunks, 256, 0, s>>>(
          static_cast<const uint8_t*>(d_comp_buf.ptr),
          static_cast<const uint32_t*>(d_chunk_offs.ptr),
          static_cast<const uint32_t*>(d_chunk_words.ptr),
          static_cast<uint8_t*>(d_low_buf.ptr),
          hdr.low_bytes,
          static_cast<uint32_t*>(d_err_flag.ptr));

      uint64_t low_off = 0u;
      for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
        const SpanKind k = static_cast<SpanKind>(descs[i].kind);
        if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) continue;
        if (descs[i].byte_len > 0u) {
          const uint32_t blocks = static_cast<uint32_t>(
              std::min<uint64_t>((descs[i].byte_len + 255u) / 256u, 4096ull));
          k_ntlk_transform_dec<<<blocks, 256, 0, s>>>(
              static_cast<const uint8_t*>(d_low_buf.ptr) + low_off,
              static_cast<uint8_t*>(d_raw_stage.ptr) + descs[i].byte_offset,
              descs[i].byte_len,
              descs[i].kind, descs[i].scale_w, descs[i].cols, descs[i].block_bytes);
          low_off += descs[i].byte_len;
        }
      }
    }

    // 2. Unpack 4-lane matrices + run 64-pivot matrix decode.
    if (hdr.num_mats > 0u) {
      if (!d_mat_raw_offs.ensure(static_cast<size_t>(hdr.num_mats) * sizeof(uint64_t)) ||
          !d_mat_is_bf16.ensure(hdr.num_mats) ||
          !d_mat_bad.ensure(hdr.num_mats) ||
          !d_mat_seq_res.ensure(static_cast<size_t>(hdr.num_mats) * kMatElems * sizeof(uint32_t)) ||
          !d_mat_lane_u32s.ensure(static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint16_t)) ||
          !d_mat_lane_byte_offs.ensure(static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint32_t))) {
        return fail_gpu_sync();
      }

      uint8_t* d_mat_blob_ptr = static_cast<uint8_t*>(d_comp_buf.ptr) + total_chunk_blob;
      if (total_mat_blob > 0u &&
          cudaMemcpyAsync(d_mat_blob_ptr, payload + mat_blob_off,
                          static_cast<size_t>(total_mat_blob),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      if (cudaMemcpyAsync(d_mat_lane_u32s.ptr, h_mat_lane_u32s.data(),
                          static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint16_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_lane_byte_offs.ptr, h_mat_lane_byte_offs.data(),
                          static_cast<size_t>(hdr.num_mats) * 4u * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_raw_offs.ptr, h_mat_raw_offs.data(),
                          static_cast<size_t>(hdr.num_mats) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_is_bf16.ptr, h_mat_is_bf16.data(),
                          hdr.num_mats, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      const uint8_t* d_mat_meta_base = static_cast<const uint8_t*>(d_low_buf.ptr) + layout.non_mat_low_bytes;
      k_ntlk_unpack_4lane<<<hdr.num_mats, 128, 0, s>>>(
          d_mat_meta_base,
          static_cast<const uint16_t*>(d_mat_lane_u32s.ptr),
          d_mat_blob_ptr,
          static_cast<const uint32_t*>(d_mat_lane_byte_offs.ptr),
          static_cast<const uint8_t*>(d_mat_is_bf16.ptr),
          static_cast<uint8_t*>(d_mat_bad.ptr),
          static_cast<uint32_t*>(d_mat_seq_res.ptr),
          static_cast<uint32_t*>(d_err_flag.ptr));

      uint32_t m_cursor = 0u;
      while (m_cursor < hdr.num_mats) {
        const uint8_t bf = h_mat_is_bf16[m_cursor];
        uint32_t run_end = m_cursor + 1u;
        while (run_end < hdr.num_mats && h_mat_is_bf16[run_end] == bf) ++run_end;
        const uint32_t run_cnt = run_end - m_cursor;
        const uint32_t* run_res =
            static_cast<const uint32_t*>(d_mat_seq_res.ptr) + static_cast<size_t>(m_cursor) * kMatElems;
        const uint8_t* run_meta = d_mat_meta_base + static_cast<size_t>(m_cursor) * kMatMetaLowBytes;
        const uint8_t* run_bad  = static_cast<const uint8_t*>(d_mat_bad.ptr) + m_cursor;
        const uint64_t* run_offs = static_cast<const uint64_t*>(d_mat_raw_offs.ptr) + m_cursor;
        if (bf != 0u) {
          k_ntlk_predict_bf16_128_dec<<<run_cnt, 256, 65536, s>>>(
              run_res, run_meta, run_bad, run_offs, static_cast<uint8_t*>(d_raw_stage.ptr));
        } else {
          k_ntlk_predict_f32_128_dec<<<run_cnt, 256, 65536, s>>>(
              run_res, run_meta, run_bad, run_offs, static_cast<uint8_t*>(d_raw_stage.ptr));
        }
        m_cursor = run_end;
      }
    }

    uint32_t h_err = 0u;
    if (cudaMemcpyAsync(&h_err, d_err_flag.ptr, sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }
    if (h_err != 0u) {
      return ((h_err & 1u) != 0u) ? kErrBadRansStream : kErrBadMatrix;
    }

    uint32_t calc_orig_crc = 0u;
    if (!compute_crc32_gpu(static_cast<const uint8_t*>(d_raw_stage.ptr), hdr.orig_bytes, calc_orig_crc)) {
      return kErrGpuRuntime;
    }
    if (calc_orig_crc != hdr.orig_crc32) return kErrOrigCrc;

    if (out_orig_bytes) *out_orig_bytes = static_cast<size_t>(hdr.orig_bytes);
    return kOk;
  }
};

static inline GpuImpl* as_impl(void* p) noexcept {
  return static_cast<GpuImpl*>(p);
}

}  // namespace gpu_detail

// =============================================================================
// Out-of-Line `GpuCodecWorkspace` Method Definitions
// =============================================================================

int32_t GpuCodecWorkspace::configure(CodecMode mode, bool enable_green_ctx,
                                     int32_t codec_sms, int32_t dev_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (gpu_impl_ != nullptr) {
    delete gpu_detail::as_impl(gpu_impl_);
    gpu_impl_ = nullptr;
  }
  mode_             = mode;
  enable_green_ctx_ = enable_green_ctx;
  req_codec_sms_    = codec_sms;
  dev_id_           = dev_id;
  stats_.green_ctx_active = 0;
  stats_.codec_sms        = 0;

  if (mode_ == CodecMode::GPU) {
    auto* impl = new gpu_detail::GpuImpl();
    if (impl->init(dev_id_, req_codec_sms_, enable_green_ctx_)) {
      gpu_impl_               = impl;
      stats_.green_ctx_active = impl->green_ctx.green_ctx_active ? 1 : 0;
      stats_.codec_sms        = impl->green_ctx.codec_sms;
    } else {
      delete impl;
      mode_ = CodecMode::CPU;
    }
  }
  stats_.mode = static_cast<int32_t>(mode_);
  return kOk;
}

void GpuCodecWorkspace::destroy() {
  std::lock_guard<std::mutex> lk(mu_);
  if (gpu_impl_ != nullptr) {
    delete gpu_detail::as_impl(gpu_impl_);
    gpu_impl_ = nullptr;
  }
  mode_                   = CodecMode::OFF;
  stats_.mode             = static_cast<int32_t>(CodecMode::OFF);
  stats_.green_ctx_active = 0;
  stats_.codec_sms        = 0;
}

CodecMode GpuCodecWorkspace::mode() const {
  std::lock_guard<std::mutex> lk(mu_);
  return mode_;
}

CodecStats GpuCodecWorkspace::stats() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_;
}

bool GpuCodecWorkspace::is_green_ctx_active() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.green_ctx_active != 0;
}

int32_t GpuCodecWorkspace::codec_sms() const {
  std::lock_guard<std::mutex> lk(mu_);
  return stats_.codec_sms;
}

int32_t GpuCodecWorkspace::encode_bytes(const uint8_t* raw, size_t raw_bytes,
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
  int32_t rc = kErrGpuRuntime;

  if (mode_ == CodecMode::GPU && gpu_impl_ != nullptr &&
      raw_bytes > 0u && raw_bytes <= gpu_detail::kMaxGpuPayloadBytes) {
    auto* impl = gpu_detail::as_impl(gpu_impl_);
    if (cudaSetDevice(impl->dev_id) == cudaSuccess &&
        impl->d_raw_stage.ensure(raw_bytes) &&
        cudaMemcpyAsync(impl->d_raw_stage.ptr, raw, raw_bytes,
                        cudaMemcpyHostToDevice, impl->green_ctx.codec_stream) == cudaSuccess) {
      rc = impl->encode_device_ptr(
          static_cast<const uint8_t*>(impl->d_raw_stage.ptr), raw_bytes,
          descs, ndescs, out_buf, out_cap, &written, &was_literal);
    } else {
      (void)cudaGetLastError();
      rc = kErrGpuRuntime;
    }
  }

  if (mode_ == CodecMode::CPU || rc == kErrGpuRuntime) {
    rc = encode_host(raw, raw_bytes, descs, ndescs, out_buf, out_cap, &written, &was_literal);
  }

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

int32_t GpuCodecWorkspace::encode_gpu_raw(const uint8_t* d_raw, size_t raw_bytes,
                                          const NeutrSpanDesc* descs, uint32_t ndescs,
                                          uint8_t* out_host_buf, size_t out_cap,
                                          size_t* out_written,
                                          void* primary_cuda_stream) {
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;
  if (!out_host_buf || (raw_bytes > 0u && !d_raw)) return kErrInvalidArg;

  cudaStream_t pri_s = static_cast<cudaStream_t>(primary_cuda_stream);
  if (mode_ == CodecMode::OFF) {
    if (out_cap < raw_bytes) return kErrBufSmall;
    if (raw_bytes > 0u) {
      if (cudaMemcpyAsync(out_host_buf, d_raw, raw_bytes, cudaMemcpyDeviceToHost, pri_s) != cudaSuccess ||
          cudaStreamSynchronize(pri_s) != cudaSuccess) {
        (void)cudaGetLastError();
        return kErrGpuRuntime;
      }
    }
    if (out_written) *out_written = raw_bytes;
    return kOk;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bool was_literal = false;
  size_t written = 0u;
  int32_t rc = kErrGpuRuntime;

  if (mode_ == CodecMode::GPU && gpu_impl_ != nullptr &&
      raw_bytes <= gpu_detail::kMaxGpuPayloadBytes) {
    auto* impl = gpu_detail::as_impl(gpu_impl_);
    if (cudaSetDevice(impl->dev_id) == cudaSuccess) {
      bool sync_ok = true;
      if (pri_s != nullptr) {
        if (cudaEventRecord(impl->evt_in, pri_s) != cudaSuccess ||
            cudaStreamWaitEvent(impl->green_ctx.codec_stream, impl->evt_in, 0) != cudaSuccess) {
          (void)cudaGetLastError();
          sync_ok = false;
        }
      }
      if (sync_ok) {
        rc = impl->encode_device_ptr(
            d_raw, raw_bytes, descs, ndescs, out_host_buf, out_cap, &written, &was_literal);
      }
    } else {
      (void)cudaGetLastError();
    }
  }

  if (mode_ == CodecMode::CPU || rc == kErrGpuRuntime) {
    std::vector<uint8_t> host_raw;
    try {
      host_raw.resize(raw_bytes);
    } catch (const std::bad_alloc&) {
      return kErrGpuRuntime;
    }
    if (raw_bytes > 0u) {
      if (cudaMemcpyAsync(host_raw.data(), d_raw, raw_bytes, cudaMemcpyDeviceToHost, pri_s) != cudaSuccess ||
          cudaStreamSynchronize(pri_s) != cudaSuccess) {
        (void)cudaGetLastError();
        return kErrGpuRuntime;
      }
    }
    rc = encode_host(host_raw.data(), raw_bytes, descs, ndescs,
                     out_host_buf, out_cap, &written, &was_literal);
  }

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

int32_t GpuCodecWorkspace::decode_bytes(const uint8_t* in_buf, size_t in_bytes,
                                        uint8_t* out_raw, size_t out_cap,
                                        size_t* out_written,
                                        void* primary_cuda_stream) {
  (void)primary_cuda_stream;
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;

  const auto t0 = std::chrono::steady_clock::now();
  size_t written = 0u;
  int32_t rc = kErrGpuRuntime;

  if (mode_ == CodecMode::GPU && gpu_impl_ != nullptr) {
    NeutrLosslessHeader hdr{};
    const int32_t hrc = validate_ntlk_envelope(in_buf, in_bytes, &hdr);
    if (hrc != kOk) {
      if (hrc == kErrStoredCrc) stats_.crc_errors += 1u;
      return hrc;
    }
    if (hdr.orig_bytes > static_cast<uint64_t>(out_cap)) return kErrBufSmall;
    if (hdr.orig_bytes > 0u && !out_raw) return kErrInvalidArg;
    if (hdr.orig_bytes <= gpu_detail::kMaxGpuPayloadBytes &&
        hdr.stored_bytes <= gpu_detail::kMaxGpuPayloadBytes) {
      auto* impl = gpu_detail::as_impl(gpu_impl_);
      if (cudaSetDevice(impl->dev_id) == cudaSuccess) {
        rc = impl->decode_to_stage_gpu(in_buf, in_bytes, &written);
        if (rc == kOk && written > 0u) {
          if (cudaMemcpyAsync(out_raw, impl->d_raw_stage.ptr, written,
                              cudaMemcpyDeviceToHost, impl->green_ctx.codec_stream) != cudaSuccess ||
              cudaStreamSynchronize(impl->green_ctx.codec_stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(impl->green_ctx.codec_stream);
            (void)cudaGetLastError();
            rc = kErrGpuRuntime;
          }
        }
      } else {
        (void)cudaGetLastError();
      }
    }
  }

  if (mode_ != CodecMode::GPU || rc == kErrGpuRuntime) {
    rc = decode_host(in_buf, in_bytes, out_raw, out_cap, &written);
  }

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

int32_t GpuCodecWorkspace::decode_to_gpu_raw(const uint8_t* in_host_buf, size_t in_bytes,
                                             uint8_t* d_out_raw, size_t out_cap,
                                             size_t* out_written,
                                             void* primary_cuda_stream) {
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;

  NeutrLosslessHeader hdr{};
  const int32_t hrc = validate_ntlk_envelope(in_host_buf, in_bytes, &hdr);
  if (hrc != kOk) {
    if (hrc == kErrStoredCrc) stats_.crc_errors += 1u;
    return hrc;
  }
  if (hdr.orig_bytes > static_cast<uint64_t>(out_cap)) return kErrBufSmall;
  if (hdr.orig_bytes > 0u && !d_out_raw) return kErrInvalidArg;

  cudaStream_t pri_s = static_cast<cudaStream_t>(primary_cuda_stream);
  const auto t0 = std::chrono::steady_clock::now();
  size_t written = 0u;
  int32_t rc = kErrGpuRuntime;

  if (mode_ == CodecMode::GPU && gpu_impl_ != nullptr &&
      hdr.orig_bytes <= gpu_detail::kMaxGpuPayloadBytes &&
      hdr.stored_bytes <= gpu_detail::kMaxGpuPayloadBytes) {
    auto* impl = gpu_detail::as_impl(gpu_impl_);
    if (cudaSetDevice(impl->dev_id) == cudaSuccess) {
      rc = impl->decode_to_stage_gpu(in_host_buf, in_bytes, &written);
      if (rc == kOk) {
        if (written > 0u) {
          if (cudaEventRecord(impl->evt_in, pri_s) != cudaSuccess ||
              cudaStreamWaitEvent(impl->green_ctx.codec_stream, impl->evt_in, 0) != cudaSuccess ||
              cudaMemcpyAsync(d_out_raw, impl->d_raw_stage.ptr, written,
                              cudaMemcpyDeviceToDevice, impl->green_ctx.codec_stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(impl->green_ctx.codec_stream);
            (void)cudaGetLastError();
            rc = kErrGpuRuntime;
          }
        }
        if (rc == kOk) {
          if (pri_s != nullptr) {
            if (cudaEventRecord(impl->evt_out, impl->green_ctx.codec_stream) != cudaSuccess ||
                cudaStreamWaitEvent(pri_s, impl->evt_out, 0) != cudaSuccess) {
              (void)cudaStreamSynchronize(impl->green_ctx.codec_stream);
              (void)cudaGetLastError();
              rc = kErrGpuRuntime;
            }
          } else {
            if (cudaStreamSynchronize(impl->green_ctx.codec_stream) != cudaSuccess) {
              (void)cudaGetLastError();
              rc = kErrGpuRuntime;
            }
          }
        }
      }
    } else {
      (void)cudaGetLastError();
    }
  }

  if (mode_ != CodecMode::GPU || rc == kErrGpuRuntime) {
    std::vector<uint8_t> host_raw;
    bool alloc_ok = true;
    try {
      host_raw.resize(static_cast<size_t>(hdr.orig_bytes));
    } catch (const std::bad_alloc&) {
      alloc_ok = false;
      rc = kErrGpuRuntime;
    }
    if (alloc_ok) {
      rc = decode_host(in_host_buf, in_bytes, host_raw.data(), host_raw.size(), &written);
      if (rc == kOk && written > 0u) {
        if (cudaMemcpyAsync(d_out_raw, host_raw.data(), written,
                            cudaMemcpyHostToDevice, pri_s) != cudaSuccess ||
            cudaStreamSynchronize(pri_s) != cudaSuccess) {
          (void)cudaGetLastError();
          rc = kErrGpuRuntime;
        }
      }
    }
  }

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

}  // namespace neutr_kv_codec
