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
//   - Lazy-allocated bounded wave-streamed device scratch (0 B idle VRAM when
//     `mode != GPU`, fixed <= 32 MiB wave scratch up to 512 MiB payloads,
//     clean fallback to host reference codec on oversized payloads or OOM).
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

__device__ __forceinline__ uint32_t swiz128(uint32_t r, uint32_t c) {
  return (r << 7) | (c ^ r);
}

// =============================================================================
// 1. 64-Pivot Low-Rank 128x128 Matrix Predictor Kernels (F32 & BF16)
//    Dynamic SMEM = 65536 B (`extern __shared__ float p[]`), 0 B STACK / LOCAL.
//    Uses XOR bank-conflict swizzle (`swiz128`), active row/col compaction,
//    division-free 4x64 Schur updates, and coalesced decode output stores.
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
  __shared__ uint8_t  s_act_r[kMatDim];
  __shared__ uint8_t  s_act_c[kMatDim];
  __shared__ uint32_t s_red_mag[8];
  __shared__ uint32_t s_red_idx[8];
  __shared__ float    s_piv_d;
  __shared__ int32_t  s_d_valid;

  const uint32_t m = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t grp = tid >> 6;     // 0..3
  const uint32_t lc  = tid & 63u;    // 0..63
  const uint8_t* raw_mat = d_raw + d_mat_raw_offsets[m];
  uint8_t* meta_ptr = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes;
  uint8_t* out_pr = meta_ptr;
  uint8_t* out_pc = meta_ptr + kMatPivots;
  uint32_t* out_res = d_seq_res + static_cast<size_t>(m) * kMatElems;

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    const uint32_t r = i >> 7;
    const uint32_t c = i & 127u;
    if constexpr (IsBf16) {
      p[swiz128(r, c)] = sanitize_bf16_bits_dev(read_u16_le_dev(raw_mat + i * 2u));
    } else {
      p[swiz128(r, c)] = sanitize_f32_bits_dev(read_u32_le_dev(raw_mat + i * 4u));
    }
  }
  if (tid < kMatDim) {
    s_act_r[tid] = static_cast<uint8_t>(tid);
    s_act_c[tid] = static_cast<uint8_t>(tid);
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t rem = kMatDim - k;
    const uint32_t rem_after = rem - 1u;
    uint32_t best_abs = 0u;
    uint32_t best_idx = 0xFFFFFFFFu;

    const uint32_t c0 = s_act_c[lc];
    const bool has1 = (lc + 64u < rem);
    const uint32_t c1 = has1 ? static_cast<uint32_t>(s_act_c[lc + 64u]) : 0u;
    for (uint32_t ir = grp; ir < rem; ir += 4u) {
      const uint32_t r = s_act_r[ir];
      const uint32_t abs0 = __float_as_uint(p[swiz128(r, c0)]) & 0x7FFFFFFFu;
      const uint32_t idx0 = (r << 7) | c0;
      if (better_piv_dev(abs0, idx0, best_abs, best_idx)) {
        best_abs = abs0;
        best_idx = idx0;
      }
      if (has1) {
        const uint32_t abs1 = __float_as_uint(p[swiz128(r, c1)]) & 0x7FFFFFFFu;
        const uint32_t idx1 = (r << 7) | c1;
        if (better_piv_dev(abs1, idx1, best_abs, best_idx)) {
          best_abs = abs1;
          best_idx = idx1;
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
      const float d = p[swiz128(pr, pc)];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;

      for (uint32_t i = 0u; i < rem; ++i) {
        if (s_act_r[i] == static_cast<uint8_t>(pr)) {
          s_act_r[i] = s_act_r[rem_after];
          break;
        }
      }
      for (uint32_t i = 0u; i < rem; ++i) {
        if (s_act_c[i] == static_cast<uint8_t>(pc)) {
          s_act_c[i] = s_act_c[rem_after];
          break;
        }
      }
    }
    __syncthreads();

    if (s_d_valid != 0) {
      const uint32_t pr = s_piv_r[k];
      const uint32_t pc = s_piv_c[k];
      if (tid < rem_after) {
        const uint32_t c = s_act_c[tid];
        s_u[tid] = guard_vec_elem_dev(p[swiz128(pr, c)]);
      } else if (tid >= kMatDim && (tid - kMatDim) < rem_after) {
        const uint32_t j = tid - kMatDim;
        const uint32_t r = s_act_r[j];
        s_l[j] = safe_pivot_scale_dev(p[swiz128(r, pc)], s_piv_d);
      }
      __syncthreads();

      const uint32_t sc0 = s_act_c[lc];
      const float u0 = s_u[lc];
      const bool shas1 = (lc + 64u < rem_after);
      const uint32_t sc1 = shas1 ? static_cast<uint32_t>(s_act_c[lc + 64u]) : 0u;
      const float u1 = shas1 ? s_u[lc + 64u] : 0.0f;
      for (uint32_t ir = grp; ir < rem_after; ir += 4u) {
        const uint32_t r = s_act_r[ir];
        const float neg_l = -s_l[ir];
        const uint32_t sw0 = swiz128(r, sc0);
        p[sw0] = __fmaf_rn(neg_l, u0, p[sw0]);
        if (shas1) {
          const uint32_t sw1 = swiz128(r, sc1);
          p[sw1] = __fmaf_rn(neg_l, u1, p[sw1]);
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
  }
  __syncthreads();

  if (tid == 0u) {
    for (uint32_t k = 0u; k < kMatPivots; ++k) {
      const uint8_t pr = s_piv_r[k];
      const uint8_t pc = s_piv_c[k];
      s_act_r[k] = pr;
      s_act_c[k] = pc;
      s_row_done[pr] = 1u;
      s_col_done[pc] = 1u;
    }
    uint32_t nr = kMatPivots;
    uint32_t nc = kMatPivots;
    for (uint32_t i = 0u; i < kMatDim; ++i) {
      if (s_row_done[i] == 0u) s_act_r[nr++] = static_cast<uint8_t>(i);
      if (s_col_done[i] == 0u) s_act_c[nc++] = static_cast<uint8_t>(i);
    }
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = s_act_r[k];
    const uint32_t pc = s_act_c[k];
    const uint32_t shell_base = k * (256u - k);
    const uint32_t rem_cols = kMatDim - k;
    const uint32_t rem_rows = rem_cols - 1u;

    if (tid < rem_cols) {
      const uint32_t c = s_act_c[k + tid];
      const uint32_t idx = (pr << 7) | c;
      const float pred = p[swiz128(pr, c)];
      const uint32_t seq_idx = shell_base + tid;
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
      s_u[tid] = guard_vec_elem_dev(__fsub_rn(san, pred));
    } else if (tid >= kMatDim && (tid - kMatDim) < rem_rows) {
      const uint32_t j = tid - kMatDim;
      const uint32_t r = s_act_r[k + 1u + j];
      const uint32_t idx = (r << 7) | pc;
      const float pred = p[swiz128(r, pc)];
      const uint32_t seq_idx = shell_base + rem_cols + j;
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
      s_l[j] = guard_vec_elem_dev(__fsub_rn(san, pred));
    }
    __syncthreads();

    if (tid == 0u) {
      const float d = s_u[0];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;
    }
    __syncthreads();

    if (s_d_valid != 0) {
      if (tid < rem_rows) {
        s_l[tid] = safe_pivot_scale_dev(s_l[tid], s_piv_d);
      }
      __syncthreads();

      const uint32_t sc0 = s_act_c[k + 1u + lc];
      const float u0 = s_u[1u + lc];
      const bool shas1 = (lc + 64u < rem_rows);
      const uint32_t sc1 = shas1 ? static_cast<uint32_t>(s_act_c[k + 1u + lc + 64u]) : 0u;
      const float u1 = shas1 ? s_u[1u + lc + 64u] : 0.0f;
      for (uint32_t ir = grp; ir < rem_rows; ir += 4u) {
        const uint32_t r = s_act_r[k + 1u + ir];
        const float l_val = s_l[ir];
        const uint32_t sw0 = swiz128(r, sc0);
        p[sw0] = __fmaf_rn(l_val, u0, p[sw0]);
        if (shas1) {
          const uint32_t sw1 = swiz128(r, sc1);
          p[sw1] = __fmaf_rn(l_val, u1, p[sw1]);
        }
      }
      __syncthreads();
    }
  }

  for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
    const uint32_t ir = idx >> 6;
    const uint32_t jc = idx & 63u;
    const uint32_t r = s_act_r[kMatPivots + ir];
    const uint32_t c = s_act_c[kMatPivots + jc];
    const uint32_t mat_idx = (r << 7) | c;
    const uint32_t seq_idx = 12288u + idx;
    const float pred = p[swiz128(r, c)];
    if constexpr (IsBf16) {
      const uint16_t raw_b = read_u16_le_dev(raw_mat + mat_idx * 2u);
      out_res[seq_idx] = residual_u16_dev(raw_b, f32_to_bf16_rn_bits_dev(pred));
    } else {
      const uint32_t raw_u = read_u32_le_dev(raw_mat + mat_idx * 4u);
      out_res[seq_idx] = residual_u32_dev(raw_u, __float_as_uint(pred));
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
  __shared__ uint8_t s_act_r[kMatDim];
  __shared__ uint8_t s_act_c[kMatDim];
  __shared__ float   s_piv_d;
  __shared__ int32_t s_d_valid;

  const uint32_t m = blockIdx.x;
  if (d_mat_bad[m] != 0u) return;

  const uint32_t tid = threadIdx.x;
  const uint32_t grp = tid >> 6;
  const uint32_t lc  = tid & 63u;
  const uint32_t* in_res = d_seq_res + static_cast<size_t>(m) * kMatElems;
  const uint8_t* meta_ptr = d_mat_meta_base + static_cast<size_t>(m) * kMatMetaLowBytes;
  const uint8_t* in_pr = meta_ptr;
  const uint8_t* in_pc = meta_ptr + kMatPivots;
  uint8_t* out_mat = d_out_raw + d_mat_raw_offsets[m];
  uint32_t* p_u32 = reinterpret_cast<uint32_t*>(p);

  for (uint32_t i = tid; i < kMatElems; i += 256u) {
    p[i] = 0.0f;
  }
  if (tid < kMatDim) {
    s_row_done[tid] = 0u;
    s_col_done[tid] = 0u;
  }
  if (tid < kMatPivots) {
    s_act_r[tid] = in_pr[tid];
    s_act_c[tid] = in_pc[tid];
  }
  __syncthreads();

  if (tid == 0u) {
    for (uint32_t k = 0u; k < kMatPivots; ++k) {
      s_row_done[s_act_r[k]] = 1u;
      s_col_done[s_act_c[k]] = 1u;
    }
    uint32_t nr = kMatPivots;
    uint32_t nc = kMatPivots;
    for (uint32_t i = 0u; i < kMatDim; ++i) {
      if (s_row_done[i] == 0u) s_act_r[nr++] = static_cast<uint8_t>(i);
      if (s_col_done[i] == 0u) s_act_c[nc++] = static_cast<uint8_t>(i);
    }
  }
  __syncthreads();

  for (uint32_t k = 0u; k < kMatPivots; ++k) {
    const uint32_t pr = s_act_r[k];
    const uint32_t pc = s_act_c[k];
    const uint32_t shell_base = k * (256u - k);
    const uint32_t rem_cols = kMatDim - k;
    const uint32_t rem_rows = rem_cols - 1u;

    if (tid < rem_cols) {
      const uint32_t c = s_act_c[k + tid];
      const uint32_t sw = swiz128(pr, c);
      const float pred = p[sw];
      const uint32_t seq_idx = shell_base + tid;
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16_dev(
            f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
        p_u32[sw] = static_cast<uint32_t>(raw_b);
        san = sanitize_bf16_bits_dev(raw_b);
      } else {
        const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
        p_u32[sw] = raw_u;
        san = sanitize_f32_bits_dev(raw_u);
      }
      s_u[tid] = guard_vec_elem_dev(__fsub_rn(san, pred));
    } else if (tid >= kMatDim && (tid - kMatDim) < rem_rows) {
      const uint32_t j = tid - kMatDim;
      const uint32_t r = s_act_r[k + 1u + j];
      const uint32_t sw = swiz128(r, pc);
      const float pred = p[sw];
      const uint32_t seq_idx = shell_base + rem_cols + j;
      float san = 0.0f;
      if constexpr (IsBf16) {
        const uint16_t raw_b = restore_u16_dev(
            f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
        p_u32[sw] = static_cast<uint32_t>(raw_b);
        san = sanitize_bf16_bits_dev(raw_b);
      } else {
        const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
        p_u32[sw] = raw_u;
        san = sanitize_f32_bits_dev(raw_u);
      }
      s_l[j] = guard_vec_elem_dev(__fsub_rn(san, pred));
    }
    __syncthreads();

    if (tid == 0u) {
      const float d = s_u[0];
      s_piv_d = d;
      s_d_valid = is_valid_pivot_dev(d) ? 1 : 0;
    }
    __syncthreads();

    if (s_d_valid != 0) {
      if (tid < rem_rows) {
        s_l[tid] = safe_pivot_scale_dev(s_l[tid], s_piv_d);
      }
      __syncthreads();

      const uint32_t sc0 = s_act_c[k + 1u + lc];
      const float u0 = s_u[1u + lc];
      const bool shas1 = (lc + 64u < rem_rows);
      const uint32_t sc1 = shas1 ? static_cast<uint32_t>(s_act_c[k + 1u + lc + 64u]) : 0u;
      const float u1 = shas1 ? s_u[1u + lc + 64u] : 0.0f;
      for (uint32_t ir = grp; ir < rem_rows; ir += 4u) {
        const uint32_t r = s_act_r[k + 1u + ir];
        const float l_val = s_l[ir];
        const uint32_t sw0 = swiz128(r, sc0);
        p[sw0] = __fmaf_rn(l_val, u0, p[sw0]);
        if (shas1) {
          const uint32_t sw1 = swiz128(r, sc1);
          p[sw1] = __fmaf_rn(l_val, u1, p[sw1]);
        }
      }
      __syncthreads();
    }
  }

  for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
    const uint32_t ir = idx >> 6;
    const uint32_t jc = idx & 63u;
    const uint32_t r = s_act_r[kMatPivots + ir];
    const uint32_t c = s_act_c[kMatPivots + jc];
    const uint32_t sw = swiz128(r, c);
    const float pred = p[sw];
    const uint32_t seq_idx = 12288u + idx;
    if constexpr (IsBf16) {
      const uint16_t raw_b = restore_u16_dev(
          f32_to_bf16_rn_bits_dev(pred), static_cast<uint16_t>(in_res[seq_idx]));
      p_u32[sw] = static_cast<uint32_t>(raw_b);
    } else {
      const uint32_t raw_u = restore_u32_dev(__float_as_uint(pred), in_res[seq_idx]);
      p_u32[sw] = raw_u;
    }
  }
  __syncthreads();

  if ((reinterpret_cast<uintptr_t>(out_mat) & 15u) == 0u) {
    uint4* out_v4 = reinterpret_cast<uint4*>(out_mat);
    if constexpr (IsBf16) {
      for (uint32_t v = tid; v < 2048u; v += 256u) {
        const uint32_t base = v << 3;
        const uint32_t r = base >> 7;
        const uint32_t c = base & 127u;
        uint4 q;
        q.x = (p_u32[swiz128(r, c + 0u)] & 0xFFFFu) | (p_u32[swiz128(r, c + 1u)] << 16);
        q.y = (p_u32[swiz128(r, c + 2u)] & 0xFFFFu) | (p_u32[swiz128(r, c + 3u)] << 16);
        q.z = (p_u32[swiz128(r, c + 4u)] & 0xFFFFu) | (p_u32[swiz128(r, c + 5u)] << 16);
        q.w = (p_u32[swiz128(r, c + 6u)] & 0xFFFFu) | (p_u32[swiz128(r, c + 7u)] << 16);
        out_v4[v] = q;
      }
    } else {
      for (uint32_t v = tid; v < 4096u; v += 256u) {
        const uint32_t base = v << 2;
        const uint32_t r = base >> 7;
        const uint32_t c = base & 127u;
        uint4 q;
        q.x = p_u32[swiz128(r, c + 0u)];
        q.y = p_u32[swiz128(r, c + 1u)];
        q.z = p_u32[swiz128(r, c + 2u)];
        q.w = p_u32[swiz128(r, c + 3u)];
        out_v4[v] = q;
      }
    }
  } else {
    for (uint32_t i = tid; i < kMatElems; i += 256u) {
      const uint32_t r = i >> 7;
      const uint32_t c = i & 127u;
      if constexpr (IsBf16) {
        write_u16_le_dev(out_mat + i * 2u, static_cast<uint16_t>(p_u32[swiz128(r, c)]));
      } else {
        write_u32_le_dev(out_mat + i * 4u, p_u32[swiz128(r, c)]);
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
//    32-bit index fast path when byte_len <= 0xE0000000, 0 B STACK / LOCAL
// =============================================================================

template <typename IdxT>
__device__ __forceinline__ void transform_enc_impl(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    IdxT byte_len,
    uint8_t kind,
    uint8_t scale_w,
    uint16_t cols,
    uint16_t block_bytes) {
  const IdxT stride = static_cast<IdxT>(gridDim.x) * static_cast<IdxT>(blockDim.x);
  IdxT dst_idx = static_cast<IdxT>(blockIdx.x) * static_cast<IdxT>(blockDim.x) +
                 static_cast<IdxT>(threadIdx.x);

  if (kind == static_cast<uint8_t>(SpanKind::Bytes)) {
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
      const IdxT n_vec = byte_len >> 4;
      const uint4* src_v = reinterpret_cast<const uint4*>(src);
      uint4* dst_v = reinterpret_cast<uint4*>(dst);
      for (IdxT vi = dst_idx; vi < n_vec; vi += stride) {
        dst_v[vi] = src_v[vi];
      }
      const IdxT tail_base = n_vec << 4;
      for (IdxT ti = tail_base + dst_idx; ti < byte_len; ti += stride) {
        dst[ti] = src[ti];
      }
    } else {
      for (; dst_idx < byte_len; dst_idx += stride) {
        dst[dst_idx] = src[dst_idx];
      }
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2)) {
    const IdxT n_elems = byte_len >> 1;
    const IdxT shuf_end = n_elems << 1;
    for (; dst_idx < byte_len; dst_idx += stride) {
      IdxT src_idx = dst_idx;
      if (dst_idx < shuf_end) {
        const IdxT plane = (dst_idx >= n_elems) ? static_cast<IdxT>(1) : static_cast<IdxT>(0);
        const IdxT elem = dst_idx - (plane ? n_elems : static_cast<IdxT>(0));
        src_idx = (elem << 1) | plane;
      }
      dst[dst_idx] = src[src_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::ByteShuffle4)) {
    const IdxT n_elems = byte_len >> 2;
    const IdxT two_n = n_elems << 1;
    const IdxT shuf_end = n_elems << 2;
    for (; dst_idx < byte_len; dst_idx += stride) {
      IdxT src_idx = dst_idx;
      if (dst_idx < shuf_end) {
        IdxT elem = dst_idx;
        IdxT plane = 0;
        if (elem >= two_n) { elem -= two_n; plane += 2; }
        if (elem >= n_elems) { elem -= n_elems; plane += 1; }
        src_idx = (elem << 2) | plane;
      }
      dst[dst_idx] = src[src_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::PageSplit)) {
    const IdxT blk_b = static_cast<IdxT>(block_bytes);
    const IdxT c_b   = static_cast<IdxT>(cols);
    const IdxT sc_b  = blk_b - c_b;
    const IdxT n_blk = byte_len / blk_b;
    const IdxT total_sc  = n_blk * sc_b;
    const IdxT total_pay = n_blk * c_b;
    const IdxT rem_off   = total_sc + total_pay;
    const IdxT sw_shift  = (scale_w == 2u) ? static_cast<IdxT>(1)
                         : ((scale_w == 4u) ? static_cast<IdxT>(2) : static_cast<IdxT>(0));
    const IdxT n_sc_elems = total_sc >> sw_shift;
    const IdxT two_sc_elems = n_sc_elems << 1;
    const IdxT sc_shuf_end = n_sc_elems << sw_shift;

    for (; dst_idx < byte_len; dst_idx += stride) {
      IdxT src_idx = dst_idx;
      if (dst_idx < total_sc) {
        IdxT flat_sc = dst_idx;
        if (sw_shift != 0 && dst_idx < sc_shuf_end) {
          IdxT elem = dst_idx;
          IdxT plane = 0;
          if (sw_shift == 2 && elem >= two_sc_elems) { elem -= two_sc_elems; plane += 2; }
          if (elem >= n_sc_elems) { elem -= n_sc_elems; plane += 1; }
          flat_sc = (elem << sw_shift) | plane;
        }
        const IdxT blk = flat_sc / sc_b;
        const IdxT off = flat_sc - blk * sc_b;
        src_idx = blk * blk_b + c_b + off;
      } else if (dst_idx < rem_off) {
        const IdxT flat_pay = dst_idx - total_sc;
        const IdxT blk = flat_pay / c_b;
        const IdxT off = flat_pay - blk * c_b;
        src_idx = blk * blk_b + off;
      }
      dst[dst_idx] = src[src_idx];
    }
  }
}

template <typename IdxT>
__device__ __forceinline__ void transform_dec_impl(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    IdxT byte_len,
    uint8_t kind,
    uint8_t scale_w,
    uint16_t cols,
    uint16_t block_bytes) {
  const IdxT stride = static_cast<IdxT>(gridDim.x) * static_cast<IdxT>(blockDim.x);
  IdxT dst_idx = static_cast<IdxT>(blockIdx.x) * static_cast<IdxT>(blockDim.x) +
                 static_cast<IdxT>(threadIdx.x);

  if (kind == static_cast<uint8_t>(SpanKind::Bytes)) {
    if (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
      const IdxT n_vec = byte_len >> 4;
      const uint4* src_v = reinterpret_cast<const uint4*>(src);
      uint4* dst_v = reinterpret_cast<uint4*>(dst);
      for (IdxT vi = dst_idx; vi < n_vec; vi += stride) {
        dst_v[vi] = src_v[vi];
      }
      const IdxT tail_base = n_vec << 4;
      for (IdxT ti = tail_base + dst_idx; ti < byte_len; ti += stride) {
        dst[ti] = src[ti];
      }
    } else {
      for (; dst_idx < byte_len; dst_idx += stride) {
        dst[dst_idx] = src[dst_idx];
      }
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2) ||
      kind == static_cast<uint8_t>(SpanKind::ByteShuffle4)) {
    const IdxT shift = (kind == static_cast<uint8_t>(SpanKind::ByteShuffle2))
                           ? static_cast<IdxT>(1)
                           : static_cast<IdxT>(2);
    const IdxT mask = (static_cast<IdxT>(1) << shift) - static_cast<IdxT>(1);
    const IdxT n_elems = byte_len >> shift;
    const IdxT shuf_end = n_elems << shift;
    for (; dst_idx < byte_len; dst_idx += stride) {
      IdxT src_idx = dst_idx;
      if (dst_idx < shuf_end) {
        const IdxT elem  = dst_idx >> shift;
        const IdxT plane = dst_idx & mask;
        src_idx = plane * n_elems + elem;
      }
      dst[dst_idx] = src[src_idx];
    }
    return;
  }

  if (kind == static_cast<uint8_t>(SpanKind::PageSplit)) {
    const IdxT blk_b = static_cast<IdxT>(block_bytes);
    const IdxT c_b   = static_cast<IdxT>(cols);
    const IdxT sc_b  = blk_b - c_b;
    const IdxT n_blk = byte_len / blk_b;
    const IdxT total_sc = n_blk * sc_b;
    const IdxT rem_off  = n_blk * blk_b;
    const IdxT sw_shift = (scale_w == 2u) ? static_cast<IdxT>(1)
                        : ((scale_w == 4u) ? static_cast<IdxT>(2) : static_cast<IdxT>(0));
    const IdxT sw_mask  = (static_cast<IdxT>(1) << sw_shift) - static_cast<IdxT>(1);
    const IdxT n_sc_elems = total_sc >> sw_shift;
    const IdxT sc_shuf_end = n_sc_elems << sw_shift;

    for (; dst_idx < byte_len; dst_idx += stride) {
      IdxT src_idx = dst_idx;
      if (dst_idx < rem_off) {
        const IdxT blk = dst_idx / blk_b;
        const IdxT off = dst_idx - blk * blk_b;
        if (off < c_b) {
          src_idx = total_sc + blk * c_b + off;
        } else {
          const IdxT flat_sc = blk * sc_b + (off - c_b);
          if (sw_shift != 0 && flat_sc < sc_shuf_end) {
            const IdxT elem  = flat_sc >> sw_shift;
            const IdxT plane = flat_sc & sw_mask;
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

__global__ __launch_bounds__(256, 1) void k_ntlk_transform_enc(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    uint64_t byte_len,
    uint8_t kind,
    uint8_t scale_w,
    uint16_t cols,
    uint16_t block_bytes) {
  if (byte_len <= 0xE0000000ull) {
    transform_enc_impl<uint32_t>(
        src, dst, static_cast<uint32_t>(byte_len), kind, scale_w, cols, block_bytes);
  } else {
    transform_enc_impl<uint64_t>(
        src, dst, byte_len, kind, scale_w, cols, block_bytes);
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
  if (byte_len <= 0xE0000000ull) {
    transform_dec_impl<uint32_t>(
        src, dst, static_cast<uint32_t>(byte_len), kind, scale_w, cols, block_bytes);
  } else {
    transform_dec_impl<uint64_t>(
        src, dst, byte_len, kind, scale_w, cols, block_bytes);
  }
}

// =============================================================================
// 4. 32-Way Warp-Interleaved 12-Bit Static rANS Kernels (64-Thread CTAs),
//    0 B STACK / LOCAL
// =============================================================================

__global__ __launch_bounds__(64, 4) void k_ntlk_rans32_enc(
    const uint8_t* __restrict__ d_low,
    uint32_t low_bytes,
    uint32_t c_base,
    uint8_t* __restrict__ d_chunk_out_slots,
    uint16_t* __restrict__ d_rans_rev_scratch,
    uint32_t* __restrict__ d_wave_chunk_words) {
  // Two warp-private packed uint16_t histograms (1 KiB SMEM total).
  // Each warp visits at most 32768 bytes per 64 KiB chunk (< 65536), so
  // 16-bit counters never overflow or carry between low/high halves.
  __shared__ uint32_t s_whist_packed[2][128];
  __shared__ uint16_t s_freq[256];
  __shared__ uint16_t s_cdf[256];
  __shared__ int32_t  s_deficit[256];
  __shared__ uint32_t s_rcp_m[256];
  __shared__ uint8_t  s_rcp_sh1[256];
  __shared__ uint8_t  s_rcp_sh2[256];
  __shared__ uint8_t  s_active_syms[256];
  __shared__ uint32_t s_states[kRansLanes];
  __shared__ int32_t  s_red_val[2];
  __shared__ uint32_t s_red_idx[2];
  __shared__ uint32_t s_active;
  __shared__ uint32_t s_sum_f;
  __shared__ uint8_t  s_single_sym;
  __shared__ uint32_t s_w_cursor;
  __shared__ uint32_t s_overflow;

  const uint32_t c_local = blockIdx.x;
  const uint32_t c_global = c_base + c_local;
  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t c_off = c_global * kChunkBytes;
  const uint32_t rem = low_bytes - c_off;
  const uint32_t chunk_len = (rem < kChunkBytes) ? rem : kChunkBytes;

  const uint8_t* chunk_in = d_low + c_off;
  uint8_t* chunk_out = d_chunk_out_slots + static_cast<size_t>(c_local) * kChunkBytes;
  uint16_t* rev_words = d_rans_rev_scratch + static_cast<size_t>(c_local) * (kChunkBytes / 2u);

  for (uint32_t i = tid; i < 128u; i += 64u) {
    s_whist_packed[0][i] = 0u;
    s_whist_packed[1][i] = 0u;
  }
  __syncthreads();

  for (uint32_t base = 0u; base < chunk_len; base += 64u) {
    const uint32_t i = base + tid;
    const bool valid = (i < chunk_len);
    const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, valid);
    if (valid) {
      const uint32_t sym = static_cast<uint32_t>(chunk_in[i]);
      const uint32_t peers = __match_any_sync(valid_mask, sym);
      const uint32_t leader = static_cast<uint32_t>(__ffs(static_cast<int>(peers)) - 1);
      if (lane == leader) {
        const uint32_t cnt = static_cast<uint32_t>(__popc(peers));
        atomicAdd(&s_whist_packed[warp][sym & 127u], cnt << ((sym >> 7) << 4));
      }
    }
  }
  __syncthreads();

  for (uint32_t s = tid; s < 256u; s += 64u) {
    const uint32_t shift = (s >> 7) << 4;
    const uint32_t h = ((s_whist_packed[0][s & 127u] >> shift) & 0xFFFFu) +
                       ((s_whist_packed[1][s & 127u] >> shift) & 0xFFFFu);
    if (h == 0u) {
      s_freq[s] = 0u;
      s_deficit[s] = 0;
    } else {
      const uint32_t num = h * kProbScale;
      uint32_t q = num / chunk_len;
      if (q == 0u) q = 1u;
      s_freq[s] = static_cast<uint16_t>(q);
      s_deficit[s] = static_cast<int32_t>(num) - static_cast<int32_t>(q * chunk_len);
    }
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
      d_wave_chunk_words[c_local] = 2u;
    }
    return;
  }
  if (chunk_len <= kSmallChunkRawMax) {
    for (uint32_t i = tid; i < chunk_len; i += 64u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) {
      d_wave_chunk_words[c_local] = kChunkRawFlag | chunk_len;
    }
    return;
  }

  while (s_sum_f < kProbScale) {
    int32_t val = -2147483647 - 1;
    uint32_t idx = 256u;
    for (uint32_t s = tid; s < 256u; s += 64u) {
      if (s_freq[s] > 0u) {
        const int32_t dv = s_deficit[s];
        if (idx >= 256u || dv > val || (dv == val && s < idx)) {
          val = dv;
          idx = s;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const int32_t o_val = __shfl_down_sync(0xFFFFFFFFu, val, off);
      const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, idx, off);
      if (o_idx < 256u && (idx >= 256u || o_val > val || (o_val == val && o_idx < idx))) {
        val = o_val;
        idx = o_idx;
      }
    }
    if (lane == 0u) {
      s_red_val[warp] = val;
      s_red_idx[warp] = idx;
    }
    __syncthreads();
    if (tid == 0u) {
      int32_t bval = s_red_val[0];
      uint32_t bidx = s_red_idx[0];
      const int32_t wv = s_red_val[1];
      const uint32_t wi = s_red_idx[1];
      if (wi < 256u && (bidx >= 256u || wv > bval || (wv == bval && wi < bidx))) {
        bval = wv;
        bidx = wi;
      }
      s_freq[bidx] += 1u;
      s_deficit[bidx] -= static_cast<int32_t>(chunk_len);
      s_sum_f += 1u;
    }
    __syncthreads();
  }

  while (s_sum_f > kProbScale) {
    int32_t val = 2147483647;
    uint32_t idx = 256u;
    for (uint32_t s = tid; s < 256u; s += 64u) {
      if (s_freq[s] > 1u) {
        const int32_t dv = s_deficit[s];
        if (idx >= 256u || dv < val || (dv == val && s < idx)) {
          val = dv;
          idx = s;
        }
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const int32_t o_val = __shfl_down_sync(0xFFFFFFFFu, val, off);
      const uint32_t o_idx = __shfl_down_sync(0xFFFFFFFFu, idx, off);
      if (o_idx < 256u && (idx >= 256u || o_val < val || (o_val == val && o_idx < idx))) {
        val = o_val;
        idx = o_idx;
      }
    }
    if (lane == 0u) {
      s_red_val[warp] = val;
      s_red_idx[warp] = idx;
    }
    __syncthreads();
    if (tid == 0u) {
      int32_t bval = s_red_val[0];
      uint32_t bidx = s_red_idx[0];
      const int32_t wv = s_red_val[1];
      const uint32_t wi = s_red_idx[1];
      if (wi < 256u && (bidx >= 256u || wv < bval || (wv == bval && wi < bidx))) {
        bval = wv;
        bidx = wi;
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
  for (uint32_t s = tid; s < 256u; s += 64u) {
    const uint32_t f = s_freq[s];
    if (f <= 1u) {
      s_rcp_m[s]   = 0u;
      s_rcp_sh1[s] = 0u;
      s_rcp_sh2[s] = 0u;
    } else {
      const uint32_t l = 32u - static_cast<uint32_t>(__clz(static_cast<int>(f - 1u)));
      const uint64_t num = (1ull << 32) * ((1ull << l) - static_cast<uint64_t>(f));
      s_rcp_m[s]   = static_cast<uint32_t>((num / static_cast<uint64_t>(f)) + 1ull);
      s_rcp_sh1[s] = 1u;
      s_rcp_sh2[s] = static_cast<uint8_t>(l - 1u);
    }
  }
  __syncthreads();

  const uint32_t active = s_active;
  const uint32_t table_bytes =
      (active <= kSparseMaxActive) ? (2u + active + (active * 3u + 1u) / 2u) : 385u;
  const uint32_t fixed_overhead = table_bytes + kRansLanes * 4u;
  if (fixed_overhead >= chunk_len) {
    for (uint32_t i = tid; i < chunk_len; i += 64u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) d_wave_chunk_words[c_local] = kChunkRawFlag | chunk_len;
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
    for (uint32_t i = tid; i < chunk_len; i += 64u) {
      chunk_out[i] = chunk_in[i];
    }
    if (tid == 0u) d_wave_chunk_words[c_local] = kChunkRawFlag | chunk_len;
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
    d_wave_chunk_words[c_local] = total_chunk_bytes;
  }
  if (tid < kRansLanes) {
    write_u32_le_dev(chunk_out + table_bytes + tid * 4u, s_states[tid]);
  }
  uint8_t* w_dst = chunk_out + fixed_overhead;
  for (uint32_t i = tid; i < nw; i += 64u) {
    write_u16_le_dev(w_dst + i * 2u, rev_words[s_w_cursor + i]);
  }
}

__global__ __launch_bounds__(64, 4) void k_ntlk_rans32_dec(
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
    for (uint32_t i = tid; i < chunk_len; i += 64u) {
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
    const uint32_t sym4 = static_cast<uint32_t>(sym) * 0x01010101u;
    const uint32_t n_u32 = chunk_len >> 2;
    uint32_t* out_u32 = reinterpret_cast<uint32_t*>(out);
    for (uint32_t i = tid; i < n_u32; i += 64u) {
      out_u32[i] = sym4;
    }
    const uint32_t tail = n_u32 << 2;
    for (uint32_t i = tail + tid; i < chunk_len; i += 64u) {
      out[i] = sym;
    }
    return;
  }

  for (uint32_t s = tid; s < 256u; s += 64u) {
    s_freq[s] = 0u;
  }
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

  // Both warps (64 threads) cooperate on building s_lut[4096]: 1 binary search
  // followed by a 64-slot linear advance per thread.
  const uint32_t lut_base = tid * 64u;
  uint32_t lo = 0u;
  uint32_t hi = 256u;
  while (lo + 1u < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (s_cdf[mid] <= lut_base) lo = mid;
    else hi = mid;
  }
  uint32_t cur_sym = lo;
  for (uint32_t j = 0u; j < 64u; ++j) {
    const uint32_t slot = lut_base + j;
    while (s_cdf[cur_sym + 1u] <= slot) ++cur_sym;
    s_lut[slot] = static_cast<uint8_t>(cur_sym);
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
// 5. Wave Prefix-Scan & Compact Copy Kernels (Wave Scratch -> Packed Output)
//    0 B STACK / LOCAL
// =============================================================================

__global__ __launch_bounds__(256, 1) void k_ntlk_wave_scan_chunks(
    const uint32_t* __restrict__ d_wave_chunk_words,
    uint32_t count,
    uint32_t* __restrict__ d_chunk_cursor,
    uint32_t* __restrict__ d_wave_chunk_offsets) {
  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_base_off;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  if (tid == 0u) s_base_off = *d_chunk_cursor;

  const uint32_t len = (tid < count) ? (d_wave_chunk_words[tid] & 0x7FFFFFFFu) : 0u;
  uint32_t v = len;
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += prev;
  }
  if (lane == 31u) s_warp_sums[warp] = v;
  __syncthreads();

  if (tid == 0u) {
    uint32_t acc = s_base_off;
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t ws = s_warp_sums[w];
      s_warp_sums[w] = acc;
      acc += ws;
    }
    *d_chunk_cursor = acc;
  }
  __syncthreads();

  if (tid < count) {
    d_wave_chunk_offsets[tid] = s_warp_sums[warp] + (v - len);
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_wave_scan_mat_lanes(
    const uint16_t* __restrict__ d_wave_mat_lane_u32s,
    uint32_t num_mats_wave,
    uint32_t* __restrict__ d_mat_cursor,
    uint32_t* __restrict__ d_wave_mat_lane_byte_offs) {
  __shared__ uint32_t s_warp_sums[8];
  __shared__ uint32_t s_base_off;

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid >> 5;
  const uint32_t lane = tid & 31u;
  if (tid == 0u) s_base_off = *d_mat_cursor;

  uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  if (tid < num_mats_wave) {
    const uint32_t base = tid * 4u;
    b0 = static_cast<uint32_t>(d_wave_mat_lane_u32s[base + 0u]) * 4u;
    b1 = static_cast<uint32_t>(d_wave_mat_lane_u32s[base + 1u]) * 4u;
    b2 = static_cast<uint32_t>(d_wave_mat_lane_u32s[base + 2u]) * 4u;
    b3 = static_cast<uint32_t>(d_wave_mat_lane_u32s[base + 3u]) * 4u;
  }
  const uint32_t m_sum = b0 + b1 + b2 + b3;
  uint32_t v = m_sum;
  for (int off = 1; off < 32; off <<= 1) {
    const uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, v, off);
    if (lane >= static_cast<uint32_t>(off)) v += prev;
  }
  if (lane == 31u) s_warp_sums[warp] = v;
  __syncthreads();

  if (tid == 0u) {
    uint32_t acc = s_base_off;
    for (uint32_t w = 0u; w < 8u; ++w) {
      const uint32_t ws = s_warp_sums[w];
      s_warp_sums[w] = acc;
      acc += ws;
    }
    *d_mat_cursor = acc;
  }
  __syncthreads();

  if (tid < num_mats_wave) {
    const uint32_t base = tid * 4u;
    const uint32_t m_off = s_warp_sums[warp] + (v - m_sum);
    d_wave_mat_lane_byte_offs[base + 0u] = m_off;
    d_wave_mat_lane_byte_offs[base + 1u] = m_off + b0;
    d_wave_mat_lane_byte_offs[base + 2u] = m_off + b0 + b1;
    d_wave_mat_lane_byte_offs[base + 3u] = m_off + b0 + b1 + b2;
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_compact_chunks(
    const uint8_t* __restrict__ d_chunk_slots,
    const uint32_t* __restrict__ d_wave_chunk_words,
    const uint32_t* __restrict__ d_wave_chunk_offsets,
    uint8_t* __restrict__ d_out_blob) {
  const uint32_t c = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t len = d_wave_chunk_words[c] & 0x7FFFFFFFu;
  const uint8_t* src = d_chunk_slots + static_cast<size_t>(c) * kChunkBytes;
  uint8_t* dst = d_out_blob + d_wave_chunk_offsets[c];
  for (uint32_t i = tid; i < len; i += 256u) {
    dst[i] = src[i];
  }
}

__global__ __launch_bounds__(256, 1) void k_ntlk_compact_mat_lanes(
    const uint32_t* __restrict__ d_mat_staging_u32,
    const uint16_t* __restrict__ d_wave_mat_lane_u32s,
    const uint32_t* __restrict__ d_wave_mat_lane_byte_offs,
    uint8_t* __restrict__ d_out_blob) {
  const uint32_t idx = blockIdx.x;  // local_m * 4 + lane
  const uint32_t m = idx >> 2;
  const uint32_t l = idx & 3u;
  const uint32_t tid = threadIdx.x;
  const uint32_t n_u32 = d_wave_mat_lane_u32s[idx];
  const uint32_t* src = d_mat_staging_u32
                        + static_cast<size_t>(m) * (4u * kMaxLaneU32sF32)
                        + static_cast<size_t>(l) * kMaxLaneU32sF32;
  uint8_t* dst = d_out_blob + d_wave_mat_lane_byte_offs[idx];
  for (uint32_t wi = tid; wi < n_u32; wi += 256u) {
    write_u32_le_dev(dst + static_cast<size_t>(wi) * 4u, src[wi]);
  }
}

// =============================================================================
// 6. Coalesced IEEE 802.3 CRC32 Chunk + GF(2) Combine Kernels, 0 B STACK / LOCAL
// =============================================================================

__device__ __forceinline__ uint32_t crc32_word_smem(uint32_t crc, uint32_t w,
                                                    const uint32_t* s_tbl) {
  crc = s_tbl[(crc ^ ( w        & 0xFFu)) & 0xFFu] ^ (crc >> 8);
  crc = s_tbl[(crc ^ ((w >>  8) & 0xFFu)) & 0xFFu] ^ (crc >> 8);
  crc = s_tbl[(crc ^ ((w >> 16) & 0xFFu)) & 0xFFu] ^ (crc >> 8);
  crc = s_tbl[(crc ^ ( w >> 24         )) & 0xFFu] ^ (crc >> 8);
  return crc;
}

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

__device__ __forceinline__ uint32_t gf2_nibble_times_smem(const uint32_t s_m[8][16], uint32_t vec) {
  return s_m[0][ vec        & 0xFu] ^
         s_m[1][(vec >>  4) & 0xFu] ^
         s_m[2][(vec >>  8) & 0xFu] ^
         s_m[3][(vec >> 12) & 0xFu] ^
         s_m[4][(vec >> 16) & 0xFu] ^
         s_m[5][(vec >> 20) & 0xFu] ^
         s_m[6][(vec >> 24) & 0xFu] ^
         s_m[7][(vec >> 28) & 0xFu];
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
  __shared__ uint4    s_tile_v4[256];  // 4096 B coalesced staging tile
  __shared__ uint32_t s_tbl[256];
  __shared__ uint32_t s_crc[256];
  __shared__ uint32_t s_len[256];
  __shared__ uint32_t s_m4k[8][16];
  __shared__ uint32_t s_mat[32];
  __shared__ uint32_t s_mat_4k[32];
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
    // Precompute M_16 in s_mat and M_4096 = M_16^(2^8) in s_mat_4k + nibble table s_m4k.
    if (tid == 0u) {
      gf2_build_len_matrix_smem(16u, s_mat, s_odd, s_even);
    }
    __syncthreads();
    if (tid < 32u) {
      s_mat_4k[tid] = s_mat[tid];
    }
    __syncthreads();
    for (int sq = 0; sq < 8; ++sq) {
      if (tid < 32u) {
        s_odd[tid] = gf2_matrix_times_smem(s_mat_4k, s_mat_4k[tid]);
      }
      __syncthreads();
      if (tid < 32u) {
        s_mat_4k[tid] = s_odd[tid];
      }
      __syncthreads();
    }
    if (tid < 128u) {
      const uint32_t nib = tid >> 4;
      const uint32_t val = tid & 15u;
      uint32_t r = 0u;
      if (val & 1u) r ^= s_mat_4k[nib * 4u + 0u];
      if (val & 2u) r ^= s_mat_4k[nib * 4u + 1u];
      if (val & 4u) r ^= s_mat_4k[nib * 4u + 2u];
      if (val & 8u) r ^= s_mat_4k[nib * 4u + 3u];
      s_m4k[nib][val] = r;
    }
    __syncthreads();

    uint8_t* s_tile = reinterpret_cast<uint8_t*>(s_tile_v4);
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_data) & 15u) == 0u);
    uint32_t acc = 0u;

    for (uint32_t t = 0u; t < 16u; ++t) {
      const uint8_t* tile_ptr = d_data + blk_start + static_cast<uint64_t>(t) * 4096u;
      uint4 v;
      if (aligned16) {
        v = reinterpret_cast<const uint4*>(tile_ptr)[tid];
      } else {
        for (uint32_t k = 0u; k < 16u; ++k) {
          s_tile[k * 256u + tid] = tile_ptr[k * 256u + tid];
        }
        __syncthreads();
        v = s_tile_v4[tid];
        __syncthreads();
      }
      uint32_t crc = 0xFFFFFFFFu;
      crc = crc32_word_smem(crc, v.x, s_tbl);
      crc = crc32_word_smem(crc, v.y, s_tbl);
      crc = crc32_word_smem(crc, v.z, s_tbl);
      crc = crc32_word_smem(crc, v.w, s_tbl);
      const uint32_t c_ti = crc ^ 0xFFFFFFFFu;
      acc = (t == 0u) ? c_ti : (gf2_nibble_times_smem(s_m4k, acc) ^ c_ti);
    }

    s_crc[tid] = acc;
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
  __shared__ uint32_t s_m64k[8][16];

  const uint32_t tid = threadIdx.x;
  if (total_len == 0u || num_blocks == 0u) {
    if (tid == 0u) d_out_crc[0] = 0u;
    return;
  }
  if (num_blocks == 1u) {
    if (tid == 0u) d_out_crc[0] = d_block_crcs[0];
    return;
  }

  if (tid == 0u) {
    gf2_build_len_matrix_smem(kChunkBytes, s_mat_64k, s_odd, s_even);
  }
  __syncthreads();
  if (tid < 128u) {
    const uint32_t nib = tid >> 4;
    const uint32_t val = tid & 15u;
    uint32_t r = 0u;
    if (val & 1u) r ^= s_mat_64k[nib * 4u + 0u];
    if (val & 2u) r ^= s_mat_64k[nib * 4u + 1u];
    if (val & 4u) r ^= s_mat_64k[nib * 4u + 2u];
    if (val & 8u) r ^= s_mat_64k[nib * 4u + 3u];
    s_m64k[nib][val] = r;
  }
  __syncthreads();
  if (tid != 0u) return;

  uint32_t acc = d_block_crcs[0];
  for (uint32_t b = 1u; b + 1u < num_blocks; ++b) {
    acc = gf2_nibble_times_smem(s_m64k, acc) ^ d_block_crcs[b];
  }
  const uint64_t last_len = total_len - static_cast<uint64_t>(num_blocks - 1u) * kChunkBytes;
  if (last_len == kChunkBytes) {
    acc = gf2_nibble_times_smem(s_m64k, acc) ^ d_block_crcs[num_blocks - 1u];
  } else {
    acc = gf2_crc32_combine_smem(acc, d_block_crcs[num_blocks - 1u], last_len, s_odd, s_even);
  }
  d_out_crc[0] = acc;
}

// =============================================================================
// Bounded Wave-Streamed Lazy GPU Workspace Pimpl Implementation
// =============================================================================

static constexpr size_t   kMaxGpuPayloadBytes = 512ULL << 20;  // 512 MiB single-call GPU cap
static constexpr uint32_t kMatWave            = 256u;          // <= 16 MiB seq_res + 15.5 MiB staging
static constexpr uint32_t kChunkWave          = 256u;          // <= 16 MiB slots + 16 MiB rANS rev

struct DeviceScalars {
  uint32_t orig_crc;
  uint32_t chunks_crc;
  uint32_t mats_crc;
  uint32_t err_flag;
  uint32_t chunk_cursor;
  uint32_t mat_cursor;
  uint32_t pad0;
  uint32_t pad1;
};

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

struct PinnedBuf {
  void*  ptr = nullptr;
  size_t cap = 0u;

  void release() {
    if (ptr != nullptr) {
      (void)cudaFreeHost(ptr);
      ptr = nullptr;
      cap = 0u;
    }
  }

  bool ensure(size_t need) {
    if (need == 0u) return true;
    if (cap >= need && ptr != nullptr) return true;
    release();
    const size_t alloc_sz = (need + 4095u) & ~static_cast<size_t>(4095u);
    if (cudaHostAlloc(&ptr, alloc_sz, cudaHostAllocDefault) != cudaSuccess) {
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

  // Device buffers
  DevBuf d_raw_stage;
  DevBuf d_low_buf;
  DevBuf d_wave_scratch;  // Shared bounded wave scratch (<= 32 MiB)
  DevBuf d_chunk_words;
  DevBuf d_chunk_offs;
  DevBuf d_comp_buf;      // Compacted mat_lanes on encode; chunk_blob + mat_blob on decode
  DevBuf d_mat_raw_offs;
  DevBuf d_mat_is_bf16;
  DevBuf d_mat_bad;
  DevBuf d_mat_lane_u32s;
  DevBuf d_mat_lane_byte_offs;
  DevBuf d_crc_blocks;
  DevBuf d_scalars;

  // Reusable pinned host metadata buffers (zero per-call pageable heap churn)
  PinnedBuf h_scalars;
  PinnedBuf h_hdr_stage;
  PinnedBuf h_chunk_words;
  PinnedBuf h_chunk_offs;
  PinnedBuf h_mat_raw_offs;
  PinnedBuf h_mat_is_bf16;
  PinnedBuf h_mat_lane_u32s;
  PinnedBuf h_mat_lane_byte_offs;
  std::vector<NeutrSpanDesc> h_descs;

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
    d_wave_scratch.release();
    d_chunk_words.release();
    d_chunk_offs.release();
    d_comp_buf.release();
    d_mat_raw_offs.release();
    d_mat_is_bf16.release();
    d_mat_bad.release();
    d_mat_lane_u32s.release();
    d_mat_lane_byte_offs.release();
    d_crc_blocks.release();
    d_scalars.release();

    h_scalars.release();
    h_hdr_stage.release();
    h_chunk_words.release();
    h_chunk_offs.release();
    h_mat_raw_offs.release();
    h_mat_is_bf16.release();
    h_mat_lane_u32s.release();
    h_mat_lane_byte_offs.release();
    h_descs.clear();
    h_descs.shrink_to_fit();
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

  // Enqueues async GPU CRC32 into `d_out_crc`. Caller must pre-size `d_crc_blocks`
  // for at least `(len + kChunkBytes - 1) / kChunkBytes` uint32_t entries before calling.
  void enqueue_crc32_gpu(const uint8_t* d_ptr, uint64_t len, uint32_t* d_out_crc) {
    cudaStream_t s = green_ctx.codec_stream;
    if (len == 0u) {
      (void)cudaMemsetAsync(d_out_crc, 0, sizeof(uint32_t), s);
      return;
    }
    const uint32_t n_blocks = static_cast<uint32_t>((len + kChunkBytes - 1u) / kChunkBytes);
    k_ntlk_crc32_chunk<<<n_blocks, 256, 0, s>>>(
        d_ptr, len, static_cast<uint32_t*>(d_crc_blocks.ptr));
    k_ntlk_crc32_combine<<<1, 256, 0, s>>>(
        static_cast<const uint32_t*>(d_crc_blocks.ptr), n_blocks, len, d_out_crc);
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

    const uint32_t low_bytes = static_cast<uint32_t>(layout.total_low_bytes);
    const uint32_t num_chunks =
        (low_bytes == 0u)
            ? 0u
            : static_cast<uint32_t>((static_cast<uint64_t>(low_bytes) + kChunkBytes - 1u) / kChunkBytes);
    const uint32_t num_mats = layout.num_mats;

    // Pre-size all device and pinned host buffers up front so no buffer is ever
    // reallocated while kernels or async copies are in flight on `s`.
    const uint32_t raw_crc_blocks = static_cast<uint32_t>(
        (static_cast<uint64_t>(raw_bytes) + kChunkBytes - 1u) / kChunkBytes);
    const uint32_t mat_wave_cap = (num_mats > 0u) ? std::min<uint32_t>(num_mats, kMatWave) : 0u;
    const size_t mat_seq_res_bytes =
        static_cast<size_t>(mat_wave_cap) * kMatElems * sizeof(uint32_t);
    const size_t mat_staging_off = (mat_seq_res_bytes + 4095u) & ~static_cast<size_t>(4095u);
    const size_t mat_staging_bytes =
        static_cast<size_t>(mat_wave_cap) * 4u * kMaxLaneU32sF32 * sizeof(uint32_t);
    const size_t mat_wave_total = (num_mats > 0u) ? (mat_staging_off + mat_staging_bytes) : 0u;

    const uint32_t chunk_wave_cap = (num_chunks > 0u) ? std::min<uint32_t>(num_chunks, kChunkWave) : 0u;
    const size_t chunk_slots_bytes = static_cast<size_t>(chunk_wave_cap) * kChunkBytes;
    const size_t rans_rev_off = (chunk_slots_bytes + 4095u) & ~static_cast<size_t>(4095u);
    const size_t rans_rev_bytes =
        static_cast<size_t>(chunk_wave_cap) * (kChunkBytes / 2u) * sizeof(uint16_t);
    const size_t chunk_wave_total = (num_chunks > 0u) ? (rans_rev_off + rans_rev_bytes) : 0u;
    const size_t wave_scratch_bytes = std::max<size_t>(mat_wave_total, chunk_wave_total);

    size_t max_mat_blob_bytes = 0u;
    if (num_mats > 0u) {
      if (!h_mat_raw_offs.ensure(static_cast<size_t>(num_mats) * sizeof(uint64_t)) ||
          !h_mat_is_bf16.ensure(num_mats) ||
          !h_mat_lane_u32s.ensure(static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t))) {
        return fail_gpu_sync();
      }
      uint64_t* hm_offs = static_cast<uint64_t*>(h_mat_raw_offs.ptr);
      uint8_t*  hm_bf16 = static_cast<uint8_t*>(h_mat_is_bf16.ptr);
      uint32_t  m_idx   = 0u;
      for (uint32_t i = 0u; i < ndescs; ++i) {
        const SpanKind k = static_cast<SpanKind>(descs[i].kind);
        if (k == SpanKind::MatrixF32_128) {
          const uint32_t cnt = static_cast<uint32_t>(descs[i].byte_len / kMatF32RawBytes);
          max_mat_blob_bytes += static_cast<size_t>(cnt) * 4u * kMaxLaneU32sF32 * 4u;
          for (uint32_t j = 0u; j < cnt; ++j) {
            hm_offs[m_idx] = descs[i].byte_offset + static_cast<uint64_t>(j) * kMatF32RawBytes;
            hm_bf16[m_idx] = 0u;
            ++m_idx;
          }
        } else if (k == SpanKind::MatrixBF16_128) {
          const uint32_t cnt = static_cast<uint32_t>(descs[i].byte_len / kMatBf16RawBytes);
          max_mat_blob_bytes += static_cast<size_t>(cnt) * 4u * kMaxLaneU32sBf16 * 4u;
          for (uint32_t j = 0u; j < cnt; ++j) {
            hm_offs[m_idx] = descs[i].byte_offset + static_cast<uint64_t>(j) * kMatBf16RawBytes;
            hm_bf16[m_idx] = 1u;
            ++m_idx;
          }
        }
      }
    }

    if (!d_scalars.ensure(sizeof(DeviceScalars)) ||
        !h_scalars.ensure(sizeof(DeviceScalars)) ||
        !d_crc_blocks.ensure(static_cast<size_t>(raw_crc_blocks) * sizeof(uint32_t)) ||
        (low_bytes > 0u && !d_low_buf.ensure(low_bytes)) ||
        (wave_scratch_bytes > 0u && !d_wave_scratch.ensure(wave_scratch_bytes)) ||
        (num_chunks > 0u &&
         (!d_chunk_words.ensure(static_cast<size_t>(num_chunks) * sizeof(uint32_t)) ||
          !d_chunk_offs.ensure(static_cast<size_t>(chunk_wave_cap) * sizeof(uint32_t)) ||
          !h_chunk_words.ensure(static_cast<size_t>(num_chunks) * sizeof(uint32_t)))) ||
        (num_mats > 0u &&
         (!d_mat_raw_offs.ensure(static_cast<size_t>(num_mats) * sizeof(uint64_t)) ||
          !d_mat_is_bf16.ensure(num_mats) ||
          !d_mat_lane_u32s.ensure(static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t)) ||
          !d_mat_lane_byte_offs.ensure(static_cast<size_t>(mat_wave_cap) * 4u * sizeof(uint32_t)) ||
          !d_comp_buf.ensure(max_mat_blob_bytes)))) {
      return fail_gpu_sync();
    }

    auto* d_sc = static_cast<DeviceScalars*>(d_scalars.ptr);
    auto* h_sc = static_cast<DeviceScalars*>(h_scalars.ptr);
    if (cudaMemsetAsync(d_sc, 0, sizeof(DeviceScalars), s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    // 0. Enqueue async GPU CRC32 of raw payload (no sync barrier yet).
    enqueue_crc32_gpu(d_raw, static_cast<uint64_t>(raw_bytes), &d_sc->orig_crc);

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

    // 2. Encode 128x128 FP32 / BF16 matrices in bounded waves of kMatWave (= 256):
    //    writes [piv_r, piv_c, widths] into d_low_buf[non_mat_low_bytes..] and
    //    compacts 4-lane bitstreams directly into d_comp_buf with zero host syncs.
    if (num_mats > 0u) {
      if (cudaMemcpyAsync(d_mat_raw_offs.ptr, h_mat_raw_offs.ptr,
                          static_cast<size_t>(num_mats) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_is_bf16.ptr, h_mat_is_bf16.ptr,
                          num_mats, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      const uint8_t* hm_bf16 = static_cast<const uint8_t*>(h_mat_is_bf16.ptr);
      uint8_t* d_mat_meta_base = static_cast<uint8_t*>(d_low_buf.ptr) + layout.non_mat_low_bytes;
      uint32_t* d_wave_seq_res = static_cast<uint32_t*>(d_wave_scratch.ptr);
      uint32_t* d_wave_staging_u32 =
          reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(d_wave_scratch.ptr) + mat_staging_off);

      for (uint32_t m_base = 0u; m_base < num_mats; m_base += kMatWave) {
        const uint32_t w_cnt = std::min<uint32_t>(kMatWave, num_mats - m_base);
        uint32_t local_cur = 0u;
        while (local_cur < w_cnt) {
          const uint8_t bf = hm_bf16[m_base + local_cur];
          uint32_t local_end = local_cur + 1u;
          while (local_end < w_cnt && hm_bf16[m_base + local_end] == bf) ++local_end;
          const uint32_t run_cnt = local_end - local_cur;
          const uint64_t* run_offs =
              static_cast<const uint64_t*>(d_mat_raw_offs.ptr) + (m_base + local_cur);
          uint8_t* run_meta =
              d_mat_meta_base + static_cast<size_t>(m_base + local_cur) * kMatMetaLowBytes;
          uint32_t* run_res = d_wave_seq_res + static_cast<size_t>(local_cur) * kMatElems;
          if (bf != 0u) {
            k_ntlk_predict_bf16_128_enc<<<run_cnt, 256, 65536, s>>>(d_raw, run_offs, run_meta, run_res);
          } else {
            k_ntlk_predict_f32_128_enc<<<run_cnt, 256, 65536, s>>>(d_raw, run_offs, run_meta, run_res);
          }
          local_cur = local_end;
        }

        uint16_t* wave_lane_u32s =
            static_cast<uint16_t*>(d_mat_lane_u32s.ptr) + static_cast<size_t>(m_base) * 4u;
        k_ntlk_pack_4lane<<<w_cnt, 128, 0, s>>>(
            d_wave_seq_res,
            static_cast<const uint8_t*>(d_mat_is_bf16.ptr) + m_base,
            d_mat_meta_base + static_cast<size_t>(m_base) * kMatMetaLowBytes,
            d_wave_staging_u32,
            wave_lane_u32s);

        k_ntlk_wave_scan_mat_lanes<<<1, 256, 0, s>>>(
            wave_lane_u32s,
            w_cnt,
            &d_sc->mat_cursor,
            static_cast<uint32_t*>(d_mat_lane_byte_offs.ptr));

        k_ntlk_compact_mat_lanes<<<w_cnt * 4u, 256, 0, s>>>(
            d_wave_staging_u32,
            wave_lane_u32s,
            static_cast<const uint32_t*>(d_mat_lane_byte_offs.ptr),
            static_cast<uint8_t*>(d_comp_buf.ptr));
      }
    }

    // 3. rANS32 encode unified d_low_buf in bounded waves of kChunkWave (= 256 chunks = 16 MiB).
    //    Because every chunk satisfies stored_len <= chunk_len, compacting wave w from
    //    d_wave_scratch into d_low_buf[prev_cursor .. new_cursor) never overwrites unread
    //    chunks of waves > w (new_cursor <= (c_base + w_cnt) * kChunkBytes).
    if (num_chunks > 0u) {
      uint8_t*  d_wave_slots = static_cast<uint8_t*>(d_wave_scratch.ptr);
      uint16_t* d_wave_rev   = reinterpret_cast<uint16_t*>(d_wave_slots + rans_rev_off);

      for (uint32_t c_base = 0u; c_base < num_chunks; c_base += kChunkWave) {
        const uint32_t w_cnt = std::min<uint32_t>(kChunkWave, num_chunks - c_base);
        uint32_t* wave_cw = static_cast<uint32_t*>(d_chunk_words.ptr) + c_base;

        k_ntlk_rans32_enc<<<w_cnt, 64, 0, s>>>(
            static_cast<const uint8_t*>(d_low_buf.ptr),
            low_bytes,
            c_base,
            d_wave_slots,
            d_wave_rev,
            wave_cw);

        k_ntlk_wave_scan_chunks<<<1, 256, 0, s>>>(
            wave_cw,
            w_cnt,
            &d_sc->chunk_cursor,
            static_cast<uint32_t*>(d_chunk_offs.ptr));

        k_ntlk_compact_chunks<<<w_cnt, 256, 0, s>>>(
            d_wave_slots,
            wave_cw,
            static_cast<const uint32_t*>(d_chunk_offs.ptr),
            static_cast<uint8_t*>(d_low_buf.ptr));
      }

      if (cudaMemcpyAsync(h_chunk_words.ptr, d_chunk_words.ptr,
                          static_cast<size_t>(num_chunks) * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (num_mats > 0u) {
      if (cudaMemcpyAsync(h_mat_lane_u32s.ptr, d_mat_lane_u32s.ptr,
                          static_cast<size_t>(num_mats) * 4u * sizeof(uint16_t),
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (cudaMemcpyAsync(h_sc, d_sc, sizeof(DeviceScalars),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    const uint32_t orig_crc         = h_sc->orig_crc;
    const size_t   chunk_blob_bytes = static_cast<size_t>(h_sc->chunk_cursor);
    const size_t   mat_blob_bytes   = static_cast<size_t>(h_sc->mat_cursor);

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
        return fail_gpu_sync();
      }
      if (out_was_literal) *out_was_literal = true;
      if (out_written) *out_written = total;
      return kOk;
    }

    const size_t total_packet = sizeof(NeutrLosslessHeader) + stored_bytes;
    if (out_cap < total_packet) return kErrBufSmall;

    // 5. Compute bulk payload CRCs on GPU while CPU serializes small metadata tables
    //    and computes metadata CRCs, then DMA only compressed bytes D2H.
    if (chunk_blob_bytes > 0u) {
      enqueue_crc32_gpu(static_cast<const uint8_t*>(d_low_buf.ptr),
                        static_cast<uint64_t>(chunk_blob_bytes), &d_sc->chunks_crc);
    }
    if (mat_blob_bytes > 0u) {
      enqueue_crc32_gpu(static_cast<const uint8_t*>(d_comp_buf.ptr),
                        static_cast<uint64_t>(mat_blob_bytes), &d_sc->mats_crc);
    }
    if (cudaMemcpyAsync(h_sc, d_sc, sizeof(DeviceScalars),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    uint8_t* payload = out_host_buf + sizeof(NeutrLosslessHeader);
    size_t off = 0u;
    for (uint32_t i = 0u; i < ndescs; ++i) {
      detail::serialize_desc(payload + off, descs[i]);
      off += sizeof(NeutrSpanDesc);
    }
    const uint32_t* h_cw = static_cast<const uint32_t*>(h_chunk_words.ptr);
    for (uint32_t c = 0u; c < num_chunks; ++c) {
      detail::write_u32_le(payload + off, h_cw[c]);
      off += 4u;
    }
    const size_t chunk_host_off = off;
    const uint32_t crc_head = crc32_ieee(payload, chunk_host_off);

    off += chunk_blob_bytes;
    const size_t ml_host_off = off;
    const uint16_t* h_ml = static_cast<const uint16_t*>(h_mat_lane_u32s.ptr);
    const size_t ml_count = static_cast<size_t>(num_mats) * 4u;
    for (size_t i = 0u; i < ml_count; ++i) {
      detail::write_u16_le(payload + off, h_ml[i]);
      off += 2u;
    }
    const uint32_t crc_ml = (ml_bytes > 0u) ? crc32_ieee(payload + ml_host_off, ml_bytes) : 0u;
    const size_t mat_host_off = off;

    if (chunk_blob_bytes > 0u) {
      if (cudaMemcpyAsync(payload + chunk_host_off, d_low_buf.ptr, chunk_blob_bytes,
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (mat_blob_bytes > 0u) {
      if (cudaMemcpyAsync(payload + mat_host_off, d_comp_buf.ptr, mat_blob_bytes,
                          cudaMemcpyDeviceToHost, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
    }
    if (cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    uint32_t stored_crc = crc_head;
    if (chunk_blob_bytes > 0u) {
      stored_crc = crc32_combine(stored_crc, h_sc->chunks_crc, static_cast<uint64_t>(chunk_blob_bytes));
    }
    if (ml_bytes > 0u) {
      stored_crc = crc32_combine(stored_crc, crc_ml, static_cast<uint64_t>(ml_bytes));
    }
    if (mat_blob_bytes > 0u) {
      stored_crc = crc32_combine(stored_crc, h_sc->mats_crc, static_cast<uint64_t>(mat_blob_bytes));
    }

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

  // Decodes an already envelope-validated NTLK packet into `d_raw_stage`.
  int32_t decode_to_stage_gpu(const uint8_t* in_host_buf, size_t in_bytes,
                              const NeutrLosslessHeader& hdr,
                              size_t* out_orig_bytes) {
    (void)in_bytes;
    if (out_orig_bytes) *out_orig_bytes = 0u;
    if (!in_host_buf) return kErrInvalidArg;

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

    try {
      h_descs.resize(hdr.transform_desc_count);
    } catch (const std::bad_alloc&) {
      return kErrGpuRuntime;
    }
    for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
      detail::deserialize_desc(payload + static_cast<size_t>(i) * sizeof(NeutrSpanDesc), h_descs[i]);
    }

    detail::ValidatedLayout layout{};
    const int32_t vrc = detail::validate_descs(
        h_descs.data(), hdr.transform_desc_count, hdr.orig_bytes, layout);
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
    if (hdr.num_chunks > 0u &&
        (!h_chunk_words.ensure(cw_bytes) || !h_chunk_offs.ensure(cw_bytes))) {
      return kErrGpuRuntime;
    }
    uint32_t* h_cw = static_cast<uint32_t*>(h_chunk_words.ptr);
    uint32_t* h_co = static_cast<uint32_t*>(h_chunk_offs.ptr);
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
      h_cw[c] = cw;
      h_co[c] = static_cast<uint32_t>(total_chunk_blob);
      total_chunk_blob += static_cast<uint64_t>(stored_len);
    }
    off += cw_bytes;
    const size_t chunk_blob_off = off;
    off += static_cast<size_t>(total_chunk_blob);

    const size_t ml_count = static_cast<size_t>(hdr.num_mats) * 4u;
    const size_t ml_bytes = ml_count * sizeof(uint16_t);
    if (ml_bytes > stored_bytes - off) return kErrTruncated;
    if (hdr.num_mats > 0u &&
        (!h_mat_lane_u32s.ensure(ml_bytes) ||
         !h_mat_lane_byte_offs.ensure(ml_count * sizeof(uint32_t)) ||
         !h_mat_raw_offs.ensure(static_cast<size_t>(hdr.num_mats) * sizeof(uint64_t)) ||
         !h_mat_is_bf16.ensure(hdr.num_mats))) {
      return kErrGpuRuntime;
    }
    uint16_t* h_ml   = static_cast<uint16_t*>(h_mat_lane_u32s.ptr);
    uint32_t* h_mlbo = static_cast<uint32_t*>(h_mat_lane_byte_offs.ptr);
    const uint64_t avail_mat_blob = static_cast<uint64_t>(stored_bytes - off - ml_bytes);
    uint64_t total_mat_blob = 0u;
    for (size_t i = 0u; i < ml_count; ++i) {
      h_ml[i] = detail::read_u16_le(payload + off + i * 2u);
      const uint64_t lane_bytes = static_cast<uint64_t>(h_ml[i]) * 4u;
      if (lane_bytes > avail_mat_blob - total_mat_blob) return kErrTruncated;
      h_mlbo[i] = static_cast<uint32_t>(total_mat_blob);
      total_mat_blob += lane_bytes;
    }
    off += ml_bytes;
    if (total_mat_blob != avail_mat_blob) return kErrTruncated;
    const size_t mat_blob_off = off;

    uint64_t* hm_offs = static_cast<uint64_t*>(h_mat_raw_offs.ptr);
    uint8_t*  hm_bf16 = static_cast<uint8_t*>(h_mat_is_bf16.ptr);
    if (hdr.num_mats > 0u) {
      uint32_t m_idx = 0u;
      for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
        const SpanKind k = static_cast<SpanKind>(h_descs[i].kind);
        if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) {
          const bool bf = (k == SpanKind::MatrixBF16_128);
          const uint32_t m_raw_b = bf ? kMatBf16RawBytes : kMatF32RawBytes;
          const uint32_t max_lu  = bf ? kMaxLaneU32sBf16 : kMaxLaneU32sF32;
          const uint32_t cnt = static_cast<uint32_t>(h_descs[i].byte_len / m_raw_b);
          for (uint32_t j = 0u; j < cnt; ++j) {
            for (uint32_t l = 0u; l < 4u; ++l) {
              if (h_ml[static_cast<size_t>(m_idx) * 4u + l] > max_lu) {
                return kErrBadMatrix;
              }
            }
            hm_offs[m_idx] = h_descs[i].byte_offset + static_cast<uint64_t>(j) * m_raw_b;
            hm_bf16[m_idx] = bf ? 1u : 0u;
            ++m_idx;
          }
        }
      }
    }

    const uint32_t orig_crc_blocks = static_cast<uint32_t>(
        (hdr.orig_bytes + kChunkBytes - 1u) / kChunkBytes);
    const size_t comp_h2d_bytes = static_cast<size_t>(total_chunk_blob + total_mat_blob);
    const uint32_t mat_wave_cap = (hdr.num_mats > 0u) ? std::min<uint32_t>(hdr.num_mats, kMatWave) : 0u;
    const size_t mat_seq_res_bytes =
        static_cast<size_t>(mat_wave_cap) * kMatElems * sizeof(uint32_t);

    if (!d_raw_stage.ensure(static_cast<size_t>(hdr.orig_bytes)) ||
        !d_scalars.ensure(sizeof(DeviceScalars)) ||
        !h_scalars.ensure(sizeof(DeviceScalars)) ||
        !d_crc_blocks.ensure(static_cast<size_t>(orig_crc_blocks) * sizeof(uint32_t)) ||
        (comp_h2d_bytes > 0u && !d_comp_buf.ensure(comp_h2d_bytes)) ||
        (hdr.low_bytes > 0u &&
         (!d_low_buf.ensure(hdr.low_bytes) ||
          !d_chunk_words.ensure(cw_bytes) ||
          !d_chunk_offs.ensure(cw_bytes))) ||
        (hdr.num_mats > 0u &&
         (!d_mat_raw_offs.ensure(static_cast<size_t>(hdr.num_mats) * sizeof(uint64_t)) ||
          !d_mat_is_bf16.ensure(hdr.num_mats) ||
          !d_mat_bad.ensure(mat_wave_cap) ||
          !d_wave_scratch.ensure(mat_seq_res_bytes) ||
          !d_mat_lane_u32s.ensure(ml_bytes) ||
          !d_mat_lane_byte_offs.ensure(ml_count * sizeof(uint32_t))))) {
      return kErrGpuRuntime;
    }

    auto* d_sc = static_cast<DeviceScalars*>(d_scalars.ptr);
    auto* h_sc = static_cast<DeviceScalars*>(h_scalars.ptr);
    if (cudaMemsetAsync(d_sc, 0, sizeof(DeviceScalars), s) != cudaSuccess) {
      return fail_gpu_sync();
    }

    // 1. Decode unified low_stream (non-matrix spans + matrix pivots/widths).
    if (hdr.low_bytes > 0u) {
      if (total_chunk_blob > 0u &&
          cudaMemcpyAsync(d_comp_buf.ptr, payload + chunk_blob_off,
                          static_cast<size_t>(total_chunk_blob),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      if (cudaMemcpyAsync(d_chunk_words.ptr, h_chunk_words.ptr, cw_bytes,
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_chunk_offs.ptr, h_chunk_offs.ptr, cw_bytes,
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      k_ntlk_rans32_dec<<<hdr.num_chunks, 64, 0, s>>>(
          static_cast<const uint8_t*>(d_comp_buf.ptr),
          static_cast<const uint32_t*>(d_chunk_offs.ptr),
          static_cast<const uint32_t*>(d_chunk_words.ptr),
          static_cast<uint8_t*>(d_low_buf.ptr),
          hdr.low_bytes,
          &d_sc->err_flag);

      uint64_t low_off = 0u;
      for (uint32_t i = 0u; i < hdr.transform_desc_count; ++i) {
        const SpanKind k = static_cast<SpanKind>(h_descs[i].kind);
        if (k == SpanKind::MatrixF32_128 || k == SpanKind::MatrixBF16_128) continue;
        if (h_descs[i].byte_len > 0u) {
          const uint32_t blocks = static_cast<uint32_t>(
              std::min<uint64_t>((h_descs[i].byte_len + 255u) / 256u, 4096ull));
          k_ntlk_transform_dec<<<blocks, 256, 0, s>>>(
              static_cast<const uint8_t*>(d_low_buf.ptr) + low_off,
              static_cast<uint8_t*>(d_raw_stage.ptr) + h_descs[i].byte_offset,
              h_descs[i].byte_len,
              h_descs[i].kind, h_descs[i].scale_w, h_descs[i].cols, h_descs[i].block_bytes);
          low_off += h_descs[i].byte_len;
        }
      }
    }

    // 2. Unpack 4-lane matrices + run 64-pivot matrix decode in bounded waves of kMatWave (= 256).
    if (hdr.num_mats > 0u) {
      uint8_t* d_mat_blob_ptr = static_cast<uint8_t*>(d_comp_buf.ptr) + total_chunk_blob;
      if (total_mat_blob > 0u &&
          cudaMemcpyAsync(d_mat_blob_ptr, payload + mat_blob_off,
                          static_cast<size_t>(total_mat_blob),
                          cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }
      if (cudaMemcpyAsync(d_mat_lane_u32s.ptr, h_mat_lane_u32s.ptr, ml_bytes,
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_lane_byte_offs.ptr, h_mat_lane_byte_offs.ptr,
                          ml_count * sizeof(uint32_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_raw_offs.ptr, h_mat_raw_offs.ptr,
                          static_cast<size_t>(hdr.num_mats) * sizeof(uint64_t),
                          cudaMemcpyHostToDevice, s) != cudaSuccess ||
          cudaMemcpyAsync(d_mat_is_bf16.ptr, h_mat_is_bf16.ptr,
                          hdr.num_mats, cudaMemcpyHostToDevice, s) != cudaSuccess) {
        return fail_gpu_sync();
      }

      const uint8_t* d_mat_meta_base =
          static_cast<const uint8_t*>(d_low_buf.ptr) + layout.non_mat_low_bytes;
      uint32_t* d_wave_seq_res = static_cast<uint32_t*>(d_wave_scratch.ptr);

      for (uint32_t m_base = 0u; m_base < hdr.num_mats; m_base += kMatWave) {
        const uint32_t w_cnt = std::min<uint32_t>(kMatWave, hdr.num_mats - m_base);
        k_ntlk_unpack_4lane<<<w_cnt, 128, 0, s>>>(
            d_mat_meta_base + static_cast<size_t>(m_base) * kMatMetaLowBytes,
            static_cast<const uint16_t*>(d_mat_lane_u32s.ptr) + static_cast<size_t>(m_base) * 4u,
            d_mat_blob_ptr,
            static_cast<const uint32_t*>(d_mat_lane_byte_offs.ptr) + static_cast<size_t>(m_base) * 4u,
            static_cast<const uint8_t*>(d_mat_is_bf16.ptr) + m_base,
            static_cast<uint8_t*>(d_mat_bad.ptr),
            d_wave_seq_res,
            &d_sc->err_flag);

        uint32_t local_cur = 0u;
        while (local_cur < w_cnt) {
          const uint8_t bf = hm_bf16[m_base + local_cur];
          uint32_t local_end = local_cur + 1u;
          while (local_end < w_cnt && hm_bf16[m_base + local_end] == bf) ++local_end;
          const uint32_t run_cnt = local_end - local_cur;
          const uint32_t* run_res = d_wave_seq_res + static_cast<size_t>(local_cur) * kMatElems;
          const uint8_t* run_meta =
              d_mat_meta_base + static_cast<size_t>(m_base + local_cur) * kMatMetaLowBytes;
          const uint8_t* run_bad = static_cast<const uint8_t*>(d_mat_bad.ptr) + local_cur;
          const uint64_t* run_offs =
              static_cast<const uint64_t*>(d_mat_raw_offs.ptr) + (m_base + local_cur);
          if (bf != 0u) {
            k_ntlk_predict_bf16_128_dec<<<run_cnt, 256, 65536, s>>>(
                run_res, run_meta, run_bad, run_offs, static_cast<uint8_t*>(d_raw_stage.ptr));
          } else {
            k_ntlk_predict_f32_128_dec<<<run_cnt, 256, 65536, s>>>(
                run_res, run_meta, run_bad, run_offs, static_cast<uint8_t*>(d_raw_stage.ptr));
          }
          local_cur = local_end;
        }
      }
    }

    // 3. Enqueue GPU orig_crc32 verification and fetch both err_flag and orig_crc in one sync.
    enqueue_crc32_gpu(static_cast<const uint8_t*>(d_raw_stage.ptr), hdr.orig_bytes, &d_sc->orig_crc);
    if (cudaMemcpyAsync(h_sc, d_sc, sizeof(DeviceScalars),
                        cudaMemcpyDeviceToHost, s) != cudaSuccess ||
        cudaStreamSynchronize(s) != cudaSuccess) {
      return fail_gpu_sync();
    }
    if (h_sc->err_flag != 0u) {
      return ((h_sc->err_flag & 1u) != 0u) ? kErrBadRansStream : kErrBadMatrix;
    }
    if (h_sc->orig_crc != hdr.orig_crc32) return kErrOrigCrc;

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
      if (rc != kOk) {
        (void)cudaStreamSynchronize(impl->green_ctx.codec_stream);
      }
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
      if (raw_bytes > 0u) {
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

int32_t GpuCodecWorkspace::encode_gpu_gathered(
    const uint8_t* h_hdr, size_t hdr_bytes,
    const DeviceCopyOp* ops, uint32_t nops, size_t raw_bytes,
    const NeutrSpanDesc* descs, uint32_t ndescs,
    uint8_t* out_host_buf, size_t out_cap, size_t* out_written,
    void* primary_cuda_stream) {
  std::lock_guard<std::mutex> lk(mu_);
  if (out_written) *out_written = 0u;
  if (!out_host_buf) return kErrInvalidArg;
  if (hdr_bytes > raw_bytes) return kErrInvalidArg;
  if (hdr_bytes > 0u && !h_hdr) return kErrInvalidArg;
  if (nops > 0u && !ops) return kErrInvalidArg;

  bool has_device_bytes = false;
  bool contiguous_full = true;
  uint64_t expected_off = static_cast<uint64_t>(hdr_bytes);
  for (uint32_t i = 0u; i < nops; ++i) {
    if (ops[i].bytes == 0u) continue;
    if (!ops[i].d_ptr) return kErrInvalidArg;
    if (ops[i].raw_off < static_cast<uint64_t>(hdr_bytes) ||
        ops[i].raw_off > static_cast<uint64_t>(raw_bytes) ||
        ops[i].bytes > static_cast<uint64_t>(raw_bytes) - ops[i].raw_off) {
      return kErrInvalidArg;
    }
    if (ops[i].raw_off == expected_off) {
      expected_off += ops[i].bytes;
    } else {
      contiguous_full = false;
    }
    has_device_bytes = true;
  }
  if (expected_off != static_cast<uint64_t>(raw_bytes)) {
    contiguous_full = false;
  }

  cudaStream_t pri_s = static_cast<cudaStream_t>(primary_cuda_stream);
  if (mode_ == CodecMode::OFF) {
    if (out_cap < raw_bytes) return kErrBufSmall;
    if (hdr_bytes > 0u) {
      std::memcpy(out_host_buf, h_hdr, hdr_bytes);
    }
    if (!contiguous_full && raw_bytes > hdr_bytes) {
      std::memset(out_host_buf + hdr_bytes, 0, raw_bytes - hdr_bytes);
    }
    if (has_device_bytes) {
      for (uint32_t i = 0u; i < nops; ++i) {
        if (ops[i].bytes == 0u) continue;
        if (cudaMemcpyAsync(out_host_buf + static_cast<size_t>(ops[i].raw_off),
                            ops[i].d_ptr, static_cast<size_t>(ops[i].bytes),
                            cudaMemcpyDeviceToHost, pri_s) != cudaSuccess) {
          (void)cudaGetLastError();
          return kErrGpuRuntime;
        }
      }
      if (cudaStreamSynchronize(pri_s) != cudaSuccess) {
        (void)cudaGetLastError();
        return kErrGpuRuntime;
      }
    }
    if (out_written) *out_written = raw_bytes;
    return kOk;
  }

  // Validate span descriptors before staging or copying device payloads.
  if (raw_bytes == 0u) {
    if (ndescs != 0u) return kErrBadDescs;
  } else if (descs != nullptr && ndescs > 0u) {
    detail::ValidatedLayout pre_layout{};
    const int32_t pre_vrc = detail::validate_descs(
        descs, ndescs, static_cast<uint64_t>(raw_bytes), pre_layout);
    if (pre_vrc != kOk) return pre_vrc;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bool was_literal = false;
  size_t written = 0u;
  int32_t rc = kErrGpuRuntime;

  if (mode_ == CodecMode::GPU && gpu_impl_ != nullptr &&
      raw_bytes > 0u && raw_bytes <= gpu_detail::kMaxGpuPayloadBytes) {
    auto* impl = gpu_detail::as_impl(gpu_impl_);
    if (cudaSetDevice(impl->dev_id) == cudaSuccess) {
      cudaStream_t cs = impl->green_ctx.codec_stream;
      bool stage_ok = true;
      if (has_device_bytes) {
        if (cudaEventRecord(impl->evt_in, pri_s) != cudaSuccess ||
            cudaStreamWaitEvent(cs, impl->evt_in, 0) != cudaSuccess) {
          stage_ok = false;
        }
      }
      if (stage_ok && !impl->d_raw_stage.ensure(raw_bytes)) {
        stage_ok = false;
      }
      if (stage_ok && !contiguous_full) {
        if (cudaMemsetAsync(impl->d_raw_stage.ptr, 0, raw_bytes, cs) != cudaSuccess) {
          stage_ok = false;
        }
      }
      if (stage_ok && hdr_bytes > 0u) {
        if (!impl->h_hdr_stage.ensure(hdr_bytes)) {
          stage_ok = false;
        } else {
          std::memcpy(impl->h_hdr_stage.ptr, h_hdr, hdr_bytes);
          if (cudaMemcpyAsync(impl->d_raw_stage.ptr, impl->h_hdr_stage.ptr, hdr_bytes,
                              cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            stage_ok = false;
          }
        }
      }
      if (stage_ok && has_device_bytes) {
        uint8_t* dst_base = static_cast<uint8_t*>(impl->d_raw_stage.ptr);
        for (uint32_t i = 0u; i < nops; ++i) {
          if (ops[i].bytes == 0u) continue;
          if (cudaMemcpyAsync(dst_base + static_cast<size_t>(ops[i].raw_off),
                              ops[i].d_ptr, static_cast<size_t>(ops[i].bytes),
                              cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
            stage_ok = false;
            break;
          }
        }
      }
      if (stage_ok) {
        rc = impl->encode_device_ptr(
            static_cast<const uint8_t*>(impl->d_raw_stage.ptr), raw_bytes,
            descs, ndescs, out_host_buf, out_cap, &written, &was_literal);
        if (rc != kOk) {
          (void)cudaStreamSynchronize(cs);
        }
      } else {
        (void)cudaStreamSynchronize(cs);
        (void)cudaGetLastError();
        rc = kErrGpuRuntime;
      }
    } else {
      (void)cudaGetLastError();
    }
  }

  if (mode_ == CodecMode::CPU || rc == kErrGpuRuntime) {
    if (raw_bytes == 0u) {
      rc = encode_host(nullptr, 0u, descs, ndescs, out_host_buf, out_cap, &written, &was_literal);
    } else {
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
        for (uint32_t i = 0u; i < nops; ++i) {
          if (ops[i].bytes == 0u) continue;
          if (cudaMemcpyAsync(host_raw.data() + static_cast<size_t>(ops[i].raw_off),
                              ops[i].d_ptr, static_cast<size_t>(ops[i].bytes),
                              cudaMemcpyDeviceToHost, pri_s) != cudaSuccess) {
            (void)cudaGetLastError();
            return kErrGpuRuntime;
          }
        }
        if (cudaStreamSynchronize(pri_s) != cudaSuccess) {
          (void)cudaGetLastError();
          return kErrGpuRuntime;
        }
      }
      rc = encode_host(host_raw.data(), raw_bytes, descs, ndescs,
                       out_host_buf, out_cap, &written, &was_literal);
    }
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
        rc = impl->decode_to_stage_gpu(in_buf, in_bytes, hdr, &written);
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
      rc = impl->decode_to_stage_gpu(in_host_buf, in_bytes, hdr, &written);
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
