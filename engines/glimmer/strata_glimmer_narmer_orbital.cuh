// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_glimmer_narmer_orbital.cuh
//
// Unified `--kv-mode narmer-orbital` (`GLIMMER_KV_NARMER_ORBITAL`) Runtime:
//   Fuses `narmer-nope`'s fixed O(1) 2,048-token NVFP4 GPU frame
//   (`[anchor: 64] [gist_wells: 384] [recalled: 256] [bridge: 128] [window: 1216]`,
//   8,093,696 B = 7.72 MiB slab for Glimmer 1.5 13L x 2H x 128D) with
//   `orbital-qsa`'s exact hot+cold recall (`GlimmerOrbitalCoherentRing` +
//   `GlimmerNvmeKvPager`), raising the cold-index cap cleanly to 100,000,000
//   tokens (3,125,000 exact 32-token L1 blocks, uint32_t IDs, uint64_t offsets).
//
// Strictly :8086 Superluminal ONLY — fail-closed rejected on :8085 lossless
// (`full-vmm`) with 0 B allocated!
//
// O1a Multi-Hop Recall Design Note (Next CUDA Recall Kernel Hook):
//   Controlled cold-NVMe multi-hop benchmarks (n=32 tasks, k=10% hot GPU KV,
//   real NVFP4 group-16 centered slabs) showed streamed cold `nvfp4_kscan`
//   achieves 21.88% 2-stage Hop-2C (matching bf16_swap 21.88%, 0.00 pp loss;
//   31.2% Hop-2C / 12.5% Hop-3C on n=16 3-hop tasks), whereas lightweight
//   `bbox` / `centroid` / `sub16` sketches each stalled at 3.12% Hop-2C.
//   The current runtime preserves the proven exact block-ID seqlock + CRC32C
//   NVMe recall path; the next CUDA recall kernel should target streamed cold
//   `nvfp4_kscan` scoring rather than summary sketches.
//
// Storage Geometry (Canonical Muse Glimmer 1.5: 13 global layers x 2 KV heads x 128D):
//   - Per token KV (NVFP4):       26 * 144 B              = 3,744 B/tok
//   - Per L1 block (32 tokens):   32 * 3,744 B            = 119,808 B (117 KiB)
//   - Per 2 MiB NVMe slab:        floor(2 MiB / 119,808)  = 17 L1 blocks (544 toks, 2,036,736 B)
//   - 100M tokens (3,125,000 L1):
//       * Raw NVFP4 KV payload:   374,400,000,000 B (348.69 GiB)
//       * Packed 2 MiB slabs:     178,528 slabs * 2,101,248 B = 375,131,602,944 B (349.37 GiB)
//       * L1-aligned 2 MiB slabs: 183,824 slabs * 2,101,248 B = 386,259,812,352 B (359.73 GiB)
//
// Packed L1 Block Layout (119,808 B, head-major SOA matching NoPeGistFrameDevice):
//   For head h in [0..25], head stride = 4,608 B (256B aligned):
//     [0..2048)    k_q  (32 * 64 B)
//     [2048..4096) v_q  (32 * 64 B)
//     [4096..4352) k_sc (32 * 8 B)
//     [4352..4608) v_sc (32 * 8 B)
// =============================================================================
#pragma once
#ifndef STRATA_GLIMMER_NARMER_ORBITAL_CUH
#define STRATA_GLIMMER_NARMER_ORBITAL_CUH

#include "strata_glimmer_nope_gist.cuh"
#include "strata_glimmer_qsa_4m.cuh"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace glimmer_narmer_orbital {

// =============================================================================
// 1. Canonical 100M Cold-Recall Constants
// =============================================================================

static constexpr int32_t  kMaxCtx               = glimmer_qsa4m::kQsa100MMaxCtx;          // 100,000,000
static constexpr uint32_t kMaxL1Blks            = glimmer_qsa4m::kQsa100MMaxL1Blks;       // 3,125,000
static constexpr int32_t  kL1Tokens             = glimmer_qsa4m::kQsa4ML1Tokens;          // 32
static constexpr int32_t  kNumHeads             = glimmer_nope_gist::kGlimmer15GlobalLayers *
                                                  glimmer_nope_gist::kGlimmer15KvHeads;   // 26
static constexpr int32_t  kHeadDim              = glimmer_nope_gist::kGlimmer15HeadDim;   // 128
static constexpr size_t   kQRowBytes            = kHeadDim / 2;                           // 64
static constexpr size_t   kScRowBytes           = kHeadDim / 16;                          // 8
static constexpr size_t   kSlotKvBytes          = 2u * (kQRowBytes + kScRowBytes);        // 144
static constexpr size_t   kHeadL1QBytes         = static_cast<size_t>(kL1Tokens) * kQRowBytes;   // 2,048
static constexpr size_t   kHeadL1ScBytes        = static_cast<size_t>(kL1Tokens) * kScRowBytes;  // 256
static constexpr size_t   kHeadL1Bytes          = 2u * (kHeadL1QBytes + kHeadL1ScBytes);         // 4,608
static constexpr size_t   kL1BlockBytes         = static_cast<size_t>(kNumHeads) * kHeadL1Bytes; // 119,808
static constexpr size_t   kRecalledCap          = 256u;                                   // matches NoPeGistFrameConfig
static constexpr uint32_t kMaxRecalledBlks      = static_cast<uint32_t>(kRecalledCap / kL1Tokens); // 8
static constexpr size_t   kSlabBytes            = glimmer_qsa4m::GlimmerNvmeKvPager::kSlabBytes; // 2 MiB
static constexpr size_t   kSlabAlign            = glimmer_qsa4m::GlimmerNvmeKvPager::kDirectAlign; // 4 KiB
static constexpr uint32_t kL1BlksPerSlab        = static_cast<uint32_t>(kSlabBytes / kL1BlockBytes); // 17
static constexpr size_t   kSlabActiveBytes      = static_cast<size_t>(kL1BlksPerSlab) * kL1BlockBytes; // 2,036,736
static constexpr uint32_t kFullSlabMask         = (1u << kL1BlksPerSlab) - 1u;            // 0x1FFFFu
static constexpr size_t   kStagingBlks          = kMaxRecalledBlks;                       // 8
static constexpr size_t   kStagingBytes         = kStagingBlks * kL1BlockBytes;           // 958,464 B (~0.91 MiB)
static constexpr size_t   kDefaultMaxCpuSlabs   = 16u;                                    // 32 MiB bounded host LRU

static_assert(kL1BlockBytes == glimmer_qsa4m::kGlimmer15Nvfp4BytesPerL1Blk,
              "kL1BlockBytes must match kGlimmer15Nvfp4BytesPerL1Blk (119,808 B)");
static_assert(kL1BlksPerSlab == 17u, "Expected 17 L1 blocks per 2 MiB slab");
static_assert((kHeadL1Bytes % 256u) == 0u, "kHeadL1Bytes must be 256B aligned for uint4 coalescing");
static_assert((kL1BlockBytes % 256u) == 0u, "kL1BlockBytes must be 256B aligned");
static_assert(kSlabActiveBytes <= kSlabBytes, "kSlabActiveBytes must fit inside 2 MiB slab");
static_assert(kMaxRecalledBlks == 8u, "recalled[256] holds exactly 8 x 32-token L1 blocks");

// =============================================================================
// 2. Zero-Spill Device Kernels (Extract L1 Blocks & Scatter Into recalled[256])
// =============================================================================

// Extract `n_blks` (1..8) full 32-token L1 blocks starting at `src_slot0` from
// `NoPeGistFrameDevice` into contiguous head-major packed staging buffer.
// Grid: dim3(26), Block: 256. 0B stack frame, 0B spill stores/loads.
__global__ __launch_bounds__(256, 4)
void k_narmer_orbital_extract_l1_from_frame(
    const uint8_t* __restrict__ frame_k_q,
    const uint8_t* __restrict__ frame_k_sc,
    const uint8_t* __restrict__ frame_v_q,
    const uint8_t* __restrict__ frame_v_sc,
    uint8_t*       __restrict__ out_packed_blks,
    int32_t                     frame_cap,
    int32_t                     src_slot0,
    int32_t                     n_blks) {
  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (h >= kNumHeads || n_blks <= 0) return;

  const size_t f_head_base = static_cast<size_t>(h) * static_cast<size_t>(frame_cap);
  for (int32_t b = 0; b < n_blks; ++b) {
    const int32_t slot0 = src_slot0 + b * kL1Tokens;
    if (slot0 < 0 || slot0 + kL1Tokens > frame_cap) return;

    const size_t src_q_off  = (f_head_base + static_cast<size_t>(slot0)) * kQRowBytes;
    const size_t src_sc_off = (f_head_base + static_cast<size_t>(slot0)) * kScRowBytes;

    uint8_t* dst_head = out_packed_blks +
                        static_cast<size_t>(b) * kL1BlockBytes +
                        static_cast<size_t>(h) * kHeadL1Bytes;

    const uint4* skq = reinterpret_cast<const uint4*>(frame_k_q + src_q_off);
    const uint4* svq = reinterpret_cast<const uint4*>(frame_v_q + src_q_off);
    uint4* dkq       = reinterpret_cast<uint4*>(dst_head);
    uint4* dvq       = reinterpret_cast<uint4*>(dst_head + kHeadL1QBytes);

    // 2,048 B = 128 uint4 loads per head per block (coalesced across threads 0..127)
    if (tid < 128) {
      dkq[tid] = __ldg(skq + tid);
      dvq[tid] = __ldg(svq + tid);
    }

    // 256 B = 32 uint2 loads per head per block (threads 128..159)
    if (tid >= 128 && tid < 160) {
      const int32_t si = tid - 128;
      const uint2* sksc = reinterpret_cast<const uint2*>(frame_k_sc + src_sc_off);
      const uint2* svsc = reinterpret_cast<const uint2*>(frame_v_sc + src_sc_off);
      uint2* dksc       = reinterpret_cast<uint2*>(dst_head + 2u * kHeadL1QBytes);
      uint2* dvsc       = reinterpret_cast<uint2*>(dst_head + 2u * kHeadL1QBytes + kHeadL1ScBytes);
      dksc[si] = __ldg(sksc + si);
      dvsc[si] = __ldg(svsc + si);
    }
  }
}

// Scatter `n_valid` (0..8) packed 32-token L1 blocks into
// `[recalled_off .. recalled_off + 256)` of `NoPeGistFrameDevice`.
// Valid recalled lanes get exact cold NVFP4 K/V bytes with `mass = 1.0f, attn_bias = 0.0f`.
// Unused lanes `[n_valid * 32 .. 256)` are strictly zeroed (`k_q = v_q = k_sc = v_sc = 0`,
// `mass = 0.0f, attn_bias = 0.0f`) so zero stale/garbage bytes ever leak!
// Grid: dim3(26), Block: 256. 0B stack frame, 0B spill stores/loads.
__global__ __launch_bounds__(256, 4)
void k_narmer_orbital_scatter_recalled_to_frame(
    const uint8_t* __restrict__ in_packed_blks,
    uint8_t*       __restrict__ frame_k_q,
    uint8_t*       __restrict__ frame_k_sc,
    uint8_t*       __restrict__ frame_v_q,
    uint8_t*       __restrict__ frame_v_sc,
    float*         __restrict__ frame_mass,
    float*         __restrict__ frame_attn_bias,
    int32_t                     frame_cap,
    int32_t                     recalled_off,
    int32_t                     n_valid) {
  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  if (h >= kNumHeads) return;
  if (recalled_off < 0 || recalled_off + static_cast<int32_t>(kRecalledCap) > frame_cap) return;

  const int32_t clamped_valid =
      (n_valid < 0) ? 0 : ((n_valid > static_cast<int32_t>(kMaxRecalledBlks))
                               ? static_cast<int32_t>(kMaxRecalledBlks)
                               : n_valid);

  const size_t f_head_base = static_cast<size_t>(h) * static_cast<size_t>(frame_cap) +
                             static_cast<size_t>(recalled_off);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  const uint2 z2 = make_uint2(0u, 0u);

  for (int32_t b = 0; b < static_cast<int32_t>(kMaxRecalledBlks); ++b) {
    const size_t dst_slot = f_head_base + static_cast<size_t>(b) * static_cast<size_t>(kL1Tokens);
    uint4* dkq  = reinterpret_cast<uint4*>(frame_k_q + dst_slot * kQRowBytes);
    uint4* dvq  = reinterpret_cast<uint4*>(frame_v_q + dst_slot * kQRowBytes);
    uint2* dksc = reinterpret_cast<uint2*>(frame_k_sc + dst_slot * kScRowBytes);
    uint2* dvsc = reinterpret_cast<uint2*>(frame_v_sc + dst_slot * kScRowBytes);
    float* dm   = frame_mass + dst_slot;
    float* db   = frame_attn_bias + dst_slot;

    if (b < clamped_valid && in_packed_blks != nullptr) {
      const uint8_t* src_head = in_packed_blks +
                                static_cast<size_t>(b) * kL1BlockBytes +
                                static_cast<size_t>(h) * kHeadL1Bytes;
      if (tid < 128) {
        const uint4* skq = reinterpret_cast<const uint4*>(src_head);
        const uint4* svq = reinterpret_cast<const uint4*>(src_head + kHeadL1QBytes);
        dkq[tid] = __ldg(skq + tid);
        dvq[tid] = __ldg(svq + tid);
      } else if (tid < 160) {
        const int32_t si = tid - 128;
        const uint2* sksc = reinterpret_cast<const uint2*>(src_head + 2u * kHeadL1QBytes);
        const uint2* svsc = reinterpret_cast<const uint2*>(src_head + 2u * kHeadL1QBytes + kHeadL1ScBytes);
        dksc[si] = __ldg(sksc + si);
        dvsc[si] = __ldg(svsc + si);
      } else if (tid < 192) {
        const int32_t mi = tid - 160;
        dm[mi] = 1.0f;
        db[mi] = 0.0f;
      }
    } else {
      if (tid < 128) {
        dkq[tid] = z4;
        dvq[tid] = z4;
      } else if (tid < 160) {
        const int32_t si = tid - 128;
        dksc[si] = z2;
        dvsc[si] = z2;
      } else if (tid < 192) {
        const int32_t mi = tid - 160;
        dm[mi] = 0.0f;
        db[mi] = 0.0f;
      }
    }
  }
}

// 2D causal NoPE-Gist prefill attention for M tokens in a single launch (`dim3(num_q_heads, M)`).
// Matches `glimmer_nope_gist::k_glimmer_nope_gist_attn_decode<128, __nv_bfloat16>` bit-for-bit,
// enabling bounded <= 26 MiB Global NoPE VMM staging across 1M-token prefills on 24 GiB GPUs.
// 0B stack frame, 0B local spills.
// Tiny O(1) frame-band provenance tag helpers (zero overhead when prov_bias disabled).
__global__ void k_narmer_prov_fill_band(
    uint8_t* __restrict__ frame_tags,
    int32_t frame_cap,
    int32_t dst_off,
    int32_t count,
    uint8_t tag) {
  const int32_t i = static_cast<int32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const int32_t idx = dst_off + i;
  if (idx >= 0 && idx < frame_cap) frame_tags[idx] = tag;
}

__global__ void k_narmer_prov_shift_window_to_bridge(
    uint8_t* __restrict__ frame_tags,
    int32_t frame_cap,
    int32_t bridge_off,
    int32_t window_off,
    int32_t window_len,
    int32_t n_absorb) {
  // Single CTA (blockDim.x <= 256) strictly sequences bridge copy before in-place shift!
  if (blockIdx.x != 0 || n_absorb <= 0 || window_len <= 0) return;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n_absorb; i += static_cast<int32_t>(blockDim.x)) {
    const int32_t dst = bridge_off + i;
    const int32_t src = window_off + i;
    if (dst >= 0 && dst < frame_cap && src >= 0 && src < frame_cap) {
      frame_tags[dst] = frame_tags[src];
    }
  }
  __syncthreads();
  const int32_t keep = window_len - n_absorb;
  for (int32_t i = 0; i < keep; ++i) {
    if (threadIdx.x == 0) {
      const int32_t dst = window_off + i;
      const int32_t src = window_off + n_absorb + i;
      if (dst >= 0 && dst < frame_cap && src >= 0 && src < frame_cap) {
        frame_tags[dst] = frame_tags[src];
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256, 2)
void k_narmer_orbital_attn_prefill(
    const __nv_bfloat16* __restrict__ q_in,
    const uint8_t*       __restrict__ frame_k_q,
    const uint8_t*       __restrict__ frame_k_sc,
    const uint8_t*       __restrict__ frame_v_q,
    const uint8_t*       __restrict__ frame_v_sc,
    const float*         __restrict__ frame_mass,
    const float*         __restrict__ frame_attn_bias,
    __nv_bfloat16*       __restrict__ o_out,
    int32_t                           frame_cap,
    int32_t                           base_active_len,
    int32_t                           gqa_ratio,
    int32_t                           num_q_heads,
    int32_t                           M,
    float                             attn_scale,
    const float*         __restrict__ d_prov_layer_bias = nullptr,
    const uint8_t*       __restrict__ d_prov_frame_tags = nullptr,
    int32_t                           prov_n_tags = 0) {
  constexpr int HEAD_DIM     = kHeadDim;
  constexpr int Q_ROW_BYTES  = HEAD_DIM / 2;
  constexpr int SC_ROW_BYTES = HEAD_DIM / 16;
  constexpr int EPL          = HEAD_DIM / 32;

  const int32_t q_head = static_cast<int32_t>(blockIdx.x);
  const int32_t m_idx  = static_cast<int32_t>(blockIdx.y);
  if (q_head >= num_q_heads || m_idx >= M) return;

  const int32_t tok_active_len = min(frame_cap, base_active_len + m_idx);
  if (tok_active_len <= 0) return;

  const int32_t kv_head = q_head / gqa_ratio;
  const int32_t tid     = static_cast<int32_t>(threadIdx.x);
  const int32_t warp    = tid >> 5;
  const int32_t lane    = tid & 31;

  float q_reg[EPL];
  const size_t q_tok_off = static_cast<size_t>(m_idx) * static_cast<size_t>(num_q_heads) * HEAD_DIM;
  const __nv_bfloat16* q_ptr = q_in + q_tok_off + static_cast<size_t>(q_head) * HEAD_DIM + lane * EPL;
#pragma unroll
  for (int e = 0; e < EPL; ++e) {
    q_reg[e] = __bfloat162float(q_ptr[e]);
  }

  const size_t head_slot_base = static_cast<size_t>(kv_head) * static_cast<size_t>(frame_cap);
  const uint8_t* k_q_base  = frame_k_q  + head_slot_base * Q_ROW_BYTES;
  const uint8_t* k_sc_base = frame_k_sc + head_slot_base * SC_ROW_BYTES;
  const uint8_t* v_q_base  = frame_v_q  + head_slot_base * Q_ROW_BYTES;
  const uint8_t* v_sc_base = frame_v_sc + head_slot_base * SC_ROW_BYTES;
  const float*   mass_row  = frame_mass + head_slot_base;
  const float*   bias_row  = frame_attn_bias + head_slot_base;

  __shared__ float s_prov_bias[8];
  const bool prov_on = (d_prov_layer_bias != nullptr) &&
                       (d_prov_frame_tags != nullptr) &&
                       (prov_n_tags == 5 || prov_n_tags == 6);
  if (prov_on) {
    if (tid < prov_n_tags) {
      s_prov_bias[tid] = __ldg(d_prov_layer_bias + static_cast<int64_t>(q_head) * prov_n_tags + tid);
    }
    __syncthreads();
  }

  float m_cur = -1.0e30f;
  float l_cur = 0.0f;
  float o_reg[EPL];
#pragma unroll
  for (int e = 0; e < EPL; ++e) o_reg[e] = 0.0f;

  for (int32_t k_slot = warp; k_slot < tok_active_len; k_slot += 8) {
    const float mk = mass_row[k_slot];
    if (!(mk > 0.0f)) continue;

    float k_reg[EPL];
    glimmer_nope_gist::detail::dequant_lane_slice_f32<HEAD_DIM>(
        k_q_base  + static_cast<size_t>(k_slot) * Q_ROW_BYTES,
        k_sc_base + static_cast<size_t>(k_slot) * SC_ROW_BYTES,
        lane, k_reg);

    float dot = 0.0f;
#pragma unroll
    for (int e = 0; e < EPL; ++e) dot = fmaf(q_reg[e], k_reg[e], dot);
    dot = glimmer_nope_gist::warp_reduce_sum_dev(dot);

    float logit = fmaf(dot, attn_scale, bias_row[k_slot]);
    if (prov_on) {
      const uint8_t ptag = __ldg(d_prov_frame_tags + k_slot);
      if (ptag < static_cast<uint8_t>(prov_n_tags)) {
        logit += s_prov_bias[ptag];
      }
    }
    const float m_new = fmaxf(m_cur, logit);
    const float alpha = (l_cur > 0.0f) ? expf(m_cur - m_new) : 0.0f;
    const float p     = expf(logit - m_new);
    l_cur = fmaf(l_cur, alpha, p);
    m_cur = m_new;

    float v_reg[EPL];
    glimmer_nope_gist::detail::dequant_lane_slice_f32<HEAD_DIM>(
        v_q_base  + static_cast<size_t>(k_slot) * Q_ROW_BYTES,
        v_sc_base + static_cast<size_t>(k_slot) * SC_ROW_BYTES,
        lane, v_reg);

#pragma unroll
    for (int e = 0; e < EPL; ++e) {
      o_reg[e] = fmaf(o_reg[e], alpha, p * v_reg[e]);
    }
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][HEAD_DIM];

  if (lane == 0) {
    s_m[warp] = m_cur;
    s_l[warp] = l_cur;
  }
#pragma unroll
  for (int e = 0; e < EPL; ++e) {
    s_o[warp][lane * EPL + e] = o_reg[e];
  }
  __syncthreads();

  if (tid < HEAD_DIM) {
    float m_tot = -1.0e30f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) m_tot = fmaxf(m_tot, s_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      if (s_l[w] > 0.0f) {
        const float sc = expf(s_m[w] - m_tot);
        l_tot = fmaf(s_l[w], sc, l_tot);
        o_tot = fmaf(s_o[w][tid], sc, o_tot);
      }
    }
    const float out_val = (l_tot > 0.0f) ? __fdiv_rn(o_tot, l_tot) : 0.0f;
    o_out[q_tok_off + static_cast<size_t>(q_head) * HEAD_DIM + tid] = __float2bfloat16_rn(out_val);
  }
}

// Batched sigmoid output gate for M prefill tokens (`dim3(num_q_heads, M)`, Block: 128).
__global__ __launch_bounds__(128, 8)
void k_narmer_orbital_apply_sigmoid_gate_batch(
    __nv_bfloat16*       __restrict__ attn_out,
    const __nv_bfloat16* __restrict__ gate_base,
    int32_t                           gate_tok_stride,
    int32_t                           num_q_heads,
    int32_t                           M) {
  const int32_t h   = static_cast<int32_t>(blockIdx.x);
  const int32_t m   = static_cast<int32_t>(blockIdx.y);
  const int32_t d   = static_cast<int32_t>(threadIdx.x);
  if (h >= num_q_heads || m >= M || d >= kHeadDim) return;
  const int64_t o_idx = (static_cast<int64_t>(m) * num_q_heads + h) * kHeadDim + d;
  const int64_t g_idx = static_cast<int64_t>(m) * gate_tok_stride + static_cast<int64_t>(h) * kHeadDim + d;
  const float o = __bfloat162float(attn_out[o_idx]);
  const float gv = __bfloat162float(__ldg(gate_base + g_idx));
  const float g = 1.0f / (1.0f + __expf(-gv));
  attn_out[o_idx] = __float2bfloat16_rn(o * g);
}

static inline cudaError_t launch_prefill_attn_and_gate(
    const __nv_bfloat16*                          q_in,
    const __nv_bfloat16*                          gate_base,
    int32_t                                       gate_tok_stride,
    const glimmer_nope_gist::NoPeGistFrameDevice& frame,
    int32_t                                       layer_idx,
    __nv_bfloat16*                                o_out,
    int32_t                                       num_q_heads,
    int32_t                                       base_active_len,
    int32_t                                       M,
    float                                         attn_scale,
    cudaStream_t                                  stream = nullptr,
    const float*                                  d_prov_layer_bias = nullptr,
    const uint8_t*                                d_prov_frame_tags = nullptr,
    int32_t                                       prov_n_tags = 0) {
  if (!frame.ready || !frame.cfg.is_enabled() || M <= 0) return cudaErrorInvalidValue;
  if (layer_idx < 0 || layer_idx >= frame.cfg.num_global_layers) return cudaErrorInvalidValue;
  if (frame.cfg.head_dim != kHeadDim || num_q_heads <= 0 ||
      (num_q_heads % frame.cfg.num_kv_heads) != 0) {
    return cudaErrorInvalidValue;
  }
  const int32_t gqa_ratio = num_q_heads / frame.cfg.num_kv_heads;
  const size_t layer_slot_off =
      static_cast<size_t>(layer_idx) * static_cast<size_t>(frame.cfg.num_kv_heads) *
      static_cast<size_t>(frame.cfg.frame_cap());
  const dim3 grid(static_cast<uint32_t>(num_q_heads), static_cast<uint32_t>(M));
  k_narmer_orbital_attn_prefill<<<grid, 256u, 0, stream>>>(
      q_in,
      frame.d_k_q + layer_slot_off * frame.cfg.q_row_bytes(),
      frame.d_k_sc + layer_slot_off * frame.cfg.sc_row_bytes(),
      frame.d_v_q + layer_slot_off * frame.cfg.q_row_bytes(),
      frame.d_v_sc + layer_slot_off * frame.cfg.sc_row_bytes(),
      frame.d_mass + layer_slot_off,
      frame.d_attn_bias + layer_slot_off,
      o_out, frame.cfg.frame_cap(), base_active_len, gqa_ratio, num_q_heads, M, attn_scale,
      d_prov_layer_bias, d_prov_frame_tags, prov_n_tags);
  k_narmer_orbital_apply_sigmoid_gate_batch<<<grid, 128u, 0, stream>>>(
      o_out, gate_base, gate_tok_stride, num_q_heads, M);
  return cudaGetLastError();
}

// =============================================================================
// 3. Host Seqlock Reader (Wire-Identical to GlimmerOrbitalForcedBlocks)
// =============================================================================

static inline void host_c2c_acquire_fence() noexcept {
#if defined(__aarch64__) && !defined(__CUDA_ARCH__)
  asm volatile("dmb oshld" ::: "memory");
#else
  std::atomic_thread_fence(std::memory_order_acquire);
#endif
}

struct OrbitalRingReadResult {
  glimmer_qsa4m::GlimmerOrbitalStatus status = glimmer_qsa4m::ORBITAL_STATUS_NONE;
  uint32_t seq_seen   = 0u;
  uint32_t raw_count  = 0u;
  uint32_t valid_cnt  = 0u;
  uint32_t blk_ids[kMaxRecalledBlks]{};
};

// Bounded lock-free host seqlock reader (max 2 retries; never spins).
// Validates tier_magic, non-zero tier_commit_hash, slot_id, count <= 128,
// flags, reserved[0..4] == 0, order-sensitive checksum, deduplicates, bounds-checks
// strictly against `max_l1_excl` (<= kMaxL1Blks), and caps at <= 8 blocks (256 toks).
static inline OrbitalRingReadResult host_read_orbital_forced_seqlock(
    const glimmer_qsa4m::GlimmerOrbitalForcedBlocks* ring,
    int32_t                                           ring_slots,
    int32_t                                           expected_slot_id,
    uint64_t                                          expected_tier_hash,
    uint32_t                                          max_l1_excl) noexcept {
  OrbitalRingReadResult out{};
  if (ring == nullptr || ring_slots <= 0 || expected_slot_id < 0 ||
      expected_slot_id >= ring_slots) {
    out.status = glimmer_qsa4m::ORBITAL_STATUS_NONE;
    return out;
  }
  if (expected_tier_hash == 0ULL) {
    out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_HASH;
    return out;
  }

  const auto* entry = &ring[expected_slot_id];
  const uint32_t bound_l1 = (max_l1_excl < kMaxL1Blks) ? max_l1_excl : kMaxL1Blks;

  for (int attempt = 0; attempt < 2; ++attempt) {
    const uint32_t s1 = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
    if (s1 == 0u || (s1 & 1u) != 0u) {
      out.status   = glimmer_qsa4m::ORBITAL_STATUS_TORN;
      out.seq_seen = s1;
      continue;
    }

    const uint32_t r_magic  = __atomic_load_n(&entry->tier_magic, __ATOMIC_RELAXED);
    const uint32_t r_count  = __atomic_load_n(&entry->count, __ATOMIC_RELAXED);
    const uint64_t r_hash   = __atomic_load_n(&entry->tier_commit_hash, __ATOMIC_RELAXED);
    const int32_t  r_slot   = __atomic_load_n(&entry->slot_id, __ATOMIC_RELAXED);
    const int32_t  r_qpos   = __atomic_load_n(&entry->query_pos, __ATOMIC_RELAXED);
    const uint32_t r_ck_exp = __atomic_load_n(&entry->checksum_xor, __ATOMIC_RELAXED);
    const uint32_t r_flags  = __atomic_load_n(&entry->flags, __ATOMIC_RELAXED);
    const uint32_t r_max_l1 = __atomic_load_n(&entry->max_l1_blk_hint, __ATOMIC_RELAXED);
    uint32_t r_res[5]{};
    bool any_res_nz = false;
    for (int k = 0; k < 5; ++k) {
      r_res[k] = __atomic_load_n(&entry->reserved[k], __ATOMIC_RELAXED);
      if (r_res[k] != 0u) any_res_nz = true;
    }

    uint32_t raw_blks[glimmer_qsa4m::kMaxOrbitalForced]{};
    const uint32_t read_n = (r_count <= static_cast<uint32_t>(glimmer_qsa4m::kMaxOrbitalForced))
                                ? r_count
                                : 0u;
    for (uint32_t i = 0u; i < read_n; ++i) {
      raw_blks[i] = __atomic_load_n(&entry->blk_ids[i], __ATOMIC_RELAXED);
    }

    host_c2c_acquire_fence();
    const uint32_t s_commit = __atomic_load_n(&entry->seq_commit, __ATOMIC_ACQUIRE);
    const uint32_t s2       = __atomic_load_n(&entry->seq_gen, __ATOMIC_ACQUIRE);
    if (s_commit != s1 || s2 != s1) {
      out.status   = glimmer_qsa4m::ORBITAL_STATUS_TORN;
      out.seq_seen = s1;
      continue;
    }

    out.seq_seen  = s1;
    out.raw_count = r_count;

    if (r_magic != glimmer_qsa4m::kQsa4MTierMagic) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_MAGIC;
      return out;
    }
    if (r_hash == 0ULL || r_hash != expected_tier_hash) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_HASH;
      return out;
    }
    if (r_slot != expected_slot_id) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_SLOT_MISMATCH;
      return out;
    }
    if (r_count > static_cast<uint32_t>(glimmer_qsa4m::kMaxOrbitalForced)) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_COUNT;
      return out;
    }
    if (any_res_nz || r_flags > 1u || (r_count > 0u && r_flags != 1u)) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_CHECKSUM;
      return out;
    }

    uint32_t ck = glimmer_qsa4m::compute_orbital_meta_xor(
        r_magic, r_hash, r_slot, r_count, r_qpos, r_flags, r_max_l1, r_res);
    for (uint32_t i = 0u; i < r_count; ++i) {
      ck ^= glimmer_qsa4m::orbital_blk_mix(raw_blks[i], i);
    }
    if (ck != r_ck_exp) {
      out.status = glimmer_qsa4m::ORBITAL_STATUS_BAD_CHECKSUM;
      return out;
    }

    uint32_t valid_n = 0u;
    for (uint32_t i = 0u; i < r_count && valid_n < kMaxRecalledBlks; ++i) {
      const uint32_t b = raw_blks[i];
      if (b >= bound_l1) continue;
      bool dup = false;
      for (uint32_t j = 0u; j < valid_n; ++j) {
        if (out.blk_ids[j] == b) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        out.blk_ids[valid_n++] = b;
      }
    }
    out.valid_cnt = valid_n;
    out.status    = glimmer_qsa4m::ORBITAL_STATUS_OK;
    return out;
  }

  return out;
}

// =============================================================================
// 4. Unified Narmer-Orbital 100M Recall Runtime (Lazy GPU + Bounded Host LRU)
// =============================================================================

struct NarmerOrbitalStats {
  uint64_t sealed_blocks_total     = 0;
  uint64_t nvme_spilled_slabs      = 0;
  double   nvme_spilled_mib        = 0.0;
  uint64_t recalled_blocks_loaded  = 0;
  uint64_t recalled_cache_hits     = 0;
  uint64_t recalled_nvme_reads     = 0;
  uint64_t recalled_crc_errors     = 0;
  uint64_t recalled_ring_rejects   = 0;
  uint64_t staging_bytes           = 0;
};

struct NarmerOrbitalConfig {
  glimmer_nope_gist::KvCompactionMode mode =
      glimmer_nope_gist::KvCompactionMode::DISABLED_LOSSLESS_8085;
  uint32_t tier_magic          = 0u;     // Must be glimmer_qsa4m::kQsa4MTierMagic
  uint64_t tier_commit_hash    = 0ULL;   // Must be non-zero
  int32_t  max_slots           = glimmer_qsa4m::kQsa4MMaxSlots;
  size_t   max_cpu_slabs       = kDefaultMaxCpuSlabs; // Bounded 2 MiB host LRU cache
  bool     eager_spill_full    = true;   // Spill immediately once a slab hits 17/17 L1 blocks

  static NarmerOrbitalConfig superluminal_8086(
      uint64_t commit_hash,
      int32_t  slots     = glimmer_qsa4m::kQsa4MMaxSlots,
      size_t   cpu_slabs = kDefaultMaxCpuSlabs) noexcept {
    NarmerOrbitalConfig c{};
    c.mode             = (commit_hash != 0ULL)
                             ? glimmer_nope_gist::KvCompactionMode::NARMER_NOPE_FP4_8086
                             : glimmer_nope_gist::KvCompactionMode::DISABLED_LOSSLESS_8085;
    c.tier_magic       = (commit_hash != 0ULL) ? glimmer_qsa4m::kQsa4MTierMagic : 0u;
    c.tier_commit_hash = commit_hash;
    c.max_slots        = slots;
    c.max_cpu_slabs    = (cpu_slabs > 0u) ? cpu_slabs : 1u;
    c.eager_spill_full = true;
    return c;
  }

  bool is_armed() const noexcept {
    return (mode == glimmer_nope_gist::KvCompactionMode::NARMER_NOPE_FP4_8086) &&
           (tier_magic == glimmer_qsa4m::kQsa4MTierMagic) &&
           (tier_commit_hash != 0ULL) &&
           (max_slots > 0) &&
           (max_slots <= glimmer_qsa4m::kQsa4MMaxSlots);
  }
};

class NarmerOrbitalRuntime {
 public:
  bool ready = false;

  NarmerOrbitalRuntime() = default;
  ~NarmerOrbitalRuntime() { destroy(); }
  NarmerOrbitalRuntime(const NarmerOrbitalRuntime&) = delete;
  NarmerOrbitalRuntime& operator=(const NarmerOrbitalRuntime&) = delete;

  // Fail-closed init: refuses lossless (:8085) mode, wrong tier_magic, or zero hash
  // with 0 B allocated!
  bool init(const NarmerOrbitalConfig& cfg) {
    destroy();
    if (!cfg.is_armed() || cfg.max_cpu_slabs == 0u) {
      return false;
    }

    if (cudaMalloc(&d_staging_, kStagingBytes) != cudaSuccess) {
      d_staging_ = nullptr;
      return false;
    }

    void* raw_h = nullptr;
    if (::posix_memalign(&raw_h, kSlabAlign, kStagingBytes) != 0 || raw_h == nullptr) {
      destroy();
      return false;
    }
    h_staging_ = static_cast<uint8_t*>(raw_h);
    std::memset(h_staging_, 0, kStagingBytes);

    cfg_   = cfg;
    slots_.assign(static_cast<size_t>(cfg.max_slots), SlotState{});
    stats_ = NarmerOrbitalStats{};
    stats_.staging_bytes = kStagingBytes;
    ready  = true;
    return true;
  }

  void destroy() {
    if (d_staging_) {
      (void)cudaFree(d_staging_);
      d_staging_ = nullptr;
    }
    if (h_staging_) {
      std::free(h_staging_);
      h_staging_ = nullptr;
    }
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : cache_) {
      std::free(kv.second.data);
    }
    cache_.clear();
    lru_.clear();
    occupied_masks_.clear();
    slots_.clear();
    cfg_   = NarmerOrbitalConfig{};
    stats_ = NarmerOrbitalStats{};
    ready  = false;
  }

  size_t staging_bytes() const noexcept {
    return ready ? kStagingBytes : 0u;
  }

  uint32_t max_sealed_l1_excl(int32_t slot_id) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!ready || slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return 0u;
    return slots_[static_cast<size_t>(slot_id)].max_sealed_l1_excl;
  }

  NarmerOrbitalStats stats(const glimmer_qsa4m::GlimmerNvmeKvPager* pager = nullptr) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    NarmerOrbitalStats s = stats_;
    if (pager && pager->is_initialized()) {
      s.nvme_spilled_slabs = pager->stats().slabs_spilled;
      s.nvme_spilled_mib   = static_cast<double>(s.nvme_spilled_slabs) * 2.0;
    }
    return s;
  }

  size_t cached_slab_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return cache_.size();
  }

  // Seal `n_tokens` (exact multiple of 32!) starting at `src_slot0` in `frame` under
  // logical token position `logical_pos0` (`0 <= logical_pos0`, `logical_pos0 + n_tokens <= 100M`).
  bool seal_from_frame(
      int32_t                                        slot_id,
      const glimmer_nope_gist::NoPeGistFrameDevice&  frame,
      int32_t                                        src_slot0,
      int32_t                                        n_tokens,
      uint64_t                                       logical_pos0,
      glimmer_qsa4m::GlimmerNvmeKvPager&             pager,
      cudaStream_t                                   stream = nullptr) {
    if (!ready || !frame.ready || !frame.cfg.is_enabled() || !pager.is_initialized()) {
      return false;
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return false;
    if (frame.cfg.num_heads() != kNumHeads || frame.cfg.head_dim != kHeadDim) return false;
    if (n_tokens <= 0 || (n_tokens % kL1Tokens) != 0) return false;
    if (src_slot0 < 0 || src_slot0 + n_tokens > frame.cfg.frame_cap()) return false;
    if ((logical_pos0 % static_cast<uint64_t>(kL1Tokens)) != 0ULL) return false;
    if (logical_pos0 > static_cast<uint64_t>(kMaxCtx) ||
        static_cast<uint64_t>(n_tokens) > (static_cast<uint64_t>(kMaxCtx) - logical_pos0)) {
      return false;
    }

    const int32_t total_blks = n_tokens / kL1Tokens;
    int32_t done_blks = 0;
    while (done_blks < total_blks) {
      const int32_t batch = std::min<int32_t>(
          static_cast<int32_t>(kStagingBlks), total_blks - done_blks);
      const size_t copy_bytes = static_cast<size_t>(batch) * kL1BlockBytes;

      k_narmer_orbital_extract_l1_from_frame<<<static_cast<unsigned>(kNumHeads), 256u, 0, stream>>>(
          frame.d_k_q, frame.d_k_sc, frame.d_v_q, frame.d_v_sc,
          d_staging_, frame.cfg.frame_cap(),
          src_slot0 + done_blks * kL1Tokens, batch);
      if (cudaGetLastError() != cudaSuccess) return false;
      if (cudaMemcpyAsync(h_staging_, d_staging_, copy_bytes,
                          cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
      }
      if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

      for (int32_t i = 0; i < batch; ++i) {
        const uint32_t blk_id = static_cast<uint32_t>(
            (logical_pos0 / static_cast<uint64_t>(kL1Tokens)) +
            static_cast<uint64_t>(done_blks + i));
        if (!seal_packed_l1_block_host(
                slot_id, blk_id,
                h_staging_ + static_cast<size_t>(i) * kL1BlockBytes,
                pager)) {
          return false;
        }
      }
      done_blks += batch;
    }
    return true;
  }

  // Seal a single packed 119,808 B 32-token L1 block at logical `blk_id` (< 3,125,000).
  bool seal_packed_l1_block_host(
      int32_t                            slot_id,
      uint32_t                           blk_id,
      const uint8_t*                     blk_bytes,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    if (!ready || !blk_bytes || !pager.is_initialized()) return false;
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) return false;
    if (blk_id >= kMaxL1Blks) return false;

    const uint32_t slab_idx     = blk_id / kL1BlksPerSlab;
    const uint32_t slot_in_slab = blk_id % kL1BlksPerSlab;
    const uint64_t key          = pack_key(slot_id, slab_idx);
    const size_t   byte_off     = static_cast<size_t>(slot_in_slab) * kL1BlockBytes;

    std::lock_guard<std::mutex> lk(mu_);
    CacheEntry* entry = get_or_load_slab_locked(slot_id, slab_idx, /*allow_alloc_new=*/true, pager);
    if (!entry) return false;

    std::memcpy(entry->data + byte_off, blk_bytes, kL1BlockBytes);
    entry->occupied_mask |= (1u << slot_in_slab);
    entry->dirty = true;
    occupied_masks_[key] = entry->occupied_mask;

    auto& ss = slots_[static_cast<size_t>(slot_id)];
    if (blk_id + 1u > ss.max_sealed_l1_excl) {
      ss.max_sealed_l1_excl = blk_id + 1u;
    }
    ++stats_.sealed_blocks_total;

    if (cfg_.eager_spill_full && entry->occupied_mask == kFullSlabMask) {
      if (!spill_entry_locked(slot_id, slab_idx, *entry, pager)) {
        return false;
      }
    }
    return true;
  }

  // Force all dirty cached slabs for `slot_id` (or all slots if `slot_id < 0`) to NVMe.
  bool flush_dirty_slabs(int32_t slot_id, glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    if (!ready || !pager.is_initialized()) return false;
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : cache_) {
      const int32_t  s   = static_cast<int32_t>(static_cast<uint32_t>(kv.first >> 32));
      const uint32_t idx = static_cast<uint32_t>(kv.first & 0xFFFFFFFFULL);
      if (slot_id >= 0 && s != slot_id) continue;
      if (kv.second.dirty) {
        if (!spill_entry_locked(s, idx, kv.second, pager)) return false;
      }
    }
    return true;
  }

  // Drop clean/spilled slabs from the CPU LRU cache (useful for deterministic NVMe readback tests
  // and memory pressure reclamation). Returns number of evicted slabs.
  size_t drop_cached_slabs(
      int32_t                            slot_id,
      bool                               flush_dirty,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    std::lock_guard<std::mutex> lk(mu_);
    size_t dropped = 0u;
    for (auto it = cache_.begin(); it != cache_.end(); ) {
      const int32_t  s   = static_cast<int32_t>(static_cast<uint32_t>(it->first >> 32));
      const uint32_t idx = static_cast<uint32_t>(it->first & 0xFFFFFFFFULL);
      if (slot_id >= 0 && s != slot_id) {
        ++it;
        continue;
      }
      if (it->second.dirty) {
        if (!flush_dirty || !pager.is_initialized() ||
            !spill_entry_locked(s, idx, it->second, pager)) {
          ++it;
          continue;
        }
      }
      lru_.erase(it->second.lru_it);
      std::free(it->second.data);
      it = cache_.erase(it);
      ++dropped;
    }
    return dropped;
  }

  // Read `orbital_ring[slot_id]` via seqlock, validate & dedup up to 8 exact 32-tok L1 blocks,
  // fetch missing slabs from `nvme_pager` (CRC32C verified!), and scatter verbatim NVFP4 K/V
  // into `[recalled_offset() .. recalled_offset() + 256)` while zeroing all unused lanes.
  //
  // Fail-closed contract:
  //   - Invalid/torn/wrong-tier/wrong-slot/bad-checksum ring entry -> zeroes `recalled[256]`,
  //     increments `recalled_ring_rejects`, returns `ORBITAL_STATUS_*`.
  //   - CRC32C corruption or missing slab on NVMe -> does NOT copy corrupt bytes into GPU,
  //     zeroes `recalled[256]`, increments `recalled_crc_errors`, returns `CORRUPT_CRC`!
  //
  // O1a future hook: before scattering recalled blocks, a streamed cold `nvfp4_kscan` CUDA
  // scoring kernel can populate the ring block list directly from NVMe slabs instead of
  // relying on lightweight `bbox`/`centroid`/`sub16` sketches.
  glimmer_qsa4m::PagerStatus refresh_recalled_from_ring(
      int32_t                                           slot_id,
      glimmer_nope_gist::NoPeGistFrameDevice&           frame,
      const glimmer_qsa4m::GlimmerOrbitalForcedBlocks*  ring,
      int32_t                                           ring_slots,
      uint64_t                                          expected_tier_hash,
      glimmer_qsa4m::GlimmerNvmeKvPager&                pager,
      cudaStream_t                                      stream = nullptr,
      bool                                              force_refresh = false,
      glimmer_qsa4m::GlimmerOrbitalStatus*              out_ring_status = nullptr,
      uint32_t*                                         out_loaded_blks = nullptr) {
    if (out_ring_status) *out_ring_status = glimmer_qsa4m::ORBITAL_STATUS_NONE;
    if (out_loaded_blks) *out_loaded_blks = 0u;
    if (!ready || !frame.ready || !frame.cfg.is_enabled()) {
      return glimmer_qsa4m::PagerStatus::INVALID_ARG;
    }
    if (slot_id < 0 || static_cast<size_t>(slot_id) >= slots_.size()) {
      return glimmer_qsa4m::PagerStatus::INVALID_ARG;
    }
    if (frame.cfg.recalled_cap != static_cast<int32_t>(kRecalledCap) ||
        frame.cfg.num_heads() != kNumHeads || frame.cfg.head_dim != kHeadDim) {
      return glimmer_qsa4m::PagerStatus::INVALID_ARG;
    }

    uint32_t max_l1_excl = 0u;
    uint32_t last_seq    = 0u;
    {
      std::lock_guard<std::mutex> lk(mu_);
      max_l1_excl = slots_[static_cast<size_t>(slot_id)].max_sealed_l1_excl;
      last_seq    = slots_[static_cast<size_t>(slot_id)].last_ring_seq;
    }

    const OrbitalRingReadResult rr = host_read_orbital_forced_seqlock(
        ring, ring_slots, slot_id, expected_tier_hash, max_l1_excl);
    if (out_ring_status) *out_ring_status = rr.status;

    if (rr.status == glimmer_qsa4m::ORBITAL_STATUS_NONE) {
      return glimmer_qsa4m::PagerStatus::OK;
    }
    if (rr.status != glimmer_qsa4m::ORBITAL_STATUS_OK) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.recalled_ring_rejects;
        slots_[static_cast<size_t>(slot_id)].last_ring_seq = 0u;
        slots_[static_cast<size_t>(slot_id)].active_recalled_count = 0u;
      }
      (void)scatter_recalled_locked_free(frame, 0, stream);
      return glimmer_qsa4m::PagerStatus::INVALID_ARG;
    }

    if (!force_refresh && rr.seq_seen == last_seq && rr.seq_seen != 0u) {
      if (out_loaded_blks) {
        std::lock_guard<std::mutex> lk(mu_);
        *out_loaded_blks = slots_[static_cast<size_t>(slot_id)].active_recalled_count;
      }
      return glimmer_qsa4m::PagerStatus::OK;
    }

    uint32_t loaded = 0u;
    glimmer_qsa4m::PagerStatus err_status = glimmer_qsa4m::PagerStatus::OK;

    {
      std::lock_guard<std::mutex> lk(mu_);
      for (uint32_t i = 0u; i < rr.valid_cnt && loaded < kMaxRecalledBlks; ++i) {
        const uint32_t blk_id       = rr.blk_ids[i];
        const uint32_t slab_idx     = blk_id / kL1BlksPerSlab;
        const uint32_t slot_in_slab = blk_id % kL1BlksPerSlab;
        const uint64_t key          = pack_key(slot_id, slab_idx);

        auto oit = occupied_masks_.find(key);
        if (oit == occupied_masks_.end() || (oit->second & (1u << slot_in_slab)) == 0u) {
          continue;  // Block was never sealed; never expose uninitialized memory!
        }

        auto cit = cache_.find(key);
        if (cit != cache_.end()) {
          lru_.splice(lru_.begin(), lru_, cit->second.lru_it);
          ++stats_.recalled_cache_hits;
          std::memcpy(h_staging_ + static_cast<size_t>(loaded) * kL1BlockBytes,
                      cit->second.data + static_cast<size_t>(slot_in_slab) * kL1BlockBytes,
                      kL1BlockBytes);
          ++loaded;
          continue;
        }

        if (!pager.is_initialized()) {
          err_status = glimmer_qsa4m::PagerStatus::NOT_SPILLED;
          break;
        }

        glimmer_qsa4m::PagerStatus pst = glimmer_qsa4m::PagerStatus::OK;
        CacheEntry* entry = load_slab_from_pager_locked(
            slot_id, slab_idx, oit->second, pager, pst);
        if (!entry || pst != glimmer_qsa4m::PagerStatus::OK) {
          if (pst == glimmer_qsa4m::PagerStatus::CORRUPT_CRC) {
            ++stats_.recalled_crc_errors;
          }
          err_status = (pst != glimmer_qsa4m::PagerStatus::OK)
                           ? pst
                           : glimmer_qsa4m::PagerStatus::IO_ERROR;
          break;
        }

        std::memcpy(h_staging_ + static_cast<size_t>(loaded) * kL1BlockBytes,
                    entry->data + static_cast<size_t>(slot_in_slab) * kL1BlockBytes,
                    kL1BlockBytes);
        ++loaded;
      }

      if (err_status != glimmer_qsa4m::PagerStatus::OK) {
        slots_[static_cast<size_t>(slot_id)].last_ring_seq = 0u;
        slots_[static_cast<size_t>(slot_id)].active_recalled_count = 0u;
      } else {
        slots_[static_cast<size_t>(slot_id)].last_ring_seq = rr.seq_seen;
        slots_[static_cast<size_t>(slot_id)].active_recalled_count = loaded;
        stats_.recalled_blocks_loaded += static_cast<uint64_t>(loaded);
      }
    }

    if (err_status != glimmer_qsa4m::PagerStatus::OK) {
      // Fail-closed: wipe recalled[256] so zero stale or corrupted bytes remain!
      (void)scatter_recalled_locked_free(frame, 0, stream);
      return err_status;
    }

    if (loaded > 0u) {
      const size_t copy_bytes = static_cast<size_t>(loaded) * kL1BlockBytes;
      if (cudaMemcpyAsync(d_staging_, h_staging_, copy_bytes,
                          cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return glimmer_qsa4m::PagerStatus::IO_ERROR;
      }
    }

    if (!scatter_recalled_locked_free(frame, static_cast<int32_t>(loaded), stream)) {
      return glimmer_qsa4m::PagerStatus::IO_ERROR;
    }
    if (out_loaded_blks) *out_loaded_blks = loaded;
    return glimmer_qsa4m::PagerStatus::OK;
  }

  // Strictly release all cached slabs, masks, and slot counters for `slot_id`.
  void evict_slot(int32_t slot_id, glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    if (slot_id < 0) return;
    {
      std::lock_guard<std::mutex> lk(mu_);
      for (auto it = cache_.begin(); it != cache_.end(); ) {
        const int32_t s = static_cast<int32_t>(static_cast<uint32_t>(it->first >> 32));
        if (s == slot_id) {
          lru_.erase(it->second.lru_it);
          std::free(it->second.data);
          it = cache_.erase(it);
        } else {
          ++it;
        }
      }
      for (auto it = occupied_masks_.begin(); it != occupied_masks_.end(); ) {
        const int32_t s = static_cast<int32_t>(static_cast<uint32_t>(it->first >> 32));
        if (s == slot_id) {
          it = occupied_masks_.erase(it);
        } else {
          ++it;
        }
      }
      if (static_cast<size_t>(slot_id) < slots_.size()) {
        slots_[static_cast<size_t>(slot_id)] = SlotState{};
      }
    }
    if (pager.is_initialized()) {
      pager.evict_slot(slot_id);
    }
  }

 private:
  struct SlotState {
    uint32_t max_sealed_l1_excl    = 0u;
    uint32_t last_ring_seq         = 0u;
    uint32_t active_recalled_count = 0u;
  };

  struct CacheEntry {
    uint8_t*                      data          = nullptr;  // 4096B-aligned 2 MiB host buffer
    uint32_t                      occupied_mask = 0u;       // 17-bit mask of sealed L1 slots
    bool                          dirty         = false;
    std::list<uint64_t>::iterator lru_it{};
  };

  static constexpr uint64_t pack_key(int32_t slot_id, uint32_t slab_idx) noexcept {
    return (static_cast<uint64_t>(static_cast<uint32_t>(slot_id)) << 32) |
           static_cast<uint64_t>(slab_idx);
  }

  bool scatter_recalled_locked_free(
      glimmer_nope_gist::NoPeGistFrameDevice& frame,
      int32_t                                 n_valid,
      cudaStream_t                            stream) const noexcept {
    k_narmer_orbital_scatter_recalled_to_frame<<<static_cast<unsigned>(kNumHeads), 256u, 0, stream>>>(
        (n_valid > 0) ? d_staging_ : nullptr,
        frame.d_k_q, frame.d_k_sc, frame.d_v_q, frame.d_v_sc,
        frame.d_mass, frame.d_attn_bias,
        frame.cfg.frame_cap(), frame.cfg.recalled_offset(), n_valid);
    if (cudaGetLastError() != cudaSuccess) return false;
    return cudaStreamSynchronize(stream) == cudaSuccess;
  }

  bool spill_entry_locked(
      int32_t                            slot_id,
      uint32_t                           slab_idx,
      CacheEntry&                        entry,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    if (!pager.spill_slab_host(slot_id, slab_idx, entry.data)) {
      return false;
    }
    entry.dirty = false;
    return true;
  }

  bool make_room_locked(glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    while (cache_.size() >= cfg_.max_cpu_slabs && !lru_.empty()) {
      const uint64_t vic_key = lru_.back();
      auto vit = cache_.find(vic_key);
      if (vit == cache_.end()) {
        lru_.pop_back();
        continue;
      }
      const int32_t  vs   = static_cast<int32_t>(static_cast<uint32_t>(vic_key >> 32));
      const uint32_t vidx = static_cast<uint32_t>(vic_key & 0xFFFFFFFFULL);
      if (vit->second.dirty) {
        if (!spill_entry_locked(vs, vidx, vit->second, pager)) {
          return false;
        }
      }
      std::free(vit->second.data);
      cache_.erase(vit);
      lru_.pop_back();
    }
    return true;
  }

  CacheEntry* alloc_cache_entry_locked(
      uint64_t                           key,
      uint32_t                           occupied_mask,
      bool                               zero_init,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    if (!make_room_locked(pager)) return nullptr;
    void* raw = nullptr;
    if (::posix_memalign(&raw, kSlabAlign, kSlabBytes) != 0 || raw == nullptr) {
      return nullptr;
    }
    if (zero_init) {
      std::memset(raw, 0, kSlabBytes);
    }
    lru_.push_front(key);
    CacheEntry e{};
    e.data          = static_cast<uint8_t*>(raw);
    e.occupied_mask = occupied_mask;
    e.dirty         = false;
    e.lru_it        = lru_.begin();
    auto res = cache_.emplace(key, e);
    return &res.first->second;
  }

  CacheEntry* load_slab_from_pager_locked(
      int32_t                            slot_id,
      uint32_t                           slab_idx,
      uint32_t                           occupied_mask,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager,
      glimmer_qsa4m::PagerStatus&        out_status) {
    out_status = glimmer_qsa4m::PagerStatus::OK;
    if (!make_room_locked(pager)) {
      out_status = glimmer_qsa4m::PagerStatus::IO_ERROR;
      return nullptr;
    }
    void* raw = nullptr;
    if (::posix_memalign(&raw, kSlabAlign, kSlabBytes) != 0 || raw == nullptr) {
      out_status = glimmer_qsa4m::PagerStatus::IO_ERROR;
      return nullptr;
    }
    const glimmer_qsa4m::PagerStatus pst =
        pager.prefetch_slab_host_status(slot_id, slab_idx, raw);
    ++stats_.recalled_nvme_reads;
    if (pst != glimmer_qsa4m::PagerStatus::OK) {
      std::free(raw);
      out_status = pst;
      return nullptr;
    }
    const uint64_t key = pack_key(slot_id, slab_idx);
    lru_.push_front(key);
    CacheEntry e{};
    e.data          = static_cast<uint8_t*>(raw);
    e.occupied_mask = occupied_mask;
    e.dirty         = false;
    e.lru_it        = lru_.begin();
    auto res = cache_.emplace(key, e);
    return &res.first->second;
  }

  CacheEntry* get_or_load_slab_locked(
      int32_t                            slot_id,
      uint32_t                           slab_idx,
      bool                               allow_alloc_new,
      glimmer_qsa4m::GlimmerNvmeKvPager& pager) {
    const uint64_t key = pack_key(slot_id, slab_idx);
    auto it = cache_.find(key);
    if (it != cache_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second.lru_it);
      return &it->second;
    }
    if (pager.is_spilled(slot_id, slab_idx)) {
      const uint32_t mask = (occupied_masks_.count(key) > 0u) ? occupied_masks_[key] : 0u;
      glimmer_qsa4m::PagerStatus pst = glimmer_qsa4m::PagerStatus::OK;
      return load_slab_from_pager_locked(slot_id, slab_idx, mask, pager, pst);
    }
    if (!allow_alloc_new) return nullptr;
    return alloc_cache_entry_locked(key, 0u, /*zero_init=*/true, pager);
  }

  mutable std::mutex                      mu_;
  NarmerOrbitalConfig                     cfg_{};
  uint8_t*                                d_staging_ = nullptr;
  uint8_t*                                h_staging_ = nullptr;
  std::vector<SlotState>                  slots_;
  std::unordered_map<uint64_t, CacheEntry> cache_;
  std::list<uint64_t>                     lru_;
  std::unordered_map<uint64_t, uint32_t>  occupied_masks_;
  NarmerOrbitalStats                      stats_{};
};

}  // namespace glimmer_narmer_orbital

#endif  // STRATA_GLIMMER_NARMER_ORBITAL_CUH
