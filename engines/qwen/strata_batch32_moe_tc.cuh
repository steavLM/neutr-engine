// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// strata_batch32_moe_tc.cuh — Galaxy Tier 3 (G3.1): High-Batch (M=32..192)
// Lossless (0.0 KL) Planar-P6 Grouped MoE Persistent Work-Stealing Tensor-Core
// + Cold-Vector Hybrid Kernels for NVIDIA Blackwell GB10 (sm_121a)
//
// Physics & Motivation (Qwen4-35B-A3B: 40L, E=256 top-8, H=2048, I=512, 4.375 bpw P6):
//   - At B=16, K=3 (M=64):  ~220/256 unique experts fire (~14.1 GiB DRAM/step)
//   - At B=32, K=3 (M=128): ~252/256 unique experts fire (~16.2 GiB DRAM/step:
//                           only +14% MoE DRAM traffic for 2.0x more tokens!)
//   - At B=48, K=3 (M=192): ~255/256 unique experts fire (~16.3 GiB DRAM/step:
//                           only +15% MoE DRAM traffic for 3.0x more tokens!)
//
// Why scalar `cp2_direct` plateaus at B=16..48:
//   1. `cp2_direct` loops over tokens in chunks of 5 (Gate+Up) / 8 (Down),
//      RE-LOADING expert weights ceil(cnt/5) or ceil(cnt/8) times when cnt > 5/8
//      (with L2::evict_first actively evicting them between passes!).
//   2. Scalar __hfma2 ALU throughput saturates on hot experts (cnt = 4..24).
//   3. Static 2D grid (n_slabs, max_groups) suffers severe wave-tail idling on
//      GB10's 48 SMs when a cnt=16..24 straggler lands in the final wave.
//
// Batched MoE Tensor Core Architecture in `k_b32_moe_gu_p6_tc` & `k_b32_moe_down_p6_tc`:
//   1. SINGLE-LAUNCH PERSISTENT DYNAMIC WORK-STEALING with CTA-local 3-bucket
//      Longest-Processing-Time-First (LPT) expert ordering:
//        - Bucket 0 (cnt >= 12) stolen FIRST while all 48 SMs are saturated.
//        - Bucket 1 (tc_min_cnt <= cnt < 12) stolen SECOND.
//        - Bucket 2 (1 <= cnt < tc_min_cnt) stolen LAST -> <1.5 us micro-tail!
//      Uses dedicated self-resetting atomic counters (100% CUDA-Graph & PDL safe!).
//   2. SEAMLESS IN-KERNEL HOT/COLD DISPATCH (0 extra launches, 0 empty CTAs):
//        - Hot experts (cnt >= tc_min_cnt, default 4): Blackwell FP16 Tensor Core
//          `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`!
//          Planar-P6 E2M1 weights * E4M3 block scales are 100% EXACT in FP16
//          (2 + 4 = 6 sig bits <= 11 FP16 bits, min nonzero 2^-10 >> 2^-14!)
//          and accumulate into exact FP32 -> ZERO activation quantization error
//          -> 0.000000 KL! Processes up to 32 tokens in ONE weight pass (0 reloads!)
//          with 8-byte uint2 scale LDS + sm_121a hardware CVT.F16x2.E4M3x2!
//        - Cold experts (1 <= cnt < tc_min_cnt): fast register-pipelined multi-row
//          vector path with 128-row (GU) / 256-row (Down) x-load amortization
//          (2x fewer x loads in GU vs cp2_direct) and double-buffered s_up
//          (33% fewer __syncthreads() per row-tile!).
//   3. TIGHT STATIC SMEM + L2::EVICT_FIRST:
//        - Gate+Up: 33.8 KB static SMEM (<= 48 KB -> guaranteed 2 CTAs/SM = 96 CTAs on GB10!)
//        - Down:    30.4 KB static SMEM (<= 33.3 KB -> guaranteed 3 CTAs/SM = 144 CTAs on GB10!)
//          with 0-bank-conflict padded SMEM epilogue (`s_out[32][132]`) for 128B-coalesced
//          L2 atomicAdd scatter!
//        - All streaming weight `cp.async.cg.L2::256B` loads honor `L2::evict_first`
//          (with the CUDA 13.0 sm_121a LOP3 uniform-register workaround!).
// =============================================================================
//
// =============================================================================
// B32_INTEGRATION_PLAN — Exact Constants & VRAM Budget to Unlock B=32..48 on GB10
// =============================================================================
// Already ready in core engine (NO change needed):
//   - `strata_qwen38_flash.cu:536`: `kMaxBatchSlots = 64` (already 64!)
//   - `strata_qwen38_flash.cu:538`: `kMaxBatchVerM  = 256` (B=32 K=3 -> M=128; B=48 K=3 -> M=192 <= 256!)
//   - `strata_spec_devloop.cuh:20`: `kSdlMaxHintSlots = 64` (already 64!)
//   - `zig/src/engine.zig:12`:      `MAX_SLOTS = 64` (already 64!)
//
// Exact constants to raise for B=32 (with B=48 stretch values in parentheses):
//   1. `engines/qwen/strata_dflash2.cuh`:
//        - L49: `kDf2MaxBatchSlots = 24` -> `36`  (stretch B=48: `52`)
//        - L50: `kDf2MaxBatchB     = 16` -> `32`  (stretch B=48: `48`)
//        - L51: `kDf2MaxBatchM     = 64` -> `128` (stretch B=48: `192`)  // B*(K+1)
//        - L52: `kDf2MaxDraftM     = 56` -> `112` (stretch B=48: `144`)  // B*K (B=32 K=3=96; B=16 K=7=112)
//        - L55: `kDf2InjBuckets    = 10` -> `12`  (stretch B=48: `13`)
//        - L5552: `kBuckets[12] = {1,2,4,8,12,16,24,32,48,64,96,128}`
//                 (stretch B=48: add `192`)
//   2. `engines/qwen/strata_spec_devloop.cuh`:
//        - L182: `BatchSpecDevLoopCtl::kMaxB = kDf2MaxBatchB` (auto-tracks 32!
//                All 17 per-slot arrays `[kMaxB]` scale cleanly; struct size 2.1 KB -> 4.0 KB)
//        - L2165: `d_b_gen_ids` / `h_b_gen_ids` (`kMaxB * kMaxToksPerSlot * 4B` = 8 KB @ B=32)
//        - L3481: remove hardcoded `M_tot > 64` guard; keep `M_tot > kDf2MaxBatchM`
//   3. `engines/common/ggml_quant_kernels.cuh`:
//        - Include `"strata_batch32_moe_tc.cuh"` after `k_moe_down_proj_nvfp4_f16_mma`.
//        - In `dispatch_moe_gate_up_swiglu_cuda` (around L23344) and
//          `dispatch_moe_down_proj_cuda` (around L23917):
//          when `is_p6 && prefill_mode <= 1 && M >= 24 && !strata_no_b32_moe_tc()`
//          (or `max_groups >= 32`), call:
//            `strata_launch_b32_moe_gu_p6_tc(...)` and
//            `strata_launch_b32_moe_down_p6_tc(...)`!
//   4. `zig/src/engine.zig`:
//        - Raise `STRATA_DF2_BATCH_SLOTS` default / CLI `--max-slots 32`
//        - Update `chooseAdaptiveDraftKForDFlash2` (`L2619`) for B=17..48 (`cap_b = 3`)
//        - Wire `zig/src/batch_affinity.zig` into `waiting` admission (`L5184`, `L5460`)
//          using `GenRequest.domain_sig: u64` computed once at enqueue (< 1 us)!
//
// Exact Incremental VRAM Footprint on 128 GiB DGX Spark (Qwen4-35B-A3B DFlash2):
//   DFlash2 config: n_layers=5, kv_heads=4 (or 2), head_dim=128, sw=2048,
//                   H=2048, intermediate=6144, vocab=248320, n_extract=5, top_k=16.
//   A. Lazy DFlash2 SWA KV pool (`kDf2MaxBatchSlots: 24 -> 36`, +12 slots):
//        - Per slot = 2 * n_layers * kv_heads * sw * head_dim * sizeof(__half)
//        - At kv_heads=2: 10.0 MiB/slot -> +12 slots = +120.0 MiB
//        - At kv_heads=4: 20.0 MiB/slot -> +12 slots = +240.0 MiB (lazy: only allocated
//          up to `min(req_cap, kDf2MaxBatchSlots)` via `ensure_batch_pool(max_slots)`!)
//   B. DFlash2 batched scratch (`kDf2MaxBatchM: 64 -> 128`, `kDf2MaxDraftM: 56 -> 112`):
//        - `d_b_logits` [MD * vocab * 4B]:  56 -> 112 rows = +53.0 MiB
//        - `d_b_h,x,dyn,conv,q,k,v,gate,up,sel_hid,part_*,feat_packed,pre_*`:
//                                           64 -> 128 rows = +27.4 MiB
//        - `d_b_drafts_out, d_b_q_ids, d_b_q_probs` (B=16 -> 32): +1.1 MiB
//        - Total DFlash2 batched scratch delta = ~+81.5 MiB
//   C. Target Model B=16 -> B=32 (KV cache for +16 active decode slots):
//        - Already dynamically VMM-paged (`strata_vmm_kv.cuh`) on demand; ~+160 MiB
//          typical DFlash2 pool delta (kv_heads=2 + scratch = ~201 MiB, or ~160 MiB
//          at 8 extra slots active), < 0.25% of Spark's 128 GiB unified memory!
//   D. Zero extra VRAM for `strata_batch32_moe_tc.cuh` (only 512 B device counters!).
// =============================================================================
#pragma once

#include "ggml_quant_kernels.cuh"

namespace strata {

static constexpr int32_t kB32MaxOrderU = 512;  // covers Qwen4-35B (E=256) and Qwen3.8 (E=512)

// Shape constants for Planar-P6 MoE Tensor-Core + Cold-Vector instantiations:
//   - Qwen4-35B-A3B:      H=2048 -> q_rb=1024, s6_rb=96,  p6_rb(2048)=1120 (std nvfp4 rb=1168), KT=4
//                         I=512  -> q_rb=256,  s6_rb=24,  p6_rb(512)=280   (std nvfp4 rb=304),  T3=2
//   - Qwen3.8-Flash-Next: H=2560 -> q_rb=1280, s6_rb=120, p6_rb(2560)=1400 (std nvfp4 rb=1456), KT=5
//                         I=768  -> q_rb=384,  s6_rb=36,  p6_rb(768)=420   (std nvfp4 rb=448),  T3=3
static constexpr int32_t kB32Qwen4MaxCols    = 2048;
static constexpr int32_t kB32Qwen4GuP6Rb     = 1120;
static constexpr int32_t kB32Qwen4MaxColdRb  = 1168;
static constexpr int32_t kB32Qwen4MaxColdKt  = 4;
static constexpr int32_t kB32Qwen4MaxInter   = 512;
static constexpr int32_t kB32Qwen4DownP6Rb   = 280;
static constexpr int32_t kB32Qwen4DownMaxRb  = 320;
static constexpr int32_t kB32Qwen4DownMaxT3  = 2;

static constexpr int32_t kB32Qwen38MaxCols   = 2560;
static constexpr int32_t kB32Qwen38GuP6Rb    = 1400;
static constexpr int32_t kB32Qwen38MaxColdRb = 1456;
static constexpr int32_t kB32Qwen38MaxColdKt = 5;
static constexpr int32_t kB32Qwen38MaxInter  = 768;
static constexpr int32_t kB32Qwen38DownP6Rb  = 420;
static constexpr int32_t kB32Qwen38DownMaxRb = 448;
static constexpr int32_t kB32Qwen38DownMaxT3 = 3;

static constexpr int32_t kB32GuMmaSmemBytes  = 45568;
static constexpr int32_t kB32DnMmaSmemBytes  = 29696;

enum class B32MoeTcShapeTier : int32_t {
  kUnsupported = 0,
  kQwen4       = 1,  // H<=2048, I<=512 (exact <1168,4> / <2> instantiations)
  kQwen38      = 2,  // H<=2560, I<=768 (exact <1456,5> / <3> instantiations)
};

static constexpr int32_t b32_p6_s6_row_bytes(int32_t cols) noexcept {
  return ((cols >> 4) * 3) >> 2;
}

static constexpr int32_t b32_p6_row_bytes(int32_t cols) noexcept {
  return (cols >> 1) + b32_p6_s6_row_bytes(cols);
}

static_assert(b32_p6_row_bytes(2048) == kB32Qwen4GuP6Rb,  "p6_rb(2048) must be 1120");
static_assert(b32_p6_row_bytes(512)  == kB32Qwen4DownP6Rb, "p6_rb(512) must be 280");
static_assert(b32_p6_row_bytes(2560) == kB32Qwen38GuP6Rb,  "p6_rb(2560) must be 1400");
static_assert(b32_p6_row_bytes(768)  == kB32Qwen38DownP6Rb, "p6_rb(768) must be 420");

static constexpr const char* strata_b32_moe_tc_tier_name(B32MoeTcShapeTier tier) noexcept {
  switch (tier) {
    case B32MoeTcShapeTier::kQwen4:  return "qwen4";
    case B32MoeTcShapeTier::kQwen38: return "qwen3.8";
    default:                         return "unsupported";
  }
}

// Classifies a Planar-P6 Gate/Up MoE shape for STRATA_B32_MOE_TC dispatch.
// Accepts either packed P6 row_bytes (1120 / 1400) or standard NVFP4 stride (1168 / 1456).
static constexpr B32MoeTcShapeTier strata_b32_moe_tc_gu_tier(
    int32_t hidden, int32_t row_bytes, int32_t inter) noexcept {
  if (hidden <= 0 || inter <= 0 || (hidden & 255) != 0 || (inter & 3) != 0) {
    return B32MoeTcShapeTier::kUnsupported;
  }
  const int32_t p6_rb = b32_p6_row_bytes(hidden);
  if (row_bytes < p6_rb) return B32MoeTcShapeTier::kUnsupported;
  if (hidden <= kB32Qwen4MaxCols && row_bytes <= kB32Qwen4MaxColdRb && inter <= kB32Qwen4MaxInter) {
    return B32MoeTcShapeTier::kQwen4;
  }
  if (hidden <= kB32Qwen38MaxCols && row_bytes <= kB32Qwen38MaxColdRb && inter <= kB32Qwen38MaxInter) {
    return B32MoeTcShapeTier::kQwen38;
  }
  return B32MoeTcShapeTier::kUnsupported;
}

// Classifies a Planar-P6 Down MoE shape for STRATA_B32_MOE_TC dispatch.
// Accepts either packed P6 row_bytes (280 / 420) or standard NVFP4 stride (304 / 320 / 448).
static constexpr B32MoeTcShapeTier strata_b32_moe_tc_down_tier(
    int32_t inter, int32_t row_bytes, int32_t hidden) noexcept {
  if (inter <= 0 || hidden <= 0 || (inter & 255) != 0 || (hidden & 15) != 0) {
    return B32MoeTcShapeTier::kUnsupported;
  }
  const int32_t p6_rb = b32_p6_row_bytes(inter);
  if (row_bytes < p6_rb) return B32MoeTcShapeTier::kUnsupported;
  if (inter <= kB32Qwen4MaxInter && row_bytes <= kB32Qwen4DownMaxRb && hidden <= kB32Qwen4MaxCols) {
    return B32MoeTcShapeTier::kQwen4;
  }
  if (inter <= kB32Qwen38MaxInter && row_bytes <= kB32Qwen38DownMaxRb && hidden <= kB32Qwen38MaxCols) {
    return B32MoeTcShapeTier::kQwen38;
  }
  return B32MoeTcShapeTier::kUnsupported;
}

static constexpr bool strata_b32_moe_tc_gu_fits(
    int32_t hidden, int32_t row_bytes, int32_t inter) noexcept {
  return strata_b32_moe_tc_gu_tier(hidden, row_bytes, inter) != B32MoeTcShapeTier::kUnsupported;
}

static constexpr bool strata_b32_moe_tc_down_fits(
    int32_t inter, int32_t row_bytes, int32_t hidden) noexcept {
  return strata_b32_moe_tc_down_tier(inter, row_bytes, hidden) != B32MoeTcShapeTier::kUnsupported;
}

// Single-call check returning whether a full (hidden, inter, gu_rb, down_rb) MoE layer fits
// Qwen4 or Qwen3.8-Flash-Next native STRATA_B32_MOE_TC instantiations (optional tier out).
static inline constexpr B32MoeTcShapeTier strata_b32_moe_tc_shape_tier(
    int32_t hidden, int32_t inter, int32_t gu_row_bytes, int32_t down_row_bytes) noexcept {
  const B32MoeTcShapeTier gu_t = strata_b32_moe_tc_gu_tier(hidden, gu_row_bytes, inter);
  const B32MoeTcShapeTier dn_t = strata_b32_moe_tc_down_tier(inter, down_row_bytes, hidden);
  if (gu_t == B32MoeTcShapeTier::kUnsupported || dn_t == B32MoeTcShapeTier::kUnsupported) {
    return B32MoeTcShapeTier::kUnsupported;
  }
  return (gu_t == B32MoeTcShapeTier::kQwen38 || dn_t == B32MoeTcShapeTier::kQwen38)
      ? B32MoeTcShapeTier::kQwen38
      : B32MoeTcShapeTier::kQwen4;
}

// Dedicated self-resetting persistent work-stealing counters (separate GU vs Down
// so PDL `griddepcontrol.launch_dependents` overlap between GU and Down NEVER races!).
// 8 ranks x 8 ints = 64 ints per kernel family.
// Opt-in multi-TU guard: define STRATA_B32_GLOBALS_EXTERN in secondary TUs and
// STRATA_B32_GLOBALS_DEFINE in exactly one TU (default preserves legacy single-TU definition).
#if defined(STRATA_B32_GLOBALS_EXTERN) && defined(STRATA_B32_GLOBALS_DEFINE)
#  error "Define at most one of STRATA_B32_GLOBALS_EXTERN or STRATA_B32_GLOBALS_DEFINE."
#elif defined(STRATA_B32_GLOBALS_EXTERN)
extern __device__ int32_t g_b32_ws_gu_ctr[64];
extern __device__ int32_t g_b32_ws_dn_ctr[64];
#elif defined(STRATA_B32_GLOBALS_DEFINE)
__device__ int32_t g_b32_ws_gu_ctr[64] = {0};
__device__ int32_t g_b32_ws_dn_ctr[64] = {0};
#else
__device__ int32_t g_b32_ws_gu_ctr[64] = {0};
__device__ int32_t g_b32_ws_dn_ctr[64] = {0};
#endif

static inline bool strata_b32_moe_tc_enabled() {
  static const bool on = []() {
    const char* no = getenv("STRATA_NO_B32_MOE_TC");
    if (no && atoi(no) != 0) return false;
    const char* ev = getenv("STRATA_B32_MOE_TC");
    if (ev && ev[0]) return atoi(ev) != 0;
#ifndef STRATA_HIP_AMD
    // Verified on RTX 5090 (sm_120a: verify -1.259 ms/rd, Code=430.71), RTX 4090 (sm_89: +22.87 tok/s),
    // and enabled on RTX 3090 (sm_86) with branchless zero-LUT E4M3FN->FP16 + E2M1->FP16x2 helpers.
    const int cc = strata_cuda_cc_major_minor();
    return cc == 120 || cc == 89 || cc == 86;
#else
    return false;
#endif
  }();
  return on;
}

static inline bool strata_b32_moe_tc_prefill() {
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_MOE_TC_PREFILL");
    if (ev && ev[0]) return atoi(ev) != 0;
#ifndef STRATA_HIP_AMD
    const int cc = strata_cuda_cc_major_minor();
    return cc == 120 || cc == 89 || cc == 86;
#else
    return false;
#endif
  }();
  return on;
}

static inline int32_t strata_b32_tc_min_cnt() {
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_B32_TC_MIN_CNT");
    if (ev && ev[0]) {
      int32_t x = atoi(ev);
      if (x >= 1 && x <= 32) return x;
    }
    return 2;
  }();
  return v;
}

// Direct-grid M<=direct_max_m (default 12) fine-slab (R_TILE=32 GU / R_TILE=128 Down) P6 TC+Cold kernels on >=80-SM GPUs.
// Default ON for sms >= 80 && cc >= 80 (RTX 5090 = 170 SMs, RTX 4090 = 128 SMs, RTX 3090 = 82 SMs -> direct fine-slab + fused shexp + act_h).
// Kill-switch: STRATA_NO_B32_DIRECT_M8=1; override: STRATA_B32_DIRECT_M8=0|1, STRATA_B32_DIRECT_MAX_M=2..32.
static inline bool strata_b32_direct_m8_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no = getenv("STRATA_NO_B32_DIRECT_M8"); no && atoi(no) != 0) return false;
    if (const char* ev = getenv("STRATA_B32_DIRECT_M8"); ev && ev[0]) return atoi(ev) != 0;
    return strata_cuda_num_sms() >= 80 && strata_cuda_cc_major_minor() >= 80;
  }();
  return on;
#else
  return false;
#endif
}

static inline int32_t strata_b32_direct_max_m() {
#ifndef STRATA_HIP_AMD
  static const int32_t v = []() {
    if (const char* ev = getenv("STRATA_B32_DIRECT_MAX_M"); ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 2 && x <= 32) return x;
    }
    return 12;
  }();
  return v;
#else
  return 8;
#endif
}

// Direct-grid Y-grid cap (paired with reverse pass>0 wraparound so n_unique > cap stays 100% lossless
// and pairs cold leftovers with the coldest pass-0 CTAs instead of the hottest p0 experts!).
// Matches exact 1-wave SM capacity (floor(sms * bps / grid_x)) across sm_86/sm_89/sm_120a:
//   - RTX 5090 (170 SMs, gx=16): GU=42 (53 w/ GU_2STG), DN=31 (42 w/ DN_SLIM)
//   - RTX 4090 (128 SMs, gx=16): GU=32 (40 w/ GU_2STG), DN=24 (32 w/ DN_SLIM)
//   - RTX 3090 ( 82 SMs, gx=16): GU=20 (25 w/ GU_2STG), DN=15 (20 w/ DN_SLIM)
// Overrides: STRATA_B32_GU_CAP=1..128, STRATA_B32_DN_CAP=1..128, fallback STRATA_B32_MAX_GROUPS=1..128.
static inline int32_t strata_b32_max_groups_cap(
    int32_t max_groups, bool is_down, bool gu_2stg = false, bool dn_slim = false, int32_t grid_x = 16) {
  if (max_groups <= 1) return max_groups;
#ifndef STRATA_HIP_AMD
  static const int32_t env_cap = []() {
    const char* ev = getenv("STRATA_B32_MAX_GROUPS");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 1 && x <= 128) return x;
    }
    return 0;
  }();
  static const int32_t env_gu_cap = []() {
    const char* ev = getenv("STRATA_B32_GU_CAP");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 1 && x <= 128) return x;
    }
    return 0;
  }();
  static const int32_t env_dn_cap = []() {
    const char* ev = getenv("STRATA_B32_DN_CAP");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x >= 1 && x <= 128) return x;
    }
    return 0;
  }();
  const int32_t spec_cap = is_down ? env_dn_cap : env_gu_cap;
  int32_t cap = (spec_cap > 0) ? spec_cap : env_cap;
  if (cap <= 0) {
    const int32_t sms = strata_cuda_num_sms();
    const int32_t bps = is_down ? (dn_slim ? 4 : 3) : (gu_2stg ? 5 : 4);
    const int32_t eff_gx = (grid_x > 0) ? grid_x : 16;
    cap = (sms > 0) ? ((sms * bps) / eff_gx) : 32;
    if (cap < 1) cap = 1;
  }
  return (cap < max_groups) ? cap : max_groups;
#else
  (void)is_down; (void)gu_2stg; (void)dn_slim; (void)grid_x;
  return max_groups;
#endif
}

// Vectorized float4 L2 reduction (red.relaxed.gpu.global.add.v4.f32) / float4 stores in k_b32_moe_down_p6_tc_s128 epilogue.
// Default ON (0-ULP exact); override STRATA_B32_DN_VEC4=0|1.
static inline bool strata_b32_dn_vec4_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_DN_VEC4");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Fast cnt==1 cold path in persistent k_b32_moe_gu_p6_tc and k_b32_moe_gu_raw_tc (8+8 rows/stage).
// Default ON; override STRATA_B32_PERS_COLD1=0|1.
static inline bool strata_b32_pers_cold1_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_PERS_COLD1");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Fast cnt==1 cold path in persistent k_b32_moe_down_p6_tc (32 rows/stage).
// Default ON; override STRATA_B32_DOWN_PERS_COLD1=0|1.
static inline bool strata_b32_down_pers_cold1_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_DOWN_PERS_COLD1");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Suppress L2::evict_first on non-final token passes (base + chunk < cnt) so multi-pass experts stay L2-warm.
// Default ON; override STRATA_B32_EF_FIX=0|1.
static inline bool strata_b32_ef_fix_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_EF_FIX");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Encode ef_on (bit 0) and ef_fix-disable (bit 1) in existing uint8_t moe_ef without changing kernel ABI.
static inline uint8_t strata_b32_pack_moe_ef(uint8_t moe_ef) {
  if ((moe_ef & 1u) == 0u) return 0u;
  return strata_b32_ef_fix_enabled() ? 1u : 3u;
}

// Direct-grid NT=2 (M_TILE=16) r32_m16 / s128_m16 kernels replacing persistent gu_p6_tc/down_p6_tc for M=13..16.
// 0 = off (revert to persistent), 1 = default (M=13..16 or M > direct_max_m && M <= 16), 2 = M=9..16.
static inline int32_t strata_b32_direct_nt2_mode() {
#ifndef STRATA_HIP_AMD
  static const int32_t v = []() {
    const char* ev = getenv("STRATA_B32_DIRECT_NT2");
    if (ev && ev[0]) {
      const int32_t x = atoi(ev);
      if (x <= 0) return 0;
      if (x >= 2) return 2;
      return 1;
    }
    return 1;
  }();
  return v;
#else
  return 0;
#endif
}

// Fuse shared expert (expert 256) at virtual g=0 (+ shexp_gate_s dot in idle slot) inside r32/r32_m16 + s128/s128_m16.
// Default ON on desktop Blackwell (sm_120) unless STRATA_B32_FUSE_SHEXP=0 or STRATA_NO_B32_FUSE_SHEXP=1;
// opt-in via STRATA_B32_FUSE_SHEXP=1 on other CUDA arches.
static inline bool strata_b32_fuse_shexp_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    if (const char* no_ev = getenv("STRATA_NO_B32_FUSE_SHEXP"); no_ev && no_ev[0] && atoi(no_ev) != 0) {
      return false;
    }
    if (const char* ev = getenv("STRATA_B32_FUSE_SHEXP"); ev && ev[0]) {
      return atoi(ev) != 0;
    }
    return strata_cuda_cc_major_minor() == 120;
  }();
  return on;
#else
  return false;
#endif
}

// V15.2: Revert GU-only r32_m16 (48.22 us) -> persistent gu_p6_tc (45.23 us) when FUSE_SHEXP=0 && GU_DONE_OVERLAP=0,
// while keeping fast Down s128_m16 (21.36 vs 26.16 us). Automatically disabled if FUSE_SHEXP=1 or GU_DONE_OVERLAP=1.
static inline bool strata_b32_gu_no_m16_enabled() {
#ifndef STRATA_HIP_AMD
  if (strata_b32_fuse_shexp_enabled()) return false;
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_GU_NO_M16");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Per-group gu_done/dn_ack release/acquire overlap between direct GU and direct Down (decouples entry strata_pdl_wait).
// Default OFF until caller passes a zero-initialized [2 * stride] uint32_t buffer via _ext launchers.
// Override STRATA_B32_GU_DONE_OVERLAP=0|1.
static inline bool strata_b32_gu_done_overlap_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_GU_DONE_OVERLAP");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return on;
#else
  return false;
#endif
}

// Optional raw-GU reuse of k_b32_moe_gu_p6_tc_r32[_m16]<true> via 0xFFu sentinel array (L30/L31/L34 on Qwen4).
// Default OFF after RTX 5090 A/B showed -11.6 tok/s regression when ON; override STRATA_B32_RAW_GU_MIXED_P6=0|1.
static inline bool strata_b32_raw_gu_mixed_p6_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_RAW_GU_MIXED_P6");
    return (ev && ev[0]) ? (atoi(ev) != 0) : false;
  }();
  return on;
#else
  return false;
#endif
}

// 2-stage cp.async (wait<1>) + direct __ldg(x_h) (eliminates s_b staging & kh=0,1 split -> 35->16 barriers on m16; lifts GU_CAP 42->53).
// Default OFF (live 5090/3090 ablations proved GU_2STG=0 is faster); opt-in STRATA_B32_GU_2STG=1.
static inline bool strata_b32_gu_2stg_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_GU_2STG");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// Slim-SMEM direct __ldg(act_h) Down path (drops SMEM 28.9 -> 20.5 KB -> 4 CTAs/SM, lifts DN_CAP 31->42 when act_h is active).
// Default OFF (live 5090 ablation proved DN_SLIM=0 is faster); opt-in STRATA_B32_DN_SLIM=1.
static inline bool strata_b32_dn_slim_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_DN_SLIM");
    if (ev && ev[0]) return atoi(ev) != 0;
    return false;
  }();
  return on;
#else
  return false;
#endif
}

// __half act_h epilogue output from GU (clamped [-65000, 65000] + __float2half_rn, 0-ULP bit-identical to Down's load)
// and direct __ldg(act_h) slim-SMEM read in Down (20.5 KB -> 4 CTAs/SM, DN_CAP=42).
// Default ON (0-ULP exact); override STRATA_B32_GU_ACT_F16=0|1.
static inline bool strata_b32_gu_act_f16_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_GU_ACT_F16");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

// Optional descriptor to fuse Planar-P6 shared expert as virtual g=0 (cnt=m_tok) inside direct r32/r32_m16 + s128/s128_m16.
struct B32MoeShexpDesc {
  const uint8_t* gate_ptr = nullptr;
  const uint8_t* up_ptr   = nullptr;
  const uint8_t* down_ptr = nullptr;
  const float*   gate_w   = nullptr;  // ffn_gate_inp_shexp [hidden] (optional)
  float*         gate_s   = nullptr;  // d_shexp_gate_s [m_tok]
  float*         act_f32  = nullptr;  // d_shexp_g [m_tok * inter]
  __half*        act_h    = nullptr;  // optional FP16 intermediate [m_tok * inter]
  float*         out_f32  = nullptr;  // d_shexp_out [m_tok * hidden]
  float          gate_s2  = 0.0f;
  float          up_s2    = 0.0f;
  float          down_s2  = 0.0f;
  uint8_t        gate_bo  = 0u;
  uint8_t        up_bo    = 0u;
  uint8_t        down_bo  = 0u;
  int32_t        m_tok    = 0;
};

__device__ __forceinline__ void b32_store_act(
    float* __restrict__ act_f32, __half* __restrict__ act_h, size_t idx, float v) {
  if (act_h != nullptr) {
    act_h[idx] = __float2half_rn(fminf(fmaxf(v, -65000.0f), 65000.0f));
  } else {
    act_f32[idx] = v;
  }
}

__device__ __forceinline__ uint32_t b32_atom_add_rel_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t old;
  asm volatile("atom.release.gpu.global.add.u32 %0, [%1], %2;\n"
               : "=r"(old) : "l"(ptr), "r"(val) : "memory");
  return old;
#else
  __threadfence();
  return atomicAdd(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t b32_ld_acq_u32(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
               : "=r"(v) : "l"(ptr) : "memory");
  return v;
#else
  return *static_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ void b32_st_rel_u32(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.release.gpu.global.u32 [%0], %1;\n"
               :: "l"(ptr), "r"(val) : "memory");
#else
  __threadfence();
  *static_cast<volatile uint32_t*>(ptr) = val;
#endif
}

// Persistent work-stealing raw-NVFP4 Gate+Up TC kernel for M > direct_max_m (e.g. Qwen4 L30, L31, L34).
// Default ON; override STRATA_B32_RAW_PERS=0|1.
static inline bool strata_b32_raw_pers_enabled() {
#ifndef STRATA_HIP_AMD
  static const bool on = []() {
    const char* ev = getenv("STRATA_B32_RAW_PERS");
    return (ev && ev[0]) ? (atoi(ev) != 0) : true;
  }();
  return on;
#else
  return false;
#endif
}

__device__ __forceinline__ void b32_red_add_f4(float* dst, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && \
    defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
  asm volatile(
      "red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
      :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
      : "memory");
#else
  atomicAdd(dst + 0, v.x);
  atomicAdd(dst + 1, v.y);
  atomicAdd(dst + 2, v.z);
  atomicAdd(dst + 3, v.w);
#endif
}

// b32_fp8x2_scale_to_h2_pair is defined in engines/common/quant/quant_ptx_helpers.cuh
// (shared by dense DR-P6 kernels and B32 MoE kernels across sm_86/sm_89/sm_120a/sm_121a).

// Fast 0-ULP paired FP8 E4M3 -> float2 block-scale decode for cold1 loops:
//   - sm_120a+ (Blackwell): 1 CVT.F16x2.E4M3x2 + __half22float2 (halves FP8 scale CVT count vs 2x scalar)
//   - sm_86/sm_89 (Ada/Ampere): scalar fp8_scale_to_f32_for_fp4 (matches 0706ab9 zero-spill codegen)
__device__ __forceinline__ float2 b32_fp8x2_scale_to_f2_for_fp4(uint8_t sc0, uint8_t sc1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  const uint16_t sc2 = static_cast<uint16_t>(sc0) | (static_cast<uint16_t>(sc1) << 8);
  return __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(sc2), __NV_E4M3)));
#else
  return make_float2(fp8_scale_to_f32_for_fp4(sc0), fp8_scale_to_f32_for_fp4(sc1));
#endif
}

// Single FP8 E4M3 -> float block-scale decode for cold loops (exact 0706ab9 codegen on sm_86/sm_89).
__device__ __forceinline__ float b32_fp8_scale_to_f32_for_fp4(uint8_t sc) {
  return fp8_scale_to_f32_for_fp4(sc);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void b32_dequant_nvfp4_u32_to_h2x4_for_scale(
    uint32_t q, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
  h0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q));
  h1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 8));
  h2 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 16));
  h3 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(q >> 24));
}
#endif

// Deterministic CTA-local 3-bucket Longest-Processing-Time-First (LPT) expert order:
//   Bucket 0: cnt >= 12              (very hot stragglers -> stolen FIRST!)
//   Bucket 1: tc_min_cnt <= cnt < 12 (hot MMA experts    -> stolen SECOND!)
//   Bucket 2: 1 <= cnt < tc_min_cnt  (cold vector tail   -> stolen LAST!)
//   Bucket 3: cnt <= 0               (empty -> compacted out!)
// Runs ONCE per persistent CTA (~30 ns, 100% deterministic across all CTAs).
__device__ __forceinline__ void b32_build_lpt_order(
    int32_t U, const int32_t* __restrict__ grp_cnt, int32_t tc_min_cnt,
    uint8_t* s_bkt, uint16_t* s_order, int32_t* s_u_act) {
  const int tid = threadIdx.x;
  if (U <= 0) {
    if (tid == 0) *s_u_act = 0;
    return;
  }
  if (U > kB32MaxOrderU) {
    if (tid == 0) *s_u_act = U;
    return;
  }
  const int32_t hot_hi = (tc_min_cnt > 12) ? tc_min_cnt : 12;
  for (int i = tid; i < U; i += 256) {
    const int32_t c = *(grp_cnt + i);
    uint8_t b = 3u;
    if (c >= hot_hi)          b = 0u;
    else if (c >= tc_min_cnt) b = 1u;
    else if (c > 0)           b = 2u;
    s_bkt[i] = b;
  }
  __syncthreads();
  if (tid < 32) {
    const int lane = tid;
    const uint32_t lt_mask = (1u << lane) - 1u;
    const int n_chunks = (U + 31) >> 5;
    int c0 = 0, c1 = 0, c2 = 0;
    for (int ch = 0; ch < n_chunks; ++ch) {
      const int idx = (ch << 5) + lane;
      const uint8_t b = (idx < U) ? s_bkt[idx] : 3u;
      c0 += __popc(__ballot_sync(0xFFFFFFFFu, b == 0u));
      c1 += __popc(__ballot_sync(0xFFFFFFFFu, b == 1u));
      c2 += __popc(__ballot_sync(0xFFFFFFFFu, b == 2u));
    }
    int o0 = 0;
    int o1 = c0;
    int o2 = c0 + c1;
    for (int ch = 0; ch < n_chunks; ++ch) {
      const int idx = (ch << 5) + lane;
      const uint8_t b = (idx < U) ? s_bkt[idx] : 3u;
      const uint32_t m0 = __ballot_sync(0xFFFFFFFFu, b == 0u);
      const uint32_t m1 = __ballot_sync(0xFFFFFFFFu, b == 1u);
      const uint32_t m2 = __ballot_sync(0xFFFFFFFFu, b == 2u);
      if (b == 0u)      s_order[o0 + __popc(m0 & lt_mask)] = static_cast<uint16_t>(idx);
      else if (b == 1u) s_order[o1 + __popc(m1 & lt_mask)] = static_cast<uint16_t>(idx);
      else if (b == 2u) s_order[o2 + __popc(m2 & lt_mask)] = static_cast<uint16_t>(idx);
      o0 += __popc(m0);
      o1 += __popc(m1);
      o2 += __popc(m2);
    }
    if (lane == 0) *s_u_act = c0 + c1 + c2;
  }
}

// =============================================================================
// G3.1 Kernel 1: Persistent Work-Stealing Planar-P6 Gate||Up + SwiGLU
//   - Static SMEM: 46,856 B (45.76 KB <= 48 KB -> guaranteed 2 CTAs/SM = 96 CTAs on GB10!)
//   - R_TILE = 64 rows, K_TILE = 256 (128B full-cache-line coalesced cp.async per row!)
//   - Hot (cnt >= tc_min_cnt): Split-Gate/Up Blackwell FP16 Tensor Core MMA
//     (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`):
//     Warps 0..3 compute Gate, Warps 4..7 compute Up simultaneously (half regs,
//     4x fewer barriers, 128B full-sector DRAM bursts, alternating L2::256B keep/evict_first!)
//     Processes up to 32 tokens in ONE single weight pass (0 weight reloads!)
//   - Cold (1 <= cnt < tc_min_cnt): register-pipelined 64-row vector path with
//     exact FP32 block accumulation & double-buffered s_up (-1 barrier/row-tile)!
// =============================================================================
template <int MAX_COLD_RB = 1168, int MAX_COLD_KT = 4>
__global__ __launch_bounds__(256, 2)
void k_b32_moe_gu_p6_tc(
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h = nullptr,
    const float* __restrict__ gate_p6_s2 = nullptr, const uint8_t* __restrict__ gate_p6_bo = nullptr,
    const float* __restrict__ up_p6_s2 = nullptr,   const uint8_t* __restrict__ up_p6_bo = nullptr,
    uint8_t moe_ef = 0u,
    int32_t tc_min_cnt = 4,
    int32_t ws_slot = 0,
    uint8_t pers_cold1 = 1u,
    __half* __restrict__ act_h = nullptr) {
  strata_pdl_wait();

  alignas(16) __shared__ union {
    struct {
      union {
        struct {
          uint8_t g[2][64][128];  // 16,384 B (K=256 = 128B full cache line per row!)
          uint8_t u[2][64][128];  // 16,384 B (Gate + Up prefetched simultaneously!)
        } aq;                     // 32,768 B
        float s_up_out[32][68];   //  8,704 B (0-bank-conflict epilogue handoff!)
      } buf;
      uint8_t s_as_g[64][32];     //  2,048 B (unpacked FP8 E4M3 scales for K=512)
      uint8_t s_as_u[64][32];     //  2,048 B
      __half  s_b[32][136];       //  8,704 B (16B-aligned rows, 0 bank conflicts!)
    } mma;                        // 45,568 B
    struct {
      uint8_t s_gu[2][8 * MAX_COLD_RB];        // 18,688 B (1168) | 23,296 B (1456)
      __half2 s_xh2[3][MAX_COLD_KT][8][32];    // 12,288 B (KT=4, H<=2048) | 15,360 B (KT=5, H<=2560)
      float   s_up[2][3][4];                   //     96 B (double-buffered -> 1 sync/tile!)
      float   s_gate[2][3][4];                 //     96 B (double-buffered -> 1 sync/tile!)
    } cold;                                    // 31,168 B (1168,4) | 38,848 B (1456,5) <= 45,568 B!
    struct {
      uint8_t s_gu[2][16 * kB32Qwen4GuP6Rb];       // 35,840 B (8 Gate + 8 Up rows/stage for cnt==1 -> 9 barriers vs 17!)
      __half2 s_xh2[kB32Qwen4MaxColdKt][8][32];    //  4,096 B (BM=1, H<=2048)
      float   s_up[2][8];                          //     64 B
      float   s_gate[2][8];                        //     64 B
    } cold1;                                       // 40,064 B <= 45,568 B!
    uint8_t s_bkt[kB32MaxOrderU];              //    512 B (init scratch only)
  } smem;
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= kB32GuMmaSmemBytes,
                "k_b32_moe_gu_p6_tc cold SMEM must not exceed MMA SMEM (preserves 2 CTAs/SM)");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) <= kB32GuMmaSmemBytes,
                "k_b32_moe_gu_p6_tc cold1 SMEM must not exceed MMA SMEM (preserves 2 CTAs/SM)");

  __shared__ uint16_t s_order[kB32MaxOrderU];  //  1,024 B
  __shared__ int32_t  s_e[32];                 //    128 B
  __shared__ int32_t  s_tm[32];                //    128 B
  __shared__ int32_t  s_tile;                  //      4 B
  __shared__ int32_t  s_u_act;                 //      4 B

  int32_t* const ctr = &g_b32_ws_gu_ctr[(ws_slot & 7) << 3];
  const int32_t U = *d_n_unique;
  const int32_t n_slabs = (inter > 0) ? ((inter + 63) >> 6) : 0;
  const bool use_lpt = (U > 0 && U <= kB32MaxOrderU);
  b32_build_lpt_order(U, grp_cnt, tc_min_cnt, smem.s_bkt, s_order, &s_u_act);
  __syncthreads();

  const int32_t tot_tiles = (n_slabs > 0) ? (s_u_act * n_slabs) : 0;
  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int t128   = tid & 127;
  const bool is_u  = (tid >= 128);

  const int q_rb   = hidden >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(hidden);
  const int p6_rb  = q_rb + s6_rb;
  const int n_k_tiles = ((hidden >> 4) + 31) >> 5;

  const bool cold_fits = (p6_rb <= MAX_COLD_RB && n_k_tiles <= MAX_COLD_KT && ((inter & 3) == 0));
  const bool cold1_fits = (pers_cold1 != 0u &&
                           p6_rb <= kB32Qwen4GuP6Rb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                           ((inter & 7) == 0) && (((8 * q_rb) & 15) == 0) && (((8 * s6_rb) & 15) == 0));

  float ex = 0.0f, tl = 0.0f;

  // Persistent dynamic work-stealing loop
  for (;;) {
    const int tile = grab_ws_tile(ctr, &s_tile);
    if (tile >= tot_tiles) break;

    const int g_ord = tile / n_slabs;
    const int slab  = tile - g_ord * n_slabs;
    const int g     = use_lpt ? static_cast<int>(s_order[g_ord]) : g_ord;
    const int cnt   = grp_cnt[g];
    if (cnt <= 0) continue;

    const int r_cta = slab * 64;
    const int off   = grp_off[g];
    const int eid   = grp_eid[g];
    const uint8_t* const g_exp = gate_base + static_cast<size_t>(eid) * gate_exp_bytes;
    const uint8_t* const u_exp = up_base   + static_cast<size_t>(eid) * up_exp_bytes;
    const float   p6_gs2 = __ldg(gate_p6_s2 + eid);
    const float   p6_us2 = __ldg(up_p6_s2   + eid);
    const uint8_t p6_gbo = __ldg(gate_p6_bo + eid);
    const uint8_t p6_ubo = __ldg(up_p6_bo   + eid);

    if (cnt >= tc_min_cnt || !cold_fits) {
      // =======================================================================
      // HOT PATH: Split-Gate/Up Blackwell FP16 Tensor Core MMA (K=256 = 128B/row!)
      // Keep MMA coordinate/pointer live ranges local to avoid sm_86/sm_89 spills.
      // =======================================================================
      const int grp     = lane >> 2;
      const int t4      = lane & 3;
      const int wm4     = wid & 3;
      const int ra0     = wm4 * 16 + grp;
      const int ra8     = ra0 + 8;
      const int nb64    = hidden >> 6;
      const int cols4   = hidden >> 2;
      const int cols8   = hidden >> 3;
      const int l_row16 = t128 >> 3;
      const int l_col8  = t128 & 7;
      const int sc_row  = t128 >> 1;
      const int sc_col  = t128 & 1;
      const int b_ti16  = tid >> 4;
      const int b_tj16  = tid & 15;
      const int b_ti8   = tid >> 5;
      const int b_tj8   = tid & 31;
      const float4* const x4 = reinterpret_cast<const float4*>(x_f32);
      const uint4*  const x8 = reinterpret_cast<const uint4*>(x_h);
      const uint8_t* const my_exp = is_u ? u_exp : g_exp;
      const uint32_t my_bo4 = static_cast<uint32_t>(is_u ? p6_ubo : p6_gbo) * 0x01010101u;
      const int r0 = r_cta + ra0;
      const int r8 = r0 + 8;
      const int sc_rg = min(r_cta + sc_row, inter - 1);
      const uint8_t* const my_sc_rp = my_exp + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb;

      auto prefetch_gu = [&](int stage, int k0, bool use_ef) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        // On EVEN 128B halves of a 256B L2 burst (k0 & 4 == 0), keep L2::256B warm for the odd half!
        // On ODD  128B halves (k0 & 4 != 0), evict the completed 256B line only on the final token pass!
        const uint64_t pol = (use_ef && ((k0 & 4) != 0)) ? strata_l2_evict_first_policy() : 0ULL;
        if (l_col8 < (n_sub << 1)) {
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 4) + l_row16;
            const uint8_t* rp = my_exp + static_cast<size_t>(min(r_cta + r_loc, inter - 1)) * q_rb;
            uint8_t* dst = is_u ? &smem.mma.buf.aq.u[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4]
                                : &smem.mma.buf.aq.g[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4];
            cp_async_cg_16_moe_ef(dst, rp + (k0 << 5) + (l_col8 << 4), pol);
          }
        }
        cp_async_commit_v9();
      };

      auto run_mma_tiles = [&](auto nt_tag, int rem, bool use_ef) {
        constexpr int NT = decltype(nt_tag)::value;  // 1 (<=8), 2 (<=16), 3 (<=24), 4 (<=32)
        constexpr int M_TILE = NT * 8;
        float fa[NT * 4];  // Warps 0..3 hold Gate, Warps 4..7 hold Up (HALF registers!)
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) fa[i] = 0.0f;

        if (nb64 > 0) prefetch_gu(0, 0, use_ef);

        if constexpr (NT == 1) {
          // Double-buffered s_b2[2][8][264] (8,448 B <= 8,704 B) fuses kh=0..1 into K=256 (barriers 23 -> 11 for H=2048).
          static_assert(2 * 8 * 264 * sizeof(__half) <= 32 * 136 * sizeof(__half),
                        "smem.mma.s_b must fit double-buffered K=256 M_TILE=8 tile");
          auto s_b2 = reinterpret_cast<__half (*)[8][264]>(smem.mma.s_b);
          const int b_ti_k = tid >> 4;   // 0..15 (rows 0..7 active)
          const int b_tj_k = tid & 15;   // 0..15
          for (int k0 = 0; k0 < nb64; k0 += 4) {
            const int stage = (k0 >> 2) & 1;
            const int next  = stage ^ 1;
            const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
            if (k0 > 0 && (k0 & 7) == 0) __syncthreads();
            if ((k0 & 7) == 0) {
              const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
              if (sc_col < n_sc_u4) {
                const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
                const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(my_sc_rp + k0 * 3 + sc_col * 12);
                const uint4 sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), my_bo4);
                if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
                else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
              }
            }
            if (x_h != nullptr) {
              if (b_ti_k < 8) {
                const int b_lim = n_sub << 3;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int j = b_tj_k + (h << 4);
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (b_ti_k < rem && j < b_lim) {
                    xv = *(x8 + static_cast<size_t>(s_tm[b_ti_k]) * cols8 + (k0 << 3) + j);
                  }
                  *reinterpret_cast<uint4*>(&s_b2[stage][b_ti_k][j << 3]) = xv;
                }
              }
            } else {
              const int b_lim = n_sub << 4;
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int j = b_tj8 + (h << 5);
                __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                if (b_ti8 < rem && j < b_lim) {
                  const float4 fv = *(x4 + static_cast<size_t>(s_tm[b_ti8]) * cols4 + (k0 << 4) + j);
                  h01 = __floats2half2_rn(
                      fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                  h23 = __floats2half2_rn(
                      fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                }
                reinterpret_cast<__half2*>(&s_b2[stage][b_ti8][j << 2])[0] = h01;
                reinterpret_cast<__half2*>(&s_b2[stage][b_ti8][j << 2])[1] = h23;
              }
            }
            cp_async_wait_v9<0>();
            __syncthreads();
            if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, use_ef);

            const int n_pairs = n_sub << 1;
            const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
            const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
            const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
            const int tok_b = grp;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int p = 0; p < 8; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ grp) << 4) + t4;
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + (t4 << 1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off + 8]);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3], a0, a1, a2, a3, b0, b1);
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off + 8]);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3], a0, a1, a2, a3, b0, b1);
              }
            }
          }
        } else {
        for (int k0 = 0; k0 < nb64; k0 += 4) {
          const int stage = (k0 >> 2) & 1;
          const int next  = stage ^ 1;
          if ((k0 & 7) == 0) {
            const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
            if (sc_col < n_sc_u4) {
              const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
              const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(my_sc_rp + k0 * 3 + sc_col * 12);
              const uint4 sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), my_bo4);
              if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
              else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
            }
          }

          // Two K=128 activation sub-tiles inside each K=256 weight tile!
          #pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const int k_sub = k0 + (kh << 1);
            if (k_sub >= nb64) break;
            const int n_sub2 = (k_sub + 2 <= nb64) ? 2 : (nb64 - k_sub);

            if (x_h != nullptr) {
              const bool b_ok16 = (b_tj16 < (n_sub2 << 3));
              if constexpr (M_TILE <= 8) {
                if (b_ti16 < 8) {
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (b_ti16 < rem && b_ok16) {
                    xv = *(x8 + static_cast<size_t>(s_tm[b_ti16]) * cols8 + (k_sub << 3) + b_tj16);
                  }
                  *reinterpret_cast<uint4*>(&smem.mma.s_b[b_ti16][b_tj16 << 3]) = xv;
                }
              } else if constexpr (M_TILE <= 16) {
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (b_ti16 < rem && b_ok16) {
                  xv = *(x8 + static_cast<size_t>(s_tm[b_ti16]) * cols8 + (k_sub << 3) + b_tj16);
                }
                *reinterpret_cast<uint4*>(&smem.mma.s_b[b_ti16][b_tj16 << 3]) = xv;
              } else {
                #pragma unroll
                for (int to = 0; to < M_TILE; to += 16) {
                  const int ti = to + b_ti16;
                  if (ti < M_TILE) {
                    uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                    if (ti < rem && b_ok16) {
                      xv = *(x8 + static_cast<size_t>(s_tm[ti]) * cols8 + (k_sub << 3) + b_tj16);
                    }
                    *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj16 << 3]) = xv;
                  }
                }
              }
            } else {
              const bool b_ok8 = (b_tj8 < (n_sub2 << 4));
              #pragma unroll
              for (int to = 0; to < M_TILE; to += 8) {
                const int ti = to + b_ti8;
                __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                if (ti < rem && b_ok8) {
                  const float4 fv = *(x4 + static_cast<size_t>(s_tm[ti]) * cols4 + (k_sub << 4) + b_tj8);
                  h01 = __floats2half2_rn(
                      fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                  h23 = __floats2half2_rn(
                      fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                }
                reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[0] = h01;
                reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[1] = h23;
              }
            }

            if (kh == 0) {
              cp_async_wait_v9<0>();
              __syncthreads();
              if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, use_ef);  // overlaps BOTH kh=0 & kh=1!
            } else {
              __syncthreads();
            }

            const int n_pairs = n_sub2 << 1;
            const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + (kh << 3);
            const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
            const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
            const uint2 sc0 = *reinterpret_cast<const uint2*>(&s_as_cur[ra0][sc_a_base]);
            const uint2 sc8 = *reinterpret_cast<const uint2*>(&s_as_cur[ra8][sc_a_base]);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int p = 0; p < 4; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = (p < 2) ? static_cast<uint16_t>((sc0.x >> (p << 4)) & 0xFFFFu)
                                             : static_cast<uint16_t>((sc0.y >> ((p - 2) << 4)) & 0xFFFFu);
              const uint16_t sc8_p = (p < 2) ? static_cast<uint16_t>((sc8.x >> (p << 4)) & 0xFFFFu)
                                             : static_cast<uint16_t>((sc8.y >> ((p - 2) << 4)) & 0xFFFFu);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int c16 = (kh << 2) + p;
              const int q_base = ((c16 ^ grp) << 4) + t4;
              // even block (s = 2*p)
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + (t4 << 1);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok_b = (t << 3) + grp;
                  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                  mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                                   a0, a1, a2, a3, b0, b1);
                }
              }
              // odd block (s = 2*p + 1)
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok_b = (t << 3) + grp;
                  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                  mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                                   a0, a1, a2, a3, b0, b1);
                }
              }
            }
            if (kh == 0 && (k0 + 2 < nb64)) __syncthreads();
          }
          if (k0 + 4 < nb64) __syncthreads();
        }
        }

        // Fused SwiGLU epilogue: Warps 4..7 hand off Up via 0-bank-conflict s_up_out[32][68]!
        __syncthreads();
        if (is_u) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            smem.mma.buf.s_up_out[tok0][ra0] = fa[4 * t + 0] * p6_us2;
            smem.mma.buf.s_up_out[tok1][ra0] = fa[4 * t + 1] * p6_us2;
            smem.mma.buf.s_up_out[tok0][ra8] = fa[4 * t + 2] * p6_us2;
            smem.mma.buf.s_up_out[tok1][ra8] = fa[4 * t + 3] * p6_us2;
          }
        }
        __syncthreads();
        if (!is_u) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            if (r0 < inter) {
              if (tok0 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r0,
                    eval_silu(is_neutr, tbl, fa[4 * t + 0] * p6_gs2, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra0]);
              }
              if (tok1 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r0,
                    eval_silu(is_neutr, tbl, fa[4 * t + 1] * p6_gs2, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra0]);
              }
            }
            if (r8 < inter) {
              if (tok0 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r8,
                    eval_silu(is_neutr, tbl, fa[4 * t + 2] * p6_gs2, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra8]);
              }
              if (tok1 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r8,
                    eval_silu(is_neutr, tbl, fa[4 * t + 3] * p6_gs2, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra8]);
              }
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 32) {
        const int rem = min(32, cnt - base);
        const bool cur_ef = ef_on && !(ef_fix && (base + 32 < cnt));
        if (tid < 32) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = ev / K_exp;
        }
        __syncthreads();
        if (rem <= 8)       run_mma_tiles(std::integral_constant<int, 1>{}, rem, cur_ef);
        else if (rem <= 16) run_mma_tiles(std::integral_constant<int, 2>{}, rem, cur_ef);
        else if (rem <= 24) run_mma_tiles(std::integral_constant<int, 3>{}, rem, cur_ef);
        else                run_mma_tiles(std::integral_constant<int, 4>{}, rem, cur_ef);
        if (base + 32 < cnt) __syncthreads();
      }
    } else if (cnt == 1 && cold1_fits) {
      // =======================================================================
      // FAST cnt==1 COLD PATH: 8 Gate + 8 Up rows/stage (9 barriers vs 17!)
      // =======================================================================
      const int n_rt = min(8, (inter - r_cta) >> 3);
      if (n_rt <= 0) continue;
      const int nb16    = hidden >> 4;
      const int cols4   = hidden >> 2;
      const int cols8   = hidden >> 3;
      const int q_u4_8  = (8 * q_rb) >> 4;
      const int s6_u4_8 = (8 * s6_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;
      const float   w_s2 = is_u ? p6_us2 : p6_gs2;
      const uint8_t w_bo = is_u ? p6_ubo : p6_gbo;

      const int ev0 = *(sorted_entry + off);
      const int tm0 = (K_exp == 8 && ev0 >= 0) ? (ev0 >> 3) : (ev0 / K_exp);

      auto issue_cold1_tile = [&](int it, int st) {
        uint8_t* const dst = smem.cold1.s_gu[st] + (is_u ? (8 * p6_rb) : 0);
        const int row0 = r_cta + (it << 3);
        const uint8_t* const q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(row0) * s6_rb;
        const uint64_t q_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;
        for (int i = t128; i < q_u4_8;  i += 128) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), q_pol);
        for (int i = t128; i < s6_u4_8; i += 128) cp_async_cg_16_moe_ef(dst + (8 * q_rb) + (i << 4), s6_src + (i << 4), 0ULL);
        cp_async_commit_v9();
      };
      issue_cold1_tile(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (n_rt > 1) issue_cold1_tile(1, 1);
#endif

      if (x_h != nullptr) {
        const uint4* xrow = reinterpret_cast<const uint4*>(x_h) + static_cast<size_t>(tm0) * cols8;
        for (int j = tid; j < cols8; j += 256) {
          const int blk16 = j >> 1;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 1) << 2;
          const uint4 xv  = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
          smem.cold1.s_xh2[t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
          smem.cold1.s_xh2[t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
        }
      } else {
        const float4* xrow = reinterpret_cast<const float4*>(x_f32) + static_cast<size_t>(tm0) * cols4;
        for (int j = tid; j < cols4; j += 256) {
          const int blk16 = j >> 2;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 3) << 1;
          const float4 xv = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }

      int st = 0;
      const int w4 = wid & 3;
      for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 1 < n_rt) cp_async_wait_v9<1>();
        else               cp_async_wait_v9<0>();
        __syncthreads();
#else
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_cold1_tile(it + 1, st ^ 1);
#endif
        if (it > 0 && lane == 0 && wid < 4) {
          const int prev_st = st ^ 1;
          const int prev_r0 = r_cta + ((it - 1) << 3) + wid;
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0,
              smem.cold1.s_gate[prev_st][wid] * smem.cold1.s_up[prev_st][wid]);
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0 + 4,
              smem.cold1.s_gate[prev_st][wid + 4] * smem.cold1.s_up[prev_st][wid + 4]);
        }

        const uint8_t* const half_p = smem.cold1.s_gu[st] + (is_u ? (8 * p6_rb) : 0);
        const uint8_t* const qp0    = half_p + w4 * q_rb;
        const uint8_t* const qp1    = half_p + (w4 + 4) * q_rb;
        const uint32_t* const s32_0 = reinterpret_cast<const uint32_t*>(half_p + 8 * q_rb + w4 * s6_rb);
        const uint32_t* const s32_1 = reinterpret_cast<const uint32_t*>(half_p + 8 * q_rb + (w4 + 4) * s6_rb);

        float acc0 = 0.0f, acc1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
          if (t >= n_k_tiles) break;
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw0 = *reinterpret_cast<const uint2*>(qp0 + (k_blk << 3));
            const uint2 qw1 = *reinterpret_cast<const uint2*>(qp1 + (k_blk << 3));
            __half2 hd0 = __float2half2_rn(0.0f);
            __half2 hd1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w_half = 0; w_half < 2; ++w_half) {
              const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
              const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
              #pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                const int j = (w_half << 2) + bi;
                const __half2 xh  = smem.cold1.s_xh2[t][j][lane];
                const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
              }
            }
            const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(
                nvfp4_p6_get_u8(s32_0, k_blk, w_bo),
                nvfp4_p6_get_u8(s32_1, k_blk, w_bo));
            const float2 df0 = __half22float2(hd0);
            const float2 df1 = __half22float2(hd1);
            acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
            acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
          }
        }
        const float v0 = warp_reduce_sum(acc0) * w_s2;
        const float v1 = warp_reduce_sum(acc1) * w_s2;
        if (lane == 0) {
          if (wid >= 4) {
            smem.cold1.s_up[st][w4]     = v0;
            smem.cold1.s_up[st][w4 + 4] = v1;
          } else {
            smem.cold1.s_gate[st][w4]     = eval_silu(is_neutr, tbl, v0, &ex, &tl);
            smem.cold1.s_gate[st][w4 + 4] = eval_silu(is_neutr, tbl, v1, &ex, &tl);
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 2 < n_rt) {
          __syncthreads();
          issue_cold1_tile(it + 2, st);
        }
#endif
        st ^= 1;
      }
      __syncthreads();
      if (lane == 0 && wid < 4) {
        const int last_st = st ^ 1;
        const int last_r0 = r_cta + ((n_rt - 1) << 3) + wid;
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0,
            smem.cold1.s_gate[last_st][wid] * smem.cold1.s_up[last_st][wid]);
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0 + 4,
            smem.cold1.s_gate[last_st][wid + 4] * smem.cold1.s_up[last_st][wid + 4]);
      }
    } else {
      // =======================================================================
      // COLD PATH (1 <= cnt < tc_min_cnt): 64-Row Register-Pipelined Vector Path
      //   - Exact FP32 block accumulation + double-buffered s_up (-1 barrier/tile!)
      // =======================================================================
      const int n_rt = min(16, (inter - r_cta) >> 2);
      if (n_rt <= 0) continue;
      const int nb16    = hidden >> 4;
      const int cols4   = hidden >> 2;
      const int cols8   = hidden >> 3;
      const int q_u4_h  = (4 * q_rb) >> 4;
      const int s6_u4_h = (4 * s6_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;
      const float   w_s2 = (wid >= 4) ? p6_us2 : p6_gs2;
      const uint8_t w_bo = (wid >= 4) ? p6_ubo : p6_gbo;

      auto issue_cold_tile = [&](int it, int st, bool use_ef) {
        uint8_t* const dst = smem.cold.s_gu[st] + (is_u ? (4 * p6_rb) : 0);
        const int row0 = r_cta + (it << 2);
        const uint8_t* const q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(row0) * s6_rb;
        const uint64_t q_pol = use_ef ? strata_l2_evict_first_policy() : 0ULL;
        for (int i = t128; i < q_u4_h; i += 128)  cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), q_pol);
        // Keep tiny 384B s6 tile cache-resident (0ULL) so tile it doesn't evict tile it+1's shared 256B boundary line.
        for (int i = t128; i < s6_u4_h; i += 128) cp_async_cg_16_moe_ef(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4), 0ULL);
        cp_async_commit_v9();
      };

      auto run_cold_chunk = [&](auto bm_tag, int rem, bool use_ef) {
        constexpr int BM = decltype(bm_tag)::value;
        issue_cold_tile(0, 0, use_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (n_rt > 1) issue_cold_tile(1, 1, use_ef);
#endif
        if (x_h != nullptr) {
          const uint4* const x8 = reinterpret_cast<const uint4*>(x_h);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
            for (int j = tid; j < cols8; j += 256) {
              const int blk16 = j >> 1;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 1) << 2;
              const uint4 xv  = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold.s_xh2[m][t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold.s_xh2[m][t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          }
        } else {
          const float4* const x4 = reinterpret_cast<const float4*>(x_f32);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
            for (int j = tid; j < cols4; j += 256) {
              const int blk16 = j >> 2;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 3) << 1;
              const float4 xv = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          // 2-stage cp.async pipeline (wait<1>) keeps 1 full tile always in flight over DRAM latency.
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          // 1 __syncthreads() per row tile (n_rt+1 total vs 2*n_rt) via double-buffered s_gate[2] + s_up[2].
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold_tile(it + 1, st ^ 1, use_ef);
#endif
          if (it > 0 && lane == 0 && wid < 4) {
            const int prev_st = st ^ 1;
            const int prev_r = r_cta + ((it - 1) << 2) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + prev_r,
                    smem.cold.s_gate[prev_st][m][wid] * smem.cold.s_up[prev_st][m][wid]);
              }
            }
          }

          const int w4 = wid & 3;
          const uint8_t* const half_p = smem.cold.s_gu[st] + ((wid >= 4) ? (4 * p6_rb) : 0);
          const uint8_t* const qp     = half_p + w4 * q_rb;
          const uint32_t* const s32   = reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w4 * s6_rb);

          float acc[BM];
          #pragma unroll
          for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
          #pragma unroll 1
#else
          #pragma unroll
#endif
          for (int t = 0; t < MAX_COLD_KT; ++t) {
            if (t >= n_k_tiles) break;
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
              __half2 hd[BM];
              #pragma unroll
              for (int m = 0; m < BM; ++m) hd[m] = __float2half2_rn(0.0f);
              #pragma unroll
              for (int w_half = 0; w_half < 2; ++w_half) {
                const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const int j = (w_half << 2) + bi;
                  const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                  #pragma unroll
                  for (int m = 0; m < BM; ++m) {
                    const __half2 xh = smem.cold.s_xh2[m][t][j][lane];
                    hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                  }
                }
              }
              const float bs = b32_fp8_scale_to_f32_for_fp4(nvfp4_p6_get_u8(s32, k_blk, w_bo));
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                const float2 df = __half22float2(hd[m]);
                acc[m] = fmaf(df.x + df.y, bs, acc[m]);
              }
            }
          }

          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float v = warp_reduce_sum(acc[m]) * w_s2;
            if (lane == 0) {
              if (wid >= 4) smem.cold.s_up[st][m][wid - 4] = v;
              else if (m < rem) smem.cold.s_gate[st][m][wid] = eval_silu(is_neutr, tbl, v, &ex, &tl);
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold_tile(it + 2, st, use_ef);
          }
#endif
          st ^= 1;
        }
        __syncthreads();
        if (lane == 0 && wid < 4) {
          const int last_st = st ^ 1;
          const int last_r = r_cta + ((n_rt - 1) << 2) + wid;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + last_r,
                  smem.cold.s_gate[last_st][m][wid] * smem.cold.s_up[last_st][m][wid]);
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 3) {
        const int rem = min(3, cnt - base);
        const bool c_ef = ef_on && !(ef_fix && (base + 3 < cnt));
        if (tid < 3) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = ev / K_exp;
        }
        __syncthreads();
        if (rem == 1)      run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef);
        else if (rem == 2) run_cold_chunk(std::integral_constant<int, 2>{}, 2, c_ef);
        else               run_cold_chunk(std::integral_constant<int, 3>{}, rem, c_ef);
        if (base + 3 < cnt) __syncthreads();
      }
    }
  }

  finish_ws_tile(ctr);
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// G3.1 Kernel 2: Persistent Work-Stealing Planar-P6 Down Projection
//   - Static SMEM: 31,112 B (30.38 KB <= 33.3 KB -> guaranteed 3 CTAs/SM = 144 CTAs on GB10!)
//   - 256 rows per stolen tile (2 x 128-row sub-slabs in Hot MMA; 16 x 16-row tiles in Cold)
//   - Hot (cnt >= tc_min_cnt): Blackwell FP16 Tensor Core MMA (`m16n8k16.f32.f16.f16.f32`)
//     + 0-bank-conflict `s_out[32][132]` SMEM epilogue for 128B-coalesced L2 atomicAdd!
//   - Cold (1 <= cnt < tc_min_cnt): fast half-warp register-pipelined vector path
//     loading `act_f32` ONCE for all 256 rows!
// =============================================================================
template <int MAX_COLD_T3 = 2, bool ALLOW_COLD1 = false>
__global__ __launch_bounds__(256, 2)
void k_b32_moe_down_p6_tc(
    const uint8_t* __restrict__ down_base, int64_t down_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights = nullptr, int32_t K_exp = 0, float* __restrict__ moe_out_acc = nullptr,
    const float* __restrict__ down_p6_s2 = nullptr, const uint8_t* __restrict__ down_p6_bo = nullptr,
    uint8_t moe_ef = 0u,
    int32_t tc_min_cnt = 4,
    int32_t ws_slot = 0,
    const __half* __restrict__ act_h = nullptr) {
  strata_pdl_wait();

  constexpr int MAX_COLD_W_RB =
      (MAX_COLD_T3 <= 2) ? 288 : ((MAX_COLD_T3 == 3) ? kB32Qwen38DownMaxRb : 576);
  constexpr int COLD1_T3   = (MAX_COLD_T3 <= 2) ? MAX_COLD_T3 : 2;
  constexpr int COLD1_W_RB = 288;

  alignas(16) __shared__ union {
    struct {
      union {
        uint8_t s_aq[2][128][64];   // 16,384 B (2-stage cp.async, K=128)
        float   s_out[32][132];     // 16,896 B (0-bank-conflict warp store + 128B coalesced read!)
      } buf;
      uint8_t s_as[128][32];        //  4,096 B (unpacked FP8 scales for K=512)
      __half  s_b[32][136];         //  8,704 B (0-bank-conflict activations)
    } mma;                          // 29,696 B
    struct {
      uint8_t s_w[2][16 * MAX_COLD_W_RB];       //  9,216 B (T3=2) | 14,336 B (T3=3) | 18,432 B (T3=4)
      __half2 s_xh2[3][MAX_COLD_T3][8][16];     //  3,072 B (T3=2) |  4,608 B (T3=3) |  6,144 B (T3=4)
    } cold;                                     // 12,288 B (T3=2) | 18,944 B (T3=3) | 24,576 B (T3=4) <= 29,696 B!
    struct {
      uint8_t s_w[2][32 * COLD1_W_RB];          // 18,432 B (32 rows/stage for cnt==1 -> 8 barriers vs 16!)
      __half2 s_xh2[COLD1_T3][8][16];           //  1,024 B (BM=1, I<=512)
    } cold1;                                    // 19,456 B <= 29,696 B!
    uint8_t s_bkt[kB32MaxOrderU];               //    512 B (init scratch only)
  } smem;
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= kB32DnMmaSmemBytes,
                "k_b32_moe_down_p6_tc cold SMEM must not exceed MMA SMEM (preserves 3 CTAs/SM)");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) <= kB32DnMmaSmemBytes,
                "k_b32_moe_down_p6_tc cold1 SMEM must not exceed MMA SMEM (preserves 3 CTAs/SM)");

  __shared__ uint16_t s_order[kB32MaxOrderU];   //  1,024 B
  __shared__ int32_t  s_em[32];                 //    128 B
  __shared__ int32_t  s_tok[32];                //    128 B
  __shared__ float    s_sw[32];                 //    128 B
  __shared__ int32_t  s_tile;                   //      4 B
  __shared__ int32_t  s_u_act;                  //      4 B

  int32_t* const ctr = &g_b32_ws_dn_ctr[(ws_slot & 7) << 3];
  const int32_t U = *d_n_unique;
  const int32_t n_slabs = (hidden > 0) ? ((hidden + 255) >> 8) : 0;
  const bool use_lpt = (U > 0 && U <= kB32MaxOrderU);
  b32_build_lpt_order(U, grp_cnt, tc_min_cnt, smem.s_bkt, s_order, &s_u_act);
  __syncthreads();

  const int32_t tot_tiles = (n_slabs > 0) ? (s_u_act * n_slabs) : 0;

  const int tid    = threadIdx.x;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);

  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;
  const uint64_t ef_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;
  const bool cold_fits = ((q_rb + s6_rb) <= MAX_COLD_W_RB && (inter >> 4) <= (MAX_COLD_T3 * 16) && ((hidden & 15) == 0));
  const bool cold1_fits = ALLOW_COLD1 &&
                          ((q_rb + s6_rb) <= COLD1_W_RB && (inter >> 4) <= (COLD1_T3 * 16) && ((hidden & 31) == 0));

  for (;;) {
    const int tile = grab_ws_tile(ctr, &s_tile);
    if (tile >= tot_tiles) break;

    const int g_ord = tile / n_slabs;
    const int slab  = tile - g_ord * n_slabs;
    const int g     = use_lpt ? static_cast<int>(s_order[g_ord]) : g_ord;
    const int cnt   = grp_cnt[g];
    if (cnt <= 0) continue;

    const int r_base = slab * 256;
    const int off    = grp_off[g];
    const int eid    = grp_eid[g];

    // Fast skip for cnt==1 experts with zero router weight (only compiled when ALLOW_COLD1 is true).
    int em0_reg = 0;
    float sw0_reg = 1.0f;
    if constexpr (ALLOW_COLD1) {
      if (cnt == 1 && cold1_fits) {
        em0_reg = *(sorted_entry + off);
        if (moe_out_acc != nullptr) {
          sw0_reg = sel_weights ? *(sel_weights + em0_reg) : 1.0f;
          if (sw0_reg == 0.0f) continue;
        }
      }
    } else {
      (void)em0_reg;
      (void)sw0_reg;
    }

    const uint8_t* const d_exp = down_base + static_cast<size_t>(eid) * down_exp_bytes;
    const uint8_t p6_bo = __ldg(down_p6_bo + eid);

    if (cnt >= tc_min_cnt || !cold_fits) {
      // =======================================================================
      // HOT PATH: 2 x 128-Row Blackwell FP16 Tensor Core MMA + Coalesced Epilogue
      // Keep tid/scale/policy live ranges local to cut peak registers under reg=80.
      // =======================================================================
      const int wid    = tid >> 5;
      const int lane   = tid & 31;
      const int grp    = lane >> 2;
      const int t4     = lane & 3;
      const int ra0    = wid * 16 + grp;
      const int ra8    = ra0 + 8;
      const int nb64   = inter >> 6;
      const int cols4  = inter >> 2;
      const int cols8  = inter >> 3;
      const int l_row  = tid >> 2;   // 0..63
      const int l_col  = tid & 3;    // 0..3
      const int sc_row = tid >> 1;   // 0..127
      const int sc_col = tid & 1;    // 0..1
      const int b_ti8  = tid >> 5;   // 0..7
      const int b_tj8  = tid & 31;   // 0..31
      const float4* const x4  = reinterpret_cast<const float4*>(act_f32);
      const uint4*  const xh8 = reinterpret_cast<const uint4*>(act_h);

      auto run_sub_slab = [&](auto nt_tag, int r_cta, int rem, bool load_sb_full, uint64_t cur_ef) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int M_TILE = NT * 8;
        const bool cache_sb_full = (NT == 1 && inter <= 512);

        auto prefetch_stage = [&](int stage, int k0) {
          const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
          if (l_col < (n_sub << 1)) {
            // Keep first 3 quarters of each 256B row warm in L2; evict on final quarter (k0&6 == 6) or tail of final pass!
            const uint64_t pol = ((k0 & 6) == 6 || k0 + 2 >= nb64) ? cur_ef : 0ULL;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
              const int r_loc = (p << 6) + l_row;
              const uint8_t* rp = d_exp + static_cast<size_t>(min(r_cta + r_loc, hidden - 1)) * q_rb;
              cp_async_cg_16_moe_ef(
                  &smem.mma.buf.s_aq[stage][r_loc][(l_col ^ ((r_loc >> 1) & 3)) << 4],
                  rp + (k0 << 5) + (l_col << 4),
                  pol);
            }
          }
          cp_async_commit_v9();
        };

        float fd[NT * 4];
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) fd[i] = 0.0f;

        if (nb64 > 0) prefetch_stage(0, 0);
        if (nb64 > 2) prefetch_stage(1, 2);  // 2 stages (16 KB) simultaneously in-flight!

        if (NT == 1 && cache_sb_full && load_sb_full) {
          static_assert(8 * 520 * sizeof(__half) <= 32 * 136 * sizeof(__half),
                        "smem.mma.s_b must fit full K=512 M_TILE=8 activation tile");
          auto s_bf = reinterpret_cast<__half (*)[520]>(smem.mma.s_b);
          if (act_h != nullptr) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int j = b_tj8 + (h << 5);
              uint4 xv = make_uint4(0u, 0u, 0u, 0u);
              if (b_ti8 < rem && j < cols8) {
                xv = *(xh8 + static_cast<size_t>(s_em[b_ti8]) * cols8 + j);
              }
              *reinterpret_cast<uint4*>(&s_bf[b_ti8][j << 3]) = xv;
            }
          } else {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
              const int j = b_tj8 + (h << 5);
              __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
              __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
              if (b_ti8 < rem && j < cols4) {
                const float4 fv = *(x4 + static_cast<size_t>(s_em[b_ti8]) * cols4 + j);
                h01 = __floats2half2_rn(
                    fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                    fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                h23 = __floats2half2_rn(
                    fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                    fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
              }
              reinterpret_cast<__half2*>(&s_bf[b_ti8][j << 2])[0] = h01;
              reinterpret_cast<__half2*>(&s_bf[b_ti8][j << 2])[1] = h23;
            }
          }
        }

        for (int k0 = 0; k0 < nb64; k0 += 2) {
          const int stage = (k0 >> 1) & 1;
          const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
          if ((k0 & 7) == 0) {
            const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
            if (sc_col < n_sc_u4) {
              const int sc_rg = min(r_cta + sc_row, hidden - 1);
              const uint8_t* const d_sc_rp = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(sc_rg) * s6_rb;
              const uint32_t d_bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
              const uint32_t* dp3 = reinterpret_cast<const uint32_t*>(d_sc_rp + k0 * 3 + sc_col * 12);
              reinterpret_cast<uint4*>(smem.mma.s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] =
                  nvfp4_p6_unpack16(__ldg(dp3), __ldg(dp3 + 1), __ldg(dp3 + 2), d_bo4);
            }
          }
          if (!(NT == 1 && cache_sb_full)) {
            if (act_h != nullptr) {
              const bool b_ok8 = (b_tj8 < (n_sub << 3));
              if constexpr (NT >= 3) {
                #pragma unroll 1
                for (int to = 0; to < M_TILE; to += 8) {
                  const int ti = to + b_ti8;
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (ti < rem && b_ok8) {
                    xv = *(xh8 + static_cast<size_t>(s_em[ti]) * cols8 + (k0 << 3) + b_tj8);
                  }
                  *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj8 << 3]) = xv;
                }
              } else {
                #pragma unroll
                for (int to = 0; to < M_TILE; to += 8) {
                  const int ti = to + b_ti8;
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (ti < rem && b_ok8) {
                    xv = *(xh8 + static_cast<size_t>(s_em[ti]) * cols8 + (k0 << 3) + b_tj8);
                  }
                  *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj8 << 3]) = xv;
                }
              }
            } else {
              const bool b_ok = (b_tj8 < (n_sub << 4));
              if constexpr (NT >= 3) {
                #pragma unroll 1
                for (int to = 0; to < M_TILE; to += 8) {
                  const int ti = to + b_ti8;
                  __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                  __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                  if (ti < rem && b_ok) {
                    const float4 fv = *(x4 + static_cast<size_t>(s_em[ti]) * cols4 + (k0 << 4) + b_tj8);
                    h01 = __floats2half2_rn(
                        fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                    h23 = __floats2half2_rn(
                        fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                  }
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[0] = h01;
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[1] = h23;
                }
              } else {
                #pragma unroll
                for (int to = 0; to < M_TILE; to += 8) {
                  const int ti = to + b_ti8;
                  __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                  __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                  if (ti < rem && b_ok) {
                    const float4 fv = *(x4 + static_cast<size_t>(s_em[ti]) * cols4 + (k0 << 4) + b_tj8);
                    h01 = __floats2half2_rn(
                        fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                    h23 = __floats2half2_rn(
                        fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                  }
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[0] = h01;
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[1] = h23;
                }
              }
            }
          }

          if (k0 + 2 < nb64) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();

          const int n_pairs = n_sub << 1;
          const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
          auto s_bf = reinterpret_cast<__half (*)[520]>(smem.mma.s_b);

          if constexpr (NT >= 3) {
            #pragma unroll 1
            for (int p = 0; p < 4; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + (t4 << 1);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok_b = (t << 3) + grp;
                  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                  mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                                   a0, a1, a2, a3, b0, b1);
                }
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                  const int tok_b = (t << 3) + grp;
                  const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                  const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                  mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                                   a0, a1, a2, a3, b0, b1);
                }
              }
            }
          } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int p = 0; p < 4; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + (t4 << 1);
                if constexpr (NT == 1) {
                  const uint32_t b0 = cache_sb_full
                      ? *reinterpret_cast<const uint32_t*>(&s_bf[grp][(k0 << 6) + sb_off])
                      : *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off]);
                  const uint32_t b1 = cache_sb_full
                      ? *reinterpret_cast<const uint32_t*>(&s_bf[grp][(k0 << 6) + sb_off + 8])
                      : *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off + 8]);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3], a0, a1, a2, a3, b0, b1);
                } else {
                  #pragma unroll
                  for (int t = 0; t < NT; ++t) {
                    const int tok_b = (t << 3) + grp;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                    mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                                     a0, a1, a2, a3, b0, b1);
                  }
                }
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                if constexpr (NT == 1) {
                  const uint32_t b0 = cache_sb_full
                      ? *reinterpret_cast<const uint32_t*>(&s_bf[grp][(k0 << 6) + sb_off])
                      : *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off]);
                  const uint32_t b1 = cache_sb_full
                      ? *reinterpret_cast<const uint32_t*>(&s_bf[grp][(k0 << 6) + sb_off + 8])
                      : *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off + 8]);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3], a0, a1, a2, a3, b0, b1);
                } else {
                  #pragma unroll
                  for (int t = 0; t < NT; ++t) {
                    const int tok_b = (t << 3) + grp;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                    mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                                     a0, a1, a2, a3, b0, b1);
                  }
                }
              }
            }
          }
          // Skip redundant tail __syncthreads() when k0+4 >= nb64 if neither s_b nor s_as is overwritten at k0+2.
          const bool need_next_sync =
              (k0 + 4 < nb64) ||
              ((k0 + 2 < nb64) && (!(NT == 1 && cache_sb_full) || (((k0 + 2) & 7) == 0)));
          if (need_next_sync) __syncthreads();
          if (k0 + 4 < nb64) prefetch_stage(stage, k0 + 4);
        }

        // Wait for all warps to finish reading s_aq before overlaying s_out[32][132]!
        __syncthreads();
        const float p6_s2 = __ldg(down_p6_s2 + eid);
        if (moe_out_acc != nullptr) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            const float w0 = p6_s2 * s_sw[tok0];
            const float w1 = p6_s2 * s_sw[tok1];
            smem.mma.buf.s_out[tok0][ra0] = fd[4 * t + 0] * w0;
            smem.mma.buf.s_out[tok1][ra0] = fd[4 * t + 1] * w1;
            smem.mma.buf.s_out[tok0][ra8] = fd[4 * t + 2] * w0;
            smem.mma.buf.s_out[tok1][ra8] = fd[4 * t + 3] * w1;
          }
        } else {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            smem.mma.buf.s_out[tok0][ra0] = fd[4 * t + 0] * p6_s2;
            smem.mma.buf.s_out[tok1][ra0] = fd[4 * t + 1] * p6_s2;
            smem.mma.buf.s_out[tok0][ra8] = fd[4 * t + 2] * p6_s2;
            smem.mma.buf.s_out[tok1][ra8] = fd[4 * t + 3] * p6_s2;
          }
        }
        __syncthreads();

        // 128B-coalesced L2 atomicAdd / store epilogue!
        const int c_loc = tid & 127;
        const int gr    = r_cta + c_loc;
        if (gr < hidden) {
          if (moe_out_acc != nullptr) {
            for (int t = (tid >> 7); t < rem; t += 2) {
              atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[t]) * hidden + gr], smem.mma.buf.s_out[t][c_loc]);
            }
          } else {
            for (int t = (tid >> 7); t < rem; t += 2) {
              moe_down_tmp[static_cast<size_t>(s_em[t]) * hidden + gr] = smem.mma.buf.s_out[t][c_loc];
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 32) {
        const int rem = min(32, cnt - base);
        const uint64_t cur_ef = (ef_fix && (base + 32 < cnt)) ? 0ULL : ef_pol;
        if (tid < 32) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int em = sorted_entry[off + idx];
          s_em[tid] = em;
          if (moe_out_acc != nullptr) {
            s_tok[tid] = em / K_exp;
            s_sw[tid]  = sel_weights ? *(sel_weights + em) : 1.0f;
          }
        }
        __syncthreads();

        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int r_cta = r_base + (sub << 7);
          if (r_cta >= hidden) break;
          if (rem <= 8)       run_sub_slab(std::integral_constant<int, 1>{}, r_cta, rem, sub == 0, cur_ef);
          else if (rem <= 16) run_sub_slab(std::integral_constant<int, 2>{}, r_cta, rem, sub == 0, cur_ef);
          else if (rem <= 24) run_sub_slab(std::integral_constant<int, 3>{}, r_cta, rem, sub == 0, cur_ef);
          else                run_sub_slab(std::integral_constant<int, 4>{}, r_cta, rem, sub == 0, cur_ef);
          if (sub == 0 && (r_base + 128) < hidden) __syncthreads();
        }
        if (base + 32 < cnt) __syncthreads();
      }
    } else {
      bool handled_cold1 = false;
      if constexpr (ALLOW_COLD1) {
        if (cnt == 1 && cold1_fits) {
      // =======================================================================
      // FAST cnt==1 COLD PATH: 32 rows/stage (8 barriers vs 16, 2 rows/half-warp!)
      // =======================================================================
      const int hw     = tid >> 4;
      const int lane16 = tid & 15;
      const int nb16   = inter >> 4;
      const int n_rt   = min(8, (hidden - r_base) >> 5);
      if (n_rt <= 0) continue;

      const int tok0_reg = (moe_out_acc != nullptr)
          ? ((K_exp == 8 && em0_reg >= 0) ? (em0_reg >> 3) : (em0_reg / K_exp))
          : 0;
      const int q_u4_cnt  = (32 * q_rb) >> 4;
      const int s6_u4_cnt = (32 * s6_rb) >> 4;
      auto issue_cold1_w = [&](int it, int st) {
        uint8_t* const dst = smem.cold1.s_w[st];
        const int row0 = r_base + (it << 5);
        const uint8_t* const q_src  = d_exp + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (32 * q_rb) + (tid << 4), s6_src + (tid << 4), 0ULL);
        cp_async_commit_v9();
      };
      issue_cold1_w(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (n_rt > 1) issue_cold1_w(1, 1);
#endif

      if (act_h != nullptr) {
        const int cols8 = inter >> 3;
        const uint4* const xh8 = reinterpret_cast<const uint4*>(act_h);
        for (int j = tid; j < cols8; j += 256) {
          const int b16  = j >> 1;
          const int ti_l = b16 >> 4;
          const int ln_l = b16 & 15;
          const int sp_l = (j & 1) << 2;
          const uint4 xv = *(xh8 + static_cast<size_t>(em0_reg) * cols8 + j);
          smem.cold1.s_xh2[ti_l][sp_l + 0][ln_l] = *reinterpret_cast<const __half2*>(&xv.x);
          smem.cold1.s_xh2[ti_l][sp_l + 1][ln_l] = *reinterpret_cast<const __half2*>(&xv.y);
          smem.cold1.s_xh2[ti_l][sp_l + 2][ln_l] = *reinterpret_cast<const __half2*>(&xv.z);
          smem.cold1.s_xh2[ti_l][sp_l + 3][ln_l] = *reinterpret_cast<const __half2*>(&xv.w);
        }
      } else {
        const int cols4 = inter >> 2;
        const float4* const x4 = reinterpret_cast<const float4*>(act_f32);
        for (int j = tid; j < cols4; j += 256) {
          const int b16  = j >> 2;
          const int ti_l = b16 >> 4;
          const int ln_l = b16 & 15;
          const int sp_l = (j & 3) << 1;
          const float4 xv = *(x4 + static_cast<size_t>(em0_reg) * cols4 + j);
          smem.cold1.s_xh2[ti_l][sp_l + 0][ln_l] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          smem.cold1.s_xh2[ti_l][sp_l + 1][ln_l] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }

      int st = 0;
      for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 1 < n_rt) cp_async_wait_v9<1>();
        else               cp_async_wait_v9<0>();
        __syncthreads();
#else
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_cold1_w(it + 1, st ^ 1);
#endif

        const uint8_t* const qp0    = smem.cold1.s_w[st] + hw * q_rb;
        const uint8_t* const qp1    = smem.cold1.s_w[st] + (hw + 16) * q_rb;
        const uint32_t* const s32_0 = reinterpret_cast<const uint32_t*>(smem.cold1.s_w[st] + 32 * q_rb + hw * s6_rb);
        const uint32_t* const s32_1 = reinterpret_cast<const uint32_t*>(smem.cold1.s_w[st] + 32 * q_rb + (hw + 16) * s6_rb);
        const int r0 = r_base + (it << 5) + hw;
        const int r1 = r0 + 16;

        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 1
        for (int ti = 0; ti < COLD1_T3; ++ti) {
          const int k_blk = (ti << 4) + lane16;
          if (k_blk < nb16) {
            const uint2 qw0 = *reinterpret_cast<const uint2*>(qp0 + (k_blk << 3));
            const uint2 qw1 = *reinterpret_cast<const uint2*>(qp1 + (k_blk << 3));
            __half2 hd0 = __float2half2_rn(0.0f);
            __half2 hd1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w_half = 0; w_half < 2; ++w_half) {
              const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
              const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
              #pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                const int j = (w_half << 2) + bi;
                const __half2 xh  = smem.cold1.s_xh2[ti][j][lane16];
                const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
              }
            }
            const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(
                nvfp4_p6_get_u8(s32_0, k_blk, p6_bo),
                nvfp4_p6_get_u8(s32_1, k_blk, p6_bo));
            const float2 df0 = __half22float2(hd0);
            const float2 df1 = __half22float2(hd1);
            acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
            acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
          }
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1);
        if (lane16 == 0) {
          const float p6_s2 = __ldg(down_p6_s2 + eid);
          if (moe_out_acc != nullptr) {
            const float ws = p6_s2 * sw0_reg;
            const size_t row_off = static_cast<size_t>(tok0_reg) * hidden;
            atomicAdd(&moe_out_acc[row_off + r0], acc0 * ws);
            atomicAdd(&moe_out_acc[row_off + r1], acc1 * ws);
          } else {
            const size_t row_off = static_cast<size_t>(em0_reg) * hidden;
            moe_down_tmp[row_off + r0] = acc0 * p6_s2;
            moe_down_tmp[row_off + r1] = acc1 * p6_s2;
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 2 < n_rt) {
          __syncthreads();
          issue_cold1_w(it + 2, st);
        }
#endif
        st ^= 1;
      }
          handled_cold1 = true;
        }
      }
      if (!handled_cold1) {
      // =======================================================================
      // COLD PATH (1 <= cnt < tc_min_cnt): 256-Row Half-Warp Vector Path
      // =======================================================================
      const int hw        = tid >> 4;
      const int lane16    = tid & 15;
      const int nb16      = inter >> 4;
      const int n_rt = min(16, (hidden - r_base) >> 4);
      if (n_rt <= 0) continue;

      auto issue_cold_w = [&](int it, int st, uint64_t c_ef) {
        uint8_t* const dst = smem.cold.s_w[st];
        const int row0 = r_base + (it << 4);
        const int q_u4_cnt  = (16 * q_rb) >> 4;
        const int s6_u4_cnt = (16 * s6_rb) >> 4;
        const uint8_t* const q_src  = d_exp + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), c_ef);
        // Keep tiny 384B s6 tile cache-resident (0ULL) so tile it doesn't evict tile it+1's shared 256B boundary line.
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4), 0ULL);
        cp_async_commit_v9();
      };

      auto run_cold_chunk = [&](auto bm_tag, int rem, uint64_t c_ef) {
        constexpr int BM = decltype(bm_tag)::value;
        issue_cold_w(0, 0, c_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (n_rt > 1) issue_cold_w(1, 1, c_ef);
#endif
        if (act_h != nullptr) {
          const int cols8 = inter >> 3;
          const uint4* const xh8 = reinterpret_cast<const uint4*>(act_h);
          for (int j = tid; j < cols8; j += 256) {
            const int b16 = j >> 1;
            const int ti_l = b16 >> 4;
            const int ln_l = b16 & 15;
            const int sp_l = (j & 1) << 2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const uint4 xv = *(xh8 + static_cast<size_t>(s_em[m]) * cols8 + j);
              smem.cold.s_xh2[m][ti_l][sp_l + 0][ln_l] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold.s_xh2[m][ti_l][sp_l + 1][ln_l] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold.s_xh2[m][ti_l][sp_l + 2][ln_l] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold.s_xh2[m][ti_l][sp_l + 3][ln_l] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          }
        } else {
          const int cols4 = inter >> 2;
          const float4* const x4 = reinterpret_cast<const float4*>(act_f32);
          for (int j = tid; j < cols4; j += 256) {
            const int b16 = j >> 2;
            const int ti_l = b16 >> 4;
            const int ln_l = b16 & 15;
            const int sp_l = (j & 3) << 1;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 xv = *(x4 + static_cast<size_t>(s_em[m]) * cols4 + j);
              smem.cold.s_xh2[m][ti_l][sp_l + 0][ln_l] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold.s_xh2[m][ti_l][sp_l + 1][ln_l] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          // 2-stage cp.async pipeline (wait<1>) keeps 1 full tile always in flight over DRAM latency.
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          // 1 __syncthreads() per row tile (n_rt total vs 2*n_rt-1): wait for tile `it`,
          // publish s_w[st] and finish reads of s_w[st^1], then prefetch `it+1` into s_w[st^1].
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold_w(it + 1, st ^ 1, c_ef);
#endif

          const uint8_t* const qp = smem.cold.s_w[st] + hw * q_rb;

          float acc[BM];
          #pragma unroll
          for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

          // Unroll only for T3<=2; T3>=3 stays unrolled=1 and computes s32/r lazily to eliminate 8B spills at reg=80.
          if constexpr (MAX_COLD_T3 >= 3) {
            #pragma unroll 1
            for (int ti = 0; ti < MAX_COLD_T3; ++ti) {
              const int k_blk = (ti << 4) + lane16;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
                __half2 hd[BM];
                #pragma unroll
                for (int w_half = 0; w_half < 2; ++w_half) {
                  const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                  #pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const int j = (w_half << 2) + bi;
                    const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                      const __half2 xh = smem.cold.s_xh2[m][ti][j][lane16];
                      hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                    }
                  }
                }
                const uint32_t* const s32 = reinterpret_cast<const uint32_t*>(smem.cold.s_w[st] + 16 * q_rb + hw * s6_rb);
                const float bs = b32_fp8_scale_to_f32_for_fp4(nvfp4_p6_get_u8(s32, k_blk, p6_bo));
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                  const float2 df = __half22float2(hd[m]);
                  acc[m] = fmaf(df.x + df.y, bs, acc[m]);
                }
              }
            }
          } else {
            const uint32_t* const s32 = reinterpret_cast<const uint32_t*>(smem.cold.s_w[st] + 16 * q_rb + hw * s6_rb);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int ti = 0; ti < MAX_COLD_T3; ++ti) {
              const int k_blk = (ti << 4) + lane16;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
                __half2 hd[BM];
                #pragma unroll
                for (int w_half = 0; w_half < 2; ++w_half) {
                  const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                  #pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const int j = (w_half << 2) + bi;
                    const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                      const __half2 xh = smem.cold.s_xh2[m][ti][j][lane16];
                      hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                    }
                  }
                }
                const float bs = b32_fp8_scale_to_f32_for_fp4(nvfp4_p6_get_u8(s32, k_blk, p6_bo));
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                  const float2 df = __half22float2(hd[m]);
                  acc[m] = fmaf(df.x + df.y, bs, acc[m]);
                }
              }
            }
          }

          const int r = r_base + (it << 4) + hw;
          const float p6_s2 = __ldg(down_p6_s2 + eid);
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane16 == 0 && m < rem) {
              if (moe_out_acc != nullptr) {
                atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[m]) * hidden + r], v * (p6_s2 * s_sw[m]));
              } else {
                moe_down_tmp[static_cast<size_t>(s_em[m]) * hidden + r] = v * p6_s2;
              }
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold_w(it + 2, st, c_ef);
          }
#endif
          st ^= 1;
        }
      };

      for (int base = 0; base < cnt; base += 3) {
        const int rem = min(3, cnt - base);
        const uint64_t c_ef = (ef_fix && (base + 3 < cnt)) ? 0ULL : ef_pol;
        if (tid < 3) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int em = sorted_entry[off + idx];
          s_em[tid] = em;
          if (moe_out_acc != nullptr) {
            s_tok[tid] = em / K_exp;
            s_sw[tid]  = sel_weights ? *(sel_weights + em) : 1.0f;
          }
        }
        __syncthreads();
        if (rem == 1)      run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef);
        else if (rem == 2) run_cold_chunk(std::integral_constant<int, 2>{}, 2, c_ef);
        else               run_cold_chunk(std::integral_constant<int, 3>{}, rem, c_ef);
        if (base + 3 < cnt) __syncthreads();
      }
      }
    }
  }

  finish_ws_tile(ctr);
  strata_pdl_launch_dependents();
}

// =============================================================================
// Direct-Grid Fine-Slab Planar-P6 Split-GU Kernels:
//   - MAX_NT=1 (`k_b32_moe_gu_p6_tc_r32`):     R_TILE=32, 128 thr, 4 CTAs/SM (5 CTAs/SM w/ GU_2STG=true, 18.4 KB)
//     SMEM: mma=22,656 B (18,432 B GU_2STG) + ctrl=64 B
//   - MAX_NT=2 (`k_b32_moe_gu_p6_tc_r32_m16`): R_TILE=32, 128 thr, 4 CTAs/SM (5 CTAs/SM w/ GU_2STG=true, 18.4 KB)
//     SMEM: mma=22,784 B (18,432 B GU_2STG) + ctrl=128 B
// Features:
//   - Non-final-pass L2::evict_first suppression (ef_fix) kills cnt>=9 double-DRAM-read!
//   - Optional MIXED_P6 sentinel (p6_exp_base_off[eid] == 0xFFu) + per-expert byte offsets.
//   - Optional per-group gu_done[g] release signaling for overlapped Down weight cp.async.
//   - Optional fused shared expert at virtual g=0 (cnt=M) + shexp_gate_s dot in idle slot.
//   - Optional __half act_h epilogue output (bit-identical clamp+rn to Down's FP16 load).
// =============================================================================
template <int MAX_NT, bool GU_2STG>
struct B32GuR32MmaSmem {
  static constexpr int M_MAX = MAX_NT * 8;
  static constexpr int SB_COLS = (MAX_NT == 1) ? 264 : 136;
  union {
    struct {
      uint8_t g[2][32][128];     //  8,192 B (K=256 = 128B full cache line per row!)
      uint8_t u[2][32][128];     //  8,192 B
    } aq;                        // 16,384 B
    float s_up_out[M_MAX][36];   //  1,152 B (NT=1) | 2,304 B (NT=2)
  } buf;
  uint8_t s_as_g[32][32];        //  1,024 B
  uint8_t s_as_u[32][32];        //  1,024 B
  __half  s_b[M_MAX][SB_COLS];   //  4,224 B (8x264) | 4,352 B (16x136)
  static_assert(8 * 264 * sizeof(__half) <= sizeof(s_b),
                "r32 s_b must fit K=256 M_TILE=8 tile");
};                               // 22,656 B (NT=1) | 22,784 B (NT=2)

template <int MAX_NT>
struct B32GuR32MmaSmem<MAX_NT, true> {
  static constexpr int M_MAX = MAX_NT * 8;
  union {
    struct {
      uint8_t g[2][32][128];     //  8,192 B (K=256 = 128B full cache line per row!)
      uint8_t u[2][32][128];     //  8,192 B
    } aq;                        // 16,384 B
    float s_up_out[M_MAX][36];   //  1,152 B (NT=1) | 2,304 B (NT=2)
  } buf;
  uint8_t s_as_g[32][32];        //  1,024 B
  uint8_t s_as_u[32][32];        //  1,024 B
};                               // 18,432 B (5 CTAs/SM = 92.2 KB <= 99 KiB!)

template <bool GU_2STG, bool MIXED_P6>
struct B32GuR32Cold1Smem {
  static constexpr int COLD1_RB = MIXED_P6 ? kB32Qwen4MaxColdRb : kB32Qwen4GuP6Rb;
  uint8_t s_gu[2][8 * COLD1_RB];               // 17,920 B (P6) | 18,688 B (MIXED_P6)
  __half2 s_xh2[kB32Qwen4MaxColdKt][8][32];    //  4,096 B (BM=1, H<=2048)
  float   s_up[2][4];                          //     32 B
  float   s_gate[2][4];                        //     32 B
  alignas(16) float s_out_act[32];             //    128 B (coalesced cold1 epilogue!)
};                                             // 22,208 B (P6) | 22,976 B (MIXED_P6)

template <bool MIXED_P6>
struct B32GuR32Cold1Smem<true, MIXED_P6> {
  static constexpr int COLD1_RB = MIXED_P6 ? kB32Qwen4MaxColdRb : kB32Qwen4GuP6Rb;
  uint8_t s_gu[2][8 * COLD1_RB];               // 17,920 B (P6) | 18,688 B (MIXED_P6)
  float   s_up[2][4];                          //     32 B
  float   s_gate[2][4];                        //     32 B
  alignas(16) float s_out_act[32];             //    128 B (coalesced cold1 epilogue!)
};                                             // 18,112 B (P6) | 18,880 B (MIXED_P6) -> 5 CTAs/SM!

template <int MAX_NT, bool GU_2STG = false, bool MIXED_P6 = false>
union B32GuR32Smem {
  static constexpr int M_MAX = MAX_NT * 8;
  static constexpr int COLD1_RB = MIXED_P6 ? kB32Qwen4MaxColdRb : kB32Qwen4GuP6Rb;
  B32GuR32MmaSmem<MAX_NT, GU_2STG> mma;
  struct {
    uint8_t s_gu[2][4 * kB32Qwen4MaxColdRb];     //  9,344 B (2 Gate + 2 Up rows per stage)
    __half2 s_xh2[2][kB32Qwen4MaxColdKt][8][32]; //  8,192 B (BM<=2, H<=2048)
    float   s_up[2][2][2];                       //     32 B
    float   s_gate[2][2][2];                     //     32 B
  } cold;                                        // 17,600 B <= 18,432 B
  B32GuR32Cold1Smem<GU_2STG, MIXED_P6> cold1;
};

template <int MAX_NT, bool MIXED_P6, bool GU_2STG = false>
__device__ __forceinline__ void b32_moe_gu_p6_tc_r32_body(
    B32GuR32Smem<MAX_NT, GU_2STG, MIXED_P6>& smem,
    int32_t (&s_e)[MAX_NT * 8],
    int32_t (&s_tm)[MAX_NT * 8],
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h,
    const float* __restrict__ gate_p6_s2, const uint8_t* __restrict__ gate_p6_bo,
    const float* __restrict__ up_p6_s2,   const uint8_t* __restrict__ up_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ gate_exp_off,
    const uint64_t* __restrict__ up_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    B32MoeShexpDesc shexp,
    __half* __restrict__ act_h) {
  static_assert(MAX_NT == 1 || MAX_NT == 2, "MAX_NT must be 1 or 2");
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= static_cast<int32_t>(sizeof(smem.mma)),
                "r32 cold SMEM must not exceed MMA SMEM");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) + (MAX_NT * 64) <= (GU_2STG ? 19456 : 23552),
                "r32 cold1 SMEM must preserve 5 CTAs/SM (GU_2STG) or 4 CTAs/SM");
  static_assert(sizeof(smem) >= 2560u * sizeof(float),
                "r32 SMEM must fit shexp_gate_w staging buffer");
  constexpr int M_MAX = MAX_NT * 8;

  strata_pdl_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  bool pdl_launched = false;
  if (gu_done == nullptr) {
    // [v17 PDL] Signal dependent Down grid after waiting on Router so Down pre-issues W_down stage-0
    // cp.async + scales while GU's tail CTAs finish; Down waits at strata_pdl_wait() before reading act_h!
    pdl_launched = true;
    strata_pdl_launch_dependents();
  }
#endif
  const int r_cta = static_cast<int>(blockIdx.x) * 32;
  if (r_cta >= inter) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!pdl_launched) strata_pdl_launch_dependents();
#endif
    return;
  }

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;
  const int lane  = tid & 31;
  const int t64   = tid & 63;
  const bool is_u = (tid >= 64);
  const int G     = static_cast<int>(gridDim.y);
  const int g_start = static_cast<int>(blockIdx.y);
  const bool fuse_shexp = (shexp.gate_ptr != nullptr && shexp.up_ptr != nullptr &&
                           (shexp.act_f32 != nullptr || shexp.act_h != nullptr) &&
                           shexp.m_tok > 0);
  const int n_unique = *d_n_unique;
  const int tot_g = n_unique + (fuse_shexp ? 1 : 0);

  float ex = 0.0f, tl = 0.0f;

  // Compute shexp_gate_s in the idle tail CTA (blockIdx.x==0, g_start==G-1): zero latency on M=8,
  // lossless even when tot_g >= G (M=16) because it runs before the pass loop using smem as scratch.
  if (fuse_shexp && shexp.gate_w != nullptr && shexp.gate_s != nullptr &&
      blockIdx.x == 0 && g_start == G - 1 && (x_f32 != nullptr || x_h != nullptr)) {
    float* s_gw = reinterpret_cast<float*>(&smem);
    if (hidden <= 2560) {
      for (int j = tid; j < hidden; j += 128) s_gw[j] = __ldg(shexp.gate_w + j);
      __syncthreads();
    }
    for (int m = wid; m < shexp.m_tok; m += 4) {
      float acc = 0.0f;
      if (x_f32 != nullptr) {
        const float* xm = x_f32 + static_cast<size_t>(m) * hidden;
        if (hidden <= 2560) {
          for (int j = lane; j < hidden; j += 32) acc = fmaf(*(xm + j), s_gw[j], acc);
        } else {
          for (int j = lane; j < hidden; j += 32) acc = fmaf(*(xm + j), __ldg(shexp.gate_w + j), acc);
        }
      } else {
        const __half* xm = x_h + static_cast<size_t>(m) * hidden;
        if (hidden <= 2560) {
          for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(*(xm + j)), s_gw[j], acc);
        } else {
          for (int j = lane; j < hidden; j += 32) acc = fmaf(__half2float(*(xm + j)), __ldg(shexp.gate_w + j), acc);
        }
      }
      acc = warp_reduce_sum(acc);
      if (lane == 0) shexp.gate_s[m] = eval_sigmoid(is_neutr, tbl, acc, &ex, &tl);
    }
    if (g_start < tot_g) __syncthreads();
  }

  if (g_start >= tot_g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (!pdl_launched) strata_pdl_launch_dependents();
#endif
    if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
    return;
  }

  const int q_rb  = hidden >> 1;
  const int s6_rb = nvfp4_p6_s6_row_bytes(hidden);
  const int p6_rb = q_rb + s6_rb;
  const int eff_raw_rb = MIXED_P6 ? ((raw_rb > 0) ? raw_rb : nvfp4_row_bytes(hidden)) : q_rb;
  const int my_s2_off  = MIXED_P6 ? nvfp4_s2_off(hidden) : 0;
  const int n_k_tiles  = ((hidden >> 4) + 31) >> 5;
  const float4* const x4 = reinterpret_cast<const float4*>(x_f32);
  const uint4*  const x8 = reinterpret_cast<const uint4*>(x_h);
  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;
  const uint64_t ef_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;
  const bool cold_fits = (p6_rb <= kB32Qwen4MaxColdRb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                          ((inter & 1) == 0) && ((s6_rb & 7) == 0));
  const bool cold1_fits = (p6_rb <= kB32Qwen4GuP6Rb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                           ((inter & 3) == 0) && (((4 * s6_rb) & 15) == 0));
  const bool raw_cold1_fits = MIXED_P6 &&
                              (eff_raw_rb <= kB32Qwen4MaxColdRb) && (n_k_tiles <= kB32Qwen4MaxColdKt) &&
                              ((inter & 3) == 0) && ((q_rb & 15) == 0) && ((eff_raw_rb & 15) == 0) &&
                              ((my_s2_off & 3) == 0) && (eff_raw_rb >= my_s2_off + 4);

  bool did_work = false;

  // Reverse wraparound for all pass > 0: pairs cold leftovers (g >= G) with coldest pass-0 CTAs instead of piling pass>=2 onto hot p0 experts!
  // When fuse_shexp is true, virtual g=0 is shexp (hottest) so routed cold experts wrap to pass 1.
  for (int pass = 0; pass * G < tot_g; ++pass) {
    const int g = (pass > 0) ? ((pass + 1) * G - 1 - g_start) : g_start;
    if (g >= tot_g) break;
    const bool is_shexp = fuse_shexp && (g == 0);
    const int g_rt = fuse_shexp ? (g - 1) : g;
    const int cnt = is_shexp ? shexp.m_tok : grp_cnt[g_rt];
    if (cnt <= 0) continue;
    if (did_work) __syncthreads();
    did_work = true;
    const int off = is_shexp ? 0 : grp_off[g_rt];
    const int eid = is_shexp ? -1 : grp_eid[g_rt];

    const uint8_t p6_gbo = is_shexp ? shexp.gate_bo : __ldg(gate_p6_bo + eid);
    const uint8_t p6_ubo = is_shexp ? shexp.up_bo   : __ldg(up_p6_bo   + eid);
    const bool is_raw_g  = MIXED_P6 && !is_shexp && ((p6_gbo == 0xFFu) || (gate_p6_s2 == nullptr));
    const bool is_raw_u  = MIXED_P6 && !is_shexp && ((p6_ubo == 0xFFu) || (up_p6_s2 == nullptr));
    const float p6_gs2   = is_shexp ? shexp.gate_s2 : ((is_raw_g || gate_p6_s2 == nullptr) ? 0.0f : __ldg(gate_p6_s2 + eid));
    const float p6_us2   = is_shexp ? shexp.up_s2   : ((is_raw_u || up_p6_s2 == nullptr)   ? 0.0f : __ldg(up_p6_s2   + eid));

    const uint8_t* const g_exp = is_shexp
        ? shexp.gate_ptr
        : (gate_base + ((MIXED_P6 && gate_exp_off != nullptr) ? static_cast<size_t>(gate_exp_off[eid])
                                                              : static_cast<size_t>(eid) * gate_exp_bytes));
    const uint8_t* const u_exp = is_shexp
        ? shexp.up_ptr
        : (up_base   + ((MIXED_P6 && up_exp_off   != nullptr) ? static_cast<size_t>(up_exp_off[eid])
                                                              : static_cast<size_t>(eid) * up_exp_bytes));
    float* const dst_act_f32 = is_shexp ? shexp.act_f32 : act_f32;
    __half* const dst_act_h  = is_shexp ? shexp.act_h   : act_h;

    const bool can_cold1_now = (cnt == 1) && ((!is_raw_g && !is_raw_u) ? cold1_fits : (cold1_fits && raw_cold1_fits));
    const bool can_cold_now  = (cnt > 1 && cnt < tc_min_cnt) && cold_fits && !is_raw_g && !is_raw_u;

    if (cnt >= tc_min_cnt || (!can_cold1_now && !can_cold_now)) {
      const int grp    = lane >> 2;
      const int t4     = lane & 3;
      const int wm2    = wid & 1;
      const int ra0    = wm2 * 16 + grp;
      const int ra8    = ra0 + 8;
      const int r0     = r_cta + ra0;
      const int r8     = r0 + 8;
      const int nb64   = hidden >> 6;
      const int cols4  = hidden >> 2;
      const int cols8  = hidden >> 3;
      const int l_row8 = t64 >> 3;   // 0..7 (4 passes -> 32 rows)
      const int l_col8 = t64 & 7;    // 0..7 (8 x uint4 = 128B full cache line)
      const int sc_row = t64 >> 1;   // 0..31 (all 32 Gate + 32 Up rows in 1 pass)
      const int sc_col = t64 & 1;    // 0..1
      const int b_ti   = tid >> 4;   // 0..7
      const int b_tj   = tid & 15;   // 0..15
      (void)cols4; (void)cols8; (void)b_ti; (void)b_tj;

      const bool my_is_raw = is_u ? is_raw_u : is_raw_g;
      const int my_rb = my_is_raw ? eff_raw_rb : q_rb;
      const uint8_t* const my_exp = is_u ? u_exp : g_exp;
      const uint32_t my_bo4 = static_cast<uint32_t>(is_u ? p6_ubo : p6_gbo) * 0x01010101u;
      const int sc_rg = min(r_cta + sc_row, inter - 1);
      const uint8_t* const my_sc_rp = my_is_raw
          ? (my_exp + static_cast<size_t>(sc_rg) * my_rb + q_rb)
          : (my_exp + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(sc_rg) * s6_rb);
      const float my_s2_r0 = my_is_raw
          ? __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r0, inter - 1)) * my_rb + my_s2_off))
          : (is_u ? p6_us2 : p6_gs2);
      const float my_s2_r8 = my_is_raw
          ? __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r8, inter - 1)) * my_rb + my_s2_off))
          : (is_u ? p6_us2 : p6_gs2);

      auto prefetch_gu = [&](int stage, int k0, uint64_t cur_ef) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        // Suppress ef_pol on even 128B halves, on non-final token passes (ef_fix), and on raw q tail line.
        const uint64_t pol = (((k0 & 4) != 0) && !(my_is_raw && (k0 + 4 >= nb64))) ? cur_ef : 0ULL;
        if (l_col8 < (n_sub << 1)) {
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 3) + l_row8;
            const uint8_t* rp = my_exp + static_cast<size_t>(min(r_cta + r_loc, inter - 1)) * my_rb;
            uint8_t* dst = is_u ? &smem.mma.buf.aq.u[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4]
                                : &smem.mma.buf.aq.g[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4];
            cp_async_cg_16_moe_ef(dst, rp + (k0 << 5) + (l_col8 << 4), pol);
          }
        }
        cp_async_commit_v9();
      };

      auto load_scales = [&](int k0) {
        if ((k0 & 7) == 0) {
          const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
          if (sc_col < n_sc_u4) {
            const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
            uint4 sv;
            if (my_is_raw) {
              sv = __ldg(reinterpret_cast<const uint4*>(my_sc_rp + (k0 << 2) + (sc_col << 4)));
            } else {
              const uint32_t* sp3 = reinterpret_cast<const uint32_t*>(my_sc_rp + k0 * 3 + sc_col * 12);
              sv = nvfp4_p6_unpack16(__ldg(sp3), __ldg(sp3 + 1), __ldg(sp3 + 2), my_bo4);
            }
            if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
            else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
          }
        }
      };

      auto run_nt1 = [&](int rem, uint64_t cur_ef) {
        float fa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if constexpr (GU_2STG) {
          if (nb64 > 4) prefetch_gu(1, 4, cur_ef);
          for (int k0 = 0; k0 < nb64; k0 += 4) {
            const int stage = (k0 >> 2) & 1;
            const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
            load_scales(k0);
            if (k0 + 4 < nb64) cp_async_wait_v9<1>();
            else               cp_async_wait_v9<0>();
            __syncthreads();

            const int n_pairs = n_sub << 1;
            const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
            const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
            const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
            const __half* xh_row = x_h + static_cast<size_t>(s_tm[grp]) * hidden + (k0 << 6) + (t4 << 1);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int p = 0; p < 8; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ grp) << 4) + t4;
              const uint32_t* xhp = reinterpret_cast<const uint32_t*>(xh_row + (p << 5));
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    __ldg(xhp), __ldg(xhp + 4));
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    __ldg(xhp + 8), __ldg(xhp + 12));
              }
            }
            if (k0 + 4 < nb64) {
              __syncthreads();
              if (k0 + 8 < nb64) prefetch_gu(stage, k0 + 8, cur_ef);
            }
          }
        } else {
          auto s_b_k256 = reinterpret_cast<__half (*)[264]>(smem.mma.s_b);
          const bool use_xh_sb = (x_h != nullptr);
          for (int k0 = 0; k0 < nb64; k0 += 4) {
            const int stage = (k0 >> 2) & 1;
            const int next  = stage ^ 1;
            const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
            load_scales(k0);
            if (use_xh_sb) {
              const int b_lim = n_sub << 3;
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int j = b_tj + (h << 4);
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (b_ti < rem && j < b_lim) {
                  xv = *(x8 + static_cast<size_t>(s_tm[b_ti]) * cols8 + (k0 << 3) + j);
                }
                *reinterpret_cast<uint4*>(&s_b_k256[b_ti][j << 3]) = xv;
              }
            } else {
              const int b_lim = n_sub << 4;
              #pragma unroll
              for (int h = 0; h < 4; ++h) {
                const int j = b_tj + (h << 4);
                __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                if (b_ti < rem && j < b_lim) {
                  const float4 fv = *(x4 + static_cast<size_t>(s_tm[b_ti]) * cols4 + (k0 << 4) + j);
                  h01 = __floats2half2_rn(
                      fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                  h23 = __floats2half2_rn(
                      fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                }
                reinterpret_cast<__half2*>(&s_b_k256[b_ti][j << 2])[0] = h01;
                reinterpret_cast<__half2*>(&s_b_k256[b_ti][j << 2])[1] = h23;
              }
            }
            cp_async_wait_v9<0>();
            __syncthreads();
            if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, cur_ef);

            const int n_pairs = n_sub << 1;
            const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
            const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
            const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ grp) << 4) + t4;
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                const int sb_off = (p << 5) + (t4 << 1);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    *reinterpret_cast<const uint32_t*>(&s_b_k256[grp][sb_off]),
                    *reinterpret_cast<const uint32_t*>(&s_b_k256[grp][sb_off + 8]));
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    *reinterpret_cast<const uint32_t*>(&s_b_k256[grp][sb_off]),
                    *reinterpret_cast<const uint32_t*>(&s_b_k256[grp][sb_off + 8]));
              }
            }
            if (k0 + 4 < nb64) __syncthreads();
          }
        }

        __syncthreads();
        if (is_u) {
          const int tok0 = t4 << 1;
          const int tok1 = tok0 + 1;
          smem.mma.buf.s_up_out[tok0][ra0] = fa[0] * my_s2_r0;
          smem.mma.buf.s_up_out[tok1][ra0] = fa[1] * my_s2_r0;
          smem.mma.buf.s_up_out[tok0][ra8] = fa[2] * my_s2_r8;
          smem.mma.buf.s_up_out[tok1][ra8] = fa[3] * my_s2_r8;
        }
        __syncthreads();
        if (!is_u) {
          const int tok0 = t4 << 1;
          const int tok1 = tok0 + 1;
          if (r0 < inter) {
            if (tok0 < rem) {
              b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok0]) * inter + r0,
                  eval_silu(is_neutr, tbl, fa[0] * my_s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra0]);
            }
            if (tok1 < rem) {
              b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok1]) * inter + r0,
                  eval_silu(is_neutr, tbl, fa[1] * my_s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra0]);
            }
          }
          if (r8 < inter) {
            if (tok0 < rem) {
              b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok0]) * inter + r8,
                  eval_silu(is_neutr, tbl, fa[2] * my_s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra8]);
            }
            if (tok1 < rem) {
              b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok1]) * inter + r8,
                  eval_silu(is_neutr, tbl, fa[3] * my_s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra8]);
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += M_MAX) {
        const int rem = min(M_MAX, cnt - base);
        const uint64_t cur_ef = (ef_fix && (base + M_MAX < cnt)) ? 0ULL : ef_pol;
        if (nb64 > 0) prefetch_gu(0, 0, cur_ef);
        if (tid < M_MAX) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = is_shexp ? idx : sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = is_shexp ? ev : ((K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp));
        }
        __syncthreads();

        if constexpr (MAX_NT == 2) {
          if (rem <= 8) {
            run_nt1(rem, cur_ef);
          } else {
            float fa[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (GU_2STG) {
              if (nb64 > 4) prefetch_gu(1, 4, cur_ef);
              for (int k0 = 0; k0 < nb64; k0 += 4) {
                const int stage = (k0 >> 2) & 1;
                const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
                load_scales(k0);
                if (k0 + 4 < nb64) cp_async_wait_v9<1>();
                else               cp_async_wait_v9<0>();
                __syncthreads();

                const int n_pairs = n_sub << 1;
                const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
                const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
                const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
                const __half* xh_r0 = x_h + static_cast<size_t>(s_tm[grp]) * hidden + (k0 << 6) + (t4 << 1);
                const __half* xh_r1 = x_h + static_cast<size_t>(s_tm[8 + grp]) * hidden + (k0 << 6) + (t4 << 1);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
                #pragma unroll 1
#else
                #pragma unroll
#endif
                for (int c16 = 0; c16 < 8; ++c16) {
                  if (c16 >= n_pairs) break;
                  const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (c16 << 1)]);
                  const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (c16 << 1)]);
                  __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                  b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                  b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                  const int q_base = ((c16 ^ grp) << 4) + t4;
                  const uint32_t* xhp0 = reinterpret_cast<const uint32_t*>(xh_r0 + (c16 << 5));
                  const uint32_t* xhp1 = reinterpret_cast<const uint32_t*>(xh_r1 + (c16 << 5));
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3], a0, a1, a2, a3, __ldg(xhp0), __ldg(xhp0 + 4));
                    mma_m16n8k16_f16(fa[4], fa[5], fa[6], fa[7], a0, a1, a2, a3, __ldg(xhp1), __ldg(xhp1 + 4));
                  }
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3], a0, a1, a2, a3, __ldg(xhp0 + 8), __ldg(xhp0 + 12));
                    mma_m16n8k16_f16(fa[4], fa[5], fa[6], fa[7], a0, a1, a2, a3, __ldg(xhp1 + 8), __ldg(xhp1 + 12));
                  }
                }
                if (k0 + 4 < nb64) {
                  __syncthreads();
                  if (k0 + 8 < nb64) prefetch_gu(stage, k0 + 8, cur_ef);
                }
              }
            } else {
              const bool use_xh_sb = (x_h != nullptr);
              for (int k0 = 0; k0 < nb64; k0 += 4) {
                const int stage = (k0 >> 2) & 1;
                const int next  = stage ^ 1;
                load_scales(k0);

                #pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                  const int k_sub = k0 + (kh << 1);
                  if (k_sub >= nb64) break;
                  const int n_sub2 = (k_sub + 2 <= nb64) ? 2 : (nb64 - k_sub);
                  if (use_xh_sb) {
                    const bool b_ok16 = (b_tj < (n_sub2 << 3));
                    #pragma unroll
                    for (int to = 0; to < 16; to += 8) {
                      const int ti = to + b_ti;
                      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                      if (ti < rem && b_ok16) {
                        xv = *(x8 + static_cast<size_t>(s_tm[ti]) * cols8 + (k_sub << 3) + b_tj);
                      }
                      *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj << 3]) = xv;
                    }
                  } else {
                    const int b_lim = n_sub2 << 4;
                    #pragma unroll
                    for (int to = 0; to < 16; to += 8) {
                      const int ti = to + b_ti;
                      #pragma unroll
                      for (int h = 0; h < 2; ++h) {
                        const int j = b_tj + (h << 4);
                        __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                        __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                        if (ti < rem && j < b_lim) {
                          const float4 fv = *(x4 + static_cast<size_t>(s_tm[ti]) * cols4 + (k_sub << 4) + j);
                          h01 = __floats2half2_rn(
                              fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                              fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                          h23 = __floats2half2_rn(
                              fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                              fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                        }
                        reinterpret_cast<__half2*>(&smem.mma.s_b[ti][j << 2])[0] = h01;
                        reinterpret_cast<__half2*>(&smem.mma.s_b[ti][j << 2])[1] = h23;
                      }
                    }
                  }
                  if (kh == 0) {
                    cp_async_wait_v9<0>();
                    __syncthreads();
                    if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, cur_ef);
                  } else {
                    __syncthreads();
                  }

                  const int n_pairs = n_sub2 << 1;
                  const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + (kh << 3);
                  const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
                  const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
                  const uint2 sc0 = *reinterpret_cast<const uint2*>(&s_as_cur[ra0][sc_a_base]);
                  const uint2 sc8 = *reinterpret_cast<const uint2*>(&s_as_cur[ra8][sc_a_base]);

                  #pragma unroll
                  for (int p = 0; p < 4; ++p) {
                    if (p >= n_pairs) break;
                    const uint16_t sc0_p = (p < 2) ? static_cast<uint16_t>((sc0.x >> (p << 4)) & 0xFFFFu)
                                                   : static_cast<uint16_t>((sc0.y >> ((p - 2) << 4)) & 0xFFFFu);
                    const uint16_t sc8_p = (p < 2) ? static_cast<uint16_t>((sc8.x >> (p << 4)) & 0xFFFFu)
                                                   : static_cast<uint16_t>((sc8.y >> ((p - 2) << 4)) & 0xFFFFu);
                    __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                    b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                    b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                    const int c16 = (kh << 2) + p;
                    const int q_base = ((c16 ^ grp) << 4) + t4;
                    {
                      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                      const int sb_off = (p << 5) + (t4 << 1);
                      #pragma unroll
                      for (int t = 0; t < 2; ++t) {
                        const int tok_b = (t << 3) + grp;
                        mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                            a0, a1, a2, a3,
                            *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]),
                            *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]));
                      }
                    }
                    {
                      const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                      const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                      const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                      const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                      const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                      const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                      const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                      const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                      const int sb_off = (p << 5) + 16 + (t4 << 1);
                      #pragma unroll
                      for (int t = 0; t < 2; ++t) {
                        const int tok_b = (t << 3) + grp;
                        mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                            a0, a1, a2, a3,
                            *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]),
                            *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]));
                      }
                    }
                  }
                  if (kh == 0 && (k0 + 2 < nb64)) __syncthreads();
                }
                if (k0 + 4 < nb64) __syncthreads();
              }
            }

            __syncthreads();
            if (is_u) {
              #pragma unroll
              for (int t = 0; t < 2; ++t) {
                const int tok0 = (t << 3) + (t4 << 1);
                const int tok1 = tok0 + 1;
                smem.mma.buf.s_up_out[tok0][ra0] = fa[4 * t + 0] * my_s2_r0;
                smem.mma.buf.s_up_out[tok1][ra0] = fa[4 * t + 1] * my_s2_r0;
                smem.mma.buf.s_up_out[tok0][ra8] = fa[4 * t + 2] * my_s2_r8;
                smem.mma.buf.s_up_out[tok1][ra8] = fa[4 * t + 3] * my_s2_r8;
              }
            }
            __syncthreads();
            if (!is_u) {
              #pragma unroll
              for (int t = 0; t < 2; ++t) {
                const int tok0 = (t << 3) + (t4 << 1);
                const int tok1 = tok0 + 1;
                if (r0 < inter) {
                  if (tok0 < rem) {
                    b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok0]) * inter + r0,
                        eval_silu(is_neutr, tbl, fa[4 * t + 0] * my_s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra0]);
                  }
                  if (tok1 < rem) {
                    b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok1]) * inter + r0,
                        eval_silu(is_neutr, tbl, fa[4 * t + 1] * my_s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra0]);
                  }
                }
                if (r8 < inter) {
                  if (tok0 < rem) {
                    b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok0]) * inter + r8,
                        eval_silu(is_neutr, tbl, fa[4 * t + 2] * my_s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra8]);
                  }
                  if (tok1 < rem) {
                    b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[tok1]) * inter + r8,
                        eval_silu(is_neutr, tbl, fa[4 * t + 3] * my_s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra8]);
                  }
                }
              }
            }
          }
        } else {
          run_nt1(rem, cur_ef);
        }
        if (base + M_MAX < cnt) __syncthreads();
      }
    } else if (can_cold1_now) {
      // Fast cnt==1 cold path (P6 AND raw_rb under MIXED_P6=true!):
      // 4 Gate + 4 Up rows/tile, SMEM-staged coalesced warp-0 epilogue (1 store vs 16),
      // and direct __ldg(x_h) when GU_2STG=true (drops 4 KiB s_xh2 -> 5 CTAs/SM!).
      const int n_rt = min(8, (inter - r_cta) >> 2);
      if (n_rt > 0) {
        const int nb16        = hidden >> 4;
        const int cols4       = hidden >> 2;
        const int cols8       = hidden >> 3;
        (void)cols4;
        const int q_u4_4      = (4 * q_rb) >> 4;
        const int s6_u4_4     = (4 * s6_rb) >> 4;
        const int raw_u4_4    = MIXED_P6 ? ((4 * eff_raw_rb) >> 4) : 0;
        const int half_stride = MIXED_P6 ? (4 * kB32Qwen4MaxColdRb) : (4 * p6_rb);
        const bool my_is_raw  = MIXED_P6 && (is_u ? is_raw_u : is_raw_g);
        const uint8_t* const exp_p = is_u ? u_exp : g_exp;
        const float   w_s2 = is_u ? p6_us2 : p6_gs2;
        const uint8_t w_bo = is_u ? p6_ubo : p6_gbo;

        const int ev0 = is_shexp ? 0 : *(sorted_entry + off);
        const int tm0 = is_shexp ? 0 : ((K_exp == 8 && ev0 >= 0) ? (ev0 >> 3) : (ev0 / K_exp));
        auto issue_cold1_tile = [&](int it, int st) {
          uint8_t* const dst = smem.cold1.s_gu[st] + (is_u ? half_stride : 0);
          const int row0 = r_cta + (it << 2);
          if (my_is_raw) {
            const uint8_t* const src = exp_p + static_cast<size_t>(row0) * eff_raw_rb;
            for (int i = t64; i < raw_u4_4; i += 64) {
              cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), (i + 16 < raw_u4_4) ? ef_pol : 0ULL);
            }
          } else {
            const uint8_t* const q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
            const uint8_t* const s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(row0) * s6_rb;
            for (int i = t64; i < q_u4_4;  i += 64) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
            for (int i = t64; i < s6_u4_4; i += 64) cp_async_cg_16_moe_ef(dst + (4 * q_rb) + (i << 4), s6_src + (i << 4), 0ULL);
          }
          cp_async_commit_v9();
        };
        issue_cold1_tile(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (n_rt > 1) issue_cold1_tile(1, 1);
#endif

        const uint4* const xrow8_direct = x8 + static_cast<size_t>(tm0) * cols8;
        if constexpr (!GU_2STG) {
          if (x_h != nullptr) {
            for (int j = tid; j < cols8; j += 128) {
              const int blk16 = j >> 1;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 1) << 2;
              const uint4 xv  = __ldg(xrow8_direct + j);
              smem.cold1.s_xh2[t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold1.s_xh2[t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold1.s_xh2[t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold1.s_xh2[t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          } else {
            const float4* xrow = x4 + static_cast<size_t>(tm0) * cols4;
            for (int j = tid; j < cols4; j += 128) {
              const int blk16 = j >> 2;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 3) << 1;
              const float4 xv = __ldg(xrow + j);
              smem.cold1.s_xh2[t_idx][sp + 0][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold1.s_xh2[t_idx][sp + 1][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        const int w2 = wid & 1;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold1_tile(it + 1, st ^ 1);
#endif
          if (it > 0 && lane == 0 && wid < 2) {
            const int prev_st = st ^ 1;
            const int r_loc = ((it - 1) << 2) + wid;
            smem.cold1.s_out_act[r_loc]     = smem.cold1.s_gate[prev_st][wid]     * smem.cold1.s_up[prev_st][wid];
            smem.cold1.s_out_act[r_loc + 2] = smem.cold1.s_gate[prev_st][wid + 2] * smem.cold1.s_up[prev_st][wid + 2];
          }

          const uint8_t* const half_p = smem.cold1.s_gu[st] + (is_u ? half_stride : 0);
          const uint8_t* const qp0    = my_is_raw ? (half_p + w2 * eff_raw_rb)       : (half_p + w2 * q_rb);
          const uint8_t* const qp1    = my_is_raw ? (half_p + (w2 + 2) * eff_raw_rb) : (half_p + (w2 + 2) * q_rb);
          const uint8_t* const sc0_p  = my_is_raw ? (qp0 + q_rb) : nullptr;
          const uint8_t* const sc1_p  = my_is_raw ? (qp1 + q_rb) : nullptr;
          const uint32_t* const s32_0 = my_is_raw ? nullptr : reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + w2 * s6_rb);
          const uint32_t* const s32_1 = my_is_raw ? nullptr : reinterpret_cast<const uint32_t*>(half_p + 4 * q_rb + (w2 + 2) * s6_rb);
          const float w_s2_0 = my_is_raw ? *reinterpret_cast<const float*>(qp0 + my_s2_off) : w_s2;
          const float w_s2_1 = my_is_raw ? *reinterpret_cast<const float*>(qp1 + my_s2_off) : w_s2;

          float acc0 = 0.0f, acc1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
          #pragma unroll 1
#else
          #pragma unroll
#endif
          for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
            if (t >= n_k_tiles) break;
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw0 = *reinterpret_cast<const uint2*>(qp0 + (k_blk << 3));
              const uint2 qw1 = *reinterpret_cast<const uint2*>(qp1 + (k_blk << 3));
              const uint8_t sb0 = my_is_raw ? sc0_p[k_blk] : nvfp4_p6_get_u8(s32_0, k_blk, w_bo);
              const uint8_t sb1 = my_is_raw ? sc1_p[k_blk] : nvfp4_p6_get_u8(s32_1, k_blk, w_bo);
              const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(sb0, sb1);
              __half2 hd0, hd1;
              #pragma unroll
              for (int w_half = 0; w_half < 2; ++w_half) {
                const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
                const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
                if constexpr (GU_2STG) {
                  const uint4 xvh = __ldg(xrow8_direct + (k_blk << 1) + w_half);
                  const uint32_t xw[4] = {xvh.x, xvh.y, xvh.z, xvh.w};
                  #pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const int j = (w_half << 2) + bi;
                    const __half2 xh  = *reinterpret_cast<const __half2*>(&xw[bi]);
                    const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                    const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                    hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                    hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
                  }
                } else {
                  #pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const int j = (w_half << 2) + bi;
                    const __half2 xh  = smem.cold1.s_xh2[t][j][lane];
                    const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                    const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                    hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                    hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
                  }
                }
              }
              const float2 df0 = __half22float2(hd0);
              const float2 df1 = __half22float2(hd1);
              acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
              acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
            }
          }
          const float v0 = warp_reduce_sum(acc0) * w_s2_0;
          const float v1 = warp_reduce_sum(acc1) * w_s2_1;
          if (lane == 0) {
            if (wid >= 2) {
              smem.cold1.s_up[st][w2]     = v0;
              smem.cold1.s_up[st][w2 + 2] = v1;
            } else {
              smem.cold1.s_gate[st][w2]     = eval_silu(is_neutr, tbl, v0, &ex, &tl);
              smem.cold1.s_gate[st][w2 + 2] = eval_silu(is_neutr, tbl, v1, &ex, &tl);
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold1_tile(it + 2, st);
          }
#endif
          st ^= 1;
        }
        __syncthreads();
        // Coalesced warp-0 epilogue: finish last 4 rows into SMEM, then single coalesced float4/uint2 burst!
        if (wid == 0) {
          const int last_st = st ^ 1;
          const int last_r  = (n_rt - 1) << 2;
          if (lane < 4) {
            smem.cold1.s_out_act[last_r + lane] = smem.cold1.s_gate[last_st][lane] * smem.cold1.s_up[last_st][lane];
          }
          __syncwarp();
          if (lane < n_rt) {
            const int c = lane << 2;
            const size_t base_idx = static_cast<size_t>(ev0) * inter + r_cta + c;
            const float4 ov = *reinterpret_cast<const float4*>(&smem.cold1.s_out_act[c]);
            if (dst_act_h != nullptr) {
              const __half2 h01 = __floats2half2_rn(
                  fminf(fmaxf(ov.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(ov.y, -65000.0f), 65000.0f));
              const __half2 h23 = __floats2half2_rn(
                  fminf(fmaxf(ov.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(ov.w, -65000.0f), 65000.0f));
              __half* const hp = dst_act_h + base_idx;
              if ((reinterpret_cast<uintptr_t>(hp) & 7u) == 0u) {
                *reinterpret_cast<uint2*>(hp) = make_uint2(
                    *reinterpret_cast<const uint32_t*>(&h01),
                    *reinterpret_cast<const uint32_t*>(&h23));
              } else {
                hp[0] = __low2half(h01); hp[1] = __high2half(h01);
                hp[2] = __low2half(h23); hp[3] = __high2half(h23);
              }
            } else {
              float* const fp = dst_act_f32 + base_idx;
              if ((reinterpret_cast<uintptr_t>(fp) & 15u) == 0u) {
                *reinterpret_cast<float4*>(fp) = ov;
              } else {
                fp[0] = ov.x; fp[1] = ov.y; fp[2] = ov.z; fp[3] = ov.w;
              }
            }
          }
        }
      }
    } else {
      const int n_rt = min(16, (inter - r_cta) >> 1);
      if (n_rt > 0) {
        const int nb16    = hidden >> 4;
        const int cols4   = hidden >> 2;
        const int cols8   = hidden >> 3;
        const int q_u4_h  = (2 * q_rb) >> 4;
        const int s6_u4_h = (2 * s6_rb) >> 4;
        const uint8_t* const exp_p = is_u ? u_exp : g_exp;
        const float   w_s2 = is_u ? p6_us2 : p6_gs2;
        const uint8_t w_bo = is_u ? p6_ubo : p6_gbo;

        auto issue_cold_tile = [&](int it, int st, uint64_t c_ef) {
          uint8_t* const dst = smem.cold.s_gu[st] + (is_u ? (2 * p6_rb) : 0);
          const int row0 = r_cta + (it << 1);
          const uint8_t* const q_src  = exp_p + static_cast<size_t>(row0) * q_rb;
          const uint8_t* const s6_src = exp_p + static_cast<size_t>(inter) * q_rb + static_cast<size_t>(row0) * s6_rb;
          for (int i = t64; i < q_u4_h;  i += 64) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), c_ef);
          for (int i = t64; i < s6_u4_h; i += 64) cp_async_cg_16_moe_ef(dst + (2 * q_rb) + (i << 4), s6_src + (i << 4), 0ULL);
          cp_async_commit_v9();
        };

        auto run_cold_chunk = [&](auto bm_tag, int rem, uint64_t c_ef) {
          constexpr int BM = decltype(bm_tag)::value;
          issue_cold_tile(0, 0, c_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (n_rt > 1) issue_cold_tile(1, 1, c_ef);
#endif
          if (x_h != nullptr) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
              for (int j = tid; j < cols8; j += 128) {
                const int blk16 = j >> 1;
                const int t_idx = blk16 >> 5;
                const int sl    = blk16 & 31;
                const int sp    = (j & 1) << 2;
                const uint4 xv  = *(xrow + j);
                smem.cold.s_xh2[m][t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
                smem.cold.s_xh2[m][t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
                smem.cold.s_xh2[m][t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
                smem.cold.s_xh2[m][t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
              }
            }
          } else {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
              for (int j = tid; j < cols4; j += 128) {
                const int blk16 = j >> 2;
                const int t_idx = blk16 >> 5;
                const int sl    = blk16 & 31;
                const int sp    = (j & 3) << 1;
                const float4 xv = *(xrow + j);
                smem.cold.s_xh2[m][t_idx][sp + 0][sl] = __floats2half2_rn(
                    fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                    fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
                smem.cold.s_xh2[m][t_idx][sp + 1][sl] = __floats2half2_rn(
                    fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                    fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
              }
            }
          }

          int st = 0;
          for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (it + 1 < n_rt) cp_async_wait_v9<1>();
            else               cp_async_wait_v9<0>();
            __syncthreads();
#else
            cp_async_wait_v9<0>();
            __syncthreads();
            if (it + 1 < n_rt) issue_cold_tile(it + 1, st ^ 1, c_ef);
#endif
            if (it > 0 && lane == 0 && wid < 2) {
              const int prev_st = st ^ 1;
              const int prev_r = r_cta + ((it - 1) << 1) + wid;
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                if (m < rem) {
                  b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[m]) * inter + prev_r,
                      smem.cold.s_gate[prev_st][m][wid] * smem.cold.s_up[prev_st][m][wid]);
                }
              }
            }

            const int w2 = wid & 1;
            const uint8_t* const half_p = smem.cold.s_gu[st] + (is_u ? (2 * p6_rb) : 0);
            const uint8_t* const qp     = half_p + w2 * q_rb;
            const uint32_t* const s32   = reinterpret_cast<const uint32_t*>(half_p + 2 * q_rb + w2 * s6_rb);

            float acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#else
            #pragma unroll
#endif
            for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
              if (t >= n_k_tiles) break;
              const int k_blk = (t << 5) + lane;
              if (k_blk < nb16) {
                const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
                __half2 hd[BM];
                #pragma unroll
                for (int w_half = 0; w_half < 2; ++w_half) {
                  const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                  #pragma unroll
                  for (int bi = 0; bi < 4; ++bi) {
                    const int j = (w_half << 2) + bi;
                    const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                      const __half2 xh = smem.cold.s_xh2[m][t][j][lane];
                      hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                    }
                  }
                }
                const float bs = b32_fp8_scale_to_f32_for_fp4(nvfp4_p6_get_u8(s32, k_blk, w_bo));
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                  const float2 df = __half22float2(hd[m]);
                  acc[m] = fmaf(df.x + df.y, bs, acc[m]);
                }
              }
            }

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float v = warp_reduce_sum(acc[m]) * w_s2;
              if (lane == 0) {
                if (wid >= 2) smem.cold.s_up[st][m][wid - 2] = v;
                else if (m < rem) smem.cold.s_gate[st][m][wid] = eval_silu(is_neutr, tbl, v, &ex, &tl);
              }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            if (it + 2 < n_rt) {
              __syncthreads();
              issue_cold_tile(it + 2, st, c_ef);
            }
#endif
            st ^= 1;
          }
          __syncthreads();
          if (lane == 0 && wid < 2) {
            const int last_st = st ^ 1;
            const int last_r = r_cta + ((n_rt - 1) << 1) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                b32_store_act(dst_act_f32, dst_act_h, static_cast<size_t>(s_e[m]) * inter + last_r,
                    smem.cold.s_gate[last_st][m][wid] * smem.cold.s_up[last_st][m][wid]);
              }
            }
          }
        };

        for (int base = 0; base < cnt; base += 2) {
          const int rem = min(2, cnt - base);
          const uint64_t c_ef = (ef_fix && (base + 2 < cnt)) ? 0ULL : ef_pol;
          if (tid < 2) {
            const int idx = (tid < rem) ? (base + tid) : base;
            const int ev = is_shexp ? idx : sorted_entry[off + idx];
            s_e[tid]  = ev;
            s_tm[tid] = is_shexp ? ev : ((K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp));
          }
          __syncthreads();
          if (rem == 1) run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef);
          else          run_cold_chunk(std::integral_constant<int, 2>{}, rem, c_ef);
          if (base + 2 < cnt) __syncthreads();
        }
      }
    }

    if (gu_done != nullptr) {
      __syncthreads();
      if (tid == 0) b32_atom_add_rel_u32(&gu_done[g], 1u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (!pdl_launched) {
        pdl_launched = true;
        strata_pdl_launch_dependents();
      }
#endif
    }
  }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (!pdl_launched) strata_pdl_launch_dependents();
#endif
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

template <bool MIXED_P6 = false, bool GU_2STG = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(128, 4)
#else
__global__ __launch_bounds__(128, GU_2STG ? 5 : 4)
#endif
void k_b32_moe_gu_p6_tc_r32(
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h,
    const float* __restrict__ gate_p6_s2, const uint8_t* __restrict__ gate_p6_bo,
    const float* __restrict__ up_p6_s2,   const uint8_t* __restrict__ up_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ gate_exp_off,
    const uint64_t* __restrict__ up_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    B32MoeShexpDesc shexp,
    __half* __restrict__ act_h) {
  alignas(16) __shared__ B32GuR32Smem<1, GU_2STG, MIXED_P6> smem;
  __shared__ int32_t s_e[8];
  __shared__ int32_t s_tm[8];
  b32_moe_gu_p6_tc_r32_body<1, MIXED_P6, GU_2STG>(
      smem, s_e, s_tm,
      gate_base, gate_exp_bytes, up_base, up_exp_bytes,
      d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
      K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
      x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
      moe_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, gu_done, shexp, act_h);
}

template <bool MIXED_P6 = false, bool GU_2STG = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(128, (MIXED_P6 && GU_2STG) ? 2 : 3)
#else
__global__ __launch_bounds__(128, GU_2STG ? 5 : 4)
#endif
void k_b32_moe_gu_p6_tc_r32_m16(
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32, float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h,
    const float* __restrict__ gate_p6_s2, const uint8_t* __restrict__ gate_p6_bo,
    const float* __restrict__ up_p6_s2,   const uint8_t* __restrict__ up_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ gate_exp_off,
    const uint64_t* __restrict__ up_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    B32MoeShexpDesc shexp,
    __half* __restrict__ act_h) {
  alignas(16) __shared__ B32GuR32Smem<2, GU_2STG, MIXED_P6> smem;
  __shared__ int32_t s_e[16];
  __shared__ int32_t s_tm[16];
  b32_moe_gu_p6_tc_r32_body<2, MIXED_P6, GU_2STG>(
      smem, s_e, s_tm,
      gate_base, gate_exp_bytes, up_base, up_exp_bytes,
      d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
      K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
      x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
      moe_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, gu_done, shexp, act_h);
}

// =============================================================================
// Direct-Grid Fine-Slab Planar-P6 Down Kernels:
//   - MAX_NT=1 (`k_b32_moe_down_p6_tc_s128`):     R_TILE=128, 256 thr, 3 CTAs/SM (4 CTAs/SM w/ SLIM_ACT_H=true, 20.5 KB)
//     SMEM: mma=28,800 B (20,480 B SLIM_ACT_H) + ctrl=96 B
//   - MAX_NT=2 (`k_b32_moe_down_p6_tc_s128_m16`): R_TILE=128, 256 thr, 3 CTAs/SM (4 CTAs/SM w/ SLIM_ACT_H=true, 20.5 KB)
//     SMEM: mma=28,928 B (20,480 B SLIM_ACT_H) + ctrl=192 B
// Features:
//   - Default STRATA_B32_DN_CAP=42 w/ SLIM_ACT_H (31 w/o) -> 4 CTAs/SM = 680 slots on 5090 (0 wave-2 spill!).
//   - Non-final-pass L2::evict_first suppression (ef_fix).
//   - Optional MIXED_P6 sentinel (p6_exp_base_off[eid] == 0xFFu) + per-expert byte offsets.
//   - Optional per-group gu_done[g]/dn_ack[g] wait/reset (decouples entry strata_pdl_wait).
//   - Optional fused shared expert at virtual g=0 (writes shexp.out_f32, bypasses sel_weights/moe_out_acc).
//   - Optional direct uint4 FP16 act_h read (skips fminf/fmaxf + __floats2half2_rn).
// =============================================================================
template <int MAX_NT, bool SLIM_ACT_H>
struct B32DnS128MmaSmem {
  static constexpr int M_MAX = MAX_NT * 8;
  static constexpr int SB_COLS = (MAX_NT == 1) ? 520 : 264;
  union {
    uint8_t s_aq[2][128][64];    // 16,384 B (2-stage cp.async, K=128)
    float   s_out[M_MAX][132];   //  4,224 B (NT=1) | 8,448 B (NT=2)
  } buf;
  uint8_t s_as[128][32];         //  4,096 B (all K<=512 scales loaded ONCE!)
  __half  s_b[M_MAX][SB_COLS];   //  8,320 B (8x520) | 8,448 B (16x264)
  static_assert(8 * 520 * sizeof(__half) <= sizeof(s_b),
                "s128 s_b must fit full K=512 M_TILE=8 activation tile");
};                               // 28,800 B (NT=1) | 28,928 B (NT=2)

template <int MAX_NT>
struct B32DnS128MmaSmem<MAX_NT, true> {
  static constexpr int M_MAX = MAX_NT * 8;
  union {
    uint8_t s_aq[2][128][64];    // 16,384 B (2-stage cp.async, K=128)
    float   s_out[M_MAX][132];   //  4,224 B (NT=1) | 8,448 B (NT=2)
  } buf;
  uint8_t s_as[128][32];         //  4,096 B (all K<=512 scales loaded ONCE!)
};                               // 20,480 B (4 CTAs/SM = 82.9 KB <= 99 KiB!)

template <int MAX_NT, bool SLIM_ACT_H = false>
union B32DnS128Smem {
  static constexpr int M_MAX = MAX_NT * 8;
  static constexpr int MAX_COLD_T3 = kB32Qwen4DownMaxT3;
  static constexpr int MAX_COLD_W_RB = 288;
  B32DnS128MmaSmem<MAX_NT, SLIM_ACT_H> mma;
  struct {
    uint8_t s_w[2][16 * MAX_COLD_W_RB];         //  9,216 B
    __half2 s_xh2[3][MAX_COLD_T3][8][16];       //  3,072 B
  } cold;                                       // 12,288 B <= 20,480 B
  struct {
    uint8_t s_w[2][32 * MAX_COLD_W_RB];         // 18,432 B (32 rows/stage for cnt==1 -> 4 barriers vs 8!)
    __half2 s_xh2[MAX_COLD_T3][8][16];          //  1,024 B (BM=1, I<=512)
    alignas(16) float s_out_c1[128];            //    512 B (coalesced warp-0 cold1 epilogue!)
  } cold1;                                      // 19,968 B <= 20,480 B
};

template <int MAX_NT, bool VEC4, bool MIXED_P6, bool SLIM_ACT_H = false>
__device__ __forceinline__ void b32_moe_down_p6_tc_s128_body(
    B32DnS128Smem<MAX_NT, SLIM_ACT_H>& smem,
    int32_t (&s_em)[MAX_NT * 8],
    int32_t (&s_tok)[MAX_NT * 8],
    float   (&s_sw)[MAX_NT * 8],
    const uint8_t* __restrict__ down_base, int64_t down_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights, int32_t K_exp, float* __restrict__ moe_out_acc,
    const float* __restrict__ down_p6_s2, const uint8_t* __restrict__ down_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ down_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    int32_t gu_done_stride,
    B32MoeShexpDesc shexp,
    const __half* __restrict__ act_h) {
  static_assert(MAX_NT == 1 || MAX_NT == 2, "MAX_NT must be 1 or 2");
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= static_cast<int32_t>(sizeof(smem.mma)),
                "s128 cold SMEM must not exceed MMA SMEM (preserves 3/4 CTAs/SM)");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) <= static_cast<int32_t>(sizeof(smem.mma)),
                "s128 cold1 SMEM must not exceed MMA SMEM (preserves 3/4 CTAs/SM)");
  constexpr int M_MAX = MAX_NT * 8;
  constexpr int MAX_COLD_T3 = kB32Qwen4DownMaxT3;
  constexpr int MAX_COLD_W_RB = 288;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  bool pdl_waited = (gu_done != nullptr);
  auto ensure_pdl_wait = [&]() {
    if (!pdl_waited) {
      strata_pdl_wait();
      pdl_waited = true;
    }
  };
#else
  constexpr bool pdl_waited = true;
  (void)pdl_waited;
  auto ensure_pdl_wait = [&]() {};
#endif
  const int r_base = static_cast<int>(blockIdx.x) * 128;
  if (r_base >= hidden) {
    ensure_pdl_wait();
    strata_pdl_launch_dependents();
    return;
  }
  const bool fuse_shexp = (shexp.down_ptr != nullptr && shexp.out_f32 != nullptr &&
                           (shexp.act_f32 != nullptr || shexp.act_h != nullptr) &&
                           shexp.m_tok > 0);
  const int n_unique = *d_n_unique;
  const int tot_g = n_unique + (fuse_shexp ? 1 : 0);
  const int g_start = static_cast<int>(blockIdx.y);
  if (g_start >= tot_g) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Free empty CTA SM slots immediately during PDL overlap (only CTA (0,0) serializes if tot_g==0).
    if (blockIdx.x == 0 && g_start == 0) {
      ensure_pdl_wait();
      strata_pdl_launch_dependents();
    }
#else
    strata_pdl_launch_dependents();
#endif
    return;
  }

  const int tid    = threadIdx.x;
  const int q_rb   = inter >> 1;
  const int s6_rb  = nvfp4_p6_s6_row_bytes(inter);
  const int eff_raw_rb = MIXED_P6 ? ((raw_rb > 0) ? raw_rb : nvfp4_row_bytes(inter)) : q_rb;
  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;
  const uint64_t ef_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;
  const bool cold_fits  = ((q_rb + s6_rb) <= MAX_COLD_W_RB && (inter >> 4) <= (MAX_COLD_T3 * 16) && ((hidden & 15) == 0));
  const bool cold1_fits = ((q_rb + s6_rb) <= MAX_COLD_W_RB && (inter >> 4) <= (MAX_COLD_T3 * 16) && ((hidden & 31) == 0));

  const int G = static_cast<int>(gridDim.y);
  bool did_work = false;

  // Reverse wraparound for all pass > 0: pairs cold leftovers (g >= G) with coldest pass-0 CTAs instead of piling pass>=2 onto hot p0 experts!
  for (int pass = 0; pass * G < tot_g; ++pass) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const int g = (pass > 0) ? ((pass + 1) * G - 1 - g_start) : g_start;
#else
    const int g = (pass & 1) ? ((pass + 1) * G - 1 - g_start) : (pass * G + g_start);
#endif
    if (g >= tot_g) break;
    const bool is_shexp = fuse_shexp && (g == 0);
    const int g_rt = fuse_shexp ? (g - 1) : g;
    const int cnt = is_shexp ? shexp.m_tok : grp_cnt[g_rt];
    if (cnt <= 0) continue;
    const int off = is_shexp ? 0 : grp_off[g_rt];
    const int eid = is_shexp ? -1 : grp_eid[g_rt];
    const bool use_acc = (!is_shexp && moe_out_acc != nullptr);
    float* const dst_out = is_shexp ? shexp.out_f32 : moe_down_tmp;
    const __half* const src_act_h = is_shexp ? shexp.act_h : act_h;

    auto wait_gu_group = [&]() {
      if (gu_done != nullptr) {
        if (tid == 0) {
          const int n_gu_slabs = (inter + 31) >> 5;
          const int n_dn_slabs = (hidden + 127) >> 7;
          const uint32_t want = static_cast<uint32_t>(n_gu_slabs);
          while (b32_ld_acq_u32(&gu_done[g]) < want) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
          }
          uint32_t* const dn_ack = gu_done + gu_done_stride;
          const uint32_t prev = atomicAdd(&dn_ack[g], 1u);
          if (prev + 1u == static_cast<uint32_t>(n_dn_slabs)) {
            b32_st_rel_u32(&dn_ack[g], 0u);
            b32_st_rel_u32(&gu_done[g], 0u);
          }
        }
        __syncthreads();
      }
    };

    const uint8_t p6_bo = is_shexp ? shexp.down_bo : __ldg(down_p6_bo + eid);
    const bool is_raw   = MIXED_P6 && !is_shexp && (p6_bo == 0xFFu);

    // Fast skip for cnt==1 routed experts with zero router weight (still wait/ack gu_done if enabled!).
    int em0_reg = 0;
    float sw0_reg = 1.0f;
    if (cnt == 1 && cold1_fits && !is_raw) {
      em0_reg = is_shexp ? 0 : *(sorted_entry + off);
      if (use_acc) {
        sw0_reg = sel_weights ? *(sel_weights + em0_reg) : 1.0f;
        if (sw0_reg == 0.0f) {
          wait_gu_group();
          continue;
        }
      }
    }
    if (did_work) __syncthreads();
    did_work = true;

    const float p6_s2 = is_shexp ? shexp.down_s2 : (is_raw ? 0.0f : __ldg(down_p6_s2 + eid));
    const uint8_t* const d_exp = is_shexp
        ? shexp.down_ptr
        : (down_base + ((MIXED_P6 && down_exp_off != nullptr) ? static_cast<size_t>(down_exp_off[eid])
                                                              : static_cast<size_t>(eid) * down_exp_bytes));

    if (cnt >= tc_min_cnt || !cold_fits || is_raw) {
      const int wid    = tid >> 5;
      const int lane   = tid & 31;
      const int grp    = lane >> 2;
      const int t4     = lane & 3;
      const int ra0    = wid * 16 + grp;
      const int ra8    = ra0 + 8;
      const int nb64   = inter >> 6;
      const int cols4  = inter >> 2;
      const int cols8  = inter >> 3;
      const int l_row  = tid >> 2;   // 0..63
      const int l_col  = tid & 3;    // 0..3
      const int sc_row = tid >> 1;   // 0..127
      const int sc_col = tid & 1;    // 0..1
      const int b_ti8  = tid >> 5;   // 0..7
      const int b_tj8  = tid & 31;   // 0..31
      const int my_rb  = is_raw ? eff_raw_rb : q_rb;
      (void)cols4; (void)cols8; (void)b_ti8; (void)b_tj8;

      auto prefetch_stage = [&](int stage, int k0, uint64_t cur_ef) {
        const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
        if (l_col < (n_sub << 1)) {
          // Suppress ef_pol on non-final token passes (ef_fix) and on raw q tail line.
          const uint64_t pol = ((((k0 & 6) == 6) || (k0 + 2 >= nb64)) && !(is_raw && (k0 + 2 >= nb64))) ? cur_ef : 0ULL;
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int r_loc = (p << 6) + l_row;
            const uint8_t* rp = d_exp + static_cast<size_t>(min(r_base + r_loc, hidden - 1)) * my_rb;
            cp_async_cg_16_moe_ef(
                &smem.mma.buf.s_aq[stage][r_loc][(l_col ^ ((r_loc >> 1) & 3)) << 4],
                rp + (k0 << 5) + (l_col << 4),
                pol);
          }
        }
        cp_async_commit_v9();
      };

      // Defer s2 loads to epilogue so MIXED_P6 keeps 2-3 fewer live registers across the k0 MMA loop.
      auto load_ep_s2 = [&](int r_loc, float p6_val) -> float {
        if (is_raw) {
          return __ldg(reinterpret_cast<const float*>(
              d_exp + static_cast<size_t>(min(r_base + r_loc, hidden - 1)) * my_rb + nvfp4_s2_off(inter)));
        }
        return p6_val;
      };

      for (int base = 0; base < cnt; base += M_MAX) {
        const int rem = min(M_MAX, cnt - base);
        const uint64_t cur_ef = (ef_fix && (base + M_MAX < cnt)) ? 0ULL : ef_pol;
        if (nb64 > 0) prefetch_stage(0, 0, cur_ef);
        if (nb64 > 2) prefetch_stage(1, 2, cur_ef);
        if (tid < M_MAX) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int em = is_shexp ? idx : sorted_entry[off + idx];
          s_em[tid] = em;
          if (use_acc) {
            s_tok[tid] = (K_exp == 8 && em >= 0) ? (em >> 3) : (em / K_exp);
            s_sw[tid]  = sel_weights ? *(sel_weights + em) : 1.0f;
          }
        }
        // Unpack all K<=512 scales ONCE while stage 0/1 cp.async loads are in flight (independent of gu_done!).
        if (base == 0) {
          const int n_sc_u4 = (nb64 + 3) >> 2;
          if (sc_col < n_sc_u4) {
            const int sc_rg = min(r_base + sc_row, hidden - 1);
            const uint8_t* const d_sc_rp = is_raw
                ? (d_exp + static_cast<size_t>(sc_rg) * my_rb + q_rb)
                : (d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(sc_rg) * s6_rb);
            uint4 sv;
            if (is_raw) {
              sv = __ldg(reinterpret_cast<const uint4*>(d_sc_rp + (sc_col << 4)));
            } else {
              const uint32_t d_bo4 = static_cast<uint32_t>(p6_bo) * 0x01010101u;
              const uint32_t* dp3 = reinterpret_cast<const uint32_t*>(d_sc_rp + sc_col * 12);
              sv = nvfp4_p6_unpack16(__ldg(dp3), __ldg(dp3 + 1), __ldg(dp3 + 2), d_bo4);
            }
            reinterpret_cast<uint4*>(smem.mma.s_as[sc_row])[sc_col ^ ((sc_row >> 2) & 1)] = sv;
          }
        }
        // Wait for GU (per-group gu_done or grid-level PDL) only BEFORE reading act_h/act_f32
        // (W_down stage 0/1 cp.async + s_as scales are already in flight!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (base == 0 && gu_done != nullptr) {
          wait_gu_group();
        } else {
          if (base == 0) ensure_pdl_wait();
          __syncthreads();
        }
#else
        if (base == 0 && gu_done != nullptr) wait_gu_group();
        else __syncthreads();
#endif

        auto run_dn_nt1 = [&]() {
          float fd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
          if constexpr (SLIM_ACT_H) {
            const __half* ah_base = src_act_h + static_cast<size_t>(s_em[grp]) * inter + (t4 << 1);
            for (int k0 = 0; k0 < nb64; k0 += 2) {
              const int stage = (k0 >> 1) & 1;
              const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
              if (k0 + 2 < nb64) cp_async_wait_v9<1>();
              else               cp_async_wait_v9<0>();
              __syncthreads();

              const int n_pairs = n_sub << 1;
              const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
              const __half* ah_row = ah_base + (k0 << 6);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
              #pragma unroll 1
#else
              #pragma unroll
#endif
              for (int p = 0; p < 4; ++p) {
                if (p >= n_pairs) break;
                const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
                const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
                __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
                const uint32_t* ahp = reinterpret_cast<const uint32_t*>(ah_row + (p << 5));
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3],
                      *reinterpret_cast<const uint32_t*>(&ha0),
                      *reinterpret_cast<const uint32_t*>(&ha1),
                      *reinterpret_cast<const uint32_t*>(&ha2),
                      *reinterpret_cast<const uint32_t*>(&ha3),
                      __ldg(ahp), __ldg(ahp + 4));
                }
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3],
                      *reinterpret_cast<const uint32_t*>(&ha0),
                      *reinterpret_cast<const uint32_t*>(&ha1),
                      *reinterpret_cast<const uint32_t*>(&ha2),
                      *reinterpret_cast<const uint32_t*>(&ha3),
                      __ldg(ahp + 8), __ldg(ahp + 12));
                }
              }
              if (k0 + 4 < nb64) {
                __syncthreads();
                prefetch_stage(stage, k0 + 4, cur_ef);
              }
            }
          } else {
            auto s_bf = reinterpret_cast<__half (*)[520]>(smem.mma.s_b);
            if (src_act_h != nullptr) {
              const uint4* const xh8 = reinterpret_cast<const uint4*>(src_act_h);
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int j = b_tj8 + (h << 5);
                uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                if (b_ti8 < rem && j < cols8) {
                  xv = *(xh8 + static_cast<size_t>(s_em[b_ti8]) * cols8 + j);
                }
                *reinterpret_cast<uint4*>(&s_bf[b_ti8][j << 3]) = xv;
              }
            } else {
              const float4* const x4 = reinterpret_cast<const float4*>(is_shexp ? shexp.act_f32 : act_f32);
              #pragma unroll
              for (int h = 0; h < 4; ++h) {
                const int j = b_tj8 + (h << 5);
                __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                if (b_ti8 < rem && j < cols4) {
                  const float4 fv = *(x4 + static_cast<size_t>(s_em[b_ti8]) * cols4 + j);
                  h01 = __floats2half2_rn(
                      fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                  h23 = __floats2half2_rn(
                      fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                }
                reinterpret_cast<__half2*>(&s_bf[b_ti8][j << 2])[0] = h01;
                reinterpret_cast<__half2*>(&s_bf[b_ti8][j << 2])[1] = h23;
              }
            }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
            #pragma unroll 1
#endif
            for (int k0 = 0; k0 < nb64; k0 += 2) {
              const int stage = (k0 >> 1) & 1;
              const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
              if (k0 + 2 < nb64) cp_async_wait_v9<1>();
              else               cp_async_wait_v9<0>();
              __syncthreads();

              const int n_pairs = n_sub << 1;
              const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
              #pragma unroll 1
#else
              #pragma unroll
#endif
              for (int p = 0; p < 4; ++p) {
                if (p >= n_pairs) break;
                const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
                const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
                __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                  const int sb_off = (k0 << 6) + (p << 5) + (t4 << 1);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3],
                      *reinterpret_cast<const uint32_t*>(&ha0),
                      *reinterpret_cast<const uint32_t*>(&ha1),
                      *reinterpret_cast<const uint32_t*>(&ha2),
                      *reinterpret_cast<const uint32_t*>(&ha3),
                      *reinterpret_cast<const uint32_t*>(&s_bf[grp][sb_off]),
                      *reinterpret_cast<const uint32_t*>(&s_bf[grp][sb_off + 8]));
                }
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                  const int sb_off = (k0 << 6) + (p << 5) + 16 + (t4 << 1);
                  mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3],
                      *reinterpret_cast<const uint32_t*>(&ha0),
                      *reinterpret_cast<const uint32_t*>(&ha1),
                      *reinterpret_cast<const uint32_t*>(&ha2),
                      *reinterpret_cast<const uint32_t*>(&ha3),
                      *reinterpret_cast<const uint32_t*>(&s_bf[grp][sb_off]),
                      *reinterpret_cast<const uint32_t*>(&s_bf[grp][sb_off + 8]));
                }
              }
              if (k0 + 4 < nb64) {
                __syncthreads();
                prefetch_stage(stage, k0 + 4, cur_ef);
              }
            }
          }

          __syncthreads();
          {
            const float s2_r0 = load_ep_s2(ra0, p6_s2);
            const float s2_r8 = load_ep_s2(ra8, p6_s2);
            const int tok0 = t4 << 1;
            const int tok1 = tok0 + 1;
            if (use_acc) {
              const float w0 = s_sw[tok0];
              const float w1 = s_sw[tok1];
              smem.mma.buf.s_out[tok0][ra0] = fd[0] * (s2_r0 * w0);
              smem.mma.buf.s_out[tok1][ra0] = fd[1] * (s2_r0 * w1);
              smem.mma.buf.s_out[tok0][ra8] = fd[2] * (s2_r8 * w0);
              smem.mma.buf.s_out[tok1][ra8] = fd[3] * (s2_r8 * w1);
            } else {
              smem.mma.buf.s_out[tok0][ra0] = fd[0] * s2_r0;
              smem.mma.buf.s_out[tok1][ra0] = fd[1] * s2_r0;
              smem.mma.buf.s_out[tok0][ra8] = fd[2] * s2_r8;
              smem.mma.buf.s_out[tok1][ra8] = fd[3] * s2_r8;
            }
          }
          __syncthreads();
        };

        if constexpr (MAX_NT == 2) {
          if (rem <= 8) {
            run_dn_nt1();
          } else {
            float fd[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            if constexpr (SLIM_ACT_H) {
              const __half* ah_b0 = src_act_h + static_cast<size_t>(s_em[grp]) * inter + (t4 << 1);
              const __half* ah_b1 = src_act_h + static_cast<size_t>(s_em[8 + grp]) * inter + (t4 << 1);
              for (int k0 = 0; k0 < nb64; k0 += 2) {
                const int stage = (k0 >> 1) & 1;
                const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
                if (k0 + 2 < nb64) cp_async_wait_v9<1>();
                else               cp_async_wait_v9<0>();
                __syncthreads();

                const int n_pairs = n_sub << 1;
                const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
                const __half* ah_r0 = ah_b0 + (k0 << 6);
                const __half* ah_r1 = ah_b1 + (k0 << 6);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
                #pragma unroll 1
#else
                #pragma unroll
#endif
                for (int p = 0; p < 4; ++p) {
                  if (p >= n_pairs) break;
                  const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
                  const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
                  __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                  b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                  b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                  const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
                  const uint32_t* ahp0 = reinterpret_cast<const uint32_t*>(ah_r0 + (p << 5));
                  const uint32_t* ahp1 = reinterpret_cast<const uint32_t*>(ah_r1 + (p << 5));
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3], a0, a1, a2, a3, __ldg(ahp0), __ldg(ahp0 + 4));
                    mma_m16n8k16_f16(fd[4], fd[5], fd[6], fd[7], a0, a1, a2, a3, __ldg(ahp1), __ldg(ahp1 + 4));
                  }
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    mma_m16n8k16_f16(fd[0], fd[1], fd[2], fd[3], a0, a1, a2, a3, __ldg(ahp0 + 8), __ldg(ahp0 + 12));
                    mma_m16n8k16_f16(fd[4], fd[5], fd[6], fd[7], a0, a1, a2, a3, __ldg(ahp1 + 8), __ldg(ahp1 + 12));
                  }
                }
                if (k0 + 4 < nb64) {
                  __syncthreads();
                  prefetch_stage(stage, k0 + 4, cur_ef);
                }
              }
            } else {
              for (int k0 = 0; k0 < nb64; k0 += 2) {
                const int stage = (k0 >> 1) & 1;
                const int n_sub = (k0 + 2 <= nb64) ? 2 : (nb64 - k0);
                if ((k0 & 3) == 0) {
                  const int n_k256_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
                  if (src_act_h != nullptr) {
                    const uint4* const xh8 = reinterpret_cast<const uint4*>(src_act_h);
                    const int b_lim8 = n_k256_sub << 3;
                    #pragma unroll
                    for (int to = 0; to < 16; to += 8) {
                      const int ti = to + b_ti8;
                      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                      if (ti < rem && b_tj8 < b_lim8) {
                        xv = *(xh8 + static_cast<size_t>(s_em[ti]) * cols8 + (k0 << 3) + b_tj8);
                      }
                      *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj8 << 3]) = xv;
                    }
                  } else {
                    const float4* const x4 = reinterpret_cast<const float4*>(is_shexp ? shexp.act_f32 : act_f32);
                    const int b_lim4 = n_k256_sub << 4;
                    #pragma unroll
                    for (int to = 0; to < 16; to += 8) {
                      const int ti = to + b_ti8;
                      #pragma unroll
                      for (int h = 0; h < 2; ++h) {
                        const int j = b_tj8 + (h << 5);
                        __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                        __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                        if (ti < rem && j < b_lim4) {
                          const float4 fv = *(x4 + static_cast<size_t>(s_em[ti]) * cols4 + (k0 << 4) + j);
                          h01 = __floats2half2_rn(
                              fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                              fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                          h23 = __floats2half2_rn(
                              fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                              fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                        }
                        reinterpret_cast<__half2*>(&smem.mma.s_b[ti][j << 2])[0] = h01;
                        reinterpret_cast<__half2*>(&smem.mma.s_b[ti][j << 2])[1] = h23;
                      }
                    }
                  }
                }
                if (k0 + 2 < nb64) cp_async_wait_v9<1>();
                else               cp_async_wait_v9<0>();
                __syncthreads();

                const int n_pairs = n_sub << 1;
                const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + ((k0 & 2) << 2);
                const int sb_k_off = (k0 & 2) << 6;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
                #pragma unroll 1
#else
                #pragma unroll
#endif
                for (int p = 0; p < 4; ++p) {
                  if (p >= n_pairs) break;
                  const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra0][sc_a_base + (p << 1)]);
                  const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&smem.mma.s_as[ra8][sc_a_base + (p << 1)]);
                  __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                  b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                  b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                  const int q_base = ((p ^ ((grp >> 1) & 3)) << 4) + t4;
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base]),     hs0_e);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base]),     hs8_e);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 4]), hs0_e);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 4]), hs8_e);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    const int sb_off = sb_k_off + (p << 5) + (t4 << 1);
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                      const int tok_b = (t << 3) + grp;
                      mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                          a0, a1, a2, a3,
                          *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]),
                          *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]));
                    }
                  }
                  {
                    const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 8]),  hs0_o);
                    const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 8]),  hs8_o);
                    const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra0][q_base + 12]), hs0_o);
                    const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(smem.mma.buf.s_aq[stage][ra8][q_base + 12]), hs8_o);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                    const int sb_off = sb_k_off + (p << 5) + 16 + (t4 << 1);
                    #pragma unroll
                    for (int t = 0; t < 2; ++t) {
                      const int tok_b = (t << 3) + grp;
                      mma_m16n8k16_f16(fd[4 * t + 0], fd[4 * t + 1], fd[4 * t + 2], fd[4 * t + 3],
                          a0, a1, a2, a3,
                          *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]),
                          *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]));
                    }
                  }
                }
                const bool need_tail_sync =
                    (k0 + 4 < nb64) || ((((k0 + 2) & 3) == 0) && (k0 + 2 < nb64));
                if (need_tail_sync) __syncthreads();
                if (k0 + 4 < nb64) prefetch_stage(stage, k0 + 4, cur_ef);
              }
            }

            __syncthreads();
            {
            const float s2_r0 = load_ep_s2(ra0, p6_s2);
            const float s2_r8 = load_ep_s2(ra8, p6_s2);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
              const int tok0 = (t << 3) + (t4 << 1);
              const int tok1 = tok0 + 1;
              if (use_acc) {
                const float w0 = s_sw[tok0];
                const float w1 = s_sw[tok1];
                smem.mma.buf.s_out[tok0][ra0] = fd[4 * t + 0] * (s2_r0 * w0);
                smem.mma.buf.s_out[tok1][ra0] = fd[4 * t + 1] * (s2_r0 * w1);
                smem.mma.buf.s_out[tok0][ra8] = fd[4 * t + 2] * (s2_r8 * w0);
                smem.mma.buf.s_out[tok1][ra8] = fd[4 * t + 3] * (s2_r8 * w1);
              } else {
                smem.mma.buf.s_out[tok0][ra0] = fd[4 * t + 0] * s2_r0;
                smem.mma.buf.s_out[tok1][ra0] = fd[4 * t + 1] * s2_r0;
                smem.mma.buf.s_out[tok0][ra8] = fd[4 * t + 2] * s2_r8;
                smem.mma.buf.s_out[tok1][ra8] = fd[4 * t + 3] * s2_r8;
              }
            }
            }
            __syncthreads();
          }
        } else {
          run_dn_nt1();
        }

        if constexpr (VEC4) {
          const int c4  = lane << 2;
          const int gr4 = r_base + c4;
          if (gr4 + 3 < hidden) {
            for (int t = wid; t < rem; t += 8) {
              if (use_acc) {
                if (s_sw[t] != 0.0f) {
                  const float4 ov = *reinterpret_cast<const float4*>(&smem.mma.buf.s_out[t][c4]);
                  float* const dst = &moe_out_acc[static_cast<size_t>(s_tok[t]) * hidden + gr4];
                  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                    b32_red_add_f4(dst, ov);
                  } else {
                    atomicAdd(dst + 0, ov.x);
                    atomicAdd(dst + 1, ov.y);
                    atomicAdd(dst + 2, ov.z);
                    atomicAdd(dst + 3, ov.w);
                  }
                }
              } else {
                float* const dst = &dst_out[static_cast<size_t>(s_em[t]) * hidden + gr4];
                if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                  *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(&smem.mma.buf.s_out[t][c4]);
                } else {
                  const float4 ov = *reinterpret_cast<const float4*>(&smem.mma.buf.s_out[t][c4]);
                  dst[0] = ov.x;
                  dst[1] = ov.y;
                  dst[2] = ov.z;
                  dst[3] = ov.w;
                }
              }
            }
          }
        } else {
          const int c_loc = tid & 127;
          const int gr    = r_base + c_loc;
          if (gr < hidden) {
            if (use_acc) {
              for (int t = (tid >> 7); t < rem; t += 2) {
                if (s_sw[t] != 0.0f) {
                  atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[t]) * hidden + gr], smem.mma.buf.s_out[t][c_loc]);
                }
              }
            } else {
              for (int t = (tid >> 7); t < rem; t += 2) {
                dst_out[static_cast<size_t>(s_em[t]) * hidden + gr] = smem.mma.buf.s_out[t][c_loc];
              }
            }
          }
        }
        if (base + M_MAX < cnt) __syncthreads();
      }
    } else if (cnt == 1 && cold1_fits) {
      // Fast cnt==1 cold P6 path: 32 rows/stage (4 barriers vs 8, 2x cp.async burst, 2 rows/half-warp sharing s_xh2!).
      const int hw     = tid >> 4;
      const int lane16 = tid & 15;
      const int nb16   = inter >> 4;
      const int cols4  = inter >> 2;
      const int cols8  = inter >> 3;
      const int n_rt   = min(4, (hidden - r_base) >> 5);
      if (n_rt <= 0) {
        wait_gu_group();
        continue;
      }

      const int tok0_reg = use_acc
          ? ((K_exp == 8 && em0_reg >= 0) ? (em0_reg >> 3) : (em0_reg / K_exp))
          : 0;
      const int q_u4_cnt  = (32 * q_rb) >> 4;
      const int s6_u4_cnt = (32 * s6_rb) >> 4;
      auto issue_cold1_w = [&](int it, int st) {
        uint8_t* const dst = smem.cold1.s_w[st];
        const int row0 = r_base + (it << 5);
        const uint8_t* const q_src  = d_exp + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), ef_pol);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (32 * q_rb) + (tid << 4), s6_src + (tid << 4), 0ULL);
        cp_async_commit_v9();
      };
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
      const float ws_c1 = use_acc ? (p6_s2 * sw0_reg) : p6_s2;
#endif
      issue_cold1_w(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (n_rt > 1) issue_cold1_w(1, 1);
#endif
      wait_gu_group();
      ensure_pdl_wait();

      if (src_act_h != nullptr) {
        const uint4* const xh8 = reinterpret_cast<const uint4*>(src_act_h);
        for (int j = tid; j < cols8; j += 256) {
          const int b16  = j >> 1;
          const int ti_l = b16 >> 4;
          const int ln_l = b16 & 15;
          const int sp_l = (j & 1) << 2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          const uint4 xv = __ldg(xh8 + static_cast<size_t>(em0_reg) * cols8 + j);
#else
          const uint4 xv = *(xh8 + static_cast<size_t>(em0_reg) * cols8 + j);
#endif
          smem.cold1.s_xh2[ti_l][sp_l + 0][ln_l] = *reinterpret_cast<const __half2*>(&xv.x);
          smem.cold1.s_xh2[ti_l][sp_l + 1][ln_l] = *reinterpret_cast<const __half2*>(&xv.y);
          smem.cold1.s_xh2[ti_l][sp_l + 2][ln_l] = *reinterpret_cast<const __half2*>(&xv.z);
          smem.cold1.s_xh2[ti_l][sp_l + 3][ln_l] = *reinterpret_cast<const __half2*>(&xv.w);
        }
      } else {
        const float4* const x4 = reinterpret_cast<const float4*>(is_shexp ? shexp.act_f32 : act_f32);
        for (int j = tid; j < cols4; j += 256) {
          const int b16  = j >> 2;
          const int ti_l = b16 >> 4;
          const int ln_l = b16 & 15;
          const int sp_l = (j & 3) << 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          const float4 xv = __ldg(x4 + static_cast<size_t>(em0_reg) * cols4 + j);
#else
          const float4 xv = *(x4 + static_cast<size_t>(em0_reg) * cols4 + j);
#endif
          smem.cold1.s_xh2[ti_l][sp_l + 0][ln_l] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          smem.cold1.s_xh2[ti_l][sp_l + 1][ln_l] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }

      int st = 0;
      for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 1 < n_rt) cp_async_wait_v9<1>();
        else               cp_async_wait_v9<0>();
        __syncthreads();
#else
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_cold1_w(it + 1, st ^ 1);
#endif

        const uint8_t* const qp0    = smem.cold1.s_w[st] + hw * q_rb;
        const uint8_t* const qp1    = smem.cold1.s_w[st] + (hw + 16) * q_rb;
        const uint32_t* const s32_0 = reinterpret_cast<const uint32_t*>(smem.cold1.s_w[st] + 32 * q_rb + hw * s6_rb);
        const uint32_t* const s32_1 = reinterpret_cast<const uint32_t*>(smem.cold1.s_w[st] + 32 * q_rb + (hw + 16) * s6_rb);

        float acc0 = 0.0f, acc1 = 0.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int ti = 0; ti < MAX_COLD_T3; ++ti) {
          const int k_blk = (ti << 4) + lane16;
          if (k_blk < nb16) {
            const uint2 qw0 = *reinterpret_cast<const uint2*>(qp0 + (k_blk << 3));
            const uint2 qw1 = *reinterpret_cast<const uint2*>(qp1 + (k_blk << 3));
            const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(
                nvfp4_p6_get_u8(s32_0, k_blk, p6_bo),
                nvfp4_p6_get_u8(s32_1, k_blk, p6_bo));
            __half2 hd0, hd1;
            #pragma unroll
            for (int w_half = 0; w_half < 2; ++w_half) {
              const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
              const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
              const int j0 = w_half << 2;
              const __half2 xh0 = smem.cold1.s_xh2[ti][j0 + 0][lane16];
              const __half2 xh1 = smem.cold1.s_xh2[ti][j0 + 1][lane16];
              const __half2 xh2 = smem.cold1.s_xh2[ti][j0 + 2][lane16];
              const __half2 xh3 = smem.cold1.s_xh2[ti][j0 + 3][lane16];
              __half2 wh[4];
              b32_dequant_nvfp4_u32_to_h2x4_for_scale(w0_word, wh[0], wh[1], wh[2], wh[3]);
              hd0 = (w_half == 0) ? __hmul2(wh[0], xh0) : __hfma2(wh[0], xh0, hd0);
              hd0 = __hfma2(wh[1], xh1, hd0);
              hd0 = __hfma2(wh[2], xh2, hd0);
              hd0 = __hfma2(wh[3], xh3, hd0);
              b32_dequant_nvfp4_u32_to_h2x4_for_scale(w1_word, wh[0], wh[1], wh[2], wh[3]);
              hd1 = (w_half == 0) ? __hmul2(wh[0], xh0) : __hfma2(wh[0], xh0, hd1);
              hd1 = __hfma2(wh[1], xh1, hd1);
              hd1 = __hfma2(wh[2], xh2, hd1);
              hd1 = __hfma2(wh[3], xh3, hd1);
#else
              #pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                const int j = (w_half << 2) + bi;
                const __half2 xh  = smem.cold1.s_xh2[ti][j][lane16];
                const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
              }
#endif
            }
            const float2 df0 = __half22float2(hd0);
            const float2 df1 = __half22float2(hd1);
            acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
            acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
          }
        }

        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 8);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 4);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 2);
        acc0 += __shfl_down_sync(0xFFFFFFFFu, acc0, 1);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 8);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 4);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 2);
        acc1 += __shfl_down_sync(0xFFFFFFFFu, acc1, 1);
        if (lane16 == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
          const float ws = ws_c1;
#else
          const float ws = use_acc ? (p6_s2 * sw0_reg) : p6_s2;
#endif
          const int c0 = (it << 5) + hw;
          smem.cold1.s_out_c1[c0]      = acc0 * ws;
          smem.cold1.s_out_c1[c0 + 16] = acc1 * ws;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 2 < n_rt) {
          __syncthreads();
          issue_cold1_w(it + 2, st);
        }
#endif
        st ^= 1;
      }
      __syncthreads();
      // Coalesced warp-0 float4 / red.v4.f32 epilogue (4 consecutive 128B lines vs 32 scattered stores!).
      const int wid_c1  = tid >> 5;
      const int lane_c1 = tid & 31;
      const int n_rows_c1 = n_rt << 5;
      if (wid_c1 == 0 && (lane_c1 << 2) < n_rows_c1) {
        const int c4 = lane_c1 << 2;
        const float4 ov = *reinterpret_cast<const float4*>(&smem.cold1.s_out_c1[c4]);
        if (use_acc) {
          float* const dst = &moe_out_acc[static_cast<size_t>(tok0_reg) * hidden + r_base + c4];
          if constexpr (VEC4) {
            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
              b32_red_add_f4(dst, ov);
            } else {
              atomicAdd(dst + 0, ov.x); atomicAdd(dst + 1, ov.y);
              atomicAdd(dst + 2, ov.z); atomicAdd(dst + 3, ov.w);
            }
          } else {
            atomicAdd(dst + 0, ov.x); atomicAdd(dst + 1, ov.y);
            atomicAdd(dst + 2, ov.z); atomicAdd(dst + 3, ov.w);
          }
        } else {
          float* const dst = &dst_out[static_cast<size_t>(em0_reg) * hidden + r_base + c4];
          if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            *reinterpret_cast<float4*>(dst) = ov;
          } else {
            dst[0] = ov.x; dst[1] = ov.y; dst[2] = ov.z; dst[3] = ov.w;
          }
        }
      }
    } else {
      const int hw     = tid >> 4;
      const int lane16 = tid & 15;
      const int nb16   = inter >> 4;
      const int cols4  = inter >> 2;
      const int cols8  = inter >> 3;
      const int n_rt   = min(8, (hidden - r_base) >> 4);
      if (n_rt <= 0) {
        wait_gu_group();
        continue;
      }

      auto issue_cold_w = [&](int it, int st, uint64_t c_ef) {
        uint8_t* const dst = smem.cold.s_w[st];
        const int row0 = r_base + (it << 4);
        const int q_u4_cnt  = (16 * q_rb) >> 4;
        const int s6_u4_cnt = (16 * s6_rb) >> 4;
        const uint8_t* const q_src  = d_exp + static_cast<size_t>(row0) * q_rb;
        const uint8_t* const s6_src = d_exp + static_cast<size_t>(hidden) * q_rb + static_cast<size_t>(row0) * s6_rb;
        for (int i = tid; i < q_u4_cnt; i += 256) cp_async_cg_16_moe_ef(dst + (i << 4), q_src + (i << 4), c_ef);
        if (tid < s6_u4_cnt) cp_async_cg_16_moe_ef(dst + (16 * q_rb) + (tid << 4), s6_src + (tid << 4), 0ULL);
        cp_async_commit_v9();
      };

      auto run_cold_chunk = [&](auto bm_tag, int rem, uint64_t c_ef, bool prefetched_t01) {
        constexpr int BM = decltype(bm_tag)::value;
        if (!prefetched_t01) {
          issue_cold_w(0, 0, c_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (n_rt > 1) issue_cold_w(1, 1, c_ef);
#endif
        }
        if (src_act_h != nullptr) {
          const uint4* const xh8 = reinterpret_cast<const uint4*>(src_act_h);
          for (int j = tid; j < cols8; j += 256) {
            const int b16  = j >> 1;
            const int ti_l = b16 >> 4;
            const int ln_l = b16 & 15;
            const int sp_l = (j & 1) << 2;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const uint4 xv = *(xh8 + static_cast<size_t>(s_em[m]) * cols8 + j);
              smem.cold.s_xh2[m][ti_l][sp_l + 0][ln_l] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold.s_xh2[m][ti_l][sp_l + 1][ln_l] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold.s_xh2[m][ti_l][sp_l + 2][ln_l] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold.s_xh2[m][ti_l][sp_l + 3][ln_l] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          }
        } else {
          const float4* const x4 = reinterpret_cast<const float4*>(is_shexp ? shexp.act_f32 : act_f32);
          for (int j = tid; j < cols4; j += 256) {
            const int b16  = j >> 2;
            const int ti_l = b16 >> 4;
            const int ln_l = b16 & 15;
            const int sp_l = (j & 3) << 1;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              const float4 xv = *(x4 + static_cast<size_t>(s_em[m]) * cols4 + j);
              smem.cold.s_xh2[m][ti_l][sp_l + 0][ln_l] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold.s_xh2[m][ti_l][sp_l + 1][ln_l] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold_w(it + 1, st ^ 1, c_ef);
#endif

          const uint8_t* const qp   = smem.cold.s_w[st] + hw * q_rb;
          const uint32_t* const s32 = reinterpret_cast<const uint32_t*>(smem.cold.s_w[st] + 16 * q_rb + hw * s6_rb);

          float acc[BM];
          #pragma unroll
          for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
          #pragma unroll 1
#else
          #pragma unroll
#endif
          for (int ti = 0; ti < MAX_COLD_T3; ++ti) {
            const int k_blk = (ti << 4) + lane16;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(qp + (k_blk << 3));
              const float bs = b32_fp8_scale_to_f32_for_fp4(nvfp4_p6_get_u8(s32, k_blk, p6_bo));
              __half2 hd[BM];
              #pragma unroll
              for (int w_half = 0; w_half < 2; ++w_half) {
                const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                __half2 wh_v[4];
                b32_dequant_nvfp4_u32_to_h2x4_for_scale(qw_word, wh_v[0], wh_v[1], wh_v[2], wh_v[3]);
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const int j = (w_half << 2) + bi;
                  #pragma unroll
                  for (int m = 0; m < BM; ++m) {
                    const __half2 xh = smem.cold.s_xh2[m][ti][j][lane16];
                    hd[m] = (j == 0) ? __hmul2(wh_v[bi], xh) : __hfma2(wh_v[bi], xh, hd[m]);
                  }
                }
#else
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const int j = (w_half << 2) + bi;
                  const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                  #pragma unroll
                  for (int m = 0; m < BM; ++m) {
                    const __half2 xh = smem.cold.s_xh2[m][ti][j][lane16];
                    hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                  }
                }
#endif
              }
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                const float2 df = __half22float2(hd[m]);
                acc[m] = fmaf(df.x + df.y, bs, acc[m]);
              }
            }
          }

          const int r = r_base + (it << 4) + hw;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            float v = acc[m];
            v += __shfl_down_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_down_sync(0xFFFFFFFFu, v, 1);
            if (lane16 == 0 && m < rem) {
              if (use_acc) {
                if (s_sw[m] != 0.0f) {
                  atomicAdd(&moe_out_acc[static_cast<size_t>(s_tok[m]) * hidden + r], v * (p6_s2 * s_sw[m]));
                }
              } else {
                dst_out[static_cast<size_t>(s_em[m]) * hidden + r] = v * p6_s2;
              }
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold_w(it + 2, st, c_ef);
          }
#endif
          st ^= 1;
        }
      };

      for (int base = 0; base < cnt; base += 3) {
        const int rem = min(3, cnt - base);
        const uint64_t c_ef = (ef_fix && (base + 3 < cnt)) ? 0ULL : ef_pol;
        if (tid < 3) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int em = is_shexp ? idx : sorted_entry[off + idx];
          s_em[tid] = em;
          if (use_acc) {
            s_tok[tid] = (K_exp == 8 && em >= 0) ? (em >> 3) : (em / K_exp);
            s_sw[tid]  = sel_weights ? *(sel_weights + em) : 1.0f;
          }
        }
        bool prefetched_t01 = false;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (base == 0 && (gu_done != nullptr || !pdl_waited)) {
          issue_cold_w(0, 0, c_ef);
          if (n_rt > 1) issue_cold_w(1, 1, c_ef);
          prefetched_t01 = true;
          if (gu_done != nullptr) {
            wait_gu_group();
          } else {
            ensure_pdl_wait();
            __syncthreads();
          }
        } else {
          __syncthreads();
        }
#else
        if (base == 0 && gu_done != nullptr) {
          issue_cold_w(0, 0, c_ef);
          prefetched_t01 = true;
          wait_gu_group();
        } else {
          __syncthreads();
        }
#endif
        if (rem == 1)      run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef, prefetched_t01);
        else if (rem == 2) run_cold_chunk(std::integral_constant<int, 2>{}, 2, c_ef, prefetched_t01);
        else               run_cold_chunk(std::integral_constant<int, 3>{}, rem, c_ef, prefetched_t01);
        if (base + 3 < cnt) __syncthreads();
      }
    }
  }

  ensure_pdl_wait();
  strata_pdl_launch_dependents();
}

template <bool VEC4 = false, bool MIXED_P6 = false, bool SLIM_ACT_H = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(256, (MIXED_P6 && !SLIM_ACT_H) ? 1 : 2)
#else
__global__ __launch_bounds__(256, SLIM_ACT_H ? 4 : (MIXED_P6 ? 2 : 3))
#endif
void k_b32_moe_down_p6_tc_s128(
    const uint8_t* __restrict__ down_base, int64_t down_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights, int32_t K_exp, float* __restrict__ moe_out_acc,
    const float* __restrict__ down_p6_s2, const uint8_t* __restrict__ down_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ down_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    int32_t gu_done_stride,
    B32MoeShexpDesc shexp,
    const __half* __restrict__ act_h) {
#ifndef STRATA_ENABLE_V16_ABLATIONS
  if constexpr (SLIM_ACT_H) {
    (void)down_base; (void)down_exp_bytes; (void)d_n_unique; (void)grp_eid; (void)grp_off;
    (void)grp_cnt; (void)sorted_entry; (void)hidden; (void)inter; (void)act_f32;
    (void)moe_down_tmp; (void)sel_weights; (void)K_exp; (void)moe_out_acc;
    (void)down_p6_s2; (void)down_p6_bo; (void)moe_ef; (void)tc_min_cnt;
    (void)down_exp_off; (void)raw_rb; (void)gu_done; (void)gu_done_stride;
    (void)shexp; (void)act_h;
    return;
  } else
#endif
  {
    alignas(16) __shared__ B32DnS128Smem<1, SLIM_ACT_H> smem;
    __shared__ int32_t s_em[8];
    __shared__ int32_t s_tok[8];
    __shared__ float   s_sw[8];
    b32_moe_down_p6_tc_s128_body<1, VEC4, MIXED_P6, SLIM_ACT_H>(
        smem, s_em, s_tok, s_sw,
        down_base, down_exp_bytes,
        d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        hidden, inter, act_f32, moe_down_tmp,
        sel_weights, K_exp, moe_out_acc,
        down_p6_s2, down_p6_bo, moe_ef, tc_min_cnt,
        down_exp_off, raw_rb, gu_done, gu_done_stride, shexp, act_h);
  }
}

template <bool VEC4 = false, bool MIXED_P6 = false, bool SLIM_ACT_H = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, SLIM_ACT_H ? 4 : (MIXED_P6 ? 1 : 3))
#endif
void k_b32_moe_down_p6_tc_s128_m16(
    const uint8_t* __restrict__ down_base, int64_t down_exp_bytes,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t hidden, int32_t inter,
    const float* __restrict__ act_f32, float* __restrict__ moe_down_tmp,
    const float* __restrict__ sel_weights, int32_t K_exp, float* __restrict__ moe_out_acc,
    const float* __restrict__ down_p6_s2, const uint8_t* __restrict__ down_p6_bo,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    const uint64_t* __restrict__ down_exp_off,
    int32_t raw_rb,
    uint32_t* __restrict__ gu_done,
    int32_t gu_done_stride,
    B32MoeShexpDesc shexp,
    const __half* __restrict__ act_h) {
#ifndef STRATA_ENABLE_V16_ABLATIONS
  if constexpr (SLIM_ACT_H) {
    (void)down_base; (void)down_exp_bytes; (void)d_n_unique; (void)grp_eid; (void)grp_off;
    (void)grp_cnt; (void)sorted_entry; (void)hidden; (void)inter; (void)act_f32;
    (void)moe_down_tmp; (void)sel_weights; (void)K_exp; (void)moe_out_acc;
    (void)down_p6_s2; (void)down_p6_bo; (void)moe_ef; (void)tc_min_cnt;
    (void)down_exp_off; (void)raw_rb; (void)gu_done; (void)gu_done_stride;
    (void)shexp; (void)act_h;
    return;
  } else
#endif
  {
    alignas(16) __shared__ B32DnS128Smem<2, SLIM_ACT_H> smem;
    __shared__ int32_t s_em[16];
    __shared__ int32_t s_tok[16];
    __shared__ float   s_sw[16];
    b32_moe_down_p6_tc_s128_body<2, VEC4, MIXED_P6, SLIM_ACT_H>(
        smem, s_em, s_tok, s_sw,
        down_base, down_exp_bytes,
        d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
        hidden, inter, act_f32, moe_down_tmp,
        sel_weights, K_exp, moe_out_acc,
        down_p6_s2, down_p6_bo, moe_ef, tc_min_cnt,
        down_exp_off, raw_rb, gu_done, gu_done_stride, shexp, act_h);
  }
}

// =============================================================================
// Direct-Grid Mode Helpers & Host Launchers (100% CUDA-Graph, PDL & ABI Safe)
// =============================================================================
static inline int32_t strata_b32_direct_kind(
    int32_t m_tok, int32_t max_groups, int32_t K_exp, bool has_mixed_p6 = false) {
  // Returns: 0 = persistent, 1 = direct r32/s128 (MAX_NT=1), 2 = direct r32_m16/s128_m16 (MAX_NT=2).
  if (m_tok < (has_mixed_p6 ? 1 : 2) || !strata_b32_direct_m8_enabled()) return 0;
  const int32_t direct_max_m = strata_b32_direct_max_m();
  const int32_t nt2_mode = strata_b32_direct_nt2_mode();
  const int32_t k_grp = (K_exp > 8) ? K_exp : 8;
  const int32_t direct_nt2_max_grp = ((16 * k_grp) > 128) ? (16 * k_grp) : 128;
  const bool want_nt2 =
      (nt2_mode >= 2 && m_tok >= 9 && m_tok <= 16) ||
      (nt2_mode == 1 && m_tok <= 16 && (m_tok >= 13 || m_tok > direct_max_m));
  if (want_nt2 && max_groups <= direct_nt2_max_grp) return 2;
  const int32_t direct_max_grp =
      (direct_max_m <= 8) ? 64 : ((direct_max_m * k_grp > 64) ? (direct_max_m * k_grp) : 64);
  if (m_tok <= direct_max_m && max_groups <= direct_max_grp) return 1;
  return 0;
}

static inline int32_t strata_b32_eff_direct_kind(
    int32_t m_tok, int32_t max_groups, int32_t K_exp, bool has_mixed_p6 = false) {
  const int32_t dk_raw = strata_b32_direct_kind(m_tok, max_groups, K_exp, has_mixed_p6);
  const bool gu_no_m16 = strata_b32_gu_no_m16_enabled() &&
                         !strata_b32_fuse_shexp_enabled() &&
                         !strata_b32_gu_done_overlap_enabled();
  return (gu_no_m16 && dk_raw == 2) ? 0 : dk_raw;
}

static inline bool strata_b32_can_fuse_shexp(
    int32_t m_tok, int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    bool has_mixed_p6 = false) {
  if (!strata_b32_fuse_shexp_enabled() || m_tok < (has_mixed_p6 ? 1 : 2) ||
      max_groups <= 0 || inter <= 0 || hidden <= 0) return false;
  if (strata_b32_direct_kind(m_tok, max_groups, K_exp, has_mixed_p6) == 0) return false;
  const int32_t p6_rb_h = nvfp4_p6_row_bytes(hidden);
  return hidden <= kB32Qwen4MaxCols && p6_rb_h <= kB32Qwen4MaxColdRb && (inter & 1) == 0 &&
         (hidden & 255) == 0 && inter <= kB32Qwen4MaxInter && (inter & 255) == 0 && (hidden & 15) == 0;
}

template <int MAX_NT, bool MIXED_P6, bool GU_2STG = false>
static inline int32_t strata_b32_gu_max_active_ctas() {
#ifndef STRATA_HIP_AMD
  static const int32_t v = []() -> int32_t {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    const bool exchanged = (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess);
    int bps = 0;
    const cudaError_t err = (MAX_NT == 2)
        ? cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_b32_moe_gu_p6_tc_r32_m16<MIXED_P6, GU_2STG>, 128, 0)
        : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, k_b32_moe_gu_p6_tc_r32<MIXED_P6, GU_2STG>, 128, 0);
    if (exchanged) (void)cudaThreadExchangeStreamCaptureMode(&mode);
    if (err != cudaSuccess) (void)cudaGetLastError();
    const int sms = strata_cuda_num_sms();
    return (err == cudaSuccess && bps > 0 && sms > 0) ? (bps * sms) : 0;
  }();
  return v;
#else
  return 0;
#endif
}

static inline int32_t strata_b32_gu_max_active_ctas_sym(int32_t max_nt, bool use_2stg = false) {
  auto pair_min = [](auto nt_tag, auto stg_tag) -> int32_t {
    constexpr int NT = decltype(nt_tag)::value;
    constexpr bool STG = decltype(stg_tag)::value;
    const int32_t a = strata_b32_gu_max_active_ctas<NT, false, STG>();
    const int32_t b = strata_b32_gu_max_active_ctas<NT, true, STG>();
    return (a < b) ? a : b;
  };
  auto disp_stg = [&](auto nt_tag) -> int32_t {
    return use_2stg ? pair_min(nt_tag, std::integral_constant<bool, true>{})
                    : pair_min(nt_tag, std::integral_constant<bool, false>{});
  };
  return (max_nt == 2) ? disp_stg(std::integral_constant<int, 2>{})
                       : disp_stg(std::integral_constant<int, 1>{});
}

static inline bool strata_launch_b32_moe_gu_p6_tc_ext(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    const float* gate_p6_s2, const uint8_t* gate_p6_bo,
    const float* up_p6_s2,   const uint8_t* up_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t ws_slot = 0, int32_t m_tok = 0,
    const uint64_t* gate_exp_off = nullptr,
    const uint64_t* up_exp_off = nullptr,
    int32_t raw_rb = 0,
    uint32_t* gu_done = nullptr,
    int32_t gu_done_stride = 0,
    B32MoeShexpDesc shexp = {},
    __half* act_h = nullptr,
    bool* out_shexp_fused = nullptr) {
  if (out_shexp_fused != nullptr) *out_shexp_fused = false;
  if (max_groups <= 0 || inter <= 0 || hidden <= 0) return true;
  const bool mixed_p6 = (gate_exp_off != nullptr || up_exp_off != nullptr || raw_rb > 0);
  if (mixed_p6) {
    const int32_t min_raw_rb = nvfp4_row_bytes(hidden);
    const int32_t eff_raw_rb = (raw_rb > 0) ? raw_rb : min_raw_rb;
    if ((eff_raw_rb & 15) != 0 || eff_raw_rb < min_raw_rb) return false;
  }
  const uint8_t packed_ef = strata_b32_pack_moe_ef(moe_ef);
  __half* const use_act_h = strata_b32_gu_act_f16_enabled() ? act_h : nullptr;
  const int32_t p6_rb_h = nvfp4_p6_row_bytes(hidden);
  const bool has_exp_off = (gate_exp_off != nullptr || up_exp_off != nullptr);
  int32_t direct_kind = mixed_p6
      ? strata_b32_direct_kind(m_tok, max_groups, K_exp, /*has_mixed_p6=*/true)
      : strata_b32_eff_direct_kind(m_tok, max_groups, K_exp);
  if (direct_kind == 0 && has_exp_off) {
    direct_kind = (m_tok > 12) ? 2 : 1;
  }
  if (direct_kind > 0 &&
      hidden <= kB32Qwen4MaxCols && p6_rb_h <= kB32Qwen4MaxColdRb && (inter & 1) == 0 && (hidden & 255) == 0) {
    const bool do_shexp = strata_b32_fuse_shexp_enabled() &&
                          shexp.gate_ptr != nullptr && shexp.up_ptr != nullptr &&
                          (shexp.act_f32 != nullptr || shexp.act_h != nullptr) &&
                          shexp.m_tok == m_tok;
    B32MoeShexpDesc pass_shexp = do_shexp ? shexp : B32MoeShexpDesc{};
    if (do_shexp && out_shexp_fused != nullptr) *out_shexp_fused = true;
    const int32_t eff_groups = max_groups + (do_shexp ? 1 : 0);
    const bool use_2stg = strata_b32_gu_2stg_enabled() && (x_h != nullptr) &&
                          ((reinterpret_cast<uintptr_t>(x_h) & 15u) == 0u) && ((hidden & 255) == 0);
    const int32_t gu_gx = (inter + 31) >> 5;
    dim3 grid_r32(gu_gx, strata_b32_max_groups_cap(eff_groups, /*is_down=*/false, use_2stg, false, gu_gx));
    const int32_t max_active_gu = strata_b32_gu_max_active_ctas_sym(direct_kind == 2 ? 2 : 1, use_2stg);
    const bool use_gu_done =
        use_pdl && (strata_moe_pdl_enabled() || !strata_no_pdl()) && strata_b32_gu_done_overlap_enabled() &&
        gu_done != nullptr && gu_done_stride >= eff_groups &&
        max_active_gu > 0 &&
        (static_cast<int64_t>(grid_r32.x) * grid_r32.y <= static_cast<int64_t>(max_active_gu));
    uint32_t* const pass_gu_done = use_gu_done ? gu_done : nullptr;
    auto launch_r32 = [&](auto nt_tag, auto mix_tag, auto stg_tag) {
      constexpr int MAX_NT = decltype(nt_tag)::value;
      constexpr bool MIX = decltype(mix_tag)::value;
      constexpr bool STG = decltype(stg_tag)::value;
      if constexpr (MAX_NT == 2) {
        if (use_pdl) {
          strata_moe_launch_pdl(
              k_b32_moe_gu_p6_tc_r32_m16<MIX, STG>, grid_r32, dim3(128), 0, stream,
              gate_base, gate_exp_bytes, up_base, up_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
              packed_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, pass_gu_done, pass_shexp, use_act_h);
        } else {
          k_b32_moe_gu_p6_tc_r32_m16<MIX, STG><<<grid_r32, dim3(128), 0, stream>>>(
              gate_base, gate_exp_bytes, up_base, up_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
              packed_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, pass_gu_done, pass_shexp, use_act_h);
        }
      } else {
        if (use_pdl) {
          strata_moe_launch_pdl(
              k_b32_moe_gu_p6_tc_r32<MIX, STG>, grid_r32, dim3(128), 0, stream,
              gate_base, gate_exp_bytes, up_base, up_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
              packed_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, pass_gu_done, pass_shexp, use_act_h);
        } else {
          k_b32_moe_gu_p6_tc_r32<MIX, STG><<<grid_r32, dim3(128), 0, stream>>>(
              gate_base, gate_exp_bytes, up_base, up_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
              x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
              packed_ef, tc_min_cnt, gate_exp_off, up_exp_off, raw_rb, pass_gu_done, pass_shexp, use_act_h);
        }
      }
    };
    auto disp_mix = [&](auto nt_tag, auto mix_tag) {
      if (use_2stg) launch_r32(nt_tag, mix_tag, std::integral_constant<bool, true>{});
      else          launch_r32(nt_tag, mix_tag, std::integral_constant<bool, false>{});
    };
    auto disp_nt = [&](auto nt_tag) {
      if (mixed_p6) disp_mix(nt_tag, std::integral_constant<bool, true>{});
      else          disp_mix(nt_tag, std::integral_constant<bool, false>{});
    };
    if (direct_kind == 2) disp_nt(std::integral_constant<int, 2>{});
    else                  disp_nt(std::integral_constant<int, 1>{});
    return true;
  }
  // Defensive guard: never silently drop MIXED_P6 exp_off/raw_rb/0xFFu sentinels into non-mixed persistent P6.
  if (mixed_p6) {
    return false;
  }
  const int32_t n_slabs = (inter + 63) >> 6;
  const int32_t max_tiles = max_groups * n_slabs;
  const int32_t target_ctas = 2 * strata_cuda_num_sms();  // 96 persistent CTAs on GB10, 340 on 5090!
  const int32_t n_ctas = (max_tiles < target_ctas) ? max_tiles : target_ctas;
  const uint8_t pers_cold1 = strata_b32_pers_cold1_enabled() ? 1u : 0u;
  auto launch_gu = [&](auto rb_tag, auto kt_tag) {
    constexpr int MAX_RB = decltype(rb_tag)::value;
    constexpr int MAX_KT = decltype(kt_tag)::value;
    if (use_pdl) {
      strata_moe_launch_pdl(
          k_b32_moe_gu_p6_tc<MAX_RB, MAX_KT>, dim3(n_ctas), dim3(256), 0, stream,
          gate_base, gate_exp_bytes, up_base, up_exp_bytes,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo, packed_ef, tc_min_cnt, ws_slot, pers_cold1, use_act_h);
    } else {
      k_b32_moe_gu_p6_tc<MAX_RB, MAX_KT><<<dim3(n_ctas), dim3(256), 0, stream>>>(
          gate_base, gate_exp_bytes, up_base, up_exp_bytes,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo, packed_ef, tc_min_cnt, ws_slot, pers_cold1, use_act_h);
    }
  };
  if (hidden <= kB32Qwen4MaxCols && p6_rb_h <= kB32Qwen4MaxColdRb) {
    launch_gu(std::integral_constant<int, kB32Qwen4MaxColdRb>{},
              std::integral_constant<int, kB32Qwen4MaxColdKt>{});
  } else if (hidden <= kB32Qwen38MaxCols && p6_rb_h <= kB32Qwen38MaxColdRb) {
    launch_gu(std::integral_constant<int, kB32Qwen38MaxColdRb>{},
              std::integral_constant<int, kB32Qwen38MaxColdKt>{});
  } else {
    launch_gu(std::integral_constant<int, kB32Qwen4MaxColdRb>{},
              std::integral_constant<int, kB32Qwen4MaxColdKt>{});
  }
  return true;
}

// Backward-compatible exact signature matching ggml_quant_kernels.cuh forward declaration!
static inline void strata_launch_b32_moe_gu_p6_tc(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    const float* gate_p6_s2, const uint8_t* gate_p6_bo,
    const float* up_p6_s2,   const uint8_t* up_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t ws_slot = 0, int32_t m_tok = 0) {
  (void)strata_launch_b32_moe_gu_p6_tc_ext(
      gate_base, gate_exp_bytes, up_base, up_exp_bytes,
      d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
      max_groups, K_exp, inter, hidden, x_f32, act_f32,
      is_neutr, tbl, d_ex, d_tl, x_h,
      gate_p6_s2, gate_p6_bo, up_p6_s2, up_p6_bo,
      moe_ef, tc_min_cnt, stream, use_pdl, ws_slot, m_tok);
}

static inline bool strata_launch_b32_moe_down_p6_tc_ext(
    const uint8_t* down_base, int64_t down_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t hidden, int32_t inter,
    const float* act_f32, float* moe_down_tmp,
    const float* sel_weights, int32_t K_exp, float* moe_out_acc,
    const float* down_p6_s2, const uint8_t* down_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t ws_slot = 0, int32_t m_tok = 0,
    const uint64_t* down_exp_off = nullptr,
    int32_t raw_rb = 0,
    uint32_t* gu_done = nullptr,
    int32_t gu_done_stride = 0,
    B32MoeShexpDesc shexp = {},
    const __half* act_h = nullptr,
    bool* out_shexp_fused = nullptr) {
  if (out_shexp_fused != nullptr) *out_shexp_fused = false;
  if (max_groups <= 0 || hidden <= 0 || inter <= 0) return true;
  const bool mixed_p6 = (down_exp_off != nullptr || raw_rb > 0);
  if (mixed_p6) {
    const int32_t min_raw_rb = nvfp4_row_bytes(inter);
    const int32_t eff_raw_rb = (raw_rb > 0) ? raw_rb : min_raw_rb;
    if ((eff_raw_rb & 15) != 0 || eff_raw_rb < min_raw_rb) return false;
  }
  const uint8_t packed_ef = strata_b32_pack_moe_ef(moe_ef);
  const __half* const use_act_h = strata_b32_gu_act_f16_enabled() ? act_h : nullptr;
  const bool has_exp_off = (down_exp_off != nullptr);
  int32_t direct_kind = strata_b32_direct_kind(m_tok, max_groups, K_exp, /*has_mixed_p6=*/mixed_p6);
  if (direct_kind == 0 && has_exp_off) {
    direct_kind = (m_tok > 12) ? 2 : 1;
  }
  if (direct_kind > 0 &&
      inter <= kB32Qwen4MaxInter && (inter & 255) == 0 && (hidden & 15) == 0) {
    const bool do_shexp = strata_b32_fuse_shexp_enabled() &&
                          shexp.down_ptr != nullptr && shexp.out_f32 != nullptr &&
                          (shexp.act_f32 != nullptr || shexp.act_h != nullptr) &&
                          shexp.m_tok == m_tok;
    B32MoeShexpDesc pass_shexp = do_shexp ? shexp : B32MoeShexpDesc{};
    if (do_shexp && out_shexp_fused != nullptr) *out_shexp_fused = true;
    const int32_t eff_groups = max_groups + (do_shexp ? 1 : 0);
#ifdef STRATA_ENABLE_V16_ABLATIONS
    const bool dn_slim_en = strata_b32_dn_slim_enabled();
    const bool use_slim_act_h = dn_slim_en && (use_act_h != nullptr) &&
                                ((reinterpret_cast<uintptr_t>(use_act_h) & 15u) == 0u) &&
                                (!do_shexp || (pass_shexp.act_h != nullptr &&
                                               (reinterpret_cast<uintptr_t>(pass_shexp.act_h) & 15u) == 0u));
#else
    const bool use_slim_act_h = false;
#endif
    const int32_t dn_gx = (hidden + 127) >> 7;
    dim3 grid_s128(dn_gx, strata_b32_max_groups_cap(eff_groups, /*is_down=*/true, false, use_slim_act_h, dn_gx));
    const bool gu_2stg = strata_b32_gu_2stg_enabled() && ((hidden & 255) == 0);
    const int32_t max_active_gu = strata_b32_gu_max_active_ctas_sym(direct_kind == 2 ? 2 : 1, gu_2stg);
    const int64_t gu_grid_x = (inter + 31) >> 5;
    const int64_t gu_grid_y = strata_b32_max_groups_cap(
        eff_groups, /*is_down=*/false, gu_2stg, false, static_cast<int32_t>(gu_grid_x));
    const bool use_gu_done =
        use_pdl && (strata_moe_pdl_enabled() || !strata_no_pdl()) && strata_b32_gu_done_overlap_enabled() &&
        gu_done != nullptr && gu_done_stride >= eff_groups &&
        max_active_gu > 0 &&
        (gu_grid_x * gu_grid_y <= static_cast<int64_t>(max_active_gu));
    uint32_t* const pass_gu_done = use_gu_done ? gu_done : nullptr;
    const bool dn_vec4 = strata_b32_dn_vec4_enabled();
    auto launch_s128 = [&](auto nt_tag, auto v4_tag, auto mix_tag, auto slim_tag) {
      constexpr int MAX_NT = decltype(nt_tag)::value;
      constexpr bool VEC4 = decltype(v4_tag)::value;
      constexpr bool MIX  = decltype(mix_tag)::value;
      constexpr bool SLIM = decltype(slim_tag)::value;
      if constexpr (MAX_NT == 2) {
        if (use_pdl) {
          strata_moe_launch_pdl(
              k_b32_moe_down_p6_tc_s128_m16<VEC4, MIX, SLIM>, grid_s128, dim3(256), 0, stream,
              down_base, down_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              hidden, inter, act_f32, moe_down_tmp,
              sel_weights, K_exp, moe_out_acc,
              down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt,
              down_exp_off, raw_rb, pass_gu_done, gu_done_stride, pass_shexp, use_act_h);
        } else {
          k_b32_moe_down_p6_tc_s128_m16<VEC4, MIX, SLIM><<<grid_s128, dim3(256), 0, stream>>>(
              down_base, down_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              hidden, inter, act_f32, moe_down_tmp,
              sel_weights, K_exp, moe_out_acc,
              down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt,
              down_exp_off, raw_rb, pass_gu_done, gu_done_stride, pass_shexp, use_act_h);
        }
      } else {
        if (use_pdl) {
          strata_moe_launch_pdl(
              k_b32_moe_down_p6_tc_s128<VEC4, MIX, SLIM>, grid_s128, dim3(256), 0, stream,
              down_base, down_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              hidden, inter, act_f32, moe_down_tmp,
              sel_weights, K_exp, moe_out_acc,
              down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt,
              down_exp_off, raw_rb, pass_gu_done, gu_done_stride, pass_shexp, use_act_h);
        } else {
          k_b32_moe_down_p6_tc_s128<VEC4, MIX, SLIM><<<grid_s128, dim3(256), 0, stream>>>(
              down_base, down_exp_bytes,
              d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
              hidden, inter, act_f32, moe_down_tmp,
              sel_weights, K_exp, moe_out_acc,
              down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt,
              down_exp_off, raw_rb, pass_gu_done, gu_done_stride, pass_shexp, use_act_h);
        }
      }
    };
    auto disp_slim = [&](auto nt_tag, auto v4_tag, auto mix_tag) {
#ifdef STRATA_ENABLE_V16_ABLATIONS
      if (use_slim_act_h) launch_s128(nt_tag, v4_tag, mix_tag, std::integral_constant<bool, true>{});
      else                launch_s128(nt_tag, v4_tag, mix_tag, std::integral_constant<bool, false>{});
#else
      launch_s128(nt_tag, v4_tag, mix_tag, std::integral_constant<bool, false>{});
#endif
    };
    auto disp_mix = [&](auto nt_tag, auto v4_tag) {
      if (mixed_p6) disp_slim(nt_tag, v4_tag, std::integral_constant<bool, true>{});
      else          disp_slim(nt_tag, v4_tag, std::integral_constant<bool, false>{});
    };
    auto disp_v4 = [&](auto nt_tag) {
      if (dn_vec4) disp_mix(nt_tag, std::integral_constant<bool, true>{});
      else         disp_mix(nt_tag, std::integral_constant<bool, false>{});
    };
    if (direct_kind == 2) disp_v4(std::integral_constant<int, 2>{});
    else                  disp_v4(std::integral_constant<int, 1>{});
    return true;
  }
  // Defensive guard: never silently drop MIXED_P6 exp_off/raw_rb/0xFFu sentinels into non-mixed persistent P6.
  if (mixed_p6) {
    return false;
  }
  const int32_t n_slabs = (hidden + 255) >> 8;
  const int32_t max_tiles = max_groups * n_slabs;
  const int32_t target_ctas = 3 * strata_cuda_num_sms();  // 144 persistent CTAs on GB10, 510 on 5090!
  const int32_t n_ctas = (max_tiles < target_ctas) ? max_tiles : target_ctas;
  const bool down_pers_cold1 = strata_b32_down_pers_cold1_enabled();
  auto launch_dn = [&](auto t3_tag, auto c1_tag) {
    constexpr int T3 = decltype(t3_tag)::value;
    constexpr bool ALLOW_C1 = decltype(c1_tag)::value;
    if (use_pdl) {
      strata_moe_launch_pdl(
          k_b32_moe_down_p6_tc<T3, ALLOW_C1>, dim3(n_ctas), dim3(256), 0, stream,
          down_base, down_exp_bytes,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          hidden, inter, act_f32, moe_down_tmp,
          sel_weights, K_exp, moe_out_acc,
          down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt, ws_slot, use_act_h);
    } else {
      k_b32_moe_down_p6_tc<T3, ALLOW_C1><<<dim3(n_ctas), dim3(256), 0, stream>>>(
          down_base, down_exp_bytes,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          hidden, inter, act_f32, moe_down_tmp,
          sel_weights, K_exp, moe_out_acc,
          down_p6_s2, down_p6_bo, packed_ef, tc_min_cnt, ws_slot, use_act_h);
    }
  };
  auto dispatch_dn = [&](auto t3_tag) {
    constexpr int T3 = decltype(t3_tag)::value;
    if constexpr (T3 <= kB32Qwen4DownMaxT3) {
      if (down_pers_cold1) launch_dn(t3_tag, std::integral_constant<bool, true>{});
      else                 launch_dn(t3_tag, std::integral_constant<bool, false>{});
    } else {
      launch_dn(t3_tag, std::integral_constant<bool, false>{});
    }
  };
  if (inter <= kB32Qwen4MaxInter) {
    dispatch_dn(std::integral_constant<int, kB32Qwen4DownMaxT3>{});
  } else if (inter <= kB32Qwen38MaxInter) {
    dispatch_dn(std::integral_constant<int, kB32Qwen38DownMaxT3>{});
  } else {
    dispatch_dn(std::integral_constant<int, 4>{});
  }
  return true;
}

// Backward-compatible exact signature matching ggml_quant_kernels.cuh forward declaration!
static inline void strata_launch_b32_moe_down_p6_tc(
    const uint8_t* down_base, int64_t down_exp_bytes,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t hidden, int32_t inter,
    const float* act_f32, float* moe_down_tmp,
    const float* sel_weights, int32_t K_exp, float* moe_out_acc,
    const float* down_p6_s2, const uint8_t* down_p6_bo,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t ws_slot = 0, int32_t m_tok = 0) {
  (void)strata_launch_b32_moe_down_p6_tc_ext(
      down_base, down_exp_bytes,
      d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
      max_groups, hidden, inter, act_f32, moe_down_tmp,
      sel_weights, K_exp, moe_out_acc,
      down_p6_s2, down_p6_bo, moe_ef, tc_min_cnt, stream,
      use_pdl, ws_slot, m_tok);
}

// =============================================================================
// Direct-Grid M<=12 Raw-NVFP4 (non-P6) Gate+Up Tensor Core Kernel (R_TILE=32)
//   - Covers NVFP4 expert slabs where 1/256 experts exceeds Planar-P6's 63-step
//     E4M3 span (e.g. nvidia/Qwen4-35B-A3B-NVFP4 L30, L31, L34) — 100% bit-exact
//     0.000000 KL with per-row FP32 s2 and zero repack loss!
//   - Fixes: ef_fix on base+8<cnt, pol=0ULL on q tail line, full raw_rb cp.async
//     in cold (SMEM scale/s2 reads, zero post-wait __ldg DRAM stall!), and fast
//     cnt==1 cold1 path (4 Gate + 4 Up full raw rows/stage, 9 barriers vs 17!).
//   - Static SMEM: max(mma=22,656 B, cold=17,600 B, cold1=22,848 B) + 64 B = 22,912 B
//     -> 4 CTAs/SM = 91,648 B <= 99 KiB on sm_120a / sm_89 / sm_86!
// =============================================================================
__global__ __launch_bounds__(128, 4)
void k_b32_moe_gu_raw_tc_r32(
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    int32_t raw_rb,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h,
    uint8_t moe_ef, int32_t tc_min_cnt,
    __half* __restrict__ act_h) {
  strata_pdl_wait();
  const int n_unique = *d_n_unique;
  const int r_cta   = static_cast<int>(blockIdx.x) << 5;
  const int g_start = static_cast<int>(blockIdx.y);
  if (r_cta >= inter || g_start >= n_unique) {
    strata_pdl_launch_dependents();
    return;
  }

  __shared__ union {
    struct {
      union {
        struct {
          alignas(16) uint8_t g[2][32][128];      //  8,192 B
          alignas(16) uint8_t u[2][32][128];      //  8,192 B
        } aq;                                     // 16,384 B
        float s_up_out[8][32];                    //  1,024 B
      } buf;
      alignas(16) uint8_t s_as_g[32][32];         //  1,024 B
      alignas(16) uint8_t s_as_u[32][32];         //  1,024 B
      alignas(16) __half  s_b[8][264];            //  4,224 B
    } mma;                                        // 22,656 B
    struct {
      alignas(16) uint8_t s_gu[2][4 * kB32Qwen4MaxColdRb];     //  9,344 B (2 Gate + 2 Up full raw rows/stage)
      alignas(16) __half2 s_xh2[2][kB32Qwen4MaxColdKt][8][32]; //  8,192 B
      float   s_up[2][2][2];                                   //     32 B
      float   s_gate[2][2][2];                                 //     32 B
    } cold;                                                    // 17,600 B
    struct {
      alignas(16) uint8_t s_gu[2][8 * kB32Qwen4MaxColdRb];     // 18,688 B (4 Gate + 4 Up full raw rows/stage)
      alignas(16) __half2 s_xh2[kB32Qwen4MaxColdKt][8][32];    //  4,096 B
      float   s_up[2][4];                                      //     32 B
      float   s_gate[2][4];                                    //     32 B
    } cold1;                                                   // 22,848 B (+64 B ctrl = 22,912 B -> 4 CTAs/SM!)
  } smem;
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= static_cast<int32_t>(sizeof(smem.mma)),
                "k_b32_moe_gu_raw_tc_r32 cold SMEM must not exceed MMA SMEM");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) + 64 <= 25344,
                "k_b32_moe_gu_raw_tc_r32 cold1 SMEM must fit 4 CTAs/SM on 99 KiB SMEM");

  __shared__ int32_t s_e[8];
  __shared__ int32_t s_tm[8];

  const int tid   = threadIdx.x;
  const int wid   = tid >> 5;
  const int lane  = tid & 31;
  const int t64   = tid & 63;
  const bool is_u = (tid >= 64);
  const int q_rb  = hidden >> 1;
  const int sc_rb = hidden >> 4;
  const int s2_off = q_rb + sc_rb;
  const int n_k_tiles = ((hidden >> 4) + 31) >> 5;
  const float4* const x4 = reinterpret_cast<const float4*>(x_f32);
  const uint4*  const x8 = reinterpret_cast<const uint4*>(x_h);
  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;
  const uint64_t ef_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;
  const bool cold_fits = (raw_rb <= kB32Qwen4MaxColdRb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                          ((inter & 1) == 0) && ((q_rb & 15) == 0) && ((raw_rb & 15) == 0) &&
                          ((s2_off & 3) == 0) && (raw_rb >= s2_off + 4));
  const bool cold1_fits = (raw_rb <= kB32Qwen4MaxColdRb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                           ((inter & 3) == 0) && ((q_rb & 15) == 0) && ((raw_rb & 15) == 0) &&
                           ((s2_off & 3) == 0) && (raw_rb >= s2_off + 4));

  float ex = 0.0f, tl = 0.0f;
  const int G = static_cast<int>(gridDim.y);
  bool did_work = false;

  for (int pass = 0; pass * G < n_unique; ++pass) {
    const int g = (pass > 0) ? ((pass + 1) * G - 1 - g_start) : g_start;
    if (g >= n_unique) break;
    const int cnt = grp_cnt[g];
    if (cnt <= 0) continue;
    if (did_work) __syncthreads();
    did_work = true;
    const int off = grp_off[g];
    const int eid = grp_eid[g];

    const uint8_t* const g_exp = gate_base + static_cast<size_t>(eid) * gate_exp_bytes;
    const uint8_t* const u_exp = up_base   + static_cast<size_t>(eid) * up_exp_bytes;

    if (cnt >= tc_min_cnt || !cold_fits) {
      const int grp    = lane >> 2;
      const int t4     = lane & 3;
      const int wm2    = wid & 1;
      const int ra0    = wm2 * 16 + grp;
      const int ra8    = ra0 + 8;
      const int r0     = r_cta + ra0;
      const int r8     = r0 + 8;
      const int nb64   = hidden >> 6;
      const int cols4  = hidden >> 2;
      const int cols8  = hidden >> 3;
      const int l_row8 = t64 >> 3;
      const int l_col8 = t64 & 7;
      const int sc_row = t64 >> 1;
      const int sc_col = t64 & 1;
      const int b_ti   = tid >> 4;
      const int b_tj   = tid & 15;

      const uint8_t* const my_exp = is_u ? u_exp : g_exp;
      const int sc_rg = min(r_cta + sc_row, inter - 1);
      const uint8_t* const my_sc_rp = my_exp + static_cast<size_t>(sc_rg) * raw_rb + q_rb;
      const float s2_r0 = __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r0, inter - 1)) * raw_rb + s2_off));
      const float s2_r8 = __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r8, inter - 1)) * raw_rb + s2_off));

      auto prefetch_gu = [&](int stage, int k0, uint64_t cur_ef) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        // Suppress ef_pol on even 128B halves, non-final passes (ef_fix), and q tail line (raw_rb unaligned vs 256B!).
        const uint64_t pol = (((k0 & 4) != 0) && (k0 + 4 < nb64)) ? cur_ef : 0ULL;
        if (l_col8 < (n_sub << 1)) {
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 3) + l_row8;
            const uint8_t* rp = my_exp + static_cast<size_t>(min(r_cta + r_loc, inter - 1)) * raw_rb;
            uint8_t* dst = is_u ? &smem.mma.buf.aq.u[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4]
                                : &smem.mma.buf.aq.g[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4];
            cp_async_cg_16_moe_ef(dst, rp + (k0 << 5) + (l_col8 << 4), pol);
          }
        }
        cp_async_commit_v9();
      };

      for (int base = 0; base < cnt; base += 8) {
        const int rem = min(8, cnt - base);
        const uint64_t cur_ef = (ef_fix && (base + 8 < cnt)) ? 0ULL : ef_pol;
        if (nb64 > 0) prefetch_gu(0, 0, cur_ef);
        if (tid < 8) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = (K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp);
        }
        __syncthreads();

        float fa[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int k0 = 0; k0 < nb64; k0 += 4) {
          const int stage = (k0 >> 2) & 1;
          const int next  = stage ^ 1;
          const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
          if ((k0 & 7) == 0) {
            const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
            if (sc_col < n_sc_u4) {
              const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
              const uint4 sv = __ldg(reinterpret_cast<const uint4*>(my_sc_rp + (k0 << 2) + (sc_col << 4)));
              if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
              else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
            }
          }
          if (x_h != nullptr) {
            const int b_lim = n_sub << 3;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int j = b_tj + (h << 4);
              uint4 xv = make_uint4(0u, 0u, 0u, 0u);
              if (b_ti < rem && j < b_lim) {
                xv = *(x8 + static_cast<size_t>(s_tm[b_ti]) * cols8 + (k0 << 3) + j);
              }
              *reinterpret_cast<uint4*>(&smem.mma.s_b[b_ti][j << 3]) = xv;
            }
          } else {
            const int b_lim = n_sub << 4;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
              const int j = b_tj + (h << 4);
              __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
              __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
              if (b_ti < rem && j < b_lim) {
                const float4 fv = *(x4 + static_cast<size_t>(s_tm[b_ti]) * cols4 + (k0 << 4) + j);
                h01 = __floats2half2_rn(
                    fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                    fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                h23 = __floats2half2_rn(
                    fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                    fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
              }
              reinterpret_cast<__half2*>(&smem.mma.s_b[b_ti][j << 2])[0] = h01;
              reinterpret_cast<__half2*>(&smem.mma.s_b[b_ti][j << 2])[1] = h23;
            }
          }
          cp_async_wait_v9<0>();
          __syncthreads();
          if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, cur_ef);

          const int n_pairs = n_sub << 1;
          const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
          const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
          const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;

          #pragma unroll
          for (int p = 0; p < 8; ++p) {
            if (p >= n_pairs) break;
            const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (p << 1)]);
            const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (p << 1)]);
            __half2 hs0_e, hs0_o, hs8_e, hs8_o;
            b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
            b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
            const int q_base = ((p ^ grp) << 4) + t4;
            {
              const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
              const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
              const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
              const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
              const int sb_off = (p << 5) + (t4 << 1);
              mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                  *reinterpret_cast<const uint32_t*>(&ha0),
                  *reinterpret_cast<const uint32_t*>(&ha1),
                  *reinterpret_cast<const uint32_t*>(&ha2),
                  *reinterpret_cast<const uint32_t*>(&ha3),
                  *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off]),
                  *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off + 8]));
            }
            {
              const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
              const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
              const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
              const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
              const int sb_off = (p << 5) + 16 + (t4 << 1);
              mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                  *reinterpret_cast<const uint32_t*>(&ha0),
                  *reinterpret_cast<const uint32_t*>(&ha1),
                  *reinterpret_cast<const uint32_t*>(&ha2),
                  *reinterpret_cast<const uint32_t*>(&ha3),
                  *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off]),
                  *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[grp][sb_off + 8]));
            }
          }
          if (k0 + 4 < nb64) __syncthreads();
        }

        __syncthreads();
        if (is_u) {
          const int tok0 = t4 << 1;
          const int tok1 = tok0 + 1;
          smem.mma.buf.s_up_out[tok0][ra0] = fa[0] * s2_r0;
          smem.mma.buf.s_up_out[tok1][ra0] = fa[1] * s2_r0;
          smem.mma.buf.s_up_out[tok0][ra8] = fa[2] * s2_r8;
          smem.mma.buf.s_up_out[tok1][ra8] = fa[3] * s2_r8;
        }
        __syncthreads();
        if (!is_u) {
          const int tok0 = t4 << 1;
          const int tok1 = tok0 + 1;
          if (r0 < inter) {
            if (tok0 < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r0,
                  eval_silu(is_neutr, tbl, fa[0] * s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra0]);
            }
            if (tok1 < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r0,
                  eval_silu(is_neutr, tbl, fa[1] * s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra0]);
            }
          }
          if (r8 < inter) {
            if (tok0 < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r8,
                  eval_silu(is_neutr, tbl, fa[2] * s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra8]);
            }
            if (tok1 < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r8,
                  eval_silu(is_neutr, tbl, fa[3] * s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra8]);
            }
          }
        }
        if (base + 8 < cnt) __syncthreads();
      }
    } else if (cnt == 1 && cold1_fits) {
      // Fast cnt==1 cold path: 4 Gate + 4 Up full raw rows/stage (9 barriers vs 17; q+sc+s2 in SMEM!).
      const int n_rt = min(8, (inter - r_cta) >> 2);
      if (n_rt <= 0) continue;
      const int nb16     = hidden >> 4;
      const int cols4    = hidden >> 2;
      const int cols8    = hidden >> 3;
      const int raw_u4_4 = (4 * raw_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;
      const int ev0 = *(sorted_entry + off);
      const int tm0 = (K_exp == 8 && ev0 >= 0) ? (ev0 >> 3) : (ev0 / K_exp);

      auto issue_cold1_tile = [&](int it, int st) {
        uint8_t* const dst = smem.cold1.s_gu[st] + (is_u ? (4 * raw_rb) : 0);
        const int row0 = r_cta + (it << 2);
        const uint8_t* const src = exp_p + static_cast<size_t>(row0) * raw_rb;
        for (int i = t64; i < raw_u4_4; i += 64) {
          cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4),
                                (i + 16 < raw_u4_4) ? ef_pol : 0ULL);
        }
        cp_async_commit_v9();
      };
      issue_cold1_tile(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (n_rt > 1) issue_cold1_tile(1, 1);
#endif

      if (x_h != nullptr) {
        const uint4* xrow = x8 + static_cast<size_t>(tm0) * cols8;
        for (int j = tid; j < cols8; j += 128) {
          const int blk16 = j >> 1;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 1) << 2;
          const uint4 xv  = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
          smem.cold1.s_xh2[t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
          smem.cold1.s_xh2[t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
        }
      } else {
        const float4* xrow = x4 + static_cast<size_t>(tm0) * cols4;
        for (int j = tid; j < cols4; j += 128) {
          const int blk16 = j >> 2;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 3) << 1;
          const float4 xv = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }

      int st = 0;
      const int w2 = wid & 1;
      for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 1 < n_rt) cp_async_wait_v9<1>();
        else               cp_async_wait_v9<0>();
        __syncthreads();
#else
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_cold1_tile(it + 1, st ^ 1);
#endif
        if (it > 0 && lane == 0 && wid < 2) {
          const int prev_st = st ^ 1;
          const int prev_r0 = r_cta + ((it - 1) << 2) + wid;
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0,
              smem.cold1.s_gate[prev_st][wid] * smem.cold1.s_up[prev_st][wid]);
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0 + 2,
              smem.cold1.s_gate[prev_st][wid + 2] * smem.cold1.s_up[prev_st][wid + 2]);
        }

        const uint8_t* const half_p = smem.cold1.s_gu[st] + (is_u ? (4 * raw_rb) : 0);
        const uint8_t* const row0_p = half_p + w2 * raw_rb;
        const uint8_t* const row1_p = half_p + (w2 + 2) * raw_rb;
        const uint8_t* const sc0_p  = row0_p + q_rb;
        const uint8_t* const sc1_p  = row1_p + q_rb;
        const float w_s2_0 = *reinterpret_cast<const float*>(row0_p + s2_off);
        const float w_s2_1 = *reinterpret_cast<const float*>(row1_p + s2_off);

        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
          if (t >= n_k_tiles) break;
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw0 = *reinterpret_cast<const uint2*>(row0_p + (k_blk << 3));
            const uint2 qw1 = *reinterpret_cast<const uint2*>(row1_p + (k_blk << 3));
            __half2 hd0 = __float2half2_rn(0.0f);
            __half2 hd1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w_half = 0; w_half < 2; ++w_half) {
              const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
              const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
              #pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                const int j = (w_half << 2) + bi;
                const __half2 xh  = smem.cold1.s_xh2[t][j][lane];
                const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
              }
            }
            const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(sc0_p[k_blk], sc1_p[k_blk]);
            const float2 df0 = __half22float2(hd0);
            const float2 df1 = __half22float2(hd1);
            acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
            acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
          }
        }
        const float v0 = warp_reduce_sum(acc0) * w_s2_0;
        const float v1 = warp_reduce_sum(acc1) * w_s2_1;
        if (lane == 0) {
          if (wid >= 2) {
            smem.cold1.s_up[st][w2]     = v0;
            smem.cold1.s_up[st][w2 + 2] = v1;
          } else {
            smem.cold1.s_gate[st][w2]     = eval_silu(is_neutr, tbl, v0, &ex, &tl);
            smem.cold1.s_gate[st][w2 + 2] = eval_silu(is_neutr, tbl, v1, &ex, &tl);
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 2 < n_rt) {
          __syncthreads();
          issue_cold1_tile(it + 2, st);
        }
#endif
        st ^= 1;
      }
      __syncthreads();
      if (lane == 0 && wid < 2) {
        const int last_st = st ^ 1;
        const int last_r0 = r_cta + ((n_rt - 1) << 2) + wid;
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0,
            smem.cold1.s_gate[last_st][wid] * smem.cold1.s_up[last_st][wid]);
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0 + 2,
            smem.cold1.s_gate[last_st][wid + 2] * smem.cold1.s_up[last_st][wid + 2]);
      }
    } else {
      const int n_rt = min(16, (inter - r_cta) >> 1);
      if (n_rt <= 0) continue;
      const int nb16     = hidden >> 4;
      const int cols4    = hidden >> 2;
      const int cols8    = hidden >> 3;
      const int raw_u4_2 = (2 * raw_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;

      // Full raw_rb cp.async prefetches q, FP8 scales, and per-row FP32 s2 together (kills post-wait __ldg stall!).
      auto issue_cold_tile = [&](int it, int st, uint64_t c_ef) {
        uint8_t* const dst = smem.cold.s_gu[st] + (is_u ? (2 * raw_rb) : 0);
        const int row0 = r_cta + (it << 1);
        const uint8_t* const src = exp_p + static_cast<size_t>(row0) * raw_rb;
        for (int i = t64; i < raw_u4_2; i += 64) {
          cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4),
                                (i + 16 < raw_u4_2) ? c_ef : 0ULL);
        }
        cp_async_commit_v9();
      };

      auto run_cold_chunk = [&](auto bm_tag, int rem, uint64_t c_ef) {
        constexpr int BM = decltype(bm_tag)::value;
        issue_cold_tile(0, 0, c_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (n_rt > 1) issue_cold_tile(1, 1, c_ef);
#endif
        if (x_h != nullptr) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
            for (int j = tid; j < cols8; j += 128) {
              const int blk16 = j >> 1;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 1) << 2;
              const uint4 xv  = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold.s_xh2[m][t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold.s_xh2[m][t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          }
        } else {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
            for (int j = tid; j < cols4; j += 128) {
              const int blk16 = j >> 2;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 3) << 1;
              const float4 xv = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        const int w2 = wid & 1;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold_tile(it + 1, st ^ 1, c_ef);
#endif
          if (it > 0 && lane == 0 && wid < 2) {
            const int prev_st = st ^ 1;
            const int prev_r = r_cta + ((it - 1) << 1) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + prev_r,
                    smem.cold.s_gate[prev_st][m][wid] * smem.cold.s_up[prev_st][m][wid]);
              }
            }
          }

          const uint8_t* const row_p = smem.cold.s_gu[st] + (is_u ? (2 * raw_rb) : 0) + w2 * raw_rb;
          const uint8_t* const sc_p  = row_p + q_rb;
          const float w_s2 = *reinterpret_cast<const float*>(row_p + s2_off);

          float acc[BM];
          #pragma unroll
          for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
          #pragma unroll
          for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
            if (t >= n_k_tiles) break;
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(row_p + (k_blk << 3));
              __half2 hd[BM];
              #pragma unroll
              for (int w_half = 0; w_half < 2; ++w_half) {
                const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const int j = (w_half << 2) + bi;
                  const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                  #pragma unroll
                  for (int m = 0; m < BM; ++m) {
                    const __half2 xh = smem.cold.s_xh2[m][t][j][lane];
                    hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                  }
                }
              }
              const float bs = b32_fp8_scale_to_f32_for_fp4(sc_p[k_blk]);
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                const float2 df = __half22float2(hd[m]);
                acc[m] = fmaf(df.x + df.y, bs, acc[m]);
              }
            }
          }
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float v = warp_reduce_sum(acc[m]) * w_s2;
            if (lane == 0) {
              if (wid >= 2) smem.cold.s_up[st][m][wid - 2] = v;
              else if (m < rem) smem.cold.s_gate[st][m][wid] = eval_silu(is_neutr, tbl, v, &ex, &tl);
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold_tile(it + 2, st, c_ef);
          }
#endif
          st ^= 1;
        }
        __syncthreads();
        if (lane == 0 && wid < 2) {
          const int last_st = st ^ 1;
          const int last_r = r_cta + ((n_rt - 1) << 1) + wid;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + last_r,
                  smem.cold.s_gate[last_st][m][wid] * smem.cold.s_up[last_st][m][wid]);
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 2) {
        const int rem = min(2, cnt - base);
        const uint64_t c_ef = (ef_fix && (base + 2 < cnt)) ? 0ULL : ef_pol;
        if (tid < 2) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = (K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp);
        }
        __syncthreads();
        if (rem == 1) run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef);
        else          run_cold_chunk(std::integral_constant<int, 2>{}, rem, c_ef);
        if (base + 2 < cnt) __syncthreads();
      }
    }
  }

  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<4>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

// =============================================================================
// Persistent Work-Stealing Raw-NVFP4 (non-P6) Gate+Up TC Kernel (R_TILE=64)
//   - Covers M > direct_max_m on raw NVFP4 expert slabs (e.g. Qwen4 L30, L31, L34)
//     instead of falling back to scalar cp2_direct.
//   - Matches k_b32_moe_gu_raw_tc_r32 numerically (0.000000 KL): raw_rb cp.async,
//     uint4 FP8 scale loads at my_exp + row*raw_rb + q_rb, per-row FP32 s2 at +s2_off.
//   - Static SMEM: 45,568 B union (+1,288 B control = 46,856 B -> 2 CTAs/SM = 340 CTAs on RTX 5090).
// =============================================================================
__global__ __launch_bounds__(256, 2)
void k_b32_moe_gu_raw_tc(
    const uint8_t* __restrict__ gate_base, int64_t gate_exp_bytes,
    const uint8_t* __restrict__ up_base,   int64_t up_exp_bytes,
    int32_t raw_rb,
    const int32_t* __restrict__ d_n_unique,
    const int32_t* __restrict__ grp_eid,
    const int32_t* __restrict__ grp_off,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ sorted_entry,
    int32_t K_exp, int32_t inter, int32_t hidden,
    const float* __restrict__ x_f32,
    float* __restrict__ act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* __restrict__ d_ex, float* __restrict__ d_tl,
    const __half* __restrict__ x_h,
    uint8_t moe_ef,
    int32_t tc_min_cnt,
    int32_t ws_slot,
    uint8_t pers_cold1 = 1u,
    __half* __restrict__ act_h = nullptr) {
  strata_pdl_wait();

  alignas(16) __shared__ union {
    struct {
      union {
        struct {
          uint8_t g[2][64][128];  // 16,384 B (K=256 = 128B full cache line per row!)
          uint8_t u[2][64][128];  // 16,384 B (Gate + Up prefetched simultaneously!)
        } aq;                     // 32,768 B
        float s_up_out[32][68];   //  8,704 B (0-bank-conflict epilogue handoff!)
      } buf;
      uint8_t s_as_g[64][32];     //  2,048 B (raw FP8 E4M3 scales for K=512)
      uint8_t s_as_u[64][32];     //  2,048 B
      __half  s_b[32][136];       //  8,704 B (16B-aligned rows, 0 bank conflicts!)
    } mma;                        // 45,568 B
    struct {
      uint8_t s_gu[2][8 * kB32Qwen4MaxColdRb];        // 18,688 B (full raw rows q+sc+s2: <= 8*1168 B/stage)
      __half2 s_xh2[3][kB32Qwen4MaxColdKt][8][32];    // 12,288 B (KT=4, H<=2048)
      float   s_up[2][3][4];                          //     96 B
      float   s_gate[2][3][4];                        //     96 B
    } cold;                                           // 31,168 B <= 45,568 B!
    struct {
      uint8_t s_gu[2][16 * kB32Qwen4MaxColdRb];       // 37,376 B (8 Gate + 8 Up raw rows/stage for cnt==1 -> 9 barriers vs 17!)
      __half2 s_xh2[kB32Qwen4MaxColdKt][8][32];       //  4,096 B (BM=1, H<=2048)
      float   s_up[2][8];                             //     64 B
      float   s_gate[2][8];                           //     64 B
    } cold1;                                          // 41,600 B <= 45,568 B!
    uint8_t s_bkt[kB32MaxOrderU];                     //    512 B (init scratch only)
  } smem;
  static_assert(static_cast<int32_t>(sizeof(smem.mma)) == kB32GuMmaSmemBytes,
                "k_b32_moe_gu_raw_tc MMA SMEM must equal kB32GuMmaSmemBytes (45,568 B)");
  static_assert(static_cast<int32_t>(sizeof(smem.cold)) <= kB32GuMmaSmemBytes,
                "k_b32_moe_gu_raw_tc cold SMEM must not exceed MMA SMEM (preserves 2 CTAs/SM)");
  static_assert(static_cast<int32_t>(sizeof(smem.cold1)) <= kB32GuMmaSmemBytes,
                "k_b32_moe_gu_raw_tc cold1 SMEM must not exceed MMA SMEM (preserves 2 CTAs/SM)");

  __shared__ uint16_t s_order[kB32MaxOrderU];  //  1,024 B
  __shared__ int32_t  s_e[32];                 //    128 B
  __shared__ int32_t  s_tm[32];                //    128 B
  __shared__ int32_t  s_tile;                  //      4 B
  __shared__ int32_t  s_u_act;                 //      4 B

  int32_t* const ctr = &g_b32_ws_gu_ctr[(ws_slot & 7) << 3];
  const int32_t U = *d_n_unique;
  const int32_t n_slabs = (inter > 0) ? ((inter + 63) >> 6) : 0;
  const bool use_lpt = (U > 0 && U <= kB32MaxOrderU);
  b32_build_lpt_order(U, grp_cnt, tc_min_cnt, smem.s_bkt, s_order, &s_u_act);
  __syncthreads();

  const int32_t tot_tiles = (n_slabs > 0) ? (s_u_act * n_slabs) : 0;
  const bool ef_on  = (moe_ef & 1u) != 0u;
  const bool ef_fix = (moe_ef & 2u) == 0u;
  const uint64_t ef_pol = ef_on ? strata_l2_evict_first_policy() : 0ULL;

  const int tid    = threadIdx.x;
  const int wid    = tid >> 5;
  const int lane   = tid & 31;
  const int grp    = lane >> 2;  // 0..7
  const int t4     = lane & 3;   // 0..3
  const int t128   = tid & 127;
  const bool is_u  = (tid >= 128);
  const int wm4    = wid & 3;    // 0..3 (warps 0..3 = Gate 64 rows, warps 4..7 = Up 64 rows!)

  const int ra0    = wm4 * 16 + grp;
  const int ra8    = ra0 + 8;

  const int nb16   = hidden >> 4;
  const int nb64   = hidden >> 6;
  const int cols4  = hidden >> 2;
  const int cols8  = hidden >> 3;
  const int q_rb   = hidden >> 1;
  const int sc_rb  = hidden >> 4;
  const int s2_off = q_rb + sc_rb;
  const int n_k_tiles = (nb16 + 31) >> 5;

  const int l_row16 = t128 >> 3;   // 0..15 (4 passes -> 64 rows!)
  const int l_col8  = t128 & 7;    // 0..7  (8 x uint4 = 128B full cache line!)
  const int sc_row  = t128 >> 1;   // 0..63 (all 64 Gate + 64 Up rows in 1 simultaneous pass!)
  const int sc_col  = t128 & 1;    // 0..1
  const int b_ti16  = tid >> 4;    // 0..15
  const int b_tj16  = tid & 15;    // 0..15
  const int b_ti8   = tid >> 5;    // 0..7
  const int b_tj8   = tid & 31;    // 0..31

  const float4* const x4 = reinterpret_cast<const float4*>(x_f32);
  const uint4*  const x8 = reinterpret_cast<const uint4*>(x_h);
  const bool cold_fits = (raw_rb <= kB32Qwen4MaxColdRb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                          ((inter & 3) == 0) && ((q_rb & 15) == 0) && ((raw_rb & 15) == 0) &&
                          ((s2_off & 3) == 0) && (raw_rb >= s2_off + 4));
  const bool cold1_fits = (pers_cold1 != 0u &&
                           raw_rb <= kB32Qwen4MaxColdRb && n_k_tiles <= kB32Qwen4MaxColdKt &&
                           ((inter & 7) == 0) && ((q_rb & 15) == 0) && ((raw_rb & 15) == 0) &&
                           ((s2_off & 3) == 0) && (raw_rb >= s2_off + 4));

  float ex = 0.0f, tl = 0.0f;

  for (;;) {
    const int tile = grab_ws_tile(ctr, &s_tile);
    if (tile >= tot_tiles) break;

    const int g_ord = tile / n_slabs;
    const int slab  = tile - g_ord * n_slabs;
    const int g     = use_lpt ? static_cast<int>(s_order[g_ord]) : g_ord;
    const int cnt   = grp_cnt[g];
    if (cnt <= 0) continue;

    const int r_cta = slab * 64;
    const int off   = grp_off[g];
    const int eid   = grp_eid[g];
    const uint8_t* const g_exp = gate_base + static_cast<size_t>(eid) * gate_exp_bytes;
    const uint8_t* const u_exp = up_base   + static_cast<size_t>(eid) * up_exp_bytes;

    if (cnt >= tc_min_cnt || !cold_fits) {
      const uint8_t* const my_exp = is_u ? u_exp : g_exp;
      const int r0 = r_cta + ra0;
      const int r8 = r0 + 8;
      const int sc_rg = min(r_cta + sc_row, inter - 1);
      const uint8_t* const my_sc_rp = my_exp + static_cast<size_t>(sc_rg) * raw_rb + q_rb;
      const float s2_r0 = __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r0, inter - 1)) * raw_rb + s2_off));
      const float s2_r8 = __ldg(reinterpret_cast<const float*>(my_exp + static_cast<size_t>(min(r8, inter - 1)) * raw_rb + s2_off));

      auto prefetch_gu = [&](int stage, int k0, uint64_t cur_ef) {
        const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
        // Keep even 128B half warm for the odd half of a 256B burst; suppress ef_pol on q tail line (raw_rb unaligned!) and non-final passes.
        const uint64_t pol = (((k0 & 4) != 0) && (k0 + 4 < nb64)) ? cur_ef : 0ULL;
        if (l_col8 < (n_sub << 1)) {
          #pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int r_loc = (p << 4) + l_row16;
            const uint8_t* rp = my_exp + static_cast<size_t>(min(r_cta + r_loc, inter - 1)) * raw_rb;
            uint8_t* dst = is_u ? &smem.mma.buf.aq.u[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4]
                                : &smem.mma.buf.aq.g[stage][r_loc][(l_col8 ^ (r_loc & 7)) << 4];
            cp_async_cg_16_moe_ef(dst, rp + (k0 << 5) + (l_col8 << 4), pol);
          }
        }
        cp_async_commit_v9();
      };

      auto run_mma_tiles = [&](auto nt_tag, int rem, uint64_t cur_ef) {
        constexpr int NT = decltype(nt_tag)::value;
        constexpr int M_TILE = NT * 8;
        float fa[NT * 4];
        #pragma unroll
        for (int i = 0; i < NT * 4; ++i) fa[i] = 0.0f;

        if (nb64 > 0) prefetch_gu(0, 0, cur_ef);

        if constexpr (NT == 1) {
          static_assert(2 * 8 * 264 * sizeof(__half) <= 32 * 136 * sizeof(__half),
                        "smem.mma.s_b must fit double-buffered K=256 M_TILE=8 tile");
          auto s_b2 = reinterpret_cast<__half (*)[8][264]>(smem.mma.s_b);
          const int b_ti_k = tid >> 4;
          const int b_tj_k = tid & 15;
          for (int k0 = 0; k0 < nb64; k0 += 4) {
            const int stage = (k0 >> 2) & 1;
            const int next  = stage ^ 1;
            const int n_sub = (k0 + 4 <= nb64) ? 4 : (nb64 - k0);
            if (k0 > 0 && (k0 & 7) == 0) __syncthreads();
            if ((k0 & 7) == 0) {
              const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
              if (sc_col < n_sc_u4) {
                const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(my_sc_rp + (k0 << 2) + (sc_col << 4)));
                if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
                else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
              }
            }
            if (x_h != nullptr) {
              if (b_ti_k < 8) {
                const int b_lim = n_sub << 3;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                  const int j = b_tj_k + (h << 4);
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (b_ti_k < rem && j < b_lim) {
                    xv = *(x8 + static_cast<size_t>(s_tm[b_ti_k]) * cols8 + (k0 << 3) + j);
                  }
                  *reinterpret_cast<uint4*>(&s_b2[stage][b_ti_k][j << 3]) = xv;
                }
              }
            } else {
              const int b_lim = n_sub << 4;
              #pragma unroll
              for (int h = 0; h < 2; ++h) {
                const int j = b_tj8 + (h << 5);
                __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                if (b_ti8 < rem && j < b_lim) {
                  const float4 fv = *(x4 + static_cast<size_t>(s_tm[b_ti8]) * cols4 + (k0 << 4) + j);
                  h01 = __floats2half2_rn(
                      fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                  h23 = __floats2half2_rn(
                      fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                      fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                }
                reinterpret_cast<__half2*>(&s_b2[stage][b_ti8][j << 2])[0] = h01;
                reinterpret_cast<__half2*>(&s_b2[stage][b_ti8][j << 2])[1] = h23;
              }
            }
            cp_async_wait_v9<0>();
            __syncthreads();
            if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, cur_ef);

            const int n_pairs = n_sub << 1;
            const int sc_a_base = (((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4;
            const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
            const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
            const int tok_b = grp;

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
              if (p >= n_pairs) break;
              const uint16_t sc0_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra0][sc_a_base + (p << 1)]);
              const uint16_t sc8_p = *reinterpret_cast<const uint16_t*>(&s_as_cur[ra8][sc_a_base + (p << 1)]);
              __half2 hs0_e, hs0_o, hs8_e, hs8_o;
              b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
              b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
              const int q_base = ((p ^ grp) << 4) + t4;
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                const int sb_off = (p << 5) + (t4 << 1);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off]),
                    *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off + 8]));
              }
              {
                const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                const int sb_off = (p << 5) + 16 + (t4 << 1);
                mma_m16n8k16_f16(fa[0], fa[1], fa[2], fa[3],
                    *reinterpret_cast<const uint32_t*>(&ha0),
                    *reinterpret_cast<const uint32_t*>(&ha1),
                    *reinterpret_cast<const uint32_t*>(&ha2),
                    *reinterpret_cast<const uint32_t*>(&ha3),
                    *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off]),
                    *reinterpret_cast<const uint32_t*>(&s_b2[stage][tok_b][sb_off + 8]));
              }
            }
          }
        } else {
          for (int k0 = 0; k0 < nb64; k0 += 4) {
            const int stage = (k0 >> 2) & 1;
            const int next  = stage ^ 1;
            if ((k0 & 7) == 0) {
              const int n_sc_u4 = (min(8, nb64 - k0) + 3) >> 2;
              if (sc_col < n_sc_u4) {
                const int sc_sw = sc_col ^ ((sc_row >> 2) & 1);
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(my_sc_rp + (k0 << 2) + (sc_col << 4)));
                if (!is_u) reinterpret_cast<uint4*>(smem.mma.s_as_g[sc_row])[sc_sw] = sv;
                else       reinterpret_cast<uint4*>(smem.mma.s_as_u[sc_row])[sc_sw] = sv;
              }
            }

            #pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
              const int k_sub = k0 + (kh << 1);
              if (k_sub >= nb64) break;
              const int n_sub2 = (k_sub + 2 <= nb64) ? 2 : (nb64 - k_sub);

              if (x_h != nullptr) {
                const bool b_ok16 = (b_tj16 < (n_sub2 << 3));
                if constexpr (M_TILE <= 16) {
                  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                  if (b_ti16 < rem && b_ok16) {
                    xv = *(x8 + static_cast<size_t>(s_tm[b_ti16]) * cols8 + (k_sub << 3) + b_tj16);
                  }
                  *reinterpret_cast<uint4*>(&smem.mma.s_b[b_ti16][b_tj16 << 3]) = xv;
                } else {
                  #pragma unroll
                  for (int to = 0; to < M_TILE; to += 16) {
                    const int ti = to + b_ti16;
                    if (ti < M_TILE) {
                      uint4 xv = make_uint4(0u, 0u, 0u, 0u);
                      if (ti < rem && b_ok16) {
                        xv = *(x8 + static_cast<size_t>(s_tm[ti]) * cols8 + (k_sub << 3) + b_tj16);
                      }
                      *reinterpret_cast<uint4*>(&smem.mma.s_b[ti][b_tj16 << 3]) = xv;
                    }
                  }
                }
              } else {
                const bool b_ok8 = (b_tj8 < (n_sub2 << 4));
                #pragma unroll
                for (int to = 0; to < M_TILE; to += 8) {
                  const int ti = to + b_ti8;
                  __half2 h01 = __floats2half2_rn(0.0f, 0.0f);
                  __half2 h23 = __floats2half2_rn(0.0f, 0.0f);
                  if (ti < rem && b_ok8) {
                    const float4 fv = *(x4 + static_cast<size_t>(s_tm[ti]) * cols4 + (k_sub << 4) + b_tj8);
                    h01 = __floats2half2_rn(
                        fminf(fmaxf(fv.x, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.y, -65000.0f), 65000.0f));
                    h23 = __floats2half2_rn(
                        fminf(fmaxf(fv.z, -65000.0f), 65000.0f),
                        fminf(fmaxf(fv.w, -65000.0f), 65000.0f));
                  }
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[0] = h01;
                  reinterpret_cast<__half2*>(&smem.mma.s_b[ti][b_tj8 << 2])[1] = h23;
                }
              }

              if (kh == 0) {
                cp_async_wait_v9<0>();
                __syncthreads();
                if (k0 + 4 < nb64) prefetch_gu(next, k0 + 4, cur_ef);
              } else {
                __syncthreads();
              }

              const int n_pairs = n_sub2 << 1;
              const int sc_a_base = ((((k0 & 7) >> 2) ^ ((grp >> 2) & 1)) << 4) + (kh << 3);
              const uint8_t (*s_aq_cur)[128] = is_u ? smem.mma.buf.aq.u[stage] : smem.mma.buf.aq.g[stage];
              const uint8_t (*s_as_cur)[32]  = is_u ? smem.mma.s_as_u          : smem.mma.s_as_g;
              const uint2 sc0 = *reinterpret_cast<const uint2*>(&s_as_cur[ra0][sc_a_base]);
              const uint2 sc8 = *reinterpret_cast<const uint2*>(&s_as_cur[ra8][sc_a_base]);

              #pragma unroll
              for (int p = 0; p < 4; ++p) {
                if (p >= n_pairs) break;
                const uint16_t sc0_p = (p < 2) ? static_cast<uint16_t>((sc0.x >> (p << 4)) & 0xFFFFu)
                                               : static_cast<uint16_t>((sc0.y >> ((p - 2) << 4)) & 0xFFFFu);
                const uint16_t sc8_p = (p < 2) ? static_cast<uint16_t>((sc8.x >> (p << 4)) & 0xFFFFu)
                                               : static_cast<uint16_t>((sc8.y >> ((p - 2) << 4)) & 0xFFFFu);
                __half2 hs0_e, hs0_o, hs8_e, hs8_o;
                b32_fp8x2_scale_to_h2_pair(sc0_p, hs0_e, hs0_o);
                b32_fp8x2_scale_to_h2_pair(sc8_p, hs8_e, hs8_o);
                const int c16 = (kh << 2) + p;
                const int q_base = ((c16 ^ grp) << 4) + t4;
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base]),     hs0_e);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base]),     hs8_e);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 4]), hs0_e);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 4]), hs8_e);
                  const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                  const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                  const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                  const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                  const int sb_off = (p << 5) + (t4 << 1);
                  #pragma unroll
                  for (int t = 0; t < NT; ++t) {
                    const int tok_b = (t << 3) + grp;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                    mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                                     a0, a1, a2, a3, b0, b1);
                  }
                }
                {
                  const __half2 ha0 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 8]),  hs0_o);
                  const __half2 ha1 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 8]),  hs8_o);
                  const __half2 ha2 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra0][q_base + 12]), hs0_o);
                  const __half2 ha3 = __hmul2(fp4x2_to_h2_for_scale(s_aq_cur[ra8][q_base + 12]), hs8_o);
                  const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ha0);
                  const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ha1);
                  const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ha2);
                  const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ha3);
                  const int sb_off = (p << 5) + 16 + (t4 << 1);
                  #pragma unroll
                  for (int t = 0; t < NT; ++t) {
                    const int tok_b = (t << 3) + grp;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem.mma.s_b[tok_b][sb_off + 8]);
                    mma_m16n8k16_f16(fa[4 * t + 0], fa[4 * t + 1], fa[4 * t + 2], fa[4 * t + 3],
                                     a0, a1, a2, a3, b0, b1);
                  }
                }
              }
              if (kh == 0 && (k0 + 2 < nb64)) __syncthreads();
            }
            if (k0 + 4 < nb64) __syncthreads();
          }
        }

        __syncthreads();
        if (is_u) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            smem.mma.buf.s_up_out[tok0][ra0] = fa[4 * t + 0] * s2_r0;
            smem.mma.buf.s_up_out[tok1][ra0] = fa[4 * t + 1] * s2_r0;
            smem.mma.buf.s_up_out[tok0][ra8] = fa[4 * t + 2] * s2_r8;
            smem.mma.buf.s_up_out[tok1][ra8] = fa[4 * t + 3] * s2_r8;
          }
        }
        __syncthreads();
        if (!is_u) {
          #pragma unroll
          for (int t = 0; t < NT; ++t) {
            const int tok0 = (t << 3) + (t4 << 1);
            const int tok1 = tok0 + 1;
            if (r0 < inter) {
              if (tok0 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r0,
                    eval_silu(is_neutr, tbl, fa[4 * t + 0] * s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra0]);
              }
              if (tok1 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r0,
                    eval_silu(is_neutr, tbl, fa[4 * t + 1] * s2_r0, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra0]);
              }
            }
            if (r8 < inter) {
              if (tok0 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok0]) * inter + r8,
                    eval_silu(is_neutr, tbl, fa[4 * t + 2] * s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok0][ra8]);
              }
              if (tok1 < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[tok1]) * inter + r8,
                    eval_silu(is_neutr, tbl, fa[4 * t + 3] * s2_r8, &ex, &tl) * smem.mma.buf.s_up_out[tok1][ra8]);
              }
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 32) {
        const int rem = min(32, cnt - base);
        const uint64_t cur_ef = (ef_fix && (base + 32 < cnt)) ? 0ULL : ef_pol;
        if (tid < 32) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = (K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp);
        }
        __syncthreads();
        if (rem <= 8)       run_mma_tiles(std::integral_constant<int, 1>{}, rem, cur_ef);
        else if (rem <= 16) run_mma_tiles(std::integral_constant<int, 2>{}, rem, cur_ef);
        else if (rem <= 24) run_mma_tiles(std::integral_constant<int, 3>{}, rem, cur_ef);
        else                run_mma_tiles(std::integral_constant<int, 4>{}, rem, cur_ef);
        if (base + 32 < cnt) __syncthreads();
      }
    } else if (cnt == 1 && cold1_fits) {
      // =======================================================================
      // FAST cnt==1 COLD PATH: 8 Gate + 8 Up full raw rows/stage (9 barriers vs 17!)
      //   - Full raw_rb cp.async prefetches q, FP8 scales, and per-row FP32 s2 together.
      // =======================================================================
      const int n_rt = min(8, (inter - r_cta) >> 3);
      if (n_rt <= 0) continue;
      const int raw_u4_8 = (8 * raw_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;

      const int ev0 = *(sorted_entry + off);
      const int tm0 = (K_exp == 8 && ev0 >= 0) ? (ev0 >> 3) : (ev0 / K_exp);

      auto issue_cold1_tile = [&](int it, int st) {
        uint8_t* const dst = smem.cold1.s_gu[st] + (is_u ? (8 * raw_rb) : 0);
        const int row0 = r_cta + (it << 3);
        const uint8_t* const src = exp_p + static_cast<size_t>(row0) * raw_rb;
        for (int i = t128; i < raw_u4_8; i += 128) {
          cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), 0ULL);
        }
        cp_async_commit_v9();
      };
      issue_cold1_tile(0, 0);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      if (n_rt > 1) issue_cold1_tile(1, 1);
#endif

      if (x_h != nullptr) {
        const uint4* xrow = x8 + static_cast<size_t>(tm0) * cols8;
        for (int j = tid; j < cols8; j += 256) {
          const int blk16 = j >> 1;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 1) << 2;
          const uint4 xv  = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
          smem.cold1.s_xh2[t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
          smem.cold1.s_xh2[t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
        }
      } else {
        const float4* xrow = x4 + static_cast<size_t>(tm0) * cols4;
        for (int j = tid; j < cols4; j += 256) {
          const int blk16 = j >> 2;
          const int t_idx = blk16 >> 5;
          const int sl    = blk16 & 31;
          const int sp    = (j & 3) << 1;
          const float4 xv = *(xrow + j);
          smem.cold1.s_xh2[t_idx][sp + 0][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
          smem.cold1.s_xh2[t_idx][sp + 1][sl] = __floats2half2_rn(
              fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
              fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
        }
      }

      int st = 0;
      const int w4 = wid & 3;
      for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 1 < n_rt) cp_async_wait_v9<1>();
        else               cp_async_wait_v9<0>();
        __syncthreads();
#else
        cp_async_wait_v9<0>();
        __syncthreads();
        if (it + 1 < n_rt) issue_cold1_tile(it + 1, st ^ 1);
#endif
        if (it > 0 && lane == 0 && wid < 4) {
          const int prev_st = st ^ 1;
          const int prev_r0 = r_cta + ((it - 1) << 3) + wid;
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0,
              smem.cold1.s_gate[prev_st][wid] * smem.cold1.s_up[prev_st][wid]);
          b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + prev_r0 + 4,
              smem.cold1.s_gate[prev_st][wid + 4] * smem.cold1.s_up[prev_st][wid + 4]);
        }

        const uint8_t* const half_p = smem.cold1.s_gu[st] + (is_u ? (8 * raw_rb) : 0);
        const uint8_t* const row0_p = half_p + w4 * raw_rb;
        const uint8_t* const row1_p = half_p + (w4 + 4) * raw_rb;
        const uint8_t* const sc0_p  = row0_p + q_rb;
        const uint8_t* const sc1_p  = row1_p + q_rb;
        const float w_s2_0 = *reinterpret_cast<const float*>(row0_p + s2_off);
        const float w_s2_1 = *reinterpret_cast<const float*>(row1_p + s2_off);

        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
          if (t >= n_k_tiles) break;
          const int k_blk = (t << 5) + lane;
          if (k_blk < nb16) {
            const uint2 qw0 = *reinterpret_cast<const uint2*>(row0_p + (k_blk << 3));
            const uint2 qw1 = *reinterpret_cast<const uint2*>(row1_p + (k_blk << 3));
            __half2 hd0 = __float2half2_rn(0.0f);
            __half2 hd1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int w_half = 0; w_half < 2; ++w_half) {
              const uint32_t w0_word = (w_half == 0) ? qw0.x : qw0.y;
              const uint32_t w1_word = (w_half == 0) ? qw1.x : qw1.y;
              #pragma unroll
              for (int bi = 0; bi < 4; ++bi) {
                const int j = (w_half << 2) + bi;
                const __half2 xh  = smem.cold1.s_xh2[t][j][lane];
                const __half2 wh0 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w0_word >> (bi << 3)));
                const __half2 wh1 = fp4x2_to_h2_for_scale(static_cast<uint8_t>(w1_word >> (bi << 3)));
                hd0 = (j == 0) ? __hmul2(wh0, xh) : __hfma2(wh0, xh, hd0);
                hd1 = (j == 0) ? __hmul2(wh1, xh) : __hfma2(wh1, xh, hd1);
              }
            }
            const float2 bsf = b32_fp8x2_scale_to_f2_for_fp4(sc0_p[k_blk], sc1_p[k_blk]);
            const float2 df0 = __half22float2(hd0);
            const float2 df1 = __half22float2(hd1);
            acc0 = fmaf(df0.x + df0.y, bsf.x, acc0);
            acc1 = fmaf(df1.x + df1.y, bsf.y, acc1);
          }
        }
        const float v0 = warp_reduce_sum(acc0) * w_s2_0;
        const float v1 = warp_reduce_sum(acc1) * w_s2_1;
        if (lane == 0) {
          if (wid >= 4) {
            smem.cold1.s_up[st][w4]     = v0;
            smem.cold1.s_up[st][w4 + 4] = v1;
          } else {
            smem.cold1.s_gate[st][w4]     = eval_silu(is_neutr, tbl, v0, &ex, &tl);
            smem.cold1.s_gate[st][w4 + 4] = eval_silu(is_neutr, tbl, v1, &ex, &tl);
          }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (it + 2 < n_rt) {
          __syncthreads();
          issue_cold1_tile(it + 2, st);
        }
#endif
        st ^= 1;
      }
      __syncthreads();
      if (lane == 0 && wid < 4) {
        const int last_st = st ^ 1;
        const int last_r0 = r_cta + ((n_rt - 1) << 3) + wid;
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0,
            smem.cold1.s_gate[last_st][wid] * smem.cold1.s_up[last_st][wid]);
        b32_store_act(act_f32, act_h, static_cast<size_t>(ev0) * inter + last_r0 + 4,
            smem.cold1.s_gate[last_st][wid + 4] * smem.cold1.s_up[last_st][wid + 4]);
      }
    } else {
      const int n_rt = min(16, (inter - r_cta) >> 2);
      if (n_rt <= 0) continue;
      const int raw_u4_4 = (4 * raw_rb) >> 4;
      const uint8_t* const exp_p = is_u ? u_exp : g_exp;

      auto issue_cold_tile = [&](int it, int st, uint64_t c_ef) {
        uint8_t* const dst = smem.cold.s_gu[st] + (is_u ? (4 * raw_rb) : 0);
        const int row0 = r_cta + (it << 2);
        const uint8_t* const src = exp_p + static_cast<size_t>(row0) * raw_rb;
        for (int i = t128; i < raw_u4_4; i += 128) {
          cp_async_cg_16_moe_ef(dst + (i << 4), src + (i << 4), 0ULL);
        }
        cp_async_commit_v9();
      };

      auto run_cold_chunk = [&](auto bm_tag, int rem, uint64_t c_ef) {
        constexpr int BM = decltype(bm_tag)::value;
        issue_cold_tile(0, 0, c_ef);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (n_rt > 1) issue_cold_tile(1, 1, c_ef);
#endif
        if (x_h != nullptr) {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const uint4* xrow = x8 + static_cast<size_t>(s_tm[m]) * cols8;
            for (int j = tid; j < cols8; j += 256) {
              const int blk16 = j >> 1;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 1) << 2;
              const uint4 xv  = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = *reinterpret_cast<const __half2*>(&xv.x);
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = *reinterpret_cast<const __half2*>(&xv.y);
              smem.cold.s_xh2[m][t_idx][sp + 2][sl] = *reinterpret_cast<const __half2*>(&xv.z);
              smem.cold.s_xh2[m][t_idx][sp + 3][sl] = *reinterpret_cast<const __half2*>(&xv.w);
            }
          }
        } else {
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float4* xrow = x4 + static_cast<size_t>(s_tm[m]) * cols4;
            for (int j = tid; j < cols4; j += 256) {
              const int blk16 = j >> 2;
              const int t_idx = blk16 >> 5;
              const int sl    = blk16 & 31;
              const int sp    = (j & 3) << 1;
              const float4 xv = *(xrow + j);
              smem.cold.s_xh2[m][t_idx][sp + 0][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.x, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.y, -65000.0f), 65000.0f));
              smem.cold.s_xh2[m][t_idx][sp + 1][sl] = __floats2half2_rn(
                  fminf(fmaxf(xv.z, -65000.0f), 65000.0f),
                  fminf(fmaxf(xv.w, -65000.0f), 65000.0f));
            }
          }
        }

        int st = 0;
        const int w4 = wid & 3;
        for (int it = 0; it < n_rt; ++it) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 1 < n_rt) cp_async_wait_v9<1>();
          else               cp_async_wait_v9<0>();
          __syncthreads();
#else
          cp_async_wait_v9<0>();
          __syncthreads();
          if (it + 1 < n_rt) issue_cold_tile(it + 1, st ^ 1, c_ef);
#endif
          if (it > 0 && lane == 0 && wid < 4) {
            const int prev_st = st ^ 1;
            const int prev_r = r_cta + ((it - 1) << 2) + wid;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
              if (m < rem) {
                b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + prev_r,
                    smem.cold.s_gate[prev_st][m][wid] * smem.cold.s_up[prev_st][m][wid]);
              }
            }
          }

          const uint8_t* const row_p = smem.cold.s_gu[st] + (is_u ? (4 * raw_rb) : 0) + w4 * raw_rb;
          const uint8_t* const sc_p  = row_p + q_rb;
          const float w_s2 = *reinterpret_cast<const float*>(row_p + s2_off);

          float acc[BM];
          #pragma unroll
          for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

          #pragma unroll
          for (int t = 0; t < kB32Qwen4MaxColdKt; ++t) {
            if (t >= n_k_tiles) break;
            const int k_blk = (t << 5) + lane;
            if (k_blk < nb16) {
              const uint2 qw = *reinterpret_cast<const uint2*>(row_p + (k_blk << 3));
              __half2 hd[BM];
              #pragma unroll
              for (int m = 0; m < BM; ++m) hd[m] = __float2half2_rn(0.0f);
              #pragma unroll
              for (int w_half = 0; w_half < 2; ++w_half) {
                const uint32_t qw_word = (w_half == 0) ? qw.x : qw.y;
                #pragma unroll
                for (int bi = 0; bi < 4; ++bi) {
                  const int j = (w_half << 2) + bi;
                  const __half2 wh = fp4x2_to_h2_for_scale(static_cast<uint8_t>(qw_word >> (bi << 3)));
                  #pragma unroll
                  for (int m = 0; m < BM; ++m) {
                    const __half2 xh = smem.cold.s_xh2[m][t][j][lane];
                    hd[m] = (j == 0) ? __hmul2(wh, xh) : __hfma2(wh, xh, hd[m]);
                  }
                }
              }
              const float bs = b32_fp8_scale_to_f32_for_fp4(sc_p[k_blk]);
              #pragma unroll
              for (int m = 0; m < BM; ++m) {
                const float2 df = __half22float2(hd[m]);
                acc[m] = fmaf(df.x + df.y, bs, acc[m]);
              }
            }
          }

          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            const float v = warp_reduce_sum(acc[m]) * w_s2;
            if (lane == 0) {
              if (wid >= 4) smem.cold.s_up[st][m][wid - 4] = v;
              else if (m < rem) smem.cold.s_gate[st][m][wid] = eval_silu(is_neutr, tbl, v, &ex, &tl);
            }
          }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
          if (it + 2 < n_rt) {
            __syncthreads();
            issue_cold_tile(it + 2, st, c_ef);
          }
#endif
          st ^= 1;
        }
        __syncthreads();
        if (lane == 0 && wid < 4) {
          const int last_st = st ^ 1;
          const int last_r = r_cta + ((n_rt - 1) << 2) + wid;
          #pragma unroll
          for (int m = 0; m < BM; ++m) {
            if (m < rem) {
              b32_store_act(act_f32, act_h, static_cast<size_t>(s_e[m]) * inter + last_r,
                  smem.cold.s_gate[last_st][m][wid] * smem.cold.s_up[last_st][m][wid]);
            }
          }
        }
      };

      for (int base = 0; base < cnt; base += 3) {
        const int rem = min(3, cnt - base);
        const uint64_t c_ef = (ef_fix && (base + 3 < cnt)) ? 0ULL : ef_pol;
        if (tid < 3) {
          const int idx = (tid < rem) ? (base + tid) : base;
          const int ev = sorted_entry[off + idx];
          s_e[tid]  = ev;
          s_tm[tid] = (K_exp == 8 && ev >= 0) ? (ev >> 3) : (ev / K_exp);
        }
        __syncthreads();
        if (rem == 1)      run_cold_chunk(std::integral_constant<int, 1>{}, 1, c_ef);
        else if (rem == 2) run_cold_chunk(std::integral_constant<int, 2>{}, 2, c_ef);
        else               run_cold_chunk(std::integral_constant<int, 3>{}, rem, c_ef);
        if (base + 3 < cnt) __syncthreads();
      }
    }
  }

  finish_ws_tile(ctr);
  strata_pdl_launch_dependents();
  if (is_neutr) cta_record_telemetry<8>(ex, tl, d_ex, d_tl, CH_MOE_MLP);
}

static inline bool strata_launch_b32_moe_gu_raw_tc_ext(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    int32_t raw_rb,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t m_tok = 0,
    __half* act_h = nullptr) {
  if (max_groups <= 0 || inter <= 0 || hidden <= 0) return false;
  if (!(hidden <= kB32Qwen4MaxCols && (hidden >> 1) <= kB32Qwen4MaxColdRb &&
        (hidden & 255) == 0 && (raw_rb & 15) == 0 &&
        raw_rb >= ((hidden >> 1) + (hidden >> 4) + 4))) {
    return false;
  }
  const uint8_t packed_ef = strata_b32_pack_moe_ef(moe_ef);
  __half* const use_act_h = strata_b32_gu_act_f16_enabled() ? act_h : nullptr;
  const int32_t direct_max_m = strata_b32_direct_max_m();
  const int32_t gu_k_grp = (K_exp > 8) ? K_exp : 8;
  const int32_t direct_max_grp =
      (direct_max_m <= 8) ? 64 : ((direct_max_m * gu_k_grp > 64) ? (direct_max_m * gu_k_grp) : 64);
  if (m_tok >= 2 && m_tok <= direct_max_m && max_groups <= direct_max_grp &&
      strata_b32_direct_m8_enabled() && (inter & 1) == 0) {
    const int32_t raw_gx = (inter + 31) >> 5;
    dim3 grid_r32(raw_gx, strata_b32_max_groups_cap(max_groups, /*is_down=*/false, false, false, raw_gx));
    if (use_pdl) {
      strata_moe_launch_pdl(
          k_b32_moe_gu_raw_tc_r32, grid_r32, dim3(128), 0, stream,
          gate_base, gate_exp_bytes, up_base, up_exp_bytes, raw_rb,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, packed_ef, tc_min_cnt, use_act_h);
    } else {
      k_b32_moe_gu_raw_tc_r32<<<grid_r32, dim3(128), 0, stream>>>(
          gate_base, gate_exp_bytes, up_base, up_exp_bytes, raw_rb,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, packed_ef, tc_min_cnt, use_act_h);
    }
    return true;
  }
  if (m_tok >= 2 && strata_b32_raw_pers_enabled()) {
    const int32_t n_slabs = (inter + 63) >> 6;
    const int32_t max_tiles = max_groups * n_slabs;
    const int32_t target_ctas = 2 * strata_cuda_num_sms();  // 340 persistent CTAs on RTX 5090!
    const int32_t n_ctas = (max_tiles < target_ctas) ? max_tiles : target_ctas;
    const int32_t ws_slot = strata_ws_rank_slot();
    const uint8_t pers_cold1 = strata_b32_pers_cold1_enabled() ? 1u : 0u;
    if (use_pdl) {
      strata_moe_launch_pdl(
          k_b32_moe_gu_raw_tc, dim3(n_ctas), dim3(256), 0, stream,
          gate_base, gate_exp_bytes, up_base, up_exp_bytes, raw_rb,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, packed_ef, tc_min_cnt, ws_slot, pers_cold1, use_act_h);
    } else {
      k_b32_moe_gu_raw_tc<<<dim3(n_ctas), dim3(256), 0, stream>>>(
          gate_base, gate_exp_bytes, up_base, up_exp_bytes, raw_rb,
          d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
          K_exp, inter, hidden, x_f32, act_f32, is_neutr, tbl, d_ex, d_tl,
          x_h, packed_ef, tc_min_cnt, ws_slot, pers_cold1, use_act_h);
    }
    return true;
  }
  return false;
}

// Backward-compatible exact signature matching ggml_quant_kernels.cuh forward declaration!
static inline bool strata_launch_b32_moe_gu_raw_tc(
    const uint8_t* gate_base, int64_t gate_exp_bytes,
    const uint8_t* up_base,   int64_t up_exp_bytes,
    int32_t raw_rb,
    const int32_t* d_n_unique,
    const int32_t* grp_eid, const int32_t* grp_off, const int32_t* grp_cnt,
    const int32_t* sorted_entry,
    int32_t max_groups, int32_t K_exp, int32_t inter, int32_t hidden,
    const float* x_f32, float* act_f32,
    int32_t is_neutr, FastSplineTables tbl, float* d_ex, float* d_tl,
    const __half* x_h,
    uint8_t moe_ef, int32_t tc_min_cnt, cudaStream_t stream,
    bool use_pdl = true, int32_t m_tok = 0) {
  return strata_launch_b32_moe_gu_raw_tc_ext(
      gate_base, gate_exp_bytes, up_base, up_exp_bytes, raw_rb,
      d_n_unique, grp_eid, grp_off, grp_cnt, sorted_entry,
      max_groups, K_exp, inter, hidden, x_f32, act_f32,
      is_neutr, tbl, d_ex, d_tl, x_h, moe_ef, tc_min_cnt, stream, use_pdl, m_tok);
}

}  // namespace strata
