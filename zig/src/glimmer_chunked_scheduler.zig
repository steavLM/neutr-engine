// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_chunked_scheduler.zig — Wave 9 Track 3 Continuous Batching Scheduler
//   B = 64 Preemptive 512-Token Chunked-Prefill + M <= 64 Blackwell Sweet-Spot
//   Continuous Batching Scheduler for Meta Muse Glimmer 1.5 (`glimmer_server.zig`)
// =============================================================================
//
// Eliminates the exact Suite B HTTP concurrency & mixed-workload bottlenecks:
//   1. Monolithic 4K-32K prefill blocking -> UNCONDITIONAL <= 512-token
//      preemptive chunked prefill (adaptive to GPU tier & active decode load).
//      Short interactive prompts (<= 512 tokens) jump ahead of long 4K+ prompts
//      at the very next chunk boundary with strict anti-starvation promotion!
//   2. Hard 32-slot cap -> Full `MAX_SLOTS = 64` continuous batching with O(1)
//      `u64` active/prefill/cancel bitmasks (`@ctz`, `@popCount`) and ZERO heap
//      allocations per scheduler tick.
//   3. `M > 64` TMA sweet-spot overflow at B >= 8..64 -> Dynamic `M <= 64`
//      `batchDraftK(active_decode_slots)` selector:
//        * B = 0:      K = 0  (idle)
//        * B = 1:      K = 15 (M = 16 <= 64)
//        * B = 2..4:   K = 7  (M = 16..32 <= 64)
//        * B = 5..8:   K = 7  (M = 40..64 <= 64; or K = 3 on GB10 interleave)
//        * B = 9..16:  K = 3  (M = 36..64 <= 64)
//        * B = 17..64: K = 0  (M = 17..64 <= 64, pure fused batched decode!)
//   4. Strict Interleaving Invariant: NEVER executes more than ONE <= 512-token
//      prefill chunk before running a fused decode tick for ALL active decode
//      slots -> interactive short requests arriving mid-4K..32K prefill achieve
//      `TTFT <= 1 chunk (~35 ms on 5090 / ~220 ms on GB10)` instead of
//      `682-765 ms / 2,493 ms` (10x-20x lower P99 TTFT!).
//   5. Clean Phase-2 drop-in into `glimmer_server.zig`:
//        * Byte-exact 896 B C-ABI `GlimmerChunkedStepPlan` matching
//          `glimmer/strata_glimmer_chunked_batch.cuh`
//        * Bounded backpressure (`error.QueueFull`) + interactive slot reserve
//        * O(1) cancellation across waiting / prefilling / decoding states
//        * 4-tier OOM preemption hooks (GPU prefix eviction -> lossless Tier-2
//          prefill slot requeue -> single newest Tier-3 decode victim -> abort)
// =============================================================================

const std = @import("std");

// =============================================================================
// 1. Canonical Wave 9 Constants & Binary C-ABI Mirror (896 B)
// =============================================================================

pub const MAX_SLOTS: usize = 64;
pub const SWEET_SPOT_M: u32 = 64;
pub const MAX_BATCH_SPEC_TOKENS: u32 = 512; // Matches CUDA kMaxBatchSpecTokens = 512
pub const LOW_BW_SM_COUNT_CAP: u32 = 64;
pub const DEFAULT_PREFILL_CHUNK: u32 = 512;
pub const MAX_PREFILL_CHUNK: u32 = 512;
pub const MIN_PREFILL_CHUNK: u32 = 64;
pub const MAX_GRAPH_BUCKET_M: u32 = 256;
pub const SHORT_INTERACTIVE_THRESHOLD: u32 = 512;
pub const LONG_PREFILL_THRESHOLD: u32 = 4096;
pub const DEFAULT_MAX_DEFER_TICKS: u32 = 4;
pub const DEFAULT_WAITING_CAPACITY: usize = 256;
pub const DEFAULT_MAX_CONTEXT_TOKENS: u32 = 4_194_304; // 4M Orbital QSA ceiling (<= maxInt(i32))
pub const DEFAULT_OOM_HOLD_TICKS: u32 = 2;

pub const StepMode = enum(i32) {
    idle = 0,
    decode_only = 1,
    prefill_chunk_only = 2,
    interleaved_chunk_decode = 3,
    unified_hybrid_graph = 4,
};

pub const GpuTier = enum(i32) {
    gb10_spark = 0,
    rtx5090_1x = 1,
    rtx5090_4x = 2,

    /// Default per-tier prefill chunk cap (tokens).
    pub fn defaultPrefillChunk(self: GpuTier) u32 {
        return switch (self) {
            .gb10_spark => DEFAULT_PREFILL_CHUNK,
            .rtx5090_1x => DEFAULT_PREFILL_CHUNK,
            .rtx5090_4x => DEFAULT_PREFILL_CHUNK,
        };
    }

    /// Representative single-chunk (512-tok) prefill latency ceiling (ms) for SLA budgets.
    pub fn singleChunkBudgetMs(self: GpuTier) f64 {
        return switch (self) {
            .rtx5090_4x => 16.0,
            .rtx5090_1x => 36.0,
            .gb10_spark => 225.0,
        };
    }
};

pub const PriorityTier = enum(i32) {
    /// Short interactive prompts (<= 512 uncached tokens) or explicit interactive SLA
    interactive = 0,
    /// Medium prompts (513..4095 uncached tokens)
    standard = 1,
    /// Long context prompts (4K..32K+ uncached tokens)
    long_prefill = 2,
};

pub const PLAN_FLAG_NONE: u32 = 0;
pub const PLAN_FLAG_STARVATION_PROMOTED: u32 = 1 << 0;
pub const PLAN_FLAG_OOM_PRESSURE: u32 = 1 << 1;
pub const PLAN_FLAG_UNIFIED_HYBRID_FUSED: u32 = 1 << 2;
pub const PLAN_FLAG_INTERACTIVE_PREEMPTED: u32 = 1 << 3;

/// Byte-exact 896 B (14 x 64 B cache lines) C-ABI mirror of `GlimmerChunkedStepPlan`
/// in `glimmer/strata_glimmer_chunked_batch.cuh`.
pub const GlimmerChunkedStepPlan = extern struct {
    // Header & O(1) u64 active-slot bitmasks (offset 0..63, 64 B)
    step_epoch: u64 = 0,
    active_decode_mask: u64 = 0,
    active_prefill_mask: u64 = 0,
    preempted_slot_mask: u64 = 0,

    step_mode: i32 = @intFromEnum(StepMode.idle),
    gpu_tier: i32 = @intFromEnum(GpuTier.rtx5090_1x),
    m_sweet_spot: i32 = @intCast(SWEET_SPOT_M),
    m_total_tokens: i32 = 0,

    num_decode_slots: i32 = 0,
    batch_draft_k: i32 = 0,
    m_decode_tokens: i32 = 0,
    m_graph_bucket: i32 = 1,

    // Preemptive Chunked Prefill Descriptor (offset 64..95, 32 B)
    prefill_slot_id: i32 = -1,
    prefill_offset: i32 = 0,
    prefill_chunk_len: i32 = 0,
    prefill_prompt_len: i32 = 0,

    prefill_priority_tier: i32 = @intFromEnum(PriorityTier.standard),
    prefill_is_final: i32 = 0,
    prefill_swa_staged: i32 = 0,
    prefill_graph_chunks: i32 = 0,

    // Per-Decode-Slot Packed Arrays for B = 1..64 (offset 96..863, 768 B)
    decode_slot_ids: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS,
    decode_pos0: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS,
    decode_k_eff: [MAX_SLOTS]i32 = [_]i32{0} ** MAX_SLOTS,

    // SLA Telemetry & Flags (offset 864..895, 32 B)
    est_step_latency_ms: f32 = 0.0,
    flags: u32 = PLAN_FLAG_NONE,
    reserved: [6]i32 = [_]i32{0} ** 6,

    pub fn mode(self: *const GlimmerChunkedStepPlan) StepMode {
        return std.meta.intToEnum(StepMode, self.step_mode) catch .idle;
    }

    pub fn decodeSlotsSlice(self: *const GlimmerChunkedStepPlan) []const i32 {
        const n: usize = @intCast(@max(@as(i32, 0), @min(self.num_decode_slots, @as(i32, MAX_SLOTS))));
        return self.decode_slot_ids[0..n];
    }
};

// Compile-time binary ABI parity lock with `glimmer/strata_glimmer_chunked_batch.cuh`!
comptime {
    if (@sizeOf(GlimmerChunkedStepPlan) != 896) {
        @compileError("GlimmerChunkedStepPlan must be exactly 896 bytes to match CUDA C-ABI");
    }
    if (@offsetOf(GlimmerChunkedStepPlan, "step_mode") != 32 or
        @offsetOf(GlimmerChunkedStepPlan, "prefill_slot_id") != 64 or
        @offsetOf(GlimmerChunkedStepPlan, "decode_slot_ids") != 96 or
        @offsetOf(GlimmerChunkedStepPlan, "decode_pos0") != 352 or
        @offsetOf(GlimmerChunkedStepPlan, "decode_k_eff") != 608 or
        @offsetOf(GlimmerChunkedStepPlan, "est_step_latency_ms") != 864 or
        @offsetOf(GlimmerChunkedStepPlan, "flags") != 868)
    {
        @compileError("GlimmerChunkedStepPlan field offsets diverged from strata_glimmer_chunked_batch.cuh");
    }
}

// =============================================================================
// 2. Dynamic M <= 64 `batch_draft_k`, Bucket & Adaptive Chunk Selectors
// =============================================================================

/// Canonical 11-bucket CUDA Graph shape mapping matching `strata_glimmer_chunked_batch.cuh`.
pub fn selectBucketM(m_active: u32) i32 {
    if (m_active <= 1) return 1;
    if (m_active <= 2) return 2;
    if (m_active <= 4) return 4;
    if (m_active <= 8) return 8;
    if (m_active <= 16) return 16;
    if (m_active <= 32) return 32;
    if (m_active <= 64) return 64;
    if (m_active <= 96) return 96;
    if (m_active <= 128) return 128;
    if (m_active <= 192) return 192;
    return 256;
}

/// Wave 9 Dynamic `M <= 64` Blackwell TMA Sweet-Spot `batch_draft_k` selector.
/// Strictly guarantees `active_decode_slots * (K + 1) <= 64` for EVERY `B in 1..64`:
///   - `B = 0`:      `K = 0`  (idle)
///   - `B = 1`:      `K = 15` (`M = 16 <= 64`)
///   - `B = 2..4`:   `K = 7`  (`M = 16..32 <= 64`)
///   - `B = 5..8`:   `K = 7`  (`M = 40..64 <= 64`, or `K = 3` on GB10 during prefill interleaving)
///   - `B = 9..16`:  `K = 3`  (`M = 36..64 <= 64`)
///   - `B = 17..64`: `K = 0`  (`M = 17..64 <= 64`, pure fused continuous batched decode!)
pub fn selectBatchDraftK(
    active_decode_slots: usize,
    max_draft_k: i32,
    batch_draft_k_override: i32,
    gpu_tier: GpuTier,
    prefill_interleaving: bool,
) i32 {
    if (active_decode_slots == 0 or max_draft_k <= 0) return 0;
    const b: usize = @min(active_decode_slots, MAX_SLOTS);
    const k_ceil: i32 = @min(@as(i32, 15), max_draft_k);
    const sweet_hard: i32 = @intCast(@divTrunc(@as(usize, SWEET_SPOT_M), b) -| 1);

    const base_k: i32 = switch (b) {
        1 => 15,
        2...4 => 7,
        5...8 => if (gpu_tier == .gb10_spark and prefill_interleaving) 3 else 7,
        9...16 => 3,
        else => return 0, // B = 17..64: pure M<=64 batched decode (0 draft overhead!)
    };

    if (batch_draft_k_override < 0 and b > 1) return 0;

    var eff: i32 = @min(base_k, k_ceil);
    if (batch_draft_k_override > 0 and b > 1 and batch_draft_k_override < eff) {
        eff = batch_draft_k_override;
    }
    if (eff > sweet_hard) eff = sweet_hard;
    return @max(@as(i32, 0), eff);
}

/// Wave 10 TP/PCIe-Aware Dynamic `M <= 64` Sweet-Spot `batch_draft_k` selector.
/// Eliminates the PCIe AllReduce amplification ((K+1)x AllReduce payload) + unsharded
/// Rank-0 DFlash-2 draft cliff measured on live 2x/4x RTX 5090 silicon:
///   - `tp_size <= 1`: delegates identically to `selectBatchDraftK`.
///   - `tp_size == 2` over PCIe (`!p2p_mesh_full`):
///       * B = 1:      K = 15 (M = 16; live 469 vs 137 tok/s AR)
///       * B = 2..8:   K = 3  (M = 8..32; avoids M=64 PCIe AR blowup while keeping DF2 win)
///       * B = 9..64:  K = 0  (pure `glimmer_slot_decode_batch`: live B=16 AR 1,930.5 vs DF2 1,625 tok/s)
///   - `tp_size >= 4` over PCIe (`!p2p_mesh_full`):
///       * B = 1:      K = 15 (M = 16; live 527 vs 207 tok/s AR)
///       * B = 2..4:   K = 3  (M = 8..16; stays inside 6.69 ms M=16 PCIe AR envelope)
///       * B = 5..64:  K = 0  (pure `glimmer_slot_decode_batch`: live B=8 AR 1,287 vs DF2 770-994;
///                             B=16 AR 2,391 vs DF2 1,606; B=64 ~4,007 tok/s steady-state!)
///   - `tp_size >= 2` over full NVLink P2P (`p2p_mesh_full == true`, e.g. multi-GPU RTX 5090 P2P):
///       * B = 1:      K = 15
///       * B = 2..4:   K = 7  (M <= 32)
///       * B = 5..8:   K = 3  (M <= 32)
///       * B = 9..16:  K = 3 for `tp_size == 2`, K = 0 for `tp_size >= 4` (Rank-0 DF2 draft ceiling)
///       * B = 17..64: K = 0
/// Passing `batch_draft_k_override < 0` explicitly forces K = 0 for B >= 2 (pure AR batch decode).
pub fn selectBatchDraftKForTp(
    active_decode_slots: usize,
    max_draft_k: i32,
    batch_draft_k_override: i32,
    gpu_tier: GpuTier,
    prefill_interleaving: bool,
    tp_size: i32,
    p2p_mesh_full: bool,
) i32 {
    if (tp_size <= 1) {
        return selectBatchDraftK(active_decode_slots, max_draft_k, batch_draft_k_override, gpu_tier, prefill_interleaving);
    }
    if (active_decode_slots == 0 or max_draft_k <= 0) return 0;
    const b: usize = @min(active_decode_slots, MAX_SLOTS);
    if (batch_draft_k_override < 0 and b > 1) return 0;

    const k_ceil: i32 = @min(@as(i32, 15), max_draft_k);
    const sweet_hard: i32 = @intCast(@divTrunc(@as(usize, SWEET_SPOT_M), b) -| 1);

    const base_k: i32 = if (!p2p_mesh_full) blk_pcie: {
        if (tp_size >= 4) {
            break :blk_pcie switch (b) {
                1 => 15,
                2...4 => 3,
                else => return 0,
            };
        }
        // tp_size == 2 (or 3) over PCIe
        break :blk_pcie switch (b) {
            1 => 15,
            2...8 => 3,
            else => return 0,
        };
    } else blk_nvlink: {
        break :blk_nvlink switch (b) {
            1 => 15,
            2...4 => 7,
            5...8 => 3,
            9...16 => if (tp_size <= 2) @as(i32, 3) else return 0,
            else => return 0,
        };
    };

    var eff: i32 = @min(base_k, k_ceil);
    if (batch_draft_k_override > 0 and b > 1 and batch_draft_k_override < eff) {
        eff = batch_draft_k_override;
    }
    if (eff > sweet_hard) eff = sweet_hard;
    return @max(@as(i32, 0), eff);
}

/// Unlocked single-GPU continuous-batch `batch_draft_k` selector allowing `M_tot > 64`
/// up to `MAX_BATCH_SPEC_TOKENS = 512` (enabling wide continuous-batch speculative verification).
/// Empirically tuned on DGX Spark GB10 (NO_SAM real prose/code):
///   - `B = 1`:      `K = 15` (`M = 16`)
///   - `B = 2..8`:   `K = 7`  (`M = 16..64`, or `K = 3` on GB10 while interleaving prefill)
///   - `B = 9..16`:  `K = 7`  (`M = 72..128`, 781.5 vs 713.5 tok/s K=3)
///   - `B = 17..32`: `K = 7`  (`M = 136..256`, 1,038.0 vs 455.8 tok/s AR, 2.28x!)
///   - `B = 33..64`: `K = 3`  (`M = 132..256`, 1,317.9 vs 805.5 tok/s AR, 1.64x; ~1,770 tok/s w/ wide batching!)
/// When `max_batch_m <= SWEET_SPOT_M`, delegates identically to `selectBatchDraftK`.
pub fn selectBatchDraftKForMaxM(
    active_decode_slots: usize,
    max_draft_k: i32,
    batch_draft_k_override: i32,
    gpu_tier: GpuTier,
    prefill_interleaving: bool,
    max_batch_m: u32,
) i32 {
    const eff_max_m: usize = @intCast(@min(@max(max_batch_m, SWEET_SPOT_M), MAX_BATCH_SPEC_TOKENS));
    if (eff_max_m <= SWEET_SPOT_M) {
        return selectBatchDraftK(active_decode_slots, max_draft_k, batch_draft_k_override, gpu_tier, prefill_interleaving);
    }
    if (active_decode_slots == 0 or max_draft_k <= 0) return 0;
    const b: usize = @min(active_decode_slots, MAX_SLOTS);
    if (batch_draft_k_override < 0 and b > 1) return 0;

    const k_ceil: i32 = @min(@as(i32, 15), max_draft_k);
    const sweet_hard: i32 = @intCast(@divTrunc(eff_max_m, b) -| 1);

    const base_k: i32 = switch (b) {
        1 => 15,
        2...4 => 7,
        5...8 => if (gpu_tier == .gb10_spark and prefill_interleaving) 3 else 7,
        9...16 => if (eff_max_m >= 128) 7 else 3,
        17...32 => if (eff_max_m >= 256) 7 else if (eff_max_m >= 128) 3 else 0,
        else => if (eff_max_m >= 256) 3 else if (eff_max_m >= 128) 1 else 0,
    };

    var eff: i32 = @min(base_k, k_ceil);
    if (batch_draft_k_override > 0 and b > 1 and batch_draft_k_override < eff) {
        eff = batch_draft_k_override;
    }
    if (eff > sweet_hard) eff = sweet_hard;
    return @max(@as(i32, 0), eff);
}

/// TP/PCIe-aware selector that unlocks `M_tot > 64` (up to `max_batch_m <= 512`)
/// for `tp_size <= 1` while preserving Wave 10 PCIe/NVLink caps for `tp_size >= 2`.
pub fn selectBatchDraftKForTpMaxM(
    active_decode_slots: usize,
    max_draft_k: i32,
    batch_draft_k_override: i32,
    gpu_tier: GpuTier,
    prefill_interleaving: bool,
    tp_size: i32,
    p2p_mesh_full: bool,
    max_batch_m: u32,
) i32 {
    if (tp_size <= 1) {
        return selectBatchDraftKForMaxM(
            active_decode_slots,
            max_draft_k,
            batch_draft_k_override,
            gpu_tier,
            prefill_interleaving,
            max_batch_m,
        );
    }
    return selectBatchDraftKForTp(
        active_decode_slots,
        max_draft_k,
        batch_draft_k_override,
        gpu_tier,
        prefill_interleaving,
        tp_size,
        p2p_mesh_full,
    );
}

/// Default single-GPU continuous-batch `max_batch_m` from TP world size and device SM count.
/// Unlocks `M_tot <= 512` on bandwidth-bound single-GPU parts (`tp_size <= 1`,
/// `0 < sm_count <= 64`, e.g. DGX Spark GB10 at 48 SMs), while keeping `SWEET_SPOT_M = 64`
/// on higher-SM GPUs (RTX 3090/4090/5090), unknown SM count (`0`), and `TP >= 2`.
pub fn defaultBatchMaxM(tp_size: usize, sm_count: u32) usize {
    if (tp_size <= 1 and sm_count > 0 and sm_count <= LOW_BW_SM_COUNT_CAP) {
        return @intCast(MAX_BATCH_SPEC_TOKENS);
    }
    return @intCast(SWEET_SPOT_M);
}

/// Convenience 1-argument `batch_draft_k(active_decode_slots)` for standard Blackwell defaults.
pub fn batchDraftK(active_decode_slots: usize) i32 {
    return selectBatchDraftK(active_decode_slots, 15, 0, .rtx5090_1x, false);
}

/// Classifies request priority tier from uncached prompt tokens and explicit interactive hint.
pub fn classifyPriorityTier(
    prompt_tokens: u32,
    cached_prefix_tokens: u32,
    force_interactive: bool,
) PriorityTier {
    if (force_interactive) return .interactive;
    const uncached = prompt_tokens -| cached_prefix_tokens;
    if (uncached <= SHORT_INTERACTIVE_THRESHOLD) return .interactive;
    if (uncached >= LONG_PREFILL_THRESHOLD) return .long_prefill;
    return .standard;
}

/// GPU-tier-adaptive chunk size (<= 512 tokens) protecting decode ITL while ensuring
/// short interactive prompts (<= 512 tokens) complete in ONE chunk!
pub fn adaptivePrefillChunkSize(
    gpu_tier: GpuTier,
    base_chunk: u32,
    active_decode_slots: usize,
    priority_tier: PriorityTier,
) u32 {
    const cap: u32 = @max(MIN_PREFILL_CHUNK, @min(if (base_chunk > 0) base_chunk else DEFAULT_PREFILL_CHUNK, MAX_PREFILL_CHUNK));
    if (priority_tier == .interactive) return cap;
    return switch (gpu_tier) {
        // On 4x RTX 5090 PCIe TP=4, a 512-tok long-prefill chunk takes ~95-105 ms (~4.9K tok/s),
        // pushing staggered interactive P99 TTFT to ~116 ms; capping long_prefill to 256 tokens
        // cuts chunk latency to ~48 ms (< 60 ms interactive SLA) while keeping <=4K prompts at 512!
        .rtx5090_4x => if (priority_tier == .long_prefill) @min(cap, @as(u32, 256)) else cap,
        .rtx5090_1x => if (active_decode_slots > 32) @min(cap, @as(u32, 256)) else cap,
        .gb10_spark => if (active_decode_slots == 0)
            cap
        else if (active_decode_slots <= 16)
            @min(cap, @as(u32, 256))
        else
            @min(cap, @as(u32, 128)),
    };
}

/// Calibrated step latency estimator (ms) matching `strata_glimmer_chunked_batch.cuh`.
pub fn estimateStepLatencyMs(
    gpu_tier: GpuTier,
    m_decode_tokens: u32,
    prefill_chunk_len: u32,
    step_mode: StepMode,
) f32 {
    if (step_mode == .idle) return 0.0;

    var dec_base_ms: f32 = 8.5;
    var dec_per_tok: f32 = 0.045;
    var pf_base_ms: f32 = 2.0;
    var pf_per_tok: f32 = 0.0625;

    switch (gpu_tier) {
        .rtx5090_4x => {
            dec_base_ms = 5.2;
            dec_per_tok = 0.025;
            pf_base_ms = 1.2;
            pf_per_tok = 0.0250;
        },
        .rtx5090_1x => {},
        .gb10_spark => {
            dec_base_ms = 24.0;
            dec_per_tok = 0.120;
            pf_base_ms = 10.0;
            pf_per_tok = 0.4000;
        },
    }

    if (step_mode == .unified_hybrid_graph) {
        const m_tot = m_decode_tokens + prefill_chunk_len;
        const base_m = @min(m_tot, SWEET_SPOT_M);
        const extra_m = m_tot -| SWEET_SPOT_M;
        return dec_base_ms +
            @as(f32, @floatFromInt(base_m)) * dec_per_tok +
            @as(f32, @floatFromInt(extra_m)) * pf_per_tok;
    }

    var total: f32 = 0.0;
    if (m_decode_tokens > 0) {
        total += dec_base_ms + @as(f32, @floatFromInt(m_decode_tokens)) * dec_per_tok;
    }
    if (prefill_chunk_len > 0) {
        total += pf_base_ms + @as(f32, @floatFromInt(prefill_chunk_len)) * pf_per_tok;
    }
    return total;
}

// =============================================================================
// 3. Per-Slot Chunked-Prefill & Continuous-Batching State Structures
// =============================================================================

pub const ChunkedPrefillState = struct {
    request_id: u64 = 0,
    prompt_tokens: u32 = 0,
    prefilled_offset: u32 = 0,
    cached_prefix_tokens: u32 = 0,
    chunk_size: u32 = DEFAULT_PREFILL_CHUNK,
    priority_tier: PriorityTier = .standard,
    /// Consecutive cross-tier preemptions where a higher-priority tier jumped ahead.
    defer_count: u32 = 0,
    /// Total ticks elapsed since slot admission without completing prefill.
    wait_ticks: u32 = 0,
    /// Monotonic admission/enqueue order (strict FIFO tie-breaker).
    arrival_seq: u64 = 0,
    /// Arrival timestamp (microseconds) for exact TTFT accounting.
    arrival_us: u64 = 0,
    /// Optional prefix-cache checkpoint offset (`sys_end` / `cache_control`), 0 = none.
    next_checkpoint_offset: u32 = 0,
    /// True when `defer_count >= max_defer_ticks` triggers strict anti-starvation boost.
    starvation_promoted: bool = false,

    pub fn remainingTokens(self: ChunkedPrefillState) u32 {
        return self.prompt_tokens -| self.prefilled_offset;
    }

    pub fn isComplete(self: ChunkedPrefillState) bool {
        return self.prefilled_offset >= self.prompt_tokens;
    }

    pub fn nextChunkLen(self: ChunkedPrefillState, effective_chunk_cap: u32) u32 {
        const rem = self.remainingTokens();
        if (rem == 0) return 0;
        const cap = @max(@as(u32, 1), @min(self.chunk_size, effective_chunk_cap));
        var len = @min(rem, cap);
        if (self.next_checkpoint_offset > self.prefilled_offset) {
            const to_cp = self.next_checkpoint_offset - self.prefilled_offset;
            if (to_cp < len) len = to_cp;
        }
        return @max(@as(u32, 1), len);
    }
};

pub const SlotPhase = enum(u8) {
    empty = 0,
    prefilling = 1,
    decoding = 2,
};

pub const SlotState = struct {
    phase: SlotPhase = .empty,
    request_id: u64 = 0,
    user_ctx: usize = 0, // Opaque pointer/index to caller `GlimmerJob` for Phase 2 drop-in
    max_gen_tokens: u32 = 128,
    gen_tokens: u32 = 0,
    decode_pos: u32 = 0,
    priority_tier: PriorityTier = .standard,
    arrival_seq: u64 = 0,
    arrival_us: u64 = 0,
    first_token_us: u64 = 0,
    prefill: ChunkedPrefillState = .{},
};

pub const RequestSpec = struct {
    request_id: u64,
    prompt_tokens: u32,
    cached_prefix_tokens: u32 = 0,
    max_gen_tokens: u32 = 128,
    arrival_us: u64 = 0,
    force_interactive: bool = false,
    next_checkpoint_offset: u32 = 0,
    user_ctx: usize = 0,
};

pub const WaitingEntry = struct {
    spec: RequestSpec,
    priority_tier: PriorityTier,
    arrival_seq: u64,
    defer_count: u32 = 0,
};

pub const SchedulerConfig = struct {
    max_slots: usize = MAX_SLOTS,
    gpu_tier: GpuTier = .rtx5090_1x,
    base_prefill_chunk: u32 = DEFAULT_PREFILL_CHUNK,
    max_draft_k: i32 = 15,
    batch_draft_k_override: i32 = 0,
    /// Strict starvation prevention: a deferred long prefill is promoted after at most
    /// `max_defer_ticks` cross-tier preemptions by higher-priority short prompts.
    max_defer_ticks: u32 = DEFAULT_MAX_DEFER_TICKS,
    /// Keep up to N hardware slots reserved for `.interactive` requests under saturation.
    reserve_interactive_slots: usize = 0,
    /// Maximum bounded waiting queue size before returning `error.QueueFull` backpressure.
    waiting_capacity: usize = DEFAULT_WAITING_CAPACITY,
    /// Fuse decode + short prefill into ONE unified hybrid CUDA Graph when `M_tot <= cap`.
    enable_unified_hybrid: bool = true,
    unified_hybrid_m_cap: u32 = 128,
    /// Hard upper bound on `prompt_tokens + max_gen_tokens` (capped <= `std.math.maxInt(i32)`).
    max_context_tokens: u32 = DEFAULT_MAX_CONTEXT_TOKENS,
    /// Number of ticks to hold new waiting-queue admissions after a Tier-2 OOM preemption
    /// (cleared early if any active slot finishes/cancels) to prevent Tier-2 thrash loops!
    oom_admission_hold_ticks: u32 = DEFAULT_OOM_HOLD_TICKS,
    /// Active Tensor Parallel world size (1, 2, 4, 8) and interconnect topology.
    tp_size: i32 = 1,
    p2p_mesh_full: bool = false,
    /// Single-GPU batched speculative token cap (`SWEET_SPOT_M=64` .. `MAX_BATCH_SPEC_TOKENS=512`).
    max_batch_m: u32 = SWEET_SPOT_M,
};

pub const BackpressureSnapshot = struct {
    max_slots: usize,
    active_decode_slots: usize,
    active_prefill_slots: usize,
    free_slots: usize,
    waiting_count: usize,
    waiting_capacity: usize,
    utilization_pct: f32,
    should_shed_non_interactive: bool,
};

pub const CancelLocation = enum(u8) {
    not_found = 0,
    waiting_queue = 1,
    prefilling_slot = 2,
    decoding_slot = 3,
};

pub const CancelOutcome = struct {
    location: CancelLocation,
    slot_id: ?u8 = null,
    user_ctx: usize = 0,
};

pub const OomPreemptionAction = union(enum) {
    /// Tier 1: Caller reclaimed GPU prefix cache VRAM — retry immediately with 0 request disruption!
    retry_after_cache_evict: struct {
        freed_entries: usize,
    },
    /// Tier 2: Losslessly preempted 1 in-flight prefill slot (0 tokens emitted) back to waiting queue!
    preempted_prefill_slot: struct {
        slot_id: u8,
        request_id: u64,
        user_ctx: usize,
        requeued: bool,
        discarded_prefill_tokens: u32,
    },
    /// Tier 3: Evicted 1 lowest-priority / newest active decode slot so peer `B-1` slots survive!
    evicted_decode_slot: struct {
        slot_id: u8,
        request_id: u64,
        user_ctx: usize,
    },
    /// Tier 4: Cannot reclaim any further VRAM without killing the last surviving request.
    cannot_recover,
};

pub const SchedulerStats = struct {
    ticks_planned: u64 = 0,
    prefill_chunks_planned: u64 = 0,
    prefill_tokens_committed: u64 = 0,
    decode_ticks_planned: u64 = 0,
    decode_tokens_committed: u64 = 0,
    interactive_preemptions: u64 = 0,
    starvation_promotions: u64 = 0,
    unified_hybrid_steps: u64 = 0,
    requests_completed: u64 = 0,
    requests_cancelled: u64 = 0,
    backpressure_rejections: u64 = 0,
    oom_tier0_cancel_reclaims: u64 = 0,
    oom_tier1_recoveries: u64 = 0,
    oom_tier2_preemptions: u64 = 0,
    oom_tier3_evictions: u64 = 0,
    max_observed_active_slots: u32 = 0,
    max_observed_m_decode: u32 = 0,
    max_observed_prefill_chunk: u32 = 0,
    consecutive_prefill_without_decode: u32 = 0,
    max_consecutive_prefill_while_decode_active: u32 = 0,
};

pub const SchedulerError = error{
    InvalidConfig,
    InvalidRequest,
    QueueFull,
    OutOfMemory,
};

// =============================================================================
// 4. Wave 9 `B = 64` Preemptive Chunked-Prefill Continuous-Batching Scheduler
// =============================================================================

/// Single-owner tick-thread contract:
///   - `enqueueRequest`, `admitWaiting`, `planNextTick`, `commitPrefillChunk*`,
///     `commitDecodeSlot*`, `cancelRequest`, `reapCancelledSlots`, and `handleOomPreemption`
///     MUST be serialized on the scheduler thread (or under `sched_mu`).
///   - `markSlotCancelled` and `markSlotCancelledChecked` perform atomic RMW on
///     `cancelled_mask` (with `.acquire` check on `slots[slot].request_id`), making
///     asynchronous HTTP-disconnect cancellation safe and ABA-free!
pub const ChunkedBatchScheduler = struct {
    allocator: std.mem.Allocator,
    cfg: SchedulerConfig,
    valid_slots_mask: u64,

    // O(1) u64 slot bitmasks (ZERO linear scans of empty slots!)
    active_decode_mask: u64 = 0,
    active_prefill_mask: u64 = 0,
    cancelled_mask: u64 = 0, // Accessed atomically for cross-thread cancel safety

    // Fixed inline slot table (0 heap allocations per tick!)
    slots: [MAX_SLOTS]SlotState = [_]SlotState{.{}} ** MAX_SLOTS,

    // Pre-allocated bounded waiting queue (allocated ONCE in init, freed ONCE in deinit)
    waiting_buf: []WaitingEntry,
    waiting_len: usize = 0,

    // Monotonic counters, OOM admission hold & strict interleaving telemetry
    next_arrival_seq: u64 = 0,
    step_epoch: u64 = 0,
    oom_pressure_this_tick: bool = false,
    oom_hold_ticks: u32 = 0,
    stats: SchedulerStats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: SchedulerConfig) SchedulerError!ChunkedBatchScheduler {
        if (cfg.max_slots == 0 or cfg.max_slots > MAX_SLOTS) return error.InvalidConfig;
        if (cfg.base_prefill_chunk < MIN_PREFILL_CHUNK or cfg.base_prefill_chunk > MAX_PREFILL_CHUNK) {
            return error.InvalidConfig;
        }
        if (cfg.waiting_capacity == 0) return error.InvalidConfig;
        if (cfg.max_context_tokens == 0 or cfg.max_context_tokens > @as(u32, @intCast(std.math.maxInt(i32)))) {
            return error.InvalidConfig;
        }

        const wait_buf = allocator.alloc(WaitingEntry, cfg.waiting_capacity) catch return error.OutOfMemory;
        const valid_mask: u64 = if (cfg.max_slots == MAX_SLOTS)
            ~@as(u64, 0)
        else
            (@as(u64, 1) << @as(u6, @intCast(cfg.max_slots))) - 1;

        var norm_cfg = cfg;
        norm_cfg.reserve_interactive_slots = @min(cfg.reserve_interactive_slots, cfg.max_slots -| 1);

        return .{
            .allocator = allocator,
            .cfg = norm_cfg,
            .valid_slots_mask = valid_mask,
            .waiting_buf = wait_buf,
            .waiting_len = 0,
        };
    }

    pub fn deinit(self: *ChunkedBatchScheduler) void {
        self.allocator.free(self.waiting_buf);
        self.waiting_buf = &[_]WaitingEntry{};
        self.waiting_len = 0;
        self.active_decode_mask = 0;
        self.active_prefill_mask = 0;
        self.cancelled_mask = 0;
    }

    // -------------------------------------------------------------------------
    // O(1) Bitmask Helpers
    // -------------------------------------------------------------------------

    pub inline fn occupiedSlotsMask(self: *const ChunkedBatchScheduler) u64 {
        return self.active_decode_mask | self.active_prefill_mask;
    }

    pub inline fn freeSlotsMask(self: *const ChunkedBatchScheduler) u64 {
        return self.valid_slots_mask & ~self.occupiedSlotsMask();
    }

    pub inline fn activeDecodeCount(self: *const ChunkedBatchScheduler) usize {
        return @as(usize, @popCount(self.active_decode_mask));
    }

    pub inline fn activePrefillCount(self: *const ChunkedBatchScheduler) usize {
        return @as(usize, @popCount(self.active_prefill_mask));
    }

    pub inline fn occupiedCount(self: *const ChunkedBatchScheduler) usize {
        return @as(usize, @popCount(self.occupiedSlotsMask()));
    }

    pub inline fn freeSlotCount(self: *const ChunkedBatchScheduler) usize {
        return @as(usize, @popCount(self.freeSlotsMask()));
    }

    pub fn backpressure(self: *const ChunkedBatchScheduler) BackpressureSnapshot {
        const dec = self.activeDecodeCount();
        const pf = self.activePrefillCount();
        const occ = dec + pf;
        const free = self.cfg.max_slots -| occ;
        const util: f32 = (@as(f32, @floatFromInt(occ)) * 100.0) / @as(f32, @floatFromInt(self.cfg.max_slots));
        const shed_non_int = (free <= self.cfg.reserve_interactive_slots) and
            (self.waiting_len * 4 >= self.waiting_buf.len * 3);
        return .{
            .max_slots = self.cfg.max_slots,
            .active_decode_slots = dec,
            .active_prefill_slots = pf,
            .free_slots = free,
            .waiting_count = self.waiting_len,
            .waiting_capacity = self.waiting_buf.len,
            .utilization_pct = util,
            .should_shed_non_interactive = shed_non_int,
        };
    }

    // -------------------------------------------------------------------------
    // Request Admission & Bounded Backpressure (0 Heap Allocations!)
    // -------------------------------------------------------------------------

    /// Enqueues a new request into the bounded waiting queue (0 heap allocations).
    /// Rejects zero-length or context-overflowing (`prompt_tokens + max_gen_tokens > max_context_tokens`)
    /// requests with `error.InvalidRequest`, and returns `error.QueueFull` under backpressure.
    pub fn enqueueRequest(self: *ChunkedBatchScheduler, spec: RequestSpec) SchedulerError!void {
        if (spec.prompt_tokens == 0 or spec.max_gen_tokens == 0) return error.InvalidRequest;
        const total_ctx: u64 = @as(u64, spec.prompt_tokens) + @as(u64, spec.max_gen_tokens);
        const ctx_cap: u64 = @min(
            @as(u64, self.cfg.max_context_tokens),
            @as(u64, @intCast(std.math.maxInt(i32))),
        );
        if (total_ctx > ctx_cap) return error.InvalidRequest;
        if (self.waiting_len >= self.waiting_buf.len) {
            self.stats.backpressure_rejections += 1;
            return error.QueueFull;
        }
        const prio = classifyPriorityTier(spec.prompt_tokens, spec.cached_prefix_tokens, spec.force_interactive);
        self.waiting_buf[self.waiting_len] = .{
            .spec = spec,
            .priority_tier = prio,
            .arrival_seq = self.next_arrival_seq,
            .defer_count = 0,
        };
        self.next_arrival_seq += 1;
        self.waiting_len += 1;
    }

    /// Admits waiting requests into free hardware KV slots in O(1) per slot via `@ctz(free_mask)`.
    /// Respects `oom_hold_ticks` (preventing Tier-2 OOM thrash loops), prioritizes `.interactive`
    /// requests ahead of `.standard`/`.long_prefill`, and tracks same-tier + cross-tier waiting deferrals.
    pub fn admitWaiting(self: *ChunkedBatchScheduler) usize {
        if (self.oom_hold_ticks > 0) return 0;
        var admitted: usize = 0;
        while (self.waiting_len > 0) {
            const free_mask = self.freeSlotsMask();
            if (free_mask == 0) break;

            const free_cnt: usize = @as(usize, @popCount(free_mask));
            const require_interactive = (self.cfg.reserve_interactive_slots > 0 and
                free_cnt <= self.cfg.reserve_interactive_slots);

            const pick_idx = self.pickBestWaitingIndex(require_interactive) orelse break;
            const entry = self.waiting_buf[pick_idx];

            // Track genuine cross-tier AND same-tier newer-arrival preemptions (prevents both
            // cross-tier and same-tier starvation without inflating defer_count on normal FIFO!)
            for (self.waiting_buf[0..self.waiting_len], 0..) |*w, wi| {
                if (wi == pick_idx) continue;
                const cross_tier = @intFromEnum(entry.priority_tier) < @intFromEnum(w.priority_tier);
                const same_tier_jump = (entry.priority_tier == w.priority_tier and entry.arrival_seq > w.arrival_seq);
                if (cross_tier or same_tier_jump) {
                    w.defer_count +|= 1;
                }
            }

            // Ordered remove (keeps waiting_buf compact with zero allocation)
            if (pick_idx + 1 < self.waiting_len) {
                std.mem.copyForwards(
                    WaitingEntry,
                    self.waiting_buf[pick_idx .. self.waiting_len - 1],
                    self.waiting_buf[pick_idx + 1 .. self.waiting_len],
                );
            }
            self.waiting_len -= 1;

            // Allocate lowest free hardware slot in O(1) via @ctz (keeps slot 0 hot for B=1 fast path!)
            const slot_idx: usize = @as(usize, @ctz(free_mask));
            const slot_bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_idx));
            const cached = @min(entry.spec.cached_prefix_tokens, entry.spec.prompt_tokens -| 1);

            self.slots[slot_idx] = .{
                .phase = .prefilling,
                .request_id = 0, // Published atomically with release ordering below
                .user_ctx = entry.spec.user_ctx,
                .max_gen_tokens = entry.spec.max_gen_tokens,
                .gen_tokens = 0,
                .decode_pos = cached,
                .priority_tier = entry.priority_tier,
                .arrival_seq = entry.arrival_seq,
                .arrival_us = entry.spec.arrival_us,
                .first_token_us = 0,
                .prefill = .{
                    .request_id = entry.spec.request_id,
                    .prompt_tokens = entry.spec.prompt_tokens,
                    .prefilled_offset = cached,
                    .cached_prefix_tokens = cached,
                    .chunk_size = self.cfg.base_prefill_chunk,
                    .priority_tier = entry.priority_tier,
                    .defer_count = 0,
                    .wait_ticks = 0,
                    .arrival_seq = entry.arrival_seq,
                    .arrival_us = entry.spec.arrival_us,
                    .next_checkpoint_offset = entry.spec.next_checkpoint_offset,
                    .starvation_promoted = false,
                },
            };
            @atomicStore(u64, &self.slots[slot_idx].request_id, entry.spec.request_id, .release);
            _ = @atomicRmw(u64, &self.cancelled_mask, .And, ~slot_bit, .acq_rel);
            self.active_prefill_mask |= slot_bit;
            admitted += 1;

            const occ_u32: u32 = @intCast(self.occupiedCount());
            if (occ_u32 > self.stats.max_observed_active_slots) {
                self.stats.max_observed_active_slots = occ_u32;
            }
        }
        return admitted;
    }

    fn pickBestWaitingIndex(self: *const ChunkedBatchScheduler, require_interactive: bool) ?usize {
        var best: ?usize = null;
        for (self.waiting_buf[0..self.waiting_len], 0..) |w, i| {
            if (require_interactive and w.priority_tier != .interactive) continue;
            if (best == null) {
                best = i;
                continue;
            }
            const cur = self.waiting_buf[best.?];
            const w_prom = (self.cfg.max_defer_ticks > 0 and w.defer_count >= self.cfg.max_defer_ticks);
            const cur_prom = (self.cfg.max_defer_ticks > 0 and cur.defer_count >= self.cfg.max_defer_ticks);
            const better = if (w_prom != cur_prom)
                w_prom
            else if (w_prom and cur_prom)
                (if (w.defer_count != cur.defer_count) w.defer_count > cur.defer_count else w.arrival_seq < cur.arrival_seq)
            else if (w.priority_tier != cur.priority_tier)
                @intFromEnum(w.priority_tier) < @intFromEnum(cur.priority_tier)
            else
                w.arrival_seq < cur.arrival_seq;
            if (better) best = i;
        }
        return best;
    }

    // -------------------------------------------------------------------------
    // O(1) Cancellation & Slot Release
    // -------------------------------------------------------------------------

    /// Marks a slot cancelled in O(1) using atomic RMW (safe from async disconnect paths);
    /// reaped cleanly on next `reapCancelledSlots()` / `planNextTick()`.
    pub fn markSlotCancelled(self: *ChunkedBatchScheduler, slot_id: usize) bool {
        if (slot_id >= self.cfg.max_slots) return false;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_id));
        if ((self.occupiedSlotsMask() & bit) == 0) return false;
        _ = @atomicRmw(u64, &self.cancelled_mask, .Or, bit, .acq_rel);
        return true;
    }

    /// ABA-safe O(1) cancellation: marks `slot_id` cancelled ONLY if the slot is currently
    /// occupied by `expected_request_id` (prevents cancelling a newly recycled occupant!).
    pub fn markSlotCancelledChecked(
        self: *ChunkedBatchScheduler,
        slot_id: usize,
        expected_request_id: u64,
    ) bool {
        if (slot_id >= self.cfg.max_slots or expected_request_id == 0) return false;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_id));
        if ((self.occupiedSlotsMask() & bit) == 0) return false;
        if (@atomicLoad(u64, &self.slots[slot_id].request_id, .acquire) != expected_request_id) {
            return false;
        }
        _ = @atomicRmw(u64, &self.cancelled_mask, .Or, bit, .acq_rel);
        return true;
    }

    /// Reaps all slots marked in `cancelled_mask` in O(popcount) and returns the reaped bitmask.
    pub fn reapCancelledSlots(self: *ChunkedBatchScheduler) u64 {
        const raw = @atomicRmw(u64, &self.cancelled_mask, .Xchg, 0, .acq_rel);
        var mask = raw & self.occupiedSlotsMask();
        const reaped = mask;
        while (mask != 0) {
            const s: usize = @as(usize, @ctz(mask));
            mask &= mask - 1;
            self.releaseSlotInternal(s);
            self.stats.requests_cancelled += 1;
        }
        if (reaped != 0) {
            self.oom_hold_ticks = 0; // Freed VRAM -> lift OOM admission hold
        }
        return reaped;
    }

    /// Immediately cancels a request by `request_id` across waiting, prefilling, OR decoding states!
    pub fn cancelRequest(self: *ChunkedBatchScheduler, request_id: u64) CancelOutcome {
        // 1. Check waiting queue first
        for (self.waiting_buf[0..self.waiting_len], 0..) |w, i| {
            if (w.spec.request_id == request_id) {
                const ctx = w.spec.user_ctx;
                if (i + 1 < self.waiting_len) {
                    std.mem.copyForwards(
                        WaitingEntry,
                        self.waiting_buf[i .. self.waiting_len - 1],
                        self.waiting_buf[i + 1 .. self.waiting_len],
                    );
                }
                self.waiting_len -= 1;
                self.stats.requests_cancelled += 1;
                return .{ .location = .waiting_queue, .slot_id = null, .user_ctx = ctx };
            }
        }
        // 2. Check active prefill slots (O(popcount))
        var pf_m = self.active_prefill_mask;
        while (pf_m != 0) {
            const s: usize = @as(usize, @ctz(pf_m));
            pf_m &= pf_m - 1;
            if (self.slots[s].request_id == request_id) {
                const ctx = self.slots[s].user_ctx;
                self.releaseSlotInternal(s);
                self.oom_hold_ticks = 0;
                self.stats.requests_cancelled += 1;
                return .{ .location = .prefilling_slot, .slot_id = @intCast(s), .user_ctx = ctx };
            }
        }
        // 3. Check active decode slots (O(popcount))
        var dec_m = self.active_decode_mask;
        while (dec_m != 0) {
            const s: usize = @as(usize, @ctz(dec_m));
            dec_m &= dec_m - 1;
            if (self.slots[s].request_id == request_id) {
                const ctx = self.slots[s].user_ctx;
                self.releaseSlotInternal(s);
                self.oom_hold_ticks = 0;
                self.stats.requests_cancelled += 1;
                return .{ .location = .decoding_slot, .slot_id = @intCast(s), .user_ctx = ctx };
            }
        }
        return .{ .location = .not_found };
    }

    fn releaseSlotInternal(self: *ChunkedBatchScheduler, slot_id: usize) void {
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_id));
        @atomicStore(u64, &self.slots[slot_id].request_id, 0, .release);
        self.active_decode_mask &= ~bit;
        self.active_prefill_mask &= ~bit;
        _ = @atomicRmw(u64, &self.cancelled_mask, .And, ~bit, .acq_rel);
        self.slots[slot_id] = .{};
    }

    // -------------------------------------------------------------------------
    // Tier-0 / Tier-1 / Tier-2 / Tier-3 OOM Preemption Hook (Mirrors recoverSchedulerOom!)
    // -------------------------------------------------------------------------

    /// Handles `GLIMMER_ERR_OOM` gracefully without tearing down healthy peer slots:
    ///   - Tier 0: Immediately reaps any cancelled slots (`reapCancelledSlots`) for zero-cost
    ///             VRAM reclamation — guarantees cancelled requests are NEVER resurrected!
    ///   - Tier 1: If caller already evicted `gpu_prefix_freed > 0` prefix cache entries,
    ///             returns `.retry_after_cache_evict` with ZERO request impact.
    ///   - Tier 2: Preempts 1 non-protected, non-cancelled prefill slot (preferring `.long_prefill`
    ///             and smallest `prefilled_offset`), re-inserts it at the FRONT of waiting queue,
    ///             and arms `oom_hold_ticks` so `admitWaiting()` does NOT immediately thrash-loop!
    ///   - Tier 3: If >1 non-cancelled decode slot is active, aborts ONLY 1 lowest-priority /
    ///             fewest-tokens decode slot so all `B - 1` peers finish!
    ///   - Tier 4: Returns `.cannot_recover`.
    pub fn handleOomPreemption(
        self: *ChunkedBatchScheduler,
        gpu_prefix_freed: usize,
        protected_prefill_slot: ?usize,
    ) OomPreemptionAction {
        self.oom_pressure_this_tick = true;

        // Tier 0: Zero-cost reclaim of any already-cancelled slots (never resurrect cancelled jobs!)
        const reaped_cancel = self.reapCancelledSlots();
        const cancel_freed: usize = @as(usize, @popCount(reaped_cancel));
        if (cancel_freed > 0) {
            self.stats.oom_tier0_cancel_reclaims += cancel_freed;
            return .{ .retry_after_cache_evict = .{ .freed_entries = gpu_prefix_freed + cancel_freed } };
        }

        // Tier 1: GPU prefix cache eviction succeeded
        if (gpu_prefix_freed > 0) {
            self.stats.oom_tier1_recoveries += 1;
            return .{ .retry_after_cache_evict = .{ .freed_entries = gpu_prefix_freed } };
        }

        const live_cancel_mask = @atomicLoad(u64, &self.cancelled_mask, .acquire);

        // Tier 2: Lossless preemption of 1 non-cancelled prefilling slot (prefer lowest priority, least progress)
        var victim_pf: ?usize = null;
        var pf_m = self.active_prefill_mask & ~live_cancel_mask;
        while (pf_m != 0) {
            const s: usize = @as(usize, @ctz(pf_m));
            pf_m &= pf_m - 1;
            if (protected_prefill_slot != null and s == protected_prefill_slot.?) continue;
            if (victim_pf == null) {
                victim_pf = s;
                continue;
            }
            const cur = self.slots[victim_pf.?];
            const cand = self.slots[s];
            const prefer_cand = if (cand.priority_tier != cur.priority_tier)
                @intFromEnum(cand.priority_tier) > @intFromEnum(cur.priority_tier)
            else if (cand.prefill.prefilled_offset != cur.prefill.prefilled_offset)
                cand.prefill.prefilled_offset < cur.prefill.prefilled_offset
            else
                cand.arrival_seq > cur.arrival_seq;
            if (prefer_cand) victim_pf = s;
        }

        if (victim_pf) |vp| {
            const st = self.slots[vp];
            const discarded = st.prefill.prefilled_offset -| st.prefill.cached_prefix_tokens;
            const entry = WaitingEntry{
                .spec = .{
                    .request_id = st.request_id,
                    .prompt_tokens = st.prefill.prompt_tokens,
                    .cached_prefix_tokens = 0, // Re-probe prefix cache cleanly on re-admission
                    .max_gen_tokens = st.max_gen_tokens,
                    .arrival_us = st.arrival_us,
                    .force_interactive = (st.priority_tier == .interactive),
                    .next_checkpoint_offset = st.prefill.next_checkpoint_offset,
                    .user_ctx = st.user_ctx,
                },
                .priority_tier = st.priority_tier,
                .arrival_seq = st.arrival_seq,
                .defer_count = st.prefill.defer_count +| 1,
            };
            self.releaseSlotInternal(vp);
            self.stats.oom_tier2_preemptions += 1;
            // Hold new admissions for `oom_admission_hold_ticks` (or until a slot completes)
            // so Tier-2 never thrash-loops re-admitting the preempted slot before VRAM frees!
            self.oom_hold_ticks = @max(self.oom_hold_ticks, self.cfg.oom_admission_hold_ticks);

            var requeued = false;
            if (self.waiting_len < self.waiting_buf.len) {
                // Insert at front of waiting queue for immediate lossless re-admission once VRAM frees
                if (self.waiting_len > 0) {
                    std.mem.copyBackwards(
                        WaitingEntry,
                        self.waiting_buf[1 .. self.waiting_len + 1],
                        self.waiting_buf[0..self.waiting_len],
                    );
                }
                self.waiting_buf[0] = entry;
                self.waiting_len += 1;
                requeued = true;
            }
            return .{ .preempted_prefill_slot = .{
                .slot_id = @intCast(vp),
                .request_id = st.request_id,
                .user_ctx = st.user_ctx,
                .requeued = requeued,
                .discarded_prefill_tokens = discarded,
            } };
        }

        // Tier 3: If >1 non-cancelled decode slot is active, evict ONLY 1 lowest-priority / newest victim
        var dec_m = self.active_decode_mask & ~live_cancel_mask;
        if (@as(usize, @popCount(dec_m)) > 1) {
            var victim_dec: ?usize = null;
            while (dec_m != 0) {
                const s: usize = @as(usize, @ctz(dec_m));
                dec_m &= dec_m - 1;
                if (victim_dec == null) {
                    victim_dec = s;
                    continue;
                }
                const cur = self.slots[victim_dec.?];
                const cand = self.slots[s];
                const prefer_cand = if (cand.priority_tier != cur.priority_tier)
                    @intFromEnum(cand.priority_tier) > @intFromEnum(cur.priority_tier)
                else if (cand.gen_tokens != cur.gen_tokens)
                    cand.gen_tokens < cur.gen_tokens
                else
                    cand.arrival_seq > cur.arrival_seq;
                if (prefer_cand) victim_dec = s;
            }
            if (victim_dec) |vd| {
                const st = self.slots[vd];
                self.releaseSlotInternal(vd);
                self.oom_hold_ticks = 0;
                self.stats.oom_tier3_evictions += 1;
                return .{ .evicted_decode_slot = .{
                    .slot_id = @intCast(vd),
                    .request_id = st.request_id,
                    .user_ctx = st.user_ctx,
                } };
            }
        }

        return .cannot_recover;
    }

    // -------------------------------------------------------------------------
    // Core Scheduler Tick Planner (0 Heap Allocations, Strict Interleaving!)
    // -------------------------------------------------------------------------

    /// Plans ONE scheduler tick:
    ///   1. Reaps cancelled slots in O(popcount) and admits waiting requests in O(1)/slot.
    ///   2. Selects AT MOST ONE prefill slot (`chunk_len <= adaptive <= 512`) using
    ///      short-interactive jump-ahead + strict starvation promotion (`defer_count >= max_defer_ticks`).
    ///   3. Schedules ALL `B_dec <= 64` active decode slots with dynamic `M <= 64`
    ///      `batch_draft_k(B_dec)` -> guarantees NEVER >1 prefill chunk before a fused decode tick!
    ///   4. Emits a byte-exact 896 B C-ABI `GlimmerChunkedStepPlan`!
    pub fn planNextTick(self: *ChunkedBatchScheduler) GlimmerChunkedStepPlan {
        const reaped_mask = self.reapCancelledSlots();
        _ = self.admitWaiting();
        // Decrement OOM admission hold AFTER `admitWaiting()` respected it for this tick
        self.oom_hold_ticks -|= 1;

        self.step_epoch += 1;
        const eff_max_m: u32 = if (self.cfg.tp_size <= 1)
            @min(@max(self.cfg.max_batch_m, SWEET_SPOT_M), MAX_BATCH_SPEC_TOKENS)
        else
            SWEET_SPOT_M;
        var plan = GlimmerChunkedStepPlan{
            .step_epoch = self.step_epoch,
            .active_decode_mask = self.active_decode_mask,
            .active_prefill_mask = self.active_prefill_mask,
            .preempted_slot_mask = reaped_mask,
            .step_mode = @intFromEnum(StepMode.idle),
            .gpu_tier = @intFromEnum(self.cfg.gpu_tier),
            .m_sweet_spot = @intCast(eff_max_m),
            .prefill_slot_id = -1,
            .flags = if (self.oom_pressure_this_tick) PLAN_FLAG_OOM_PRESSURE else PLAN_FLAG_NONE,
        };
        self.oom_pressure_this_tick = false;

        // 1. Pack all active decode slots via O(popcount) bitmask iteration
        const n_dec: usize = self.activeDecodeCount();
        const pf_pick = self.selectNextPrefillSlot();
        const pf_active = (pf_pick.slot_id != null);

        const draft_k: i32 = selectBatchDraftKForTpMaxM(
            n_dec,
            self.cfg.max_draft_k,
            self.cfg.batch_draft_k_override,
            self.cfg.gpu_tier,
            pf_active,
            self.cfg.tp_size,
            self.cfg.p2p_mesh_full,
            eff_max_m,
        );
        const k_eff_per_slot: i32 = if (n_dec > 0) (draft_k + 1) else 0;
        const m_dec: u32 = @as(u32, @intCast(n_dec)) * @as(u32, @intCast(k_eff_per_slot));
        std.debug.assert(m_dec <= eff_max_m);

        plan.num_decode_slots = @intCast(n_dec);
        plan.batch_draft_k = draft_k;
        plan.m_decode_tokens = @intCast(m_dec);

        var dec_idx: usize = 0;
        var dec_m = self.active_decode_mask;
        while (dec_m != 0) {
            const s: usize = @as(usize, @ctz(dec_m));
            dec_m &= dec_m - 1;
            const rem_gen: u32 = @max(@as(u32, 1), self.slots[s].max_gen_tokens -| self.slots[s].gen_tokens);
            const clamped_k_eff: i32 = @intCast(@min(@as(u32, @intCast(k_eff_per_slot)), rem_gen));
            plan.decode_slot_ids[dec_idx] = @intCast(s);
            plan.decode_pos0[dec_idx] = @intCast(self.slots[s].decode_pos);
            plan.decode_k_eff[dec_idx] = clamped_k_eff;
            dec_idx += 1;
        }

        // 2. Pack at most ONE <=512-token prefill chunk
        var pf_len: u32 = 0;
        if (pf_pick.slot_id) |ps| {
            const pstate = &self.slots[ps].prefill;
            const eff_cap = adaptivePrefillChunkSize(
                self.cfg.gpu_tier,
                self.cfg.base_prefill_chunk,
                n_dec,
                pstate.priority_tier,
            );
            pf_len = pstate.nextChunkLen(eff_cap);
            std.debug.assert(pf_len >= 1 and pf_len <= MAX_PREFILL_CHUNK);

            plan.prefill_slot_id = @intCast(ps);
            plan.prefill_offset = @intCast(pstate.prefilled_offset);
            plan.prefill_chunk_len = @intCast(pf_len);
            plan.prefill_prompt_len = @intCast(pstate.prompt_tokens);
            plan.prefill_priority_tier = @intFromEnum(pstate.priority_tier);
            plan.prefill_is_final = if (pstate.prefilled_offset + pf_len >= pstate.prompt_tokens) 1 else 0;
            plan.prefill_swa_staged = if (pf_len > 1) 1 else 0;
            plan.prefill_graph_chunks = @intCast((pf_len + MAX_GRAPH_BUCKET_M - 1) / MAX_GRAPH_BUCKET_M);

            if (pf_pick.starvation_promoted) {
                plan.flags |= PLAN_FLAG_STARVATION_PROMOTED;
                self.stats.starvation_promotions += 1;
            } else if (pf_pick.preempted_long) {
                plan.flags |= PLAN_FLAG_INTERACTIVE_PREEMPTED;
                self.stats.interactive_preemptions += 1;
            }

            // Update genuine cross-tier AND same-tier SRPT jump-ahead deferral counts
            // (chosen_prio < s_prio OR same-tier newer arrival jumping ahead of older slot!)
            const chosen_prio = @intFromEnum(pstate.priority_tier);
            const chosen_seq = pstate.arrival_seq;
            var scan_m = self.active_prefill_mask;
            while (scan_m != 0) {
                const s: usize = @as(usize, @ctz(scan_m));
                scan_m &= scan_m - 1;
                if (s == ps) {
                    self.slots[s].prefill.defer_count = 0;
                    self.slots[s].prefill.starvation_promoted = false;
                } else {
                    self.slots[s].prefill.wait_ticks +|= 1;
                    const s_prio = @intFromEnum(self.slots[s].prefill.priority_tier);
                    const cross_tier_jump = chosen_prio < s_prio;
                    const same_tier_srpt_jump = (chosen_prio == s_prio and chosen_seq > self.slots[s].prefill.arrival_seq);
                    if (cross_tier_jump or same_tier_srpt_jump) {
                        self.slots[s].prefill.defer_count +|= 1;
                        if (self.cfg.max_defer_ticks > 0 and
                            self.slots[s].prefill.defer_count >= self.cfg.max_defer_ticks)
                        {
                            self.slots[s].prefill.starvation_promoted = true;
                        }
                    }
                }
            }
        }

        const m_tot: u32 = m_dec + pf_len;
        plan.m_total_tokens = @intCast(m_tot);

        // 3. Determine execution mode & enforce strict interleaving telemetry
        var mode: StepMode = .idle;
        if (n_dec == 0 and pf_len == 0) {
            mode = .idle;
            plan.m_graph_bucket = 1;
        } else if (n_dec > 0 and pf_len == 0) {
            mode = .decode_only;
            plan.m_graph_bucket = selectBucketM(m_dec);
            self.stats.consecutive_prefill_without_decode = 0;
        } else if (n_dec == 0 and pf_len > 0) {
            mode = .prefill_chunk_only;
            plan.m_graph_bucket = selectBucketM(@min(pf_len, MAX_GRAPH_BUCKET_M));
            self.stats.consecutive_prefill_without_decode +|= 1;
        } else {
            // BOTH decode and prefill are active -> ALWAYS execute fused decode on THIS tick!
            const hybrid_cap = @max(SWEET_SPOT_M, @min(self.cfg.unified_hybrid_m_cap, MAX_GRAPH_BUCKET_M));
            if (self.cfg.enable_unified_hybrid and m_tot <= hybrid_cap) {
                mode = .unified_hybrid_graph;
                plan.m_graph_bucket = selectBucketM(m_tot);
                plan.flags |= PLAN_FLAG_UNIFIED_HYBRID_FUSED;
                self.stats.unified_hybrid_steps += 1;
            } else {
                mode = .interleaved_chunk_decode;
                plan.m_graph_bucket = selectBucketM(m_dec);
            }
            self.stats.consecutive_prefill_without_decode = 0;
        }

        plan.step_mode = @intFromEnum(mode);
        plan.est_step_latency_ms = estimateStepLatencyMs(self.cfg.gpu_tier, m_dec, pf_len, mode);

        // Telemetry updates
        self.stats.ticks_planned += 1;
        if (pf_len > 0) {
            self.stats.prefill_chunks_planned += 1;
            if (pf_len > self.stats.max_observed_prefill_chunk) {
                self.stats.max_observed_prefill_chunk = pf_len;
            }
        }
        if (n_dec > 0) {
            self.stats.decode_ticks_planned += 1;
            if (m_dec > self.stats.max_observed_m_decode) {
                self.stats.max_observed_m_decode = m_dec;
            }
        }
        return plan;
    }

    const PrefillPick = struct {
        slot_id: ?usize = null,
        starvation_promoted: bool = false,
        preempted_long: bool = false,
    };

    fn selectNextPrefillSlot(self: *const ChunkedBatchScheduler) PrefillPick {
        var mask = self.active_prefill_mask;
        if (mask == 0) return .{};

        var best: ?usize = null;
        var best_prom = false;
        var has_long_waiting = false;

        while (mask != 0) {
            const s: usize = @as(usize, @ctz(mask));
            mask &= mask - 1;
            const pf = self.slots[s].prefill;
            if (pf.isComplete()) continue;
            if (pf.priority_tier == .long_prefill) has_long_waiting = true;

            const cand_prom = (self.cfg.max_defer_ticks > 0 and pf.defer_count >= self.cfg.max_defer_ticks);
            if (best == null) {
                best = s;
                best_prom = cand_prom;
                continue;
            }
            const cur = self.slots[best.?].prefill;
            const better = if (cand_prom != best_prom)
                cand_prom
            else if (cand_prom and best_prom)
                (if (pf.defer_count != cur.defer_count)
                    pf.defer_count > cur.defer_count
                else
                    pf.arrival_seq < cur.arrival_seq)
            else if (pf.priority_tier != cur.priority_tier)
                @intFromEnum(pf.priority_tier) < @intFromEnum(cur.priority_tier)
            else blk: {
                // Within same tier: SRPT (shortest remaining first), then strict FIFO arrival_seq
                const rem_c = pf.remainingTokens();
                const rem_b = cur.remainingTokens();
                if (rem_c != rem_b) break :blk rem_c < rem_b;
                if (pf.arrival_seq != cur.arrival_seq) break :blk pf.arrival_seq < cur.arrival_seq;
                break :blk s < best.?;
            };
            if (better) {
                best = s;
                best_prom = cand_prom;
            }
        }

        if (best) |bs| {
            const chosen_prio = self.slots[bs].prefill.priority_tier;
            return .{
                .slot_id = bs,
                .starvation_promoted = best_prom,
                .preempted_long = (!best_prom and has_long_waiting and chosen_prio == .interactive),
            };
        }
        return .{};
    }

    // -------------------------------------------------------------------------
    // Commit Hooks (Zero Heap Allocations!)
    // -------------------------------------------------------------------------

    /// Commits progress of a prefill chunk for `slot_id` with optional ABA `expected_request_id` guard.
    /// When `expected_request_id` is non-null and mismatches `slots[slot_id].request_id`, safely no-ops
    /// and returns `false`. When the final chunk completes, promotes the slot into `active_decode_mask`
    /// (or frees it immediately if `hit_stop` / `max_gen_tokens == 1`).
    pub fn commitPrefillChunkChecked(
        self: *ChunkedBatchScheduler,
        slot_id: usize,
        expected_request_id: ?u64,
        tokens_prefilled: u32,
        now_us: u64,
        hit_stop: bool,
    ) bool {
        if (slot_id >= self.cfg.max_slots) return false;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_id));
        if ((self.active_prefill_mask & bit) == 0) return false;

        var sl = &self.slots[slot_id];
        if (expected_request_id) |exp_id| {
            if (sl.request_id != exp_id) return false;
        }
        const actual = @min(tokens_prefilled, sl.prefill.remainingTokens());
        sl.prefill.prefilled_offset += actual;
        sl.decode_pos = sl.prefill.prefilled_offset;
        self.stats.prefill_tokens_committed += actual;

        // Clear reached prefix checkpoint boundary if any
        if (sl.prefill.next_checkpoint_offset > 0 and
            sl.prefill.prefilled_offset >= sl.prefill.next_checkpoint_offset)
        {
            sl.prefill.next_checkpoint_offset = 0;
        }

        if (!sl.prefill.isComplete()) return false;

        // Final chunk finished -> first output token materialized (TTFT boundary!)
        sl.first_token_us = now_us;
        sl.gen_tokens = 1;
        sl.decode_pos = sl.prefill.prompt_tokens;
        self.active_prefill_mask &= ~bit;
        self.stats.decode_tokens_committed += 1;

        if (hit_stop or sl.gen_tokens >= sl.max_gen_tokens) {
            self.releaseSlotInternal(slot_id);
            self.oom_hold_ticks = 0;
            self.stats.requests_completed += 1;
        } else {
            sl.phase = .decoding;
            self.active_decode_mask |= bit;
        }
        return true;
    }

    /// Convenience wrapper without `expected_request_id` (100% backward-compatible).
    pub fn commitPrefillChunk(
        self: *ChunkedBatchScheduler,
        slot_id: usize,
        tokens_prefilled: u32,
        now_us: u64,
        hit_stop: bool,
    ) bool {
        return self.commitPrefillChunkChecked(slot_id, null, tokens_prefilled, now_us, hit_stop);
    }

    /// Commits accepted decode tokens for one active decode slot with optional ABA
    /// `expected_request_id` guard. Automatically frees the slot and lifts any OOM admission
    /// hold on completion. Returns `true` iff the request completed on this step.
    pub fn commitDecodeSlotChecked(
        self: *ChunkedBatchScheduler,
        slot_id: usize,
        expected_request_id: ?u64,
        tokens_accepted: u32,
        hit_stop: bool,
    ) bool {
        if (slot_id >= self.cfg.max_slots) return false;
        const bit: u64 = @as(u64, 1) << @as(u6, @intCast(slot_id));
        if ((self.active_decode_mask & bit) == 0) return false;

        var sl = &self.slots[slot_id];
        if (expected_request_id) |exp_id| {
            if (sl.request_id != exp_id) return false;
        }
        const rem_gen = sl.max_gen_tokens -| sl.gen_tokens;
        const acc = @min(tokens_accepted, rem_gen);
        sl.gen_tokens += acc;
        sl.decode_pos += acc;
        self.stats.decode_tokens_committed += acc;

        if (hit_stop or sl.gen_tokens >= sl.max_gen_tokens) {
            self.releaseSlotInternal(slot_id);
            self.oom_hold_ticks = 0;
            self.stats.requests_completed += 1;
            return true;
        }
        return false;
    }

    /// Convenience wrapper without `expected_request_id` (100% backward-compatible).
    pub fn commitDecodeSlot(
        self: *ChunkedBatchScheduler,
        slot_id: usize,
        tokens_accepted: u32,
        hit_stop: bool,
    ) bool {
        return self.commitDecodeSlotChecked(slot_id, null, tokens_accepted, hit_stop);
    }
};

// =============================================================================
// 5. Comprehensive Verification & Discrete-Event Simulation Test Suite
//    Run in BOTH Debug (`zig test -lc`) AND ReleaseFast (`zig test -lc -OReleaseFast`)!
// =============================================================================

test "Wave 9 C-ABI GlimmerChunkedStepPlan exact 896 B layout & offsets" {
    try std.testing.expectEqual(@as(usize, 896), @sizeOf(GlimmerChunkedStepPlan));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(GlimmerChunkedStepPlan, "step_epoch"));
    try std.testing.expectEqual(@as(usize, 8), @offsetOf(GlimmerChunkedStepPlan, "active_decode_mask"));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(GlimmerChunkedStepPlan, "active_prefill_mask"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(GlimmerChunkedStepPlan, "preempted_slot_mask"));
    try std.testing.expectEqual(@as(usize, 32), @offsetOf(GlimmerChunkedStepPlan, "step_mode"));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(GlimmerChunkedStepPlan, "prefill_slot_id"));
    try std.testing.expectEqual(@as(usize, 96), @offsetOf(GlimmerChunkedStepPlan, "decode_slot_ids"));
    try std.testing.expectEqual(@as(usize, 352), @offsetOf(GlimmerChunkedStepPlan, "decode_pos0"));
    try std.testing.expectEqual(@as(usize, 608), @offsetOf(GlimmerChunkedStepPlan, "decode_k_eff"));
    try std.testing.expectEqual(@as(usize, 864), @offsetOf(GlimmerChunkedStepPlan, "est_step_latency_ms"));
    try std.testing.expectEqual(@as(usize, 868), @offsetOf(GlimmerChunkedStepPlan, "flags"));
}

test "Wave 9 dynamic M <= 64 batch_draft_k(B) across B = 0..64 & all GPU tiers" {
    // Exact canonical Wave 9 Blackwell sweet-spot schedule
    try std.testing.expectEqual(@as(i32, 0), batchDraftK(0));
    try std.testing.expectEqual(@as(i32, 15), batchDraftK(1));
    for (2..5) |b| try std.testing.expectEqual(@as(i32, 7), batchDraftK(b));
    for (5..9) |b| {
        try std.testing.expectEqual(@as(i32, 7), selectBatchDraftK(b, 15, 0, .rtx5090_1x, false));
        try std.testing.expectEqual(@as(i32, 7), selectBatchDraftK(b, 15, 0, .rtx5090_4x, true));
        // GB10 during prefill interleaving drops B=5..8 cleanly to K=3 -> M=20..32 <= 64!
        try std.testing.expectEqual(@as(i32, 3), selectBatchDraftK(b, 15, 0, .gb10_spark, true));
    }
    for (9..17) |b| try std.testing.expectEqual(@as(i32, 3), batchDraftK(b));
    for (17..65) |b| try std.testing.expectEqual(@as(i32, 0), batchDraftK(b));

    // Exhaustive mathematical proof: B * (K + 1) <= 64 for EVERY (B, tier, override, interleave)!
    const tiers = [_]GpuTier{ .gb10_spark, .rtx5090_1x, .rtx5090_4x };
    const overrides = [_]i32{ 0, 1, 3, 7, 15 };
    for (tiers) |tier| {
        for (overrides) |ov| {
            for ([_]bool{ false, true }) |inter| {
                for (1..65) |b| {
                    const k = selectBatchDraftK(b, 15, ov, tier, inter);
                    const m_tot = b * @as(usize, @intCast(k + 1));
                    try std.testing.expect(k >= 0);
                    try std.testing.expect(m_tot <= SWEET_SPOT_M);
                }
            }
        }
    }
}

test "Wave 9 B = 64 simultaneous slots continuous batching & ZERO heap allocs per tick" {
    // Use std.testing.allocator for init/deinit leak verification, and verify ZERO allocations
    // can happen during the entire 64-slot lifecycle (no runtime method even holds/uses allocator!).
    var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
        .max_slots = 64,
        .gpu_tier = .rtx5090_4x,
        .base_prefill_chunk = 512,
        .reserve_interactive_slots = 0,
        .waiting_capacity = 128,
    });
    defer sched.deinit();

    // Structurally & dynamically prove ZERO heap allocations occur during all runtime ticks:
    // temporarily swap `sched.allocator` to `std.testing.failing_allocator` after `init()`!
    const orig_alloc = sched.allocator;
    sched.allocator = std.testing.failing_allocator;
    defer sched.allocator = orig_alloc;

    // Enqueue 64 simultaneous requests (prompt = 64 tokens, gen = 80 tokens so all 64
    // overlap in active decode simultaneously once all 64 prefills complete at tick 63!)
    for (0..64) |i| {
        try sched.enqueueRequest(.{
            .request_id = 1000 + i,
            .prompt_tokens = 64,
            .max_gen_tokens = 80,
            .arrival_us = 0,
            .user_ctx = i,
        });
    }

    var saw_full_b64_decode = false;
    var ticks: usize = 0;
    while (ticks < 300) : (ticks += 1) {
        const plan = sched.planNextTick();
        if (plan.mode() == .idle) break;

        // Hard invariant: M_decode <= 64 and prefill_chunk_len <= 512 on EVERY tick!
        try std.testing.expect(plan.m_decode_tokens <= @as(i32, SWEET_SPOT_M));
        try std.testing.expect(plan.prefill_chunk_len <= @as(i32, MAX_PREFILL_CHUNK));
        try std.testing.expect(plan.num_decode_slots <= @as(i32, MAX_SLOTS));

        // Strict interleaving proof: whenever decode slots are active, mode is NEVER prefill_chunk_only!
        if (plan.active_decode_mask != 0) {
            try std.testing.expect(plan.mode() != .prefill_chunk_only);
        }

        if (plan.num_decode_slots == 64) {
            saw_full_b64_decode = true;
            try std.testing.expectEqual(~@as(u64, 0), plan.active_decode_mask);
            try std.testing.expectEqual(@as(i32, 0), plan.batch_draft_k);
            try std.testing.expectEqual(@as(i32, 64), plan.m_decode_tokens);
            try std.testing.expectEqual(@as(i32, 64), plan.m_graph_bucket);
            try std.testing.expect(plan.est_step_latency_ms < 20.0);
        }

        // Advance active decode slots first (1 + draft_k accepted simulated; conservatively 1 token/tick)
        for (plan.decodeSlotsSlice()) |sid| {
            _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
        }
        // Advance prefill chunk
        if (plan.prefill_slot_id >= 0) {
            _ = sched.commitPrefillChunk(
                @intCast(plan.prefill_slot_id),
                @intCast(plan.prefill_chunk_len),
                ticks * 10_000,
                false,
            );
        }
    }

    try std.testing.expect(saw_full_b64_decode);
    try std.testing.expectEqual(@as(u64, 64), sched.stats.requests_completed);
    try std.testing.expectEqual(@as(u32, 64), sched.stats.max_observed_active_slots);
    try std.testing.expectEqual(@as(u64, 0), sched.occupiedSlotsMask());
    try std.testing.expectEqual(@as(usize, 0), sched.waiting_len);
}

test "Wave 9 1x4K+4xShort & 1x32K+8xShort preemptive chunked interleaving (P99 TTFT bound)" {
    const Scenario = struct {
        tier: GpuTier,
        long_len: u32,
        n_short: usize,
        short_len: u32,
        max_first_short_ttft_ms: f64,
        min_speedup_vs_monolithic: f64,
    };

    const scenarios = [_]Scenario{
        // 1x4K + 4xShort across all 3 GPUs: first short finishes right after the in-flight 512-tok chunk!
        .{ .tier = .rtx5090_4x, .long_len = 4096, .n_short = 4, .short_len = 64, .max_first_short_ttft_ms = 20.0, .min_speedup_vs_monolithic = 3.0 },
        .{ .tier = .rtx5090_1x, .long_len = 4096, .n_short = 4, .short_len = 64, .max_first_short_ttft_ms = 42.0, .min_speedup_vs_monolithic = 3.5 },
        .{ .tier = .gb10_spark, .long_len = 4096, .n_short = 4, .short_len = 64, .max_first_short_ttft_ms = 255.0, .min_speedup_vs_monolithic = 4.5 },
        // 1x32K + 8xShort across all 3 GPUs: 9x-20x lower P99 TTFT + guaranteed starvation promotion!
        .{ .tier = .rtx5090_4x, .long_len = 32768, .n_short = 8, .short_len = 64, .max_first_short_ttft_ms = 20.0, .min_speedup_vs_monolithic = 9.0 },
        .{ .tier = .rtx5090_1x, .long_len = 32768, .n_short = 8, .short_len = 64, .max_first_short_ttft_ms = 42.0, .min_speedup_vs_monolithic = 11.0 },
        .{ .tier = .gb10_spark, .long_len = 32768, .n_short = 8, .short_len = 64, .max_first_short_ttft_ms = 255.0, .min_speedup_vs_monolithic = 18.0 },
    };

    for (scenarios) |sc| {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 64,
            .gpu_tier = sc.tier,
            .base_prefill_chunk = 512,
            .max_defer_ticks = 4,
            .enable_unified_hybrid = true,
            .unified_hybrid_m_cap = 128,
        });
        defer sched.deinit();

        // Long 4K/32K prompt starts at t = 0 ms
        try sched.enqueueRequest(.{
            .request_id = 1,
            .prompt_tokens = sc.long_len,
            .max_gen_tokens = 8,
            .arrival_us = 0,
        });

        var sim_ms: f64 = 0.0;
        var shorts_enqueued = false;
        var short_ttfts: [16]f64 = undefined;
        var short_done_n: usize = 0;

        var ticks: usize = 0;
        while (ticks < 1000) : (ticks += 1) {
            const plan = sched.planNextTick();
            if (plan.mode() == .idle) break;

            // Strict interleaving invariant: NEVER run prefill-only while decode slots exist!
            if (plan.active_decode_mask != 0) {
                try std.testing.expect(plan.num_decode_slots > 0);
                try std.testing.expect(plan.mode() == .decode_only or
                    plan.mode() == .interleaved_chunk_decode or
                    plan.mode() == .unified_hybrid_graph);
            }
            // Strict single-chunk bound: NEVER exceed 512 tokens!
            try std.testing.expect(plan.prefill_chunk_len <= 512);
            try std.testing.expect(plan.m_decode_tokens <= 64);

            sim_ms += @as(f64, plan.est_step_latency_ms);
            const now_us: u64 = @intFromFloat(sim_ms * 1000.0);

            for (plan.decodeSlotsSlice()) |sid| {
                _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
            }
            if (plan.prefill_slot_id >= 0) {
                const ps: usize = @intCast(plan.prefill_slot_id);
                const req_id = sched.slots[ps].request_id;
                const finished_pf = sched.commitPrefillChunk(
                    ps,
                    @intCast(plan.prefill_chunk_len),
                    now_us,
                    false,
                );
                if (finished_pf and req_id >= 100) {
                    short_ttfts[short_done_n] = sim_ms - 1.0; // Arrived at t = 1 ms!
                    short_done_n += 1;
                }
            }

            // Simulate interactive short burst arriving 1 ms into the long prefill's first chunk!
            if (!shorts_enqueued) {
                shorts_enqueued = true;
                for (0..sc.n_short) |k| {
                    try sched.enqueueRequest(.{
                        .request_id = 100 + k,
                        .prompt_tokens = sc.short_len,
                        .max_gen_tokens = 8,
                        .arrival_us = 1_000,
                    });
                }
            }
        }

        try std.testing.expectEqual(sc.n_short, short_done_n);
        try std.testing.expectEqual(@as(u64, 1 + sc.n_short), sched.stats.requests_completed);
        std.mem.sort(f64, short_ttfts[0..short_done_n], {}, std.sort.asc(f64));
        const first_ttft = short_ttfts[0];
        const p99_ttft = short_ttfts[short_done_n - 1];

        const mono_ms: f64 = @as(f64, estimateStepLatencyMs(sc.tier, 0, sc.long_len, .prefill_chunk_only)) +
            @as(f64, @floatFromInt(sc.n_short)) * @as(f64, estimateStepLatencyMs(sc.tier, 0, sc.short_len, .prefill_chunk_only));
        const speedup = mono_ms / @max(1.0, p99_ttft);

        try std.testing.expect(first_ttft <= sc.max_first_short_ttft_ms);
        try std.testing.expect(speedup >= sc.min_speedup_vs_monolithic);
        if (sc.n_short >= 8) {
            try std.testing.expect(sched.stats.starvation_promotions >= 1);
            try std.testing.expect(sched.stats.interactive_preemptions >= 4);
        }
    }
}

test "Wave 9 strict starvation freedom: 1x32K under unending flood of 100 short requests" {
    const max_defer: u32 = 4;
    var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
        .max_slots = 64,
        .gpu_tier = .rtx5090_1x,
        .base_prefill_chunk = 512,
        .max_defer_ticks = max_defer,
        .waiting_capacity = 256,
    });
    defer sched.deinit();

    // Long 32K prompt (64 chunks of 512 tokens)
    try sched.enqueueRequest(.{
        .request_id = 9999,
        .prompt_tokens = 32768,
        .max_gen_tokens = 4,
        .arrival_us = 0,
    });

    var short_spawned: usize = 0;
    const total_short_flood: usize = 100;
    var max_gap_between_32k_chunks: u32 = 0;
    var cur_gap: u32 = 0;
    var long_pf_done = false;
    var long_chunks_seen: u32 = 0;

    var tick: usize = 0;
    while (tick < 2000) : (tick += 1) {
        // Keep injecting fresh short interactive prompts every tick while flood lasts!
        if (short_spawned < total_short_flood) {
            sched.enqueueRequest(.{
                .request_id = 1 + short_spawned,
                .prompt_tokens = 64,
                .max_gen_tokens = 2,
                .arrival_us = tick * 10_000,
            }) catch {};
            short_spawned += 1;
        }

        const plan = sched.planNextTick();
        if (plan.mode() == .idle) break;

        for (plan.decodeSlotsSlice()) |sid| {
            _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
        }

        if (plan.prefill_slot_id >= 0) {
            const ps: usize = @intCast(plan.prefill_slot_id);
            const rid = sched.slots[ps].request_id;
            if (rid == 9999) {
                if (cur_gap > max_gap_between_32k_chunks) max_gap_between_32k_chunks = cur_gap;
                cur_gap = 0;
                long_chunks_seen += 1;
            } else if (!long_pf_done) {
                cur_gap += 1;
            }
            const done = sched.commitPrefillChunk(ps, @intCast(plan.prefill_chunk_len), tick * 10_000, false);
            if (done and rid == 9999) long_pf_done = true;
        }
    }

    // Mathematical starvation bound: 32K prompt advances at least once every `max_defer` short chunks!
    try std.testing.expect(long_pf_done);
    try std.testing.expectEqual(@as(u32, 64), long_chunks_seen);
    try std.testing.expect(max_gap_between_32k_chunks <= max_defer);
    try std.testing.expect(sched.stats.starvation_promotions >= 15);
    try std.testing.expectEqual(@as(u64, 1 + total_short_flood), sched.stats.requests_completed);
    try std.testing.expectEqual(@as(u64, 0), sched.occupiedSlotsMask());
}

test "Wave 9 backpressure, interactive reservation, cancellation (all 3 states) & Tier-1/2/3/4 OOM preemption" {
    var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
        .max_slots = 4,
        .gpu_tier = .gb10_spark,
        .base_prefill_chunk = 512,
        .reserve_interactive_slots = 1,
        .waiting_capacity = 3,
    });
    defer sched.deinit();

    // 1. Test interactive slot reservation: 4 long requests -> only 3 admitted (1 slot reserved for interactive!)
    try sched.enqueueRequest(.{ .request_id = 10, .prompt_tokens = 4096, .max_gen_tokens = 10, .user_ctx = 10 });
    try sched.enqueueRequest(.{ .request_id = 11, .prompt_tokens = 4096, .max_gen_tokens = 10, .user_ctx = 11 });
    try sched.enqueueRequest(.{ .request_id = 12, .prompt_tokens = 4096, .max_gen_tokens = 10, .user_ctx = 12 });
    try std.testing.expectEqual(@as(usize, 3), sched.admitWaiting());
    try std.testing.expectEqual(@as(usize, 1), sched.freeSlotCount());

    // 4th long request stays in waiting queue; interactive request claims the reserved slot immediately!
    try sched.enqueueRequest(.{ .request_id = 13, .prompt_tokens = 4096, .max_gen_tokens = 10, .user_ctx = 13 });
    try std.testing.expectEqual(@as(usize, 0), sched.admitWaiting());
    try sched.enqueueRequest(.{ .request_id = 20, .prompt_tokens = 64, .max_gen_tokens = 10, .user_ctx = 20 });
    try std.testing.expectEqual(@as(usize, 1), sched.admitWaiting());
    try std.testing.expectEqual(@as(usize, 0), sched.freeSlotCount());

    // 2. Test bounded waiting backpressure (`error.QueueFull`)
    try sched.enqueueRequest(.{ .request_id = 14, .prompt_tokens = 128, .max_gen_tokens = 5, .user_ctx = 14 });
    try sched.enqueueRequest(.{ .request_id = 15, .prompt_tokens = 128, .max_gen_tokens = 5, .user_ctx = 15 });
    try std.testing.expectError(error.QueueFull, sched.enqueueRequest(.{ .request_id = 16, .prompt_tokens = 128, .max_gen_tokens = 5 }));
    try std.testing.expectEqual(@as(u64, 1), sched.stats.backpressure_rejections);

    // 3. Test cancellation in waiting queue (req 15)
    const c_wait = sched.cancelRequest(15);
    try std.testing.expectEqual(CancelLocation.waiting_queue, c_wait.location);
    try std.testing.expectEqual(@as(usize, 15), c_wait.user_ctx);

    // 4. Advance interactive slot (req 20) into decoding phase (jumps ahead of 4K slots!)
    const p1 = sched.planNextTick();
    try std.testing.expect(p1.prefill_slot_id >= 0);
    const int_slot: usize = @intCast(p1.prefill_slot_id);
    try std.testing.expectEqual(@as(u64, 20), sched.slots[int_slot].request_id);
    try std.testing.expect(sched.commitPrefillChunk(int_slot, @intCast(p1.prefill_chunk_len), 1000, false));
    try std.testing.expectEqual(@as(usize, 1), sched.activeDecodeCount());

    // 5. Test OOM Tier-1 (GPU prefix cache eviction)
    const oom1 = sched.handleOomPreemption(2, null);
    try std.testing.expect(oom1 == .retry_after_cache_evict);
    try std.testing.expectEqual(@as(usize, 2), oom1.retry_after_cache_evict.freed_entries);

    // 6. Test OOM Tier-2 (lossless prefill preemption back to front of waiting queue!)
    // Protect slot 0 so slot 1 or 2 is preempted cleanly and requeued!
    const oom2 = sched.handleOomPreemption(0, 0);
    try std.testing.expect(oom2 == .preempted_prefill_slot);
    try std.testing.expect(oom2.preempted_prefill_slot.requeued);
    try std.testing.expect(oom2.preempted_prefill_slot.slot_id != 0);
    try std.testing.expectEqual(oom2.preempted_prefill_slot.request_id, sched.waiting_buf[0].spec.request_id);

    // 7. Test cancellation of prefilling slot (req 10) AND decoding slot (req 20 via markSlotCancelled + reap)
    const c_pf = sched.cancelRequest(10);
    try std.testing.expectEqual(CancelLocation.prefilling_slot, c_pf.location);
    try std.testing.expect(sched.markSlotCancelled(int_slot));
    const reaped = sched.reapCancelledSlots();
    try std.testing.expect((reaped & (@as(u64, 1) << @as(u6, @intCast(int_slot)))) != 0);

    // 8. Test OOM Tier-3 (single decode slot eviction) & Tier-4 (cannot_recover)
    // Drain remaining prefill slots into decode, verify Tier-3 evicts ONLY 1 slot leaving peers alive!
    while (sched.activePrefillCount() > 0 or sched.waiting_len > 0) {
        const pl = sched.planNextTick();
        if (pl.mode() == .idle) break;
        if (pl.prefill_slot_id >= 0) {
            _ = sched.commitPrefillChunk(@intCast(pl.prefill_slot_id), @intCast(pl.prefill_chunk_len), 2000, false);
        }
        // Once we have >= 2 active decode slots and 0 prefill slots, exercise Tier-3!
        if (sched.activePrefillCount() == 0 and sched.activeDecodeCount() >= 2) break;
    }
    try std.testing.expect(sched.activeDecodeCount() >= 2);
    const before_dec = sched.activeDecodeCount();
    const oom3 = sched.handleOomPreemption(0, null);
    try std.testing.expect(oom3 == .evicted_decode_slot);
    try std.testing.expectEqual(before_dec - 1, sched.activeDecodeCount());

    // Reduce to 1 active decode slot -> Tier-4 returns `.cannot_recover`!
    while (sched.activeDecodeCount() > 1) {
        _ = sched.handleOomPreemption(0, null);
    }
    try std.testing.expectEqual(@as(usize, 1), sched.activeDecodeCount());
    const oom4 = sched.handleOomPreemption(0, null);
    try std.testing.expect(oom4 == .cannot_recover);

    // Verify backpressure snapshot sanity
    const bp = sched.backpressure();
    try std.testing.expectEqual(@as(usize, 4), bp.max_slots);
    try std.testing.expectEqual(@as(usize, 1), bp.active_decode_slots);
}

test "Wave 9 prefix-cache checkpoint boundary splitting inside <=512-tok chunks" {
    var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
        .max_slots = 16,
        .gpu_tier = .rtx5090_1x,
        .base_prefill_chunk = 512,
    });
    defer sched.deinit();

    // Prompt of 2048 tokens with system checkpoint at offset 300 (splits chunk 0 cleanly at 300!)
    try sched.enqueueRequest(.{
        .request_id = 42,
        .prompt_tokens = 2048,
        .max_gen_tokens = 4,
        .next_checkpoint_offset = 300,
    });

    const p0 = sched.planNextTick();
    try std.testing.expectEqual(@as(i32, 0), p0.prefill_offset);
    try std.testing.expectEqual(@as(i32, 300), p0.prefill_chunk_len);
    try std.testing.expectEqual(@as(i32, 0), p0.prefill_is_final);
    try std.testing.expect(!sched.commitPrefillChunk(@intCast(p0.prefill_slot_id), 300, 1000, false));

    // Next chunk resumes at 300 with full 512 tokens -> [300..812)!
    const p1 = sched.planNextTick();
    try std.testing.expectEqual(@as(i32, 300), p1.prefill_offset);
    try std.testing.expectEqual(@as(i32, 512), p1.prefill_chunk_len);
    try std.testing.expect(!sched.commitPrefillChunk(@intCast(p1.prefill_slot_id), 512, 2000, false));
}

test "Wave 9 strict interleaving stress (500 mixed ticks up to B=64) & lossless OOM requeue completion" {
    // Part A: 500-tick randomized mixed workload stress test (16..32K prompts, up to B=64 slots)
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 64,
            .gpu_tier = .rtx5090_1x,
            .base_prefill_chunk = 512,
            .max_defer_ticks = 4,
            .waiting_capacity = 256,
        });
        defer sched.deinit();

        var prng = std.Random.DefaultPrng.init(0x20261219);
        const rnd = prng.random();
        var next_id: u64 = 1;
        var enqueued_total: u64 = 0;

        // Spawn 96 heterogeneous requests across the first 120 ticks, then drain to 0
        var tick: usize = 0;
        while (tick < 2000) : (tick += 1) {
            if (tick < 120 and enqueued_total < 96) {
                const roll = rnd.uintLessThan(u32, 100);
                const plen: u32 = if (roll < 60)
                    32 + rnd.uintLessThan(u32, 224) // 60% short interactive (32..255)
                else if (roll < 85)
                    600 + rnd.uintLessThan(u32, 1500) // 25% standard (600..2099)
                else
                    4096 + rnd.uintLessThan(u32, 4096); // 15% long (4K..8K)
                sched.enqueueRequest(.{
                    .request_id = next_id,
                    .prompt_tokens = plen,
                    .max_gen_tokens = 4 + rnd.uintLessThan(u32, 12),
                    .arrival_us = tick * 10_000,
                }) catch {};
                next_id += 1;
                enqueued_total += 1;
            }

            const plan = sched.planNextTick();
            if (plan.mode() == .idle) {
                if (enqueued_total >= 96) break;
                continue;
            }

            // Hard Wave 9 invariants on EVERY SINGLE TICK:
            try std.testing.expect(plan.m_decode_tokens <= @as(i32, SWEET_SPOT_M));
            try std.testing.expect(plan.prefill_chunk_len <= @as(i32, MAX_PREFILL_CHUNK));
            if (plan.active_decode_mask != 0) {
                // NEVER execute a prefill-only tick while any decode slot is active!
                try std.testing.expect(plan.mode() != .prefill_chunk_only);
                try std.testing.expectEqual(@as(i32, @intCast(@popCount(plan.active_decode_mask))), plan.num_decode_slots);
            }

            for (plan.decodeSlotsSlice()) |sid| {
                _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
            }
            if (plan.prefill_slot_id >= 0) {
                _ = sched.commitPrefillChunk(
                    @intCast(plan.prefill_slot_id),
                    @intCast(plan.prefill_chunk_len),
                    tick * 10_000,
                    false,
                );
            }
        }

        try std.testing.expectEqual(enqueued_total, sched.stats.requests_completed);
        try std.testing.expectEqual(@as(u64, 0), sched.occupiedSlotsMask());
        try std.testing.expectEqual(@as(usize, 0), sched.waiting_len);
        try std.testing.expect(sched.stats.max_observed_m_decode <= SWEET_SPOT_M);
        try std.testing.expect(sched.stats.max_observed_prefill_chunk <= MAX_PREFILL_CHUNK);
    }

    // Part B: Lossless Tier-2 OOM preemption -> requeue -> eventual full completion + full-queue fallback
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 2,
            .gpu_tier = .gb10_spark,
            .base_prefill_chunk = 512,
            .waiting_capacity = 1,
        });
        defer sched.deinit();

        try sched.enqueueRequest(.{ .request_id = 700, .prompt_tokens = 1024, .max_gen_tokens = 3 });
        _ = sched.admitWaiting();
        try sched.enqueueRequest(.{ .request_id = 701, .prompt_tokens = 4096, .max_gen_tokens = 3 });
        _ = sched.admitWaiting();

        // Advance slot 0 (1024 tok) by 1 chunk, then trigger Tier-2 OOM protecting slot 0 -> slot 1 (4096 tok) preempted & requeued!
        const p0 = sched.planNextTick();
        _ = sched.commitPrefillChunk(@intCast(p0.prefill_slot_id), @intCast(p0.prefill_chunk_len), 1000, false);

        const oom_requeue = sched.handleOomPreemption(0, @intCast(p0.prefill_slot_id));
        try std.testing.expect(oom_requeue == .preempted_prefill_slot);
        try std.testing.expect(oom_requeue.preempted_prefill_slot.requeued);
        try std.testing.expectEqual(@as(u64, 701), oom_requeue.preempted_prefill_slot.request_id);

        // Drain both requests to full completion (proves Tier-2 requeued request completes losslessly!)
        var t: usize = 0;
        while (t < 100) : (t += 1) {
            const pl = sched.planNextTick();
            if (pl.mode() == .idle) break;
            for (pl.decodeSlotsSlice()) |sid| _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
            if (pl.prefill_slot_id >= 0) {
                _ = sched.commitPrefillChunk(@intCast(pl.prefill_slot_id), @intCast(pl.prefill_chunk_len), t * 1000, false);
            }
        }
        try std.testing.expectEqual(@as(u64, 2), sched.stats.requests_completed);

        // Full waiting-queue Tier-2 OOM fallback: returns requeued=false cleanly with 0 leaks/panics
        try sched.enqueueRequest(.{ .request_id = 800, .prompt_tokens = 1024, .max_gen_tokens = 2 });
        _ = sched.admitWaiting();
        try sched.enqueueRequest(.{ .request_id = 801, .prompt_tokens = 4096, .max_gen_tokens = 2 });
        _ = sched.admitWaiting();
        try sched.enqueueRequest(.{ .request_id = 802, .prompt_tokens = 256, .max_gen_tokens = 2 }); // fills waiting_capacity=1
        const oom_full = sched.handleOomPreemption(0, 0);
        try std.testing.expect(oom_full == .preempted_prefill_slot);
        try std.testing.expect(!oom_full.preempted_prefill_slot.requeued);
        try std.testing.expectEqual(@as(usize, 1), sched.freeSlotCount());
    }
}

test "Panel W9-A2 audit regressions (A2B-1 cancel OOM, A2B-2 hold, A2B-3 same-tier, A2B-4 ABA, A2B-5 ctx+k_eff)" {
    // A2B-1: Cancelled slot is reaped at Tier-0 in handleOomPreemption and NEVER resurrected into waiting_buf!
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 4,
            .gpu_tier = .rtx5090_1x,
            .waiting_capacity = 8,
        });
        defer sched.deinit();

        try sched.enqueueRequest(.{ .request_id = 1001, .prompt_tokens = 4096, .max_gen_tokens = 8 });
        try sched.enqueueRequest(.{ .request_id = 1002, .prompt_tokens = 4096, .max_gen_tokens = 8 });
        try std.testing.expectEqual(@as(usize, 2), sched.admitWaiting());
        // Mark slot 1 (req 1002) cancelled asynchronously, then trigger OOM!
        try std.testing.expect(sched.markSlotCancelledChecked(1, 1002));
        const act = sched.handleOomPreemption(0, 0);
        try std.testing.expect(act == .retry_after_cache_evict);
        try std.testing.expectEqual(@as(usize, 1), act.retry_after_cache_evict.freed_entries);
        try std.testing.expectEqual(@as(u64, 1), sched.stats.oom_tier0_cancel_reclaims);
        try std.testing.expectEqual(@as(usize, 0), sched.waiting_len); // NEVER resurrected!
        try std.testing.expectEqual(@as(usize, 1), sched.activePrefillCount());
    }

    // A2B-2: OOM admission hold (`oom_hold_ticks`) prevents Tier-2 thrash loop & allows clean escalation
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 4,
            .gpu_tier = .rtx5090_1x,
            .waiting_capacity = 8,
            .oom_admission_hold_ticks = 2,
        });
        defer sched.deinit();

        try sched.enqueueRequest(.{ .request_id = 2001, .prompt_tokens = 1024, .max_gen_tokens = 8 });
        try sched.enqueueRequest(.{ .request_id = 2002, .prompt_tokens = 4096, .max_gen_tokens = 8 });
        try std.testing.expectEqual(@as(usize, 2), sched.admitWaiting());
        // Tier-2 preempts req 2002 (slot 1) -> arms oom_hold_ticks = 2
        const act = sched.handleOomPreemption(0, 0);
        try std.testing.expect(act == .preempted_prefill_slot);
        try std.testing.expectEqual(@as(u32, 2), sched.oom_hold_ticks);
        // Immediate admitWaiting() MUST hold (returns 0), NOT thrash req 2002 back into slot 1!
        try std.testing.expectEqual(@as(usize, 0), sched.admitWaiting());
        try std.testing.expectEqual(@as(usize, 1), sched.waiting_len);
        // Tick 1: still held during admitWaiting(), then decrements hold 2 -> 1
        _ = sched.planNextTick();
        try std.testing.expectEqual(@as(usize, 1), sched.waiting_len);
        try std.testing.expectEqual(@as(u32, 1), sched.oom_hold_ticks);
        // Tick 2: still held during admitWaiting(), then decrements hold 1 -> 0
        _ = sched.planNextTick();
        try std.testing.expectEqual(@as(usize, 1), sched.waiting_len);
        try std.testing.expectEqual(@as(u32, 0), sched.oom_hold_ticks);
        // Tick 3: hold expired -> req 2002 cleanly re-admitted!
        _ = sched.planNextTick();
        try std.testing.expectEqual(@as(usize, 0), sched.waiting_len);
        try std.testing.expectEqual(@as(usize, 2), sched.activePrefillCount());
    }

    // A2B-3: Same-tier starvation freedom (continuous 64-tok interactive flood CANNOT starve a 512-tok interactive prompt!)
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 32,
            .gpu_tier = .rtx5090_1x,
            .base_prefill_chunk = 512,
            .max_defer_ticks = 3,
            .waiting_capacity = 64,
        });
        defer sched.deinit();

        // Slot 0: 512-tok Tier-0 interactive prompt (longer within Tier 0!)
        try sched.enqueueRequest(.{ .request_id = 3000, .prompt_tokens = 512, .max_gen_tokens = 2 });
        var tick: usize = 0;
        var p512_done_tick: ?usize = null;
        while (tick < 20) : (tick += 1) {
            // Flood 2 shorter 64-tok Tier-0 prompts EVERY tick (SRPT prefers 64 < 512!)
            try sched.enqueueRequest(.{ .request_id = 3100 + tick * 2, .prompt_tokens = 64, .max_gen_tokens = 2 });
            try sched.enqueueRequest(.{ .request_id = 3101 + tick * 2, .prompt_tokens = 64, .max_gen_tokens = 2 });
            const pl = sched.planNextTick();
            for (pl.decodeSlotsSlice()) |sid| _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
            if (pl.prefill_slot_id >= 0) {
                const ps: usize = @intCast(pl.prefill_slot_id);
                const rid = sched.slots[ps].request_id;
                const done = sched.commitPrefillChunk(ps, @intCast(pl.prefill_chunk_len), tick * 1000, false);
                if (done and rid == 3000) {
                    p512_done_tick = tick;
                    break;
                }
            }
        }
        try std.testing.expect(p512_done_tick != null);
        // Must have been promoted & completed within <= max_defer_ticks + 1 ticks!
        try std.testing.expect(p512_done_tick.? <= 4);
    }

    // A2B-4: ABA-safe markSlotCancelledChecked + commitPrefillChunkChecked + commitDecodeSlotChecked
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 4,
            .gpu_tier = .rtx5090_1x,
        });
        defer sched.deinit();

        try sched.enqueueRequest(.{ .request_id = 4001, .prompt_tokens = 64, .max_gen_tokens = 4 });
        _ = sched.admitWaiting();
        // Wrong request_id MUST NOT cancel or commit slot 0!
        try std.testing.expect(!sched.markSlotCancelledChecked(0, 9999));
        try std.testing.expect(!sched.commitPrefillChunkChecked(0, 9999, 64, 100, false));
        try std.testing.expectEqual(@as(usize, 1), sched.activePrefillCount());
        // Matching request_id commits prefill into decode cleanly
        try std.testing.expect(sched.commitPrefillChunkChecked(0, 4001, 64, 100, false));
        try std.testing.expect(!sched.commitDecodeSlotChecked(0, 9999, 1, false));
        try std.testing.expect(!sched.commitDecodeSlotChecked(0, 4001, 1, false));
        try std.testing.expect(sched.markSlotCancelledChecked(0, 4001));
        try std.testing.expect(sched.reapCancelledSlots() != 0);
        try std.testing.expectEqual(@as(usize, 0), sched.occupiedCount());
    }

    // A2B-5: Context-length / i32 overflow rejection + per-slot decode_k_eff clamping to max_gen - gen
    {
        var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
            .max_slots = 8,
            .gpu_tier = .rtx5090_1x,
            .max_context_tokens = 8192,
        });
        defer sched.deinit();

        // Exceeds max_context_tokens (8192) -> error.InvalidRequest
        try std.testing.expectError(error.InvalidRequest, sched.enqueueRequest(.{
            .request_id = 5001,
            .prompt_tokens = 8000,
            .max_gen_tokens = 200,
        }));
        // u32 overflow / > maxInt(i32) -> error.InvalidRequest
        try std.testing.expectError(error.InvalidRequest, sched.enqueueRequest(.{
            .request_id = 5002,
            .prompt_tokens = std.math.maxInt(u32),
            .max_gen_tokens = 16,
        }));

        // Valid request with max_gen_tokens = 3 -> after prefill gen_tokens=1 -> rem_gen=2 -> decode_k_eff clamped to 2 (not 16!)
        try sched.enqueueRequest(.{
            .request_id = 5003,
            .prompt_tokens = 64,
            .max_gen_tokens = 3,
        });
        const p0 = sched.planNextTick();
        try std.testing.expect(sched.commitPrefillChunk(@intCast(p0.prefill_slot_id), 64, 1000, false));
        const p1 = sched.planNextTick();
        try std.testing.expectEqual(@as(i32, 1), p1.num_decode_slots);
        try std.testing.expectEqual(@as(i32, 15), p1.batch_draft_k);
        try std.testing.expectEqual(@as(i32, 2), p1.decode_k_eff[0]); // Clamped to max_gen(3) - gen(1) = 2!
    }
}

test "Wave 10 TP/PCIe vs NVLink selectBatchDraftKForTp & adaptivePrefillChunkSize" {
    // TP=1 matches selectBatchDraftK across B=0..64
    for (0..65) |b| {
        const ref = selectBatchDraftK(b, 15, 0, .rtx5090_1x, false);
        const got = selectBatchDraftKForTp(b, 15, 0, .rtx5090_1x, false, 1, false);
        try std.testing.expectEqual(ref, got);
    }

    // TP=2 PCIe (2x RTX 5090 PINNED_ZC): B=1->15, B=2..8->3, B=9..64->0 (pure AR 1,930.5 tok/s!)
    try std.testing.expectEqual(@as(i32, 15), selectBatchDraftKForTp(1, 15, 0, .rtx5090_1x, false, 2, false));
    for (2..9) |b| {
        try std.testing.expectEqual(@as(i32, 3), selectBatchDraftKForTp(b, 15, 0, .rtx5090_1x, false, 2, false));
    }
    for (9..65) |b| {
        try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTp(b, 15, 0, .rtx5090_1x, false, 2, false));
    }

    // TP=4 PCIe (4x RTX 5090 PINNED_ZC+SHARP_L3): B=1->15, B=2..4->3 (M<=16), B=5..64->0 (pure AR 1,287/2,391/4,007 tok/s!)
    try std.testing.expectEqual(@as(i32, 15), selectBatchDraftKForTp(1, 15, 0, .rtx5090_4x, false, 4, false));
    for (2..5) |b| {
        try std.testing.expectEqual(@as(i32, 3), selectBatchDraftKForTp(b, 15, 0, .rtx5090_4x, false, 4, false));
    }
    for (5..65) |b| {
        try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTp(b, 15, 0, .rtx5090_4x, false, 4, false));
    }

    // TP=2/4 NVLink (p2p_mesh_full=true, 4x RTX 5090 P2P): higher K allowed at B=2..8, B=9..16 TP=2->3, TP=4->0
    try std.testing.expectEqual(@as(i32, 7), selectBatchDraftKForTp(4, 15, 0, .rtx5090_4x, false, 4, true));
    try std.testing.expectEqual(@as(i32, 3), selectBatchDraftKForTp(8, 15, 0, .rtx5090_4x, false, 4, true));
    try std.testing.expectEqual(@as(i32, 3), selectBatchDraftKForTp(16, 15, 0, .rtx5090_4x, false, 2, true));
    try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTp(16, 15, 0, .rtx5090_4x, false, 4, true));

    // Negative override (-1) explicitly forces K=0 for B>=2 while keeping B=1 at K=15
    try std.testing.expectEqual(@as(i32, 15), selectBatchDraftKForTp(1, 15, -1, .rtx5090_1x, false, 1, false));
    try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTp(4, 15, -1, .rtx5090_1x, false, 1, false));

    // Exhaustive M <= 64 invariant across all (tp_size, p2p, tier, override, B)
    const tps = [_]i32{ 1, 2, 4, 8 };
    const tiers = [_]GpuTier{ .gb10_spark, .rtx5090_1x, .rtx5090_4x };
    for (tps) |tp| {
        for ([_]bool{ false, true }) |p2p| {
            for (tiers) |tier| {
                for ([_]i32{ -1, 0, 1, 3, 7, 15 }) |ov| {
                    for (1..65) |b| {
                        const k = selectBatchDraftKForTp(b, 15, ov, tier, false, tp, p2p);
                        try std.testing.expect(k >= 0);
                        try std.testing.expect(b * @as(usize, @intCast(k + 1)) <= SWEET_SPOT_M);
                    }
                }
            }
        }
    }

    // rtx5090_4x caps long_prefill chunks to 256 tok (<60 ms mixed interactive SLA), keeps interactive/standard at 512
    try std.testing.expectEqual(@as(u32, 256), adaptivePrefillChunkSize(.rtx5090_4x, 512, 0, .long_prefill));
    try std.testing.expectEqual(@as(u32, 512), adaptivePrefillChunkSize(.rtx5090_4x, 512, 4, .standard));
    try std.testing.expectEqual(@as(u32, 512), adaptivePrefillChunkSize(.rtx5090_4x, 512, 4, .interactive));
    try std.testing.expectEqual(@as(u32, 512), adaptivePrefillChunkSize(.rtx5090_1x, 512, 16, .long_prefill));
}

test "PR13 unlocked single-GPU M_tot > 64 selectBatchDraftKForTpMaxM invariants" {
    // At max_batch_m=512 on tp=1: B=16->K=7 (M=128), B=32->K=7 (M=256), B=64->K=3 (M=256)
    try std.testing.expectEqual(@as(i32, 15), selectBatchDraftKForTpMaxM(1, 15, 0, .gb10_spark, false, 1, false, MAX_BATCH_SPEC_TOKENS));
    try std.testing.expectEqual(@as(i32, 7), selectBatchDraftKForTpMaxM(16, 15, 0, .gb10_spark, false, 1, false, MAX_BATCH_SPEC_TOKENS));
    try std.testing.expectEqual(@as(i32, 7), selectBatchDraftKForTpMaxM(32, 15, 0, .gb10_spark, false, 1, false, MAX_BATCH_SPEC_TOKENS));
    try std.testing.expectEqual(@as(i32, 3), selectBatchDraftKForTpMaxM(64, 15, 0, .gb10_spark, false, 1, false, MAX_BATCH_SPEC_TOKENS));

    // tp >= 2 keeps Wave 10 PCIe/NVLink M <= 64 caps untouched even when max_batch_m=512!
    try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTpMaxM(16, 15, 0, .rtx5090_4x, false, 4, false, MAX_BATCH_SPEC_TOKENS));
    try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTpMaxM(16, 15, 0, .rtx5090_1x, false, 2, false, MAX_BATCH_SPEC_TOKENS));
    try std.testing.expectEqual(@as(i32, 0), selectBatchDraftKForTpMaxM(64, 15, 0, .rtx5090_1x, false, 2, true, MAX_BATCH_SPEC_TOKENS));

    // Exhaustive bound check across all caps {64, 128, 256, 512}, overrides, tiers, interleave, B=1..64
    const caps = [_]u32{ 64, 128, 256, 512 };
    const tiers = [_]GpuTier{ .gb10_spark, .rtx5090_1x, .rtx5090_4x };
    for (caps) |cap| {
        for (tiers) |tier| {
            for ([_]bool{ false, true }) |inter| {
                for ([_]i32{ -1, 0, 1, 3, 7, 15 }) |ov| {
                    for (1..65) |b| {
                        const k = selectBatchDraftKForMaxM(b, 15, ov, tier, inter, cap);
                        try std.testing.expect(k >= 0);
                        try std.testing.expect(b * @as(usize, @intCast(k + 1)) <= cap);
                        try std.testing.expect(b * @as(usize, @intCast(k + 1)) <= MAX_BATCH_SPEC_TOKENS);
                    }
                }
            }
        }
    }

    // End-to-end 64-slot lifecycle with max_batch_m=512: zero leaks, exceeds M=64, stays <= 512!
    var sched = try ChunkedBatchScheduler.init(std.testing.allocator, .{
        .max_slots = 64,
        .gpu_tier = .gb10_spark,
        .max_batch_m = MAX_BATCH_SPEC_TOKENS,
        .tp_size = 1,
    });
    defer sched.deinit();
    for (0..64) |i| {
        try sched.enqueueRequest(.{
            .request_id = @intCast(i + 1),
            .prompt_tokens = 128,
            .max_gen_tokens = 16,
            .arrival_us = i * 100,
        });
    }
    var saw_over_64 = false;
    var ticks: usize = 0;
    while (ticks < 2000) : (ticks += 1) {
        const plan = sched.planNextTick();
        if (plan.mode() == .idle) break;
        try std.testing.expect(plan.m_decode_tokens <= @as(i32, MAX_BATCH_SPEC_TOKENS));
        if (plan.m_decode_tokens > @as(i32, SWEET_SPOT_M)) saw_over_64 = true;
        for (plan.decodeSlotsSlice()) |sid| _ = sched.commitDecodeSlot(@intCast(sid), 1, false);
        if (plan.prefill_slot_id >= 0) {
            _ = sched.commitPrefillChunk(@intCast(plan.prefill_slot_id), @intCast(plan.prefill_chunk_len), ticks * 1000, false);
        }
    }
    try std.testing.expect(saw_over_64);
    try std.testing.expectEqual(@as(u64, 64), sched.stats.requests_completed);
    try std.testing.expectEqual(@as(u64, 0), sched.occupiedSlotsMask());
}

test "PR21 P0: defaultBatchMaxM SM-count and TP-size policy" {
    // Low-SM bandwidth-bound single-GPU parts unlock M <= 512
    try std.testing.expectEqual(@as(usize, 512), defaultBatchMaxM(1, 48)); // DGX Spark GB10
    try std.testing.expectEqual(@as(usize, 512), defaultBatchMaxM(0, 48));
    try std.testing.expectEqual(@as(usize, 512), defaultBatchMaxM(1, 64)); // Inclusive cap

    // Higher-SM single-GPU parts keep SWEET_SPOT_M = 64
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 65));
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 82)); // RTX 3090
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 128)); // RTX 4090
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 128)); // RTX 4090
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 170)); // RTX 5090
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 170)); // RTX 5090

    // TP >= 2 and unknown SM count (0) always default safely to 64
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(2, 48));
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(2, 170));
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(4, 48));
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(4, 148));
    try std.testing.expectEqual(@as(usize, 64), defaultBatchMaxM(1, 0));
}
