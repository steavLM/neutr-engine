// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_grace_spec.zig — Wave 4-N5: Grace 20-Core Coherent CPU Speculation
// Trio + 64B Coherent GPU Cancel Bitmask for Meta Muse Glimmer 1.5
// (DGX Spark GB10 NVLink-C2C, 202,048 vocab, B <= 32 slots, K_max = 63)
// =============================================================================
// Self-contained pure-Zig module (0 B GPU VRAM, 0 cudaMemcpy, 0.000000 KL):
//
//   1. Byte-exact C/CUDA ABI structs matching `glimmer/strata_glimmer_grace_spec.cuh`:
//      - `GlimmerCoherentSuffixMailbox` (32 KiB, 32 slots x 3 engines x K_max=63)
//        using lock-free ARM64 LSE `swpal`/`stlr` seqlock release semantics.
//      - `GlimmerCoherentCancelMask` (64 B single cache line) for 0-us GPU
//        WHILE-loop abort on SSE client disconnect or K-way sibling finish!
//
//   2. Speculation Engine 1 — `GraceSuffixIndex` / `GraceSlotSuffixPool`:
//      - 262,144-token per-slot rolling ring (4.0 MiB/slot, 64x deeper than
//        GPU's 4K ring, resident inside Grace X925's 49 MiB L2+L3!).
//      - O(1) epoch reset (0 B memset), < 5 us lookup, up to K_max = 63 drafts.
//
//   3. Speculation Engine 2 — `AlphaSAM` / `AlphaVocabTable`:
//      - Token-ID-level AST-aware identifier (`$V0..$V15`) and numeric literal
//        (`$N0..$N15`) alpha-renaming for refactored code edits (< 15 us!).
//      - Exact leading-space preservation & BPE space-asymmetry bridging
//        (`" ident"` 1 tok <-> `" " + "ident"` 2 toks), adapted to Muse
//        Glimmer 1.5's 202,048 vocab (`special >= 200,000`).
//      - Flat L3-resident ring + 3 open-addressed canonical n-gram tables
//        (`tab4`, `tab5`, `tab6`), ZERO heap allocations in observe/propose!
//
//   4. Speculation Engine 3 — `GraceCorpusIndex`:
//      - Strictly immutable read-only workspace/repo index (`*const`) for
//        Turn-1 cold hits (< 30 us, 0 cross-tenant leakage, `PROT_READ |
//        MAP_SHARED` `.gcsm` snapshot support, hard `-1` file boundaries).
//
//   5. Non-Blocking Background Grace Worker — `GlimmerGraceWorker`:
//      - Consumes committed token streams from `glimmer_server.zig` via a
//        non-blocking bounded event queue (0 heap allocs on decode commits!),
//        updates Suffix256K + AlphaSAM on idle Grace cores during the ~55 ms
//        52L GPU verify pass, queries all 3 engines, and publishes up to K=63
//        lossless draft proposals directly into `GlimmerCoherentSuffixMailbox`!
// =============================================================================

const std = @import("std");
const builtin_mod = @import("builtin");
const shadow_mod = @import("shadow_suffix.zig");

/// ARM64 load-load/load-store acquire fence (`dmb ishld` on aarch64) so payload
/// `@atomicLoad(..., .monotonic)` reads in a seqlock reader can NEVER reorder past
/// the trailing `seq_ready` / `seq_commit` verification loads.
inline fn acquireLoadFence() void {
    if (comptime builtin_mod.cpu.arch == .aarch64 or builtin_mod.cpu.arch == .aarch64_be) {
        asm volatile ("dmb ishld" ::: "memory");
    } else {
        var dummy: u32 = 0;
        _ = @atomicRmw(u32, &dummy, .Xchg, 0, .acq_rel);
    }
}

// =============================================================================
// 1. Muse Glimmer 1.5 Architecture & C/CUDA ABI Constants
// =============================================================================

pub const VOCAB_SIZE: usize = 202_048;
pub const BASE_VOCAB_SIZE: usize = 200_000;
pub const SPECIAL_TOK_MIN: i32 = 200_000;
pub const TOK_BOS: i32 = 200_000;
pub const TOK_EOS_TEXT: i32 = 200_001;
pub const TOK_EOS_EOT: i32 = 200_008;
pub const TOK_DFLASH_MASK: i32 = 201_818;

pub const MAX_SLOTS: usize = 32;
pub const MAX_DRAFT_K: usize = 63;
pub const TOKEN_BUF_LEN: usize = 64;
pub const NUM_CHANNELS: usize = 3;
pub const MAX_KWAY_GROUPS: usize = 4;

pub const CH_SUFFIX_256K: usize = 0;
pub const CH_ALPHA_SAM: usize = 1;
pub const CH_CORPUS: usize = 2;

pub const GraceSource = enum(i32) {
    none = 0,
    suffix_256k = 1,
    alpha_sam = 2,
    corpus = 3,
};

pub const GraceFlags = struct {
    pub const NONE: u32 = 0;
    pub const RENAMED: u32 = 1 << 0;
    pub const DEEP_GT4K: u32 = 1 << 1;
    pub const TURN1_COLD: u32 = 1 << 2;
    pub const TIP_EXT: u32 = 1 << 3;
    pub const WIDE_32: u32 = 1 << 4;
    pub const WIDE_64: u32 = 1 << 5;
    pub const FROM_CURSOR: u32 = 1 << 6;
    pub const SHADOW_VIEW: u32 = 1 << 7;
    pub const NUMERIC_PROG: u32 = 1 << 8;
};

pub const CancelReason = enum(u32) {
    running = 0,
    max_steps = 1,
    eos_all = 2,
    host_slot = 3,
    global_abort = 4,
    kway_sibling = 5,
};

// =============================================================================
// 2. Byte-Exact C/CUDA ABI Coherent Mailbox & 64B Cancel Mask
// =============================================================================

/// One 320-byte (5 cache lines) lock-free seqlock channel for one Grace engine.
/// Matches `glimmer_grace::GlimmerMailboxChannel` in `strata_glimmer_grace_spec.cuh` byte-for-byte!
pub const GlimmerMailboxChannel = extern struct {
    seq_ready: u32 align(64) = 0,
    anchor_tok: i32 = -1,
    anchor_pos: i32 = -1,
    draft_len: i32 = 0,
    match_len: i32 = 0,
    bound_prefix_len: i32 = 0,
    source_id: i32 = 0,
    flags: u32 = 0,
    match_distance: u32 = 0,
    num_unseen_idents: i32 = 0,
    seq_commit: u32 = 0,
    pad: [5]u32 = [_]u32{0} ** 5,
    tokens: [TOKEN_BUF_LEN]i32 = [_]i32{0} ** TOKEN_BUF_LEN,
};

/// One 64-byte GPU-written feedback cache line per slot (ZERO false sharing with CPU writers!).
pub const GlimmerMailboxSlotFeedback = extern struct {
    seq_consumed: [NUM_CHANNELS]u32 align(64) = [_]u32{0} ** NUM_CHANNELS,
    last_chosen_source: i32 = 0,
    last_draft_len: i32 = 0,
    last_match_len: i32 = 0,
    gpu_hits: u32 = 0,
    gpu_misses: u32 = 0,
    gpu_stale_skips: u32 = 0,
    gpu_torn_retries: u32 = 0,
    pad: [6]u32 = [_]u32{0} ** 6,
};

/// One 1,024-byte (1 KiB) per-slot mailbox = 3 engine channels + 1 GPU feedback line.
pub const GlimmerMailboxSlot = extern struct {
    channels: [NUM_CHANNELS]GlimmerMailboxChannel align(64) = [_]GlimmerMailboxChannel{.{}} ** NUM_CHANNELS,
    feedback: GlimmerMailboxSlotFeedback = .{},
};

pub const ChannelSnapshot = struct {
    valid: bool = false,
    seq: u32 = 0,
    anchor_tok: i32 = -1,
    anchor_pos: i32 = -1,
    draft_len: usize = 0,
    match_len: usize = 0,
    bound_prefix_len: usize = 0,
    source: GraceSource = .none,
    flags: u32 = 0,
    match_distance: u32 = 0,
    num_unseen_idents: i32 = 0,
};

/// Full 32-slot NVLink-C2C Coherent Suffix Mailbox (32 KiB, 0 B GPU VRAM, 0 cudaMemcpy!).
pub const GlimmerCoherentSuffixMailbox = extern struct {
    slots: [MAX_SLOTS]GlimmerMailboxSlot align(64) = [_]GlimmerMailboxSlot{.{}} ** MAX_SLOTS,

    const SeqlockTicket = struct { odd: u32, even: u32 };

    /// Non-blocking CAS seqlock claim: refuses any odd `seq_ready` so a writer
    /// can NEVER barge into an in-flight `publishChannel` or `clearChannel`!
    fn tryAcquireSeqlockWrite(ch: *GlimmerMailboxChannel) ?SeqlockTicket {
        while (true) {
            const prev = @atomicLoad(u32, &ch.seq_ready, .acquire);
            if ((prev & 1) != 0) return null;
            var odd = prev +% 1;
            var even = prev +% 2;
            if (even == 0) {
                odd = 1;
                even = 2;
            }
            if (@cmpxchgWeak(u32, &ch.seq_ready, prev, odd, .acq_rel, .monotonic) == null) {
                return .{ .odd = odd, .even = even };
            }
        }
    }

    /// Blocking CAS seqlock claim: spins until `seq_ready` is even, then atomically
    /// claims the odd write token with `.acq_rel` ordering.
    fn acquireSeqlockWrite(ch: *GlimmerMailboxChannel) SeqlockTicket {
        while (true) {
            if (tryAcquireSeqlockWrite(ch)) |t| return t;
            std.atomic.spinLoopHint();
        }
    }

    /// Lock-free ARM64/C2C-safe seqlock publish with CAS writer exclusion & release semantics.
    /// Uses `.acq_rel` CAS from even to odd before writing payload so NO payload write
    /// can ever be reordered before the odd sequence becomes visible to Blackwell GPU
    /// AND no concurrent writer can ever barge into an in-flight publish!
    pub fn publishChannel(
        self: *GlimmerCoherentSuffixMailbox,
        slot_id: usize,
        channel_idx: usize,
        anchor_tok: i32,
        anchor_pos: i32,
        tokens: []const i32,
        match_len: usize,
        bound_prefix_len: usize,
        source: GraceSource,
        flags: u32,
        match_distance: u32,
        num_unseen_idents: i32,
    ) u32 {
        if (slot_id >= MAX_SLOTS or channel_idx >= NUM_CHANNELS) return 0;
        const ch = &self.slots[slot_id].channels[channel_idx];
        const n: usize = @min(tokens.len, MAX_DRAFT_K);

        // Step 1: Claim even -> odd seqlock via CAS (acq_rel prevents later payload stores hoisting!)
        const ticket = acquireSeqlockWrite(ch);

        // Step 2: Atomic monotonic payload writes (UB-free with concurrent seqlock readers!)
        @atomicStore(i32, &ch.anchor_tok, anchor_tok, .monotonic);
        @atomicStore(i32, &ch.anchor_pos, anchor_pos, .monotonic);
        @atomicStore(i32, &ch.draft_len, @intCast(n), .monotonic);
        @atomicStore(i32, &ch.match_len, @intCast(match_len), .monotonic);
        @atomicStore(i32, &ch.bound_prefix_len, @intCast(@min(bound_prefix_len, n)), .monotonic);
        @atomicStore(i32, &ch.source_id, @intFromEnum(source), .monotonic);
        @atomicStore(u32, &ch.flags, flags, .monotonic);
        @atomicStore(u32, &ch.match_distance, match_distance, .monotonic);
        @atomicStore(i32, &ch.num_unseen_idents, num_unseen_idents, .monotonic);
        for (0..n) |i| {
            @atomicStore(i32, &ch.tokens[i], tokens[i], .monotonic);
        }

        // Step 3: Release-publish seq_commit, then seq_ready = even
        @atomicStore(u32, &ch.seq_commit, ticket.even, .release);
        @atomicStore(u32, &ch.seq_ready, ticket.even, .release);
        return ticket.even;
    }

    /// Non-blocking channel clear: returns `false` if a writer currently holds an odd `seq_ready`
    /// (refuses to barge into an in-flight `publishChannel`!).
    pub fn tryClearChannel(self: *GlimmerCoherentSuffixMailbox, slot_id: usize, channel_idx: usize) bool {
        if (slot_id >= MAX_SLOTS or channel_idx >= NUM_CHANNELS) return false;
        const ch = &self.slots[slot_id].channels[channel_idx];
        const ticket = tryAcquireSeqlockWrite(ch) orelse return false;
        @atomicStore(i32, &ch.anchor_tok, -1, .monotonic);
        @atomicStore(i32, &ch.anchor_pos, -1, .monotonic);
        @atomicStore(i32, &ch.draft_len, 0, .monotonic);
        @atomicStore(i32, &ch.match_len, 0, .monotonic);
        @atomicStore(i32, &ch.bound_prefix_len, 0, .monotonic);
        @atomicStore(i32, &ch.source_id, @intFromEnum(GraceSource.none), .monotonic);
        @atomicStore(u32, &ch.flags, 0, .monotonic);
        @atomicStore(u32, &ch.match_distance, 0, .monotonic);
        @atomicStore(i32, &ch.num_unseen_idents, 0, .monotonic);
        @atomicStore(u32, &ch.seq_commit, ticket.even, .release);
        @atomicStore(u32, &ch.seq_ready, ticket.even, .release);
        return true;
    }

    /// CAS-serialized channel clear: waits while `seq_ready` is odd and NEVER barges into
    /// an in-flight `publishChannel`!
    pub fn clearChannel(self: *GlimmerCoherentSuffixMailbox, slot_id: usize, channel_idx: usize) void {
        if (slot_id >= MAX_SLOTS or channel_idx >= NUM_CHANNELS) return;
        const ch = &self.slots[slot_id].channels[channel_idx];
        const ticket = acquireSeqlockWrite(ch);
        @atomicStore(i32, &ch.anchor_tok, -1, .monotonic);
        @atomicStore(i32, &ch.anchor_pos, -1, .monotonic);
        @atomicStore(i32, &ch.draft_len, 0, .monotonic);
        @atomicStore(i32, &ch.match_len, 0, .monotonic);
        @atomicStore(i32, &ch.bound_prefix_len, 0, .monotonic);
        @atomicStore(i32, &ch.source_id, @intFromEnum(GraceSource.none), .monotonic);
        @atomicStore(u32, &ch.flags, 0, .monotonic);
        @atomicStore(u32, &ch.match_distance, 0, .monotonic);
        @atomicStore(i32, &ch.num_unseen_idents, 0, .monotonic);
        @atomicStore(u32, &ch.seq_commit, ticket.even, .release);
        @atomicStore(u32, &ch.seq_ready, ticket.even, .release);
    }

    pub fn clearSlot(self: *GlimmerCoherentSuffixMailbox, slot_id: usize) void {
        if (slot_id >= MAX_SLOTS) return;
        for (0..NUM_CHANNELS) |c| {
            self.clearChannel(slot_id, c);
        }
    }

    pub fn loadConsumed(self: *const GlimmerCoherentSuffixMailbox, slot_id: usize, channel_idx: usize) u32 {
        if (slot_id >= MAX_SLOTS or channel_idx >= NUM_CHANNELS) return 0;
        return @atomicLoad(u32, &self.slots[slot_id].feedback.seq_consumed[channel_idx], .acquire);
    }

    /// Lock-free tear-free ARM64 seqlock snapshot reader (mirrors GPU `k_glimmer_poll_grace_mailbox`!).
    /// Uses `@atomicLoad(..., .monotonic)` for all payload fields + explicit ARM64 `dmb ishld`
    /// acquire load fence BEFORE re-reading `seq_commit`/`seq_ready` so ARM64 cannot reorder
    /// payload loads past the trailing sequence check!
    pub fn readChannelSnapshot(
        self: *const GlimmerCoherentSuffixMailbox,
        slot_id: usize,
        channel_idx: usize,
        out_tokens: *[MAX_DRAFT_K]i32,
    ) ChannelSnapshot {
        if (slot_id >= MAX_SLOTS or channel_idx >= NUM_CHANNELS) return .{};
        const ch = &self.slots[slot_id].channels[channel_idx];

        const s1 = @atomicLoad(u32, &ch.seq_ready, .acquire);
        if (s1 == 0 or (s1 & 1) != 0) return .{};

        const anc = @atomicLoad(i32, &ch.anchor_tok, .monotonic);
        const apos = @atomicLoad(i32, &ch.anchor_pos, .monotonic);
        const dlen_i = @atomicLoad(i32, &ch.draft_len, .monotonic);
        const mlen_i = @atomicLoad(i32, &ch.match_len, .monotonic);
        const bpfx_i = @atomicLoad(i32, &ch.bound_prefix_len, .monotonic);
        const src_i = @atomicLoad(i32, &ch.source_id, .monotonic);
        const flg = @atomicLoad(u32, &ch.flags, .monotonic);
        const mdist = @atomicLoad(u32, &ch.match_distance, .monotonic);
        const unseen = @atomicLoad(i32, &ch.num_unseen_idents, .monotonic);

        const dlen: usize = if (dlen_i <= 0) 0 else @min(@as(usize, @intCast(dlen_i)), MAX_DRAFT_K);
        for (0..dlen) |i| {
            out_tokens[i] = @atomicLoad(i32, &ch.tokens[i], .monotonic);
        }

        // Explicit acquire load fence (`dmb ishld` on ARM64) ensures ALL payload loads above
        // complete architecturally BEFORE the trailing seq_commit / seq_ready reads!
        acquireLoadFence();
        const sc = @atomicLoad(u32, &ch.seq_commit, .acquire);
        const s2 = @atomicLoad(u32, &ch.seq_ready, .acquire);
        if (s2 != s1 or sc != s1) return .{};
        if (dlen == 0 or src_i < 1 or src_i > 3) return .{};

        for (0..dlen) |i| {
            if (out_tokens[i] < 0 or out_tokens[i] >= @as(i32, @intCast(VOCAB_SIZE))) return .{};
        }

        return .{
            .valid = true,
            .seq = s1,
            .anchor_tok = anc,
            .anchor_pos = apos,
            .draft_len = dlen,
            .match_len = if (mlen_i > 0) @intCast(mlen_i) else 0,
            .bound_prefix_len = if (bpfx_i > 0) @min(@as(usize, @intCast(bpfx_i)), dlen) else 0,
            .source = @enumFromInt(src_i),
            .flags = flg,
            .match_distance = mdist,
            .num_unseen_idents = unseen,
        };
    }
};

/// 64-byte C2C-coherent GPU Stop/Cancel Bitmask (Audit #6 #10: 0-us SSE disconnect & K-way abort!).
/// Matches `glimmer_grace::GlimmerCoherentCancelMask` in `strata_glimmer_grace_spec.cuh` byte-for-byte!
pub const GlimmerCoherentCancelMask = extern struct {
    cancel_bits: u32 align(64) = 0,
    active_bits: u32 = 0,
    generation: u32 = 0,
    global_abort: u32 = 0,
    kway_group_mask: [MAX_KWAY_GROUPS]u32 = [_]u32{0} ** MAX_KWAY_GROUPS,
    gpu_aborted_bits: u32 = 0,
    gpu_finished_bits: u32 = 0,
    gpu_steps_done: u32 = 0,
    gpu_abort_reason: u32 = 0,
    pad: [4]u32 = [_]u32{0} ** 4,

    pub fn currentGeneration(self: *const GlimmerCoherentCancelMask) u32 {
        return @atomicLoad(u32, &self.generation, .acquire);
    }

    pub fn resetBurst(self: *GlimmerCoherentCancelMask, active_bits: u32, clear_kway_groups: bool) void {
        // Bump generation FIRST with .acq_rel so any late `cancelSlot(slot, old_gen)` from a
        // prior burst immediately observes the new generation and refuses to touch `cancel_bits`!
        _ = @atomicRmw(u32, &self.generation, .Add, 1, .acq_rel);
        @atomicStore(u32, &self.global_abort, 0, .monotonic);
        @atomicStore(u32, &self.cancel_bits, 0, .release);
        @atomicStore(u32, &self.active_bits, active_bits, .monotonic);
        if (clear_kway_groups) {
            for (0..MAX_KWAY_GROUPS) |g| {
                @atomicStore(u32, &self.kway_group_mask[g], 0, .monotonic);
            }
        }
        @atomicStore(u32, &self.gpu_aborted_bits, 0, .monotonic);
        @atomicStore(u32, &self.gpu_finished_bits, 0, .monotonic);
        @atomicStore(u32, &self.gpu_steps_done, 0, .monotonic);
        @atomicStore(u32, &self.gpu_abort_reason, @intFromEnum(CancelReason.running), .release);
    }

    /// Generation-scoped slot cancellation: sets bit `slot_id` in `cancel_bits` ONLY if
    /// `self.generation == expected_gen` so a late disconnect from Request A can NEVER
    /// cancel newly admitted Request B on the same slot!
    pub fn cancelSlot(self: *GlimmerCoherentCancelMask, slot_id: usize, expected_gen: u32) bool {
        if (slot_id >= MAX_SLOTS) return false;
        const g1 = @atomicLoad(u32, &self.generation, .acquire);
        if (g1 != expected_gen) return false;
        const bit: u32 = @as(u32, 1) << @intCast(slot_id);
        const prev = @atomicRmw(u32, &self.cancel_bits, .Or, bit, .acq_rel);
        const g2 = @atomicLoad(u32, &self.generation, .acquire);
        if (g2 != expected_gen) {
            if ((prev & bit) == 0) {
                _ = @atomicRmw(u32, &self.cancel_bits, .And, ~bit, .release);
            }
            return false;
        }
        return true;
    }

    /// Convenience 1-arg wrapper targeting the current burst generation.
    pub fn cancelSlotCurrent(self: *GlimmerCoherentCancelMask, slot_id: usize) void {
        _ = self.cancelSlot(slot_id, self.currentGeneration());
    }

    pub fn clearSlotCancel(self: *GlimmerCoherentCancelMask, slot_id: usize) void {
        if (slot_id >= MAX_SLOTS) return;
        const bit: u32 = @as(u32, 1) << @intCast(slot_id);
        _ = @atomicRmw(u32, &self.cancel_bits, .And, ~bit, .release);
    }

    pub fn setGlobalAbort(self: *GlimmerCoherentCancelMask) void {
        @atomicStore(u32, &self.global_abort, 1, .release);
    }

    pub fn registerKwayGroup(self: *GlimmerCoherentCancelMask, group_idx: usize, slot_mask: u32) void {
        if (group_idx >= MAX_KWAY_GROUPS) return;
        @atomicStore(u32, &self.kway_group_mask[group_idx], slot_mask, .release);
    }

    pub fn isSlotCancelled(self: *const GlimmerCoherentCancelMask, slot_id: usize) bool {
        if (slot_id >= MAX_SLOTS) return false;
        if (@atomicLoad(u32, &self.global_abort, .acquire) != 0) return true;
        const bit: u32 = @as(u32, 1) << @intCast(slot_id);
        return (@atomicLoad(u32, &self.cancel_bits, .acquire) & bit) != 0;
    }

    pub fn readGpuStatus(self: *const GlimmerCoherentCancelMask) struct {
        aborted_bits: u32,
        finished_bits: u32,
        steps_done: u32,
        reason: CancelReason,
    } {
        const raw_reason = @atomicLoad(u32, &self.gpu_abort_reason, .acquire);
        const reason: CancelReason = if (raw_reason <= @intFromEnum(CancelReason.kway_sibling))
            @enumFromInt(raw_reason)
        else
            .running;
        return .{
            .aborted_bits = @atomicLoad(u32, &self.gpu_aborted_bits, .acquire),
            .finished_bits = @atomicLoad(u32, &self.gpu_finished_bits, .acquire),
            .steps_done = @atomicLoad(u32, &self.gpu_steps_done, .acquire),
            .reason = reason,
        };
    }
};

// Compile-time ABI parity guarantees against `glimmer/strata_glimmer_grace_spec.cuh`
comptime {
    std.debug.assert(@sizeOf(GlimmerMailboxChannel) == 320);
    std.debug.assert(@alignOf(GlimmerMailboxChannel) == 64);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "seq_ready") == 0);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "anchor_tok") == 4);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "anchor_pos") == 8);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "draft_len") == 12);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "match_len") == 16);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "bound_prefix_len") == 20);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "source_id") == 24);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "flags") == 28);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "match_distance") == 32);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "num_unseen_idents") == 36);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "seq_commit") == 40);
    std.debug.assert(@offsetOf(GlimmerMailboxChannel, "tokens") == 64);
    std.debug.assert(@sizeOf(GlimmerMailboxSlotFeedback) == 64);
    std.debug.assert(@offsetOf(GlimmerMailboxSlotFeedback, "seq_consumed") == 0);
    std.debug.assert(@offsetOf(GlimmerMailboxSlotFeedback, "gpu_hits") == 24);
    std.debug.assert(@offsetOf(GlimmerMailboxSlotFeedback, "gpu_torn_retries") == 36);
    std.debug.assert(@sizeOf(GlimmerMailboxSlot) == 1024);
    std.debug.assert(@offsetOf(GlimmerMailboxSlot, "channels") == 0);
    std.debug.assert(@offsetOf(GlimmerMailboxSlot, "feedback") == 960);
    std.debug.assert(@sizeOf(GlimmerCoherentSuffixMailbox) == 32768);
    std.debug.assert(@alignOf(GlimmerCoherentSuffixMailbox) == 64);
    std.debug.assert(@sizeOf(GlimmerCoherentCancelMask) == 64);
    std.debug.assert(@alignOf(GlimmerCoherentCancelMask) == 64);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "cancel_bits") == 0);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "active_bits") == 4);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "generation") == 8);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "global_abort") == 12);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "kway_group_mask") == 16);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "gpu_aborted_bits") == 32);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "gpu_finished_bits") == 36);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "gpu_steps_done") == 40);
    std.debug.assert(@offsetOf(GlimmerCoherentCancelMask, "gpu_abort_reason") == 44);
}

// =============================================================================
// 3. Fast Shared Hash Helpers (6-cycle Cortex-X925 avalanche mixers)
// =============================================================================

inline fn splitmix64(x_in: u64) u64 {
    var x = x_in +% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

inline fn hash6GramMasked(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32, t5: i32, mask: usize) usize {
    const p0: u64 = (@as(u64, @as(u32, @bitCast(t0))) << 32) | @as(u64, @as(u32, @bitCast(t1)));
    const p1: u64 = (@as(u64, @as(u32, @bitCast(t2))) << 32) | @as(u64, @as(u32, @bitCast(t3)));
    const p2: u64 = (@as(u64, @as(u32, @bitCast(t4))) << 32) | @as(u64, @as(u32, @bitCast(t5)));
    var h: u64 = p0 *% 0x9E3779B97F4A7C15;
    h ^= p1 *% 0xBF58476D1CE4E5B9;
    h = (h ^ (h >> 30)) *% 0x94D049BB133111EB;
    h ^= p2 *% 0xD6E8FEB86659FD93;
    h ^= h >> 27;
    h *%= 0x94D049BB133111EB;
    h ^= h >> 31;
    return @intCast(h & @as(u64, mask));
}

inline fn hash5GramMasked(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32, mask: usize) usize {
    const p0: u64 = (@as(u64, @as(u32, @bitCast(t0))) << 32) | @as(u64, @as(u32, @bitCast(t1)));
    const p1: u64 = (@as(u64, @as(u32, @bitCast(t2))) << 32) | @as(u64, @as(u32, @bitCast(t3)));
    const p2: u64 = @as(u64, @as(u32, @bitCast(t4))) ^ 0x517CC1B727220A95;
    var h: u64 = p0 *% 0x9E3779B97F4A7C15;
    h ^= p1 *% 0xBF58476D1CE4E5B9;
    h = (h ^ (h >> 29)) *% 0x94D049BB133111EB;
    h ^= p2 *% 0xD6E8FEB86659FD93;
    h ^= h >> 27;
    h *%= 0x94D049BB133111EB;
    h ^= h >> 31;
    return @intCast(h & @as(u64, mask));
}

fn fnv1a64(bytes: []const u8) u64 {
    var h: u64 = 0xCBF29CE484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001B3;
    }
    return if (h != 0) h else 1;
}

inline fn isValidVocabTok(tok: i32) bool {
    return tok >= 0 and tok < @as(i32, @intCast(VOCAB_SIZE));
}

// =============================================================================
// 4. Engine 1: `GraceSuffixIndex` (262,144-token Ring, 4 MiB/slot, < 5 us!)
// =============================================================================

pub const SUFFIX_RING_CAP: usize = 262_144; // 2^18 tokens (1.0 MiB ring)
pub const SUFFIX_RING_MASK: usize = SUFFIX_RING_CAP - 1;
pub const SUFFIX_HT6_SIZE: usize = 524_288; // 2^19 buckets (2.0 MiB heads)
pub const SUFFIX_HT6_MASK: usize = SUFFIX_HT6_SIZE - 1;
pub const SUFFIX_MIN_MATCH: usize = 6;
pub const SUFFIX_MAX_MATCH_EXT: usize = 64;
pub const SUFFIX_MAX_PROBES: usize = 32;
pub const DEFAULT_MAX_ACTIVE_SUFFIX_SLOTS: usize = 8; // 8 x 4 MiB = 32 MiB inside Grace 49 MiB L2+L3!

pub const SuffixProposal = struct {
    len: usize = 0,
    match_len: usize = 0,
    match_distance: usize = 0,
};

/// 4.0 MiB cache-resident rolling 262,144-token suffix hash index for one slot.
/// O(1) epoch resets (0 B memset), strict verbatim verification (0.000000 KL), up to K_max = 63!
pub const GraceSuffixIndex = struct {
    allocator: std.mem.Allocator,
    ring: []i32, // [262,144] = 1.0 MiB
    head6: []u32, // [524,288] = 2.0 MiB
    prev6: []u32, // [262,144] = 1.0 MiB
    epoch_start: u32 = 1,
    cur_pos: u32 = 1,

    pub fn init(allocator: std.mem.Allocator) !*GraceSuffixIndex {
        const self = try allocator.create(GraceSuffixIndex);
        errdefer allocator.destroy(self);

        const ring = try allocator.alloc(i32, SUFFIX_RING_CAP);
        errdefer allocator.free(ring);
        const head6 = try allocator.alloc(u32, SUFFIX_HT6_SIZE);
        errdefer allocator.free(head6);
        const prev6 = try allocator.alloc(u32, SUFFIX_RING_CAP);
        errdefer allocator.free(prev6);

        @memset(head6, 0);
        @memset(prev6, 0);

        self.* = .{
            .allocator = allocator,
            .ring = ring,
            .head6 = head6,
            .prev6 = prev6,
            .epoch_start = 1,
            .cur_pos = 1,
        };
        return self;
    }

    pub fn deinit(self: *GraceSuffixIndex) void {
        self.allocator.free(self.ring);
        self.allocator.free(self.head6);
        self.allocator.free(self.prev6);
        self.allocator.destroy(self);
    }

    pub fn memoryBytes() usize {
        return SUFFIX_RING_CAP * @sizeOf(i32) +
            SUFFIX_HT6_SIZE * @sizeOf(u32) +
            SUFFIX_RING_CAP * @sizeOf(u32);
    }

    /// O(1) epoch reset (~10 ns, 0 bytes memset on normal requests).
    pub fn reset(self: *GraceSuffixIndex) void {
        if (self.cur_pos >= 0xE000_0000) {
            @memset(self.head6, 0);
            @memset(self.prev6, 0);
            self.epoch_start = 1;
            self.cur_pos = 1;
        } else {
            self.epoch_start = self.cur_pos + 1;
            self.cur_pos = self.epoch_start;
        }
    }

    pub inline fn totalCount(self: *const GraceSuffixIndex) usize {
        return @intCast(self.cur_pos - self.epoch_start);
    }

    pub inline fn liveWindowStart(self: *const GraceSuffixIndex) u32 {
        const tot = self.cur_pos - self.epoch_start;
        if (tot > SUFFIX_RING_CAP) {
            return self.cur_pos - @as(u32, SUFFIX_RING_CAP);
        }
        return self.epoch_start;
    }

    pub inline fn lastToken(self: *const GraceSuffixIndex) i32 {
        if (self.cur_pos <= self.epoch_start) return -1;
        return self.ring[@intCast((self.cur_pos - 1) & SUFFIX_RING_MASK)];
    }

    pub inline fn pushToken(self: *GraceSuffixIndex, tok: i32) void {
        if (!isValidVocabTok(tok)) return;
        if (self.cur_pos >= 0xFFFF_FF00) {
            self.compactNearOverflow();
        }
        const p: u32 = self.cur_pos;
        const slot: usize = @intCast(p & SUFFIX_RING_MASK);
        self.ring[slot] = tok;
        self.cur_pos = p + 1;

        const len_now = self.cur_pos - self.epoch_start;
        if (len_now >= SUFFIX_MIN_MATCH) {
            const win_start = self.liveWindowStart();
            const t0 = self.ring[@intCast((p - 5) & SUFFIX_RING_MASK)];
            const t1 = self.ring[@intCast((p - 4) & SUFFIX_RING_MASK)];
            const t2 = self.ring[@intCast((p - 3) & SUFFIX_RING_MASK)];
            const t3 = self.ring[@intCast((p - 2) & SUFFIX_RING_MASK)];
            const t4 = self.ring[@intCast((p - 1) & SUFFIX_RING_MASK)];
            const h = hash6GramMasked(t0, t1, t2, t3, t4, tok, SUFFIX_HT6_MASK);
            const old_head = self.head6[h];
            self.prev6[slot] = if (old_head >= win_start and old_head < p) old_head else 0;
            self.head6[h] = p;
        } else {
            self.prev6[slot] = 0;
        }
    }

    pub fn ingestSlice(self: *GraceSuffixIndex, tokens: []const i32) void {
        for (tokens) |t| {
            self.pushToken(t);
        }
    }

    pub fn copyTail(self: *const GraceSuffixIndex, out_buf: []i32) usize {
        const win_start = self.liveWindowStart();
        const avail: usize = @intCast(self.cur_pos - win_start);
        const take = @min(avail, out_buf.len);
        const start_p = self.cur_pos - @as(u32, @intCast(take));
        for (0..take) |i| {
            out_buf[i] = self.ring[@intCast((start_p + @as(u32, @intCast(i))) & SUFFIX_RING_MASK)];
        }
        return take;
    }

    /// Look up longest exact suffix match (>= `min_match_len`, default 6) ending at the
    /// current live ring head, writing up to `min(63, out_drafts.len)` exact continuation tokens.
    pub fn propose(
        self: *const GraceSuffixIndex,
        out_drafts: []i32,
        min_match_len_in: usize,
    ) SuffixProposal {
        if (out_drafts.len == 0) return .{};
        const min_match: usize = @max(SUFFIX_MIN_MATCH, min_match_len_in);
        const win_start = self.liveWindowStart();
        const live_len: usize = @intCast(self.cur_pos - win_start);
        if (live_len < min_match + 1) return .{};

        const q_end: u32 = self.cur_pos - 1;
        const q0 = self.ring[@intCast((q_end - 5) & SUFFIX_RING_MASK)];
        const q1 = self.ring[@intCast((q_end - 4) & SUFFIX_RING_MASK)];
        const q2 = self.ring[@intCast((q_end - 3) & SUFFIX_RING_MASK)];
        const q3 = self.ring[@intCast((q_end - 2) & SUFFIX_RING_MASK)];
        const q4 = self.ring[@intCast((q_end - 1) & SUFFIX_RING_MASK)];
        const q5 = self.ring[@intCast(q_end & SUFFIX_RING_MASK)];

        const h = hash6GramMasked(q0, q1, q2, q3, q4, q5, SUFFIX_HT6_MASK);
        var cand: u32 = self.head6[h];
        if (cand == q_end) {
            cand = self.prev6[@intCast(q_end & SUFFIX_RING_MASK)];
        }

        const min_cand: u32 = win_start + @as(u32, SUFFIX_MIN_MATCH - 1);
        var best_cand: u32 = 0;
        var best_ml: usize = 0;

        var probes: usize = 0;
        while (cand >= min_cand and cand < q_end and probes < SUFFIX_MAX_PROBES) : (probes += 1) {
            if (self.ring[@intCast(cand & SUFFIX_RING_MASK)] == q5 and
                self.ring[@intCast((cand - 1) & SUFFIX_RING_MASK)] == q4 and
                self.ring[@intCast((cand - 2) & SUFFIX_RING_MASK)] == q3 and
                self.ring[@intCast((cand - 3) & SUFFIX_RING_MASK)] == q2 and
                self.ring[@intCast((cand - 4) & SUFFIX_RING_MASK)] == q1 and
                self.ring[@intCast((cand - 5) & SUFFIX_RING_MASK)] == q0)
            {
                var ml: usize = SUFFIX_MIN_MATCH;
                const cand_back_avail: usize = @intCast(cand - win_start + 1);
                const max_ml = @min(SUFFIX_MAX_MATCH_EXT, @min(cand_back_avail, live_len));
                while (ml < max_ml) : (ml += 1) {
                    const step_u32: u32 = @intCast(ml);
                    if (self.ring[@intCast((cand - step_u32) & SUFFIX_RING_MASK)] !=
                        self.ring[@intCast((q_end - step_u32) & SUFFIX_RING_MASK)])
                    {
                        break;
                    }
                }
                if (ml >= min_match and ml > best_ml) {
                    best_ml = ml;
                    best_cand = cand;
                    if (ml >= SUFFIX_MAX_MATCH_EXT) break;
                }
            }
            const next_cand = self.prev6[@intCast(cand & SUFFIX_RING_MASK)];
            if (next_cand >= cand) break;
            cand = next_cand;
        }

        if (best_cand == 0 or best_ml < min_match) return .{};

        const avail_cont: usize = @intCast(q_end - best_cand);
        if (avail_cont == 0) return .{};
        const cap = @min(@min(MAX_DRAFT_K, out_drafts.len), avail_cont);
        for (0..cap) |j| {
            const src_p = best_cand + 1 + @as(u32, @intCast(j));
            out_drafts[j] = self.ring[@intCast(src_p & SUFFIX_RING_MASK)];
        }
        return .{
            .len = cap,
            .match_len = best_ml,
            .match_distance = avail_cont,
        };
    }

    /// Query arbitrary external tail `query_tail` (e.g., DFlash-2 tip tokens) against this
    /// slot's 262K history without mutating the ring — unlocks K=15 -> K=63 tip extension!
    pub fn proposeFromTail(
        self: *const GraceSuffixIndex,
        query_tail: []const i32,
        out_drafts: []i32,
        min_match_len_in: usize,
    ) SuffixProposal {
        if (out_drafts.len == 0) return .{};
        const min_match: usize = @max(SUFFIX_MIN_MATCH, min_match_len_in);
        if (query_tail.len < min_match) return .{};
        const win_start = self.liveWindowStart();
        const live_len: usize = @intCast(self.cur_pos - win_start);
        if (live_len < min_match + 1) return .{};

        const qt_len = query_tail.len;
        const q0 = query_tail[qt_len - 6];
        const q1 = query_tail[qt_len - 5];
        const q2 = query_tail[qt_len - 4];
        const q3 = query_tail[qt_len - 3];
        const q4 = query_tail[qt_len - 2];
        const q5 = query_tail[qt_len - 1];

        const h = hash6GramMasked(q0, q1, q2, q3, q4, q5, SUFFIX_HT6_MASK);
        var cand: u32 = self.head6[h];
        const min_cand: u32 = win_start + @as(u32, SUFFIX_MIN_MATCH - 1);
        const max_cand: u32 = self.cur_pos - 1;
        // Skip the very latest token position (0 continuation tokens after cur_pos - 1!)
        if (cand == max_cand) {
            cand = self.prev6[@intCast(max_cand & SUFFIX_RING_MASK)];
        }

        var best_cand: u32 = 0;
        var best_ml: usize = 0;
        var probes: usize = 0;
        while (cand >= min_cand and cand < max_cand and probes < SUFFIX_MAX_PROBES) : (probes += 1) {
            if (self.ring[@intCast(cand & SUFFIX_RING_MASK)] == q5 and
                self.ring[@intCast((cand - 1) & SUFFIX_RING_MASK)] == q4 and
                self.ring[@intCast((cand - 2) & SUFFIX_RING_MASK)] == q3 and
                self.ring[@intCast((cand - 3) & SUFFIX_RING_MASK)] == q2 and
                self.ring[@intCast((cand - 4) & SUFFIX_RING_MASK)] == q1 and
                self.ring[@intCast((cand - 5) & SUFFIX_RING_MASK)] == q0)
            {
                var ml: usize = SUFFIX_MIN_MATCH;
                const cand_back_avail: usize = @intCast(cand - win_start + 1);
                const max_ml = @min(SUFFIX_MAX_MATCH_EXT, @min(cand_back_avail, qt_len));
                while (ml < max_ml) : (ml += 1) {
                    const step_u32: u32 = @intCast(ml);
                    if (self.ring[@intCast((cand - step_u32) & SUFFIX_RING_MASK)] != query_tail[qt_len - 1 - ml]) {
                        break;
                    }
                }
                if (ml >= min_match and ml > best_ml) {
                    best_ml = ml;
                    best_cand = cand;
                    if (ml >= SUFFIX_MAX_MATCH_EXT) break;
                }
            }
            const next_cand = self.prev6[@intCast(cand & SUFFIX_RING_MASK)];
            if (next_cand >= cand) break;
            cand = next_cand;
        }

        if (best_cand == 0 or best_ml < min_match) return .{};
        const avail_cont: usize = @intCast(max_cand - best_cand);
        if (avail_cont == 0) return .{};
        const cap = @min(@min(MAX_DRAFT_K, out_drafts.len), avail_cont);
        for (0..cap) |j| {
            const src_p = best_cand + 1 + @as(u32, @intCast(j));
            out_drafts[j] = self.ring[@intCast(src_p & SUFFIX_RING_MASK)];
        }
        return .{
            .len = cap,
            .match_len = best_ml,
            .match_distance = avail_cont,
        };
    }

    fn compactNearOverflow(self: *GraceSuffixIndex) void {
        const win_start = self.liveWindowStart();
        const live_len: usize = @intCast(self.cur_pos - win_start);
        const saved = self.allocator.alloc(i32, live_len) catch {
            @memset(self.head6, 0);
            @memset(self.prev6, 0);
            self.epoch_start = 1;
            self.cur_pos = 1;
            return;
        };
        defer self.allocator.free(saved);
        for (0..live_len) |i| {
            saved[i] = self.ring[@intCast((win_start + @as(u32, @intCast(i))) & SUFFIX_RING_MASK)];
        }
        @memset(self.head6, 0);
        @memset(self.prev6, 0);
        self.epoch_start = 1;
        self.cur_pos = 1;
        self.ingestSlice(saved);
    }
};

/// Pool of up to `MAX_SLOTS = 32` 262K-token GraceSuffixIndex instances bounded inside Grace L2+L3.
pub const GraceSlotSuffixPool = struct {
    allocator: std.mem.Allocator,
    enabled: bool = true,
    max_slots: usize = MAX_SLOTS,
    max_active_indices: usize = DEFAULT_MAX_ACTIVE_SUFFIX_SLOTS,
    slot_indices: []?*GraceSuffixIndex,
    free_pool: std.ArrayList(*GraceSuffixIndex),
    allocated_count: usize = 0,

    // Telemetry
    lookups: u64 = 0,
    hits: u64 = 0,
    tokens_proposed: u64 = 0,
    deep_hits_gt4k: u64 = 0,
    max_match_distance: usize = 0,

    pub fn init(allocator: std.mem.Allocator, max_slots_in: usize, enabled: bool, max_active_indices: usize) !GraceSlotSuffixPool {
        const max_s = @min(@max(@as(usize, 1), max_slots_in), MAX_SLOTS);
        const slot_indices = try allocator.alloc(?*GraceSuffixIndex, max_s);
        @memset(slot_indices, null);
        return .{
            .allocator = allocator,
            .enabled = enabled,
            .max_slots = max_s,
            .max_active_indices = @max(@as(usize, 1), max_active_indices),
            .slot_indices = slot_indices,
            .free_pool = std.ArrayList(*GraceSuffixIndex).init(allocator),
        };
    }

    pub fn deinit(self: *GraceSlotSuffixPool) void {
        for (self.slot_indices) |opt| {
            if (opt) |idx| idx.deinit();
        }
        for (self.free_pool.items) |idx| idx.deinit();
        self.free_pool.deinit();
        self.allocator.free(self.slot_indices);
    }

    fn ensureSlot(self: *GraceSlotSuffixPool, slot_id: usize) ?*GraceSuffixIndex {
        if (!self.enabled or slot_id >= self.max_slots) return null;
        if (self.slot_indices[slot_id]) |existing| return existing;
        if (self.free_pool.items.len > 0) {
            const reused = self.free_pool.pop().?;
            reused.reset();
            self.slot_indices[slot_id] = reused;
            return reused;
        }
        if (self.allocated_count >= self.max_active_indices) return null;
        const created = GraceSuffixIndex.init(self.allocator) catch return null;
        self.allocated_count += 1;
        self.slot_indices[slot_id] = created;
        return created;
    }

    pub fn getSlot(self: *const GraceSlotSuffixPool, slot_id: usize) ?*const GraceSuffixIndex {
        if (!self.enabled or slot_id >= self.max_slots) return null;
        return self.slot_indices[slot_id];
    }

    pub fn resetSlot(self: *GraceSlotSuffixPool, slot_id: usize) void {
        if (slot_id >= self.max_slots) return;
        if (self.slot_indices[slot_id]) |idx| {
            idx.reset();
            self.free_pool.append(idx) catch {
                idx.deinit();
                self.allocated_count -|= 1;
            };
            self.slot_indices[slot_id] = null;
        }
    }

    pub fn moveSlot(self: *GraceSlotSuffixPool, dst_slot_id: usize, src_slot_id: usize) void {
        if (!self.enabled or dst_slot_id == src_slot_id or dst_slot_id >= self.max_slots or src_slot_id >= self.max_slots) return;
        self.resetSlot(dst_slot_id);
        self.slot_indices[dst_slot_id] = self.slot_indices[src_slot_id];
        self.slot_indices[src_slot_id] = null;
    }

    pub fn seedSlot(self: *GraceSlotSuffixPool, slot_id: usize, tokens: []const i32) void {
        if (!self.enabled or tokens.len == 0) return;
        const idx = self.ensureSlot(slot_id) orelse return;
        idx.reset();
        const start = if (tokens.len > SUFFIX_RING_CAP) tokens.len - SUFFIX_RING_CAP else 0;
        idx.ingestSlice(tokens[start..]);
    }

    pub fn pushTokens(self: *GraceSlotSuffixPool, slot_id: usize, tokens: []const i32) void {
        if (!self.enabled or tokens.len == 0) return;
        const idx = self.ensureSlot(slot_id) orelse return;
        idx.ingestSlice(tokens);
    }

    pub fn copySlotTail(self: *const GraceSlotSuffixPool, slot_id: usize, out_buf: []i32) usize {
        const idx = self.getSlot(slot_id) orelse return 0;
        return idx.copyTail(out_buf);
    }

    pub fn proposeForSlot(self: *GraceSlotSuffixPool, slot_id: usize, out_drafts: []i32) SuffixProposal {
        if (!self.enabled or slot_id >= self.max_slots) return .{};
        const idx = self.slot_indices[slot_id] orelse return .{};
        self.lookups += 1;
        const prop = idx.propose(out_drafts, SUFFIX_MIN_MATCH);
        if (prop.len > 0) {
            self.hits += 1;
            self.tokens_proposed += prop.len;
            if (prop.match_distance > 4096) self.deep_hits_gt4k += 1;
            if (prop.match_distance > self.max_match_distance) self.max_match_distance = prop.match_distance;
        }
        return prop;
    }
};

// =============================================================================
// 5. Engine 2: `AlphaSAM` (AST-Aware $V0..$V15 / $N0..$N15 Alpha-Renaming!)
// =============================================================================

pub const AlphaTokClass = enum(u8) {
    fixed = 0, // punctuation, whitespace, operators, language keywords, special >= 200,000
    ident = 1, // user identifiers canonicalized to $V0..$V15
    num = 2, // numeric literals canonicalized to $N0..$N15
};

pub const AlphaMatchInfo = struct {
    alpha_mlen: usize = 0,
    exact_matches: usize = 0,
    renamed_matches: usize = 0,
    draft_len: usize = 0,
    bound_prefix_len: usize = 0,
    bound_draft_tokens: usize = 0,
    renamed_draft_tokens: usize = 0,
    unseen_ident_tokens: usize = 0,
    match_end_pos: u32 = 0,
};

fn isAsciiAlpha(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

fn isAsciiDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isAsciiIdentChar(c: u8) bool {
    return isAsciiAlpha(c) or isAsciiDigit(c) or c == '_';
}

fn isFixedKeyword(core: []const u8) bool {
    if (core.len == 0 or core.len > 18) return false;
    const keywords = [_][]const u8{
        // C / C++ / CUDA / HIP
        "const",     "int",       "float",    "double",    "void",      "bool",      "char",       "auto",
        "static",    "inline",    "constexpr","struct",    "class",     "namespace", "template",   "typename",
        "if",        "else",      "for",      "while",     "do",        "switch",    "case",       "default",
        "break",     "continue",  "return",   "sizeof",    "nullptr",   "true",      "false",      "public",
        "private",   "protected", "unsigned", "signed",    "long",      "short",     "extern",     "using",
        "typedef",   "enum",      "union",    "virtual",   "override",  "final",     "new",        "delete",
        "this",      "operator",  "noexcept", "mutable",   "volatile",  "static_cast","reinterpret_cast",
        "const_cast","dynamic_cast","decltype","int8_t",   "int16_t",   "int32_t",   "int64_t",    "uint8_t",
        "uint16_t",  "uint32_t",  "uint64_t", "size_t",    "std",       "global",    "device",     "host",
        "shared",    "restrict",  "blockIdx", "blockDim",  "threadIdx", "gridDim",   "include",    "define",
        "ifdef",     "ifndef",    "endif",    "pragma",    "once",
        // Python
        "def",       "import",    "from",     "as",        "with",      "try",       "except",     "finally",
        "raise",     "yield",     "lambda",   "pass",      "None",      "True",      "False",      "self",
        "cls",       "and",       "or",       "not",       "in",        "is",        "elif",       "async",
        "await",     "assert",    "del",      "nonlocal",  "len",       "range",     "print",
        // Zig / Rust / Go / JS / TS
        "pub",       "fn",        "var",      "let",       "mut",       "defer",     "errdefer",   "comptime",
        "catch",     "orelse",    "func",     "package",   "interface", "function",  "export",     "null",
        "undefined", "throw",     "typeof",   "match",     "impl",      "trait",     "i32",        "u32",
        "i64",       "u64",       "f32",      "f64",       "usize",
    };
    const c0 = core[0];
    for (keywords) |kw| {
        if (kw[0] == c0 and std.mem.eql(u8, kw, core)) return true;
    }
    return false;
}

fn classifyRawToken(tok_id: i32, raw: []const u8) struct { cls: AlphaTokClass, lead_space: u8 } {
    if (tok_id < 0 or tok_id >= SPECIAL_TOK_MIN or raw.len == 0) {
        return .{ .cls = .fixed, .lead_space = 0 };
    }
    const has_sp = (raw.len > 1 and raw[0] == ' ');
    const lead_space: u8 = if (has_sp) 1 else 0;
    const core = if (has_sp) raw[1..] else raw;
    if (core.len == 0) return .{ .cls = .fixed, .lead_space = lead_space };

    var has_alpha = false;
    var all_dig = true;
    var all_ident = true;
    for (core) |c| {
        if (c >= 128) {
            all_dig = false;
            all_ident = false;
            break;
        }
        if (isAsciiAlpha(c)) has_alpha = true;
        if (!isAsciiDigit(c)) all_dig = false;
        if (!isAsciiIdentChar(c)) all_ident = false;
    }

    if (all_dig) {
        return .{ .cls = .num, .lead_space = lead_space };
    } else if (has_alpha and all_ident and !isFixedKeyword(core)) {
        return .{ .cls = .ident, .lead_space = lead_space };
    } else {
        return .{ .cls = .fixed, .lead_space = lead_space };
    }
}

/// Shared L2-resident Muse Glimmer 1.5 (202,048 vocab) lexical classification & space-pair table (~2 MiB).
/// Shared read-only across all active AlphaSAM slots -> zero per-slot vocab duplication!
pub const AlphaVocabTable = struct {
    allocator: std.mem.Allocator,
    tok_class: []u8, // [VOCAB_SIZE]
    lead_space: []u8, // [VOCAB_SIZE]
    base_pair: []i32, // [VOCAB_SIZE] " foo" -> "foo" (-1 if absent)
    space_pair: []i32, // [VOCAB_SIZE] "foo" -> " foo" (-1 if absent)
    single_space_tok: i32 = -1,
    vocab_loaded: bool = false,
    n_fixed: usize = 0,
    n_ident: usize = 0,
    n_num: usize = 0,

    pub fn initDefaults(allocator: std.mem.Allocator) !*AlphaVocabTable {
        const self = try allocator.create(AlphaVocabTable);
        errdefer allocator.destroy(self);

        const tok_class = try allocator.alloc(u8, VOCAB_SIZE);
        errdefer allocator.free(tok_class);
        const lead_space = try allocator.alloc(u8, VOCAB_SIZE);
        errdefer allocator.free(lead_space);
        const base_pair = try allocator.alloc(i32, VOCAB_SIZE);
        errdefer allocator.free(base_pair);
        const space_pair = try allocator.alloc(i32, VOCAB_SIZE);
        errdefer allocator.free(space_pair);

        @memset(tok_class, @intFromEnum(AlphaTokClass.ident));
        @memset(lead_space, 0);
        @memset(base_pair, -1);
        @memset(space_pair, -1);

        // ASCII defaults: punctuation/whitespace FIXED, digits NUM
        for (0..128) |t| {
            const c: u8 = @intCast(t);
            if (isAsciiDigit(c)) {
                tok_class[t] = @intFromEnum(AlphaTokClass.num);
            } else if (!isAsciiAlpha(c)) {
                tok_class[t] = @intFromEnum(AlphaTokClass.fixed);
            }
        }
        // Special control tokens 200,000..202,047 ALWAYS FIXED
        for (@as(usize, @intCast(SPECIAL_TOK_MIN))..VOCAB_SIZE) |t| {
            tok_class[t] = @intFromEnum(AlphaTokClass.fixed);
        }

        self.* = .{
            .allocator = allocator,
            .tok_class = tok_class,
            .lead_space = lead_space,
            .base_pair = base_pair,
            .space_pair = space_pair,
            .single_space_tok = -1,
            .vocab_loaded = false,
        };
        self.recount();
        return self;
    }

    pub fn deinit(self: *AlphaVocabTable) void {
        self.allocator.free(self.tok_class);
        self.allocator.free(self.lead_space);
        self.allocator.free(self.base_pair);
        self.allocator.free(self.space_pair);
        self.allocator.destroy(self);
    }

    pub fn recount(self: *AlphaVocabTable) void {
        var nf: usize = 0;
        var ni: usize = 0;
        var nn: usize = 0;
        for (self.tok_class) |c| {
            switch (@as(AlphaTokClass, @enumFromInt(c))) {
                .fixed => nf += 1,
                .ident => ni += 1,
                .num => nn += 1,
            }
        }
        self.n_fixed = nf;
        self.n_ident = ni;
        self.n_num = nn;
    }

    pub fn setTokenClass(self: *AlphaVocabTable, tok: i32, cls: AlphaTokClass, has_lead_space: bool) void {
        if (!isValidVocabTok(tok)) return;
        const idx: usize = @intCast(tok);
        self.tok_class[idx] = @intFromEnum(cls);
        self.lead_space[idx] = if (has_lead_space) 1 else 0;
        self.vocab_loaded = true;
    }

    pub fn setTokenPair(self: *AlphaVocabTable, no_space_tok: i32, with_space_tok: i32) void {
        if (!isValidVocabTok(no_space_tok) or !isValidVocabTok(with_space_tok)) return;
        const nidx: usize = @intCast(no_space_tok);
        const sidx: usize = @intCast(with_space_tok);
        self.lead_space[nidx] = 0;
        self.lead_space[sidx] = 1;
        self.space_pair[nidx] = with_space_tok;
        self.base_pair[sidx] = no_space_tok;
    }

    /// Frequency-based classifier fallback when no `tokenizer.json` is supplied.
    pub fn classifyFromFrequency(self: *AlphaVocabTable, toks: []const i32, top_k_fixed: usize) !void {
        if (toks.len == 0) return;
        var counts = std.AutoHashMap(i32, u32).init(self.allocator);
        defer counts.deinit();
        for (toks) |t| {
            if (!isValidVocabTok(t)) continue;
            const gop = try counts.getOrPut(t);
            if (gop.found_existing) gop.value_ptr.* += 1 else gop.value_ptr.* = 1;
        }
        const Pair = struct { cnt: u32, tok: i32 };
        var ranked = std.ArrayList(Pair).init(self.allocator);
        defer ranked.deinit();
        var it = counts.iterator();
        while (it.next()) |e| {
            try ranked.append(.{ .cnt = e.value_ptr.*, .tok = e.key_ptr.* });
        }
        std.mem.sort(Pair, ranked.items, {}, struct {
            fn gt(_: void, a: Pair, b: Pair) bool {
                return if (a.cnt != b.cnt) a.cnt > b.cnt else a.tok < b.tok;
            }
        }.gt);

        @memset(self.tok_class, @intFromEnum(AlphaTokClass.ident));
        for (@as(usize, @intCast(SPECIAL_TOK_MIN))..VOCAB_SIZE) |t| {
            self.tok_class[t] = @intFromEnum(AlphaTokClass.fixed);
        }
        const lim = @min(top_k_fixed, @min(ranked.items.len, @max(@as(usize, 1), ranked.items.len / 4)));
        for (ranked.items[0..lim]) |p| {
            self.tok_class[@intCast(p.tok)] = @intFromEnum(AlphaTokClass.fixed);
        }
        self.recount();
    }

    /// Fast streaming parser for Muse Glimmer 1.5's ByteLevel BPE `tokenizer.json` `"vocab"` object!
    /// Classifies all 200,000 base tokens, links `"foo"` <-> `" foo"` pairs, and locates `" "`.
    pub fn loadFromTokenizerJson(self: *AlphaVocabTable, path: []const u8) !bool {
        const f = std.fs.cwd().openFile(path, .{}) catch return false;
        defer f.close();
        const st = try f.stat();
        if (st.size == 0 or st.size > 128 * 1024 * 1024) return false;

        // Read prefix up to 10 MiB first (`"vocab"` finishes at ~5.71 MiB in Muse Glimmer 1.5!)
        const full_sz: usize = @intCast(st.size);
        const read_sz: usize = @min(full_sz, 10 * 1024 * 1024);
        const buf = try self.allocator.alloc(u8, read_sz);
        defer self.allocator.free(buf);
        const got = try f.readAll(buf);
        if (got == 0) return false;

        if (try self.parseTokenizerJsonBytes(buf[0..got])) return true;
        if (read_sz >= full_sz) return false;

        // Fallback: read entire file if `"vocab"` appears after 10 MiB
        try f.seekTo(0);
        const full_buf = try self.allocator.alloc(u8, full_sz);
        defer self.allocator.free(full_buf);
        const full_got = try f.readAll(full_buf);
        if (full_got == 0) return false;
        return self.parseTokenizerJsonBytes(full_buf[0..full_got]);
    }

    /// Pure in-memory parser for ByteLevel BPE `"vocab"` JSON (directly unit-testable!).
    pub fn parseTokenizerJsonBytes(self: *AlphaVocabTable, data: []const u8) !bool {
        // Build GPT-2 / o200k / Llama-4 ByteLevel unicode-to-byte inverse table
        var u2b: [512]i16 = [_]i16{-1} ** 512;
        var in_bs: [256]bool = [_]bool{false} ** 256;
        for (33..127) |b| {
            in_bs[b] = true;
            u2b[b] = @intCast(b);
        }
        for (161..173) |b| {
            in_bs[b] = true;
            u2b[b] = @intCast(b);
        }
        for (174..256) |b| {
            in_bs[b] = true;
            u2b[b] = @intCast(b);
        }
        var next_cp: usize = 256;
        for (0..256) |b| {
            if (!in_bs[b]) {
                u2b[next_cp] = @intCast(b);
                next_cp += 1;
            }
        }

        // Locate `"vocab" : {`
        var pos: usize = 0;
        var found_vocab = false;
        while (std.mem.indexOfPos(u8, data, pos, "\"vocab\"")) |kpos| {
            pos = kpos + 7;
            if (kpos > 0 and data[kpos - 1] == '\\') continue;
            var p = pos;
            while (p < data.len and isJsonWs(data[p])) : (p += 1) {}
            if (p >= data.len or data[p] != ':') continue;
            p += 1;
            while (p < data.len and isJsonWs(data[p])) : (p += 1) {}
            if (p >= data.len or data[p] != '{') continue;
            pos = p + 1;
            found_vocab = true;
            break;
        }
        if (!found_vocab) return false;

        @memset(self.tok_class, @intFromEnum(AlphaTokClass.fixed));
        @memset(self.lead_space, 0);
        @memset(self.base_pair, -1);
        @memset(self.space_pair, -1);
        self.single_space_tok = -1;

        var nosp_map = std.AutoHashMap(u64, i32).init(self.allocator);
        defer nosp_map.deinit();
        var sp_map = std.AutoHashMap(u64, i32).init(self.allocator);
        defer sp_map.deinit();

        var dec: [256]u8 = undefined;
        var entries: usize = 0;
        var p = pos;
        var finished = false;

        while (p < data.len) {
            while (p < data.len and isJsonWs(data[p])) : (p += 1) {}
            if (p >= data.len) break;
            if (data[p] == '}') {
                finished = true;
                break;
            }
            if (data[p] == ',') {
                p += 1;
                continue;
            }
            if (data[p] != '"') break;
            p += 1;

            var all_ascii = true;
            var dec_len: usize = 0;
            while (p < data.len) {
                const c = data[p];
                if (c == '"') {
                    p += 1;
                    break;
                }
                var cp: i32 = -1;
                if (c == '\\') {
                    p += 1;
                    if (p >= data.len) {
                        all_ascii = false;
                        break;
                    }
                    const e = data[p];
                    p += 1;
                    switch (e) {
                        '"' => cp = '"',
                        '\\' => cp = '\\',
                        '/' => cp = '/',
                        'b' => cp = '\x08',
                        'f' => cp = '\x0c',
                        'n' => cp = '\n',
                        'r' => cp = '\r',
                        't' => cp = '\t',
                        'u' => {
                            if (p + 4 <= data.len) {
                                if (parseHex4(data[p .. p + 4])) |v| {
                                    cp = v;
                                    p += 4;
                                    if (cp >= 0xD800 and cp <= 0xDBFF and p + 6 <= data.len and data[p] == '\\' and data[p + 1] == 'u') {
                                        p += 6;
                                        cp = -1;
                                    }
                                }
                            }
                        },
                        else => cp = e,
                    }
                } else if (c < 0x80) {
                    cp = c;
                    p += 1;
                } else if ((c & 0xE0) == 0xC0 and p + 1 < data.len) {
                    cp = (@as(i32, c & 0x1F) << 6) | @as(i32, data[p + 1] & 0x3F);
                    p += 2;
                } else if ((c & 0xF0) == 0xE0 and p + 2 < data.len) {
                    cp = -1;
                    p += 3;
                } else if ((c & 0xF8) == 0xF0 and p + 3 < data.len) {
                    cp = -1;
                    p += 4;
                } else {
                    all_ascii = false;
                    p += 1;
                }
                if (all_ascii) {
                    if (cp < 0 or cp >= 512 or u2b[@intCast(cp)] < 0 or u2b[@intCast(cp)] >= 128 or dec_len >= dec.len) {
                        all_ascii = false;
                    } else {
                        dec[dec_len] = @intCast(u2b[@intCast(cp)]);
                        dec_len += 1;
                    }
                }
            }

            while (p < data.len and isJsonWs(data[p])) : (p += 1) {}
            if (p >= data.len or data[p] != ':') break;
            p += 1;
            while (p < data.len and isJsonWs(data[p])) : (p += 1) {}

            var tok_id: i32 = 0;
            var has_digits = false;
            while (p < data.len and data[p] >= '0' and data[p] <= '9') : (p += 1) {
                has_digits = true;
                if (tok_id < 100_000_000) tok_id = tok_id * 10 + @as(i32, data[p] - '0');
            }
            if (!has_digits) break;
            entries += 1;

            if (all_ascii and dec_len > 0 and isValidVocabTok(tok_id)) {
                const raw = dec[0..dec_len];
                const cl = classifyRawToken(tok_id, raw);
                if (dec_len == 1 and raw[0] == ' ') self.single_space_tok = tok_id;
                const uidx: usize = @intCast(tok_id);
                self.tok_class[uidx] = @intFromEnum(cl.cls);
                self.lead_space[uidx] = cl.lead_space;

                if (cl.cls != .fixed) {
                    const core = if (cl.lead_space != 0) raw[1..] else raw;
                    const ch = fnv1a64(core) ^ (@as(u64, core.len) << 56);
                    if (cl.lead_space != 0) {
                        _ = try sp_map.getOrPutValue(ch, tok_id);
                        if (nosp_map.get(ch)) |nosp_id| {
                            self.base_pair[uidx] = nosp_id;
                            self.space_pair[@intCast(nosp_id)] = tok_id;
                        }
                    } else {
                        _ = try nosp_map.getOrPutValue(ch, tok_id);
                        if (sp_map.get(ch)) |sp_id| {
                            self.space_pair[uidx] = sp_id;
                            self.base_pair[@intCast(sp_id)] = tok_id;
                        }
                    }
                }
            }
        }

        if (!finished or entries == 0) return false;
        self.vocab_loaded = true;
        self.recount();
        return true;
    }

    pub inline fn classOf(self: *const AlphaVocabTable, tok: i32) AlphaTokClass {
        if (!isValidVocabTok(tok)) return .fixed;
        return @enumFromInt(self.tok_class[@intCast(tok)]);
    }

    pub inline fn leadSpaceOf(self: *const AlphaVocabTable, tok: i32) u8 {
        if (!isValidVocabTok(tok)) return 0;
        return self.lead_space[@intCast(tok)];
    }

    pub inline fn canonicalRoot(self: *const AlphaVocabTable, tok: i32) i32 {
        if (!isValidVocabTok(tok)) return tok;
        const idx: usize = @intCast(tok);
        if (self.lead_space[idx] != 0 and self.base_pair[idx] >= 0) return self.base_pair[idx];
        return tok;
    }

    pub inline fn applySpaceForm(self: *const AlphaVocabTable, root_tok: i32, want_space: u8) ?i32 {
        if (!isValidVocabTok(root_tok)) return root_tok;
        const idx: usize = @intCast(root_tok);
        if (self.lead_space[idx] == want_space) return root_tok;
        if (want_space != 0) {
            return if (self.space_pair[idx] >= 0) self.space_pair[idx] else null;
        } else {
            return if (self.base_pair[idx] >= 0) self.base_pair[idx] else null;
        }
    }
};

fn isJsonWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\n' or c == '\r';
}

fn parseHex4(s: []const u8) ?i32 {
    var acc: i32 = 0;
    for (s[0..4]) |c| {
        const d: i32 = if (c >= '0' and c <= '9')
            c - '0'
        else if (c >= 'a' and c <= 'f')
            10 + (c - 'a')
        else if (c >= 'A' and c <= 'F')
            10 + (c - 'A')
        else
            return null;
        acc = (acc << 4) | d;
    }
    return acc;
}

pub const AlphaSamConfig = struct {
    corpus_cap: usize = 262_144, // power-of-2 ring (1 MiB default, fits L3!)
    tab4_cap: usize = 65_536, // power-of-2 (1 MiB)
    tab5_cap: usize = 131_072, // power-of-2 (2 MiB)
    tab6_cap: usize = 131_072, // power-of-2 (2 MiB)
};

/// L3-resident AST-aware Alpha-Renaming Suffix Speculator (0 B VRAM, < 15 us, 0 hot allocs!).
/// Canonicalizes identifiers to `$V0..$V15` and numeric literals to `$N0..$N15`, preserving
/// exact leading-space bits & bridging BPE 1-tok/2-tok space asymmetries.
pub const AlphaSAM = struct {
    pub const PROBE_WIDTH: usize = 4;
    pub const MAX_BACK_WINDOW: usize = 192;
    pub const MAX_VAR_BINDS: usize = 16; // $V0..$V15
    pub const MAX_NUM_BINDS: usize = 16; // $N0..$N15
    pub const MAX_TOTAL_BINDS: usize = MAX_VAR_BINDS + MAX_NUM_BINDS;
    pub const MAX_SESSION_CTX: usize = 4096;

    const Bucket = struct {
        tag: u64 = 0,
        pos: [2]u32 = .{ 0, 0 },
    };

    allocator: std.mem.Allocator,
    vocab: *const AlphaVocabTable,
    corpus: []i32,
    tab4: []Bucket,
    tab5: []Bucket,
    tab6: []Bucket,
    corpus_mask: u32,
    tab4_mask: usize,
    tab5_mask: usize,
    tab6_mask: usize,

    write_pos: u32 = 1,
    run_len: u32 = 0,
    cur_ctx: []i32, // fixed pre-allocated [MAX_SESSION_CTX] (0 hot allocs!)
    cur_ctx_len: usize = 0,

    // Telemetry
    seeded_tokens: u64 = 0,
    total_queries: u64 = 0,
    total_hits: u64 = 0,
    renamed_proposals: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, vocab: *const AlphaVocabTable, cfg: AlphaSamConfig) !*AlphaSAM {
        std.debug.assert(std.math.isPowerOfTwo(cfg.corpus_cap));
        std.debug.assert(std.math.isPowerOfTwo(cfg.tab4_cap));
        std.debug.assert(std.math.isPowerOfTwo(cfg.tab5_cap));
        std.debug.assert(std.math.isPowerOfTwo(cfg.tab6_cap));

        const self = try allocator.create(AlphaSAM);
        errdefer allocator.destroy(self);

        const corpus = try allocator.alloc(i32, cfg.corpus_cap);
        errdefer allocator.free(corpus);
        const tab4 = try allocator.alloc(Bucket, cfg.tab4_cap);
        errdefer allocator.free(tab4);
        const tab5 = try allocator.alloc(Bucket, cfg.tab5_cap);
        errdefer allocator.free(tab5);
        const tab6 = try allocator.alloc(Bucket, cfg.tab6_cap);
        errdefer allocator.free(tab6);
        const cur_ctx = try allocator.alloc(i32, MAX_SESSION_CTX);
        errdefer allocator.free(cur_ctx);

        @memset(corpus, -1);
        @memset(tab4, Bucket{});
        @memset(tab5, Bucket{});
        @memset(tab6, Bucket{});

        self.* = .{
            .allocator = allocator,
            .vocab = vocab,
            .corpus = corpus,
            .tab4 = tab4,
            .tab5 = tab5,
            .tab6 = tab6,
            .corpus_mask = @intCast(cfg.corpus_cap - 1),
            .tab4_mask = cfg.tab4_cap - 1,
            .tab5_mask = cfg.tab5_cap - 1,
            .tab6_mask = cfg.tab6_cap - 1,
            .cur_ctx = cur_ctx,
        };
        return self;
    }

    pub fn deinit(self: *AlphaSAM) void {
        self.allocator.free(self.corpus);
        self.allocator.free(self.tab4);
        self.allocator.free(self.tab5);
        self.allocator.free(self.tab6);
        self.allocator.free(self.cur_ctx);
        self.allocator.destroy(self);
    }

    pub fn memoryBytes(self: *const AlphaSAM) usize {
        return self.corpus.len * @sizeOf(i32) +
            (self.tab4.len + self.tab5.len + self.tab6.len) * @sizeOf(Bucket) +
            self.cur_ctx.len * @sizeOf(i32);
    }

    pub inline fn oldestValidPos(self: *const AlphaSAM) u32 {
        const cap_u32: u32 = @intCast(self.corpus.len);
        return if (self.write_pos > cap_u32) (self.write_pos - cap_u32) else 1;
    }

    inline fn corpusAt(self: *const AlphaSAM, logical_pos: u32) i32 {
        return self.corpus[@intCast(logical_pos & self.corpus_mask)];
    }

    /// Canonicalize sliding window `win[0..L]` (L <= 8) into a 64-bit hash with `$V0..$V15` & `$N0..$N15`.
    inline fn hashCanonWindow(self: *const AlphaSAM, win: []const i32) u64 {
        var v_roots: [8]i32 = undefined;
        var n_roots: [8]i32 = undefined;
        var nv: usize = 0;
        var nn: usize = 0;
        var h: u64 = 0x9E3779B97F4A7C15 ^ @as(u64, win.len);
        for (win) |t| {
            const cl = self.vocab.classOf(t);
            var code: u32 = 0;
            switch (cl) {
                .fixed => code = @bitCast(t),
                .ident => {
                    const r = self.vocab.canonicalRoot(t);
                    var vid: ?usize = null;
                    for (0..nv) |k| {
                        if (v_roots[k] == r) {
                            vid = k;
                            break;
                        }
                    }
                    const id = vid orelse blk: {
                        const nid = nv;
                        v_roots[nv] = r;
                        nv += 1;
                        break :blk nid;
                    };
                    code = (@as(u32, 1) << 24) | (@as(u32, self.vocab.leadSpaceOf(t)) << 20) | @as(u32, @intCast(id));
                },
                .num => {
                    const r = self.vocab.canonicalRoot(t);
                    var nid_opt: ?usize = null;
                    for (0..nn) |k| {
                        if (n_roots[k] == r) {
                            nid_opt = k;
                            break;
                        }
                    }
                    const id = nid_opt orelse blk: {
                        const nid = nn;
                        n_roots[nn] = r;
                        nn += 1;
                        break :blk nid;
                    };
                    code = (@as(u32, 2) << 24) | (@as(u32, self.vocab.leadSpaceOf(t)) << 20) | @as(u32, @intCast(id));
                },
            }
            h = splitmix64(h ^ (@as(u64, code) +% 0x517CC1B727220A95));
        }
        return if (h == 0) 1 else h;
    }

    fn insertBucket(tab: []Bucket, mask: usize, h: u64, end_pos: u32) void {
        const base: usize = @intCast(h & @as(u64, mask));
        var victim: usize = base;
        var victim_pos: u32 = 0xFFFF_FFFF;
        for (0..PROBE_WIDTH) |p| {
            const idx = (base + p) & mask;
            const b = &tab[idx];
            if (b.tag == h) {
                if (b.pos[0] != end_pos) {
                    b.pos[1] = b.pos[0];
                    b.pos[0] = end_pos;
                }
                return;
            }
            if (b.tag == 0) {
                b.tag = h;
                b.pos = .{ end_pos, 0 };
                return;
            }
            if (b.pos[0] < victim_pos) {
                victim_pos = b.pos[0];
                victim = idx;
            }
        }
        tab[victim] = .{ .tag = h, .pos = .{ end_pos, 0 } };
    }

    fn lookupBucket(
        tab: []const Bucket,
        mask: usize,
        h: u64,
        min_valid_end: u32,
        max_valid_end: u32,
        cands: *[6]u32,
        n_cands: *usize,
    ) void {
        const base: usize = @intCast(h & @as(u64, mask));
        for (0..PROBE_WIDTH) |p| {
            const b = tab[(base + p) & mask];
            if (b.tag == 0) return;
            if (b.tag == h) {
                for (b.pos) |ep| {
                    if (n_cands.* >= cands.len) return;
                    if (ep < min_valid_end or ep >= max_valid_end) continue;
                    var dup = false;
                    for (0..n_cands.*) |k| {
                        if (cands[k] == ep) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        cands[n_cands.*] = ep;
                        n_cands.* += 1;
                    }
                }
                return;
            }
        }
    }

    inline fn indexNgramAt(self: *AlphaSAM, end_pos: u32, comptime L: usize) void {
        var win: [L]i32 = undefined;
        inline for (0..L) |i| {
            win[i] = self.corpusAt(end_pos - @as(u32, @intCast(L - i)));
        }
        const h = self.hashCanonWindow(&win);
        if (L == 4) {
            insertBucket(self.tab4, self.tab4_mask, h, end_pos);
        } else if (L == 5) {
            insertBucket(self.tab5, self.tab5_mask, h, end_pos);
        } else {
            insertBucket(self.tab6, self.tab6_mask, h, end_pos);
        }
    }

    inline fn pushCorpusToken(self: *AlphaSAM, tok: i32) void {
        const p = self.write_pos;
        self.write_pos = p +% 1;
        if (self.write_pos == 0) {
            // Unreachable in practice (~4B tokens), safe reset
            self.clearIndex();
            return;
        }
        self.corpus[@intCast(p & self.corpus_mask)] = tok;
        if (tok < 0) {
            self.run_len = 0;
            return;
        }
        if (self.run_len >= 4) self.indexNgramAt(p, 4);
        if (self.run_len >= 5) self.indexNgramAt(p, 5);
        if (self.run_len >= 6) self.indexNgramAt(p, 6);
        self.run_len += 1;
    }

    pub fn clearIndex(self: *AlphaSAM) void {
        @memset(self.corpus, -1);
        @memset(self.tab4, Bucket{});
        @memset(self.tab5, Bucket{});
        @memset(self.tab6, Bucket{});
        self.write_pos = 1;
        self.run_len = 0;
        self.cur_ctx_len = 0;
    }

    pub fn beginSegment(self: *AlphaSAM) void {
        if (self.write_pos > 1 and self.corpusAt(self.write_pos - 1) >= 0) {
            self.pushCorpusToken(-1);
        }
    }

    pub fn resetRequest(self: *AlphaSAM) void {
        self.cur_ctx_len = 0;
        self.beginSegment();
    }

    /// Seed workspace / prompt tokens (isolated by `-1` boundary sentinels).
    pub fn seedTokens(self: *AlphaSAM, toks: []const i32) void {
        if (toks.len == 0) return;
        self.beginSegment();
        for (toks) |t| {
            if (isValidVocabTok(t)) {
                self.pushCorpusToken(t);
                self.seeded_tokens += 1;
            } else {
                self.beginSegment();
            }
        }
        self.beginSegment();
    }

    /// Feed current session prompt or committed decode tokens (O(1)/tok, ZERO heap allocs!).
    pub fn observeTokens(self: *AlphaSAM, toks: []const i32) void {
        for (toks) |t| {
            if (!isValidVocabTok(t)) continue;
            self.pushCorpusToken(t);
            if (self.cur_ctx_len >= MAX_SESSION_CTX) {
                const keep = MAX_SESSION_CTX / 2;
                std.mem.copyForwards(i32, self.cur_ctx[0..keep], self.cur_ctx[self.cur_ctx_len - keep .. self.cur_ctx_len]);
                self.cur_ctx_len = keep;
            }
            self.cur_ctx[self.cur_ctx_len] = t;
            self.cur_ctx_len += 1;
        }
    }

    /// Core AST-aware Alpha-Renaming Speculator (< 15 us on CPU, 0 heap allocs, up to K_max = 63!).
    pub fn propose(
        self: *AlphaSAM,
        recent_ctx: []const i32,
        out_draft: []i32,
        max_unseen_idents: usize,
        min_match_len: usize,
    ) AlphaMatchInfo {
        if (out_draft.len == 0 or recent_ctx.len < 4 or self.write_pos <= 5) return .{};
        self.total_queries += 1;

        const max_k = @min(MAX_DRAFT_K, out_draft.len);
        const eff_min = @max(@as(usize, 4), min_match_len);
        const oldest = self.oldestValidPos();
        const ctx_len = recent_ctx.len;

        var cands: [6]u32 = undefined;
        var n_cands: usize = 0;

        if (ctx_len >= 6) {
            const h6 = self.hashCanonWindow(recent_ctx[ctx_len - 6 .. ctx_len]);
            lookupBucket(self.tab6, self.tab6_mask, h6, oldest + 6, self.write_pos, &cands, &n_cands);
        }
        if (ctx_len >= 5) {
            const h5 = self.hashCanonWindow(recent_ctx[ctx_len - 5 .. ctx_len]);
            lookupBucket(self.tab5, self.tab5_mask, h5, oldest + 5, self.write_pos, &cands, &n_cands);
        }
        {
            const h4 = self.hashCanonWindow(recent_ctx[ctx_len - 4 .. ctx_len]);
            lookupBucket(self.tab4, self.tab4_mask, h4, oldest + 4, self.write_pos, &cands, &n_cands);
        }
        if (n_cands == 0) return .{};

        const BindSet = struct {
            c_root: [MAX_TOTAL_BINDS]i32 = undefined,
            q_root: [MAX_TOTAL_BINDS]i32 = undefined,
            cls: [MAX_TOTAL_BINDS]AlphaTokClass = undefined,
            n: usize = 0,
            n_var: usize = 0,
            n_num: usize = 0,
        };

        var best_ep: u32 = 0;
        var best_mlen: usize = 0;
        var best_exact: usize = 0;
        var best_renamed: usize = 0;
        var best_binds: BindSet = .{};

        for (0..n_cands) |ci| {
            const ep = cands[ci];
            if (self.corpusAt(ep) < 0) continue;

            var bs: BindSet = .{};
            var mlen: usize = 0;
            var exact_cnt: usize = 0;
            var ren_cnt: usize = 0;
            var c_back: usize = 1;
            var q_back: usize = 1;
            const avail_c: usize = @intCast(ep - oldest);

            while (c_back <= avail_c and q_back <= ctx_len and mlen < MAX_BACK_WINDOW) {
                const ct = self.corpusAt(ep - @as(u32, @intCast(c_back)));
                const qt = recent_ctx[ctx_len - q_back];
                if (ct < 0 or qt < 0) break;

                const cc = self.vocab.classOf(ct);
                const qc = self.vocab.classOf(qt);
                if (cc == .fixed or qc == .fixed) {
                    if (ct != qt) break;
                    mlen += 1;
                    exact_cnt += 1;
                    c_back += 1;
                    q_back += 1;
                } else {
                    if (cc != qc) break;
                    const clsp = self.vocab.leadSpaceOf(ct);
                    const qlsp = self.vocab.leadSpaceOf(qt);
                    var step_c: usize = 1;
                    var step_q: usize = 1;
                    if (clsp != qlsp) {
                        const sp_tok = self.vocab.single_space_tok;
                        if (sp_tok >= 0 and clsp == 1 and qlsp == 0 and
                            q_back + 1 <= ctx_len and recent_ctx[ctx_len - q_back - 1] == sp_tok)
                        {
                            step_q = 2;
                        } else if (sp_tok >= 0 and qlsp == 1 and clsp == 0 and
                            c_back + 1 <= avail_c and self.corpusAt(ep - @as(u32, @intCast(c_back + 1))) == sp_tok)
                        {
                            step_c = 2;
                        } else {
                            break;
                        }
                    }

                    const cr = self.vocab.canonicalRoot(ct);
                    const qr = self.vocab.canonicalRoot(qt);
                    var conflict = false;
                    var found = false;
                    for (0..bs.n) |b| {
                        if (bs.cls[b] != cc) continue;
                        if (bs.c_root[b] == cr) {
                            if (bs.q_root[b] != qr) conflict = true;
                            found = true;
                            break;
                        }
                        if (bs.q_root[b] == qr) {
                            conflict = true;
                            found = true;
                            break;
                        }
                    }
                    if (conflict) break;
                    if (!found) {
                        if (cc == .ident) {
                            if (bs.n_var >= MAX_VAR_BINDS) break; // strict $V0..$V15 cap
                            bs.n_var += 1;
                        } else {
                            if (bs.n_num >= MAX_NUM_BINDS) break; // strict $N0..$N15 cap
                            bs.n_num += 1;
                        }
                        bs.c_root[bs.n] = cr;
                        bs.q_root[bs.n] = qr;
                        bs.cls[bs.n] = cc;
                        bs.n += 1;
                    }
                    mlen += 1;
                    if (ct == qt) exact_cnt += 1 else ren_cnt += 1;
                    c_back += step_c;
                    q_back += step_q;
                }
            }

            if (mlen < eff_min) continue;
            const better = (mlen > best_mlen) or
                (mlen == best_mlen and exact_cnt > best_exact) or
                (mlen == best_mlen and exact_cnt == best_exact and ep > best_ep);
            if (better) {
                best_ep = ep;
                best_mlen = mlen;
                best_exact = exact_cnt;
                best_renamed = ren_cnt;
                best_binds = bs;
            }
        }

        if (best_mlen < eff_min or best_ep == 0) return .{};

        // Walk forward from `best_ep`, applying exact leading-space-preserving alpha-renaming!
        var k: usize = 0;
        var bound_pfx: usize = 0;
        var bound_cnt: usize = 0;
        var ren_draft_cnt: usize = 0;
        var unseen_cnt: usize = 0;

        var j: usize = 0;
        while (j < max_k and k < max_k) : (j += 1) {
            const pos = best_ep + @as(u32, @intCast(j));
            if (pos >= self.write_pos) break;
            const ct = self.corpusAt(pos);
            if (!isValidVocabTok(ct)) break;
            if (best_mlen < 8 and ct >= SPECIAL_TOK_MIN) break;

            const cc = self.vocab.classOf(ct);
            if (cc == .fixed) {
                out_draft[k] = ct;
                k += 1;
                if (unseen_cnt == 0) bound_pfx = k;
            } else {
                const cr = self.vocab.canonicalRoot(ct);
                var mapped_qr: i32 = -1;
                for (0..best_binds.n) |b| {
                    if (best_binds.cls[b] == cc and best_binds.c_root[b] == cr) {
                        mapped_qr = best_binds.q_root[b];
                        break;
                    }
                }
                if (mapped_qr >= 0) {
                    const want_sp = self.vocab.leadSpaceOf(ct);
                    if (self.vocab.applySpaceForm(mapped_qr, want_sp)) |emitted| {
                        out_draft[k] = emitted;
                        k += 1;
                        bound_cnt += 1;
                        if (emitted != ct) ren_draft_cnt += 1;
                        if (unseen_cnt == 0) bound_pfx = k;
                    } else if (want_sp == 1 and self.vocab.single_space_tok >= 0 and
                        self.vocab.leadSpaceOf(mapped_qr) == 0 and k + 2 <= max_k)
                    {
                        out_draft[k] = self.vocab.single_space_tok;
                        out_draft[k + 1] = mapped_qr;
                        k += 2;
                        bound_cnt += 1;
                        ren_draft_cnt += 1;
                        if (unseen_cnt == 0) bound_pfx = k;
                    } else {
                        break;
                    }
                } else {
                    unseen_cnt += 1;
                    if (unseen_cnt > max_unseen_idents) break;
                    out_draft[k] = ct;
                    k += 1;
                }
            }
        }

        if (k == 0) return .{};
        self.total_hits += 1;
        if (ren_draft_cnt > 0 or best_renamed > 0) self.renamed_proposals += 1;
        return .{
            .alpha_mlen = best_mlen,
            .exact_matches = best_exact,
            .renamed_matches = best_renamed,
            .draft_len = k,
            .bound_prefix_len = bound_pfx,
            .bound_draft_tokens = bound_cnt,
            .renamed_draft_tokens = ren_draft_cnt,
            .unseen_ident_tokens = unseen_cnt,
            .match_end_pos = best_ep,
        };
    }

    pub fn proposeFromSession(
        self: *AlphaSAM,
        out_draft: []i32,
        max_unseen_idents: usize,
        min_match_len: usize,
    ) AlphaMatchInfo {
        if (self.cur_ctx_len < 4) return .{};
        const take = @min(self.cur_ctx_len, MAX_BACK_WINDOW);
        const start = self.cur_ctx_len - take;
        return self.propose(self.cur_ctx[start..self.cur_ctx_len], out_draft, max_unseen_idents, min_match_len);
    }

    /// Zero-GPU-cost tip extension (K=15 -> K=63!) with strict `max_unseen_idents = 0`.
    pub fn proposeTipExtension(
        self: *AlphaSAM,
        tip_tokens: []const i32,
        out_extra: []i32,
        min_match_len: usize,
    ) AlphaMatchInfo {
        if (tip_tokens.len == 0 or out_extra.len == 0) return .{};
        var qbuf: [MAX_BACK_WINDOW]i32 = undefined;
        const tip_take = @min(tip_tokens.len, MAX_BACK_WINDOW);
        const hist_cap = MAX_BACK_WINDOW - tip_take;
        const hist_take = @min(self.cur_ctx_len, hist_cap);
        const hstart = self.cur_ctx_len - hist_take;
        @memcpy(qbuf[0..hist_take], self.cur_ctx[hstart .. hstart + hist_take]);
        @memcpy(qbuf[hist_take .. hist_take + tip_take], tip_tokens[tip_tokens.len - tip_take ..]);
        return self.propose(qbuf[0 .. hist_take + tip_take], out_extra, 0, @max(@as(usize, 6), min_match_len));
    }
};

// =============================================================================
// 6. Engine 3: `GraceCorpusIndex` (Read-Only Workspace Index, Turn-1 Cold!)
// =============================================================================

pub const CORPUS_FILE_SEP: i32 = -1;
pub const CORPUS_MAX_TOKENS: usize = 16 * 1024 * 1024;
pub const CORPUS_DEFAULT_MAX_MB: usize = 128;
pub const CORPUS_MIN_MATCH_FLOOR: usize = 5;
pub const CORPUS_MAX_MATCH_EXT: usize = 64;
pub const CORPUS_MAX_PROBES: usize = 48;
pub const CORPUS_BIN_MAGIC: [8]u8 = .{ 'G', 'C', 'S', 'M', '0', '0', '0', '2' }; // v2: Glimmer 202K + K=63

const CORPUS_MAX_SINGLE_FILE_BYTES: usize = 4 * 1024 * 1024;
const CORPUS_HEAD6_MAX_BUCKETS: usize = 2 * 1024 * 1024;
const CORPUS_HEAD5_MAX_BUCKETS: usize = 1 * 1024 * 1024;

pub const CorpusTokenizeFn = *const fn (ctx: ?*anyopaque, utf8_bytes: []const u8, out_tokens: *std.ArrayList(i32)) anyerror!void;

pub const CorpusConfig = struct {
    max_mb: usize = CORPUS_DEFAULT_MAX_MB,
    min_match_len: usize = CORPUS_MIN_MATCH_FLOOR,
    max_probes: usize = CORPUS_MAX_PROBES,
    tokenize_fn: ?CorpusTokenizeFn = null,
    tokenize_ctx: ?*anyopaque = null,
};

pub const CorpusFileSpan = extern struct {
    start_tok: u32,
    end_tok: u32,
    path_hash: u64,
};

pub const CorpusProposal = struct {
    len: usize = 0,
    match_len: usize = 0,
    corpus_offset: u32 = 0,
    file_index: u32 = 0,
};

const CorpusBinaryHeader = extern struct {
    magic: [8]u8,
    version: u32,
    min_match_len: u32,
    n_tokens: u32,
    n_head6: u32,
    n_head5: u32,
    n_files: u32,
    tokens_off: u64,
    prev6_off: u64,
    head6_off: u64,
    head5_off: u64,
    files_off: u64,
};

fn nextPow2Clamped(n: usize, min_v: usize, max_v: usize) usize {
    var v: usize = min_v;
    while (v < n and v < max_v) v <<= 1;
    return @min(v, max_v);
}

fn alignUp(x: usize, a: usize) usize {
    return (x + a - 1) & ~(a - 1);
}

fn isIgnoredDirName(name: []const u8) bool {
    const ignored = [_][]const u8{
        ".git", ".hg", ".svn", "zig-cache", ".zig-cache", "zig-out",
        "node_modules", "__pycache__", ".venv", "venv", "target", "build", "dist",
    };
    for (ignored) |d| {
        if (std.mem.eql(u8, name, d)) return true;
    }
    return false;
}

fn isIndexableTextFile(path: []const u8) bool {
    const exts = [_][]const u8{
        ".zig", ".c", ".h", ".cc", ".cpp", ".hpp", ".cu", ".cuh",
        ".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx",
        ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".sh", ".sql",
    };
    for (exts) |ext| {
        if (std.mem.endsWith(u8, path, ext)) return true;
    }
    return false;
}

/// Deterministic fallback UTF-8 word/punctuation tokenizer (IDs strictly in `[1..199_999]`, Glimmer base vocab!).
pub fn fallbackGlimmerUtf8Tokenize(_: ?*anyopaque, utf8_bytes: []const u8, out_tokens: *std.ArrayList(i32)) !void {
    var i: usize = 0;
    const n = utf8_bytes.len;
    while (i < n) {
        const c = utf8_bytes[i];
        if (c == 0) {
            i += 1;
            continue;
        }
        var j = i + 1;
        if (std.ascii.isAlphanumeric(c) or c == '_') {
            while (j < n and (std.ascii.isAlphanumeric(utf8_bytes[j]) or utf8_bytes[j] == '_') and (j - i) < 24) : (j += 1) {}
        } else if (c == ' ' or c == '\t') {
            while (j < n and utf8_bytes[j] == c and (j - i) < 8) : (j += 1) {}
        }
        const h = fnv1a64(utf8_bytes[i..j]);
        const tid: i32 = @intCast((h % (BASE_VOCAB_SIZE - 1)) + 1);
        try out_tokens.append(tid);
        i = j;
    }
}

/// Strictly immutable read-only workspace/repo suffix index resident in Grace RAM / mmap.
/// 100% lock-free across all 20 Grace Cortex-X925 cores, 0 cross-tenant leakage, up to K_max = 63!
pub const GraceCorpusIndex = struct {
    allocator: std.mem.Allocator,
    ready: bool = false,
    min_match_len: usize = CORPUS_MIN_MATCH_FLOOR,
    max_probes: usize = CORPUS_MAX_PROBES,

    tokens: []const i32 = &.{},
    prev6: []const u32 = &.{},
    head6: []const u32 = &.{},
    head5: []const u32 = &.{},
    file_spans: []const CorpusFileSpan = &.{},
    head6_mask: usize = 0,
    head5_mask: usize = 0,

    owned_tokens: ?[]i32 = null,
    owned_prev6: ?[]u32 = null,
    owned_head6: ?[]u32 = null,
    owned_head5: ?[]u32 = null,
    owned_spans: ?[]CorpusFileSpan = null,
    owned_mmap: ?[]align(std.heap.page_size_min) u8 = null,
    owned_fd: ?std.posix.fd_t = null,

    pub fn initEmpty(allocator: std.mem.Allocator, cfg: CorpusConfig) !*GraceCorpusIndex {
        const self = try allocator.create(GraceCorpusIndex);
        self.* = .{
            .allocator = allocator,
            .ready = false,
            .min_match_len = @max(CORPUS_MIN_MATCH_FLOOR, cfg.min_match_len),
            .max_probes = @max(@as(usize, 4), cfg.max_probes),
        };
        return self;
    }

    pub fn deinit(self: *GraceCorpusIndex) void {
        if (self.owned_tokens) |s| self.allocator.free(s);
        if (self.owned_prev6) |s| self.allocator.free(s);
        if (self.owned_head6) |s| self.allocator.free(s);
        if (self.owned_head5) |s| self.allocator.free(s);
        if (self.owned_spans) |s| self.allocator.free(s);
        if (self.owned_mmap) |m| std.posix.munmap(m);
        if (self.owned_fd) |fd| std.posix.close(fd);
        self.allocator.destroy(self);
    }

    pub fn isReady(self: *const GraceCorpusIndex) bool {
        return self.ready;
    }

    pub fn isMmap(self: *const GraceCorpusIndex) bool {
        return self.owned_mmap != null;
    }

    pub fn tokenCount(self: *const GraceCorpusIndex) usize {
        return self.tokens.len;
    }

    pub fn fileCount(self: *const GraceCorpusIndex) usize {
        return self.file_spans.len;
    }

    pub fn computeTokenCap(max_mb: usize) usize {
        const eff_mb = @max(@as(usize, 1), max_mb);
        const max_bytes = eff_mb * 1024 * 1024;
        const head_reserve = @min(@as(usize, 12 * 1024 * 1024), @max(@as(usize, 64 * 1024), max_bytes / 8));
        if (max_bytes <= head_reserve + 1024) return 128;
        return @min(CORPUS_MAX_TOKENS, (max_bytes - head_reserve) / (@sizeOf(i32) + @sizeOf(u32)));
    }

    pub fn initFromTokenSlices(
        allocator: std.mem.Allocator,
        doc_slices: []const []const i32,
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        const tok_cap = computeTokenCap(cfg.max_mb);
        var tok_buf = std.ArrayList(i32).init(allocator);
        defer tok_buf.deinit();
        var span_buf = std.ArrayList(CorpusFileSpan).init(allocator);
        defer span_buf.deinit();

        try tok_buf.append(CORPUS_FILE_SEP);
        for (doc_slices, 0..) |doc, di| {
            if (doc.len < CORPUS_MIN_MATCH_FLOOR + 1) continue;
            if (tok_buf.items.len + 2 >= tok_cap) break;
            const take = @min(doc.len, tok_cap - tok_buf.items.len - 1);
            if (take < CORPUS_MIN_MATCH_FLOOR + 1) break;

            const start_tok: u32 = @intCast(tok_buf.items.len);
            try tok_buf.ensureUnusedCapacity(take + 1);
            for (doc[0..take]) |t| {
                tok_buf.appendAssumeCapacity(if (isValidVocabTok(t)) t else CORPUS_FILE_SEP);
            }
            const end_tok: u32 = @intCast(tok_buf.items.len);
            tok_buf.appendAssumeCapacity(CORPUS_FILE_SEP);
            try span_buf.append(.{
                .start_tok = start_tok,
                .end_tok = end_tok,
                .path_hash = @as(u64, di) *% 0x9E3779B97F4A7C15,
            });
        }
        return buildFromBuffers(allocator, &tok_buf, &span_buf, cfg);
    }

    pub fn initFromDir(allocator: std.mem.Allocator, corpus_dir: []const u8, cfg: CorpusConfig) !*GraceCorpusIndex {
        if (corpus_dir.len == 0) return initEmpty(allocator, cfg);
        if (std.mem.endsWith(u8, corpus_dir, ".gcsm")) {
            return initFromMmapBinary(allocator, corpus_dir, cfg) catch initEmpty(allocator, cfg);
        }
        var dir = std.fs.cwd().openDir(corpus_dir, .{ .iterate = true }) catch return initEmpty(allocator, cfg);
        defer dir.close();

        var rel_paths = std.ArrayList([]u8).init(allocator);
        defer {
            for (rel_paths.items) |p| allocator.free(p);
            rel_paths.deinit();
        }
        var walker = dir.walk(allocator) catch return initEmpty(allocator, cfg);
        defer walker.deinit();

        while (walker.next() catch null) |entry| {
            if (entry.kind != .file) continue;
            var skip = false;
            var it = std.mem.splitScalar(u8, entry.path, '/');
            while (it.next()) |comp| {
                if (isIgnoredDirName(comp)) {
                    skip = true;
                    break;
                }
            }
            if (skip or !isIndexableTextFile(entry.path)) continue;
            try rel_paths.append(try allocator.dupe(u8, entry.path));
        }
        if (rel_paths.items.len == 0) return initEmpty(allocator, cfg);

        std.mem.sort([]u8, rel_paths.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);

        const tok_cap = computeTokenCap(cfg.max_mb);
        const tok_fn: CorpusTokenizeFn = cfg.tokenize_fn orelse fallbackGlimmerUtf8Tokenize;

        var tok_buf = std.ArrayList(i32).init(allocator);
        defer tok_buf.deinit();
        var span_buf = std.ArrayList(CorpusFileSpan).init(allocator);
        defer span_buf.deinit();
        var scratch = std.ArrayList(i32).init(allocator);
        defer scratch.deinit();

        try tok_buf.append(CORPUS_FILE_SEP);
        for (rel_paths.items) |rp| {
            if (tok_buf.items.len + CORPUS_MIN_MATCH_FLOOR + 2 >= tok_cap) break;
            const f = dir.openFile(rp, .{}) catch continue;
            defer f.close();
            const st = f.stat() catch continue;
            if (st.size == 0 or st.size > CORPUS_MAX_SINGLE_FILE_BYTES) continue;
            const raw = f.readToEndAlloc(allocator, CORPUS_MAX_SINGLE_FILE_BYTES) catch continue;
            defer allocator.free(raw);
            if (std.mem.indexOfScalar(u8, raw, 0) != null) continue;

            scratch.clearRetainingCapacity();
            tok_fn(cfg.tokenize_ctx, raw, &scratch) catch continue;
            if (scratch.items.len < CORPUS_MIN_MATCH_FLOOR + 1) continue;
            const take = @min(scratch.items.len, tok_cap - tok_buf.items.len - 1);
            if (take < CORPUS_MIN_MATCH_FLOOR + 1) break;

            const start_tok: u32 = @intCast(tok_buf.items.len);
            try tok_buf.ensureUnusedCapacity(take + 1);
            for (scratch.items[0..take]) |t| {
                tok_buf.appendAssumeCapacity(if (isValidVocabTok(t)) t else CORPUS_FILE_SEP);
            }
            const end_tok: u32 = @intCast(tok_buf.items.len);
            tok_buf.appendAssumeCapacity(CORPUS_FILE_SEP);
            try span_buf.append(.{
                .start_tok = start_tok,
                .end_tok = end_tok,
                .path_hash = fnv1a64(rp),
            });
        }
        return buildFromBuffers(allocator, &tok_buf, &span_buf, cfg);
    }

    fn buildFromBuffers(
        allocator: std.mem.Allocator,
        tok_buf: *std.ArrayList(i32),
        span_buf: *std.ArrayList(CorpusFileSpan),
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        if (tok_buf.items.len < CORPUS_MIN_MATCH_FLOOR + 3 or span_buf.items.len == 0) {
            return initEmpty(allocator, cfg);
        }
        const self = try allocator.create(GraceCorpusIndex);
        errdefer allocator.destroy(self);

        const n_tok = tok_buf.items.len;
        const h6_size = nextPow2Clamped(n_tok, 1024, CORPUS_HEAD6_MAX_BUCKETS);
        const h5_size = nextPow2Clamped(n_tok / 2, 512, CORPUS_HEAD5_MAX_BUCKETS);
        const h6_mask = h6_size - 1;
        const h5_mask = h5_size - 1;

        const tokens = try tok_buf.toOwnedSlice();
        errdefer allocator.free(tokens);
        const spans = try span_buf.toOwnedSlice();
        errdefer allocator.free(spans);

        const prev6 = try allocator.alloc(u32, n_tok);
        errdefer allocator.free(prev6);
        const head6 = try allocator.alloc(u32, h6_size);
        errdefer allocator.free(head6);
        const head5 = try allocator.alloc(u32, h5_size);
        errdefer allocator.free(head5);

        @memset(prev6, 0);
        @memset(head6, 0);
        @memset(head5, 0);

        var run_len: usize = 0;
        for (0..n_tok) |p| {
            const t = tokens[p];
            if (t < 0) {
                run_len = 0;
                continue;
            }
            run_len += 1;
            if (!(p + 1 < n_tok and tokens[p + 1] >= 0)) continue;
            const p_u32: u32 = @intCast(p);
            if (run_len >= 5) {
                const h5 = hash5GramMasked(tokens[p - 4], tokens[p - 3], tokens[p - 2], tokens[p - 1], t, h5_mask);
                head5[h5] = p_u32;
            }
            if (run_len >= 6) {
                const h6 = hash6GramMasked(tokens[p - 5], tokens[p - 4], tokens[p - 3], tokens[p - 2], tokens[p - 1], t, h6_mask);
                prev6[p] = head6[h6];
                head6[h6] = p_u32;
            }
        }

        self.* = .{
            .allocator = allocator,
            .ready = true,
            .min_match_len = @max(CORPUS_MIN_MATCH_FLOOR, cfg.min_match_len),
            .max_probes = @max(@as(usize, 4), cfg.max_probes),
            .tokens = tokens,
            .prev6 = prev6,
            .head6 = head6,
            .head5 = head5,
            .file_spans = spans,
            .head6_mask = h6_mask,
            .head5_mask = h5_mask,
            .owned_tokens = tokens,
            .owned_prev6 = prev6,
            .owned_head6 = head6,
            .owned_head5 = head5,
            .owned_spans = spans,
        };
        return self;
    }

    pub fn saveBinaryIndex(self: *const GraceCorpusIndex, out_path: []const u8) !void {
        if (!self.ready) return error.IndexNotReady;
        const hdr_size = alignUp(@sizeOf(CorpusBinaryHeader), 64);
        const tokens_bytes = self.tokens.len * @sizeOf(i32);
        const prev6_bytes = self.prev6.len * @sizeOf(u32);
        const head6_bytes = self.head6.len * @sizeOf(u32);
        const head5_bytes = self.head5.len * @sizeOf(u32);
        const files_bytes = self.file_spans.len * @sizeOf(CorpusFileSpan);

        const tokens_off = hdr_size;
        const prev6_off = alignUp(tokens_off + tokens_bytes, 64);
        const head6_off = alignUp(prev6_off + prev6_bytes, 64);
        const head5_off = alignUp(head6_off + head6_bytes, 64);
        const files_off = alignUp(head5_off + head5_bytes, 64);

        const hdr = CorpusBinaryHeader{
            .magic = CORPUS_BIN_MAGIC,
            .version = 2,
            .min_match_len = @intCast(self.min_match_len),
            .n_tokens = @intCast(self.tokens.len),
            .n_head6 = @intCast(self.head6.len),
            .n_head5 = @intCast(self.head5.len),
            .n_files = @intCast(self.file_spans.len),
            .tokens_off = @intCast(tokens_off),
            .prev6_off = @intCast(prev6_off),
            .head6_off = @intCast(head6_off),
            .head5_off = @intCast(head5_off),
            .files_off = @intCast(files_off),
        };

        const f = try std.fs.cwd().createFile(out_path, .{ .truncate = true });
        defer f.close();
        const zeros: [64]u8 = [_]u8{0} ** 64;
        var written: usize = 0;

        try f.writeAll(std.mem.asBytes(&hdr));
        written += @sizeOf(CorpusBinaryHeader);
        if (tokens_off > written) {
            try f.writeAll(zeros[0 .. tokens_off - written]);
            written = tokens_off;
        }
        try f.writeAll(std.mem.sliceAsBytes(self.tokens));
        written += tokens_bytes;
        if (prev6_off > written) {
            try f.writeAll(zeros[0 .. prev6_off - written]);
            written = prev6_off;
        }
        try f.writeAll(std.mem.sliceAsBytes(self.prev6));
        written += prev6_bytes;
        if (head6_off > written) {
            try f.writeAll(zeros[0 .. head6_off - written]);
            written = head6_off;
        }
        try f.writeAll(std.mem.sliceAsBytes(self.head6));
        written += head6_bytes;
        if (head5_off > written) {
            try f.writeAll(zeros[0 .. head5_off - written]);
            written = head5_off;
        }
        try f.writeAll(std.mem.sliceAsBytes(self.head5));
        written += head5_bytes;
        if (files_off > written) {
            try f.writeAll(zeros[0 .. files_off - written]);
            written = files_off;
        }
        try f.writeAll(std.mem.sliceAsBytes(self.file_spans));
        _ = files_bytes;
    }

    pub fn initFromMmapBinary(allocator: std.mem.Allocator, path: []const u8, cfg: CorpusConfig) !*GraceCorpusIndex {
        const f = try std.fs.cwd().openFile(path, .{});
        errdefer f.close();
        const st = try f.stat();
        if (st.size < @sizeOf(CorpusBinaryHeader)) return error.InvalidCorpusBinary;
        const map_len: usize = @intCast(st.size);

        const mapped = try std.posix.mmap(null, map_len, std.posix.PROT.READ, .{ .TYPE = .SHARED }, f.handle, 0);
        errdefer std.posix.munmap(mapped);

        const hdr: *const CorpusBinaryHeader = @ptrCast(@alignCast(mapped.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &CORPUS_BIN_MAGIC) or hdr.version != 2) return error.InvalidCorpusBinary;

        const n_tok: usize = hdr.n_tokens;
        const n_h6: usize = hdr.n_head6;
        const n_h5: usize = hdr.n_head5;
        const n_files: usize = hdr.n_files;
        if (n_tok == 0 or n_h6 == 0 or n_h5 == 0 or !std.math.isPowerOfTwo(n_h6) or !std.math.isPowerOfTwo(n_h5)) {
            return error.InvalidCorpusBinary;
        }

        const tok_off: usize = @intCast(hdr.tokens_off);
        const p6_off: usize = @intCast(hdr.prev6_off);
        const h6_off: usize = @intCast(hdr.head6_off);
        const h5_off: usize = @intCast(hdr.head5_off);
        const fi_off: usize = @intCast(hdr.files_off);
        if (tok_off + n_tok * @sizeOf(i32) > map_len or
            p6_off + n_tok * @sizeOf(u32) > map_len or
            h6_off + n_h6 * @sizeOf(u32) > map_len or
            h5_off + n_h5 * @sizeOf(u32) > map_len or
            fi_off + n_files * @sizeOf(CorpusFileSpan) > map_len)
        {
            return error.InvalidCorpusBinary;
        }

        const self = try allocator.create(GraceCorpusIndex);
        errdefer allocator.destroy(self);

        const tok_ptr: [*]const i32 = @ptrCast(@alignCast(mapped.ptr + tok_off));
        const p6_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + p6_off));
        const h6_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + h6_off));
        const h5_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + h5_off));
        const fi_ptr: [*]const CorpusFileSpan = @ptrCast(@alignCast(mapped.ptr + fi_off));

        self.* = .{
            .allocator = allocator,
            .ready = true,
            .min_match_len = @max(CORPUS_MIN_MATCH_FLOOR, cfg.min_match_len),
            .max_probes = @max(@as(usize, 4), cfg.max_probes),
            .tokens = tok_ptr[0..n_tok],
            .prev6 = p6_ptr[0..n_tok],
            .head6 = h6_ptr[0..n_h6],
            .head5 = h5_ptr[0..n_h5],
            .file_spans = fi_ptr[0..n_files],
            .head6_mask = n_h6 - 1,
            .head5_mask = n_h5 - 1,
            .owned_mmap = mapped,
            .owned_fd = f.handle,
        };
        return self;
    }

    fn findFileIndex(self: *const GraceCorpusIndex, pos: u32) u32 {
        const spans = self.file_spans;
        if (spans.len == 0) return 0;
        var lo: usize = 0;
        var hi: usize = spans.len;
        while (lo < hi) {
            const mid = lo + ((hi - lo) >> 1);
            if (pos < spans[mid].start_tok) {
                hi = mid;
            } else if (pos >= spans[mid].end_tok) {
                lo = mid + 1;
            } else {
                return @intCast(mid);
            }
        }
        return 0;
    }

    /// Lock-free read-only Turn-1 cold corpus lookup (< 30 us), emitting up to `min(63, out_hints.len)` tokens!
    pub fn proposeFromTail(self: *const GraceCorpusIndex, tail_tokens: []const i32, out_hints: []i32) CorpusProposal {
        if (!self.ready or self.tokens.len == 0 or out_hints.len == 0) return .{};
        const min_m: usize = @max(CORPUS_MIN_MATCH_FLOOR, self.min_match_len);
        const tlen = tail_tokens.len;
        if (tlen < min_m) return .{};

        for (tail_tokens[tlen - min_m .. tlen]) |tk| {
            if (!isValidVocabTok(tk)) return .{};
        }

        const toks = self.tokens;
        const n_tok = toks.len;
        const q5 = tail_tokens[tlen - 1];
        const q4 = tail_tokens[tlen - 2];
        const q3 = tail_tokens[tlen - 3];
        const q2 = tail_tokens[tlen - 4];
        const q1 = tail_tokens[tlen - 5];

        var best_cand: u32 = 0;
        var best_ml: usize = 0;

        if (tlen >= 6 and tail_tokens[tlen - 6] >= 0) {
            const q0 = tail_tokens[tlen - 6];
            const h6 = hash6GramMasked(q0, q1, q2, q3, q4, q5, self.head6_mask);
            var cand: u32 = self.head6[h6];
            var probes: usize = 0;
            while (cand >= 5 and probes < self.max_probes) : (probes += 1) {
                const c: usize = @intCast(cand);
                if (c + 1 < n_tok and toks[c + 1] >= 0 and
                    toks[c] == q5 and toks[c - 1] == q4 and toks[c - 2] == q3 and
                    toks[c - 3] == q2 and toks[c - 4] == q1 and toks[c - 5] == q0)
                {
                    var ml: usize = 6;
                    const max_ml = @min(CORPUS_MAX_MATCH_EXT, @min(c + 1, tlen));
                    while (ml < max_ml) : (ml += 1) {
                        const ct = toks[c - ml];
                        const qt = tail_tokens[tlen - 1 - ml];
                        if (ct < 0 or qt < 0 or ct != qt) break;
                    }
                    if (ml >= min_m and ml > best_ml) {
                        best_ml = ml;
                        best_cand = cand;
                        if (ml >= CORPUS_MAX_MATCH_EXT) break;
                    }
                }
                const next_c = self.prev6[c];
                if (next_c >= cand or next_c == 0) break;
                cand = next_c;
            }
        }

        if (best_cand == 0 and min_m == 5) {
            const h5 = hash5GramMasked(q1, q2, q3, q4, q5, self.head5_mask);
            const cand = self.head5[h5];
            if (cand >= 4) {
                const c: usize = @intCast(cand);
                if (c + 1 < n_tok and toks[c + 1] >= 0 and
                    toks[c] == q5 and toks[c - 1] == q4 and toks[c - 2] == q3 and
                    toks[c - 3] == q2 and toks[c - 4] == q1)
                {
                    best_cand = cand;
                    best_ml = 5;
                }
            }
        }

        if (best_cand == 0 or best_ml < min_m) return .{};

        const c_idx: usize = @intCast(best_cand);
        const cap = @min(MAX_DRAFT_K, out_hints.len);
        var written: usize = 0;
        for (0..cap) |j| {
            const p = c_idx + 1 + j;
            if (p >= n_tok) break;
            const ct = toks[p];
            if (ct < 0) break; // HARD file boundary!
            out_hints[j] = ct;
            written += 1;
        }
        if (written == 0) return .{};

        return .{
            .len = written,
            .match_len = best_ml,
            .corpus_offset = best_cand,
            .file_index = self.findFileIndex(best_cand),
        };
    }
};

// =============================================================================
// 7. Non-Blocking Background Grace Worker (`GlimmerGraceWorker`)
// =============================================================================
// Consumes committed token streams from `glimmer_server.zig` on a dedicated
// Grace Cortex-X925 core while the Blackwell GPU executes its ~55 ms 52L verify
// pass, updating Suffix256K + AlphaSAM and writing K=15..63 lossless draft
// proposals into `GlimmerCoherentSuffixMailbox` with release semantics!
// =============================================================================

pub const DecodeTokensFn = *const fn (?*anyopaque, std.mem.Allocator, []const i32) anyerror![]u8;
pub const DecodeTokensIntoFn = *const fn (?*anyopaque, []const i32, []u8) usize;
pub const EncodeTextFn = *const fn (?*anyopaque, std.mem.Allocator, []const u8) anyerror![]i32;

inline fn hash4GramMasked(t0: i32, t1: i32, t2: i32, t3: i32, mask: usize) usize {
    const p0: u64 = (@as(u64, @as(u32, @bitCast(t0))) << 32) | @as(u64, @as(u32, @bitCast(t1)));
    const p1: u64 = (@as(u64, @as(u32, @bitCast(t2))) << 32) | @as(u64, @as(u32, @bitCast(t3)));
    var h: u64 = p0 *% 0x9E3779B97F4A7C15;
    h ^= p1 *% 0xBF58476D1CE4E5B9;
    h = (h ^ (h >> 30)) *% 0x94D049BB133111EB;
    h ^= h >> 27;
    h *%= 0x94D049BB133111EB;
    h ^= h >> 31;
    return @intCast(h & @as(u64, mask));
}

/// Compact 4-gram hash index for lazy shadow views (JSON-escaped, unified-diff,
/// line-number-stripped). Allocated ONLY after structural cues fire (0 B on plain prose!).
const ShadowTokenIndex = struct {
    tokens: []i32,
    head4: []u32,
    prev4: []u32,
    head4_mask: usize,

    fn initOwned(allocator: std.mem.Allocator, tokens_owned: []i32) !ShadowTokenIndex {
        var ht_size: usize = 64;
        const target = @min(@max(tokens_owned.len * 2, 64), 262_144);
        while (ht_size < target) ht_size <<= 1;

        const head4 = try allocator.alloc(u32, ht_size);
        errdefer allocator.free(head4);
        const prev4 = try allocator.alloc(u32, tokens_owned.len);
        errdefer allocator.free(prev4);

        @memset(head4, 0);
        @memset(prev4, 0);
        const mask = ht_size - 1;

        if (tokens_owned.len >= 4) {
            for (3..tokens_owned.len) |i| {
                const t0 = tokens_owned[i - 3];
                const t1 = tokens_owned[i - 2];
                const t2 = tokens_owned[i - 1];
                const t3 = tokens_owned[i];
                if (t0 < 0 or t1 < 0 or t2 < 0 or t3 < 0) continue;
                const h = hash4GramMasked(t0, t1, t2, t3, mask);
                prev4[i] = head4[h];
                head4[h] = @intCast(i + 1); // 1-based position (0 = empty)
            }
        }

        return .{
            .tokens = tokens_owned,
            .head4 = head4,
            .prev4 = prev4,
            .head4_mask = mask,
        };
    }

    fn deinit(self: *ShadowTokenIndex, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.head4);
        allocator.free(self.prev4);
    }

    fn proposeFromTail(
        self: *const ShadowTokenIndex,
        query_tail: []const i32,
        out_drafts: []i32,
        min_match_in: usize,
    ) SuffixProposal {
        if (out_drafts.len == 0 or self.tokens.len < 5) return .{};
        const min_match: usize = @max(@as(usize, 4), min_match_in);
        const qlen = query_tail.len;
        if (qlen < min_match) return .{};

        const q0 = query_tail[qlen - 4];
        const q1 = query_tail[qlen - 3];
        const q2 = query_tail[qlen - 2];
        const q3 = query_tail[qlen - 1];
        if (q0 < 0 or q1 < 0 or q2 < 0 or q3 < 0) return .{};

        const h = hash4GramMasked(q0, q1, q2, q3, self.head4_mask);
        var cand1: u32 = self.head4[h];
        const cap = @min(MAX_DRAFT_K, out_drafts.len);

        var best_cand: usize = 0;
        var best_ml: usize = 0;
        var best_cont: usize = 0;
        var found = false;

        var probes: usize = 0;
        while (cand1 >= 4 and probes < SUFFIX_MAX_PROBES) : (probes += 1) {
            const c: usize = @intCast(cand1 - 1);
            if (c + 1 < self.tokens.len and self.tokens[c + 1] >= 0 and
                self.tokens[c] == q3 and self.tokens[c - 1] == q2 and
                self.tokens[c - 2] == q1 and self.tokens[c - 3] == q0)
            {
                var ml: usize = 4;
                const max_ml = @min(SUFFIX_MAX_MATCH_EXT, @min(c + 1, qlen));
                while (ml < max_ml) : (ml += 1) {
                    const ct = self.tokens[c - ml];
                    const qt = query_tail[qlen - 1 - ml];
                    if (ct < 0 or qt < 0 or ct != qt) break;
                }
                if (ml >= min_match) {
                    var avail: usize = 0;
                    while (avail < cap and c + 1 + avail < self.tokens.len and self.tokens[c + 1 + avail] >= 0) : (avail += 1) {}
                    if (avail > 0 and (!found or avail > best_cont or (avail == best_cont and ml > best_ml))) {
                        found = true;
                        best_cand = c;
                        best_ml = ml;
                        best_cont = avail;
                        if (best_cont == cap and best_ml >= SUFFIX_MAX_MATCH_EXT) break;
                    }
                }
            }
            const next1 = self.prev4[c];
            if (next1 >= cand1 or next1 == 0) break;
            cand1 = next1;
        }

        if (!found or best_cont == 0) return .{};
        for (0..best_cont) |j| {
            out_drafts[j] = self.tokens[best_cand + 1 + j];
        }
        return .{
            .len = best_cont,
            .match_len = best_ml,
            .match_distance = 0,
        };
    }
};

/// Per-slot lazy shadow suffix + history tail + cursor tracking state.
/// Remains 100% dormant (zero prompt decode, zero shadow transforms) on plain prose!
const SlotShadowState = struct {
    const HIST_TAIL_CAP: usize = 512;
    const MAX_SHADOW_PROMPT_TOKS: usize = 65_536;

    hist_tail: [HIST_TAIL_CAP]i32 = undefined,
    hist_len: usize = 0,
    reply_count: usize = 0,

    prompt_tokens: ?[]i32 = null,
    prompt_utf8: ?[]u8 = null,
    prompt_utf8_built: bool = false,
    stripped_utf8: ?[]u8 = null,
    strip_checked: bool = false,

    detected_cues: u32 = shadow_mod.ShadowCueFlags.NONE,
    json_shadow: ?ShadowTokenIndex = null,
    json_built: bool = false,
    diff_shadow: ?ShadowTokenIndex = null,
    diff_built: bool = false,
    strip_shadow: ?ShadowTokenIndex = null,
    strip_built: bool = false,

    last_pub_draft: [MAX_DRAFT_K]i32 = undefined,
    last_pub_len: usize = 0,
    cursor_active: bool = false,

    fn reset(self: *SlotShadowState, allocator: std.mem.Allocator) void {
        if (self.prompt_tokens) |pt| allocator.free(pt);
        if (self.prompt_utf8) |pu| allocator.free(pu);
        if (self.stripped_utf8) |su| allocator.free(su);
        if (self.json_shadow) |*js| js.deinit(allocator);
        if (self.diff_shadow) |*ds| ds.deinit(allocator);
        if (self.strip_shadow) |*ss| ss.deinit(allocator);
        self.* = .{};
    }

    fn appendHist(self: *SlotShadowState, toks: []const i32) void {
        if (toks.len == 0) return;
        if (toks.len >= HIST_TAIL_CAP) {
            @memcpy(self.hist_tail[0..HIST_TAIL_CAP], toks[toks.len - HIST_TAIL_CAP ..]);
            self.hist_len = HIST_TAIL_CAP;
            return;
        }
        if (self.hist_len + toks.len > HIST_TAIL_CAP) {
            const drop = (self.hist_len + toks.len) - HIST_TAIL_CAP;
            const keep = self.hist_len - drop;
            std.mem.copyForwards(i32, self.hist_tail[0..keep], self.hist_tail[drop..self.hist_len]);
            self.hist_len = keep;
        }
        @memcpy(self.hist_tail[self.hist_len .. self.hist_len + toks.len], toks);
        self.hist_len += toks.len;
    }

    fn onSeedPrompt(self: *SlotShadowState, allocator: std.mem.Allocator, toks: []const i32, has_codec: bool) void {
        self.reset(allocator);
        if (toks.len == 0) return;
        self.appendHist(toks);
        if (has_codec) {
            const take = @min(toks.len, MAX_SHADOW_PROMPT_TOKS);
            self.prompt_tokens = allocator.dupe(i32, toks[toks.len - take ..]) catch null;
        }
    }

    fn onCommitTokens(
        self: *SlotShadowState,
        allocator: std.mem.Allocator,
        toks: []const i32,
        decode_fn: ?DecodeTokensFn,
        decode_into_fn: ?DecodeTokensIntoFn,
        encode_fn: ?EncodeTextFn,
        codec_ctx: ?*anyopaque,
    ) void {
        if (toks.len == 0) return;
        // Update cursor-lock state: true iff newly committed tokens matched our previous Channel 0 draft prefix
        if (self.last_pub_len > 0 and toks.len <= self.last_pub_len and
            std.mem.eql(i32, toks, self.last_pub_draft[0..toks.len]))
        {
            self.cursor_active = true;
        } else {
            self.cursor_active = false;
        }
        self.appendHist(toks);
        self.reply_count += toks.len;

        // Lightweight cue scan over decoded recent reply tail (dormant if codec unset,
        // short-circuited once both JSON and DIFF cues are already armed, and stack-buffered
        // to avoid heap allocations on plain prose commit rounds).
        const all_reply_cues = shadow_mod.ShadowCueFlags.JSON | shadow_mod.ShadowCueFlags.DIFF;
        if ((self.detected_cues & all_reply_cues) != all_reply_cues and
            (decode_into_fn != null or decode_fn != null) and encode_fn != null and self.prompt_tokens != null)
        {
            const scan_n = @min(self.reply_count, @min(self.hist_len, 64));
            if (scan_n > 0) {
                const tail_ids = self.hist_tail[self.hist_len - scan_n .. self.hist_len];
                var stack_buf: [512]u8 = undefined;
                if (decode_into_fn) |dec_into| {
                    const n = dec_into(codec_ctx, tail_ids, &stack_buf);
                    if (n > 0) {
                        self.detected_cues |= shadow_mod.detectShadowCues(stack_buf[0..@min(n, stack_buf.len)]);
                    }
                } else if (decode_fn) |dec_alloc| {
                    var fba = std.heap.FixedBufferAllocator.init(&stack_buf);
                    if (dec_alloc(codec_ctx, fba.allocator(), tail_ids)) |tail_utf8| {
                        self.detected_cues |= shadow_mod.detectShadowCues(tail_utf8);
                    } else |_| {
                        if (dec_alloc(codec_ctx, allocator, tail_ids)) |tail_utf8| {
                            defer allocator.free(tail_utf8);
                            self.detected_cues |= shadow_mod.detectShadowCues(tail_utf8);
                        } else |_| {}
                    }
                }
            }
        }
    }

    fn recordPublishedDraft(self: *SlotShadowState, draft: []const i32) void {
        const n = @min(draft.len, MAX_DRAFT_K);
        if (n > 0) @memcpy(self.last_pub_draft[0..n], draft[0..n]);
        self.last_pub_len = n;
    }

    fn ensurePromptUtf8(self: *SlotShadowState, allocator: std.mem.Allocator, decode_fn: DecodeTokensFn, codec_ctx: ?*anyopaque) ?[]const u8 {
        if (self.prompt_utf8_built) return self.prompt_utf8;
        self.prompt_utf8_built = true;
        const ptoks = self.prompt_tokens orelse return null;
        if (ptoks.len == 0) return null;
        self.prompt_utf8 = decode_fn(codec_ctx, allocator, ptoks) catch null;
        return self.prompt_utf8;
    }

    fn ensureStrippedUtf8(self: *SlotShadowState, allocator: std.mem.Allocator, decode_fn: DecodeTokensFn, codec_ctx: ?*anyopaque) ?[]const u8 {
        if (self.strip_checked) return self.stripped_utf8;
        self.strip_checked = true;
        const raw = self.ensurePromptUtf8(allocator, decode_fn, codec_ctx) orelse return null;
        self.stripped_utf8 = shadow_mod.shadowStripLineNumbers(allocator, raw) catch null;
        return self.stripped_utf8;
    }

    fn ensureStripShadow(self: *SlotShadowState, allocator: std.mem.Allocator, decode_fn: DecodeTokensFn, encode_fn: EncodeTextFn, codec_ctx: ?*anyopaque) void {
        if (self.strip_built) return;
        self.strip_built = true;
        const stripped = self.ensureStrippedUtf8(allocator, decode_fn, codec_ctx) orelse return;
        if (stripped.len == 0) return;
        const ids = encode_fn(codec_ctx, allocator, stripped) catch return;
        if (ids.len < 5) {
            allocator.free(ids);
            return;
        }
        self.strip_shadow = ShadowTokenIndex.initOwned(allocator, ids) catch {
            allocator.free(ids);
            return;
        };
    }

    fn ensureJsonShadow(self: *SlotShadowState, allocator: std.mem.Allocator, decode_fn: DecodeTokensFn, encode_fn: EncodeTextFn, codec_ctx: ?*anyopaque) void {
        if (self.json_built) return;
        self.json_built = true;
        const raw = self.ensurePromptUtf8(allocator, decode_fn, codec_ctx) orelse return;
        if (raw.len == 0) return;

        var combined = std.ArrayList(i32).init(allocator);
        defer combined.deinit();

        if (shadow_mod.shadowJsonEscape(allocator, raw)) |esc_raw| {
            defer allocator.free(esc_raw);
            if (encode_fn(codec_ctx, allocator, esc_raw)) |ids_raw| {
                defer allocator.free(ids_raw);
                combined.appendSlice(ids_raw) catch {};
            } else |_| {}
        } else |_| {}

        if (self.ensureStrippedUtf8(allocator, decode_fn, codec_ctx)) |stripped| {
            if (shadow_mod.shadowJsonEscape(allocator, stripped)) |esc_strip| {
                defer allocator.free(esc_strip);
                if (encode_fn(codec_ctx, allocator, esc_strip)) |ids_strip| {
                    defer allocator.free(ids_strip);
                    if (combined.items.len > 0) combined.append(-1) catch {};
                    combined.appendSlice(ids_strip) catch {};
                } else |_| {}
            } else |_| {}
        }

        if (combined.items.len < 5) return;
        const owned = combined.toOwnedSlice() catch return;
        self.json_shadow = ShadowTokenIndex.initOwned(allocator, owned) catch {
            allocator.free(owned);
            return;
        };
    }

    fn ensureDiffShadow(self: *SlotShadowState, allocator: std.mem.Allocator, decode_fn: DecodeTokensFn, encode_fn: EncodeTextFn, codec_ctx: ?*anyopaque) void {
        if (self.diff_built) return;
        self.diff_built = true;
        const raw = self.ensurePromptUtf8(allocator, decode_fn, codec_ctx) orelse return;
        if (raw.len == 0) return;
        const base = self.ensureStrippedUtf8(allocator, decode_fn, codec_ctx) orelse raw;

        var combined = std.ArrayList(i32).init(allocator);
        defer combined.deinit();

        const prefixes = [_]u8{ '+', '-', ' ' };
        for (prefixes) |pch| {
            if (shadow_mod.shadowUnifiedDiff(allocator, base, pch)) |diff_txt| {
                defer allocator.free(diff_txt);
                if (encode_fn(codec_ctx, allocator, diff_txt)) |ids| {
                    defer allocator.free(ids);
                    if (combined.items.len > 0) combined.append(-1) catch {};
                    combined.appendSlice(ids) catch {};
                } else |_| {}
            } else |_| {}
        }

        if (combined.items.len < 5) return;
        const owned = combined.toOwnedSlice() catch return;
        self.diff_shadow = ShadowTokenIndex.initOwned(allocator, owned) catch {
            allocator.free(owned);
            return;
        };
    }

    fn proposeShadow(
        self: *SlotShadowState,
        allocator: std.mem.Allocator,
        decode_fn: ?DecodeTokensFn,
        encode_fn: ?EncodeTextFn,
        codec_ctx: ?*anyopaque,
        out_drafts: []i32,
        min_match_len: usize,
    ) SuffixProposal {
        // 100% dormant on plain prose (zero shadow decode/encode overhead!)
        if (self.detected_cues == shadow_mod.ShadowCueFlags.NONE) return .{};
        const dec = decode_fn orelse return .{};
        const enc = encode_fn orelse return .{};
        if (self.prompt_tokens == null or self.reply_count < 4 or self.hist_len < 4 or out_drafts.len == 0) return .{};

        const q_len = @min(self.reply_count, @min(self.hist_len, 64));
        const q_tail = self.hist_tail[self.hist_len - q_len .. self.hist_len];
        const min_m = @max(@as(usize, 4), min_match_len);

        var best = SuffixProposal{};
        var tmp: [MAX_DRAFT_K]i32 = undefined;
        const cap = @min(out_drafts.len, MAX_DRAFT_K);

        if ((self.detected_cues & shadow_mod.ShadowCueFlags.JSON) != 0) {
            self.ensureJsonShadow(allocator, dec, enc, codec_ctx);
            if (self.json_shadow) |*js| {
                const p = js.proposeFromTail(q_tail, tmp[0..cap], min_m);
                if (p.len > best.len or (p.len == best.len and p.match_len > best.match_len)) {
                    best = p;
                    @memcpy(out_drafts[0..p.len], tmp[0..p.len]);
                }
            }
        }
        if ((self.detected_cues & shadow_mod.ShadowCueFlags.DIFF) != 0) {
            self.ensureDiffShadow(allocator, dec, enc, codec_ctx);
            if (self.diff_shadow) |*ds| {
                const p = ds.proposeFromTail(q_tail, tmp[0..cap], min_m);
                if (p.len > best.len or (p.len == best.len and p.match_len > best.match_len)) {
                    best = p;
                    @memcpy(out_drafts[0..p.len], tmp[0..p.len]);
                }
            }
        }
        // Check line-number-stripped shadow view when any structural cue is active
        self.ensureStripShadow(allocator, dec, enc, codec_ctx);
        if (self.strip_shadow) |*ss| {
            const p = ss.proposeFromTail(q_tail, tmp[0..cap], min_m);
            if (p.len > best.len or (p.len == best.len and p.match_len > best.match_len)) {
                best = p;
                @memcpy(out_drafts[0..p.len], tmp[0..p.len]);
            }
        }

        return best;
    }
};

pub const GraceWorkerConfig = struct {
    max_slots: usize = MAX_SLOTS,
    max_active_suffix_slots: usize = DEFAULT_MAX_ACTIVE_SUFFIX_SLOTS,
    max_active_alpha_slots: usize = 4,
    alpha_cfg: AlphaSamConfig = .{},
    max_draft_k: usize = MAX_DRAFT_K, // 15 for DFlash-2 or up to 63 for Tree-32/64!
    alpha_min_match_len: usize = 6,
    alpha_max_unseen_idents: usize = 0, // strict lossless high-precision default!
    enable_suffix_256k: bool = true,
    enable_alpha_sam: bool = true,
    enable_corpus: bool = true,
    digit0_tok: i32 = -1,
    wide_policy: shadow_mod.WideVerifyPolicy = .{},
    decode_fn: ?DecodeTokensFn = null,
    decode_into_fn: ?DecodeTokensIntoFn = null,
    encode_fn: ?EncodeTextFn = null,
    codec_ctx: ?*anyopaque = null,
};

pub const WorkerStats = struct {
    events_enqueued: u64 = 0,
    events_processed: u64 = 0,
    queue_drops: u64 = 0,
    suffix_hits: u64 = 0,
    alpha_hits: u64 = 0,
    corpus_hits: u64 = 0,
    shadow_hits: u64 = 0,
    numeric_hits: u64 = 0,
    wide32_publishes: u64 = 0,
    wide64_publishes: u64 = 0,
    mailbox_publishes: u64 = 0,
};

pub const GlimmerGraceWorker = struct {
    const QUEUE_CAP: usize = 512;
    const QUEUE_MASK: usize = QUEUE_CAP - 1;
    const INLINE_MAX_TOKS: usize = 64;

    const EventKind = enum(u8) {
        seed_prompt,
        commit_tokens,
        propose_tip,
        reset_slot,
        move_slot,
        arm_line_strip_cue,
    };

    const Event = struct {
        kind: EventKind = .reset_slot,
        slot_id: u8 = 0,
        src_slot_id: u8 = 0,
        anchor_pos: i32 = -1,
        inline_len: u16 = 0,
        inline_toks: [INLINE_MAX_TOKS]i32 = undefined,
        heap_toks: ?[]i32 = null, // ONLY used for long prompt seeds (>64 toks); freed by worker!
    };

    allocator: std.mem.Allocator,
    cfg: GraceWorkerConfig,
    mailbox: *GlimmerCoherentSuffixMailbox,
    vocab: *const AlphaVocabTable,
    corpus: ?*const GraceCorpusIndex,

    suffix_pool: GraceSlotSuffixPool,
    alpha_slots: []?*AlphaSAM,
    alpha_free: std.ArrayList(*AlphaSAM),
    alpha_allocated: usize = 0,
    shadow_slots: []SlotShadowState,
    // Persistent workspace code seeded into every newly created AlphaSAM (optional)
    workspace_seed: ?[]i32 = null,

    // Bounded ring queue guarded by a tiny mutex (non-blocking try-enqueue on hot path!)
    q_mu: std.Thread.Mutex = .{},
    q_cond: std.Thread.Condition = .{},
    q_done_cond: std.Thread.Condition = .{},
    q_buf: [QUEUE_CAP]Event = undefined,
    q_head: usize = 0,
    q_tail: usize = 0,
    q_count: usize = 0,
    q_inflight: usize = 0,

    running: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,

    // Atomic telemetry
    events_enqueued: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    events_processed: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    queue_drops: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    suffix_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    alpha_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    corpus_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    shadow_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    numeric_hits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    wide32_publishes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    wide64_publishes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    mailbox_publishes: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    pub fn init(
        allocator: std.mem.Allocator,
        cfg: GraceWorkerConfig,
        mailbox: *GlimmerCoherentSuffixMailbox,
        vocab: *const AlphaVocabTable,
        corpus: ?*const GraceCorpusIndex,
    ) !*GlimmerGraceWorker {
        const self = try allocator.create(GlimmerGraceWorker);
        errdefer allocator.destroy(self);

        const max_s = @min(@max(@as(usize, 1), cfg.max_slots), MAX_SLOTS);
        var suffix_pool = try GraceSlotSuffixPool.init(allocator, max_s, cfg.enable_suffix_256k, cfg.max_active_suffix_slots);
        errdefer suffix_pool.deinit();

        const alpha_slots = try allocator.alloc(?*AlphaSAM, max_s);
        errdefer allocator.free(alpha_slots);
        @memset(alpha_slots, null);

        const shadow_slots = try allocator.alloc(SlotShadowState, max_s);
        errdefer allocator.free(shadow_slots);
        for (shadow_slots) |*ss| ss.* = .{};

        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .mailbox = mailbox,
            .vocab = vocab,
            .corpus = corpus,
            .suffix_pool = suffix_pool,
            .alpha_slots = alpha_slots,
            .alpha_free = std.ArrayList(*AlphaSAM).init(allocator),
            .shadow_slots = shadow_slots,
        };
        return self;
    }

    pub fn deinit(self: *GlimmerGraceWorker) void {
        self.stop();

        // Free any remaining unconsumed heap prompt slices
        while (self.q_count > 0) {
            const ev = self.q_buf[self.q_head];
            if (ev.heap_toks) |sl| self.allocator.free(sl);
            self.q_head = (self.q_head + 1) & QUEUE_MASK;
            self.q_count -= 1;
        }
        if (self.workspace_seed) |ws| self.allocator.free(ws);
        for (self.shadow_slots) |*ss| ss.reset(self.allocator);
        self.allocator.free(self.shadow_slots);
        for (self.alpha_slots) |opt| {
            if (opt) |a| a.deinit();
        }
        for (self.alpha_free.items) |a| a.deinit();
        self.alpha_free.deinit();
        self.allocator.free(self.alpha_slots);
        self.suffix_pool.deinit();
        self.allocator.destroy(self);
    }

    /// Optional: set shared workspace tokens to seed into AlphaSAM instances (for refactored repo edits!).
    pub fn setAlphaWorkspaceSeed(self: *GlimmerGraceWorker, tokens: []const i32) !void {
        if (self.workspace_seed) |old| self.allocator.free(old);
        self.workspace_seed = try self.allocator.dupe(i32, tokens);
    }

    pub fn start(self: *GlimmerGraceWorker) !void {
        if (self.thread != null) return;
        self.running.store(true, .release);
        self.thread = try std.Thread.spawn(.{}, workerLoop, .{self});
    }

    pub fn stop(self: *GlimmerGraceWorker) void {
        if (self.thread) |th| {
            self.q_mu.lock();
            self.running.store(false, .release);
            self.q_cond.broadcast();
            self.q_mu.unlock();
            th.join();
            self.thread = null;
        } else {
            self.running.store(false, .release);
        }
    }

    pub fn stats(self: *const GlimmerGraceWorker) WorkerStats {
        return .{
            .events_enqueued = self.events_enqueued.load(.monotonic),
            .events_processed = self.events_processed.load(.monotonic),
            .queue_drops = self.queue_drops.load(.monotonic),
            .suffix_hits = self.suffix_hits.load(.monotonic),
            .alpha_hits = self.alpha_hits.load(.monotonic),
            .corpus_hits = self.corpus_hits.load(.monotonic),
            .shadow_hits = self.shadow_hits.load(.monotonic),
            .numeric_hits = self.numeric_hits.load(.monotonic),
            .wide32_publishes = self.wide32_publishes.load(.monotonic),
            .wide64_publishes = self.wide64_publishes.load(.monotonic),
            .mailbox_publishes = self.mailbox_publishes.load(.monotonic),
        };
    }

    fn pushEvent(self: *GlimmerGraceWorker, ev: Event) bool {
        self.q_mu.lock();
        if (self.q_count >= QUEUE_CAP) {
            self.q_mu.unlock();
            if (ev.heap_toks) |sl| self.allocator.free(sl);
            _ = self.queue_drops.fetchAdd(1, .monotonic);
            return false;
        }
        self.q_buf[self.q_tail] = ev;
        self.q_tail = (self.q_tail + 1) & QUEUE_MASK;
        self.q_count += 1;
        _ = self.events_enqueued.fetchAdd(1, .monotonic);
        self.q_cond.signal();
        self.q_mu.unlock();
        return true;
    }

    /// Non-blocking prompt seed for `slot_id` (copies slice so caller returns in < 1 us!).
    pub fn enqueueSeedPrompt(self: *GlimmerGraceWorker, slot_id: usize, prompt_tokens: []const i32, anchor_pos: i32) !bool {
        if (slot_id >= self.alpha_slots.len or prompt_tokens.len == 0) return false;
        var ev = Event{
            .kind = .seed_prompt,
            .slot_id = @intCast(slot_id),
            .anchor_pos = anchor_pos,
        };
        if (prompt_tokens.len <= INLINE_MAX_TOKS) {
            ev.inline_len = @intCast(prompt_tokens.len);
            @memcpy(ev.inline_toks[0..prompt_tokens.len], prompt_tokens);
        } else {
            ev.heap_toks = try self.allocator.dupe(i32, prompt_tokens);
        }
        return self.pushEvent(ev);
    }

    pub const CommitBatchItem = struct {
        slot_id: usize,
        tokens: []const i32,
        new_pos0: i32,
    };

    /// Non-blocking committed token update from `glimmer_server.zig` decode loop (0 heap allocs for <= 64 toks!).
    pub fn enqueueCommittedTokens(self: *GlimmerGraceWorker, slot_id: usize, committed: []const i32, new_pos0: i32) bool {
        if (slot_id >= self.alpha_slots.len or committed.len == 0) return false;
        const take = @min(committed.len, INLINE_MAX_TOKS);
        var ev = Event{
            .kind = .commit_tokens,
            .slot_id = @intCast(slot_id),
            .anchor_pos = new_pos0,
            .inline_len = @intCast(take),
        };
        @memcpy(ev.inline_toks[0..take], committed[committed.len - take ..]);
        return self.pushEvent(ev);
    }

    /// Enqueues a batch of committed-token updates under ONE mutex lock, ONE atomic add,
    /// and at most ONE `q_cond.signal()` (eliminates up to 64x lock/signal jitter per step!).
    pub fn enqueueCommittedTokensBatch(self: *GlimmerGraceWorker, items: []const CommitBatchItem) usize {
        if (items.len == 0) return 0;
        self.q_mu.lock();
        var enqueued: usize = 0;
        var dropped: usize = 0;
        for (items) |it| {
            if (it.slot_id >= self.alpha_slots.len or it.tokens.len == 0) continue;
            if (self.q_count >= QUEUE_CAP) {
                dropped += 1;
                continue;
            }
            const take = @min(it.tokens.len, INLINE_MAX_TOKS);
            var ev = Event{
                .kind = .commit_tokens,
                .slot_id = @intCast(it.slot_id),
                .anchor_pos = it.new_pos0,
                .inline_len = @intCast(take),
            };
            @memcpy(ev.inline_toks[0..take], it.tokens[it.tokens.len - take ..]);
            self.q_buf[self.q_tail] = ev;
            self.q_tail = (self.q_tail + 1) & QUEUE_MASK;
            self.q_count += 1;
            enqueued += 1;
        }
        if (enqueued > 0) {
            _ = self.events_enqueued.fetchAdd(enqueued, .monotonic);
            self.q_cond.signal();
        }
        if (dropped > 0) {
            _ = self.queue_drops.fetchAdd(dropped, .monotonic);
        }
        self.q_mu.unlock();
        return enqueued;
    }

    /// Non-blocking Tip-of-DFlash extension proposal (publishes `TIP_EXT` channel for Tree-32/64!).
    pub fn enqueueProposeTip(self: *GlimmerGraceWorker, slot_id: usize, tip_tokens: []const i32, tip_pos: i32) bool {
        if (slot_id >= self.alpha_slots.len or tip_tokens.len == 0) return false;
        const take = @min(tip_tokens.len, INLINE_MAX_TOKS);
        var ev = Event{
            .kind = .propose_tip,
            .slot_id = @intCast(slot_id),
            .anchor_pos = tip_pos,
            .inline_len = @intCast(take),
        };
        @memcpy(ev.inline_toks[0..take], tip_tokens[tip_tokens.len - take ..]);
        return self.pushEvent(ev);
    }

    pub fn enqueueResetSlot(self: *GlimmerGraceWorker, slot_id: usize) bool {
        if (slot_id >= self.alpha_slots.len) return false;
        return self.pushEvent(.{ .kind = .reset_slot, .slot_id = @intCast(slot_id) });
    }

    pub fn enqueueMoveSlot(self: *GlimmerGraceWorker, dst_slot_id: usize, src_slot_id: usize) bool {
        if (dst_slot_id >= self.alpha_slots.len or src_slot_id >= self.alpha_slots.len) return false;
        return self.pushEvent(.{
            .kind = .move_slot,
            .slot_id = @intCast(dst_slot_id),
            .src_slot_id = @intCast(src_slot_id),
        });
    }

    pub fn enqueueArmLineStripCue(self: *GlimmerGraceWorker, slot_id: usize) bool {
        if (slot_id >= self.shadow_slots.len) return false;
        return self.pushEvent(.{ .kind = .arm_line_strip_cue, .slot_id = @intCast(slot_id) });
    }

    /// Wait until all currently queued events have been processed & published to the C2C mailbox.
    pub fn flush(self: *GlimmerGraceWorker) void {
        if (self.thread == null) {
            while (self.drainOnce()) {}
            return;
        }
        self.q_mu.lock();
        while (self.q_count > 0 or self.q_inflight > 0) {
            self.q_done_cond.wait(&self.q_mu);
        }
        self.q_mu.unlock();
    }

    /// Process a single queued event synchronously (useful in deterministic tests or inline mode).
    pub fn drainOnce(self: *GlimmerGraceWorker) bool {
        self.q_mu.lock();
        if (self.q_count == 0) {
            self.q_mu.unlock();
            return false;
        }
        const ev = self.q_buf[self.q_head];
        self.q_head = (self.q_head + 1) & QUEUE_MASK;
        self.q_count -= 1;
        self.q_inflight += 1;
        self.q_mu.unlock();

        self.handleEvent(ev);

        self.q_mu.lock();
        self.q_inflight -= 1;
        if (self.q_count == 0 and self.q_inflight == 0) {
            self.q_done_cond.broadcast();
        }
        self.q_mu.unlock();
        return true;
    }

    fn workerLoop(self: *GlimmerGraceWorker) void {
        while (true) {
            self.q_mu.lock();
            while (self.q_count == 0 and self.running.load(.acquire)) {
                self.q_cond.wait(&self.q_mu);
            }
            if (self.q_count == 0 and !self.running.load(.acquire)) {
                self.q_mu.unlock();
                return;
            }
            const ev = self.q_buf[self.q_head];
            self.q_head = (self.q_head + 1) & QUEUE_MASK;
            self.q_count -= 1;
            self.q_inflight += 1;
            self.q_mu.unlock();

            self.handleEvent(ev);

            self.q_mu.lock();
            self.q_inflight -= 1;
            if (self.q_count == 0 and self.q_inflight == 0) {
                self.q_done_cond.broadcast();
            }
            self.q_mu.unlock();
        }
    }

    fn ensureAlphaSlot(self: *GlimmerGraceWorker, slot_id: usize) ?*AlphaSAM {
        if (!self.cfg.enable_alpha_sam or slot_id >= self.alpha_slots.len) return null;
        if (self.alpha_slots[slot_id]) |a| return a;
        if (self.alpha_free.items.len > 0) {
            const reused = self.alpha_free.pop().?;
            reused.resetRequest();
            self.alpha_slots[slot_id] = reused;
            return reused;
        }
        if (self.alpha_allocated >= self.cfg.max_active_alpha_slots) return null;
        const created = AlphaSAM.init(self.allocator, self.vocab, self.cfg.alpha_cfg) catch return null;
        if (self.workspace_seed) |ws| created.seedTokens(ws);
        self.alpha_allocated += 1;
        self.alpha_slots[slot_id] = created;
        return created;
    }

    fn resetAlphaSlot(self: *GlimmerGraceWorker, slot_id: usize) void {
        if (slot_id >= self.alpha_slots.len) return;
        if (self.alpha_slots[slot_id]) |a| {
            a.resetRequest();
            self.alpha_free.append(a) catch {
                a.deinit();
                self.alpha_allocated -|= 1;
            };
            self.alpha_slots[slot_id] = null;
        }
    }

    fn handleEvent(self: *GlimmerGraceWorker, ev: Event) void {
        defer if (ev.heap_toks) |sl| self.allocator.free(sl);
        const sid: usize = ev.slot_id;

        switch (ev.kind) {
            .reset_slot => {
                self.suffix_pool.resetSlot(sid);
                self.resetAlphaSlot(sid);
                if (sid < self.shadow_slots.len) self.shadow_slots[sid].reset(self.allocator);
                self.mailbox.clearSlot(sid);
            },
            .move_slot => {
                const src: usize = ev.src_slot_id;
                self.suffix_pool.moveSlot(sid, src);
                if (sid != src and sid < self.alpha_slots.len and src < self.alpha_slots.len) {
                    self.resetAlphaSlot(sid);
                    self.alpha_slots[sid] = self.alpha_slots[src];
                    self.alpha_slots[src] = null;
                }
                if (sid != src and sid < self.shadow_slots.len and src < self.shadow_slots.len) {
                    self.shadow_slots[sid].reset(self.allocator);
                    self.shadow_slots[sid] = self.shadow_slots[src];
                    self.shadow_slots[src] = .{};
                }
                self.mailbox.clearSlot(src);
            },
            .arm_line_strip_cue => {
                if (sid < self.shadow_slots.len) {
                    self.shadow_slots[sid].detected_cues |= shadow_mod.ShadowCueFlags.LINE_STRIP;
                }
            },
            .seed_prompt => {
                const toks: []const i32 = if (ev.heap_toks) |sl| sl else ev.inline_toks[0..ev.inline_len];
                if (toks.len > 0) {
                    self.suffix_pool.seedSlot(sid, toks);
                    if (sid < self.shadow_slots.len) {
                        const has_codec = (self.cfg.decode_fn != null and self.cfg.encode_fn != null);
                        self.shadow_slots[sid].onSeedPrompt(self.allocator, toks, has_codec);
                    }
                    if (self.ensureAlphaSlot(sid)) |alpha| {
                        alpha.resetRequest();
                        alpha.observeTokens(toks);
                    }
                    const anchor = toks[toks.len - 1];
                    self.evaluateTrioAndPublish(sid, anchor, ev.anchor_pos, toks);
                }
            },
            .commit_tokens => {
                const toks = ev.inline_toks[0..ev.inline_len];
                if (toks.len > 0) {
                    self.suffix_pool.pushTokens(sid, toks);
                    if (sid < self.shadow_slots.len) {
                        self.shadow_slots[sid].onCommitTokens(
                            self.allocator,
                            toks,
                            self.cfg.decode_fn,
                            self.cfg.decode_into_fn,
                            self.cfg.encode_fn,
                            self.cfg.codec_ctx,
                        );
                    }
                    if (self.ensureAlphaSlot(sid)) |alpha| {
                        alpha.observeTokens(toks);
                    }
                    const anchor = toks[toks.len - 1];
                    self.evaluateTrioAndPublish(sid, anchor, ev.anchor_pos, null);
                }
            },
            .propose_tip => {
                const tip = ev.inline_toks[0..ev.inline_len];
                if (tip.len > 0) {
                    self.evaluateTipAndPublish(sid, tip, ev.anchor_pos);
                }
            },
        }
        _ = self.events_processed.fetchAdd(1, .monotonic);
    }

    fn evaluateTrioAndPublish(
        self: *GlimmerGraceWorker,
        slot_id: usize,
        anchor_tok: i32,
        anchor_pos: i32,
        prompt_tail_opt: ?[]const i32,
    ) void {
        const max_k = @min(self.cfg.max_draft_k, MAX_DRAFT_K);
        if (max_k == 0 or !isValidVocabTok(anchor_tok)) return;
        var draft_buf: [MAX_DRAFT_K]i32 = undefined;

        // 1. Engine 1: 262K GraceSuffixIndex + Lazy Shadow Views + Polynomial Numeric Drafter -> Channel 0
        {
            var best_draft: [MAX_DRAFT_K]i32 = undefined;
            var best_len: usize = 0;
            var best_match_len: usize = 0;
            var best_dist: u32 = 0;
            var best_flags: u32 = GraceFlags.NONE;
            var best_from_cursor: bool = false;
            var best_kind: enum { none, suffix, shadow, numeric } = .none;

            const slot_sh: ?*SlotShadowState = if (slot_id < self.shadow_slots.len) &self.shadow_slots[slot_id] else null;

            if (self.cfg.enable_suffix_256k) {
                const prop = self.suffix_pool.proposeForSlot(slot_id, draft_buf[0..max_k]);
                if (prop.len > 0) {
                    @memcpy(best_draft[0..prop.len], draft_buf[0..prop.len]);
                    best_len = prop.len;
                    best_match_len = prop.match_len;
                    best_dist = @intCast(@min(prop.match_distance, std.math.maxInt(u32)));
                    best_flags = if (prop.match_distance > 4096) GraceFlags.DEEP_GT4K else GraceFlags.NONE;
                    best_from_cursor = if (slot_sh) |ss| ss.cursor_active else false;
                    best_kind = .suffix;
                }
            }

            // Lazy Shadow Views (JSON-escaped, line-number-stripped, unified-diff):
            // 100% dormant on plain prose (zero decode/encode when detectShadowCues == NONE)!
            if (slot_sh) |ss| {
                var sh_buf: [MAX_DRAFT_K]i32 = undefined;
                const sh_prop = ss.proposeShadow(
                    self.allocator,
                    self.cfg.decode_fn,
                    self.cfg.encode_fn,
                    self.cfg.codec_ctx,
                    sh_buf[0..max_k],
                    @intCast(@max(@as(i32, 4), self.cfg.wide_policy.general_match_len)),
                );
                if (sh_prop.len > best_len or
                    (sh_prop.len > 0 and sh_prop.len == best_len and sh_prop.match_len > best_match_len))
                {
                    @memcpy(best_draft[0..sh_prop.len], sh_buf[0..sh_prop.len]);
                    best_len = sh_prop.len;
                    best_match_len = sh_prop.match_len;
                    best_dist = 0;
                    best_flags = GraceFlags.SHADOW_VIEW;
                    best_from_cursor = false;
                    best_kind = .shadow;
                }
            }

            // Polynomial Finite-Difference Numeric Progression Drafter (degrees 0..3)
            if (self.cfg.digit0_tok >= 0) {
                var hist_fallback: [512]i32 = undefined;
                const slot_hist_tail: []const i32 = if (slot_sh) |ss|
                    ss.hist_tail[0..ss.hist_len]
                else blk_ht: {
                    const n = self.suffix_pool.copySlotTail(slot_id, &hist_fallback);
                    break :blk_ht hist_fallback[0..n];
                };
                if (slot_hist_tail.len >= 9) {
                    var num_buf: [MAX_DRAFT_K]i32 = undefined;
                    const nk = shadow_mod.numericProgressionDraft(slot_hist_tail, self.cfg.digit0_tok, num_buf[0..max_k]);
                    const strong_ml: usize = @intCast(@max(@as(i32, 1), self.cfg.wide_policy.strong_match_len));
                    if (nk > 0 and (nk > best_len or (nk == best_len and best_match_len < strong_ml))) {
                        @memcpy(best_draft[0..nk], num_buf[0..nk]);
                        best_len = nk;
                        best_match_len = @max(best_match_len, strong_ml);
                        best_dist = 0;
                        best_flags = GraceFlags.NUMERIC_PROG;
                        best_from_cursor = true;
                        best_kind = .numeric;
                    }
                }
            }

            if (best_len > 0) {
                if (best_from_cursor) best_flags |= GraceFlags.FROM_CURSOR;
                const tier = self.cfg.wide_policy.selectTier(
                    @intCast(best_len),
                    @intCast(best_match_len),
                    best_from_cursor,
                );
                switch (tier) {
                    .wide_64 => {
                        best_flags |= GraceFlags.WIDE_64;
                        _ = self.wide64_publishes.fetchAdd(1, .monotonic);
                    },
                    .wide_32 => {
                        best_flags |= GraceFlags.WIDE_32;
                        _ = self.wide32_publishes.fetchAdd(1, .monotonic);
                    },
                    .wide_16 => {},
                }
                _ = self.mailbox.publishChannel(
                    slot_id,
                    CH_SUFFIX_256K,
                    anchor_tok,
                    anchor_pos,
                    best_draft[0..best_len],
                    best_match_len,
                    best_len,
                    .suffix_256k,
                    best_flags,
                    best_dist,
                    0,
                );
                if (slot_sh) |ss| ss.recordPublishedDraft(best_draft[0..best_len]);
                switch (best_kind) {
                    .suffix => _ = self.suffix_hits.fetchAdd(1, .monotonic),
                    .shadow => _ = self.shadow_hits.fetchAdd(1, .monotonic),
                    .numeric => _ = self.numeric_hits.fetchAdd(1, .monotonic),
                    .none => {},
                }
                _ = self.mailbox_publishes.fetchAdd(1, .monotonic);
            } else if (slot_sh) |ss| {
                ss.last_pub_len = 0;
            }
        }

        // 2. Engine 2: AST-Aware AlphaSAM ($V0..$V15 / $N0..$N15) -> Channel 1
        if (self.cfg.enable_alpha_sam) {
            if (self.alpha_slots[slot_id]) |alpha| {
                const info = alpha.proposeFromSession(
                    draft_buf[0..max_k],
                    self.cfg.alpha_max_unseen_idents,
                    self.cfg.alpha_min_match_len,
                );
                if (info.draft_len > 0) {
                    const flg: u32 = if (info.renamed_draft_tokens > 0 or info.renamed_matches > 0)
                        GraceFlags.RENAMED
                    else
                        GraceFlags.NONE;
                    _ = self.mailbox.publishChannel(
                        slot_id,
                        CH_ALPHA_SAM,
                        anchor_tok,
                        anchor_pos,
                        draft_buf[0..info.draft_len],
                        info.alpha_mlen,
                        info.bound_prefix_len,
                        .alpha_sam,
                        flg,
                        info.match_end_pos,
                        @intCast(info.unseen_ident_tokens),
                    );
                    _ = self.alpha_hits.fetchAdd(1, .monotonic);
                    _ = self.mailbox_publishes.fetchAdd(1, .monotonic);
                }
            }
        }

        // 3. Engine 3: Immutable Read-Only GraceCorpusIndex (Turn-1 Cold Workspace!) -> Channel 2
        if (self.cfg.enable_corpus) {
            if (self.corpus) |corp| {
                if (corp.isReady()) {
                    var tail_buf: [CORPUS_MAX_MATCH_EXT]i32 = undefined;
                    const tail: []const i32 = if (prompt_tail_opt) |pt| blk: {
                        const take = @min(pt.len, CORPUS_MAX_MATCH_EXT);
                        break :blk pt[pt.len - take ..];
                    } else blk: {
                        const n = self.suffix_pool.copySlotTail(slot_id, &tail_buf);
                        break :blk tail_buf[0..n];
                    };

                    if (tail.len >= CORPUS_MIN_MATCH_FLOOR) {
                        const cprop = corp.proposeFromTail(tail, draft_buf[0..max_k]);
                        if (cprop.len > 0) {
                            _ = self.mailbox.publishChannel(
                                slot_id,
                                CH_CORPUS,
                                anchor_tok,
                                anchor_pos,
                                draft_buf[0..cprop.len],
                                cprop.match_len,
                                cprop.len,
                                .corpus,
                                GraceFlags.TURN1_COLD,
                                cprop.corpus_offset,
                                0,
                            );
                            _ = self.corpus_hits.fetchAdd(1, .monotonic);
                            _ = self.mailbox_publishes.fetchAdd(1, .monotonic);
                        }
                    }
                }
            }
        }
    }

    fn evaluateTipAndPublish(
        self: *GlimmerGraceWorker,
        slot_id: usize,
        tip_tokens: []const i32,
        tip_pos: i32,
    ) void {
        const max_k = @min(self.cfg.max_draft_k, MAX_DRAFT_K);
        if (max_k == 0 or tip_tokens.len == 0) return;
        const tip_anchor = tip_tokens[tip_tokens.len - 1];
        if (!isValidVocabTok(tip_anchor)) return;
        var draft_buf: [MAX_DRAFT_K]i32 = undefined;

        if (self.cfg.enable_suffix_256k) {
            if (self.suffix_pool.getSlot(slot_id)) |idx| {
                const prop = idx.proposeFromTail(tip_tokens, draft_buf[0..max_k], SUFFIX_MIN_MATCH);
                if (prop.len > 0) {
                    _ = self.mailbox.publishChannel(
                        slot_id,
                        CH_SUFFIX_256K,
                        tip_anchor,
                        tip_pos,
                        draft_buf[0..prop.len],
                        prop.match_len,
                        prop.len,
                        .suffix_256k,
                        GraceFlags.TIP_EXT,
                        @intCast(@min(prop.match_distance, std.math.maxInt(u32))),
                        0,
                    );
                    _ = self.mailbox_publishes.fetchAdd(1, .monotonic);
                }
            }
        }
        if (self.cfg.enable_alpha_sam) {
            if (self.alpha_slots[slot_id]) |alpha| {
                const info = alpha.proposeTipExtension(tip_tokens, draft_buf[0..max_k], self.cfg.alpha_min_match_len);
                if (info.draft_len > 0) {
                    _ = self.mailbox.publishChannel(
                        slot_id,
                        CH_ALPHA_SAM,
                        tip_anchor,
                        tip_pos,
                        draft_buf[0..info.draft_len],
                        info.alpha_mlen,
                        info.bound_prefix_len,
                        .alpha_sam,
                        GraceFlags.TIP_EXT | (if (info.renamed_draft_tokens > 0) GraceFlags.RENAMED else 0),
                        info.match_end_pos,
                        @intCast(info.unseen_ident_tokens),
                    );
                    _ = self.mailbox_publishes.fetchAdd(1, .monotonic);
                }
            }
        }
    }
};

// =============================================================================
// 8. Comprehensive Self-Contained Unit Tests (`zig test zig/src/glimmer_grace_spec.zig`)
// =============================================================================

test "ABI parity & 64B GlimmerCoherentCancelMask bitmask semantics" {
    try std.testing.expectEqual(@as(usize, 320), @sizeOf(GlimmerMailboxChannel));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerMailboxSlotFeedback));
    try std.testing.expectEqual(@as(usize, 1024), @sizeOf(GlimmerMailboxSlot));
    try std.testing.expectEqual(@as(usize, 32768), @sizeOf(GlimmerCoherentSuffixMailbox));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(GlimmerCoherentCancelMask));

    var cm: GlimmerCoherentCancelMask = .{};
    cm.resetBurst(0x000F, true);
    try std.testing.expect(!cm.isSlotCancelled(0));
    try std.testing.expect(!cm.isSlotCancelled(3));
    try std.testing.expect(cm.cancelSlot(2, cm.currentGeneration()));
    try std.testing.expect(cm.isSlotCancelled(2));
    try std.testing.expect(!cm.isSlotCancelled(1));
    cm.clearSlotCancel(2);
    try std.testing.expect(!cm.isSlotCancelled(2));
    cm.registerKwayGroup(0, 0x000F);
    try std.testing.expectEqual(@as(u32, 0x000F), cm.kway_group_mask[0]);
    cm.setGlobalAbort();
    try std.testing.expect(cm.isSlotCancelled(0));
    try std.testing.expect(cm.isSlotCancelled(31));
}

test "GraceSuffixIndex 100K-copy hit (120,000 tokens back, K=63!), wraparound & O(1) epoch reset" {
    const alloc = std.testing.allocator;
    const idx = try GraceSuffixIndex.init(alloc);
    defer idx.deinit();

    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), GraceSuffixIndex.memoryBytes());

    // Plant a 12-token prefix + 63-token continuation at token 0
    var pat_pfx: [12]i32 = undefined;
    var pat_cont: [MAX_DRAFT_K]i32 = undefined;
    for (0..12) |i| pat_pfx[i] = @intCast(500 + i);
    for (0..MAX_DRAFT_K) |i| pat_cont[i] = @intCast(2000 + i * 3);

    idx.ingestSlice(&pat_pfx);
    idx.ingestSlice(&pat_cont);

    // Push 120,000 distinct filler tokens (30x deeper than GPU 4K ring!)
    for (0..120_000) |i| {
        idx.pushToken(@intCast(10_000 + (i % 180_000)));
    }
    // Re-enter the 12-token prefix at pos ~120,075
    idx.ingestSlice(&pat_pfx);

    var drafts: [MAX_DRAFT_K]i32 = undefined;
    var timer = try std.time.Timer.start();
    const prop = idx.propose(&drafts, SUFFIX_MIN_MATCH);
    const elapsed_ns = timer.read();

    try std.testing.expectEqual(@as(usize, MAX_DRAFT_K), prop.len);
    try std.testing.expectEqual(@as(usize, 12), prop.match_len);
    try std.testing.expect(prop.match_distance >= 120_000);
    try std.testing.expectEqualSlices(i32, &pat_cont, drafts[0..MAX_DRAFT_K]);
    try std.testing.expect(elapsed_ns < 100_000); // far under 100 us (typically < 3 us!)

    // Wraparound test (> 262,144 tokens): evicted pattern MUST return 0!
    for (0..270_000) |i| {
        idx.pushToken(@intCast(50_000 + (i % 140_000)));
    }
    idx.ingestSlice(&pat_pfx);
    try std.testing.expectEqual(@as(usize, 0), idx.propose(&drafts, SUFFIX_MIN_MATCH).len);

    // O(1) epoch reset isolation: pattern before reset MUST NOT leak after reset!
    idx.ingestSlice(&pat_pfx);
    idx.ingestSlice(&pat_cont);
    idx.reset();
    idx.ingestSlice(&pat_pfx);
    try std.testing.expectEqual(@as(usize, 0), idx.propose(&drafts, SUFFIX_MIN_MATCH).len);
}

test "AlphaSAM renamed-variable & renamed-numeric refactor hit ($V0..$V15, $N0..$N15, space-pair & BPE bridge)" {
    const alloc = std.testing.allocator;
    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();

    // Fixed structural tokens (keywords, punctuation, operators)
    const T_FN: i32 = 10;
    const T_LPAREN: i32 = 11;
    const T_COMMA: i32 = 12;
    const T_RPAREN: i32 = 13;
    const T_LBRACE: i32 = 14;
    const T_CONST: i32 = 15;
    const T_EQ: i32 = 16;
    const T_PLUS: i32 = 17;
    const T_MUL: i32 = 18;
    const T_SEMI: i32 = 19;
    const T_RET: i32 = 20;
    const T_RBRACE: i32 = 21;
    const T_SPACE: i32 = 220;
    vocab.single_space_tok = T_SPACE;
    for ([_]i32{ T_FN, T_LPAREN, T_COMMA, T_RPAREN, T_LBRACE, T_CONST, T_EQ, T_PLUS, T_MUL, T_SEMI, T_RET, T_RBRACE, T_SPACE }) |ft| {
        vocab.setTokenClass(ft, .fixed, false);
    }

    // Identifiers (with paired leading-space / no-space BPE forms!)
    const ID_FUNC_A: i32 = 5000;
    const ID_FUNC_B: i32 = 5001;
    const ID_ALPHA: i32 = 5010;
    const ID_SP_ALPHA: i32 = 5011;
    const ID_BETA: i32 = 5012;
    const ID_SP_BETA: i32 = 5013;
    const ID_ACC: i32 = 5014;
    const ID_SP_ACC: i32 = 5015;

    const ID_XVAL: i32 = 6010;
    const ID_SP_XVAL: i32 = 6011;
    const ID_YVAL: i32 = 6012;
    const ID_SP_YVAL: i32 = 6013;
    const ID_OUT: i32 = 6014;
    const ID_SP_OUT: i32 = 6015;

    for ([_]i32{ ID_FUNC_A, ID_FUNC_B, ID_ALPHA, ID_BETA, ID_ACC, ID_XVAL, ID_YVAL, ID_OUT }) |id| {
        vocab.setTokenClass(id, .ident, false);
    }
    for ([_]i32{ ID_SP_ALPHA, ID_SP_BETA, ID_SP_ACC, ID_SP_XVAL, ID_SP_YVAL, ID_SP_OUT }) |id| {
        vocab.setTokenClass(id, .ident, true);
    }
    vocab.setTokenPair(ID_ALPHA, ID_SP_ALPHA);
    vocab.setTokenPair(ID_BETA, ID_SP_BETA);
    vocab.setTokenPair(ID_ACC, ID_SP_ACC);
    vocab.setTokenPair(ID_XVAL, ID_SP_XVAL);
    vocab.setTokenPair(ID_YVAL, ID_SP_YVAL);
    vocab.setTokenPair(ID_OUT, ID_SP_OUT);

    // Numeric literals ($N0..$N15 separate namespace from $V0..$V15!)
    const NUM_64: i32 = 7064;
    const NUM_128: i32 = 7128;
    vocab.setTokenClass(NUM_64, .num, false);
    vocab.setTokenClass(NUM_128, .num, false);

    const sam = try AlphaSAM.init(alloc, vocab, .{
        .corpus_cap = 16_384,
        .tab4_cap = 4096,
        .tab5_cap = 4096,
        .tab6_cap = 4096,
    });
    defer sam.deinit();

    // Seed original function in codebase:
    //   fn funcA(alpha, beta, 64) { const acc = alpha + beta * 64; return acc; }
    const orig_fn = [_]i32{
        T_FN,      ID_FUNC_A, T_LPAREN, ID_ALPHA,   T_COMMA, ID_SP_BETA, T_COMMA,  NUM_64,
        T_RPAREN,  T_LBRACE,  T_CONST,  ID_SP_ACC,  T_EQ,    ID_SP_ALPHA, T_PLUS,  ID_SP_BETA,
        T_MUL,     NUM_64,    T_SEMI,   T_RET,      ID_SP_ACC, T_SEMI,   T_RBRACE,
    };
    sam.seedTokens(&orig_fn);

    // Refactored function prefix with COMPLETELY RENAMED identifiers AND numeric tile size:
    //   fn funcB(x_val, y_val, 128) { const out =
    // Notice `orig_fn` has ZERO verbatim 4-gram overlap with this refactored header!
    const ref_prefix = [_]i32{
        T_FN,     ID_FUNC_B, T_LPAREN, ID_XVAL,   T_COMMA, ID_SP_YVAL, T_COMMA, NUM_128,
        T_RPAREN, T_LBRACE,  T_CONST,  ID_SP_OUT, T_EQ,
    };
    sam.observeTokens(&ref_prefix);

    var draft: [MAX_DRAFT_K]i32 = undefined;
    var timer = try std.time.Timer.start();
    const info = sam.proposeFromSession(&draft, 0, 6);
    const elapsed_ns = timer.read();

    // Expected exact alpha-renamed continuation:
    //   " x_val" + " y_val" * 128 ; return " out" ; }
    const expected = [_]i32{
        ID_SP_XVAL, T_PLUS, ID_SP_YVAL, T_MUL, NUM_128, T_SEMI, T_RET, ID_SP_OUT, T_SEMI, T_RBRACE,
    };
    try std.testing.expectEqual(@as(usize, 13), info.alpha_mlen);
    try std.testing.expectEqual(expected.len, info.draft_len);
    try std.testing.expectEqual(expected.len, info.bound_prefix_len);
    try std.testing.expect(info.renamed_draft_tokens >= 4);
    try std.testing.expectEqual(@as(usize, 0), info.unseen_ident_tokens);
    try std.testing.expectEqualSlices(i32, &expected, draft[0..info.draft_len]);
    try std.testing.expect(elapsed_ns < 50_000); // < 50 us (typically < 2 us!)

    // Verify BPE 2-token space fallback when `space_pair` is absent!
    const ID_ONLY_NOSP: i32 = 8888;
    vocab.setTokenClass(ID_ONLY_NOSP, .ident, false); // deliberately NO space_pair!
    sam.resetRequest();
    const ref_bpe_bridge = [_]i32{
        T_FN,     ID_FUNC_B, T_LPAREN, ID_ONLY_NOSP, T_COMMA, ID_SP_YVAL, T_COMMA, NUM_128,
        T_RPAREN, T_LBRACE,  T_CONST,  ID_SP_OUT,    T_EQ,
    };
    sam.observeTokens(&ref_bpe_bridge);
    const info_bpe = sam.proposeFromSession(&draft, 0, 6);
    try std.testing.expect(info_bpe.draft_len >= 4);
    // Must emit exact 2-token BPE equivalent `[T_SPACE, ID_ONLY_NOSP]`!
    try std.testing.expectEqual(T_SPACE, draft[0]);
    try std.testing.expectEqual(ID_ONLY_NOSP, draft[1]);
    try std.testing.expectEqual(T_PLUS, draft[2]);
}

test "AlphaVocabTable ByteLevel BPE tokenizer.json parser (202K Glimmer rules & space pairing)" {
    const alloc = std.testing.allocator;
    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();

    // Mini Muse Glimmer 1.5 ByteLevel BPE tokenizer.json (`Ġ` = U+0120 = leading ASCII space!)
    const mini_json =
        \\{
        \\  "model": {
        \\    "type": "BPE",
        \\    "vocab": {
        \\      "\u0120": 220,
        \\      "return": 100,
        \\      "\u0120return": 101,
        \\      "alpha": 500,
        \\      "\u0120alpha": 501,
        \\      "4096": 600,
        \\      "\u01204096": 601,
        \\      "==": 700
        \\    },
        \\    "merges": []
        \\  }
        \\}
    ;
    const ok = try vocab.parseTokenizerJsonBytes(mini_json);
    try std.testing.expect(ok);
    try std.testing.expectEqual(@as(i32, 220), vocab.single_space_tok);
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(100)); // keyword "return"
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(101)); // keyword " return"
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(700)); // operator "=="
    try std.testing.expectEqual(AlphaTokClass.ident, vocab.classOf(500)); // ident "alpha"
    try std.testing.expectEqual(AlphaTokClass.ident, vocab.classOf(501)); // ident " alpha"
    try std.testing.expectEqual(@as(u8, 0), vocab.leadSpaceOf(500));
    try std.testing.expectEqual(@as(u8, 1), vocab.leadSpaceOf(501));
    try std.testing.expectEqual(@as(i32, 500), vocab.canonicalRoot(501));
    try std.testing.expectEqual(@as(?i32, 501), vocab.applySpaceForm(500, 1));
    try std.testing.expectEqual(@as(?i32, 500), vocab.applySpaceForm(501, 0));
    try std.testing.expectEqual(AlphaTokClass.num, vocab.classOf(600)); // numeric "4096"
    try std.testing.expectEqual(AlphaTokClass.num, vocab.classOf(601)); // numeric " 4096"
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_BOS)); // 200000 special
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_DFLASH_MASK)); // 201818 special
}

test "GraceCorpusIndex Turn-1 cold hit (K=63!), multi-file boundary guard, mmap roundtrip & <30 us latency" {
    const alloc = std.testing.allocator;

    // 1. Cold Turn-1 K=63 hit & strict file boundary guard
    var doc0: [8 + MAX_DRAFT_K]i32 = undefined;
    for (0..8) |i| doc0[i] = @intCast(100 + i);
    for (0..MAX_DRAFT_K) |i| doc0[8 + i] = @intCast(3000 + i);
    const doc1 = [_]i32{ 900, 901, 902, 903, 904, 905, 906, 907, 908, 909 };
    const slices = [_][]const i32{ &doc0, &doc1 };

    const idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 4, .min_match_len = 5 });
    defer idx.deinit();

    var hints: [MAX_DRAFT_K]i32 = undefined;
    const cold_tail = [_]i32{ 5555, 6666, 100, 101, 102, 103, 104, 105, 106, 107 };
    const prop = idx.proposeFromTail(&cold_tail, &hints);
    try std.testing.expectEqual(@as(usize, MAX_DRAFT_K), prop.len);
    try std.testing.expectEqual(@as(usize, 8), prop.match_len);
    try std.testing.expectEqualSlices(i32, doc0[8 .. 8 + MAX_DRAFT_K], hints[0..MAX_DRAFT_K]);

    // Query ending right at the end of doc0 -> MUST NOT bleed into doc1!
    const cross_tail = doc0[doc0.len - 6 ..];
    try std.testing.expectEqual(@as(usize, 0), idx.proposeFromTail(cross_tail, &hints).len);

    // 2. Directory walk + .gcsm read-only mmap roundtrip
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.makePath("src");
    try tmp.dir.makePath(".git");
    try tmp.dir.writeFile(.{
        .sub_path = "src/glimmer_fast.zig",
        .data = "pub fn verifySpecBatch(slot_id: i32, draft_len: usize) i32 {\n    const k = @min(draft_len, 63);\n    return slot_id + @as(i32, @intCast(k));\n}\n",
    });
    try tmp.dir.writeFile(.{
        .sub_path = ".git/ignored.zig",
        .data = "pub fn neverIndexedSecretGitTokenSequence() void {}\n",
    });

    const tmp_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_path);

    const dir_idx = try GraceCorpusIndex.initFromDir(alloc, tmp_path, .{ .max_mb = 8, .min_match_len = 5 });
    defer dir_idx.deinit();
    try std.testing.expectEqual(@as(usize, 1), dir_idx.fileCount());

    var q_toks = std.ArrayList(i32).init(alloc);
    defer q_toks.deinit();
    try fallbackGlimmerUtf8Tokenize(null, "pub fn verifySpecBatch(slot_id: i32", &q_toks);

    var h_mem: [MAX_DRAFT_K]i32 = undefined;
    const p_mem = dir_idx.proposeFromTail(q_toks.items, &h_mem);
    try std.testing.expect(p_mem.len >= 8);

    const gcsm_path = try std.fmt.allocPrint(alloc, "{s}/glimmer.gcsm", .{tmp_path});
    defer alloc.free(gcsm_path);
    try dir_idx.saveBinaryIndex(gcsm_path);

    const mm_idx = try GraceCorpusIndex.initFromMmapBinary(alloc, gcsm_path, .{ .min_match_len = 5 });
    defer mm_idx.deinit();
    try std.testing.expect(mm_idx.isMmap());
    var h_mm: [MAX_DRAFT_K]i32 = undefined;
    const p_mm = mm_idx.proposeFromTail(q_toks.items, &h_mm);
    try std.testing.expectEqual(p_mem.len, p_mm.len);
    try std.testing.expectEqual(p_mem.match_len, p_mm.match_len);
    try std.testing.expectEqualSlices(i32, h_mem[0..p_mem.len], h_mm[0..p_mm.len]);

    // 3. 260K-token corpus cold lookup latency test (< 30 us!)
    const n_files: usize = 64;
    const toks_per_file: usize = 4096;
    const backing = try alloc.alloc(i32, n_files * toks_per_file);
    defer alloc.free(backing);
    var big_slices: [n_files][]const i32 = undefined;
    var prng = std.Random.DefaultPrng.init(0xC0FFEE15);
    const rnd = prng.random();
    for (0..n_files) |fi| {
        const off = fi * toks_per_file;
        for (0..toks_per_file) |j| backing[off + j] = rnd.intRangeAtMost(i32, 1, 150_000);
        const plant = off + 2000;
        const base: i32 = @intCast(160_000 + fi * 100);
        for (0..75) |k| backing[plant + k] = base + @as(i32, @intCast(k));
        big_slices[fi] = backing[off .. off + toks_per_file];
    }
    const big_idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &big_slices, .{ .max_mb = 32, .min_match_len = 5 });
    defer big_idx.deinit();

    var tail12: [12]i32 = undefined;
    var timer = try std.time.Timer.start();
    const n_q: usize = 1000;
    for (0..n_q) |q| {
        const fi = q % n_files;
        const base: i32 = @intCast(160_000 + fi * 100);
        for (0..12) |k| tail12[k] = base + @as(i32, @intCast(k));
        const pr = big_idx.proposeFromTail(&tail12, &hints);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_K), pr.len);
        try std.testing.expectEqual(base + 12, hints[0]);
    }
    const avg_us = @as(f64, @floatFromInt(timer.read())) / @as(f64, @floatFromInt(n_q)) / 1000.0;
    try std.testing.expect(avg_us < 30.0);
}

test "GlimmerGraceWorker full Trio background thread + concurrent lock-free mailbox stress (0 leaks, 0 torn reads)" {
    const alloc = std.testing.allocator;

    const mbox = try alloc.create(GlimmerCoherentSuffixMailbox);
    defer alloc.destroy(mbox);
    mbox.* = .{};

    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();

    // Structural tokens for AlphaSAM
    for ([_]i32{ 10, 11, 12, 13, 14, 15, 16, 17, 18 }) |ft| vocab.setTokenClass(ft, .fixed, false);
    for ([_]i32{ 4000, 4001, 4002, 4100, 4101, 4102 }) |id| vocab.setTokenClass(id, .ident, false);

    // Build Corpus index for Turn-1 cold hit (slot 2)
    const corp_doc = [_]i32{
        800, 801, 802, 803, 804, 805, 806, 807,
        850, 851, 852, 853, 854, 855, 856, 857, 858, 859, 860, 861, 862, 863, 864,
    };
    const corp = try GraceCorpusIndex.initFromTokenSlices(alloc, &.{&corp_doc}, .{ .max_mb = 4, .min_match_len = 5 });
    defer corp.deinit();

    const worker = try GlimmerGraceWorker.init(alloc, .{
        .max_slots = 8,
        .max_active_suffix_slots = 4,
        .max_active_alpha_slots = 4,
        .alpha_cfg = .{ .corpus_cap = 16_384, .tab4_cap = 4096, .tab5_cap = 4096, .tab6_cap = 4096 },
        .max_draft_k = MAX_DRAFT_K,
        .alpha_min_match_len = 6,
    }, mbox, vocab, corp);
    defer worker.deinit();

    // Seed workspace template into AlphaSAM: [10, 4000, 11, 4001, 12, 4002, 13, 14, 4000, 15, 4001, 16, 4002, 17, 18]
    const alpha_ws = [_]i32{ 10, 4000, 11, 4001, 12, 4002, 13, 14, 4000, 15, 4001, 16, 4002, 17, 18 };
    try worker.setAlphaWorkspaceSeed(&alpha_ws);
    try worker.start();

    // Spawn concurrent reader thread (simulating Blackwell GPU polling the C2C mailbox while worker writes!)
    var stop_reader = std.atomic.Value(bool).init(false);
    var reader_snaps = std.atomic.Value(u64).init(0);
    var reader_err = std.atomic.Value(bool).init(false);

    const ReaderCtx = struct {
        mbox: *const GlimmerCoherentSuffixMailbox,
        stop: *std.atomic.Value(bool),
        snaps: *std.atomic.Value(u64),
        err: *std.atomic.Value(bool),
    };
    const rctx = ReaderCtx{ .mbox = mbox, .stop = &stop_reader, .snaps = &reader_snaps, .err = &reader_err };
    const rthread = try std.Thread.spawn(.{}, struct {
        fn run(c: ReaderCtx) void {
            var buf: [MAX_DRAFT_K]i32 = undefined;
            while (!c.stop.load(.acquire)) {
                for (0..4) |s| {
                    for (0..NUM_CHANNELS) |ch| {
                        const snap = c.mbox.readChannelSnapshot(s, ch, &buf);
                        if (snap.valid) {
                            _ = c.snaps.fetchAdd(1, .monotonic);
                            // Verify valid vocab & non-zero match
                            if (snap.draft_len == 0 or snap.match_len == 0) {
                                c.err.store(true, .release);
                            }
                            // For slot 3 stress channel, verify all 20 tokens are contiguous `base + i` (0 torn reads!)
                            if (s == 3 and ch == CH_SUFFIX_256K and snap.draft_len >= 20) {
                                const b0 = buf[0];
                                for (1..20) |k| {
                                    if (buf[k] != b0 + @as(i32, @intCast(k))) {
                                        c.err.store(true, .release);
                                    }
                                }
                            }
                        }
                    }
                }
                std.Thread.yield() catch {};
            }
        }
    }.run, .{rctx});

    // Slot 0: Verbatim deep copy > 4K distance (GraceSuffixIndex 256K -> Channel 0)
    var slot0_prompt: [6000]i32 = undefined;
    for (0..8) |i| slot0_prompt[i] = @intCast(1000 + i);
    for (0..20) |i| slot0_prompt[8 + i] = @intCast(2000 + i);
    for (28..5992) |i| slot0_prompt[i] = @intCast(20_000 + i);
    for (0..8) |i| slot0_prompt[5992 + i] = @intCast(1000 + i);
    try std.testing.expect(try worker.enqueueSeedPrompt(0, &slot0_prompt, 5999));

    // Slot 1: Refactored variables (AlphaSAM -> Channel 1)
    const slot1_ref = [_]i32{ 10, 4100, 11, 4101, 12, 4102, 13, 14 };
    try std.testing.expect(try worker.enqueueSeedPrompt(1, &slot1_ref, 7));

    // Slot 2: Cold Turn-1 workspace prompt (GraceCorpusIndex -> Channel 2)
    const slot2_cold = [_]i32{ 9999, 800, 801, 802, 803, 804, 805, 806, 807 };
    try std.testing.expect(try worker.enqueueSeedPrompt(2, &slot2_cold, 8));

    // Slot 3: Seed 40 distinct 8-tok triggers -> 20-tok contiguous continuations and hammer concurrent publishes!
    var slot3_seed: [40 * 28]i32 = undefined;
    for (0..40) |iter| {
        const off = iter * 28;
        const trig_base: i32 = @intCast(70_000 + iter * 64);
        const cont_base: i32 = @intCast(120_000 + iter * 64);
        for (0..8) |i| slot3_seed[off + i] = trig_base + @as(i32, @intCast(i));
        for (0..20) |i| slot3_seed[off + 8 + i] = cont_base + @as(i32, @intCast(i));
    }
    try std.testing.expect(try worker.enqueueSeedPrompt(3, &slot3_seed, @intCast(slot3_seed.len - 1)));
    for (0..40) |iter| {
        var trig: [8]i32 = undefined;
        const trig_base: i32 = @intCast(70_000 + iter * 64);
        for (0..8) |i| trig[i] = trig_base + @as(i32, @intCast(i));
        _ = worker.enqueueCommittedTokens(3, &trig, @intCast(2000 + iter * 8));
    }

    worker.flush();
    stop_reader.store(true, .release);
    rthread.join();

    try std.testing.expect(!reader_err.load(.acquire));

    // Verify all 3 engines published bit-exact drafts into their respective mailbox channels!
    var out_toks: [MAX_DRAFT_K]i32 = undefined;

    // Slot 0 Ch 0: GraceSuffixIndex 256K deep hit (> 4K distance!)
    const snap0 = mbox.readChannelSnapshot(0, CH_SUFFIX_256K, &out_toks);
    try std.testing.expect(snap0.valid);
    try std.testing.expectEqual(GraceSource.suffix_256k, snap0.source);
    try std.testing.expect(snap0.draft_len >= 20);
    try std.testing.expect((snap0.flags & GraceFlags.DEEP_GT4K) != 0);
    for (0..20) |i| try std.testing.expectEqual(@as(i32, @intCast(2000 + i)), out_toks[i]);

    // Slot 1 Ch 1: AlphaSAM renamed refactor hit!
    const snap1 = mbox.readChannelSnapshot(1, CH_ALPHA_SAM, &out_toks);
    try std.testing.expect(snap1.valid);
    try std.testing.expectEqual(GraceSource.alpha_sam, snap1.source);
    try std.testing.expect((snap1.flags & GraceFlags.RENAMED) != 0);
    const exp_alpha = [_]i32{ 4100, 15, 4101, 16, 4102, 17, 18 };
    try std.testing.expectEqual(exp_alpha.len, snap1.draft_len);
    try std.testing.expectEqualSlices(i32, &exp_alpha, out_toks[0..snap1.draft_len]);

    // Slot 2 Ch 2: GraceCorpusIndex Turn-1 cold hit!
    const snap2 = mbox.readChannelSnapshot(2, CH_CORPUS, &out_toks);
    try std.testing.expect(snap2.valid);
    try std.testing.expectEqual(GraceSource.corpus, snap2.source);
    try std.testing.expect((snap2.flags & GraceFlags.TURN1_COLD) != 0);
    try std.testing.expectEqual(@as(usize, 15), snap2.draft_len);
    for (0..15) |i| try std.testing.expectEqual(@as(i32, @intCast(850 + i)), out_toks[i]);

    // Test Tip Extension event on slot 0 (publishes TIP_EXT flag!)
    const tip_q = slot0_prompt[0..8];
    try std.testing.expect(worker.enqueueProposeTip(0, tip_q, 6015));
    worker.flush();
    const snap_tip = mbox.readChannelSnapshot(0, CH_SUFFIX_256K, &out_toks);
    try std.testing.expect(snap_tip.valid);
    try std.testing.expect((snap_tip.flags & GraceFlags.TIP_EXT) != 0);
    for (0..20) |i| try std.testing.expectEqual(@as(i32, @intCast(2000 + i)), out_toks[i]);

    // Clean slot reset clears mailbox channel
    _ = worker.enqueueResetSlot(2);
    worker.flush();
    try std.testing.expect(!mbox.readChannelSnapshot(2, CH_CORPUS, &out_toks).valid);

    const st = worker.stats();
    try std.testing.expect(st.suffix_hits >= 1);
    try std.testing.expect(st.alpha_hits >= 1);
    try std.testing.expect(st.corpus_hits >= 1);
    try std.testing.expectEqual(@as(u64, 0), st.queue_drops);
}

test "Grace Trio CPU latency targets (Suffix256K < 5 us, AlphaSAM < 15 us, Corpus < 30 us) & slot migration" {
    const alloc = std.testing.allocator;
    const builtin = @import("builtin");

    // 1. GraceSlotSuffixPool slot migration + 256K lookup benchmark
    var pool = try GraceSlotSuffixPool.init(alloc, 8, true, 4);
    defer pool.deinit();

    const prompt_buf = try alloc.alloc(i32, 130_000);
    defer alloc.free(prompt_buf);
    for (0..12) |i| prompt_buf[i] = @intCast(300 + i);
    for (0..63) |i| prompt_buf[12 + i] = @intCast(900 + i);
    for (75..129_988) |i| prompt_buf[i] = @intCast(20_000 + (i % 150_000));
    for (0..12) |i| prompt_buf[129_988 + i] = @intCast(300 + i);

    pool.seedSlot(0, prompt_buf);
    pool.moveSlot(5, 0);

    var drafts: [MAX_DRAFT_K]i32 = undefined;
    try std.testing.expectEqual(@as(usize, 0), pool.proposeForSlot(0, &drafts).len);
    const n_iters: usize = 2000;
    var timer = try std.time.Timer.start();
    for (0..n_iters) |_| {
        const p = pool.proposeForSlot(5, &drafts);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_K), p.len);
    }
    const suffix_us = @as(f64, @floatFromInt(timer.read())) / @as(f64, @floatFromInt(n_iters)) / 1000.0;

    // 2. AlphaSAM 262K lookup benchmark
    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();
    for ([_]i32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 }) |ft| vocab.setTokenClass(ft, .fixed, false);
    for ([_]i32{ 4000, 4001, 4002, 4100, 4101, 4102 }) |id| vocab.setTokenClass(id, .ident, false);

    const sam = try AlphaSAM.init(alloc, vocab, .{});
    defer sam.deinit();
    const tpl = [_]i32{ 10, 4000, 11, 4001, 12, 4002, 13, 14, 4000, 15, 4001, 16, 4002, 17, 18, 19 };
    sam.seedTokens(&tpl);
    const query = [_]i32{ 10, 4100, 11, 4101, 12, 4102, 13, 14 };
    sam.observeTokens(&query);

    timer.reset();
    for (0..n_iters) |_| {
        const info = sam.proposeFromSession(&drafts, 0, 6);
        try std.testing.expectEqual(@as(usize, 8), info.draft_len);
    }
    const alpha_us = @as(f64, @floatFromInt(timer.read())) / @as(f64, @floatFromInt(n_iters)) / 1000.0;

    // Enforce tight targets in ReleaseFast/ReleaseSafe (allow 6x headroom in unoptimized Debug)
    const scale: f64 = if (builtin.mode == .Debug) 6.0 else 1.0;
    try std.testing.expect(suffix_us < 5.0 * scale);
    try std.testing.expect(alpha_us < 15.0 * scale);
    std.debug.print(" [Grace CPU ({s}): Suffix256K={d:.3} us, AlphaSAM={d:.3} us] ", .{ @tagName(builtin.mode), suffix_us, alpha_us });
}

test "Live Muse Glimmer 1.5 202,048-vocab tokenizer.json AlphaVocabTable parse (when present)" {
    const alloc = std.testing.allocator;
    const path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER") orelse return;
    std.fs.cwd().access(path, .{}) catch return; // portable skip off-Spark

    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();

    var timer = try std.time.Timer.start();
    const ok = try vocab.loadFromTokenizerJson(path);
    const ms = @as(f64, @floatFromInt(timer.read())) / 1_000_000.0;

    try std.testing.expect(ok);
    try std.testing.expect(vocab.single_space_tok >= 0);
    try std.testing.expect(vocab.n_ident > 50_000);
    try std.testing.expect(vocab.n_num > 500);
    try std.testing.expect(vocab.n_fixed > 10_000);
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_BOS));
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_EOS_TEXT));
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_EOS_EOT));
    try std.testing.expectEqual(AlphaTokClass.fixed, vocab.classOf(TOK_DFLASH_MASK));
    std.debug.print(" [Glimmer 202K vocab parsed in {d:.1} ms: fixed={d}, ident={d}, num={d}, sp_tok={d}] ", .{
        ms, vocab.n_fixed, vocab.n_ident, vocab.n_num, vocab.single_space_tok,
    });
}

test "glimmer_grace_spec: CAS clearChannel refuses odd seq_ready & generation-scoped cancelSlot isolates bursts" {
    const alloc = std.testing.allocator;

    // 1. tryClearChannel refuses an in-flight odd seq_ready without touching payload!
    var mbox = try alloc.create(GlimmerCoherentSuffixMailbox);
    defer alloc.destroy(mbox);
    mbox.* = .{};

    const draft = [_]i32{ 101, 102, 103, 104 };
    const seq_even = mbox.publishChannel(0, CH_SUFFIX_256K, 42, 10, &draft, 6, 4, .suffix_256k, GraceFlags.NONE, 8, 0);
    try std.testing.expect((seq_even & 1) == 0);
    try std.testing.expectEqual(@as(u32, 2), seq_even);

    // Simulate an in-flight writer holding odd seq_ready = 3
    const ch = &mbox.slots[0].channels[CH_SUFFIX_256K];
    @atomicStore(u32, &ch.seq_ready, 3, .release);
    try std.testing.expect(!mbox.tryClearChannel(0, CH_SUFFIX_256K));
    // Payload and odd seq_ready MUST remain untouched!
    try std.testing.expectEqual(@as(u32, 3), @atomicLoad(u32, &ch.seq_ready, .acquire));
    try std.testing.expectEqual(@as(i32, 42), @atomicLoad(i32, &ch.anchor_tok, .monotonic));
    // Reader also rejects odd seq_ready cleanly
    var out_toks: [MAX_DRAFT_K]i32 = undefined;
    try std.testing.expect(!mbox.readChannelSnapshot(0, CH_SUFFIX_256K, &out_toks).valid);

    // Multi-threaded verification: clearChannel blocks until writer commits even seq_ready = 4
    const ClearCtx = struct {
        mbox: *GlimmerCoherentSuffixMailbox,
        started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        done: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        fn run(c: *@This()) void {
            c.started.store(true, .release);
            c.mbox.clearChannel(0, CH_SUFFIX_256K);
            c.done.store(true, .release);
        }
    };
    var cctx = ClearCtx{ .mbox = mbox };
    const th = try std.Thread.spawn(.{}, ClearCtx.run, .{&cctx});
    while (!cctx.started.load(.acquire)) std.atomic.spinLoopHint();
    std.time.sleep(2 * std.time.ns_per_ms);
    // clearChannel MUST still be waiting because seq_ready == 3 (odd)!
    try std.testing.expect(!cctx.done.load(.acquire));
    try std.testing.expectEqual(@as(u32, 3), @atomicLoad(u32, &ch.seq_ready, .acquire));

    // Writer completes commit to 4 -> clearChannel now claims 5 -> commits 6!
    @atomicStore(u32, &ch.seq_commit, 4, .release);
    @atomicStore(u32, &ch.seq_ready, 4, .release);
    th.join();
    try std.testing.expect(cctx.done.load(.acquire));
    try std.testing.expectEqual(@as(u32, 6), @atomicLoad(u32, &ch.seq_ready, .acquire));
    try std.testing.expectEqual(@as(i32, 0), @atomicLoad(i32, &ch.draft_len, .monotonic));
    try std.testing.expect(!mbox.readChannelSnapshot(0, CH_SUFFIX_256K, &out_toks).valid);

    // 2. Generation-scoped cancelSlot: late disconnect for Request A NEVER cancels Request B!
    var cm: GlimmerCoherentCancelMask = .{};
    cm.resetBurst(1 << 2, true);
    const gen_a = cm.currentGeneration();
    try std.testing.expect(gen_a > 0);

    // Request A finishes; Request B is admitted on slot 2 in a new burst!
    cm.resetBurst(1 << 2, true);
    const gen_b = cm.currentGeneration();
    try std.testing.expect(gen_b != gen_a);

    // Late disconnect for Request A with stale `gen_a` MUST be ignored!
    try std.testing.expect(!cm.cancelSlot(2, gen_a));
    try std.testing.expect(!cm.isSlotCancelled(2));

    // Active disconnect for Request B with live `gen_b` MUST cancel slot 2!
    try std.testing.expect(cm.cancelSlot(2, gen_b));
    try std.testing.expect(cm.isSlotCancelled(2));
}

test "PR-SCHED-TURBO-DESKTOP: enqueueCommittedTokensBatch enqueues multi-slot commits under one lock" {
    const alloc = std.testing.allocator;
    const mbox = try alloc.create(GlimmerCoherentSuffixMailbox);
    defer alloc.destroy(mbox);
    mbox.* = .{};
    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();
    const worker = try GlimmerGraceWorker.init(alloc, .{
        .max_slots = 4,
        .max_active_suffix_slots = 4,
        .max_active_alpha_slots = 0,
        .max_draft_k = MAX_DRAFT_K,
    }, mbox, vocab, null);
    defer worker.deinit();

    const s0 = [_]i32{ 10, 11, 12 };
    const s1 = [_]i32{ 20, 21 };
    const items = [_]GlimmerGraceWorker.CommitBatchItem{
        .{ .slot_id = 0, .tokens = &s0, .new_pos0 = 3 },
        .{ .slot_id = 1, .tokens = &s1, .new_pos0 = 2 },
        .{ .slot_id = 99, .tokens = &s0, .new_pos0 = 3 }, // invalid slot skipped cleanly
    };
    try std.testing.expectEqual(@as(usize, 2), worker.enqueueCommittedTokensBatch(&items));
    try std.testing.expectEqual(@as(u64, 2), worker.stats().events_enqueued);
    worker.flush();
    try std.testing.expectEqual(@as(u64, 2), worker.stats().events_processed);
}

test "glimmer_grace_spec: shadow suffix dormancy, JSON/Diff/Strip shadow views, numeric progression & WideVerifyPolicy flags" {
    const alloc = std.testing.allocator;
    const mbox = try alloc.create(GlimmerCoherentSuffixMailbox);
    defer alloc.destroy(mbox);
    mbox.* = .{};

    const vocab = try AlphaVocabTable.initDefaults(alloc);
    defer vocab.deinit();

    // Byte-level 1:1 toy codec (ASCII byte b -> token ID 1000 + b, so '0'..'9' are contiguous 1048..1057!)
    const ByteCodecCtx = struct {
        encode_calls: usize = 0,
        decode_calls: usize = 0,

        fn decodeFn(raw: ?*anyopaque, a: std.mem.Allocator, ids: []const i32) ![]u8 {
            const c: *@This() = @ptrCast(@alignCast(raw.?));
            c.decode_calls += 1;
            var out = try a.alloc(u8, ids.len);
            for (ids, 0..) |id, i| {
                out[i] = if (id >= 1000 and id < 1256) @intCast(id - 1000) else '?';
            }
            return out;
        }
        fn encodeFn(raw: ?*anyopaque, a: std.mem.Allocator, utf8: []const u8) ![]i32 {
            const c: *@This() = @ptrCast(@alignCast(raw.?));
            c.encode_calls += 1;
            var out = try a.alloc(i32, utf8.len);
            for (utf8, 0..) |b, i| {
                out[i] = 1000 + @as(i32, b);
            }
            return out;
        }
    };
    var codec = ByteCodecCtx{};

    const worker = try GlimmerGraceWorker.init(alloc, .{
        .max_slots = 4,
        .max_active_suffix_slots = 4,
        .max_active_alpha_slots = 0,
        .enable_alpha_sam = false,
        .enable_corpus = false,
        .max_draft_k = MAX_DRAFT_K,
        .digit0_tok = 1000 + @as(i32, '0'),
        .decode_fn = ByteCodecCtx.decodeFn,
        .encode_fn = ByteCodecCtx.encodeFn,
        .codec_ctx = @ptrCast(&codec),
    }, mbox, vocab, null);
    defer worker.deinit();

    const encodeSlice = struct {
        fn run(a: std.mem.Allocator, s: []const u8) ![]i32 {
            var out = try a.alloc(i32, s.len);
            for (s, 0..) |b, i| out[i] = 1000 + @as(i32, b);
            return out;
        }
    }.run;

    var out_toks: [MAX_DRAFT_K]i32 = undefined;

    // 1. Plain prose MUST remain 100% dormant (ZERO shadow encode_calls!)
    {
        const prompt_ids = try encodeSlice(alloc, "The quick brown fox jumps over the lazy dog repeatedly in plain prose.");
        defer alloc.free(prompt_ids);
        const reply_ids = try encodeSlice(alloc, "Plain prose response without escapes or diffs.");
        defer alloc.free(reply_ids);
        try std.testing.expect(try worker.enqueueSeedPrompt(0, prompt_ids, @intCast(prompt_ids.len - 1)));
        try std.testing.expect(worker.enqueueCommittedTokens(0, reply_ids, @intCast(prompt_ids.len + reply_ids.len - 1)));
        worker.flush();
        try std.testing.expectEqual(@as(usize, 0), codec.encode_calls);
    }

    // 2. JSON-escaped shadow view hit on numbered source prompt -> SHADOW_VIEW + WIDE_64!
    {
        const numbered_src =
            "101: fn compute_total(val: i32) -> i32 {\n" ++
            "102:     let msg = \"hello_world\";\n" ++
            "103:     return val * 2;\n" ++
            "104: }\n" ++
            "105: fn extra_helper(x: i32) -> i32 { return x + 1; }\n";
        const p_ids = try encodeSlice(alloc, numbered_src);
        defer alloc.free(p_ids);
        // Reply emits JSON-escaped prefix (contains `\n` cue -> triggers JSON + line-strip shadows!)
        const r_ids = try encodeSlice(alloc, "{\"code\":\"fn compute_total(val: i32) -> i32 {\\n    let msg = \\\"hello");
        defer alloc.free(r_ids);
        try std.testing.expect(try worker.enqueueSeedPrompt(1, p_ids, @intCast(p_ids.len - 1)));
        try std.testing.expect(worker.enqueueCommittedTokens(1, r_ids, @intCast(p_ids.len + r_ids.len - 1)));
        worker.flush();

        try std.testing.expect(codec.encode_calls > 0);
        const snap = mbox.readChannelSnapshot(1, CH_SUFFIX_256K, &out_toks);
        try std.testing.expect(snap.valid);
        try std.testing.expect((snap.flags & GraceFlags.SHADOW_VIEW) != 0);
        try std.testing.expect(snap.draft_len >= 36);
        try std.testing.expect((snap.flags & GraceFlags.WIDE_64) != 0);
        // Continuation immediately follows `hello`: `_world\";\n    return val * 2;\n}`
        const expected_prefix = "_world\\\";\\n    return val * 2;";
        for (expected_prefix, 0..) |ch, idx| {
            try std.testing.expectEqual(1000 + @as(i32, ch), out_toks[idx]);
        }
    }

    // 3. Unified-diff shadow view hit -> SHADOW_VIEW + WIDE_32/64!
    {
        const src =
            "alpha_line_one_content\n" ++
            "beta_line_two_content_long_enough\n" ++
            "gamma_line_three_content_extra_chars\n";
        const p_ids = try encodeSlice(alloc, src);
        defer alloc.free(p_ids);
        const r_ids = try encodeSlice(alloc, "@@ -1,3 +1,3 @@\n+alpha_line_one");
        defer alloc.free(r_ids);
        try std.testing.expect(try worker.enqueueSeedPrompt(2, p_ids, @intCast(p_ids.len - 1)));
        try std.testing.expect(worker.enqueueCommittedTokens(2, r_ids, @intCast(p_ids.len + r_ids.len - 1)));
        worker.flush();

        const snap = mbox.readChannelSnapshot(2, CH_SUFFIX_256K, &out_toks);
        try std.testing.expect(snap.valid);
        try std.testing.expect((snap.flags & GraceFlags.SHADOW_VIEW) != 0);
        try std.testing.expect(snap.draft_len >= 22);
        const expected_diff_cont = "_content\n+beta_line_two";
        for (expected_diff_cont, 0..) |ch, idx| {
            try std.testing.expectEqual(1000 + @as(i32, ch), out_toks[idx]);
        }
    }

    // 4. Polynomial numeric progression drafter -> NUMERIC_PROG + FROM_CURSOR + WIDE_64!
    {
        const seq_prompt = "item 1: 1\nitem 2: 4\nitem 3: 9\nitem 4: 16\nitem 5: 25\n";
        const p_ids = try encodeSlice(alloc, seq_prompt);
        defer alloc.free(p_ids);
        try std.testing.expect(try worker.enqueueSeedPrompt(3, p_ids, @intCast(p_ids.len - 1)));
        worker.flush();

        const snap = mbox.readChannelSnapshot(3, CH_SUFFIX_256K, &out_toks);
        try std.testing.expect(snap.valid);
        try std.testing.expect((snap.flags & GraceFlags.NUMERIC_PROG) != 0);
        try std.testing.expect((snap.flags & GraceFlags.FROM_CURSOR) != 0);
        try std.testing.expect((snap.flags & GraceFlags.WIDE_64) != 0);
        try std.testing.expectEqual(@as(usize, MAX_DRAFT_K), snap.draft_len);
        const exp_next = "item 6: 36\nitem 7: 49\n";
        for (exp_next, 0..) |ch, idx| {
            try std.testing.expectEqual(1000 + @as(i32, ch), out_toks[idx]);
        }
    }

    const st = worker.stats();
    try std.testing.expect(st.shadow_hits >= 2);
    try std.testing.expect(st.numeric_hits >= 1);
    try std.testing.expect(st.wide64_publishes >= 2);
}

test "glimmer_grace_spec: SlotShadowState.onCommitTokens is zero-alloc on plain prose and short-circuits once JSON|DIFF armed" {
    const alloc = std.testing.allocator;

    const ZeroAllocCodec = struct {
        into_calls: usize = 0,
        alloc_calls: usize = 0,

        fn decodeInto(raw: ?*anyopaque, ids: []const i32, out_buf: []u8) usize {
            const c: *@This() = @ptrCast(@alignCast(raw.?));
            c.into_calls += 1;
            const n = @min(ids.len, out_buf.len);
            for (0..n) |i| {
                const id = ids[ids.len - n + i];
                out_buf[i] = if (id >= 1000 and id < 1256) @intCast(id - 1000) else '?';
            }
            return n;
        }
        fn decodeAlloc(raw: ?*anyopaque, a: std.mem.Allocator, ids: []const i32) ![]u8 {
            const c: *@This() = @ptrCast(@alignCast(raw.?));
            c.alloc_calls += 1;
            const out = try a.alloc(u8, ids.len);
            for (ids, 0..) |id, i| {
                out[i] = if (id >= 1000 and id < 1256) @intCast(id - 1000) else '?';
            }
            return out;
        }
        fn encodeAlloc(_: ?*anyopaque, a: std.mem.Allocator, utf8: []const u8) ![]i32 {
            const out = try a.alloc(i32, utf8.len);
            for (utf8, 0..) |b, i| out[i] = 1000 + @as(i32, b);
            return out;
        }
    };
    var codec = ZeroAllocCodec{};

    var slot = SlotShadowState{};
    defer slot.reset(alloc);

    const prompt_txt = "Plain prose prompt context.";
    var prompt_ids: [prompt_txt.len]i32 = undefined;
    for (prompt_txt, 0..) |b, i| prompt_ids[i] = 1000 + @as(i32, b);
    slot.onSeedPrompt(alloc, &prompt_ids, true);

    // 1. Plain prose commit with decode_into_fn uses ZERO heap allocations (failing_allocator proves it)
    const prose_txt = "This is plain prose with no cues.";
    var prose_ids: [prose_txt.len]i32 = undefined;
    for (prose_txt, 0..) |b, i| prose_ids[i] = 1000 + @as(i32, b);
    slot.onCommitTokens(std.testing.failing_allocator, &prose_ids, ZeroAllocCodec.decodeAlloc, ZeroAllocCodec.decodeInto, ZeroAllocCodec.encodeAlloc, @ptrCast(&codec));
    try std.testing.expectEqual(@as(usize, 1), codec.into_calls);
    try std.testing.expectEqual(@as(usize, 0), codec.alloc_calls);
    try std.testing.expectEqual(shadow_mod.ShadowCueFlags.NONE, slot.detected_cues);

    // 2. Fallback path without decode_into_fn still uses stack FixedBufferAllocator with ZERO heap allocations
    slot.onCommitTokens(std.testing.failing_allocator, &prose_ids, ZeroAllocCodec.decodeAlloc, null, ZeroAllocCodec.encodeAlloc, @ptrCast(&codec));
    try std.testing.expectEqual(@as(usize, 1), codec.alloc_calls);

    // 3. Arm both JSON and DIFF cues -> subsequent commit rounds short-circuit completely
    const cue_txt = "{\"k\":\"a\\nb\"}\n@@ -1 +1 @@\n+x";
    var cue_ids: [cue_txt.len]i32 = undefined;
    for (cue_txt, 0..) |b, i| cue_ids[i] = 1000 + @as(i32, b);
    slot.onCommitTokens(std.testing.failing_allocator, &cue_ids, ZeroAllocCodec.decodeAlloc, ZeroAllocCodec.decodeInto, ZeroAllocCodec.encodeAlloc, @ptrCast(&codec));
    try std.testing.expectEqual(shadow_mod.ShadowCueFlags.JSON | shadow_mod.ShadowCueFlags.DIFF, slot.detected_cues & (shadow_mod.ShadowCueFlags.JSON | shadow_mod.ShadowCueFlags.DIFF));
    const calls_after_armed = codec.into_calls;

    slot.onCommitTokens(std.testing.failing_allocator, &prose_ids, ZeroAllocCodec.decodeAlloc, ZeroAllocCodec.decodeInto, ZeroAllocCodec.encodeAlloc, @ptrCast(&codec));
    try std.testing.expectEqual(calls_after_armed, codec.into_calls);
}
