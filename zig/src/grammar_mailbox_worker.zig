// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// grammar_mailbox_worker.zig — Dedicated Async MappedHost Grammar Worker
//                              & Speculative Branch/Tree Evaluator
// =============================================================================
// Implements the host side of the MappedHost GPU<->CPU grammar mailbox contract
// (`engines/common/neutr_grammar_mailbox.cuh`):
//   - Byte-exact `extern struct` mirrors (`NeutrGmHeader` 192 B align 64,
//     `NeutrGmLaneReq` 640 B align 64, `NeutrGmStatsPod` 64 B) with comptime
//     size, alignment, and field-offset assertions.
//   - Double-buffered staging (`frame = epoch & 1`) with ARM64 C2C outer-shareable
//     memory barriers (`dmb oshst` / `dmb oshld`).
//   - Unified `AnyGrammarEvaluator` tagged union (`.regex`, `.cfg`, `.custom`
//     vtable for Qwen `ToolGrammarState` and Glimmer `WarpPdaCpu`).
//   - Dedicated background worker thread polling `req_epoch` with adaptive spin,
//     idempotent carryover commit, linear chain + speculative tree evaluation,
//     unreachable-row aliasing, all-ones `-1` skip, frame-wide identical-row
//     bitmask deduplication, per-lane overflow isolation (`-2`), and clean abort.

const std = @import("std");
const builtin = @import("builtin");
const http_common = @import("server_http_common.zig");
const rx_mod = @import("grammar_regex.zig");
const cfg_mod = @import("grammar_cfg.zig");
const schema_mod = @import("grammar_json_schema.zig");
const req_mod = @import("grammar_request.zig");

pub const TokenVocabView = rx_mod.TokenVocabView;

// =============================================================================
// 1. Mailbox C-ABI Constants & Byte-Exact Extern Struct Mirrors
// =============================================================================

pub const NEUTR_GM_MAGIC: u32 = 0x4E47_4D31; // "NGM1"
pub const NEUTR_GM_VERSION: u32 = 1;
pub const NEUTR_GM_MAX_LANES: usize = 32;
pub const NEUTR_GM_MAX_COMMIT_TOKS: usize = 64;
pub const NEUTR_GM_MAX_PROPOSED_TOKS: usize = 64;
pub const NEUTR_GM_STAGING_FRAMES: usize = 2;
pub const NEUTR_GM_DEFAULT_MAX_PACKED_ROWS: i32 = 512;
pub const NEUTR_GM_DEFAULT_MAX_COMPACT_ROWS: i32 = 128;

pub const NEUTR_GM_DEFAULT_TIMEOUT_MS: u64 = 500;
pub const NEUTR_GM_FALLBACK_TIMEOUT_NS: u64 = 500_000_000;

// Lane flags
pub const NEUTR_GM_LANE_CONSTRAINED: u32 = 1 << 0;
pub const NEUTR_GM_LANE_ACTIVE: u32 = NEUTR_GM_LANE_CONSTRAINED;
pub const NEUTR_GM_LANE_IS_TREE: u32 = 1 << 1;

// Row mask index sentinels
pub const NEUTR_GM_MASK_UNCONSTRAINED: i32 = -1;
pub const NEUTR_GM_MASK_FAIL_CLOSED: i32 = -2;
/// Base sentinel for zero-byte Hyper-Grammar forced-token encoding:
///   `row_idx = -(3 + forced_tok_id)` (for `forced_tok_id >= 0`).
/// Skips DMA-writing a 25-31 KiB 1-hot bitmask when `allowed == 1`.
pub const NEUTR_GM_MASK_SINGLETON_BASE: i32 = -3;

pub const DEFAULT_HYPER_GRAMMAR_MAX_RUN: usize = 32;
pub const MAX_HYPER_GRAMMAR_RUN: usize = 63;
pub const MAX_VERIFY_BATCH_M: usize = 64;

/// Encodes a deterministic forced token ID (`>= 0`) into a zero-byte mailbox
/// singleton sentinel `-(3 + forced_tok_id)`. Returns `null` on invalid or
/// overflowing token IDs.
pub inline fn encodeSingletonSentinel(forced_tok_id: i32) ?i32 {
    if (forced_tok_id < 0) return null;
    if (forced_tok_id > std.math.maxInt(i32) - 3) return null;
    return -(3 + forced_tok_id);
}

/// Returns `true` iff `row_idx` encodes a zero-byte Hyper-Grammar singleton sentinel (`<= -3`).
pub inline fn isSingletonSentinel(row_idx: i32) bool {
    return row_idx <= NEUTR_GM_MASK_SINGLETON_BASE;
}

/// Decodes a zero-byte Hyper-Grammar singleton sentinel back to its exact `forced_tok_id >= 0`.
/// Returns `null` for non-singleton indices (`>= -2`) or overflow.
pub inline fn decodeSingletonSentinel(row_idx: i32) ?i32 {
    if (row_idx > NEUTR_GM_MASK_SINGLETON_BASE) return null;
    const tok_i64: i64 = -@as(i64, row_idx) - 3;
    if (tok_i64 < 0 or tok_i64 > std.math.maxInt(i32)) return null;
    return @intCast(tok_i64);
}

/// Extracts the unique set token ID from a bitmask when `allowed == 1`.
/// Returns `null` if 0 or >= 2 bits are set or if the set bit exceeds `vocab_size`.
pub fn findUniqueAllowedToken(words: []const u32, vocab_size: usize) ?i32 {
    var found: ?usize = null;
    for (words, 0..) |w, wi| {
        if (w == 0) continue;
        // More than one bit set in this word -> not a singleton
        if ((w & (w - 1)) != 0) return null;
        if (found != null) return null;
        const bit_idx: usize = @ctz(w);
        const tok_idx = (wi << 5) + bit_idx;
        if (tok_idx >= vocab_size) return null;
        found = tok_idx;
    }
    const tid = found orelse return null;
    if (tid > std.math.maxInt(i32)) return null;
    return @intCast(tid);
}

/// Telemetry counters for Hyper-Grammar exact forced-run unrolling and mailbox
/// singleton sentinel emission (`0.000000 KL` exact).
pub const HyperGrammarTelemetry = struct {
    hyper_grammar_forced_tokens: u64 = 0,
    hyper_grammar_singleton_sentinels: u64 = 0,
    hyper_grammar_terminal_emits: u64 = 0,
};

/// Result of maximally unrolling deterministic forced tokens (`allowed == 1`) from
/// a grammar state without mutating committed evaluator state.
pub const ForcedRunResult = struct {
    tokens: [MAX_HYPER_GRAMMAR_RUN]i32 = [_]i32{0} ** MAX_HYPER_GRAMMAR_RUN,
    len: usize = 0,
    /// True iff the forced run terminates the grammar (reached `.finished` or EOS token),
    /// enabling 0-ms host-side terminal suffix emission with zero GPU verify passes.
    is_terminal: bool = false,
    /// True iff unrolling stopped at `max_run` while the next state was still deterministic.
    truncated_at_cap: bool = false,
    /// Number of allowed tokens at the state immediately following the forced run.
    /// Guaranteed `!= 1` unless `truncated_at_cap == true`.
    next_allowed_count: usize = 0,

    pub fn slice(self: *const ForcedRunResult) []const i32 {
        return self.tokens[0..self.len];
    }
};

/// Planned `M <= 64` verify batch combining an anchor token, an interior forced-run
/// prefix `[v*_0 .. v*_{r-1}]`, and speculative drafts from `v*_{r-1}`.
/// Rows `0 .. forced_len - 1` have deterministically known next tokens (`skip_lm_head == true`),
/// so `lm_head` only needs to run starting at `lm_head_start_row == forced_len`.
pub const ForcedRunSplicePlan = struct {
    verify_tokens: [MAX_VERIFY_BATCH_M]i32 = [_]i32{0} ** MAX_VERIFY_BATCH_M,
    tree_parent: [MAX_VERIFY_BATCH_M]i8 = [_]i8{-1} ** MAX_VERIFY_BATCH_M,
    skip_lm_head: [MAX_VERIFY_BATCH_M]bool = [_]bool{false} ** MAX_VERIFY_BATCH_M,
    is_forced_token: [MAX_VERIFY_BATCH_M]bool = [_]bool{false} ** MAX_VERIFY_BATCH_M,
    total_m: usize = 0,
    forced_len: usize = 0,
    draft_len: usize = 0,
    lm_head_start_row: usize = 0,
    lm_head_rows: usize = 0,
    draft_anchor_tok: i32 = 0,
    is_terminal_forced: bool = false,

    pub fn tokensSlice(self: *const ForcedRunSplicePlan) []const i32 {
        return self.verify_tokens[0..self.total_m];
    }

    pub fn parentsSlice(self: *const ForcedRunSplicePlan) []const i8 {
        return self.tree_parent[0..self.total_m];
    }
};

/// Splices an interior deterministic forced run `[v*_0 .. v*_{r-1}]` between `anchor_tok`
/// and speculative `draft_tokens` (drafted from `v*_{r-1}` when `r > 0`, else `anchor_tok`)
/// into a single `M <= 64` verify batch.
///
/// Exact 0-KL invariant:
/// - When `forced_run.len == 0` (`allowed > 1`), emits `[anchor_tok, draft_tokens...]`
///   with `lm_head_start_row == 0` and `skip_lm_head` all `false` (100% baseline identical).
/// - When `forced_run.len == r > 0` and not terminal:
///   * Row `0` carries `anchor_tok` (`skip_lm_head[0] = true`, next token guaranteed `v*_0`).
///   * Rows `1..r-1` carry `v*_0..v*_{r-2}` (`skip_lm_head[i] = true`, `is_forced_token[i] = true`).
///   * Row `r` carries `v*_{r-1}` (`skip_lm_head[r] = false`, `is_forced_token[r] = true` -> first `lm_head` row).
///   * Rows `r+1..r+k` carry up to `K_rem = m_cap - 1 - r` speculative drafts with parent links shifted by `+r`.
/// - When `forced_run.is_terminal` is true, appends no drafts and marks `is_terminal_forced = true`.
pub fn spliceForcedRunPrefix(
    anchor_tok: i32,
    forced_run: ForcedRunResult,
    draft_tokens: []const i32,
    draft_tree_parents: ?[]const i8,
    max_batch_m: usize,
) ForcedRunSplicePlan {
    var plan = ForcedRunSplicePlan{
        .draft_anchor_tok = anchor_tok,
        .is_terminal_forced = forced_run.is_terminal,
    };
    const m_cap = @min(@max(max_batch_m, 1), MAX_VERIFY_BATCH_M);

    // Row 0: root anchor token
    plan.verify_tokens[0] = anchor_tok;
    plan.tree_parent[0] = -1;
    plan.is_forced_token[0] = false;

    const max_forced_fit = m_cap - 1;
    const forced_take = @min(forced_run.len, max_forced_fit);
    for (0..forced_take) |i| {
        const row = i + 1;
        plan.verify_tokens[row] = forced_run.tokens[i];
        plan.tree_parent[row] = @intCast(i);
        plan.is_forced_token[row] = true;
        // Row `i` deterministically predicts `forced_run.tokens[i]`, so row `i` skips lm_head.
        plan.skip_lm_head[i] = true;
    }

    if (forced_take > 0) {
        plan.draft_anchor_tok = forced_run.tokens[forced_take - 1];
    }

    var total: usize = 1 + forced_take;
    var draft_take: usize = 0;

    if (!forced_run.is_terminal and total < m_cap) {
        const rem_slots = m_cap - total;
        draft_take = @min(draft_tokens.len, rem_slots);
        for (0..draft_take) |j| {
            const row = total + j;
            plan.verify_tokens[row] = draft_tokens[j];
            plan.is_forced_token[row] = false;
            plan.skip_lm_head[row] = false;
            if (draft_tree_parents) |parents| {
                if (j < parents.len and parents[j] >= 0) {
                    const shifted: usize = forced_take + @as(usize, @intCast(parents[j]));
                    plan.tree_parent[row] = if (shifted < row) @intCast(shifted) else @intCast(row - 1);
                } else {
                    plan.tree_parent[row] = @intCast(forced_take);
                }
            } else {
                plan.tree_parent[row] = @intCast(row - 1);
            }
        }
        total += draft_take;
    }

    plan.total_m = total;
    plan.forced_len = forced_take;
    plan.draft_len = draft_take;
    plan.lm_head_start_row = forced_take;
    plan.lm_head_rows = total - forced_take;
    return plan;
}

// Response status codes (exact match to `NeutrGmRespStatus` in neutr_grammar_mailbox.cuh)
pub const NEUTR_GM_STATUS_OK: u32 = 0;
pub const NEUTR_GM_STATUS_ERR_MALFORM: u32 = 1;
pub const NEUTR_GM_STATUS_ERR_ABORT: u32 = 2;

/// Exact C-ABI mirror of `NeutrGmHeader` (192 bytes, align 64, 3 isolated cache lines).
pub const NeutrGmHeader = extern struct {
    // Cache line 0 [0..63]: GPU -> CPU request & immutable arena geometry
    magic: u32 align(64),
    version: u32,
    vocab_size: i32,
    mask_words: i32,
    max_packed_rows: i32,
    max_compact_rows: i32,
    lane_count: i32,
    packed_rows: i32,
    req_epoch: u64,
    timeout_ns: u64,
    lanes_offset: u32,
    row_index_offset: u32,
    masks_offset: u32,
    total_bytes: u32,

    // Cache line 1 [64..127]: CPU -> GPU response & worker lifecycle
    resp_epoch: u64,
    resp_status: u32,
    resp_used_compact_rows: u32,
    host_abort: u32,
    host_worker_alive: u32,
    host_eval_ns_last: u64,
    host_frames_total: u64,
    pad_cl1: [3]u64,

    // Cache line 2 [128..191]: GPU telemetry
    gpu_wait_ns_total: u64,
    gpu_wait_hits: u64,
    gpu_wait_stalls: u64,
    gpu_timeouts: u64,
    gpu_last_fail_closed: u32,
    pad_cl2: [7]u32,
};

/// Exact C-ABI mirror of `NeutrGmLaneReq` (640 bytes, align 64, 10 cache lines).
pub const NeutrGmLaneReq = extern struct {
    slot_id: i32 align(64),
    lane_flags: u32,
    generation: u64,
    row_offset: i32,
    row_count: i32,
    commit_seq: u64,
    emitted_count: i32,
    pad0: i32,
    tree_parent: [NEUTR_GM_MAX_PROPOSED_TOKS]i8,
    pad1: [6]u32,
    emitted: [NEUTR_GM_MAX_COMMIT_TOKS]i32,
    verify_toks: [NEUTR_GM_MAX_PROPOSED_TOKS]i32,
};

/// Exact C-ABI mirror of `NeutrGmStatsPod` (64 bytes, binary-identical to engine stats POD).
pub const NeutrGmStatsPod = extern struct {
    initialized: i32 = 0,
    active_slots: i32 = 0,
    last_fail_closed: i32 = 0,
    max_compact_rows: i32 = 0,
    req_epoch: u64 = 0,
    resp_epoch: u64 = 0,
    gpu_wait_hits: u64 = 0,
    gpu_wait_stalls: u64 = 0,
    gpu_timeouts: u64 = 0,
    gpu_wait_ns_total: u64 = 0,
};

comptime {
    // NeutrGmHeader (192 B, align 64) exact offset assertions
    if (@sizeOf(NeutrGmHeader) != 192) @compileError("NeutrGmHeader size must be 192");
    if (@alignOf(NeutrGmHeader) != 64) @compileError("NeutrGmHeader align must be 64");
    if (@offsetOf(NeutrGmHeader, "magic") != 0) @compileError("NeutrGmHeader.magic offset mismatch");
    if (@offsetOf(NeutrGmHeader, "version") != 4) @compileError("NeutrGmHeader.version offset mismatch");
    if (@offsetOf(NeutrGmHeader, "vocab_size") != 8) @compileError("NeutrGmHeader.vocab_size offset mismatch");
    if (@offsetOf(NeutrGmHeader, "mask_words") != 12) @compileError("NeutrGmHeader.mask_words offset mismatch");
    if (@offsetOf(NeutrGmHeader, "max_packed_rows") != 16) @compileError("NeutrGmHeader.max_packed_rows offset mismatch");
    if (@offsetOf(NeutrGmHeader, "max_compact_rows") != 20) @compileError("NeutrGmHeader.max_compact_rows offset mismatch");
    if (@offsetOf(NeutrGmHeader, "lane_count") != 24) @compileError("NeutrGmHeader.lane_count offset mismatch");
    if (@offsetOf(NeutrGmHeader, "packed_rows") != 28) @compileError("NeutrGmHeader.packed_rows offset mismatch");
    if (@offsetOf(NeutrGmHeader, "req_epoch") != 32) @compileError("NeutrGmHeader.req_epoch offset mismatch");
    if (@offsetOf(NeutrGmHeader, "timeout_ns") != 40) @compileError("NeutrGmHeader.timeout_ns offset mismatch");
    if (@offsetOf(NeutrGmHeader, "lanes_offset") != 48) @compileError("NeutrGmHeader.lanes_offset offset mismatch");
    if (@offsetOf(NeutrGmHeader, "row_index_offset") != 52) @compileError("NeutrGmHeader.row_index_offset offset mismatch");
    if (@offsetOf(NeutrGmHeader, "masks_offset") != 56) @compileError("NeutrGmHeader.masks_offset offset mismatch");
    if (@offsetOf(NeutrGmHeader, "total_bytes") != 60) @compileError("NeutrGmHeader.total_bytes offset mismatch");
    if (@offsetOf(NeutrGmHeader, "resp_epoch") != 64) @compileError("NeutrGmHeader.resp_epoch offset mismatch");
    if (@offsetOf(NeutrGmHeader, "resp_status") != 72) @compileError("NeutrGmHeader.resp_status offset mismatch");
    if (@offsetOf(NeutrGmHeader, "resp_used_compact_rows") != 76) @compileError("NeutrGmHeader.resp_used_compact_rows offset mismatch");
    if (@offsetOf(NeutrGmHeader, "host_abort") != 80) @compileError("NeutrGmHeader.host_abort offset mismatch");
    if (@offsetOf(NeutrGmHeader, "host_worker_alive") != 84) @compileError("NeutrGmHeader.host_worker_alive offset mismatch");
    if (@offsetOf(NeutrGmHeader, "host_eval_ns_last") != 88) @compileError("NeutrGmHeader.host_eval_ns_last offset mismatch");
    if (@offsetOf(NeutrGmHeader, "host_frames_total") != 96) @compileError("NeutrGmHeader.host_frames_total offset mismatch");
    if (@offsetOf(NeutrGmHeader, "pad_cl1") != 104) @compileError("NeutrGmHeader.pad_cl1 offset mismatch");
    if (@offsetOf(NeutrGmHeader, "gpu_wait_ns_total") != 128) @compileError("NeutrGmHeader.gpu_wait_ns_total offset mismatch");
    if (@offsetOf(NeutrGmHeader, "gpu_wait_hits") != 136) @compileError("NeutrGmHeader.gpu_wait_hits offset mismatch");
    if (@offsetOf(NeutrGmHeader, "gpu_wait_stalls") != 144) @compileError("NeutrGmHeader.gpu_wait_stalls offset mismatch");
    if (@offsetOf(NeutrGmHeader, "gpu_timeouts") != 152) @compileError("NeutrGmHeader.gpu_timeouts offset mismatch");
    if (@offsetOf(NeutrGmHeader, "gpu_last_fail_closed") != 160) @compileError("NeutrGmHeader.gpu_last_fail_closed offset mismatch");
    if (@offsetOf(NeutrGmHeader, "pad_cl2") != 164) @compileError("NeutrGmHeader.pad_cl2 offset mismatch");

    // NeutrGmLaneReq (640 B, align 64) exact offset assertions
    if (@sizeOf(NeutrGmLaneReq) != 640) @compileError("NeutrGmLaneReq size must be 640");
    if (@alignOf(NeutrGmLaneReq) != 64) @compileError("NeutrGmLaneReq align must be 64");
    if (@offsetOf(NeutrGmLaneReq, "slot_id") != 0) @compileError("NeutrGmLaneReq.slot_id offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "lane_flags") != 4) @compileError("NeutrGmLaneReq.lane_flags offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "generation") != 8) @compileError("NeutrGmLaneReq.generation offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "row_offset") != 16) @compileError("NeutrGmLaneReq.row_offset offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "row_count") != 20) @compileError("NeutrGmLaneReq.row_count offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "commit_seq") != 24) @compileError("NeutrGmLaneReq.commit_seq offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "emitted_count") != 32) @compileError("NeutrGmLaneReq.emitted_count offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "pad0") != 36) @compileError("NeutrGmLaneReq.pad0 offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "tree_parent") != 40) @compileError("NeutrGmLaneReq.tree_parent offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "pad1") != 104) @compileError("NeutrGmLaneReq.pad1 offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "emitted") != 128) @compileError("NeutrGmLaneReq.emitted offset mismatch");
    if (@offsetOf(NeutrGmLaneReq, "verify_toks") != 384) @compileError("NeutrGmLaneReq.verify_toks offset mismatch");

    // NeutrGmStatsPod (64 B) exact offset assertions
    if (@sizeOf(NeutrGmStatsPod) != 64) @compileError("NeutrGmStatsPod size must be 64");
    if (@offsetOf(NeutrGmStatsPod, "initialized") != 0) @compileError("NeutrGmStatsPod.initialized offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "active_slots") != 4) @compileError("NeutrGmStatsPod.active_slots offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "last_fail_closed") != 8) @compileError("NeutrGmStatsPod.last_fail_closed offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "max_compact_rows") != 12) @compileError("NeutrGmStatsPod.max_compact_rows offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "req_epoch") != 16) @compileError("NeutrGmStatsPod.req_epoch offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "resp_epoch") != 24) @compileError("NeutrGmStatsPod.resp_epoch offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "gpu_wait_hits") != 32) @compileError("NeutrGmStatsPod.gpu_wait_hits offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "gpu_wait_stalls") != 40) @compileError("NeutrGmStatsPod.gpu_wait_stalls offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "gpu_timeouts") != 48) @compileError("NeutrGmStatsPod.gpu_timeouts offset mismatch");
    if (@offsetOf(NeutrGmStatsPod, "gpu_wait_ns_total") != 56) @compileError("NeutrGmStatsPod.gpu_wait_ns_total offset mismatch");
}

// ARM64 C2C outer-shareable memory barriers matching `neutr_grammar_mailbox.cuh`
inline fn c2cReleaseFence() void {
    if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb oshst" ::: "memory");
    }
}

inline fn c2cAcquireFence() void {
    if (comptime builtin.cpu.arch == .aarch64) {
        asm volatile ("dmb oshld" ::: "memory");
    }
}

inline fn loadAcquireU64(ptr: *const u64) u64 {
    const v = @atomicLoad(u64, ptr, .acquire);
    c2cAcquireFence();
    return v;
}

inline fn storeReleaseU64(ptr: *u64, val: u64) void {
    c2cReleaseFence();
    @atomicStore(u64, ptr, val, .release);
}

inline fn loadAcquireU32(ptr: *const u32) u32 {
    const v = @atomicLoad(u32, ptr, .acquire);
    c2cAcquireFence();
    return v;
}

inline fn storeReleaseU32(ptr: *u32, val: u32) void {
    c2cReleaseFence();
    @atomicStore(u32, ptr, val, .release);
}

pub const MailboxLayout = struct {
    vocab_size: i32,
    mask_words: i32,
    max_packed_rows: i32,
    max_compact_rows: i32,
    lanes_offset: u32,
    row_index_offset: u32,
    masks_offset: u32,
    total_bytes: u32,
};

inline fn align64U64(n: u64) u64 {
    return (n + 63) & ~@as(u64, 63);
}

/// Exact mirror of `neutr_grammar::compute_layout` (double-buffered staging frames).
pub fn computeMailboxLayout(
    vocab_size: i32,
    max_packed_rows: i32,
    max_compact_rows: i32,
) ?MailboxLayout {
    if (vocab_size <= 0 or max_packed_rows <= 0 or max_compact_rows <= 0) return null;
    const mask_words_u64: u64 = (@as(u64, @intCast(vocab_size)) + 31) >> 5;
    const lanes_off: u64 = @sizeOf(NeutrGmHeader); // 192
    const lanes_bytes: u64 = @as(u64, NEUTR_GM_MAX_LANES) * @sizeOf(NeutrGmLaneReq); // 20480
    const row_idx_off: u64 = align64U64(lanes_off + lanes_bytes); // 20672
    const row_idx_bytes: u64 = @as(u64, NEUTR_GM_STAGING_FRAMES) *
        @as(u64, @intCast(max_packed_rows)) * @sizeOf(i32);
    const masks_off: u64 = align64U64(row_idx_off + row_idx_bytes);
    const masks_bytes: u64 = @as(u64, NEUTR_GM_STAGING_FRAMES) *
        @as(u64, @intCast(max_compact_rows)) * mask_words_u64 * @sizeOf(u32);
    const total_raw = std.math.add(u64, masks_off, masks_bytes) catch return null;
    if (total_raw > 0xFFFF_FFFF - 63) return null;
    const total = align64U64(total_raw);
    if (total > 0xFFFF_FFFF) return null;
    return .{
        .vocab_size = vocab_size,
        .mask_words = @intCast(mask_words_u64),
        .max_packed_rows = max_packed_rows,
        .max_compact_rows = max_compact_rows,
        .lanes_offset = @intCast(lanes_off),
        .row_index_offset = @intCast(row_idx_off),
        .masks_offset = @intCast(masks_off),
        .total_bytes = @intCast(total),
    };
}

/// Initializes a 64B-aligned mailbox arena matching `neutr_grammar::init_header` byte-for-byte.
pub fn initMailboxArena(arena: []align(64) u8, layout: MailboxLayout, timeout_ns: u64) void {
    std.debug.assert(arena.len >= layout.total_bytes);
    @memset(arena[0..layout.total_bytes], 0);
    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    hdr.* = std.mem.zeroes(NeutrGmHeader);
    hdr.magic = NEUTR_GM_MAGIC;
    hdr.version = NEUTR_GM_VERSION;
    hdr.vocab_size = layout.vocab_size;
    hdr.mask_words = layout.mask_words;
    hdr.max_packed_rows = layout.max_packed_rows;
    hdr.max_compact_rows = layout.max_compact_rows;
    hdr.timeout_ns = if (timeout_ns > 0) timeout_ns else NEUTR_GM_FALLBACK_TIMEOUT_NS;
    hdr.lanes_offset = layout.lanes_offset;
    hdr.row_index_offset = layout.row_index_offset;
    hdr.masks_offset = layout.masks_offset;
    hdr.total_bytes = layout.total_bytes;

    // Pre-populate both staging frames with explicit fail-closed sentinel (-2)
    const row_idx_base: [*]i32 = @ptrCast(@alignCast(arena.ptr + layout.row_index_offset));
    const total_entries: usize = NEUTR_GM_STAGING_FRAMES * @as(usize, @intCast(layout.max_packed_rows));
    for (0..total_entries) |i| {
        row_idx_base[i] = NEUTR_GM_MASK_FAIL_CLOSED;
    }
    c2cReleaseFence();
}

pub inline fn arenaRowIndex(arena: [*]u8, hdr: *const NeutrGmHeader, epoch: u64) [*]i32 {
    const base: [*]i32 = @ptrCast(@alignCast(arena + hdr.row_index_offset));
    const frame: usize = @intCast(epoch & 1);
    return base + frame * @as(usize, @intCast(hdr.max_packed_rows));
}

pub inline fn arenaMasks(arena: [*]u8, hdr: *const NeutrGmHeader, epoch: u64) [*]u32 {
    const base: [*]u32 = @ptrCast(@alignCast(arena + hdr.masks_offset));
    const frame: usize = @intCast(epoch & 1);
    return base + frame * @as(usize, @intCast(hdr.max_compact_rows)) * @as(usize, @intCast(hdr.mask_words));
}

// =============================================================================
// 2. Unified AnyGrammarEvaluator Tagged Union + Custom VTable
// =============================================================================

pub const StepOutcome = enum(u8) {
    advanced,
    finished,
    invalid,
};

pub const CustomVTable = struct {
    clone_fn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator) anyerror!*anyopaque,
    advance_token_fn: *const fn (ctx: *anyopaque, vocab: *const TokenVocabView, tok_id: i32) anyerror!StepOutcome,
    fill_mask_fn: *const fn (ctx: *anyopaque, vocab: *const TokenVocabView, out_words: []u32) anyerror!usize,
    is_all_ones_fn: *const fn (ctx: *const anyopaque, vocab: *const TokenVocabView) bool,
    deinit_fn: *const fn (ctx: *anyopaque, allocator: std.mem.Allocator) void,
    state_key_fn: ?*const fn (ctx: *const anyopaque) u64 = null,
};

pub const CustomEvaluator = struct {
    ctx: *anyopaque,
    vtable: *const CustomVTable,
};

pub const AnyGrammarEvaluator = union(enum) {
    regex: rx_mod.RegexEvaluator,
    cfg: cfg_mod.EarleyEvaluator,
    custom: CustomEvaluator,

    /// Compiles a `ParsedGrammarSpec` into a ready-to-register `AnyGrammarEvaluator`.
    /// Returns `null` when `spec == .none`.
    pub fn fromParsedSpec(
        allocator: std.mem.Allocator,
        spec: req_mod.ParsedGrammarSpec,
    ) !?AnyGrammarEvaluator {
        switch (spec) {
            .none => return null,
            .json_object => {
                var g = try schema_mod.compileJsonObject(allocator);
                errdefer g.deinit();
                const ev = try cfg_mod.EarleyEvaluator.initOwned(allocator, g);
                return .{ .cfg = ev };
            },
            .json_schema => |js| {
                var g = try schema_mod.compileJsonSchema(allocator, js.schema_json);
                errdefer g.deinit();
                const ev = try cfg_mod.EarleyEvaluator.initOwned(allocator, g);
                return .{ .cfg = ev };
            },
            .regex => |pat| {
                const ev = try rx_mod.RegexEvaluator.init(allocator, pat);
                return .{ .regex = ev };
            },
            .cfg_lark => |src| {
                var g = try cfg_mod.compileLark(allocator, src);
                errdefer g.deinit();
                const ev = try cfg_mod.EarleyEvaluator.initOwned(allocator, g);
                return .{ .cfg = ev };
            },
            .cfg_gbnf => |src| {
                var g = try cfg_mod.compileGbnf(allocator, src);
                errdefer g.deinit();
                const ev = try cfg_mod.EarleyEvaluator.initOwned(allocator, g);
                return .{ .cfg = ev };
            },
        }
    }

    pub fn deinit(self: *AnyGrammarEvaluator, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .regex => |*r| r.deinit(),
            .cfg => |*c| c.deinit(),
            .custom => |cu| cu.vtable.deinit_fn(cu.ctx, allocator),
        }
    }

    pub fn advanceCommitted(
        self: *AnyGrammarEvaluator,
        vocab: *const TokenVocabView,
        tok_id: i32,
    ) !StepOutcome {
        switch (self.*) {
            .regex => |*r| {
                const res = try r.advanceToken(vocab, tok_id);
                return switch (res) {
                    .advanced => .advanced,
                    .finished => .finished,
                    .invalid => .invalid,
                };
            },
            .cfg => |*c| {
                const res = try c.advanceToken(vocab, tok_id);
                return switch (res) {
                    .advanced => .advanced,
                    .finished => .finished,
                    .invalid => .invalid,
                };
            },
            .custom => |cu| return cu.vtable.advance_token_fn(cu.ctx, vocab, tok_id),
        }
    }

    /// Maximally unrolls deterministic forced tokens (`allowed == 1`) from the current
    /// evaluator state without mutating committed state.
    ///
    /// Exact 0-KL guarantee: halts immediately whenever `allowed != 1` (so stochastic
    /// branching states with `allowed > 1` return `len == 0` with zero distribution change).
    pub fn unrollForcedRun(
        self: *AnyGrammarEvaluator,
        allocator: std.mem.Allocator,
        vocab: *const TokenVocabView,
        max_run: usize,
        scratch_words: []u32,
    ) !ForcedRunResult {
        var out = ForcedRunResult{};
        const bw = vocab.bitmap_words;
        if (bw == 0 or scratch_words.len < bw or vocab.vocab_size == 0) return out;
        const cap = @min(max_run, MAX_HYPER_GRAMMAR_RUN);
        if (cap == 0) return out;

        const words = scratch_words[0..bw];
        var snap: SpecSnapshot = switch (self.*) {
            .regex => |*r| .{ .regex = r.cloneCursor() },
            .cfg => |*c| .{ .cfg = c.cloneCursor() },
            .custom => |cu| .{ .custom = cu.ctx },
        };
        var custom_snap_owned = false;

        defer {
            if (custom_snap_owned) {
                self.custom.vtable.deinit_fn(snap.custom, allocator);
            }
            if (self.* == .cfg) {
                self.cfg.rewindSpeculative();
            }
        }

        while (true) {
            const fast_all_ones = switch (self.*) {
                .regex => |*r| r.isAllOnesForCursor(snap.regex, vocab),
                .cfg => |*c| c.isAllOnesForCursor(snap.cfg, vocab),
                .custom => |cu| cu.vtable.is_all_ones_fn(snap.custom, vocab),
            };
            if (fast_all_ones) {
                out.next_allowed_count = vocab.vocab_size;
                break;
            }

            var allowed: usize = 0;
            switch (self.*) {
                .regex => |*r| {
                    const res = try r.fillMaskForCursorHashed(snap.regex, vocab, words);
                    allowed = res.allowed_count;
                },
                .cfg => |*c| {
                    const res = try c.fillMaskForCursorHashed(snap.cfg, vocab, words);
                    allowed = res.allowed_count;
                },
                .custom => |cu| {
                    @memset(words, 0);
                    allowed = try cu.vtable.fill_mask_fn(snap.custom, vocab, words);
                    rx_mod.clearPaddingBits(vocab.vocab_size, words);
                },
            }

            if (allowed != 1) {
                out.next_allowed_count = allowed;
                break;
            }

            if (out.len >= cap) {
                out.truncated_at_cap = true;
                out.next_allowed_count = 1;
                break;
            }

            const forced_tok = findUniqueAllowedToken(words, vocab.vocab_size) orelse {
                out.next_allowed_count = allowed;
                break;
            };
            out.tokens[out.len] = forced_tok;
            out.len += 1;

            if (vocab.isEosToken(@intCast(forced_tok))) {
                out.is_terminal = true;
                out.next_allowed_count = 0;
                break;
            }

            switch (self.*) {
                .regex => |*r| {
                    const step_res = try r.stepToken(snap.regex, vocab, forced_tok);
                    switch (step_res) {
                        .advanced => |nc| snap = .{ .regex = nc },
                        .finished => {
                            out.is_terminal = true;
                            out.next_allowed_count = 0;
                            break;
                        },
                        .invalid => {
                            out.next_allowed_count = 0;
                            break;
                        },
                    }
                },
                .cfg => |*c| {
                    const step_res = try c.stepToken(snap.cfg, vocab, forced_tok);
                    switch (step_res) {
                        .advanced => |nc| snap = .{ .cfg = nc },
                        .finished => {
                            out.is_terminal = true;
                            out.next_allowed_count = 0;
                            break;
                        },
                        .invalid => {
                            out.next_allowed_count = 0;
                            break;
                        },
                    }
                },
                .custom => |cu| {
                    const cloned = try cu.vtable.clone_fn(snap.custom, allocator);
                    const outcome = cu.vtable.advance_token_fn(cloned, vocab, forced_tok) catch |err| {
                        cu.vtable.deinit_fn(cloned, allocator);
                        return err;
                    };
                    if (custom_snap_owned) {
                        cu.vtable.deinit_fn(snap.custom, allocator);
                    }
                    snap = .{ .custom = cloned };
                    custom_snap_owned = true;
                    switch (outcome) {
                        .advanced => {},
                        .finished => {
                            out.is_terminal = true;
                            out.next_allowed_count = 0;
                            break;
                        },
                        .invalid => {
                            out.next_allowed_count = 0;
                            break;
                        },
                    }
                },
            }
        }

        return out;
    }
};

const SpecSnapshot = union(enum) {
    regex: rx_mod.RegexCursor,
    cfg: cfg_mod.EarleyCursor,
    custom: *anyopaque,
};

const RowStateKey = struct {
    lo: u64,
    hi: u64,

    inline fn eql(a: RowStateKey, b: RowStateKey) bool {
        return a.lo == b.lo and a.hi == b.hi;
    }
};

fn snapshotStateKey(eval: *const AnyGrammarEvaluator, snap: SpecSnapshot) ?RowStateKey {
    switch (eval.*) {
        .regex => {
            if (snap.regex.finished) return null;
            return .{ .lo = @as(u64, snap.regex.state), .hi = 0 };
        },
        .cfg => |*c| {
            if (snap.cfg.finished) return null;
            const h = c.frameSummaryHash(snap.cfg.state) orelse return null;
            return .{
                .lo = std.mem.readInt(u64, h[0..8], .little),
                .hi = std.mem.readInt(u64, h[8..16], .little),
            };
        },
        .custom => |cu| {
            if (cu.vtable.state_key_fn) |key_fn| {
                return .{ .lo = key_fn(snap.custom), .hi = 0 };
            }
            return null;
        },
    }
}

// =============================================================================
// 2b. Cross-Request Thread-Safe LRU CompiledGrammarCache
// =============================================================================

pub const CompiledGrammarCache = struct {
    allocator: std.mem.Allocator,
    max_entries: usize,
    mu: std.Thread.Mutex = .{},
    map: std.AutoHashMapUnmanaged([32]u8, *CacheNode) = .{},
    lru_head: ?*CacheNode = null,
    lru_tail: ?*CacheNode = null,
    entry_count: usize = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,

    pub const CacheStats = struct {
        entries: usize,
        hits: u64,
        misses: u64,
        evictions: u64,
    };

    const CachedPayload = union(enum) {
        regex: *rx_mod.SharedCompiledRegex,
        cfg: *cfg_mod.SharedCompiledGrammar,

        fn acquire(self: CachedPayload) void {
            switch (self) {
                .regex => |r| r.acquire(),
                .cfg => |c| c.acquire(),
            }
        }

        fn release(self: CachedPayload) void {
            switch (self) {
                .regex => |r| r.release(),
                .cfg => |c| c.release(),
            }
        }

        fn instantiateEvaluator(self: CachedPayload, allocator: std.mem.Allocator) !AnyGrammarEvaluator {
            switch (self) {
                .regex => |r| return .{ .regex = rx_mod.RegexEvaluator.initShared(allocator, r) },
                .cfg => |c| return .{ .cfg = try cfg_mod.EarleyEvaluator.initShared(allocator, c) },
            }
        }
    };

    const CacheNode = struct {
        key: [32]u8,
        payload: CachedPayload,
        prev: ?*CacheNode = null,
        next: ?*CacheNode = null,
    };

    pub fn init(allocator: std.mem.Allocator, max_entries: usize) CompiledGrammarCache {
        return .{
            .allocator = allocator,
            .max_entries = max_entries,
        };
    }

    pub fn deinit(self: *CompiledGrammarCache) void {
        self.mu.lock();
        var cur = self.lru_head;
        self.lru_head = null;
        self.lru_tail = null;
        self.entry_count = 0;
        self.map.deinit(self.allocator);
        self.mu.unlock();

        while (cur) |node| {
            const nxt = node.next;
            node.payload.release();
            self.allocator.destroy(node);
            cur = nxt;
        }
    }

    pub fn stats(self: *CompiledGrammarCache) CacheStats {
        self.mu.lock();
        defer self.mu.unlock();
        return .{
            .entries = self.entry_count,
            .hits = self.hits,
            .misses = self.misses,
            .evictions = self.evictions,
        };
    }

    fn computeSpecKey(spec: req_mod.ParsedGrammarSpec, vocab_fingerprint: u64) [32]u8 {
        var hasher = std.crypto.hash.Blake3.init(.{});
        const tag_byte = [_]u8{@intFromEnum(spec)};
        hasher.update(&tag_byte);
        var vfp_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &vfp_buf, vocab_fingerprint, .little);
        hasher.update(&vfp_buf);
        const raw: []const u8 = switch (spec) {
            .none, .json_object => &.{},
            .json_schema => |js| js.schema_json,
            .regex => |pat| pat,
            .cfg_lark => |src| src,
            .cfg_gbnf => |src| src,
        };
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, @intCast(raw.len), .little);
        hasher.update(&len_buf);
        hasher.update(raw);
        var out: [32]u8 = undefined;
        hasher.final(&out);
        return out;
    }

    fn unlinkNodeLocked(self: *CompiledGrammarCache, node: *CacheNode) void {
        if (node.prev) |p| {
            p.next = node.next;
        } else {
            self.lru_head = node.next;
        }
        if (node.next) |n| {
            n.prev = node.prev;
        } else {
            self.lru_tail = node.prev;
        }
        node.prev = null;
        node.next = null;
    }

    fn pushFrontLocked(self: *CompiledGrammarCache, node: *CacheNode) void {
        node.prev = null;
        node.next = self.lru_head;
        if (self.lru_head) |h| {
            h.prev = node;
        } else {
            self.lru_tail = node;
        }
        self.lru_head = node;
    }

    fn touchLocked(self: *CompiledGrammarCache, node: *CacheNode) void {
        if (self.lru_head == node) return;
        self.unlinkNodeLocked(node);
        self.pushFrontLocked(node);
    }

    fn compilePayload(self: *CompiledGrammarCache, spec: req_mod.ParsedGrammarSpec) !CachedPayload {
        switch (spec) {
            .none => return error.NoGrammarSpec,
            .regex => |pat| {
                var compiled = try rx_mod.CompiledRegex.compile(self.allocator, pat);
                errdefer compiled.deinit();
                const shared = try rx_mod.SharedCompiledRegex.create(self.allocator, compiled);
                return .{ .regex = shared };
            },
            .json_object => {
                var g = try schema_mod.compileJsonObject(self.allocator);
                errdefer g.deinit();
                const shared = try cfg_mod.SharedCompiledGrammar.create(self.allocator, g);
                return .{ .cfg = shared };
            },
            .json_schema => |js| {
                var g = try schema_mod.compileJsonSchema(self.allocator, js.schema_json);
                errdefer g.deinit();
                const shared = try cfg_mod.SharedCompiledGrammar.create(self.allocator, g);
                return .{ .cfg = shared };
            },
            .cfg_lark => |src| {
                var g = try cfg_mod.compileLark(self.allocator, src);
                errdefer g.deinit();
                const shared = try cfg_mod.SharedCompiledGrammar.create(self.allocator, g);
                return .{ .cfg = shared };
            },
            .cfg_gbnf => |src| {
                var g = try cfg_mod.compileGbnf(self.allocator, src);
                errdefer g.deinit();
                const shared = try cfg_mod.SharedCompiledGrammar.create(self.allocator, g);
                return .{ .cfg = shared };
            },
        }
    }

    /// Returns a ready-to-register `AnyGrammarEvaluator` backed by a cached,
    /// reference-counted compiled regex or CFG plus its warmed shared mask cache.
    pub fn createEvaluator(
        self: *CompiledGrammarCache,
        allocator: std.mem.Allocator,
        spec: req_mod.ParsedGrammarSpec,
        vocab_fingerprint: u64,
    ) !AnyGrammarEvaluator {
        if (spec == .none) return error.NoGrammarSpec;
        const key = computeSpecKey(spec, vocab_fingerprint);

        if (self.max_entries > 0) {
            var hit_payload: ?CachedPayload = null;
            {
                self.mu.lock();
                defer self.mu.unlock();
                if (self.map.get(key)) |node| {
                    self.touchLocked(node);
                    self.hits += 1;
                    node.payload.acquire();
                    hit_payload = node.payload;
                }
            }
            if (hit_payload) |payload| {
                defer payload.release();
                return try payload.instantiateEvaluator(allocator);
            }
        }

        // Compile outside cache mutex so concurrent misses never block each other.
        const compiled = try self.compilePayload(spec);
        defer compiled.release();

        if (self.max_entries == 0) {
            {
                self.mu.lock();
                self.misses += 1;
                self.mu.unlock();
            }
            return try compiled.instantiateEvaluator(allocator);
        }

        const new_node = try self.allocator.create(CacheNode);
        var owns_node = true;
        errdefer if (owns_node) self.allocator.destroy(new_node);

        var evicted_node: ?*CacheNode = null;
        var raced_payload: ?CachedPayload = null;

        {
            self.mu.lock();
            defer self.mu.unlock();
            if (self.map.get(key)) |existing| {
                self.touchLocked(existing);
                self.hits += 1;
                existing.payload.acquire();
                raced_payload = existing.payload;
            } else {
                try self.map.ensureUnusedCapacity(self.allocator, 1);
                if (self.entry_count >= self.max_entries) {
                    if (self.lru_tail) |victim| {
                        self.unlinkNodeLocked(victim);
                        _ = self.map.remove(victim.key);
                        self.entry_count -= 1;
                        self.evictions += 1;
                        evicted_node = victim;
                    }
                }
                compiled.acquire();
                new_node.* = .{
                    .key = key,
                    .payload = compiled,
                };
                self.map.putAssumeCapacity(key, new_node);
                self.pushFrontLocked(new_node);
                self.entry_count += 1;
                self.misses += 1;
                owns_node = false;
            }
        }

        if (evicted_node) |victim| {
            victim.payload.release();
            self.allocator.destroy(victim);
        }

        if (raced_payload) |winner| {
            self.allocator.destroy(new_node);
            owns_node = false;
            defer winner.release();
            return try winner.instantiateEvaluator(allocator);
        }

        return try compiled.instantiateEvaluator(allocator);
    }
};

// =============================================================================
// 3. Frame-Local Bitmask Deduplication Table (O(1) Reset & O(1) Lane Rollback)
// =============================================================================

const MaskDedupTable = struct {
    allocator: std.mem.Allocator,
    bucket_head: []i32 = &.{},
    bucket_gen: []u32 = &.{},
    entry_hash: []u64 = &.{},
    entry_next: []i32 = &.{},
    entry_bucket: []u32 = &.{},
    bucket_mask: usize = 0,
    gen: u32 = 0,

    fn deinit(self: *MaskDedupTable) void {
        if (self.bucket_head.len > 0) self.allocator.free(self.bucket_head);
        if (self.bucket_gen.len > 0) self.allocator.free(self.bucket_gen);
        if (self.entry_hash.len > 0) self.allocator.free(self.entry_hash);
        if (self.entry_next.len > 0) self.allocator.free(self.entry_next);
        if (self.entry_bucket.len > 0) self.allocator.free(self.entry_bucket);
        self.* = .{ .allocator = self.allocator };
    }

    fn ensureCapacity(self: *MaskDedupTable, max_compact_rows: usize) !void {
        if (max_compact_rows <= self.entry_hash.len and self.bucket_head.len > 0) return;
        const cap = @max(max_compact_rows, 16);
        const nb = std.math.ceilPowerOfTwo(usize, cap * 2) catch cap * 2;

        const new_head = try self.allocator.alloc(i32, nb);
        errdefer self.allocator.free(new_head);
        const new_gen = try self.allocator.alloc(u32, nb);
        errdefer self.allocator.free(new_gen);
        @memset(new_gen, 0);

        const new_hash = try self.allocator.alloc(u64, cap);
        errdefer self.allocator.free(new_hash);
        const new_next = try self.allocator.alloc(i32, cap);
        errdefer self.allocator.free(new_next);
        const new_bucket = try self.allocator.alloc(u32, cap);
        errdefer self.allocator.free(new_bucket);

        self.deinit();
        self.bucket_head = new_head;
        self.bucket_gen = new_gen;
        self.entry_hash = new_hash;
        self.entry_next = new_next;
        self.entry_bucket = new_bucket;
        self.bucket_mask = nb - 1;
        self.gen = 0;
    }

    fn resetFrame(self: *MaskDedupTable) void {
        self.gen +%= 1;
        if (self.gen == 0) {
            @memset(self.bucket_gen, 0);
            self.gen = 1;
        }
    }

    fn findDuplicate(
        self: *const MaskDedupTable,
        hash: u64,
        candidate: []const u32,
        masks_base: [*]const u32,
        mask_words: usize,
    ) ?u32 {
        if (self.bucket_head.len == 0) return null;
        const b = @as(usize, @truncate(hash)) & self.bucket_mask;
        if (self.bucket_gen[b] != self.gen) return null;
        var cur = self.bucket_head[b];
        while (cur >= 0) {
            const idx: usize = @intCast(cur);
            if (self.entry_hash[idx] == hash) {
                const row_ptr = masks_base + idx * mask_words;
                if (std.mem.eql(u32, row_ptr[0..mask_words], candidate[0..mask_words])) {
                    return @intCast(idx);
                }
            }
            cur = self.entry_next[idx];
        }
        return null;
    }

    fn insert(self: *MaskDedupTable, compact_idx: u32, hash: u64) void {
        const b = @as(usize, @truncate(hash)) & self.bucket_mask;
        const prev: i32 = if (self.bucket_gen[b] == self.gen) self.bucket_head[b] else -1;
        self.bucket_gen[b] = self.gen;
        self.bucket_head[b] = @intCast(compact_idx);
        self.entry_hash[compact_idx] = hash;
        self.entry_next[compact_idx] = prev;
        self.entry_bucket[compact_idx] = @intCast(b);
    }

    /// Reverts entries `[rollback_to .. cur_used)` in strict LIFO order.
    fn rollback(self: *MaskDedupTable, rollback_to: u32, cur_used: u32) void {
        var i = cur_used;
        while (i > rollback_to) {
            i -= 1;
            const b = self.entry_bucket[i];
            if (self.bucket_gen[b] == self.gen and self.bucket_head[b] == @as(i32, @intCast(i))) {
                self.bucket_head[b] = self.entry_next[i];
            }
        }
    }
};

// =============================================================================
// 4. AsyncGrammarWorker — Dedicated MappedHost Background Thread
// =============================================================================

const SlotEntry = struct {
    generation: u64,
    applied_commit_seq: u64 = 0,
    finished: bool = false,
    deadlocked: bool = false,
    eval: AnyGrammarEvaluator,
};

const SyncMaskReq = struct {
    slot_id: u32,
    generation: u64,
    logits: []f32,
    allowed_count: u32 = 0,
    ok: bool = false,
    done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

const SyncAdvanceReq = struct {
    slot_id: u32,
    generation: u64,
    token_id: i32,
    outcome: StepOutcome = .invalid,
    ok: bool = false,
    done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

const SyncForcedRunReq = struct {
    slot_id: u32,
    generation: u64,
    max_run: usize = DEFAULT_HYPER_GRAMMAR_MAX_RUN,
    commit_if_terminal: bool = false,
    result: ForcedRunResult = .{},
    ok: bool = false,
    done: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

const ControlCmd = union(enum) {
    register: struct {
        slot_id: u32,
        generation: u64,
        eval: AnyGrammarEvaluator,
    },
    unregister: struct {
        slot_id: u32,
        generation: u64,
    },
    move: struct {
        dst_slot: u32,
        src_slot: u32,
        generation: u64,
    },
    confirm_committed: struct {
        slot_id: u32,
        generation: u64,
        commit_seq: u64,
        tokens: [NEUTR_GM_MAX_COMMIT_TOKS]i32,
        count: u32,
    },
    mask_logits_sync: *SyncMaskReq,
    advance_direct_sync: *SyncAdvanceReq,
    probe_forced_run_sync: *SyncForcedRunReq,
};

pub const AsyncGrammarWorker = struct {
    allocator: std.mem.Allocator,
    arena_ptr: [*]u8,
    arena_len: usize,
    vocab: *const TokenVocabView,

    // Thread-safe control queue (producer: host scheduler / HTTP workers; consumer: worker thread)
    cmd_mu: std.Thread.Mutex = .{},
    cmd_queue: std.ArrayListUnmanaged(ControlCmd) = .{},
    pending_cmds: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    // Worker-owned state (touched exclusively by worker thread once started, or during deinit after join)
    slots: std.AutoHashMapUnmanaged(u32, SlotEntry) = .{},
    active_slot_count: std.atomic.Value(i32) = std.atomic.Value(i32).init(0),
    scratch_mask: []u32 = &.{},
    shadow_masks: []u32 = &.{},
    dedup: MaskDedupTable,
    state_key_dedup_hits: u64 = 0,

    // Hyper-Grammar zero-byte singleton sentinel toggle (default OFF; opt-in via
    // `NEUTR_HYPER_GRAMMAR_SINGLETON=1` or `setSingletonSentinelEnabled(true)`)
    // and lock-free telemetry counters.
    singleton_sentinel_enabled: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    hyper_grammar_forced_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    hyper_grammar_singleton_sentinels: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    hyper_grammar_terminal_emits: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),

    // Thread lifecycle atomics
    stop_requested: bool = false,
    worker_started: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    thread: ?std.Thread = null,
    last_epoch: u64 = 0,

    pub const InitError = error{
        InvalidMailboxArena,
        OutOfMemory,
    };

    pub fn init(
        allocator: std.mem.Allocator,
        arena_ptr: [*]u8,
        arena_len: usize,
        vocab: *const TokenVocabView,
    ) InitError!AsyncGrammarWorker {
        if (arena_len < @sizeOf(NeutrGmHeader)) return error.InvalidMailboxArena;
        if ((@intFromPtr(arena_ptr) % @alignOf(NeutrGmHeader)) != 0) return error.InvalidMailboxArena;

        const scratch_mask = try allocator.alloc(u32, @max(vocab.bitmap_words, 1));
        errdefer allocator.free(scratch_mask);

        var shadow_masks: []u32 = &.{};
        const hdr: *const NeutrGmHeader = @ptrCast(@alignCast(arena_ptr));
        if (hdr.magic == NEUTR_GM_MAGIC and hdr.version == NEUTR_GM_VERSION and
            hdr.max_compact_rows > 0 and hdr.mask_words > 0)
        {
            const mc: usize = @intCast(hdr.max_compact_rows);
            const mw: usize = @intCast(hdr.mask_words);
            if (std.math.mul(usize, mc, mw)) |need_words| {
                if (need_words <= arena_len / @sizeOf(u32)) {
                    shadow_masks = try allocator.alloc(u32, need_words);
                }
            } else |_| {}
        }
        errdefer if (shadow_masks.len > 0) allocator.free(shadow_masks);

        return .{
            .allocator = allocator,
            .arena_ptr = arena_ptr,
            .arena_len = arena_len,
            .vocab = vocab,
            .scratch_mask = scratch_mask,
            .shadow_masks = shadow_masks,
            .dedup = .{ .allocator = allocator },
            .singleton_sentinel_enabled = std.atomic.Value(bool).init(
                http_common.envBool("NEUTR_HYPER_GRAMMAR_SINGLETON", false),
            ),
        };
    }

    pub fn deinit(self: *AsyncGrammarWorker) void {
        self.stop();

        self.cmd_mu.lock();
        for (self.cmd_queue.items) |*cmd| {
            switch (cmd.*) {
                .register => |*r| r.eval.deinit(self.allocator),
                .mask_logits_sync => |req| {
                    req.ok = false;
                    req.done.store(1, .release);
                },
                .advance_direct_sync => |req| {
                    req.ok = false;
                    req.done.store(1, .release);
                },
                .probe_forced_run_sync => |req| {
                    req.ok = false;
                    req.done.store(1, .release);
                },
                else => {},
            }
        }
        self.cmd_queue.deinit(self.allocator);
        self.pending_cmds.store(0, .release);
        self.cmd_mu.unlock();

        var it = self.slots.valueIterator();
        while (it.next()) |entry| {
            entry.eval.deinit(self.allocator);
        }
        self.slots.deinit(self.allocator);
        self.active_slot_count.store(0, .release);

        if (self.scratch_mask.len > 0) self.allocator.free(self.scratch_mask);
        if (self.shadow_masks.len > 0) self.allocator.free(self.shadow_masks);
        self.dedup.deinit();
    }

    inline fn header(self: *const AsyncGrammarWorker) *NeutrGmHeader {
        return @ptrCast(@alignCast(self.arena_ptr));
    }

    // -------------------------------------------------------------------------
    // Public Host Control Queue API (Thread-Safe)
    // -------------------------------------------------------------------------

    pub fn registerSlot(
        self: *AsyncGrammarWorker,
        slot_id: u32,
        generation: u64,
        eval: AnyGrammarEvaluator,
    ) !void {
        self.cmd_mu.lock();
        defer self.cmd_mu.unlock();
        try self.cmd_queue.append(self.allocator, .{ .register = .{
            .slot_id = slot_id,
            .generation = generation,
            .eval = eval,
        } });
        _ = self.pending_cmds.fetchAdd(1, .release);
    }

    pub fn unregisterSlot(self: *AsyncGrammarWorker, slot_id: u32, generation: u64) !void {
        self.cmd_mu.lock();
        defer self.cmd_mu.unlock();
        try self.cmd_queue.append(self.allocator, .{ .unregister = .{
            .slot_id = slot_id,
            .generation = generation,
        } });
        _ = self.pending_cmds.fetchAdd(1, .release);
    }

    pub fn moveSlot(self: *AsyncGrammarWorker, dst_slot: u32, src_slot: u32, generation: u64) !void {
        self.cmd_mu.lock();
        defer self.cmd_mu.unlock();
        try self.cmd_queue.append(self.allocator, .{ .move = .{
            .dst_slot = dst_slot,
            .src_slot = src_slot,
            .generation = generation,
        } });
        _ = self.pending_cmds.fetchAdd(1, .release);
    }

    pub fn confirmCommitted(
        self: *AsyncGrammarWorker,
        slot_id: u32,
        generation: u64,
        commit_seq: u64,
        tokens: []const i32,
    ) !void {
        const n = @min(tokens.len, NEUTR_GM_MAX_COMMIT_TOKS);
        var buf = [_]i32{0} ** NEUTR_GM_MAX_COMMIT_TOKS;
        if (n > 0) @memcpy(buf[0..n], tokens[0..n]);

        self.cmd_mu.lock();
        defer self.cmd_mu.unlock();
        try self.cmd_queue.append(self.allocator, .{ .confirm_committed = .{
            .slot_id = slot_id,
            .generation = generation,
            .commit_seq = commit_seq,
            .tokens = buf,
            .count = @intCast(n),
        } });
        _ = self.pending_cmds.fetchAdd(1, .release);
    }

    fn waitSyncReq(self: *const AsyncGrammarWorker, done_flag: *std.atomic.Value(u32)) bool {
        const hdr = self.header();
        const deadline_ns: i128 = std.time.nanoTimestamp() + @as(i128, 10 * std.time.ns_per_s);
        var spin: u32 = 0;
        while (done_flag.load(.acquire) == 0) {
            if (@atomicLoad(bool, &self.stop_requested, .acquire) or loadAcquireU32(&hdr.host_abort) != 0) {
                return false;
            }
            if (spin < 4096) {
                std.atomic.spinLoopHint();
                spin += 1;
            } else if (spin < 8192) {
                std.Thread.yield() catch {};
                spin += 1;
            } else {
                if (std.time.nanoTimestamp() >= deadline_ns) return false;
                std.time.sleep(20 * std.time.ns_per_us);
            }
        }
        return true;
    }

    /// Synchronously masks `logits` in-place using the current committed grammar state of
    /// `(slot_id, generation)` on the owning worker thread (used for token-0 prefill masking
    /// on paths that do not publish a mailbox frame during prefill). Returns the number of
    /// allowed tokens (> 0) or fails closed with an error.
    pub fn maskLogitsSync(
        self: *AsyncGrammarWorker,
        slot_id: u32,
        generation: u64,
        logits: []f32,
    ) !u32 {
        if (logits.len == 0) return error.InvalidLogits;
        const hdr = self.header();
        if (@atomicLoad(bool, &self.stop_requested, .acquire) or loadAcquireU32(&hdr.host_abort) != 0) {
            return error.WorkerStopped;
        }
        var req = SyncMaskReq{
            .slot_id = slot_id,
            .generation = generation,
            .logits = logits,
        };
        {
            self.cmd_mu.lock();
            defer self.cmd_mu.unlock();
            try self.cmd_queue.append(self.allocator, .{ .mask_logits_sync = &req });
            _ = self.pending_cmds.fetchAdd(1, .release);
        }
        if (self.thread == null) {
            _ = self.drainControlQueue();
        } else if (!self.waitSyncReq(&req.done)) {
            return error.WorkerTimeout;
        }
        if (!req.ok or req.allowed_count == 0) return error.GrammarDeadlocked;
        return req.allowed_count;
    }

    /// Synchronously advances the committed evaluator state of `(slot_id, generation)` by a
    /// single token emitted before decode starts (token 0), without bumping `applied_commit_seq`
    /// so the GPU's first decode round (`commit_seq >= 1`) still applies its carryover cleanly.
    pub fn advanceDirectSync(
        self: *AsyncGrammarWorker,
        slot_id: u32,
        generation: u64,
        token_id: i32,
    ) !StepOutcome {
        const hdr = self.header();
        if (@atomicLoad(bool, &self.stop_requested, .acquire) or loadAcquireU32(&hdr.host_abort) != 0) {
            return error.WorkerStopped;
        }
        var req = SyncAdvanceReq{
            .slot_id = slot_id,
            .generation = generation,
            .token_id = token_id,
        };
        {
            self.cmd_mu.lock();
            defer self.cmd_mu.unlock();
            try self.cmd_queue.append(self.allocator, .{ .advance_direct_sync = &req });
            _ = self.pending_cmds.fetchAdd(1, .release);
        }
        if (self.thread == null) {
            _ = self.drainControlQueue();
        } else if (!self.waitSyncReq(&req.done)) {
            return error.WorkerTimeout;
        }
        if (!req.ok) return error.SlotNotFound;
        return req.outcome;
    }

    /// Enables or disables zero-byte Hyper-Grammar singleton sentinel emission
    /// (`row_idx = -(3 + forced_tok_id)` instead of writing a 1-hot bitmask).
    pub fn setSingletonSentinelEnabled(self: *AsyncGrammarWorker, enabled: bool) void {
        self.singleton_sentinel_enabled.store(enabled, .release);
    }

    pub fn isSingletonSentinelEnabled(self: *const AsyncGrammarWorker) bool {
        return self.singleton_sentinel_enabled.load(.acquire);
    }

    /// Lock-free snapshot of Hyper-Grammar forced-run and singleton sentinel telemetry.
    pub fn readHyperGrammarTelemetry(self: *const AsyncGrammarWorker) HyperGrammarTelemetry {
        return .{
            .hyper_grammar_forced_tokens = self.hyper_grammar_forced_tokens.load(.monotonic),
            .hyper_grammar_singleton_sentinels = self.hyper_grammar_singleton_sentinels.load(.monotonic),
            .hyper_grammar_terminal_emits = self.hyper_grammar_terminal_emits.load(.monotonic),
        };
    }

    /// Synchronously unrolls the maximal deterministic forced-token run (`allowed == 1`,
    /// bounded by `max_run <= 63`) from the current committed state of `(slot_id, generation)`.
    ///
    /// When `commit_if_terminal == true` and the run reaches terminal acceptance / EOS,
    /// commits the forced suffix on the worker thread so the caller can emit it immediately
    /// (`0 ms` GPU verify) without a round-trip.
    pub fn probeForcedRunSync(
        self: *AsyncGrammarWorker,
        slot_id: u32,
        generation: u64,
        max_run: usize,
        commit_if_terminal: bool,
    ) !ForcedRunResult {
        const hdr = self.header();
        if (@atomicLoad(bool, &self.stop_requested, .acquire) or loadAcquireU32(&hdr.host_abort) != 0) {
            return error.WorkerStopped;
        }
        var req = SyncForcedRunReq{
            .slot_id = slot_id,
            .generation = generation,
            .max_run = @min(max_run, MAX_HYPER_GRAMMAR_RUN),
            .commit_if_terminal = commit_if_terminal,
        };
        {
            self.cmd_mu.lock();
            defer self.cmd_mu.unlock();
            try self.cmd_queue.append(self.allocator, .{ .probe_forced_run_sync = &req });
            _ = self.pending_cmds.fetchAdd(1, .release);
        }
        if (self.thread == null) {
            _ = self.drainControlQueue();
        } else if (!self.waitSyncReq(&req.done)) {
            return error.WorkerTimeout;
        }
        if (!req.ok) return error.SlotNotFound;
        return req.result;
    }

    pub fn shutdown(self: *AsyncGrammarWorker) void {
        @atomicStore(bool, &self.stop_requested, true, .release);
    }

    /// Lock-free telemetry snapshot matching `neutr_grammar::host_read_stats` byte-for-byte.
    pub fn readStatsPod(self: *const AsyncGrammarWorker) NeutrGmStatsPod {
        const hdr = self.header();
        if (hdr.magic != NEUTR_GM_MAGIC or hdr.version != NEUTR_GM_VERSION) {
            return .{};
        }
        c2cAcquireFence();
        return .{
            .initialized = 1,
            .active_slots = self.active_slot_count.load(.acquire),
            .last_fail_closed = @intCast(@atomicLoad(u32, &hdr.gpu_last_fail_closed, .monotonic)),
            .max_compact_rows = hdr.max_compact_rows,
            .req_epoch = loadAcquireU64(&hdr.req_epoch),
            .resp_epoch = loadAcquireU64(&hdr.resp_epoch),
            .gpu_wait_hits = @atomicLoad(u64, &hdr.gpu_wait_hits, .monotonic),
            .gpu_wait_stalls = @atomicLoad(u64, &hdr.gpu_wait_stalls, .monotonic),
            .gpu_timeouts = @atomicLoad(u64, &hdr.gpu_timeouts, .monotonic),
            .gpu_wait_ns_total = @atomicLoad(u64, &hdr.gpu_wait_ns_total, .monotonic),
        };
    }

    // -------------------------------------------------------------------------
    // Thread Start / Stop
    // -------------------------------------------------------------------------

    pub fn start(self: *AsyncGrammarWorker) !void {
        if (self.thread != null) return;
        const hdr = self.header();
        self.last_epoch = loadAcquireU64(&hdr.resp_epoch);
        @atomicStore(bool, &self.stop_requested, false, .release);
        self.worker_started.store(false, .release);
        storeReleaseU32(&hdr.host_abort, 0);
        storeReleaseU32(&hdr.host_worker_alive, 0);

        self.thread = try std.Thread.spawn(.{}, workerMain, .{self});
        while (!self.worker_started.load(.acquire) and
            !@atomicLoad(bool, &self.stop_requested, .acquire) and
            loadAcquireU32(&hdr.host_abort) == 0)
        {
            std.Thread.yield() catch {};
        }
    }

    pub fn stop(self: *AsyncGrammarWorker) void {
        @atomicStore(bool, &self.stop_requested, true, .release);
        if (self.thread) |th| {
            th.join();
            self.thread = null;
        } else {
            const hdr = self.header();
            storeReleaseU32(&hdr.host_worker_alive, 0);
        }
    }

    // -------------------------------------------------------------------------
    // Worker Main Loop (Active 25 ms Hot Spin -> Adaptive Yield -> 10 us Sleep)
    // -------------------------------------------------------------------------

    const ACTIVE_HOT_SPIN_NS: i128 = 25 * std.time.ns_per_ms;

    fn workerMain(self: *AsyncGrammarWorker) void {
        if (comptime builtin.os.tag == .linux) {
            const PR_SET_TIMERSLACK: i32 = 29;
            _ = std.os.linux.prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0);
        }

        const hdr = self.header();
        storeReleaseU32(&hdr.host_worker_alive, 1);
        self.worker_started.store(true, .release);

        var last_work_ns: i128 = std.time.nanoTimestamp();
        var in_hot_window: bool = false;
        var hot_spin_iters: u32 = 0;
        var spin_count: u32 = 0;

        while (!@atomicLoad(bool, &self.stop_requested, .acquire) and
            loadAcquireU32(&hdr.host_abort) == 0)
        {
            if (self.drainControlQueue() and self.active_slot_count.load(.monotonic) > 0) {
                last_work_ns = std.time.nanoTimestamp();
                in_hot_window = true;
                hot_spin_iters = 0;
                spin_count = 0;
            }

            const req_ep = loadAcquireU64(&hdr.req_epoch);
            if (req_ep > self.last_epoch) {
                // Drain again after acquire barrier so commands posted right before publish are visible
                _ = self.drainControlQueue();
                self.evaluateFrame(req_ep);
                self.last_epoch = req_ep;
                last_work_ns = std.time.nanoTimestamp();
                in_hot_window = (self.active_slot_count.load(.monotonic) > 0);
                hot_spin_iters = 0;
                spin_count = 0;
                continue;
            }

            if (in_hot_window and self.active_slot_count.load(.monotonic) > 0) {
                std.atomic.spinLoopHint();
                hot_spin_iters +%= 1;
                if ((hot_spin_iters & 255) == 0 and
                    (std.time.nanoTimestamp() - last_work_ns) >= ACTIVE_HOT_SPIN_NS)
                {
                    in_hot_window = false;
                    spin_count = 1024;
                }
                continue;
            }
            in_hot_window = false;

            if (spin_count < 1024) {
                std.atomic.spinLoopHint();
                spin_count += 1;
            } else if (spin_count < 1024 + 4096) {
                std.Thread.yield() catch {};
                spin_count += 1;
            } else {
                std.time.sleep(10 * std.time.ns_per_us);
            }
        }

        // Clean abort publish so any GPU waiter exits immediately fail-closed
        _ = self.drainControlQueue();
        storeReleaseU32(&hdr.host_abort, 1);
        storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_ABORT);
        const cur_resp = loadAcquireU64(&hdr.resp_epoch);
        const cur_req = loadAcquireU64(&hdr.req_epoch);
        storeReleaseU64(&hdr.resp_epoch, @max(cur_resp, cur_req));
        storeReleaseU32(&hdr.host_worker_alive, 0);
    }

    fn drainControlQueue(self: *AsyncGrammarWorker) bool {
        if (self.pending_cmds.load(.acquire) == 0) return false;
        var local_cmds = std.ArrayListUnmanaged(ControlCmd){};
        {
            self.cmd_mu.lock();
            if (self.cmd_queue.items.len > 0) {
                local_cmds = self.cmd_queue;
                self.cmd_queue = .{};
            }
            self.pending_cmds.store(0, .release);
            self.cmd_mu.unlock();
        }
        if (local_cmds.items.len == 0) return false;
        defer local_cmds.deinit(self.allocator);

        for (local_cmds.items) |*cmd| {
            switch (cmd.*) {
                .register => |*r| {
                    if (self.slots.fetchRemove(r.slot_id)) |old| {
                        var old_eval = old.value.eval;
                        old_eval.deinit(self.allocator);
                    }
                    self.slots.put(self.allocator, r.slot_id, .{
                        .generation = r.generation,
                        .applied_commit_seq = 0,
                        .finished = false,
                        .deadlocked = false,
                        .eval = r.eval,
                    }) catch {
                        r.eval.deinit(self.allocator);
                    };
                },
                .unregister => |u| {
                    if (self.slots.get(u.slot_id)) |existing| {
                        if (u.generation == 0 or existing.generation == u.generation) {
                            if (self.slots.fetchRemove(u.slot_id)) |removed| {
                                var ev = removed.value.eval;
                                ev.deinit(self.allocator);
                            }
                        }
                    }
                },
                .move => |m| {
                    if (m.dst_slot == m.src_slot) continue;
                    if (self.slots.get(m.src_slot)) |src_entry| {
                        if (m.generation == 0 or src_entry.generation == m.generation) {
                            const moved = self.slots.fetchRemove(m.src_slot).?.value;
                            if (self.slots.fetchRemove(m.dst_slot)) |old_dst| {
                                var old_ev = old_dst.value.eval;
                                old_ev.deinit(self.allocator);
                            }
                            self.slots.put(self.allocator, m.dst_slot, moved) catch {
                                var ev = moved.eval;
                                ev.deinit(self.allocator);
                            };
                        }
                    }
                },
                .confirm_committed => |cc| {
                    if (self.slots.getPtr(cc.slot_id)) |entry| {
                        if (entry.generation == cc.generation and cc.commit_seq > entry.applied_commit_seq) {
                            self.applyCommittedCarryover(entry, cc.tokens[0..cc.count]);
                            entry.applied_commit_seq = cc.commit_seq;
                        }
                    }
                },
                .mask_logits_sync => |req| {
                    var allowed: u32 = 0;
                    var ok = false;
                    if (self.slots.getPtr(req.slot_id)) |entry| {
                        if (entry.generation == req.generation and !entry.deadlocked and !entry.finished) {
                            const bw = self.vocab.bitmap_words;
                            if (self.scratch_mask.len >= bw) {
                                const mask_slice = self.scratch_mask[0..bw];
                                const filled_ok = blk_fill: {
                                    switch (entry.eval) {
                                        .regex => |*r| {
                                            const cur = r.cloneCursor();
                                            const res = r.fillMaskForCursorHashed(cur, self.vocab, mask_slice) catch break :blk_fill false;
                                            if (res.allowed_count == 0) break :blk_fill false;
                                            break :blk_fill true;
                                        },
                                        .cfg => |*c| {
                                            const cur = c.cloneCursor();
                                            const res = c.fillMaskForCursorHashed(cur, self.vocab, mask_slice) catch break :blk_fill false;
                                            if (res.allowed_count == 0) break :blk_fill false;
                                            break :blk_fill true;
                                        },
                                        .custom => |cu| {
                                            const cnt = cu.vtable.fill_mask_fn(cu.ctx, self.vocab, mask_slice) catch break :blk_fill false;
                                            if (cnt == 0) break :blk_fill false;
                                            break :blk_fill true;
                                        },
                                    }
                                };
                                if (filled_ok) {
                                    const n_vocab = @min(req.logits.len, self.vocab.vocab_size);
                                    for (0..n_vocab) |v| {
                                        const word = mask_slice[v >> 5];
                                        const bit: u5 = @intCast(v & 31);
                                        if (((word >> bit) & 1) == 0) {
                                            req.logits[v] = -std.math.inf(f32);
                                        } else {
                                            allowed += 1;
                                        }
                                    }
                                    for (n_vocab..req.logits.len) |v| {
                                        req.logits[v] = -std.math.inf(f32);
                                    }
                                    ok = (allowed > 0);
                                }
                            }
                        }
                    }
                    req.allowed_count = allowed;
                    req.ok = ok;
                    req.done.store(1, .release);
                },
                .advance_direct_sync => |req| {
                    var ok = false;
                    var out_outcome: StepOutcome = .invalid;
                    if (self.slots.getPtr(req.slot_id)) |entry| {
                        if (entry.generation == req.generation and !entry.deadlocked and !entry.finished) {
                            const outcome = entry.eval.advanceCommitted(self.vocab, req.token_id) catch .invalid;
                            out_outcome = outcome;
                            switch (outcome) {
                                .advanced => {},
                                .finished => entry.finished = true,
                                .invalid => entry.deadlocked = true,
                            }
                            ok = true;
                        }
                    }
                    req.outcome = out_outcome;
                    req.ok = ok;
                    req.done.store(1, .release);
                },
                .probe_forced_run_sync => |req| {
                    var ok = false;
                    var run_res = ForcedRunResult{};
                    if (self.slots.getPtr(req.slot_id)) |entry| {
                        if (entry.generation == req.generation and !entry.deadlocked and !entry.finished) {
                            const bw = self.vocab.bitmap_words;
                            if (self.scratch_mask.len >= bw) {
                                if (entry.eval.unrollForcedRun(self.allocator, self.vocab, req.max_run, self.scratch_mask[0..bw])) |unrolled| {
                                    run_res = unrolled;
                                    if (run_res.len > 0) {
                                        _ = self.hyper_grammar_forced_tokens.fetchAdd(@intCast(run_res.len), .monotonic);
                                    }
                                    if (req.commit_if_terminal and run_res.is_terminal and run_res.len > 0) {
                                        self.applyCommittedCarryover(entry, run_res.slice());
                                        entry.finished = true;
                                        _ = self.hyper_grammar_terminal_emits.fetchAdd(1, .monotonic);
                                    }
                                    ok = true;
                                } else |_| {}
                            }
                        }
                    }
                    req.result = run_res;
                    req.ok = ok;
                    req.done.store(1, .release);
                },
            }
        }
        self.active_slot_count.store(@intCast(self.slots.count()), .release);
        return true;
    }

    fn applyCommittedCarryover(self: *AsyncGrammarWorker, entry: *SlotEntry, tokens: []const i32) void {
        if (entry.deadlocked or entry.finished) return;
        for (tokens) |tid| {
            const outcome = entry.eval.advanceCommitted(self.vocab, tid) catch {
                entry.deadlocked = true;
                return;
            };
            switch (outcome) {
                .advanced => {},
                .finished => {
                    entry.finished = true;
                    return;
                },
                .invalid => {
                    entry.deadlocked = true;
                    return;
                },
            }
        }
    }

    // -------------------------------------------------------------------------
    // Double-Buffered Frame Evaluation (`frame = epoch & 1`)
    // -------------------------------------------------------------------------

    fn evaluateFrame(self: *AsyncGrammarWorker, epoch: u64) void {
        const t0 = std.time.nanoTimestamp();
        const hdr = self.header();

        const raw_vocab_size = hdr.vocab_size;
        const raw_mask_words = hdr.mask_words;
        const raw_max_packed = hdr.max_packed_rows;
        const raw_max_compact = hdr.max_compact_rows;
        const raw_lane_count = hdr.lane_count;
        const raw_packed_rows = hdr.packed_rows;
        const lanes_off: usize = hdr.lanes_offset;
        const row_idx_off: usize = hdr.row_index_offset;
        const masks_off: usize = hdr.masks_offset;
        const total_bytes: usize = hdr.total_bytes;

        const header_ok = blk: {
            if (hdr.magic != NEUTR_GM_MAGIC or hdr.version != NEUTR_GM_VERSION) break :blk false;
            if (total_bytes > self.arena_len or total_bytes < @sizeOf(NeutrGmHeader)) break :blk false;
            if (raw_vocab_size <= 0 or raw_mask_words <= 0 or raw_max_packed <= 0 or raw_max_compact <= 0) break :blk false;
            if (raw_lane_count < 0 or raw_lane_count > @as(i32, @intCast(NEUTR_GM_MAX_LANES))) break :blk false;
            if (raw_packed_rows < 0 or raw_packed_rows > raw_max_packed) break :blk false;

            const vs: usize = @intCast(raw_vocab_size);
            const mw: usize = @intCast(raw_mask_words);
            const mp: usize = @intCast(raw_max_packed);
            const mc: usize = @intCast(raw_max_compact);
            const lc: usize = @intCast(raw_lane_count);
            if (mw < self.vocab.bitmap_words or vs > mw * 32) break :blk false;

            if ((lanes_off % @alignOf(NeutrGmLaneReq)) != 0) break :blk false;
            if ((row_idx_off % @alignOf(i32)) != 0) break :blk false;
            if ((masks_off % @alignOf(u32)) != 0) break :blk false;

            const lanes_end = std.math.add(usize, lanes_off, lc * @sizeOf(NeutrGmLaneReq)) catch break :blk false;
            const row_idx_bytes = std.math.mul(usize, NEUTR_GM_STAGING_FRAMES * mp, @sizeOf(i32)) catch break :blk false;
            const row_idx_end = std.math.add(usize, row_idx_off, row_idx_bytes) catch break :blk false;
            const masks_per_frame = std.math.mul(usize, mc, mw * @sizeOf(u32)) catch break :blk false;
            const masks_bytes = std.math.mul(usize, NEUTR_GM_STAGING_FRAMES, masks_per_frame) catch break :blk false;
            const masks_end = std.math.add(usize, masks_off, masks_bytes) catch break :blk false;

            if (lanes_end > total_bytes or row_idx_end > total_bytes or masks_end > total_bytes) break :blk false;
            break :blk true;
        };

        if (!header_ok) {
            storeReleaseU32(&hdr.resp_used_compact_rows, 0);
            storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_MALFORM);
            storeReleaseU64(&hdr.resp_epoch, epoch);
            return;
        }

        const mask_words: usize = @intCast(raw_mask_words);
        const max_packed_rows: usize = @intCast(raw_max_packed);
        const max_compact_rows: usize = @intCast(raw_max_compact);
        const lane_count: usize = @intCast(raw_lane_count);
        const packed_rows: usize = @intCast(raw_packed_rows);
        const frame: usize = @intCast(epoch & 1);

        if (self.scratch_mask.len < mask_words) {
            const new_buf = self.allocator.alloc(u32, mask_words) catch {
                storeReleaseU32(&hdr.resp_used_compact_rows, 0);
                storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_MALFORM);
                storeReleaseU64(&hdr.resp_epoch, epoch);
                return;
            };
            self.allocator.free(self.scratch_mask);
            self.scratch_mask = new_buf;
        }
        const need_shadow_words = std.math.mul(usize, max_compact_rows, mask_words) catch {
            storeReleaseU32(&hdr.resp_used_compact_rows, 0);
            storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_MALFORM);
            storeReleaseU64(&hdr.resp_epoch, epoch);
            return;
        };
        if (self.shadow_masks.len < need_shadow_words) {
            const new_shadow = self.allocator.alloc(u32, need_shadow_words) catch {
                storeReleaseU32(&hdr.resp_used_compact_rows, 0);
                storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_MALFORM);
                storeReleaseU64(&hdr.resp_epoch, epoch);
                return;
            };
            if (self.shadow_masks.len > 0) self.allocator.free(self.shadow_masks);
            self.shadow_masks = new_shadow;
        }
        self.dedup.ensureCapacity(max_compact_rows) catch {
            storeReleaseU32(&hdr.resp_used_compact_rows, 0);
            storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_ERR_MALFORM);
            storeReleaseU64(&hdr.resp_epoch, epoch);
            return;
        };
        self.dedup.resetFrame();

        const lanes_ptr: [*]const NeutrGmLaneReq = @ptrCast(@alignCast(self.arena_ptr + lanes_off));
        const row_idx_base: [*]i32 = @ptrCast(@alignCast(self.arena_ptr + row_idx_off));
        const masks_base: [*]u32 = @ptrCast(@alignCast(self.arena_ptr + masks_off));

        // Write exclusively into the double-buffered staging frame `(epoch & 1)`
        const row_idx_ptr: [*]i32 = row_idx_base + frame * max_packed_rows;
        const masks_ptr: [*]u32 = masks_base + frame * max_compact_rows * mask_words;

        // Default unwritten rows in this frame to explicit fail-closed (-2)
        for (0..max_packed_rows) |ri| {
            row_idx_ptr[ri] = NEUTR_GM_MASK_FAIL_CLOSED;
        }

        // Per-lane wall-clock deadline isolates slow tenants before the GPU watchdog fires.
        const effective_timeout_ns: u64 = if (hdr.timeout_ns > 0) hdr.timeout_ns else NEUTR_GM_FALLBACK_TIMEOUT_NS;
        const per_lane_budget_ns: u64 = @min(
            @as(u64, 150 * std.time.ns_per_ms),
            @max(effective_timeout_ns / 2, 1),
        );

        var used_compact_rows: u32 = 0;

        for (0..lane_count) |li| {
            const lane = &lanes_ptr[li];
            if (lane.row_count <= 0) continue;
            if (lane.row_offset < 0) continue;
            const row_off: usize = @intCast(lane.row_offset);
            const row_cnt: usize = @intCast(lane.row_count);
            if (row_cnt > NEUTR_GM_MAX_PROPOSED_TOKS or row_off + row_cnt > packed_rows) {
                // Clamp fail-closed within bounds if partially valid
                if (row_off < max_packed_rows) {
                    const end = @min(row_off + row_cnt, max_packed_rows);
                    for (row_off..end) |r| row_idx_ptr[r] = NEUTR_GM_MASK_FAIL_CLOSED;
                }
                continue;
            }

            // Unconstrained lane -> write -1 so GPU skips mask load
            if ((lane.lane_flags & NEUTR_GM_LANE_CONSTRAINED) == 0) {
                for (0..row_cnt) |r| row_idx_ptr[row_off + r] = NEUTR_GM_MASK_UNCONSTRAINED;
                continue;
            }

            if (lane.slot_id < 0) {
                for (0..row_cnt) |r| row_idx_ptr[row_off + r] = NEUTR_GM_MASK_FAIL_CLOSED;
                continue;
            }
            const slot_key: u32 = @intCast(lane.slot_id);
            const entry = self.slots.getPtr(slot_key) orelse {
                for (0..row_cnt) |r| row_idx_ptr[row_off + r] = NEUTR_GM_MASK_FAIL_CLOSED;
                continue;
            };
            if (entry.generation != lane.generation) {
                for (0..row_cnt) |r| row_idx_ptr[row_off + r] = NEUTR_GM_MASK_FAIL_CLOSED;
                continue;
            }

            const lane_deadline_ns: i128 = std.time.nanoTimestamp() + @as(i128, per_lane_budget_ns);

            // 1. Idempotent carryover commit
            if (lane.commit_seq > entry.applied_commit_seq) {
                const raw_ec = @max(lane.emitted_count, 0);
                const ec: usize = @min(@as(usize, @intCast(raw_ec)), NEUTR_GM_MAX_COMMIT_TOKS);
                self.applyCommittedCarryover(entry, lane.emitted[0..ec]);
                entry.applied_commit_seq = lane.commit_seq;
            }

            if (entry.deadlocked or entry.finished) {
                for (0..row_cnt) |r| row_idx_ptr[row_off + r] = NEUTR_GM_MASK_FAIL_CLOSED;
                continue;
            }

            // 2. Evaluate speculative rows [0 .. row_cnt - 1] with per-lane overflow and deadline isolation.
            //    Per-lane errors, timeouts, or overflows mark only that lane's rows `-2` while keeping
            //    `resp_status = NEUTR_GM_STATUS_OK` so healthy peer lanes proceed unblocked.
            _ = self.evaluateLaneSpeculative(
                entry,
                lane,
                row_cnt,
                row_idx_ptr[row_off .. row_off + row_cnt],
                masks_ptr,
                mask_words,
                max_compact_rows,
                &used_compact_rows,
                lane_deadline_ns,
            );
        }

        const t1 = std.time.nanoTimestamp();
        const elapsed_ns: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;

        storeReleaseU32(&hdr.resp_used_compact_rows, used_compact_rows);
        storeReleaseU32(&hdr.resp_status, NEUTR_GM_STATUS_OK);
        storeReleaseU64(&hdr.host_eval_ns_last, elapsed_ns);
        const prev_frames = @atomicLoad(u64, &hdr.host_frames_total, .monotonic);
        storeReleaseU64(&hdr.host_frames_total, prev_frames + 1);
        storeReleaseU64(&hdr.resp_epoch, epoch);
    }

    const LaneOutcome = enum { ok, fail_closed, overflow, timeout };

    const StepSnapResult = union(enum) {
        advanced: SpecSnapshot,
        unreachable_tok,
        err,
    };

    fn evaluateLaneSpeculative(
        self: *AsyncGrammarWorker,
        entry: *SlotEntry,
        lane: *const NeutrGmLaneReq,
        row_cnt: usize,
        out_row_indices: []i32,
        masks_ptr: [*]u32,
        mask_words: usize,
        max_compact_rows: usize,
        used_compact_rows: *u32,
        lane_deadline_ns: i128,
    ) LaneOutcome {
        const lane_start_compact = used_compact_rows.*;
        const is_tree = (lane.lane_flags & NEUTR_GM_LANE_IS_TREE) != 0;

        var row_snaps: [NEUTR_GM_MAX_PROPOSED_TOKS]?SpecSnapshot = [_]?SpecSnapshot{null} ** NEUTR_GM_MAX_PROPOSED_TOKS;
        var row_reachable: [NEUTR_GM_MAX_PROPOSED_TOKS]bool = [_]bool{false} ** NEUTR_GM_MAX_PROPOSED_TOKS;
        var row_compact: [NEUTR_GM_MAX_PROPOSED_TOKS]i32 = [_]i32{NEUTR_GM_MASK_FAIL_CLOSED} ** NEUTR_GM_MAX_PROPOSED_TOKS;

        // Per-lane state-key dedup table (stack-allocated, max 64 entries) to bypass
        // mask materialization, hashing, and DMA writes on repeated states within a lane.
        const SeenState = struct { key: RowStateKey, compact_idx: i32 };
        var seen_states: [NEUTR_GM_MAX_PROPOSED_TOKS]SeenState = undefined;
        var seen_count: usize = 0;

        defer {
            for (0..row_cnt) |r| {
                if (row_snaps[r]) |snap| {
                    switch (snap) {
                        .custom => |ptr| {
                            if (r > 0) entry.eval.custom.vtable.deinit_fn(ptr, self.allocator);
                        },
                        else => {},
                    }
                }
            }
            if (entry.eval == .cfg) {
                entry.eval.cfg.rewindSpeculative();
            }
        }

        if (std.time.nanoTimestamp() >= lane_deadline_ns) {
            @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
            return .timeout;
        }

        // Row 0: committed state snapshot
        row_snaps[0] = switch (entry.eval) {
            .regex => |*r| .{ .regex = r.cloneCursor() },
            .cfg => |*c| .{ .cfg = c.cloneCursor() },
            .custom => |cu| .{ .custom = cu.ctx },
        };

        const row0_idx = self.materializeRowMask(
            &entry.eval,
            row_snaps[0].?,
            masks_ptr,
            mask_words,
            max_compact_rows,
            used_compact_rows,
        );
        switch (row0_idx) {
            .index => |idx| {
                row_compact[0] = idx;
                row_reachable[0] = true;
                if (snapshotStateKey(&entry.eval, row_snaps[0].?)) |k0| {
                    seen_states[0] = .{ .key = k0, .compact_idx = idx };
                    seen_count = 1;
                }
            },
            .empty_mask, .err => {
                self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                used_compact_rows.* = lane_start_compact;
                @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                return .fail_closed;
            },
            .overflow => {
                self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                used_compact_rows.* = lane_start_compact;
                @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                return .overflow;
            },
        }

        if (std.time.nanoTimestamp() >= lane_deadline_ns) {
            self.dedup.rollback(lane_start_compact, used_compact_rows.*);
            used_compact_rows.* = lane_start_compact;
            @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
            return .timeout;
        }

        // Speculative rows r = 1 .. row_cnt - 1
        for (1..row_cnt) |r| {
            if (std.time.nanoTimestamp() >= lane_deadline_ns) {
                self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                used_compact_rows.* = lane_start_compact;
                @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                return .timeout;
            }

            const parent: usize = if (is_tree) blk: {
                const p_raw = lane.tree_parent[r];
                if (p_raw < 0 or @as(usize, @intCast(p_raw)) >= r) {
                    row_reachable[r] = false;
                    row_compact[r] = NEUTR_GM_MASK_FAIL_CLOSED;
                    continue;
                }
                break :blk @intCast(p_raw);
            } else r - 1;

            // Propagate parent status: if parent was fail-closed (-2), all descendants receive -2;
            // if parent was genuinely unreachable, aliasing parent's valid mask is safe because
            // GPU verify rejects the invalid ancestor before reading row r.
            if (!row_reachable[parent]) {
                row_reachable[r] = false;
                row_compact[r] = row_compact[parent];
                continue;
            }

            const tok = lane.verify_toks[r];
            if (tok < 0 or self.vocab.isEosToken(@intCast(tok))) {
                row_reachable[r] = false;
                row_compact[r] = row_compact[parent];
                continue;
            }

            const next_snap = switch (self.stepSnapshot(&entry.eval, row_snaps[parent].?, tok)) {
                .advanced => |snap| snap,
                .unreachable_tok => {
                    row_reachable[r] = false;
                    row_compact[r] = row_compact[parent];
                    continue;
                },
                .err => {
                    // Runtime/OOM/state-limit error on a reachable child must fail closed;
                    // descendants inherit NEUTR_GM_MASK_FAIL_CLOSED via row_compact[r].
                    row_reachable[r] = false;
                    row_compact[r] = NEUTR_GM_MASK_FAIL_CLOSED;
                    continue;
                },
            };

            row_snaps[r] = next_snap;

            // Fast-path: reuse already-materialized compact index when an earlier
            // reachable row in this lane reached the exact same grammar state.
            const opt_key = snapshotStateKey(&entry.eval, next_snap);
            if (opt_key) |k| {
                var matched_idx: ?i32 = null;
                for (seen_states[0..seen_count]) |ss| {
                    if (ss.key.eql(k)) {
                        matched_idx = ss.compact_idx;
                        break;
                    }
                }
                if (matched_idx) |reuse_idx| {
                    row_compact[r] = reuse_idx;
                    row_reachable[r] = true;
                    self.state_key_dedup_hits += 1;
                    continue;
                }
            }

            if (std.time.nanoTimestamp() >= lane_deadline_ns) {
                self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                used_compact_rows.* = lane_start_compact;
                @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                return .timeout;
            }

            const res = self.materializeRowMask(
                &entry.eval,
                next_snap,
                masks_ptr,
                mask_words,
                max_compact_rows,
                used_compact_rows,
            );
            switch (res) {
                .index => |idx| {
                    row_compact[r] = idx;
                    row_reachable[r] = true;
                    if (opt_key) |k| {
                        if (seen_count < seen_states.len) {
                            seen_states[seen_count] = .{ .key = k, .compact_idx = idx };
                            seen_count += 1;
                        }
                    }
                },
                .empty_mask, .err => {
                    // Reachable child row failed mask materialization: must fail closed (-2),
                    // never alias parent's mask.
                    row_reachable[r] = false;
                    row_compact[r] = NEUTR_GM_MASK_FAIL_CLOSED;
                },
                .overflow => {
                    self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                    used_compact_rows.* = lane_start_compact;
                    @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                    return .overflow;
                },
            }

            if (std.time.nanoTimestamp() >= lane_deadline_ns) {
                self.dedup.rollback(lane_start_compact, used_compact_rows.*);
                used_compact_rows.* = lane_start_compact;
                @memset(out_row_indices, NEUTR_GM_MASK_FAIL_CLOSED);
                return .timeout;
            }
        }

        @memcpy(out_row_indices, row_compact[0..row_cnt]);
        return .ok;
    }

    fn stepSnapshot(
        self: *AsyncGrammarWorker,
        eval: *AnyGrammarEvaluator,
        parent: SpecSnapshot,
        tok_id: i32,
    ) StepSnapResult {
        switch (eval.*) {
            .regex => |*r| {
                const res = r.stepToken(parent.regex, self.vocab, tok_id) catch return .err;
                return switch (res) {
                    .advanced => |nc| .{ .advanced = .{ .regex = nc } },
                    .finished, .invalid => .unreachable_tok,
                };
            },
            .cfg => |*c| {
                const res = c.stepToken(parent.cfg, self.vocab, tok_id) catch return .err;
                return switch (res) {
                    .advanced => |nc| .{ .advanced = .{ .cfg = nc } },
                    .finished, .invalid => .unreachable_tok,
                };
            },
            .custom => |cu| {
                const cloned = cu.vtable.clone_fn(parent.custom, self.allocator) catch return .err;
                const outcome = cu.vtable.advance_token_fn(cloned, self.vocab, tok_id) catch {
                    cu.vtable.deinit_fn(cloned, self.allocator);
                    return .err;
                };
                if (outcome != .advanced) {
                    cu.vtable.deinit_fn(cloned, self.allocator);
                    return .unreachable_tok;
                }
                return .{ .advanced = .{ .custom = cloned } };
            },
        }
    }

    const MaterializeResult = union(enum) {
        index: i32, // >= 0 compact row index, or -1 (all-ones unconstrained)
        empty_mask,
        overflow,
        err,
    };

    fn materializeRowMask(
        self: *AsyncGrammarWorker,
        eval: *AnyGrammarEvaluator,
        snap: SpecSnapshot,
        masks_ptr: [*]u32,
        mask_words: usize,
        max_compact_rows: usize,
        used_compact_rows: *u32,
    ) MaterializeResult {
        const fast_all_ones = switch (eval.*) {
            .regex => |*r| r.isAllOnesForCursor(snap.regex, self.vocab),
            .cfg => |*c| c.isAllOnesForCursor(snap.cfg, self.vocab),
            .custom => |cu| cu.vtable.is_all_ones_fn(snap.custom, self.vocab),
        };
        if (fast_all_ones) return .{ .index = NEUTR_GM_MASK_UNCONSTRAINED };

        const words_slice = self.scratch_mask[0..mask_words];
        const bw = self.vocab.bitmap_words;
        var allowed: usize = 0;
        var precomputed_hash: ?u64 = null;
        var is_all_ones_res: bool = false;

        switch (eval.*) {
            .regex => |*r| {
                const res = r.fillMaskForCursorHashed(snap.regex, self.vocab, words_slice[0..bw]) catch return .err;
                if (mask_words > bw) @memset(words_slice[bw..mask_words], 0);
                allowed = res.allowed_count;
                is_all_ones_res = res.all_ones;
                if (mask_words == bw) precomputed_hash = res.mask_wyhash;
            },
            .cfg => |*c| {
                const res = c.fillMaskForCursorHashed(snap.cfg, self.vocab, words_slice[0..bw]) catch return .err;
                if (mask_words > bw) @memset(words_slice[bw..mask_words], 0);
                allowed = res.allowed_count;
                is_all_ones_res = res.all_ones;
                if (mask_words == bw) precomputed_hash = res.mask_wyhash;
            },
            .custom => |cu| {
                @memset(words_slice, 0);
                allowed = cu.vtable.fill_mask_fn(snap.custom, self.vocab, words_slice) catch return .err;
                rx_mod.clearPaddingBits(self.vocab.vocab_size, words_slice);
                is_all_ones_res = rx_mod.isAllOnesMask(self.vocab.vocab_size, words_slice);
            },
        }

        if (allowed == 0) return .empty_mask;
        if (is_all_ones_res) {
            return .{ .index = NEUTR_GM_MASK_UNCONSTRAINED };
        }
        // Hyper-Grammar zero-byte singleton sentinel fast-path:
        // When exactly 1 token is legal (`allowed == 1`), encode `-(3 + forced_tok_id)`
        // directly in `row_index` instead of DMA-writing a 25-31 KiB 1-hot bitmask.
        if (allowed == 1 and self.singleton_sentinel_enabled.load(.acquire)) {
            if (findUniqueAllowedToken(words_slice[0..bw], self.vocab.vocab_size)) |forced_tok| {
                if (encodeSingletonSentinel(forced_tok)) |sentinel| {
                    _ = self.hyper_grammar_singleton_sentinels.fetchAdd(1, .monotonic);
                    return .{ .index = sentinel };
                }
            }
        }

        const h = precomputed_hash orelse
            std.hash.Wyhash.hash(rx_mod.MASK_WYHASH_SEED, std.mem.sliceAsBytes(words_slice));
        // Compare against L2/L3-cached host-RAM shadow buffer rather than reading
        // back uncached MappedHost DMA memory.
        if (self.dedup.findDuplicate(h, words_slice, self.shadow_masks.ptr, mask_words)) |dup_idx| {
            return .{ .index = @intCast(dup_idx) };
        }

        if (used_compact_rows.* >= max_compact_rows) {
            return .overflow;
        }

        const new_idx = used_compact_rows.*;
        used_compact_rows.* = new_idx + 1;
        const row_off = @as(usize, new_idx) * mask_words;
        @memcpy(self.shadow_masks[row_off .. row_off + mask_words], words_slice);
        const dst = masks_ptr + row_off;
        @memcpy(dst[0..mask_words], words_slice);
        self.dedup.insert(new_idx, h);
        return .{ .index = @intCast(new_idx) };
    }
};

// =============================================================================
// 5. Comprehensive Unit Tests (Live Thread + Double-Buffered Frame Parity)
// =============================================================================

fn waitForEpoch(hdr: *NeutrGmHeader, target_epoch: u64, max_ms: u64) bool {
    const start = std.time.nanoTimestamp();
    const limit_ns: i128 = @as(i128, max_ms) * std.time.ns_per_ms;
    while (std.time.nanoTimestamp() - start < limit_ns) {
        if (loadAcquireU64(&hdr.resp_epoch) >= target_epoch) return true;
        std.Thread.yield() catch {};
    }
    return false;
}

const MockAllOnesCtx = struct {
    all_ones: bool = true,
    steps: u32 = 0,
    force_empty: bool = false,

    fn cloneFn(raw: *anyopaque, alloc: std.mem.Allocator) anyerror!*anyopaque {
        const src: *MockAllOnesCtx = @ptrCast(@alignCast(raw));
        const copy = try alloc.create(MockAllOnesCtx);
        copy.* = src.*;
        return copy;
    }

    fn advanceFn(raw: *anyopaque, _: *const TokenVocabView, tok_id: i32) anyerror!StepOutcome {
        const self: *MockAllOnesCtx = @ptrCast(@alignCast(raw));
        if (tok_id == 99) return .invalid;
        self.steps += 1;
        return .advanced;
    }

    fn fillMaskFn(raw: *anyopaque, vocab: *const TokenVocabView, out_words: []u32) anyerror!usize {
        const self: *MockAllOnesCtx = @ptrCast(@alignCast(raw));
        if (self.force_empty) {
            @memset(out_words[0..vocab.bitmap_words], 0);
            return 0;
        }
        for (0..vocab.vocab_size) |i| rx_mod.setMaskBit(out_words, i);
        return vocab.vocab_size;
    }

    fn isAllOnesFn(raw: *const anyopaque, _: *const TokenVocabView) bool {
        const self: *const MockAllOnesCtx = @ptrCast(@alignCast(raw));
        return self.all_ones and !self.force_empty;
    }

    fn deinitFn(raw: *anyopaque, alloc: std.mem.Allocator) void {
        const self: *MockAllOnesCtx = @ptrCast(@alignCast(raw));
        alloc.destroy(self);
    }

    const VTABLE = CustomVTable{
        .clone_fn = cloneFn,
        .advance_token_fn = advanceFn,
        .fill_mask_fn = fillMaskFn,
        .is_all_ones_fn = isAllOnesFn,
        .deinit_fn = deinitFn,
    };
};

test "grammar_mailbox_worker: layout matches neutr_grammar_mailbox.cuh across edge vocabs" {
    const vocabs = [_]i32{ 1, 31, 32, 33, 64, 100, 202_048, 248_320 };
    for (vocabs) |v| {
        const lay = computeMailboxLayout(v, 512, 128).?;
        try std.testing.expectEqual(@as(u32, 192), lay.lanes_offset);
        try std.testing.expectEqual(@as(u32, 20_672), lay.row_index_offset);
        try std.testing.expectEqual(@as(u32, 0), lay.masks_offset & 63);
        try std.testing.expectEqual(@as(u32, 0), lay.total_bytes & 63);
    }
    try std.testing.expect(computeMailboxLayout(0, 512, 128) == null);
    try std.testing.expect(computeMailboxLayout(100, 0, 128) == null);
    try std.testing.expect(computeMailboxLayout(100, 512, 0) == null);
}

test "grammar_mailbox_worker: live thread double-buffered carryover, chains, trees, aliasing, dedup, all-ones, error & overflow isolation, clean abort" {
    const alloc = std.testing.allocator;

    const slices = [_][]const u8{
        "<eos>", // 0 (EOS)
        "{", // 1
        "\"a\"", // 2
        ":", // 3
        "1", // 4
        "2", // 5
        ",", // 6
        "}", // 7
        "bad", // 8
        "[", // 9
        "]", // 10
        "\"b\"", // 11
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 64, 16).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 50 * std.time.ns_per_ms);

    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));
    const mw: usize = @intCast(layout.mask_words);

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();

    try worker.start();
    try std.testing.expectEqual(@as(u32, 1), loadAcquireU32(&hdr.host_worker_alive));

    // Slot 0: JSON Schema `{"a": 1|2}`
    const s0_json = "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\",\"minimum\":1,\"maximum\":2}},\"required\":[\"a\"],\"additionalProperties\":false}";
    var spec0 = req_mod.ParsedGrammarSpec{ .json_schema = .{ .schema_json = try alloc.dupe(u8, s0_json) } };
    defer spec0.deinit(alloc);
    try worker.registerSlot(0, 100, (try AnyGrammarEvaluator.fromParsedSpec(alloc, spec0)).?);

    // Slot 1: Identical JSON Schema -> cross-lane dedup verification
    try worker.registerSlot(1, 200, (try AnyGrammarEvaluator.fromParsedSpec(alloc, spec0)).?);

    // Slot 2: Custom all-ones evaluator -> `-1` skip verification
    const mock2 = try alloc.create(MockAllOnesCtx);
    mock2.* = .{ .all_ones = true };
    try worker.registerSlot(2, 300, .{ .custom = .{ .ctx = mock2, .vtable = &MockAllOnesCtx.VTABLE } });

    // Slot 3: Custom empty-mask evaluator -> row-0 `-2` fail-closed isolation
    const mock3 = try alloc.create(MockAllOnesCtx);
    mock3.* = .{ .all_ones = false, .force_empty = true };
    try worker.registerSlot(3, 400, .{ .custom = .{ .ctx = mock3, .vtable = &MockAllOnesCtx.VTABLE } });

    // -------------------------------------------------------------------------
    // Frame 1 (odd epoch -> staging frame 1):
    //   Lane 0: Slot 0 linear chain with unreachable aliasing
    //   Lane 1: Slot 1 cross-lane identical-row dedup
    //   Lane 2: Slot 2 all-ones `-1` skip
    //   Lane 3: Slot 3 row-0 empty `-2` fail-closed isolation (peer lanes stay OK)
    // -------------------------------------------------------------------------
    hdr.lane_count = 4;
    hdr.packed_rows = 11;

    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 0;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[0].generation = 100;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 5;
    lanes[0].verify_toks[1] = 1; // "{"
    lanes[0].verify_toks[2] = 2; // "\"a\""
    lanes[0].verify_toks[3] = 8; // "bad" -> invalid, aliases to row 2
    lanes[0].verify_toks[4] = 3; // ":" -> child of unreachable row 3, aliases to row 2

    lanes[1] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[1].slot_id = 1;
    lanes[1].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[1].generation = 200;
    lanes[1].row_offset = 5;
    lanes[1].row_count = 2;
    lanes[1].verify_toks[1] = 1; // "{"

    lanes[2] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[2].slot_id = 2;
    lanes[2].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[2].generation = 300;
    lanes[2].row_offset = 7;
    lanes[2].row_count = 2;
    lanes[2].verify_toks[1] = 1;

    lanes[3] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[3].slot_id = 3;
    lanes[3].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[3].generation = 400;
    lanes[3].row_offset = 9;
    lanes[3].row_count = 2;
    lanes[3].verify_toks[1] = 1;

    storeReleaseU64(&hdr.req_epoch, 1);
    try std.testing.expect(waitForEpoch(hdr, 1, 2000));

    // Per-lane failure keeps resp_status == OK so healthy peers proceed while lane 3 gets -2.
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));
    try std.testing.expectEqual(@as(u32, 3), loadAcquireU32(&hdr.resp_used_compact_rows));

    const ri_f1 = arenaRowIndex(arena.ptr, hdr, 1);
    const masks_f1 = arenaMasks(arena.ptr, hdr, 1);

    // Frame 0 (unused on epoch 1) must still remain untouched (-2)
    const ri_f0_untouched = arenaRowIndex(arena.ptr, hdr, 0);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f0_untouched[0]);

    try std.testing.expect(ri_f1[0] >= 0 and ri_f1[1] >= 0 and ri_f1[2] >= 0);
    try std.testing.expectEqual(ri_f1[2], ri_f1[3]); // unreachable alias
    try std.testing.expectEqual(ri_f1[2], ri_f1[4]); // descendant alias

    const m0 = masks_f1[@as(usize, @intCast(ri_f1[0])) * mw .. (@as(usize, @intCast(ri_f1[0])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m0, 1)); // "{"
    try std.testing.expect(!rx_mod.getMaskBit(m0, 2));
    const m1 = masks_f1[@as(usize, @intCast(ri_f1[1])) * mw .. (@as(usize, @intCast(ri_f1[1])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m1, 2)); // "\"a\""
    const m2 = masks_f1[@as(usize, @intCast(ri_f1[2])) * mw .. (@as(usize, @intCast(ri_f1[2])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m2, 3)); // ":"

    // Cross-lane dedup
    try std.testing.expectEqual(ri_f1[0], ri_f1[5]);
    try std.testing.expectEqual(ri_f1[1], ri_f1[6]);
    // All-ones `-1`
    try std.testing.expectEqual(NEUTR_GM_MASK_UNCONSTRAINED, ri_f1[7]);
    try std.testing.expectEqual(NEUTR_GM_MASK_UNCONSTRAINED, ri_f1[8]);
    // Row-0 fail-closed `-2`
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f1[9]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f1[10]);

    // -------------------------------------------------------------------------
    // Frame 2 (even epoch -> staging frame 0):
    //   moveSlot(5, 0) + carryover + speculative tree + EOS aliasing
    // -------------------------------------------------------------------------
    try worker.moveSlot(5, 0, 100);
    try worker.unregisterSlot(3, 400);

    hdr.lane_count = 1;
    hdr.packed_rows = 5;
    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 5;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED | NEUTR_GM_LANE_IS_TREE;
    lanes[0].generation = 100;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 5;
    lanes[0].commit_seq = 1;
    lanes[0].emitted_count = 3;
    lanes[0].emitted[0] = 1; // "{"
    lanes[0].emitted[1] = 2; // "\"a\""
    lanes[0].emitted[2] = 3; // ":"
    lanes[0].tree_parent[0] = -1;
    lanes[0].tree_parent[1] = 0;
    lanes[0].tree_parent[2] = 0;
    lanes[0].tree_parent[3] = 1;
    lanes[0].tree_parent[4] = 3;
    lanes[0].verify_toks[1] = 4; // "1"
    lanes[0].verify_toks[2] = 5; // "2"
    lanes[0].verify_toks[3] = 7; // "}"
    lanes[0].verify_toks[4] = 0; // <eos>

    storeReleaseU64(&hdr.req_epoch, 2);
    try std.testing.expect(waitForEpoch(hdr, 2, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));
    try std.testing.expectEqual(@as(u32, 3), loadAcquireU32(&hdr.resp_used_compact_rows));

    const ri_f2 = arenaRowIndex(arena.ptr, hdr, 2);
    const masks_f2 = arenaMasks(arena.ptr, hdr, 2);
    try std.testing.expectEqual(ri_f2[1], ri_f2[2]); // tree siblings deduped
    try std.testing.expectEqual(ri_f2[3], ri_f2[4]); // EOS row aliased to parent

    const m_r0 = masks_f2[@as(usize, @intCast(ri_f2[0])) * mw .. (@as(usize, @intCast(ri_f2[0])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m_r0, 4));
    try std.testing.expect(rx_mod.getMaskBit(m_r0, 5));
    try std.testing.expect(!rx_mod.getMaskBit(m_r0, 7));

    const m_r3 = masks_f2[@as(usize, @intCast(ri_f2[3])) * mw .. (@as(usize, @intCast(ri_f2[3])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m_r3, 0)); // EOS allowed

    // Frame 3: Idempotent carryover (re-sending commit_seq = 1 + host confirmCommitted)
    try worker.confirmCommitted(5, 100, 1, &[_]i32{ 1, 2, 3 });
    storeReleaseU64(&hdr.req_epoch, 3);
    try std.testing.expect(waitForEpoch(hdr, 3, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));
    const ri_f3 = arenaRowIndex(arena.ptr, hdr, 3);
    try std.testing.expect(ri_f3[0] >= 0);

    // -------------------------------------------------------------------------
    // Frame 4: Overflow isolation. Shrink max_compact_rows = 2 so:
    //   - Lane 0 (Slot 5, 1 row) fits in compact row 0
    //   - Lane 1 (Slot 1, 3 distinct rows) overflows -> rolled back and marked -2
    //   - Lane 2 (Slot 1, 1 row) still fits in compact row 1
    // -------------------------------------------------------------------------
    hdr.max_compact_rows = 2;
    hdr.lane_count = 3;
    hdr.packed_rows = 5;

    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 5;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[0].generation = 100;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 1;
    lanes[0].commit_seq = 1;

    lanes[1] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[1].slot_id = 1;
    lanes[1].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[1].generation = 200;
    lanes[1].row_offset = 1;
    lanes[1].row_count = 3;
    lanes[1].verify_toks[1] = 1; // "{"
    lanes[1].verify_toks[2] = 2; // "\"a\""

    lanes[2] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[2].slot_id = 1;
    lanes[2].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[2].generation = 200;
    lanes[2].row_offset = 4;
    lanes[2].row_count = 1;

    storeReleaseU64(&hdr.req_epoch, 4);
    try std.testing.expect(waitForEpoch(hdr, 4, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));

    const ri_f4 = arenaRowIndex(arena.ptr, hdr, 4);
    try std.testing.expectEqual(@as(i32, 0), ri_f4[0]); // Lane 0 intact
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f4[1]); // Lane 1 isolated -2
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f4[2]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri_f4[3]);
    try std.testing.expectEqual(@as(i32, 1), ri_f4[4]); // Lane 2 still fits
    try std.testing.expectEqual(@as(u32, 2), loadAcquireU32(&hdr.resp_used_compact_rows));

    const stats = worker.readStatsPod();
    try std.testing.expectEqual(@as(i32, 1), stats.initialized);
    try std.testing.expectEqual(@as(i32, 3), stats.active_slots); // slots 1, 2, 5
    try std.testing.expectEqual(@as(u64, 4), stats.req_epoch);
    try std.testing.expectEqual(@as(u64, 4), stats.resp_epoch);
    try std.testing.expectEqual(@as(u64, 4), loadAcquireU64(&hdr.host_frames_total));

    // Clean abort shutdown
    worker.stop();
    try std.testing.expectEqual(@as(u32, 1), loadAcquireU32(&hdr.host_abort));
    try std.testing.expectEqual(NEUTR_GM_STATUS_ERR_ABORT, loadAcquireU32(&hdr.resp_status));
    try std.testing.expectEqual(@as(u32, 0), loadAcquireU32(&hdr.host_worker_alive));
    try std.testing.expect(loadAcquireU64(&hdr.resp_epoch) >= loadAcquireU64(&hdr.req_epoch));
}

const FaultInjectCtx = struct {
    // Token behaviors on advanceFn:
    //   tok == 1: normal advance (returns valid mask for token 1 & 2)
    //   tok == 2: triggers step error (error.InjectedStepFailure)
    //   tok == 3: advances into a state whose fillMaskFn returns empty mask (0)
    //   tok == 4: advances into a state whose fillMaskFn returns error.InjectedMaskFailure
    //   tok == 5: genuinely invalid / unreachable token (.invalid)
    mode: enum { ok, empty_mask, mask_err } = .ok,
    sleep_ns_per_mask: u64 = 0,

    fn cloneFn(raw: *anyopaque, alloc: std.mem.Allocator) anyerror!*anyopaque {
        const src: *FaultInjectCtx = @ptrCast(@alignCast(raw));
        const copy = try alloc.create(FaultInjectCtx);
        copy.* = src.*;
        return copy;
    }

    fn advanceFn(raw: *anyopaque, _: *const TokenVocabView, tok_id: i32) anyerror!StepOutcome {
        const self: *FaultInjectCtx = @ptrCast(@alignCast(raw));
        return switch (tok_id) {
            1 => .advanced,
            2 => error.InjectedStepFailure,
            3 => blk: {
                self.mode = .empty_mask;
                break :blk .advanced;
            },
            4 => blk: {
                self.mode = .mask_err;
                break :blk .advanced;
            },
            5 => .invalid,
            else => .advanced,
        };
    }

    fn fillMaskFn(raw: *anyopaque, vocab: *const TokenVocabView, out_words: []u32) anyerror!usize {
        const self: *FaultInjectCtx = @ptrCast(@alignCast(raw));
        if (self.sleep_ns_per_mask > 0) {
            std.time.sleep(self.sleep_ns_per_mask);
        }
        switch (self.mode) {
            .ok => {
                @memset(out_words[0..vocab.bitmap_words], 0);
                rx_mod.setMaskBit(out_words, 1);
                rx_mod.setMaskBit(out_words, 2);
                rx_mod.setMaskBit(out_words, 3);
                rx_mod.setMaskBit(out_words, 4);
                return 4;
            },
            .empty_mask => {
                @memset(out_words[0..vocab.bitmap_words], 0);
                return 0;
            },
            .mask_err => return error.InjectedMaskFailure,
        }
    }

    fn isAllOnesFn(_: *const anyopaque, _: *const TokenVocabView) bool {
        return false;
    }

    fn deinitFn(raw: *anyopaque, alloc: std.mem.Allocator) void {
        const self: *FaultInjectCtx = @ptrCast(@alignCast(raw));
        alloc.destroy(self);
    }

    const VTABLE = CustomVTable{
        .clone_fn = cloneFn,
        .advance_token_fn = advanceFn,
        .fill_mask_fn = fillMaskFn,
        .is_all_ones_fn = isAllOnesFn,
        .deinit_fn = deinitFn,
    };
};

test "grammar_mailbox_worker: reachable child errors and empty masks fail closed without aliasing parent" {
    const alloc = std.testing.allocator;
    const slices = [_][]const u8{ "<eos>", "ok", "step_err", "empty", "mask_err", "illegal" };
    const specials = [_]bool{ true, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 32, 16).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 200 * std.time.ns_per_ms);

    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();
    try worker.start();

    const ctx = try alloc.create(FaultInjectCtx);
    ctx.* = .{};
    try worker.registerSlot(0, 1, .{ .custom = .{ .ctx = ctx, .vtable = &FaultInjectCtx.VTABLE } });

    // Speculative tree rooted at row 0:
    //   row 0: root (valid)
    //   row 1 (parent 0, tok 2 = step_err)    -> must be -2 (not parent alias)
    //   row 2 (parent 1, tok 1 = ok)          -> descendant of row 1, must be -2
    //   row 3 (parent 0, tok 3 = empty_mask)  -> must be -2 (not parent alias)
    //   row 4 (parent 3, tok 1 = ok)          -> descendant of row 3, must be -2
    //   row 5 (parent 0, tok 4 = mask_err)    -> must be -2 (not parent alias)
    //   row 6 (parent 5, tok 1 = ok)          -> descendant of row 5, must be -2
    //   row 7 (parent 0, tok 5 = illegal)     -> genuinely unreachable, safely aliases row 0
    //   row 8 (parent 7, tok 1 = ok)          -> descendant of unreachable row 7, safely aliases row 0
    //   row 9 (parent 0, tok 1 = ok)          -> healthy sibling branch stays valid
    hdr.lane_count = 1;
    hdr.packed_rows = 10;
    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 0;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED | NEUTR_GM_LANE_IS_TREE;
    lanes[0].generation = 1;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 10;
    lanes[0].tree_parent[0] = -1;
    lanes[0].tree_parent[1] = 0;
    lanes[0].tree_parent[2] = 1;
    lanes[0].tree_parent[3] = 0;
    lanes[0].tree_parent[4] = 3;
    lanes[0].tree_parent[5] = 0;
    lanes[0].tree_parent[6] = 5;
    lanes[0].tree_parent[7] = 0;
    lanes[0].tree_parent[8] = 7;
    lanes[0].tree_parent[9] = 0;
    lanes[0].verify_toks[1] = 2;
    lanes[0].verify_toks[2] = 1;
    lanes[0].verify_toks[3] = 3;
    lanes[0].verify_toks[4] = 1;
    lanes[0].verify_toks[5] = 4;
    lanes[0].verify_toks[6] = 1;
    lanes[0].verify_toks[7] = 5;
    lanes[0].verify_toks[8] = 1;
    lanes[0].verify_toks[9] = 1;

    storeReleaseU64(&hdr.req_epoch, 1);
    try std.testing.expect(waitForEpoch(hdr, 1, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));

    const ri = arenaRowIndex(arena.ptr, hdr, 1);
    try std.testing.expect(ri[0] >= 0);
    // Reachable error / empty-mask rows and all descendants must fail closed (-2)
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[1]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[2]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[3]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[4]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[5]);
    try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[6]);
    // Genuinely illegal draft and its descendant still alias parent safely
    try std.testing.expectEqual(ri[0], ri[7]);
    try std.testing.expectEqual(ri[0], ri[8]);
    // Healthy sibling branch remains valid
    try std.testing.expect(ri[9] >= 0);

    worker.stop();
}

test "grammar_mailbox_worker: per-lane deadline isolates slow lane and MaskDedupTable OOM is safe" {
    const alloc = std.testing.allocator;

    // 1. Per-lane wall-clock deadline isolates slow Lane 0 while healthy Lane 1 finishes cleanly
    {
        const slices = [_][]const u8{ "<eos>", "a", "b" };
        const specials = [_]bool{ true, false, false };
        var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
        defer vocab.deinit(alloc);

        const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 16, 8).?;
        const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
        defer alloc.free(arena);
        // Set timeout_ns = 20 ms -> per_lane_budget_ns = 10 ms
        initMailboxArena(arena, layout, 20 * std.time.ns_per_ms);

        const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
        const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));

        var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
        defer worker.deinit();
        try worker.start();

        // Slot 0 sleeps 7 ms per mask -> 4 rows would take 28 ms (> 10 ms budget)
        const slow_ctx = try alloc.create(FaultInjectCtx);
        slow_ctx.* = .{ .sleep_ns_per_mask = 7 * std.time.ns_per_ms };
        try worker.registerSlot(0, 1, .{ .custom = .{ .ctx = slow_ctx, .vtable = &FaultInjectCtx.VTABLE } });

        // Slot 1 is a fast healthy regex evaluator
        try worker.registerSlot(1, 2, .{ .regex = try rx_mod.RegexEvaluator.init(alloc, "^ab$") });

        hdr.lane_count = 2;
        hdr.packed_rows = 6;

        lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
        lanes[0].slot_id = 0;
        lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
        lanes[0].generation = 1;
        lanes[0].row_offset = 0;
        lanes[0].row_count = 4;
        lanes[0].verify_toks[1] = 1;
        lanes[0].verify_toks[2] = 1;
        lanes[0].verify_toks[3] = 1;

        lanes[1] = std.mem.zeroes(NeutrGmLaneReq);
        lanes[1].slot_id = 1;
        lanes[1].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
        lanes[1].generation = 2;
        lanes[1].row_offset = 4;
        lanes[1].row_count = 2;
        lanes[1].verify_toks[1] = 1; // "a"

        storeReleaseU64(&hdr.req_epoch, 1);
        try std.testing.expect(waitForEpoch(hdr, 1, 2000));
        try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));

        const ri = arenaRowIndex(arena.ptr, hdr, 1);
        // Slow Lane 0 timed out and rolled back to -2
        try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[0]);
        try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[1]);
        try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[2]);
        try std.testing.expectEqual(NEUTR_GM_MASK_FAIL_CLOSED, ri[3]);
        // Concurrent healthy Lane 1 completed cleanly
        try std.testing.expect(ri[4] >= 0);
        try std.testing.expect(ri[5] >= 0);
        try std.testing.expectEqual(@as(u32, 2), loadAcquireU32(&hdr.resp_used_compact_rows));

        worker.stop();
    }

    // 2. MaskDedupTable.ensureCapacity OOM safety (zero double-frees or leaks across all alloc sites)
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var tbl = MaskDedupTable{ .allocator = a };
            defer tbl.deinit();
            try tbl.ensureCapacity(16);
            try tbl.ensureCapacity(64);
        }
    }.run, .{});
}

const KeyedCustomCtx = struct {
    state_id: u64 = 1,
    fill_calls: *std.atomic.Value(u32),

    fn cloneFn(raw: *anyopaque, alloc: std.mem.Allocator) anyerror!*anyopaque {
        const src: *KeyedCustomCtx = @ptrCast(@alignCast(raw));
        const copy = try alloc.create(KeyedCustomCtx);
        copy.* = src.*;
        return copy;
    }

    fn advanceFn(raw: *anyopaque, _: *const TokenVocabView, tok_id: i32) anyerror!StepOutcome {
        const self: *KeyedCustomCtx = @ptrCast(@alignCast(raw));
        // Token 1 self-loops on state_id; token 2 transitions to state 2.
        if (tok_id == 1) return .advanced;
        if (tok_id == 2) {
            self.state_id = 2;
            return .advanced;
        }
        return .invalid;
    }

    fn fillMaskFn(raw: *anyopaque, vocab: *const TokenVocabView, out_words: []u32) anyerror!usize {
        const self: *KeyedCustomCtx = @ptrCast(@alignCast(raw));
        _ = self.fill_calls.fetchAdd(1, .monotonic);
        @memset(out_words[0..vocab.bitmap_words], 0);
        if (self.state_id == 1) {
            rx_mod.setMaskBit(out_words, 1);
            rx_mod.setMaskBit(out_words, 2);
            return 2;
        }
        rx_mod.setMaskBit(out_words, 2);
        return 1;
    }

    fn isAllOnesFn(_: *const anyopaque, _: *const TokenVocabView) bool {
        return false;
    }

    fn stateKeyFn(raw: *const anyopaque) u64 {
        const self: *const KeyedCustomCtx = @ptrCast(@alignCast(raw));
        return self.state_id;
    }

    fn deinitFn(raw: *anyopaque, alloc: std.mem.Allocator) void {
        const self: *KeyedCustomCtx = @ptrCast(@alignCast(raw));
        alloc.destroy(self);
    }

    const VTABLE = CustomVTable{
        .clone_fn = cloneFn,
        .advance_token_fn = advanceFn,
        .fill_mask_fn = fillMaskFn,
        .is_all_ones_fn = isAllOnesFn,
        .deinit_fn = deinitFn,
        .state_key_fn = stateKeyFn,
    };
};

test "grammar_mailbox_worker: per-lane state-key dedup bypasses materializeRowMask for regex, CFG, and custom evaluators" {
    const alloc = std.testing.allocator;

    const slices = [_][]const u8{
        "<eos>", // 0
        "a", // 1
        "\"", // 2
        "hello", // 3
        " world", // 4
        "{", // 5
        "\"msg\"", // 6
        ":", // 7
        "}", // 8
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 64, 16).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 200 * std.time.ns_per_ms);

    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();
    try worker.start();

    // Slot 0: Custom evaluator with state_key_fn counting fillMaskFn invocations
    var fill_calls = std.atomic.Value(u32).init(0);
    const custom_ctx = try alloc.create(KeyedCustomCtx);
    custom_ctx.* = .{ .state_id = 1, .fill_calls = &fill_calls };
    try worker.registerSlot(0, 1, .{ .custom = .{ .ctx = custom_ctx, .vtable = &KeyedCustomCtx.VTABLE } });

    // Slot 1: Self-looping regex `^[a ]+$`
    try worker.registerSlot(1, 2, .{ .regex = try rx_mod.RegexEvaluator.init(alloc, "^[a-z ]+$") });

    // Slot 2: JSON Schema with string field (multiple draft tokens inside string body)
    const js = "{\"type\":\"object\",\"properties\":{\"msg\":{\"type\":\"string\"}},\"required\":[\"msg\"],\"additionalProperties\":false}";
    var spec = req_mod.ParsedGrammarSpec{ .json_schema = .{ .schema_json = try alloc.dupe(u8, js) } };
    defer spec.deinit(alloc);
    try worker.registerSlot(2, 3, (try AnyGrammarEvaluator.fromParsedSpec(alloc, spec)).?);

    hdr.lane_count = 3;
    hdr.packed_rows = 20;

    // Lane 0: 6 rows: r0(st1), r1(tok1->st1), r2(tok1->st1), r3(tok2->st2), r4(tok1->st2), r5(tok2->st2)
    // Only 2 distinct states -> fillMaskFn must be called exactly 2 times!
    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 0;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[0].generation = 1;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 6;
    lanes[0].verify_toks[1] = 1;
    lanes[0].verify_toks[2] = 1;
    lanes[0].verify_toks[3] = 2;
    lanes[0].verify_toks[4] = 1;
    lanes[0].verify_toks[5] = 2;

    // Lane 1: 7 rows on regex `^[a-z ]+$`: row 0 at start, rows 1..6 all in self-looping accepting state
    lanes[1] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[1].slot_id = 1;
    lanes[1].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[1].generation = 2;
    lanes[1].row_offset = 6;
    lanes[1].row_count = 7;
    lanes[1].verify_toks[1] = 1;
    lanes[1].verify_toks[2] = 3;
    lanes[1].verify_toks[3] = 4;
    lanes[1].verify_toks[4] = 3;
    lanes[1].verify_toks[5] = 4;
    lanes[1].verify_toks[6] = 1;

    // Lane 2: 7 rows on JSON Schema after carryover `{"msg":"` -> rows 0..5 inside string, row 6 closes `"`
    lanes[2] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[2].slot_id = 2;
    lanes[2].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[2].generation = 3;
    lanes[2].row_offset = 13;
    lanes[2].row_count = 7;
    lanes[2].commit_seq = 1;
    lanes[2].emitted_count = 4;
    lanes[2].emitted[0] = 5; // "{"
    lanes[2].emitted[1] = 6; // "\"msg\""
    lanes[2].emitted[2] = 7; // ":"
    lanes[2].emitted[3] = 2; // "\""
    lanes[2].verify_toks[1] = 3; // "hello"
    lanes[2].verify_toks[2] = 4; // " world"
    lanes[2].verify_toks[3] = 3; // "hello"
    lanes[2].verify_toks[4] = 4; // " world"
    lanes[2].verify_toks[5] = 1; // "a"
    lanes[2].verify_toks[6] = 2; // "\"" (closes string -> new state expecting "}")

    storeReleaseU64(&hdr.req_epoch, 1);
    try std.testing.expect(waitForEpoch(hdr, 1, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));

    const ri = arenaRowIndex(arena.ptr, hdr, 1);

    // Lane 0: 4 state-key dedup hits -> fillMaskFn called exactly twice
    try std.testing.expectEqual(@as(u32, 2), fill_calls.load(.monotonic));
    try std.testing.expectEqual(ri[0], ri[1]);
    try std.testing.expectEqual(ri[0], ri[2]);
    try std.testing.expect(ri[3] != ri[0]);
    try std.testing.expectEqual(ri[3], ri[4]);
    try std.testing.expectEqual(ri[3], ri[5]);

    // Lane 1: rows 1..6 share the exact same compact index
    try std.testing.expect(ri[6] >= 0 and ri[7] >= 0);
    for (8..13) |r| try std.testing.expectEqual(ri[7], ri[r]);

    // Lane 2: rows 13..18 (inside string) share the exact same compact index, row 19 differs
    try std.testing.expect(ri[13] >= 0);
    for (14..19) |r| try std.testing.expectEqual(ri[13], ri[r]);
    try std.testing.expect(ri[19] >= 0 and ri[19] != ri[13]);

    worker.stop();
    // 4 (custom) + 5 (regex) + 5 (CFG) = 14 state-key dedup hits
    try std.testing.expectEqual(@as(u64, 14), worker.state_key_dedup_hits);
}

test "grammar_mailbox_worker: CompiledGrammarCache LRU, warm mask sharing, eviction refcount safety, concurrency, and OOM" {
    const alloc = std.testing.allocator;

    const slices = [_][]const u8{
        "<eos>", "{", "\"k\"", ":", "1", "2", "}", "ok", "no",
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    // 1. Basic caching across all spec kinds, vocab_fingerprint isolation, warm mask hits,
    //    and live evaluators outliving LRU eviction and cache deinit without UAF or leaks.
    {
        var cache = CompiledGrammarCache.init(alloc, 2);

        // .none rejected cleanly
        try std.testing.expectError(error.NoGrammarSpec, cache.createEvaluator(alloc, .none, 42));

        var s_rx = req_mod.ParsedGrammarSpec{ .regex = try alloc.dupe(u8, "^(ok|no)$") };
        defer s_rx.deinit(alloc);
        var s_schema = req_mod.ParsedGrammarSpec{ .json_schema = .{
            .schema_json = try alloc.dupe(u8, "{\"type\":\"object\",\"properties\":{\"k\":{\"type\":\"integer\"}},\"required\":[\"k\"],\"additionalProperties\":false}"),
        } };
        defer s_schema.deinit(alloc);
        var s_lark = req_mod.ParsedGrammarSpec{ .cfg_lark = try alloc.dupe(u8, "start: \"ok\"") };
        defer s_lark.deinit(alloc);
        var s_gbnf = req_mod.ParsedGrammarSpec{ .cfg_gbnf = try alloc.dupe(u8, "root ::= \"ok\"") };
        defer s_gbnf.deinit(alloc);

        // Miss -> insert regex; warm its shared mask cache
        var ev_rx1 = try cache.createEvaluator(alloc, s_rx, 1001);
        defer ev_rx1.deinit(alloc);
        var m_rx1 = [_]u32{0} ** 2;
        const r_rx1 = try ev_rx1.regex.fillMaskForCursorHashed(ev_rx1.regex.cloneCursor(), &vocab, &m_rx1);
        try std.testing.expectEqual(@as(usize, 2), r_rx1.allowed_count);

        // Hit -> same spec + same vocab_fingerprint reuses compiled regex + warmed mask cache
        var ev_rx2 = try cache.createEvaluator(alloc, s_rx, 1001);
        defer ev_rx2.deinit(alloc);
        try std.testing.expectEqual(ev_rx1.regex.shared.?, ev_rx2.regex.shared.?);
        var m_rx2 = [_]u32{0} ** 2;
        const r_rx2 = try ev_rx2.regex.fillMaskForCursorHashed(ev_rx2.regex.cloneCursor(), &vocab, &m_rx2);
        try std.testing.expectEqual(r_rx1.mask_wyhash, r_rx2.mask_wyhash);
        try std.testing.expectEqualSlices(u32, &m_rx1, &m_rx2);

        // Miss -> JSON schema (entry 2 of 2)
        var ev_js1 = try cache.createEvaluator(alloc, s_schema, 1001);
        defer ev_js1.deinit(alloc);
        var m_js1 = [_]u32{0} ** 2;
        const r_js1 = try ev_js1.cfg.fillMaskForCursorHashed(ev_js1.cfg.cloneCursor(), &vocab, &m_js1);
        try std.testing.expectEqual(@as(usize, 1), r_js1.allowed_count);

        // Hit -> JSON schema shares compiled grammar + warmed SharedCfgMaskCache
        var ev_js2 = try cache.createEvaluator(alloc, s_schema, 1001);
        defer ev_js2.deinit(alloc);
        try std.testing.expectEqual(ev_js1.cfg.shared_grammar.?, ev_js2.cfg.shared_grammar.?);
        var m_js2 = [_]u32{0} ** 2;
        const r_js2 = try ev_js2.cfg.fillMaskForCursorHashed(ev_js2.cfg.cloneCursor(), &vocab, &m_js2);
        try std.testing.expectEqual(r_js1.mask_wyhash, r_js2.mask_wyhash);
        try std.testing.expectEqualSlices(u32, &m_js1, &m_js2);

        // Different vocab_fingerprint misses even for identical spec
        var ev_js_other_fp = try cache.createEvaluator(alloc, s_schema, 2002);
        defer ev_js_other_fp.deinit(alloc);
        try std.testing.expect(ev_js_other_fp.cfg.shared_grammar.? != ev_js1.cfg.shared_grammar.?);

        // Evicts regex (LRU), then insert Lark and GBNF and json_object
        var ev_lark = try cache.createEvaluator(alloc, s_lark, 1001);
        defer ev_lark.deinit(alloc);
        var ev_gbnf = try cache.createEvaluator(alloc, s_gbnf, 1001);
        defer ev_gbnf.deinit(alloc);
        var ev_obj = try cache.createEvaluator(alloc, .json_object, 1001);
        defer ev_obj.deinit(alloc);

        const st = cache.stats();
        try std.testing.expectEqual(@as(usize, 2), st.entries);
        try std.testing.expectEqual(@as(u64, 2), st.hits);
        try std.testing.expectEqual(@as(u64, 6), st.misses);
        try std.testing.expectEqual(@as(u64, 4), st.evictions);

        // Destroy the cache BEFORE any of the evaluators are deinited or evaluated!
        cache.deinit();

        // All evicted/post-deinit evaluators must remain 100% live and functional
        try std.testing.expectEqual(StepOutcome.advanced, try ev_rx1.advanceCommitted(&vocab, 7));
        try std.testing.expectEqual(StepOutcome.finished, try ev_rx1.advanceCommitted(&vocab, 0));
        try std.testing.expectEqual(StepOutcome.advanced, try ev_js1.advanceCommitted(&vocab, 1));
        try std.testing.expectEqual(StepOutcome.advanced, try ev_lark.advanceCommitted(&vocab, 7));
        try std.testing.expectEqual(StepOutcome.advanced, try ev_gbnf.advanceCommitted(&vocab, 7));
        try std.testing.expectEqual(StepOutcome.advanced, try ev_obj.advanceCommitted(&vocab, 1));
    }

    // 2. Concurrent multi-threaded createEvaluator + eviction + evaluation stress
    {
        var cache = CompiledGrammarCache.init(alloc, 2);
        defer cache.deinit();

        const pat_a = "^(ok|no)$";
        const pat_b = "^ok$";
        const lark_c = "start: \"ok\"";
        const specs = [_]req_mod.ParsedGrammarSpec{
            .{ .regex = @constCast(pat_a) },
            .{ .regex = @constCast(pat_b) },
            .{ .cfg_lark = @constCast(lark_c) },
            .json_object,
        };

        const Ctx = struct {
            cache: *CompiledGrammarCache,
            vocab: *const TokenVocabView,
            specs: []const req_mod.ParsedGrammarSpec,
            alloc: std.mem.Allocator,
            ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),

            fn run(ctx: *@This(), tid: usize) void {
                var mask = [_]u32{0} ** 2;
                for (0..32) |i| {
                    const spec = ctx.specs[(i + tid) % ctx.specs.len];
                    var ev = ctx.cache.createEvaluator(ctx.alloc, spec, 99) catch {
                        ctx.ok.store(false, .release);
                        return;
                    };
                    defer ev.deinit(ctx.alloc);
                    switch (ev) {
                        .regex => |*r| {
                            _ = r.fillMaskForCursorHashed(r.cloneCursor(), ctx.vocab, &mask) catch {
                                ctx.ok.store(false, .release);
                                return;
                            };
                        },
                        .cfg => |*c| {
                            _ = c.fillMaskForCursorHashed(c.cloneCursor(), ctx.vocab, &mask) catch {
                                ctx.ok.store(false, .release);
                                return;
                            };
                        },
                        .custom => {},
                    }
                }
            }
        };

        var ctx = Ctx{ .cache = &cache, .vocab = &vocab, .specs = &specs, .alloc = alloc };
        var threads: [4]std.Thread = undefined;
        for (&threads, 0..) |*th, ti| th.* = try std.Thread.spawn(.{}, Ctx.run, .{ &ctx, ti });
        for (&threads) |*th| th.join();
        try std.testing.expect(ctx.ok.load(.acquire));
    }

    // 3. OOM safety across CompiledGrammarCache miss, hit, and LRU eviction (zero leaks/double-frees)
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var cache = CompiledGrammarCache.init(a, 1);
            defer cache.deinit();

            const p1 = "^ok$";
            const p2 = "start: \"ok\"";
            var e1 = try cache.createEvaluator(a, .{ .regex = @constCast(p1) }, 1);
            defer e1.deinit(a);
            var e1_hit = try cache.createEvaluator(a, .{ .regex = @constCast(p1) }, 1);
            defer e1_hit.deinit(a);
            var e2_evict = try cache.createEvaluator(a, .{ .cfg_lark = @constCast(p2) }, 1);
            defer e2_evict.deinit(a);
        }
    }.run, .{});
}

test "AsyncGrammarWorker: maskLogitsSync + advanceDirectSync masks token 0 and preserves GPU epoch 1 carryover" {
    const alloc = std.testing.allocator;
    const pieces = [_][]const u8{
        "<eos>", // 0
        "{", // 1
        "\"", // 2
        "a", // 3
        ":", // 4
        "1", // 5
        "}", // 6
        "```", // 7 (must be masked out at token 0!)
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, pieces.len, &pieces, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 16, 8).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 50 * std.time.ns_per_ms);

    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));
    const row_idx_base: [*]const i32 = @ptrCast(@alignCast(arena.ptr + layout.row_index_offset));
    const masks_base: [*]const u32 = @ptrCast(@alignCast(arena.ptr + layout.masks_offset));
    const mp: usize = @intCast(layout.max_packed_rows);
    const mc: usize = @intCast(layout.max_compact_rows);
    const mw: usize = @intCast(layout.mask_words);

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();
    try worker.start();

    var g = try schema_mod.compileJsonObject(alloc);
    errdefer g.deinit();
    const ev = AnyGrammarEvaluator{ .cfg = try cfg_mod.EarleyEvaluator.initOwned(alloc, g) };
    try worker.registerSlot(0, 42, ev);

    // Token 0 prefill logits prefer forbidden token 7 ("```") over valid token 1 ("{")
    var logits = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 99.0 };
    const allowed = try worker.maskLogitsSync(0, 42, &logits);
    try std.testing.expectEqual(@as(u32, 1), allowed);
    try std.testing.expect(std.math.isFinite(logits[1]));
    try std.testing.expect(!std.math.isFinite(logits[7]));
    try std.testing.expect(!std.math.isFinite(logits[0]));

    // Advance token 0 ("{") directly without bumping applied_commit_seq
    const adv0 = try worker.advanceDirectSync(0, 42, 1);
    try std.testing.expectEqual(StepOutcome.advanced, adv0);

    // Simulate GPU decode Round 1 (commit_seq=0, emitted_count=0): row 0 must be post-"{"!
    var lane = std.mem.zeroes(NeutrGmLaneReq);
    lane.slot_id = 0;
    lane.generation = 42;
    lane.lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lane.row_offset = 0;
    lane.row_count = 1;
    lane.commit_seq = 0;
    lane.emitted_count = 0;
    lane.verify_toks[0] = 1;
    lanes[0] = lane;
    hdr.lane_count = 1;
    hdr.packed_rows = 1;
    storeReleaseU64(&hdr.req_epoch, 1);
    while (loadAcquireU64(&hdr.resp_epoch) < 1) std.Thread.yield() catch {};

    const ridx = row_idx_base[1 * mp + 0];
    try std.testing.expect(ridx >= 0);
    const mask_words = masks_base + (1 * mc + @as(usize, @intCast(ridx))) * mw;
    try std.testing.expect((mask_words[0] & (@as(u32, 1) << 2)) != 0);
    try std.testing.expect((mask_words[0] & (@as(u32, 1) << 6)) != 0);
    try std.testing.expect((mask_words[0] & (@as(u32, 1) << 1)) == 0);
    try std.testing.expect((mask_words[0] & (@as(u32, 1) << 7)) == 0);

    // Round 2 with commit_seq=1, emitted=[6 ("}")] must still apply carryover (applied_commit_seq stayed 0!)
    lane.commit_seq = 1;
    lane.emitted_count = 1;
    lane.emitted[0] = 6;
    lanes[0] = lane;
    storeReleaseU64(&hdr.req_epoch, 2);
    while (loadAcquireU64(&hdr.resp_epoch) < 2) std.Thread.yield() catch {};

    const ridx2 = row_idx_base[0 * mp + 0];
    try std.testing.expect(ridx2 >= 0);
    const mask_words2 = masks_base + (0 * mc + @as(usize, @intCast(ridx2))) * mw;
    try std.testing.expect((mask_words2[0] & (@as(u32, 1) << 0)) != 0);
    try std.testing.expect((mask_words2[0] & (@as(u32, 1) << 2)) == 0);
}

test "Hyper-Grammar: singleton sentinel encoding/decoding, zero-byte mailbox fast-path, and 0-KL equivalence when allowed > 1" {
    const alloc = std.testing.allocator;

    // 1. Sentinel encoding/decoding round-trip across boundary token IDs
    try std.testing.expectEqual(@as(?i32, -3), encodeSingletonSentinel(0));
    try std.testing.expectEqual(@as(?i32, -4), encodeSingletonSentinel(1));
    try std.testing.expectEqual(@as(?i32, -202_050), encodeSingletonSentinel(202_047));
    try std.testing.expectEqual(@as(?i32, -248_322), encodeSingletonSentinel(248_319));
    try std.testing.expectEqual(@as(?i32, null), encodeSingletonSentinel(-1));
    try std.testing.expectEqual(@as(?i32, null), encodeSingletonSentinel(std.math.maxInt(i32)));

    try std.testing.expect(!isSingletonSentinel(0));
    try std.testing.expect(!isSingletonSentinel(NEUTR_GM_MASK_UNCONSTRAINED));
    try std.testing.expect(!isSingletonSentinel(NEUTR_GM_MASK_FAIL_CLOSED));
    try std.testing.expect(isSingletonSentinel(-3));
    try std.testing.expect(isSingletonSentinel(-202_050));

    try std.testing.expectEqual(@as(?i32, null), decodeSingletonSentinel(0));
    try std.testing.expectEqual(@as(?i32, null), decodeSingletonSentinel(NEUTR_GM_MASK_UNCONSTRAINED));
    try std.testing.expectEqual(@as(?i32, null), decodeSingletonSentinel(NEUTR_GM_MASK_FAIL_CLOSED));
    try std.testing.expectEqual(@as(?i32, 0), decodeSingletonSentinel(-3));
    try std.testing.expectEqual(@as(?i32, 1), decodeSingletonSentinel(-4));
    try std.testing.expectEqual(@as(?i32, 202_047), decodeSingletonSentinel(-202_050));
    try std.testing.expectEqual(@as(?i32, 248_319), decodeSingletonSentinel(-248_322));

    // 2. Live mailbox worker with singleton sentinel enabled on JSON tool call schema:
    //    `{"name": "read_file"|"edit_file", "input": {"path": "a"|"b"}}`
    //    Forced structural tokens emit `-(3 + tok_id)` with 0 compact mask rows;
    //    stochastic choice states (`allowed > 1`) emit full exact compact bitmasks (0.000000 KL).
    const slices = [_][]const u8{
        "<|eot|>", // 0 (EOS)
        "{\"name\": \"", // 1
        "read_file", // 2
        "edit_file", // 3
        "\", \"input\": {", // 4
        "\"path\": \"", // 5
        "a", // 6
        "b", // 7
        "\"}}", // 8
        "noise", // 9
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 32, 16).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 100 * std.time.ns_per_ms);

    const hdr: *NeutrGmHeader = @ptrCast(arena.ptr);
    const lanes: [*]NeutrGmLaneReq = @ptrCast(@alignCast(arena.ptr + layout.lanes_offset));
    const mw: usize = @intCast(layout.mask_words);

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();
    worker.setSingletonSentinelEnabled(true);
    try worker.start();

    // Regex capturing exact JSON tool call structure with forced prefixes/infixes/suffixes
    // and stochastic choices at tool name (`read_file|edit_file`) and path (`a|b`).
    const tool_rx = "^\\{\"name\": \"(read_file|edit_file)\", \"input\": \\{\"path\": \"(a|b)\"\\}\\}$";
    try worker.registerSlot(0, 77, .{ .regex = try rx_mod.RegexEvaluator.init(alloc, tool_rx) });

    // Frame 1: rows 0..5 walk the entire JSON tool call:
    //   row 0 (start):       ONLY token 1 (`{"name": "`) -> singleton sentinel -(3 + 1) = -4
    //   row 1 (after tok 1): tokens 2|3 (`read_file`|`edit_file`, allowed=2) -> compact row 0!
    //   row 2 (after tok 2): ONLY token 4 (`", "input": {`) -> singleton sentinel -(3 + 4) = -7
    //   row 3 (after tok 4): ONLY token 5 (`"path": "`) -> singleton sentinel -(3 + 5) = -8
    //   row 4 (after tok 5): tokens 6|7 (`a`|`b`, allowed=2) -> compact row 1!
    //   row 5 (after tok 6): ONLY token 8 (`"}}`) -> singleton sentinel -(3 + 8) = -11
    //   row 6 (after tok 8): ONLY token 0 (`<|eot|>`) -> singleton sentinel -(3 + 0) = -3
    hdr.lane_count = 1;
    hdr.packed_rows = 7;
    lanes[0] = std.mem.zeroes(NeutrGmLaneReq);
    lanes[0].slot_id = 0;
    lanes[0].lane_flags = NEUTR_GM_LANE_CONSTRAINED;
    lanes[0].generation = 77;
    lanes[0].row_offset = 0;
    lanes[0].row_count = 7;
    lanes[0].verify_toks[1] = 1;
    lanes[0].verify_toks[2] = 2;
    lanes[0].verify_toks[3] = 4;
    lanes[0].verify_toks[4] = 5;
    lanes[0].verify_toks[5] = 6;
    lanes[0].verify_toks[6] = 8;

    storeReleaseU64(&hdr.req_epoch, 1);
    try std.testing.expect(waitForEpoch(hdr, 1, 2000));
    try std.testing.expectEqual(NEUTR_GM_STATUS_OK, loadAcquireU32(&hdr.resp_status));

    // Only the 2 stochastic (`allowed > 1`) rows consumed compact mask rows; the 5 forced rows used 0 bytes!
    try std.testing.expectEqual(@as(u32, 2), loadAcquireU32(&hdr.resp_used_compact_rows));

    const ri = arenaRowIndex(arena.ptr, hdr, 1);
    const masks = arenaMasks(arena.ptr, hdr, 1);

    try std.testing.expectEqual(@as(i32, -(3 + 1)), ri[0]);
    try std.testing.expectEqual(@as(?i32, 1), decodeSingletonSentinel(ri[0]));

    // Row 1 (`allowed == 2`) must be an exact bitmask allowing ONLY tokens 2 and 3 (0-KL parity)
    try std.testing.expect(ri[1] >= 0);
    const m1 = masks[@as(usize, @intCast(ri[1])) * mw .. (@as(usize, @intCast(ri[1])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m1, 2));
    try std.testing.expect(rx_mod.getMaskBit(m1, 3));
    try std.testing.expect(!rx_mod.getMaskBit(m1, 0));
    try std.testing.expect(!rx_mod.getMaskBit(m1, 9));

    try std.testing.expectEqual(@as(i32, -(3 + 4)), ri[2]);
    try std.testing.expectEqual(@as(i32, -(3 + 5)), ri[3]);

    // Row 4 (`allowed == 2`) must be an exact bitmask allowing ONLY tokens 6 and 7
    try std.testing.expect(ri[4] >= 0);
    const m4 = masks[@as(usize, @intCast(ri[4])) * mw .. (@as(usize, @intCast(ri[4])) + 1) * mw];
    try std.testing.expect(rx_mod.getMaskBit(m4, 6));
    try std.testing.expect(rx_mod.getMaskBit(m4, 7));
    try std.testing.expect(!rx_mod.getMaskBit(m4, 8));

    try std.testing.expectEqual(@as(i32, -(3 + 8)), ri[5]);
    try std.testing.expectEqual(@as(i32, -(3 + 0)), ri[6]);

    const tel = worker.readHyperGrammarTelemetry();
    try std.testing.expectEqual(@as(u64, 5), tel.hyper_grammar_singleton_sentinels);

    worker.stop();
}

test "Hyper-Grammar: forced-run unroller, interior spliceForcedRunPrefix, and terminal suffix instant emit on JSON tool calls" {
    const alloc = std.testing.allocator;
    const slices = [_][]const u8{
        "<|eot|>", // 0 (EOS)
        "{\"name\": \"", // 1
        "read_file", // 2
        "edit_file", // 3
        "\", \"input\": {", // 4
        "\"path\": \"", // 5
        "foo.zig", // 6
        "bar.zig", // 7
        "\"}", // 8
        "}\n", // 9
        "draft_x", // 10
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    const layout = computeMailboxLayout(@intCast(vocab.vocab_size), 32, 16).?;
    const arena = try alloc.alignedAlloc(u8, 64, layout.total_bytes);
    defer alloc.free(arena);
    initMailboxArena(arena, layout, 100 * std.time.ns_per_ms);

    var worker = try AsyncGrammarWorker.init(alloc, arena.ptr, arena.len, &vocab);
    defer worker.deinit();
    try worker.start();

    const tool_rx = "^\\{\"name\": \"(read_file|edit_file)\", \"input\": \\{\"path\": \"(foo\\.zig|bar\\.zig)\"\\}\\}\n$";
    try worker.registerSlot(0, 99, .{ .regex = try rx_mod.RegexEvaluator.init(alloc, tool_rx) });

    // 1. Initial forced prefix: `{"name": "` (1 forced token), then stops at `allowed == 2` (`read_file` | `edit_file`)
    const run0 = try worker.probeForcedRunSync(0, 99, DEFAULT_HYPER_GRAMMAR_MAX_RUN, false);
    try std.testing.expectEqual(@as(usize, 1), run0.len);
    try std.testing.expectEqual(@as(i32, 1), run0.tokens[0]);
    try std.testing.expect(!run0.is_terminal);
    try std.testing.expectEqual(@as(usize, 2), run0.next_allowed_count);

    // Commit token 1 (`{"name": "`) -> now at stochastic branch (`allowed == 2`), unroller MUST return len == 0 (0-KL exact!)
    try std.testing.expectEqual(StepOutcome.advanced, try worker.advanceDirectSync(0, 99, 1));
    const run_stoch = try worker.probeForcedRunSync(0, 99, DEFAULT_HYPER_GRAMMAR_MAX_RUN, false);
    try std.testing.expectEqual(@as(usize, 0), run_stoch.len);
    try std.testing.expect(!run_stoch.is_terminal);
    try std.testing.expectEqual(@as(usize, 2), run_stoch.next_allowed_count);

    // Splice with empty forced run preserves 0-KL baseline batch (lm_head_start_row == 0, zero rows skipped)
    const base_plan = spliceForcedRunPrefix(1, run_stoch, &[_]i32{ 2, 4, 5 }, null, 64);
    try std.testing.expectEqual(@as(usize, 4), base_plan.total_m);
    try std.testing.expectEqual(@as(usize, 0), base_plan.forced_len);
    try std.testing.expectEqual(@as(usize, 3), base_plan.draft_len);
    try std.testing.expectEqual(@as(usize, 0), base_plan.lm_head_start_row);
    try std.testing.expectEqual(@as(usize, 4), base_plan.lm_head_rows);
    for (0..base_plan.total_m) |r| try std.testing.expect(!base_plan.skip_lm_head[r]);

    // 2. Commit tool name token 2 (`read_file`) -> interior forced run extracts `", "input": {` + `"path": "` (2 forced tokens)!
    try std.testing.expectEqual(StepOutcome.advanced, try worker.advanceDirectSync(0, 99, 2));
    const run_mid = try worker.probeForcedRunSync(0, 99, DEFAULT_HYPER_GRAMMAR_MAX_RUN, false);
    try std.testing.expectEqual(@as(usize, 2), run_mid.len);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 4, 5 }, run_mid.slice());
    try std.testing.expect(!run_mid.is_terminal);
    try std.testing.expectEqual(@as(usize, 2), run_mid.next_allowed_count);

    // Splice interior forced run into M <= 64 verify batch with speculative drafts `[6 ("foo.zig"), 8 ("\"}")] `
    const mid_plan = spliceForcedRunPrefix(2, run_mid, &[_]i32{ 6, 8 }, null, 64);
    try std.testing.expectEqual(@as(usize, 5), mid_plan.total_m);
    try std.testing.expectEqual(@as(usize, 2), mid_plan.forced_len);
    try std.testing.expectEqual(@as(usize, 2), mid_plan.draft_len);
    try std.testing.expectEqual(@as(i32, 5), mid_plan.draft_anchor_tok);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 2, 4, 5, 6, 8 }, mid_plan.tokensSlice());
    try std.testing.expectEqualSlices(i8, &[_]i8{ -1, 0, 1, 2, 3 }, mid_plan.parentsSlice());
    // Rows 0 and 1 skip lm_head (outputs guaranteed 4 and 5); lm_head starts at row 2 (`"path": "`)!
    try std.testing.expect(mid_plan.skip_lm_head[0]);
    try std.testing.expect(mid_plan.skip_lm_head[1]);
    try std.testing.expect(!mid_plan.skip_lm_head[2]);
    try std.testing.expect(!mid_plan.skip_lm_head[3]);
    try std.testing.expect(!mid_plan.skip_lm_head[4]);
    try std.testing.expectEqual(@as(usize, 2), mid_plan.lm_head_start_row);
    try std.testing.expectEqual(@as(usize, 3), mid_plan.lm_head_rows);

    // 3. Advance through interior forced run + argument `foo.zig` -> terminal forced suffix `"}`, `}\n`, `<|eot|>`!
    try std.testing.expectEqual(StepOutcome.advanced, try worker.advanceDirectSync(0, 99, 4));
    try std.testing.expectEqual(StepOutcome.advanced, try worker.advanceDirectSync(0, 99, 5));
    try std.testing.expectEqual(StepOutcome.advanced, try worker.advanceDirectSync(0, 99, 6));

    const run_term = try worker.probeForcedRunSync(0, 99, DEFAULT_HYPER_GRAMMAR_MAX_RUN, true);
    try std.testing.expect(run_term.is_terminal);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 8, 9, 0 }, run_term.slice());
    try std.testing.expectEqual(@as(usize, 0), run_term.next_allowed_count);

    // Telemetry accurately tracked all forced tokens (1 + 2 + 3 = 6) and 1 terminal instant emit
    const tel = worker.readHyperGrammarTelemetry();
    try std.testing.expectEqual(@as(u64, 6), tel.hyper_grammar_forced_tokens);
    try std.testing.expectEqual(@as(u64, 1), tel.hyper_grammar_terminal_emits);

    worker.stop();
}
