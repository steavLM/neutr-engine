// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_grammar_pda.zig
//
// Wave 8 Competitive Gap #2B — Pure-Zig Zero-Dependency Schema Compiler for
// Meta Muse Glimmer 1.5 (V = 202,048):
//   - OpenAI response_format: {type: "json_object"}
//   - OpenAI response_format: {type: "json_schema", json_schema: {schema: ...}}
//     (object, properties, required, optional, string, integer, number, boolean,
//      null, enum, const, array, nullable unions, local $ref/$defs, nested up to depth 8)
//   - OpenAI tools + tool_choice ("required" or named tool) -> ATEM & JSON tool PDAs
//
// Outputs ready-to-upload CUDA C-ABI structs matching Track 3 byte-for-byte:
//   - glimmer/strata_glimmer_warp_pda.cuh  (WarpPdaTable = 144,256 B <= 256 KiB,
//       token_trans_cls[202048] = 197.3125 KiB, WarpPdaCursor, WarpPdaPruneOut,
//       WarpPdaSpliceResult, WarpPdaCommitResult)
//   - glimmer/strata_glimmer_lm_unified.cuh (HierMaskNode128B = 128 B/node,
//       HierMaskEscapeView, HierMask202KView, token_class[202048] = 394.625 KiB)
//
// Performance & Cache Architecture:
//   - Boot-time 202,048-token VocabPreclassifier runs ONCE (< 50 ms).
//   - Per-request compilation updates only schema-promoted singleton tokens
//     incrementally (< 1 ms uncached, < 1 us SHA-256 cache hit).
//   - Zero system-prompt mutation -> RadixCoW KV prefix cache stays 100% hot!
// =============================================================================

const std = @import("std");
const tok_mod = @import("tokenizer.zig");

// =============================================================================
// 1. Track 3 C-ABI Constants & Exact Byte-Parity Structs
// =============================================================================

pub const PDA_VOCAB_SIZE: i32 = 202_048;
pub const PDA_VOCAB_LEN: usize = @intCast(PDA_VOCAB_SIZE);
pub const MAX_STATES: usize = 256;
pub const MAX_TRANS_CLASSES: usize = 256;
pub const CLASS_MASK_WORDS: usize = 8; // 256 / 32 = 8 u32
pub const MAX_STACK_DEPTH: usize = 8; // 8 x 8-bit = 64 bits
pub const MAX_SPLICE_M: usize = 54; // M <= 54 verify pass
pub const INVALID_STATE: u8 = 0xFF;
pub const CLS_INVALID: u8 = 0;

pub const TOKEN_TRANS_CLS_BYTES: usize = PDA_VOCAB_LEN * @sizeOf(u8); // 202,048 B = 197.3125 KiB
pub const HIER_STATIC_CLASSES: i32 = 1024;
pub const HIER_STATIC_WORDS: usize = 32; // 32 * 4B = 128 B/node
pub const HIER_ESCAPE_TOKEN_CLS: u16 = 0xFFFF;
pub const HIER_TOKEN_CLASS_BYTES: usize = PDA_VOCAB_LEN * @sizeOf(u16); // 404,096 B = 394.625 KiB
pub const DENSE_MASK_WORDS_202K: usize = (PDA_VOCAB_LEN + 31) / 32; // 6,314 words
pub const DENSE_MASK_BYTES_202K: usize = (PDA_VOCAB_LEN + 7) / 8; // 25,256 B

// PDA Stack Operations (2-bit opcode in bits [9:8] of u16 transition entry)
pub const PDA_OP_NOP: u8 = 0;
pub const PDA_OP_PUSH: u8 = 1; // push ret_state_lut[aux] (fails if depth == 8)
pub const PDA_OP_POP_MATCH: u8 = 2; // require top == ret_state_lut[aux], pop, -> next_state
pub const PDA_OP_POP_RET: u8 = 3; // pop ret_s, -> ret_s (if aux != 0, check ret_s == lut[aux])

// Per-state precomputation flags
pub const STATE_FLAG_HAS_POP: u8 = 1 << 0;
pub const STATE_FLAG_HAS_PUSH: u8 = 1 << 1;

pub inline fn encodePdaEntry(next_state: u8, op: u8, aux: u8) u16 {
    return @as(u16, next_state) |
        (@as(u16, op & 0x3) << 8) |
        (@as(u16, aux & 0x3F) << 10);
}

pub inline fn pdaInvalidEntry() u16 {
    return @as(u16, INVALID_STATE);
}

/// Exact C-ABI match for glimmer_warp_pda::WarpPdaTable (144,256 B, align 16).
pub const WarpPdaTable = extern struct {
    trans: [MAX_STATES][MAX_TRANS_CLASSES]u16 align(16),
    state_fast_mask: [MAX_STATES][CLASS_MASK_WORDS]u32,
    state_fast_valid_cnt: [MAX_STATES]u32,
    state_fast_forced_tok: [MAX_STATES]i32,
    state_fast_forced_entry: [MAX_STATES]u16,
    state_flags: [MAX_STATES]u8,
    cls_tok_count: [MAX_TRANS_CLASSES]u32,
    cls_unique_tok: [MAX_TRANS_CLASSES]i32,
    ret_state_lut: [64]u8,
    num_states: u8,
    num_classes: u8,
    num_cls_words: u8,
    start_state: u8,
    accept_state: u8,
    pad: [59]u8,
};

/// Contiguous 346,304-byte wire payload uploaded directly to CUDA `glimmer_wave8_set_slot_warp_pda`!
/// Exact byte layout matching `GLIMMER_W8_WARP_PDA_TABLE_PLUS_CLS_BYTES` in `glimmer_wave8_cabi.h`:
///   - offset       0: `table: WarpPdaTable`          (144,256 B, align 16)
///   - offset 144,256: `token_trans_cls: [202_048]u8` (202,048 B, align 16)
pub const WarpPdaWirePayload = extern struct {
    table: WarpPdaTable,
    token_trans_cls: [PDA_VOCAB_LEN]u8 align(16),
};

/// Exact C-ABI match for glimmer_warp_pda::WarpPdaCursor (16 B, align 16).
pub const WarpPdaCursor = extern struct {
    stack: u64 align(16),
    state: u8,
    pad: [7]u8 = .{0} ** 7,
};

/// Exact C-ABI match for glimmer_warp_pda::WarpPdaPruneOut (48 B, align 16).
pub const WarpPdaPruneOut = extern struct {
    valid_cls_mask: [CLASS_MASK_WORDS]u32 align(16),
    valid_tok_count: u32,
    forced_tok_id: i32,
    pad: [2]u32 = .{ 0, 0 },
};

/// Exact C-ABI match for glimmer_warp_pda::WarpPdaSpliceResult (2,736 B, align 16).
pub const WarpPdaSpliceResult = extern struct {
    tokens: [MAX_SPLICE_M]i32 align(16),
    is_forced: [MAX_SPLICE_M]u8,
    states: [MAX_SPLICE_M]u8,
    stacks: [MAX_SPLICE_M]u64,
    valid_tok_counts: [MAX_SPLICE_M]u32,
    valid_cls_masks: [MAX_SPLICE_M][CLASS_MASK_WORDS]u32,
    total_m: i32,
    forced_count: i32,
    stochastic_count: i32,
    grammar_rejected_df2: i32,
    reached_accept: i32,
    end_state: u8,
    pad: [3]u8,
    end_stack: u64,
};

/// Exact C-ABI match for glimmer_warp_pda::WarpPdaCommitResult (256 B, align 16).
pub const WarpPdaCommitResult = extern struct {
    committed_len: i32 align(16),
    committed_forced: i32,
    committed_stochastic: i32,
    committed_tokens: [MAX_SPLICE_M]i32,
    grammar_desync: u32 = 0, // offset 228 (reuses pre-align16 pad; 1 iff resampled token violated PDA!)
    next_cursor: WarpPdaCursor,
};

/// Exact C-ABI match for glimmer_lm_unified::HierMaskNode128B (128 B, align 16).
pub const HierMaskNode128B = extern struct {
    class_active: [HIER_STATIC_WORDS]u32 align(16),
};

/// Exact C-ABI match for glimmer_lm_unified::HierMaskEscapeView (24 B, align 8).
pub const HierMaskEscapeView = extern struct {
    ext_class_active: ?[*]const u32 = null,
    ext_num_classes: i32 = 0,
    escape_token_bits: ?[*]const u32 = null,
};

/// Exact C-ABI match for glimmer_lm_unified::HierMask202KView (40 B, align 8).
pub const HierMask202KView = extern struct {
    token_class: ?[*]const u16 = null,
    vocab_size: i32 = PDA_VOCAB_SIZE,
    escape: HierMaskEscapeView = .{},
};

// Compile-time exact C-ABI parity assertions vs nvcc on strata_glimmer_warp_pda.cuh
// & strata_glimmer_lm_unified.cuh!
comptime {
    if (TOKEN_TRANS_CLS_BYTES != 202_048) @compileError("TOKEN_TRANS_CLS_BYTES must be 202048");
    if (HIER_TOKEN_CLASS_BYTES != 404_096) @compileError("HIER_TOKEN_CLASS_BYTES must be 404096");

    // WarpPdaTable (144,256 B, align 16, <= 256 KiB)
    if (@sizeOf(WarpPdaTable) != 144_256) @compileError("WarpPdaTable size mismatch");
    if (@sizeOf(WarpPdaTable) > 256 * 1024) @compileError("WarpPdaTable exceeds 256 KiB");
    if (@alignOf(WarpPdaTable) != 16) @compileError("WarpPdaTable align mismatch");
    if (@offsetOf(WarpPdaTable, "trans") != 0) @compileError("WarpPdaTable.trans offset mismatch");
    if (@offsetOf(WarpPdaTable, "state_fast_mask") != 131_072) @compileError("WarpPdaTable.state_fast_mask offset mismatch");
    if (@offsetOf(WarpPdaTable, "state_fast_valid_cnt") != 139_264) @compileError("WarpPdaTable.state_fast_valid_cnt offset mismatch");
    if (@offsetOf(WarpPdaTable, "state_fast_forced_tok") != 140_288) @compileError("WarpPdaTable.state_fast_forced_tok offset mismatch");
    if (@offsetOf(WarpPdaTable, "state_fast_forced_entry") != 141_312) @compileError("WarpPdaTable.state_fast_forced_entry offset mismatch");
    if (@offsetOf(WarpPdaTable, "state_flags") != 141_824) @compileError("WarpPdaTable.state_flags offset mismatch");
    if (@offsetOf(WarpPdaTable, "cls_tok_count") != 142_080) @compileError("WarpPdaTable.cls_tok_count offset mismatch");
    if (@offsetOf(WarpPdaTable, "cls_unique_tok") != 143_104) @compileError("WarpPdaTable.cls_unique_tok offset mismatch");
    if (@offsetOf(WarpPdaTable, "ret_state_lut") != 144_128) @compileError("WarpPdaTable.ret_state_lut offset mismatch");
    if (@offsetOf(WarpPdaTable, "num_states") != 144_192) @compileError("WarpPdaTable.num_states offset mismatch");
    if (@offsetOf(WarpPdaTable, "num_classes") != 144_193) @compileError("WarpPdaTable.num_classes offset mismatch");
    if (@offsetOf(WarpPdaTable, "num_cls_words") != 144_194) @compileError("WarpPdaTable.num_cls_words offset mismatch");
    if (@offsetOf(WarpPdaTable, "start_state") != 144_195) @compileError("WarpPdaTable.start_state offset mismatch");
    if (@offsetOf(WarpPdaTable, "accept_state") != 144_196) @compileError("WarpPdaTable.accept_state offset mismatch");
    if (@offsetOf(WarpPdaTable, "pad") != 144_197) @compileError("WarpPdaTable.pad offset mismatch");

    // WarpPdaWirePayload (346,304 B = 144,256 + 202,048, align 16)
    if (@sizeOf(WarpPdaWirePayload) != 346_304 or
        @sizeOf(WarpPdaWirePayload) != @sizeOf(WarpPdaTable) + 202_048 or
        @alignOf(WarpPdaWirePayload) != 16 or
        @offsetOf(WarpPdaWirePayload, "table") != 0 or
        @offsetOf(WarpPdaWirePayload, "token_trans_cls") != 144_256)
    {
        @compileError("WarpPdaWirePayload ABI mismatch (expected 346,304 B = 144,256 + 202,048)");
    }

    // WarpPdaCursor (16 B, align 16)
    if (@sizeOf(WarpPdaCursor) != 16 or @alignOf(WarpPdaCursor) != 16) @compileError("WarpPdaCursor size/align mismatch");
    if (@offsetOf(WarpPdaCursor, "stack") != 0 or @offsetOf(WarpPdaCursor, "state") != 8 or @offsetOf(WarpPdaCursor, "pad") != 9) {
        @compileError("WarpPdaCursor offset mismatch");
    }

    // WarpPdaPruneOut (48 B, align 16)
    if (@sizeOf(WarpPdaPruneOut) != 48 or @alignOf(WarpPdaPruneOut) != 16) @compileError("WarpPdaPruneOut size/align mismatch");
    if (@offsetOf(WarpPdaPruneOut, "valid_cls_mask") != 0 or @offsetOf(WarpPdaPruneOut, "valid_tok_count") != 32 or
        @offsetOf(WarpPdaPruneOut, "forced_tok_id") != 36 or @offsetOf(WarpPdaPruneOut, "pad") != 40)
    {
        @compileError("WarpPdaPruneOut offset mismatch");
    }

    // WarpPdaSpliceResult (2,736 B, align 16)
    if (@sizeOf(WarpPdaSpliceResult) != 2_736 or @alignOf(WarpPdaSpliceResult) != 16) {
        @compileError("WarpPdaSpliceResult size/align mismatch");
    }
    if (@offsetOf(WarpPdaSpliceResult, "tokens") != 0 or
        @offsetOf(WarpPdaSpliceResult, "is_forced") != 216 or
        @offsetOf(WarpPdaSpliceResult, "states") != 270 or
        @offsetOf(WarpPdaSpliceResult, "stacks") != 328 or
        @offsetOf(WarpPdaSpliceResult, "valid_tok_counts") != 760 or
        @offsetOf(WarpPdaSpliceResult, "valid_cls_masks") != 976 or
        @offsetOf(WarpPdaSpliceResult, "total_m") != 2_704 or
        @offsetOf(WarpPdaSpliceResult, "forced_count") != 2_708 or
        @offsetOf(WarpPdaSpliceResult, "stochastic_count") != 2_712 or
        @offsetOf(WarpPdaSpliceResult, "grammar_rejected_df2") != 2_716 or
        @offsetOf(WarpPdaSpliceResult, "reached_accept") != 2_720 or
        @offsetOf(WarpPdaSpliceResult, "end_state") != 2_724 or
        @offsetOf(WarpPdaSpliceResult, "pad") != 2_725 or
        @offsetOf(WarpPdaSpliceResult, "end_stack") != 2_728)
    {
        @compileError("WarpPdaSpliceResult offset mismatch");
    }

    // WarpPdaCommitResult (256 B, align 16)
    if (@sizeOf(WarpPdaCommitResult) != 256 or @alignOf(WarpPdaCommitResult) != 16) {
        @compileError("WarpPdaCommitResult size/align mismatch");
    }
    if (@offsetOf(WarpPdaCommitResult, "committed_len") != 0 or
        @offsetOf(WarpPdaCommitResult, "committed_forced") != 4 or
        @offsetOf(WarpPdaCommitResult, "committed_stochastic") != 8 or
        @offsetOf(WarpPdaCommitResult, "committed_tokens") != 12 or
        @offsetOf(WarpPdaCommitResult, "grammar_desync") != 228 or
        @offsetOf(WarpPdaCommitResult, "next_cursor") != 240)
    {
        @compileError("WarpPdaCommitResult offset mismatch");
    }

    // HierMask-202K structs (128 B, 24 B, 40 B)
    if (@sizeOf(HierMaskNode128B) != 128 or @alignOf(HierMaskNode128B) != 16 or @offsetOf(HierMaskNode128B, "class_active") != 0) {
        @compileError("HierMaskNode128B ABI mismatch");
    }
    if (@sizeOf(HierMaskEscapeView) != 24 or @alignOf(HierMaskEscapeView) != 8 or
        @offsetOf(HierMaskEscapeView, "ext_class_active") != 0 or
        @offsetOf(HierMaskEscapeView, "ext_num_classes") != 8 or
        @offsetOf(HierMaskEscapeView, "escape_token_bits") != 16)
    {
        @compileError("HierMaskEscapeView ABI mismatch");
    }
    if (@sizeOf(HierMask202KView) != 40 or @alignOf(HierMask202KView) != 8 or
        @offsetOf(HierMask202KView, "token_class") != 0 or
        @offsetOf(HierMask202KView, "vocab_size") != 8 or
        @offsetOf(HierMask202KView, "escape") != 16)
    {
        @compileError("HierMask202KView ABI mismatch");
    }
}

// =============================================================================
// 2. Register-Only 8-Deep PDA Stack & CPU Reference Primitives (Track 3 Parity)
// =============================================================================

pub inline fn pdaStackDepth(stack: u64) i32 {
    var d: i32 = 0;
    var s: u64 = stack;
    inline for (0..MAX_STACK_DEPTH) |_| {
        if ((s & 0xFF) != 0) d += 1;
        s >>= 8;
    }
    return d;
}

pub inline fn pdaCanTransition(entry: u16, stack: u64, ret_lut: *const [64]u8) bool {
    const next_s: u8 = @truncate(entry & 0xFF);
    if (next_s == INVALID_STATE) return false;
    const op: u8 = @truncate((entry >> 8) & 0x3);
    const aux: u8 = @truncate((entry >> 10) & 0x3F);
    if (op == PDA_OP_NOP) return true;
    if (op == PDA_OP_PUSH) {
        return (stack & 0xFF00_0000_0000_0000) == 0;
    }
    if (stack == 0) return false;
    const top: u8 = @truncate(stack & 0xFF);
    if (op == PDA_OP_POP_MATCH) {
        return top == ret_lut[aux];
    }
    return (aux == 0) or (top == ret_lut[aux]);
}

pub inline fn pdaApplyTransition(entry: u16, state: *u8, stack: *u64, ret_lut: *const [64]u8) bool {
    if (!pdaCanTransition(entry, stack.*, ret_lut)) return false;
    const next_s: u8 = @truncate(entry & 0xFF);
    const op: u8 = @truncate((entry >> 8) & 0x3);
    const aux: u8 = @truncate((entry >> 10) & 0x3F);
    if (op == PDA_OP_NOP) {
        state.* = next_s;
    } else if (op == PDA_OP_PUSH) {
        const sym = ret_lut[aux];
        stack.* = (stack.* << 8) | @as(u64, sym);
        state.* = next_s;
    } else if (op == PDA_OP_POP_MATCH) {
        stack.* >>= 8;
        state.* = next_s;
    } else {
        const popped: u8 = @truncate(stack.* & 0xFF);
        stack.* >>= 8;
        state.* = popped;
    }
    return true;
}

pub fn initEmptyPdaTable(tbl: *WarpPdaTable) void {
    @memset(std.mem.asBytes(tbl), 0);
    for (0..MAX_STATES) |s| {
        @memset(&tbl.trans[s], pdaInvalidEntry());
        tbl.state_fast_forced_tok[s] = -1;
        tbl.state_fast_forced_entry[s] = pdaInvalidEntry();
    }
    @memset(&tbl.cls_unique_tok, -1);
}

/// Full-vocab reference finalizer matching Track 3's finalize_pda_class_stats verbatim.
pub fn finalizePdaClassStatsFull(token_trans_cls: []const u8, tbl: *WarpPdaTable) void {
    @memset(&tbl.cls_tok_count, 0);
    @memset(&tbl.cls_unique_tok, -1);
    for (token_trans_cls, 0..) |c, v| {
        tbl.cls_tok_count[c] += 1;
        if (tbl.cls_tok_count[c] == 1) {
            tbl.cls_unique_tok[c] = @intCast(v);
        } else {
            tbl.cls_unique_tok[c] = -1;
        }
    }
    finalizeStateFastTables(tbl);
}

/// Fast per-state O(1) fast-path table precomputation (assumes cls_tok_count & cls_unique_tok are already exact!).
pub fn finalizeStateFastTables(tbl: *WarpPdaTable) void {
    finalizeStateFastTablesImpl(tbl, true);
}

fn finalizeStateFastTablesActiveOnly(tbl: *WarpPdaTable) void {
    finalizeStateFastTablesImpl(tbl, false);
}

fn finalizeStateFastTablesImpl(tbl: *WarpPdaTable, clear_inactive: bool) void {
    const nc: usize = if (tbl.num_classes > 0) @as(usize, tbl.num_classes) else MAX_TRANS_CLASSES;
    var n_words: usize = (nc + 31) >> 5;
    if (n_words == 0) n_words = 1;
    if (n_words > CLASS_MASK_WORDS) n_words = CLASS_MASK_WORDS;
    tbl.num_cls_words = @intCast(n_words);

    const ns: usize = if (tbl.num_states > 0) @as(usize, tbl.num_states) else MAX_STATES;
    const state_limit: usize = if (clear_inactive) MAX_STATES else ns;
    for (0..state_limit) |s| {
        @memset(&tbl.state_fast_mask[s], 0);
        tbl.state_fast_valid_cnt[s] = 0;
        tbl.state_fast_forced_tok[s] = -1;
        tbl.state_fast_forced_entry[s] = pdaInvalidEntry();
        tbl.state_flags[s] = 0;
        if (s >= ns) continue;

        var flags: u8 = 0;
        var cnt: u32 = 0;
        var uniq: i32 = -1;
        var uniq_en: u16 = pdaInvalidEntry();
        for (0..nc) |c| {
            const entry = tbl.trans[s][c];
            const next_s: u8 = @truncate(entry & 0xFF);
            if (next_s == INVALID_STATE) continue;
            const op: u8 = @truncate((entry >> 8) & 0x3);
            if (op == PDA_OP_POP_MATCH or op == PDA_OP_POP_RET) {
                flags |= STATE_FLAG_HAS_POP;
            } else {
                if (op == PDA_OP_PUSH) flags |= STATE_FLAG_HAS_PUSH;
                tbl.state_fast_mask[s][c >> 5] |= (@as(u32, 1) << @as(u5, @intCast(c & 31)));
                const c_cnt = tbl.cls_tok_count[c];
                cnt += c_cnt;
                if (c_cnt == 1) {
                    uniq = tbl.cls_unique_tok[c];
                    uniq_en = entry;
                }
            }
        }
        tbl.state_flags[s] = flags;
        tbl.state_fast_valid_cnt[s] = cnt;
        if ((flags & STATE_FLAG_HAS_POP) == 0 and cnt == 1) {
            tbl.state_fast_forced_tok[s] = uniq;
            tbl.state_fast_forced_entry[s] = uniq_en;
        }
    }
}

pub const StateEvalResult = struct {
    valid_cls_mask: [CLASS_MASK_WORDS]u32,
    valid_tok_count: u32,
    forced_tok_id: i32,
};

/// Exact CPU mirror of Track 3's warp_eval_state_valid_classes!
pub fn evalStateValidClassesCpu(tbl: *const WarpPdaTable, state: u8, stack: u64) StateEvalResult {
    var out = StateEvalResult{
        .valid_cls_mask = .{0} ** CLASS_MASK_WORDS,
        .valid_tok_count = 0,
        .forced_tok_id = -1,
    };
    if (state == INVALID_STATE) return out;

    const flags = tbl.state_flags[state];
    const can_fast = ((flags & STATE_FLAG_HAS_POP) == 0) and
        (((flags & STATE_FLAG_HAS_PUSH) == 0) or ((stack & 0xFF00_0000_0000_0000) == 0));
    if (can_fast) {
        out.valid_cls_mask = tbl.state_fast_mask[state];
        out.valid_tok_count = tbl.state_fast_valid_cnt[state];
        out.forced_tok_id = tbl.state_fast_forced_tok[state];
        return out;
    }

    const n_words: usize = @min(@as(usize, tbl.num_cls_words), CLASS_MASK_WORDS);
    var total_cnt: u32 = 0;
    var best_uniq: i32 = -1;
    for (0..n_words) |w| {
        var word: u32 = 0;
        for (0..32) |bit| {
            const c = (w << 5) + bit;
            const entry = tbl.trans[state][c];
            if (pdaCanTransition(entry, stack, &tbl.ret_state_lut)) {
                word |= (@as(u32, 1) << @as(u5, @intCast(bit)));
                const cnt = tbl.cls_tok_count[c];
                total_cnt += cnt;
                if (cnt == 1) {
                    const u = tbl.cls_unique_tok[c];
                    if (u > best_uniq) best_uniq = u;
                }
            }
        }
        out.valid_cls_mask[w] = word;
    }
    out.valid_tok_count = total_cnt;
    out.forced_tok_id = if (total_cnt == 1) best_uniq else -1;
    return out;
}

/// Exact CPU mirror of k_warppda_prune_classes (emits both WarpPdaPruneOut & HierMaskNode128B!).
pub fn pruneClassesCpu(tbl: *const WarpPdaTable, cursor: WarpPdaCursor) struct {
    prune: WarpPdaPruneOut,
    hier_mask: HierMaskNode128B,
} {
    const ev = evalStateValidClassesCpu(tbl, cursor.state, cursor.stack);
    var hm = HierMaskNode128B{ .class_active = .{0} ** HIER_STATIC_WORDS };
    for (0..CLASS_MASK_WORDS) |w| {
        hm.class_active[w] = ev.valid_cls_mask[w];
    }
    return .{
        .prune = .{
            .valid_cls_mask = ev.valid_cls_mask,
            .valid_tok_count = ev.valid_tok_count,
            .forced_tok_id = ev.forced_tok_id,
        },
        .hier_mask = hm,
    };
}

/// Exact CPU mirror of k_warppda_prune_dense_202k (writes 6,314 u32 words = 25,256 B).
pub fn pruneDense202kCpu(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    cursor: WarpPdaCursor,
    out_dense_bits: []u32,
) void {
    const ev = evalStateValidClassesCpu(tbl, cursor.state, cursor.stack);
    const v_len = token_trans_cls.len;
    const n_words = (v_len + 31) >> 5;
    std.debug.assert(out_dense_bits.len >= n_words);
    for (0..n_words) |widx| {
        var bits: u32 = 0;
        const base = widx << 5;
        for (0..32) |b| {
            const v = base + b;
            if (v >= v_len) break;
            const cls = token_trans_cls[v];
            const ok = ((ev.valid_cls_mask[cls >> 5] >> @as(u5, @intCast(cls & 31))) & 1) != 0;
            if (ok) bits |= (@as(u32, 1) << @as(u5, @intCast(b)));
        }
        out_dense_bits[widx] = bits;
    }
}

/// Exact CPU mirror of glimmer_lm_unified::hier_mask_is_allowed_scalar!
pub fn hierMaskIsAllowedScalarCpu(
    node_mask: ?*const HierMaskNode128B,
    hm: HierMask202KView,
    global_v: i32,
) bool {
    const tc = hm.token_class orelse return true;
    if (global_v < 0 or global_v >= hm.vocab_size) return false;
    const cls = tc[@intCast(global_v)];
    if (cls < @as(u16, @intCast(HIER_STATIC_CLASSES))) {
        const nm = node_mask orelse return true;
        const w = nm.class_active[cls >> 5];
        return ((w >> @as(u5, @intCast(cls & 31))) & 1) != 0;
    }
    if (cls == HIER_ESCAPE_TOKEN_CLS) {
        const esc = hm.escape.escape_token_bits orelse return false;
        const uv: u32 = @intCast(global_v);
        const w = esc[uv >> 5];
        return ((w >> @as(u5, @intCast(uv & 31))) & 1) != 0;
    }
    const ext_idx: i32 = @as(i32, cls) - HIER_STATIC_CLASSES;
    const ext_ptr = hm.escape.ext_class_active orelse return false;
    if (ext_idx < 0 or ext_idx >= hm.escape.ext_num_classes) return false;
    const uext: u32 = @intCast(ext_idx);
    const w = ext_ptr[uext >> 5];
    return ((w >> @as(u5, @intCast(uext & 31))) & 1) != 0;
}

/// Exact CPU reference simulator matching Track 3's GPU k_warppda_forced_splice BYTE-FOR-BYTE!
pub fn forcedSpliceCpu(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    init_cursor: WarpPdaCursor,
    df2_tokens: []const i32,
    m_max: i32,
) WarpPdaSpliceResult {
    var res: WarpPdaSpliceResult = std.mem.zeroes(WarpPdaSpliceResult);
    const m_cap: usize = @intCast(@min(@max(m_max, 0), @as(i32, MAX_SPLICE_M)));

    var cur_state = init_cursor.state;
    var cur_stack = init_cursor.stack;
    var m: usize = 0;
    var df_idx: usize = 0;
    var forced_cnt: i32 = 0;
    var stoch_cnt: i32 = 0;
    var rej_df2: i32 = 0;
    var hit_accept: i32 = 0;

    while (m < m_cap) {
        const ev = evalStateValidClassesCpu(tbl, cur_state, cur_stack);
        if (ev.valid_tok_count == 0) {
            if (cur_state == tbl.accept_state and cur_stack == 0) {
                hit_accept = 1;
            }
            break;
        }

        res.states[m] = cur_state;
        res.stacks[m] = cur_stack;
        res.valid_tok_counts[m] = ev.valid_tok_count;

        if (ev.valid_tok_count == 1 and ev.forced_tok_id >= 0 and ev.forced_tok_id < @as(i32, @intCast(token_trans_cls.len))) {
            const forced_v = ev.forced_tok_id;
            const entry: u16 = if (tbl.state_fast_forced_tok[cur_state] == forced_v)
                tbl.state_fast_forced_entry[cur_state]
            else blk: {
                const cls = token_trans_cls[@intCast(forced_v)];
                break :blk tbl.trans[cur_state][cls];
            };
            res.tokens[m] = forced_v;
            res.is_forced[m] = 1;
            _ = pdaApplyTransition(entry, &cur_state, &cur_stack, &tbl.ret_state_lut);
            m += 1;
            forced_cnt += 1;
        } else {
            res.valid_cls_masks[m] = ev.valid_cls_mask;
            if (df_idx >= df2_tokens.len) {
                break;
            }
            const v_draft = df2_tokens[df_idx];
            var ok_draft = false;
            var entry = pdaInvalidEntry();
            if (v_draft >= 0 and v_draft < @as(i32, @intCast(token_trans_cls.len))) {
                const cls = token_trans_cls[@intCast(v_draft)];
                entry = tbl.trans[cur_state][cls];
                ok_draft = pdaCanTransition(entry, cur_stack, &tbl.ret_state_lut);
            }
            if (!ok_draft) {
                rej_df2 = 1;
                break;
            }
            res.tokens[m] = v_draft;
            res.is_forced[m] = 0;
            _ = pdaApplyTransition(entry, &cur_state, &cur_stack, &tbl.ret_state_lut);
            m += 1;
            df_idx += 1;
            stoch_cnt += 1;
        }
    }

    if (cur_state == tbl.accept_state and cur_stack == 0) {
        hit_accept = 1;
    }

    res.total_m = @intCast(m);
    res.forced_count = forced_cnt;
    res.stochastic_count = stoch_cnt;
    res.grammar_rejected_df2 = rej_df2;
    res.reached_accept = hit_accept;
    res.end_state = cur_state;
    res.end_stack = cur_stack;
    return res;
}

// =============================================================================
// Hyper-Grammar: Maximal Forced-Run Unroller, Singleton Sentinel & M<=64 Splice
// =============================================================================

pub const HYPER_GRAMMAR_DEFAULT_MAX_RUN: usize = 32;
pub const HYPER_GRAMMAR_MAX_M: usize = 64;
pub const HYPER_GRAMMAR_SINGLETON_BASE: i32 = -3;

/// Encodes a WarpPDA deterministic forced token (`valid_tok_count == 1`) into a
/// zero-byte mailbox singleton sentinel `-(3 + forced_tok_id)`.
pub inline fn pdaSingletonSentinel(ev: StateEvalResult) ?i32 {
    if (ev.valid_tok_count != 1 or ev.forced_tok_id < 0) return null;
    if (ev.forced_tok_id > std.math.maxInt(i32) - 3) return null;
    return -(3 + ev.forced_tok_id);
}

/// Maximal deterministic forced-token chain (`valid_tok_count == 1`) extracted in
/// O(1) per step from a `WarpPdaTable` (`0.000000 KL` exact).
pub const PdaForcedRun = struct {
    tokens: [HYPER_GRAMMAR_MAX_M - 1]i32 = [_]i32{0} ** (HYPER_GRAMMAR_MAX_M - 1),
    len: usize = 0,
    end_cursor: WarpPdaCursor = .{ .stack = 0, .state = 0 },
    is_terminal: bool = false,
    truncated_at_cap: bool = false,
    next_valid_tok_count: u32 = 0,

    pub fn slice(self: *const PdaForcedRun) []const i32 {
        return self.tokens[0..self.len];
    }
};

/// Unrolls the maximal deterministic forced-token chain from `init_cursor` while
/// `evalStateValidClassesCpu(...).valid_tok_count == 1`, bounded by `max_run <= 63`.
/// Halts immediately with `len == 0` when the starting state has `valid_tok_count != 1`
/// (exact `0.000000 KL` equivalence on stochastic states).
pub fn unrollForcedRunCpu(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    init_cursor: WarpPdaCursor,
    max_run: usize,
) PdaForcedRun {
    var out = PdaForcedRun{ .end_cursor = init_cursor };
    const cap = @min(max_run, HYPER_GRAMMAR_MAX_M - 1);
    var cur_state = init_cursor.state;
    var cur_stack = init_cursor.stack;

    while (true) {
        const ev = evalStateValidClassesCpu(tbl, cur_state, cur_stack);
        if (ev.valid_tok_count != 1) {
            out.next_valid_tok_count = ev.valid_tok_count;
            if (ev.valid_tok_count == 0 and cur_state == tbl.accept_state and cur_stack == 0) {
                out.is_terminal = true;
            }
            break;
        }
        if (ev.forced_tok_id < 0 or ev.forced_tok_id >= @as(i32, @intCast(token_trans_cls.len))) {
            out.next_valid_tok_count = ev.valid_tok_count;
            break;
        }
        if (out.len >= cap) {
            out.truncated_at_cap = true;
            out.next_valid_tok_count = 1;
            break;
        }

        const forced_v = ev.forced_tok_id;
        const entry: u16 = if (tbl.state_fast_forced_tok[cur_state] == forced_v)
            tbl.state_fast_forced_entry[cur_state]
        else blk: {
            const cls = token_trans_cls[@intCast(forced_v)];
            break :blk tbl.trans[cur_state][cls];
        };

        out.tokens[out.len] = forced_v;
        out.len += 1;
        _ = pdaApplyTransition(entry, &cur_state, &cur_stack, &tbl.ret_state_lut);

        if (cur_state == tbl.accept_state and cur_stack == 0) {
            const post_ev = evalStateValidClassesCpu(tbl, cur_state, cur_stack);
            if (post_ev.valid_tok_count == 0) {
                out.is_terminal = true;
                out.next_valid_tok_count = 0;
                break;
            }
        }
    }

    out.end_cursor = .{ .stack = cur_stack, .state = cur_state };
    return out;
}

/// Planned `M <= 64` WarpPDA verify batch combining anchor + deterministic forced-run
/// prefix (`skip_lm_head[0..forced_len]` = true) + grammar-valid DFlash drafts.
pub const PdaForcedSpliceBatch = struct {
    verify_tokens: [HYPER_GRAMMAR_MAX_M]i32 = [_]i32{0} ** HYPER_GRAMMAR_MAX_M,
    skip_lm_head: [HYPER_GRAMMAR_MAX_M]bool = [_]bool{false} ** HYPER_GRAMMAR_MAX_M,
    is_forced_token: [HYPER_GRAMMAR_MAX_M]bool = [_]bool{false} ** HYPER_GRAMMAR_MAX_M,
    total_m: usize = 0,
    forced_len: usize = 0,
    draft_len: usize = 0,
    lm_head_start_row: usize = 0,
    lm_head_rows: usize = 0,
    is_terminal_forced: bool = false,
    grammar_rejected_draft: bool = false,
    post_forced_cursor: WarpPdaCursor = .{ .stack = 0, .state = 0 },
    end_cursor: WarpPdaCursor = .{ .stack = 0, .state = 0 },

    pub fn tokensSlice(self: *const PdaForcedSpliceBatch) []const i32 {
        return self.verify_tokens[0..self.total_m];
    }
};

/// Splices a maximal WarpPDA deterministic forced run `[v*_0 .. v*_{r-1}]` at the head
/// of an `M <= 64` verify batch, marking rows `0 .. r-1` for `lm_head` skip, and validates
/// subsequent DFlash drafts starting from `post_forced_cursor`.
pub fn spliceForcedRunPrefixPda(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    anchor_tok: i32,
    init_cursor: WarpPdaCursor,
    df2_drafts: []const i32,
    max_run: usize,
    max_batch_m: usize,
) PdaForcedSpliceBatch {
    const m_cap = @min(@max(max_batch_m, 1), HYPER_GRAMMAR_MAX_M);
    const forced = unrollForcedRunCpu(tbl, token_trans_cls, init_cursor, @min(max_run, m_cap - 1));

    var out = PdaForcedSpliceBatch{
        .is_terminal_forced = forced.is_terminal,
        .post_forced_cursor = forced.end_cursor,
        .end_cursor = forced.end_cursor,
    };
    out.verify_tokens[0] = anchor_tok;
    for (0..forced.len) |i| {
        out.verify_tokens[i + 1] = forced.tokens[i];
        out.is_forced_token[i + 1] = true;
        out.skip_lm_head[i] = true;
    }

    var total: usize = 1 + forced.len;
    var cur_state = forced.end_cursor.state;
    var cur_stack = forced.end_cursor.stack;
    var draft_take: usize = 0;

    if (!forced.is_terminal) {
        for (df2_drafts) |v_draft| {
            if (total >= m_cap) break;
            if (v_draft < 0 or v_draft >= @as(i32, @intCast(token_trans_cls.len))) {
                out.grammar_rejected_draft = true;
                break;
            }
            const cls = token_trans_cls[@intCast(v_draft)];
            const entry = tbl.trans[cur_state][cls];
            if (!pdaCanTransition(entry, cur_stack, &tbl.ret_state_lut)) {
                out.grammar_rejected_draft = true;
                break;
            }
            out.verify_tokens[total] = v_draft;
            out.is_forced_token[total] = false;
            out.skip_lm_head[total] = false;
            _ = pdaApplyTransition(entry, &cur_state, &cur_stack, &tbl.ret_state_lut);
            total += 1;
            draft_take += 1;
        }
    }

    out.total_m = total;
    out.forced_len = forced.len;
    out.draft_len = draft_take;
    out.lm_head_start_row = forced.len;
    out.lm_head_rows = total - forced.len;
    out.end_cursor = .{ .stack = cur_stack, .state = cur_state };
    return out;
}

/// Exact CPU reference simulator matching Track 3's GPU k_warppda_splice_commit BYTE-FOR-BYTE!
pub fn spliceCommitCpu(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    sr: *const WarpPdaSpliceResult,
    stoch_accepted: []const u8,
    stoch_resampled: []const i32,
) WarpPdaCommitResult {
    var cr: WarpPdaCommitResult = std.mem.zeroes(WarpPdaCommitResult);
    var len: usize = 0;
    var n_for: i32 = 0;
    var n_sto: i32 = 0;
    var end_s = sr.end_state;
    var end_stk = sr.end_stack;

    const total: usize = @min(@as(usize, @intCast(@max(sr.total_m, 0))), MAX_SPLICE_M);
    for (0..total) |m| {
        if (len >= MAX_SPLICE_M) break;
        if (sr.is_forced[m] != 0) {
            cr.committed_tokens[len] = sr.tokens[m];
            len += 1;
            n_for += 1;
        } else {
            if (m >= stoch_accepted.len) break;
            if (stoch_accepted[m] != 0) {
                cr.committed_tokens[len] = sr.tokens[m];
                len += 1;
                n_sto += 1;
            } else {
                if (m >= stoch_resampled.len) break;
                const rtok = stoch_resampled[m];
                cr.committed_tokens[len] = rtok;
                len += 1;
                n_sto += 1;
                end_s = sr.states[m];
                end_stk = sr.stacks[m];
                if (rtok >= 0 and rtok < @as(i32, @intCast(token_trans_cls.len))) {
                    const cls = token_trans_cls[@intCast(rtok)];
                    const entry = tbl.trans[end_s][cls];
                    _ = pdaApplyTransition(entry, &end_s, &end_stk, &tbl.ret_state_lut);
                }
                break;
            }
        }
    }

    cr.committed_len = @intCast(len);
    cr.committed_forced = n_for;
    cr.committed_stochastic = n_sto;
    cr.next_cursor = .{ .stack = end_stk, .state = end_s };
    return cr;
}

pub const SequenceVerifyResult = struct {
    legal_steps: usize = 0,
    illegal_steps: usize = 0,
    forced_steps: usize = 0,
    stochastic_steps: usize = 0,
    max_stack_depth: i32 = 0,
    reached_accept: bool = false,
    end_cursor: WarpPdaCursor = .{ .stack = 0, .state = 0 },
};

pub fn verifyTokenSequenceCpu(
    tbl: *const WarpPdaTable,
    token_trans_cls: []const u8,
    tokens: []const i32,
) SequenceVerifyResult {
    var out = SequenceVerifyResult{
        .end_cursor = .{ .stack = 0, .state = tbl.start_state },
    };
    var st = tbl.start_state;
    var stk: u64 = 0;

    for (tokens) |tid| {
        if (tid < 0 or tid >= @as(i32, @intCast(token_trans_cls.len))) {
            out.illegal_steps += 1;
            break;
        }
        const ev = evalStateValidClassesCpu(tbl, st, stk);
        const cls = token_trans_cls[@intCast(tid)];
        const entry = tbl.trans[st][cls];
        if (!pdaApplyTransition(entry, &st, &stk, &tbl.ret_state_lut)) {
            out.illegal_steps += 1;
            break;
        }
        out.legal_steps += 1;
        if (ev.valid_tok_count == 1 and ev.forced_tok_id == tid) {
            out.forced_steps += 1;
        } else {
            out.stochastic_steps += 1;
        }
        const d = pdaStackDepth(stk);
        if (d > out.max_stack_depth) out.max_stack_depth = d;
    }

    out.end_cursor = .{ .stack = stk, .state = st };
    out.reached_accept = (out.illegal_steps == 0 and st == tbl.accept_state and stk == 0);
    return out;
}

// =============================================================================
// 3. One-Time Boot 202,048-Token VocabPreclassifier (< 50 ms at Server Boot!)
// =============================================================================

pub const BaseBulkClass = struct {
    pub const INVALID: u8 = 0;
    pub const STR_BODY: u8 = 1; // safe JSON string body without '<' (also XML-safe!)
    pub const INT_NZ_DIGITS: u8 = 2;
    pub const INT_ZERO_LEAD: u8 = 3;
    pub const WS_SPACE: u8 = 4;
    pub const WS_NEWLINE: u8 = 5;
    pub const FLOAT_FRAC: u8 = 6;
    pub const NEG_INT: u8 = 7;
    pub const EXP_PART: u8 = 8;
    pub const STR_ESCAPE: u8 = 9; // complete JSON escape body without '<' (also XML-safe!)
    pub const STR_BODY_WITH_LT: u8 = 10; // safe JSON string/escape body containing '<' (NOT XML-safe!)
    pub const STR_CLOSE_Q: u8 = 11; // `<safe_json_str>"` without '<' (e.g. `."`, `cu"`)
    pub const STR_CLOSE_Q_WITH_LT: u8 = 12; // `<safe_json_str>"` containing '<' (NOT XML-safe!)
    pub const STR_CLOSE_Q_RB: u8 = 13; // `<safe_json_str>"}` without '<' (e.g. `."}`)
    pub const STR_CLOSE_Q_COM: u8 = 14; // `<safe_json_str>",` without '<' (e.g. `.",`)
    pub const STR_CLOSE_Q_COM_Q: u8 = 15; // `<safe_json_str>","` without '<' (e.g. `.","`)
    pub const STR_CLOSE_Q_RS: u8 = 16; // `<safe_json_str>"]` without '<' (e.g. `."]`)
    pub const XML_ONLY_BODY: u8 = 17; // `<`-free XML param body not valid in JSON strings (e.g. `\n`, `"`, `\`)
    pub const FIRST_CANONICAL_SINGLETON: u8 = 18;
};

pub const CanonicalSingletons = struct {
    zero: u8 = 0,
    minus: u8 = 0,
    dot: u8 = 0,
    lbrace: u8 = 0,
    rbrace: u8 = 0,
    lbracket: u8 = 0,
    rbracket: u8 = 0,
    colon: u8 = 0,
    comma: u8 = 0,
    quote: u8 = 0,
    kw_true: u8 = 0,
    kw_false: u8 = 0,
    kw_null: u8 = 0,
    lb_q: u8 = 0, // {"
    q_c_q: u8 = 0, // ":"
    q_c_lb_q: u8 = 0, // ":{"
    q_colon: u8 = 0, // ":
    comma_q: u8 = 0, // ,"
    q_comma: u8 = 0, // ",
    q_comma_q: u8 = 0, // ","
    q_rb: u8 = 0, // "}
    q_c_ls: u8 = 0, // ":[
    q_rs: u8 = 0, // "]
    lt: u8 = 0, // <
    lt_slash: u8 = 0, // </
    gt: u8 = 0, // >
    eq_q: u8 = 0, // ="
    q_gt: u8 = 0, // ">
    atem: u8 = 0, // atem
    call: u8 = 0, // call
    sp_name: u8 = 0, // " name" (Ġname)
    nl: u8 = 0, // \n
    function_tok: u8 = 0, // function
    u_calls: u8 = 0, // _calls
    invoke: u8 = 0, // invoke
    parameter: u8 = 0, // parameter
};

const ByteLevelLut = struct {
    cp_to_byte: [512]u16,

    fn init() ByteLevelLut {
        @setEvalBranchQuota(10000);
        var t = ByteLevelLut{ .cp_to_byte = .{0xFFFF} ** 512 };
        var is_direct = [_]bool{false} ** 256;
        for (33..127) |b| is_direct[b] = true;
        for (161..173) |b| is_direct[b] = true;
        for (174..256) |b| is_direct[b] = true;
        var extra: usize = 256;
        for (0..256) |b| {
            if (is_direct[b]) {
                t.cp_to_byte[b] = @intCast(b);
            } else {
                t.cp_to_byte[extra] = @intCast(b);
                extra += 1;
            }
        }
        return t;
    }
};

const BL_LUT = ByteLevelLut.init();

fn decodeByteLevelInto(piece: []const u8, out: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator) !void {
    var i: usize = 0;
    while (i < piece.len) {
        const c0 = piece[i];
        var cp: u32 = 0;
        var adv: usize = 1;
        if ((c0 & 0x80) == 0) {
            cp = c0;
        } else if ((c0 & 0xE0) == 0xC0 and i + 1 < piece.len) {
            cp = (@as(u32, c0 & 0x1F) << 6) | @as(u32, piece[i + 1] & 0x3F);
            adv = 2;
        } else if ((c0 & 0xF0) == 0xE0 and i + 2 < piece.len) {
            cp = (@as(u32, c0 & 0x0F) << 12) | (@as(u32, piece[i + 1] & 0x3F) << 6) | @as(u32, piece[i + 2] & 0x3F);
            adv = 3;
        } else if ((c0 & 0xF8) == 0xF0 and i + 3 < piece.len) {
            cp = (@as(u32, c0 & 0x07) << 18) | (@as(u32, piece[i + 1] & 0x3F) << 12) |
                (@as(u32, piece[i + 2] & 0x3F) << 6) | @as(u32, piece[i + 3] & 0x3F);
            adv = 4;
        } else {
            try out.append(allocator, c0);
            i += 1;
            continue;
        }
        if (cp < 512 and BL_LUT.cp_to_byte[cp] != 0xFFFF) {
            try out.append(allocator, @intCast(BL_LUT.cp_to_byte[cp]));
        } else {
            try out.appendSlice(allocator, piece[i .. i + adv]);
        }
        i += adv;
    }
}

pub inline fn isSafeJsonStringBody(decoded: []const u8) bool {
    if (decoded.len == 0) return false;
    for (decoded) |ch| {
        if (ch < 0x20 or ch == 0x7F or ch == '"' or ch == '\\') return false;
    }
    return true;
}

pub inline fn isSafeXmlParamBody(decoded: []const u8) bool {
    if (decoded.len == 0) return false;
    for (decoded) |ch| {
        if (ch == '<' or ch == 0x7F) return false;
        if (ch < 0x20 and ch != '\t' and ch != '\n' and ch != '\r') return false;
    }
    return true;
}

inline fn isAsciiHexDigit(ch: u8) bool {
    return (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f') or (ch >= 'A' and ch <= 'F');
}

fn isValidJsonStringWithEscapes(decoded: []const u8) bool {
    if (decoded.len == 0) return false;
    var has_escape = false;
    var i: usize = 0;
    while (i < decoded.len) {
        const ch = decoded[i];
        if (ch < 0x20 or ch == 0x7F or ch == '"') return false;
        if (ch == '\\') {
            if (i + 1 >= decoded.len) return false;
            const e = decoded[i + 1];
            switch (e) {
                '"', '\\', '/', 'b', 'f', 'n', 'r', 't' => {
                    has_escape = true;
                    i += 2;
                    continue;
                },
                'u' => {
                    if (i + 5 >= decoded.len) return false;
                    if (!isAsciiHexDigit(decoded[i + 2]) or !isAsciiHexDigit(decoded[i + 3]) or
                        !isAsciiHexDigit(decoded[i + 4]) or !isAsciiHexDigit(decoded[i + 5]))
                    {
                        return false;
                    }
                    has_escape = true;
                    i += 6;
                    continue;
                },
                else => return false,
            }
        }
        i += 1;
    }
    return has_escape;
}

inline fn isValidJsonStringBodyOrEscape(decoded: []const u8) bool {
    return isSafeJsonStringBody(decoded) or isValidJsonStringWithEscapes(decoded);
}

inline fn isAsciiDigit(ch: u8) bool {
    return ch >= '0' and ch <= '9';
}

fn classifyBulkToken(decoded: []const u8) u8 {
    if (decoded.len == 0) return BaseBulkClass.INVALID;

    // 1. Pure whitespace check (space/tab vs newline/cr)
    var all_ws = true;
    var has_nl = false;
    for (decoded) |ch| {
        if (ch == ' ' or ch == '\t') {
            continue;
        } else if (ch == '\n' or ch == '\r') {
            has_nl = true;
        } else {
            all_ws = false;
            break;
        }
    }
    if (all_ws) {
        return if (has_nl) BaseBulkClass.WS_NEWLINE else BaseBulkClass.WS_SPACE;
    }

    // 2. Pure ASCII digits
    var all_digits = true;
    for (decoded) |ch| {
        if (!isAsciiDigit(ch)) {
            all_digits = false;
            break;
        }
    }
    if (all_digits) {
        if (decoded[0] == '0') {
            return BaseBulkClass.INT_ZERO_LEAD;
        }
        return BaseBulkClass.INT_NZ_DIGITS;
    }

    // 3. Fractional part: '.' + 1+ digits
    if (decoded.len >= 2 and decoded[0] == '.') {
        var frac_ok = true;
        for (decoded[1..]) |ch| {
            if (!isAsciiDigit(ch)) {
                frac_ok = false;
                break;
            }
        }
        if (frac_ok) return BaseBulkClass.FLOAT_FRAC;
    }

    // 4. Negative non-zero integer: '-' + [1-9][0-9]*
    if (decoded.len >= 2 and decoded[0] == '-' and decoded[1] >= '1' and decoded[1] <= '9') {
        var neg_ok = true;
        for (decoded[2..]) |ch| {
            if (!isAsciiDigit(ch)) {
                neg_ok = false;
                break;
            }
        }
        if (neg_ok) return BaseBulkClass.NEG_INT;
    }

    // 5. Exponent part: [eE][+-]?[0-9]+
    if (decoded.len >= 2 and (decoded[0] == 'e' or decoded[0] == 'E')) {
        var p: usize = 1;
        if (p < decoded.len and (decoded[p] == '+' or decoded[p] == '-')) p += 1;
        if (p < decoded.len) {
            var exp_ok = true;
            for (decoded[p..]) |ch| {
                if (!isAsciiDigit(ch)) {
                    exp_ok = false;
                    break;
                }
            }
            if (exp_ok) return BaseBulkClass.EXP_PART;
        }
    }

    // 6. Safe JSON string body (split on '<' so ATEM XML param values strictly block tag injection!)
    if (isSafeJsonStringBody(decoded)) {
        if (std.mem.indexOfScalar(u8, decoded, '<') != null) {
            return BaseBulkClass.STR_BODY_WITH_LT;
        }
        return BaseBulkClass.STR_BODY;
    }

    // 7. Complete safe JSON escape sequence piece (split on '<' so STR_ESCAPE is strictly XML-safe!)
    if (isValidJsonStringWithEscapes(decoded)) {
        if (std.mem.indexOfScalar(u8, decoded, '<') != null) {
            return BaseBulkClass.STR_BODY_WITH_LT;
        }
        return BaseBulkClass.STR_ESCAPE;
    }

    // 8. Compound JSON string-closing BPE merges: `<valid_json_str_body>"` / `"}` / `",` / `","` / `"]`
    //    (e.g. `."`, `."}`, `.",`, `.","`, `cu"`). Checked AFTER step 7 so escaped quotes like `\"` stay STR_ESCAPE!
    if (decoded.len > 3 and std.mem.endsWith(u8, decoded, "\",\"")) {
        const prefix = decoded[0 .. decoded.len - 3];
        if (isValidJsonStringBodyOrEscape(prefix) and std.mem.indexOfScalar(u8, prefix, '<') == null) {
            return BaseBulkClass.STR_CLOSE_Q_COM_Q;
        }
    }
    if (decoded.len > 2 and std.mem.endsWith(u8, decoded, "\"}")) {
        const prefix = decoded[0 .. decoded.len - 2];
        if (isValidJsonStringBodyOrEscape(prefix) and std.mem.indexOfScalar(u8, prefix, '<') == null) {
            return BaseBulkClass.STR_CLOSE_Q_RB;
        }
    }
    if (decoded.len > 2 and std.mem.endsWith(u8, decoded, "\",")) {
        const prefix = decoded[0 .. decoded.len - 2];
        if (isValidJsonStringBodyOrEscape(prefix) and std.mem.indexOfScalar(u8, prefix, '<') == null) {
            return BaseBulkClass.STR_CLOSE_Q_COM;
        }
    }
    if (decoded.len > 2 and std.mem.endsWith(u8, decoded, "\"]")) {
        const prefix = decoded[0 .. decoded.len - 2];
        if (isValidJsonStringBodyOrEscape(prefix) and std.mem.indexOfScalar(u8, prefix, '<') == null) {
            return BaseBulkClass.STR_CLOSE_Q_RS;
        }
    }
    if (decoded.len > 1 and decoded[decoded.len - 1] == '"') {
        const prefix = decoded[0 .. decoded.len - 1];
        if (isValidJsonStringBodyOrEscape(prefix)) {
            if (std.mem.indexOfScalar(u8, prefix, '<') != null) {
                return BaseBulkClass.STR_CLOSE_Q_WITH_LT;
            }
            return BaseBulkClass.STR_CLOSE_Q;
        }
    }

    // 9. Remaining `<`-free XML parameter body tokens (multi-line code, raw quotes, backslashes)
    if (isSafeXmlParamBody(decoded)) {
        return BaseBulkClass.XML_ONLY_BODY;
    }

    return BaseBulkClass.INVALID;
}

/// One-time boot-preclassified 202,048-token vocabulary table.
/// Pre-classifies all 202,048 tokens once at server boot (< 50 ms) so every
/// per-request json_schema / ATEM compilation runs in < 1 ms!
pub const VocabPreclassifier = struct {
    allocator: std.mem.Allocator,
    vocab_size: usize,
    /// Flat contiguous decoded byte storage for O(1) slice access.
    decoded_blob: []u8,
    decoded_offsets: []u32,
    decoded_lengths: []u16,
    is_special: []bool,

    /// Fast lookup map: decoded raw bytes -> token_id (non-special tokens).
    decoded_to_id: std.StringHashMapUnmanaged(u32),
    /// Guaranteed single-byte fallback token IDs for all 256 byte values.
    byte_tok_ids: [256]i32,

    /// Boot-preclassified 197.3 KiB transition class map & 394.6 KiB HierMask u16 map.
    base_token_trans_cls: []align(16) u8,
    base_hier_token_class: []align(16) u16,
    base_cls_tok_count: [MAX_TRANS_CLASSES]u32,
    base_cls_unique_tok: [MAX_TRANS_CLASSES]i32,
    /// Backup token IDs for any small non-singleton class (count <= 8) so incremental
    /// promotion preserves 100% exact cls_unique_tok if a class shrinks to count == 1.
    base_cls_small_members: [MAX_TRANS_CLASSES][8]i32,
    base_cls_small_len: [MAX_TRANS_CLASSES]u8,

    /// Semantic traits of each base class (for O(1) bulk expansion).
    base_cls_is_str_safe: [MAX_TRANS_CLASSES]bool,
    base_cls_is_xml_safe: [MAX_TRANS_CLASSES]bool,
    base_cls_orig_bulk: [MAX_TRANS_CLASSES]u8,

    base_num_classes: u8,
    canon: CanonicalSingletons,
    /// Boot-preinitialized WarpPdaTable template (144 KiB) so per-request init is one memcpy!
    empty_table_template: *WarpPdaTable,
    boot_elapsed_ns: u64,
    preclassify_only_ns: u64,

    pub fn deinit(self: *VocabPreclassifier) void {
        self.allocator.free(self.decoded_blob);
        self.allocator.free(self.decoded_offsets);
        self.allocator.free(self.decoded_lengths);
        self.allocator.free(self.is_special);
        self.decoded_to_id.deinit(self.allocator);
        self.allocator.free(self.base_token_trans_cls);
        self.allocator.free(self.base_hier_token_class);
        self.allocator.destroy(self.empty_table_template);
    }

    pub inline fn decodedSlice(self: *const VocabPreclassifier, tid: usize) []const u8 {
        if (tid >= self.vocab_size) return &.{};
        const len = self.decoded_lengths[tid];
        if (len == 0 or len == std.math.maxInt(u16)) return &.{};
        const off = self.decoded_offsets[tid];
        return self.decoded_blob[off .. off + len];
    }

    pub inline fn findDecoded(self: *const VocabPreclassifier, bytes: []const u8) ?i32 {
        if (self.decoded_to_id.get(bytes)) |id| return @intCast(id);
        return null;
    }

    /// Initialize directly from an already-loaded server `Tokenizer` (< 15 ms!).
    pub fn initFromTokenizer(allocator: std.mem.Allocator, tok: *const tok_mod.Tokenizer) !VocabPreclassifier {
        const t0 = std.time.nanoTimestamp();
        const vocab_len: usize = @max(tok.id_to_piece.len, PDA_VOCAB_LEN);

        var blob = std.ArrayListUnmanaged(u8){};
        errdefer blob.deinit(allocator);
        try blob.ensureTotalCapacity(allocator, vocab_len * 7);

        const offsets = try allocator.alloc(u32, vocab_len);
        errdefer allocator.free(offsets);
        const lengths = try allocator.alloc(u16, vocab_len);
        errdefer allocator.free(lengths);
        const is_spec = try allocator.alloc(bool, vocab_len);
        errdefer allocator.free(is_spec);
        @memset(offsets, 0);
        @memset(lengths, 0);
        @memset(is_spec, true);

        if (tok.predecoded_raw) |*pre| {
            for (0..tok.id_to_piece.len) |uid| {
                is_spec[uid] = tok.id_is_special[uid] or uid >= 200_000;
                const s = if (pre.lengths[uid] != std.math.maxInt(u16)) pre.slice(uid) else &.{};
                if (s.len > 0 and s.len < std.math.maxInt(u16)) {
                    offsets[uid] = @intCast(blob.items.len);
                    lengths[uid] = @intCast(s.len);
                    try blob.appendSlice(allocator, s);
                }
            }
        } else {
            var tmp = std.ArrayListUnmanaged(u8){};
            defer tmp.deinit(allocator);
            for (0..tok.id_to_piece.len) |uid| {
                is_spec[uid] = tok.id_is_special[uid] or uid >= 200_000;
                const piece = tok.id_to_piece[uid];
                if (piece.len == 0) continue;
                tmp.clearRetainingCapacity();
                if (tok.id_is_added[uid]) {
                    try tmp.appendSlice(allocator, piece);
                } else {
                    try decodeByteLevelInto(piece, &tmp, allocator);
                }
                if (tmp.items.len > 0 and tmp.items.len < std.math.maxInt(u16)) {
                    offsets[uid] = @intCast(blob.items.len);
                    lengths[uid] = @intCast(tmp.items.len);
                    try blob.appendSlice(allocator, tmp.items);
                }
            }
        }

        const owned_blob = try blob.toOwnedSlice(allocator);
        return finishPreclassification(allocator, vocab_len, owned_blob, offsets, lengths, is_spec, t0);
    }

    /// Initialize directly from decoded slices (for fast unit tests or decoupled callers).
    pub fn initFromDecodedSlices(
        allocator: std.mem.Allocator,
        decoded_slices: []const []const u8,
        special_flags: ?[]const bool,
    ) !VocabPreclassifier {
        const t0 = std.time.nanoTimestamp();
        const vocab_len: usize = @max(decoded_slices.len, PDA_VOCAB_LEN);

        var blob = std.ArrayListUnmanaged(u8){};
        errdefer blob.deinit(allocator);
        try blob.ensureTotalCapacity(allocator, decoded_slices.len * 8 + 64);

        const offsets = try allocator.alloc(u32, vocab_len);
        errdefer allocator.free(offsets);
        const lengths = try allocator.alloc(u16, vocab_len);
        errdefer allocator.free(lengths);
        const is_spec = try allocator.alloc(bool, vocab_len);
        errdefer allocator.free(is_spec);
        @memset(offsets, 0);
        @memset(lengths, 0);
        @memset(is_spec, true);

        for (decoded_slices, 0..) |s, uid| {
            is_spec[uid] = if (special_flags) |sf| (if (uid < sf.len) sf[uid] else false) else false;
            if (s.len > 0 and s.len < std.math.maxInt(u16)) {
                offsets[uid] = @intCast(blob.items.len);
                lengths[uid] = @intCast(s.len);
                try blob.appendSlice(allocator, s);
            }
        }

        const owned_blob = try blob.toOwnedSlice(allocator);
        return finishPreclassification(allocator, vocab_len, owned_blob, offsets, lengths, is_spec, t0);
    }

    /// Fast streaming loader directly from HuggingFace `tokenizer.json`!
    /// Reads ONLY `added_tokens` + `model.vocab` (~6 MB), skipping the 22 MB `merges` array,
    /// so full cold-disk load + decode + 202,048-token pre-classification completes in < 50 ms!
    pub fn initFromTokenizerJson(allocator: std.mem.Allocator, path: []const u8) !VocabPreclassifier {
        const t0 = std.time.nanoTimestamp();
        const file = try std.fs.cwd().openFile(path, .{});
        defer file.close();

        // Read in chunks until we have passed the closing '}' of "vocab" (skipping 22 MB "merges"!)
        var raw_buf = std.ArrayListUnmanaged(u8){};
        defer raw_buf.deinit(allocator);
        const initial_read_cap: usize = 8 * 1024 * 1024;
        try raw_buf.ensureTotalCapacity(allocator, initial_read_cap);

        var read_chunk: [256 * 1024]u8 = undefined;
        var vocab_key_pos: ?usize = null;
        var merges_key_pos: ?usize = null;
        while (true) {
            const n = try file.read(&read_chunk);
            if (n == 0) break;
            const prev_len = raw_buf.items.len;
            try raw_buf.appendSlice(allocator, read_chunk[0..n]);
            const search_from = if (prev_len > 16) prev_len - 16 else 0;
            if (vocab_key_pos == null) {
                if (std.mem.indexOfPos(u8, raw_buf.items, search_from, "\"vocab\"")) |vp| {
                    vocab_key_pos = vp;
                }
            }
            if (vocab_key_pos != null) {
                if (std.mem.indexOfPos(u8, raw_buf.items, search_from, "\"merges\"")) |mp| {
                    merges_key_pos = mp;
                    break;
                }
            }
        }
        const data = raw_buf.items;
        const vpos = vocab_key_pos orelse return error.InvalidTokenizerJson;

        const vocab_len = PDA_VOCAB_LEN;
        var blob = std.ArrayListUnmanaged(u8){};
        errdefer blob.deinit(allocator);
        try blob.ensureTotalCapacity(allocator, vocab_len * 7);

        const offsets = try allocator.alloc(u32, vocab_len);
        errdefer allocator.free(offsets);
        const lengths = try allocator.alloc(u16, vocab_len);
        errdefer allocator.free(lengths);
        const is_spec = try allocator.alloc(bool, vocab_len);
        errdefer allocator.free(is_spec);
        @memset(offsets, 0);
        @memset(lengths, 0);
        @memset(is_spec, true);

        var key_tmp = std.ArrayListUnmanaged(u8){};
        defer key_tmp.deinit(allocator);
        var dec_tmp = std.ArrayListUnmanaged(u8){};
        defer dec_tmp.deinit(allocator);

        // 1. Parse model.vocab {"tok": id, ...}
        var pos = std.mem.indexOfScalarPos(u8, data, vpos, '{') orelse return error.InvalidTokenizerJson;
        pos += 1;
        const limit = merges_key_pos orelse data.len;
        while (pos < limit) {
            skipJsonWs(data, &pos);
            if (pos >= limit) break;
            const c = data[pos];
            if (c == ',') {
                pos += 1;
                continue;
            }
            if (c == '}') {
                pos += 1;
                break;
            }
            key_tmp.clearRetainingCapacity();
            try parseJsonStringFast(data, &pos, &key_tmp, allocator);
            skipJsonWs(data, &pos);
            if (pos >= limit or data[pos] != ':') return error.InvalidTokenizerJson;
            pos += 1;
            skipJsonWs(data, &pos);
            const id = parseJsonUintFast(data, &pos) orelse return error.InvalidTokenizerJson;
            if (id < vocab_len) {
                dec_tmp.clearRetainingCapacity();
                try decodeByteLevelInto(key_tmp.items, &dec_tmp, allocator);
                if (dec_tmp.items.len > 0 and dec_tmp.items.len < std.math.maxInt(u16)) {
                    offsets[id] = @intCast(blob.items.len);
                    lengths[id] = @intCast(dec_tmp.items.len);
                    try blob.appendSlice(allocator, dec_tmp.items);
                }
                is_spec[id] = (id >= 200_000);
            }
        }

        // 2. Parse added_tokens [{"id": ..., "content": ...}, ...] skipping quoted strings safely!
        if (std.mem.indexOf(u8, data, "\"added_tokens\"")) |apos| {
            if (std.mem.indexOfScalarPos(u8, data, apos, '[')) |arr_start| {
                var p = arr_start + 1;
                while (p < data.len) {
                    skipJsonWs(data, &p);
                    if (p >= data.len or data[p] == ']') break;
                    if (data[p] == ',') {
                        p += 1;
                        continue;
                    }
                    if (data[p] != '{') {
                        p += 1;
                        continue;
                    }
                    const obj_end = findJsonObjectEnd(data, p) orelse break;
                    var tid: ?usize = null;
                    key_tmp.clearRetainingCapacity();
                    var field_p = p + 1;
                    while (field_p < obj_end) {
                        skipJsonWs(data, &field_p);
                        if (field_p >= obj_end) break;
                        if (data[field_p] == ',') {
                            field_p += 1;
                            continue;
                        }
                        if (data[field_p] != '"') break;
                        var fname = std.ArrayListUnmanaged(u8){};
                        defer fname.deinit(allocator);
                        parseJsonStringFast(data, &field_p, &fname, allocator) catch break;
                        skipJsonWs(data, &field_p);
                        if (field_p >= obj_end or data[field_p] != ':') break;
                        field_p += 1;
                        skipJsonWs(data, &field_p);
                        if (field_p >= obj_end) break;
                        if (std.mem.eql(u8, fname.items, "id")) {
                            tid = parseJsonUintFast(data, &field_p);
                        } else if (std.mem.eql(u8, fname.items, "content")) {
                            key_tmp.clearRetainingCapacity();
                            parseJsonStringFast(data, &field_p, &key_tmp, allocator) catch break;
                        } else {
                            skipJsonValueFast(data, &field_p, obj_end);
                        }
                    }
                    if (tid) |id| {
                        if (id < vocab_len and key_tmp.items.len > 0 and key_tmp.items.len < std.math.maxInt(u16)) {
                            offsets[id] = @intCast(blob.items.len);
                            lengths[id] = @intCast(key_tmp.items.len);
                            try blob.appendSlice(allocator, key_tmp.items);
                            is_spec[id] = true;
                        }
                    }
                    p = obj_end + 1;
                }
            }
        }

        const owned_blob = try blob.toOwnedSlice(allocator);
        return finishPreclassification(allocator, vocab_len, owned_blob, offsets, lengths, is_spec, t0);
    }

    fn finishPreclassification(
        allocator: std.mem.Allocator,
        vocab_len: usize,
        decoded_blob: []u8,
        decoded_offsets: []u32,
        decoded_lengths: []u16,
        is_special: []bool,
        t0: i128,
    ) !VocabPreclassifier {
        const t_cls0 = std.time.nanoTimestamp();
        const base_cls = try allocator.alignedAlloc(u8, 16, vocab_len);
        errdefer allocator.free(base_cls);
        @memset(base_cls, BaseBulkClass.INVALID);

        const base_hier = try allocator.alignedAlloc(u16, 16, vocab_len);
        errdefer allocator.free(base_hier);
        @memset(base_hier, 0);

        var decoded_to_id = std.StringHashMapUnmanaged(u32){};
        errdefer decoded_to_id.deinit(allocator);
        const cap_u32 = std.math.cast(u32, vocab_len) orelse return error.OutOfMemory;
        try decoded_to_id.ensureTotalCapacity(allocator, cap_u32);

        var byte_tok_ids = [_]i32{-1} ** 256;

        // First pass: classify all non-special tokens into bulk classes & build decoded_to_id map
        for (0..vocab_len) |uid| {
            const len = decoded_lengths[uid];
            if (len == 0 or len == std.math.maxInt(u16)) continue;
            const off = decoded_offsets[uid];
            const dec = decoded_blob[off .. off + len];
            if (!is_special[uid]) {
                if (dec.len == 1 and byte_tok_ids[dec[0]] < 0) {
                    byte_tok_ids[dec[0]] = @intCast(uid);
                }
                const gop = decoded_to_id.getOrPutAssumeCapacity(dec);
                if (!gop.found_existing) {
                    gop.value_ptr.* = @intCast(uid);
                }
                base_cls[uid] = classifyBulkToken(dec);
            }
        }

        // Second pass: promote canonical JSON & ATEM structural singletons
        var next_cls: u8 = BaseBulkClass.FIRST_CANONICAL_SINGLETON;
        var canon = CanonicalSingletons{};
        var base_cls_orig_bulk = [_]u8{0} ** MAX_TRANS_CLASSES;
        var base_cls_is_str_safe = [_]bool{false} ** MAX_TRANS_CLASSES;
        var base_cls_is_xml_safe = [_]bool{false} ** MAX_TRANS_CLASSES;

        base_cls_is_str_safe[BaseBulkClass.STR_BODY] = true;
        base_cls_is_str_safe[BaseBulkClass.STR_BODY_WITH_LT] = true;
        base_cls_is_str_safe[BaseBulkClass.INT_NZ_DIGITS] = true;
        base_cls_is_str_safe[BaseBulkClass.INT_ZERO_LEAD] = true;
        base_cls_is_str_safe[BaseBulkClass.WS_SPACE] = true;
        base_cls_is_str_safe[BaseBulkClass.FLOAT_FRAC] = true;
        base_cls_is_str_safe[BaseBulkClass.NEG_INT] = true;
        base_cls_is_str_safe[BaseBulkClass.EXP_PART] = true;
        base_cls_is_str_safe[BaseBulkClass.STR_ESCAPE] = true;

        // XML parameter body strictly excludes '<' (so STR_BODY_WITH_LT & STR_CLOSE_Q_WITH_LT are NOT xml_safe!)
        // Multi-line code (`WS_NEWLINE`, `XML_ONLY_BODY`), escapes (`STR_ESCAPE`), and `<`-free quote tokens are valid.
        base_cls_is_xml_safe[BaseBulkClass.STR_BODY] = true;
        base_cls_is_xml_safe[BaseBulkClass.INT_NZ_DIGITS] = true;
        base_cls_is_xml_safe[BaseBulkClass.INT_ZERO_LEAD] = true;
        base_cls_is_xml_safe[BaseBulkClass.WS_SPACE] = true;
        base_cls_is_xml_safe[BaseBulkClass.WS_NEWLINE] = true;
        base_cls_is_xml_safe[BaseBulkClass.FLOAT_FRAC] = true;
        base_cls_is_xml_safe[BaseBulkClass.NEG_INT] = true;
        base_cls_is_xml_safe[BaseBulkClass.EXP_PART] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_ESCAPE] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_CLOSE_Q] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_CLOSE_Q_RB] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_CLOSE_Q_COM] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_CLOSE_Q_COM_Q] = true;
        base_cls_is_xml_safe[BaseBulkClass.STR_CLOSE_Q_RS] = true;
        base_cls_is_xml_safe[BaseBulkClass.XML_ONLY_BODY] = true;

        const promoteCanon = struct {
            fn call(
                map: *const std.StringHashMapUnmanaged(u32),
                cls_arr: []u8,
                orig_bulk: *[MAX_TRANS_CLASSES]u8,
                str_safe: *[MAX_TRANS_CLASSES]bool,
                xml_safe: *[MAX_TRANS_CLASSES]bool,
                nc: *u8,
                lit: []const u8,
            ) u8 {
                const tid = map.get(lit) orelse return 0;
                const old_c = cls_arr[tid];
                if (old_c >= BaseBulkClass.FIRST_CANONICAL_SINGLETON) return old_c;
                const c = nc.*;
                nc.* += 1;
                cls_arr[tid] = c;
                orig_bulk[c] = old_c;
                str_safe[c] = isValidJsonStringBodyOrEscape(lit);
                xml_safe[c] = isSafeXmlParamBody(lit);
                return c;
            }
        }.call;

        canon.zero = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "0");
        canon.minus = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "-");
        canon.dot = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, ".");
        canon.lbrace = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "{");
        canon.rbrace = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "}");
        canon.lbracket = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "[");
        canon.rbracket = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "]");
        canon.colon = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, ":");
        canon.comma = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, ",");
        canon.quote = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\"");
        canon.kw_true = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "true");
        canon.kw_false = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "false");
        canon.kw_null = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "null");
        canon.lb_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "{\"");
        canon.q_c_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\":\"");
        canon.q_c_lb_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\":{\"");
        canon.q_colon = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\":");
        canon.comma_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, ",\"");
        canon.q_comma = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\",");
        canon.q_comma_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\",\"");
        canon.q_rb = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\"}");
        canon.q_c_ls = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\":[");
        canon.q_rs = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\"]");
        canon.lt = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "<");
        canon.lt_slash = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "</");
        canon.gt = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, ">");
        canon.eq_q = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "=\"");
        canon.q_gt = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\">");
        canon.atem = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "atem");
        canon.call = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "call");
        canon.sp_name = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, " name");
        canon.nl = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "\n");
        canon.function_tok = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "function");
        canon.u_calls = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "_calls");
        canon.invoke = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "invoke");
        canon.parameter = promoteCanon(&decoded_to_id, base_cls, &base_cls_orig_bulk, &base_cls_is_str_safe, &base_cls_is_xml_safe, &next_cls, "parameter");

        // Final pass: build base_hier_token_class[202048] + exact base_cls_tok_count/unique_tok
        var cls_cnt = [_]u32{0} ** MAX_TRANS_CLASSES;
        var cls_uniq = [_]i32{-1} ** MAX_TRANS_CLASSES;
        var small_mem: [MAX_TRANS_CLASSES][8]i32 = .{.{0} ** 8} ** MAX_TRANS_CLASSES;
        var small_len = [_]u8{0} ** MAX_TRANS_CLASSES;

        for (0..vocab_len) |uid| {
            const c = base_cls[uid];
            base_hier[uid] = @as(u16, c);
            cls_cnt[c] += 1;
            if (cls_cnt[c] == 1) {
                cls_uniq[c] = @intCast(uid);
            } else {
                cls_uniq[c] = -1;
            }
            if (small_len[c] < 8) {
                small_mem[c][small_len[c]] = @intCast(uid);
                small_len[c] += 1;
            }
        }

        const empty_tpl = try allocator.create(WarpPdaTable);
        errdefer allocator.destroy(empty_tpl);
        initEmptyPdaTable(empty_tpl);
        empty_tpl.cls_tok_count = cls_cnt;
        empty_tpl.cls_unique_tok = cls_uniq;

        const t1 = std.time.nanoTimestamp();
        const elapsed: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;
        const pre_only: u64 = if (t1 > t_cls0) @intCast(t1 - t_cls0) else 0;

        return VocabPreclassifier{
            .allocator = allocator,
            .vocab_size = vocab_len,
            .decoded_blob = decoded_blob,
            .decoded_offsets = decoded_offsets,
            .decoded_lengths = decoded_lengths,
            .is_special = is_special,
            .decoded_to_id = decoded_to_id,
            .byte_tok_ids = byte_tok_ids,
            .base_token_trans_cls = base_cls,
            .base_hier_token_class = base_hier,
            .base_cls_tok_count = cls_cnt,
            .base_cls_unique_tok = cls_uniq,
            .base_cls_small_members = small_mem,
            .base_cls_small_len = small_len,
            .base_cls_is_str_safe = base_cls_is_str_safe,
            .base_cls_is_xml_safe = base_cls_is_xml_safe,
            .base_cls_orig_bulk = base_cls_orig_bulk,
            .base_num_classes = next_cls,
            .canon = canon,
            .empty_table_template = empty_tpl,
            .boot_elapsed_ns = elapsed,
            .preclassify_only_ns = pre_only,
        };
    }

    /// Fast greedy longest-match tokenization of a literal string (identifier/key/enum value)
    /// into real vocab token IDs (< 1 us per literal).
    pub fn tokenizeLiteral(self: *const VocabPreclassifier, text: []const u8, out: *std.ArrayListUnmanaged(i32), allocator: std.mem.Allocator) !void {
        var i: usize = 0;
        while (i < text.len) {
            const max_span = @min(text.len - i, 32);
            var matched: ?i32 = null;
            var matched_len: usize = 0;
            var span: usize = max_span;
            while (span >= 1) : (span -= 1) {
                if (self.decoded_to_id.get(text[i .. i + span])) |tid| {
                    matched = @intCast(tid);
                    matched_len = span;
                    break;
                }
            }
            if (matched) |tid| {
                try out.append(allocator, tid);
                i += matched_len;
            } else {
                const b_tid = self.byte_tok_ids[text[i]];
                if (b_tid < 0) return error.UnrepresentableLiteralByte;
                try out.append(allocator, b_tid);
                i += 1;
            }
        }
    }

    pub fn decodeTokens(self: *const VocabPreclassifier, allocator: std.mem.Allocator, tokens: []const i32) ![]u8 {
        var out = std.ArrayListUnmanaged(u8){};
        errdefer out.deinit(allocator);
        for (tokens) |tid| {
            if (tid >= 0 and tid < @as(i32, @intCast(self.vocab_size))) {
                try out.appendSlice(allocator, self.decodedSlice(@intCast(tid)));
            }
        }
        return out.toOwnedSlice(allocator);
    }
};

fn skipJsonWs(data: []const u8, pos: *usize) void {
    while (pos.* < data.len) {
        switch (data[pos.*]) {
            ' ', '\n', '\r', '\t' => pos.* += 1,
            else => break,
        }
    }
}

fn hexVal(c: u8) ?u32 {
    if (c >= '0' and c <= '9') return c - '0';
    if (c >= 'a' and c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' and c <= 'F') return 10 + (c - 'A');
    return null;
}

fn appendUtf8(out: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator, cp: u32) !void {
    if (cp <= 0x7F) {
        try out.append(allocator, @intCast(cp));
    } else if (cp <= 0x7FF) {
        try out.append(allocator, @intCast(0xC0 | (cp >> 6)));
        try out.append(allocator, @intCast(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        try out.append(allocator, @intCast(0xE0 | (cp >> 12)));
        try out.append(allocator, @intCast(0x80 | ((cp >> 6) & 0x3F)));
        try out.append(allocator, @intCast(0x80 | (cp & 0x3F)));
    } else {
        try out.append(allocator, @intCast(0xF0 | (cp >> 18)));
        try out.append(allocator, @intCast(0x80 | ((cp >> 12) & 0x3F)));
        try out.append(allocator, @intCast(0x80 | ((cp >> 6) & 0x3F)));
        try out.append(allocator, @intCast(0x80 | (cp & 0x3F)));
    }
}

fn parseJsonStringFast(data: []const u8, pos: *usize, out: *std.ArrayListUnmanaged(u8), allocator: std.mem.Allocator) !void {
    if (pos.* >= data.len or data[pos.*] != '"') return error.InvalidTokenizerJson;
    pos.* += 1;
    const start = pos.*;
    var scan = start;
    while (scan < data.len) {
        const c = data[scan];
        if (c == '"') {
            try out.appendSlice(allocator, data[start..scan]);
            pos.* = scan + 1;
            return;
        }
        if (c == '\\') break;
        scan += 1;
    }
    try out.appendSlice(allocator, data[start..scan]);
    pos.* = scan;
    while (pos.* < data.len) {
        const c = data[pos.*];
        pos.* += 1;
        if (c == '"') return;
        if (c == '\\') {
            if (pos.* >= data.len) return error.InvalidTokenizerJson;
            const e = data[pos.*];
            pos.* += 1;
            switch (e) {
                '"' => try out.append(allocator, '"'),
                '\\' => try out.append(allocator, '\\'),
                '/' => try out.append(allocator, '/'),
                'b' => try out.append(allocator, 0x08),
                'f' => try out.append(allocator, 0x0C),
                'n' => try out.append(allocator, '\n'),
                'r' => try out.append(allocator, '\r'),
                't' => try out.append(allocator, '\t'),
                'u' => {
                    if (pos.* + 4 > data.len) return error.InvalidTokenizerJson;
                    var cp: u32 = 0;
                    for (0..4) |_| {
                        const hv = hexVal(data[pos.*]) orelse return error.InvalidTokenizerJson;
                        pos.* += 1;
                        cp = (cp << 4) | hv;
                    }
                    try appendUtf8(out, allocator, cp);
                },
                else => try out.append(allocator, e),
            }
        } else {
            try out.append(allocator, c);
        }
    }
    return error.InvalidTokenizerJson;
}

fn findJsonObjectEnd(data: []const u8, open_brace: usize) ?usize {
    if (open_brace >= data.len or data[open_brace] != '{') return null;
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    var i: usize = open_brace;
    while (i < data.len) : (i += 1) {
        const c = data[i];
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{') {
            depth += 1;
        } else if (c == '}') {
            if (depth == 0) return null;
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn skipJsonValueFast(data: []const u8, pos: *usize, limit: usize) void {
    if (pos.* >= limit) return;
    const c = data[pos.*];
    if (c == '"') {
        pos.* += 1;
        var esc = false;
        while (pos.* < limit) {
            const ch = data[pos.*];
            pos.* += 1;
            if (esc) {
                esc = false;
            } else if (ch == '\\') {
                esc = true;
            } else if (ch == '"') {
                return;
            }
        }
        return;
    }
    if (c == '{' or c == '[') {
        const close_ch: u8 = if (c == '{') '}' else ']';
        var depth: usize = 0;
        var in_str = false;
        var esc = false;
        while (pos.* < limit) {
            const ch = data[pos.*];
            pos.* += 1;
            if (in_str) {
                if (esc) {
                    esc = false;
                } else if (ch == '\\') {
                    esc = true;
                } else if (ch == '"') {
                    in_str = false;
                }
                continue;
            }
            if (ch == '"') {
                in_str = true;
            } else if (ch == c) {
                depth += 1;
            } else if (ch == close_ch) {
                depth -= 1;
                if (depth == 0) return;
            }
        }
        return;
    }
    while (pos.* < limit) {
        const ch = data[pos.*];
        if (ch == ',' or ch == '}' or ch == ']' or ch == ' ' or ch == '\n' or ch == '\r' or ch == '\t') break;
        pos.* += 1;
    }
}

pub const MAX_SCHEMA_JSON_BYTES: usize = 256 * 1024;
pub const MAX_TOOLS_JSON_BYTES: usize = 512 * 1024;
pub const MAX_JSON_NESTING_DEPTH: usize = 48;

/// O(N) bracket/brace nesting depth guard preventing recursive std.json stack-overflow DoS!
/// Only rejects when nesting exceeds `max_depth`; syntax errors fall through to std.json -> InvalidJson.
pub fn validateJsonNestingDepth(json_bytes: []const u8, max_depth: usize) bool {
    var depth: usize = 0;
    var in_str = false;
    var esc = false;
    for (json_bytes) |c| {
        if (in_str) {
            if (esc) {
                esc = false;
            } else if (c == '\\') {
                esc = true;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '{' or c == '[') {
            depth += 1;
            if (depth > max_depth) return false;
        } else if (c == '}' or c == ']') {
            if (depth > 0) depth -= 1;
        }
    }
    return true;
}

/// JSON-escapes the inner contents of a string (without surrounding quotes) so emitted
/// enum/const literals and property names ALWAYS yield valid RFC 8259 JSON!
fn jsonEscapeInner(allocator: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayListUnmanaged(u8){};
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, raw.len);
    for (raw) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            else => {
                if (ch < 0x20 or ch == 0x7F) {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    return out.toOwnedSlice(allocator);
}

fn parseJsonUintFast(data: []const u8, pos: *usize) ?usize {
    const start = pos.*;
    var val: usize = 0;
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c < '0' or c > '9') break;
        const mul = std.math.mul(usize, val, 10) catch return null;
        val = std.math.add(usize, mul, c - '0') catch return null;
        pos.* += 1;
    }
    if (pos.* == start) return null;
    return val;
}

// =============================================================================
// 4. CompiledWarpPda Artifact + Incremental Compiler Builder (< 1 ms!)
// =============================================================================

pub const CompileError = error{
    InvalidJson,
    InvalidSchema,
    UnsupportedSchemaFeature,
    MaxDepthExceeded,
    StateOverflow,
    ClassOverflow,
    StackSymbolOverflow,
    MissingRequiredVocabToken,
    UnrepresentableLiteralByte,
    EmptyToolsList,
    UnknownToolChoice,
    OutOfMemory,
};

/// Ready-to-upload GPU structured-output bundle produced by compile* functions.
pub const CompiledWarpPda = struct {
    allocator: std.mem.Allocator,
    /// Heap-owned contiguous 346,304-byte CUDA wire payload (`[WarpPdaTable | token_trans_cls[202_048]]`).
    /// Passed directly to `glimmer_wave8_set_slot_warp_pda` with ZERO per-request copy!
    wire_payload: *WarpPdaWirePayload,
    table: *WarpPdaTable, // aliases `&wire_payload.table` (144,256 B, 16B-aligned, <= 256 KiB!)
    token_trans_cls: []align(16) u8, // aliases `&wire_payload.token_trans_cls` when vocab == 202,048!
    owns_separate_trans_cls: bool = false,
    hier_token_class: []align(16) u16, // 404,096 B (394.625 KiB), 16B-aligned!
    schema_sha256: [32]u8,
    compile_ns: u64,
    promoted_singletons: u16,
    max_compiled_depth: u8,

    pub inline fn wirePayloadPtr(self: *const CompiledWarpPda) *const WarpPdaWirePayload {
        return self.wire_payload;
    }

    pub inline fn wirePayloadBytes(self: *const CompiledWarpPda) []const u8 {
        return std.mem.asBytes(self.wire_payload);
    }

    /// Advances `cursor` by one emitted token ID; mirrors `wave8_host_advance_pda_cursor`
    /// in `strata_glimmer_flash.cu`. Returns `false` if `tok` is invalid under the grammar.
    pub fn advanceCursor(self: *const CompiledWarpPda, cursor: *WarpPdaCursor, tok: i32) bool {
        if (tok < 0 or tok >= @as(i32, @intCast(self.token_trans_cls.len))) return false;
        const tbl = self.table;
        if (cursor.state == INVALID_STATE) return false;
        const entry: u16 = if (tbl.state_fast_forced_tok[cursor.state] == tok)
            tbl.state_fast_forced_entry[cursor.state]
        else blk: {
            const cls = self.token_trans_cls[@intCast(tok)];
            break :blk tbl.trans[cursor.state][cls];
        };
        return pdaApplyTransition(entry, &cursor.state, &cursor.stack, &tbl.ret_state_lut);
    }

    /// True once `cursor` has reached the terminal accepting state (`state == accept_state`,
    /// `stack == 0`) with zero valid outgoing token transitions.
    pub fn isTerminalAccept(self: *const CompiledWarpPda, cursor: WarpPdaCursor) bool {
        if (cursor.state != self.table.accept_state or cursor.stack != 0) return false;
        return evalStateValidClassesCpu(self.table, cursor.state, cursor.stack).valid_tok_count == 0;
    }

    pub fn deinit(self: *CompiledWarpPda) void {
        if (self.owns_separate_trans_cls) {
            self.allocator.free(self.token_trans_cls);
        }
        self.allocator.destroy(self.wire_payload);
        self.allocator.free(self.hier_token_class);
    }

    pub fn hierMaskView(self: *const CompiledWarpPda) HierMask202KView {
        return .{
            .token_class = self.hier_token_class.ptr,
            .vocab_size = @intCast(self.hier_token_class.len),
            .escape = .{},
        };
    }

    pub fn initCursor(self: *const CompiledWarpPda) WarpPdaCursor {
        return .{ .stack = 0, .state = self.table.start_state };
    }
};

const BulkKind = enum(u8) {
    str_body,
    str_close_q,
    str_close_q_rb,
    str_close_q_com,
    str_close_q_com_q,
    str_close_q_rs,
    xml_body,
    int_nz,
    int_cont,
    neg_int,
    float_frac,
    exp_part,
    ws_any,
    ws_space,
};

const DeferredBulkEdge = struct {
    from_state: u8,
    to_state: u8,
    kind: BulkKind,
    op: u8 = PDA_OP_NOP,
    aux: u8 = 0,
    exclude_cls: u8 = CLS_INVALID,
};

const PdaBuilder = struct {
    out_allocator: std.mem.Allocator,
    allocator: std.mem.Allocator, // scratch arena for temp lists during compile
    pre: *const VocabPreclassifier,
    wire_payload: *WarpPdaWirePayload,
    table: *WarpPdaTable,
    token_trans_cls: []align(16) u8,
    owns_separate_trans_cls: bool,
    hier_token_class: []align(16) u16,

    next_state: u16 = 0,
    next_cls: u16 = 0,
    next_lut_idx: u8 = 1, // 0 reserved (aux=0 in POP_RET means wildcard pop)
    promoted_count: u16 = 0,
    max_depth_seen: u8 = 0,

    cls_is_str_safe: [MAX_TRANS_CLASSES]bool,
    cls_is_xml_safe: [MAX_TRANS_CLASSES]bool,
    cls_orig_bulk: [MAX_TRANS_CLASSES]u8,
    small_members: [MAX_TRANS_CLASSES][8]i32,
    small_len: [MAX_TRANS_CLASSES]u8,
    deferred_bulk: std.ArrayListUnmanaged(DeferredBulkEdge) = .{},

    fn init(out_allocator: std.mem.Allocator, scratch: std.mem.Allocator, pre: *const VocabPreclassifier) !PdaBuilder {
        const wire = try out_allocator.create(WarpPdaWirePayload);
        errdefer out_allocator.destroy(wire);
        wire.table = pre.empty_table_template.*;

        var owns_separate = false;
        var trans_cls: []align(16) u8 = undefined;
        if (pre.vocab_size == PDA_VOCAB_LEN) {
            @memcpy(&wire.token_trans_cls, pre.base_token_trans_cls[0..PDA_VOCAB_LEN]);
            trans_cls = wire.token_trans_cls[0..];
        } else {
            owns_separate = true;
            trans_cls = try out_allocator.alignedAlloc(u8, 16, pre.vocab_size);
            @memcpy(trans_cls, pre.base_token_trans_cls);
            const copy_len = @min(pre.vocab_size, PDA_VOCAB_LEN);
            @memcpy(wire.token_trans_cls[0..copy_len], trans_cls[0..copy_len]);
            if (copy_len < PDA_VOCAB_LEN) {
                @memset(wire.token_trans_cls[copy_len..], 0);
            }
        }
        errdefer if (owns_separate) out_allocator.free(trans_cls);

        const hier_cls = try out_allocator.alignedAlloc(u16, 16, pre.vocab_size);
        errdefer out_allocator.free(hier_cls);
        @memcpy(hier_cls, pre.base_hier_token_class);

        return PdaBuilder{
            .out_allocator = out_allocator,
            .allocator = scratch,
            .pre = pre,
            .wire_payload = wire,
            .table = &wire.table,
            .token_trans_cls = trans_cls,
            .owns_separate_trans_cls = owns_separate,
            .hier_token_class = hier_cls,
            .next_cls = pre.base_num_classes,
            .cls_is_str_safe = pre.base_cls_is_str_safe,
            .cls_is_xml_safe = pre.base_cls_is_xml_safe,
            .cls_orig_bulk = pre.base_cls_orig_bulk,
            .small_members = pre.base_cls_small_members,
            .small_len = pre.base_cls_small_len,
        };
    }

    fn deinitOnError(self: *PdaBuilder) void {
        self.deferred_bulk.deinit(self.allocator);
        if (self.owns_separate_trans_cls) {
            self.out_allocator.free(self.token_trans_cls);
        }
        self.out_allocator.destroy(self.wire_payload);
        self.out_allocator.free(self.hier_token_class);
    }

    fn newState(self: *PdaBuilder) CompileError!u8 {
        if (self.next_state >= INVALID_STATE) return error.StateOverflow;
        const s: u8 = @intCast(self.next_state);
        self.next_state += 1;
        return s;
    }

    fn allocStackSym(self: *PdaBuilder, sym_value: u8) CompileError!u8 {
        if (sym_value == 0) return error.StackSymbolOverflow;
        for (1..self.next_lut_idx) |i| {
            if (self.table.ret_state_lut[i] == sym_value) return @intCast(i);
        }
        if (self.next_lut_idx >= 64) return error.StackSymbolOverflow;
        const idx = self.next_lut_idx;
        self.next_lut_idx += 1;
        self.table.ret_state_lut[idx] = sym_value;
        return idx;
    }

    /// Promote a single token ID into its own singleton class (O(1), zero 202K rescan!).
    fn singletonClassForTok(self: *PdaBuilder, tid: i32) CompileError!u8 {
        if (tid < 0 or tid >= @as(i32, @intCast(self.pre.vocab_size))) {
            return error.MissingRequiredVocabToken;
        }
        const uid: usize = @intCast(tid);
        const cur_cls = self.token_trans_cls[uid];
        if (cur_cls != CLS_INVALID and self.table.cls_tok_count[cur_cls] == 1) {
            return cur_cls;
        }
        if (self.next_cls >= MAX_TRANS_CLASSES) return error.ClassOverflow;
        const new_c: u8 = @intCast(self.next_cls);
        self.next_cls += 1;
        self.promoted_count += 1;

        if (self.table.cls_tok_count[cur_cls] > 0) {
            self.table.cls_tok_count[cur_cls] -= 1;
        }
        const slen = self.small_len[cur_cls];
        for (0..slen) |k| {
            if (self.small_members[cur_cls][k] == tid) {
                if (k + 1 < slen) {
                    self.small_members[cur_cls][k] = self.small_members[cur_cls][slen - 1];
                }
                self.small_len[cur_cls] -= 1;
                break;
            }
        }
        if (self.table.cls_tok_count[cur_cls] == 1) {
            if (self.small_len[cur_cls] >= 1) {
                self.table.cls_unique_tok[cur_cls] = self.small_members[cur_cls][0];
            } else {
                for (self.token_trans_cls, 0..) |cc, vv| {
                    if (cc == cur_cls) {
                        self.table.cls_unique_tok[cur_cls] = @intCast(vv);
                        break;
                    }
                }
            }
        } else if (self.table.cls_tok_count[cur_cls] == 0) {
            self.table.cls_unique_tok[cur_cls] = -1;
        }

        self.token_trans_cls[uid] = new_c;
        self.hier_token_class[uid] = @as(u16, new_c);
        self.table.cls_tok_count[new_c] = 1;
        self.table.cls_unique_tok[new_c] = tid;
        self.small_members[new_c][0] = tid;
        self.small_len[new_c] = 1;

        const dec = self.pre.decodedSlice(uid);
        self.cls_is_str_safe[new_c] = isValidJsonStringBodyOrEscape(dec);
        self.cls_is_xml_safe[new_c] = isSafeXmlParamBody(dec);
        self.cls_orig_bulk[new_c] = if (cur_cls < BaseBulkClass.FIRST_CANONICAL_SINGLETON)
            cur_cls
        else
            self.cls_orig_bulk[cur_cls];

        return new_c;
    }

    fn reqCanon(self: *PdaBuilder, canon_cls: u8, lit: []const u8) CompileError!u8 {
        if (canon_cls != 0) return canon_cls;
        const tid = self.pre.findDecoded(lit) orelse return error.MissingRequiredVocabToken;
        return self.singletonClassForTok(tid);
    }

    fn setEdge(self: *PdaBuilder, from: u8, cls: u8, next_s: u8, op: u8, aux: u8) void {
        if (cls == CLS_INVALID) return;
        self.table.trans[from][cls] = encodePdaEntry(next_s, op, aux);
    }

    fn addBulk(self: *PdaBuilder, from: u8, to: u8, kind: BulkKind) CompileError!void {
        try self.deferred_bulk.append(self.allocator, .{
            .from_state = from,
            .to_state = to,
            .kind = kind,
        });
    }

    fn addBulkEx(self: *PdaBuilder, from: u8, to: u8, kind: BulkKind, op: u8, aux: u8) CompileError!void {
        try self.deferred_bulk.append(self.allocator, .{
            .from_state = from,
            .to_state = to,
            .kind = kind,
            .op = op,
            .aux = aux,
        });
    }

    fn addBulkExcluding(self: *PdaBuilder, from: u8, to: u8, kind: BulkKind, exclude_cls: u8) CompileError!void {
        try self.deferred_bulk.append(self.allocator, .{
            .from_state = from,
            .to_state = to,
            .kind = kind,
            .exclude_cls = exclude_cls,
        });
    }

    fn emitTokenChain(self: *PdaBuilder, start_s: u8, end_s: u8, toks: []const i32) CompileError!void {
        std.debug.assert(toks.len >= 1);
        var cur = start_s;
        for (toks, 0..) |tid, idx| {
            const cls = try self.singletonClassForTok(tid);
            const nxt = if (idx + 1 == toks.len) end_s else try self.newState();
            self.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
            cur = nxt;
        }
    }

    fn emitLiteralChainToNew(self: *PdaBuilder, start_s: u8, text: []const u8) CompileError!u8 {
        var toks = std.ArrayListUnmanaged(i32){};
        defer toks.deinit(self.allocator);
        try self.pre.tokenizeLiteral(text, &toks, self.allocator);
        if (toks.items.len == 0) return start_s;
        const end_s = try self.newState();
        try self.emitTokenChain(start_s, end_s, toks.items);
        return end_s;
    }

    fn finish(self: *PdaBuilder, start_s: u8, accept_s: u8, sha256: [32]u8, t0: i128) CompiledWarpPda {
        const nc: usize = self.next_cls;
        for (self.deferred_bulk.items) |be| {
            const entry = encodePdaEntry(be.to_state, be.op, be.aux);
            for (1..nc) |c| {
                if (be.exclude_cls != CLS_INVALID and c == be.exclude_cls) continue;
                if ((self.table.trans[be.from_state][c] & 0xFF) != INVALID_STATE) continue;
                const ob = self.cls_orig_bulk[c];
                const matches = switch (be.kind) {
                    .str_body => self.cls_is_str_safe[c],
                    .str_close_q => (c == BaseBulkClass.STR_CLOSE_Q or c == BaseBulkClass.STR_CLOSE_Q_WITH_LT) or
                        (ob == BaseBulkClass.STR_CLOSE_Q or ob == BaseBulkClass.STR_CLOSE_Q_WITH_LT),
                    .str_close_q_rb => (c == BaseBulkClass.STR_CLOSE_Q_RB) or (ob == BaseBulkClass.STR_CLOSE_Q_RB),
                    .str_close_q_com => (c == BaseBulkClass.STR_CLOSE_Q_COM) or (ob == BaseBulkClass.STR_CLOSE_Q_COM),
                    .str_close_q_com_q => (c == BaseBulkClass.STR_CLOSE_Q_COM_Q) or (ob == BaseBulkClass.STR_CLOSE_Q_COM_Q),
                    .str_close_q_rs => (c == BaseBulkClass.STR_CLOSE_Q_RS) or (ob == BaseBulkClass.STR_CLOSE_Q_RS),
                    .xml_body => self.cls_is_xml_safe[c],
                    .int_nz => (c == BaseBulkClass.INT_NZ_DIGITS) or (ob == BaseBulkClass.INT_NZ_DIGITS),
                    .int_cont => (c == BaseBulkClass.INT_NZ_DIGITS or c == BaseBulkClass.INT_ZERO_LEAD or c == self.pre.canon.zero) or
                        (ob == BaseBulkClass.INT_NZ_DIGITS or ob == BaseBulkClass.INT_ZERO_LEAD),
                    .neg_int => (c == BaseBulkClass.NEG_INT) or (ob == BaseBulkClass.NEG_INT),
                    .float_frac => (c == BaseBulkClass.FLOAT_FRAC) or (ob == BaseBulkClass.FLOAT_FRAC),
                    .exp_part => (c == BaseBulkClass.EXP_PART) or (ob == BaseBulkClass.EXP_PART),
                    .ws_any => (c == BaseBulkClass.WS_SPACE or c == BaseBulkClass.WS_NEWLINE or c == self.pre.canon.nl) or
                        (ob == BaseBulkClass.WS_SPACE or ob == BaseBulkClass.WS_NEWLINE),
                    .ws_space => (c == BaseBulkClass.WS_SPACE) or (ob == BaseBulkClass.WS_SPACE),
                };
                if (matches) {
                    self.table.trans[be.from_state][c] = entry;
                }
            }
        }
        self.deferred_bulk.deinit(self.allocator);

        std.debug.assert(self.next_state <= INVALID_STATE);
        std.debug.assert(self.next_cls <= MAX_TRANS_CLASSES);
        self.table.num_states = @intCast(self.next_state);
        // Matches CUDA WarpPdaTable convention (strata_glimmer_warp_pda.cuh:810): 0 encodes 256 classes!
        self.table.num_classes = @truncate(self.next_cls);
        self.table.start_state = start_s;
        self.table.accept_state = accept_s;
        finalizeStateFastTablesActiveOnly(self.table);
        if (self.owns_separate_trans_cls) {
            const copy_len = @min(self.token_trans_cls.len, PDA_VOCAB_LEN);
            @memcpy(self.wire_payload.token_trans_cls[0..copy_len], self.token_trans_cls[0..copy_len]);
            if (copy_len < PDA_VOCAB_LEN) {
                @memset(self.wire_payload.token_trans_cls[copy_len..], 0);
            }
        }

        const t1 = std.time.nanoTimestamp();
        const elapsed: u64 = if (t1 > t0) @intCast(t1 - t0) else 0;

        return CompiledWarpPda{
            .allocator = self.out_allocator,
            .wire_payload = self.wire_payload,
            .table = self.table,
            .token_trans_cls = self.token_trans_cls,
            .owns_separate_trans_cls = self.owns_separate_trans_cls,
            .hier_token_class = self.hier_token_class,
            .schema_sha256 = sha256,
            .compile_ns = elapsed,
            .promoted_singletons = self.promoted_count,
            .max_compiled_depth = self.max_depth_seen,
        };
    }
};

// =============================================================================
// 5. Pure-Zig Compiler 1: response_format: {type: "json_object"} (Depth <= 8!)
// =============================================================================

/// Compiles OpenAI `response_format: {type: "json_object"}` into a full recursive
/// bracket-balanced JSON object PDA up to depth 8 using the 1-register uint64_t stack!
pub fn compileJsonObjectToWarpPda(
    allocator: std.mem.Allocator,
    pre: *const VocabPreclassifier,
) CompileError!CompiledWarpPda {
    const t0 = std.time.nanoTimestamp();
    var sha: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash("glimmer:json_object:v1", &sha, .{});

    var sfb = std.heap.stackFallback(16 * 1024, allocator);
    var scratch_arena = std.heap.ArenaAllocator.init(sfb.get());
    defer scratch_arena.deinit();

    var b = try PdaBuilder.init(allocator, scratch_arena.allocator(), pre);
    errdefer b.deinitOnError();
    b.max_depth_seen = MAX_STACK_DEPTH;

    const c_lb = try b.reqCanon(pre.canon.lbrace, "{");
    const c_rb = try b.reqCanon(pre.canon.rbrace, "}");
    const c_ls = try b.reqCanon(pre.canon.lbracket, "[");
    const c_rs = try b.reqCanon(pre.canon.rbracket, "]");
    const c_col = try b.reqCanon(pre.canon.colon, ":");
    const c_com = try b.reqCanon(pre.canon.comma, ",");
    const c_q = try b.reqCanon(pre.canon.quote, "\"");
    const c_true = try b.reqCanon(pre.canon.kw_true, "true");
    const c_false = try b.reqCanon(pre.canon.kw_false, "false");
    const c_null = try b.reqCanon(pre.canon.kw_null, "null");
    const c_zero = try b.reqCanon(pre.canon.zero, "0");
    const c_minus = try b.reqCanon(pre.canon.minus, "-");
    const c_dot = try b.reqCanon(pre.canon.dot, ".");

    const c_lb_q = pre.canon.lb_q;
    const c_q_c_q = pre.canon.q_c_q;
    const c_q_c_lb_q = pre.canon.q_c_lb_q;
    const c_q_col = pre.canon.q_colon;
    const c_com_q = pre.canon.comma_q;
    const c_q_com = pre.canon.q_comma;
    const c_q_com_q = pre.canon.q_comma_q;
    const c_q_rb = pre.canon.q_rb;
    const c_q_c_ls = pre.canon.q_c_ls;
    const c_q_rs = pre.canon.q_rs;

    const s_start = try b.newState(); // 0
    const s_accept = try b.newState(); // 1
    const s_obj_first = try b.newState();
    const s_obj_next_key = try b.newState();
    const s_key_body = try b.newState();
    const s_after_key = try b.newState();
    const s_obj_val = try b.newState();
    const s_obj_str = try b.newState();
    const s_obj_num_neg = try b.newState();
    const s_obj_num_zero = try b.newState();
    const s_obj_num_int = try b.newState();
    const s_obj_num_dot = try b.newState();
    const s_obj_num_frac = try b.newState();
    const s_obj_num_exp = try b.newState();
    const s_after_obj_val = try b.newState();

    const s_arr_first = try b.newState();
    const s_arr_next_val = try b.newState();
    const s_arr_str = try b.newState();
    const s_arr_num_neg = try b.newState();
    const s_arr_num_zero = try b.newState();
    const s_arr_num_int = try b.newState();
    const s_arr_num_dot = try b.newState();
    const s_arr_num_frac = try b.newState();
    const s_arr_num_exp = try b.newState();
    const s_after_arr_val = try b.newState();

    const ret_accept = try b.allocStackSym(s_accept);
    const ret_after_obj = try b.allocStackSym(s_after_obj_val);
    const ret_after_arr = try b.allocStackSym(s_after_arr_val);

    try b.addBulk(s_start, s_start, .ws_any);
    b.setEdge(s_start, c_lb, s_obj_first, PDA_OP_PUSH, ret_accept);
    if (c_lb_q != 0) b.setEdge(s_start, c_lb_q, s_key_body, PDA_OP_PUSH, ret_accept);

    try b.addBulk(s_obj_first, s_obj_first, .ws_any);
    b.setEdge(s_obj_first, c_q, s_key_body, PDA_OP_NOP, 0);
    b.setEdge(s_obj_first, c_rb, 0, PDA_OP_POP_RET, 0);

    try b.addBulk(s_obj_next_key, s_obj_next_key, .ws_any);
    b.setEdge(s_obj_next_key, c_q, s_key_body, PDA_OP_NOP, 0);

    try b.addBulk(s_key_body, s_key_body, .str_body);
    b.setEdge(s_key_body, c_q, s_after_key, PDA_OP_NOP, 0);
    try b.addBulk(s_key_body, s_after_key, .str_close_q);
    if (c_q_col != 0) b.setEdge(s_key_body, c_q_col, s_obj_val, PDA_OP_NOP, 0);
    if (c_q_c_q != 0) b.setEdge(s_key_body, c_q_c_q, s_obj_str, PDA_OP_NOP, 0);
    if (c_q_c_lb_q != 0) b.setEdge(s_key_body, c_q_c_lb_q, s_key_body, PDA_OP_PUSH, ret_after_obj);
    if (c_q_c_ls != 0) b.setEdge(s_key_body, c_q_c_ls, s_arr_first, PDA_OP_PUSH, ret_after_obj);

    try b.addBulk(s_after_key, s_after_key, .ws_any);
    b.setEdge(s_after_key, c_col, s_obj_val, PDA_OP_NOP, 0);

    const wireValueCtx = struct {
        fn call(
            bld: *PdaBuilder,
            s_val: u8,
            s_str: u8,
            s_neg: u8,
            s_zero: u8,
            s_int: u8,
            s_dot: u8,
            s_frac: u8,
            s_exp: u8,
            s_after: u8,
            s_next_item: u8,
            ret_after: u8,
            is_obj: bool,
            s_obj_first_st: u8,
            s_key_body_st: u8,
            s_arr_first_st: u8,
            clb: u8,
            crb: u8,
            cls: u8,
            crs: u8,
            ccom: u8,
            cq: u8,
            ct: u8,
            cf: u8,
            cn: u8,
            cz: u8,
            cm: u8,
            cd: u8,
            clbq: u8,
            ccomq: u8,
            cqcom: u8,
            cqcomq: u8,
            cqrb: u8,
            cqrs: u8,
        ) CompileError!void {
            try bld.addBulk(s_val, s_val, .ws_any);
            bld.setEdge(s_val, clb, s_obj_first_st, PDA_OP_PUSH, ret_after);
            if (clbq != 0) bld.setEdge(s_val, clbq, s_key_body_st, PDA_OP_PUSH, ret_after);
            bld.setEdge(s_val, cls, s_arr_first_st, PDA_OP_PUSH, ret_after);
            bld.setEdge(s_val, cq, s_str, PDA_OP_NOP, 0);
            bld.setEdge(s_val, ct, s_after, PDA_OP_NOP, 0);
            bld.setEdge(s_val, cf, s_after, PDA_OP_NOP, 0);
            bld.setEdge(s_val, cn, s_after, PDA_OP_NOP, 0);
            bld.setEdge(s_val, cz, s_zero, PDA_OP_NOP, 0);
            bld.setEdge(s_val, cm, s_neg, PDA_OP_NOP, 0);
            try bld.addBulk(s_val, s_int, .int_nz);
            try bld.addBulk(s_val, s_int, .neg_int);

            try bld.addBulk(s_str, s_str, .str_body);
            bld.setEdge(s_str, cq, s_after, PDA_OP_NOP, 0);
            try bld.addBulk(s_str, s_after, .str_close_q);
            if (cqcom != 0) bld.setEdge(s_str, cqcom, s_next_item, PDA_OP_NOP, 0);
            try bld.addBulk(s_str, s_next_item, .str_close_q_com);
            if (is_obj) {
                if (cqcomq != 0) bld.setEdge(s_str, cqcomq, s_key_body_st, PDA_OP_NOP, 0);
                try bld.addBulk(s_str, s_key_body_st, .str_close_q_com_q);
                if (cqrb != 0) bld.setEdge(s_str, cqrb, 0, PDA_OP_POP_RET, 0);
                try bld.addBulkEx(s_str, 0, .str_close_q_rb, PDA_OP_POP_RET, 0);
            } else {
                if (cqcomq != 0) bld.setEdge(s_str, cqcomq, s_str, PDA_OP_NOP, 0);
                try bld.addBulk(s_str, s_str, .str_close_q_com_q);
                if (cqrs != 0) bld.setEdge(s_str, cqrs, 0, PDA_OP_POP_RET, 0);
                try bld.addBulkEx(s_str, 0, .str_close_q_rs, PDA_OP_POP_RET, 0);
            }

            bld.setEdge(s_neg, cz, s_zero, PDA_OP_NOP, 0);
            try bld.addBulk(s_neg, s_int, .int_nz);

            const close_cls = if (is_obj) crb else crs;
            const num_end_states = [_]u8{ s_zero, s_int, s_frac, s_exp };
            for (num_end_states) |ns| {
                try bld.addBulk(ns, s_after, .ws_any);
                bld.setEdge(ns, ccom, s_next_item, PDA_OP_NOP, 0);
                if (is_obj and ccomq != 0) bld.setEdge(ns, ccomq, s_key_body_st, PDA_OP_NOP, 0);
                if (!is_obj and ccomq != 0) bld.setEdge(ns, ccomq, s_str, PDA_OP_NOP, 0);
                bld.setEdge(ns, close_cls, 0, PDA_OP_POP_RET, 0);
            }
            try bld.addBulk(s_int, s_int, .int_cont);
            bld.setEdge(s_int, cd, s_dot, PDA_OP_NOP, 0);
            try bld.addBulk(s_int, s_frac, .float_frac);
            try bld.addBulk(s_int, s_exp, .exp_part);

            bld.setEdge(s_zero, cd, s_dot, PDA_OP_NOP, 0);
            try bld.addBulk(s_zero, s_frac, .float_frac);
            try bld.addBulk(s_zero, s_exp, .exp_part);

            try bld.addBulk(s_dot, s_frac, .int_cont);
            try bld.addBulk(s_frac, s_frac, .int_cont);
            try bld.addBulk(s_frac, s_exp, .exp_part);
            try bld.addBulk(s_exp, s_exp, .int_cont);

            try bld.addBulk(s_after, s_after, .ws_any);
            bld.setEdge(s_after, ccom, s_next_item, PDA_OP_NOP, 0);
            if (is_obj and ccomq != 0) bld.setEdge(s_after, ccomq, s_key_body_st, PDA_OP_NOP, 0);
            if (!is_obj and ccomq != 0) bld.setEdge(s_after, ccomq, s_str, PDA_OP_NOP, 0);
            bld.setEdge(s_after, close_cls, 0, PDA_OP_POP_RET, 0);
        }
    }.call;

    try wireValueCtx(
        &b,
        s_obj_val,
        s_obj_str,
        s_obj_num_neg,
        s_obj_num_zero,
        s_obj_num_int,
        s_obj_num_dot,
        s_obj_num_frac,
        s_obj_num_exp,
        s_after_obj_val,
        s_obj_next_key,
        ret_after_obj,
        true,
        s_obj_first,
        s_key_body,
        s_arr_first,
        c_lb,
        c_rb,
        c_ls,
        c_rs,
        c_com,
        c_q,
        c_true,
        c_false,
        c_null,
        c_zero,
        c_minus,
        c_dot,
        c_lb_q,
        c_com_q,
        c_q_com,
        c_q_com_q,
        c_q_rb,
        c_q_rs,
    );

    b.setEdge(s_arr_first, c_rs, 0, PDA_OP_POP_RET, 0);
    try wireValueCtx(
        &b,
        s_arr_first,
        s_arr_str,
        s_arr_num_neg,
        s_arr_num_zero,
        s_arr_num_int,
        s_arr_num_dot,
        s_arr_num_frac,
        s_arr_num_exp,
        s_after_arr_val,
        s_arr_next_val,
        ret_after_arr,
        false,
        s_obj_first,
        s_key_body,
        s_arr_first,
        c_lb,
        c_rb,
        c_ls,
        c_rs,
        c_com,
        c_q,
        c_true,
        c_false,
        c_null,
        c_zero,
        c_minus,
        c_dot,
        c_lb_q,
        c_com_q,
        c_q_com,
        c_q_com_q,
        c_q_rb,
        c_q_rs,
    );

    try b.addBulk(s_arr_next_val, s_arr_next_val, .ws_any);
    b.setEdge(s_arr_next_val, c_lb, s_obj_first, PDA_OP_PUSH, ret_after_arr);
    if (c_lb_q != 0) b.setEdge(s_arr_next_val, c_lb_q, s_key_body, PDA_OP_PUSH, ret_after_arr);
    b.setEdge(s_arr_next_val, c_ls, s_arr_first, PDA_OP_PUSH, ret_after_arr);
    b.setEdge(s_arr_next_val, c_q, s_arr_str, PDA_OP_NOP, 0);
    b.setEdge(s_arr_next_val, c_true, s_after_arr_val, PDA_OP_NOP, 0);
    b.setEdge(s_arr_next_val, c_false, s_after_arr_val, PDA_OP_NOP, 0);
    b.setEdge(s_arr_next_val, c_null, s_after_arr_val, PDA_OP_NOP, 0);
    b.setEdge(s_arr_next_val, c_zero, s_arr_num_zero, PDA_OP_NOP, 0);
    b.setEdge(s_arr_next_val, c_minus, s_arr_num_neg, PDA_OP_NOP, 0);
    try b.addBulk(s_arr_next_val, s_arr_num_int, .int_nz);
    try b.addBulk(s_arr_next_val, s_arr_num_int, .neg_int);

    return b.finish(s_start, s_accept, sha, t0);
}

// =============================================================================
// 6. Pure-Zig Compiler 2: OpenAI response_format json_schema -> WarpPdaTable
// =============================================================================

const SchemaCompilerCtx = struct {
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    root_schema: std.json.Value,

    const DelimAction = struct {
        cls: u8,
        next_state: u8,
        op: u8 = PDA_OP_NOP,
        aux: u8 = 0,
    };

    const SchemaType = enum {
        object,
        string,
        integer,
        number,
        boolean,
        null_type,
        array,
    };

    fn resolveRef(self: *const SchemaCompilerCtx, node: std.json.Value, hops: usize) CompileError!std.json.Value {
        if (hops > 8) return error.MaxDepthExceeded;
        if (node != .object) return node;
        if (node.object.get("$ref")) |ref_val| {
            if (ref_val != .string) return error.InvalidSchema;
            const ref = ref_val.string;
            if (!std.mem.startsWith(u8, ref, "#/")) return error.UnsupportedSchemaFeature;
            var cur = self.root_schema;
            var it = std.mem.splitScalar(u8, ref[2..], '/');
            while (it.next()) |seg| {
                if (cur != .object) return error.InvalidSchema;
                cur = cur.object.get(seg) orelse return error.InvalidSchema;
            }
            return self.resolveRef(cur, hops + 1);
        }
        return node;
    }

    fn hasRequiredProperty(node: std.json.Value) bool {
        if (node != .object) return false;
        const pv = node.object.get("properties") orelse return false;
        if (pv != .object or pv.object.count() == 0) return false;
        const rv = node.object.get("required") orelse return false;
        if (rv != .array or rv.array.items.len == 0) return false;
        for (rv.array.items) |item| {
            if (item == .string and pv.object.get(item.string) != null) return true;
        }
        return false;
    }

    fn rejectUnsupportedKeywords(obj: std.json.ObjectMap) CompileError!void {
        if (obj.get("oneOf") != null) return error.UnsupportedSchemaFeature;
        if (obj.get("allOf") != null) return error.UnsupportedSchemaFeature;
        if (obj.get("pattern") != null) return error.UnsupportedSchemaFeature;
        if (obj.get("maxItems") != null) return error.UnsupportedSchemaFeature;
    }

    fn unwrapNullableNode(
        self: *const SchemaCompilerCtx,
        raw_node: std.json.Value,
        depth: usize,
    ) CompileError!struct { node: std.json.Value, nullable: bool } {
        if (depth > 16) return error.MaxDepthExceeded;
        const resolved = try self.resolveRef(raw_node, 0);
        if (resolved != .object) return error.InvalidSchema;
        const obj = resolved.object;
        try rejectUnsupportedKeywords(obj);

        if (obj.get("anyOf")) |ao| {
            if (ao != .array or ao.array.items.len == 0) return error.InvalidSchema;
            var nullable = false;
            var non_null_branch: ?std.json.Value = null;
            for (ao.array.items) |sub_raw| {
                const sub = try self.resolveRef(sub_raw, 0);
                if (sub != .object) return error.InvalidSchema;
                if (sub.object.get("type")) |tv| {
                    if (tv == .string and std.mem.eql(u8, tv.string, "null")) {
                        nullable = true;
                        continue;
                    }
                }
                if (non_null_branch != null) {
                    // Multi-branch non-null anyOf cannot be silently narrowed!
                    return error.UnsupportedSchemaFeature;
                }
                non_null_branch = sub;
            }
            if (non_null_branch) |branch| {
                const inner = try self.unwrapNullableNode(branch, depth + 1);
                return .{ .node = inner.node, .nullable = nullable or inner.nullable };
            }
            if (nullable) return .{ .node = resolved, .nullable = true };
            return error.InvalidSchema;
        }
        return .{ .node = resolved, .nullable = false };
    }

    fn parseSchemaType(
        self: *const SchemaCompilerCtx,
        raw_node: std.json.Value,
        depth: usize,
    ) CompileError!struct { primary: SchemaType, nullable: bool } {
        if (depth > 16) return error.MaxDepthExceeded;
        const unwrapped = try self.unwrapNullableNode(raw_node, depth);
        const node = unwrapped.node;
        var nullable = unwrapped.nullable;
        if (node != .object) return error.InvalidSchema;
        const obj = node.object;
        try rejectUnsupportedKeywords(obj);

        if (obj.get("anyOf") != null and nullable) {
            return .{ .primary = .null_type, .nullable = true };
        }

        if (obj.get("type")) |tv| {
            switch (tv) {
                .string => |s| return .{ .primary = try strToSchemaType(s), .nullable = nullable },
                .array => |arr| {
                    var primary: ?SchemaType = null;
                    for (arr.items) |item| {
                        if (item != .string) return error.InvalidSchema;
                        if (std.mem.eql(u8, item.string, "null")) {
                            nullable = true;
                        } else if (primary == null) {
                            primary = try strToSchemaType(item.string);
                        } else {
                            // Multi-type non-null union cannot be silently narrowed!
                            return error.UnsupportedSchemaFeature;
                        }
                    }
                    if (primary) |p| return .{ .primary = p, .nullable = nullable };
                    if (nullable) return .{ .primary = .null_type, .nullable = true };
                    return error.InvalidSchema;
                },
                else => return error.InvalidSchema,
            }
        }

        if (obj.get("properties") != null) return .{ .primary = .object, .nullable = nullable };
        if (obj.get("items") != null) return .{ .primary = .array, .nullable = nullable };
        if (obj.get("enum")) |ev| {
            if (ev == .array and ev.array.items.len > 0) {
                return switch (ev.array.items[0]) {
                    .string => .{ .primary = .string, .nullable = nullable },
                    .integer => .{ .primary = .integer, .nullable = nullable },
                    .float => .{ .primary = .number, .nullable = nullable },
                    .bool => .{ .primary = .boolean, .nullable = nullable },
                    .null => .{ .primary = .null_type, .nullable = true },
                    else => error.InvalidSchema,
                };
            }
        }
        return error.InvalidSchema;
    }

    fn strToSchemaType(s: []const u8) CompileError!SchemaType {
        if (std.mem.eql(u8, s, "object")) return .object;
        if (std.mem.eql(u8, s, "string")) return .string;
        if (std.mem.eql(u8, s, "integer")) return .integer;
        if (std.mem.eql(u8, s, "number")) return .number;
        if (std.mem.eql(u8, s, "boolean")) return .boolean;
        if (std.mem.eql(u8, s, "null")) return .null_type;
        if (std.mem.eql(u8, s, "array")) return .array;
        return error.UnsupportedSchemaFeature;
    }

    fn emitStringTrie(
        self: *SchemaCompilerCtx,
        start_s: u8,
        end_s: u8,
        items: []const []const u8,
        close_cls: u8,
        close_op: u8,
        close_aux: u8,
        alt_closes: []const DelimAction,
    ) CompileError!void {
        if (items.len == 0) return error.InvalidSchema;
        var tok_seqs = try self.allocator.alloc([]i32, items.len);
        defer {
            for (tok_seqs) |seq| self.allocator.free(seq);
            self.allocator.free(tok_seqs);
        }
        @memset(tok_seqs, &.{});

        var tmp = std.ArrayListUnmanaged(i32){};
        defer tmp.deinit(self.allocator);
        for (items, 0..) |s, idx| {
            tmp.clearRetainingCapacity();
            try self.b.pre.tokenizeLiteral(s, &tmp, self.allocator);
            tok_seqs[idx] = try self.allocator.dupe(i32, tmp.items);
        }

        for (tok_seqs) |seq| {
            if (seq.len == 0) {
                self.b.setEdge(start_s, close_cls, end_s, close_op, close_aux);
                for (alt_closes) |alt| {
                    self.b.setEdge(start_s, alt.cls, alt.next_state, alt.op, alt.aux);
                }
                continue;
            }
            var cur = start_s;
            for (seq, 0..) |tid, k| {
                const cls = try self.b.singletonClassForTok(tid);
                const existing = self.b.table.trans[cur][cls];
                const existing_ns: u8 = @truncate(existing & 0xFF);
                if (existing_ns != INVALID_STATE) {
                    cur = existing_ns;
                } else {
                    const nxt = try self.b.newState();
                    self.b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                    cur = nxt;
                }
                if (k + 1 == seq.len) {
                    self.b.setEdge(cur, close_cls, end_s, close_op, close_aux);
                    for (alt_closes) |alt| {
                        self.b.setEdge(cur, alt.cls, alt.next_state, alt.op, alt.aux);
                    }
                }
            }
        }
    }

    fn compileValue(
        self: *SchemaCompilerCtx,
        raw_node: std.json.Value,
        entry_s: u8,
        after_s: u8,
        depth: u8,
        already_opened_quote: bool,
        already_opened_obj_key: bool,
        already_opened_arr: bool,
        fused_str_closes: []const DelimAction,
        after_delims: []const DelimAction,
    ) CompileError!void {
        const unwrapped = try self.unwrapNullableNode(raw_node, 0);
        const node = unwrapped.node;
        if (node != .object) return error.InvalidSchema;
        const obj = node.object;
        const ty_info = try self.parseSchemaType(raw_node, 0);

        if (ty_info.nullable and !already_opened_quote and !already_opened_obj_key and !already_opened_arr) {
            const c_null = try self.b.reqCanon(self.b.pre.canon.kw_null, "null");
            self.b.setEdge(entry_s, c_null, after_s, PDA_OP_NOP, 0);
        }

        if (obj.get("const")) |cv| {
            // Keep enum/const trie terminal states deterministic for ForcedSplice (do NOT add q_comma/q_comma_q)!
            var enum_fused: [2]DelimAction = undefined;
            var n_ef: usize = 0;
            for (fused_str_closes) |f| {
                if (f.cls != self.b.pre.canon.q_comma and f.cls != self.b.pre.canon.q_comma_q and n_ef < enum_fused.len) {
                    enum_fused[n_ef] = f;
                    n_ef += 1;
                }
            }
            try self.compileConstOrEnum(
                &.{cv},
                ty_info.primary,
                entry_s,
                after_s,
                already_opened_quote,
                enum_fused[0..n_ef],
                after_delims,
            );
            return;
        }
        if (obj.get("enum")) |ev| {
            if (ev != .array or ev.array.items.len == 0) return error.InvalidSchema;
            var enum_fused: [2]DelimAction = undefined;
            var n_ef: usize = 0;
            for (fused_str_closes) |f| {
                if (f.cls != self.b.pre.canon.q_comma and f.cls != self.b.pre.canon.q_comma_q and n_ef < enum_fused.len) {
                    enum_fused[n_ef] = f;
                    n_ef += 1;
                }
            }
            try self.compileConstOrEnum(
                ev.array.items,
                ty_info.primary,
                entry_s,
                after_s,
                already_opened_quote,
                enum_fused[0..n_ef],
                after_delims,
            );
            return;
        }

        switch (ty_info.primary) {
            .string => {
                const c_q = try self.b.reqCanon(self.b.pre.canon.quote, "\"");
                const str_s = if (already_opened_quote) entry_s else blk: {
                    const s = try self.b.newState();
                    self.b.setEdge(entry_s, c_q, s, PDA_OP_NOP, 0);
                    break :blk s;
                };
                try self.b.addBulk(str_s, str_s, .str_body);
                self.b.setEdge(str_s, c_q, after_s, PDA_OP_NOP, 0);
                try self.b.addBulk(str_s, after_s, .str_close_q);
                for (fused_str_closes) |f| {
                    self.b.setEdge(str_s, f.cls, f.next_state, f.op, f.aux);
                    if (f.cls != 0 and f.cls == self.b.pre.canon.q_rb) {
                        try self.b.addBulkEx(str_s, f.next_state, .str_close_q_rb, f.op, f.aux);
                    } else if (f.cls != 0 and f.cls == self.b.pre.canon.q_comma) {
                        try self.b.addBulkEx(str_s, f.next_state, .str_close_q_com, f.op, f.aux);
                    } else if (f.cls != 0 and f.cls == self.b.pre.canon.q_comma_q) {
                        try self.b.addBulkEx(str_s, f.next_state, .str_close_q_com_q, f.op, f.aux);
                    } else if (f.cls != 0 and f.cls == self.b.pre.canon.q_rs) {
                        try self.b.addBulkEx(str_s, f.next_state, .str_close_q_rs, f.op, f.aux);
                    }
                }
            },
            .boolean => {
                const c_true = try self.b.reqCanon(self.b.pre.canon.kw_true, "true");
                const c_false = try self.b.reqCanon(self.b.pre.canon.kw_false, "false");
                self.b.setEdge(entry_s, c_true, after_s, PDA_OP_NOP, 0);
                self.b.setEdge(entry_s, c_false, after_s, PDA_OP_NOP, 0);
            },
            .null_type => {
                const c_null = try self.b.reqCanon(self.b.pre.canon.kw_null, "null");
                self.b.setEdge(entry_s, c_null, after_s, PDA_OP_NOP, 0);
            },
            .integer => {
                const c_zero = try self.b.reqCanon(self.b.pre.canon.zero, "0");
                const c_minus = try self.b.reqCanon(self.b.pre.canon.minus, "-");
                const s_neg = try self.b.newState();
                const s_digits = try self.b.newState();

                self.b.setEdge(entry_s, c_minus, s_neg, PDA_OP_NOP, 0);
                self.b.setEdge(entry_s, c_zero, after_s, PDA_OP_NOP, 0);
                try self.b.addBulk(entry_s, s_digits, .int_nz);
                try self.b.addBulk(entry_s, s_digits, .neg_int);

                self.b.setEdge(s_neg, c_zero, after_s, PDA_OP_NOP, 0);
                try self.b.addBulk(s_neg, s_digits, .int_nz);

                try self.b.addBulk(s_digits, s_digits, .int_cont);
                for (after_delims) |d| {
                    self.b.setEdge(s_digits, d.cls, d.next_state, d.op, d.aux);
                }
            },
            .number => {
                const c_zero = try self.b.reqCanon(self.b.pre.canon.zero, "0");
                const c_minus = try self.b.reqCanon(self.b.pre.canon.minus, "-");
                const c_dot = try self.b.reqCanon(self.b.pre.canon.dot, ".");
                const s_neg = try self.b.newState();
                const s_after_zero = try self.b.newState();
                const s_int = try self.b.newState();
                const s_dot = try self.b.newState();
                const s_frac = try self.b.newState();
                const s_exp = try self.b.newState();

                self.b.setEdge(entry_s, c_minus, s_neg, PDA_OP_NOP, 0);
                self.b.setEdge(entry_s, c_zero, s_after_zero, PDA_OP_NOP, 0);
                try self.b.addBulk(entry_s, s_int, .int_nz);
                try self.b.addBulk(entry_s, s_int, .neg_int);

                self.b.setEdge(s_neg, c_zero, s_after_zero, PDA_OP_NOP, 0);
                try self.b.addBulk(s_neg, s_int, .int_nz);

                try self.b.addBulk(s_int, s_int, .int_cont);
                self.b.setEdge(s_int, c_dot, s_dot, PDA_OP_NOP, 0);
                try self.b.addBulk(s_int, s_frac, .float_frac);
                try self.b.addBulk(s_int, s_exp, .exp_part);

                self.b.setEdge(s_after_zero, c_dot, s_dot, PDA_OP_NOP, 0);
                try self.b.addBulk(s_after_zero, s_frac, .float_frac);
                try self.b.addBulk(s_after_zero, s_exp, .exp_part);

                try self.b.addBulk(s_dot, s_frac, .int_cont);
                try self.b.addBulk(s_frac, s_frac, .int_cont);
                try self.b.addBulk(s_frac, s_exp, .exp_part);
                try self.b.addBulk(s_exp, s_exp, .int_cont);

                for ([_]u8{ s_after_zero, s_int, s_frac, s_exp }) |ns| {
                    for (after_delims) |d| {
                        self.b.setEdge(ns, d.cls, d.next_state, d.op, d.aux);
                    }
                }
            },
            .object => {
                try self.compileObject(node, entry_s, after_s, depth, already_opened_obj_key);
            },
            .array => {
                try self.compileArray(node, entry_s, after_s, depth, already_opened_arr);
            },
        }
    }

    fn compileConstOrEnum(
        self: *SchemaCompilerCtx,
        values: []const std.json.Value,
        primary: SchemaType,
        entry_s: u8,
        after_s: u8,
        already_opened_quote: bool,
        fused_str_closes: []const DelimAction,
        after_delims: []const DelimAction,
    ) CompileError!void {
        if (primary == .string) {
            const c_q = try self.b.reqCanon(self.b.pre.canon.quote, "\"");
            var strs = try self.allocator.alloc([]u8, values.len);
            defer {
                for (strs) |s| self.allocator.free(s);
                self.allocator.free(strs);
            }
            @memset(strs, &.{});
            var n: usize = 0;
            var has_null = false;
            for (values) |v| {
                if (v == .string) {
                    strs[n] = try jsonEscapeInner(self.allocator, v.string);
                    n += 1;
                } else if (v == .null and !already_opened_quote) {
                    const c_null = try self.b.reqCanon(self.b.pre.canon.kw_null, "null");
                    self.b.setEdge(entry_s, c_null, after_s, PDA_OP_NOP, 0);
                    has_null = true;
                }
            }
            if (n == 0) {
                if (!has_null) return error.InvalidSchema;
                return;
            }
            const start_s = if (already_opened_quote) entry_s else blk: {
                const s = try self.b.newState();
                self.b.setEdge(entry_s, c_q, s, PDA_OP_NOP, 0);
                break :blk s;
            };
            const str_views = try self.allocator.alloc([]const u8, n);
            defer self.allocator.free(str_views);
            for (0..n) |i| str_views[i] = strs[i];
            try self.emitStringTrie(start_s, after_s, str_views, c_q, PDA_OP_NOP, 0, fused_str_closes);
            return;
        }

        // Tokenize all non-string enum/const literals first so prefix collisions are handled cleanly!
        var tok_seqs = std.ArrayListUnmanaged([]i32){};
        defer {
            for (tok_seqs.items) |seq| self.allocator.free(seq);
            tok_seqs.deinit(self.allocator);
        }
        var lit_buf = std.ArrayListUnmanaged(u8){};
        defer lit_buf.deinit(self.allocator);
        var tok_buf = std.ArrayListUnmanaged(i32){};
        defer tok_buf.deinit(self.allocator);
        for (values) |v| {
            lit_buf.clearRetainingCapacity();
            tok_buf.clearRetainingCapacity();
            switch (v) {
                .integer => |iv| try lit_buf.writer(self.allocator).print("{d}", .{iv}),
                .float => |fv| try lit_buf.writer(self.allocator).print("{d}", .{fv}),
                .bool => |bv| try lit_buf.appendSlice(self.allocator, if (bv) "true" else "false"),
                .null => try lit_buf.appendSlice(self.allocator, "null"),
                else => continue,
            }
            try self.b.pre.tokenizeLiteral(lit_buf.items, &tok_buf, self.allocator);
            if (tok_buf.items.len == 0) continue;
            try tok_seqs.append(self.allocator, try self.allocator.dupe(i32, tok_buf.items));
        }
        if (tok_seqs.items.len == 0) return error.InvalidSchema;

        // Detect strict token-prefix collisions (e.g. enum [10, 100] -> [10] is prefix of [10, 0])
        var has_prefix_collision = false;
        for (tok_seqs.items, 0..) |a, i| {
            for (tok_seqs.items, 0..) |b_seq, j| {
                if (i == j or a.len >= b_seq.len) continue;
                if (std.mem.eql(i32, a, b_seq[0..a.len])) {
                    has_prefix_collision = true;
                    break;
                }
            }
            if (has_prefix_collision) break;
        }

        if (has_prefix_collision) {
            if (after_delims.len == 0) return error.UnsupportedSchemaFeature;
            // Give EVERY enum value its own terminal trie node and attach after_delims there!
            for (tok_seqs.items) |seq| {
                var cur = entry_s;
                for (seq) |tid| {
                    const cls = try self.b.singletonClassForTok(tid);
                    const existing_ns: u8 = @truncate(self.b.table.trans[cur][cls] & 0xFF);
                    if (existing_ns != INVALID_STATE) {
                        cur = existing_ns;
                    } else {
                        const nxt = try self.b.newState();
                        self.b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                        cur = nxt;
                    }
                }
                for (after_delims) |d| {
                    self.b.setEdge(cur, d.cls, d.next_state, d.op, d.aux);
                }
            }
        } else {
            for (tok_seqs.items) |seq| {
                var cur = entry_s;
                for (seq, 0..) |tid, k| {
                    const cls = try self.b.singletonClassForTok(tid);
                    if (k + 1 == seq.len) {
                        self.b.setEdge(cur, cls, after_s, PDA_OP_NOP, 0);
                    } else {
                        const existing_ns: u8 = @truncate(self.b.table.trans[cur][cls] & 0xFF);
                        if (existing_ns != INVALID_STATE) {
                            cur = existing_ns;
                        } else {
                            const nxt = try self.b.newState();
                            self.b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                            cur = nxt;
                        }
                    }
                }
            }
        }
    }

    fn canFuseColonQuote(self: *const SchemaCompilerCtx, raw_node: std.json.Value) bool {
        const ty = self.parseSchemaType(raw_node, 0) catch return false;
        return ty.primary == .string and !ty.nullable and self.b.pre.canon.q_c_q != 0;
    }

    fn canFuseColonLbraceQuote(self: *const SchemaCompilerCtx, raw_node: std.json.Value) bool {
        const unwrapped = self.unwrapNullableNode(raw_node, 0) catch return false;
        const ty = self.parseSchemaType(raw_node, 0) catch return false;
        if (ty.primary != .object or ty.nullable or self.b.pre.canon.q_c_lb_q == 0) return false;
        // Only fuse `":{"` if the nested object has >= 1 REQUIRED property (otherwise `{}` must be allowed!)
        return hasRequiredProperty(unwrapped.node);
    }

    fn canFuseColonLbracket(self: *const SchemaCompilerCtx, raw_node: std.json.Value) bool {
        const ty = self.parseSchemaType(raw_node, 0) catch return false;
        return ty.primary == .array and !ty.nullable and self.b.pre.canon.q_c_ls != 0;
    }

    fn compileObject(
        self: *SchemaCompilerCtx,
        node: std.json.Value,
        entry_s: u8,
        after_s: u8,
        depth: u8,
        already_opened_obj_key: bool,
    ) CompileError!void {
        const next_depth: u8 = if (already_opened_obj_key) depth else depth + 1;
        if (next_depth > MAX_STACK_DEPTH) return error.MaxDepthExceeded;
        if (next_depth > self.b.max_depth_seen) self.b.max_depth_seen = next_depth;

        const sym_val: u8 = 0xB0 + next_depth;
        const sym_idx = try self.b.allocStackSym(sym_val);

        const c_lb = try self.b.reqCanon(self.b.pre.canon.lbrace, "{");
        const c_rb = try self.b.reqCanon(self.b.pre.canon.rbrace, "}");
        const c_col = try self.b.reqCanon(self.b.pre.canon.colon, ":");
        const c_com = try self.b.reqCanon(self.b.pre.canon.comma, ",");
        const c_q = try self.b.reqCanon(self.b.pre.canon.quote, "\"");
        const c_lb_q = self.b.pre.canon.lb_q;
        const c_q_col = self.b.pre.canon.q_colon;
        const c_q_c_q = self.b.pre.canon.q_c_q;
        const c_q_c_lb_q = self.b.pre.canon.q_c_lb_q;
        const c_q_c_ls = self.b.pre.canon.q_c_ls;
        const c_com_q = self.b.pre.canon.comma_q;
        const c_q_com = self.b.pre.canon.q_comma;
        const c_q_com_q = self.b.pre.canon.q_comma_q;
        const c_q_rb = self.b.pre.canon.q_rb;

        const props_opt = node.object.get("properties");
        if (props_opt == null or props_opt.? != .object or props_opt.?.object.count() == 0) {
            const s_close = if (already_opened_obj_key) entry_s else blk: {
                const s = try self.b.newState();
                self.b.setEdge(entry_s, c_lb, s, PDA_OP_PUSH, sym_idx);
                break :blk s;
            };
            self.b.setEdge(s_close, c_rb, after_s, PDA_OP_POP_MATCH, sym_idx);
            return;
        }

        const props = props_opt.?.object;

        const PropEntry = struct {
            name: []const u8,
            schema: std.json.Value,
            required: bool,
        };
        var ordered = std.ArrayListUnmanaged(PropEntry){};
        defer ordered.deinit(self.allocator);

        if (node.object.get("required")) |rv| {
            if (rv == .array) {
                for (rv.array.items) |item| {
                    if (item != .string) continue;
                    if (props.get(item.string)) |ps| {
                        try ordered.append(self.allocator, .{
                            .name = item.string,
                            .schema = ps,
                            .required = true,
                        });
                    }
                }
            }
        }
        var pit = props.iterator();
        while (pit.next()) |kv| {
            var already = false;
            for (ordered.items) |existing| {
                if (std.mem.eql(u8, existing.name, kv.key_ptr.*)) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                try ordered.append(self.allocator, .{
                    .name = kv.key_ptr.*,
                    .schema = kv.value_ptr.*,
                    .required = false,
                });
            }
        }

        const n_props = ordered.items.len;
        const key_states = try self.allocator.alloc(u8, n_props);
        defer self.allocator.free(key_states);
        const after_prop_states = try self.allocator.alloc(u8, n_props);
        defer self.allocator.free(after_prop_states);

        for (0..n_props) |i| {
            key_states[i] = if (i == 0 and already_opened_obj_key) entry_s else try self.b.newState();
            after_prop_states[i] = try self.b.newState();
        }

        if (!already_opened_obj_key) {
            if (c_lb_q != 0 and ordered.items[0].required) {
                self.b.setEdge(entry_s, c_lb_q, key_states[0], PDA_OP_PUSH, sym_idx);
            } else {
                const s_open = try self.b.newState();
                self.b.setEdge(entry_s, c_lb, s_open, PDA_OP_PUSH, sym_idx);
                if (!ordered.items[0].required) {
                    var any_req = false;
                    for (ordered.items) |pe| if (pe.required) {
                        any_req = true;
                        break;
                    };
                    if (!any_req) self.b.setEdge(s_open, c_rb, after_s, PDA_OP_POP_MATCH, sym_idx);
                }
                self.b.setEdge(s_open, c_q, key_states[0], PDA_OP_NOP, 0);
            }
        }

        for (ordered.items, 0..) |pe, i| {
            const is_last = (i + 1 == n_props);
            const next_is_req = !is_last and ordered.items[i + 1].required;

            const esc_key = try jsonEscapeInner(self.allocator, pe.name);
            defer self.allocator.free(esc_key);
            const s_after_key_toks = try self.b.emitLiteralChainToNew(key_states[i], esc_key);

            var delims_buf: [2]DelimAction = undefined;
            var n_delims: usize = 0;
            var s_com_shared: ?u8 = null;

            if (is_last) {
                self.b.setEdge(after_prop_states[i], c_rb, after_s, PDA_OP_POP_MATCH, sym_idx);
                delims_buf[n_delims] = .{ .cls = c_rb, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx };
                n_delims += 1;
            } else if (next_is_req) {
                if (c_com_q != 0) {
                    self.b.setEdge(after_prop_states[i], c_com_q, key_states[i + 1], PDA_OP_NOP, 0);
                    delims_buf[n_delims] = .{ .cls = c_com_q, .next_state = key_states[i + 1] };
                    n_delims += 1;
                } else {
                    const s_com = try self.b.newState();
                    s_com_shared = s_com;
                    self.b.setEdge(after_prop_states[i], c_com, s_com, PDA_OP_NOP, 0);
                    self.b.setEdge(s_com, c_q, key_states[i + 1], PDA_OP_NOP, 0);
                    delims_buf[n_delims] = .{ .cls = c_com, .next_state = s_com };
                    n_delims += 1;
                }
            } else {
                if (c_com_q != 0) {
                    self.b.setEdge(after_prop_states[i], c_com_q, key_states[i + 1], PDA_OP_NOP, 0);
                    delims_buf[n_delims] = .{ .cls = c_com_q, .next_state = key_states[i + 1] };
                    n_delims += 1;
                } else {
                    const s_com = try self.b.newState();
                    s_com_shared = s_com;
                    self.b.setEdge(after_prop_states[i], c_com, s_com, PDA_OP_NOP, 0);
                    self.b.setEdge(s_com, c_q, key_states[i + 1], PDA_OP_NOP, 0);
                    delims_buf[n_delims] = .{ .cls = c_com, .next_state = s_com };
                    n_delims += 1;
                }
                self.b.setEdge(after_prop_states[i], c_rb, after_s, PDA_OP_POP_MATCH, sym_idx);
                delims_buf[n_delims] = .{ .cls = c_rb, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx };
                n_delims += 1;
            }

            // Wire fused string-closing BPE merges: `"}`, `",` (706), and `","` (3353)!
            var fused_buf: [3]DelimAction = undefined;
            var n_fused: usize = 0;
            if ((is_last or !next_is_req) and c_q_rb != 0) {
                fused_buf[n_fused] = .{ .cls = c_q_rb, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx };
                n_fused += 1;
            }
            if (!is_last) {
                const is_freeform_str = blk_fs: {
                    const unw = self.unwrapNullableNode(pe.schema, 0) catch break :blk_fs false;
                    if (unw.node != .object) break :blk_fs false;
                    if (unw.node.object.get("enum") != null or unw.node.object.get("const") != null) break :blk_fs false;
                    const ti = self.parseSchemaType(pe.schema, 0) catch break :blk_fs false;
                    break :blk_fs (ti.primary == .string);
                };
                if (is_freeform_str) {
                    if (c_q_com != 0) {
                        const s_com_q = s_com_shared orelse blk: {
                            const s = try self.b.newState();
                            self.b.setEdge(s, c_q, key_states[i + 1], PDA_OP_NOP, 0);
                            break :blk s;
                        };
                        fused_buf[n_fused] = .{ .cls = c_q_com, .next_state = s_com_q };
                        n_fused += 1;
                    }
                    if (c_q_com_q != 0) {
                        // `","` consumes closing `"`, `,`, AND opening `"` of next key -> jump directly to key_states[i+1]!
                        fused_buf[n_fused] = .{ .cls = c_q_com_q, .next_state = key_states[i + 1] };
                        n_fused += 1;
                    }
                }
            }

            if (self.canFuseColonQuote(pe.schema)) {
                const s_val = try self.b.newState();
                self.b.setEdge(s_after_key_toks, c_q_c_q, s_val, PDA_OP_NOP, 0);
                try self.compileValue(
                    pe.schema,
                    s_val,
                    after_prop_states[i],
                    next_depth,
                    true,
                    false,
                    false,
                    fused_buf[0..n_fused],
                    delims_buf[0..n_delims],
                );
            } else if (self.canFuseColonLbraceQuote(pe.schema) and next_depth + 1 <= MAX_STACK_DEPTH) {
                const child_depth: u8 = next_depth + 1;
                if (child_depth > self.b.max_depth_seen) self.b.max_depth_seen = child_depth;
                const child_sym_idx = try self.b.allocStackSym(0xB0 + child_depth);
                const s_val = try self.b.newState();
                self.b.setEdge(s_after_key_toks, c_q_c_lb_q, s_val, PDA_OP_PUSH, child_sym_idx);
                try self.compileValue(
                    pe.schema,
                    s_val,
                    after_prop_states[i],
                    child_depth,
                    false,
                    true,
                    false,
                    &.{},
                    delims_buf[0..n_delims],
                );
            } else if (self.canFuseColonLbracket(pe.schema) and next_depth + 1 <= MAX_STACK_DEPTH) {
                const child_depth: u8 = next_depth + 1;
                if (child_depth > self.b.max_depth_seen) self.b.max_depth_seen = child_depth;
                const child_sym_idx = try self.b.allocStackSym(0xC0 + child_depth);
                const s_val = try self.b.newState();
                self.b.setEdge(s_after_key_toks, c_q_c_ls, s_val, PDA_OP_PUSH, child_sym_idx);
                try self.compileValue(
                    pe.schema,
                    s_val,
                    after_prop_states[i],
                    child_depth,
                    false,
                    false,
                    true,
                    &.{},
                    delims_buf[0..n_delims],
                );
            } else {
                const s_val = try self.b.newState();
                if (c_q_col != 0) {
                    self.b.setEdge(s_after_key_toks, c_q_col, s_val, PDA_OP_NOP, 0);
                } else {
                    const s_mid = try self.b.newState();
                    self.b.setEdge(s_after_key_toks, c_q, s_mid, PDA_OP_NOP, 0);
                    self.b.setEdge(s_mid, c_col, s_val, PDA_OP_NOP, 0);
                }
                try self.compileValue(
                    pe.schema,
                    s_val,
                    after_prop_states[i],
                    next_depth,
                    false,
                    false,
                    false,
                    fused_buf[0..n_fused],
                    delims_buf[0..n_delims],
                );
            }
        }
    }

    fn compileArray(
        self: *SchemaCompilerCtx,
        node: std.json.Value,
        entry_s: u8,
        after_s: u8,
        depth: u8,
        already_opened_arr: bool,
    ) CompileError!void {
        const next_depth: u8 = if (already_opened_arr) depth else depth + 1;
        if (next_depth > MAX_STACK_DEPTH) return error.MaxDepthExceeded;
        if (next_depth > self.b.max_depth_seen) self.b.max_depth_seen = next_depth;

        const sym_idx = try self.b.allocStackSym(0xC0 + next_depth);
        const c_ls = try self.b.reqCanon(self.b.pre.canon.lbracket, "[");
        const c_rs = try self.b.reqCanon(self.b.pre.canon.rbracket, "]");
        const c_com = try self.b.reqCanon(self.b.pre.canon.comma, ",");
        const c_q = try self.b.reqCanon(self.b.pre.canon.quote, "\"");
        const c_com_q = self.b.pre.canon.comma_q;
        const c_q_rs = self.b.pre.canon.q_rs;
        const c_q_com = self.b.pre.canon.q_comma;
        const c_q_com_q = self.b.pre.canon.q_comma_q;

        const s_first = if (already_opened_arr) entry_s else blk: {
            const s = try self.b.newState();
            self.b.setEdge(entry_s, c_ls, s, PDA_OP_PUSH, sym_idx);
            break :blk s;
        };

        var min_items: i64 = 0;
        if (node.object.get("minItems")) |mv| {
            if (mv != .integer or mv.integer < 0) return error.InvalidSchema;
            if (mv.integer > 1) return error.UnsupportedSchemaFeature;
            min_items = mv.integer;
        }
        if (node.object.get("maxItems") != null) return error.UnsupportedSchemaFeature;
        if (min_items == 0) {
            self.b.setEdge(s_first, c_rs, after_s, PDA_OP_POP_MATCH, sym_idx);
        }

        const items_schema = node.object.get("items") orelse {
            self.b.setEdge(s_first, c_rs, after_s, PDA_OP_POP_MATCH, sym_idx);
            return;
        };

        const s_after_item = try self.b.newState();
        const s_next_item = if (min_items > 0) s_first else try self.b.newState();
        self.b.setEdge(s_after_item, c_com, s_next_item, PDA_OP_NOP, 0);
        self.b.setEdge(s_after_item, c_rs, after_s, PDA_OP_POP_MATCH, sym_idx);

        const delims = [_]DelimAction{
            .{ .cls = c_com, .next_state = s_next_item },
            .{ .cls = c_rs, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx },
        };

        // Fast string-element array path (non-nullable string / string enum):
        // wires `"]` (2997), `",` (706), `","` (3353), AND `,"` (3814) cleanly with ZERO trailing comma!
        if (self.canFuseColonQuote(items_schema)) {
            const s_str_entry = try self.b.newState();
            self.b.setEdge(s_first, c_q, s_str_entry, PDA_OP_NOP, 0);
            if (min_items == 0) {
                self.b.setEdge(s_next_item, c_q, s_str_entry, PDA_OP_NOP, 0);
            }
            if (c_com_q != 0) {
                self.b.setEdge(s_after_item, c_com_q, s_str_entry, PDA_OP_NOP, 0);
            }
            var fused_buf: [3]DelimAction = undefined;
            var n_fused: usize = 0;
            if (c_q_rs != 0) {
                fused_buf[n_fused] = .{ .cls = c_q_rs, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx };
                n_fused += 1;
            }
            if (c_q_com != 0) {
                fused_buf[n_fused] = .{ .cls = c_q_com, .next_state = s_next_item };
                n_fused += 1;
            }
            if (c_q_com_q != 0) {
                fused_buf[n_fused] = .{ .cls = c_q_com_q, .next_state = s_str_entry };
                n_fused += 1;
            }
            try self.compileValue(
                items_schema,
                s_str_entry,
                s_after_item,
                next_depth,
                true,
                false,
                false,
                fused_buf[0..n_fused],
                &delims,
            );
            return;
        }

        var fused_buf: [2]DelimAction = undefined;
        var n_fused: usize = 0;
        if (c_q_rs != 0) {
            fused_buf[n_fused] = .{ .cls = c_q_rs, .next_state = after_s, .op = PDA_OP_POP_MATCH, .aux = sym_idx };
            n_fused += 1;
        }
        if (c_q_com != 0) {
            fused_buf[n_fused] = .{ .cls = c_q_com, .next_state = s_next_item };
            n_fused += 1;
        }

        if (min_items > 0) {
            try self.compileValue(
                items_schema,
                s_first,
                s_after_item,
                next_depth,
                false,
                false,
                false,
                fused_buf[0..n_fused],
                &delims,
            );
        } else {
            try self.compileValue(
                items_schema,
                s_next_item,
                s_after_item,
                next_depth,
                false,
                false,
                false,
                fused_buf[0..n_fused],
                &delims,
            );
            for (1..self.b.next_cls) |c| {
                const e = self.b.table.trans[s_next_item][c];
                if ((e & 0xFF) != INVALID_STATE and (self.b.table.trans[s_first][c] & 0xFF) == INVALID_STATE) {
                    self.b.table.trans[s_first][c] = e;
                }
            }
            const n_def = self.b.deferred_bulk.items.len;
            for (0..n_def) |k| {
                const be = self.b.deferred_bulk.items[k];
                if (be.from_state == s_next_item) {
                    try self.b.addBulkEx(s_first, be.to_state, be.kind, be.op, be.aux);
                }
            }
        }
    }
};

/// Compiles an OpenAI `response_format` JSON string OR raw JSON Schema string into a
/// ready-to-upload `CompiledWarpPda` (<= 256 KiB table + 197.3 KiB class map + HierMask-202K!).
pub fn compileJsonSchemaToWarpPda(
    allocator: std.mem.Allocator,
    pre: *const VocabPreclassifier,
    schema_or_response_format_json: []const u8,
) CompileError!CompiledWarpPda {
    if (schema_or_response_format_json.len == 0 or schema_or_response_format_json.len > MAX_SCHEMA_JSON_BYTES) {
        return error.InvalidSchema;
    }
    if (!validateJsonNestingDepth(schema_or_response_format_json, MAX_JSON_NESTING_DEPTH)) {
        return error.MaxDepthExceeded;
    }
    const t0 = std.time.nanoTimestamp();
    var sha: [32]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("glimmer:json_schema:v1:");
    hasher.update(schema_or_response_format_json);
    hasher.final(&sha);

    var sfb = std.heap.stackFallback(32 * 1024, allocator);
    var scratch_arena = std.heap.ArenaAllocator.init(sfb.get());
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, scratch, schema_or_response_format_json, .{}) catch {
        return error.InvalidJson;
    };
    defer parsed.deinit();

    const root = parsed.value;
    if (root != .object) return error.InvalidSchema;

    var target_schema = root;
    if (root.object.get("type")) |tv| {
        if (tv == .string) {
            if (std.mem.eql(u8, tv.string, "json_object")) {
                var res = try compileJsonObjectToWarpPda(allocator, pre);
                res.schema_sha256 = sha;
                return res;
            }
            if (std.mem.eql(u8, tv.string, "json_schema")) {
                if (root.object.get("json_schema")) |js_wrap| {
                    if (js_wrap != .object) return error.InvalidSchema;
                    target_schema = js_wrap.object.get("schema") orelse return error.InvalidSchema;
                } else if (root.object.get("schema")) |direct_s| {
                    target_schema = direct_s;
                } else {
                    return error.InvalidSchema;
                }
            }
        }
    }

    var b = try PdaBuilder.init(allocator, scratch, pre);
    errdefer b.deinitOnError();

    const s_start = try b.newState();
    const s_accept = try b.newState();

    var ctx = SchemaCompilerCtx{
        .allocator = scratch,
        .b = &b,
        .root_schema = target_schema,
    };
    try ctx.compileValue(target_schema, s_start, s_accept, 0, false, false, false, &.{}, &.{});
    return b.finish(s_start, s_accept, sha, t0);
}

// =============================================================================
// 7. Pure-Zig Compiler 3: OpenAI tools + tool_choice -> ATEM / JSON Tool PDA!
// =============================================================================

pub const AtemToolFormat = enum(u8) {
    /// Track 3 exact format: <atem:call name="TOOL">{"arguments":{...}}</atem:call>
    atem_call_json = 0,
    /// Muse-Glimmer chat template XML format:
    /// <atem:function_calls>\n<atem:invoke name="TOOL">\n<atem:parameter name="P">...</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
    atem_function_calls_xml = 1,
    /// Pure JSON tool call: {"name":"TOOL","arguments":{...}}
    openai_json_tool_call = 2,
};

pub const ToolChoiceConstraint = union(enum) {
    /// Model must pick one of the provided tools (branches via tool-name token trie).
    required,
    /// Model must call the specific named tool (every token of tool name is FORCED!).
    named: []const u8,
    /// Model must call one of the tools in this non-empty subset (grammar-only subsetting).
    required_subset: []const []const u8,
    /// Model may emit prose/thinking OR invoke ONLY tools in this subset.
    /// When empty (`len == 0`), ALL `<atem:...>` tool invocations are strictly forbidden!
    auto_subset: []const []const u8,
};

fn sliceContainsStr(list: []const []const u8, needle: []const u8) bool {
    for (list) |s| {
        if (std.mem.eql(u8, s, needle)) return true;
    }
    return false;
}

fn hashSortedSubsetNames(
    allocator: std.mem.Allocator,
    hasher: *std.crypto.hash.sha2.Sha256,
    names: []const []const u8,
) CompileError!void {
    var stack_buf: [64][]const u8 = undefined;
    var heap_buf: ?[][]const u8 = null;
    defer if (heap_buf) |hb| allocator.free(hb);

    const sorted: [][]const u8 = if (names.len <= stack_buf.len)
        stack_buf[0..names.len]
    else blk: {
        const hb = try allocator.alloc([]const u8, names.len);
        heap_buf = hb;
        break :blk hb;
    };
    @memcpy(sorted, names);
    std.mem.sort([]const u8, sorted, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    var prev: ?[]const u8 = null;
    for (sorted) |nm| {
        if (prev) |p| {
            if (std.mem.eql(u8, p, nm)) continue;
        }
        prev = nm;
        var len_le: [4]u8 = undefined;
        std.mem.writeInt(u32, &len_le, @intCast(@min(nm.len, std.math.maxInt(u32))), .little);
        hasher.update(&len_le);
        hasher.update(nm);
        hasher.update("\x00");
    }
}

fn computeAtemToolsCacheKey(
    allocator: std.mem.Allocator,
    tools_json: []const u8,
    tool_choice: ToolChoiceConstraint,
    format: AtemToolFormat,
) CompileError![32]u8 {
    var sha: [32]u8 = undefined;
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("glimmer:atem_tool:v1:");
    hasher.update(&[_]u8{@intFromEnum(format)});
    switch (tool_choice) {
        .required => hasher.update(":required:"),
        .named => |n| {
            hasher.update(":named:");
            hasher.update(n);
            hasher.update(":");
        },
        .required_subset => |sub| {
            hasher.update(":required_subset:");
            try hashSortedSubsetNames(allocator, &hasher, sub);
            hasher.update(":");
        },
        .auto_subset => |sub| {
            hasher.update(":auto_subset:");
            try hashSortedSubsetNames(allocator, &hasher, sub);
            hasher.update(":");
        },
    }
    hasher.update(tools_json);
    hasher.final(&sha);
    return sha;
}

const ParsedTool = struct {
    name: []const u8,
    parameters: std.json.Value,
};

/// Compiles OpenAI `tools` JSON array + `tool_choice` (`required`, `named`, `required_subset`,
/// or `auto_subset`) into a ready-to-upload `CompiledWarpPda` with ForcedSplice boilerplate jumps!
pub fn compileAtemToolSchema(
    allocator: std.mem.Allocator,
    pre: *const VocabPreclassifier,
    tools_json: []const u8,
    tool_choice: ToolChoiceConstraint,
    format: AtemToolFormat,
) CompileError!CompiledWarpPda {
    if (tools_json.len == 0 or tools_json.len > MAX_TOOLS_JSON_BYTES) return error.InvalidSchema;
    if (!validateJsonNestingDepth(tools_json, MAX_JSON_NESTING_DEPTH)) return error.MaxDepthExceeded;
    const t0 = std.time.nanoTimestamp();
    const sha = try computeAtemToolsCacheKey(allocator, tools_json, tool_choice, format);

    var sfb = std.heap.stackFallback(32 * 1024, allocator);
    var scratch_arena = std.heap.ArenaAllocator.init(sfb.get());
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();

    var parsed = std.json.parseFromSlice(std.json.Value, scratch, tools_json, .{}) catch {
        return error.InvalidJson;
    };
    defer parsed.deinit();

    const is_auto_empty = switch (tool_choice) {
        .auto_subset => |sub| sub.len == 0,
        else => false,
    };
    if (parsed.value != .array or (parsed.value.array.items.len == 0 and !is_auto_empty)) {
        return error.EmptyToolsList;
    }

    var all_tools = std.ArrayListUnmanaged(ParsedTool){};
    defer all_tools.deinit(scratch);

    const empty_params = std.json.Value{ .object = std.json.ObjectMap.init(scratch) };
    for (parsed.value.array.items) |item| {
        if (item != .object) continue;
        const fn_obj = if (item.object.get("function")) |fv|
            (if (fv == .object) fv.object else continue)
        else
            item.object;
        const name_v = fn_obj.get("name") orelse continue;
        if (name_v != .string or name_v.string.len == 0) continue;
        const params_v = fn_obj.get("parameters") orelse empty_params;
        try all_tools.append(scratch, .{ .name = name_v.string, .parameters = params_v });
    }

    // Validate subset names exist in declared tools
    switch (tool_choice) {
        .required_subset => |sub| {
            if (sub.len == 0) return error.EmptyToolsList;
            for (sub) |want| {
                var found = false;
                for (all_tools.items) |t| {
                    if (std.mem.eql(u8, t.name, want)) {
                        found = true;
                        break;
                    }
                }
                if (!found) return error.UnknownToolChoice;
            }
        },
        .auto_subset => |sub| {
            for (sub) |want| {
                var found = false;
                for (all_tools.items) |t| {
                    if (std.mem.eql(u8, t.name, want)) {
                        found = true;
                        break;
                    }
                }
                if (!found) return error.UnknownToolChoice;
            }
        },
        else => {},
    }

    var tools = std.ArrayListUnmanaged(ParsedTool){};
    defer tools.deinit(scratch);

    for (all_tools.items) |t| {
        const keep = switch (tool_choice) {
            .required => true,
            .named => |want| std.mem.eql(u8, t.name, want),
            .required_subset => |sub| sliceContainsStr(sub, t.name),
            .auto_subset => |sub| sliceContainsStr(sub, t.name),
        };
        if (keep) try tools.append(scratch, t);
    }

    if (tools.items.len == 0) {
        switch (tool_choice) {
            .named => return error.UnknownToolChoice,
            .required, .required_subset => return error.EmptyToolsList,
            .auto_subset => {},
        }
    }

    var b = try PdaBuilder.init(allocator, scratch, pre);
    errdefer b.deinitOnError();

    const s_start = try b.newState();
    var s_accept = try b.newState();

    switch (tool_choice) {
        .auto_subset => {
            s_accept = try compileAtemAutoSubset(scratch, &b, s_start, s_accept, tools.items, format);
        },
        .required, .named, .required_subset => {
            switch (format) {
                .atem_call_json => try compileAtemCallJsonFormat(scratch, &b, s_start, s_accept, tools.items),
                .atem_function_calls_xml => try compileAtemXmlFormat(scratch, &b, s_start, s_accept, tools.items),
                .openai_json_tool_call => try compileOpenAiJsonToolFormat(scratch, &b, s_start, s_accept, tools.items),
            }
        },
    }

    return b.finish(s_start, s_accept, sha, t0);
}

fn tryPromoteGlimmerCtrlTok(b: *PdaBuilder, tid: i32, expected: []const u8) CompileError!?u8 {
    if (tid >= 0 and @as(usize, @intCast(tid)) < b.pre.vocab_size) {
        if (std.mem.eql(u8, b.pre.decodedSlice(@intCast(tid)), expected)) {
            return try b.singletonClassForTok(tid);
        }
    }
    if (b.pre.findDecoded(expected)) |alt| {
        return try b.singletonClassForTok(alt);
    }
    return null;
}

/// Optional-tool ATEM PDA for `.auto_subset`: allows normal freeform prose & Glimmer
/// multi-segment thinking (`<|start|>assistant to=self<|message|>...<|eom|>`), while
/// constraining ANY `<atem:...>` invocation strictly to `tools` (or forbidding `<atem:...>`
/// completely when `tools.len == 0`, preserving token-0 KV prefix cache for `tool_choice: "none"`!).
fn compileAtemAutoSubset(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_start: u8,
    s_accept_in: u8,
    tools: []const ParsedTool,
    format: AtemToolFormat,
) CompileError!u8 {
    const c_eos = try tryPromoteGlimmerCtrlTok(b, 200_001, "<|end_of_text|>");
    const c_eot = try tryPromoteGlimmerCtrlTok(b, 200_008, "<|eot|>");
    const c_eom = try tryPromoteGlimmerCtrlTok(b, 200_007, "<|eom|>");
    const c_ctrl_start = try tryPromoteGlimmerCtrlTok(b, 200_022, "<|start|>");
    const c_ctrl_msg = try tryPromoteGlimmerCtrlTok(b, 200_023, "<|message|>");

    const has_stop_ctrl = (c_eos != null or c_eot != null);
    const s_prose = s_start;
    const s_accept = if (has_stop_ctrl) s_accept_in else s_prose;

    const c_lt = try b.reqCanon(b.pre.canon.lt, "<");
    const c_atem = try b.reqCanon(b.pre.canon.atem, "atem");
    const c_col = try b.reqCanon(b.pre.canon.colon, ":");
    const c_lt_slash = b.pre.canon.lt_slash;

    // Normal freeform prose & multi-segment control flow
    try b.addBulk(s_prose, s_prose, .xml_body);
    if (c_eom) |c| b.setEdge(s_prose, c, s_prose, PDA_OP_NOP, 0);
    if (c_ctrl_start) |c| b.setEdge(s_prose, c, s_prose, PDA_OP_NOP, 0);
    if (c_ctrl_msg) |c| b.setEdge(s_prose, c, s_prose, PDA_OP_NOP, 0);
    if (c_eos) |c| b.setEdge(s_prose, c, s_accept, PDA_OP_NOP, 0);
    if (c_eot) |c| b.setEdge(s_prose, c, s_accept, PDA_OP_NOP, 0);

    const s_after_lt = try b.newState();
    b.setEdge(s_prose, c_lt, s_after_lt, PDA_OP_NOP, 0);
    b.setEdge(s_after_lt, c_lt, s_after_lt, PDA_OP_NOP, 0);
    try b.addBulkExcluding(s_after_lt, s_prose, .xml_body, c_atem);
    if (c_eom) |c| b.setEdge(s_after_lt, c, s_prose, PDA_OP_NOP, 0);
    if (c_ctrl_start) |c| b.setEdge(s_after_lt, c, s_prose, PDA_OP_NOP, 0);
    if (c_ctrl_msg) |c| b.setEdge(s_after_lt, c, s_prose, PDA_OP_NOP, 0);
    if (c_eos) |c| b.setEdge(s_after_lt, c, s_accept, PDA_OP_NOP, 0);
    if (c_eot) |c| b.setEdge(s_after_lt, c, s_accept, PDA_OP_NOP, 0);

    if (c_lt_slash != 0) {
        const s_after_ltslash = try b.newState();
        b.setEdge(s_prose, c_lt_slash, s_after_ltslash, PDA_OP_NOP, 0);
        b.setEdge(s_after_ltslash, c_lt, s_after_lt, PDA_OP_NOP, 0);
        // Forbid stray `</atem:...` tags in prose while permitting normal closing HTML/XML like `</div>`
        try b.addBulkExcluding(s_after_ltslash, s_prose, .xml_body, c_atem);
        if (c_eom) |c| b.setEdge(s_after_ltslash, c, s_prose, PDA_OP_NOP, 0);
        if (c_eos) |c| b.setEdge(s_after_ltslash, c, s_accept, PDA_OP_NOP, 0);
        if (c_eot) |c| b.setEdge(s_after_ltslash, c, s_accept, PDA_OP_NOP, 0);
    }

    // Empty allowed_tools (or tool_choice == "none"): FORBID `<atem:...` completely!
    if (tools.len == 0) {
        const s_after_lt_atem = try b.newState();
        b.setEdge(s_after_lt, c_atem, s_after_lt_atem, PDA_OP_NOP, 0);
        b.setEdge(s_after_lt_atem, c_lt, s_after_lt, PDA_OP_NOP, 0);
        // Strictly forbid `:` right after `<atem`, blocking `<atem:function_calls>`, `<atem:invoke>`, `<atem:call>`!
        try b.addBulkExcluding(s_after_lt_atem, s_prose, .xml_body, c_col);
        if (c_eom) |c| b.setEdge(s_after_lt_atem, c, s_prose, PDA_OP_NOP, 0);
        if (c_eos) |c| b.setEdge(s_after_lt_atem, c, s_accept, PDA_OP_NOP, 0);
        if (c_eot) |c| b.setEdge(s_after_lt_atem, c, s_accept, PDA_OP_NOP, 0);
        return s_accept;
    }

    switch (format) {
        .atem_function_calls_xml => {
            try wireAtemXmlSubgraphAfterLt(allocator, b, s_after_lt, s_prose, tools);
        },
        .atem_call_json => {
            try wireAtemCallJsonSubgraphAfterLt(allocator, b, s_after_lt, s_prose, tools);
        },
        .openai_json_tool_call => {
            // Forbid `<atem:...` while allowing valid prose; JSON tool calls stay constrained via post-parse
            const s_after_lt_atem = try b.newState();
            b.setEdge(s_after_lt, c_atem, s_after_lt_atem, PDA_OP_NOP, 0);
            try b.addBulkExcluding(s_after_lt_atem, s_prose, .xml_body, c_col);
        },
    }
    return s_accept;
}

/// Wires `<atem:function_calls>\n<atem:invoke name="ALLOWED">...</atem:invoke>\n</atem:function_calls>`
/// starting from `s_after_lt` (after `<` was consumed) and returning to `s_return` upon `</atem:function_calls>`.
fn wireAtemXmlSubgraphAfterLt(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_after_lt: u8,
    s_return: u8,
    tools: []const ParsedTool,
) CompileError!void {
    const sym_fc = try b.allocStackSym(0xA1);
    const sym_inv = try b.allocStackSym(0xA2);
    if (b.max_depth_seen < 2) b.max_depth_seen = 2;

    const c_lt = try b.reqCanon(b.pre.canon.lt, "<");
    const c_atem = try b.reqCanon(b.pre.canon.atem, "atem");
    const c_col = try b.reqCanon(b.pre.canon.colon, ":");
    const c_fn = try b.reqCanon(b.pre.canon.function_tok, "function");
    const c_ucalls = try b.reqCanon(b.pre.canon.u_calls, "_calls");
    const c_gt = try b.reqCanon(b.pre.canon.gt, ">");
    const c_nl = try b.reqCanon(b.pre.canon.nl, "\n");
    const c_inv = try b.reqCanon(b.pre.canon.invoke, "invoke");
    const c_sp_name = try b.reqCanon(b.pre.canon.sp_name, " name");
    const c_eq_q = try b.reqCanon(b.pre.canon.eq_q, "=\"");
    const c_q_gt = try b.reqCanon(b.pre.canon.q_gt, "\">");
    const c_param = try b.reqCanon(b.pre.canon.parameter, "parameter");
    const c_lt_slash = try b.reqCanon(b.pre.canon.lt_slash, "</");

    var cur = try b.newState();
    b.setEdge(s_after_lt, c_atem, cur, PDA_OP_PUSH, sym_fc);
    const pre_cls = [_]u8{ c_col, c_fn, c_ucalls, c_gt, c_nl };
    for (pre_cls) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const p_inv0 = try b.newState();
    b.setEdge(cur, c_lt, p_inv0, PDA_OP_PUSH, sym_inv);
    cur = p_inv0;
    const inv_cls = [_]u8{ c_atem, c_col, c_inv, c_sp_name, c_eq_q };
    for (inv_cls) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const s_tool_choice = cur;

    // Closing invoke + optional parallel invoke loop + closing </atem:function_calls> -> s_return
    const s_close_inv = try b.newState();
    cur = s_close_inv;
    const c_inv_seq = [_]u8{ c_lt_slash, c_atem, c_col, c_inv };
    for (c_inv_seq) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const s_after_inv_gt = try b.newState();
    b.setEdge(cur, c_gt, s_after_inv_gt, PDA_OP_POP_MATCH, sym_inv);
    const s_after_inv_nl = try b.newState();
    b.setEdge(s_after_inv_gt, c_nl, s_after_inv_nl, PDA_OP_NOP, 0);
    // Allow parallel allowed invocations inside the same <atem:function_calls> block!
    b.setEdge(s_after_inv_nl, c_lt, p_inv0, PDA_OP_PUSH, sym_inv);

    cur = s_after_inv_nl;
    const c_fc_seq = [_]u8{ c_lt_slash, c_atem, c_col, c_fn, c_ucalls };
    for (c_fc_seq) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    b.setEdge(cur, c_gt, s_return, PDA_OP_POP_MATCH, sym_fc);
    const close_inv_after_ltslash: u8 = @truncate(b.table.trans[s_close_inv][c_lt_slash] & 0xFF);

    // Check total parameter count so large allowed_tools subsets share a compact generic
    // `<atem:parameter name="...">xml_body</atem:parameter>` loop without hitting MAX_STATES (255)!
    var total_props: usize = 0;
    for (tools) |tool| {
        if (tool.parameters == .object) {
            if (tool.parameters.object.get("properties")) |pv| {
                if (pv == .object) total_props += pv.object.count();
            }
        }
    }
    const use_generic_params = (tools.len > 4 or total_props > 8);
    var s_generic_param_loop: u8 = INVALID_STATE;
    if (use_generic_params) {
        s_generic_param_loop = try b.newState();
        b.setEdge(s_generic_param_loop, c_lt_slash, close_inv_after_ltslash, PDA_OP_NOP, 0);
        var gp = s_generic_param_loop;
        const p_seq = [_]u8{ c_lt, c_atem, c_col, c_param, c_sp_name, c_eq_q };
        for (p_seq) |cc| {
            const nxt = try b.newState();
            b.setEdge(gp, cc, nxt, PDA_OP_NOP, 0);
            gp = nxt;
        }
        // Generic parameter name body (anything safe without `">` closing) -> `">` -> xml_body -> `</atem:parameter>\n`
        try b.addBulk(gp, gp, .str_body);
        const s_val = try b.newState();
        b.setEdge(gp, c_q_gt, s_val, PDA_OP_NOP, 0);
        try b.addBulk(s_val, s_val, .xml_body);
        const s_pc0 = try b.newState();
        b.setEdge(s_val, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
        gp = s_pc0;
        const pc_seq = [_]u8{ c_atem, c_col, c_param, c_gt };
        for (pc_seq) |cc| {
            const nxt = try b.newState();
            b.setEdge(gp, cc, nxt, PDA_OP_NOP, 0);
            gp = nxt;
        }
        b.setEdge(gp, c_nl, s_generic_param_loop, PDA_OP_NOP, 0);
    }

    var name_toks = std.ArrayListUnmanaged(i32){};
    defer name_toks.deinit(allocator);
    for (tools) |tool| {
        name_toks.clearRetainingCapacity();
        try b.pre.tokenizeLiteral(tool.name, &name_toks, allocator);
        if (name_toks.items.len == 0) continue;

        cur = s_tool_choice;
        for (name_toks.items) |tid| {
            const cls = try b.singletonClassForTok(tid);
            const existing_ns: u8 = @truncate(b.table.trans[cur][cls] & 0xFF);
            if (existing_ns != INVALID_STATE) {
                cur = existing_ns;
            } else {
                const nxt = try b.newState();
                b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                cur = nxt;
            }
        }
        const s_after_hdr = try b.newState();
        b.setEdge(cur, c_q_gt, s_after_hdr, PDA_OP_NOP, 0);

        if (use_generic_params) {
            b.setEdge(s_after_hdr, c_nl, s_generic_param_loop, PDA_OP_NOP, 0);
            continue;
        }

        const s_hdr_nl = try b.newState();
        b.setEdge(s_after_hdr, c_nl, s_hdr_nl, PDA_OP_NOP, 0);
        cur = s_hdr_nl;

        if (tool.parameters == .object) {
            if (tool.parameters.object.get("properties")) |pv| {
                if (pv == .object and pv.object.count() > 0) {
                    const XmlProp = struct {
                        name: []const u8,
                        schema: std.json.Value,
                        required: bool,
                    };
                    var ordered = std.ArrayListUnmanaged(XmlProp){};
                    defer ordered.deinit(allocator);

                    if (tool.parameters.object.get("required")) |rv| {
                        if (rv == .array) {
                            for (rv.array.items) |item| {
                                if (item != .string) continue;
                                if (pv.object.get(item.string)) |ps| {
                                    try ordered.append(allocator, .{ .name = item.string, .schema = ps, .required = true });
                                }
                            }
                        }
                    }
                    var pit = pv.object.iterator();
                    while (pit.next()) |kv| {
                        var already = false;
                        for (ordered.items) |ex| {
                            if (std.mem.eql(u8, ex.name, kv.key_ptr.*)) {
                                already = true;
                                break;
                            }
                        }
                        if (!already) {
                            try ordered.append(allocator, .{ .name = kv.key_ptr.*, .schema = kv.value_ptr.*, .required = false });
                        }
                    }

                    var schema_ctx = SchemaCompilerCtx{
                        .allocator = allocator,
                        .b = b,
                        .root_schema = tool.parameters,
                    };

                    for (ordered.items) |xp| {
                        if (!xp.required) {
                            b.setEdge(cur, c_lt_slash, close_inv_after_ltslash, PDA_OP_NOP, 0);
                        }
                        const p_seq = [_]u8{ c_lt, c_atem, c_col, c_param, c_sp_name, c_eq_q };
                        for (p_seq) |cc| {
                            const nxt = try b.newState();
                            b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
                            cur = nxt;
                        }
                        cur = try b.emitLiteralChainToNew(cur, xp.name);
                        const s_val = try b.newState();
                        b.setEdge(cur, c_q_gt, s_val, PDA_OP_NOP, 0);

                        const s_pc0 = try b.newState();
                        const close_delim = [_]SchemaCompilerCtx.DelimAction{
                            .{ .cls = c_lt_slash, .next_state = s_pc0 },
                        };

                        const ptype_opt = schema_ctx.parseSchemaType(xp.schema, 0) catch null;
                        if (ptype_opt) |pt| {
                            switch (pt.primary) {
                                .boolean => {
                                    const c_true = try b.reqCanon(b.pre.canon.kw_true, "true");
                                    const c_false = try b.reqCanon(b.pre.canon.kw_false, "false");
                                    const s_after_b = try b.newState();
                                    b.setEdge(s_val, c_true, s_after_b, PDA_OP_NOP, 0);
                                    b.setEdge(s_val, c_false, s_after_b, PDA_OP_NOP, 0);
                                    if (pt.nullable) {
                                        const c_null = try b.reqCanon(b.pre.canon.kw_null, "null");
                                        b.setEdge(s_val, c_null, s_after_b, PDA_OP_NOP, 0);
                                    }
                                    b.setEdge(s_after_b, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                .integer => {
                                    const c_zero = try b.reqCanon(b.pre.canon.zero, "0");
                                    const c_minus = try b.reqCanon(b.pre.canon.minus, "-");
                                    const s_neg = try b.newState();
                                    const s_after_zero = try b.newState();
                                    const s_digits = try b.newState();
                                    b.setEdge(s_val, c_minus, s_neg, PDA_OP_NOP, 0);
                                    b.setEdge(s_val, c_zero, s_after_zero, PDA_OP_NOP, 0);
                                    if (pt.nullable) {
                                        const c_null = try b.reqCanon(b.pre.canon.kw_null, "null");
                                        b.setEdge(s_val, c_null, s_after_zero, PDA_OP_NOP, 0);
                                    }
                                    try b.addBulk(s_val, s_digits, .int_nz);
                                    try b.addBulk(s_val, s_digits, .neg_int);
                                    b.setEdge(s_neg, c_zero, s_after_zero, PDA_OP_NOP, 0);
                                    try b.addBulk(s_neg, s_digits, .int_nz);
                                    try b.addBulk(s_digits, s_digits, .int_cont);
                                    b.setEdge(s_after_zero, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                    b.setEdge(s_digits, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                .number => {
                                    const s_after_num = try b.newState();
                                    try schema_ctx.compileValue(xp.schema, s_val, s_after_num, 2, false, false, false, &.{}, &close_delim);
                                    b.setEdge(s_after_num, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                else => {
                                    try b.addBulk(s_val, s_val, .xml_body);
                                    b.setEdge(s_val, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                            }
                        } else {
                            try b.addBulk(s_val, s_val, .xml_body);
                            b.setEdge(s_val, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                        }

                        cur = s_pc0;
                        const pc_seq = [_]u8{ c_atem, c_col, c_param, c_gt, c_nl };
                        for (pc_seq) |cc| {
                            const nxt = try b.newState();
                            b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
                            cur = nxt;
                        }
                    }
                }
            }
        }
        b.setEdge(cur, c_lt_slash, close_inv_after_ltslash, PDA_OP_NOP, 0);
    }
}

fn wireAtemCallJsonSubgraphAfterLt(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_after_lt: u8,
    s_return: u8,
    tools: []const ParsedTool,
) CompileError!void {
    const sym_atem = try b.allocStackSym(0xA1);
    const sym_outer = try b.allocStackSym(0xB2);
    const sym_args = try b.allocStackSym(0xB3);
    if (b.max_depth_seen < 3) b.max_depth_seen = 3;

    const c_atem = try b.reqCanon(b.pre.canon.atem, "atem");
    const c_col = try b.reqCanon(b.pre.canon.colon, ":");
    const c_call = try b.reqCanon(b.pre.canon.call, "call");
    const c_sp_name = try b.reqCanon(b.pre.canon.sp_name, " name");
    const c_eq_q = try b.reqCanon(b.pre.canon.eq_q, "=\"");
    const c_q_gt = try b.reqCanon(b.pre.canon.q_gt, "\">");
    const c_lb_q = try b.reqCanon(b.pre.canon.lb_q, "{\"");
    const c_q_c_lb_q = try b.reqCanon(b.pre.canon.q_c_lb_q, "\":{\"");
    const c_q_col = try b.reqCanon(b.pre.canon.q_colon, "\":");
    const c_rb = try b.reqCanon(b.pre.canon.rbrace, "}");
    const c_lt_slash = try b.reqCanon(b.pre.canon.lt_slash, "</");
    const c_gt = try b.reqCanon(b.pre.canon.gt, ">");

    const t_args = b.pre.findDecoded("arguments") orelse return error.MissingRequiredVocabToken;
    const c_arguments = try b.singletonClassForTok(t_args);

    const s_p2 = try b.newState();
    const s_p3 = try b.newState();
    const s_p4 = try b.newState();
    const s_p5 = try b.newState();
    const s_tool_choice = try b.newState();

    b.setEdge(s_after_lt, c_atem, s_p2, PDA_OP_PUSH, sym_atem);
    b.setEdge(s_p2, c_col, s_p3, PDA_OP_NOP, 0);
    b.setEdge(s_p3, c_call, s_p4, PDA_OP_NOP, 0);
    b.setEdge(s_p4, c_sp_name, s_p5, PDA_OP_NOP, 0);
    b.setEdge(s_p5, c_eq_q, s_tool_choice, PDA_OP_NOP, 0);

    const s_close_outer = try b.newState();
    const s_ca0 = try b.newState();
    const s_ca1 = try b.newState();
    const s_ca2 = try b.newState();
    const s_ca3 = try b.newState();
    const s_ca4 = try b.newState();

    b.setEdge(s_close_outer, c_rb, s_ca0, PDA_OP_POP_MATCH, sym_outer);
    b.setEdge(s_ca0, c_lt_slash, s_ca1, PDA_OP_NOP, 0);
    b.setEdge(s_ca1, c_atem, s_ca2, PDA_OP_NOP, 0);
    b.setEdge(s_ca2, c_col, s_ca3, PDA_OP_NOP, 0);
    b.setEdge(s_ca3, c_call, s_ca4, PDA_OP_NOP, 0);
    b.setEdge(s_ca4, c_gt, s_return, PDA_OP_POP_MATCH, sym_atem);

    var name_toks = std.ArrayListUnmanaged(i32){};
    defer name_toks.deinit(allocator);

    for (tools) |tool| {
        name_toks.clearRetainingCapacity();
        try b.pre.tokenizeLiteral(tool.name, &name_toks, allocator);
        if (name_toks.items.len == 0) continue;

        var cur = s_tool_choice;
        for (name_toks.items) |tid| {
            const cls = try b.singletonClassForTok(tid);
            const existing_ns: u8 = @truncate(b.table.trans[cur][cls] & 0xFF);
            if (existing_ns != INVALID_STATE) {
                cur = existing_ns;
            } else {
                const nxt = try b.newState();
                b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                cur = nxt;
            }
        }

        const s_e2 = try b.newState();
        const s_e3 = try b.newState();
        const s_e4 = try b.newState();
        const s_args_entry = try b.newState();

        b.setEdge(cur, c_q_gt, s_e2, PDA_OP_NOP, 0);
        b.setEdge(s_e2, c_lb_q, s_e3, PDA_OP_PUSH, sym_outer);
        b.setEdge(s_e3, c_arguments, s_e4, PDA_OP_NOP, 0);

        const has_req_props = SchemaCompilerCtx.hasRequiredProperty(tool.parameters);
        var ctx = SchemaCompilerCtx{
            .allocator = allocator,
            .b = b,
            .root_schema = tool.parameters,
        };
        if (has_req_props) {
            b.setEdge(s_e4, c_q_c_lb_q, s_args_entry, PDA_OP_PUSH, sym_args);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 3, true);
        } else {
            b.setEdge(s_e4, c_q_col, s_args_entry, PDA_OP_NOP, 0);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 2, false);
        }
    }
}

fn compileAtemCallJsonFormat(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_start: u8,
    s_accept: u8,
    tools: []const ParsedTool,
) CompileError!void {
    const sym_atem = try b.allocStackSym(0xA1);
    const sym_outer = try b.allocStackSym(0xB2);
    const sym_args = try b.allocStackSym(0xB3);
    if (b.max_depth_seen < 3) b.max_depth_seen = 3;

    const c_lt = try b.reqCanon(b.pre.canon.lt, "<");
    const c_atem = try b.reqCanon(b.pre.canon.atem, "atem");
    const c_col = try b.reqCanon(b.pre.canon.colon, ":");
    const c_call = try b.reqCanon(b.pre.canon.call, "call");
    const c_sp_name = try b.reqCanon(b.pre.canon.sp_name, " name");
    const c_eq_q = try b.reqCanon(b.pre.canon.eq_q, "=\"");
    const c_q_gt = try b.reqCanon(b.pre.canon.q_gt, "\">");
    const c_lb_q = try b.reqCanon(b.pre.canon.lb_q, "{\"");
    const c_q_c_lb_q = try b.reqCanon(b.pre.canon.q_c_lb_q, "\":{\"");
    const c_q_col = try b.reqCanon(b.pre.canon.q_colon, "\":");
    const c_rb = try b.reqCanon(b.pre.canon.rbrace, "}");
    const c_lt_slash = try b.reqCanon(b.pre.canon.lt_slash, "</");
    const c_gt = try b.reqCanon(b.pre.canon.gt, ">");

    const t_args = b.pre.findDecoded("arguments") orelse return error.MissingRequiredVocabToken;
    const c_arguments = try b.singletonClassForTok(t_args);

    // Forced prefix: < atem : call Ġname =" (6 forced tokens, PUSH SYM_ATEM)
    const s_p1 = try b.newState();
    const s_p2 = try b.newState();
    const s_p3 = try b.newState();
    const s_p4 = try b.newState();
    const s_p5 = try b.newState();
    const s_tool_choice = try b.newState();

    b.setEdge(s_start, c_lt, s_p1, PDA_OP_PUSH, sym_atem);
    b.setEdge(s_p1, c_atem, s_p2, PDA_OP_NOP, 0);
    b.setEdge(s_p2, c_col, s_p3, PDA_OP_NOP, 0);
    b.setEdge(s_p3, c_call, s_p4, PDA_OP_NOP, 0);
    b.setEdge(s_p4, c_sp_name, s_p5, PDA_OP_NOP, 0);
    b.setEdge(s_p5, c_eq_q, s_tool_choice, PDA_OP_NOP, 0);

    // Shared closing suffix: } (POP OUTER) -> </ atem : call > (POP ATEM) -> ACCEPT
    const s_close_outer = try b.newState();
    const s_ca0 = try b.newState();
    const s_ca1 = try b.newState();
    const s_ca2 = try b.newState();
    const s_ca3 = try b.newState();
    const s_ca4 = try b.newState();

    b.setEdge(s_close_outer, c_rb, s_ca0, PDA_OP_POP_MATCH, sym_outer);
    b.setEdge(s_ca0, c_lt_slash, s_ca1, PDA_OP_NOP, 0);
    b.setEdge(s_ca1, c_atem, s_ca2, PDA_OP_NOP, 0);
    b.setEdge(s_ca2, c_col, s_ca3, PDA_OP_NOP, 0);
    b.setEdge(s_ca3, c_call, s_ca4, PDA_OP_NOP, 0);
    b.setEdge(s_ca4, c_gt, s_accept, PDA_OP_POP_MATCH, sym_atem);

    var name_toks = std.ArrayListUnmanaged(i32){};
    defer name_toks.deinit(allocator);

    for (tools) |tool| {
        name_toks.clearRetainingCapacity();
        try b.pre.tokenizeLiteral(tool.name, &name_toks, allocator);
        if (name_toks.items.len == 0) continue;

        var cur = s_tool_choice;
        for (name_toks.items) |tid| {
            const cls = try b.singletonClassForTok(tid);
            const existing_ns: u8 = @truncate(b.table.trans[cur][cls] & 0xFF);
            if (existing_ns != INVALID_STATE) {
                cur = existing_ns;
            } else {
                const nxt = try b.newState();
                b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                cur = nxt;
            }
        }

        const s_e2 = try b.newState();
        const s_e3 = try b.newState();
        const s_e4 = try b.newState();
        const s_args_entry = try b.newState();

        b.setEdge(cur, c_q_gt, s_e2, PDA_OP_NOP, 0);
        b.setEdge(s_e2, c_lb_q, s_e3, PDA_OP_PUSH, sym_outer);
        b.setEdge(s_e3, c_arguments, s_e4, PDA_OP_NOP, 0);

        const has_req_props = SchemaCompilerCtx.hasRequiredProperty(tool.parameters);

        var ctx = SchemaCompilerCtx{
            .allocator = allocator,
            .b = b,
            .root_schema = tool.parameters,
        };
        if (has_req_props) {
            b.setEdge(s_e4, c_q_c_lb_q, s_args_entry, PDA_OP_PUSH, sym_args);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 3, true);
        } else {
            b.setEdge(s_e4, c_q_col, s_args_entry, PDA_OP_NOP, 0);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 2, false);
        }
    }
}

fn compileAtemXmlFormat(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_start: u8,
    s_accept: u8,
    tools: []const ParsedTool,
) CompileError!void {
    const sym_fc = try b.allocStackSym(0xA1);
    const sym_inv = try b.allocStackSym(0xA2);
    if (b.max_depth_seen < 2) b.max_depth_seen = 2;

    const c_lt = try b.reqCanon(b.pre.canon.lt, "<");
    const c_atem = try b.reqCanon(b.pre.canon.atem, "atem");
    const c_col = try b.reqCanon(b.pre.canon.colon, ":");
    const c_fn = try b.reqCanon(b.pre.canon.function_tok, "function");
    const c_ucalls = try b.reqCanon(b.pre.canon.u_calls, "_calls");
    const c_gt = try b.reqCanon(b.pre.canon.gt, ">");
    const c_nl = try b.reqCanon(b.pre.canon.nl, "\n");
    const c_inv = try b.reqCanon(b.pre.canon.invoke, "invoke");
    const c_sp_name = try b.reqCanon(b.pre.canon.sp_name, " name");
    const c_eq_q = try b.reqCanon(b.pre.canon.eq_q, "=\"");
    const c_q_gt = try b.reqCanon(b.pre.canon.q_gt, "\">");
    const c_param = try b.reqCanon(b.pre.canon.parameter, "parameter");
    const c_lt_slash = try b.reqCanon(b.pre.canon.lt_slash, "</");

    var cur = s_start;
    const p1 = try b.newState();
    b.setEdge(cur, c_lt, p1, PDA_OP_PUSH, sym_fc);
    cur = p1;
    const pre_cls = [_]u8{ c_atem, c_col, c_fn, c_ucalls, c_gt, c_nl };
    for (pre_cls) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const p_inv0 = try b.newState();
    b.setEdge(cur, c_lt, p_inv0, PDA_OP_PUSH, sym_inv);
    cur = p_inv0;
    const inv_cls = [_]u8{ c_atem, c_col, c_inv, c_sp_name, c_eq_q };
    for (inv_cls) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const s_tool_choice = cur;

    const s_close_inv = try b.newState();
    cur = s_close_inv;
    const c_inv_seq = [_]u8{ c_lt_slash, c_atem, c_col, c_inv };
    for (c_inv_seq) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    const s_after_inv_gt = try b.newState();
    b.setEdge(cur, c_gt, s_after_inv_gt, PDA_OP_POP_MATCH, sym_inv);
    cur = s_after_inv_gt;
    const c_fc_seq = [_]u8{ c_nl, c_lt_slash, c_atem, c_col, c_fn, c_ucalls };
    for (c_fc_seq) |cc| {
        const nxt = try b.newState();
        b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
        cur = nxt;
    }
    b.setEdge(cur, c_gt, s_accept, PDA_OP_POP_MATCH, sym_fc);

    const close_inv_after_ltslash: u8 = @truncate(b.table.trans[s_close_inv][c_lt_slash] & 0xFF);

    var name_toks = std.ArrayListUnmanaged(i32){};
    defer name_toks.deinit(allocator);
    for (tools) |tool| {
        name_toks.clearRetainingCapacity();
        try b.pre.tokenizeLiteral(tool.name, &name_toks, allocator);
        if (name_toks.items.len == 0) continue;

        cur = s_tool_choice;
        for (name_toks.items) |tid| {
            const cls = try b.singletonClassForTok(tid);
            const existing_ns: u8 = @truncate(b.table.trans[cur][cls] & 0xFF);
            if (existing_ns != INVALID_STATE) {
                cur = existing_ns;
            } else {
                const nxt = try b.newState();
                b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                cur = nxt;
            }
        }
        const s_after_hdr = try b.newState();
        const s_hdr_nl = try b.newState();
        b.setEdge(cur, c_q_gt, s_after_hdr, PDA_OP_NOP, 0);
        b.setEdge(s_after_hdr, c_nl, s_hdr_nl, PDA_OP_NOP, 0);
        cur = s_hdr_nl;

        if (tool.parameters == .object) {
            if (tool.parameters.object.get("properties")) |pv| {
                if (pv == .object and pv.object.count() > 0) {
                    const XmlProp = struct {
                        name: []const u8,
                        schema: std.json.Value,
                        required: bool,
                    };
                    var ordered = std.ArrayListUnmanaged(XmlProp){};
                    defer ordered.deinit(allocator);

                    if (tool.parameters.object.get("required")) |rv| {
                        if (rv == .array) {
                            for (rv.array.items) |item| {
                                if (item != .string) continue;
                                if (pv.object.get(item.string)) |ps| {
                                    try ordered.append(allocator, .{ .name = item.string, .schema = ps, .required = true });
                                }
                            }
                        }
                    }
                    var pit = pv.object.iterator();
                    while (pit.next()) |kv| {
                        var already = false;
                        for (ordered.items) |ex| {
                            if (std.mem.eql(u8, ex.name, kv.key_ptr.*)) {
                                already = true;
                                break;
                            }
                        }
                        if (!already) {
                            try ordered.append(allocator, .{ .name = kv.key_ptr.*, .schema = kv.value_ptr.*, .required = false });
                        }
                    }

                    var schema_ctx = SchemaCompilerCtx{
                        .allocator = allocator,
                        .b = b,
                        .root_schema = tool.parameters,
                    };

                    for (ordered.items) |xp| {
                        // Optional parameters may be skipped by jumping directly to </atem:invoke>!
                        if (!xp.required) {
                            b.setEdge(cur, c_lt_slash, close_inv_after_ltslash, PDA_OP_NOP, 0);
                        }
                        const p_seq = [_]u8{ c_lt, c_atem, c_col, c_param, c_sp_name, c_eq_q };
                        for (p_seq) |cc| {
                            const nxt = try b.newState();
                            b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
                            cur = nxt;
                        }
                        cur = try b.emitLiteralChainToNew(cur, xp.name);
                        const s_val = try b.newState();
                        b.setEdge(cur, c_q_gt, s_val, PDA_OP_NOP, 0);

                        const s_pc0 = try b.newState();
                        const close_delim = [_]SchemaCompilerCtx.DelimAction{
                            .{ .cls = c_lt_slash, .next_state = s_pc0 },
                        };

                        // Enforce parameter schema type AND strictly forbid '<' tag injection!
                        const ptype_opt = schema_ctx.parseSchemaType(xp.schema, 0) catch null;
                        if (ptype_opt) |pt| {
                            switch (pt.primary) {
                                .boolean => {
                                    const c_true = try b.reqCanon(b.pre.canon.kw_true, "true");
                                    const c_false = try b.reqCanon(b.pre.canon.kw_false, "false");
                                    const s_after_b = try b.newState();
                                    b.setEdge(s_val, c_true, s_after_b, PDA_OP_NOP, 0);
                                    b.setEdge(s_val, c_false, s_after_b, PDA_OP_NOP, 0);
                                    if (pt.nullable) {
                                        const c_null = try b.reqCanon(b.pre.canon.kw_null, "null");
                                        b.setEdge(s_val, c_null, s_after_b, PDA_OP_NOP, 0);
                                    }
                                    b.setEdge(s_after_b, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                .integer => {
                                    const c_zero = try b.reqCanon(b.pre.canon.zero, "0");
                                    const c_minus = try b.reqCanon(b.pre.canon.minus, "-");
                                    const s_neg = try b.newState();
                                    const s_after_zero = try b.newState();
                                    const s_digits = try b.newState();
                                    b.setEdge(s_val, c_minus, s_neg, PDA_OP_NOP, 0);
                                    b.setEdge(s_val, c_zero, s_after_zero, PDA_OP_NOP, 0);
                                    if (pt.nullable) {
                                        const c_null = try b.reqCanon(b.pre.canon.kw_null, "null");
                                        b.setEdge(s_val, c_null, s_after_zero, PDA_OP_NOP, 0);
                                    }
                                    try b.addBulk(s_val, s_digits, .int_nz);
                                    try b.addBulk(s_val, s_digits, .neg_int);
                                    b.setEdge(s_neg, c_zero, s_after_zero, PDA_OP_NOP, 0);
                                    try b.addBulk(s_neg, s_digits, .int_nz);
                                    try b.addBulk(s_digits, s_digits, .int_cont);
                                    b.setEdge(s_after_zero, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                    b.setEdge(s_digits, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                .number => {
                                    const s_after_num = try b.newState();
                                    try schema_ctx.compileValue(xp.schema, s_val, s_after_num, 2, false, false, false, &.{}, &close_delim);
                                    b.setEdge(s_after_num, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                                else => {
                                    // XML-safe bulk class strictly excludes '<' and '</', preventing </atem:parameter> injection!
                                    try b.addBulk(s_val, s_val, .xml_body);
                                    b.setEdge(s_val, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                                },
                            }
                        } else {
                            try b.addBulk(s_val, s_val, .xml_body);
                            b.setEdge(s_val, c_lt_slash, s_pc0, PDA_OP_NOP, 0);
                        }

                        cur = s_pc0;
                        const pc_seq = [_]u8{ c_atem, c_col, c_param, c_gt, c_nl };
                        for (pc_seq) |cc| {
                            const nxt = try b.newState();
                            b.setEdge(cur, cc, nxt, PDA_OP_NOP, 0);
                            cur = nxt;
                        }
                    }
                }
            }
        }
        b.setEdge(cur, c_lt_slash, close_inv_after_ltslash, PDA_OP_NOP, 0);
    }
}

fn compileOpenAiJsonToolFormat(
    allocator: std.mem.Allocator,
    b: *PdaBuilder,
    s_start: u8,
    s_accept: u8,
    tools: []const ParsedTool,
) CompileError!void {
    const sym_outer = try b.allocStackSym(0xB1);
    const sym_args = try b.allocStackSym(0xB2);
    if (b.max_depth_seen < 2) b.max_depth_seen = 2;

    const c_lb_q = try b.reqCanon(b.pre.canon.lb_q, "{\"");
    const c_q_c_q = try b.reqCanon(b.pre.canon.q_c_q, "\":\"");
    const c_q = try b.reqCanon(b.pre.canon.quote, "\"");
    const c_com_q = try b.reqCanon(b.pre.canon.comma_q, ",\"");
    const c_q_c_lb_q = try b.reqCanon(b.pre.canon.q_c_lb_q, "\":{\"");
    const c_q_col = try b.reqCanon(b.pre.canon.q_colon, "\":");
    const c_rb = try b.reqCanon(b.pre.canon.rbrace, "}");

    const t_name = b.pre.findDecoded("name") orelse return error.MissingRequiredVocabToken;
    const c_name = try b.singletonClassForTok(t_name);
    const t_args = b.pre.findDecoded("arguments") orelse return error.MissingRequiredVocabToken;
    const c_arguments = try b.singletonClassForTok(t_args);

    const s_p1 = try b.newState();
    const s_p2 = try b.newState();
    const s_tool_choice = try b.newState();
    b.setEdge(s_start, c_lb_q, s_p1, PDA_OP_PUSH, sym_outer);
    b.setEdge(s_p1, c_name, s_p2, PDA_OP_NOP, 0);
    b.setEdge(s_p2, c_q_c_q, s_tool_choice, PDA_OP_NOP, 0);

    const s_close_outer = try b.newState();
    b.setEdge(s_close_outer, c_rb, s_accept, PDA_OP_POP_MATCH, sym_outer);

    var name_toks = std.ArrayListUnmanaged(i32){};
    defer name_toks.deinit(allocator);
    for (tools) |tool| {
        const esc_tool_name = try jsonEscapeInner(allocator, tool.name);
        defer allocator.free(esc_tool_name);
        name_toks.clearRetainingCapacity();
        try b.pre.tokenizeLiteral(esc_tool_name, &name_toks, allocator);
        if (name_toks.items.len == 0) continue;

        var cur = s_tool_choice;
        for (name_toks.items) |tid| {
            const cls = try b.singletonClassForTok(tid);
            const existing_ns: u8 = @truncate(b.table.trans[cur][cls] & 0xFF);
            if (existing_ns != INVALID_STATE) {
                cur = existing_ns;
            } else {
                const nxt = try b.newState();
                b.setEdge(cur, cls, nxt, PDA_OP_NOP, 0);
                cur = nxt;
            }
        }
        const s_q_done = try b.newState();
        const s_a0 = try b.newState();
        const s_a1 = try b.newState();
        const s_args_entry = try b.newState();
        b.setEdge(cur, c_q, s_q_done, PDA_OP_NOP, 0);
        b.setEdge(s_q_done, c_com_q, s_a0, PDA_OP_NOP, 0);
        b.setEdge(s_a0, c_arguments, s_a1, PDA_OP_NOP, 0);

        const has_req_props = SchemaCompilerCtx.hasRequiredProperty(tool.parameters);
        var ctx = SchemaCompilerCtx{
            .allocator = allocator,
            .b = b,
            .root_schema = tool.parameters,
        };
        if (has_req_props) {
            b.setEdge(s_a1, c_q_c_lb_q, s_args_entry, PDA_OP_PUSH, sym_args);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 2, true);
        } else {
            b.setEdge(s_a1, c_q_col, s_args_entry, PDA_OP_NOP, 0);
            try ctx.compileObject(tool.parameters, s_args_entry, s_close_outer, 1, false);
        }
    }
}

// =============================================================================
// 8. Thread-Safe Refcounted SHA-256 Bounded Schema Cache (< 1 us Hit, 0 UAF!)
// =============================================================================

/// Refcounted lease returned by `CompiledSchemaCache`. Heap-stable across map rehashes
/// and protected against concurrent LRU eviction until `release()` is called.
pub const CompiledSchemaHandle = struct {
    entry: *CompiledSchemaCache.CacheEntry,
    allocator: std.mem.Allocator,

    pub inline fn ptr(self: CompiledSchemaHandle) *const CompiledWarpPda {
        return &self.entry.compiled;
    }

    pub fn release(self: CompiledSchemaHandle) void {
        if (self.entry.refs.fetchSub(1, .acq_rel) == 1) {
            var c = self.entry.compiled;
            c.deinit();
            self.allocator.destroy(self.entry);
        }
    }
};

pub const CompiledSchemaCache = struct {
    allocator: std.mem.Allocator,
    capacity: usize,
    mutex: std.Thread.Mutex = .{},
    entries: std.AutoHashMapUnmanaged([32]u8, *CacheEntry),
    clock: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,

    pub const CacheEntry = struct {
        compiled: CompiledWarpPda,
        last_used: u64,
        /// Refcount: cache map owns 1 ref while resident; each active CompiledSchemaHandle owns 1 ref.
        refs: std.atomic.Value(u32),
    };

    pub fn init(allocator: std.mem.Allocator, capacity: usize) CompiledSchemaCache {
        return .{
            .allocator = allocator,
            .capacity = @max(capacity, 1),
            .mutex = .{},
            .entries = .{},
        };
    }

    pub fn deinit(self: *CompiledSchemaCache) void {
        self.mutex.lock();
        defer self.mutex.unlock();
        var it = self.entries.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            if (entry.refs.fetchSub(1, .acq_rel) == 1) {
                var c = entry.compiled;
                c.deinit();
                self.allocator.destroy(entry);
            }
        }
        self.entries.deinit(self.allocator);
    }

    pub fn getOrCompileJsonSchema(
        self: *CompiledSchemaCache,
        pre: *const VocabPreclassifier,
        schema_json: []const u8,
    ) CompileError!CompiledSchemaHandle {
        var key: [32]u8 = undefined;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("glimmer:json_schema:v1:");
        hasher.update(schema_json);
        hasher.final(&key);

        {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (self.entries.get(key)) |entry| {
                self.hits += 1;
                self.clock += 1;
                entry.last_used = self.clock;
                _ = entry.refs.fetchAdd(1, .acq_rel);
                return .{ .entry = entry, .allocator = self.allocator };
            }
        }

        // Compile outside the cache lock to avoid blocking concurrent hits!
        var compiled = try compileJsonSchemaToWarpPda(self.allocator, pre, schema_json);
        errdefer compiled.deinit();
        return self.insertLocked(key, compiled);
    }

    pub fn getOrCompileAtemTools(
        self: *CompiledSchemaCache,
        pre: *const VocabPreclassifier,
        tools_json: []const u8,
        tool_choice: ToolChoiceConstraint,
        format: AtemToolFormat,
    ) CompileError!CompiledSchemaHandle {
        const key = try computeAtemToolsCacheKey(self.allocator, tools_json, tool_choice, format);

        {
            self.mutex.lock();
            defer self.mutex.unlock();
            if (self.entries.get(key)) |entry| {
                self.hits += 1;
                self.clock += 1;
                entry.last_used = self.clock;
                _ = entry.refs.fetchAdd(1, .acq_rel);
                return .{ .entry = entry, .allocator = self.allocator };
            }
        }

        var compiled = try compileAtemToolSchema(self.allocator, pre, tools_json, tool_choice, format);
        errdefer compiled.deinit();
        return self.insertLocked(key, compiled);
    }

    fn insertLocked(self: *CompiledSchemaCache, key: [32]u8, compiled: CompiledWarpPda) CompileError!CompiledSchemaHandle {
        self.mutex.lock();
        defer self.mutex.unlock();

        // Re-check in case another thread raced and populated the exact key!
        if (self.entries.get(key)) |existing| {
            var dup = compiled;
            dup.deinit();
            self.hits += 1;
            self.clock += 1;
            existing.last_used = self.clock;
            _ = existing.refs.fetchAdd(1, .acq_rel);
            return .{ .entry = existing, .allocator = self.allocator };
        }

        self.misses += 1;
        if (self.entries.count() >= self.capacity) {
            // Prefer evicting the oldest UNPINNED entry (refs == 1); if all are pinned,
            // detach oldest from map and drop ONLY the map's reference so active holders stay valid!
            var unpinned_key: ?[32]u8 = null;
            var oldest_unpinned: u64 = std.math.maxInt(u64);
            var any_key: ?[32]u8 = null;
            var oldest_any: u64 = std.math.maxInt(u64);

            var it = self.entries.iterator();
            while (it.next()) |kv| {
                const ent = kv.value_ptr.*;
                if (ent.last_used < oldest_any) {
                    oldest_any = ent.last_used;
                    any_key = kv.key_ptr.*;
                }
                if (ent.refs.load(.acquire) == 1 and ent.last_used < oldest_unpinned) {
                    oldest_unpinned = ent.last_used;
                    unpinned_key = kv.key_ptr.*;
                }
            }

            if (unpinned_key orelse any_key) |vk| {
                if (self.entries.fetchRemove(vk)) |removed| {
                    const victim = removed.value;
                    if (victim.refs.fetchSub(1, .acq_rel) == 1) {
                        var c = victim.compiled;
                        c.deinit();
                        self.allocator.destroy(victim);
                    }
                }
            }
        }

        const entry = try self.allocator.create(CacheEntry);
        errdefer self.allocator.destroy(entry);
        self.clock += 1;
        entry.* = .{
            .compiled = compiled,
            .last_used = self.clock,
            // 1 ref for map + 1 ref for returned CompiledSchemaHandle!
            .refs = std.atomic.Value(u32).init(2),
        };
        try self.entries.put(self.allocator, key, entry);
        return .{ .entry = entry, .allocator = self.allocator };
    }
};

// =============================================================================
// 9. Comprehensive CPU Unit Tests (Real 202,048-Token Muse-Glimmer Vocab!)
// =============================================================================

const REAL_TOKENIZER_PATH = "./models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json";

test "1. Exact C-ABI struct sizes, alignments, and field offsets vs Track 3" {
    try std.testing.expectEqual(@as(usize, 144_256), @sizeOf(WarpPdaTable));
    try std.testing.expectEqual(@as(usize, 16), @alignOf(WarpPdaTable));
    try std.testing.expectEqual(@as(usize, 131_072), @offsetOf(WarpPdaTable, "state_fast_mask"));
    try std.testing.expectEqual(@as(usize, 142_080), @offsetOf(WarpPdaTable, "cls_tok_count"));
    try std.testing.expectEqual(@as(usize, 144_128), @offsetOf(WarpPdaTable, "ret_state_lut"));
    try std.testing.expectEqual(@as(usize, 144_197), @offsetOf(WarpPdaTable, "pad"));

    try std.testing.expectEqual(@as(usize, 16), @sizeOf(WarpPdaCursor));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(WarpPdaPruneOut));
    try std.testing.expectEqual(@as(usize, 2_736), @sizeOf(WarpPdaSpliceResult));
    try std.testing.expectEqual(@as(usize, 256), @sizeOf(WarpPdaCommitResult));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(HierMaskNode128B));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(HierMaskEscapeView));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(HierMask202KView));
    try std.testing.expectEqual(@as(usize, 202_048), TOKEN_TRANS_CLS_BYTES);
    try std.testing.expectEqual(@as(usize, 404_096), HIER_TOKEN_CLASS_BYTES);
    try std.testing.expectEqual(@as(usize, 346_304), @sizeOf(WarpPdaWirePayload));
    try std.testing.expectEqual(@as(usize, 16), @alignOf(WarpPdaWirePayload));
    try std.testing.expectEqual(@as(usize, 0), @offsetOf(WarpPdaWirePayload, "table"));
    try std.testing.expectEqual(@as(usize, 144_256), @offsetOf(WarpPdaWirePayload, "token_trans_cls"));
}

test "2. Real 202,048-token Muse-Glimmer pre-classification, json_schema, ATEM ForcedSplice, depth-8 & cache" {
    const alloc = std.testing.allocator;

    // 2A. Boot-time 202,048-token pre-classification on REAL Muse-Glimmer tokenizer.json
    const tok_path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER_JSON") orelse REAL_TOKENIZER_PATH;
    var pre = VocabPreclassifier.initFromTokenizerJson(alloc, tok_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer pre.deinit();

    const boot_ms = @as(f64, @floatFromInt(pre.boot_elapsed_ns)) / 1e6;
    const pre_only_ms = @as(f64, @floatFromInt(pre.preclassify_only_ns)) / 1e6;
    std.debug.print("\n[WarpPDA-Zig] Real 202,048-vocab load+preclassify={d:.2} ms (preclassify_only={d:.2} ms, base_classes={d}, str_body_toks={d}, int_nz_toks={d})\n", .{
        boot_ms,
        pre_only_ms,
        pre.base_num_classes,
        pre.base_cls_tok_count[BaseBulkClass.STR_BODY],
        pre.base_cls_tok_count[BaseBulkClass.INT_NZ_DIGITS],
    });
    try std.testing.expectEqual(@as(usize, 202_048), pre.vocab_size);
    try std.testing.expect(pre.base_cls_tok_count[BaseBulkClass.STR_BODY] > 100_000);
    try std.testing.expect(pre.base_cls_tok_count[BaseBulkClass.INT_NZ_DIGITS] > 500);

    const edit_read_tools =
        \\[
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "edit_file",
        \\      "parameters": {
        \\        "type": "object",
        \\        "required": ["path", "old_string", "new_string", "options"],
        \\        "properties": {
        \\          "path": {"type": "string"},
        \\          "old_string": {"type": "string"},
        \\          "new_string": {"type": "string"},
        \\          "options": {
        \\            "type": "object",
        \\            "required": ["backup", "mode"],
        \\            "properties": {
        \\              "backup": {"type": "boolean"},
        \\              "mode": {"type": "string"}
        \\            }
        \\          }
        \\        }
        \\      }
        \\    }
        \\  },
        \\  {
        \\    "type": "function",
        \\    "function": {
        \\      "name": "read_file",
        \\      "parameters": {
        \\        "type": "object",
        \\        "required": ["path", "line_start", "line_end"],
        \\        "properties": {
        \\          "path": {"type": "string"},
        \\          "line_start": {"type": "integer"},
        \\          "line_end": {"type": "integer"}
        \\        }
        \\      }
        \\    }
        \\  }
        \\]
    ;

    // 2B. Compile real ATEM edit_file + read_file tool schema & verify ForcedSplice >= 25 forced tokens!
    var atem = try compileAtemToolSchema(alloc, &pre, edit_read_tools, .required, .atem_call_json);
    defer atem.deinit();

    // Cross-check incremental stats vs full 202,048-token Track 3 finalize!
    const ref_tbl = try alloc.create(WarpPdaTable);
    defer alloc.destroy(ref_tbl);
    ref_tbl.* = atem.table.*;
    finalizePdaClassStatsFull(atem.token_trans_cls, ref_tbl);
    try std.testing.expectEqualSlices(u32, &ref_tbl.cls_tok_count, &atem.table.cls_tok_count);
    try std.testing.expectEqualSlices(i32, &ref_tbl.cls_unique_tok, &atem.table.cls_unique_tok);
    try std.testing.expectEqualSlices(u32, &ref_tbl.state_fast_valid_cnt, &atem.table.state_fast_valid_cnt);
    try std.testing.expectEqualSlices(i32, &ref_tbl.state_fast_forced_tok, &atem.table.state_fast_forced_tok);
    try std.testing.expectEqualSlices(u8, &ref_tbl.state_flags, &atem.table.state_flags);

    // Feed Track 3's EXACT 14 real Muse-Glimmer DF2 stochastic tokens for edit_file!
    const df2_edit_14 = [_]i32{
        pre.findDecoded("edit").?,
        pre.findDecoded("src").?,
        pre.findDecoded("/main").?,
        pre.findDecoded(".rs").?,
        pre.findDecoded("\"").?,
        pre.findDecoded("float").?,
        pre.findDecoded(" x").?,
        pre.findDecoded("\"").?,
        pre.findDecoded("double").?,
        pre.findDecoded(" x").?,
        pre.findDecoded("\"").?,
        pre.findDecoded("true").?,
        pre.findDecoded("strict").?,
        pre.findDecoded("\"}").?,
    };
    const sp = forcedSpliceCpu(atem.table, atem.token_trans_cls, atem.initCursor(), &df2_edit_14, MAX_SPLICE_M);
    const decoded_atem = try pre.decodeTokens(alloc, sp.tokens[0..@intCast(sp.total_m)]);
    defer alloc.free(decoded_atem);

    const expected_atem =
        "<atem:call name=\"edit_file\">{\"arguments\":{\"path\":\"src/main.rs\"," ++
        "\"old_string\":\"float x\",\"new_string\":\"double x\"," ++
        "\"options\":{\"backup\":true,\"mode\":\"strict\"}}}</atem:call>";

    std.debug.print("[WarpPDA-Zig] ATEM edit_file ForcedSplice: forced={d} + stoch={d} = total={d} (ratio={d:.2}x), compile={d:.3} ms, accept={d}\n", .{
        sp.forced_count,
        sp.stochastic_count,
        sp.total_m,
        @as(f64, @floatFromInt(sp.total_m)) / @as(f64, @floatFromInt(sp.stochastic_count)),
        @as(f64, @floatFromInt(atem.compile_ns)) / 1e6,
        sp.reached_accept,
    });

    try std.testing.expect(sp.forced_count >= 36);
    try std.testing.expectEqual(@as(i32, 14), sp.stochastic_count);
    try std.testing.expectEqual(@as(i32, 50), sp.total_m);
    try std.testing.expectEqual(@as(i32, 0), sp.grammar_rejected_df2);
    try std.testing.expectEqual(@as(i32, 1), sp.reached_accept);
    try std.testing.expectEqual(@as(u64, 0), sp.end_stack);
    try std.testing.expectEqualStrings(expected_atem, decoded_atem);

    const seq_v = verifyTokenSequenceCpu(atem.table, atem.token_trans_cls, sp.tokens[0..@intCast(sp.total_m)]);
    try std.testing.expectEqual(@as(usize, 0), seq_v.illegal_steps);
    try std.testing.expectEqual(@as(usize, 50), seq_v.legal_steps);
    try std.testing.expect(seq_v.forced_steps >= 36);
    try std.testing.expectEqual(@as(i32, 4), seq_v.max_stack_depth);
    try std.testing.expect(seq_v.reached_accept);

    // Mid-stream rejection rollback in spliceCommitCpu!
    var acc_flags = [_]u8{1} ** MAX_SPLICE_M;
    var resamp_toks = [_]i32{0} ** MAX_SPLICE_M;
    var rej_m: usize = 0;
    for (0..@intCast(sp.total_m)) |m| {
        if (sp.is_forced[m] == 0 and m > 15) {
            rej_m = m;
            break;
        }
    }
    acc_flags[rej_m] = 0;
    resamp_toks[rej_m] = pre.findDecoded("double").?;
    const cm = spliceCommitCpu(atem.table, atem.token_trans_cls, &sp, &acc_flags, &resamp_toks);
    try std.testing.expectEqual(@as(i32, @intCast(rej_m + 1)), cm.committed_len);
    try std.testing.expectEqual(resamp_toks[rej_m], cm.committed_tokens[rej_m]);
    try std.testing.expectEqual(@as(i32, 3), pdaStackDepth(cm.next_cursor.stack));

    // HierMask-202K parity across ALL 202,048 tokens on a stochastic string state!
    const path_cur = WarpPdaCursor{ .stack = sp.stacks[14], .state = sp.states[14] };
    const pr = pruneClassesCpu(atem.table, path_cur);
    const dense = try alloc.alloc(u32, DENSE_MASK_WORDS_202K);
    defer alloc.free(dense);
    pruneDense202kCpu(atem.table, atem.token_trans_cls, path_cur, dense);
    const hm_view = atem.hierMaskView();
    var allowed_cnt: u32 = 0;
    for (0..PDA_VOCAB_LEN) |v| {
        const dense_ok = ((dense[v >> 5] >> @as(u5, @intCast(v & 31))) & 1) != 0;
        const hm_ok = hierMaskIsAllowedScalarCpu(&pr.hier_mask, hm_view, @intCast(v));
        try std.testing.expectEqual(dense_ok, hm_ok);
        if (hm_ok) allowed_cnt += 1;
    }
    try std.testing.expectEqual(pr.prune.valid_tok_count, allowed_cnt);
    try std.testing.expect(allowed_cnt > 100_000);

    // Named tool_choice ("edit_file") forces even the tool name ("edit" -> 37 forced!)
    var atem_named = try compileAtemToolSchema(alloc, &pre, edit_read_tools, .{ .named = "edit_file" }, .atem_call_json);
    defer atem_named.deinit();
    const sp_named = forcedSpliceCpu(atem_named.table, atem_named.token_trans_cls, atem_named.initCursor(), df2_edit_14[1..], MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 37), sp_named.forced_count);
    try std.testing.expectEqual(@as(i32, 13), sp_named.stochastic_count);
    try std.testing.expectEqual(@as(i32, 1), sp_named.reached_accept);

    // Verify Muse-Glimmer XML ATEM format (<atem:function_calls>) & JSON tool format
    var atem_xml = try compileAtemToolSchema(alloc, &pre, edit_read_tools, .{ .named = "read_file" }, .atem_function_calls_xml);
    defer atem_xml.deinit();
    try std.testing.expect(atem_xml.table.num_states > 20);

    var json_tool = try compileAtemToolSchema(alloc, &pre, edit_read_tools, .{ .named = "read_file" }, .openai_json_tool_call);
    defer json_tool.deinit();
    try std.testing.expect(json_tool.table.num_states > 15);

    // 2C. Nested OpenAI response_format json_schema (object + string + int + number + bool + null + enum + array + $ref!)
    const complex_schema =
        \\{
        \\  "type": "json_schema",
        \\  "json_schema": {
        \\    "name": "code_review_verdict",
        \\    "strict": true,
        \\    "schema": {
        \\      "$defs": {
        \\        "Metric": {
        \\          "type": "object",
        \\          "required": ["score", "note"],
        \\          "properties": {
        \\            "score": {"type": "number"},
        \\            "note": {"type": ["string", "null"]}
        \\          }
        \\        }
        \\      },
        \\      "type": "object",
        \\      "required": ["verdict", "priority", "approved", "tags", "metric", "extra"],
        \\      "properties": {
        \\        "verdict": {"type": "string", "enum": ["pass", "fail"]},
        \\        "priority": {"type": "integer"},
        \\        "approved": {"type": "boolean"},
        \\        "tags": {"type": "array", "items": {"type": "string"}},
        \\        "metric": {"$ref": "#/$defs/Metric"},
        \\        "extra": {"type": "null"}
        \\      }
        \\    }
        \\  }
        \\}
    ;

    var cache = CompiledSchemaCache.init(alloc, 2);
    defer cache.deinit();

    const t_c0 = std.time.nanoTimestamp();
    const complex_handle = try cache.getOrCompileJsonSchema(&pre, complex_schema);
    defer complex_handle.release();
    const compiled_complex = complex_handle.ptr();
    const t_c1 = std.time.nanoTimestamp();
    const miss_us = @as(f64, @floatFromInt(t_c1 - t_c0)) / 1e3;

    const t_h0 = std.time.nanoTimestamp();
    const hit_handle = try cache.getOrCompileJsonSchema(&pre, complex_schema);
    defer hit_handle.release();
    const hit_ptr = hit_handle.ptr();
    const t_h1 = std.time.nanoTimestamp();
    const hit_ns = t_h1 - t_h0;
    std.debug.print("[WarpPDA-Zig] Complex json_schema compile: miss={d:.1} us ({d:.3} ms), SHA-256 cache hit={d} ns (states={d}, classes={d})\n", .{
        miss_us,
        miss_us / 1000.0,
        hit_ns,
        compiled_complex.table.num_states,
        compiled_complex.table.num_classes,
    });
    try std.testing.expectEqual(compiled_complex, hit_ptr);
    try std.testing.expectEqual(@as(u64, 1), cache.hits);
    try std.testing.expectEqual(@as(u64, 1), cache.misses);

    const complex_stoch = [_]i32{
        pre.findDecoded("pass").?,
        pre.findDecoded("42").?,
        pre.findDecoded(",\"").?,
        pre.findDecoded("true").?,
        pre.findDecoded("\"").?,
        pre.findDecoded("fast").?,
        pre.findDecoded("\"").?,
        pre.findDecoded("]").?,
        pre.findDecoded("9").?,
        pre.findDecoded(".").?,
        pre.findDecoded("5").?,
        pre.findDecoded(",\"").?,
        pre.findDecoded("null").?,
    };
    const sp_complex = forcedSpliceCpu(compiled_complex.table, compiled_complex.token_trans_cls, compiled_complex.initCursor(), &complex_stoch, MAX_SPLICE_M);
    const dec_complex = try pre.decodeTokens(alloc, sp_complex.tokens[0..@intCast(sp_complex.total_m)]);
    defer alloc.free(dec_complex);
    const expected_complex =
        "{\"verdict\":\"pass\",\"priority\":42,\"approved\":true,\"tags\":[\"fast\"],\"metric\":{\"score\":9.5,\"note\":null},\"extra\":null}";
    try std.testing.expectEqualStrings(expected_complex, dec_complex);
    try std.testing.expectEqual(@as(i32, 1), sp_complex.reached_accept);
    try std.testing.expectEqual(@as(i32, 0), sp_complex.grammar_rejected_df2);
    try std.testing.expect(sp_complex.forced_count >= 25);

    // Optional property + empty array + negative number test
    const opt_schema =
        \\{"type":"object","required":["id","vals"],"properties":{
        \\  "id":{"type":"integer"},
        \\  "vals":{"type":"array","items":{"type":"number"}},
        \\  "comment":{"type":"string"}
        \\}}
    ;
    var opt_pda = try compileJsonSchemaToWarpPda(alloc, &pre, opt_schema);
    defer opt_pda.deinit();
    // Skip optional "comment" & emit empty array "[]" with negative id "-7"
    const opt_stoch_skip = [_]i32{
        pre.findDecoded("-").?,
        pre.findDecoded("7").?,
        pre.findDecoded(",\"").?,
        pre.findDecoded("]").?,
        pre.findDecoded("}").?,
    };
    const sp_opt = forcedSpliceCpu(opt_pda.table, opt_pda.token_trans_cls, opt_pda.initCursor(), &opt_stoch_skip, MAX_SPLICE_M);
    const dec_opt = try pre.decodeTokens(alloc, sp_opt.tokens[0..@intCast(sp_opt.total_m)]);
    defer alloc.free(dec_opt);
    try std.testing.expectEqualStrings("{\"id\":-7,\"vals\":[]}", dec_opt);
    try std.testing.expectEqual(@as(i32, 1), sp_opt.reached_accept);

    // Trigger LRU eviction cleanly on capacity=2 cache while complex_handle is STILL PINNED (zero UAF/leaks!)
    const h_jobj = try cache.getOrCompileJsonSchema(&pre, "{\"type\":\"json_object\"}");
    defer h_jobj.release();
    const h_atem = try cache.getOrCompileAtemTools(&pre, edit_read_tools, .{ .named = "edit_file" }, .atem_call_json);
    defer h_atem.release();
    try std.testing.expectEqual(@as(usize, 2), cache.entries.count());
    // Pinned complex_handle MUST remain completely valid even after eviction!
    try std.testing.expect(compiled_complex.table.num_states > 10);

    // 2D. Verify depth-8 nested object schema succeeds (stack depth = 8) AND depth-9 cleanly rejects!
    const depth8_schema =
        \\{"type":"object","required":["a"],"properties":{"a":
        \\{"type":"object","required":["b"],"properties":{"b":
        \\{"type":"object","required":["c"],"properties":{"c":
        \\{"type":"object","required":["d"],"properties":{"d":
        \\{"type":"object","required":["e"],"properties":{"e":
        \\{"type":"object","required":["f"],"properties":{"f":
        \\{"type":"object","required":["g"],"properties":{"g":
        \\{"type":"object","required":["leaf"],"properties":{"leaf":{"type":"string"}}}
        \\}}}}}}}}}}}}}}
    ;
    var d8 = try compileJsonSchemaToWarpPda(alloc, &pre, depth8_schema);
    defer d8.deinit();
    try std.testing.expectEqual(@as(u8, 8), d8.max_compiled_depth);
    const d8_stoch = [_]i32{ pre.findDecoded("ok").?, pre.findDecoded("\"}").? };
    const sp_d8 = forcedSpliceCpu(d8.table, d8.token_trans_cls, d8.initCursor(), &d8_stoch, MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 1), sp_d8.reached_accept);
    try std.testing.expect(sp_d8.forced_count >= 22);
    const d8_v = verifyTokenSequenceCpu(d8.table, d8.token_trans_cls, sp_d8.tokens[0..@intCast(sp_d8.total_m)]);
    try std.testing.expectEqual(@as(i32, 8), d8_v.max_stack_depth);
    try std.testing.expectEqual(@as(usize, 0), d8_v.illegal_steps);

    const depth9_schema =
        \\{"type":"object","required":["x"],"properties":{"x":
        \\{"type":"object","required":["a"],"properties":{"a":
        \\{"type":"object","required":["b"],"properties":{"b":
        \\{"type":"object","required":["c"],"properties":{"c":
        \\{"type":"object","required":["d"],"properties":{"d":
        \\{"type":"object","required":["e"],"properties":{"e":
        \\{"type":"object","required":["f"],"properties":{"f":
        \\{"type":"object","required":["g"],"properties":{"g":
        \\{"type":"object","required":["leaf"],"properties":{"leaf":{"type":"string"}}}
        \\}}}}}}}}}}}}}}}}
    ;
    try std.testing.expectError(error.MaxDepthExceeded, compileJsonSchemaToWarpPda(alloc, &pre, depth9_schema));

    // 2E. Verify response_format: {type: "json_object"} recursive PDA up to depth 8 + bracket mismatch rejection!
    var jobj = try compileJsonSchemaToWarpPda(alloc, &pre, "{\"type\":\"json_object\"}");
    defer jobj.deinit();
    const valid_jobj = [_]i32{
        pre.findDecoded("{\"").?,
        pre.findDecoded("a").?,
        pre.findDecoded("\":[").?,
        pre.findDecoded("1").?,
        pre.findDecoded(",").?,
        pre.findDecoded("{\"").?,
        pre.findDecoded("b").?,
        pre.findDecoded("\":").?,
        pre.findDecoded("true").?,
        pre.findDecoded("}").?,
        pre.findDecoded("]").?,
        pre.findDecoded("}").?,
    };
    const jv = verifyTokenSequenceCpu(jobj.table, jobj.token_trans_cls, &valid_jobj);
    try std.testing.expect(jv.reached_accept);
    try std.testing.expectEqual(@as(usize, 0), jv.illegal_steps);
    try std.testing.expectEqual(@as(i32, 3), jv.max_stack_depth);

    // Mismatched bracket `{ "a": [ 1 } ] }` MUST be rejected!
    const bad_jobj = [_]i32{
        pre.findDecoded("{\"").?,
        pre.findDecoded("a").?,
        pre.findDecoded("\":[").?,
        pre.findDecoded("1").?,
        pre.findDecoded("}").?,
    };
    const jv_bad = verifyTokenSequenceCpu(jobj.table, jobj.token_trans_cls, &bad_jobj);
    try std.testing.expect(!jv_bad.reached_accept);
    try std.testing.expectEqual(@as(usize, 1), jv_bad.illegal_steps);
}

test "3. HierMask-202K dynamic escape classes (>= 1024 and 0xFFFF per-token escape)" {
    const alloc = std.testing.allocator;
    const tc = try alloc.alloc(u16, 128);
    defer alloc.free(tc);
    @memset(tc, 0);
    tc[5] = 7;
    tc[10] = 1024;
    tc[11] = 1025;
    tc[42] = HIER_ESCAPE_TOKEN_CLS;
    tc[43] = HIER_ESCAPE_TOKEN_CLS;

    var nm = HierMaskNode128B{ .class_active = .{0} ** HIER_STATIC_WORDS };
    nm.class_active[0] = (1 << 7);

    var ext_bits = [_]u32{0b01};
    var esc_bits = [_]u32{ 0, 0, 0, 0 };
    esc_bits[42 >> 5] |= (@as(u32, 1) << @as(u5, @intCast(42 & 31)));

    const hm = HierMask202KView{
        .token_class = tc.ptr,
        .vocab_size = 128,
        .escape = .{
            .ext_class_active = &ext_bits,
            .ext_num_classes = 2,
            .escape_token_bits = &esc_bits,
        },
    };
    try std.testing.expect(hierMaskIsAllowedScalarCpu(&nm, hm, 5));
    try std.testing.expect(!hierMaskIsAllowedScalarCpu(&nm, hm, 6));
    try std.testing.expect(hierMaskIsAllowedScalarCpu(&nm, hm, 10));
    try std.testing.expect(!hierMaskIsAllowedScalarCpu(&nm, hm, 11));
    try std.testing.expect(hierMaskIsAllowedScalarCpu(&nm, hm, 42));
    try std.testing.expect(!hierMaskIsAllowedScalarCpu(&nm, hm, 43));
}

test "4. Regression: 256th class, optional-only objects, numeric prefix enums, JSON escaping, unsupported features, ATEM XML injection & DoS guards" {
    const alloc = std.testing.allocator;
    const tok_path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER_JSON") orelse REAL_TOKENIZER_PATH;
    var pre = VocabPreclassifier.initFromTokenizerJson(alloc, tok_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer pre.deinit();

    // 4A. Exact 256 transition classes (num_classes wraps cleanly to 0 == 256 per CUDA ABI; 257th -> ClassOverflow!)
    {
        const need = MAX_TRANS_CLASSES - @as(usize, pre.base_num_classes);
        var tokens_list = std.ArrayListUnmanaged([]const u8){};
        defer tokens_list.deinit(alloc);
        for (0..pre.vocab_size) |uid| {
            if (tokens_list.items.len >= need + 2) break;
            if (pre.is_special[uid]) continue;
            if (pre.base_token_trans_cls[uid] != BaseBulkClass.STR_BODY) continue;
            const dec = pre.decodedSlice(uid);
            if (dec.len < 4 or dec.len > 10) continue;
            var all_alpha = true;
            for (dec) |ch| {
                if (!(ch >= 'a' and ch <= 'z')) {
                    all_alpha = false;
                    break;
                }
            }
            if (!all_alpha) continue;
            // Ensure greedy longest-match tokenizes this word as itself (single token!)
            var check_toks = std.ArrayListUnmanaged(i32){};
            defer check_toks.deinit(alloc);
            pre.tokenizeLiteral(dec, &check_toks, alloc) catch continue;
            if (check_toks.items.len != 1 or check_toks.items[0] != @as(i32, @intCast(uid))) continue;
            try tokens_list.append(alloc, dec);
        }
        try std.testing.expect(tokens_list.items.len >= need + 1);

        // Build schema with exact `need` distinct single-token enum values -> exact 256 classes!
        var sb = std.ArrayListUnmanaged(u8){};
        defer sb.deinit(alloc);
        const w = sb.writer(alloc);
        try w.writeAll("{\"type\":\"string\",\"enum\":[");
        for (tokens_list.items[0..need], 0..) |word, idx| {
            if (idx > 0) try w.writeByte(',');
            try std.json.stringify(word, .{}, w);
        }
        try w.writeAll("]}");
        var pda256 = try compileJsonSchemaToWarpPda(alloc, &pre, sb.items);
        defer pda256.deinit();
        try std.testing.expectEqual(@as(u8, 0), pda256.table.num_classes); // 0 encodes 256!
        try std.testing.expectEqual(@as(u8, 8), pda256.table.num_cls_words);

        // Adding 1 more distinct class (257th) MUST return ClassOverflow!
        sb.clearRetainingCapacity();
        try w.writeAll("{\"type\":\"string\",\"enum\":[");
        for (tokens_list.items[0 .. need + 1], 0..) |word, idx| {
            if (idx > 0) try w.writeByte(',');
            try std.json.stringify(word, .{}, w);
        }
        try w.writeAll("]}");
        try std.testing.expectError(error.ClassOverflow, compileJsonSchemaToWarpPda(alloc, &pre, sb.items));
    }

    // 4B. Optional-only nested objects & optional-only tools MUST accept `{}`!
    {
        const opt_nested =
            \\{"type":"object","required":["cfg"],"properties":{
            \\  "cfg":{"type":"object","properties":{"flag":{"type":"boolean"}}}
            \\}}
        ;
        var pda = try compileJsonSchemaToWarpPda(alloc, &pre, opt_nested);
        defer pda.deinit();
        const stoch = [_]i32{ pre.findDecoded("}").? };
        const sp = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), &stoch, MAX_SPLICE_M);
        const dec = try pre.decodeTokens(alloc, sp.tokens[0..@intCast(sp.total_m)]);
        defer alloc.free(dec);
        try std.testing.expectEqualStrings("{\"cfg\":{}}", dec);
        try std.testing.expectEqual(@as(i32, 1), sp.reached_accept);

        const opt_tool =
            \\[{"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{"verbose":{"type":"boolean"}}}}}]
        ;
        var tpda = try compileAtemToolSchema(alloc, &pre, opt_tool, .{ .named = "ping" }, .openai_json_tool_call);
        defer tpda.deinit();
        const t_stoch = [_]i32{ pre.findDecoded("}").? };
        const tsp = forcedSpliceCpu(tpda.table, tpda.token_trans_cls, tpda.initCursor(), &t_stoch, MAX_SPLICE_M);
        const tdec = try pre.decodeTokens(alloc, tsp.tokens[0..@intCast(tsp.total_m)]);
        defer alloc.free(tdec);
        try std.testing.expectEqualStrings("{\"name\":\"ping\",\"arguments\":{}}", tdec);
        try std.testing.expectEqual(@as(i32, 1), tsp.reached_accept);
    }

    // 4C. Numeric enum prefix collisions ([10, 100] AND [100, 10]) accept BOTH values cleanly!
    {
        const schemas = [_][]const u8{
            \\{"type":"object","required":["v"],"properties":{"v":{"type":"integer","enum":[10,100]}}}
            ,
            \\{"type":"object","required":["v"],"properties":{"v":{"type":"integer","enum":[100,10]}}}
            ,
        };
        for (schemas) |sc| {
            var pda = try compileJsonSchemaToWarpPda(alloc, &pre, sc);
            defer pda.deinit();
            var t10 = std.ArrayListUnmanaged(i32){};
            defer t10.deinit(alloc);
            try pre.tokenizeLiteral("10", &t10, alloc);
            try t10.append(alloc, pre.findDecoded("}").?);
            const sp10 = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), t10.items, MAX_SPLICE_M);
            const d10 = try pre.decodeTokens(alloc, sp10.tokens[0..@intCast(sp10.total_m)]);
            defer alloc.free(d10);
            try std.testing.expectEqualStrings("{\"v\":10}", d10);
            try std.testing.expectEqual(@as(i32, 1), sp10.reached_accept);

            var t100 = std.ArrayListUnmanaged(i32){};
            defer t100.deinit(alloc);
            try pre.tokenizeLiteral("100", &t100, alloc);
            try t100.append(alloc, pre.findDecoded("}").?);
            const sp100 = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), t100.items, MAX_SPLICE_M);
            const d100 = try pre.decodeTokens(alloc, sp100.tokens[0..@intCast(sp100.total_m)]);
            defer alloc.free(d100);
            try std.testing.expectEqualStrings("{\"v\":100}", d100);
            try std.testing.expectEqual(@as(i32, 1), sp100.reached_accept);
        }
    }

    // 4D. JSON escaping of property names and string enums with quotes/newlines produces valid JSON!
    {
        const esc_schema =
            \\{"type":"object","required":["k\"1"],"properties":{"k\"1":{"type":"string","enum":["line1\nline2"]}}}
        ;
        var pda = try compileJsonSchemaToWarpPda(alloc, &pre, esc_schema);
        defer pda.deinit();
        const esc_stoch = [_]i32{ pre.findDecoded("\"}").? };
        const sp = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), &esc_stoch, MAX_SPLICE_M);
        const dec = try pre.decodeTokens(alloc, sp.tokens[0..@intCast(sp.total_m)]);
        defer alloc.free(dec);
        try std.testing.expectEqual(@as(i32, 1), sp.reached_accept);
        var parsed_out = try std.json.parseFromSlice(std.json.Value, alloc, dec, .{});
        defer parsed_out.deinit();
        try std.testing.expectEqualStrings("line1\nline2", parsed_out.value.object.get("k\"1").?.string);
    }

    // 4E. Unsupported schema features MUST return UnsupportedSchemaFeature (never silently narrowed!)
    const unsup_cases = [_][]const u8{
        "{\"type\":[\"string\",\"integer\"]}",
        "{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}",
        "{\"oneOf\":[{\"type\":\"string\"},{\"type\":\"integer\"}]}",
        "{\"allOf\":[{\"type\":\"object\"}]}",
        "{\"type\":\"string\",\"pattern\":\"^[a-z]+$\"}",
        "{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"maxItems\":3}",
        "{\"type\":\"array\",\"items\":{\"type\":\"string\"},\"minItems\":2}",
    };
    for (unsup_cases) |sc| {
        try std.testing.expectError(error.UnsupportedSchemaFeature, compileJsonSchemaToWarpPda(alloc, &pre, sc));
    }

    // 4F. Empty string-typed enum (no string members) MUST return InvalidSchema!
    try std.testing.expectError(error.InvalidSchema, compileJsonSchemaToWarpPda(alloc, &pre, "{\"type\":\"string\",\"enum\":[123]}"));

    // 4G. resolveRef inside anyOf compiles nullable $ref object cleanly!
    {
        const anyof_ref =
            \\{
            \\  "$defs":{"Item":{"type":"object","required":["x"],"properties":{"x":{"type":"integer"}}}},
            \\  "type":"object","required":["m"],
            \\  "properties":{"m":{"anyOf":[{"$ref":"#/$defs/Item"},{"type":"null"}]}}
            \\}
        ;
        var pda = try compileJsonSchemaToWarpPda(alloc, &pre, anyof_ref);
        defer pda.deinit();
        const stoch_null = [_]i32{ pre.findDecoded("null").? };
        const sp_n = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), &stoch_null, MAX_SPLICE_M);
        try std.testing.expectEqual(@as(i32, 1), sp_n.reached_accept);
        const stoch_obj = [_]i32{ pre.findDecoded("{\"").?, pre.findDecoded("5").?, pre.findDecoded("}").? };
        const sp_o = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), &stoch_obj, MAX_SPLICE_M);
        const dec_o = try pre.decodeTokens(alloc, sp_o.tokens[0..@intCast(sp_o.total_m)]);
        defer alloc.free(dec_o);
        try std.testing.expectEqualStrings("{\"m\":{\"x\":5}}", dec_o);
        try std.testing.expectEqual(@as(i32, 1), sp_o.reached_accept);
    }

    // 4H. ATEM XML blocks '<' / '</atem:parameter>' tag injection and enforces required + types!
    {
        const xml_tools =
            \\[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","required":["q","limit"],"properties":{"q":{"type":"string"},"limit":{"type":"integer"},"opt":{"type":"string"}}}}}]
        ;
        var xpda = try compileAtemToolSchema(alloc, &pre, xml_tools, .{ .named = "lookup" }, .atem_function_calls_xml);
        defer xpda.deinit();
        // Injecting '<' inside parameter `q` MUST be rejected by grammar!
        const bad_inject = [_]i32{ pre.findDecoded("<").? };
        const sp_bad = forcedSpliceCpu(xpda.table, xpda.token_trans_cls, xpda.initCursor(), &bad_inject, MAX_SPLICE_M);
        try std.testing.expectEqual(@as(i32, 1), sp_bad.grammar_rejected_df2);
        try std.testing.expectEqual(@as(i32, 0), sp_bad.reached_accept);

        // Valid required params (q="hello", limit=5) skipping optional `opt` MUST accept!
        const good_xml = [_]i32{
            pre.findDecoded("hello").?,
            pre.findDecoded("</").?,
            pre.findDecoded("5").?,
            pre.findDecoded("</").?,
            pre.findDecoded("</").?,
        };
        const sp_ok1 = forcedSpliceCpu(xpda.table, xpda.token_trans_cls, xpda.initCursor(), &good_xml, MAX_SPLICE_M);
        try std.testing.expectEqual(@as(i32, 0), sp_ok1.grammar_rejected_df2);
        const sp_ok2 = if (sp_ok1.reached_accept == 1)
            sp_ok1
        else
            forcedSpliceCpu(
                xpda.table,
                xpda.token_trans_cls,
                .{ .state = sp_ok1.end_state, .stack = sp_ok1.end_stack },
                &.{},
                MAX_SPLICE_M,
            );
        try std.testing.expectEqual(@as(i32, 1), sp_ok2.reached_accept);
    }

    // 4I. Tokenizer helpers overflow/balanced-scan, nesting DoS guard, and spliceCommitCpu bounds!
    {
        var p_ov: usize = 0;
        try std.testing.expect(parseJsonUintFast("999999999999999999999999999999999", &p_ov) == null);

        const added_sample = "{\"id\": 200001, \"content\": \"<|brace}inside|>\"}, {\"id\": 200002}";
        const end_pos = findJsonObjectEnd(added_sample, 0).?;
        try std.testing.expectEqualStrings("{\"id\": 200001, \"content\": \"<|brace}inside|>\"}", added_sample[0 .. end_pos + 1]);

        // Deeply nested JSON DoS rejected with MaxDepthExceeded without stack overflow
        var deep_buf = std.ArrayListUnmanaged(u8){};
        defer deep_buf.deinit(alloc);
        for (0..80) |_| try deep_buf.append(alloc, '[');
        for (0..80) |_| try deep_buf.append(alloc, ']');
        try std.testing.expectError(error.MaxDepthExceeded, compileJsonSchemaToWarpPda(alloc, &pre, deep_buf.items));

        // spliceCommitCpu bounds check with oversized total_m and short slices (zero panic!)
        var jobj = try compileJsonObjectToWarpPda(alloc, &pre);
        defer jobj.deinit();
        var bogus_sr = std.mem.zeroes(WarpPdaSpliceResult);
        bogus_sr.total_m = 999;
        const short_acc = [_]u8{ 1, 0 };
        const short_res = [_]i32{0};
        const cm = spliceCommitCpu(jobj.table, jobj.token_trans_cls, &bogus_sr, &short_acc, &short_res);
        try std.testing.expect(cm.committed_len <= 2);
    }
}

test "5. Regression: Multi-threaded CompiledSchemaCache refcount + mutex stress (0 UAF, 0 leaks)" {
    const alloc = std.testing.allocator;
    const tok_path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER_JSON") orelse REAL_TOKENIZER_PATH;
    var pre = VocabPreclassifier.initFromTokenizerJson(alloc, tok_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer pre.deinit();

    var cache = CompiledSchemaCache.init(alloc, 2);
    defer cache.deinit();

    const schemas = [_][]const u8{
        "{\"type\":\"object\",\"required\":[\"a\"],\"properties\":{\"a\":{\"type\":\"string\"}}}",
        "{\"type\":\"object\",\"required\":[\"b\"],\"properties\":{\"b\":{\"type\":\"integer\"}}}",
        "{\"type\":\"object\",\"required\":[\"c\"],\"properties\":{\"c\":{\"type\":\"boolean\"}}}",
        "{\"type\":\"json_object\"}",
    };

    const WorkerCtx = struct {
        cache: *CompiledSchemaCache,
        pre: *const VocabPreclassifier,
        schemas: []const []const u8,
        tid: usize,
    };
    const workerFn = struct {
        fn run(ctx: WorkerCtx) void {
            var i: usize = 0;
            while (i < 25) : (i += 1) {
                const s = ctx.schemas[(ctx.tid + i) % ctx.schemas.len];
                const h = ctx.cache.getOrCompileJsonSchema(ctx.pre, s) catch unreachable;
                // Dereference table & token_trans_cls while other threads churn/evict/rehash!
                const pda = h.ptr();
                std.debug.assert(pda.table.num_states > 0);
                std.debug.assert(pda.token_trans_cls.len == PDA_VOCAB_LEN);
                h.release();
            }
        }
    }.run;

    var threads: [4]std.Thread = undefined;
    for (0..4) |t| {
        threads[t] = try std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
            .cache = &cache,
            .pre = &pre,
            .schemas = &schemas,
            .tid = t,
        }});
    }
    for (threads) |th| th.join();
    try std.testing.expect(cache.entries.count() <= 2);
    try std.testing.expect(cache.hits > 0);
}

test "6. Live D4 Fix: q_comma (706 \",\") and q_comma_q (3353 \",\") fused string-close transitions on real 202K tokenizer & telemetry_report" {
    const alloc = std.testing.allocator;
    const tok_path = std.posix.getenv("NEUTR_GLIMMER_TOKENIZER_JSON") orelse REAL_TOKENIZER_PATH;
    var pre = VocabPreclassifier.initFromTokenizerJson(alloc, tok_path) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer pre.deinit();

    // 1. Verify exact Muse-Glimmer BPE token IDs and exclusion from STR_BODY!
    const tid_q_comma = pre.findDecoded("\",") orelse return error.TestUnexpectedResult;
    const tid_q_comma_q = pre.findDecoded("\",\"") orelse return error.TestUnexpectedResult;
    const tid_quote = pre.findDecoded("\"") orelse return error.TestUnexpectedResult;
    const tid_comma_q = pre.findDecoded(",\"") orelse return error.TestUnexpectedResult;
    const tid_q_rs = pre.findDecoded("\"]") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(i32, 706), tid_q_comma);
    try std.testing.expectEqual(@as(i32, 3353), tid_q_comma_q);
    try std.testing.expect(pre.canon.q_comma >= BaseBulkClass.FIRST_CANONICAL_SINGLETON);
    try std.testing.expect(pre.canon.q_comma_q >= BaseBulkClass.FIRST_CANONICAL_SINGLETON);
    try std.testing.expectEqual(pre.canon.q_comma, pre.base_token_trans_cls[@intCast(tid_q_comma)]);
    try std.testing.expectEqual(pre.canon.q_comma_q, pre.base_token_trans_cls[@intCast(tid_q_comma_q)]);
    try std.testing.expect(!pre.base_cls_is_str_safe[pre.canon.q_comma]);
    try std.testing.expect(!pre.base_cls_is_str_safe[pre.canon.q_comma_q]);

    // 2. Compile exact `telemetry_report` schema from bench_wave8_world_record.py
    const telemetry_schema =
        \\{
        \\  "type": "object",
        \\  "additionalProperties": false,
        \\  "required": ["node_id", "status", "healthy", "metrics", "tags"],
        \\  "properties": {
        \\    "node_id": {"type": "string"},
        \\    "status": {"type": "string", "enum": ["nominal", "degraded", "critical"]},
        \\    "healthy": {"type": "boolean"},
        \\    "metrics": {
        \\      "type": "object",
        \\      "additionalProperties": false,
        \\      "required": ["sm_count", "active_slots", "kv_used_mib"],
        \\      "properties": {
        \\        "sm_count": {"type": "integer"},
        \\        "active_slots": {"type": "integer"},
        \\        "kv_used_mib": {"type": "integer"}
        \\      }
        \\    },
        \\    "tags": {
        \\      "type": "array",
        \\      "items": {"type": "string"}
        \\    }
        \\  }
        \\}
    ;
    var pda = try compileJsonSchemaToWarpPda(alloc, &pre, telemetry_schema);
    defer pda.deinit();

    // Helper: advance through forced tokens (via spliceForcedAndDraftCpu) then apply a chosen stochastic token
    const Runner = struct {
        pda: *const CompiledWarpPda,
        pre: *const VocabPreclassifier,
        cursor: WarpPdaCursor,
        out_bytes: std.ArrayListUnmanaged(u8) = .{},

        fn deinit(self: *@This(), a: std.mem.Allocator) void {
            self.out_bytes.deinit(a);
        }

        fn pumpForced(self: *@This(), a: std.mem.Allocator) !void {
            while (self.cursor.state != self.pda.table.accept_state) {
                const ev = evalStateValidClassesCpu(self.pda.table, self.cursor.state, self.cursor.stack);
                if (ev.forced_tok_id < 0) break;
                try self.stepTok(a, ev.forced_tok_id);
            }
        }

        fn isAdmitted(self: *const @This(), tid: i32) bool {
            const ev = evalStateValidClassesCpu(self.pda.table, self.cursor.state, self.cursor.stack);
            const cls = self.pda.token_trans_cls[@intCast(tid)];
            return ((ev.valid_cls_mask[cls >> 5] >> @as(u5, @intCast(cls & 31))) & 1) != 0;
        }

        fn stepTok(self: *@This(), a: std.mem.Allocator, tid: i32) !void {
            try std.testing.expect(self.isAdmitted(tid));
            const cls = self.pda.token_trans_cls[@intCast(tid)];
            const entry = self.pda.table.trans[self.cursor.state][cls];
            try std.testing.expect(pdaApplyTransition(entry, &self.cursor.state, &self.cursor.stack, &self.pda.table.ret_state_lut));
            try self.out_bytes.appendSlice(a, self.pre.decodedSlice(@intCast(tid)));
        }

        fn stepLiteral(self: *@This(), a: std.mem.Allocator, lit: []const u8) !void {
            var toks = std.ArrayListUnmanaged(i32){};
            defer toks.deinit(a);
            try self.pre.tokenizeLiteral(lit, &toks, a);
            for (toks.items) |tid| try self.stepTok(a, tid);
        }
    };

    // 3. Test ALL THREE string-closing variants:
    //    mode 0: bare `"` + `,"` (14 + 3814)
    //    mode 1: `",` + `"`      (706 + 14)
    //    mode 2: `","`           (3353)
    for ([_]u8{ 0, 1, 2 }) |mode| {
        var r = Runner{ .pda = &pda, .pre = &pre, .cursor = pda.initCursor() };
        defer r.deinit(alloc);

        // Forced: `{"node_id":"`
        try r.pumpForced(alloc);
        try std.testing.expectEqualStrings("{\"node_id\":\"", r.out_bytes.items);

        // Inside node_id string value: `spark-gb10-backup`
        try r.stepLiteral(alloc, "spark-gb10-backup");
        // Verify BOTH 706 (`",`) AND 3353 (`","`) AND 14 (`"`) are admitted from node_id's str_s!
        try std.testing.expect(r.isAdmitted(tid_quote));
        try std.testing.expect(r.isAdmitted(tid_q_comma));
        try std.testing.expect(r.isAdmitted(tid_q_comma_q));

        switch (mode) {
            0 => try r.stepTok(alloc, tid_quote), // `"` -> forced `,"status":"`
            1 => try r.stepTok(alloc, tid_q_comma), // `",` -> forced `"status":"`
            2 => try r.stepTok(alloc, tid_q_comma_q), // `","` -> forced `status":"` (NO double quote!)
            else => unreachable,
        }
        try r.pumpForced(alloc);
        try std.testing.expectEqualStrings("{\"node_id\":\"spark-gb10-backup\",\"status\":\"", r.out_bytes.items);

        // Inside `status` string enum: `degraded` -> ForcedSplice deterministically injects `","healthy":`!
        try r.stepLiteral(alloc, "degraded");
        try r.pumpForced(alloc);
        try std.testing.expect(std.mem.endsWith(u8, r.out_bytes.items, "\"status\":\"degraded\",\"healthy\":"));

        // `healthy`: false -> forced `,"metrics":{"sm_count":`
        try r.stepLiteral(alloc, "false");
        try r.pumpForced(alloc);
        try r.stepLiteral(alloc, "48");
        try r.stepTok(alloc, tid_comma_q);
        try r.pumpForced(alloc);
        try r.stepLiteral(alloc, "1");
        try r.stepTok(alloc, tid_comma_q);
        try r.pumpForced(alloc);
        try r.stepLiteral(alloc, "512");
        try r.stepTok(alloc, pre.findDecoded("}").?);
        try r.pumpForced(alloc);
        try std.testing.expect(std.mem.endsWith(u8, r.out_bytes.items, "\"tags\":["));

        // Inside `tags` string array: `["thermal-throttle","standby"]`
        try r.stepTok(alloc, tid_quote);
        try r.stepLiteral(alloc, "thermal-throttle");
        // Verify BOTH 706 (`",`) AND 3353 (`","`) AND 2997 (`"]`) AND 14 (`"`) are admitted inside tags!
        try std.testing.expect(r.isAdmitted(tid_quote));
        try std.testing.expect(r.isAdmitted(tid_q_comma));
        try std.testing.expect(r.isAdmitted(tid_q_comma_q));
        try std.testing.expect(r.isAdmitted(tid_q_rs));

        switch (mode) {
            0 => {
                try r.stepTok(alloc, tid_quote);
                try r.stepTok(alloc, tid_comma_q);
            },
            1 => {
                try r.stepTok(alloc, tid_q_comma);
                try r.pumpForced(alloc); // forces `"`
            },
            2 => {
                try r.stepTok(alloc, tid_q_comma_q); // jumps straight to next element str_s!
            },
            else => unreachable,
        }
        try r.stepLiteral(alloc, "standby");
        try r.stepTok(alloc, tid_q_rs);
        try r.pumpForced(alloc); // forces final `}` -> accept_state!
        try std.testing.expectEqual(pda.table.accept_state, r.cursor.state);
        try std.testing.expectEqual(@as(u64, 0), r.cursor.stack);
        try std.testing.expect(pda.isTerminalAccept(r.cursor));
        try std.testing.expect(!pda.advanceCursor(&r.cursor, tid_quote));
        var c2 = pda.initCursor();
        try std.testing.expect(!pda.isTerminalAccept(c2));
        try std.testing.expect(pda.advanceCursor(&c2, pre.findDecoded("{").?));
        try std.testing.expect(!pda.isTerminalAccept(c2));

        // Parse complete output with std.json.parseFromSlice and verify exact fields!
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, r.out_bytes.items, .{});
        defer parsed.deinit();
        const ro = parsed.value.object;
        try std.testing.expectEqualStrings("spark-gb10-backup", ro.get("node_id").?.string);
        try std.testing.expectEqualStrings("degraded", ro.get("status").?.string);
        try std.testing.expectEqual(false, ro.get("healthy").?.bool);
        try std.testing.expectEqual(@as(i64, 48), ro.get("metrics").?.object.get("sm_count").?.integer);
        const tags = ro.get("tags").?.array.items;
        try std.testing.expectEqual(@as(usize, 2), tags.len);
        try std.testing.expectEqualStrings("thermal-throttle", tags[0].string);
        try std.testing.expectEqualStrings("standby", tags[1].string);
    }
}

test "glimmer_grammar_pda: advanceCursor and isTerminalAccept detect terminal accept state" {
    const alloc = std.testing.allocator;
    const wire = try alloc.create(WarpPdaWirePayload);
    defer alloc.destroy(wire);
    @memset(std.mem.asBytes(wire), 0);

    var tbl = &wire.table;
    tbl.num_classes = 2;
    tbl.num_cls_words = 1;
    tbl.start_state = 0;
    tbl.accept_state = 1;
    // Class 1 (token 42) transitions state 0 -> accept_state 1 (SET, no stack op); state 1 has no edges.
    const inv = encodePdaEntry(INVALID_STATE, PDA_OP_NOP, 0);
    const go_acc = encodePdaEntry(1, PDA_OP_NOP, 0);
    for (0..MAX_STATES) |s| {
        for (0..MAX_TRANS_CLASSES) |c| tbl.trans[s][c] = inv;
        tbl.state_fast_forced_tok[s] = -1;
        tbl.state_fast_forced_entry[s] = inv;
    }
    tbl.trans[0][1] = go_acc;
    tbl.cls_tok_count[0] = PDA_VOCAB_LEN - 1;
    tbl.cls_tok_count[1] = 1;
    tbl.cls_unique_tok[1] = 42;
    tbl.state_fast_mask[0][0] = 0b10;
    tbl.state_fast_valid_cnt[0] = 1;
    tbl.state_fast_forced_tok[0] = 42;
    tbl.state_fast_forced_entry[0] = go_acc;
    wire.token_trans_cls[42] = 1;

    var pda = CompiledWarpPda{
        .allocator = alloc,
        .wire_payload = wire,
        .table = tbl,
        .token_trans_cls = &wire.token_trans_cls,
        .owns_separate_trans_cls = false,
        .hier_token_class = &.{},
        .schema_sha256 = .{0} ** 32,
        .compile_ns = 0,
        .promoted_singletons = 0,
        .max_compiled_depth = 0,
    };

    var cursor = pda.initCursor();
    try std.testing.expect(!pda.isTerminalAccept(cursor));
    try std.testing.expect(!pda.advanceCursor(&cursor, 7));
    try std.testing.expect(pda.advanceCursor(&cursor, 42));
    try std.testing.expect(pda.isTerminalAccept(cursor));
    try std.testing.expect(!pda.advanceCursor(&cursor, 42));
}

test "glimmer_grammar_pda: STR_CLOSE_* BPE merges, \\uXXXX + promoted escapes, and multiline ATEM XML (synthetic vocab)" {
    const alloc = std.testing.allocator;

    const pieces = [_][]const u8{
        "{",          "}",            "[",            "]",             ":",
        ",",          "\"",           "0",            "-",             ".",
        "true",       "false",        "null",         "{\"",           "\":\"",
        "\":{\"",     "\":",          ",\"",          "\",",           "\",\"",
        "\"}",        "\":[",         "\"]",          "<",             "</",
        ">",          "=\"",          "\">",          "atem",          "call",
        " name",      "\n",           "function",     "_calls",        "invoke",
        "parameter",  "path",         "summary",      "status",        "ok",
        "engines/",   "vec_dot.",     "cu\"",         "cu\",\"",       "Implements ",
        "caf",        "\\u00e9",      "\\n",          ".\"",           ".\"}",
        "a\\\"",      "a\\\\\"",      "<tag>\"",      "<\\n",          "write_file",
        "code",       "flag",         "line1\n",      "const s = \"",       "x\\y",
        "a<b\"}",     "1",            "const s = \"hi\";", "\n  ",          "done",
    };
    const is_sp = [_]bool{false} ** pieces.len;
    var pre = try VocabPreclassifier.initFromDecodedSlices(alloc, &pieces, &is_sp);
    defer pre.deinit();

    // 1. Verify bulk token classification on compound string-close, escape, and XML-only tokens
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q, pre.base_token_trans_cls[@intCast(pre.findDecoded("cu\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q_COM_Q, pre.base_token_trans_cls[@intCast(pre.findDecoded("cu\",\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q, pre.base_token_trans_cls[@intCast(pre.findDecoded(".\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q_RB, pre.base_token_trans_cls[@intCast(pre.findDecoded(".\"}").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q_WITH_LT, pre.base_token_trans_cls[@intCast(pre.findDecoded("<tag>\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_ESCAPE, pre.base_token_trans_cls[@intCast(pre.findDecoded("\\u00e9").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_ESCAPE, pre.base_token_trans_cls[@intCast(pre.findDecoded("a\\\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q, pre.base_token_trans_cls[@intCast(pre.findDecoded("a\\\\\"").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_BODY_WITH_LT, pre.base_token_trans_cls[@intCast(pre.findDecoded("<\\n").?)]);
    try std.testing.expectEqual(BaseBulkClass.XML_ONLY_BODY, pre.base_token_trans_cls[@intCast(pre.findDecoded("line1\n").?)]);
    try std.testing.expectEqual(BaseBulkClass.STR_CLOSE_Q, pre.base_token_trans_cls[@intCast(pre.findDecoded("const s = \"").?)]);
    try std.testing.expectEqual(BaseBulkClass.XML_ONLY_BODY, pre.base_token_trans_cls[@intCast(pre.findDecoded("const s = \"hi\";").?)]);
    try std.testing.expectEqual(BaseBulkClass.XML_ONLY_BODY, pre.base_token_trans_cls[@intCast(pre.findDecoded("x\\y").?)]);
    // `<`-containing `"}` MUST NOT leak into xml_safe classes!
    try std.testing.expectEqual(BaseBulkClass.INVALID, pre.base_token_trans_cls[@intCast(pre.findDecoded("a<b\"}").?)]);

    // 2. Freeform JSON schema: ForcedSplice on fixed keys preserved AND `cu","`, `\u00e9`, `."}` accepted!
    const schema =
        \\{
        \\  "type": "object",
        \\  "required": ["path", "status", "summary"],
        \\  "properties": {
        \\    "path": {"type": "string"},
        \\    "status": {"type": "string", "enum": ["ok\n"]},
        \\    "summary": {"type": "string"}
        \\  }
        \\}
    ;
    var pda = try compileJsonSchemaToWarpPda(alloc, &pre, schema);
    defer pda.deinit();

    // Note: `status` enum promoted `\\n` into a singleton class — verify `summary` STILL allows `\\n`!
    const stoch = [_]i32{
        pre.findDecoded("engines/").?,
        pre.findDecoded("vec_dot.").?,
        pre.findDecoded("cu\",\"").?, // closes path + opens next fixed key `status` (ForcedSplice injects `status":"ok\n","summary":"`!)
        pre.findDecoded("Implements ").?,
        pre.findDecoded("caf").?,
        pre.findDecoded("\\u00e9").?,
        pre.findDecoded("\\n").?, // promoted escape token MUST remain str_safe!
        pre.findDecoded("a\\\"").?, // escaped quote inside string body
        pre.findDecoded(".\"}").?, // closes summary + closes object in ONE token!
    };
    const sp = forcedSpliceCpu(pda.table, pda.token_trans_cls, pda.initCursor(), &stoch, MAX_SPLICE_M);
    const dec = try pre.decodeTokens(alloc, sp.tokens[0..@intCast(sp.total_m)]);
    defer alloc.free(dec);
    try std.testing.expectEqual(@as(i32, 0), sp.grammar_rejected_df2);
    try std.testing.expectEqual(@as(i32, 1), sp.reached_accept);
    try std.testing.expect(sp.forced_count >= 9); // `{"`, `path`, `":"`, `status`, `":"`, `ok`, `\n`, `","`, `summary`, `":"`
    try std.testing.expectEqualStrings(
        "{\"path\":\"engines/vec_dot.cu\",\"status\":\"ok\\n\",\"summary\":\"Implements caf\\u00e9\\na\\\".\"}",
        dec,
    );
    var parsed_json = try std.json.parseFromSlice(std.json.Value, alloc, dec, .{});
    defer parsed_json.deinit();
    try std.testing.expectEqualStrings("engines/vec_dot.cu", parsed_json.value.object.get("path").?.string);

    // 3. ATEM XML format: accepts multiline code with `\n`, quotes, backslashes, nullable bool, AND still rejects `<`!
    const xml_tools =
        \\[{"type":"function","function":{"name":"write_file","parameters":{"type":"object","required":["code","flag"],"properties":{"code":{"type":"string"},"flag":{"type":["boolean","null"]}}}}}]
    ;
    var xpda = try compileAtemToolSchema(alloc, &pre, xml_tools, .{ .named = "write_file" }, .atem_function_calls_xml);
    defer xpda.deinit();

    const xml_stoch = [_]i32{
        pre.findDecoded("line1\n").?,
        pre.findDecoded("\n  ").?,
        pre.findDecoded("const s = \"").?,
        pre.findDecoded("const s = \"hi\";").?,
        pre.findDecoded("x\\y").?,
        pre.findDecoded(".\"").?,
        pre.findDecoded("</").?,
        pre.findDecoded("null").?,
        pre.findDecoded("</").?,
    };
    const xsp = forcedSpliceCpu(xpda.table, xpda.token_trans_cls, xpda.initCursor(), &xml_stoch, MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 0), xsp.grammar_rejected_df2);
    const xsp2 = if (xsp.reached_accept == 1)
        xsp
    else
        forcedSpliceCpu(xpda.table, xpda.token_trans_cls, .{ .state = xsp.end_state, .stack = xsp.end_stack }, &.{}, MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 1), xsp2.reached_accept);

    // 4. json_object recursive PDA accepts compound string-close BPE merges (`cu","` and `."}`)!
    var jobj = try compileJsonObjectToWarpPda(alloc, &pre);
    defer jobj.deinit();
    const jobj_toks = [_]i32{
        pre.findDecoded("{\"").?,
        pre.findDecoded("path").?,
        pre.findDecoded("\":\"").?,
        pre.findDecoded("engines/").?,
        pre.findDecoded("vec_dot.").?,
        pre.findDecoded("cu\",\"").?,
        pre.findDecoded("summary").?,
        pre.findDecoded("\":\"").?,
        pre.findDecoded("done").?,
        pre.findDecoded(".\"}").?,
    };
    const jv = verifyTokenSequenceCpu(jobj.table, jobj.token_trans_cls, &jobj_toks);
    try std.testing.expectEqual(@as(usize, 0), jv.illegal_steps);
    try std.testing.expect(jv.reached_accept);

    // `<` and `<\n` MUST still be rejected inside ATEM XML parameter body!
    const bad_lt = [_]i32{pre.findDecoded("<").?};
    const xbad1 = forcedSpliceCpu(xpda.table, xpda.token_trans_cls, xpda.initCursor(), &bad_lt, MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 1), xbad1.grammar_rejected_df2);

    const bad_lt_esc = [_]i32{pre.findDecoded("<\\n").?};
    const xbad2 = forcedSpliceCpu(xpda.table, xpda.token_trans_cls, xpda.initCursor(), &bad_lt_esc, MAX_SPLICE_M);
    try std.testing.expectEqual(@as(i32, 1), xbad2.grammar_rejected_df2);
}

test "glimmer_grammar_pda: allowed_tools required_subset & auto_subset (with prose, empty subset & sorted cache key)" {
    const alloc = std.testing.allocator;

    const pieces = [_][]const u8{
        "{",          "}",            "[",            "]",             ":",
        ",",          "\"",           "0",            "-",             ".",
        "true",       "false",        "null",         "{\"",           "\":\"",
        "\":{\"",     "\":",          ",\"",          "\",",           "\",\"",
        "\"}",        "\":[",         "\"]",          "<",             "</",
        ">",          "=\"",          "\">",          "atem",          "call",
        " name",      "\n",           "function",     "_calls",        "invoke",
        "parameter",  "read_file",    "write_file",   "delete_db",     "path",
        "Hello ",     "world",        "div",          "a ",            " b",
        "src/a.zig",  "<|eot|>",
    };
    const is_sp = [_]bool{false} ** pieces.len;
    var pre = try VocabPreclassifier.initFromDecodedSlices(alloc, &pieces, &is_sp);
    defer pre.deinit();

    const tools_json =
        \\[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"write_file","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}}},
        \\ {"type":"function","function":{"name":"delete_db","parameters":{"type":"object","required":["path"],"properties":{"path":{"type":"string"}}}}}]
    ;

    // 1. Fail-closed errors on unknown subset tool or empty required_subset
    const unknown_sub = [_][]const u8{"nope"};
    try std.testing.expectError(error.UnknownToolChoice, compileAtemToolSchema(alloc, &pre, tools_json, .{ .required_subset = &unknown_sub }, .atem_function_calls_xml));
    try std.testing.expectError(error.UnknownToolChoice, compileAtemToolSchema(alloc, &pre, tools_json, .{ .auto_subset = &unknown_sub }, .atem_function_calls_xml));
    try std.testing.expectError(error.EmptyToolsList, compileAtemToolSchema(alloc, &pre, tools_json, .{ .required_subset = &.{} }, .atem_function_calls_xml));

    // 2. required_subset: accepts allowed tool (`read_file`), rejects disallowed tool (`delete_db`)
    const sub_rw = [_][]const u8{ "read_file", "write_file" };
    var pda_req = try compileAtemToolSchema(alloc, &pre, tools_json, .{ .required_subset = &sub_rw }, .atem_function_calls_xml);
    defer pda_req.deinit();

    const read_call_toks = [_]i32{
        pre.findDecoded("<").?,         pre.findDecoded("atem").?,     pre.findDecoded(":").?,
        pre.findDecoded("function").?,  pre.findDecoded("_calls").?,   pre.findDecoded(">").?,
        pre.findDecoded("\n").?,        pre.findDecoded("<").?,        pre.findDecoded("atem").?,
        pre.findDecoded(":").?,         pre.findDecoded("invoke").?,   pre.findDecoded(" name").?,
        pre.findDecoded("=\"").?,       pre.findDecoded("read_file").?, pre.findDecoded("\">").?,
        pre.findDecoded("\n").?,        pre.findDecoded("<").?,        pre.findDecoded("atem").?,
        pre.findDecoded(":").?,         pre.findDecoded("parameter").?, pre.findDecoded(" name").?,
        pre.findDecoded("=\"").?,       pre.findDecoded("path").?,     pre.findDecoded("\">").?,
        pre.findDecoded("src/a.zig").?, pre.findDecoded("</").?,       pre.findDecoded("atem").?,
        pre.findDecoded(":").?,         pre.findDecoded("parameter").?, pre.findDecoded(">").?,
        pre.findDecoded("\n").?,        pre.findDecoded("</").?,       pre.findDecoded("atem").?,
        pre.findDecoded(":").?,         pre.findDecoded("invoke").?,   pre.findDecoded(">").?,
        pre.findDecoded("\n").?,        pre.findDecoded("</").?,       pre.findDecoded("atem").?,
        pre.findDecoded(":").?,         pre.findDecoded("function").?, pre.findDecoded("_calls").?,
        pre.findDecoded(">").?,
    };
    const vr_ok = verifyTokenSequenceCpu(pda_req.table, pda_req.token_trans_cls, &read_call_toks);
    try std.testing.expectEqual(@as(usize, 0), vr_ok.illegal_steps);
    try std.testing.expect(vr_ok.reached_accept);

    var bad_call_toks = read_call_toks;
    bad_call_toks[13] = pre.findDecoded("delete_db").?;
    const vr_bad = verifyTokenSequenceCpu(pda_req.table, pda_req.token_trans_cls, &bad_call_toks);
    try std.testing.expect(vr_bad.illegal_steps > 0);

    // 3. auto_subset (non-empty): allows prose + math `<` + HTML `</div>` + allowed tool call; rejects disallowed tool call!
    var pda_auto = try compileAtemToolSchema(alloc, &pre, tools_json, .{ .auto_subset = &sub_rw }, .atem_function_calls_xml);
    defer pda_auto.deinit();

    const prose_toks = [_]i32{
        pre.findDecoded("Hello ").?, pre.findDecoded("world").?, pre.findDecoded("a ").?,
        pre.findDecoded("<").?,      pre.findDecoded(" b").?,    pre.findDecoded("</").?,
        pre.findDecoded("div").?,    pre.findDecoded(">").?,     pre.findDecoded("<|eot|>").?,
    };
    const va_prose = verifyTokenSequenceCpu(pda_auto.table, pda_auto.token_trans_cls, &prose_toks);
    try std.testing.expectEqual(@as(usize, 0), va_prose.illegal_steps);
    try std.testing.expect(va_prose.reached_accept);

    // Prose followed by allowed tool call + <|eot|>
    var prose_plus_ok = std.ArrayList(i32).init(alloc);
    defer prose_plus_ok.deinit();
    try prose_plus_ok.appendSlice(&.{ pre.findDecoded("Hello ").?, pre.findDecoded("world").? });
    try prose_plus_ok.appendSlice(&read_call_toks);
    try prose_plus_ok.append(pre.findDecoded("<|eot|>").?);
    const va_call_ok = verifyTokenSequenceCpu(pda_auto.table, pda_auto.token_trans_cls, prose_plus_ok.items);
    try std.testing.expectEqual(@as(usize, 0), va_call_ok.illegal_steps);
    try std.testing.expect(va_call_ok.reached_accept);

    // Disallowed tool call inside auto_subset MUST fail!
    const va_call_bad = verifyTokenSequenceCpu(pda_auto.table, pda_auto.token_trans_cls, &bad_call_toks);
    try std.testing.expect(va_call_bad.illegal_steps > 0);

    // 4. auto_subset (empty `allowed_tools: []` / `tool_choice: "none"`): allows prose, FORBIDS `<atem:`!
    var pda_none = try compileAtemToolSchema(alloc, &pre, tools_json, .{ .auto_subset = &.{} }, .atem_function_calls_xml);
    defer pda_none.deinit();
    const vn_prose = verifyTokenSequenceCpu(pda_none.table, pda_none.token_trans_cls, &prose_toks);
    try std.testing.expectEqual(@as(usize, 0), vn_prose.illegal_steps);
    try std.testing.expect(vn_prose.reached_accept);
    const vn_call = verifyTokenSequenceCpu(pda_none.table, pda_none.token_trans_cls, &read_call_toks);
    try std.testing.expect(vn_call.illegal_steps > 0);

    // 5. CompiledSchemaCache order-insensitive SHA-256 key on allowed_tools!
    var cache = CompiledSchemaCache.init(alloc, 16);
    defer cache.deinit();
    const sub_wr = [_][]const u8{ "write_file", "read_file" };
    const h1 = try cache.getOrCompileAtemTools(&pre, tools_json, .{ .auto_subset = &sub_rw }, .atem_function_calls_xml);
    defer h1.release();
    const h2 = try cache.getOrCompileAtemTools(&pre, tools_json, .{ .auto_subset = &sub_wr }, .atem_function_calls_xml);
    defer h2.release();
    try std.testing.expectEqual(@as(u64, 1), cache.hits);
    try std.testing.expectEqual(@as(u64, 1), cache.misses);
    try std.testing.expectEqualSlices(u8, &h1.ptr().schema_sha256, &h2.ptr().schema_sha256);
}

test "Hyper-Grammar WarpPDA: JSON tool call forced-run unrolling, M<=64 prefix splice, lm_head skip, and 0-KL stochastic parity" {
    const alloc = std.testing.allocator;
    const pieces = [_][]const u8{
        "{",         "}",          "[",          "]",          ":",
        ",",         "\"",         "0",          "-",          ".",
        "true",      "false",      "null",       "name",       "input",
        "path",      "read_file",  "write_file", "src/a.zig",  "src/b.zig",
        "<|eot|>",
    };
    const is_sp = [_]bool{false} ** pieces.len;
    var pre = try VocabPreclassifier.initFromDecodedSlices(alloc, &pieces, &is_sp);
    defer pre.deinit();

    // JSON Schema matching a Claude/MCP tool call payload:
    //   {"name":"read_file"|"write_file","input":{"path":"a"|"b"}}
    const schema_json =
        \\{"type":"object","properties":{"name":{"type":"string","enum":["read_file","write_file"]},"input":{"type":"object","properties":{"path":{"type":"string","enum":["src/a.zig","src/b.zig"]}},"required":["path"],"additionalProperties":false}},"required":["name","input"],"additionalProperties":false}
    ;
    var compiled = try compileJsonSchemaToWarpPda(alloc, &pre, schema_json);
    defer compiled.deinit();

    // 1. From start cursor, unroll forced structural prefix up to first stochastic branch (tool name)
    const start_cur = compiled.initCursor();
    const run0 = unrollForcedRunCpu(compiled.table, compiled.token_trans_cls, start_cur, HYPER_GRAMMAR_DEFAULT_MAX_RUN);
    try std.testing.expect(run0.len >= 1);
    try std.testing.expect(!run0.is_terminal);
    try std.testing.expect(run0.next_valid_tok_count > 1);

    // Every unrolled token must be verified legal and match singleton sentinel encoding at its source state
    var walk_cur = start_cur;
    for (run0.slice()) |tid| {
        const ev = evalStateValidClassesCpu(compiled.table, walk_cur.state, walk_cur.stack);
        try std.testing.expectEqual(@as(u32, 1), ev.valid_tok_count);
        try std.testing.expectEqual(tid, ev.forced_tok_id);
        try std.testing.expectEqual(@as(?i32, -(3 + tid)), pdaSingletonSentinel(ev));
        const cls = compiled.token_trans_cls[@intCast(tid)];
        const entry = compiled.table.trans[walk_cur.state][cls];
        try std.testing.expect(pdaApplyTransition(entry, &walk_cur.state, &walk_cur.stack, &compiled.table.ret_state_lut));
    }
    try std.testing.expectEqual(run0.end_cursor.state, walk_cur.state);
    try std.testing.expectEqual(run0.end_cursor.stack, walk_cur.stack);

    // 2. At stochastic choice point (`allowed > 1`), unrollForcedRunCpu MUST return len == 0 (0-KL exact!)
    const ev_stoch = evalStateValidClassesCpu(compiled.table, run0.end_cursor.state, run0.end_cursor.stack);
    try std.testing.expect(ev_stoch.valid_tok_count > 1);
    try std.testing.expectEqual(@as(?i32, null), pdaSingletonSentinel(ev_stoch));
    const run_stoch = unrollForcedRunCpu(compiled.table, compiled.token_trans_cls, run0.end_cursor, HYPER_GRAMMAR_DEFAULT_MAX_RUN);
    try std.testing.expectEqual(@as(usize, 0), run_stoch.len);
    try std.testing.expectEqual(ev_stoch.valid_tok_count, run_stoch.next_valid_tok_count);

    // 3. Splice forced prefix into M <= 64 verify batch with anchor token and a valid choice draft
    const t_read = pre.findDecoded("read_file").?;
    const splice = spliceForcedRunPrefixPda(
        compiled.table,
        compiled.token_trans_cls,
        0,
        start_cur,
        &[_]i32{t_read},
        HYPER_GRAMMAR_DEFAULT_MAX_RUN,
        HYPER_GRAMMAR_MAX_M,
    );
    try std.testing.expectEqual(run0.len, splice.forced_len);
    try std.testing.expectEqual(run0.len, splice.lm_head_start_row);
    try std.testing.expectEqual(splice.total_m - run0.len, splice.lm_head_rows);
    for (0..splice.forced_len) |i| {
        try std.testing.expect(splice.skip_lm_head[i]);
        try std.testing.expect(splice.is_forced_token[i + 1]);
    }
    try std.testing.expect(!splice.skip_lm_head[splice.forced_len]);
    try std.testing.expectEqual(@as(usize, 1), splice.draft_len);
    try std.testing.expect(!splice.grammar_rejected_draft);

    // 4. After picking `read_file`, unroll interior forced run (`","input":{"path":"`) and then terminal suffix (`"}}`)
    const run_mid = unrollForcedRunCpu(compiled.table, compiled.token_trans_cls, splice.end_cursor, HYPER_GRAMMAR_DEFAULT_MAX_RUN);
    try std.testing.expect(run_mid.len >= 1);
    try std.testing.expect(!run_mid.is_terminal);
    try std.testing.expect(run_mid.next_valid_tok_count > 1);

    // Advance past path value `"src/a.zig"` -> remaining closing suffix must unroll to terminal accept!
    const t_path = pre.findDecoded("src/a.zig").?;
    const splice_tail = spliceForcedRunPrefixPda(
        compiled.table,
        compiled.token_trans_cls,
        t_read,
        splice.end_cursor,
        &[_]i32{t_path},
        HYPER_GRAMMAR_DEFAULT_MAX_RUN,
        HYPER_GRAMMAR_MAX_M,
    );
    try std.testing.expectEqual(@as(usize, 1), splice_tail.draft_len);
    const run_term = unrollForcedRunCpu(compiled.table, compiled.token_trans_cls, splice_tail.end_cursor, HYPER_GRAMMAR_DEFAULT_MAX_RUN);
    try std.testing.expect(run_term.len >= 1);
    try std.testing.expect(run_term.is_terminal);
}
