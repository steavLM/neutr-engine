// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// qwen_orbital_live.zig -- Qwen 4 Tier 2 Live-Tail + Recalled-ORB1 Forced QSA Blocks
// =============================================================================
// Mirrors Glimmer's `prepareSlotOrbitalBeforeDecode` live-tail recall for Qwen 4:
//   1. Exact token->byte offsets from the engine's OWN prompt tokens (zero re-tokenize).
//   2. BM25 + entity-graph index of the rendered live prompt via the shared
//      `glimmer_orbital_qsa.OrbitalIndex` (no fork), queried with the last user turn.
//   3. Union with recalled `ORB1` memory `prov_spans` mapped via the same exact offsets.
//   4. Exact `[start_tok, end_tok)` -> Qwen 4-token QSA block IDs, padded +/-1 block,
//      per-span capped, rank-interleaved, unique ascending, total <= 128.
// Pure host code: runs on the HTTP thread inside `engine.submit` (never on the GPU
// scheduler thread) and only when the `:8086` Orbital C2C ring is armed.
// =============================================================================

const std = @import("std");
const orbital = @import("glimmer_orbital_qsa.zig");
const orbital_sessions = @import("glimmer_orbital_sessions.zig");
const tok_mod = @import("tokenizer.zig");
const ir_cut = @import("ir_boundary_cut.zig");

/// Tokens per Qwen QSA block (`kQsaBlkTokens` in `strata_scale_kernels.cuh`).
pub const QSA_BLK_TOKENS: usize = 4;
/// Max forced blocks per slot (`STRATA_QWEN_ORBITAL_MAX_FORCED`).
pub const MAX_FORCED: usize = 128;
/// +/- padding (in QSA blocks) applied to every forced span.
pub const PAD_BLKS: usize = 1;
/// Per-span cap (incl. padding) so one long statement never starves the 128-block budget.
pub const MAX_BLKS_PER_SPAN: usize = 12;
/// Live-tail BM25 hits considered per request.
pub const MAX_LIVE_TAIL_HITS: usize = 16;
/// QSA runs dense causal attention when `n_blks <= 512` (2048 tokens): forcing is a no-op there.
pub const MIN_PROMPT_TOKENS: usize = 512 * QSA_BLK_TOKENS;
/// Pre-admission DoS bounds for ephemeral per-request live-tail OrbitalIndex builds.
pub const MAX_LIVE_TAIL_TEXT_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_LIVE_TAIL_RECORDS: usize = 16_384;
pub const MAX_CONCURRENT_LIVE_INDEX_BUILDS: usize = 4;

var live_index_sem: std.Thread.Semaphore = .{ .permits = MAX_CONCURRENT_LIVE_INDEX_BUILDS };

pub const LiveTailRequest = struct {
    /// Last user turn (<= 4 KiB) used as the BM25 live-tail query.
    query_text: []const u8 = "",
    /// Recalled ORB1 memory text exactly as embedded in the rendered prompt (may be empty).
    mem_text: []const u8 = "",
    /// Byte spans of recalled records relative to `mem_text`.
    mem_prov_spans: []const orbital_sessions.ProvByteSpan = &.{},
    /// Index & query the rendered live prompt (Glimmer `prepareSlotOrbitalBeforeDecode` parity).
    enable_live_tail: bool = true,
    /// Opt-in Zero-Embedder IR-key semantic boundary chunking (default OFF = 100% backwards-compatible).
    ir_cut_cfg: ?ir_cut.IrBoundaryConfig = null,
    /// Optional GPU-streamed pre-RoPE IR key vectors aligned with prompt tokens.
    ir_keys: ?[]const []const f32 = null,
};

pub const ForcedBlocksResult = struct {
    blocks: []u32,
    exact_offsets: bool,
    live_tail_hits: usize,
    mem_spans: usize,
    n_blks_lim: u32,
    ir_semantic_cuts: u64 = 0,
};

pub const LiveIrSegmentation = struct {
    token_spans: []TokSpan,
    semantic_cuts: u64 = 0,
    max_seg_cuts: u64 = 0,

    pub fn deinit(self: *LiveIrSegmentation, allocator: std.mem.Allocator) void {
        if (self.token_spans.len > 0) allocator.free(self.token_spans);
        self.token_spans = &.{};
    }
};

/// Opt-in Zero-Embedder IR-key semantic boundary chunker for Qwen live-tail prompts.
/// Consumes GPU-streamed pre-RoPE `ir_keys_opt` when provided, otherwise runs the
/// deterministic zero-embedder Rademacher projection on `prompt_tokens` (or `prompt_text`).
/// When `cfg.enabled == false`, returns a single full `[0, n_toks)` span with 0 cuts.
pub fn segmentLivePromptByIrBoundaries(
    allocator: std.mem.Allocator,
    prompt_text: []const u8,
    prompt_tokens: []const i32,
    offs: ?[]const u32,
    ir_keys_opt: ?[]const []const f32,
    cfg: ir_cut.IrBoundaryConfig,
) !LiveIrSegmentation {
    const n_toks: usize = if (prompt_tokens.len > 0)
        prompt_tokens.len
    else if (offs) |o|
        o.len
    else
        prompt_text.len;
    if (n_toks == 0) {
        return .{ .token_spans = try allocator.alloc(TokSpan, 0) };
    }
    if (!cfg.enabled) {
        const one = try allocator.alloc(TokSpan, 1);
        one[0] = .{ .lo = 0, .hi = n_toks };
        return .{ .token_spans = one };
    }

    if (ir_keys_opt) |keys| {
        if (keys.len > 0) {
            var eff_cfg = cfg;
            if (keys[0].len > 0 and keys[0].len <= ir_cut.MAX_IR_DIM) eff_cfg.dim = keys[0].len;
            var seg = try ir_cut.segmentIrKeyStream(allocator, keys, eff_cfg);
            defer seg.deinit(allocator);
            var out = try allocator.alloc(TokSpan, seg.segments.len);
            for (seg.segments, 0..) |s, i| {
                const lo = @min(s.start, n_toks);
                const hi = @min(s.end, n_toks);
                out[i] = .{ .lo = lo, .hi = @max(hi, lo) };
            }
            return .{
                .token_spans = out,
                .semantic_cuts = seg.semantic_cuts,
                .max_seg_cuts = seg.max_seg_cuts,
            };
        }
    }

    if (prompt_tokens.len > 0) {
        var seg = try ir_cut.segmentTokenStream(allocator, prompt_tokens, cfg);
        defer seg.deinit(allocator);
        var out = try allocator.alloc(TokSpan, seg.segments.len);
        for (seg.segments, 0..) |s, i| {
            out[i] = .{ .lo = s.start, .hi = s.end };
        }
        return .{
            .token_spans = out,
            .semantic_cuts = seg.semantic_cuts,
            .max_seg_cuts = seg.max_seg_cuts,
        };
    }

    var seg = try ir_cut.segmentTextBytes(allocator, prompt_text, cfg);
    defer seg.deinit(allocator);
    var spans = std.ArrayList(TokSpan).init(allocator);
    errdefer spans.deinit();
    for (seg.segments) |s| {
        if (byteSpanToTokSpan(offs, n_toks, prompt_text.len, s.start, s.end)) |ts| {
            try spans.append(ts);
        }
    }
    return .{
        .token_spans = try spans.toOwnedSlice(),
        .semantic_cuts = seg.semantic_cuts,
        .max_seg_cuts = seg.max_seg_cuts,
    };
}

pub const TokSpan = struct { lo: usize, hi: usize };

/// Exact per-token starting byte offsets of `prompt_tokens` inside `prompt_text`
/// (via allocation-free `tokenRawByteLen`). Returns `null` if the sum does not match
/// `prompt_text.len` exactly (callers then fall back to byte-density interpolation).
pub fn computeTokenByteOffsets(
    allocator: std.mem.Allocator,
    tokenizer: *const tok_mod.Tokenizer,
    prompt_text: []const u8,
    prompt_tokens: []const i32,
) !?[]u32 {
    if (prompt_tokens.len == 0 or prompt_text.len > std.math.maxInt(u32)) return null;
    const offs = try allocator.alloc(u32, prompt_tokens.len);
    var pos: usize = 0;
    for (prompt_tokens, 0..) |tid, i| {
        if (pos > std.math.maxInt(u32)) {
            allocator.free(offs);
            return null;
        }
        offs[i] = @intCast(pos);
        pos += tokenizer.tokenRawByteLen(tid, false);
    }
    if (pos != prompt_text.len) {
        allocator.free(offs);
        return null;
    }
    return offs;
}

/// Maps a byte position to the index of the token containing it (exact via binary search on
/// `offs`, else proportional byte-density interpolation).
pub fn byteToTokIdx(offs: ?[]const u32, n_toks: usize, text_len: usize, byte: usize) usize {
    if (n_toks == 0) return 0;
    if (offs) |o| {
        var lo: usize = 0;
        var hi: usize = o.len;
        while (lo + 1 < hi) {
            const mid = lo + (hi - lo) / 2;
            if (o[mid] <= byte) lo = mid else hi = mid;
        }
        return lo;
    }
    if (text_len == 0) return 0;
    const scaled: u128 = (@as(u128, byte) * @as(u128, n_toks)) / @as(u128, text_len);
    return @intCast(@min(scaled, @as(u128, n_toks - 1)));
}

/// Maps an absolute byte span `[b_lo, b_hi)` to a token span `[lo, hi)` (hi > lo).
pub fn byteSpanToTokSpan(offs: ?[]const u32, n_toks: usize, text_len: usize, b_lo: usize, b_hi: usize) ?TokSpan {
    if (n_toks == 0 or b_hi <= b_lo or b_lo >= text_len) return null;
    const lo = byteToTokIdx(offs, n_toks, text_len, b_lo);
    const last = byteToTokIdx(offs, n_toks, text_len, @min(b_hi, text_len) - 1);
    return .{ .lo = lo, .hi = @max(last + 1, lo + 1) };
}

pub const BlockSet = struct {
    buf: [MAX_FORCED]u32 = [_]u32{0} ** MAX_FORCED,
    len: usize = 0,
    n_blks_lim: u32 = 0,

    fn contains(self: *const BlockSet, b: u32) bool {
        for (self.buf[0..self.len]) |e| {
            if (e == b) return true;
        }
        return false;
    }

    pub fn full(self: *const BlockSet) bool {
        return self.len >= MAX_FORCED;
    }

    /// Adds token span `[tok_lo, tok_hi)` as QSA blocks padded by `PAD_BLKS`, centered-capped
    /// at `MAX_BLKS_PER_SPAN`, clamped to `[0, n_blks_lim)`, de-duplicated.
    pub fn addTokSpan(self: *BlockSet, tok_lo: usize, tok_hi: usize) void {
        if (tok_hi <= tok_lo or self.n_blks_lim == 0) return;
        const lim: usize = self.n_blks_lim;
        const core_lo = tok_lo / QSA_BLK_TOKENS;
        const core_hi = (tok_hi - 1) / QSA_BLK_TOKENS;
        if (core_lo >= lim) return;
        var b_lo = core_lo -| PAD_BLKS;
        var b_hi = @min(core_hi + PAD_BLKS, lim - 1);
        if (b_hi + 1 - b_lo > MAX_BLKS_PER_SPAN) {
            // Keep the head of the statement (where `KEY=VAL` facts live) plus 1 block of left pad.
            b_lo = core_lo -| PAD_BLKS;
            b_hi = @min(b_lo + MAX_BLKS_PER_SPAN - 1, lim - 1);
        }
        var b = b_lo;
        while (b <= b_hi) : (b += 1) {
            if (self.full()) return;
            const bu: u32 = @intCast(@min(b, std.math.maxInt(u32)));
            if (!self.contains(bu)) {
                self.buf[self.len] = bu;
                self.len += 1;
            }
        }
    }
};

/// Computes the Qwen Tier 2 forced QSA block set for one request from the engine's exact
/// prompt tokens. Returns an empty slice for short prompts (dense QSA) or when nothing matched.
pub fn computeQwenForcedBlocks(
    allocator: std.mem.Allocator,
    tokenizer: *const tok_mod.Tokenizer,
    prompt_text: []const u8,
    prompt_tokens: []const i32,
    req: LiveTailRequest,
) !ForcedBlocksResult {
    const offs = try computeTokenByteOffsets(allocator, tokenizer, prompt_text, prompt_tokens);
    defer if (offs) |o| allocator.free(o);
    return computeQwenForcedBlocksWithOffsets(allocator, prompt_text, prompt_tokens.len, offs, req);
}

/// Tokenizer-free core (unit-testable): `offs` = exact per-token byte starts (or `null`).
pub fn computeQwenForcedBlocksWithOffsets(
    allocator: std.mem.Allocator,
    prompt_text: []const u8,
    n_toks: usize,
    offs: ?[]const u32,
    req: LiveTailRequest,
) !ForcedBlocksResult {
    var set = BlockSet{};
    set.n_blks_lim = @intCast(@min((n_toks + QSA_BLK_TOKENS - 1) / QSA_BLK_TOKENS, std.math.maxInt(u32)));
    var res = ForcedBlocksResult{
        .blocks = &.{},
        .exact_offsets = offs != null,
        .live_tail_hits = 0,
        .mem_spans = 0,
        .n_blks_lim = set.n_blks_lim,
    };
    if (n_toks <= MIN_PROMPT_TOKENS or prompt_text.len == 0) {
        res.blocks = try allocator.alloc(u32, 0);
        return res;
    }

    // A. Live-tail spans (rank order) from a per-request OrbitalIndex over the rendered prompt.
    var live_spans: [MAX_LIVE_TAIL_HITS]TokSpan = undefined;
    var n_live: usize = 0;
    if (req.enable_live_tail and req.query_text.len > 0 and n_toks <= orbital.MAX_100M_TOKENS) {
        live_index_sem.wait();
        defer live_index_sem.post();

        var cap_len: usize = @min(prompt_text.len, MAX_LIVE_TAIL_TEXT_BYTES);
        if (cap_len < prompt_text.len) {
            while (cap_len > 0 and (prompt_text[cap_len] & 0xC0) == 0x80) : (cap_len -= 1) {}
        }
        const eff_text = prompt_text[0..cap_len];
        const n_u32: u32 = @intCast(n_toks);
        const eff_toks_usize: usize = if (eff_text.len == prompt_text.len)
            n_toks
        else if (eff_text.len == 0)
            0
        else
            @min(byteToTokIdx(offs, n_toks, prompt_text.len, eff_text.len - 1) + 1, n_toks);
        const eff_n_u32: u32 = @intCast(eff_toks_usize);
        const eff_offs: ?[]const u32 = if (offs) |o| o[0..@min(eff_toks_usize, o.len)] else null;

        if (eff_text.len > 0 and eff_n_u32 > 0) {
            var idx = try orbital.OrbitalIndex.init(allocator, .{
                .max_tokens = @max(n_u32, orbital.MAX_4M_TOKENS),
                .max_records = MAX_LIVE_TAIL_RECORDS,
                .max_ram_text_bytes = @min(eff_text.len + 4096, MAX_LIVE_TAIL_TEXT_BYTES),
            });
            defer idx.deinit();

            const use_ir_cut = if (req.ir_cut_cfg) |ic| ic.enabled else false;
            if (use_ir_cut) {
                const ic = req.ir_cut_cfg.?;
                var rebased_offs = std.ArrayList(u32).init(allocator);
                defer rebased_offs.deinit();

                if (req.ir_keys) |keys| {
                    if (keys.len > 0) {
                        var kseg = try segmentLivePromptByIrBoundaries(allocator, eff_text, &.{}, eff_offs, keys, ic);
                        defer kseg.deinit(allocator);
                        res.ir_semantic_cuts = kseg.semantic_cuts;
                        for (kseg.token_spans, 0..) |ts_raw, si| {
                            const lo = @min(ts_raw.lo, eff_toks_usize);
                            const hi = @min(@max(ts_raw.hi, lo), eff_toks_usize);
                            if (hi <= lo) continue;
                            var b_lo: usize = if (eff_offs) |o|
                                (if (lo < o.len) @min(@as(usize, o[lo]), eff_text.len) else eff_text.len)
                            else
                                @intCast(@min((@as(u128, lo) * @as(u128, eff_text.len)) / @as(u128, eff_toks_usize), @as(u128, eff_text.len)));
                            var b_hi: usize = if (eff_offs) |o|
                                (if (hi < o.len) @min(@as(usize, o[hi]), eff_text.len) else eff_text.len)
                            else
                                @intCast(@min((@as(u128, hi) * @as(u128, eff_text.len)) / @as(u128, eff_toks_usize), @as(u128, eff_text.len)));
                            while (b_lo < eff_text.len and (eff_text[b_lo] & 0xC0) == 0x80) : (b_lo += 1) {}
                            while (b_hi < eff_text.len and (eff_text[b_hi] & 0xC0) == 0x80) : (b_hi += 1) {}
                            if (b_hi <= b_lo) continue;
                            const seg_start_tok: u32 = @intCast(lo);
                            const seg_end_tok: u32 = @intCast(hi);
                            const seg_offs: ?[]const u32 = if (eff_offs) |o| blk_ro: {
                                if (hi > o.len) break :blk_ro null;
                                rebased_offs.clearRetainingCapacity();
                                const base_b: u32 = @intCast(b_lo);
                                try rebased_offs.ensureTotalCapacity(hi - lo);
                                for (o[lo..hi]) |off_v| {
                                    rebased_offs.appendAssumeCapacity(off_v -| base_b);
                                }
                                break :blk_ro rebased_offs.items;
                            } else null;
                            const seg_turn: u32 = @intCast(@min(si, std.math.maxInt(u32)));
                            const seg_doc: u16 = @intCast(@min(si, std.math.maxInt(u16)));
                            _ = idx.ingestTurn(.user, seg_turn, seg_doc, eff_text[b_lo..b_hi], seg_start_tok, seg_end_tok, seg_offs, 0.0) catch |err| switch (err) {
                                error.IndexCapacityExceeded => break,
                                else => return err,
                            };
                        }
                    } else {
                        _ = idx.ingestTurn(.user, 0, 0, eff_text, 0, eff_n_u32, eff_offs, 0.0) catch |err| switch (err) {
                            error.IndexCapacityExceeded => 0,
                            else => return err,
                        };
                    }
                } else {
                    var seg = try ir_cut.segmentTextBytes(allocator, eff_text, ic);
                    defer seg.deinit(allocator);
                    res.ir_semantic_cuts = seg.semantic_cuts;
                    for (seg.segments, 0..) |sp, si| {
                        const b_lo = @min(sp.start, eff_text.len);
                        const b_hi = @min(sp.end, eff_text.len);
                        if (b_hi <= b_lo) continue;
                        const ts = byteSpanToTokSpan(eff_offs, eff_toks_usize, eff_text.len, b_lo, b_hi) orelse continue;
                        const seg_start_tok: u32 = @intCast(@min(ts.lo, eff_n_u32));
                        const seg_end_tok: u32 = @intCast(@min(@max(ts.hi, ts.lo + 1), eff_n_u32));
                        const seg_offs: ?[]const u32 = if (eff_offs) |o| blk_ro: {
                            if (seg_end_tok > o.len) break :blk_ro null;
                            rebased_offs.clearRetainingCapacity();
                            const base_b: u32 = @intCast(b_lo);
                            try rebased_offs.ensureTotalCapacity(seg_end_tok - seg_start_tok);
                            for (o[seg_start_tok..seg_end_tok]) |off_v| {
                                rebased_offs.appendAssumeCapacity(off_v -| base_b);
                            }
                            break :blk_ro rebased_offs.items;
                        } else null;
                        const seg_turn: u32 = @intCast(@min(si, std.math.maxInt(u32)));
                        const seg_doc: u16 = @intCast(@min(si, std.math.maxInt(u16)));
                        _ = idx.ingestTurn(.user, seg_turn, seg_doc, eff_text[b_lo..b_hi], seg_start_tok, seg_end_tok, seg_offs, 0.0) catch |err| switch (err) {
                            error.IndexCapacityExceeded => break,
                            else => return err,
                        };
                    }
                }
            } else {
                _ = idx.ingestTurn(.user, 0, 0, eff_text, 0, eff_n_u32, eff_offs, 0.0) catch |err| switch (err) {
                    error.IndexCapacityExceeded => 0,
                    else => return err,
                };
            }
            var hits: [MAX_LIVE_TAIL_HITS]orbital.RetrievalHit = undefined;
            const n_hits = idx.retrieve(allocator, req.query_text, null, .{ .top_k = MAX_LIVE_TAIL_HITS }, &hits) catch 0;
            for (hits[0..n_hits]) |h| {
                const rid = idx.followSupersedeToLatest(h.record_id);
                const rec = idx.getRecord(rid) orelse continue;
                if (rec.end_tok <= rec.start_tok or rec.start_tok >= n_u32) continue;
                live_spans[n_live] = .{ .lo = rec.start_tok, .hi = @min(rec.end_tok, n_u32) };
                n_live += 1;
            }
        }
    }
    res.live_tail_hits = n_live;

    // B. Recalled ORB1 memory spans mapped through the same exact offsets (zero re-tokenize).
    var mem_spans = std.ArrayList(TokSpan).init(allocator);
    defer mem_spans.deinit();
    if (req.mem_text.len > 0 and req.mem_prov_spans.len > 0) {
        if (std.mem.indexOf(u8, prompt_text, req.mem_text)) |mem_pos| {
            for (req.mem_prov_spans) |sp| {
                if (sp.tag == 0) continue; // Skip PROV_SYSTEM framing boilerplate
                if (sp.end <= sp.start or sp.start >= req.mem_text.len) continue;
                const b_lo = mem_pos + sp.start;
                const b_hi = mem_pos + @min(sp.end, req.mem_text.len);
                if (byteSpanToTokSpan(offs, n_toks, prompt_text.len, b_lo, b_hi)) |ts| {
                    try mem_spans.append(ts);
                }
            }
        }
    }
    res.mem_spans = mem_spans.items.len;

    // C. Rank-interleave live-tail hits and recalled ORB1 spans under the 128-block budget.
    var i: usize = 0;
    while (!set.full() and (i < n_live or i < mem_spans.items.len)) : (i += 1) {
        if (i < n_live) set.addTokSpan(live_spans[i].lo, live_spans[i].hi);
        if (i < mem_spans.items.len) set.addTokSpan(mem_spans.items[i].lo, mem_spans.items[i].hi);
    }
    std.mem.sort(u32, set.buf[0..set.len], {}, std.sort.asc(u32));
    res.blocks = try allocator.dupe(u32, set.buf[0..set.len]);
    return res;
}

test "qwen_orbital_live: live-tail needle maps to exact padded QSA blocks; ORB1 spans; dense short prompts" {
    const alloc = std.testing.allocator;

    // Synthetic 1-byte-per-token prompt (exact offsets) with a live-tail needle at byte/token 6000.
    const filler = "The weather report mentions clouds and mild wind over the valley today. ";
    var text = std.ArrayList(u8).init(alloc);
    defer text.deinit();
    while (text.items.len < 6000) try text.appendSlice(filler);
    text.shrinkRetainingCapacity(6000);
    try text.appendSlice("\n");
    const needle_byte = text.items.len;
    try text.appendSlice("LIVE_EARLY_KEY=QUASAR_4419\n");
    const needle_end = text.items.len;
    while (text.items.len < 12000) try text.appendSlice(filler);
    const mem_text = "[ORBITAL_SESSION_MEMORY]\nDEPLOY_TOKEN=NEBULA_4242\n";
    const mem_pos = text.items.len;
    try text.appendSlice(mem_text);
    try text.appendSlice("\nUser: What is LIVE_EARLY_KEY?\n");

    const n_toks = text.items.len;
    const offs = try alloc.alloc(u32, n_toks);
    defer alloc.free(offs);
    for (offs, 0..) |*o, k| o.* = @intCast(k);

    const mem_rec_lo = std.mem.indexOf(u8, mem_text, "DEPLOY_TOKEN").?;
    // Include tag=0 framing boilerplate span alongside tag=5 recalled span: tag=0 MUST be skipped!
    const spans = [_]orbital_sessions.ProvByteSpan{
        .{ .start = 0, .end = mem_rec_lo, .tag = 0 },
        .{ .start = mem_rec_lo, .end = mem_text.len - 1, .tag = 5 },
    };
    const r = try computeQwenForcedBlocksWithOffsets(alloc, text.items, n_toks, offs, .{
        .query_text = "What is LIVE_EARLY_KEY?",
        .mem_text = mem_text,
        .mem_prov_spans = &spans,
    });
    defer alloc.free(r.blocks);
    try std.testing.expect(r.exact_offsets);
    try std.testing.expect(r.live_tail_hits >= 1);
    try std.testing.expectEqual(@as(usize, 1), r.mem_spans);
    try std.testing.expect(r.blocks.len > 0 and r.blocks.len <= MAX_FORCED);
    // Unique ascending
    for (1..r.blocks.len) |k| try std.testing.expect(r.blocks[k] > r.blocks[k - 1]);

    const has = struct {
        fn f(b: []const u32, x: usize) bool {
            for (b) |v| if (v == x) return true;
            return false;
        }
    }.f;
    // Needle core blocks + 1-block left/right padding all forced
    const n_lo = needle_byte / QSA_BLK_TOKENS;
    const n_hi = (needle_end - 2) / QSA_BLK_TOKENS; // exclude trailing '\n'
    try std.testing.expect(has(r.blocks, n_lo));
    try std.testing.expect(has(r.blocks, n_lo - 1));
    try std.testing.expect(has(r.blocks, @min(n_hi, n_lo + MAX_BLKS_PER_SPAN - 2)));
    // Recalled ORB1 span head forced
    try std.testing.expect(has(r.blocks, (mem_pos + mem_rec_lo) / QSA_BLK_TOKENS));
    // Everything strictly inside the prompt
    for (r.blocks) |b| try std.testing.expect(b < r.n_blks_lim);

    // Short prompts (<= 2048 tok, dense QSA) -> nothing forced
    const short = try computeQwenForcedBlocksWithOffsets(alloc, text.items[0..2000], 2000, offs[0..2000], .{ .query_text = "LIVE_EARLY_KEY" });
    defer alloc.free(short.blocks);
    try std.testing.expectEqual(@as(usize, 0), short.blocks.len);

    // Exact byte->token mapping, proportional fallback & u128 overflow safety
    try std.testing.expectEqual(@as(usize, 6001), byteToTokIdx(offs, n_toks, n_toks, 6001));
    const ts = byteSpanToTokSpan(null, 100, 400, 40, 80).?;
    try std.testing.expectEqual(@as(usize, 10), ts.lo);
    try std.testing.expectEqual(@as(usize, 20), ts.hi);
    try std.testing.expectEqual(@as(usize, 5_000_000_000), byteToTokIdx(null, 10_000_000_000, 20_000_000_000, 10_000_000_000));

    // Per-span cap and 128 total cap
    var bs = BlockSet{ .n_blks_lim = 100_000 };
    bs.addTokSpan(400, 4000);
    try std.testing.expectEqual(MAX_BLKS_PER_SPAN, bs.len);
    var k: usize = 0;
    while (k < 100) : (k += 1) bs.addTokSpan(10_000 + k * 400, 10_000 + k * 400 + 8);
    try std.testing.expectEqual(MAX_FORCED, bs.len);
}

test "qwen_orbital_live: opt-in segmentLivePromptByIrBoundaries detects topic shifts while default OFF is untouched" {
    const alloc = std.testing.allocator;

    // 1. Token stream with clear topic shift at token 120
    var toks: [240]i32 = undefined;
    for (0..120) |i| toks[i] = @intCast(20 + (i % 10));
    for (120..240) |i| toks[i] = @intCast(4000 + (i % 10));

    // Default OFF returns single full [0, 240) span with 0 cuts
    var off = try segmentLivePromptByIrBoundaries(alloc, "", &toks, null, null, .{ .enabled = false });
    defer off.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), off.token_spans.len);
    try std.testing.expectEqual(@as(usize, 0), off.token_spans[0].lo);
    try std.testing.expectEqual(@as(usize, 240), off.token_spans[0].hi);
    try std.testing.expectEqual(@as(u64, 0), off.semantic_cuts);

    // Opt-in ON splits at topic transition
    var on = try segmentLivePromptByIrBoundaries(alloc, "", &toks, null, null, .{
        .enabled = true,
        .dim = 64,
        .window_w = 16,
        .min_seg = 64,
        .max_seg = 1024,
        .z_cut = 1.5,
    });
    defer on.deinit(alloc);
    try std.testing.expect(on.semantic_cuts >= 1);
    try std.testing.expect(on.token_spans.len >= 2);
    try std.testing.expect(on.token_spans[0].hi >= 120 and on.token_spans[0].hi <= 144);

    // 2. computeQwenForcedBlocksWithOffsets with opt-in ir_cut_cfg detects semantic cuts and still forces needle blocks
    const topic_a = "kernel allocator pointer buffer struct mutex thread atomic register cache warp memory ";
    const topic_b = "simmer garlic butter onion olive tomato basil oregano pepper skillet pasta sauce ";
    var prompt = std.ArrayList(u8).init(alloc);
    defer prompt.deinit();
    for (0..30) |_| try prompt.appendSlice(topic_a);
    try prompt.appendSlice("\nNEEDLE_IR_CUT_KEY=AURORA_8821\n");
    for (0..30) |_| try prompt.appendSlice(topic_b);

    const n_toks = prompt.items.len;
    const offs = try alloc.alloc(u32, n_toks);
    defer alloc.free(offs);
    for (offs, 0..) |*o, idx| o.* = @intCast(idx);

    const r_off = try computeQwenForcedBlocksWithOffsets(alloc, prompt.items, n_toks, offs, .{
        .query_text = "What is NEEDLE_IR_CUT_KEY?",
    });
    defer alloc.free(r_off.blocks);
    try std.testing.expectEqual(@as(u64, 0), r_off.ir_semantic_cuts);
    try std.testing.expect(r_off.blocks.len > 0);

    const r_on = try computeQwenForcedBlocksWithOffsets(alloc, prompt.items, n_toks, offs, .{
        .query_text = "What is NEEDLE_IR_CUT_KEY?",
        .ir_cut_cfg = .{
            .enabled = true,
            .dim = 64,
            .window_w = 16,
            .min_seg = 64,
            .max_seg = 1024,
            .z_cut = 1.5,
        },
    });
    defer alloc.free(r_on.blocks);
    try std.testing.expect(r_on.ir_semantic_cuts >= 1);
    try std.testing.expect(r_on.blocks.len > 0);

    // 3. P1-2 + P2-4: GPU-streamed `req.ir_keys` is honored AND variable-width BPE token offsets are
    //    rebased exactly (never degraded to linear byte-density interpolation!).
    {
        // Build a 2500-token prompt with highly skewed token widths:
        //   - Tokens 0..1200: 1 byte each ("a") -> 1200 bytes
        //   - Tokens 1200..1220: needle sentence (1 byte per char -> exact tokens 1200..1220)
        //   - Tokens 1220..2500: 16 bytes each ("bbbbbbbbbbbbbbbb") -> 20,480 bytes!
        // Linear interpolation would misplace token 1200 near byte 1200 / 21700 ~= token 138 (block 34),
        // whereas exact rebased BPE offsets map it to exact token 1200 (block 300)!
        var var_text = std.ArrayList(u8).init(alloc);
        defer var_text.deinit();
        var var_offs = std.ArrayList(u32).init(alloc);
        defer var_offs.deinit();

        for (0..1200) |_| {
            try var_offs.append(@intCast(var_text.items.len));
            try var_text.append('a');
        }
        try var_offs.append(@intCast(var_text.items.len));
        try var_text.append('\n');
        const needle_tok_lo = var_offs.items.len;
        const needle_str = "SKEW_KEY=EXACT_991";
        for (needle_str) |ch| {
            try var_offs.append(@intCast(var_text.items.len));
            try var_text.append(ch);
        }
        try var_offs.append(@intCast(var_text.items.len));
        try var_text.append('\n');
        while (var_offs.items.len < 2500) {
            try var_offs.append(@intCast(var_text.items.len));
            try var_text.appendSlice("bbbbbbbbbbbbbbbb");
        }

        // Provide orthogonal GPU pre-RoPE IR keys shifting at token 1000 (so needle sits inside segment 2!)
        var u_ir: [16]f32 = [_]f32{0.0} ** 16;
        var v_ir: [16]f32 = [_]f32{0.0} ** 16;
        for (0..8) |i| u_ir[i] = 0.5;
        for (8..16) |i| v_ir[i] = 0.5;
        const ir_keys = try alloc.alloc([]const f32, var_offs.items.len);
        defer alloc.free(ir_keys);
        for (0..1000) |i| ir_keys[i] = &u_ir;
        for (1000..ir_keys.len) |i| ir_keys[i] = &v_ir;

        const r_keys = try computeQwenForcedBlocksWithOffsets(alloc, var_text.items, var_offs.items.len, var_offs.items, .{
            .query_text = "What is SKEW_KEY?",
            .ir_cut_cfg = .{
                .enabled = true,
                .dim = 16,
                .window_w = 16,
                .min_seg = 64,
                .max_seg = 2048,
                .z_cut = 1.5,
            },
            .ir_keys = ir_keys,
        });
        defer alloc.free(r_keys.blocks);
        // Must honor req.ir_keys semantic shift at token 1000
        try std.testing.expect(r_keys.ir_semantic_cuts >= 1);
        // Must map needle to its EXACT BPE block (`needle_tok_lo / 4 == 300`), NOT linearly interpolated block!
        const expected_blk: u32 = @intCast(needle_tok_lo / QSA_BLK_TOKENS);
        var found_exact_blk = false;
        for (r_keys.blocks) |b| {
            if (b == expected_blk) found_exact_blk = true;
        }
        try std.testing.expect(found_exact_blk);
    }
}
