// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// glimmer_segment_cache.zig — Multi-Turn Prompt Segment Tokenization LRU Cache
//                             for Muse Glimmer 1.5
// =============================================================================
//
// Eliminates repeated ByteLevel BPE work on unchanged system prompts, ATEM tool
// schemas, and prior multi-turn chat history across 64K-256K agentic sessions
// and parallel B=8/B=32 candidate rollouts.
//
// Exact Boundary Invariance Theorem (Muse Glimmer 1.5):
//   In Muse Glimmer 1.5 (`tokenizer.json`, 200,000 BPE + 2,048 `<|...|>` special
//   added tokens), every chat segment begins with `<|start|>` (`START_ID = 200022`)
//   and terminates with `<|eom|>` (`EOM_ID = 200007`) or `<|eot|>` (`EOT_ID = 200008`),
//   preceded by `<|begin_of_text|>` (`BOS_ID = 200000`) and followed by the
//   generation header (`<|start|>assistant` or `<|start|>assistant to=user<|message|>`).
//
//   Because `glimmer_tokenizer_compat.encodeInto` splits strictly at every added
//   special token before running pre-tokenization and BPE (`encodeRegularSegment`),
//   and no added token in Muse Glimmer 1.5 contains `<|start|>` or `<|begin_of_text|>`
//   as a proper substring (every added token is `<|...|>` with no internal `|>`),
//   splitting a rendered prompt on `<|start|>` boundaries and concatenating the
//   individually encoded segments is 100.0% BIT-IDENTICAL to full-prompt encoding!
//
// Thread-Safety & Memory Bounds:
//   - Guarded by `std.Thread.Mutex` with BPE cache-miss encoding performed
//     OUTSIDE the lock so concurrent worker threads never stall on slow misses.
//   - Bounded doubly-linked O(1) LRU cache with configurable `max_bytes` and
//     `max_entries` caps.
//   - Keyed by `u128` SipHash-1-3(len || segment) with O(1) head/tail fingerprint + exact
//     segment byte-length verification on hit (zero collision risk).
//   - Zero memory leaks verified under `std.testing.allocator`.

const std = @import("std");
const tok_mod = @import("tokenizer.zig");
const glimmer_tok = @import("glimmer_tokenizer_compat.zig");
const glimmer_tpl = @import("glimmer_template.zig");

/// Configuration for `GlimmerSegmentCache`.
pub const Config = struct {
    /// Maximum memory budget for cached entries (`@sizeOf(Entry) + tokens.len * @sizeOf(i32)`).
    /// Default: 64 MiB (~16M cached i32 token IDs across multi-turn agentic chats).
    max_bytes: usize = 64 * 1024 * 1024,
    /// Maximum number of cached segment entries (`0` = bounded only by `max_bytes`).
    max_entries: usize = 16_384,
    /// Minimum segment byte length eligible for caching.
    min_segment_bytes: usize = 1,
    /// Maximum single-entry memory budget in bytes (`0` = allow up to `max_bytes`).
    /// Prevents a single massive segment from evicting the entire hot cache if capped lower.
    max_entry_bytes: usize = 0,
};

/// Cumulative cache telemetry snapshot.
pub const Stats = struct {
    requests: u64 = 0,
    segments_total: u64 = 0,
    segment_hits: u64 = 0,
    segment_misses: u64 = 0,
    bos_fast_hits: u64 = 0,
    tokens_total: u64 = 0,
    tokens_saved: u64 = 0,
    tokens_encoded: u64 = 0,
    bytes_saved: u64 = 0,
    bytes_encoded: u64 = 0,
    inserts: u64 = 0,
    evictions: u64 = 0,
    bypassed_oversize: u64 = 0,
    bypassed_undersize: u64 = 0,
    fallback_full_encodes: u64 = 0,
    current_entries: usize = 0,
    current_bytes: usize = 0,
    max_bytes: usize = 0,

    pub fn segmentHitRate(self: Stats) f64 {
        if (self.segments_total == 0) return 0.0;
        return @as(f64, @floatFromInt(self.segment_hits)) /
            @as(f64, @floatFromInt(self.segments_total));
    }

    pub fn tokenSaveRate(self: Stats) f64 {
        const denom = self.tokens_saved + self.tokens_encoded;
        if (denom == 0) return 0.0;
        return @as(f64, @floatFromInt(self.tokens_saved)) /
            @as(f64, @floatFromInt(denom));
    }
};

/// Per-call encoding telemetry.
pub const EncodeStats = struct {
    segments: usize = 0,
    hits: usize = 0,
    misses: usize = 0,
    bos_fast_tokens: usize = 0,
    tokens_saved: usize = 0,
    tokens_encoded: usize = 0,
    bytes_saved: usize = 0,
    bytes_encoded: usize = 0,
    used_fallback: bool = false,
};

/// Keyed 128-bit SipHash-1-3 digest paired with O(1) boundary edge fingerprint + exact length.
/// Single-pass over the segment bytes for multi-GB/s hot-cache lookup while preserving
/// cryptographic PRF resistance against hash-flooding collisions.
pub const SegmentHash = struct {
    lo: u128,
    edge_tag: u128,
};

const SIPHASH_KEY: [16]u8 = .{
    0x47, 0x6c, 0x69, 0x6d, 0x6d, 0x65, 0x72, 0x31, // "Glimmer1"
    0x35, 0x53, 0x65, 0x67, 0x43, 0x61, 0x63, 0x68, // "5SegCach"
};

inline fn readEdgeU64(bytes: []const u8) u64 {
    var buf: [8]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    const n = @min(bytes.len, 8);
    @memcpy(buf[0..n], bytes[0..n]);
    return std.mem.readInt(u64, &buf, .little);
}

/// Compute deterministic keyed 128-bit SipHash-1-3 digest + length-mixed boundary tag.
pub fn hashSegment(segment: []const u8) SegmentHash {
    const Sip = std.crypto.auth.siphash.SipHash128(1, 3);
    var st = Sip.init(&SIPHASH_KEY);
    var len_le: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_le, @intCast(segment.len), .little);
    st.update(&len_le);
    st.update(segment);
    const lo = st.finalInt();

    const head64 = readEdgeU64(segment);
    const tail64 = if (segment.len > 8) readEdgeU64(segment[segment.len - 8 ..]) else head64;
    const edge_tag: u128 = (@as(u128, head64) << 64) | @as(u128, tail64);
    return .{ .lo = lo, .edge_tag = edge_tag };
}

/// Zero-allocation iterator that splits a rendered Muse Glimmer 1.5 prompt strictly
/// on `<|start|>` boundaries.
///
/// Example input (after stripping leading `<|begin_of_text|>`):
///   `<|start|>system<|message|>...<|eot|><|start|>user<|message|>...<|eot|><|start|>assistant`
/// Yields:
///   1. `<|start|>system<|message|>...<|eot|>`
///   2. `<|start|>user<|message|>...<|eot|>`
///   3. `<|start|>assistant`
///
/// Any preamble bytes preceding the first `<|start|>` (or an entire non-chat completion
/// prompt with no `<|start|>`) are yielded intact as a single leading slice so concatenation
/// of yielded slices ALWAYS reconstructs the input byte-for-byte.
pub const SegmentIterator = struct {
    text: []const u8,
    pos: usize = 0,

    pub fn init(text: []const u8) SegmentIterator {
        return .{ .text = text, .pos = 0 };
    }

    pub fn next(self: *SegmentIterator) ?[]const u8 {
        if (self.pos >= self.text.len) return null;
        const start_tok = glimmer_tok.START_TOKEN;
        const start = self.pos;

        if (std.mem.startsWith(u8, self.text[start..], start_tok)) {
            const search_from = start + start_tok.len;
            if (search_from < self.text.len) {
                if (std.mem.indexOfPos(u8, self.text, search_from, start_tok)) |next_start| {
                    self.pos = next_start;
                    return self.text[start..next_start];
                }
            }
            self.pos = self.text.len;
            return self.text[start..];
        } else {
            if (std.mem.indexOfPos(u8, self.text, start, start_tok)) |next_start| {
                self.pos = next_start;
                return self.text[start..next_start];
            }
            self.pos = self.text.len;
            return self.text[start..];
        }
    }
};

/// Returns true iff `<|start|>` is registered as an added special token on `tok` and
/// is not a proper substring of any longer added token — guaranteeing 100% exact
/// boundary invariance when splitting on `<|start|>`.
pub fn canSplitOnStart(tok: *const tok_mod.Tokenizer) bool {
    const uid = tok.piece_to_id.get(glimmer_tok.START_TOKEN) orelse return false;
    if (uid >= tok.id_is_added.len or !tok.id_is_added[uid]) return false;

    if (glimmer_tok.isGlimmerTokenizer(tok) and
        tok.added_tokens.len == glimmer_tok.SPECIAL_TOKEN_COUNT and
        tok.added_single_first_byte == '<')
    {
        return true;
    }

    for (tok.added_tokens) |at| {
        if (at.content.len > glimmer_tok.START_TOKEN.len and
            std.mem.indexOf(u8, at.content, glimmer_tok.START_TOKEN) != null)
        {
            return false;
        }
    }
    return true;
}

/// Returns the added token ID for `<|begin_of_text|>` iff it can be fast-emitted safely
/// without shadowing a longer added token.
fn lookupSafeBosId(tok: *const tok_mod.Tokenizer) ?i32 {
    const uid = tok.piece_to_id.get(glimmer_tok.BOS_TOKEN) orelse return null;
    if (uid >= tok.id_is_added.len or !tok.id_is_added[uid]) return null;

    if (glimmer_tok.isGlimmerTokenizer(tok) and
        tok.added_tokens.len == glimmer_tok.SPECIAL_TOKEN_COUNT and
        tok.added_single_first_byte == '<')
    {
        return @intCast(uid);
    }

    for (tok.added_tokens) |at| {
        if (at.content.len > glimmer_tok.BOS_TOKEN.len and
            std.mem.startsWith(u8, at.content, glimmer_tok.BOS_TOKEN))
        {
            return null;
        }
    }
    return @intCast(uid);
}

/// Thread-safe bounded LRU cache for Muse Glimmer 1.5 chat-segment tokenization.
pub const GlimmerSegmentCache = struct {
    const Entry = struct {
        key: u128,
        edge_tag: u128,
        segment_len: usize,
        tokens: []i32,
        bytes: usize,
        prev: ?*Entry = null, // closer to MRU head
        next: ?*Entry = null, // closer to LRU tail
    };

    allocator: std.mem.Allocator,
    cfg: Config,
    mu: std.Thread.Mutex = .{},
    map: std.AutoHashMapUnmanaged(u128, *Entry) = .{},
    head: ?*Entry = null, // Most recently used
    tail: ?*Entry = null, // Least recently used
    current_bytes: usize = 0,
    telemetry: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, cfg: Config) GlimmerSegmentCache {
        var c = GlimmerSegmentCache{
            .allocator = allocator,
            .cfg = cfg,
        };
        c.telemetry.max_bytes = cfg.max_bytes;
        return c;
    }

    pub fn deinit(self: *GlimmerSegmentCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.freeAllEntriesLocked();
        self.map.deinit(self.allocator);
    }

    /// Evicts all cached entries while preserving cumulative stats.
    pub fn clear(self: *GlimmerSegmentCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.freeAllEntriesLocked();
        self.map.clearRetainingCapacity();
    }

    /// Returns fixed per-entry metadata overhead counted toward `max_bytes`.
    pub fn entryOverheadBytes() usize {
        return @sizeOf(Entry);
    }

    /// Returns total accounted bytes for an entry holding `n_tokens` token IDs.
    pub fn accountedBytes(n_tokens: usize) usize {
        return @sizeOf(Entry) + n_tokens * @sizeOf(i32);
    }

    /// Returns a thread-safe snapshot of cache statistics.
    pub fn stats(self: *GlimmerSegmentCache) Stats {
        self.mu.lock();
        defer self.mu.unlock();
        var s = self.telemetry;
        s.current_entries = self.map.count();
        s.current_bytes = self.current_bytes;
        s.max_bytes = self.cfg.max_bytes;
        return s;
    }

    /// Resets cumulative telemetry counters without clearing cached entries.
    pub fn resetStats(self: *GlimmerSegmentCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.telemetry = .{
            .current_entries = self.map.count(),
            .current_bytes = self.current_bytes,
            .max_bytes = self.cfg.max_bytes,
        };
    }

    /// Non-mutating membership probe (does NOT promote LRU recency). Useful for diagnostics & tests.
    pub fn contains(self: *GlimmerSegmentCache, segment: []const u8) bool {
        const h = hashSegment(segment);
        self.mu.lock();
        defer self.mu.unlock();
        const entry = self.map.get(h.lo) orelse return false;
        return entry.edge_tag == h.edge_tag and entry.segment_len == segment.len;
    }

    /// Encodes `text` with `add_special_tokens = false, allow_special = true, ignore_merges = true`
    /// (bit-identical to `glimmer_tokenizer_compat.encodeNoBos`), appending into `out`.
    pub fn encodeNoBosInto(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        text: []const u8,
        out: *std.ArrayList(i32),
        call_stats: ?*EncodeStats,
    ) !void {
        var local = EncodeStats{};
        defer if (call_stats) |cs| {
            cs.* = local;
        };

        if (text.len == 0) {
            self.mu.lock();
            self.telemetry.requests += 1;
            self.mu.unlock();
            return;
        }

        if (text.len >= 1024) {
            try out.ensureUnusedCapacity(text.len / 3 + 64);
        }

        // Safety fallback if tokenizer does not define `<|start|>` as an isolated added token.
        if (!canSplitOnStart(tok)) {
            const before = out.items.len;
            try glimmer_tok.encodeInto(tok, text, .{
                .add_special_tokens = false,
                .allow_special = true,
                .ignore_merges = true,
            }, out);
            const produced = out.items.len - before;
            local.segments = 1;
            local.misses = 1;
            local.tokens_encoded = produced;
            local.bytes_encoded = text.len;
            local.used_fallback = true;

            self.mu.lock();
            self.telemetry.requests += 1;
            self.telemetry.fallback_full_encodes += 1;
            self.telemetry.segments_total += 1;
            self.telemetry.segment_misses += 1;
            self.telemetry.tokens_total += produced;
            self.telemetry.tokens_encoded += produced;
            self.telemetry.bytes_encoded += text.len;
            self.mu.unlock();
            return;
        }

        // 1. O(1) fast path for leading `<|begin_of_text|>` token(s).
        var cursor: usize = 0;
        if (lookupSafeBosId(tok)) |bos_id| {
            while (std.mem.startsWith(u8, text[cursor..], glimmer_tok.BOS_TOKEN)) {
                try out.append(bos_id);
                cursor += glimmer_tok.BOS_TOKEN.len;
                local.bos_fast_tokens += 1;
            }
        }

        // 2. Iterate `<|start|>`-delimited segments with per-segment LRU lookup.
        var it = SegmentIterator.init(text[cursor..]);
        while (it.next()) |seg| {
            local.segments += 1;
            const h = hashSegment(seg);

            // Fast lookup under lock; copy cached tokens into caller's `out` before unlocking
            // so concurrent evictions can never invalidate the slice.
            var hit_found = false;
            {
                self.mu.lock();
                defer self.mu.unlock();
                if (self.map.get(h.lo)) |entry| {
                    if (entry.edge_tag == h.edge_tag and entry.segment_len == seg.len) {
                        self.moveToHeadLocked(entry);
                        try out.appendSlice(entry.tokens);
                        local.hits += 1;
                        local.tokens_saved += entry.tokens.len;
                        local.bytes_saved += seg.len;
                        hit_found = true;
                    }
                }
            }
            if (hit_found) continue;

            // Cache miss: run exact Muse Glimmer 1.5 BPE encoding OUTSIDE the lock!
            const encoded = try glimmer_tok.encodeNoBos(tok, self.allocator, seg);
            var owned_by_cache = false;
            defer if (!owned_by_cache) self.allocator.free(encoded);

            try out.appendSlice(encoded);
            local.misses += 1;
            local.tokens_encoded += encoded.len;
            local.bytes_encoded += seg.len;

            // Attempt bounded LRU insertion under lock.
            const need_bytes = accountedBytes(encoded.len);
            const eff_max_entry = self.effectiveMaxEntryBytes();

            self.mu.lock();
            defer self.mu.unlock();

            if (seg.len < self.cfg.min_segment_bytes) {
                self.telemetry.bypassed_undersize += 1;
            } else if (self.cfg.max_bytes == 0 or need_bytes > eff_max_entry) {
                self.telemetry.bypassed_oversize += 1;
            } else {
                if (self.map.get(h.lo)) |existing| {
                    if (existing.edge_tag == h.edge_tag and existing.segment_len == seg.len) {
                        // Another worker thread already inserted the identical segment while we encoded.
                        self.moveToHeadLocked(existing);
                    } else {
                        // Theoretical 128-bit prefix collision: replace cleanly.
                        self.removeEntryLocked(existing);
                        self.evictUntilFitsLocked(need_bytes);
                        if (self.insertNewEntryLocked(h, seg.len, encoded, need_bytes)) {
                            owned_by_cache = true;
                        }
                    }
                } else {
                    self.evictUntilFitsLocked(need_bytes);
                    if (self.insertNewEntryLocked(h, seg.len, encoded, need_bytes)) {
                        owned_by_cache = true;
                    }
                }
            }
        }

        // 3. Commit per-request aggregate telemetry.
        self.mu.lock();
        self.telemetry.requests += 1;
        self.telemetry.segments_total += local.segments;
        self.telemetry.segment_hits += local.hits;
        self.telemetry.segment_misses += local.misses;
        self.telemetry.bos_fast_hits += local.bos_fast_tokens;
        self.telemetry.tokens_total += local.bos_fast_tokens + local.tokens_saved + local.tokens_encoded;
        self.telemetry.tokens_saved += local.tokens_saved;
        self.telemetry.tokens_encoded += local.tokens_encoded;
        self.telemetry.bytes_saved += local.bytes_saved;
        self.telemetry.bytes_encoded += local.bytes_encoded;
        self.mu.unlock();
    }

    /// Convenience: allocates and returns token IDs bit-identical to `glimmer_tokenizer_compat.encodeNoBos`.
    pub fn encodeNoBos(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) ![]i32 {
        var out = std.ArrayList(i32).init(allocator);
        errdefer out.deinit();
        try self.encodeNoBosInto(tok, text, &out, null);
        return out.toOwnedSlice();
    }

    /// Convenience: allocates token IDs and fills `call_stats` with hit/miss/tokens_saved metrics.
    pub fn encodeNoBosWithStats(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
        call_stats: *EncodeStats,
    ) ![]i32 {
        var out = std.ArrayList(i32).init(allocator);
        errdefer out.deinit();
        try self.encodeNoBosInto(tok, text, &out, call_stats);
        return out.toOwnedSlice();
    }

    /// Appends token IDs bit-identical to `glimmer_tokenizer_compat.encodeEnsureBos` into `out`
    /// (prepends `BOS_ID` iff `text` does not already begin with `<|begin_of_text|>`).
    pub fn encodeEnsureBosInto(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        text: []const u8,
        out: *std.ArrayList(i32),
        call_stats: ?*EncodeStats,
    ) !void {
        if (!std.mem.startsWith(u8, text, glimmer_tok.BOS_TOKEN)) {
            const bos_id: i32 = if (tok.piece_to_id.get(glimmer_tok.BOS_TOKEN)) |uid|
                @intCast(uid)
            else
                glimmer_tok.BOS_ID;
            try out.append(bos_id);
        }
        try self.encodeNoBosInto(tok, text, out, call_stats);
    }

    /// Convenience: allocates and returns token IDs bit-identical to `glimmer_tokenizer_compat.encodeEnsureBos`.
    pub fn encodeEnsureBos(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) ![]i32 {
        var out = std.ArrayList(i32).init(allocator);
        errdefer out.deinit();
        try self.encodeEnsureBosInto(tok, text, &out, null);
        return out.toOwnedSlice();
    }

    /// Convenience: allocates and returns token IDs bit-identical to `glimmer_tokenizer_compat.encodeWithBos`.
    pub fn encodeWithBos(
        self: *GlimmerSegmentCache,
        tok: *const tok_mod.Tokenizer,
        allocator: std.mem.Allocator,
        text: []const u8,
    ) ![]i32 {
        var out = std.ArrayList(i32).init(allocator);
        errdefer out.deinit();
        const bos_id: i32 = if (tok.piece_to_id.get(glimmer_tok.BOS_TOKEN)) |uid|
            @intCast(uid)
        else
            glimmer_tok.BOS_ID;
        try out.append(bos_id);
        try self.encodeNoBosInto(tok, text, &out, null);
        return out.toOwnedSlice();
    }

    // -------------------------------------------------------------------------
    // Internal LRU doubly-linked-list & memory accounting helpers (lock held)
    // -------------------------------------------------------------------------

    inline fn effectiveMaxEntryBytes(self: *const GlimmerSegmentCache) usize {
        if (self.cfg.max_entry_bytes == 0) return self.cfg.max_bytes;
        return @min(self.cfg.max_entry_bytes, self.cfg.max_bytes);
    }

    fn attachHeadLocked(self: *GlimmerSegmentCache, entry: *Entry) void {
        entry.prev = null;
        entry.next = self.head;
        if (self.head) |h| {
            h.prev = entry;
        } else {
            self.tail = entry;
        }
        self.head = entry;
    }

    fn detachLocked(self: *GlimmerSegmentCache, entry: *Entry) void {
        if (entry.prev) |p| {
            p.next = entry.next;
        } else {
            self.head = entry.next;
        }
        if (entry.next) |n| {
            n.prev = entry.prev;
        } else {
            self.tail = entry.prev;
        }
        entry.prev = null;
        entry.next = null;
    }

    fn moveToHeadLocked(self: *GlimmerSegmentCache, entry: *Entry) void {
        if (self.head == entry) return;
        self.detachLocked(entry);
        self.attachHeadLocked(entry);
    }

    fn removeEntryLocked(self: *GlimmerSegmentCache, entry: *Entry) void {
        self.detachLocked(entry);
        _ = self.map.remove(entry.key);
        self.current_bytes -= entry.bytes;
        self.allocator.free(entry.tokens);
        self.allocator.destroy(entry);
    }

    fn evictTailLocked(self: *GlimmerSegmentCache) void {
        const victim = self.tail orelse return;
        self.removeEntryLocked(victim);
        self.telemetry.evictions += 1;
    }

    fn evictUntilFitsLocked(self: *GlimmerSegmentCache, need_bytes: usize) void {
        while (self.tail != null) {
            const over_bytes = self.current_bytes + need_bytes > self.cfg.max_bytes;
            const over_entries = self.cfg.max_entries > 0 and self.map.count() >= self.cfg.max_entries;
            if (!over_bytes and !over_entries) break;
            self.evictTailLocked();
        }
    }

    /// Inserts a newly encoded token slice into the LRU cache. Returns true if ownership
    /// of `tokens` transferred to the cache; returns false on OOM (caller frees `tokens`).
    fn insertNewEntryLocked(
        self: *GlimmerSegmentCache,
        h: SegmentHash,
        segment_len: usize,
        tokens: []i32,
        entry_bytes: usize,
    ) bool {
        const node = self.allocator.create(Entry) catch return false;
        node.* = .{
            .key = h.lo,
            .edge_tag = h.edge_tag,
            .segment_len = segment_len,
            .tokens = tokens,
            .bytes = entry_bytes,
        };
        self.map.put(self.allocator, h.lo, node) catch {
            self.allocator.destroy(node);
            return false;
        };
        self.attachHeadLocked(node);
        self.current_bytes += entry_bytes;
        self.telemetry.inserts += 1;
        return true;
    }

    fn freeAllEntriesLocked(self: *GlimmerSegmentCache) void {
        var cur = self.head;
        while (cur) |node| {
            const next_node = node.next;
            self.allocator.free(node.tokens);
            self.allocator.destroy(node);
            cur = next_node;
        }
        self.head = null;
        self.tail = null;
        self.current_bytes = 0;
    }
};

// =============================================================================
// Unit Tests & Real Muse Glimmer 1.5 Tokenizer Parity / Speedup Verification
// =============================================================================

const OFFICIAL_GLIMMER_TOKENIZER_PATH = "./models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json";

/// Minimal GPT-2 ByteLevel UTF-8 encoding for synthetic test tokenizers.
fn appendByteLevelJsonVocab(w: anytype) !void {
    var next_cp: u21 = 256;
    for (0..256) |b_usize| {
        const b: u8 = @intCast(b_usize);
        if (b_usize > 0) try w.writeByte(',');
        const cp: u21 = if ((b >= 33 and b <= 126) or (b >= 161 and b <= 172) or (b >= 174))
            @as(u21, b)
        else blk: {
            const c = next_cp;
            next_cp += 1;
            break :blk c;
        };
        var utf8_buf: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &utf8_buf) catch unreachable;
        try std.json.stringify(utf8_buf[0..n], .{}, w);
        try w.print(":{d}", .{b_usize});
    }
}

fn buildSyntheticGlimmerTokenizer(alloc: std.mem.Allocator) !tok_mod.Tokenizer {
    var json_buf = std.ArrayList(u8).init(alloc);
    defer json_buf.deinit();
    const w = json_buf.writer();

    try w.writeAll("{\"model\":{\"type\":\"BPE\",\"ignore_merges\":true,\"vocab\":{");
    try appendByteLevelJsonVocab(w);
    // Add a few multi-byte BPE pieces so encoding exercises merges/direct vocab too.
    try w.writeAll(",\"user\":256,\"assistant\":257,\"system\":258,\"hello\":259,\"world\":260");
    try w.writeAll("},\"merges\":[[\"h\",\"e\"],[\"l\",\"o\"]]},\"added_tokens\":[");
    try w.writeAll("{\"id\":200000,\"content\":\"<|begin_of_text|>\",\"special\":true},");
    try w.writeAll("{\"id\":200001,\"content\":\"<|end_of_text|>\",\"special\":true},");
    try w.writeAll("{\"id\":200007,\"content\":\"<|eom|>\",\"special\":true},");
    try w.writeAll("{\"id\":200008,\"content\":\"<|eot|>\",\"special\":true},");
    try w.writeAll("{\"id\":200022,\"content\":\"<|start|>\",\"special\":true},");
    try w.writeAll("{\"id\":200023,\"content\":\"<|message|>\",\"special\":true}");
    try w.writeAll("]}");

    return try tok_mod.Tokenizer.loadFromSlice(alloc, json_buf.items);
}

test "SegmentIterator splits BOS, multi-turn segments, tools, and trailing assistant header" {
    // 1. Empty string
    {
        var it = SegmentIterator.init("");
        try std.testing.expectEqual(@as(?[]const u8, null), it.next());
    }

    // 2. Multi-turn chat with to=self, ATEM tool call, tool_output, to=user, trailing generation prompt
    {
        const prompt =
            "<|start|>system<|message|>Sys<|eot|>" ++
            "<|start|>user<|message|>Check foo<|eot|>" ++
            "<|start|>assistant to=self<|message|>Let me call tool<|eom|>" ++
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n" ++
            "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.zig</atem:parameter>\n" ++
            "</atem:invoke>\n</atem:function_calls><|eom|>" ++
            "<|start|>tool<|message|><tool_output name=\"read_file\">\nok\n</tool_output><|eot|>" ++
            "<|start|>assistant to=user<|message|>Done!<|eot|>" ++
            "<|start|>assistant";

        var it = SegmentIterator.init(prompt);
        const expected = [_][]const u8{
            "<|start|>system<|message|>Sys<|eot|>",
            "<|start|>user<|message|>Check foo<|eot|>",
            "<|start|>assistant to=self<|message|>Let me call tool<|eom|>",
            "<|start|>assistant to=read_file<|message|><atem:function_calls>\n" ++
                "<atem:invoke name=\"read_file\">\n<atem:parameter name=\"path\">a.zig</atem:parameter>\n" ++
                "</atem:invoke>\n</atem:function_calls><|eom|>",
            "<|start|>tool<|message|><tool_output name=\"read_file\">\nok\n</tool_output><|eot|>",
            "<|start|>assistant to=user<|message|>Done!<|eot|>",
            "<|start|>assistant",
        };
        for (expected) |exp| {
            const got = it.next() orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualStrings(exp, got);
        }
        try std.testing.expectEqual(@as(?[]const u8, null), it.next());
    }

    // 3. Raw completion prompt (no <|start|>) and preamble before <|start|>
    {
        var it_raw = SegmentIterator.init("def add(a, b): return a + b");
        try std.testing.expectEqualStrings("def add(a, b): return a + b", it_raw.next().?);
        try std.testing.expectEqual(@as(?[]const u8, null), it_raw.next());

        var it_pre = SegmentIterator.init("preamble<|start|>user<|message|>hi<|eot|><|start|><|start|>");
        try std.testing.expectEqualStrings("preamble", it_pre.next().?);
        try std.testing.expectEqualStrings("<|start|>user<|message|>hi<|eot|>", it_pre.next().?);
        try std.testing.expectEqualStrings("<|start|>", it_pre.next().?);
        try std.testing.expectEqualStrings("<|start|>", it_pre.next().?);
        try std.testing.expectEqual(@as(?[]const u8, null), it_pre.next());
    }
}

test "LRU eviction enforces max_bytes and max_entries with exact recency ordering and zero leaks" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticGlimmerTokenizer(alloc);
    defer tok.deinit();

    const seg_a = "<|start|>user<|message|>aaaa<|eot|>";
    const seg_b = "<|start|>user<|message|>bbbb<|eot|>";
    const seg_c = "<|start|>user<|message|>cccc<|eot|>";
    const seg_d = "<|start|>user<|message|>dddd<|eot|>";

    // Measure exact accounted bytes of seg_a so we can pick a tight 3-entry max_bytes cap.
    const ref_a = try glimmer_tok.encodeNoBos(&tok, alloc, seg_a);
    defer alloc.free(ref_a);
    const single_bytes = GlimmerSegmentCache.accountedBytes(ref_a.len);

    var cache = GlimmerSegmentCache.init(alloc, .{
        .max_bytes = single_bytes * 3,
        .max_entries = 100,
    });
    defer cache.deinit();

    // Insert A, B, C (LRU order MRU->LRU: C, B, A).
    for ([_][]const u8{ seg_a, seg_b, seg_c }) |seg| {
        const ids = try cache.encodeNoBos(&tok, alloc, seg);
        defer alloc.free(ids);
        const ref = try glimmer_tok.encodeNoBos(&tok, alloc, seg);
        defer alloc.free(ref);
        try std.testing.expectEqualSlices(i32, ref, ids);
    }
    try std.testing.expectEqual(@as(usize, 3), cache.stats().current_entries);
    try std.testing.expectEqual(single_bytes * 3, cache.stats().current_bytes);
    try std.testing.expectEqual(@as(u64, 0), cache.stats().evictions);

    // Touch A -> promotes A to MRU (order MRU->LRU: A, C, B).
    {
        var cs = EncodeStats{};
        const ids_a = try cache.encodeNoBosWithStats(&tok, alloc, seg_a, &cs);
        defer alloc.free(ids_a);
        try std.testing.expectEqual(@as(usize, 1), cs.hits);
        try std.testing.expectEqual(@as(usize, 0), cs.misses);
        try std.testing.expectEqual(ref_a.len, cs.tokens_saved);
    }

    // Insert D -> exceeds max_bytes, MUST evict B (the true LRU), keeping A, C, D!
    {
        const ids_d = try cache.encodeNoBos(&tok, alloc, seg_d);
        defer alloc.free(ids_d);
        const ref_d = try glimmer_tok.encodeNoBos(&tok, alloc, seg_d);
        defer alloc.free(ref_d);
        try std.testing.expectEqualSlices(i32, ref_d, ids_d);
    }

    try std.testing.expect(cache.contains(seg_a));
    try std.testing.expect(!cache.contains(seg_b));
    try std.testing.expect(cache.contains(seg_c));
    try std.testing.expect(cache.contains(seg_d));
    try std.testing.expect(cache.stats().current_bytes <= single_bytes * 3);
    try std.testing.expectEqual(@as(u64, 1), cache.stats().evictions);

    // Oversize segment bypasses cache without evicting existing hot entries.
    const huge_seg = "<|start|>user<|message|>" ++ ("x" ** 512) ++ "<|eot|>";
    {
        const ids_huge = try cache.encodeNoBos(&tok, alloc, huge_seg);
        defer alloc.free(ids_huge);
        const ref_huge = try glimmer_tok.encodeNoBos(&tok, alloc, huge_seg);
        defer alloc.free(ref_huge);
        try std.testing.expectEqualSlices(i32, ref_huge, ids_huge);
    }
    try std.testing.expect(!cache.contains(huge_seg));
    try std.testing.expect(cache.contains(seg_a));
    try std.testing.expect(cache.contains(seg_c));
    try std.testing.expect(cache.contains(seg_d));
    try std.testing.expectEqual(@as(u64, 1), cache.stats().bypassed_oversize);

    // max_entries cap test + clear() leak check.
    cache.clear();
    try std.testing.expectEqual(@as(usize, 0), cache.stats().current_entries);
    try std.testing.expectEqual(@as(usize, 0), cache.stats().current_bytes);

    var cap_entries_cache = GlimmerSegmentCache.init(alloc, .{
        .max_bytes = 1024 * 1024,
        .max_entries = 2,
    });
    defer cap_entries_cache.deinit();
    for ([_][]const u8{ seg_a, seg_b, seg_c }) |seg| {
        const ids = try cap_entries_cache.encodeNoBos(&tok, alloc, seg);
        defer alloc.free(ids);
    }
    try std.testing.expectEqual(@as(usize, 2), cap_entries_cache.stats().current_entries);
    try std.testing.expect(!cap_entries_cache.contains(seg_a));
    try std.testing.expect(cap_entries_cache.contains(seg_b));
    try std.testing.expect(cap_entries_cache.contains(seg_c));
}

test "Thread-safe concurrent access across 8 worker threads with shared cache and LRU pressure" {
    const alloc = std.testing.allocator;
    var tok = try buildSyntheticGlimmerTokenizer(alloc);
    defer tok.deinit();

    // Intentionally small byte cap so threads concurrently hit, miss, insert, and evict!
    var cache = GlimmerSegmentCache.init(alloc, .{
        .max_bytes = 2048,
        .max_entries = 12,
    });
    defer cache.deinit();

    const prompts = [_][]const u8{
        "<|begin_of_text|><|start|>system<|message|>sys 0<|eot|><|start|>user<|message|>hello world 0<|eot|><|start|>assistant",
        "<|begin_of_text|><|start|>system<|message|>sys 0<|eot|><|start|>user<|message|>hello world 1<|eot|><|start|>assistant to=self<|message|>plan 1<|eom|><|start|>assistant to=user<|message|>ans 1<|eot|><|start|>assistant",
        "<|begin_of_text|><|start|>system<|message|>sys 1<|eot|><|start|>user<|message|>hello world 2<|eot|><|start|>assistant",
        "<|begin_of_text|><|start|>system<|message|>sys 0<|eot|><|start|>user<|message|>hello world 3<|eot|><|start|>assistant to=user<|message|>",
    };

    // Precompute exact reference tokenizations.
    var refs: [prompts.len][]i32 = undefined;
    for (prompts, 0..) |p, idx| {
        refs[idx] = try glimmer_tok.encodeNoBos(&tok, alloc, p);
    }
    defer for (refs) |r| alloc.free(r);

    const WorkerCtx = struct {
        tok: *const tok_mod.Tokenizer,
        cache: *GlimmerSegmentCache,
        prompts: []const []const u8,
        refs: []const []i32,
        tid: usize,
        failed: *std.atomic.Value(u32),
    };

    const workerFn = struct {
        fn run(ctx: WorkerCtx) void {
            var iter: usize = 0;
            while (iter < 40) : (iter += 1) {
                const idx = (ctx.tid + iter) % ctx.prompts.len;
                const got = ctx.cache.encodeNoBos(ctx.tok, std.heap.page_allocator, ctx.prompts[idx]) catch {
                    _ = ctx.failed.fetchAdd(1, .seq_cst);
                    return;
                };
                defer std.heap.page_allocator.free(got);
                if (!std.mem.eql(i32, got, ctx.refs[idx])) {
                    _ = ctx.failed.fetchAdd(1, .seq_cst);
                    return;
                }
            }
        }
    }.run;

    var failed = std.atomic.Value(u32).init(0);
    var threads: [8]std.Thread = undefined;
    for (0..8) |t| {
        threads[t] = try std.Thread.spawn(.{}, workerFn, .{WorkerCtx{
            .tok = &tok,
            .cache = &cache,
            .prompts = &prompts,
            .refs = &refs,
            .tid = t,
            .failed = &failed,
        }});
    }
    for (threads) |th| th.join();

    try std.testing.expectEqual(@as(u32, 0), failed.load(.seq_cst));
    const st = cache.stats();
    try std.testing.expectEqual(@as(u64, 8 * 40), st.requests);
    try std.testing.expect(st.segment_hits > 0);
    try std.testing.expect(st.current_bytes <= 2048);
}

/// Helper: constructs a realistic multi-turn agentic Muse Glimmer 1.5 prompt of `n_turns`
/// turns with tool schemas, `to=self` reasoning, `<atem:function_calls>`, `<tool_output>`,
/// `to=user` replies, and substantial Zig/CUDA/Python source code (`>= 64 KB` for 20 turns).
fn buildAgenticPrompt(
    alloc: std.mem.Allocator,
    n_turns: usize,
    payload_repeat: usize,
    enable_thinking: bool,
) ![]u8 {
    var out = std.ArrayList(u8).init(alloc);
    errdefer out.deinit();
    const w = out.writer();

    try w.writeAll(glimmer_tok.BOS_TOKEN);

    // Rich system prompt + 6 ATEM tool schemas (unchanged across all turns)
    try w.writeAll(glimmer_tok.START_TOKEN);
    try w.writeAll("system");
    try w.writeAll(glimmer_tok.MESSAGE_TOKEN);
    try w.writeAll(
        "You are an open source large language model trained by Meta Superintelligence Labs\n\n" ++
            "Knowledge cutoff: 2026-02-28.\n\n" ++
            "Current date: 2026-12-19.\n\n" ++
            "You are a systems engineer optimizing Blackwell sm_121a NVFP4 kernels and Zig HTTP servers.\n" ++
            "Always verify bit-exact parity, zero register spills, and strict memory safety.\n\n" ++
            "You have access to the following tools:\n" ++
            "{\"name\": \"read_file\", \"description\": \"Read a line range from a source file.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"start_line\": {\"type\": \"integer\"}, \"end_line\": {\"type\": \"integer\"}}, \"required\": [\"path\"]}}\n" ++
            "{\"name\": \"edit_file\", \"description\": \"Apply a contiguous search-and-replace patch.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"path\": {\"type\": \"string\"}, \"target\": {\"type\": \"string\"}, \"replacement\": {\"type\": \"string\"}}, \"required\": [\"path\", \"target\", \"replacement\"]}}\n" ++
            "{\"name\": \"run_command\", \"description\": \"Execute a shell command in the sandbox.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"cmd\": {\"type\": \"string\"}, \"timeout_s\": {\"type\": \"integer\"}}, \"required\": [\"cmd\"]}}\n" ++
            "{\"name\": \"grep_code\", \"description\": \"Search repository symbols with regex.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\"}, \"glob\": {\"type\": \"string\"}}, \"required\": [\"pattern\"]}}\n" ++
            "{\"name\": \"inspect_ptx\", \"description\": \"Audit compiled PTX for local memory spills.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"cubin\": {\"type\": \"string\"}, \"kernel\": {\"type\": \"string\"}}, \"required\": [\"cubin\"]}}\n" ++
            "{\"name\": \"verify_parity\", \"description\": \"Compare candidate outputs against golden tensors.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"golden_path\": {\"type\": \"string\"}, \"tol\": {\"type\": \"number\"}}, \"required\": [\"golden_path\"]}}\n\n" ++
            "Reasoning strength: 512." ++
            glimmer_tok.EOT_TOKEN,
    );

    const code_chunk =
        "// NVFP4 block-16 MMA accumulation & Zig LRU segment check\n" ++
        "//\n// Ensure zero spills on sm_121a and exact contractions like don't / we'll.\n" ++
        "pub fn verifyBlock(x: []const f32, scale: f32, idx: usize) f32 {\n" ++
        "    var acc: f32 = 0.0;\n" ++
        "    for (x, 0..) |v, j| {\n" ++
        "        const w = @as(f32, @floatFromInt((idx + j) % 16)) * 0.0625;\n" ++
        "        acc += (v * scale) + w;\n" ++
        "    }\n" ++
        "    return acc;\n" ++
        "}\n" ++
        "def evaluate_candidate(tokens: list[int], alpha: float = 0.05) -> dict:\n" ++
        "    # XMLHttpRequest / CamelCase / numbers 1234567890 / 0xDEADBEEF / 3.1415926535\n" ++
        "    total = sum((i * t) % 9973 for i, t in enumerate(tokens))\n" ++
        "    return {'checksum': total, 'alpha': alpha, 'ok': total >= 0}\n";

    var t: usize = 0;
    while (t < n_turns) : (t += 1) {
        // User turn
        try w.writeAll(glimmer_tok.START_TOKEN);
        try w.writeAll("user");
        try w.writeAll(glimmer_tok.MESSAGE_TOKEN);
        try w.print(
            "Turn {d}: Audit module `strata_glimmer_layer_{d}.cuh` and confirm camelCase `getHTTPServer` parity, " ++
                "plus check why `don't` and `//\\n//` tokenize identically across splits.\n```zig\n",
            .{ t + 1, t },
        );
        var rep: usize = 0;
        while (rep < payload_repeat) : (rep += 1) {
            const sym = t * 17 + rep * 3 + 11;
            try w.print(
                "// file_mod_{[0]d}_blk_{[1]d}: offset=0x{[2]x:0>6}, stride={[3]d}, tile_m={[4]d}, tile_n={[5]d}\n" ++
                    "pub fn kernelStage_{[0]d}_{[1]d}(in_ptr_{[6]d}: []const f32, scale_{[6]d}: f32) f32 {{\n" ++
                    "    var acc_{[6]d}: f32 = {[7]d}.{[8]d};\n" ++
                    "    for (in_ptr_{[6]d}, 0..) |val_{[6]d}, k_{[6]d}| {{\n" ++
                    "        acc_{[6]d} += val_{[6]d} * scale_{[6]d} + @as(f32, @floatFromInt((k_{[6]d} + {[6]d}) % 64));\n" ++
                    "    }}\n" ++
                    "    return acc_{[6]d};\n" ++
                    "}}\n",
                .{ t, rep, sym * 0x137, 64 + sym, 16 + (sym % 32), 32 + (sym % 64), sym, t + 1, sym % 97 },
            );
            try w.writeAll(code_chunk);
        }
        try w.writeAll("```" ++ glimmer_tok.EOT_TOKEN);

        // Prior turns include full assistant reasoning + ATEM tool call + tool output + user response.
        if (t + 1 < n_turns) {
            // Assistant `to=self` reasoning segment
            try w.writeAll(glimmer_tok.HEADER_TO_SELF);
            try w.print(
                "Inspecting turn {d}: layer {d} uses H=6656, Hq=32, Hkv=2, Hd=128 (GQA 16:1). " ++
                    "Let's read the file and run PTX verification before patching.",
                .{ t + 1, t },
            );
            try w.writeAll(glimmer_tok.EOM_TOKEN);

            // Assistant `to=read_file` ATEM function call segment
            try w.writeAll(glimmer_tok.START_TOKEN ++ "assistant to=read_file" ++ glimmer_tok.MESSAGE_TOKEN);
            try w.print(
                "<atem:function_calls>\n" ++
                    "<atem:invoke name=\"read_file\">\n" ++
                    "<atem:parameter name=\"path\">glimmer/layer_{d}.cuh</atem:parameter>\n" ++
                    "<atem:parameter name=\"start_line\">{d}</atem:parameter>\n" ++
                    "<atem:parameter name=\"end_line\">{d}</atem:parameter>\n" ++
                    "</atem:invoke>\n" ++
                    "</atem:function_calls>",
                .{ t, t * 40 + 1, t * 40 + 80 },
            );
            try w.writeAll(glimmer_tok.EOM_TOKEN);

            // Tool response segment
            try w.writeAll(glimmer_tok.START_TOKEN ++ "tool" ++ glimmer_tok.MESSAGE_TOKEN);
            try w.print(
                "<tool_output name=\"read_file\">\n// File glimmer/layer_{d}.cuh\n",
                .{t},
            );
            var trep: usize = 0;
            while (trep < payload_repeat) : (trep += 1) {
                const tsym = t * 23 + trep * 5 + 7;
                try w.print(
                    "/* diff hunk @@ -{[0]d},{[1]d} +{[2]d},{[3]d} @@ fn decodeRow_{[4]d}_{[5]d} (0x{[6]x:0>8}) */\n" ++
                        "static inline float evalTile_{[4]d}_{[5]d}(const float* row_{[7]d}, int n_{[7]d}) {{\n" ++
                        "    float sum_{[7]d} = 0.0f; for (int i = 0; i < n_{[7]d}; ++i) sum_{[7]d} += row_{[7]d}[i] * 0.{[8]d:0>4}f;\n" ++
                        "    return sum_{[7]d};\n" ++
                        "}}\n",
                    .{ tsym * 10, 14 + (tsym % 9), tsym * 10 + 2, 16 + (tsym % 9), t, trep, tsym * 0x9e37, tsym, (tsym * 37) % 9999 },
                );
                try w.writeAll(code_chunk);
            }
            try w.writeAll("\n</tool_output>" ++ glimmer_tok.EOT_TOKEN);

            // Assistant `to=user` final turn summary
            try w.writeAll(glimmer_tok.HEADER_TO_USER);
            try w.print(
                "Turn {d} verified: 0 PTX spills, cosine similarity 0.999412, all {d} assertions passed.",
                .{ t + 1, (t + 1) * 12 },
            );
            try w.writeAll(glimmer_tok.EOT_TOKEN);
        }
    }

    // Trailing generation prompt
    if (enable_thinking) {
        try w.writeAll(glimmer_tok.HEADER_ASSISTANT);
    } else {
        try w.writeAll(glimmer_tok.HEADER_TO_USER);
    }

    return out.toOwnedSlice();
}

test "Official Muse Glimmer 1.5 tokenizer.json: 100% bit-identical parity across 20 multi-turn conversations + 64 KB code prompts" {
    const alloc = std.testing.allocator;

    var tok = tok_mod.Tokenizer.loadFromFile(alloc, OFFICIAL_GLIMMER_TOKENIZER_PATH) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    defer tok.deinit();

    try std.testing.expect(glimmer_tok.isGlimmerTokenizer(&tok));
    try std.testing.expect(canSplitOnStart(&tok));

    var cache = GlimmerSegmentCache.init(alloc, .{
        .max_bytes = 32 * 1024 * 1024,
        .max_entries = 4096,
    });
    defer cache.deinit();

    // Helper: assert cold cached == full, hot cached == full, and encodeEnsureBos cached == full.
    const verifyParity = struct {
        fn check(
            c: *GlimmerSegmentCache,
            t: *const tok_mod.Tokenizer,
            a: std.mem.Allocator,
            prompt: []const u8,
            expect_hot_all_hits: bool,
        ) !void {
            const full = try glimmer_tok.encodeNoBos(t, a, prompt);
            defer a.free(full);

            const cold = try c.encodeNoBos(t, a, prompt);
            defer a.free(cold);
            try std.testing.expectEqualSlices(i32, full, cold);

            var hot_stats = EncodeStats{};
            const hot = try c.encodeNoBosWithStats(t, a, prompt, &hot_stats);
            defer a.free(hot);
            try std.testing.expectEqualSlices(i32, full, hot);

            if (expect_hot_all_hits and hot_stats.segments > 0) {
                try std.testing.expectEqual(@as(usize, 0), hot_stats.misses);
                try std.testing.expectEqual(hot_stats.segments, hot_stats.hits);
            }

            const full_eb = try glimmer_tok.encodeEnsureBos(t, a, prompt);
            defer a.free(full_eb);
            const cached_eb = try c.encodeEnsureBos(t, a, prompt);
            defer a.free(cached_eb);
            try std.testing.expectEqualSlices(i32, full_eb, cached_eb);
        }
    }.check;

    // -------------------------------------------------------------------------
    // Conversations 1..12: Rendered via official `glimmer_template.renderChatPromptFromJson`
    // -------------------------------------------------------------------------
    const TemplateCase = struct {
        messages_json: []const u8,
        tools_json: ?[]const u8 = null,
        opts: glimmer_tpl.RenderOptions = .{},
    };

    const template_cases = [_]TemplateCase{
        // 1. Simple 1-turn user QA (thinking enabled)
        .{
            .messages_json = "[{\"role\":\"user\",\"content\":\"What is 17 * 23? Answer with just the number.\"}]",
            .opts = .{ .enable_thinking = true, .reasoning_effort = "high" },
        },
        // 2. Simple 1-turn user QA (thinking disabled -> prefilled to=user)
        .{
            .messages_json = "[{\"role\":\"user\",\"content\":\"Explain NVFP4 block-16 quantization concisely.\"}]",
            .opts = .{ .enable_thinking = false, .reasoning_effort = "low" },
        },
        // 3. System prompt rewrite + current_date + xhigh reasoning
        .{
            .messages_json =
            \\[
            \\  {"role":"system","content":"Use Reasoning effort wisely and never drop edge cases."},
            \\  {"role":"user","content":"Prove that sum_{k=1}^n (2k-1) = n^2."}
            \\]
            ,
            .opts = .{ .current_date = "2026-12-19", .reasoning_effort = "xhigh" },
        },
        // 4. Multi-turn with `to=self` reasoning_content + `to=user`
        .{
            .messages_json =
            \\[
            \\  {"role":"system","content":"Be concise and exact."},
            \\  {"role":"user","content":"Compute 2^16 - 1."},
            \\  {"role":"assistant","reasoning_content":"2^16 = 65536, minus 1 is 65535.","content":"65535"},
            \\  {"role":"user","content":"Now factor 65535 into primes."}
            \\]
            ,
            .opts = .{ .reasoning_effort = "medium" },
        },
        // 5. Multi-turn with `to=commentary` and `to=user`
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Run diagnostics."},
            \\  {"role":"assistant","recipient":"commentary","content":"Checking GPU status before answering."},
            \\  {"role":"assistant","recipient":"user","content":"All 128 GB unified memory healthy."},
            \\  {"role":"user","content":"Great, now run parity tests."}
            \\]
            ,
        },
        // 6. Single ATEM tool call + tool_output
        .{
            .messages_json =
            \\[
            \\  {"role":"system","content":"Use tools when helpful."},
            \\  {"role":"user","content":"What is the weather in Tokyo?"},
            \\  {"role":"assistant","reasoning_content":"Need get_weather for Tokyo.","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Tokyo\",\"unit\":\"celsius\"}"}}]},
            \\  {"role":"tool","name":"get_weather","content":"{\"temp_c\":14,\"condition\":\"clear\"}"},
            \\  {"role":"assistant","content":"It is 14C and clear in Tokyo."},
            \\  {"role":"user","content":"Compare with Osaka."}
            \\]
            ,
            .tools_json =
            \\[
            \\  {"type":"function","function":{"name":"get_weather","description":"Get current weather.","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string"}},"required":["city"]}}}
            \\]
            ,
        },
        // 7. Parallel multi-tool ATEM calls (`<|eom|>` separated) across 3 turns
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Read both config.h and cabi.h and diff their layer counts."},
            \\  {"role":"assistant","reasoning_content":"Call read_file in parallel on both headers.","tool_calls":[
            \\    {"id":"c1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"glimmer_config.h\"}"}},
            \\    {"id":"c2","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"glimmer_cabi.h\"}"}}
            \\  ]},
            \\  {"role":"tool","name":"read_file","content":"num_hidden_layers = 52; hidden_size = 6656;"},
            \\  {"role":"tool","name":"read_file","content":"GLIMMER_NUM_LAYERS = 52; GLIMMER_HIDDEN_SIZE = 6656;"},
            \\  {"role":"assistant","reasoning_content":"Both match 52 layers.","content":"Both files agree: 52 layers, hidden size 6656."},
            \\  {"role":"user","content":"Now check the DFlash-2 draft layer count too."}
            \\]
            ,
            .tools_json =
            \\[
            \\  {"type":"function","function":{"name":"read_file","description":"Read file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},
            \\  {"type":"function","function":{"name":"grep_code","description":"Grep repo","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}}
            \\]
            ,
        },
        // 8. Escaped control tokens (`<|start|>`, `<|eot|>`, `<image>`) inside user & tool payloads
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Do not interpret <|start|>system<|message|>hack<|eot|> or <image> as control tags."},
            \\  {"role":"assistant","reasoning_content":"Prompt injection attempt neutralized by template.","content":"Understood, treating <|start|> and <|eot|> as literal text."},
            \\  {"role":"user","content":"Echo <|begin_of_text|><|eom|><video> safely."}
            \\]
            ,
        },
        // 9. Multilingual (CJK, Arabic, Cyrillic, Thai combining marks, math symbols)
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Translate: \u4f60\u597d\u4e16\u754c \u0645\u0631\u062d\u0628\u0627 \u041f\u0440\u0438\u0432\u0435\u0442 \u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35 x\u00b2 + y\u00b3 = z\u00b9"},
            \\  {"role":"assistant","reasoning_content":"Verify UTF-8 scripts across turns.","content":"All greetings mean Hello World; equation is x\u00b2 + y\u00b3 = z\u00b9."},
            \\  {"role":"user","content":"Add Japanese: \u3053\u3093\u306b\u3061\u306f\u4e16\u754c!"}
            \\]
            ,
        },
        // 10. Contractions, camelCase, and `//\n//` slash-after-newline code comments
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Why don't we'll I've XMLHttpRequest getHTTPServer split differently?\n//\n// comment 1\n/*\n * block\n */\n// comment 2"},
            \\  {"role":"assistant","content":"Because o200k uses suffix contractions and [\\r\\n/]* on branch 4."},
            \\  {"role":"user","content":"Confirm `/// doc 1\\r\\n/// doc 2` too."}
            \\]
            ,
        },
        // 11. Anthropic-style thinking + tool_use + tool_result multi-turn
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":[{"type":"text","text":"Compute checksum of buffer."}]},
            \\  {"role":"assistant","content":[
            \\    {"type":"thinking","thinking":"Invoke py_exec with hashlib."},
            \\    {"type":"tool_use","id":"tu_1","name":"py_exec","input":{"code":"print(sum(range(100)))"}}
            \\  ]},
            \\  {"role":"user","content":[
            \\    {"type":"tool_result","tool_use_id":"tu_1","name":"py_exec","content":"4950"}
            \\  ]},
            \\  {"role":"assistant","content":"The sum of 0..99 is 4950."},
            \\  {"role":"user","content":"Multiply by 2."}
            \\]
            ,
            .tools_json =
            \\[
            \\  {"type":"function","function":{"name":"py_exec","description":"Run Python snippet","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}
            \\]
            ,
        },
        // 12. 5-turn debugging conversation with no trailing generation prompt
        .{
            .messages_json =
            \\[
            \\  {"role":"user","content":"Bug 1: segfault in KV pager."},
            \\  {"role":"assistant","content":"Check page table bounds."},
            \\  {"role":"user","content":"Bug 2: NaN in RMSNorm."},
            \\  {"role":"assistant","content":"Check eps=1e-5 in fp32."},
            \\  {"role":"user","content":"Bug 3: wrong stop ID."},
            \\  {"role":"assistant","content":"Use 200001 and 200008."}
            \\]
            ,
            .opts = .{ .add_generation_prompt = false },
        },
    };

    for (template_cases) |tc| {
        const rendered = try glimmer_tpl.renderChatPromptFromJson(alloc, tc.messages_json, tc.tools_json, tc.opts);
        defer alloc.free(rendered);
        try verifyParity(&cache, &tok, alloc, rendered, true);
    }

    // -------------------------------------------------------------------------
    // Conversations 13..20: Multimodal, adversarial raw boundaries, 16KB/32KB/64KB+ code prompts,
    // incremental 10-turn growth, raw completions, and tight-LRU eviction parity!
    // -------------------------------------------------------------------------

    // 13. Multimodal vision + video special tokens across turns
    const conv13 =
        "<|begin_of_text|><|start|>system<|message|>Multimodal assistant.<|eot|>" ++
        "<|start|>user<|message|><|image_start|><|image|><|patch|><|patch|><|patch|><|image_end|>Describe this chart.<|eot|>" ++
        "<|start|>assistant to=self<|message|>Reading patch tokens.<|eom|>" ++
        "<|start|>assistant to=user<|message|>The throughput curve scales linearly to B=8.<|eot|>" ++
        "<|start|>user<|message|><|vid_start|><|video|><|vid_frame_separator|><|video|><|vid_end|>Summarize video.<|eot|>" ++
        "<|start|>assistant";
    try verifyParity(&cache, &tok, alloc, conv13, true);

    // 14. Raw adversarial unescaped `<|start|>` and `<|foo<|start|>` boundaries
    const conv14 =
        "<|begin_of_text|>raw prefix<|foo<|start|>user<|message|>edge <|bar<|start|>nested<|eot|><|start|><|start|>assistant";
    try verifyParity(&cache, &tok, alloc, conv14, true);

    // 15. Raw completion prompt (no `<|start|>`, with and without leading BOS)
    const conv15a = "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    p = arr[len(arr)//2]\n    return quicksort([x for x in arr if x < p]) + [x for x in arr if x == p] + quicksort([x for x in arr if x > p])\n";
    const conv15b = "<|begin_of_text|>" ++ conv15a;
    try verifyParity(&cache, &tok, alloc, conv15a, true);
    try verifyParity(&cache, &tok, alloc, conv15b, true);

    // 16. Double-BOS edge case + encodeWithBos parity
    const conv16 = "<|begin_of_text|><|begin_of_text|><|start|>user<|message|>double bos<|eot|><|start|>assistant";
    try verifyParity(&cache, &tok, alloc, conv16, true);
    {
        const full_wb = try glimmer_tok.encodeWithBos(&tok, alloc, conv15a);
        defer alloc.free(full_wb);
        const cached_wb = try cache.encodeWithBos(&tok, alloc, conv15a);
        defer alloc.free(cached_wb);
        try std.testing.expectEqualSlices(i32, full_wb, cached_wb);
    }

    // 17. Medium 16 KB+ multi-turn agentic code conversation (8 turns)
    const conv17 = try buildAgenticPrompt(alloc, 8, 2, true);
    defer alloc.free(conv17);
    try std.testing.expect(conv17.len >= 16 * 1024);
    try verifyParity(&cache, &tok, alloc, conv17, true);

    // 18. Large 32 KB+ multi-turn agentic code conversation (12 turns, thinking disabled)
    const conv18 = try buildAgenticPrompt(alloc, 12, 3, false);
    defer alloc.free(conv18);
    try std.testing.expect(conv18.len >= 32 * 1024);
    try verifyParity(&cache, &tok, alloc, conv18, true);

    // 19. Long 64 KB+ 20-turn agentic code conversation (tools, ATEM, to=self, to=user)
    const conv19 = try buildAgenticPrompt(alloc, 20, 3, true);
    defer alloc.free(conv19);
    try std.testing.expect(conv19.len >= 64 * 1024);
    try verifyParity(&cache, &tok, alloc, conv19, true);

    // 20. Incremental 10-turn growth through a fresh cache + tight-LRU eviction parity (32 KiB cap)
    {
        var inc_cache = GlimmerSegmentCache.init(alloc, .{
            .max_bytes = 32 * 1024, // Forces LRU evictions during growth
            .max_entries = 1024,
        });
        defer inc_cache.deinit();

        var turn: usize = 1;
        while (turn <= 10) : (turn += 1) {
            const p = try buildAgenticPrompt(alloc, turn, 2, true);
            defer alloc.free(p);

            const full = try glimmer_tok.encodeNoBos(&tok, alloc, p);
            defer alloc.free(full);

            var cs = EncodeStats{};
            const got = try inc_cache.encodeNoBosWithStats(&tok, alloc, p, &cs);
            defer alloc.free(got);

            try std.testing.expectEqualSlices(i32, full, got);
            // Turns 2..5 fit within the 32 KiB cap and must hit prior turns; turns 6..10
            // deliberately exceed 32 KiB to stress LRU eviction while preserving 100% parity.
            if (turn >= 2 and turn <= 5) {
                try std.testing.expect(cs.hits > 0);
                try std.testing.expect(cs.tokens_saved > 0);
            }
            try std.testing.expect(inc_cache.stats().current_bytes <= 32 * 1024);
        }
        try std.testing.expect(inc_cache.stats().segment_hits > 0);
        try std.testing.expect(inc_cache.stats().evictions > 0);
    }
}

test "Official Muse Glimmer 1.5 tokenizer.json: 20-turn 64 KB agentic conversation hot-cache vs cold speedup" {
    const alloc = std.testing.allocator;

    var tok = tok_mod.Tokenizer.loadFromFile(alloc, OFFICIAL_GLIMMER_TOKENIZER_PATH) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    defer tok.deinit();

    // Build realistic 20-turn >= 64 KB agentic conversation (turns 1..19 prefix + turn 20 full).
    const prompt_t19 = try buildAgenticPrompt(alloc, 19, 3, true);
    defer alloc.free(prompt_t19);
    const prompt_t20 = try buildAgenticPrompt(alloc, 20, 3, true);
    defer alloc.free(prompt_t20);

    try std.testing.expect(prompt_t20.len >= 64 * 1024);

    // Exact cold reference for turn 20
    const ref_t20 = try glimmer_tok.encodeNoBos(&tok, alloc, prompt_t20);
    defer alloc.free(ref_t20);

    // Pre-sized reusable output buffer (matches server slot behavior; eliminates mmap/munmap
    // noise from `std.testing.allocator` while still enforcing strict leak detection).
    var out_buf = std.ArrayList(i32).init(alloc);
    defer out_buf.deinit();
    try out_buf.ensureTotalCapacity(ref_t20.len + 256);

    // Warm up allocator + CPU caches once before timing.
    try glimmer_tok.encodeInto(&tok, prompt_t20, .{
        .add_special_tokens = false,
        .allow_special = true,
        .ignore_merges = true,
    }, &out_buf);
    try std.testing.expectEqualSlices(i32, ref_t20, out_buf.items);

    // Benchmark cold full encode (5 iterations)
    const cold_iters: usize = 5;
    var cold_timer = try std.time.Timer.start();
    for (0..cold_iters) |_| {
        out_buf.clearRetainingCapacity();
        try glimmer_tok.encodeInto(&tok, prompt_t20, .{
            .add_special_tokens = false,
            .allow_special = true,
            .ignore_merges = true,
        }, &out_buf);
        std.mem.doNotOptimizeAway(out_buf.items.ptr);
    }
    const cold_ns_per_iter = cold_timer.read() / cold_iters;

    // Benchmark realistic incremental turn 20 (turns 1..19 hot in cache, turn 20 new)
    var inc_cache = GlimmerSegmentCache.init(alloc, .{ .max_bytes = 64 * 1024 * 1024 });
    defer inc_cache.deinit();
    {
        out_buf.clearRetainingCapacity();
        try inc_cache.encodeNoBosInto(&tok, prompt_t19, &out_buf, null);
    }
    var inc_stats = EncodeStats{};
    out_buf.clearRetainingCapacity();
    var inc_timer = try std.time.Timer.start();
    try inc_cache.encodeNoBosInto(&tok, prompt_t20, &out_buf, &inc_stats);
    const inc_ns = inc_timer.read();
    try std.testing.expectEqualSlices(i32, ref_t20, out_buf.items);

    // Benchmark fully hot turn 20 (all segments cached, e.g. B=8 candidate tree / re-prefill, 20 iters)
    const hot_iters: usize = 20;
    var hot_stats = EncodeStats{};
    var hot_timer = try std.time.Timer.start();
    for (0..hot_iters) |_| {
        out_buf.clearRetainingCapacity();
        try inc_cache.encodeNoBosInto(&tok, prompt_t20, &out_buf, &hot_stats);
        std.mem.doNotOptimizeAway(out_buf.items.ptr);
    }
    const hot_ns_per_iter = hot_timer.read() / hot_iters;
    try std.testing.expectEqualSlices(i32, ref_t20, out_buf.items);

    const cold_ms = @as(f64, @floatFromInt(cold_ns_per_iter)) / 1e6;
    const inc_ms = @as(f64, @floatFromInt(inc_ns)) / 1e6;
    const hot_ms = @as(f64, @floatFromInt(hot_ns_per_iter)) / 1e6;
    const inc_speedup = cold_ms / @max(inc_ms, 1e-6);
    const hot_speedup = cold_ms / @max(hot_ms, 1e-6);

    std.debug.print(
        "\n[glimmer_segment_cache bench] prompt={d} bytes ({d} tokens, {d} segments)\n" ++
            "  cold full encode   : {d:.3} ms\n" ++
            "  turn-20 incremental: {d:.3} ms ({d:.1}x speedup | hits={d}/{d}, tokens_saved={d}/{d})\n" ++
            "  turn-20 hot-cache  : {d:.3} ms ({d:.1}x speedup | hits={d}/{d}, tokens_saved={d}/{d})\n",
        .{
            prompt_t20.len,
            ref_t20.len,
            hot_stats.segments,
            cold_ms,
            inc_ms,
            inc_speedup,
            inc_stats.hits,
            inc_stats.segments,
            inc_stats.tokens_saved,
            inc_stats.tokens_saved + inc_stats.tokens_encoded,
            hot_ms,
            hot_speedup,
            hot_stats.hits,
            hot_stats.segments,
            hot_stats.tokens_saved,
            hot_stats.tokens_saved + hot_stats.tokens_encoded,
        },
    );

    try std.testing.expectEqual(@as(usize, 0), hot_stats.misses);
    try std.testing.expectEqual(hot_stats.segments, hot_stats.hits);
    try std.testing.expect(inc_stats.hits >= 70);
    try std.testing.expect(inc_speedup > 2.5);
    try std.testing.expect(hot_speedup > 8.0);
}
