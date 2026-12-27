// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// grammar_regex.zig — Pure-Zig Byte-Level Regex NFA -> Lazy DFA Engine
//                     + Shared First-Byte CSR TokenVocabView & Mask Cache
// =============================================================================
// Compiles standard regex syntax into a UTF-8-safe byte-level Thompson NFA and
// evaluates it via an on-demand memoized Lazy DFA bounded by `MAX_DFA_STATES`.
// Provides O(1) cursor cloning (`u32` state ID), exact first-byte projection,
// and fast CSR-filtered vocabulary bitmask construction with a bounded LRU cache.

const std = @import("std");

pub const MAX_DFA_STATES: u32 = 16384;
pub const MAX_NFA_STATES: usize = 32768;
pub const MAX_NFA_POOL_U32: usize = 2_000_000;
pub const MAX_INTERSECTION_STATES: usize = 2048;
pub const MAX_INTERSECTION_EDGES: usize = 65_536;
pub const MAX_PARSE_DEPTH: usize = 64;
pub const MAX_REPEAT_BOUND: u32 = 1024;
pub const MAX_PATTERN_BYTES: usize = 64 * 1024;
pub const MASK_CACHE_CAPACITY: usize = 256;
pub const SHARED_MASK_CACHE_CAPACITY: usize = 512;
pub const MASK_WYHASH_SEED: u64 = 0x517C_C1B7_2722_0A95;

pub const PURE_CLASS_JSON_PLAIN: u8 = 1 << 0;
pub const PURE_CLASS_DIGITS: u8 = 1 << 1;
pub const PURE_CLASS_IDENT: u8 = 1 << 2;
pub const PURE_CLASS_WS: u8 = 1 << 3;
const PURE_CLASS_ALL: u8 = PURE_CLASS_JSON_PLAIN | PURE_CLASS_DIGITS | PURE_CLASS_IDENT | PURE_CLASS_WS;

pub const DEAD_STATE: u32 = std.math.maxInt(u32);
const UNCOMPUTED_STATE: u32 = std.math.maxInt(u32) - 1;
const SELF_LOOP_UNCOMPUTED: u8 = 0xFF;

pub const RegexError = error{
    InvalidRegex,
    RegexTooLarge,
    RegexStateLimitExceeded,
    RegexTooComplex,
    OutOfMemory,
};

// =============================================================================
// 1. Shared Bitmask & First-Byte CSR TokenVocabView
// =============================================================================

pub inline fn setMaskBit(words: []u32, tid: usize) void {
    const w_idx = tid >> 5;
    if (w_idx < words.len) {
        words[w_idx] |= (@as(u32, 1) << @as(u5, @intCast(tid & 31)));
    }
}

pub inline fn getMaskBit(words: []const u32, tid: usize) bool {
    const w_idx = tid >> 5;
    if (w_idx >= words.len) return false;
    return ((words[w_idx] >> @as(u5, @intCast(tid & 31))) & 1) != 0;
}

pub inline fn countMaskBits(words: []const u32) usize {
    var total: usize = 0;
    for (words) |w| total += @popCount(w);
    return total;
}

pub inline fn clearPaddingBits(vocab_size: usize, words: []u32) void {
    const n_words = (vocab_size + 31) / 32;
    if (n_words == 0 or words.len < n_words) return;
    const rem: usize = vocab_size & 31;
    if (rem != 0) {
        const mask: u32 = (@as(u32, 1) << @as(u5, @intCast(rem))) - 1;
        words[n_words - 1] &= mask;
    }
}

pub fn isAllOnesMask(vocab_size: usize, words: []const u32) bool {
    if (vocab_size == 0) return true;
    const n_words = (vocab_size + 31) / 32;
    if (words.len < n_words) return false;
    const full_words = vocab_size >> 5;
    for (0..full_words) |i| {
        if (words[i] != 0xFFFF_FFFF) return false;
    }
    const rem: usize = vocab_size & 31;
    if (rem != 0) {
        const expected: u32 = (@as(u32, 1) << @as(u5, @intCast(rem))) - 1;
        if ((words[full_words] & expected) != expected) return false;
    }
    return true;
}

/// Shared read-only vocabulary view with first-byte CSR indexing.
/// Built once per model and shared across all slots and grammar engines.
pub const TokenVocabView = struct {
    vocab_size: usize,
    tok_count: usize,
    bitmap_words: usize,
    eos_ids: []const u32,
    bytes_arena: []const u8,
    tok_off: []const u32,
    tok_len: []const u16,
    tok_is_text: []const bool,
    fb_offsets: [257]u32,
    fb_tokens: []const u32,

    // Precomputed pure-ASCII class bitmasks for self-loop fast-accept projection
    json_plain_ascii_mask: []const u32 = &.{},
    ascii_digits_mask: []const u32 = &.{},
    ascii_ident_mask: []const u32 = &.{},
    ascii_ws_mask: []const u32 = &.{},
    tok_pure_class: []const u8 = &.{},
    has_pure_masks: bool = false,

    // Ownership flags for safe teardown regardless of construction path
    owns_bytes_table: bool = false,
    owns_is_text: bool = false,
    owns_csr: bool = false,
    owns_eos: bool = false,
    owns_pure_masks: bool = false,

    /// Zero-copy borrow from an already-built CSR vocab index (e.g. `VocabGrammarIndex`).
    pub fn fromBorrowedCsr(
        vocab_size: usize,
        eos_ids: []const u32,
        bytes_arena: []const u8,
        tok_off: []const u32,
        tok_len: []const u16,
        tok_is_text: []const bool,
        fb_offsets: [257]u32,
        fb_tokens: []const u32,
    ) TokenVocabView {
        const tok_count = @min(@min(tok_off.len, tok_len.len), tok_is_text.len);
        const eff_vocab = @max(vocab_size, tok_count);
        return .{
            .vocab_size = eff_vocab,
            .tok_count = tok_count,
            .bitmap_words = (eff_vocab + 31) / 32,
            .eos_ids = eos_ids,
            .bytes_arena = bytes_arena,
            .tok_off = tok_off,
            .tok_len = tok_len,
            .tok_is_text = tok_is_text,
            .fb_offsets = fb_offsets,
            .fb_tokens = fb_tokens,
        };
    }

    /// Borrows flat decoded tables (e.g. `VocabPreclassifier`) and builds only the
    /// compact first-byte CSR + `tok_is_text` + copied `eos_ids`.
    pub fn initFromFlatTable(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        eos_ids: []const u32,
        bytes_arena: []const u8,
        tok_off: []const u32,
        tok_len: []const u16,
        is_special: []const bool,
    ) !TokenVocabView {
        const tok_count = @min(@min(tok_off.len, tok_len.len), is_special.len);
        const eff_vocab = @max(vocab_size, tok_count);

        const eos_copy = try allocator.dupe(u32, eos_ids);
        var transferred = false;
        errdefer if (!transferred) allocator.free(eos_copy);

        const tok_is_text = try allocator.alloc(bool, tok_count);
        errdefer if (!transferred) allocator.free(tok_is_text);

        var fb_counts: [256]u32 = [_]u32{0} ** 256;
        for (0..tok_count) |tid| {
            var is_eos = false;
            for (eos_copy) |eid| {
                if (eid == tid) {
                    is_eos = true;
                    break;
                }
            }
            const len = tok_len[tid];
            const off = tok_off[tid];
            const valid = (!is_special[tid]) and (!is_eos) and len > 0 and len != std.math.maxInt(u16) and
                (@as(usize, off) + @as(usize, len) <= bytes_arena.len);
            tok_is_text[tid] = valid;
            if (valid) {
                fb_counts[bytes_arena[off]] += 1;
            }
        }

        var fb_offsets: [257]u32 = undefined;
        var sum: u32 = 0;
        for (0..256) |b| {
            fb_offsets[b] = sum;
            sum += fb_counts[b];
        }
        fb_offsets[256] = sum;

        const fb_tokens = try allocator.alloc(u32, sum);
        errdefer if (!transferred) allocator.free(fb_tokens);

        var cursor = fb_offsets;
        for (0..tok_count) |tid| {
            if (!tok_is_text[tid]) continue;
            const b0 = bytes_arena[tok_off[tid]];
            const dst = cursor[b0];
            fb_tokens[dst] = @intCast(tid);
            cursor[b0] = dst + 1;
        }

        var view = TokenVocabView{
            .vocab_size = eff_vocab,
            .tok_count = tok_count,
            .bitmap_words = (eff_vocab + 31) / 32,
            .eos_ids = eos_copy,
            .bytes_arena = bytes_arena,
            .tok_off = tok_off,
            .tok_len = tok_len,
            .tok_is_text = tok_is_text,
            .fb_offsets = fb_offsets,
            .fb_tokens = fb_tokens,
            .owns_bytes_table = false,
            .owns_is_text = true,
            .owns_csr = true,
            .owns_eos = true,
        };
        transferred = true;
        errdefer view.deinit(allocator);
        try view.initPrecomputedMasks(allocator);
        return view;
    }

    /// Builds a self-owning `TokenVocabView` directly from decoded token byte slices.
    pub fn initFromSlices(
        allocator: std.mem.Allocator,
        vocab_size: usize,
        token_slices: []const []const u8,
        special_flags: ?[]const bool,
        eos_ids: []const u32,
    ) !TokenVocabView {
        const tok_count = token_slices.len;
        const eff_vocab = @max(vocab_size, tok_count);

        var transferred = false;
        const eos_copy = try allocator.dupe(u32, eos_ids);
        errdefer if (!transferred) allocator.free(eos_copy);

        const tok_off = try allocator.alloc(u32, tok_count);
        errdefer if (!transferred) allocator.free(tok_off);
        const tok_len = try allocator.alloc(u16, tok_count);
        errdefer if (!transferred) allocator.free(tok_len);
        const tok_is_text = try allocator.alloc(bool, tok_count);
        errdefer if (!transferred) allocator.free(tok_is_text);

        var arena = std.ArrayListUnmanaged(u8){};
        errdefer if (!transferred) arena.deinit(allocator);

        var fb_counts: [256]u32 = [_]u32{0} ** 256;
        for (token_slices, 0..) |s, tid| {
            const is_spec = if (special_flags) |sf| (tid < sf.len and sf[tid]) else false;
            var is_eos = false;
            for (eos_copy) |eid| {
                if (eid == tid) {
                    is_eos = true;
                    break;
                }
            }
            if (is_spec or is_eos or s.len == 0 or s.len >= std.math.maxInt(u16)) {
                tok_off[tid] = 0;
                tok_len[tid] = 0;
                tok_is_text[tid] = false;
                continue;
            }
            tok_off[tid] = @intCast(arena.items.len);
            tok_len[tid] = @intCast(s.len);
            tok_is_text[tid] = true;
            try arena.appendSlice(allocator, s);
            fb_counts[s[0]] += 1;
        }

        const owned_arena = try arena.toOwnedSlice(allocator);
        errdefer if (!transferred) allocator.free(owned_arena);

        var fb_offsets: [257]u32 = undefined;
        var sum: u32 = 0;
        for (0..256) |b| {
            fb_offsets[b] = sum;
            sum += fb_counts[b];
        }
        fb_offsets[256] = sum;

        const fb_tokens = try allocator.alloc(u32, sum);
        errdefer if (!transferred) allocator.free(fb_tokens);

        var cursor = fb_offsets;
        for (0..tok_count) |tid| {
            if (!tok_is_text[tid]) continue;
            const b0 = owned_arena[tok_off[tid]];
            const dst = cursor[b0];
            fb_tokens[dst] = @intCast(tid);
            cursor[b0] = dst + 1;
        }

        var view = TokenVocabView{
            .vocab_size = eff_vocab,
            .tok_count = tok_count,
            .bitmap_words = (eff_vocab + 31) / 32,
            .eos_ids = eos_copy,
            .bytes_arena = owned_arena,
            .tok_off = tok_off,
            .tok_len = tok_len,
            .tok_is_text = tok_is_text,
            .fb_offsets = fb_offsets,
            .fb_tokens = fb_tokens,
            .owns_bytes_table = true,
            .owns_is_text = true,
            .owns_csr = true,
            .owns_eos = true,
        };
        transferred = true;
        errdefer view.deinit(allocator);
        try view.initPrecomputedMasks(allocator);
        return view;
    }

    /// Precomputes compact pure-ASCII class bitmasks (`json_plain_ascii`,
    /// `ascii_digits`, `ascii_ident`, `ascii_ws`) and per-token class flags.
    /// Automatically called by `initFromSlices` and `initFromFlatTable`; safe
    /// to call optionally on views created via `fromBorrowedCsr`. Idempotent.
    pub fn initPrecomputedMasks(self: *TokenVocabView, allocator: std.mem.Allocator) !void {
        if (self.has_pure_masks) return;
        const bw = self.bitmap_words;
        const jp = try allocator.alloc(u32, bw);
        errdefer allocator.free(jp);
        const dg = try allocator.alloc(u32, bw);
        errdefer allocator.free(dg);
        const id = try allocator.alloc(u32, bw);
        errdefer allocator.free(id);
        const ws = try allocator.alloc(u32, bw);
        errdefer allocator.free(ws);
        const cls = try allocator.alloc(u8, self.tok_count);
        errdefer allocator.free(cls);

        @memset(jp, 0);
        @memset(dg, 0);
        @memset(id, 0);
        @memset(ws, 0);
        @memset(cls, 0);

        for (0..self.tok_count) |tid| {
            if (!self.tok_is_text[tid]) continue;
            const bytes = self.tokenBytes(tid);
            if (bytes.len == 0) continue;
            var acc: u8 = PURE_CLASS_ALL;
            for (bytes) |b| {
                acc &= bytePureClassBits(b);
                if (acc == 0) break;
            }
            cls[tid] = acc;
            if (acc != 0) {
                if ((acc & PURE_CLASS_JSON_PLAIN) != 0) setMaskBit(jp, tid);
                if ((acc & PURE_CLASS_DIGITS) != 0) setMaskBit(dg, tid);
                if ((acc & PURE_CLASS_IDENT) != 0) setMaskBit(id, tid);
                if ((acc & PURE_CLASS_WS) != 0) setMaskBit(ws, tid);
            }
        }

        clearPaddingBits(self.vocab_size, jp);
        clearPaddingBits(self.vocab_size, dg);
        clearPaddingBits(self.vocab_size, id);
        clearPaddingBits(self.vocab_size, ws);

        self.json_plain_ascii_mask = jp;
        self.ascii_digits_mask = dg;
        self.ascii_ident_mask = id;
        self.ascii_ws_mask = ws;
        self.tok_pure_class = cls;
        self.has_pure_masks = true;
        self.owns_pure_masks = true;
    }

    pub fn deinit(self: *TokenVocabView, allocator: std.mem.Allocator) void {
        if (self.owns_pure_masks) {
            allocator.free(self.json_plain_ascii_mask);
            allocator.free(self.ascii_digits_mask);
            allocator.free(self.ascii_ident_mask);
            allocator.free(self.ascii_ws_mask);
            allocator.free(self.tok_pure_class);
            self.json_plain_ascii_mask = &.{};
            self.ascii_digits_mask = &.{};
            self.ascii_ident_mask = &.{};
            self.ascii_ws_mask = &.{};
            self.tok_pure_class = &.{};
            self.has_pure_masks = false;
            self.owns_pure_masks = false;
        }
        if (self.owns_bytes_table) {
            allocator.free(self.bytes_arena);
            allocator.free(self.tok_off);
            allocator.free(self.tok_len);
        }
        if (self.owns_is_text) {
            allocator.free(self.tok_is_text);
        }
        if (self.owns_csr) {
            allocator.free(self.fb_tokens);
        }
        if (self.owns_eos) {
            allocator.free(self.eos_ids);
        }
    }

    pub inline fn isTextToken(self: *const TokenVocabView, tid: usize) bool {
        return tid < self.tok_count and self.tok_is_text[tid];
    }

    pub inline fn tokenBytes(self: *const TokenVocabView, tid: usize) []const u8 {
        if (tid >= self.tok_count or !self.tok_is_text[tid]) return &.{};
        const off = self.tok_off[tid];
        const len = self.tok_len[tid];
        return self.bytes_arena[off .. off + len];
    }

    pub inline fn firstByteBucket(self: *const TokenVocabView, b: u8) []const u32 {
        return self.fb_tokens[self.fb_offsets[b]..self.fb_offsets[@as(usize, b) + 1]];
    }

    pub inline fn isEosToken(self: *const TokenVocabView, tid: u32) bool {
        for (self.eos_ids) |eid| {
            if (eid == tid) return true;
        }
        return false;
    }
};

pub inline fn bytePureClassBits(b: u8) u8 {
    var bits: u8 = 0;
    if (b >= 0x20 and b <= 0x7E and b != '"' and b != '\\') bits |= PURE_CLASS_JSON_PLAIN;
    if (b >= '0' and b <= '9') bits |= PURE_CLASS_DIGITS | PURE_CLASS_IDENT;
    if ((b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or b == '_') bits |= PURE_CLASS_IDENT;
    if (b == ' ' or b == '\t' or b == '\r' or b == '\n') bits |= PURE_CLASS_WS;
    return bits;
}

/// Initializes `out_words[0..vocab.bitmap_words]` with the union of precomputed
/// pure-ASCII class masks selected by `class_bits`, returning the exact bit count.
pub fn applyPureClassMasks(
    vocab: *const TokenVocabView,
    class_bits: u8,
    out_words: []u32,
) usize {
    const bw = vocab.bitmap_words;
    if (class_bits == 0 or !vocab.has_pure_masks) {
        @memset(out_words[0..bw], 0);
        return 0;
    }

    var initialized = false;
    if ((class_bits & PURE_CLASS_JSON_PLAIN) != 0) {
        @memcpy(out_words[0..bw], vocab.json_plain_ascii_mask[0..bw]);
        initialized = true;
    } else if ((class_bits & PURE_CLASS_IDENT) != 0) {
        @memcpy(out_words[0..bw], vocab.ascii_ident_mask[0..bw]);
        initialized = true;
    } else if ((class_bits & PURE_CLASS_DIGITS) != 0) {
        @memcpy(out_words[0..bw], vocab.ascii_digits_mask[0..bw]);
        initialized = true;
    }

    if ((class_bits & PURE_CLASS_WS) != 0) {
        if (!initialized) {
            @memcpy(out_words[0..bw], vocab.ascii_ws_mask[0..bw]);
            initialized = true;
        } else {
            const ws = vocab.ascii_ws_mask[0..bw];
            for (0..bw) |w| {
                out_words[w] |= ws[w];
            }
        }
    }

    if (!initialized) {
        @memset(out_words[0..bw], 0);
        return 0;
    }
    return countMaskBits(out_words[0..bw]);
}

// =============================================================================
// 2. Byte Set & Unicode Codepoint Interval Helpers
// =============================================================================

pub const ByteSet = struct {
    words: [4]u64 = .{ 0, 0, 0, 0 },

    pub inline fn set(self: *ByteSet, b: u8) void {
        self.words[b >> 6] |= (@as(u64, 1) << @as(u6, @intCast(b & 63)));
    }

    pub inline fn setRange(self: *ByteSet, lo: u8, hi: u8) void {
        var c: u16 = lo;
        while (c <= hi) : (c += 1) {
            self.set(@intCast(c));
        }
    }

    pub inline fn has(self: ByteSet, b: u8) bool {
        return ((self.words[b >> 6] >> @as(u6, @intCast(b & 63))) & 1) != 0;
    }

    pub inline fn isEmpty(self: ByteSet) bool {
        return (self.words[0] | self.words[1] | self.words[2] | self.words[3]) == 0;
    }

    pub inline fn unionWith(self: *ByteSet, other: ByteSet) void {
        self.words[0] |= other.words[0];
        self.words[1] |= other.words[1];
        self.words[2] |= other.words[2];
        self.words[3] |= other.words[3];
    }

    pub inline fn containsAll(self: ByteSet, subset: ByteSet) bool {
        return ((self.words[0] & subset.words[0]) == subset.words[0]) and
            ((self.words[1] & subset.words[1]) == subset.words[1]) and
            ((self.words[2] & subset.words[2]) == subset.words[2]) and
            ((self.words[3] & subset.words[3]) == subset.words[3]);
    }

    pub fn fillBools(self: ByteSet, out: *[256]bool) void {
        for (0..4) |wi| {
            var w = self.words[wi];
            const base = wi << 6;
            while (w != 0) {
                const tz: usize = @ctz(w);
                out[base + tz] = true;
                w &= w - 1;
            }
        }
    }
};

const CpRange = struct {
    lo: u21,
    hi: u21,
};

const CharClassSpec = struct {
    negated: bool = false,
    raw_bytes: ByteSet = .{},
    cp_ranges: std.ArrayListUnmanaged(CpRange) = .{},

    fn deinit(self: *CharClassSpec, allocator: std.mem.Allocator) void {
        self.cp_ranges.deinit(allocator);
    }

    fn addCpRange(self: *CharClassSpec, allocator: std.mem.Allocator, lo: u21, hi: u21) !void {
        if (lo > hi) return;
        try self.cp_ranges.append(allocator, .{ .lo = lo, .hi = hi });
    }

    fn addAsciiSet(self: *CharClassSpec, allocator: std.mem.Allocator, bs: ByteSet) !void {
        var i: usize = 0;
        while (i < 128) {
            if (!bs.has(@intCast(i))) {
                i += 1;
                continue;
            }
            const start = i;
            while (i < 128 and bs.has(@intCast(i))) : (i += 1) {}
            try self.addCpRange(allocator, @intCast(start), @intCast(i - 1));
        }
    }
};

fn asciiDigitSet() ByteSet {
    var bs = ByteSet{};
    bs.setRange('0', '9');
    return bs;
}

fn asciiWordSet() ByteSet {
    var bs = ByteSet{};
    bs.setRange('0', '9');
    bs.setRange('A', 'Z');
    bs.setRange('a', 'z');
    bs.set('_');
    return bs;
}

fn asciiSpaceSet() ByteSet {
    var bs = ByteSet{};
    bs.set(' ');
    bs.set('\t');
    bs.set('\n');
    bs.set('\r');
    bs.set(0x0B); // \v
    bs.set(0x0C); // \f
    return bs;
}

fn sortAndMergeCpRanges(allocator: std.mem.Allocator, input: []const CpRange) ![]CpRange {
    if (input.len == 0) return try allocator.alloc(CpRange, 0);
    const tmp = try allocator.dupe(CpRange, input);
    defer allocator.free(tmp);

    std.sort.pdq(CpRange, tmp, {}, struct {
        fn lessThan(_: void, a: CpRange, b: CpRange) bool {
            if (a.lo != b.lo) return a.lo < b.lo;
            return a.hi < b.hi;
        }
    }.lessThan);

    var merged = std.ArrayListUnmanaged(CpRange){};
    errdefer merged.deinit(allocator);

    for (tmp) |r| {
        // Clamp and split around UTF-16 surrogates 0xD800..0xDFFF
        const pieces = [_]CpRange{
            .{ .lo = r.lo, .hi = @min(r.hi, 0xD7FF) },
            .{ .lo = @max(r.lo, 0xE000), .hi = @min(r.hi, 0x10FFFF) },
        };
        for (pieces) |p| {
            if (p.lo > p.hi) continue;
            if (merged.items.len > 0) {
                const last = &merged.items[merged.items.len - 1];
                if (p.lo <= @as(u32, last.hi) + 1) {
                    if (p.hi > last.hi) last.hi = p.hi;
                    continue;
                }
            }
            try merged.append(allocator, p);
        }
    }
    return try merged.toOwnedSlice(allocator);
}

fn complementCpRanges(allocator: std.mem.Allocator, sorted_excluded: []const CpRange) ![]CpRange {
    var out = std.ArrayListUnmanaged(CpRange){};
    errdefer out.deinit(allocator);

    // Valid Unicode scalar ranges: [0x0000, 0xD7FF] and [0xE000, 0x10FFFF]
    const valid_spans = [_]CpRange{
        .{ .lo = 0x0000, .hi = 0xD7FF },
        .{ .lo = 0xE000, .hi = 0x10FFFF },
    };

    for (valid_spans) |span| {
        var cur: u32 = span.lo;
        const end_u32: u32 = span.hi;
        for (sorted_excluded) |ex| {
            if (ex.hi < cur) continue;
            if (ex.lo > end_u32) break;
            if (ex.lo > cur) {
                try out.append(allocator, .{ .lo = @intCast(cur), .hi = @intCast(ex.lo - 1) });
            }
            cur = @as(u32, ex.hi) + 1;
            if (cur > end_u32) break;
        }
        if (cur <= end_u32) {
            try out.append(allocator, .{ .lo = @intCast(cur), .hi = @intCast(end_u32) });
        }
    }
    return try out.toOwnedSlice(allocator);
}

// =============================================================================
// 3. Thompson Byte-Level NFA Representation & Builder
// =============================================================================

const NfaOp = enum(u8) {
    split, // epsilon to out0 and (optionally) out1
    byte_set, // consumes byte in `bytes`, transitions to out0
    anchor_start, // zero-width ^, transitions to out0 only at input pos 0
    anchor_end, // zero-width $, transitions to out0 only at end-of-input
    accept, // accepting state
};

const NfaState = struct {
    op: NfaOp,
    out0: u32 = DEAD_STATE,
    out1: u32 = DEAD_STATE,
    bytes: ByteSet = .{},
};

const Frag = struct {
    start: u32,
    end: u32,
};

const NfaBuilder = struct {
    allocator: std.mem.Allocator,
    states: std.ArrayListUnmanaged(NfaState) = .{},

    fn deinit(self: *NfaBuilder) void {
        self.states.deinit(self.allocator);
    }

    fn addState(self: *NfaBuilder, st: NfaState) RegexError!u32 {
        if (self.states.items.len >= MAX_NFA_STATES) return error.RegexTooComplex;
        const id: u32 = @intCast(self.states.items.len);
        try self.states.append(self.allocator, st);
        return id;
    }

    fn emptyFrag(self: *NfaBuilder) RegexError!Frag {
        const s = try self.addState(.{ .op = .split });
        return .{ .start = s, .end = s };
    }

    fn byteSetFrag(self: *NfaBuilder, bs: ByteSet) RegexError!Frag {
        if (bs.isEmpty()) {
            // Unsatisfiable fragment: dead node with no edges to end
            const s = try self.addState(.{ .op = .byte_set, .bytes = .{}, .out0 = DEAD_STATE });
            const e = try self.addState(.{ .op = .split });
            return .{ .start = s, .end = e };
        }
        const e = try self.addState(.{ .op = .split });
        const s = try self.addState(.{ .op = .byte_set, .bytes = bs, .out0 = e });
        return .{ .start = s, .end = e };
    }

    fn byteRangeFrag(self: *NfaBuilder, lo: u8, hi: u8) RegexError!Frag {
        var bs = ByteSet{};
        bs.setRange(lo, hi);
        return self.byteSetFrag(bs);
    }

    fn concatFrag(self: *NfaBuilder, a: Frag, b: Frag) Frag {
        self.states.items[a.end].out0 = b.start;
        return .{ .start = a.start, .end = b.end };
    }

    fn altFrag(self: *NfaBuilder, a: Frag, b: Frag) RegexError!Frag {
        const s = try self.addState(.{ .op = .split, .out0 = a.start, .out1 = b.start });
        const e = try self.addState(.{ .op = .split });
        self.states.items[a.end].out0 = e;
        self.states.items[b.end].out0 = e;
        return .{ .start = s, .end = e };
    }

    fn optFrag(self: *NfaBuilder, a: Frag) RegexError!Frag {
        const e = try self.addState(.{ .op = .split });
        const s = try self.addState(.{ .op = .split, .out0 = a.start, .out1 = e });
        self.states.items[a.end].out0 = e;
        return .{ .start = s, .end = e };
    }

    fn starFrag(self: *NfaBuilder, a: Frag) RegexError!Frag {
        const e = try self.addState(.{ .op = .split });
        const s = try self.addState(.{ .op = .split, .out0 = a.start, .out1 = e });
        self.states.items[a.end].out0 = s;
        return .{ .start = s, .end = e };
    }

    fn plusFrag(self: *NfaBuilder, a: Frag) RegexError!Frag {
        const e = try self.addState(.{ .op = .split });
        const loop = try self.addState(.{ .op = .split, .out0 = a.start, .out1 = e });
        self.states.items[a.end].out0 = loop;
        return .{ .start = a.start, .end = e };
    }

    fn literalBytesFrag(self: *NfaBuilder, bytes: []const u8) RegexError!Frag {
        if (bytes.len == 0) return self.emptyFrag();
        var acc = try self.byteRangeFrag(bytes[0], bytes[0]);
        for (bytes[1..]) |b| {
            const next = try self.byteRangeFrag(b, b);
            acc = self.concatFrag(acc, next);
        }
        return acc;
    }

    /// Compiles a same-UTF-8-length byte sequence range `[lo[0..n], hi[0..n]]`
    /// into a minimal byte-level Thompson NFA fragment (Cox UTF-8 range algorithm).
    fn emitUtf8ByteSeqRange(
        self: *NfaBuilder,
        lo: []const u8,
        hi: []const u8,
        entry: u32,
        exit: u32,
    ) RegexError!void {
        const n = lo.len;
        if (n == 1) {
            var bs = ByteSet{};
            bs.setRange(lo[0], hi[0]);
            const node = try self.addState(.{ .op = .byte_set, .bytes = bs, .out0 = exit });
            try self.addEpsilonEdge(entry, node);
            return;
        }

        if (lo[0] == hi[0]) {
            const mid = try self.addState(.{ .op = .split });
            var bs = ByteSet{};
            bs.set(lo[0]);
            const node = try self.addState(.{ .op = .byte_set, .bytes = bs, .out0 = mid });
            try self.addEpsilonEdge(entry, node);
            try self.emitUtf8ByteSeqRange(lo[1..], hi[1..], mid, exit);
            return;
        }

        var lo_all_min = true;
        for (lo[1..]) |b| {
            if (b != 0x80) {
                lo_all_min = false;
                break;
            }
        }
        var hi_all_max = true;
        for (hi[1..]) |b| {
            if (b != 0xBF) {
                hi_all_max = false;
                break;
            }
        }

        if (lo_all_min and hi_all_max) {
            // Fast path: single chain [lo[0]..hi[0]] [0x80..0xBF]^(n-1)
            var cur = entry;
            var bs0 = ByteSet{};
            bs0.setRange(lo[0], hi[0]);
            var cont_bs = ByteSet{};
            cont_bs.setRange(0x80, 0xBF);
            for (0..n) |i| {
                const target = if (i + 1 == n) exit else try self.addState(.{ .op = .split });
                const node = try self.addState(.{
                    .op = .byte_set,
                    .bytes = if (i == 0) bs0 else cont_bs,
                    .out0 = target,
                });
                try self.addEpsilonEdge(cur, node);
                cur = target;
            }
            return;
        }

        var mid_lo: u8 = lo[0];
        var mid_hi: u8 = hi[0];

        if (!lo_all_min) {
            var max_tail = [_]u8{0xBF} ** 4;
            const mid = try self.addState(.{ .op = .split });
            var bs = ByteSet{};
            bs.set(lo[0]);
            const node = try self.addState(.{ .op = .byte_set, .bytes = bs, .out0 = mid });
            try self.addEpsilonEdge(entry, node);
            try self.emitUtf8ByteSeqRange(lo[1..], max_tail[0 .. n - 1], mid, exit);
            mid_lo = lo[0] + 1;
        }

        if (!hi_all_max) {
            var min_tail = [_]u8{0x80} ** 4;
            const mid = try self.addState(.{ .op = .split });
            var bs = ByteSet{};
            bs.set(hi[0]);
            const node = try self.addState(.{ .op = .byte_set, .bytes = bs, .out0 = mid });
            try self.addEpsilonEdge(entry, node);
            try self.emitUtf8ByteSeqRange(min_tail[0 .. n - 1], hi[1..], mid, exit);
            mid_hi = hi[0] - 1;
        }

        if (mid_lo <= mid_hi) {
            var min_tail = [_]u8{0x80} ** 4;
            var max_tail = [_]u8{0xBF} ** 4;
            min_tail[0] = mid_lo;
            max_tail[0] = mid_hi;
            try self.emitUtf8ByteSeqRange(min_tail[0..n], max_tail[0..n], entry, exit);
        }
    }

    fn addEpsilonEdge(self: *NfaBuilder, from: u32, to: u32) RegexError!void {
        const st = &self.states.items[from];
        if (st.out0 == DEAD_STATE) {
            st.out0 = to;
        } else if (st.out1 == DEAD_STATE) {
            st.out1 = to;
        } else {
            // Chain a new split node off out1 so any fan-out is represented cleanly
            const prev = st.out1;
            const chain = try self.addState(.{ .op = .split, .out0 = prev, .out1 = to });
            self.states.items[from].out1 = chain;
        }
    }

    fn cpRangesFrag(self: *NfaBuilder, ranges: []const CpRange, extra_raw_bytes: ByteSet) RegexError!Frag {
        const entry = try self.addState(.{ .op = .split });
        const exit = try self.addState(.{ .op = .split });

        // Combine all 1-byte ASCII ranges + extra raw bytes into a single ByteSet node
        var single_bytes = extra_raw_bytes;
        var has_any = !single_bytes.isEmpty();

        const utf8_bounds = [_]CpRange{
            .{ .lo = 0x0080, .hi = 0x07FF },
            .{ .lo = 0x0800, .hi = 0xD7FF },
            .{ .lo = 0xE000, .hi = 0xFFFF },
            .{ .lo = 0x10000, .hi = 0x10FFFF },
        };

        for (ranges) |r| {
            if (r.lo <= 0x7F) {
                const hi7: u8 = @intCast(@min(r.hi, 0x7F));
                single_bytes.setRange(@intCast(r.lo), hi7);
                has_any = true;
            }
            for (utf8_bounds) |ub| {
                const sub_lo = @max(r.lo, ub.lo);
                const sub_hi = @min(r.hi, ub.hi);
                if (sub_lo > sub_hi) continue;
                var lo_buf: [4]u8 = undefined;
                var hi_buf: [4]u8 = undefined;
                const lo_len = std.unicode.utf8Encode(sub_lo, &lo_buf) catch continue;
                const hi_len = std.unicode.utf8Encode(sub_hi, &hi_buf) catch continue;
                std.debug.assert(lo_len == hi_len);
                try self.emitUtf8ByteSeqRange(lo_buf[0..lo_len], hi_buf[0..hi_len], entry, exit);
                has_any = true;
            }
        }

        if (!single_bytes.isEmpty()) {
            const node = try self.addState(.{ .op = .byte_set, .bytes = single_bytes, .out0 = exit });
            try self.addEpsilonEdge(entry, node);
        }
        if (!has_any) {
            return self.byteSetFrag(.{});
        }
        return .{ .start = entry, .end = exit };
    }
};

// =============================================================================
// 4. Regex Parser -> AST -> Thompson NFA Compiler
// =============================================================================

const AstNode = union(enum) {
    empty,
    literal_byte: u8,
    literal_cp: u21,
    dot: bool, // dotall
    char_class: CharClassSpec,
    anchor_start,
    anchor_end,
    concat: []AstNode,
    alt: []AstNode,
    repeat: struct {
        child: *AstNode,
        min: u32,
        max: ?u32, // null = unbounded
    },
};

const RegexParser = struct {
    allocator: std.mem.Allocator,
    pattern: []const u8,
    pos: usize = 0,
    case_insensitive: bool = false,
    dotall: bool = false,
    depth: usize = 0,

    fn eof(self: *const RegexParser) bool {
        return self.pos >= self.pattern.len;
    }

    fn peek(self: *const RegexParser) u8 {
        return self.pattern[self.pos];
    }

    fn parseHexDigits(self: *RegexParser, count: usize) RegexError!u32 {
        if (self.pos + count > self.pattern.len) return error.InvalidRegex;
        var val: u32 = 0;
        for (0..count) |_| {
            const c = self.pattern[self.pos];
            self.pos += 1;
            const d: u32 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => return error.InvalidRegex,
            };
            val = (val << 4) | d;
        }
        return val;
    }

    fn decodeNextCp(self: *RegexParser) RegexError!u21 {
        if (self.eof()) return error.InvalidRegex;
        const b0 = self.pattern[self.pos];
        if (b0 < 0x80) {
            self.pos += 1;
            return b0;
        }
        const n = std.unicode.utf8ByteSequenceLength(b0) catch return error.InvalidRegex;
        if (self.pos + n > self.pattern.len) return error.InvalidRegex;
        const cp = std.unicode.utf8Decode(self.pattern[self.pos .. self.pos + n]) catch return error.InvalidRegex;
        self.pos += n;
        return cp;
    }

    fn parseUnicodeEscape(self: *RegexParser) RegexError!u21 {
        if (!self.eof() and self.peek() == '{') {
            self.pos += 1;
            var val: u32 = 0;
            var digits: usize = 0;
            while (!self.eof() and self.peek() != '}') {
                const c = self.pattern[self.pos];
                self.pos += 1;
                const d: u32 = switch (c) {
                    '0'...'9' => c - '0',
                    'a'...'f' => c - 'a' + 10,
                    'A'...'F' => c - 'A' + 10,
                    else => return error.InvalidRegex,
                };
                if (digits >= 6) return error.InvalidRegex;
                val = (val << 4) | d;
                digits += 1;
            }
            if (self.eof() or self.peek() != '}' or digits == 0 or val > 0x10FFFF) return error.InvalidRegex;
            self.pos += 1;
            if (val >= 0xD800 and val <= 0xDFFF) return error.InvalidRegex;
            return @intCast(val);
        }
        const cp = try self.parseHexDigits(4);
        if (cp >= 0xD800 and cp <= 0xDBFF) {
            // Surrogate pair \uHHHH\uLLLL
            if (self.pos + 6 <= self.pattern.len and self.pattern[self.pos] == '\\' and self.pattern[self.pos + 1] == 'u') {
                self.pos += 2;
                const low = try self.parseHexDigits(4);
                if (low < 0xDC00 or low > 0xDFFF) return error.InvalidRegex;
                const combined = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                return @intCast(combined);
            }
            return error.InvalidRegex;
        }
        if (cp >= 0xDC00 and cp <= 0xDFFF) return error.InvalidRegex;
        return @intCast(cp);
    }

    fn parseExpr(self: *RegexParser) RegexError!AstNode {
        self.depth += 1;
        defer self.depth -= 1;
        if (self.depth > MAX_PARSE_DEPTH) return error.RegexTooComplex;

        var branches = std.ArrayListUnmanaged(AstNode){};
        errdefer branches.deinit(self.allocator);

        try branches.append(self.allocator, try self.parseSeq());
        while (!self.eof() and self.peek() == '|') {
            self.pos += 1;
            try branches.append(self.allocator, try self.parseSeq());
        }

        if (branches.items.len == 1) {
            const single = branches.items[0];
            branches.deinit(self.allocator);
            return single;
        }
        return .{ .alt = try branches.toOwnedSlice(self.allocator) };
    }

    fn parseSeq(self: *RegexParser) RegexError!AstNode {
        var items = std.ArrayListUnmanaged(AstNode){};
        errdefer items.deinit(self.allocator);

        while (!self.eof()) {
            const c = self.peek();
            if (c == ')' or c == '|') break;
            try items.append(self.allocator, try self.parseQuantified());
        }

        if (items.items.len == 0) {
            items.deinit(self.allocator);
            return .empty;
        }
        if (items.items.len == 1) {
            const single = items.items[0];
            items.deinit(self.allocator);
            return single;
        }
        return .{ .concat = try items.toOwnedSlice(self.allocator) };
    }

    fn parseQuantified(self: *RegexParser) RegexError!AstNode {
        var node = try self.parseAtom();
        if (self.eof()) return node;

        const c = self.peek();
        var min: u32 = 0;
        var max: ?u32 = null;
        var allow_lazy = false;
        if (c == '*') {
            self.pos += 1;
            min = 0;
            max = null;
            allow_lazy = true;
        } else if (c == '+') {
            self.pos += 1;
            min = 1;
            max = null;
            allow_lazy = true;
        } else if (c == '?') {
            self.pos += 1;
            min = 0;
            max = 1;
            allow_lazy = false;
        } else if (c == '{') {
            const saved = self.pos;
            if (try self.tryParseBraceQuantifier()) |q| {
                min = q.min;
                max = q.max;
                allow_lazy = true;
            } else {
                self.pos = saved;
                return node;
            }
        } else {
            return node;
        }

        // Allow a single non-greedy '?' suffix on '*', '+', and '{m,n}'
        // (same language for full-match acceptance). Adjacent chained
        // quantifiers such as 'a??', 'a**', 'a+*', 'a{1}{2}', or 'a*??'
        // are rejected below to prevent unbounded AST nesting.
        if (allow_lazy and !self.eof() and self.peek() == '?') {
            self.pos += 1;
        }

        if (min > MAX_REPEAT_BOUND) return error.RegexTooComplex;
        if (max) |mx| {
            if (mx < min) return error.InvalidRegex;
            if (mx > MAX_REPEAT_BOUND) return error.RegexTooComplex;
        }

        const child = try self.allocator.create(AstNode);
        child.* = node;
        node = .{ .repeat = .{ .child = child, .min = min, .max = max } };

        // Reject adjacent chained quantifiers cleanly.
        if (!self.eof()) {
            const nxt = self.peek();
            if (nxt == '*' or nxt == '+' or nxt == '?') {
                return error.InvalidRegex;
            }
            if (nxt == '{') {
                const saved = self.pos;
                if ((try self.tryParseBraceQuantifier()) != null) {
                    return error.InvalidRegex;
                }
                self.pos = saved;
            }
        }
        return node;
    }

    const QuantBound = struct { min: u32, max: ?u32 };

    fn tryParseBraceQuantifier(self: *RegexParser) RegexError!?QuantBound {
        if (self.eof() or self.peek() != '{') return null;
        self.pos += 1;
        var min: u32 = 0;
        var has_min = false;
        while (!self.eof() and self.peek() >= '0' and self.peek() <= '9') {
            has_min = true;
            const d: u32 = self.peek() - '0';
            if (min > MAX_REPEAT_BOUND) return error.RegexTooComplex;
            min = min * 10 + d;
            self.pos += 1;
        }
        if (!has_min or self.eof()) return null;
        if (self.peek() == '}') {
            self.pos += 1;
            return .{ .min = min, .max = min };
        }
        if (self.peek() != ',') return null;
        self.pos += 1;
        if (!self.eof() and self.peek() == '}') {
            self.pos += 1;
            return .{ .min = min, .max = null };
        }
        var max: u32 = 0;
        var has_max = false;
        while (!self.eof() and self.peek() >= '0' and self.peek() <= '9') {
            has_max = true;
            const d: u32 = self.peek() - '0';
            if (max > MAX_REPEAT_BOUND) return error.RegexTooComplex;
            max = max * 10 + d;
            self.pos += 1;
        }
        if (!has_max or self.eof() or self.peek() != '}') return null;
        self.pos += 1;
        return .{ .min = min, .max = max };
    }

    fn parseAtom(self: *RegexParser) RegexError!AstNode {
        if (self.eof()) return error.InvalidRegex;
        const c = self.peek();
        switch (c) {
            '(' => {
                self.pos += 1;
                const saved_ci = self.case_insensitive;
                const saved_dot = self.dotall;
                var scoped = false;

                if (!self.eof() and self.peek() == '?') {
                    self.pos += 1;
                    if (self.eof()) return error.InvalidRegex;
                    if (self.peek() == ':') {
                        self.pos += 1;
                        scoped = true;
                    } else {
                        // Inline flags (?i), (?s), (?-i), (?i:...)
                        var neg = false;
                        var saw_flag = false;
                        while (!self.eof()) {
                            const fc = self.peek();
                            if (fc == '-') {
                                neg = true;
                                self.pos += 1;
                            } else if (fc == 'i') {
                                self.case_insensitive = !neg;
                                saw_flag = true;
                                self.pos += 1;
                            } else if (fc == 's') {
                                self.dotall = !neg;
                                saw_flag = true;
                                self.pos += 1;
                            } else if (fc == 'm') {
                                // Accepted as no-op flag
                                saw_flag = true;
                                self.pos += 1;
                            } else if (fc == ':') {
                                self.pos += 1;
                                scoped = true;
                                break;
                            } else if (fc == ')') {
                                if (!saw_flag) return error.InvalidRegex;
                                self.pos += 1;
                                return .empty;
                            } else {
                                return error.InvalidRegex;
                            }
                        }
                        if (!scoped) return error.InvalidRegex;
                    }
                } else {
                    scoped = true;
                }

                const inner = try self.parseExpr();
                if (self.eof() or self.peek() != ')') return error.InvalidRegex;
                self.pos += 1;
                if (scoped) {
                    self.case_insensitive = saved_ci;
                    self.dotall = saved_dot;
                }
                return inner;
            },
            '[' => return try self.parseCharClass(),
            '.' => {
                self.pos += 1;
                return .{ .dot = self.dotall };
            },
            '^' => {
                self.pos += 1;
                return .anchor_start;
            },
            '$' => {
                self.pos += 1;
                return .anchor_end;
            },
            '*', '+', '?', ')' => return error.InvalidRegex,
            '\\' => return try self.parseEscapeAtom(),
            else => {
                const cp = try self.decodeNextCp();
                if (self.case_insensitive and cp < 128 and std.ascii.isAlphabetic(@intCast(cp))) {
                    var cc = CharClassSpec{};
                    try cc.addCpRange(self.allocator, std.ascii.toLower(@intCast(cp)), std.ascii.toLower(@intCast(cp)));
                    try cc.addCpRange(self.allocator, std.ascii.toUpper(@intCast(cp)), std.ascii.toUpper(@intCast(cp)));
                    return .{ .char_class = cc };
                }
                return .{ .literal_cp = cp };
            },
        }
    }

    fn parseEscapeAtom(self: *RegexParser) RegexError!AstNode {
        self.pos += 1; // consume '\'
        if (self.eof()) return error.InvalidRegex;
        const e = self.pattern[self.pos];
        self.pos += 1;
        switch (e) {
            'n' => return .{ .literal_byte = '\n' },
            'r' => return .{ .literal_byte = '\r' },
            't' => return .{ .literal_byte = '\t' },
            'f' => return .{ .literal_byte = 0x0C },
            'v' => return .{ .literal_byte = 0x0B },
            '0' => return .{ .literal_byte = 0 },
            'x' => {
                const b = try self.parseHexDigits(2);
                return .{ .literal_byte = @intCast(b) };
            },
            'u' => {
                const cp = try self.parseUnicodeEscape();
                return .{ .literal_cp = cp };
            },
            'd', 'D', 'w', 'W', 's', 'S' => {
                var cc = CharClassSpec{};
                const is_neg = (e == 'D' or e == 'W' or e == 'S');
                cc.negated = is_neg;
                const bs = switch (e) {
                    'd', 'D' => asciiDigitSet(),
                    'w', 'W' => asciiWordSet(),
                    's', 'S' => asciiSpaceSet(),
                    else => unreachable,
                };
                try cc.addAsciiSet(self.allocator, bs);
                return .{ .char_class = cc };
            },
            '\\', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|', '^', '$', '/', '-', '"', '\'' => {
                return .{ .literal_byte = e };
            },
            else => {
                // Unknown escaped ASCII punctuation treated as literal
                if (e < 0x80) return .{ .literal_byte = e };
                return error.InvalidRegex;
            },
        }
    }

    const ClassItem = union(enum) {
        raw_byte: u8,
        cp: u21,
        shorthand_pos: ByteSet,
        shorthand_neg: ByteSet,
    };

    fn parseClassItem(self: *RegexParser) RegexError!ClassItem {
        if (self.eof()) return error.InvalidRegex;
        if (self.peek() == '\\') {
            self.pos += 1;
            if (self.eof()) return error.InvalidRegex;
            const e = self.pattern[self.pos];
            self.pos += 1;
            switch (e) {
                'n' => return .{ .cp = '\n' },
                'r' => return .{ .cp = '\r' },
                't' => return .{ .cp = '\t' },
                'f' => return .{ .cp = 0x0C },
                'v' => return .{ .cp = 0x0B },
                '0' => return .{ .cp = 0 },
                'x' => {
                    const b: u8 = @intCast(try self.parseHexDigits(2));
                    if (b < 0x80) return .{ .cp = b };
                    return .{ .raw_byte = b };
                },
                'u' => return .{ .cp = try self.parseUnicodeEscape() },
                'd' => return .{ .shorthand_pos = asciiDigitSet() },
                'D' => return .{ .shorthand_neg = asciiDigitSet() },
                'w' => return .{ .shorthand_pos = asciiWordSet() },
                'W' => return .{ .shorthand_neg = asciiWordSet() },
                's' => return .{ .shorthand_pos = asciiSpaceSet() },
                'S' => return .{ .shorthand_neg = asciiSpaceSet() },
                else => {
                    if (e < 0x80) return .{ .cp = e };
                    return error.InvalidRegex;
                },
            }
        }
        return .{ .cp = try self.decodeNextCp() };
    }

    fn parseCharClass(self: *RegexParser) RegexError!AstNode {
        self.pos += 1; // consume '['
        var cc = CharClassSpec{};
        errdefer cc.deinit(self.allocator);

        if (!self.eof() and self.peek() == '^') {
            cc.negated = true;
            self.pos += 1;
        }

        var first = true;
        while (!self.eof()) {
            if (!first and self.peek() == ']') {
                self.pos += 1;
                return .{ .char_class = cc };
            }
            first = false;

            const item = try self.parseClassItem();
            // Check for range `item-end_item`
            if (!self.eof() and self.peek() == '-' and
                self.pos + 1 < self.pattern.len and self.pattern[self.pos + 1] != ']')
            {
                self.pos += 1; // consume '-'
                const end_item = try self.parseClassItem();
                switch (item) {
                    .cp => |lo| switch (end_item) {
                        .cp => |hi| {
                            if (lo > hi) return error.InvalidRegex;
                            try self.addCpRangeMaybeCI(&cc, lo, hi);
                        },
                        .raw_byte => |hi_b| {
                            if (lo > hi_b) return error.InvalidRegex;
                            if (lo < 0x80) try cc.addCpRange(self.allocator, lo, 0x7F);
                            cc.raw_bytes.setRange(@intCast(@max(lo, 0x80)), hi_b);
                        },
                        else => return error.InvalidRegex,
                    },
                    .raw_byte => |lo_b| switch (end_item) {
                        .raw_byte => |hi_b| {
                            if (lo_b > hi_b) return error.InvalidRegex;
                            cc.raw_bytes.setRange(lo_b, hi_b);
                        },
                        else => return error.InvalidRegex,
                    },
                    else => return error.InvalidRegex,
                }
                continue;
            }

            switch (item) {
                .cp => |cp| try self.addCpRangeMaybeCI(&cc, cp, cp),
                .raw_byte => |b| cc.raw_bytes.set(b),
                .shorthand_pos => |bs| try cc.addAsciiSet(self.allocator, bs),
                .shorthand_neg => |bs| {
                    // Add complement of ASCII bs + all non-ASCII Unicode ranges
                    var inv = ByteSet{};
                    for (0..128) |b| {
                        if (!bs.has(@intCast(b))) inv.set(@intCast(b));
                    }
                    try cc.addAsciiSet(self.allocator, inv);
                    try cc.addCpRange(self.allocator, 0x80, 0xD7FF);
                    try cc.addCpRange(self.allocator, 0xE000, 0x10FFFF);
                },
            }
        }
        return error.InvalidRegex;
    }

    fn addCpRangeMaybeCI(self: *RegexParser, cc: *CharClassSpec, lo: u21, hi: u21) !void {
        try cc.addCpRange(self.allocator, lo, hi);
        if (self.case_insensitive and lo < 128) {
            const ascii_hi: u8 = @intCast(@min(hi, 127));
            var c: u16 = @intCast(lo);
            while (c <= ascii_hi) : (c += 1) {
                const ch: u8 = @intCast(c);
                if (ch >= 'a' and ch <= 'z') {
                    const up: u21 = ch - 32;
                    try cc.addCpRange(self.allocator, up, up);
                } else if (ch >= 'A' and ch <= 'Z') {
                    const dn: u21 = ch + 32;
                    try cc.addCpRange(self.allocator, dn, dn);
                }
            }
        }
    }
};

fn compileAstToNfa(allocator: std.mem.Allocator, b: *NfaBuilder, node: AstNode, depth: usize) RegexError!Frag {
    if (depth > MAX_PARSE_DEPTH) return error.RegexTooComplex;
    switch (node) {
        .empty => return b.emptyFrag(),
        .literal_byte => |byte| return b.byteRangeFrag(byte, byte),
        .literal_cp => |cp| {
            var buf: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &buf) catch return error.InvalidRegex;
            return b.literalBytesFrag(buf[0..n]);
        },
        .dot => |dotall| {
            if (dotall) {
                const ranges = [_]CpRange{
                    .{ .lo = 0x0000, .hi = 0xD7FF },
                    .{ .lo = 0xE000, .hi = 0x10FFFF },
                };
                return b.cpRangesFrag(&ranges, .{});
            } else {
                const ranges = [_]CpRange{
                    .{ .lo = 0x0000, .hi = '\n' - 1 },
                    .{ .lo = '\n' + 1, .hi = 0xD7FF },
                    .{ .lo = 0xE000, .hi = 0x10FFFF },
                };
                return b.cpRangesFrag(&ranges, .{});
            }
        },
        .char_class => |cc| {
            const merged = try sortAndMergeCpRanges(allocator, cc.cp_ranges.items);
            defer allocator.free(merged);
            if (!cc.negated) {
                return b.cpRangesFrag(merged, cc.raw_bytes);
            } else {
                const comp = try complementCpRanges(allocator, merged);
                defer allocator.free(comp);
                // If user negated explicit raw bytes 0x80..0xFF, drop them from raw set (UTF-8 complement already clean)
                return b.cpRangesFrag(comp, .{});
            }
        },
        .anchor_start => {
            const e = try b.addState(.{ .op = .split });
            const s = try b.addState(.{ .op = .anchor_start, .out0 = e });
            return .{ .start = s, .end = e };
        },
        .anchor_end => {
            const e = try b.addState(.{ .op = .split });
            const s = try b.addState(.{ .op = .anchor_end, .out0 = e });
            return .{ .start = s, .end = e };
        },
        .concat => |seq| {
            if (seq.len == 0) return b.emptyFrag();
            var acc = try compileAstToNfa(allocator, b, seq[0], depth + 1);
            for (seq[1..]) |child| {
                const f = try compileAstToNfa(allocator, b, child, depth + 1);
                acc = b.concatFrag(acc, f);
            }
            return acc;
        },
        .alt => |branches| {
            if (branches.len == 0) return b.emptyFrag();
            var acc = try compileAstToNfa(allocator, b, branches[0], depth + 1);
            for (branches[1..]) |br| {
                const f = try compileAstToNfa(allocator, b, br, depth + 1);
                acc = try b.altFrag(acc, f);
            }
            return acc;
        },
        .repeat => |rep| {
            if (rep.min == 0 and rep.max == null) {
                const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                return b.starFrag(f);
            }
            if (rep.min == 1 and rep.max == null) {
                const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                return b.plusFrag(f);
            }
            if (rep.min == 0 and rep.max != null and rep.max.? == 1) {
                const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                return b.optFrag(f);
            }

            var acc = try b.emptyFrag();
            var i: u32 = 0;
            while (i < rep.min) : (i += 1) {
                const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                acc = b.concatFrag(acc, f);
            }
            if (rep.max) |mx| {
                var j: u32 = rep.min;
                while (j < mx) : (j += 1) {
                    const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                    const opt_f = try b.optFrag(f);
                    acc = b.concatFrag(acc, opt_f);
                }
            } else {
                const f = try compileAstToNfa(allocator, b, rep.child.*, depth + 1);
                const star_f = try b.starFrag(f);
                acc = b.concatFrag(acc, star_f);
            }
            return acc;
        },
    }
}

/// Prunes NFA states that cannot reach `accept` (respecting `$` and `^` semantics)
/// so every non-dead NFA byte transition leads to a coaccessible path.
fn pruneDeadNfaStates(allocator: std.mem.Allocator, states: []NfaState, accept_id: u32) !void {
    const n = states.len;
    if (n == 0) return;

    // Reverse edges: for each state u, which states v transition to u?
    const RevEdge = struct { from: u32, kind: enum { eps, byte, anchor_start, anchor_end } };
    const rev_lists = try allocator.alloc(std.ArrayListUnmanaged(RevEdge), n);
    defer {
        for (rev_lists) |*l| l.deinit(allocator);
        allocator.free(rev_lists);
    }
    for (rev_lists) |*l| l.* = .{};

    for (states, 0..) |st, idx| {
        const u: u32 = @intCast(idx);
        switch (st.op) {
            .split => {
                if (st.out0 != DEAD_STATE) try rev_lists[st.out0].append(allocator, .{ .from = u, .kind = .eps });
                if (st.out1 != DEAD_STATE) try rev_lists[st.out1].append(allocator, .{ .from = u, .kind = .eps });
            },
            .byte_set => {
                if (st.out0 != DEAD_STATE and !st.bytes.isEmpty()) {
                    try rev_lists[st.out0].append(allocator, .{ .from = u, .kind = .byte });
                }
            },
            .anchor_start => {
                if (st.out0 != DEAD_STATE) try rev_lists[st.out0].append(allocator, .{ .from = u, .kind = .anchor_start });
            },
            .anchor_end => {
                if (st.out0 != DEAD_STATE) try rev_lists[st.out0].append(allocator, .{ .from = u, .kind = .anchor_end });
            },
            .accept => {},
        }
    }

    // Backward BFS computing coaccessibility:
    //   can_at_end[u]: u can reach `accept` via eps, anchor_end, and anchor_start (0 bytes).
    //   can_live[u]: u can reach `accept` consuming >= 0 bytes without crossing anchor_end before a byte.
    const can_at_end = try allocator.alloc(bool, n);
    defer allocator.free(can_at_end);
    @memset(can_at_end, false);

    const can_live = try allocator.alloc(bool, n);
    defer allocator.free(can_live);
    @memset(can_live, false);

    var queue = std.ArrayListUnmanaged(u32){};
    defer queue.deinit(allocator);

    // Pass 1: states that can reach accept with 0 bytes (may cross anchor_end)
    can_at_end[accept_id] = true;
    try queue.append(allocator, accept_id);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const u = queue.items[head];
        for (rev_lists[u].items) |e| {
            if (e.kind == .eps or e.kind == .anchor_end or e.kind == .anchor_start) {
                if (!can_at_end[e.from]) {
                    can_at_end[e.from] = true;
                    try queue.append(allocator, e.from);
                }
            }
        }
    }

    // Pass 2: states that can reach accept consuming >= 0 bytes (never crossing anchor_end before a byte)
    queue.clearRetainingCapacity();
    for (0..n) |i| {
        if (can_at_end[i]) {
            can_live[i] = true;
            try queue.append(allocator, @intCast(i));
        }
    }
    head = 0;
    while (head < queue.items.len) : (head += 1) {
        const u = queue.items[head];
        for (rev_lists[u].items) |e| {
            if (e.kind == .eps or e.kind == .byte or e.kind == .anchor_start) {
                if (!can_live[e.from]) {
                    can_live[e.from] = true;
                    try queue.append(allocator, e.from);
                }
            }
        }
    }

    // Clear dead outgoing byte transitions so fillAllowedFirstBytes has zero false positives
    for (states) |*st| {
        if (st.op == .byte_set) {
            if (st.out0 == DEAD_STATE or !can_live[st.out0]) {
                st.bytes = .{};
                st.out0 = DEAD_STATE;
            }
        }
    }
}

// =============================================================================
// 5. Lazy DFA + Per-State LRU Token Bitmask Cache
// =============================================================================

const JSON_PLAIN_BYTES: [93]u8 = blk: {
    var arr: [93]u8 = undefined;
    var n: usize = 0;
    var c: u16 = 0x20;
    while (c <= 0x7E) : (c += 1) {
        const b: u8 = @intCast(c);
        if (b == '"' or b == '\\') continue;
        arr[n] = b;
        n += 1;
    }
    break :blk arr;
};

const IDENT_BYTES: [63]u8 = blk: {
    var arr: [63]u8 = undefined;
    var n: usize = 0;
    for ('0'..'9' + 1) |c| {
        arr[n] = @intCast(c);
        n += 1;
    }
    for ('A'..'Z' + 1) |c| {
        arr[n] = @intCast(c);
        n += 1;
    }
    arr[n] = '_';
    n += 1;
    for ('a'..'z' + 1) |c| {
        arr[n] = @intCast(c);
        n += 1;
    }
    break :blk arr;
};

const DIGITS_BYTES: [10]u8 = "0123456789".*;
const WS_BYTES: [4]u8 = .{ ' ', '\t', '\r', '\n' };

fn byteSetFromSlice(bytes: []const u8) ByteSet {
    var bs = ByteSet{};
    for (bytes) |b| bs.set(b);
    return bs;
}

const JSON_PLAIN_BYTE_SET: ByteSet = byteSetFromSlice(&JSON_PLAIN_BYTES);
const IDENT_BYTE_SET: ByteSet = byteSetFromSlice(&IDENT_BYTES);
const DIGITS_BYTE_SET: ByteSet = byteSetFromSlice(&DIGITS_BYTES);
const WS_BYTE_SET: ByteSet = byteSetFromSlice(&WS_BYTES);

const DfaState = struct {
    nfa_off: u32,
    nfa_len: u32,
    is_accepting: bool,
    self_loop_classes: u8 = SELF_LOOP_UNCOMPUTED,
    enter_self_loop_classes: u8 = SELF_LOOP_UNCOMPUTED,
    allowed_bytes: ByteSet,
    trans: [256]u32,
};

pub const MaskFillResult = struct {
    allowed_count: usize,
    mask_wyhash: u64,
    all_ones: bool,
};

pub const MaskCacheEntry = struct {
    valid: bool = false,
    dfa_state: u32 = DEAD_STATE,
    vocab_ptr: usize = 0,
    bitmap_words: usize = 0,
    allowed_count: u32 = 0,
    all_ones: bool = false,
    mask_wyhash: u64 = 0,
    bits: []u32 = &.{},
    hash_next: i16 = -1,
    hash_bucket: u16 = 0,
    lru_prev: i16 = -1,
    lru_next: i16 = -1,
};

fn RegexMaskCache(comptime CAP: usize) type {
    comptime {
        std.debug.assert(CAP > 0 and CAP <= 4096);
        std.debug.assert((CAP & (CAP - 1)) == 0);
    }
    const BUCKET_COUNT: usize = CAP * 2;
    return struct {
        const Self = @This();

        entries: [CAP]MaskCacheEntry = [_]MaskCacheEntry{.{}} ** CAP,
        buckets: [BUCKET_COUNT]i16 = [_]i16{-1} ** BUCKET_COUNT,
        lru_head: i16 = -1,
        lru_tail: i16 = -1,
        free_head: i16 = -1,
        next_fresh: u16 = 0,
        used_count: u16 = 0,

        fn hashBucket(dfa_state: u32, vocab_ptr: usize, bitmap_words: usize) u16 {
            var x: u64 = @as(u64, dfa_state) *% 0x9E37_79B9_7F4A_7C15;
            x ^= @as(u64, vocab_ptr) *% 0xBF58_476D_1CE4_E5B9;
            x ^= @as(u64, bitmap_words) *% 0x94D0_49BB_1331_11EB;
            x ^= x >> 30;
            x *%= 0xBF58_476D_1CE4_E5B9;
            x ^= x >> 27;
            return @intCast(x & (BUCKET_COUNT - 1));
        }

        fn unlinkLru(self: *Self, idx: i16) void {
            const e = &self.entries[@intCast(idx)];
            if (e.lru_prev != -1) {
                self.entries[@intCast(e.lru_prev)].lru_next = e.lru_next;
            } else {
                self.lru_head = e.lru_next;
            }
            if (e.lru_next != -1) {
                self.entries[@intCast(e.lru_next)].lru_prev = e.lru_prev;
            } else {
                self.lru_tail = e.lru_prev;
            }
            e.lru_prev = -1;
            e.lru_next = -1;
        }

        fn pushLruFront(self: *Self, idx: i16) void {
            const e = &self.entries[@intCast(idx)];
            e.lru_prev = -1;
            e.lru_next = self.lru_head;
            if (self.lru_head != -1) {
                self.entries[@intCast(self.lru_head)].lru_prev = idx;
            } else {
                self.lru_tail = idx;
            }
            self.lru_head = idx;
        }

        fn touchLru(self: *Self, idx: i16) void {
            if (self.lru_head == idx) return;
            self.unlinkLru(idx);
            self.pushLruFront(idx);
        }

        fn unlinkHash(self: *Self, idx: i16) void {
            const b = self.entries[@intCast(idx)].hash_bucket;
            var cur = self.buckets[b];
            var prev: i16 = -1;
            while (cur != -1) {
                const next = self.entries[@intCast(cur)].hash_next;
                if (cur == idx) {
                    if (prev == -1) {
                        self.buckets[b] = next;
                    } else {
                        self.entries[@intCast(prev)].hash_next = next;
                    }
                    self.entries[@intCast(idx)].hash_next = -1;
                    return;
                }
                prev = cur;
                cur = next;
            }
        }

        fn pushHash(self: *Self, idx: i16, b: u16) void {
            const e = &self.entries[@intCast(idx)];
            e.hash_bucket = b;
            e.hash_next = self.buckets[b];
            self.buckets[b] = idx;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (&self.entries) |*e| {
                if (e.bits.len > 0) allocator.free(e.bits);
                e.* = .{};
            }
            self.buckets = [_]i16{-1} ** BUCKET_COUNT;
            self.lru_head = -1;
            self.lru_tail = -1;
            self.free_head = -1;
            self.next_fresh = 0;
            self.used_count = 0;
        }

        pub fn lookup(self: *Self, dfa_state: u32, vocab_ptr: usize, bitmap_words: usize) ?*MaskCacheEntry {
            const b = hashBucket(dfa_state, vocab_ptr, bitmap_words);
            var cur = self.buckets[b];
            while (cur != -1) {
                const e = &self.entries[@intCast(cur)];
                if (e.valid and e.dfa_state == dfa_state and e.vocab_ptr == vocab_ptr and e.bitmap_words == bitmap_words) {
                    self.touchLru(cur);
                    return e;
                }
                cur = e.hash_next;
            }
            return null;
        }

        pub fn insertWithHash(
            self: *Self,
            allocator: std.mem.Allocator,
            dfa_state: u32,
            vocab_ptr: usize,
            bits: []const u32,
            allowed_count: usize,
            all_ones: bool,
            mask_wyhash: u64,
        ) !void {
            const b = hashBucket(dfa_state, vocab_ptr, bits.len);
            var cur = self.buckets[b];
            while (cur != -1) {
                const e = &self.entries[@intCast(cur)];
                if (e.valid and e.dfa_state == dfa_state and e.vocab_ptr == vocab_ptr and e.bitmap_words == bits.len) {
                    @memcpy(e.bits, bits);
                    e.allowed_count = @intCast(allowed_count);
                    e.all_ones = all_ones;
                    e.mask_wyhash = mask_wyhash;
                    self.touchLru(cur);
                    return;
                }
                cur = e.hash_next;
            }

            const slot_idx: i16 = blk: {
                if (self.free_head != -1) {
                    const idx = self.free_head;
                    self.free_head = self.entries[@intCast(idx)].lru_next;
                    self.entries[@intCast(idx)].lru_next = -1;
                    break :blk idx;
                }
                if (self.next_fresh < CAP) {
                    const idx: i16 = @intCast(self.next_fresh);
                    self.next_fresh += 1;
                    break :blk idx;
                }
                break :blk self.lru_tail;
            };

            const slot = &self.entries[@intCast(slot_idx)];
            if (slot.valid) {
                self.unlinkHash(slot_idx);
                self.unlinkLru(slot_idx);
                slot.valid = false;
                self.used_count -= 1;
            }

            if (slot.bits.len != bits.len) {
                if (slot.bits.len > 0) allocator.free(slot.bits);
                slot.bits = &.{};
                slot.bits = allocator.alloc(u32, bits.len) catch |err| {
                    slot.lru_next = self.free_head;
                    self.free_head = slot_idx;
                    return err;
                };
            }

            @memcpy(slot.bits, bits);
            slot.valid = true;
            slot.dfa_state = dfa_state;
            slot.vocab_ptr = vocab_ptr;
            slot.bitmap_words = bits.len;
            slot.allowed_count = @intCast(allowed_count);
            slot.all_ones = all_ones;
            slot.mask_wyhash = mask_wyhash;
            self.pushHash(slot_idx, b);
            self.pushLruFront(slot_idx);
            self.used_count += 1;
        }

        pub fn insert(
            self: *Self,
            allocator: std.mem.Allocator,
            dfa_state: u32,
            vocab_ptr: usize,
            bits: []const u32,
            allowed_count: usize,
            all_ones: bool,
        ) !void {
            const wy = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(bits));
            try self.insertWithHash(allocator, dfa_state, vocab_ptr, bits, allowed_count, all_ones, wy);
        }
    };
}

pub const MaskCache = RegexMaskCache(MASK_CACHE_CAPACITY);

pub const SharedRegexMaskCache = struct {
    mu: std.Thread.Mutex = .{},
    allocator: std.mem.Allocator,
    cache: RegexMaskCache(SHARED_MASK_CACHE_CAPACITY) = .{},

    pub fn init(allocator: std.mem.Allocator) SharedRegexMaskCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *SharedRegexMaskCache) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.cache.deinit(self.allocator);
    }

    pub fn lookupCopy(
        self: *SharedRegexMaskCache,
        dfa_state: u32,
        vocab_ptr: usize,
        out_words: []u32,
    ) ?MaskFillResult {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.cache.lookup(dfa_state, vocab_ptr, out_words.len)) |hit| {
            @memcpy(out_words, hit.bits);
            return .{
                .allowed_count = hit.allowed_count,
                .mask_wyhash = hit.mask_wyhash,
                .all_ones = hit.all_ones,
            };
        }
        return null;
    }

    pub fn isAllOnes(self: *SharedRegexMaskCache, dfa_state: u32, vocab_ptr: usize, bitmap_words: usize) bool {
        self.mu.lock();
        defer self.mu.unlock();
        if (self.cache.lookup(dfa_state, vocab_ptr, bitmap_words)) |hit| {
            return hit.all_ones;
        }
        return false;
    }

    pub fn insert(
        self: *SharedRegexMaskCache,
        dfa_state: u32,
        vocab_ptr: usize,
        bits: []const u32,
        res: MaskFillResult,
    ) !void {
        self.mu.lock();
        defer self.mu.unlock();
        try self.cache.insertWithHash(
            self.allocator,
            dfa_state,
            vocab_ptr,
            bits,
            res.allowed_count,
            res.all_ones,
            res.mask_wyhash,
        );
    }
};

/// Reference-counted immutable-NFA compiled regex + thread-safe lazy DFA mutex
/// and warmed cross-request mask cache.
pub const SharedCompiledRegex = struct {
    allocator: std.mem.Allocator,
    refs: std.atomic.Value(u32),
    dfa_mu: std.Thread.Mutex = .{},
    compiled: CompiledRegex,
    shared_cache: SharedRegexMaskCache,

    /// Transfers ownership of `compiled` into a ref-counted handle (refs = 1).
    /// On allocation failure, caller retains ownership of `compiled`.
    pub fn create(allocator: std.mem.Allocator, compiled: CompiledRegex) !*SharedCompiledRegex {
        const ptr = try allocator.create(SharedCompiledRegex);
        ptr.* = .{
            .allocator = allocator,
            .refs = std.atomic.Value(u32).init(1),
            .compiled = compiled,
            .shared_cache = SharedRegexMaskCache.init(allocator),
        };
        return ptr;
    }

    pub fn acquire(self: *SharedCompiledRegex) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *SharedCompiledRegex) void {
        if (self.refs.fetchSub(1, .acq_rel) == 1) {
            const alloc = self.allocator;
            self.shared_cache.deinit();
            self.compiled.deinit();
            alloc.destroy(self);
        }
    }
};

const StateKeyCtx = struct {
    pool: *const std.ArrayListUnmanaged(u32),

    pub fn hash(ctx: StateKeyCtx, key: DfaSetSpan) u64 {
        const sl = ctx.pool.items[key.off .. key.off + key.len];
        return std.hash.Wyhash.hash(0x9E37_79B9_7F4A_7C15, std.mem.sliceAsBytes(sl));
    }

    pub fn eql(ctx: StateKeyCtx, a: DfaSetSpan, b: DfaSetSpan) bool {
        if (a.len != b.len) return false;
        const sa = ctx.pool.items[a.off .. a.off + a.len];
        const sb = ctx.pool.items[b.off .. b.off + b.len];
        return std.mem.eql(u32, sa, sb);
    }
};

const StateSliceAdapter = struct {
    pool: *const std.ArrayListUnmanaged(u32),

    pub fn hash(_: StateSliceAdapter, key: []const u32) u64 {
        return std.hash.Wyhash.hash(0x9E37_79B9_7F4A_7C15, std.mem.sliceAsBytes(key));
    }

    pub fn eql(ctx: StateSliceAdapter, a: []const u32, b: DfaSetSpan) bool {
        if (a.len != b.len) return false;
        const sb = ctx.pool.items[b.off .. b.off + b.len];
        return std.mem.eql(u32, a, sb);
    }
};

const DfaSetSpan = struct {
    off: u32,
    len: u32,
};

pub const CompiledRegex = struct {
    allocator: std.mem.Allocator,
    nfa: []NfaState,
    nfa_start: u32,
    nfa_accept: u32,

    dfa_states: std.ArrayListUnmanaged(DfaState) = .{},
    nfa_pool: std.ArrayListUnmanaged(u32) = .{},
    state_map: std.HashMapUnmanaged(DfaSetSpan, u32, StateKeyCtx, 80) = .{},
    start_dfa: u32 = DEAD_STATE,

    // Reusable scratch buffers for epsilon closure (zero per-step allocations)
    visit_gen: []u32,
    cur_gen: u32 = 0,
    closure_stack: std.ArrayListUnmanaged(u32) = .{},
    closure_out: std.ArrayListUnmanaged(u32) = .{},
    seeds_buf: std.ArrayListUnmanaged(u32) = .{},

    mask_cache: MaskCache = .{},

    pub fn compile(allocator: std.mem.Allocator, pattern: []const u8) RegexError!CompiledRegex {
        if (pattern.len > MAX_PATTERN_BYTES) return error.RegexTooLarge;

        var ast_arena = std.heap.ArenaAllocator.init(allocator);
        defer ast_arena.deinit();

        var parser = RegexParser{
            .allocator = ast_arena.allocator(),
            .pattern = pattern,
        };
        const root_ast = try parser.parseExpr();
        if (!parser.eof()) return error.InvalidRegex;

        var builder = NfaBuilder{ .allocator = allocator };
        errdefer builder.deinit();

        const frag = try compileAstToNfa(ast_arena.allocator(), &builder, root_ast, 0);
        const accept_id = try builder.addState(.{ .op = .accept });
        builder.states.items[frag.end].out0 = accept_id;

        const owned_nfa = try builder.states.toOwnedSlice(allocator);
        var owns_nfa = true;
        errdefer if (owns_nfa) allocator.free(owned_nfa);

        try pruneDeadNfaStates(allocator, owned_nfa, accept_id);

        owns_nfa = false;
        return initFromNfa(allocator, owned_nfa, frag.start, accept_id);
    }

    fn initFromNfa(
        allocator: std.mem.Allocator,
        owned_nfa: []NfaState,
        nfa_start: u32,
        nfa_accept: u32,
    ) RegexError!CompiledRegex {
        var owns_nfa = true;
        errdefer if (owns_nfa) allocator.free(owned_nfa);

        const visit_gen = try allocator.alloc(u32, owned_nfa.len);
        var owns_visit = true;
        errdefer if (owns_visit) allocator.free(visit_gen);
        @memset(visit_gen, 0);

        var self = CompiledRegex{
            .allocator = allocator,
            .nfa = owned_nfa,
            .nfa_start = nfa_start,
            .nfa_accept = nfa_accept,
            .visit_gen = visit_gen,
        };
        owns_nfa = false;
        owns_visit = false;
        errdefer self.deinit();

        // Build start DFA state (state 0) with at_start = true
        self.closure_out.clearRetainingCapacity();
        try self.computeEpsilonClosure(&[_]u32{nfa_start}, true, &self.closure_out);
        if (self.closure_out.items.len == 0) {
            self.start_dfa = DEAD_STATE;
        } else {
            self.start_dfa = try self.internDfaState(self.closure_out.items);
        }
        return self;
    }

    /// Compiles the exact intersection of two regexes (`L(pat_a) ∩ L(pat_b)`)
    /// by exploring their bounded product DFA and lowering the coaccessible states
    /// into a single first-class `CompiledRegex`.
    pub fn compileIntersection(
        allocator: std.mem.Allocator,
        pat_a: []const u8,
        pat_b: []const u8,
    ) RegexError!CompiledRegex {
        var rx_a = try CompiledRegex.compile(allocator, pat_a);
        defer rx_a.deinit();
        var rx_b = try CompiledRegex.compile(allocator, pat_b);
        defer rx_b.deinit();

        const Pair = struct { a: u32, b: u32 };
        var pair_to_id = std.AutoHashMapUnmanaged(Pair, u32){};
        defer pair_to_id.deinit(allocator);
        var pairs = std.ArrayListUnmanaged(Pair){};
        defer pairs.deinit(allocator);

        const Edge = struct { from: u32, to: u32, byte: u8 };
        var edges = std.ArrayListUnmanaged(Edge){};
        defer edges.deinit(allocator);

        const sa0 = rx_a.startState();
        const sb0 = rx_b.startState();
        if (sa0 == DEAD_STATE or sb0 == DEAD_STATE) {
            // Empty language
            var b = NfaBuilder{ .allocator = allocator };
            errdefer b.deinit();
            const f = try b.byteSetFrag(.{});
            const acc = try b.addState(.{ .op = .accept });
            b.states.items[f.end].out0 = acc;
            const nfa = try b.states.toOwnedSlice(allocator);
            return initFromNfa(allocator, nfa, f.start, acc);
        }

        try pair_to_id.put(allocator, .{ .a = sa0, .b = sb0 }, 0);
        try pairs.append(allocator, .{ .a = sa0, .b = sb0 });

        var head: usize = 0;
        var product_steps: usize = 0;
        while (head < pairs.items.len) : (head += 1) {
            const p = pairs.items[head];
            const from_id: u32 = @intCast(head);
            var allowed_a: [256]bool = [_]bool{false} ** 256;
            var allowed_b: [256]bool = [_]bool{false} ** 256;
            rx_a.fillAllowedFirstBytes(p.a, &allowed_a);
            rx_b.fillAllowedFirstBytes(p.b, &allowed_b);

            for (0..256) |bi| {
                if (!allowed_a[bi] or !allowed_b[bi]) continue;
                product_steps += 1;
                if (product_steps > MAX_INTERSECTION_EDGES) return error.RegexStateLimitExceeded;
                const byte: u8 = @intCast(bi);
                const na = (try rx_a.advanceByte(p.a, byte)) orelse continue;
                const nb = (try rx_b.advanceByte(p.b, byte)) orelse continue;
                const np = Pair{ .a = na, .b = nb };
                const to_id: u32 = if (pair_to_id.get(np)) |existing| existing else blk: {
                    if (pairs.items.len >= MAX_INTERSECTION_STATES) return error.RegexStateLimitExceeded;
                    const nid: u32 = @intCast(pairs.items.len);
                    try pair_to_id.put(allocator, np, nid);
                    try pairs.append(allocator, np);
                    break :blk nid;
                };
                if (edges.items.len >= MAX_INTERSECTION_EDGES) return error.RegexStateLimitExceeded;
                try edges.append(allocator, .{ .from = from_id, .to = to_id, .byte = byte });
            }
        }

        // Convert product DFA back into compact byte-set NFA
        var builder = NfaBuilder{ .allocator = allocator };
        errdefer builder.deinit();
        const node_ids = try allocator.alloc(u32, pairs.items.len);
        defer allocator.free(node_ids);
        for (0..pairs.items.len) |i| {
            node_ids[i] = try builder.addState(.{ .op = .split });
        }
        const accept_id = try builder.addState(.{ .op = .accept });
        for (pairs.items, 0..) |p, i| {
            if (rx_a.isAccepting(p.a) and rx_b.isAccepting(p.b)) {
                try builder.addEpsilonEdge(node_ids[i], accept_id);
            }
        }

        // Group edges by (from, to) into a single ByteSet node per target
        const PairEdge = struct { from: u32, to: u32 };
        var grouped = std.AutoHashMapUnmanaged(PairEdge, ByteSet){};
        defer grouped.deinit(allocator);
        for (edges.items) |e| {
            const gop = try grouped.getOrPut(allocator, .{ .from = e.from, .to = e.to });
            if (!gop.found_existing) gop.value_ptr.* = .{};
            gop.value_ptr.set(e.byte);
        }
        var git = grouped.iterator();
        while (git.next()) |kv| {
            const bs_node = try builder.addState(.{
                .op = .byte_set,
                .bytes = kv.value_ptr.*,
                .out0 = node_ids[kv.key_ptr.to],
            });
            try builder.addEpsilonEdge(node_ids[kv.key_ptr.from], bs_node);
        }

        const owned_nfa = try builder.states.toOwnedSlice(allocator);
        var owns_nfa = true;
        errdefer if (owns_nfa) allocator.free(owned_nfa);
        try pruneDeadNfaStates(allocator, owned_nfa, accept_id);
        owns_nfa = false;
        return initFromNfa(allocator, owned_nfa, node_ids[0], accept_id);
    }

    pub fn deinit(self: *CompiledRegex) void {
        self.allocator.free(self.nfa);
        self.dfa_states.deinit(self.allocator);
        self.nfa_pool.deinit(self.allocator);
        self.state_map.deinit(self.allocator);
        self.allocator.free(self.visit_gen);
        self.closure_stack.deinit(self.allocator);
        self.closure_out.deinit(self.allocator);
        self.seeds_buf.deinit(self.allocator);
        self.mask_cache.deinit(self.allocator);
    }

    pub inline fn startState(self: *const CompiledRegex) u32 {
        return self.start_dfa;
    }

    fn nextGen(self: *CompiledRegex) u32 {
        self.cur_gen +%= 1;
        if (self.cur_gen == 0) {
            @memset(self.visit_gen, 0);
            self.cur_gen = 1;
        }
        return self.cur_gen;
    }

    fn computeEpsilonClosure(
        self: *CompiledRegex,
        seeds: []const u32,
        at_start: bool,
        out: *std.ArrayListUnmanaged(u32),
    ) !void {
        out.clearRetainingCapacity();
        self.closure_stack.clearRetainingCapacity();
        const gen = self.nextGen();

        for (seeds) |s| {
            if (s == DEAD_STATE) continue;
            if (self.visit_gen[s] != gen) {
                self.visit_gen[s] = gen;
                try self.closure_stack.append(self.allocator, s);
            }
        }

        while (self.closure_stack.items.len > 0) {
            const u = self.closure_stack.pop().?;
            const st = self.nfa[u];
            switch (st.op) {
                .split => {
                    if (st.out0 != DEAD_STATE and self.visit_gen[st.out0] != gen) {
                        self.visit_gen[st.out0] = gen;
                        try self.closure_stack.append(self.allocator, st.out0);
                    }
                    if (st.out1 != DEAD_STATE and self.visit_gen[st.out1] != gen) {
                        self.visit_gen[st.out1] = gen;
                        try self.closure_stack.append(self.allocator, st.out1);
                    }
                },
                .anchor_start => {
                    if (at_start and st.out0 != DEAD_STATE and self.visit_gen[st.out0] != gen) {
                        self.visit_gen[st.out0] = gen;
                        try self.closure_stack.append(self.allocator, st.out0);
                    }
                },
                .byte_set => {
                    if (!st.bytes.isEmpty() and st.out0 != DEAD_STATE) {
                        try out.append(self.allocator, u);
                    }
                },
                .anchor_end, .accept => {
                    try out.append(self.allocator, u);
                },
            }
        }

        std.sort.pdq(u32, out.items, {}, std.sort.asc(u32));
    }

    fn canReachAcceptAtEnd(self: *CompiledRegex, nfa_set: []const u32) !bool {
        self.closure_stack.clearRetainingCapacity();
        const gen = self.nextGen();
        for (nfa_set) |s| {
            if (s == self.nfa_accept) return true;
            if (self.nfa[s].op == .anchor_end) {
                if (self.visit_gen[s] != gen) {
                    self.visit_gen[s] = gen;
                    try self.closure_stack.append(self.allocator, s);
                }
            }
        }
        while (self.closure_stack.items.len > 0) {
            const u = self.closure_stack.pop().?;
            if (u == self.nfa_accept) return true;
            const st = self.nfa[u];
            switch (st.op) {
                .split, .anchor_end => {
                    if (st.out0 != DEAD_STATE and self.visit_gen[st.out0] != gen) {
                        self.visit_gen[st.out0] = gen;
                        try self.closure_stack.append(self.allocator, st.out0);
                    }
                    if (st.op == .split and st.out1 != DEAD_STATE and self.visit_gen[st.out1] != gen) {
                        self.visit_gen[st.out1] = gen;
                        try self.closure_stack.append(self.allocator, st.out1);
                    }
                },
                .accept => return true,
                .byte_set, .anchor_start => {},
            }
        }
        return false;
    }

    fn internDfaState(self: *CompiledRegex, nfa_set: []const u32) RegexError!u32 {
        if (self.state_map.getAdapted(nfa_set, StateSliceAdapter{ .pool = &self.nfa_pool })) |existing| {
            return existing;
        }

        if (self.dfa_states.items.len >= MAX_DFA_STATES) {
            return error.RegexStateLimitExceeded;
        }
        if (nfa_set.len > MAX_NFA_POOL_U32 -| self.nfa_pool.items.len) {
            return error.RegexStateLimitExceeded;
        }

        const is_acc = try self.canReachAcceptAtEnd(nfa_set);
        var allowed = ByteSet{};
        for (nfa_set) |nid| {
            const st = self.nfa[nid];
            if (st.op == .byte_set) {
                allowed.unionWith(st.bytes);
            }
        }

        // If neither accepting nor has any outgoing byte transitions, this state is dead
        if (!is_acc and allowed.isEmpty()) {
            return DEAD_STATE;
        }

        const ctx = StateKeyCtx{ .pool = &self.nfa_pool };
        try self.nfa_pool.ensureUnusedCapacity(self.allocator, nfa_set.len);
        try self.dfa_states.ensureUnusedCapacity(self.allocator, 1);
        try self.state_map.ensureUnusedCapacityContext(self.allocator, 1, ctx);

        const pool_off: u32 = @intCast(self.nfa_pool.items.len);
        const set_len: u32 = @intCast(nfa_set.len);
        self.nfa_pool.appendSliceAssumeCapacity(nfa_set);

        const key = DfaSetSpan{ .off = pool_off, .len = set_len };
        const new_id: u32 = @intCast(self.dfa_states.items.len);
        self.dfa_states.appendAssumeCapacity(.{
            .nfa_off = pool_off,
            .nfa_len = set_len,
            .is_accepting = is_acc,
            .allowed_bytes = allowed,
            .trans = [_]u32{UNCOMPUTED_STATE} ** 256,
        });
        self.state_map.putAssumeCapacityContext(key, new_id, ctx);
        return new_id;
    }

    pub fn advanceByte(self: *CompiledRegex, state: u32, b: u8) RegexError!?u32 {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return null;
        const cached = self.dfa_states.items[state].trans[b];
        if (cached != UNCOMPUTED_STATE) {
            return if (cached == DEAD_STATE) null else cached;
        }

        const st = self.dfa_states.items[state];
        if (!st.allowed_bytes.has(b)) {
            self.dfa_states.items[state].trans[b] = DEAD_STATE;
            return null;
        }

        self.seeds_buf.clearRetainingCapacity();

        const nfa_set = self.nfa_pool.items[st.nfa_off .. st.nfa_off + st.nfa_len];
        for (nfa_set) |nid| {
            const ns = self.nfa[nid];
            if (ns.op == .byte_set and ns.bytes.has(b) and ns.out0 != DEAD_STATE) {
                try self.seeds_buf.append(self.allocator, ns.out0);
            }
        }
        if (self.seeds_buf.items.len == 0) {
            self.dfa_states.items[state].trans[b] = DEAD_STATE;
            return null;
        }

        try self.computeEpsilonClosure(self.seeds_buf.items, false, &self.closure_out);
        if (self.closure_out.items.len == 0) {
            self.dfa_states.items[state].trans[b] = DEAD_STATE;
            return null;
        }

        const next_id = try self.internDfaState(self.closure_out.items);
        self.dfa_states.items[state].trans[b] = next_id;
        return if (next_id == DEAD_STATE) null else next_id;
    }

    pub fn advanceSlice(self: *CompiledRegex, state: u32, bytes: []const u8) RegexError!?u32 {
        var cur = state;
        for (bytes) |b| {
            cur = (try self.advanceByte(cur, b)) orelse return null;
        }
        return cur;
    }

    pub inline fn isAccepting(self: *const CompiledRegex, state: u32) bool {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return false;
        return self.dfa_states.items[state].is_accepting;
    }

    pub inline fn hasOutgoingBytes(self: *const CompiledRegex, state: u32) bool {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return false;
        return !self.dfa_states.items[state].allowed_bytes.isEmpty();
    }

    pub fn fillAllowedFirstBytes(self: *const CompiledRegex, state: u32, out: *[256]bool) void {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return;
        self.dfa_states.items[state].allowed_bytes.fillBools(out);
    }

    /// Marks every byte that appears on any NFA byte-set transition of this regex.
    pub fn collectAllBytes(self: *const CompiledRegex, out: *[256]bool) void {
        for (self.nfa) |st| {
            if (st.op == .byte_set) {
                st.bytes.fillBools(out);
            }
        }
    }

    fn isSelfLoopOnBytes(self: *CompiledRegex, state: u32, bytes: []const u8) RegexError!bool {
        for (bytes) |b| {
            const nxt = (try self.advanceByte(state, b)) orelse return false;
            if (nxt != state) return false;
        }
        return true;
    }

    /// Returns a bitmask of `PURE_CLASS_*` classes on which `state` strictly
    /// self-loops (`advanceByte(state, b) == state` for every byte in the class).
    /// Memoized per DFA state.
    pub fn detectSelfLoopClasses(self: *CompiledRegex, state: u32) RegexError!u8 {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return 0;
        const cached = self.dfa_states.items[state].self_loop_classes;
        if (cached != SELF_LOOP_UNCOMPUTED) return cached;

        const allowed = self.dfa_states.items[state].allowed_bytes;
        var mask: u8 = 0;

        if (allowed.containsAll(JSON_PLAIN_BYTE_SET)) {
            if (try self.isSelfLoopOnBytes(state, &JSON_PLAIN_BYTES)) {
                mask |= PURE_CLASS_JSON_PLAIN | PURE_CLASS_IDENT | PURE_CLASS_DIGITS;
            }
        }
        if ((mask & PURE_CLASS_IDENT) == 0 and allowed.containsAll(IDENT_BYTE_SET)) {
            if (try self.isSelfLoopOnBytes(state, &IDENT_BYTES)) {
                mask |= PURE_CLASS_IDENT | PURE_CLASS_DIGITS;
            }
        }
        if ((mask & PURE_CLASS_DIGITS) == 0 and allowed.containsAll(DIGITS_BYTE_SET)) {
            if (try self.isSelfLoopOnBytes(state, &DIGITS_BYTES)) {
                mask |= PURE_CLASS_DIGITS;
            }
        }
        if (allowed.containsAll(WS_BYTE_SET)) {
            if (try self.isSelfLoopOnBytes(state, &WS_BYTES)) {
                mask |= PURE_CLASS_WS;
            }
        }

        self.dfa_states.items[state].self_loop_classes = mask;
        return mask;
    }

    fn entersSelfLoopOnClass(
        self: *CompiledRegex,
        state: u32,
        bytes: []const u8,
        class_bit: u8,
    ) RegexError!bool {
        for (bytes) |b| {
            const nxt = (try self.advanceByte(state, b)) orelse return false;
            const sl = try self.detectSelfLoopClasses(nxt);
            if ((sl & class_bit) == 0) return false;
        }
        return true;
    }

    /// Returns a bitmask of `PURE_CLASS_*` classes such that every byte `b` in
    /// the class transitions `state` into a state that self-loops on that class.
    /// Covers both immediate self-loops (`q -> q`) and one-step entry (`[0-9]+`,
    /// `[ \t\r\n]+`). Memoized per DFA state.
    pub fn detectEnterSelfLoopClasses(self: *CompiledRegex, state: u32) RegexError!u8 {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return 0;
        const cached = self.dfa_states.items[state].enter_self_loop_classes;
        if (cached != SELF_LOOP_UNCOMPUTED) return cached;

        var mask = try self.detectSelfLoopClasses(state);
        const allowed = self.dfa_states.items[state].allowed_bytes;

        if ((mask & PURE_CLASS_JSON_PLAIN) == 0 and allowed.containsAll(JSON_PLAIN_BYTE_SET)) {
            if (try self.entersSelfLoopOnClass(state, &JSON_PLAIN_BYTES, PURE_CLASS_JSON_PLAIN)) {
                mask |= PURE_CLASS_JSON_PLAIN | PURE_CLASS_IDENT | PURE_CLASS_DIGITS;
            }
        }
        if ((mask & PURE_CLASS_IDENT) == 0 and allowed.containsAll(IDENT_BYTE_SET)) {
            if (try self.entersSelfLoopOnClass(state, &IDENT_BYTES, PURE_CLASS_IDENT)) {
                mask |= PURE_CLASS_IDENT | PURE_CLASS_DIGITS;
            }
        }
        if ((mask & PURE_CLASS_DIGITS) == 0 and allowed.containsAll(DIGITS_BYTE_SET)) {
            if (try self.entersSelfLoopOnClass(state, &DIGITS_BYTES, PURE_CLASS_DIGITS)) {
                mask |= PURE_CLASS_DIGITS;
            }
        }
        if ((mask & PURE_CLASS_WS) == 0 and allowed.containsAll(WS_BYTE_SET)) {
            if (try self.entersSelfLoopOnClass(state, &WS_BYTES, PURE_CLASS_WS)) {
                mask |= PURE_CLASS_WS;
            }
        }

        self.dfa_states.items[state].enter_self_loop_classes = mask;
        return mask;
    }

    pub fn fullMatch(self: *CompiledRegex, input: []const u8) RegexError!bool {
        const s0 = self.startState();
        if (s0 == DEAD_STATE) return false;
        const s_end = (try self.advanceSlice(s0, input)) orelse return false;
        return self.isAccepting(s_end);
    }

    pub fn canMatchPrefix(self: *CompiledRegex, input: []const u8) RegexError!bool {
        const s0 = self.startState();
        if (s0 == DEAD_STATE) return false;
        return (try self.advanceSlice(s0, input)) != null;
    }

    pub fn lookupCachedMask(
        self: *CompiledRegex,
        state: u32,
        vocab: *const TokenVocabView,
    ) ?*const MaskCacheEntry {
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) return null;
        return self.mask_cache.lookup(state, @intFromPtr(vocab), vocab.bitmap_words);
    }

    /// Computes a token bitmask directly without consulting or updating `mask_cache`.
    /// Uses precomputed pure-ASCII class fast-accept masks when available on `vocab`.
    pub fn computeTokenMaskNoCache(
        self: *CompiledRegex,
        state: u32,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) RegexError!MaskFillResult {
        const bw = vocab.bitmap_words;
        std.debug.assert(out_words.len >= bw);
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) {
            @memset(out_words[0..bw], 0);
            return .{
                .allowed_count = 0,
                .mask_wyhash = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw])),
                .all_ones = (vocab.vocab_size == 0),
            };
        }

        const skip_class_bits: u8 = if (vocab.has_pure_masks)
            try self.detectEnterSelfLoopClasses(state)
        else
            0;

        var allowed = applyPureClassMasks(vocab, skip_class_bits, out_words[0..bw]);
        const pure_cls = vocab.tok_pure_class;

        var first_bytes: [256]bool = [_]bool{false} ** 256;
        self.fillAllowedFirstBytes(state, &first_bytes);

        for (0..256) |bi| {
            if (!first_bytes[bi]) continue;
            const b0: u8 = @intCast(bi);
            const bucket = vocab.firstByteBucket(b0);
            if (bucket.len == 0) continue;
            const s1 = (try self.advanceByte(state, b0)) orelse continue;
            const bucket_may_skip = skip_class_bits != 0 and (bytePureClassBits(b0) & skip_class_bits) != 0;

            if (bucket_may_skip) {
                for (bucket) |tid| {
                    if ((pure_cls[tid] & skip_class_bits) != 0) continue;
                    const bytes = vocab.tokenBytes(tid);
                    if (bytes.len == 1) {
                        setMaskBit(out_words, tid);
                        allowed += 1;
                        continue;
                    }
                    if ((try self.advanceSlice(s1, bytes[1..])) != null) {
                        setMaskBit(out_words, tid);
                        allowed += 1;
                    }
                }
            } else {
                for (bucket) |tid| {
                    const bytes = vocab.tokenBytes(tid);
                    if (bytes.len == 1) {
                        setMaskBit(out_words, tid);
                        allowed += 1;
                        continue;
                    }
                    if ((try self.advanceSlice(s1, bytes[1..])) != null) {
                        setMaskBit(out_words, tid);
                        allowed += 1;
                    }
                }
            }
        }

        if (self.isAccepting(state)) {
            for (vocab.eos_ids) |eid| {
                if (eid < vocab.vocab_size and !getMaskBit(out_words, eid)) {
                    setMaskBit(out_words, eid);
                    allowed += 1;
                }
            }
        }

        clearPaddingBits(vocab.vocab_size, out_words[0..bw]);
        const all_ones = isAllOnesMask(vocab.vocab_size, out_words[0..bw]);
        const wy = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw]));
        return .{
            .allowed_count = allowed,
            .mask_wyhash = wy,
            .all_ones = all_ones,
        };
    }

    /// Projects active lazy-DFA state onto a packed u32 token bitmask and
    /// returns the allowed count, precomputed Wyhash, and all-ones flag.
    pub fn fillTokenMaskHashed(
        self: *CompiledRegex,
        state: u32,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) RegexError!MaskFillResult {
        const bw = vocab.bitmap_words;
        std.debug.assert(out_words.len >= bw);
        if (state == DEAD_STATE or state >= self.dfa_states.items.len) {
            @memset(out_words[0..bw], 0);
            return .{
                .allowed_count = 0,
                .mask_wyhash = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw])),
                .all_ones = (vocab.vocab_size == 0),
            };
        }

        const vocab_ptr = @intFromPtr(vocab);
        if (self.mask_cache.lookup(state, vocab_ptr, bw)) |hit| {
            @memcpy(out_words[0..bw], hit.bits);
            return .{
                .allowed_count = hit.allowed_count,
                .mask_wyhash = hit.mask_wyhash,
                .all_ones = hit.all_ones,
            };
        }

        const res = try self.computeTokenMaskNoCache(state, vocab, out_words);
        try self.mask_cache.insertWithHash(
            self.allocator,
            state,
            vocab_ptr,
            out_words[0..bw],
            res.allowed_count,
            res.all_ones,
            res.mask_wyhash,
        );
        return res;
    }

    /// Projects active lazy-DFA state onto a packed u32 token bitmask using
    /// `vocab`'s first-byte CSR and an O(1) hash-indexed 256-entry LRU cache.
    pub fn fillTokenMask(
        self: *CompiledRegex,
        state: u32,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) RegexError!usize {
        const res = try self.fillTokenMaskHashed(state, vocab, out_words);
        return res.allowed_count;
    }
};

// =============================================================================
// 6. RegexEvaluator & O(1) Speculative Cursor
// =============================================================================

pub const RegexCursor = struct {
    state: u32,
    finished: bool = false,
};

pub const RegexStepResult = union(enum) {
    advanced: RegexCursor,
    finished,
    invalid,
};

pub const RegexEvaluator = struct {
    allocator: std.mem.Allocator,
    compiled: *CompiledRegex,
    owns_compiled: bool,
    shared: ?*SharedCompiledRegex = null,
    cursor: RegexCursor,

    pub fn init(allocator: std.mem.Allocator, pattern: []const u8) RegexError!RegexEvaluator {
        const ptr = try allocator.create(CompiledRegex);
        errdefer allocator.destroy(ptr);
        ptr.* = try CompiledRegex.compile(allocator, pattern);
        return .{
            .allocator = allocator,
            .compiled = ptr,
            .owns_compiled = true,
            .shared = null,
            .cursor = .{ .state = ptr.startState(), .finished = false },
        };
    }

    pub fn initBorrowed(allocator: std.mem.Allocator, compiled: *CompiledRegex) RegexEvaluator {
        return .{
            .allocator = allocator,
            .compiled = compiled,
            .owns_compiled = false,
            .shared = null,
            .cursor = .{ .state = compiled.startState(), .finished = false },
        };
    }

    /// Creates an evaluator backed by a ref-counted `SharedCompiledRegex` with
    /// thread-safe lazy DFA synchronization and cross-request warmed mask cache.
    pub fn initShared(allocator: std.mem.Allocator, shared: *SharedCompiledRegex) RegexEvaluator {
        shared.acquire();
        return .{
            .allocator = allocator,
            .compiled = &shared.compiled,
            .owns_compiled = false,
            .shared = shared,
            .cursor = .{ .state = shared.compiled.startState(), .finished = false },
        };
    }

    pub fn deinit(self: *RegexEvaluator) void {
        if (self.shared) |sh| {
            sh.release();
            self.shared = null;
        } else if (self.owns_compiled) {
            self.compiled.deinit();
            self.allocator.destroy(self.compiled);
        }
    }

    /// O(1) cursor snapshot (copies u32 state + bool).
    pub inline fn cloneCursor(self: *const RegexEvaluator) RegexCursor {
        return self.cursor;
    }

    pub inline fn restoreCursor(self: *RegexEvaluator, c: RegexCursor) void {
        self.cursor = c;
    }

    pub fn stepToken(
        self: *RegexEvaluator,
        c: RegexCursor,
        vocab: *const TokenVocabView,
        tok_id: i32,
    ) RegexError!RegexStepResult {
        if (c.finished or tok_id < 0) return .invalid;
        const utok: u32 = @intCast(tok_id);
        if (self.shared) |sh| {
            sh.dfa_mu.lock();
            defer sh.dfa_mu.unlock();
            return self.stepTokenUnlocked(c, vocab, utok);
        }
        return self.stepTokenUnlocked(c, vocab, utok);
    }

    fn stepTokenUnlocked(
        self: *RegexEvaluator,
        c: RegexCursor,
        vocab: *const TokenVocabView,
        utok: u32,
    ) RegexError!RegexStepResult {
        if (vocab.isEosToken(utok)) {
            if (self.compiled.isAccepting(c.state)) return .finished;
            return .invalid;
        }
        const bytes = vocab.tokenBytes(utok);
        if (bytes.len == 0) return .invalid;
        const next_s = (try self.compiled.advanceSlice(c.state, bytes)) orelse return .invalid;
        return .{ .advanced = .{ .state = next_s, .finished = false } };
    }

    pub fn advanceToken(
        self: *RegexEvaluator,
        vocab: *const TokenVocabView,
        tok_id: i32,
    ) RegexError!RegexStepResult {
        const res = try self.stepToken(self.cursor, vocab, tok_id);
        switch (res) {
            .advanced => |nc| self.cursor = nc,
            .finished => self.cursor.finished = true,
            .invalid => {},
        }
        return res;
    }

    pub fn fillMaskForCursorHashed(
        self: *RegexEvaluator,
        c: RegexCursor,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) RegexError!MaskFillResult {
        const bw = vocab.bitmap_words;
        std.debug.assert(out_words.len >= bw);
        if (c.finished) {
            @memset(out_words[0..bw], 0);
            return .{
                .allowed_count = 0,
                .mask_wyhash = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(out_words[0..bw])),
                .all_ones = (vocab.vocab_size == 0),
            };
        }
        if (self.shared) |sh| {
            const vocab_ptr = @intFromPtr(vocab);
            if (sh.shared_cache.lookupCopy(c.state, vocab_ptr, out_words[0..bw])) |hit| {
                return hit;
            }
            const res = blk: {
                sh.dfa_mu.lock();
                defer sh.dfa_mu.unlock();
                break :blk try self.compiled.computeTokenMaskNoCache(c.state, vocab, out_words);
            };
            try sh.shared_cache.insert(c.state, vocab_ptr, out_words[0..bw], res);
            return res;
        }
        return self.compiled.fillTokenMaskHashed(c.state, vocab, out_words);
    }

    pub fn fillMaskForCursor(
        self: *RegexEvaluator,
        c: RegexCursor,
        vocab: *const TokenVocabView,
        out_words: []u32,
    ) RegexError!usize {
        const res = try self.fillMaskForCursorHashed(c, vocab, out_words);
        return res.allowed_count;
    }

    pub fn isAllOnesForCursor(self: *RegexEvaluator, c: RegexCursor, vocab: *const TokenVocabView) bool {
        if (c.finished) return false;
        if (self.shared) |sh| {
            return sh.shared_cache.isAllOnes(c.state, @intFromPtr(vocab), vocab.bitmap_words);
        }
        if (self.compiled.mask_cache.lookup(c.state, @intFromPtr(vocab), vocab.bitmap_words)) |hit| {
            return hit.all_ones;
        }
        return false;
    }
};

// =============================================================================
// 7. Unit Tests
// =============================================================================

test "grammar_regex: literals, classes, escapes, quantifiers, alternation, groups, anchors" {
    const alloc = std.testing.allocator;

    {
        var rx = try CompiledRegex.compile(alloc, "^[A-Z]{2}-[0-9]{3,4}(?:-[a-z]+)?$");
        defer rx.deinit();
        try std.testing.expect(try rx.fullMatch("AB-123"));
        try std.testing.expect(try rx.fullMatch("ZZ-0042-xyz"));
        try std.testing.expect(!try rx.fullMatch("A-123"));
        try std.testing.expect(!try rx.fullMatch("AB-12345"));
        try std.testing.expect(!try rx.fullMatch("ab-123"));
        try std.testing.expect(!try rx.fullMatch("AB-123-"));
    }

    {
        var rx = try CompiledRegex.compile(alloc, "\\d+\\s+\\w+\\S");
        defer rx.deinit();
        try std.testing.expect(try rx.fullMatch("42 \tfoo_1!"));
        try std.testing.expect(!try rx.fullMatch("42 foo "));
        try std.testing.expect(!try rx.fullMatch("abc 123"));
    }

    {
        var rx = try CompiledRegex.compile(alloc, "a\\nb\\tc\\r\\\\d\\x41\\u00e9\\u4e2d");
        defer rx.deinit();
        try std.testing.expect(try rx.fullMatch("a\nb\tc\r\\dA\xC3\xA9\xE4\xB8\xAD"));
        try std.testing.expect(!try rx.fullMatch("a\nb\tc\r\\dA\xC3\xA8\xE4\xB8\xAD"));
    }

    {
        // Anchors in the middle / loops
        var rx = try CompiledRegex.compile(alloc, "(^a|b)+");
        defer rx.deinit();
        try std.testing.expect(try rx.fullMatch("abbb"));
        try std.testing.expect(try rx.fullMatch("bbb"));
        try std.testing.expect(!try rx.fullMatch("ba"));
        try std.testing.expect(!try rx.fullMatch("aa"));

        var rx_empty = try CompiledRegex.compile(alloc, "^$");
        defer rx_empty.deinit();
        try std.testing.expect(try rx_empty.fullMatch(""));
        try std.testing.expect(!try rx_empty.fullMatch("a"));

        var rx_dead = try CompiledRegex.compile(alloc, "a$b");
        defer rx_dead.deinit();
        try std.testing.expect(!try rx_dead.fullMatch("ab"));
        try std.testing.expect(!try rx_dead.fullMatch("a"));
    }
}

test "grammar_regex: UTF-8 safety for dot and negated classes across split BPE bytes" {
    const alloc = std.testing.allocator;

    // '.' matches 1 UTF-8 codepoint (not 1 raw byte), rejects '\n' and invalid UTF-8
    var rx = try CompiledRegex.compile(alloc, "^.{2}$");
    defer rx.deinit();
    try std.testing.expect(try rx.fullMatch("ab"));
    try std.testing.expect(try rx.fullMatch("é中")); // 2 + 3 = 5 bytes, 2 codepoints
    try std.testing.expect(!try rx.fullMatch("a\n"));
    try std.testing.expect(!try rx.fullMatch("中")); // 3 bytes, only 1 codepoint
    try std.testing.expect(!try rx.fullMatch("\x80\x81")); // invalid UTF-8 continuation bytes

    // Split multi-byte UTF-8 across two chunks (simulating byte-level BPE tokens)
    const s0 = rx.startState();
    const s1 = (try rx.advanceSlice(s0, "\xC3")).?; // first byte of 'é'
    try std.testing.expect(!rx.isAccepting(s1));
    const s2 = (try rx.advanceSlice(s1, "\xA9\xE4\xB8")).?; // rest of 'é' + 2 bytes of '中'
    try std.testing.expect(!rx.isAccepting(s2));
    const s3 = (try rx.advanceSlice(s2, "\xAD")).?; // last byte of '中'
    try std.testing.expect(rx.isAccepting(s3));

    // Negated ASCII class accepts UTF-8 codepoints and excludes control chars / quotes
    var rx_str = try CompiledRegex.compile(alloc, "\"[^\"\\\\\\x00-\\x1f]*\"");
    defer rx_str.deinit();
    try std.testing.expect(try rx_str.fullMatch("\"hello 世界\""));
    try std.testing.expect(!try rx_str.fullMatch("\"bad\nline\""));
    try std.testing.expect(!try rx_str.fullMatch("\"bad\"quote\""));
}

test "grammar_regex: intersection compiles exact product language" {
    const alloc = std.testing.allocator;
    var rx = try CompiledRegex.compileIntersection(alloc, "^[a-z0-9_]+$", "^.{3,5}$");
    defer rx.deinit();
    try std.testing.expect(!try rx.fullMatch("ab"));
    try std.testing.expect(try rx.fullMatch("abc"));
    try std.testing.expect(try rx.fullMatch("a_34z"));
    try std.testing.expect(!try rx.fullMatch("abcdef"));
    try std.testing.expect(!try rx.fullMatch("ABC"));
}

test "grammar_regex: TokenVocabView CSR mask projection, cache hit, and O(1) cursor clone" {
    const alloc = std.testing.allocator;
    const slices = [_][]const u8{
        "<eos>", // 0 (EOS)
        "yes", // 1
        "ye", // 2
        "s", // 3
        "no", // 4
        "nope", // 5
        "y", // 6
        "es", // 7
        "x", // 8
    };
    const specials = [_]bool{ true, false, false, false, false, false, false, false, false };
    var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
    defer vocab.deinit(alloc);

    var eval = try RegexEvaluator.init(alloc, "^(yes|no)$");
    defer eval.deinit();

    var mask = [_]u32{0} ** 2;
    const c0 = eval.cloneCursor();
    const n0 = try eval.fillMaskForCursor(c0, &vocab, &mask);
    // Allowed at start: "yes"(1), "ye"(2), "no"(4), "y"(6) => 4 tokens (EOS not allowed, "nope" rejected)
    try std.testing.expectEqual(@as(usize, 4), n0);
    try std.testing.expect(!getMaskBit(&mask, 0));
    try std.testing.expect(getMaskBit(&mask, 1));
    try std.testing.expect(getMaskBit(&mask, 2));
    try std.testing.expect(!getMaskBit(&mask, 3));
    try std.testing.expect(getMaskBit(&mask, 4));
    try std.testing.expect(!getMaskBit(&mask, 5));
    try std.testing.expect(getMaskBit(&mask, 6));
    try std.testing.expect(!getMaskBit(&mask, 7));

    // Speculative fork: advance branch A with "ye"(2) and branch B with "y"(6) without mutating c0
    const res_a = try eval.stepToken(c0, &vocab, 2);
    const ca = switch (res_a) {
        .advanced => |c| c,
        else => unreachable,
    };
    const na = try eval.fillMaskForCursor(ca, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), na); // only "s"(3)
    try std.testing.expect(getMaskBit(&mask, 3));

    const res_b = try eval.stepToken(c0, &vocab, 6);
    const cb = switch (res_b) {
        .advanced => |c| c,
        else => unreachable,
    };
    const nb = try eval.fillMaskForCursor(cb, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), nb); // only "es"(7)
    try std.testing.expect(getMaskBit(&mask, 7));

    // Complete branch A with "s"(3) -> now only EOS(0) is allowed
    const res_a2 = try eval.stepToken(ca, &vocab, 3);
    const ca2 = switch (res_a2) {
        .advanced => |c| c,
        else => unreachable,
    };
    const na2 = try eval.fillMaskForCursor(ca2, &vocab, &mask);
    try std.testing.expectEqual(@as(usize, 1), na2);
    try std.testing.expect(getMaskBit(&mask, 0));

    // Stepping EOS finishes cleanly
    try std.testing.expectEqual(RegexStepResult.finished, try eval.stepToken(ca2, &vocab, 0));

    // Cache hit verification on c0
    const n0_cached = try eval.fillMaskForCursor(c0, &vocab, &mask);
    try std.testing.expectEqual(n0, n0_cached);
}

test "grammar_regex: bounded state limit fails closed on exponential blowup" {
    const alloc = std.testing.allocator;
    // Classic NFA->DFA blowup: [ab]*a[ab]{16} has 2^17 = 131072 DFA states (> MAX_DFA_STATES=16384)
    var rx = try CompiledRegex.compile(alloc, "[ab]*a[ab]{16}");
    defer rx.deinit();

    // Exploring all prefixes of length 17 must eventually hit RegexStateLimitExceeded
    var err_hit = false;
    var stack = std.ArrayListUnmanaged(struct { s: u32, depth: u8 }){};
    defer stack.deinit(alloc);
    try stack.append(alloc, .{ .s = rx.startState(), .depth = 0 });
    while (stack.items.len > 0) {
        const cur = stack.pop().?;
        if (cur.depth >= 17) continue;
        for ([_]u8{ 'a', 'b' }) |ch| {
            const nxt = rx.advanceByte(cur.s, ch) catch |err| {
                try std.testing.expectEqual(error.RegexStateLimitExceeded, err);
                err_hit = true;
                break;
            };
            if (nxt) |ns| {
                try stack.append(alloc, .{ .s = ns, .depth = cur.depth + 1 });
            }
        }
        if (err_hit) break;
    }
    try std.testing.expect(err_hit);
}

test "grammar_regex: chained quantifiers rejected without stack overflow and lazy suffixes preserved" {
    const alloc = std.testing.allocator;

    // 4000 chained '?' quantifiers must fail cleanly in O(1) without stack overflow
    var huge = try alloc.alloc(u8, 4001);
    defer alloc.free(huge);
    huge[0] = 'a';
    @memset(huge[1..], '?');
    try std.testing.expectError(error.InvalidRegex, CompiledRegex.compile(alloc, huge));

    // Standard chained quantifier syntax errors
    const invalid_cases = [_][]const u8{
        "a??",
        "a**",
        "a+*",
        "a*+",
        "a?+",
        "a?*",
        "a{1}{2}",
        "a*??",
        "a+??",
        "a{1,2}??",
        "a*?+",
        "a*{1}",
    };
    for (invalid_cases) |pat| {
        try std.testing.expectError(error.InvalidRegex, CompiledRegex.compile(alloc, pat));
    }

    // Valid lazy quantifiers and parenthesized nesting still compile and match accurately
    {
        var rx = try CompiledRegex.compile(alloc, "^a*?b+?c{1,2}?$");
        defer rx.deinit();
        try std.testing.expect(try rx.fullMatch("bc"));
        try std.testing.expect(try rx.fullMatch("aaabbbcc"));
        try std.testing.expect(!try rx.fullMatch("ac"));
        try std.testing.expect(!try rx.fullMatch("bccc"));
    }

    // Defense-in-depth: compileAstToNfa caps recursion depth directly at MAX_PARSE_DEPTH
    {
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const aa = arena.allocator();

        var node: AstNode = .{ .literal_byte = 'a' };
        for (0..MAX_PARSE_DEPTH + 1) |_| {
            const child = try aa.create(AstNode);
            child.* = node;
            node = .{ .repeat = .{ .child = child, .min = 0, .max = 1 } };
        }
        var builder = NfaBuilder{ .allocator = alloc };
        defer builder.deinit();
        try std.testing.expectError(error.RegexTooComplex, compileAstToNfa(aa, &builder, node, 0));
    }
}

test "grammar_regex: MaskCache.insert handles OOM on resize without double-free" {
    const base_alloc = std.testing.allocator;
    var cache = MaskCache{};
    defer cache.deinit(base_alloc);

    // Fill all slots with 2-word masks so the next insert evicts a valid slot
    const small_bits = [_]u32{ 0xAAAA_AAAA, 0x5555_5555 };
    for (0..MASK_CACHE_CAPACITY) |i| {
        try cache.insert(base_alloc, @intCast(i), 1, &small_bits, 32, false);
    }

    // Force immediate OOM when reallocating the victim slot to a 4-word mask
    var fail_alloc = std.testing.FailingAllocator.init(base_alloc, .{ .fail_index = 0 });
    const larger_bits = [_]u32{ 1, 2, 3, 4 };
    try std.testing.expectError(
        error.OutOfMemory,
        cache.insert(fail_alloc.allocator(), 9999, 2, &larger_bits, 4, false),
    );
    // Victim slot must be invalidated and cleared so cache.deinit never double-frees
    try std.testing.expect(cache.lookup(0, 1, small_bits.len) == null);

    // CompiledRegex.compile OOM safety across all allocation sites (including initFromNfa)
    try std.testing.checkAllAllocationFailures(base_alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var rx = try CompiledRegex.compile(a, "^[a-z]+(?:-[0-9]{1,3})?$");
            rx.deinit();
        }
    }.run, .{});
}

test "grammar_regex: nfa_pool ceiling and compileIntersection ceilings fail closed cleanly" {
    const alloc = std.testing.allocator;

    // 1a. compileIntersection fails closed when product states exceed MAX_INTERSECTION_STATES (2048):
    //     [ab]*a[ab]{11} has 2^12 = 4096 DFA states (> 2048).
    try std.testing.expectError(
        error.RegexStateLimitExceeded,
        CompiledRegex.compileIntersection(alloc, "[ab]*a[ab]{11}", "[ab]*"),
    );

    // 1b. compileIntersection fails closed when product edges/steps exceed MAX_INTERSECTION_EDGES (65_536):
    //     800 states x 95 printable ASCII bytes = 76_000 edges (> 65_536) while states (801) < 2048.
    try std.testing.expectError(
        error.RegexStateLimitExceeded,
        CompiledRegex.compileIntersection(alloc, "[ -~]{800}", "[ -~]*"),
    );

    // 2. nfa_pool ceiling (MAX_NFA_POOL_U32) fails closed cleanly before unbounded growth
    //    Construct a compiled regex and saturate its nfa_pool close to MAX_NFA_POOL_U32.
    {
        var rx = try CompiledRegex.compile(alloc, "[ab]*a[ab]{8}");
        defer rx.deinit();
        // Pre-fill nfa_pool near ceiling to verify internDfaState enforces MAX_NFA_POOL_U32
        const old_len = rx.nfa_pool.items.len;
        const fill_len = MAX_NFA_POOL_U32 - 2;
        try rx.nfa_pool.resize(alloc, fill_len);
        @memset(rx.nfa_pool.items[old_len..fill_len], 0);
        // Any new multi-NFA-state DFA transition exceeding MAX_NFA_POOL_U32 must fail closed
        var hit_limit = false;
        var cur = rx.startState();
        for ("aaaaaaaaaa") |ch| {
            const nxt = rx.advanceByte(cur, ch) catch |err| {
                try std.testing.expectEqual(error.RegexStateLimitExceeded, err);
                hit_limit = true;
                break;
            };
            cur = nxt orelse break;
        }
        try std.testing.expect(hit_limit);
    }
}

test "grammar_regex: parseClassItem rejects non-ASCII escaped bytes" {
    const alloc = std.testing.allocator;
    // Raw non-ASCII UTF-8 byte immediately following '\' inside [...]
    const bad_class = "[\\\xC3\xA9]";
    try std.testing.expectError(error.InvalidRegex, CompiledRegex.compile(alloc, bad_class));

    // Hex and Unicode escapes inside [...] remain valid
    var rx = try CompiledRegex.compile(alloc, "[\\u00e9\\x41]");
    defer rx.deinit();
    try std.testing.expect(try rx.fullMatch("A"));
    try std.testing.expect(try rx.fullMatch("\xC3\xA9"));
    try std.testing.expect(!try rx.fullMatch("B"));
}

fn refFillRegexTokenMask(
    rx: *CompiledRegex,
    state: u32,
    vocab: *const TokenVocabView,
    out_words: []u32,
) RegexError!usize {
    const bw = vocab.bitmap_words;
    @memset(out_words[0..bw], 0);
    if (state == DEAD_STATE or state >= rx.dfa_states.items.len) return 0;

    var allowed: usize = 0;
    for (0..vocab.tok_count) |tid| {
        if (!vocab.isTextToken(tid)) continue;
        const bytes = vocab.tokenBytes(tid);
        if (bytes.len == 0) continue;
        if ((try rx.advanceSlice(state, bytes)) != null) {
            setMaskBit(out_words, tid);
            allowed += 1;
        }
    }
    if (rx.isAccepting(state)) {
        for (vocab.eos_ids) |eid| {
            if (eid < vocab.vocab_size and !getMaskBit(out_words, eid)) {
                setMaskBit(out_words, eid);
                allowed += 1;
            }
        }
    }
    clearPaddingBits(vocab.vocab_size, out_words[0..bw]);
    return allowed;
}

test "grammar_regex: differential self-loop fast-path matches slow reference bit-for-bit" {
    const alloc = std.testing.allocator;

    var token_list = std.ArrayListUnmanaged([]const u8){};
    defer token_list.deinit(alloc);
    var specials = std.ArrayListUnmanaged(bool){};
    defer specials.deinit(alloc);

    // Special / EOS / empty tokens
    try token_list.appendSlice(alloc, &.{ "<eos>", "<bos>", "", "<pad>" });
    try specials.appendSlice(alloc, &.{ true, true, false, true });

    // Single-byte tokens spanning ASCII control, printable, DEL, and UTF-8 bytes
    var single_bytes_storage: [256][1]u8 = undefined;
    for (0..256) |bi| {
        single_bytes_storage[bi] = .{@intCast(bi)};
        try token_list.append(alloc, single_bytes_storage[bi][0..]);
        try specials.append(alloc, false);
    }

    // Realistic multi-byte BPE tokens spanning all 4 pure classes, boundaries, escapes, and UTF-8
    const extra_tokens = [_][]const u8{
        // Pure json_plain_ascii
        "hello",       " world",           "hello world!",       "foo-bar.baz",
        "key: value",  "a+b=c",            "(",                  ")",
        "...",         "   ",              "JSON_PLAIN_1",       "~`!@#$%^&*()_+",
        // Pure digits
        "0",           "00",               "01",                 "123",
        "9876543210",  "42",               "007",
        // Pure ident
                       "foo",
        "bar_123",     "_init_",           "SELECT",             "CamelCase9",
        "x_y_z",
        // Pure ws
              "  ",               "\t\t",               "\r\n",
        " \t\r\n",     "\n  ",             "\r",                 "\n\n",
        // Boundary / mixed / escape / control / DEL
        "\"hello",     "hello\"",          "\"hello\"",          "\"\"",
        "a\"b",        "a\\nb",            "\\n",                "\\t",
        "\\\"",        "\\\\",             "\\u0041",            "\\u00",
        "\\uZZZZ",     "\\q",              "bad\nline",          "bad\x00nul",
        "bad\x1fctrl", "DEL\x7f",          "123abc",             " 123",
        "-42",         "3.14e-2",          "0.5",                "\"a\":",
        "\",",         "\"}",              "12,34]",             "true,",
        // Multi-byte UTF-8 and split BPE UTF-8 fragments
        "\xC3\xA9",    "\xE4\xB8\xAD",     "hello \xE4\xB8\xAD", "\"\xE4\xB8\xAD\"",
        "\xE4\xB8",    "\xAD",             "\xC3",               "\xA9",
        "\x80\x81",    "\xF0\x9F\x9A\x80", "a\xC3\xA9b",         "\xC3\xA9\"",
        "\\\xC3\xA9",
    };
    try token_list.appendSlice(alloc, &extra_tokens);
    for (0..extra_tokens.len) |_| try specials.append(alloc, false);

    // Extra padding beyond tok_count to validate padding-bit clearing
    const vocab_size = token_list.items.len + 7;
    var vocab = try TokenVocabView.initFromSlices(alloc, vocab_size, token_list.items, specials.items, &[_]u32{0});
    defer vocab.deinit(alloc);
    try std.testing.expect(vocab.has_pure_masks);

    // Also validate fromBorrowedCsr + initPrecomputedMasks produces identical masks
    var borrowed_vocab = TokenVocabView.fromBorrowedCsr(
        vocab.vocab_size,
        vocab.eos_ids,
        vocab.bytes_arena,
        vocab.tok_off,
        vocab.tok_len,
        vocab.tok_is_text,
        vocab.fb_offsets,
        vocab.fb_tokens,
    );
    defer borrowed_vocab.deinit(alloc);
    try borrowed_vocab.initPrecomputedMasks(alloc);
    try std.testing.expect(borrowed_vocab.has_pure_masks);
    try std.testing.expectEqualSlices(u32, vocab.json_plain_ascii_mask, borrowed_vocab.json_plain_ascii_mask);
    try std.testing.expectEqualSlices(u32, vocab.ascii_digits_mask, borrowed_vocab.ascii_digits_mask);
    try std.testing.expectEqualSlices(u32, vocab.ascii_ident_mask, borrowed_vocab.ascii_ident_mask);
    try std.testing.expectEqualSlices(u32, vocab.ascii_ws_mask, borrowed_vocab.ascii_ws_mask);
    try std.testing.expectEqualSlices(u8, vocab.tok_pure_class, borrowed_vocab.tok_pure_class);

    const bw = vocab.bitmap_words;
    const fast_mask = try alloc.alloc(u32, bw);
    defer alloc.free(fast_mask);
    const ref_mask = try alloc.alloc(u32, bw);
    defer alloc.free(ref_mask);

    const Case = struct {
        pat: []const u8,
        prefixes: []const []const u8,
        expect_fast_bits_on_idx: ?usize = null,
        expect_min_bits: u8 = 0,
    };
    const cases = [_]Case{
        .{
            .pat = "\"(?:[^\"\\\\\\x00-\\x1f]|\\\\(?:[\"\\\\/bfnrt]|u[0-9a-fA-F]{4}))*\"",
            .prefixes = &.{ "", "\"", "\"hello", "\"\\", "\"\\u00", "\"ok\"" },
            .expect_fast_bits_on_idx = 1,
            .expect_min_bits = PURE_CLASS_JSON_PLAIN,
        },
        .{
            .pat = "^[0-9]+$",
            .prefixes = &.{ "", "0", "123" },
            .expect_fast_bits_on_idx = 0,
            .expect_min_bits = PURE_CLASS_DIGITS,
        },
        .{
            .pat = "^-?(?:0|[1-9][0-9]*)$",
            .prefixes = &.{ "", "-", "0", "1", "-42" },
            .expect_fast_bits_on_idx = 3,
            .expect_min_bits = PURE_CLASS_DIGITS,
        },
        .{
            .pat = "^[a-zA-Z_][a-zA-Z0-9_]*$",
            .prefixes = &.{ "", "a", "_foo9" },
            .expect_fast_bits_on_idx = 1,
            .expect_min_bits = PURE_CLASS_IDENT,
        },
        .{
            .pat = "^[ \\t\\r\\n]+$",
            .prefixes = &.{ "", " ", "\r\n" },
            .expect_fast_bits_on_idx = 0,
            .expect_min_bits = PURE_CLASS_WS,
        },
        .{
            .pat = "^(?s).*$",
            .prefixes = &.{ "", "hello", "\n" },
            .expect_fast_bits_on_idx = 0,
            .expect_min_bits = PURE_CLASS_JSON_PLAIN | PURE_CLASS_WS,
        },
        .{
            .pat = "^.*$",
            .prefixes = &.{ "", "abc" },
            .expect_fast_bits_on_idx = 0,
            .expect_min_bits = PURE_CLASS_JSON_PLAIN,
        },
        .{
            .pat = "[ -~]*^x",
            .prefixes = &.{ "", "a" },
        },
        .{
            .pat = "a$b",
            .prefixes = &.{""},
        },
    };

    for (cases) |tc| {
        var rx = try CompiledRegex.compile(alloc, tc.pat);
        defer rx.deinit();

        for (tc.prefixes, 0..) |pref, pi| {
            const st_opt = try rx.advanceSlice(rx.startState(), pref);
            const st = st_opt orelse DEAD_STATE;

            if (tc.expect_fast_bits_on_idx) |eidx| {
                if (pi == eidx) {
                    const bits = try rx.detectEnterSelfLoopClasses(st);
                    try std.testing.expect((bits & tc.expect_min_bits) == tc.expect_min_bits);
                }
            }

            const fast_res = try rx.fillTokenMaskHashed(st, &vocab, fast_mask);
            const ref_cnt = try refFillRegexTokenMask(&rx, st, &vocab, ref_mask);

            try std.testing.expectEqual(ref_cnt, fast_res.allowed_count);
            try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
            const expected_hash = std.hash.Wyhash.hash(MASK_WYHASH_SEED, std.mem.sliceAsBytes(ref_mask));
            try std.testing.expectEqual(expected_hash, fast_res.mask_wyhash);
            try std.testing.expectEqual(isAllOnesMask(vocab.vocab_size, ref_mask), fast_res.all_ones);

            // Second call must hit the O(1) hash cache with identical metadata and bits
            const cached_res = try rx.fillTokenMaskHashed(st, &vocab, fast_mask);
            try std.testing.expectEqual(fast_res.allowed_count, cached_res.allowed_count);
            try std.testing.expectEqual(fast_res.mask_wyhash, cached_res.mask_wyhash);
            try std.testing.expectEqual(fast_res.all_ones, cached_res.all_ones);
            try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
        }
    }

    // Intersection regex differential check
    {
        var inter = try CompiledRegex.compileIntersection(alloc, "^[a-z0-9_]+$", "^.{2,5}$");
        defer inter.deinit();
        for ([_][]const u8{ "", "a", "ab", "abcde" }) |pref| {
            const st = (try inter.advanceSlice(inter.startState(), pref)) orelse DEAD_STATE;
            const fast_res = try inter.fillTokenMaskHashed(st, &vocab, fast_mask);
            const ref_cnt = try refFillRegexTokenMask(&inter, st, &vocab, ref_mask);
            try std.testing.expectEqual(ref_cnt, fast_res.allowed_count);
            try std.testing.expectEqualSlices(u32, ref_mask, fast_mask);
        }
    }
}

test "grammar_regex: O(1) MaskCache LRU ordering, SharedCompiledRegex concurrency, and vocab OOM safety" {
    const alloc = std.testing.allocator;

    // 1. Exact LRU touch/eviction order and in-place update on MaskCache
    {
        var cache = MaskCache{};
        defer cache.deinit(alloc);
        const bits_a = [_]u32{ 0x1111_1111, 0x2222_2222 };
        const bits_b = [_]u32{ 0x3333_3333, 0x4444_4444 };
        for (0..MASK_CACHE_CAPACITY) |i| {
            try cache.insert(alloc, @intCast(i), 7, &bits_a, 10, false);
        }
        try std.testing.expectEqual(@as(u16, MASK_CACHE_CAPACITY), cache.used_count);

        // Touch entry 0 so entry 1 becomes LRU victim
        try std.testing.expect(cache.lookup(0, 7, 2) != null);
        // Update entry 0 in place
        try cache.insert(alloc, 0, 7, &bits_b, 20, true);
        try std.testing.expectEqual(@as(u16, MASK_CACHE_CAPACITY), cache.used_count);
        const hit0 = cache.lookup(0, 7, 2).?;
        try std.testing.expectEqual(@as(u32, 20), hit0.allowed_count);
        try std.testing.expect(hit0.all_ones);
        try std.testing.expectEqualSlices(u32, &bits_b, hit0.bits);

        // Inserting one new entry evicts entry 1, keeping entry 0 intact
        try cache.insert(alloc, 9999, 7, &bits_a, 5, false);
        try std.testing.expect(cache.lookup(1, 7, 2) == null);
        try std.testing.expect(cache.lookup(0, 7, 2) != null);
        try std.testing.expect(cache.lookup(9999, 7, 2) != null);
    }

    // 2. TokenVocabView OOM safety across initFromSlices, initFromFlatTable, and initPrecomputedMasks
    const slices = [_][]const u8{ "<eos>", "hello", "123", "foo_1", " \t", "\"quoted\"" };
    const specials = [_]bool{ true, false, false, false, false, false };
    try std.testing.checkAllAllocationFailures(alloc, struct {
        fn run(a: std.mem.Allocator) !void {
            var v = try TokenVocabView.initFromSlices(a, slices.len + 3, &slices, &specials, &[_]u32{0});
            v.deinit(a);
        }
    }.run, .{});

    {
        var base = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
        defer base.deinit(alloc);
        try std.testing.checkAllAllocationFailures(alloc, struct {
            fn run(a: std.mem.Allocator, b: *const TokenVocabView) !void {
                var v = try TokenVocabView.initFromFlatTable(
                    a,
                    b.vocab_size,
                    b.eos_ids,
                    b.bytes_arena,
                    b.tok_off,
                    b.tok_len,
                    &specials,
                );
                v.deinit(a);
            }
        }.run, .{&base});
    }

    // 3. SharedCompiledRegex thread-safety + refcount lifetime
    {
        var vocab = try TokenVocabView.initFromSlices(alloc, slices.len, &slices, &specials, &[_]u32{0});
        defer vocab.deinit(alloc);

        var rx = try CompiledRegex.compile(alloc, "^[a-z0-9_ \t]+$");
        errdefer rx.deinit();
        const shared = try SharedCompiledRegex.create(alloc, rx);
        defer shared.release();

        const ThreadCtx = struct {
            shared: *SharedCompiledRegex,
            vocab: *const TokenVocabView,
            alloc: std.mem.Allocator,
            ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),

            fn run(ctx: *@This()) void {
                var ev = RegexEvaluator.initShared(ctx.alloc, ctx.shared);
                defer ev.deinit();
                var mask = [_]u32{0} ** 2;
                for (0..64) |_| {
                    const c0 = ev.cloneCursor();
                    const r0 = ev.fillMaskForCursorHashed(c0, ctx.vocab, &mask) catch {
                        ctx.ok.store(false, .release);
                        return;
                    };
                    if (r0.allowed_count != 4) {
                        ctx.ok.store(false, .release);
                        return;
                    }
                    const s1 = ev.stepToken(c0, ctx.vocab, 1) catch {
                        ctx.ok.store(false, .release);
                        return;
                    };
                    switch (s1) {
                        .advanced => |c1| {
                            const r1 = ev.fillMaskForCursorHashed(c1, ctx.vocab, &mask) catch {
                                ctx.ok.store(false, .release);
                                return;
                            };
                            if (r1.allowed_count != 5) {
                                ctx.ok.store(false, .release);
                                return;
                            }
                        },
                        else => {
                            ctx.ok.store(false, .release);
                            return;
                        },
                    }
                }
            }
        };

        var tctx = ThreadCtx{ .shared = shared, .vocab = &vocab, .alloc = alloc };
        var threads: [4]std.Thread = undefined;
        for (&threads) |*th| th.* = try std.Thread.spawn(.{}, ThreadCtx.run, .{&tctx});
        for (&threads) |*th| th.join();
        try std.testing.expect(tctx.ok.load(.acquire));
    }
}
