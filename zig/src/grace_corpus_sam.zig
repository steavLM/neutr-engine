// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// NeuTR-Strata Galaxy G2.4: Grace 20-Core External Corpus / Workspace Drafter
// =============================================================================
// Pure-Zig, strictly READ-ONLY shared external codebase & docs suffix index
// running entirely on Grace ARM64 CPU (ZERO GPU VRAM, ZERO cross-tenant leakage!):
//
//   * Walks a configured workspace/docs directory (`--grace-corpus-dir <path>`,
//     bounded by `--grace-corpus-max-mb 128`) or maps a pre-built read-only
//     binary snapshot (`PROT_READ | MAP_SHARED`, <1 ms zero-copy startup).
//   * Ingests either pre-tokenized `.bin` token streams or UTF-8 source/docs
//     files via an injected model-tokenizer callback (or deterministic fallback
//     byte/word tokenizer for standalone testing).
//   * Builds a compact 6-gram rolling-hash -> corpus-offset chained inverted
//     index (`head6` + `prev6`, matching `grace_soc.zig`'s fast O(1) design)
//     plus a lightweight 5-gram direct fallback table (`head5`) so matches
//     down to `match_len >= 5` resolve in <30 us on Turn-1 cold prompts!
//   * Strictly separates every file with `CORPUS_FILE_SEP = -1` sentinels so
//     neither backward suffix extension nor forward continuation extraction
//     can EVER cross a file boundary.
//   * Strictly immutable after construction (`*const GraceCorpusIndex`) —
//     100% lock-free & data-race-free across all 20 Grace Cortex-X925 cores,
//     and strictly read-only shared corpus -> ZERO cross-tenant leakage & 0.0 KL!
// =============================================================================
const std = @import("std");

pub const CORPUS_FILE_SEP: i32 = -1;
pub const CORPUS_MAX_TOKENS: usize = 16 * 1024 * 1024; // 16M tokens max
pub const CORPUS_DEFAULT_MAX_MB: usize = 128;
pub const CORPUS_MIN_MATCH_FLOOR: usize = 5;
pub const CORPUS_DEFAULT_MIN_MATCH: usize = 5;
pub const CORPUS_MAX_MATCH_EXT: usize = 64;
pub const CORPUS_MAX_PROBES: usize = 48;
pub const CORPUS_MAX_DRAFT_TOKENS: usize = 15;

pub const CORPUS_BIN_MAGIC: [8]u8 = .{ 'G', 'C', 'S', 'M', '0', '0', '0', '1' };
const MAX_SINGLE_FILE_BYTES: usize = 4 * 1024 * 1024; // skip huge generated blobs > 4 MiB
const HEAD6_MAX_BUCKETS: usize = 2 * 1024 * 1024;     // 2^21 buckets = 8 MiB
const HEAD5_MAX_BUCKETS: usize = 1 * 1024 * 1024;     // 2^20 buckets = 4 MiB

/// Tokenizer callback invoked for each UTF-8 file when walking `--grace-corpus-dir`.
/// Implementations append valid model token IDs (>= 0) into `out_tokens`.
pub const TokenizeFn = *const fn (ctx: ?*anyopaque, utf8_bytes: []const u8, out_tokens: *std.ArrayList(i32)) anyerror!void;

pub const CorpusConfig = struct {
    max_mb: usize = CORPUS_DEFAULT_MAX_MB,
    min_match_len: usize = CORPUS_DEFAULT_MIN_MATCH,
    max_probes: usize = CORPUS_MAX_PROBES,
    tokenize_fn: ?TokenizeFn = null,
    tokenize_ctx: ?*anyopaque = null,
};

pub const FileSpan = struct {
    start_tok: u32, // inclusive index in `tokens`
    end_tok: u32,   // exclusive index in `tokens`
    path_hash: u64, // FNV-1a hash of relative path for lightweight telemetry
};

pub const CorpusProposal = struct {
    len: usize = 0,           // number of exact continuation tokens written (<= min(15, out_hints.len))
    match_len: usize = 0,     // exact verbatim matched suffix length (>= min_match_len >= 5)
    corpus_offset: u32 = 0,   // corpus token index where matched suffix ends
    file_index: u32 = 0,      // index into `file_spans` (0 if unmapped)
};

pub const CorpusStats = struct {
    ready: bool = false,
    is_mmap: bool = false,
    num_tokens: usize = 0,
    num_files: usize = 0,
    head6_buckets: usize = 0,
    head5_buckets: usize = 0,
    memory_bytes: usize = 0,
    min_match_len: usize = CORPUS_DEFAULT_MIN_MATCH,
};

/// Binary snapshot header (64 bytes, 8-byte aligned) for zero-copy `PROT_READ | MAP_SHARED` mmap loading.
const BinaryHeader = extern struct {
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

/// Fast avalanche 6-gram rolling hash (exact match to `grace_soc.zig`'s 6-cycle Cortex-X925 mixer).
inline fn hash6Gram(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32, t5: i32, mask: usize) usize {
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

/// Fast avalanche 5-gram hash for exact `match_len == 5` fallback lookup.
inline fn hash5Gram(t0: i32, t1: i32, t2: i32, t3: i32, t4: i32, mask: usize) usize {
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
    return h;
}

fn nextPow2Clamped(n: usize, min_v: usize, max_v: usize) usize {
    var v: usize = min_v;
    while (v < n and v < max_v) {
        v <<= 1;
    }
    return @min(v, max_v);
}

fn alignUp(x: usize, a: usize) usize {
    return (x + a - 1) & ~(a - 1);
}

fn isIgnoredDirName(name: []const u8) bool {
    const ignored = [_][]const u8{
        ".git",
        ".hg",
        ".svn",
        "zig-cache",
        ".zig-cache",
        "zig-out",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "target",
        "build",
        "dist",
        ".neutr_nvfp4_cache",
    };
    for (ignored) |d| {
        if (std.mem.eql(u8, name, d)) return true;
    }
    return false;
}

fn isIndexableTextFile(path: []const u8) bool {
    const exts = [_][]const u8{
        ".zig", ".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh",
        ".cu", ".cuh", ".py", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx",
        ".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".sh",
        ".sql", ".cmake", ".proto", ".java", ".kt", ".swift",
    };
    for (exts) |ext| {
        if (std.mem.endsWith(u8, path, ext)) return true;
    }
    return false;
}

fn isPreTokenizedBinFile(path: []const u8) bool {
    return std.mem.endsWith(u8, path, ".tokbin") or std.mem.endsWith(u8, path, ".tok.bin");
}

/// Deterministic zero-dependency UTF-8 word/punctuation fallback tokenizer used ONLY when
/// no model tokenizer callback is supplied. Produces strictly non-negative token IDs in [1..240_000].
pub fn fallbackUtf8Tokenize(_: ?*anyopaque, utf8_bytes: []const u8, out_tokens: *std.ArrayList(i32)) !void {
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
        const piece = utf8_bytes[i..j];
        const h = fnv1a64(piece);
        const tid: i32 = @intCast((h % 240_000) + 1);
        try out_tokens.append(tid);
        i = j;
    }
}

/// Read-only external workspace & documentation suffix index resident in Grace CPU RAM / mmap.
/// Strictly immutable after `init*()` returns -> 100% thread-safe & zero cross-tenant leakage!
pub const GraceCorpusIndex = struct {
    allocator: std.mem.Allocator,
    ready: bool = false,
    min_match_len: usize = CORPUS_DEFAULT_MIN_MATCH,
    max_probes: usize = CORPUS_MAX_PROBES,

    // Read-only index slices (either heap-owned arena arrays or slices into `owned_mmap`)
    tokens: []const i32 = &.{},
    prev6: []const u32 = &.{},
    head6: []const u32 = &.{},
    head5: []const u32 = &.{},
    file_spans: []const FileSpan = &.{},
    head6_mask: usize = 0,
    head5_mask: usize = 0,

    // Ownership tracking (either heap-allocated OR mmap-backed)
    owned_tokens: ?[]i32 = null,
    owned_prev6: ?[]u32 = null,
    owned_head6: ?[]u32 = null,
    owned_head5: ?[]u32 = null,
    owned_spans: ?[]FileSpan = null,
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

    pub fn tokenCount(self: *const GraceCorpusIndex) usize {
        return self.tokens.len;
    }

    pub fn fileCount(self: *const GraceCorpusIndex) usize {
        return self.file_spans.len;
    }

    pub fn stats(self: *const GraceCorpusIndex) CorpusStats {
        const mem_bytes =
            self.tokens.len * @sizeOf(i32) +
            self.prev6.len * @sizeOf(u32) +
            self.head6.len * @sizeOf(u32) +
            self.head5.len * @sizeOf(u32) +
            self.file_spans.len * @sizeOf(FileSpan);
        return .{
            .ready = self.ready,
            .is_mmap = (self.owned_mmap != null),
            .num_tokens = self.tokens.len,
            .num_files = self.file_spans.len,
            .head6_buckets = self.head6.len,
            .head5_buckets = self.head5.len,
            .memory_bytes = mem_bytes,
            .min_match_len = self.min_match_len,
        };
    }

    /// Compute maximum indexable corpus tokens that fit strictly inside `max_mb` MiB of RAM
    /// (including `tokens` + `prev6` + `head6` + `head5`, capped at `CORPUS_MAX_TOKENS = 16M`).
    pub fn computeTokenCap(max_mb: usize) usize {
        const eff_mb = @max(@as(usize, 1), max_mb);
        const max_bytes = eff_mb * 1024 * 1024;
        const head_reserve = @min(@as(usize, 12 * 1024 * 1024), @max(@as(usize, 64 * 1024), max_bytes / 8));
        if (max_bytes <= head_reserve + 1024) return 128;
        const avail_for_pairs = max_bytes - head_reserve;
        return @min(CORPUS_MAX_TOKENS, avail_for_pairs / (@sizeOf(i32) + @sizeOf(u32)));
    }

    /// Build a read-only corpus index directly from pre-tokenized document slices.
    /// Inserts `CORPUS_FILE_SEP = -1` between every slice to enforce hard multi-file boundaries.
    pub fn initFromTokenSlices(
        allocator: std.mem.Allocator,
        doc_slices: []const []const i32,
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        const tok_cap = computeTokenCap(cfg.max_mb);
        var tok_buf = std.ArrayList(i32).init(allocator);
        defer tok_buf.deinit();
        var span_buf = std.ArrayList(FileSpan).init(allocator);
        defer span_buf.deinit();

        try tok_buf.append(CORPUS_FILE_SEP);
        for (doc_slices, 0..) |doc, di| {
            if (doc.len < CORPUS_MIN_MATCH_FLOOR + 1) continue;
            if (tok_buf.items.len + 2 >= tok_cap) break;
            const avail = tok_cap - tok_buf.items.len - 1;
            const take = @min(doc.len, avail);
            if (take < CORPUS_MIN_MATCH_FLOOR + 1) break;

            const start_tok: u32 = @intCast(tok_buf.items.len);
            try tok_buf.ensureUnusedCapacity(take + 1);
            for (doc[0..take]) |t| {
                // Sanitize any negative sentinel inside raw user tokens to separator
                tok_buf.appendAssumeCapacity(if (t >= 0) t else CORPUS_FILE_SEP);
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

    /// Walk `corpus_dir` recursively (up to `cfg.max_mb` MiB RAM), ingesting UTF-8 source/docs
    /// files via `cfg.tokenize_fn` (or `fallbackUtf8Tokenize`) and pre-tokenized `.tokbin` files.
    /// Gracefully returns an empty noop index if `corpus_dir` is empty, missing, or contains no files!
    pub fn initFromDir(
        allocator: std.mem.Allocator,
        corpus_dir: []const u8,
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        if (corpus_dir.len == 0) {
            return initEmpty(allocator, cfg);
        }

        // Check if path is a single pre-built binary index snapshot (`.gcsm`)
        if (std.mem.endsWith(u8, corpus_dir, ".gcsm")) {
            return initFromMmapBinary(allocator, corpus_dir, cfg) catch initEmpty(allocator, cfg);
        }

        var dir = std.fs.cwd().openDir(corpus_dir, .{ .iterate = true }) catch {
            // Missing or unreadable directory -> graceful noop (NEVER crash inference startup!)
            return initEmpty(allocator, cfg);
        };
        defer dir.close();

        // Collect & sort eligible file paths deterministically so index build is 100% reproducible
        var rel_paths = std.ArrayList([]u8).init(allocator);
        defer {
            for (rel_paths.items) |p| allocator.free(p);
            rel_paths.deinit();
        }

        var walker = dir.walk(allocator) catch return initEmpty(allocator, cfg);
        defer walker.deinit();

        while (walker.next() catch null) |entry| {
            if (entry.kind != .file) continue;
            // Skip any path containing ignored directory components
            var skip = false;
            var it = std.mem.splitScalar(u8, entry.path, '/');
            while (it.next()) |comp| {
                if (isIgnoredDirName(comp)) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;
            if (!isIndexableTextFile(entry.path) and !isPreTokenizedBinFile(entry.path)) continue;
            try rel_paths.append(try allocator.dupe(u8, entry.path));
        }

        if (rel_paths.items.len == 0) {
            return initEmpty(allocator, cfg);
        }

        std.mem.sort([]u8, rel_paths.items, {}, struct {
            fn lessThan(_: void, a: []u8, b: []u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lessThan);

        const tok_cap = computeTokenCap(cfg.max_mb);
        const tok_fn: TokenizeFn = cfg.tokenize_fn orelse fallbackUtf8Tokenize;

        var tok_buf = std.ArrayList(i32).init(allocator);
        defer tok_buf.deinit();
        var span_buf = std.ArrayList(FileSpan).init(allocator);
        defer span_buf.deinit();
        var scratch_toks = std.ArrayList(i32).init(allocator);
        defer scratch_toks.deinit();

        try tok_buf.append(CORPUS_FILE_SEP);

        for (rel_paths.items) |rp| {
            if (tok_buf.items.len + CORPUS_MIN_MATCH_FLOOR + 2 >= tok_cap) break;

            const f = dir.openFile(rp, .{}) catch continue;
            defer f.close();
            const st = f.stat() catch continue;
            if (st.size == 0 or st.size > MAX_SINGLE_FILE_BYTES) continue;

            const raw = f.readToEndAlloc(allocator, MAX_SINGLE_FILE_BYTES) catch continue;
            defer allocator.free(raw);

            scratch_toks.clearRetainingCapacity();
            if (isPreTokenizedBinFile(rp)) {
                // Raw little-endian i32 token stream
                const n_i32 = raw.len / 4;
                try scratch_toks.ensureUnusedCapacity(n_i32);
                for (0..n_i32) |k| {
                    const v = std.mem.readInt(i32, raw[k * 4 ..][0..4], .little);
                    scratch_toks.appendAssumeCapacity(if (v >= 0) v else CORPUS_FILE_SEP);
                }
            } else {
                // Skip binary files containing NUL bytes
                if (std.mem.indexOfScalar(u8, raw, 0) != null) continue;
                tok_fn(cfg.tokenize_ctx, raw, &scratch_toks) catch continue;
            }

            if (scratch_toks.items.len < CORPUS_MIN_MATCH_FLOOR + 1) continue;
            const avail = tok_cap - tok_buf.items.len - 1;
            const take = @min(scratch_toks.items.len, avail);
            if (take < CORPUS_MIN_MATCH_FLOOR + 1) break;

            const start_tok: u32 = @intCast(tok_buf.items.len);
            try tok_buf.ensureUnusedCapacity(take + 1);
            for (scratch_toks.items[0..take]) |t| {
                tok_buf.appendAssumeCapacity(if (t >= 0) t else CORPUS_FILE_SEP);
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
        span_buf: *std.ArrayList(FileSpan),
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        if (tok_buf.items.len < CORPUS_MIN_MATCH_FLOOR + 3 or span_buf.items.len == 0) {
            return initEmpty(allocator, cfg);
        }

        const self = try allocator.create(GraceCorpusIndex);
        errdefer allocator.destroy(self);

        const n_tok = tok_buf.items.len;
        const h6_size = nextPow2Clamped(n_tok, 1024, HEAD6_MAX_BUCKETS);
        const h5_size = nextPow2Clamped(n_tok / 2, 512, HEAD5_MAX_BUCKETS);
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

        // Index EVERY valid 5-gram and 6-gram that:
        //   (a) stays strictly inside a single file (no CORPUS_FILE_SEP < 0 inside the n-gram), AND
        //   (b) has at least 1 valid continuation token in the SAME file (`tokens[p + 1] >= 0`)!
        var run_len: usize = 0;
        for (0..n_tok) |p| {
            const t = tokens[p];
            if (t < 0) {
                run_len = 0;
                continue;
            }
            run_len += 1;
            const has_cont = (p + 1 < n_tok and tokens[p + 1] >= 0);
            if (!has_cont) continue;

            const p_u32: u32 = @intCast(p);
            if (run_len >= 5) {
                const h5 = hash5Gram(tokens[p - 4], tokens[p - 3], tokens[p - 2], tokens[p - 1], t, h5_mask);
                head5[h5] = p_u32;
            }
            if (run_len >= 6) {
                const h6 = hash6Gram(
                    tokens[p - 5],
                    tokens[p - 4],
                    tokens[p - 3],
                    tokens[p - 2],
                    tokens[p - 1],
                    t,
                    h6_mask,
                );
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

    /// Persist a built index to a single aligned binary snapshot (`.gcsm`) suitable for
    /// instant (<1 ms) zero-copy `PROT_READ | MAP_SHARED` read-only memory mapping on Grace!
    pub fn saveBinaryIndex(self: *const GraceCorpusIndex, out_path: []const u8) !void {
        if (!self.ready) return error.IndexNotReady;

        const hdr_size = alignUp(@sizeOf(BinaryHeader), 64);
        const tokens_bytes = self.tokens.len * @sizeOf(i32);
        const prev6_bytes = self.prev6.len * @sizeOf(u32);
        const head6_bytes = self.head6.len * @sizeOf(u32);
        const head5_bytes = self.head5.len * @sizeOf(u32);
        const files_bytes = self.file_spans.len * @sizeOf(FileSpan);

        const tokens_off = hdr_size;
        const prev6_off = alignUp(tokens_off + tokens_bytes, 64);
        const head6_off = alignUp(prev6_off + prev6_bytes, 64);
        const head5_off = alignUp(head6_off + head6_bytes, 64);
        const files_off = alignUp(head5_off + head5_bytes, 64);
        const total_size = files_off + files_bytes;

        const hdr = BinaryHeader{
            .magic = CORPUS_BIN_MAGIC,
            .version = 1,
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
        written += @sizeOf(BinaryHeader);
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
        written += files_bytes;
        std.debug.assert(written == total_size);
    }

    /// Zero-copy read-only `PROT_READ | MAP_SHARED` loader for pre-built `.gcsm` corpus snapshots.
    /// Enforces OS-level read-only immutability across all concurrent tenants!
    pub fn initFromMmapBinary(
        allocator: std.mem.Allocator,
        path: []const u8,
        cfg: CorpusConfig,
    ) !*GraceCorpusIndex {
        const f = try std.fs.cwd().openFile(path, .{});
        errdefer f.close();
        const st = try f.stat();
        if (st.size < @sizeOf(BinaryHeader)) return error.InvalidCorpusBinary;
        const map_len: usize = @intCast(st.size);

        const mapped = try std.posix.mmap(
            null,
            map_len,
            std.posix.PROT.READ,
            .{ .TYPE = .SHARED },
            f.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        const hdr: *const BinaryHeader = @ptrCast(@alignCast(mapped.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &CORPUS_BIN_MAGIC) or hdr.version != 1) {
            return error.InvalidCorpusBinary;
        }
        const n_tok: usize = hdr.n_tokens;
        const n_h6: usize = hdr.n_head6;
        const n_h5: usize = hdr.n_head5;
        const n_files: usize = hdr.n_files;
        if (n_tok == 0 or n_h6 == 0 or n_h5 == 0 or (n_h6 & (n_h6 - 1)) != 0 or (n_h5 & (n_h5 - 1)) != 0) {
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
            fi_off + n_files * @sizeOf(FileSpan) > map_len)
        {
            return error.InvalidCorpusBinary;
        }

        const self = try allocator.create(GraceCorpusIndex);
        errdefer allocator.destroy(self);

        const tok_ptr: [*]const i32 = @ptrCast(@alignCast(mapped.ptr + tok_off));
        const p6_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + p6_off));
        const h6_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + h6_off));
        const h5_ptr: [*]const u32 = @ptrCast(@alignCast(mapped.ptr + h5_off));
        const fi_ptr: [*]const FileSpan = @ptrCast(@alignCast(mapped.ptr + fi_off));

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

    /// Binary search `file_spans` to identify which indexed file owns `pos` (O(log F), ~10 ns).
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

    /// Strictly read-only, lock-free O(1) cold-prompt external corpus suffix lookup (<30 us!).
    /// Matches the longest verbatim suffix (`match_len >= min_match_len >= 5`) of `tail_tokens`
    /// inside the indexed corpus (never crossing file boundaries!) and writes up to
    /// `min(15, out_hints.len)` exact continuation tokens into `out_hints`.
    pub fn proposeFromTail(
        self: *const GraceCorpusIndex,
        tail_tokens: []const i32,
        out_hints: []i32,
    ) CorpusProposal {
        if (!self.ready or self.tokens.len == 0 or out_hints.len == 0) return .{};

        const min_m: usize = @max(CORPUS_MIN_MATCH_FLOOR, self.min_match_len);
        const tlen = tail_tokens.len;
        if (tlen < min_m) return .{};

        // Guard: tail's required match suffix must contain only valid non-negative tokens
        for (tail_tokens[tlen - min_m .. tlen]) |tk| {
            if (tk < 0) return .{};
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

        // Fast Path A: Exact 6-gram chained inverted index (finds all >= 6-tok matches, extends up to 64!)
        if (tlen >= 6 and tail_tokens[tlen - 6] >= 0) {
            const q0 = tail_tokens[tlen - 6];
            const h6 = hash6Gram(q0, q1, q2, q3, q4, q5, self.head6_mask);
            var cand: u32 = self.head6[h6];
            var probes: usize = 0;
            const max_probes = self.max_probes;
            while (cand >= 5 and probes < max_probes) : (probes += 1) {
                const c: usize = @intCast(cand);
                if (c + 1 < n_tok and
                    toks[c + 1] >= 0 and
                    toks[c] == q5 and
                    toks[c - 1] == q4 and
                    toks[c - 2] == q3 and
                    toks[c - 3] == q2 and
                    toks[c - 4] == q1 and
                    toks[c - 5] == q0)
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
                if (next_c >= cand or next_c == 0) break; // strict monotonicity guard (cycle-impossible)
                cand = next_c;
            }
        }

        // Fast Path B: Exact 5-gram direct table fallback ONLY if min_m == 5 and Path A missed
        if (best_cand == 0 and min_m == 5) {
            const h5 = hash5Gram(q1, q2, q3, q4, q5, self.head5_mask);
            const cand = self.head5[h5];
            if (cand >= 4) {
                const c: usize = @intCast(cand);
                if (c + 1 < n_tok and
                    toks[c + 1] >= 0 and
                    toks[c] == q5 and
                    toks[c - 1] == q4 and
                    toks[c - 2] == q3 and
                    toks[c - 3] == q2 and
                    toks[c - 4] == q1)
                {
                    best_cand = cand;
                    best_ml = 5;
                }
            }
        }

        if (best_cand == 0 or best_ml < min_m) return .{};

        // Extract up to min(15, out_hints.len) exact continuation tokens, STOPPING at file sentinel!
        const c_idx: usize = @intCast(best_cand);
        const cap = @min(CORPUS_MAX_DRAFT_TOKENS, out_hints.len);
        var written: usize = 0;
        for (0..cap) |j| {
            const p = c_idx + 1 + j;
            if (p >= n_tok) break;
            const ct = toks[p];
            if (ct < 0) break; // HARD multi-file boundary guard!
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
// Comprehensive Unit Tests
// =============================================================================

test "G2.4 cold Turn-1 match returns up to 15 exact continuation tokens and exact match_len" {
    const alloc = std.testing.allocator;

    const doc0 = [_]i32{
        100, 101, 102, 103, 104, 105, 106, 107, // 8-token prefix
        201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 215, 216, 217,
    };
    const doc1 = [_]i32{ 900, 901, 902, 903, 904, 905, 906, 907, 908, 909 };
    const slices = [_][]const i32{ &doc0, &doc1 };

    const idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 4, .min_match_len = 5 });
    defer idx.deinit();

    try std.testing.expect(idx.isReady());
    try std.testing.expectEqual(@as(usize, 2), idx.fileCount());

    // Cold Turn-1 prompt tail ending with doc0's 8-token prefix (never seen in any session ring!)
    const cold_tail = [_]i32{ 5555, 6666, 100, 101, 102, 103, 104, 105, 106, 107 };
    var hints: [15]i32 = [_]i32{0} ** 15;
    const prop = idx.proposeFromTail(&cold_tail, &hints);

    try std.testing.expectEqual(@as(usize, 15), prop.len);
    try std.testing.expectEqual(@as(usize, 8), prop.match_len);
    try std.testing.expectEqual(@as(u32, 0), prop.file_index);
    for (0..15) |j| {
        try std.testing.expectEqual(@as(i32, @intCast(201 + j)), hints[j]);
    }
}

test "G2.4 min_match_len guard rejects 4-gram and enforces 5-gram vs 6-gram thresholds" {
    const alloc = std.testing.allocator;

    const doc = [_]i32{ 11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122 };
    const slices = [_][]const i32{&doc};

    // Case 1: min_match_len = 5 -> 4-token match rejected, exact 5-token match accepted!
    {
        const idx5 = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 4, .min_match_len = 5 });
        defer idx5.deinit();

        var hints: [15]i32 = undefined;
        // Only 4 tokens match (33, 44, 55, 66), preceding token differs (999 != 22)
        const tail4 = [_]i32{ 999, 33, 44, 55, 66 };
        const p4 = idx5.proposeFromTail(&tail4, &hints);
        try std.testing.expectEqual(@as(usize, 0), p4.len);

        // Short 4-token query slice -> rejected
        const short4 = [_]i32{ 11, 22, 33, 44 };
        try std.testing.expectEqual(@as(usize, 0), idx5.proposeFromTail(&short4, &hints).len);

        // Exact 5-token match (22, 33, 44, 55, 66) with different preceding token 999 -> accepted!
        const tail5 = [_]i32{ 999, 22, 33, 44, 55, 66 };
        const p5 = idx5.proposeFromTail(&tail5, &hints);
        try std.testing.expectEqual(@as(usize, 5), p5.match_len);
        try std.testing.expectEqual(@as(usize, 5), p5.len); // 77, 88, 99, 111, 122
        try std.testing.expectEqual(@as(i32, 77), hints[0]);
        try std.testing.expectEqual(@as(i32, 122), hints[4]);
    }

    // Case 2: min_match_len = 6 -> 5-token match rejected, 6-token match accepted!
    {
        const idx6 = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 4, .min_match_len = 6 });
        defer idx6.deinit();

        var hints: [15]i32 = undefined;
        const tail5_only = [_]i32{ 999, 22, 33, 44, 55, 66 };
        try std.testing.expectEqual(@as(usize, 0), idx6.proposeFromTail(&tail5_only, &hints).len);

        const tail6 = [_]i32{ 11, 22, 33, 44, 55, 66 };
        const p6 = idx6.proposeFromTail(&tail6, &hints);
        try std.testing.expectEqual(@as(usize, 6), p6.match_len);
        try std.testing.expectEqual(@as(usize, 5), p6.len);
        try std.testing.expectEqual(@as(i32, 77), hints[0]);
    }
}

test "G2.4 multi-file boundary guard prevents continuation bleed and cross-file false matches" {
    const alloc = std.testing.allocator;

    // File A ends right after 3 tokens following our 6-gram; File B immediately follows in corpus!
    const file_a = [_]i32{ 10, 20, 30, 40, 50, 60, 70, 80, 90 };
    const file_b = [_]i32{ 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007 };
    const slices = [_][]const i32{ &file_a, &file_b };

    const idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 4, .min_match_len = 5 });
    defer idx.deinit();

    var hints: [15]i32 = [_]i32{-99} ** 15;

    // 1. Forward continuation MUST stop at File A EOF (3 tokens: 70, 80, 90), NEVER bleed 1000.. from File B!
    const q_a = [_]i32{ 10, 20, 30, 40, 50, 60 };
    const pa = idx.proposeFromTail(&q_a, &hints);
    try std.testing.expectEqual(@as(usize, 3), pa.len);
    try std.testing.expectEqual(@as(usize, 6), pa.match_len);
    try std.testing.expectEqual(@as(u32, 0), pa.file_index);
    try std.testing.expectEqual(@as(i32, 70), hints[0]);
    try std.testing.expectEqual(@as(i32, 80), hints[1]);
    try std.testing.expectEqual(@as(i32, 90), hints[2]);

    // 2. Tail spanning end of File A + start of File B MUST NEVER falsely match!
    const q_cross = [_]i32{ 70, 80, 90, 1000, 1001, 1002 };
    const pc = idx.proposeFromTail(&q_cross, &hints);
    try std.testing.expectEqual(@as(usize, 0), pc.len);

    // 3. Backward extension on File B MUST NOT extend across sentinel into File A!
    const q_b = [_]i32{ 90, 1000, 1001, 1002, 1003, 1004, 1005 };
    const pb = idx.proposeFromTail(&q_b, &hints);
    try std.testing.expectEqual(@as(usize, 6), pb.match_len); // NOT 7! Stopped before File A's 90!
    try std.testing.expectEqual(@as(usize, 2), pb.len);
    try std.testing.expectEqual(@as(u32, 1), pb.file_index);
    try std.testing.expectEqual(@as(i32, 1006), hints[0]);
    try std.testing.expectEqual(@as(i32, 1007), hints[1]);
}

test "G2.4 concurrent read-only thread safety across 8 parallel Grace reader threads" {
    const alloc = std.testing.allocator;

    // Build 16 distinct documents with unique 8-token triggers + 15-token payloads
    var doc_storage: [16][32]i32 = undefined;
    var doc_slices: [16][]const i32 = undefined;
    for (0..16) |d| {
        const base: i32 = @intCast((d + 1) * 10_000);
        for (0..32) |j| {
            doc_storage[d][j] = base + @as(i32, @intCast(j));
        }
        doc_slices[d] = &doc_storage[d];
    }

    const idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &doc_slices, .{ .max_mb = 4, .min_match_len = 5 });
    defer idx.deinit();

    const WorkerCtx = struct {
        index: *const GraceCorpusIndex,
        tid: usize,
        ok: std.atomic.Value(bool) = std.atomic.Value(bool).init(true),

        fn run(self: *@This()) void {
            var hints: [15]i32 = undefined;
            var tail: [8]i32 = undefined;
            for (0..2000) |iter| {
                const d = (self.tid * 3 + iter) % 16;
                const base: i32 = @intCast((d + 1) * 10_000);
                for (0..8) |k| tail[k] = base + @as(i32, @intCast(k));
                const prop = self.index.proposeFromTail(&tail, &hints);
                if (prop.len != 15 or prop.match_len != 8 or prop.file_index != d) {
                    self.ok.store(false, .release);
                    return;
                }
                for (0..15) |j| {
                    if (hints[j] != base + @as(i32, @intCast(8 + j))) {
                        self.ok.store(false, .release);
                        return;
                    }
                }
            }
        }
    };

    var ctxs: [8]WorkerCtx = undefined;
    var threads: [8]std.Thread = undefined;
    for (0..8) |t| {
        ctxs[t] = .{ .index = idx, .tid = t };
        threads[t] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctxs[t]});
    }
    for (0..8) |t| {
        threads[t].join();
        try std.testing.expect(ctxs[t].ok.load(.acquire));
    }
}

test "G2.4 empty and missing directories return graceful noop index" {
    const alloc = std.testing.allocator;
    var hints: [15]i32 = undefined;
    const tail = [_]i32{ 1, 2, 3, 4, 5, 6, 7 };

    // 1. Empty path string
    {
        const idx = try GraceCorpusIndex.initFromDir(alloc, "", .{});
        defer idx.deinit();
        try std.testing.expect(!idx.isReady());
        try std.testing.expectEqual(@as(usize, 0), idx.tokenCount());
        try std.testing.expectEqual(@as(usize, 0), idx.proposeFromTail(&tail, &hints).len);
    }

    // 2. Non-existent directory
    {
        const idx = try GraceCorpusIndex.initFromDir(alloc, "/nonexistent_galaxy_corpus_dir_99887766", .{});
        defer idx.deinit();
        try std.testing.expect(!idx.isReady());
        try std.testing.expectEqual(@as(usize, 0), idx.tokenCount());
        try std.testing.expectEqual(@as(usize, 0), idx.proposeFromTail(&tail, &hints).len);
    }

    // 3. Existing but empty temporary directory
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const tmp_path = try tmp.dir.realpathAlloc(alloc, ".");
        defer alloc.free(tmp_path);

        const idx = try GraceCorpusIndex.initFromDir(alloc, tmp_path, .{});
        defer idx.deinit();
        try std.testing.expect(!idx.isReady());
        try std.testing.expectEqual(@as(usize, 0), idx.tokenCount());
        try std.testing.expectEqual(@as(usize, 0), idx.proposeFromTail(&tail, &hints).len);
    }
}

test "G2.4 directory walk UTF-8 ingestion and read-only mmap binary snapshot roundtrip" {
    const alloc = std.testing.allocator;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.makePath("src");
    try tmp.dir.makePath(".git");
    try tmp.dir.writeFile(.{
        .sub_path = "src/engine_core.zig",
        .data = "pub fn verifySpeculativeBatch(slot_id: i32, draft_len: usize) i32 {\n" ++
            "    const clamped = @min(draft_len, 15);\n" ++
            "    return slot_id + @as(i32, @intCast(clamped));\n" ++
            "}\n",
    });
    // Ignored .git file MUST NOT be indexed
    try tmp.dir.writeFile(.{
        .sub_path = ".git/secret_config.zig",
        .data = "pub fn ignoredGitSecretTokenSequenceNeverIndexed(x: i32) i32 { return x + 42; }\n",
    });

    const tmp_path = try tmp.dir.realpathAlloc(alloc, ".");
    defer alloc.free(tmp_path);

    const idx = try GraceCorpusIndex.initFromDir(alloc, tmp_path, .{ .max_mb = 8, .min_match_len = 5 });
    defer idx.deinit();

    try std.testing.expect(idx.isReady());
    try std.testing.expectEqual(@as(usize, 1), idx.fileCount()); // .git skipped!

    // Tokenize cold prompt prefix with the same fallback tokenizer and query!
    var q_toks = std.ArrayList(i32).init(alloc);
    defer q_toks.deinit();
    try fallbackUtf8Tokenize(null, "pub fn verifySpeculativeBatch(slot_id: i32", &q_toks);

    var hints_mem: [15]i32 = undefined;
    const p_mem = idx.proposeFromTail(q_toks.items, &hints_mem);
    try std.testing.expect(p_mem.len >= 8);
    try std.testing.expect(p_mem.match_len >= 6);

    // Persist to read-only binary `.gcsm`, reload via zero-copy `PROT_READ | MAP_SHARED` mmap, verify bit-exact parity!
    const bin_path = try std.fmt.allocPrint(alloc, "{s}/workspace.gcsm", .{tmp_path});
    defer alloc.free(bin_path);
    try idx.saveBinaryIndex(bin_path);

    const mmap_idx = try GraceCorpusIndex.initFromMmapBinary(alloc, bin_path, .{ .min_match_len = 5 });
    defer mmap_idx.deinit();
    try std.testing.expect(mmap_idx.stats().is_mmap);
    try std.testing.expectEqual(idx.tokenCount(), mmap_idx.tokenCount());

    var hints_mmap: [15]i32 = undefined;
    const p_mmap = mmap_idx.proposeFromTail(q_toks.items, &hints_mmap);
    try std.testing.expectEqual(p_mem.len, p_mmap.len);
    try std.testing.expectEqual(p_mem.match_len, p_mmap.match_len);
    try std.testing.expectEqualSlices(i32, hints_mem[0..p_mem.len], hints_mmap[0..p_mmap.len]);
}

test "G2.4 latency test: cold Turn-1 lookup over 260K-token workspace runs in <30 us" {
    const alloc = std.testing.allocator;

    // Synthesize 260,000 tokens across 64 workspace files
    const n_files: usize = 64;
    const toks_per_file: usize = 4096;
    const backing = try alloc.alloc(i32, n_files * toks_per_file);
    defer alloc.free(backing);
    var slices: [n_files][]const i32 = undefined;

    var prng = std.Random.DefaultPrng.init(0xA1B2C3D4);
    const rnd = prng.random();
    for (0..n_files) |fi| {
        const off = fi * toks_per_file;
        for (0..toks_per_file) |j| {
            backing[off + j] = @intCast(rnd.intRangeAtMost(i32, 1, 200_000));
        }
        // Plant a unique 12-token cold-query target + 15-token continuation inside every file
        const plant_pos = off + 2048;
        const tag_base: i32 = @intCast(210_000 + fi * 100);
        for (0..27) |k| {
            backing[plant_pos + k] = tag_base + @as(i32, @intCast(k));
        }
        slices[fi] = backing[off .. off + toks_per_file];
    }

    const idx = try GraceCorpusIndex.initFromTokenSlices(alloc, &slices, .{ .max_mb = 32, .min_match_len = 5 });
    defer idx.deinit();
    try std.testing.expect(idx.tokenCount() >= 260_000);

    var hints: [15]i32 = undefined;
    var tail: [12]i32 = undefined;
    const n_queries: usize = 2000;
    var timer = try std.time.Timer.start();
    var total_proposed: usize = 0;

    for (0..n_queries) |q| {
        const fi = q % n_files;
        const tag_base: i32 = @intCast(210_000 + fi * 100);
        for (0..12) |k| tail[k] = tag_base + @as(i32, @intCast(k));
        const prop = idx.proposeFromTail(&tail, &hints);
        try std.testing.expectEqual(@as(usize, 15), prop.len);
        try std.testing.expectEqual(@as(usize, 12), prop.match_len);
        try std.testing.expectEqual(tag_base + 12, hints[0]);
        total_proposed += prop.len;
    }
    const elapsed_ns = timer.read();
    const avg_us = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, @floatFromInt(n_queries)) / 1000.0;
    try std.testing.expectEqual(n_queries * 15, total_proposed);
    // Strict <30 us cold Turn-1 latency target (typically <1 us on Apple Silicon / Grace X925!)
    try std.testing.expect(avg_us < 30.0);
}
