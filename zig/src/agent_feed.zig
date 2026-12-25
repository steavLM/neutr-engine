// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// agent_feed.zig — Lane H6: 100+ Agent Async Personalized "For You" Feed &
//                  Cache-Aligned Board Engine for NeuTR-Strata (DGX Spark)
// =============================================================================
// Solves O(N^2) broadcast context bloat and 0% KV prefix-cache hit rates when
// N = 100..1,000+ concurrent agents share a coordination board:
//
//   1. Zero-GPU-Contention Async Grace-CPU Classifier Thread (`std.Thread`):
//      * `postMessage()` appends to a bounded O(1) ring buffer (<5 us return,
//        zero lock contention with the background scorer!) and wakes a Grace
//        CPU classifier thread (zero GPU calls!).
//      * Scores every `(post, agent)` pair with a 7-feature online logistic
//        classifier + 128-dim SIMD signed feature-hashed embedding (`Emb128`):
//          f0: f_mention   — Direct `@agent_id` / `target_agents` match (+hard boost)
//          f1: f_dep       — Task-DAG upstream/downstream dependency match
//          f2: f_path      — Shared file/module ownership prefix overlap
//          f3: f_lex       — Zero-hashmap sorted-merge BM25/TF-IDF lexical overlap
//          f4: f_hash_cos  — 128-dim char-3gram + stem + word-1/2gram SIMD cosine (<20 ns)
//          f5: f_salience  — Global event priority x novelty (chatter damping)
//          f6: f_recency   — Smooth time decay `1 / (1 + age_s / half_life_s)`
//      * Per-agent online SGD (`recordFeedback`) updates both `w[7] + b` AND a
//        128-dim preference prototype `pref_emb`, tuning out dismissed chatter
//        while amplifying topics the agent actively replies to.
//
//   2. MMR Diversity + Bounded Token-Budget Pull (`pullFeed`):
//      * Selects unread posts above `min_score` via Maximal Marginal Relevance
//        (using 128-dim cosine similarity to collapse repetitive status spam)
//        strictly within BOTH `top_k` and `max_tokens`.
//      * Always prepends a compact Pinned Global Board Digest (`<= 64 tokens`:
//        active agents, build health, active blockers, latest milestone) so
//        even heavily filtered agents never miss global state shifts.
//
//   3. 3-Zone Cache-Aligned Prompt Formatter & Cluster Affinity Hash:
//      * Emits a deterministic append-only Zone-2 delta block:
//          `[FOR-YOU FEED epoch=E digest="..." items=K] ... [/FOR-YOU FEED]`
//        preserving Zone 0 (immutable shared system constitution) and Zone 1
//        (pinned agent role + prior turns) for >90% RAM + NTRPCK01 NVMe KV
//        prefix-cache hit rates.
//      * Computes a 64-bit `cluster_affinity_hash` compatible with
//        `batch_affinity.zig` so agents pulling overlapping topic clusters
//        co-batch into the same MoE verify step.
//
//   4. Drop-in HTTP/JSON API Handlers (`zig/src/main.zig` integration):
//      * `POST /v1/board/agents`       -> `handleRegisterAgentJson`
//      * `POST /v1/board/post`         -> `handlePostMessageJson`
//      * `GET  /v1/board/feed/<id>`    -> `handlePullFeedJson`
//      * `POST /v1/board/feedback`     -> `handleFeedbackJson`
//      * `GET  /v1/board/stats`        -> `handleBoardStatsJson`
//      * `tryHandleBoardRoute(...)`    -> 1-line dispatcher in `main.zig`
//      * `renderForYouInjection(...)`  -> optional `"board_agent_id"` chat hook
// =============================================================================

const std = @import("std");
const grammar_pda = @import("glimmer_grammar_pda.zig");

pub const MAX_BOARD_JSON_DEPTH: usize = 64;

pub const EMB_DIM: usize = 128;
pub const MAX_DENSE_EMB_DIM: usize = 512;
pub const EMBED_QUEUE_CAP: usize = 1024;
pub const DEFAULT_EMBED_WEIGHT: f32 = 0.45;
pub const DEFAULT_EMBED_TIMEOUT_MS: u32 = 1500;
pub const NUM_FEATURES: usize = 7;
pub const MAX_TERMS: usize = 64;
pub const MAX_DIGEST_TOKENS: usize = 64;
pub const MAX_DIGEST_BYTES: usize = 228; // 228 / 4 + 6 = 63 <= 64 tokens
pub const SCORE_QUEUE_CAP: usize = 2048;

pub const Emb128 = [EMB_DIM]f32;
const Vec4f = @Vector(4, f32);

pub const PATH_BOARD_PREFIX = "/v1/board/";
pub const PATH_BOARD_AGENTS = "/v1/board/agents";
pub const PATH_BOARD_POST = "/v1/board/post";
pub const PATH_BOARD_POSTS_ALIAS = "/v1/board/posts";
pub const PATH_BOARD_FEED_PREFIX = "/v1/board/feed/";
pub const PATH_BOARD_FEEDBACK = "/v1/board/feedback";
pub const PATH_BOARD_STATS = "/v1/board/stats";

/// Calibrated initial logistic feature weights:
/// [0]=mention, [1]=dep, [2]=path, [3]=lex, [4]=hash_cos, [5]=salience, [6]=recency
pub const DEFAULT_WEIGHTS: [NUM_FEATURES]f32 = .{ 5.00, 2.80, 2.60, 2.50, 2.40, 2.60, 0.50 };
pub const DEFAULT_BIAS: f32 = -2.65;

pub const Priority = enum(u8) {
    normal = 0,
    milestone = 1,
    blocker = 2,
    breaking_contract = 3,
    build_red = 4,

    pub fn parse(raw: []const u8) Priority {
        if (std.ascii.eqlIgnoreCase(raw, "milestone")) return .milestone;
        if (std.ascii.eqlIgnoreCase(raw, "blocker")) return .blocker;
        if (std.ascii.eqlIgnoreCase(raw, "breaking_contract") or std.ascii.eqlIgnoreCase(raw, "breaking")) return .breaking_contract;
        if (std.ascii.eqlIgnoreCase(raw, "build_red") or std.ascii.eqlIgnoreCase(raw, "critical") or std.ascii.eqlIgnoreCase(raw, "alert")) return .build_red;
        return .normal;
    }

    pub fn asStr(self: Priority) []const u8 {
        return switch (self) {
            .normal => "normal",
            .milestone => "milestone",
            .blocker => "blocker",
            .breaking_contract => "breaking_contract",
            .build_red => "build_red",
        };
    }

    pub inline fn baseSalience(self: Priority) f32 {
        return switch (self) {
            .normal => 0.15,
            .milestone => 0.55,
            .blocker => 0.82,
            .breaking_contract => 0.95,
            .build_red => 1.00,
        };
    }

    pub inline fn isUrgentAlert(self: Priority) bool {
        return self == .breaking_contract or self == .build_red;
    }
};

pub const FeedbackKind = enum(u8) {
    replied = 0,
    acked = 1,
    dismissed = 2,
    ignored = 3,

    pub fn parse(raw: []const u8) ?FeedbackKind {
        if (std.ascii.eqlIgnoreCase(raw, "replied") or std.ascii.eqlIgnoreCase(raw, "reply")) return .replied;
        if (std.ascii.eqlIgnoreCase(raw, "acked") or std.ascii.eqlIgnoreCase(raw, "ack") or std.ascii.eqlIgnoreCase(raw, "read")) return .acked;
        if (std.ascii.eqlIgnoreCase(raw, "dismissed") or std.ascii.eqlIgnoreCase(raw, "dismiss") or std.ascii.eqlIgnoreCase(raw, "mute")) return .dismissed;
        if (std.ascii.eqlIgnoreCase(raw, "ignored") or std.ascii.eqlIgnoreCase(raw, "ignore") or std.ascii.eqlIgnoreCase(raw, "skip")) return .ignored;
        return null;
    }

    pub fn asStr(self: FeedbackKind) []const u8 {
        return switch (self) {
            .replied => "replied",
            .acked => "acked",
            .dismissed => "dismissed",
            .ignored => "ignored",
        };
    }

    pub inline fn targetLabel(self: FeedbackKind) f32 {
        return switch (self) {
            .replied => 1.0,
            .acked => 0.85,
            .dismissed => 0.0,
            .ignored => 0.15,
        };
    }

    pub inline fn lrScale(self: FeedbackKind) f32 {
        return switch (self) {
            .replied => 1.5,
            .acked => 0.8,
            .dismissed => 1.5,
            .ignored => 0.4,
        };
    }
};

pub const BoardConfig = struct {
    async_scoring: bool = true,
    max_posts: usize = 4096,
    max_inbox_per_agent: usize = 256,
    default_min_score: f32 = 0.35,
    inbox_store_floor: f32 = 0.08,
    mmr_lambda: f32 = 0.72,
    mmr_dup_cos_cutoff: f32 = 0.88,
    recency_half_life_s: f64 = 1800.0,
    sgd_lr: f32 = 0.22,
    sgd_pref_lr: f32 = 0.95,
    sgd_l2: f32 = 0.005,
    default_max_tokens: usize = 600,
    default_top_k: usize = 5,
    skip_self_posts: bool = true,
    // Wave 12 (#6c): Optional async sidecar embedding similarity (default empty = disabled, 100% pure lexical)
    embed_url: []const u8 = "",
    embed_api_key: []const u8 = "",
    embed_model: []const u8 = "bge-small-en-v1.5",
    embed_weight: f32 = DEFAULT_EMBED_WEIGHT,
    embed_timeout_ms: u32 = DEFAULT_EMBED_TIMEOUT_MS,
};

pub const AgentRegistration = struct {
    agent_id: []const u8,
    team: []const u8 = "",
    role_desc: []const u8 = "",
    active_task: []const u8 = "",
    owned_paths: []const []const u8 = &.{},
    depends_on: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},
};

pub const PostInput = struct {
    author_id: []const u8,
    team: []const u8 = "",
    topic: []const u8 = "",
    text: []const u8,
    priority: Priority = .normal,
    target_agents: []const []const u8 = &.{},
    paths: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},
    timestamp_ms: ?i64 = null,
};

pub const PostReceipt = struct {
    post_id: u64,
    epoch: u64,
    est_tokens: usize,
    priority: Priority,
    queued_async: bool,
    post_us: f64,
};

pub const PullOptions = struct {
    max_tokens: usize = 600,
    top_k: usize = 5,
    min_score: ?f32 = null,
    advance_cursor: bool = true,
    now_ms: ?i64 = null,
};

pub const FeedItem = struct {
    post_id: u64,
    author_id: []u8,
    topic: []u8,
    text: []u8,
    priority: Priority,
    score: f32,
    features: [NUM_FEATURES]f32,
    est_tokens: usize,
    reason: []u8,

    pub fn deinit(self: *FeedItem, allocator: std.mem.Allocator) void {
        allocator.free(self.author_id);
        allocator.free(self.topic);
        allocator.free(self.text);
        allocator.free(self.reason);
    }
};

pub const PullResult = struct {
    allocator: std.mem.Allocator,
    agent_id: []u8,
    epoch: u64,
    digest: []u8,
    digest_tokens: usize,
    items: []FeedItem,
    est_tokens: usize,
    broadcast_equiv_tokens: usize,
    tokens_saved_pct: f64,
    cluster_affinity_hash: u64,
    zone2_delta: []u8,

    pub fn deinit(self: *PullResult) void {
        self.allocator.free(self.agent_id);
        self.allocator.free(self.digest);
        for (self.items) |*it| it.deinit(self.allocator);
        self.allocator.free(self.items);
        self.allocator.free(self.zone2_delta);
    }
};

pub const FeedbackResult = struct {
    prev_score: f32,
    new_score: f32,
    weights: [NUM_FEATURES]f32,
    bias: f32,
};

pub const BoardStats = struct {
    agents: usize,
    posts: u64,
    epoch: u64,
    async_scoring: bool,
    async_scored_pairs: u64,
    pending_score_jobs: usize,
    score_batches: u64,
    avg_score_batch_us: f64,
    feeds_pulled: u64,
    avg_feed_tokens: f64,
    broadcast_tokens_saved_pct: f64,
    feedback_updates: u64,
    active_blockers: usize,
    build_red: bool,
    embed_enabled: bool = false,
    embed_ok: u64 = 0,
    embed_errors: u64 = 0,
    embed_dim: usize = 0,
};

pub const TermWeight = struct {
    hash: u64,
    weight: f32,
};

// -----------------------------------------------------------------------------
// Fast Token Estimator, Hashing, SIMD 128-dim Feature-Hashed Embedding & Math
// -----------------------------------------------------------------------------

/// Fast O(1) token estimate (`chars / 4 + 6`).
pub inline fn estimateTokens(text: []const u8) usize {
    if (text.len == 0) return 0;
    return (text.len / 4) + 6;
}

pub inline fn splitmix64(x_in: u64) u64 {
    var z = x_in +% 0x9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub inline fn hashLowerFnv(s: []const u8) u64 {
    var h: u64 = 0xCBF29CE484222325;
    for (s) |c| {
        const lc: u8 = if (c >= 'A' and c <= 'Z') c + 32 else c;
        h ^= lc;
        h *%= 0x100000001B3;
    }
    return splitmix64(h);
}

inline fn sigmoid(z: f32) f32 {
    if (z >= 20.0) return 1.0;
    if (z <= -20.0) return 0.0;
    return 1.0 / (1.0 + @exp(-z));
}

/// ARM64 NEON / x86 SIMD 128-dim dot product (~15 ns, 32 Vec4f FMAs).
pub inline fn dot128(a: *const Emb128, b: *const Emb128) f32 {
    var acc0: Vec4f = @splat(0.0);
    var acc1: Vec4f = @splat(0.0);
    var acc2: Vec4f = @splat(0.0);
    var acc3: Vec4f = @splat(0.0);
    var i: usize = 0;
    while (i < EMB_DIM) : (i += 16) {
        const a0: Vec4f = a[i..][0..4].*;
        const b0: Vec4f = b[i..][0..4].*;
        acc0 += a0 * b0;

        const a1: Vec4f = a[i + 4 ..][0..4].*;
        const b1: Vec4f = b[i + 4 ..][0..4].*;
        acc1 += a1 * b1;

        const a2: Vec4f = a[i + 8 ..][0..4].*;
        const b2: Vec4f = b[i + 8 ..][0..4].*;
        acc2 += a2 * b2;

        const a3: Vec4f = a[i + 12 ..][0..4].*;
        const b3: Vec4f = b[i + 12 ..][0..4].*;
        acc3 += a3 * b3;
    }
    return @reduce(.Add, (acc0 + acc1) + (acc2 + acc3));
}

pub fn normalizeEmb128(v: *Emb128) void {
    const sq = dot128(v, v);
    if (sq <= 1e-12) return;
    const inv: Vec4f = @splat(1.0 / @sqrt(sq));
    var i: usize = 0;
    while (i < EMB_DIM) : (i += 4) {
        const cur: Vec4f = v[i..][0..4].*;
        v[i..][0..4].* = cur * inv;
    }
}

inline fn addHashedFeature(v: *Emb128, h: u64, weight: f32) void {
    const idx: usize = @intCast(h & (EMB_DIM - 1));
    const sign: f32 = if (((h >> 7) & 1) != 0) 1.0 else -1.0;
    v[idx] += sign * weight;
}

inline fn isAsciiWordChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or
        (c >= 'A' and c <= 'Z') or
        (c >= '0' and c <= '9');
}

inline fn isStopWord(w: []const u8) bool {
    if (w.len < 2) return true;
    return switch (w.len) {
        2 => std.mem.eql(u8, w, "to") or std.mem.eql(u8, w, "of") or std.mem.eql(u8, w, "in") or
            std.mem.eql(u8, w, "on") or std.mem.eql(u8, w, "is") or std.mem.eql(u8, w, "it") or
            std.mem.eql(u8, w, "at") or std.mem.eql(u8, w, "by") or std.mem.eql(u8, w, "an") or
            std.mem.eql(u8, w, "or") or std.mem.eql(u8, w, "as") or std.mem.eql(u8, w, "be") or
            std.mem.eql(u8, w, "we") or std.mem.eql(u8, w, "no"),
        3 => std.mem.eql(u8, w, "the") or std.mem.eql(u8, w, "and") or std.mem.eql(u8, w, "for") or
            std.mem.eql(u8, w, "are") or std.mem.eql(u8, w, "was") or std.mem.eql(u8, w, "not") or
            std.mem.eql(u8, w, "but") or std.mem.eql(u8, w, "you") or std.mem.eql(u8, w, "all") or
            std.mem.eql(u8, w, "can") or std.mem.eql(u8, w, "has") or std.mem.eql(u8, w, "our") or
            std.mem.eql(u8, w, "now") or std.mem.eql(u8, w, "out") or std.mem.eql(u8, w, "its"),
        4 => std.mem.eql(u8, w, "this") or std.mem.eql(u8, w, "that") or std.mem.eql(u8, w, "with") or
            std.mem.eql(u8, w, "from") or std.mem.eql(u8, w, "have") or std.mem.eql(u8, w, "were") or
            std.mem.eql(u8, w, "will") or std.mem.eql(u8, w, "just") or std.mem.eql(u8, w, "into") or
            std.mem.eql(u8, w, "your") or std.mem.eql(u8, w, "been") or std.mem.eql(u8, w, "some"),
        else => false,
    };
}

const ExtractedFeatures = struct {
    emb: Emb128 = [_]f32{0.0} ** EMB_DIM,
    terms_buf: [MAX_TERMS]TermWeight = undefined,
    terms_len: usize = 0,
    total_word_tokens: u32 = 0,

    fn addTerm(self: *ExtractedFeatures, h: u64, w: f32) void {
        for (self.terms_buf[0..self.terms_len]) |*tw| {
            if (tw.hash == h) {
                tw.weight += w;
                return;
            }
        }
        if (self.terms_len < MAX_TERMS) {
            self.terms_buf[self.terms_len] = .{ .hash = h, .weight = w };
            self.terms_len += 1;
        }
    }

    fn ingestText(self: *ExtractedFeatures, text: []const u8, field_weight: f32) void {
        var i: usize = 0;
        var prev_word_hash: u64 = 0;
        var has_prev: bool = false;
        var word_buf: [32]u8 = undefined;

        while (i < text.len) {
            while (i < text.len and !isAsciiWordChar(text[i])) : (i += 1) {}
            if (i >= text.len) break;
            var wlen: usize = 0;
            while (i < text.len and isAsciiWordChar(text[i])) : (i += 1) {
                if (wlen < word_buf.len) {
                    const c = text[i];
                    word_buf[wlen] = if (c >= 'A' and c <= 'Z') c + 32 else c;
                    wlen += 1;
                }
            }
            if (wlen < 2) continue;
            const word = word_buf[0..wlen];
            if (isStopWord(word)) continue;

            self.total_word_tokens += 1;
            const wh = hashLowerFnv(word);
            self.addTerm(wh, field_weight);

            // Word 1-gram
            addHashedFeature(&self.emb, wh ^ 0x5731_4752_414D_0001, 1.05 * field_weight);

            // Morphological 4-char prefix stem (links quantize/quantization, kernel/kernels, tile/tiling, reduce/reduction!)
            if (wlen >= 4) {
                const stem = word[0..@min(wlen, 4)];
                const sh = hashLowerFnv(stem) ^ 0x5354_454D_3443_0004;
                addHashedFeature(&self.emb, sh, 1.15 * field_weight);
            }

            // Word 2-gram (moderate weight so word-order shifts don't drown morphological similarity)
            if (has_prev) {
                const bh = splitmix64((prev_word_hash *% 0x9E3779B97F4A7C15) ^ (wh *% 0xBF58476D1CE4E5B9));
                addHashedFeature(&self.emb, bh ^ 0x5732_4752_414D_0002, 0.55 * field_weight);
            }
            prev_word_hash = wh;
            has_prev = true;

            // Character 3-grams
            if (wlen >= 3) {
                var ci: usize = 0;
                while (ci + 3 <= wlen) : (ci += 1) {
                    const tri: u64 = (@as(u64, word[ci]) << 16) |
                        (@as(u64, word[ci + 1]) << 8) |
                        @as(u64, word[ci + 2]);
                    const ch = splitmix64(tri ^ 0x4333_4752_414D_0003);
                    addHashedFeature(&self.emb, ch, 0.72 * field_weight);
                }
            }
        }
    }

    fn finalize(self: *ExtractedFeatures) void {
        normalizeEmb128(&self.emb);
        if (self.terms_len > 1) {
            std.sort.pdq(TermWeight, self.terms_buf[0..self.terms_len], {}, struct {
                fn lessThan(_: void, a: TermWeight, b: TermWeight) bool {
                    return a.hash < b.hash;
                }
            }.lessThan);
        }
    }
};

/// Public helper: build a normalized 128-dim signed feature-hashed embedding from text.
pub fn computeTextEmbedding128(text: []const u8) Emb128 {
    var ef = ExtractedFeatures{};
    ef.ingestText(text, 1.0);
    ef.finalize();
    return ef.emb;
}

/// Fast path normalization: strip leading `./` or `/`, lowercase copy into stack buffer.
fn normalizePathBuf(raw: []const u8, out: []u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t\r\n\"'`,;()[]{}");
    while (std.mem.startsWith(u8, s, "./")) s = s[2..];
    while (s.len > 0 and s[0] == '/') s = s[1..];
    const n = @min(s.len, out.len);
    for (0..n) |i| {
        const c = s[i];
        out[i] = if (c >= 'A' and c <= 'Z') c + 32 else if (c == '\\') '/' else c;
    }
    return out[0..n];
}

/// Path/module ownership overlap score in [0.0, 1.0].
pub fn pathOverlapScore(owned_norm: []const u8, post_norm: []const u8) f32 {
    if (owned_norm.len == 0 or post_norm.len == 0) return 0.0;
    if (std.mem.eql(u8, owned_norm, post_norm)) return 1.0;

    if (post_norm.len > owned_norm.len and std.mem.startsWith(u8, post_norm, owned_norm)) {
        if (owned_norm[owned_norm.len - 1] == '/' or post_norm[owned_norm.len] == '/') return 0.95;
    }
    if (owned_norm.len > post_norm.len and std.mem.startsWith(u8, owned_norm, post_norm)) {
        if (post_norm[post_norm.len - 1] == '/' or owned_norm[post_norm.len] == '/') return 0.85;
    }
    if (owned_norm.len > post_norm.len and std.mem.endsWith(u8, owned_norm, post_norm)) {
        if (owned_norm[owned_norm.len - post_norm.len - 1] == '/') return 0.82;
    }
    if (post_norm.len > owned_norm.len and std.mem.endsWith(u8, post_norm, owned_norm)) {
        if (post_norm[post_norm.len - owned_norm.len - 1] == '/') return 0.82;
    }
    const s1 = std.mem.lastIndexOfScalar(u8, owned_norm, '/');
    const s2 = std.mem.lastIndexOfScalar(u8, post_norm, '/');
    if (s1 != null and s2 != null and s1.? > 0 and s1.? == s2.?) {
        if (std.mem.eql(u8, owned_norm[0..s1.?], post_norm[0..s2.?])) return 0.45;
    }
    return 0.0;
}

fn looksLikeCodePath(tok: []const u8) bool {
    if (tok.len < 4 or tok.len > 160) return false;
    if (std.mem.indexOfScalar(u8, tok, '/') != null) {
        if (std.mem.indexOf(u8, tok, "://") != null) return false;
        return std.mem.indexOfScalar(u8, tok, '.') != null or tok[tok.len - 1] == '/';
    }
    const exts = [_][]const u8{
        ".zig", ".cu", ".cuh", ".py", ".ts", ".tsx", ".js", ".rs",
        ".go",  ".c",  ".h",   ".cpp", ".hpp", ".md", ".json", ".yaml",
        ".yml", ".sh", ".toml", ".sql",
    };
    for (exts) |ext| {
        if (tok.len > ext.len and std.ascii.endsWithIgnoreCase(tok, ext)) return true;
    }
    return false;
}

fn extractMentionsAndPathsFromText(
    allocator: std.mem.Allocator,
    text: []const u8,
    mentions_out: *std.ArrayList(u64),
    paths_out: *std.ArrayList([]u8),
) !void {
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and (text[i] == ' ' or text[i] == '\n' or text[i] == '\r' or text[i] == '\t')) : (i += 1) {}
        if (i >= text.len) break;
        const start = i;
        while (i < text.len and text[i] != ' ' and text[i] != '\n' and text[i] != '\r' and text[i] != '\t') : (i += 1) {}
        const raw_tok = text[start..i];
        const tok = std.mem.trim(u8, raw_tok, ".,:;!?()[]{}\"'`<>");
        if (tok.len < 2) continue;

        if (tok[0] == '@' and tok.len >= 2) {
            const handle = std.mem.trim(u8, tok[1..], ".,:;!?()[]{}\"'`");
            if (handle.len >= 2 and !std.ascii.eqlIgnoreCase(handle, "all") and !std.ascii.eqlIgnoreCase(handle, "everyone")) {
                const h = hashLowerFnv(handle);
                var dup = false;
                for (mentions_out.items) |ex| {
                    if (ex == h) {
                        dup = true;
                        break;
                    }
                }
                if (!dup and mentions_out.items.len < 32) {
                    try mentions_out.append(h);
                }
            }
        } else if (paths_out.items.len < 16 and looksLikeCodePath(tok)) {
            var pbuf: [192]u8 = undefined;
            const norm = normalizePathBuf(tok, &pbuf);
            if (norm.len >= 3) {
                var dup = false;
                for (paths_out.items) |ep| {
                    if (std.mem.eql(u8, ep, norm)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    try paths_out.append(try allocator.dupe(u8, norm));
                }
            }
        }
    }
}

/// 64-bit topic-cluster affinity SimHash compatible with `batch_affinity.hammingOverlap`.
pub fn computeClusterAffinityHash(
    team_hash: u64,
    agent_emb: *const Emb128,
    item_topic_hashes: []const u64,
    item_embs: []const *const Emb128,
) u64 {
    var acc: [64]f32 = [_]f32{0.0} ** 64;

    if (team_hash != 0) {
        const th = splitmix64(team_hash ^ 0x5445_414D_414E_4348);
        for (0..64) |b| {
            acc[b] += if (((th >> @intCast(b)) & 1) != 0) 6.0 else -6.0;
        }
    }

    for (0..64) |b| {
        const v = agent_emb[b] + 0.75 * agent_emb[b + 64];
        acc[b] += v * 8.0;
    }

    for (item_topic_hashes) |th_raw| {
        if (th_raw == 0) continue;
        const th = splitmix64(th_raw ^ 0x544F_5049_435F_4853);
        for (0..64) |b| {
            acc[b] += if (((th >> @intCast(b)) & 1) != 0) 2.5 else -2.5;
        }
    }
    for (item_embs) |ie| {
        for (0..64) |b| {
            const v = ie[b] + 0.75 * ie[b + 64];
            acc[b] += v * 4.0;
        }
    }

    var sig: u64 = 0;
    for (0..64) |b| {
        if (acc[b] >= 0.0) {
            sig |= (@as(u64, 1) << @intCast(b));
        }
    }
    return sig;
}

/// Number of matching bits in [0..64] (mirrors `batch_affinity.hammingOverlap`).
pub inline fn hammingOverlap(a: u64, b: u64) u8 {
    return @intCast(64 - @as(u8, @popCount(a ^ b)));
}

// -----------------------------------------------------------------------------
// Wave 12 (#6c): Optional Async Sidecar Dense Embedding Support (<= 512-dim)
// -----------------------------------------------------------------------------

/// L2-normalized dense semantic embedding vector (up to 512 dims, e.g. 384-dim bge-small-en-v1.5).
pub const DenseEmb = struct {
    vals: [MAX_DENSE_EMB_DIM]f32 = [_]f32{0.0} ** MAX_DENSE_EMB_DIM,
    dim: u16 = 0,

    pub inline fn isValid(self: *const DenseEmb) bool {
        return self.dim > 0;
    }

    pub fn setAndNormalize(self: *DenseEmb, raw: []const f32) bool {
        const d: usize = @min(raw.len, MAX_DENSE_EMB_DIM);
        if (d == 0) return false;
        var sq: f64 = 0.0;
        for (0..d) |i| {
            const v = raw[i];
            if (!std.math.isFinite(v)) return false;
            self.vals[i] = v;
            sq += @as(f64, v) * @as(f64, v);
        }
        if (sq <= 1e-12) return false;
        const inv: f32 = @floatCast(1.0 / @sqrt(sq));
        for (0..d) |i| {
            self.vals[i] *= inv;
        }
        if (d < MAX_DENSE_EMB_DIM) {
            @memset(self.vals[d..], 0.0);
        }
        self.dim = @intCast(d);
        return true;
    }

    pub fn cosineSlice(self: *const DenseEmb, other: []const f32) f32 {
        if (self.dim == 0 or other.len != self.dim) return 0.0;
        const d: usize = self.dim;
        var acc0: Vec4f = @splat(0.0);
        var acc1: Vec4f = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= d) : (i += 8) {
            const a0: Vec4f = self.vals[i..][0..4].*;
            const b0: Vec4f = other[i..][0..4].*;
            acc0 += a0 * b0;
            const a1: Vec4f = self.vals[i + 4 ..][0..4].*;
            const b1: Vec4f = other[i + 4 ..][0..4].*;
            acc1 += a1 * b1;
        }
        var sum: f32 = @reduce(.Add, acc0 + acc1);
        while (i < d) : (i += 1) {
            sum += self.vals[i] * other[i];
        }
        return std.math.clamp(sum, -1.0, 1.0);
    }

    pub fn cosine(a: *const DenseEmb, b: *const DenseEmb) f32 {
        if (b.dim == 0) return 0.0;
        return a.cosineSlice(b.vals[0..b.dim]);
    }
};

pub const ParsedHttpUrl = struct {
    host: []const u8,
    port: u16,
    path: []const u8,
};

fn containsControlOrSpace(s: []const u8) bool {
    for (s) |c| {
        if (c <= 0x1F or c == 0x7F or c == ' ') return true;
    }
    return false;
}

pub fn parseHttpUrl(url: []const u8) ?ParsedHttpUrl {
    // Reject any embedded ASCII control characters (<= 0x1F, 0x7F, including CR/LF)
    // before parsing so CRLF header injection can never sneak past host/path parsing.
    for (url) |c| {
        if (c <= 0x1F or c == 0x7F) return null;
    }
    const trimmed = std.mem.trim(u8, url, " ");
    if (trimmed.len < 8) return null;
    if (!std.ascii.startsWithIgnoreCase(trimmed, "http://")) return null;
    const rest = trimmed[7..];
    if (rest.len == 0) return null;

    const slash_idx = std.mem.indexOfScalar(u8, rest, '/');
    const authority = if (slash_idx) |si| rest[0..si] else rest;
    const path = if (slash_idx) |si| rest[si..] else "/v1/embeddings";
    if (authority.len == 0) return null;

    var host: []const u8 = authority;
    var port: u16 = 80;
    if (authority[0] == '[') {
        const rb = std.mem.indexOfScalar(u8, authority, ']') orelse return null;
        host = authority[1..rb];
        if (rb + 1 < authority.len) {
            if (authority[rb + 1] != ':') return null;
            port = std.fmt.parseInt(u16, authority[rb + 2 ..], 10) catch return null;
        }
    } else if (std.mem.lastIndexOfScalar(u8, authority, ':')) |colon| {
        host = authority[0..colon];
        port = std.fmt.parseInt(u16, authority[colon + 1 ..], 10) catch return null;
    }
    if (host.len == 0 or port == 0) return null;
    if (containsControlOrSpace(host) or containsControlOrSpace(path)) return null;
    return .{ .host = host, .port = port, .path = path };
}

fn truncateUtf8Safe(s: []const u8, max_bytes: usize) []const u8 {
    if (s.len <= max_bytes) return s;
    var end = max_bytes;
    while (end > 0 and (s[end] & 0xC0) == 0x80) : (end -= 1) {}
    return s[0..end];
}

pub fn decodeChunkedBody(alloc: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).init(alloc);
    errdefer out.deinit();
    var pos: usize = 0;
    while (pos < raw.len) {
        const crlf = std.mem.indexOfPos(u8, raw, pos, "\r\n") orelse return error.InvalidChunkedEncoding;
        const size_line = raw[pos..crlf];
        const semi = std.mem.indexOfScalar(u8, size_line, ';') orelse size_line.len;
        const hex_str = std.mem.trim(u8, size_line[0..semi], " \t");
        if (hex_str.len == 0) return error.InvalidChunkedEncoding;
        const chunk_len = std.fmt.parseInt(usize, hex_str, 16) catch return error.InvalidChunkedEncoding;
        pos = crlf + 2;
        if (chunk_len == 0) break;
        if (pos + chunk_len > raw.len) return error.InvalidChunkedEncoding;
        try out.appendSlice(raw[pos .. pos + chunk_len]);
        pos += chunk_len;
        if (pos + 2 <= raw.len and raw[pos] == '\r' and raw[pos + 1] == '\n') {
            pos += 2;
        }
    }
    return out.toOwnedSlice();
}

pub fn parseEmbeddingResponseJson(alloc: std.mem.Allocator, body: []const u8, out: *DenseEmb) bool {
    if (!grammar_pda.validateJsonNestingDepth(body, MAX_BOARD_JSON_DEPTH)) return false;
    var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const root = parsed.value.object;

    var emb_arr_opt: ?[]const std.json.Value = null;
    if (root.get("data")) |dv| {
        if (dv == .array and dv.array.items.len > 0 and dv.array.items[0] == .object) {
            if (dv.array.items[0].object.get("embedding")) |ev| {
                if (ev == .array) emb_arr_opt = ev.array.items;
            }
        }
    }
    if (emb_arr_opt == null) {
        if (root.get("embedding")) |ev| {
            if (ev == .array) emb_arr_opt = ev.array.items;
        }
    }
    const items = emb_arr_opt orelse return false;
    if (items.len == 0) return false;

    const d = @min(items.len, MAX_DENSE_EMB_DIM);
    var tmp: [MAX_DENSE_EMB_DIM]f32 = undefined;
    for (0..d) |i| {
        tmp[i] = switch (items[i]) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return false,
        };
    }
    return out.setAndNormalize(tmp[0..d]);
}

fn remainingDeadlineMs(deadline_ms: i64) i32 {
    const now = std.time.milliTimestamp();
    if (now >= deadline_ms) return 0;
    const diff = deadline_ms - now;
    return @intCast(@min(diff, @as(i64, std.math.maxInt(i32))));
}

fn fetchEmbeddingHttp(
    alloc: std.mem.Allocator,
    url: []const u8,
    model: []const u8,
    api_key: []const u8,
    input_text: []const u8,
    timeout_ms: u32,
    out_emb: *DenseEmb,
) !void {
    const parsed_url = parseHttpUrl(url) orelse return error.InvalidEmbedUrl;
    const eff_timeout: u32 = if (timeout_ms > 0) @min(timeout_ms, 5000) else DEFAULT_EMBED_TIMEOUT_MS;
    const deadline_ms = std.time.milliTimestamp() + @as(i64, eff_timeout);

    // Resolve address (fast-path IP literals without DNS latency)
    var resolved_addr: std.net.Address = undefined;
    if (std.net.Address.parseIp(parsed_url.host, parsed_url.port)) |ip_addr| {
        resolved_addr = ip_addr;
    } else |_| {
        const list = try std.net.getAddressList(alloc, parsed_url.host, parsed_url.port);
        defer list.deinit();
        if (list.addrs.len == 0) return error.EmbedResolveFailed;
        resolved_addr = list.addrs[0];
    }

    const fd = try std.posix.socket(resolved_addr.any.family, std.posix.SOCK.STREAM, std.posix.IPPROTO.TCP);
    defer std.posix.close(fd);

    const cur_flags = try std.posix.fcntl(fd, std.posix.F.GETFL, 0);
    const nb_flag: usize = @as(u32, @bitCast(std.posix.O{ .NONBLOCK = true }));
    _ = try std.posix.fcntl(fd, std.posix.F.SETFL, cur_flags | nb_flag);

    var connect_in_progress = false;
    std.posix.connect(fd, &resolved_addr.any, resolved_addr.getOsSockLen()) catch |err| switch (err) {
        error.WouldBlock => connect_in_progress = true,
        else => return err,
    };
    if (connect_in_progress) {
        const rem = remainingDeadlineMs(deadline_ms);
        if (rem <= 0) return error.EmbedTimeout;
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        const ready = try std.posix.poll(&pfd, rem);
        if (ready <= 0) return error.EmbedTimeout;
        try std.posix.getsockoptError(fd);
    }

    // Build JSON body: {"model":"...","input":"..."}
    var body = std.ArrayList(u8).init(alloc);
    defer body.deinit();
    const bw = body.writer();
    try bw.writeAll("{\"model\":");
    try std.json.stringify(model, .{}, bw);
    try bw.writeAll(",\"input\":");
    try std.json.stringify(truncateUtf8Safe(input_text, 2048), .{}, bw);
    try bw.writeByte('}');

    // Build HTTP/1.1 POST request (never logs api_key)
    var req_buf = std.ArrayList(u8).init(alloc);
    defer req_buf.deinit();
    const rw = req_buf.writer();
    try rw.print(
        "POST {s} HTTP/1.1\r\nHost: {s}:{d}\r\nContent-Type: application/json\r\nAccept: application/json\r\nConnection: close\r\n",
        .{ parsed_url.path, parsed_url.host, parsed_url.port },
    );
    if (api_key.len > 0) {
        try rw.print("Authorization: Bearer {s}\r\n", .{api_key});
    }
    try rw.print("Content-Length: {d}\r\n\r\n", .{body.items.len});
    try rw.writeAll(body.items);

    // Non-blocking deadline-bounded write loop
    var sent: usize = 0;
    while (sent < req_buf.items.len) {
        const rem = remainingDeadlineMs(deadline_ms);
        if (rem <= 0) return error.EmbedTimeout;
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.OUT, .revents = 0 }};
        const ready = try std.posix.poll(&pfd, rem);
        if (ready <= 0) return error.EmbedTimeout;
        const n = std.posix.write(fd, req_buf.items[sent..]) catch |err| switch (err) {
            error.WouldBlock => continue,
            else => return err,
        };
        if (n == 0) return error.EmbedWriteClosed;
        sent += n;
    }

    // Non-blocking deadline-bounded read loop (capped at 256 KiB)
    var resp_buf = std.ArrayList(u8).init(alloc);
    defer resp_buf.deinit();
    const max_resp_bytes: usize = 256 * 1024;
    var header_end_opt: ?usize = null;
    var expected_body_len: ?usize = null;
    var is_chunked = false;
    var tmp_read: [4096]u8 = undefined;

    while (resp_buf.items.len < max_resp_bytes) {
        const rem = remainingDeadlineMs(deadline_ms);
        if (rem <= 0) return error.EmbedTimeout;
        var pfd = [_]std.posix.pollfd{.{ .fd = fd, .events = std.posix.POLL.IN, .revents = 0 }};
        const ready = try std.posix.poll(&pfd, rem);
        if (ready <= 0) return error.EmbedTimeout;
        const n = std.posix.read(fd, &tmp_read) catch |err| switch (err) {
            error.WouldBlock => continue,
            else => return err,
        };
        if (n == 0) break;
        const take = @min(n, max_resp_bytes - resp_buf.items.len);
        try resp_buf.appendSlice(tmp_read[0..take]);

        if (header_end_opt == null) {
            if (std.mem.indexOf(u8, resp_buf.items, "\r\n\r\n")) |hend| {
                header_end_opt = hend;
                const hdrs = resp_buf.items[0..hend];
                var hlines = std.mem.splitSequence(u8, hdrs, "\r\n");
                const status_line = hlines.next() orelse return error.EmbedInvalidHttp;
                var sl_it = std.mem.tokenizeScalar(u8, status_line, ' ');
                _ = sl_it.next() orelse return error.EmbedInvalidHttp;
                const code_str = sl_it.next() orelse return error.EmbedInvalidHttp;
                const code = std.fmt.parseInt(u16, code_str, 10) catch return error.EmbedInvalidHttp;
                if (code != 200) return error.EmbedHttpNon200;

                while (hlines.next()) |hl| {
                    const colon = std.mem.indexOfScalar(u8, hl, ':') orelse continue;
                    const hk = std.mem.trim(u8, hl[0..colon], " \t");
                    const hv = std.mem.trim(u8, hl[colon + 1 ..], " \t");
                    if (std.ascii.eqlIgnoreCase(hk, "content-length")) {
                        expected_body_len = std.fmt.parseInt(usize, hv, 10) catch null;
                    } else if (std.ascii.eqlIgnoreCase(hk, "transfer-encoding")) {
                        if (std.ascii.indexOfIgnoreCase(hv, "chunked") != null) is_chunked = true;
                    }
                }
            }
        }
        if (header_end_opt) |hend| {
            const body_have = resp_buf.items.len - (hend + 4);
            if (expected_body_len) |exp_len| {
                if (body_have >= exp_len) break;
            } else if (is_chunked) {
                if (std.mem.indexOf(u8, resp_buf.items[hend + 4 ..], "\r\n0\r\n") != null or
                    std.mem.startsWith(u8, resp_buf.items[hend + 4 ..], "0\r\n"))
                {
                    break;
                }
            }
        }
    }

    const hend = header_end_opt orelse return error.EmbedInvalidHttp;
    const raw_body = resp_buf.items[hend + 4 ..];
    const body_slice = if (expected_body_len) |exp_len|
        raw_body[0..@min(raw_body.len, exp_len)]
    else
        raw_body;

    if (is_chunked) {
        const decoded = try decodeChunkedBody(alloc, body_slice);
        defer alloc.free(decoded);
        if (!parseEmbeddingResponseJson(alloc, decoded, out_emb)) return error.EmbedParseFailed;
    } else {
        if (!parseEmbeddingResponseJson(alloc, body_slice, out_emb)) return error.EmbedParseFailed;
    }
}

const EmbedJobKind = enum(u8) {
    agent = 0,
    post = 1,
};

const EmbedJob = struct {
    kind: EmbedJobKind = .post,
    post_id: u64 = 0,
    agent_id: []u8 = &.{},
    text: []u8 = &.{},

    fn deinit(self: *EmbedJob, allocator: std.mem.Allocator) void {
        if (self.agent_id.len > 0) allocator.free(self.agent_id);
        if (self.text.len > 0) allocator.free(self.text);
        self.agent_id = &.{};
        self.text = &.{};
    }
};

// -----------------------------------------------------------------------------
// Internal Stored Records & Zero-Contention Stack Scoring Snapshot
// -----------------------------------------------------------------------------

const StoredPost = struct {
    id: u64,
    epoch: u64,
    timestamp_ms: i64,
    priority: Priority,
    author_id: []u8,
    author_hash: u64,
    team: []u8,
    team_hash: u64,
    topic: []u8,
    topic_hash: u64,
    text: []u8,
    paths: [][]u8,
    tags: [][]u8,
    tag_hashes: []u64,
    mention_hashes: []u64,
    terms: []TermWeight, // weight = precomputed BM25 (idf * tf_norm) for zero-hashmap scoring!
    total_word_tokens: u32,
    emb: Emb128,
    dense_emb: ?*DenseEmb = null,
    novelty: f32,
    est_tokens: usize,
    indexed: bool = false,

    fn deinit(self: *StoredPost, allocator: std.mem.Allocator) void {
        if (self.author_id.len > 0) allocator.free(self.author_id);
        if (self.team.len > 0) allocator.free(self.team);
        if (self.topic.len > 0) allocator.free(self.topic);
        if (self.text.len > 0) allocator.free(self.text);
        for (self.paths) |p| allocator.free(p);
        if (self.paths.len > 0) allocator.free(self.paths);
        for (self.tags) |t| allocator.free(t);
        if (self.tags.len > 0) allocator.free(self.tags);
        if (self.tag_hashes.len > 0) allocator.free(self.tag_hashes);
        if (self.mention_hashes.len > 0) allocator.free(self.mention_hashes);
        if (self.terms.len > 0) allocator.free(self.terms);
        if (self.dense_emb) |de| {
            allocator.destroy(de);
            self.dense_emb = null;
        }
    }
};

/// Stack-copied immutable scoring view of an indexed post so the Grace-CPU worker
/// thread scores ALL N=100..1,000+ agents WITHOUT holding `posts_mu` (giving <5 us
/// non-blocking `postMessage()` returns even under heavy concurrent load!).
const ScoreView = struct {
    id: u64 = 0,
    timestamp_ms: i64 = 0,
    priority: Priority = .normal,
    author_hash: u64 = 0,
    team_hash: u64 = 0,
    topic_hash: u64 = 0,
    novelty: f32 = 1.0,
    emb: Emb128 = [_]f32{0.0} ** EMB_DIM,
    dense_dim: u16 = 0,
    dense_vals: [MAX_DENSE_EMB_DIM]f32 = undefined,

    mentions_buf: [32]u64 = undefined,
    mentions_len: usize = 0,
    tags_buf: [24]u64 = undefined,
    tags_len: usize = 0,
    terms_buf: [MAX_TERMS]TermWeight = undefined,
    terms_len: usize = 0,

    paths_storage: [16][160]u8 = undefined,
    paths_lens: [16]u16 = [_]u16{0} ** 16,
    paths_len: usize = 0,

    fn fromPost(p: *const StoredPost) ScoreView {
        var sv = ScoreView{
            .id = p.id,
            .timestamp_ms = p.timestamp_ms,
            .priority = p.priority,
            .author_hash = p.author_hash,
            .team_hash = p.team_hash,
            .topic_hash = p.topic_hash,
            .novelty = p.novelty,
            .emb = p.emb,
        };
        if (p.dense_emb) |de| {
            if (de.dim > 0) {
                const d: usize = @min(@as(usize, de.dim), MAX_DENSE_EMB_DIM);
                sv.dense_dim = @intCast(d);
                @memcpy(sv.dense_vals[0..d], de.vals[0..d]);
            }
        }
        sv.mentions_len = @min(p.mention_hashes.len, sv.mentions_buf.len);
        if (sv.mentions_len > 0) @memcpy(sv.mentions_buf[0..sv.mentions_len], p.mention_hashes[0..sv.mentions_len]);

        sv.tags_len = @min(p.tag_hashes.len, sv.tags_buf.len);
        if (sv.tags_len > 0) @memcpy(sv.tags_buf[0..sv.tags_len], p.tag_hashes[0..sv.tags_len]);

        sv.terms_len = @min(p.terms.len, sv.terms_buf.len);
        if (sv.terms_len > 0) @memcpy(sv.terms_buf[0..sv.terms_len], p.terms[0..sv.terms_len]);

        sv.paths_len = @min(p.paths.len, sv.paths_storage.len);
        for (0..sv.paths_len) |i| {
            const n = @min(p.paths[i].len, sv.paths_storage[i].len);
            @memcpy(sv.paths_storage[i][0..n], p.paths[i][0..n]);
            sv.paths_lens[i] = @intCast(n);
        }
        return sv;
    }
};

const ScoredInboxItem = struct {
    post_id: u64,
    score: f32,
    features: [NUM_FEATURES]f32,
    hard_priority: bool,
};

const AgentEntry = struct {
    agent_id: []u8,
    agent_id_hash: u64,
    team: []u8,
    team_hash: u64,
    role_desc: []u8,
    active_task: []u8,
    owned_paths: [][]u8,
    depends_on: [][]u8,
    depends_on_hashes: []u64,
    tags: [][]u8,
    terms: []TermWeight,
    emb: Emb128,
    dense_emb: ?*DenseEmb = null,
    weights: [NUM_FEATURES]f32,
    bias: f32,
    pref_emb: Emb128,
    cursor_post_id: u64,
    last_cluster_hash: u64,
    inbox: std.ArrayList(ScoredInboxItem),
    feedback_count: u64,

    fn freeProfilePayload(self: *AgentEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.team);
        allocator.free(self.role_desc);
        allocator.free(self.active_task);
        for (self.owned_paths) |p| allocator.free(p);
        allocator.free(self.owned_paths);
        for (self.depends_on) |d| allocator.free(d);
        allocator.free(self.depends_on);
        allocator.free(self.depends_on_hashes);
        for (self.tags) |t| allocator.free(t);
        allocator.free(self.tags);
        allocator.free(self.terms);
    }

    fn deinit(self: *AgentEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.agent_id);
        self.freeProfilePayload(allocator);
        if (self.dense_emb) |de| {
            allocator.destroy(de);
            self.dense_emb = null;
        }
        self.inbox.deinit();
        allocator.destroy(self);
    }
};

// -----------------------------------------------------------------------------
// 3-Zone Cache-Aligned Prompt Formatter & Splicer
// -----------------------------------------------------------------------------

fn sanitizeOneLine(out: *std.ArrayList(u8), s: []const u8, max_chars: usize) !void {
    const lim = @min(s.len, max_chars);
    var last_space = false;
    for (s[0..lim]) |c| {
        if (c == '\n' or c == '\r' or c == '\t') {
            if (!last_space) {
                try out.append(' ');
                last_space = true;
            }
        } else if (c == '"') {
            try out.append('\'');
            last_space = false;
        } else {
            try out.append(c);
            last_space = (c == ' ');
        }
    }
    if (s.len > max_chars and max_chars >= 3) {
        try out.appendSlice("...");
    }
}

/// Deterministic append-only Zone-2 delta formatter.
/// NEVER mutates Zone 0 (system prompt) or Zone 1 (agent role + prior turns).
pub fn formatCacheAlignedDelta(
    allocator: std.mem.Allocator,
    epoch: u64,
    digest: []const u8,
    items: []const FeedItem,
    max_tokens: usize,
) ![]u8 {
    var out = std.ArrayList(u8).init(allocator);
    errdefer out.deinit();
    const w = out.writer();

    try w.print("[FOR-YOU FEED epoch={d} digest=\"", .{epoch});
    try sanitizeOneLine(&out, digest, MAX_DIGEST_BYTES);
    try w.print("\" items={d}]", .{items.len});

    const footer = "\n[/FOR-YOU FEED]";
    const max_chars: usize = if (max_tokens > 8) (max_tokens - 6) * 4 else max_tokens * 4;

    for (items) |it| {
        const before_len = out.items.len;
        try w.print("\n- #{d} [{s}] @{s} (score={d:.2}, why={s}): ", .{
            it.post_id,
            it.priority.asStr(),
            it.author_id,
            it.score,
            it.reason,
        });
        const budget_left = if (max_chars > out.items.len + footer.len + 4)
            max_chars - out.items.len - footer.len - 4
        else
            0;
        if (budget_left < 12) {
            out.shrinkRetainingCapacity(before_len);
            break;
        }
        try sanitizeOneLine(&out, it.text, budget_left);
    }

    try w.writeAll(footer);
    return out.toOwnedSlice();
}

/// Splice a Zone-2 `[FOR-YOU FEED ...]` delta cleanly into a rendered Qwen3.8/Qwen4/ChatML
/// prompt right before the final `<|im_end|>\n<|im_start|>assistant` boundary so:
///   * Zone 0 (`<|im_start|>system\n...<|im_end|>\n`) stays 100% byte-identical!
///   * Zone 1 (agent role + prior history turns) stays 100% byte-identical!
///   * Zone 2 is strictly append-only at the tail of the latest user turn!
pub fn spliceForYouIntoPrompt(
    allocator: std.mem.Allocator,
    rendered_prompt: []const u8,
    zone2_delta: []const u8,
) ![]u8 {
    if (zone2_delta.len == 0) return allocator.dupe(u8, rendered_prompt);

    const asst_marker = "<|im_start|>assistant";
    const im_end = "<|im_end|>";

    if (std.mem.lastIndexOf(u8, rendered_prompt, asst_marker)) |asst_pos| {
        const prefix = rendered_prompt[0..asst_pos];
        const suffix = rendered_prompt[asst_pos..];
        if (std.mem.lastIndexOf(u8, prefix, im_end)) |end_pos| {
            var out = try std.ArrayList(u8).initCapacity(allocator, rendered_prompt.len + zone2_delta.len + 2);
            errdefer out.deinit();
            try out.appendSlice(rendered_prompt[0..end_pos]);
            try out.appendSlice("\n\n");
            try out.appendSlice(zone2_delta);
            try out.appendSlice(rendered_prompt[end_pos..]);
            return out.toOwnedSlice();
        }
        var out = try std.ArrayList(u8).initCapacity(allocator, rendered_prompt.len + zone2_delta.len + 32);
        errdefer out.deinit();
        try out.appendSlice(prefix);
        try out.appendSlice("<|im_start|>user\n");
        try out.appendSlice(zone2_delta);
        try out.appendSlice("<|im_end|>\n");
        try out.appendSlice(suffix);
        return out.toOwnedSlice();
    }

    var out = try std.ArrayList(u8).initCapacity(allocator, rendered_prompt.len + zone2_delta.len + 2);
    errdefer out.deinit();
    try out.appendSlice(rendered_prompt);
    try out.appendSlice("\n\n");
    try out.appendSlice(zone2_delta);
    return out.toOwnedSlice();
}

// -----------------------------------------------------------------------------
// Main Engine: AgentFeedBoard
// -----------------------------------------------------------------------------

pub const AgentFeedBoard = struct {
    allocator: std.mem.Allocator,
    config: BoardConfig,

    // Strict deadlock-free lock hierarchy:
    //   * `posts_mu` < `agents_mu` (when both needed, ALWAYS lock `posts_mu` first).
    //   * `queue_mu` is ALWAYS acquired alone (never nested with `posts_mu` or `agents_mu`).
    //   * `postMessage` ONLY locks `posts_mu` (~1-2 us) and `queue_mu` (~0.3 us), NEVER
    //     blocked by the background scorer holding `agents_mu`!
    posts_mu: std.Thread.Mutex = .{},
    agents_mu: std.Thread.Mutex = .{},
    queue_mu: std.Thread.Mutex = .{},
    score_cond: std.Thread.Condition = .{},
    done_cond: std.Thread.Condition = .{},

    // Fixed-size O(1) post ring buffer (protected by `posts_mu`)
    posts_ring: []?StoredPost,
    ring_mask: usize,
    next_post_id: u64 = 1,
    total_posts: u64 = 0,
    epoch: u64 = 0,

    // Live corpus document frequency for BM25/TF-IDF (protected by `posts_mu`)
    doc_freq: std.AutoHashMap(u64, u32),
    total_docs_indexed: u64 = 0,

    // Compact global board state for Pinned Global Digest (protected by `posts_mu`)
    build_red: bool = false,
    build_status_note: [72]u8 = [_]u8{0} ** 72,
    build_status_len: usize = 0,
    active_blockers: usize = 0,
    latest_blocker_note: [80]u8 = [_]u8{0} ** 80,
    latest_blocker_len: usize = 0,
    latest_milestone_note: [72]u8 = [_]u8{0} ** 72,
    latest_milestone_len: usize = 0,

    // Registered agents (protected by `agents_mu`; `agent_count` mirrors len atomically for digest!)
    agents: std.ArrayList(*AgentEntry),
    agent_index: std.StringHashMap(usize),
    agent_count: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

    // Async Grace-CPU scorer thread queue (protected by `queue_mu`)
    score_queue: [SCORE_QUEUE_CAP]u64 = [_]u64{0} ** SCORE_QUEUE_CAP,
    q_head: usize = 0,
    q_count: usize = 0,
    in_flight: bool = false,
    stop: bool = false,
    worker: ?std.Thread = null,

    // Wave 12 (#6c): Optional background sidecar embedder thread (only spawned when `embed_url.len > 0`!)
    // `embed_mu` is ALWAYS acquired alone (never nested with `posts_mu`, `agents_mu`, or `queue_mu`).
    embed_enabled: bool = false,
    embed_url: []u8 = &.{},
    embed_api_key: []u8 = &.{},
    embed_model: []u8 = &.{},
    embed_weight: f32 = DEFAULT_EMBED_WEIGHT,
    embed_timeout_ms: u32 = DEFAULT_EMBED_TIMEOUT_MS,
    embed_mu: std.Thread.Mutex = .{},
    embed_cond: std.Thread.Condition = .{},
    embed_done_cond: std.Thread.Condition = .{},
    embed_queue: [EMBED_QUEUE_CAP]EmbedJob = [_]EmbedJob{.{}} ** EMBED_QUEUE_CAP,
    embed_q_head: usize = 0,
    embed_q_count: usize = 0,
    embed_in_flight: bool = false,
    embed_stop: bool = false,
    embed_worker: ?std.Thread = null,

    // Lock-free telemetry counters
    async_scored_pairs: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    score_batches: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    total_score_batch_ns: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    feeds_pulled: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    total_feed_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    total_broadcast_equiv_tokens: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    feedback_updates: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    embed_ok: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    embed_errors: std.atomic.Value(u64) = std.atomic.Value(u64).init(0),
    embed_dim: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

    pub fn init(allocator: std.mem.Allocator, cfg: BoardConfig) !*AgentFeedBoard {
        const self = try allocator.create(AgentFeedBoard);
        errdefer allocator.destroy(self);

        const cap_raw = @max(@as(usize, 64), cfg.max_posts);
        const ring_cap = std.math.ceilPowerOfTwo(usize, cap_raw) catch 4096;
        const posts_ring = try allocator.alloc(?StoredPost, ring_cap);
        errdefer allocator.free(posts_ring);
        @memset(posts_ring, null);

        const url_trim = std.mem.trim(u8, cfg.embed_url, " \t\r\n");
        const embed_on = url_trim.len > 0;
        const embed_url_dup: []u8 = if (embed_on) try allocator.dupe(u8, url_trim) else &.{};
        errdefer if (embed_url_dup.len > 0) allocator.free(embed_url_dup);
        const key_trim = std.mem.trim(u8, cfg.embed_api_key, " \t\r\n");
        const embed_key_dup: []u8 = if (embed_on and key_trim.len > 0) try allocator.dupe(u8, key_trim) else &.{};
        errdefer if (embed_key_dup.len > 0) allocator.free(embed_key_dup);
        const model_trim = std.mem.trim(u8, cfg.embed_model, " \t\r\n");
        const eff_model = if (model_trim.len > 0) model_trim else "bge-small-en-v1.5";
        const embed_model_dup: []u8 = if (embed_on) try allocator.dupe(u8, eff_model) else &.{};
        errdefer if (embed_model_dup.len > 0) allocator.free(embed_model_dup);
        const eff_weight: f32 = if (std.math.isFinite(cfg.embed_weight))
            std.math.clamp(cfg.embed_weight, 0.0, 2.0)
        else
            DEFAULT_EMBED_WEIGHT;
        const eff_timeout: u32 = if (cfg.embed_timeout_ms > 0) @min(cfg.embed_timeout_ms, 5000) else DEFAULT_EMBED_TIMEOUT_MS;

        self.* = .{
            .allocator = allocator,
            .config = cfg,
            .posts_ring = posts_ring,
            .ring_mask = ring_cap - 1,
            .doc_freq = std.AutoHashMap(u64, u32).init(allocator),
            .agents = std.ArrayList(*AgentEntry).init(allocator),
            .agent_index = std.StringHashMap(usize).init(allocator),
            .embed_enabled = embed_on,
            .embed_url = embed_url_dup,
            .embed_api_key = embed_key_dup,
            .embed_model = embed_model_dup,
            .embed_weight = eff_weight,
            .embed_timeout_ms = eff_timeout,
        };

        if (cfg.async_scoring) {
            self.worker = try std.Thread.spawn(.{}, scorerWorkerLoop, .{self});
        }
        errdefer {
            if (self.worker) |th| {
                self.queue_mu.lock();
                self.stop = true;
                self.score_cond.broadcast();
                self.queue_mu.unlock();
                th.join();
                self.worker = null;
            }
        }
        if (embed_on) {
            self.embed_worker = try std.Thread.spawn(.{}, embedWorkerLoop, .{self});
        }
        return self;
    }

    pub fn deinit(self: *AgentFeedBoard) void {
        if (self.embed_worker) |eth| {
            {
                self.embed_mu.lock();
                self.embed_stop = true;
                self.embed_cond.broadcast();
                self.embed_mu.unlock();
            }
            eth.join();
            self.embed_worker = null;
        }
        // Free any unconsumed queued embed jobs
        while (self.embed_q_count > 0) {
            self.embed_queue[self.embed_q_head].deinit(self.allocator);
            self.embed_q_head = (self.embed_q_head + 1) % EMBED_QUEUE_CAP;
            self.embed_q_count -= 1;
        }
        if (self.embed_url.len > 0) self.allocator.free(self.embed_url);
        if (self.embed_api_key.len > 0) self.allocator.free(self.embed_api_key);
        if (self.embed_model.len > 0) self.allocator.free(self.embed_model);

        if (self.worker) |th| {
            {
                self.queue_mu.lock();
                self.stop = true;
                self.score_cond.broadcast();
                self.queue_mu.unlock();
            }
            th.join();
            self.worker = null;
        }

        for (self.posts_ring) |*slot| {
            if (slot.*) |*p| {
                p.deinit(self.allocator);
                slot.* = null;
            }
        }
        self.allocator.free(self.posts_ring);

        for (self.agents.items) |ag| {
            ag.deinit(self.allocator);
        }
        self.agents.deinit();
        self.agent_index.deinit();
        self.doc_freq.deinit();
        self.allocator.destroy(self);
    }

    /// Wait until all asynchronously queued posts have been scored across all agents.
    pub fn flush(self: *AgentFeedBoard) void {
        if (!self.config.async_scoring) return;
        self.queue_mu.lock();
        defer self.queue_mu.unlock();
        while (self.q_count > 0 or self.in_flight) {
            self.done_cond.wait(&self.queue_mu);
        }
    }

    /// Wait until all asynchronously queued sidecar embedding jobs have completed.
    pub fn flushEmbed(self: *AgentFeedBoard) void {
        if (!self.embed_enabled) return;
        self.embed_mu.lock();
        defer self.embed_mu.unlock();
        while (self.embed_q_count > 0 or self.embed_in_flight) {
            self.embed_done_cond.wait(&self.embed_mu);
        }
    }

    inline fn getPostLocked(self: *AgentFeedBoard, post_id: u64) ?*StoredPost {
        if (post_id == 0 or post_id >= self.next_post_id) return null;
        const slot: usize = @intCast((post_id - 1) & self.ring_mask);
        if (self.posts_ring[slot]) |*p| {
            if (p.id == post_id) return p;
        }
        return null;
    }

    /// Register or update an agent profile (thread-safe). Backfills up to 64 recent posts.
    pub fn registerAgent(self: *AgentFeedBoard, reg: AgentRegistration) !struct { updated: bool, cluster_hash: u64, total_agents: usize } {
        const clean_id = std.mem.trim(u8, reg.agent_id, " \t\r\n");
        if (clean_id.len == 0) return error.InvalidAgentId;

        const team_dup = try self.allocator.dupe(u8, std.mem.trim(u8, reg.team, " \t\r\n"));
        errdefer self.allocator.free(team_dup);
        const role_dup = try self.allocator.dupe(u8, reg.role_desc);
        errdefer self.allocator.free(role_dup);
        const task_dup = try self.allocator.dupe(u8, reg.active_task);
        errdefer self.allocator.free(task_dup);

        var paths_list = std.ArrayList([]u8).init(self.allocator);
        errdefer {
            for (paths_list.items) |p| self.allocator.free(p);
            paths_list.deinit();
        }
        for (reg.owned_paths) |rp| {
            var pbuf: [256]u8 = undefined;
            const norm = normalizePathBuf(rp, &pbuf);
            if (norm.len > 0) try paths_list.append(try self.allocator.dupe(u8, norm));
        }

        var deps_list = std.ArrayList([]u8).init(self.allocator);
        errdefer {
            for (deps_list.items) |d| self.allocator.free(d);
            deps_list.deinit();
        }
        var dep_hashes = std.ArrayList(u64).init(self.allocator);
        errdefer dep_hashes.deinit();
        for (reg.depends_on) |rd| {
            const tr = std.mem.trim(u8, rd, " \t\r\n@");
            if (tr.len > 0) {
                try deps_list.append(try self.allocator.dupe(u8, tr));
                try dep_hashes.append(hashLowerFnv(tr));
            }
        }

        var tags_list = std.ArrayList([]u8).init(self.allocator);
        errdefer {
            for (tags_list.items) |t| self.allocator.free(t);
            tags_list.deinit();
        }
        for (reg.tags) |rt| {
            const tr = std.mem.trim(u8, rt, " \t\r\n#");
            if (tr.len > 0) try tags_list.append(try self.allocator.dupe(u8, tr));
        }

        var ef = ExtractedFeatures{};
        ef.ingestText(role_dup, 1.2);
        ef.ingestText(task_dup, 1.5);
        ef.ingestText(team_dup, 1.4);
        for (tags_list.items) |tg| ef.ingestText(tg, 2.0);
        for (paths_list.items) |op| ef.ingestText(op, 1.6);
        ef.finalize();

        const terms_owned = try self.allocator.dupe(TermWeight, ef.terms_buf[0..ef.terms_len]);
        errdefer self.allocator.free(terms_owned);

        const paths_owned = try paths_list.toOwnedSlice();
        errdefer {
            for (paths_owned) |p| self.allocator.free(p);
            self.allocator.free(paths_owned);
        }
        const deps_owned = try deps_list.toOwnedSlice();
        errdefer {
            for (deps_owned) |d| self.allocator.free(d);
            self.allocator.free(deps_owned);
        }
        const dep_hashes_owned = try dep_hashes.toOwnedSlice();
        errdefer self.allocator.free(dep_hashes_owned);
        const tags_owned = try tags_list.toOwnedSlice();
        errdefer {
            for (tags_owned) |t| self.allocator.free(t);
            self.allocator.free(tags_owned);
        }

        const team_h: u64 = if (team_dup.len > 0) blk_th: {
            const h = hashLowerFnv(team_dup);
            break :blk_th if (h == 0) 1 else h;
        } else 0;
        const cluster_hash = computeClusterAffinityHash(team_h, &ef.emb, &.{}, &.{});

        var embed_agent_id: []u8 = &.{};
        var embed_text: []u8 = &.{};
        errdefer {
            if (embed_agent_id.len > 0) self.allocator.free(embed_agent_id);
            if (embed_text.len > 0) self.allocator.free(embed_text);
        }
        if (self.embed_enabled) {
            embed_text = self.buildAgentEmbedText(team_dup, role_dup, task_dup, tags_owned, paths_owned) catch &.{};
            if (embed_text.len > 0) {
                embed_agent_id = self.allocator.dupe(u8, clean_id) catch blk_eid: {
                    self.allocator.free(embed_text);
                    embed_text = &.{};
                    break :blk_eid &.{};
                };
            }
        }

        var was_updated = false;
        var total_agents_out: usize = 0;
        {
            // Strict lock order: `posts_mu` -> `agents_mu`
            self.posts_mu.lock();
            defer self.posts_mu.unlock();
            self.agents_mu.lock();
            defer self.agents_mu.unlock();

            if (self.agent_index.get(clean_id)) |idx| {
                const ag = self.agents.items[idx];
                ag.freeProfilePayload(self.allocator);
                if (ag.dense_emb) |old_de| {
                    self.allocator.destroy(old_de);
                    ag.dense_emb = null;
                }
                ag.team = team_dup;
                ag.team_hash = team_h;
                ag.role_desc = role_dup;
                ag.active_task = task_dup;
                ag.owned_paths = paths_owned;
                ag.depends_on = deps_owned;
                ag.depends_on_hashes = dep_hashes_owned;
                ag.tags = tags_owned;
                ag.terms = terms_owned;
                ag.emb = ef.emb;
                ag.last_cluster_hash = cluster_hash;
                was_updated = true;
                total_agents_out = self.agents.items.len;
            } else {
                const id_dup = try self.allocator.dupe(u8, clean_id);
                errdefer self.allocator.free(id_dup);

                const ag = try self.allocator.create(AgentEntry);
                errdefer self.allocator.destroy(ag);

                ag.* = .{
                    .agent_id = id_dup,
                    .agent_id_hash = hashLowerFnv(id_dup),
                    .team = team_dup,
                    .team_hash = team_h,
                    .role_desc = role_dup,
                    .active_task = task_dup,
                    .owned_paths = paths_owned,
                    .depends_on = deps_owned,
                    .depends_on_hashes = dep_hashes_owned,
                    .tags = tags_owned,
                    .terms = terms_owned,
                    .emb = ef.emb,
                    .weights = DEFAULT_WEIGHTS,
                    .bias = DEFAULT_BIAS,
                    .pref_emb = [_]f32{0.0} ** EMB_DIM,
                    .cursor_post_id = 0,
                    .last_cluster_hash = cluster_hash,
                    .inbox = try std.ArrayList(ScoredInboxItem).initCapacity(self.allocator, @min(@as(usize, 64), self.config.max_inbox_per_agent)),
                    .feedback_count = 0,
                };

                const new_idx = self.agents.items.len;
                try self.agents.append(ag);
                errdefer _ = self.agents.pop();
                try self.agent_index.put(ag.agent_id, new_idx);
                self.agent_count.store(self.agents.items.len, .release);

                // Backfill up to the latest 64 already-indexed posts for late-joining agents
                if (self.next_post_id > 1) {
                    const latest_id = self.next_post_id - 1;
                    const start_id: u64 = if (latest_id > 64) latest_id - 63 else 1;
                    const now_ms = std.time.milliTimestamp();
                    var pid: u64 = start_id;
                    while (pid <= latest_id) : (pid += 1) {
                        if (self.getPostLocked(pid)) |post| {
                            if (post.indexed) {
                                const sv = ScoreView.fromPost(post);
                                self.scoreViewIntoInboxLocked(ag, &sv, now_ms);
                            }
                        }
                    }
                }
                total_agents_out = self.agents.items.len;
            }
        }

        // Enqueue async embedding AFTER releasing `posts_mu` & `agents_mu` (zero stall, deadlock-free!)
        if (self.embed_enabled and embed_text.len > 0 and embed_agent_id.len > 0) {
            self.enqueueEmbedJob(.{
                .kind = .agent,
                .agent_id = embed_agent_id,
                .text = embed_text,
            });
            embed_agent_id = &.{};
            embed_text = &.{};
        }

        return .{ .updated = was_updated, .cluster_hash = cluster_hash, .total_agents = total_agents_out };
    }

    /// O(1) non-blocking post append (`< 5 us` HTTP return in async mode!).
    /// Never contends with the background Grace-CPU scorer thread holding `agents_mu`.
    pub fn postMessage(self: *AgentFeedBoard, input: PostInput) !PostReceipt {
        const t0 = std.time.nanoTimestamp();
        const author_trim = std.mem.trim(u8, input.author_id, " \t\r\n@");
        if (author_trim.len == 0 or input.text.len == 0) return error.InvalidPost;

        const ts_ms = input.timestamp_ms orelse std.time.milliTimestamp();
        const est_toks = estimateTokens(input.text);

        const author_dup = try self.allocator.dupe(u8, author_trim);
        errdefer self.allocator.free(author_dup);
        const team_trim = std.mem.trim(u8, input.team, " \t\r\n");
        const team_dup: []u8 = if (team_trim.len > 0) try self.allocator.dupe(u8, team_trim) else &.{};
        errdefer if (team_dup.len > 0) self.allocator.free(team_dup);
        const topic_trim = std.mem.trim(u8, input.topic, " \t\r\n");
        const topic_dup: []u8 = if (topic_trim.len > 0) try self.allocator.dupe(u8, topic_trim) else &.{};
        errdefer if (topic_dup.len > 0) self.allocator.free(topic_dup);
        const text_dup = try self.allocator.dupe(u8, input.text);
        errdefer self.allocator.free(text_dup);

        var paths_owned: [][]u8 = &.{};
        errdefer {
            for (paths_owned) |p| self.allocator.free(p);
            if (paths_owned.len > 0) self.allocator.free(paths_owned);
        }
        if (input.paths.len > 0) {
            var paths_list = try std.ArrayList([]u8).initCapacity(self.allocator, input.paths.len);
            errdefer {
                for (paths_list.items) |p| self.allocator.free(p);
                paths_list.deinit();
            }
            for (input.paths) |rp| {
                var pbuf: [256]u8 = undefined;
                const norm = normalizePathBuf(rp, &pbuf);
                if (norm.len > 0) try paths_list.append(try self.allocator.dupe(u8, norm));
            }
            paths_owned = try paths_list.toOwnedSlice();
        }

        var tags_owned: [][]u8 = &.{};
        var tag_hashes_owned: []u64 = &.{};
        errdefer {
            for (tags_owned) |t| self.allocator.free(t);
            if (tags_owned.len > 0) self.allocator.free(tags_owned);
            if (tag_hashes_owned.len > 0) self.allocator.free(tag_hashes_owned);
        }
        if (input.tags.len > 0) {
            var tags_list = try std.ArrayList([]u8).initCapacity(self.allocator, input.tags.len);
            errdefer {
                for (tags_list.items) |t| self.allocator.free(t);
                tags_list.deinit();
            }
            var tag_hashes = try std.ArrayList(u64).initCapacity(self.allocator, input.tags.len);
            errdefer tag_hashes.deinit();
            for (input.tags) |rt| {
                const tr = std.mem.trim(u8, rt, " \t\r\n#");
                if (tr.len > 0) {
                    try tags_list.append(try self.allocator.dupe(u8, tr));
                    try tag_hashes.append(hashLowerFnv(tr));
                }
            }
            tags_owned = try tags_list.toOwnedSlice();
            tag_hashes_owned = try tag_hashes.toOwnedSlice();
        }

        var mention_hashes_owned: []u64 = &.{};
        errdefer if (mention_hashes_owned.len > 0) self.allocator.free(mention_hashes_owned);
        if (input.target_agents.len > 0) {
            var mention_hashes = try std.ArrayList(u64).initCapacity(self.allocator, input.target_agents.len);
            errdefer mention_hashes.deinit();
            for (input.target_agents) |ta| {
                const tr = std.mem.trim(u8, ta, " \t\r\n@");
                if (tr.len > 0) try mention_hashes.append(hashLowerFnv(tr));
            }
            mention_hashes_owned = try mention_hashes.toOwnedSlice();
        }

        var embed_post_text: []u8 = &.{};
        errdefer if (embed_post_text.len > 0) self.allocator.free(embed_post_text);
        if (self.embed_enabled) {
            embed_post_text = self.buildPostEmbedText(topic_dup, text_dup, tags_owned) catch &.{};
        }

        var post_id: u64 = 0;
        var cur_epoch: u64 = 0;
        var sync_sv: ?ScoreView = null;
        {
            self.posts_mu.lock();
            defer self.posts_mu.unlock();

            post_id = self.next_post_id;
            self.next_post_id += 1;
            self.total_posts += 1;
            self.epoch += 1;
            cur_epoch = self.epoch;

            const slot: usize = @intCast((post_id - 1) & self.ring_mask);
            if (self.posts_ring[slot]) |*old| {
                old.deinit(self.allocator);
                self.posts_ring[slot] = null;
            }

            self.posts_ring[slot] = .{
                .id = post_id,
                .epoch = cur_epoch,
                .timestamp_ms = ts_ms,
                .priority = input.priority,
                .author_id = author_dup,
                .author_hash = hashLowerFnv(author_dup),
                .team = team_dup,
                .team_hash = if (team_dup.len > 0) blk_pth: {
                    const h = hashLowerFnv(team_dup);
                    break :blk_pth if (h == 0) 1 else h;
                } else 0,
                .topic = topic_dup,
                .topic_hash = if (topic_dup.len > 0) hashLowerFnv(topic_dup) else 0,
                .text = text_dup,
                .paths = paths_owned,
                .tags = tags_owned,
                .tag_hashes = tag_hashes_owned,
                .mention_hashes = mention_hashes_owned,
                .terms = &.{},
                .total_word_tokens = 0,
                .emb = [_]f32{0.0} ** EMB_DIM,
                .novelty = 1.0,
                .est_tokens = est_toks,
                .indexed = false,
            };

            self.updateGlobalDigestStateLocked(&self.posts_ring[slot].?);

            if (!self.config.async_scoring) {
                sync_sv = self.indexPostUnderPostsLock(post_id);
            }
        }

        if (sync_sv) |*sv| {
            self.scoreViewAcrossAgents(sv);
        } else if (self.config.async_scoring) {
            self.enqueueScoreJob(post_id);
        }

        if (self.embed_enabled and embed_post_text.len > 0) {
            self.enqueueEmbedJob(.{
                .kind = .post,
                .post_id = post_id,
                .text = embed_post_text,
            });
            embed_post_text = &.{};
        }

        const dt_us = @as(f64, @floatFromInt(std.time.nanoTimestamp() - t0)) / 1000.0;
        return .{
            .post_id = post_id,
            .epoch = cur_epoch,
            .est_tokens = est_toks,
            .priority = input.priority,
            .queued_async = self.config.async_scoring,
            .post_us = dt_us,
        };
    }

    fn enqueueScoreJob(self: *AgentFeedBoard, post_id: u64) void {
        self.queue_mu.lock();
        defer self.queue_mu.unlock();
        if (self.stop) return;
        if (self.q_count >= SCORE_QUEUE_CAP) {
            self.q_head = (self.q_head + 1) % SCORE_QUEUE_CAP;
            self.q_count -= 1;
        }
        const tail = (self.q_head + self.q_count) % SCORE_QUEUE_CAP;
        self.score_queue[tail] = post_id;
        self.q_count += 1;
        self.score_cond.signal();
    }

    fn scorerWorkerLoop(self: *AgentFeedBoard) void {
        while (true) {
            var post_id: u64 = 0;
            {
                self.queue_mu.lock();
                while (self.q_count == 0 and !self.stop) {
                    self.score_cond.wait(&self.queue_mu);
                }
                if (self.q_count == 0 and self.stop) {
                    self.queue_mu.unlock();
                    break;
                }
                post_id = self.score_queue[self.q_head];
                self.q_head = (self.q_head + 1) % SCORE_QUEUE_CAP;
                self.q_count -= 1;
                self.in_flight = true;
                self.queue_mu.unlock();
            }

            // Phase 1: Briefly index post under `posts_mu` (~5-10 us) and copy a stack `ScoreView`
            const sv_opt: ?ScoreView = blk_idx: {
                self.posts_mu.lock();
                defer self.posts_mu.unlock();
                break :blk_idx self.indexPostUnderPostsLock(post_id);
            };

            // Phase 2: Score across ALL N agents under `agents_mu` ONLY (`posts_mu` is FREE!)
            if (sv_opt) |*sv| {
                self.scoreViewAcrossAgents(sv);
            }

            {
                self.queue_mu.lock();
                self.in_flight = false;
                if (self.q_count == 0) {
                    self.done_cond.broadcast();
                }
                self.queue_mu.unlock();
            }
        }
    }

    fn buildAgentEmbedText(
        self: *AgentFeedBoard,
        team: []const u8,
        role_desc: []const u8,
        active_task: []const u8,
        tags: []const []u8,
        owned_paths: []const []u8,
    ) ![]u8 {
        var buf = std.ArrayList(u8).init(self.allocator);
        errdefer buf.deinit();
        const appendField = struct {
            fn call(b: *std.ArrayList(u8), s: []const u8) !void {
                const tr = std.mem.trim(u8, s, " \t\r\n");
                if (tr.len == 0 or b.items.len >= 1024) return;
                if (b.items.len > 0) try b.append(' ');
                const rem = 1024 - b.items.len;
                try b.appendSlice(truncateUtf8Safe(tr, rem));
            }
        }.call;
        try appendField(&buf, role_desc);
        try appendField(&buf, active_task);
        try appendField(&buf, team);
        for (tags) |tg| try appendField(&buf, tg);
        for (owned_paths) |op| try appendField(&buf, op);
        return buf.toOwnedSlice();
    }

    fn buildPostEmbedText(
        self: *AgentFeedBoard,
        topic: []const u8,
        text: []const u8,
        tags: []const []u8,
    ) ![]u8 {
        var buf = std.ArrayList(u8).init(self.allocator);
        errdefer buf.deinit();
        const appendField = struct {
            fn call(b: *std.ArrayList(u8), s: []const u8) !void {
                const tr = std.mem.trim(u8, s, " \t\r\n");
                if (tr.len == 0 or b.items.len >= 1024) return;
                if (b.items.len > 0) try b.append(' ');
                const rem = 1024 - b.items.len;
                try b.appendSlice(truncateUtf8Safe(tr, rem));
            }
        }.call;
        try appendField(&buf, topic);
        try appendField(&buf, text);
        for (tags) |tg| try appendField(&buf, tg);
        return buf.toOwnedSlice();
    }

    fn enqueueEmbedJob(self: *AgentFeedBoard, job_in: EmbedJob) void {
        var job = job_in;
        self.embed_mu.lock();
        if (self.embed_stop or !self.embed_enabled) {
            self.embed_mu.unlock();
            job.deinit(self.allocator);
            return;
        }
        if (self.embed_q_count >= EMBED_QUEUE_CAP) {
            // Drop oldest job cleanly if bounded queue overflows (never blocks HTTP/GPU path!)
            self.embed_queue[self.embed_q_head].deinit(self.allocator);
            self.embed_q_head = (self.embed_q_head + 1) % EMBED_QUEUE_CAP;
            self.embed_q_count -= 1;
        }
        const tail = (self.embed_q_head + self.embed_q_count) % EMBED_QUEUE_CAP;
        self.embed_queue[tail] = job;
        self.embed_q_count += 1;
        self.embed_cond.signal();
        self.embed_mu.unlock();
    }

    fn embedWorkerLoop(self: *AgentFeedBoard) void {
        while (true) {
            var job: EmbedJob = .{};
            {
                self.embed_mu.lock();
                while (self.embed_q_count == 0 and !self.embed_stop) {
                    self.embed_cond.wait(&self.embed_mu);
                }
                if (self.embed_q_count == 0 and self.embed_stop) {
                    self.embed_mu.unlock();
                    break;
                }
                job = self.embed_queue[self.embed_q_head];
                self.embed_queue[self.embed_q_head] = .{};
                self.embed_q_head = (self.embed_q_head + 1) % EMBED_QUEUE_CAP;
                self.embed_q_count -= 1;
                self.embed_in_flight = true;
                self.embed_mu.unlock();
            }
            defer job.deinit(self.allocator);

            // Call external embedding sidecar with ZERO board locks held!
            var dense: DenseEmb = .{};
            const ok = blk_http: {
                fetchEmbeddingHttp(
                    self.allocator,
                    self.embed_url,
                    self.embed_model,
                    self.embed_api_key,
                    job.text,
                    self.embed_timeout_ms,
                    &dense,
                ) catch break :blk_http false;
                break :blk_http dense.isValid();
            };

            if (!ok) {
                _ = self.embed_errors.fetchAdd(1, .monotonic);
            } else {
                _ = self.embed_ok.fetchAdd(1, .monotonic);
                self.embed_dim.store(@intCast(dense.dim), .release);

                switch (job.kind) {
                    .post => {
                        var sv_opt: ?ScoreView = null;
                        {
                            self.posts_mu.lock();
                            defer self.posts_mu.unlock();
                            if (self.getPostLocked(job.post_id)) |post| {
                                if (post.dense_emb == null) {
                                    if (self.allocator.create(DenseEmb)) |ptr| {
                                        ptr.* = dense;
                                        post.dense_emb = ptr;
                                    } else |_| {}
                                } else {
                                    post.dense_emb.?.* = dense;
                                }
                                if (post.indexed) {
                                    sv_opt = ScoreView.fromPost(post);
                                }
                            }
                        }
                        if (sv_opt) |*sv| {
                            self.agents_mu.lock();
                            for (self.agents.items) |ag| {
                                if (ag.dense_emb != null and sv.id > ag.cursor_post_id) {
                                    self.scoreViewIntoInboxLocked(ag, sv, sv.timestamp_ms);
                                }
                            }
                            self.agents_mu.unlock();
                        }
                    },
                    .agent => {
                        // Strict lock order: `posts_mu` -> `agents_mu`
                        self.posts_mu.lock();
                        defer self.posts_mu.unlock();
                        self.agents_mu.lock();
                        defer self.agents_mu.unlock();

                        if (self.agent_index.get(job.agent_id)) |aidx| {
                            const ag = self.agents.items[aidx];
                            if (ag.dense_emb == null) {
                                if (self.allocator.create(DenseEmb)) |ptr| {
                                    ptr.* = dense;
                                    ag.dense_emb = ptr;
                                } else |_| {}
                            } else {
                                ag.dense_emb.?.* = dense;
                            }
                            if (ag.dense_emb != null and self.next_post_id > 1) {
                                const latest_id = self.next_post_id - 1;
                                const start_id: u64 = @max(
                                    ag.cursor_post_id + 1,
                                    if (latest_id > 64) latest_id - 63 else 1,
                                );
                                const now_ms = std.time.milliTimestamp();
                                var pid: u64 = start_id;
                                while (pid <= latest_id) : (pid += 1) {
                                    if (self.getPostLocked(pid)) |post| {
                                        if (post.indexed and post.dense_emb != null) {
                                            const sv = ScoreView.fromPost(post);
                                            self.scoreViewIntoInboxLocked(ag, &sv, now_ms);
                                        }
                                    }
                                }
                            }
                        }
                    },
                }
            }

            {
                self.embed_mu.lock();
                self.embed_in_flight = false;
                if (self.embed_q_count == 0) {
                    self.embed_done_cond.broadcast();
                }
                self.embed_mu.unlock();
            }
        }
    }

    fn writeCompactSnippet(dst: []u8, author: []const u8, topic: []const u8, text: []const u8) usize {
        var pos: usize = 0;
        const appendSlice = struct {
            fn call(d: []u8, p: *usize, src: []const u8, max_n: usize) void {
                const take = @min(src.len, max_n);
                for (src[0..take]) |c| {
                    if (p.* >= d.len) break;
                    d[p.*] = if (c == '\n' or c == '\r' or c == '\t' or c == '"') ' ' else c;
                    p.* += 1;
                }
            }
        }.call;

        appendSlice(dst, &pos, author, 14);
        if (pos < dst.len) {
            dst[pos] = ':';
            pos += 1;
        }
        const label = if (topic.len > 0) topic else text;
        appendSlice(dst, &pos, label, if (dst.len > pos) dst.len - pos else 0);
        return pos;
    }

    fn updateGlobalDigestStateLocked(self: *AgentFeedBoard, post: *const StoredPost) void {
        switch (post.priority) {
            .build_red => {
                self.build_red = true;
                self.build_status_len = writeCompactSnippet(&self.build_status_note, post.author_id, post.topic, post.text);
            },
            .blocker, .breaking_contract => {
                self.active_blockers += 1;
                self.latest_blocker_len = writeCompactSnippet(&self.latest_blocker_note, post.author_id, post.topic, post.text);
            },
            .milestone => {
                self.latest_milestone_len = writeCompactSnippet(&self.latest_milestone_note, post.author_id, post.topic, post.text);
                if (self.build_red and
                    (std.ascii.indexOfIgnoreCase(post.text, "build green") != null or
                        std.ascii.indexOfIgnoreCase(post.text, "ci green") != null or
                        std.ascii.indexOfIgnoreCase(post.text, "build fixed") != null))
                {
                    self.build_red = false;
                    self.build_status_len = 0;
                }
            },
            .normal => {},
        }
    }

    fn buildGlobalDigestLocked(self: *const AgentFeedBoard, buf: *[MAX_DIGEST_BYTES]u8) []const u8 {
        var fbs = std.io.fixedBufferStream(buf);
        const w = fbs.writer();
        const n_agents = self.agent_count.load(.acquire);
        w.print("agents={d} posts={d} build=", .{ n_agents, self.total_posts }) catch {};
        if (self.build_red) {
            w.writeAll("RED(") catch {};
            w.writeAll(self.build_status_note[0..@min(self.build_status_len, 36)]) catch {};
            w.writeByte(')') catch {};
        } else {
            w.writeAll("GREEN") catch {};
        }
        if (self.active_blockers > 0) {
            w.print(" blockers={d}(", .{self.active_blockers}) catch {};
            w.writeAll(self.latest_blocker_note[0..@min(self.latest_blocker_len, 42)]) catch {};
            w.writeByte(')') catch {};
        } else {
            w.writeAll(" blockers=0") catch {};
        }
        if (self.latest_milestone_len > 0) {
            w.writeAll(" ms=") catch {};
            w.writeAll(self.latest_milestone_note[0..@min(self.latest_milestone_len, 36)]) catch {};
        }
        return fbs.getWritten();
    }

    fn indexPostUnderPostsLock(self: *AgentFeedBoard, post_id: u64) ?ScoreView {
        const post = self.getPostLocked(post_id) orelse return null;

        if (!post.indexed) {
            var extra_mentions = std.ArrayList(u64).init(self.allocator);
            defer extra_mentions.deinit();
            extra_mentions.appendSlice(post.mention_hashes) catch {};

            var extra_paths = std.ArrayList([]u8).init(self.allocator);
            defer {
                for (extra_paths.items) |p| self.allocator.free(p);
                extra_paths.deinit();
            }
            extractMentionsAndPathsFromText(self.allocator, post.text, &extra_mentions, &extra_paths) catch {};

            if (extra_mentions.items.len > post.mention_hashes.len) {
                if (extra_mentions.toOwnedSlice()) |nm| {
                    if (post.mention_hashes.len > 0) self.allocator.free(post.mention_hashes);
                    post.mention_hashes = nm;
                } else |_| {}
            }
            if (extra_paths.items.len > 0) {
                const new_len = post.paths.len + extra_paths.items.len;
                if (self.allocator.alloc([]u8, new_len)) |combined| {
                    @memcpy(combined[0..post.paths.len], post.paths);
                    for (extra_paths.items, 0..) |ep, ei| {
                        combined[post.paths.len + ei] = ep;
                    }
                    extra_paths.clearRetainingCapacity();
                    if (post.paths.len > 0) self.allocator.free(post.paths);
                    post.paths = combined;
                } else |_| {}
            }

            var ef = ExtractedFeatures{};
            ef.ingestText(post.text, 1.0);
            ef.ingestText(post.topic, 1.6);
            ef.ingestText(post.team, 1.2);
            for (post.tags) |tg| ef.ingestText(tg, 1.8);
            for (post.paths) |pp| ef.ingestText(pp, 1.4);
            ef.finalize();

            post.emb = ef.emb;
            post.total_word_tokens = @max(@as(u32, 1), ef.total_word_tokens);

            // Update corpus doc_freq & precompute BM25 (idf * tf_norm) into `terms` ONCE!
            // This eliminates ALL HashMap lookups from the 100..1,000-agent scoring hot loop!
            self.total_docs_indexed += 1;
            const n_docs_f: f32 = @floatFromInt(self.total_docs_indexed + 2);
            const dl_ratio: f32 = @as(f32, @floatFromInt(post.total_word_tokens)) / 24.0;
            const bm25_denom_base: f32 = 1.2 * (0.25 + 0.75 * std.math.clamp(dl_ratio, 0.3, 3.0));

            for (ef.terms_buf[0..ef.terms_len]) |*tw| {
                var df: u32 = 1;
                if (self.doc_freq.getOrPut(tw.hash)) |gop| {
                    if (gop.found_existing) {
                        gop.value_ptr.* +|= 1;
                        df = gop.value_ptr.*;
                    } else {
                        gop.value_ptr.* = 1;
                        df = 1;
                    }
                } else |_| {}
                const idf = @log(1.0 + n_docs_f / @as(f32, @floatFromInt(df + 1)));
                const tf = tw.weight;
                tw.weight = idf * (tf * 2.2) / (tf + bm25_denom_base);
            }

            if (self.allocator.dupe(TermWeight, ef.terms_buf[0..ef.terms_len])) |owned_terms| {
                if (post.terms.len > 0) self.allocator.free(post.terms);
                post.terms = owned_terms;
            } else |_| {}

            // Compute novelty vs last 16 posts (suppresses repetitive status chatter!)
            var max_recent_cos: f32 = 0.0;
            const lookback: u64 = @min(post_id - 1, 16);
            var back: u64 = 1;
            while (back <= lookback) : (back += 1) {
                if (self.getPostLocked(post_id - back)) |prev| {
                    if (prev.indexed) {
                        const c = dot128(&post.emb, &prev.emb);
                        if (c > max_recent_cos) max_recent_cos = c;
                    }
                }
            }
            post.novelty = std.math.clamp(1.0 - max_recent_cos, 0.05, 1.0);
            post.indexed = true;
        }

        return ScoreView.fromPost(post);
    }

    fn scoreViewAcrossAgents(self: *AgentFeedBoard, sv: *const ScoreView) void {
        const t0 = std.time.nanoTimestamp();
        const now_ms = sv.timestamp_ms;

        self.agents_mu.lock();
        const n_agents = self.agents.items.len;
        for (self.agents.items) |ag| {
            self.scoreViewIntoInboxLocked(ag, sv, now_ms);
        }
        self.agents_mu.unlock();

        const dt_ns: u64 = @intCast(@max(@as(i128, 0), std.time.nanoTimestamp() - t0));
        _ = self.async_scored_pairs.fetchAdd(n_agents, .monotonic);
        _ = self.score_batches.fetchAdd(1, .monotonic);
        _ = self.total_score_batch_ns.fetchAdd(dt_ns, .monotonic);
    }

    fn computeFeaturesFromView(
        self: *const AgentFeedBoard,
        ag: *const AgentEntry,
        sv: *const ScoreView,
        now_ms: i64,
    ) struct { features: [NUM_FEATURES]f32, hard_priority: bool, is_self: bool } {
        const is_self = (sv.author_hash == ag.agent_id_hash);

        // Feature 0: f_mention (direct @agent_id or @team match)
        var f_mention: f32 = 0.0;
        var direct_mention = false;
        for (sv.mentions_buf[0..sv.mentions_len]) |mh| {
            if (mh == ag.agent_id_hash) {
                f_mention = 1.0;
                direct_mention = true;
                break;
            }
            if (ag.team_hash != 0 and mh == ag.team_hash and f_mention < 0.75) {
                f_mention = 0.75;
            }
        }

        // Feature 1: f_dep (task-DAG upstream/downstream dependency match)
        var f_dep: f32 = 0.0;
        const post_tags = sv.tags_buf[0..sv.tags_len];
        for (ag.depends_on_hashes) |dh| {
            if (dh == sv.author_hash or (sv.topic_hash != 0 and dh == sv.topic_hash)) {
                f_dep = 1.0;
                break;
            }
            if (sv.team_hash != 0 and dh == sv.team_hash and f_dep < 0.85) {
                f_dep = 0.85;
            }
            for (post_tags) |th| {
                if (dh == th and f_dep < 0.85) {
                    f_dep = 0.85;
                    break;
                }
            }
        }

        // Feature 2: f_path (shared file/module ownership prefix overlap)
        var f_path: f32 = 0.0;
        if (ag.owned_paths.len > 0 and sv.paths_len > 0) {
            for (ag.owned_paths) |op| {
                for (0..sv.paths_len) |pi| {
                    const pp = sv.paths_storage[pi][0..sv.paths_lens[pi]];
                    const ov = pathOverlapScore(op, pp);
                    if (ov > f_path) f_path = ov;
                    if (f_path >= 1.0) break;
                }
                if (f_path >= 1.0) break;
            }
        }

        // Feature 3: f_lex (ZERO-hashmap sorted-merge BM25/TF-IDF overlap!)
        var raw_bm25: f32 = 0.0;
        const p_terms = sv.terms_buf[0..sv.terms_len];
        var ia: usize = 0;
        var ip: usize = 0;
        while (ia < ag.terms.len and ip < p_terms.len) {
            const ha = ag.terms[ia].hash;
            const hp = p_terms[ip].hash;
            if (ha == hp) {
                raw_bm25 += p_terms[ip].weight * @min(ag.terms[ia].weight, 2.5);
                ia += 1;
                ip += 1;
            } else if (ha < hp) {
                ia += 1;
            } else {
                ip += 1;
            }
        }
        const f_lex: f32 = if (raw_bm25 > 0.0) raw_bm25 / (raw_bm25 + 4.0) else 0.0;

        // Feature 4: f_hash_cos (128-dim SIMD cosine, denoised for d=128 random-collision floor 0.12)
        const raw_cos = dot128(&ag.emb, &sv.emb);
        const f_hash_cos: f32 = if (raw_cos <= 0.12)
            0.0
        else
            std.math.clamp((raw_cos - 0.12) / 0.88, 0.0, 1.0);

        // Feature 5: f_salience (global priority x novelty chatter suppression)
        const base_sal = sv.priority.baseSalience();
        const f_salience: f32 = switch (sv.priority) {
            .normal => if (sv.novelty < 0.25)
                base_sal * sv.novelty * 0.4
            else
                base_sal * (0.4 + 0.6 * sv.novelty),
            .milestone => base_sal * (0.5 + 0.5 * sv.novelty),
            .blocker, .breaking_contract, .build_red => base_sal * (0.85 + 0.15 * sv.novelty),
        };

        // Feature 6: f_recency (`1 / (1 + age_s / half_life_s)`)
        const age_ms: i64 = if (now_ms > sv.timestamp_ms) now_ms - sv.timestamp_ms else 0;
        const age_s: f64 = @as(f64, @floatFromInt(age_ms)) / 1000.0;
        const hl = @max(1.0, self.config.recency_half_life_s);
        const f_recency: f32 = @floatCast(1.0 / (1.0 + age_s / hl));

        const hard_prio = direct_mention or sv.priority.isUrgentAlert();

        return .{
            .features = .{ f_mention, f_dep, f_path, f_lex, f_hash_cos, f_salience, f_recency },
            .hard_priority = hard_prio,
            .is_self = is_self,
        };
    }

    inline fn evaluateLogistic(ag: *const AgentEntry, features: *const [NUM_FEATURES]f32, post_emb: *const Emb128) f32 {
        var z: f32 = ag.bias;
        inline for (0..NUM_FEATURES) |k| {
            z += ag.weights[k] * features[k];
        }
        if (ag.feedback_count > 0) {
            const pref_delta = std.math.clamp(dot128(&ag.pref_emb, post_emb), -3.5, 3.5);
            z += pref_delta;
        }
        return sigmoid(z);
    }

    /// Wave 12 (#6c): Evaluate base logistic score plus optional additive dense cosine boost
    /// (`embed_weight * max(0.0, cos_sim)`). Strictly returns `base_score` with `0.0` boost
    /// whenever embeddings are disabled or not yet ready on either side.
    inline fn evaluateScoreWithEmbed(
        self: *const AgentFeedBoard,
        ag: *const AgentEntry,
        features: *const [NUM_FEATURES]f32,
        post_emb: *const Emb128,
        post_dense_dim: u16,
        post_dense_vals: *const [MAX_DENSE_EMB_DIM]f32,
    ) struct { score: f32, embed_boost: f32 } {
        const base = evaluateLogistic(ag, features, post_emb);
        if (self.embed_weight > 0.0 and post_dense_dim > 0) {
            if (ag.dense_emb) |ag_de| {
                if (ag_de.dim == post_dense_dim) {
                    const cos = ag_de.cosineSlice(post_dense_vals[0..post_dense_dim]);
                    if (cos > 0.0) {
                        const boost = self.embed_weight * cos;
                        return .{
                            .score = std.math.clamp(base + boost, 0.0, 1.0),
                            .embed_boost = boost,
                        };
                    }
                }
            }
        }
        return .{ .score = base, .embed_boost = 0.0 };
    }

    fn scoreViewIntoInboxLocked(self: *AgentFeedBoard, ag: *AgentEntry, sv: *const ScoreView, now_ms: i64) void {
        const cf = self.computeFeaturesFromView(ag, sv, now_ms);
        if (self.config.skip_self_posts and cf.is_self and cf.features[0] < 0.99) return;

        const scored = self.evaluateScoreWithEmbed(ag, &cf.features, &sv.emb, sv.dense_dim, &sv.dense_vals);
        const score = scored.score;
        if (!cf.hard_priority and score < self.config.inbox_store_floor) return;

        // O(1) fast path: monotonic post_id skips duplicate scan on fresh posts
        const need_dup_scan = ag.inbox.items.len > 0 and ag.inbox.items[ag.inbox.items.len - 1].post_id >= sv.id;
        if (need_dup_scan) {
            for (ag.inbox.items) |*ex| {
                if (ex.post_id == sv.id) {
                    ex.score = score;
                    ex.features = cf.features;
                    ex.hard_priority = cf.hard_priority;
                    return;
                }
            }
        }

        if (ag.inbox.items.len >= self.config.max_inbox_per_agent) {
            var worst_idx: usize = 0;
            var worst_val: f32 = 1e9;
            for (ag.inbox.items, 0..) |it, i| {
                const eff = it.score + (if (it.hard_priority) @as(f32, 2.0) else 0.0);
                if (eff < worst_val) {
                    worst_val = eff;
                    worst_idx = i;
                }
            }
            const new_eff = score + (if (cf.hard_priority) @as(f32, 2.0) else 0.0);
            if (new_eff <= worst_val) return;
            _ = ag.inbox.swapRemove(worst_idx);
        }

        ag.inbox.append(.{
            .post_id = sv.id,
            .score = score,
            .features = cf.features,
            .hard_priority = cf.hard_priority,
        }) catch {};
    }

    fn formatReason(allocator: std.mem.Allocator, f: *const [NUM_FEATURES]f32, prio: Priority, embed_boost: f32) ![]u8 {
        var buf = std.ArrayList(u8).init(allocator);
        errdefer buf.deinit();
        const add = struct {
            fn call(b: *std.ArrayList(u8), s: []const u8) !void {
                if (b.items.len > 0) try b.append('+');
                try b.appendSlice(s);
            }
        }.call;

        if (f[0] >= 0.5) try add(&buf, "mention");
        if (f[1] >= 0.5) try add(&buf, "dep");
        if (f[2] >= 0.4) try add(&buf, "path");
        if (f[3] >= 0.25) try add(&buf, "lex");
        if (f[4] >= 0.25) try add(&buf, "sem");
        if (embed_boost >= 0.15) try add(&buf, "embed");
        if (prio != .normal or f[5] >= 0.5) try add(&buf, "salience");
        if (buf.items.len == 0) try buf.appendSlice("recency");
        return buf.toOwnedSlice();
    }

    /// Personalized MMR + bounded token-budget pull with Pinned Global Digest & 3-Zone formatter.
    pub fn pullFeed(self: *AgentFeedBoard, allocator: std.mem.Allocator, agent_id: []const u8, opts: PullOptions) !PullResult {
        const clean_id = std.mem.trim(u8, agent_id, " \t\r\n");
        const max_tokens = if (opts.max_tokens > 0) opts.max_tokens else self.config.default_max_tokens;
        const top_k = if (opts.top_k > 0) opts.top_k else self.config.default_top_k;
        const min_score = opts.min_score orelse self.config.default_min_score;
        const now_ms = opts.now_ms orelse std.time.milliTimestamp();

        // Strict lock order: `posts_mu` -> `agents_mu`
        self.posts_mu.lock();
        defer self.posts_mu.unlock();
        self.agents_mu.lock();
        defer self.agents_mu.unlock();

        const idx = self.agent_index.get(clean_id) orelse return error.AgentNotFound;
        const ag = self.agents.items[idx];

        var digest_buf: [MAX_DIGEST_BYTES]u8 = undefined;
        const digest_slice = self.buildGlobalDigestLocked(&digest_buf);
        const digest_tokens = @min(MAX_DIGEST_TOKENS, estimateTokens(digest_slice));

        const latest_id: u64 = if (self.next_post_id > 1) self.next_post_id - 1 else 0;
        var broadcast_equiv_tokens: usize = 0;
        if (latest_id > ag.cursor_post_id) {
            const oldest_retained: u64 = if (latest_id >= self.posts_ring.len) latest_id - self.posts_ring.len + 1 else 1;
            var pid: u64 = @max(ag.cursor_post_id + 1, oldest_retained);
            while (pid <= latest_id) : (pid += 1) {
                if (self.getPostLocked(pid)) |p| {
                    broadcast_equiv_tokens += p.est_tokens;
                }
            }
        }

        const Cand = struct {
            post: *const StoredPost,
            score: f32,
            embed_boost: f32,
            rank_score: f32,
            features: [NUM_FEATURES]f32,
            hard_priority: bool,
            selected: bool = false,
        };
        var cands = std.ArrayList(Cand).init(allocator);
        defer cands.deinit();

        for (ag.inbox.items) |it| {
            if (it.post_id <= ag.cursor_post_id) continue;
            const post = self.getPostLocked(it.post_id) orelse continue;
            const sv = ScoreView.fromPost(post);
            const cf = self.computeFeaturesFromView(ag, &sv, now_ms);
            const scored = self.evaluateScoreWithEmbed(ag, &cf.features, &post.emb, sv.dense_dim, &sv.dense_vals);
            const live_score = scored.score;
            const is_direct_mention = cf.features[0] >= 0.99;
            const is_personal_critical = (post.priority == .blocker or post.priority.isUrgentAlert()) and
                (cf.features[1] >= 0.80 or cf.features[2] >= 0.75);

            if (!is_direct_mention and !is_personal_critical and !post.priority.isUrgentAlert() and live_score < min_score) {
                continue;
            }
            const boost: f32 = if (is_direct_mention)
                0.60
            else if (is_personal_critical)
                0.35
            else if (post.priority.isUrgentAlert())
                0.10
            else
                0.0;
            try cands.append(.{
                .post = post,
                .score = live_score,
                .embed_boost = scored.embed_boost,
                .rank_score = live_score + boost,
                .features = cf.features,
                .hard_priority = cf.hard_priority,
            });
        }

        // Greedy Maximal Marginal Relevance (MMR) selection under BOTH `top_k` and `max_tokens`
        const header_overhead_tokens: usize = digest_tokens + 14;
        var remaining_tokens: usize = if (max_tokens > header_overhead_tokens) max_tokens - header_overhead_tokens else 0;

        var selected_indices = std.ArrayList(usize).init(allocator);
        defer selected_indices.deinit();

        const lambda = self.config.mmr_lambda;
        const dup_cutoff = self.config.mmr_dup_cos_cutoff;

        while (selected_indices.items.len < top_k and remaining_tokens >= 14) {
            var best_ci: ?usize = null;
            var best_mmr: f32 = -1e9;

            for (cands.items, 0..) |c, ci| {
                if (c.selected) continue;
                const item_tokens = c.post.est_tokens + 10;
                if (item_tokens > remaining_tokens and !(selected_indices.items.len == 0 and remaining_tokens >= 20)) {
                    continue;
                }

                var max_sim: f32 = 0.0;
                for (selected_indices.items) |si| {
                    const s_post = cands.items[si].post;
                    const sim = std.math.clamp(dot128(&c.post.emb, &s_post.emb), 0.0, 1.0);
                    if (sim > max_sim) max_sim = sim;
                }

                // Hard near-duplicate spam suppression for routine posts
                if (selected_indices.items.len > 0 and max_sim >= dup_cutoff and c.features[0] < 0.99 and c.post.priority == .normal) {
                    continue;
                }

                const mmr_val = if (selected_indices.items.len == 0)
                    c.rank_score
                else
                    lambda * c.rank_score - (1.0 - lambda) * max_sim;

                if (best_ci == null or
                    mmr_val > best_mmr or
                    (mmr_val == best_mmr and c.post.id > cands.items[best_ci.?].post.id))
                {
                    best_ci = ci;
                    best_mmr = mmr_val;
                }
            }

            const chosen = best_ci orelse break;
            cands.items[chosen].selected = true;
            try selected_indices.append(chosen);
            const used_tok = @min(remaining_tokens, cands.items[chosen].post.est_tokens + 10);
            remaining_tokens -|= used_tok;
        }

        var items_out = try allocator.alloc(FeedItem, selected_indices.items.len);
        var built: usize = 0;
        errdefer {
            for (items_out[0..built]) |*fi| fi.deinit(allocator);
            allocator.free(items_out);
        }

        var topic_hashes = std.ArrayList(u64).init(allocator);
        defer topic_hashes.deinit();
        var item_embs = std.ArrayList(*const Emb128).init(allocator);
        defer item_embs.deinit();

        for (selected_indices.items, 0..) |ci, out_i| {
            const c = cands.items[ci];
            items_out[out_i] = .{
                .post_id = c.post.id,
                .author_id = try allocator.dupe(u8, c.post.author_id),
                .topic = try allocator.dupe(u8, c.post.topic),
                .text = try allocator.dupe(u8, c.post.text),
                .priority = c.post.priority,
                .score = c.score,
                .features = c.features,
                .est_tokens = c.post.est_tokens,
                .reason = try formatReason(allocator, &c.features, c.post.priority, c.embed_boost),
            };
            built += 1;
            if (c.post.topic_hash != 0) try topic_hashes.append(c.post.topic_hash);
            try item_embs.append(&c.post.emb);
        }

        const cluster_hash = computeClusterAffinityHash(ag.team_hash, &ag.emb, topic_hashes.items, item_embs.items);
        ag.last_cluster_hash = cluster_hash;

        const zone2_delta = try formatCacheAlignedDelta(allocator, self.epoch, digest_slice, items_out, max_tokens);
        errdefer allocator.free(zone2_delta);

        const actual_est_tokens = @min(max_tokens, estimateTokens(zone2_delta));
        const saved_pct: f64 = if (broadcast_equiv_tokens > actual_est_tokens and broadcast_equiv_tokens > 0)
            100.0 * @as(f64, @floatFromInt(broadcast_equiv_tokens - actual_est_tokens)) / @as(f64, @floatFromInt(broadcast_equiv_tokens))
        else
            0.0;

        if (opts.advance_cursor and latest_id > ag.cursor_post_id) {
            ag.cursor_post_id = latest_id;
            var keep: usize = 0;
            for (ag.inbox.items) |it| {
                if (it.post_id > ag.cursor_post_id) {
                    ag.inbox.items[keep] = it;
                    keep += 1;
                }
            }
            ag.inbox.shrinkRetainingCapacity(keep);
        }

        _ = self.feeds_pulled.fetchAdd(1, .monotonic);
        _ = self.total_feed_tokens.fetchAdd(actual_est_tokens, .monotonic);
        _ = self.total_broadcast_equiv_tokens.fetchAdd(broadcast_equiv_tokens, .monotonic);

        const id_out = try allocator.dupe(u8, ag.agent_id);
        errdefer allocator.free(id_out);
        const dig_out = try allocator.dupe(u8, digest_slice);
        errdefer allocator.free(dig_out);

        return .{
            .allocator = allocator,
            .agent_id = id_out,
            .epoch = self.epoch,
            .digest = dig_out,
            .digest_tokens = digest_tokens,
            .items = items_out,
            .est_tokens = actual_est_tokens,
            .broadcast_equiv_tokens = broadcast_equiv_tokens,
            .tokens_saved_pct = saved_pct,
            .cluster_affinity_hash = cluster_hash,
            .zone2_delta = zone2_delta,
        };
    }

    /// Online SGD update on per-agent logistic weights `w[7] + b` + topic preference `pref_emb`.
    pub fn recordFeedback(self: *AgentFeedBoard, agent_id: []const u8, post_id: u64, kind: FeedbackKind) !FeedbackResult {
        const clean_id = std.mem.trim(u8, agent_id, " \t\r\n");

        self.posts_mu.lock();
        defer self.posts_mu.unlock();
        self.agents_mu.lock();
        defer self.agents_mu.unlock();

        const idx = self.agent_index.get(clean_id) orelse return error.AgentNotFound;
        const ag = self.agents.items[idx];
        const post = self.getPostLocked(post_id) orelse return error.PostNotFound;

        const now_ms = std.time.milliTimestamp();
        const sv = ScoreView.fromPost(post);
        const cf = self.computeFeaturesFromView(ag, &sv, now_ms);
        const prev_score = evaluateLogistic(ag, &cf.features, &post.emb);

        const y = kind.targetLabel();
        const err_grad = prev_score - y;
        const lr = self.config.sgd_lr * kind.lrScale();
        const pref_lr = self.config.sgd_pref_lr * kind.lrScale();
        const l2 = self.config.sgd_l2;

        inline for (0..NUM_FEATURES) |k| {
            const g = err_grad * cf.features[k] + l2 * (ag.weights[k] - DEFAULT_WEIGHTS[k]);
            ag.weights[k] -= lr * g;
            const lo: f32 = if (k == 0) 2.0 else -2.0; // never mute direct @mentions!
            ag.weights[k] = std.math.clamp(ag.weights[k], lo, 8.0);
        }
        ag.bias = std.math.clamp(ag.bias - lr * err_grad, -5.0, 2.0);

        const pref_step = -pref_lr * err_grad;
        var i: usize = 0;
        while (i < EMB_DIM) : (i += 1) {
            ag.pref_emb[i] = std.math.clamp(ag.pref_emb[i] * 0.985 + pref_step * post.emb[i], -2.5, 2.5);
        }

        ag.feedback_count += 1;
        _ = self.feedback_updates.fetchAdd(1, .monotonic);

        for (ag.inbox.items) |*item| {
            if (self.getPostLocked(item.post_id)) |ipost| {
                const isv = ScoreView.fromPost(ipost);
                const icf = self.computeFeaturesFromView(ag, &isv, now_ms);
                item.features = icf.features;
                item.score = self.evaluateScoreWithEmbed(ag, &icf.features, &ipost.emb, isv.dense_dim, &isv.dense_vals).score;
            }
        }

        const new_score = evaluateLogistic(ag, &cf.features, &post.emb);
        return .{
            .prev_score = prev_score,
            .new_score = new_score,
            .weights = ag.weights,
            .bias = ag.bias,
        };
    }

    /// Look up an agent's most recent 64-bit topic-cluster affinity hash (for `batch_affinity.zig`).
    pub fn getAgentClusterHash(self: *AgentFeedBoard, agent_id: []const u8) ?u64 {
        const clean_id = std.mem.trim(u8, agent_id, " \t\r\n");
        self.agents_mu.lock();
        defer self.agents_mu.unlock();
        const idx = self.agent_index.get(clean_id) orelse return null;
        return self.agents.items[idx].last_cluster_hash;
    }

    /// Wave 12 (#6b): Look up a registered agent's 64-bit team hash (`0` if unknown or untagged).
    pub fn getAgentTeamHash(self: *AgentFeedBoard, agent_id: []const u8) u64 {
        const clean_id = std.mem.trim(u8, agent_id, " \t\r\n");
        if (clean_id.len == 0) return 0;
        self.agents_mu.lock();
        defer self.agents_mu.unlock();
        const idx = self.agent_index.get(clean_id) orelse return 0;
        return self.agents.items[idx].team_hash;
    }

    /// Snapshot live telemetry for `GET /v1/board/stats` and `/health`.
    pub fn snapshotStats(self: *AgentFeedBoard) BoardStats {
        const n_agents = self.agent_count.load(.acquire);

        self.posts_mu.lock();
        const n_posts = self.total_posts;
        const cur_epoch = self.epoch;
        const blockers = self.active_blockers;
        const red = self.build_red;
        self.posts_mu.unlock();

        self.queue_mu.lock();
        const pending = self.q_count + @as(usize, if (self.in_flight) 1 else 0);
        self.queue_mu.unlock();

        const pairs = self.async_scored_pairs.load(.monotonic);
        const batches = self.score_batches.load(.monotonic);
        const batch_ns = self.total_score_batch_ns.load(.monotonic);
        const pulls = self.feeds_pulled.load(.monotonic);
        const feed_toks = self.total_feed_tokens.load(.monotonic);
        const bcast_toks = self.total_broadcast_equiv_tokens.load(.monotonic);
        const fb = self.feedback_updates.load(.monotonic);
        const emb_ok = self.embed_ok.load(.monotonic);
        const emb_err = self.embed_errors.load(.monotonic);
        const emb_d = self.embed_dim.load(.acquire);

        const avg_batch_us: f64 = if (batches > 0)
            (@as(f64, @floatFromInt(batch_ns)) / 1000.0) / @as(f64, @floatFromInt(batches))
        else
            0.0;
        const avg_feed_tok: f64 = if (pulls > 0)
            @as(f64, @floatFromInt(feed_toks)) / @as(f64, @floatFromInt(pulls))
        else
            0.0;
        const saved_pct: f64 = if (bcast_toks > feed_toks and bcast_toks > 0)
            100.0 * @as(f64, @floatFromInt(bcast_toks - feed_toks)) / @as(f64, @floatFromInt(bcast_toks))
        else
            0.0;

        return .{
            .agents = n_agents,
            .posts = n_posts,
            .epoch = cur_epoch,
            .async_scoring = self.config.async_scoring,
            .async_scored_pairs = pairs,
            .pending_score_jobs = pending,
            .score_batches = batches,
            .avg_score_batch_us = avg_batch_us,
            .feeds_pulled = pulls,
            .avg_feed_tokens = avg_feed_tok,
            .broadcast_tokens_saved_pct = saved_pct,
            .feedback_updates = fb,
            .active_blockers = blockers,
            .build_red = red,
            .embed_enabled = self.embed_enabled,
            .embed_ok = emb_ok,
            .embed_errors = emb_err,
            .embed_dim = emb_d,
        };
    }

    // -------------------------------------------------------------------------
    // Clean HTTP/JSON Helper Functions (Ready for 1-Line Wiring in `main.zig`)
    // -------------------------------------------------------------------------

    /// Optional `/v1/chat/completions` `"board_agent_id": "..."` auto-injection helper.
    pub fn renderForYouInjection(
        self: *AgentFeedBoard,
        alloc: std.mem.Allocator,
        agent_id: []const u8,
        max_tokens: usize,
    ) ![]u8 {
        var res = try self.pullFeed(alloc, agent_id, .{
            .max_tokens = if (max_tokens > 0) max_tokens else self.config.default_max_tokens,
            .top_k = self.config.default_top_k,
            .advance_cursor = true,
        });
        defer res.deinit();
        return alloc.dupe(u8, res.zone2_delta);
    }

    /// `POST /v1/board/agents`
    pub fn handleRegisterAgentJson(self: *AgentFeedBoard, alloc: std.mem.Allocator, body: []const u8) ![]u8 {
        if (!grammar_pda.validateJsonNestingDepth(body, MAX_BOARD_JSON_DEPTH)) return error.JsonNestingTooDeep;
        var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const obj = parsed.value.object;

        const agent_id = jsonStrOpt(obj, "agent_id") orelse jsonStrOpt(obj, "id") orelse return error.InvalidAgentId;
        const team = jsonStrOpt(obj, "team") orelse "";
        const role_desc = jsonStrOpt(obj, "role_desc") orelse jsonStrOpt(obj, "role") orelse "";
        const active_task = jsonStrOpt(obj, "active_task") orelse jsonStrOpt(obj, "task") orelse "";

        var owned_paths = std.ArrayList([]const u8).init(alloc);
        defer owned_paths.deinit();
        try collectJsonStringArray(obj.get("owned_paths") orelse obj.get("paths"), &owned_paths);

        var depends_on = std.ArrayList([]const u8).init(alloc);
        defer depends_on.deinit();
        try collectJsonStringArray(obj.get("depends_on") orelse obj.get("deps"), &depends_on);

        var tags = std.ArrayList([]const u8).init(alloc);
        defer tags.deinit();
        try collectJsonStringArray(obj.get("tags"), &tags);

        const r = try self.registerAgent(.{
            .agent_id = agent_id,
            .team = team,
            .role_desc = role_desc,
            .active_task = active_task,
            .owned_paths = owned_paths.items,
            .depends_on = depends_on.items,
            .tags = tags.items,
        });

        var out = std.ArrayList(u8).init(alloc);
        errdefer out.deinit();
        const w = out.writer();
        try w.writeAll("{\"ok\":true,\"agent_id\":");
        try std.json.stringify(agent_id, .{}, w);
        try w.print(",\"registered\":true,\"updated\":{s},\"cluster_affinity_hash\":\"0x{x:0>16}\",\"total_agents\":{d}}}", .{
            if (r.updated) "true" else "false",
            r.cluster_hash,
            r.total_agents,
        });
        return out.toOwnedSlice();
    }

    /// `POST /v1/board/post`
    pub fn handlePostMessageJson(self: *AgentFeedBoard, alloc: std.mem.Allocator, body: []const u8) ![]u8 {
        if (!grammar_pda.validateJsonNestingDepth(body, MAX_BOARD_JSON_DEPTH)) return error.JsonNestingTooDeep;
        var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const obj = parsed.value.object;

        const author_id = jsonStrOpt(obj, "author_id") orelse jsonStrOpt(obj, "author") orelse return error.InvalidPost;
        const text = jsonStrOpt(obj, "text") orelse jsonStrOpt(obj, "content") orelse jsonStrOpt(obj, "message") orelse return error.InvalidPost;
        const team = jsonStrOpt(obj, "team") orelse "";
        const topic = jsonStrOpt(obj, "topic") orelse "";
        const prio_s = jsonStrOpt(obj, "priority") orelse "normal";

        var targets = std.ArrayList([]const u8).init(alloc);
        defer targets.deinit();
        try collectJsonStringArray(obj.get("target_agents") orelse obj.get("mentions"), &targets);

        var paths = std.ArrayList([]const u8).init(alloc);
        defer paths.deinit();
        try collectJsonStringArray(obj.get("paths") orelse obj.get("files"), &paths);

        var tags = std.ArrayList([]const u8).init(alloc);
        defer tags.deinit();
        try collectJsonStringArray(obj.get("tags"), &tags);

        const ts_opt: ?i64 = if (obj.get("timestamp_ms")) |tv| (if (tv == .integer) tv.integer else null) else null;

        const rcpt = try self.postMessage(.{
            .author_id = author_id,
            .team = team,
            .topic = topic,
            .text = text,
            .priority = Priority.parse(prio_s),
            .target_agents = targets.items,
            .paths = paths.items,
            .tags = tags.items,
            .timestamp_ms = ts_opt,
        });

        var out = std.ArrayList(u8).init(alloc);
        errdefer out.deinit();
        try out.writer().print(
            "{{\"ok\":true,\"post_id\":{d},\"epoch\":{d},\"est_tokens\":{d},\"priority\":\"{s}\",\"queued_async\":{s},\"post_us\":{d:.2}}}",
            .{
                rcpt.post_id,
                rcpt.epoch,
                rcpt.est_tokens,
                rcpt.priority.asStr(),
                if (rcpt.queued_async) "true" else "false",
                rcpt.post_us,
            },
        );
        return out.toOwnedSlice();
    }

    /// `GET /v1/board/feed/<agent_id>?max_tokens=600&top_k=5`
    pub fn handlePullFeedJson(
        self: *AgentFeedBoard,
        alloc: std.mem.Allocator,
        agent_id: []const u8,
        max_tokens: usize,
        top_k: usize,
    ) ![]u8 {
        var res = try self.pullFeed(alloc, agent_id, .{
            .max_tokens = if (max_tokens > 0) max_tokens else self.config.default_max_tokens,
            .top_k = if (top_k > 0) top_k else self.config.default_top_k,
            .advance_cursor = true,
        });
        defer res.deinit();

        var out = std.ArrayList(u8).init(alloc);
        errdefer out.deinit();
        const w = out.writer();

        try w.writeAll("{\"ok\":true,\"agent_id\":");
        try std.json.stringify(res.agent_id, .{}, w);
        try w.print(",\"epoch\":{d},\"digest\":", .{res.epoch});
        try std.json.stringify(res.digest, .{}, w);
        try w.print(",\"digest_tokens\":{d},\"cluster_affinity_hash\":\"0x{x:0>16}\",\"items\":[", .{
            res.digest_tokens,
            res.cluster_affinity_hash,
        });

        for (res.items, 0..) |it, i| {
            if (i > 0) try w.writeByte(',');
            try w.print("{{\"post_id\":{d},\"author_id\":", .{it.post_id});
            try std.json.stringify(it.author_id, .{}, w);
            try w.writeAll(",\"topic\":");
            try std.json.stringify(it.topic, .{}, w);
            try w.print(",\"priority\":\"{s}\",\"score\":{d:.4},\"reason\":", .{ it.priority.asStr(), it.score });
            try std.json.stringify(it.reason, .{}, w);
            try w.print(",\"est_tokens\":{d},\"text\":", .{it.est_tokens});
            try std.json.stringify(it.text, .{}, w);
            try w.print(
                ",\"features\":{{\"mention\":{d:.3},\"dep\":{d:.3},\"path\":{d:.3},\"lex\":{d:.3},\"hash_cos\":{d:.3},\"salience\":{d:.3},\"recency\":{d:.3}}}}}",
                .{
                    it.features[0],
                    it.features[1],
                    it.features[2],
                    it.features[3],
                    it.features[4],
                    it.features[5],
                    it.features[6],
                },
            );
        }

        try w.print(
            "],\"item_count\":{d},\"est_tokens\":{d},\"broadcast_equiv_tokens\":{d},\"tokens_saved_pct\":{d:.2},\"zone2_delta\":",
            .{
                res.items.len,
                res.est_tokens,
                res.broadcast_equiv_tokens,
                res.tokens_saved_pct,
            },
        );
        try std.json.stringify(res.zone2_delta, .{}, w);
        try w.writeByte('}');
        return out.toOwnedSlice();
    }

    /// `POST /v1/board/feedback`
    pub fn handleFeedbackJson(self: *AgentFeedBoard, alloc: std.mem.Allocator, body: []const u8) ![]u8 {
        if (!grammar_pda.validateJsonNestingDepth(body, MAX_BOARD_JSON_DEPTH)) return error.JsonNestingTooDeep;
        var parsed = std.json.parseFromSlice(std.json.Value, alloc, body, .{}) catch return error.InvalidJson;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidJson;
        const obj = parsed.value.object;

        const agent_id = jsonStrOpt(obj, "agent_id") orelse return error.InvalidAgentId;
        const post_id_val = obj.get("post_id") orelse return error.InvalidPost;
        if (post_id_val != .integer or post_id_val.integer <= 0) return error.InvalidPost;
        const post_id: u64 = @intCast(post_id_val.integer);

        const kind_str = jsonStrOpt(obj, "action") orelse jsonStrOpt(obj, "feedback") orelse jsonStrOpt(obj, "kind") orelse return error.InvalidFeedbackKind;
        const kind = FeedbackKind.parse(kind_str) orelse return error.InvalidFeedbackKind;

        const r = try self.recordFeedback(agent_id, post_id, kind);

        var out = std.ArrayList(u8).init(alloc);
        errdefer out.deinit();
        const w = out.writer();
        try w.writeAll("{\"ok\":true,\"agent_id\":");
        try std.json.stringify(agent_id, .{}, w);
        try w.print(
            ",\"post_id\":{d},\"action\":\"{s}\",\"prev_score\":{d:.4},\"new_score\":{d:.4},\"bias\":{d:.4},\"weights\":[{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4}]}}",
            .{
                post_id,
                kind.asStr(),
                r.prev_score,
                r.new_score,
                r.bias,
                r.weights[0],
                r.weights[1],
                r.weights[2],
                r.weights[3],
                r.weights[4],
                r.weights[5],
                r.weights[6],
            },
        );
        return out.toOwnedSlice();
    }

    /// Write compact JSON summary for `GET /v1/board/stats` and `/health` `"agent_board":{...}`.
    pub fn writeBoardStatsJson(self: *AgentFeedBoard, w: anytype) !void {
        const s = self.snapshotStats();
        var digest_buf: [MAX_DIGEST_BYTES]u8 = undefined;
        self.posts_mu.lock();
        const dig_slice = self.buildGlobalDigestLocked(&digest_buf);
        const dig_len = dig_slice.len;
        self.posts_mu.unlock();

        try w.print(
            "{{\"agents\":{d},\"posts\":{d},\"epoch\":{d},\"async_scoring\":{s},\"async_scored_pairs\":{d}," ++
                "\"pending_score_jobs\":{d},\"score_batches\":{d},\"avg_score_batch_us\":{d:.2}," ++
                "\"feeds_pulled\":{d},\"avg_feed_tokens\":{d:.1},\"broadcast_tokens_saved_pct\":{d:.2}," ++
                "\"feedback_updates\":{d},\"active_blockers\":{d},\"build_red\":{s}," ++
                "\"embed_enabled\":{s},\"embed_ok\":{d},\"embed_errors\":{d},\"embed_dim\":{d},\"digest\":",
            .{
                s.agents,
                s.posts,
                s.epoch,
                if (s.async_scoring) "true" else "false",
                s.async_scored_pairs,
                s.pending_score_jobs,
                s.score_batches,
                s.avg_score_batch_us,
                s.feeds_pulled,
                s.avg_feed_tokens,
                s.broadcast_tokens_saved_pct,
                s.feedback_updates,
                s.active_blockers,
                if (s.build_red) "true" else "false",
                if (s.embed_enabled) "true" else "false",
                s.embed_ok,
                s.embed_errors,
                s.embed_dim,
            },
        );
        try std.json.stringify(digest_buf[0..dig_len], .{}, w);
        try w.writeByte('}');
    }

    /// `GET /v1/board/stats`
    pub fn handleBoardStatsJson(self: *AgentFeedBoard, alloc: std.mem.Allocator) ![]u8 {
        var out = std.ArrayList(u8).init(alloc);
        errdefer out.deinit();
        try self.writeBoardStatsJson(out.writer());
        return out.toOwnedSlice();
    }
};

// -----------------------------------------------------------------------------
// 1-Line HTTP Route Dispatcher for `zig/src/main.zig` (mirrors `disagg_handoff`)
// -----------------------------------------------------------------------------

pub const BoardHttpReq = struct {
    method: []const u8,
    raw_target: []const u8,
    path: []const u8,
    auth_header: ?[]const u8,
    content_len: usize,
    expect_continue: bool,
    body_pref: []const u8,
};

pub fn isBoardPath(path: []const u8) bool {
    return std.mem.startsWith(u8, path, PATH_BOARD_PREFIX);
}

fn ctEqual(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    var diff: u8 = 0;
    for (a, b) |x, y| diff |= (x ^ y);
    return diff == 0;
}

fn checkBearerAuth(auth_header: ?[]const u8, valid_keys: []const []const u8) bool {
    if (valid_keys.len == 0) return true;
    const hdr = auth_header orelse return false;
    if (!std.mem.startsWith(u8, hdr, "Bearer ")) return false;
    const token = std.mem.trim(u8, hdr[7..], " \t\r");
    if (token.len == 0) return false;
    var ok = false;
    for (valid_keys) |k| {
        if (ctEqual(token, k)) ok = true;
    }
    return ok;
}

pub fn parseQueryUsize(raw_target: []const u8, key: []const u8, default_v: usize) usize {
    const qpos = std.mem.indexOfScalar(u8, raw_target, '?') orelse return default_v;
    const qs = raw_target[qpos + 1 ..];
    var it = std.mem.splitScalar(u8, qs, '&');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse continue;
        if (std.mem.eql(u8, pair[0..eq], key)) {
            return std.fmt.parseInt(usize, pair[eq + 1 ..], 10) catch default_v;
        }
    }
    return default_v;
}

fn writeHttpJson(writer: anytype, status: u16, body: []const u8) !void {
    const status_txt: []const u8 = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        else => "Internal Server Error",
    };
    try writer.print(
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ status, status_txt, body.len },
    );
    try writer.writeAll(body);
}

fn writeHttpError(alloc: std.mem.Allocator, writer: anytype, status: u16, msg: []const u8, err_type: []const u8) !void {
    var buf = std.ArrayList(u8).init(alloc);
    defer buf.deinit();
    const w = buf.writer();
    try w.writeAll("{\"error\":{\"message\":");
    try std.json.stringify(msg, .{}, w);
    try w.writeAll(",\"type\":");
    try std.json.stringify(err_type, .{}, w);
    try w.print(",\"code\":{d}", .{status});
    try w.writeAll("}}");
    try writeHttpJson(writer, status, buf.items);
}

/// 1-line HTTP route dispatcher for `/v1/board/*` in `zig/src/main.zig`.
/// Returns `true` if the path matched `/v1/board/*` and a response was written.
pub fn tryHandleBoardRoute(
    allocator: std.mem.Allocator,
    req: BoardHttpReq,
    reader: anytype,
    writer: anytype,
    valid_keys: []const []const u8,
    board: *AgentFeedBoard,
) bool {
    if (!isBoardPath(req.path)) return false;

    if (!checkBearerAuth(req.auth_header, valid_keys)) {
        writeHttpError(allocator, writer, 401, "Invalid or missing bearer API key", "authentication_error") catch {};
        return true;
    }

    if (std.mem.eql(u8, req.method, "GET")) {
        if (std.mem.eql(u8, req.path, PATH_BOARD_STATS)) {
            const j = board.handleBoardStatsJson(allocator) catch {
                writeHttpError(allocator, writer, 500, "Failed to collect board stats", "server_error") catch {};
                return true;
            };
            defer allocator.free(j);
            writeHttpJson(writer, 200, j) catch {};
            return true;
        }
        if (std.mem.startsWith(u8, req.path, PATH_BOARD_FEED_PREFIX)) {
            const raw_id = req.path[PATH_BOARD_FEED_PREFIX.len..];
            if (raw_id.len == 0) {
                writeHttpError(allocator, writer, 400, "Missing agent_id in /v1/board/feed/<agent_id>", "invalid_request_error") catch {};
                return true;
            }
            const max_toks = parseQueryUsize(req.raw_target, "max_tokens", board.config.default_max_tokens);
            const top_k = parseQueryUsize(req.raw_target, "top_k", board.config.default_top_k);
            const j = board.handlePullFeedJson(allocator, raw_id, max_toks, top_k) catch |err| {
                const code: u16 = if (err == error.AgentNotFound) 404 else 400;
                writeHttpError(allocator, writer, code, @errorName(err), "invalid_request_error") catch {};
                return true;
            };
            defer allocator.free(j);
            writeHttpJson(writer, 200, j) catch {};
            return true;
        }
        writeHttpError(allocator, writer, 404, "Unknown board GET path", "not_found_error") catch {};
        return true;
    }

    if (!std.mem.eql(u8, req.method, "POST")) {
        writeHttpError(allocator, writer, 405, "Method not allowed", "invalid_request_error") catch {};
        return true;
    }

    const is_agents = std.mem.eql(u8, req.path, PATH_BOARD_AGENTS);
    const is_post = std.mem.eql(u8, req.path, PATH_BOARD_POST) or std.mem.eql(u8, req.path, PATH_BOARD_POSTS_ALIAS);
    const is_fb = std.mem.eql(u8, req.path, PATH_BOARD_FEEDBACK);
    if (!is_agents and !is_post and !is_fb) {
        writeHttpError(allocator, writer, 404, "Unknown board POST path", "not_found_error") catch {};
        return true;
    }

    if (req.content_len == 0 or req.content_len > 4 * 1024 * 1024) {
        writeHttpError(allocator, writer, 400, "Board request body empty or too large (>4 MiB)", "invalid_request_error") catch {};
        return true;
    }
    if (req.expect_continue and req.body_pref.len < req.content_len) {
        writer.writeAll("HTTP/1.1 100 Continue\r\n\r\n") catch return true;
    }

    const body_buf = allocator.alloc(u8, req.content_len) catch return true;
    defer allocator.free(body_buf);
    const have = @min(req.body_pref.len, req.content_len);
    @memcpy(body_buf[0..have], req.body_pref[0..have]);
    var off: usize = have;
    while (off < req.content_len) {
        const n = reader.read(body_buf[off..req.content_len]) catch return true;
        if (n == 0) return true;
        off += n;
    }

    const resp_json = (if (is_agents)
        board.handleRegisterAgentJson(allocator, body_buf)
    else if (is_post)
        board.handlePostMessageJson(allocator, body_buf)
    else
        board.handleFeedbackJson(allocator, body_buf)) catch |err| {
        const code: u16 = switch (err) {
            error.AgentNotFound, error.PostNotFound => 404,
            else => 400,
        };
        writeHttpError(allocator, writer, code, @errorName(err), "invalid_request_error") catch {};
        return true;
    };
    defer allocator.free(resp_json);
    writeHttpJson(writer, 200, resp_json) catch {};
    return true;
}

// -----------------------------------------------------------------------------
// JSON Extraction Helpers
// -----------------------------------------------------------------------------

fn jsonStrOpt(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    if (v == .string) return v.string;
    return null;
}

fn collectJsonStringArray(val_opt: ?std.json.Value, out: *std.ArrayList([]const u8)) !void {
    const v = val_opt orelse return;
    if (v == .array) {
        for (v.array.items) |it| {
            if (it == .string and it.string.len > 0) try out.append(it.string);
        }
    } else if (v == .string and v.string.len > 0) {
        try out.append(v.string);
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

test "registration, direct @mention, dependency, and file-ownership prioritization" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    _ = try board.registerAgent(.{
        .agent_id = "cuda-0",
        .team = "cuda",
        .role_desc = "CUDA kernel engineer for Blackwell GB10 FP4 GEMV and MoE",
        .active_task = "Optimize NVFP4 scale packing in strata_moe.cuh",
        .owned_paths = &.{"cuda/strata_moe.cuh"},
        .tags = &.{ "cuda", "nvfp4", "moe" },
    });
    _ = try board.registerAgent(.{
        .agent_id = "zig-0",
        .team = "zig",
        .role_desc = "Zig runtime scheduler and HTTP server engineer",
        .active_task = "Wire prefix cache and continuous batching in engine.zig",
        .owned_paths = &.{ "zig/src/engine.zig", "zig/src/main.zig" },
        .depends_on = &.{ "cuda-0", "abi-contract" },
        .tags = &.{ "zig", "scheduler", "prefix_cache" },
    });
    _ = try board.registerAgent(.{
        .agent_id = "fe-0",
        .team = "frontend",
        .role_desc = "React CSS UI dashboard engineer",
        .active_task = "Adjust button hover animations and modal spacing",
        .owned_paths = &.{"web/src/components/Button.tsx"},
        .tags = &.{ "react", "css", "ui" },
    });

    // 1. Unrelated frontend chatter (must be filtered out for zig-0!)
    _ = try board.postMessage(.{
        .author_id = "fe-0",
        .team = "frontend",
        .topic = "ui-polish",
        .text = "Tweaked pastel gradient shadow padding on modal dropdown buttons.",
        .paths = &.{"web/src/components/Button.tsx"},
        .tags = &.{ "css", "ui" },
    });
    // 2. File-ownership overlap touching zig/src/engine.zig
    const p_file = try board.postMessage(.{
        .author_id = "qa-1",
        .team = "qa",
        .topic = "regression",
        .text = "Observed slot leak during chunked prefill abort in zig/src/engine.zig.",
        .tags = &.{"scheduler"},
    });
    // 3. Upstream dependency post from cuda-0
    const p_dep = try board.postMessage(.{
        .author_id = "cuda-0",
        .team = "cuda",
        .topic = "abi-contract",
        .text = "Exported new strata_prefix_save signature for NVFP4 KV cache.",
        .tags = &.{"nvfp4"},
    });
    // 4. Direct @mention of zig-0
    const p_mention = try board.postMessage(.{
        .author_id = "infra-0",
        .team = "infra",
        .topic = "sync",
        .text = "Hey @zig-0 can you confirm max_slots=32 default on DGX Spark?",
    });

    var feed = try board.pullFeed(alloc, "zig-0", .{ .max_tokens = 600, .top_k = 5 });
    defer feed.deinit();

    // Direct @mention must rank #1!
    try std.testing.expectEqual(@as(usize, 3), feed.items.len);
    try std.testing.expectEqual(p_mention.post_id, feed.items[0].post_id);
    try std.testing.expect(feed.items[0].features[0] >= 0.99);

    // Both dependency post and file-ownership post must appear, while frontend chatter is filtered!
    var saw_dep = false;
    var saw_file = false;
    for (feed.items) |it| {
        if (it.post_id == p_dep.post_id) {
            saw_dep = true;
            try std.testing.expect(it.features[1] >= 0.99);
        }
        if (it.post_id == p_file.post_id) {
            saw_file = true;
            try std.testing.expect(it.features[2] >= 0.95);
        }
        try std.testing.expect(!std.mem.eql(u8, it.author_id, "fe-0"));
    }
    try std.testing.expect(saw_dep and saw_file);
}

test "128-dim hashed cosine, lexical BM25, and MMR deduplication of repetitive status spam" {
    const alloc = std.testing.allocator;

    // Semantic / morphological similarity via char-3gram + stem + word-1/2gram Emb128
    const e_q1 = computeTextEmbedding128("NVFP4 quantization kernel tiling warp reduction sm121");
    const e_q2 = computeTextEmbedding128("quantized nvfp4 kernels tile warp reduce sm121");
    const e_ui = computeTextEmbedding128("pastel dropdown modal navbar hover animation margin");
    const cos_same = dot128(&e_q1, &e_q2);
    const cos_diff = dot128(&e_q1, &e_ui);
    try std.testing.expect(cos_same > 0.55);
    try std.testing.expect(cos_same > cos_diff + 0.35);

    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    _ = try board.registerAgent(.{
        .agent_id = "cuda-1",
        .team = "cuda",
        .role_desc = "CUDA kernel optimization engineer for NVFP4 GEMV warp reduction",
        .active_task = "Tune warp reduction and tensor core tiling in nvfp4 kernels",
        .tags = &.{ "cuda", "nvfp4", "kernel", "warp" },
    });

    // Post 6 near-duplicate repetitive status spam messages
    for (0..6) |k| {
        var msg_buf: [160]u8 = undefined;
        const msg = try std.fmt.bufPrint(
            &msg_buf,
            "Status update {d}: still compiling nvfp4 cuda kernel warp reduction benchmark suite, no errors yet.",
            .{k + 1},
        );
        _ = try board.postMessage(.{
            .author_id = "cuda-bot",
            .team = "cuda",
            .topic = "status",
            .text = msg,
            .tags = &.{ "cuda", "nvfp4" },
        });
    }

    // Post 1 genuinely distinct technical post on tensor core shared memory swizzling
    const p_distinct = try board.postMessage(.{
        .author_id = "cuda-lead",
        .team = "cuda",
        .topic = "smem-swizzle",
        .text = "Found 128B bank-conflict fix for Blackwell m16n8k64 shared memory swizzle layout in nvfp4 GEMV.",
        .priority = .milestone,
        .tags = &.{ "cuda", "nvfp4", "warp" },
    });

    var feed = try board.pullFeed(alloc, "cuda-1", .{ .max_tokens = 600, .top_k = 5 });
    defer feed.deinit();

    var saw_distinct = false;
    var spam_count: usize = 0;
    for (feed.items) |it| {
        if (it.post_id == p_distinct.post_id) saw_distinct = true;
        if (std.mem.eql(u8, it.author_id, "cuda-bot")) spam_count += 1;
    }
    try std.testing.expect(saw_distinct);
    try std.testing.expect(spam_count <= 2); // Collapsed 6 near-duplicates down to <= 2!
}

test "online SGD feedback learning suppresses dismissed spam topic and boosts replied topic" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    _ = try board.registerAgent(.{
        .agent_id = "zig-perf",
        .team = "zig",
        .role_desc = "Zig systems performance engineer",
        .active_task = "Profile latency telemetry and allocator behavior",
        .tags = &.{ "zig", "perf" },
    });

    const pa0 = try board.postMessage(.{
        .author_id = "ops-1",
        .topic = "grafana-alerts",
        .text = "Grafana prometheus telemetry dashboard refreshed nightly charts for cluster telemetry.",
        .tags = &.{"perf"},
    });
    const pb0 = try board.postMessage(.{
        .author_id = "zig-2",
        .topic = "arena-alloc",
        .text = "Zig arena allocator zero-copy slab profiling cuts heap contention during prefill.",
        .tags = &.{"zig"},
    });

    var fb_a = try board.recordFeedback("zig-perf", pa0.post_id, .dismissed);
    var fb_b = try board.recordFeedback("zig-perf", pb0.post_id, .replied);
    for (0..3) |_| {
        const pa = try board.postMessage(.{
            .author_id = "ops-1",
            .topic = "grafana-alerts",
            .text = "Grafana prometheus telemetry dashboard refreshed nightly charts again.",
            .tags = &.{"perf"},
        });
        const pb = try board.postMessage(.{
            .author_id = "zig-2",
            .topic = "arena-alloc",
            .text = "Zig arena allocator slab profiling benchmark shows 18% lower tail latency.",
            .tags = &.{"zig"},
        });
        fb_a = try board.recordFeedback("zig-perf", pa.post_id, .dismissed);
        fb_b = try board.recordFeedback("zig-perf", pb.post_id, .replied);
    }

    var drain = try board.pullFeed(alloc, "zig-perf", .{ .max_tokens = 600, .top_k = 5 });
    drain.deinit();

    const pa_new = try board.postMessage(.{
        .author_id = "ops-2",
        .topic = "grafana-alerts",
        .text = "Grafana prometheus telemetry dashboard refreshed nightly charts summary.",
        .tags = &.{"perf"},
    });
    const pb_new = try board.postMessage(.{
        .author_id = "zig-3",
        .topic = "arena-alloc",
        .text = "Zig arena allocator zero-copy slab profiling patch ready for review.",
        .tags = &.{"zig"},
    });

    var feed = try board.pullFeed(alloc, "zig-perf", .{ .max_tokens = 600, .top_k = 5 });
    defer feed.deinit();

    var saw_a = false;
    var saw_b = false;
    var score_b: f32 = 0.0;
    for (feed.items) |it| {
        if (it.post_id == pa_new.post_id) saw_a = true;
        if (it.post_id == pb_new.post_id) {
            saw_b = true;
            score_b = it.score;
        }
    }
    try std.testing.expect(!saw_a); // Dismissed spam topic suppressed!
    try std.testing.expect(saw_b); // Replied topic strongly boosted!
    try std.testing.expect(score_b > 0.70);
    try std.testing.expect(fb_b.new_score > fb_a.new_score + 0.30);
}

test "global board digest preserves bigger picture even when all personal items are filtered" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    _ = try board.registerAgent(.{
        .agent_id = "fe-quiet",
        .team = "frontend",
        .role_desc = "Frontend typography specialist",
        .active_task = "Update icon SVG stroke widths",
        .tags = &.{ "svg", "icons" },
    });

    _ = try board.postMessage(.{
        .author_id = "cuda-0",
        .topic = "fp4-scale",
        .text = "NVFP4 scale exponent format changed to E4M3 across all MoE experts.",
        .priority = .blocker,
    });
    _ = try board.postMessage(.{
        .author_id = "ci-bot",
        .topic = "main-ci",
        .text = "Build RED: sm_121a kernel link error on main branch.",
        .priority = .build_red,
    });
    _ = try board.postMessage(.{
        .author_id = "zig-lead",
        .topic = "v2-ship",
        .text = "Continuous batching B=32 verified at 0.000 KL.",
        .priority = .milestone,
    });

    var feed = try board.pullFeed(alloc, "fe-quiet", .{ .max_tokens = 48, .top_k = 5, .min_score = 0.99 });
    defer feed.deinit();

    try std.testing.expect(feed.digest_tokens <= MAX_DIGEST_TOKENS);
    try std.testing.expect(std.mem.indexOf(u8, feed.digest, "build=RED(") != null);
    try std.testing.expect(std.mem.indexOf(u8, feed.digest, "blockers=1(") != null);
    try std.testing.expect(std.mem.indexOf(u8, feed.digest, "ms=zig-lead:") != null);
    try std.testing.expect(std.mem.startsWith(u8, feed.zone2_delta, "[FOR-YOU FEED epoch="));
}

test "token-budget enforcement, 3-zone cache-aligned prompt splicing, and cluster affinity hashing" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    _ = try board.registerAgent(.{
        .agent_id = "cuda-a",
        .team = "cuda",
        .role_desc = "CUDA kernel engineer working on Blackwell SM121 FP4 MoE kernels",
        .active_task = "Verify FP4 GEMV warp scheduling",
        .tags = &.{ "cuda", "nvfp4", "moe" },
    });
    _ = try board.registerAgent(.{
        .agent_id = "cuda-b",
        .team = "cuda",
        .role_desc = "CUDA kernel engineer working on Blackwell SM121 FP4 GEMV kernels",
        .active_task = "Profile FP4 MoE tensor core throughput",
        .tags = &.{ "cuda", "nvfp4", "moe" },
    });
    _ = try board.registerAgent(.{
        .agent_id = "sec-a",
        .team = "security",
        .role_desc = "Security auditor checking TLS certificates and OAuth RBAC policies",
        .active_task = "Audit bearer token rotation and HMAC verification",
        .tags = &.{ "security", "oauth", "tls" },
    });

    for (0..12) |i| {
        var buf: [256]u8 = undefined;
        const txt = try std.fmt.bufPrint(
            &buf,
            "CUDA kernel update #{d}: tuned Blackwell SM121 NVFP4 MoE expert tile stride_{d} and verified zero shared memory bank conflicts across all 128 threads in warp group {d}.",
            .{ i + 1, i * 16, i % 4 },
        );
        _ = try board.postMessage(.{
            .author_id = "cuda-lead",
            .team = "cuda",
            .topic = "nvfp4-kernel",
            .text = txt,
            .priority = if (i == 0) .milestone else .normal,
            .tags = &.{ "cuda", "nvfp4", "moe" },
        });
    }

    var fa = try board.pullFeed(alloc, "cuda-a", .{ .max_tokens = 180, .top_k = 10 });
    defer fa.deinit();
    try std.testing.expect(fa.est_tokens <= 180);
    try std.testing.expect(fa.items.len > 0 and fa.items.len < 12);
    try std.testing.expect(fa.broadcast_equiv_tokens > fa.est_tokens);
    try std.testing.expect(fa.tokens_saved_pct > 50.0);

    var fb = try board.pullFeed(alloc, "cuda-b", .{ .max_tokens = 180, .top_k = 10 });
    defer fb.deinit();
    var fs = try board.pullFeed(alloc, "sec-a", .{ .max_tokens = 180, .top_k = 10 });
    defer fs.deinit();

    const same_ov = hammingOverlap(fa.cluster_affinity_hash, fb.cluster_affinity_hash);
    const cross_ov = hammingOverlap(fa.cluster_affinity_hash, fs.cluster_affinity_hash);
    try std.testing.expect(same_ov >= 48);
    try std.testing.expect(same_ov > cross_ov + 8);

    const base_rendered =
        "<|im_start|>system\nZONE0: Shared Board Constitution & Repo Rules.<|im_end|>\n" ++
        "<|im_start|>user\nZONE1: Role=cuda-a, Owned=cuda/strata_moe.cuh\nCurrent step: inspect warp tile.<|im_end|>\n" ++
        "<|im_start|>assistant\n<think>\n";
    const spliced = try spliceForYouIntoPrompt(alloc, base_rendered, fa.zone2_delta);
    defer alloc.free(spliced);

    const z0_z1_prefix =
        "<|im_start|>system\nZONE0: Shared Board Constitution & Repo Rules.<|im_end|>\n" ++
        "<|im_start|>user\nZONE1: Role=cuda-a, Owned=cuda/strata_moe.cuh\nCurrent step: inspect warp tile.";
    try std.testing.expect(std.mem.startsWith(u8, spliced, z0_z1_prefix));
    try std.testing.expect(std.mem.endsWith(u8, spliced, "<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    try std.testing.expect(std.mem.indexOf(u8, spliced, "[FOR-YOU FEED epoch=") != null);
}

test "HTTP JSON handlers and tryHandleBoardRoute end-to-end" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board.deinit();

    try std.testing.expectEqual(@as(usize, 450), parseQueryUsize("/v1/board/feed/a1?max_tokens=450&top_k=3", "max_tokens", 600));
    try std.testing.expectEqual(@as(usize, 3), parseQueryUsize("/v1/board/feed/a1?max_tokens=450&top_k=3", "top_k", 5));

    const r1 = try board.handleRegisterAgentJson(
        alloc,
        "{\"agent_id\":\"zig-7\",\"team\":\"zig\",\"role_desc\":\"HTTP server\",\"active_task\":\"wire board routes\",\"owned_paths\":[\"zig/src/main.zig\"],\"tags\":[\"zig\",\"http\"]}",
    );
    defer alloc.free(r1);
    try std.testing.expect(std.mem.indexOf(u8, r1, "\"registered\":true") != null);

    const r2 = try board.handlePostMessageJson(
        alloc,
        "{\"author_id\":\"qa-2\",\"topic\":\"routes\",\"text\":\"@zig-7 verified /v1/board/stats JSON schema in zig/src/main.zig\",\"priority\":\"milestone\",\"tags\":[\"http\"]}",
    );
    defer alloc.free(r2);
    try std.testing.expect(std.mem.indexOf(u8, r2, "\"post_id\":1") != null);

    const r3 = try board.handlePullFeedJson(alloc, "zig-7", 500, 4);
    defer alloc.free(r3);
    try std.testing.expect(std.mem.indexOf(u8, r3, "\"item_count\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, r3, "[FOR-YOU FEED epoch=1") != null);

    const r4 = try board.handleFeedbackJson(alloc, "{\"agent_id\":\"zig-7\",\"post_id\":1,\"action\":\"replied\"}");
    defer alloc.free(r4);
    try std.testing.expect(std.mem.indexOf(u8, r4, "\"action\":\"replied\"") != null);

    const r5 = try board.handleBoardStatsJson(alloc);
    defer alloc.free(r5);
    try std.testing.expect(std.mem.indexOf(u8, r5, "\"agents\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, r5, "\"posts\":1") != null);

    // Exercise tryHandleBoardRoute directly (401 auth rejection + 200 GET stats + 404 unknown agent)
    const keys = [_][]const u8{"secret-k"};
    var empty_in = std.io.fixedBufferStream("");
    var resp_buf = std.ArrayList(u8).init(alloc);
    defer resp_buf.deinit();

    try std.testing.expect(tryHandleBoardRoute(alloc, .{
        .method = "GET",
        .raw_target = "/v1/board/stats",
        .path = "/v1/board/stats",
        .auth_header = null,
        .content_len = 0,
        .expect_continue = false,
        .body_pref = "",
    }, empty_in.reader(), resp_buf.writer(), &keys, board));
    try std.testing.expect(std.mem.startsWith(u8, resp_buf.items, "HTTP/1.1 401 Unauthorized"));

    resp_buf.clearRetainingCapacity();
    try std.testing.expect(tryHandleBoardRoute(alloc, .{
        .method = "GET",
        .raw_target = "/v1/board/stats",
        .path = "/v1/board/stats",
        .auth_header = "Bearer secret-k",
        .content_len = 0,
        .expect_continue = false,
        .body_pref = "",
    }, empty_in.reader(), resp_buf.writer(), &keys, board));
    try std.testing.expect(std.mem.startsWith(u8, resp_buf.items, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, resp_buf.items, "\"agents\":1") != null);

    // Test renderForYouInjection helper
    const r6 = try board.handlePostMessageJson(
        alloc,
        "{\"author_id\":\"infra-1\",\"topic\":\"ci\",\"text\":\"@zig-7 CI pipeline is green for main.zig\",\"priority\":\"normal\"}",
    );
    defer alloc.free(r6);
    const inj = try board.renderForYouInjection(alloc, "zig-7", 400);
    defer alloc.free(inj);
    try std.testing.expect(std.mem.indexOf(u8, inj, "CI pipeline is green") != null);

    // Exercise tryHandleBoardRoute POST /v1/board/agents, POST /v1/board/post, GET /v1/board/feed/<id>
    const post_agent_body = "{\"agent_id\":\"qa-9\",\"team\":\"qa\",\"role_desc\":\"QA runner\",\"active_task\":\"verify board\"}";
    var in_ag = std.io.fixedBufferStream(post_agent_body);
    resp_buf.clearRetainingCapacity();
    try std.testing.expect(tryHandleBoardRoute(alloc, .{
        .method = "POST",
        .raw_target = "/v1/board/agents",
        .path = "/v1/board/agents",
        .auth_header = "Bearer secret-k",
        .content_len = post_agent_body.len,
        .expect_continue = false,
        .body_pref = "",
    }, in_ag.reader(), resp_buf.writer(), &keys, board));
    try std.testing.expect(std.mem.startsWith(u8, resp_buf.items, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, resp_buf.items, "\"total_agents\":2") != null);

    const post_msg_body = "{\"author_id\":\"zig-7\",\"text\":\"@qa-9 board HTTP router passes all checks\",\"priority\":\"milestone\"}";
    var in_msg = std.io.fixedBufferStream(post_msg_body);
    resp_buf.clearRetainingCapacity();
    try std.testing.expect(tryHandleBoardRoute(alloc, .{
        .method = "POST",
        .raw_target = "/v1/board/post",
        .path = "/v1/board/post",
        .auth_header = "Bearer secret-k",
        .content_len = post_msg_body.len,
        .expect_continue = false,
        .body_pref = "",
    }, in_msg.reader(), resp_buf.writer(), &keys, board));
    try std.testing.expect(std.mem.startsWith(u8, resp_buf.items, "HTTP/1.1 200 OK"));

    resp_buf.clearRetainingCapacity();
    try std.testing.expect(tryHandleBoardRoute(alloc, .{
        .method = "GET",
        .raw_target = "/v1/board/feed/qa-9?max_tokens=300&top_k=3",
        .path = "/v1/board/feed/qa-9",
        .auth_header = "Bearer secret-k",
        .content_len = 0,
        .expect_continue = false,
        .body_pref = "",
    }, empty_in.reader(), resp_buf.writer(), &keys, board));
    try std.testing.expect(std.mem.startsWith(u8, resp_buf.items, "HTTP/1.1 200 OK"));
    try std.testing.expect(std.mem.indexOf(u8, resp_buf.items, "board HTTP router passes") != null);
}

test "ring buffer wraparound eviction and agent profile update have zero memory leaks" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false, .max_posts = 64 });
    defer board.deinit();

    const r_init = try board.registerAgent(.{
        .agent_id = "worker-1",
        .team = "infra",
        .role_desc = "Initial role",
        .owned_paths = &.{"infra/a.sh"},
        .depends_on = &.{"lead-1"},
        .tags = &.{"infra"},
    });
    try std.testing.expect(!r_init.updated);

    const r_upd = try board.registerAgent(.{
        .agent_id = "worker-1",
        .team = "infra",
        .role_desc = "Updated role for cluster NVMe monitoring",
        .owned_paths = &.{"infra/b.sh"},
        .depends_on = &.{"lead-2"},
        .tags = &.{ "infra", "nvme" },
    });
    try std.testing.expect(r_upd.updated);

    for (0..90) |i| {
        var b: [96]u8 = undefined;
        const txt = try std.fmt.bufPrint(&b, "Ring wraparound test post #{d} touching infra/b.sh", .{i + 1});
        _ = try board.postMessage(.{ .author_id = "lead-2", .team = "infra", .text = txt });
    }
    const st = board.snapshotStats();
    try std.testing.expectEqual(@as(u64, 90), st.posts);
    var feed = try board.pullFeed(alloc, "worker-1", .{ .max_tokens = 300, .top_k = 5 });
    defer feed.deinit();
    try std.testing.expect(feed.items.len > 0 and feed.est_tokens <= 300);
}

test "multi-threaded Grace-CPU async scorer stress test: 200 agents x 50 posts = 10,000 scored pairs" {
    const alloc = std.testing.allocator;
    var board = try AgentFeedBoard.init(alloc, .{
        .async_scoring = true,
        .max_posts = 512,
        .max_inbox_per_agent = 128,
    });
    defer board.deinit();

    const teams = [_][]const u8{ "cuda", "zig", "frontend", "qa", "infra", "security" };
    const roles = [_][]const u8{
        "CUDA kernel developer optimizing Blackwell GB10 FP4 GEMV and MoE routing",
        "Zig inference engine scheduler HTTP SSE server and prefix cache runtime",
        "Frontend React TypeScript UI dashboard streaming visualization and forms",
        "QA verification engineer running regression benchmarks and KL accuracy audits",
        "Infrastructure DevOps DGX Spark NVMe cluster deployment and monitoring",
        "Security engineer auditing bearer auth TLS certificates and sandbox isolation",
    };
    const path_prefixes = [_][]const u8{
        "cuda/strata_moe.cuh",
        "zig/src/engine.zig",
        "web/src/App.tsx",
        "tools/bench_pareto.py",
        "infra/deploy_spark.sh",
        "zig/src/auth_guard.zig",
    };

    for (0..200) |a| {
        const ti = a % teams.len;
        var id_buf: [32]u8 = undefined;
        var task_buf: [128]u8 = undefined;
        const aid = try std.fmt.bufPrint(&id_buf, "{s}-{d}", .{ teams[ti], a });
        const task = try std.fmt.bufPrint(&task_buf, "Shard {d}: maintain {s} module and verify latency budgets", .{ a, path_prefixes[ti] });
        const dep_team = teams[(ti + teams.len - 1) % teams.len];
        const paths_slice = [_][]const u8{path_prefixes[ti]};
        const deps_slice = [_][]const u8{dep_team};
        const tags_slice = [_][]const u8{ teams[ti], "spark" };
        _ = try board.registerAgent(.{
            .agent_id = aid,
            .team = teams[ti],
            .role_desc = roles[ti],
            .active_task = task,
            .owned_paths = &paths_slice,
            .depends_on = &deps_slice,
            .tags = &tags_slice,
        });
    }

    const t_wall0 = std.time.nanoTimestamp();
    var sum_post_us: f64 = 0.0;
    for (0..50) |p| {
        const ti = p % teams.len;
        var auth_buf: [32]u8 = undefined;
        var txt_buf: [256]u8 = undefined;
        const author = try std.fmt.bufPrint(&auth_buf, "lead-{s}", .{teams[ti]});
        const prio: Priority = switch (p) {
            10 => .build_red,
            20 => .breaking_contract,
            30 => .blocker,
            40 => .milestone,
            else => .normal,
        };
        const txt = if (p == 5)
            try std.fmt.bufPrint(&txt_buf, "@cuda-0 please inspect warp tile conflict in {s} ASAP.", .{path_prefixes[0]})
        else
            try std.fmt.bufPrint(&txt_buf, "Update #{d} for {s} touching {s}: verified throughput and prefix cache alignment on GB10.", .{
                p + 1,
                teams[ti],
                path_prefixes[ti],
            });
        const tags_slice = [_][]const u8{teams[ti]};
        const rcpt = try board.postMessage(.{
            .author_id = author,
            .team = teams[ti],
            .topic = teams[ti],
            .text = txt,
            .priority = prio,
            .tags = &tags_slice,
        });
        sum_post_us += rcpt.post_us;
    }
    const t_submit_done = std.time.nanoTimestamp();

    board.flush();
    const t_wall1 = std.time.nanoTimestamp();

    const submit_ms = @as(f64, @floatFromInt(t_submit_done - t_wall0)) / 1_000_000.0;
    const total_ms = @as(f64, @floatFromInt(t_wall1 - t_wall0)) / 1_000_000.0;

    const st = board.snapshotStats();
    try std.testing.expectEqual(@as(usize, 200), st.agents);
    try std.testing.expectEqual(@as(u64, 50), st.posts);
    try std.testing.expectEqual(@as(u64, 10_000), st.async_scored_pairs);
    try std.testing.expectEqual(@as(usize, 0), st.pending_score_jobs);

    var total_saved_pct: f64 = 0.0;
    for (0..200) |a| {
        const ti = a % teams.len;
        var id_buf: [32]u8 = undefined;
        const aid = try std.fmt.bufPrint(&id_buf, "{s}-{d}", .{ teams[ti], a });
        var feed = try board.pullFeed(alloc, aid, .{ .max_tokens = 350, .top_k = 5 });
        defer feed.deinit();
        try std.testing.expect(feed.est_tokens <= 350);
        try std.testing.expect(std.mem.indexOf(u8, feed.digest, "build=RED(") != null);
        if (a == 0) {
            var found_mention = false;
            for (feed.items) |it| {
                if (it.post_id == 6) found_mention = true;
            }
            try std.testing.expect(found_mention);
        }
        total_saved_pct += feed.tokens_saved_pct;
    }

    const avg_saved = total_saved_pct / 200.0;
    std.debug.print(
        "\n[agent_feed stress] 200 agents x 50 posts = {d} pairs | total_wall={d:.2} ms ({d:.3} ms/post) | avg_post_submit={d:.2} us | avg_score_batch={d:.2} us | submit_50={d:.2} ms | avg_tokens_saved={d:.1}%\n",
        .{
            st.async_scored_pairs,
            total_ms,
            total_ms / 50.0,
            sum_post_us / 50.0,
            st.avg_score_batch_us,
            submit_ms,
            avg_saved,
        },
    );
    try std.testing.expect(avg_saved > 60.0);
}

test "Wave 12 (#6c): DenseEmb cosine, HTTP URL parser, chunked decoder, and OpenAI JSON parser" {
    const alloc = std.testing.allocator;

    // 1. DenseEmb L2 normalization and cosine similarity
    var a: DenseEmb = .{};
    var b: DenseEmb = .{};
    var c: DenseEmb = .{};
    try std.testing.expect(a.setAndNormalize(&[_]f32{ 3.0, 4.0, 0.0, 0.0 }));
    try std.testing.expectEqual(@as(u16, 4), a.dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), a.cosine(&a), 1e-5);
    try std.testing.expect(b.setAndNormalize(&[_]f32{ 6.0, 8.0, 0.0, 0.0 }));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), a.cosine(&b), 1e-5);
    try std.testing.expect(c.setAndNormalize(&[_]f32{ 0.0, 0.0, 5.0, 0.0 }));
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), a.cosine(&c), 1e-5);
    try std.testing.expect(!a.setAndNormalize(&[_]f32{ 0.0, 0.0 }));

    // 2. URL parser
    const url1 = parseHttpUrl("http://127.0.0.1:8082/v1/embeddings").?;
    try std.testing.expectEqualStrings("127.0.0.1", url1.host);
    try std.testing.expectEqual(@as(u16, 8082), url1.port);
    try std.testing.expectEqualStrings("/v1/embeddings", url1.path);
    const url2 = parseHttpUrl("http://localhost:9000").?;
    try std.testing.expectEqualStrings("localhost", url2.host);
    try std.testing.expectEqual(@as(u16, 9000), url2.port);
    try std.testing.expectEqualStrings("/v1/embeddings", url2.path);
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("https://example.com/v1/embeddings"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl(""));
    // Reject CRLF / ASCII control characters / spaces in host or path (prevent header injection)
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1:8082/v1\r\nX-Evil: 1"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1:8082/v1\nX-Evil: 1"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1\r\n:8082/v1"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1:8082/v1 HTTP/1.1"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1:8082/v1\x7f"));
    try std.testing.expectEqual(@as(?ParsedHttpUrl, null), parseHttpUrl("http://127.0.0.1:8082/v1\x00"));

    // Deeply nested JSON rejected before recursive std.json.parseFromSlice
    var deep = std.ArrayList(u8).init(alloc);
    defer deep.deinit();
    try deep.appendNTimes('[', MAX_BOARD_JSON_DEPTH + 1);
    try deep.appendNTimes(']', MAX_BOARD_JSON_DEPTH + 1);
    var dummy_emb: DenseEmb = .{};
    try std.testing.expect(!parseEmbeddingResponseJson(alloc, deep.items, &dummy_emb));
    var board_guard = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer board_guard.deinit();
    try std.testing.expectError(error.JsonNestingTooDeep, board_guard.handleRegisterAgentJson(alloc, deep.items));
    try std.testing.expectError(error.JsonNestingTooDeep, board_guard.handlePostMessageJson(alloc, deep.items));
    try std.testing.expectError(error.JsonNestingTooDeep, board_guard.handleFeedbackJson(alloc, deep.items));

    // 3. Chunked decoding + OpenAI embeddings JSON parsing
    const chunked = "1b\r\n{\"data\":[{\"embedding\":[1.0,\r\n10\r\n2.0,3.0,0.0]}]}\n\r\n0\r\n\r\n";
    const decoded = try decodeChunkedBody(alloc, chunked);
    defer alloc.free(decoded);
    var parsed_emb: DenseEmb = .{};
    try std.testing.expect(parseEmbeddingResponseJson(alloc, decoded, &parsed_emb));
    try std.testing.expectEqual(@as(u16, 4), parsed_emb.dim);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), parsed_emb.cosine(&parsed_emb), 1e-5);
}

test "Wave 12 (#6c): async sidecar embedding lifts zero-lexical-overlap paraphrases & gracefully falls back on errors" {
    const alloc = std.testing.allocator;

    // --- Part A: In-process mock HTTP embedding server returning 384-dim vectors ---
    const MockCtx = struct {
        server: std.net.Server,
        stop: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        saw_bearer: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        return_500: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
        requests_served: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    };
    const addr = try std.net.Address.parseIp("127.0.0.1", 0);
    var mock = MockCtx{
        .server = try addr.listen(.{ .reuse_address = true }),
    };
    defer mock.server.deinit();
    const port = mock.server.listen_address.getPort();

    const serverFn = struct {
        fn run(ctx: *MockCtx) void {
            while (!ctx.stop.load(.acquire)) {
                var pfd = [_]std.posix.pollfd{.{
                    .fd = ctx.server.stream.handle,
                    .events = std.posix.POLL.IN,
                    .revents = 0,
                }};
                const ready = std.posix.poll(&pfd, 25) catch continue;
                if (ready <= 0) continue;
                const conn = ctx.server.accept() catch continue;
                defer conn.stream.close();

                var req_buf: [8192]u8 = undefined;
                var total: usize = 0;
                var hend_opt: ?usize = null;
                var clen: usize = 0;
                while (total < req_buf.len) {
                    const n = conn.stream.read(req_buf[total..]) catch break;
                    if (n == 0) break;
                    total += n;
                    if (hend_opt == null) {
                        if (std.mem.indexOf(u8, req_buf[0..total], "\r\n\r\n")) |h| {
                            hend_opt = h;
                            if (std.mem.indexOf(u8, req_buf[0..h], "Authorization: Bearer unit-secret-key") != null) {
                                ctx.saw_bearer.store(true, .release);
                            }
                            var lit = std.mem.splitSequence(u8, req_buf[0..h], "\r\n");
                            while (lit.next()) |line| {
                                if (std.ascii.startsWithIgnoreCase(line, "content-length:")) {
                                    const v = std.mem.trim(u8, line["content-length:".len..], " \t");
                                    clen = std.fmt.parseInt(usize, v, 10) catch 0;
                                }
                            }
                        }
                    }
                    if (hend_opt) |h| {
                        if (total >= h + 4 + clen) break;
                    }
                }
                _ = ctx.requests_served.fetchAdd(1, .monotonic);
                const w = conn.stream.writer();
                if (ctx.return_500.load(.acquire)) {
                    w.writeAll("HTTP/1.1 500 Internal Server Error\r\nContent-Length: 5\r\nConnection: close\r\n\r\nerror") catch {};
                    continue;
                }
                const body_req = if (hend_opt) |h| req_buf[h + 4 .. total] else "";
                // Map both "bandwidth/nvfp4" and its zero-lexical-overlap paraphrase "dram/four-bit" to axis 0;
                // map unrelated "palette/typography" to orthogonal axis 1!
                const is_topic_a = (std.ascii.indexOfIgnoreCase(body_req, "nvfp4") != null or
                    std.ascii.indexOfIgnoreCase(body_req, "four-bit") != null);
                var json_buf = std.ArrayList(u8).init(std.heap.page_allocator);
                defer json_buf.deinit();
                const jw = json_buf.writer();
                jw.writeAll("{\"object\":\"list\",\"data\":[{\"object\":\"embedding\",\"index\":0,\"embedding\":[") catch continue;
                for (0..384) |d| {
                    if (d > 0) jw.writeByte(',') catch break;
                    const val: f32 = if (is_topic_a)
                        (if (d == 0) 0.98 else if (d == 2) 0.19 else 0.0)
                    else
                        (if (d == 1) 1.0 else 0.0);
                    jw.print("{d:.3}", .{val}) catch break;
                }
                jw.writeAll("]}]}") catch continue;
                w.print(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
                    .{json_buf.items.len},
                ) catch continue;
                w.writeAll(json_buf.items) catch {};
            }
        }
    }.run;

    const srv_th = try std.Thread.spawn(.{}, serverFn, .{&mock});
    defer {
        mock.stop.store(true, .release);
        srv_th.join();
    }

    var url_buf: [128]u8 = undefined;
    const mock_url = try std.fmt.bufPrint(&url_buf, "http://127.0.0.1:{d}/v1/embeddings", .{port});

    // Baseline pure lexical board (embed disabled): paraphrased zero-overlap post is MISSED!
    const lex_board = try AgentFeedBoard.init(alloc, .{ .async_scoring = false });
    defer lex_board.deinit();
    _ = try lex_board.registerAgent(.{
        .agent_id = "kern-0",
        .team = "kernels",
        .role_desc = "NVFP4 MoE quantization kernel optimizer",
        .active_task = "Reduce warp stall latency",
    });
    _ = try lex_board.postMessage(.{
        .author_id = "arch-1",
        .text = "Four-bit weight packing stalled on DRAM throughput bottleneck",
        .priority = .normal,
    });
    {
        var lex_feed = try lex_board.pullFeed(alloc, "kern-0", .{ .max_tokens = 400, .top_k = 5 });
        defer lex_feed.deinit();
        try std.testing.expectEqual(@as(usize, 0), lex_feed.items.len);
        const lex_st = lex_board.snapshotStats();
        try std.testing.expect(!lex_st.embed_enabled);
        try std.testing.expectEqual(@as(usize, 0), lex_st.embed_dim);
    }

    // Async sidecar-enabled board: paraphrased post is LIFTED cleanly while unrelated stays filtered!
    const emb_board = try AgentFeedBoard.init(alloc, .{
        .async_scoring = true,
        .embed_url = mock_url,
        .embed_api_key = "unit-secret-key",
        .embed_model = "bge-small-en-v1.5",
        .embed_weight = DEFAULT_EMBED_WEIGHT,
        .embed_timeout_ms = 1000,
    });
    defer emb_board.deinit();

    _ = try emb_board.registerAgent(.{
        .agent_id = "kern-0",
        .team = "kernels",
        .role_desc = "NVFP4 MoE quantization kernel optimizer",
        .active_task = "Reduce warp stall latency",
    });
    try std.testing.expect(emb_board.getAgentTeamHash("kern-0") != 0);
    try std.testing.expectEqual(@as(u64, 0), emb_board.getAgentTeamHash("nonexistent"));

    const r_para = try emb_board.postMessage(.{
        .author_id = "arch-1",
        .text = "Four-bit weight packing stalled on DRAM throughput bottleneck",
        .priority = .normal,
    });
    const r_unrel = try emb_board.postMessage(.{
        .author_id = "ui-1",
        .text = "Updated button color palette and typography spacing",
        .priority = .normal,
    });
    try std.testing.expect(r_para.post_us < 10_000.0); // non-blocking!

    emb_board.flush();
    emb_board.flushEmbed();

    try std.testing.expect(mock.saw_bearer.load(.acquire));

    const st_emb = emb_board.snapshotStats();
    try std.testing.expect(st_emb.embed_enabled);
    try std.testing.expect(st_emb.embed_ok >= 3);
    try std.testing.expectEqual(@as(u64, 0), st_emb.embed_errors);
    try std.testing.expectEqual(@as(usize, 384), st_emb.embed_dim);

    // Verify /v1/board/stats JSON exposes all 4 embedding telemetry fields!
    const stats_json = try emb_board.handleBoardStatsJson(alloc);
    defer alloc.free(stats_json);
    try std.testing.expect(std.mem.indexOf(u8, stats_json, "\"embed_enabled\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, stats_json, "\"embed_dim\":384") != null);
    try std.testing.expect(std.mem.indexOf(u8, stats_json, "\"embed_errors\":0") != null);

    var emb_feed = try emb_board.pullFeed(alloc, "kern-0", .{ .max_tokens = 400, .top_k = 5 });
    defer emb_feed.deinit();
    var found_para = false;
    var found_unrel = false;
    for (emb_feed.items) |it| {
        if (it.post_id == r_para.post_id) {
            found_para = true;
            try std.testing.expect(std.mem.indexOf(u8, it.reason, "embed") != null);
        }
        if (it.post_id == r_unrel.post_id) found_unrel = true;
    }
    try std.testing.expect(found_para);
    try std.testing.expect(!found_unrel);

    // --- Part B: Graceful fallback on HTTP 500 errors (zero crash, zero block, lexical intact) ---
    mock.return_500.store(true, .release);
    const r_err_mention = try emb_board.postMessage(.{
        .author_id = "ci-bot",
        .text = "@kern-0 verify nvfp4 kernel checksum now",
        .priority = .normal,
    });
    emb_board.flush();
    emb_board.flushEmbed();

    const st_after_err = emb_board.snapshotStats();
    try std.testing.expect(st_after_err.embed_errors >= 1);

    var fallback_feed = try emb_board.pullFeed(alloc, "kern-0", .{ .max_tokens = 400, .top_k = 5 });
    defer fallback_feed.deinit();
    var found_mention = false;
    for (fallback_feed.items) |it| {
        if (it.post_id == r_err_mention.post_id) found_mention = true;
    }
    try std.testing.expect(found_mention);
}
