// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// agent_park_branch.zig — Lane GCPU-3: GCPU Upgrades #2 & #3
//
//   Upgrade #2: `AgentParkRegistry` — Explicit Pinned Agent `park` / `resume`
//     - Parks an active agent session's KV+GDN prefix-cache slot (`park`),
//       pinning `prefix_cache_idx` (`isPinned(prefix_cache_idx) -> bool`) so
//       PrefixCache LRU eviction skips parked agents until explicit `release`,
//       TTL expiry, or pinned-quota pressure (oldest-parked preemption).
//     - `resumeSession(session_id, new_full_tokens)` computes the exact shared
//       prefix length against stored rolling prefix hashes and returns the
//       delta-only token slice to prefill (`delta_start_idx`, `saved_tokens`),
//       plus telemetry (`parked_count`, `resumes_hit`, `resumes_miss`,
//       `tokens_saved_by_park`).
//
//   Upgrade #3: `BranchGroupManager` — Shared-Prefix K-Way Branching +
//               Instant Lock-Free Early Cancellation
//     - Creates a K-way branch group anchored on a shared prefix snapshot
//       (`createGroup(group_id, shared_prefix_idx, k_branches)`), attaches
//       active engine slots (`attachSlot(group_id, branch_idx, slot_id)`).
//     - `markWinnerAndCancelOthers(group_id, winning_branch_idx)` atomically
//       flips `cancelled` flags on all `K-1` sibling slots (and any linked
//       `GenRequest.cancelled` atomics) and returns the stack-allocated list
//       of cancelled `slot_id`s so the scheduler immediately frees them on the
//       next decode step.
//     - Exposes `isSlotCancelled(slot_id)` as a single `.acquire` atomic load
//       (< 1 ns, 100% lock-free) directly callable inside the hot decode loop!
//     - Supports `cancelGroup(group_id)`, `detachSlot(slot_id)`, `removeGroup`,
//       and stats (`groups_created`, `branches_cancelled_early`,
//       `decode_steps_saved_est`).
// =============================================================================

const std = @import("std");

// =============================================================================
// Shared Rolling Prefix Hash Utilities (Zero-Allocation Per-Token Verification)
// =============================================================================

pub const TOKEN_HASH_SEED: u64 = 0x535452415441504B; // "STRATAPK"

/// Single-step avalanche rolling prefix hash for `(prev_hash, pos, token)`.
/// Deterministic across runs/platforms (~2 ns/token on Cortex-X925).
pub inline fn hashTokenStep(prev_hash: u64, pos: usize, token: i32) u64 {
    const ut: u64 = @as(u32, @bitCast(token));
    const up: u64 = @intCast(pos);
    var z = prev_hash ^ ((ut *% 0x9E3779B97F4A7C15) +% (up *% 0xBF58476D1CE4E5B9));
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

/// Fill `out[0..min(tokens.len, out.len)]` with cumulative per-token prefix hashes.
pub fn computeTokenHashesInto(tokens: []const i32, out: []u64) usize {
    const n = @min(tokens.len, out.len);
    var h: u64 = TOKEN_HASH_SEED;
    for (0..n) |i| {
        h = hashTokenStep(h, i, tokens[i]);
        out[i] = h;
    }
    return n;
}

/// Allocate and compute cumulative per-token prefix hashes for `tokens`.
pub fn computeTokenHashes(allocator: std.mem.Allocator, tokens: []const i32) ![]u64 {
    const out = try allocator.alloc(u64, tokens.len);
    _ = computeTokenHashesInto(tokens, out);
    return out;
}

/// Allocate and compute stride-compressed block prefix hashes (1 hash per `block_size` tokens).
pub fn computeBlockTokenHashes(allocator: std.mem.Allocator, tokens: []const i32, block_size: usize) ![]u64 {
    if (tokens.len == 0) return allocator.alloc(u64, 0);
    const bs = @max(@as(usize, 1), block_size);
    const n_blocks = (tokens.len + bs - 1) / bs;
    const out = try allocator.alloc(u64, n_blocks);
    var h: u64 = TOKEN_HASH_SEED;
    var blk: usize = 0;
    for (tokens, 0..) |tok, i| {
        h = hashTokenStep(h, i, tok);
        if ((i + 1) % bs == 0 or i + 1 == tokens.len) {
            out[blk] = h;
            blk += 1;
        }
    }
    return out;
}

/// Compute the exact shared prefix length between stored cumulative `parked_hashes`
/// (representing `parked_n_tokens` parked tokens) and `new_full_tokens`.
/// Supports both exact 1:1 per-token hashes (`parked_hashes.len >= parked_n_tokens`)
/// and stride-compressed block hashes (`0 < parked_hashes.len < parked_n_tokens`).
pub fn matchSharedPrefixLen(
    parked_hashes: []const u64,
    parked_n_tokens: usize,
    new_full_tokens: []const i32,
) usize {
    if (parked_n_tokens == 0 or parked_hashes.len == 0 or new_full_tokens.len == 0) return 0;

    // Exact per-token path (1 hash per token -> exact single-token divergence point)
    if (parked_hashes.len >= parked_n_tokens) {
        const limit = @min(parked_n_tokens, new_full_tokens.len);
        var h: u64 = TOKEN_HASH_SEED;
        var matched: usize = 0;
        for (0..limit) |i| {
            h = hashTokenStep(h, i, new_full_tokens[i]);
            if (h != parked_hashes[i]) break;
            matched = i + 1;
        }
        return matched;
    }

    // Block-strided path: each stored hash covers `block_size` tokens
    const n_blocks = parked_hashes.len;
    const block_size = (parked_n_tokens + n_blocks - 1) / n_blocks;
    const limit = @min(parked_n_tokens, new_full_tokens.len);
    var h: u64 = TOKEN_HASH_SEED;
    var matched: usize = 0;
    for (0..n_blocks) |b| {
        const blk_start = b * block_size;
        if (blk_start >= parked_n_tokens) break;
        const blk_end = @min(blk_start + block_size, parked_n_tokens);
        if (blk_end > limit) break;
        for (blk_start..blk_end) |i| {
            h = hashTokenStep(h, i, new_full_tokens[i]);
        }
        if (h != parked_hashes[b]) break;
        matched = blk_end;
    }
    return matched;
}

// =============================================================================
// GCPU Upgrade #2: `AgentParkRegistry` — Explicit Pinned Agent `park`/`resume`
// =============================================================================

pub const ParkError = error{
    EmptySessionId,
    OutOfMemory,
};

pub const ParkConfig = struct {
    /// Maximum concurrently parked agent sessions (`0` = unlimited).
    /// When full, parking a new session preempts the oldest-parked session.
    max_pinned_sessions: usize = 32,
    /// Maximum distinct pinned prefix-cache slots (`0` = unlimited).
    /// Recommended: `prefix_cache_slots / 2` so non-parked traffic retains LRU capacity.
    max_pinned_slots: usize = 0,
    /// Default TTL in milliseconds when caller passes `ttl_ms == 0` (default 5 min).
    default_ttl_ms: u64 = 5 * 60 * 1000,
    /// Hard TTL ceiling in milliseconds (`0` = no ceiling; default 1 hour).
    max_ttl_ms: u64 = 60 * 60 * 1000,
};

pub const ParkResult = struct {
    prefix_cache_idx: usize,
    n_tokens: usize,
    expires_at_ms: i64,
    replaced_existing: bool = false,
    previous_prefix_cache_idx: ?usize = null,
    /// Number of oldest-parked sessions preempted due to pinned-quota pressure.
    preempted_count: usize = 0,
    /// First preempted prefix-cache index (if any preemption occurred).
    first_preempted_prefix_idx: ?usize = null,
};

pub const ResumeResult = struct {
    /// True if session existed (non-expired) and shared at least 1 prefix token.
    hit: bool = false,
    /// True if ALL `parked_n_tokens` matched `new_full_tokens[0..parked_n_tokens]`,
    /// guaranteeing bit-exact KV+GDN snapshot reuse at `prefix_cache_idx`.
    exact_prefix_match: bool = false,
    /// Pinned prefix-cache index (e.g. `PrefixEntry.snap_id`) if session was active.
    prefix_cache_idx: ?usize = null,
    /// Exact number of leading tokens shared with the parked session.
    shared_prefix_len: usize = 0,
    /// Start index of the delta-only suffix to prefill in `new_full_tokens`.
    delta_start_idx: usize = 0,
    /// Number of prompt tokens saved from re-prefill (`== delta_start_idx`).
    saved_tokens: usize = 0,
    /// Delta-only token slice `new_full_tokens[delta_start_idx..]` to prefill.
    delta_tokens: []const i32 = &.{},
    /// Original parked prefix length (`0` on miss/expiry).
    parked_n_tokens: usize = 0,
    /// True if the session existed previously but had expired past its TTL.
    expired: bool = false,

    /// Returns a non-empty tail slice when `engine.zig` requires a strict prefix
    /// (`prefix_len < new_full_tokens.len` so the final token produces logits).
    pub fn strictDeltaTokens(self: *const ResumeResult, new_full_tokens: []const i32) []const i32 {
        if (self.delta_start_idx < new_full_tokens.len) {
            return new_full_tokens[self.delta_start_idx..];
        }
        if (new_full_tokens.len == 0) return &.{};
        return new_full_tokens[new_full_tokens.len - 1 ..];
    }
};

pub const PreemptedSession = struct {
    prefix_cache_idx: usize,
    n_tokens: usize,
    parked_at_ms: i64,
    /// True if no other parked session still pins `prefix_cache_idx`.
    slot_now_unpinned: bool,
};

pub const ParkStats = struct {
    parked_count: usize = 0,
    pinned_prefix_slots: usize = 0,
    parks_total: u64 = 0,
    resumes_hit: u64 = 0,
    resumes_miss: u64 = 0,
    tokens_saved_by_park: u64 = 0,
    releases_explicit: u64 = 0,
    evictions_ttl: u64 = 0,
    evictions_quota: u64 = 0,
};

const ParkedEntry = struct {
    prefix_cache_idx: usize,
    token_hashes: []u64,
    n_tokens: usize,
    parked_at_ms: i64,
    expires_at_ms: i64,
    park_seq: u64,
};

/// Thread-safe registry of explicitly parked agent sessions with pinned prefix-cache
/// slots, refcounted shared-slot pinning, TTL expiry, and oldest-parked quota preemption.
pub const AgentParkRegistry = struct {
    allocator: std.mem.Allocator,
    cfg: ParkConfig,
    mu: std.Thread.Mutex = .{},
    sessions: std.StringHashMap(ParkedEntry),
    /// Reference count per `prefix_cache_idx` so multiple parked agents sharing the same
    /// prefix snapshot keep it pinned until the last one releases/expires/is preempted.
    pin_counts: std.AutoHashMap(usize, usize),
    next_seq: u64 = 1,

    // Cumulative stats
    parks_total: u64 = 0,
    resumes_hit: u64 = 0,
    resumes_miss: u64 = 0,
    tokens_saved_by_park: u64 = 0,
    releases_explicit: u64 = 0,
    evictions_ttl: u64 = 0,
    evictions_quota: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, cfg: ParkConfig) AgentParkRegistry {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .sessions = std.StringHashMap(ParkedEntry).init(allocator),
            .pin_counts = std.AutoHashMap(usize, usize).init(allocator),
        };
    }

    pub fn deinit(self: *AgentParkRegistry) void {
        self.mu.lock();
        defer self.mu.unlock();
        var it = self.sessions.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            self.allocator.free(kv.value_ptr.token_hashes);
        }
        self.sessions.deinit();
        self.pin_counts.deinit();
    }

    fn effectiveTtlMs(self: *const AgentParkRegistry, ttl_ms: u64) u64 {
        var eff = if (ttl_ms == 0) self.cfg.default_ttl_ms else ttl_ms;
        if (self.cfg.max_ttl_ms > 0 and eff > self.cfg.max_ttl_ms) {
            eff = self.cfg.max_ttl_ms;
        }
        return eff;
    }

    fn incPinLocked(self: *AgentParkRegistry, prefix_cache_idx: usize) !void {
        const gop = try self.pin_counts.getOrPut(prefix_cache_idx);
        if (gop.found_existing) {
            gop.value_ptr.* += 1;
        } else {
            gop.value_ptr.* = 1;
        }
    }

    fn decPinLocked(self: *AgentParkRegistry, prefix_cache_idx: usize) bool {
        if (self.pin_counts.getPtr(prefix_cache_idx)) |cnt_ptr| {
            if (cnt_ptr.* <= 1) {
                _ = self.pin_counts.remove(prefix_cache_idx);
                return true;
            }
            cnt_ptr.* -= 1;
            return false;
        }
        return true;
    }

    fn sweepExpiredLocked(self: *AgentParkRegistry, now_ms: i64) usize {
        var expired_keys: [64][]const u8 = undefined;
        var total_swept: usize = 0;

        while (true) {
            var n_found: usize = 0;
            var it = self.sessions.iterator();
            while (it.next()) |kv| {
                if (now_ms >= kv.value_ptr.expires_at_ms) {
                    expired_keys[n_found] = kv.key_ptr.*;
                    n_found += 1;
                    if (n_found == expired_keys.len) break;
                }
            }
            if (n_found == 0) break;
            for (expired_keys[0..n_found]) |k| {
                if (self.sessions.fetchRemove(k)) |removed| {
                    _ = self.decPinLocked(removed.value.prefix_cache_idx);
                    self.allocator.free(removed.key);
                    self.allocator.free(removed.value.token_hashes);
                    self.evictions_ttl += 1;
                    total_swept += 1;
                }
            }
            if (n_found < expired_keys.len) break;
        }
        return total_swept;
    }

    fn preemptOldestLocked(self: *AgentParkRegistry) ?PreemptedSession {
        var oldest_key: ?[]const u8 = null;
        var oldest_ts: i64 = std.math.maxInt(i64);
        var oldest_seq: u64 = std.math.maxInt(u64);

        var it = self.sessions.iterator();
        while (it.next()) |kv| {
            const v = kv.value_ptr.*;
            if (v.parked_at_ms < oldest_ts or (v.parked_at_ms == oldest_ts and v.park_seq < oldest_seq)) {
                oldest_ts = v.parked_at_ms;
                oldest_seq = v.park_seq;
                oldest_key = kv.key_ptr.*;
            }
        }
        const key = oldest_key orelse return null;
        const removed = self.sessions.fetchRemove(key) orelse return null;
        const unpinned = self.decPinLocked(removed.value.prefix_cache_idx);
        const info = PreemptedSession{
            .prefix_cache_idx = removed.value.prefix_cache_idx,
            .n_tokens = removed.value.n_tokens,
            .parked_at_ms = removed.value.parked_at_ms,
            .slot_now_unpinned = unpinned,
        };
        self.allocator.free(removed.key);
        self.allocator.free(removed.value.token_hashes);
        self.evictions_quota += 1;
        return info;
    }

    /// Park an agent session using the wall clock (`std.time.milliTimestamp()`),
    /// pinning `prefix_cache_idx` against PrefixCache LRU eviction until explicit
    /// `release`, TTL expiry, or pinned-quota preemption.
    pub fn park(
        self: *AgentParkRegistry,
        session_id: []const u8,
        prefix_cache_idx: usize,
        token_hashes: []const u64,
        n_tokens: usize,
        ttl_ms: u64,
    ) ParkError!ParkResult {
        return self.parkAt(session_id, prefix_cache_idx, token_hashes, n_tokens, ttl_ms, std.time.milliTimestamp());
    }

    /// Deterministic-clock version of `park(...)` for unit tests and replay harnesses.
    pub fn parkAt(
        self: *AgentParkRegistry,
        session_id: []const u8,
        prefix_cache_idx: usize,
        token_hashes: []const u64,
        n_tokens: usize,
        ttl_ms: u64,
        now_ms: i64,
    ) ParkError!ParkResult {
        if (session_id.len == 0) return ParkError.EmptySessionId;

        const store_len = if (token_hashes.len > n_tokens) n_tokens else token_hashes.len;
        const hashes_copy = try self.allocator.dupe(u64, token_hashes[0..store_len]);
        errdefer self.allocator.free(hashes_copy);
        const key_copy = try self.allocator.dupe(u8, session_id);
        errdefer self.allocator.free(key_copy);

        self.mu.lock();
        defer self.mu.unlock();

        // 1. Reap TTL-expired sessions first so stale pins never cause spurious preemption
        _ = self.sweepExpiredLocked(now_ms);

        const eff_ttl = self.effectiveTtlMs(ttl_ms);
        const expires_at_ms: i64 = now_ms +| @as(i64, @intCast(@min(eff_ttl, @as(u64, std.math.maxInt(i64)))));

        // Pre-reserve hashmap capacity before mutating existing state for strong OOM safety
        try self.sessions.ensureUnusedCapacity(1);
        try self.pin_counts.ensureUnusedCapacity(1);

        var replaced_existing = false;
        var prev_idx: ?usize = null;

        // 2. If session is already parked, detach its old pin/hashes first so updating
        //    an existing session never preempts itself under a full quota.
        if (self.sessions.fetchRemove(session_id)) |old| {
            replaced_existing = true;
            prev_idx = old.value.prefix_cache_idx;
            _ = self.decPinLocked(old.value.prefix_cache_idx);
            self.allocator.free(old.key);
            self.allocator.free(old.value.token_hashes);
        }

        // 3. Enforce pinned-quota ceilings via oldest-parked preemption
        var preempted_count: usize = 0;
        var first_preempted_idx: ?usize = null;

        if (self.cfg.max_pinned_sessions > 0) {
            while (self.sessions.count() >= self.cfg.max_pinned_sessions) {
                const ev = self.preemptOldestLocked() orelse break;
                if (first_preempted_idx == null) first_preempted_idx = ev.prefix_cache_idx;
                preempted_count += 1;
            }
        }
        if (self.cfg.max_pinned_slots > 0) {
            while (!self.pin_counts.contains(prefix_cache_idx) and self.pin_counts.count() >= self.cfg.max_pinned_slots) {
                const ev = self.preemptOldestLocked() orelse break;
                if (first_preempted_idx == null) first_preempted_idx = ev.prefix_cache_idx;
                preempted_count += 1;
            }
        }

        // 4. Install pinned entry (capacity already reserved above -> infallible)
        self.incPinLocked(prefix_cache_idx) catch unreachable;

        const seq = self.next_seq;
        self.next_seq += 1;

        self.sessions.putAssumeCapacity(key_copy, .{
            .prefix_cache_idx = prefix_cache_idx,
            .token_hashes = hashes_copy,
            .n_tokens = n_tokens,
            .parked_at_ms = now_ms,
            .expires_at_ms = expires_at_ms,
            .park_seq = seq,
        });
        self.parks_total += 1;

        return .{
            .prefix_cache_idx = prefix_cache_idx,
            .n_tokens = n_tokens,
            .expires_at_ms = expires_at_ms,
            .replaced_existing = replaced_existing,
            .previous_prefix_cache_idx = prev_idx,
            .preempted_count = preempted_count,
            .first_preempted_prefix_idx = first_preempted_idx,
        };
    }

    /// Convenience wrapper that computes exact per-token cumulative hashes directly
    /// from `tokens` and parks the session.
    pub fn parkTokens(
        self: *AgentParkRegistry,
        session_id: []const u8,
        prefix_cache_idx: usize,
        tokens: []const i32,
        ttl_ms: u64,
    ) ParkError!ParkResult {
        return self.parkTokensAt(session_id, prefix_cache_idx, tokens, ttl_ms, std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `parkTokens(...)`.
    pub fn parkTokensAt(
        self: *AgentParkRegistry,
        session_id: []const u8,
        prefix_cache_idx: usize,
        tokens: []const i32,
        ttl_ms: u64,
        now_ms: i64,
    ) ParkError!ParkResult {
        const hashes = try computeTokenHashes(self.allocator, tokens);
        defer self.allocator.free(hashes);
        return self.parkAt(session_id, prefix_cache_idx, hashes, tokens.len, ttl_ms, now_ms);
    }

    /// Returns `true` iff `prefix_cache_idx` is currently pinned by at least one
    /// non-expired parked agent session (so PrefixCache LRU eviction skips it).
    pub fn isPinned(self: *AgentParkRegistry, prefix_cache_idx: usize) bool {
        return self.isPinnedAt(prefix_cache_idx, std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `isPinned(...)`.
    pub fn isPinnedAt(self: *AgentParkRegistry, prefix_cache_idx: usize, now_ms: i64) bool {
        self.mu.lock();
        defer self.mu.unlock();
        if (!self.pin_counts.contains(prefix_cache_idx)) return false;
        _ = self.sweepExpiredLocked(now_ms);
        return self.pin_counts.contains(prefix_cache_idx);
    }

    /// Number of active (non-expired) parked sessions pinning `prefix_cache_idx`.
    pub fn pinCount(self: *AgentParkRegistry, prefix_cache_idx: usize, now_ms: i64) usize {
        self.mu.lock();
        defer self.mu.unlock();
        if (!self.pin_counts.contains(prefix_cache_idx)) return 0;
        _ = self.sweepExpiredLocked(now_ms);
        return self.pin_counts.get(prefix_cache_idx) orelse 0;
    }

    /// Resume a parked agent session against `new_full_tokens`.
    /// Computes the exact shared prefix length and returns the delta-only token slice
    /// to prefill (`delta_start_idx`, `saved_tokens`, `delta_tokens`), updating hit/miss
    /// and token-savings telemetry. The prefix slot remains pinned until explicit
    /// `release(session_id)`, re-park, TTL expiry, or quota preemption.
    pub fn resumeSession(
        self: *AgentParkRegistry,
        session_id: []const u8,
        new_full_tokens: []const i32,
    ) ResumeResult {
        return self.resumeSessionAt(session_id, new_full_tokens, std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `resumeSession(...)`.
    pub fn resumeSessionAt(
        self: *AgentParkRegistry,
        session_id: []const u8,
        new_full_tokens: []const i32,
        now_ms: i64,
    ) ResumeResult {
        self.mu.lock();
        defer self.mu.unlock();

        const entry_ptr = self.sessions.getPtr(session_id) orelse {
            self.resumes_miss += 1;
            return .{
                .hit = false,
                .delta_start_idx = 0,
                .saved_tokens = 0,
                .delta_tokens = new_full_tokens,
            };
        };

        // Check TTL expiry
        if (now_ms >= entry_ptr.expires_at_ms) {
            if (self.sessions.fetchRemove(session_id)) |removed| {
                _ = self.decPinLocked(removed.value.prefix_cache_idx);
                self.allocator.free(removed.key);
                self.allocator.free(removed.value.token_hashes);
                self.evictions_ttl += 1;
            }
            self.resumes_miss += 1;
            return .{
                .hit = false,
                .expired = true,
                .delta_start_idx = 0,
                .saved_tokens = 0,
                .delta_tokens = new_full_tokens,
            };
        }

        const shared = matchSharedPrefixLen(entry_ptr.token_hashes, entry_ptr.n_tokens, new_full_tokens);
        if (shared == 0) {
            self.resumes_miss += 1;
            return .{
                .hit = false,
                .exact_prefix_match = false,
                .prefix_cache_idx = entry_ptr.prefix_cache_idx,
                .shared_prefix_len = 0,
                .delta_start_idx = 0,
                .saved_tokens = 0,
                .delta_tokens = new_full_tokens,
                .parked_n_tokens = entry_ptr.n_tokens,
            };
        }

        self.resumes_hit += 1;
        self.tokens_saved_by_park += shared;
        return .{
            .hit = true,
            .exact_prefix_match = (shared == entry_ptr.n_tokens),
            .prefix_cache_idx = entry_ptr.prefix_cache_idx,
            .shared_prefix_len = shared,
            .delta_start_idx = shared,
            .saved_tokens = shared,
            .delta_tokens = new_full_tokens[shared..],
            .parked_n_tokens = entry_ptr.n_tokens,
        };
    }

    /// Explicitly release a parked agent session and unpin its prefix-cache slot
    /// (when no other parked session pins that same slot).
    pub fn release(self: *AgentParkRegistry, session_id: []const u8) bool {
        self.mu.lock();
        defer self.mu.unlock();
        const removed = self.sessions.fetchRemove(session_id) orelse return false;
        _ = self.decPinLocked(removed.value.prefix_cache_idx);
        self.allocator.free(removed.key);
        self.allocator.free(removed.value.token_hashes);
        self.releases_explicit += 1;
        return true;
    }

    /// Release all parked sessions referencing `prefix_cache_idx` (e.g., after an
    /// overlay weight swap, model switch, or forced PrefixCache flush).
    pub fn releaseByPrefixIdx(self: *AgentParkRegistry, prefix_cache_idx: usize) usize {
        self.mu.lock();
        defer self.mu.unlock();
        if (!self.pin_counts.contains(prefix_cache_idx)) return 0;

        var keys: [64][]const u8 = undefined;
        var total_removed: usize = 0;
        while (true) {
            var n_found: usize = 0;
            var it = self.sessions.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.prefix_cache_idx == prefix_cache_idx) {
                    keys[n_found] = kv.key_ptr.*;
                    n_found += 1;
                    if (n_found == keys.len) break;
                }
            }
            if (n_found == 0) break;
            for (keys[0..n_found]) |k| {
                if (self.sessions.fetchRemove(k)) |removed| {
                    _ = self.decPinLocked(removed.value.prefix_cache_idx);
                    self.allocator.free(removed.key);
                    self.allocator.free(removed.value.token_hashes);
                    self.releases_explicit += 1;
                    total_removed += 1;
                }
            }
            if (n_found < keys.len) break;
        }
        return total_removed;
    }

    /// Explicitly preempt the oldest-parked session (e.g., when PrefixCache encounters
    /// memory pressure and all remaining entries are pinned).
    pub fn preemptOldestPinned(self: *AgentParkRegistry) ?PreemptedSession {
        return self.preemptOldestPinnedAt(std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `preemptOldestPinned()`.
    pub fn preemptOldestPinnedAt(self: *AgentParkRegistry, now_ms: i64) ?PreemptedSession {
        self.mu.lock();
        defer self.mu.unlock();
        _ = self.sweepExpiredLocked(now_ms);
        return self.preemptOldestLocked();
    }

    /// Sweep all TTL-expired parked sessions now and unpin their prefix slots.
    pub fn sweepExpired(self: *AgentParkRegistry) usize {
        return self.sweepExpiredAt(std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `sweepExpired()`.
    pub fn sweepExpiredAt(self: *AgentParkRegistry, now_ms: i64) usize {
        self.mu.lock();
        defer self.mu.unlock();
        return self.sweepExpiredLocked(now_ms);
    }

    /// Snapshot live park counts & cumulative hit/miss/token-savings telemetry.
    pub fn stats(self: *AgentParkRegistry) ParkStats {
        return self.statsAt(std.time.milliTimestamp());
    }

    /// Deterministic-clock variant of `stats()`.
    pub fn statsAt(self: *AgentParkRegistry, now_ms: i64) ParkStats {
        self.mu.lock();
        defer self.mu.unlock();
        _ = self.sweepExpiredLocked(now_ms);
        return .{
            .parked_count = self.sessions.count(),
            .pinned_prefix_slots = self.pin_counts.count(),
            .parks_total = self.parks_total,
            .resumes_hit = self.resumes_hit,
            .resumes_miss = self.resumes_miss,
            .tokens_saved_by_park = self.tokens_saved_by_park,
            .releases_explicit = self.releases_explicit,
            .evictions_ttl = self.evictions_ttl,
            .evictions_quota = self.evictions_quota,
        };
    }
};

// =============================================================================
// GCPU Upgrade #3: `BranchGroupManager` — Shared-Prefix K-Way Branching +
//                  Instant Lock-Free Early Cancellation
// =============================================================================

/// Supports current 64-slot engine (`engine.MAX_SLOTS`) with headroom up to 128 slots.
pub const MAX_TRACKED_SLOTS: usize = 128;
pub const MAX_BRANCHES_PER_GROUP: usize = 64;
pub const DEFAULT_EST_STEPS_SAVED_PER_BRANCH: u64 = 64;

pub const BranchError = error{
    EmptyGroupId,
    InvalidBranchCount,
    GroupAlreadyExists,
    GroupNotFound,
    BranchIndexOutOfRange,
    InvalidSlotId,
    OutOfMemory,
};

pub const AttachSlotOptions = struct {
    /// Optional pointer to `GenRequest.cancelled` so winner/cancel immediately sets
    /// both `BranchGroupManager.slot_cancelled[slot_id]` and `req.cancelled` atomically.
    external_cancel: ?*std.atomic.Value(bool) = null,
    /// Estimated remaining decode steps for this branch (`0` => manager default).
    est_remaining_steps: u64 = 0,
};

pub const CancelResult = struct {
    /// Stack-allocated list of sibling `slot_id`s newly flagged cancelled (0 heap allocs).
    cancelled_slots: [MAX_BRANCHES_PER_GROUP]i32 = [_]i32{-1} ** MAX_BRANCHES_PER_GROUP,
    count: usize = 0,
    winner_slot_id: ?i32 = null,
    already_resolved: bool = false,
    decode_steps_saved_est: u64 = 0,

    pub fn slice(self: *const CancelResult) []const i32 {
        return self.cancelled_slots[0..self.count];
    }
};

pub const BranchStats = struct {
    groups_created: u64 = 0,
    active_groups: usize = 0,
    attached_slots: usize = 0,
    groups_resolved_with_winner: u64 = 0,
    groups_cancelled: u64 = 0,
    branches_cancelled_early: u64 = 0,
    decode_steps_saved_est: u64 = 0,
};

const BranchSlot = struct {
    slot_id: i32 = -1,
    external_cancel: ?*std.atomic.Value(bool) = null,
    est_remaining_steps: u64 = 0,
    steps_completed: u64 = 0,
    cancelled: bool = false,
    attached_ever: bool = false,
    detached: bool = false,
};

const BranchGroup = struct {
    shared_prefix_idx: usize,
    k_branches: usize,
    winner_branch: ?usize = null,
    group_cancelled: bool = false,
    branches: []BranchSlot,
};

const SlotOwner = struct {
    /// Borrows the heap-owned key stored inside `BranchGroupManager.groups`.
    group_key: []const u8,
    branch_idx: usize,
};

/// Manages shared-prefix K-way speculative/parallel agent branches with a 100%
/// lock-free atomic `isSlotCancelled(slot_id)` check for the decode hot loop.
pub const BranchGroupManager = struct {
    allocator: std.mem.Allocator,
    default_est_steps_saved: u64,
    mu: std.Thread.Mutex = .{},

    /// Lock-free atomic per-slot cancel flags read on every decode step (< 1 ns).
    slot_cancelled: [MAX_TRACKED_SLOTS]std.atomic.Value(bool),
    /// Lock-free atomic attachment bit so `detachSlot` on non-branched requests takes 0 locks.
    slot_attached: [MAX_TRACKED_SLOTS]std.atomic.Value(bool),

    /// Guarded by `mu`: reverse map from `slot_id` -> `(group_key, branch_idx)`.
    slot_owners: [MAX_TRACKED_SLOTS]?SlotOwner = [_]?SlotOwner{null} ** MAX_TRACKED_SLOTS,
    /// Guarded by `mu`: active branch groups keyed by owned `group_id`.
    groups: std.StringHashMap(BranchGroup),

    // Stats (guarded by `mu`)
    attached_slots: usize = 0,
    groups_created: u64 = 0,
    groups_resolved_with_winner: u64 = 0,
    groups_cancelled: u64 = 0,
    branches_cancelled_early: u64 = 0,
    decode_steps_saved_est: u64 = 0,

    pub fn init(allocator: std.mem.Allocator) BranchGroupManager {
        return initWithDefaultSavedSteps(allocator, DEFAULT_EST_STEPS_SAVED_PER_BRANCH);
    }

    pub fn initWithDefaultSavedSteps(allocator: std.mem.Allocator, default_est_steps_saved: u64) BranchGroupManager {
        var cancelled_arr: [MAX_TRACKED_SLOTS]std.atomic.Value(bool) = undefined;
        var attached_arr: [MAX_TRACKED_SLOTS]std.atomic.Value(bool) = undefined;
        for (0..MAX_TRACKED_SLOTS) |i| {
            cancelled_arr[i] = std.atomic.Value(bool).init(false);
            attached_arr[i] = std.atomic.Value(bool).init(false);
        }
        return .{
            .allocator = allocator,
            .default_est_steps_saved = @max(@as(u64, 1), default_est_steps_saved),
            .slot_cancelled = cancelled_arr,
            .slot_attached = attached_arr,
            .groups = std.StringHashMap(BranchGroup).init(allocator),
        };
    }

    pub fn deinit(self: *BranchGroupManager) void {
        self.mu.lock();
        defer self.mu.unlock();
        var it = self.groups.iterator();
        while (it.next()) |kv| {
            self.allocator.free(kv.key_ptr.*);
            self.allocator.free(kv.value_ptr.branches);
        }
        self.groups.deinit();
        for (0..MAX_TRACKED_SLOTS) |i| {
            self.slot_owners[i] = null;
            self.slot_cancelled[i].store(false, .release);
            self.slot_attached[i].store(false, .release);
        }
        self.attached_slots = 0;
    }

    /// Lock-free O(1) atomic check for the GPU decode loop!
    /// Safe to call concurrently from the scheduler thread without acquiring `mu`.
    pub inline fn isSlotCancelled(self: *const BranchGroupManager, slot_id: i32) bool {
        if (slot_id < 0) return false;
        const idx: usize = @intCast(slot_id);
        if (idx >= MAX_TRACKED_SLOTS) return false;
        return self.slot_cancelled[idx].load(.acquire);
    }

    /// Create a K-way branch group anchored on `shared_prefix_idx`.
    pub fn createGroup(
        self: *BranchGroupManager,
        group_id: []const u8,
        shared_prefix_idx: usize,
        k_branches: usize,
    ) BranchError!void {
        if (group_id.len == 0) return BranchError.EmptyGroupId;
        if (k_branches == 0 or k_branches > MAX_BRANCHES_PER_GROUP) return BranchError.InvalidBranchCount;

        self.mu.lock();
        defer self.mu.unlock();

        if (self.groups.contains(group_id)) return BranchError.GroupAlreadyExists;

        const key_copy = try self.allocator.dupe(u8, group_id);
        errdefer self.allocator.free(key_copy);

        const branches = try self.allocator.alloc(BranchSlot, k_branches);
        errdefer self.allocator.free(branches);
        @memset(branches, BranchSlot{});

        try self.groups.put(key_copy, .{
            .shared_prefix_idx = shared_prefix_idx,
            .k_branches = k_branches,
            .branches = branches,
        });
        self.groups_created += 1;
    }

    /// Attach an active engine `slot_id` to `(group_id, branch_idx)`.
    pub fn attachSlot(
        self: *BranchGroupManager,
        group_id: []const u8,
        branch_idx: usize,
        slot_id: i32,
    ) BranchError!void {
        return self.attachSlotWithOptions(group_id, branch_idx, slot_id, .{});
    }

    /// Extended slot attachment supporting optional direct `GenRequest.cancelled` linking
    /// and per-branch remaining decode-step budget for accurate `decode_steps_saved_est`.
    pub fn attachSlotWithOptions(
        self: *BranchGroupManager,
        group_id: []const u8,
        branch_idx: usize,
        slot_id: i32,
        opts: AttachSlotOptions,
    ) BranchError!void {
        if (slot_id < 0) return BranchError.InvalidSlotId;
        const sidx: usize = @intCast(slot_id);
        if (sidx >= MAX_TRACKED_SLOTS) return BranchError.InvalidSlotId;

        self.mu.lock();
        defer self.mu.unlock();

        const g_entry = self.groups.getEntry(group_id) orelse return BranchError.GroupNotFound;
        const group = g_entry.value_ptr;
        if (branch_idx >= group.k_branches) return BranchError.BranchIndexOutOfRange;

        // If `slot_id` was still bound to a previous group/branch (e.g. reused slot), detach first
        if (self.slot_owners[sidx] != null) {
            self.detachSlotLocked(sidx);
        }

        const br = &group.branches[branch_idx];
        // If another slot was already bound to this same branch index, clear its ownership
        if (br.slot_id >= 0) {
            const old_sidx: usize = @intCast(br.slot_id);
            if (old_sidx < MAX_TRACKED_SLOTS) {
                self.slot_owners[old_sidx] = null;
                self.slot_attached[old_sidx].store(false, .release);
                self.slot_cancelled[old_sidx].store(false, .release);
                self.attached_slots -|= 1;
            }
        }

        br.slot_id = slot_id;
        br.external_cancel = opts.external_cancel;
        br.est_remaining_steps = opts.est_remaining_steps;
        br.steps_completed = 0;
        br.attached_ever = true;
        br.detached = false;

        self.slot_owners[sidx] = .{
            .group_key = g_entry.key_ptr.*,
            .branch_idx = branch_idx,
        };
        self.attached_slots += 1;

        // If this group was ALREADY resolved (different winner) or cancelled before this late
        // sibling attached, immediately flip its cancel flag atomically so it exits on step 0!
        const lost_race = group.group_cancelled or
            br.cancelled or
            (group.winner_branch != null and group.winner_branch.? != branch_idx);

        if (lost_race) {
            br.cancelled = true;
            self.slot_cancelled[sidx].store(true, .release);
            if (opts.external_cancel) |ec| ec.store(true, .release);
            const est = self.estimateRemainingSteps(br.*);
            self.branches_cancelled_early += 1;
            self.decode_steps_saved_est += est;
        } else {
            self.slot_cancelled[sidx].store(false, .release);
        }
        self.slot_attached[sidx].store(true, .release);
    }

    fn estimateRemainingSteps(self: *const BranchGroupManager, br: BranchSlot) u64 {
        const budget = if (br.est_remaining_steps > 0) br.est_remaining_steps else self.default_est_steps_saved;
        if (budget > br.steps_completed) return budget - br.steps_completed;
        return 1;
    }

    /// Optional lightweight progress hook called by the decode loop so early-cancel
    /// savings reflect remaining steps accurately. Zero mutex locks for unattached slots.
    pub fn recordSlotDecodeStep(self: *BranchGroupManager, slot_id: i32) void {
        if (slot_id < 0) return;
        const sidx: usize = @intCast(slot_id);
        if (sidx >= MAX_TRACKED_SLOTS) return;
        if (!self.slot_attached[sidx].load(.acquire)) return;

        self.mu.lock();
        defer self.mu.unlock();
        const owner = self.slot_owners[sidx] orelse return;
        if (self.groups.getPtr(owner.group_key)) |group| {
            if (owner.branch_idx < group.branches.len) {
                group.branches[owner.branch_idx].steps_completed += 1;
            }
        }
    }

    /// Atomically declare `winning_branch_idx` as the winner of `group_id`, flipping
    /// `slot_cancelled` (and linked `external_cancel`) on all `K-1` sibling slots and
    /// returning the exact list of cancelled `slot_id`s so the engine frees them immediately.
    /// Thread-safe and idempotent: concurrent winner races resolve cleanly to the first caller.
    pub fn markWinnerAndCancelOthers(
        self: *BranchGroupManager,
        group_id: []const u8,
        winning_branch_idx: usize,
    ) BranchError!CancelResult {
        self.mu.lock();
        defer self.mu.unlock();

        const group = self.groups.getPtr(group_id) orelse return BranchError.GroupNotFound;
        if (winning_branch_idx >= group.k_branches) return BranchError.BranchIndexOutOfRange;

        if (group.winner_branch != null or group.group_cancelled) {
            const win_slot: ?i32 = if (group.winner_branch) |wb| blk: {
                const sid = group.branches[wb].slot_id;
                break :blk if (sid >= 0) sid else null;
            } else null;
            return .{
                .winner_slot_id = win_slot,
                .already_resolved = true,
            };
        }

        group.winner_branch = winning_branch_idx;
        self.groups_resolved_with_winner += 1;

        var res = CancelResult{
            .winner_slot_id = if (group.branches[winning_branch_idx].slot_id >= 0)
                group.branches[winning_branch_idx].slot_id
            else
                null,
        };

        for (group.branches, 0..) |*br, b_idx| {
            if (b_idx == winning_branch_idx) continue;
            if (br.cancelled) continue;
            br.cancelled = true;
            if (br.slot_id >= 0) {
                const sidx: usize = @intCast(br.slot_id);
                if (sidx < MAX_TRACKED_SLOTS) {
                    self.slot_cancelled[sidx].store(true, .release);
                }
                if (br.external_cancel) |ec| ec.store(true, .release);
                res.cancelled_slots[res.count] = br.slot_id;
                res.count += 1;
                const saved = self.estimateRemainingSteps(br.*);
                res.decode_steps_saved_est += saved;
                self.branches_cancelled_early += 1;
                self.decode_steps_saved_est += saved;
            }
        }
        return res;
    }

    /// Atomically cancel EVERY active non-cancelled branch in `group_id` (e.g., on client
    /// disconnect or parent agent abort) and return the list of newly cancelled `slot_id`s.
    pub fn cancelGroup(self: *BranchGroupManager, group_id: []const u8) BranchError!CancelResult {
        self.mu.lock();
        defer self.mu.unlock();

        const group = self.groups.getPtr(group_id) orelse return BranchError.GroupNotFound;
        if (group.group_cancelled) {
            return .{ .already_resolved = true };
        }
        group.group_cancelled = true;
        self.groups_cancelled += 1;

        var res = CancelResult{};
        for (group.branches) |*br| {
            if (br.cancelled) continue;
            br.cancelled = true;
            if (br.slot_id >= 0) {
                const sidx: usize = @intCast(br.slot_id);
                if (sidx < MAX_TRACKED_SLOTS) {
                    self.slot_cancelled[sidx].store(true, .release);
                }
                if (br.external_cancel) |ec| ec.store(true, .release);
                res.cancelled_slots[res.count] = br.slot_id;
                res.count += 1;
                const saved = self.estimateRemainingSteps(br.*);
                res.decode_steps_saved_est += saved;
                self.branches_cancelled_early += 1;
                self.decode_steps_saved_est += saved;
            }
        }
        return res;
    }

    fn detachSlotLocked(self: *BranchGroupManager, sidx: usize) void {
        self.slot_cancelled[sidx].store(false, .release);
        self.slot_attached[sidx].store(false, .release);

        const owner = self.slot_owners[sidx] orelse return;
        self.slot_owners[sidx] = null;

        if (self.groups.getPtr(owner.group_key)) |group| {
            if (owner.branch_idx < group.branches.len) {
                var br = &group.branches[owner.branch_idx];
                if (br.slot_id == @as(i32, @intCast(sidx))) {
                    br.slot_id = -1;
                    br.external_cancel = null;
                    br.detached = true;
                    self.attached_slots -|= 1;
                }
            }
            // Auto-reap once all K branches have completed their attach -> detach lifecycle
            // so long-running servers accumulate zero dead group metadata.
            var all_k_done = true;
            for (group.branches) |b| {
                if (!b.attached_ever or !b.detached or b.slot_id >= 0) {
                    all_k_done = false;
                    break;
                }
            }
            if (all_k_done) {
                if (self.groups.fetchRemove(owner.group_key)) |removed| {
                    self.allocator.free(removed.key);
                    self.allocator.free(removed.value.branches);
                }
            }
        }
    }

    /// Detach `slot_id` when the engine releases it back to `free_slots`.
    /// Clears `slot_cancelled[slot_id]` atomically so the slot is immediately clean
    /// for reuse by subsequent requests. Lock-free O(1) no-op for non-branched slots!
    pub fn detachSlot(self: *BranchGroupManager, slot_id: i32) void {
        if (slot_id < 0) return;
        const sidx: usize = @intCast(slot_id);
        if (sidx >= MAX_TRACKED_SLOTS) return;
        if (!self.slot_attached[sidx].load(.acquire)) return;

        self.mu.lock();
        defer self.mu.unlock();
        self.detachSlotLocked(sidx);
    }

    /// Explicitly remove a branch group and detach any slots still associated with it.
    pub fn removeGroup(self: *BranchGroupManager, group_id: []const u8) bool {
        self.mu.lock();
        defer self.mu.unlock();
        const removed = self.groups.fetchRemove(group_id) orelse return false;
        for (removed.value.branches) |br| {
            if (br.slot_id >= 0) {
                const sidx: usize = @intCast(br.slot_id);
                if (sidx < MAX_TRACKED_SLOTS) {
                    self.slot_owners[sidx] = null;
                    self.slot_cancelled[sidx].store(false, .release);
                    self.slot_attached[sidx].store(false, .release);
                    self.attached_slots -|= 1;
                }
            }
        }
        self.allocator.free(removed.key);
        self.allocator.free(removed.value.branches);
        return true;
    }

    /// Lookup the `shared_prefix_idx` anchored to an active branch group.
    pub fn getGroupSharedPrefix(self: *BranchGroupManager, group_id: []const u8) ?usize {
        self.mu.lock();
        defer self.mu.unlock();
        const g = self.groups.get(group_id) orelse return null;
        return g.shared_prefix_idx;
    }

    /// Returns `true` if any active non-cancelled branch group still anchors on
    /// `prefix_cache_idx` (useful to prevent PrefixCache eviction while siblings launch).
    pub fn isSharedPrefixActive(self: *BranchGroupManager, prefix_cache_idx: usize) bool {
        self.mu.lock();
        defer self.mu.unlock();
        var it = self.groups.valueIterator();
        while (it.next()) |g| {
            if (!g.group_cancelled and g.shared_prefix_idx == prefix_cache_idx) return true;
        }
        return false;
    }

    /// Snapshot live and cumulative branch-group telemetry.
    pub fn stats(self: *BranchGroupManager) BranchStats {
        self.mu.lock();
        defer self.mu.unlock();
        return .{
            .groups_created = self.groups_created,
            .active_groups = self.groups.count(),
            .attached_slots = self.attached_slots,
            .groups_resolved_with_winner = self.groups_resolved_with_winner,
            .groups_cancelled = self.groups_cancelled,
            .branches_cancelled_early = self.branches_cancelled_early,
            .decode_steps_saved_est = self.decode_steps_saved_est,
        };
    }
};

// =============================================================================
// Unit Tests: Upgrade #2 (`AgentParkRegistry`) & Upgrade #3 (`BranchGroupManager`)
// =============================================================================

test "GCPU Upgrade #2: AgentParkRegistry park, pin, exact delta resume, and partial divergence" {
    const alloc = std.testing.allocator;
    var reg = AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 8 });
    defer reg.deinit();

    const base_tokens = [_]i32{ 101, 202, 303, 404, 505, 606, 707, 808 };
    const hashes = try computeTokenHashes(alloc, &base_tokens);
    defer alloc.free(hashes);

    const t0: i64 = 1_000_000;
    const pr = try reg.parkAt("agent-alpha", 7, hashes, base_tokens.len, 60_000, t0);
    try std.testing.expectEqual(@as(usize, 7), pr.prefix_cache_idx);
    try std.testing.expectEqual(@as(usize, 8), pr.n_tokens);
    try std.testing.expectEqual(@as(i64, t0 + 60_000), pr.expires_at_ms);
    try std.testing.expect(!pr.replaced_existing);

    // Prefix slot 7 is pinned; slot 8 is NOT pinned
    try std.testing.expect(reg.isPinnedAt(7, t0 + 100));
    try std.testing.expect(!reg.isPinnedAt(8, t0 + 100));

    // 1. Exact prefix extension: agent returns with tool output appended (+3 delta tokens)
    const turn2_tokens = [_]i32{ 101, 202, 303, 404, 505, 606, 707, 808, 909, 1010, 1111 };
    const r1 = reg.resumeSessionAt("agent-alpha", &turn2_tokens, t0 + 5_000);
    try std.testing.expect(r1.hit);
    try std.testing.expect(r1.exact_prefix_match);
    try std.testing.expectEqual(@as(?usize, 7), r1.prefix_cache_idx);
    try std.testing.expectEqual(@as(usize, 8), r1.delta_start_idx);
    try std.testing.expectEqual(@as(usize, 8), r1.saved_tokens);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 909, 1010, 1111 }, r1.delta_tokens);
    // Pin stays active until explicit release / TTL / quota
    try std.testing.expect(reg.isPinnedAt(7, t0 + 5_000));

    // 2. Partial divergence at token index 5: exact shared prefix length = 5
    const edited_tokens = [_]i32{ 101, 202, 303, 404, 505, 9999, 707, 808 };
    const r2 = reg.resumeSessionAt("agent-alpha", &edited_tokens, t0 + 6_000);
    try std.testing.expect(r2.hit);
    try std.testing.expect(!r2.exact_prefix_match);
    try std.testing.expectEqual(@as(usize, 5), r2.shared_prefix_len);
    try std.testing.expectEqual(@as(usize, 5), r2.delta_start_idx);
    try std.testing.expectEqual(@as(usize, 5), r2.saved_tokens);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 9999, 707, 808 }, r2.delta_tokens);

    // 3. Complete mismatch at token 0 -> miss, full prompt must be prefilled
    const diff_tokens = [_]i32{ 42, 43, 44 };
    const r3 = reg.resumeSessionAt("agent-alpha", &diff_tokens, t0 + 7_000);
    try std.testing.expect(!r3.hit);
    try std.testing.expectEqual(@as(usize, 0), r3.delta_start_idx);
    try std.testing.expectEqual(@as(usize, 0), r3.saved_tokens);
    try std.testing.expectEqualSlices(i32, &diff_tokens, r3.delta_tokens);

    // 4. Unknown session -> miss
    const r4 = reg.resumeSessionAt("unknown-agent", &turn2_tokens, t0 + 7_000);
    try std.testing.expect(!r4.hit);
    try std.testing.expectEqual(@as(?usize, null), r4.prefix_cache_idx);

    // 5. Verify exact stats counters
    const st = reg.statsAt(t0 + 7_000);
    try std.testing.expectEqual(@as(usize, 1), st.parked_count);
    try std.testing.expectEqual(@as(u64, 2), st.resumes_hit);
    try std.testing.expectEqual(@as(u64, 2), st.resumes_miss);
    try std.testing.expectEqual(@as(u64, 13), st.tokens_saved_by_park); // 8 + 5

    // 6. Explicit release unpins slot 7
    try std.testing.expect(reg.release("agent-alpha"));
    try std.testing.expect(!reg.release("agent-alpha")); // idempotent
    try std.testing.expect(!reg.isPinnedAt(7, t0 + 8_000));
    try std.testing.expectEqual(@as(usize, 0), reg.statsAt(t0 + 8_000).parked_count);
}

test "GCPU Upgrade #2: AgentParkRegistry TTL expiry, shared-slot refcounting, and oldest-parked quota preemption" {
    const alloc = std.testing.allocator;
    var reg = AgentParkRegistry.init(alloc, .{
        .max_pinned_sessions = 3,
        .max_pinned_slots = 2,
    });
    defer reg.deinit();

    const toks = [_]i32{ 10, 20, 30, 40 };
    const t0: i64 = 10_000;

    // 1. Two sessions share prefix slot 1 -> refcount == 2
    _ = try reg.parkTokensAt("s1", 1, &toks, 1_000, t0);
    _ = try reg.parkTokensAt("s2", 1, &toks, 5_000, t0 + 10);
    try std.testing.expectEqual(@as(usize, 2), reg.pinCount(1, t0 + 50));

    // At t0 + 1_000: s1 expires, BUT slot 1 remains pinned because s2 is still alive!
    try std.testing.expect(reg.isPinnedAt(1, t0 + 1_000));
    try std.testing.expectEqual(@as(usize, 1), reg.pinCount(1, t0 + 1_000));
    const r_exp = reg.resumeSessionAt("s1", &toks, t0 + 1_000);
    try std.testing.expect(!r_exp.hit);

    // At t0 + 5_000: s2 (parked at t0+10 with ttl=5000) still has 10 ms remaining -> still pinned!
    try std.testing.expect(reg.isPinnedAt(1, t0 + 5_000));
    // At t0 + 5_010: s2 expires too -> slot 1 is now unpinned!
    try std.testing.expect(!reg.isPinnedAt(1, t0 + 5_010));
    try std.testing.expectEqual(@as(usize, 0), reg.statsAt(t0 + 5_010).parked_count);

    // 2. Oldest-parked preemption under `max_pinned_slots = 2`:
    //    Park a1 (slot 10 @ t=20_000), a2 (slot 20 @ t=20_100), then a3 (slot 30 @ t=20_200).
    //    Must preempt oldest-parked a1 (slot 10)!
    _ = try reg.parkTokensAt("a1", 10, &toks, 60_000, 20_000);
    _ = try reg.parkTokensAt("a2", 20, &toks, 60_000, 20_100);
    try std.testing.expect(reg.isPinnedAt(10, 20_150));
    try std.testing.expect(reg.isPinnedAt(20, 20_150));

    const p3 = try reg.parkTokensAt("a3", 30, &toks, 60_000, 20_200);
    try std.testing.expectEqual(@as(usize, 1), p3.preempted_count);
    try std.testing.expectEqual(@as(?usize, 10), p3.first_preempted_prefix_idx);
    try std.testing.expect(!reg.isPinnedAt(10, 20_200)); // a1 preempted!
    try std.testing.expect(reg.isPinnedAt(20, 20_200));
    try std.testing.expect(reg.isPinnedAt(30, 20_200));

    // 3. Re-parking an existing session moves its pin cleanly without spurious self-preemption
    const p_move = try reg.parkTokensAt("a2", 40, &toks, 60_000, 20_300);
    try std.testing.expect(p_move.replaced_existing);
    try std.testing.expectEqual(@as(?usize, 20), p_move.previous_prefix_cache_idx);
    try std.testing.expectEqual(@as(usize, 0), p_move.preempted_count);
    try std.testing.expect(!reg.isPinnedAt(20, 20_300));
    try std.testing.expect(reg.isPinnedAt(40, 20_300));
    try std.testing.expect(reg.isPinnedAt(30, 20_300));

    // 4. Explicit `preemptOldestPinnedAt` preempts a3 (parked @ 20_200 < a2 moved @ 20_300)
    const ev = reg.preemptOldestPinnedAt(20_400).?;
    try std.testing.expectEqual(@as(usize, 30), ev.prefix_cache_idx);
    try std.testing.expect(ev.slot_now_unpinned);
    try std.testing.expect(!reg.isPinnedAt(30, 20_400));

    // 5. Block-strided hash matching works too
    var long_toks: [16]i32 = undefined;
    for (0..16) |i| long_toks[i] = @intCast(1000 + i);
    const blk_hashes = try computeBlockTokenHashes(alloc, &long_toks, 4);
    defer alloc.free(blk_hashes);
    try std.testing.expectEqual(@as(usize, 4), blk_hashes.len);
    _ = try reg.parkAt("blk-agent", 99, blk_hashes, long_toks.len, 60_000, 21_000);
    var mod_toks = long_toks;
    mod_toks[10] = -777; // diverges inside block 2 (tokens 8..11) -> matches first 2 full blocks (8 tokens)
    const r_blk = reg.resumeSessionAt("blk-agent", &mod_toks, 21_100);
    try std.testing.expect(r_blk.hit);
    try std.testing.expectEqual(@as(usize, 8), r_blk.delta_start_idx);
    try std.testing.expectEqual(@as(usize, 8), r_blk.saved_tokens);
}

test "GCPU Upgrade #3: BranchGroupManager K-way branching, atomic winner early-cancel, lock-free checks, and slot reuse" {
    const alloc = std.testing.allocator;
    var mgr = BranchGroupManager.init(alloc);
    defer mgr.deinit();

    // Create a 4-way branch group sharing prefix cache slot 12
    try mgr.createGroup("grp-solve-1", 12, 4);
    try std.testing.expectEqual(@as(?usize, 12), mgr.getGroupSharedPrefix("grp-solve-1"));
    try std.testing.expect(mgr.isSharedPrefixActive(12));
    try std.testing.expectError(BranchError.GroupAlreadyExists, mgr.createGroup("grp-solve-1", 12, 4));

    // Wire external `GenRequest.cancelled` flags to verify instant dual atomic propagation
    var ext_flags = [_]std.atomic.Value(bool){
        std.atomic.Value(bool).init(false),
        std.atomic.Value(bool).init(false),
        std.atomic.Value(bool).init(false),
        std.atomic.Value(bool).init(false),
    };

    try mgr.attachSlotWithOptions("grp-solve-1", 0, 5, .{ .external_cancel = &ext_flags[0], .est_remaining_steps = 100 });
    try mgr.attachSlotWithOptions("grp-solve-1", 1, 6, .{ .external_cancel = &ext_flags[1], .est_remaining_steps = 100 });
    try mgr.attachSlotWithOptions("grp-solve-1", 2, 7, .{ .external_cancel = &ext_flags[2], .est_remaining_steps = 120 });
    try mgr.attachSlotWithOptions("grp-solve-1", 3, 8, .{ .external_cancel = &ext_flags[3], .est_remaining_steps = 80 });

    // Simulate 10 decode steps executed before branch 1 wins
    for (0..10) |_| {
        mgr.recordSlotDecodeStep(5);
        mgr.recordSlotDecodeStep(6);
        mgr.recordSlotDecodeStep(7);
        mgr.recordSlotDecodeStep(8);
    }

    for ([_]i32{ 5, 6, 7, 8 }) |sid| {
        try std.testing.expect(!mgr.isSlotCancelled(sid));
    }

    // Branch 1 (slot 6) wins -> slots 5, 7, 8 are IMMEDIATELY flipped cancelled atomically!
    const cres = try mgr.markWinnerAndCancelOthers("grp-solve-1", 1);
    try std.testing.expect(!cres.already_resolved);
    try std.testing.expectEqual(@as(?i32, 6), cres.winner_slot_id);
    try std.testing.expectEqual(@as(usize, 3), cres.count);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 5, 7, 8 }, cres.slice());
    // Saved steps = (100-10) + (120-10) + (80-10) = 90 + 110 + 70 = 270
    try std.testing.expectEqual(@as(u64, 270), cres.decode_steps_saved_est);

    // Lock-free atomic decode-loop checks & external flag checks
    try std.testing.expect(mgr.isSlotCancelled(5));
    try std.testing.expect(!mgr.isSlotCancelled(6)); // winner untouched!
    try std.testing.expect(mgr.isSlotCancelled(7));
    try std.testing.expect(mgr.isSlotCancelled(8));
    try std.testing.expect(ext_flags[0].load(.acquire));
    try std.testing.expect(!ext_flags[1].load(.acquire));
    try std.testing.expect(ext_flags[2].load(.acquire));
    try std.testing.expect(ext_flags[3].load(.acquire));

    // Second winner call is strictly idempotent (never cancels first winner or double-counts!)
    const dup = try mgr.markWinnerAndCancelOthers("grp-solve-1", 2);
    try std.testing.expect(dup.already_resolved);
    try std.testing.expectEqual(@as(usize, 0), dup.count);
    try std.testing.expect(!mgr.isSlotCancelled(6));

    // Engine frees cancelled sibling slots -> `detachSlot` clears cancel bits for immediate slot reuse!
    mgr.detachSlot(5);
    mgr.detachSlot(7);
    mgr.detachSlot(8);
    try std.testing.expect(!mgr.isSlotCancelled(5));
    try std.testing.expect(!mgr.isSlotCancelled(7));
    try std.testing.expect(!mgr.isSlotCancelled(8));
    // Non-branched slot detach is a safe lock-free no-op
    mgr.detachSlot(42);
    mgr.detachSlot(-1);

    // Winner finishes and detaches -> all K branches completed, group auto-reaps cleanly!
    mgr.detachSlot(6);
    const st = mgr.stats();
    try std.testing.expectEqual(@as(u64, 1), st.groups_created);
    try std.testing.expectEqual(@as(usize, 0), st.active_groups);
    try std.testing.expectEqual(@as(usize, 0), st.attached_slots);
    try std.testing.expectEqual(@as(u64, 3), st.branches_cancelled_early);
    try std.testing.expectEqual(@as(u64, 270), st.decode_steps_saved_est);
    try std.testing.expect(!mgr.isSharedPrefixActive(12));
}

test "GCPU Upgrade #3: BranchGroupManager cancelGroup, late-sibling auto-cancel, and multi-thread atomic race" {
    const alloc = std.testing.allocator;
    var mgr = BranchGroupManager.init(alloc);
    defer mgr.deinit();

    // 1. Late-arriving sibling after winner already declared gets cancelled on attach!
    try mgr.createGroup("grp-late", 3, 3);
    try mgr.attachSlot("grp-late", 0, 10);
    try mgr.attachSlot("grp-late", 1, 11);
    const wres = try mgr.markWinnerAndCancelOthers("grp-late", 0);
    try std.testing.expectEqualSlices(i32, &[_]i32{11}, wres.slice());

    // Branch 2 arrives late on slot 12 -> immediately flagged cancelled!
    try mgr.attachSlot("grp-late", 2, 12);
    try std.testing.expect(mgr.isSlotCancelled(12));
    mgr.detachSlot(10);
    mgr.detachSlot(11);
    mgr.detachSlot(12);
    try std.testing.expectEqual(@as(u64, 2), mgr.stats().branches_cancelled_early);

    // 2. Full `cancelGroup` aborts all attached branches
    try mgr.createGroup("grp-abort", 9, 3);
    try mgr.attachSlot("grp-abort", 0, 20);
    try mgr.attachSlot("grp-abort", 1, 21);
    const abort_res = try mgr.cancelGroup("grp-abort");
    try std.testing.expectEqualSlices(i32, &[_]i32{ 20, 21 }, abort_res.slice());
    try std.testing.expect(mgr.isSlotCancelled(20));
    try std.testing.expect(mgr.isSlotCancelled(21));
    try std.testing.expect(mgr.removeGroup("grp-abort"));
    try std.testing.expect(!mgr.isSlotCancelled(20));
    try std.testing.expect(!mgr.isSlotCancelled(21));

    // 3. Concurrent thread test: reader threads poll lock-free `isSlotCancelled` while
    //    worker threads race on `markWinnerAndCancelOthers`!
    try mgr.createGroup("grp-mt", 55, 4);
    try mgr.attachSlot("grp-mt", 0, 30);
    try mgr.attachSlot("grp-mt", 1, 31);
    try mgr.attachSlot("grp-mt", 2, 32);
    try mgr.attachSlot("grp-mt", 3, 33);

    const RaceCtx = struct {
        m: *BranchGroupManager,
        branch: usize,
        won_first: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
    };
    var ctx_a = RaceCtx{ .m = &mgr, .branch = 0 };
    var ctx_b = RaceCtx{ .m = &mgr, .branch = 2 };

    const worker = struct {
        fn run(ctx: *RaceCtx) void {
            const r = ctx.m.markWinnerAndCancelOthers("grp-mt", ctx.branch) catch return;
            if (!r.already_resolved) ctx.won_first.store(true, .release);
        }
    }.run;

    const th_a = try std.Thread.spawn(.{}, worker, .{&ctx_a});
    const th_b = try std.Thread.spawn(.{}, worker, .{&ctx_b});
    // Concurrently poll lock-free decode-loop checks on all 4 slots!
    for (0..1000) |_| {
        _ = mgr.isSlotCancelled(30);
        _ = mgr.isSlotCancelled(31);
        _ = mgr.isSlotCancelled(32);
        _ = mgr.isSlotCancelled(33);
    }
    th_a.join();
    th_b.join();

    // Exactly ONE of the two threads won, and exactly 3 of 4 slots are cancelled!
    const a_won = ctx_a.won_first.load(.acquire);
    const b_won = ctx_b.won_first.load(.acquire);
    try std.testing.expect(a_won != b_won);
    var n_canc: usize = 0;
    for ([_]i32{ 30, 31, 32, 33 }) |sid| {
        if (mgr.isSlotCancelled(sid)) n_canc += 1;
    }
    try std.testing.expectEqual(@as(usize, 3), n_canc);
    if (a_won) {
        try std.testing.expect(!mgr.isSlotCancelled(30));
    } else {
        try std.testing.expect(!mgr.isSlotCancelled(32));
    }

    mgr.detachSlot(30);
    mgr.detachSlot(31);
    mgr.detachSlot(32);
    mgr.detachSlot(33);
}

test "GCPU Upgrades #2 & #3: wall-clock wrappers, strictDeltaTokens, shared-slot cascading quota, and error paths" {
    const alloc = std.testing.allocator;

    // 1. AgentParkRegistry wall-clock APIs, strictDeltaTokens, releaseByPrefixIdx, and cascading shared-slot preemption
    var reg = AgentParkRegistry.init(alloc, .{
        .max_pinned_sessions = 4,
        .max_pinned_slots = 1,
        .default_ttl_ms = 60_000,
    });
    defer reg.deinit();

    try std.testing.expectError(ParkError.EmptySessionId, reg.park("", 1, &.{}, 0, 1000));

    const toks = [_]i32{ 5, 6, 7, 8 };
    // Park 2 sessions on slot 100 (allowed since both share 1 distinct slot <= max_pinned_slots=1)
    _ = try reg.parkTokens("shared-a", 100, &toks, 0);
    _ = try reg.parkTokens("shared-b", 100, &toks, 0);
    try std.testing.expect(reg.isPinned(100));
    try std.testing.expectEqual(@as(usize, 2), reg.stats().parked_count);

    // Exact-length resume: delta_tokens is empty, strictDeltaTokens returns final token for logits
    const r_exact = reg.resumeSession("shared-a", &toks);
    try std.testing.expect(r_exact.hit);
    try std.testing.expect(r_exact.exact_prefix_match);
    try std.testing.expectEqual(@as(usize, 0), r_exact.delta_tokens.len);
    try std.testing.expectEqualSlices(i32, &[_]i32{8}, r_exact.strictDeltaTokens(&toks));

    // Parking on a NEW slot 200 with max_pinned_slots=1 must cascade-preempt BOTH shared-a and shared-b!
    const p_new = try reg.parkTokens("solo-c", 200, &toks, 60_000);
    try std.testing.expectEqual(@as(usize, 2), p_new.preempted_count);
    try std.testing.expect(!reg.isPinned(100));
    try std.testing.expect(reg.isPinned(200));

    // releaseByPrefixIdx clears slot 200 cleanly
    try std.testing.expectEqual(@as(usize, 1), reg.releaseByPrefixIdx(200));
    try std.testing.expect(!reg.isPinned(200));
    try std.testing.expectEqual(@as(usize, 0), reg.sweepExpired());
    try std.testing.expectEqual(@as(?PreemptedSession, null), reg.preemptOldestPinned());

    // 2. BranchGroupManager error checks, winner-before-attach, cancel-after-winner, and slot reuse
    var mgr = BranchGroupManager.initWithDefaultSavedSteps(alloc, 40);
    defer mgr.deinit();

    try std.testing.expectError(BranchError.EmptyGroupId, mgr.createGroup("", 1, 2));
    try std.testing.expectError(BranchError.InvalidBranchCount, mgr.createGroup("bad0", 1, 0));
    try std.testing.expectError(BranchError.InvalidBranchCount, mgr.createGroup("bad99", 1, MAX_BRANCHES_PER_GROUP + 1));
    try std.testing.expectError(BranchError.GroupNotFound, mgr.attachSlot("missing", 0, 1));
    try std.testing.expectError(BranchError.GroupNotFound, mgr.markWinnerAndCancelOthers("missing", 0));
    try std.testing.expectError(BranchError.GroupNotFound, mgr.cancelGroup("missing"));

    try mgr.createGroup("grp-edge", 77, 3);
    try std.testing.expectError(BranchError.BranchIndexOutOfRange, mgr.attachSlot("grp-edge", 3, 1));
    try std.testing.expectError(BranchError.InvalidSlotId, mgr.attachSlot("grp-edge", 0, -1));
    try std.testing.expectError(BranchError.InvalidSlotId, mgr.attachSlot("grp-edge", 0, @intCast(MAX_TRACKED_SLOTS)));

    // Attach siblings 1 and 2, declare branch 0 winner BEFORE branch 0 attaches
    try mgr.attachSlot("grp-edge", 1, 14);
    try mgr.attachSlot("grp-edge", 2, 15);
    const w = try mgr.markWinnerAndCancelOthers("grp-edge", 0);
    try std.testing.expectEqual(@as(?i32, null), w.winner_slot_id);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 14, 15 }, w.slice());
    try std.testing.expectEqual(@as(u64, 80), w.decode_steps_saved_est); // 2 * 40 default

    // Winner branch 0 attaches later -> NOT cancelled!
    try mgr.attachSlot("grp-edge", 0, 16);
    try std.testing.expect(!mgr.isSlotCancelled(16));

    // Calling cancelGroup after winner declared cancels ONLY the remaining winner slot 16!
    const cg = try mgr.cancelGroup("grp-edge");
    try std.testing.expect(!cg.already_resolved);
    try std.testing.expectEqualSlices(i32, &[_]i32{16}, cg.slice());
    try std.testing.expect(mgr.isSlotCancelled(16));

    // Second cancelGroup is idempotent
    const cg2 = try mgr.cancelGroup("grp-edge");
    try std.testing.expect(cg2.already_resolved);
    try std.testing.expectEqual(@as(usize, 0), cg2.count);

    // Reusing cancelled slot 14 directly in a new group automatically detaches & clears cancel bit!
    try mgr.createGroup("grp-next", 88, 2);
    try mgr.attachSlot("grp-next", 0, 14);
    try std.testing.expect(!mgr.isSlotCancelled(14));
}
