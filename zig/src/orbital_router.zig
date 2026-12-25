// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// orbital_router.zig — Smart Session / Encoder / Tier Router
//
// Pure-std (+ batch_affinity.zig) routing state machine sitting in front of
// single-node or TP>=2 workers. Enforces:
//   1. Hard :8085 lossless vs :8086 Superluminal firewall (ORBS + tier_commit_hash)
//   2. Sticky `orbital_session_id` lease ownership (keeps .orb1/.orb2 NVMe local)
//   3. Hot-KV vs cold-ORB1 latency cost model (queue vs reload vs transfer)
//   4. ORB2 `active_vit_hash` routing (triggers `fallback_compressed` on mismatch)
//   5. Domain/team affinity tie-breaking via `batch_affinity.zig` (0.0 KL)
//   6. Monotonic epoch fencing against split-brain writers (409 Conflict)
//
// Standalone module; does not alter existing server binaries until wired.
// =============================================================================

const std = @import("std");
const batch_affinity = @import("batch_affinity.zig");

pub const ORBITAL_TIER_MAGIC: u32 = 0x4F524253; // "ORBS" (:8086 Superluminal ONLY)
pub const MAX_WORKERS: usize = 64;
pub const MAX_SESSION_ID_LEN: usize = 48;

pub const Tier = enum(u8) {
    lossless_8085 = 0,
    superluminal_8086 = 1,
};

pub const WorkerHealth = struct {
    worker_id: u32,
    tier: Tier,
    healthy: bool = true,
    tier_magic: u32 = 0,
    tier_commit_hash: u64 = 0,
    tp_size: u16 = 1,
    active_vit_hash: u64 = 0,
    queue_depth_ms: f32 = 0.0,
    free_nvme_bytes: u64 = 0,
    est_prefix_reload_ms: f32 = 40.0,
    est_orb1_transfer_ms: f32 = 800.0,
    domain_sig: u64 = 0,
    team_hash: u64 = 0,
};

pub const SessionLease = struct {
    session_id_buf: [MAX_SESSION_ID_LEN]u8 = [_]u8{0} ** MAX_SESSION_ID_LEN,
    session_id_len: u8 = 0,
    owner_worker_id: u32 = 0,
    epoch: u64 = 1,
    last_token_pos: u64 = 0,
    active_vit_hash: u64 = 0,
    replica_mask: u64 = 0, // bit i set => worker index i holds a verified WAL replica
    last_touched_seq: u64 = 0,

    pub fn sessionId(self: *const SessionLease) []const u8 {
        return self.session_id_buf[0..self.session_id_len];
    }
};

pub const RouteRequest = struct {
    tier: Tier,
    expected_tier_commit_hash: u64 = 0,
    is_orbital_path: bool = false,
    orbital_session_id: ?[]const u8 = null,
    active_vit_hash: u64 = 0,
    require_orb2_splice: bool = false,
    domain_sig: u64 = 0,
    team_hash: u64 = 0,
    client_epoch: ?u64 = null,
};

pub const RouteDecision = struct {
    worker_id: u32,
    epoch: u64,
    fallback_compressed: bool = false,
    migrated: bool = false,
    created_lease: bool = false,
    est_cost_ms: f32 = 0.0,
    affinity_bits: u8 = 0,
};

pub const RouteError = error{
    OrbitalForbiddenOnLossless,
    InvalidSessionId,
    NoEligibleWorker,
    StaleEpoch,
    StaleEncoderHash,
    LeaseTableFull,
};

pub const RouterConfig = struct {
    owner_queue_spillover_ms: f32 = 1500.0,
    replica_reload_penalty_ms: f32 = 60.0,
    stale_vit_penalty_ms: f32 = 5000.0,
    affinity_bonus_ms_per_bit: f32 = 0.25,
    same_team_bonus_ms: f32 = 6.0,
    max_leases: usize = 4096,
};

fn validateSessionId(id: []const u8) bool {
    if (id.len == 0 or id.len > MAX_SESSION_ID_LEN) return false;
    for (id) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-')) return false;
    }
    return true;
}

inline fn overlapBits(a: u64, b: u64) u8 {
    return @intCast(@popCount(~(a ^ b)));
}

pub const OrbitalRouter = struct {
    allocator: std.mem.Allocator,
    cfg: RouterConfig = .{},
    workers: []const WorkerHealth,
    leases: std.StringHashMapUnmanaged(SessionLease) = .{},
    max_leases: usize = 4096,
    touch_seq: u64 = 0,

    pub fn init(allocator: std.mem.Allocator, workers: []const WorkerHealth, cfg: RouterConfig) OrbitalRouter {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .workers = workers,
            .max_leases = cfg.max_leases,
        };
    }

    pub fn deinit(self: *OrbitalRouter) void {
        var it = self.leases.keyIterator();
        while (it.next()) |k| self.allocator.free(k.*);
        self.leases.deinit(self.allocator);
    }

    fn workerEligibleForRequest(self: *const OrbitalRouter, w: WorkerHealth, req: RouteRequest) bool {
        _ = self;
        if (!w.healthy) return false;
        if (w.tier != req.tier) return false;
        if (req.tier == .superluminal_8086) {
            if (w.tier_magic != ORBITAL_TIER_MAGIC) return false;
            if (req.expected_tier_commit_hash != 0 and w.tier_commit_hash != req.expected_tier_commit_hash) {
                return false;
            }
        }
        return true;
    }

    fn findWorkerIndex(self: *const OrbitalRouter, worker_id: u32) ?usize {
        for (self.workers, 0..) |w, i| {
            if (w.worker_id == worker_id) return i;
        }
        return null;
    }

    fn isReplica(lease: SessionLease, worker_idx: usize) bool {
        if (worker_idx >= 64) return false;
        return ((lease.replica_mask >> @intCast(worker_idx)) & 1) != 0;
    }

    /// Register or update a verified WAL replica bit for failover routing.
    pub fn markReplica(self: *OrbitalRouter, session_id: []const u8, worker_id: u32) !void {
        const idx = self.findWorkerIndex(worker_id) orelse return error.NoEligibleWorker;
        if (idx >= 64) return;
        const gop = self.leases.getPtr(session_id) orelse return;
        gop.replica_mask |= (@as(u64, 1) << @intCast(idx));
    }

    /// Enforce monotonic epoch fencing on mutating session operations.
    pub fn validateWriteEpoch(self: *const OrbitalRouter, session_id: []const u8, epoch: u64) RouteError!void {
        const lease = self.leases.getPtr(session_id) orelse return;
        if (epoch < lease.epoch) return error.StaleEpoch;
    }

    fn nextTouchSeq(self: *OrbitalRouter) u64 {
        self.touch_seq +%= 1;
        if (self.touch_seq == 0) self.touch_seq = 1;
        return self.touch_seq;
    }

    /// Removes an existing session lease and frees its key. Returns `true` if removed.
    pub fn removeLease(self: *OrbitalRouter, session_id: []const u8) bool {
        if (self.leases.fetchRemove(session_id)) |kv| {
            self.allocator.free(kv.key);
            return true;
        }
        return false;
    }

    /// Evicts the least-recently-touched lease whenever the lease table is at capacity
    /// (`leases.count() >= effectiveMaxLeases()`) so the lease table cannot be DoS-locked.
    pub fn evictOldestLeaseIfFull(self: *OrbitalRouter) void {
        const cap = @min(self.max_leases, self.cfg.max_leases);
        if (cap == 0) return;
        while (self.leases.count() >= cap) {
            var oldest_key: ?[]const u8 = null;
            var oldest_seq: u64 = std.math.maxInt(u64);
            var it = self.leases.iterator();
            while (it.next()) |entry| {
                if (oldest_key == null or entry.value_ptr.last_touched_seq < oldest_seq) {
                    oldest_seq = entry.value_ptr.last_touched_seq;
                    oldest_key = entry.key_ptr.*;
                }
            }
            const k = oldest_key orelse break;
            _ = self.removeLease(k);
        }
    }

    /// Rolls back a brand-new lease (`epoch == expected_epoch`) if upstream rejects the request.
    pub fn rollbackNewLease(self: *OrbitalRouter, session_id: []const u8, expected_epoch: u64) bool {
        const lease = self.leases.getPtr(session_id) orelse return false;
        if (lease.epoch != expected_epoch) return false;
        return self.removeLease(session_id);
    }

    fn upsertLease(self: *OrbitalRouter, session_id: []const u8, owner_worker_id: u32, vit_hash: u64) !struct { lease: SessionLease, created: bool } {
        if (self.leases.getPtr(session_id)) |existing| {
            if (existing.owner_worker_id != owner_worker_id) {
                existing.owner_worker_id = owner_worker_id;
                existing.epoch +%= 1;
                if (existing.epoch == 0) existing.epoch = 1;
            }
            if (vit_hash != 0) existing.active_vit_hash = vit_hash;
            existing.last_touched_seq = self.nextTouchSeq();
            return .{ .lease = existing.*, .created = false };
        }
        const cap = @min(self.max_leases, self.cfg.max_leases);
        if (cap == 0) return error.LeaseTableFull;
        self.evictOldestLeaseIfFull();
        if (self.leases.count() >= cap) return error.LeaseTableFull;
        const key_dup = try self.allocator.dupe(u8, session_id);
        errdefer self.allocator.free(key_dup);
        var lease = SessionLease{
            .session_id_len = @intCast(session_id.len),
            .owner_worker_id = owner_worker_id,
            .epoch = 1,
            .active_vit_hash = vit_hash,
            .last_touched_seq = self.nextTouchSeq(),
        };
        @memcpy(lease.session_id_buf[0..session_id.len], session_id);
        if (self.findWorkerIndex(owner_worker_id)) |idx| {
            if (idx < 64) lease.replica_mask = (@as(u64, 1) << @intCast(idx));
        }
        try self.leases.put(self.allocator, key_dup, lease);
        return .{ .lease = lease, .created = true };
    }

    /// Promote a healthy standby replica after owner loss, strictly incrementing epoch.
    /// Validates `active_vit_hash` + `require_orb2_splice` compatibility BEFORE mutating
    /// `lease.owner_worker_id` or incrementing `lease.epoch` so rejected stale failovers
    /// never corrupt leases or burn epochs.
    pub fn failoverSession(
        self: *OrbitalRouter,
        session_id: []const u8,
        expected_tier_commit_hash: u64,
        active_vit_hash: u64,
        require_orb2_splice: bool,
    ) RouteError!RouteDecision {
        const lease = self.leases.getPtr(session_id) orelse return error.InvalidSessionId;
        const want_vit_hash: u64 = if (active_vit_hash != 0) active_vit_hash else lease.active_vit_hash;
        var saw_eligible_replica = false;
        var best_idx: ?usize = null;
        var best_cost: f32 = std.math.inf(f32);
        var best_vit_ok: bool = false;
        for (self.workers, 0..) |w, i| {
            if (w.worker_id == lease.owner_worker_id) continue;
            if (!self.workerEligibleForRequest(w, .{
                .tier = .superluminal_8086,
                .expected_tier_commit_hash = expected_tier_commit_hash,
                .is_orbital_path = true,
                .orbital_session_id = session_id,
                .active_vit_hash = want_vit_hash,
            })) continue;
            if (!isReplica(lease.*, i)) continue;
            saw_eligible_replica = true;
            const w_vit_ok = (want_vit_hash == 0) or (w.active_vit_hash == want_vit_hash);
            if (require_orb2_splice and !w_vit_ok) continue;
            const vit_penalty: f32 = if (want_vit_hash != 0 and !w_vit_ok) self.cfg.stale_vit_penalty_ms else 0.0;
            const cost = w.queue_depth_ms + w.est_prefix_reload_ms + self.cfg.replica_reload_penalty_ms + vit_penalty;
            if (cost < best_cost) {
                best_cost = cost;
                best_idx = i;
                best_vit_ok = w_vit_ok;
            }
        }
        const bi = best_idx orelse {
            if (require_orb2_splice and saw_eligible_replica) return error.StaleEncoderHash;
            return error.NoEligibleWorker;
        };
        const chosen = self.workers[bi];
        lease.owner_worker_id = chosen.worker_id;
        lease.epoch +%= 1;
        if (lease.epoch == 0) lease.epoch = 1;
        lease.last_touched_seq = self.nextTouchSeq();
        return .{
            .worker_id = chosen.worker_id,
            .epoch = lease.epoch,
            .fallback_compressed = (want_vit_hash != 0 and !best_vit_ok),
            .migrated = true,
            .est_cost_ms = best_cost,
        };
    }

    pub fn route(self: *OrbitalRouter, req: RouteRequest) RouteError!RouteDecision {
        const has_orbital = req.is_orbital_path or (req.orbital_session_id != null);

        // Policy 1: hard lossless firewall (defense in depth alongside backend 403).
        if (req.tier == .lossless_8085 and has_orbital) {
            return error.OrbitalForbiddenOnLossless;
        }
        if (req.orbital_session_id) |sid| {
            if (!validateSessionId(sid)) return error.InvalidSessionId;
            if (req.client_epoch) |ep| try self.validateWriteEpoch(sid, ep);
        }

        // Existing sticky lease path (Policies 2, 3, 4, 6).
        if (req.orbital_session_id) |sid| {
            if (self.leases.getPtr(sid)) |lease| {
                const owner_idx_opt = self.findWorkerIndex(lease.owner_worker_id);
                const owner_ok = if (owner_idx_opt) |oi|
                    self.workerEligibleForRequest(self.workers[oi], req)
                else
                    false;

                if (owner_ok) {
                    const owner = self.workers[owner_idx_opt.?];
                    const owner_vit_ok = (req.active_vit_hash == 0) or (owner.active_vit_hash == req.active_vit_hash);
                    const need_spillover = owner.queue_depth_ms >= self.cfg.owner_queue_spillover_ms;

                    // Keep sticky unless overloaded and a verified replica is strictly cheaper,
                    // OR caller demands a matching encoder hash and a replica matches it.
                    if (!need_spillover and (owner_vit_ok or !req.require_orb2_splice)) {
                        lease.last_touched_seq = self.nextTouchSeq();
                        return .{
                            .worker_id = owner.worker_id,
                            .epoch = lease.epoch,
                            .fallback_compressed = (req.active_vit_hash != 0 and !owner_vit_ok),
                            .migrated = false,
                            .est_cost_ms = owner.queue_depth_ms,
                        };
                    }

                    // Search eligible verified replica.
                    var best_idx: ?usize = null;
                    var best_cost: f32 = if (need_spillover and owner_vit_ok)
                        owner.queue_depth_ms
                    else
                        std.math.inf(f32);
                    for (self.workers, 0..) |w, i| {
                        if (w.worker_id == owner.worker_id) continue;
                        if (!self.workerEligibleForRequest(w, req)) continue;
                        if (!isReplica(lease.*, i)) continue;
                        const w_vit_ok = (req.active_vit_hash == 0) or (w.active_vit_hash == req.active_vit_hash);
                        if (req.require_orb2_splice and !w_vit_ok) continue;
                        const vit_penalty: f32 = if (req.active_vit_hash != 0 and !w_vit_ok) self.cfg.stale_vit_penalty_ms else 0.0;
                        const cost = w.queue_depth_ms + w.est_prefix_reload_ms + self.cfg.replica_reload_penalty_ms + vit_penalty;
                        if (cost < best_cost) {
                            best_cost = cost;
                            best_idx = i;
                        }
                    }
                    if (best_idx) |bi| {
                        const chosen = self.workers[bi];
                        lease.owner_worker_id = chosen.worker_id;
                        lease.epoch +%= 1;
                        if (lease.epoch == 0) lease.epoch = 1;
                        lease.last_touched_seq = self.nextTouchSeq();
                        const vit_ok = (req.active_vit_hash == 0) or (chosen.active_vit_hash == req.active_vit_hash);
                        return .{
                            .worker_id = chosen.worker_id,
                            .epoch = lease.epoch,
                            .fallback_compressed = !vit_ok,
                            .migrated = true,
                            .est_cost_ms = best_cost,
                        };
                    }
                    if (req.require_orb2_splice and !owner_vit_ok) return error.StaleEncoderHash;
                    lease.last_touched_seq = self.nextTouchSeq();
                    return .{
                        .worker_id = owner.worker_id,
                        .epoch = lease.epoch,
                        .fallback_compressed = (req.active_vit_hash != 0 and !owner_vit_ok),
                        .migrated = false,
                        .est_cost_ms = owner.queue_depth_ms,
                    };
                }

                // Owner unhealthy / ineligible: fail over to verified replica if possible.
                if (req.tier == .superluminal_8086) {
                    return self.failoverSession(
                        sid,
                        req.expected_tier_commit_hash,
                        req.active_vit_hash,
                        req.require_orb2_splice,
                    );
                }
            }
        }

        // Stateless / new session placement: prefer encoder match, lowest queue, then affinity.
        var saw_eligible = false;
        var best_idx: ?usize = null;
        var best_score: f32 = std.math.inf(f32);
        var best_aff: u8 = 0;
        var best_vit_ok: bool = false;
        for (self.workers, 0..) |w, i| {
            if (!self.workerEligibleForRequest(w, req)) continue;
            saw_eligible = true;
            const vit_ok = (req.active_vit_hash == 0) or (w.active_vit_hash == req.active_vit_hash);
            if (req.require_orb2_splice and !vit_ok) continue;

            const aff_bits: u8 = if (req.domain_sig != 0 and w.domain_sig != 0)
                overlapBits(req.domain_sig, w.domain_sig)
            else
                0;
            const team_bonus: f32 = if (req.team_hash != 0 and req.team_hash == w.team_hash)
                self.cfg.same_team_bonus_ms
            else
                0.0;
            const vit_penalty: f32 = if (req.active_vit_hash != 0 and !vit_ok) self.cfg.stale_vit_penalty_ms else 0.0;
            const score = w.queue_depth_ms + vit_penalty -
                (@as(f32, @floatFromInt(aff_bits)) * self.cfg.affinity_bonus_ms_per_bit) - team_bonus;

            if (score < best_score) {
                best_score = score;
                best_idx = i;
                best_aff = aff_bits;
                best_vit_ok = vit_ok;
            }
        }
        const bi = best_idx orelse {
            if (req.require_orb2_splice and saw_eligible) return error.StaleEncoderHash;
            return error.NoEligibleWorker;
        };
        const chosen = self.workers[bi];
        var epoch: u64 = 0;
        var created_lease = false;
        if (req.orbital_session_id) |sid| {
            const up = self.upsertLease(sid, chosen.worker_id, req.active_vit_hash) catch return error.LeaseTableFull;
            epoch = up.lease.epoch;
            created_lease = up.created;
        }
        return .{
            .worker_id = chosen.worker_id,
            .epoch = epoch,
            .fallback_compressed = (req.active_vit_hash != 0 and !best_vit_ok),
            .migrated = false,
            .created_lease = created_lease,
            .est_cost_ms = chosen.queue_depth_ms,
            .affinity_bits = best_aff,
        };
    }
};

// =============================================================================
// Unit Tests
// =============================================================================

test "OrbitalRouter enforces firewall, sticky lease, encoder hash, failover, and affinity" {
    const alloc = std.testing.allocator;
    const hash: u64 = 0x4F52425380860001;
    const vit_v1: u64 = 0x1111111122222222;
    const vit_v2: u64 = 0x9999999988888888;
    const code_sig = batch_affinity.fingerprintText("fn main() { const x = 1; return x; }");
    const prose_sig = batch_affinity.fingerprintText("The afternoon sky turned deep blue above the harbor.");
    const team_a = batch_affinity.hashTeamName("alpha");

    var workers = [_]WorkerHealth{
        .{ .worker_id = 0, .tier = .lossless_8085, .queue_depth_ms = 1.0 },
        .{ .worker_id = 1, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v1, .queue_depth_ms = 5.0, .domain_sig = prose_sig },
        .{ .worker_id = 2, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v2, .queue_depth_ms = 5.0, .domain_sig = code_sig, .team_hash = team_a },
        .{ .worker_id = 3, .tier = .superluminal_8086, .tier_magic = 0xDEADBEEF, .tier_commit_hash = hash, .active_vit_hash = vit_v1, .queue_depth_ms = 0.0 },
    };

    var router = OrbitalRouter.init(alloc, &workers, .{});
    defer router.deinit();

    // 1. Lossless firewall rejects orbital_session_id and /v1/orbital/* paths
    try std.testing.expectError(error.OrbitalForbiddenOnLossless, router.route(.{
        .tier = .lossless_8085,
        .is_orbital_path = true,
    }));
    try std.testing.expectError(error.OrbitalForbiddenOnLossless, router.route(.{
        .tier = .lossless_8085,
        .orbital_session_id = "s1",
    }));

    // 2. Stateless lossless request hits worker 0 cleanly
    const d0 = try router.route(.{ .tier = .lossless_8085 });
    try std.testing.expectEqual(@as(u32, 0), d0.worker_id);

    // 3. New ORB2 session with vit_v2 picks worker 2 (ignores bad-magic worker 3)
    const d1 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .is_orbital_path = true,
        .orbital_session_id = "sess_mm",
        .active_vit_hash = vit_v2,
    });
    try std.testing.expectEqual(@as(u32, 2), d1.worker_id);
    try std.testing.expectEqual(@as(u64, 1), d1.epoch);
    try std.testing.expect(!d1.fallback_compressed);

    // 4. Sticky owner stays on worker 2 even when worker 1 has lower queue
    workers[1].queue_depth_ms = 0.5;
    workers[2].queue_depth_ms = 200.0;
    const d2 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_mm",
        .active_vit_hash = vit_v2,
    });
    try std.testing.expectEqual(@as(u32, 2), d2.worker_id);
    try std.testing.expect(!d2.migrated);

    // 5. Encoder hash mismatch on owner without replica -> fallback_compressed (or 409/error when splice required)
    const d_fb = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_mm",
        .active_vit_hash = vit_v1,
    });
    try std.testing.expectEqual(@as(u32, 2), d_fb.worker_id);
    try std.testing.expect(d_fb.fallback_compressed);
    try std.testing.expectError(error.StaleEncoderHash, router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_mm",
        .active_vit_hash = vit_v1,
        .require_orb2_splice = true,
    }));

    // 6. Mark worker 1 as WAL replica -> overload spillover migrates + bumps epoch; old epoch fenced!
    try router.markReplica("sess_mm", 1);
    workers[2].queue_depth_ms = 2000.0;
    const d_mig = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_mm",
        .active_vit_hash = vit_v1,
    });
    try std.testing.expectEqual(@as(u32, 1), d_mig.worker_id);
    try std.testing.expect(d_mig.migrated);
    try std.testing.expectEqual(@as(u64, 2), d_mig.epoch);
    try std.testing.expectError(error.StaleEpoch, router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_mm",
        .client_epoch = 1,
    }));

    // 7. Owner failure promotes replica worker 2 cleanly with epoch=3
    workers[1].healthy = false;
    const d_fo = try router.failoverSession("sess_mm", hash, 0, false);
    try std.testing.expectEqual(@as(u32, 2), d_fo.worker_id);
    try std.testing.expectEqual(@as(u64, 3), d_fo.epoch);

    // 8. Affinity tie-break picks matching code/team worker 2 for new stateless session
    workers[1].healthy = true;
    workers[1].queue_depth_ms = 5.0;
    workers[2].queue_depth_ms = 5.0;
    const d_aff = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .domain_sig = code_sig,
        .team_hash = team_a,
    });
    try std.testing.expectEqual(@as(u32, 2), d_aff.worker_id);
    try std.testing.expect(d_aff.affinity_bits > 0);
}

test "OrbitalRouter failover leaves lease owner and epoch unchanged on rejected StaleEncoderHash" {
    const alloc = std.testing.allocator;
    const hash: u64 = 0x4F52425380860001;
    const vit_v1: u64 = 0x1111111122222222;
    const vit_v2: u64 = 0x9999999988888888;

    var workers = [_]WorkerHealth{
        .{ .worker_id = 1, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v1, .queue_depth_ms = 5.0 },
        .{ .worker_id = 2, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v2, .queue_depth_ms = 5.0 },
    };
    var router = OrbitalRouter.init(alloc, &workers, .{});
    defer router.deinit();

    // Establish sticky lease on worker 2 (vit_v2, epoch 1) and register worker 1 (vit_v1) as replica.
    const d0 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .is_orbital_path = true,
        .orbital_session_id = "sess_stale_fo",
        .active_vit_hash = vit_v2,
    });
    try std.testing.expectEqual(@as(u32, 2), d0.worker_id);
    try std.testing.expectEqual(@as(u64, 1), d0.epoch);
    try router.markReplica("sess_stale_fo", 1);

    // Owner worker 2 goes unhealthy; standby replica worker 1 has vit_v1 != vit_v2.
    workers[1].healthy = false;

    // 1. Direct failoverSession with require_orb2_splice=true MUST reject with StaleEncoderHash
    //    WITHOUT mutating lease.owner_worker_id or incrementing lease.epoch!
    try std.testing.expectError(error.StaleEncoderHash, router.failoverSession("sess_stale_fo", hash, vit_v2, true));
    {
        const lease = router.leases.get("sess_stale_fo").?;
        try std.testing.expectEqual(@as(u32, 2), lease.owner_worker_id);
        try std.testing.expectEqual(@as(u64, 1), lease.epoch);
    }

    // 2. route() with require_orb2_splice=true MUST also reject with StaleEncoderHash
    //    WITHOUT mutating lease.owner_worker_id or burning lease.epoch!
    try std.testing.expectError(error.StaleEncoderHash, router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .is_orbital_path = true,
        .orbital_session_id = "sess_stale_fo",
        .active_vit_hash = vit_v2,
        .require_orb2_splice = true,
    }));
    {
        const lease = router.leases.get("sess_stale_fo").?;
        try std.testing.expectEqual(@as(u32, 2), lease.owner_worker_id);
        try std.testing.expectEqual(@as(u64, 1), lease.epoch);
    }

    // 3. Subsequent non-splice failover succeeds with fallback_compressed=true and epoch=2 (no burned epoch!).
    const d1 = try router.failoverSession("sess_stale_fo", hash, vit_v2, false);
    try std.testing.expectEqual(@as(u32, 1), d1.worker_id);
    try std.testing.expectEqual(@as(u64, 2), d1.epoch);
    try std.testing.expect(d1.fallback_compressed);
}

test "OrbitalRouter spillover applies stale_vit_penalty_ms and zero eligible workers returns NoEligibleWorker" {
    const alloc = std.testing.allocator;
    const hash: u64 = 0x4F52425380860001;
    const vit_v1: u64 = 0x1111111122222222;
    const vit_v2: u64 = 0x9999999988888888;

    var workers = [_]WorkerHealth{
        .{ .worker_id = 1, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v1, .queue_depth_ms = 5.0 },
        .{ .worker_id = 2, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v2, .queue_depth_ms = 1.0 },
        .{ .worker_id = 3, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .active_vit_hash = vit_v1, .queue_depth_ms = 200.0 },
    };
    var router = OrbitalRouter.init(alloc, &workers, .{ .stale_vit_penalty_ms = 5000.0 });
    defer router.deinit();

    // Create lease on worker 1 (vit_v1) and mark both worker 2 (stale vit_v2, low queue) and worker 3 (matching vit_v1, higher queue) as replicas.
    const d0 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_spill",
        .active_vit_hash = vit_v1,
    });
    try std.testing.expectEqual(@as(u32, 1), d0.worker_id);
    try router.markReplica("sess_spill", 2);
    try router.markReplica("sess_spill", 3);

    // Overload worker 1: spillover MUST pick matching-ViT replica 3 (cost ~300) over stale-ViT replica 2 (cost ~5101)!
    workers[0].queue_depth_ms = 2000.0;
    const d1 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_spill",
        .active_vit_hash = vit_v1,
    });
    try std.testing.expectEqual(@as(u32, 3), d1.worker_id);
    try std.testing.expect(d1.migrated);
    try std.testing.expect(!d1.fallback_compressed);

    // Overload worker 3 while worker 1 is unhealthy and only stale-ViT replica 2 remains:
    // staying on owner 3 (cost 2000) beats spilling to stale-ViT replica 2 (cost 5101)!
    workers[0].healthy = false;
    workers[2].queue_depth_ms = 2000.0;
    const d2 = try router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .orbital_session_id = "sess_spill",
        .active_vit_hash = vit_v1,
    });
    try std.testing.expectEqual(@as(u32, 3), d2.worker_id);
    try std.testing.expect(!d2.migrated);

    // Zero eligible workers with require_orb2_splice=true MUST return NoEligibleWorker (503), NOT StaleEncoderHash (409).
    workers[1].healthy = false;
    workers[2].healthy = false;
    try std.testing.expectError(error.NoEligibleWorker, router.route(.{
        .tier = .superluminal_8086,
        .expected_tier_commit_hash = hash,
        .active_vit_hash = vit_v1,
        .require_orb2_splice = true,
    }));
}

test "OrbitalRouter lease eviction, removeLease, and rollbackNewLease" {
    const alloc = std.testing.allocator;
    const hash: u64 = 0x4F52425380860001;
    var workers = [_]WorkerHealth{
        .{ .worker_id = 1, .tier = .superluminal_8086, .tier_magic = ORBITAL_TIER_MAGIC, .tier_commit_hash = hash, .queue_depth_ms = 1.0 },
    };
    var router = OrbitalRouter.init(alloc, &workers, .{ .max_leases = 2 });
    defer router.deinit();

    const d1 = try router.route(.{ .tier = .superluminal_8086, .expected_tier_commit_hash = hash, .orbital_session_id = "s1" });
    try std.testing.expect(d1.created_lease);
    const d2 = try router.route(.{ .tier = .superluminal_8086, .expected_tier_commit_hash = hash, .orbital_session_id = "s2" });
    try std.testing.expect(d2.created_lease);

    // Touch s1 so s2 becomes the oldest lease.
    const d1_hit = try router.route(.{ .tier = .superluminal_8086, .expected_tier_commit_hash = hash, .orbital_session_id = "s1" });
    try std.testing.expect(!d1_hit.created_lease);

    // Inserting s3 evicts s2 (oldest) instead of permanently DoS-locking the table.
    const d3 = try router.route(.{ .tier = .superluminal_8086, .expected_tier_commit_hash = hash, .orbital_session_id = "s3" });
    try std.testing.expect(d3.created_lease);
    try std.testing.expectEqual(@as(usize, 2), router.leases.count());
    try std.testing.expect(router.leases.contains("s1"));
    try std.testing.expect(!router.leases.contains("s2"));
    try std.testing.expect(router.leases.contains("s3"));

    // rollbackNewLease removes s3 only when epoch matches; wrong epoch is ignored.
    try std.testing.expect(!router.rollbackNewLease("s3", 99));
    try std.testing.expect(router.rollbackNewLease("s3", d3.epoch));
    try std.testing.expect(!router.leases.contains("s3"));

    // removeLease removes s1 cleanly and returns false when absent.
    try std.testing.expect(router.removeLease("s1"));
    try std.testing.expect(!router.removeLease("s1"));
    try std.testing.expectEqual(@as(usize, 0), router.leases.count());
}
