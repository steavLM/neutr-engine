// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// orbital_router_main.zig — Runnable Smart HTTP Router CLI
//
// Usage:
//   strata-orbital-router --listen 127.0.0.1:8088 \
//     --tier superluminal|lossless \
//     [--tier-commit-hash 0x4f52425300000001] \
//     [--api-key <key>] [--admin-key <key>] \
//     --worker 0=127.0.0.1:8091[:0x4f52425300000001[:0x1234]] \
//     [--worker 1=127.0.0.1:8092:...]
// =============================================================================

const std = @import("std");
const builtin = @import("builtin");
const orbital_router = @import("orbital_router.zig");
const http_proxy = @import("orbital_router_http.zig");

pub const MAX_ACTIVE_CONNS: usize = 64;

var g_shutdown_requested = std.atomic.Value(bool).init(false);

fn handleSignal(_: c_int) callconv(.c) void {
    g_shutdown_requested.store(true, .release);
}

fn installSignalHandlers() void {
    if (builtin.os.tag == .linux or builtin.os.tag == .macos) {
        const sa = std.posix.Sigaction{
            .handler = .{ .handler = handleSignal },
            .mask = std.posix.empty_sigset,
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.TERM, &sa, null);
        std.posix.sigaction(std.posix.SIG.INT, &sa, null);
        const sa_ign = std.posix.Sigaction{
            .handler = .{ .handler = std.posix.SIG.IGN },
            .mask = std.posix.empty_sigset,
            .flags = 0,
        };
        std.posix.sigaction(std.posix.SIG.PIPE, &sa_ign, null);
    }
}

fn parseHostPort(s: []const u8) !std.net.Address {
    const colon = std.mem.lastIndexOfScalar(u8, s, ':') orelse return error.InvalidAddress;
    const host = s[0..colon];
    const port = try std.fmt.parseInt(u16, s[colon + 1 ..], 10);
    return try std.net.Address.parseIp4(host, port);
}

pub fn parseWorkerSpec(
    spec: []const u8,
    tier: orbital_router.Tier,
    default_commit: u64,
) !struct { health: orbital_router.WorkerHealth, addr: std.net.Address } {
    const eq = std.mem.indexOfScalar(u8, spec, '=') orelse return error.InvalidWorkerSpec;
    const wid = try std.fmt.parseInt(u32, spec[0..eq], 10);
    var parts = std.mem.splitScalar(u8, spec[eq + 1 ..], ':');
    const host = parts.next() orelse return error.InvalidWorkerSpec;
    const port_s = parts.next() orelse return error.InvalidWorkerSpec;
    const port = try std.fmt.parseInt(u16, port_s, 10);
    const addr = try std.net.Address.parseIp4(host, port);
    const commit_hash: u64 = if (parts.next()) |cs|
        (if (cs.len > 0) try std.fmt.parseInt(u64, cs, 0) else default_commit)
    else
        default_commit;
    const vit_hash: u64 = if (parts.next()) |vs|
        (if (vs.len > 0) try std.fmt.parseInt(u64, vs, 0) else 0)
    else
        0;
    if (parts.next() != null) return error.InvalidWorkerSpec;
    if (tier == .superluminal_8086 and commit_hash == 0) return error.MissingTierCommitHash;
    return .{
        .addr = addr,
        .health = .{
            .worker_id = wid,
            .tier = tier,
            .healthy = true,
            .tier_magic = if (tier == .superluminal_8086) orbital_router.ORBITAL_TIER_MAGIC else 0,
            .tier_commit_hash = commit_hash,
            .active_vit_hash = vit_hash,
        },
    };
}

fn appendEnvKeys(allocator: std.mem.Allocator, list: *std.ArrayList([]const u8), raw_opt: ?[]const u8) !void {
    const raw = raw_opt orelse return;
    var it = std.mem.tokenizeAny(u8, raw, ",\r\n");
    while (it.next()) |tok| {
        const trimmed = std.mem.trim(u8, tok, " \t");
        if (trimmed.len > 0) {
            try list.append(try allocator.dupe(u8, trimmed));
        }
    }
}

pub const ParsedRouterConfig = struct {
    allocator: std.mem.Allocator,
    show_help: bool = false,
    listen_str: []const u8 = "127.0.0.1:8088",
    listen_addr: std.net.Address = std.net.Address.initIp4(.{ 127, 0, 0, 1 }, 8088),
    tier: orbital_router.Tier = .superluminal_8086,
    expected_commit: u64 = 0,
    workers: []orbital_router.WorkerHealth = &.{},
    endpoints: []http_proxy.BackendEndpoint = &.{},
    valid_keys: [][]const u8 = &.{},
    admin_keys: [][]const u8 = &.{},

    pub fn deinit(self: *ParsedRouterConfig) void {
        self.allocator.free(self.workers);
        self.allocator.free(self.endpoints);
        for (self.valid_keys) |k| self.allocator.free(k);
        self.allocator.free(self.valid_keys);
        for (self.admin_keys) |k| self.allocator.free(k);
        self.allocator.free(self.admin_keys);
        self.* = undefined;
    }
};

pub fn parseCliConfig(
    allocator: std.mem.Allocator,
    args: []const []const u8,
    env_api_keys: ?[]const u8,
    env_admin_keys: ?[]const u8,
) !ParsedRouterConfig {
    var listen_str: []const u8 = "127.0.0.1:8088";
    var tier: orbital_router.Tier = .superluminal_8086;
    var expected_commit: u64 = 0;

    var raw_worker_specs = std.ArrayList([]const u8).init(allocator);
    defer raw_worker_specs.deinit();

    var valid_keys = std.ArrayList([]const u8).init(allocator);
    errdefer {
        for (valid_keys.items) |k| allocator.free(k);
        valid_keys.deinit();
    }
    var admin_keys = std.ArrayList([]const u8).init(allocator);
    errdefer {
        for (admin_keys.items) |k| allocator.free(k);
        admin_keys.deinit();
    }

    try appendEnvKeys(allocator, &valid_keys, env_api_keys);
    try appendEnvKeys(allocator, &admin_keys, env_admin_keys);

    // Pass 1: parse ALL CLI flags before registering any worker specs so flag order
    // (e.g. `--worker` before `--tier` or `--tier-commit-hash`) never corrupts routing config.
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            for (valid_keys.items) |k| allocator.free(k);
            valid_keys.deinit();
            for (admin_keys.items) |k| allocator.free(k);
            admin_keys.deinit();
            return .{
                .allocator = allocator,
                .show_help = true,
            };
        } else if (std.mem.eql(u8, a, "--listen") and i + 1 < args.len) {
            i += 1;
            listen_str = args[i];
        } else if (std.mem.eql(u8, a, "--tier") and i + 1 < args.len) {
            i += 1;
            if (std.ascii.eqlIgnoreCase(args[i], "lossless")) {
                tier = .lossless_8085;
            } else if (std.ascii.eqlIgnoreCase(args[i], "superluminal")) {
                tier = .superluminal_8086;
            } else {
                return error.InvalidTier;
            }
        } else if (std.mem.eql(u8, a, "--tier-commit-hash") and i + 1 < args.len) {
            i += 1;
            expected_commit = try std.fmt.parseInt(u64, args[i], 0);
        } else if (std.mem.eql(u8, a, "--worker") and i + 1 < args.len) {
            i += 1;
            try raw_worker_specs.append(args[i]);
        } else if (std.mem.eql(u8, a, "--api-key") and i + 1 < args.len) {
            i += 1;
            const k = std.mem.trim(u8, args[i], " \t\r\n");
            if (k.len == 0) return error.InvalidArg;
            try valid_keys.append(try allocator.dupe(u8, k));
        } else if (std.mem.eql(u8, a, "--admin-key") and i + 1 < args.len) {
            i += 1;
            const k = std.mem.trim(u8, args[i], " \t\r\n");
            if (k.len == 0) return error.InvalidArg;
            try admin_keys.append(try allocator.dupe(u8, k));
        } else {
            return error.InvalidArg;
        }
    }

    if (raw_worker_specs.items.len == 0) {
        return error.NoWorkersConfigured;
    }
    if (raw_worker_specs.items.len > orbital_router.MAX_WORKERS) {
        return error.TooManyWorkers;
    }
    if (tier == .superluminal_8086 and expected_commit == 0) {
        return error.MissingTierCommitHash;
    }

    const listen_addr = try parseHostPort(listen_str);

    // Pass 2: parse and register worker specs against finalized tier & expected_commit.
    var workers = std.ArrayList(orbital_router.WorkerHealth).init(allocator);
    errdefer workers.deinit();
    var endpoints = std.ArrayList(http_proxy.BackendEndpoint).init(allocator);
    errdefer endpoints.deinit();

    for (raw_worker_specs.items) |spec| {
        const parsed = try parseWorkerSpec(spec, tier, expected_commit);
        for (workers.items) |existing| {
            if (existing.worker_id == parsed.health.worker_id) {
                return error.DuplicateWorkerId;
            }
        }
        try workers.append(parsed.health);
        try endpoints.append(.{ .worker_id = parsed.health.worker_id, .address = parsed.addr });
    }

    const workers_slice = try workers.toOwnedSlice();
    errdefer allocator.free(workers_slice);
    const endpoints_slice = try endpoints.toOwnedSlice();
    errdefer allocator.free(endpoints_slice);
    const valid_keys_slice = try valid_keys.toOwnedSlice();
    errdefer {
        for (valid_keys_slice) |k| allocator.free(k);
        allocator.free(valid_keys_slice);
    }
    const admin_keys_slice = try admin_keys.toOwnedSlice();

    return .{
        .allocator = allocator,
        .show_help = false,
        .listen_str = listen_str,
        .listen_addr = listen_addr,
        .tier = tier,
        .expected_commit = expected_commit,
        .workers = workers_slice,
        .endpoints = endpoints_slice,
        .valid_keys = valid_keys_slice,
        .admin_keys = admin_keys_slice,
    };
}

const ConnectionTracker = struct {
    active: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
    mu: std.Thread.Mutex = .{},
    cond: std.Thread.Condition = .{},

    fn tryAcquire(self: *ConnectionTracker) bool {
        while (true) {
            const cur = self.active.load(.acquire);
            if (cur >= MAX_ACTIVE_CONNS) return false;
            if (self.active.cmpxchgWeak(cur, cur + 1, .acq_rel, .acquire) == null) return true;
        }
    }

    fn release(self: *ConnectionTracker) void {
        self.mu.lock();
        const prev = self.active.fetchSub(1, .acq_rel);
        if (prev == 1) self.cond.broadcast();
        self.mu.unlock();
    }

    fn waitAll(self: *ConnectionTracker) void {
        self.mu.lock();
        defer self.mu.unlock();
        while (self.active.load(.acquire) > 0) {
            self.cond.wait(&self.mu);
        }
    }
};

fn writeOverloaded503(conn: std.net.Server.Connection) void {
    const body = "{\"error\":{\"code\":\"router_overloaded\",\"message\":\"Too many concurrent connections\"}}";
    conn.stream.writer().print(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    ) catch {};
}

fn workerConnMain(
    proxy: *http_proxy.OrbitalHttpProxy,
    conn: std.net.Server.Connection,
    tracker: *ConnectionTracker,
) void {
    defer tracker.release();
    proxy.handleConnection(conn);
}

pub fn main() !void {
    installSignalHandlers();

    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    const arg_slices = try allocator.alloc([]const u8, args.len);
    defer allocator.free(arg_slices);
    for (args, 0..) |a, idx| arg_slices[idx] = a;

    const env_api: ?[]const u8 = if (std.posix.getenv("STRATA_API_KEYS")) |v| v else null;
    const env_admin: ?[]const u8 = if (std.posix.getenv("STRATA_ADMIN_KEYS")) |v| v else null;

    var cfg = parseCliConfig(
        allocator,
        arg_slices,
        env_api,
        env_admin,
    ) catch |err| {
        switch (err) {
            error.NoWorkersConfigured => std.log.err("[orbital-router] at least one --worker <id=ip:port> is required", .{}),
            error.MissingTierCommitHash => std.log.err("[orbital-router] --tier superluminal requires non-zero --tier-commit-hash", .{}),
            error.DuplicateWorkerId => std.log.err("[orbital-router] duplicate worker_id in --worker arguments", .{}),
            error.InvalidWorkerSpec => std.log.err("[orbital-router] invalid --worker spec (expected id=ip:port[:tier_hash[:vit_hash]])", .{}),
            else => {},
        }
        return err;
    };
    defer cfg.deinit();

    if (cfg.show_help) {
        const stdout = std.io.getStdOut().writer();
        try stdout.writeAll(
            "strata-orbital-router --listen <ip:port> --tier <superluminal|lossless> " ++
                "[--tier-commit-hash <hex>] [--api-key <key>] [--admin-key <key>] " ++
                "--worker <id=ip:port[:tier_hash[:vit_hash]]>...\n",
        );
        return;
    }

    var proxy = try http_proxy.OrbitalHttpProxy.init(
        allocator,
        .{
            .tier = cfg.tier,
            .expected_tier_commit_hash = cfg.expected_commit,
            .valid_keys = cfg.valid_keys,
            .admin_keys = cfg.admin_keys,
        },
        cfg.workers,
        cfg.endpoints,
        .{},
    );
    defer proxy.deinit();

    var listener = try cfg.listen_addr.listen(.{ .reuse_address = true });
    defer listener.deinit();
    std.log.info("[orbital-router] listening on {s} (tier={s}, workers={d}, auth={s})", .{
        cfg.listen_str,
        @tagName(cfg.tier),
        cfg.workers.len,
        if (cfg.valid_keys.len > 0 or cfg.admin_keys.len > 0) "enabled" else "disabled",
    });

    var tracker = ConnectionTracker{};
    defer tracker.waitAll();

    while (!g_shutdown_requested.load(.acquire)) {
        var pfds = [_]std.posix.pollfd{.{
            .fd = listener.stream.handle,
            .events = std.posix.POLL.IN,
            .revents = 0,
        }};
        const ready = std.posix.poll(&pfds, 250) catch continue;
        if (ready <= 0) continue;
        const conn = listener.accept() catch continue;
        if (!tracker.tryAcquire()) {
            writeOverloaded503(conn);
            conn.stream.close();
            continue;
        }
        const th = std.Thread.spawn(.{}, workerConnMain, .{ &proxy, conn, &tracker }) catch {
            tracker.release();
            writeOverloaded503(conn);
            conn.stream.close();
            continue;
        };
        th.detach();
    }
}

// =============================================================================
// Unit Tests
// =============================================================================

test "orbital_router_main: order-independent --worker before --tier and --tier-commit-hash" {
    const alloc = std.testing.allocator;

    // 1. --worker BEFORE --tier lossless applies lossless tier & tier_magic=0 to every worker
    {
        const argv = [_][]const u8{
            "strata-orbital-router",
            "--worker",
            "0=127.0.0.1:8091",
            "--worker",
            "1=127.0.0.1:8092",
            "--tier",
            "lossless",
        };
        var cfg = try parseCliConfig(alloc, &argv, null, null);
        defer cfg.deinit();
        try std.testing.expectEqual(orbital_router.Tier.lossless_8085, cfg.tier);
        try std.testing.expectEqual(@as(usize, 2), cfg.workers.len);
        try std.testing.expectEqual(orbital_router.Tier.lossless_8085, cfg.workers[0].tier);
        try std.testing.expectEqual(@as(u32, 0), cfg.workers[0].tier_magic);
        try std.testing.expectEqual(orbital_router.Tier.lossless_8085, cfg.workers[1].tier);
    }

    // 2. --worker BEFORE --tier superluminal and --tier-commit-hash inherits finalized commit hash & ORBS magic
    {
        const argv = [_][]const u8{
            "strata-orbital-router",
            "--worker",
            "0=127.0.0.1:8091",
            "--worker",
            "2=127.0.0.1:8092::0x1234",
            "--tier",
            "superluminal",
            "--tier-commit-hash",
            "0x4f52425300000099",
        };
        var cfg = try parseCliConfig(alloc, &argv, "sk-env-1, sk-env-2", "adm-env-1\nadm-env-2");
        defer cfg.deinit();
        try std.testing.expectEqual(orbital_router.Tier.superluminal_8086, cfg.tier);
        try std.testing.expectEqual(@as(u64, 0x4f52425300000099), cfg.expected_commit);
        try std.testing.expectEqual(@as(u64, 0x4f52425300000099), cfg.workers[0].tier_commit_hash);
        try std.testing.expectEqual(orbital_router.ORBITAL_TIER_MAGIC, cfg.workers[0].tier_magic);
        try std.testing.expectEqual(@as(u64, 0x4f52425300000099), cfg.workers[1].tier_commit_hash);
        try std.testing.expectEqual(@as(u64, 0x1234), cfg.workers[1].active_vit_hash);
        try std.testing.expectEqual(@as(usize, 2), cfg.valid_keys.len);
        try std.testing.expectEqualStrings("sk-env-1", cfg.valid_keys[0]);
        try std.testing.expectEqualStrings("sk-env-2", cfg.valid_keys[1]);
        try std.testing.expectEqual(@as(usize, 2), cfg.admin_keys.len);
        try std.testing.expectEqualStrings("adm-env-1", cfg.admin_keys[0]);
        try std.testing.expectEqualStrings("adm-env-2", cfg.admin_keys[1]);
    }
}

test "orbital_router_main: rejects duplicate worker IDs, extra colon fields, and zero superluminal tier hash" {
    const alloc = std.testing.allocator;

    // 1. Duplicate worker_id rejected
    {
        const argv = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "lossless",
            "--worker",
            "3=127.0.0.1:8091",
            "--worker",
            "3=127.0.0.1:8092",
        };
        try std.testing.expectError(error.DuplicateWorkerId, parseCliConfig(alloc, &argv, null, null));
    }

    // 2. Extra colon field in --worker spec rejected
    {
        const argv = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "superluminal",
            "--tier-commit-hash",
            "0x1111",
            "--worker",
            "0=127.0.0.1:8091:0x1111:0x2222:extra",
        };
        try std.testing.expectError(error.InvalidWorkerSpec, parseCliConfig(alloc, &argv, null, null));
    }

    // 3. Superluminal with omitted or zero --tier-commit-hash rejected
    {
        const argv_missing = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "superluminal",
            "--worker",
            "0=127.0.0.1:8091",
        };
        try std.testing.expectError(error.MissingTierCommitHash, parseCliConfig(alloc, &argv_missing, null, null));

        const argv_zero = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "superluminal",
            "--tier-commit-hash",
            "0",
            "--worker",
            "0=127.0.0.1:8091",
        };
        try std.testing.expectError(error.MissingTierCommitHash, parseCliConfig(alloc, &argv_zero, null, null));

        const argv_worker_zero = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "superluminal",
            "--tier-commit-hash",
            "0x1111",
            "--worker",
            "0=127.0.0.1:8091:0:0x2222",
        };
        try std.testing.expectError(error.MissingTierCommitHash, parseCliConfig(alloc, &argv_worker_zero, null, null));
    }

    // 4. --api-key and --admin-key CLI flags merge cleanly with env keys
    {
        const argv = [_][]const u8{
            "strata-orbital-router",
            "--tier",
            "lossless",
            "--api-key",
            "sk-cli",
            "--admin-key",
            "adm-cli",
            "--worker",
            "0=127.0.0.1:8091",
        };
        var cfg = try parseCliConfig(alloc, &argv, "sk-env", "adm-env");
        defer cfg.deinit();
        try std.testing.expectEqual(@as(usize, 2), cfg.valid_keys.len);
        try std.testing.expectEqualStrings("sk-env", cfg.valid_keys[0]);
        try std.testing.expectEqualStrings("sk-cli", cfg.valid_keys[1]);
        try std.testing.expectEqual(@as(usize, 2), cfg.admin_keys.len);
        try std.testing.expectEqualStrings("adm-env", cfg.admin_keys[0]);
        try std.testing.expectEqualStrings("adm-cli", cfg.admin_keys[1]);
    }
}
