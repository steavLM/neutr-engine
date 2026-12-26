// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// qwen_vtable.zig -- EngineVTable Adapter for NeuTRServingEngine (Qwen 3.8/4)
// =============================================================================
// Bridges `*eng_mod.NeuTRServingEngine` to the shared `engine_vtable.EngineHandle`
// contract so `/health` and future HTTP layers inspect backend health, stats,
// and lossless status uniformly across Qwen and Glimmer backends.
// =============================================================================

const std = @import("std");
const engine_vtable = @import("engine_vtable.zig");
const eng_mod = @import("engine.zig");
const cabi = @import("cabi.zig");

pub const QwenEngineAdapter = struct {
    engine: *eng_mod.NeuTRServingEngine,
    arch_name: []const u8 = "qwen38",
    owns_engine: bool = false,

    pub fn init(engine: *eng_mod.NeuTRServingEngine, arch_name: []const u8, owns_engine: bool) QwenEngineAdapter {
        return .{
            .engine = engine,
            .arch_name = arch_name,
            .owns_engine = owns_engine,
        };
    }

    pub fn handle(self: *QwenEngineAdapter) engine_vtable.EngineHandle {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }

    fn cast(ctx: *anyopaque) *QwenEngineAdapter {
        return @ptrCast(@alignCast(ctx));
    }

    fn vDeinit(ctx: *anyopaque) void {
        const self = cast(ctx);
        if (self.owns_engine) {
            self.engine.deinit();
        }
    }

    fn vHealth(ctx: *anyopaque) engine_vtable.HealthSnapshot {
        const self = cast(ctx);
        const h = self.engine.healthSnapshot();
        const model_name: []const u8 = if (self.engine.cfg.served_models.len > 0)
            self.engine.cfg.served_models[0]
        else
            "";
        const lossless_ok = vSupportsLossless(ctx) and
            std.math.isFinite(h.unsafe_excess_total) and
            h.unsafe_excess_total == 0.0;
        return .{
            .status_ok = h.status_ok,
            .model = model_name,
            .arch = self.arch_name,
            .kv_mode = self.engine.cfg.kv_dtype_str,
            .max_context = h.max_context,
            .max_slots = h.max_slots,
            .active_slots = h.active_slots,
            .prefill_chunk = h.prefill_chunk,
            .unsafe_excess_total = h.unsafe_excess_total,
            .lossless_verified = lossless_ok,
            .sleeping = h.sleeping,
            .sleep_level = h.sleep_level,
            .sleep_on_idle_sec = h.sleep_on_idle_sec,
            .sleep_count = h.sleep_count,
            .last_sleep_ms = h.last_sleep_ms,
            .last_wake_ms = h.last_wake_ms,
        };
    }

    fn vPrefill(ctx: *anyopaque, slot_id: u32, tokens: []const i32) engine_vtable.EngineError!usize {
        const self = cast(ctx);
        if (slot_id != 0) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidParams;
        const max_ctx = self.engine.model_cfg.max_context;
        if (max_ctx > 0 and tokens.len > @as(usize, @intCast(max_ctx))) {
            return error.ContextOverflow;
        }
        _ = self.engine.lib.strata_prefill(
            self.engine.eng_handle,
            tokens.ptr,
            @intCast(tokens.len),
            0,
            null,
        );
        return tokens.len;
    }

    fn vStep(ctx: *anyopaque, params: engine_vtable.StepParams) engine_vtable.EngineError!engine_vtable.StepResult {
        _ = cast(ctx);
        if (params.slot_id != 0) return error.InvalidSlot;
        if (params.max_new_tokens == 0) return error.InvalidParams;
        // Continuous-batching decode is owned by NeuTRServingEngine's scheduler loop (`submit`).
        return error.Unsupported;
    }

    fn vStats(ctx: *anyopaque) engine_vtable.EngineStats {
        const self = cast(ctx);
        const h = self.engine.healthSnapshot();
        const rs = h.runtime_stats;
        return .{
            .spec_rounds = @intCast(@max(@as(i64, 0), rs.spec_rounds)),
            .spec_drafts_offered = @intCast(@max(@as(i64, 0), rs.spec_drafts_offered)),
            .spec_drafts_accepted = @intCast(@max(@as(i64, 0), rs.spec_drafts_accepted)),
            .vram_bytes = @intCast(@max(@as(i64, 0), rs.total_vram_bytes)),
            .kv_bytes = @intCast(@max(@as(i64, 0), h.vmm_kv.mapped_bytes)),
            .unsafe_excess_total = h.unsafe_excess_total,
        };
    }

    fn vSupportsLossless(ctx: *anyopaque) bool {
        const self = cast(ctx);
        return self.engine.cfg.mode == .neutr and !self.engine.cfg.hyperdrive_cfg.tier.isLossy();
    }

    fn vSleep(ctx: *anyopaque, level: i32) engine_vtable.EngineError!void {
        const self = cast(ctx);
        return self.engine.sleep(level);
    }

    fn vWakeUp(ctx: *anyopaque) engine_vtable.EngineError!void {
        const self = cast(ctx);
        return self.engine.wakeUp();
    }

    fn vEvictPrefix(
        ctx: *anyopaque,
        tokens: ?[]const i32,
        tag_hash: u64,
        evict_children: bool,
    ) engine_vtable.PrefixEvictResult {
        const self = cast(ctx);
        return self.engine.evictPrefixEntries(tokens, tag_hash, evict_children);
    }

    pub const vtable = engine_vtable.EngineVTable{
        .deinit = vDeinit,
        .health = vHealth,
        .prefill = vPrefill,
        .step = vStep,
        .stats = vStats,
        .supportsLossless = vSupportsLossless,
        .sleep = vSleep,
        .wakeUp = vWakeUp,
        .evictPrefix = vEvictPrefix,
    };
};

test "QwenEngineAdapter exposes EngineVTable health, stats, and lossless contract" {
    const alloc = std.testing.allocator;
    const MockFns = struct {
        fn destroyFn(_: *anyopaque) callconv(.c) void {}
        fn resetFn(_: *anyopaque) callconv(.c) void {}
        fn resetCacheFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn stepFn(_: *anyopaque, _: i32, _: i32, _: ?[*]f32) callconv(.c) i32 {
            return 0;
        }
        fn prefillFn(_: *anyopaque, _: [*]const i32, _: i32, _: i32, _: ?[*]f32) callconv(.c) i32 {
            return 0;
        }
        fn specFn(_: *anyopaque, _: i32, _: i32, _: i32, _: i32, _: f32, _: ?[*]const i32, _: i32, _: ?cabi.TokenCb, _: ?*anyopaque, _: [*]i32) callconv(.c) i32 {
            return 0;
        }
        fn slotPoolFn(_: *anyopaque, _: i32) callconv(.c) i32 {
            return 0;
        }
        fn singleSlotFn(_: *anyopaque, _: i32, _: i32) callconv(.c) i32 {
            return 0;
        }
        fn slotStepBatchFn(_: *anyopaque, _: i32, _: [*]const i32, _: [*]const i32, _: [*]const i32, _: [*]i32, _: ?[*]f32) callconv(.c) i32 {
            return 0;
        }
        fn slotSpecBatchFn(_: *anyopaque, _: i32, _: [*]const i32, _: [*]const i32, _: [*]const i32, _: i32, _: [*]i32, _: [*]i32) callconv(.c) i32 {
            return 0;
        }
        fn prefixIdFn(_: *anyopaque, _: i32) callconv(.c) i32 {
            return 0;
        }
        fn freeFn(_: *anyopaque, _: i32) callconv(.c) void {}
        fn createFn(_: *const cabi.Qwen38Config, _: [*]const cabi.LayerSpec, _: *const cabi.SplinePack, _: i32, _: ?[*]const [*:0]const u8, _: ?[*]const [*]const u8, _: ?[*]const i64) callconv(.c) ?*anyopaque {
            return null;
        }
        fn telemFn(_: *anyopaque, ex: *[cabi.CH_COUNT]f32, tl: *[cabi.CH_COUNT]f32) callconv(.c) void {
            @memset(ex, 0.0);
            @memset(tl, 0.0);
        }
        fn statsFn(_: *anyopaque, out: *cabi.RuntimeStats) callconv(.c) void {
            out.* = .{};
        }
    };
    var dummy_state: u8 = 0;
    var mock_lib = cabi.StrataLib{
        .handle = undefined,
        .strata_create = &MockFns.createFn,
        .strata_destroy = &MockFns.destroyFn,
        .strata_reset = &MockFns.resetFn,
        .strata_reset_cache_stats = &MockFns.resetCacheFn,
        .strata_step = &MockFns.stepFn,
        .strata_prefill = &MockFns.prefillFn,
        .strata_spec_decode_stream = &MockFns.specFn,
        .strata_slot_pool_init = &MockFns.slotPoolFn,
        .strata_single_to_slot = &MockFns.singleSlotFn,
        .strata_slot_to_single = &MockFns.singleSlotFn,
        .strata_slot_step_batch = &MockFns.slotStepBatchFn,
        .strata_slot_spec_step_batch = &MockFns.slotSpecBatchFn,
        .strata_prefix_save = &MockFns.prefixIdFn,
        .strata_prefix_restore = &MockFns.prefixIdFn,
        .strata_prefix_free = &MockFns.freeFn,
        .strata_get_telemetry = &MockFns.telemFn,
        .strata_get_stats = &MockFns.statsFn,
    };

    const grace_soc = @import("grace_soc.zig");
    const agent_pb = @import("agent_park_branch.zig");
    var grace_suf = try grace_soc.GraceSlotSuffixPool.init(alloc, 2, false, 1);
    defer grace_suf.deinit();
    const grace_ple = try grace_soc.GracePlePrefetcher.init(alloc, .{}, null, "", 0, false);
    defer grace_ple.deinit();

    var eng = eng_mod.NeuTRServingEngine{
        .allocator = alloc,
        .lib = &mock_lib,
        .eng_handle = @ptrCast(&dummy_state),
        .model_cfg = .{ .n_layers = 40, .max_context = 16384, .use_cuda = 0, .use_cuda_graph = 0 },
        .tokenizer = undefined,
        .cfg = .{ .served_models = &.{"qwen3.8-flash-next-neutr"}, .kv_dtype_str = "fp16" },
        .created_ts = 0,
        .max_slots = 4,
        .prefix_cache = eng_mod.PrefixCache.init(alloc, &mock_lib, @ptrCast(&dummy_state), 4, 2, 0, 100, 100),
        .grace_suffix = grace_suf,
        .grace_ple = grace_ple,
        .park_registry = agent_pb.AgentParkRegistry.init(alloc, .{ .max_pinned_sessions = 4 }),
        .branch_mgr = agent_pb.BranchGroupManager.init(alloc),
        .session_last_snap = std.StringHashMap(i32).init(alloc),
        .waiting = std.ArrayList(*eng_mod.GenRequest).init(alloc),
        .waiting_flag = std.atomic.Value(bool).init(false),
        .stop_flag = std.atomic.Value(bool).init(false),
        .free_slots = std.ArrayList(i32).init(alloc),
        .vocab_grammar_idx = undefined,
        .host_grammar_scratch = &.{},
    };
    defer {
        eng.session_last_snap.deinit();
        eng.prefix_cache.deinit();
        eng.park_registry.deinit();
        eng.branch_mgr.deinit();
        eng.waiting.deinit();
        eng.free_slots.deinit();
    }

    var adapter = QwenEngineAdapter.init(&eng, "qwen38", false);
    const h = adapter.handle();
    try std.testing.expect(h.supportsLossless());
    const snap = h.health();
    try std.testing.expect(snap.isHealthy());
    try std.testing.expectEqualStrings("qwen3.8-flash-next-neutr", snap.model);
    try std.testing.expectEqualStrings("qwen38", snap.arch);
    try std.testing.expectEqualStrings("fp16", snap.kv_mode);
    try std.testing.expectEqual(@as(usize, 4), snap.max_slots);
    try std.testing.expectError(error.InvalidSlot, h.step(.{ .slot_id = 1, .last_token = 1 }));
    try std.testing.expectError(error.Unsupported, h.step(.{ .slot_id = 0, .last_token = 1 }));
    h.deinit(); // no-op when owns_engine == false
}
