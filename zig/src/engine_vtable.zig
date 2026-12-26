// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// =============================================================================
// engine_vtable.zig -- Typed Backend Contract for NeuTR Strata Engines
// =============================================================================
// Defines the shared Zig `EngineVTable` interface implemented by inference
// backends (Qwen 3.8/4, Muse Glimmer 1.5, future backends, and test mocks) so
// the shared HTTP/SSE serving layer never depends on model-specific handles.
// =============================================================================

const std = @import("std");

pub const EngineError = error{
    NotInitialized,
    InvalidSlot,
    InvalidParams,
    ContextOverflow,
    OutOfMemory,
    LosslessViolation,
    BackendFailure,
    Cancelled,
    Unsupported,
};

pub const FinishReason = enum {
    none,
    eos,
    stop,
    length,

    pub fn asStr(self: FinishReason) []const u8 {
        return switch (self) {
            .none => "",
            .eos, .stop => "stop",
            .length => "length",
        };
    }
};

pub const PrefixEvictResult = struct {
    evicted: usize = 0,
    freed_bytes: usize = 0,
};

pub const HealthSnapshot = struct {
    status_ok: bool,
    model: []const u8,
    arch: []const u8 = "unknown",
    kv_mode: []const u8 = "full-vmm",
    max_context: i32 = 0,
    max_slots: usize = 0,
    active_slots: usize = 0,
    prefill_chunk: usize = 0,
    unsafe_excess_total: f64 = 0.0,
    lossless_verified: bool = false,
    sleeping: bool = false,
    sleep_level: i32 = 0,
    sleep_on_idle_sec: u64 = 0,
    sleep_count: u64 = 0,
    last_sleep_ms: f64 = 0.0,
    last_wake_ms: f64 = 0.0,

    /// Fail-closed health gate: backend is healthy only if status_ok is true and
    /// unsafe_excess_total is finite and strictly 0.0.
    pub fn isHealthy(self: HealthSnapshot) bool {
        return self.status_ok and
            std.math.isFinite(self.unsafe_excess_total) and
            self.unsafe_excess_total == 0.0;
    }
};

pub const StepParams = struct {
    slot_id: u32,
    last_token: i32,
    max_new_tokens: u32 = 1,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    seed: u64 = 0,
    draft_k: u8 = 0,
    deterministic: bool = false,
};

pub const StepResult = struct {
    token_id: i32,
    accepted_count: u8 = 1,
    finish_reason: FinishReason = .none,
    unsafe_excess_delta: f64 = 0.0,
};

pub const EngineStats = struct {
    total_requests: u64 = 0,
    total_prompt_tokens: u64 = 0,
    total_gen_tokens: u64 = 0,
    spec_rounds: u64 = 0,
    spec_drafts_offered: u64 = 0,
    spec_drafts_accepted: u64 = 0,
    vram_bytes: u64 = 0,
    kv_bytes: u64 = 0,
    unsafe_excess_total: f64 = 0.0,
};

pub const EngineVTable = struct {
    deinit: *const fn (ctx: *anyopaque) void,
    health: *const fn (ctx: *anyopaque) HealthSnapshot,
    prefill: *const fn (ctx: *anyopaque, slot_id: u32, tokens: []const i32) EngineError!usize,
    step: *const fn (ctx: *anyopaque, params: StepParams) EngineError!StepResult,
    stats: *const fn (ctx: *anyopaque) EngineStats,
    supportsLossless: *const fn (ctx: *anyopaque) bool,
    sleep: ?*const fn (ctx: *anyopaque, level: i32) EngineError!void = null,
    wakeUp: ?*const fn (ctx: *anyopaque) EngineError!void = null,
    evictPrefix: ?*const fn (ctx: *anyopaque, tokens: ?[]const i32, tag_hash: u64, evict_children: bool) PrefixEvictResult = null,
};

/// Fat-pointer wrapper binding an opaque backend instance to its `EngineVTable`.
pub const EngineHandle = struct {
    ptr: *anyopaque,
    vtable: *const EngineVTable,

    pub fn deinit(self: EngineHandle) void {
        self.vtable.deinit(self.ptr);
    }

    pub fn health(self: EngineHandle) HealthSnapshot {
        return self.vtable.health(self.ptr);
    }

    pub fn prefill(self: EngineHandle, slot_id: u32, tokens: []const i32) EngineError!usize {
        return self.vtable.prefill(self.ptr, slot_id, tokens);
    }

    pub fn step(self: EngineHandle, params: StepParams) EngineError!StepResult {
        return self.vtable.step(self.ptr, params);
    }

    pub fn stats(self: EngineHandle) EngineStats {
        return self.vtable.stats(self.ptr);
    }

    pub fn supportsLossless(self: EngineHandle) bool {
        return self.vtable.supportsLossless(self.ptr);
    }

    pub fn sleep(self: EngineHandle, level: i32) EngineError!void {
        const f = self.vtable.sleep orelse return error.Unsupported;
        return f(self.ptr, level);
    }

    pub fn wakeUp(self: EngineHandle) EngineError!void {
        const f = self.vtable.wakeUp orelse return error.Unsupported;
        return f(self.ptr);
    }

    pub fn evictPrefix(self: EngineHandle, tokens: ?[]const i32, tag_hash: u64, evict_children: bool) PrefixEvictResult {
        const f = self.vtable.evictPrefix orelse return .{};
        return f(self.ptr, tokens, tag_hash, evict_children);
    }
};

// =============================================================================
// Unit Tests (Mock Backend)
// =============================================================================

const MockBackend = struct {
    const MAX_MOCK_SLOTS = 4;
    const SlotState = struct {
        prompt_len: usize = 0,
        gen_count: u32 = 0,
        active: bool = false,
    };

    initialized: bool = true,
    deinit_calls: usize = 0,
    lossless_capable: bool = true,
    model_name: []const u8 = "mock-neutr-model",
    arch_name: []const u8 = "mock",
    kv_mode: []const u8 = "full-vmm",
    max_context: i32 = 64,
    prefill_chunk: usize = 2048,
    emit_tokens: []const i32 = &.{ 101, 102, 103 },
    eos_token: i32 = 2,
    unsafe_excess_total: f64 = 0.0,
    cancel_next_step: bool = false,
    inject_excess_on_step: f64 = 0.0,
    slots: [MAX_MOCK_SLOTS]SlotState = [_]SlotState{.{}} ** MAX_MOCK_SLOTS,
    counters: EngineStats = .{},

    fn cast(ctx: *anyopaque) *MockBackend {
        return @ptrCast(@alignCast(ctx));
    }

    fn vDeinit(ctx: *anyopaque) void {
        const self = cast(ctx);
        self.initialized = false;
        self.deinit_calls += 1;
    }

    fn vHealth(ctx: *anyopaque) HealthSnapshot {
        const self = cast(ctx);
        var active: usize = 0;
        for (self.slots) |s| {
            if (s.active) active += 1;
        }
        return .{
            .status_ok = self.initialized,
            .model = self.model_name,
            .arch = self.arch_name,
            .kv_mode = self.kv_mode,
            .max_context = self.max_context,
            .max_slots = MAX_MOCK_SLOTS,
            .active_slots = active,
            .prefill_chunk = self.prefill_chunk,
            .unsafe_excess_total = self.unsafe_excess_total,
            .lossless_verified = self.lossless_capable and
                std.math.isFinite(self.unsafe_excess_total) and
                self.unsafe_excess_total == 0.0,
        };
    }

    fn vPrefill(ctx: *anyopaque, slot_id: u32, tokens: []const i32) EngineError!usize {
        const self = cast(ctx);
        if (!self.initialized) return error.NotInitialized;
        if (slot_id >= MAX_MOCK_SLOTS) return error.InvalidSlot;
        if (tokens.len == 0) return error.InvalidParams;
        if (tokens.len > @as(usize, @intCast(self.max_context))) return error.ContextOverflow;

        self.slots[slot_id] = .{
            .prompt_len = tokens.len,
            .gen_count = 0,
            .active = true,
        };
        self.counters.total_requests += 1;
        self.counters.total_prompt_tokens += tokens.len;
        return tokens.len;
    }

    fn vStep(ctx: *anyopaque, params: StepParams) EngineError!StepResult {
        const self = cast(ctx);
        if (!self.initialized) return error.NotInitialized;
        if (params.slot_id >= MAX_MOCK_SLOTS) return error.InvalidSlot;
        if (params.max_new_tokens == 0) return error.InvalidParams;
        if (self.cancel_next_step) {
            self.cancel_next_step = false;
            return error.Cancelled;
        }

        const slot = &self.slots[params.slot_id];
        if (!slot.active) return error.InvalidSlot;
        if (slot.prompt_len + slot.gen_count >= @as(usize, @intCast(self.max_context))) {
            return error.ContextOverflow;
        }
        if (self.inject_excess_on_step > 0.0) {
            const delta = self.inject_excess_on_step;
            self.inject_excess_on_step = 0.0;
            self.unsafe_excess_total += delta;
            self.counters.unsafe_excess_total = self.unsafe_excess_total;
            return error.LosslessViolation;
        }

        const idx: usize = slot.gen_count;
        const is_eos = idx >= self.emit_tokens.len;
        const tok: i32 = if (is_eos) self.eos_token else self.emit_tokens[idx];
        slot.gen_count += 1;
        self.counters.total_gen_tokens += 1;
        if (params.draft_k > 0) {
            self.counters.spec_rounds += 1;
            self.counters.spec_drafts_offered += params.draft_k;
            self.counters.spec_drafts_accepted += 1;
        }

        const reason: FinishReason = if (is_eos)
            .eos
        else if (slot.gen_count >= params.max_new_tokens)
            .length
        else
            .none;
        if (reason != .none) slot.active = false;

        return .{
            .token_id = tok,
            .accepted_count = 1,
            .finish_reason = reason,
            .unsafe_excess_delta = 0.0,
        };
    }

    fn vStats(ctx: *anyopaque) EngineStats {
        const self = cast(ctx);
        return self.counters;
    }

    fn vSupportsLossless(ctx: *anyopaque) bool {
        const self = cast(ctx);
        return self.lossless_capable;
    }

    const vtable = EngineVTable{
        .deinit = vDeinit,
        .health = vHealth,
        .prefill = vPrefill,
        .step = vStep,
        .stats = vStats,
        .supportsLossless = vSupportsLossless,
    };

    fn handle(self: *MockBackend) EngineHandle {
        return .{
            .ptr = self,
            .vtable = &vtable,
        };
    }
};

test "engine_vtable full mock lifecycle (prefill -> step -> eos -> stats -> deinit)" {
    var mock = MockBackend{};
    const eng = mock.handle();

    try std.testing.expect(eng.supportsLossless());
    const h0 = eng.health();
    try std.testing.expect(h0.isHealthy());
    try std.testing.expectEqual(@as(usize, 0), h0.active_slots);
    try std.testing.expectEqualStrings("mock-neutr-model", h0.model);
    try std.testing.expectEqualStrings("full-vmm", h0.kv_mode);

    const prompt = [_]i32{ 10, 20, 30, 40 };
    const n_prefill = try eng.prefill(0, &prompt);
    try std.testing.expectEqual(@as(usize, 4), n_prefill);
    try std.testing.expectEqual(@as(usize, 1), eng.health().active_slots);

    const r1 = try eng.step(.{ .slot_id = 0, .last_token = 40, .max_new_tokens = 8, .draft_k = 4, .deterministic = true });
    try std.testing.expectEqual(@as(i32, 101), r1.token_id);
    try std.testing.expectEqual(FinishReason.none, r1.finish_reason);

    const r2 = try eng.step(.{ .slot_id = 0, .last_token = 101, .max_new_tokens = 8, .draft_k = 4 });
    try std.testing.expectEqual(@as(i32, 102), r2.token_id);
    try std.testing.expectEqual(FinishReason.none, r2.finish_reason);

    const r3 = try eng.step(.{ .slot_id = 0, .last_token = 102, .max_new_tokens = 8 });
    try std.testing.expectEqual(@as(i32, 103), r3.token_id);
    try std.testing.expectEqual(FinishReason.none, r3.finish_reason);

    const r4 = try eng.step(.{ .slot_id = 0, .last_token = 103, .max_new_tokens = 8 });
    try std.testing.expectEqual(@as(i32, 2), r4.token_id);
    try std.testing.expectEqual(FinishReason.eos, r4.finish_reason);
    try std.testing.expectEqualStrings("stop", r4.finish_reason.asStr());
    try std.testing.expectEqual(@as(usize, 0), eng.health().active_slots);

    const st = eng.stats();
    try std.testing.expectEqual(@as(u64, 1), st.total_requests);
    try std.testing.expectEqual(@as(u64, 4), st.total_prompt_tokens);
    try std.testing.expectEqual(@as(u64, 4), st.total_gen_tokens);
    try std.testing.expectEqual(@as(u64, 2), st.spec_rounds);
    try std.testing.expectEqual(@as(u64, 8), st.spec_drafts_offered);
    try std.testing.expectEqual(@as(u64, 2), st.spec_drafts_accepted);

    eng.deinit();
    try std.testing.expectEqual(@as(usize, 1), mock.deinit_calls);
    try std.testing.expect(!eng.health().isHealthy());
    try std.testing.expectError(error.NotInitialized, eng.prefill(0, &prompt));
    try std.testing.expectError(error.NotInitialized, eng.step(.{ .slot_id = 0, .last_token = 1 }));
}

test "engine_vtable error propagation and length stop" {
    var mock = MockBackend{ .max_context = 4 };
    const eng = mock.handle();

    // Invalid slot / empty prompt / context overflow
    try std.testing.expectError(error.InvalidSlot, eng.prefill(99, &.{1}));
    try std.testing.expectError(error.InvalidParams, eng.prefill(0, &.{}));
    try std.testing.expectError(error.ContextOverflow, eng.prefill(0, &.{ 1, 2, 3, 4, 5 }));

    // Step on inactive slot and invalid max_new_tokens
    try std.testing.expectError(error.InvalidSlot, eng.step(.{ .slot_id = 1, .last_token = 1 }));
    _ = try eng.prefill(1, &.{ 1, 2 });
    try std.testing.expectError(error.InvalidParams, eng.step(.{ .slot_id = 1, .last_token = 2, .max_new_tokens = 0 }));

    // Cancellation
    mock.cancel_next_step = true;
    try std.testing.expectError(error.Cancelled, eng.step(.{ .slot_id = 1, .last_token = 2, .max_new_tokens = 4 }));

    // Length finish reason
    const r = try eng.step(.{ .slot_id = 1, .last_token = 2, .max_new_tokens = 1 });
    try std.testing.expectEqual(FinishReason.length, r.finish_reason);
    try std.testing.expectEqualStrings("length", r.finish_reason.asStr());

    // Exact context boundary overflow on step
    _ = try eng.prefill(2, &.{ 1, 2, 3, 4 });
    try std.testing.expectError(error.ContextOverflow, eng.step(.{ .slot_id = 2, .last_token = 4, .max_new_tokens = 2 }));
}

test "engine_vtable lossless violation fails health check" {
    var mock = MockBackend{};
    const eng = mock.handle();
    _ = try eng.prefill(0, &.{ 1, 2, 3 });

    mock.inject_excess_on_step = 0.015625;
    try std.testing.expectError(error.LosslessViolation, eng.step(.{ .slot_id = 0, .last_token = 3 }));

    const h = eng.health();
    try std.testing.expect(!h.isHealthy());
    try std.testing.expect(!h.lossless_verified);
    try std.testing.expectApproxEqAbs(@as(f64, 0.015625), h.unsafe_excess_total, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.015625), eng.stats().unsafe_excess_total, 1e-9);

    // Non-finite unsafe_excess_total must also fail closed.
    mock.unsafe_excess_total = std.math.nan(f64);
    try std.testing.expect(!eng.health().isHealthy());
    mock.unsafe_excess_total = std.math.inf(f64);
    try std.testing.expect(!eng.health().isHealthy());

    mock.lossless_capable = false;
    try std.testing.expect(!eng.supportsLossless());
}
